"""hall2 part: the great hearth in the centre of the north wall (spec.HEARTH envelope).

What is here, bottom to top:
  kerb and firebox floor slabs, an ash bed with ember lumps, two forged firedogs carrying a pile of logs, a herringbone
  brick fireback, coursed stone jambs with paired engaged columns (moulded bases, drum shafts, crocket capitals), a
  four-centred arch in two orders of individual voussoirs with a roll moulding and a label, carved spandrels, a frieze
  beam (moulded architrave, seven quatrefoil panels, cornice) with a horned keystone mask under it, a tapering hood of
  individual coursed stones carrying a carved achievement (shield, crown, two rampant lions, motto ribbon), two crouching
  grotesques on the cornice at the hood corners, and a moulded cap at the eaves.

The fire is a volume, never a card:
  * bake(resolution, frames) runs a Mantaflow gas/fire simulation over the log pile and writes OpenVDB frames to
    hall2/cache/hearth/ (plus fire_meta.json). build() loads that cache as a Volume object when it is there.
  * with no cache, build() makes a procedural volume instead (flame tongues from stretched, warped noise, blackbody
    emission, thin smoke into the throat).
  Embers, glowing cracks in the charred logs and sparks are emissive geometry. LIGHTS carries the light the fire casts.

All stone is real geometry: every block is its own rounded, chipped island; carving is displaced relief or metaball
sculpture turned into mesh. Soot is painted per vertex (colour attribute "h2": R = stone tint, G = soot, B = heat).
"""
import json
import math
import os
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "hearth"
P = "HALL2_Hearth_"
SEED = 1818

# ---- layout (metres) ------------------------------------------------------------------------------------------------
YW = 7.0                      # wall face
Y_KERB = 5.5                  # front of the envelope
Y_JAMB = 5.80                 # main wall plane of the chimneypiece
Y_ORD = 6.05                  # back of the outer arch order / front of the inner order
Y_ORD2 = 6.35                 # back of the inner order
Y_BACK = 6.93                 # front of the brick fireback
A_HALF, Z_SPRING, RISE = 2.0, 2.25, 0.85          # opening: x -2..2, apex at 3.1
STEP = 0.14                   # outer order stands this far back from the opening
D_IN, D_OUT = 0.34, 0.36      # radial depth of the two orders
X_JAMB = 3.0                  # outer face of the jambs
Z_KERB, Z_FLOOR = 0.16, 0.13
Z_FR0, Z_FR1, Z_FR2, Z_FR3 = 3.66, 3.80, 4.22, 4.50   # frieze beam: soffit, top of architrave, bottom of cornice, shelf
Y_FRIEZE, X_FRIEZE = 5.60, 3.20
HOOD_Z0, HOOD_Z1, Z_TOP = 4.50, 7.30, 7.50
HOOD_Y0, HOOD_KY = 5.68, (6.55 - 5.68) / 3.0
HOOD_X0, HOOD_KX = 3.05, (3.05 - 1.35) / 3.0
PLQ_W, PLQ_Z0, PLQ_H = 1.04, 4.84, 1.44             # carved achievement on the hood
COLS = (2.44, 2.84)
Y_COL, R_COL = 5.72, 0.105
FIRE = (0.0, 6.42, 0.50)       # heart of the fire
# (x offset, mirror, scale x, y, z, frame offset). The burning logs reach x = -0.9 to 0.9: flames must stay over them
FIRE_COPIES = [(0.0, 1, 1.0, 1.0, 1.75, 0), (-0.36, -1, 0.85, 0.9, 1.5, 9), (0.38, 1, 0.85, 0.9, 1.45, 17), (-0.58, -1, 0.55, 0.9, 1.1, 5), (0.6, 1, 0.55, 0.9, 1.05, 13)]
DOMAIN = ((-1.6, 6.07, 0.18), (1.6, 6.90, 3.55))     # fire volume box


def hood_fy(z):
    return HOOD_Y0 + (z - HOOD_Z0) * HOOD_KY


def hood_xs(z):
    return HOOD_X0 - (z - HOOD_Z0) * HOOD_KX


# ---- numpy noise ------------------------------------------------------------------------------------------------------
_M32 = np.uint64(0xFFFFFFFF)


def _h32(ix, iy, iz, seed):
    h = (ix.astype(np.uint64) * np.uint64(374761393) + iy.astype(np.uint64) * np.uint64(668265263)
         + iz.astype(np.uint64) * np.uint64(1440662683) + np.uint64((seed * 362437 + 12345) & 0xFFFFFFFF)) & _M32
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(1274126177)) & _M32
    h ^= h >> np.uint64(16)
    h = (h * np.uint64(2246822519)) & _M32
    h ^= h >> np.uint64(15)
    return h.astype(np.float64) / 4294967296.0


def vnoise(p, seed=0):
    p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3.0 - 2.0 * f)
    out = np.zeros(len(p))
    for dx in (0, 1):
        wx = f[:, 0] if dx else 1.0 - f[:, 0]
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1.0 - f[:, 1]
            for dz in (0, 1):
                wz = f[:, 2] if dz else 1.0 - f[:, 2]
                out += wx * wy * wz * _h32(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out


def fbm(p, octaves=4, seed=0, lac=2.03, gain=0.5):
    p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
    out, amp, tot = np.zeros(len(p)), 1.0, 0.0
    for o in range(octaves):
        out += amp * vnoise(p, seed + o * 17)
        tot += amp
        amp *= gain
        p = p * lac + 3.7
    return out / tot


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def roll(d, w):
    """Half-round moulding profile across distance d from its centre line."""
    return np.sqrt(np.maximum(1.0 - (d / w) ** 2, 0.0))


_sid = [SEED]


def nseed():
    _sid[0] += 1
    return _sid[0]


# ---- soot painted per vertex --------------------------------------------------------------------------------------------
def _ztop(x):
    return Z_SPRING + RISE * np.maximum(1.0 - (np.abs(x) / A_HALF) ** 2.4, 0.0) ** 0.62


def soot_at(V):
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    inside = smoothstep(5.98, 6.10, y) * smoothstep(2.3, 2.02, np.abs(x)) * smoothstep(4.0, 3.6, z)
    s = 1.6 * inside * (0.8 + 0.2 * smoothstep(0.1, 0.9, z))
    w = 1.25 + 0.20 * np.maximum(z - 3.0, 0.0)
    plume = np.exp(-(x / w) ** 2) * smoothstep(2.5, 3.3, z) * (0.35 + 0.65 * np.exp(-np.maximum(z - 3.3, 0.0) / 3.0))
    s = np.maximum(s, 1.25 * plume)
    d = np.maximum(np.abs(x) - A_HALF, z - _ztop(x))                 # how far outside the mouth of the fire
    lick = np.exp(-np.maximum(d, 0.0) / 0.20) * smoothstep(1.3, 2.7, z) * 1.0
    s = np.maximum(s, lick)
    return np.clip(s, 0.0, 1.6)


# ---- mesh builder ----------------------------------------------------------------------------------------------------------
class MB:
    """Collects separate pieces (islands) into one clean mesh."""

    def __init__(self):
        self.v, self.c, self.w, self.loops, self.sizes, self.n = [], [], [], [], [], 0

    def add(self, V, F, col=(0.5, 0, 0, 1), w=None):
        V = np.asarray(V, dtype=np.float64)
        F = np.asarray(F, dtype=np.int64)
        self.v.append(V)
        C = np.empty((len(V), 4))
        C[:] = col
        self.c.append(C)
        W = np.zeros((len(V), 4))
        if w is not None:
            W[:] = w
        self.w.append(W)
        self.loops.append((F + self.n).ravel())
        self.sizes.append(np.full(len(F), F.shape[1], dtype=np.int64))
        self.n += len(V)

    def add_raw(self, V, loops, sizes, col=(0.5, 0, 0, 1)):
        V = np.asarray(V, dtype=np.float64)
        self.v.append(V)
        C = np.empty((len(V), 4))
        C[:] = col
        self.c.append(C)
        self.w.append(np.zeros((len(V), 4)))
        self.loops.append(np.asarray(loops, dtype=np.int64) + self.n)
        self.sizes.append(np.asarray(sizes, dtype=np.int64))
        self.n += len(V)

    def build(self, name, col, mat, soot=True, smooth=True, wn=False, extra=False):
        V = np.concatenate(self.v)
        C = np.concatenate(self.c)
        L = np.concatenate(self.loops)
        S = np.concatenate(self.sizes)
        if soot:
            C[:, 1] = soot_at(V)
        me = bpy.data.meshes.new(P + name)
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me.loops.add(len(L))
        me.loops.foreach_set("vertex_index", L.astype(np.int32))
        me.polygons.add(len(S))
        starts = np.concatenate(([0], np.cumsum(S)[:-1]))
        me.polygons.foreach_set("loop_start", starts.astype(np.int32))
        me.update(calc_edges=True)
        me.validate(verbose=False)
        if smooth:
            me.shade_smooth()
        ca = me.color_attributes.new("h2", "FLOAT_COLOR", "POINT")
        ca.data.foreach_set("color", C.astype(np.float32).ravel())
        if extra:
            cb = me.color_attributes.new("h2w", "FLOAT_COLOR", "POINT")
            cb.data.foreach_set("color", np.concatenate(self.w).astype(np.float32).ravel())
        me.materials.append(mat)
        ob = bpy.data.objects.new(P + name, me)
        col.objects.link(ob)
        if wn:
            m = ob.modifiers.new("WN", "WEIGHTED_NORMAL")
            m.keep_sharp = False
            m.weight = 60
        return ob


def _orient(V, F, ref):
    """Turn every face so it looks away from ref (a point, or one point per face)."""
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    fc = V[F].mean(1)
    flip = np.einsum("ij,ij->i", n, fc - ref) < 0
    F = F.copy()
    F[flip] = F[flip][:, ::-1]
    return F


# ---- a stone: rounded, chipped box pushed through any mapping ---------------------------------------------------------
_TOPO = {}


def _box_topo(nx, ny, nz):
    key = (nx, ny, nz)
    if key not in _TOPO:
        idx = -np.ones((nx, ny, nz), dtype=np.int64)
        I, J, K = np.indices((nx, ny, nz))
        surf = (I == 0) | (I == nx - 1) | (J == 0) | (J == ny - 1) | (K == 0) | (K == nz - 1)
        idx[surf] = np.arange(int(surf.sum()))
        ijk = np.stack([I[surf], J[surf], K[surf]], 1)
        quads = []
        for a in (idx[0], idx[-1], idx[:, 0], idx[:, -1], idx[:, :, 0], idx[:, :, -1]):
            quads.append(np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], -1).reshape(-1, 4))
        _TOPO[key] = (ijk, np.concatenate(quads))
    return _TOPO[key]


def _axis(L, r, step, seg):
    h = L / 2
    n = max(1, int(round((L - 2 * r) / step)))
    inner = np.linspace(-h + r, h - r, n + 1)
    if seg == 1:
        return np.concatenate(([-h], inner, [h]))
    return np.concatenate(([-h, -h + 0.586 * r], inner, [h - 0.586 * r, h]))


def stone(mb, dims, mapf, seed, r=0.012, step=0.035, seg=2, chip=1.0, tint=None, lumpy=1.0):
    """dims = (along, height, depth) in metres; mapf takes normalised (N,3) in 0..1 and returns world (N,3)."""
    rs = np.random.RandomState(seed)
    dims = np.array(dims, dtype=np.float64)
    r = min(r, 0.22 * float(dims.min()))
    ax, ay, az = (_axis(L, r, step, seg) for L in dims)
    ijk, quads = _box_topo(len(ax), len(ay), len(az))
    q = np.stack([ax[ijk[:, 0]], ay[ijk[:, 1]], az[ijk[:, 2]]], 1)
    h = dims / 2
    c = np.clip(q, -h + r, h - r)
    d = q - c
    ln = np.linalg.norm(d, axis=1, keepdims=True)
    nrm = d / np.maximum(ln, 1e-9)
    p = c + nrm * r
    edge = (np.abs(d) > 1e-9).sum(1) >= 2
    off = rs.uniform(-50, 50, 3)
    n1 = fbm((p + off) * 13.0, 3, seed)
    disp = -0.016 * chip * smoothstep(0.58, 0.74, n1) * np.where(edge, 1.0, 0.10)
    disp += (fbm((p + off) * 4.0, 2, seed + 1) - 0.5) * 0.008 * lumpy
    if chip > 0 and rs.rand() < 0.22 * chip:                         # a knocked-off corner
        corner = h * rs.choice([-1.0, 1.0], 3)
        rad = rs.uniform(0.05, 0.11)
        dd = np.linalg.norm(p - corner, axis=1)
        disp -= 0.03 * smoothstep(rad, 0.0, dd) * (0.6 + 0.8 * fbm((p + off) * 30.0, 2, seed + 2))
    p = p + nrm * disp[:, None]
    W = mapf(p / dims + 0.5)
    F = _orient(W, quads, W.mean(0))
    t = tint if tint is not None else float(np.clip(0.5 + rs.randn() * 0.24, 0.05, 0.97))
    mb.add(W, F, (t, 0, 0, 1))


def block(mb, x0, x1, y0, y1, z0, z1, sx=1.0, gap=0.004, **kw):
    x0, x1, y0, y1, z0, z1 = x0 + gap, x1 - gap, y0 + gap, y1 - gap, z0 + gap, z1 - gap

    def mapf(a):
        return np.stack([sx * (x0 + a[:, 0] * (x1 - x0)), y0 + a[:, 2] * (y1 - y0), z0 + a[:, 1] * (z1 - z0)], 1)
    stone(mb, (x1 - x0, z1 - z0, y1 - y0), mapf, nseed(), **kw)


def plain_box(mb, x0, x1, y0, y1, z0, z1, col=(0.3, 0, 0, 1)):
    V = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=np.float64)
    F = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    mb.add(V, _orient(V, F, V.mean(0)), col)


def courses(z0, z1, lo, hi, rs):
    n = max(1, int(round((z1 - z0) / ((lo + hi) / 2))))
    hs = rs.uniform(lo, hi, n)
    hs *= (z1 - z0) / hs.sum()
    zs = z0 + np.concatenate(([0.0], np.cumsum(hs)))
    zs[-1] = z1
    return list(zip(zs[:-1], zs[1:]))


def splits(a, b, target, rs, jitter=0.25):
    n = max(1, int(round((b - a) / target)))
    if n == 1:
        return [(a, b)]
    js = a + (b - a) * (np.arange(1, n) + rs.uniform(-jitter, jitter, n - 1)) / n
    js = np.concatenate(([a], js, [b]))
    return list(zip(js[:-1], js[1:]))


# ---- lathe, tube, bar, sweep, relief -------------------------------------------------------------------------------------
def arc(c, r, a0, a1, n):
    t = np.radians(np.linspace(a0, a1, n))
    return [(c[0] + r * math.cos(a), c[1] + r * math.sin(a)) for a in t]


def lathe(mb, prof, cx, cy, seg=48, seed=0, tint=0.5, wob=0.0025):
    prof = np.array(prof, dtype=np.float64)
    M = len(prof)
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    R = prof[:, 0][:, None] + 0 * th
    Z = prof[:, 1][:, None] + 0 * th
    V = np.stack([cx + R * np.cos(th), cy + R * np.sin(th), Z], -1).reshape(-1, 3)
    n = fbm(V * 11.0, 3, seed) - 0.5
    chipn = smoothstep(0.66, 0.8, fbm(V * 23.0, 2, seed + 5))
    rad = np.stack([np.cos(th) + 0 * R, np.sin(th) + 0 * R, 0 * R], -1).reshape(-1, 3)
    V = V + rad * (n * wob * 2 - chipn * 0.006)[:, None]
    idx = np.arange(M * seg).reshape(M, seg)
    nxt = np.roll(idx, -1, axis=1)
    F = np.stack([idx[:-1], nxt[:-1], nxt[1:], idx[1:]], -1).reshape(-1, 4)
    fc = V[F].mean(1)
    ref = np.stack([np.full(len(F), cx), np.full(len(F), cy), fc[:, 2]], 1)
    mb.add(V, _orient(V, F, ref), (tint, 0, 0, 1))


def _frames(path, up):
    path = np.asarray(path, dtype=np.float64)
    t = np.gradient(path, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    e1 = np.zeros_like(path)
    u = np.array(up, dtype=np.float64)
    for i in range(len(path)):
        u = u - t[i] * (u @ t[i])
        nu = np.linalg.norm(u)
        if nu < 1e-6:
            u = np.cross(t[i], (1.0, 0.0, 0.0))
            nu = np.linalg.norm(u)
        u = u / nu
        e1[i] = u
    e2 = np.cross(t, e1)
    return t, e1, e2


def sweep(mb, path, section, scale=None, twist=None, up=(0, 0, 1), col=(0.5, 0, 0, 1), caps=True, seed=0, rough=0.0, e1=None):
    """Carry a closed 2D section (K,2) along a 3D path. scale: (N,) or (N,2); twist: (N,) radians."""
    path = np.asarray(path, dtype=np.float64)
    N, K = len(path), len(section)
    t, f1, f2 = _frames(path, up)
    if e1 is not None:
        f1 = np.asarray(e1, dtype=np.float64)
        f2 = np.cross(t, f1)
    sc = np.ones((N, 2)) if scale is None else np.asarray(scale, dtype=np.float64).reshape(N, -1) * np.ones((N, 2))
    tw = np.zeros(N) if twist is None else np.asarray(twist, dtype=np.float64)
    sec = np.asarray(section, dtype=np.float64)
    a = sec[None, :, 0] * sc[:, 0:1]
    b = sec[None, :, 1] * sc[:, 1:2]
    ca, sa = np.cos(tw)[:, None], np.sin(tw)[:, None]
    a2, b2 = a * ca - b * sa, a * sa + b * ca
    V = (path[:, None, :] + a2[..., None] * f1[:, None, :] + b2[..., None] * f2[:, None, :]).reshape(-1, 3)
    if rough:
        cen = np.repeat(path, K, axis=0)
        dirn = V - cen
        V = V + dirn * ((fbm(V * 55.0, 2, seed) - 0.5) * rough)[:, None]
    idx = np.arange(N * K).reshape(N, K)
    nxt = np.roll(idx, -1, axis=1)
    F = np.stack([idx[:-1], nxt[:-1], nxt[1:], idx[1:]], -1).reshape(-1, 4)
    ref = np.repeat(path[:-1], K, axis=0)
    F = _orient(V, F, ref)
    base = mb.n
    mb.add(V, F, col)
    if caps:
        for ring, cen, other in ((idx[0], path[0], path[1]), (idx[-1], path[-1], path[-2])):
            cap = ring[None, :]
            n = np.cross(V[ring[1]] - V[ring[0]], V[ring[2]] - V[ring[0]])
            if n @ (cen - other) < 0:
                cap = cap[:, ::-1]
            mb.loops.append((cap + base).ravel())
            mb.sizes.append(np.array([K], dtype=np.int64))


def circle_section(r, n=14):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1)


def square_section(w, h, r=0.004, n=3):
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        pts += arc((cx, cy), r, a0, a0 + 90, n)
    return np.array(pts)


def moulding(mb, plan, prof, seed, step=0.045, joint=0.85, tint_rs=None):
    """A moulded course: profile (out, z) carried round a plan polyline with mitred corners, cut into stones."""
    rs = np.random.RandomState(seed)
    plan = np.array(plan, dtype=np.float64)
    prof = np.array(prof, dtype=np.float64)
    M = len(prof)
    segs = plan[1:] - plan[:-1]
    lens = np.linalg.norm(segs, axis=1)
    dirs = segs / lens[:, None]
    nrm = np.stack([dirs[:, 1], -dirs[:, 0]], 1)                     # outward = right of travel
    islands, cur = [], []
    for i in range(len(segs)):
        if i == 0:
            cur.append((plan[0], nrm[0]))
        cuts = [c[1] for c in splits(0.0, lens[i], joint, rs)][:-1]
        s = 0.0
        stops = cuts + [lens[i]]
        for k, e in enumerate(stops):
            n = max(1, int(round((e - s) / step)))
            for j in range(1, n + 1):
                d = s + (e - s) * j / n
                last = j == n
                if last and k == len(stops) - 1:                     # corner or end of the run
                    if i < len(segs) - 1:
                        m = (nrm[i] + nrm[i + 1]) / (1.0 + nrm[i] @ nrm[i + 1])
                        cur.append((plan[i + 1], m))
                    else:
                        cur.append((plan[i + 1], nrm[i]))
                elif last:                                           # a joint between two stones
                    cur.append((plan[i] + dirs[i] * (d - 0.003), nrm[i]))
                    islands.append(cur)
                    cur = [(plan[i] + dirs[i] * (d + 0.003), nrm[i])]
                else:
                    cur.append((plan[i] + dirs[i] * d, nrm[i]))
            s = e
    islands.append(cur)
    zmid = prof[:, 1].mean()
    omin = prof[:, 0].min() - 0.3
    for isl in islands:
        if len(isl) < 2:
            continue
        Pp = np.array([p for p, _ in isl])
        Oo = np.array([o for _, o in isl])
        S = len(isl)
        out = prof[None, :, 0] + 0 * Pp[:, :1]
        V = np.stack([Pp[:, None, 0] + Oo[:, None, 0] * out, Pp[:, None, 1] + Oo[:, None, 1] * out, prof[None, :, 1] + 0 * out], -1).reshape(-1, 3)
        n = fbm(V * 9.0, 3, seed) - 0.5
        chipn = smoothstep(0.62, 0.78, fbm(V * 19.0, 2, seed + 3))
        push = (n * 0.004 - chipn * 0.007)
        O3 = np.repeat(np.concatenate([Oo, np.zeros((S, 1))], 1), M, axis=0)
        V = V + O3 * push[:, None]
        idx = np.arange(S * M).reshape(S, M)
        F = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        refp = np.stack([Pp[:, 0] + Oo[:, 0] * omin, Pp[:, 1] + Oo[:, 1] * omin, np.full(S, zmid)], 1)
        ref = np.repeat(refp[:-1], M - 1, axis=0)
        F = _orient(V, F, ref)
        t = float(np.clip(0.5 + rs.randn() * 0.14, 0.1, 0.9))
        base = mb.n
        mb.add(V, F, (t, 0, 0, 1))
        for ring, a, b in ((idx[0], Pp[0], Pp[1]), (idx[-1], Pp[-1], Pp[-2])):
            cap = ring[None, :]
            nn = np.cross(V[ring[1]] - V[ring[0]], V[ring[2]] - V[ring[0]])
            if nn[:2] @ (a - b) < 0:
                cap = cap[:, ::-1]
            mb.loops.append((cap + base).ravel())
            mb.sizes.append(np.array([M], dtype=np.int64))


def relief(mb, u0, u1, v0, v1, step, hfn, mapf, tint=0.5, skirt=0.04, keep=None, step_v=None):
    """Carving: a fine grid whose depth comes from hfn(U, V) (metres, + is toward the viewer)."""
    nu, nv = int(round((u1 - u0) / step)) + 1, int(round((v1 - v0) / (step_v or step))) + 1
    U, V = np.meshgrid(np.linspace(u0, u1, nu), np.linspace(v0, v1, nv), indexing="ij")
    H = hfn(U, V)
    grain = fbm(np.stack([U.ravel() * 14, V.ravel() * 14, 0 * U.ravel() + tint * 9], 1), 3, 77).reshape(U.shape)
    pit = smoothstep(0.70, 0.82, fbm(np.stack([U.ravel() * 31, V.ravel() * 31, 0 * U.ravel() + 5], 1), 2, 91).reshape(U.shape))
    H = H + (grain - 0.5) * 0.004 - pit * 0.004                      # weathering
    if skirt:
        H[0, :] = H[-1, :] = H[:, 0] = H[:, -1] = -skirt
    W = mapf(U.ravel(), V.ravel(), H.ravel())
    idx = np.arange(nu * nv).reshape(nu, nv)
    F = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    if keep is not None:
        k = keep(U, V)
        qk = k[:-1, :-1] & k[1:, :-1] & k[1:, 1:] & k[:-1, 1:]
        F = F[qk.ravel()]
    i, j = nu // 2, nv // 2
    q = np.array([idx[i, j], idx[i + 1, j], idx[i + 1, j + 1]])
    n = np.cross(W[q[1]] - W[q[0]], W[q[2]] - W[q[0]])
    up = mapf(U[i, j:j + 1], V[i, j:j + 1], H[i, j:j + 1] + 0.01)[0] - W[q[0]]
    if n @ up < 0:
        F = F[:, ::-1]
    mb.add(W, F, (tint, 0, 0, 1))


def cap_h(U, V, a, b, ra, rb=None, k=0.6, lift=0.0):
    """Relief of one rounded limb from a to b; -1 where the limb is not."""
    rb = ra if rb is None else rb
    bx, by = b[0] - a[0], b[1] - a[1]
    l2 = bx * bx + by * by
    t = np.clip(((U - a[0]) * bx + (V - a[1]) * by) / l2, 0, 1) if l2 > 0 else 0 * U
    d = np.hypot(U - a[0] - t * bx, V - a[1] - t * by)
    r = ra + (rb - ra) * t
    return np.where(d < r, lift + k * np.sqrt(np.maximum(r * r - d * d, 0.0)), -1.0)


# ---- the arch ------------------------------------------------------------------------------------------------------------
class Arch:
    """Four-centred arch over the opening, carried down the jambs to z = zb, as one path with outward normals."""

    def __init__(self, a=A_HALF, zs=Z_SPRING, h=RISE, r1=0.55, th=math.radians(70), zb=0.0):
        A = a - r1
        c, s = math.cos(th), math.sin(th)
        d = (A * A + h * h - r1 * r1) / (2 * (A * c - h * s + r1))
        r2 = d + r1
        c2 = (A - d * c, zs - d * s)
        aa = math.atan2(zs + h - c2[1], -c2[0])
        tb = np.linspace(aa, th, 260)
        ts = np.linspace(th, 0, 120)[1:]
        px = np.concatenate([c2[0] + r2 * np.cos(tb), A + r1 * np.cos(ts)])
        pz = np.concatenate([c2[1] + r2 * np.sin(tb), zs + r1 * np.sin(ts)])
        nx = np.concatenate([np.cos(tb), np.cos(ts)])
        nz = np.concatenate([np.sin(tb), np.sin(ts)])
        zz = np.linspace(zs, zb, 200)[1:]
        px, pz = np.concatenate([px, 0 * zz + a]), np.concatenate([pz, zz])
        nx, nz = np.concatenate([nx, 0 * zz + 1]), np.concatenate([nz, 0 * zz])
        self.P = np.stack([np.concatenate([-px[::-1], px[1:]]), np.concatenate([pz[::-1], pz[1:]])], 1)
        N = np.stack([np.concatenate([-nx[::-1], nx[1:]]), np.concatenate([nz[::-1], nz[1:]])], 1)
        k = np.ones(15) / 15                                         # round the normal over the point of the arch
        N = np.stack([np.convolve(np.pad(N[:, i], 7, mode="edge"), k, mode="valid") for i in range(2)], 1)
        self.N = N / np.linalg.norm(N, axis=1, keepdims=True)
        self.S = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(self.P, axis=0), axis=1))))
        self.total = self.S[-1]
        self.s_apex = self.S[len(px) - 1]
        self.s_l = Z_SPRING - zb                                     # arc length at the left springing
        self.s_r = self.total - (Z_SPRING - zb)

    def at(self, s, off):
        x = np.interp(s, self.S, self.P[:, 0]) + off * np.interp(s, self.S, self.N[:, 0])
        z = np.interp(s, self.S, self.P[:, 1]) + off * np.interp(s, self.S, self.N[:, 1])
        return x, z

    def normal(self, s):
        n = np.stack([np.interp(s, self.S, self.N[:, 0]), np.interp(s, self.S, self.N[:, 1])], 1)
        return n / np.linalg.norm(n, axis=1, keepdims=True)

    def offset(self, x, z):
        """Signed distance from the intrados (+ = outside the opening), for arrays."""
        x, z = np.asarray(x).ravel(), np.asarray(z).ravel()
        out = np.empty(len(x))
        Pq, Nq = self.P[::2], self.N[::2]
        for i in range(0, len(x), 20000):
            dx = x[i:i + 20000, None] - Pq[None, :, 0]
            dz = z[i:i + 20000, None] - Pq[None, :, 1]
            d2 = dx * dx + dz * dz
            j = d2.argmin(1)
            r = np.arange(len(j))
            sign = np.sign(dx[r, j] * Nq[j, 0] + dz[r, j] * Nq[j, 1])
            out[i:i + 20000] = np.sqrt(d2[r, j]) * np.where(sign == 0, 1, sign)
        return out


# ---- metaball sculpture ----------------------------------------------------------------------------------------------------
_K = 0.571                     # visible radius of a metaball of radius 1 at threshold 0.6


class Meta:
    def __init__(self, M=None):
        self.e = []
        self.M = M if M is not None else Matrix.Identity(4)

    def ball(self, p, r, neg=False):
        self.e.append(("BALL", self.M @ Vector(p), r, None, neg))

    def ell(self, p, size, neg=False, rot=None):
        q = self.M.to_quaternion()
        if rot is not None:
            q = q @ rot
        self.e.append(("ELLIPSOID", self.M @ Vector(p), size, q, neg))

    def chain(self, pts, r0, r1=None, neg=False):
        r1 = r0 if r1 is None else r1
        pts = [Vector(p) for p in pts]
        ls = [(pts[i + 1] - pts[i]).length for i in range(len(pts) - 1)]
        tot = sum(ls)
        n = max(2, int(tot / (0.45 * min(r0, r1))) + 1)
        for k in range(n):
            d = tot * k / (n - 1)
            i = 0
            while i < len(ls) - 1 and d > ls[i]:
                d -= ls[i]
                i += 1
            p = pts[i].lerp(pts[i + 1], min(1.0, d / max(ls[i], 1e-9)))
            self.ball(p, r0 + (r1 - r0) * k / (n - 1), neg)

    def mesh(self, res, s=1.0):
        md = bpy.data.metaballs.new(P + "tmp_meta")
        md.resolution = md.render_resolution = res
        md.threshold = 0.6
        for kind, co, r, q, neg in self.e:
            el = md.elements.new(type=kind)
            el.co = co
            el.use_negative = neg
            if kind == "BALL":
                el.radius = r * s / _K
            else:
                base = max(r)
                el.radius = base * s / _K
                el.size_x, el.size_y, el.size_z = (v / base for v in r)
                el.rotation = q
        ob = bpy.data.objects.new(P + "tmp_meta", md)
        bpy.context.scene.collection.objects.link(ob)
        try:
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
            nv, nl, nf = len(me.vertices), len(me.loops), len(me.polygons)
            V = np.empty(nv * 3, dtype=np.float32)
            me.vertices.foreach_get("co", V)
            Nn = np.empty(nv * 3, dtype=np.float32)
            me.vertices.foreach_get("normal", Nn)
            L = np.empty(nl, dtype=np.int32)
            me.loops.foreach_get("vertex_index", L)
            S = np.empty(nf, dtype=np.int32)
            me.polygons.foreach_get("loop_total", S)
            bpy.data.meshes.remove(me)
        finally:
            bpy.data.objects.remove(ob)
            bpy.data.metaballs.remove(md)
        return V.reshape(-1, 3).astype(np.float64), Nn.reshape(-1, 3).astype(np.float64), L, S


def carve(mb, meta, res, seed, tint=0.5):
    V, Nn, L, S = meta.mesh(res)
    n = fbm(V * 16.0, 3, seed) - 0.5
    pit = smoothstep(0.68, 0.82, fbm(V * 38.0, 2, seed + 4))
    V = V + Nn * (n * 0.006 - pit * 0.004)[:, None]
    mb.add_raw(V, L, S, (tint, 0, 0, 1))


# ---- materials ---------------------------------------------------------------------------------------------------------------
class NT:
    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.t = self.m.node_tree
        self.t.nodes.clear()
        self.out = self.t.nodes.new("ShaderNodeOutputMaterial")

    def n(self, kind, ins=None, **props):
        nd = self.t.nodes.new("ShaderNode" + kind)
        for k, v in props.items():
            setattr(nd, k, v)
        for k, v in (ins or {}).items():
            sock = nd.inputs[k]
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, sock)
            else:
                sock.default_value = v
        return nd

    def math(self, op, a, b=None, clamp=False):
        ins = {0: a}
        if b is not None:
            ins[1] = b
        return self.n("Math", ins, operation=op, use_clamp=clamp).outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        return self.n("Mix", {0: fac, 6: a, 7: b}, data_type="RGBA", blend_type=blend).outputs[2]

    def ramp(self, fac, stops, interp="LINEAR"):
        r = self.n("ValToRGB", {"Fac": fac})
        r.color_ramp.interpolation = interp
        el = r.color_ramp.elements
        el[0].position, el[0].color = stops[0][0], (*stops[0][1], 1)
        el[1].position, el[1].color = stops[-1][0], (*stops[-1][1], 1)
        for pos, c in stops[1:-1]:
            e = el.new(pos)
            e.color = (*c, 1)
        return r.outputs[0]

    def noise(self, vec, scale, detail=4.0, rough=0.55):
        ins = {"Scale": scale, "Detail": detail, "Roughness": rough}
        if vec is not None:
            ins["Vector"] = vec
        return self.n("TexNoise", ins)

    def step(self, x, a, b, lo=0.0, hi=1.0):
        return self.n("MapRange", {0: x, 1: a, 2: b, 3: lo, 4: hi}, interpolation_type="SMOOTHSTEP").outputs[0]

    def lin(self, x, a, b, lo=0.0, hi=1.0):
        return self.n("MapRange", {0: x, 1: a, 2: b, 3: lo, 4: hi}).outputs[0]

    def pos(self):
        return self.n("NewGeometry").outputs["Position"]

    def scaled(self, vec, s):
        return self.n("Mapping", {"Vector": vec, "Scale": s}).outputs[0]

    def attr(self, name="h2"):
        a = self.n("Attribute", attribute_name=name)
        sp = self.n("SeparateColor", {0: a.outputs["Color"]})
        return sp.outputs[0], sp.outputs[1], sp.outputs[2]

    def bsdf(self, **ins):
        b = self.n("BsdfPrincipled", {k.replace("_", " "): v for k, v in ins.items()})
        self.t.links.new(b.outputs[0], self.out.inputs["Surface"])
        return b

    def bump(self, height, strength, dist, normal=None):
        ins = {"Height": height, "Strength": strength, "Distance": dist}
        if normal is not None:
            ins["Normal"] = normal
        return self.n("Bump", ins).outputs[0]


def _get(name, make):
    m = bpy.data.materials.get(name)
    return m if m is not None else make(name)


def mat_stone(name="MAT_h2_hearth_stone"):
    """The same smoke-aged limestone as the walls (MAT_h2_masonry_stone), a touch warmer."""
    def make(name):
        t = NT(name)
        tint, soot, _ = t.attr()
        pos = t.pos()
        big = t.noise(pos, 1.3, 3.0, 0.5).outputs["Fac"]
        med = t.noise(pos, 6.0, 5.0, 0.62).outputs["Fac"]
        fine = t.noise(pos, 70.0, 4.0, 0.7).outputs["Fac"]
        tone = t.math("ADD", t.math("ADD", t.math("MULTIPLY", tint, 0.26), t.math("MULTIPLY", med, 0.55)), 0.2)
        col = t.ramp(tone, [(0.22, (0.028, 0.025, 0.022)), (0.55, (0.060, 0.054, 0.045)), (0.9, (0.100, 0.088, 0.070))])
        col = t.mix(t.step(big, 0.52, 0.72, 0.0, 0.5), col, (0.066, 0.047, 0.029, 1))           # ochre iron staining
        col = t.mix(1.0, col, t.ramp(fine, [(0.3, (0.74, 0.74, 0.74)), (0.72, (1.12, 1.12, 1.12))]), "MULTIPLY")
        stainv = t.noise(t.scaled(pos, (3.0, 3.0, 0.5)), 2.0, 4.0, 0.6).outputs["Fac"]      # runs of damp and dirt down the face
        col = t.mix(t.step(stainv, 0.5, 0.75, 0.0, 0.6), col, (0.017, 0.016, 0.014, 1))
        z = t.n("SeparateXYZ", {0: pos}).outputs[2]
        band = t.math("MULTIPLY", t.step(z, 0.0, 0.95, 0.75, 0.0), t.lin(med, 0.2, 0.8, 0.35, 1.0))   # dirt and damp up from the floor
        col = t.mix(band, col, (0.011, 0.010, 0.0085, 1))
        ao = t.n("AmbientOcclusion", {"Distance": 0.07}, samples=4).outputs["AO"]
        col = t.mix(t.step(ao, 0.35, 0.95, 0.9, 0.0), col, (0.011, 0.010, 0.009, 1))         # grime packed into the carving
        sn = t.noise(t.scaled(pos, (5.0, 5.0, 0.9)), 1.0, 5.0, 0.65).outputs["Fac"]
        sf = t.math("MULTIPLY", soot, t.lin(sn, 0.25, 0.75, 0.55, 1.5))
        sf = t.step(sf, 0.05, 0.9)
        col = t.mix(sf, col, (0.009, 0.008, 0.0075, 1))
        g1 = t.noise(pos, 240.0, 2.0, 0.5).outputs["Fac"]
        g2 = t.noise(pos, 26.0, 4.0, 0.65).outputs["Fac"]
        hgt = t.math("ADD", t.math("ADD", t.math("MULTIPLY", fine, 0.5), t.math("MULTIPLY", g2, 0.7)), t.math("MULTIPLY", g1, 0.3))
        t.bsdf(Base_Color=col, Roughness=t.lin(sf, 0, 1, 0.9, 0.97), Normal=t.bump(hgt, 0.8, 0.009))
        return t.m
    return _get(name, make)


def mat_brick():
    """Fireback: dark red-brown brick, soot-black where the fire plays on it, the brick showing toward the edges."""
    def make(name):
        t = NT(name)
        tint, _, _ = t.attr()
        pos = t.pos()
        n = t.noise(pos, 30.0, 4.0, 0.6).outputs["Fac"]
        col = t.ramp(tint, [(0.1, (0.018, 0.011, 0.011)), (0.3, (0.045, 0.014, 0.008)), (0.9, (0.11, 0.035, 0.018))])
        col = t.mix(1.0, col, t.ramp(n, [(0.3, (0.7, 0.7, 0.7)), (0.7, (1.15, 1.15, 1.15))]), "MULTIPLY")
        ps = t.n("SeparateXYZ", {0: pos})
        dx = t.math("DIVIDE", ps.outputs[0], 1.9)
        dz = t.math("DIVIDE", t.math("SUBTRACT", ps.outputs[2], 0.9), 2.4)
        r = t.math("SQRT", t.math("ADD", t.math("MULTIPLY", dx, dx), t.math("MULTIPLY", dz, dz)))
        sn = t.noise(t.scaled(pos, (4.0, 4.0, 1.2)), 1.0, 5.0, 0.65).outputs["Fac"]
        sf = t.math("ADD", t.step(r, 0.4, 1.15, 1.0, 0.3), t.lin(sn, 0.0, 1.0, -0.3, 0.3), clamp=True)
        col = t.mix(sf, col, (0.006, 0.0055, 0.005, 1))
        t.bsdf(Base_Color=col, Roughness=t.lin(sf, 0, 1, 0.8, 0.96), Normal=t.bump(n, 0.7, 0.006))
        return t.m
    return _get("MAT_h2_hearth_brick", make)


def mat_mortar():
    def make(name):
        t = NT(name)
        _, soot, _ = t.attr()
        pos = t.pos()
        n = t.noise(pos, 60.0, 4.0, 0.6).outputs["Fac"]
        col = t.ramp(n, [(0.3, (0.030, 0.028, 0.025)), (0.75, (0.075, 0.07, 0.06))])
        col = t.mix(t.step(soot, 0.1, 0.7), col, (0.01, 0.01, 0.01, 1))
        t.bsdf(Base_Color=col, Roughness=0.95, Normal=t.bump(n, 0.6, 0.004))
        return t.m
    return _get("MAT_h2_hearth_mortar", make)


def mat_iron():
    def make(name):
        t = NT(name)
        pos = t.pos()
        n = t.noise(pos, 90.0, 3.0, 0.6).outputs["Fac"]
        rust = t.step(t.noise(pos, 13.0, 5.0, 0.7).outputs["Fac"], 0.5, 0.72)
        col = t.mix(rust, (0.028, 0.026, 0.025, 1), t.ramp(n, [(0.3, (0.07, 0.03, 0.014)), (0.7, (0.16, 0.07, 0.03))]))
        ash = t.step(t.noise(pos, 6.0, 4.0, 0.6).outputs["Fac"], 0.55, 0.8, 0.0, 0.5)
        col = t.mix(ash, col, (0.16, 0.15, 0.14, 1))
        metal = t.math("SUBTRACT", 1.0, t.math("MAXIMUM", rust, ash), clamp=True)
        hm = t.n("TexVoronoi", {"Vector": pos, "Scale": 55.0}).outputs["Distance"]
        hgt = t.math("ADD", t.math("MULTIPLY", hm, 1.0), t.math("MULTIPLY", n, 0.5))
        t.bsdf(Base_Color=col, Metallic=metal, Roughness=t.lin(rust, 0, 1, 0.48, 0.9), Normal=t.bump(hgt, 0.45, 0.004))
        return t.m
    return _get("MAT_h2_hearth_iron", make)


GLOW_RAMP = [(0.0, (0.35, 0.012, 0.001)), (0.45, (0.8, 0.07, 0.004)), (0.8, (1.0, 0.16, 0.012)), (1.0, (1.0, 0.30, 0.03))]


def _glow(t, heat, pattern, strength, lo=0.0, hi=1.0):
    k = t.math("MULTIPLY", heat, pattern, clamp=True)
    return t.ramp(t.lin(k, 0, 1, lo, hi), GLOW_RAMP), t.math("MULTIPLY", t.math("POWER", k, 2.0), strength)


def mat_wood():
    """Logs. h2: R = 0 bark / 0.5 split face / 1 end grain, G = char, B = heat. h2w: R = along, G = across, B = per-log."""
    def make(name):
        t = NT(name)
        kind, char, heat = t.attr()
        along, across, rnd = t.attr("h2w")
        pos = t.pos()
        wv = t.n("CombineXYZ", {0: t.math("MULTIPLY", along, 2.0), 1: t.math("MULTIPLY", across, 170.0), 2: t.math("MULTIPLY", rnd, 40.0)}).outputs[0]
        fib = t.noise(wv, 1.0, 4.0, 0.6).outputs["Fac"]
        bn = t.noise(pos, 38.0, 5.0, 0.65).outputs["Fac"]
        bark = t.ramp(bn, [(0.25, (0.012, 0.009, 0.007)), (0.55, (0.035, 0.026, 0.02)), (0.8, (0.075, 0.062, 0.05))])
        lichen = t.step(t.noise(pos, 9.0, 3.0, 0.6).outputs["Fac"], 0.62, 0.72, 0.0, 0.5)
        bark = t.mix(lichen, bark, (0.13, 0.14, 0.10, 1))
        split = t.ramp(fib, [(0.2, (0.20, 0.11, 0.045)), (0.5, (0.36, 0.22, 0.10)), (0.8, (0.50, 0.34, 0.17))])
        rings = t.math("SINE", t.math("ADD", t.math("MULTIPLY", across, 520.0), t.math("MULTIPLY", t.noise(pos, 20.0, 2.0).outputs["Fac"], 5.0)))
        end = t.mix(t.lin(rings, -1, 1, 0.0, 1.0), (0.17, 0.095, 0.04, 1), (0.40, 0.26, 0.12, 1))
        end = t.mix(t.step(across, 0.0, 0.035, 0.75, 0.0), end, (0.11, 0.05, 0.02, 1))           # dark heartwood
        col = t.mix(t.step(kind, 0.2, 0.3), bark, split)
        col = t.mix(t.step(kind, 0.7, 0.8), col, end)
        cv = t.n("CombineXYZ", {0: t.math("MULTIPLY", along, 58.0), 1: t.math("MULTIPLY", across, 80.0), 2: t.math("MULTIPLY", rnd, 9.0)}).outputs[0]
        wob = t.n("VectorMath", {0: t.noise(pos, 11.0, 3.0, 0.6).outputs["Color"], 3: 1.6}, operation="SCALE").outputs[0]
        cv = t.n("VectorMath", {0: cv, 1: wob}, operation="ADD").outputs[0]
        crk = t.n("TexVoronoi", {"Vector": cv, "Scale": 1.0, "Randomness": 1.0}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
        cn = t.noise(pos, 7.0, 4.0, 0.6).outputs["Fac"]
        cf = t.step(t.math("ADD", char, t.lin(cn, 0, 1, -0.22, 0.22)), 0.38, 0.58)
        deep = t.step(char, 0.72, 0.98)
        gap = t.math("MULTIPLY", t.step(crk, 0.0, 0.07, 1.0, 0.0), deep)                      # the checks between the blocks of char
        coal = t.mix(gap, (0.010, 0.009, 0.0085, 1), (0.003, 0.003, 0.003, 1))
        ashy = t.step(t.noise(pos, 17.0, 4.0, 0.7).outputs["Fac"], 0.58, 0.78, 0.0, 0.6)
        coal = t.mix(t.math("MULTIPLY", ashy, t.step(char, 0.7, 1.0)), coal, (0.035, 0.033, 0.031, 1))
        col = t.mix(cf, col, coal)
        pv = t.n("CombineXYZ", {0: t.math("MULTIPLY", along, 7.0), 1: t.math("MULTIPLY", across, 16.0), 2: t.math("MULTIPLY", rnd, 40.0)}).outputs[0]
        patch = t.step(t.noise(pv, 1.0, 4.0, 0.65).outputs["Fac"], 0.47, 0.66)             # where the log is alight: blotches, not a net
        seam = t.math("MULTIPLY", t.step(crk, 0.0, 0.06, 0.55, 0.0), t.step(t.noise(pos, 23.0, 3.0, 0.6).outputs["Fac"], 0.42, 0.6))
        pat = t.math("MULTIPLY", t.math("ADD", patch, seam, clamp=True), t.lin(t.noise(pos, 31.0, 3.0, 0.7).outputs["Fac"], 0.25, 0.8, 0.35, 1.15))
        ecol, estr = _glow(t, t.math("MULTIPLY", heat, cf), pat, 7.0)
        hgt = t.math("ADD", t.math("SUBTRACT", bn, t.math("MULTIPLY", gap, 0.8)), t.math("MULTIPLY", fib, 0.4))
        t.bsdf(Base_Color=col, Roughness=t.lin(cf, 0, 1, 0.78, 0.92), Emission_Color=ecol, Emission_Strength=estr,
               Normal=t.bump(hgt, 0.7, 0.006))
        return t.m
    return _get("MAT_h2_hearth_wood", make)


def mat_ash():
    def make(name):
        t = NT(name)
        _, _, heat = t.attr()
        pos = t.pos()
        n = t.noise(pos, 22.0, 6.0, 0.7).outputs["Fac"]
        col = t.ramp(n, [(0.25, (0.012, 0.011, 0.01)), (0.5, (0.07, 0.066, 0.062)), (0.8, (0.20, 0.195, 0.185))])
        cell = t.n("TexVoronoi", {"Vector": pos, "Scale": 60.0}).outputs["Distance"]
        pat = t.math("MULTIPLY", t.step(cell, 0.15, 0.5, 1.0, 0.0), t.step(t.noise(pos, 9.0, 3.0).outputs["Fac"], 0.42, 0.62))
        ecol, estr = _glow(t, heat, pat, 4.0, 0.0, 0.8)
        col = t.mix(t.math("MULTIPLY", heat, pat, clamp=True), col, (0.02, 0.008, 0.004, 1))
        hgt = t.math("ADD", n, t.math("MULTIPLY", t.noise(pos, 140.0, 3.0).outputs["Fac"], 0.3))
        t.bsdf(Base_Color=col, Roughness=1.0, Emission_Color=ecol, Emission_Strength=estr, Normal=t.bump(hgt, 0.8, 0.008))
        return t.m
    return _get("MAT_h2_hearth_ash", make)


def mat_ember():
    def make(name):
        t = NT(name)
        tint, _, heat = t.attr()
        pos = t.pos()
        n = t.noise(pos, 70.0, 4.0, 0.65).outputs["Fac"]
        crk = t.n("TexVoronoi", {"Vector": pos, "Scale": 90.0}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
        pat = t.math("ADD", t.step(crk, 0.0, 0.06, 1.0, 0.15), t.lin(n, 0.3, 0.8, -0.3, 0.5), clamp=True)
        ecol, estr = _glow(t, heat, pat, 10.0)
        col = t.mix(t.step(n, 0.6, 0.8, 0.0, 0.7), (0.007, 0.0065, 0.006, 1), (0.14, 0.135, 0.13, 1))
        t.bsdf(Base_Color=col, Roughness=0.95, Emission_Color=ecol, Emission_Strength=estr, Normal=t.bump(n, 0.8, 0.004))
        return t.m
    return _get("MAT_h2_hearth_ember", make)


def mat_spark():
    def make(name):
        t = NT(name)
        tint, _, _ = t.attr()
        t.bsdf(Base_Color=(0.0, 0.0, 0.0, 1), Emission_Color=t.ramp(tint, GLOW_RAMP), Emission_Strength=t.lin(tint, 0, 1, 30.0, 160.0))
        return t.m
    return _get("MAT_h2_hearth_spark", make)


def _clock(t):
    v = t.n("Value")
    v.name = "Time"
    v.outputs[0].default_value = 0.0
    try:
        fc = t.t.driver_add('nodes["Time"].outputs[0].default_value')
        fc.driver.expression = "frame / 24.0"
    except Exception:
        pass
    return v.outputs[0]


FLAME_RAMP = [(0.0, (1.0, 0.06, 0.004)), (0.3, (1.0, 0.17, 0.012)), (0.65, (1.0, 0.31, 0.03)), (1.0, (1.0, 0.47, 0.07))]


def _flame_out(t, flame, core, smoke, gain=1.0):
    """Emission + absorption for the flame, scatter for the smoke. Colours by hand: a blackbody goes pink under AgX."""
    colour = t.ramp(core, FLAME_RAMP)
    strength = t.math("MULTIPLY", flame, t.math("ADD", 0.16 * gain, t.math("MULTIPLY", t.math("POWER", core, 2.0), 15.0 * gain)))
    em = t.n("Emission", {"Color": colour, "Strength": strength})
    ab = t.n("VolumeAbsorption", {"Color": (0.30, 0.10, 0.03, 1), "Density": t.math("MULTIPLY", flame, 0.2)})
    smoke = t.math("MULTIPLY", smoke, t.math("SUBTRACT", 1.0, flame, clamp=True))      # no haze inside the flame itself
    sc = t.n("VolumeScatter", {"Color": (0.06, 0.055, 0.05, 1), "Density": smoke, "Anisotropy": 0.3})
    a1 = t.n("AddShader", {0: em.outputs[0], 1: ab.outputs[0]})
    a2 = t.n("AddShader", {0: a1.outputs[0], 1: sc.outputs[0]})
    t.t.links.new(a2.outputs[0], t.out.inputs["Volume"])


def mat_fire_procedural():
    """Flame tongues: noise stretched upward and warped, cut by a threshold that rises with height."""
    def make(name):
        t = NT(name)
        T = _clock(t)
        q = t.n("VectorMath", {0: t.pos(), 1: (FIRE[0], FIRE[1], 0.34)}, operation="SUBTRACT").outputs[0]
        qs = t.n("SeparateXYZ", {0: q})
        qx, qy, qz = qs.outputs[0], qs.outputs[1], qs.outputs[2]
        rise = t.n("CombineXYZ", {2: t.math("MULTIPLY", T, -1.0)}).outputs[0]

        def moving(vec, scale, speed):
            mv = t.n("VectorMath", {0: rise, 3: speed}, operation="SCALE").outputs[0]
            return t.n("VectorMath", {0: t.scaled(vec, scale), 1: mv}, operation="ADD").outputs[0]
        wn = t.noise(moving(q, (2.6, 2.6, 2.0), 2.4), 1.0, 2.0, 0.5).outputs["Color"]
        wv = t.n("VectorMath", {0: wn, 1: (0.5, 0.5, 0.5)}, operation="SUBTRACT").outputs[0]
        amp = t.math("ADD", 0.07, t.math("MULTIPLY", t.math("MAXIMUM", qz, 0.0), 0.30))
        q2 = t.n("VectorMath", {0: q, 1: t.n("VectorMath", {0: wv, 3: amp}, operation="SCALE").outputs[0]}, operation="ADD").outputs[0]
        n1 = t.noise(moving(q2, (5.2, 5.2, 1.25), 2.3), 1.0, 4.0, 0.62).outputs["Fac"]
        n2 = t.noise(moving(q2, (17.0, 17.0, 5.0), 9.0), 1.0, 2.0, 0.5).outputs["Fac"]
        nn = t.math("ADD", n1, t.math("MULTIPLY", t.math("SUBTRACT", n2, 0.5), 0.16))
        ex = t.math("POWER", t.math("DIVIDE", qx, 0.86), 2.0)
        ey = t.math("POWER", t.math("DIVIDE", qy, 0.40), 2.0)
        env = t.math("SUBTRACT", 1.0, t.math("ADD", ex, ey), clamp=True)
        htop = t.math("MULTIPLY", t.math("POWER", env, 0.55), 2.1)
        z2 = t.n("SeparateXYZ", {0: q2}).outputs[2]
        hrel = t.math("DIVIDE", t.math("MAXIMUM", z2, 0.0), t.math("MAXIMUM", htop, 0.02))
        f = t.math("SUBTRACT", t.math("SUBTRACT", t.math("MULTIPLY", nn, 1.55), 0.27), t.math("MULTIPLY", t.math("POWER", hrel, 1.25), 0.92))
        flame = t.math("MULTIPLY", t.step(f, 0.31, 0.37), t.step(qz, -0.16, -0.02))
        flame = t.math("MULTIPLY", flame, t.step(env, 0.0, 0.08))
        cool = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", hrel, 0.6), clamp=True)
        core = t.math("MULTIPLY", t.math("MULTIPLY", t.math("SUBTRACT", f, 0.31), 1.7, clamp=True), cool)
        sn = t.noise(moving(q2, (3.2, 3.2, 1.3), 0.8), 1.0, 4.0, 0.6).outputs["Fac"]
        region = t.math("MULTIPLY", t.step(hrel, 0.55, 1.4), t.step(t.math("ABSOLUTE", qx), 0.5, 1.5, 1.0, 0.0))
        region = t.math("MULTIPLY", region, t.step(qz, 2.6, 3.2, 1.0, 0.35))
        smoke = t.math("MULTIPLY", t.step(sn, 0.42, 0.72), region)
        _flame_out(t, flame, core, t.math("MULTIPLY", smoke, 0.5), gain=6.0)
        return t.m
    return _get("MAT_h2_hearth_fire", make)


FIRE_RAMP = [(0.0, (0.45, 0.008, 0.0)), (0.22, (1.0, 0.045, 0.0)), (0.5, (1.0, 0.14, 0.002)), (0.8, (1.0, 0.26, 0.008)), (1.0, (1.0, 0.40, 0.03))]
FIRE_K = dict(z0=0.45, zspan=2.4, base=0.75, glow=3.5, soak=2.5, smoke=0.02, lo=0.12, hi=0.62, gap=0.55, gain=1.8, n0=0.3, n1=0.7,
              sx=8.0, sy=1.2, sz=1.1, det=3.0, pw=2.0, e0=0.3, thr0=0.43, thrh=0.14, thre=0.4, soft=0.035, cw=0.2, warp=0.8)   # shading of the cached fire


def mat_fire_cache(noise=False):
    """Shades the Mantaflow grids as a wood fire. 'flame' (the burning fuel) is normalised and then broken up by upward-
    stretched, rising noise so the one soft cone becomes tongues with dark gaps and transparent, ragged rims; colour comes
    from a saturated ramp (red at the rims and tips, orange between, yellow only low down in the cores: AgX washes strong
    values to pink-white, so strength stays modest and the hue does the work); a little absorption darkens the thick parts.
    'density' is the smoke."""
    sfx = "_noise" if noise else ""
    K = FIRE_K

    def make(name):
        t = NT(name)
        fl = t.n("Attribute", attribute_name="flame" + sfx).outputs["Fac"]
        den = t.n("Attribute", attribute_name="density" + sfx).outputs["Fac"]
        T = _clock(t)
        P3 = t.n("VectorMath", {0: t.pos(), 1: (FIRE[0], FIRE[1], 0.0)}, operation="SUBTRACT").outputs[0]
        zz = t.n("SeparateXYZ", {0: P3}).outputs[2]
        hrel = t.step(zz, K["z0"], K["z0"] + K["zspan"])                      # 0 at the logs, 1 at the top of the plume
        rise = t.n("CombineXYZ", {2: t.math("MULTIPLY", T, -1.7)}).outputs[0]
        wv = t.noise(t.n("VectorMath", {0: t.scaled(P3, (2.0, 2.0, 1.1)), 1: t.n("VectorMath", {0: rise, 3: 0.6}, operation="SCALE").outputs[0]}, operation="ADD").outputs[0], 1.0, 2.0, 0.5).outputs["Color"]
        wv = t.n("VectorMath", {0: wv, 1: (0.5, 0.5, 0.5)}, operation="SUBTRACT").outputs[0]
        wamp = t.math("MULTIPLY", t.math("ADD", 0.25, hrel), K["warp"])
        Pw = t.n("VectorMath", {0: P3, 1: t.n("VectorMath", {0: wv, 3: wamp}, operation="SCALE").outputs[0]}, operation="ADD").outputs[0]
        nv = t.n("VectorMath", {0: t.scaled(Pw, (K['sx'], K['sy'], K['sz'])), 1: rise}, operation="ADD").outputs[0]
        nn = t.noise(nv, 1.0, K["det"], 0.55).outputs["Fac"]
        nv2 = t.n("VectorMath", {0: t.scaled(Pw, (K['sx'] * 3.0, K['sy'] * 2.0, K['sz'] * 2.6)), 1: t.n("VectorMath", {0: rise, 3: 2.2}, operation="SCALE").outputs[0]}, operation="ADD").outputs[0]
        n2 = t.noise(nv2, 1.0, 3.0, 0.55).outputs["Fac"]
        env = t.math("MAXIMUM", t.lin(fl, K["lo"], K["hi"], 0.0, 1.0), 0.0)
        thr = t.math("ADD", t.math("ADD", K["thr0"], t.math("MULTIPLY", hrel, K["thrh"])), t.math("MULTIPLY", t.math("SUBTRACT", 1.0, env, clamp=True), K["thre"]))
        val = t.math("SUBTRACT", t.math("ADD", nn, t.math("MULTIPLY", t.math("SUBTRACT", n2, 0.5), 0.25)), thr)
        body = t.step(val, 0.0, K["soft"])
        core = t.math("MULTIPLY", t.step(val, 0.0, K["cw"]), t.math("SUBTRACT", 1.0, t.math("MULTIPLY", hrel, K["base"])))
        colour = t.ramp(core, FIRE_RAMP)
        strength = t.math("MULTIPLY", body, t.math("MULTIPLY", t.math("ADD", K["e0"], t.math("MULTIPLY", t.math("POWER", core, K["pw"]), K["glow"])), K["gain"]))
        em = t.n("Emission", {"Color": colour, "Strength": strength})
        ab = t.n("VolumeAbsorption", {"Color": (0.22, 0.17, 0.15, 1), "Density": t.math("MULTIPLY", body, K["soak"])})
        smoke = t.math("MULTIPLY", t.math("MULTIPLY", den, K["smoke"]), t.math("SUBTRACT", 1.0, body, clamp=True))
        sc = t.n("VolumeScatter", {"Color": (0.05, 0.045, 0.04, 1), "Density": smoke, "Anisotropy": 0.3})
        a1 = t.n("AddShader", {0: em.outputs[0], 1: ab.outputs[0]})
        a2 = t.n("AddShader", {0: a1.outputs[0], 1: sc.outputs[0]})
        t.t.links.new(a2.outputs[0], t.out.inputs["Volume"])
        return t.m
    return _get("MAT_h2_hearth_fire_sim" + sfx, make)


# ---- parts -------------------------------------------------------------------------------------------------------------------
def build_floor(col, stone_m):
    mb = MB()
    rs = np.random.RandomState(nseed())
    for sx in (-1, 1):                                                # plinth kerb under the jambs and columns
        for a, b in splits(2.14, 3.3, 0.6, rs):
            block(mb, a, b, Y_KERB, Y_JAMB, 0.0, Z_KERB, sx=sx, r=0.018, chip=1.4)
    for a, b in splits(-2.14, 2.14, 0.9, rs):                         # the great hearth stone in the mouth of the fire
        block(mb, a, b, Y_KERB, Y_ORD, 0.0, Z_KERB, r=0.022, chip=1.5, lumpy=1.6)
    for a, b in splits(-2.0, 2.0, 0.8, rs):                           # firebox floor
        ymid = 6.45 + rs.uniform(-0.08, 0.08)
        block(mb, a, b, Y_ORD, ymid, 0.0, Z_FLOOR, r=0.012, lumpy=1.5)
        block(mb, a, b, ymid, Y_BACK + 0.05, 0.0, Z_FLOOR, r=0.012, lumpy=1.5)
    mb.build("HearthStone", col, stone_m, wn=True)


def build_jambs(col, stone_m, mortar_m):
    mb, core = MB(), MB()
    for sx in (-1, 1):
        rs = np.random.RandomState(nseed())
        for z0, z1 in courses(0.0, Z_SPRING, 0.30, 0.42, rs) + courses(Z_SPRING, Z_FR0, 0.30, 0.40, rs):
            low = z1 <= Z_SPRING + 1e-6
            xa = A_HALF + STEP if low else 2.5
            for a, b in splits(xa, X_JAMB, 0.55, rs, 0.3):            # face stones
                block(mb, a, b, Y_JAMB, Y_ORD, z0, z1, sx=sx)
            ya = Y_ORD if low else Y_ORD2 + 0.01
            for a, b in splits(ya, YW, 0.5, rs, 0.3):                 # cheek stones on the fire side
                block(mb, A_HALF, A_HALF + 0.32, a, b, z0, z1, sx=sx)
            for a, b in splits(Y_ORD, YW, 0.5, rs, 0.3):              # outer flank
                block(mb, X_JAMB - 0.32, X_JAMB, a, b, z0, z1, sx=sx)
        for (a, b, c, d, e, f) in ((2.158, 2.982, Y_JAMB + 0.018, YW, 0.0, Z_FR0 + 0.02), (2.018, 2.158, Y_ORD2 + 0.03, YW, 0.0, Z_FR0 + 0.02),
                                   (2.018, 2.158, Y_ORD + 0.018, Y_ORD2 + 0.03, 0.0, Z_SPRING)):
            plain_box(core, min(sx * a, sx * b), max(sx * a, sx * b), c, d, e, f)
    mb.build("Jambs", col, stone_m, wn=True)
    return core


def column_profile(rs):
    r0 = R_COL
    p = [(0.128, 0.46)]
    p += arc((0.128, 0.505), 0.032, -90, 90, 9)
    p += [(0.116, 0.545), (0.110, 0.56), (0.113, 0.578)]
    p += arc((0.113, 0.603), 0.021, -90, 90, 7)
    p += [(r0 + 0.003, 0.632), (r0, 0.66)]
    joints = sorted(rs.uniform(0.95, 2.85, 3))
    z = 0.70
    while z < 3.09:
        r = r0 - 0.006 * (z - 0.66) / 2.44
        near = [j for j in joints if abs(j - z) < 0.03]
        if near:
            j = near[0]
            p += [(r, j - 0.007), (r - 0.005, j), (r, j + 0.007)]
            joints.remove(j)
            z = j + 0.05
            continue
        p.append((r, z))
        z += 0.05
    rt = r0 - 0.006
    p += [(rt, 3.095)]
    p += arc((rt, 3.115), 0.018, -90, 90, 7)
    for k in range(9):
        u = k / 8
        p.append((rt - 0.008 + 0.072 * u ** 2.2, 3.137 + 0.355 * u))
    p += [(0.186, 3.497), (0.186, 3.508)]
    p += arc((0.186, 3.535), 0.027, -90, 90, 7)
    p += [(0.190, 3.575), (0.212, 3.598), (0.215, 3.61), (0.215, 3.648), (0.205, 3.66)]
    return p


def capital(mb, cx, cy, rs):
    """Stiff-leaf capital: two tiers of veined leaves carved round the bell, their tips curling out under the abacus."""
    z0, z1, rt = 3.137, 3.497, R_COL - 0.006
    ph = rs.uniform(0, 0.78)
    kn = rs.uniform(0.85, 1.2, 16)

    def bell(z):
        return rt + 0.072 * np.clip((z - z0) / (z1 - z0), 0, 1) ** 2.2

    def hfn(U, V):
        u = (V - z0) / (z1 - z0)
        H = np.zeros(U.shape)
        for tier, (b0, Lh, W, hmax, knob) in enumerate(((0.12, 0.86, 0.058, 0.017, 0.040), (0.0, 0.60, 0.050, 0.014, 0.026))):
            off = ph + tier * math.pi / 8
            k = np.floor((U - off + math.pi / 8) / (math.pi / 4))
            dth = (U - off) - k * (math.pi / 4)
            kk = kn[(k.astype(int) % 8) + 8 * tier]
            a = dth * bell(V)
            b = (u - b0) / Lh
            w = W * np.sin(np.pi * np.clip(b, 0, 1)) ** 0.5 * (1 + 0.17 * np.cos(b * np.pi * 9)) + 1e-6
            s = np.clip(1 - (a / w) ** 2, 0, 1)
            leaf = hmax * np.sqrt(s) * (0.45 + 0.55 * np.clip(b, 0, 1))
            leaf += 0.005 * np.exp(-(a / 0.0045) ** 2) * (s > 0)
            leaf += 0.0035 * np.cos((b * 8 - np.abs(a) / W * 3.2) * 2 * np.pi) * s
            leaf = np.where((b > 0) & (b < 1), leaf, 0.0)
            curl = knob * kk * np.exp(-((a / 0.027) ** 2 + ((b - 0.95) / 0.085) ** 2))
            curl -= 0.012 * np.exp(-((a / 0.009) ** 2 + ((b - 0.93) / 0.03) ** 2))              # the eye of the curl
            H = np.maximum(H, leaf + curl)
        return H + 0.003

    def mapf(th, z, h):
        r = bell(z) + h
        return np.stack([cx + r * np.cos(th), cy + r * np.sin(th), z], 1)
    relief(mb, math.pi / 2, math.pi / 2 + 2 * math.pi, z0 - 0.004, z1 + 0.004, 0.0038 / 0.14, hfn, mapf,
           float(np.clip(0.5 + rs.randn() * 0.12, 0.2, 0.85)), skirt=0.0, step_v=0.0038)


def build_columns(col, stone_m):
    mb, fol = MB(), MB()
    for sx in (-1, 1):
        rs = np.random.RandomState(nseed())
        block(mb, COLS[0] - 0.18, COLS[1] + 0.18, Y_KERB + 0.02, Y_JAMB + 0.0, Z_KERB, 0.46, sx=sx, r=0.016, chip=1.3)
        for cx in COLS:
            lathe(mb, column_profile(rs), sx * cx, Y_COL, 48, nseed(), float(np.clip(0.5 + rs.randn() * 0.15, 0.15, 0.9)))
            capital(fol, sx * cx, Y_COL, rs)
    mb.build("Columns", col, stone_m, wn=True)
    fol.build("Capitals", col, stone_m)


def build_arch(col, stone_m, ar):
    mb = MB()
    rs = np.random.RandomState(nseed())
    for (o0, dep, y0, y1, n) in ((0.0, D_IN, Y_ORD, Y_ORD2, 17), (STEP, D_OUT, Y_JAMB - 0.012, Y_ORD, 19)):
        w = rs.uniform(0.9, 1.1, n)
        w[n // 2] = 1.25                                              # the keystone
        cuts = ar.s_l + (ar.s_r - ar.s_l) * np.concatenate(([0.0], np.cumsum(w) / w.sum()))
        for i in range(n):
            sa, sb = cuts[i] + 0.004, cuts[i + 1] - 0.004

            def mapf(a, sa=sa, sb=sb, oo=o0, dep=dep, y0=y0, y1=y1):
                x, z = ar.at(sa + a[:, 0] * (sb - sa), oo + a[:, 1] * dep)
                return np.stack([x, y0 + a[:, 2] * (y1 - y0), z], 1)
            stone(mb, (sb - sa, dep, y1 - y0), mapf, nseed(), r=0.014)
    mb.build("Arch", col, stone_m, wn=True)

    ml = MB()
    s = np.arange(0.0, ar.total + 1e-6, 0.03)
    # a roll in the angle between the two orders, carried down both jambs; and a label over the outer order
    for (off, y, r, label) in ((STEP - 0.036, Y_ORD - 0.036, 0.042, False), (STEP + D_OUT + 0.012, Y_JAMB - 0.02, 0.032, True)):
        ss = s[(s >= ar.s_l - 0.02) & (s <= ar.s_r + 0.02)] if label else s
        x, z = ar.at(ss, off)
        path = np.stack([x, 0 * x + y, z], 1)
        nn = ar.normal(ss)
        e1 = np.stack([nn[:, 0], 0 * nn[:, 0], nn[:, 1]], 1)
        sc = 1.0 - 0.10 * np.exp(-((ss[:, None] - np.arange(0.2, ar.total, 0.47)[None, :]) / 0.006) ** 2).max(1)   # joints
        sweep(ml, path, circle_section(r, 16), scale=sc, e1=e1, col=(0.52, 0, 0, 1), seed=nseed(), rough=0.05)
    ml.build("ArchMouldings", col, stone_m)


def spandrel_h(ar):
    lim = STEP + D_OUT

    def db_of(U, V):
        off = ar.offset(U, V).reshape(U.shape)
        return np.minimum(np.minimum(off - lim, 2.5 - np.abs(U)), Z_FR0 - V), off
    gu, gv = np.meshgrid(np.linspace(0.3, 2.5, 110), np.linspace(Z_SPRING, Z_FR0, 70), indexing="ij")
    dbg, _ = db_of(gu, gv)
    k = np.unravel_index(dbg.argmax(), dbg.shape)
    cx, cz, R = gu[k], gv[k], dbg[k] - 0.115

    def hfn(U, V):
        db, off = db_of(U, V)
        H = roll(db - 0.06, 0.017) * 0.013 - 0.024 * smoothstep(0.082, 0.10, db)
        ax = np.abs(U)
        rc = np.hypot(ax - cx, V - cz)
        H += roll(rc - R, 0.017) * 0.022
        ins = rc < R - 0.012
        dl = np.full(U.shape, 9.0)
        for a in (90, 210, 330):
            lx, lz = cx + 0.46 * R * math.cos(math.radians(a)), cz + 0.46 * R * math.sin(math.radians(a))
            dl = np.minimum(dl, np.hypot(ax - lx, V - lz) - 0.44 * R)
        H -= np.where(ins, 0.022 * smoothstep(0.0, 0.014, -dl), 0.0)
        H += np.where(rc < 0.2 * R, 0.03 * np.sqrt(np.maximum(1 - (rc / (0.2 * R)) ** 2, 0)), 0.0)
        u, v = (ax + V) / math.sqrt(2), (ax - V) / math.sqrt(2)
        dia = np.maximum(np.cos(2 * np.pi * u / 0.085) * np.cos(2 * np.pi * v / 0.085), 0.0) ** 0.7
        H += 0.008 * dia * smoothstep(0.10, 0.125, db) * smoothstep(R + 0.02, R + 0.045, rc)
        return H

    def keep(U, V):
        off = ar.offset(U, V).reshape(U.shape)
        return off > lim - 0.035
    return hfn, keep


def frieze_h(U, V):
    n = 7
    half = 2.36
    cw = 2 * half / n
    i = np.clip(np.floor((U + half) / cw), 0, n - 1)
    lx = U - (-half + (i + 0.5) * cw)
    lz = V - (Z_FR1 + Z_FR2) / 2
    hw, hh = cw / 2, (Z_FR2 - Z_FR1) / 2
    db = np.minimum(hw - np.abs(lx), hh - np.abs(lz))
    H = roll(db - 0.030, 0.012) * 0.009 - 0.022 * smoothstep(0.045, 0.058, db)
    H -= 0.012 * (hw - np.abs(lx) < 0.003)                             # joints between the panel stones
    rc = np.hypot(lx, lz)
    R = 0.148
    H += roll(rc - R, 0.014) * 0.02
    dq = np.full(U.shape, 9.0)
    for cx, cz in ((0.064, 0), (-0.064, 0), (0, 0.064), (0, -0.064)):
        dq = np.minimum(dq, np.hypot(lx - cx, lz - cz) - 0.060)
    H -= np.where(rc < R - 0.012, 0.024 * smoothstep(0.0, 0.014, -dq), 0.0)
    th = np.arctan2(lz, lx)
    rose = (i % 2) == 0
    rb = 0.040 * (1 + 0.20 * np.cos(5 * th))
    boss = np.where(rc < rb, 0.034 * np.sqrt(np.maximum(1 - (rc / rb) ** 2, 0)) * (0.8 + 0.2 * np.cos(10 * th)), 0.0)
    sd = np.maximum(np.abs(lx) - 0.036, np.maximum(lz - 0.042, np.hypot(np.abs(lx) + 0.04, lz + 0.0) - 0.076))   # little heater shield
    shield = 0.03 * smoothstep(0.0, 0.01, -sd) + 0.008 * smoothstep(0.0, 0.03, -sd)
    H += np.where(rose, boss, shield)
    for sxx in (-1, 1):
        for szz in (-1, 1):
            dc = np.hypot(lx - sxx * (hw - 0.085), lz - szz * (hh - 0.075))
            H -= 0.012 * smoothstep(0.03, 0.02, dc)
    return H


def plaque_h(U, V):
    """The achievement: shield with a chevron between three roundels, a crown, two rampant lions, a motto ribbon."""
    de = np.minimum(PLQ_W - np.abs(U), np.minimum(V, PLQ_H - V))
    H = roll(de - 0.04, 0.022) * 0.018 - 0.024 * smoothstep(0.07, 0.09, de)
    fig = np.full(U.shape, -1.0)

    def put(h):
        nonlocal fig
        fig = np.maximum(fig, h)
    A = np.abs(U)                                                       # both lions at once, mirrored
    put(cap_h(A, V, (0.74, 0.50), (0.56, 0.93), 0.105, 0.12, 0.42))
    put(cap_h(A, V, (0.745, 0.47), (0.745, 0.47), 0.135, None, 0.40, 0.004))
    th = np.arctan2(V - 0.98, A - 0.585)
    dm = np.hypot(A - 0.585, V - 0.98)
    mane = cap_h(A, V, (0.60, 0.92), (0.57, 1.03), 0.135, 0.125, 0.45, 0.008)
    put(np.where(mane > 0, mane * (1 + 0.10 * np.sin(9 * th + 55 * dm) * np.sin(31 * dm)), mane))
    put(cap_h(A, V, (0.50, 1.14), (0.50, 1.14), 0.088, None, 0.55, 0.016))
    put(cap_h(A, V, (0.47, 1.125), (0.385, 1.11), 0.052, 0.04, 0.6, 0.02))
    put(cap_h(A, V, (0.46, 1.07), (0.40, 1.045), 0.028, 0.02, 0.6, 0.016))
    put(cap_h(A, V, (0.555, 1.215), (0.575, 1.245), 0.032, 0.014, 0.6, 0.012))
    put(cap_h(A, V, (0.50, 0.96), (0.375, 1.03), 0.044, 0.035, 0.62, 0.012))
    put(cap_h(A, V, (0.35, 1.045), (0.33, 1.05), 0.046, None, 0.6, 0.016))
    put(cap_h(A, V, (0.52, 0.86), (0.385, 0.80), 0.044, 0.035, 0.62, 0.012))
    put(cap_h(A, V, (0.36, 0.79), (0.34, 0.785), 0.046, None, 0.6, 0.016))
    put(cap_h(A, V, (0.70, 0.45), (0.52, 0.40), 0.075, 0.045, 0.55, 0.012))
    put(cap_h(A, V, (0.52, 0.40), (0.56, 0.22), 0.042, 0.032, 0.6, 0.012))
    put(cap_h(A, V, (0.56, 0.21), (0.46, 0.185), 0.034, 0.03, 0.6, 0.012))
    put(cap_h(A, V, (0.78, 0.44), (0.88, 0.30), 0.068, 0.04, 0.5, 0.0))
    put(cap_h(A, V, (0.88, 0.30), (0.80, 0.17), 0.038, 0.03, 0.55, 0.0))
    put(cap_h(A, V, (0.80, 0.165), (0.70, 0.15), 0.032, 0.028, 0.55, 0.0))
    tail = [(0.83, 0.55), (0.93, 0.66), (0.945, 0.85), (0.87, 1.0), (0.905, 1.12)]
    for a, b in zip(tail[:-1], tail[1:]):
        put(cap_h(A, V, a, b, 0.023, None, 0.75, 0.0))
    put(cap_h(A, V, (0.905, 1.13), (0.90, 1.19), 0.04, 0.022, 0.6, 0.004))
    # shield
    w, ymid, top, Rr = 0.27, 0.74, 1.02, 0.60
    lower = np.maximum(np.maximum(np.hypot(A + (Rr - w), V - ymid) - Rr, V - ymid), -1.0)
    upper = np.maximum(A - w, np.maximum(V - top, ymid - V))
    sd = np.minimum(lower, upper)
    sh = 0.034 * smoothstep(0.0, 0.018, -sd) + 0.014 * smoothstep(0.0, 0.26, -sd)
    chev = np.abs(A * 0.85 + (V - 0.60) - 0.10) < 0.042
    sh += np.where(chev & (sd < -0.035), 0.009, 0.0)
    for cx, cy in ((0.135, 0.89), (0.0, 0.40)):
        dr = np.hypot(A - cx, V - cy)
        sh += np.where((dr < 0.05) & (sd < -0.02), 0.014 * np.sqrt(np.maximum(1 - (dr / 0.05) ** 2, 0)), 0.0)
    put(np.where(sd < 0, sh, -1.0))
    # crown
    put(np.where((A < 0.21) & (V > 1.055) & (V < 1.115), 0.026 + 0.006 * np.cos(A * 60), -1.0))
    for cx in (0.0, 0.095, 0.19):
        put(cap_h(A, V, (cx, 1.11), (cx, 1.17), 0.022, 0.012, 0.8, 0.012))
        put(cap_h(A, V, (cx, 1.185), (cx, 1.185), 0.026, None, 0.75, 0.014))
    # ribbon
    yc = 0.105 + 0.028 * np.sin(U * 9.0)
    rib = (np.abs(V - yc) < 0.047) & (A < 0.60)
    put(np.where(rib, 0.016 + 0.008 * np.cos((V - yc) / 0.047 * 1.3) + 0.004 * np.sin(U * 9.0 + 1.5), -1.0))
    put(cap_h(A, V, (0.63, 0.10), (0.63, 0.10), 0.05, None, 0.5, 0.004))
    H = np.where(fig >= 0, -0.024 + 0.006 + fig, H)
    eye = np.hypot(A - 0.478, V - 1.163)
    H -= 0.010 * smoothstep(0.014, 0.006, eye)
    return H


def build_frieze(col, stone_m, mortar_core, ar):
    mb, rl = MB(), MB()
    plan = [(-X_FRIEZE, YW), (-X_FRIEZE, Y_FRIEZE), (X_FRIEZE, Y_FRIEZE), (X_FRIEZE, YW)]
    arch_prof = [(-0.215, Z_FR0), (-0.02, Z_FR0), (-0.006, Z_FR0 + 0.004), (0.0, Z_FR0 + 0.016), (0.0, Z_FR0 + 0.05)]
    arch_prof += arc((0.0, Z_FR0 + 0.072), 0.022, -90, 90, 7)
    arch_prof += [(-0.008, Z_FR0 + 0.105), (-0.012, Z_FR1 - 0.005), (-0.03, Z_FR1), (-0.08, Z_FR1)]
    moulding(mb, plan, arch_prof, nseed())
    cor = [(-0.08, Z_FR2), (-0.012, Z_FR2), (-0.008, Z_FR2 + 0.012)]
    cor += [(0.0 + 0.045 * (1 - math.cos(a)), Z_FR2 + 0.02 + 0.07 * math.sin(a)) for a in np.radians(np.linspace(0, 90, 7))]
    cor += [(0.05, Z_FR2 + 0.105)]
    cor += arc((0.062, Z_FR2 + 0.135), 0.03, -100, 80, 8)
    cor += [(0.062, Z_FR2 + 0.175), (0.095, Z_FR2 + 0.19), (0.10, Z_FR2 + 0.20), (0.10, Z_FR3 - 0.012), (0.09, Z_FR3), (-0.16, Z_FR3)]
    moulding(mb, plan, cor, nseed())
    rs = np.random.RandomState(nseed())
    for sx in (-1, 1):                                                # plain stones of the frieze round the carved panels
        block(mb, 2.36, X_FRIEZE - 0.012, Y_FRIEZE + 0.012, Y_FRIEZE + 0.30, Z_FR1, Z_FR2, sx=sx, gap=0.003)
        for a, b in splits(Y_FRIEZE + 0.30, YW, 0.6, rs):
            block(mb, X_FRIEZE - 0.30, X_FRIEZE - 0.012, a, b, Z_FR1, Z_FR2, sx=sx, gap=0.003)
    mb.build("Frieze", col, stone_m, wn=True)

    relief(rl, -2.36, 2.36, Z_FR1, Z_FR2, 0.005, frieze_h, lambda u, v, h: np.stack([u, Y_FRIEZE + 0.012 - h, v], 1), 0.56)
    hfn, keep = spandrel_h(ar)
    relief(rl, -2.5, 2.5, Z_SPRING - 0.02, Z_FR0 + 0.01, 0.007, hfn, lambda u, v, h: np.stack([u, Y_JAMB + 0.006 - h, v], 1), 0.47, keep=keep)
    relief(rl, -PLQ_W, PLQ_W, 0.0, PLQ_H, 0.005, plaque_h,
           lambda u, v, h: np.stack([u, hood_fy(PLQ_Z0 + v) - 0.03 - h, PLQ_Z0 + v], 1), 0.6, skirt=0.08)
    rl.build("Carving", col, stone_m)
    plain_box(mortar_core, -X_FRIEZE + 0.03, X_FRIEZE - 0.03, Y_FRIEZE + 0.035, YW, Z_FR0 + 0.03, Z_FR3 - 0.01)


def build_hood(col, stone_m, core):
    mb = MB()
    rs = np.random.RandomState(nseed())
    T = 0.24
    g = 0.004
    cs = courses(HOOD_Z0, PLQ_Z0, 0.28, 0.36, rs) + courses(PLQ_Z0, PLQ_Z0 + PLQ_H, 0.27, 0.33, rs) + courses(PLQ_Z0 + PLQ_H, HOOD_Z1, 0.27, 0.36, rs)
    for z0, z1 in cs:
        zm = (z0 + z1) / 2
        xs = hood_xs(zm)
        inplq = z0 >= PLQ_Z0 - 1e-6 and z1 <= PLQ_Z0 + PLQ_H + 1e-6
        runs = [(-xs, -PLQ_W - 0.006, True, False), (PLQ_W + 0.006, xs, False, True)] if inplq else [(-xs, xs, True, True)]
        for xa, xb, le, re in runs:
            pieces = splits(xa, xb, 0.62, rs, 0.3)
            for k, (j0, j1) in enumerate(pieces):
                first, last = le and k == 0, re and k == len(pieces) - 1

                def mapf(a, j0=j0, j1=j1, first=first, last=last, z0=z0, z1=z1):
                    z = z0 + g + a[:, 1] * (z1 - z0 - 2 * g)
                    xl = -hood_xs(z) if first else j0 + g
                    xr = hood_xs(z) if last else j1 - g
                    return np.stack([xl + a[:, 0] * (xr - xl), hood_fy(z) + a[:, 2] * T, z], 1)
                stone(mb, (j1 - j0, z1 - z0, T), mapf, nseed(), r=0.013)
        for sx in (-1, 1):                                            # flanks
            ya = hood_fy(zm) + T
            pieces = splits(ya, YW, 0.6, rs, 0.3)
            for k, (j0, j1) in enumerate(pieces):
                def mapf(a, j0=j0, j1=j1, k=k, z0=z0, z1=z1, sx=sx):
                    z = z0 + g + a[:, 1] * (z1 - z0 - 2 * g)
                    yl = hood_fy(z) + T + g if k == 0 else j0 + g
                    return np.stack([sx * (hood_xs(z) - a[:, 2] * T), yl + a[:, 0] * (j1 - g - yl), z], 1)
                stone(mb, (j1 - j0, z1 - z0, T), mapf, nseed(), r=0.013)
    xt, yt = hood_xs(HOOD_Z1), hood_fy(HOOD_Z1)                        # moulded cap at the eaves
    cap = [(0.0, HOOD_Z1), (0.0, HOOD_Z1 + 0.02), (0.02, HOOD_Z1 + 0.04)]
    cap += arc((0.03, HOOD_Z1 + 0.075), 0.03, -90, 90, 7)
    cap += [(0.035, HOOD_Z1 + 0.12), (0.06, HOOD_Z1 + 0.14), (0.065, HOOD_Z1 + 0.15), (0.065, Z_TOP - 0.01), (0.055, Z_TOP), (-0.3, Z_TOP)]
    moulding(mb, [(-xt, YW), (-xt, yt), (xt, yt), (xt, YW)], cap, nseed(), joint=0.7)
    mb.build("Hood", col, stone_m, wn=True)
    e = 0.018                                                         # mortar core behind the joints
    V = []
    for z in (HOOD_Z0 - 0.01, Z_TOP - 0.02):
        zz = min(z, HOOD_Z1)
        xs, yf = hood_xs(zz) - e, hood_fy(zz) + e
        V += [(-xs, yf, z), (xs, yf, z), (xs, YW, z), (-xs, YW, z)]
    V = np.array(V)
    F = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    core.add(V, _orient(V, F, V.mean(0)), (0.3, 0, 0, 1))


def _gargoyle(meta, rs, s=1.0, tongue=True, body=True):
    """A horned, bat-eared head (local +y out of the wall, +z up), with hunched shoulders and claws if body."""
    def v(x, y, z):
        return (x * s, y * s, z * s)
    meta.ell(v(0, 0.07, 0.02), (0.088 * s, 0.10 * s, 0.095 * s))
    meta.ell(v(0, 0.165, -0.015), (0.06 * s, 0.075 * s, 0.042 * s))
    meta.ell(v(0, 0.15, -0.092), (0.052 * s, 0.062 * s, 0.026 * s))
    meta.ell(v(0, 0.19, -0.056), (0.04 * s, 0.055 * s, 0.02 * s), neg=True)
    if tongue:
        meta.chain([v(0, 0.14, -0.075), v(0, 0.21, -0.085), v(0.004, 0.245, -0.115)], 0.017 * s, 0.012 * s)
    meta.ball(v(0, 0.222, 0.004), 0.024 * s)
    for sx in (-1, 1):
        k = rs.uniform(0.85, 1.2)
        meta.chain([v(sx * 0.016, 0.142, 0.058), v(sx * 0.05, 0.128, 0.074), v(sx * 0.082, 0.098, 0.07)], 0.024 * s, 0.02 * s)
        meta.ball(v(sx * 0.042, 0.152, 0.03), 0.024 * s, neg=True)
        meta.ball(v(sx * 0.041, 0.137, 0.031), 0.0135 * s)
        meta.ball(v(sx * 0.02, 0.228, -0.004), 0.014 * s)
        meta.ball(v(sx * 0.068, 0.115, -0.012), 0.032 * s)
        meta.chain([v(sx * 0.085, 0.05, 0.05), v(sx * 0.13, 0.03, 0.09), v(sx * 0.165 * k, 0.015, 0.14 * k)], 0.03 * s, 0.009 * s)
        meta.chain([v(sx * 0.045, 0.065, 0.10), v(sx * 0.07, 0.05, 0.16), v(sx * 0.105, 0.045, 0.21 * k), v(sx * 0.12, 0.07, 0.25 * k)],
                   0.028 * s, 0.008 * s)
        meta.ball(v(sx * 0.026, 0.205, -0.047), 0.010 * s)
        if body:
            meta.ell(v(sx * 0.11, 0.0, -0.11), (0.075 * s, 0.085 * s, 0.085 * s))
            meta.chain([v(sx * 0.15, 0.02, -0.14), v(sx * 0.16, 0.10, -0.20), v(sx * 0.10, 0.13, -0.27)], 0.04 * s, 0.03 * s)   # arm
            for f in (-0.03, 0.0, 0.03):                              # claws over the edge
                meta.chain([v(sx * (0.10 + f), 0.14, -0.27), v(sx * (0.10 + f * 1.3), 0.185, -0.30), v(sx * (0.10 + f * 1.4), 0.195, -0.335)],
                           0.014 * s, 0.007 * s)
            meta.chain([v(sx * 0.07, 0.03, -0.25), v(sx * 0.10, 0.11, -0.22), v(sx * 0.085, 0.10, -0.31)], 0.05 * s, 0.035 * s)   # folded leg
            meta.chain([v(sx * 0.10, -0.06, -0.02), v(sx * 0.20, -0.09, 0.10), v(sx * 0.22, -0.10, 0.24 * k)], 0.035 * s, 0.012 * s)  # wing arm
            meta.ell(v(sx * 0.17, -0.10, 0.02), (0.07 * s, 0.022 * s, 0.15 * s))
    if body:
        meta.ell(v(0, -0.02, -0.16), (0.12 * s, 0.10 * s, 0.14 * s))


def build_grotesques(col, stone_m):
    mb = MB()
    rs = np.random.RandomState(nseed())
    for sx in (-1, 1):                                                # crouching on the shelf at the hood corners
        ang = sx * math.radians(38)
        M = Matrix.Translation((sx * 2.80, 5.705, Z_FR3 + 0.335)) @ Matrix.Rotation(math.pi, 4, "Z") @ Matrix.Rotation(-ang, 4, "Z") \
            @ Matrix.Rotation(math.radians(-14), 4, "X")
        meta = Meta(M)
        _gargoyle(meta, rs, 0.92, tongue=sx > 0, body=True)
        carve(mb, meta, 0.008, nseed(), 0.45 + 0.1 * sx)
    M = Matrix.Translation((0.0, Y_JAMB + 0.02, 3.40)) @ Matrix.Rotation(math.pi, 4, "Z") @ Matrix.Rotation(math.radians(-6), 4, "X")
    meta = Meta(M)                                                    # the mask on the keystone
    _gargoyle(meta, rs, 0.84, tongue=False, body=False)
    carve(mb, meta, 0.007, nseed(), 0.5)
    mb.build("Grotesques", col, stone_m)


def build_fireback(col, brick_m, stone_m, core):
    mb = MB()
    rs = np.random.RandomState(nseed())
    n, Wc = 3, 0.072
    c45 = math.sqrt(0.5)
    for ox in range(-48, 49):
        for oy in range(-48, 49):
            m = (ox - oy) % (2 * n)
            if m == 0:
                cx, cy, lu, lv = (ox + n / 2) * Wc, (oy + 0.5) * Wc, n * Wc, Wc
            elif m == 2 * n - 1:
                cx, cy, lu, lv = (ox + 0.5) * Wc, (oy + n / 2) * Wc, Wc, n * Wc
            else:
                continue
            wx, wz = (cx - cy) * c45, (cx + cy) * c45 + 1.9
            if abs(wx) > 2.2 or wz < -0.05 or wz > 3.72:
                continue
            horiz = m == 0
            dy = rs.uniform(-0.004, 0.004)

            def mapf(a, cx=cx, cy=cy, lu=lu, lv=lv, dy=dy):
                u = cx + (a[:, 0] - 0.5) * (lu - 0.009)
                v = cy + (a[:, 1] - 0.5) * (lv - 0.009)
                return np.stack([(u - v) * c45, Y_BACK + dy + a[:, 2] * 0.05, (u + v) * c45 + 1.9], 1)
            stone(mb, (lu - 0.009, lv - 0.009, 0.05), mapf, nseed(), r=0.006, step=0.08, seg=1, chip=1.2,
                  tint=float(np.clip(0.5 + rs.randn() * 0.2 + (0.05 if horiz else -0.05), 0.05, 0.95)))
    mb.build("Fireback", col, brick_m)
    plain_box(core, -2.3, 2.3, Y_BACK + 0.012, YW, 0.0, 3.8)
    th = MB()                                                         # the throat: sooted stones closing the firebox above the arch
    for a, b in splits(-2.0, 2.0, 1.0, rs):
        block(th, a, b, Y_ORD2 + 0.01, Y_BACK + 0.03, 3.62, 3.84, r=0.012)
    th.build("Throat", col, stone_m)


def ash_height(x, y):
    win = smoothstep(0.0, 0.22, np.minimum(np.minimum(x + 1.9, 1.9 - x), np.minimum(y - 6.0, 6.95 - y)))
    heap = 0.035 + 0.085 * np.exp(-(x / 0.95) ** 2 - ((y - 6.42) / 0.33) ** 2)
    p = np.stack([np.ravel(x) * 5.0, np.ravel(y) * 5.0, 0 * np.ravel(x)], 1)
    lumps = (fbm(p, 4, 301) - 0.5).reshape(np.shape(x)) * 0.05 + (fbm(p * 6.0, 3, 302) - 0.5).reshape(np.shape(x)) * 0.012
    return Z_FLOOR - 0.006 + win * (heap + lumps)


def fire_dist(V):
    """Distance from the hot line through the pile."""
    x = np.clip(V[:, 0], -0.6, 0.6)
    return np.sqrt((V[:, 0] - x) ** 2 + (V[:, 1] - FIRE[1]) ** 2 * 1.3 + (V[:, 2] - FIRE[2]) ** 2)


def build_ash(col):
    mb = MB()
    relief(mb, -1.9, 1.9, 6.0, 6.95, 0.009, lambda U, V: ash_height(U, V), lambda u, v, h: np.stack([u, v, h], 1), 0.5, skirt=0.0)
    ob = mb.build("AshBed", col, mat_ash(), soot=False)
    me = ob.data
    V = np.concatenate(mb.v)
    heat = smoothstep(0.55, 0.12, np.hypot(V[:, 0] / 1.6, V[:, 1] - FIRE[1])) * smoothstep(0.38, 0.68, fbm(V * 7.0, 3, 311))
    C = np.concatenate(mb.c)
    C[:, 2] = np.clip(heat, 0, 1)
    me.color_attributes["h2"].data.foreach_set("color", C.astype(np.float32).ravel())

    rs = np.random.RandomState(nseed())
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
    bm.verts.ensure_lookup_table()
    S = np.array([v.co[:] for v in bm.verts])
    F = np.array([[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    em = MB()
    for i in range(420):                                              # ember and charcoal lumps
        x = float(np.clip(rs.randn() * 0.45, -1.3, 1.3))
        y = float(np.clip(FIRE[1] + rs.randn() * 0.17, 6.12, 6.85))
        size = rs.uniform(0.008, 0.03) * np.array([rs.uniform(0.7, 1.6), rs.uniform(0.6, 1.2), rs.uniform(0.45, 0.9)])
        Rm = np.array(Matrix.Rotation(rs.uniform(0, 6.28), 3, "Z") @ Matrix.Rotation(rs.uniform(-0.5, 0.5), 3, "X"))
        d = 1.0 + 1.5 * (vnoise(S * 3.1 + rs.uniform(-9, 9, 3), 320 + i) - 0.5)
        z = float(ash_height(np.array([x]), np.array([y]))[0]) + size[2] * 0.35
        V = (S * d[:, None] * size) @ Rm.T + np.array([x, y, z])
        near = math.exp(-(x / 0.6) ** 2 - ((y - FIRE[1]) / 0.22) ** 2)
        heat = float(np.clip(near * rs.uniform(0.0, 1.5) - 0.3, 0, 1))
        em.add(V, _orient(V, F, V.mean(0)), (rs.rand(), 0, heat, 1))
    em.build("Embers", col, mat_ember(), soot=False, smooth=False)

    sp = MB()                                                         # sparks carried up in the draught
    for i in range(46):
        u = rs.rand() ** 2.0
        x, y, z = rs.randn() * (0.22 + 0.25 * u), FIRE[1] + rs.randn() * 0.1, 0.55 + 2.2 * u
        size = rs.uniform(0.0012, 0.003)
        dirn = np.array([rs.randn() * 0.35, rs.randn() * 0.2, 1.0])
        dirn /= np.linalg.norm(dirn)
        a = np.cross(dirn, (1.0, 0.0, 0.0))
        a /= np.linalg.norm(a)
        b = np.cross(dirn, a)
        Rm = np.stack([a, b, dirn], 1)
        V = (S * np.array([size, size, size * rs.uniform(2.5, 7.0)])) @ Rm.T + np.array([x, y, z])
        sp.add(V, _orient(V, F, V.mean(0)), (rs.rand() * (1 - 0.6 * u), 0, 1, 1))
    sp.build("Sparks", col, mat_spark(), soot=False)


def log(mb, p0, p1, R, seed, kind="round", face=None):
    rs = np.random.RandomState(seed)
    p0, p1 = np.array(p0, dtype=np.float64), np.array(p1, dtype=np.float64)
    axis = p1 - p0
    L = np.linalg.norm(axis)
    t = axis / L
    a = np.cross(t, (0.0, 0.0, 1.0))
    a /= np.linalg.norm(a)
    b = np.cross(t, a)
    na, ns = 88, max(8, int(L / 0.008))
    th = np.linspace(0, 2 * np.pi, na, endpoint=False)
    s = np.linspace(0, L, ns)
    TH, Sg = np.meshgrid(th, s, indexing="xy")                       # (ns, na)
    ct, st = np.cos(TH), np.sin(TH)
    o = rs.uniform(-30, 30, 3)
    Rl = R * (1 + 0.10 * (fbm(np.stack([ct.ravel() * 0.9, st.ravel() * 0.9, Sg.ravel() * 2.5], 1) + o, 3, seed) - 0.5)).reshape(TH.shape)
    Rl = Rl * (1.0 + 0.08 * (Sg / L - 0.5))
    for _ in range(rs.randint(0, 3)):                                 # knots and branch stubs
        tk, sk = rs.uniform(0, 6.28), rs.uniform(0.15, 0.85) * L
        dth = np.angle(np.exp(1j * (TH - tk)))
        Rl += 0.032 * np.exp(-((dth * R) ** 2 + (Sg - sk) ** 2) / 0.022 ** 2)
    wood = np.zeros(TH.shape, dtype=bool)
    r = Rl.copy()
    if kind != "round":
        up_ang = 1.5 * math.pi                                        # theta of straight up (b points down for a log along x)
        planes = [(rs.uniform(0, 6.28) if face is None else up_ang, 0.12 * R)] if kind == "half" else None
        if kind == "quarter":
            ph = rs.uniform(0, 6.28) if face is None else up_ang - math.radians(50)
            planes = [(ph, 0.05 * R), (ph + math.radians(100), 0.05 * R)]
        for ph, d0 in planes:
            cc = np.cos(TH - ph)
            lim = np.where(cc > 1e-3, d0 / np.maximum(cc, 1e-3), 1e9)
            cut = lim < r
            r = np.where(cut, lim, r)
            wood |= cut
    P3 = np.stack([ct.ravel() * R * 115, st.ravel() * R * 115, Sg.ravel() * 13.0], 1) + o
    furrow = (1.0 - np.abs(2.0 * fbm(P3, 3, seed + 1) - 1.0)).reshape(TH.shape) ** 2.5
    plates = (fbm(P3 * 3.1, 2, seed + 2) - 0.5).reshape(TH.shape)
    bark_d = -0.006 * furrow + 0.003 * plates
    fibre = (fbm(np.stack([ct.ravel() * R * 420, st.ravel() * R * 420, Sg.ravel() * 6.0], 1) + o, 3, seed + 3) - 0.5).reshape(TH.shape)
    r = r + np.where(wood, 0.004 * fibre, bark_d)
    cen = p0[None, None, :] + Sg[..., None] * t
    V = (cen + (r * ct)[..., None] * a + (r * st)[..., None] * b).reshape(-1, 3)
    idx = np.arange(ns * na).reshape(ns, na)
    nxt = np.roll(idx, -1, axis=1)
    F = np.stack([idx[:-1], nxt[:-1], nxt[1:], idx[1:]], -1).reshape(-1, 4)
    F = _orient(V, F, np.repeat((p0[None, :] + s[:-1, None] * t), na, axis=0))
    d = fire_dist(V)
    nz = fbm(V * 6.0, 3, seed + 5)
    char = np.clip(smoothstep(0.95, 0.42, d) + (nz - 0.5) * 0.35, 0, 1)
    heat = np.clip(smoothstep(0.34, 0.08, d) * smoothstep(0.35, 0.7, nz) * 1.3, 0, 1)
    C = np.zeros((len(V), 4))
    C[:, 0] = np.where(wood.ravel(), 0.5, 0.0)
    C[:, 1], C[:, 2], C[:, 3] = char, heat, 1
    W = np.zeros((len(V), 4))
    W[:, 0] = Sg.ravel()
    W[:, 1] = (TH * R).ravel()
    W[:, 2] = rs.rand()
    mb.add(V, F, C, W)
    for ring, pc, sgn in ((idx[0], p0, -1.0), (idx[-1], p1, 1.0)):   # sawn ends with their rings
        ringv = V[ring]
        c = ringv.mean(0)
        nr = 7
        tilt = rs.uniform(-0.12, 0.12, 2)
        Vs, ws = [], []
        for k in range(1, nr + 1):
            f = 1.0 - 0.97 * k / nr
            pv = c + (ringv - c) * f
            rad = np.linalg.norm(pv - c, axis=1)
            push = 0.006 * (1 - f) + (tilt[0] * ((pv - c) @ a) + tilt[1] * ((pv - c) @ b)) + 0.002 * (fbm(pv * 90.0, 2, seed + 9) - 0.5)
            Vs.append(pv + sgn * t * push[:, None])
            ws.append(rad)
        Ve = np.concatenate(Vs)
        ie = np.arange(nr * na).reshape(nr, na)
        base_ring = ring - 0                                         # indices in this log's own vertex block
        nV = len(V)
        loops_idx = ie + nV
        Fq = [np.stack([base_ring, np.roll(base_ring, -1), np.roll(loops_idx[0], -1), loops_idx[0]], -1)]
        for k in range(nr - 1):
            Fq.append(np.stack([loops_idx[k], np.roll(loops_idx[k], -1), np.roll(loops_idx[k + 1], -1), loops_idx[k + 1]], -1))
        Fq = np.concatenate(Fq)
        allV = np.concatenate([V, Ve])
        Fq = _orient(allV, Fq, c - sgn * t * 0.05)
        de = fire_dist(Ve)
        Ce = np.zeros((len(Ve), 4))
        Ce[:, 0] = 1.0
        Ce[:, 1] = np.clip(smoothstep(0.95, 0.42, de) + (fbm(Ve * 6.0, 3, seed + 5) - 0.5) * 0.35, 0, 1)
        Ce[:, 2] = 0.0
        Ce[:, 3] = 1
        We = np.zeros((len(Ve), 4))
        We[:, 1] = np.concatenate(ws)
        We[:, 2] = rs.rand()
        # the end rings ride in the same island: append and remap
        off0 = mb.n - nV
        mb.v.append(Ve)
        mb.c.append(Ce)
        mb.w.append(We)
        mb.loops.append((Fq + off0).ravel())
        mb.sizes.append(np.full(len(Fq), 4, dtype=np.int64))
        mb.loops.append(loops_idx[-1] + off0)                         # the pith closes the end
        mb.sizes.append(np.array([na], dtype=np.int64))
        mb.n += len(Ve)
        V = allV


ZBAR, SINK = 0.398, 0.004                                          # top of the firedog billet bars; how far a log beds into what carries it
ASH_UP = {"w": 0.168, "e": 0.175}                                  # ash-bed height under the spare billets (measured)


def _valley(c1, r1, c2, r2, r):
    """Centre (y, z) of a log of radius r resting in the valley between two logs lying below it (bedded SINK into each)."""
    d1, d2 = r + r1 - SINK, r + r2 - SINK
    dy, dz = c2[0] - c1[0], c2[1] - c1[1]
    d = math.hypot(dy, dz)
    a = (d1 * d1 - d2 * d2 + d * d) / (2 * d)
    h = math.sqrt(max(d1 * d1 - a * a, 0.0))
    ux, uz = dy / d, dz / d
    cand = [(c1[0] + a * ux - h * uz, c1[1] + a * uz + h * ux), (c1[0] + a * ux + h * uz, c1[1] + a * uz - h * ux)]
    return max(cand, key=lambda c: c[1])


def log_layout():
    """The burning pile as stacked: three logs across the firedog bars, two in the valleys on them, one in the valley on those."""
    R1, R2, R3, RA, RB, RT = 0.085, 0.095, 0.08, 0.075, 0.08, 0.066
    c1, c2, c3 = (6.22, ZBAR + R1 - SINK), (6.44, ZBAR + R2 - SINK), (6.665, ZBAR + R3 - SINK)
    ca, cb = _valley(c1, R1, c2, R2, RA), _valley(c2, R2, c3, R3, RB)
    ct = _valley(ca, RA, cb, RB, RT)
    # (x0, x1, (y, z), radius, kind, face-up)
    return [(-0.86, 0.80, c1, R1, "round", False), (-0.78, 0.92, c2, R2, "round", False), (-0.92, 0.72, c3, R3, "round", False),
            (-0.70, 0.76, ca, RA, "round", False), (-0.60, 0.84, cb, RB, "round", False), (-0.56, 0.62, ct, RT, "quarter", True)]


def build_logs(col):
    mb = MB()
    L = [((x0, y, z), (x1, y, z), R, kind, up) for x0, x1, (y, z), R, kind, up in log_layout()]
    for (zc, R, a, b, kind) in ((ASH_UP["e"] + 0.058 - 0.006, 0.058, (0.98, 6.17), (1.42, 6.33), "round"),    # spare billets lie on the ash
                                (ASH_UP["w"] + 0.052 - 0.006, 0.052, (-1.38, 6.52), (-1.0, 6.64), "half"),
                                (ASH_UP["w"] + 0.07 - 0.006, 0.07, (-1.72, 6.30), (-1.60, 6.86), "round"),   # two spare logs waiting by the west cheek
                                (ASH_UP["w"] + 0.062 - 0.006, 0.062, (-1.56, 6.28), (-1.42, 6.80), "quarter")):
        L.append(((a[0], a[1], zc), (b[0], b[1], zc), R, kind, True))
    for i, (p0, p1, R, kind, up) in enumerate(L):
        log(mb, p0, p1, R, SEED + 500 + i * 7, kind, face=0 if up else None)
    mb.build("Logs", col, mat_wood(), soot=False, extra=True)


def build_firedogs(col):
    mb = MB()
    sec = square_section(1.0, 1.0, 0.16, 3)
    c = (0.5, 0, 0, 1)
    for k, x0 in enumerate((-0.62, 0.62)):
        rs = np.random.RandomState(nseed())
        y = 5.985
        u = np.linspace(0, 1, 40)
        legs = np.stack([x0 + 0.185 * np.cos(np.pi * (1 - u)), 0 * u + y, Z_KERB + 0.014 + 0.235 * np.sin(np.pi * u) ** 0.75], 1)
        flare = 1.0 + 0.9 * np.exp(-(np.minimum(u, 1 - u) / 0.06) ** 2)
        sweep(mb, legs, sec, scale=np.stack([0.030 * flare, 0.026 / flare ** 0.5], 1), up=(0, 1, 0), col=c, seed=nseed(), rough=0.06)
        z = np.linspace(0.385, 1.0, 110)
        tw = 2 * np.pi * 2.5 * smoothstep(0.52, 0.84, z) * (1 if k == 0 else -1)
        swell = 1.0 + 0.5 * np.exp(-((z - 0.455) / 0.022) ** 2) + 0.5 * np.exp(-((z - 0.90) / 0.022) ** 2)
        sweep(mb, np.stack([0 * z + x0, 0 * z + y, z], 1), sec, scale=0.032 * swell, twist=tw, up=(1, 0, 0), col=c, seed=nseed(), rough=0.05)
        for sgn in (-1, 1):                                           # ram's-horn scrolls
            turns = rs.uniform(1.25, 1.5)
            ph = np.linspace(0, 1, 70)
            rad = 0.062 * (1 - 0.8 * ph)
            cx, cz = x0 + sgn * 0.062, 1.0
            px = cx - sgn * rad * np.cos(ph * turns * 2 * np.pi)
            pz = cz + rad * np.sin(ph * turns * 2 * np.pi)
            path = np.stack([px, 0 * ph + y + sgn * 0.004, pz], 1)
            sweep(mb, path, sec, scale=np.stack([0.022 * (1 - 0.55 * ph), 0.030 * (1 - 0.3 * ph)], 1), up=(0, 1, 0), col=c, seed=nseed(), rough=0.05)
        ring = np.linspace(0, 2 * np.pi, 28)
        sweep(mb, np.stack([x0 + 0.03 * np.cos(ring), y + 0.03 * np.sin(ring), 0 * ring + 0.975], 1), circle_section(0.009, 10),
              up=(0, 0, 1), col=c, caps=False, seed=nseed())
        v = np.linspace(0, 1, 60)                                     # billet bar back to the rear foot
        yb = y + 0.01 + 0.80 * np.minimum(v / 0.86, 1.0) + 0.035 * smoothstep(0.86, 1.0, v)
        zb = 0.385 - 0.265 * smoothstep(0.84, 1.0, v) + 0.004 * np.sin(v * 9 + k)
        sweep(mb, np.stack([0 * v + x0, yb, zb], 1), sec, scale=np.stack([0.036 + 0 * v, 0.026 + 0 * v], 1), up=(1, 0, 0), col=c,
              seed=nseed(), rough=0.06)
    mb.build("Firedogs", col, mat_iron(), soot=False)


# ---- the fire -----------------------------------------------------------------------------------------------------------------
def _emitters():
    """Boxes along the tops of the burning logs: where the simulation feeds fuel."""
    out = []
    for x0, x1, (y, z), R, kind, up in log_layout():
        out.append(((x0 + 0.24, y - 0.055, z + R - 0.075), (x1 - 0.18, y + 0.055, z + R - 0.015)))
    return out


def cache_files():
    return sorted(CACHE.glob("hearth_fire_*.vdb"))


def bake(resolution=64, frames=40, warmup=36, upres=2):
    """Run the gas/fire simulation and leave `frames` OpenVDB frames in hall2/cache/hearth/ (older frames are replaced).

    resolution: cells along the longest side of the firebox (3.37 m); upres: wavelet detail multiplier on top of it
    (the cache then holds density_noise / flame_noise at resolution * upres); warmup: frames simulated and thrown away
    so the cache starts with the fire already burning. The cache loops in build() (Volume sequence, REPEAT).
    Local proof: bake(96, 24). The rented box: bake(192, 240) or higher (about 8x the time per doubling), e.g.
        blender -b --python-expr "import sys; sys.path[:0]=['hall2','.']; import hearth; hearth.bake(192, 240)"
    Works in a scratch scene of its own and removes it afterwards; build() then picks the cache up by itself.
    """
    import shutil
    work = CACHE / "_sim"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    prev = bpy.context.window.scene if bpy.context.window else bpy.context.scene
    sc = bpy.data.scenes.new("HALL2_Hearth_bake")
    if bpy.context.window:
        bpy.context.window.scene = sc
    made = []

    def box(name, lo, hi):
        me = bpy.data.meshes.new(name)
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(name, me)
        ob.location = [(a + b) / 2 for a, b in zip(lo, hi)]
        ob.scale = [b - a for a, b in zip(lo, hi)]
        sc.collection.objects.link(ob)
        made.append(ob)
        return ob
    lo, hi = DOMAIN
    dom = box("HALL2_Hearth_bake_domain", lo, hi)
    md = dom.modifiers.new("Fluid", "FLUID")
    md.fluid_type = "DOMAIN"
    d = md.domain_settings
    d.domain_type = "GAS"
    d.resolution_max = resolution
    d.use_adaptive_domain = False
    d.use_adaptive_timesteps = True
    d.cfl_condition = 4.0
    d.timesteps_max, d.timesteps_min = 6, 1
    d.time_scale = 1.0
    d.alpha, d.beta = 0.6, 2.0                      # smoke lift, heat lift
    d.vorticity = 0.25
    d.burning_rate = 0.72
    d.flame_smoke = 0.35
    d.flame_vorticity = 1.0
    d.flame_ignition, d.flame_max_temp = 1.2, 1.9
    d.use_dissolve_smoke, d.dissolve_speed, d.use_dissolve_smoke_log = True, 16, True
    d.use_collision_border_top = False             # the flue
    for side in ("front", "back", "left", "right", "bottom"):
        setattr(d, "use_collision_border_" + side, True)
    if upres > 1:                                   # wavelet detail on top of the base grid
        d.use_noise = True
        d.noise_scale = int(upres)
        d.noise_strength = 1.2
        d.noise_pos_scale = 2.0
        d.noise_time_anim = 0.25
    d.cache_type = "ALL"
    d.cache_data_format = "OPENVDB"
    d.openvdb_cache_compress_type = "BLOSC"
    d.cache_directory = str(work)
    d.cache_frame_start, d.cache_frame_end = 1, warmup + frames
    sc.frame_start, sc.frame_end = 1, warmup + frames
    for i, (a, b) in enumerate(_emitters()):
        ob = box(f"HALL2_Hearth_bake_fuel_{i}", a, b)
        fm = ob.modifiers.new("Fluid", "FLUID")
        fm.fluid_type = "FLOW"
        f = fm.flow_settings
        f.flow_type = "BOTH"
        f.flow_behavior = "INFLOW"
        frs = np.random.RandomState(SEED + 900 + i)
        for fr in range(1, warmup + frames + 6, 5):                   # the fuel surges and fails: tongues flicker and wander
            f.fuel_amount = float(frs.uniform(0.45, 1.6))
            f.keyframe_insert("fuel_amount", frame=fr)
        f.density = 0.25
        f.temperature = 1.6
        f.surface_distance = 0.6
        f.use_initial_velocity = True
        f.velocity_normal = 0.25
        f.velocity_random = 0.35
        f.use_texture = False
        f.subframes = 1
    for i, (a, b) in enumerate((((-0.9, 6.13, 0.40), (0.9, 6.74, 0.50)),)):     # the pile itself blocks the flow
        ob = box(f"HALL2_Hearth_bake_block_{i}", a, b)
        em = ob.modifiers.new("Fluid", "FLUID")
        em.fluid_type = "EFFECTOR"
        em.effector_settings.effector_type = "COLLISION"
    bpy.context.view_layer.update()
    done = False
    try:
        with bpy.context.temp_override(scene=sc, view_layer=sc.view_layers[0], object=dom, active_object=dom, selected_objects=[dom]):
            bpy.ops.fluid.bake_all()
        done = any((work / "data").glob("*.vdb"))
    except Exception as e:                                             # fall back to stepping the scene through the frames
        print("HEARTH bake_all failed, stepping frames instead:", e)
    if not done:
        d.cache_type = "REPLAY"
        for fr in range(1, warmup + frames + 1):
            sc.frame_set(fr)
    src = sorted((work / "noise").glob("*.vdb")) if upres > 1 else []
    noise = bool(src)
    if not src:
        src = sorted((work / "data").glob("*.vdb"))
    for old in cache_files():
        old.unlink()
    keep = src[warmup:warmup + frames] if len(src) > warmup else src
    for n, f in enumerate(keep, 1):
        shutil.copyfile(f, CACHE / f"hearth_fire_{n:04d}.vdb")
    meta = dict(resolution=resolution, frames=len(keep), warmup=warmup, lo=lo, hi=hi, upres=upres if noise else 1)
    (CACHE / "fire_meta.json").write_text(json.dumps(meta, indent=1))
    for ob in made:
        me = ob.data
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
    if bpy.context.window:
        bpy.context.window.scene = prev
    bpy.data.scenes.remove(sc)
    shutil.rmtree(work, ignore_errors=True)
    print(f"HEARTH BAKED {len(keep)} frames at resolution {resolution} into {CACHE}")
    return len(keep)


def build_fire(col):
    files = cache_files()
    lo, hi = DOMAIN
    if files and not os.environ.get("HEARTH_PROCEDURAL"):
        try:
            meta = json.loads((CACHE / "fire_meta.json").read_text())
            lo, hi = meta["lo"], meta["hi"]
            mat = mat_fire_cache(meta.get("upres", 1) > 1)
            ob = None
            # one cached burn is about a metre wide; three of it (the same cache, mirrored, scaled, offset in time and along the
            # logs) fill the 4 m opening. (x offset, mirror, scale x, y, z, frame offset); the first one is the object P+"Fire".
            for i, (ox, mir, sx, sy, sz, fo) in enumerate(FIRE_COPIES):
                vol = bpy.data.volumes.new(P + "Fire" + ("" if i == 0 else f"_{i}"))
                vol.filepath = str(files[0])
                vol.is_sequence = len(files) > 1
                vol.frame_duration = len(files)
                vol.frame_start = 1
                vol.frame_offset = fo
                vol.sequence_mode = "REPEAT"
                o = bpy.data.objects.new(P + "Fire" + ("" if i == 0 else f"_{i}"), vol)
                col.objects.link(o)
                vol.materials.append(mat)
                o.scale = (mir * sx, sy, sz)
                gx, gy, gz = FIRE[0] - lo[0], FIRE[1] - lo[1], FIRE[2] - lo[2]       # the fire's heart, in grid metres
                o.location = (ox - mir * sx * gx, FIRE[1] - sy * gy, FIRE[2] - sz * gz)
                o["hearth_cache_frames"] = len(files)
                ob = ob or o
            return ob
        except Exception as e:
            print("HEARTH cache could not be loaded, using the procedural fire:", e)
            for o in [o for o in col.objects if o.name == P + "Fire"]:
                bpy.data.objects.remove(o)
    mb = MB()
    plain_box(mb, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    ob = mb.build("Fire", col, mat_fire_procedural(), soot=False, smooth=False)
    ob.visible_shadow = False
    return ob


# ---- build ---------------------------------------------------------------------------------------------------------------------
def build(col, spec):
    _sid[0] = SEED
    stone_m = mat_stone()
    brick_m = mat_brick()
    mortar_m = mat_mortar()
    ar = Arch()
    build_floor(col, stone_m)
    core = build_jambs(col, stone_m, mortar_m)
    build_columns(col, stone_m)
    build_arch(col, stone_m, ar)
    build_frieze(col, stone_m, core, ar)
    build_hood(col, stone_m, core)
    build_grotesques(col, stone_m)
    build_fireback(col, brick_m, stone_m, core)
    core.build("Core", col, mortar_m, smooth=False)
    build_ash(col)
    build_logs(col)
    build_firedogs(col)
    if not os.environ.get("HEARTH_NOFIRE"):
        build_fire(col)


# name, location, watts, colour, radius. These are the practicals INSIDE the firebox only: what the flames throw on the
# fireback, the cheeks, the arch soffit and the hearth. They are kept low on purpose; soot and charcoal 0.3 m from a lamp
# burn out long before the room is lit. The room's firelight key belongs in front of the hearth (as test_part's T_Fire).
LIGHTS = [
    ("HearthFire", (0.0, 6.45, 1.05), 170.0, (1.0, 0.44, 0.13), 0.35),
    ("HearthEmbers", (0.1, 6.36, 0.30), 22.0, (1.0, 0.22, 0.04), 0.30),
]

TEST_VIEWS = [
    ((-2.8, 0.2, 1.65), (0.0, 6.8, 3.6), 18),          # wide: the whole chimneypiece to the eaves
    ((1.9, 2.2, 1.6), (0.1, 6.2, 2.3), 28),            # medium: opening, arch, frieze
    ((2.2, 4.95, 3.30), (2.66, 5.68, 3.52), 35),       # close: capitals and frieze end, under 1 m
    ((-0.5, 4.8, 1.0), (0.0, 6.42, 0.62), 35),         # the fire, 1.7 m off
    ((0.7, 3.4, 4.3), (0.0, 6.0, 5.55), 50),           # the achievement on the hood
    ((-1.45, 5.35, 0.62), (-0.75, 6.1, 0.42), 28),     # firedog, logs and kerb at about 1 m
    ((-2.2, 4.9, 4.55), (-2.8, 5.62, 4.82), 35),       # grotesque on the hood corner, under 1 m
    ((1.2, 4.7, 2.75), (1.75, 5.8, 3.25), 35),         # spandrel carving, arch and roll moulding, about 1.3 m
]
