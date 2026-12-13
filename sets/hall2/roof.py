"""hall2 part: roof. The open hammerbeam roof of the great hall, seen from below.

Seven oak trusses at spec.TRUSS_X on carved stone corbels, wall plates, two tiers of purlins with wind braces, the ridge
piece, common rafters and the roof boarding. Every timber is its own lofted solid (stopped chamfers, hewn faces, shakes
cut into the surface, pegs through the joints); tracery is cut from 2D curves; the grotesque heads are metaball carvings.

Layout in a truss plane (yy = distance from the hall centre line, z up):
  roof line L0 = RIDGE - 0.5 * yy is the top of the principals; common rafters lie above it, boards above those
  corbel top z 5.0 at the wall face; wall post 5.0..7.1; hammer beam z 7.1..7.5 from the wall to yy 3.9;
  hammer post on its end; collar z 9.0..9.3; king post above; curved braces under the hammer beam and under the collar.
The truss over the hearth (x = 0, north side) has no wall post, corbel or lower brace: its hammer beam is a stub that stops
at yy 5.45, in front of the hearth envelope, hung from the hammer post, and nothing of the roof enters the envelope.
"""
import math
import os

import bmesh
import bpy
import numpy as np

PI = math.pi
A_SLOPE = math.atan(0.5)
CA, SA = math.cos(A_SLOPE), math.sin(A_SLOPE)

PR_B, PR_D = 0.30, 0.42            # principal rafter: thickness along the hall, depth square to the slope
PR_DV = PR_D / CA
HB_Z0, HB_Z1, HB_IN = 7.10, 7.50, 3.90
HP_Y = 4.10
COL_Z0, COL_Z1 = 9.00, 9.30
CR_B, CR_D = 0.10, 0.12            # common rafters
PU_B, PU_D = 0.22, 0.26            # purlins
PURLIN_YY = (4.75, 2.40)
CORBEL_TOP = 5.0

TEST_VIEWS = [
    ((-10.0, -1.6, 1.7), (3.0, 0.8, 9.2), 18),                 # wide from the floor
    ((-12.6, 2.6, 5.55), (-9.33, 4.9, 7.1), 22),               # medium from the gallery: north half of the second truss
    ((-8.85, 6.15, 4.15), (-9.33, 6.8, 4.45), 24),              # close-up, about 0.8 m from a corbel
    ((-8.62, 4.75, 7.05), (-9.2, 4.15, 7.45), 24),             # close-up, about 0.9 m from the hammer beam / post joint
    ((-8.4, -0.4, 1.7), (14.0, 0.6, 5.2), 18),                 # the Door camera, tilted up a little
    ((-7.9, 0.6, 6.3), (-9.33, 0.0, 9.6), 28),                 # collar boss, king post and tracery from below
    ((-2.6, 1.5, 5.6), (0.0, 5.6, 7.6), 24),                   # the truss over the hearth hood: hanging hammer-beam stub
]


# ---------------------------------------------------------------------------------------------- mesh accumulator
class Acc:
    """Collects separate clean solids and writes them as one mesh object."""

    def __init__(self):
        self.v, self.tone, self.dark, self.faces, self.n = [], [], [], [], 0

    def add(self, verts, faces, uvs, mat=0, tone=0.5, dark=0.0):
        verts = np.asarray(verts, float).reshape(-1, 3)
        n = len(verts)
        self.v.append(verts)
        self.tone.append(np.full(n, tone) if np.isscalar(tone) else np.asarray(tone, float))
        self.dark.append(np.full(n, dark) if np.isscalar(dark) else np.asarray(dark, float))
        self.faces.append((np.asarray(faces, np.int64) + self.n, np.asarray(uvs, float), mat))
        self.n += n

    def more(self, faces, uvs, mat=0):
        """Further faces on the vertices of the last add()."""
        base = self.n - len(self.v[-1])
        self.faces.append((np.asarray(faces, np.int64) + base, np.asarray(uvs, float), mat))

    def obj(self, name, col, mats, sharp=32.0):
        v = np.concatenate(self.v)
        me = bpy.data.meshes.new(name)
        nl = sum(f.size for f, _, _ in self.faces)
        nf = sum(len(f) for f, _, _ in self.faces)
        me.vertices.add(len(v))
        me.loops.add(nl)
        me.polygons.add(nf)
        me.vertices.foreach_set("co", v.ravel())
        me.loops.foreach_set("vertex_index", np.concatenate([f.ravel() for f, _, _ in self.faces]).astype(np.int32))
        starts, totals, mi, off = [], [], [], 0
        for f, _, m in self.faces:
            k = f.shape[1]
            starts.append(off + np.arange(len(f)) * k)
            totals.append(np.full(len(f), k))
            mi.append(np.full(len(f), m))
            off += f.size
        me.polygons.foreach_set("loop_start", np.concatenate(starts).astype(np.int32))
        try:
            me.polygons.foreach_set("loop_total", np.concatenate(totals).astype(np.int32))
        except Exception:
            pass
        me.polygons.foreach_set("material_index", np.concatenate(mi).astype(np.int32))
        me.update(calc_edges=True)
        uv = me.attributes.new("UVMap", "FLOAT2", "CORNER")
        uv.data.foreach_set("vector", np.concatenate([u.reshape(-1, 2) for _, u, _ in self.faces]).ravel())
        for nm, arr in (("h2_tone", self.tone), ("h2_dark", self.dark)):
            a = me.attributes.new(nm, "FLOAT", "POINT")
            a.data.foreach_set("value", np.concatenate(arr))
        me.polygons.foreach_set("use_smooth", np.ones(nf, bool))
        me.set_sharp_from_angle(angle=math.radians(sharp))
        for m in mats:
            me.materials.append(m)
        ob = bpy.data.objects.new(name, me)
        col.objects.link(ob)
        return ob


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _wob(rng, s, scale, amp, n=3):
    out = np.zeros_like(s)
    for _ in range(n):
        out += np.sin(s * (2 * PI / scale) * rng.uniform(0.6, 1.7) + rng.uniform(0, 2 * PI)) * (amp / n) * rng.uniform(0.6, 1.4)
    return out


def _cut(pts, T, planes):
    """Slide points along T onto the first plane (all of them), then onto later planes only where they are outside."""
    for k, (q, n) in enumerate(planes):
        q, n = np.asarray(q, float), np.asarray(n, float)
        dist = (pts - q) @ n
        den = float(T @ n)
        if abs(den) < 1e-6:
            continue
        move = -dist / den
        if k:
            move = move * (dist < 0)
        pts = pts + move[:, None] * T
    return pts


def loft(acc, C, U, V, ring, s, vc, tone=0.5, dark=None, mat=0, caps=(True, True), cuts=((), ())):
    """Skin rings (N, K, 2) placed at centres C with axes U, V. Ring runs anticlockwise seen from the far end."""
    N, K = ring.shape[:2]
    P = C[:, None, :] + ring[..., 0:1] * U[:, None, :] + ring[..., 1:2] * V[:, None, :]
    if cuts[0]:
        P[0] = _cut(P[0], np.cross(U[0], V[0]), cuts[0])
    if cuts[1]:
        P[-1] = _cut(P[-1], np.cross(U[-1], V[-1]), cuts[1])
    idx = np.arange(N * K).reshape(N, K)
    nx = np.roll(idx, -1, axis=1)
    quads = np.stack([idx[:-1], nx[:-1], nx[1:], idx[1:]], -1).reshape(-1, 4)
    su = np.broadcast_to(s[:, None], (N, K))
    v0 = np.broadcast_to(vc[None, :K], (N, K))
    v1 = np.broadcast_to(vc[None, 1:K + 1], (N, K))
    uv = np.stack([np.stack([su[:-1], v0[:-1]], -1), np.stack([su[:-1], v1[:-1]], -1),
                   np.stack([su[1:], v1[1:]], -1), np.stack([su[1:], v0[1:]], -1)], 2).reshape(-1, 4, 2)
    verts = P.reshape(-1, 3)
    dk = np.zeros(N * K) if dark is None else np.asarray(dark, float).reshape(-1)
    extra, tris, tuv = [], [], []
    for end, on in ((0, caps[0]), (N - 1, caps[1])):
        if not on:
            continue
        ci = N * K + len(extra)
        extra.append(P[end].mean(0))
        a, b = idx[end], nx[end]
        t = np.stack([np.full(K, ci), b, a] if end == 0 else [np.full(K, ci), a, b], -1)
        tris.append(t)
        r2 = ring[end] * 3.0
        rb = np.roll(r2, -1, axis=0)
        cz = np.zeros((K, 2))
        tuv.append(np.stack([cz, rb, r2] if end == 0 else [cz, r2, rb], 1) + s[end])
    if extra:
        verts = np.concatenate([verts, np.array(extra)])
        dk = np.concatenate([dk, np.zeros(len(extra))])
    acc.add(verts, quads, uv, mat, tone, dk)
    if tris:
        acc.more(np.concatenate(tris), np.concatenate(tuv), mat)
    return P


def _sm(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def beam(acc, rng, pts, b, d, uaxis, *, sag=0.0, bow=0.0, cmax=0.028, cmin=0.004, cmul=None, stops=(), ends=(0.3, 0.3),
         free=(0.0, 0.0), cuts=((), ()), shakes=1.0, hew=0.006, step=0.12, tone=None, mat=0, twist=0.0, fine=True,
         caps=(True, True)):
    """A hewn timber along a polyline: b across uaxis, d square to it. Chamfers run cmax and stop (lamb's tongue) at the
    ends and at the joints listed in stops [(centre along the length, half width)]. Shakes are V cuts in the faces."""
    pts = np.asarray(pts, float)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    L = cum[-1]
    zones = [(-1.0, ends[0]), (L - ends[1], L + 1.0)] + [(c - h, c + h) for c, h in stops]
    R = 0.07
    st = [np.arange(0, L, step), [L]]
    if fine:
        for a0, a1 in zones:
            st += [a0 - R * np.linspace(0, 1, 5), a1 + R * np.linspace(0, 1, 5)]
    s = np.unique(np.clip(np.concatenate(st), 0, L).round(4))
    s = s[(s <= 1e-9) | (s >= free[0])]
    s = s[(s >= L - 1e-9) | (s <= L - free[1])]
    s = s[np.concatenate([[True], np.diff(s) > 0.006])]
    if s[-1] < L - 1e-6:
        s = np.append(s, L)
    if len(s) > 2 and s[-1] - s[-2] < 0.006:
        s = np.delete(s, -2)
    N = len(s)
    t = s / L
    C = np.stack([np.interp(s, cum, pts[:, k]) for k in range(3)], -1)
    T = np.stack([np.interp(s, cum, g) for g in np.gradient(pts, cum, axis=0).T], -1) if len(pts) > 2 else np.tile(pts[-1] - pts[0], (N, 1))
    T /= np.linalg.norm(T, axis=1)[:, None]
    ua = _unit(uaxis)
    U = ua[None, :] - (T @ ua)[:, None] * T
    U /= np.linalg.norm(U, axis=1)[:, None]
    V = np.cross(T, U)
    C = C + (bow * np.sin(PI * t))[:, None] * U
    C[:, 2] -= sag * 4 * t * (1 - t)

    f = np.ones(N)
    for a0, a1 in zones:
        f *= _sm(np.maximum(a0 - s, s - a1) / R)
    cm = np.asarray(cmul, float) if cmul is not None else rng.uniform(0.7, 1.25, 4)
    cham = cmin + (cmax - cmin) * f[:, None] * cm[None, :] * (1 + 0.45 * np.stack([_wob(rng, s, 0.9, 1.0) for _ in range(4)], -1))
    cham = np.clip(cham, cmin * 0.7, 0.45 * min(b, d))
    o = [_wob(rng, s, 0.7, hew) + _wob(rng, s, 0.23, hew * 0.45) for _ in range(4)]
    xr, yt, xl, yb = b / 2 + o[0], d / 2 + o[1], -(b / 2 + o[2]), -(d / 2 + o[3])

    one = np.ones(N)
    P2, DK = [], []

    def add(x, y, dk=None):
        P2.append(np.stack([x * one, y * one], -1))
        DK.append(np.zeros(N) if dk is None else dk)

    def shake(face):
        ext = d / 2 if face in (0, 2) else b / 2
        thick = b if face in (0, 2) else d
        if L < 0.8 or ext < 0.04 or rng.random() > min(0.9, 0.16 * L * shakes):
            return None
        ln = rng.uniform(0.35, 0.8) * min(L, 4.5)
        s0 = rng.uniform(0.04 * L, max(0.05 * L, 0.96 * L - ln))
        env = np.sin(PI * np.clip((s - s0) / ln, 0, 1)) ** 0.6
        pos = rng.uniform(-0.45, 0.45) * ext + _wob(rng, s, 0.8, 0.012)
        w = 0.003 + rng.uniform(0.004, 0.011) * env
        dp = min(rng.uniform(0.012, 0.04), 0.3 * thick) * env
        return pos, w, dp, env

    c = cham
    add(xr - c[:, 0], yb)
    add(xr, yb + c[:, 0])
    sh = shake(0)
    if sh:
        add(xr, sh[0] - sh[1] / 2), add(xr - sh[2], sh[0], sh[3]), add(xr, sh[0] + sh[1] / 2)
    add(xr, yt - c[:, 1])
    add(xr - c[:, 1], yt)
    sh = shake(1)
    if sh:
        add(sh[0] + sh[1] / 2, yt), add(sh[0], yt - sh[2], sh[3]), add(sh[0] - sh[1] / 2, yt)
    add(xl + c[:, 2], yt)
    add(xl, yt - c[:, 2])
    sh = shake(2)
    if sh:
        add(xl, sh[0] + sh[1] / 2), add(xl + sh[2], sh[0], sh[3]), add(xl, sh[0] - sh[1] / 2)
    add(xl, yb + c[:, 3])
    add(xl + c[:, 3], yb)
    sh = shake(3)
    if sh:
        add(sh[0] - sh[1] / 2, yb), add(sh[0], yb + sh[2], sh[3]), add(sh[0] + sh[1] / 2, yb)
    ring = np.stack(P2, 1)
    dark = np.stack(DK, 1)
    if twist:
        ang = twist * (t - 0.5)
        cs, sn = np.cos(ang)[:, None], np.sin(ang)[:, None]
        ring = np.stack([ring[..., 0] * cs - ring[..., 1] * sn, ring[..., 0] * sn + ring[..., 1] * cs], -1)
    rm = ring[N // 2]
    vc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.roll(rm, -1, axis=0) - rm, axis=1))]) + rng.uniform(0, 3)
    tone = rng.uniform(0.2, 0.8) if tone is None else tone
    loft(acc, C, U, V, ring, s + rng.uniform(0, 20), vc, tone, dark, mat, caps, cuts)
    return tone


def curve_pts(A, B, bulge, n=30):
    A, B, bulge = (np.asarray(v, float) for v in (A, B, bulge))
    t = np.linspace(0, 1, n)[:, None]
    return A * (1 - t) + B * t + 4 * t * (1 - t) * bulge


def peg(acc, rng, c, axis, half, r=0.012, tone=None):
    axis = _unit(np.asarray(axis, float) + rng.normal(0, 0.035, 3))
    o1, o2 = rng.uniform(0.012, 0.045, 2)
    sN = np.array([-(half + o1), -(half + o1) + 0.005, half + o2 - 0.005, half + o2])
    rr = np.array([r * 0.72, r, r * rng.uniform(0.86, 1.0), r * 0.7])
    ang = np.arange(8) * PI / 4 + rng.uniform(0, 1)
    ring = rr[:, None, None] * np.stack([np.cos(ang), np.sin(ang)], -1)[None]
    U = _unit(np.cross(axis, (0.31, 0.52, 0.8)))
    V = np.cross(axis, U)
    C = np.asarray(c, float)[None, :] + sN[:, None] * axis[None, :]
    vc = np.arange(9) * r * 0.77
    loft(acc, C, np.tile(U, (4, 1)), np.tile(V, (4, 1)), ring, sN + rng.uniform(0, 9), vc,
         rng.uniform(0.35, 0.95) if tone is None else tone)


def lathe(acc, rng, top, profile, sides=8, tone=0.5, mat=0, squash=1.0):
    """A carved drop: profile [(radius, depth below top)], polygonal in plan with eased arrises."""
    prof = np.asarray(profile, float)
    ang = (np.arange(sides) + 0.5) * 2 * PI / sides + rng.uniform(-0.03, 0.03)
    cor = np.stack([np.cos(ang), np.sin(ang) * squash], -1)
    pp = []
    for k in range(sides):
        pp += [cor[k] + (cor[k - 1] - cor[k]) * 0.1, cor[k] + (cor[(k + 1) % sides] - cor[k]) * 0.1]
    poly = np.array(pp)                                                   # anticlockwise in (x, y)
    ring = prof[:, 0][:, None, None] * poly[None][:, ::-1] * np.array([1.0, -1.0])     # U = x, V = -y, travelling down
    N = len(prof)
    C = np.asarray(top, float)[None, :] + np.stack([np.zeros(N), np.zeros(N), -prof[:, 1]], -1)
    U = np.tile((1.0, 0.0, 0.0), (N, 1))
    V = np.tile((0.0, -1.0, 0.0), (N, 1))
    vc = np.linspace(0, 2 * PI * prof[:, 0].max(), 2 * sides + 1)
    loft(acc, C, U, V, ring[:, ::-1] if False else ring, prof[:, 1] + rng.uniform(0, 9), vc, tone, None, mat)


# ---------------------------------------------------------------------------------------------- temp datablocks -> arrays
def _mesh_arrays(me):
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    li = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", li)
    ls = np.empty(len(me.polygons), np.int32)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    groups = []
    for k in np.unique(lt):
        sel = ls[lt == k]
        idx = li[sel[:, None] + np.arange(k)[None, :]]
        if k > 4:                                                         # fan any n-gon
            idx = np.concatenate([np.stack([idx[:, 0], idx[:, j], idx[:, j + 1]], -1) for j in range(1, k - 1)])
        groups.append(idx.astype(np.int64))
    return co.reshape(-1, 3).astype(float), groups


def _evaluate(data, name, smooth=0):
    """Turn a curve or metaball datablock into mesh arrays through the depsgraph, leaving nothing behind."""
    sc = bpy.context.scene
    ob = bpy.data.objects.new(name, data)
    sc.collection.objects.link(ob)
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    if smooth:                                                            # weld and relax the polygonised surface
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
        for _ in range(smooth):
            bmesh.ops.smooth_vert(bm, verts=bm.verts, factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        bm.to_mesh(me)
        bm.free()
    out = _mesh_arrays(me)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return out


# ---------------------------------------------------------------------------------------------- carved heads
def head_mesh(rng, res=0.055):
    """A grotesque mask in head units (half width about 1), facing +Y, crown +Z, with a neck running back to -Y."""
    mb = bpy.data.metaballs.new("H2RoofTmpHead")
    mb.resolution, mb.threshold = res, 0.6

    def E(x, y, z, sx, sy, sz, neg=False, stiff=2.5, both=False):
        for sgn in ((1, -1) if both else (1,)):
            el = mb.elements.new(type="ELLIPSOID")
            kf = math.sqrt(1 - (0.6 / stiff) ** (1 / 3))
            el.co = (sgn * x, y, z)
            el.radius, el.stiffness, el.use_negative = 1.0, stiff, neg
            el.size_x, el.size_y, el.size_z = sx / kf, sy / kf, sz / kf

    j = lambda v, a=0.08: v * (1 + rng.uniform(-a, a))
    long_face = rng.uniform(0.0, 0.35)
    gape = rng.uniform(0.0, 1.0)
    E(0, -0.75, 0.15, 0.78, 0.95, 0.82)                                   # neck block running back into the timber / stone
    E(0, 0, 0.18, j(0.95), 1.0, j(0.95))                                  # cranium
    E(0, 0.5, -0.5 - long_face * 0.4, j(0.6), 0.62, j(0.5) + long_face * 0.3)   # muzzle
    E(j(0.42), 0.84, j(0.44), j(0.44), 0.27, j(0.2), stiff=4, both=True)  # brows
    E(0, 0.92, 0.5, 0.2, 0.2, 0.22, stiff=4)                              # knot between the brows
    E(0, 1.06, -0.02, j(0.2), j(0.34), j(0.36), stiff=4)                  # nose
    E(0.18, 1.08, -0.24, 0.15, 0.16, 0.13, stiff=5, both=True)            # nostrils
    E(j(0.62), 0.64, -0.2, j(0.34), 0.33, j(0.3), stiff=3, both=True)     # cheek bones
    E(j(0.4), 1.02, 0.16, j(0.25), 0.26, j(0.19), neg=True, stiff=5, both=True)     # eye sockets
    if rng.random() < 0.75:
        E(0.4, 0.84, 0.15, 0.13, 0.13, 0.13, stiff=6, both=True)          # bulging eyes (else hollow sockets)
    E(0, 1.1, -0.66 - long_face * 0.4, j(0.44), 0.4, 0.1 + 0.16 * gape, neg=True, stiff=5)     # mouth
    E(0, 0.86, -0.98 - long_face * 0.6, j(0.4), 0.32, 0.2, stiff=4)       # chin / lower lip
    E(0.47, 0.92, -0.62 - long_face * 0.4, 0.12, 0.2, 0.16, stiff=5, both=True)     # mouth corners
    if gape > 0.45:
        E(0, 0.98, -0.74 - long_face * 0.5, 0.17, 0.34, 0.07, stiff=6)    # tongue
    if gape > 0.25:                                                       # a row of worn teeth under the upper lip
        for k in range(-3, 4):
            if rng.random() < 0.8:
                E(k * 0.095, 1.0 - 0.012 * k * k, -0.57 - long_face * 0.4, 0.05, 0.07, j(0.085, 0.3), stiff=8)
    kind = rng.integers(0, 3)
    if kind != 1:                                                         # bat ears
        E(0.98, 0.1, 0.32, 0.2, 0.26, 0.3, stiff=4, both=True)
        E(1.14, 0.04, 0.66, 0.12, 0.17, 0.26, stiff=5, both=True)
    if kind != 0:                                                         # horns curling up and out
        hx, hy, hz, r = 0.5, 0.25, 0.92, 0.25
        for k in range(5):
            E(hx, hy, hz, r, r, r * 1.2, stiff=5, both=True)
            hx, hy, hz, r = hx + 0.13 + 0.03 * k, hy - 0.07, hz + 0.2 - 0.035 * k, r * 0.8
    if rng.random() < 0.5:                                                # beard lumps
        for k in range(3):
            E((k - 1) * 0.3, 0.72, -1.2 - long_face * 0.6 - 0.1 * (k == 1), 0.2, 0.22, 0.26, stiff=4)
    out = _evaluate(mb, "H2RoofTmpHeadOb", smooth=2)
    bpy.data.metaballs.remove(mb)
    return out


def add_head(acc, hm, centre, facing, scale, tone, mat=0, clamp=None):
    v, groups = hm
    f = _unit(facing)
    r = _unit(np.cross(f, (0, 0, 1)))
    up = np.cross(r, f)
    w = np.asarray(centre, float)[None, :] + scale * (v[:, 0:1] * r + v[:, 1:2] * f + v[:, 2:3] * up)
    if clamp is not None:                                                 # keep the back of a corbel head out of the wall
        axis, lim = clamp
        w[:, 1] = np.minimum(w[:, 1], lim) if axis > 0 else np.maximum(w[:, 1], lim)
    dk = np.clip((0.86 - v[:, 1]) * 0.0, 0, 1)
    for k, g in enumerate(groups):
        uv = np.stack([v[g][..., 2] * scale * 2.0 + 3.0, v[g][..., 0] * scale], -1)
        (acc.add(w, g, uv, mat, tone, dk) if k == 0 else acc.more(g, uv, mat))


# ---------------------------------------------------------------------------------------------- tracery
def _inside_dist(G, poly):
    """Distance from points G (M, 2) to the polygon edge, positive inside."""
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    ap = G[:, None, :] - a[None]
    tt = np.clip((ap * ab[None]).sum(-1) / (ab * ab).sum(-1)[None], 0, 1)
    dist = np.linalg.norm(ap - tt[..., None] * ab[None], axis=-1).min(1)
    x, y = G[:, 0:1], G[:, 1:2]
    cross = ((a[None, :, 1] > y) != (b[None, :, 1] > y)) & (x < a[None, :, 0] + (y - a[None, :, 1]) * ab[None, :, 0] / (ab[None, :, 1] + 1e-12))
    return np.where(cross.sum(1) % 2 == 1, dist, -dist)


def _foil(c, R, n, rot):
    if n <= 1:
        th = np.linspace(0, 2 * PI, 25)[:-1]
        return c + R * np.stack([np.cos(th), np.sin(th)], -1)
    rl = {3: 0.5, 4: 0.42, 5: 0.4}[n] * R
    dl = R - rl
    out = []
    for k in range(n):
        d = np.linspace(-PI / n, PI / n, 15)[:-1]
        rho = dl * np.cos(d) + np.sqrt(np.maximum(rl * rl - dl * dl * np.sin(d) ** 2, 0))
        th = rot + k * 2 * PI / n + d
        out.append(np.stack([rho * np.cos(th), rho * np.sin(th)], -1))
    return c + np.concatenate(out)


def tracery_mesh(poly, half=0.02, bevel=0.006, margin=0.045, gap=0.04, count=9, rmin=0.045):
    """A pierced oak board filling polygon `poly` (2D): circles packed greedily, each cut as a quatrefoil, trefoil or eye."""
    poly = np.asarray(poly, float)
    lo, hi = poly.min(0), poly.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], 0.012), np.arange(lo[1], hi[1], 0.012))
    G = np.stack([gx.ravel(), gy.ravel()], -1)
    d = _inside_dist(G, poly) - margin
    holes = []
    for _ in range(count):
        i = int(np.argmax(d))
        r = float(d[i])
        if r < rmin:
            break
        c = G[i]
        n = 4 if r > 0.17 else 3 if r > 0.085 else 1
        holes.append(_foil(c, r, n, PI / 4 if n == 4 else PI / 2))
        d = np.minimum(d, np.linalg.norm(G - c, axis=1) - r - gap)
    cu = bpy.data.curves.new("H2RoofTmpTracery", "CURVE")
    cu.dimensions, cu.fill_mode = "2D", "BOTH"
    cu.extrude, cu.bevel_depth, cu.bevel_resolution, cu.offset = half, bevel, 0, -bevel
    for loop in [poly] + holes:
        sp = cu.splines.new("POLY")
        sp.points.add(len(loop) - 1)
        sp.points.foreach_set("co", np.concatenate([loop, np.zeros((len(loop), 1)), np.ones((len(loop), 1))], 1).ravel())
        sp.use_cyclic_u = True
    out = _evaluate(cu, "H2RoofTmpTraceryOb")
    bpy.data.curves.remove(cu)
    return out


def add_tracery(acc, tm, X, sg, tone, flip_y=False):
    v, groups = tm
    s = -sg if flip_y else sg
    w = np.stack([X + v[:, 2], s * v[:, 0], v[:, 1]], -1)
    for k, g in enumerate(groups):
        g2 = g if s > 0 else g[:, ::-1]
        uv = np.stack([w[g2][..., 2] + X * 0.37, w[g2][..., 1] + w[g2][..., 0]], -1)
        (acc.add(w, g2, uv, 0, tone) if k == 0 else acc.more(g2, uv, 0))


# ---------------------------------------------------------------------------------------------- materials
def _sock(coll, ident):
    return next(s for s in coll if s.identifier == ident)


class _NT:
    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.nt = self.mat.node_tree
        self.nt.nodes.clear()
        self.out = self.nt.nodes.new("ShaderNodeOutputMaterial")
        self.bsdf = self.nt.nodes.new("ShaderNodeBsdfPrincipled")
        self.nt.links.new(self.bsdf.outputs[0], self.out.inputs["Surface"])

    def put(self, sock, val):
        if isinstance(val, bpy.types.NodeSocket):
            self.nt.links.new(val, sock)
        elif isinstance(val, (tuple, list)) and len(val) == 3 and sock.type == "RGBA":
            sock.default_value = (*val, 1.0)
        else:
            sock.default_value = val

    def node(self, kind, **props):
        n = self.nt.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def math(self, op, a, b=0.0, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.put(n.inputs[0], a)
        self.put(n.inputs[1], b)
        return n.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        self.put(_sock(n.inputs, "Factor_Float"), fac)
        self.put(_sock(n.inputs, "A_Color"), a)
        self.put(_sock(n.inputs, "B_Color"), b)
        return _sock(n.outputs, "Result_Color")

    def remap(self, v, a0, a1, b0=0.0, b1=1.0):
        n = self.node("ShaderNodeMapRange")
        self.put(n.inputs["Value"], v)
        for k, x in (("From Min", a0), ("From Max", a1), ("To Min", b0), ("To Max", b1)):
            n.inputs[k].default_value = x
        return n.outputs["Result"]

    def xyz(self, x, y, z):
        n = self.node("ShaderNodeCombineXYZ")
        for k, v in enumerate((x, y, z)):
            self.put(n.inputs[k], v)
        return n.outputs[0]

    def noise(self, vec, scale, detail=4.0, rough=0.55):
        n = self.node("ShaderNodeTexNoise")
        self.put(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        return n.outputs["Fac"] if "Fac" in n.outputs else n.outputs[0]

    def voronoi(self, vec, scale, feature="F1"):
        n = self.node("ShaderNodeTexVoronoi", feature=feature)
        self.put(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value = scale
        return n.outputs["Distance"]

    def ramp(self, fac, stops):
        n = self.node("ShaderNodeValToRGB")
        el = n.color_ramp.elements
        while len(el) < len(stops):
            el.new(0.5)
        for e, (p, c) in zip(el, stops):
            e.position, e.color = p, (*c, 1.0)
        self.put(n.inputs["Fac"], fac)
        return n.outputs["Color"]

    def attr(self, name):
        return self.node("ShaderNodeAttribute", attribute_name=name).outputs["Fac"]

    def bump(self, height, strength, distance):
        n = self.node("ShaderNodeBump")
        n.inputs["Strength"].default_value, n.inputs["Distance"].default_value = strength, distance
        self.put(n.inputs["Height"], height)
        self.nt.links.new(n.outputs[0], self.bsdf.inputs["Normal"])


def oak_material(name, light=(0.115, 0.078, 0.05), mid=(0.052, 0.034, 0.022), dark=(0.013, 0.009, 0.006), soot=0.6, stain=0.0, dust=0.3):
    """Hewn, smoke-darkened oak. UV = (metres along the grain, metres across); h2_tone varies members, h2_dark fills shakes."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = _NT(name)
    geo = m.node("ShaderNodeNewGeometry")
    uv = m.node("ShaderNodeSeparateXYZ")
    m.put(uv.inputs[0], m.node("ShaderNodeTexCoord").outputs["UV"])
    u, v = uv.outputs[0], uv.outputs[1]
    tone = m.attr("h2_tone")
    w = m.math("MULTIPLY", tone, 37.0)
    fib = m.noise(m.xyz(m.math("MULTIPLY", u, 1.7), m.math("MULTIPLY", v, 75.0), w), 1.0, 5.0, 0.6)
    fig = m.noise(m.xyz(m.math("MULTIPLY", u, 0.45), m.math("MULTIPLY", v, 7.0), w), 1.0, 3.0, 0.5)
    g = m.math("ADD", m.math("MULTIPLY", fib, 0.55), m.math("MULTIPLY", fig, 0.45))
    col = m.ramp(g, [(0.3, dark), (0.5, mid), (0.72, light)])
    hsv = m.node("ShaderNodeHueSaturation")
    m.put(hsv.inputs["Color"], col)
    m.put(hsv.inputs["Value"], m.remap(tone, 0.0, 1.0, 0.62, 1.25))
    m.put(hsv.inputs["Saturation"], m.remap(tone, 0.0, 1.0, 0.8, 1.05))
    col = hsv.outputs["Color"]
    edge = m.voronoi(m.xyz(m.math("MULTIPLY", u, 1.1), m.math("MULTIPLY", v, 42.0), w), 1.0, "DISTANCE_TO_EDGE")
    crack = m.math("MULTIPLY", m.remap(edge, 0.0, 0.03, 1.0, 0.0), m.remap(fig, 0.42, 0.62, 0.0, 1.0))     # seasoning checks, in patches
    col = m.mix(m.math("MULTIPLY", crack, 0.85), col, (0.006, 0.004, 0.003))
    pos = geo.outputs["Position"]
    z = m.node("ShaderNodeSeparateXYZ")
    m.put(z.inputs[0], pos)
    big = m.noise(pos, 0.55, 3.0, 0.5)
    so = m.math("MULTIPLY", m.math("MULTIPLY", m.remap(z.outputs[2], 6.3, 10.6), m.remap(big, 0.25, 0.75, 0.35, 1.0)), soot, clamp=True)
    col = m.mix(m.remap(m.noise(pos, 1.3, 3.0, 0.5), 0.45, 0.8, 0.0, 0.45), col, (0.06, 0.055, 0.05))     # greyed, dry patches
    col = m.mix(so, col, (0.011, 0.01, 0.009))
    if stain:
        st = m.noise(pos, 0.42, 4.0, 0.6)
        tide = m.math("MULTIPLY", m.remap(m.math("ABSOLUTE", m.math("SUBTRACT", st, 0.6)), 0.0, 0.035, 1.0, 0.0), stain)
        col = m.mix(m.math("MULTIPLY", tide, 0.55), col, (0.2, 0.17, 0.13))                       # pale tide marks of old leaks
        col = m.mix(m.math("MULTIPLY", m.remap(st, 0.62, 0.8), stain), col, (0.012, 0.01, 0.008))   # the damp, blackened middle
    n = m.node("ShaderNodeSeparateXYZ")
    m.put(n.inputs[0], geo.outputs["Normal"])
    col = m.mix(m.math("MULTIPLY", m.remap(n.outputs[2], 0.45, 0.95), dust), col, (0.17, 0.15, 0.125))    # dust lying on top faces
    col = m.mix(m.attr("h2_dark"), col, (0.003, 0.002, 0.002))
    m.put(m.bsdf.inputs["Base Color"], col)
    m.put(m.bsdf.inputs["Roughness"], m.remap(fig, 0.3, 0.7, 0.62, 0.88))
    scal = m.voronoi(m.xyz(m.math("MULTIPLY", u, 8.0), m.math("MULTIPLY", v, 13.0), w), 1.0, "SMOOTH_F1")   # adze scallops
    h = m.math("ADD", m.math("MULTIPLY", fib, 0.35), m.math("MULTIPLY", scal, 0.9))
    h = m.math("SUBTRACT", h, m.math("MULTIPLY", crack, 1.2))
    m.bump(h, 0.7, 0.006)
    return m.mat


def stone_material(name="MAT_h2_roof_corbel_stone"):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = _NT(name)
    pos = m.node("ShaderNodeNewGeometry").outputs["Position"]
    n1 = m.noise(pos, 3.5, 5.0, 0.6)
    n2 = m.noise(pos, 28.0, 3.0, 0.6)
    g = m.math("ADD", m.math("MULTIPLY", n1, 0.6), m.math("MULTIPLY", n2, 0.4))
    col = m.ramp(g, [(0.3, (0.075, 0.07, 0.062)), (0.52, (0.2, 0.185, 0.16)), (0.75, (0.31, 0.29, 0.25))])
    ao = m.node("ShaderNodeAmbientOcclusion", samples=6)
    ao.inputs["Distance"].default_value = 0.09
    occ = m.remap(ao.outputs["AO"], 0.25, 0.95, 0.12, 1.0)
    col = m.mix(1.0, col, m.xyz(occ, occ, occ), "MULTIPLY")
    mp = m.node("ShaderNodeMapping")
    m.put(mp.inputs["Vector"], pos)
    mp.inputs["Scale"].default_value = (9.0, 9.0, 0.8)
    streak = m.noise(mp.outputs[0], 1.0, 3.0, 0.5)
    col = m.mix(m.remap(streak, 0.5, 0.75, 0.0, 0.7), col, (0.02, 0.018, 0.016))            # soot and damp runs
    m.put(m.bsdf.inputs["Base Color"], col)
    m.bsdf.inputs["Roughness"].default_value = 0.9
    pit = m.voronoi(pos, 70.0)
    h = m.math("ADD", m.math("ADD", m.math("MULTIPLY", n2, 0.6), m.math("MULTIPLY", n1, 0.8)), m.math("MULTIPLY", m.remap(pit, 0.0, 0.25, 0.0, 1.0), 0.35))
    tm = m.node("ShaderNodeMapping")                                       # diagonal chisel tooling, worn away in patches
    m.put(tm.inputs["Vector"], pos)
    tm.inputs["Rotation"].default_value = (0.5, 0.3, 0.7)
    tm.inputs["Scale"].default_value = (150.0, 4.0, 4.0)
    tool = m.math("MULTIPLY", m.noise(tm.outputs[0], 1.0, 1.0, 0.4), m.remap(n1, 0.4, 0.62, 0.0, 0.22))
    chip = m.remap(m.voronoi(pos, 7.0, "DISTANCE_TO_EDGE"), 0.0, 0.03, -0.6, 0.0)       # spalled lines and chips
    chip = m.math("MULTIPLY", chip, m.remap(m.noise(pos, 6.0, 2.0), 0.56, 0.68, 0.0, 1.0))
    h = m.math("ADD", m.math("ADD", h, tool), chip)
    m.bump(h, 0.7, 0.012)
    return m.mat


def plain_material(name, colour, rough=0.95):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = _NT(name)
    m.put(m.bsdf.inputs["Base Color"], colour)
    m.bsdf.inputs["Roughness"].default_value = rough
    return m.mat


def web_material(name="MAT_h2_roof_cobweb"):
    """Dusty cobweb sheet: UV = (0..1 from the corner outward, 0..1 across). Threads and torn patches as alpha."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = _NT(name)
    uv = m.node("ShaderNodeSeparateXYZ")
    m.put(uv.inputs[0], m.node("ShaderNodeTexCoord").outputs["UV"])
    r, t = uv.outputs[0], uv.outputs[1]
    pos = m.node("ShaderNodeNewGeometry").outputs["Position"]
    wig = m.math("MULTIPLY", m.math("SUBTRACT", m.noise(pos, 6.0, 3.0), 0.5), 0.3)
    wig2 = m.math("MULTIPLY", m.math("SUBTRACT", m.noise(m.xyz(r, t, 3.7), 4.0, 3.0), 0.5), 0.45)
    rad = m.remap(m.math("ABSOLUTE", m.math("SINE", m.math("MULTIPLY", m.math("ADD", t, wig), 31.0))), 0.0, 0.07, 1.0, 0.0)
    ring = m.remap(m.math("ABSOLUTE", m.math("SINE", m.math("MULTIPLY", m.math("ADD", r, wig2), 23.0))), 0.0, 0.06, 1.0, 0.0)
    threads = m.math("MAXIMUM", rad, m.math("MULTIPLY", ring, 0.7))
    fibre = m.remap(m.noise(m.xyz(m.math("MULTIPLY", r, 3.0), m.math("MULTIPLY", t, 60.0), 0.0), 1.0, 4.0, 0.7), 0.45, 0.8, 0.0, 0.6)
    haze = m.math("ADD", m.remap(m.noise(pos, 11.0, 4.0, 0.7), 0.3, 0.75, 0.0, 0.55), fibre)
    torn = m.remap(m.noise(pos, 3.5, 3.0, 0.6), 0.34, 0.5, 0.0, 1.0)
    a = m.math("MULTIPLY", m.math("ADD", m.math("MULTIPLY", threads, 0.5), haze, clamp=True), torn)
    edge = m.math("ADD", r, m.math("MULTIPLY", m.math("SUBTRACT", m.noise(pos, 7.0, 3.0), 0.5), 0.5))
    a = m.math("MULTIPLY", a, m.remap(edge, 0.6, 0.95, 1.0, 0.0))
    m.put(m.bsdf.inputs["Alpha"], m.math("MULTIPLY", a, 0.7))
    m.put(m.bsdf.inputs["Base Color"], (0.42, 0.4, 0.37))
    m.bsdf.inputs["Roughness"].default_value = 1.0
    if "Subsurface Weight" in m.bsdf.inputs:
        pass
    return m.mat


# ---------------------------------------------------------------------------------------------- the truss
def _zu(yy):
    """Underside of the principal rafter."""
    return 11.0 - 0.5 * yy - PR_DV


def _brace_lines():
    """Centre lines (yy, z) of the lower brace and the arch brace, and their edges toward the spandrels."""
    lb = curve_pts((6.82, 5.28), (4.42, 7.20), np.array((0.625, 0.781)) * 0.28, 40)
    ab = curve_pts((4.06, 7.72), (-0.10, 8.875), np.array((0.2675, 0.9635)) * 0.30, 48)

    def outer(c, off):
        t = np.gradient(c, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        nrm = np.stack([t[:, 1], -t[:, 0]], -1)             # right of travel: travel is inward and up, so this is up and out
        return c + off * nrm

    return lb, ab, outer(lb, 0.105), outer(ab, 0.105)


def _tracery_set():
    lb, ab, lbo, abo = _brace_lines()
    o = lbo[(lbo[:, 0] < 6.735) & (lbo[:, 1] < 7.115)]
    t1 = np.concatenate([[(6.735, 7.115), (o[-1, 0], 7.115)], o[::-1], [(6.735, o[0, 1])]])
    o = abo[(abo[:, 0] < 3.945) & (abo[:, 0] > 0.42)]
    t2 = np.concatenate([[(3.945, _zu(3.945) + 0.015), (3.05, COL_Z0 + 0.015), (o[-1, 0], COL_Z0 + 0.015)], o[::-1], [(3.945, o[0, 1])]])
    t3 = np.array([(0.115, COL_Z1 - 0.015), (2.47, COL_Z1 - 0.015), (0.115, _zu(0.115) + 0.015)])
    return tracery_mesh(t1), tracery_mesh(t2, count=7), tracery_mesh(t3)


def corbel(acc, rng, X, sg, hm):
    """Moulded stone corbel under a wall post, half-decagon in plan, with a grotesque mask under the bell."""
    prof = [(0.0, 0.46, 0.27), (0.085, 0.46, 0.27), (0.1, 0.445, 0.257)]
    for a in np.linspace(0, PI / 2, 6)[1:]:                                # cavetto
        prof.append((0.1 + 0.085 * math.sin(a), 0.445 - 0.085 * (1 - math.cos(a)), 0.257 - 0.06 * (1 - math.cos(a))))
    for a in np.linspace(-PI / 2, PI / 2, 7):                              # roll
        prof.append((0.215 + 0.028 * math.sin(a), 0.362 + 0.028 * math.cos(a), 0.199 + 0.028 * math.cos(a)))
    for t in np.linspace(0, 1, 8)[1:]:                                     # bell
        e = t ** 1.7
        prof.append((0.25 + 0.33 * t, 0.355 - 0.2 * e, 0.195 - 0.085 * e))
    prof.append((0.6, 0.06, 0.05))
    prof = np.array(prof)
    th = []
    for k in range(6):                                                     # half decagon with eased corners
        a = k * PI / 5
        th += [a] if k in (0, 5) else [a - 0.045, a + 0.045]
    th = np.array(th)
    cr = 1.0 / math.cos(PI / 10)
    unit = np.stack([np.cos(th) * np.where((th > 0.01) & (th < PI - 0.01), cr * math.cos(0.045) * 0.985, 1.0),
                     np.sin(th) * np.where((th > 0.01) & (th < PI - 0.01), cr * math.cos(0.045) * 0.985, 1.0)], -1)
    ring = np.stack([unit[None, :, 0] * prof[:, 2][:, None], unit[None, :, 1] * prof[:, 1][:, None] - 0.02], -1)
    ring[:, 0, 1] = ring[:, -1, 1] = -0.02
    N = len(prof)
    C = np.array([X, sg * 7.0, CORBEL_TOP])[None, :] - np.stack([np.zeros(N), np.zeros(N), prof[:, 0]], -1)
    U = np.tile((float(sg), 0.0, 0.0), (N, 1))
    V = np.tile((0.0, -float(sg), 0.0), (N, 1))
    vc = np.linspace(0, 1.2, ring.shape[1] + 1)
    loft(acc, C, U, V, ring, prof[:, 0], vc, 0.5, None, 0)
    tilt = math.radians(rng.uniform(22, 34))
    add_head(acc, hm, (X + rng.uniform(-0.01, 0.01), sg * (7.0 - 0.215), CORBEL_TOP - 0.56), (rng.uniform(-0.12, 0.12), -sg * math.cos(tilt), -math.sin(tilt)),
             rng.uniform(0.145, 0.16), 0.5, 0, clamp=(sg, sg * 7.0))


PENDANT_HB = [(0.118, 0.0), (0.128, 0.03), (0.128, 0.075), (0.085, 0.105), (0.078, 0.135), (0.1, 0.16), (0.14, 0.23), (0.145, 0.275),
              (0.12, 0.34), (0.07, 0.385), (0.062, 0.41), (0.085, 0.425), (0.085, 0.45), (0.05, 0.475), (0.03, 0.53), (0.004, 0.57)]
PENDANT_KP = [(0.165, 0.0), (0.165, 0.27), (0.185, 0.285), (0.185, 0.33), (0.12, 0.37), (0.11, 0.41), (0.15, 0.45), (0.2, 0.54), (0.205, 0.6),
              (0.17, 0.69), (0.1, 0.75), (0.09, 0.78), (0.12, 0.8), (0.12, 0.83), (0.07, 0.87), (0.04, 0.95), (0.005, 1.0)]


def build_truss(i, X, col, mats, rng, tr, heads, hood_side):
    acc = Acc()
    lb, ab, _, _ = _brace_lines()
    col_sag = rng.uniform(0.008, 0.03)
    for sg in (1, -1):
        hood = sg == hood_side
        W = lambda yy, z: np.array([X, sg * yy, z])
        W2 = lambda a: np.stack([np.full(len(a), X), sg * a[:, 0], a[:, 1]], -1)
        pg = lambda yy, z, half=PR_B / 2: peg(acc, rng, W(yy, z), (1, 0, 0), half)
        ny = np.array([0.0, sg, 0.0])                                      # outward
        tone = rng.uniform(0.3, 0.7)
        tv = lambda: float(np.clip(tone + rng.uniform(-0.2, 0.2), 0, 1))

        # principal rafter, seated on the hammer beam / wall top at z 7.5
        c0 = np.array([7.7, 11 - 0.5 * 7.7]) - PR_D / 2 * np.array([SA, CA])
        c1 = np.array([-0.3, 11 + 0.15]) - PR_D / 2 * np.array([SA, CA])
        sp = lambda yy: (7.7 - yy) / CA
        beam(acc, rng, W2(np.array([c0, c1])), PR_B, PR_D, (1, 0, 0), sag=rng.uniform(0.0, 0.018), bow=rng.uniform(-0.01, 0.01),
             cmax=0.034, stops=[(sp(4.4), 0.68), (sp(2.65), 0.56)], ends=(2.05, 0.75), free=(1.96, 0.66),
             cuts=([(W(7.0, HB_Z1), (0, 0, 1)), (W(7.02, 0), -ny)], [(W(0.13, 0), ny)]), tone=tv(), hew=0.008)
        for yy in PURLIN_YY:                                               # pegs of the purlin tenons, up through the soffit
            for dx in (-0.07, 0.07):
                q = np.array([yy + rng.uniform(-0.02, 0.02), 11 - 0.5 * yy]) - PR_D / 2 * np.array([SA, CA])
                peg(acc, rng, W(*q) + (dx, 0, 0), (0, sg * SA, CA), PR_D / 2, 0.011)
        pg(0.42, _zu(0.42) + 0.17), pg(0.6, _zu(0.6) + 0.27)              # to the king post
        pg(2.72, _zu(2.72) + 0.1), pg(2.92, _zu(2.92) + 0.1)              # collar tenon

        # hammer beam
        hb_out = 5.45 if hood else 7.02
        beam(acc, rng, [W(hb_out, 7.3), W(HB_IN, 7.3)], PR_B, HB_Z1 - HB_Z0, (1, 0, 0), cmax=0.036,
             ends=(0.12 if hood else 0.42, 1.0), tone=tv(), hew=0.008, sag=0.0)
        pg(4.04, 7.37), pg(4.17, 7.33)                                    # hammer post tenon
        add_head(acc, heads.pop(), W(HB_IN - 0.05, 7.27), (rng.uniform(-0.1, 0.1), -sg * 0.9, -0.42), rng.uniform(0.15, 0.165), tv())
        lathe(acc, rng, W(HP_Y + 0.01, HB_Z0 + 0.005), PENDANT_HB, tone=tv())

        # hammer post
        beam(acc, rng, [W(HP_Y, HB_Z1), W(HP_Y, 8.95)], PR_B, 0.28, (1, 0, 0), cmax=0.03, ends=(0.52, 0.62), free=(0.0, 0.6),
             cuts=((), [(W(HP_Y, _zu(HP_Y) + 0.002), (0, -sg * SA, -CA))]), tone=tv(), shakes=0.6)
        pg(HP_Y - 0.03, 7.72), pg(HP_Y + 0.02, 7.9)                       # arch brace tenon
        pg(HP_Y - 0.04, _zu(HP_Y) + 0.14), pg(HP_Y + 0.05, _zu(HP_Y) + 0.1)

        # arch brace under the collar
        beam(acc, rng, W2(ab), 0.22, 0.24, (1, 0, 0), cmax=0.03, ends=(0.4, 0.5), free=(0.25, 0.3),
             cuts=([(W(3.958, 0), -ny)], [(W(0.11, 0), ny)]), tone=tv(), step=0.1, sag=0.0)
        add_tracery(acc, tr[1], X, sg, tv())
        add_tracery(acc, tr[2], X, sg, tv())

        if not hood:
            beam(acc, rng, [W(6.86, CORBEL_TOP), W(6.86, HB_Z0)], PR_B, 0.28, (1, 0, 0), cmax=0.032, ends=(0.72, 0.16), tone=tv())
            beam(acc, rng, W2(lb), 0.22, 0.24, (1, 0, 0), cmax=0.03, ends=(0.55, 0.9), free=(0.42, 0.72),
                 cuts=([(W(6.722, 0), -ny)], [(W(0, HB_Z0 + 0.002), (0, 0, -1))]), tone=tv(), step=0.1, sag=0.0)
            add_tracery(acc, tr[0], X, sg, tv())
            pg(6.84, 5.36), pg(6.9, 5.56)                                 # lower brace into the wall post
            pg(4.5, 7.24), pg(4.72, 7.2)                                  # lower brace into the hammer beam
            pg(6.82, 7.31), pg(6.92, 7.26)                                # wall post tenon
        pg(1.0, COL_Z0 + 0.13 - col_sag), pg(1.3, COL_Z0 + 0.17 - col_sag)   # arch brace to collar

    # collar, king post, the boss and drop under the collar
    beam(acc, rng, [(X, -3.3, 9.15), (X, 3.3, 9.15)], 0.26, COL_Z1 - COL_Z0, (1, 0, 0), sag=col_sag, cmax=0.03,
         stops=[(3.3, 1.15)], ends=(1.12, 1.12), free=(0.96, 0.96),
         cuts=([((X, -3.0, _zu(3.0) - 0.002), (0, SA, -CA))], [((X, 3.0, _zu(3.0) - 0.002), (0, -SA, -CA))]), hew=0.008)
    beam(acc, rng, [(X, 0, COL_Z1 - col_sag), (X, 0, 10.93)], PR_B, 0.26, (1, 0, 0), cmax=0.032, ends=(0.2, 0.55), shakes=1.4)
    for yy in (-0.06, 0.05):
        peg(acc, rng, (X, yy, 9.14 - col_sag), (1, 0, 0), 0.13)
    lathe(acc, rng, (X, 0, COL_Z0 - col_sag + 0.002), PENDANT_KP, tone=rng.uniform(0.3, 0.7))
    return acc.obj(f"HALL2_Roof_Truss_{i}", col, mats)


# ---------------------------------------------------------------------------------------------- the rest of the roof
def _rp(x, sg, q, h):
    """Point on the roof slope: q metres down from the ridge line, h square to the slope (up is positive)."""
    return np.array([x, sg * (q * CA + h * SA), 11.0 - q * SA + h * CA])


def build(col, spec):
    rng = np.random.default_rng(1818)
    X0, X1 = spec.X0, spec.X1
    TX = list(spec.TRUSS_X)
    oak = oak_material("MAT_h2_roof_oak")
    boards_mat = oak_material("MAT_h2_roof_boards", light=(0.1, 0.072, 0.048), mid=(0.05, 0.034, 0.023), dark=(0.014, 0.01, 0.007), soot=0.6, stain=1.0, dust=0.0)
    stone = stone_material()

    tr = _tracery_set()
    hood_x = [x for x in TX if spec.HEARTH["x0"] < x < spec.HEARTH["x1"]]
    hood_sg = 1 if spec.HEARTH["y_back"] > 0 else -1
    n_corbel = sum(1 for x in TX for sg in (1, -1) if not (x in hood_x and sg == hood_sg))
    stone_heads = [head_mesh(rng) for _ in range(n_corbel)]
    cor = Acc()
    for i, X in enumerate(TX):
        heads = [head_mesh(rng) for _ in range(2)]
        build_truss(i, X, col, [oak], np.random.default_rng(100 + i), tr, heads, hood_sg if X in hood_x else 0)
        for sg in (1, -1):
            if not (X in hood_x and sg == hood_sg):
                corbel(cor, rng, X, sg, stone_heads.pop())
    cor.obj("HALL2_Roof_Corbels", col, [stone])

    # purlins, ridge piece and wall plates, tenoned between the trusses
    pur = Acc()
    spans = [(X0 if k == 0 else TX[k - 1] + PR_B / 2 - 0.003, X1 if k == len(TX) else TX[k] - PR_B / 2 + 0.003) for k in range(len(TX) + 1)]
    for (xa, xb) in spans:
        short = xb - xa < 1.0
        e = (0.05, 0.05) if short else (0.22, 0.22)
        beam(pur, rng, [(xa, 0, 10.76), (xb, 0, 10.76)], 0.22, 0.30, (0, 1, 0), sag=0 if short else rng.uniform(0.0, 0.02), ends=e, cmax=0.026)
        for sg in (1, -1):
            for yy in PURLIN_YY:
                a, b = _rp(xa, sg, yy / CA, -PU_D / 2), _rp(xb, sg, yy / CA, -PU_D / 2)
                beam(pur, rng, [a, b], PU_B, PU_D, (0, sg * CA, -SA), sag=0 if short else rng.uniform(0.004, 0.03), bow=rng.uniform(-0.012, 0.012),
                     ends=(0.05, 0.05) if short else (0.3, 0.3), cmax=0.03, hew=0.008, twist=rng.uniform(-0.03, 0.03))
            pa, pb = xa, xb
            if sg == hood_sg and pb > spec.HEARTH["x0"] and pa < spec.HEARTH["x1"]:      # the plate stops against the hearth hood
                if pa < spec.HEARTH["x0"]:
                    pb = spec.HEARTH["x0"] - 0.02
                elif pb > spec.HEARTH["x1"]:
                    pa = spec.HEARTH["x1"] + 0.02
                else:
                    continue
            ends_x = (pa, pb) if sg > 0 else (pb, pa)
            beam(pur, rng, [(ends_x[0], sg * 6.88, 7.33), (ends_x[1], sg * 6.88, 7.33)], 0.24, 0.30, (0, sg, 0), cmax=0.03,
                 cmul=(0.3, 0.3, 0.6, 2.6), ends=(0.05, 0.05) if short else (0.2, 0.2), sag=0.0)
    pur.obj("HALL2_Roof_Purlins", col, [oak])

    # wind braces: curved, in the plane of the slope, from each principal up to the purlin
    wb = Acc()
    for k, X in enumerate(TX):
        for sx in (1, -1):
            if (sx > 0 and k == len(TX) - 1) or (sx < 0 and k == 0):
                continue
            xa = X + sx * PR_B / 2
            for sg in (1, -1):
                for yy in PURLIN_YY:
                    qp = yy / CA
                    F, H = np.array([xa - sx * 0.1, qp + 1.25]), np.array([xa + sx * 1.35, qp + 0.01])
                    bul = _unit(np.array([xa, qp + 0.11]) - (F + H) / 2) * 0.17
                    c = curve_pts(F, H, bul, 26)
                    pts = np.array([_rp(x, sg, q, -PU_D / 2) for x, q in c])
                    beam(wb, rng, pts, 0.07, 0.2, (0, sg * SA, CA), cmax=0.014, cmin=0.003, ends=(0.4, 0.55), free=(0.36, 0.52), hew=0.003,
                         cuts=([((xa + sx * 0.002, 0, 0), (sx, 0, 0))], [(_rp(0, sg, qp + PU_B / 2 - 0.002, 0), (0, sg * CA, -SA))]), shakes=0.7, step=0.1)
    wb.obj("HALL2_Roof_WindBraces", col, [oak])

    # common rafters
    xs = []
    for k in range(len(TX) - 1):
        n = round((TX[k + 1] - TX[k]) / 0.42)
        xs += list(np.linspace(TX[k], TX[k + 1], n + 1)[:-1])
    xs += [TX[-1], X0 + 0.05, X1 - 0.05]
    raf = Acc()
    for x in xs:
        end = abs(x) > X1 - 0.2
        for sg in (1, -1):
            xx = x + (0 if end else rng.uniform(-0.02, 0.02))
            beam(raf, rng, [_rp(xx, sg, 8.1, CR_D / 2), _rp(xx + rng.uniform(-0.015, 0.015), sg, -0.12, CR_D / 2)], CR_B, CR_D, (1, 0, 0),
                 sag=rng.uniform(0.0, 0.014), bow=rng.uniform(-0.012, 0.012), cmax=0.012, cmin=0.003, ends=(0.1, 0.45), free=(0.0, 0.42),
                 cuts=((), [((0, 0, 0), (0, sg, 0))]), step=0.3, hew=0.004, fine=False, shakes=0.35)
    raf.obj("HALL2_Roof_Rafters", col, [oak])

    # boarding: rows of oak boards along the hall, butted on the rafters, with gaps; a black sheet above stands for the roof covering
    bd = Acc()
    joints = sorted(xs)
    for sg in (1, -1):
        q = 0.012
        while q < 8.14:
            wdt = rng.uniform(0.19, 0.31)
            x = X0 - 0.25
            while x < X1 + 0.25:
                ln = rng.uniform(2.4, 5.6)
                xe = X1 + 0.25 if x + ln > X1 - 0.6 else min(joints, key=lambda j: abs(j - (x + ln)))
                lift = rng.uniform(0.0, 0.006)
                beam(bd, rng, [_rp(x + 0.002, sg, q + wdt / 2, CR_D + 0.013 + lift), _rp(xe - 0.002, sg, q + wdt / 2 + rng.uniform(-0.004, 0.004), CR_D + 0.013 + lift * rng.uniform(0, 2))],
                     wdt, 0.026, (0, sg * CA, -SA), cmax=0.003, cmin=0.002, ends=(0.02, 0.02), step=0.9, hew=0.0025, fine=False, shakes=0.0,
                     twist=rng.uniform(-0.03, 0.03), tone=rng.uniform(0.15, 0.8))
                x = xe
            q += wdt + rng.uniform(0.002, 0.009)
        ends_x = (X0 - 0.25, X1 + 0.25) if sg > 0 else (X1 + 0.25, X0 - 0.25)                # closing board in the wall head under the eaves
        beam(bd, rng, [(ends_x[0], sg * 7.09, 7.44), (ends_x[1], sg * 7.09, 7.44)], 0.04, 0.28, (0, sg, 0), cmax=0.003, cmin=0.002, fine=False, shakes=0, step=2.0)
    bd.obj("HALL2_Roof_Boards", col, [boards_mat])
    bk = Acc()                                                             # a lid: sheet over the boards with skirts at eaves and gables
    hb = CR_D + 0.07
    for sg in (1, -1):
        xa, xb = X0 - 0.4, X1 + 0.4
        quads = [[_rp(xa, sg, -0.3, hb), _rp(xb, sg, -0.3, hb), _rp(xb, sg, 8.4, hb), _rp(xa, sg, 8.4, hb)],
                 [_rp(xa, sg, 8.4, hb), _rp(xb, sg, 8.4, hb), _rp(xb, sg, 8.4, -0.35), _rp(xa, sg, 8.4, -0.35)]]
        for x in (xa, xb):
            quads.append([_rp(x, sg, -0.3, hb), _rp(x, sg, 8.4, hb), _rp(x, sg, 8.4, -0.35), _rp(x, sg, -0.3, -0.35)])
        for p in quads:
            bk.add(p, [[0, 1, 2, 3]], np.zeros((1, 4, 2)))
    bk.obj("HALL2_Roof_Backing", col, [plain_material("MAT_h2_roof_backing", (0.004, 0.004, 0.004))])

    # cobwebs in the high angles: sagging sheets between a purlin and a principal, and beside the king posts
    wm = web_material()
    web = Acc()

    def sheet(apex, a, b, sag):
        nr, na = 9, 13
        r = np.linspace(0.02, 1, nr)[:, None]
        t = np.linspace(0, 1, na)[None, :]
        reach = r * (1 - 0.28 * np.sin(PI * t) * r)
        P = apex[None, None, :] + reach[..., None] * ((1 - t)[..., None] * a[None, None, :] + t[..., None] * b[None, None, :])
        P[..., 2] -= sag * np.sin(PI * t) * r * r
        idx = np.arange(nr * na).reshape(nr, na)
        quads = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
        uvg = np.stack([np.broadcast_to(r, (nr, na)), np.broadcast_to(t, (nr, na))], -1).reshape(-1, 2)
        web.add(P.reshape(-1, 3), quads, uvg[quads])

    for X in TX:
        for sg in (1, -1):
            for yy in PURLIN_YY:
                for sx in (1, -1):
                    if rng.random() < 0.55 and X0 + 1 < X + sx * 1.0 < X1 - 1:
                        apex = _rp(X + sx * PR_B / 2, sg, yy / CA + 0.08, -PU_D + 0.02)
                        a = np.array([sx * rng.uniform(0.45, 1.0), 0, 0]) + (_rp(0, sg, 0, -0.02) - _rp(0, sg, 0, 0))
                        b = (_rp(0, sg, rng.uniform(0.4, 0.9), -0.12) - _rp(0, sg, 0, 0))
                        sheet(apex, a, b, rng.uniform(0.05, 0.16))
            if rng.random() < 0.7:
                sx = rng.choice((-1, 1))
                apex = np.array([X + sx * 0.152, sg * 0.14, _zu(0.14) - 0.01])
                sheet(apex, np.array([sx * 0.05, 0, -rng.uniform(0.35, 0.7)]), np.array([sx * 0.05, sg * rng.uniform(0.45, 0.9), 0]) * np.array([1, 1, 1]) + np.array([0, 0, -0.5 * 0.6]), rng.uniform(0.03, 0.09))
    web.obj("HALL2_Roof_Cobwebs", col, [wm])

    if os.environ.get("H2_ROOF_SHELL"):                                    # test aid only: dark stand-in walls and floor so test light is honest
        sh = Acc()
        z1 = 11.3
        for a, b in (((X0, -7), (X1, -7)), ((X1, -7), (X1, 7)), ((X1, 7), (X0, 7)), ((X0, 7), (X0, -7))):
            sh.add([(a[0], a[1], 0), (b[0], b[1], 0), (b[0], b[1], z1), (a[0], a[1], z1)], [[0, 1, 2, 3]], np.zeros((1, 4, 2)))
        sh.add([(X0, -7, 0), (X1, -7, 0), (X1, 7, 0), (X0, 7, 0)], [[0, 1, 2, 3]], np.zeros((1, 4, 2)))
        sh.obj("HALL2_Roof_TESTSHELL", col, [plain_material("MAT_h2_roof_testshell", (0.12, 0.115, 0.105))])
