"""pub2 furnishings: the loose and fixed furniture and the dressing of the Ten Bells public bar.

Six marble-topped cast-iron tables, sixteen chairs of three patterns (Windsor spindle-back, lath-back, bentwood), the
fixed bench on the west wall, the settle, the upright piano and stool, the coat stand with simulated wet coats, three
spittoons, the drop-dial clock, four framed prints, pasted bills, everything on the tables, and the sawdust and litter.

Method (as hall2/joinery.py): every piece is its own closed mesh island collected as numpy chunks and joined per
assembly and material into a handful of objects; a bevel modifier softens every arris; turned work is lathed, bent
work is swept, shaped boards are cut from outlines. Point attributes carry a per-piece tone (p2tone), a wear amount
(p2wear) and a colour (p2col) into the materials. Floor-standing furniture registers its real footprint (the convex
hull of its vertices) and build() prints an overlap report.

The assembler may set WALL_FACE (how far the shell's papered wall face stands from the nominal wall plane) before
calling build(): pasted bills sit on it.
"""
import math
from pathlib import Path

import bmesh
import bpy
import numpy as np

PI = math.pi
PRE = "PUB2_Furnishings_"
MP = "MAT_p2_furnishings_"
ART = Path(__file__).resolve().parent.parent / "art"
WALL_FACE = 0.0124         # pasted bills lie on the shell's wallpaper, which stands this far inside the nominal wall plane
HANG_OFF = 0.055           # the backs of hung frames (mid height) stand this far off the nominal wall plane
SEED = 1888

LIGHTS = []                # the piano candles are guttered and unlit


# ------------------------------------------------------------------------------------------------ small maths
def sm(x, e0, e1):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _hash(ix, iy, s):
    n = (ix * 374761393 + iy * 668265263 + s * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def vnoise(x, y, seed=0):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = _hash(ix, iy, seed), _hash(ix + 1, iy, seed)
    c, d = _hash(ix, iy + 1, seed), _hash(ix + 1, iy + 1, seed)
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy


def fbm(x, y, seed=0, octaves=3):
    v, amp, tot = 0.0, 1.0, 0.0
    for o in range(octaves):
        v = v + amp * vnoise(np.asarray(x) * 2 ** o, np.asarray(y) * 2 ** o, seed + 31 * o)
        tot += amp
        amp *= 0.5
    return v / tot


def rot(yaw=0.0, pitch=0.0, roll=0.0):
    """Rows are the local axes in the parent. pitch > 0 leans local z towards -y; roll > 0 leans local z towards +x."""
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    rz = np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1.0]])
    rx = np.array([[1.0, 0, 0], [0, cp, sp], [0, -sp, cp]])
    ry = np.array([[cr, 0, -sr], [0, 1.0, 0], [sr, 0, cr]])
    return ry @ rx @ rz


class Fr:
    """A placement: world = local @ M + o."""

    def __init__(self, o=(0, 0, 0), M=None, yaw=0.0, pitch=0.0, roll=0.0):
        self.o = np.asarray(o, np.float64)
        self.M = rot(yaw, pitch, roll) if M is None else np.asarray(M, np.float64)

    def __call__(self, p):
        return np.asarray(p, np.float64) @ self.M + self.o

    def vec(self, d):
        return np.asarray(d, np.float64) @ self.M

    def inv(self, p):
        return (np.asarray(p, np.float64) - self.o) @ np.linalg.inv(self.M)

    def sub(self, o=(0, 0, 0), yaw=0.0, pitch=0.0, roll=0.0, M=None):
        Mc = rot(yaw, pitch, roll) if M is None else np.asarray(M, np.float64)
        return Fr(self(np.asarray(o, np.float64)), Mc @ self.M)


XZY = ((1.0, 0, 0), (0, 0, 1.0), (0, 1.0, 0))      # local (a, b, t) -> (x, z, y): a board standing in the x-z plane, thickness along y
YZX = ((0, 1.0, 0), (0, 0, 1.0), (1.0, 0, 0))      # local (a, b, t) -> (y, z, x)
ID = Fr()


def along(p0, p1):
    """A frame with its z axis from p0 to p1 and the length."""
    p0, p1 = np.asarray(p0, np.float64), np.asarray(p1, np.float64)
    g = p1 - p0
    L = float(np.linalg.norm(g))
    g = g / L
    a = np.cross(g, (0.0, 0.0, 1.0))
    if np.linalg.norm(a) < 1e-6:
        a = np.array([1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    return Fr(p0, np.array([a, np.cross(g, a), g])), L


def hermite(ctrl, t):
    ctrl = np.asarray(ctrl, np.float64)
    x, y = ctrl[:, 0], ctrl[:, 1]
    m = np.gradient(y, x)
    i = np.clip(np.searchsorted(x, t) - 1, 0, len(x) - 2)
    h = x[i + 1] - x[i]
    s = (t - x[i]) / h
    return (2 * s ** 3 - 3 * s ** 2 + 1) * y[i] + (s ** 3 - 2 * s ** 2 + s) * h * m[i] + (-2 * s ** 3 + 3 * s ** 2) * y[i + 1] + (s ** 3 - s ** 2) * h * m[i + 1]


def turning(ctrl, beads=(), n=36):
    """A lathe profile (r, z) from control points (z, r) and beads (z, half width, height; negative height = a cut ring)."""
    ctrl = np.asarray(ctrl, np.float64)
    z = np.linspace(ctrl[0, 0], ctrl[-1, 0], n)
    for zb, w, h in beads:
        z = np.concatenate([z, zb + w * np.linspace(-1.5, 1.5, 9)])
    z = np.unique(np.clip(z, ctrl[0, 0], ctrl[-1, 0]))
    z = z[np.concatenate([[True], np.diff(z) > 0.0006])]
    r = hermite(ctrl, z)
    for zb, w, h in beads:
        r = r + h * np.exp(-((z - zb) / w) ** 2 * 2.2)
    return np.column_stack([np.maximum(r, 0.0015), z])


def crv(pts, n, closed=False):
    """Catmull-Rom through 3D (or 2D) points, n samples."""
    P = np.asarray(pts, np.float64)
    m = len(P)
    if closed:
        t = np.linspace(0, m, n, endpoint=False)
        idx = lambda k: P[k % m]
    else:
        t = np.linspace(0, m - 1, n)
        idx = lambda k: P[np.clip(k, 0, m - 1)]
    i = np.floor(t).astype(int)
    if not closed:
        i = np.minimum(i, m - 2)
    s = (t - i)[:, None]
    p0, p1, p2, p3 = idx(i - 1), idx(i), idx(i + 1), idx(i + 2)
    return 0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s ** 3)


def soften(pts, keep=lambda p: False, it=2):
    """Round an outline by corner cutting; corners for which keep(point) is true stay sharp."""
    P = [np.asarray(p, np.float64) for p in pts]
    for _ in range(it):
        out = []
        n = len(P)
        for i in range(n):
            a, b = P[i], P[(i + 1) % n]
            out.append(a if keep(a) else 0.75 * a + 0.25 * b)
            out.append(b if keep(b) else 0.25 * a + 0.75 * b)
        P = [p for i, p in enumerate(out) if np.linalg.norm(p - out[i - 1]) > 1e-7]
    return np.array(P)


def circ(r, n=10, ry=None):
    th = np.arange(n) * 2 * PI / n
    return np.column_stack([r * np.cos(th), (r if ry is None else ry) * np.sin(th)])


def rrect(a, b, r, n=3):
    """Rounded rectangle outline, half sizes a, b."""
    r = min(r, a * 0.98, b * 0.98)
    out = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for j in range(n + 1):
            th = k * PI / 2 + j * (PI / 2) / n
            out.append((sx * (a - r) + r * math.cos(th), sy * (b - r) + r * math.sin(th)))
    return np.array(out)


def hull2(pts):
    pts = np.unique(np.round(np.asarray(pts, np.float64)[:, :2], 4), axis=0)
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    if len(pts) < 3:
        return pts

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]
    return np.array(half(pts) + half(pts[::-1]))


def sat(P, Q):
    """Do two convex polygons overlap?"""
    for A in (P, Q):
        e = np.roll(A, -1, axis=0) - A
        nrm = np.column_stack([-e[:, 1], e[:, 0]])
        a, b = P @ nrm.T, Q @ nrm.T
        if np.any((a.max(0) < b.min(0)) | (b.max(0) < a.min(0))):
            return False
    return True


def poly_rect(cx, cy, hw, hd, yaw=0.0):
    ax, ay = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    c = np.array([cx, cy])
    return np.array([c + sx * hw * ax + sy * hd * ay for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def poly_circ(cx, cy, r, n=16):
    th = np.arange(n) * 2 * PI / n
    return np.column_stack([cx + r * np.cos(th), cy + r * np.sin(th)])


class Reg:
    """Footprints of zones and floor-standing furniture."""

    def __init__(self):
        self.items = []

    def add(self, name, poly, kind="furn"):
        self.items.append((name, np.asarray(poly, np.float64), kind))

    def hits(self, poly, skip=()):
        return [n for n, q, k in self.items if n not in skip and sat(poly, q)]

    def inside(self, x, y, margin=0.0):
        p = poly_circ(x, y, max(margin, 0.004), 8)
        return bool(self.hits(p))

    def report(self):
        furn = [(n, q) for n, q, k in self.items if k == "furn"]
        bad = []
        for i, (n, q) in enumerate(furn):
            for m, r, k in self.items:
                if k == "zone" and sat(q, r):
                    bad.append((n, m))
            for m, r in furn[i + 1:]:
                if sat(q, r):
                    bad.append((n, m))
        meant = {("bench", "west wall"), ("spittoon 2", "hearth"), ("table 2", "chair tipped on table 2")}   # against the wall; spec position; leaning on it
        bad = [b for b in bad if b not in meant]
        print(f"PART STATS note overlap check: {len(furn)} floor-standing pieces, {len(bad)} overlaps {bad[:12]}")
        return bad


# ------------------------------------------------------------------------------------------------ geometry collector
class Asm:
    """Collects separate closed pieces as numpy chunks and turns them into one object."""

    def __init__(self, seed, uvjit=True):
        self.v, self.lv, self.ps, self.uv, self.tone, self.wear, self.col = [], [], [], [], [], [], []
        self.n = 0
        self.rng = np.random.default_rng(seed)
        self.uvjit = uvjit

    def add(self, verts, loops, sizes, uvs, wear=0.0, tone=None, col=(0.5, 0.5, 0.5)):
        verts = np.asarray(verts, np.float64).reshape(-1, 3)
        n = len(verts)
        self.v.append(verts)
        self.lv.append(np.asarray(loops, np.int64).ravel() + self.n)
        self.ps.append(np.asarray(sizes, np.int64).ravel())
        uvs = np.asarray(uvs, np.float64).reshape(-1, 2)
        self.uv.append(uvs + self.rng.random(2) * (6.0, 3.0) if self.uvjit else uvs)
        self.tone.append(np.full(n, self.rng.random() if tone is None else tone))
        self.wear.append(np.broadcast_to(np.asarray(wear, np.float64), (n,)).copy())
        self.col.append(np.broadcast_to(np.asarray(col, np.float64)[:3], (n, 3)).copy())
        self.n += n

    def tube(self, rings, caps=True, **kw):
        """A stack of rings (k, n, 3), closed round each ring; the grain runs along the stack."""
        rings = np.asarray(rings, np.float64)
        k, n, _ = rings.shape
        d = np.linalg.norm(np.diff(rings, axis=0), axis=2)
        U = np.vstack([np.zeros((1, n)), np.cumsum(d, 0)])
        e = np.linalg.norm(np.roll(rings, -1, axis=1) - rings, axis=2)
        V = np.hstack([np.zeros((k, 1)), np.cumsum(e, 1)])
        V = np.broadcast_to(V.mean(0), V.shape)
        UV = np.stack([np.hstack([U, U[:, :1]]), V], -1)
        idx = np.arange(k * n).reshape(k, n)
        nxt = np.roll(idx, -1, axis=1)
        quads = np.stack([idx[:-1], nxt[:-1], nxt[1:], idx[1:]], -1).reshape(-1)
        quv = np.stack([UV[:-1, :-1], UV[:-1, 1:], UV[1:, 1:], UV[1:, :-1]], 2).reshape(-1, 2)
        loops, sizes, uvs = [quads], [np.full((k - 1) * n, 4)], [quv]
        if caps:
            for ring, ids in ((rings[0], idx[0][::-1]), (rings[-1], idx[-1])):
                c = ring.mean(0)
                ed = np.roll(ring, -1, axis=0) - ring
                el = np.linalg.norm(ed, axis=1)
                e1 = ed[int(np.argmax(el))] / max(el.max(), 1e-9)                # the grain of a cap runs along its longest edge
                nrm = np.cross(ring[1] - ring[0], ring[2] - ring[1])
                if np.linalg.norm(nrm) < 1e-14:
                    nrm = np.cross(ring[1] - c, ring[2] - c)
                nrm /= max(np.linalg.norm(nrm), 1e-14)
                e2 = np.cross(nrm, e1)
                if el.max() > U.max() * 1.5 and n <= 8:                         # a broad face (a panel): face grain
                    puv = np.stack([(ring - c) @ e1, (ring - c) @ e2], -1)
                else:                                                           # end grain: little streaking
                    puv = np.stack([(ring - c) @ e2 * 0.2, (ring - c) @ e1], -1)
                loops.append(ids)
                sizes.append([n])
                uvs.append(puv[ids % n])
        self.add(rings.reshape(-1, 3), np.concatenate(loops), np.concatenate([np.ravel(s) for s in sizes]), np.concatenate(uvs), **kw)

    def shell(self, T, B, uv=None, **kw):
        """A closed piece between two grids (nu, nv, 3): top T, bottom B, stitched round the edge. uv: (nu, nv, 2) or None."""
        T, B = np.asarray(T, np.float64), np.asarray(B, np.float64)
        nu, nv, _ = T.shape
        N = nu * nv
        idx = np.arange(N).reshape(nu, nv)
        a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
        top = np.stack([a, b, c, d], -1).reshape(-1)
        bot = np.stack([a, d, c, b], -1).reshape(-1)
        per = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
        pn = np.roll(per, -1)
        side = np.stack([per, pn, pn + N, per + N], -1).reshape(-1)
        if uv is None:
            dj = np.linalg.norm(np.diff(T, axis=1), axis=2)
            U = np.hstack([np.zeros((nu, 1)), np.cumsum(dj, 1)])
            di = np.linalg.norm(np.diff(T, axis=0), axis=2)
            V = np.vstack([np.zeros((1, nv)), np.cumsum(di, 0)])
            uv = np.stack([U, V], -1)
        f = np.asarray(uv, np.float64).reshape(-1, 2)
        uvs = np.concatenate([f[top], f[bot], f[side % N]])
        nq = (nu - 1) * (nv - 1)
        self.add(np.vstack([T.reshape(-1, 3), B.reshape(-1, 3)]), np.concatenate([top, bot + N, side]),
                 np.concatenate([np.full(2 * nq, 4), np.full(len(per), 4)]), uvs, **kw)

    def sheet(self, P, th, uv=None, **kw):
        """A thin closed sheet: grid P thickened by th along its own normals (downwards)."""
        P = np.asarray(P, np.float64)
        du = np.gradient(P, axis=0)
        dv = np.gradient(P, axis=1)
        n = np.cross(du, dv)
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
        self.shell(P, P - n * th, uv=uv, **kw)

    def plate(self, outer, holes, fr, t0, t1, grain=(1.0, 0.0), **kw):
        """A board cut to an outline (with holes) in local (a, b), thickness along local t from t0 to t1."""
        loops2 = [np.asarray(outer, np.float64)] + [np.asarray(h, np.float64) for h in holes]
        pts = np.concatenate(loops2)
        n = len(pts)
        bm = bmesh.new()
        bv = [bm.verts.new((p[0], p[1], 0.0)) for p in pts]
        start, edges = 0, []
        for lp in loops2:
            m = len(lp)
            for i in range(m):
                edges.append(bm.edges.new((bv[start + i], bv[start + (i + 1) % m])))
            start += m
        bm.verts.index_update()
        bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=edges)
        tris = np.array([[v.index for v in f.verts] for f in bm.faces], np.int64).reshape(-1, 3)
        bm.free()
        g = np.asarray(grain, np.float64)
        g /= np.linalg.norm(g)
        perp = np.array([-g[1], g[0]])
        u, v = pts @ g, pts @ perp
        front = fr(np.column_stack([pts, np.full(n, t1)]))
        back = fr(np.column_stack([pts, np.full(n, t0)]))
        loops, sizes, uvs = [tris.ravel(), (tris[:, ::-1] + n).ravel()], [np.full(2 * len(tris), 3)], []
        cap_uv = np.column_stack([u, v])
        uvs += [cap_uv[tris.ravel()], cap_uv[tris[:, ::-1].ravel()]]
        start = 0
        for lp in loops2:
            m = len(lp)
            i0 = np.arange(start, start + m)
            i1 = np.roll(i0, -1)
            loops.append(np.stack([i0, i1, i1 + n, i0 + n], -1).ravel())
            sizes.append(np.full(m, 4))
            th = abs(t1 - t0)
            z0 = np.zeros(m)
            uvs.append(np.stack([np.column_stack([u[i0], z0]), np.column_stack([u[i1], z0]),
                                 np.column_stack([u[i1], z0 + th]), np.column_stack([u[i0], z0 + th])], 1).reshape(-1, 2))
            start += m
        self.add(np.vstack([front, back]), np.concatenate(loops), np.concatenate(sizes), np.concatenate(uvs), **kw)

    def obj(self, name, col, mat, bevel=0.0015, seg=2):
        if not self.v:
            return None
        v = np.concatenate(self.v)
        lv = np.concatenate(self.lv)
        ps = np.concatenate(self.ps)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(v))
        me.vertices.foreach_set("co", v.ravel())
        me.loops.add(len(lv))
        me.loops.foreach_set("vertex_index", lv.astype(np.int32))
        me.polygons.add(len(ps))
        starts = np.concatenate([[0], np.cumsum(ps)[:-1]]).astype(np.int32)
        me.polygons.foreach_set("loop_start", starts)
        me.polygons.foreach_set("loop_total", ps.astype(np.int32))
        me.update(calc_edges=True)
        uvl = me.uv_layers.new(name="p2uv")
        uvl.uv.foreach_set("vector", np.concatenate(self.uv).ravel())
        for nm, arr in (("p2tone", self.tone), ("p2wear", self.wear)):
            at = me.attributes.new(nm, "FLOAT", "POINT")
            at.data.foreach_set("value", np.concatenate(arr))
        at = me.attributes.new("p2col", "FLOAT_COLOR", "POINT")
        c = np.concatenate(self.col)
        at.data.foreach_set("color", np.column_stack([c, np.ones(len(c))]).ravel())
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(me)
        bm.free()
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        me.materials.append(mat)
        ob = bpy.data.objects.new(name, me)
        col.objects.link(ob)
        if bevel:
            b = ob.modifiers.new("Arris", "BEVEL")
            b.width, b.segments, b.limit_method, b.angle_limit = bevel, seg, "ANGLE", math.radians(32)
            b.use_clamp_overlap = False
            b.miter_outer = "MITER_ARC"
            w = ob.modifiers.new("Normals", "WEIGHTED_NORMAL")
            w.keep_sharp, w.weight = False, 60
        else:
            me.set_sharp_from_angle(angle=math.radians(42))
        return ob


WOODS = ("wood", "woodtop", "deal", "piano")
BEVEL = {"wood": 0.0016, "woodtop": 0.0016, "deal": 0.0018, "piano": 0.0013, "iron": 0.0012, "marble": 0.0014, "brass": 0.0006,
         "pewter": 0.0007, "glass": 0.0005, "bottle": 0.0006, "pane": 0.0004, "gen": 0.0004}


class Parts:
    """One assembly: an Asm per material key."""

    def __init__(self, group, seed, fine=1.0):
        self.group, self.seed, self.a, self.fine = group, seed, {}, fine

    def __getitem__(self, key):
        if key not in self.a:
            self.a[key] = Asm(self.seed + 7919 * (len(self.a) + 1), uvjit=not key.startswith("img_"))
        return self.a[key]

    def mark(self):
        return {k: len(a.v) for k, a in self.a.items()}

    def chunks(self, m):
        for k, a in self.a.items():
            for i in range(m.get(k, 0), len(a.v)):
                yield k, a, i

    def verts(self, m):
        return np.concatenate([a.v[i] for k, a, i in self.chunks(m)])

    def move(self, m, fn):
        for k, a, i in self.chunks(m):
            a.v[i] = fn(a.v[i])

    def wear(self, m, fn, keys=WOODS):
        for k, a, i in self.chunks(m):
            if k in keys:
                a.wear[i] = np.maximum(a.wear[i], fn(a.v[i]))

    def objs(self, col, M):
        out = []
        for k, a in self.a.items():
            base = k.split("_")[0] if k.startswith(("img_", "coat")) else k
            bev = BEVEL.get(base, 0.0) * self.fine
            ob = a.obj(PRE + self.group + "_" + k, col, M[k], bevel=bev)
            if ob:
                out.append(ob)
        return out


# ------------------------------------------------------------------------------------------------ primitives
def lathe(asm, fr, prof, seg=24, rot_=0.0, mod=None, sx=1.0, sy=1.0, **kw):
    prof = np.asarray(prof, np.float64)
    th = rot_ + np.arange(seg) * 2 * PI / seg
    r = np.maximum(prof[:, 0], 0.0003)[:, None] * np.ones((1, seg))
    if mod is not None:
        r = r * mod(th[None, :], prof[:, 1][:, None])
    rings = np.stack([r * np.cos(th) * sx, r * np.sin(th) * sy, prof[:, 1][:, None] * np.ones((1, seg))], -1)
    asm.tube(fr(rings), **kw)


def ring(asm, fr, sec, seg=32, a0=0.0, a1=2 * PI, mod=None, **kw):
    """A closed section (r, z) swept round the local z axis: a full ring (no caps) or a sector (capped)."""
    sec = np.asarray(sec, np.float64)
    full = abs((a1 - a0) - 2 * PI) < 1e-6
    th = np.linspace(a0, a1, seg + 1)
    r = sec[:, 0][None, :] * np.ones((seg + 1, 1))
    if mod is not None:
        r = r * mod(th[:, None], sec[:, 1][None, :])
    rings = np.stack([r * np.cos(th)[:, None], r * np.sin(th)[:, None], sec[:, 1][None, :] * np.ones((seg + 1, 1))], -1)
    asm.tube(fr(rings), caps=not full, **kw)


def box(asm, fr, x0, x1, y0, y1, z0, z1, **kw):
    d = (abs(x1 - x0), abs(y1 - y0), abs(z1 - z0))
    ax = int(np.argmax(d))
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], [(y0, z0), (y1, z0), (y1, z1), (y0, z1)], [(z0, x0), (z1, x0), (z1, x1), (z0, x1)]
    if ax == 2:
        rings = [[(a, b, g) for a, b in c[0]] for g in (z0, z1)]
    elif ax == 0:
        rings = [[(g, a, b) for a, b in c[1]] for g in (x0, x1)]
    else:
        rings = [[(b, g, a) for a, b in c[2]] for g in (y0, y1)]
    asm.tube(fr(np.array(rings, np.float64)), **kw)


def extrude(asm, fr, sec, stations, ax="z", **kw):
    """A section extruded along a local axis. sec: (n, 2) = (x, y) for ax z, (y, z) for ax x, (x, z) for ax y.
    stations: values along the axis, or (value, d1, d2, scale) offsets of the section at that station."""
    sec = np.asarray(sec, np.float64)
    rings = []
    for s in stations:
        s = (float(s),) if np.isscalar(s) else tuple(s)
        g, d1, d2 = (s + (0.0, 0.0))[:3]
        k = s[3] if len(s) > 3 else 1.0
        a, b = sec[:, 0] * k + d1, sec[:, 1] * k + d2
        gg = np.full(len(sec), g)
        rings.append(np.column_stack({"z": (a, b, gg), "x": (gg, a, b), "y": (a, gg, b)}[ax]))
    asm.tube(fr(np.array(rings)), **kw)


def sweep(asm, fr, path, sec, scale=None, ref=None, caps=True, closed=False, **kw):
    """A section (m, 2) carried along a path (n, 3). ref: a vector the section's first axis stays close to
    (otherwise rotation-minimising frames). scale: per-station factor, or (n, 2) factors."""
    P = np.asarray(path, np.float64)
    n = len(P)
    T = np.gradient(P, axis=0)
    if closed:
        T = (np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0))
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    N = np.zeros_like(P)
    if ref is not None:
        r = np.asarray(ref, np.float64)
        N = r[None, :] - T * (T @ r)[:, None]
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    else:
        a = np.cross(T[0], (0.0, 0.0, 1.0))
        if np.linalg.norm(a) < 1e-6:
            a = np.array([1.0, 0.0, 0.0])
        N[0] = a / np.linalg.norm(a)
        for i in range(1, n):
            v = N[i - 1] - T[i] * (N[i - 1] @ T[i])
            N[i] = v / max(np.linalg.norm(v), 1e-12)
    Bn = np.cross(T, N)
    sec = np.asarray(sec, np.float64)
    s = np.ones((n, 2)) if scale is None else np.asarray(scale, np.float64).reshape(n, -1) * np.ones((n, 2))
    rings = P[:, None, :] + sec[None, :, 0:1] * s[:, None, 0:1] * N[:, None, :] + sec[None, :, 1:2] * s[:, None, 1:2] * Bn[:, None, :]
    if closed:
        rings = np.concatenate([rings, rings[:1]])
        caps = False
    asm.tube(fr(rings), caps=caps, **kw)


def rod(asm, p0, p1, r, seg=8, r1=None, **kw):
    f, L = along(p0, p1)
    lathe(asm, f, [(r, 0.0), (r if r1 is None else r1, L)], seg=seg, **kw)


def blob(asm, fr, rx, ry, rz, seed=0, rough=0.0, seg=14, rings=9, flat=0.0, **kw):
    """A lumpy ellipsoid; flat cuts the underside (fraction of rz)."""
    ph = np.linspace(-PI / 2 + 0.06, PI / 2 - 0.06, rings)
    prof = np.column_stack([np.cos(ph), np.sin(ph)])
    if flat:
        prof[:, 1] = np.maximum(prof[:, 1], -1 + flat)

    th = np.arange(seg) * 2 * PI / seg
    r = prof[:, 0][:, None] * np.ones((1, seg))
    zz = prof[:, 1][:, None] * np.ones((1, seg))
    m = 1.0 + rough * 2 * (fbm(np.cos(th)[None, :] * 1.3 + seed + 0 * r, np.sin(th)[None, :] * 1.3 + zz * 2.1 + seed * 1.7, int(seed) % 997, 2) - 0.5) if rough else 1.0
    R = np.stack([r * np.cos(th) * rx * m, r * np.sin(th) * ry * m, (prof[:, 1][:, None] * np.ones((1, seg))) * rz * (m if rough else 1.0)], -1)
    asm.tube(fr(R), **kw)


def mitre_frame(asm, fr, w, h, prof, gap=0.0, **kw):
    """Four mitred lengths of a moulding round a w x h opening in the local x-z plane. prof: (d outward, y out) points."""
    prof = np.asarray(prof, np.float64)
    cs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    for k in range(4):
        rings = []
        for sx, sz in (cs[k], cs[(k + 1) % 4]):
            rings.append(np.column_stack([sx * (w / 2 + prof[:, 0]), prof[:, 1], sz * (h / 2 + prof[:, 0])]))
        R = np.array(rings)
        if gap:
            mid = R.mean(axis=(0, 1))
            R = mid + (R - mid) * (1 - gap)
        asm.tube(fr(R), **kw)


def panel(asm, fr, x0, x1, z0, z1, y0, raise_=0.008, margin=0.028, **kw):
    """A raised and fielded panel in the local x-z plane, face towards +y."""
    cx, cz, hw, hh = (x0 + x1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (z1 - z0) / 2
    rings = []
    for (a, b, y) in ((hw, hh, y0 - 0.006), (hw, hh, y0), (hw - margin, hh - margin, y0 + raise_), (hw - margin - 0.004, hh - margin - 0.004, y0 + raise_ + 0.0015)):
        rings.append([(cx - a, y, cz - b), (cx + a, y, cz - b), (cx + a, y, cz + b), (cx - a, y, cz + b)])
    asm.tube(fr(np.array(rings, np.float64)), **kw)


# ------------------------------------------------------------------------------------------------ materials
class NT:
    def __init__(self, nt):
        self.nt, self.N, self.L = nt, nt.nodes.new, nt.links.new

    def _in(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.L(v, sock)
        elif isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == "RGBA":
            sock.default_value = (*v, 1.0)
        else:
            sock.default_value = v

    def math(self, op, a, b=None, clamp=False):
        n = self.N("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        self._in(n.inputs[0], a)
        if b is not None:
            self._in(n.inputs[1], b)
        return n.outputs[0]

    def mul(self, a, b):
        return self.math("MULTIPLY", a, b)

    def add(self, a, b, clamp=False):
        return self.math("ADD", a, b, clamp)

    def sub(self, a, b, clamp=False):
        return self.math("SUBTRACT", a, b, clamp)

    def mx(self, a, b):
        return self.math("MAXIMUM", a, b)

    def mix(self, fac, a, b, blend="MIX"):
        n = self.N("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", blend
        n.clamp_factor = True
        ins = {i.identifier: i for i in n.inputs}
        self._in(ins["Factor_Float"], fac)
        self._in(ins["A_Color"], a)
        self._in(ins["B_Color"], b)
        return next(o for o in n.outputs if o.identifier == "Result_Color")

    def noise(self, vec, scale, detail=4.0, rough=0.55, dist=0.0):
        n = self.N("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = scale, detail
        n.inputs["Roughness"].default_value, n.inputs["Distortion"].default_value = rough, dist
        self.L(vec, n.inputs["Vector"])
        return n.outputs[0]

    def ramp(self, fac, stops):
        r = self.N("ShaderNodeValToRGB")
        el = r.color_ramp.elements
        el[0].position, el[0].color = stops[0][0], (*stops[0][1], 1)
        el[1].position, el[1].color = stops[-1][0], (*stops[-1][1], 1)
        for pos, c in stops[1:-1]:
            e = el.new(pos)
            e.color = (*c, 1)
        self.L(fac, r.inputs[0])
        return r.outputs[0]

    def mapping(self, vec, scale, rot_=(0, 0, 0), loc=(0, 0, 0)):
        n = self.N("ShaderNodeMapping")
        n.inputs["Scale"].default_value, n.inputs["Rotation"].default_value, n.inputs["Location"].default_value = scale, rot_, loc
        self.L(vec, n.inputs["Vector"])
        return n.outputs[0]

    def step(self, x, e0, e1, lo=0.0, hi=1.0):
        n = self.N("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        self._in(n.inputs[0], x)
        for i, v in zip((1, 2, 3, 4), (e0, e1, lo, hi)):
            n.inputs[i].default_value = v
        return n.outputs[0]

    def attr(self, name, colour=False):
        n = self.N("ShaderNodeAttribute")
        n.attribute_name = name
        return n.outputs["Color"] if colour else n.outputs["Fac"]

    def bump(self, height, strength, dist):
        b = self.N("ShaderNodeBump")
        b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = strength, dist
        self.L(height, b.inputs["Height"])
        return b.outputs["Normal"]

    def rings(self, vec, scale, r0, w):
        """Pot rings: circles of radius r0 / scale round random points."""
        v = self.N("ShaderNodeTexVoronoi")
        v.feature, v.voronoi_dimensions = "F1", "2D"
        v.inputs["Scale"].default_value = scale
        self.L(vec, v.inputs["Vector"])
        d = self.math("ABSOLUTE", self.sub(v.outputs["Distance"], r0))
        return self.step(d, 0.0, w, 1.0, 0.0)


def _new(name):
    m = bpy.data.materials.get(MP + name) or bpy.data.materials.new(MP + name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    q = NT(nt)
    out = q.N("ShaderNodeOutputMaterial")
    bsdf = q.N("ShaderNodeBsdfPrincipled")
    q.L(bsdf.outputs[0], out.inputs["Surface"])
    tc = q.N("ShaderNodeTexCoord")
    geo = q.N("ShaderNodeNewGeometry")
    return m, q, bsdf, tc, geo, out


def _up(q, geo, e0=0.6, e1=0.95):
    s = q.N("ShaderNodeSeparateXYZ")
    q.L(geo.outputs["Normal"], s.inputs[0])
    return q.step(s.outputs[2], e0, e1)


def m_wood(name, dark, mid, bare, rough0=0.36, rings=False, grime_k=1.0):
    """Varnished wood. p2wear: 0 = old varnish, about 0.4 = hand-polished and greasy, 1 = worn to the bare wood."""
    m, q, bsdf, tc, geo, _ = _new(name)
    sep = q.N("ShaderNodeSeparateXYZ")
    q.L(tc.outputs["UV"], sep.inputs[0])
    tone, wear = q.attr("p2tone"), q.attr("p2wear")
    comb = q.N("ShaderNodeCombineXYZ")
    q.L(sep.outputs[0], comb.inputs[0])
    q.L(sep.outputs[1], comb.inputs[1])
    q.L(q.mul(tone, 37.0), comb.inputs[2])
    g = comb.outputs[0]
    grain = q.noise(q.mapping(g, (1.6, 70.0, 1.0)), 1.0, 5.0, 0.62, 0.7)
    band = q.noise(q.mapping(g, (0.6, 8.0, 1.0)), 1.0, 3.0, 0.5, 1.6)
    fibre = q.noise(q.mapping(g, (9.0, 520.0, 1.0)), 1.0, 2.0, 0.5)
    fig = q.add(q.mul(grain, 0.62), q.mul(band, 0.38))
    half = tuple((a + b) / 2 for a, b in zip(dark, mid))
    col = q.ramp(fig, [(0.34, dark), (0.52, half), (0.7, mid)])
    col = q.mix(1.0, col, q.ramp(tone, [(0.0, (0.55, 0.52, 0.5)), (1.0, (1.35, 1.25, 1.12))]), "MULTIPLY")
    grime = q.noise(tc.outputs["Object"], 1.3, 5.0, 0.62, 0.5)
    col = q.mix(grime_k, col, q.ramp(grime, [(0.3, (0.42, 0.4, 0.38)), (0.7, (1.12, 1.1, 1.08))]), "MULTIPLY")
    pore = q.step(q.noise(q.mapping(g, (26.0, 800.0, 1.0)), 1.0, 1.0, 0.5), 0.6, 0.68)
    col = q.mix(q.mul(pore, 0.5), col, (0.004, 0.003, 0.002))
    pt = geo.outputs["Pointiness"]
    edge = q.step(pt, 0.57, 0.7)
    cav = q.step(pt, 0.40, 0.49, 1.0, 0.0)
    wn = q.noise(tc.outputs["Object"], 11.0, 4.0, 0.62)
    wn2 = q.noise(tc.outputs["Object"], 55.0, 2.0, 0.5)
    w = q.mul(wear, q.add(0.35, q.add(q.mul(wn, 1.0), q.mul(wn2, 0.4))))
    rub = q.math("MINIMUM", q.mx(q.mul(edge, 0.34), w), 1.0)
    polish = q.step(rub, 0.16, 0.46)
    baref = q.step(rub, 0.55, 0.88)
    col = q.mix(q.mul(polish, 0.45), col, tuple(1.5 * c for c in mid))
    barec = q.mix(q.mul(fibre, 0.6), tuple(0.72 * c for c in bare), bare)
    col = q.mix(q.mul(baref, 0.9), col, barec)
    if rings:
        up = _up(q, geo)
        rg = q.mul(q.rings(tc.outputs["Object"], 6.3, 0.27, 0.035), up)
        rg2 = q.mul(q.rings(q.mapping(tc.outputs["Object"], (1, 1, 1), (0, 0, 0.7), (3.1, 1.7, 0)), 8.1, 0.3, 0.03), up)
        gate = q.step(q.noise(tc.outputs["Object"], 2.1, 2.0, 0.5), 0.35, 0.6)
        rg = q.mul(q.mx(rg, rg2), gate)
        col = q.mix(q.mul(rg, 0.3), col, tuple(1.9 * c for c in mid))
    col = q.mix(q.mul(cav, 0.55 * grime_k), col, (0.012, 0.009, 0.007))
    rough = q.add(rough0, q.mul(fibre, 0.2))
    rough = q.sub(rough, q.mul(polish, 0.16))
    rough = q.add(rough, q.mul(baref, 0.3))
    rough = q.add(rough, q.mul(cav, 0.3), clamp=True)
    q.L(col, bsdf.inputs["Base Color"])
    q.L(rough, bsdf.inputs["Roughness"])
    height = q.add(q.mul(fibre, 0.25), q.mul(grain, 0.5))
    height = q.sub(height, q.mul(pore, 0.7))
    height = q.sub(height, q.mul(baref, 0.4))
    q.L(q.bump(height, 0.5, 0.002), bsdf.inputs["Normal"])
    return m


def m_iron(name):
    """Painted cast iron: p2tone < 0.5 black, > 0.5 Brunswick green; chips to primer and rust, rust at the floor."""
    m, q, bsdf, tc, geo, _ = _new(name)
    tone, wear = q.attr("p2tone"), q.attr("p2wear")
    ob = tc.outputs["Object"]
    paint = q.mix(q.step(tone, 0.45, 0.55), (0.012, 0.012, 0.013), (0.011, 0.04, 0.022))
    paint = q.mix(1.0, paint, q.ramp(q.noise(ob, 3.0, 4.0, 0.6), [(0.3, (0.6, 0.6, 0.6)), (0.7, (1.3, 1.3, 1.3))]), "MULTIPLY")
    chipn = q.noise(ob, 19.0, 6.0, 0.68)
    pt = geo.outputs["Pointiness"]
    edge = q.step(pt, 0.52, 0.6)
    pos = q.N("ShaderNodeSeparateXYZ")
    q.L(geo.outputs["Position"], pos.inputs[0])
    low = q.step(pos.outputs[2], 0.005, 0.07, 1.0, 0.0)
    bias = q.add(q.add(q.mul(edge, 0.16), q.mul(wear, 0.16)), q.mul(low, 0.14))
    cn = q.add(chipn, bias)
    chip = q.step(cn, 0.60, 0.63)
    rust = q.step(cn, 0.68, 0.74)
    col = q.mix(chip, paint, (0.1, 0.03, 0.018))
    rc = q.ramp(q.noise(ob, 60.0, 3.0, 0.6), [(0.3, (0.035, 0.016, 0.008)), (0.7, (0.16, 0.06, 0.02))])
    col = q.mix(rust, col, rc)
    dust = q.mul(_up(q, geo), q.step(q.noise(ob, 5.0, 3.0, 0.6), 0.3, 0.7))
    col = q.mix(q.mul(dust, 0.4), col, (0.09, 0.075, 0.06))
    rough = q.add(0.34, q.add(q.mul(chip, 0.25), q.add(q.mul(rust, 0.25), q.mul(dust, 0.3))), clamp=True)
    q.L(col, bsdf.inputs["Base Color"])
    q.L(rough, bsdf.inputs["Roughness"])
    h = q.add(q.mul(q.noise(ob, 140.0, 3.0, 0.6), 0.5), q.sub(q.mul(rust, 0.8), q.mul(chip, 1.0)))
    q.L(q.bump(h, 0.5, 0.0012), bsdf.inputs["Normal"])
    return m


def m_marble(name):
    m, q, bsdf, tc, geo, _ = _new(name)
    ob = tc.outputs["Object"]
    tone = q.attr("p2tone")
    sh = q.N("ShaderNodeCombineXYZ")
    q.L(q.mul(tone, 13.0), sh.inputs[0])
    q.L(q.mul(tone, 7.0), sh.inputs[1])
    v = q.N("ShaderNodeVectorMath")
    v.operation = "ADD"
    q.L(ob, v.inputs[0])
    q.L(sh.outputs[0], v.inputs[1])
    p = v.outputs[0]
    n1 = q.noise(p, 2.6, 6.0, 0.6, 1.1)
    vein = q.step(q.math("ABSOLUTE", q.sub(n1, 0.5)), 0.0, 0.035, 1.0, 0.0)
    n2 = q.noise(p, 7.0, 5.0, 0.65, 1.2)
    vein2 = q.mul(q.step(q.math("ABSOLUTE", q.sub(n2, 0.5)), 0.0, 0.02, 1.0, 0.0), 0.5)
    cloud = q.noise(p, 1.6, 4.0, 0.6)
    col = q.ramp(cloud, [(0.25, (0.3, 0.29, 0.27)), (0.75, (0.55, 0.53, 0.48))])
    col = q.mix(q.mul(q.mx(vein, vein2), 0.45), col, (0.17, 0.17, 0.18))
    up = _up(q, geo)
    stain = q.step(q.noise(p, 4.5, 4.0, 0.7, 0.6), 0.5, 0.68)
    col = q.mix(q.mul(q.mul(stain, up), 0.35), col, (0.2, 0.13, 0.06))
    rg = q.mx(q.rings(p, 5.6, 0.25, 0.03), q.rings(q.mapping(p, (1, 1, 1), (0, 0, 1.1), (2.3, 5.1, 0)), 7.4, 0.3, 0.035))
    rg = q.mul(q.mul(rg, up), q.step(q.noise(p, 3.0, 2.0, 0.5), 0.5, 0.68))
    col = q.mix(q.mul(rg, 0.4), col, (0.14, 0.09, 0.045))
    pt = geo.outputs["Pointiness"]
    cav = q.step(pt, 0.42, 0.49, 1.0, 0.0)
    edge = q.step(pt, 0.53, 0.6)
    col = q.mix(q.mul(cav, 0.6), col, (0.03, 0.025, 0.02))
    col = q.mix(q.mul(edge, 0.35), col, (0.25, 0.22, 0.18))
    smear = q.noise(p, 9.0, 3.0, 0.6, 1.0)
    rough = q.add(0.16, q.add(q.mul(smear, 0.3), q.mul(rg, 0.2)))
    q.L(col, bsdf.inputs["Base Color"])
    q.L(rough, bsdf.inputs["Roughness"])
    h = q.sub(q.mul(q.noise(p, 90.0, 2.0, 0.5), 0.3), q.mul(q.mx(vein, vein2), 0.6))
    q.L(q.bump(h, 0.25, 0.0008), bsdf.inputs["Normal"])
    return m


def m_metal(name, bright, tarn, spot, r_bright=0.2, r_tarn=0.55, tarn_k=1.0):
    """Brass or pewter. p2wear = how far it is rubbed bright."""
    m, q, bsdf, tc, geo, _ = _new(name)
    ob = tc.outputs["Object"]
    wear = q.attr("p2wear")
    pt = geo.outputs["Pointiness"]
    edge = q.step(pt, 0.52, 0.6)
    cav = q.step(pt, 0.4, 0.49, 1.0, 0.0)
    n = q.noise(ob, 13.0, 5.0, 0.65)
    t = q.add(q.add(0.25 * tarn_k, q.mul(n, 0.9 * tarn_k)), q.mul(cav, 0.5))
    t = q.sub(t, q.add(q.mul(wear, 1.1), q.mul(edge, 0.35)))
    t = q.step(t, 0.25, 0.75)
    col = q.mix(t, bright, tarn)
    sp = q.step(q.noise(ob, 70.0, 3.0, 0.6), 0.62, 0.72)
    col = q.mix(q.mul(q.mul(sp, t), 0.8), col, spot)
    scr = q.noise(q.mapping(ob, (300.0, 300.0, 12.0)), 1.0, 2.0, 0.5)
    rough = q.add(q.add(r_bright, q.mul(t, r_tarn - r_bright)), q.mul(scr, 0.12))
    q.L(col, bsdf.inputs["Base Color"])
    q.L(rough, bsdf.inputs["Roughness"])
    bsdf.inputs["Metallic"].default_value = 1.0
    q.L(q.sub(1.0, q.mul(q.mul(sp, t), 0.7)), bsdf.inputs["Metallic"])
    q.L(q.bump(q.add(q.mul(scr, 0.3), q.mul(n, 0.4)), 0.2, 0.0006), bsdf.inputs["Normal"])
    return m


def m_glass(name, tint, rough=0.03, dirt=0.25):
    m, q, bsdf, tc, geo, _ = _new(name)
    ob = tc.outputs["Object"]
    bsdf.inputs["Base Color"].default_value = (*tint, 1.0)
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    bsdf.inputs["IOR"].default_value = 1.5
    sm_ = q.step(q.noise(ob, 30.0, 4.0, 0.65, 0.6), 0.4, 0.75)
    q.L(q.add(rough, q.mul(sm_, dirt)), bsdf.inputs["Roughness"])
    return m


def m_pane(name):
    """Picture glass: lets the light through to the print, reflects at a glancing angle, fly spots and grime."""
    m, q, bsdf, tc, geo, out = _new(name)
    ob = tc.outputs["Object"]
    tr = q.N("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (0.93, 0.95, 0.93, 1.0)
    gl = q.N("ShaderNodeBsdfGlossy")
    gl.inputs["Roughness"].default_value = 0.04
    fr = q.N("ShaderNodeFresnel")
    fr.inputs["IOR"].default_value = 1.5
    haze = q.step(q.noise(ob, 4.0, 4.0, 0.6), 0.3, 0.8)
    mx1 = q.N("ShaderNodeMixShader")
    q.L(q.add(q.mul(fr.outputs[0], 1.6), q.mul(haze, 0.05), clamp=True), mx1.inputs[0])
    q.L(tr.outputs[0], mx1.inputs[1])
    q.L(gl.outputs[0], mx1.inputs[2])
    df = q.N("ShaderNodeBsdfDiffuse")
    df.inputs["Color"].default_value = (0.02, 0.015, 0.01, 1.0)
    speck = q.step(q.noise(ob, 260.0, 2.0, 0.5), 0.76, 0.79)
    grime = q.mul(q.step(q.noise(ob, 9.0, 5.0, 0.7), 0.45, 0.9), 0.35)
    mx2 = q.N("ShaderNodeMixShader")
    q.L(q.mx(speck, grime), mx2.inputs[0])
    q.L(mx1.outputs[0], mx2.inputs[1])
    q.L(df.outputs[0], mx2.inputs[2])
    q.L(mx2.outputs[0], out.inputs["Surface"])
    return m


def m_liquid(name, colour, trans=0.85, rough=0.03):
    m, q, bsdf, tc, geo, _ = _new(name)
    bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
    bsdf.inputs["Transmission Weight"].default_value = trans
    bsdf.inputs["IOR"].default_value = 1.34
    bsdf.inputs["Roughness"].default_value = rough
    return m


def m_wet(name, tint=(0.03, 0.018, 0.008)):
    """A film of spilt beer or water: darkens what is under it and shines."""
    m, q, bsdf, tc, geo, out = _new(name)
    bsdf.inputs["Base Color"].default_value = (*tint, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.05
    bsdf.inputs["Alpha"].default_value = 0.4
    return m


def m_gen(name, bump=0.25):
    """Small things: colour from p2col, roughness from p2tone, metallic from p2wear."""
    m, q, bsdf, tc, geo, _ = _new(name)
    ob = tc.outputs["Object"]
    col = q.attr("p2col", True)
    n = q.noise(ob, 120.0, 3.0, 0.6)
    n2 = q.noise(ob, 17.0, 4.0, 0.6)
    col = q.mix(1.0, col, q.ramp(q.add(q.mul(n, 0.4), q.mul(n2, 0.6)), [(0.3, (0.72, 0.7, 0.68)), (0.7, (1.12, 1.1, 1.08))]), "MULTIPLY")
    cav = q.step(geo.outputs["Pointiness"], 0.4, 0.49, 1.0, 0.0)
    col = q.mix(q.mul(cav, 0.4), col, (0.02, 0.016, 0.012))
    q.L(col, bsdf.inputs["Base Color"])
    q.L(q.add(q.attr("p2tone"), q.mul(n2, 0.1), clamp=True), bsdf.inputs["Roughness"])
    q.L(q.attr("p2wear"), bsdf.inputs["Metallic"])
    q.L(q.bump(n, bump, 0.0004), bsdf.inputs["Normal"])
    return m


def m_cloth(name, colour=None, wet=0.0, weave=1400.0, sheen=0.12, rough=0.9, wet_top=None, twill=False):
    """Woven cloth. colour None: from p2col. wet: darkened, shinier patches; wet_top: world height above which it is wettest.
    twill: a heavy diagonal-ribbed wool (weave is then about 200: ribs 2 to 3 mm apart, where 1100 would be a sub-pixel grey), with a nap."""
    m, q, bsdf, tc, geo, _ = _new(name)
    ob = tc.outputs["Object"]
    col = q.attr("p2col", True) if colour is None else q.mix(0.0, colour, colour)
    wa = q.N("ShaderNodeTexWave")
    wa.inputs["Scale"].default_value = weave
    wa.inputs["Distortion"].default_value = 1.5
    if twill:
        wa.bands_direction = "DIAGONAL"
        wa.inputs["Distortion"].default_value = 3.0
        wa.inputs["Detail"].default_value = 2.0
    q.L(ob, wa.inputs["Vector"])
    wb = q.N("ShaderNodeTexWave")
    wb.bands_direction = "Z"
    wb.inputs["Scale"].default_value = weave * 0.9
    wb.inputs["Distortion"].default_value = 1.5
    q.L(ob, wb.inputs["Vector"])
    wv = q.add(q.mul(wa.outputs["Fac"], 0.5), q.mul(wb.outputs["Fac"], 0.5))
    fuzz = q.noise(ob, 500.0 if not twill else 900.0, 3.0, 0.6)
    col = q.mix(1.0, col, q.ramp(q.add(q.mul(wv, 0.5), q.mul(fuzz, 0.5)), [(0.2, (0.7, 0.7, 0.7)), (0.8, (1.2, 1.2, 1.2))] if not twill
                                 else [(0.15, (0.55, 0.55, 0.55)), (0.85, (1.4, 1.4, 1.4))]), "MULTIPLY")
    patch = q.noise(ob, 3.2, 4.0, 0.6)
    col = q.mix(1.0, col, q.ramp(patch, [(0.3, (0.75, 0.74, 0.72)), (0.7, (1.1, 1.08, 1.05))]), "MULTIPLY")
    r = rough
    if wet:
        w = q.step(q.noise(ob, 6.0, 5.0, 0.7), 0.3, 0.7)
        if wet_top is not None:
            pos = q.N("ShaderNodeSeparateXYZ")
            q.L(geo.outputs["Position"], pos.inputs[0])
            hi = q.step(pos.outputs[2], wet_top - 0.35, wet_top)
            lo = q.step(pos.outputs[2], wet_top - 0.95, wet_top - 1.15)
            w = q.math("MINIMUM", q.add(q.mul(w, 0.6), q.add(hi, q.mul(lo, 0.7))), 1.0)
        w = q.mul(w, wet)
        col = q.mix(w, col, q.mix(0.45, col, (0.0, 0.0, 0.0)))
        r = q.sub(rough, q.mul(w, 0.28))
        bsdf.inputs["Coat Weight"].default_value = 0.0
        q.L(q.mul(w, 0.1), bsdf.inputs["Coat Weight"])
        bsdf.inputs["Coat Roughness"].default_value = 0.25
    cav = q.step(geo.outputs["Pointiness"], 0.4, 0.49, 1.0, 0.0)
    col = q.mix(q.mul(cav, 0.35), col, (0.01, 0.008, 0.006))
    q.L(col, bsdf.inputs["Base Color"])
    if isinstance(r, float):
        bsdf.inputs["Roughness"].default_value = r
    else:
        q.L(r, bsdf.inputs["Roughness"])
    bsdf.inputs["Sheen Weight"].default_value = sheen if not twill else 0.45
    bsdf.inputs["Sheen Roughness"].default_value = 0.5
    q.L(col, bsdf.inputs["Sheen Tint"])
    if twill:
        q.L(q.bump(q.add(q.mul(wv, 0.7), q.mul(fuzz, 0.3)), 1.0, 0.0012), bsdf.inputs["Normal"])
    else:
        q.L(q.bump(q.add(q.mul(wv, 0.6), q.mul(fuzz, 0.4)), 0.6, 0.0006), bsdf.inputs["Normal"])
    return m


def m_img(name, rel, tint=(0.82, 0.74, 0.58), rough=0.62, paper=(0.6, 0.53, 0.4), stain=0.5):
    """A printed sheet: the image on UV over paper colour, yellowed and stained."""
    m, q, bsdf, tc, geo, _ = _new(name)
    img = q.N("ShaderNodeTexImage")
    img.image = bpy.data.images.load(str(ART / rel), check_existing=True)
    img.extension = "EXTEND"
    q.L(tc.outputs["UV"], img.inputs["Vector"])
    col = q.mix(img.outputs["Alpha"], paper, img.outputs["Color"])
    col = q.mix(1.0, col, tint, "MULTIPLY")
    ob = tc.outputs["Object"]
    st = q.step(q.noise(ob, 5.0, 5.0, 0.7, 0.8), 0.45, 0.8)
    col = q.mix(q.mul(st, stain), col, q.mix(0.55, col, (0.16, 0.1, 0.04)))
    fox = q.step(q.noise(ob, 150.0, 2.0, 0.5), 0.7, 0.76)
    col = q.mix(q.mul(fox, 0.35 * stain), col, (0.2, 0.12, 0.05))
    q.L(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    q.L(q.bump(q.noise(ob, 400.0, 2.0, 0.5), 0.15, 0.0003), bsdf.inputs["Normal"])
    return m


def m_sawdust(name, wet_pts, instanced):
    """Sawdust: pale and dry, dark and wet near the door and the spittoons (wet_pts: (x, y, radius))."""
    m, q, bsdf, tc, geo, _ = _new(name)
    pos = geo.outputs["Position"]
    s = q.N("ShaderNodeSeparateXYZ")
    q.L(pos, s.inputs[0])
    flat = q.N("ShaderNodeCombineXYZ")
    q.L(s.outputs[0], flat.inputs[0])
    q.L(s.outputs[1], flat.inputs[1])
    wet = None
    for (x, y, r) in wet_pts:
        d = q.N("ShaderNodeVectorMath")
        d.operation = "DISTANCE"
        q.L(flat.outputs[0], d.inputs[0])
        d.inputs[1].default_value = (x, y, 0.0)
        w = q.step(d.outputs["Value"], r * 0.35, r, 1.0, 0.0)
        wet = w if wet is None else q.mx(wet, w)
    wn = q.noise(pos, 2.3, 4.0, 0.65)
    wet = q.mul(wet, q.step(wn, 0.2, 0.6, 0.45, 1.0))
    tread = q.step(q.noise(pos, 1.1, 4.0, 0.6), 0.35, 0.75)
    var = q.noise(pos, 260.0 if not instanced else 40.0, 2.0, 0.5)
    if instanced:
        oi = q.N("ShaderNodeObjectInfo")
        var = q.add(q.mul(var, 0.4), q.mul(oi.outputs["Random"], 0.6))
    col = q.ramp(var, [(0.15, (0.15, 0.095, 0.045)), (0.5, (0.27, 0.18, 0.09)), (0.9, (0.4, 0.29, 0.155))])
    col = q.mix(q.mul(tread, 0.45), col, q.mix(0.5, col, (0.05, 0.035, 0.02)))
    col = q.mix(q.mul(wet, 0.8), col, q.mix(0.72, col, (0.012, 0.008, 0.005)))
    q.L(col, bsdf.inputs["Base Color"])
    q.L(q.sub(0.92, q.mul(wet, 0.45)), bsdf.inputs["Roughness"])
    if not instanced:
        h = q.add(q.noise(pos, 900.0, 2.0, 0.6), q.mul(q.noise(pos, 170.0, 3.0, 0.6), 1.5))
        q.L(q.bump(h, 0.9, 0.0025), bsdf.inputs["Normal"])
    return m


IMAGES = {
    "img_racehorse": "victorian/print_racehorse.png", "img_fighter": "victorian/print_prize_fighter.png",
    "img_ship": "victorian/print_sailing_ship.png", "img_bridge": "victorian/print_bridge_river.png",
    "img_ballad": "victorian/print_ballad_sheet.png", "img_dial": "victorian/clock_face_blank.png",
    "img_playbill": "print/bill_01_playbill_royal_albion.png", "img_murder": "print/police_02_murder_100_reward.png",
    "img_caution": "print/police_05_caution_to_women.png", "img_vigilance": "print/police_07_vigilance_committee_reward.png",
    "img_boxing": "print/bill_03_boxing_blue_anchor.png", "img_stout": "print/wall_ad_03_trumper_haslett_imperial_stout.png",
    "img_news1": "print/newspaper_01_east_london_sentinel.png", "img_news2": "print/newspaper_02_aldgate_mercury.png",
    "img_balsam": "print/bill_04_lung_balsam.png",
}


def materials(spec):
    M = {}
    M["wood"] = m_wood("wood", (0.012, 0.006, 0.003), (0.05, 0.022, 0.009), (0.2, 0.125, 0.065))
    M["woodtop"] = m_wood("wood_top", (0.014, 0.007, 0.0035), (0.055, 0.024, 0.01), (0.2, 0.125, 0.065), rings=True)
    M["deal"] = m_wood("deal", (0.05, 0.032, 0.017), (0.13, 0.085, 0.043), (0.27, 0.2, 0.115), rough0=0.6, rings=True, grime_k=1.0)
    M["piano"] = m_wood("piano", (0.006, 0.003, 0.002), (0.03, 0.01, 0.005), (0.26, 0.16, 0.08), rough0=0.2, rings=True)
    M["iron"] = m_iron("cast_iron")
    M["marble"] = m_marble("marble")
    M["brass"] = m_metal("brass", (0.7, 0.48, 0.17), (0.085, 0.05, 0.02), (0.04, 0.1, 0.06), tarn_k=1.5)
    M["pewter"] = m_metal("pewter", (0.36, 0.36, 0.35), (0.065, 0.065, 0.062), (0.02, 0.02, 0.02), r_bright=0.32, r_tarn=0.55, tarn_k=1.25)
    M["glass"] = m_glass("glass", (0.9, 0.95, 0.9))
    M["bottle"] = m_glass("bottle_glass", (0.03, 0.12, 0.03), rough=0.06, dirt=0.35)
    M["pane"] = m_pane("pane")
    M["beer"] = m_liquid("beer", (0.3, 0.1, 0.012), 0.8)
    M["water"] = m_wet("wet")
    M["gen"] = m_gen("small")
    M["cloth"] = m_cloth("cloth")
    coats = [((0.04, 0.037, 0.035), 0.8), ((0.115, 0.078, 0.047), 0.5), ((0.034, 0.048, 0.082), 0.55), ((0.08, 0.02, 0.017), 0.45)]
    for i, (c, w) in enumerate(coats):
        M[f"coat{i}"] = m_cloth(f"coat_{i}", c, wet=w, weave=190.0 + 30 * i, wet_top=1.75, twill=True)
    for k, rel in IMAGES.items():
        tint = (0.86, 0.8, 0.66) if k in ("img_dial",) else (0.8, 0.7, 0.52) if k.startswith(("img_news", "img_ballad")) else (0.82, 0.74, 0.58)
        M[k] = m_img(k[4:], rel, tint=tint, stain=0.25 if k in ("img_racehorse", "img_fighter", "img_ship", "img_bridge", "img_dial") else 0.6)
    S = spec
    wet = [(S.DOOR[0] + 0.6, S.Y0 + 0.5, 2.3)] + [(x, y, 0.55) for x, y in S.SPITTOONS] + [(S.BX - 0.2, -1.0, 0.7), (S.COAT_STAND[0], S.COAT_STAND[1], 0.6)]
    M["sawdust"] = m_sawdust("sawdust", wet, False)
    M["sawdust_i"] = m_sawdust("sawdust_flakes", wet, True)
    return M


# ------------------------------------------------------------------------------------------------ tables
TOP_PROF = [(0.0005, 0.715), (0.352, 0.715), (0.364, 0.7165), (0.372, 0.7215), (0.375, 0.7275), (0.3735, 0.7335), (0.3685, 0.7385),
            (0.36, 0.74), (0.0005, 0.74)]


def _seam(asm, fr, prof, th, **kw):
    """A casting seam: a thin raised strip up a lathed profile at angle th."""
    c, s = math.cos(th), math.sin(th)
    path = np.array([((r + 0.0002) * c, (r + 0.0002) * s, z) for r, z in prof])
    sweep(asm, fr, path, np.array([(-0.0009, -0.0008), (0.0009, -0.0008), (0.0005, 0.0009), (-0.0005, 0.0009)]), ref=(-s, c, 0.0), **kw)


def table(P, F, k, r, pattern, top, paint):
    """A round pub table on a cast-iron pedestal; F is on the floor under its centre. Returns the frame of the top surface."""
    iron = P["iron"]
    kw = dict(tone=paint + r.uniform(-0.04, 0.04))
    a0 = r.uniform(0, 2 * PI)
    if pattern == 0:                                             # baluster column, three scrolled legs on paws
        prof = turning([(0.15, 0.05), (0.18, 0.056), (0.215, 0.036), (0.27, 0.027), (0.37, 0.035), (0.46, 0.042), (0.53, 0.03), (0.61, 0.022),
                        (0.665, 0.027), (0.703, 0.046)], beads=[(0.228, 0.006, 0.007), (0.565, 0.005, 0.006), (0.645, 0.004, 0.005)], n=44)
        lathe(iron, F, prof, seg=40, **kw)
        for th in (a0, a0 + PI):
            _seam(iron, F, prof, th, **kw)
        lathe(iron, F, [(0.012, 0.062), (0.03, 0.07), (0.05, 0.088), (0.063, 0.1), (0.066, 0.118), (0.06, 0.138), (0.052, 0.152)], seg=32, **kw)
        lathe(iron, F, [(0.002, 0.03), (0.012, 0.036), (0.016, 0.05), (0.01, 0.062), (0.014, 0.07)], seg=14, **kw)      # pendant
        for i in range(3):
            ph = a0 + 0.5 + i * 2 * PI / 3 + r.uniform(-0.02, 0.02)
            c, s = math.cos(ph), math.sin(ph)
            rz = crv([(0.05, 0.122), (0.1, 0.168), (0.168, 0.166), (0.232, 0.102), (0.272, 0.042), (0.298, 0.02)], 24)
            path = np.column_stack([rz[:, 0] * c, rz[:, 0] * s, rz[:, 1]])
            sc = np.linspace(1.0, 0.66, len(path))
            sweep(iron, F, path, rrect(0.013, 0.022, 0.006), scale=sc, ref=(-s, c, 0.0), **kw)
            t = np.linspace(0.3, 3.1 * PI, 26)
            rr = np.linspace(0.021, 0.0045, 26)
            sp = np.column_stack([(0.116 + rr * np.cos(t)) * c, (0.116 + rr * np.cos(t)) * s, 0.197 + rr * np.sin(t)])
            sweep(iron, F, sp, circ(0.0062, 8), scale=np.linspace(1.0, 0.6, 26), ref=(-s, c, 0.0), **kw)
            Fp = F.sub(o=(0.305 * c, 0.305 * s, 0.0075), yaw=ph)
            blob(iron, Fp, 0.036, 0.028, 0.0165, seed=k * 7 + i, rough=0.05, flat=0.3, **kw)
            for j in (-1, 0, 1):
                blob(iron, Fp.sub(o=(0.027 - abs(j) * 0.005, j * 0.0165, -0.002)), 0.013, 0.0085, 0.0105, flat=0.25, seg=10, rings=7, **kw)
        lathe(iron, F, [(0.03, 0.688), (0.06, 0.693), (0.068, 0.703), (0.068, 0.715)], seg=28, **kw)
        for i in range(3):
            Fa = F.sub(yaw=a0 + 0.5 + PI / 3 + i * 2 * PI / 3)
            box(iron, Fa, 0.03, 0.315, -0.016, 0.016, 0.7045, 0.715, **kw)
            lathe(iron, Fa.sub(o=(0.285, 0, 0.697)), [(0.0085, 0.0), (0.0085, 0.0075)], seg=6, rot_=r.uniform(0, 1), **kw)
    else:                                                        # fluted column, flat legs on ball feet, ring spider
        prof = turning([(0.1, 0.046), (0.135, 0.04), (0.2, 0.03), (0.4, 0.027), (0.6, 0.024), (0.655, 0.033), (0.703, 0.05)],
                       beads=[(0.205, 0.007, 0.009), (0.615, 0.006, 0.008), (0.16, 0.004, 0.004)], n=44)

        def flute(th, z):
            return 1 - 0.07 * (0.5 + 0.5 * np.cos(12 * th)) * sm(z, 0.225, 0.26) * sm(-z, -0.595, -0.56)
        lathe(iron, F, prof, seg=72, mod=flute, **kw)
        lathe(iron, F, [(0.01, 0.05), (0.036, 0.06), (0.058, 0.082), (0.06, 0.1), (0.05, 0.112)], seg=30, **kw)
        for i in range(3):
            ph = a0 + i * 2 * PI / 3 + r.uniform(-0.02, 0.02)
            c, s = math.cos(ph), math.sin(ph)
            rz = crv([(0.04, 0.094), (0.115, 0.108), (0.195, 0.076), (0.262, 0.04), (0.3, 0.024)], 20)
            path = np.column_stack([rz[:, 0] * c, rz[:, 0] * s, rz[:, 1]])
            sweep(iron, F, path, rrect(0.0235, 0.011, 0.005), scale=np.linspace(1.0, 0.62, len(path)), ref=(-s, c, 0.0), **kw)
            sweep(iron, F, path + (0, 0, 0.0105), rrect(0.006, 0.004, 0.002), scale=np.linspace(1.0, 0.6, len(path)), ref=(-s, c, 0.0), **kw)   # a raised rib
            blob(iron, F.sub(o=(0.306 * c, 0.306 * s, 0.0165)), 0.0215, 0.0215, 0.0205, seg=16, rings=10, **kw)
        ring(iron, F, np.array([(0.205, 0.706), (0.232, 0.706), (0.232, 0.715), (0.205, 0.715)]), seg=40, **kw)
        lathe(iron, F, [(0.03, 0.69), (0.056, 0.696), (0.06, 0.715)], seg=24, **kw)
        for i in range(3):
            Fa = F.sub(yaw=a0 + PI / 3 + i * 2 * PI / 3)
            box(iron, Fa, 0.03, 0.212, -0.013, 0.013, 0.706, 0.715, **kw)
            lathe(iron, Fa.sub(o=(0.2185, 0, 0.6995)), [(0.008, 0.0), (0.008, 0.0065)], seg=6, **kw)
    # the top
    if top == "deal":
        R = 0.372
        cuts = [-R, -0.118 + r.uniform(-0.01, 0.01), 0.13 + r.uniform(-0.01, 0.01), R]
        Ft = F.sub(yaw=r.uniform(0, PI))
        for i in range(3):
            a, b = cuts[i] + 0.0006, cuts[i + 1] - 0.0006
            ya, yb = math.sqrt(max(R * R - a * a, 0)), math.sqrt(max(R * R - b * b, 0))
            t0, t1 = math.atan2(-ya, a), math.atan2(-yb, b)
            if t1 < t0:
                t1 += 2 * PI
            lo = [(R * math.cos(t), R * math.sin(t)) for t in np.linspace(t0, t1, 14)]
            t2, t3 = math.atan2(yb, b), math.atan2(ya, a)
            if t3 < t2:
                t3 += 2 * PI
            hi = [(R * math.cos(t), R * math.sin(t)) for t in np.linspace(t2, t3, 14)]
            dz = r.uniform(-0.0012, 0.0006)
            P["deal"].plate(np.array(lo + hi), [], Ft.sub(o=(0, 0, 0.716 + dz)), 0.0, 0.024, grain=(0.0, 1.0), wear=0.35, tone=r.uniform(0.2, 0.9))
        for y in (-0.17, 0.17):
            box(P["deal"], Ft, -0.3, 0.3, y - 0.03, y + 0.03, 0.697, 0.716, tone=r.uniform(0.1, 0.5))
    elif top == "cracked":
        a = r.uniform(0, 2 * PI)
        ring(P["marble"], F, TOP_PROF, seg=70, a0=a + 0.003, a1=a + 3.5, tone=0.3)
        ring(P["marble"], F.sub(o=(0, 0, -0.0009), pitch=0.0025), TOP_PROF, seg=56, a0=a + 3.506, a1=a + 2 * PI - 0.003, tone=0.3)
    else:
        mod = None
        if top == "chipped":
            c0 = r.uniform(0, 2 * PI)

            def mod(th, z):
                d = np.abs(np.angle(np.exp(1j * (th - c0))))
                jag = 0.6 + 0.8 * vnoise(th * 60, z * 300, 5)
                return 1 - 0.034 * np.clip(1 - d / 0.085, 0, 1) ** 0.7 * jag * sm(z, 0.7205, 0.728)
        lathe(P["marble"], F, TOP_PROF, seg=160, mod=mod, tone=r.random())
    return F.sub(o=(0, 0, 0.74))


def table_wear(F):
    def fn(v):
        p = F.inv(v)
        rad = np.hypot(p[:, 0], p[:, 1])
        return np.clip(0.6 * sm(rad, 0.2, 0.3) * sm(-p[:, 2], -0.2, -0.05), 0, 1)
    return fn


# ------------------------------------------------------------------------------------------------ chairs
def _tn(r, t0, s=0.07):
    return float(np.clip(t0 + r.normal(0, s), 0.02, 0.98))


def chair_windsor(P, F, r, lath=False, quirk=""):
    """A cheap kitchen Windsor: saddled seat, turned raked legs with an H stretcher, spindles (or laths) into a bent comb."""
    wood = P["wood"]
    t0 = r.uniform(0.15, 0.8)
    top = 0.452 + r.uniform(-0.006, 0.005)
    wf, wb, D = 0.42 + r.uniform(-0.012, 0.012), 0.368 + r.uniform(-0.01, 0.01), 0.4 + r.uniform(-0.01, 0.012)
    dd = r.uniform(0.009, 0.014)

    def seat_xy(s, t):
        u, v = s * np.sqrt(1 - t * t / 2), t * np.sqrt(1 - s * s / 2)
        u, v = 0.58 * u + 0.42 * s, 0.58 * v + 0.42 * t
        return u * (wb + (wf - wb) * (v + 1) / 2) / 2, v * D / 2

    def seat_top(x, y):
        well = np.exp(-((x - 0.085) ** 2 + (y + 0.03) ** 2) / 0.0075) + np.exp(-((x + 0.085) ** 2 + (y + 0.03) ** 2) / 0.0075)
        return top - dd * well - 0.004 * sm(-y, -0.02, 0.19)
    n = 25
    s = np.linspace(-1, 1, n)
    S, T = np.meshgrid(s, s, indexing="ij")
    x, y = seat_xy(S, T)
    edge = np.maximum(np.abs(S), np.abs(T))
    zt = seat_top(x, y) - 0.012 * sm(edge, 0.76, 1.0) ** 2
    x2, y2 = seat_xy(S * 0.95, T * 0.95)
    zb = np.full_like(zt, top - 0.043) + 0.014 * sm(edge, 0.62, 1.0)
    wood.shell(F(np.stack([x, y, zt], -1)), F(np.stack([x2, y2, zb], -1)), tone=_tn(r, t0))
    # legs
    rake = r.uniform(0.85, 1.15)
    tops = [(-0.15, 0.122), (0.15, 0.122), (-0.13, -0.138), (0.13, -0.138)]
    feet = [(-0.15 - 0.05 * rake, 0.122 + 0.062 * rake), (0.15 + 0.05 * rake, 0.122 + 0.062 * rake),
            (-0.13 - 0.052 * rake, -0.138 - 0.078 * rake), (0.13 + 0.052 * rake, -0.138 - 0.078 * rake)]
    legs = []
    swap = int(r.integers(0, 4)) if quirk == "deal" else -1
    for i, (tp, ft) in enumerate(zip(tops, feet)):
        p0, p1 = np.array([ft[0], ft[1], -0.004]), np.array([tp[0], tp[1], top - 0.014])
        legs.append((p0, p1))
        f, L = along(F(p0), F(p1))
        if i < 2:
            prof = turning(np.array([(0, 0.0122), (0.1, 0.0135), (0.3, 0.0185), (0.42, 0.015), (0.5, 0.0165), (0.63, 0.0225), (0.8, 0.019),
                                     (0.93, 0.0155), (1.0, 0.0135)]) * (L, 1), beads=[(0.365 * L, 0.004, 0.0035), (0.455 * L, 0.004, 0.0035), (0.87 * L, 0.003, -0.002)], n=30)
        else:
            prof = turning(np.array([(0, 0.012), (0.3, 0.0172), (0.6, 0.0198), (0.9, 0.016), (1.0, 0.0135)]) * (L, 1), beads=[(0.42 * L, 0.004, 0.003)], n=22)
        lathe(P["deal"] if i == swap else wood, f, prof, seg=14, rot_=r.random(), tone=_tn(r, t0) if i != swap else 0.75, wear=0.3 if i == swap else 0.0)
        zt_ = float(seat_top(tp[0], tp[1]))
        Fw = F.sub(o=(tp[0], tp[1], zt_), yaw=r.uniform(0, PI))
        lathe(wood, Fw, [(0.0116, -0.003), (0.0116, 0.0005), (0.0102, 0.0009)], seg=12, tone=0.05)
        box(P["gen"], Fw, -0.0105, 0.0105, -0.0009, 0.0009, 0.0002, 0.0012, col=(0.03, 0.02, 0.012), tone=0.7)
        if quirk == "strap" and i == 0:
            g0 = 0.52 * L
            lathe(P["gen"], f, [(0.0222, g0), (0.0226, g0 + 0.002), (0.0226, g0 + 0.026), (0.0222, g0 + 0.028)], seg=14, col=(0.05, 0.04, 0.035), tone=0.6, wear=0.8)
            lathe(P["gen"], f.sub(o=(0.0226, 0, g0 + 0.014), M=((0, 0, 1), (0, 1, 0), (1, 0, 0))), [(0.004, 0.0), (0.0045, 0.0025), (0.002, 0.004)], seg=8,
                  col=(0.05, 0.04, 0.035), tone=0.6, wear=0.8)
    fs = r.uniform(0.36, 0.46)
    A = [p0 + (fs + (0.03 if i > 1 else 0)) * (p1 - p0) for i, (p0, p1) in enumerate(legs)]
    mids = []
    for i in (0, 1):
        f, L = along(F(A[i]), F(A[i + 2]))
        prof = turning(np.array([(0, 0.0082), (0.15, 0.0095), (0.5, 0.0155), (0.85, 0.0095), (1.0, 0.0082)]) * (L, 1),
                       beads=[(0.42 * L, 0.004, 0.0025), (0.58 * L, 0.004, 0.0025)], n=22)
        lathe(wood, f, prof, seg=12, tone=_tn(r, t0))
        mids.append(A[i] + (0.5 + r.uniform(-0.04, 0.08)) * (A[i + 2] - A[i]))
        if quirk == "string" and i == 1:
            tt = np.linspace(0, 1, 90)
            hel = np.column_stack([0.0118 * np.cos(tt * 2 * PI * 10), 0.0118 * np.sin(tt * 2 * PI * 10), 0.02 + tt * 0.034])
            sweep(P["gen"], f, hel, circ(0.0011, 5), col=(0.33, 0.26, 0.15), tone=0.95)
    q0, q1 = mids
    if quirk == "loose":
        q1 = q1 + (q0 - q1) / np.linalg.norm(q0 - q1) * 0.02 + (0, 0, -0.013)
    f, L = along(F(q0), F(q1))
    lathe(wood, f, turning(np.array([(0, 0.0075), (0.5, 0.013), (1.0, 0.0075)]) * (L, 1), n=18), seg=12, tone=_tn(r, t0))
    # back
    rk = r.uniform(0.9, 1.12)
    hc = 0.092 if lath else 0.078
    z0 = 0.945 - hc + r.uniform(-0.012, 0.004)
    bow = 0.03 + r.uniform(-0.006, 0.008)
    lean = 0.15 * rk

    def back_y(xx, zz):
        return -0.168 - (zz - 0.45) * lean - bow * (1 - (xx / 0.215) ** 2) * sm(zz, 0.5, 0.86)
    xs = np.linspace(-0.215, 0.215, 21)
    rings = []
    arch = r.uniform(0.003, 0.012)
    for xx in xs:
        e = sm(abs(xx), 0.15, 0.215)
        h = hc * (1 - 0.42 * e)
        zc = z0 + hc / 2 + arch * math.cos(PI * xx / 0.43) - 0.008 * e
        sec = rrect(0.0095 * (1 - 0.25 * e), h / 2, 0.0055, 2)
        rings.append(np.column_stack([np.full(len(sec), xx), back_y(xx, zc) + sec[:, 0] - sec[:, 1] * lean, zc + sec[:, 1]]))
    wood.tube(F(np.array(rings)), tone=_tn(r, t0))
    for sx in (-1, 1):
        pb = np.array([sx * 0.15, -0.158, top - 0.022])
        pt = np.array([sx * 0.178, back_y(0.178, z0 + 0.02), z0 + 0.02])
        f, L = along(F(pb), F(pt))
        prof = turning(np.array([(0, 0.0135), (0.2, 0.015), (0.5, 0.0128), (0.8, 0.0115), (1.0, 0.0105)]) * (L, 1),
                       beads=[(0.13 * L, 0.004, 0.003), (0.27 * L, 0.004, 0.003)] if not lath else [], n=22)
        lathe(wood, f, prof, seg=12, tone=_tn(r, t0))
    ns = int(r.integers(3, 5)) if lath else int(r.integers(4, 6))
    gone = int(r.integers(1, ns - 1)) if quirk == "missing" else -1
    for j in range(ns):
        if j == gone:
            continue
        u = j / (ns - 1) * 2 - 1
        xb, xt = u * 0.098, u * 0.122
        pb = np.array([xb, -0.166, top - 0.02])
        pt = np.array([xt, back_y(xt, z0 + 0.012), z0 + 0.012])
        if lath:
            mid = (pb + pt) / 2 + (0, -0.012, 0)
            path = crv([pb, (pb + mid) / 2 + (0, -0.004, 0), mid, (mid + pt) / 2 + (0, -0.003, 0), pt], 12)
            sweep(wood, F, path, rrect(0.0135, 0.0042, 0.002, 2), ref=(1.0, 0.0, 0.0), tone=_tn(r, t0))
        else:
            f, L = along(F(pb), F(pt))
            lathe(wood, f, turning(np.array([(0, 0.0062), (0.3, 0.0088), (0.6, 0.0075), (1.0, 0.0054)]) * (L, 1), n=14), seg=10, tone=_tn(r, t0))


def chair_bentwood(P, F, r, quirk=""):
    """A bentwood cafe chair: round seat, back legs and hoop in one bent rod, inner loop, a ring stretcher."""
    wood = P["wood"]
    t0 = r.uniform(0.1, 0.55)
    prof = [(0.15, 0.424), (0.196, 0.423), (0.205, 0.431), (0.207, 0.443), (0.202, 0.453), (0.186, 0.4565), (0.176, 0.4555), (0.171, 0.451),
            (0.12, 0.4475), (0.05, 0.445), (0.0005, 0.4445)]
    lathe(wood, F, prof, seg=40, sy=0.975, tone=_tn(r, t0))
    k = r.uniform(0.95, 1.05)
    half = [(-0.176, -0.205, -0.004), (-0.16, -0.16, 0.22), (-0.15, -0.128, 0.43), (-0.16, -0.165 * k, 0.62), (-0.15, -0.215 * k, 0.8),
            (-0.088, -0.243 * k, 0.905), (0.0, -0.252 * k, 0.932)]
    pts = half + [(-x, y, z) for x, y, z in half[-2::-1]]
    path = crv(pts, 71)
    sc = 1.0 - 0.14 * sm(path[:, 2], 0.3, 0.8)
    sweep(wood, F, path, circ(0.0135, 10), scale=sc, tone=_tn(r, t0))
    half = [(-0.088, -0.15, 0.44), (-0.094, -0.176 * k, 0.6), (-0.076, -0.214 * k, 0.76), (0.0, -0.23 * k, 0.838)]
    pts = half + [(-x, y, z) for x, y, z in half[-2::-1]]
    if quirk != "missing":
        sweep(wood, F, crv(pts, 41), circ(0.0095, 8), tone=_tn(r, t0))
    for sx in (-1, 1):
        f, L = along(F((sx * 0.172, 0.178, -0.004)), F((sx * 0.135, 0.132, 0.432)))
        lathe(P["deal"] if (quirk == "deal" and sx > 0) else wood, f, turning(np.array([(0, 0.0115), (0.6, 0.0145), (1.0, 0.0165)]) * (L, 1), n=14), seg=12,
              tone=0.7 if (quirk == "deal" and sx > 0) else _tn(r, t0))
    th = np.arange(44) * 2 * PI / 44
    dz = -0.012 if quirk == "loose" else 0.0
    rg = np.column_stack([0.2005 * np.cos(th), -0.004 + 0.2005 * np.sin(th), 0.215 + dz * np.cos(th - 0.6)])
    sweep(wood, F, rg, circ(0.0085, 8), closed=True, tone=_tn(r, t0))


def chair_wear(F, k=1.0):
    def fn(v):
        p = F.inv(v)
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        w = np.where((z > 0.405) & (z < 0.47) & (y > -0.15), 0.24 + 0.6 * sm(y, 0.08, 0.2), 0.0)
        w = np.maximum(w, 0.78 * sm(z, 0.85, 0.9))
        w = np.maximum(w, np.where((z > 0.1) & (z < 0.27), 0.52, 0.0))
        w = np.maximum(w, 0.62 * sm(-z, -0.06, -0.01))
        return np.clip(w * k, 0, 1)
    return fn


# ------------------------------------------------------------------------------------------------ the fixed bench
def bench(P, S, r):
    B = S.BENCH_W
    F = Fr((B["x0"], 0.0, 0.0))                                   # local x into the room, y north
    wood, top = P["wood"], P["woodtop"]
    y0, y1 = B["y0"], B["y1"]
    n = 9
    ys = np.linspace(y0 + 0.0225, y1 - 0.0225, n)
    sits = np.arange(y0 + 0.45, y1 - 0.3, 0.62) + r.uniform(-0.12, 0.12, len(np.arange(y0 + 0.45, y1 - 0.3, 0.62)))
    sdep = r.uniform(0.4, 1.0, len(sits))

    def sit(y):
        return np.clip(sum(d * np.exp(-((y - s) / 0.19) ** 2) for s, d in zip(sits, sdep)), 0, 1)
    std = np.array([(0.05, -0.005), (0.05, 0.42), (0.43, 0.42), (0.432, 0.365), (0.405, 0.31), (0.345, 0.245), (0.31, 0.17), (0.315, 0.1), (0.36, 0.045),
                    (0.405, 0.02), (0.41, -0.005), (0.3, -0.005), (0.27, 0.028), (0.2, 0.04), (0.13, 0.028), (0.1, -0.005)])
    end = np.array([(0.05, -0.005), (0.046, 0.5), (0.04, 0.9), (0.075, 0.925), (0.12, 0.9), (0.165, 0.83), (0.21, 0.74), (0.27, 0.68), (0.36, 0.655),
                    (0.43, 0.665), (0.468, 0.65), (0.478, 0.615), (0.465, 0.58), (0.435, 0.565), (0.425, 0.52), (0.44, 0.45), (0.44, 0.38), (0.415, 0.3),
                    (0.37, 0.2), (0.36, 0.1), (0.39, 0.035), (0.42, 0.015), (0.425, -0.005), (0.3, -0.005), (0.27, 0.03), (0.2, 0.042), (0.13, 0.03), (0.1, -0.005)])
    kp = lambda p: p[1] <= 0.0 or p[0] <= 0.051
    std, end = soften(std, kp), soften(end, kp)
    for i, y in enumerate(ys):
        isend = i in (0, n - 1)
        th = 0.0225 if isend else 0.019
        wood.plate(end if isend else std + r.normal(0, 0.0012, std.shape) * (0, 1), [], F.sub(o=(0, y, 0), M=XZY), -th, th, grain=(0.0, 1.0), tone=r.uniform(0.2, 0.8))
    # seat boards in lengths that break joint on the standards
    xs = [(0.062, 0.192), (0.1945, 0.324), (0.3265, 0.456)]
    for b, (xa, xb) in enumerate(xs):
        cuts = [y0 + 0.004] + [ys[j] + r.uniform(-0.004, 0.004) for j in ([3, 6], [2, 5], [4, 7])[b]] + [y1 - 0.004]
        for a, c in zip(cuts[:-1], cuts[1:]):
            split = (b == 1 and abs(a - ys[2]) < 0.05)
            parts = [(xa, xa + 0.071, 0.0), (xa + 0.0728, xb, -0.0013)] if split else [(xa, xb, r.uniform(-0.0008, 0.0008))]
            for (pa, pb, dz) in parts:
                z0, z1 = 0.42 + dz, 0.45 + dz
                if b == 2:
                    sec = np.array([(pa, z0), (pa, z1), (pb - 0.014, z1), (pb - 0.004, z1 - 0.003), (pb, z1 - 0.012), (pb - 0.002, z0 + 0.006), (pb - 0.012, z0)])
                else:
                    sec = np.array([(pa, z0), (pa, z1), (pb, z1), (pb, z0)])
                st = np.arange(a + 0.0012, c - 0.0012, 0.09)
                st = np.append(st, c - 0.0012)
                rings = []
                for yy in st:
                    dzz = 0.0042 * float(sit(yy)) * sm(sec[:, 0], 0.08, 0.3) * (sec[:, 1] > z1 - 0.005)
                    rings.append(np.column_stack([sec[:, 0], np.full(len(sec), yy), sec[:, 1] - dzz]))
                top.tube(F(np.array(rings)), tone=r.uniform(0.15, 0.85))
    for a, c in zip(ys[:-1], ys[1:]):                              # apron under the front edge, bearer at the back
        box(wood, F, 0.398, 0.42, a + 0.02, c - 0.02, 0.345 + r.uniform(-0.002, 0.002), 0.42, tone=r.uniform(0.2, 0.8))
        box(wood, F, 0.05, 0.085, a + 0.02, c - 0.02, 0.37, 0.42, tone=r.uniform(0.2, 0.8))
    lens = [y0 + 0.024, ys[3] + 0.3, ys[6] - 0.25, y1 - 0.024]
    for a, c in zip(lens[:-1], lens[1:]):                          # rail on the seat, capping on the back
        box(wood, F, 0.036, 0.064, a + 0.0008, c - 0.0008, 0.45, 0.52, tone=r.uniform(0.2, 0.8))
        cap = np.array([(0.026, 0.895), (0.064, 0.895), (0.068, 0.903), (0.065, 0.913), (0.073, 0.922), (0.074, 0.934), (0.069, 0.94), (0.026, 0.94)])
        extrude(wood, F, cap, [a + 0.0008, c - 0.0008], ax="y", tone=r.uniform(0.2, 0.8))
    w = 0.094
    nb = int((y1 - y0 - 0.05) / w)
    w = (y1 - y0 - 0.05) / nb
    for j in range(nb):                                            # matchboarded back, leaning to the wall
        ya = y0 + 0.025 + j * w
        t = 0.014
        sec = np.array([(0.0006, 0.0), (w - 0.0006, 0.0), (w - 0.0006, t - 0.003), (w - 0.0036, t), (w * 0.5 + 0.004, t), (w * 0.5, t - 0.0035),
                        (w * 0.5 - 0.004, t), (0.0036, t), (0.0006, t - 0.003)])
        jx = r.normal(0, 0.0006)
        newer = r.random() < 0.025
        rings = [np.column_stack([xb + jx + sec[:, 1], ya + sec[:, 0], np.full(len(sec), zz)]) for xb, zz in ((0.047, 0.515), (0.033, 0.9))]
        (P["deal"] if newer else wood).tube(F(np.array(rings)), tone=r.uniform(0.15, 0.9) if not newer else 0.3)

    def wear(v):
        p = F.inv(v)
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        s = sit(y)
        wv = np.where((z > 0.43) & (z < 0.47), 0.3 + 0.5 * s * sm(x, 0.1, 0.3) + 0.4 * sm(x, 0.425, 0.456), 0.0)
        wv = np.maximum(wv, np.where((z > 0.55) & (z < 0.89), 0.45 * s * sm(z, 0.55, 0.72), 0.0))
        wv = np.maximum(wv, np.where(z > 0.89, 0.6, 0.0))
        wv = np.maximum(wv, np.where((z > 0.6) & (x > 0.2), 0.85, 0.0))               # the arm of the bench ends
        wv = np.maximum(wv, np.where((z < 0.13) & (x > 0.25), 0.6, 0.0))
        return np.clip(wv, 0, 1)
    return F, wear, sits


# ------------------------------------------------------------------------------------------------ the settle
def settle(P, S, r):
    C = S.SETTLE
    F = Fr((C["x"], S.Y1, 0.0), yaw=PI)                           # local y out from the north wall into the room
    wood, top = P["wood"], P["woodtop"]
    hw, yb, yf, H = C["w"] / 2, 0.34 - C["d"] / 2, 0.34 + C["d"] / 2, C["h"]
    side = np.array([(yb, -0.005), (yb, H), (yb + 0.13, H), (yb + 0.19, H - 0.05), (yb + 0.232, H - 0.17), (yb + 0.225, H - 0.35), (yb + 0.2, H - 0.53),
                     (yb + 0.21, H - 0.68), (yb + 0.27, H - 0.78), (yb + 0.38, H - 0.845), (yf - 0.03, H - 0.855), (yf, H - 0.875), (yf + 0.008, H - 0.905),
                     (yf - 0.008, H - 0.94), (yf - 0.035, H - 0.955), (yf - 0.05, H - 1.02), (yf - 0.045, 0.1), (yf - 0.035, 0.03), (yf - 0.03, -0.005),
                     (yf - 0.15, -0.005), (yf - 0.18, 0.04), (yb + 0.19, 0.04), (yb + 0.16, -0.005)])
    side = soften(side, lambda p: p[1] <= 0.0 or p[0] <= yb + 1e-6 or p[1] >= H - 1e-6)
    for sx in (-1, 1):
        wood.plate(side, [], F.sub(o=(sx * (hw - 0.0175), 0, 0), M=YZX), -0.0175, 0.0175, grain=(0.0, 1.0), tone=r.uniform(0.2, 0.7))
    xi = hw - 0.035
    ya, yt = yb + 0.012, yb + 0.037                                # back framing between these depths
    rails = [(0.405, 0.5), (0.925, 1.0), (H - 0.105, H - 0.045)]
    for z0, z1 in rails:
        box(wood, F, -xi, xi, ya, yt, z0, z1, tone=r.uniform(0.2, 0.8))
    nx = 4
    sw = 0.066
    pw = (2 * xi - (nx + 1) * sw) / nx
    for i in range(nx + 1):
        x0 = -xi + i * (sw + pw)
        for (za, zb) in ((0.5, 0.925), (1.0, H - 0.105)):
            box(wood, F, x0, x0 + sw, ya, yt, za + 0.0006, zb - 0.0006, tone=r.uniform(0.2, 0.8))
    for i in range(nx):
        x0 = -xi + sw + i * (sw + pw)
        for (za, zb) in ((0.5, 0.925), (1.0, H - 0.105)):
            panel(wood, F, x0 - 0.006, x0 + pw + 0.006, za - 0.006, zb + 0.006, ya + 0.01, raise_=0.009, tone=r.uniform(0.15, 0.85))
    cap = np.array([(yb, H - 0.045), (yb + 0.05, H - 0.045), (yb + 0.06, H - 0.03), (yb + 0.055, H - 0.018), (yb + 0.07, H - 0.008), (yb + 0.07, H + 0.002),
                    (yb, H + 0.002)])
    extrude(wood, F, cap, [-xi + 0.0005, xi - 0.0005], ax="x", tone=r.uniform(0.3, 0.7))
    # boxed seat: framed front, hinged lid
    zf0, zf1, yq = 0.045, 0.42, yf - 0.075
    for z0, z1 in ((zf0, zf0 + 0.07), (zf1 - 0.06, zf1)):
        box(wood, F, -xi, xi, yq, yq + 0.025, z0, z1, tone=r.uniform(0.2, 0.8))
    n3 = 3
    pw3 = (2 * xi - (n3 + 1) * sw) / n3
    for i in range(n3 + 1):
        x0 = -xi + i * (sw + pw3)
        box(wood, F, x0, x0 + sw, yq, yq + 0.025, zf0 + 0.0706, zf1 - 0.0606, tone=r.uniform(0.2, 0.8))
    for i in range(n3):
        x0 = -xi + sw + i * (sw + pw3)
        panel(wood, F, x0 - 0.006, x0 + pw3 + 0.006, zf0 + 0.064, zf1 - 0.054, yq + 0.011, raise_=0.008, tone=r.uniform(0.15, 0.85))
    box(wood, F, -xi, xi, yq - 0.01, yq + 0.035, 0.0, zf0, tone=0.3)                           # plinth
    box(top, F, -xi, xi, yt, yt + 0.07, 0.42, 0.45, tone=r.uniform(0.3, 0.7))                     # fixed strip the lid hangs on
    Fl = F.sub(o=(0, yt + 0.072, 0.45), pitch=0.012)                                             # the lid, sprung up a little at the front
    nose = np.array([(0.0, -0.03), (0.0, 0.0), (yf - yt - 0.072 - 0.012, 0.0), (yf - yt - 0.072 - 0.003, -0.003), (yf - yt - 0.072, -0.012),
                     (yf - yt - 0.074, -0.024), (yf - yt - 0.084, -0.03)])
    xl = [-xi + 0.002, -0.262 + r.uniform(-0.02, 0.02), xi - 0.002]
    for a, c in zip(xl[:-1], xl[1:]):
        extrude(top, Fl, nose, [a + 0.0007, c - 0.0007], ax="x", tone=r.uniform(0.2, 0.8))
    for x in (-0.5, 0.42):                                                                      # butt hinges
        lathe(P["brass"], F.sub(o=(x - 0.03, yt + 0.071, 0.4515), M=((0, 0, 1), (0, 1, 0), (1, 0, 0))), [(0.0042, 0.0), (0.0042, 0.06)], seg=10, wear=0.2)
        box(P["brass"], F, x - 0.03, x + 0.03, yt + 0.045, yt + 0.069, 0.4498, 0.4508, wear=0.1)
        box(P["brass"], Fl, x - 0.03, x + 0.03, 0.002, 0.026, -0.0002, 0.0008, wear=0.1)

    def wear(v):
        p = F.inv(v)
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        wv = np.where((z > 0.44) & (z < 0.47), 0.32 + 0.45 * sm(y, yf - 0.12, yf - 0.01), 0.0)
        wv = np.maximum(wv, np.where((np.abs(x) > xi) & (z > H - 0.96) & (z < H - 0.8) & (y > yb + 0.25), 0.9, 0.0))      # arms
        wv = np.maximum(wv, np.where((np.abs(x) < xi) & (z > 0.98) & (z < 1.3), 0.36 * sm(z, 0.98, 1.08) * sm(-z, -1.3, -1.18), 0.0))   # heads
        wv = np.maximum(wv, np.where((z < 0.2) & (y > yq - 0.02), 0.55, 0.0))
        return np.clip(wv, 0, 1)
    return F, wear, (yt + 0.08, yf - 0.02, 0.4505)


# ------------------------------------------------------------------------------------------------ the piano
def piano(P, S, r):
    C = S.PIANO
    F = Fr((C["x"], S.Y0, 0.0))                                   # local y out from the south wall, keyboard to +y
    wd, gen, brass = P["piano"], P["gen"], P["brass"]
    hw = C["w"] / 2
    yb, yc, yk = C["y"] - S.Y0 - C["d"] / 2, 0.5, C["y"] - S.Y0 + C["d"] / 2      # back 0.16, case front 0.50, key slip front 0.78
    H = C["h"]
    side = np.array([(yb, -0.004), (yb, H - 0.03), (yc, H - 0.03), (yc, 0.84), (yc + 0.012, 0.8), (yc + 0.05, 0.775), (yc + 0.13, 0.765), (yk - 0.04, 0.762),
                     (yk - 0.012, 0.75), (yk, 0.725), (yk - 0.004, 0.68), (yk - 0.03, 0.655), (yc + 0.09, 0.645), (yc + 0.03, 0.625), (yc, 0.58), (yc, -0.004)])
    side = soften(side, lambda p: p[1] <= 0.0 or p[0] <= yb + 1e-6 or p[1] >= H - 0.031 or (abs(p[0] - yc) < 1e-6 and p[1] < 0.5))
    for sx in (-1, 1):
        wd.plate(side, [], F.sub(o=(sx * (hw - 0.016), 0, 0), M=YZX), -0.016, 0.016, grain=(0.0, 1.0), tone=r.uniform(0.3, 0.6))
    xi = hw - 0.032
    lid = np.array([(yb - 0.012, H - 0.03), (yb - 0.012, H - 0.006), (yb - 0.006, H), (yc + 0.022, H), (yc + 0.03, H - 0.006), (yc + 0.03, H - 0.014),
                    (yc + 0.022, H - 0.02), (yc + 0.014, H - 0.03)])
    extrude(wd, F, lid, [-hw - 0.018, hw + 0.018], ax="x", tone=0.5)
    box(wd, F, -xi, xi, yb, yb + 0.014, 0.05, H - 0.03, tone=0.2)                                  # back
    # upper front: three bays, the middle one fretted over silk
    ya, yt = yc - 0.02, yc
    for z0, z1 in ((0.82, 0.875), (H - 0.095, H - 0.03)):
        box(wd, F, -xi, xi, ya, yt, z0, z1, tone=r.uniform(0.3, 0.7))
    xs = [-xi, -xi + 0.06, -0.3, -0.24, 0.24, 0.3, xi - 0.06, xi]
    for a, c in ((0, 1), (2, 3), (4, 5), (6, 7)):
        box(wd, F, xs[a], xs[c], ya, yt, 0.8756, H - 0.0956, tone=r.uniform(0.3, 0.7))
    for a, c in ((1, 2), (5, 6)):
        panel(wd, F, xs[a] - 0.006, xs[c] + 0.006, 0.869, H - 0.089, ya + 0.008, raise_=0.008, margin=0.03, tone=r.uniform(0.3, 0.7))
    fw, fh = 0.48 + 0.012, H - 0.095 - 0.875 + 0.012
    holes = []
    for i in range(7):
        for j in range(3):
            cx, cz = (i - 3) * 0.066, (j - 1) * 0.085
            th = np.arange(20) * 2 * PI / 20
            if (i + j) % 2 == 0:
                rr = 0.021 * (1 + 0.32 * np.cos(4 * th))
                holes.append(np.column_stack([cx + rr * np.cos(th), cz + rr * np.sin(th)]))
            else:
                holes.append(np.column_stack([cx + 0.012 * np.cos(th), cz + 0.03 * np.sin(th)]))
    Ff = F.sub(o=(0, 0, (0.875 + H - 0.095) / 2), M=XZY)
    wd.plate(rrect(fw / 2, fh / 2, 0.002, 1), holes, Ff, ya + 0.004, ya + 0.011, tone=0.6)
    box(P["cloth"], F, -fw / 2, fw / 2, ya - 0.001, ya + 0.0015, 0.87, H - 0.09, col=(0.16, 0.035, 0.03))            # the faded silk behind the fret
    # key block, keys, key slip
    kz = 0.742
    box(wd, F, -xi, xi, yc, yc + 0.115, 0.775, 0.82, tone=0.5)                                    # hinge rail / shelf above the keys
    box(wd, F.sub(o=(0, yc + 0.004, 0.8206), pitch=0.02), -xi + 0.004, xi - 0.004, 0.0, 0.106, 0.0, 0.013, tone=0.55)   # the fall, folded back
    box(wd, F, -xi, xi, yc, yk - 0.016, 0.645, 0.7, tone=0.4)                                     # key bed
    box(wd, F, -xi, xi, yk - 0.0155, yk, 0.648, 0.734, tone=0.6)                                  # key slip
    for i in range(7):                                                                           # cigarette burns along the slip
        bx = r.uniform(-0.55, 0.6)
        lathe(gen, F.sub(o=(bx, yk - 0.008 + r.uniform(-0.003, 0.003), 0.7339), yaw=r.uniform(-0.5, 0.5)), [(0.0005, 0.0), (0.0042, 0.0002), (0.0005, 0.0005)],
              seg=10, sx=r.uniform(1.6, 3.2), col=(0.012, 0.008, 0.005), tone=0.95)
    pitch_w = 0.0235
    x0 = -26 * pitch_w
    box(wd, F, -xi, x0 - 0.0008, yc + 0.115, yk - 0.016, 0.7, 0.772, tone=0.5)                     # cheek blocks
    box(wd, F, -x0 + 0.0008, xi, yc + 0.115, yk - 0.016, 0.7, 0.772, tone=0.5)
    ky0, ky1 = yc + 0.115, yk - 0.0165
    down = set(int(v) for v in r.choice(52, 4, replace=False))
    bare = set(int(v) for v in r.choice(52, 2, replace=False))
    names = "ABCDEFG"
    for i in range(52):
        dz = -0.0045 if i in down else r.normal(0, 0.00025)
        ivory = (0.62, 0.55, 0.36) if i not in bare else (0.3, 0.2, 0.1)
        kk = r.uniform(0.8, 1.08)
        ivory = (ivory[0] * kk, ivory[1] * kk, ivory[2] * kk * r.uniform(0.85, 1.0))
        zt = kz + dz - (0.0012 if i in bare else 0.0)
        Fk = F.sub(o=(x0 + i * pitch_w, 0, 0), roll=r.normal(0, 0.002))
        box(gen, Fk, 0.0005, pitch_w - 0.0005, ky0, ky1, 0.702, zt, col=ivory, tone=0.32 if i not in bare else 0.7)
        if names[i % 7] in "ACDFG" and i < 51:
            dzb = -0.006 if (i * 7) % 23 == 3 else r.normal(0, 0.0003)
            xb = x0 + (i + 1) * pitch_w
            rings = [[(xb - a, ky0 + 0.001, z), (xb + a, ky0 + 0.001, z), (xb + a, ky0 + 0.001 + ln, z), (xb - a, ky0 + 0.001 + ln, z)]
                     for a, ln, z in ((0.0058, 0.096, kz - 0.002), (0.0058, 0.096, kz + 0.008 + dzb), (0.0046, 0.092, kz + 0.0115 + dzb))]
            gen.tube(F(np.array(rings, np.float64)), col=(0.012, 0.011, 0.01), tone=0.3)
    # lower front, plinth, legs, pedals
    for z0, z1 in ((0.1, 0.17), (0.585, 0.645)):
        box(wd, F, -xi, xi, ya, yt, z0, z1, tone=r.uniform(0.3, 0.7))
    for a, c in ((-xi, -xi + 0.07), (xi - 0.07, xi)):
        box(wd, F, a, c, ya, yt, 0.1706, 0.5844, tone=r.uniform(0.3, 0.7))
    panel(wd, F, -xi + 0.064, xi - 0.064, 0.164, 0.591, ya + 0.008, raise_=0.009, margin=0.045, tone=0.5)
    pl = np.array([(yb, -0.004), (yb, 0.1), (yc + 0.004, 0.1), (yc + 0.016, 0.09), (yc + 0.02, 0.075), (yc + 0.02, -0.004)])
    extrude(wd, F, pl, [-xi, xi], ax="x", tone=0.35)
    for sx in (-1, 1):
        box(wd, F, sx * hw - 0.04 if sx > 0 else -hw - 0.012, sx * hw + 0.012 if sx > 0 else -hw + 0.04, yc - 0.01, yk - 0.01, -0.004, 0.085, tone=0.4)   # toe blocks
        leg = turning([(0.085, 0.03), (0.12, 0.034), (0.16, 0.024), (0.24, 0.02), (0.36, 0.027), (0.47, 0.036), (0.54, 0.026), (0.6, 0.03), (0.648, 0.036)],
                      beads=[(0.17, 0.006, 0.008), (0.5, 0.006, 0.007), (0.57, 0.005, 0.005)], n=40)
        lathe(wd, F.sub(o=(sx * (hw - 0.02), yk - 0.065, 0)), leg, seg=24, tone=0.5)
    for sx in (-1, 1):
        ped = np.array([(-0.011, 0.0), (0.011, 0.0), (0.012, 0.06), (0.016, 0.085), (0.012, 0.102), (0.0, 0.108), (-0.012, 0.102), (-0.016, 0.085), (-0.012, 0.06)])
        brass.plate(ped, [], F.sub(o=(sx * 0.048, yc + 0.012, 0.05), pitch=0.08 * sx), 0.0, 0.006, wear=0.95)
    # candle sconces
    for sx in (-1, 1):
        cx, cz = sx * 0.475, 1.055
        Fs = F.sub(o=(cx, yc - 0.002, cz), M=XZY)
        lathe(brass, Fs, [(0.0005, 0.0), (0.03, 0.0), (0.032, 0.003), (0.026, 0.006), (0.014, 0.008), (0.01, 0.014), (0.0005, 0.016)], seg=24, wear=0.1)
        ang = sx * r.uniform(0.25, 0.8)
        dx, dy = math.sin(ang), math.cos(ang)
        arm = crv([(cx, yc + 0.012, cz), (cx + 0.03 * dx, yc + 0.012 + 0.03 * dy, cz - 0.02), (cx + 0.075 * dx, yc + 0.012 + 0.075 * dy, cz - 0.03),
                   (cx + 0.115 * dx, yc + 0.012 + 0.115 * dy, cz - 0.012), (cx + 0.12 * dx, yc + 0.012 + 0.12 * dy, cz + 0.012)], 22)
        sweep(brass, F, arm, circ(0.0042, 8), wear=0.1)
        Fc = F.sub(o=(cx + 0.12 * dx, yc + 0.012 + 0.12 * dy, cz + 0.012))
        lathe(brass, Fc, [(0.0005, 0.0), (0.012, 0.001), (0.03, 0.004), (0.033, 0.008), (0.031, 0.008), (0.012, 0.0045), (0.0122, 0.03), (0.0134, 0.032),
                          (0.0112, 0.032), (0.011, 0.008), (0.0005, 0.008)], seg=24, wear=0.15)
        candle(P, Fc.sub(o=(0, 0, 0.008)), r, 0.0102, r.uniform(0.028, 0.075), runs=5, pool=0.03)
    # veneer lifting at the bottom corner of the east cheek
    u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 11), indexing="ij")
    lift = 0.03 * (np.clip(u + (1 - v) - 0.9, 0, None)) ** 1.6
    Pv = np.stack([hw + 0.0006 + lift, yc - 0.012 - u * 0.075 - lift * 0.4, 0.105 + v * 0.14 + lift * 0.5], -1)
    wd.sheet(F(Pv), 0.0008, tone=0.6)
    box(gen, F, hw - 0.0002, hw + 0.0003, yc - 0.09, yc - 0.012, 0.105, 0.2, col=(0.2, 0.14, 0.08), tone=0.9)

    def wear(v):
        p = F.inv(v)
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        wv = np.where((y > yc + 0.1) & (z > 0.64) & (z < 0.78), 0.55, 0.0)
        wv = np.maximum(wv, np.where((z > H - 0.035) & (y > yc - 0.03), 0.5, 0.0))
        wv = np.maximum(wv, np.where(z < 0.1, 0.5, 0.0))
        return np.clip(wv, 0, 1)
    return F, wear, (yb, yc + 0.02, H)


def candle(P, F, r, rad, h, runs=4, pool=0.0, lean=0.0):
    """A burnt-down tallow candle with wax runs; F at its foot."""
    gen = P["gen"]
    wax = (0.42, 0.37, 0.25)
    Fc = F.sub(pitch=lean)

    def melt(th, z):
        return 1 + 0.07 * np.cos(th * 2 + 1.0) * sm(z, h * 0.5, h) + 0.04 * np.cos(th * 5)
    lathe(gen, Fc, [(0.0005, 0.0), (rad, 0.0), (rad, h * 0.7), (rad * 1.04, h - 0.004), (rad * 0.98, h), (rad * 0.7, h - 0.0025), (rad * 0.3, h - 0.0045),
                    (0.0005, h - 0.005)], seg=16, mod=melt, col=wax, tone=0.45)
    wk = crv([(0, 0, h - 0.006), (0.0005, 0, h + 0.003), (0.0025, 0.001, h + 0.008)], 6)
    sweep(gen, Fc, wk, circ(0.0008, 5), col=(0.02, 0.018, 0.015), tone=0.9)
    for i in range(runs):
        a = r.uniform(0, 2 * PI)
        ln = r.uniform(0.3, 1.0) * h + (0.012 if pool else 0.0)
        pts = [((rad + 0.0008) * math.cos(a + 0.05 * j), (rad + 0.0008) * math.sin(a + 0.05 * j), h - 0.003 - ln * j / 5) for j in range(6)]
        sweep(gen, Fc, crv(pts, 10), circ(0.0022, 6), scale=np.linspace(0.7, 1.35, 10), col=wax, tone=0.45)
    if pool:
        def lump(th, z):
            return 1 + 0.18 * np.cos(th * 3 + 2.0) + 0.1 * np.cos(th * 7)
        lathe(gen, F, [(0.0005, -0.0005), (pool * 0.8, -0.0005), (pool * 0.82, 0.002), (rad * 1.5, 0.004), (rad * 1.05, 0.007), (0.0005, 0.007)], seg=18, mod=lump,
              col=wax, tone=0.45)


def stool(P, S, r):
    x, y = S.PIANO_STOOL
    F = Fr((x, y, 0.0), yaw=r.uniform(0, 2 * PI))
    wd = P["piano"]
    lathe(P["cloth"], F, [(0.0005, 0.455), (0.158, 0.455), (0.166, 0.462), (0.168, 0.476), (0.16, 0.492), (0.12, 0.503), (0.05, 0.506), (0.0005, 0.505)],
          seg=40, col=(0.1, 0.022, 0.02))
    lathe(wd, F, [(0.0005, 0.405), (0.12, 0.405), (0.16, 0.42), (0.172, 0.44), (0.172, 0.455), (0.0005, 0.455)], seg=40, tone=0.5)
    lathe(P["gen"], F, [(0.011, 0.3), (0.011, 0.41)], seg=12, col=(0.12, 0.11, 0.1), tone=0.4, wear=1.0)
    lathe(wd, F, turning([(0.15, 0.03), (0.19, 0.05), (0.23, 0.042), (0.27, 0.03), (0.31, 0.034), (0.335, 0.026)], beads=[(0.24, 0.006, 0.006)], n=24), seg=24, tone=0.5)
    for i in range(3):
        a = i * 2 * PI / 3
        c, s = math.cos(a), math.sin(a)
        rz = crv([(0.03, 0.2), (0.075, 0.21), (0.13, 0.15), (0.175, 0.06), (0.2, 0.012)], 16)
        path = np.column_stack([rz[:, 0] * c, rz[:, 0] * s, rz[:, 1]])
        sweep(wd, F, path, rrect(0.011, 0.017, 0.006), scale=np.linspace(1.0, 0.75, 16), ref=(-s, c, 0.0), tone=r.uniform(0.3, 0.7))
        blob(wd, F.sub(o=(0.205 * c, 0.205 * s, 0.0065)), 0.016, 0.016, 0.0105, seg=12, rings=7, tone=0.4)
    return F


# ------------------------------------------------------------------------------------------------ spittoons
def spittoon(P, F, r, k):
    dents = [(r.uniform(0, 2 * PI), r.uniform(0.03, 0.12), r.uniform(0.05, 0.1)) for _ in range(5)]

    def mod(th, z):
        m = 1.0
        for a, zz, d in dents:
            da = np.abs(np.angle(np.exp(1j * (th - a))))
            m = m - d * np.exp(-(da / 0.3) ** 2 - ((z - zz) / 0.02) ** 2)
        return m
    prof = [(0.0005, 0.0), (0.075, 0.0), (0.082, 0.004), (0.098, 0.02), (0.105, 0.045), (0.098, 0.07), (0.08, 0.085), (0.072, 0.092), (0.085, 0.108),
            (0.118, 0.128), (0.122, 0.131), (0.1215, 0.1335), (0.116, 0.132), (0.083, 0.1105), (0.045, 0.094), (0.04, 0.088), (0.0425, 0.084),
            (0.07, 0.088), (0.078, 0.082), (0.094, 0.068), (0.101, 0.045), (0.094, 0.022), (0.078, 0.008), (0.0005, 0.006)]
    if k == 1:
        lathe(P["gen"], F, prof, seg=36, mod=mod, col=(0.5, 0.48, 0.42), tone=0.22)             # white enamelled iron by the bar
    else:
        lathe(P["brass"], F, prof, seg=36, mod=mod, wear=0.12 if k == 0 else 0.0)
    lathe(P["sawdust"], F, [(0.0005, 0.008), (0.07, 0.008), (0.088, 0.024), (0.08, 0.03), (0.04, 0.034), (0.0005, 0.031)], seg=20,
          mod=lambda th, z: 1 + 0.05 * np.cos(3 * th + k))


# ------------------------------------------------------------------------------------------------ things on the walls
def wall_fr(S, wall, a, z):
    """Local x = to the viewer's right, y = out of the wall into the room, z = up."""
    o, right, out = {"N": ((a, S.Y1, z), (1, 0, 0), (0, -1, 0)), "S": ((a, S.Y0, z), (-1, 0, 0), (0, 1, 0)),
                     "W": ((S.X0, a, z), (0, 1, 0), (1, 0, 0)), "E": ((S.X1, a, z), (0, -1, 0), (-1, 0, 0))}[wall]
    return Fr(o, M=np.array([right, out, (0, 0, 1)], np.float64))


def card_img(asm, fr, w, h, y, th=0.0004, nu=2, nv=2, vr=(0.0, 1.0), ur=(0.0, 1.0)):
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    T = np.stack([(u - 0.5) * w, np.full_like(u, y), (v - 0.5) * h], -1)
    B = T - (0, th, 0)
    asm.shell(fr(T), fr(B), uv=np.stack([ur[0] + u * (ur[1] - ur[0]), vr[0] + v * (vr[1] - vr[0])], -1))


def framed(P, S, Fw, w, h, key, r, style=0, cord=True):
    """A print behind glass in a mitred moulded frame, hung from the picture rail on cords (or from a nail on wire)."""
    gen = P["gen"]
    tilt, crook = r.uniform(0.02, 0.04), r.normal(0, 0.013)
    F = Fw.sub(o=(0, HANG_OFF, 0), pitch=-tilt, roll=crook)
    mg = 0.05 if min(w, h) > 0.4 else 0.036
    box(gen, F, -w / 2 - 0.005, w / 2 + 0.005, 0.0, 0.004, -h / 2 - 0.005, h / 2 + 0.005, col=(0.1, 0.07, 0.04), tone=0.9)
    card_img(P[key], F, w - 2 * mg + 0.006, h - 2 * mg + 0.006, 0.0052)
    gen.plate(rrect(w / 2 + 0.004, h / 2 + 0.004, 0.0005, 1), [rrect(w / 2 - mg, h / 2 - mg, 0.0005, 1)[::-1]], F.sub(M=XZY), 0.0056, 0.0072,
              col=(0.5, 0.44, 0.32), tone=0.85)
    box(P["pane"], F, -w / 2 - 0.004, w / 2 + 0.004, 0.0085, 0.0105, -h / 2 - 0.004, h / 2 + 0.004)
    if style == 0:                                              # ebonised ogee with a gilt slip
        prof = [(-0.006, 0.0108), (-0.006, 0.013), (0.0, 0.02), (0.005, 0.0245), (0.012, 0.0225), (0.018, 0.026), (0.026, 0.029), (0.033, 0.025),
                (0.038, 0.014), (0.038, 0.0), (0.008, 0.0), (0.008, 0.0108)]
        mitre_frame(P["piano"], F, w, h, prof, gap=0.0006, tone=r.uniform(0.2, 0.5), wear=0.12)
        mitre_frame(gen, F, w, h, [(-0.0105, 0.0106), (-0.0105, 0.0122), (-0.006, 0.0138), (-0.006, 0.0106)], col=(0.5, 0.34, 0.09), tone=0.42, wear=1.0)
        out = 0.038
    else:                                                       # bird's-eye maple, rounded, with a dark inner bead
        prof = [(-0.005, 0.0108), (-0.005, 0.0135), (-0.001, 0.0165), (0.004, 0.0165), (0.006, 0.02), (0.014, 0.026), (0.026, 0.0275), (0.036, 0.024),
                (0.042, 0.016), (0.043, 0.0), (0.008, 0.0), (0.008, 0.0108)]
        mitre_frame(P["deal"], F, w, h, prof, gap=0.0008, tone=r.uniform(0.5, 0.9), wear=0.0)
        out = 0.043
    zc = float(Fw.o[2])
    ex = w / 2 - 0.04
    eyes = [F((sx * ex, 0.003, h / 2 + out - 0.004)) for sx in (-1, 1)]
    for e in eyes:
        ring(P["brass"], Fr(e + F.vec((0, -0.003, 0.006)), M=np.array([F.vec((0, 0, 1)), F.vec((0, 1, 0)), F.vec((1, 0, 0))])),
             circ(0.0009, 5) + (0.0042, 0.0), seg=12, wear=0.0)
    twine = dict(col=(0.16, 0.12, 0.07), tone=0.95)
    if cord:
        dz = S.PICTURE_RAIL - zc
        jx = r.uniform(-0.02, 0.02)
        hb = Fw((jx, 0.06, dz - 0.035))
        for e in eyes:
            rod(gen, e + F.vec((0, -0.003, 0.008)), hb, 0.0014, seg=6, **twine)
        path = crv([(jx, 0.06, dz - 0.04), (jx, 0.066, dz - 0.012), (jx, 0.064, dz + 0.03), (jx, 0.062, dz + 0.068), (jx, 0.05, dz + 0.086),
                    (jx, 0.032, dz + 0.086), (jx, 0.02, dz + 0.078)], 22)
        sweep(P["brass"], Fw, path, rrect(0.0055, 0.0014, 0.0006, 1), ref=(1.0, 0.0, 0.0), wear=0.0)
    else:
        nz = h / 2 + out + r.uniform(0.07, 0.1)
        nail = Fw((r.uniform(-0.01, 0.01), 0.0, nz))
        tip = nail + Fw.vec((0, HANG_OFF + 0.004, 0.0))
        rod(gen, nail, tip, 0.0016, seg=6, col=(0.06, 0.05, 0.045), tone=0.6, wear=0.9)
        lathe(gen, Fr(tip, M=np.array([Fw.vec((1, 0, 0)), Fw.vec((0, 0, 1)), Fw.vec((0, 1, 0))])), [(0.0005, 0.0), (0.0042, 0.0), (0.0035, 0.0015), (0.0005, 0.002)],
              seg=8, col=(0.06, 0.05, 0.045), tone=0.6, wear=0.9)
        for e in eyes:
            rod(gen, e + F.vec((0, -0.003, 0.008)), tip - Fw.vec((0, 0.003, 0)), 0.0009, seg=5, col=(0.1, 0.09, 0.08), tone=0.5, wear=0.8)


def bill(P, Fw, w, h, key, r, peel=(), tear=0.5, crook=0.0, lift=0.0, rip=None, dx=0.0, dz=0.0):
    """A pasted paper bill with bubbles, peeled corners (cu, cv, size), jagged edges and an optional torn-off corner."""
    nu, nv = 15, 21
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    sd = int(r.integers(0, 9999))
    x, z = (u - 0.5) * w, (v - 0.5) * h
    y = WALL_FACE + 0.0011 + lift + 0.0016 * fbm(u * 3 + sd, v * 4 + sd, sd, 2)
    jag = tear * 0.007
    x = x + np.where(u == 0, 1, np.where(u == 1, -1, 0)) * jag * vnoise(v * 37 + sd, u * 3, sd + 1) ** 2
    z = z + np.where(v == 0, 1, np.where(v == 1, -1, 0)) * jag * vnoise(u * 31 + sd, v * 3, sd + 2) ** 2
    if rip is not None:
        cu, cv, t = rip
        s = np.abs(u - cu) * w + np.abs(v - cv) * h
        k = np.where(s < t, t / np.maximum(s, 1e-6), 1.0)
        k = np.minimum(k, 40.0)
        cx, cz = (cu - 0.5) * w, (cv - 0.5) * h
        far = s < 1e-6
        x, z = cx + (x - cx) * k, cz + (z - cz) * k
        x = np.where(far, cx - np.sign(cu - 0.5) * t * 0.5, x)
        z = np.where(far, cz - np.sign(cv - 0.5) * t * 0.5, z)
        x += 0.004 * (vnoise(z * 90, x * 90, sd) - 0.5) * (s < t * 1.15)
    for (cu, cv, size, kk) in peel:
        s = np.abs(u - cu) * w + np.abs(v - cv) * h
        d = np.clip(size - s, 0, None)
        y = y + kk * d ** 1.7 * 9.0
        x = x - np.sign(cu - 0.5) * d * 0.35
        z = z - np.sign(cv - 0.5) * d * 0.25
    Fb = Fw.sub(o=(dx, 0, dz), roll=crook)
    P[key].sheet(Fb(np.stack([x, y, z], -1)), 0.0005, uv=np.stack([u, v], -1))


def clock(P, S, r):
    owner, wall, a, zc, w, h = S.WALL_ITEMS["wall_clock"]
    Fw = wall_fr(S, wall, a, zc).sub(o=(0, 0.02, 0), roll=0.012)
    wd, gen, brass = P["wood"], P["gen"], P["brass"]
    dz = h / 2 - w / 2                                           # dial centre above the middle of the clock
    Fa = Fw.sub(o=(0, 0, dz), M=XZY)                              # lathe axis out of the wall
    R = w / 2
    lathe(wd, Fa, [(0.0005, 0.0), (0.15, 0.0), (0.15, 0.064), (R, 0.066), (R, 0.08), (R - 0.008, 0.092), (R - 0.024, 0.098), (R - 0.036, 0.092),
                   (R - 0.048, 0.098), (R - 0.06, 0.104), (R - 0.067, 0.099), (R - 0.069, 0.09), (R - 0.069, 0.079), (0.0005, 0.079)], seg=72, tone=0.45, wear=0.15)
    card_img(P["img_dial"], Fw.sub(o=(0, 0, dz)), 2 * (R - 0.066), 2 * (R - 0.066), 0.0797, th=0.0004)
    ring(brass, Fa, np.array([(R - 0.078, 0.0975), (R - 0.066, 0.0975), (R - 0.064, 0.103), (R - 0.068, 0.108), (R - 0.076, 0.1085), (R - 0.08, 0.104)]), seg=72, wear=0.2)
    lathe(P["pane"], Fa, [(0.0005, 0.1035), (R - 0.077, 0.1035), (R - 0.077, 0.1052), (R - 0.11, 0.108), (0.0005, 0.1095)], seg=48)

    def hand(L, wd_, ang, y0):
        o = np.array([(-0.0035, -0.022), (0.0035, -0.022), (0.0028, 0.55 * L), (0.0095 * wd_, 0.7 * L), (0.0, L), (-0.0095 * wd_, 0.7 * L), (-0.0028, 0.55 * L)])
        gen.plate(o, [], Fw.sub(o=(0, 0, dz), roll=ang).sub(M=XZY), y0, y0 + 0.0011, col=(0.012, 0.012, 0.014), tone=0.35)
    hand(0.066, 1.25, math.radians(20), 0.0845)                   # twenty to one
    hand(0.1, 0.8, math.radians(240), 0.0866)
    lathe(brass, Fa, [(0.0005, 0.082), (0.006, 0.082), (0.006, 0.0885), (0.003, 0.0898), (0.0005, 0.09)], seg=12, wear=0.3)
    # the drop trunk with its little glazed door and the pendulum
    zb = -h / 2
    out = np.array([(-0.108, dz - 0.1), (0.108, dz - 0.1), (0.108, zb + 0.07), (0.075, zb + 0.018), (0.0, zb), (-0.075, zb + 0.018), (-0.108, zb + 0.07)])
    inn = np.array([(-0.094, dz - 0.11), (0.094, dz - 0.11), (0.094, zb + 0.076), (0.066, zb + 0.032), (0.0, zb + 0.016), (-0.066, zb + 0.032), (-0.094, zb + 0.076)])
    dw, dh, dzc = 0.125, 0.19, zb + 0.07 + 0.115
    door = np.array([(-dw / 2, dzc - dh / 2), (dw / 2, dzc - dh / 2), (dw / 2, dzc + dh / 2), (-dw / 2, dzc + dh / 2)])
    Fx = Fw.sub(M=XZY)
    wd.plate(out, [], Fx, 0.0, 0.01, grain=(0.0, 1.0), tone=0.3)
    wd.plate(out, [inn[::-1]], Fx, 0.0104, 0.066, grain=(0.0, 1.0), tone=0.45)
    wd.plate(out, [door[::-1]], Fx, 0.0664, 0.078, grain=(0.0, 1.0), tone=0.5, wear=0.2)
    mitre_frame(wd, Fw.sub(o=(0, 0.078, dzc)), dw, dh, [(-0.004, 0.0), (-0.004, 0.005), (0.002, 0.008), (0.01, 0.007), (0.014, 0.003), (0.014, 0.0)], tone=0.6, wear=0.3)
    box(P["pane"], Fw, -dw / 2 - 0.003, dw / 2 + 0.003, 0.0715, 0.0732, dzc - dh / 2 - 0.003, dzc + dh / 2 + 0.003)
    Fp = Fw.sub(o=(0, 0.04, dz - 0.09), roll=0.07)
    box(brass, Fp, -0.0025, 0.0025, -0.0008, 0.0008, -(dz - 0.09 - dzc) - 0.03, 0.0, wear=0.2)
    lathe(brass, Fp.sub(o=(0, 0, -(dz - 0.09 - dzc) - 0.035), M=XZY), [(0.0005, -0.006), (0.03, -0.004), (0.036, 0.0), (0.03, 0.004), (0.0005, 0.006)], seg=28, wear=0.5)
    for sx in (-1, 1):                                            # ears under the dial
        ear = np.array([(0.108, dz - 0.12), (0.108, dz - 0.2), (0.118, dz - 0.19), (0.135, dz - 0.165), (0.165, dz - 0.15), (0.172, dz - 0.135), (0.16, dz - 0.125)]) * (sx, 1)
        wd.plate(ear if sx > 0 else ear[::-1], [], Fx, 0.03, 0.062, tone=0.5)


# ------------------------------------------------------------------------------------------------ pots, glasses and the rest
def _dents(r, n, zr, d=(0.03, 0.07)):
    return [(r.uniform(0, 2 * PI), r.uniform(*zr), r.uniform(*d)) for _ in range(n)]


def _dentmod(dents, wa=0.32, wz=0.022):
    def mod(th, z):
        m = 1.0
        for a, zz, d in dents:
            da = np.abs(np.angle(np.exp(1j * (th - a))))
            m = m - d * np.exp(-(da / wa) ** 2 - ((z - zz) / wz) ** 2)
        return m
    return mod


def pot(P, F, r, quart=False, fill=0.0, foam=False):
    s = 1.2 if quart else 1.0
    h = (0.158 if quart else 0.125) * r.uniform(0.95, 1.05)
    rb, rt = 0.047 * s, 0.0415 * s * r.uniform(0.97, 1.05)
    mod = _dentmod(_dents(r, int(r.integers(1, 4)), (0.02, h * 0.8)))
    prof = [(0.0005, 0.004), (rb - 0.008, 0.004), (rb + 0.002, 0.0), (rb + 0.003, 0.006), (rb - 0.001, 0.012), (rb - 0.003, h * 0.4), (rt, h * 0.88),
            (rt + 0.002, h - 0.003), (rt + 0.002, h), (rt - 0.001, h), (rt - 0.0025, h * 0.88), (rb - 0.0055, h * 0.4), (rb - 0.0035, 0.016),
            (rb - 0.012, 0.011), (0.0005, 0.0105)]
    F = F.sub(yaw=r.uniform(0, 2 * PI))
    w = r.uniform(0.1, 0.55)
    lathe(P["pewter"], F, prof, seg=30, mod=mod, wear=w)
    for zz in (h * 0.3, h * 0.34):                               # turned lines round the body
        ring(P["pewter"], F, circ(0.0007, 5) + (rb - 0.0026 + 0.0004, zz), seg=30, wear=w)
    pts = [(rt + 0.0002, 0, h * 0.85), (rt + 0.02, 0, h * 0.9), (rt + 0.037, 0, h * 0.76), (rt + 0.036, 0, h * 0.48), (rb + 0.014, 0, h * 0.26), (rb - 0.0025, 0, h * 0.2)]
    sweep(P["pewter"], F, crv(pts, 20), rrect(0.0075, 0.0023, 0.001, 2), scale=np.linspace(1.1, 0.8, 20), ref=(0.0, 1.0, 0.0), wear=0.7)
    blob(P["pewter"], F.sub(o=(rt + 0.017, 0, h * 0.925)), 0.008, 0.006, 0.004, seg=8, rings=5, wear=0.8)
    if fill:
        zl = 0.012 + (h - 0.016) * fill
        rin = (rb - 0.0055 + (rt - 0.0025 - rb + 0.0055) * min(1.0, zl / (h * 0.88))) * 0.94
        lathe(P["beer"], F, [(0.0005, 0.011), (rin, 0.011), (rin, zl), (0.0005, zl)], seg=24)
        if foam:
            lathe(P["gen"], F, [(0.0005, zl - 0.001), (rin * 0.99, zl - 0.001), (rin * 0.97, zl + 0.003), (rin * 0.6, zl + 0.0055), (0.0005, zl + 0.006)], seg=24,
                  mod=lambda th, z: 1 - 0.05 * (0.5 + 0.5 * np.cos(5 * th + 1)) * (z > zl), col=(0.6, 0.52, 0.38), tone=0.85)
    return max(rb, rt) + 0.04


def tumbler(P, F, r, kind=0, dregs=True):
    F = F.sub(yaw=r.uniform(0, 2 * PI))
    k = r.uniform(0.94, 1.06)
    if kind == 0:
        prof = np.array([(0.0005, 0.0), (0.029, 0.0), (0.0315, 0.003), (0.0335, 0.05), (0.0375, 0.108), (0.0382, 0.1115), (0.0368, 0.112), (0.0358, 0.108),
                         (0.0312, 0.05), (0.027, 0.021), (0.0005, 0.0185)]) * (k, 1)
        mod = lambda th, z: 1 + 0.035 * np.cos(9 * th) * sm(-z, -0.07, -0.045)
        zb, rin = 0.019, 0.026 * k
    else:
        prof = np.array([(0.0005, 0.0), (0.033, 0.0), (0.0345, 0.003), (0.02, 0.007), (0.0088, 0.014), (0.008, 0.038), (0.014, 0.05), (0.03, 0.07), (0.037, 0.1),
                         (0.0378, 0.134), (0.0362, 0.1345), (0.0348, 0.1), (0.0272, 0.073), (0.012, 0.0565), (0.0005, 0.0545)]) * (k, 1)
        mod = None
        zb, rin = 0.055, 0.011 * k
    lathe(P["glass"], F, prof, seg=36, mod=mod)
    if dregs:
        lathe(P["beer"], F, [(0.0005, zb), (rin, zb), (rin * 1.04, zb + 0.005), (0.0005, zb + 0.005)], seg=20)
        zr = zb + r.uniform(0.02, 0.05)
        rr = float(np.interp(zr, [zb, 0.11], [rin, 0.0352 * k])) - 0.0006
        ring(P["gen"], F, np.array([(rr, zr - 0.002), (rr, zr + 0.002), (rr - 0.0012, zr + 0.0015), (rr - 0.0012, zr - 0.0012)]), seg=24,
             mod=lambda th, z: 1 - 0.006 * (0.5 + 0.5 * np.cos(7 * th)), col=(0.55, 0.47, 0.33), tone=0.85)
    return 0.045


def measure(P, F, r):
    lathe(P["pewter"], F, [(0.0005, 0.002), (0.016, 0.002), (0.02, 0.0), (0.0205, 0.004), (0.0185, 0.008), (0.021, 0.045), (0.0235, 0.052), (0.0235, 0.054),
                           (0.0215, 0.054), (0.0195, 0.045), (0.017, 0.01), (0.0005, 0.008)], seg=24, mod=_dentmod(_dents(r, 1, (0.02, 0.04), (0.03, 0.05))), wear=0.4)
    return 0.03


def pipe(P, F, r, broken=False):
    gen = P["gen"]
    clay = dict(col=(0.6, 0.56, 0.47), tone=0.75)
    F = F.sub(yaw=r.uniform(0, 2 * PI))
    L = r.uniform(0.115, 0.15)
    Ls = L * 0.42 if broken else L
    path = crv([(0.004, 0, 0.0104), (Ls * 0.5, 0, 0.0104 - 0.0075 * Ls / L * 0.5), (Ls, 0, 0.0104 - 0.0075 * Ls / L)], 12)
    sweep(gen, F, path, circ(0.0041, 8), scale=np.linspace(1.0, 1.0 - 0.36 * Ls / L, 12), **clay)
    c, s = math.cos(0.3), math.sin(0.3)
    Fb = Fr(F((0, 0, 0.0104)), M=np.array([F.vec((c, s, 0)), F.vec((0, 0, 1)), F.vec((-s, c, 0))]))
    lathe(gen, Fb, [(0.0005, -0.007), (0.0045, -0.005), (0.0086, 0.006), (0.0103, 0.02), (0.0099, 0.031), (0.0087, 0.031), (0.0083, 0.02), (0.0056, 0.006),
                    (0.0005, 0.003)], seg=16, **clay)
    lathe(gen, Fb, [(0.0005, 0.016), (0.0081, 0.018), (0.0005, 0.021)], seg=10, col=(0.02, 0.016, 0.012), tone=0.95)
    if broken:
        F2 = F.sub(o=(Ls + r.uniform(0.02, 0.04), r.uniform(0.015, 0.035), 0.0), yaw=r.uniform(-0.6, 0.6))
        p2 = crv([(0, 0, 0.0034), (0.03, 0, 0.0031), (0.065, 0, 0.0028)], 8)
        sweep(gen, F2, p2, circ(0.0033, 8), scale=np.linspace(1.0, 0.8, 8), **clay)
    return 0.0


def matchbox(P, F, r, opened=0.35):
    gen = P["gen"]
    F = F.sub(yaw=r.uniform(0, 2 * PI))
    a, b, c, t = 0.0265, 0.018, 0.0165, 0.0007
    lab = (0.42, 0.33, 0.08) if r.random() < 0.6 else (0.1, 0.16, 0.3)
    box(gen, F, -a, a, -b, b, c - t, c, col=lab, tone=0.8)
    box(gen, F, -a, a, -b, b, 0.0, t, col=lab, tone=0.8)
    for sy in (-1, 1):
        box(gen, F, -a, a, sy * b - (t if sy > 0 else 0), sy * b + (t if sy < 0 else 0), t, c - t, col=(0.06, 0.035, 0.025), tone=0.95)
    o = opened * 2 * a
    ty = b - t - 0.0004
    box(gen, F, -a + o, a + o, -ty, ty, t + 0.0003, t + 0.001, col=(0.42, 0.34, 0.2), tone=0.9)
    for sy in (-1, 1):
        box(gen, F, -a + o, a + o, sy * ty - (0.0006 if sy > 0 else 0), sy * ty + (0.0006 if sy < 0 else 0), t + 0.001, c - t - 0.0005, col=(0.42, 0.34, 0.2), tone=0.9)
    for xe in (-a + o, a + o - 0.0006):
        box(gen, F, xe, xe + 0.0006, -ty + 0.0006, ty - 0.0006, t + 0.001, c - t - 0.0005, col=(0.42, 0.34, 0.2), tone=0.9)
    for i in range(7):
        yy = -ty + 0.003 + i * (2 * ty - 0.006) / 6
        match(P, F.sub(o=(a + o - 0.024, yy, t + 0.002 + r.uniform(0, 0.003)), yaw=r.normal(0, 0.05)), r, spent=False, place=False)
    return 0.04


def match(P, F, r, spent=True, place=True):
    gen = P["gen"]
    if place:
        F = F.sub(yaw=r.uniform(0, 2 * PI))
    L = 0.044
    if spent:
        cut = r.uniform(0.35, 0.75) * L
        box(gen, F, -L / 2, -L / 2 + cut, -0.0011, 0.0011, 0.0, 0.0022, col=(0.5, 0.42, 0.26), tone=0.9)
        path = crv([(-L / 2 + cut, 0, 0.0011), ((cut - 0.003) / 2, 0.0015, 0.002), (L / 2 - 0.003, 0.004, 0.0035)], 6)
        sweep(gen, F, path, circ(0.001, 4), scale=np.linspace(1.0, 0.6, 6), col=(0.015, 0.012, 0.01), tone=0.95)
    else:
        box(gen, F, -L / 2, L / 2, -0.0011, 0.0011, 0.0, 0.0022, col=(0.52, 0.44, 0.28), tone=0.9)
        blob(gen, F.sub(o=(L / 2, 0, 0.0011)), 0.0028, 0.0018, 0.0018, seg=6, rings=5, col=(0.2, 0.03, 0.02), tone=0.7)


PIPS = {0: [], 1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)], 4: [(-1, -1), (-1, 1), (1, -1), (1, 1)],
        5: [(-1, -1), (-1, 1), (0, 0), (1, -1), (1, 1)], 6: [(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1)]}


def domino(P, F, a, b, r, up=True, stand=False):
    """An old English domino: an ebony back and a bone face, both with rounded corners and a stepped, worn arris; the pips are drilled through the bone and
    show the ebony below; a brass pin through the middle, its slot a hair of black across the face."""
    gen = P["gen"]
    L, W, T = 0.024, 0.012, 0.0085
    if stand:
        F = F.sub(o=(0, 0, W), pitch=PI / 2 + r.normal(0, 0.02)).sub(o=(0, 0, -T / 2))
    elif not up:
        F = F.sub(o=(0, 0, T), roll=PI)
    tb = T * 0.52
    ebony = (0.012 + r.uniform(0, 0.006), 0.011, 0.010)
    bone = tuple(np.array([0.62, 0.56, 0.4]) * r.uniform(0.82, 1.06) * np.array([1.0, 0.99, 0.93]))
    rd = 0.0024
    gen.plate(rrect(L, W, rd, 3), [], F, 0.0, tb, col=ebony, tone=0.3)
    gen.plate(rrect(L - 0.0005, W - 0.0005, rd, 3), [], F, tb, tb + 0.0004, col=ebony, tone=0.3)
    holes = []
    for sgn, n in ((-1, a), (1, b)):
        for (i, j) in PIPS[n]:
            holes.append(circ(0.0016, 10) + np.array([sgn * L / 2 + i * 0.0062, j * 0.0064]))
    gen.plate(rrect(L - 0.0003, W - 0.0003, rd, 3), holes, F, tb + 0.0004, T - 0.0005, col=bone, tone=0.42)
    gen.plate(rrect(L - 0.0011, W - 0.0011, rd, 3), holes, F, T - 0.0005, T, col=tuple(np.array(bone) * 1.04), tone=0.36)
    box(gen, F, -0.0005, 0.0005, -W * 0.82, W * 0.82, T - 0.0002, T + 0.00007, col=(0.02, 0.018, 0.015), tone=0.6)
    lathe(gen, F, [(0.0005, T - 0.0005), (0.0019, T - 0.0005), (0.0019, T - 0.0001), (0.0013, T + 0.0006), (0.0005, T + 0.0008)], seg=10, col=(0.5, 0.36, 0.12), tone=0.3, wear=1.0)


def dominoes(P, F, r):
    """A game in progress: a chain of matched tiles with a turn, two hands standing, a boneyard face down."""
    tiles = [(a, b) for a in range(7) for b in range(a, 7)]
    r.shuffle(tiles)
    chain, end = [tiles.pop()], None
    end = chain[0][1]
    for _ in range(7):
        k = next((i for i, t in enumerate(tiles) if end in t), None)
        if k is None:
            break
        t = tiles.pop(k)
        t = t if t[0] == end else (t[1], t[0])
        chain.append(t)
        end = t[1]
    x, y, ang, prev = -0.14, -0.03, 0.0, False
    for i, (a, b) in enumerate(chain):
        if i == 5:                                               # the chain turns a corner
            x, y, ang = x - 0.012, y + (0.025 if prev else 0.013), PI / 2
        c, s = math.cos(ang), math.sin(ang)
        double = a == b
        half, step = (0.012, 0.0255) if double else (0.024, 0.0495)
        domino(P, F.sub(o=(x + c * half + r.normal(0, 0.0006), y + s * half + r.normal(0, 0.0006), 0), yaw=ang + (PI / 2 if double else 0) + r.normal(0, 0.02)), a, b, r)
        x, y, prev = x + c * step, y + s * step, double
    for (cx, cy, ang) in ((-0.03, -0.25, 0.1), (0.2, 0.17, 2.2)):
        for i in range(4):
            if tiles:
                a, b = tiles.pop()
                c, s = math.cos(ang), math.sin(ang)
                domino(P, F.sub(o=(cx + c * (i - 1.5) * 0.053, cy + s * (i - 1.5) * 0.053, 0), yaw=ang + r.normal(0, 0.06)), a, b, r, stand=True)
    for i in range(min(6, len(tiles))):
        a, b = tiles.pop()
        domino(P, F.sub(o=(-0.235 + (i % 2) * 0.06 + r.normal(0, 0.003), 0.07 + (i // 2) * 0.042 + r.normal(0, 0.002), 0), yaw=r.normal(0, 0.25)), a, b, r, up=False)


def card(P, F, r, face=None, back=(0.3, 0.04, 0.035)):
    gen = P["gen"]
    gen.plate(rrect(0.0285, 0.0445, 0.004, 2), [], F, 0.0, 0.00035, col=(0.6, 0.56, 0.45), tone=0.5)
    if face is None:
        gen.plate(rrect(0.0255, 0.0415, 0.003, 2), [], F, 0.00035, 0.00041, col=back, tone=0.55)
    else:
        n, red = face
        colr = (0.45, 0.03, 0.03) if red else (0.015, 0.015, 0.018)
        cols = [-0.012, 0.012] if n > 3 else [0.0]
        rows = (n + 1) // 2 if n > 3 else n
        k = 0
        for cx in cols:
            for j in range(rows):
                if k >= n:
                    break
                cy = (j - (rows - 1) / 2) * (0.06 / max(rows - 1, 1))
                gen.plate(np.array([(0.0045, 0), (0, 0.006), (-0.0045, 0), (0, -0.006)]) + (cx, cy), [], F, 0.00035, 0.0004, col=colr, tone=0.6)
                k += 1


def cards(P, F, r):
    """A hand of crib: a pack, a cut card, two fanned hands and a few played face up."""
    Fp = F.sub(o=(0.1, -0.09, 0), yaw=0.4)
    box(P["gen"], Fp, -0.0285, 0.0285, -0.0445, 0.0445, 0.0, 0.011, col=(0.55, 0.51, 0.41), tone=0.6)
    card(P, Fp.sub(o=(0.002, 0.001, 0.011), yaw=0.06), r)
    for (cx, cy, ang, up) in ((-0.17, -0.17, 0.5, False), (0.16, 0.2, 2.6, False)):
        for i in range(4):
            card(P, F.sub(o=(cx, cy, 0.0004 * i + 0.0001), yaw=ang + (i - 1.5) * 0.24).sub(o=(0, 0.03, 0)), r)
    for i in range(4):
        card(P, F.sub(o=(-0.02 + i * 0.022 + r.normal(0, 0.003), 0.03 + r.normal(0, 0.004), 0.0004 * i + 0.0001), yaw=r.normal(0, 0.15)), r,
             face=(int(r.integers(2, 10)), bool(r.integers(0, 2))))


def cribbage(P, F, r):
    F = F.sub(yaw=r.uniform(0, PI))
    box(P["deal"], F, -0.13, 0.13, -0.036, 0.036, 0.0, 0.015, tone=0.8, wear=0.5)
    for row, y in enumerate((-0.026, -0.018, 0.018, 0.026)):
        for i in range(30):
            x = -0.116 + i * 0.0078 + (i // 5) * 0.0012
            lathe(P["gen"], F.sub(o=(x, y, 0)), [(0.0005, 0.0147), (0.0012, 0.0147), (0.0012, 0.01506), (0.0005, 0.01506)], seg=6, col=(0.01, 0.008, 0.006), tone=0.9)
    for (i, row, c) in ((7, 0, (0.5, 0.05, 0.04)), (12, 1, (0.5, 0.05, 0.04)), (19, 2, (0.55, 0.5, 0.36)), (22, 3, (0.55, 0.5, 0.36))):
        x, y = -0.116 + i * 0.0078 + (i // 5) * 0.0012, (-0.026, -0.018, 0.018, 0.026)[row]
        lathe(P["gen"], F.sub(o=(x, y, 0.0135), pitch=r.normal(0, 0.06)), [(0.0005, 0.0), (0.0011, 0.0), (0.0013, 0.012), (0.0022, 0.016), (0.0012, 0.02), (0.0005, 0.0205)], seg=8, col=c, tone=0.4)
    return 0.14


def newspaper(P, F, r, key, w=0.3, h=0.2, th=0.004, vr=(0.5, 1.0), ur=(0.0, 1.0), lift=0.02):
    nu, nv = 17, 13
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    sd = int(r.integers(0, 999))
    z = th + 0.006 * fbm(u * 2.5 + sd, v * 2.5, sd, 2) * th / 0.004 + lift * np.clip(u + v - 1.55, 0, None) ** 1.5
    edge = np.minimum(np.minimum(u, 1 - u) * w, np.minimum(v, 1 - v) * h)
    z = z - 0.8 * th * (1 - sm(edge, 0.0, 0.02))
    T = np.stack([(u - 0.5) * w, (v - 0.5) * h, z], -1)
    B = np.stack([(u - 0.5) * w * 0.995, (v - 0.5) * h * 0.995, np.full_like(z, 0.0003)], -1)
    P[key].shell(F(T), F(B), uv=np.stack([ur[0] + u * (ur[1] - ur[0]), vr[0] + v * (vr[1] - vr[0])], -1))


def bottle_candle(P, F, r):
    lathe(P["bottle"], F, [(0.0005, 0.004), (0.02, 0.006), (0.034, 0.0), (0.037, 0.008), (0.037, 0.15), (0.031, 0.188), (0.016, 0.218), (0.0128, 0.265), (0.0152, 0.272),
                           (0.0152, 0.284), (0.0098, 0.284), (0.0098, 0.225), (0.027, 0.185), (0.0335, 0.15), (0.0335, 0.014), (0.02, 0.012), (0.0005, 0.011)], seg=28)
    Fc = F.sub(o=(0, 0, 0.262))
    candle(P, Fc, r, 0.0094, r.uniform(0.035, 0.06), runs=0, lean=0.05)
    wax = dict(col=(0.42, 0.37, 0.25), tone=0.45)
    lathe(P["gen"], F, [(0.0096, 0.279), (0.0165, 0.279), (0.0172, 0.285), (0.014, 0.291), (0.0096, 0.292)], seg=18,
          mod=lambda th, z: 1 + 0.07 * np.cos(3 * th + 1) + 0.04 * np.cos(7 * th), **wax)
    for i in range(6):
        a = r.uniform(0, 2 * PI)
        ln = r.uniform(0.03, 0.11)
        zs = np.linspace(0.284, 0.284 - ln, 9)
        rr = np.interp(zs, [0.15, 0.188, 0.218, 0.265, 0.284], [0.037, 0.031, 0.016, 0.0128, 0.0152]) + 0.0012
        sweep(P["gen"], F, np.column_stack([rr * math.cos(a), rr * math.sin(a), zs]), circ(0.0024, 6), scale=np.linspace(0.8, 1.5, 9), **wax)
    return 0.05


def plate_food(P, F, r):
    gen = P["gen"]
    lathe(gen, F, [(0.0005, 0.0), (0.05, 0.0), (0.056, 0.003), (0.09, 0.0135), (0.097, 0.0152), (0.0965, 0.0172), (0.089, 0.016), (0.055, 0.0062), (0.0005, 0.0052)],
          seg=40, col=(0.56, 0.54, 0.47), tone=0.18)
    ring(gen, F, np.array([(0.083, 0.0139), (0.087, 0.0152), (0.087, 0.01545), (0.083, 0.0142)]), seg=40, col=(0.05, 0.09, 0.25), tone=0.2)
    blob(gen, F.sub(o=(0.012, -0.015, 0.011), yaw=0.7), 0.036, 0.016, 0.009, seed=3, rough=0.25, col=(0.3, 0.17, 0.07), tone=0.9)
    blob(gen, F.sub(o=(0.02, -0.01, 0.014), yaw=0.7), 0.026, 0.01, 0.007, seed=5, rough=0.2, col=(0.52, 0.42, 0.26), tone=0.95)
    for i in range(10):
        a, d = r.uniform(0, 2 * PI), r.uniform(0.0, 0.05)
        blob(gen, F.sub(o=(d * math.cos(a), d * math.sin(a), 0.0065)), 0.002, 0.0015, 0.0012, seg=5, rings=4, col=(0.4, 0.28, 0.14), tone=0.9)
    for i in range(4):                                           # bits of pickled-egg shell
        a = r.uniform(0, 2 * PI)
        u, v = np.meshgrid(np.linspace(-1, 1, 6), np.linspace(-1, 1, 6), indexing="ij")
        k = r.uniform(0.25, 0.6)
        d = np.stack([u * k * (1 + 0.2 * vnoise(v * 3 + i, u * 2, i)), v * k * (1 + 0.2 * vnoise(u * 3 + i, v * 2, i + 5)), np.ones_like(u)], -1)
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        R = 0.021
        Fe = F.sub(o=(-0.03 + 0.012 * i + r.normal(0, 0.004), 0.025 + r.normal(0, 0.008), 0.0062 + R * 0.25), yaw=a, pitch=PI + r.normal(0, 0.5))
        gen.shell(Fe(d * R - (0, 0, R)), Fe(d * (R - 0.0005) - (0, 0, R)), col=(0.6, 0.5, 0.4), tone=0.5)
    return 0.1


def glove(P, F, r):
    F = F.sub(yaw=r.uniform(0, 2 * PI))
    kid = dict(col=(0.05, 0.03, 0.022))
    cl = P["cloth"]
    blob(cl, F.sub(o=(0, 0, 0.0065)), 0.045, 0.036, 0.0065, seed=4, rough=0.08, seg=16, rings=7, **kid)
    lathe(cl, F.sub(o=(-0.04, 0, 0.006), M=((0, 0, 1), (0, 1, 0), (-1, 0, 0))), [(0.027, 0.0), (0.031, 0.02), (0.034, 0.05), (0.033, 0.052), (0.03, 0.05)], seg=14, sx=0.22, **kid)
    for i, (y, ln, a) in enumerate(((-0.026, 0.058, -0.07), (-0.009, 0.068, -0.02), (0.008, 0.072, 0.03), (0.025, 0.06, 0.1))):
        c, s = math.cos(a), math.sin(a)
        droop = r.uniform(-0.2, 0.25)
        pts = [(0.03, y, 0.006), (0.03 + ln * 0.5 * c, y + ln * 0.5 * s, 0.0055), (0.03 + ln * c + droop * 0.01, y + ln * s + droop * 0.02, 0.004)]
        sweep(cl, F, crv(pts, 8), circ(0.0085, 8, 0.0042), scale=np.linspace(1.0, 0.75, 8), ref=(0.0, 1.0, 0.0), **kid)
    pts = [(0.0, 0.03, 0.006), (0.02, 0.05, 0.0055), (0.045, 0.058, 0.0045)]
    sweep(cl, F, crv(pts, 7), circ(0.0095, 8, 0.0045), scale=np.linspace(1.0, 0.75, 7), ref=(1.0, 0.0, 0.0), **kid)
    return 0.1


def coin(P, F, r, kind=0):
    rad, colr = ((0.0155, (0.3, 0.17, 0.07)), (0.0101, (0.3, 0.18, 0.08)), (0.008, (0.55, 0.55, 0.52)))[kind]
    lathe(P["gen"], F.sub(pitch=r.normal(0, 0.01)), [(0.0005, 0.0), (rad, 0.0), (rad, 0.0017), (rad - 0.0012, 0.0017), (rad - 0.0016, 0.0013), (0.0005, 0.0014)], seg=20,
          col=colr, tone=0.45, wear=1.0)
    return rad


def pouch(P, F, r):
    F = F.sub(yaw=r.uniform(0, 2 * PI))
    cl = P["cloth"]
    blob(cl, F.sub(o=(0, 0, 0.014)), 0.05, 0.036, 0.016, seed=9, rough=0.16, seg=18, rings=9, flat=0.25, col=(0.1, 0.055, 0.03))
    lathe(cl, F.sub(o=(0.046, 0, 0.014), M=((0, 0, -1), (0, 1, 0), (1, 0, 0))), [(0.008, -0.004), (0.0065, 0.006), (0.011, 0.016), (0.014, 0.02), (0.012, 0.02), (0.007, 0.012)],
          seg=12, mod=lambda th, z: 1 + 0.15 * np.cos(6 * th), col=(0.1, 0.055, 0.03))
    pts = [(0.052, 0.008, 0.016), (0.07, 0.02, 0.004), (0.09, 0.005, 0.0015), (0.075, -0.02, 0.0015), (0.052, -0.008, 0.014)]
    sweep(P["gen"], F, crv(pts, 16), circ(0.0009, 5), col=(0.25, 0.2, 0.12), tone=0.95)
    return 0.07


def spill(P, F, r, rad=0.07):
    sd = float(r.uniform(0, 50))
    lathe(P["water"], F, [(0.0005, 0.0001), (rad, 0.0001), (rad * 0.97, 0.0005), (rad * 0.6, 0.0008), (0.0005, 0.0009)], seg=72,
          mod=lambda th, z: 0.8 + 0.4 * fbm(np.cos(th) * 0.8 + sd, np.sin(th) * 0.8 + sd, 3, 2))


# ------------------------------------------------------------------------------------------------ the coat stand
def coat_stand(P, S, r):
    x, y = S.COAT_STAND
    F = Fr((x, y, 0.0), yaw=0.35)
    wood, brass = P["wood"], P["brass"]
    post = turning([(0.1, 0.03), (0.16, 0.037), (0.24, 0.028), (0.34, 0.024), (0.5, 0.03), (0.62, 0.024), (0.8, 0.021), (1.2, 0.019), (1.6, 0.0175), (1.78, 0.0165),
                    (1.86, 0.017)], beads=[(0.2, 0.008, 0.008), (0.56, 0.007, 0.006), (0.66, 0.005, 0.005), (1.64, 0.006, 0.006), (1.81, 0.005, 0.006)], n=80)
    lathe(wood, F, post, seg=20, tone=0.4)
    lathe(wood, F, [(0.012, 1.858), (0.02, 1.872), (0.0245, 1.893), (0.021, 1.914), (0.011, 1.928), (0.0005, 1.932)], seg=18, tone=0.5)
    lathe(wood, F, [(0.0005, 0.07), (0.03, 0.075), (0.046, 0.1), (0.05, 0.16), (0.04, 0.2), (0.03, 0.21)], seg=20, tone=0.4)
    for i in range(4):
        a = i * PI / 2 + PI / 4
        c, s = math.cos(a), math.sin(a)
        rz = crv([(0.03, 0.15), (0.075, 0.2), (0.14, 0.165), (0.2, 0.07), (0.235, 0.014)], 18)
        path = np.column_stack([rz[:, 0] * c, rz[:, 0] * s, rz[:, 1]])
        sweep(wood, F, path, rrect(0.012, 0.02, 0.007), scale=np.linspace(1.0, 0.72, 18), ref=(-s, c, 0.0), tone=r.uniform(0.3, 0.6))
        blob(wood, F.sub(o=(0.24 * c, 0.24 * s, 0.0075)), 0.02, 0.02, 0.0115, seg=12, rings=7, tone=0.4)
    lathe(P["iron"], F, [(0.0005, 0.03), (0.165, 0.03), (0.178, 0.036), (0.184, 0.06), (0.187, 0.062), (0.186, 0.065), (0.18, 0.064), (0.173, 0.04), (0.16, 0.036),
                         (0.0005, 0.036)], seg=40, mod=_dentmod([(1.0, 0.05, 0.05), (4.0, 0.05, 0.03)], 0.2, 0.03), tone=0.2, wear=0.6)
    lathe(P["water"], F, [(0.05, 0.0362), (0.15, 0.0362), (0.148, 0.0375), (0.05, 0.038)], seg=30)
    hooks = []
    for i in range(4):
        a = i * PI / 2 + PI / 4
        Fh = F.sub(yaw=a)
        pts = [(0.012, 0, 1.7), (0.05, 0, 1.69), (0.098, 0, 1.698), (0.123, 0, 1.72), (0.124, 0, 1.75)]
        sweep(brass, Fh, crv(pts, 16), circ(0.0048, 8), wear=0.3)
        blob(brass, Fh.sub(o=(0.124, 0, 1.755)), 0.008, 0.008, 0.008, seg=10, rings=7, wear=0.5)
        pts = [(0.012, 0, 1.69), (0.04, 0, 1.655), (0.07, 0, 1.645), (0.085, 0, 1.662)]
        sweep(brass, Fh, crv(pts, 12), circ(0.0042, 8), wear=0.2)
        lathe(brass, Fh.sub(o=(0.0165, 0, 1.69), M=((0, 1, 0), (0, 0, 1), (1, 0, 0))), [(0.0005, 0.0), (0.016, 0.0), (0.015, 0.003), (0.0005, 0.004)], seg=12, sy=1.6, wear=0.1)
        hooks.append((Fh((0.124, 0, 1.742)), Fh.vec((1, 0, 0))))
    Fu = F                                                       # the umbrella ring, on the line between two hooks
    ring(brass, Fu.sub(o=(0.115, 0, 0.72)), circ(0.0035, 6) + (0.075, 0.0), seg=28, wear=0.3)
    rod(brass, Fu((0.018, 0, 0.72)), Fu((0.042, 0, 0.72)), 0.004, wear=0.2)
    # the umbrella: ferrule in the tray, leaning in the ring
    p0, p1 = Fu((0.118, 0.012, 0.04)), Fu((0.17, -0.03, 0.93))
    fu, L = along(p0, p1)
    lathe(P["gen"], fu, [(0.003, 0.0), (0.0045, 0.05), (0.006, 0.055)], seg=8, col=(0.3, 0.3, 0.3), tone=0.4, wear=1.0)
    zz = np.linspace(0.05, 0.66, 30)
    rr = hermite([(0.05, 0.008), (0.15, 0.015), (0.42, 0.026), (0.58, 0.024), (0.66, 0.012)], zz)
    lathe(P["cloth"], fu, np.column_stack([rr, zz]), seg=32, mod=lambda th, z: 1 + 0.13 * np.cos(8 * th + 16 * z) + 0.05 * np.cos(3 * th - 9 * z), col=(0.012, 0.012, 0.014))
    lathe(P["cloth"], fu, [(0.026, 0.5), (0.0275, 0.505), (0.0275, 0.515), (0.026, 0.52)], seg=24, col=(0.012, 0.012, 0.014))
    hp = [(0, 0, 0.64), (0, 0, 0.8), (0, 0, 0.86), (0.012, 0, 0.895), (0.04, 0, 0.905), (0.065, 0, 0.885), (0.07, 0, 0.85)]
    sweep(wood, fu, crv(hp, 24), circ(0.0085, 8), tone=0.7, wear=0.6)
    return F, hooks, (p0, p1)


def bowler(P, F, r):
    felt = dict(col=(0.012, 0.012, 0.013))
    prof = [(0.0005, 0.1315), (0.03, 0.1305), (0.063, 0.1225), (0.087, 0.103), (0.0955, 0.07), (0.0935, 0.02), (0.0955, 0.002), (0.11, -0.0015), (0.145, 0.004),
            (0.151, 0.0075), (0.1495, 0.012), (0.1455, 0.0105), (0.11, 0.0012), (0.099, 0.0035), (0.0985, 0.02), (0.1005, 0.07), (0.092, 0.106), (0.066, 0.1255),
            (0.03, 0.1335), (0.0005, 0.1345)]
    lathe(P["cloth"], F, prof, seg=44, sy=0.87, mod=_dentmod([(2.0, 0.1, 0.05)], 0.4, 0.03), **felt)
    lathe(P["cloth"], F, [(0.1, 0.004), (0.1012, 0.004), (0.1026, 0.03), (0.1012, 0.03)], seg=44, sy=0.87, col=(0.03, 0.028, 0.028))


def cloth_cap(P, F, r):
    tw = dict(col=(0.03, 0.026, 0.021))
    ph = np.linspace(-PI / 2 + 0.06, PI / 2 - 0.06, 10)
    prof = np.column_stack([np.cos(ph) * 0.108, 0.02 + np.maximum(np.sin(ph), -0.55) * 0.02])
    lathe(P["cloth"], F, prof, seg=32, sy=1.1, mod=lambda th, z: 1 + 0.025 * np.cos(8 * th) + 0.05 * np.cos(2 * th + 1), **tw)
    blob(P["cloth"], F.sub(o=(0, 0, 0.04)), 0.009, 0.009, 0.004, seg=8, rings=5, **tw)
    th = np.linspace(-1.15, 1.15, 12)
    o = np.array([(0.095 * np.sin(t), 0.09 + 0.06 * np.cos(t) * (1 if abs(t) < 1.1 else 0.3)) for t in th] + [(0.08 * np.sin(t), 0.075 * np.cos(t) + 0.02) for t in th[::-1]])
    P["cloth"].plate(o, [], F.sub(o=(0, 0, 0.004), pitch=0.12), 0.0, 0.004, col=(0.022, 0.019, 0.016))


# ------------------------------------------------------------------------------------------------ the coats: modelled, not simulated
# A cloth solver dropped three coats 17 cm apart on four hooks and gave melted, interpenetrating blobs. These coats are built
# directly: a torso (a superellipse tube, open down the front, with vertical folds that fall from the collar), two hanging
# sleeves, turned-back lapels, a collar, flap pockets and horn buttons, each a thin closed shell. Two coats hang on the two
# opposite hooks facing the door, the shawl on the hook beside them, and every piece is placed so that none can touch another.
COAT_T = 0.0046          # heavy melton: the thickness of every coat panel


def _sgn_pow(x, p):
    return np.sign(x) * np.abs(x) ** p


class _CoatShape:
    """One overcoat in its own frame: x out of the stand (the front), y to the wearer's left along the hook's tangent, z up; origin at the hook tip."""

    N = 2.5                                                      # squareness of the hanging torso's section

    def __init__(self, L, rng, double=False, flare=0.0, wide=1.0):
        self.L, self.double, self.rng = L, double, rng
        self.wide = wide
        self.ph = rng.uniform(0, 2 * PI, 8)
        self.fq = np.array([4.0, 6.5, 9.0, 13.0]) + rng.uniform(-0.4, 0.4, 4)
        self.am = np.array([0.022, 0.015, 0.007, 0.0025]) * (1.0 + flare)
        self.tw = rng.uniform(0.07, 0.13) * rng.choice([-1.0, 1.0])               # the hang twists a little on the hook
        self.dr = rng.uniform(0.4, 1.3, 4)

    # ---- the section at a depth d (metres below the collar)
    def a(self, d):
        return hermite([(0.0, 0.076), (0.03, 0.112), (0.07, 0.165), (0.115, 0.2), (0.16, 0.205), (0.45, 0.205), (0.8, 0.225), (1.2, 0.255)], np.asarray(d, np.float64)) * self.wide

    def b(self, d):
        return hermite([(0.0, 0.027), (0.05, 0.036), (0.14, 0.046), (0.5, 0.05), (1.2, 0.06)], np.asarray(d, np.float64))

    def back(self, d):
        return hermite([(0.0, 0.02), (0.1, 0.024), (0.5, 0.036), (1.2, 0.05)], np.asarray(d, np.float64))

    def gap(self, d):                                            # half the opening down the front, in y
        return hermite([(0.0, 0.034), (0.1, 0.013), (0.22, 0.014), (0.55, 0.04), (1.2, 0.085)], np.asarray(d, np.float64))

    def fold(self, psi, d, nk=4):
        """Radial displacement: folds that hang down from the shoulders, deeper and more open towards the hem."""
        env = 0.12 + 0.88 * sm(d, 0.06, 0.5)
        x = psi / (2 * PI)
        f = 0.0
        for k in range(nk):
            f = f + self.am[k] * np.sin(2 * PI * self.fq[k] * x * (1.0 + 0.3 * d) + self.ph[k] + self.dr[k] * d)
        f = f + 0.45 * f * np.abs(f) / 0.02                      # round the ridges, sharpen the valleys
        mask = 0.25 + 0.75 * np.abs(np.cos(psi)) ** 0.8          # quiet at the side seams, where the sleeves hang
        return f * env * mask

    def psig(self, d):
        return np.arcsin(np.clip((self.gap(d) / self.a(d)) ** (self.N / 2), 0.0, 1.0))

    def surf(self, psi, d, off=0.0):
        """Local point and outward normal at section angle psi (0 = the middle of the front) and depth d."""
        a, b, c0 = self.a(d), self.b(d), self.back(d)
        c = c0 + b
        n = self.N
        sp, cp = np.sin(psi), np.cos(psi)
        t = a * _sgn_pow(sp, 2.0 / n)
        e = c + b * _sgn_pow(cp, 2.0 / n)
        gt = n * np.abs(t / a) ** (n - 1) * np.sign(t) / a
        ge = n * np.abs((e - c) / b) ** (n - 1) * np.sign(e - c) / b
        g = np.sqrt(gt ** 2 + ge ** 2) + 1e-9
        nx, ny = ge / g, gt / g
        fo = self.fold(psi, d) + off
        e = e + nx * fo
        t = t + ny * fo
        tau = self.tw * sm(d, 0.04, 1.0)                         # twist about the hook as it hangs
        ct, st = np.cos(tau), np.sin(tau)
        dx = e - c
        e, t = c + dx * ct - t * st, dx * st + t * ct
        nx, ny = nx * ct - ny * st, nx * st + ny * ct
        return np.stack([e, t, -(0.012 + d) + 0 * e], -1), np.stack([nx, ny, 0 * nx], -1)

    def hem(self, psi, s):
        """Depth for a row fraction s: the hem lifts a little where a fold gathers it."""
        w = 1.0 + 0.012 * np.sin(psi * 2.0 + self.ph[5]) - 0.03 * np.clip(self.fold(psi, self.L, 1) / 0.022, -1.0, 1.0)
        return s * self.L * w


def _grid_normals(T, flip=False):
    du = np.gradient(T, axis=0)
    dv = np.gradient(T, axis=1)
    n = np.cross(du, dv)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
    return -n if flip else n


def _coat_pieces(P, key, cs, Fc, sleeve_L, buttons, flapside=(1, -1)):
    """Torso, sleeves, lapels, collar, pockets and buttons of one coat. Fc: the frame (local x, y, z -> world)."""
    nu, nv = 150, 104
    # --- torso: rows i round the section from the left front edge to the right front edge, columns j down
    u = np.linspace(0.0, 1.0, nu)[:, None] * np.ones((1, nv))
    s = np.ones((nu, 1)) * np.linspace(0.0, 1.0, nv)[None, :] ** 1.0
    d0 = np.ones((nu, 1)) * (np.linspace(0.0, 1.0, nv)[None, :] * cs.L)
    pg = cs.psig(d0)
    psi = pg + (2 * PI - 2 * pg) * u
    d = cs.hem(psi, s)
    d = np.where(s < 0.02, d0, d)
    pos, nrm = cs.surf(psi, d)
    hemb = 0.0026 * sm(s, 0.96, 0.995)
    ed = 0.004 * (sm(u, 0.04, 0.0) + sm(u, 0.96, 1.0))           # the rolled front edges
    pos = pos + nrm * (hemb + ed)[..., None]
    Tw = Fc(pos)
    nw = Fc.vec(nrm)
    P[key].shell(Tw, Tw - nw * COAT_T, wear=0.0, tone=0.5)
    out = {"torso": (psi, d, pg)}
    ph = cs.rng.uniform(0, 6, 3)

    # --- sleeves
    for sg in (1, -1):
        m, ns = 52, 22
        Ls = sleeve_L
        dsh = 0.055
        rings = []
        for j in range(m + 1):
            f = j / m
            dj = dsh + f * Ls
            r0 = (0.054 - 0.012 * f) * (0.62 + 0.38 * sm(f, 0.0, 0.22))
            at = float(cs.a(dj))
            tc = at - 0.04 * (1 - sm(f, 0.0, 0.2)) + r0 * 0.96 * sm(f, 0.0, 0.32) + 0.017 * sm(f, 0.08, 0.4)
            ec = float(cs.back(dj) + cs.b(dj)) + 0.018 * sm(f, 0.0, 0.3) + (0.046 if sg > 0 else 0.02) * np.sin(PI * f) ** 1.4
            if j >= m - 2:
                r0 += 0.0028
            th = np.arange(ns) * 2 * PI / ns
            rr = r0 * (1 + 0.1 * np.sin(3 * th + ph[1 + (sg > 0)] + 4 * f) + 0.06 * np.sin(5 * th + ph[0] - 7 * f)
                       + 0.075 * np.sin(2 * PI * 7.5 * f + ph[2]) * sm(f, 0.3, 0.5) * (1 - sm(f, 0.65, 0.85)) * (0.4 + 0.6 * np.cos(th - 0.3))
                       + 0.035 * np.sin(2 * PI * 17.0 * f + 2 * th + ph[0]) * sm(f, 0.15, 0.6))
            pts = np.stack([ec + 0.92 * rr * np.cos(th), sg * (tc + rr * np.sin(th)), np.full(ns, -(0.012 + dj))], -1)
            rings.append(pts)
        P[key].tube(Fc(np.array(rings)), wear=0.0, tone=0.5)
        if buttons:                                              # two small buttons on the cuff
            dj = dsh + Ls - 0.045
            f = (dj - dsh) / Ls
            r0 = (0.054 - 0.012 * f)
            ec = float(cs.back(dj) + cs.b(dj)) + 0.018 + 0.034 * np.sin(PI * f) ** 1.4
            tc = float(cs.a(dj)) + r0 * 0.96 + 0.017
            for k in (0, 1):
                dk = dj - k * 0.026
                p0 = Fc(np.array([ec + 0.92 * r0 * 0.96, sg * (tc + r0 * 0.28), -(0.012 + dk)]))
                p1 = Fc(np.array([ec + 0.92 * r0 * 0.96 + 0.012, sg * (tc + r0 * 0.28 + 0.0), -(0.012 + dk)]))
                fb, _ = along(p0, p1)
                lathe(P["gen"], fb, [(0.0005, 0.0), (0.0065, 0.0), (0.007, 0.0012), (0.0055, 0.0022), (0.0005, 0.0018)], seg=10, col=(0.03, 0.022, 0.015), tone=0.35)

    # --- lapels: the front edge turned back over the chest, a plate lying 3 mm proud of the panel
    for sg in (1, -1):
        nv_, nu_ = 22, 7
        dd = np.linspace(0.028, 0.355, nv_)
        wl = hermite([(0.028, 0.026), (0.07, 0.058), (0.12, 0.088), (0.18, 0.094), (0.24, 0.082), (0.3, 0.05), (0.355, 0.0)], dd)
        vv = np.linspace(0.0, 1.0, nu_)
        D = np.ones((nu_, 1)) * dd[None, :]
        tt = cs.gap(D) + 0.0016 + vv[:, None] * wl[None, :]
        aa = cs.a(D)
        psi_l = np.arcsin(np.clip((tt / aa) ** (cs.N / 2), 0.0, 1.0))
        if sg < 0:
            psi_l = 2 * PI - psi_l
        pos, nrm = cs.surf(psi_l, D)
        lift = 0.0045 * sm(vv, 0.35, 1.0)[:, None] * sm(D, 0.05, 0.2)
        top = pos + nrm * (0.0072 + lift)[..., None]
        bot = pos + nrm * (0.0026 + 0.4 * lift)[..., None]
        Tw, Bw = Fc(top), Fc(bot)
        if sg > 0:
            P[key].shell(Tw, Bw, wear=0.0, tone=0.5)
        else:
            P[key].shell(Tw[::-1], Bw[::-1], wear=0.0, tone=0.5)

    # --- flap pockets
    for sg in (1, -1):
        nu_, nv_ = 9, 5
        v = np.linspace(0.0, 1.0, nv_)
        uu = np.linspace(0.0, 1.0, nu_)
        D = (0.53 + 0.05 * v[None, :]) * np.ones((nu_, 1)) + 0.012 * (uu[:, None] - 0.5) * (1 if sg > 0 else -1)
        tt = (0.1 + 0.092 * uu)[:, None] * np.ones((1, nv_))
        psi_p = np.arcsin(np.clip((tt / cs.a(D)) ** (cs.N / 2), 0.0, 1.0))
        if sg < 0:
            psi_p = 2 * PI - psi_p
        pos, nrm = cs.surf(psi_p, D)
        lift = 0.0045 * sm(v, 0.3, 1.0)[None, :]
        top = pos + nrm * (0.0072 + lift)[..., None]
        bot = pos + nrm * (0.0024 + 0.3 * lift)[..., None]
        Tw, Bw = Fc(top), Fc(bot)
        if sg > 0:
            P[key].shell(Tw, Bw, wear=0.0, tone=0.5)
        else:
            P[key].shell(Tw[::-1], Bw[::-1], wear=0.0, tone=0.5)

    # --- collar: a dark velvet roll round the neck, open at the front
    nc = 40
    uc = np.linspace(0.0, 1.0, nc)
    pgc = float(cs.psig(0.0))
    psc = pgc + (2 * PI - 2 * pgc) * uc
    pos, nrm = cs.surf(psc, np.zeros(nc))
    sec = np.array([(-0.003, -0.012), (0.006, -0.012), (0.011, -0.004), (0.012, 0.012), (0.008, 0.026), (0.0, 0.03), (-0.005, 0.022), (-0.006, 0.006)])
    wv = 1 + 0.12 * np.sin(uc * 2 * PI * 5 + ph[0])
    rg = pos[:, None, :] + sec[None, :, 0:1] * wv[:, None, None] * nrm[:, None, :] + sec[None, :, 1:2] * (0, 0, 1.0)
    rg[..., 2] += 0.002
    P["cloth"].tube(Fc(rg), caps=True, col=(0.012, 0.011, 0.011), tone=0.4)
    ctr = np.array([float(cs.back(0.0) + cs.b(0.0)), 0.0, pos[0, 2] + 0.004])               # the inside of the neck, a dome of the coat's own cloth
    lin = np.stack([ctr + (pos - ctr) * (1.0 - 0.9 * k / 5.0) + (0, 0, 0.003 * k * (5 - k) / 6.0) for k in range(6)], 1)
    Tl = Fc(lin)
    nl = _grid_normals(Tl)
    nl = nl * np.sign(nl[..., 2].mean())
    P[key].shell(Tl, Tl - nl * 0.003, wear=0.0, tone=0.5)

    # --- horn buttons down the right front (single-breasted) or two rows (double-breasted)
    if buttons:
        rows = (1,) if not cs.double else (1, -1)
        for sg in rows:
            for dk in ((0.40, 0.54, 0.68, 0.82, 0.95) if not cs.double else (0.40, 0.52, 0.64, 0.74)):
                tk = float(cs.gap(dk)) + (0.026 if not cs.double else 0.07)
                pk = np.arcsin(min(1.0, (tk / float(cs.a(dk))) ** (cs.N / 2)))
                pk = pk if sg > 0 else 2 * PI - pk
                p, nn = cs.surf(np.array([pk]), np.array([dk]))
                p0, p1 = Fc(p[0] + nn[0] * 0.003), Fc(p[0] + nn[0] * 0.012)
                fb, _ = along(p0, p1)
                lathe(P["gen"], fb, [(0.0005, 0.0), (0.0115, 0.0), (0.012, 0.0018), (0.0095, 0.0033), (0.0005, 0.0028)], seg=14, col=(0.03, 0.022, 0.015), tone=0.35)
    return out


def _shawl_pieces(P, key, Fc, rng, fringe=True):
    """A folded shawl hung over the hook tip: the shorter back layer behind, the front layer falling to a fringe."""
    nu, nv = 38, 80
    Lb, Lf = 0.5, 0.78
    ph = rng.uniform(0, 2 * PI, 4)
    top_z = 0.034
    uu = np.linspace(-1.0, 1.0, nu)
    pj = np.linspace(0.0, 1.0, nv)
    cut = Lb / (Lb + Lf)
    T = np.zeros((nu, nv, 3))
    for j, p in enumerate(pj):
        if p < cut:
            d = (1 - p / cut) * Lb                               # back layer
            e0, sg = -0.016 - 0.012 * d, -1
            hw = 0.06 + 0.02 * (d / Lb)
        elif p < cut + 0.045:                                    # over the hook
            q = (p - cut) / 0.045
            d = -0.014 * np.sin(PI * q)
            e0, sg = -0.016 + 0.034 * q, 0
            hw = 0.06
        else:
            d = (p - cut - 0.045) / (1 - cut - 0.045) * Lf
            e0, sg = 0.018 + 0.02 * d, 1
            hw = 0.06 + 0.03 * (d / Lf)
        amp = 0.004 + 0.02 * sm(d, 0.04, 0.5)
        for i, u in enumerate(uu):
            fl = amp * (np.sin(2 * PI * 3.2 * u + ph[0] + 1.3 * d) + 0.5 * np.sin(2 * PI * 5.6 * u + ph[1] - 0.7 * d))
            hw_i = hw * (1 + 0.04 * np.sin(2 * PI * u + ph[2]))
            T[i, j] = (e0 + (fl if sg >= 0 else -fl * 0.6), u * hw_i, top_z - d)
    # keep the front layer clear of the back layer
    Tw = Fc(T)
    n = _grid_normals(Tw)
    n0 = Fc.vec(np.array([1.0, 0.0, 0.0]))
    n = n * np.sign((n @ n0).mean())
    P[key].shell(Tw, Tw - n * 0.0034, wear=0.0, tone=0.5)
    if fringe:
        for row in (nv - 1,):
            for i in range(0, nu, 1):
                p = Tw[i, row]
                for q in (p, p + (Tw[min(i + 1, nu - 1), row] - p) * 0.5):
                    ln = rng.uniform(0.04, 0.065)
                    pts = np.array([q + (0, 0, 0.003), q + (rng.normal(0, 0.002), rng.normal(0, 0.002), -ln * 0.5), q + (rng.normal(0, 0.004), rng.normal(0, 0.004), -ln)])
                    sweep(P[key], ID, pts, circ(0.0011, 4))
    return Tw


def _burn_rng(r):
    """The old cloth-simulation code drew from the build's shared random stream; draw the same numbers so everything built after the coats stays put."""
    for _ in range(3):
        r.uniform(0, 6, 4)
    for _ in range(3):
        r.uniform(0, 6)
    for row in (0, 38):
        for i in range(29):
            for q in range(2):
                r.uniform(0.035, 0.06)
                r.normal(0, 0.002)
                r.normal(0, 0.002)
                r.normal(0, 0.004)
                r.normal(0, 0.004)


COAT_PLAN = [  # hook, material, length, sleeve, swivel, double-breasted, flare
    (1, "coat1", 1.04, 0.60, 0.0, False, 0.0),
    (3, "coat2", 0.76, 0.5, 0.0, True, 0.1),
]
SHAWL_HOOK = 2


def coat_set(P, S, F, hooks, M, r, report=False):
    """Two overcoats and a shawl on the stand's hooks. Returns the world points of each piece for clearance checks."""
    _burn_rng(r)
    rng = np.random.default_rng(SEED + 4242)
    made = {}
    for hk, key, Lc, sl, sw, dbl, fl in COAT_PLAN:
        H, er = hooks[hk]
        er = np.array(er)
        et = np.array([-er[1], er[0], 0.0])
        Fc = Fr(np.array(H), M=np.array([er, et, (0.0, 0.0, 1.0)])).sub(yaw=sw)
        cs = _CoatShape(Lc, rng, double=dbl, flare=fl)
        before = len(P[key].v)
        _coat_pieces(P, key, cs, Fc, sl, True)
        made[hk] = np.concatenate(P[key].v[before:])
    H, er = hooks[SHAWL_HOOK]
    er = np.array(er)
    et = np.array([-er[1], er[0], 0.0])
    Fc = Fr(np.array(H), M=np.array([er, et, (0.0, 0.0, 1.0)]))
    before = len(P["coat3"].v)
    _shawl_pieces(P, "coat3", Fc, rng)
    made[SHAWL_HOOK] = np.concatenate(P["coat3"].v[before:])
    return made


def coats(col, P, S, F, hooks, umb, M, r):
    made = coat_set(P, S, F, hooks, M, r)
    for hk, v in made.items():
        print(f"PART STATS note cloth hook {hk}: x {v[:, 0].min():.2f}..{v[:, 0].max():.2f} y {v[:, 1].min():.2f}..{v[:, 1].max():.2f} z {v[:, 2].min():.2f}..{v[:, 2].max():.2f}")


# ------------------------------------------------------------------------------------------------ sawdust and litter
def _seg_d(x, y, a, b):
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(x - ax - t * dx, y - ay - t * dy)


def density_fn(S):
    """How much sawdust lies at (x, y): about 0.5 in the open, near 0 on the trodden paths, over 1 in the drifts."""
    dx, dy = (S.DOOR[0] + S.DOOR[1]) / 2, S.Y0
    paths = [[(dx, dy + 0.2), (-3.0, -4.7), (-2.3, -3.0), (0.2, -1.6), (2.05, -1.3)], [(2.1, -4.3), (2.1, 1.95), (5.6, 2.1)],
             [(-2.3, -3.0), (-2.6, -0.5), (-2.7, 1.5), (-3.4, 3.8)], [(2.0, 2.1), (0.3, 1.8), (-1.6, 1.2), (-2.7, 1.5)]]
    C, Pn = S.SETTLE, S.PIANO
    H = S.HEARTH

    def D(x, y):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        d = np.full(x.shape, 9.0)
        for pl in paths:
            for a, b in zip(pl[:-1], pl[1:]):
                d = np.minimum(d, _seg_d(x, y, a, b))
        path = np.exp(-(d / (0.34 + 0.12 * (fbm(x * 0.8, y * 0.8, 11, 2) - 0.5))) ** 2)
        base = np.clip(0.26 + 1.0 * (fbm(x * 0.9, y * 0.9, 3, 3) - 0.5) + 0.5 * (fbm(x * 3.3, y * 3.3, 5, 2) - 0.5), 0.02, 1.0)
        v = base * (1 - 0.93 * path)
        dw = np.minimum(np.minimum(x - (S.X0 + 0.04), y - (S.Y0 + 0.04)), (S.Y1 - 0.04) - y)
        dw = np.minimum(dw, np.where(y > S.BY, (S.X1 - 0.04) - x, 9.0))
        dw = np.minimum(dw, np.where((y < S.BY) & (y > -4.6), np.abs(S.BX - 0.03 - x), 9.0))
        dw = np.minimum(dw, np.where(x > S.BX, np.abs(y - (S.BY + 0.03)), 9.0))
        dw = np.minimum(dw, np.where((y > S.BENCH_W["y0"]) & (y < S.BENCH_W["y1"]), np.abs(x - (S.X0 + 0.44)) + 0.02, 9.0))
        dw = np.minimum(dw, np.where((x > C["x"] - C["w"] / 2) & (x < C["x"] + C["w"] / 2), np.abs(y - (C["y"] - C["d"] / 2 - 0.02)), 9.0))
        dw = np.minimum(dw, np.where((x > Pn["x"] - Pn["w"] / 2) & (x < Pn["x"] + Pn["w"] / 2), np.abs(y - (Pn["y"] + Pn["d"] / 2 - 0.26)), 9.0))
        dw = np.minimum(dw, np.where((x > S.STILLAGE["x0"]) & (x < S.STILLAGE["x1"]), np.abs(y - (S.STILLAGE["y0"] - 0.03)), 9.0))
        dw = np.minimum(dw, np.where(y > H["y_front"], np.minimum(np.abs(x - H["x0"]), np.abs(x - H["x1"])), 9.0))
        drift = np.exp(-np.maximum(dw, 0) / (0.07 + 0.07 * fbm(x * 2.1, y * 2.1, 17, 2)))
        v = v + 0.95 * drift * (0.45 + 0.9 * fbm(x * 1.3, y * 1.3, 19, 2))
        for (tx, ty) in S.TABLES:
            rr = np.hypot(x - tx, y - ty)
            v = v + 0.4 * np.exp(-((rr - 0.3) / 0.07) ** 2) * (0.3 + fbm(x * 5, y * 5, 23, 2))
        for (cx, cy) in S.COLUMNS:
            rr = np.hypot(x - cx, y - cy)
            v = v + 0.5 * np.exp(-((rr - 0.16) / 0.05) ** 2)
            v = np.where(rr < 0.13, 0.0, v)
        v = v + 0.55 * np.exp(-(np.hypot(x - dx, (y - dy) * 0.8) / 1.0) ** 2) * (0.5 + fbm(x * 2.5, y * 2.5, 29, 2))
        for (sx, sy) in S.SPITTOONS:
            rr = np.hypot(x - sx, y - sy)
            v = v + 0.9 * np.exp(-((rr - 0.14) / 0.1) ** 2)
        v = np.where((x > S.BX) & (y < S.BY), 0.0, v)                                                    # the bar and behind it
        v = np.where((x > S.STILLAGE["x0"] - 0.03) & (x < S.STILLAGE["x1"] + 0.03) & (y > S.STILLAGE["y0"] - 0.03), 0.0, v)
        v = np.where((x > H["x0"] - 0.1) & (x < H["x1"] + 0.1) & (y > H["floor_y"] - 0.03), v * 0.0, v)   # the hearth stone
        v = np.where((x > C["x"] - C["w"] / 2) & (x < C["x"] + C["w"] / 2) & (y > C["y"] - C["d"] / 2 - 0.01), 0.0, v)
        v = np.where((x > Pn["x"] - Pn["w"] / 2) & (x < Pn["x"] + Pn["w"] / 2) & (y < S.Y0 + 0.52), 0.0, v)
        return v
    return D


def _stamp(T, xs, ys, cx, cy, ang, res):
    """A boot print pressed into the layer."""
    i0, i1 = np.searchsorted(xs, cx - 0.2), np.searchsorted(xs, cx + 0.2)
    j0, j1 = np.searchsorted(ys, cy - 0.2), np.searchsorted(ys, cy + 0.2)
    if i1 - i0 < 2 or j1 - j0 < 2:
        return
    X, Y = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing="ij")
    c, s = math.cos(ang), math.sin(ang)
    u, v = (X - cx) * c + (Y - cy) * s, -(X - cx) * s + (Y - cy) * c
    sole = ((u - 0.035) / 0.1) ** 2 + (v / 0.048) ** 2
    heel = ((u + 0.105) / 0.042) ** 2 + (v / 0.038) ** 2
    q = np.minimum(sole, heel)
    T[i0:i1, j0:j1] *= np.where(q < 1, 0.22, 1 + 0.35 * np.exp(-((q - 1.25) / 0.25) ** 2))


def _clump(name, rng, mat):
    """A pinch of sawdust: flakes and a few curled shavings within a unit disc."""
    V, Fa = [], []
    for k in range(44):
        a, d = rng.uniform(0, 2 * PI), rng.uniform(0, 1) ** 0.7
        c = np.array([d * math.cos(a), d * math.sin(a), 0.0])
        yaw = rng.uniform(0, 2 * PI)
        dr, pp = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        W = rng.uniform(0.02, 0.06)
        if rng.random() < 0.15:
            rc = rng.uniform(0.02, 0.045)
            pts = [c + dr * rc * math.sin(t) + np.array([0, 0, rc * (1 - math.cos(t))]) + pp * 0.012 * t for t in np.linspace(0, rng.uniform(3.0, 5.5), 8)]
        else:
            L = rng.uniform(0.05, 0.2)
            pts = [c - dr * L / 2 + (0, 0, rng.uniform(0, 0.02)), c + (0, 0, rng.uniform(0.0, 0.05)), c + dr * L / 2 + (0, 0, rng.uniform(0, 0.03))]
        b = len(V)
        tilt = rng.uniform(-0.4, 0.4)
        for p in pts:
            V += [p - pp * W / 2 + (0, 0, -tilt * W / 2), p + pp * W / 2 + (0, 0, tilt * W / 2)]
        for i in range(len(pts) - 1):
            Fa.append((b + 2 * i, b + 2 * i + 1, b + 2 * i + 3, b + 2 * i + 2))
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in V], [], Fa)
    me.materials.append(mat)
    return me


def sawdust(col, S, M, r):
    D = density_fn(S)
    res = 0.016
    xs = np.arange(S.X0 + 0.036, S.X1 - 0.03, res)
    ys = np.arange(S.Y0 + 0.036, S.Y1 - 0.03, res)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Dn = D(X, Y)
    T = np.minimum(np.clip(Dn - 0.66, 0, None) * 0.026, 0.017) * (0.6 + 0.8 * fbm(X * 21, Y * 21, 7, 2))
    ddx, ddy = (S.DOOR[0] + S.DOOR[1]) / 2, S.Y0
    tracks = [((ddx - 0.1, ddy + 0.25), (-3.2, -4.55)), ((ddx + 0.15, ddy + 0.3), (-4.4, -3.3)), ((ddx, ddy + 0.9), (-5.2, -3.2)), ((2.2, -3.6), (2.25, -0.4)),
              ((2.3, 0.6), (2.2, -2.2)), ((-3.0, 4.0), (-1.6, 4.3)), ((3.2, 2.0), (5.3, 1.95)), ((-2.9, -4.75), (-1.3, -4.5))]
    for (a, b) in tracks:
        a, b = np.array(a), np.array(b)
        L = np.linalg.norm(b - a)
        dr = (b - a) / L
        ang = math.atan2(dr[1], dr[0])
        n = int(L / 0.34)
        for i in range(n):
            side = 1 if i % 2 else -1
            p = a + dr * (i + 0.5) * 0.34 + np.array([-dr[1], dr[0]]) * side * 0.085 + r.normal(0, 0.015, 2)
            _stamp(T, xs, ys, p[0], p[1], ang + side * 0.12 + r.normal(0, 0.08), res)
    for (a, b) in (((-3.3, -3.15), (-2.85, -2.95)), ((-3.34, -2.86), (-2.9, -2.66)), ((-0.2, -2.85), (0.25, -3.05))):     # where a chair was dragged
        T *= 1 - 0.8 * np.exp(-(_seg_d(X, Y, a, b) / 0.014) ** 2)
    keep = T > 0.0003
    Z = np.where(keep, T - 0.004, -0.014)
    cell = keep[:-1, :-1] | keep[1:, :-1] | keep[1:, 1:] | keep[:-1, 1:]
    idx = np.arange(X.size).reshape(X.shape)
    quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1)[cell]
    used = np.unique(quads)
    remap = np.full(X.size, -1, np.int64)
    remap[used] = np.arange(len(used))
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)[used]
    quads = remap[quads]
    me = bpy.data.meshes.new(PRE + "Floor_sawdust_layer")
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    me.loops.add(quads.size)
    me.loops.foreach_set("vertex_index", quads.ravel().astype(np.int32))
    me.polygons.add(len(quads))
    me.polygons.foreach_set("loop_start", (np.arange(len(quads)) * 4).astype(np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(quads), 4, np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
    me.materials.append(M["sawdust"])
    col.objects.link(bpy.data.objects.new(PRE + "Floor_sawdust_layer", me))
    # loose particles everywhere, as face instances
    n0 = 1300000
    x, y = r.uniform(S.X0 + 0.05, S.X1 - 0.05, n0), r.uniform(S.Y0 + 0.05, S.Y1 - 0.05, n0)
    d = D(x, y)
    k = r.uniform(0, 1.5, n0) < d
    x, y = x[k], y[k]
    ix = np.clip(np.round((x - xs[0]) / res).astype(int), 0, len(xs) - 1)
    iy = np.clip(np.round((y - ys[0]) / res).astype(int), 0, len(ys) - 1)
    z = np.maximum(Z[ix, iy], -0.0015) + 0.0004
    pts = np.column_stack([x, y, z])
    n = len(pts)
    ang, scl = r.uniform(0, 2 * PI, n), r.uniform(0.011, 0.026, n)
    nrm = np.stack([r.normal(0, 0.12, n), r.normal(0, 0.12, n), np.ones(n)], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    a = np.stack([np.cos(ang), np.sin(ang), np.zeros(n)], 1)
    e1 = a - nrm * (a * nrm).sum(1, keepdims=True)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(nrm, e1)
    h = (scl / 2)[:, None]
    quad = np.stack([pts - h * e1 - h * e2, pts + h * e1 - h * e2, pts + h * e1 + h * e2, pts - h * e1 + h * e2], 1)
    for g in range(3):
        q = quad[g::3].reshape(-1, 3)
        m = len(q) // 4
        cm = bpy.data.meshes.new(PRE + f"Floor_sawdust_flakes_{g}")
        cm.vertices.add(len(q))
        cm.vertices.foreach_set("co", q.ravel())
        cm.loops.add(len(q))
        cm.loops.foreach_set("vertex_index", np.arange(len(q), dtype=np.int32))
        cm.polygons.add(m)
        cm.polygons.foreach_set("loop_start", (np.arange(m) * 4).astype(np.int32))
        cm.polygons.foreach_set("loop_total", np.full(m, 4, np.int32))
        cm.update(calc_edges=True)
        par = bpy.data.objects.new(PRE + f"Floor_sawdust_flakes_{g}", cm)
        col.objects.link(par)
        par.instance_type = "FACES"
        par.use_instance_faces_scale = True
        par.instance_faces_scale = 1.0
        par.show_instancer_for_render = False
        par.show_instancer_for_viewport = False
        ch = bpy.data.objects.new(PRE + f"Floor_sawdust_pinch_{g}", _clump(PRE + f"Floor_sawdust_pinch_{g}", np.random.default_rng(SEED + 50 + g), M["sawdust_i"]))
        col.objects.link(ch)
        ch.parent = par
    print(f"PART STATS note sawdust layer quads {len(quads):,}, particle clumps {n:,}")
    return D


def litter(P, S, reg, D, r):
    gen = P["gen"]

    def spots(n, centres, spread, margin=0.03):
        out = []
        tries = 0
        while len(out) < n and tries < n * 60:
            tries += 1
            c = centres[int(r.integers(0, len(centres)))]
            x, y = c[0] + r.normal(0, spread), c[1] + r.normal(0, spread)
            if not (S.X0 + 0.1 < x < S.X1 - 0.1 and S.Y0 + 0.1 < y < S.Y1 - 0.1) or float(D(x, y)) <= 0.0 or reg.inside(x, y, margin):
                continue
            out.append((x, y))
        return out
    tabs = list(S.TABLES)
    bar = [(2.1, -3.5), (2.1, -2.0), (2.1, -0.5), (2.1, 0.8), (3.5, 2.0), (4.8, 2.0)]
    door = [((S.DOOR[0] + S.DOOR[1]) / 2 + 0.3, S.Y0 + 0.9)]
    fire = [(-3.6, 3.9), (-2.6, 4.0)]
    for (x, y) in spots(110, tabs + bar + fire + door, 0.6):
        match(P, Fr((x, y, 0.0005), yaw=0.0, pitch=r.normal(0, 0.05)), r)
    for (x, y) in spots(45, tabs + fire + bar, 0.55):                                                   # pipe dottle
        blob(gen, Fr((x, y, 0.002)), r.uniform(0.003, 0.007), r.uniform(0.003, 0.006), 0.003, seed=int(r.integers(0, 99)), rough=0.3, seg=7, rings=5,
             col=(0.02, 0.015, 0.01), tone=0.95)
    for (x, y) in spots(10, bar + door + [tabs[4], tabs[3]], 0.5, 0.06):                                 # oyster shells
        sd = float(r.uniform(0, 40))
        up = r.random() < 0.5
        F = Fr((x, y, 0.014 if not up else 0.0005), yaw=r.uniform(0, 6), roll=PI if not up else r.normal(0, 0.1))
        lathe(gen, F, [(0.0005, 0.0), (0.02, 0.002), (0.032, 0.008), (0.037, 0.0125), (0.0352, 0.0132), (0.03, 0.0095), (0.019, 0.004), (0.0005, 0.0022)], seg=22, sy=0.74,
              mod=lambda th, z, sd=sd: 0.8 + 0.4 * fbm(np.cos(th) * 1.6 + sd, np.sin(th) * 1.6, 2, 2) + 0.035 * np.cos(13 * th),
              col=(0.2, 0.19, 0.17) if not up else (0.33, 0.31, 0.27), tone=0.75 if not up else 0.35)
    for (x, y) in spots(5, bar + door, 0.5, 0.06):                                                       # whelk shells
        t = np.linspace(0, 5.2 * PI, 46)
        path = np.column_stack([(0.0015 + 0.0019 * t) * np.cos(t), (0.0015 + 0.0019 * t) * np.sin(t), 0.034 - 0.0019 * t])
        F = Fr((x, y, 0.014), yaw=r.uniform(0, 6), pitch=PI / 2 + r.normal(0, 0.2))
        sweep(gen, F, path, circ(1.0, 8), scale=0.0016 + 0.00105 * t, col=(0.42, 0.36, 0.27), tone=0.6)
    for (x, y), k in zip(spots(4, tabs[:2] + bar, 0.45), (1, 0, 1, 2)):                                  # a dropped farthing and the like
        coin(P, Fr((x, y, 0.0008)), r, k)
    for (x, y) in spots(3, door + [tabs[0], bar[1]], 0.5, 0.08):                                         # crumpled bills
        blob(P["img_balsam"], Fr((x, y, 0.028), yaw=r.uniform(0, 6)), 0.04, 0.034, 0.028, seed=int(r.integers(0, 99)), rough=0.42, seg=16, rings=10, flat=0.2)
    for (x, y) in spots(4, bar + [tabs[4], tabs[5]], 0.4, 0.05):                                         # trodden cigar ends
        F = Fr((x, y, 0.0045), yaw=r.uniform(0, 6))
        Fc = F.sub(M=((0, 0, 1), (0, 1, 0), (1, 0, 0)))
        lathe(gen, Fc, [(0.0005, 0.0), (0.006, 0.001), (0.0075, 0.012), (0.007, 0.03), (0.005, 0.034), (0.0005, 0.035)], seg=10, sx=0.6, col=(0.09, 0.05, 0.025), tone=0.85)
        lathe(gen, Fc, [(0.0005, 0.034), (0.0052, 0.0335), (0.0045, 0.039), (0.0005, 0.04)], seg=8, sx=0.6, col=(0.3, 0.3, 0.29), tone=0.95)


# ------------------------------------------------------------------------------------------------ build
class Top:
    """Places things on a round table top without overlap; local coordinates of the top frame."""

    def __init__(self, F, r, R=0.355, used=()):
        self.F, self.r, self.R, self.used = F, r, R, list(used)

    def spot(self, rad, rmin=0.0, rmax=None):
        rmax = (self.R - rad) if rmax is None else rmax
        for _ in range(400):
            a, d = self.r.uniform(0, 2 * PI), math.sqrt(self.r.uniform((rmin / rmax) ** 2, 1.0)) * rmax
            p = (d * math.cos(a), d * math.sin(a))
            if all(math.hypot(p[0] - q[0], p[1] - q[1]) > rad + q[2] for q in self.used):
                self.used.append((p[0], p[1], rad))
                return self.F.sub(o=(p[0], p[1], 0.0))
        return None


def _chair_poly(F):
    return F(np.array([(-0.24, -0.305, 0), (0.24, -0.305, 0), (0.24, 0.21, 0), (-0.24, 0.21, 0)], np.float64))[:, :2]


def _chair(Pc, F, r, kind, quirk):
    m = Pc.mark()
    if kind == 2:
        chair_bentwood(Pc, F, r, quirk)
    else:
        chair_windsor(Pc, F, r, lath=(kind == 1), quirk=quirk)
    Pc.wear(m, chair_wear(F, r.uniform(0.8, 1.15)))
    return m


def build(col, spec):
    S = spec
    r = np.random.default_rng(SEED)
    M = materials(S)
    reg = Reg()
    X0, X1, Y0, Y1 = S.X0, S.X1, S.Y0, S.Y1
    for nm, p in (("west wall", poly_rect(X0 - 0.5 + 0.045, 0, 0.5, 6.5)), ("south wall", poly_rect(0, Y0 - 0.5 + 0.045, 7, 0.5)),
                  ("north wall", poly_rect(0, Y1 + 0.5 - 0.045, 7, 0.5)), ("east wall", poly_rect(X1 + 0.5 - 0.045, 0, 0.5, 6.5)),
                  ("bar", np.array([(2.40, Y0), (X1, Y0), (X1, S.BY + 0.2), (2.40, S.BY + 0.2)])),
                  ("stillage", np.array([(S.STILLAGE["x0"], S.STILLAGE["y0"]), (S.STILLAGE["x1"], S.STILLAGE["y0"]), (S.STILLAGE["x1"], Y1), (S.STILLAGE["x0"], Y1)])),
                  ("hearth", np.array([(-4.9, 4.2), (-2.3, 4.2), (-2.3, Y1), (-4.9, Y1)])),
                  ("door swing", np.array([(S.DOOR[0], Y0), (S.DOOR[1], Y0), (S.DOOR[1], Y0 + 1.0), (S.DOOR[0], Y0 + 1.0)]))):
        reg.add(nm, p, "zone")
    for nm in ("Door", "Bar", "Hearth"):
        c = S.CAMERAS[nm][0]
        reg.add("camera " + nm, poly_circ(c[0], c[1], S.CAMERA_CLEAR), "zone")
    for i, c in enumerate(S.COLUMNS):
        reg.add(f"column {i}", poly_circ(c[0], c[1], S.COLUMN["keep_clear"]), "zone")

    G = {k: Parts(k, SEED + 100 * i, fine) for i, (k, fine) in enumerate((("Tables", 1.0), ("Chairs", 1.0), ("Bench", 1.0), ("Settle", 1.0), ("Piano", 1.0),
                                                                        ("Stand", 1.0), ("Wall", 0.7), ("Dress", 0.45), ("Floor", 0.5)))}
    Dr = G["Dress"]

    def claim(P, m, name):
        reg.add(name, hull2(P.verts(m)))

    # ---- fixed things
    P = G["Bench"]
    m = P.mark()
    Fb, bw, sits = bench(P, S, r)
    P.wear(m, bw)
    claim(P, m, "bench")
    P = G["Settle"]
    m = P.mark()
    Fs, sw, seat = settle(P, S, r)
    P.wear(m, sw)
    claim(P, m, "settle")
    P = G["Piano"]
    m = P.mark()
    Fp, pw, ptop = piano(P, S, r)
    P.wear(m, pw)
    claim(P, m, "piano")
    m = P.mark()
    stool(P, S, r)
    claim(P, m, "piano stool")
    P = G["Stand"]
    m = P.mark()
    Fst, hooks, umb = coat_stand(P, S, r)
    bowler(P, Fst.sub(o=(0.004, 0.0, 1.932 - 0.1305), pitch=0.16, yaw=1.0), r)
    hk, er = hooks[0]
    cloth_cap(P, Fr(np.array(hk) - np.array(er) * 0.025 + (0, 0, -0.085), M=np.array([np.cross((0, 0, 1.0), er), (0, 0, -1.0), er])).sub(pitch=-0.25), r)
    reg.add("coat stand", poly_circ(S.COAT_STAND[0], S.COAT_STAND[1], 0.36))
    coats(col, P, S, Fst, hooks, umb, M, r)
    P = G["Floor"]
    for k, (x, y) in enumerate(S.SPITTOONS):
        m = P.mark()
        spittoon(P, Fr((x, y, -0.003), yaw=r.uniform(0, 6), pitch=r.normal(0, 0.012)), r, k)
        claim(P, m, f"spittoon {k}")

    # ---- tables
    P = G["Tables"]
    kinds = [(0, "chipped", 0.2), (1, "marble", 0.8), (0, "cracked", 0.25), (1, "marble", 0.15), (0, "marble", 0.8), (1, "deal", 0.2)]
    tops = []
    for k, ((x, y), (pat, top, paint)) in enumerate(zip(S.TABLES, kinds)):
        F = Fr((x, y, 0.0), yaw=r.uniform(0, 2 * PI), pitch=r.normal(0, 0.003), roll=r.normal(0, 0.003))
        m = P.mark()
        tops.append(table(P, F, k, r, pat, top, paint))
        P.wear(m, table_wear(F), keys=("iron",))
        claim(P, m, f"table {k}")
        if k == 3:                                               # packed level with a folded bill
            Fw_ = F.sub(yaw=r.uniform(0, 6)).sub(o=(0.33, 0.0, 0.0))
            newspaper(G["Dress"], Fw_, r, "img_balsam", w=0.07, h=0.045, th=0.0045, vr=(0.2, 0.6), ur=(0.1, 0.9), lift=0.0)

    # ---- chairs
    Pc = G["Chairs"]
    kinds_c = [0, 2, 1, 0, 2, 0, 1, 2, 0, 1, 0, 2, 0, 1, 2, 0]
    quirks = ["", "", "strap", "missing", "loose", "", "deal", "string", "", "missing", "", "deal", "loose", "", "", "strap"]
    ci = 0
    # one lying on its side by the bench
    F = Fr((-4.98, 1.0, 0.5), yaw=1.75, roll=PI / 2 + 0.03)
    m = _chair(Pc, F, r, kinds_c[ci], "loose")
    dz = -0.003 - Pc.verts(m)[:, 2].min()
    Pc.move(m, lambda v: v + (0, 0, dz))
    claim(Pc, m, "chair on its side")
    ci += 1
    # one tipped back against table 2
    tx, ty = S.TABLES[2]
    a = 2.75
    Fpiv = Fr((tx + 0.72 * math.cos(a), ty + 0.72 * math.sin(a), 0.0), yaw=a - PI / 2, pitch=math.radians(19))
    F = Fpiv.sub(o=(0, 0.215, 0.004))
    m = _chair(Pc, F, r, 0, "")
    v = Pc.verts(m)
    band = v[(v[:, 2] > 0.71) & (v[:, 2] < 0.75)]
    gap = float(np.hypot(band[:, 0] - tx, band[:, 1] - ty).min() - 0.3765)
    sh = np.array([-math.cos(a), -math.sin(a), 0.0]) * gap
    Pc.move(m, lambda v: v + sh)
    v = Pc.verts(m)
    low = v[v[:, 2] < 0.7495]
    print(f"PART STATS note tipped chair: moved {gap:.3f} to the table; clearance below the top {np.hypot(low[:, 0] - tx, low[:, 1] - ty).min() - 0.375:.4f}")
    claim(Pc, m, "chair tipped on table 2")
    ci += 1
    counts = [3, 3, 1, 2, 3, 2]
    placed = []
    for k, (tx, ty) in enumerate(S.TABLES):
        base = r.uniform(0, 2 * PI)
        for j in range(counts[k]):
            ok = False
            for att in range(400):
                a = base + j * 2 * PI / max(counts[k], 2) + r.normal(0, 0.3 + att * 0.01)
                d = r.uniform(0.7, 0.92 + att * 0.0005)
                F = Fr((tx + d * math.cos(a), ty + d * math.sin(a), 0.0), yaw=a + PI / 2 + r.normal(0, 0.5))
                if not reg.hits(_chair_poly(F)):
                    ok = True
                    break
            if not ok:
                print(f"FURNISHINGS: no room for chair {j} at table {k}")
                continue
            m = _chair(Pc, F, r, kinds_c[ci % 16], quirks[ci % 16])
            claim(Pc, m, f"chair {k}.{j}")
            placed.append((k, j, kinds_c[ci % 16], quirks[ci % 16], F.o[0], F.o[1], math.degrees(a)))
            ci += 1
    for p in placed:
        print("PART STATS note chair table %d.%d kind %d quirk '%s' at (%.2f, %.2f) side %.0f deg" % p)

    # ---- on the tables
    T = Top(tops[0], r)                                          # table 0: drinkers just gone
    pot(Dr, T.spot(0.07), r, quart=True, fill=0.45, foam=True)
    pot(Dr, T.spot(0.06), r)
    tumbler(Dr, T.spot(0.045), r)
    pipe(Dr, T.spot(0.07), r)
    matchbox(Dr, T.spot(0.04), r)
    for i in range(3):
        match(Dr, T.spot(0.02), r)
    for i in range(3):
        coin(Dr, T.spot(0.018), r, (0, 0, 1)[i])
    T = Top(tops[1], r, used=[(-0.08, -0.03, 0.085), (0.04, -0.03, 0.085), (0.1, 0.07, 0.085), (-0.03, -0.25, 0.115), (0.2, 0.17, 0.115), (-0.2, 0.11, 0.09)])
    dominoes(Dr, tops[1], r)                                     # table 1: dominoes mid-game
    pot(Dr, T.spot(0.055), r, fill=0.3)
    pot(Dr, T.spot(0.055), r, fill=0.7, foam=True)
    tumbler(Dr, T.spot(0.04), r, kind=1)
    T = Top(tops[2], r, used=[(0.1, -0.09, 0.06), (-0.17, -0.14, 0.09), (0.16, 0.225, 0.09), (0.01, 0.03, 0.075), (-0.12, 0.165, 0.075), (0.02, 0.185, 0.075)])
    cards(Dr, tops[2], r)                                        # table 2: crib by the fire
    cribbage(Dr, tops[2].sub(o=(-0.05, 0.175, 0), yaw=0.12), r)
    bottle_candle(Dr, T.spot(0.045, rmax=0.24), r)
    tumbler(Dr, T.spot(0.04, rmax=0.27), r)
    tumbler(Dr, T.spot(0.04, rmax=0.27), r, kind=1)
    T = Top(tops[3], r, used=[(-0.05, 0.02, 0.185)])             # table 3: a paper, a plate, gin
    newspaper(Dr, tops[3].sub(o=(-0.05, 0.02, 0), yaw=0.4), r, "img_news1")
    plate_food(Dr, T.spot(0.1), r)
    measure(Dr, T.spot(0.03), r)
    tumbler(Dr, T.spot(0.04), r, kind=1)
    pipe(Dr, tops[3].sub(o=(-0.08, 0.03, 0.0075)), r)
    spill(Dr, tops[4].sub(o=(0.08, -0.05, 0.0)), r, 0.05)        # table 4: empty, just wiped
    T = Top(tops[5].sub(o=(0, 0, 0.0008)), r)                    # table 5 (deal top): a session
    pot(Dr, T.spot(0.07), r, quart=True, fill=0.2)
    pot(Dr, T.spot(0.06), r, fill=0.6, foam=True)
    tumbler(Dr, T.spot(0.045), r)
    tumbler(Dr, T.spot(0.045), r, dregs=False)
    pouch(Dr, T.spot(0.06), r)
    pipe(Dr, T.spot(0.07), r, broken=True)
    matchbox(Dr, T.spot(0.04), r, opened=0.6)
    Fsp = T.spot(0.07)
    spill(Dr, Fsp, r, 0.06)
    for i in range(4):
        coin(Dr, T.spot(0.018), r, (0, 1, 2, 0)[i])
    # ---- on the bench, the settle and the piano
    pot(Dr, Fb.sub(o=(0.25, -2.55, 0.4495)), r, fill=0.15)
    glove(Dr, Fb.sub(o=(0.3, 1.45, 0.4485)), r)
    newspaper(Dr, Fb.sub(o=(0.27, 3.3, 0.4485), yaw=1.3), r, "img_news2", w=0.3, h=0.21)
    tumbler(Dr, Fb.sub(o=(0.2, -0.45, 0.4485)), r)
    ya, yb_, zs = seat
    newspaper(Dr, Fs.sub(o=(0.3, (ya + yb_) / 2 + 0.02, zs + 0.004), yaw=0.25), r, "img_news2", w=0.46, h=0.33, th=0.0025, vr=(0.0, 1.0), lift=0.05)
    pot(Dr, Fs.sub(o=(-0.45, (ya + yb_) / 2 + 0.05, zs + 0.0035)), r)
    yb0, yc0, Hp = ptop
    pot(Dr, Fp.sub(o=(-0.5, (yb0 + yc0) / 2, Hp)), r, quart=True, fill=0.1)
    tumbler(Dr, Fp.sub(o=(-0.27, (yb0 + yc0) / 2 + 0.05, Hp)), r)
    newspaper(Dr, Fp.sub(o=(0.38, (yb0 + yc0) / 2, Hp), yaw=0.2), r, "img_ballad", w=0.24, h=0.32, th=0.0018, vr=(0.0, 1.0), lift=0.03)
    for i in range(3):
        coin(Dr, Fp.sub(o=(-0.1 + i * 0.045 + r.normal(0, 0.008), (yb0 + yc0) / 2 + r.normal(0, 0.03), Hp)), r, (0, 0, 1)[i])
    yc = yc0 - 0.02
    box(G["Piano"]["piano"], Fp, -0.22, 0.22, yc + 0.03, yc + 0.045, 0.8335, 0.848, tone=0.5)                      # music desk ledge
    card_img(Dr["img_ballad"], Fp.sub(o=(0.03, yc + 0.0225, 0.8335 + 0.162), pitch=0.085, roll=0.02), 0.24, 0.32, 0.0, th=0.0006, nu=5, nv=7, ur=(1.0, 0.0))
    card_img(Dr["img_ballad"], Fp.sub(o=(-0.06, yc + 0.019, 0.8335 + 0.165), pitch=0.075, roll=-0.03), 0.24, 0.33, 0.0, th=0.0006, nu=5, nv=7, ur=(1.0, 0.0), vr=(0.0, 1.0))

    # ---- on the walls
    Pw = G["Wall"]
    WI = S.WALL_ITEMS
    for name, key, style, cord in (("print_racehorse", "img_racehorse", 0, True), ("print_prize_fighter", "img_fighter", 1, False),
                                   ("print_sailing_ship", "img_ship", 1, True), ("print_bridge_river", "img_bridge", 0, True)):
        owner, wall, a, z, w, h = WI[name]
        framed(Pw, S, wall_fr(S, wall, a, z), w, h, key, r, style, cord)
    clock(Pw, S, r)
    owner, wall, a, z, w, h = WI["bill_playbill"]
    bill(Pw, wall_fr(S, wall, a, z), w, h, "img_playbill", r, peel=[(1, 1, 0.06, 1.0)], rip=(0, 0, 0.06), crook=0.01)
    bill(Pw, wall_fr(S, wall, a - 0.005, z + h / 2 + 0.19), 0.3, 0.42, "img_murder", r, peel=[(0, 0, 0.05, 0.8)], crook=0.03, lift=0.0022, tear=0.3)
    bill(Pw, wall_fr(S, wall, a + 0.02, z - h / 2 + 0.14), 0.27, 0.38, "img_caution", r, peel=[(1, 0, 0.07, 1.2)], crook=-0.045, lift=0.0022, tear=0.7)
    bill(Pw, wall_fr(S, "N", -5.03, 2.2), 0.25, 0.35, "img_vigilance", r, peel=[(1, 1, 0.05, 1.0)], crook=0.02, rip=(0, 1, 0.04))
    bill(Pw, wall_fr(S, "E", 2.5, 2.15), 0.3, 0.42, "img_boxing", r, peel=[(0, 0, 0.06, 1.0), (1, 1, 0.03, 0.8)], crook=-0.02)
    bill(Pw, wall_fr(S, "N", 4.4, 2.3), 0.56, 0.42, "img_stout", r, peel=[(1, 0, 0.07, 1.0)], crook=0.012, tear=0.8)

    # ---- the floor
    D = sawdust(col, S, M, r)
    litter(G["Floor"], S, reg, D, r)

    for P in G.values():
        P.objs(col, M)
    reg.report()



TEST_VIEWS = [
    ((-4.7, -4.6, 1.65), (3.2, 0.6, 1.3), 18),                    # 0 the Door camera
    ((1.6, -3.8, 1.6), (-3.8, 4.6, 1.2), 20),                     # 1 the Hearth camera
    ((-2.75, -1.55, 1.3), (-3.9, -0.6, 0.62), 28),                # 2 a table and its chairs from 1.5 m
    ((1.55, -0.42, 1.08), (1.12, 0.1, 0.62), 30),                 # 3 a chair seat and back
    ((-3.52, -0.93, 1.08), (-3.9, -0.6, 0.75), 32),               # 4 the dominoes
    ((-0.02, -4.2, 1.25), (-0.45, -4.82, 0.8), 26),               # 5 the piano keyboard
    ((-4.62, -3.85, 1.45), (-3.7, -5.05, 1.15), 24),               # 6 the coat stand
    ((-4.65, -3.55, 0.95), (-5.78, -4.22, 0.55), 28),             # 7 the bench end
    ((-0.05, -4.98, 2.22), (-0.42, -5.45, 2.3), 28),              # 8 a framed print
    ((-3.48, -0.98, 0.3), (-3.78, -0.72, 0.03), 28),              # 9 sawdust at a table foot
    ((0.95, 3.85, 1.25), (-0.25, 5.1, 0.8), 24),                  # 10 the settle
    ((1.1, 4.5, 1.95), (1.4, 5.45, 2.08), 28),                   # 11 the clock
    ((-3.55, -4.72, 2.25), (-3.95, -5.5, 2.4), 24),               # 12 the bills by the door
    ((-2.75, -3.95, 0.5), (-2.2, -4.6, 0.05), 28),                # 13 a spittoon and the sawdust
    ((-3.3, 1.7, 1.35), (-4.1, 2.4, 0.75), 28),                   # 14 crib and the tipped chair
    ((-0.1, 2.9, 1.2), (-0.6, 3.6, 0.76), 30),                    # 15 the deal-topped table
    ((-3.0, -4.3, 1.95), (-3.7, -5.05, 1.8), 35),                 # 16 hats on the stand
    ((-0.5, -3.2, 1.15), (-1.0, -3.6, 0.76), 32),                 # 17 the paper and the plate
    ((-5.0, 2.3, 0.9), (-5.72, 1.45, 0.46), 35),                  # 18 the glove on the bench
    ((-3.4, -2.9, 1.2), (-4.0, -3.4, 0.75), 30),                  # 19 the chipped table
    ((-4.8, -2.05, 0.72), (-4.54, -2.7, 0.3), 30),                # 20 chair legs, stretchers and a mended leg
    ((-4.7, -4.6, 1.5), (-3.7, -5.05, 1.2), 24),                  # 21 the coats from the Door camera's own position, 1.1 m (the main camera's view of them)
]
