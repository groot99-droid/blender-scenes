"""hall2 joinery: the west gallery with its screen and balustrade, the stair, the linenfold wainscot, the long table
and benches. All dark aged oak.

Every timber is its own closed mesh island, joined per assembly into a handful of objects. Square stock is lofted with
real stopped chamfers, turned work is lathed, tracery and shaped boards are cut from outlines, linenfold and carved
flowers are modelled as carved relief (dense height grids). A small bevel modifier softens every arris.
Grain runs along each timber through a UV map (u = along the grain in metres); two point attributes carry a per-piece
tone (h2tone) and a wear amount (h2wear) into the oak material.
"""
import math

import bmesh
import bpy
import numpy as np

PI = math.pi


# ------------------------------------------------------------------------------------------------ geometry collector
class Asm:
    """Collects separate closed pieces as numpy chunks and turns them into one object."""

    def __init__(self, seed):
        self.v, self.lv, self.ps, self.uv, self.tone, self.wear = [], [], [], [], [], []
        self.n = 0
        self.rng = np.random.default_rng(seed)

    def add(self, verts, loops, sizes, uvs, wear=0.0, tone=None):
        verts = np.asarray(verts, np.float64).reshape(-1, 3)
        n = len(verts)
        self.v.append(verts)
        self.lv.append(np.asarray(loops, np.int64).ravel() + self.n)
        self.ps.append(np.asarray(sizes, np.int64).ravel())
        self.uv.append(np.asarray(uvs, np.float64).reshape(-1, 2) + self.rng.random(2) * (6.0, 3.0))
        self.tone.append(np.full(n, self.rng.random() if tone is None else tone))
        self.wear.append(np.broadcast_to(np.asarray(wear, np.float64), (n,)).copy())
        self.n += n

    # a stack of rings (k, n, 3), closed round each ring; grain runs along the stack
    def tube(self, rings, caps=True, **kw):
        rings = np.asarray(rings, np.float64)
        k, n, _ = rings.shape
        d = np.linalg.norm(np.diff(rings, axis=0), axis=2)
        U = np.vstack([np.zeros((1, n)), np.cumsum(d, 0)])
        e = np.linalg.norm(np.roll(rings, -1, axis=1) - rings, axis=2)
        V = np.hstack([np.zeros((k, 1)), np.cumsum(e, 1)])
        V = np.broadcast_to(V.mean(0), V.shape)                           # same across-grain coordinate on every ring: grain runs straight
        UV = np.stack([np.hstack([U, U[:, :1]]), V], -1)
        idx = np.arange(k * n).reshape(k, n)
        nxt = np.roll(idx, -1, axis=1)
        quads = np.stack([idx[:-1], nxt[:-1], nxt[1:], idx[1:]], -1).reshape(-1)
        quv = np.stack([UV[:-1, :-1], UV[:-1, 1:], UV[1:, 1:], UV[1:, :-1]], 2).reshape(-1, 2)
        loops, sizes, uvs = [quads], [np.full((k - 1) * n, 4)], [quv]
        if caps:
            for ring, ids in ((rings[0], idx[0][::-1]), (rings[-1], idx[-1])):
                c = ring.mean(0)
                e1 = ring[0] - c
                e1 /= max(np.linalg.norm(e1), 1e-9)
                nrm = np.cross(ring[1] - ring[0], ring[2] - ring[1])
                if np.linalg.norm(nrm) < 1e-12:
                    nrm = np.cross(ring[1] - c, ring[2] - c)
                nrm /= max(np.linalg.norm(nrm), 1e-12)
                e2 = np.cross(nrm, e1)
                puv = np.stack([(ring - c) @ e2 * 0.2, (ring - c) @ e1], -1)       # end grain: little streaking
                order = ids - idx[0][0] if ids[0] < n else ids - idx[-1][0]
                loops.append(ids)
                sizes.append([n])
                uvs.append(puv[order % n])
        self.add(rings.reshape(-1, 3), np.concatenate(loops), np.concatenate([np.ravel(s) for s in sizes]), np.concatenate(uvs), **kw)

    # an open carved surface (nu, nv, 3); grain along j
    def grid(self, P, flip=False, **kw):
        P = np.asarray(P, np.float64)
        nu, nv, _ = P.shape
        dj = np.linalg.norm(np.diff(P, axis=1), axis=2)
        U = np.hstack([np.zeros((nu, 1)), np.cumsum(dj, 1)])
        di = np.linalg.norm(np.diff(P, axis=0), axis=2)
        V = np.vstack([np.zeros((1, nv)), np.cumsum(di, 0)])
        UV = np.stack([U, V], -1)
        idx = np.arange(nu * nv).reshape(nu, nv)
        a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
        ua, ub, uc, ud = UV[:-1, :-1], UV[1:, :-1], UV[1:, 1:], UV[:-1, 1:]
        if flip:
            b, d, ub, ud = d, b, ud, ub
        quads = np.stack([a, b, c, d], -1).reshape(-1)
        quv = np.stack([ua, ub, uc, ud], 2).reshape(-1, 2)
        self.add(P.reshape(-1, 3), quads, np.full((nu - 1) * (nv - 1), 4), quv, **kw)

    # a board cut to an outline (with holes), thickness along G from t0 to t1; grain: 2D direction in the outline plane
    def plate(self, outer, holes, fr, t0, t1, grain=(1.0, 0.0), **kw):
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
            z0 = np.zeros(m)                                             # edges: grain still runs along g, straight
            uvs.append(np.stack([np.column_stack([u[i0], z0]), np.column_stack([u[i1], z0]),
                                 np.column_stack([u[i1], z0 + th]), np.column_stack([u[i0], z0 + th])], 1).reshape(-1, 2))
            start += m
        self.add(np.vstack([front, back]), np.concatenate(loops), np.concatenate(sizes), np.concatenate(uvs), **kw)

    def obj(self, name, col, mat, bevel=0.0015, seg=2, recalc=True, sharp=None):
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
        uvl = me.uv_layers.new(name="h2uv")
        uvl.uv.foreach_set("vector", np.concatenate(self.uv).ravel())
        for nm, arr in (("h2tone", self.tone), ("h2wear", self.wear)):
            at = me.attributes.new(nm, "FLOAT", "POINT")
            at.data.foreach_set("value", np.concatenate(arr))
        if recalc:
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            bm.to_mesh(me)
            bm.free()
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        if sharp:
            me.set_sharp_from_angle(angle=sharp)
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
        return ob


def frame(o, A, B, G):
    M = np.array([A, B, G], np.float64)
    o = np.asarray(o, np.float64)
    return lambda p: np.asarray(p, np.float64) @ M + o


X, Y, Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


def neg(a):
    return (-a[0], -a[1], -a[2])


def oct_ring(a, b, c, ca=0.0, cb=0.0):
    c = min(c, a * 0.9, b * 0.9)
    return np.array([(a, -(b - c)), (a, b - c), (a - c, b), (-(a - c), b), (-a, b - c), (-a, -(b - c)), (-(a - c), -b), (a - c, -b)]) + (ca, cb)


def post(asm, fr, stations, ca=0.0, cb=0.0, **kw):
    """Square stock along G. stations: (g, half a, half b, chamfer)."""
    rings = [np.column_stack([oct_ring(a, b, c, ca, cb), np.full(8, g)]) for g, a, b, c in stations]
    asm.tube(fr(np.array(rings)), **kw)


def stopped(asm, fr, a, b, g0, g1, c=0.012, stop=0.06, c0=0.0035, ca=0.0, cb=0.0, **kw):
    """Square stock with chamfers that stop short of both ends."""
    L = g1 - g0
    if L < 2 * stop + 5 * c:
        st = [(g0, a, b, c0), (g1, a, b, c0)]
    else:
        st = [(g0, a, b, c0), (g0 + stop, a, b, c0), (g0 + stop + 1.6 * c, a, b, c),
              (g1 - stop - 1.6 * c, a, b, c), (g1 - stop, a, b, c0), (g1, a, b, c0)]
    post(asm, fr, st, ca, cb, **kw)


def box(asm, fr, a0, a1, b0, b1, g0, g1, c=0.003, **kw):
    post(asm, fr, [(g0, (a1 - a0) / 2, (b1 - b0) / 2, c), (g1, (a1 - a0) / 2, (b1 - b0) / 2, c)], (a0 + a1) / 2, (b0 + b1) / 2, **kw)


def prism(asm, fr, sec, g0, g1, **kw):
    sec = np.asarray(sec, np.float64)
    rings = [np.column_stack([sec, np.full(len(sec), g)]) for g in (g0, g1)]
    asm.tube(fr(np.array(rings)), **kw)


def lathe(asm, fr, prof, seg=20, rot=0.0, mod=None, **kw):
    prof = np.asarray(prof, np.float64)
    th = rot + np.arange(seg) * 2 * PI / seg
    r = prof[:, 0][:, None] * np.ones((1, seg))
    if mod is not None:
        r = r * mod(th[None, :], prof[:, 1][:, None])
    rings = np.stack([r * np.cos(th), r * np.sin(th), prof[:, 1][:, None] * np.ones((1, seg))], -1)
    asm.tube(fr(rings), **kw)


def spline(pts, n):
    """Smooth curve through control points (param, value) sampled at n points, monotone-ish (no overshoot blow-ups)."""
    pts = np.asarray(pts, np.float64)
    t = np.linspace(pts[0, 0], pts[-1, 0], n)
    x, y = pts[:, 0], pts[:, 1]
    m = np.gradient(y, x)
    i = np.clip(np.searchsorted(x, t) - 1, 0, len(x) - 2)
    h = x[i + 1] - x[i]
    s = (t - x[i]) / h
    return t, (2 * s ** 3 - 3 * s ** 2 + 1) * y[i] + (s ** 3 - 2 * s ** 2 + s) * h * m[i] + (-2 * s ** 3 + 3 * s ** 2) * y[i + 1] + (s ** 3 - s ** 2) * h * m[i + 1]


def peg(asm, p, n, r=0.0048, proud=0.0025):
    n = np.asarray(n, np.float64)
    a = np.cross(n, (0.0, 0.0, 1.0))
    if np.linalg.norm(a) < 1e-6:
        a = np.array([1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    rr = r * asm.rng.uniform(0.85, 1.15)
    pr = proud * asm.rng.uniform(0.2, 1.4)
    lathe(asm, frame(p, a, b, n), [(rr, -0.006), (rr, pr * 0.5), (rr * 0.72, pr)], seg=7, rot=asm.rng.random() * 6)


def smooth(x, e0, e1):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------------------------------------ tracery outlines
def star_outline(inside, c, R, n=96):
    """Boundary of a region that is star-shaped about c, by bisection along n rays."""
    th = np.arange(n) * 2 * PI / n
    dx, dy = np.cos(th), np.sin(th)
    lo, hi = np.zeros(n), np.full(n, R)
    for _ in range(26):
        mid = (lo + hi) / 2
        ins = inside(c[0] + mid * dx, c[1] + mid * dy)
        lo = np.where(ins, mid, lo)
        hi = np.where(ins, hi, mid)
    return np.column_stack([c[0] + lo * dx, c[1] + lo * dy])


def foils(c, rho, n=3, rot=PI / 2, off=0.5, lobe=0.5, samples=60):
    """Outline of a trefoil / quatrefoil: n round lobes meeting in sharp cusps (n=1: a plain round eye)."""
    if n == 1:
        th = np.arange(samples) * 2 * PI / samples
        return np.column_stack([c[0] + lobe * rho * np.cos(th), c[1] + lobe * rho * np.sin(th)])
    h = PI / n
    dc = off * math.cos(h) + math.sqrt(max(lobe * lobe - (off * math.sin(h)) ** 2, 1e-9))
    per = max(6, samples // n)
    pts = []
    for i in range(n):
        ph = rot + i * 2 * PI / n
        cx, cy = off * math.cos(ph), off * math.sin(ph)
        a0 = math.atan2(dc * math.sin(ph - h) - cy, dc * math.cos(ph - h) - cx)
        a1 = math.atan2(dc * math.sin(ph + h) - cy, dc * math.cos(ph + h) - cx)
        while a1 < a0:
            a1 += 2 * PI
        for t in np.linspace(a0, a1, per, endpoint=False):
            pts.append((c[0] + rho * (cx + lobe * math.cos(t)), c[1] + rho * (cy + lobe * math.sin(t))))
    return np.array(pts)


def foil_arch(w, h, x0=0.0, z0=0.0, samples=120):
    """A tall panel opening with a cusped (trefoil) pointed head. Width w, total height h, bottom centre at (x0, z0)."""
    zs = h - 0.78 * w

    def inside(x, z):
        x = x - x0
        z = z - z0
        rect = (np.abs(x) < w / 2) & (z > 0) & (z < zs + 0.02 * w)
        side = ((np.abs(x) - 0.21 * w) ** 2 + (z - zs - 0.03 * w) ** 2) < (0.29 * w) ** 2
        top = (((x - 0.25 * w) ** 2 + (z - zs - 0.38 * w) ** 2) < (0.47 * w) ** 2) & (((x + 0.25 * w) ** 2 + (z - zs - 0.38 * w) ** 2) < (0.47 * w) ** 2)
        return rect | side | top
    return star_outline(inside, (x0, z0 + zs - 0.03 * w), h * 1.2, samples)


def rect(x0, x1, z0, z1):
    return np.array([(x0, z0), (x1, z0), (x1, z1), (x0, z1)])


# ------------------------------------------------------------------------------------------------ carved relief
_LINEN = {}


def linen_grid(w, h, variant, depth=0.019):
    """Linenfold: height grid in local (x across, z up, d out). Returns (nu, nv, 3) with columns across and rows up."""
    key = (round(w, 4), round(h, 4), variant)
    if key in _LINEN:
        return _LINEN[key]
    r = np.random.default_rng(900 + variant * 17 + int(h * 1000))
    wl = w / 2 - 0.034
    k1, k2 = 0.3 + r.uniform(-0.03, 0.03), 0.62 + r.uniform(-0.03, 0.03)
    if variant % 3 == 2:
        k1, k2 = 0.22 + r.uniform(-0.02, 0.02), 0.58 + r.uniform(-0.03, 0.03)
    D = depth * r.uniform(0.9, 1.1)
    xs = np.concatenate([[-w / 2 - 0.008, -wl - 0.0016], np.linspace(-wl, wl, 53), [wl + 0.0016, w / 2 + 0.008]])
    zt = h / 2 - 0.034 - r.uniform(0, 0.006)
    cut = 0.046 * r.uniform(0.88, 1.12)
    zone = np.arange(zt + 0.005, zt - cut - 0.012, -0.0028)[::-1]
    zrows = np.concatenate([[-h / 2 - 0.008], -zone[::-1], [-h * 0.12, h * 0.12], zone, [h / 2 + 0.008]])
    xx, zz = np.meshgrid(xs, zrows, indexing="ij")
    q = np.abs(xx) / wl
    p = np.zeros_like(q)
    knots = [0.0, k1, k2, 1.0] if k2 < 0.99 else [0.0, k1, 1.0]
    for a, b in zip(knots[:-2], knots[1:-1]):
        f = np.clip((q - a) / (b - a), 0, 1)
        m = (q >= a) & (q <= b)
        p = np.where(m, 1 - 0.9 * np.sin(PI * f ** 0.75) ** 0.85, p)
    a = knots[-2]
    f = np.clip((q - a) / (1 - a), 0, 1)
    p = np.where(q >= a, 0.36 + 0.64 * np.sqrt(np.clip(1 - f * f, 0, 1)), p)
    inx = (q <= 1.0).astype(float)
    az = np.abs(zz)
    zA = zt - cut * (1 - p) ** 0.8
    zB = zt - 0.005 - 0.6 * cut * p
    mA = smooth(zA - az, 0.0, 0.004)
    mB = smooth(zB - az, 0.0, 0.004)
    hA = D * (0.22 + 0.78 * p)
    hB = D * (0.14 + 0.22 * (1 - p))
    tool = 0.00035 * (np.sin(zz * 61 + xx * 9 + variant) + np.sin(zz * 23 - xx * 31 + 2 * variant))       # the carver's uneven hand
    d = (mA * hA + (1 - mA) * mB * hB + tool * mA) * inx
    _LINEN[key] = np.stack([xx, zz, d], -1)
    return _LINEN[key]


_FLOWER = {}


def flower_grid(size, relief, variant, n=23):
    key = (round(size, 4), variant)
    if key not in _FLOWER:
        u = np.linspace(-1, 1, n)
        uu, vv = np.meshgrid(u, u, indexing="ij")
        r = np.hypot(uu, vv)
        th = np.arctan2(vv, uu) + (PI / 4 if variant % 2 else 0.0)
        R = 0.5 + 0.45 * np.abs(np.cos(2 * th)) ** 0.8
        petal = np.clip(1 - (r / R) ** 2, 0, 1) ** 0.6 * (0.5 + 0.5 * np.abs(np.cos(2 * th)) ** 1.5) * smooth(r, 0.12, 0.3)
        vein = 1 - 0.25 * np.exp(-(np.sin(2 * th) * r * 6) ** 2) * smooth(r, 0.2, 0.5)
        boss = 0.75 * np.clip(1 - (r / 0.24) ** 2, 0, 1) ** 0.5
        hgt = np.maximum(petal * vein, boss) * relief
        _FLOWER[key] = np.stack([uu * size / 2, vv * size / 2, hgt], -1)
    return _FLOWER[key]


def place_grid(asm, fr, P, sx=1.0, sz=1.0, **kw):
    """fr maps local (x across, z up, d out). Works out the winding so the carved face looks outward."""
    Q = fr(P * (sx, sz, 1.0))
    e = fr(np.eye(3)) - fr(np.zeros(3))
    flip = float(np.dot(np.cross(e[0], e[1]), e[2])) < 0
    asm.grid(Q, flip=flip, **kw)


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

    def mapping(self, vec, scale, rot=(0, 0, 0), loc=(0, 0, 0)):
        n = self.N("ShaderNodeMapping")
        n.inputs["Scale"].default_value, n.inputs["Rotation"].default_value, n.inputs["Location"].default_value = scale, rot, loc
        self.L(vec, n.inputs["Vector"])
        return n.outputs[0]

    def step(self, x, e0, e1, lo=0.0, hi=1.0):
        n = self.N("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        self._in(n.inputs[0], x)
        for i, v in zip((1, 2, 3, 4), (e0, e1, lo, hi)):
            n.inputs[i].default_value = v
        return n.outputs[0]

    def attr(self, name):
        n = self.N("ShaderNodeAttribute")
        n.attribute_name = name
        return n.outputs["Fac"] if "Fac" in n.outputs else n.outputs[2]


def oak(name, dust_up=0.5, table=False, floor=False, light=1.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    q = NT(nt)
    out = q.N("ShaderNodeOutputMaterial")
    bsdf = q.N("ShaderNodeBsdfPrincipled")
    q.L(bsdf.outputs[0], out.inputs["Surface"])
    tc = q.N("ShaderNodeTexCoord")
    sep = q.N("ShaderNodeSeparateXYZ")
    q.L(tc.outputs["UV"], sep.inputs[0])
    tone, wear = q.attr("h2tone"), q.attr("h2wear")
    comb = q.N("ShaderNodeCombineXYZ")
    q.L(sep.outputs[0], comb.inputs[0])
    q.L(sep.outputs[1], comb.inputs[1])
    q.L(q.math("MULTIPLY", tone, 37.0), comb.inputs[2])
    g = comb.outputs[0]
    geo = q.N("ShaderNodeNewGeometry")

    grain = q.noise(q.mapping(g, (1.3, 60.0, 1.0)), 1.0, 5.0, 0.62, 0.7)
    band = q.noise(q.mapping(g, (0.5, 7.0, 1.0)), 1.0, 3.0, 0.5, 1.6)
    fibre = q.noise(q.mapping(g, (9.0, 520.0, 1.0)), 1.0, 2.0, 0.5)
    fig = q.math("ADD", q.math("MULTIPLY", grain, 0.62), q.math("MULTIPLY", band, 0.38))
    k = light
    col = q.ramp(fig, [(0.36, (0.005 * k, 0.0032 * k, 0.0022 * k)), (0.5, (0.02 * k, 0.012 * k, 0.0072 * k)), (0.66, (0.052 * k, 0.031 * k, 0.017 * k))])
    col = q.mix(1.0, col, q.ramp(tone, [(0.0, (0.5, 0.48, 0.48)), (1.0, (1.4, 1.3, 1.18))]), "MULTIPLY")
    grime = q.noise(tc.outputs["Object"], 0.9, 5.0, 0.62, 0.5)
    col = q.mix(1.0, col, q.ramp(grime, [(0.3, (0.45, 0.43, 0.42)), (0.7, (1.15, 1.12, 1.1))]), "MULTIPLY")
    pore = q.step(q.noise(q.mapping(g, (26.0, 800.0, 1.0)), 1.0, 1.0, 0.5), 0.6, 0.68)
    col = q.mix(q.math("MULTIPLY", pore, 0.6), col, (0.003, 0.002, 0.0015))
    rays = q.step(q.noise(q.mapping(g, (22.0, 190.0, 1.0)), 1.0, 1.0, 0.5), 0.66, 0.74)
    col = q.mix(q.math("MULTIPLY", rays, 0.3), col, (0.075 * k, 0.048 * k, 0.028 * k))
    # splits and checks running with the grain
    cn = q.noise(q.mapping(g, (0.8, 17.0, 1.0)), 1.0, 2.0, 0.5, 0.4)
    line = q.step(q.math("ABSOLUTE", q.math("SUBTRACT", cn, 0.5)), 0.0, 0.011, 1.0, 0.0)
    gate = q.step(q.noise(q.mapping(g, (0.45, 2.6, 1.0)), 1.0, 2.0, 0.5), 0.52, 0.6)
    crack = q.math("MULTIPLY", line, gate)
    col = q.mix(crack, col, (0.003, 0.002, 0.0015))
    # the hand of the workman: adze and plane ripples
    tool = q.noise(q.mapping(g, (7.0, 16.0, 1.0)), 1.0, 1.0, 0.4)
    # worn arrises, dusty hollows
    pt = geo.outputs["Pointiness"]
    edge = q.step(pt, 0.515, 0.6)
    cav = q.step(pt, 0.40, 0.49, 1.0, 0.0)
    nrm = q.N("ShaderNodeSeparateXYZ")
    q.L(geo.outputs["Normal"], nrm.inputs[0])
    up = q.step(nrm.outputs[2], 0.55, 0.95)
    patch = q.step(q.noise(tc.outputs["Object"], 2.3, 4.0, 0.6), 0.3, 0.75)
    rub = q.math("MAXIMUM", q.math("MULTIPLY", edge, 0.75), wear)
    col = q.mix(q.math("MULTIPLY", rub, 0.55), col, q.mix(0.5, col, (0.11 * k, 0.07 * k, 0.04 * k)))
    dust = q.math("MULTIPLY", q.math("ADD", q.math("MULTIPLY", up, dust_up), q.math("MULTIPLY", cav, 0.8), clamp=True),
                  q.math("ADD", 0.35, q.math("MULTIPLY", patch, 0.65)))
    dust = q.math("MULTIPLY", dust, q.math("SUBTRACT", 1.0, q.math("MULTIPLY", wear, 0.85), clamp=True))
    rough = q.math("ADD", 0.46, q.math("MULTIPLY", fibre, 0.34))
    rough = q.math("SUBTRACT", rough, q.math("MULTIPLY", rub, 0.2))
    height = q.math("ADD", q.math("MULTIPLY", fibre, 0.22), q.math("MULTIPLY", grain, 0.5))
    height = q.math("ADD", height, q.math("MULTIPLY", tool, 2.6 if not table else 1.2))
    height = q.math("SUBTRACT", height, q.math("MULTIPLY", pore, 0.8))
    height = q.math("SUBTRACT", height, q.math("MULTIPLY", crack, 3.0))
    if table or floor:
        ob = q.mapping(g, (1.0, 1.0, 0.0))
        scar = None
        for i, (ang, sc) in enumerate(((0.35, 1.0), (-0.6, 1.3), (1.25, 0.8), (-1.2, 1.1))):
            sn = q.noise(q.mapping(q.mapping(ob, (1, 1, 1), (0, 0, ang), (i * 3.1, i * 1.7, 0)), (2.6 * sc, 150.0 * sc, 1.0)), 1.0, 0.0, 0.5)
            s = q.step(sn, 0.64 if table else 0.7, 0.66 if table else 0.72)
            scar = s if scar is None else q.math("MAXIMUM", scar, s)
        where = q.step(q.noise(ob, 1.1, 3.0, 0.6), 0.35, 0.6)
        scar = q.math("MULTIPLY", scar, q.math("ADD", 0.12, q.math("MULTIPLY", where, 0.88)))
        col = q.mix(q.math("MULTIPLY", scar, 0.8), col, (0.006, 0.004, 0.003))
        height = q.math("SUBTRACT", height, q.math("MULTIPLY", scar, 2.5))
        if table:
            st = q.noise(ob, 2.2, 4.0, 0.65, 0.8)
            stain = q.step(st, 0.52, 0.6)
            col = q.mix(q.math("MULTIPLY", stain, 0.72), col, q.mix(0.7, col, (0.004, 0.003, 0.003)))
            pale = q.step(q.noise(ob, 0.9, 3.0, 0.6), 0.5, 0.75)
            col = q.mix(q.math("MULTIPLY", pale, 0.3), col, (0.12, 0.08, 0.048))
            rough = q.math("SUBTRACT", rough, q.math("MULTIPLY", stain, 0.18))
            rough = q.math("SUBTRACT", rough, 0.03)
    col = q.mix(q.math("MULTIPLY", dust, 0.6), col, (0.075, 0.066, 0.056))
    rough = q.math("ADD", rough, q.math("MULTIPLY", dust, 0.45), clamp=True)
    q.L(col, bsdf.inputs["Base Color"])
    q.L(rough, bsdf.inputs["Roughness"])
    bump = q.N("ShaderNodeBump")
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 0.7, 0.0028
    q.L(height, bump.inputs["Height"])
    q.L(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


# ------------------------------------------------------------------------------------------------ framed panelling
def panel_run(fr_asm, pn_asm, tr_asm, o, S, N, length, bands, kinds, back, front, ground, pitch=0.42, stile=0.086, pegs=True, backboard=False):
    """Framed panelling along S from o, facing N. bands: rails (z0, z1) bottom to top; kinds: panel kind per tier."""
    rng = fr_asm.rng
    o = np.asarray(o, np.float64)
    fR = frame(o, Z, N, S)                 # rails: section (z, d), extruded along s
    fL = frame(o, S, Z, N)                 # panels and plates: (s, z, d)
    n = max(1, round((length - stile) / pitch))
    cw = (length - stile) / n
    cs = [stile / 2 + i * cw for i in range(n + 1)]
    dm, dh = (back + front) / 2, (front - back) / 2
    # rails, in lengths butted on a muntin
    cuts = [0.0]
    while length - cuts[-1] > 4.2:
        i = min(range(n + 1), key=lambda j: abs(cs[j] - (cuts[-1] + rng.uniform(2.6, 3.6))))
        if cs[i] <= cuts[-1] + 0.5 or length - cs[i] < 0.8:
            break
        cuts.append(cs[i])
    cuts.append(length)
    for bi, (z0, z1) in enumerate(bands):
        c1 = 0.012 if bi < len(bands) - 1 else 0.004
        c2 = 0.009 if bi > 0 else 0.004
        for a, b in zip(cuts[:-1], cuts[1:]):
            jz = rng.uniform(-0.001, 0.001)
            sec = [(z0 + jz, back), (z0 + jz, front - c2), (z0 + c2 + jz, front), (z1 - c1 + jz, front), (z1 + jz, front - c1), (z1 + jz, back)]
            prism(fr_asm, fR, sec, a + (0.0012 if a > 0 else 0), b - (0.0012 if b < length else 0))
    for ti, kind in enumerate(kinds):
        z0, z1 = bands[ti][1], bands[ti + 1][0]
        for i, s in enumerate(cs):
            hw = stile / 2 * rng.uniform(0.96, 1.04)
            stopped(fr_asm, frame(o + np.array(S) * (s + rng.uniform(-0.002, 0.002)), S, N, Z), hw, dh, z0, z1, c=0.011, stop=0.05 + rng.uniform(0, 0.02), cb=dm)
            if pegs:
                for zc, sg in ((z0 - 0.03, 1), (z1 + 0.03, -1)):
                    for ds in (-0.017, 0.017):
                        if rng.random() < 0.93:
                            peg(fr_asm, fL((s + ds + rng.uniform(-0.004, 0.004), zc + rng.uniform(-0.006, 0.006), front)), N)
        ow, oh = cw - stile, z1 - z0
        for i in range(n):
            sc, zc = cs[i] + cw / 2, (z0 + z1) / 2
            if kind == "linen":
                var = int(rng.integers(0, 6))
                P = linen_grid(0.33, oh, var)
                sx = (ow + 0.016) / (0.33 + 0.016) * (-1 if rng.random() < 0.5 else 1)
                place_grid(pn_asm, frame(fL((sc, zc, ground)), S, Z, N) if sx > 0 else frame(fL((sc, zc, ground)), neg(S), Z, N), P, abs(sx), 1.0)
                if backboard:
                    box(pn_asm, frame(fL((sc, zc, 0)), S, N, Z), -ow / 2 - 0.006, ow / 2 + 0.006, back + 0.012, ground - 0.002, -oh / 2 - 0.006, oh / 2 + 0.006, c=0.002)
            elif kind == "blind":
                box(pn_asm, frame(fL((sc, zc, 0)), S, N, Z), -ow / 2 - 0.006, ow / 2 + 0.006, back + 0.012, ground, -oh / 2 - 0.006, oh / 2 + 0.006, c=0.002)
                w = ow - 0.075
                holes = [foil_arch(w, oh - 0.17, 0.0, -oh / 2 + 0.06)]
                for sg in (-1, 1):
                    holes.append(foils((sg * (ow / 2 - 0.05), oh / 2 - 0.062), 0.034, 3, PI / 2 + rng.uniform(-0.1, 0.1), samples=36))
                tr_asm.plate(rect(-ow / 2 - 0.005, ow / 2 + 0.005, -oh / 2 - 0.005, oh / 2 + 0.005), holes, frame(fL((sc, zc, 0)), S, Z, N), ground, ground + 0.02, grain=(0, 1))
            elif kind == "pierced":
                rho = min(ow, oh) / 2 - 0.035
                holes = [foils((0, 0), rho, 4, PI / 4, 0.56, 0.44, 96)]
                if oh > ow + 0.2:
                    e = (oh / 2 - rho * 1.06) / 2
                    for sg in (-1, 1):
                        holes.append(foils((0, sg * (oh / 2 - e - 0.012)), e * 0.74, 3, sg * PI / 2, samples=40))
                        for sx in (-1, 1):
                            holes.append(foils((sx * (ow / 2 - 0.04), sg * (rho * 0.8 + 0.02)), 0.024, 1, 0, 0.0, 0.9, 16))
                tr_asm.plate(rect(-ow / 2 - 0.005, ow / 2 + 0.005, -oh / 2 - 0.005, oh / 2 + 0.005), holes, frame(fL((sc, zc, 0)), S, Z, N), dm - 0.014, dm + 0.014, grain=(0, 1))
    return cs


def wainscot_run(fr_asm, pn_asm, o, S, N, length, H, rng):
    bands = [(0.13, 0.235), (1.02, 1.12), (H - 0.22, H - 0.115)]
    panel_run(fr_asm, pn_asm, None, o, S, N, length, bands, ["linen", "linen"], 0.012, 0.05, 0.022, pitch=0.415)
    o = np.asarray(o, np.float64)
    fR = frame(o, Z, N, S)
    # skirting with a moulded top
    sk = [(0.0, 0.0), (0.0, 0.066), (0.105, 0.066), (0.118, 0.06), (0.135, 0.052), (0.15, 0.052), (0.15, 0.0)]
    cap = [(H - 0.118, 0.0), (H - 0.118, 0.058), (H - 0.102, 0.058)]
    for t in np.linspace(0, PI / 2, 7):                                    # hollow cove sweeping out and up
        cap.append((H - 0.102 + 0.05 * math.sin(t), 0.058 + 0.036 * (1 - math.cos(t))))
    cap += [(H - 0.046, 0.094), (H - 0.046, 0.102)]
    for t in np.linspace(-PI / 2, PI / 2, 7):                              # bullnose
        cap.append((H - 0.023 + 0.023 * math.sin(t), 0.102 + 0.012 * math.cos(t)))
    cap += [(H, 0.0)]
    a = 0.0
    while a < length - 1e-6:
        b = min(length, a + rng.uniform(2.8, 4.4))
        if length - b < 0.9:
            b = length
        g = 0.001 if a > 0 else 0.0
        prism(fr_asm, fR, sk, a + g, b - (0.001 if b < length else 0))
        prism(fr_asm, fR, cap, a + g, b - (0.001 if b < length else 0))
        a = b
    # carved billet course under the cap
    fB = frame(o, S, N, Z)
    nb = int(length / 0.058)
    for i in range(nb):
        s = (i + 0.5) * length / nb
        if i % 2 == 0:
            w = 0.0145 * rng.uniform(0.9, 1.08)
            box(fr_asm, fB, s - w, s + w, 0.045, 0.061 + rng.uniform(-0.0015, 0.0015), H - 0.152, H - 0.122, c=0.004)


# ------------------------------------------------------------------------------------------------ turned work
def _arc(z0, z1, r, bulge, n=7):
    t = np.linspace(0, PI, n)
    return [(z0 + (z1 - z0) * (1 - math.cos(a)) / 2, r + bulge * math.sin(a)) for a in t]


def _ease(z0, z1, r0, r1, n=9, k=1.0):
    t = np.linspace(0, 1, n)
    e = (1 - np.cos(PI * t)) / 2
    e = e ** k
    return [(z0 + (z1 - z0) * a, r0 + (r1 - r0) * b) for a, b in zip(t, e)]


def baluster_profile(rng):
    j = lambda v, a=0.004: v + rng.uniform(-a, a)
    b = rng.uniform(0.94, 1.06)                                    # how fat this one was turned
    z1, z2, z3, z4 = j(0.105), j(0.60, 0.01), j(0.70, 0.008), j(0.90, 0.006)
    p = [(0.0, 30), (0.04, 30)]
    p += _ease(0.043, 0.066, 27, 18.5, 6, 0.7)                     # scotia
    p += _arc(0.068, 0.09, 19.5, 6.5 * b)                          # torus
    p += [(0.092, 17), (z1, 16.5)]
    p += _ease(z1 + 0.003, z1 + 0.11, 17, 32 * b, 10, 0.75)        # the vase swells quickly
    p += _ease(z1 + 0.12, z2, 32 * b, 14.5, 16, 1.25)[1:]          # and tapers long
    p += [(z2 + 0.004, 15.5)]
    p += _arc(z2 + 0.006, z2 + 0.03, 16.5, 7.5 * b)                # ring
    p += [(z2 + 0.034, 14)]
    p += _ease(z2 + 0.036, z3, 14, 13, 4)
    p += _arc(z3 + 0.002, z3 + 0.018, 14.5, 5.0)                   # small bead
    p += _ease(z3 + 0.021, z4 - 0.05, 14, 25 * b, 9, 1.4)[0:]      # cup
    p += _ease(z4 - 0.047, z4, 25.5 * b, 18, 6, 1.6)
    p += _arc(z4 + 0.003, z4 + 0.03, 20, 6.5)
    p += [(z4 + 0.034, 26), (z4 + 0.04, 29.5), (1.0, 29.5)]
    p = np.array(p)
    p[:, 0] = np.maximum.accumulate(p[:, 0] + np.arange(len(p)) * 1e-5)
    return p


def baluster(asm, base, H, rng, lean=None):
    p = baluster_profile(rng)
    lx, ly = rng.uniform(-0.006, 0.006, 2) if lean is None else lean
    G = np.array((lx, ly, 1.0))
    lathe(asm, frame(base, X, Y, G), np.column_stack([p[:, 1] * 0.001, p[:, 0] / p[-1, 0] * H]), seg=24, rot=rng.random() * 6)


def finial(asm, base, size, rng, cone=True):
    s = size
    pts = [(0.0, 0.46), (0.05, 0.46), (0.07, 0.3), (0.12, 0.28), (0.15, 0.4), (0.2, 0.42), (0.24, 0.3), (0.3, 0.52), (0.42, 0.92), (0.55, 1.0),
           (0.7, 0.86), (0.84, 0.52), (0.93, 0.22), (0.97, 0.16), (1.0, 0.05)]
    t, r = spline(pts, 64)
    r = np.clip(r, 0.03, None)
    ph = rng.random() * 6

    def mod(th, g):
        body = smooth(g / (2.6 * s), 0.27, 0.36) * (1 - smooth(g / (2.6 * s), 0.9, 0.97))
        return 1 + body * 0.085 * np.cos(8 * th + ph + 9.0 * g / s)          # spiral gadroons
    lathe(asm, frame(base, X, Y, Z), np.column_stack([r * s, t * 2.6 * s]), seg=40, mod=mod if cone else None)


def newel(asm, turned, x, y, z0, z1, a, rng, fin=0.07, plinth=True):
    st = []
    if plinth:
        st += [(z0, a + 0.014, a + 0.014, 0.004), (z0 + 0.13, a + 0.014, a + 0.014, 0.004), (z0 + 0.16, a, a, 0.004)]
    else:
        st += [(z0, a, a, 0.004)]
    st += [(z0 + 0.24, a, a, 0.004), (z0 + 0.27, a, a, 0.018), (z1 - 0.2, a, a, 0.018), (z1 - 0.17, a, a, 0.004),
           (z1 - 0.1, a, a, 0.004), (z1 - 0.085, a + 0.012, a + 0.012, 0.004), (z1 - 0.07, a + 0.004, a + 0.004, 0.004),
           (z1 - 0.045, a + 0.03, a + 0.03, 0.005), (z1 - 0.012, a + 0.03, a + 0.03, 0.005), (z1, a + 0.012, a + 0.012, 0.005)]
    post(asm, frame((x, y, 0), X, Y, Z), st, wear=0.15)
    finial(turned, (x, y, z1 - 0.002), fin, rng)


def handrail_section(w=0.112, h=0.078):
    pts = [(-0.036, 0.0), (0.036, 0.0), (0.04, 0.014), (0.047, 0.018)]
    for t in np.linspace(-PI / 2, PI / 2, 6)[1:-1]:
        pts.append((0.047 + 0.009 * math.cos(t), 0.029 + 0.011 * math.sin(t)))
    pts += [(0.047, 0.04), (0.042, 0.045)]
    for t in np.linspace(0.12, PI - 0.12, 11):
        pts.append((0.047 * math.cos(t) * 0.98, 0.046 + (h - 0.046) * math.sin(t)))
    pts += [(-0.042, 0.045), (-0.047, 0.04)]
    for t in np.linspace(PI / 2, 3 * PI / 2, 6)[1:-1]:
        pts.append((-0.047 + 0.009 * math.cos(t), 0.029 + 0.011 * math.sin(t)))
    pts += [(-0.047, 0.018), (-0.04, 0.014)]
    return np.array(pts) * (w / 0.112, 1.0)


# ------------------------------------------------------------------------------------------------ gallery and screen
def gallery(col, spec, M):
    rng = np.random.default_rng(11)
    GX, GZ = spec.GALLERY["x_front"], spec.GALLERY["floor"]
    Y0, Y1, X0 = spec.Y0, spec.Y1, spec.X0
    st, fl, tr, pn, fr, tu = Asm(1), Asm(2), Asm(3), Asm(4), Asm(5), Asm(6)
    BZ0, BZ1 = GZ - 0.4, GZ - 0.035
    posts_y = [-6.9, -4.6, -2.3, 0.0, 2.3, 4.6, 6.9]
    # posts: plinth, stop-chamfered shaft, moulded capital
    for y in posts_y:
        a = 0.1
        stn = [(0.0, a + 0.03, a + 0.03, 0.005), (0.2, a + 0.03, a + 0.03, 0.005), (0.215, a + 0.036, a + 0.036, 0.008), (0.24, a + 0.03, a + 0.03, 0.006),
               (0.3, a, a, 0.005), (0.4, a, a, 0.005), (0.47, a, a, 0.034), (2.9, a, a, 0.034), (2.97, a, a, 0.005), (3.03, a, a, 0.005),
               (3.045, a + 0.014, a + 0.014, 0.006), (3.07, a + 0.014, a + 0.014, 0.006), (3.085, a, a, 0.005), (3.16, a + 0.004, a + 0.004, 0.005),
               (3.27, a + 0.04, a + 0.04, 0.006), (3.3, a + 0.046, a + 0.046, 0.006), (3.36, a + 0.046, a + 0.046, 0.006), (3.375, a + 0.03, a + 0.03, 0.005), (BZ0 + 0.004, a + 0.03, a + 0.03, 0.005)]
        post(st, frame((GX, y + rng.uniform(-0.004, 0.004), 0), X, Y, Z), stn, wear=0.1)
        for sg in (-1, 1):                                             # carved flower on the east and west faces under the capital
            fx = frame((GX + sg * (a - 0.003), y, 2.78), (0, sg, 0), Z, (sg, 0, 0))
            place_grid(pn, fx, flower_grid(0.13, 0.024, int(rng.integers(0, 2))))
    # the bressumer: moulded and coved on its hall face, flowers set in the cove
    xe, xw = GX + 0.14, GX - 0.14
    sec = [(xw, BZ1), (xw, BZ0 + 0.02), (xw + 0.02, BZ0), (xe - 0.085, BZ0), (xe - 0.085, BZ0 + 0.014)]
    for t in np.linspace(PI, PI / 2, 9):
        sec.append((xe + 0.08 * math.cos(t) - 0.005, BZ0 + 0.014 + 0.08 * math.sin(t)))
    sec += [(xe, BZ0 + 0.094), (xe, BZ0 + 0.112)]
    for t in np.linspace(-PI / 2, PI / 2, 6):
        sec.append((xe + 0.012 * math.cos(t), BZ0 + 0.125 + 0.013 * math.sin(t)))
    sec += [(xe, BZ0 + 0.138), (xe, BZ1)]
    fB = frame((0, 0, 0), X, Z, Y)
    cuts = [Y0 + 0.0, -2.3, 2.3, Y1]
    for a, b in zip(cuts[:-1], cuts[1:]):
        prism(st, fB, sec, a + 0.0015, b - 0.0015)
    for i in range(len(posts_y) - 1):
        for j in range(6):
            y = posts_y[i] + (j + 0.5) * 2.3 / 6 + rng.uniform(-0.01, 0.01)
            cx, cz = xe - 0.005 - 0.08 * 0.7071 + 0.004, BZ0 + 0.014 + 0.08 * 0.7071 - 0.004
            fx = frame((cx, y, cz), Y, (0.7071, 0, 0.7071), (0.7071, 0, -0.7071))
            place_grid(pn, fx, flower_grid(0.082, 0.022, int(rng.integers(0, 2))))
    # joists into the wall, floor boards over them
    for y in np.arange(Y0 + 0.25, Y1 - 0.2, 0.5):
        stopped(st, frame((0, y + rng.uniform(-0.015, 0.015), GZ - 0.035 - 0.09), Y, Z, X), 0.055 * rng.uniform(0.92, 1.08), 0.09, X0 - 0.03, xw + 0.01, c=0.014, stop=0.12)
    xs = [X0 + 0.005]
    while xs[-1] < GX - 0.06 - 0.33:
        xs.append(xs[-1] + rng.uniform(0.2, 0.29))
    xs += [GX - 0.06, xe + 0.035]
    stair_y = spec.STAIR["y1"] - 0.14
    for i, (a, b) in enumerate(zip(xs[:-1], xs[1:])):
        last = i == len(xs) - 2
        y = stair_y + 0.2 if last else Y0 + 0.004
        while y < Y1 - 0.01:
            y2 = min(Y1 - 0.004, y + rng.uniform(2.2, 4.6))
            if Y1 - y2 < 1.0:
                y2 = Y1 - 0.004
            top = GZ - rng.uniform(0, 0.0025)
            g = rng.uniform(0.001, 0.003)
            if last:                                                   # nosing board with a rounded front
                secn = [(a + g, top - 0.035), (a + g, top)] + [(b - 0.0175 + 0.0175 * math.sin(t), top - 0.0175 + 0.0175 * math.cos(t)) for t in np.linspace(0, PI, 7)]
                prism(fl, frame((0, 0, 0), X, Z, Y), secn, y + 0.001, y2 - 0.001, wear=0.25)
            else:
                box(fl, frame((0, 0, 0), X, Z, Y), a + g, b - g, top - 0.035, top, y + rng.uniform(0.0008, 0.002), y2 - 0.001, c=0.0035, wear=rng.uniform(0.0, 0.5))
            y = y2
    # the screen below: three panelled bays, two doorways with arched heads, a pierced frieze right across
    bands = [(0.0, 0.17), (1.2, 1.32), (2.6, 2.74), (BZ0 - 0.12, BZ0)]
    for i in range(len(posts_y) - 1):
        ya, yb = posts_y[i] + 0.1, posts_y[i + 1] - 0.1
        o = (GX, ya, 0.0)
        if i in (1, 4):                                                # doorway
            panel_run(fr, pn, tr, o, Y, X, yb - ya, bands[2:], ["pierced"], -0.04, 0.04, -0.008, pitch=0.41)
            W, Hh = yb - ya, 0.74
            aa, rise = W / 2 - 0.035, 0.5
            t = np.linspace(-1, 1, 61)
            arch = np.column_stack([t * aa, rise * (1 - np.abs(t) ** 2.4) ** 0.45 * (1 - 0.2 * np.abs(t))])
            outer = np.vstack([[(W / 2, 0), (W / 2, Hh), (-W / 2, Hh), (-W / 2, 0)], arch])
            holes = []
            for sg in (-1, 1):
                holes.append(foils((sg * 0.76, 0.52), 0.115, 3, PI / 2 - sg * 0.5, samples=60))
                holes.append(foils((sg * 0.43, 0.615), 0.05, 3, PI / 2, samples=40))
                holes.append(foils((sg * 0.965, 0.3), 0.045, 3, PI / 2 - sg * 0.8, samples=40))
            tr.plate(outer, holes, frame((GX, (ya + yb) / 2, 2.6 - Hh), Y, Z, X), -0.032, 0.032, grain=(1, 0))
            for yy, sg in ((ya, 1), (yb, -1)):                         # jamb linings, worn by passing shoulders
                stopped(fr, frame((GX, yy + sg * 0.0175, 0), X, Y, Z), 0.05, 0.0175, 0.0, 2.6 - Hh + 0.02, c=0.012, stop=0.25, wear=0.5)
        else:
            panel_run(fr, pn, tr, o, Y, X, yb - ya, bands, ["linen", "blind", "pierced"], -0.04, 0.04, -0.008, pitch=0.41, backboard=True)
    # balustrade: bottom rail, turned balusters, moulded handrail, newels with carved finials
    ny = [stair_y + 0.11] + posts_y[1:]
    hs = handrail_section()
    for i, y in enumerate(ny):
        z1 = GZ + (1.36 if i == 0 else 1.14)
        newel(st, tu, GX, y, GZ, z1, 0.068 if i else 0.075, rng, fin=0.066 if i else 0.075)
    for a, b in zip(ny[:-1], ny[1:]):
        ya, yb = a + 0.066, b - 0.066
        box(st, frame((GX, 0, 0), X, Z, Y), -0.046, 0.046, GZ, GZ + 0.07, ya, yb, c=0.012)
        prism(st, frame((GX, 0, GZ + 0.922 - 0.0), X, Z, Y), hs, ya, yb, wear=0.8)
        n = round((yb - ya) / 0.152)
        for j in range(n):
            y = ya + (j + 0.5) * (yb - ya) / n + rng.uniform(-0.004, 0.004)
            baluster(tu, (GX + rng.uniform(-0.002, 0.002), y, GZ + 0.066), 0.862, rng)
    M_ = M
    st.obj("HALL2_Joinery_Gallery_Frame", col, M_["oak"], bevel=0.0028)
    fl.obj("HALL2_Joinery_Gallery_Floor", col, M_["floor"], bevel=0.002)
    fr.obj("HALL2_Joinery_Screen_Frame", col, M_["oak"], bevel=0.002)
    tr.obj("HALL2_Joinery_Screen_Tracery", col, M_["oak"], bevel=0.0035, seg=2)
    pn.obj("HALL2_Joinery_Screen_Carving", col, M_["oak"], bevel=0, recalc=False, sharp=math.radians(50))
    tu.obj("HALL2_Joinery_Gallery_Turned", col, M_["oak"], bevel=0, sharp=math.radians(36))
    return stair_y + 0.11


# ------------------------------------------------------------------------------------------------ stair
def stair(col, spec, M):
    rng = np.random.default_rng(21)
    S = spec.STAIR
    n = S["steps"]
    GZ = spec.GALLERY["floor"]
    rise, going = GZ / n, (S["x_foot"] - S["x_top"]) / n
    slope = rise / going
    ang = math.atan(slope)
    xf = S["x_foot"]
    yw, yo = S["y0"], S["y1"]                       # wall side, open side
    sa, ta, tu = Asm(31), Asm(32), Asm(33)

    def ztop(s):
        return rise + s * slope + 0.07

    fS = frame((xf, 0, 0), (-1, 0, 0), Z, Y)        # stair-local (s, z) sections, extruded along y
    y_in0, y_in1 = yw + 0.055, yo - 0.14 + 0.03     # clear between the strings
    ys0, ys1 = yo - 0.14 + 0.02, yo - 0.14 + 0.08   # outer string
    yc = (ys0 + ys1) / 2
    s_end = 4.125
    for (ya, yb) in ((yw + 0.006, yw + 0.06), (ys0, ys1)):
        sb = (0.5 - 0.07 - rise) / slope
        outline = [(-0.06, 0.0), (sb, 0.0), (s_end, ztop(s_end) - 0.5), (s_end, ztop(s_end)), (-0.06, ztop(-0.06))]
        sa.plate(outline, [], fS, ya, yb, grain=(math.cos(ang), math.sin(ang)))
    # treads with worn nosings, risers
    for k in range(1, n + 1):
        zt = k * rise
        s0, s1 = (k - 1) * going - 0.032, k * going + 0.018
        if k == n:
            s1 = (S["x_foot"] - spec.GALLERY["x_front"]) + 0.058
        Wm = rng.uniform(0.003, 0.0075)
        ycw = (y_in0 + y_in1) / 2 + rng.uniform(-0.12, 0.12)
        stations = np.linspace(y_in0 - 0.012, y_in1 + 0.012, 13)
        base = [(s1, zt - 0.042), (s1, zt)] + [(s0 + 0.021 + 0.021 * -math.sin(t), zt - 0.021 + 0.021 * math.cos(t)) for t in np.linspace(0, PI, 8)]
        base = np.array(base)
        rings, wears = [], []
        for y in stations:
            w = Wm * math.exp(-((y - ycw) / 0.3) ** 2) + rng.uniform(0, 0.0006)
            sec = base.copy()
            near = np.exp(-(sec[:, 0] - s0) / 0.1)
            topm = (sec[:, 1] > zt - 0.03).astype(float)
            sec[:, 1] -= w * (0.35 + 0.65 * near) * topm
            sec[:, 0] += w * 0.8 * near * (sec[:, 0] < s0 + 0.02)
            rings.append(np.column_stack([sec, np.full(len(sec), y)]))
            wears.append(np.clip(w / 0.006, 0, 1) * (0.4 + 0.6 * near) * topm)
        ta.tube(fS(np.array(rings)), wear=np.concatenate(wears))
        zr0 = (k - 1) * rise - 0.045 if k > 1 else 0.0
        box(sa, fS, (k - 1) * going, (k - 1) * going + 0.022, zr0, zt - 0.04, y_in0 - 0.01, y_in1 + 0.01, c=0.002)
    # boarded spandrel under the outer string
    s = (0.5 - 0.07 - rise) / slope + 0.01
    while s < s_end - 0.02:
        s2 = min(s_end, s + rng.uniform(0.17, 0.24))
        g = 0.0015
        dy = rng.uniform(-0.002, 0.002)
        outline = [(s + g, 0.0), (s2 - g, 0.0), (s2 - g, ztop(s2 - g) - 0.47), (s + g, ztop(s + g) - 0.47)]
        sa.plate(outline, [], fS, yc - 0.011 + dy, yc + 0.011 + dy, grain=(0, 1))
        s = s2
    # string capping, balusters, raked handrail
    G = (-math.cos(ang), 0.0, math.sin(ang))
    Bn = (math.sin(ang), 0.0, math.cos(ang))
    L = s_end / math.cos(ang)
    fRk = frame((xf, yc, ztop(0.0)), Y, Bn, G)
    box(sa, fRk, -0.046, 0.046, -0.004, 0.03, 0.0, L, c=0.008)
    Hb = 0.84
    prism(sa, frame((xf, yc, ztop(0.0) + (0.028 + Hb - 0.012)), Y, Bn, G), handrail_section(), 0.0, L, wear=0.85)
    for k in range(n):
        for f in (0.25, 0.75):
            s = (k + f) * going
            if s > s_end - 0.1:
                continue
            baluster(tu, (xf - s, yc + rng.uniform(-0.002, 0.002), ztop(s) + 0.02), Hb + 0.012, rng, lean=rng.uniform(-0.004, 0.004, 2))
    # the heavy newel at the foot
    a = 0.1
    nx, nz = xf + 0.1, 1.56
    stn = [(0.0, a + 0.02, a + 0.02, 0.006), (0.2, a + 0.02, a + 0.02, 0.006), (0.215, a + 0.027, a + 0.027, 0.008), (0.245, a + 0.016, a + 0.016, 0.006), (0.29, a, a, 0.005),
           (0.36, a, a, 0.005), (0.4, a, a, 0.03), (1.17, a, a, 0.03), (1.21, a, a, 0.005), (1.33, a, a, 0.005), (1.345, a + 0.016, a + 0.016, 0.006),
           (1.365, a + 0.016, a + 0.016, 0.006), (1.38, a + 0.004, a + 0.004, 0.005), (1.45, a + 0.04, a + 0.04, 0.007), (1.5, a + 0.045, a + 0.045, 0.007),
           (1.52, a + 0.045, a + 0.045, 0.007), (nz, a + 0.012, a + 0.012, 0.006)]
    post(sa, frame((nx, yc, 0), X, Y, Z), stn, wear=0.3)
    finial(tu, (nx, yc, nz - 0.003), 0.1, rng)
    cv = Asm(34)
    for nrm, tan in ((X, Y), (Y, neg(X)), (neg(X), neg(Y))):
        for zc, var in ((0.6, 0), (0.98, 1)):
            p = np.array((nx, yc, zc)) + np.array(nrm) * (a - 0.002)
            place_grid(cv, frame(p, tan, Z, nrm), flower_grid(0.135, 0.026, var, 31))
    sa.obj("HALL2_Joinery_Stair_Frame", col, M["oak"], bevel=0.0025)
    ta.obj("HALL2_Joinery_Stair_Treads", col, M["floor"], bevel=0.0015)
    tu.obj("HALL2_Joinery_Stair_Turned", col, M["oak"], bevel=0, sharp=math.radians(36))
    cv.obj("HALL2_Joinery_Stair_Carving", col, M["oak"], bevel=0, recalc=False, sharp=math.radians(50))


# ------------------------------------------------------------------------------------------------ wainscot
PIER_HALF = 0.292


def wainscot(col, spec, M):
    rng = np.random.default_rng(41)
    H = spec.WAINSCOT_H
    GX = spec.GALLERY["x_front"]
    dz, dx = spec.DAIS["top"], spec.DAIS["x0"]
    hx0, hx1 = spec.HEARTH["x0"], spec.HEARTH["x1"]
    sx0, sx1 = spec.STAIR["x_top"], spec.STAIR["x_foot"]
    runs = {1: [(spec.X0, GX - 0.13, 0), (GX + 0.13, hx0, 0), (hx1, dx, 0), (dx, spec.X1, dz)],
            -1: [(spec.X0, GX - 0.13, 0), (sx1 + 0.22, dx, 0), (dx, spec.X1, dz)]}
    piers = [spec.X0 + b * spec.BAY for b in range(1, spec.BAYS)]       # masonry's piers stand 0.15 m proud, 0.56 m wide:
    for side, nm in ((1, "North"), (-1, "South")):                      # the panelling is scribed up to each one
        fr, pn = Asm(50 + side), Asm(60 + side)
        y = spec.Y1 if side == 1 else spec.Y0
        for (a, b, z) in runs[side]:
            cuts = [a]
            for xp in piers:
                if xp + PIER_HALF > a and xp - PIER_HALF < b:
                    cuts += [xp - PIER_HALF, xp + PIER_HALF]
            cuts.append(b)
            for a2, b2 in zip(cuts[0::2], cuts[1::2]):
                if b2 - a2 > 0.3:
                    wainscot_run(fr, pn, (a2, y, z), X, (0, -side, 0), b2 - a2, H, rng)
        fr.obj(f"HALL2_Joinery_Wainscot_{nm}_Frame", col, M["oak"], bevel=0.0018)
        pn.obj(f"HALL2_Joinery_Wainscot_{nm}_Linenfold", col, M["oak"], bevel=0, recalc=False, sharp=math.radians(50))


# ------------------------------------------------------------------------------------------------ table and benches
def table(col, spec, M):
    rng = np.random.default_rng(71)
    T = spec.TABLE
    x0, x1, hw, top = T["x0"], T["x1"], T["half_w"], T["top"]
    tp, tb = Asm(71), Asm(72)
    th = 0.06
    bb = 0.15                                             # breadboard ends
    nb = 4
    edges = np.linspace(-hw, hw, nb + 1) + np.concatenate([[0], rng.uniform(-0.02, 0.02, nb - 1), [0]])

    def board(asm, fr, a0, a1, g0, g1, ztop, thick, seg=0.22, cup=0.0012, wearv=0.3, rnd=0.006):
        """A board along g with a slightly cupped, uneven top and softly rounded arrises."""
        ng = max(2, int((g1 - g0) / seg) + 1)
        gs = np.linspace(g0, g1, ng)
        na = 9
        t = np.linspace(0, 1, na)
        ph = rng.random(4) * 6
        rings, wl = [], []
        for g in gs:
            wob = 0.0008 * math.sin(g * 2.1 + ph[0]) + 0.0005 * math.sin(g * 5.3 + ph[1])
            e0 = a0 + 0.0012 * math.sin(g * 1.7 + ph[2])
            e1 = a1 + 0.0012 * math.sin(g * 1.3 + ph[3])
            aa = e0 + (e1 - e0) * t
            zz = ztop - cup * (1 - (2 * t - 1) ** 2) * (0.6 + 0.4 * math.sin(g * 0.9 + ph[1])) - 0.0008 + wob
            zz = zz - rnd * (np.abs(2 * t - 1) ** 10)
            ring = [(a, z) for a, z in zip(aa, zz)]
            ring += [(e1, ztop - rnd * 2.2), (e1, ztop - thick + 0.004), (e1 - 0.004, ztop - thick), (e0 + 0.004, ztop - thick), (e0, ztop - thick + 0.004), (e0, ztop - rnd * 2.2)]
            rings.append(np.column_stack([np.array(ring), np.full(len(ring), g)]))
            wl.append(np.concatenate([wearv * (0.5 + 0.5 * np.abs(2 * t - 1) ** 2), np.full(6, wearv)]))
        asm.tube(fr(np.array(rings)), wear=np.concatenate(wl))

    fX = frame((0, T["y"], 0), Y, Z, X)                    # section (y, z) extruded along x
    for i in range(nb):
        g = x0 + bb + 0.002
        endx = x1 - bb - 0.002
        while g < endx - 1e-6:
            g2 = min(endx, g + rng.uniform(3.2, 5.2))
            if endx - g2 < 1.6:
                g2 = endx
            board(tp, fX, edges[i] + rng.uniform(0.0012, 0.003), edges[i + 1] - rng.uniform(0.0012, 0.003), g + 0.001, g2 - rng.uniform(0.0008, 0.0025),
                  top - rng.uniform(0, 0.0012), th, wearv=0.25 + 0.5 * (i in (0, nb - 1)))
            g = g2
    fY = frame((0, T["y"], 0), neg(X), Z, Y)               # breadboards: section (-x, z) along y
    for xa, xb in ((x0, x0 + bb), (x1 - bb, x1)):
        board(tp, fY, -xb, -xa, -hw - 0.004, hw + 0.004, top, th + 0.002, wearv=0.7, rnd=0.008)
        for i in range(nb):
            for f in (0.3, 0.7):
                yy = edges[i] + (edges[i + 1] - edges[i]) * f
                xp = xa + (0.045 if xa == x0 else bb - 0.045)
                peg(tp, (xp + rng.uniform(-0.004, 0.004), T["y"] + yy, top - 0.0015), Z, r=0.006, proud=0.0012)
    # trestles
    txs = np.linspace(x0 + 0.75, x1 - 0.75, 7)
    zs0, zs1 = 0.1, 0.745
    t = np.linspace(0, 1, 49)
    wprof = 0.275 - 0.135 * np.sin(PI * t) ** 1.2 + 0.14 * t ** 4 + 0.036 * np.exp(-((t - 0.46) / 0.03) ** 2) + 0.02 * np.exp(-((t - 0.1) / 0.03) ** 2)
    zz = zs0 + (zs1 - zs0) * t
    slab = np.vstack([np.column_stack([wprof, zz]), np.column_stack([-wprof[::-1], zz[::-1]])])
    for j, x in enumerate(txs):
        tk = 0.035 * rng.uniform(0.95, 1.05)
        fT = frame((x, T["y"], 0), Y, Z, X)
        holes = [rect(-0.027, 0.027, 0.262, 0.388), foils((0, 0.585), 0.085, 4, PI / 4, 0.56, 0.44, 64)]
        tb.plate(slab, holes, fT, -tk, tk, grain=(0, 1))
        # sledge foot, relieved underneath, toes shaped
        tt = np.linspace(-1, 1, 41)
        topz = 0.115 - 0.06 * smooth(np.abs(tt), 0.55, 1.0) + 0.012 * np.exp(-((np.abs(tt) - 0.58) / 0.05) ** 2)
        foot = np.vstack([np.column_stack([tt * 0.43, topz])[::-1],
                          [(-0.43, 0.0), (-0.27, 0.0), (-0.25, 0.018), (0.25, 0.018), (0.27, 0.0), (0.43, 0.0)]])
        tb.plate(foot, [], fT, -0.055, 0.055, grain=(1, 0), wear=0.4)
        cleat = [(-0.54, top - th), (-0.54, top - th - 0.022), (-0.45, top - th - 0.062), (0.45, top - th - 0.062), (0.54, top - th - 0.022), (0.54, top - th)]
        tb.plate(cleat, [], fT, -0.045, 0.045, grain=(1, 0))
        for sgx in (-1, 1):
            for yy, zc in ((-0.07, 0.07), (0.07, 0.07), (-0.12, top - th - 0.03), (0.12, top - th - 0.03)):
                peg(tb, (x + sgx * (0.055 if zc < 0.2 else 0.045), T["y"] + yy + rng.uniform(-0.005, 0.005), zc), (sgx, 0, 0), r=0.0065)
        # wedge (tusk key) through the stretcher against the trestle
        sides = (-1, 1) if j in (0, len(txs) - 1) else ((1,) if j % 2 else (-1,))
        for sg in sides:
            kx = x + sg * (tk + 0.013)
            stn = [(0.2, 0.008, 0.016, 0.003), (0.46, 0.014, 0.016, 0.003), (0.475, 0.012, 0.014, 0.004)]
            post(tb, frame((kx, T["y"], 0), X, Y, (sg * 0.035, 0, 1)), stn, wear=0.5)
    # stretcher in three lengths, passing through the trestle mortises
    cuts = [txs[0] - 0.22, txs[2] + 0.004, txs[4] - 0.004, txs[-1] + 0.22]
    for a, b in zip(cuts[:-1], cuts[1:]):
        stopped(tb, frame((0, T["y"], 0.325), Y, Z, X), 0.024, 0.058, a + 0.002, b - 0.002, c=0.012, stop=0.3, wear=0.5)
    tp.obj("HALL2_Joinery_Table_Top", col, M["table"], bevel=0.0015)
    tb.obj("HALL2_Joinery_Table_Trestles", col, M["oak"], bevel=0.003)

    # benches
    be = Asm(73)
    bt, by = T["bench_top"], T["bench_y"]
    nben = 5
    Lb = (x1 - x0 - (nben - 1) * 0.07) / nben
    tl = np.linspace(0, 1, 33)
    for side in (-1, 1):
        for b in range(nben):
            bx0 = x0 + b * (Lb + 0.07) + rng.uniform(-0.015, 0.015)
            yb = T["y"] + side * by + rng.uniform(-0.012, 0.012)
            fBx = frame((0, yb, 0), Y, Z, X)
            board(be, fBx, -0.155, 0.155, bx0, bx0 + Lb, bt, 0.048, cup=0.0035, wearv=0.75, rnd=0.009)
            legs = [bx0 + 0.3, bx0 + Lb / 2, bx0 + Lb - 0.3]
            hl = bt - 0.048
            for lx in legs:
                half = 0.135 + 0.02 * (1 - tl) ** 2 - 0.018 * np.sin(PI * tl) ** 2 * 0 + 0.012 * np.exp(-((tl - 0.62) / 0.04) ** 2)
                zl = hl * tl
                ta_ = np.linspace(-1, 1, 25)
                archz = 0.17 * (1 - np.abs(ta_) ** 1.7) ** 0.6 * (1 - 0.15 * np.abs(ta_))
                outline = np.vstack([np.column_stack([half, zl]), np.column_stack([-half[::-1], zl[::-1]]), np.column_stack([ta_ * 0.075, archz])])
                be.plate(outline, [], frame((lx, yb, 0), Y, Z, X), -0.021, 0.021, grain=(0, 1), wear=0.3)
                for sy in (-1, 1):                                     # the leg tenons come through the seat, wedged
                    box(be, frame((lx, yb + sy * 0.07, 0), X, Y, Z), -0.02, 0.02, -0.03, 0.03, bt - 0.02, bt + rng.uniform(0.0, 0.0018) - 0.0012, c=0.002, wear=0.8)
            for sy in (-1, 1):                                         # aprons with shaped ends
                la, lb2 = bx0 + 0.12, bx0 + Lb - 0.12
                u = np.linspace(0, 1, 13)
                endz = hl - 0.1 + 0.075 * (1 - u) ** 2
                outline = np.vstack([[(la, hl), (lb2, hl)], np.column_stack([lb2 - 0.14 * u, endz]), np.column_stack([la + 0.14 * u[::-1], endz[::-1]])])
                be.plate(outline, [], frame((0, yb + sy * 0.118, 0), X, Z, Y), -0.012, 0.012, grain=(1, 0))
                for lx in legs:
                    for dz_ in (0.03, 0.07):
                        peg(be, (lx + rng.uniform(-0.004, 0.004), yb + sy * 0.13, hl - dz_), (0, sy, 0))
    be.obj("HALL2_Joinery_Benches", col, M["bench"], bevel=0.0022)


# ------------------------------------------------------------------------------------------------ entry
def build(col, spec):
    _LINEN.clear()
    _FLOWER.clear()
    M = {"oak": oak("MAT_h2_joinery_oak", dust_up=0.55, light=0.8),
         "floor": oak("MAT_h2_joinery_oak_trodden", dust_up=0.35, floor=True, light=1.0),
         "table": oak("MAT_h2_joinery_oak_table", dust_up=0.08, table=True, light=0.95),
         "bench": oak("MAT_h2_joinery_oak_bench", dust_up=0.12, floor=True, light=0.9)}
    gallery(col, spec, M)
    stair(col, spec, M)
    wainscot(col, spec, M)
    table(col, spec, M)


TEST_VIEWS = [
    ((4.5, -2.6, 2.3), (-10.0, 0.3, 2.4), 20),             # wide: screen, gallery, stair, table, both wainscots
    ((-3.6, -1.2, 1.7), (-9.8, -4.2, 2.3), 26),            # medium: screen doorway, stair and newel
    ((-10.55, 2.9, 4.75), (-9.8, 2.45, 4.45), 28),         # close: through the balustrade from the gallery
    ((5.0, 6.15, 1.3), (5.35, 7.0, 1.4), 32),              # close: linenfold panel on the north wall
    ((7.75, -0.75, 1.3), (6.9, 0.0, 0.8), 28),             # close: table end, breadboard, trestle
    ((-4.7, -4.9, 1.35), (-5.55, -5.85, 1.05), 30),        # close: stair newel and first treads
    ((-11.4, 3.0, 5.55), (4.0, -0.5, 1.2), 18),            # the Gallery camera
    ((-8.7, 0.6, 1.5), (-9.8, 1.1, 2.7), 24),              # close: screen tracery and bressumer from below
    ((-8.0, -3.4, 1.2), (-12.5, -2.0, 3.9), 18),           # through a screen doorway up at the joists and soffit
    ((-1.75, 0.86, 0.66), (-2.75, 0.0, 0.42), 26),          # close: a trestle, stretcher and wedge under the table
]
