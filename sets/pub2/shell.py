"""pub2 shell: the room of the Ten Bells public bar. Floor boards, skirting, tile dado, band and cap, papered wall,
picture rail, gilt bead, plaster cornice, the two street walls with their rough holes, the pressed-tin ceiling with its
beams and roses, the two cast-iron columns and the whole fireplace.

Everything is collected as numpy chunks (class Geo) into a few dozen objects. Bulk pieces (boards, tiles, tin panels)
carry their rounding in their own geometry; joinery and metalwork get a small bevel modifier. Four point attributes feed
the materials: p2tone (one random number per piece), p2wear and p2aux (per vertex, meaning depends on the material:
wear / grease / soot / heat) and p2col (a colour, alpha used as a flag).
"""
import math
from pathlib import Path

import bmesh
import bpy
import numpy as np

PI = math.pi
ART = Path(__file__).resolve().parent.parent / "art"
PFX, MPFX = "PUB2_Shell_", "MAT_p2_shell_"


# ------------------------------------------------------------------------------------------------ geometry collector
class Geo:
    def __init__(self, seed):
        self.c = {k: [] for k in ("v", "lv", "ps", "uv", "tone", "wear", "aux", "col")}
        self.n = 0
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _pv(x, n, m, w=1):
        a = np.asarray(x, np.float64)
        if w > 1:
            a = a.reshape(-1, w) if a.size >= w else np.full((1, w), float(a))
            if len(a) == n:
                return a
            if len(a) == 1:
                return np.broadcast_to(a, (n, w)).copy()
            return np.repeat(a, n // m, axis=0)
        a = a.ravel()
        if a.size == n:
            return a
        if a.size == 1:
            return np.full(n, a[0])
        return np.repeat(a, n // m)

    def add(self, v, lv, ps, uv, tone=None, wear=0.0, aux=0.0, col=(1.0, 1.0, 1.0, 0.0), _m=1, uvo=False):
        v = np.asarray(v, np.float64).reshape(-1, 3)
        n, c = len(v), self.c
        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        if uvo:
            uv = uv + np.repeat(self.rng.random((_m, 2)) * (7.0, 3.0), len(uv) // _m, axis=0)
        if tone is None:
            tone = self.rng.random(_m)
        col = np.asarray(col, np.float64)
        if col.ndim == 1 and col.size == 3:
            col = np.append(col, 0.0)
        elif col.ndim == 2 and col.shape[1] == 3:
            col = np.column_stack([col, np.zeros(len(col))])
        c["v"].append(v)
        c["lv"].append(np.asarray(lv, np.int64).ravel() + self.n)
        c["ps"].append(np.asarray(ps, np.int64).ravel())
        c["uv"].append(uv)
        c["tone"].append(self._pv(tone, n, _m))
        c["wear"].append(self._pv(wear, n, _m))
        c["aux"].append(self._pv(aux, n, _m))
        c["col"].append(self._pv(col, n, _m, 4))
        self.n += n

    def grid(self, P, uv=None, flip=False, **kw):
        """Open surfaces (m, nu, nv, 3) or (nu, nv, 3). Normal = d/di x d/dj unless flip."""
        P = np.asarray(P, np.float64)
        if P.ndim == 3:
            P = P[None]
        m, nu, nv, _ = P.shape
        if uv is None:
            dj = np.linalg.norm(np.diff(P, axis=2), axis=3)
            U = np.concatenate([np.zeros((m, nu, 1)), np.cumsum(dj, 2)], 2)
            di = np.linalg.norm(np.diff(P, axis=1), axis=3)
            V = np.concatenate([np.zeros((m, 1, nv)), np.cumsum(di, 1)], 1)
            uv = np.stack([U, V], -1)
        else:
            uv = np.broadcast_to(np.asarray(uv, np.float64), (m, nu, nv, 2))
        idx = np.arange(nu * nv).reshape(nu, nv)
        a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
        if flip:
            b, d = d, b
        q = np.stack([a, b, c, d], -1).reshape(-1)
        lv = (q[None, :] + (np.arange(m) * nu * nv)[:, None]).ravel()
        luv = uv.reshape(m, nu * nv, 2)[:, q].reshape(-1, 2)
        self.add(P.reshape(-1, 3), lv, np.full(m * (nu - 1) * (nv - 1), 4), luv, _m=m, **kw)

    def tube(self, R, caps=True, loop=False, **kw):
        """Stacks of rings (m, k, n, 3) or (k, n, 3), closed round each ring. loop: the stack closes on itself."""
        R = np.asarray(R, np.float64)
        if R.ndim == 3:
            R = R[None]
        if loop:
            R = np.concatenate([R, R[:, :1]], 1)
            caps = False
        m, k, n, _ = R.shape
        d = np.linalg.norm(np.diff(R, axis=1), axis=3)
        U = np.concatenate([np.zeros((m, 1, n)), np.cumsum(d, 1)], 1)
        e = np.linalg.norm(np.roll(R, -1, 2) - R, axis=3)
        V = np.concatenate([np.zeros((m, k, 1)), np.cumsum(e, 2)], 2)
        V = np.broadcast_to(V.mean(1, keepdims=True), V.shape)
        UV = np.stack([np.concatenate([U, U[:, :, :1]], 2), V], -1)
        idx = np.arange(k * n).reshape(k, n)
        nxt = np.roll(idx, -1, 1)
        loops = [np.stack([idx[:-1], nxt[:-1], nxt[1:], idx[1:]], -1).reshape(-1)]
        sizes = [np.full((k - 1) * n, 4)]
        uvs = [np.stack([UV[:, :-1, :-1], UV[:, :-1, 1:], UV[:, 1:, 1:], UV[:, 1:, :-1]], 3).reshape(m, -1, 2)]
        if caps:
            for ring, ids in ((R[:, 0], idx[0][::-1]), (R[:, -1], idx[-1])):
                p = ring - ring.mean(1, keepdims=True)
                nrm = np.cross(p, np.roll(p, -1, 1)).sum(1)
                nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
                e1 = p[:, 0] / np.maximum(np.linalg.norm(p[:, 0], axis=1, keepdims=True), 1e-12)
                e2 = np.cross(nrm, e1)
                puv = np.stack([(p * e2[:, None]).sum(-1) * 0.2, (p * e1[:, None]).sum(-1)], -1)
                loops.append(ids)
                sizes.append(np.array([n]))
                uvs.append(puv[:, ids % n])
        lq = np.concatenate(loops)
        lv = (lq[None] + (np.arange(m) * k * n)[:, None]).ravel()
        self.add(R.reshape(-1, 3), lv, np.tile(np.concatenate(sizes), m), np.concatenate(uvs, 1).reshape(-1, 2), _m=m, **kw)

    def plate(self, outer, holes, fr, t0, t1, **kw):
        """A sheet cut to a 2D outline (with holes), thickness t0..t1 along the frame's third axis."""
        loops2 = [np.asarray(outer, np.float64)] + [np.asarray(h, np.float64) for h in holes]
        pts = np.concatenate(loops2)
        n = len(pts)
        bm = bmesh.new()
        bv = [bm.verts.new((p[0], p[1], 0.0)) for p in pts]
        start, edges = 0, []
        for lp in loops2:
            k = len(lp)
            for i in range(k):
                edges.append(bm.edges.new((bv[start + i], bv[start + (i + 1) % k])))
            start += k
        bm.verts.index_update()
        bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=edges)
        tris = np.array([[v.index for v in f.verts] for f in bm.faces], np.int64).reshape(-1, 3)
        bm.free()
        front = fr(np.column_stack([pts, np.full(n, t1)]))
        back = fr(np.column_stack([pts, np.full(n, t0)]))
        loops, sizes = [tris.ravel(), (tris[:, ::-1] + n).ravel()], [np.full(2 * len(tris), 3)]
        uvs = [pts[tris.ravel()], pts[tris[:, ::-1].ravel()]]
        start = 0
        for lp in loops2:
            k = len(lp)
            i0 = np.arange(start, start + k)
            i1 = np.roll(i0, -1)
            loops.append(np.stack([i0, i1, i1 + n, i0 + n], -1).ravel())
            sizes.append(np.full(k, 4))
            uvs.append(np.stack([pts[i0], pts[i1], pts[i1], pts[i0]], 1).reshape(-1, 2))
            start += k
        self.add(np.vstack([front, back]), np.concatenate(loops), np.concatenate(sizes), np.concatenate(uvs), **kw)

    def obj(self, name, col, mat, bevel=0.0, seg=2, recalc=True, sharp=35.0, angle=32.0):
        c = self.c
        if not c["v"]:
            return None
        v = np.concatenate(c["v"])
        lv = np.concatenate(c["lv"])
        ps = np.concatenate(c["ps"])
        me = bpy.data.meshes.new("p2_shell_" + name)
        me.vertices.add(len(v))
        me.vertices.foreach_set("co", v.ravel())
        me.loops.add(len(lv))
        me.loops.foreach_set("vertex_index", lv.astype(np.int32))
        me.polygons.add(len(ps))
        me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(ps)[:-1]]).astype(np.int32))
        me.polygons.foreach_set("loop_total", ps.astype(np.int32))
        me.update(calc_edges=True)
        me.uv_layers.new(name="p2uv").uv.foreach_set("vector", np.concatenate(c["uv"]).ravel())
        for nm in ("tone", "wear", "aux"):
            me.attributes.new("p2" + nm, "FLOAT", "POINT").data.foreach_set("value", np.concatenate(c[nm]))
        me.attributes.new("p2col", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.concatenate(c["col"]).ravel())
        if recalc:
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            bm.to_mesh(me)
            bm.free()
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        if sharp and not bevel:
            me.set_sharp_from_angle(angle=math.radians(sharp))
        me.materials.append(mat)
        ob = bpy.data.objects.new(PFX + name, me)
        col.objects.link(ob)
        if bevel:
            b = ob.modifiers.new("Arris", "BEVEL")
            b.width, b.segments, b.limit_method, b.angle_limit = bevel, seg, "ANGLE", math.radians(angle)
            b.use_clamp_overlap = False
            b.miter_outer = "MITER_ARC"
            w = ob.modifiers.new("Normals", "WEIGHTED_NORMAL")
            w.keep_sharp, w.weight = False, 60
        return ob


def frame(o, A, B, G):
    M = np.array([A, B, G], np.float64)
    o = np.asarray(o, np.float64)
    return lambda p: np.asarray(p, np.float64) @ M + o


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def frame_along(o, G, ref=(0.0, 0.0, 1.0)):
    """A frame whose third axis is G (for lathed things that lean)."""
    G = unit(G)
    A = np.cross(ref, G)
    if np.linalg.norm(A) < 1e-6:
        A = np.array([1.0, 0.0, 0.0])
    A = unit(A)
    return frame(o, A, np.cross(G, A), G)


WORLD = frame((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))


def oct_ring(a, b, c, ca=0.0, cb=0.0):
    c = min(c, a * 0.9, b * 0.9)
    return np.array([(a, -(b - c)), (a, b - c), (a - c, b), (-(a - c), b), (-a, b - c), (-a, -(b - c)), (-(a - c), -b), (a - c, -b)]) + (ca, cb)


def post(g, fr, stations, ca=0.0, cb=0.0, **kw):
    """Square stock along the frame's third axis. stations: (g, half a, half b, chamfer)."""
    g.tube(fr(np.array([np.column_stack([oct_ring(a, b, c, ca, cb), np.full(8, z)]) for z, a, b, c in stations])), **kw)


def box(g, fr, a0, a1, b0, b1, c0, c1, ch=0.002, **kw):
    """A box with every arris chamfered."""
    ha, hb = (a1 - a0) / 2, (b1 - b0) / 2
    ch = min(ch, ha * 0.45, hb * 0.45, (c1 - c0) * 0.45)
    post(g, fr, [(c0, ha - ch, hb - ch, ch), (c0 + ch, ha, hb, ch), (c1 - ch, ha, hb, ch), (c1, ha - ch, hb - ch, ch)], (a0 + a1) / 2, (b0 + b1) / 2, **kw)


def prism(g, fr, sec, g0, g1, **kw):
    sec = np.asarray(sec, np.float64)
    g.tube(fr(np.array([np.column_stack([sec, np.full(len(sec), z)]) for z in (g0, g1)])), **kw)


def lathe(g, fr, prof, seg=20, rot=0.0, mod=None, caps=True, **kw):
    """prof: (radius, height) pairs. mod(theta, height) multiplies the radius."""
    prof = np.asarray(prof, np.float64)
    th = rot + np.arange(seg) * 2 * PI / seg
    r = prof[:, 0][:, None] * np.ones((1, seg))
    if mod is not None:
        r = r * mod(th[None, :], prof[:, 1][:, None])
    g.tube(fr(np.stack([r * np.cos(th), r * np.sin(th), prof[:, 1][:, None] * np.ones((1, seg))], -1)), caps=caps, **kw)


def pipe(g, pts, r, seg=8, loop=False, rr=None, **kw):
    """A round bar along a polyline (n, 3). rr: optional radius per point."""
    pts = np.asarray(pts, np.float64)
    t = np.gradient(pts, axis=0)
    if loop:
        t = np.roll(pts, -1, 0) - np.roll(pts, 1, 0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(t[:, 2]).mean() < 0.9 else np.array([1.0, 0.0, 0.0])
    a = np.cross(t, ref)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = np.cross(t, a)
    th = np.arange(seg) * 2 * PI / seg
    rad = (np.full(len(pts), r) if rr is None else np.asarray(rr, np.float64))[:, None, None]
    R = pts[:, None, :] + rad * (np.cos(th)[None, :, None] * a[:, None, :] + np.sin(th)[None, :, None] * b[:, None, :])
    g.tube(R, loop=loop, **kw)


def smooth(x, e0, e1):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def vnoise(x, y, seed=0):
    """Cheap smooth value noise in 2D, 0..1, for vertex attributes."""
    r = np.random.default_rng(seed)
    out = 0.0
    for k, amp in ((1.0, 0.55), (2.3, 0.3), (5.1, 0.15)):
        p1, p2, p3, p4 = r.random(4) * 6.28
        out = out + amp * (0.5 + 0.25 * np.sin(x * k * 1.7 + p1 + 1.3 * np.sin(y * k * 1.1 + p2)) + 0.25 * np.sin(y * k * 1.9 + p3 + 1.2 * np.sin(x * k * 0.9 + p4)))
    return out


def rect_minus(rects, hole, tiny=0.004):
    """Rectangles (a0, a1, z0, z1) with a rectangular hole cut out of them."""
    h0, h1, hz0, hz1 = hole
    out = []
    for a0, a1, z0, z1 in rects:
        if a1 <= h0 or a0 >= h1 or z1 <= hz0 or z0 >= hz1:
            out.append((a0, a1, z0, z1))
            continue
        if h0 > a0:
            out.append((a0, h0, z0, z1))
        if h1 < a1:
            out.append((h1, a1, z0, z1))
        m0, m1 = max(a0, h0), min(a1, h1)
        if hz0 > z0:
            out.append((m0, m1, z0, hz0))
        if hz1 < z1:
            out.append((m0, m1, hz1, z1))
    return [r for r in out if r[1] - r[0] > tiny and r[3] - r[2] > tiny]


# ------------------------------------------------------------------------------------------------ the room perimeter
class Face:
    """One straight wall face. a runs along it (room on the left), d is out of the wall into the room."""

    def __init__(self, p0, p1, int0=True, int1=True):
        self.p0, self.p1 = np.array(p0, np.float64), np.array(p1, np.float64)
        self.L = float(np.linalg.norm(self.p1 - self.p0))
        self.A = (self.p1 - self.p0) / self.L
        self.N = np.array([-self.A[1], self.A[0]])
        self.int0, self.int1 = int0, int1
        self.holes = []          # rough holes (a0, a1, z0, z1)
        self.gaps = []           # where mouldings stop (a0, a1, z0, z1)

    def P(self, a, z, d):
        a, z, d = np.broadcast_arrays(np.asarray(a, np.float64), np.asarray(z, np.float64), np.asarray(d, np.float64))
        return np.stack([self.p0[0] + self.A[0] * a + self.N[0] * d, self.p0[1] + self.A[1] * a + self.N[1] * d, z], -1)

    def span(self, d):
        """a-range of a layer of thickness d, so that layers meet cleanly at the corners."""
        return (d if self.int0 else 0.0), (self.L - d if self.int1 else self.L + d)

    def fr(self):
        return frame((self.p0[0], self.p0[1], 0.0), (self.A[0], self.A[1], 0.0), (0.0, 0.0, 1.0), (self.N[0], self.N[1], 0.0))


def perimeter(spec):
    S = spec
    hx0, hx1, hy = S.HEARTH["x0"], S.HEARTH["x1"], S.HEARTH["y_front"]
    P = [(S.X0, S.Y0), (S.X1, S.Y0), (S.X1, S.Y1), (hx1, S.Y1), (hx1, hy), (hx0, hy), (hx0, S.Y1), (S.X0, S.Y1)]
    ext = [False, False, False, False, True, True, False, False]            # is vertex i an external corner
    faces = [Face(P[i], P[(i + 1) % 8], not ext[i], not ext[(i + 1) % 8]) for i in range(8)]
    r, ar = S.ROUGH, S.ARCH
    fs, fw = faces[0], faces[7]
    for a0, a1, z0, z1 in S.WIN_S:
        fs.holes.append((a0 - S.X0 - r, a1 - S.X0 + r, z0 - r, z1 + r))
        fs.gaps.append((a0 - S.X0 - ar, a1 - S.X0 + ar, z0 - ar, z1 + ar))
    a0, a1, z0, z1 = S.DOOR
    fs.holes.append((a0 - S.X0 - r, a1 - S.X0 + r, -1.0, z1 + r))
    fs.gaps.append((a0 - S.X0 - ar, a1 - S.X0 + ar, -1.0, z1 + ar))
    for a0, a1, z0, z1 in S.WIN_W:
        fw.holes.append((S.Y1 - a1 - r, S.Y1 - a0 + r, z0 - r, z1 + r))
        fw.gaps.append((S.Y1 - a1 - ar, S.Y1 - a0 + ar, z0 - ar, z1 + ar))
    return faces


def runs(faces, z, extra=()):
    """Polylines (lists of plan points) of a moulding at height z round the room, broken at the gaps.
    extra: (face index, a0, a1) further gaps. Returns [(points, closed)]."""
    cum = np.concatenate([[0.0], np.cumsum([f.L for f in faces])])
    total = cum[-1]
    gaps = []
    for i, f in enumerate(faces):
        for a0, a1, z0, z1 in f.gaps:
            if z0 < z < z1:
                gaps.append((cum[i] + max(a0, 0.0), cum[i] + min(a1, f.L)))
    for i, a0, a1 in extra:
        gaps.append((cum[i] + a0, cum[i] + a1))
    gaps.sort()

    def pt(t):
        t = t % total
        i = min(int(np.searchsorted(cum, t, side="right")) - 1, len(faces) - 1)
        return faces[i].p0 + faces[i].A * (t - cum[i])
    if not gaps:
        return [([f.p0 for f in faces], True)]
    out = []
    for k, (g0, g1) in enumerate(gaps):
        t0 = g1
        t1 = gaps[(k + 1) % len(gaps)][0]
        if k == len(gaps) - 1:
            t1 += total
        if t1 - t0 < 0.02:
            continue
        pts = [pt(t0)]
        for j in range(1, 2 * len(faces) + 1):
            c = cum[j % len(faces)] + (j // len(faces)) * total
            if t0 + 1e-6 < c < t1 - 1e-6:
                pts.append(faces[j % len(faces)].p0)
        pts.append(pt(t1))
        out.append((pts, False))
    return out


def run_geom(pts, closed):
    """Per segment: start, direction, length, room-side normal; per vertex: mitre vector (None at a square end)."""
    pts = [np.asarray(p, np.float64)[:2] for p in pts]
    n = len(pts)
    segs = []
    for i in range(n if closed else n - 1):
        a, b = pts[i], pts[(i + 1) % n]
        L = float(np.linalg.norm(b - a))
        A = (b - a) / L
        segs.append((a, A, L, np.array([-A[1], A[0]])))
    mit = []
    for i in range(n):
        if closed or 0 < i < n - 1:
            n1, n2 = segs[(i - 1) % len(segs)][3], segs[i % len(segs)][3]
            A1, A2 = segs[(i - 1) % len(segs)][1], segs[i % len(segs)][1]
            mit.append(((n1 + n2) / (1.0 + float(n1 @ n2)), float(A1[0] * A2[1] - A1[1] * A2[0]) > 0))
        else:
            mit.append(None)
    return pts, segs, mit


def moulding(g, pts, closed, prof, maxlen=3.2, gap=0.0005, jit=0.0004, step=0.0, wearf=None, auxf=None, dispf=None, **kw):
    """A moulding of section prof (d out of the wall, z) along a plan polyline, in separate lengths: mitred at the
    corners, butt-jointed with a hairline in the straights, stopped square at open ends."""
    prof = np.asarray(prof, np.float64)
    pts, segs, mit = run_geom(pts, closed)
    rng = g.rng
    for i, (a, A, L, N) in enumerate(segs):
        m0, m1 = mit[i], mit[(i + 1) % len(pts)]
        k = max(1, int(math.ceil(L / maxlen)))
        cuts = [0.0] + sorted((np.arange(1, k) + rng.uniform(-0.25, 0.25, k - 1)) * L / k) + [L]
        for j in range(k):
            s0, s1 = cuts[j], cuts[j + 1]
            dd, dz = rng.uniform(-jit, jit, 2)
            ns = max(1, int(math.ceil((s1 - s0) / step))) if step else 1
            ss = np.linspace(s0, s1, ns + 1)
            rings, wr, ar = [], [], []
            for q, s in enumerate(ss):
                d = prof[:, 0] + dd
                if q == 0 and j == 0 and m0 is not None:
                    xy = a + d[:, None] * m0[0]
                elif q == ns and j == k - 1 and m1 is not None:
                    xy = a + A * L + d[:, None] * m1[0]
                else:
                    e = gap if (q == 0 and j > 0) else (-gap if (q == ns and j < k - 1) else 0.0)
                    xy = a + A * (s + e) + d[:, None] * N
                ring = np.column_stack([xy, prof[:, 1] + dz])
                if dispf is not None:
                    ring = dispf(ring, N)
                rings.append(ring)
                if wearf is not None:
                    wr.append(np.broadcast_to(wearf(ring, prof), (len(prof),)))
                if auxf is not None:
                    ar.append(np.broadcast_to(auxf(ring, prof), (len(prof),)))
            g.tube(np.array(rings), uvo=True, wear=np.array(wr) if wr else 0.0, aux=np.array(ar) if ar else 0.0, **kw)


def stations(pts, closed, pitch, proj, margin=0.0):
    """Positions for repeated ornaments along a run: (xy (n, 2), along (n, 2), normal (n, 2))."""
    pts, segs, mit = run_geom(pts, closed)
    P, T, Nn = [], [], []
    for i, (a, A, L, N) in enumerate(segs):
        m0, m1 = mit[i], mit[(i + 1) % len(pts)]
        s0 = (proj + margin if m0[1] else -proj + margin) if m0 is not None else margin
        s1 = L - ((proj + margin if m1[1] else -proj + margin) if m1 is not None else margin)
        n = max(1, int(round((s1 - s0) / pitch)))
        s = s0 + (np.arange(n) + 0.5) * (s1 - s0) / n
        P.append(a + s[:, None] * A)
        T.append(np.tile(A, (n, 1)))
        Nn.append(np.tile(N, (n, 1)))
    return np.concatenate(P), np.concatenate(T), np.concatenate(Nn)


# ------------------------------------------------------------------------------------------------ materials
class NT:
    def __init__(self, name):
        m = bpy.data.materials.get(MPFX + name) or bpy.data.materials.new(MPFX + name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        self.m, self.nt, self.N, self.L = m, nt, nt.nodes.new, nt.links.new
        self.out = self.N("ShaderNodeOutputMaterial")
        self.bsdf = self.N("ShaderNodeBsdfPrincipled")
        self.L(self.bsdf.outputs[0], self.out.inputs["Surface"])
        self.tc = self.N("ShaderNodeTexCoord")
        self.obj, self.uv = self.tc.outputs["Object"], self.tc.outputs["UV"]
        self.geo = self.N("ShaderNodeNewGeometry")
        self.tone, self.wear, self.aux = self.attr("p2tone"), self.attr("p2wear"), self.attr("p2aux")
        a = self.N("ShaderNodeAttribute")
        a.attribute_name = "p2col"
        self.col, self.flag = a.outputs["Color"], a.outputs["Alpha"]

    def _in(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.L(v, sock)
        elif isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == "RGBA":
            sock.default_value = (*v, 1.0)
        else:
            sock.default_value = v

    def set(self, **kw):
        names = {"color": "Base Color", "rough": "Roughness", "metal": "Metallic", "emit": "Emission Color", "estr": "Emission Strength",
                 "coat": "Coat Weight", "crough": "Coat Roughness", "alpha": "Alpha", "spec": "Specular IOR Level"}
        for k, v in kw.items():
            self._in(self.bsdf.inputs[names[k]], v)

    def bump(self, height, strength=0.6, dist=0.002):
        b = self.N("ShaderNodeBump")
        b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = strength, dist
        self.L(height, b.inputs["Height"])
        self.L(b.outputs["Normal"], self.bsdf.inputs["Normal"])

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

    def voro(self, vec, scale, feature="DISTANCE_TO_EDGE"):
        n = self.N("ShaderNodeTexVoronoi")
        n.feature = feature
        n.inputs["Scale"].default_value = scale
        self.L(vec, n.inputs["Vector"])
        return n

    def ramp(self, fac, stops):
        r = self.N("ShaderNodeValToRGB")
        el = r.color_ramp.elements
        el[0].position, el[0].color = stops[0][0], (*stops[0][1], 1)
        el[1].position, el[1].color = stops[-1][0], (*stops[-1][1], 1)
        for pos, c in stops[1:-1]:
            el.new(pos).color = (*c, 1)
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
        return n.outputs["Fac"]

    def sep(self, vec):
        n = self.N("ShaderNodeSeparateXYZ")
        self.L(vec, n.inputs[0])
        return n.outputs

    def comb(self, x, y, z):
        n = self.N("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self._in(n.inputs[i], v)
        return n.outputs[0]

    def image(self, rel, vec, colour=True, interp="Linear"):
        n = self.N("ShaderNodeTexImage")
        n.image = bpy.data.images.load(str(ART / rel), check_existing=True)
        if not colour:
            n.image.colorspace_settings.name = "Non-Color"
        n.interpolation = interp
        self.L(vec, n.inputs["Vector"])
        return n.outputs["Color"]

    def edge(self, lo=0.52, hi=0.62):
        return self.step(self.geo.outputs["Pointiness"], lo, hi)

    def cavity(self, lo=0.38, hi=0.49):
        return self.step(self.geo.outputs["Pointiness"], lo, hi, 1.0, 0.0)

    def up(self, lo=0.5, hi=0.95):
        return self.step(self.sep(self.geo.outputs["Normal"])[2], lo, hi)


def m_wood(name, stops, pale, dust=(0.06, 0.05, 0.04), gloss=0.3, floor=False, grime=0.5, dust_up=0.35):
    """Grain along UV u. wear = rubbed to bare wood, aux = dark grease / soot, p2col tints the piece."""
    q = NT(name)
    u, v, _ = q.sep(q.uv)
    gv = q.comb(u, v, q.mul(q.tone, 37.0))
    grain = q.noise(q.mapping(gv, (1.2, 55.0, 1.0)), 1.0, 5.0, 0.62, 0.8)
    band = q.noise(q.mapping(gv, (0.45, 7.0, 1.0)), 1.0, 3.0, 0.5, 1.5)
    fibre = q.noise(q.mapping(gv, (8.0, 480.0, 1.0)), 1.0, 2.0, 0.5)
    fig = q.add(q.mul(grain, 0.6), q.mul(band, 0.4))
    col = q.ramp(fig, stops)
    col = q.mix(1.0, col, q.ramp(q.tone, [(0.0, (0.62, 0.6, 0.58)), (1.0, (1.3, 1.25, 1.15))]), "MULTIPLY")
    col = q.mix(1.0, col, q.col, "MULTIPLY")
    blot = q.noise(q.obj, 1.3, 5.0, 0.65, 0.6)
    col = q.mix(grime, col, q.ramp(blot, [(0.3, (0.4, 0.38, 0.36)), (0.72, (1.1, 1.08, 1.05))]), "MULTIPLY")
    patch = q.noise(q.obj, 5.0, 4.0, 0.7)
    rub = q.math("MAXIMUM", q.mul(q.edge(), 0.7), q.mul(q.wear, q.step(patch, 0.2, 0.75, 0.45, 1.0)))
    col = q.mix(q.mul(rub, 0.8), col, q.mix(q.step(fig, 0.3, 0.7), q.mix(0.5, pale, (0.0, 0.0, 0.0)), pale))
    grease = q.mul(q.aux, q.step(patch, 0.15, 0.8, 0.55, 1.0))
    col = q.mix(q.mul(grease, 0.85), col, (0.012, 0.009, 0.007))
    rough = q.add(1.0 - gloss - 0.15, q.mul(fibre, 0.3))
    rough = q.add(rough, q.mul(rub, 0.12))
    rough = q.sub(rough, q.mul(grease, 0.22))
    height = q.add(q.mul(fibre, 0.25), q.mul(grain, 0.6))
    if floor:
        ob = q.mapping(q.obj, (1.0, 1.0, 0.0))
        vr = q.voro(ob, 1.7, "F1")
        d = vr.outputs["Distance"]
        gate = q.step(q.sep(vr.outputs["Color"])[0], 0.55, 0.56)
        ring = q.mul(q.step(q.math("ABSOLUTE", q.sub(d, 0.075)), 0.004, 0.011, 1.0, 0.0), gate)
        vr2 = q.voro(ob, 2.9, "F1")
        ring2 = q.mul(q.step(q.math("ABSOLUTE", q.sub(vr2.outputs["Distance"], 0.1)), 0.005, 0.016, 1.0, 0.0), q.step(q.sep(vr2.outputs["Color"])[1], 0.6, 0.61))
        ring = q.math("MAXIMUM", ring, ring2)
        col = q.mix(q.mul(ring, 0.6), col, (0.008, 0.006, 0.005))
        vb = q.voro(q.mapping(ob, (1.0, 2.6, 1.0), (0, 0, 0.5)), 9.0, "F1")
        burn = q.mul(q.step(vb.outputs["Distance"], 0.03, 0.12, 1.0, 0.0), q.step(q.sep(vb.outputs["Color"])[2], 0.8, 0.81))
        col = q.mix(q.mul(burn, 0.92), col, (0.004, 0.003, 0.003))
        wet = q.step(q.noise(ob, 0.9, 4.0, 0.65, 1.2), 0.52, 0.62)
        col = q.mix(q.mul(wet, 0.7), col, q.mix(0.72, col, (0.0, 0.0, 0.0)))
        rough = q.sub(rough, q.mul(wet, 0.2))
        height = q.sub(height, q.mul(burn, 2.0))
    dusty = q.mul(q.math("MAXIMUM", q.mul(q.up(), dust_up), q.mul(q.cavity(), 0.8)), q.step(patch, 0.2, 0.8, 0.4, 1.0))
    dusty = q.mul(dusty, q.sub(1.0, q.mul(rub, 0.8), True))
    col = q.mix(q.mul(dusty, 0.6), col, dust)
    rough = q.add(rough, q.mul(dusty, 0.35), True)
    q.set(color=col, rough=rough)
    q.bump(height, 0.5, 0.0016)
    return q.m


def m_tile(name="tile"):
    """Glazed tile. p2col = body colour (alpha = cracked across), wear = grease and soot film, aux = chipped to the biscuit."""
    q = NT(name)
    shift = q.N("ShaderNodeVectorMath")
    shift.operation = "ADD"
    q.L(q.obj, shift.inputs[0])
    q.L(q.comb(q.mul(q.tone, 9.0), q.mul(q.tone, 5.0), q.mul(q.tone, 7.0)), shift.inputs[1])
    ov = shift.outputs[0]
    col = q.mix(1.0, q.col, q.ramp(q.tone, [(0.0, (0.55, 0.6, 0.6)), (1.0, (1.35, 1.25, 1.2))]), "MULTIPLY")
    mott = q.noise(ov, 22.0, 3.0, 0.6)
    col = q.mix(1.0, col, q.ramp(mott, [(0.3, (0.7, 0.72, 0.7)), (0.7, (1.2, 1.18, 1.15))]), "MULTIPLY")
    col = q.mix(q.mul(q.edge(0.5, 0.6), 0.5), col, q.mix(0.5, col, (0.5, 0.42, 0.3)))             # glaze thin on the arrises
    cz = q.voro(ov, 230.0).outputs["Distance"]
    craze = q.mul(q.step(cz, 0.0, 0.03, 1.0, 0.0), q.step(q.noise(ov, 3.0, 2.0), 0.4, 0.65))
    col = q.mix(q.mul(craze, 0.4), col, (0.02, 0.015, 0.01))
    u, v, _ = q.sep(q.uv)
    line = q.add(q.add(q.mul(u, q.sub(q.mul(q.tone, 2.0), 1.0)), v), q.mul(q.noise(ov, 14.0, 2.0), 0.16))
    crack = q.mul(q.step(q.math("ABSOLUTE", q.sub(line, q.add(0.5, q.mul(q.tone, 0.3)))), 0.004, 0.014, 1.0, 0.0), q.flag)
    col = q.mix(crack, col, (0.012, 0.01, 0.008))
    sm = q.noise(ov, 6.0, 4.0, 0.65, 0.4)
    film = q.mul(q.wear, q.step(sm, 0.2, 0.8, 0.5, 1.0))
    col = q.mix(q.mul(film, 0.8), col, (0.035, 0.024, 0.012))
    col = q.mix(q.step(q.aux, 0.3, 0.6), col, q.mix(q.noise(ov, 60.0), (0.3, 0.24, 0.17), (0.5, 0.42, 0.32)))
    rough = q.add(q.add(0.06, q.mul(q.tone, 0.1)), q.mul(film, 0.5))
    rough = q.add(rough, q.mul(q.step(sm, 0.5, 0.9), 0.12))
    rough = q.math("MAXIMUM", rough, q.mul(q.step(q.aux, 0.3, 0.6), 0.9))
    q.set(color=col, rough=rough, coat=0.25, crough=0.08)
    q.bump(q.sub(q.mul(mott, 0.15), q.add(q.mul(craze, 0.15), q.mul(crack, 3.0))), 0.25, 0.0008)
    return q.m


def m_matte(name, base, rough=0.85, var=0.35, dirt=(0.03, 0.025, 0.02), second=None, scale=3.0, bump=0.4, metal=0.0, fine=40.0):
    """A plain surface: base x p2col with blotchy variation; wear -> dirt colour; aux -> second colour."""
    q = NT(name)
    n1 = q.noise(q.obj, scale, 5.0, 0.65, 0.5)
    n2 = q.noise(q.obj, fine, 3.0, 0.6)
    col = q.mix(1.0, base, q.col, "MULTIPLY")
    col = q.mix(1.0, col, q.ramp(n1, [(0.25, (1 - var, 1 - var, 1 - var)), (0.75, (1 + var, 1 + var, 1 + var))]), "MULTIPLY")
    col = q.mix(1.0, col, q.ramp(q.tone, [(0.0, (0.8, 0.8, 0.8)), (1.0, (1.2, 1.2, 1.2))]), "MULTIPLY")
    col = q.mix(q.mul(q.wear, q.step(n1, 0.2, 0.8, 0.55, 1.0)), col, dirt)
    if second is not None:
        col = q.mix(q.aux, col, second)
    col = q.mix(q.mul(q.cavity(), 0.5), col, dirt)
    q.set(color=col, rough=q.add(rough - 0.1, q.mul(n2, 0.2), True), metal=metal)
    if bump:
        q.bump(q.add(q.mul(n2, 0.5), n1), bump, 0.0015)
    return q.m


def m_metal(name, bright, tarn, rough_b=0.22, rough_t=0.55, green=0.25):
    """Brass / copper / steel: tarnished brown, bright only where wear says hands or polish reach."""
    q = NT(name)
    n1 = q.noise(q.obj, 9.0, 5.0, 0.65, 0.4)
    n2 = q.noise(q.obj, 70.0, 3.0, 0.6)
    pol = q.mul(q.math("MAXIMUM", q.wear, q.mul(q.edge(0.55, 0.66), 0.6)), q.step(n1, 0.2, 0.75, 0.5, 1.0))
    col = q.mix(pol, q.mix(n1, tarn, q.mix(0.5, tarn, (0.0, 0.0, 0.0))), bright)
    verd = q.mul(q.mul(q.cavity(0.4, 0.5), q.step(n1, 0.45, 0.7)), green * 3.0)
    col = q.mix(verd, col, (0.08, 0.2, 0.15))
    col = q.mix(q.mul(q.aux, 0.9), col, (0.01, 0.009, 0.008))
    col = q.mix(1.0, col, q.col, "MULTIPLY")
    rough = q.add(q.add(rough_t, q.mul(pol, rough_b - rough_t)), q.mul(n2, 0.12))
    rough = q.add(rough, q.mul(q.aux, 0.4), True)
    q.set(color=col, rough=rough, metal=q.sub(1.0, q.add(q.mul(verd, 0.8), q.mul(q.aux, 0.7)), True))
    q.bump(q.add(n2, q.mul(n1, 2.0)), 0.15, 0.0006)
    return q.m


def m_iron_paint():
    """Cast iron under many coats of chipped paint. wear = bare polished iron (hands), aux = boot scuff and dirt."""
    q = NT("iron_paint")
    n1 = q.noise(q.obj, 11.0, 6.0, 0.7, 0.3)
    n2 = q.noise(q.obj, 55.0, 4.0, 0.65)
    lump = q.noise(q.obj, 24.0, 2.0, 0.5)
    chip = q.add(q.mul(n1, 0.6), q.mul(n2, 0.4))
    edge = q.edge(0.53, 0.63)
    lvl = q.add(chip, q.add(q.mul(edge, 0.12), q.mul(q.aux, 0.07)))
    col = q.ramp(lvl, [(0.0, (0.01, 0.013, 0.01)), (0.585, (0.01, 0.013, 0.01)), (0.6, (0.11, 0.045, 0.028)), (0.66, (0.11, 0.045, 0.028)),
                       (0.675, (0.22, 0.19, 0.13)), (0.71, (0.22, 0.19, 0.13)), (0.725, (0.09, 0.05, 0.03)), (1.0, (0.06, 0.035, 0.02))])
    bare = q.mul(q.wear, q.step(n1, 0.25, 0.7, 0.6, 1.0))
    col = q.mix(bare, col, (0.2, 0.185, 0.17))
    scuff = q.mul(q.aux, q.step(n2, 0.3, 0.7))
    col = q.mix(q.mul(scuff, 0.6), col, (0.09, 0.075, 0.06))
    col = q.mix(q.mul(q.math("MAXIMUM", q.cavity(), q.mul(q.up(0.3, 0.9), 0.7)), 0.6), col, (0.035, 0.03, 0.024))
    rough = q.add(q.add(0.42, q.mul(q.step(lvl, 0.58, 0.72), 0.4)), q.mul(scuff, 0.3))
    rough = q.sub(rough, q.mul(bare, 0.25), True)
    q.set(color=col, rough=rough, metal=q.mul(bare, 0.9))
    q.bump(q.sub(q.mul(lump, 0.8), q.mul(q.step(lvl, 0.58, 0.61), 1.5)), 0.35, 0.0012)
    return q.m


def m_grate():
    """Black-leaded cast iron. aux = soot (dead matt black), wear = burnt to rust by the heat."""
    q = NT("grate")
    n1 = q.noise(q.obj, 14.0, 5.0, 0.65)
    n2 = q.noise(q.obj, 90.0, 3.0, 0.6)
    col = q.mix(n1, (0.006, 0.006, 0.007), (0.018, 0.017, 0.018))
    col = q.mix(q.mul(q.edge(0.54, 0.64), 0.5), col, (0.06, 0.058, 0.055))
    rust = q.mul(q.wear, q.step(n1, 0.3, 0.7, 0.3, 1.0))
    col = q.mix(rust, col, q.mix(n2, (0.1, 0.03, 0.012), (0.18, 0.07, 0.03)))
    soot = q.mul(q.aux, q.step(n1, 0.15, 0.8, 0.6, 1.0))
    col = q.mix(soot, col, (0.004, 0.004, 0.004))
    q.set(color=col, rough=q.add(q.add(0.55, q.mul(rust, 0.35)), q.mul(soot, 0.45), True), metal=q.sub(0.15, q.add(soot, rust), True), spec=0.3)
    q.bump(q.add(n2, n1), 0.3, 0.001)
    return q.m


def m_paper(S):
    """Faded damask. wear = soot halo over a burner, aux = damp. Browner towards the ceiling; pale where pictures hung."""
    q = NT("paper")
    uvm = q.mapping(q.uv, (1 / 1.07, 1 / 1.07, 1.0))
    col = q.image("victorian/wall_damask_faded.png", uvm)
    hgt = q.image("victorian/wall_damask_faded_height.png", uvm, False)
    x, y, z = q.sep(q.obj)
    n1 = q.noise(q.obj, 1.6, 5.0, 0.65, 0.6)
    n2 = q.noise(q.obj, 9.0, 4.0, 0.7)
    smoke = q.add(q.step(z, 1.7, 4.0, 0.25, 1.0), q.mul(n1, 0.35))
    pale = None
    for (bx0, bx1), (by0, by1), (bz0, bz1) in ((3.55, 4.25), (S.Y1 - 0.1, S.Y1 + 0.1), (2.2, 2.78)), ((S.X1 - 0.1, S.X1 + 0.1), (1.85, 2.4), (2.25, 2.95)):
        mk = None
        for val, lo, hi in ((x, bx0, bx1), (y, by0, by1), (z, bz0, bz1)):
            t = q.mul(q.step(val, lo - 0.004, lo + 0.004), q.step(val, hi - 0.004, hi + 0.004, 1.0, 0.0))
            mk = t if mk is None else q.mul(mk, t)
        pale = mk if pale is None else q.math("MAXIMUM", pale, mk)
    smoke = q.mul(smoke, q.sub(1.0, q.mul(pale, 0.55)))
    col = q.mix(1.0, col, q.ramp(smoke, [(0.0, (0.6, 0.54, 0.44)), (0.5, (0.4, 0.31, 0.2)), (1.0, (0.22, 0.15, 0.08))]), "MULTIPLY")
    halo = q.mul(q.wear, q.step(n1, 0.1, 0.9, 0.7, 1.0))
    col = q.mix(q.mul(halo, 0.9), col, (0.022, 0.016, 0.01))
    dm = q.add(q.aux, q.mul(q.sub(n1, 0.5), 0.5))
    damp = q.step(dm, 0.42, 0.5)
    tide = q.mul(q.step(q.math("ABSOLUTE", q.sub(dm, 0.46)), 0.0, 0.035, 1.0, 0.0), q.step(q.aux, 0.05, 0.2))
    col = q.mix(q.mul(damp, 0.55), col, q.mix(n2, (0.1, 0.075, 0.04), (0.2, 0.17, 0.11)))
    col = q.mix(q.mul(tide, 0.6), col, (0.07, 0.045, 0.02))
    fly = q.step(q.noise(q.obj, 160.0, 1.0), 0.78, 0.8)
    col = q.mix(q.mul(fly, 0.5), col, (0.02, 0.015, 0.01))
    col = q.mix(q.geo.outputs["Backfacing"], col, (0.42, 0.36, 0.26))
    q.set(color=col, rough=q.add(0.78, q.mul(damp, 0.15)), spec=0.2)
    q.bump(q.add(hgt, q.mul(n2, 0.25)), 0.35, 0.0012)
    return q.m


def m_plasterwork():
    """Run plaster (cornice, roses), painted cream long ago. wear = soot, aux = brown water stain."""
    q = NT("plasterwork")
    n1 = q.noise(q.obj, 2.2, 5.0, 0.65, 0.5)
    n2 = q.noise(q.obj, 30.0, 4.0, 0.65)
    col = q.mix(n1, (0.1, 0.066, 0.03), (0.23, 0.175, 0.095))
    col = q.mix(q.mul(q.cavity(0.36, 0.5), 0.85), col, (0.022, 0.016, 0.01))
    col = q.mix(q.mul(q.edge(0.56, 0.7), 0.3), col, (0.32, 0.26, 0.16))
    ck = q.voro(q.obj, 5.0).outputs["Distance"]
    crack = q.mul(q.step(ck, 0.0, 0.006, 1.0, 0.0), q.step(n1, 0.45, 0.6))
    col = q.mix(q.mul(crack, 0.85), col, (0.015, 0.012, 0.01))
    st = q.add(q.aux, q.mul(q.sub(n1, 0.5), 0.6))
    stain = q.step(st, 0.4, 0.5)
    col = q.mix(q.mul(stain, 0.7), col, q.mix(q.step(st, 0.42, 0.6), (0.05, 0.028, 0.012), (0.16, 0.1, 0.045)))
    sootf = q.step(q.wear, 0.0, 1.15)
    col = q.mix(q.mul(sootf, 0.965), col, (0.01, 0.008, 0.006))
    chipc = q.step(n2, 0.74, 0.77)
    col = q.mix(q.mul(chipc, q.edge(0.5, 0.6)), col, (0.6, 0.58, 0.52))
    q.set(color=col, rough=q.add(0.82, q.mul(sootf, 0.18)), spec=q.sub(0.25, q.mul(sootf, 0.22)))
    q.bump(q.sub(q.add(q.mul(n2, 0.5), n1), q.mul(crack, 2.0)), 0.35, 0.0015)
    return q.m


def m_tin():
    """Pressed tin painted cream, smoked to tobacco. wear = soot halo, aux = rust at seams and damage."""
    q = NT("tin")
    hgt = q.image("victorian/ceiling_pressed_tin_height.png", q.uv, False)
    h = q.sep(hgt)[0]
    n1 = q.noise(q.obj, 1.1, 5.0, 0.7, 0.6)
    n2 = q.noise(q.obj, 26.0, 4.0, 0.65)
    col = q.mix(q.step(n1, 0.25, 0.75), (0.045, 0.027, 0.012), (0.125, 0.085, 0.038))
    col = q.mix(1.0, col, q.ramp(q.tone, [(0.0, (0.72, 0.7, 0.66)), (1.0, (1.22, 1.18, 1.1))]), "MULTIPLY")
    col = q.mix(1.0, col, q.col, "MULTIPLY")
    col = q.mix(q.step(h, 0.45, 0.0, 0.0, 0.7), col, (0.02, 0.014, 0.008))                         # soot settles in the hollows
    col = q.mix(q.step(h, 0.7, 1.0, 0.0, 0.3), col, (0.2, 0.15, 0.08))
    u, v, _ = q.sep(q.mapping(q.uv, (2.0, 2.0, 1.0)))
    fu = q.math("ABSOLUTE", q.sub(q.math("FRACT", u), 0.5))
    fv = q.math("ABSOLUTE", q.sub(q.math("FRACT", v), 0.5))
    seam = q.step(q.math("MAXIMUM", fu, fv), 0.455, 0.5)
    rust = q.math("MAXIMUM", q.mul(seam, q.step(n2, 0.45, 0.7)), q.mul(q.step(n2, 0.66, 0.72), q.step(n1, 0.5, 0.7)))
    rust = q.math("MAXIMUM", rust, q.mul(q.aux, q.step(n2, 0.3, 0.6)))
    col = q.mix(q.mul(rust, 0.85), col, q.mix(n2, (0.035, 0.014, 0.006), (0.13, 0.05, 0.018)))
    sootf = q.step(q.wear, 0.05, 0.95)
    col = q.mix(q.mul(sootf, 0.93), col, (0.007, 0.005, 0.004))
    q.set(color=col, rough=q.add(q.add(0.5, q.mul(rust, 0.4)), q.mul(sootf, 0.45), True), spec=q.sub(0.35, q.mul(sootf, 0.32)))
    q.bump(q.add(q.mul(h, 3.0), q.mul(n2, 0.12)), 0.5, 0.004)
    return q.m


def m_image(name, rel, tile, tint=(1, 1, 1), rough=0.9, hrel=None, soot=(0.01, 0.008, 0.007), gloss_crack=False):
    q = NT(name)
    uvm = q.mapping(q.uv, (1 / tile, 1 / tile, 1.0))
    col = q.mix(1.0, q.image(rel, uvm), tint, "MULTIPLY")
    n1 = q.noise(q.obj, 2.0, 5.0, 0.7, 0.5)
    col = q.mix(1.0, col, q.ramp(n1, [(0.2, (0.45, 0.42, 0.4)), (0.8, (1.1, 1.08, 1.05))]), "MULTIPLY")
    col = q.mix(q.mul(q.wear, q.step(n1, 0.1, 0.9, 0.6, 1.0)), col, soot)
    r = rough
    if gloss_crack:
        ov = q.mapping(q.obj, (1, 1, 1), (0, 0, 0), (0, 0, 0))
        ck = q.voro(ov, 38.0).outputs["Distance"]
        crack = q.mul(q.step(ck, 0.0, 0.03, 1.0, 0.0), q.flag)
        cz = q.step(q.voro(ov, 150.0).outputs["Distance"], 0.0, 0.04, 0.5, 0.0)
        col = q.mix(q.math("MAXIMUM", crack, cz), col, (0.012, 0.01, 0.008))
        col = q.mix(q.step(q.aux, 0.3, 0.6), col, (0.42, 0.33, 0.24))
        r = q.add(rough, q.mul(q.wear, 0.5), True)
        q.set(coat=0.3, crough=0.1)
    q.set(color=col, rough=r)
    if hrel:
        q.bump(q.image(hrel, uvm, False), 0.6, 0.004)
    return q.m


def m_slate():
    """Chimney-piece: slate enamelled black and marbled with green-grey and ochre veins. wear = soot, aux = rubbed grey."""
    q = NT("slate")
    w = q.noise(q.obj, 3.0, 5.0, 0.7, 1.0)
    v1 = q.step(q.math("ABSOLUTE", q.sub(w, 0.5)), 0.0, 0.03, 1.0, 0.0)
    w2 = q.noise(q.mapping(q.obj, (1, 1, 1), (0.4, 0.2, 0.9), (3, 1, 2)), 5.5, 5.0, 0.65, 0.8)
    v2 = q.step(q.math("ABSOLUTE", q.sub(w2, 0.47)), 0.0, 0.018, 1.0, 0.0)
    cloud = q.noise(q.obj, 7.0, 4.0, 0.6)
    col = q.mix(q.step(cloud, 0.45, 0.75), (0.008, 0.009, 0.009), (0.03, 0.05, 0.04))
    col = q.mix(q.mul(v1, 0.4), col, (0.1, 0.12, 0.09))
    col = q.mix(q.mul(v2, 0.3), col, (0.12, 0.09, 0.05))
    n2 = q.noise(q.obj, 45.0, 3.0, 0.6)
    chip = q.mul(q.math("MAXIMUM", q.mul(q.edge(0.53, 0.62), q.step(n2, 0.4, 0.6)), q.step(q.aux, 0.3, 0.7)), 1.0)
    col = q.mix(chip, col, (0.09, 0.095, 0.1))
    dusty = q.mul(q.up(0.6, 0.98), q.step(cloud, 0.2, 0.7, 0.5, 1.0))
    col = q.mix(q.mul(dusty, 0.55), col, (0.1, 0.09, 0.075))
    col = q.mix(q.mul(q.wear, 0.9), col, (0.006, 0.005, 0.005))
    q.set(color=col, rough=q.add(q.add(0.16, q.mul(chip, 0.5)), q.add(q.mul(dusty, 0.5), q.mul(q.wear, 0.6)), True), coat=0.2)
    q.bump(q.sub(q.mul(n2, 0.3), chip), 0.2, 0.0008)
    return q.m


def m_coal():
    """Coal: black and dull on top, the heart glowing. wear = heat."""
    q = NT("coal")
    n1 = q.noise(q.obj, 60.0, 3.0, 0.6)
    n2 = q.noise(q.obj, 18.0, 4.0, 0.7)
    heat = q.mul(q.wear, q.step(n2, 0.15, 0.85, 0.7, 1.35))
    ashy = q.step(q.add(q.mul(q.wear, 0.6), q.mul(n1, 0.5)), 0.5, 0.75)
    col = q.mix(n1, (0.006, 0.006, 0.007), (0.02, 0.02, 0.022))
    col = q.mix(q.mul(ashy, 0.45), col, (0.09, 0.085, 0.08))
    crack = q.step(q.voro(q.obj, 85.0).outputs["Distance"], 0.0, 0.09, 1.0, 0.0)                   # glow shows in the cracks between the lumps' crust
    heat = q.add(heat, q.mul(crack, q.mul(q.wear, 0.5)), True)
    em = q.ramp(heat, [(0.0, (0, 0, 0)), (0.14, (0, 0, 0)), (0.3, (0.55, 0.05, 0.0)), (0.55, (1.0, 0.16, 0.005)), (0.8, (1.0, 0.3, 0.02)), (1.0, (1.0, 0.48, 0.08))])
    q.set(color=col, rough=q.add(0.5, q.mul(n1, 0.4)), emit=em, estr=q.step(heat, 0.12, 1.0, 0.0, 9.0), spec=0.3)
    q.bump(q.add(n1, n2), 0.6, 0.002)
    return q.m


FL_K = dict(z0=0.27, zh=0.30, thr0=0.40, thrh=0.40, sc=62.0, gain=2.0, patch=0.44)      # the coal fire's flames (shading)


def m_flame(cx=-3.6, cy=5.05):
    """Gas-and-coal licking flames as a small volume: little tongues cut from noise that is stretched upward and rises,
    which only stand on part of the coals (patches), thin out toward their tips, are blue where they leave the coal and
    yellow above, and are mostly transparent (emission only, soft rims). The coals' own glow does most of the work."""
    q = NT("flame")
    q.nt.nodes.remove(q.bsdf)
    K = FL_K
    t = q.N("ShaderNodeValue")
    t.outputs[0].default_value = 0.0
    try:
        fc = q.nt.driver_add('nodes["%s"].outputs[0].default_value' % t.name)
        fc.driver.expression = "frame / 24.0"
    except Exception:
        pass
    p = q.N("ShaderNodeNewGeometry").outputs["Position"]
    d = q.N("ShaderNodeVectorMath")
    d.operation = "SUBTRACT"
    q.L(p, d.inputs[0])
    d.inputs[1].default_value = (cx, cy, 0.0)
    px, py, pz = q.sep(d.outputs[0])
    hz = q.step(pz, K["z0"], K["z0"] + K["zh"])
    rise = q.comb(0.0, 0.0, q.mul(t.outputs[0], -0.55))

    def moving(vec, sx, sy, sz, speed=1.0):
        mp = q.mapping(vec, (sx, sy, sz))
        ad = q.N("ShaderNodeVectorMath")
        ad.operation = "ADD"
        q.L(mp, ad.inputs[0])
        sc = q.N("ShaderNodeVectorMath")
        sc.operation = "SCALE"
        q.L(rise, sc.inputs[0])
        sc.inputs[3].default_value = speed
        q.L(sc.outputs[0], ad.inputs[1])
        return ad.outputs[0]
    wob = q.noise(moving(d.outputs[0], 14.0, 14.0, 9.0, 0.5), 1.0, 2.0, 0.5)                          # sway
    wob = q.mul(q.sub(wob, 0.5), 0.012)
    wv = q.comb(wob, q.mul(wob, 0.7), 0.0)
    ad = q.N("ShaderNodeVectorMath")
    ad.operation = "ADD"
    q.L(d.outputs[0], ad.inputs[0])
    q.L(wv, ad.inputs[1])
    pw = ad.outputs[0]
    tong = q.noise(moving(pw, K["sc"], K["sc"], K["sc"] * 0.32, 1.0), 1.0, 3.0, 0.55)
    fine = q.noise(moving(pw, K["sc"] * 2.6, K["sc"] * 2.6, K["sc"] * 0.8, 1.7), 1.0, 2.0, 0.5)
    patch = q.noise(moving(pw, 15.0, 15.0, 4.0, 0.25), 1.0, 2.0, 0.5)                                 # where the gas is burning
    stand = q.step(patch, K["patch"] - 0.1, K["patch"] + 0.12)
    ex = q.math("POWER", q.math("DIVIDE", px, 0.215), 2.0)                                             # inside the coal footprint
    ey = q.math("POWER", q.math("DIVIDE", q.sub(py, 0.10), 0.19), 2.0)
    env = q.sub(1.0, q.add(ex, ey), True)
    thr = q.add(K["thr0"], q.mul(hz, K["thrh"]))
    val = q.sub(q.add(tong, q.mul(q.sub(fine, 0.5), 0.2)), thr)
    val = q.sub(val, q.mul(q.sub(1.0, q.mul(stand, q.step(env, 0.0, 0.25))), 1.0))
    body = q.step(val, 0.0, 0.07)
    core = q.sub(1.0, q.mul(hz, 0.85), True)
    colour = q.ramp(core, [(0.0, (1.0, 0.09, 0.01)), (0.35, (1.0, 0.33, 0.03)), (0.62, (1.0, 0.55, 0.1)), (0.8, (0.35, 0.42, 1.0)), (1.0, (0.08, 0.2, 1.0))])
    low = q.step(hz, 0.0, 0.16, 1.0, 0.0)                                                              # blue only right at the coal
    colour = q.mix(low, q.ramp(q.sub(1.0, hz, True), [(0.0, (1.0, 0.12, 0.012)), (0.45, (1.0, 0.32, 0.03)), (1.0, (1.0, 0.55, 0.1))]), (0.06, 0.16, 1.0))
    strength = q.mul(body, q.mul(q.add(1.2, q.mul(q.step(val, 0.0, 0.25), 3.5)), K["gain"]))
    em = q.N("ShaderNodeEmission")
    q.L(colour, em.inputs["Color"])
    q.L(strength, em.inputs["Strength"])
    ab = q.N("ShaderNodeVolumeAbsorption")
    ab.inputs["Color"].default_value = (0.5, 0.4, 0.3, 1.0)
    q.L(q.mul(body, 6.0), ab.inputs["Density"])
    ad2 = q.N("ShaderNodeAddShader")
    q.L(em.outputs[0], ad2.inputs[0])
    q.L(ab.outputs[0], ad2.inputs[1])
    q.L(ad2.outputs[0], q.out.inputs["Volume"])
    return q.m


def m_cobweb():
    q = NT("cobweb")
    q.nt.nodes.remove(q.bsdf)
    u, v, _ = q.sep(q.uv)
    rad = q.step(q.math("ABSOLUTE", q.sub(q.math("FRACT", q.mul(u, 13.0)), 0.5)), 0.0, 0.07, 1.0, 0.0)
    cir = q.step(q.math("ABSOLUTE", q.sub(q.math("FRACT", q.add(q.mul(v, 17.0), q.mul(q.noise(q.uv, 5.0), 1.5))), 0.5)), 0.0, 0.07, 1.0, 0.0)
    fac = q.add(q.mul(q.math("MAXIMUM", rad, cir), 0.5), q.mul(q.noise(q.obj, 40.0, 3.0), 0.22), True)
    df = q.N("ShaderNodeBsdfDiffuse")
    df.inputs["Color"].default_value = (0.2, 0.18, 0.15, 1)
    tr = q.N("ShaderNodeBsdfTransparent")
    ms = q.N("ShaderNodeMixShader")
    q.L(fac, ms.inputs[0])
    q.L(tr.outputs[0], ms.inputs[1])
    q.L(df.outputs[0], ms.inputs[2])
    q.L(ms.outputs[0], q.out.inputs["Surface"])
    return q.m


def materials(S):
    M = {}
    M["deal"] = m_wood("deal", [(0.3, (0.024, 0.018, 0.012)), (0.5, (0.052, 0.039, 0.026)), (0.7, (0.085, 0.066, 0.044))], (0.24, 0.185, 0.115),
                       dust=(0.07, 0.058, 0.043), gloss=0.12, floor=True, grime=0.75, dust_up=0.0)
    M["mahogany"] = m_wood("mahogany", [(0.3, (0.012, 0.004, 0.0025)), (0.5, (0.04, 0.012, 0.006)), (0.7, (0.085, 0.03, 0.013))], (0.3, 0.17, 0.09), gloss=0.5)
    M["beam"] = m_wood("beam", [(0.3, (0.006, 0.003, 0.002)), (0.5, (0.018, 0.008, 0.004)), (0.7, (0.04, 0.018, 0.008))], (0.16, 0.1, 0.055), gloss=0.3,
                       dust=(0.03, 0.024, 0.018), dust_up=0.0)
    M["tile"] = m_tile()
    M["grout"] = m_matte("grout", (0.075, 0.062, 0.048), 0.95, 0.4, scale=14.0)
    M["plaster"] = m_matte("plaster", (0.3, 0.26, 0.2), 0.9, 0.3, dirt=(0.05, 0.04, 0.03))
    M["paper"] = m_paper(S)
    M["plasterwork"] = m_plasterwork()
    M["gilt"] = m_metal("gilt", (0.8, 0.55, 0.2), (0.16, 0.07, 0.03), 0.3, 0.6, 0.0)
    M["tin"] = m_tin()
    M["iron_paint"] = m_iron_paint()
    M["grate"] = m_grate()
    M["brick"] = m_image("brick", "surfaces/london_stock_brick_color.png", 2.03, (0.3, 0.26, 0.22), 0.95, "surfaces/london_stock_brick_height.png")
    M["cheek"] = m_image("cheek_tile", "victorian/floor_encaustic_tile.png", 1.0, (0.3, 0.25, 0.2), 0.14, None, (0.01, 0.008, 0.006), True)
    M["slate"] = m_slate()
    M["stone"] = m_matte("stone", (0.06, 0.056, 0.05), 0.8, 0.3, dirt=(0.13, 0.125, 0.12), second=(0.012, 0.01, 0.009), scale=5.0, bump=0.6)
    M["brass"] = m_metal("brass", (0.78, 0.56, 0.22), (0.1, 0.06, 0.025))
    M["copper"] = m_metal("copper", (0.75, 0.33, 0.2), (0.07, 0.03, 0.02), 0.28, 0.6, 0.5)
    M["steel"] = m_metal("steel", (0.5, 0.49, 0.47), (0.035, 0.028, 0.024), 0.25, 0.6, 0.0)
    M["coal"] = m_coal()
    M["flame"] = m_flame()
    M["ash"] = m_matte("ash", (0.075, 0.072, 0.07), 0.98, 0.5, dirt=(0.03, 0.028, 0.026), second=(0.05, 0.02, 0.012), scale=30.0, bump=0.8)
    M["soot"] = m_matte("soot", (0.012, 0.011, 0.01), 0.97, 0.4, scale=8.0)
    M["dirt"] = m_matte("dirt", (0.012, 0.01, 0.008), 1.0, 0.3)
    M["ceramic"] = m_tile("ceramic")
    M["paperwhite"] = m_matte("spill", (0.5, 0.45, 0.36), 0.85, 0.25, dirt=(0.02, 0.015, 0.01), scale=20.0, bump=0.2)
    M["wax"] = m_matte("wax", (0.6, 0.52, 0.36), 0.45, 0.15, dirt=(0.05, 0.04, 0.03), scale=20.0, bump=0.2)
    M["bristle"] = m_matte("bristle", (0.05, 0.035, 0.02), 0.8, 0.5, scale=60.0, bump=0.0)
    M["cobweb"] = m_cobweb()
    return M


# ------------------------------------------------------------------------------------------------ where the room is worn
def seg_dist(x, y, a, b):
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    return np.hypot(x - ax - t * dx, y - ay - t * dy)


def tread(S, x, y):
    """0..1: how much boots have worn the floor here (door to bar, along the counter, round the fire, behind the bar)."""
    cx, yf = S.HEARTH["cx"], S.HEARTH["y_front"]
    door = (S.DOOR[0] + S.DOOR[1]) / 2
    paths = [([(door, S.Y0 - 0.2), (door + 0.3, S.Y0 + 1.5), (S.BX - 0.4, S.BY - 0.6)], 0.5, 1.0),
             ([(S.BX - 0.38, -4.5), (S.BX - 0.38, S.BY + 0.3), (S.X1 - 0.4, S.BY + 0.38)], 0.36, 1.0),
             ([(door + 0.3, S.Y0 + 1.5), (S.BX - 0.4, -3.2)], 0.45, 0.8),
             ([(door + 0.3, S.Y0 + 1.5), (cx + 0.2, yf - 1.6)], 0.45, 0.75),
             ([(cx - 1.3, yf - 1.05), (cx + 1.3, yf - 1.05)], 0.3, 0.9),
             ([(S.BX + 0.35, S.Y0 + 0.45), (S.BX + 1.75, -4.3), (S.BX + 1.75, 0.6)], 0.42, 0.9),
             ([(door, S.Y0 + 0.1), (door, S.Y0 + 0.9)], 0.5, 1.0)]
    w = np.zeros(np.broadcast(x, y).shape)
    for pts, sig, amp in paths:
        for a, b in zip(pts[:-1], pts[1:]):
            w = np.maximum(w, amp * np.exp(-(seg_dist(x, y, a, b) / sig) ** 2))
    return w


def wall_dist(S, x, y):
    d = np.minimum(np.minimum(x - S.X0, S.X1 - x), np.minimum(y - S.Y0, S.Y1 - y))
    return np.minimum(d, np.where(x > S.BX + 0.7, np.minimum(np.abs(S.BACK_BAR["x0"] - x), 9.0), 9.0))


def soot_halo(S, x, y, z):
    """0..1 smoke staining on a wall point above the gas brackets and the fire."""
    h = np.zeros(np.broadcast(x, y, z).shape)
    for bx, by, nx, ny in S.BRACKETS:
        off = np.abs((x - bx) * nx + (y - by) * ny)
        da = np.abs((x - bx) * ny - (y - by) * nx)
        h = np.maximum(h, np.where(off < 0.35, np.exp(-(da / (0.2 + 0.28 * smooth(z, 2.3, 3.9))) ** 2) * smooth(z, 2.25, 2.8) * (0.5 + 0.5 * smooth(z, 2.6, 3.9)), 0.0))
    cx, yf = S.HEARTH["cx"], S.HEARTH["y_front"]
    near = np.abs(y - yf) < 0.1
    h = np.maximum(h, np.where(near, 0.45 * np.exp(-((x - cx) / 0.65) ** 2) * smooth(z, 4.3, 1.4), 0.0))
    return h


# ------------------------------------------------------------------------------------------------ floor
def build_floor(col, S, M):
    g, nl = Geo(101), []
    rng = g.rng
    hx0, hx1, hy = S.HEARTH["x0"] - 0.1, S.HEARTH["x1"] + 0.1, S.HEARTH["floor_y"]

    def rows(y0, y1):
        w = rng.uniform(0.122, 0.138, int(round((y1 - y0) / 0.13)))
        return y0 + np.concatenate([[0.0], np.cumsum(w)]) * (y1 - y0) / w.sum()
    ye = np.concatenate([rows(S.Y0, hy), rows(hy, S.Y1)[1:]])
    joists = S.X0 + 0.2 + 0.4 * np.arange(int(S.L / 0.4))

    def top(x, y, v, hb, cup):
        return -0.0006 - hb - 0.0016 * tread(S, x, y) + cup * 0.0006 * (1 - (2 * v - 1) ** 2)

    def piece(xs, ex, lo, hi, hb, cup, tint, uo):
        w = hi - lo
        ys = np.stack([lo, lo + 0.0002, lo + 0.0012, lo + 0.004, lo + 0.007, lo + 0.2 * w, lo + 0.5 * w, lo + 0.8 * w, hi - 0.007, hi - 0.004, hi - 0.0012, hi - 0.0002, hi], 1)
        ey = np.array([-0.008, -0.0016, -0.0005, 0, 0, 0, 0, 0, 0, 0, -0.0005, -0.0016, -0.008])
        X = np.broadcast_to(xs[:, None], ys.shape)
        v = (ys - lo[:, None]) / w[:, None]
        W = tread(S, X, ys)
        Z = top(X, ys, v, hb, cup) + np.minimum(ex[:, None], ey[None, :])
        G = smooth(wall_dist(S, X, ys), 0.55, 0.03) * (1 - 0.7 * W)
        wr = np.clip(W * (0.55 + 0.45 * vnoise(X * 2.1, ys * 2.1, 5)) + 0.12 * vnoise(X * 0.7, ys * 0.7, 6), 0, 1)
        g.grid(np.stack([X, ys, Z], -1), uv=np.stack([X + uo[0], ys + uo[1]], -1), wear=wr, aux=np.clip(G * 0.9, 0, 1), col=tint)
        xm = xs[3:-3]
        js = [j for j in joists if xs[0] + 0.06 < j < xs[-1] - 0.06] + [xs[0] + 0.022, xs[-1] - 0.022]
        for j in js:
            if rng.random() < 0.05:
                continue
            for side, vv in ((np.interp(j, xs, lo) + 0.024, 0.18), (np.interp(j, xs, hi) - 0.024, 0.82)):
                px, py = j + rng.uniform(-0.006, 0.006), side + rng.uniform(-0.005, 0.005)
                nl.append((px, py, float(top(np.float64(px), np.float64(py), vv, hb, cup)) - rng.uniform(0.0, 0.0006)))

    def board(x0, x1, ylo, yhi, tint=None):
        x0, x1 = x0 + rng.uniform(0.0003, 0.0012), x1 - rng.uniform(0.0003, 0.0012)
        n = max(2, int((x1 - x0) / 0.12))
        xs = np.concatenate([[x0, x0 + 0.0003, x0 + 0.0015, x0 + 0.004, x0 + 0.008], np.linspace(x0 + 0.05, x1 - 0.05, n), [x1 - 0.008, x1 - 0.004, x1 - 0.0015, x1 - 0.0003, x1]])
        ex = np.concatenate([[-0.008, -0.0016, -0.0004], np.zeros(n + 4), [-0.0004, -0.0016, -0.008]])
        lo = ylo + rng.uniform(0.0004, 0.0019) + 0.0005 * np.sin(xs * rng.uniform(1, 3) + rng.uniform(0, 6))
        hi = yhi - rng.uniform(0.0004, 0.0019) + 0.0005 * np.sin(xs * rng.uniform(1, 3) + rng.uniform(0, 6))
        hb, cup = rng.uniform(0.0, 0.002), rng.uniform(-1.0, 1.0)
        if tint is None:
            k = rng.uniform(0.42, 1.3)
            tint = (k * rng.uniform(0.9, 1.1), k, k * rng.uniform(0.8, 1.1))
            if rng.random() < 0.035:                                    # a board replaced in paler wood
                tint = (1.9, 1.75, 1.45)
        uo = rng.random(2) * (9.0, 3.0)
        if rng.random() < 0.03 and x1 - x0 > 1.2:                       # split along the grain
            mid = (lo + hi) / 2 + 0.012 * np.sin(xs * rng.uniform(1.5, 3.0) + rng.uniform(0, 6)) + rng.uniform(-0.02, 0.02)
            gs = rng.uniform(0.0006, 0.0018) * (0.4 + smooth(xs, x0, x0 + 0.8))
            piece(xs, ex, lo, mid - gs, hb, cup, tint, uo)
            piece(xs, ex, mid + gs, hi, hb + rng.uniform(0, 0.0008), -cup, tint, uo)
        else:
            piece(xs, ex, lo, hi, hb, cup, tint, uo)

    patches = {(18, 0): -1.2, (40, 1): 0.9, (61, 0): -3.3}
    for r in range(len(ye) - 1):
        ylo, yhi = ye[r], ye[r + 1]
        spans = [(S.X0, S.X1)] if yhi <= hy + 1e-6 else [(S.X0, hx0), (hx1, S.X1)]
        for si, (a, b) in enumerate(spans):
            x = a
            first = True
            while x < b - 1e-6:
                ln = rng.uniform(0.5, 4.0) if first else rng.uniform(1.8, 4.0)
                first = False
                xe = joists[np.argmin(np.abs(joists - (x + ln)))]
                if xe <= x + 0.3 or b - xe < 0.9:
                    xe = b
                px = patches.get((r, si))
                if px is not None and x < px and px + 0.45 < xe:         # a patch let in
                    board(x, px, ylo, yhi)
                    board(px, px + 0.45, ylo, yhi, (1.6, 1.5, 1.2))
                    board(px + 0.45, xe, ylo, yhi)
                else:
                    board(x, xe, ylo, yhi)
                x = xe
    g.obj("Floor_boards", col, M["deal"], recalc=False, sharp=50.0)

    nl = np.array(nl)
    gn = Geo(102)
    th = np.arange(6) * PI / 3
    rr = (0.0027 * gn.rng.uniform(0.8, 1.2, len(nl)))[:, None, None]
    ring = np.stack([np.cos(th), np.sin(th), np.zeros(6)], -1)[None, None]
    R = (nl[:, None, None, :] + ring * rr[:, :, :, None] * np.array([1.0, 1.0, 0.7])[None, :, None, None]
         + np.array([-0.0015, 0.0002, 0.0005])[None, :, None, None] * np.array([0.0, 0.0, 1.0]))
    gn.tube(R, wear=0.5, aux=0.3)
    gn.obj("Floor_nails", col, M["steel"], recalc=False)

    gd = Geo(103)
    quad(gd, (S.X0 - 0.4, S.Y0 - 0.4, -0.0066), (S.X1, S.Y0 - 0.4, -0.0066), (S.X1, S.Y1, -0.0066), (S.X0 - 0.4, S.Y1, -0.0066), (0, 0, 1))
    gd.obj("Floor_dirt", col, M["dirt"], recalc=False)


def quad(g, p0, p1, p2, p3, want, **kw):
    P = np.array([[p0, p3], [p1, p2]], np.float64)
    n = np.cross(P[1, 0] - P[0, 0], P[0, 1] - P[0, 0])
    g.grid(P, flip=bool(n @ np.asarray(want, np.float64) < 0), **kw)


def rect_quads(g, face, rects, d, flip=True, **kw):
    if not rects:
        return
    r = np.array(rects)
    a = np.stack([r[:, 0], r[:, 1]], 1)[:, :, None]
    z = np.stack([r[:, 2], r[:, 3]], 1)[:, None, :]
    P = face.P(a, z, d)
    g.grid(P, uv=np.stack(np.broadcast_arrays(a, z), -1), flip=flip, **kw)


# ------------------------------------------------------------------------------------------------ walls
def cut(rects, holes):
    for h in holes:
        rects = rect_minus(rects, h)
    return rects


def tile_film(S, fi, x, y, z, rnd):
    f = 0.1 + 0.25 * rnd + 0.3 * smooth(z, 0.5, 0.28)
    if fi == 7:
        f = f + 0.55 * smooth(z, 0.45, 0.6) * smooth(z, 1.4, 1.1) * (0.5 + 0.5 * vnoise(y * 1.3, z * 2, 3))
    if fi in (3, 6):
        sx = S.SETTLE["x"]
        f = f + 0.5 * np.exp(-((np.abs(x - sx) - S.SETTLE["w"] / 2 - 0.25) / 0.25) ** 2) * smooth(z, 0.5, 0.8)
    if fi == 0:
        dj = np.minimum(np.abs(x - (S.DOOR[0] - 0.25)), np.abs(x - (S.DOOR[1] + 0.3)))
        f = f + 0.5 * np.exp(-(dj / 0.22) ** 2) * smooth(z, 0.8, 1.0)
    cx, yf = S.HEARTH["cx"], S.HEARTH["y_front"]
    dfire = np.hypot(x - cx, y - yf)
    f = f + 0.75 * smooth(dfire, 2.0, 0.5) * (0.4 + 0.6 * smooth(z, 0.3, 1.5))
    return np.clip(f, 0.0, 1.0)


def tile_batch(g, face, S, fi, R, band, rng, film=None, colour=None, uvscale=None, pflag=0.014, pchip=0.018):
    """R: (m, 4) rectangles a0, a1, z0, z1 already cut. One pillowed, round-edged, tilted piece each."""
    m = len(R)
    if not m:
        return
    gp = rng.uniform(0.0009, 0.0016, (m, 4))
    A0, A1, Z0, Z1 = R[:, 0] + gp[:, 0], R[:, 1] - gp[:, 1], R[:, 2] + gp[:, 2], R[:, 3] - gp[:, 3]
    w, h = A1 - A0, Z1 - Z0
    ea, ez = np.minimum(0.004, w / 4), np.minimum(0.004, h / 4)
    p = 0.012
    ia, iz = np.minimum(0.003, w / 8), np.minimum(0.003, h / 8)
    fa = np.array([0, 0.72, 0.97, 1, 1 + p, 1 + p, 1, 0.97, 0.72, 0])
    pa = A0[:, None] + np.stack([0 * w, 0.3 * ea, ea, ea + ia, 0.33 * w, 0.67 * w, w - ea - ia, w - ea, w - 0.3 * ea, w], 1)
    if band:
        tz = np.array([0.2, 0.3, 0.38, 0.46, 0.54, 0.62, 0.7, 0.8])
        pz = Z0[:, None] + np.concatenate([np.stack([0 * h, 0.3 * ez, ez, ez + iz], 1), h[:, None] * tz[None], np.stack([h - ez - iz, h - ez, h - 0.3 * ez, h], 1)], 1)
        fz = np.array([0, 0.72, 0.97, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.97, 0.72, 0])
        roll = np.array([0, 0, 0, 0, 0, 0, 0.5, 0.95, 0.95, 0.5, 0, 0, 0, 0, 0, 0]) * 0.0055
    else:
        pz = Z0[:, None] + np.stack([0 * h, 0.3 * ez, ez, ez + iz, 0.33 * h, 0.67 * h, h - ez - iz, h - ez, h - 0.3 * ez, h], 1)
        fz, roll = fa, np.zeros(10)
    na, nz = pa.shape[1], pz.shape[1]
    PA = np.broadcast_to(pa[:, :, None], (m, na, nz)).copy()
    PZ = np.broadcast_to(pz[:, None, :], (m, na, nz)).copy()
    T, d0 = 0.0065, 0.0125
    D = d0 + T * fa[None, :, None] * fz[None, None, :] + roll[None, None, :] * np.minimum(fa, 1.0)[None, :, None]
    ua, uz = (PA - A0[:, None, None]) / w[:, None, None], (PZ - Z0[:, None, None]) / h[:, None, None]
    D = D + (rng.uniform(-0.0003, 0.0004, m)[:, None, None] + rng.normal(0, 0.0035, m)[:, None, None] * (ua - 0.5) * w[:, None, None]
             + rng.normal(0, 0.0035, m)[:, None, None] * (uz - 0.5) * h[:, None, None]) * (np.minimum(fa, 1.0)[None, :, None] > 0.5)
    aux = np.zeros((m, na, nz))
    flag = (rng.random(m) < pflag).astype(float)
    if not band:
        for t in np.nonzero((rng.random(m) < pchip) & (w > 0.1) & (h > 0.1))[0]:        # chipped at a corner
            i0, i1, i2, sa = ((0, 2, 3, 1.0), (9, 7, 6, -1.0))[rng.integers(2)]
            j0, j1, j2, sz = ((0, 2, 3, 1.0), (9, 7, 6, -1.0))[rng.integers(2)]
            r = rng.uniform(0.007, 0.022)
            PA[t, i1, j1] += sa * r
            PZ[t, i1, j1] += sz * r
            PA[t, i1, j2] += sa * r * 0.5
            PZ[t, i2, j1] += sz * r * 0.5
            D[t, i1, j1] = d0 + 0.25 * T
            D[t, i1, j2] = D[t, i2, j1] = d0 + 0.5 * T
            for i in range(min(i0, i1), max(i0, i1) + 1):
                for j in range(min(j0, j1), max(j0, j1) + 1):
                    aux[t, i, j] = 1.0
            aux[t, i1, j2] = aux[t, i2, j1] = 0.7
    P = face.P(PA, PZ, D)
    am, zm = (A0 + A1) / 2, (Z0 + Z1) / 2
    wx, wy = face.p0[0] + face.A[0] * am, face.p0[1] + face.A[1] * am
    rnd = rng.random(m)
    film = tile_film(S, fi, wx, wy, zm, rnd) if film is None else np.full(m, film) * (0.5 + rnd)
    if band:
        colr = np.array([0.008, 0.016, 0.075])[None] * rng.uniform(0.7, 1.3, (m, 1)) * (1, 1, 1)
    else:
        k = rng.uniform(0.6, 1.35, (m, 1))
        colr = np.array([0.013, 0.07, 0.03])[None] * k * np.column_stack([rng.uniform(0.6, 1.5, m), np.ones(m), rng.uniform(0.7, 1.4, m)])
        for pf, pa0, pa1, pz0, pz1, pc in PATCHES:
            sel = (fi == pf) & (am > pa0) & (am < pa1) & (zm > pz0) & (zm < pz1)
            colr[sel] = np.array(pc)[None] * rng.uniform(0.85, 1.15, (int(sel.sum()), 1))
            film[sel] *= 0.5
    if colour is not None:
        colr = np.array(colour)[None] * rng.uniform(0.85, 1.1, (m, 1))
    uv = np.stack([ua, uz], -1) if uvscale is None else np.stack([ua * w[:, None, None], uz * h[:, None, None]], -1) * uvscale
    g.grid(P, uv=uv, flip=True, wear=np.repeat(film, na * nz), aux=aux, col=np.column_stack([colr, flag]))


# replaced tiles: (face, a0, a1, z0, z1, colour): cream on the west pier, a wrong green on the north wall, a bluish one on the south, cream by the bar
PATCHES = [(7, 3.5, 4.0, 0.95, 1.5, (0.4, 0.34, 0.2)), (6, 0.5, 1.0, 0.7, 1.2, (0.05, 0.13, 0.03)), (0, 8.05, 8.4, 0.25, 0.95, (0.012, 0.075, 0.07)),
           (3, 4.2, 4.7, 1.0, 1.5, (0.035, 0.12, 0.05)), (1, 7.0, 7.35, 0.6, 1.25, (0.38, 0.33, 0.2))]


def build_walls(col, S, M, faces):
    gpl, ggr, gt, gp = Geo(201), Geo(202), Geo(203), Geo(204)
    rng = gt.rng
    cx = S.HEARTH["cx"]
    f4 = faces[4]
    cpa = f4.p0[0] - cx                                   # the chimney-piece centre along face 4
    fire_hole = (cpa - S.HEARTH["open_half_w"], cpa + S.HEARTH["open_half_w"], -1.0, S.HEARTH["open_top"])
    cp_hole = (cpa - 0.72, cpa + 0.72, -1.0, 1.40)
    cum = 0.0
    zt = S.H - S.CORNICE["drop"] + 0.006
    specials = {(1, 12): "corner", (7, 5): "corner", (6, 1): "edge", (0, 14): "edge", (3, 4): "edge", (1, 4): "edge", (7, 19): "edge"}
    for fi, f in enumerate(faces):
        holes = list(f.holes)
        # plaster behind everything
        a0, a1 = f.span(0.010)
        rect_quads(gpl, f, cut([(a0, a1, 0.0, S.H)], holes + ([fire_hole] if fi == 4 else [])), 0.010)
        # grout bed
        a0, a1 = f.span(0.0145)
        th = holes + ([cp_hole] if fi == 4 else [])
        rect_quads(ggr, f, cut([(a0, a1, 0.15, S.DADO_BAND)], th), 0.0145)
        # tiles
        a0, a1 = f.span(0.019)
        ce = list(np.arange(a0, a1 - 0.02, S.TILE)) + [a1]
        green, bandr = [], []
        for c0, c1 in zip(ce[:-1], ce[1:]):
            for k in range(10):
                z0 = 0.15 + S.TILE * k
                (bandr if k == 9 else green).extend(cut([(c0, c1, z0, z0 + S.TILE)], th))
        tile_batch(gt, f, S, fi, np.array(green).reshape(-1, 4), False, rng)
        tile_batch(gt, f, S, fi, np.array(bandr).reshape(-1, 4), True, rng)
        # paper, in drops
        a0, a1 = f.span(0.012)
        a, k = a0, 0
        while a < a1 - 1e-6:
            wd = 0.53 if k else rng.uniform(0.2, 0.53)
            ae = min(a + wd, a1)
            if a1 - ae < 0.06:
                ae = a1
            off, vo = rng.uniform(-0.0003, 0.0003), rng.uniform(-0.004, 0.004)
            sp = specials.get((fi, k))
            for r0, r1, z0, z1 in cut([(a, ae, S.DADO_CAP_TOP - 0.01, zt)], holes):
                w, h = r1 - r0, z1 - z0
                fine = sp == "corner" and z1 > zt - 0.01 and w > 0.3
                na = 30 if fine else max(2, int(math.ceil(w / 0.09)))
                nz = 70 if fine else max(2, int(math.ceil(h / 0.14)))
                aa = np.unique(np.concatenate([[r0, r0 + min(0.008, w / 4), r0 + min(0.03, w / 3)], np.linspace(r0, r1, na + 1), [r1 - min(0.03, w / 3), r1 - min(0.008, w / 4), r1]]))
                zz = np.linspace(z0, z1, nz + 1)
                AA, ZZ = np.meshgrid(aa, zz, indexing="ij")
                D = np.full(AA.shape, 0.0118 + off) + 0.0004 * smooth(AA, r1 - 0.01, r1)           # each drop laps the next
                if sp == "edge" and abs(r1 - ae) < 1e-6 and h > 0.5:                                 # a lifting seam
                    zc, zs = rng.uniform(z0 + 0.3 * h, z1 - 0.2 * h), rng.uniform(0.18, 0.4)
                    D += 0.009 * smooth(AA, r1 - 0.035, r1) * np.exp(-((ZZ - zc) / zs) ** 2)
                if fine:                                                                              # a peeled, curled corner
                    Rr, rc = 0.2, 0.034
                    qd = np.maximum(Rr - ((r1 - AA) + (z1 - ZZ)), 0.0) / math.sqrt(2)
                    s = rc * np.sin(qd / rc) - qd
                    AA, ZZ = AA + s / math.sqrt(2), ZZ + s / math.sqrt(2)
                    D = D + rc * (1 - np.cos(qd / rc)) + 0.002 * (qd > 0)
                P = f.P(AA, ZZ, D)
                gp.grid(P, uv=np.stack([cum + np.meshgrid(aa, zz, indexing="ij")[0], np.meshgrid(aa, zz, indexing="ij")[1] + vo], -1), flip=True,
                        wear=soot_halo(S, P[..., 0], P[..., 1], P[..., 2]),
                        aux=smooth(np.hypot(P[..., 0] - S.X1, P[..., 1] - S.Y1), 1.9, 0.0) * (0.3 + 0.7 * smooth(P[..., 2], 2.0, 3.9)))
            a = ae
            k += 1
        cum += f.L
    gpl.obj("Wall_plaster", col, M["plaster"], recalc=False)
    ggr.obj("Wall_grout", col, M["grout"], recalc=False)
    gt.obj("Wall_tiles", col, M["tile"], recalc=False, sharp=60.0)
    gp.obj("Wall_paper", col, M["paper"], recalc=False, sharp=0)


def build_street_walls(col, S, M, faces):
    gb, gr = Geo(301), Geo(302)
    T = S.WALL_T
    for f, ext0, ext1 in ((faces[0], T, 0.0), (faces[7], 0.0, T)):
        rect_quads(gb, f, cut([(-ext0, f.L + ext1, -0.3, S.H + 0.3)], f.holes), -T, flip=False)
        for a0, a1, z0, z1 in f.holes:
            z0 = max(z0, 0.0)
            c = f.P((a0 + a1) / 2, (z0 + z1) / 2, -T / 2)
            sides = [((a0, z0), (a0, z1)), ((a1, z0), (a1, z1)), ((a0, z1), (a1, z1))] + ([((a0, z0), (a1, z0))] if z0 > 0.01 else [])
            for (p, q) in sides:
                pts = [f.P(p[0], p[1], 0.010), f.P(q[0], q[1], 0.010), f.P(q[0], q[1], -T), f.P(p[0], p[1], -T)]
                quad(gr, *pts, c - (pts[0] + pts[2]) / 2)
    gb.obj("Street_brick", col, M["brick"], recalc=False)
    gr.obj("Street_reveals", col, M["plaster"], recalc=False)


# ------------------------------------------------------------------------------------------------ wall mouldings
SKIRT = [(0, 0.0), (0.034, 0.0), (0.036, 0.004), (0.036, 0.165), (0.033, 0.172), (0.033, 0.18), (0.030, 0.187), (0.027, 0.196), (0.0255, 0.21),
         (0.027, 0.222), (0.0275, 0.236), (0.026, 0.244), (0.0235, 0.249), (0.021, 0.25), (0, 0.25)]
CAP = [(0, 1.65), (0.024, 1.65), (0.027, 1.653), (0.029, 1.662), (0.033, 1.672), (0.041, 1.679), (0.047, 1.69), (0.05, 1.70), (0.05, 1.711),
       (0.047, 1.717), (0.04, 1.72), (0, 1.72)]
RAIL = [(0, 3.30), (0.018, 3.30), (0.022, 3.305), (0.024, 3.318), (0.034, 3.326), (0.043, 3.336), (0.045, 3.346), (0.043, 3.354), (0.036, 3.357),
        (0.030, 3.352), (0.024, 3.358), (0.022, 3.368), (0.014, 3.37), (0, 3.37)]
BEAD = [(0.011, 3.856), (0.02, 3.857), (0.027, 3.863), (0.03, 3.872), (0.027, 3.881), (0.02, 3.887), (0.011, 3.888)]


def cornice_profile(S):
    z0 = S.H - S.CORNICE["drop"]
    p = [(0, 0), (0.022, 0), (0.026, 0.005), (0.026, 0.016), (0.040, 0.027), (0.043, 0.034), (0.043, 0.088), (0.078, 0.094), (0.084, 0.099), (0.084, 0.110),
         (0.089, 0.116), (0.098, 0.140), (0.122, 0.172), (0.158, 0.194), (0.165, 0.200)]
    p += [(0.165 + 0.05 * math.sin(a), 0.25 - 0.05 * math.cos(a)) for a in np.linspace(0.0, PI / 2, 7)[1:]]
    p += [(0.215, 0.258), (0.228, 0.260), (0.235, 0.270), (0.252, 0.282), (0.262, 0.296), (0.27, 0.300), (0.27, 0.31), (0, 0.31)]
    return [(d, z0 + z) for d, z in p], z0


def build_mouldings(col, S, M, faces):
    gm = Geo(401)
    rng = gm.rng
    cpa = faces[4].p0[0] - S.HEARTH["cx"]

    def w_skirt(ring, prof):
        return np.clip(smooth(prof[:, 1], 0.12, 0.0) * (0.25 + 0.75 * vnoise(ring[:, 0] * 2.5, ring[:, 1] * 2.5, 9)) + 0.15 * (prof[:, 0] > 0.03), 0, 1)

    def a_skirt(ring, prof):
        return np.clip(0.55 * vnoise(ring[:, 0] * 1.1, ring[:, 1] * 1.1, 4) + 0.3 * smooth(prof[:, 1], 0.2, 0.25), 0, 1) * (1 - w_skirt(ring, prof))

    for pts, closed in runs(faces, 0.1, [(4, cpa - 0.735, cpa + 0.735)]):
        moulding(gm, pts, closed, SKIRT, maxlen=3.4, step=0.25, wearf=w_skirt, auxf=a_skirt)

    def w_cap(ring, prof):
        return np.clip((0.2 + 0.8 * vnoise(ring[:, 0] * 1.7, ring[:, 1] * 1.7, 12)) * smooth(prof[:, 0], 0.03, 0.05) * 0.8, 0, 1)

    for pts, closed in runs(faces, 1.68):
        moulding(gm, pts, closed, CAP, maxlen=3.0, step=0.25, wearf=w_cap, auxf=lambda r, p: 0.25 + 0.3 * vnoise(r[:, 0], r[:, 1], 2))
    for pts, closed in runs(faces, 3.33):
        moulding(gm, pts, closed, RAIL, maxlen=3.6, step=0.5, auxf=lambda r, p: 0.45 + 0.4 * soot_halo(S, r[:, 0], r[:, 1], r[:, 2]))
    gm.obj("Wall_joinery", col, M["mahogany"], bevel=0.0012, seg=2, angle=40.0)

    gg = Geo(402)
    for pts, closed in runs(faces, 3.88):
        moulding(gg, pts, closed, BEAD, maxlen=2.4, step=0.4, wearf=lambda r, p: 0.25 * vnoise(r[:, 0] * 3, r[:, 1] * 3, 7),
                 auxf=lambda r, p: np.clip(0.25 + 0.6 * vnoise(r[:, 0] * 0.9, r[:, 1] * 0.9, 8) + soot_halo(S, r[:, 0], r[:, 1], r[:, 2]), 0, 1) * 0.8)
    gg.obj("Wall_gilt_bead", col, M["gilt"], recalc=True)

    # the cornice: a run moulding in cast lengths, with dentils and egg-and-dart
    gc = Geo(403)
    rng = gc.rng
    prof, z0 = cornice_profile(S)
    pts = [f.p0 for f in faces]
    stain_at = [np.array([3.4, S.Y1]), np.array([S.X0, -2.4]), np.array([S.X1, S.Y1])]
    chip_at = np.array([-0.6, S.Y0])

    def a_corn(ring, prof):
        d = np.min([np.hypot(ring[:, 0] - s[0], ring[:, 1] - s[1]) for s in stain_at], axis=0)
        return smooth(d, 0.75, 0.1) * 0.9

    def w_corn(ring, prof):
        return np.clip(soot_halo(S, ring[:, 0], ring[:, 1], ring[:, 2]) * 0.9, 0, 1)

    def chip(ring, N):
        d = np.hypot(ring[:, 0] - chip_at[0], ring[:, 1] - chip_at[1])
        k = smooth(d, 0.34, 0.2) * (ring[:, 2] < z0 + 0.12) * (ring[:, 2] > z0 + 0.03)
        ring = ring.copy()
        ring[:, :2] -= (k * 0.035 * (0.5 + 0.5 * np.sin(ring[:, 2] * 140)))[:, None] * N
        return ring
    moulding(gc, pts, True, prof, maxlen=2.1, gap=0.0008, jit=0.0008, step=0.12, wearf=w_corn, auxf=a_corn, dispf=chip)
    # dentils
    P, T, N = stations(pts, True, 0.058, 0.043, 0.012)
    keep = (rng.random(len(P)) > 0.02) & (np.hypot(P[:, 0] - chip_at[0], P[:, 1] - chip_at[1]) > 0.22)
    P, T, N = P[keep], T[keep], N[keep]
    m = len(P)
    o8 = oct_ring(0.0165, 0.0225, 0.003)
    dd = np.array([0.04, 0.074, 0.0765])
    sc = np.array([1.0, 1.0, 0.85])
    P3 = np.column_stack([P, np.full(m, z0 + 0.062)]) + np.column_stack([np.zeros((m, 2)), rng.uniform(-0.001, 0.001, m)])
    T3, N3 = np.column_stack([T, np.zeros(m)]), np.column_stack([N, np.zeros(m)])
    R = (P3[:, None, None, :] + T3[:, None, None, :] * (o8[:, 0][None, None, :, None] * sc[None, :, None, None])
         + np.array([0, 0, 1.0])[None, None, None, :] * (o8[:, 1][None, None, :, None] * sc[None, :, None, None])
         + N3[:, None, None, :] * (dd[None, :, None, None] + rng.uniform(-0.001, 0.001, m)[:, None, None, None]))
    gc.tube(R, wear=soot_halo(S, P[:, 0], P[:, 1], np.full(m, z0 + 0.06)) * 0.9, aux=smooth(np.min([np.hypot(P[:, 0] - s[0], P[:, 1] - s[1]) for s in stain_at], axis=0), 0.75, 0.1) * 0.9)
    # egg and dart on the ovolo
    P, T, N = stations(pts, True, 0.064, 0.2, 0.02)
    m = len(P)
    T3, N3 = np.column_stack([T, np.zeros(m)]), np.column_stack([N, np.zeros(m)])
    U3 = (N3 + (0, 0, 1)) / math.sqrt(2)
    O3 = (N3 - (0, 0, 1)) / math.sqrt(2)
    C3 = np.column_stack([P, np.full(m, z0 + 0.215)]) + N3 * 0.2
    t = np.linspace(-1, 1, 9)
    rad = np.sqrt(np.maximum(1 - t * t, 0.02))
    ph = np.arange(10) * 2 * PI / 10
    sz = rng.uniform(0.9, 1.08, (m, 1, 1, 1))
    # an egg: long axis along the ovolo's slope (U), cut by the run direction (T) rings
    eg = (C3[:, None, None, :] + sz * (U3[:, None, None, :] * (t * 0.03)[None, :, None, None]
          + T3[:, None, None, :] * (rad[None, :, None, None] * np.cos(ph)[None, None, :, None] * 0.021 * (1 - 0.25 * t)[None, :, None, None])
          + O3[:, None, None, :] * (rad[None, :, None, None] * np.sin(ph)[None, None, :, None] * 0.014)))
    hs = soot_halo(S, P[:, 0], P[:, 1], np.full(m, z0 + 0.2)) * 0.9
    gc.tube(eg, wear=hs)
    o4 = oct_ring(0.0035, 0.005, 0.0015)
    C4 = C3 + T3 * 0.032
    dart = (C4[:, None, None, :] + T3[:, None, None, :] * (o4[:, 0][None, None, :, None] * np.array([1.0, 0.25])[None, :, None, None])
            + O3[:, None, None, :] * (o4[:, 1][None, None, :, None] + 0.004) + U3[:, None, None, :] * np.array([0.03, -0.034])[None, :, None, None])
    gc.tube(dart, wear=hs)
    gc.obj("Cornice", col, M["plasterwork"], recalc=True, sharp=42.0)

    # a cobweb in the north-west corner under the cornice
    gw = Geo(404)
    c = np.array([S.X0 + 0.03, S.Y1 - 0.03, z0 + 0.02])
    u, v = np.meshgrid(np.linspace(0, 1, 14), np.linspace(0, 1, 12), indexing="ij")
    ang = u * PI / 2
    r = 0.04 + v * (0.34 + 0.1 * np.sin(u * 9))
    sag = 0.05 * np.sin(v * PI) * (0.6 + 0.4 * np.sin(u * 7 + 1))
    Pw = np.stack([c[0] + r * np.cos(ang) * 0.9, c[1] - r * np.sin(ang) * 0.9, c[2] - 0.03 - 0.22 * v * (0.5 + 0.5 * np.sin(u * PI)) - sag], -1)
    gw.grid(Pw, uv=np.stack([u, v], -1))
    gw.obj("Cobweb", col, M["cobweb"], recalc=False, sharp=0)


def ellipsoids(g, C, A1, A2, A3, r1, r2, r3, nt=7, nph=8, **kw):
    """Closed little bodies (pearls, petals, coals' cousins): centres C (m, 3), axes A1..3 (m, 3) or (3,), radii scalars or (m,)."""
    C = np.asarray(C, np.float64).reshape(-1, 3)
    m = len(C)
    A1, A2, A3 = (np.broadcast_to(np.asarray(a, np.float64), (m, 3)) for a in (A1, A2, A3))
    r1, r2, r3 = (np.broadcast_to(np.asarray(r, np.float64), (m,)) for r in (r1, r2, r3))
    t = np.cos(np.linspace(PI, 0, nt) * 0.96 + 0.02 * PI)
    rad = np.sqrt(np.maximum(1 - t * t, 0.0))
    ph = np.arange(nph) * 2 * PI / nph
    R = (C[:, None, None, :] + A1[:, None, None, :] * (r1[:, None, None, None] * t[None, :, None, None])
         + A2[:, None, None, :] * (r2[:, None, None, None] * rad[None, :, None, None] * np.cos(ph)[None, None, :, None])
         + A3[:, None, None, :] * (r3[:, None, None, None] * rad[None, :, None, None] * np.sin(ph)[None, None, :, None]))
    g.tube(R, **kw)


def leaf(g, fr, L, W, thick, curl, lobes=3.0, nt=22, back=0.003, roll=0.0, **kw):
    """An acanthus-like leaf as a closed body. Local: x across, y along its length, z out of the ground it grows on.
    Scalloped outline, a raised midrib between two hollows, the tip curling out (and rolling over if roll > 0)."""
    t = np.linspace(0.012, 1.0, nt)
    w = W * np.sin(PI * t ** 0.7) ** 0.75 * (1 + 0.3 * np.abs(np.sin(lobes * PI * t)) ** 0.7 * (t < 0.93)) + 0.002
    s = np.array([-1, -0.8, -0.52, -0.22, 0, 0.22, 0.52, 0.8, 1, 0.62, 0, -0.62])
    top = np.arange(12) < 9
    sa = np.abs(s)[None, :]
    tt = t[:, None]
    zt = thick * (0.35 * (1 - sa ** 2) + 0.55 * np.exp(-(sa / 0.16) ** 2) + 0.28 * np.exp(-((sa - 0.85) / 0.2) ** 2)) * (1 - 0.55 * tt)
    z = np.where(top[None, :], zt + 0.0015, -back * (1 - sa ** 2) * (1 - 0.6 * tt))
    ang = roll * smooth(t, 0.72, 1.0) * PI * 0.9                         # the tip rolls over
    lift = curl * t ** 2.4
    yb = L * t
    y0, z0 = np.zeros(nt), np.zeros(nt)
    for i in range(1, nt):                                               # integrate the curled spine
        y0[i] = y0[i - 1] + (yb[i] - yb[i - 1]) * math.cos(ang[i]) - (lift[i] - lift[i - 1]) * math.sin(ang[i])
        z0[i] = z0[i - 1] + (yb[i] - yb[i - 1]) * math.sin(ang[i]) + (lift[i] - lift[i - 1]) * math.cos(ang[i])
    y = y0[:, None] - z * np.sin(ang)[:, None]
    zz = z0[:, None] + z * np.cos(ang)[:, None]
    g.tube(fr(np.stack([s[None, :] * w[:, None], y, zz], -1)), **kw)


# ------------------------------------------------------------------------------------------------ ceiling
def load_height(rel):
    img = bpy.data.images.load(str(ART / rel), check_existing=True)
    w, h = img.size
    a = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(h, w, 4)[:, :, 0].astype(np.float64)


def ceiling_soot(S, x, y):
    h = np.zeros(np.broadcast(x, y).shape)
    for gx, gy in S.GASOLIERS:
        h = np.maximum(h, 1.1 * np.exp(-(np.hypot(x - gx, y - gy) / 1.05) ** 2))
    for bx, by, nx, ny in S.BRACKETS:
        h = np.maximum(h, 0.9 * np.exp(-(np.hypot(x - bx - 0.3 * nx, y - by - 0.3 * ny) / 0.6) ** 2))
    return np.clip(h + 0.1 + 0.25 * vnoise(x * 0.8, y * 0.8, 21), 0, 1)


def build_ceiling(col, S, M):
    g, gn = Geo(501), Geo(502)
    rng = g.rng
    N = 45
    Q = load_height("victorian/ceiling_pressed_tin_height.png")
    hq = Q.shape[0] // 2
    Q = Q[:hq, :hq]
    I = np.zeros((hq + 1, hq + 1))
    I[1:, 1:] = Q.cumsum(0).cumsum(1)
    st = hq / (N - 1)
    c = np.arange(N) * st
    r0 = np.clip(np.round(c - st / 2).astype(int), 0, hq - 1)
    r1 = np.clip(np.round(c + st / 2).astype(int), 1, hq)
    # Hn[ix, iy]: image column = x, image row = y
    Hn = ((I[r1][:, r1] - I[r0][:, r1] - I[r1][:, r0] + I[r0][:, r0]) / ((r1 - r0)[:, None] * (r1 - r0)[None, :])).T
    Un, Vn = np.meshgrid(np.arange(N) / (2.0 * (N - 1)), np.arange(N) / (2.0 * (N - 1)), indexing="ij")
    bw = S.BEAM["half_w"] + 0.03
    cw = S.CORNICE["out"]
    ylim = [S.Y0 + cw] + [v for b in S.BEAMS_Y for v in (b - bw, b + bw)] + [S.Y1 - cw]
    x0b, x1b = S.X0 + cw, S.X1 - cw
    lx = np.linspace(-0.303, 0.303, N)
    LX, LY = np.meshgrid(lx, lx, indexing="ij")
    rim = np.maximum(np.abs(LX), np.abs(LY))
    Ps, UVs, Ws, As, Cs = [], [], [], [], []
    zc = S.H - 0.001
    pid = 0
    for b in range(4):
        y0b, y1b = ylim[2 * b], ylim[2 * b + 1]
        nx, ny = int((x1b - x0b) / S.CEIL_PANEL + 1e-6), int((y1b - y0b) / S.CEIL_PANEL + 1e-6)
        mx, my = (x1b - x0b - nx * S.CEIL_PANEL) / 2, (y1b - y0b - ny * S.CEIL_PANEL) / 2
        for i in range(nx):
            for j in range(ny):
                pid += 1
                px, py = x0b + mx + (i + 0.5) * S.CEIL_PANEL, y0b + my + (j + 0.5) * S.CEIL_PANEL
                k, fl = rng.integers(4), rng.random() < 0.5
                H, U, V = (np.rot90(a, k) for a in (Hn, Un, Vn))
                if fl:
                    H, U, V = H[::-1], U[::-1], V[::-1]
                X, Y = px + LX, py + LY
                Z = zc - ((i + j) % 2) * 0.0013 - rng.uniform(0, 0.0005) + rng.normal(0, 0.0012) * LX + rng.normal(0, 0.0012) * LY
                aux = np.zeros((N, N))
                tint = (1.0, 1.0, 1.0)
                kind = {23: "dent", 61: "sag", 97: "corner", 140: "plain", 171: "dent", 205: "sag", 238: "corner", 119: "dent", 44: "corner"}.get(pid)
                depth = 0.0125 * rng.uniform(0.92, 1.1)
                if kind == "plain":                                   # one panel replaced plain
                    H = np.where(rim > 0.262, H, 0.3)
                    tint = (1.5, 1.45, 1.3)
                Z = Z - depth * H
                if kind == "dent":
                    dx, dy = rng.uniform(-0.12, 0.12, 2)
                    gss = np.exp(-(((LX - dx) / 0.1) ** 2 + ((LY - dy) / 0.07) ** 2))
                    Z = Z + 0.011 * gss
                    aux = np.maximum(aux, gss)
                elif kind == "sag":
                    e = smooth(LY if rng.random() < 0.5 else -LY, 0.08, 0.303)
                    Z = Z - 0.024 * e * (0.55 + 0.45 * np.cos(LX * 5.0))
                    aux = np.maximum(aux, e)
                elif kind == "corner":
                    sx, sy = rng.choice([-1, 1], 2)
                    e = smooth(sx * LX + sy * LY, 0.3, 0.606) ** 1.5
                    Z = Z - 0.045 * e
                    aux = np.maximum(aux, e)
                Ps.append(np.stack([X, Y, Z], -1))
                UVs.append(np.stack([U, V], -1))
                Ws.append(ceiling_soot(S, X, Y))
                As.append(aux)
                Cs.append(tint)
        # moulded filler strips round the bay
        fz = np.array([0, 0, -0.004, -0.0065, -0.004, 0, 0])
        for (u0, u1, v0, v1, alongx) in ((x0b, x1b, y0b, y0b + my, True), (x0b, x1b, y1b - my, y1b, True), (x0b, x0b + mx, y0b, y1b, False), (x1b - mx, x1b, y0b, y1b, False)):
            la, lb = ((u0, u1), (v0, v1)) if alongx else ((v0, v1), (u0, u1))
            npc = max(1, int(round((la[1] - la[0]) / 1.2)))
            ft = np.array([0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]) if lb[1] - lb[0] > 0.08 else np.array([0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
            for q in range(npc):
                a0, a1 = la[0] + (la[1] - la[0]) * q / npc, la[0] + (la[1] - la[0]) * (q + 1) / npc + 0.004
                aa = np.linspace(a0, a1, 9)
                bb = lb[0] - 0.004 + ft * (lb[1] - lb[0] + 0.008)
                AA, BB = np.meshgrid(aa, bb, indexing="ij")
                ZZ = zc - 0.0004 - (q % 2) * 0.001 + fz[None, :] * np.ones((9, 1)) + rng.normal(0, 0.0004, AA.shape)
                Pf = np.stack([AA, BB, ZZ], -1) if alongx else np.stack([BB, AA, ZZ], -1)
                xx, yy = Pf[..., 0], Pf[..., 1]
                g.grid(Pf, uv=np.full((9, 7, 2), (0.03, 0.25)) + rng.random(2) * 0.004, flip=alongx, wear=ceiling_soot(S, xx, yy))
    P = np.array(Ps)
    g.grid(P, uv=np.array(UVs), flip=True, wear=np.array(Ws), aux=np.array(As), col=np.array(Cs))
    g.obj("Ceiling_tin", col, M["tin"], recalc=False, sharp=0)
    # nail heads along the laps
    ii = [(1, j) for j in (1, 11, 22, 33, 43)] + [(43, j) for j in (1, 11, 22, 33, 43)] + [(i, 1) for i in (11, 22, 33)] + [(i, 43) for i in (11, 22, 33)]
    C = np.concatenate([P[:, i, j] for i, j in ii])
    C = C[gn.rng.random(len(C)) > 0.04]
    ellipsoids(gn, C + (0, 0, 0.0002), (0, 0, 1), (1, 0, 0), (0, 1, 0), 0.0022, 0.0042, 0.0042, nt=5, nph=6, wear=ceiling_soot(S, C[:, 0], C[:, 1]), aux=0.6)
    gn.obj("Ceiling_nails", col, M["tin"], recalc=True, sharp=0)
    gb = Geo(503)
    quad(gb, (S.X0 - 0.4, S.Y0 - 0.4, S.H + 0.013), (S.X1 + 0.05, S.Y0 - 0.4, S.H + 0.013), (S.X1 + 0.05, S.Y1 + 0.05, S.H + 0.013), (S.X0 - 0.4, S.Y1 + 0.05, S.H + 0.013), (0, 0, -1))
    gb.obj("Ceiling_back", col, M["soot"], recalc=False)

    # ---- the three boxed beams
    gw = Geo(504)
    rng = gw.rng
    FX = frame((0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))                # (y, z, x): grain along x
    hw, zb = S.BEAM["half_w"], S.H - S.BEAM["drop"]
    xa, xb = S.X0 + 0.03, S.X1 - 0.03

    def lengths(a, b, lo=2.6, hi=4.2):
        out, x = [], a
        while x < b - 1e-6:
            e = x + rng.uniform(lo, hi)
            if b - e < 1.2:
                e = b
            out.append((x + 0.0004, e - 0.0004))
            x = e
        return out

    def soot(x0, x1, y):
        return 0.35 + 0.6 * float(ceiling_soot(S, np.float64((x0 + x1) / 2), np.float64(y)))
    for yb in S.BEAMS_Y:
        for sgn in (-1, 1):
            for x0, x1 in lengths(xa, xb):
                ya, yc = sorted((yb + sgn * hw, yb + sgn * (hw - 0.022)))
                box(gw, FX, ya, yc, zb + rng.uniform(0, 0.001), S.H, x0, x1, 0.002, uvo=True, aux=soot(x0, x1, yb))
            for x0, x1 in lengths(xa, xb):                               # soffit stiles
                ya, yc = sorted((yb + sgn * (hw - 0.021), yb + sgn * (hw - 0.058)))
                box(gw, FX, ya, yc, zb + 0.001, zb + 0.026, x0, x1, 0.004, uvo=True, aux=soot(x0, x1, yb), wear=0.1)
        for x0, x1 in lengths(xa, xb):                                   # the recessed soffit board
            box(gw, FX, yb - hw + 0.05, yb + hw - 0.05, zb + 0.012, zb + 0.03, x0, x1, 0.001, uvo=True, aux=soot(x0, x1, yb))
        xr = xa + 0.25
        FY = frame((0, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0))
        while xr < xb - 0.2:                                             # cross rails: the soffit reads as a run of panels
            box(gw, FY, xr, xr + 0.075, zb + 0.001, zb + 0.026, yb - hw + 0.056, yb + hw - 0.056, 0.004, uvo=True, aux=soot(xr, xr, yb))
            xr += rng.uniform(1.05, 1.25)
        top = [(0, S.H), (0, S.H - 0.052), (0.004, S.H - 0.052), (0.006, S.H - 0.043), (0.012, S.H - 0.032), (0.021, S.H - 0.022), (0.027, S.H - 0.01), (0.029, S.H)]
        bot = [(0, zb + 0.03), (0, zb + 0.052), (0.005, zb + 0.054), (0.0095, zb + 0.049), (0.0105, zb + 0.041), (0.0085, zb + 0.034), (0.005, zb + 0.03)]
        for pr in (top, bot):
            moulding(gw, [(xb, yb - hw), (xa, yb - hw)], False, pr, maxlen=3.3, auxf=lambda r, p: 0.6)
            moulding(gw, [(xa, yb + hw), (xb, yb + hw)], False, pr, maxlen=3.3, auxf=lambda r, p: 0.6)
    gw.obj("Ceiling_beams", col, M["beam"], bevel=0.0015, seg=2)

    # ---- the two ceiling roses
    gr = Geo(505)
    rng = gr.rng
    for gx, gy in S.GASOLIERS:
        fr = frame((gx, gy, S.H), (1, 0, 0), (0, -1, 0), (0, 0, -1))
        prof = [(0.015, 0.0), (0.015, 0.05), (0.02, 0.056), (0.034, 0.058), (0.05, 0.052), (0.06, 0.042), (0.066, 0.03), (0.075, 0.026), (0.1, 0.024), (0.2, 0.021),
                (0.208, 0.028), (0.217, 0.022), (0.226, 0.017), (0.25, 0.016), (0.42, 0.014), (0.432, 0.022), (0.447, 0.03), (0.462, 0.03), (0.474, 0.021),
                (0.482, 0.012), (0.493, 0.008), (0.5, 0.0)]
        sw = lambda r: np.clip(1.2 - 0.3 * r, 0, 1.2)
        lathe(gr, fr, prof, seg=72, caps=False, wear=np.repeat(sw(np.array(prof)[:, 0]), 72))
        for ring_r, n, L, W, th, cu, ph0, zb0 in ((0.25, 12, 0.185, 0.043, 0.02, 0.03, 0.0, 0.014), (0.25, 12, 0.11, 0.028, 0.013, 0.012, PI / 12, 0.014),
                                                   (0.07, 8, 0.14, 0.038, 0.02, 0.024, 0.2, 0.022), (0.065, 8, 0.075, 0.022, 0.014, 0.01, 0.2 + PI / 8, 0.024)):
            for q in range(n):
                ph = ph0 + q * 2 * PI / n + rng.normal(0, 0.012)
                rad = np.array([math.cos(ph), math.sin(ph), 0.0])
                tan = np.array([-math.sin(ph), math.cos(ph), 0.0])
                k = rng.uniform(0.92, 1.08)
                leaf(gr, frame((gx + ring_r * rad[0], gy + ring_r * rad[1], S.H - zb0), tan, rad, (0, 0, -1)), L * k, W * rng.uniform(0.92, 1.08), th, cu * rng.uniform(0.6, 1.3),
                     wear=float(sw(ring_r + L / 2)))
        ph = np.arange(44) * 2 * PI / 44
        ellipsoids(gr, np.column_stack([gx + 0.2255 * np.cos(ph), gy + 0.2255 * np.sin(ph), np.full(44, S.H - 0.02)]), (0, 0, 1), (1, 0, 0), (0, 1, 0), 0.008, 0.0085, 0.0085, wear=1.0)
    gr.obj("Ceiling_roses", col, M["plasterwork"], recalc=True, sharp=50.0)


# ------------------------------------------------------------------------------------------------ columns
def build_columns(col, S, M):
    g, gl = Geo(601), Geo(602)
    rng = g.rng
    C = S.COLUMN
    for (cx, cy) in S.COLUMNS:
        fr = frame((cx, cy, 0.0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
        rot = rng.uniform(-0.06, 0.06)
        scuff = lambda z: np.clip(smooth(z, 0.45, 0.02) * 0.9, 0, 1)
        o1 = [(0.001, -0.005), (0.142, -0.005), (0.146, 0.0), (0.146, 0.1), (0.14, 0.108), (0.125, 0.112), (0.001, 0.112)]
        lathe(g, fr, o1, seg=8, rot=rot + PI / 8, aux=0.9, wear=0.12)
        o2 = [(0.001, 0.112), (0.122, 0.112), (0.122, 0.29), (0.116, 0.298), (0.001, 0.298)]
        lathe(g, fr, o2, seg=8, rot=rot + PI / 8, aux=np.repeat(scuff(np.array(o2)[:, 1]), 8), wear=0.08)
        a = np.linspace(-PI / 2, PI / 2, 7)
        r1 = [(0.001, 0.298), (0.1, 0.298)] + [(0.1 + 0.024 * math.cos(t), 0.324 + 0.024 * math.sin(t)) for t in a]
        r1 += [(0.094, 0.352), (0.094, 0.36)] + [(0.094 - 0.012 * math.sin(t) - 0.004, 0.36 + 0.03 * (t / (PI / 2))) for t in np.linspace(0, PI / 2, 5)]
        r1 += [(0.082, 0.398)] + [(0.08 + 0.013 * math.cos(t), 0.413 + 0.013 * math.sin(t)) for t in a] + [(0.079, 0.43), (0.076, 0.47), (0.0745, 0.5)]
        r1 = np.array(r1)
        lathe(g, fr, r1, seg=48, rot=rot, caps=False, aux=np.repeat(scuff(r1[:, 1]), 48), wear=0.05)
        zs = np.concatenate([[0.5, 0.53, 0.56, 0.59, 0.62, 0.66], np.linspace(0.75, 3.55, 26), [3.64, 3.68, 3.71, 3.74, 3.77]])
        rs = C["shaft_r"] * 1.06 - 0.014 * (zs - 0.5) / 3.27
        nfl = 12

        def flute(th, z):
            fl = (0.5 + 0.5 * np.cos(nfl * (th - rot))) ** 1.4 * smooth(z, 0.56, 0.64) * smooth(z, 3.73, 3.65)
            dth = np.minimum(np.abs(np.mod(th - rot + PI / nfl, PI) - 0.0), np.abs(np.mod(th - rot + PI / nfl, PI) - PI))
            return 1 - 0.1 * fl + 0.022 * np.exp(-(dth / 0.03) ** 2)
        hand = smooth(zs, 0.9, 1.1) * smooth(zs, 1.7, 1.4)
        lathe(g, fr, np.column_stack([rs, zs]), seg=96, rot=rot, mod=flute, caps=False, wear=np.repeat(hand * 0.95 + 0.04, 96), aux=np.repeat(scuff(zs), 96))
        tt = np.linspace(0, 1, 12)
        cap = [(rs[-1], 3.77), (0.068, 3.775), (0.073, 3.785), (0.068, 3.796), (0.061, 3.80)] + [(0.061 + 0.1 * t ** 2.3, 3.82 + 0.285 * t) for t in tt]
        cap += [(0.168, 4.11), (0.172, 4.118), (0.168, 4.126), (0.001, 4.126)]
        lathe(g, fr, cap, seg=48, rot=rot, caps=False)
        post(g, fr, [(4.124, 0.176, 0.176, 0.02), (4.13, 0.182, 0.182, 0.02), (4.158, 0.182, 0.182, 0.02), (4.163, 0.192, 0.192, 0.02), (4.172, 0.198, 0.198, 0.02),
                     (S.H - 0.012, 0.198, 0.198, 0.02)])
        for zb, L, W, cu, r0, ph0, kk in ((3.80, 0.2, 0.04, 0.05, 0.057, 0.0, 0.16), (3.885, 0.215, 0.05, 0.07, 0.066, PI / 8, 0.34)):
            for q in range(8):
                ph = rot + ph0 + q * PI / 4
                rad = np.array([math.cos(ph), math.sin(ph), 0.0])
                tan = np.array([-math.sin(ph), math.cos(ph), 0.0])
                al = unit(np.array([0, 0, 1.0]) + kk * rad)
                leaf(gl, frame((cx + r0 * rad[0], cy + r0 * rad[1], zb), tan, al, unit(rad - kk * np.array([0, 0, 1.0]))), L * rng.uniform(0.94, 1.06), W, 0.016,
                     cu * rng.uniform(0.75, 1.2), back=0.008, roll=rng.uniform(0.55, 0.8))
    g.obj("Columns", col, M["iron_paint"], bevel=0.0012, seg=2, angle=38.0)
    gl.obj("Column_leaves", col, M["iron_paint"], recalc=True, sharp=70.0)


# ------------------------------------------------------------------------------------------------ fireplace
_ICO = None


def lumps(g, C, size, rng, heat=0.0, **kw):
    """Angular lumps (coal, clinker): jittered icospheres, each turned at random. heat -> p2wear, hottest underneath."""
    global _ICO
    if _ICO is None:
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
        bm.verts.index_update()
        _ICO = (np.array([v.co[:] for v in bm.verts]), np.array([[v.index for v in f.verts] for f in bm.faces]))
        bm.free()
    V, F = _ICO
    C = np.asarray(C, np.float64).reshape(-1, 3)
    m = len(C)
    sc = np.broadcast_to(np.asarray(size, np.float64), (m,))[:, None, None] * rng.uniform(0.6, 1.25, (m, 1, 3))
    Vc = np.broadcast_to(V[None], (m, len(V), 3)).copy()
    for _ in range(9):                                                   # broken faces: slice each lump with random planes
        d = rng.standard_normal((m, 1, 3))
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        c = rng.uniform(0.5, 0.9, (m, 1))
        over = np.maximum((Vc * d).sum(2) - c, 0.0)
        Vc -= over[:, :, None] * d
    jit = 1 + 0.035 * np.clip(rng.standard_normal((m, len(V), 1)), -1.6, 1.6)
    Q = np.linalg.qr(rng.standard_normal((m, 3, 3)))[0]
    Q[:, :, 0] *= np.sign(np.linalg.det(Q))[:, None]
    P = np.einsum("mvj,mij->mvi", Vc * sc * jit, Q) + C[:, None, :]
    nz = np.einsum("vj,mij->mvi", V, Q)[..., 2]
    hv = np.clip(np.broadcast_to(np.asarray(heat, np.float64), (m,))[:, None] * (0.55 + 0.45 * (-nz)), 0, 1)
    lv = (F.ravel()[None] + (np.arange(m) * len(V))[:, None]).ravel()
    g.add(P.reshape(-1, 3), lv, np.full(m * len(F), 3), np.zeros((m * len(F) * 3, 2)), wear=hv.ravel(), _m=m, **kw)


def build_fireplace(col, S, M):
    Hh = S.HEARTH
    cx, yf, ow, ot, mt, mo = Hh["cx"], Hh["y_front"], Hh["open_half_w"], Hh["open_top"], Hh["mantel_top"], Hh["mantel_out"]
    FP = frame((cx, yf, 0.0), (1, 0, 0), (0, -1, 0), (0, 0, 1))                 # (a along the breast, o out into the room, z)
    FC = frame((cx, yf, 0.0), (0, -1, 0), (0, 0, 1), (1, 0, 0))                 # (o, z, a)
    FPl = frame((cx, yf, 0.0), (1, 0, 0), (0, 0, 1), (0, -1, 0))                # (a, z, o)

    def W(a, o, z):
        return np.array([cx + a, yf - o, z])
    OUT = np.array([0.0, -1.0, 0.0])

    # ---- chimney-piece: enamelled slate
    gs = Geo(701)
    rng = gs.rng
    for s in (-1, 1):
        def bx(a0, a1, o0, o1, z0, z1, ch=0.003, **kw):
            lo, hi = sorted((s * a0, s * a1))
            box(gs, FP, lo, hi, o0, o1, z0, z1, ch, **kw)
        bx(0.49, 0.735, 0, 0.085, 0.0, 0.16, 0.005, aux=0.5, wear=0.3)
        bx(0.50, 0.72, 0, 0.06, 0.16, 1.10, wear=0.25)
        bx(0.545, 0.675, 0.058, 0.069, 0.22, 1.04, 0.005, wear=0.2)
        bx(0.49, 0.735, 0, 0.078, 1.10, 1.14, 0.004, wear=0.2)
        t = np.linspace(0, 1, 16)
        sec = [(0.0, 1.386)] + list(zip(0.05 + 0.128 * (1 - t) ** 1.6 + 0.012 * np.sin(t * 2 * PI), 1.386 - 0.246 * t)) + [(0.0, 1.14)]
        lo, hi = sorted((s * 0.552, s * 0.668))
        prism(gs, FC, sec, lo, hi, wear=0.15)
        for oc, zc, r in ((0.128, 1.335, 0.04), (0.058, 1.178, 0.024)):
            for side in (0.668, 0.552):
                sg = s if side > 0.6 else -s
                lathe(gs, frame_along(W(s * side, oc, zc), (sg, 0, 0)), [(0.001, -0.002), (r, -0.002), (r, 0.004), (r * 0.8, 0.007), (r * 0.55, 0.004), (r * 0.35, 0.008), (0.001, 0.009)], seg=18)
        fr = frame_along(W(s * 0.36, 0.045, 1.18), OUT)
        lathe(gs, fr, [(0.001, -0.002), (0.052, -0.002), (0.052, 0.004), (0.046, 0.008), (0.038, 0.005), (0.03, 0.005), (0.016, 0.013), (0.001, 0.015)], seg=24, wear=0.4)
        ph = np.arange(8) * PI / 4
        cc = fr(np.column_stack([0.03 * np.cos(ph), 0.03 * np.sin(ph), np.full(8, 0.006)]))
        rd = fr(np.column_stack([np.cos(ph), np.sin(ph), np.zeros(8)])) - fr(np.zeros((1, 3)))
        ellipsoids(gs, cc, rd, np.cross(rd, OUT), OUT, 0.013, 0.007, 0.005, wear=0.4)
    box(gs, FP, -0.735, 0.735, 0, 0.045, 1.02, 1.335, 0.003, wear=0.5)
    box(gs, FP, -0.22, 0.22, 0.043, 0.058, 1.09, 1.27, 0.006, wear=0.55)
    bed = [(0, 1.33), (0.012, 1.33), (0.016, 1.338), (0.03, 1.352), (0.068, 1.376), (0.108, 1.39), (0.114, 1.4), (0, 1.4)]
    moulding(gs, [(cx + 0.74, yf), (cx + 0.74, yf - 0.045), (cx - 0.74, yf - 0.045), (cx - 0.74, yf)], False, bed, maxlen=9.0, wearf=lambda r, p: 0.3)
    box(gs, FP, -0.87, 0.87, 0, mo, mt - 0.045, mt, 0.008)
    box(gs, FP, -0.855, 0.855, 0, mo - 0.018, mt - 0.058, mt - 0.044, 0.005)
    gs.obj("Hearth_chimneypiece", col, M["slate"], bevel=0.0016, seg=2)

    # ---- the register grate: cast iron
    gi = Geo(702)
    t = np.linspace(0, PI, 26)
    outer = [(-0.5, 0.0), (-0.5, 1.02), (0.5, 1.02), (0.5, 0.0), (0.4, 0.0)] + [(0.4 * math.cos(a), 0.62 + 0.26 * math.sin(a)) for a in t] + [(-0.4, 0.0)]
    oz = np.array(outer)[:, 1]
    gi.plate(outer, [], FPl, 0.006, 0.02, aux=np.tile(smooth(oz, 0.45, 0.95) * 0.75, 2), wear=0.15)
    arch = [(0.427, z) for z in np.linspace(0.03, 0.62, 8)[:-1]] + [(0.427 * math.cos(a), 0.62 + 0.287 * math.sin(a)) for a in t] + [(-0.427, z) for z in np.linspace(0.62, 0.03, 8)[1:]]
    pipe(gi, FPl(np.column_stack([np.array(arch), np.full(len(arch), 0.02)])), 0.0075, seg=8, aux=0.3)
    pe = [(0.462, z) for z in np.arange(0.05, 0.62, 0.034)] + [(0.462 * math.cos(a), 0.62 + 0.322 * math.sin(a)) for a in np.linspace(0, PI, 38)] + [(-0.462, z) for z in np.arange(0.05, 0.62, 0.034)]
    pe = np.array(pe)
    ellipsoids(gi, FPl(np.column_stack([pe, np.full(len(pe), 0.02)])), OUT, (1, 0, 0), (0, 0, 1), 0.0055, 0.0075, 0.0075, aux=smooth(pe[:, 1], 0.4, 0.95) * 0.6)
    for sa in (-0.405, 0.405):
        fr = frame_along(W(sa, 0.02, 0.945), OUT)
        lathe(gi, fr, [(0.048, -0.002), (0.048, 0.003), (0.042, 0.006), (0.036, 0.003), (0.02, 0.003), (0.012, 0.01), (0.001, 0.011)], seg=20, aux=0.5)
        ph = np.arange(8) * PI / 4 + 0.39
        ellipsoids(gi, [W(sa + 0.027 * math.cos(p), 0.024, 0.945 + 0.027 * math.sin(p)) for p in ph], [(math.cos(p), 0, math.sin(p)) for p in ph],
                   [(-math.sin(p), 0, math.cos(p)) for p in ph], OUT, 0.012, 0.0065, 0.004, aux=0.5)
    lathe(gi, frame_along(W(0, 0.02, 0.955), OUT), [(0.03, -0.002), (0.03, 0.004), (0.022, 0.008), (0.011, 0.008), (0.011, 0.022), (0.019, 0.027), (0.019, 0.035), (0.001, 0.039)], seg=16, wear=0.2)
    box(gi, FP, -0.2, 0.2, -0.262, -0.24, 0.1, 0.84, 0.002, aux=0.85, wear=0.6)
    for a in np.linspace(-0.165, 0.165, 7):
        pipe(gi, [W(a, -0.24, z) for z in np.linspace(0.12, 0.8, 6)], 0.011, seg=8, aux=0.8, wear=0.7)
    for a in np.linspace(-0.185, 0.185, 9):
        pipe(gi, [W(a, o, 0.172) for o in (-0.238, -0.1, 0.035)], 0.0065, seg=6, wear=0.9, aux=0.3)
    aa = np.linspace(-0.215, 0.215, 13)
    for k in range(5):
        pipe(gi, [W(a, 0.035 + 0.03 * (1 - (a / 0.215) ** 2), 0.195 + 0.042 * k) for a in aa], 0.008, seg=8, wear=0.75 - 0.08 * k, aux=0.15)
    for s in (-1, 1):
        lo, hi = sorted((s * 0.205, s * 0.229))
        box(gi, FP, lo, hi, 0.02, 0.046, 0.0, 0.43, 0.003, wear=0.45)
        ellipsoids(gi, [W(s * 0.217, 0.033, 0.452)], (0, 0, 1), (1, 0, 0), (0, 1, 0), 0.02, 0.016, 0.016, nt=9, nph=12, wear=0.3)
        lo, hi = sorted((s * 0.195, s * 0.203))
        box(gi, FP, lo, hi, -0.2, 0.052, 0.004, 0.07, 0.002, aux=0.4)
    box(gi, FP, -0.2, 0.2, 0.05, 0.058, 0.004, 0.072, 0.002, wear=0.3)
    lathe(gi, frame_along(W(0, 0.058, 0.04), OUT), [(0.006, 0), (0.006, 0.012), (0.012, 0.016), (0.012, 0.022), (0.001, 0.025)], seg=12)
    th = np.arange(22) * 2 * PI / 22
    pipe(gi, [W(0.085 + 0.058 * math.cos(a), 0.12 + 0.058 * math.sin(a), 0.38) for a in th], 0.0045, seg=6, loop=True, wear=0.4)
    for da in (-0.03, 0.03):
        pipe(gi, [W(0.085 + da, 0.17, 0.38), W(0.085 + da, 0.055, 0.38), W(0.085 + da, 0.047, 0.372), W(0.085 + da, 0.046, 0.352)], 0.004, seg=6, wear=0.4)
    gi.obj("Hearth_grate", col, M["grate"], bevel=0.001, seg=2)

    # ---- the recess, the canted tiled cheeks, the hood
    gz = Geo(703)
    cen = W(0, -0.15, 0.5)
    for pts in ([W(-ow, 0.01, 0), W(-ow, -0.38, 0), W(-ow, -0.38, ot), W(-ow, 0.01, ot)], [W(ow, 0.01, 0), W(ow, -0.38, 0), W(ow, -0.38, ot), W(ow, 0.01, ot)],
                [W(-ow, -0.38, 0), W(ow, -0.38, 0), W(ow, -0.38, ot), W(-ow, -0.38, ot)], [W(-ow, 0.01, ot), W(ow, 0.01, ot), W(ow, -0.38, ot), W(-ow, -0.38, ot)],
                [W(-ow, -0.24, 0.82), W(ow, -0.24, 0.82), W(ow, -0.0, ot), W(-ow, -0.0, ot)]):
        quad(gz, *pts, cen - (pts[0] + pts[2]) / 2)
    gct = Geo(704)
    for pa, pb in (((cx - 0.20, yf + 0.24), (cx - 0.41, yf + 0.012)), ((cx + 0.41, yf + 0.012), (cx + 0.20, yf + 0.24))):
        f = Face(pa, pb)
        rect_quads(gz, f, [(-0.01, f.L + 0.01, 0.0, 0.83)], 0.0142)
        rr = [(0.004 + 0.151 * i, 0.004 + 0.151 * (i + 1), 0.045 + 0.151 * j, 0.045 + 0.151 * (j + 1)) for i in range(2) for j in range(5)]
        tile_batch(gct, f, S, 99, np.array(rr), False, gct.rng, film=0.4, colour=(1, 1, 1), uvscale=1.0 / 1.22 * 1.0, pflag=0.45, pchip=0.15)
    gz.obj("Hearth_recess", col, M["soot"], recalc=False)
    gct.obj("Hearth_cheek_tiles", col, M["cheek"], recalc=False, sharp=60.0)

    # ---- the fire: a heap of coals, the heart glowing, tongues of flame, ash
    gc = Geo(705)
    rng = gc.rng
    n = 210
    a = rng.uniform(-0.19, 0.19, n)
    o = rng.uniform(-0.225, 0.05, n)
    o = np.minimum(o, 0.02 + 0.03 * (1 - (a / 0.215) ** 2))

    def pile(a, o):
        return 0.2 + 0.15 * np.clip(1 - (a / 0.215) ** 2, 0, 1) ** 0.7 * (0.55 + 0.45 * smooth(o, 0.06, -0.14))
    zs = pile(a, o)
    z = 0.19 + (zs - 0.19) * rng.random(n) ** 0.6
    heat = np.clip(1.5 * (zs - z) / 0.1 + 0.12 - 0.5 * (a / 0.2) ** 2 + rng.normal(0, 0.12, n), 0, 1)
    lumps(gc, np.column_stack([cx + a, yf - o, z]), rng.uniform(0.017, 0.034, n), rng, heat)
    ga, go = np.meshgrid(np.linspace(-0.2, 0.2, 41), np.linspace(-0.235, 0.045, 31), indexing="ij")
    lump = vnoise(ga * 95, go * 95, 17)
    gc.grid(np.stack([cx + ga, yf - go, pile(ga, go) - 0.075 + 0.035 * lump], -1), flip=True,
            wear=np.clip(0.35 + 0.75 * (1 - lump) * (1.1 - (ga / 0.2) ** 2), 0, 1))
    # coal in the scuttle, cinders on the hearth
    sc_a, sc_o = -0.86, 0.38
    k = 34
    rr, pp = 0.095 * np.sqrt(rng.random(k)), rng.random(k) * 2 * PI
    lumps(gc, np.column_stack([cx + sc_a + rr * np.cos(pp), yf - sc_o - rr * np.sin(pp), 0.2 + 0.07 * rng.random(k) * (1 - rr / 0.11)]), rng.uniform(0.02, 0.036, k), rng, 0.0)
    k = 22
    lumps(gc, np.column_stack([cx + rng.normal(0.02, 0.17, k), yf - rng.uniform(0.07, 0.36, k), np.full(k, 0.0095)]), rng.uniform(0.004, 0.011, k), rng, 0.0)
    lumps(gc, np.column_stack([cx + sc_a + rng.normal(0.1, 0.09, 7), yf - sc_o - rng.normal(0.02, 0.1, 7), np.full(7, 0.012)]), rng.uniform(0.008, 0.016, 7), rng, 0.0)
    gc.obj("Hearth_coal", col, M["coal"], recalc=False, sharp=22.0)

    gf = Geo(706)                                                       # the flame volume: a box over the coals (the shader cuts the tongues)
    x0, x1, y0, y1, z0, z1 = cx - 0.24, cx + 0.24, yf - 0.07, yf + 0.27, 0.22, 0.62
    bx = np.array([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)])
    fq = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    gf.add(bx, fq.ravel(), np.full(6, 4), np.zeros((24, 2)))
    gf.obj("Hearth_flames", col, M["flame"], recalc=True, sharp=0).visible_shadow = False

    gh = Geo(707)
    rng = gh.rng
    ga, go = np.meshgrid(np.linspace(-0.192, 0.192, 16), np.linspace(-0.2, 0.048, 12), indexing="ij")
    gh.grid(np.stack([cx + ga, yf - go, 0.02 + 0.035 * vnoise(ga * 30, go * 30, 3) * (1 - (ga / 0.2) ** 4)], -1), flip=True, aux=(vnoise(ga * 60, go * 60, 4) > 0.62) * 0.8)
    ga, go = np.meshgrid(np.linspace(-0.34, 0.4, 30), np.linspace(0.062, 0.4, 18), indexing="ij")
    blob = np.clip(vnoise(ga * 9, go * 9, 8) * 1.5 - 0.45 - 6 * np.maximum(np.abs(ga - 0.03) - 0.26, 0) - 5 * np.maximum(go - 0.28, 0) - 3 * np.maximum(0.09 - go, 0), 0, 1)
    gh.grid(np.stack([cx + ga, yf - go, 0.0034 + 0.013 * blob], -1), flip=True, wear=0.2 * (blob < 0.1), aux=(vnoise(ga * 50, go * 50, 2) > 0.66) * 0.7)
    gh.obj("Hearth_ash", col, M["ash"], recalc=False, sharp=0)

    # ---- hearth slab
    gst = Geo(708)
    rng = gst.rng
    od = yf - Hh["floor_y"]
    for a0, a1 in ((-1.3, 0.262), (0.2645, 1.3)):
        ax = np.concatenate([[a0, a0 + 0.002, a0 + 0.009], np.linspace(a0 + 0.03, a1 - 0.03, 22), [a1 - 0.009, a1 - 0.002, a1]])
        oy = np.concatenate([[-0.46, 0.03], np.linspace(0.08, od - 0.03, 10), [od - 0.01, od - 0.0025, od - 0.0005]])
        ea = np.concatenate([[-0.03, -0.004, -0.0006], np.zeros(22), [-0.0006, -0.004, -0.03]])
        eo = np.concatenate([np.zeros(12), [-0.0006, -0.004, -0.03]])
        AA, OO = np.meshgrid(ax, oy, indexing="ij")
        Z = 0.004 + 0.0012 * (vnoise(AA * 4, OO * 4, 31) - 0.5) + np.minimum(ea[:, None], eo[None, :])
        ashy = np.clip(np.exp(-((AA / 0.5) ** 2 + ((OO - 0.12) / 0.3) ** 2)) * (0.4 + 0.6 * vnoise(AA * 6, OO * 6, 5)) + 0.2 * vnoise(AA * 2, OO * 2, 6), 0, 1)
        dark = np.clip(smooth(OO, 0.16, 0.0) * smooth(np.abs(AA), 0.75, 0.4) * 0.8 + smooth(np.hypot(AA + 0.86, OO - 0.38), 0.3, 0.1) * 0.6, 0, 1)
        gst.grid(np.stack([cx + AA, yf - OO, Z], -1), flip=True, wear=ashy, aux=dark)
    box(gst, FP, -0.5, 0.5, -0.38, 0.0, -0.03, 0.0025, 0.001, aux=0.9)
    gst.obj("Hearth_slab", col, M["stone"], recalc=False, sharp=40.0)

    # ---- fender, candlestick, match holder: brass
    gb = Geo(710)
    rng = gb.rng
    path = [(cx + 1.05, yf - 0.03), (cx + 1.05, yf - 0.72), (cx - 1.05, yf - 0.72), (cx - 1.05, yf - 0.03)]
    dents = [np.array([cx + 0.42, yf - 0.72]), np.array([cx - 1.05, yf - 0.47]), np.array([cx - 0.5, yf - 0.72])]

    def dent_amt(x, y):
        return np.max([0.014 * smooth(np.hypot(x - d[0], y - d[1]), 0.13, 0.0) for d in dents], axis=0)

    def dent(ring, N):
        ring = ring.copy()
        ring[:, :2] -= (dent_amt(ring[:, 0], ring[:, 1]) * smooth(ring[:, 2], 0.03, 0.1))[:, None] * N
        return ring
    zf = 0.0045
    base = [(-0.012, zf), (0.02, zf), (0.024, zf + 0.004), (0.024, zf + 0.012), (0.016, zf + 0.02), (0.006, zf + 0.028), (0.003, zf + 0.036), (-0.012, zf + 0.036)]
    moulding(gb, path, False, base, maxlen=9.0, step=0.06, wearf=lambda r, p: 0.1 + 0.3 * smooth(p[:, 1], zf + 0.02, zf + 0.036))
    tr = [(0.0 + 0.0095 * math.cos(a), zf + 0.147 + 0.0095 * math.sin(a)) for a in np.arange(10) * PI / 5]
    moulding(gb, path, False, tr, maxlen=9.0, step=0.04, dispf=dent, wearf=lambda r, p: smooth(p[:, 1], zf + 0.146, zf + 0.153))
    P, T, N = stations(path, False, 0.046, 0.0, 0.012)
    P = P - dent_amt(P[:, 0], P[:, 1])[:, None] * N * 0.7
    m = len(P)
    P3, T3, N3 = np.column_stack([P, np.zeros(m)]), np.column_stack([T, np.zeros(m)]), np.column_stack([N, np.zeros(m)])
    Zv = np.array([0.0, 0.0, 1.0])
    o4 = np.array([(-0.002, -0.0013), (0.002, -0.0013), (0.002, 0.0013), (-0.002, 0.0013)])
    bar = (P3[:, None, None, :] - T3[:, None, None, :] * 0.023 + T3[:, None, None, :] * o4[:, 0][None, None, :, None] + N3[:, None, None, :] * o4[:, 1][None, None, :, None]
           + Zv * np.array([zf + 0.034, zf + 0.14])[None, :, None, None])
    gb.tube(bar, wear=0.1)
    th, phi = np.arange(14) * 2 * PI / 14, np.arange(6) * PI / 3
    for zc, Rr in ((zf + 0.062, 0.0185), (zf + 0.111, 0.0185)):
        radial = T3[:, None, None, :] * np.cos(th)[None, :, None, None] + Zv * np.sin(th)[None, :, None, None]
        ring = (P3[:, None, None, :] + Zv * zc + radial * (Rr + 0.0032 * np.cos(phi)[None, None, :, None]) + N3[:, None, None, :] * (0.0032 * np.sin(phi))[None, None, :, None])
        gb.tube(ring, loop=True, wear=0.08)
    for ex, ey in (path[0], path[-1]):
        fr = frame((ex, ey + 0.012, 0.0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
        box(gb, fr, -0.011, 0.011, -0.011, 0.011, zf, zf + 0.165, 0.003, wear=0.3)
        ellipsoids(gb, [(ex, ey + 0.012, zf + 0.182)], (0, 0, 1), (1, 0, 0), (0, 1, 0), 0.019, 0.015, 0.015, nt=9, nph=12, wear=0.8)
    # on the mantel shelf: a chamber candlestick and a match holder
    fr = frame(W(0.44, 0.125, mt), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    cs = [(0.001, 0.0), (0.056, 0.0), (0.06, 0.004), (0.058, 0.009), (0.05, 0.006), (0.03, 0.005), (0.016, 0.01), (0.012, 0.03), (0.016, 0.045), (0.011, 0.06), (0.012, 0.09),
          (0.018, 0.1), (0.02, 0.105), (0.015, 0.108), (0.0125, 0.125), (0.016, 0.128), (0.016, 0.131), (0.0105, 0.131), (0.0105, 0.11), (0.001, 0.11)]
    lathe(gb, fr, cs, seg=24, caps=False, mod=lambda th, z: 1 + 0.05 * np.exp(-((th - 1.0) / 0.5) ** 2) * (z < 0.012), wear=np.repeat(smooth(np.array(cs)[:, 1], 0.02, 0.07) * 0.5, 24))
    fr = frame(W(0.19, 0.12, mt), unit((1, 0.25, 0)), unit((-0.25, 1, 0)), (0, 0, 1))
    box(gb, fr, -0.04, 0.04, -0.027, 0.027, 0.0, 0.004, 0.0015, wear=0.2)
    box(gb, fr, -0.032, 0.032, 0.018, 0.021, 0.004, 0.066, 0.001, wear=0.3)
    box(gb, fr, -0.032, 0.032, -0.021, -0.018, 0.004, 0.03, 0.001, wear=0.3)
    gb.obj("Hearth_brass", col, M["brass"], bevel=0.0007, seg=2)

    # ---- fire-irons: steel
    gir = Geo(711)
    rng = gir.rng
    b, tp = W(0.93, 0.27, 0.007), W(0.845, 0.033, 0.71)
    L = float(np.linalg.norm(tp - b))
    pk = np.array([(0.001, 0.0), (0.004, 0.003), (0.0058, 0.04), (0.0052, L - 0.13), (0.0075, L - 0.125), (0.0095, L - 0.11), (0.011, L - 0.085), (0.0135, L - 0.05), (0.011, L - 0.022),
                   (0.0145, L - 0.012), (0.0125, L), (0.001, L + 0.004)])
    lathe(gir, frame_along(b, tp - b), pk, seg=10, wear=np.repeat(smooth(pk[:, 1], L - 0.14, L - 0.1) * 0.9 + 0.08, 10), aux=np.repeat(smooth(pk[:, 1], 0.2, 0.0) * 0.8, 10))
    b, tp = W(1.0, 0.36, 0.007), W(0.94, 0.024, 0.69)
    G = unit(tp - b)
    side = unit(np.cross(G, (0, 0, 1)))
    Lt = float(np.linalg.norm(tp - b))
    for sg in (-1, 1):
        pts = [b + side * sg * 0.03, b + G * 0.25 * Lt + side * sg * 0.022, b + G * 0.85 * Lt + side * sg * 0.008, tp + side * sg * 0.004]
        pipe(gir, pts, 0.0042, seg=8, wear=0.25)
        ellipsoids(gir, [b + side * sg * 0.03 + G * 0.004], G, side, np.cross(G, side), 0.0035, 0.017, 0.017, wear=0.1, aux=0.6)
    pipe(gir, [tp + G * 0.022 + (side * math.cos(a) + G * math.sin(a)) * 0.022 for a in np.arange(14) * 2 * PI / 14], 0.0045, seg=6, loop=True, wear=0.8)
    ellipsoids(gir, [tp], np.cross(G, side), G, side, 0.008, 0.009, 0.009, wear=0.4)
    b, tp = W(0.89, 0.45, 0.006), W(0.80, 0.020, 0.63)                    # shovel: pan on the slab, the handle end leaning on the tiles (grip bedded 2 mm)
    G = unit(tp - b)
    side = unit(np.cross(G, (0, 0, 1)))
    up = np.cross(side, G)
    Ls = float(np.linalg.norm(tp - b))
    frs = frame(b, side, G, up)
    pan = [(-0.05, 0.0), (0.05, 0.0), (0.058, 0.12), (0.02, 0.15), (-0.02, 0.15), (-0.058, 0.12)]
    gir.plate(pan, [], frs, 0.0, 0.002, aux=0.6)
    for sg in (-1, 1):
        pipe(gir, [frs((sg * 0.05, 0.0, 0.004)), frs((sg * 0.058, 0.12, 0.011)), frs((sg * 0.02, 0.152, 0.008))], 0.004, seg=6, aux=0.5)
    pipe(gir, [frs((0, 0.14, 0.004)), frs((0, 0.2, 0.012)), frs((0, Ls - 0.1, 0.006)), frs((0, Ls - 0.02, 0.006))], 0.0048, seg=8, wear=0.2)
    ellipsoids(gir, [frs((0, Ls - 0.02, 0.006))], G, side, up, 0.03, 0.011, 0.011, nt=9, nph=10, wear=0.85)
    gir.obj("Hearth_irons", col, M["steel"], bevel=0.0006, seg=2)

    # ---- coal scuttle: dented copper
    gcu = Geo(712)
    rng = gcu.rng
    fr = frame(W(sc_a, sc_o, 0.0045), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    th_s = -2.2                                                            # the lip points out into the room, towards the fire
    sp = np.array([(0.001, 0.0), (0.088, 0.0), (0.097, 0.003), (0.1, 0.018), (0.094, 0.026), (0.1, 0.05), (0.112, 0.1), (0.124, 0.16), (0.134, 0.22), (0.142, 0.27), (0.147, 0.292),
                   (0.151, 0.297), (0.147, 0.3), (0.143, 0.294), (0.139, 0.27), (0.131, 0.22), (0.121, 0.16), (0.109, 0.1), (0.096, 0.05), (0.088, 0.03), (0.001, 0.03)])

    def scm(th, z):
        d1 = np.angle(np.exp(1j * (th - th_s)))
        d2 = np.angle(np.exp(1j * (th - 0.9)))
        d3 = np.angle(np.exp(1j * (th - 2.9)))
        return (1 + 0.42 * np.maximum(np.cos(d1), 0) ** 8 * smooth(z, 0.17, 0.3) - 0.09 * np.exp(-(d2 / 0.3) ** 2 - ((z - 0.13) / 0.05) ** 2)
                - 0.06 * np.exp(-(d3 / 0.25) ** 2 - ((z - 0.2) / 0.04) ** 2))
    lathe(gcu, fr, sp, seg=40, caps=False, mod=scm, wear=np.repeat(smooth(sp[:, 1], 0.25, 0.3) * 0.6 + 0.05, 40), aux=np.repeat(smooth(sp[:, 1], 0.12, 0.0) * 0.6, 40))
    pv = np.array([math.cos(th_s + PI / 2), math.sin(th_s + PI / 2), 0.0])
    hb = -np.array([math.cos(th_s), math.sin(th_s), 0.0])
    uu = unit(hb * math.cos(0.42) + np.array([0, 0, 1.0]) * math.sin(0.42))
    c0 = fr((0, 0, 0.275))
    pipe(gcu, [c0 + 0.152 * (math.cos(a) * pv + math.sin(a) * uu) for a in np.linspace(0, PI, 18)], 0.0048, seg=8, wear=0.7)
    for sg in (-1, 1):
        ellipsoids(gcu, [c0 + sg * 0.15 * pv], pv, hb, (0, 0, 1), 0.006, 0.012, 0.016, wear=0.3)
    gcu.obj("Hearth_scuttle", col, M["copper"], bevel=0.0006, seg=2)

    # ---- hearth brush
    gw = Geo(713)
    hd = unit((0.95, -0.3, 0.0))
    b0 = W(0.3, 0.56, 0.022)
    frb = frame(b0, np.cross(hd, (0, 0, 1)), (0, 0, 1), hd)
    hp = [(0.001, 0.0), (0.008, 0.002), (0.011, 0.012), (0.009, 0.03), (0.0115, 0.09), (0.0085, 0.17), (0.0075, 0.2), (0.013, 0.215), (0.014, 0.225)]
    lathe(gw, frb, hp, seg=12, caps=False, wear=np.repeat(smooth(np.array(hp)[:, 1], 0.0, 0.1) * 0.8, 12))
    box(gw, frb, -0.012, 0.012, -0.016, 0.016, 0.222, 0.34, 0.004, wear=0.3)
    gw.obj("Hearth_brush_stock", col, M["mahogany"], bevel=0.001)
    gbr = Geo(714)
    rng = gbr.rng
    m = 90
    u = rng.uniform(0.228, 0.335, m)
    w = rng.uniform(-0.013, 0.013, m)
    root = frb(np.column_stack([np.full(m, 0.012), w, u]))
    tip = frb(np.column_stack([np.full(m, 0.012) + rng.uniform(0.05, 0.068, m), w * 1.7 + rng.normal(0, 0.004, m), u + (u - 0.28) * 0.35 + rng.normal(0, 0.004, m)]))
    tip[:, 2] = np.maximum(tip[:, 2], 0.006)
    o4 = np.array([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]) * 0.0022
    ob = np.array([(0, 0, 1.0), (0, 1.0, 0), (0, 0, -1.0), (0, -1.0, 0)]) * 0.0022
    R = np.stack([root[:, None, :] + frb(ob)[None] - frb(np.zeros((1, 3))), tip[:, None, :] + (frb(ob)[None] - frb(np.zeros((1, 3)))) * 0.5], 1)
    gbr.tube(R)
    gbr.obj("Hearth_brush_bristles", col, M["bristle"], recalc=True, sharp=0)

    # ---- on the mantel shelf: spill vases, tobacco jar, a candle, a matchbox
    gce = Geo(715)
    rng = gce.rng
    vp = np.array([(0.001, 0.0), (0.03, 0.0), (0.033, 0.004), (0.026, 0.012), (0.019, 0.03), (0.027, 0.07), (0.036, 0.11), (0.03, 0.14), (0.026, 0.155), (0.035, 0.172), (0.037, 0.176),
                   (0.034, 0.174), (0.0235, 0.156), (0.027, 0.14), (0.032, 0.11), (0.001, 0.1)])
    gsp = Geo(716)
    for sa, chipped in ((-0.63, 0.0), (0.64, 1.0)):
        fr = frame(W(sa, 0.13, mt), (1, 0, 0), (0, 1, 0), (0, 0, 1))
        blue = smooth(np.abs(vp[:, 1] - 0.1), 0.035, 0.02)
        colv = np.repeat(np.where(blue[:, None] > 0.5, np.array([[0.03, 0.06, 0.3]]), np.array([[0.55, 0.52, 0.42]])), 28, axis=0)
        ax = np.zeros((len(vp), 28))
        if chipped:
            ax[8:12, 3:6] = 1.0
        lathe(gce, fr, vp, seg=28, caps=False, rot=rng.random() * 6, col=colv, aux=ax, wear=0.25 + 0.2 * rng.random())
        for q in range(6):
            d = unit((rng.normal(0, 0.16), rng.normal(0, 0.16), 1.0))
            st = fr((rng.uniform(-0.012, 0.012), rng.uniform(-0.012, 0.012), 0.105))
            ln = rng.uniform(0.15, 0.2)
            pipe(gsp, [st, st + d * ln * 0.5, st + d * ln + (rng.normal(0, 0.006), rng.normal(0, 0.006), 0)], 1.0, seg=5, rr=[0.0018, 0.0034, 0.0042], wear=[0] * 10 + [0.15 * (q % 2)] * 5,
                 col=(1, 0.95, 0.85) if q % 3 else (0.75, 0.8, 0.95))
    fr = frame(W(-0.27, 0.125, mt), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    jp = [(0.001, 0.0), (0.045, 0.0), (0.05, 0.005), (0.052, 0.05), (0.05, 0.095), (0.044, 0.104), (0.041, 0.106), (0.001, 0.106)]
    lathe(gce, fr, jp, seg=28, col=(0.2, 0.09, 0.03), wear=0.3)
    lp = [(0.047, 0.106), (0.049, 0.11), (0.045, 0.116), (0.02, 0.122), (0.012, 0.126), (0.016, 0.136), (0.014, 0.143), (0.001, 0.145)]
    lathe(gce, frame(W(-0.268, 0.126, mt), unit((1, 0, 0.03)), (0, 1, 0), unit((-0.03, 0, 1))), lp, seg=28, caps=False, col=(0.17, 0.075, 0.025), wear=0.3)
    gce.obj("Mantel_ceramics", col, M["ceramic"], bevel=0.0006, seg=2)
    fr = frame(W(0.19, 0.12, mt), unit((1, 0.25, 0)), unit((-0.25, 1, 0)), (0, 0, 1))
    box(gsp, fr, -0.028, 0.028, -0.0165, 0.0165, 0.0045, 0.041, 0.0008, col=(0.35, 0.4, 0.6), wear=0.3)
    gsp.obj("Mantel_paper", col, M["paperwhite"], recalc=True, sharp=30.0)
    gwx = Geo(717)
    rng = gwx.rng
    fr = frame(W(0.44, 0.125, mt), (1, 0, 0), (0, 1, 0), (0, 0, 1))
    lathe(gwx, fr, [(0.001, 0.108), (0.0098, 0.108), (0.0098, 0.158), (0.0085, 0.163), (0.005, 0.161), (0.001, 0.159)], seg=14,
          mod=lambda th, z: 1 + 0.12 * np.sin(th * 2 + 1) * (z > 0.15))
    for q in range(5):
        a = rng.random() * 6.28
        ellipsoids(gwx, [fr((0.0105 * math.cos(a), 0.0105 * math.sin(a), rng.uniform(0.13, 0.155)))], (0, 0, 1), (1, 0, 0), (0, 1, 0), rng.uniform(0.008, 0.02), 0.003, 0.003)
    ellipsoids(gwx, [fr((0.016, 0.004, 0.133))], (0, 0, 1), (1, 0, 0), (0, 1, 0), 0.004, 0.008, 0.006)
    gwx.obj("Mantel_candle", col, M["wax"], recalc=True)
    gwk = Geo(718)
    pipe(gwk, [fr((0, 0, 0.158)), fr((0.001, 0, 0.166)), fr((0.004, 0.001, 0.171))], 0.0009, seg=5)
    gwk.obj("Mantel_wick", col, M["soot"], recalc=True)


# ------------------------------------------------------------------------------------------------ the part
def build(col, spec):
    M = materials(spec)
    faces = perimeter(spec)
    build_floor(col, spec, M)
    build_walls(col, spec, M, faces)
    build_street_walls(col, spec, M, faces)
    build_mouldings(col, spec, M, faces)
    build_ceiling(col, spec, M)
    build_columns(col, spec, M)
    build_fireplace(col, spec, M)


# The coal fire's two lights. Fire_coal sits above the flames inside the grate, not in front of it: a 150 W lamp 0.4 m out washed the
# grate, tiles and shelf salmon. At 45 W it lights the cheeks, hood and the coal tops; the room's glow comes from the lit tiles and the opening.
LIGHTS = [("Fire_coal", (-3.6, 5.05, 0.64), 45, (1.0, 0.4, 0.1), 0.3),
          ("Fire_grate", (-3.6, 5.15, 0.52), 8, (1.0, 0.35, 0.08), 0.04)]

TEST_VIEWS = [
    ((-4.7, -4.6, 1.65), (3.2, 0.6, 1.3), 18),          # 0 the Door camera
    ((1.6, -3.8, 1.6), (-3.8, 4.6, 1.2), 20),           # 1 the Hearth camera
    ((-4.6, -3.9, 0.3), (1.6, 0.6, 0.0), 28),           # 2 a rake along the floor, door to bar
    ((-3.2, 4.25, 0.6), (-3.62, 5.1, 0.33), 28),        # 3 the fire within 1 m
    ((-2.9, 3.1, 1.2), (-3.65, 5.05, 0.8), 24),         # 4 the fireplace
    ((2.95, 5.0, 1.62), (3.4, 5.5, 1.6), 24),           # 5 green tiles, blue band and cap within 0.6 m
    ((4.7, 4.3, 3.0), (5.7, 5.3, 4.1), 24),             # 6 cornice and ceiling panels from 1 m below, north-east corner
    ((-2.3, 0.9, 3.15), (-3.0, 1.5, 4.2), 24),          # 7 a ceiling rose and the tin round it
    ((-0.95, -1.15, 0.45), (-1.5, -1.6, 0.25), 28),     # 8 column base
    ((-0.9, -1.1, 3.45), (-1.5, -1.6, 4.0), 28),        # 9 column capital
    ((-3.25, 4.35, 1.62), (-3.5, 5.0, 1.5), 35),        # 10 the mantel shelf
    ((-4.7, 1.55, 1.5), (-6.0, 1.3, 1.75), 24),         # 11 west pier: tiles, cap, paper seam
    ((1.9, 4.95, 0.42), (2.35, 5.5, 0.2), 24),          # 12 skirting, bottom tiles and floor boards within 0.6 m
    ((3.6, -3.4, 2.6), (2.2, -5.5, 3.6), 24),           # 13 south wall: paper, picture rail, bead, cornice, beam end
]
