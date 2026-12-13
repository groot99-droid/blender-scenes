"""leman2 part `cells`: three iron cell doors with frames, the plank bed and scratches, the prisoners' bench with its rail and
handcuff, and the peg board with two capes, two helmets, a belt, lantern and whistle. Everything is modelled in code (numpy
grids, bmesh, a few modifiers baked to meshes); materials are procedural (`MAT_leman2_cells_*`) or the shared library ones.
Object names start LEMAN2_Cells_. Deterministic.
"""
import math
import traceback
from contextlib import ExitStack, contextmanager

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from setkit import core, mats, metal

PRE = "LEMAN2_Cells_"
MP = "MAT_leman2_cells_"
PI = math.pi
TEST_ROOMS = ("charge", "passage", "cell")
LIGHTS = [                       # (name, position, watts, colour, radius); Moon_ follows the moon control, Lamp_ the lamp control
    ("Moon_CellShaft", (0.14, 9.42, 4.1), 300.0, (0.50, 0.64, 1.0), 0.10),            # a weak cold shaft through the high barred window; it lands on the flags and the passage door
    ("Moon_CellFlags", (0.05, 7.1, 0.35), 6.0, (0.52, 0.66, 1.0), 0.35),               # that patch of moonlit flags, bouncing a little cold light up onto bed, blanket and walls
    ("Lamp_CellDoorSpill", (0.55, 4.7, 1.7), 26.0, (1.0, 0.62, 0.30), 0.14),         # warm gaslight from the corridor, spilling in past the open door
]

TEST_VIEWS = [
    ((-4.0, 4.6, 1.6), (4.5, 5.1, 1.2), 18),                 # 0 Cells
    ((0.0, 8.2, 1.2), (0.0, 4.2, 1.4), 18),                  # 1 InCell
    ((3.6, -1.9, 1.95), (-3.5, 0.8, 1.0), 18),               # 2 BehindDesk
    ((-2.95, 4.75, 1.3), (-2.92, 5.73, 1.15), 30),          # 3 door 1 lock, wicket, number
    ((3.15, 4.7, 0.9), (3.12, 5.73, 0.7), 30),               # 4 door 3 food trap and bolt
    ((-3.35, 4.85, 1.8), (-3.42, 5.73, 1.85), 35),           # 5 hinges
    ((0.9, 4.4, 1.5), (-0.05, 5.3, 1.2), 24),                # 6 the open door from the passage
    ((0.0, 7.2, 1.35), (0.0, 8.4, 0.5), 22),                 # 7 the bed
    ((0.6, 7.75, 0.95), (0.8, 8.4, 0.45), 35),               # 8 bed close: blanket, mug
    ((-0.3, 7.3, 1.5), (-0.25, 8.7, 1.5), 30),              # 9 scratches
    ((-3.3, 2.6, 1.5), (-4.5, 2.6, 1.4), 24),                # 10 capes
    ((-3.8, 2.55, 1.8), (-4.25, 2.34, 1.7), 35),             # 11 helmet close
    ((-3.9, 2.9, 1.2), (-4.35, 2.6, 1.15), 35),              # 12 belt and lantern
    ((-3.4, -1.2, 1.1), (-4.35, -0.9, 0.9), 28),             # 13 bench rail and handcuff
    ((-3.3, 0.8, 1.2), (-4.2, -0.4, 0.45), 26),              # 14 bench seat
    ((-3.7, 1.9, 0.55), (-4.25, 1.55, 0.35), 35),            # 15 bench end bracket
    ((-1.9, 4.3, 1.5), (-3.0, 5.7, 1.2), 24),                # 16 the shut doors, wide
    ((3.1, 4.9, 1.7), (3.1, 5.7, 1.75), 30),                 # 17 door 3 number and wicket
    ((-3.9, 2.9, 1.25), (-4.38, 3.18, 1.2), 40),             # 18 cape close
    ((-0.55, 4.9, 1.8), (-0.55, 5.8, 1.75), 28),             # 19 open door, cell face
    ((-3.4, 3.0, 1.25), (-4.3, 3.2, 1.1), 40),             # 20 cape hem and edge
    ((-4.15, 0.6, 1.35), (-4.45, 3.0, 1.2), 30),             # 21 along the wall: capes against it
    ((-3.92, 2.66, 1.62), (-4.38, 2.60, 1.62), 55),          # 22 belt: buckle, holes, stitching, keeper
    ((-3.80, 3.05, 1.70), (-4.22, 2.86, 1.62), 60),          # 23 the second helmet: dent, scuffs, plate
    ((-3.80, 2.86, 1.52), (-4.28, 2.72, 1.44), 50),          # 24 the whistle and its chain
    ((-3.85, 2.55, 1.74), (-4.30, 2.16, 1.62), 55),          # 25 the first helmet from the side, peaks and band
    ((-3.95, 2.30, 1.36), (-4.28, 2.34, 1.52), 50),          # 26 the first helmet from below: peaks, band, inside
    ((-0.30, 7.78, 0.78), (-0.62, 8.15, 0.50), 55),          # 27 the mug and the boards
]

_COL = None


# --------------------------------------------------------------------------------------------------------- small maths
def sm(x, e0, e1):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def pchip(x, xs, ys):
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    h = np.diff(xs)
    d = np.diff(ys) / h
    m = np.zeros(len(xs))
    m[1:-1] = np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / (d[:-1] + d[1:] + 1e-30), 0.0)
    m[0], m[-1] = d[0], d[-1]
    x = np.asarray(x, float)
    k = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    t = np.clip((x - xs[k]) / h[k], 0, 1)
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * ys[k] + (t ** 3 - 2 * t ** 2 + t) * h[k] * m[k]
            + (-2 * t ** 3 + 3 * t ** 2) * ys[k + 1] + (t ** 3 - t ** 2) * h[k] * m[k + 1])


def spow(x, p):
    return np.sign(x) * np.abs(x) ** p


def R(seed):
    return np.random.default_rng(int(seed))


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def basis(ax):
    ax = unit(ax)
    t = np.array([1.0, 0, 0]) if abs(ax[0]) < 0.9 else np.array([0, 1.0, 0])
    u = unit(np.cross(ax, t))
    return u, np.cross(ax, u), ax


def Tm(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    return m


def catmull(pts, n=12):
    P = np.asarray(pts, float)
    if len(P) < 3:
        return P
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        for k in range(n):
            t = k / n
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1])
    return np.array(out)


def frames_along(P, n0=None):
    P = np.asarray(P, float)
    T = np.gradient(P, axis=0)
    T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    N = []
    if n0 is None or abs(np.dot(unit(n0), T[0])) > 0.95:
        n = basis(T[0])[0]
    else:
        n = unit(np.asarray(n0, float) - T[0] * np.dot(n0, T[0]))
    for t in T:
        n = n - t * np.dot(n, t)
        n = unit(n)
        N.append(n)
    N = np.array(N)
    return T, N, np.cross(T, N)


# --------------------------------------------------------------------------------------------------------- mesh accumulator
class Acc:
    def __init__(self):
        self.v, self.f, self.n = [], [], 0
        self.M = np.eye(4)

    @contextmanager
    def at(self, M):
        old = self.M
        self.M = old @ np.asarray(M, float)
        try:
            yield self
        finally:
            self.M = old

    def add(self, P, F, slot=0):
        P = np.asarray(P, float).reshape(-1, 3)
        P = P @ self.M[:3, :3].T + self.M[:3, 3]
        n = self.n
        self.v.append(P)
        self.f.extend((tuple(i + n for i in f), slot) for f in F)
        self.n += len(P)

    # ---- grids and shells
    @staticmethod
    def _gridfaces(nu, nv, cu, cv, off=0):
        F = []
        for i in range(nu if cu else nu - 1):
            i1 = (i + 1) % nu
            for j in range(nv if cv else nv - 1):
                j1 = (j + 1) % nv
                F.append((off + i * nv + j, off + i1 * nv + j, off + i1 * nv + j1, off + i * nv + j1))
        return F

    def grid(self, T, cu=False, cv=False, slot=0):
        T = np.asarray(T, float)
        nu, nv = T.shape[:2]
        self.add(T.reshape(-1, 3), self._gridfaces(nu, nv, cu, cv), slot)

    def shell(self, T, B, cu=False, cv=False, slots=(0, 1, 0)):
        """Closed thin solid between the top grid T and the bottom grid B (same shape)."""
        T, B = np.asarray(T, float), np.asarray(B, float)
        nu, nv = T.shape[:2]
        k = nu * nv
        V = np.concatenate([T.reshape(-1, 3), B.reshape(-1, 3)])
        top = self._gridfaces(nu, nv, cu, cv)
        bot = [f[::-1] for f in self._gridfaces(nu, nv, cu, cv, k)]
        n0 = self.n
        self.add(V, top, slots[0])
        self.f.extend((tuple(i + n0 for i in f), slots[1]) for f in bot)
        side = []
        if not cu:
            for j in range(nv - 1):
                side.append((j, j + 1, k + j + 1, k + j))
                a, b = (nu - 1) * nv + j, (nu - 1) * nv + j + 1
                side.append((b, a, k + a, k + b))
        if not cv:
            for i in range(nu - 1):
                a, b = i * nv, (i + 1) * nv
                side.append((b, a, k + a, k + b))
                a, b = i * nv + nv - 1, (i + 1) * nv + nv - 1
                side.append((a, b, k + b, k + a))
        self.f.extend((tuple(i + n0 for i in f), slots[2]) for f in side)

    def tube(self, Rg, caps=True, slot=0):
        Rg = np.asarray(Rg, float)
        m, n = Rg.shape[:2]
        V = [Rg.reshape(-1, 3)]
        F = self._gridfaces(m, n, False, True)
        if caps:
            c0 = Rg[0].mean(0)
            c1 = Rg[-1].mean(0)
            V.append(np.array([c0, c1]))
            ia, ib = m * n, m * n + 1
            for j in range(n):
                F.append((ia, (j + 1) % n, j))
                F.append((ib, (m - 1) * n + j, (m - 1) * n + (j + 1) % n))
        self.add(np.concatenate(V), F, slot)

    def lathe(self, p0, axis, prof, seg=14, phase=0.0, slot=0, wob=None, closed=False):
        u, v, ax = basis(axis)
        p0 = np.asarray(p0, float)
        ph = phase + np.arange(seg) * 2 * PI / seg
        cs, sn = np.cos(ph), np.sin(ph)
        P, idx, base = [], [], 0
        for r, h in prof:
            if r < 1e-7:
                P.append(p0 + ax * h)
                idx.append([base])
                base += 1
            else:
                rr = np.full(seg, float(r))
                if wob is not None:
                    rr = rr + wob(ph, h)
                P.extend(p0 + ax * h + rr[:, None] * (cs[:, None] * u + sn[:, None] * v))
                idx.append(list(range(base, base + seg)))
                base += seg
        pairs = list(zip(range(len(prof) - 1), range(1, len(prof))))
        if closed:
            pairs.append((len(prof) - 1, 0))
        F = []
        for a, b in pairs:
            A, B = idx[a], idx[b]
            if len(A) == 1 and len(B) == 1:
                continue
            for j in range(seg):
                j1 = (j + 1) % seg
                if len(A) == 1:
                    F.append((A[0], B[j], B[j1]))
                elif len(B) == 1:
                    F.append((A[j], A[j1], B[0]))
                else:
                    F.append((A[j], A[j1], B[j1], B[j]))
        self.add(np.array(P), F, slot)

    def rod(self, p0, p1, r, seg=8, r1=None, slot=0):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = np.linalg.norm(p1 - p0)
        r1 = r if r1 is None else r1
        self.lathe(p0, p1 - p0, [(0, 0), (r, 0), (r1, L), (0, L)], seg, slot=slot)

    def sweep(self, path, rad, seg=8, caps=True, ell=1.0, slot=0, n0=None, phase=0.0):
        P = np.asarray(path, float)
        n = len(P)
        rad = np.broadcast_to(np.asarray(rad, float), (n,))
        T, N, B = frames_along(P, n0)
        ph = phase + np.arange(seg) * 2 * PI / seg
        Rg = P[:, None, :] + rad[:, None, None] * (np.cos(ph)[None, :, None] * N[:, None, :] + ell * np.sin(ph)[None, :, None] * B[:, None, :])
        self.tube(Rg, caps, slot)

    def ball(self, c, r, seg=10, slot=0, sq=1.0):
        ang = np.linspace(0, PI, 7)
        prof = [(r * math.sin(a), -r * sq * math.cos(a)) for a in ang]
        self.lathe(np.asarray(c, float), (0, 0, 1), prof, seg, slot=slot)

    def torus(self, c, axis, R_, r, seg=24, rseg=8, slot=0, arc=2 * PI, a0=0.0, ell=1.0):
        u, v, ax = basis(axis)
        n = seg + 1 if arc < 2 * PI - 1e-6 else seg
        th = a0 + np.arange(n) * arc / (seg if arc < 2 * PI - 1e-6 else n)
        path = np.asarray(c, float) + R_ * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)
        if arc >= 2 * PI - 1e-6:
            path = np.vstack([path, path[:1]])
            T, N, B = frames_along(path)
            ph = np.arange(rseg) * 2 * PI / rseg
            Nn = np.cross(u * 0 + ax, np.gradient(path, axis=0))
            radial = path - np.asarray(c, float)
            radial = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
            Rg = path[:-1, None, :] + r * (np.cos(ph)[None, :, None] * radial[:-1, None, :] + ell * np.sin(ph)[None, :, None] * ax[None, None, :])
            self.tube_closed(Rg, slot)
        else:
            radial = path - np.asarray(c, float)
            radial = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
            ph = np.arange(rseg) * 2 * PI / rseg
            Rg = path[:, None, :] + r * (np.cos(ph)[None, :, None] * radial[:, None, :] + ell * np.sin(ph)[None, :, None] * ax[None, None, :])
            self.tube(Rg, True, slot)

    def tube_closed(self, Rg, slot=0):
        m, n = Rg.shape[:2]
        self.add(Rg.reshape(-1, 3), self._gridfaces(m, n, True, True), slot)

    def mesh(self, V, F, slot=0):
        self.add(np.asarray(V, float), F, slot)

    def import_mesh(self, me, slot=0):
        V = np.array([tuple(v.co) for v in me.vertices]).reshape(-1, 3)
        F = [tuple(p.vertices) for p in me.polygons]
        self.add(V, F, slot)

    def rbox(self, x0, x1, y0, y1, z0, z1, r=0.003, seg=2, slot=0):
        V, F = rbox_data(x0, x1, y0, y1, z0, z1, r, seg)
        self.add(V, F, slot)

    def hull(self, pts, r=0.004, slot=0):
        bm = bmesh.new()
        vs = [bm.verts.new(tuple(p)) for p in pts]
        bmesh.ops.convex_hull(bm, input=vs)
        for v in list(bm.verts):
            if not v.link_faces:
                bm.verts.remove(v)
        if r > 0:
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=r, offset_type="OFFSET", segments=2, profile=0.5, affect="EDGES")
        bm.verts.index_update()
        V = [tuple(v.co) for v in bm.verts]
        F = [tuple(v.index for v in f.verts) for f in bm.faces]
        bm.free()
        self.add(V, F, slot)

    def prism(self, poly, origin, eu, ev, ew, length, r=0.0015, slot=0):
        bm = bmesh.new()
        o = np.asarray(origin, float)
        eu, ev, ew = np.asarray(eu, float), np.asarray(ev, float), np.asarray(ew, float)
        vs = [bm.verts.new(tuple(o + eu * u + ev * v)) for u, v in poly]
        fc = bm.faces.new(vs)
        ret = bmesh.ops.extrude_face_region(bm, geom=[fc])
        nv = [e for e in ret["geom"] if isinstance(e, bmesh.types.BMVert)]
        bmesh.ops.translate(bm, vec=tuple(ew * length), verts=nv)
        if r > 0:
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=r, offset_type="OFFSET", segments=1, profile=0.5, affect="EDGES")
        bm.verts.index_update()
        V = [tuple(v.co) for v in bm.verts]
        F = [tuple(v.index for v in f.verts) for f in bm.faces]
        bm.free()
        self.add(V, F, slot)

    def finish(self, col, name, mlist, uv=None, smooth=40.0, recalc=True):
        if not self.n:
            return None
        V = np.concatenate(self.v)
        bm = bmesh.new()
        verts = [bm.verts.new(tuple(p)) for p in V]
        bm.verts.ensure_lookup_table()
        for f, slot in self.f:
            if len(set(f)) < len(f):
                continue
            try:
                fc = bm.faces.new([verts[i] for i in f])
                fc.material_index = slot
            except ValueError:
                pass
        if recalc:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        ang = math.radians(smooth)
        for fc in bm.faces:
            fc.smooth = True
        for e in bm.edges:
            if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > ang:
                e.smooth = False
        if uv is not None:
            lay = bm.loops.layers.uv.new("h2uv")
            ua, va = unit(uv[0]), unit(uv[1])
            for fc in bm.faces:
                for lp in fc.loops:
                    co = np.array(lp.vert.co)
                    lp[lay].uv = (float(co @ ua), float(co @ va))
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        for m in mlist:
            me.materials.append(m)
        return core.link(col, name, me)


def rbox_data(x0, x1, y0, y1, z0, z1, r=0.003, seg=2):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = ((x0 + x1) / 2 + v.co.x * (x1 - x0), (y0 + y1) / 2 + v.co.y * (y1 - y0), (z0 + z1) / 2 + v.co.z * (z1 - z0))
    r = min(r, 0.45 * min(x1 - x0, y1 - y0, z1 - z0))
    if r > 1e-5:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=r, offset_type="OFFSET", segments=seg, profile=0.5, affect="EDGES")
    bm.verts.index_update()
    V = [tuple(v.co) for v in bm.verts]
    F = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    return V, F


def box_mesh(name, x0, x1, y0, y1, z0, z1):
    V, F = rbox_data(x0, x1, y0, y1, z0, z1, 0.0)
    me = bpy.data.meshes.new(name)
    me.from_pydata(V, [], F)
    me.update()
    return me


def modded(me, mods, extra=()):
    """Bake a mesh through modifiers (boolean cuts, bevels) and return the new mesh."""
    ob = bpy.data.objects.new("tmp_mod", me)
    _COL.objects.link(ob)
    objs = [ob]
    for kind, kw in mods:
        m = ob.modifiers.new(kind, kind)
        for k, v in kw.items():
            setattr(m, k, v)
    for o in extra:
        _COL.objects.link(o)
        objs.append(o)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    out = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    for o in objs:
        _COL.objects.unlink(o)
        bpy.data.objects.remove(o)
    return out


def text_mesh(txt, size, ext, bevel=0.0, offset=0.0):
    cu = bpy.data.curves.new("tmp_txt", "FONT")
    cu.body = txt
    cu.size = size
    cu.extrude = ext
    cu.bevel_depth = bevel
    cu.offset = offset
    cu.align_x = "CENTER"
    cu.align_y = "CENTER"
    cu.resolution_u = 3
    ob = bpy.data.objects.new("tmp_txt", cu)
    _COL.objects.link(ob)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    _COL.objects.unlink(ob)
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    return me


def set_vattr(ob, name, vals):
    """A per-vertex float attribute that materials read with an Attribute node (vertex order = accumulator order)."""
    if ob is None:
        return
    me = ob.data
    v = np.asarray(vals, float).reshape(-1)
    if len(v) != len(me.vertices):
        raise ValueError(f"vattr {name}: {len(v)} values for {len(me.vertices)} vertices")
    a = me.attributes.new(name, "FLOAT", "POINT")
    a.data.foreach_set("value", v.astype(np.float32))


def vattr_from(ob, name, fn):
    me = ob.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    set_vattr(ob, name, fn(co.reshape(-1, 3)))


def snoise(rng, n, k=8):
    """Smooth zero-mean unit-ish noise of length n (a moving average of white noise)."""
    k = max(1, int(k))
    w = rng.normal(0, 1, n + 2 * k)
    out = np.convolve(w, np.ones(k) / k, "same")[k:k + n]
    return out / max(out.std(), 1e-6)


def oval_link(acc, c, a_ax, b_ax, L, W, wire, seg=12, rseg=5):
    """One closed oval chain link centred on c, long axis a_ax, short axis b_ax, bar radius `wire`."""
    a_ax, b_ax = unit(a_ax), unit(b_ax)
    th = np.arange(seg) * 2 * PI / seg
    c = np.asarray(c, float)
    path = c + (L / 2) * np.cos(th)[:, None] * a_ax + (W / 2) * np.sin(th)[:, None] * b_ax
    rad = np.cos(th)[:, None] * a_ax / (L / 2) + np.sin(th)[:, None] * b_ax / (W / 2)
    rad = rad / np.linalg.norm(rad, axis=1, keepdims=True)
    nrm = np.cross(a_ax, b_ax)
    ph = np.arange(rseg) * 2 * PI / rseg
    Rg = path[:, None, :] + wire * (np.cos(ph)[None, :, None] * rad[:, None, :] + np.sin(ph)[None, :, None] * nrm[None, None, :])
    acc.tube_closed(Rg)


def chain_path(acc, P, link, wire):
    """Interlocked oval links laid along the polyline P (coarse: 60 faces a link)."""
    P = np.asarray(P, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(s[-1] / (link * 0.78)))
    ss = np.linspace(0, s[-1], n + 1)
    C = np.stack([np.interp(ss, s, P[:, i]) for i in range(3)], -1)
    for k in range(n + 1):
        ka, kb = max(k - 1, 0), min(k + 1, n)
        T = C[kb] - C[ka]
        if np.linalg.norm(T) < 1e-9:
            continue
        u, v, _ = basis(T)
        oval_link(acc, C[k], T, u if k % 2 == 0 else v, link, link * 0.62, wire)
    return C


# --------------------------------------------------------------------------------------------------------- planks and rails
def plank(acc, p0, p1, w, t, r=0.005, up=(0, 0, 1), w1=None, hollows=(), cup=0.0, bow=0.0, seed=0, ktop=10, step=0.05,
          slot=0, endr=0.004, jit=0.0003, kc=4):
    """A worn plank/bar: rounded section swept along p0..p1 (centre line), width w across, thickness t along `up`.
    hollows: (s, b, depth, sigma_s, sigma_b) dips in the top face. Ends are rounded by inset rings."""
    rng = R(seed)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    a = (p1 - p0) / L
    up = np.asarray(up, float)
    up = unit(up - a * np.dot(up, a))
    ac = np.cross(up, a)
    w1 = w if w1 is None else w1

    def ring(wd, td, rr):
        hw, ht = wd / 2, td / 2
        rr = min(rr, hw * 0.9, ht * 0.9)
        pts = []
        for k in range(ktop + 1):
            pts.append((hw - rr - (wd - 2 * rr) * k / ktop, ht))
        for j in range(1, kc + 1):
            an = PI / 2 + (PI / 2) * j / kc
            pts.append((-(hw - rr) + rr * math.cos(an), ht - rr + rr * math.sin(an)))
        for j in range(0, kc + 1):
            an = PI + (PI / 2) * j / kc
            pts.append((-(hw - rr) + rr * math.cos(an), -(ht - rr) + rr * math.sin(an)))
        for k in range(1, 5):
            pts.append((-(hw - rr) + (wd - 2 * rr) * k / 5.0, -ht))
        for j in range(0, kc + 1):
            an = 1.5 * PI + (PI / 2) * j / kc
            pts.append((hw - rr + rr * math.cos(an), -(ht - rr) + rr * math.sin(an)))
        for j in range(0, kc):
            an = (PI / 2) * j / kc
            pts.append((hw - rr + rr * math.cos(an), ht - rr + rr * math.sin(an)))
        return np.array(pts)

    ss = [0.0, endr * 0.9]
    n = max(2, int((L - 2 * endr) / step))
    ss += list(endr + (L - 2 * endr) * np.arange(1, n) / n)
    ss += [L - endr * 0.9, L]
    rings = []
    for s in ss:
        shr = endr * (1.0 - min(s, L - s) / (endr * 0.9)) if min(s, L - s) < endr * 0.9 else 0.0
        wd = w + (w1 - w) * s / L
        bc = ring(wd - 2 * shr, t - 2 * shr, r)
        b, c = bc[:, 0].copy(), bc[:, 1].copy()
        hw = wd / 2
        c += cup * (b / hw) ** 2 + bow * math.sin(PI * s / L)
        for (hs, hb, dp, sgs, sgb) in hollows:
            g = dp * np.exp(-((s - hs) / sgs) ** 2 - ((b - hb) / sgb) ** 2)
            c -= g * sm(c, -t * 0.1, t * 0.4)
        b += rng.normal(0, jit, len(b))
        c += rng.normal(0, jit, len(c))
        rings.append(p0[None, :] + a[None, :] * s + ac[None, :] * b[:, None] + up[None, :] * c[:, None])
    acc.tube(np.array(rings), True, slot)


def bolt_head(acc, p, n, r=0.012, h=0.008, seg=10, rng=None, slot=0):
    """A round (cheese or snap) head standing on a surface at p, pointing along n."""
    rr = 1.0 if rng is None else 1 + rng.normal(0, 0.05)
    prof = [(0, 0), (r * rr, 0), (r * rr, h * 0.25), (r * 0.82 * rr, h * 0.7), (r * 0.5 * rr, h * 0.95), (0, h)]
    acc.lathe(p, n, prof, seg, phase=0 if rng is None else rng.uniform(0, 6))


# --------------------------------------------------------------------------------------------------------- materials
class NB:
    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        try:
            self.m.use_nodes = True
        except Exception:
            pass
        self.nt = self.m.node_tree
        self.nt.nodes.clear()
        self.out = self.nt.nodes.new("ShaderNodeOutputMaterial")
        self.b = self.nt.nodes.new("ShaderNodeBsdfPrincipled")
        self.nt.links.new(self.b.outputs[0], self.out.inputs[0])

    def n(self, kind, **kw):
        nd = self.nt.nodes.new(kind)
        for k, v in kw.items():
            setattr(nd, k, v)
        return nd

    def put(self, sock, v):
        if isinstance(v, (int, float)):
            sock.default_value = v
        elif isinstance(v, (tuple, list)):
            try:
                ln = len(sock.default_value)
            except TypeError:
                ln = 0
            vv = tuple(v) + ((1.0,) if len(v) == 3 and ln == 4 else ())
            sock.default_value = vv
        else:
            self.nt.links.new(v, sock)

    def noise(self, vec, scale, detail=3.0, rough=0.55, distort=0.0):
        nd = self.n("ShaderNodeTexNoise")
        self.nt.links.new(vec, nd.inputs["Vector"])
        nd.inputs["Scale"].default_value = scale
        nd.inputs["Detail"].default_value = detail
        nd.inputs["Roughness"].default_value = rough
        if distort:
            nd.inputs["Distortion"].default_value = distort
        return nd.outputs["Fac"]

    def rng_(self, v, a, b, lo=0.0, hi=1.0):
        nd = self.n("ShaderNodeMapRange")
        nd.clamp = True
        self.put(nd.inputs["Value"], v)
        self.put(nd.inputs["From Min"], a)
        self.put(nd.inputs["From Max"], b)
        self.put(nd.inputs["To Min"], lo)
        self.put(nd.inputs["To Max"], hi)
        return nd.outputs["Result"]

    def math(self, op, a, b=0.0, clamp=False):
        nd = self.n("ShaderNodeMath")
        nd.operation = op
        nd.use_clamp = clamp
        self.put(nd.inputs[0], a)
        self.put(nd.inputs[1], b)
        return nd.outputs[0]

    def mix(self, f, a, b):
        nd = self.n("ShaderNodeMix")
        nd.data_type = "RGBA"
        self.put(nd.inputs[0], f)
        self.put(nd.inputs[6], a)
        self.put(nd.inputs[7], b)
        return nd.outputs[2]

    def mulc(self, a, b):
        nd = self.n("ShaderNodeMix")
        nd.data_type = "RGBA"
        nd.blend_type = "MULTIPLY"
        self.put(nd.inputs[0], 1.0)
        self.put(nd.inputs[6], a)
        self.put(nd.inputs[7], b)
        return nd.outputs[2]

    def mapping(self, vec, scale=(1, 1, 1), loc=(0, 0, 0)):
        nd = self.n("ShaderNodeMapping")
        nd.vector_type = "POINT"
        self.nt.links.new(vec, nd.inputs["Vector"])
        nd.inputs["Scale"].default_value = scale
        nd.inputs["Location"].default_value = loc
        return nd.outputs["Vector"]

    def vadd(self, a, b):
        nd = self.n("ShaderNodeVectorMath")
        nd.operation = "ADD"
        self.nt.links.new(a, nd.inputs[0])
        self.put(nd.inputs[1], b)
        return nd.outputs["Vector"]

    def dot(self, a, b):
        nd = self.n("ShaderNodeVectorMath")
        nd.operation = "DOT_PRODUCT"
        self.nt.links.new(a, nd.inputs[0])
        self.nt.links.new(b, nd.inputs[1])
        return nd.outputs["Value"]

    def bevel(self, radius):
        nd = self.n("ShaderNodeBevel")
        nd.samples = 6
        nd.inputs["Radius"].default_value = radius
        return nd.outputs["Normal"]

    def bump(self, height, strength, dist, normal=None):
        nd = self.n("ShaderNodeBump")
        self.put(nd.inputs["Height"], height)
        nd.inputs["Strength"].default_value = strength
        nd.inputs["Distance"].default_value = dist
        if normal is not None:
            self.nt.links.new(normal, nd.inputs["Normal"])
        return nd.outputs["Normal"]

    def objpos(self, jitter=True):
        oc = self.n("ShaderNodeTexCoord").outputs["Object"]
        if not jitter:
            return oc
        rnd = self.n("ShaderNodeObjectInfo").outputs["Random"]
        cx = self.n("ShaderNodeCombineXYZ")
        self.nt.links.new(self.math("MULTIPLY", rnd, 41.0), cx.inputs[0])
        self.nt.links.new(self.math("MULTIPLY", rnd, 73.0), cx.inputs[1])
        self.nt.links.new(self.math("MULTIPLY", rnd, 29.0), cx.inputs[2])
        return self.vadd(oc, cx.outputs[0])

    def setp(self, name, v):
        try:
            self.put(self.b.inputs[name], v)
        except KeyError:
            pass


def _mat(name, build):
    full = MP + name
    m = bpy.data.materials.get(full)
    if m is None:
        nb = NB(full)
        build(nb)
        m = nb.m
    return m


def _edge_wear(nb, radius=0.0018, lo=0.995, hi=0.93):
    bn = nb.bevel(radius)
    gn = nb.n("ShaderNodeNewGeometry").outputs["Normal"]
    return nb.rng_(nb.dot(bn, gn), lo, hi), bn


def m_paint():
    def b(nb):
        pos = nb.objpos()
        big = nb.noise(pos, 2.5, 3, 0.55)
        mid = nb.noise(pos, 12, 4, 0.6)
        fine = nb.noise(pos, 70, 3, 0.6)
        dent = nb.noise(pos, 26, 2, 0.5)
        edge, bn = _edge_wear(nb, 0.004, 0.9995, 0.965)
        zc = nb.n("ShaderNodeSeparateXYZ")
        nb.nt.links.new(nb.n("ShaderNodeTexCoord").outputs["Object"], zc.inputs[0])
        patch = nb.math("MULTIPLY", nb.rng_(mid, 0.57, 0.72), nb.math("ADD", 0.35, nb.math("MULTIPLY", nb.rng_(big, 0.4, 0.6), 0.65)))
        kick = nb.math("MULTIPLY", nb.rng_(zc.outputs[2], 0.0, 0.5, 0.32, 0.0), nb.rng_(mid, 0.38, 0.7))
        wear = nb.math("ADD", nb.math("ADD", nb.math("ADD", nb.math("MULTIPLY", edge, 2.2), patch), kick), nb.math("MULTIPLY", nb.rng_(fine, 0.66, 0.8), 0.32), True)
        chip = nb.rng_(wear, 0.46, 0.54)
        bare = nb.rng_(wear, 0.84, 0.96)
        st = nb.noise(nb.mapping(pos, (16, 16, 2.0)), 1.0, 4, 0.6)
        streak = nb.math("MULTIPLY", nb.rng_(st, 0.52, 0.72), 0.55)
        grime = nb.rng_(zc.outputs[2], 0.0, 1.4, 0.55, 0.0)
        paint = nb.mix(nb.rng_(big, 0.35, 0.65), (0.075, 0.087, 0.08), (0.125, 0.135, 0.12))
        paint = nb.mix(grime, paint, (0.022, 0.022, 0.019))
        paint = nb.mix(nb.math("MULTIPLY", nb.rng_(nb.noise(nb.mapping(pos, (7, 7, 3.0)), 1.0, 3, 0.6), 0.5, 0.75), 0.6), paint, (0.018, 0.016, 0.013))
        rust = nb.mix(nb.rng_(fine, 0.3, 0.7), (0.07, 0.027, 0.014), (0.26, 0.10, 0.038))
        col = nb.mix(chip, paint, rust)
        col = nb.mix(nb.math("MULTIPLY", streak, nb.math("SUBTRACT", 1.0, chip)), col, (0.17, 0.065, 0.028))
        col = nb.mix(bare, col, (0.16, 0.15, 0.14))
        nb.setp("Base Color", col)
        nb.setp("Roughness", nb.mix(chip, 0.5, 0.78) if False else nb.math("ADD", nb.math("MULTIPLY", chip, 0.28), 0.5))
        nb.setp("Metallic", nb.math("ADD", nb.math("MULTIPLY", bare, 0.9), nb.math("MULTIPLY", chip, 0.12), True))
        h = nb.math("ADD", nb.math("MULTIPLY", nb.rng_(dent, 0.4, 0.65), 0.55), nb.math("MULTIPLY", fine, 0.45))
        nb.setp("Normal", nb.bump(h, 0.35, 0.0016, bn))
    return _mat("paint", b)


def m_digit():
    def b(nb):
        pos = nb.objpos()
        fine = nb.noise(pos, 140, 3, 0.6)
        mid = nb.noise(pos, 30, 3, 0.6)
        edge, bn = _edge_wear(nb, 0.0006, 0.999, 0.97)
        gone = nb.math("ADD", nb.rng_(mid, 0.55, 0.72), nb.math("MULTIPLY", nb.rng_(fine, 0.6, 0.74), 0.6), True)
        nb.setp("Base Color", nb.mix(nb.rng_(mid, 0.3, 0.7), (0.52, 0.5, 0.43), (0.36, 0.34, 0.28)))
        nb.setp("Roughness", 0.8)
        nb.setp("Alpha", nb.math("SUBTRACT", 1.0, nb.math("MULTIPLY", gone, 0.92), True))
        try:
            nb.m.blend_method = "HASHED"
        except Exception:
            pass
    return _mat("digit", b)


def m_scratch():
    """The floor of a scratched stroke: the pale plaster and brick laid bare under the paint."""
    def b(nb):
        pos = nb.objpos()
        mid = nb.noise(pos, 160, 3, 0.6)
        fine = nb.noise(pos, 600, 2, 0.6)
        nb.setp("Base Color", nb.mix(nb.rng_(mid, 0.35, 0.65), (0.03, 0.024, 0.018), (0.10, 0.082, 0.06)))
        nb.setp("Roughness", 0.97)
        nb.setp("Normal", nb.bump(fine, 0.4, 0.0004))
    return _mat("scratch", b)


def m_scratchlip():
    """Chipped lips of a scratch: pale flakes of limewash and plaster."""
    def b(nb):
        pos = nb.objpos()
        mid = nb.noise(pos, 220, 3, 0.6)
        nb.setp("Base Color", nb.mix(nb.rng_(mid, 0.35, 0.65), (0.52, 0.5, 0.44), (0.78, 0.76, 0.69)))
        nb.setp("Roughness", 0.95)
    return _mat("scratchlip", b)


def m_brass():
    def b(nb):
        pos = nb.objpos()
        big = nb.noise(pos, 9, 4, 0.6)
        fine = nb.noise(pos, 160, 3, 0.55)
        edge, bn = _edge_wear(nb, 0.0012, 0.997, 0.94)
        tarn = nb.math("ADD", nb.rng_(big, 0.42, 0.66), nb.math("MULTIPLY", nb.rng_(fine, 0.5, 0.75), 0.25), True)
        col = nb.mix(tarn, (0.62, 0.43, 0.17), (0.13, 0.085, 0.04))
        col = nb.mix(nb.math("MULTIPLY", edge, 0.8), col, (0.78, 0.6, 0.28))
        nb.setp("Base Color", col)
        nb.setp("Metallic", 1.0)
        nb.setp("Roughness", nb.math("ADD", nb.math("MULTIPLY", tarn, 0.3), 0.22))
        nb.setp("Normal", nb.bump(nb.math("ADD", nb.math("MULTIPLY", fine, 0.7), nb.math("MULTIPLY", big, 0.3)), 0.15, 0.001, bn))
    return _mat("brass", b)


def m_tin():
    def b(nb):
        pos = nb.objpos()
        big = nb.noise(pos, 8, 4, 0.6)
        fine = nb.noise(pos, 220, 3, 0.55)
        spots = nb.rng_(nb.noise(pos, 38, 3, 0.6), 0.66, 0.78)
        edge, bn = _edge_wear(nb, 0.0012, 0.997, 0.95)
        col = nb.mix(nb.rng_(big, 0.35, 0.7), (0.34, 0.34, 0.33), (0.18, 0.18, 0.18))
        col = nb.mix(spots, col, (0.17, 0.075, 0.035))
        col = nb.mix(nb.math("MULTIPLY", edge, 0.6), col, (0.55, 0.55, 0.53))
        nb.setp("Base Color", col)
        nb.setp("Metallic", nb.math("SUBTRACT", 1.0, nb.math("MULTIPLY", spots, 0.85)))
        nb.setp("Roughness", nb.math("ADD", nb.math("MULTIPLY", nb.rng_(big, 0.3, 0.7), 0.25), 0.28))
        nb.setp("Normal", nb.bump(nb.math("ADD", nb.math("MULTIPLY", fine, 0.5), nb.math("MULTIPLY", big, 0.5)), 0.18, 0.0012, bn))
    return _mat("tin", b)


def m_japan():
    def b(nb):
        pos = nb.objpos()
        big = nb.noise(pos, 10, 4, 0.6)
        fine = nb.noise(pos, 80, 3, 0.6)
        edge, bn = _edge_wear(nb, 0.0012, 0.997, 0.94)
        chip = nb.math("ADD", nb.math("MULTIPLY", edge, 1.4), nb.rng_(fine, 0.7, 0.8), True)
        col = nb.mix(nb.rng_(chip, 0.45, 0.55), (0.012, 0.011, 0.01), (0.2, 0.085, 0.035))
        nb.setp("Base Color", col)
        nb.setp("Roughness", nb.math("ADD", nb.math("MULTIPLY", nb.rng_(chip, 0.45, 0.55), 0.4), 0.28))
        nb.setp("Metallic", nb.math("MULTIPLY", nb.rng_(chip, 0.45, 0.55), 0.5))
        nb.setp("Normal", nb.bump(nb.math("ADD", nb.math("MULTIPLY", fine, 0.5), nb.math("MULTIPLY", big, 0.5)), 0.12, 0.001, bn))
    return _mat("japan", b)


def m_leather():
    def b(nb):
        pos = nb.objpos()
        big = nb.noise(pos, 14, 4, 0.6)
        fine = nb.noise(pos, 250, 3, 0.6)
        edge, bn = _edge_wear(nb, 0.0008, 0.998, 0.95)
        col = nb.mix(nb.rng_(big, 0.3, 0.7), (0.014, 0.011, 0.009), (0.045, 0.03, 0.02))
        col = nb.mix(nb.math("MULTIPLY", edge, 0.7), col, (0.12, 0.085, 0.05))
        nb.setp("Base Color", col)
        nb.setp("Roughness", nb.math("ADD", nb.math("MULTIPLY", nb.rng_(big, 0.3, 0.7), 0.3), 0.35))
        nb.setp("Normal", nb.bump(nb.math("ADD", nb.math("MULTIPLY", fine, 0.6), nb.math("MULTIPLY", big, 0.4)), 0.35, 0.0012, bn))
    return _mat("leather", b)


def m_cork():
    def b(nb):
        pos = nb.objpos()
        fine = nb.noise(pos, 300, 3, 0.7)
        big = nb.noise(pos, 20, 3, 0.6)
        nb.setp("Base Color", nb.mix(nb.rng_(fine, 0.35, 0.7), (0.30, 0.19, 0.10), (0.5, 0.36, 0.2)))
        nb.setp("Roughness", 0.9)
        nb.setp("Normal", nb.bump(fine, 0.5, 0.001))
    return _mat("cork", b)


def _attr(nb, name):
    nd = nb.n("ShaderNodeAttribute")
    nd.attribute_type = "GEOMETRY"
    nd.attribute_name = name
    return nd.outputs["Fac"]


def _wool(name, c_a, c_b, weave=190.0, stripes=None, sheen=0.45, fuzz_scale=700.0, dirty=0.5, hem=False, crest=0.0,
          stain=0.0, bump=0.5, bump_d=0.0012, hem_stripes=None, rough=0.93, wave_w=0.6):
    def b(nb):
        pos = nb.objpos()
        wa = nb.n("ShaderNodeTexWave")
        wa.bands_direction = "DIAGONAL"
        wa.inputs["Scale"].default_value = weave
        wa.inputs["Distortion"].default_value = 3.0
        wa.inputs["Detail"].default_value = 2.0
        nb.nt.links.new(pos, wa.inputs["Vector"])
        wb = nb.n("ShaderNodeTexWave")
        wb.bands_direction = "Z"
        wb.inputs["Scale"].default_value = weave * 0.8
        wb.inputs["Distortion"].default_value = 2.0
        nb.nt.links.new(pos, wb.inputs["Vector"])
        fz = nb.noise(pos, fuzz_scale, 3, 0.6)
        big = nb.noise(pos, 3.0, 3, 0.55)
        dirt = nb.noise(pos, 11.0, 4, 0.6)
        wv = nb.math("ADD", nb.math("MULTIPLY", wa.outputs["Fac"], 0.5), nb.math("MULTIPLY", wb.outputs["Fac"], 0.25))
        fz2 = nb.noise(pos, fuzz_scale * 0.18, 3, 0.65)
        tex = nb.math("ADD", nb.math("MULTIPLY", wv, wave_w), nb.math("MULTIPLY", nb.math("ADD", nb.math("MULTIPLY", fz, 0.6), nb.math("MULTIPLY", fz2, 0.4)), 1.0 - wave_w))
        col = nb.mix(nb.rng_(big, 0.3, 0.7), c_a, c_b)
        col = nb.mulc(col, nb.mix(tex, (0.55, 0.55, 0.55), (1.35, 1.35, 1.35)))
        col = nb.mix(nb.math("MULTIPLY", nb.rng_(dirt, 0.55, 0.78), dirty), col, (0.012, 0.011, 0.01))
        rg = rough
        if crest > 0:                                           # faint wear: rubbed pale on the crests and the shoulders
            cr = _attr(nb, "lobe")
            fzz = nb.noise(pos, 90.0, 3, 0.6)
            col = nb.mix(nb.math("MULTIPLY", nb.math("MULTIPLY", nb.rng_(cr, 0.68, 1.0), nb.rng_(fzz, 0.3, 0.7)), crest), col, (0.055, 0.062, 0.088))
        if stain > 0:                                           # sweat and damp stains, brown-yellow, and darker grease
            sn = nb.noise(pos, 6.0, 4, 0.6)
            gn = nb.noise(pos, 14.0, 3, 0.6)
            col = nb.mix(nb.math("MULTIPLY", nb.rng_(sn, 0.54, 0.68), stain), col, (0.115, 0.078, 0.034))
            col = nb.mix(nb.math("MULTIPLY", nb.rng_(gn, 0.64, 0.74), stain * 0.8), col, (0.014, 0.012, 0.01))
        if hem:                                                 # damp and mud on the hem
            h = _attr(nb, "hemk")
            mud = nb.rng_(nb.noise(pos, 24.0, 4, 0.62), 0.5, 0.66)
            col = nb.mix(nb.math("MULTIPLY", h, 0.6), col, (0.004, 0.0055, 0.011))
            col = nb.mix(nb.math("MULTIPLY", nb.math("MULTIPLY", mud, nb.rng_(h, 0.25, 0.9)), 0.9), col, (0.030, 0.021, 0.014))
            rg = nb.math("SUBTRACT", rough, nb.math("MULTIPLY", h, 0.3))
        if stripes is not None:
            ax, pos_s, wid, scol = stripes
            sp = nb.n("ShaderNodeSeparateXYZ")
            nb.nt.links.new(nb.n("ShaderNodeTexCoord").outputs["Object"], sp.inputs[0])
            q = sp.outputs[ax]
            d = nb.math("ABSOLUTE", nb.math("SUBTRACT", nb.math("MODULO", nb.math("ADD", q, 5.0), pos_s[0]), pos_s[1]))
            band = nb.math("SUBTRACT", 1.0, nb.rng_(d, wid, wid + 0.004))
            col = nb.mix(band, col, scol)
        if hem_stripes is not None:                             # dark bands at fixed distances from the cut end ("hemd")
            hd = _attr(nb, "hemd")
            for (d0, wd, sc_) in hem_stripes:
                dd = nb.math("ABSOLUTE", nb.math("SUBTRACT", hd, d0))
                band = nb.math("SUBTRACT", 1.0, nb.rng_(dd, wd * 0.5, wd * 0.5 + 0.0025))
                band = nb.math("MULTIPLY", band, nb.rng_(fz, 0.2, 0.7, 0.55, 1.0))
                col = nb.mix(band, col, sc_)
        nb.setp("Base Color", col)
        nb.setp("Roughness", rg)
        nb.setp("Sheen Weight", sheen)
        nb.setp("Sheen Roughness", 0.5)
        nb.setp("Normal", nb.bump(tex, bump, bump_d))
    return _mat(name, b)


def m_serge():
    return _wool("serge", (0.008, 0.0135, 0.034), (0.015, 0.022, 0.05), 260.0, sheen=0.3)


def m_serge_cape():
    return _wool("serge_cape", (0.0085, 0.0125, 0.030), (0.015, 0.021, 0.042), 280.0, sheen=0.06, dirty=0.35, hem=True, crest=0.5, bump=0.8)


def m_serge_helmet(k):
    """Helmet cloth: 1 is fairly kept, 2 is scuffed, rubbed and dirty."""
    if k == 1:
        return _wool("serge_h1", (0.0065, 0.010, 0.026), (0.012, 0.018, 0.040), 320.0, sheen=0.06, dirty=0.3, crest=0.4, bump=0.45, wave_w=0.15)
    return _wool("serge_h2", (0.006, 0.0095, 0.024), (0.0115, 0.017, 0.037), 320.0, sheen=0.05, dirty=0.8, crest=0.9, stain=0.6, bump=0.45, wave_w=0.15)


def m_blanket():
    return _wool("blanket", (0.070, 0.067, 0.061), (0.125, 0.118, 0.104), 55.0, fuzz_scale=240.0, dirty=0.6, stain=1.0, bump=1.4,
                 bump_d=0.0026, sheen=0.5, rough=0.97, wave_w=0.25, hem_stripes=[(0.060, 0.014, (0.018, 0.016, 0.014)), (0.092, 0.006, (0.02, 0.018, 0.016))])


def m_black():
    def b(nb):
        nb.setp("Base Color", (0.0015, 0.0015, 0.0015))
        nb.setp("Roughness", 0.9)
    return _mat("black", b)



def m_thread():
    def b(nb):
        nb.setp("Base Color", nb.mix(nb.rng_(nb.noise(nb.objpos(), 400, 2, 0.5), 0.3, 0.7), (0.045, 0.043, 0.048), (0.1, 0.095, 0.09)))
        nb.setp("Roughness", 0.8)
    return _mat("thread", b)


def _zcoord(nb):
    sp = nb.n("ShaderNodeSeparateXYZ")
    nb.nt.links.new(nb.n("ShaderNodeTexCoord").outputs["Object"], sp.inputs[0])
    return sp.outputs[2]


def m_bedwood(top=0.46):
    """The bed boards and headblock: dark old oak, polished on top by bodies, stained, grimy in the joints and worn on every arris."""
    def b(nb):
        pos = nb.objpos()
        grain = nb.noise(nb.mapping(pos, (4.0, 70.0, 70.0)), 1.0, 5, 0.62)
        grain2 = nb.noise(nb.mapping(pos, (2.0, 22.0, 22.0)), 1.0, 4, 0.6)
        fine = nb.noise(pos, 260, 3, 0.6)
        big = nb.noise(nb.mapping(pos, (1.2, 2.2, 2.2)), 2.4, 4, 0.6)
        mid = nb.noise(pos, 14, 4, 0.6)
        edge, bn = _edge_wear(nb, 0.005, 0.99, 0.9)
        z = _zcoord(nb)
        topw = nb.rng_(z, top - 0.012, top - 0.002)
        col = nb.mix(nb.rng_(grain, 0.22, 0.78), (0.032, 0.024, 0.018), (0.12, 0.09, 0.064))
        col = nb.mix(nb.math("MULTIPLY", nb.rng_(big, 0.42, 0.56), 0.95), col, (0.003, 0.0026, 0.0022))            # dark stains
        col = nb.mix(nb.math("MULTIPLY", nb.rng_(mid, 0.66, 0.76), 0.5), col, (0.1, 0.075, 0.04))                  # pale damp salts
        col = nb.mix(nb.math("MULTIPLY", topw, nb.rng_(grain2, 0.35, 0.7, 0.15, 0.5)), col, (0.1, 0.066, 0.04))   # polished worn top
        col = nb.mix(nb.math("MULTIPLY", edge, 0.8), col, (0.12, 0.082, 0.05))
        nb.setp("Base Color", col)
        nb.setp("Roughness", nb.math("SUBTRACT", 0.74, nb.math("MULTIPLY", topw, 0.34)))
        nb.setp("Normal", nb.bump(nb.math("ADD", nb.math("MULTIPLY", grain, 0.6), nb.math("MULTIPLY", fine, 0.4)), 0.5, 0.0018, bn))
    return _mat("bedwood", b)


def m_enamel():
    """Chipped enamel mug: dirty cream enamel with a blue rim, black iron and rust showing through the chips."""
    def b(nb):
        pos = nb.objpos()
        big = nb.noise(pos, 9, 4, 0.6)
        fine = nb.noise(pos, 140, 3, 0.55)
        chipn = nb.rng_(nb.noise(pos, 60, 3, 0.6), 0.58, 0.68)
        edge, bn = _edge_wear(nb, 0.0012, 0.985, 0.9)
        z = _zcoord(nb)
        rim = nb.rng_(z, 0.46 + 0.071, 0.46 + 0.0735)
        chip = nb.math("ADD", nb.math("MULTIPLY", edge, 1.3), nb.math("MULTIPLY", chipn, 0.9), True)
        chip = nb.rng_(chip, 0.55, 0.62)
        enamel = nb.mix(nb.rng_(big, 0.3, 0.7), (0.33, 0.32, 0.28), (0.21, 0.2, 0.17))
        enamel = nb.mix(nb.rng_(nb.noise(pos, 5, 3, 0.6), 0.55, 0.7), enamel, (0.16, 0.11, 0.06))
        enamel = nb.mix(rim, enamel, (0.012, 0.025, 0.07))
        under = nb.mix(nb.rng_(fine, 0.35, 0.62), (0.02, 0.018, 0.016), (0.12, 0.045, 0.017))
        nb.setp("Base Color", nb.mix(chip, enamel, under))
        nb.setp("Roughness", nb.math("ADD", nb.math("MULTIPLY", chip, 0.45), 0.2))
        nb.setp("Metallic", nb.math("MULTIPLY", chip, 0.55))
        nb.setp("Normal", nb.bump(nb.math("ADD", nb.math("MULTIPLY", fine, 0.5), nb.math("MULTIPLY", big, 0.5)), 0.15, 0.001, bn))
    return _mat("enamel", b)


def m_plate():
    """Blackened, dull helmet-plate metal, bright where the arrises have been rubbed."""
    def b(nb):
        pos = nb.objpos()
        big = nb.noise(pos, 16, 4, 0.6)
        fine = nb.noise(pos, 240, 3, 0.55)
        edge, bn = _edge_wear(nb, 0.0007, 0.994, 0.9)
        tarn = nb.math("ADD", nb.rng_(big, 0.38, 0.66), nb.math("MULTIPLY", nb.rng_(fine, 0.5, 0.75), 0.2), True)
        col = nb.mix(tarn, (0.20, 0.185, 0.165), (0.045, 0.04, 0.036))
        col = nb.mix(nb.math("MULTIPLY", edge, 0.9), col, (0.62, 0.56, 0.44))
        nb.setp("Base Color", col)
        nb.setp("Metallic", 1.0)
        nb.setp("Roughness", nb.math("ADD", nb.math("MULTIPLY", tarn, 0.3), 0.34))
        nb.setp("Normal", nb.bump(nb.math("ADD", nb.math("MULTIPLY", fine, 0.7), nb.math("MULTIPLY", big, 0.3)), 0.2, 0.0008, bn))
    return _mat("plate", b)


def m_lantern():
    """Japanned tin lantern: black japan, rust in the seams, and soot from the flame (vertex attribute "soot")."""
    def b(nb):
        pos = nb.objpos()
        big = nb.noise(pos, 10, 4, 0.6)
        fine = nb.noise(pos, 90, 3, 0.6)
        edge, bn = _edge_wear(nb, 0.0012, 0.995, 0.92)
        soot = _attr(nb, "soot")
        sootn = nb.math("MULTIPLY", soot, nb.rng_(nb.noise(pos, 30, 4, 0.6), 0.28, 0.7, 0.55, 1.0))
        chip = nb.math("ADD", nb.math("MULTIPLY", edge, 1.3), nb.rng_(fine, 0.72, 0.8), True)
        japan = nb.mix(nb.rng_(big, 0.35, 0.65), (0.012, 0.011, 0.01), (0.03, 0.027, 0.024))
        rust = nb.mix(nb.rng_(fine, 0.3, 0.7), (0.09, 0.035, 0.014), (0.25, 0.1, 0.04))
        col = nb.mix(nb.rng_(chip, 0.45, 0.55), japan, rust)
        col = nb.mix(nb.math("MULTIPLY", sootn, 0.92), col, (0.0035, 0.0033, 0.003))
        nb.setp("Base Color", col)
        nb.setp("Roughness", nb.math("ADD", nb.math("MULTIPLY", nb.rng_(chip, 0.45, 0.55), 0.4), nb.math("ADD", 0.30, nb.math("MULTIPLY", sootn, 0.55))))
        nb.setp("Metallic", nb.math("MULTIPLY", nb.rng_(chip, 0.45, 0.55), 0.55))
        nb.setp("Normal", nb.bump(nb.math("ADD", nb.math("MULTIPLY", fine, 0.5), nb.math("MULTIPLY", big, 0.5)), 0.14, 0.001, bn))
    return _mat("lantern", b)


# --------------------------------------------------------------------------------------------------------- the cell doors
LW = 0.845                       # width of the leaf
HINGE_DX = 0.4225                # hinge axis is this far inside the opening's west lining face line
FL = 0.040                       # how far the frame's flange stands off the wall line (bricks stand proud of it)
LEAF_DY = 0.004                  # the hinge axis is this far into the wall from the wall line


def door_frame(col, i, cx, y5, rng, paint, iron):
    A, I = Acc(), Acc()
    xe, xi = cx - 0.45, cx - 0.442
    yo, yf_ = y5 - FL, y5 - FL + 0.012
    polyW = [(xe - 0.085, yo), (xi, yo), (xi, y5 + 0.070), (xi + 0.026, y5 + 0.070), (xi + 0.026, y5 + 0.083), (xe, y5 + 0.083), (xe, yf_), (xe - 0.085, yf_)]
    A.prism(polyW, (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), 2.042, 0.0016)
    polyE = [(2 * cx - x, y) for x, y in polyW][::-1]
    A.prism(polyE, (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), 2.042, 0.0016)
    ze, zi = 2.05, 2.042
    polyH = [(ze + 0.085, yo), (zi, yo), (zi, y5 + 0.070), (zi - 0.026, y5 + 0.070), (zi - 0.026, y5 + 0.083), (ze, y5 + 0.083), (ze, yf_), (ze + 0.085, yf_)]
    A.prism(polyH, (cx - 0.535, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0), 1.07, 0.0016)
    for zz in np.linspace(0.14, 1.94, 8):
        zz += rng.normal(0, 0.008)
        for sx in (-1, 1):
            bolt_head(I, (cx + sx * (0.45 + 0.044), yo, zz), (0, -1, 0), 0.0145, 0.011, 10, rng)
    for xx in np.linspace(cx - 0.40, cx + 0.40, 5):
        xx += rng.normal(0, 0.006)
        bolt_head(I, (xx, yo, 2.05 + 0.044), (0, -1, 0), 0.0145, 0.011, 10, rng)
    # lock keeper plate on the east lining and the strike
    I.rbox(cx + 0.442 - 0.012, cx + 0.442, y5 + 0.012, y5 + 0.068, 0.93, 1.04, 0.002)
    A.finish(col, f"{PRE}Door{i}_Frame", [paint])
    I.finish(col, f"{PRE}Door{i}_FrameBolts", [iron])


def door(col, i, cx, ang_deg, shutter, seed, mat_paint, mat_iron, mat_digit, mat_black, mat_brass):
    rng = R(seed)
    y5 = 5.70
    door_frame(col, i, cx, y5, rng, mat_paint, mat_iron)
    xh, yh = cx - HINGE_DX, y5 + LEAF_DY            # hinge axis (world)
    M = Tm(xh, yh, 0.0) @ Rz(-math.radians(ang_deg))
    P, I, D, K = Acc(), Acc(), Acc(), Acc()          # paint, iron, digit, black
    stack = ExitStack()
    for a_ in (P, I, D, K):
        stack.enter_context(a_.at(M))
    z0, z1 = 0.025, 2.030
    yf, yb = 0.008, 0.058                            # front and back faces of the leaf, local y
    x0, x1 = 0.011, 0.011 + LW
    # ---- the leaf with the wicket cut through it
    slab = box_mesh("tmp_leaf", x0, x1, yf, yb, z0, z1)
    cut = box_mesh("tmp_cut", 0.33, 0.54, yf - 0.02, yb + 0.02, 1.42, 1.64)
    cut_ob = bpy.data.objects.new("tmp_cutter", cut)
    leaf = modded(slab, [("BOOLEAN", dict(operation="DIFFERENCE", operand_type="OBJECT", object=cut_ob, solver="EXACT")),
                         ("BEVEL", dict(width=0.0034, segments=2, limit_method="ANGLE", angle_limit=math.radians(35)))], extra=[cut_ob])
    P.import_mesh(leaf)
    for m_ in (leaf, slab, cut):
        bpy.data.meshes.remove(m_)
    rivets = []                                      # (x, z) of rivet heads, same positions front and back

    def rivet_line(xa, za, xb, zb, sp=0.085):
        L = math.hypot(xb - xa, zb - za)
        n = max(1, int(round(L / sp)))
        for k in range(n + 1):
            t = k / n
            rivets.append((xa + (xb - xa) * t + rng.normal(0, 0.0008), za + (zb - za) * t + rng.normal(0, 0.0008)))

    TS = 0.0105                                      # strap thickness
    # flat straps across the front
    for zc, wd, xa, xb in ((z0 + 0.040, 0.074, x0 + 0.004, x1 - 0.004), (z1 - 0.034, 0.062, x0 + 0.004, x1 - 0.004),
                           (0.80, 0.056, x0 + 0.004, 0.795), (1.255, 0.042, x0 + 0.004, x1 - 0.004)):
        plank(P, (xa, yf - TS / 2, zc), (xb, yf - TS / 2, zc), wd, TS, r=0.0028, up=(0, -1, 0), seed=seed + int(zc * 100), ktop=2, step=0.1, endr=0.0032, jit=0.00008)
        rivet_line(xa + 0.03, zc, xb - 0.03, zc, 0.085 if wd > 0.05 else 0.10)
    plank(P, (0.826, yf - TS / 2, z0 + 0.07), (0.826, yf - TS / 2, z1 - 0.07), 0.058, TS, r=0.0028, up=(0, -1, 0), seed=seed + 7, ktop=2, step=0.1, endr=0.0032, jit=0.00008)
    rivet_line(0.826, z0 + 0.12, 0.826, z1 - 0.12, 0.085)
    # long hinge straps with their eyes
    for zc, ln, w0, w1, sd in ((0.20, 0.70, 0.085, 0.048, 1), (1.925, 0.66, 0.078, 0.046, 2)):
        plank(P, (0.0, yf - TS / 2 - 0.0006, zc), (ln, yf - TS / 2 - 0.0006, zc), w0, TS + 0.0012, r=0.0028, up=(0, -1, 0), w1=w1, seed=seed + sd, ktop=4, step=0.05, endr=0.0035, jit=0.00008)
        rivet_line(0.075, zc, ln - 0.045, zc, 0.095)
        P.lathe((0.0, -0.0055, zc - 0.040), (0, 0, 1), [(0.0087, 0), (0.0138, 0), (0.0145, 0.004), (0.0145, 0.076), (0.0138, 0.08), (0.0087, 0.08)], 16, closed=True)
    # rivets on the bare plate round the wicket and the trap
    for xx in (0.31, 0.56):
        for zz in (1.40, 1.66):
            rivets.append((xx, zz))
    for xx, zz in ((0.268, 0.448), (0.592, 0.448), (0.268, 0.652), (0.592, 0.652)):
        rivets.append((xx, zz))
    kept = []
    for (xx, zz) in rivets:
        if any(abs(xx - a_) < 0.024 and abs(zz - b_) < 0.024 for a_, b_ in kept):
            continue
        kept.append((xx, zz))
    for (xx, zz) in kept:
        r_ = 0.0102 * (1 + rng.normal(0, 0.05))
        onstrap = True
        P.lathe((xx, yf - (TS if abs(zz - 0.80) < 0.03 or abs(zz - 1.255) < 0.02 or zz < 0.1 or zz > 1.95 or abs(zz - 0.20) < 0.04 or abs(zz - 1.925) < 0.04 or abs(xx - 0.826) < 0.02 else 0.0), zz), (0, -1, 0),
                [(0, 0), (r_, 0), (r_, 0.0012), (r_ * 0.8, 0.0036), (r_ * 0.45, 0.0056), (0, 0.0062)], 10, phase=rng.uniform(0, 6))
        P.lathe((xx, yb, zz), (0, 1, 0), [(0, 0), (r_ * 0.85, 0), (r_ * 0.85, 0.0012), (r_ * 0.6, 0.003), (r_ * 0.3, 0.0044), (0, 0.0047)], 8, phase=rng.uniform(0, 6))
    # wicket frame (front), bars, guides, shutter
    for (xa, xb, za, zb) in ((0.306, 0.33, 1.396, 1.664), (0.54, 0.564, 1.396, 1.664), (0.33, 0.54, 1.396, 1.42), (0.33, 0.54, 1.64, 1.664)):
        P.rbox(xa, xb, yf - 0.0055, yf, za, zb, 0.0028)
    for xb_ in (0.375, 0.435, 0.495):
        I.rod((xb_, yf - 0.0035, 1.395), (xb_, yf - 0.0035, 1.665), 0.0052, 8)
    sx0 = 0.31 - shutter
    P.rbox(sx0, sx0 + 0.25, yf - 0.0115, yf - 0.0060, 1.405, 1.655, 0.0028)
    for zz, sg in ((1.655, 1), (1.405, -1)):
        # guide: a web behind and a lip over the shutter edge
        if sg > 0:
            P.rbox(0.07, 0.62, yf - 0.0135, yf - 0.0055, zz + 0.0005, zz + 0.021, 0.002)
            P.rbox(0.07, 0.62, yf - 0.0135, yf - 0.0117, zz - 0.007, zz + 0.0005, 0.0008)
        else:
            P.rbox(0.07, 0.62, yf - 0.0135, yf - 0.0055, zz - 0.021, zz - 0.0005, 0.002)
            P.rbox(0.07, 0.62, yf - 0.0135, yf - 0.0117, zz + 0.0005, zz + 0.007, 0.0008)
    I.rod((sx0 + 0.195, yf - 0.0115, 1.53), (sx0 + 0.195, yf - 0.030, 1.53), 0.0042, 8)
    I.ball((sx0 + 0.195, yf - 0.0325, 1.53), 0.0098, 10)
    # food trap
    for (xa, xb, za, zb) in ((0.268, 0.292, 0.446, 0.654), (0.568, 0.592, 0.446, 0.654), (0.292, 0.568, 0.446, 0.47), (0.292, 0.568, 0.63, 0.654)):
        P.rbox(xa, xb, yf - 0.0115, yf, za, zb, 0.0025)
    plank(P, (0.283, yf - 0.0115 - 0.0035, 0.55), (0.577, yf - 0.0115 - 0.0035, 0.55), 0.176, 0.007, r=0.0025, up=(0, -1, 0), seed=seed + 31, ktop=4, step=0.1, endr=0.0028, cup=0.0006, jit=0.0001)
    for xx in (0.325, 0.535):
        I.lathe((xx - 0.018, yf - 0.0185, 0.4655), (1, 0, 0), [(0, 0), (0.0056, 0), (0.0056, 0.036), (0, 0.036)], 8)
        I.rbox(xx - 0.020, xx + 0.020, yf - 0.0215, yf - 0.0155, 0.4655, 0.52, 0.0012)
    I.rbox(0.405, 0.455, yf - 0.0215, yf - 0.0155, 0.655, 0.684, 0.0015)           # the latch bar over the flap
    I.torus((0.43, yf - 0.0295, 0.585), (0, 1, 0), 0.0185, 0.0036, 20, 6)
    I.rod((0.43, yf - 0.0185, 0.5945), (0.43, yf - 0.0295 + 0.0055, 0.5945), 0.0046, 6)
    # box lock and scutcheon
    I.rbox(0.57, 0.77, yf - 0.034, yf, 0.915, 1.045, 0.004)
    I.rbox(0.575, 0.765, yf - 0.0385, yf - 0.033, 0.92, 1.04, 0.0025)
    for xx, zz in ((0.585, 0.93), (0.755, 0.93), (0.585, 1.03), (0.755, 1.03)):
        I.lathe((xx, yf - 0.0385, zz), (0, -1, 0), [(0, 0), (0.0062, 0), (0.0058, 0.0025), (0, 0.003)], 8)
    I.rbox(0.64, 0.70, yf - 0.0445, yf - 0.038, 0.935, 1.03, 0.003)
    K.lathe((0.67, yf - 0.0448, 0.992), (0, -1, 0), [(0, 0), (0.0052, 0), (0.0052, 0.0006), (0, 0.0006)], 12)
    K.rbox(0.6665, 0.6735, yf - 0.0452, yf - 0.0442, 0.958, 0.990, 0.0001)
    # pull ring on the mid band, two round bolts with hasps
    I.rbox(0.64, 0.68, yf - 0.0165, yf - 0.0108, 0.776, 0.822, 0.0015)
    I.rod((0.66, yf - 0.0165, 0.7905), (0.66, yf - 0.0235 + 0.0075, 0.7905), 0.0040, 6)
    I.torus((0.66, yf - 0.0235, 0.772), (0, 1, 0), 0.030, 0.0048, 24, 7)
    for k, (za, zb) in enumerate(((1.60, 1.90), (0.075, 0.375))):
        xb_ = 0.775
        yb_r = yf - 0.0255
        I.rod((xb_, yb_r, za), (xb_, yb_r, zb), 0.0093, 10)
        for zz in (za + 0.04, zb - 0.04):
            for sx in (-1, 1):
                I.rod((xb_ + sx * 0.0145, yf - 0.0072, zz), (xb_ + sx * 0.0145, yb_r, zz), 0.0033, 6)
            I.rod((xb_ - 0.0145, yb_r - 0.0015, zz), (xb_ + 0.0145, yb_r - 0.0015, zz), 0.0033, 6)
            I.rbox(xb_ - 0.026, xb_ + 0.026, yf - 0.0078, yf - 0.0058, zz - 0.012, zz + 0.012, 0.001)
        zk = (za + zb) / 2
        I.rod((xb_, yb_r, zk), (xb_ - 0.052, yb_r, zk), 0.0042, 6)
        I.ball((xb_ - 0.058, yb_r, zk), 0.0105, 10)
        zh = zb - 0.075 if k == 0 else za + 0.075
        I.rbox(xb_ + 0.003, xb_ + 0.022, yb_r - 0.0045, yb_r - 0.0003, zh - 0.055, zh + 0.018, 0.0015)
        I.rod((xb_ + 0.0125, yb_r - 0.0045, zh + 0.012), (xb_ + 0.0125, yb_r - 0.011, zh + 0.012), 0.0042, 6)
    # the painted number, a real thin raised layer of paint
    if i == 1:                                         # the font's 1 is a bare bar: draw a stencil-style one with flag and foot
        with D.at(Tm(0.43, yf, 1.785)):
            D.rbox(-0.011, 0.011, -0.0014, 0.0, -0.075, 0.075, 0.0006, 1)
            D.rbox(-0.033, 0.033, -0.0014, 0.0, -0.075, -0.056, 0.0006, 1)
            with D.at(Tm(-0.026, 0, 0.06) @ Ry(0.9)):
                D.rbox(-0.026, 0.026, -0.0014, 0.0, -0.009, 0.009, 0.0006, 1)
    else:
        tm = text_mesh(str(i), 0.150, 0.0007, 0.0, 0.0042)
        with D.at(Tm(0.43, yf - 0.0007, 1.785) @ np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])):
            D.import_mesh(tm)
        bpy.data.meshes.remove(tm)
    # ---- back face: straps, lock plate, bars
    for zc in (0.80, 1.30):
        plank(P, (x0 + 0.004, yb + TS / 2, zc), (x1 - 0.004, yb + TS / 2, zc), 0.054, TS, r=0.0028, up=(0, 1, 0), seed=seed + 41 + int(zc * 10), ktop=2, step=0.1, endr=0.0032, jit=0.00008)
    for zc in (0.20, 1.925):
        plank(P, (0.0, yb + TS / 2, zc), (0.42, yb + TS / 2, zc), 0.062, TS, r=0.0028, up=(0, 1, 0), w1=0.045, seed=seed + 50 + int(zc), ktop=3, step=0.08, endr=0.0032, jit=0.00008)
    I.rbox(0.56, 0.78, yb, yb + 0.013, 0.905, 1.055, 0.0035)
    for xx, zz in ((0.575, 0.92), (0.765, 0.92), (0.575, 1.04), (0.765, 1.04)):
        I.lathe((xx, yb + 0.013, zz), (0, 1, 0), [(0, 0), (0.0058, 0), (0.0054, 0.0022), (0, 0.0028)], 8)
    K.lathe((0.67, yb + 0.0133, 0.99), (0, 1, 0), [(0, 0), (0.0052, 0), (0.0052, 0.0006), (0, 0.0006)], 12)
    I.rod((0.78, yb + 0.007, 0.98), (0.855, yb + 0.007, 0.98), 0.0085, 8)
    for xb_ in (0.375, 0.435, 0.495):
        I.rod((xb_, yb - 0.003, 1.39), (xb_, yb - 0.003, 1.67), 0.0052, 8)
    I.rbox(0.30, 0.57, yb, yb + 0.007, 1.396, 1.408, 0.002)
    I.rbox(0.30, 0.57, yb, yb + 0.007, 1.652, 1.664, 0.002)
    stack.close()
    # ---- pins and lugs (fixed in the frame, world)
    pin_y = yh - 0.0055
    for zc in (0.20, 1.925):
        I.rod((xh, pin_y, zc - 0.064), (xh, pin_y, zc + 0.064), 0.0073, 10)
        I.ball((xh, pin_y, zc + 0.066), 0.0097, 10)
        for sg in (1, -1):
            I.rbox(cx - 0.444, xh + 0.0045, pin_y - 0.0078, pin_y + 0.0078, zc + sg * 0.0465 - 0.0078, zc + sg * 0.0465 + 0.0078, 0.0015)
    if ang_deg == 0.0:                                 # nothing is built behind the outer doors: a dark cell, so the wicket looks into dark and not into the sky
        K.rbox(cx - 0.442, cx + 0.442, y5 + 0.088, y5 + 0.30, 0.0, 2.042, 0.001)
    Pob = P.finish(col, f"{PRE}Door{i}_Plate", [mat_paint])
    I.finish(col, f"{PRE}Door{i}_Ironwork", [mat_iron])
    D.finish(col, f"{PRE}Door{i}_Number", [mat_digit])
    K.finish(col, f"{PRE}Door{i}_Keyholes", [mat_black])
    return Pob


def build_doors(col, spec):
    paint, iron, digit, black = m_paint(), mats.wrought_iron(), m_digit(), m_black()
    shutters = [0.0, 0.25, 0.12]
    angs = [0.0, spec.CELL_DOOR["swing_middle"], 0.0]
    for k, cx in enumerate(spec.CELL_DOORS):
        _safe(f"door{k + 1}", door, col, k + 1, cx, angs[k], shutters[k], 100 + 17 * k, paint, iron, digit, black, m_brass())


# --------------------------------------------------------------------------------------------------------- the cell: bed, scratches, ring, mug
def build_blanket(col, spec):
    """A coarse thin grey army blanket thrown down: slumped in soft rounded folds, one corner trailing over the front rail,
    the cut ends frayed, stained with sweat and damp. One sheet, thickness 3.5 mm, resting on the real board surface."""
    cb = spec.CELL_BENCH
    y0b, y1b, top = cb["y0"], cb["y1"], cb["top"]
    rng = R(333)
    ph = rng.uniform(0, 6.28, 10)
    xa, xb = 0.12, 1.22
    ycl = y1b - 0.028
    nx_, nv = 76, 88
    xs = np.linspace(xa, xb, nx_)
    th = 0.0036
    # height of the boards under the cloth, by ray (only the boards count)
    bpy.context.view_layer.update()
    sc_ = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    gx = np.arange(xa - 0.04, xb + 0.05, 0.03)
    gy = np.arange(y0b - 0.02, y1b, 0.02)
    Zb = np.full((len(gx), len(gy)), top)
    for a_, x_ in enumerate(gx):
        for b_, y_ in enumerate(gy):
            o = Vector((float(x_), float(y_), top + 0.3))
            for _ in range(6):
                ok, loc, nrm, fi, ob, mw = sc_.ray_cast(dg, o, Vector((0, 0, -1)), distance=0.6)
                if not ok:
                    break
                if ob.name.endswith("Bed_Boards"):
                    Zb[a_, b_] = loc.z
                    break
                o = loc + Vector((0, 0, -0.001))

    def zb(x, y):
        fx = np.clip((np.asarray(x) - gx[0]) / (gx[1] - gx[0]), 0, len(gx) - 1.001)
        fy = np.clip((np.asarray(y) - gy[0]) / (gy[1] - gy[0]), 0, len(gy) - 1.001)
        ix, iy = fx.astype(int), fy.astype(int)
        tx, ty = fx - ix, fy - iy
        return ((Zb[ix, iy] * (1 - tx) + Zb[ix + 1, iy] * tx) * (1 - ty) + (Zb[ix, iy + 1] * (1 - tx) + Zb[ix + 1, iy + 1] * tx) * ty)

    def ridge(u, k, p):
        return (0.5 + 0.5 * np.cos(k * u + p)) ** 2

    def hgt(x, y):
        h = 0.030 * np.exp(-(((x - 0.62) / 0.24) ** 2 + ((y - 8.40) / 0.15) ** 2))                      # the slumped heap
        h = h + 0.022 * ridge(x * 0.80 + (y - 8.3) * 0.60, 21.0, ph[1]) * np.exp(-(((x - 0.55) / 0.5) ** 2))
        h = h + 0.015 * ridge(x * 0.35 - (y - 8.3) * 0.94, 29.0, ph[2])
        h = h + 0.006 * ridge(x * 0.97 + (y - 8.3) * 0.2, 43.0, ph[3]) * sm(x, 0.2, 0.5)
        h = h + 0.022 * np.exp(-(((x - 0.30) / 0.10) ** 2 + ((y - 8.52) / 0.07) ** 2))                 # a lump where it was bunched up
        return h

    Sx = 0.545 + 0.04 * np.sin(xs * 8 + ph[0]) + 0.03 * np.sin(xs * 17 + ph[4]) + 0.40 * sm(xs, 0.70, 1.22) ** 1.15
    ye = y0b - 0.0015
    ze = top + 0.0068
    r = 0.030
    se = ycl - ye
    sd = se + PI * r / 2
    Tt = np.zeros((nx_, nv, 3))
    HD = np.zeros((nx_, nv))
    SS = np.zeros((nx_, nv))
    for i, x in enumerate(xs):
        s_ = np.linspace(0, Sx[i], nv)
        y = np.empty(nv)
        z = np.empty(nv)
        flat = s_ <= se
        yy = ycl - s_[flat]
        y[flat] = yy
        z[flat] = np.maximum(zb(np.full(len(yy), x), yy) + 0.0031 + hgt(x, yy), ze - 0.004 * sm(yy, y0b, y0b + 0.2))
        arc = (s_ > se) & (s_ <= sd)
        thv = (s_[arc] - se) / r
        y[arc] = ye - r * np.sin(thv)
        z[arc] = ze - r * (1 - np.cos(thv))
        hang = s_ > sd
        dp = s_[hang] - sd
        fr = sm(dp, 0.0, 0.18)
        y[hang] = ye - r - 0.004 - (0.004 + 0.015 * fr) * (0.5 + 0.5 * np.cos(2 * PI * x / 0.112 + ph[5] + 2.0 * dp)) - 0.006 * fr * np.sin(x * 31 + ph[6])
        z[hang] = ze - r - dp + 0.01 * fr * np.sin(x * 23 + ph[7]) * 0.5
        xw = np.full(nv, x)
        xw[hang] += 0.02 * np.sin(2 * PI * x / 0.23 + ph[8]) * sm(dp, 0.0, 0.25)
        Tt[i, :, 0], Tt[i, :, 1], Tt[i, :, 2] = xw, y, z
        HD[i] = Sx[i] - s_
        SS[i] = s_
    # the cut ends curl and ripple a touch
    rip = 0.0022 * np.sin(xs[:, None] * 46 + SS * 9 + ph[9])
    Tt[:, :, 2] += rip * sm(HD, 0.03, 0.0) * (SS <= se)
    Tx = np.gradient(Tt, axis=0)
    Ts = np.gradient(Tt, axis=1)
    Nn = -np.cross(Tx, Ts)
    Nn /= np.maximum(np.linalg.norm(Nn, axis=2, keepdims=True), 1e-12)
    Bt = Tt - Nn * th
    A = Acc()
    A.shell(Tt, Bt, slots=(0, 0, 0))
    nshell = A.n
    # frayed ends: loose threads off the cut edges
    fr_rng = R(335)
    edges = []
    for i in range(nx_):                                   # the long cut end (front, and the trailing corner)
        edges.append((i, nv - 1, "end"))
    for j in range(nv):
        edges.append((nx_ - 1, j, "right"))
        edges.append((0, j, "left"))
    for (i, j, kind) in edges:
        if fr_rng.random() > 0.55:
            continue
        p = Tt[i, j]
        if kind == "end":
            d_ = Ts[i, j]
        elif kind == "right":
            d_ = Tx[i, j]
        else:
            d_ = -Tx[i, j]
        d_ = d_ / max(np.linalg.norm(d_), 1e-9)
        ln = fr_rng.uniform(0.008, 0.030)
        side = unit(np.cross(d_, Nn[i, j]))
        pts = []
        for q in np.linspace(0, 1, 4):
            pt = p + d_ * ln * q + side * fr_rng.normal(0, 0.0018) * q + Nn[i, j] * fr_rng.normal(0, 0.0012) * q
            pt[2] -= 0.012 * q * q * (1.0 if kind != "left" else 0.3)
            pts.append(pt)
        A.sweep(np.array(pts), 0.00032, 4, caps=False)
    ob = A.finish(col, f"{PRE}Bed_Blanket", [m_blanket()], smooth=70)
    hd_all = np.concatenate([HD.reshape(-1), HD.reshape(-1), np.zeros(A.n - nshell)])
    set_vattr(ob, "hemd", hd_all)


def build_mug(col, spec):
    """The prisoners' enamel mug: dented, chipped, a dented rim, the handle bent a little."""
    cb = spec.CELL_BENCH
    top = cb["top"]
    Mg = Acc()
    mx, my, mz = -0.62, cb["y0"] + 0.50, top
    prof0 = [(0, 0), (0.034, 0), (0.0355, 0.003), (0.0345, 0.012), (0.0368, 0.045), (0.0382, 0.078), (0.0395, 0.0845), (0.0385, 0.0875), (0.0362, 0.0862),
             (0.0352, 0.0805), (0.0338, 0.0775), (0.032, 0.012), (0.0, 0.012)]
    prof = []
    for (r0, h0), (r1, h1) in zip(prof0[:-1], prof0[1:]):
        n = max(1, int(math.hypot(r1 - r0, h1 - h0) / 0.006))
        for q in range(n):
            prof.append((r0 + (r1 - r0) * q / n, h0 + (h1 - h0) * q / n))
    prof.append(prof0[-1])
    pd = lambda a, b: (a - b + PI) % (2 * PI) - PI

    def wob(ph, h):
        d = 0.0009 * np.sin(3 * ph + 5 * h * 40 + 1.0) + 0.0007 * np.sin(5 * ph - 2.0)
        d = d - 0.0065 * np.exp(-(pd(ph, 1.1) / 0.5) ** 2 - ((h - 0.052) / 0.022) ** 2)               # a big dent in the side
        d = d - 0.0045 * np.exp(-(pd(ph, 3.9) / 0.3) ** 2 - ((h - 0.080) / 0.011) ** 2)               # the rim knocked in
        d = d - 0.0035 * np.exp(-(pd(ph, 5.4) / 0.35) ** 2 - ((h - 0.028) / 0.016) ** 2)
        d = d + 0.0022 * np.exp(-(pd(ph, 4.2) / 0.4) ** 2 - ((h - 0.058) / 0.016) ** 2)               # and the bulge behind it
        return d

    Mg.lathe((mx, my, mz), (0, 0, 1), prof, 44, wob=wob)
    Mg.sweep(np.array([(mx + 0.0385 * math.cos(0.4), my + 0.0385 * math.sin(0.4), mz + 0.072)] + [
        (mx + (0.0385 + 0.034 * math.sin(PI * t) ** 0.8) * math.cos(0.4) + 0.003 * t, my + (0.0385 + 0.034 * math.sin(PI * t) ** 0.8) * math.sin(0.4) + 0.004 * t * t, mz + 0.072 - 0.058 * t) for t in np.linspace(0.05, 1.0, 14)]),
             0.0075, 10, ell=0.32)
    Mg.finish(col, f"{PRE}Bed_Mug", [m_enamel()], smooth=45)



def build_cell(col, spec):
    cb = spec.CELL_BENCH
    oak = m_bedwood(cb["top"])
    oak2 = mats.dark_oak("oak")
    iron = mats.wrought_iron()
    wood, ironA = Acc(), Acc()
    x0, x1, y0, y1, top = cb["x0"], cb["x1"], cb["y0"], cb["y1"], cb["top"]
    nb_ = 4
    gap = 0.007
    wd = ((y1 - y0) - gap * (nb_ - 1)) / nb_
    rng = R(311)
    for k in range(nb_):
        yc = y0 + wd / 2 + k * (wd + gap)
        plank(wood, (x0 + rng.uniform(0, 0.01), yc, top - 0.025), (x1 - rng.uniform(0, 0.01), yc, top - 0.025), wd, 0.05, r=0.0095,
              hollows=[(0.55 + rng.uniform(-0.1, 0.1), rng.normal(0, 0.02), 0.006 + 0.003 * rng.random(), 0.45, 0.07),
                       (1.9 + rng.uniform(-0.2, 0.2), rng.normal(0, 0.02), 0.004, 0.3, 0.06)],
              cup=0.0014 + 0.0012 * rng.random(), bow=0.002 * rng.normal(), seed=320 + k, ktop=8, kc=6, step=0.07, endr=0.006, jit=0.0004)
    # head-block: a wooden wedge raised at the west end
    hx0, hx1 = x0 + 0.005, x0 + 0.46
    hy0, hy1 = y0 + 0.012, y1 - 0.012
    pts = [(hx0, hy0, top), (hx1, hy0, top), (hx0, hy1, top), (hx1, hy1, top), (hx0, hy0, top + 0.135), (hx0, hy1, top + 0.135),
           (hx0 + 0.16, hy0, top + 0.105), (hx0 + 0.16, hy1, top + 0.105), (hx1, hy0, top + 0.012), (hx1, hy1, top + 0.012)]
    wood.hull(pts, 0.012)
    # iron bearers, front rail, legs, wall plates
    for xb_ in (x0 + 0.14, 0.0, x1 - 0.14):
        plank(ironA, (xb_, y0 + 0.005, top - 0.056), (xb_, y1 + 0.002, top - 0.056), 0.045, 0.0085, r=0.002, seed=int(xb_ * 100) + 400, ktop=2, step=0.1, endr=0.0025)
        plank(ironA, (xb_, y0 + 0.020, -0.006), (xb_, y0 + 0.020, top - 0.056), 0.04, 0.012, r=0.002, up=(0, 1, 0), seed=int(xb_ * 100) + 401, ktop=2, step=0.1, endr=0.0025)
        ironA.rbox(xb_ - 0.045, xb_ + 0.045, y0 - 0.010, y0 + 0.05, -0.008, 0.0, 0.002)
        ironA.rbox(xb_ - 0.04, xb_ + 0.04, y1 - 0.004, y1 + 0.0, top - 0.09, top - 0.025, 0.002)
        for zz in (top - 0.075, top - 0.045):
            bolt_head(ironA, (xb_ - 0.025, y1 - 0.004, zz), (0, -1, 0), 0.010, 0.008, 8, rng)
            bolt_head(ironA, (xb_ + 0.025, y1 - 0.004, zz), (0, -1, 0), 0.010, 0.008, 8, rng)
    plank(ironA, (x0 - 0.003, y0 - 0.006, top - 0.026), (x1 + 0.003, y0 - 0.006, top - 0.026), 0.058, 0.009, r=0.002, up=(0, -1, 0), seed=410, ktop=2, step=0.1, endr=0.0025)
    for xx in np.linspace(x0 + 0.1, x1 - 0.1, 14):
        bolt_head(ironA, (xx + rng.normal(0, 0.004), y0 - 0.0155, top - 0.026), (0, -1, 0), 0.0085, 0.006, 8, rng)
    wood.finish(col, f"{PRE}Bed_Boards", [oak], uv=((1, 0, 0), (0, 1, 0)))
    ironA.finish(col, f"{PRE}Bed_Iron", [iron])
    _safe("blanket", build_blanket, col, spec)
    _safe("mug", build_mug, col, spec)
    # ---- ring bolt in the north wall
    Rg = Acc()
    ry = spec.CELL[3]
    rx, rz = -0.92, 1.0
    bpy.context.view_layer.update()
    hh = wall_hit(rx, rz, ry - 0.25)
    ry = hh if hh is not None else ry
    Rg.lathe((rx, ry, rz), (0, -1, 0), [(0, 0), (0.05, 0), (0.05, 0.004), (0.036, 0.012), (0.02, 0.016), (0, 0.016)], 16)
    Rg.rbox(rx - 0.012, rx + 0.012, ry - 0.040, ry - 0.012, rz + 0.015, rz + 0.035, 0.003)
    Rg.torus((rx, ry - 0.026, rz - 0.020), (0, 1, 0), 0.040, 0.0085, 28, 8)
    Rg.finish(col, f"{PRE}Cell_RingBolt", [iron])
    # ---- scratches in the limewash
    build_scratches(col, spec)


def wall_hit(x, z, y_from, d=(0.0, 1.0, 0.0), maxd=0.6):
    """y of the first surface that is not ours, shooting from (x, y_from, z) along d; None when nothing is there."""
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    dv = Vector(d)
    o = Vector((x, y_from, z))
    for _ in range(6):
        ok, loc, nrm, fi, ob, mw = sc.ray_cast(dg, o, dv, distance=maxd)
        if not ok:
            return None
        if ob.name.startswith(PRE):
            o = loc + dv * 0.001
            continue
        return loc.y
    return None


def snap_acc(acc, w0, y_from):
    """Lay everything in the accumulator on the real wall face (bricks and mortar stand proud of the nominal plane)."""
    bpy.context.view_layer.update()
    for P in acc.v:
        for k in range(len(P)):
            h = wall_hit(P[k, 0], P[k, 2], y_from)
            if h is not None:
                P[k, 1] += (h - w0) - 0.0002


def _arc(cx, cy, rx, ry, a0, a1, n=10):
    return [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in np.linspace(a0, a1, n)]


GLYPHS = {
    "T": (0.7, [[(0, 1), (0.7, 1)], [(0.35, 1), (0.34, 0)]]),
    ".": (0.22, [[(0.06, 0.0), (0.075, 0.07)]]),
    "D": (0.72, [[(0, 0), (0, 1)], [(0, 1), (0.34, 1.0), (0.6, 0.86), (0.7, 0.5), (0.61, 0.14), (0.34, 0), (0, 0)]]),
    "O": (0.7, [_arc(0.35, 0.5, 0.33, 0.5, 0.3, 0.3 + 2 * PI + 0.25, 14)]),
    "Y": (0.7, [[(0, 1), (0.35, 0.52), (0.7, 1)], [(0.35, 0.52), (0.35, 0)]]),
    "L": (0.58, [[(0, 1), (0, 0), (0.55, 0)]]),
    "E": (0.62, [[(0.6, 1), (0, 1), (0, 0), (0.6, 0)], [(0, 0.5), (0.45, 0.5)]]),
    "W": (0.95, [[(0, 1), (0.18, 0), (0.46, 0.72), (0.74, 0), (0.92, 1)]]),
    "m": (0.62, [[(0, 0), (0, 0.5)], [(0, 0.42), (0.1, 0.54), (0.23, 0.44), (0.23, 0)], [(0.23, 0.42), (0.35, 0.54), (0.5, 0.42), (0.5, 0)]]),
    "P": (0.66, [[(0, 0), (0, 1), (0.42, 1), (0.6, 0.86), (0.6, 0.64), (0.42, 0.5), (0, 0.5)]]),
    "A": (0.76, [[(0, 0), (0.36, 1), (0.72, 0)], [(0.12, 0.34), (0.6, 0.34)]]),
    "R": (0.68, [[(0, 0), (0, 1), (0.44, 1), (0.62, 0.85), (0.62, 0.65), (0.44, 0.5), (0, 0.5)], [(0.3, 0.5), (0.66, 0)]]),
    "C": (0.66, [_arc(0.34, 0.5, 0.32, 0.5, 0.75, 2 * PI - 0.7, 12)]),
    "G": (0.7, [_arc(0.35, 0.5, 0.33, 0.5, 0.7, 2 * PI - 0.15, 13) + [(0.66, 0.46), (0.36, 0.46)]]),
    "H": (0.64, [[(0, 0), (0, 1)], [(0.6, 0), (0.6, 1)], [(0, 0.5), (0.6, 0.5)]]),
    "S": (0.62, [[(0.58, 0.86), (0.42, 1), (0.2, 1), (0.04, 0.86), (0.06, 0.66), (0.26, 0.54), (0.44, 0.45), (0.6, 0.3), (0.58, 0.12), (0.42, 0.0), (0.2, 0), (0.02, 0.14)]]),
    "8": (0.62, [_arc(0.31, 0.76, 0.24, 0.24, -PI / 2 + 0.3, 3 * PI / 2 + 0.3, 11), _arc(0.31, 0.27, 0.3, 0.27, PI / 2, PI / 2 + 2 * PI + 0.2, 12)]),
    "3": (0.6, [[(0.05, 0.9), (0.25, 1), (0.5, 1), (0.6, 0.85), (0.5, 0.64), (0.25, 0.54)], [(0.25, 0.54), (0.5, 0.46), (0.62, 0.3), (0.55, 0.1), (0.3, 0), (0.05, 0.1)]]),
    "0": (0.6, [_arc(0.3, 0.5, 0.28, 0.5, 0.4, 0.4 + 2 * PI + 0.2, 13)]),
    " ": (0.45, []),
}


def _densify(P, step):
    P = np.asarray(P, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return P[:1]
    n = max(2, int(s[-1] / step) + 1)
    ss = np.linspace(0, s[-1], n)
    return np.stack([np.interp(ss, s, P[:, 0]), np.interp(ss, s, P[:, 1])], -1)


def hand_strokes(txt, cx, cz, size, rot, slant, rng, wander=0.0015, jitter=0.05, space=0.28):
    """Strokes (arrays of x,z) for a line of block capitals written by one hand: each letter a little off in size, lean
    and height, the baseline drifting, the whole line turned by `rot` (never square to the brick courses)."""
    laid = []
    x = 0.0
    base = 0.0
    for ch in txt:
        w, strokes = GLYPHS.get(ch, GLYPHS[" "])
        h = 0.62 if ch == "m" else 1.0
        sx, sy = size * (1 + rng.normal(0, jitter)), size * (1 + rng.normal(0, jitter))
        base += rng.normal(0, wander)
        lean = slant + rng.normal(0, 0.05)
        ang = rng.normal(0, 0.06)
        ca, sa = math.cos(ang), math.sin(ang)
        for st in strokes:
            P = np.asarray(st, float)
            px = P[:, 0] * sx + lean * P[:, 1] * sy
            pz = P[:, 1] * sy
            qx, qz = px * ca - pz * sa, px * sa + pz * ca
            laid.append(np.stack([x + qx, base + qz], -1))
        x += (w + space + rng.normal(0, 0.05)) * size
    tot = x - space * size
    cr, sr = math.cos(rot), math.sin(rot)
    out = []
    for P in laid:
        px, pz = P[:, 0] - tot / 2, P[:, 1] - size / 2
        out.append(np.stack([cx + px * cr - pz * sr, cz + px * sr + pz * cr], -1))
    return out


def scratch_pass(S, P, w, crest, rng, chips=0.5, w0=0.0):
    """One pass of a scratch along P (x,z): a pale-lipped groove with a worn floor, uneven in width, with chipped flakes."""
    P = _densify(P, 0.0028)
    m = len(P)
    if m < 3:
        return
    T = np.gradient(P, axis=0)
    T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    N = np.stack([-T[:, 1], T[:, 0]], -1)
    wv = w * np.clip(1.0 + 0.32 * snoise(rng, m, 4), 0.35, 1.8) * (0.55 + 0.45 * np.sin(np.linspace(0.25, PI - 0.25, m)) ** 0.5)
    cl = np.clip(0.85 + 0.55 * snoise(rng, m, 3), 0.0, 1.5)
    cr = np.clip(0.85 + 0.55 * snoise(rng, m, 3), 0.0, 1.5)
    uu = np.array([-1.0, -0.72, -0.50, 0.50, 0.72, 1.0])
    hh = np.array([0.0, 1.0, 0.22, 0.22, 1.0, 0.0])
    G = np.zeros((m, 6, 3))
    for j in range(6):
        wid = wv * uu[j] * (1 + 0.25 * (uu[j] < 0) * snoise(rng, m, 5) * 0.2)
        mult = cl if uu[j] < 0 else cr
        off = crest * hh[j] * (mult if hh[j] > 0.9 else 1.0)
        G[:, j, 0] = P[:, 0] + N[:, 0] * wid
        G[:, j, 2] = P[:, 1] + N[:, 1] * wid
        G[:, j, 1] = w0 - off
    n0 = S.n
    S.add(G.reshape(-1, 3), [], 0)
    slots = (1, 1, 0, 1, 1)
    for i in range(m - 1):
        for j in range(5):
            S.f.append(((n0 + i * 6 + j, n0 + (i + 1) * 6 + j, n0 + (i + 1) * 6 + j + 1, n0 + i * 6 + j + 1), slots[j]))
    # flakes: small chipped bits of lip beside the stroke
    for _ in range(int(chips * m * 0.5)):
        i = int(rng.integers(0, m))
        sd = rng.choice([-1.0, 1.0])
        off_ = sd * wv[i] * rng.uniform(1.1, 2.4)
        c = P[i] + N[i] * off_ + T[i] * rng.normal(0, 0.002)
        sz = rng.uniform(0.0006, 0.0022)
        ang = rng.uniform(0, 2 * PI)
        k = int(rng.integers(3, 5))
        pts = [(c[0] + sz * rng.uniform(0.6, 1.3) * math.cos(ang + q * 2 * PI / k), c[1] + sz * rng.uniform(0.6, 1.3) * math.sin(ang + q * 2 * PI / k)) for q in range(k)]
        V = np.array([(px, w0 - crest * rng.uniform(0.3, 0.8), pz) for px, pz in pts])
        S.add(V, [tuple(range(k))], 1)


def scratch_line(S, P, w, crest, passes, rng, wob=0.001, hand_off=0.0012, chips=0.5, w0=0.0):
    """A stroke gone over `passes` times: each pass wanders on its own, misses the last by a hair, starts and stops raggedly."""
    base = _densify(P, 0.003)
    w, crest = w * 1.3, crest * 1.15
    for p in range(passes):
        Q = base.copy()
        m = len(Q)
        T = np.gradient(Q, axis=0)
        T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        N = np.stack([-T[:, 1], T[:, 0]], -1)
        d = wob * snoise(rng, m, 5) + (hand_off * rng.normal() if p else 0.0)
        Q = Q + N * d[:, None] + T * (rng.normal(0, 0.0012))
        a = int(rng.integers(0, max(1, int(m * 0.12)))) if p else 0
        b = m - (int(rng.integers(0, max(1, int(m * 0.15)))) if p else 0)
        if b - a < 3:
            continue
        scratch_pass(S, Q[a:b], w * (1.0 - 0.18 * p) * rng.uniform(0.85, 1.15), crest * (1.0 - 0.15 * p), rng, chips, w0)


def build_scratches(col, spec):
    S = Acc()
    w0 = spec.CELL[3]
    rng = R(777)
    # (text, x, z, size, rotation, slant, line width, crest height, passes, wobble, wander): five different hands
    hands = (("T. DOYLE", -0.30, 1.62, 0.050, 0.10, 0.03, 0.0021, 0.0011, 2, 0.0009, 0.0012),
             ("Wm. PEARCE 88", 0.14, 1.84, 0.032, -0.15, 0.24, 0.0015, 0.0007, 3, 0.0013, 0.0016),
             ("SEPT. 30", -0.78, 1.50, 0.027, 0.20, -0.10, 0.0015, 0.0006, 2, 0.0016, 0.0022),
             ("A.R.", 0.70, 1.30, 0.058, -0.07, 0.0, 0.0032, 0.0016, 3, 0.0011, 0.0009),
             ("GOD HELP", 0.18, 1.20, 0.034, 0.08, 0.06, 0.0019, 0.0009, 2, 0.0024, 0.0040))
    for txt, tx, tz, sz, rot, slant, w, crest, passes, wob, wander in hands:
        for P in hand_strokes(txt, tx, tz, sz, rot, slant, rng, wander=wander):
            scratch_line(S, P, w, crest, passes, rng, wob=wob, chips=0.6, w0=w0)
    # tally marks: four upright strokes and a slash, each group scored by a different hand
    for gx, gz, n, lean in ((-0.66, 1.30, 5, 0.10), (-0.50, 1.29, 5, -0.05), (-0.34, 1.305, 3, 0.16), (0.28, 1.40, 5, 0.03), (0.44, 1.395, 4, -0.12)):
        for k in range(min(n, 4)):
            xx = gx + k * (0.011 + rng.normal(0, 0.0018))
            ln = 0.060 + rng.normal(0, 0.006)
            ang = lean + rng.normal(0, 0.04)
            c, s_ = math.cos(ang), math.sin(ang)
            bow = rng.normal(0, 0.0025)
            P = np.array([(xx - s_ * ln / 2 * q + bow * (1 - q * q), gz + c * ln / 2 * q) for q in np.linspace(-1, 1, 8)])
            scratch_line(S, P, 0.0012, 0.0007, 2 if k % 2 == 0 else 1, rng, wob=0.0010, chips=0.5, w0=w0)
        if n == 5:
            P = np.array([(gx - 0.012 + q * 0.082, gz - 0.026 + q * 0.050 + rng.normal(0, 0.001)) for q in np.linspace(0, 1, 9)])
            scratch_line(S, P, 0.0012, 0.0007, 2, rng, wob=0.0012, chips=0.5, w0=w0)
    # wandering marks: a crude cross, an idle scrawl, a cut that goes nowhere
    scratch_line(S, np.array([(0.55, 1.55), (0.57, 1.50), (0.575, 1.45), (0.585, 1.41)]), 0.0014, 0.0008, 2, rng, wob=0.0016, w0=w0)
    scratch_line(S, np.array([(0.545, 1.51), (0.575, 1.52), (0.6, 1.515)]), 0.0014, 0.0008, 2, rng, wob=0.0016, w0=w0)
    th = np.linspace(0, 2.4 * PI, 40)
    scratch_line(S, np.stack([-0.52 + 0.03 * np.cos(th) * (1 + th / 8), 1.78 + 0.022 * np.sin(th) * (1 + th / 8)], -1), 0.0009, 0.0005, 1, rng, wob=0.0014, chips=0.2, w0=w0)
    scratch_line(S, np.array([(-0.20, 1.97), (-0.10, 1.93), (-0.02, 1.95), (0.06, 1.90), (0.15, 1.935)]), 0.0010, 0.0005, 2, rng, wob=0.0020, chips=0.3, w0=w0)
    scratch_line(S, np.array([(0.84, 1.66), (0.86, 1.58), (0.88, 1.52)]), 0.0009, 0.0005, 1, rng, wob=0.0010, chips=0.2, w0=w0)
    snap_acc(S, w0, w0 - 0.25)
    ob = S.finish(col, f"{PRE}Cell_Scratches", [m_scratch(), m_scratchlip()], smooth=80, recalc=False)


# --------------------------------------------------------------------------------------------------------- prisoners' bench
def build_bench(col, spec):
    pb = spec.PRISONERS_BENCH
    oak = mats.dark_oak("bench")
    iron = mats.wrought_iron()
    W, WB, I = Acc(), Acc(), Acc()
    ya, yb_ = pb["y0"], pb["y1"]
    rng = R(515)
    xs0, xs1 = -4.418, pb["x1"]
    plank(W, ((xs0 + xs1) / 2, ya, 0.435), ((xs0 + xs1) / 2, yb_, 0.435), xs1 - xs0, 0.052, r=0.011, up=(0, 0, 1),
          hollows=[(0.55, -0.02, 0.011, 0.24, 0.12), (1.45, 0.02, 0.013, 0.26, 0.12), (2.4, -0.01, 0.012, 0.25, 0.12), (3.35, 0.02, 0.011, 0.24, 0.12), (4.1, 0.0, 0.007, 0.2, 0.1)],
          cup=0.0016, bow=0.002, seed=516, ktop=18, step=0.035, endr=0.006, jit=0.00005, kc=7)
    plank(WB, (-4.45, ya, 0.85), (-4.45, yb_, 0.85), 0.30, 0.04, r=0.008, up=(1, 0, 0), cup=0.001, bow=0.002, seed=517, ktop=8, step=0.05, endr=0.005, jit=0.00005, kc=6)
    W.finish(col, f"{PRE}Bench_Seat", [oak], uv=((0, 1, 0), (1, 0, 1)))
    WB.finish(col, f"{PRE}Bench_Back", [oak], uv=((0, 1, 0), (1, 0, 1)))
    ys = np.linspace(ya + 0.22, yb_ - 0.22, 5)
    for k, y in enumerate(ys):
        # cast bracket: front leg with foot, arm under the seat, curved brace, upright up the back
        plank(I, (-4.056, y, 0.0), (-4.056, y, 0.405), 0.07, 0.017, r=0.004, up=(1, 0, 0), seed=520 + k, ktop=2, step=0.06, endr=0.004, jit=0.0001)
        I.rbox(-4.108, -4.004, y - 0.058, y + 0.058, -0.008, 0.006, 0.004)
        for dx_, dy_ in ((-0.04, -0.04), (0.04, -0.04), (-0.04, 0.04), (0.04, 0.04)):
            bolt_head(I, (-4.056 + dx_, y + dy_, 0.006), (0, 0, 1), 0.009, 0.007, 8, rng)
        plank(I, (-4.47, y, 0.398), (-4.056, y, 0.398), 0.07, 0.014, r=0.004, up=(0, 0, 1), seed=530 + k, ktop=2, step=0.06, endr=0.004, jit=0.0001)
        plank(I, (-4.432, y, 0.30), (-4.432, y, 0.985), 0.06, 0.014, r=0.004, up=(1, 0, 0), seed=540 + k, ktop=2, step=0.06, endr=0.004, jit=0.0001)
        jq = rng.normal(0, 0.004, 4)
        br = catmull([(-4.07, y, 0.10 + jq[0]), (-4.12 + jq[1], y, 0.17), (-4.24 + jq[2], y, 0.285 + jq[3]), (-4.41, y, 0.384)], 8)
        I.sweep(br, 0.0135, 10, ell=0.7, n0=(0, 1, 0))
        for zz in (0.55, 0.65, 0.78, 0.90):
            bolt_head(I, (-4.4175, y + rng.normal(0, 0.002), zz), (1, 0, 0), 0.0105, 0.008, 8, rng)
        bolt_head(I, (-4.40, y, 0.391), (0, 0, -1), 0.0105, 0.008, 8, rng)
        bolt_head(I, (-4.20, y, 0.391), (0, 0, -1), 0.0105, 0.008, 8, rng)
    # the rail on stanchions
    rail_x, rail_z = -4.285, pb["rail_z"]
    I.rod((rail_x, ya - 0.04, rail_z), (rail_x, yb_ + 0.04, rail_z), 0.0135, 16)
    for k, y in enumerate(np.linspace(ya + 0.05, yb_ - 0.05, 6)):
        jq = rng.normal(0, 0.003, 3)
        path = catmull([(-4.492, y, rail_z - 0.045), (-4.46, y, rail_z - 0.040 + jq[0]), (-4.38, y, rail_z - 0.030 + jq[1]), (-4.31, y, rail_z - 0.015 + jq[2])], 8)
        I.sweep(path, 0.009, 8)
        I.lathe((-4.4995, y, rail_z - 0.045), (1, 0, 0), [(0, 0), (0.038, 0), (0.038, 0.004), (0.028, 0.012), (0.015, 0.016), (0, 0.016)], 14)
        I.torus((rail_x, y, rail_z), (0, 1, 0), 0.0225, 0.0062, 18, 6)
        for dy, dz in ((0.024, 0.024), (-0.024, -0.024)):
            bolt_head(I, (-4.4835, y + dy, rail_z - 0.045 + dz), (1, 0, 0), 0.0062, 0.005, 8, rng)
    cuff(I, (rail_x, -0.92, rail_z), rng)
    I.finish(col, f"{PRE}Bench_Iron", [iron])


def cuff(I, rail_pt, rng):
    """Darby handcuff: one bracelet hanging closed on the rail, a short chain, the second bracelet hanging open below it."""
    cx, cy, cz = rail_pt
    rg, tg = 0.036, 0.0075
    zc = cz - 0.0145
    I.torus((cx, cy, zc - 0.0), (0, 1, 0), rg, tg, 30, 8, ell=1.3)                  # ring round the rail
    zl = zc - rg - 0.004                                                           # lock case at its foot
    I.rbox(cx - 0.024, cx + 0.024, cy - 0.017, cy + 0.017, zl - 0.026, zl + 0.012, 0.0055)
    for sg in (-1, 1):
        I.lathe((cx, cy + sg * 0.017, zl - 0.008), (0, sg, 0), [(0, 0), (0.0056, 0), (0.0052, 0.0035), (0, 0.004)], 8)
    I.rbox(cx - 0.006, cx + 0.006, cy - 0.005, cy + 0.005, zl - 0.040, zl - 0.020, 0.002)
    zk = zl - 0.040
    for k in range(4):                                                                # chain links
        ph = k % 2
        I.torus((cx, cy, zk - 0.016 - k * 0.030), (1, 0, 0) if ph else (0, 1, 0), 0.0175, 0.0034, 16, 6, ell=1.15)
    bz = zk - 0.016 - 3 * 0.030 - 0.018
    I.rbox(cx - 0.007, cx + 0.007, cy - 0.005, cy + 0.005, bz - 0.004, bz + 0.022, 0.002)
    # open second bracelet: two arms, the lock case, swung a little off the vertical
    ez = bz - 0.016
    I.rbox(cx - 0.024, cx + 0.024, cy - 0.017, cy + 0.017, ez - 0.034, ez + 0.0, 0.0055)
    arm = catmull([(cx + 0.017, cy, ez - 0.030), (cx + 0.040, cy, ez - 0.058), (cx + 0.046, cy, ez - 0.092), (cx + 0.030, cy, ez - 0.122), (cx + 0.004, cy, ez - 0.130)], 8)
    I.sweep(arm, 0.0070, 8, ell=1.3)
    arm2 = catmull([(cx - 0.017, cy, ez - 0.030), (cx - 0.038, cy, ez - 0.052), (cx - 0.044, cy, ez - 0.082), (cx - 0.036, cy, ez - 0.100)], 8)
    I.sweep(arm2, 0.0070, 8, ell=1.3)


# --------------------------------------------------------------------------------------------------------- the pegs, capes, helmets
HOOK_Y = [2.02, 2.34, 2.60, 2.86, 3.18]
WALL_X = -4.5
HZ = 1.80


def build_pegs(col, spec):
    pg = spec.PEGS
    oak = mats.dark_oak("oak")
    iron = mats.wrought_iron()
    W, I = Acc(), Acc()
    plank(W, (WALL_X + 0.0145, pg["y0"], HZ), (WALL_X + 0.0145, pg["y1"], HZ), 0.125, 0.029, r=0.0075, up=(1, 0, 0), cup=0.0004, bow=0.0008, seed=601, ktop=6, step=0.05, endr=0.004)
    W.finish(col, f"{PRE}Pegs_Board", [oak], uv=((0, 1, 0), (0, 0, 1)))
    rng = R(602)
    for k, y in enumerate(HOOK_Y):
        ln = 0.14 + 0.012 * (k % 2) + rng.normal(0, 0.004)
        pts = [(0.027, 0), (0.07, -0.003), (0.1, 0.0), (0.027 + ln - 0.012, 0.008), (0.027 + ln, 0.026), (0.027 + ln - 0.018, 0.043)]
        path = catmull([(WALL_X + a, y, HZ + b) for a, b in pts], 8)
        rad = np.linspace(0.0085, 0.0058, len(path))
        I.sweep(path, rad, 9)
        I.ball(path[-1], 0.0085, 10)
        I.lathe((WALL_X + 0.0285, y, HZ), (1, 0, 0), [(0, 0), (0.026, 0), (0.026, 0.0035), (0.019, 0.0075), (0.011, 0.0105), (0, 0.011)], 14)
    I.finish(col, f"{PRE}Pegs_Hooks", [iron])


def lion_head(acc, p, nrm, s=1.0, rng=None):
    """A small brass lion mask on a boss, facing along nrm."""
    nrm = unit(nrm)
    u, v, _ = basis(nrm)
    up = np.array([0, 0, 1.0])
    # boss disc
    acc.lathe(p, nrm, [(0, 0), (0.0145 * s, 0), (0.0145 * s, 0.0025 * s), (0.0115 * s, 0.0042 * s), (0, 0.0048 * s)], 16)
    # mane: ring of lumps
    for k in range(11):
        an = 2 * PI * k / 11
        c = np.asarray(p, float) + nrm * 0.0058 * s + 0.0098 * s * (math.cos(an) * u + math.sin(an) * v)
        acc.ball(c, 0.0036 * s, 6)
    # face, muzzle, nose, brow
    acc.ball(np.asarray(p, float) + nrm * 0.0075 * s, 0.0064 * s, 8, sq=0.75)
    acc.ball(np.asarray(p, float) + nrm * 0.0105 * s - up * 0.0022 * s, 0.0034 * s, 6, sq=0.8)
    for sg in (-1, 1):
        acc.ball(np.asarray(p, float) + nrm * 0.0105 * s + (0.0038 * sg) * s * u * 1.0 + up * 0.0028 * s, 0.0016 * s, 5)
        acc.ball(np.asarray(p, float) + nrm * 0.0088 * s + (0.0072 * sg) * s * u + up * 0.0058 * s, 0.0021 * s, 5)


def wall_profile(y_c, zs, half=0.34):
    """x of the wall face (bricks, tiles, the dado moulding) at heights zs near y_c: rays along -x from the room side, skipping
    everything that is ours. Then made safe for cloth: widest over a hand's width, smoothed, never below the true face."""
    bpy.context.view_layer.update()
    sc_ = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    out = np.full(len(zs), WALL_X)
    for i, z in enumerate(zs):
        for dy in np.linspace(-half, half, 5):
            o = Vector((WALL_X + 0.20, float(y_c + dy), float(z)))
            dv = Vector((-1.0, 0.0, 0.0))
            for _ in range(8):
                ok, loc, nrm, fi, ob, mw = sc_.ray_cast(dg, o, dv, distance=0.45)
                if not ok:
                    break
                if ob.name.startswith(PRE):
                    o = loc + dv * 0.001
                    continue
                out[i] = max(out[i], loc.x)
                break
    k = 3
    pad = np.concatenate([np.full(k, out[0]), out, np.full(k, out[-1])])
    mx = np.array([pad[i:i + 2 * k + 1].max() for i in range(len(out))])
    ker = np.exp(-0.5 * (np.arange(-3, 4) / 1.6) ** 2)
    ker /= ker.sum()
    sm_ = np.convolve(np.concatenate([np.full(3, mx[0]), mx, np.full(3, mx[-1])]), ker, "valid")
    return np.maximum(sm_, out)


class Cape:
    """A heavy serge police cape hung by a tape loop from its hook: one closed cloth tube, gathered small at the collar,
    widening to a deep hem in rounded organ-pipe folds (|cos| lobes: round crests, tight creases) that deepen with length."""

    def __init__(self, y, L, rng, wide=1.0, k=8, ztop=HZ - 0.10):
        self.y, self.L, self.wide, self.k, self.ztop = y, L, wide, k, ztop
        self.ph = rng.uniform(0, 2 * PI, 8)
        zs = np.linspace(ztop - L - 0.03, ztop + 0.03, 120)
        wp = wall_profile(y, zs)
        self.wz, self.wx = zs, wp

    def wallx(self, z):
        return np.interp(z, self.wz, self.wx)

    def a(self, d):
        return pchip(d, [0, 0.04, 0.12, 0.25, 0.45, 0.9], [0.060, 0.072, 0.100, 0.150, 0.205, 0.236]) * self.wide

    def b(self, d):
        return pchip(d, [0, 0.04, 0.12, 0.25, 0.45, 0.9], [0.040, 0.045, 0.052, 0.062, 0.072, 0.082])

    def amp(self, d):
        return 0.0035 + 0.090 * sm(d, 0.03, 0.55) + 0.012 * sm(d, 0.55, 0.9)

    def lobe(self, psi, d):
        """0..1: round crest (1) / crease (0) of the folds at section angle psi, distance d from the collar."""
        p = self.ph
        pw = (psi + 0.22 * (np.sin(2 * psi + p[0]) - np.sin(p[0])) + 0.10 * (np.sin(5 * psi + p[1]) - np.sin(p[1]))
              + 0.20 * sm(d, 0.0, 0.7) * (np.sin(3 * psi + p[2] + 2.2 * d) - np.sin(p[2] + 2.2 * d)))
        c = np.sin(self.k * pw / 2)
        e = 0.035
        return (np.sqrt(c * c + e) - np.sqrt(e)) / (np.sqrt(1 + e) - np.sqrt(e))

    def section(self, psi, d):
        """Positions and (base) outward directions of the shell surface at (psi, d); psi 0 is the front."""
        z = self.ztop - d
        a, b = self.a(d), self.b(d)
        l = self.lobe(psi, d)
        env = (0.55 + 0.45 * sm(np.cos(psi), -1.0, 0.1)) * (0.85 + 0.15 * np.sin(psi * 2 + self.ph[3]))
        f = self.amp(d) * (l - 0.3) * env
        xc = self.wallx(z) + 0.0078 + b + 0.55 * self.amp(d)
        X, Y = xc + b * np.cos(psi), a * np.sin(psi)
        nx, ny = np.cos(psi) / b, np.sin(psi) / a
        nl = np.hypot(nx, ny)
        X = X + f * nx / nl
        Y = Y + f * ny / nl
        X = np.maximum(X, self.wallx(z) + 0.0078)
        return np.stack([X, self.y + Y, z], -1), l, xc


def _surf_normals(T, sign=-1.0):
    """Outward normals of a grid whose first axis runs round the section (counter-clockwise from above) and whose second
    runs from the top of the cloth downward (sign -1) or upward (sign +1)."""
    Tp = np.roll(T, -1, axis=0) - np.roll(T, 1, axis=0)
    Td = np.gradient(T, axis=1)
    N = sign * np.cross(Tp, Td)
    return N / np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)


def stitch_ring(acc, T, N, j, every=2, length=0.0042, wid=0.00045, lift=0.0010):
    """A row of running stitches along grid row j of T (round the section): small raised diamonds of thread."""
    n = T.shape[0]
    for i in range(0, n, every):
        p, nn = T[i, j], N[i, j]
        tg = T[(i + 1) % n, j] - T[(i - 1) % n, j]
        tg = tg / max(np.linalg.norm(tg), 1e-9)
        sd = np.cross(nn, tg)
        sd = sd / max(np.linalg.norm(sd), 1e-9)
        c = p + nn * lift
        V = np.array([c - tg * length / 2, c + sd * wid + nn * 0.0004, c + tg * length / 2, c - sd * wid + nn * 0.0004])
        acc.add(V, [(0, 1, 2, 3)], 0)


def build_cape(col, idx, y, rng, L, mat_serge, mat_brass, mat_lining, wide=1.0, flare=1.0, k=8):
    cs = Cape(y, L, rng, wide, k)
    npsi, nd = 150, 96
    psi = np.linspace(0, 2 * PI, npsi, endpoint=False)[:, None] * np.ones((1, nd))
    sv = np.linspace(0, 1, nd) ** 1.15
    Lpsi = cs.L + 0.010 * (cs.lobe(psi[:, :1], cs.L) - 0.5)                       # crests hang a little lower: an even-ish hem
    d = sv[None, :] * Lpsi
    pos, lobe, xc = cs.section(psi, d)
    # hem: a turned, stitched edge: a low bead at the very hem
    hb = 0.0016 * sm(d, cs.L - 0.030, cs.L - 0.012) * (1 - sm(d, cs.L - 0.010, cs.L + 0.01))
    Nb = _surf_normals(pos)
    pos = pos + Nb * hb[..., None]
    # the neck: the cloth closes over the top in a soft dome (rows run from the centre of the cap out to the collar)
    cen = np.stack([xc[:, :1], np.full((npsi, 1), y), np.full((npsi, 1), cs.ztop)], -1)
    capf = np.array([0.04, 0.45, 0.78, 0.94])
    caph = np.array([0.0062, 0.0066, 0.0052, 0.0022])
    caps_ = []
    for f_, h_ in zip(capf, caph):
        q = cen[:, 0] + (pos[:, 0] - cen[:, 0]) * f_
        q = q.copy()
        q[:, 2] = cs.ztop + h_
        caps_.append(q)
    T = np.concatenate([np.stack(caps_, axis=1), pos], axis=1)
    NR = T.shape[1]
    N = _surf_normals(T)
    dd = np.concatenate([np.zeros((npsi, 4)), d], axis=1)
    th = 0.0036 + 0.0026 * sm(dd, cs.L - 0.05, cs.L - 0.01)
    B = T - N * th[..., None]
    A = Acc()
    A.shell(T, B, cu=True, slots=(0, 1, 0))
    nsh = A.n
    # collar: a flat turned-down band lying over the top 55 mm of the cloth, with a rounded fold at its top edge
    jc = 4 + int(np.searchsorted(sv * cs.L, 0.055))
    rowsc = np.arange(2, jc + 1)
    Tc = T[:, rowsc] + N[:, rowsc] * 0.0040
    Bc = T[:, rowsc] + N[:, rowsc] * 0.0006
    # the fold at the top edge rolls over and the lower edge lifts a hair
    nr_ = len(rowsc)
    ramp = np.linspace(0, 1, nr_)
    Tc = Tc + N[:, rowsc] * (0.0022 * (1 - sm(ramp, 0.0, 0.25)) + 0.0016 * sm(ramp, 0.8, 1.0))[None, :, None]
    A.shell(Tc, Bc, cu=True, slots=(0, 0, 0))
    # stitching: collar lower edge, hem, a row up the cloth's front seam, and the tape loop's sewing
    Th = Acc()
    stitch_ring(Th, T, N, jc + 2, every=2)
    jh = 4 + int(np.argmin(np.abs(sv * cs.L - (cs.L - 0.016))))
    stitch_ring(Th, T, N, jh, every=1, length=0.0048)
    for j in range(4 + int(np.searchsorted(sv * cs.L, 0.07)), NR - 4, 3):               # the front seam, running down the centre crease
        p, nn = T[0, j], N[0, j]
        tg = (T[0, j + 1] - T[0, j - 1])
        tg = tg / max(np.linalg.norm(tg), 1e-9)
        sd = np.cross(nn, tg)
        sd /= max(np.linalg.norm(sd), 1e-9)
        for sg in (-1, 1):
            c = p + nn * 0.0005 + sd * sg * 0.004
            Th.add(np.array([c - tg * 0.0036, c + sd * 0.0004 + nn * 0.0003, c + tg * 0.0036, c - sd * 0.0004 + nn * 0.0003]), [(0, 1, 2, 3)], 0)
    # hem tint for damp and mud, wear lobes
    hk = np.concatenate([np.zeros((npsi, 4)), sm(d, cs.L - 0.32, cs.L - 0.02) * (0.65 + 0.35 * np.sin(psi * 5 + cs.ph[4]))], axis=1)
    lb = np.concatenate([np.full((npsi, 4), 0.2), lobe], axis=1)
    Aob = A.finish(col, f"{PRE}Cape{idx}_Serge", [mat_serge, mat_lining], smooth=70)
    nshell_v = nsh
    # per-vertex attributes: shell T rows then B rows (same values), then the collar's T and B
    def two(arr):
        return np.concatenate([arr.reshape(-1), arr.reshape(-1)])
    hkc = hk[:, rowsc]
    lbc = lb[:, rowsc]
    set_vattr(Aob, "hemk", np.concatenate([two(hk), two(hkc * 0)]))
    set_vattr(Aob, "lobe", np.concatenate([two(lb), two(lbc)]))
    Th.finish(col, f"{PRE}Cape{idx}_Thread", [m_thread()], smooth=30)
    # brass: two lion-head clasps either side of the front seam joined by a chain
    Bz = Acc()
    clasp = []
    jcl = int(np.searchsorted(rowsc, 4 + 3))
    zr = 4 + int(np.searchsorted(sv * cs.L, 0.028))
    for sg in (1, -1):
        ii = int(round((0.55 if sg > 0 else -0.55) / (2 * PI) * npsi)) % npsi
        p = T[ii, zr] + N[ii, zr] * 0.0066
        nfa = unit(N[ii, zr] * 0.9 + np.array([1.0, 0, 0]) * 0.35)
        lion_head(Bz, p, nfa, 1.0)
        clasp.append(p + nfa * 0.006)
    Bz.finish(col, f"{PRE}Cape{idx}_Lions", [mat_brass])
    Ch = Acc()
    ia = int(round(0.55 / (2 * PI) * npsi))
    arc_ = [T[(-q) % npsi, zr] + N[(-q) % npsi, zr] * 0.0092 for q in range(ia, 0, -1)] + [T[q % npsi, zr] + N[q % npsi, zr] * 0.0092 for q in range(0, ia + 1)]
    arc_ = np.array([clasp[1]] + arc_ + [clasp[0]]) if np.linalg.norm(arc_[0] - clasp[1]) < np.linalg.norm(arc_[0] - clasp[0]) else np.array([clasp[0]] + arc_ + [clasp[1]])
    chain_path(Ch, arc_, 0.010, 0.0016)
    Ch.finish(col, f"{PRE}Cape{idx}_ClaspChain", [mats.wrought_iron()], smooth=60)
    # the tape loop: a flat serge tape over the hook shaft, its two legs sewn to the back of the neck
    Lp = Acc()
    hx = WALL_X + 0.098
    wl = 0.0125
    ys_ = 0.0185
    zb = cs.ztop + 0.0068
    zl = HZ - 0.001
    rv = 0.0127
    path2 = [(-ys_, z_) for z_ in np.linspace(zb, zl, 8)[:-1]] + [(-ys_ * math.cos(a_), zl + rv * math.sin(a_)) for a_ in np.linspace(0, PI, 14)] \
        + [(ys_, z_) for z_ in np.linspace(zl, zb, 8)[1:]]
    P3 = np.array([(hx, y + oy, oz) for oy, oz in path2])
    nl_ = len(P3)
    tg = np.gradient(P3, axis=0)
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([np.zeros(nl_), tg[:, 2], -tg[:, 1]], -1)                      # in the y-z plane, square to the tape
    Tt_ = np.zeros((nl_, 3, 3))
    Bt_ = np.zeros((nl_, 3, 3))
    for q, xo in enumerate((-wl / 2, 0.0, wl / 2)):
        Tt_[:, q] = P3 + nrm * 0.0016 + np.array([xo, 0, 0])
        Bt_[:, q] = P3 - nrm * 0.0016 + np.array([xo, 0, 0])
    Lp.shell(Tt_, Bt_, slots=(0, 0, 0))
    Lp.finish(col, f"{PRE}Cape{idx}_Loop", [mat_serge], smooth=60)
    return cs


HELM = dict(Rx=0.124, Ry=0.100, H=0.176)


def hel_k(t):
    """Radial fraction of the helmet at height fraction t: straight sides, a rounded high crown, not a point."""
    t = np.clip(np.asarray(t, float), 0.0, 1.0)
    return (1.0 - t ** 5.0) ** 0.4545


def helmet(col, idx, y, rng, mat_serge, mat_leather, mat_cork, mat_plate, wear=0.4, dent=False, number="142"):
    """1880s Metropolitan Police helmet, about its own origin (base centre, front +x): cork body under dark blue cloth with the
    front and back seams, a rounded crown with a small metal rose, a leather band, front and back peaks edged in rolled leather,
    side bosses, and the eight-pointed Brunswick star plate (stepped, faceted rays, a crowned top, a round centre with H and the number)."""
    Rx, Ry_, H = HELM["Rx"], HELM["Ry"], HELM["H"]
    ph = rng.uniform(0, 6, 5)
    nu, nv = 112, 52
    th = np.linspace(0, 2 * PI, nu, endpoint=False)[:, None] * np.ones((1, nv))
    tt = np.ones((nu, 1)) * (np.linspace(0, 1, nv)[None, :] ** 0.9) * 0.985
    zz = tt * H
    k = hel_k(tt)
    # cloth tension: soft wrinkles; the two seams (front and back) raised as welts, fading under the plate and above the band
    sinth = np.abs(np.sin(th))
    wel = 0.0026 * np.exp(-((sinth * Ry_ * k) / 0.0048) ** 2) * sm(zz, 0.030, 0.042)
    zs = 0.100
    wel = wel * (1 - (np.cos(th) > 0) * (1 - sm(np.abs(zz - zs), 0.048, 0.060)))
    wr = 0.0006 * np.sin(5 * th + ph[0] + 12 * tt) + 0.0005 * np.sin(3 * th + ph[1] - 7 * tt)
    dentv = 0.0
    if dent:                                                       # a knock in the left side of the dome
        dentv = -0.0075 * np.exp(-(((th - 1.9 + PI) % (2 * PI) - PI) / 0.42) ** 2 - ((tt - 0.58) / 0.2) ** 2)
    skew = 0.0055 * tt ** 2 * (1 if dent else -0.4)
    rx = Rx * k + wel * (np.abs(np.cos(th)) > 0.0) + wr + dentv
    ry = Ry_ * k + wel * 0.0 + wr + dentv
    bead = 0.0030 * np.exp(-(zz / 0.006) ** 2)                      # the turned cloth bead at the lower edge
    X = (rx + bead) * np.cos(th) + skew
    Y = (ry + bead) * np.sin(th)
    # the seams are welts along the sagittal plane: lift them along the surface (x) at theta 0 / pi, not sideways
    T = np.stack([X, Y, zz], -1)
    # close the crown over with a soft dome (rows run up, then in)
    capf = np.array([0.72, 0.42, 0.12])
    caph = np.array([0.0012, 0.0022, 0.0027])
    zt = float(zz[0, -1])
    caps_ = []
    for f_, h_ in zip(capf, caph):
        q = T[:, -1].copy()
        q[:, 0] = q[:, 0] * f_
        q[:, 1] = q[:, 1] * f_
        q[:, 2] = zt + h_
        caps_.append(q)
    T = np.concatenate([T, np.stack(caps_, axis=1)], axis=1)
    N = _surf_normals(T, +1.0)
    inw = 0.0065
    B = T - N * inw
    A = Acc()
    A.shell(T, B, cu=True, slots=(0, 1, 0))
    # ---- sweat band inside (leather)
    L_ = Acc()
    thb = np.linspace(0, 2 * PI, nu, endpoint=False)
    zb = np.linspace(0.002, 0.050, 4)
    kb = hel_k(zb / H)
    ib = np.stack([((Rx * kb[None, :] - inw - 0.0012) * np.cos(thb)[:, None]), ((Ry_ * kb[None, :] - inw - 0.0012) * np.sin(thb)[:, None]), np.ones((nu, 1)) * zb[None, :]], -1)
    ib2 = np.stack([((Rx * kb[None, :] - inw - 0.0048) * np.cos(thb)[:, None]), ((Ry_ * kb[None, :] - inw - 0.0048) * np.sin(thb)[:, None]), np.ones((nu, 1)) * zb[None, :]], -1)
    L_.shell(ib, ib2, cu=True, slots=(0, 0, 0))
    # ---- outer band (leather), with a rolled top edge
    zb2 = np.linspace(0.0035, 0.029, 6)
    kb2 = hel_k(zb2 / H)
    bd = 0.0030 * np.exp(-(zb2 / 0.006) ** 2)                       # the cloth's own bead at the lower edge, which the band must clear
    ob_ = np.stack([((Rx * kb2[None, :] + bd[None, :] + 0.0062) * np.cos(thb)[:, None]), ((Ry_ * kb2[None, :] + bd[None, :] + 0.0062) * np.sin(thb)[:, None]), np.ones((nu, 1)) * zb2[None, :]], -1)
    ob2 = np.stack([((Rx * kb2[None, :] + bd[None, :] + 0.0020) * np.cos(thb)[:, None]), ((Ry_ * kb2[None, :] + bd[None, :] + 0.0020) * np.sin(thb)[:, None]), np.ones((nu, 1)) * zb2[None, :]], -1)
    L_.shell(ob_, ob2 - np.array([0, 0, 0]) * 0, cu=True, slots=(0, 0, 0))
    # the top edge rolled: a bead all round
    phr = np.arange(8) * 2 * PI / 8
    rrd = 0.0026
    ctr = np.stack([(Rx * float(hel_k(0.029 / H)) + 0.0052) * np.cos(thb), (Ry_ * float(hel_k(0.029 / H)) + 0.0052) * np.sin(thb), np.full(nu, 0.0292)], -1)
    radial = np.stack([np.cos(thb) / Rx, np.sin(thb) / Ry_, np.zeros(nu)], -1)
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    Rg = ctr[:, None, :] + rrd * (np.cos(phr)[None, :, None] * radial[:, None, :] + np.sin(phr)[None, :, None] * np.array([0, 0, 1.0])[None, None, :])
    L_.tube_closed(Rg)
    # ---- peaks: front short and dipped, back long and flatter; each with a rolled leather edge
    nr = 7
    rr = np.linspace(0, 1, nr)
    pk_T = np.zeros((nu, nr, 3))
    pk_B = np.zeros((nu, nr, 3))
    edge_c = np.zeros((nu, 3))
    edge_o = np.zeros((nu, 3))
    kk0 = float(hel_k(0.003 / H))
    pf = 1.0 + 0.1 * (idx % 2)
    for j, t_ in enumerate(thb):
        c = math.cos(t_)
        ext = 0.011 + 0.030 * pf * max(0.0, c) ** 1.4 + 0.048 * max(0.0, -c) ** 1.6
        bx, by = (Rx * kk0 + 0.0046) * math.cos(t_), (Ry_ * kk0 + 0.0046) * math.sin(t_)
        nx_, ny_ = math.cos(t_) / Rx, math.sin(t_) / Ry_
        nl = math.hypot(nx_, ny_)
        nx_, ny_ = nx_ / nl, ny_ / nl
        for i_, r_ in enumerate(rr):
            dz = -0.007 * (r_ * ext / 0.05) ** 1.2 if c > 0 else 0.0045 * (r_ * ext / 0.05) ** 1.3
            pk_T[j, i_] = (bx + nx_ * ext * r_, by + ny_ * ext * r_, 0.0016 + dz + 0.0030)
            pk_B[j, i_] = (bx + nx_ * ext * r_, by + ny_ * ext * r_, 0.0016 + dz - 0.0016)
        edge_c[j] = pk_T[j, -1] - np.array([0, 0, 0.0023])
        edge_o[j] = (nx_, ny_, 0.0)
    L_.shell(pk_T, pk_B, cu=True, slots=(0, 0, 0))
    phs = np.arange(8) * 2 * PI / 8
    Rg = edge_c[:, None, :] + 0.0027 * (np.cos(phs)[None, :, None] * edge_o[:, None, :] * 0.8 + np.sin(phs)[None, :, None] * np.array([0, 0, 1.0])[None, None, :])
    L_.tube_closed(Rg)
    # ---- the metal: rose top, star plate, bosses
    Bz = Acc()
    ztop = zt + 0.0027
    Bz.lathe((0, 0, ztop - 0.0015), (0, 0, 1), [(0, 0), (0.030, 0), (0.0318, 0.0035), (0.0285, 0.0070), (0.019, 0.0105), (0.0095, 0.0145), (0.0065, 0.0180), (0.0085, 0.0208), (0.005, 0.0232), (0, 0.0240)], 28,
             wob=lambda ph_, h: 0.0024 * np.cos(10 * ph_) * (1 - sm(h, 0.0, 0.012)) * sm(h, 0.0, 0.003) + 0.0)
    for kq in range(10):
        a_ = 2 * PI * kq / 10
        Bz.ball((0.0215 * math.cos(a_), 0.0215 * math.sin(a_), ztop - 0.0015 + 0.0045), 0.0022, 6)

    def fx(u_, v_):
        t_ = v_ / H
        kk = float(hel_k(t_))
        r0 = Ry_ * kk
        sn = float(np.clip(u_ / max(r0, 1e-4), -0.98, 0.98))
        return Rx * kk * math.sqrt(1 - sn * sn)

    def surf(u_, v_, off):
        """A point on the cloth at lateral u_, height v_, pushed `off` along the surface normal."""
        e = 1e-4
        dxu = (fx(u_ + e, v_) - fx(u_ - e, v_)) / (2 * e)
        dxv = (fx(u_, v_ + e) - fx(u_, v_ - e)) / (2 * e)
        n = unit(np.array([1.0, -dxu, -dxv]))
        return np.array([fx(u_, v_), u_, v_]) + n * off

    # star: 8 points, long tips and deep valleys; three stepped layers of rays, the top ones faceted
    ns = 96
    angs = np.linspace(0, 2 * PI, ns, endpoint=False)

    def star_r(Ro, Ri):
        pts = []
        for q in range(16):
            a_ = PI / 2 + q * PI / 8
            pts.append((Ro if q % 2 == 0 else Ri) * np.array([math.cos(a_), math.sin(a_)]))
        rs = np.zeros(ns)
        for j, a_ in enumerate(angs):
            uu_ = np.array([math.cos(a_), math.sin(a_)])
            for q in range(16):
                A_, B_ = pts[q], pts[(q + 1) % 16]
                den = uu_[0] * (B_[1] - A_[1]) - uu_[1] * (B_[0] - A_[0])
                if abs(den) < 1e-12:
                    continue
                r_ = (A_[0] * B_[1] - A_[1] * B_[0]) / den
                t_ = np.dot(uu_ * r_ - A_, B_ - A_) / np.dot(B_ - A_, B_ - A_)
                if r_ > 0 and -1e-9 <= t_ <= 1 + 1e-9:
                    rs[j] = r_
                    break
        return rs

    def star_layer(Ro, Ri, lift, thick, facet, dome):
        rs = star_r(Ro, Ri)
        nrad = 4
        Ts, Bs = np.zeros((ns, nrad, 3)), np.zeros((ns, nrad, 3))
        for j, a_ in enumerate(angs):
            for i_ in range(nrad):
                s_ = i_ / (nrad - 1)
                u_, v_ = rs[j] * math.cos(a_) * s_, zs + rs[j] * math.sin(a_) * s_
                h = lift + dome * (1 - s_ ** 2) + facet * math.cos(8 * (a_ - PI / 2)) * s_
                Ts[j, i_] = surf(u_, v_, h + thick)
                Bs[j, i_] = surf(u_, v_, h)
        Bz.shell(Ts, Bs, cu=True, slots=(0, 0, 0))

    star_layer(0.046, 0.0205, 0.0018, 0.0016, 0.0, 0.0)
    star_layer(0.040, 0.0178, 0.0036, 0.0015, 0.0007, 0.0008)
    star_layer(0.0325, 0.0145, 0.0054, 0.0014, 0.0010, 0.0014)
    # the garter: a ring round the centre disc, the disc, and the lettering
    cpt = surf(0.0, zs, 0.0)
    nrm_c = unit(np.array([1.0, 0, 0]))
    Bz.torus(cpt + nrm_c * 0.0090, (1, 0, 0), 0.0180, 0.0014, 36, 6)
    Bz.lathe(cpt + nrm_c * 0.0072, (1, 0, 0), [(0, 0), (0.0175, 0), (0.0175, 0.0012), (0.0150, 0.0024), (0, 0.0030)], 28)
    for txt, sz, dz_ in (("H", 0.0092, 0.0042), (number, 0.0048, -0.0060)):
        tm = text_mesh(txt, sz, 0.0007, 0.0)
        with Bz.at(Tm(cpt[0] + 0.0107, 0.0, zs + dz_) @ np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])):
            Bz.import_mesh(tm)
        bpy.data.meshes.remove(tm)
    # the crown over the top ray
    cb_v = zs + 0.046 - 0.0060
    co = surf(0.0, cb_v, 0.0036)
    tgv = unit(np.array([(fx(0, cb_v + 1e-3) - fx(0, cb_v - 1e-3)) / 2e-3, 0, 1.0]))
    nrm_ = unit(np.cross(np.array([0, 1.0, 0]), tgv))
    nrm_ = nrm_ if nrm_[0] > 0 else -nrm_
    poly = [(-0.0135, 0.0), (0.0135, 0.0), (0.0132, 0.0062), (0.0145, 0.0138), (0.0072, 0.0108), (0.0, 0.0162), (-0.0072, 0.0108), (-0.0145, 0.0138), (-0.0132, 0.0062)]
    Bz.prism(poly, co, np.array([0, 1.0, 0]), tgv, nrm_, 0.0016, r=0.0002)
    for u_, v_ in ((-0.0145, 0.0152), (0.0, 0.0178), (0.0145, 0.0152)):
        Bz.ball(co + np.array([0, 1.0, 0]) * u_ + tgv * v_ + nrm_ * 0.0008, 0.0021, 6)
    xpoly = [(-0.0012, 0.0172), (0.0012, 0.0172), (0.0012, 0.0205), (0.0040, 0.0205), (0.0040, 0.0222), (0.0012, 0.0222), (0.0012, 0.0240), (-0.0012, 0.0240), (-0.0012, 0.0222), (-0.0040, 0.0222), (-0.0040, 0.0205), (-0.0012, 0.0205)]
    Bz.prism(xpoly, co, np.array([0, 1.0, 0]), tgv, nrm_, 0.0014, r=0.0002)
    # side bosses for the chin chain, and a pair of small ventilators
    boss = {}
    for sg in (1, -1):
        zsb = 0.056
        kk = float(hel_k(zsb / H))
        c0 = np.array([0.0, sg * (Ry_ * kk + 0.0004), zsb])
        Bz.lathe(c0, (0, sg, 0), [(0, 0), (0.0125, 0), (0.0125, 0.003), (0.0095, 0.0055), (0.0045, 0.0072), (0, 0.0075)], 14)
        boss[sg] = c0 + np.array([0, sg * 0.0075, 0])
        zv = 0.122
        kv = float(hel_k(zv / H))
        Bz.lathe(np.array([0.0, sg * (Ry_ * kv + 0.0002), zv]), (0, sg, 0), [(0, 0), (0.0055, 0), (0.0055, 0.0014), (0.0038, 0.0022), (0, 0.0022)], 12)
    A.finish(col, f"{PRE}Helmet{idx}_Shell", [mat_serge, mat_cork], smooth=70)
    L_.finish(col, f"{PRE}Helmet{idx}_Leather", [mat_leather], smooth=60)
    Bz.finish(col, f"{PRE}Helmet{idx}_Brass", [mat_plate], smooth=50)
    return dict(Ry=Ry_, Rx=Rx, H=H, kf=hel_k, boss=boss)




def build_pegs_items(col, spec):
    brass, leather, cork = m_brass(), m_leather(), m_cork()
    plate = m_plate()
    capem = m_serge_cape()
    # two capes on the end hooks
    _safe("cape1", build_cape, col, 1, HOOK_Y[0], R(901), 0.80, capem, brass, capem, 1.0, 1.0, 8)
    _safe("cape2", build_cape, col, 2, HOOK_Y[4], R(902), 0.74, capem, brass, capem, 0.92, 1.1, 9)
    # helmets hang on their chin chains from the second and fourth hooks
    for k, hy in ((1, HOOK_Y[1]), (2, HOOK_Y[3])):
        _safe(f"helmet{k}", build_helmet_hung, col, k, hy, R(910 + k), m_serge_helmet(k), leather, cork, plate)
    _safe("belt", build_belt, col, HOOK_Y[2], R(920), leather, brass)


def build_helmet_hung(col, k, hy, rng, serge, leather, cork, plate):
    """Hung from the hook by its chin chain: the chain runs up from each side boss over the cloth and meets over the hook, so the
    helmet hangs a little below the hook and turned as it came to rest. Number 1 is the kept one, number 2 is battered."""
    before = set(col.objects)
    info = helmet(col, k, hy, rng, serge, leather, cork, plate, wear=[0.3, 0.8][k - 1], dent=(k == 2), number=["187", "142"][k - 1])
    made = [o for o in col.objects if o not in before]
    yaw = [0.10, -0.30][k - 1]
    pitch = [-0.07, 0.05][k - 1]
    roll = [0.02, -0.05][k - 1]
    hz = [1.505, 1.497][k - 1]
    hx = WALL_X + [0.205, 0.209][k - 1]
    M = Tm(hx, hy + [0.0, 0.004][k - 1], hz) @ Rz(yaw) @ Ry(pitch) @ Rx(roll)
    mw = Matrix(M.tolist())
    for o in made:
        o.matrix_world = mw
    Ry_, Rx_, H = info["Ry"], info["Rx"], info["H"]
    Minv = np.linalg.inv(M)
    apex_w = np.array([WALL_X + 0.140, hy, HZ + 0.0085 + 0.0021 + 0.0075])
    Ch = Acc()
    for sg in (1, -1):
        ap = apex_w + np.array([0, sg * 0.0035, 0])
        apl = (Minv @ np.append(ap, 1.0))[:3]
        b0 = info["boss"][sg] + np.array([0, sg * 0.0030, 0.0])
        # hug the cloth up the side, then leave it in a straight run to the hook
        best = None
        for tdep in np.arange(0.40, 0.97, 0.01):
            zd = tdep * H
            pd_ = np.array([0.0, sg * (Ry_ * float(hel_k(tdep)) + 0.0072), zd])
            ok = True
            for q in np.linspace(0, 1, 24):
                p = pd_ + (apl - pd_) * q
                t_ = p[2] / H
                if t_ >= 1.0:
                    continue
                kk = float(hel_k(max(t_, 0.0)))
                ell = math.sqrt((p[0] / (Rx_ * kk + 1e-9)) ** 2 + (p[1] / (Ry_ * kk + 1e-9)) ** 2)
                if ell < 1.04:
                    ok = False
                    break
            if ok:
                best = tdep
                break
        tdep = best if best is not None else 0.97
        ts = np.linspace(0.056 / H, tdep, 9)
        hug = [np.array([0.0, sg * (Ry_ * float(hel_k(t_)) + 0.0072), t_ * H]) for t_ in ts]
        pts_l = np.array([b0] + hug[1:] + [apl])
        pts_w = (M @ np.concatenate([pts_l, np.ones((len(pts_l), 1))], axis=1).T).T[:, :3]
        chain_path(Ch, pts_w, 0.0125, 0.0021)
    Ch.finish(col, f"{PRE}Helmet{k}_ChainL", [mats.wrought_iron()], smooth=60)
    return info


def closed_tube(acc, P, nrm, wire, seg=8, slot=0):
    """A round bar swept round the closed curve P (m x 3) lying in the plane with normal nrm (a ring, a link)."""
    P = np.asarray(P, float)
    nrm = unit(nrm)
    T = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    rad = np.cross(T, nrm)
    rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-12)
    ph = np.arange(seg) * 2 * PI / seg
    Rg = P[:, None, :] + wire * (np.cos(ph)[None, :, None] * rad[:, None, :] + np.sin(ph)[None, :, None] * nrm[None, None, :])
    acc.tube_closed(Rg, slot)


def stadium(c, a_ax, b_ax, hw, hh, rc, n=10):
    """Points round a rounded rectangle centred c, half-width hw along a_ax, half-height hh along b_ax, corner radius rc."""
    a_ax, b_ax = unit(a_ax), unit(b_ax)
    pts = []
    for (sx, sy, a0) in ((1, 1, 0.0), (-1, 1, PI / 2), (-1, -1, PI), (1, -1, 3 * PI / 2)):
        cx, cy = sx * (hw - rc), sy * (hh - rc)
        for q in np.linspace(0, PI / 2, n, endpoint=False):
            pts.append((cx + rc * math.cos(a0 + q), cy + rc * math.sin(a0 + q)))
    pts = np.array(pts)
    return np.asarray(c, float) + pts[:, 0:1] * a_ax + pts[:, 1:2] * b_ax


def strap_section(wh, t, n=14):
    ph = np.arange(n) * 2 * PI / n
    c, s_ = np.cos(ph), np.sin(ph)
    return wh * np.sign(c) * np.abs(c) ** 0.2, (t / 2) * np.sign(s_) * np.abs(s_) ** 0.55


def build_belt(col, hy, rng, leather, brass):
    """The constable's belt slung on its hook: the doubled strap folded over the bottom bar of a hanging ring, a brass buckle with
    its tongue, holes and prong, stitched edges, a keeper, a lantern-ring through the bottom bend, the bull's-eye lantern on a
    shackle, and a whistle on its chain. All dimensions in metres; every part touches what carries it."""
    wx = WALL_X
    hx = wx + 0.098
    t_, wh = 0.0045, 0.0195
    # ---- ring on the hook: a rounded rectangle hanging on the shaft
    hw_r, hh_r, wire_r = 0.026, 0.020, 0.0030
    zring = HZ + 0.0088 - hh_r + wire_r
    Bz = Acc()
    closed_tube(Bz, stadium((hx, hy, zring), (0, 1, 0), (0, 0, 1), hw_r, hh_r, 0.011), (1, 0, 0), wire_r, 8)
    zbar = zring - hh_r                                   # the bar the strap folds over
    ru = wire_r + t_ / 2 + 0.0022
    # ---- the strap's centre line in the x-z plane (closed): front leg up, over the bar, back leg down, round the bottom
    def xf(z):
        return hx + ru + 0.016 * sm(-(z - zbar), 0.03, 0.40)

    def xb(z):
        return hx - ru - 0.006 * sm(-(z - zbar), 0.03, 0.40)

    z_end = HZ - 0.446
    zs_ = np.linspace(z_end, zbar, 120)
    front = np.stack([xf(zs_), zs_], -1)                     # bottom -> top along the front
    al = np.linspace(0, PI, 24)[1:-1]
    top = np.stack([hx + ru * np.cos(al), zbar + ru * np.sin(al)], -1)
    back = np.stack([xb(zs_[::-1]), zs_[::-1]], -1)          # top -> bottom
    gcx, grad = (xf(z_end) + xb(z_end)) / 2, (xf(z_end) - xb(z_end)) / 2
    be = np.linspace(PI, 2 * PI, 24)[1:-1]
    bot = np.stack([gcx + grad * np.cos(be) * -1.0, z_end + grad * np.sin(be) * 1.0], -1)
    bot = np.stack([gcx + grad * np.cos(np.linspace(PI, 2 * PI, 24)[1:-1]), z_end + grad * np.sin(np.linspace(PI, 2 * PI, 24)[1:-1])], -1)
    path = np.concatenate([front, top, back, bot])           # closed loop, ordered front-up, over, back-down, bottom (back -> front)
    # arc-length resample
    seg = np.linalg.norm(np.diff(np.vstack([path, path[:1]]), axis=0), axis=1)
    sc = np.concatenate([[0.0], np.cumsum(seg)])
    L_tot = sc[-1]
    m = int(L_tot / 0.0026)
    ss = np.linspace(0, L_tot, m, endpoint=False)
    ext = np.vstack([path, path[:1]])
    P2 = np.stack([np.interp(ss, sc, ext[:, 0]), np.interp(ss, sc, ext[:, 1])], -1)
    Tg = np.roll(P2, -1, axis=0) - np.roll(P2, 1, axis=0)
    Tg /= np.maximum(np.linalg.norm(Tg, axis=1, keepdims=True), 1e-12)
    Nn = np.stack([-Tg[:, 1], Tg[:, 0]], -1)                 # normal in the x-z plane (outward on the front leg: +x when travelling up)
    cy_, cn_ = strap_section(wh, t_, 14)
    # creases: transverse wrinkles that grow at the bends, long lazy wrinkles, a worn bow
    rngb = R(951)
    curv = np.abs(np.gradient(np.unwrap(np.arctan2(Tg[:, 1], Tg[:, 0]))))
    curv = curv / max(curv.max(), 1e-9)
    amp = 0.0007 + 0.0016 * np.clip(curv * 8, 0, 1) + 0.0007 * np.clip(0.5 + snoise(rngb, m, 12), 0, 1.6)
    lam = 0.012 + 0.010 * (0.5 + 0.5 * np.sin(ss * 40))
    ph1 = rngb.uniform(0, 6, 3)
    Rg = np.zeros((m, 14, 3))
    for q in range(14):
        wr = amp * np.sin(2 * PI * ss / lam + ph1[0] + 2.2 * cy_[q] / wh) * (0.6 + 0.4 * np.sin(ss * 5 + ph1[1]))
        off_n = cn_[q] + wr * np.sign(cn_[q] if abs(cn_[q]) > 1e-9 else 1)
        Rg[:, q, 0] = P2[:, 0] + Nn[:, 0] * off_n
        Rg[:, q, 1] = hy + cy_[q] * (1 + 0.012 * np.sin(ss * 17 + ph1[2]))
        Rg[:, q, 2] = P2[:, 1] + Nn[:, 1] * off_n
    St = Acc()
    St.tube_closed(Rg)
    Th = Acc()

    def stitches(pts_xz, side_n, y_off, every=0.0072, length=0.0042, lift=0.0006):
        """Stitches along a polyline in the x-z plane at lateral offset y_off, standing `lift` off the face `side_n` (+1 / -1)."""
        pts_xz = np.asarray(pts_xz, float)
        sg_ = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts_xz, axis=0), axis=1))])
        for sk in np.arange(0.004, sg_[-1] - 0.004, every):
            i = min(int(np.searchsorted(sg_, sk)), len(sg_) - 1)
            i0, i1 = max(i - 1, 0), min(i + 1, len(sg_) - 1)
            tg2 = pts_xz[i1] - pts_xz[i0]
            tg2 = tg2 / max(np.linalg.norm(tg2), 1e-9)
            nn2 = np.array([-tg2[1], tg2[0]]) * side_n
            p2 = pts_xz[i] + nn2 * lift
            tg3 = np.array([tg2[0], 0, tg2[1]])
            sd3 = np.array([0, 1.0, 0])
            c3 = np.array([p2[0], hy + y_off, p2[1]])
            Th.add(np.array([c3 - tg3 * length / 2, c3 + sd3 * 0.00045, c3 + tg3 * length / 2, c3 - sd3 * 0.00045]), [(0, 1, 2, 3)], 0)

    # the front leg's outer face: two rows of stitches near the edges (the strap is Nn-outward on its front side)
    zf = np.linspace(HZ - 0.440, zbar - 0.012, 140)
    frontxz = np.stack([xf(zf) + t_ / 2, zf], -1)
    # ---- buckle tongue: the belt's free end overlaid on the front leg, with holes and a rounded tip
    zt0, zt1 = HZ - 0.118, HZ - 0.352
    nt = 90
    zT = np.linspace(zt0, zt1, nt)
    wT = 0.0185 * np.sqrt(np.clip(1 - sm(zT, zt1 + 0.030, zt1) ** 2, 0.0, 1.0)) + 0.0006
    wT = 0.0185 * (1 - 0.9 * sm(zt1 + 0.026 - zT, 0.0, 0.026) ** 2.2) + 0.0006
    tt_ = 0.0042
    Rt = np.zeros((nt, 12, 3))
    ph12 = np.arange(12) * 2 * PI / 12
    for i in range(nt):
        for q in range(12):
            cy2 = wT[i] * np.sign(math.cos(ph12[q])) * abs(math.cos(ph12[q])) ** 0.25
            cn2 = (tt_ / 2) * np.sign(math.sin(ph12[q])) * abs(math.sin(ph12[q])) ** 0.55
            Rt[i, q] = (xf(zT[i]) + t_ / 2 + tt_ / 2 + 0.0018 + cn2, hy + cy2, zT[i])
    Tong = Acc()
    Tong.tube(Rt, True)
    xt_out = lambda z: xf(z) + t_ / 2 + tt_ + 0.0018
    hole_z = [HZ - 0.176 - 0.0245 * k for k in range(6)]
    for hz_ in hole_z:
        Tong.lathe((xt_out(hz_) - 0.0003, hy, hz_), (1, 0, 0), [(0, 0), (0.0029, 0), (0.0029, 0.0007), (0, 0.0007)], 12, slot=1)
        Tong.torus((xt_out(hz_) - 0.0001, hy, hz_), (1, 0, 0), 0.0033, 0.0009, 14, 5)
    # stitches round the tongue's edge (inside the rolled edge) and along the front leg above it
    ztn = np.linspace(zt0 - 0.002, zt1 + 0.03, 60)
    for sg in (-1, 1):
        stitches(np.stack([xt_out(ztn) + 0.0003, ztn], -1), 1, sg * (wT[0] - 0.0035) * 0.9, every=0.0078)
    stitches(np.stack([xf(zf[zf > zt0 + 0.002]) + t_ / 2 + 0.0003, zf[zf > zt0 + 0.002]], -1), 1, wh - 0.0042, every=0.0074)
    stitches(np.stack([xf(zf[zf > zt0 + 0.002]) + t_ / 2 + 0.0003, zf[zf > zt0 + 0.002]], -1), 1, -(wh - 0.0042), every=0.0074)
    # ---- the buckle: a brass frame with a centre bar and prong, in front of the strap and tongue
    zbk = HZ - 0.138
    xbk = xt_out(zbk) + 0.0044
    bw, bhh, br = 0.0285, 0.0205, 0.0027
    fr = stadium((xbk, hy, zbk), (0, 1, 0), (0, 0, 1), bw, bhh, 0.007)
    closed_tube(Bz, fr, (1, 0, 0), br, 8)
    # an out-of-line centre bar with the prong wrapped round it
    Bz.rod((xbk, hy - bw + br, zbk + 0.0035), (xbk, hy + bw - br, zbk + 0.0035), 0.0030, 10)
    prong = catmull([(xbk, hy, zbk + 0.0035), (xbk + 0.0010, hy, zbk - 0.014), (xbk - 0.0010, hy, zbk - 0.036), (xt_out(hole_z[0]) - 0.0010, hy, hole_z[0] + 0.0012)], 8)
    Bz.sweep(prong, 0.0021, 6, caps=True)
    # keeper: a leather loop round strap and tongue just below the buckle
    Kp = Acc()
    zk = HZ - 0.262
    xo = xt_out(zk) + 0.0035
    xi = xb(zk) - t_ / 2 - 0.0035
    for (x0_, x1_, y0_, y1_) in ((xi, xo, -0.0240, -0.0210), (xi, xo, 0.0210, 0.0240)):
        Kp.rbox(x0_, x1_, hy + y0_, hy + y1_, zk - 0.0048, zk + 0.0048, 0.0008)
    Kp.rbox(xo - 0.0030, xo, hy - 0.0240, hy + 0.0240, zk - 0.0048, zk + 0.0048, 0.0008)
    Kp.rbox(xi, xi + 0.0030, hy - 0.0240, hy + 0.0240, zk - 0.0048, zk + 0.0048, 0.0008)
    # ---- the lantern ring through the bottom bend, the shackle, and the lantern
    zbend = z_end - grad                                     # lowest line of the strap
    zr2 = zbend
    xr2 = gcx
    closed_tube(Bz, stadium((xr2, hy, zr2), (0, 1, 0), (0, 0, 1), 0.026, 0.017, 0.010), (1, 0, 0), 0.0028, 8)
    zbar2 = zr2 - 0.017                                      # the bar of that ring the lantern hangs from
    Jl = Acc()
    Ga = Acc()
    lx = xr2
    z_apex = zbar2 + 0.0028 - 0.021 - 0.0021                # bail apex (centre line)
    # shackle: an oval link in the x-z plane round both the ring bar and the bail apex
    zshc = (zbar2 + z_apex) / 2
    oval_link(Jl, (lx, hy, zshc), (0, 0, 1), (1, 0, 0), 0.040, 0.016, 0.0021, 14, 6)
    zc1 = z_apex - 0.118 + 0.016 + 0.0                       # top of the cylinder body
    zc1 = z_apex - 0.098
    cyl_r = 0.050
    zc0 = zc1 - 0.150
    lugz = zc1 - 0.016
    # bail (wire handle one): from the side lugs up over the cowl to the apex
    ba = []
    hgt = z_apex - lugz
    for a_ in np.linspace(0, PI, 28):
        ba.append((lx, hy + cyl_r * 0.98 * math.cos(a_), lugz + hgt * math.sin(a_)))
    Jl.sweep(np.array(ba), 0.0021, 8, caps=True)
    for sg in (-1, 1):                                       # the lugs the bail pivots in
        Jl.rbox(lx - 0.006, lx + 0.006, hy + sg * (cyl_r - 0.002) - 0.0035 * (sg < 0) * 0 + (0.0 if sg > 0 else -0.0058), hy + sg * (cyl_r - 0.002) + (0.0058 if sg > 0 else 0.0), lugz - 0.007, lugz + 0.007, 0.0015)
        Jl.ball((lx, hy + sg * (cyl_r + 0.0036), lugz), 0.0042, 8)
    # body: cylinder with rolled base, shoulder, neck, ventilating cowl, vented, with a knob
    prof = [(0, 0), (cyl_r - 0.006, 0), (cyl_r - 0.001, 0.004), (cyl_r + 0.001, 0.010), (cyl_r + 0.0005, 0.030), (cyl_r, 0.130), (cyl_r + 0.0012, 0.137), (cyl_r - 0.002, 0.1425),
            (cyl_r - 0.009, 0.1475), (0.036, 0.152), (0.0185, 0.1535), (0.0185, 0.162), (0.0225, 0.1665), (0.0345, 0.1735), (0.0360, 0.1790), (0.0300, 0.1840), (0.0210, 0.1880),
            (0.0090, 0.1915), (0.0105, 0.1940), (0.0062, 0.1965), (0, 0.1975)]
    Jl.lathe((lx, hy, zc0), (0, 0, 1), prof, 36, wob=lambda ph_, h_: 0.0007 * np.sin(3 * ph_ + 40 * h_) + 0.0004 * np.sin(7 * ph_ - 2.0))
    Jl.lathe((lx, hy, zc0 + 0.1865), (0, 0, 1), [(0, 0), (0.0155, 0), (0.0155, 0.004), (0.0, 0.004)], 14)
    # vents: ring of slots round the cowl, black
    Vb = Acc()
    for q in range(16):
        a_ = 2 * PI * q / 16
        r_c = 0.0342 + 0.0020
        zc_ = zc0 + 0.1745
        pc = np.array([lx + r_c * math.cos(a_), hy + r_c * math.sin(a_), zc_])
        Vb.add(np.array([pc + np.array([-math.sin(a_), math.cos(a_), 0]) * 0.0045 + np.array([0, 0, 0.0065]) * 0.4 + np.array([math.cos(a_), math.sin(a_), 0.0]) * 0.0,
                         pc + np.array([math.sin(a_), -math.cos(a_), 0]) * 0.0045 + np.array([0, 0, 0.0065]) * 0.4,
                         pc + np.array([math.sin(a_), -math.cos(a_), 0]) * 0.0045 - np.array([0, 0, 0.0065]) * 0.4,
                         pc + np.array([-math.sin(a_), math.cos(a_), 0]) * 0.0045 - np.array([0, 0, 0.0065]) * 0.4]), [(0, 1, 2, 3)], 1)
    # lens barrel on the front (+x), rim, glass
    lzc = zc0 + 0.070
    Jl.lathe((lx + cyl_r - 0.006, hy, lzc), (1, 0, 0), [(0.034, 0), (0.034, 0.043), (0.0375, 0.0455), (0.0375, 0.0515), (0.0325, 0.0515), (0.0325, 0.0455), (0.0, 0.0455)], 26)
    Ga.lathe((lx + cyl_r - 0.006 + 0.026, hy, lzc), (1, 0, 0), [(0, -0.002), (0.0168, 0.0), (0.0278, 0.008), (0.0312, 0.0165), (0.0312, 0.0225)], 26)
    Ga.lathe((lx + cyl_r - 0.006 + 0.026, hy, lzc), (1, 0, 0), [(0, 0.0205), (0.0312, 0.0225)], 26)
    # the side door with its hinge (three knuckles and a pin) and catch: raised frame strips on the cylinder
    def arc_strip(r0, a0, a1, z0, z1, h0, h1, n=10):
        aa = np.linspace(a0, a1, n)
        zz_ = np.linspace(z0, z1, 3)
        Tg_ = np.zeros((n, 3, 3))
        Bg_ = np.zeros((n, 3, 3))
        for i_, a_ in enumerate(aa):
            for j_, z_ in enumerate(zz_):
                Tg_[i_, j_] = (lx + (r0 + h1) * math.cos(a_), hy + (r0 + h1) * math.sin(a_), z_)
                Bg_[i_, j_] = (lx + (r0 + h0) * math.cos(a_), hy + (r0 + h0) * math.sin(a_), z_)
        Jl.shell(Tg_, Bg_, slots=(0, 0, 0))

    da0, da1 = 1.0, 2.05                                     # the door spans this much of the side (radians, round from the front)
    dz0, dz1 = zc0 + 0.030, zc0 + 0.122
    fw = 0.0075
    arc_strip(cyl_r, da0, da1, dz0, dz0 + fw, 0.0, 0.0028)
    arc_strip(cyl_r, da0, da1, dz1 - fw, dz1, 0.0, 0.0028)
    arc_strip(cyl_r, da0, da0 + fw / cyl_r, dz0, dz1, 0.0, 0.0028)
    arc_strip(cyl_r, da1 - fw / cyl_r, da1, dz0, dz1, 0.0, 0.0028)
    arc_strip(cyl_r, da0 + 0.06, da1 - 0.06, dz0 + 0.018, dz1 - 0.018, 0.0, 0.0012)
    for q in range(3):                                       # hinge knuckles on the front edge of the door, and the pin
        zk_ = dz0 + 0.004 + q * 0.0295
        ca, sa = math.cos(da0 - 0.03), math.sin(da0 - 0.03)
        Jl.lathe((lx + (cyl_r + 0.0035) * ca, hy + (cyl_r + 0.0035) * sa, zk_), (0, 0, 1), [(0.0044, 0), (0.0044, 0.0245), (0, 0.0245), (0, 0)], 10)
    ca, sa = math.cos(da0 - 0.03), math.sin(da0 - 0.03)
    Jl.rod((lx + (cyl_r + 0.0035) * ca, hy + (cyl_r + 0.0035) * sa, dz0 - 0.004), (lx + (cyl_r + 0.0035) * ca, hy + (cyl_r + 0.0035) * sa, dz1 + 0.004), 0.0017, 6)
    ca, sa = math.cos(da1 + 0.01), math.sin(da1 + 0.01)
    Jl.rbox(lx + (cyl_r + 0.002) * ca - 0.004, lx + (cyl_r + 0.002) * ca + 0.004, hy + (cyl_r + 0.002) * sa - 0.004, hy + (cyl_r + 0.002) * sa + 0.004, (dz0 + dz1) / 2 - 0.009, (dz0 + dz1) / 2 + 0.009, 0.0012)
    # a second wire handle: a D of wire standing out of the near side, rooted in two lugs
    for zq in (zc0 + 0.044, zc0 + 0.110):
        Jl.ball((lx, hy - cyl_r - 0.0012, zq), 0.0036, 8)
    loop = []
    for a_ in np.linspace(-PI / 2, PI / 2, 16):
        loop.append((lx, hy - cyl_r - 0.0012 - 0.030 * math.cos(a_), zc0 + 0.077 + 0.033 * math.sin(a_)))
    Jl.sweep(np.array(loop), 0.0018, 6, caps=True)
    Jl.finish(col, f"{PRE}Lantern_Body", [m_lantern()], smooth=55)
    Vb.finish(col, f"{PRE}Lantern_Vents", [m_lantern(), m_black()], smooth=40, recalc=True)
    G_ob = Ga.finish(col, f"{PRE}Lantern_Glass", [mats.old_glass()])
    lob = bpy.data.objects.get(f"{PRE}Lantern_Body")
    ztop_l = zc0 + 0.1975
    vattr_from(lob, "soot", lambda co: np.clip(sm(co[:, 2], ztop_l - 0.115, ztop_l) * 1.25 + 0.9 * np.exp(-(((co[:, 2] - (zc0 + 0.070)) / 0.05) ** 2 + ((np.hypot(co[:, 1] - hy, co[:, 0] - (lx + cyl_r)) / 0.060)) ** 2)) * (co[:, 0] > lx + 0.02) * 0.9 + 0.22, 0, 1))
    # ---- whistle: a big nickel-brass Acme-style whistle: barrel with window, flattened mouthpiece, ring, and chain from the hook
    Wh = Acc()
    wxc, wyc, wzc = wx + 0.215, hy + 0.115, HZ - 0.360
    tilt = math.radians(-24)
    sw = 1.7
    dax = unit(np.array([0.30, -0.86, 0.42]))
    zax = unit(np.array([0, 0, 1.0]) - dax * dax[2])
    yax = np.cross(zax, dax)
    Mfr = np.eye(4)
    Mfr[:3, 0], Mfr[:3, 1], Mfr[:3, 2] = dax, yax, zax
    Mfr = Tm(wxc, wyc, wzc) @ Mfr @ np.diag([sw, sw, sw, 1.0])
    with Wh.at(Mfr):
        Wh.lathe((0, 0, 0), (1, 0, 0), [(0, 0), (0.0100, 0), (0.0108, 0.0025), (0.0112, 0.030), (0.0112, 0.050), (0.0105, 0.053), (0, 0.0535)], 20)
        Wh.lathe((0, 0, 0), (-1, 0, 0), [(0, 0), (0.0085, 0.0), (0.0085, 0.006), (0.0070, 0.009), (0, 0.009)], 16)
        Wh.rbox(-0.036, -0.004, -0.0072, 0.0072, -0.0044, 0.0044, 0.0016)             # the flattened mouthpiece
        Wh.rbox(0.014, 0.034, -0.0048, 0.0048, 0.0098, 0.0128, 0.0008)               # the window block on top
        Wh.torus((0.047, 0.0, 0.0122), (0, 1, 0), 0.0060, 0.0015, 14, 5)             # the ring for the chain
        Wh.lathe((0.040, 0, 0.0108), (0, 0, 1), [(0, 0), (0.0034, 0), (0.0034, 0.0030), (0, 0.0030)], 10)
        Wh.torus((0.0, 0.0, 0.0), (1, 0, 0), 0.0111, 0.0009, 20, 5)                  # the rolled band round the barrel
    Mw = Mfr
    ring_pt = (Mw @ np.array([0.047, 0.0, 0.0182, 1.0]))[:3]
    hook_pt = np.array([wx + 0.138, hy, HZ + 0.0085 + 0.0014 + 0.0008])
    mid = (hook_pt + ring_pt) / 2 - np.array([0, 0, 0.012])
    Wc = Acc()
    chain_path(Wc, catmull(np.array([hook_pt, mid, ring_pt]), 8), 0.0085, 0.0014)
    St.finish(col, f"{PRE}Belt_Strap", [leather], smooth=60)
    Tong.finish(col, f"{PRE}Belt_Tongue", [leather, m_black()], smooth=60)
    Th.finish(col, f"{PRE}Belt_Thread", [m_thread()], smooth=30)
    Kp.finish(col, f"{PRE}Belt_Keeper", [leather], smooth=45)
    Bz.finish(col, f"{PRE}Belt_Brass", [brass], smooth=45)
    Wh.finish(col, f"{PRE}Belt_Whistle", [brass], smooth=45)
    Wc.finish(col, f"{PRE}Belt_WhistleChain", [mats.wrought_iron()], smooth=60)


# --------------------------------------------------------------------------------------------------------- build
def _safe(name, fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception:
        print(f"CELLS ERROR in {name}:")
        traceback.print_exc()
        return None


def _report(col):
    """Face counts, then the gaps: every pair of peg-wall objects tested for passing through each other (BVH overlap), and each
    object's closest distance to the room (wall, tiles, moulding). Printed as PART STATS lines."""
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    rows = sorted(((len(o.data.polygons), o.name) for o in col.objects if o.type == "MESH"), reverse=True)
    print("PART STATS faces: " + "; ".join(f"{n.replace(PRE, '')}={c}" for c, n in rows[:12]))
    keys = ("Cape", "Helmet", "Belt_", "Lantern", "Pegs_")
    objs = [o for o in col.objects if o.type == "MESH" and any(k in o.name for k in keys)]
    def world_tree(o):
        me = o.evaluated_get(dg).to_mesh()
        mw = o.matrix_world
        vs = [mw @ v.co for v in me.vertices]
        ps = [tuple(p.vertices) for p in me.polygons]
        o.evaluated_get(dg).to_mesh_clear()
        return BVHTree.FromPolygons(vs, ps)

    trees = {o.name: world_tree(o) for o in objs}
    bad = []
    names = list(trees)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            n = len(trees[a].overlap(trees[b]))
            if n:
                bad.append(f"{a.replace(PRE, '')} x {b.replace(PRE, '')}: {n}")
    print("PART STATS overlaps: " + ("none" if not bad else "; ".join(bad[:30])))
    room = []
    for o in bpy.context.scene.objects:
        if o.type != "MESH" or o.name.startswith(PRE):
            continue
        bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
        xs, ys, zs = [p.x for p in bb], [p.y for p in bb], [p.z for p in bb]
        if min(xs) < -4.0 and max(xs) > -4.7 and min(ys) < 3.5 and max(ys) > 1.6 and min(zs) < 2.0 and max(zs) > 0.8:
            room.append(world_tree(o))
    gaps = []
    for o in objs:
        me = o.evaluated_get(dg).to_mesh()
        mw = o.matrix_world
        co = np.array([tuple(mw @ v.co) for v in me.vertices]).reshape(-1, 3)
        o.evaluated_get(dg).to_mesh_clear()
        if len(co) == 0:
            continue
        co = co[:: max(1, len(co) // 700)]
        mn = 9.0
        for t in room:
            for p in co:
                r = t.find_nearest(Vector(p), 0.08)
                if r[0] is not None and r[3] < mn:
                    mn = r[3]
        gaps.append((mn, o.name))
    gaps.sort()
    print("PART STATS gap to room (m): " + "; ".join(f"{n.replace(PRE, '')}={g:.4f}" for g, n in gaps if g < 9.0))
    for o in objs:                                           # penetrations of the room by each object: how many points lie behind a room face
        pass


def build(col, spec):
    global _COL
    _COL = col
    _safe("doors", build_doors, col, spec)
    _safe("cell", build_cell, col, spec)
    _safe("bench", build_bench, col, spec)
    _safe("pegs", build_pegs, col, spec)
    _safe("pegitems", build_pegs_items, col, spec)
    _safe("report", _report, col)
