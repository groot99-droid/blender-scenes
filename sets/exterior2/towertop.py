"""exterior2 towertop: the crown of the laboratory tower. Lead deck with standing seams, patched and torn, puddles; the round stone hatch
curb, oak coaming and two oak leaves thrown open on props; the hoist (two raking oak A-frames, head beam, sheaves, four chains over them to a
windlass with ratchet and cranks, spreader and hooks hanging in the hatch); the lightning mast of riveted iron lattice with its cross-arms,
porcelain insulators, copper ball, finial, wire stays and cloth-wrapped cables; a bent secondary rod with a copper vane; a torn tarred
canvas hood (real cloth, dropped over the beam in a small position-based solver); lantern, rope coil, toolbox, patched merlons.

Contract: build(col, spec), TEST_VIEWS, TEST_ZONES, LIGHTS. Deterministic; touches nothing it did not make.
All plan numbers are local to the tower centre (22, 8); z is world height.
"""
import math
import random

import bmesh  # noqa: F401
import bpy
import numpy as np
from mathutils import Matrix, Vector

from setkit import core, fire, mats, metal, stone, timber
from setkit import castle as C
from setkit import landscape as L

PI, TAU = math.pi, 2 * math.pi
PRE, MP = "EXT2_Towertop_", "MAT_ext2_towertop_"
CX, CY = 22.0, 8.0
ZD = 43.5                                   # parapet walk
ZC = 44.35                                  # top of the hatch coaming
ZB = 51.5                                   # centre of the head beam (raised 1.15 m over the stand-in so the beam clears the merlons from the hero camera)
LIGHTS = []
GAPS = []

# ---- layout (local plan metres from the tower centre, z world) ---------------------------------------------------
CURB_R0, CURB_R1, CURB_Z0, CURB_Z1 = 2.3, 2.75, 42.4, 44.0
BEAM_HALF = 3.2
APEX_X, FOOT_X, APEX_Y, FOOT_Y = 2.5, 3.4, 0.19, 2.3
LEG_TOP_Z, FOOT_Z = ZB - 0.22, 43.80
WHEEL = {"S": (-1.17, -0.30), "N": (0.63, 0.30)}      # sheave centres x, y
AX_Z, RG = ZB - 0.76, 0.262
BB = ZB - 0.42                                          # underside of the sheave bearers
DRUM = (-5.0, 44.75, 0.20)                              # windlass drum axis x, z, radius (axis runs along y)
MAST = (4.6, 2.2)
MAST_FOOT, LATTICE_TOP, MAST_TOP = 43.85, 53.0, 61.0
ARM_LO, ARM_HI = 55.3, 57.5
TEST_ZONES = ("keep",)


def _v(x, y, z):
    return (CX + x, CY + y, z)


TEST_VIEWS = [
    ((-33.0, -110.0, -36.0), (22.0, 8.0, 50.0), 110),                                   # 0 the hero crown
    ((2.0, -22.0, 53.0), (22.0, 8.0, 49.0), 45),                                        # 1 three-quarter
    (_v(-4.5, 2.5, 45.1), _v(1.0, 0.0, 49.4), 26),                                       # 2 standing on the deck
    (_v(2.75, 1.95, 56.3), _v(3.35, 2.2, 55.62), 50),                                     # 3 insulator close-up
    (_v(2.5, 1.45, 44.95), _v(1.66, 1.15, 44.5), 32),                                     # 4 hinge close-up
    (_v(-2.4, -3.2, 49.5), _v(-0.9, -0.3, 50.85), 40),                                     # 5 sheave and chains
    (_v(-3.0, -3.3, 45.6), _v(-5.0, 0.0, 44.9), 40),                                      # 6 windlass
    (_v(0.3, -2.1, 53.0), _v(1.65, 0.0, 51.4), 40),                                        # 7 canvas hood
    (_v(-8.0, -5.5, 51.5), _v(3.0, 3.0, 54.0), 40),                                       # 8 mast from the deck
    (_v(1.0, -1.1, 45.4), _v(0.0, 0.0, 42.3), 28),                                        # 9 hatch looking down
    (_v(-1.0, -6.3, 47.8), _v(0.5, 0.6, 43.8), 30),                                       # 10 the deck from above
    (_v(3.6, 4.2, 45.7), _v(4.62, 5.5, 45.1), 35),                                        # 11 a patched merlon
    (_v(-3.5, 3.0, 48.2), _v(-2.94, 1.21, 47.7), 35),                                     # 12 the spliced leg
    (_v(-2.6, 3.0, 44.7), _v(-4.2, 3.25, 43.85), 35),                                     # 13 toolbox
    (_v(-3.6, -4.4, 44.6), _v(-4.5, -3.3, 43.6), 35),                                     # 14 rope coil
    (_v(-1.2, 3.2, 46.6), _v(-3.6, 5.8, 46.8), 35),                                       # 15 secondary rod and vane
    (_v(0.5, -1.4, 43.9), _v(-0.1, 0.0, 41.5), 30),                                       # 16 spreader, rings and hooks in the hatch
    (_v(-3.4, -1.5, 41.9), _v(0.0, 0.0, 41.4), 30),                                       # 17 the rig seen from inside the shaft
]


# ================================================================================================================ numbers
def unit(v):
    v = np.asarray(v, float)
    if v.ndim > 1:
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def perp(t, hint=(0, 0, 1)):
    t = unit(t)
    h = np.array(hint, float)
    if abs(float(np.dot(t, unit(h)))) > 0.95:
        h = np.array((1.0, 0, 0)) if abs(t[0]) < 0.9 else np.array((0, 1.0, 0))
    a = unit(np.cross(h, t))
    return a, np.cross(t, a)                        # a x b = t


def world(p):
    p = np.asarray(p, float)
    return (p[0] + CX, p[1] + CY, p[2])


def gap(name, value):
    GAPS.append((name, float(value)))


def fbm(x, y, z=0.0, o=3):
    return L.fbm(x, y, z, o)


# ================================================================================================================ geometry kit
_SIGNS = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
_CID = {s: i for i, s in enumerate(_SIGNS)}


def bevel_box(c, ax, ay, az, hx, hy, hz, r=0.006):
    """An oriented box with rounded arrises: V (24, 3), quads, tris."""
    A = np.array([unit(ax), unit(ay), unit(az)])
    h = np.array((hx, hy, hz), float)
    r = float(max(min(r, 0.45 * h.min()), 1e-4))
    c = np.asarray(c, float)
    V = np.zeros((24, 3))
    for ci, s in enumerate(_SIGNS):
        s = np.array(s, float)
        for k in range(3):
            d = h - r
            d[k] = h[k]
            V[ci * 3 + k] = c + (s * d) @ A

    def vi(sg, k):
        return _CID[tuple(sg)] * 3 + k

    def orient(ids, want):
        p = V[ids]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        return ids if float(np.dot(n, want)) >= 0 else ids[::-1]
    Q, T = [], []
    for k in range(3):
        i, j = [m for m in range(3) if m != k]
        for s in (-1, 1):
            ids = []
            for si, sj in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                sg = [0, 0, 0]
                sg[k], sg[i], sg[j] = s, si, sj
                ids.append(vi(sg, k))
            Q.append(orient(ids, s * A[k]))
    for k1 in range(3):
        for k2 in range(k1 + 1, 3):
            k3 = 3 - k1 - k2
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    sa, sb = [0, 0, 0], [0, 0, 0]
                    sa[k1] = sb[k1] = s1
                    sa[k2] = sb[k2] = s2
                    sa[k3], sb[k3] = -1, 1
                    Q.append(orient([vi(sa, k1), vi(sb, k1), vi(sb, k2), vi(sa, k2)], s1 * A[k1] + s2 * A[k2]))
    for sg in _SIGNS:
        T.append(orient([vi(sg, 0), vi(sg, 1), vi(sg, 2)], np.array(sg, float) @ A))
    return V, np.array(Q), np.array(T)


def lathe_v(base, axis, profile, sides=16, rot=0.0):
    """Turned shape about `axis` from [(radius, height)..] bottom to top; radius 0 makes an apex. V, quads, tris (capped)."""
    base = np.asarray(base, float)
    ax = unit(axis)
    a, b = perp(ax)
    phi = rot + TAU * np.arange(sides) / sides
    ring = np.cos(phi)[:, None] * a + np.sin(phi)[:, None] * b
    V, idx, off = [], [], 0
    for r, h in profile:
        if r < 1e-6:
            V.append((base + ax * h)[None])
            idx.append((off, 1))
            off += 1
        else:
            V.append(base + ax * h + r * ring)
            idx.append((off, sides))
            off += sides
    Q, T = [], []
    for (o0, n0), (o1, n1) in zip(idx[:-1], idx[1:]):
        for j in range(sides):
            k = (j + 1) % sides
            if n0 == 1 and n1 == 1:
                continue
            if n0 == 1:
                T.append((o0, o1 + k, o1 + j))
            elif n1 == 1:
                T.append((o0 + j, o0 + k, o1))
            else:
                Q.append((o0 + j, o0 + k, o1 + k, o1 + j))
    if profile[0][0] > 1e-6:
        c = off
        V.append(base[None] + ax * profile[0][1])
        off += 1
        T += [(c, idx[0][0] + (j + 1) % sides, idx[0][0] + j) for j in range(sides)]
    if profile[-1][0] > 1e-6:
        c = off
        V.append(base[None] + ax * profile[-1][1])
        off += 1
        T += [(c, idx[-1][0] + j, idx[-1][0] + (j + 1) % sides) for j in range(sides)]
    return np.concatenate(V), np.array(Q, int).reshape(-1, 4), np.array(T, int).reshape(-1, 3)


def tube_v(path, radius=0.02, sides=8, cap=True, radfn=None, hint=(0, 0, 1)):
    """A tube along a polyline (parallel-transport frames). radius scalar or per point; radfn(phi (sides,), s) -> factor (sides,) for ridges."""
    path = np.asarray(path, float)
    n = len(path)
    rad = np.broadcast_to(np.asarray(radius, float), (n,))
    T = unit(np.gradient(path, axis=0))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    a, b = perp(T[0], hint)
    phi = TAU * np.arange(sides) / sides
    rings = []
    for i in range(n):
        t = T[i]
        a = unit(a - t * float(np.dot(a, t)))
        b = np.cross(t, a)
        rr = rad[i] * (1.0 if radfn is None else radfn(phi, s[i]))
        rings.append(path[i] + (np.cos(phi) * rr)[:, None] * a + (np.sin(phi) * rr)[:, None] * b)
    V = np.concatenate(rings)
    i0 = (np.arange(n - 1) * sides)[:, None]
    j = np.arange(sides)[None, :]
    k = (j + 1) % sides
    Q = np.stack([i0 + j, i0 + k, i0 + sides + k, i0 + sides + j], -1).reshape(-1, 4)
    T_ = []
    if cap:
        c0, c1 = len(V), len(V) + 1
        V = np.concatenate([V, path[:1], path[-1:]])
        for jj in range(sides):
            kk = (jj + 1) % sides
            T_.append((c0, kk, jj))
            T_.append((c1, (n - 1) * sides + jj, (n - 1) * sides + kk))
    return V, Q, np.array(T_, int).reshape(-1, 3)


def sweep_v(path, sec, hint=(0, 0, 1), scale=None):
    """A closed polygon section sec [(a, b)..] (counter-clockwise in a, b; a x b = the way the path goes) swept along a polyline; capped."""
    path = np.asarray(path, float)
    n = len(path)
    sec = np.asarray(sec, float)
    m = len(sec)
    T = unit(np.gradient(path, axis=0))
    a, b = perp(T[0], hint)
    sc = np.ones(n) if scale is None else np.broadcast_to(np.asarray(scale, float), (n,))
    cen = sec.mean(0)
    rings, c0p = [], None
    for i in range(n):
        t = T[i]
        a = unit(a - t * float(np.dot(a, t)))
        b = np.cross(t, a)
        rings.append(path[i] + sc[i] * (sec[:, 0:1] * a + sec[:, 1:2] * b))
        cpt = path[i] + sc[i] * (cen[0] * a + cen[1] * b)
        if i == 0:
            c0p = cpt
    V = np.concatenate(rings + [c0p[None], cpt[None]])
    i0 = (np.arange(n - 1) * m)[:, None]
    j = np.arange(m)[None, :]
    k = (j + 1) % m
    Q = np.stack([i0 + j, i0 + k, i0 + m + k, i0 + m + j], -1).reshape(-1, 4)
    c0, c1 = n * m, n * m + 1
    Tr = []
    for jj in range(m):
        kk = (jj + 1) % m
        Tr.append((c0, kk, jj))
        Tr.append((c1, (n - 1) * m + jj, (n - 1) * m + kk))
    return V, Q, np.array(Tr, int)


def torus_v(c, axis, R, r, n=28, k=8):
    c = np.asarray(c, float)
    ax = unit(axis)
    a, b = perp(ax)
    th = TAU * np.arange(n) / n
    ph = TAU * np.arange(k) / k
    er = np.cos(th)[:, None] * a + np.sin(th)[:, None] * b
    V = (c + (R + r * np.cos(ph))[None, :, None] * er[:, None, :] + (r * np.sin(ph))[None, :, None] * ax[None, None, :]).reshape(-1, 3)
    i = np.arange(n)[:, None]
    j = np.arange(k)[None, :]
    i1, j1 = (i + 1) % n, (j + 1) % k
    Q = np.stack([i * k + j, i1 * k + j, i1 * k + j1, i * k + j1], -1).reshape(-1, 4)
    return V, Q, np.zeros((0, 3), int)


class Geo:
    """Collects local-plan geometry (the centre offset is added when the object is made)."""

    def __init__(self):
        self.V, self.Q, self.T, self.n = [], [], [], 0
        self.domes = []

    def add(self, V, Q=None, T=None):
        V = np.asarray(V, float).reshape(-1, 3)
        o = self.n
        self.V.append(V)
        self.n += len(V)
        if Q is not None and len(Q):
            self.Q.append(np.asarray(Q, np.int64).reshape(-1, 4) + o)
        if T is not None and len(T):
            self.T.append(np.asarray(T, np.int64).reshape(-1, 3) + o)
        return o

    def box(self, c, ax, ay, az, hx, hy, hz, r=0.006):
        return self.add(*bevel_box(c, ax, ay, az, hx, hy, hz, r))

    def bar(self, p0, p1, w, t, up=(0, 0, 1), r=0.003):
        """A flat or square bar from p0 to p1: w measured along `up` (projected square to the bar), t the other way."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = p1 - p0
        e = unit(d)
        u = np.asarray(up, float)
        u = u - e * float(np.dot(u, e))
        if np.linalg.norm(u) < 1e-4:
            u = perp(e)[0]
        u = unit(u)
        s_ = np.cross(e, u)
        return self.box((p0 + p1) / 2, e, s_, u, float(np.linalg.norm(d)) / 2, t / 2, w / 2, min(r, 0.4 * min(w, t) / 2))

    def loop(self, c, t, a, b, ha, hb, w, th):
        """An iron strap band round a member of half sizes ha (along a) and hb (along b) whose axis is t; w wide along the member."""
        c = np.asarray(c, float)
        t, a, b = unit(t), unit(a), unit(b)
        for s_ in (-1, 1):
            self.box(c + s_ * b * (hb + th / 2), a, b, t, ha + th, th / 2, w / 2, th * 0.3)
            self.box(c + s_ * a * (ha + th / 2), b, a, t, hb + th, th / 2, w / 2, th * 0.3)

    def merge(self, o):
        self.domes += o.domes
        off = self.n
        self.V += o.V
        self.Q += [q + off for q in o.Q]
        self.T += [t_ + off for t_ in o.T]
        self.n += o.n

    def apply(self, fn):
        self.V = [fn(v) for v in self.V]
        self.domes = [(fn(c[None])[0], unit(fn((c + a)[None])[0] - fn(c[None])[0]), r, h) for c, a, r, h in self.domes]

    def lathe(self, base, axis, profile, sides=16, rot=0.0):
        return self.add(*lathe_v(base, axis, profile, sides, rot))

    def tube(self, path, radius=0.02, sides=8, cap=True, radfn=None, hint=(0, 0, 1)):
        return self.add(*tube_v(path, radius, sides, cap, radfn, hint))

    def sweep(self, path, sec, hint=(0, 0, 1), scale=None):
        return self.add(*sweep_v(path, sec, hint, scale))

    def torus(self, c, axis, R, r, n=28, k=8):
        return self.add(*torus_v(c, axis, R, r, n, k))

    def dome(self, c, axis, r, h=None, sides=7):
        """A rivet or bolt head. Kept as a list: more than twenty in one object are drawn as instances of one dome, a few are real geometry."""
        self.domes.append((np.asarray(c, float), unit(axis), float(r), float(r * 0.71 if h is None else h)))

    def build(self, col, name, mat, smooth=True, sharp=38.0, shift=True):
        inst = len(self.domes) > 20
        if not inst:
            for c, a, r, h in self.domes:
                self.add(*lathe_v(c, a, [(r, -h * 0.5), (r, 0.0), (r * 0.86, h * 0.5), (r * 0.5, h * 0.9), (0.0, h)], 7))
        out = None
        if self.V:
            V = np.concatenate(self.V)
            if shift:
                V = V + np.array((CX, CY, 0.0))
            F = [np.concatenate(self.Q) if self.Q else np.zeros((0, 4), int), np.concatenate(self.T) if self.T else np.zeros((0, 3), int)]
            out = L.mesh(col, PRE + name, V, F, mat, smooth)
            if smooth and sharp:
                try:
                    out.data.set_sharp_from_angle(angle=math.radians(sharp))
                except Exception:
                    pass
        if inst:
            P = np.array([d[0] for d in self.domes]) + (np.array((CX, CY, 0.0)) if shift else 0.0)
            L.scatter_at(col, PRE + name + "_Heads", dome_mesh("Rivet_mesh", mat=mat), P, np.array([d[1] for d in self.domes]), None, np.array([d[2] for d in self.domes]), 11 + self.n % 97)
        return out


# ---- catenaries ------------------------------------------------------------------------------------------------------
def catenary(p0, p1, length, n=240):
    """Points of a hanging chain or cable of arc length `length` fixed at both ends p0, p1 (a true catenary in their vertical plane)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    dv = p1 - p0
    h = dv[2]
    dh = float(np.hypot(dv[0], dv[1]))
    chord = float(np.linalg.norm(dv))
    t = np.linspace(0, 1, n + 1)
    if length <= chord * (1 + 1e-7) or dh < 1e-6:
        return p0 + dv * t[:, None]
    hd = np.array((dv[0], dv[1])) / dh
    Rr = math.sqrt(max(length * length - h * h, 1e-12)) / dh
    lo, hi = 1e-6, 80.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.sinh(mid) / mid < Rr:
            lo = mid
        else:
            hi = mid
    u = 0.5 * (lo + hi)
    a = dh / (2 * u)
    x0 = dh / 2 - a * math.asinh(h / (2 * a * math.sinh(u)))
    xs = np.linspace(0, dh, 4000)
    ys = a * np.cosh((xs - x0) / a) - a * math.cosh(x0 / a)
    pts = np.stack([p0[0] + hd[0] * xs, p0[1] + hd[1] * xs, p0[2] + ys], 1)
    return resample(pts, n)


def resample(pts, n):
    pts = np.asarray(pts, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    q = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(q, s, pts[:, k]) for k in range(3)], 1)


def path_len(pts):
    return float(np.linalg.norm(np.diff(np.asarray(pts, float), axis=0), axis=1).sum())


def frame4(t, ref, origin):
    t = unit(t)
    y = np.asarray(ref, float) - t * float(np.dot(ref, t))
    if np.linalg.norm(y) < 1e-4:
        y = np.cross(t, (1.0, 0, 0))
    y = unit(y)
    z = np.cross(t, y)
    M = Matrix.Identity(4)
    for i in range(3):
        M[i][0], M[i][1], M[i][2], M[i][3] = t[i], y[i], z[i], origin[i]
    return M


def inst_angle(up, t):
    """The turn scatter_at needs about `up` so that its x axis lies along t."""
    up, t = unit(up), unit(t)
    if abs(up[2]) < 0.95:
        a = unit(np.cross((0, 0, 1.0), up))
    else:
        a = unit(np.cross(np.cross(up, (1.0, 0, 0)), up))
    b = np.cross(up, a)
    return math.atan2(float(t @ b), float(t @ a))


def link_mesh():
    me = bpy.data.meshes.get(PRE + "Link_mesh")
    if me is None:
        MW = metal._MW()
        g = MW.G()
        MW.link(g, Matrix.Identity(4), LK, WKL, WR, 8, 10)
        me = g.mesh("tt_link", [mats.wrought_iron()])
        me.name = PRE + "Link_mesh"
    return me


def dome_mesh(name, sides=8, mat=None):
    me = bpy.data.meshes.get(PRE + name)
    if me is None:
        V, Q, T = lathe_v((0, 0, 0), (0, 0, 1), [(1.0, -0.36), (1.0, 0.0), (0.86, 0.36), (0.5, 0.64), (0.0, 0.71)], sides)
        me = L.mesh(None, PRE + name, V, [Q, T], mat or mats.wrought_iron(), True, None, False)
    return me


def chain_object(col, name, pts, pitch0, wk, wr, rs, ref=(0, 1, 0), last_plane="x", detail=(6, 6)):
    """Interlocked links laid along the dense polyline pts, each turned a quarter from the last: one link mesh instanced at every link (links are identical by nature, their turn is not). Returns (objects, link count, centres)."""
    pts = np.asarray(pts, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    total = s[-1]
    n = max(2, int(round(total / pitch0)))
    pitch = total / n
    off = 0
    if last_plane is not None:
        off = (n - 1 + (1 if last_plane == "x" else 0)) % 2
    rnd = random.Random(rs)
    cen, ups, angs = [], [], []
    for i in range(n):
        q = (i + 0.5) * pitch
        p = np.array([np.interp(q, s, pts[:, k]) for k in range(3)])
        t = np.array([np.interp(min(q + pitch * 0.5, total), s, pts[:, k]) - np.interp(max(q - pitch * 0.5, 0), s, pts[:, k]) for k in range(3)])
        t = unit(t)
        y = np.asarray(ref, float) - t * float(np.dot(ref, t))
        if np.linalg.norm(y) < 1e-4:
            y = np.cross(t, (1.0, 0, 0))
        y = unit(y)
        z = np.cross(t, y)
        al = ((i + off) % 2) * PI / 2 + rnd.uniform(-0.14, 0.14)
        up = -y * math.sin(al) + z * math.cos(al)                      # the normal of the link's plane after its turn about its own axis
        cen.append(p)
        ups.append(up)
        angs.append(inst_angle(up, t))
    cen = np.array(cen)
    objs = L.scatter_at(col, PRE + name, link_mesh(), cen + np.array((CX, CY, 0.0)), np.array(ups), np.array(angs), 1.0, rs)
    return objs, n, cen


def rope_radfn(lobes=3, amp=0.16, pitch=0.07):
    def f(phi, s):
        return 1.0 + amp * np.cos(lobes * phi - TAU * s / pitch)
    return f


# ================================================================================================================ cloth solver (from millers2/bed.py, trimmed; wind added)
class Cloth:
    """A rectangular cloth of nu x nv particles `h` apart; position-based dynamics in numpy."""

    def __init__(self, nu, nv, h, P0):
        self.nu, self.nv, self.h = nu, nv, h
        self.P = np.array(P0, float).reshape(nu, nv, 3)
        self.Pold = self.P.copy()
        self.pin = np.zeros((nu, nv), bool)
        self.contact = np.zeros((nu, nv), bool)
        self.k_bend = 0.22
        self.wind = np.zeros(3)

    def _pairs(self, P, ax, d, s, rest, k):
        n = P.shape[ax]
        if s + d >= n:
            return
        if ax == 0:
            A, B = P[s:n - d:2 * d], P[s + d:n:2 * d]
        else:
            A, B = P[:, s:n - d:2 * d], P[:, s + d:n:2 * d]
        m = min(A.shape[ax], B.shape[ax])
        A = A[:m] if ax == 0 else A[:, :m]
        B = B[:m] if ax == 0 else B[:, :m]
        dv = B - A
        Ln = np.sqrt((dv * dv).sum(-1, keepdims=True)) + 1e-12
        c = (0.5 * k * (Ln - rest) / Ln) * dv
        A += c
        B -= c

    def _diag(self, P, a, b, anti, rest, k):
        ni, nj = P.shape[:2]
        if anti:
            A, B = P[a:ni - 1:2, b + 1:nj:2], P[a + 1:ni:2, b:nj - 1:2]
        else:
            A, B = P[a:ni - 1:2, b:nj - 1:2], P[a + 1:ni:2, b + 1:nj:2]
        m0, m1 = min(A.shape[0], B.shape[0]), min(A.shape[1], B.shape[1])
        A, B = A[:m0, :m1], B[:m0, :m1]
        dv = B - A
        Ln = np.sqrt((dv * dv).sum(-1, keepdims=True)) + 1e-12
        c = (0.5 * k * (Ln - rest) / Ln) * dv
        A += c
        B -= c

    def relax(self, P, k_stretch=1.0, k_shear=0.45, k_bend=0.22, bend_on=True):
        h = self.h
        for ax in (0, 1):
            for s in (0, 1):
                self._pairs(P, ax, 1, s, h, k_stretch)
        for a in (0, 1):
            for b in (0, 1):
                self._diag(P, a, b, False, h * 1.41421356, k_shear)
                self._diag(P, a, b, True, h * 1.41421356, k_shear)
        if bend_on:
            for ax in (0, 1):
                for s in range(4):
                    self._pairs(P, ax, 2, s, 2 * h, k_bend)

    def step(self, dt, colliders, iters=10, extra=20, damp=0.97, grav=9.81, mu=0.9, vmax=0.0065):
        P, Po = self.P, self.Pold
        V = (P - Po) * damp
        V[..., 2] -= grav * dt * dt
        V += self.wind * dt * dt
        sp = np.linalg.norm(V, axis=-1, keepdims=True)
        V *= np.minimum(1.0, vmax / np.maximum(sp, 1e-12))
        new = P + V
        new[self.pin] = P[self.pin]
        self.Pold = P.copy()
        self.P = new
        for it in range(iters):
            self.relax(self.P, k_bend=self.k_bend)
            if it % 4 == 3 or it == iters - 1:
                self.collide(colliders, mu)
            self.P[self.pin] = self.Pold[self.pin]
        for it in range(extra):
            for ax in (0, 1):
                for s in (0, 1):
                    self._pairs(self.P, ax, 1, s, self.h, 1.0)
            if it % 6 == 5:
                self.collide(colliders, mu)
        self.collide(colliders, mu)

    def collide(self, colliders, mu):
        flat = self.P.reshape(-1, 3)
        old = self.Pold.reshape(-1, 3)
        contact = np.zeros(len(flat), bool)
        for col in colliders:
            moved = col(flat, self)
            if moved is None:
                continue
            idx, newp, nrm = moved
            if len(idx) == 0:
                continue
            flat[idx] = newp
            disp = flat[idx] - old[idx]
            dt_ = disp - (disp * nrm).sum(-1, keepdims=True) * nrm
            m = np.where(nrm[:, 2:3] > 0.5, mu, 0.35 * mu)
            flat[idx] -= m * dt_
            contact[idx] = True
        self.contact = contact.reshape(self.nu, self.nv)


def sdf_box(Pt, lo, hi, r=0.0):
    c, h = (lo + hi) / 2, (hi - lo) / 2 - r
    q = np.abs(Pt - c) - h
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def sdf_collider(sdf, margin):
    def col(Pf, cloth):
        d = sdf(Pf)
        idx = np.nonzero(d < margin)[0]
        if len(idx) == 0:
            return None
        Q = Pf[idx]
        e = 0.004
        g = np.stack([sdf(Q + np.array([e, 0, 0])) - sdf(Q - np.array([e, 0, 0])), sdf(Q + np.array([0, e, 0])) - sdf(Q - np.array([0, e, 0])),
                      sdf(Q + np.array([0, 0, e])) - sdf(Q - np.array([0, 0, e]))], -1)
        n = unit(g)
        dd = d[idx][:, None]
        return idx, Q + n * (margin - dd), n
    return col


# ================================================================================================================ materials
def _mk(key, make):
    name = MP + key
    m = bpy.data.materials.get(name)
    if m is None:
        g = core.src("masonry")._G(name)
        make(g)
        m = g.m
    return m


def _rot_map(g, scale, rot_z):
    mp = g.nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value, mp.inputs["Rotation"].default_value = scale, (0, 0, rot_z)
    g.nt.links.new(g.pos, mp.inputs["Vector"])
    return mp.outputs[0]


def mat_lead_old():
    def make(g):
        big, mid, fine = g.noise(1.4, 4.0, 0.6), g.noise(7.0, 5.0, 0.65), g.noise(55.0, 3.0, 0.6)
        col = g.ramp(mid, [(0.3, (0.040, 0.045, 0.051)), (0.55, (0.085, 0.092, 0.099)), (0.78, (0.19, 0.195, 0.19))])
        col = g.mix(g.ramp(big, [(0.55, (0,) * 3), (0.74, (0.8,) * 3)]), col, (0.27, 0.28, 0.27))                  # white lead-carbonate bloom
        col = g.mix(g.ramp(g.noise(3.2, 3.0, 0.5), [(0.4, (0,) * 3), (0.78, (0.75,) * 3)]), col, (0.01, 0.0105, 0.011))
        L.wet_finish(g, col, 0.66, L.wet_node(g), None, 0.2, 0.5)
        g.bsdf.inputs["Metallic"].default_value = 0.5
        g.bump(g.math("ADD", g.math("MULTIPLY", fine, 0.55), g.math("MULTIPLY", mid, 0.7)), 0.9, 0.004)
    return _mk("lead_old", make)


def mat_lead_new():
    def make(g):
        mid, fine = g.noise(9.0, 4.0, 0.6), g.noise(80.0, 3.0, 0.6)
        col = g.ramp(mid, [(0.3, (0.20, 0.21, 0.22)), (0.7, (0.34, 0.35, 0.36))])
        L.wet_finish(g, col, 0.42, L.wet_node(g), None, 0.16, 0.5)
        g.bsdf.inputs["Metallic"].default_value = 0.85
        g.bump(g.math("MULTIPLY", fine, 0.5), 0.5, 0.0025)
    return _mk("lead_new", make)


def mat_tar():
    def make(g):
        fine = g.noise(30.0, 4.0, 0.7)
        col = g.ramp(fine, [(0.3, (0.006, 0.006, 0.006)), (0.7, (0.02, 0.019, 0.018))])
        L.wet_finish(g, col, 0.55, L.wet_node(g), None, 0.12, 0.5)
        g.bump(fine, 0.8, 0.003)
    return _mk("tar", make)


def mat_board():
    def make(g):
        v = _rot_map(g, (1.0, 14.0, 1.0), 0.35)
        grain, rot = g.noise(2.0, 5.0, 0.7, v), g.noise(1.1, 4.0, 0.6)
        col = g.ramp(grain, [(0.3, (0.020, 0.016, 0.012)), (0.6, (0.050, 0.041, 0.031)), (0.8, (0.085, 0.07, 0.052))])
        col = g.mix(g.ramp(rot, [(0.5, (0,) * 3), (0.7, (0.8,) * 3)]), col, (0.006, 0.0055, 0.005))
        L.wet_finish(g, col, 0.82, L.wet_node(g), None, 0.3, 0.4)
        g.bump(g.math("MULTIPLY", grain, 1.2), 1.0, 0.003)
    return _mk("board", make)


def mat_felt():
    def make(g):
        g.bsdf.inputs["Base Color"].default_value = (0.008, 0.008, 0.008, 1)
        g.bsdf.inputs["Roughness"].default_value = 0.9
    return _mk("felt", make)


def mat_water():
    def make(g):
        g.bsdf.inputs["Base Color"].default_value = (0.012, 0.016, 0.02, 1)
        g.bsdf.inputs["Roughness"].default_value = 0.025
        g.bsdf.inputs["Specular IOR Level"].default_value = 0.9
        g.bump(g.noise(60.0, 2.0, 0.5), 0.05, 0.001)
    return _mk("water", make)


def mat_canvas():
    def make(g):
        fine = g.noise(180.0, 2.0, 0.6)
        weave = g.nt.nodes.new("ShaderNodeTexChecker")
        weave.inputs["Scale"].default_value = 300.0
        g.nt.links.new(g.pos, weave.inputs["Vector"])
        soak = g.noise(2.2, 4.0, 0.6)
        col = g.mix(g.ramp(soak, [(0.42, (0,) * 3), (0.60, (1,) * 3)]), (0.030, 0.021, 0.012), (0.20, 0.165, 0.115))           # tar worn off in patches
        col = g.mix(g.ramp(g.noise(5.0, 4.0, 0.6), [(0.55, (0,) * 3), (0.75, (0.8,) * 3)]), col, (0.012, 0.010, 0.008))          # soot and wet
        col = g.mix(0.5, col, g.ramp(fine, [(0.3, (0.55,) * 3), (0.7, (1.25,) * 3)]), "MULTIPLY")
        L.wet_finish(g, col, 0.88, L.wet_node(g), None, 0.6, 0.25)
        g.bump(g.math("ADD", g.math("MULTIPLY", weave.outputs["Fac"], 0.8), g.math("MULTIPLY", fine, 0.5)), 1.6, 0.002)
    return _mk("canvas", make)


def mat_cable():
    def make(g):
        fine = g.noise(300.0, 2.0, 0.6)
        col = g.ramp(g.noise(30.0, 3.0, 0.6), [(0.3, (0.012, 0.010, 0.008)), (0.7, (0.045, 0.036, 0.026))])
        L.wet_finish(g, col, 0.8, L.wet_node(g), None, 0.4, 0.3)
        g.bump(fine, 0.9, 0.0012)
    return _mk("cable", make)


def mat_rope():
    def make(g):
        fine = g.noise(260.0, 3.0, 0.7)
        col = g.ramp(g.noise(12.0, 3.0, 0.6), [(0.3, (0.07, 0.052, 0.032)), (0.7, (0.2, 0.15, 0.09))])
        L.wet_finish(g, col, 0.92, L.wet_node(g), None, 0.5, 0.25)
        g.bump(fine, 1.0, 0.0012)
    return _mk("rope", make)


def mat_porcelain(brown=False):
    def make(g):
        if brown:
            col = g.mix(g.ramp(g.noise(7.0, 4.0, 0.6), [(0.4, (0,) * 3), (0.7, (0.9,) * 3)]), (0.060, 0.030, 0.016), (0.17, 0.10, 0.055))
        else:
            col = g.mix(g.ramp(g.noise(9.0, 4.0, 0.6), [(0.45, (0,) * 3), (0.75, (0.9,) * 3)]), (0.46, 0.43, 0.34), (0.16, 0.14, 0.10))
        # rain streaks run down every surface; bird lime and soot gather on the tops
        v = _rot_map(g, (14.0, 14.0, 0.7), 0.0)
        streak = g.noise(2.0, 3.0, 0.5, v)
        col = g.mix(g.ramp(streak, [(0.5, (0,) * 3), (0.72, (0.7,) * 3)]), col, (0.025, 0.022, 0.016))
        geo = g.nt.nodes.new("ShaderNodeNewGeometry")
        sep = g.nt.nodes.new("ShaderNodeSeparateXYZ")
        g.nt.links.new(geo.outputs["Normal"], sep.inputs[0])
        lime = g.math("MULTIPLY", g.ramp(sep.outputs[2], [(0.55, (0,) * 3), (0.9, (1,) * 3)]), g.ramp(g.noise(5.0, 4.0, 0.6), [(0.5, (0,) * 3), (0.66, (1,) * 3)]))
        col = g.mix(lime, col, (0.52, 0.50, 0.44))
        g.put(g.bsdf.inputs["Base Color"], col)
        g.bsdf.inputs["Roughness"].default_value = 0.14
        g.bsdf.inputs["Specular IOR Level"].default_value = 0.7
        g.bsdf.inputs["Coat Weight"].default_value = 0.4
        g.bsdf.inputs["Coat Roughness"].default_value = 0.06
        g.bump(g.noise(220.0, 2.0, 0.5), 0.15, 0.0006)
    return _mk("porcelain_brown" if brown else "porcelain", make)


def mat_copper():
    def make(g):
        patina = g.noise(5.0, 5.0, 0.7)
        col = g.mix(g.ramp(patina, [(0.48, (0,) * 3), (0.62, (1,) * 3)]), (0.55, 0.24, 0.11), (0.06, 0.20, 0.15))
        g.put(g.bsdf.inputs["Base Color"], col)
        g.put(g.bsdf.inputs["Roughness"], g.ramp(patina, [(0.48, (0.3,) * 3), (0.62, (0.75,) * 3)]))
        g.put(g.bsdf.inputs["Metallic"], g.ramp(patina, [(0.48, (1,) * 3), (0.62, (0.3,) * 3)]))
        g.bump(g.noise(40.0, 3.0, 0.6), 0.4, 0.002)
    return _mk("copper", make)


def mat_shaft_glow():
    def make(g):
        n = g.ramp(g.noise(0.7, 3.0, 0.5), [(0.3, (0.45,) * 3), (0.7, (1.0,) * 3)])
        g.bsdf.inputs["Base Color"].default_value = (0.01, 0.01, 0.012, 1)
        g.bsdf.inputs["Emission Color"].default_value = (0.38, 0.62, 1.0, 1)
        g.put(g.bsdf.inputs["Emission Strength"], g.math("MULTIPLY", n, 1.0))
    return _mk("shaftglow", make)


def mat_steel_wire():
    def make(g):
        col = g.ramp(g.noise(25.0, 3.0, 0.6), [(0.3, (0.16, 0.16, 0.16)), (0.7, (0.32, 0.30, 0.28))])
        g.put(g.bsdf.inputs["Base Color"], col)
        g.bsdf.inputs["Metallic"].default_value = 0.9
        g.bsdf.inputs["Roughness"].default_value = 0.42
    return _mk("wire", make)


def mat_glass():
    return mats.old_glass((0.7, 0.8, 0.75), 0.04, MP + "lantern_glass")


# ================================================================================================================ the deck
CELL = 0.07
DRIP = 4.865
TEARS = [(6.0, 315, 0.50, 0.32, 0.5, 11), (3.8, 100, 0.42, 0.28, 1.9, 23), (5.6, 250, 0.62, 0.36, 0.2, 37), (6.2, 60, 0.46, 0.30, 2.6, 41), (5.3, 225, 0.40, 0.30, 1.0, 53)]
PUDDLES = [(5.9, 280, 0.85, 0.48, 0.5, 0.045), (6.45, 95, 0.75, 0.40, 1.2, 0.04), (4.5, 236, 0.70, 0.42, 0.3, 0.042), (6.2, 345, 0.80, 0.44, 2.0, 0.045), (3.7, 80, 0.55, 0.36, 0.6, 0.032)]
PATCHES = [(6.3, 15, 0.62, 0.40, 1), (3.5, 140, 0.55, 0.36, 2), (5.0, 285, 0.70, 0.44, 3), (6.5, 190, 0.55, 0.38, 4), (4.3, 310, 0.60, 0.40, 5), (5.7, 120, 0.64, 0.42, 6)]
TAR_PATCH = (3.3, 62, 0.85, 0.52, 7)


def lead_h(r, row):
    r = np.asarray(r, float)
    return ZD + 0.10 * (7.0 - r) / 4.25 + (0.035 if row == 0 else 0.0)


def top_z(x, y):
    r = np.hypot(x, y)
    return np.where(r < DRIP, lead_h(r, 0), lead_h(r, 1))


def _ell(x, y, rc, th, a, b, rot):
    cx, cy = rc * math.cos(math.radians(th)), rc * math.sin(math.radians(th))
    dx, dy = np.asarray(x) - cx, np.asarray(y) - cy
    c, s = math.cos(rot), math.sin(rot)
    u, v = c * dx + s * dy, -s * dx + c * dy
    return np.sqrt((u / a) ** 2 + (v / b) ** 2)


def tear_field(x, y):
    f = np.full(np.shape(x), 9.0)
    for rc, th, a, b, rot, sd in TEARS:
        q = _ell(x, y, rc, th, a, b, rot) * (1 + 0.5 * (fbm(np.asarray(x) * 7 + sd, np.asarray(y) * 7, 1.0, 3) - 0.5))
        f = np.minimum(f, q)
    return f


def dish(x, y):
    d = np.zeros(np.shape(x))
    for rc, th, a, b, rot, D in PUDDLES:
        q = _ell(x, y, rc, th, a, b, rot)
        d -= D * np.where(q < 1, (1 - q * q) ** 2, 0.0)
    return d


def build_deck(col, rs):
    rows = [dict(r0=2.62, r1=4.87, n=36, row=0), dict(r0=4.83, r1=7.18, n=50, row=1)]
    VL, TL = [], []
    seams = []
    nv = 0
    for rw in rows:
        n = rw["n"]
        w = rs.uniform(0.80, 1.20, n)
        th0 = rs.uniform(0, TAU)
        edges = th0 + TAU * np.concatenate([[0], np.cumsum(w) / w.sum()])
        rw["edges"] = edges
        rr = list(np.arange(rw["r0"], rw["r1"] - 1e-6, CELL)) + [rw["r1"]]
        if rw["row"] == 0:
            rr = [r for r in rr if r < rw["r1"] - 0.02] + [rw["r1"] - 0.016, rw["r1"] - 0.008, rw["r1"]]
        rr = np.array(rr)
        for i in range(n):
            ta, tb = edges[i], edges[i + 1]
            rmid = 0.5 * (rw["r0"] + rw["r1"])
            nt = max(4, int(math.ceil((tb - ta) * rmid / CELL)))
            tt = np.linspace(0, 1, nt + 1)
            R = rr[:, None] * np.ones((1, nt + 1))
            dl = 0.022 / R
            TH = (ta + dl) + ((tb - dl) - (ta + dl)) * tt[None, :]
            X, Y = R * np.cos(TH), R * np.sin(TH)
            Z = lead_h(R, rw["row"]) * np.ones_like(R)
            # cockle: each sheet bulges a little between its rolls, and the hammer leaves a faint wave
            am = rs.uniform(0.0, 0.007)
            Z += am * np.sin(PI * tt[None, :]) ** 1.2 * np.sin(PI * np.clip((R - rw["r0"]) / (rw["r1"] - rw["r0"]), 0, 1)) ** 0.8
            Z += 0.0016 * (fbm(X * 4.2 + i, Y * 4.2, 3.0, 3) - 0.5) + 0.0006 * (fbm(X * 17, Y * 17 + i, 5.0, 2) - 0.5)
            Z += dish(X, Y)
            f = tear_field(X, Y)
            curl = (0.012 + 0.05 * fbm(X * 2.3, Y * 2.3, 9.0, 2)) * ss(2.0, 1.0, f) * (f > 0.92)
            Z += curl
            if rw["row"] == 0:                                           # the drip: the last rows fold down over the outer sheet
                Z[-3, :] -= 0.007
                Z[-2, :] -= 0.022
                Z[-1, :] = lead_h(R[-1], 1) + 0.004
            P = np.stack([X, Y, Z], -1).reshape(-1, 3)
            nr = len(rr)
            idx = np.arange(nr * (nt + 1)).reshape(nr, nt + 1)
            a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
            flip = ((np.arange(nr - 1)[:, None] * 7 + np.arange(nt)[None, :] * 3 + i) % 2) == 0
            t1 = np.where(flip[..., None], np.stack([a, b, c], -1), np.stack([a, b, d], -1))
            t2 = np.where(flip[..., None], np.stack([a, c, d], -1), np.stack([b, c, d], -1))
            Tt = np.concatenate([t1.reshape(-1, 3), t2.reshape(-1, 3)])
            cx = P[Tt, 0].mean(1)
            cy = P[Tt, 1].mean(1)
            Tt = Tt[tear_field(cx, cy) >= 1.0]
            VL.append(P)
            TL.append(Tt + nv)
            nv += len(P)
        # seam rolls: a half-round capping on every boundary between sheets
        for i in range(n):
            th = edges[i]
            r_lo, r_hi = (rw["r0"] + 0.03, rw["r1"] - 0.025) if rw["row"] == 0 else (rw["r0"] + 0.09, rw["r1"] - 0.02)
            k = np.arange(r_lo, r_hi, 0.09)
            k = np.append(k, r_hi)
            xs, ys = k * math.cos(th), k * math.sin(th)
            keep = tear_field(xs, ys) > 1.08
            seams.append((th, k, keep, rw["row"]))
    Vd = np.concatenate(VL)
    Td = np.concatenate(TL)
    g = Geo()
    g.add(Vd, None, Td)
    g.build(col, "Deck_Lead", mat_lead_old(), True, 0)
    # the caps of the rolls
    sec = [(0.06, 0.0), (0.046, 0.006), (0.031, 0.018), (0.015, 0.030), (0.0, 0.034), (-0.015, 0.030), (-0.031, 0.018), (-0.046, 0.006), (-0.06, 0.0), (-0.06, -0.003), (0.06, -0.003)]
    gc = Geo()
    for th, k, keep, row in seams:
        runs, cur = [], []
        for kk, ok in zip(k, keep):
            if ok:
                cur.append(kk)
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        for run in runs:
            if len(run) < 3:
                continue
            run = np.array(run)
            # a break every ~1.3 m: caps are separate lengths lapped one over the next
            cuts = [0] + [i for i in range(1, len(run) - 1) if int((run[i] - run[0]) / 1.4) > int((run[i - 1] - run[0]) / 1.4)] + [len(run) - 1]
            cuts = sorted(set(cuts))
            for a_, b_ in zip(cuts[:-1], cuts[1:]):
                seg = run[a_:b_ + 1]
                if len(seg) < 2:
                    continue
                rr_ = np.linspace(seg[0], seg[-1] + (0.02 if b_ < len(run) - 1 else 0), max(3, int((seg[-1] - seg[0]) / 0.16) + 2))
                px, py = rr_ * math.cos(th), rr_ * math.sin(th)
                pz = lead_h(rr_, row) + 0.001 + 0.0015 * (fbm(px * 3, py * 3, 2.0, 2) - 0.5) + 0.0035 * (1 if b_ < len(run) - 1 else 0) * ss(seg[-1] - 0.1, seg[-1] + 0.02, rr_)
                path = np.stack([px, py, pz], 1)
                g_ = gc.sweep(path, sec, (0, 0, 1))
    gc.build(col, "Deck_Rolls", mat_lead_old(), True, 40)
    return rows


def build_underlay(col, rs):
    """Boards and felt showing in the tears, and the water standing in the sags."""
    gf = Geo()
    gb = Geo()
    phi0 = 0.35
    cph, sph = math.cos(phi0), math.sin(phi0)
    for rc, th, a, b, rot, sd in TEARS:
        cx, cy = rc * math.cos(math.radians(th)), rc * math.sin(math.radians(th))
        ext = 1.5 * max(a, b) + 0.35
        # felt under everything in and just round the tear
        xs = np.arange(-ext, ext + 1e-6, 0.07)
        X, Y = np.meshgrid(cx + xs, cy + xs, indexing="ij")
        f = tear_field(X, Y)
        idx = np.arange(X.size).reshape(X.shape)
        V = np.stack([X, Y, top_z(X, Y) - 0.047], -1).reshape(-1, 3)
        q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
        cxm, cym = V[q, 0].mean(1), V[q, 1].mean(1)
        gf.add(V, q[tear_field(cxm, cym) < 2.1])
        # boards laid parallel, 0.18 wide with a gap, butt-jointed
        vs = np.arange(-ext, ext, 0.188)
        for vi, v0 in enumerate(vs + rs.uniform(-0.04, 0.04)):
            us = np.arange(-ext, ext + 1e-6, 0.09)
            px = cx + us * cph - (v0 + 0.09) * sph
            py = cy + us * sph + (v0 + 0.09) * cph
            ff = tear_field(px, py)
            ok = ff < 1.85
            if ok.sum() < 3:
                continue
            ii = np.nonzero(ok)[0]
            runs = np.split(ii, np.nonzero(np.diff(ii) > 1)[0] + 1)
            for run in runs:
                if len(run) < 3:
                    continue
                if len(run) > 14 and rs.random() < 0.8:                        # a butt joint
                    cut = int(rs.integers(5, len(run) - 5))
                    parts = [run[:cut], run[cut + 1:]]
                else:
                    parts = [run]
                for pr in parts:
                    if len(pr) < 3:
                        continue
                    x_, y_ = px[pr], py[pr]
                    z_ = top_z(x_, y_) - 0.0075 + 0.0012 * (fbm(x_ * 5, y_ * 5, sd, 2) - 0.5) - 0.004 * (rs.random() < 0.15)
                    path = np.stack([x_, y_, z_], 1)
                    d = path[-1] - path[0]
                    cup = 0.0012
                    sec = [(0.088, -0.003), (0.086, 0.0), (0.05, 0.0006 + cup * 0.3), (0.0, cup * 0.5), (-0.05, 0.0006 + cup * 0.3), (-0.086, 0.0), (-0.088, -0.003), (-0.088, -0.035), (0.088, -0.035)]
                    gb.sweep(path, sec, (0, 0, 1))
    gf.build(col, "Deck_Felt", mat_felt(), False, 0)
    gb.build(col, "Deck_Boards", mat_board(), True, 35)
    # water: the puddle fills its dish to the lowest point of its rim
    gw = Geo()
    for rc, th, a, b, rot, D in PUDDLES:
        ang = np.linspace(0, TAU, 56, endpoint=False)
        cx, cy = rc * math.cos(math.radians(th)), rc * math.sin(math.radians(th))
        c, s = math.cos(rot), math.sin(rot)
        rim = np.stack([cx + a * np.cos(ang) * c - b * np.sin(ang) * s, cy + a * np.cos(ang) * s + b * np.sin(ang) * c], 1)
        zw = float(np.min(top_z(rim[:, 0], rim[:, 1])))
        edge = 1.015
        ring = np.stack([cx + edge * (a * np.cos(ang) * c - b * np.sin(ang) * s), cy + edge * (a * np.cos(ang) * s + b * np.sin(ang) * c), np.full(56, zw)], 1)
        V = np.concatenate([ring, [[cx, cy, zw]]])
        T = np.array([(56, (i + 1) % 56, i) for i in range(56)])
        gw.add(V, None, T)
    gw.build(col, "Puddles", mat_water(), False, 0)


def ticks(Lx, edge=(0.006, 0.012, 0.022), step=0.05):
    h = Lx / 2
    inner = np.linspace(-h + 0.05, h - 0.05, max(2, int((Lx - 0.1) / step)) + 1)
    e = np.array(edge)
    return np.unique(np.round(np.concatenate([[-h], -h + e, inner, h - e[::-1], [h]]), 5))


def build_patches(col, rs):
    gn, gt = Geo(), Geo()
    nail_pts = []
    for (rc, th, Lr, Wt, sd), g_ in [(p, gn) for p in PATCHES] + [(TAR_PATCH, gt)]:
        tar = g_ is gt
        cx, cy = rc * math.cos(math.radians(th)), rc * math.sin(math.radians(th))
        er, et = np.array((math.cos(math.radians(th)), math.sin(math.radians(th)))), np.array((-math.sin(math.radians(th)), math.cos(math.radians(th))))
        yaw = rs.uniform(-0.25, 0.25)
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        er, et = cy_ * er + sy_ * et, -sy_ * er + cy_ * et
        us, vs = ticks(Lr), ticks(Wt)
        U, Vv = np.meshgrid(us, vs, indexing="ij")
        e = np.minimum(Lr / 2 - np.abs(U), Wt / 2 - np.abs(Vv))
        X = cx + U * er[0] + Vv * et[0]
        Y = cy + U * er[1] + Vv * et[1]
        bead = (0.0015 + 0.0055 * ss(0.0, 0.006, e) - 0.0028 * ss(0.012, 0.03, e)) if not tar else (0.002 + 0.004 * ss(0.0, 0.01, e))
        z = top_z(X, Y) + bead + 0.0015 * (fbm(X * 6 + sd, Y * 6, 2.0, 2) - 0.5)
        if not tar and sd % 2 == 0:                                     # one corner has lifted in the wind and rolled back
            s_ = np.clip(((U - (Lr / 2 - 0.22)) + (Vv - (Wt / 2 - 0.22))) / 0.44, 0, 1)
            z = z + 0.07 * s_ ** 2.2
        idx = np.arange(X.size).reshape(X.shape)
        V = np.stack([X, Y, z], -1).reshape(-1, 3)
        q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        g_.add(V, q)
        if not tar:                                                       # clout nails along the lap
            for k in np.arange(-Lr / 2 + 0.05, Lr / 2 - 0.04, 0.075):
                p = np.array((cx + k * er[0] + (Wt / 2 - 0.028) * et[0], cy + k * er[1] + (Wt / 2 - 0.028) * et[1]))
                nail_pts.append((p[0] + CX, p[1] + CY, float(top_z(p[0], p[1])) + 0.0085))
    gn.build(col, "Deck_Patches", mat_lead_new(), False, 0)
    gt.build(col, "Deck_TarPatch", mat_tar(), False, 0)
    L.scatter_at(col, PRE + "Deck_Clouts", dome_mesh("Rivet_mesh"), np.array(nail_pts), np.tile((0, 0, 1.0), (len(nail_pts), 1)), None, 0.0075 * rs.uniform(0.85, 1.15, len(nail_pts)), 6)


def build_flashing(col, rs):
    """Lead dressed up the outside of the curb."""
    n = 120
    ang = np.linspace(0, TAU, n, endpoint=False)
    r = CURB_R1 + 0.006
    h0 = lead_h(r, 0)
    top = h0 + 0.12 + 0.07 * fbm(np.cos(ang) * 3, np.sin(ang) * 3, 4.0, 3)
    rings = [(r + 0.034, np.full(n, h0 + 0.001)), (r + 0.002, np.full(n, h0 + 0.004)), (r + 0.002, top)]
    V = np.concatenate([np.stack([rr * np.cos(ang), rr * np.sin(ang), zz], 1) for rr, zz in rings])
    i = np.arange(n)
    j = (i + 1) % n
    Q = np.concatenate([np.stack([i, j, j + n, i + n], 1), np.stack([i + n, j + n, j + 2 * n, i + 2 * n], 1)])
    g = Geo()
    g.add(V, Q)
    g.build(col, "Curb_Flashing", mat_lead_old(), True, 0)


# ================================================================================================================ the hatch
PIN_Z = ZC + 0.036
LEAF_Y = (-1.15, 1.15)                                    # where the straps and the battens run
LEAF_THETA = {"E": math.radians(104), "W": math.radians(95.5)}
HINGE_X = 1.64


def leaf_frame(side):
    """u (from the pin along the leaf), e2 (along the hinge), n (up when closed), H (the pin axis point) in local plan."""
    th = LEAF_THETA[side]
    if side == "E":
        u, e2, n, H = np.array((-math.cos(th), 0, math.sin(th))), np.array((0, -1.0, 0)), np.array((math.sin(th), 0, math.cos(th))), np.array((HINGE_X, 0, PIN_Z))
    else:
        u, e2, n, H = np.array((math.cos(th), 0, math.sin(th))), np.array((0, 1.0, 0)), np.array((-math.sin(th), 0, math.cos(th))), np.array((-HINGE_X, 0, PIN_Z))
    return u, e2, n, H


def build_curb(col, rs):
    d = C.drum((CX, CY, CURB_Z0), CURB_R0, CURB_Z1 - CURB_Z0, CURB_R0)
    quads, d1 = [], []
    for k, (z0, z1) in enumerate(((CURB_Z0, 43.2), (43.2, CURB_Z1))):
        n = 19 + k
        e = np.linspace(0, d.length, n + 1) + (0.37 * d.length / n if k else 0.0) + rs.uniform(-0.06, 0.06, n + 1)
        quads.append(C.box_quads(e[:-1] + 0.004, e[1:] - 0.004, z0 + 0.004, z1 - 0.004))
        d1.append(np.full(n, CURB_R1 - CURB_R0) + rs.uniform(-0.012, 0.012, n))
    C.prisms(col, PRE + "Curb", d, np.concatenate(quads), 0.0, np.concatenate(d1), 0.035, 5, None, True, 0.01, tone=(0.5, 0.17))


def build_hatch(col, rs):
    mid = (44.07 + ZC) / 2
    items = [dict(p0=world((1.75, -1.9, mid)), p1=world((1.75, 1.9, mid)), b=0.30, d=0.28), dict(p0=world((-1.75, -1.9, mid)), p1=world((-1.75, 1.9, mid)), b=0.30, d=0.28),
             dict(p0=world((-1.6, 1.75, mid)), p1=world((1.6, 1.75, mid)), b=0.30, d=0.28), dict(p0=world((-1.6, -1.75, mid)), p1=world((1.6, -1.75, mid)), b=0.30, d=0.28)]
    pegs = [(world((sx * 1.75, sy * 1.75, mid)), (0, 0, 1), 0.15) for sx in (-1, 1) for sy in (-1, 1)]
    timber.members(col, PRE + "Hatch_Coaming", items, 21, pegs)
    # the scuttle boards that close the gap between the square coaming and the round curb
    gb = Geo()
    zt = CURB_Z1
    for side in "EWNS":
        for yv in np.arange(-1.9 if side in "NS" else -1.52, 1.9 if side in "NS" else 1.52, 0.175):
            w = 0.177
            ymid = yv + 0.0875
            xmax = math.sqrt(max(2.55 ** 2 - ymid ** 2, 0.5)) - rs.uniform(0, 0.05)
            x0 = 1.55
            ln = xmax - x0
            if ln < 0.2:
                continue
            c = np.array(((x0 + xmax) / 2, ymid, zt + 0.0375 + 0.0006 * rs.standard_normal()))
            if side == "E":
                ax, ay = (1, 0, 0), (0, 1, 0)
            elif side == "W":
                c[0] = -c[0]
                ax, ay = (1, 0, 0), (0, 1, 0)
            elif side == "N":
                c = np.array((ymid, c[0], c[2]))
                ax, ay = (0, 1, 0), (1, 0, 0)
            else:
                c = np.array((ymid, -c[0], c[2]))
                ax, ay = (0, 1, 0), (1, 0, 0)
            gb.box(c, ax, ay, (0, 0, 1), ln / 2, w / 2, 0.0375, 0.006)
    gb.build(col, "Hatch_Scuttle", mat_board(), True, 35)
    gi = Geo()
    dome_list = []
    for sx in (-1, 1):
        for sy in (-1, 1):                                    # corner straps on the coaming
            gi.bar((sx * 1.75, sy * 1.12, ZC + 0.006), (sx * 1.75, sy * 1.84, ZC + 0.006), 0.012, 0.085)
            gi.bar((sx * 1.12, sy * 1.75, ZC + 0.006), (sx * 1.58, sy * 1.75, ZC + 0.006), 0.012, 0.085)
            gi.box((sx * 1.75, sy * 1.75, ZC + 0.007), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.075, 0.075, 0.0075, 0.004)
            for t_ in (0.0, 0.14, 0.28, 0.42, 0.56, 0.70):
                dome_list += [(sx * 1.75, sy * (1.14 + t_), ZC + 0.012), (sx * (1.14 + t_), sy * 1.75, ZC + 0.012)]
    for p in dome_list:
        gi.dome(p, (0, 0, 1), 0.0115, 0.008, 6)
    # the pintle plates, ears and pins of the hinges
    for sx in (-1, 1):
        for y0 in LEAF_Y:
            x = sx * HINGE_X
            gi.box((x, y0, ZC + 0.006), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.14, 0.085, 0.006, 0.003)
            for ey in (-1, 1):
                gi.box((x, y0 + ey * 0.0485, (ZC + 0.012 + PIN_Z + 0.03) / 2), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.026, 0.007, (PIN_Z + 0.03 - ZC - 0.012) / 2, 0.003)
            gi.lathe((x, y0 - 0.075, PIN_Z), (0, 1, 0), [(0.0105, 0.0), (0.0105, 0.15)], 10)
            for ey in (-1, 1):
                gi.dome((x, y0 + ey * 0.0765, PIN_Z), (0, ey, 0), 0.0155, 0.01, 8)
            for dx, dy in ((-0.09, -0.05), (0.09, -0.05), (-0.09, 0.05), (0.09, 0.05)):
                gi.dome((x + dx, y0 + dy, ZC + 0.012), (0, 0, 1), 0.0095, 0.007, 6)
    gi.build(col, "Hatch_Iron", mats.wrought_iron(), True, 40)
    gap("hinge: plate top to strap ring bottom (m)", (PIN_Z - 0.0245) - (ZC + 0.012))
    gap("hinge: ear inner face to strap ring end (m)", (0.0485 - 0.007) - 0.0375)


def build_leaves(col, rs):
    gi = Geo()
    gfelt = Geo()
    for side in "EW":
        u, e2, n, H = leaf_frame(side)
        # the boards: timber.boards lays them about its origin; this matrix carries them to the pin
        M = Matrix.Identity(4)
        tr = H + 0.825 * u - 1.6 * e2
        for i in range(3):
            M[i][0], M[i][1], M[i][2], M[i][3] = u[i], e2[i], n[i], tr[i] + (CX, CY, 0)[i]
        objs = timber.boards(col, PRE + f"Leaf_{side}_Boards", (0, 0, 0), (0, 1, 0), 3.2, 1.55, -0.03, 0.06, 8, 70 + (side == "W"), "oak")
        core.place(objs, matrix=M)
        gl = Geo()
        gf_ = Geo()
        gf_.box((0.85, 0.0, -0.0925), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.775, 1.6, 0.0025, 0.001)      # tarred felt behind the boards: no light through the joints
        gf_.apply(lambda V, u=u, e2=e2, n=n, H=H: H + V[:, 0:1] * u + V[:, 1:2] * e2 + V[:, 2:3] * n)
        gfelt.merge(gf_)
        for y0 in (-1.15, 0.0, 1.15):                                    # battens across the underside
            gl.box((0.85, y0, -0.115), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.73, 0.047, 0.026, 0.004)
        for y0 in LEAF_Y:                                                # strap hinges on the top face
            for k0 in range(8):
                f0, f1 = 0.02 + 0.1375 * k0, 0.02 + 0.1375 * (k0 + 1)
                w = 0.075 * (1.0 if k0 < 5 else (0.95, 0.85, 0.65)[k0 - 5])
                gl.bar((f0, y0, -0.0245), (f1 + 0.002, y0, -0.0245), w, 0.011, (0, 1, 0), 0.002)
            gl.lathe((0.0, y0 - 0.0375, 0.0), (0, 1, 0), [(0.0125, 0.0), (0.0245, 0.0), (0.0245, 0.075), (0.0125, 0.075)], 14)
            for bl in (0.16, 0.42, 0.68, 0.92):
                gl.dome((bl, y0, -0.0135), (0, 0, 1), 0.0105, 0.008, 6)
        for y0 in (-0.62, 0.62):                                         # ring bolts at the free edge
            gl.box((1.46, y0, -0.0245), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.06, 0.06, 0.0055, 0.003)
            gl.torus((1.46, y0, 0.03), (0, 1, 0), 0.045, 0.0105, 20, 7)
            for dx, dy in ((-0.04, -0.04), (0.04, -0.04), (-0.04, 0.04), (0.04, 0.04)):
                gl.dome((1.46 + dx, y0 + dy, -0.019), (0, 0, 1), 0.009, 0.006, 6)
        gl.apply(lambda V, u=u, e2=e2, n=n, H=H: H + V[:, 0:1] * u + V[:, 1:2] * e2 + V[:, 2:3] * n)
        gi.merge(gl)
    gi.build(col, "Leaf_Iron", mats.wrought_iron(), True, 40)
    gfelt.build(col, "Leaf_Felt", mat_felt(), False, 0)


PROP_FEET = {"E": 2.85, "W": -2.9}


def build_props(col, rs):
    items = []
    for side in "EW":
        u, e2, n, H = leaf_frame(side)
        fx = PROP_FEET[side]
        for yv in (-0.95, 0.95):
            face = H + u * 1.15 + e2 * (yv * e2[1]) + n * (-0.03)
            a = np.array((0.0, 1.0, 0.0))
            dp = unit(np.array((fx, yv, 43.65)) - face)
            b = unit(np.cross(dp, a))
            corner = 0.08 * (abs(float(np.dot(a, n))) + abs(float(np.dot(b, n))))
            top = face + n * corner
            gap("prop %s %+.2f: top corner to leaf face" % (side, yv), float(np.dot(top - face, n)) - corner)
            chock_top = float(top_z(fx, yv)) + 0.09
            foot = np.array((fx, yv, chock_top + 0.1))
            for _ in range(4):
                t_dir = unit(foot - top)
                b2 = unit(np.cross(t_dir, a))
                cz = 0.08 * abs(float(b2[2]))
                foot = np.array((fx, yv, chock_top + cz))
            gap("prop %s %+.2f: foot corner to chock top" % (side, yv), float(foot[2] - cz - chock_top))
            items.append(dict(p0=world(foot), p1=world(top), b=0.16, d=0.16, up=(0, 1, 0)))
            items.append(dict(p0=world((fx - 0.32, yv, chock_top - 0.045)), p1=world((fx + 0.32, yv, chock_top - 0.045)), b=0.20, d=0.09))
    timber.members(col, PRE + "Leaf_Props", items, 91)


# ================================================================================================================ the hoist
def pack_under(gi_blocks, p0, p1, zbot, width=0.26, step=0.5, seed=0):
    """Oak packing pieces under a timber that rests on the sloping deck: returns member dicts."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(2, int(np.linalg.norm(p1 - p0) / step) + 1)
    out = []
    for t in np.linspace(0.04, 0.96, n):
        p = p0 + (p1 - p0) * t
        ztop = float(top_z(p[0], p[1]))
        h = zbot - ztop
        if h > 0.012:
            d = unit(p1 - p0)
            out.append(dict(p0=world((p[0] - d[0] * 0.17, p[1] - d[1] * 0.17, ztop + h / 2 - 0.002)), p1=world((p[0] + d[0] * 0.17, p[1] + d[1] * 0.17, ztop + h / 2 - 0.002)), b=width, d=h + 0.004, stop=0.02, chamfer=0.006))
    return out


LEGS = {}
AXES = []


def hoist_geometry():
    for sx in (-1, 1):
        for sy in (-1, 1):
            LEGS[(sx, sy)] = (np.array((sx * FOOT_X, sy * FOOT_Y, FOOT_Z)), np.array((sx * APEX_X, sy * APEX_Y, LEG_TOP_Z + 0.06)))


def leg_at(sx, sy, z):
    f, t = LEGS[(sx, sy)]
    k = (z - f[2]) / (t[2] - f[2])
    return f + (t - f) * k


def build_frame(col, rs):
    hoist_geometry()
    items, packs = [], []
    for sx in (-1, 1):
        zs_top = float(top_z(sx * FOOT_X, 0.0)) + 0.24 + 0.002
        packs += pack_under(None, (sx * FOOT_X, -2.75, 0), (sx * FOOT_X, 2.75, 0), zs_top - 0.24)
        items.append(dict(p0=world((sx * FOOT_X, -2.75, zs_top - 0.12)), p1=world((sx * FOOT_X, 2.75, zs_top - 0.12)), b=0.30, d=0.24))
        for sy in (-1, 1):
            f, t = LEGS[(sx, sy)]
            f = f.copy()
            f[2] = zs_top - 0.03
            items.append(dict(p0=world(f), p1=world(t), b=0.32, d=0.32, up=(1, 0, 0)))
            LEGS[(sx, sy)] = (f, t)
        z1, z2 = 45.2, 50.2
        for z in (z1, z2):
            a_, b_ = leg_at(sx, -1, z), leg_at(sx, 1, z)
            items.append(dict(p0=world(a_), p1=world(b_), b=0.2, d=0.22))
        if sx > 0:                                                       # the east frame is braced with a cross
            for sy in (-1, 1):
                items.append(dict(p0=world(leg_at(sx, sy, 45.6)), p1=world(leg_at(sx, -sy, 49.5)), b=0.14, d=0.16))
    # stringers tie the two frames together along the beam, outside the chains and the leaves
    for sy in (-1, 1):
        zz = 47.4
        items.append(dict(p0=world(leg_at(-1, sy, zz) + (0.0, 0.0, 0.0)), p1=world(leg_at(1, sy, zz)), b=0.20, d=0.22, up=(0, 0, 1)))
    # the head beam
    items.append(dict(p0=world((-BEAM_HALF, 0, ZB)), p1=world((BEAM_HALF, 0, ZB)), b=0.36, d=0.44, sag=0.012, chamfer=0.03))
    pegs = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            pegs.append((world((sx * APEX_X, sy * 0.19, ZB + 0.13)), (0, 0, 1), 0.2))
    for it in items:
        AXES.append((np.array(it["p0"]) - (CX, CY, 0), np.array(it["p1"]) - (CX, CY, 0), 0.5 * max(it["b"], it["d"]) * 1.2))
    timber.members(col, PRE + "Hoist_Timbers", items, 31, pegs)
    timber.members(col, PRE + "Hoist_Packing", packs, 32) if packs else None
    for (sx, sy), (f_, t_) in LEGS.items():
        ax = unit(t_ - f_)
        a = unit(np.cross(ax, (1, 0, 0)))
        b = unit(np.cross(ax, a))
        top_lo = min((t_ + 0.16 * (ka * a + kb * b))[2] for ka in (-1, 1) for kb in (-1, 1))
        foot_lo = min((f_ + 0.16 * (ka * a + kb * b))[2] for ka in (-1, 1) for kb in (-1, 1))
        zs_top = float(top_z(sx * FOOT_X, 0.0)) + 0.24 + 0.002
        gap("leg %+d%+d: lowest corner of the top cut to beam underside (+ = gap)" % (sx, sy), top_lo - (ZB - 0.22))
        gap("leg %+d%+d: foot sunk below sleeper top" % (sx, sy), -(zs_top - foot_lo))


def build_frame_iron(col, rs):
    gi = Geo()
    for sx in (-1, 1):
        for sy in (-1, 1):
            f, t = LEGS[(sx, sy)]
            ax = unit(t - f)
            a = unit(np.cross(ax, (1, 0, 0)))
            b = unit(np.cross(ax, a))
            for z, w in ((LEG_TOP_Z - 0.28, 0.11), (50.2, 0.09), (47.4, 0.09), (45.2, 0.09), (44.45, 0.12)):
                c = leg_at(sx, sy, z)
                gi.loop(c, ax, a, b, 0.16, 0.16, w, 0.014)
                for k in (-1, 1):
                    gi.dome(c + k * a * (0.176 + 0.007), tuple(k * a), 0.02, 0.012, 7)
    for sx in (-1, 1):                                                   # straps round the beam at the legs, drift bolts through it
        for dx in (-0.45, 0.45):
            gi.loop((sx * APEX_X + dx, 0, ZB), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.18, 0.22, 0.11, 0.014)
            for yv in (-1, 1):
                gi.dome((sx * APEX_X + dx, yv * 0.198, ZB + 0.0), (0, yv, 0), 0.024, 0.014, 8)
        for sy in (-1, 1):
            gi.box((sx * APEX_X, sy * 0.19, ZB + 0.225), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.07, 0.07, 0.007, 0.004)
            gi.dome((sx * APEX_X, sy * 0.19, ZB + 0.232), (0, 0, 1), 0.04, 0.025, 8)
    gi.loop((-BEAM_HALF + 0.1, 0, ZB), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.18, 0.22, 0.1, 0.014)
    gi.loop((BEAM_HALF - 0.1, 0, ZB), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.18, 0.22, 0.1, 0.014)
    # the sheave blocks
    for key, (xw, wy) in WHEEL.items():
        ys = np.array((wy - 0.165, wy + 0.165))
        gi.box((xw, wy, BB - 0.01), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.21, 0.19, 0.01, 0.004)
        for y0 in ys:
            gi.box((xw, y0, BB - 0.29), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.19, 0.0125, 0.28, 0.01)
        gi.lathe((xw, wy - 0.23, AX_Z), (0, 1, 0), [(0.028, 0.0), (0.028, 0.46)], 12)
        for k in (-1, 1):
            gi.dome((xw, wy + k * 0.2, AX_Z), (0, k, 0), 0.045, 0.03, 8)
            for dx in (-0.14, 0.14):
                gi.dome((xw + dx, wy + k * 0.1775, BB - 0.03), (0, k, 0), 0.02, 0.012, 7)
        prof = [(0.0, -0.15), (0.06, -0.15), (0.30, -0.15), (0.30, -0.13), (0.272, -0.122), (0.2495, -0.118), (0.2495, -0.042), (0.272, -0.034), (0.29, -0.024), (0.29, 0.024), (0.272, 0.034),
                (0.2495, 0.042), (0.2495, 0.118), (0.272, 0.122), (0.30, 0.13), (0.30, 0.15), (0.06, 0.15), (0.0, 0.15)]
        gi.lathe((xw, wy, AX_Z), (0, 1, 0), prof, 40)
        gap("sheave %s: wheel flange top to bearer underside" % key, BB - (AX_Z + 0.30))
    gi.build(col, "Hoist_Iron", mats.wrought_iron(), True, 40)
    # the bearers under the beam
    items = [dict(p0=world((WHEEL["S"][0], -0.62, ZB - 0.32)), p1=world((WHEEL["S"][0], 0.02, ZB - 0.32)), b=0.34, d=0.2), dict(p0=world((WHEEL["N"][0], -0.02, ZB - 0.32)), p1=world((WHEEL["N"][0], 0.62, ZB - 0.32)), b=0.34, d=0.2)]
    timber.members(col, PRE + "Hoist_Bearers", items, 33)


# ---- chains over the sheaves, down to the rings in the hatch -------------------------------------------------------
LK, WKL, WR = 0.12, 0.0744, 0.0125
PITCH0 = LK - 3.7 * WR
CHAINS = [("S", -1, -1), ("S", 1, +1), ("N", -1, -1), ("N", 1, +1)]          # wheel, side of the wheel, which way the wrap on the drum walks
RING_Z, RING_R = 41.80, 0.14
SP_Z = 41.40


def chain_polyline(wkey, k, adv, turns=2.0):
    xw, wy = WHEEL[wkey]
    y = wy + 0.08 * k
    c1, r1 = np.array((DRUM[0], DRUM[1])), DRUM[2] + WR
    c2, r2 = np.array((xw, AX_Z)), RG
    d = c2 - c1
    D = float(np.linalg.norm(d))
    psi = math.atan2(d[1], d[0]) + math.acos((r1 - r2) / D)
    nv = np.array((math.cos(psi), math.sin(psi)))
    T1, T2 = c1 + r1 * nv, c2 + r2 * nv
    th = np.linspace(psi + turns * TAU, psi, int(turns * TAU * r1 / 0.01))
    arc1 = np.stack([c1[0] + r1 * np.cos(th), y + adv * (th - psi) / TAU * 0.085, c1[1] + r1 * np.sin(th)], 1)
    chord = float(np.linalg.norm(T2 - T1))
    strand = catenary((T1[0], y, T1[1]), (T2[0], y, T2[1]), chord * 1.0025, int(chord / 0.01))
    th2 = np.linspace(psi, 0.0, int(psi * r2 / 0.01))
    arc2 = np.stack([xw + r2 * np.cos(th2), np.full(len(th2), y), AX_Z + r2 * np.sin(th2)], 1)
    ztop = RING_Z + math.sqrt(RING_R ** 2 - 0.08 ** 2)
    zend = ztop - 0.5 * PITCH0
    load = np.stack([np.full(int((AX_Z - zend) / 0.01), xw + r2), np.full(int((AX_Z - zend) / 0.01), y), np.linspace(AX_Z, zend, int((AX_Z - zend) / 0.01))], 1)
    pts = np.concatenate([arc1, strand[1:], arc2[1:], load[1:]])
    return pts, th[0], c1, r1, psi


def build_chains(col, rs):
    allp = []
    for i, (wk, k, adv) in enumerate(CHAINS):
        pts, th_s, c1, r1, psi = chain_polyline(wk, k, adv)
        obs, n, cen = chain_object(col, f"Chain_{wk}{'ab'[(k + 1) // 2]}", pts, PITCH0, WKL, WR, 500 + i, (0, 1, 0), "x")
        allp.append(pts)
        ztop = RING_Z + math.sqrt(RING_R ** 2 - 0.08 ** 2)
        gap(f"chain {wk}{k:+d}: last link centre to master ring top wire", cen[-1][2] - ztop)
        print(f"  towertop chain {wk}{k:+d}: {n} links, {path_len(pts):.2f} m")
        # clearance of the whole run from every timber it passes
        worst = (9.0, "")
        sub = pts[::4]
        for p0, p1, hw in AXES:
            dv = p1 - p0
            tt = np.clip(((sub - p0) @ dv) / float(dv @ dv), 0, 1)
            dd = np.linalg.norm(sub - (p0 + tt[:, None] * dv), axis=1).min() - hw - WR
            if dd < worst[0]:
                worst = (dd, "member")
        gap(f"chain {wk}{k:+d}: least clearance from any timber", worst[0])
    return allp


def build_rings_and_spreader(col, rs):
    gi = Geo()
    MW = metal._MW()
    g = MW.G()
    pts = {}
    for key, (xw, wy) in WHEEL.items():
        pts[key] = (xw + RG, wy)
        gi.torus((xw + RG, wy, RING_Z), (1, 0, 0), RING_R, 0.0135, 36, 8)
    A, B = np.array(pts["S"]), np.array(pts["N"])
    dvec = B - A
    ln = float(np.linalg.norm(dvec))
    d = np.array((dvec[0], dvec[1], 0.0)) / ln
    side = np.array((-d[1], d[0], 0.0))
    mid = (A + B) / 2
    gi.box((mid[0], mid[1], SP_Z), d, side, (0, 0, 1), ln / 2 + 0.07, 0.045, 0.075, 0.008)
    pad_top = SP_Z + 0.075 + 0.006
    lug_c = pad_top + 0.05
    for e in (A, B):
        gi.box((e[0], e[1], SP_Z + 0.075 + 0.003), d, side, (0, 0, 1), 0.09, 0.07, 0.003, 0.002)
        gi.torus((e[0], e[1], lug_c), (1, 0, 0), 0.05, 0.014, 28, 8)
    # shackle links, in the x-z plane: inner top rests on the master ring's wire, inner bottom carries the lug ring's wire
    in_top = RING_Z - RING_R + 0.0135
    in_bot = lug_c + 0.05 - 0.014
    wr2 = 0.02
    Lk2, Wk2 = (in_top - in_bot) + 4 * wr2, 0.12
    zc = (in_top + in_bot) / 2
    for e in (A, B):
        Mx = Matrix.Identity(4)
        for i, (c0, c1, c2, c3) in enumerate(((0, 1, 0, e[0]), (0, 0, 1, e[1]), (1, 0, 0, zc))):
            Mx[i][0], Mx[i][1], Mx[i][2], Mx[i][3] = c0, c1, c2, c3
        MW.link(g, Mx, Lk2, Wk2, wr2, 7, 8)
    gap("shackle link inner length minus (ring wire top to lug wire top)", (Lk2 - 4 * wr2) - (in_top - in_bot))
    # hooks hang from lugs under the spreader
    hooks = []
    for t in (0.2, 0.8):
        p = A + dvec * t
        lc = SP_Z - 0.075 - 0.012 - 0.012 + 0.0
        lug2 = SP_Z - 0.075 - 0.012 - 0.04
        gi.torus((p[0], p[1], lug2 + 0.0), (1, 0, 0), 0.04, 0.012, 24, 7)
        eye_top_wire = (lug2 + 0.04) - 0.012 - 0.013
        eye_c = eye_top_wire - 0.05
        gi.torus((p[0], p[1], eye_c), (0, 1, 0), 0.05, 0.013, 26, 7)
        hp = hook_path(p, eye_c - 0.05 - 0.013 + 0.02)
        rad = np.linspace(0.024, 0.012, len(hp))
        rad[:10] = 0.024
        gi.tube(hp, rad, 10, True)
        hooks.append(p)
    gap("hook eye top wire to lug ring inner top", (lug2 + 0.04) - 0.012 - (eye_top_wire + 0.013))
    # the terminal block that the cables end in
    gi.box((mid[0], mid[1], SP_Z + 0.075 + 0.06), d, side, (0, 0, 1), 0.085, 0.055, 0.06, 0.01)
    for k in (-1, 1):
        gi.lathe((mid[0] + d[0] * k * 0.04, mid[1] + d[1] * k * 0.04, SP_Z + 0.075 + 0.12), (0, 0, 1), [(0.03, 0.0), (0.03, 0.05), (0.022, 0.06)], 12)
    gi.build(col, "Hoist_Rings", mats.wrought_iron(), True, 40)
    ob = core.link(col, PRE + "Hoist_Shackles", g.mesh("shackles", [mats.wrought_iron()]))
    ob.location = (CX, CY, 0)
    return dict(mid=(mid[0], mid[1]), top=SP_Z + 0.075 + 0.175, d=d)


def hook_path(p, z0):
    shank = [(p[0], p[1], z0 - 0.012 * k) for k in range(0, 10)]
    zc = z0 - 0.108 - 0.085
    arc = [(p[0] + 0.085 + 0.085 * math.cos(math.pi + a), p[1], zc + 0.085 * math.sin(math.pi + a)) for a in np.linspace(0.0, 1.3 * math.pi, 22)]
    return np.array(shank + arc[1:])


# ---- the windlass ------------------------------------------------------------------------------------------------------
WL_X, WL_Z, WL_R = DRUM
WL_Y = 1.15


def star_prism(c, axis, radii, thick):
    """A toothed wheel: radii is a list of (angle, radius) going round counter-clockwise about `axis`; thick along it."""
    c = np.asarray(c, float)
    ax = unit(axis)
    a, b = perp(ax)
    ang = np.array([q[0] for q in radii])
    rr = np.array([q[1] for q in radii])
    ring = c + (rr * np.cos(ang))[:, None] * a + (rr * np.sin(ang))[:, None] * b
    n = len(ring)
    V = np.concatenate([ring - ax * thick / 2, ring + ax * thick / 2, (c - ax * thick / 2)[None], (c + ax * thick / 2)[None]])
    i = np.arange(n)
    j = (i + 1) % n
    Q = np.stack([i, j, j + n, i + n], 1)
    T = np.concatenate([np.stack([np.full(n, 2 * n), j, i], 1), np.stack([np.full(n, 2 * n + 1), i + n, j + n], 1)])
    return V, Q, T


def build_windlass(col, rs):
    items, packs = [], []
    gi = Geo()
    for sy in (-1, 1):
        y = sy * WL_Y
        xs0, xs1 = -5.95, -4.05
        zbot = max(float(top_z(x, y)) for x in np.linspace(xs0, xs1, 12)) + 0.002
        packs += pack_under(None, (xs0, y, 0), (xs1, y, 0), zbot, 0.24, 0.45)
        zs = zbot + 0.11
        items.append(dict(p0=world((xs0, y, zs)), p1=world((xs1, y, zs)), b=0.24, d=0.22))
        items.append(dict(p0=world((WL_X, y, zs + 0.05)), p1=world((WL_X, y, 45.62)), b=0.26, d=0.24, up=(1, 0, 0)))
        for xe in (xs0 + 0.12, xs1 - 0.12):
            items.append(dict(p0=world((xe, y, zs + 0.1)), p1=world((WL_X + 0.07 * np.sign(xe - WL_X), y, 45.0)), b=0.14, d=0.14, up=(0, 1, 0)))
        gi.loop((WL_X, y, WL_Z), (0, 0, 1), (1, 0, 0), (0, 1, 0), 0.12, 0.13, 0.09, 0.014)
        for k in (-1, 1):
            gi.dome((WL_X + k * 0.145, y, WL_Z), (k, 0, 0), 0.02, 0.012, 7)
    items.append(dict(p0=world((WL_X, -WL_Y, 44.05)), p1=world((WL_X, WL_Y, 44.05)), b=0.18, d=0.18))
    for it in items:
        AXES.append((np.array(it["p0"]) - (CX, CY, 0), np.array(it["p1"]) - (CX, CY, 0), 0.5 * max(it["b"], it["d"]) * 1.2))
    timber.members(col, PRE + "Windlass_Frame", items, 41)
    if packs:
        timber.members(col, PRE + "Windlass_Packing", packs, 42)
    timber.turned(col, PRE + "Windlass_Drum", world((WL_X, -1.03, WL_Z)), [(0.19, 0.0), (0.2, 0.012), (0.2, 2.048), (0.19, 2.06)], 43, (0, 1, 0), 30)
    gi.lathe((WL_X, -1.46, WL_Z), (0, 1, 0), [(0.045, 0.0), (0.045, 2.92)], 14)
    for sy in (-1, 1):
        gi.lathe((WL_X, -1.03 if sy < 0 else 1.016, WL_Z), (0, 1, 0), [(0.0, 0.0), (0.212, 0.0), (0.212, 0.014), (0.0, 0.014)], 28)
        gi.dome((WL_X, sy * 1.46, WL_Z), (0, sy, 0), 0.06, 0.04, 10)
    for yb in (-0.93, -0.16, 0.16, 0.93):
        gi.lathe((WL_X, yb - 0.03, WL_Z), (0, 1, 0), [(0.19, 0.0), (0.2095, 0.0), (0.2095, 0.06), (0.19, 0.06)], 30)
    # the ratchet wheel outside the south post, and its pawl
    teeth = 22
    outline = []
    for k in range(teeth):
        a0 = TAU * k / teeth
        outline += [(a0, 0.272), (a0 + 0.04, 0.31), (a0 + TAU / teeth * 0.82, 0.31), (a0 + TAU / teeth * 0.9, 0.272)]
    gi.add(*star_prism((WL_X, -1.36, WL_Z), (0, 1, 0), outline, 0.04))
    gi.lathe((WL_X, -1.38, WL_Z), (0, 1, 0), [(0.0, 0.0), (0.075, 0.0), (0.075, 0.05), (0.0, 0.05)], 16)
    pivot = np.array((WL_X + 0.36, -1.36, WL_Z + 0.42))
    tooth = np.array((WL_X + 0.31 * math.cos(1.05), -1.36, WL_Z + 0.31 * math.sin(1.05)))
    gi.lathe((pivot[0], -1.27, pivot[2]), (0, 1, 0), [(0.016, 0.0), (0.016, 0.19)], 10)
    gi.dome((pivot[0], -1.46, pivot[2]), (0, -1, 0), 0.026, 0.016, 8)
    gi.bar(pivot, tooth, 0.036, 0.045, (0, 1, 0), 0.004)
    gap("pawl tip to tooth tip (m)", 0.0)
    # the cranks on the north end
    for ang in (math.radians(32), math.radians(212)):
        e = np.array((math.cos(ang), 0, math.sin(ang)))
        p0 = np.array((WL_X, 1.33, WL_Z))
        gi.lathe((WL_X, 1.27, WL_Z), (0, 1, 0), [(0.0, 0.0), (0.07, 0.0), (0.07, 0.11), (0.0, 0.11)], 14)
        gi.bar(p0 + e * 0.04, p0 + e * 0.62, 0.034, 0.065, (0, 1, 0), 0.006)
        gi.dome(p0 + e * 0.62, (0, 1, 0), 0.045, 0.03, 8)
        timber.turned(col, PRE + "Windlass_Handle_%d" % int(math.degrees(ang)), world(p0 + e * 0.58 + (0, 0.02, 0)), [(0.022, 0.0), (0.03, 0.04), (0.034, 0.12), (0.03, 0.24), (0.04, 0.29), (0.0, 0.3)], 44 + int(ang * 10), (0, 1, 0), 18)
    gi.build(col, "Windlass_Iron", mats.wrought_iron(), True, 40)
    # the clamps that hold the chain ends on the drum, and the staples
    gc = Geo()
    for (wk, k, adv) in CHAINS:
        pts, th_s, c1, r1, psi = chain_polyline(wk, k, adv)
        p = pts[0]
        radial = np.array((p[0] - c1[0], 0.0, p[2] - c1[1]))
        radial = unit(radial)
        gc.box(np.array((p[0], p[1], p[2])) + radial * 0.002, np.cross((0, 1, 0), radial), (0, 1, 0), radial, 0.045, 0.045, 0.016, 0.005)
        for dy in (-0.028, 0.028):
            gc.dome(np.array((p[0], p[1] + dy, p[2])) + radial * 0.02, tuple(radial), 0.011, 0.008, 6)
    gc.build(col, "Windlass_Clamps", mats.wrought_iron(), True, 40)
    # the storm lantern on the south post
    lx, ly = WL_X - 0.5, -WL_Y
    hook = np.array([(WL_X, ly, 45.5), (WL_X, ly, 45.8), (WL_X - 0.15, ly, 45.88), (WL_X - 0.35, ly, 45.857), (lx, ly, 45.857), (lx - 0.06, ly, 45.84), (lx - 0.085, ly, 45.8)])
    hook = np.array([np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, len(hook)), hook[:, k]) for k in range(3)]).T
    gl = Geo()
    gl.tube(hook, 0.0075, 8, True)
    gl.box((WL_X, ly, 45.46), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.16, 0.14, 0.012, 0.004)
    cap_top = 45.77
    ringc = 45.857 + 0.0075 + 0.005 - 0.04
    gl.torus((lx, ly, ringc), (0, 1, 0), 0.04, 0.005, 24, 6)
    gl.torus((lx, ly, cap_top + 0.012), (1, 0, 0), 0.012, 0.004, 14, 6)
    base_z = cap_top - 0.42
    gl.lathe((lx, ly, base_z), (0, 0, 1), [(0.0, 0.0), (0.082, 0.0), (0.088, 0.012), (0.074, 0.034), (0.0, 0.034)], 24)
    gl.lathe((lx, ly, cap_top - 0.07), (0, 0, 1), [(0.0, 0.0), (0.062, 0.0), (0.078, 0.02), (0.07, 0.04), (0.03, 0.062), (0.026, 0.07), (0.0, 0.07)], 24)
    for k in range(4):
        a_ = PI / 4 + k * PI / 2
        gl.tube(np.array([(lx + 0.066 * math.cos(a_), ly + 0.066 * math.sin(a_), base_z + 0.03), (lx + 0.066 * math.cos(a_), ly + 0.066 * math.sin(a_), cap_top - 0.065)]), 0.0045, 6, True)
    gl.build(col, "Lantern_Iron", mats.wrought_iron(), True, 40)
    gg = Geo()
    gg.lathe((lx, ly, base_z + 0.03), (0, 0, 1), [(0.0, 0.0), (0.057, 0.0), (0.062, 0.07), (0.058, 0.2), (0.052, 0.285), (0.0, 0.285)], 24)
    gg.build(col, "Lantern_Glass", mat_glass(), True, 0)
    oo, li = fire.flame(col, PRE + "Lantern_Flame", world((lx, ly, base_z + 0.06)), 0.04, 0.04, 0.085, 160.0)
    LIGHTS.extend([("Fire_" + n, *rest) for n, *rest in li])
    gap("lantern bail ring over the hook bar (m)", 0.0)
    return dict(lantern=(lx, ly, base_z))


# ================================================================================================================ the parapet, as built by the room
_CROWN = {}


def crown():
    """Vertices of the room's lab-tower battlements, as (angle, radius, z) about the tower centre, for fitting things to them."""
    if "V" in _CROWN:
        return _CROWN["V"]
    ob = bpy.data.objects.get("EXT2_Room_keep_Lab_Crown")
    out = None
    if ob is not None and ob.data.vertices:
        V = np.empty(len(ob.data.vertices) * 3)
        ob.data.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        M = np.array(ob.matrix_world)
        V = V @ M[:3, :3].T + M[:3, 3]
        d = V[:, :2] - (CX, CY)
        out = np.stack([np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360, np.hypot(d[:, 0], d[:, 1]), V[:, 2]], 1)
    _CROWN["V"] = out
    return out


def inner_face(angle):
    V = crown()
    if V is None:
        return 6.97
    da = np.abs(((V[:, 0] - angle) + 180) % 360 - 180)
    m = (da < 3.0) & (V[:, 2] > 44.0) & (V[:, 2] < 44.45) & (V[:, 1] > 6.5) & (V[:, 1] < 7.3)
    return float(np.percentile(V[m, 1], 8)) if m.sum() > 4 else 6.97


def merlon_runs():
    """Runs of battlement stones above the parapet: [(a0, a1, top z, stone_inner_radius)] with angles in degrees."""
    V = crown()
    if V is None:
        return []
    bins = np.arange(0, 360, 1.0)
    top = np.zeros(len(bins))
    for i, a in enumerate(bins):
        da = np.abs(((V[:, 0] - a) + 180) % 360 - 180)
        m = (da < 0.75) & (V[:, 1] > 6.85) & (V[:, 1] < 7.5)
        top[i] = V[m, 2].max() if m.sum() else 0
    runs, cur = [], []
    for i in range(360):
        if top[i] > 44.7:
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    out = []
    for r in runs:
        out.append((float(bins[r[0]]), float(bins[r[-1]] + 1), float(top[r].max())))
    return out


# ================================================================================================================ the mast
BELL = [(0.0, 0.050), (0.046, 0.050), (0.050, 0.030), (0.066, 0.012), (0.100, 0.0), (0.108, 0.004), (0.104, 0.010), (0.090, 0.022), (0.070, 0.032), (0.064, 0.040), (0.074, 0.046),
        (0.092, 0.050), (0.096, 0.055), (0.090, 0.060), (0.072, 0.068), (0.062, 0.074), (0.0, 0.076)]
HEAD = [(0.0, 0.0), (0.060, 0.0), (0.066, 0.008), (0.058, 0.016), (0.040, 0.022), (0.040, 0.062), (0.058, 0.068), (0.066, 0.076), (0.060, 0.086), (0.0, 0.090)]


def insulator_stack(g_p, g_i, base, n=3, axis=(0, 0, 1)):
    """A pin-type insulator: iron pin and plate (g_i), stacked porcelain bells and a grooved head (g_p). Returns the groove centre."""
    base = np.asarray(base, float)
    ax = unit(axis)
    a_, b_ = perp(ax)
    g_i.box(base + ax * 0.006, a_, b_, ax, 0.075, 0.075, 0.006, 0.003)
    for k in range(4):
        ang = k * PI / 2 + PI / 4
        g_i.dome(base + ax * 0.012 + (a_ * math.cos(ang) + b_ * math.sin(ang)) * 0.058, tuple(ax), 0.011, 0.008, 6)
    g_i.lathe(base + ax * 0.012, ax, [(0.018, 0.0), (0.018, 0.25 + 0.064 * (n - 3))], 10)
    rg = np.random.RandomState(int(abs(base[0] * 131 + base[1] * 17 + base[2] * 7) * 1000) % 99991)      # no two stacks alike: a little different in size and spacing
    z = 0.016
    for k in range(n):
        rk, hk = rg.uniform(0.965, 1.035), rg.uniform(0.985, 1.02)
        g_p.lathe(base + ax * z, ax, [(r_ * rk, h_ * hk) for r_, h_ in BELL], 28, rot=rg.uniform(0, TAU))
        if k:
            g_i.lathe(base + ax * (z - 0.003), ax, [(0.052, 0.0), (0.058, 0.004), (0.058, 0.010), (0.052, 0.014)], 14)
        z += 0.062 * hk
    zh = z - 0.062 + 0.058
    g_p.lathe(base + ax * zh, ax, [(r_ * rg.uniform(0.97, 1.03), h_) for r_, h_ in HEAD], 28)
    g_i.lathe(base + ax * (zh - 0.003), ax, [(0.052, 0.0), (0.058, 0.004), (0.058, 0.010), (0.052, 0.014)], 14)
    return base + ax * (zh + 0.042)


def tri_prism(a, b, c, normal, thick):
    a, b, c, n = np.asarray(a, float), np.asarray(b, float), np.asarray(c, float), unit(normal)
    V = np.array([a - n * thick / 2, b - n * thick / 2, c - n * thick / 2, a + n * thick / 2, b + n * thick / 2, c + n * thick / 2])
    cr = float(np.dot(np.cross(b - a, c - a), n))
    if cr < 0:
        V = V[[0, 2, 1, 3, 5, 4]]
    T = [(0, 1, 2), (3, 5, 4)]
    Q = [(0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)]
    Tn = np.array(T)
    Qn = np.array(Q)
    # orientation: flip quads/tris if the first triangle faces the wrong way
    return V, Qn[:, ::-1], Tn[:, ::-1]


def lattice_hw(z):
    return 0.35 - (0.35 - 0.125) * (z - (MAST_FOOT + 0.04)) / (LATTICE_TOP - (MAST_FOOT + 0.04))


MAST_STAY_Z = LATTICE_TOP + 0.02
STAY_ANGLES = (35.0, 345.0, 130.0)
INS = {}


ANCH = {}


def compute_anchors():
    mx, my = MAST
    for ang in STAY_ANGLES:
        ri = inner_face(ang)
        e = np.array((math.cos(math.radians(ang)), math.sin(math.radians(ang)), 0.0))
        pt = e * ri
        dm = unit(np.array((pt[0] - mx, pt[1] - my, 0.0)))
        ANCH[ang] = dict(ri=ri, e=e, dm=dm)


def build_mast(col, rs):
    gi, gp, gp2 = Geo(), Geo(), Geo()
    mx, my = MAST
    compute_anchors()
    z_lo = min(float(top_z(mx + dx, my + dy)) for dx in (-0.65, 0.65) for dy in (-0.65, 0.65))
    objs = stone.blocks(col, PRE + "Mast_Plinth", [(-0.65, 0.65, -0.65, 0.65, z_lo - 0.01, MAST_FOOT)], origin=(CX + mx, CY + my, 0.0), seed=77, r=0.02, chip=1.2)
    C.dress(objs)
    z0 = MAST_FOOT + 0.04
    gi.box((mx, my, MAST_FOOT + 0.02), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.5, 0.5, 0.02, 0.006)
    hw0 = lattice_hw(z0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = np.array((mx + sx * 0.42, my + sy * 0.42, MAST_FOOT))
            gi.lathe(c, (0, 0, 1), [(0.016, 0.0), (0.016, 0.115)], 8)
            gi.lathe(c + (0, 0, 0.04), (0, 0, 1), [(0.0, 0.0), (0.032, 0.0), (0.032, 0.012), (0.0, 0.012)], 6)
            gi.lathe(c + (0, 0, 0.052), (0, 0, 1), [(0.0, 0.0), (0.03, 0.0), (0.03, 0.026), (0.0, 0.026)], 6)
            p_leg = np.array((mx + sx * hw0, my + sy * hw0, z0))
            gi.add(*tri_prism(p_leg + (sx * 0.0, -sy * 0.006, 0), p_leg + (sx * 0.14, -sy * 0.006, 0), p_leg + (0, -sy * 0.006, 0.34), (0, 1, 0), 0.01))
            gi.add(*tri_prism(p_leg + (-sx * 0.006, 0, 0), p_leg + (-sx * 0.006, sy * 0.14, 0), p_leg + (-sx * 0.006, 0, 0.34), (1, 0, 0), 0.01))
    zs = np.linspace(z0, LATTICE_TOP, 9)
    for sx in (-1, 1):
        for sy in (-1, 1):
            p0 = np.array((mx + sx * lattice_hw(zs[0]), my + sy * lattice_hw(zs[0]), zs[0]))
            p1 = np.array((mx + sx * lattice_hw(zs[-1]), my + sy * lattice_hw(zs[-1]), zs[-1]))
            gi.bar(p0 + (-sx * 0.035, 0, 0), p1 + (-sx * 0.035, 0, 0), 0.07, 0.008, (-sx, 0, 0), 0.002)
            gi.bar(p0 + (0, -sy * 0.035, 0), p1 + (0, -sy * 0.035, 0), 0.07, 0.008, (0, -sy, 0), 0.002)
    faces = [((0, 1), (1, 0)), ((0, -1), (-1, 0)), ((1, 0), (0, 1)), ((-1, 0), (0, -1))]          # (face normal), (along the face)
    rivets = []
    for k, z in enumerate(zs):
        hw = lattice_hw(z)
        for (nx, ny), (ax_, ay_) in faces:
            c = np.array((mx + nx * (hw - 0.0135), my + ny * (hw - 0.0135), z))
            al = np.array((ax_, ay_, 0.0))
            gi.bar(c - al * (hw - 0.04), c + al * (hw - 0.04), 0.006, 0.05, (nx, ny, 0), 0.0015)
            for sg in (-1, 1):
                rivets.append((c + al * sg * (hw - 0.04) + np.array((nx, ny, 0)) * 0.0135, (nx, ny, 0)))
    for k in range(8):
        z_a, z_b = zs[k], zs[k + 1]
        hw_a, hw_b = lattice_hw(z_a), lattice_hw(z_b)
        for fi, ((nx, ny), (ax_, ay_)) in enumerate(faces):
            al = np.array((ax_, ay_, 0.0))
            sgn = 1 if (k + fi) % 2 == 0 else -1
            nvec = np.array((nx, ny, 0.0))
            pa = np.array((mx, my, z_a)) + nvec * (hw_a - 0.0135) - al * sgn * (hw_a - 0.04)
            pb = np.array((mx, my, z_b)) + nvec * (hw_b - 0.0135) + al * sgn * (hw_b - 0.04)
            gi.bar(pa, pb, 0.006, 0.045, (nx, ny, 0), 0.0015)
    for k, z in enumerate(zs):
        hw = lattice_hw(z)
        for sx in (-1, 1):
            for sy in (-1, 1):
                rivets += [(np.array((mx + sx * (hw - 0.02), my + sy * hw, z)), (0, sy, 0)), (np.array((mx + sx * hw, my + sy * (hw - 0.02), z)), (sx, 0, 0))]
    rp = np.array([r[0] for r in rivets])
    ru = np.array([unit(r[1]) for r in rivets])
    L.scatter_at(col, PRE + "Mast_Rivets", dome_mesh("Rivet_mesh"), rp + np.array((CX, CY, 0.0)), ru, None, 0.0105 * rs.uniform(0.88, 1.1, len(rp)), 5)
    gi.lathe((mx, my, LATTICE_TOP - 0.1), (0, 0, 1), [(0.0, 0.0), (0.11, 0.0), (0.11, 0.22), (0.0, 0.22)], 14)
    gi.lathe((mx, my, LATTICE_TOP - 0.1), (0, 0, 1), [(0.08, 0.0), (0.12, 0.02), (0.12, 0.05), (0.08, 0.07)], 14)
    pole = [(0.0, 0.0), (0.062, 0.0), (0.062, 0.12), (0.057, 0.14), (0.052, 2.0), (0.046, 4.2), (0.040, 6.2), (0.036, 7.0), (0.0, 7.0)]
    gi.lathe((mx, my, LATTICE_TOP), (0, 0, 1), pole, 16)
    for ang, an in ANCH.items():                                         # eye plates on the collar, turned towards their stay
        e = an["dm"]
        t = np.array((-e[1], e[0], 0.0))
        c = np.array((mx, my, MAST_STAY_Z)) + e * 0.15
        gi.box(c, e, t, (0, 0, 1), 0.075, 0.035, 0.006, 0.003)
        rc = c + e * 0.07
        gi.torus(rc, tuple(t), 0.032, 0.0075, 20, 6)
        INS["eye%d" % int(ang)] = rc + e * 0.032
    items = []
    for z, half, axv, b_, d_ in ((ARM_LO, 1.6, np.array((1.0, 0, 0)), 0.12, 0.16), (ARM_HI, 1.1, np.array((0, 1.0, 0)), 0.10, 0.14)):
        zax = np.array((0.0, 0, 1.0))
        side = np.cross(axv, zax)
        p0, p1 = np.array((mx, my, z)) - axv * half, np.array((mx, my, z)) + axv * half
        items.append(dict(p0=world(p0), p1=world(p1), b=b_, d=d_))
        for sgn in (-1, 1):
            items.append(dict(p0=world((mx, my, z - 0.85)), p1=world(np.array((mx, my, z - 0.08)) + axv * sgn * 0.8), b=0.075, d=0.075, up=tuple(side)))
        for off, w in ((0.0, 0.08), (0.3, 0.06), (-0.3, 0.06)):
            gi.loop(np.array((mx, my, z)) + axv * off, axv, zax, side, d_ / 2, b_ / 2, w, 0.012)
    timber.members(col, PRE + "Mast_Arms", items, 61)
    for z, d_, axv, offs, tag in ((ARM_LO, 0.16, np.array((1.0, 0, 0)), (-1.25, -0.55, 0.55, 1.25), "lo"), (ARM_HI, 0.14, np.array((0, 1.0, 0)), (-0.75, 0.75), "hi")):
        for k, o in enumerate(offs):
            base = np.array((mx, my, z + d_ / 2)) + axv * o
            INS[f"{tag}{k}"] = insulator_stack(gp if tag == "lo" else gp2, gi, base, 3)
    gball = Geo()
    gball.lathe((mx, my, 59.3), (0, 0, 1), [(0.0, -0.2), (0.07, -0.19), (0.14, -0.145), (0.185, -0.08), (0.2, 0.0), (0.185, 0.08), (0.14, 0.145), (0.07, 0.19), (0.0, 0.2)], 24)
    gball.lathe((mx, my, 59.52), (0, 0, 1), [(0.0, 0.0), (0.05, 0.0), (0.055, 0.04), (0.035, 0.08), (0.0, 0.08)], 12)
    gball.build(col, "Mast_Ball", mat_copper(), True, 0)
    gi.lathe((mx, my, 59.98), (0, 0, 1), [(0.0, 0.0), (0.06, 0.0), (0.07, 0.03), (0.05, 0.06), (0.032, 0.1), (0.0, 0.1)], 14)
    gi.lathe((mx, my, 60.05), (0, 0, 1), [(0.03, 0.0), (0.024, 0.4), (0.014, 0.8), (0.0, 0.95)], 10)
    for sgn in (-1, 1):
        pp = np.array([(mx + sgn * (0.03 + 0.17 * (1 - math.cos(a))), my, 60.1 + 0.5 * math.sin(a * 0.95)) for a in np.linspace(0, 1.15, 14)])
        gi.tube(pp, np.linspace(0.022, 0.0035, len(pp)), 8, True)
    gi.build(col, "Mast_Iron", mats.wrought_iron(), True, 40)
    gp.build(col, "Mast_Insulators", mat_porcelain(True), True, 0)
    gp2.build(col, "Mast_InsulatorsHigh", mat_porcelain(True), True, 0)
    gap("mast finial tip above MAST_TOP", 60.05 + 0.95 - MAST_TOP)


# ---- cables and stays ----------------------------------------------------------------------------------------------------
def bead_radfn(pitch=0.18, amp=0.2):
    def f(phi, s):
        d = (phi - TAU * s / pitch + PI) % TAU - PI
        return 1.0 + amp * np.exp(-(d / 0.6) ** 2)
    return f


def wrap_arc(c, rho, th_end, turns, z):
    th = np.linspace(th_end - turns * TAU, th_end, max(8, int(turns * TAU * rho / 0.012)))
    return np.stack([c[0] + rho * np.cos(th), c[1] + rho * np.sin(th), np.full(len(th), z)], 1)


def build_cables(col, rs, spr):
    ped = {}
    gp, gi = Geo(), Geo()
    for key, x in (("A", -0.5), ("B", 0.5)):
        ped[key] = insulator_stack(gp, gi, np.array((x, 0.0, ZB + 0.22 + 0.001)), 2)
    gp.build(col, "Beam_Insulators", mat_porcelain(True), True, 0)
    gi.build(col, "Beam_InsulatorIron", mats.wrought_iron(), True, 40)
    rho, cr = 0.058, 0.018
    mid = np.array(spr["mid"])
    d = np.array(spr["d"])
    gc, gw = Geo(), Geo()
    for key, src, L1k, L2k, gland in (("A", INS["lo0"], 1.028, 1.0004, -1), ("B", INS["hi0"], 1.022, 1.0004, +1)):
        P = ped[key]
        dv = np.array((P[0] - src[0], P[1] - src[1]))
        th_e = math.atan2(dv[1], dv[0]) - PI / 2
        arc1 = wrap_arc(src, rho, th_e, 1.25, src[2])
        s1 = arc1[-1]
        tgt = np.array((mid[0] + d[0] * gland * 0.04, mid[1] + d[1] * gland * 0.04, spr["top"] - 0.02))
        th_in = math.atan2(P[1] - s1[1], P[0] - s1[0]) - PI / 2
        th_out = math.atan2(tgt[1] - P[1], tgt[0] - P[0]) - PI / 2
        om = (th_out - th_in) % TAU
        if om < 0.5 * PI:
            om += TAU
        th = np.linspace(th_in, th_in + om, max(10, int(om * rho / 0.01)))
        arc2 = np.stack([P[0] + rho * np.cos(th), P[1] + rho * np.sin(th), np.full(len(th), P[2])], 1)
        e_in = arc2[0]
        c1 = catenary(s1, e_in, float(np.linalg.norm(e_in - s1)) * L1k, int(float(np.linalg.norm(e_in - s1)) / 0.02))
        s2 = arc2[-1]
        c2 = catenary(s2, tgt, float(np.linalg.norm(tgt - s2)) * L2k, int(float(np.linalg.norm(tgt - s2)) / 0.02))
        path = np.concatenate([arc1, c1[1:], arc2[1:], c2[1:]])
        path = resample(path, int(path_len(path) / 0.02))
        gc.tube(path, cr, 10, True, bead_radfn(0.18, 0.2))
        print(f"  towertop cable {key}: {path_len(path):.2f} m, lowest {path[:, 2].min():.2f}")
        for pc in (src, P):
            thw = np.linspace(0, 5 * TAU, 140)
            gw.tube(np.stack([pc[0] + (rho + cr + 0.003) * np.cos(thw), pc[1] + (rho + cr + 0.003) * np.sin(thw), pc[2] + np.linspace(-0.016, 0.016, 140)], 1), 0.0032, 6, True)
    gc.build(col, "Cables", mat_cable(), True, 0)
    gw.build(col, "Cable_Ties", mat_steel_wire(), True, 0)
    return ped


def build_stays(col, rs):
    gw, gi = Geo(), Geo()
    for ang, an in ANCH.items():
        ri, e = an["ri"], an["e"]
        t = np.array((-e[1], e[0], 0.0))
        plate_c = e * (ri - 0.012) + np.array((0, 0, 44.16))
        gi.box(plate_c + e * 0.006, t, (0, 0, 1), e, 0.085, 0.085, 0.006, 0.004)
        for dx, dz in ((-0.055, -0.055), (0.055, -0.055), (-0.055, 0.055), (0.055, 0.055)):
            gi.dome(plate_c + t * dx + np.array((0, 0, dz)) - e * 0.006, tuple(-e), 0.0105, 0.008, 6)
        stub0 = plate_c - e * 0.006
        gi.lathe(stub0, tuple(-e), [(0.014, 0.0), (0.014, 0.05)], 8)
        ring_c = stub0 - e * (0.05 + 0.04 - 0.014)
        gi.torus(ring_c, tuple(t), 0.04, 0.0095, 24, 6)
        eye = INS["eye%d" % int(ang)]
        hook_pt = ring_c + unit(eye - ring_c) * 0.04
        q = hook_pt + unit(eye - hook_pt) * 0.46
        tb0 = hook_pt + unit(q - hook_pt) * 0.016
        gi.lathe(tb0, tuple(unit(q - tb0)), [(0.012, 0.0), (0.012, 0.09), (0.02, 0.1), (0.02, 0.29), (0.012, 0.3), (0.012, float(np.linalg.norm(q - tb0)))], 10)
        chord = float(np.linalg.norm(eye - q))
        wire = catenary(eye, q, chord * 1.003, int(chord / 0.03))
        gw.tube(wire, 0.0085, 8, True, rope_radfn(3, 0.1, 0.05))
        print(f"  towertop stay {int(ang)}: anchor r {ri:.3f}, wire {chord:.2f} m, drop {eye[2] - q[2]:.2f}")
    gw.build(col, "Stays", mat_steel_wire(), True, 0)
    gi.build(col, "Stay_Iron", mats.wrought_iron(), True, 40)


# ================================================================================================================ the canvas hood
HOOD = (1.05, 2.2)
WIND = np.array((4.2, 3.6, 2.2))


def upsample(P, f=2):
    def cr(A, axis):
        A = np.moveaxis(A, axis, 0)
        n = A.shape[0]
        Ap = np.concatenate([2 * A[:1] - A[1:2], A, 2 * A[-1:] - A[-2:-1]], 0)
        out = []
        for i in range(n - 1):
            p0, p1, p2, p3 = Ap[i], Ap[i + 1], Ap[i + 2], Ap[i + 3]
            for t in [k / f for k in range(f)]:
                out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
        out.append(A[-1])
        return np.moveaxis(np.array(out), 0, axis)
    return cr(cr(P, 0), 1)


def seg_dist(U, V, a, b):
    ab = np.array(b) - np.array(a)
    t = np.clip(((U - a[0]) * ab[0] + (V - a[1]) * ab[1]) / float(ab @ ab), 0, 1)
    return np.hypot(U - (a[0] + t * ab[0]), V - (a[1] + t * ab[1]))


def clip_cloth(U, phi, anchor, solid=0.0034, name="Hood"):
    """Cut the cloth grid U (nu, nv, 3) along the zero level of the field phi (positive = stays) with sub-cell accuracy, keep what hangs
    together with the `anchor` vertices, and return (V, triangles)."""
    nu, nv = phi.shape
    ids = np.arange(nu * nv).reshape(nu, nv)
    P = [p for p in U.reshape(-1, 3)]
    ph = list(phi.reshape(-1))
    cache = {}

    def mid(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            pa, pb = ph[a], ph[b]
            t = pa / (pa - pb)
            q = P[a] + (P[b] - P[a]) * t
            P.append(q)
            ph.append(0.0)
            cache[key] = len(P) - 1
        return cache[key]
    tris = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            a, b, c, d = ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]
            for tri in ((a, b, c), (a, c, d)):
                v = [ph[k] for k in tri]
                ins = [x > 0 for x in v]
                if all(ins):
                    tris.append(tri)
                elif not any(ins):
                    continue
                else:
                    poly = []
                    for k in range(3):
                        k2 = (k + 1) % 3
                        if ins[k]:
                            poly.append(tri[k])
                        if ins[k] != ins[k2]:
                            poly.append(mid(tri[k], tri[k2]))
                    for m in range(1, len(poly) - 1):
                        tris.append((poly[0], poly[m], poly[m + 1]))
    parent = list(range(len(P)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for t in tris:
        r0 = find(t[0])
        for k in (1, 2):
            r1 = find(t[k])
            if r1 != r0:
                parent[r1] = r0
    roots = {find(int(i)) for i in anchor.reshape(-1)}
    tris = [t for t in tris if find(t[0]) in roots]
    used = sorted({k for t in tris for k in t})
    remap = {k: n for n, k in enumerate(used)}
    V = np.array([P[k] for k in used])
    F = np.array([[remap[k] for k in t] for t in tris])
    return V, F


def build_hood(col, rs):
    h = 0.035
    x0r, x1r = 0.85, 2.2
    nu = int(round((x1r - x0r) / h)) + 1
    Lv = 2.6
    nv = int(round(Lv / h)) + 1
    uu, vv = np.meshgrid(x0r + np.arange(nu) * h, -Lv / 2 + np.arange(nv) * h, indexing="ij")
    z0 = ZB + 0.22 + 0.10
    nz0 = fbm(uu * 4.0, vv * 4.0, 2.0, 3) - 0.5
    P0 = np.stack([uu, vv, np.full_like(uu, z0) + 0.05 * nz0], -1)
    cl = Cloth(nu, nv, h, P0)
    cl.k_bend = 0.07
    lo, hi = np.array((-3.2, -0.18, ZB - 0.22)), np.array((3.2, 0.18, ZB + 0.22))
    beam = sdf_collider(lambda Pt: sdf_box(Pt, lo, hi, 0.012), 0.014)
    # the cords: 0.8 m of cloth is lashed into 0.56 m, three particles of each flap at each binding, so the canvas gathers into folds between them
    pins = []
    for xr, xt in ((1.0, 1.22), (1.8, 1.78)):
        i = int(round((xr - x0r) / h))
        for sgn in (-1, 1):
            jc = nv // 2 + sgn * int(round(0.40 / h))
            for dj in (-1, 0, 1):
                j = jc + dj
                pins.append((i, j, P0[i, j].copy(), np.array((xt, sgn * 0.205, ZB - 0.035 * dj * sgn))))
                cl.pin[i, j] = True
    cl.wind = np.zeros(3)
    for s_ in range(160):
        al = min(1.0, s_ / 55.0)
        for i, j, p_a, p_b in pins:
            cl.P[i, j] = p_a * (1 - al) + p_b * al
            cl.Pold[i, j] = cl.P[i, j]
        if s_ == 100:
            cl.wind = np.array((3.3, 2.7, 1.9))
        cl.step(1 / 40, [beam], iters=10, extra=24, damp=0.97, mu=0.9)
    cl.wind = np.zeros(3)
    for _ in range(24):
        cl.step(1 / 40, [beam], iters=10, extra=24, damp=0.9, mu=0.9)
    for _ in range(30):
        cl.relax(cl.P, 1.0, 0.3, 0.0, bend_on=False)
    cl.collide([beam], 0.0)
    eu = np.linalg.norm(cl.P[1:] - cl.P[:-1], axis=-1) / h
    ev = np.linalg.norm(cl.P[:, 1:] - cl.P[:, :-1], axis=-1) / h
    print(f"  towertop hood cloth: {nu}x{nv} particles, stretch u mean {eu.mean():.3f} p99 {np.percentile(eu, 99):.3f}; v mean {ev.mean():.3f} p99 {np.percentile(ev, 99):.3f}; min z {cl.P[..., 2].min():.2f}; max x {cl.P[..., 0].max():.2f}")
    f_up = 2
    U = upsample(cl.P, f_up)
    N = grid_normals(U)
    nu2, nv2 = U.shape[:2]
    w = np.abs(np.tanh(1.1 * (fbm(U[..., 0] * 11, U[..., 1] * 11, U[..., 2] * 11, 3) - 0.5) * 2.0))
    big = fbm(U[..., 0] * 3.2, U[..., 1] * 3.2, U[..., 2] * 3.2, 3) - 0.5
    U = U + N * (0.0045 * w + 0.012 * big)[..., None]
    hh = h / f_up
    Lu, Lv_ = (nu - 1) * h, (nv - 1) * h
    Uc, Vc = np.meshgrid(np.arange(nu2) * hh, np.arange(nv2) * hh, indexing="ij")
    d0 = 0.05 + 0.42 * fbm(Uc * 5.0, Uc * 0.0 + 3.0, 1.0, 3) ** 1.6
    d1 = 0.05 + 0.42 * fbm(Uc * 5.0 + 11, Uc * 0.0 + 8.0, 1.0, 3) ** 1.6
    phi = np.minimum(Vc - d0, (Lv_ - Vc) - d1)
    for side in (0, 1):                                                  # cracks run in from the hems along slanting, broken lines
        for k in range(17):
            u = rs.uniform(0.03, Lu - 0.03)
            v = 0.0 if side == 0 else Lv_
            ang = (PI / 2 if side == 0 else -PI / 2) + rs.uniform(-0.55, 0.55)
            gw = rs.uniform(0.004, 0.011)
            for seg in range(3):
                ln = rs.uniform(0.07, 0.20)
                nu_, nv_ = u + ln * math.cos(ang), v + ln * math.sin(ang)
                phi = np.minimum(phi, seg_dist(Uc, Vc, (u, v), (nu_, nv_)) - gw)
                u, v = nu_, nv_
                ang += rs.uniform(-0.5, 0.5)
    for (cu, cv, ru, rv) in ((0.30, 0.50, 0.19, 0.30), (0.88, Lv_ - 0.55, 0.20, 0.34), (0.12, Lv_ - 0.2, 0.10, 0.2), (0.62, 0.84, 0.05, 0.07), (0.45, Lv_ - 0.82, 0.065, 0.085), (0.95, 0.35, 0.10, 0.16)):
        q = np.sqrt(((Uc - cu) / ru) ** 2 + ((Vc - cv) / rv) ** 2) * (1 + 0.55 * (fbm(Uc * 9 + cu * 7, Vc * 9, 4.0, 3) - 0.5))
        phi = np.minimum(phi, (q - 1.0) * min(ru, rv) * 0.8)
    band = (Vc > Lv_ / 2 - 0.30) & (Vc < Lv_ / 2 + 0.30)
    phi = np.where(band, np.maximum(phi, 0.03), phi)
    anchor = (np.arange(nu2 * nv2).reshape(nu2, nv2))[(np.abs(Vc - Lv_ / 2) < 0.08)]
    V, F = clip_cloth(U, phi, anchor)
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in V]
    for f in F:
        try:
            bm.faces.new([vs[i] for i in f])
        except ValueError:
            pass
    bm.faces.ensure_lookup_table()
    bmesh.ops.solidify(bm, geom=list(bm.faces), thickness=0.0034)
    me = bpy.data.meshes.new(PRE + "Hood")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(mat_canvas())
    ob = core.link(col, PRE + "Hood", me)
    ob.location = (CX, CY, 0)
    print(f"  towertop hood: {len(F)} triangles kept")
    gr = Geo()
    for xl, tn in ((1.22, 2.4), (1.78, 2.2)):
        n = int(tn * 130)
        ph = np.linspace(0, tn * TAU, n)
        c, s_ = np.cos(ph), np.sin(ph)
        ey, ez = 0.18 + 0.034, 0.22 + 0.034
        zb = np.where(s_ > 0, ez, 0.22 + 0.014)
        y = ey * np.sign(c) * np.abs(c) ** 0.3
        z = zb * np.sign(s_) * np.abs(s_) ** 0.3
        path = np.stack([xl + 0.026 * ph / TAU, y, ZB + z], 1)
        gr.tube(path, 0.0115, 8, True, rope_radfn(3, 0.14, 0.05))
        gr.add(*lathe_v(path[-1], (1, 0, 0), [(0.0, -0.02), (0.03, -0.01), (0.036, 0.01), (0.0, 0.025)], 10))
    gr.build(col, "Hood_Lashings", mat_rope(), True, 0)


def grid_normals(P):
    du = np.gradient(P, axis=0)
    dv = np.gradient(P, axis=1)
    return unit(np.cross(du, dv))


# ================================================================================================================ small things on the deck
def deck_frame(cx, cy, yaw, reach=(0.45, 0.2)):
    """A frame lying on the sloping deck at (cx, cy): returns (map from local (x, y, z) to plan, base point). Local z is the deck normal."""
    pts = np.array([(cx + dx, cy + dy) for dx in (-reach[0], reach[0]) for dy in (-reach[1], reach[1])] + [(cx, cy)])
    zz = top_z(pts[:, 0], pts[:, 1])
    A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
    a, b, c = np.linalg.lstsq(A, zz, rcond=None)[0]
    n = unit(np.array((-a, -b, 1.0)))
    xd = unit(np.array((math.cos(yaw), math.sin(yaw), 0.0)) - n * (n[0] * math.cos(yaw) + n[1] * math.sin(yaw)))
    yd = np.cross(n, xd)
    zc = a * cx + b * cy + c
    # rest on the highest of the corners
    zhi = max(a * px + b * py + c for px, py in pts[:4]) - zc
    base = np.array((cx, cy, zc + 0.004))
    return (lambda p: base + xd * p[0] + yd * p[1] + n * p[2]), (xd, yd, n), base


def build_rope_coil(col, rs):
    cx, cy = -4.5, -3.3
    turns = 5.0
    th = np.linspace(0, turns * TAU, int(turns * TAU * 0.3 / 0.014))
    rad = 0.40 - 0.047 * th / TAU
    pts = np.stack([cx + rad * np.cos(th), cy + rad * np.sin(th)], 1)
    tail_t = np.linspace(0, 1.9, 130)
    p0 = pts[0]
    tdir = np.array((0.0, -1.0))
    tdir = np.array((-math.sin(0.0), math.cos(0.0)))
    tail = np.stack([p0[0] + 0.0 * tail_t + 0.28 * np.sin(tail_t * 2.2) * (tail_t / 1.9), p0[1] - tail_t * 0.78 + 0.0 * tail_t], 1)
    xy = np.concatenate([tail[::-1], pts])
    zz = top_z(xy[:, 0], xy[:, 1]) + 0.0215 + 0.0015 * np.sin(np.linspace(0, 60, len(xy)))
    path = np.column_stack([xy, zz])
    path = resample(path, int(path_len(path) / 0.014))
    g = Geo()
    g.tube(path, 0.02, 9, True, rope_radfn(3, 0.13, 0.07))
    g.build(col, "Rope_Coil", mat_rope(), True, 0)
    print(f"  towertop rope: {path_len(path):.1f} m")


def build_toolbox(col, rs):
    f, (xd, yd, nrm), base = deck_frame(-4.2, 3.25, 0.5)
    L_, W_, H_, t_ = 0.64, 0.27, 0.24, 0.022
    hw_ = H_ - 0.012                                                     # height of the walls
    gb, gi = Geo(), Geo()
    gb.box(f((0, 0, t_ / 2)), xd, yd, nrm, L_ / 2 - t_, W_ / 2 - t_, t_ / 2, 0.003)
    for sy in (-1, 1):
        gb.box(f((0, sy * (W_ / 2 - t_ / 2), hw_ / 2)), xd, yd, nrm, L_ / 2, t_ / 2, hw_ / 2, 0.004)
    for sx in (-1, 1):
        gb.box(f((sx * (L_ / 2 - t_ / 2), 0, hw_ / 2)), xd, yd, nrm, t_ / 2, W_ / 2 - t_, hw_ / 2, 0.004)
    lid_top = hw_ + t_ - 0.002
    gb.box(f((0, 0, hw_ + (t_ - 0.002) / 2)), xd, yd, nrm, L_ / 2 + 0.012, W_ / 2 + 0.013, (t_ - 0.002) / 2, 0.004)
    gb.build(col, "Toolbox", mat_board(), True, 35)
    for sx in (-1, 1):
        gi.box(f((sx * (L_ / 2 + 0.003), 0, hw_ * 0.5)), xd, yd, nrm, 0.0035, W_ * 0.5, hw_ * 0.5 - 0.01, 0.002)
    for off in (-0.2, 0.2):
        gi.box(f((off, 0, lid_top + 0.0045)), xd, yd, nrm, 0.022, W_ / 2 + 0.014, 0.0045, 0.002)
        for sy in (-1, 1):
            gi.box(f((off, sy * (W_ / 2 + 0.0035), hw_ * 0.5 + 0.01)), xd, yd, nrm, 0.022, 0.0035, hw_ * 0.5 + 0.012, 0.002)
            gi.dome(f((off, sy * (W_ / 2 + 0.007), hw_ * 0.25)), tuple(yd * sy), 0.009, 0.006, 6)
            gi.dome(f((off + 0.012, sy * (W_ / 2 + 0.007), hw_ * 0.8)), tuple(yd * sy), 0.009, 0.006, 6)
    gi.box(f((0.0, -W_ / 2 - 0.003, hw_ * 0.86)), xd, yd, nrm, 0.03, 0.0035, 0.04, 0.002)
    gi.torus(f((0.0, -W_ / 2 - 0.02, hw_ * 0.62)), tuple(xd), 0.014, 0.004, 12, 5)
    top = lid_top + 0.009
    gi.box(f((0.17, 0.0, top + 0.026)), xd, yd, nrm, 0.024, 0.04, 0.026, 0.004)
    gi.box(f((0.17 + 0.03, 0.0, top + 0.026)), xd, yd, nrm, 0.012, 0.032, 0.016, 0.003)
    gi.build(col, "Toolbox_Iron", mats.wrought_iron(), True, 40)
    timber.turned(col, PRE + "Toolbox_HammerHandle", world(f((-0.15, 0.0, top + 0.017))), [(0.017, 0.0), (0.017, 0.33), (0.0, 0.33)], 85, tuple(xd), 10)
    g2 = Geo()
    g2.bar(f((0.02, -0.34, 0.006)), f((0.34, -0.40, 0.006)), 0.01, 0.028, tuple(nrm), 0.002)
    g2.box(f((0.37, -0.41, 0.006)), xd, yd, nrm, 0.03, 0.026, 0.005, 0.002)
    g2.box(f((-0.015, -0.325, 0.006)), xd, yd, nrm, 0.022, 0.034, 0.005, 0.002)
    g2.build(col, "Spanner", mats.wrought_iron(), True, 40)


# ================================================================================================================ rod, vane, patched merlons, shaft glow
def build_rod_vane(col, rs):
    runs = merlon_runs()
    want = 125.0
    full = [r for r in runs if r[2] > 45.5]
    if full:
        r = min(full, key=lambda q: abs(((q[0] + q[1]) / 2 - want + 180) % 360 - 180))
        ac = (r[0] + r[1]) / 2
    else:
        ac = want
    ri = inner_face(ac)
    e = np.array((math.cos(math.radians(ac)), math.sin(math.radians(ac)), 0.0))
    t = np.array((-e[1], e[0], 0.0))
    rc = e * (ri - 0.19)
    zb = float(top_z(rc[0], rc[1]))
    gi, gc = Geo(), Geo()
    gi.box((rc[0], rc[1], zb + 0.006), t, e, (0, 0, 1), 0.11, 0.11, 0.006, 0.004)
    for sx in (-1, 1):
        for sy in (-1, 1):
            gi.dome((rc[0] + (t * sx + e * sy)[0] * 0.075, rc[1] + (t * sx + e * sy)[1] * 0.075, zb + 0.012), (0, 0, 1), 0.012, 0.008, 6)
    pts = np.array([(rc[0], rc[1], zb), (rc[0], rc[1], zb + 1.8), (rc[0] + e[0] * 0.0 + t[0] * 0.03, rc[1] + t[1] * 0.03, zb + 2.5), (rc[0] + t[0] * 0.13 - e[0] * 0.05, rc[1] + t[1] * 0.13 - e[1] * 0.05, zb + 3.0), (rc[0] + t[0] * 0.30 - e[0] * 0.11, rc[1] + t[1] * 0.30 - e[1] * 0.11, zb + 3.28)])
    pts = np.array([np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, len(pts)), pts[:, k]) for k in range(3)]).T
    gi.tube(pts, np.linspace(0.016, 0.011, len(pts)), 10, True)
    # two brackets from the rod to the parapet and merlon faces
    for zq, face_r in ((44.1, ri), (45.2, ri)):
        pr = np.array([np.interp(zq, pts[:, 2], pts[:, k]) for k in range(3)])
        wall = e * (face_r - 0.006) + np.array((0, 0, zq))
        gi.loop(pr, (0, 0, 1), t, e, 0.016, 0.016, 0.04, 0.008)
        gi.bar(pr + e * 0.02, wall, 0.026, 0.012, (0, 0, 1), 0.003)
        gi.box(wall + e * 0.006, t, (0, 0, 1), e, 0.05, 0.05, 0.006, 0.003)
        for dx, dz in ((-0.03, -0.03), (0.03, -0.03), (-0.03, 0.03), (0.03, 0.03)):
            gi.dome(wall + t * dx + np.array((0, 0, dz)) - e * 0.0, tuple(-e), 0.009, 0.006, 6)
    top = pts[-1]
    # the copper vane on the bent tip: spindle, crossed arms, arrow pointing into the wind
    gi.lathe(top, (0, 0, 1), [(0.011, -0.05), (0.011, 0.34)], 8)
    zs = top[2] + 0.3
    d = unit(-np.array((WIND[0], WIND[1], 0.0)))
    sd = np.array((-d[1], d[0], 0.0))
    gc.bar(top + np.array((0, 0, zs - top[2])) - d * 0.36, top + np.array((0, 0, zs - top[2])) + d * 0.42, 0.016, 0.016, (0, 0, 1), 0.003)
    c0 = np.array((top[0], top[1], zs))
    gc.add(*tri_prism(c0 + d * 0.38 + (0, 0, 0.065), c0 + d * 0.38 - (0, 0, 0.065), c0 + d * 0.66, sd, 0.003))
    for sg in (-1, 1):
        A_, B_, C_, D_ = c0 - d * 0.26 + (0, 0, sg * 0.004), c0 - d * 0.56 + (0, 0, sg * 0.17), c0 - d * 0.82 + (0, 0, sg * 0.17), c0 - d * 0.50 + (0, 0, sg * 0.004)
        gc.add(*tri_prism(A_, B_, C_, sd, 0.003))
        gc.add(*tri_prism(A_, C_, D_, sd, 0.003))
    for k, ang in enumerate((0.3, 0.3 + PI / 2)):
        a_ = np.array((math.cos(ang), math.sin(ang), 0.0))
        zc = top[2] + 0.12
        gc.bar(np.array((top[0], top[1], zc)) - a_ * 0.26, np.array((top[0], top[1], zc)) + a_ * 0.26, 0.012, 0.012, (0, 0, 1), 0.002)
        for sg in (-1, 1):
            gc.lathe(np.array((top[0], top[1], zc)) + a_ * sg * 0.28 - (0, 0, 0.03), (0, 0, 1), [(0.0, 0.0), (0.02, 0.01), (0.03, 0.03), (0.02, 0.05), (0.0, 0.06)], 8)
    gc.lathe(top + (0, 0, 0.25), (0, 0, 1), [(0.0, -0.02), (0.035, -0.015), (0.045, 0.0), (0.035, 0.02), (0.0, 0.03)], 12)
    gi.build(col, "Rod_Iron", mats.wrought_iron(), True, 40)
    gc.build(col, "Vane", mat_copper(), True, 0)
    print(f"  towertop rod at {ac:.0f} deg, tip z {top[2]:.2f}")


def build_merlon_patches(col, rs):
    merged = []
    for r in sorted(merlon_runs()):
        if merged and r[2] < 45.4 and merged[-1][2] < 45.4 and r[0] - merged[-1][1] <= 4.5:
            merged[-1] = (merged[-1][0], r[1], max(merged[-1][2], r[2]))
        else:
            merged.append(r)
    runs = [r for r in merged if 44.8 < r[2] < 45.4 and not 180 < ((r[0] + r[1]) / 2) % 360 < 220 and (r[1] - r[0]) * 7.18 * PI / 180 > 0.45]
    print(f"  towertop merlon runs: {[(round(r[0]), round(r[1]), round(r[2], 2)) for r in merlon_runs()]}")
    print(f"  towertop merlon stubs found: {[(round(r[0]), round(r[1]), round(r[2], 2)) for r in runs]}")
    picks = []
    for r in sorted(runs, key=lambda q: -((q[1] - q[0]))):
        if all(abs(((r[0] + r[1]) / 2 - (p[0] + p[1]) / 2 + 180) % 360 - 180) > 40 for p in picks):
            picks.append(r)
        if len(picks) == 2:
            break
    items, gi = [], Geo()
    for k, (a0, a1, ztop) in enumerate(picks):
        ac = (a0 + a1) / 2
        e = np.array((math.cos(math.radians(ac)), math.sin(math.radians(ac)), 0.0))
        t = np.array((-e[1], e[0], 0.0))
        rmid = (inner_face(ac) + inner_face(ac) + 0.42) / 2
        arc = (a1 - a0) * PI / 180 * rmid - 0.05
        z = ztop - 0.02
        hp = 45.56 - z
        nc = max(1, int(round(hp / 0.2)))
        ch = hp / nc
        for j in range(nc):
            jit = rs.uniform(-0.02, 0.02)
            ln = arc - rs.uniform(0, 0.08)
            pc = e * (rmid + rs.uniform(-0.012, 0.012)) + np.array((0, 0, z + ch * (j + 0.5)))
            items.append(dict(p0=world(pc - t * (ln / 2 + jit)), p1=world(pc + t * (ln / 2 - jit)), b=0.36, d=ch - 0.006, up=(0, 0, 1)))
        for off in (-0.28, 0.28):                                       # iron straps round the timber, long lag bolts
            c = e * rmid + np.array((0, 0, z + hp / 2)) + t * (arc / 2 * np.sign(off) * 0.62)
            gi.loop(c, t, (0, 0, 1), e, hp / 2, 0.18, 0.07, 0.012)
            for sg in (-1, 1):
                gi.dome(c + e * sg * (0.18 + 0.018) + (0, 0, hp * 0.2), tuple(e * sg), 0.02, 0.012, 7)
    if items:
        timber.members(col, PRE + "Merlon_Patches", items, 95)
    gi.build(col, "Merlon_Iron", mats.wrought_iron(), True, 40)


def build_glow(col, rs):
    n = 40
    ang = np.linspace(0, TAU, n, endpoint=False)
    V = np.concatenate([np.stack([6.6 * np.cos(ang), 6.6 * np.sin(ang), np.full(n, 36.0)], 1), [[0, 0, 36.0]]])
    T = np.array([(n, i, (i + 1) % n) for i in range(n)])
    g = Geo()
    g.add(V, None, T)
    g.build(col, "Shaft_Glow", mat_shaft_glow(), False, 0)


# ================================================================================================================ the spliced leg
def build_splice(col, rs):
    """One leg of the west frame was cracked by a fall and is bound with two oak splints and a hard frapped lashing of tarred rope."""
    sx, sy = -1, 1
    f, t = LEGS[(sx, sy)]
    ax = unit(t - f)
    a = unit(np.cross(ax, (1, 0, 0)))
    b = unit(np.cross(ax, a))
    zc = 47.7
    c = leg_at(sx, sy, zc)
    items = []
    for sgn in (-1, 1):
        sp0 = c - ax * 0.55 + a * sgn * (0.16 + 0.035)
        sp1 = c + ax * 0.55 + a * sgn * (0.16 + 0.035)
        items.append(dict(p0=world(sp0), p1=world(sp1), b=0.07, d=0.11, up=tuple(b), chamfer=0.012, stop=0.06))
    timber.members(col, PRE + "Leg_Splints", items, 97)
    g = Geo()
    n_turn = 14
    ph = np.linspace(0, n_turn * TAU, n_turn * 56)
    hw_a, hw_b = 0.16 + 0.07 + 0.0155, 0.16 + 0.0155
    ca, sa = np.cos(ph), np.sin(ph)
    ra = hw_a * np.sign(ca) * np.abs(ca) ** 0.32
    rb = hw_b * np.sign(sa) * np.abs(sa) ** 0.32
    along = np.linspace(-0.22, 0.22, len(ph)) + 0.004 * np.sin(ph * 0.5)
    path = c + ax * along[:, None] + a * ra[:, None] + b * rb[:, None]
    g.tube(path, 0.0155, 8, True, rope_radfn(3, 0.12, 0.06))
    g.build(col, "Leg_Lashing", mat_rope(), True, 0)
    gap("leg splice: splint inner face to leg face (m)", 0.0)


# ================================================================================================================ build
def build(col, spec):
    assert tuple(spec.LAB["centre"]) == (CX, CY) and abs(spec.HATCH["deck"] - ZD) < 1e-6
    del LIGHTS[:], GAPS[:], AXES[:]
    INS.clear()
    ANCH.clear()
    _CROWN.clear()
    rs = np.random.default_rng(2701)
    import time
    t0 = time.time()

    def stage(tag):
        nonlocal t0
        bpy.context.view_layer.update()
        print(f"  towertop {tag}: {time.time() - t0:.1f}s, {core.tri_count(list(col.all_objects)):,} tris so far")
        t0 = time.time()
    build_deck(col, rs)
    build_underlay(col, rs)
    build_patches(col, rs)
    build_flashing(col, rs)
    stage("deck")
    build_curb(col, rs)
    build_hatch(col, rs)
    build_leaves(col, rs)
    build_props(col, rs)
    stage("hatch")
    build_frame(col, rs)
    build_frame_iron(col, rs)
    build_windlass(col, rs)
    stage("frame and windlass")
    build_chains(col, rs)
    spr = build_rings_and_spreader(col, rs)
    stage("chains")
    build_mast(col, rs)
    build_cables(col, rs, spr)
    build_stays(col, rs)
    stage("mast, cables, stays")
    build_hood(col, rs)
    stage("hood")
    build_rope_coil(col, rs)
    build_toolbox(col, rs)
    build_rod_vane(col, rs)
    build_merlon_patches(col, rs)
    build_splice(col, rs)
    build_glow(col, rs)
    stage("small things")
    for nm in ("EXT2_Room_keep_Lab_Deck",):                            # the room's own flat stand-in deck of the lab tower (z 43.5, radius 7.2) would close the hatch and fight the lead
        ob = bpy.data.objects.get(nm)
        if ob is not None:
            ob.hide_render = ob.hide_viewport = True
            print(f"  towertop hid the room's stand-in {nm}")
    LIGHTS.append(("Lab_TowertopShaft", (CX, CY, 41.2), 900.0, (0.62, 0.8, 1.0), 0.5))
    for ob in sorted(col.all_objects, key=lambda o: -core.tri_count([o]))[:8]:
        print(f"  towertop biggest {ob.name}: {core.tri_count([ob]):,}")
    for name, v in GAPS:
        print(f"PART STATS gap {name}: {v * 1000:+.1f} mm")
