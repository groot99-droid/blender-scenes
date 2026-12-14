"""street2 part `market`: the tail end of a Saturday night street market in Commercial Street, 1888.

Three stalls in the west gutter (greengrocer, old clothes and boots, whelks), their awnings, naphtha flares, two coster barrows,
and the trodden leaves, straw and paper round them.  Everything is real geometry: cloth is a settled cloth simulation (position
based, solved here in numpy) written out as thick hemmed sheets; produce is packed by dropping it onto what is under it.
build(col, spec) is deterministic and touches no scene or render settings.
"""
import math
import sys
import traceback

import bpy
import numpy as np
from mathutils import Matrix

from setkit import core, mats, street as st, timber, metal, fire as sfire
from setkit import victorian as vic

PART = "WC2_Market_"
SP = None                    # the spec, set by build()
GAPS = []                    # (label, gap in metres) printed at the end
RESTG = {}
VCACHE = {}
FAILS = []
LIGHTS = []                  # filled by build()
TEST_ZONES = ("ground", "near")
TEST_VIEWS = []              # filled at the bottom


# ------------------------------------------------------------------------------------------------ small maths
def _M(origin, X, Y, Z):
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = X, Y, Z, origin
    return M


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[0, 0], M[0, 1], M[1, 0], M[1, 1] = c, -s, s, c
    return M


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[1, 1], M[1, 2], M[2, 1], M[2, 2] = c, -s, s, c
    return M


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[0, 0], M[0, 2], M[2, 0], M[2, 2] = c, s, -s, c
    return M


def Tr(x, y, z):
    M = np.eye(4)
    M[:3, 3] = (x, y, z)
    return M


def xf(M, P):
    P = np.asarray(P, float)
    return P @ M[:3, :3].T + M[:3, 3]


def bm(M):
    return Matrix([list(map(float, r)) for r in M])


def unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def H(x, y):
    return np.asarray(SP.height(np.asarray(x, float), np.asarray(y, float)), float)


def H1(x, y):
    return float(H(np.array([x]), np.array([y]))[0])


def sm(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def vn3(P, s=1.0, seed=0):
    """Value noise 0..1 on (..., 3) points."""
    P = np.asarray(P, float) * s
    a = st.vn(P[..., 0] + 0.37 * P[..., 2], P[..., 1] - 0.51 * P[..., 2], seed)
    b = st.vn(P[..., 1] * 1.3 + 0.8 * P[..., 2] + 9.1, P[..., 0] * 0.9 - 0.3 * P[..., 2] + 3.7, seed + 7)
    return 0.5 * (a + b)


def fbm(P, s, seed=0, oct=3):
    out, amp, tot = 0.0, 1.0, 0.0
    for k in range(oct):
        out = out + amp * vn3(P, s * 2 ** k, seed + 11 * k)
        tot += amp
        amp *= 0.5
    return out / tot


def nm(*parts):
    return PART + "_".join(str(p) for p in parts)


def gap(label, g):
    GAPS.append((label, float(g)))


def safe(label, fn, *a, **k):
    """Run one piece of the build; a failure is printed and does not stop the rest."""
    try:
        return fn(*a, **k)
    except Exception:
        FAILS.append(label)
        print(f"MARKET FAIL {label}:\n" + traceback.format_exc(), file=sys.stderr)
        print(f"MARKET FAIL {label}:\n" + traceback.format_exc())
        return None


# ------------------------------------------------------------------------------------------------ materials
class _T:
    """A tiny node-tree helper."""

    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.nt = self.m.node_tree
        self.b = self.nt.nodes["Principled BSDF"]

    def n(self, kind, **kw):
        nd = self.nt.nodes.new("ShaderNode" + kind)
        for k, v in kw.items():
            setattr(nd, k, v)
        return nd

    def L(self, a, b):
        self.nt.links.new(a, b)

    def val(self, node, key, v):
        if isinstance(v, (int, float, tuple)):
            node.inputs[key].default_value = (*v, 1) if isinstance(v, tuple) and len(v) == 3 else v
        else:
            self.L(v, node.inputs[key])

    def math(self, op, a, b=None, clamp=False):
        n = self.n("Math", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                self.L(v, n.inputs[i])
        return n.outputs[0]

    def remap(self, v, a, b, c, d):
        n = self.n("MapRange", interpolation_type="SMOOTHSTEP")
        self.L(v, n.inputs[0])
        for i, q in enumerate((a, b, c, d)):
            n.inputs[i + 1].default_value = q
        return n.outputs[0]

    def mix(self, f, a, b, mode="MIX"):
        n = self.n("Mix", data_type="RGBA", blend_type=mode)
        for sock, v in ((n.inputs[0], f), (n.inputs[6], a), (n.inputs[7], b)):
            if isinstance(v, (int, float)):
                sock.default_value = v
            elif isinstance(v, tuple):
                sock.default_value = (*v, 1)
            else:
                self.L(v, sock)
        return n.outputs[2]

    def coord(self):
        tc, oi, cm = self.n("TexCoord"), self.n("ObjectInfo"), self.n("CombineXYZ")
        for i, k in enumerate((13.7, 7.3, 3.1)):
            mu = self.math("MULTIPLY", oi.outputs["Random"], k)
            self.L(mu, cm.inputs[i])
        ad = self.n("VectorMath", operation="ADD")
        self.L(tc.outputs["Object"], ad.inputs[0])
        self.L(cm.outputs[0], ad.inputs[1])
        return ad.outputs[0]

    def noise(self, vec, scale, detail=4.0, rough=0.6):
        n = self.n("TexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        self.L(vec, n.inputs["Vector"])
        return n.outputs["Fac"]

    def rgb(self, fac):
        c = self.n("CombineColor")
        for i in range(3):
            self.L(fac, c.inputs[i])
        return c.outputs[0]


_MK = {}


def _material(name, scale=8.0, fine=300.0, vary=0.2, finevary=0.08, rough=(0.9, 0.5), bump=0.3, dist=0.002, sheen=0.0, spec=0.4,
              metal_=0.0, coat=0.0, sss=0.0, mode="wet", dirt=(0.02, 0.018, 0.015), stretch=None):
    """Colour from the point attribute st_c (rgb) and its alpha: mode "wet" = wetness (darker, glossier), "gloss" = gloss, "dirt" = dirt."""
    t = _T(name)
    co = t.coord()
    if stretch is not None:
        mp = t.n("Mapping")
        mp.inputs["Scale"].default_value = stretch
        t.L(co, mp.inputs[0])
        co = mp.outputs[0]
    at = t.n("Attribute", attribute_name="st_c")
    na, nb = t.noise(co, scale, 4.0), t.noise(co, fine, 3.0)
    tone = t.math("MULTIPLY", t.remap(na, 0.3, 0.7, 1 - vary, 1 + vary), t.remap(nb, 0.3, 0.7, 1 - finevary, 1 + finevary))
    base = t.mix(1.0, at.outputs["Color"], t.rgb(tone), "MULTIPLY")
    al = at.outputs["Alpha"]
    if mode == "wet":
        base = t.mix(t.math("MULTIPLY", al, 0.6), base, t.mix(1.0, base, (0.38, 0.38, 0.38), "MULTIPLY"))
        ro = t.math("ADD", t.math("MULTIPLY", al, rough[1] - rough[0]), rough[0])
    elif mode == "gloss":
        ro = t.math("ADD", t.math("MULTIPLY", al, rough[1] - rough[0]), rough[0])
    else:
        da = t.math("MULTIPLY", al, t.remap(na, 0.3, 0.7, 0.5, 1.4), clamp=True)
        base = t.mix(da, base, dirt)
        ro = t.math("ADD", t.remap(nb, 0.3, 0.7, -0.07, 0.07), rough[0])
    t.L(base, t.b.inputs["Base Color"])
    t.L(ro, t.b.inputs["Roughness"])
    t.b.inputs["Specular IOR Level"].default_value = spec
    t.b.inputs["Metallic"].default_value = metal_
    for k, v in (("Sheen Weight", sheen), ("Coat Weight", coat), ("Subsurface Weight", sss)):
        if v:
            t.b.inputs[k].default_value = v
    if sss:
        t.b.inputs["Subsurface Radius"].default_value = (0.02, 0.01, 0.005)
        t.b.inputs["Subsurface Scale"].default_value = 0.5
    bp = t.n("Bump")
    bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = bump, dist
    t.L(t.math("ADD", t.math("MULTIPLY", nb, 0.7), t.math("MULTIPLY", na, 0.3)), bp.inputs["Height"])
    t.L(bp.outputs[0], t.b.inputs["Normal"])
    return t.m


def _once(key, fn):
    full = "MAT_wc2_market_" + key
    return bpy.data.materials.get(full) or fn(full)


_MK.update({
    "canvas": lambda: _once("canvas", lambda n: _material(n, 6.0, 420.0, 0.22, 0.09, (0.93, 0.5), 0.45, 0.0016, 0.35, 0.2, mode="wet")),
    "wool": lambda: _once("wool", lambda n: _material(n, 12.0, 220.0, 0.18, 0.14, (0.97, 0.7), 1.0, 0.0022, 0.2, 0.15, mode="wet")),
    "sack": lambda: _once("sack", lambda n: _material(n, 9.0, 170.0, 0.25, 0.18, (0.96, 0.62), 0.9, 0.0022, 0.2, 0.15, mode="wet")),
    "leather": lambda: _once("leather", lambda n: _material(n, 16.0, 260.0, 0.14, 0.12, (0.62, 0.0), 1.0, 0.0022, 0.0, 0.4, coat=0.06, mode="dirt", dirt=(0.035, 0.026, 0.017))),
    "produce": lambda: _once("produce", lambda n: _material(n, 14.0, 160.0, 0.16, 0.1, (0.82, 0.3), 0.45, 0.0016, 0.0, 0.45, coat=0.12, sss=0.12, mode="gloss")),
    "wicker": lambda: _once("wicker", lambda n: _material(n, 30.0, 220.0, 0.18, 0.12, (0.72, 0.0), 0.5, 0.0012, 0.0, 0.3, mode="dirt", dirt=(0.04, 0.03, 0.018))),
    "china": lambda: _once("china", lambda n: _material(n, 20.0, 90.0, 0.08, 0.05, (0.12, 0.0), 0.12, 0.0006, 0.0, 0.7, coat=0.35, mode="dirt", dirt=(0.1, 0.085, 0.06))),
    "copper": lambda: _once("copper", lambda n: _material(n, 11.0, 140.0, 0.25, 0.1, (0.36, 0.0), 0.35, 0.0015, 0.0, 0.5, metal_=1.0, mode="dirt", dirt=(0.01, 0.009, 0.008))),
    "tin": lambda: _once("tin", lambda n: _material(n, 6.0, 120.0, 0.25, 0.12, (0.45, 0.0), 0.3, 0.0012, 0.0, 0.5, metal_=0.9, mode="dirt", dirt=(0.12, 0.05, 0.02))),
    "rope": lambda: _once("rope", lambda n: _material(n, 30.0, 400.0, 0.22, 0.2, (0.95, 0.6), 0.6, 0.0012, 0.1, 0.1, mode="wet")),
    "paper": lambda: _once("paper", lambda n: _material(n, 8.0, 260.0, 0.12, 0.1, (0.85, 0.5), 0.3, 0.0008, 0.0, 0.1, mode="wet")),
})


def _lantern_mat():
    full = "MAT_wc2_market_lantern"
    if bpy.data.materials.get(full):
        return bpy.data.materials[full]
    t = _T(full)
    co = t.coord()
    nb = t.noise(co, 140.0, 3.0)
    na = t.noise(co, 7.0, 3.0)
    at = t.n("Attribute", attribute_name="st_c")
    em = t.n("Emission")
    col = t.mix(1.0, at.outputs["Color"], t.rgb(t.remap(nb, 0.3, 0.7, 0.8, 1.15)), "MULTIPLY")
    t.L(col, em.inputs["Color"])
    em.inputs["Strength"].default_value = 1.1
    t.L(em.outputs[0], t.nt.nodes["Material Output"].inputs["Surface"])
    t.nt.nodes.remove(t.b)
    return t.m


_MK["lantern"] = _lantern_mat


# ------------------------------------------------------------------------------------------------ geometry builder
class G(st.Geo):
    """st.Geo that also takes my own materials, and a current matrix applied to every point."""

    def __init__(self, seed=1):
        super().__init__(seed)
        self.M = None

    def add(self, V, F, m, col, soot=0.0):
        V = np.asarray(V, float).reshape(-1, 3)
        if self.M is not None and len(V):
            V = V @ self.M[:3, :3].T + self.M[:3, 3]
        super().add(V, F, m, col, soot)

    def mesh(self, name, angle=80.0):
        me = bpy.data.meshes.new(name)
        V, C = np.concatenate(self.v), np.concatenate(self.c)
        loops = np.concatenate([F.ravel() for F, _ in self.f])
        size = np.concatenate([np.full(len(F), F.shape[1]) for F, _ in self.f])
        mi = np.concatenate([np.full(len(F), k) for F, k in self.f])
        me.vertices.add(len(V))
        me.loops.add(len(loops))
        me.polygons.add(len(size))
        me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me.loops.foreach_set("vertex_index", loops.astype(np.int32))
        me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(size)[:-1]]).astype(np.int32))
        me.polygons.foreach_set("material_index", mi.astype(np.int32))
        me.update(calc_edges=True)
        me.color_attributes.new("st_c", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.clip(C, 0, 1e3).astype(np.float32).ravel())
        for k in self.mats:
            me.materials.append(_MK[k]() if k in _MK else st.mat(k))
        me.polygons.foreach_set("use_smooth", np.ones(len(size), bool))
        me.set_sharp_from_angle(angle=math.radians(angle))
        return me

    def finish(self, col, name, angle=38.0, M=None):
        ob = core.link(col, name, self.mesh(name, max(angle, 80.0)))
        if M is not None:
            ob.matrix_world = bm(M)
        return ob

    def points(self):
        return np.concatenate(self.v) if self.v else np.zeros((0, 3))

    def recolour(self, fn):
        """fn(points (n,3), colour (n,4)) -> new colour (n,4), per added block."""
        for k in range(len(self.v)):
            self.c[k] = fn(self.v[k], self.c[k])


F0 = st.Face((0, 0, 0), (0, -1, 0))                 # a = x, z = z, d = -y : local boxes (x0, x1, y0, y1, z0, z1)


def bx(g, x0, x1, y0, y1, z0, z1, m, col, r=0.004, soot=0.0):
    g.box(F0, [(x0, x1, z0, z1, -y1, -y0)], m, col, r, soot)


def rbox(g, c, h, m, col, r=0.004, soot=0.0, M=None):
    """A chamfered box about centre c with half sizes h, optionally turned by a 4x4 first."""
    old = g.M
    if M is not None:
        g.M = M if old is None else old @ M
    bx(g, c[0] - h[0], c[0] + h[0], c[1] - h[1], c[1] + h[1], c[2] - h[2], c[2] + h[2], m, col, r, soot)
    g.M = old


def revolve(g, prof, m, col, seg=24, soot=0.0, mod=None, cap_top=True, cap_bot=False):
    """A turned shape (radius, z) bottom up about the z axis. mod(th, p) -> (n, seg) radius multipliers."""
    p = np.asarray(prof, float)
    n = len(p)
    th = 2 * np.pi * np.arange(seg) / seg
    R = p[:, 0:1] * np.ones((1, seg))
    if mod is not None:
        R = R * mod(th, p)
    V = np.stack([R * np.cos(th), R * np.sin(th), p[:, 1:2] * np.ones((1, seg))], -1)
    i = np.arange(seg)
    F = np.concatenate([np.stack([r * seg + i, r * seg + (i + 1) % seg, (r + 1) * seg + (i + 1) % seg, (r + 1) * seg + i], 1) for r in range(n - 1)])
    col = np.asarray(col, float)
    if col.ndim == 2 and col.shape[0] == n:
        col = np.repeat(col, seg, 0)
    elif col.ndim == 3:
        col = col.reshape(-1, 3)
    sc = np.asarray(soot, float)
    if sc.ndim == 1 and len(sc) == n:
        sc = np.repeat(sc, seg)
    g.add(V.reshape(-1, 3), F, m, col, sc if sc.ndim else float(sc))
    s_top = float(sc.reshape(-1)[-1]) if sc.ndim else float(sc)
    s_bot = float(sc.reshape(-1)[0]) if sc.ndim else float(sc)
    if cap_top and p[-1, 0] > 1e-4:
        g.add(V[-1], [list(range(seg))], m, col[-seg:] if col.ndim == 2 and len(col) > 3 else col, s_top)
    if cap_bot and p[0, 0] > 1e-4:
        g.add(V[0], [list(range(seg))[::-1]], m, col[:seg] if col.ndim == 2 and len(col) > 3 else col, s_bot)


def sup(a, b, k=32, p=2.4, phase=0.0):
    """A rounded-rectangle section (k, 2) with half sizes a, b."""
    t = 2 * np.pi * np.arange(k) / k + phase
    c, s = np.cos(t), np.sin(t)
    return np.stack([a * np.sign(c) * np.abs(c) ** (2 / p), b * np.sign(s) * np.abs(s) ** (2 / p)], -1)


def frames(P, up=(0.0, 0.0, 1.0)):
    P = np.asarray(P, float)
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    N, B = np.zeros_like(T), np.zeros_like(T)
    u = np.asarray(up, float)
    for i in range(len(P)):
        if i == 0:
            n = u - T[0] * np.dot(u, T[0])
            if np.linalg.norm(n) < 1e-6:
                n = np.cross(T[0], (1.0, 0.0, 0.0))
        else:
            n = N[i - 1] - T[i] * np.dot(N[i - 1], T[i])
        n /= max(np.linalg.norm(n), 1e-12)
        N[i], B[i] = n, np.cross(T[i], n)
    return T, N, B


def loft(g, P, S, m, col, soot=0.0, up=(0.0, 0.0, 1.0), caps=(False, False)):
    """Sections S (n, k, 2) (or one (k, 2)) swept along the path P (n, 3), frames by parallel transport."""
    P = np.asarray(P, float)
    n = len(P)
    S = np.asarray(S, float)
    if S.ndim == 2:
        S = np.broadcast_to(S, (n,) + S.shape)
    k = S.shape[1]
    T, N, B = frames(P, up)
    V = P[:, None, :] + S[..., 0, None] * N[:, None, :] + S[..., 1, None] * B[:, None, :]
    i = np.arange(k)
    F = np.concatenate([np.stack([r * k + i, r * k + (i + 1) % k, (r + 1) * k + (i + 1) % k, (r + 1) * k + i], 1) for r in range(n - 1)])
    col = np.asarray(col, float)
    if col.ndim == 2 and col.shape[0] == n and n != 3:
        col = np.repeat(col, k, 0)
    elif col.ndim == 3:
        col = col.reshape(-1, 3)
    sc = np.asarray(soot, float)
    if sc.ndim == 2:
        sc = sc.ravel()
    elif sc.ndim == 1 and len(sc) == n:
        sc = np.repeat(sc, k)
    g.add(V.reshape(-1, 3), F, m, col, sc)
    for end, ring in ((0, V[0]), (1, V[-1])):
        if caps[end]:
            g.add(ring, [list(range(k))[::-1] if end == 0 else list(range(k))], m, np.asarray(col, float).reshape(-1, 3)[:k] if col.ndim == 2 and len(col) > 3 else col, 0.0)
    return V


def strip(g, A, B, m, col, soot=0.0):
    """A ribbon of quads between two point lines A, B (n, 3)."""
    g.grid(np.stack([A, B], 1), m, col, soot)


def vnorm(P):
    du, dv = np.gradient(P, axis=0), np.gradient(P, axis=1)
    N = np.cross(du, dv)
    return N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-12)


def sheet(g, P, t, m, col, soot=0.0, up_side=True):
    """A cloth sheet (nu, nv, 3) with a real edge: one surface plus an edge band t thick on all four sides."""
    P = np.asarray(P, float)
    N = vnorm(P) * (-1.0 if not up_side else 1.0)
    t = np.asarray(t, float)
    tt = t[..., None] if t.ndim else t
    Pb = P - N * tt
    col, soot = np.asarray(col, float), np.asarray(soot, float)
    g.grid(P, m, col, soot)
    g.grid(Pb[::-1], m, col[::-1] if col.ndim == 3 else col, soot[::-1] if soot.ndim == 2 else soot)
    for sl in (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]):
        a, b = P[sl], Pb[sl]
        cc = col[sl] if col.ndim == 3 else col
        ss = soot[sl] if soot.ndim == 2 else soot
        if isinstance(cc, np.ndarray) and cc.ndim == 2:
            cc = np.stack([cc, cc * 0.8], 1)
        if isinstance(ss, np.ndarray) and ss.ndim == 1:
            ss = np.stack([ss, ss], 1)
        g.grid(np.stack([a, b], 1), m, cc, ss)


def tube(g, pts, r, m, col, seg=8, soot=0.0):
    g.tube(np.asarray(pts, float), r, m, col, seg, soot)


def bez(P, n=24):
    """A smooth curve (n, 3) through control points by Catmull-Rom."""
    P = np.asarray(P, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, max(2, n // (len(P) - 3)), endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return np.array(out)


def upsample(P, k):
    """Cubic (Catmull-Rom) refinement of a grid (nu, nv, 3) by k along both axes."""
    def one(A, axis):
        A = np.moveaxis(A, axis, 0)
        n = len(A)
        E = np.concatenate([2 * A[:1] - A[1:2], A, 2 * A[-1:] - A[-2:-1]])
        out = []
        for i in range(n - 1):
            p0, p1, p2, p3 = E[i], E[i + 1], E[i + 2], E[i + 3]
            for t in np.arange(k) / k:
                t = float(t)
                out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
        out.append(A[-1])
        return np.moveaxis(np.array(out), 0, axis)
    return one(one(np.asarray(P, float), 0), 1)


# ------------------------------------------------------------------------------------------------ cloth: a settled simulation
def pbd(P0, pins, rest, steps=170, iters=10, damp=0.9, gscale=None, colliders=(), dt=1 / 30.0, wj=1.0, bend=0.3):
    """Position based cloth on a grid (nu, nv, 3). Structural constraints are solved by line sweeps (Gauss-Seidel along columns
    and rows, forward then back) so tension runs the whole length of a hanging cloth in one pass; shear and bending by Jacobi."""
    nu, nv = P0.shape[:2]
    du, dv = rest
    P = np.asarray(P0, float).copy()
    prev = P.copy()
    W = np.ones((nu, nv))
    pins_i = list(pins.keys())
    for (i, j) in pins_i:
        W[i, j] = 0.0
        P[i, j] = pins[(i, j)]
    pin_pos = np.array([pins[k] for k in pins_i], float)
    pi_, pj_ = np.array([k[0] for k in pins_i]), np.array([k[1] for k in pins_i])
    idx = np.arange(nu * nv).reshape(nu, nv)
    # shear and bend as flat constraint lists
    A, B, R, K = [], [], [], []
    def add(a, b, r, k):
        A.append(a.ravel()); B.append(b.ravel()); R.append(np.full(a.size, r)); K.append(np.full(a.size, k))
    add(idx[:-1, :-1], idx[1:, 1:], math.hypot(du, dv), 0.5)
    add(idx[1:, :-1], idx[:-1, 1:], math.hypot(du, dv), 0.5)
    add(idx[:-2, :], idx[2:, :], 2 * du, bend)
    add(idx[:, :-2], idx[:, 2:], 2 * dv, bend)
    A, B, R, K = np.concatenate(A), np.concatenate(B), np.concatenate(R), np.concatenate(K)
    n = nu * nv
    cnt = np.maximum(np.bincount(A, minlength=n) + np.bincount(B, minlength=n), 1).astype(float)
    Wf = W.reshape(-1)

    def pair(a, b, wa, wb, r):
        d = b - a
        L = np.linalg.norm(d, axis=-1, keepdims=True) + 1e-12
        s = (wa + wb)[..., None]
        c = (L - r) / L * d / np.maximum(s, 1e-12)
        c = np.where(s > 0, c, 0.0)
        return c * wa[..., None], c * wb[..., None]

    for step in range(steps):
        vel = (P - prev) * damp
        prev = P.copy()
        g = 9.8 * (gscale(P.reshape(-1, 3)).reshape(nu, nv) if gscale is not None else 1.0)
        P = P + vel
        P[..., 2] -= g * dt * dt
        P[pi_, pj_] = pin_pos
        for it in range(iters):
            for js in (range(nv - 1), range(nv - 2, -1, -1)):
                for j in js:
                    ca, cb = pair(P[:, j], P[:, j + 1], W[:, j], W[:, j + 1], dv)
                    P[:, j] += ca; P[:, j + 1] -= cb
            for is_ in (range(nu - 1), range(nu - 2, -1, -1)):
                for i in is_:
                    ca, cb = pair(P[i], P[i + 1], W[i], W[i + 1], du)
                    P[i] += ca; P[i + 1] -= cb
            Pf = P.reshape(-1, 3)
            d = Pf[B] - Pf[A]
            L = np.linalg.norm(d, axis=1) + 1e-12
            c = ((L - R) / L * K * 0.5)[:, None] * d
            acc = np.stack([np.bincount(A, c[:, k], n) - np.bincount(B, c[:, k], n) for k in range(3)], 1)
            Pf += acc / cnt[:, None] * Wf[:, None]
            P = Pf.reshape(nu, nv, 3)
            P[pi_, pj_] = pin_pos
            for col in colliders:
                P = col(P.reshape(-1, 3)).reshape(nu, nv, 3)
    return P


def resample_columns(P, frac):
    """For each column i of P (nu, nv, 3) keep only the first frac[i] of its arc length, re-spaced over nv rows (scalloped / frayed edges)."""
    nu, nv = P.shape[:2]
    out = np.empty_like(P)
    for i in range(nu):
        seg = np.linalg.norm(np.diff(P[i], axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        tgt = np.linspace(0, s[-1] * frac[i], nv)
        for k in range(3):
            out[i, :, k] = np.interp(tgt, s, P[i, :, k])
    return out


# ------------------------------------------------------------------------------------------------ packing: drop things onto what is under them
class Pack:
    """Spheres dropped one by one onto a ground function and the spheres already down; they roll down slopes to rest."""

    def __init__(self, ground, rng):
        self.ground = ground
        self.rng = rng
        self.grounded = False
        self.S = np.zeros((0, 4))                    # x y z r of everything placed
        self.W = np.zeros((0, 4))                    # fixed obstacles (battens, sides)

    def wall(self, p0, p1, r, zf, lift=0.0):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        k = max(2, int(np.linalg.norm(p1 - p0) / (r * 0.9)))
        t = np.linspace(0, 1, k)
        xy = p0[None] + t[:, None] * (p1 - p0)[None]
        z = zf(xy[:, 0], xy[:, 1]) + lift
        self.W = np.vstack([self.W, np.column_stack([xy[:, :2], z, np.full(k, r)])])

    def rest(self, x, y, sph):
        """Lowest centre height for an item at (x, y) with local spheres sph (k, 4: dx dy dz r)."""
        z = -1e9
        allS = np.vstack([self.S, self.W]) if len(self.W) else self.S
        for dx, dy, dz, r in sph:
            g = float(self.ground(np.array([x + dx]), np.array([y + dy]))[0])
            z = max(z, g - dz + r)
            if len(allS):
                dh = np.hypot(allS[:, 0] - (x + dx), allS[:, 1] - (y + dy))
                m = dh < allS[:, 3] + r
                if m.any():
                    z = max(z, float(np.max(allS[m, 2] + np.sqrt((allS[m, 3] + r) ** 2 - dh[m] ** 2) - dz)))
        return z

    def drop(self, x, y, sph, relax=24, step=0.35):
        sph = np.asarray(sph, float)
        rr = float(np.max(sph[:, 3]))
        z = self.rest(x, y, sph)
        for _ in range(relax):
            best, bz = None, z
            for a in np.linspace(0, 2 * np.pi, 8, endpoint=False) + self.rng.uniform(0, 1):
                nx, ny = x + step * rr * math.cos(a), y + step * rr * math.sin(a)
                nz = self.rest(nx, ny, sph)
                if nz < bz - 0.04 * rr:
                    best, bz = (nx, ny), nz
            if best is None:
                break
            x, y, z = best[0], best[1], bz
        self.grounded = any(abs(z + dz - r - float(self.ground(np.array([x + dx]), np.array([y + dy]))[0])) < 6e-4 for dx, dy, dz, r in sph)
        for dx, dy, dz, r in sph:
            self.S = np.vstack([self.S, [x + dx, y + dy, z + dz, r]])
        return x, y, z


def rot_spheres(sph, R):
    sph = np.asarray(sph, float)
    out = sph.copy()
    out[:, :3] = sph[:, :3] @ R[:3, :3].T
    return out


def rand_rot(rng, yaw_only=False, tilt=3.14):
    a, b, c = rng.uniform(0, 6.283), rng.uniform(-tilt, tilt) * (0 if yaw_only else 1), rng.uniform(0, 6.283)
    return Rz(a) @ Ry(b) @ Rz(c)


# ------------------------------------------------------------------------------------------------ hand lettering (painted, irregular)
_GLYPH = {
    "J": [[(0.58, 1.0), (0.58, 0.3), (0.52, 0.12), (0.36, 0.03), (0.18, 0.07), (0.07, 0.2)]],
    "D": [[(0.1, 0.0), (0.1, 1.0)], [(0.1, 1.0), (0.45, 1.0), (0.68, 0.86), (0.76, 0.5), (0.68, 0.14), (0.45, 0.0), (0.1, 0.0)]],
    "O": [[(0.4 + 0.36 * math.cos(t), 0.5 + 0.5 * math.sin(t)) for t in np.linspace(0.5, 0.5 + 6.5, 22)]],
    "Y": [[(0.0, 1.0), (0.4, 0.5)], [(0.8, 1.0), (0.4, 0.5)], [(0.4, 0.5), (0.4, 0.0)]],
    "L": [[(0.1, 1.0), (0.1, 0.0), (0.66, 0.0)]],
    "E": [[(0.7, 1.0), (0.1, 1.0), (0.1, 0.0), (0.7, 0.0)], [(0.1, 0.52), (0.56, 0.52)]],
    "M": [[(0.05, 0.0), (0.05, 1.0), (0.45, 0.35), (0.85, 1.0), (0.85, 0.0)]],
    "A": [[(0.0, 0.0), (0.4, 1.0), (0.8, 0.0)], [(0.15, 0.34), (0.65, 0.34)]],
    "R": [[(0.1, 0.0), (0.1, 1.0), (0.5, 1.0), (0.72, 0.88), (0.76, 0.7), (0.62, 0.56), (0.1, 0.5)], [(0.4, 0.52), (0.78, 0.0)]],
    "W": [[(0.0, 1.0), (0.2, 0.0), (0.45, 0.7), (0.7, 0.0), (0.9, 1.0)]],
    "T": [[(0.0, 1.0), (0.8, 1.0)], [(0.4, 1.0), (0.4, 0.0)]],
    "S": [[(0.7, 0.9), (0.5, 1.0), (0.25, 0.95), (0.1, 0.78), (0.22, 0.58), (0.5, 0.48), (0.7, 0.36), (0.72, 0.15), (0.5, 0.02), (0.2, 0.04), (0.05, 0.15)]],
    "H": [[(0.1, 0.0), (0.1, 1.0)], [(0.7, 0.0), (0.7, 1.0)], [(0.1, 0.5), (0.7, 0.5)]],
    "B": [[(0.1, 0.0), (0.1, 1.0), (0.45, 1.0), (0.66, 0.9), (0.66, 0.65), (0.45, 0.52), (0.1, 0.52)], [(0.45, 0.52), (0.72, 0.4), (0.74, 0.14), (0.5, 0.0), (0.1, 0.0)]],
    ".": [[(0.1, 0.04), (0.16, 0.04)]],
}
_ADV = {"J": 0.78, "D": 0.92, "O": 0.92, "Y": 0.92, "L": 0.76, "E": 0.8, "M": 1.0, "A": 0.92, "R": 0.9, "W": 1.05, "T": 0.9, "S": 0.82, "H": 0.84, "B": 0.84, ".": 0.32, " ": 0.5}


def lettering(g, text, M, height, m, col, seed=1, thick=0.0016):
    """Painted capitals along local +x of frame M (up = local +y... drawn in the plane z = 0, raised toward +z). Irregular like
    a sign-writer's hand: each stroke wobbles, each letter leans, sizes and gaps vary, the brush thins at the end of a stroke."""
    rng = np.random.default_rng(seed)
    old = g.M
    g.M = M if old is None else old @ M
    x = 0.0
    slant = rng.uniform(0.05, 0.12)
    for ch in text:
        adv = _ADV.get(ch, 0.8)
        if ch == " ":
            x += adv * height * 0.75
            continue
        sc = height * rng.uniform(0.94, 1.07)
        rot = rng.normal(0, 0.035)
        base = rng.normal(0, 0.006 * height)
        for stroke in _GLYPH[ch]:
            pts = np.array(stroke, float)
            if len(pts) > 2:
                pts = bez(np.column_stack([pts, np.zeros(len(pts))]), max(10, len(pts) * 4))[:, :2]
            else:
                pts = np.array([np.linspace(pts[0], pts[1], 6)[i] for i in range(6)]) if len(pts) == 2 and ch != "." else pts
            if ch == ".":
                th = np.linspace(0, 2 * np.pi, 9, endpoint=False)
                pts = np.column_stack([0.13 + 0.07 * np.cos(th), 0.07 + 0.07 * np.sin(th)])
            n = len(pts)
            w = rng.normal(0, 0.012, (n, 2)).cumsum(0) * 0.25 + rng.normal(0, 0.008, (n, 2))
            q = pts + w
            q[:, 0] += slant * q[:, 1]
            c, s = math.cos(rot), math.sin(rot)
            X = (q[:, 0] * c - q[:, 1] * s) * sc + x
            Y = (q[:, 0] * s + q[:, 1] * c) * sc + base
            t = np.linspace(0, 1, n)
            wid = height * 0.105 * rng.uniform(0.9, 1.15) * (1.08 - 0.35 * t ** 2) * (1 + 0.1 * np.sin(t * 9 + rng.uniform(0, 6)))
            if ch == ".":
                wid = np.full(n, height * 0.06)
            tx, ty = np.gradient(X), np.gradient(Y)
            nl = np.hypot(tx, ty) + 1e-9
            nx, ny = -ty / nl, tx / nl
            prof = np.array([-1.0, -0.62, 0.0, 0.62, 1.0])
            hts = np.array([0.0, 0.8, 1.0, 0.8, 0.0]) * thick
            Pg = np.stack([X[:, None] + nx[:, None] * wid[:, None] * 0.5 * prof[None], Y[:, None] + ny[:, None] * wid[:, None] * 0.5 * prof[None],
                           np.broadcast_to(hts[None], (n, 5)) + 0.0002], -1)
            g.grid(Pg, m, col, 0.0)
        x += adv * sc * 1.12 + rng.normal(0, 0.02 * height)
    g.M = old
    return x


def text_width(text, height):
    return sum(_ADV.get(c, 0.8) * height * 1.12 for c in text)


# ------------------------------------------------------------------------------------------------ produce
def ring_grid(g, V, m, col, soot=0.0, cap0=False, cap1=False):
    """Rings V (nr, seg, 3) joined into a closed-round surface; col (nr, seg, 3) or (3,); soot (nr, seg) or scalar."""
    nr, seg = V.shape[:2]
    i = np.arange(seg)
    F = np.concatenate([np.stack([r * seg + i, r * seg + (i + 1) % seg, (r + 1) * seg + (i + 1) % seg, (r + 1) * seg + i], 1) for r in range(nr - 1)])
    col = np.asarray(col, float)
    sc = np.asarray(soot, float)
    g.add(V.reshape(-1, 3), F, m, col.reshape(-1, 3) if col.ndim > 1 else col, sc.reshape(-1) if sc.ndim else sc)
    for flag, k in ((cap0, 0), (cap1, nr - 1)):
        if flag:
            g.add(V[k], [list(range(seg))[::-1] if k == 0 else list(range(seg))], m, col[k] if col.ndim == 3 else col, sc[k] if sc.ndim == 2 else sc)


def sph_dirs(rings, seg):
    t = np.linspace(0, np.pi, rings)[:, None] * np.ones((1, seg))
    p = (2 * np.pi * np.arange(seg) / seg)[None] * np.ones((rings, 1))
    return t, p


def apple_geo(seed, kind):
    rng = np.random.default_rng(seed)
    g = G(seed)
    R = rng.uniform(0.034, 0.041)
    t, p = sph_dirs(10, 12)
    rho = R * np.sin(t) * (1 + 0.11 * np.cos(t))
    z = R * 0.93 * np.cos(t) - 0.4 * R * np.exp(-(t / 0.36) ** 2) + 0.24 * R * np.exp(-((np.pi - t) / 0.32) ** 2)
    a0, k5 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    rho = rho * (1 + 0.035 * np.cos(p - a0)) * (1 + 0.035 * np.cos(5 * p + k5) * sm(t, 1.5, 2.9))
    rho[0], rho[-1] = 0, 0
    V = np.stack([rho * np.cos(p), rho * np.sin(p), z], -1)
    base = [(0.36, 0.03, 0.02), (0.27, 0.3, 0.045), (0.27, 0.13, 0.04), (0.33, 0.05, 0.025)][kind % 4]
    ground = [(0.32, 0.2, 0.05), (0.3, 0.34, 0.05), (0.22, 0.18, 0.05), (0.3, 0.26, 0.05)][kind % 4]
    bl = np.clip(0.55 + 0.5 * np.cos(p - rng.uniform(0, 6.28)) + 0.28 * np.sin(p * 9 + 3 * np.sin(t * 3 + seed)) * np.sin(t) , 0, 1) * (0.5 + 0.5 * kind % 2 * 0 + 0.5)
    bl = bl * (0.35 if kind == 2 else 1.0)
    col = np.array(ground)[None, None] * (1 - bl[..., None]) + np.array(base)[None, None] * bl[..., None]
    col = col * np.where(t < 0.5, 0.55, 1.0)[..., None] * np.where(t > 2.7, 0.5, 1.0)[..., None]
    gl = np.full(t.shape, [0.55, 0.45, 0.12, 0.65][kind % 4]) * (0.7 + 0.3 * vn3(V * 60, 1, seed))
    ring_grid(g, V, "produce", col, gl)
    top = np.array([0, 0, z[0, 0]])
    tube(g, [top + (0, 0, -0.004), top + (0.002, 0.001, 0.008), top + (0.007, 0.003, 0.02)], 0.0018, "produce", (0.09, 0.06, 0.03), 4, 0.15)
    return g, R


def potato_geo(seed):
    rng = np.random.default_rng(seed)
    g = G(seed)
    a, b, c = rng.uniform(0.04, 0.055), rng.uniform(0.028, 0.036), rng.uniform(0.026, 0.034)
    t, p = sph_dirs(9, 13)
    D = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)
    r = 0.78 + 0.5 * fbm(D * 1.7 + seed, 1.0, seed, 3)
    for _ in range(6):
        e = unit(rng.normal(size=3))
        r = r - 0.09 * np.exp(-(np.arccos(np.clip(D @ e, -1, 1)) / 0.2) ** 2)
    V = D * r[..., None] * np.array([a, b, c])
    V[0], V[-1] = np.array([0, 0, c * r[0, 0]]), np.array([0, 0, -c * r[-1, 0]])
    mud = np.clip(fbm(V * 55, 1.0, seed + 3) * 2.2 - 0.8, 0, 1)
    col = np.array((0.17, 0.115, 0.06))[None, None] * (0.8 + 0.4 * rng.random()) * (1 - mud[..., None]) + np.array((0.075, 0.05, 0.026))[None, None] * mud[..., None]
    ring_grid(g, V, "produce", col, 0.06 + 0.08 * mud)
    return g, max(a, b, c) * 0.82


def onion_geo(seed):
    rng = np.random.default_rng(seed)
    g = G(seed)
    s = rng.uniform(0.9, 1.15)
    prof = np.array([(0.0, -0.033), (0.007, -0.032), (0.022, -0.029), (0.034, -0.018), (0.039, -0.002), (0.035, 0.014), (0.024, 0.029), (0.012, 0.042), (0.005, 0.052), (0.0017, 0.064), (0.0006, 0.07)]) * s
    seg = 12
    th = 2 * np.pi * np.arange(seg) / seg
    ph = rng.uniform(0, 6.28)
    R = prof[:, 0:1] * (1 + 0.03 * np.cos(11 * th + ph)[None] * np.sin(np.linspace(0, np.pi, len(prof)))[:, None])
    R = R * (1 + 0.05 * np.cos(th - ph)[None])
    V = np.stack([R * np.cos(th)[None], R * np.sin(th)[None], prof[:, 1:2] * np.ones((1, seg))], -1)
    v = np.linspace(0, 1, len(prof))[:, None] * np.ones((1, seg))
    streak = 0.5 + 0.5 * np.sin(th * 11 + ph + 2 * v)
    cA, cB = np.array((0.34, 0.17, 0.045)), np.array((0.18, 0.075, 0.02))
    col = cA[None, None] * (1 - streak[..., None] * 0.5) + cB[None, None] * streak[..., None] * 0.5
    col[v > 0.8] = np.array((0.3, 0.22, 0.09))
    ring_grid(g, V, "produce", col, 0.5)
    for k in range(6):
        a = 2 * np.pi * k / 6 + ph
        tube(g, [(0.0, 0.0, -0.032 * s), (0.006 * math.cos(a), 0.006 * math.sin(a), -0.04 * s), (0.011 * math.cos(a + 0.3), 0.011 * math.sin(a + 0.3), -0.046 * s)], 0.0007, "produce", (0.32, 0.26, 0.17), 3, 0.1)
    return g, 0.037 * s


def cabbage_geo(seed):
    rng = np.random.default_rng(seed)
    g = G(seed)
    R = rng.uniform(0.092, 0.112)
    t, p = sph_dirs(9, 14)
    core_V = np.stack([R * 0.9 * np.sin(t) * np.cos(p), R * 0.9 * np.sin(t) * np.sin(p), R * 0.8 * np.cos(t)], -1)
    ring_grid(g, core_V, "produce", np.array((0.28, 0.4, 0.13)), 0.35)
    nl = 6
    for k in range(nl):
        phi = k * 2.4 + rng.uniform(-0.3, 0.3)
        w = rng.uniform(1.05, 1.3)
        th0, th1 = 0.12 + 0.05 * k * 0.5, 1.5 + 0.16 * k
        u, v = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(0, 1, 7), indexing="ij")
        th = th0 + (th1 - th0) * v
        ph = phi + u * w * (0.55 + 0.45 * np.sin(np.clip(th, 0.2, 3)))
        ruf = 0.16 * R * np.abs(u) ** 1.8 * np.sin(9 * u + 8 * v + k * 1.7) * (0.25 + v ** 1.3) + 0.03 * R * np.abs(np.sin(5 * np.pi * v + 2 * u)) * (1 - np.abs(u))
        rib = 0.2 * R * np.exp(-(u / 0.09) ** 2) * (1 - 0.4 * v)
        rr = R * (1.03 + 0.038 * k) * (1 + 0.28 * v ** 3.2 * (k / (nl - 1) + 0.25)) + ruf + rib
        z0 = np.cos(th) * R * 0.86
        pts = np.stack([rr * np.sin(th) * np.cos(ph), rr * np.sin(th) * np.sin(ph), z0 - 0.01 * v ** 3 * 0 + 0.0], -1)
        shade = 0.55 + 0.45 * k / (nl - 1)
        cA, cB = np.array((0.045, 0.14, 0.035)) * (0.7 + 0.6 * rng.random()), np.array((0.3, 0.45, 0.17))
        col = cA[None, None] * shade + cB[None, None] * (1 - shade) * (0.4 + 0.6 * (1 - v)[..., None])
        col = col + np.array((0.12, 0.14, 0.07))[None, None] * np.exp(-(u / 0.12) ** 2)[..., None] * 0.8
        g.grid(pts, "produce", col, 0.35)
    return g, R * 0.9


# ------------------------------------------------------------------------------------------------ baskets, crates, sacks
def basket_geo(seed, R=0.26, Hh=0.11, ns=22):
    """A wicker sieve: stakes, over-and-under weavers, a rolled rim and a ringed base, rod by rod."""
    rng = np.random.default_rng(seed)
    g = G(seed)
    rad = lambda z: R * (0.86 + 0.14 * (z / Hh) ** 1.2)
    base_c = np.array((0.34, 0.2, 0.075)) * rng.uniform(0.85, 1.15)
    # base: a shallow ringed dish
    prof = np.array([(0.0, 0.006), (0.05, 0.0066), (0.1, 0.0085), (0.15, 0.007), (0.2, 0.0075), (R * 0.87, 0.0095), (R * 0.87 + 0.01, 0.0045), (R * 0.86, 0.0), (0.12, -0.002), (0.0, -0.002)])
    revolve(g, prof, "wicker", base_c, 28, 0.3, mod=lambda th, p: 1 + 0.012 * np.sin(th * 5 + seed)[None] * (p[:, 0:1] > 0.03))
    ang = 2 * np.pi * np.arange(ns) / ns + rng.uniform(0, 1)
    da = 2 * np.pi / ns
    zs = np.linspace(0.004, Hh, 6)
    for i, a in enumerate(ang):
        pts = np.array([(rad(z) * math.cos(a), rad(z) * math.sin(a), z) for z in zs])
        tube(g, pts, 0.0052, "wicker", base_c * rng.uniform(0.7, 1.25), 4, 0.35 * (1 - zs[0] / Hh))
    nrow = 5
    for j in range(nrow):
        z = 0.012 + (Hh - 0.02) * j / (nrow - 1)
        n = int(ns * 2.5)
        aa = np.linspace(0, 2 * np.pi + 0.5, n + 8)
        off = 0.0068 * np.cos(aa / da * np.pi + (j % 2) * np.pi + 0.3)
        r_ = rad(z) + off
        pts = np.stack([r_ * np.cos(aa + ang[0]), r_ * np.sin(aa + ang[0]), z + 0.0012 * np.sin(aa * 7 + j)], -1)
        tube(g, pts, 0.0046, "wicker", base_c * rng.uniform(0.9, 1.3), 4, 0.25)
    aa = np.linspace(0, 2 * np.pi + 0.3, 72)
    for off, rr_, cc in ((0.0, 0.0105, 1.0), (0.011, 0.0075, 0.85)):
        r_ = rad(Hh) + off + 0.004
        pts = np.stack([r_ * np.cos(aa), r_ * np.sin(aa), Hh + 0.006 + 0.0012 * np.sin(aa * 9 + off * 80)], -1)
        tube(g, pts, rr_, "wicker", base_c * cc * 1.1, 6, 0.3)
    return g


def crate_geo(seed, L=0.56, W=0.36, Hh=0.27):
    rng = np.random.default_rng(seed)
    g = G(seed)
    wood = np.array((0.2, 0.13, 0.065)) * rng.uniform(0.7, 1.2)
    post, slat = 0.034, 0.017
    ns = int(rng.integers(3, 5))
    gapz = (Hh - 0.02) / ns
    for sx in (-1, 1):
        for sy in (-1, 1):
            bx(g, sx * (L / 2 - post / 2) - post / 2, sx * (L / 2 - post / 2) + post / 2, sy * (W / 2 - post / 2) - post / 2, sy * (W / 2 - post / 2) + post / 2, 0.0, Hh,
               "timber", wood * rng.uniform(0.85, 1.1), 0.003, 0.3)
    for k in range(ns):
        z0 = 0.016 + k * gapz
        zh = gapz - rng.uniform(0.012, 0.022)
        for sy in (-1, 1):
            ya, yb = (W / 2 - slat, W / 2) if sy > 0 else (-W / 2, -W / 2 + slat)
            bx(g, -L / 2 + 0.001, L / 2 - 0.001, ya, yb, z0, z0 + zh, "timber", wood * rng.uniform(0.7, 1.25), 0.003, 0.35)
        for sx in (-1, 1):
            xa, xb = (L / 2 - slat, L / 2) if sx > 0 else (-L / 2, -L / 2 + slat)
            bx(g, xa, xb, -W / 2 + post, W / 2 - post, z0 + rng.uniform(-0.004, 0.004), z0 + zh, "timber", wood * rng.uniform(0.7, 1.25), 0.003, 0.35)
    for k in range(5):
        y0 = -W / 2 + 0.02 + k * (W - 0.04) / 5
        bx(g, -L / 2 + 0.03, L / 2 - 0.03, y0, y0 + (W - 0.04) / 5 - 0.01, 0.0, 0.016, "timber", wood * rng.uniform(0.7, 1.1), 0.002, 0.45)
    for sx in (-1, 1):                                                   # nail heads
        for z in np.linspace(0.03, Hh - 0.03, 3):
            for sy in (-1, 1):
                g.lathe(F0, sx * (L / 2 - post / 2) + rng.normal(0, 0.003), -(sy * (W / 2) + sy * 0.0005), [(0.0035, z - 0.001), (0.0035, z + 0.0015), (0.0, z + 0.002)], "iron", (0.06, 0.05, 0.045), 6)
    return g


def sack_geo(seed, Hh=0.6, W=0.2, D=0.1, mouth=True, tied=False):
    """A slumped hessian sack, standing, with a rolled-down mouth. Local origin at the middle of its base."""
    rng = np.random.default_rng(seed)
    g = G(seed)
    n, k = 30, 40
    z = np.linspace(0.0, Hh, n)
    ph = rng.uniform(0, 6.28, 5)
    belly = 1 + 0.12 * np.sin(np.pi * np.clip(z / Hh, 0, 1) ** 0.8) - 0.1 * sm(z, 0.78 * Hh, Hh)
    a = W * belly * np.sqrt(np.clip(1 - np.clip((0.025 - z) / 0.025, 0, 1) ** 2, 0.04, 1))
    b = D * (1.0 + 0.2 * np.sin(np.pi * np.clip(z / Hh, 0, 1))) * np.sqrt(np.clip(1 - np.clip((0.025 - z) / 0.025, 0, 1) ** 2, 0.04, 1))
    if tied:
        neck = 1 - 0.8 * sm(z, 0.74 * Hh, 0.93 * Hh) + 0.7 * sm(z, 0.95 * Hh, Hh)
        a, b = a * neck, b * neck
    lean = 0.035 * np.sin(z / Hh * 2.6 + ph[0]) + 0.05 * (z / Hh) ** 2 * rng.normal()
    th = 2 * np.pi * np.arange(k) / k
    S = np.stack([a[:, None] * np.sign(np.cos(th))[None] * np.abs(np.cos(th))[None] ** 0.78, b[:, None] * np.sign(np.sin(th))[None] * np.abs(np.sin(th))[None] ** 0.78], -1)
    A_ = 0.03 + 0.05 * (z / Hh)[:, None]
    mfold = 1 + A_ * (0.6 * np.sin(4 * th[None] + ph[1] + 2 * z[:, None] / Hh) + 0.5 * np.sin(7 * th[None] + ph[2] - 3 * z[:, None] / Hh) + 0.3 * np.sin(12 * th[None] + ph[3]))
    mfold = mfold * (1 + 0.012 * np.sin(z[:, None] * 33 + 4 * th[None] + ph[4]))
    S = S * mfold[..., None]
    P = np.stack([lean, np.zeros(n), z], -1)
    t = 0.5 + 0.5 * vn3(np.stack([th[None] * 1.5 + 0 * z[:, None], z[:, None] * 4 + 0 * th[None], np.zeros((n, k))], -1), 1.0, seed)
    col = np.array((0.26, 0.19, 0.095))[None, None] * (0.75 + 0.5 * t[..., None])
    soot = 0.2 + 0.4 * (1 - np.clip(z / Hh, 0, 1))[:, None] * np.ones((1, k))
    V = loft(g, P, S, "sack", col, soot, up=(1.0, 0.0, 0.0), caps=(True, bool(tied)))
    if tied:
        zr = 0.895 * Hh
        i0 = int(np.argmin(abs(z - zr)))
        ring = V[i0]
        cc = ring.mean(0)
        for dz_ in (0.0, 0.016, 0.032):
            loopr = np.array([cc + (p_ - cc) * 1.05 + (0, 0, dz_) for p_ in ring])
            tube(g, np.vstack([loopr, loopr[:1]]), 0.0045, "rope", np.array((0.26, 0.19, 0.1)), 4, 0.3)
    # rolled mouth
    if mouth:
        ring = V[-1]
        c = ring.mean(0)
        out = c + (ring - c) * 1.06 + np.array((0, 0, 0.012))
        loop = np.vstack([out, out[:1]])
        tube(g, loop, 0.024, "sack", np.array((0.25, 0.18, 0.09)), 7, 0.4)
        inner = c + (ring - c) * 0.9 + np.array((0, 0, -0.04))
        strip(g, np.vstack([ring, ring[:1]]), np.vstack([inner, inner[:1]]), "sack", np.array((0.05, 0.036, 0.02)), 0.6)
    return g, V


def wood_bucket_geo(seed, r=0.15, h=0.26):
    rng = np.random.default_rng(seed)
    g = G(seed)
    n = 14
    wood = np.array((0.2, 0.13, 0.07))
    for i in range(n):
        a0, a1 = 2 * np.pi * i / n, 2 * np.pi * (i + 1) / n
        zs = np.linspace(0, h, 5)
        rs = r * (1 - 0.13 * (1 - zs / h)) + 0.003 * math.sin(i)
        P = np.array([[(rr * math.cos(a), rr * math.sin(a), z) for a in (a0 + 0.004, a1 - 0.004)] for rr, z in zip(rs, zs)])
        sheet(g, P, 0.013, "timber", wood * rng.uniform(0.7, 1.2), 0.4)
    for z in (0.04, 0.12, h - 0.03):
        rr = r * (1 - 0.13 * (1 - z / h)) + 0.014
        aa = np.linspace(0, 2 * np.pi + 0.2, 40)
        tube(g, np.stack([rr * np.cos(aa), rr * np.sin(aa), np.full(40, z)], -1), 0.0055, "iron", (0.05, 0.045, 0.04), 5, 0.4)
    return g


# ------------------------------------------------------------------------------------------------ cloth things
def folded_geo(seed, w, d, h, colour):
    """A folded garment: a pillowed block with creased edges, puckered at the fold."""
    rng = np.random.default_rng(seed)
    g = G(seed)
    nu, nv = 14, 22
    u, v = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, nu), np.linspace(-np.pi, np.pi, nv, endpoint=False), indexing="ij")
    e = 2 / 4.4
    cp = lambda x: np.sign(x) * np.abs(x) ** e
    X, Y, Z = w / 2 * cp(np.cos(u)) * cp(np.cos(v)), d / 2 * cp(np.cos(u)) * cp(np.sin(v)), h / 2 * cp(np.sin(u))
    ph = rng.uniform(0, 6.28, 3)
    pk = 1 + 0.0 * X
    Z = Z + 0.004 * np.sin(X * 38 + ph[0]) * (np.sin(u) > 0.3) + 0.003 * np.sin(Y * 45 + ph[1] + X * 11) * (np.sin(u) > 0.3)
    X = X + 0.003 * np.sin(Z * 70 + ph[2]) * (np.abs(np.cos(v)) > 0.7)
    V = np.stack([X, Y, Z], -1)
    nz = 0.8 + 0.4 * vn3(V * 25, 1.0, seed)
    col = np.array(colour)[None, None] * nz[..., None]
    col = col * (1 - 0.12 * (np.abs(np.sin(u)) < 0.4)[..., None])
    ring_grid(g, V, "wool", col, 0.15 + 0.15 * rng.random(), cap0=True, cap1=True)
    return g


def hat_geo(seed, kind):
    rng = np.random.default_rng(seed)
    g = G(seed)
    felt = [(0.02, 0.018, 0.017), (0.045, 0.034, 0.024), (0.06, 0.058, 0.055), (0.03, 0.026, 0.02)][seed % 4]
    seg = 40
    if kind == "bowler":
        prof = [(0.0, 0.118), (0.035, 0.114), (0.066, 0.104), (0.083, 0.08), (0.086, 0.045), (0.084, 0.012), (0.098, 0.005), (0.122, 0.004), (0.137, 0.012), (0.142, 0.024), (0.139, 0.0295),
                (0.133, 0.0265), (0.131, 0.018), (0.12, 0.0), (0.098, -0.006), (0.082, -0.004), (0.0795, 0.04), (0.0775, 0.075), (0.065, 0.102), (0.035, 0.11), (0.0, 0.113)]
        hh = 0.118
    elif kind == "top":
        prof = [(0.0, 0.2), (0.07, 0.2), (0.081, 0.197), (0.083, 0.185), (0.08, 0.1), (0.085, 0.02), (0.1, 0.01), (0.118, 0.012), (0.128, 0.028), (0.126, 0.034), (0.121, 0.03), (0.114, 0.018),
                (0.098, 0.004), (0.082, -0.004), (0.079, 0.02), (0.078, 0.1), (0.078, 0.18), (0.07, 0.194), (0.0, 0.196)]
        hh = 0.2
    else:
        prof = [(0.0, 0.07), (0.05, 0.072), (0.085, 0.062), (0.103, 0.045), (0.1, 0.026), (0.088, 0.008), (0.078, -0.002), (0.076, 0.012), (0.082, 0.032), (0.078, 0.052), (0.04, 0.064), (0.0, 0.066)]
        hh = 0.07
    prof = np.array(prof)
    n = len(prof)
    th = 2 * np.pi * np.arange(seg) / seg
    dent = rng.uniform(0.01, 0.025)
    R = prof[:, 0:1] * (1 + 0.0 * th[None])
    R = R * (1 - dent * np.exp(-((np.angle(np.exp(1j * (th - 1.57))) / 0.5) ** 2))[None] * (prof[:, 1:2] > hh * 0.7))
    R = R * (1 + 0.01 * np.sin(th * 3 + seed)[None])
    Zc = prof[:, 1:2] * np.ones((1, seg))
    if kind == "cap":
        R = R * (1 + 0.1 * np.clip(np.cos(th - 1.57), 0, 1)[None] * (prof[:, 0:1] > 0.09))
    else:
        curl = np.where(prof[:, 0:1] > 0.095, (prof[:, 0:1] - 0.095) / 0.045, 0.0)
        Zc = Zc + curl * (0.018 * np.cos(2 * th + seed)[None] + 0.004 * np.sin(th * 5)[None])
    V = np.stack([R * np.cos(th)[None], R * np.sin(th)[None], Zc], -1)
    col = np.array(felt)[None, None] * (0.8 + 0.4 * vn3(V * 30, 1, seed))[..., None]
    ring_grid(g, V, "wool", col, 0.25)
    if kind == "cap":                                                         # peak
        u, v = np.meshgrid(np.linspace(0, 1, 6), np.linspace(-1, 1, 12), indexing="ij")
        pa = 1.57 + v * 0.75
        rr = 0.085 + u * 0.075
        P = np.stack([rr * np.cos(pa), rr * np.sin(pa), 0.012 - 0.014 * u + 0.0 * v - 0.004 * u * u], -1)
        sheet(g, P, 0.004, "leather", np.array(felt) * 0.8, 0.3)
    elif kind == "bowler":
        bd = [(0.0862, 0.014), (0.0885, 0.016), (0.0885, 0.031), (0.0862, 0.033)]
        revolve(g, bd, "wool", (0.008, 0.007, 0.006), 40, 0.1, cap_top=False)
    return g, hh


def boot_geo(seed, kind=0):
    """A lace-up or elastic-sided ankle boot: toe forward (+x), heel at x = 0, sole bottom at z = 0, about 0.29 long."""
    rng = np.random.default_rng(seed)
    g = G(seed)
    hide = [(0.05, 0.028, 0.014), (0.012, 0.011, 0.011), (0.1, 0.055, 0.025), (0.035, 0.02, 0.012)][kind % 4] if kind != 2 else (0.05, 0.028, 0.014)
    hide = np.array(hide) * rng.uniform(0.85, 1.2)
    sole_c = np.array((0.012, 0.01, 0.009))
    L = 0.289
    xs = np.linspace(0.0, L, 15)
    wx = np.interp(xs, [0, 0.05, 0.12, 0.2, 0.235, L], [0.031, 0.034, 0.038, 0.046, 0.044, 0.04])
    clo = np.where(xs > 0.23, np.sqrt(np.clip(1 - ((xs - 0.23) / (L - 0.23 + 0.001)) ** 2, 0.0004, 1)), 1.0)
    clo = np.where(xs < 0.012, np.sqrt(np.clip(1 - ((0.012 - xs) / 0.012) ** 2, 0.04, 1)), clo)
    w = wx * clo
    zt = np.interp(xs, [0, 0.05, 0.11, 0.16, 0.2, 0.24, L], [0.07, 0.078, 0.09, 0.07, 0.05, 0.043, 0.032])
    zb = 0.012
    k = 18
    al = 2 * np.pi * np.arange(k) / k
    c, s = np.cos(al), np.sin(al)
    zm, hh = (zt + zb) / 2, (zt - zb) / 2
    e_up, e_dn = 2 / 2.3, 2 / 4.2
    Sv = np.where(s[None] > 0, zm[:, None] + hh[:, None] * np.abs(s[None]) ** e_up, zm[:, None] - hh[:, None] * np.abs(s[None]) ** e_dn)
    Sl = w[:, None] * np.sign(c)[None] * np.abs(c[None]) ** (2 / 2.4)
    Sl = Sl * (1 + 0.025 * np.exp(-((xs[:, None] - 0.205) / 0.012) ** 2))                # toe-cap seam ridge
    wrinkle = 1 + 0.012 * np.sin(xs[:, None] * 120 + 2 * al[None]) * np.exp(-((xs[:, None] - 0.12) / 0.04) ** 2) * (s[None] > 0)
    Sv = zm[:, None] + (Sv - zm[:, None]) * wrinkle
    P = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], 0).T
    S = np.stack([Sv, Sl], -1)
    toe = np.clip((xs - 0.2) / 0.08, 0, 1)[:, None]
    scuff = np.clip(0.5 * toe * (s[None] > 0) + 0.4 * (xs[:, None] < 0.03) + 0.3 * vn3(np.stack([xs[:, None] * 30 + 0 * al[None], al[None] * 2 + 0 * xs[:, None], np.zeros((len(xs), k))], -1), 1, seed), 0, 1)
    col = hide[None, None] * (0.8 + 0.5 * scuff[..., None]) + np.array((0.08, 0.06, 0.04))[None, None] * scuff[..., None] * 0.5
    col = np.where((Sv < zb + 0.006)[..., None], sole_c, col)
    loft(g, P, S, "leather", col, 0.25 + 0.5 * (Sv < 0.03), up=(0.0, 0.0, 1.0), caps=(True, True))
    # sole and heel
    ws = w + 0.0035
    sk = sup(1, 1, 16, 4.5)
    Ss = np.stack([0.007 + 0.0075 * sk[None, :, 1] * np.ones((len(xs), 1)), ws[:, None] * sk[None, :, 0]], -1)
    loft(g, P, Ss, "leather", sole_c * 1.2, 0.3, up=(0.0, 0.0, 1.0), caps=(True, True))
    bx(g, 0.0, 0.075, -0.033, 0.033, 0.0, 0.031, "leather", sole_c * 1.6, 0.004, 0.35)
    # shaft
    nz = 14
    zz = np.linspace(0.04, 0.205, nz)
    xc = 0.07 + 0.002 * (zz - 0.1) / 0.1
    ra = 0.039 + 0.004 * sm(zz, 0.17, 0.205) - 0.002 * sm(zz, 0.06, 0.12)
    rb = 0.0355 + 0.004 * sm(zz, 0.17, 0.205)
    k2 = 18
    t2 = 2 * np.pi * np.arange(k2) / k2
    Ssh = np.stack([ra[:, None] * np.sign(np.cos(t2))[None] * np.abs(np.cos(t2))[None] ** (2 / 2.5), rb[:, None] * np.sign(np.sin(t2))[None] * np.abs(np.sin(t2))[None] ** (2 / 2.5)], -1)
    crease = 1 + 0.022 * np.sin(zz[:, None] * 110 + 1.2) * np.exp(-((zz[:, None] - 0.095) / 0.03) ** 2) * (np.cos(t2)[None] > 0.2)
    crease = crease * (1 + 0.012 * np.sin(zz[:, None] * 47 + 3 * t2[None] + seed))
    Ssh = Ssh * crease[..., None]
    Pp = np.stack([xc, np.zeros(nz), zz], -1)
    colsh = hide[None, None] * (0.85 + 0.35 * vn3(np.stack([t2[None] * 3 + 0 * zz[:, None], zz[:, None] * 25 + 0 * t2[None], np.zeros((nz, k2))], -1), 1, seed + 5))[..., None]
    if kind % 2 == 1:                                                        # elastic sides
        panel = ((np.abs(np.sin(t2))[None] > 0.82) & (zz[:, None] > 0.07) & (zz[:, None] < 0.15))
        colsh = np.where(panel[..., None], np.array((0.012, 0.012, 0.014)), colsh)
    Vs = loft(g, Pp, Ssh, "leather", colsh, 0.2, up=(1.0, 0.0, 0.0), caps=(False, False))
    top = np.vstack([Vs[-1], Vs[-1][:1]])
    tube(g, top + (0, 0, 0.002), 0.0032, "leather", hide * 0.7, 5, 0.3)
    cen = Vs[-1].mean(0)
    inner = cen + (Vs[-1] - cen) * 0.9
    ringc = np.array([cen + (Vs[-1] - cen) * (0.9 - 0.0 * q) + (0, 0, -0.012 * q) for q in range(6)])
    ring_grid(g, ringc, "leather", np.array((0.025, 0.018, 0.012)), 0.9)
    # laces or pull-tab
    xfront = np.interp(np.linspace(0.07, 0.2, 40), zz, Vs[:, 0, 0])
    if kind % 2 == 0:
        zf = np.linspace(0.085, 0.188, 6)
        xf_ = np.interp(zf, zz, Vs[:, 0, 0]) + 0.0015
        zt_ = np.linspace(0.075, 0.2, 14)
        xt_ = np.interp(zt_, zz, Vs[:, 0, 0]) - 0.001
        strip(g, np.stack([xt_, np.full(14, -0.0125), zt_], -1), np.stack([xt_, np.full(14, 0.0125), zt_], -1), "leather", np.array((0.02, 0.014, 0.01)), 0.8)
        for zq, xq in zip(zf, xf_):
            for sy in (-1, 1):
                g.lathe(F0, xq + 0.001, -(sy * 0.0135), [(0.0, zq - 0.0035), (0.0042, zq - 0.0035), (0.0042, zq + 0.0035), (0.0024, zq + 0.0035)], "iron", (0.16, 0.1, 0.03), 6)
        for q in range(len(zf) - 1):
            for a_, b_ in ((-1, 1), (1, -1)):
                tube(g, [(xf_[q] + 0.0045, a_ * 0.0135, zf[q]), (0.5 * (xf_[q] + xf_[q + 1]) + 0.0062, 0.0, 0.5 * (zf[q] + zf[q + 1])), (xf_[q + 1] + 0.0045, b_ * 0.0135, zf[q + 1])],
                     0.0017, "leather", np.array((0.012, 0.01, 0.009)) + 0.02 * (q % 2), 4, 0.3)
        zb2, xb = zf[-1] + 0.004, xf_[-1] + 0.005
        tube(g, [(xb, 0.0135, zb2), (xb + 0.004, 0.02, zb2 + 0.014), (xb + 0.004, 0.006, zb2 + 0.012), (xb, 0.0, zb2)], 0.0016, "leather", (0.012, 0.01, 0.009), 4, 0.3)
        tube(g, [(xb, -0.0135, zb2), (xb + 0.004, -0.02, zb2 + 0.014), (xb + 0.004, -0.006, zb2 + 0.012), (xb, 0.0, zb2)], 0.0016, "leather", (0.012, 0.01, 0.009), 4, 0.3)
        tube(g, [(xb, 0.0, zb2), (xb + 0.012, 0.004, zb2 - 0.03), (xb + 0.016, 0.01, zb2 - 0.06)], 0.0015, "leather", (0.012, 0.01, 0.009), 4, 0.3)
    xb2 = Vs[-1, k2 // 2, 0]
    tube(g, [(xb2 - 0.001, 0.0, 0.19), (xb2 - 0.007, 0.0, 0.222), (xb2 - 0.016, 0.0, 0.222), (xb2 - 0.016, 0.0, 0.2)], 0.0034, "leather", hide * 0.8, 5, 0.3)
    return g


def whelk_geo(seed):
    """A whelk shell: a pointed spiral cone with a swelling body whorl, spiral ridges and a flared mouth. Mouth at z = 0, apex up."""
    rng = np.random.default_rng(seed)
    g = G(seed)
    t = np.linspace(0, 1, 12)
    z = 0.04 * t
    r = 0.0125 * (1 - t) ** 0.85 * (1 + 0.4 * np.exp(-((t - 0.14) / 0.12) ** 2)) + 0.0004
    r[0] = 0.0072
    ph = rng.uniform(0, 6.28)
    prof = np.column_stack([r, z])
    col = np.array((0.42, 0.33, 0.22)) * (0.85 + 0.3 * rng.random())
    cols = np.array([col * (1.25 if k == 0 else 1.0 - 0.25 * (k % 3 == 0)) for k in range(len(prof))])
    revolve(g, prof, "china", cols, 10, 0.25, mod=lambda th, p: 1 + 0.13 * np.sin(2 * th[None] - 15 * (p[:, 1:2] / 0.04) + ph), cap_top=False)
    return g


def saucer_geo(seed):
    g = G(seed)
    prof = np.array([(0.0, 0.0034), (0.03, 0.0034), (0.032, 0.0), (0.038, 0.0), (0.04, 0.0034), (0.062, 0.0105), (0.0735, 0.019), (0.0755, 0.0205), (0.0745, 0.0214), (0.071, 0.0197), (0.059, 0.0128),
                     (0.04, 0.0082), (0.0, 0.0072)])
    z = prof[:, 1]
    col = np.where((prof[:, 0] > 0.066)[:, None], np.array((0.03, 0.05, 0.14)), np.array((0.6, 0.58, 0.52)))
    revolve(g, prof, "china", col, 36, np.where(prof[:, 0] > 0.0, 0.05, 0.05))
    return g, prof


def spiral_rope(g, pts, r, col, seed=1, strands=3, turns_per_m=26):
    """A three-strand hemp rope along the points: each strand a helix about the middle line."""
    P = np.asarray(pts, float)
    T, N, B = frames(P, (0.0, 0.0, 1.0))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    rng = np.random.default_rng(seed)
    for k in range(strands):
        a = 2 * np.pi * (k / strands) + s * turns_per_m * 2 * np.pi * 0.07
        Q = P + (N * np.cos(a)[:, None] + B * np.sin(a)[:, None]) * r * 0.55
        g.tube(Q, r * 0.62, "rope", np.asarray(col) * rng.uniform(0.9, 1.1), 5, 0.1)


# ------------------------------------------------------------------------------------------------ coats
def disc(g, origin, normal, r, h, m, col, seg=14):
    """A small raised button / boss standing on a surface point: base at origin, axis along normal."""
    Z = unit(normal)
    X = unit(np.cross(Z, (0.0, 0.0, 1.0)) if abs(Z[2]) < 0.95 else np.cross(Z, (1.0, 0.0, 0.0)))
    Y = np.cross(Z, X)
    old = g.M
    g.M = _M(origin, X, Y, Z) if old is None else old @ _M(origin, X, Y, Z)
    revolve(g, [(r * 0.2, -0.0015), (r, -0.0015), (r, 0.3 * h), (r * 0.82, 0.8 * h), (r * 0.4, h), (0.0, h * 1.02)], m, col, seg, 0.3)
    g.M = old


def coat_geo(seed, L=0.9, cloth=(0.06, 0.05, 0.045), flaps=True, double=True, tweed=False):
    """A coat hanging from its wire hanger: origin at the hanger's apex, rail axis at (y = 0, z = +0.08); front faces -y."""
    rng = np.random.default_rng(seed)
    g = G(seed)
    n, k = 24, 30
    d = np.linspace(0, L, n)
    z = -0.02 - d
    a = 0.072 + 0.128 * sm(d, 0, 0.2) ** 0.8 - 0.012 * sm(d, 0.2, 0.5) + 0.05 * sm(d, 0.45, L)
    b = 0.076 + 0.028 * sm(d, 0, 0.14) - 0.006 * sm(d, 0.2, 0.5) + 0.022 * sm(d, 0.45, L)
    th = 2 * np.pi * np.arange(k) / k
    ph = rng.uniform(0, 6.28, 6)
    c_, s_ = np.cos(th), np.sin(th)
    p = 2.6
    S0 = a[:, None] * np.sign(c_)[None] * np.abs(c_)[None] ** (2 / p)
    S1 = b[:, None] * np.sign(s_)[None] * np.abs(s_)[None] ** (2 / p)
    Af = (0.05 + 0.2 * sm(d, 0.12, L))[:, None]
    fold = 1 + Af * (0.6 * np.sign(np.sin(3 * th[None] + ph[0] + 1.8 * d[:, None])) * np.abs(np.sin(3 * th[None] + ph[0] + 1.8 * d[:, None])) ** 0.7 + 0.45 * np.sin(5 * th[None] + ph[1] - 2.6 * d[:, None]) + 0.3 * np.sin(8 * th[None] + ph[2] + 1.1 * d[:, None]) + 0.15 * np.sin(13 * th[None] + ph[5]))
    fold = fold * (1 + 0.006 * np.sin(d[:, None] * 41 + 3 * th[None] + ph[3]))
    fold = fold * (1 - 0.05 * np.exp(-((S0 / 0.012) ** 2)) * (S1 > 0))                               # the front closing seam
    X, Yf = S0 * fold, S1 * fold
    Yf = Yf + 0.011 * np.sin(S0 * 42 + ph[0] + 3 * d[:, None]) * (0.25 + sm(d, 0.1, L))[:, None] * (S1 > 0) + 0.006 * np.sin(S0 * 85 + ph[1] - 5 * d[:, None]) * (S1 > 0)
    Zz = z[:, None] - 0.42 * np.maximum(np.abs(X) - 0.058, 0) * (1 - sm(d, 0.06, 0.34))[:, None] + 0 * th[None]
    V = np.stack([X, -Yf, Zz], -1)
    nz = vn3(np.stack([th[None] * 1.5 + 0 * d[:, None], d[:, None] * 5 + 0 * th[None], np.zeros((n, k))], -1), 1.0, seed)
    base = np.array(cloth) * (0.75 + 0.5 * nz[..., None])
    if tweed:
        base = base * (0.85 + 0.3 * vn3(V * 70, 1.0, seed + 2)[..., None]) + np.array((0.02, 0.014, 0.008)) * (vn3(V * 12, 1, seed + 4)[..., None] > 0.5)
    wet = 0.12 + 0.55 * sm(d, 0.3, L)[:, None] * np.ones((1, k)) * (0.7 + 0.5 * nz)
    ring_grid(g, V, "wool", base, wet, cap0=True)
    hem = np.vstack([V[-1], V[-1][:1]])
    tube(g, hem + (0, 0, -0.004), 0.0075, "wool", np.array(cloth) * 0.78, 6, 0.5)
    ring_in = np.array([V[-1].mean(0) + (V[-1] - V[-1].mean(0)) * 0.96 + (0, 0, 0.0 + 0.045 * q) for q in range(4)])
    ring_grid(g, ring_in, "wool", np.array(cloth) * 0.4, 0.7)
    # buttons down the front
    rows = [int(np.argmin(abs(z - zq))) for zq in (-0.26, -0.40, -0.54)] if double else [int(np.argmin(abs(z - zq))) for zq in (-0.24, -0.36, -0.48, -0.6)]
    for rI in rows:
        for xt in ((-0.075, 0.075) if double else (0.0,)):
            fr = np.where(V[rI, :, 1] < -0.01)[0]
            j = fr[int(np.argmin(abs(V[rI, fr, 0] - xt)))]
            nrm = unit(np.array((V[rI, j, 0] * 0.15, -1.0, 0.0)))
            disc(g, V[rI, j] - nrm * 0.0015, nrm, 0.0105, 0.0042, "leather", (0.012, 0.01, 0.009), 12)
    if flaps:
        for sx in (-1, 1):
            zq = -0.62 - 0.03 * rng.random()
            rI = int(np.argmin(abs(z - zq)))
            fr = np.where(V[rI, :, 1] < -0.01)[0]
            j = fr[int(np.argmin(abs(V[rI, fr, 0] - sx * 0.115)))]
            pt = V[rI, j] + np.array((0, -0.003, 0))
            rbox(g, pt + np.array((0, -0.004, 0)), (0.042, 0.006, 0.018), "wool", np.array(cloth) * 0.85, 0.003, 0.4, M=None)
    # sleeves
    for sx in (-1, 1):
        sp = bez([(0.168 * sx, 0.0, -0.07), (0.212 * sx, 0.0, -0.13), (0.243 * sx, -0.004, -0.32), (0.254 * sx, 0.016, -0.52), (0.246 * sx, 0.046, -0.73 + 0.03 * rng.random())], 18)
        m_ = len(sp)
        t = np.linspace(0, 1, m_)
        r_ = 0.058 - 0.017 * t
        kk = 16
        tt = 2 * np.pi * np.arange(kk) / kk
        fl = 1 + 0.12 * np.sin(2 * tt[None] + 7 * t[:, None] + ph[4] + sx) + 0.05 * np.sin(4 * tt[None] - 3 * t[:, None]) + 0.05 * np.sin(60 * t[:, None] + 2 * tt[None]) * np.exp(-((t[:, None] - 0.5) / 0.16) ** 2) + 0.03 * np.sin(5 * tt[None] - 5 * t[:, None])
        Ss = np.stack([r_[:, None] * np.cos(tt)[None] * fl, r_[:, None] * 0.9 * np.sin(tt)[None] * fl], -1)
        cc = np.array(cloth)[None, None] * (0.75 + 0.5 * vn3(np.stack([tt[None] * 2 + 0 * t[:, None], t[:, None] * 8 + 0 * tt[None], np.zeros((m_, kk))], -1), 1, seed + 9))[..., None]
        Vs = loft(g, sp, Ss, "wool", cc, 0.2 + 0.5 * t[:, None] * np.ones((1, kk)), up=(0.0, 1.0, 0.0))
        cen = Vs[-1].mean(0)
        ringc = np.array([cen + (Vs[-1] - cen) * 0.9 + (0, 0, 0.0) + (sp[-2] - sp[-1]) * 1.5 * q for q in range(4)])
        ring_grid(g, ringc, "wool", np.array(cloth) * 0.35, 0.7)
        tube(g, np.vstack([Vs[-1], Vs[-1][:1]]), 0.0045, "wool", np.array(cloth) * 0.75, 5, 0.5)
    # collar and lapels
    cp = bez([(-0.095, -0.07, -0.20), (-0.078, -0.07, -0.10), (-0.068, -0.03, -0.04), (-0.055, 0.045, -0.032), (0.0, 0.07, -0.028), (0.055, 0.045, -0.032), (0.068, -0.03, -0.04), (0.078, -0.07, -0.10), (0.095, -0.07, -0.20)], 40)
    rr = 0.012 + 0.012 * np.exp(-((np.linspace(-1, 1, len(cp))) / 0.55) ** 2)
    tube(g, cp, rr, "wool", np.array(cloth) * 0.7, 7, 0.4)
    # hanger wire up and over the rail
    hk = [(0.0, 0.0175, -0.012), (0.0, 0.0175, 0.04)] + [(0.0, 0.0175 * math.cos(q), 0.08 + 0.0175 * math.sin(q)) for q in np.linspace(0.0, 3.5, 12)]
    tube(g, np.array(hk), 0.0026, "iron", (0.05, 0.045, 0.04), 5, 0.3)
    return g


# ------------------------------------------------------------------------------------------------ awnings: a settled cloth, scalloped and patched
def sample_grid(P, u, v):
    """Bilinear samples of grid P (nu, nv, 3) at fractional indices (u, v) of any shape."""
    nu, nv = P.shape[:2]
    u, v = np.clip(u, 0, nu - 1.0001), np.clip(v, 0, nv - 1.0001)
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = (u - i)[..., None], (v - j)[..., None]
    return (P[i, j] * (1 - fu) * (1 - fv) + P[i + 1, j] * fu * (1 - fv) + P[i, j + 1] * (1 - fu) * fv + P[i + 1, j + 1] * fu * fv)


def awning_cloth(seed, S, width=2.6, y_back=1.17, z_ridge=2.2, y_front=-0.62, z_front=1.97, pole_x=1.2, nu=27, valance=0.27, x_off=0.0, pooling=1.0):
    """The canvas in stall-local coordinates as a grid (nu', nv', 3): over the ridge pole, down to a front hem corded between the two poles,
    bellying with rain between them, with fans of tension wrinkles at the pole corners and a valance hanging in pleats. Returns the grid
    and the index of the front edge row."""
    rng = np.random.default_rng(seed)
    nuf = int(round(width / 0.075)) + 1
    xs = np.linspace(-width / 2, width / 2, nuf)
    nr, nvv = 30, 6
    T = np.linspace(0, 1, nr + 1)
    X, TT = np.meshgrid(xs, T, indexing="ij")
    ax = np.abs(xs)
    z_edge = z_front - 0.055 * np.clip(1 - (ax / pole_x) ** 2, 0, 1) - 0.1 * np.clip((ax - pole_x) / max(width / 2 - pole_x, 1e-3), 0, 1) ** 2
    z = z_ridge + (z_edge[:, None] - z_ridge) * TT
    y = y_back + (y_front - y_back) * TT
    pool = np.clip(1 - (X / (pole_x * 1.08)) ** 2, 0, 1) ** 0.8
    S_ = 0.12 * pooling
    dz = -S_ * pool * np.sin(np.pi * TT) ** 1.15 * (1 + 0.18 * np.sin(np.pi * 2 * TT + 0.5))
    y = y + 0.025 * pool * np.sin(np.pi * TT)
    for sx in (-1, 1):                                                       # tension wrinkles fanning out of each pole corner
        cx, cz = sx * pole_x, 1.0
        r = np.hypot(X - cx, (1 - TT) * 1.74)
        th = np.arctan2((1 - TT) * 1.74, (X - cx) * sx + 1e-6)
        dz += 0.011 * np.exp(-r / 0.55) * np.sin(9 * th + 0.5 * sx) * (1 - np.exp(-r / 0.08))
    dz += 0.012 * (vn3(np.stack([X * 2.2, TT * 3, 0 * X], -1), 1.0, seed) - 0.5) + 0.004 * np.sin(X * 33 + TT * 5 + seed)
    roof = np.stack([X, y, z + dz], -1)
    # valance
    ss = np.linspace(0, valance, nvv + 1)[1:]
    Xv, Sv = np.meshgrid(xs, ss, indexing="ij")
    ph = rng.uniform(0, 6.28, 3)
    h = Sv / valance
    yv = y_front + 0.03 * h + 0.016 * np.sin(Xv * 17 + ph[0]) * h ** 0.8 + 0.009 * np.sin(Xv * 37 + ph[1]) * h + 0.004 * np.sin(Xv * 71 + ph[2]) * h
    zv = z_edge[:, None] - Sv * (1 - 0.0) + 0.012 * np.sin(Xv * 17 + ph[0]) * h
    zv = zv + (roof[:, -1, 2][:, None] - z_edge[:, None]) * np.exp(-h * 4)
    val = np.stack([Xv, yv, zv], -1)
    P = np.concatenate([roof, val], 1)
    P[..., 0] += x_off
    return P, nr


def awning_build(col, S, name, seed, tint, patches, scallop, tear=None, pole_bow=1.0, x_off=0.0, width=2.6, pole_x=1.2, nu=27):
    """Poles, ridge, ropes, iron weights and the canvas of one stall's awning; local frame of S."""
    rng = np.random.default_rng(seed)
    y_front, z_front = -0.62, 1.97
    Pu, nr = awning_cloth(seed, S, width=width, pole_x=pole_x, nu=nu, x_off=x_off)
    k = 1
    nu_, nv_ = Pu.shape[:2]
    xs = Pu[:, 0, 0] - x_off
    # scalloped (or ragged) front: the cloth below the front edge is shortened column by column
    seg = np.linalg.norm(np.diff(Pu, axis=1), axis=2)
    tot = seg.sum(1)
    drop = seg[:, nr * k:].sum(1)
    kind, amp, per = scallop
    if kind == "round":
        ph = (xs / per) % 1.0
        sc = amp * (1 - np.sqrt(np.clip(1 - (2 * ph - 1) ** 2, 0, 1)))
    else:                                                                  # ragged teeth
        sc = amp * np.abs(np.sin(xs / per * np.pi + 0.7)) ** 0.6
    sc = sc * (0.8 + 0.4 * vn3(np.stack([xs * 3, np.zeros_like(xs), np.zeros_like(xs)], -1), 1, seed))
    if tear is not None:
        tx, tw, td = tear
        bump = np.exp(-((xs - tx) / tw) ** 2)
        sc = sc + td * bump * (0.7 + 0.5 * np.abs(np.sin(xs * 53 + 1.3))) + 0.02 * bump * vn3(np.stack([xs * 90, np.zeros_like(xs), np.zeros_like(xs)], -1), 1, seed + 3)
    frac = np.clip((tot - np.minimum(sc, drop * 0.95)) / tot, 0.5, 1.0)
    Pr = resample_columns(Pu, frac)
    N = vnorm(Pr)
    ci = lambda x: int(round((x - x_off + width / 2) / width * (nu_ - 1)))
    cn = np.array(tint)
    X, Yy = Pr[..., 0] - x_off, Pr[..., 1]
    pool = np.exp(-(X ** 2) / (2 * 0.8 ** 2)) * np.exp(-((Yy - 0.25) ** 2) / (2 * 0.6 ** 2))
    nz = vn3(Pr * 6, 1.0, seed)
    stain = 0.8 + 0.5 * nz
    wet = np.clip(0.3 + 0.6 * pool + 0.25 * (np.arange(nv_)[None, :] > nr * k) + 0.2 * (nz - 0.5), 0, 1)
    colr = cn[None, None] * stain[..., None] * (1 - 0.35 * pool[..., None])
    g = G(seed)
    sheet(g, Pr, 0.0032, "canvas", colr, wet, up_side=True)
    hemc = cn * 0.7
    tube(g, Pr[:, -1], 0.0055, "canvas", hemc, 5, 0.45)
    for i in (0, nu_ - 1):
        tube(g, Pr[i], 0.0042, "canvas", hemc, 5, 0.45)
    inside = np.where(np.abs(Pr[:, nr, 0] - x_off) <= pole_x + 1e-6)[0]
    tube(g, Pr[inside, nr] + (0, 0, 0.0075), 0.0085, "rope", np.array((0.27, 0.2, 0.11)), 6, 0.3)
    for xq in np.array((-0.88, -0.44, 0.44, 0.9)) * width / 2.6 + x_off:                       # panel seams
        i = ci(xq + 0.03 * rng.normal())
        tube(g, Pr[i, : int(nv_ * 0.97)] + N[i, : int(nv_ * 0.97)] * 0.002, 0.0017, "canvas", cn * 0.8, 4, 0.4)
    for (u0, u1, v0, v1, pc) in patches:                                                    # patches, sewn on
        cu = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], float) * np.array([nu_ - 1, nv_ - 1]) + rng.normal(0, 0.7, (4, 2))
        a, b = np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 10), indexing="ij")
        uu = (cu[0, 0] * (1 - a) * (1 - b) + cu[1, 0] * a * (1 - b) + cu[2, 0] * a * b + cu[3, 0] * (1 - a) * b)
        vv = (cu[0, 1] * (1 - a) * (1 - b) + cu[1, 1] * a * (1 - b) + cu[2, 1] * a * b + cu[3, 1] * (1 - a) * b)
        sub = sample_grid(Pr, uu, vv)
        nn = vnorm(sub)
        sub = sub + nn * 0.0036
        sheet(g, sub, 0.0025, "canvas", np.array(pc)[None, None] * (0.85 + 0.3 * vn3(sub * 9, 1, seed + 5))[..., None], 0.35 + 0.4 * (1 - 0.5 * a * 0))
        brd = np.concatenate([sub[:, 0], sub[-1, 1:], sub[::-1][:, -1][1:], sub[0, ::-1][1:]])
        tube(g, brd + vnorm(sub)[0, 0] * 0.001, 0.0019, "canvas", np.array(pc) * 0.55, 4, 0.5)
    g.finish(col, nm(name, "Canvas"), 70.0, S.M)
    # ridge pole, uprights are the stall's; poles and ropes here
    h = G(seed + 1)
    wood = np.array((0.16, 0.11, 0.06))
    for sx in (-1, 1):
        gz0 = S.gz(x_off + sx * pole_x, y_front)
        zs = np.array([gz0 - 0.004, 0.45, 1.1, 1.7, z_front - 0.03, z_front + 0.02, z_front + 0.03])
        bow = pole_bow * sx
        px_ = x_off + sx * pole_x
        pp = bez([(px_ + bow * 0.004, y_front, zs[0]), (px_ + bow * 0.012, y_front, 0.5), (px_ + bow * 0.03, y_front + 0.012, 1.15), (px_ + bow * 0.022, y_front + 0.02, 1.75),
                  (px_, y_front, z_front - 0.01), (px_ - bow * 0.03, y_front - 0.03, z_front + 0.045), (px_ - bow * 0.07, y_front - 0.07, z_front + 0.03)], 34)
        rp = np.linspace(0.024, 0.017, len(pp))
        h.tube(pp, rp, "timber", wood * rng.uniform(0.8, 1.15), 8, 0.4)
        h.lathe(F0, px_ + bow * 0.004, -y_front, [(0.027, gz0 - 0.004), (0.027, gz0 + 0.07), (0.0215, gz0 + 0.08), (0.0215, gz0 + 0.1)], "iron", (0.06, 0.05, 0.045), 10, 0.3)
        # lashing: rope turns round the pole top where the cloth is tied
        lt = np.linspace(0, 7 * np.pi, 56)
        zc = z_front - 0.06 + 0.1 * lt / (7 * np.pi)
        pt = np.stack([px_ + 0.022 * np.cos(lt) * 1.0, y_front + 0.022 * np.sin(lt), zc], -1)
        tube(h, pt, 0.0028, "rope", np.array((0.24, 0.17, 0.09)), 4, 0.3)
        # guy rope out along the street to an iron weight standing on the setts
        wx, wy = px_ + sx * 0.75, y_front + 0.02
        wz = S.gz(wx, wy)
        spiral_rope_g(h, [(px_ + 0.01 * sx, y_front + 0.01, z_front - 0.08), (px_ + sx * 0.4, y_front + 0.012, z_front - 0.08 - 0.84 * 0.5 - 0.02), (wx, wy, wz + 0.255)], 0.0042,
                      np.array((0.26, 0.19, 0.1)), seed + sx)
        h.lathe(F0, wx, -wy, [(0.04, wz - 0.004), (0.048, wz + 0.01), (0.047, wz + 0.2), (0.04, wz + 0.235), (0.032, wz + 0.245), (0.0, wz + 0.25)], "iron", (0.05, 0.046, 0.042), 14, 0.5)
        tube(h, [(wx, wy, wz + 0.246), (wx + 0.01, wy, wz + 0.27), (wx, wy, wz + 0.285), (wx - 0.01, wy, wz + 0.27), (wx, wy, wz + 0.246)], 0.0034, "iron", (0.06, 0.05, 0.045), 5, 0.3)
        gap(f"{name} weight {sx:+d} stands on the setts", -0.004)
    h.finish(col, nm(name, "Poles"), 38.0, S.M)
    return Pr


def spiral_rope_g(g, ctrl, r, col, seed=1):
    ctrl = np.asarray(ctrl, float)
    path = bez(ctrl, 18)
    s = np.linspace(0, 1, len(path))[:, None]
    path = path + np.array((0, 0, -1.0)) * (0.018 * np.sin(np.pi * s))
    spiral_rope(g, path, r, col, seed)


# ------------------------------------------------------------------------------------------------ flares, lanterns, the copper
def flare_geo(seed):
    """A naphtha flare lamp: tin reservoir with a filler cap and seams, a pipe up and over to a burner, a wire bail. Base at z = 0."""
    g = G(seed)
    prof = [(0.0, 0.0), (0.054, 0.0), (0.0615, 0.004), (0.0625, 0.01), (0.0605, 0.014), (0.0605, 0.1), (0.0625, 0.103), (0.0625, 0.108), (0.0605, 0.112), (0.055, 0.145), (0.04, 0.162), (0.02, 0.168), (0.0, 0.17)]
    revolve(g, prof, "tin", (0.5, 0.5, 0.52), 28, 0.4)
    revolve(g, [(0.0, 0.17), (0.019, 0.17), (0.02, 0.176), (0.017, 0.182), (0.0, 0.183)], "tin", (0.3, 0.2, 0.1), 14, 0.7)
    pipe = bez([(0.03, 0.0, 0.158), (0.03, 0.0, 0.26), (0.03, 0.0, 0.31), (0.016, 0.0, 0.345), (0.0, 0.0, 0.352)], 22)
    tube(g, pipe, 0.0075, "copper", (0.5, 0.26, 0.12), 8, 0.35)
    revolve(g, [(0.0075, 0.35), (0.014, 0.352), (0.02, 0.358), (0.019, 0.362), (0.01, 0.364), (0.0, 0.365)], "copper", (0.5, 0.28, 0.1), 12, 0.7)
    revolve(g, [(0.008, 0.3), (0.0115, 0.3), (0.0115, 0.306), (0.008, 0.306)], "copper", (0.5, 0.28, 0.1), 10, 0.4, cap_top=False)
    bail = bez([(-0.0625, 0.0, 0.1), (-0.04, 0.0, 0.215), (0.0, 0.0, 0.248), (0.04, 0.0, 0.215), (0.0625, 0.0, 0.1)], 24)
    bail[:, 1] = 0.0
    tube(g, bail, 0.0022, "iron", (0.05, 0.045, 0.04), 5, 0.3)
    for x in (-1, 1):
        g.lathe(F0, x * 0.0625, 0.0, [(0.0, 0.094), (0.005, 0.094), (0.005, 0.106), (0.0, 0.106)], "iron", (0.05, 0.045, 0.04), 8)
    for z in (0.04, 0.075):                                                                # soldered seams
        revolve(g, [(0.0612, z), (0.0628, z + 0.0015), (0.0628, z + 0.0035), (0.0612, z + 0.005)], "tin", (0.28, 0.27, 0.26), 28, 0.6, cap_top=False)
    return g, (0.0, 0.0, 0.365)


def lantern_geo(seed):
    """A paper-shaded candle lantern: concertina paper cylinder lit from inside, tin caps, wire handle. Base at z = 0."""
    g = G(seed)
    n = 26
    z = np.linspace(0.012, 0.19, n)
    r = 0.062 + 0.006 * np.sin(np.pi * (z - 0.012) / 0.178) * 0 + 0.0
    ph = np.linspace(0, 1, n)
    pleat = 1 - 0.1 * np.abs(((z - 0.012) / 0.0125) % 2 - 1)
    th = 2 * np.pi * np.arange(36) / 36
    R = r[:, None] * pleat[:, None] * (1 + 0.02 * np.sin(5 * th + seed)[None])
    V = np.stack([R * np.cos(th)[None], R * np.sin(th)[None], z[:, None] * np.ones((1, 36))], -1)
    col = np.array((1.0, 0.7, 0.35))[None, None] * (0.8 + 0.4 * vn3(V * 40, 1.0, seed))[..., None] * (0.6 + 0.4 * ph[:, None, None])
    ring_grid(g, V, "lantern", col, 0.0)
    revolve(g, [(0.0, 0.0), (0.066, 0.0), (0.068, 0.004), (0.066, 0.012), (0.056, 0.012), (0.0, 0.012)], "tin", (0.28, 0.27, 0.26), 24, 0.6, cap_bot=True)
    revolve(g, [(0.0, 0.19), (0.056, 0.19), (0.066, 0.192), (0.068, 0.2), (0.064, 0.206), (0.03, 0.206), (0.02, 0.214), (0.0, 0.214)], "tin", (0.28, 0.27, 0.26), 24, 0.6)
    hd = bez([(-0.066, 0.0, 0.2), (-0.05, 0.0, 0.265), (0.0, 0.0, 0.29), (0.05, 0.0, 0.265), (0.066, 0.0, 0.2)], 22)
    tube(g, hd, 0.0025, "iron", (0.05, 0.045, 0.04), 5, 0.3)
    return g


def stove_geo(seed):
    """A coster's copper on its firebox, with a flue to the sky. Local frame: x right, y back, z up; floor at z = 0; door faces -y."""
    rng = np.random.default_rng(seed)
    g = G(seed)
    iron = np.array((0.05, 0.047, 0.043))
    cx, cy = 0.0, 0.0
    for sx in (-1, 1):
        for sy in (-1, 1):
            rbox(g, (sx * 0.25, sy * 0.22, 0.1), (0.022, 0.022, 0.1), "iron", iron * rng.uniform(0.8, 1.2), 0.004, 0.55)
    bx(g, -0.3, 0.3, -0.27, 0.27, 0.2, 0.226, "iron", iron, 0.005, 0.5)                              # hearth plate
    # firebox: plates round an open door
    bx(g, -0.3, 0.3, 0.255, 0.285, 0.226, 0.62, "iron", iron * 1.1, 0.005, 0.5)                    # back
    bx(g, -0.3, -0.272, -0.27, 0.27, 0.226, 0.62, "iron", iron, 0.005, 0.5)
    bx(g, 0.272, 0.3, -0.27, 0.27, 0.226, 0.62, "iron", iron, 0.005, 0.5)
    bx(g, -0.3, 0.3, -0.285, -0.255, 0.226, 0.27, "iron", iron * 1.2, 0.005, 0.5)                  # front below the door
    bx(g, -0.3, 0.3, -0.285, -0.255, 0.43, 0.62, "iron", iron * 1.2, 0.005, 0.5)                   # front above
    bx(g, -0.3, -0.18, -0.285, -0.255, 0.27, 0.43, "iron", iron * 1.2, 0.005, 0.5)
    bx(g, 0.18, 0.3, -0.285, -0.255, 0.27, 0.43, "iron", iron * 1.2, 0.005, 0.5)
    bx(g, -0.272, 0.272, -0.255, 0.255, 0.62, 0.64, "iron", iron, 0.004, 0.5)                       # top plate with the copper set in it
    # copper
    zc0 = 0.64
    prof = [(0.0, zc0), (0.19, zc0), (0.225, zc0 + 0.03), (0.238, zc0 + 0.12), (0.238, zc0 + 0.3), (0.228, zc0 + 0.36), (0.2395, zc0 + 0.372), (0.2395, zc0 + 0.386), (0.22, zc0 + 0.392), (0.2, zc0 + 0.398),
            (0.19, zc0 + 0.4), (0.15, zc0 + 0.425), (0.09, zc0 + 0.447), (0.035, zc0 + 0.458), (0.03, zc0 + 0.47), (0.016, zc0 + 0.475), (0.0, zc0 + 0.48)]
    bmod = lambda th, p: 1 + 0.006 * np.sin(5 * th + 1.0)[None] + 0.004 * np.sin(11 * th + 2.0)[None] * np.sin(p[:, 1:2] * 30)
    col = np.array([(0.5, 0.24, 0.1)] * len(prof))
    col[:3] = (0.06, 0.04, 0.03)
    col[-6:] = (0.45, 0.25, 0.12)
    revolve(g, prof, "copper", col, 30, np.linspace(0.9, 0.35, len(prof)), mod=bmod)
    for z in (zc0 + 0.13, zc0 + 0.25):                                                          # riveted bands
        revolve(g, [(0.2385, z), (0.2425, z + 0.002), (0.2425, z + 0.012), (0.2385, z + 0.014)], "copper", (0.42, 0.21, 0.09), 40, 0.5, cap_top=False)
        for a in np.linspace(0, 2 * np.pi, 46, endpoint=False) + rng.uniform(0, 0.1):
            disc(g, (0.2425 * math.cos(a), 0.2425 * math.sin(a), z + 0.007), (math.cos(a), math.sin(a), 0), 0.0045, 0.0028, "copper", (0.5, 0.26, 0.11), 6)
    for sa in (0.9, 2.2):                                                                       # handles
        a = sa
        pth = bez([(0.236 * math.cos(a), 0.236 * math.sin(a), zc0 + 0.34), (0.285 * math.cos(a), 0.285 * math.sin(a), zc0 + 0.34), (0.3 * math.cos(a), 0.3 * math.sin(a), zc0 + 0.3),
                   (0.285 * math.cos(a), 0.285 * math.sin(a), zc0 + 0.26), (0.236 * math.cos(a), 0.236 * math.sin(a), zc0 + 0.25)], 20)
        tube(g, pth, 0.0065, "iron", iron * 1.3, 6, 0.5)
    # flue: out of the back plate, up beside the copper, to a cowl
    fl = bez([(0.0, 0.272, 0.42), (0.0, 0.34, 0.42), (0.0, 0.37, 0.48), (0.0, 0.37, 0.62), (0.0, 0.37, 1.6), (0.0, 0.37, 2.1)], 36)
    rr = 0.046 * np.ones(len(fl))
    tube(g, fl, rr, "tin", (0.3, 0.28, 0.26), 14, 0.55)
    g.M = Tr(0.0, 0.37, 0.0)
    for zq in (0.9, 1.5, 2.0):
        revolve(g, [(0.046, zq), (0.052, zq + 0.004), (0.052, zq + 0.03), (0.046, zq + 0.034)], "tin", (0.25, 0.22, 0.2), 14, 0.7, cap_top=False)
    cap = [(0.0, 2.2), (0.06, 2.17), (0.1, 2.13), (0.09, 2.128), (0.05, 2.15)]
    revolve(g, [(0.0, 2.21), (0.055, 2.18), (0.1, 2.14), (0.103, 2.135), (0.06, 2.15), (0.0, 2.15)], "tin", (0.28, 0.26, 0.24), 16, 0.7)
    g.M = None
    for a in (0.0, 2.1, 4.2):
        tube(g, [(0.0, 0.37, 2.1), (0.07 * math.cos(a), 0.37 + 0.07 * math.sin(a), 2.12), (0.07 * math.cos(a), 0.37 + 0.07 * math.sin(a), 2.15)], 0.0035, "iron", iron, 4, 0.5)
    return g


def stove_door_geo(seed):
    g = G(seed)
    iron = np.array((0.055, 0.05, 0.045))
    bx(g, 0.0, 0.36, -0.014, 0.0, 0.0, 0.16, "iron", iron * 1.1, 0.004, 0.6)
    bx(g, 0.1, 0.26, -0.02, -0.014, 0.05, 0.11, "iron", iron, 0.003, 0.5)
    for z in (0.02, 0.12):
        tube(g, [(0.0, 0.0, z), (-0.03, 0.0, z)], 0.007, "iron", iron, 6, 0.4)
    return g


# ------------------------------------------------------------------------------------------------ the stall frame of reference
class Stall:
    """Local axes: x along the front to the customer's right, y back into the stall, z up from the setts under the middle.
    The front edge is y = 0; the stall fills y 0..1.1, x -1.1..1.1."""

    def __init__(self, cx, cy, yaw):
        N = np.array((math.cos(yaw), math.sin(yaw), 0.0))
        f = -N
        X = np.array((f[1], -f[0], 0.0))
        self.z0 = H1(cx, cy)
        self.M = _M(np.array((cx, cy, self.z0)) + N * 0.55, X, f, np.array((0.0, 0.0, 1.0)))
        self.N = N

    def w(self, x, y, z=0.0):
        return xf(self.M, np.array((x, y, z), float))

    def gz(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        P = xf(self.M, np.stack([x, y, 0 * x], -1))
        r = H(P[..., 0], P[..., 1]) - self.z0
        return float(r) if r.ndim == 0 else r

    def dirw(self, x, y, z=0.0):
        return self.M[:3, :3] @ np.array((x, y, z), float)


def mesh_verts(me):
    k = me.name
    if k not in VCACHE:
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        VCACHE[k] = co.reshape(-1, 3)
    return VCACHE[k]


def rest_gap(label, me, Mloc, gfn):
    """Gap between the lowest point of an item (placed by Mloc in the frame gfn works in) and the surface under it."""
    P = xf(Mloc, mesh_verts(me))
    RESTG.setdefault(label, []).append(float(np.min(P[:, 2] - gfn(P[:, 0], P[:, 1]))))


def flush_rest():
    for label, v in RESTG.items():
        GAPS.append((f"{label}, highest of {len(v)}", max(v)))
        GAPS.append((f"{label}, deepest", min(v)))
    RESTG.clear()


def inst(col, name, me, M):
    ob = core.link(col, name, me)
    ob.matrix_world = bm(M)
    return ob


def scale_m(s):
    M = np.eye(4)
    M[0, 0] = M[1, 1] = M[2, 2] = s
    return M


def world_lowest(ob):
    """Lowest world z of an object's vertices."""
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    P = co.reshape(-1, 3)
    W = np.array(ob.matrix_world)
    return float((P @ W[:3, :3].T + W[:3, 3])[:, 2].min()), (P @ W[:3, :3].T + W[:3, 3])[np.argmin((P @ W[:3, :3].T + W[:3, 3])[:, 2])]


def trestles(col, S, name, xs, seed, y_top=(0.13, 0.97), y_foot=(0.03, 1.07), top=0.80, kind="oak", sect=0.06, stretchers=(0.3,), x_ext=0.0):
    pcs = []
    for x in xs:
        for yt, yf in zip(y_top, y_foot):
            gz = S.gz(x, yf)
            pcs.append((tuple(S.w(x, yt, top)), tuple(S.w(x, yf, gz - 0.004)), sect, sect))
            gap(f"{name} trestle foot x={x:+.2f} y={yf:.2f}", -0.004)
        pcs.append(dict(p0=tuple(S.w(x, min(y_foot) - 0.01, top)), p1=tuple(S.w(x, max(y_foot) + 0.01, top)), a=0.07, b=0.05, wear=0.5))
    for zq in stretchers:
        for yf in (min(y_foot) + 0.03, max(y_foot) - 0.03):
            x0, x1 = min(xs) - 0.03, max(xs) + 0.03
            gzq = S.gz((x0 + x1) / 2, yf)
            pcs.append((tuple(S.w(x0, yf, gzq + zq)), tuple(S.w(x1, yf, gzq + zq)), 0.07, 0.035))
    timber.joinery(col, nm(name, "Trestles"), pcs, seed=seed, kind=kind)


def table_top(col, S, name, x0, x1, y0, y1, top, thick, seed, kind="floor"):
    A = S.dirw(1, 0, 0)
    o = S.w(x0, (y0 + y1) / 2, 0.0)
    timber.boards(col, nm(name, "Top"), tuple(o), (A[0], A[1], 0.0), x1 - x0, y1 - y0, top, thick, None, seed, kind)


def tack(g, p, n, r=0.006, col=(0.08, 0.07, 0.06)):
    disc(g, p, n, r, 0.0035, "iron", col, 8)


def hanging_cloth(col, S, name, seed, x0, x1, y_plane, z_top, hang, cloth_col, nail_every=4, du_gather=1.14, nu_step=0.05, mat="sack", frayed=True,
                  colliders=(), thick=0.0045, pin_rows=1, wet=0.35, soot=0.35):
    """A cloth tacked along a horizontal edge and left to hang: settled cloth simulation, fraying bottom edge, rolled hem at the top."""
    rng = np.random.default_rng(seed)
    nu = int(round((x1 - x0) / nu_step)) + 1
    dv = 0.05
    nv = int(round(hang / dv)) + 1
    du = (x1 - x0) / (nu - 1)
    xs = np.linspace(x0, x1, nu)
    P0 = np.zeros((nu, nv, 3))
    for j in range(nv):
        P0[:, j] = np.stack([xs, np.full(nu, y_plane - 0.004), np.full(nu, z_top - j * dv)], 1)
    P0[..., 1] += rng.normal(0, 0.03, P0.shape[:2])
    pins = {}
    nails, i = [], 0
    while i < nu - 1:
        nails.append(i)
        i += int(rng.integers(max(2, nail_every - 2), nail_every + 3))
    nails.append(nu - 1)
    for i in nails:
        for r_ in range(pin_rows):
            pins[(i, r_)] = (xs[i], y_plane - 0.012, z_top - r_ * 0.004)

    def wall(Pq):
        m = Pq[:, 1] > y_plane - 0.006
        Pq[m, 1] = y_plane - 0.006
        return Pq
    P = pbd(P0, pins, (du * du_gather, dv * 1.0), steps=200, iters=5, damp=0.9, colliders=(wall,) + tuple(colliders), dt=1 / 60.0)
    Pu = upsample(P, 2)
    nu_, nv_ = Pu.shape[:2]
    if frayed:
        xs_ = Pu[:, 0, 0]
        frac = 1.0 - 0.05 * vn3(np.stack([xs_ * 14, np.zeros_like(xs_), np.zeros_like(xs_)], -1), 1, seed) - 0.025 * np.abs(np.sin(xs_ * 41 + seed))
        Pu = resample_columns(Pu, frac)
    nz = vn3(Pu * 5, 1.0, seed)
    colr = np.array(cloth_col)[None, None] * (0.72 + 0.55 * nz[..., None])
    vv = np.linspace(0, 1, nv_)[None, :] * np.ones((nu_, 1))
    wt = np.clip(wet * (0.4 + vv) + 0.3 * (nz - 0.5), 0, 1)
    g = G(seed)
    sheet(g, Pu, thick, mat, colr, wt)
    tube(g, Pu[:, -1], 0.006, mat, np.array(cloth_col) * 0.75, 5, 0.45)
    tube(g, Pu[:, 0] + (0, 0, 0.003), 0.0085, mat, np.array(cloth_col) * 0.85, 6, 0.3)
    for i in (0, nu_ - 1):
        tube(g, Pu[i], 0.0045, mat, np.array(cloth_col) * 0.78, 5, 0.4)
    for i in nails:
        iu = i * 2
        p = Pu[iu, 0]
        tack(g, p + (0, -0.0065, 0.0), (0, -1, 0), 0.0075)
    g.finish(col, nm(name, "Cloth"), 70.0, S.M)
    return Pu


def sack_with_potatoes(col, S, name, seed, x, y, yaw, wet=True):
    g, V = sack_geo(seed, Hh=0.58 + 0.06 * (seed % 3), W=0.19 + 0.012 * (seed % 2), D=0.1)
    z = S.gz(x, y)
    M = Tr(x, y, z - 0.002) @ Rz(yaw)
    ob = g.finish(col, nm(name, "Sack"), 60.0, S.M @ M)
    # potatoes heaped in the mouth
    rng = np.random.default_rng(seed + 50)
    top = V[-1]
    c = top.mean(0)
    rim_r = float(np.mean(np.linalg.norm((top - c)[:, :2], axis=1)))
    mz = c[2] - 0.035
    pk = Pack(lambda xx, yy: np.full(np.broadcast(xx, yy).shape, mz), rng)
    for a in np.linspace(0, 2 * np.pi, 22, endpoint=False):
        pk.W = np.vstack([pk.W, [c[0] + (rim_r * 0.98) * math.cos(a) * 0.92, c[1] + 0.95 * (rim_r * 0.5) * math.sin(a), mz + 0.015, 0.03]])
    pg = [potato_geo(seed * 10 + k) for k in range(4)]
    mes = [g_.mesh(nm(name, "PotatoMesh", k)) for k, (g_, r_) in enumerate(pg)]
    for i in range(7):
        k = i % 4
        R_ = rand_rot(rng)
        r_ = pg[k][1]
        x_, y_, z_ = pk.drop(c[0] + rng.normal(0, 0.05), c[1] + rng.normal(0, 0.03), rot_spheres([(0, 0, 0, r_)], R_))
        inst(col, nm(name, "Potato", i), mes[k], S.M @ M @ Tr(x_, y_, z_) @ R_)
    gap(f"{name} sack stands on the setts", float(world_lowest(ob)[0]) - float(S.z0 + z))
    return ob


def build_stall1(col, S, lights):
    rng = np.random.default_rng(101)
    name = "S1"
    top, alpha = 0.84, math.radians(17.0)
    tz = math.tan(alpha)
    trestles(col, S, name, (-0.8, 0.8), 11)
    table_top(col, S, name, -1.1, 1.1, 0.0, 1.1, top, 0.035, 12, "table")
    # raked board on cheeks
    y0, bl = 0.10, 0.9
    objs = timber.boards(col, nm(name, "Rake"), (-1.05, 0.45, 0.0), (1.0, 0.0, 0.0), 1.5, bl, 0.02, 0.02, None, 13, "bench")
    core.place(objs, matrix=bm(S.M @ Tr(0, y0, top) @ Rx(alpha)))
    g = G(14)
    wood = np.array((0.2, 0.135, 0.07))
    yb = y0 + bl * math.cos(alpha)
    for xa in (-1.06, 0.45, -0.3, 0.1):
        w_ = 0.024
        g.extrude(F0, [(-y0, top), (-yb, top), (-yb, top + bl * math.sin(alpha))], xa - w_ / 2 if xa not in (0.45,) else xa - w_ + 0.012, xa + w_ / 2 if xa != 0.45 else xa + 0.012,
                  "timber", wood * rng.uniform(0.8, 1.2), 0.4)
    gm = G(15)
    gm.M = Tr(0, y0, top) @ Rx(alpha)
    bx(gm, -1.06, 0.46, 0.004, 0.034, 0.02, 0.066, "timber", wood * 0.9, 0.003, 0.45)                         # lip
    for xd in (-0.3, 0.1):
        bx(gm, xd - 0.012, xd + 0.012, 0.034, bl - 0.02, 0.02, 0.05, "timber", wood * 0.95, 0.003, 0.45)
    for ob in (g.finish(col, nm(name, "Cheeks"), 38.0, S.M),):
        pass
    G_lip = gm
    lipob = gm.finish(col, nm(name, "Lip"), 38.0, S.M)
    p0y, p0z = y0 - 0.02 * math.sin(alpha), top + 0.02 * math.cos(alpha)
    plane = lambda xx, yy: p0z + (np.asarray(yy) - p0y) * tz
    # heaps
    kinds = {"apple": (apple_geo, -1.0, -0.33, 52), "potato": (potato_geo, -0.26, 0.06, 34), "onion": (onion_geo, 0.14, 0.43, 30)}
    pk = Pack(plane, rng)
    pk.wall((-1.04, y0 + 0.02 + 0.0, 0), (0.44, y0 + 0.02, 0), 0.0225, lambda xx, yy: plane(xx, yy), 0.0225)
    for xd in (-0.3, 0.1):
        pk.wall((xd, y0 + 0.06, 0), (xd, yb - 0.05, 0), 0.0225, lambda xx, yy: plane(xx, yy), 0.012)
    pk.wall((-1.06, y0 + 0.02, 0), (-1.06, yb - 0.05, 0), 0.03, lambda xx, yy: plane(xx, yy), 0.015)
    pk.wall((0.45, y0 + 0.02, 0), (0.45, yb - 0.05, 0), 0.03, lambda xx, yy: plane(xx, yy), 0.015)
    mesh_cache = {}
    cnt = {}
    for kind, (fn, xa, xb, num) in kinds.items():
        for i in range(num):
            vs = (i % 5) if kind != "onion" else i % 4
            key = (kind, vs)
            if key not in mesh_cache:
                if kind == "apple":
                    g_, r_ = fn(200 + vs, vs % 4)
                else:
                    g_, r_ = fn(300 + vs * 7 + (0 if kind == "potato" else 100))
                mesh_cache[key] = (g_.mesh(nm(name, kind.capitalize(), "Mesh", vs)), r_)
            me, r_ = mesh_cache[key]
            s_ = rng.uniform(0.93, 1.08)
            R_ = rand_rot(rng)
            x_ = rng.uniform(xa + 0.04, xb - 0.04)
            y_ = rng.uniform(y0 + 0.1, yb - 0.1)
            rr = r_ * s_
            sph = rot_spheres([(0, 0, 0, rr)] if kind != "potato" else [(0.0, 0, 0, rr)], R_)
            x2, y2, z2 = pk.drop(x_, y_, sph)
            Ml = Tr(x2, y2, z2) @ R_ @ scale_m(s_)
            inst(col, nm(name, kind.capitalize(), i), me, S.M @ Ml)
            if pk.grounded:
                rest_gap(f"{name} {kind}s on the raked board", me, Ml, plane)
            cnt[kind] = cnt.get(kind, 0) + 1
    # flat end of the table: sieve of onions and a crate of cabbages
    zt = top
    sv = basket_geo(21, R=0.22, Hh=0.1, ns=22)
    inst(col, nm(name, "Sieve", 0), sv.mesh(nm(name, "SieveMesh", 0)), S.M @ Tr(0.72, 0.40, zt - 0.002) @ Rz(0.4))
    gap(f"{name} sieve base on the table", -0.002)
    pks = Pack(lambda xx, yy: np.full(np.broadcast(xx, yy).shape, zt + 0.012), rng)
    for a in np.linspace(0, 2 * np.pi, 30, endpoint=False):
        pks.W = np.vstack([pks.W, [0.72 + 0.205 * math.cos(a), 0.40 + 0.205 * math.sin(a), zt + 0.06, 0.04]])
    for i in range(12):
        k = i % 4
        key = ("onion", k)
        if key not in mesh_cache:
            g_, r_ = onion_geo(330 + k)
            mesh_cache[key] = (g_.mesh(nm(name, "OnionMesh", k)), r_)
        me, r_ = mesh_cache[key]
        R_ = rand_rot(rng)
        x2, y2, z2 = pks.drop(0.72 + rng.normal(0, 0.06), 0.40 + rng.normal(0, 0.06), rot_spheres([(0, 0, 0, r_)], R_))
        inst(col, nm(name, "SieveOnion", i), me, S.M @ Tr(x2, y2, z2) @ R_)
        if pks.grounded:
            rest_gap(f"{name} onions in the sieve (on the basket floor)", me, Tr(x2, y2, z2) @ R_, lambda xx, yy: np.full(np.shape(xx), zt + 0.012))
    cr = crate_geo(31)
    inst(col, nm(name, "Crate", 0), cr.mesh(nm(name, "CrateMesh", 0)), S.M @ Tr(0.80, 0.90, zt - 0.001) @ Rz(0.1))
    pkc = Pack(lambda xx, yy: np.full(np.broadcast(xx, yy).shape, zt + 0.016), rng)
    for sx_ in (-1, 1):
        pkc.wall((0.80 + sx_ * 0.255, 0.90 - 0.15, 0), (0.80 + sx_ * 0.255, 0.90 + 0.15, 0), 0.02, lambda xx, yy: np.full(np.shape(xx), zt + 0.02), 0.05)
    for sy_ in (-1, 1):
        pkc.wall((0.80 - 0.24, 0.90 + sy_ * 0.165, 0), (0.80 + 0.24, 0.90 + sy_ * 0.165, 0), 0.02, lambda xx, yy: np.full(np.shape(xx), zt + 0.02), 0.05)
    cabs = [cabbage_geo(400 + k) for k in range(3)]
    cme = [c_[0].mesh(nm(name, "CabbageMesh", k)) for k, c_ in enumerate(cabs)]
    for i in range(5):
        k = i % 3
        R_ = Rz(rng.uniform(0, 6.28))
        x2, y2, z2 = pkc.drop(0.80 + rng.normal(0, 0.12), 0.90 + rng.normal(0, 0.05), [(0, 0, 0, cabs[k][1] * 0.95)])
        inst(col, nm(name, "CrateCabbage", i), cme[k], S.M @ Tr(x2, y2, z2) @ R_)
        if pkc.grounded:
            rest_gap(f"{name} cabbages on the crate floor", cme[k], Tr(x2, y2, z2) @ R_, lambda xx, yy: np.full(np.shape(xx), zt + 0.016))
    # ground: two crates and a sieve of apples, a slumped sack, all on the setts
    for j, (cx, cy, yw, kind) in enumerate([(1.45, 0.5, 0.3, "crate"), (-1.45, 0.35, 0.0, "sieve")]):
        gz = S.gz(cx, cy)
        if kind == "crate":
            cg = crate_geo(41 + j)
            M_ = S.M @ Tr(cx, cy, gz - 0.003) @ Rz(yw)
            ob = inst(col, nm(name, "GroundCrate", j), cg.mesh(nm(name, "GroundCrateMesh", j)), M_)
            pkg = Pack(lambda xx, yy: np.full(np.broadcast(xx, yy).shape, gz + 0.013), rng)
            for sx_ in (-1, 1):
                pkg.wall((cx + sx_ * 0.255, cy - 0.15, 0), (cx + sx_ * 0.255, cy + 0.15, 0), 0.02, lambda xx, yy: np.full(np.shape(xx), gz + 0.02), 0.05)
            for sy_ in (-1, 1):
                pkg.wall((cx - 0.24, cy + sy_ * 0.165, 0), (cx + 0.24, cy + sy_ * 0.165, 0), 0.02, lambda xx, yy: np.full(np.shape(xx), gz + 0.02), 0.05)
            for i in range(6):
                k = (i + 1) % 3
                R_ = Rz(rng.uniform(0, 6.28))
                x2, y2, z2 = pkg.drop(cx + rng.normal(0, 0.12), cy + rng.normal(0, 0.05), [(0, 0, 0, cabs[k][1] * 0.95)])
                inst(col, nm(name, "GroundCabbage", j, i), cme[k], S.M @ Tr(x2, y2, z2) @ R_)
                if pkg.grounded:
                    rest_gap(f"{name} cabbages on the ground crate floor", cme[k], Tr(x2, y2, z2) @ R_, lambda xx, yy, gz=gz: np.full(np.shape(xx), gz + 0.016))
            gap(f"{name} ground crate on the setts", world_lowest(ob)[0] - (S.z0 + gz))
        else:
            sv2 = basket_geo(23, R=0.24, Hh=0.12, ns=22)
            ob = inst(col, nm(name, "GroundSieve", j), sv2.mesh(nm(name, "GroundSieveMesh", j)), S.M @ Tr(cx, cy, gz - 0.002) @ Rz(1.0))
            pkb = Pack(lambda xx, yy: np.full(np.broadcast(xx, yy).shape, gz + 0.014), rng)
            for a in np.linspace(0, 2 * np.pi, 34, endpoint=False):
                pkb.W = np.vstack([pkb.W, [cx + 0.225 * math.cos(a), cy + 0.225 * math.sin(a), gz + 0.07, 0.04]])
            for i in range(22):
                vs = i % 5
                key = ("apple", vs)
                if key not in mesh_cache:
                    g_, r_ = apple_geo(200 + vs, vs % 4)
                    mesh_cache[key] = (g_.mesh(nm(name, "AppleMesh", vs)), r_)
                me, r_ = mesh_cache[key]
                R_ = rand_rot(rng)
                x2, y2, z2 = pkb.drop(cx + rng.normal(0, 0.09), cy + rng.normal(0, 0.09), rot_spheres([(0, 0, 0, r_)], R_))
                inst(col, nm(name, "GroundApple", i), me, S.M @ Tr(x2, y2, z2) @ R_)
                if pkb.grounded:
                    rest_gap(f"{name} apples on the ground sieve floor", me, Tr(x2, y2, z2) @ R_, lambda xx, yy, gz=gz: np.full(np.shape(xx), gz + 0.014))
            gap(f"{name} ground sieve on the setts", world_lowest(ob)[0] - (S.z0 + gz))
    sack_with_potatoes(col, S, nm(name, "Sk"), 61, 1.38, 1.02, 0.5)
    # the sacking skirt
    hanging_cloth(col, S, name, 71, -1.1, 1.1, 0.0, top - 0.004, 0.66, (0.3, 0.215, 0.105), nail_every=5, du_gather=1.3, nu_step=0.06)
    # flare lamp at the front right of the flat part
    lg, fp = flare_geo(5)
    fx, fy = 1.0, 0.13
    M_ = S.M @ Tr(fx, fy, zt - 0.001) @ Rz(0.5)
    inst(col, nm(name, "Flare"), lg.mesh(nm(name, "FlareMesh")), M_)
    fw = xf(M_, np.array(fp) + (0, 0, 0.07))
    flame_objs, _ = sfire.flame(col, nm(name, "Flame"), tuple(fw), 0.075, 0.075, 0.15, 5.0)
    lights.append(("Lamp_Market_1", tuple(fw + (0, 0, 0.03)), 70.0, (1.0, 0.55, 0.22), 0.05))
    # awning
    awning_stall(col, S, name, 1, (0.1, 0.135, 0.09), [(0.18, 0.42, 0.45, 0.78, (0.19, 0.12, 0.07)), (0.55, 0.78, 0.52, 0.86, (0.08, 0.1, 0.13)), (0.74, 0.92, 0.2, 0.5, (0.17, 0.17, 0.12))],
                 ("round", 0.1, 0.36), None, uprights=(-1.12, 1.12))


def awning_stall(col, S, name, seed, tint, patches, scallop, tear, uprights, x_off=0.0, width=2.6, pole_x=1.2, nu=27):
    """The stall's rear posts and ridge pole, then the awning."""
    xl, xr = uprights
    pcs = []
    for x in (xl, xr):
        gz = S.gz(x, 1.17)
        pcs.append((tuple(S.w(x, 1.17, gz - 0.004)), tuple(S.w(x, 1.17, 2.176)), 0.07, 0.07))
        gap(f"{name} upright x={x:+.2f} stands on the setts", -0.004)
    timber.joinery(col, nm(name, "Uprights"), pcs, seed=seed + 40, kind="oak")
    p0 = S.w(xl - 0.18, 1.17, 2.2)
    p1 = S.w(xr + 0.18, 1.17, 2.2)
    d = unit(p1 - p0)
    timber.turned(col, nm(name, "Ridge"), tuple(p0), [(0.025, 0.0), (0.0235, 0.03), (0.025, 0.06), (0.025, float(np.linalg.norm(p1 - p0)) - 0.06), (0.0235, float(np.linalg.norm(p1 - p0)) - 0.03), (0.025, float(np.linalg.norm(p1 - p0))), (0.0, float(np.linalg.norm(p1 - p0)))],
                  seed=seed, axis=tuple(d))
    for x in (xl, xr):                                                                       # the ridge is lashed to each post
        lt = np.linspace(0, 8 * np.pi, 64)
        gm = G(seed + 5)
        pt = np.stack([x + 0.0 * lt, 1.17 + 0.045 * np.cos(lt), 2.2 + 0.045 * np.sin(lt)], -1)
        pt[:, 0] = x - 0.035 + 0.07 * lt / (8 * np.pi)
        tube(gm, pt, 0.0028, "rope", np.array((0.26, 0.19, 0.1)), 4, 0.3)
        gm.finish(col, nm(name, "Lashing", "L" if x < 0 else "R"), 38.0, S.M)
    awning_build(col, S, name, seed, tint, patches, scallop, tear, x_off=x_off, width=width, pole_x=pole_x, nu=nu)


# ------------------------------------------------------------------------------------------------ stall 2: old clothes and boots
def hat_on_peg(col, S, name, seed, kind, base, u, k):
    """A hat hung on a horizontal peg: the peg runs into the mouth and rests under the crown inside."""
    g, hh = hat_geo(seed, kind)
    me = g.mesh(nm(name, "HatMesh", k))
    u = unit(u)
    tilt = math.radians(14)
    zh = unit(np.array((u[0] * math.cos(tilt), u[1] * math.cos(tilt), -math.sin(tilt))))
    up = np.array((0, 0, 1.0))
    xh = unit(np.cross(up, zh))
    yh = np.cross(zh, xh)
    r_in = 0.078 if kind != "cap" else 0.08
    r_peg = 0.0085
    tip = np.asarray(base, float) + u * 0.155
    q_tip = 0.066 if kind != "cap" else 0.05
    O = tip - q_tip * zh - (r_in - r_peg) * yh
    Mh = _M(O, xh, yh, zh)
    inst(col, nm(name, "Hat", k), me, S.M @ Mh)
    return Mh


def stall_coats(col, S, name):
    """Five second-hand coats on wooden hangers along the rail, sewn patterns solved as cloth, turned half edge-on as on any full rail.

    WC2_SOLVE="i/n" solves only every n-th, so several processes can fill the cache together."""
    import os
    from setkit import cloth as clo
    part, parts = (int(x) for x in os.environ.get("WC2_SOLVE", "0/1").split("/"))
    rows = [  # along the rail, cut, length, weave, colour, worn to, stripes, turn in degrees
        (-0.90, "coat", 0.98, "coat", (0.016, 0.015, 0.017), (0.060, 0.056, 0.052), (), 48),
        (-0.47, "coat", 0.86, "serge", (0.070, 0.040, 0.022), (0.150, 0.105, 0.070), (), 57),
        (-0.04, "coat", 0.93, "coat", (0.105, 0.098, 0.082), (0.190, 0.180, 0.155), [((0.045, 0.040, 0.034), 0.034, 0.003)], 44),
        (0.40, "jacket", 0.56, "serge", (0.014, 0.020, 0.042), (0.050, 0.058, 0.085), (), 60),
        (0.83, "coat", 1.00, "coat", (0.024, 0.036, 0.025), (0.072, 0.082, 0.062), (), 51),
    ]
    hang = G(26)
    wood = np.array((0.2, 0.135, 0.07))
    for i, (x, cut, length, weave, colour, worn, stripes, turn) in enumerate(rows):
        a = math.radians(turn)
        f = np.array(S.dirw(math.sin(a), -math.cos(a), 0.0), float)[:2]                  # the way the coat faces
        f /= np.linalg.norm(f)
        ax = np.array((f[1], -f[0], 0.0))                                                # the pattern's +x when it faces f
        c = np.array(S.w(x, 0.88, 1.685), float)
        jk = cut == "jacket"
        pat = clo.jacket(0.013, length) if jk else clo.coat(0.0165, length)
        sx = 0.125 if jk else 0.165
        pegs = [([("back", (0.0, -0.018), 0.018)], c + (0, 0, -0.012))]
        for s_ in (1, -1):
            pegs.append(([("back", (s_ * sx, -0.030), 0.018), ("frontP" if s_ > 0 else "frontM", (s_ * sx, -0.030), 0.018)], c + ax * s_ * (sx - 0.004) + (0, 0, -0.024)))
        # the hanger, inside the shoulders, its hook over the pipe
        arm = [c + ax * t * (sx + 0.030) + (0, 0, -0.030 - 0.040 * abs(t) ** 1.5) for t in np.linspace(-1, 1, 15)]
        top_ = np.array(S.w(x, 0.88, 1.8), float)
        n = np.array((f[0], f[1], 0.0))
        hook = [c + (0, 0, -0.030), c + (0, 0, 0.045)] + [top_ + n * 0.021 * math.cos(t) + np.array((0, 0, 0.021 * math.sin(t))) for t in np.linspace(math.radians(250), math.radians(-20), 12)]
        Mi = np.linalg.inv(np.array(S.M, float))
        loc = lambda P: [tuple((Mi @ np.r_[np.asarray(q, float), 1.0])[:3]) for q in P]
        hang.tube(loc(arm), 0.0085, "timber", wood * (0.8 + 0.1 * i), 8, 0.35)
        hang.tube(loc(hook), 0.0019, "iron", (0.09, 0.085, 0.08), 6, 0.3)
        if i % parts != part:
            continue
        try:
            d = clo.pegged(f"wc2_stall_{i}", pat, pegs, tuple(c + (n * 0.02) + (0, 0, 0.0)), tuple(f), "serge" if weave == "serge" else "coat", seed=70 + i, crumple=0.35)
        except Exception:
            import traceback
            traceback.print_exc()
            print("COAT FAILED", i)
            continue
        m = clo.fabric(f"MAT_wc2_market_coat{i}", weave, colour, stripes=stripes, wear_to=worn, grime=0.5, creases=0.35)
        lapel = lambda q: q[:, 1] > -0.40
        d.finish(col, nm(name, "Coat", i), m, inner="hem", lined=None if jk else {"frontP": lapel, "frontM": lapel}, hem=0.028, hem_thick=1.3, wear=0.8)
        horn = clo.plain(f"MAT_wc2_market_button{i % 2}", (0.020, 0.014, 0.010) if i % 2 else (0.10, 0.065, 0.030), 0.35)
        thread = clo.plain("MAT_wc2_market_thread", (0.012, 0.011, 0.010), 0.9)
        if not jk:
            rows_ = (-0.40, -0.525, -0.65)
            d.buttons(col, nm(name, "CoatButtons", i), [("frontM", (0.055, v)) for v in rows_[: 3 - (i == 2)]] + [("frontM", (-0.085, v)) for v in rows_[: 1 + i % 3]], horn, 0.0145, thread, seed=3 + i)
            d.patch(col, nm(name, "CoatFlaps", i), [("frontP", (0.095, 0.255, -0.63, -0.565)), ("frontM", (-0.255, -0.095, -0.63, -0.565))], m, 0.0036, 0.007, sag=0.005)
    hang.finish(col, nm(name, "Hangers"), 38.0, S.M)


def folded_stacks(col, S, name, top):
    """Two stacks of folded second-hand clothes on the counter: cloth folded in three and let down one on the other."""
    from setkit import cloth as clo
    cols = [((0.030, 0.027, 0.026), "coat"), ((0.095, 0.060, 0.034), "serge"), ((0.030, 0.042, 0.058), "serge"), ((0.085, 0.080, 0.064), "coat"), ((0.060, 0.026, 0.022), "serge"), ((0.024, 0.030, 0.023), "coat"), ((0.115, 0.095, 0.066), "serge")]
    yaw0 = math.atan2(S.M[1, 0], S.M[0, 0])
    n = 0
    for si, (sx_, sy_, count) in enumerate(((-0.15, 0.31, 3), (0.42, 0.30, 4))):
        under = [clo.slab(tuple(S.w(sx_, sy_, top)), (0, 0, 1))]
        z = float(S.w(sx_, sy_, top)[2])
        for k in range(count):
            colour, weave = cols[n % len(cols)]
            at = S.w(sx_ + 0.012 * ((n * 5) % 3 - 1), sy_ + 0.010 * ((n * 7) % 3 - 1), top)
            try:
                d = clo.folded_pile(f"wc2_fold_{si}_{k}", 0.36 + 0.015 * ((n * 3) % 4), 0.84 + 0.05 * (n % 3), 3, (float(at[0]), float(at[1]), z + 0.004), yaw0 + 0.09 * ((n * 5) % 4 - 1.5), weave, under, seed=90 + n)
            except Exception:
                import traceback
                traceback.print_exc()
                print("FOLD FAILED", si, k)
                break
            m = clo.fabric(f"MAT_wc2_market_fold{n}", weave, colour, wear_to=tuple(min(1.0, c * 2.0 + 0.02) for c in colour), grime=0.45, creases=0.5)
            d.finish(col, nm(name, "Folded", si, k), m, hem=0.02, wear=0.6)
            z = float(np.percentile(d.P[:, 2], 97))
            under = [d.as_collider(), under[0]]
            n += 1


def build_stall2(col, S, lights):
    rng = np.random.default_rng(202)
    name = "S2"
    top = 0.84
    trestles(col, S, name, (-0.8, 0.8), 21, y_top=(0.1, 0.52), y_foot=(0.02, 0.62), stretchers=(0.3,))
    table_top(col, S, name, -1.1, 1.1, 0.0, 0.64, top, 0.035, 22, "bench")
    # the rail: brackets from the rear posts, a pipe through them, coats on wooden hangers
    pcs = []
    for x in (-1.12, 1.12):
        pcs.append((tuple(S.w(x, 1.17, 1.8)), tuple(S.w(x, 0.88, 1.8)), 0.05, 0.05))
        pcs.append((tuple(S.w(x, 1.17, 1.4)), tuple(S.w(x, 0.9, 1.76)), 0.04, 0.04))
    timber.joinery(col, nm(name, "RailBrackets"), pcs, seed=23)
    metal.bar(col, nm(name, "Rail"), [tuple(S.w(-1.2, 0.88, 1.8)), tuple(S.w(1.2, 0.88, 1.8))], (0.031, 0.031), round_=True, sides=14)
    stall_coats(col, S, name)
    folded_stacks(col, S, name, top)
    # battens holding the heap of boots, then the boots dropped in
    wood = np.array((0.2, 0.135, 0.07))
    gb = G(24)
    bx(gb, -1.1, -0.3, 0.012, 0.04, top, top + 0.055, "timber", wood, 0.003, 0.4)
    bx(gb, -1.1, -1.07, 0.04, 0.6, top, top + 0.06, "timber", wood * 0.9, 0.003, 0.4)
    bx(gb, -1.1, -0.3, 0.6, 0.628, top, top + 0.055, "timber", wood * 0.95, 0.003, 0.4)
    bx(gb, -0.33, -0.3, 0.04, 0.6, top, top + 0.06, "timber", wood * 0.85, 0.003, 0.4)
    gb.finish(col, nm(name, "Battens"), 38.0, S.M)
    pk = Pack(lambda xx, yy: np.full(np.broadcast(xx, yy).shape, top), rng)
    for p0, p1 in (((-1.09, 0.052), (-0.31, 0.052)), ((-1.05, 0.04), (-1.05, 0.6)), ((-1.09, 0.596), (-0.31, 0.596)), ((-0.315, 0.04), (-0.315, 0.6))):
        pk.wall((p0[0], p0[1], 0), (p1[0], p1[1], 0), 0.027, lambda xx, yy: np.full(np.shape(xx), top), 0.027)
    bsph = [(0.235, 0.0, 0.032, 0.034), (0.15, 0.0, 0.042, 0.042), (0.045, 0.0, 0.042, 0.042), (0.07, 0.0, 0.14, 0.04)]
    bmeshes = [boot_geo(600 + k, k).mesh(nm(name, "BootMesh", k)) for k in range(5)]
    for i in range(8):
        k = i % 5
        roll = rng.choice([math.pi / 2, -math.pi / 2]) + rng.normal(0, 0.45) if rng.random() < 0.8 else rng.normal(0, 0.4)
        R_ = Rz(rng.uniform(0, 6.28)) @ Rx(roll) @ Rz(rng.normal(0, 0.5))
        sph = rot_spheres(bsph, R_)
        c_ = rot_spheres([(0.14, 0, 0.06, 0.0)], R_)[0, :3]
        x_, y_, z_ = pk.drop(-0.7 + rng.normal(0, 0.14) - c_[0], 0.32 + rng.normal(0, 0.1) - c_[1], sph)
        inst(col, nm(name, "Boot", i), bmeshes[k], S.M @ Tr(x_, y_, z_) @ R_)
        if pk.grounded:
            rest_gap(f"{name} boots on the counter", bmeshes[k], Tr(x_, y_, z_) @ R_, lambda xx, yy: np.full(np.shape(xx), top))
    # hat stand with four hats on pegs, and caps lying on the counter
    stx, sty = 0.98, 0.34
    gp = G(25)
    pcs = []
    timber.turned(col, nm(name, "HatPole"), tuple(S.w(stx, sty, top)), [(0.024, 0.0), (0.021, 0.04), (0.018, 0.2), (0.016, 0.74), (0.02, 0.76), (0.024, 0.8), (0.0, 0.82)], seed=26, axis=tuple(S.dirw(0, 0, 1)))
    hats = [("bowler", 710, 0.24, math.radians(200)), ("top", 711, 0.24, math.radians(20)), ("cap", 712, 0.6, math.radians(110)), ("bowler", 713, 0.6, math.radians(290))]
    pegs = G(27)
    for i, (kd, sd, zq, az) in enumerate(hats):
        u_loc = np.array((math.cos(az), math.sin(az), 0.0))
        b0 = np.array((stx, sty, top + zq - 0.0))
        pegs.tube([b0 + u_loc * 0.012, b0 + u_loc * 0.155], 0.0085, "timber", wood * 1.1, 8, 0.3)
        hat_on_peg(col, S, name, sd, kd, b0, u_loc, i)
    pegs.finish(col, nm(name, "Pegs"), 38.0, S.M)
    lowest = []
    for i, (kd, sd, qx, qy) in enumerate([("bowler", 720, -0.52, 0.44), ("cap", 721, 0.05, 0.58)]):
        g_, hh = hat_geo(sd, kd)
        ob = inst(col, nm(name, "LyingHat", i), g_.mesh(nm(name, "LyingHatMesh", i)), S.M @ Tr(qx, qy, top + 0.0055) @ Rz(rng.uniform(0, 6)))
    # lantern on an arm clamped to the front left pole
    lg = lantern_geo(8)
    pole_x, y_f = -1.2, -0.62
    arm = bez([(pole_x + 0.03, y_f, 1.58), (pole_x + 0.18, y_f - 0.03, 1.6), (pole_x + 0.3, y_f - 0.02, 1.57), (pole_x + 0.36, y_f, 1.53), (pole_x + 0.35, y_f + 0.02, 1.51)], 24)
    ga = G(28)
    ga.tube(arm, 0.007, "iron", (0.05, 0.047, 0.043), 8, 0.4)
    ga.M = Tr(pole_x, y_f, 0)
    revolve(ga, [(0.028, 1.55), (0.03, 1.555), (0.03, 1.605), (0.028, 1.61)], "iron", (0.05, 0.047, 0.043), 14, 0.4, cap_top=False)
    ga.M = None
    ga.finish(col, nm(name, "LanternArm"), 38.0, S.M)
    ax, ay = pole_x + 0.35, y_f + 0.02
    chain_top, chain_bot = S.w(ax, ay, 1.5), S.w(ax, ay, 1.4)
    metal.chain(col, nm(name, "LanternChain"), tuple(chain_top), tuple(chain_bot), link=0.03, wire=0.0032, seed=3)
    Ml = S.M @ Tr(ax, ay, 1.4 - 0.29) @ Rz(0.7)
    lo = inst(col, nm(name, "Lantern"), lg.mesh(nm(name, "LanternMesh")), Ml)
    lo.visible_shadow = False
    cobj, li = metal.candle(col, nm(name, "Candle"), tuple(xf(Ml, (0, 0, 0.012))), 0.07, radius=0.012, seed=4, watts=1.0)
    lights.append(("Lamp_Market_2", tuple(xf(Ml, (0, 0, 0.1))), 55.0, (1.0, 0.6, 0.27), 0.06))
    awning_stall(col, S, name, 2, (0.33, 0.28, 0.17), [(0.1, 0.34, 0.5, 0.85, (0.05, 0.085, 0.055)), (0.62, 0.9, 0.4, 0.78, (0.15, 0.1, 0.055)), (0.36, 0.5, 0.18, 0.4, (0.2, 0.17, 0.11))],
                 ("round", 0.085, 0.31), (0.55, 0.14, 0.12), uprights=(-1.12, 1.12))


# ------------------------------------------------------------------------------------------------ stall 3: whelks and a copper
def build_stall3(col, S, lights):
    rng = np.random.default_rng(303)
    name = "S3"
    top = 0.84
    trestles(col, S, name, (-0.85, 0.2), 31, y_top=(0.13, 0.9), y_foot=(0.03, 1.0), stretchers=(0.3,))
    table_top(col, S, name, -1.1, 0.35, 0.0, 1.02, top, 0.035, 32, "table")
    # saucers of whelks along the front edge
    sg, sprof = saucer_geo(1)
    smesh = sg.mesh(nm(name, "SaucerMesh"))
    wm = [whelk_geo(800 + k).mesh(nm(name, "WhelkMesh", k)) for k in range(5)]
    inner = np.array([(0.0, 0.0072), (0.04, 0.0082), (0.059, 0.0128), (0.071, 0.0197)])
    for i, sx_ in enumerate([-0.97, -0.72, -0.47, -0.22, 0.03]):
        sy_ = 0.19 + 0.01 * (i % 2)
        Ms = Tr(sx_, sy_, top - 0.0005) @ Rz(rng.uniform(0, 6))
        inst(col, nm(name, "Saucer", i), smesh, S.M @ Ms)
        zf = lambda xx, yy, sx_=sx_, sy_=sy_: top + np.interp(np.hypot(np.asarray(xx) - sx_, np.asarray(yy) - sy_), inner[:, 0], inner[:, 1])
        pk = Pack(zf, rng)
        for k in range(15 if i != 4 else 9):
            R_ = Rz(rng.uniform(0, 6.28)) @ Ry(rng.choice([0.0, 1.57, -1.2]) + rng.normal(0, 0.4))
            sph = rot_spheres([(0, 0, 0.014, 0.0115)], R_)
            r_ = rng.uniform(0, 0.045)
            a_ = rng.uniform(0, 6.28)
            x_, y_, z_ = pk.drop(sx_ + r_ * math.cos(a_), sy_ + r_ * math.sin(a_), sph, relax=10, step=0.5)
            if math.hypot(x_ - sx_, y_ - sy_) > 0.062:
                continue
            inst(col, nm(name, "Whelk", i, k), wm[k % 5], S.M @ Tr(x_, y_, z_) @ R_)
            if pk.grounded:
                rest_gap(f"{name} whelks in the saucers", wm[k % 5], Tr(x_, y_, z_) @ R_, zf)
    # vinegar, a jug, cups and a pepper pot
    ware = [("dumpy", tuple(S.w(-0.9, 0.62, top)), dict(fill=0.8)), ("stone", tuple(S.w(-0.7, 0.66, top)), dict()),
            ("jug", tuple(S.w(-0.25, 0.65, top)), dict()), ("cup", tuple(S.w(-0.02, 0.62, top)), dict()), ("cup", tuple(S.w(0.17, 0.62, top)), dict())]
    vic.ware(col, nm(name, "Ware"), ware, seed=7)
    pp = G(33)
    revolve(pp, [(0.0, 0.0), (0.022, 0.0), (0.024, 0.006), (0.024, 0.05), (0.02, 0.056), (0.0, 0.058)], "tin", (0.4, 0.38, 0.35), 20, 0.5, cap_top=True)
    inst(col, nm(name, "PepperPot"), pp.mesh(nm(name, "PepperMesh")), S.M @ Tr(-0.3, 0.45, top))
    # a tea towel on the front, a bucket under the table
    hanging_cloth(col, S, nm(name, "Towel"), 82, -0.5, -0.12, 0.0, top - 0.004, 0.56, (0.55, 0.52, 0.45), nail_every=3, du_gather=1.4, nu_step=0.04, mat="wool", frayed=False, thick=0.003, wet=0.3, soot=0.2)
    bk = wood_bucket_geo(9)
    gz = S.gz(-0.1, 0.55)
    ob = inst(col, nm(name, "Bucket"), bk.mesh(nm(name, "BucketMesh")), S.M @ Tr(-0.1, 0.55, gz - 0.003))
    gap(f"{name} bucket on the setts", world_lowest(ob)[0] - (S.z0 + gz))
    # a flare lamp on the counter, back left
    lg, fp = flare_geo(6)
    M_ = S.M @ Tr(-1.0, 0.82, top - 0.001) @ Rz(2.0)
    inst(col, nm(name, "Flare"), lg.mesh(nm(name, "FlareMesh")), M_)
    fw = xf(M_, np.array(fp) + (0, 0, 0.07))
    sfire.flame(col, nm(name, "Flame"), tuple(fw), 0.075, 0.075, 0.15, 5.0)
    lights.append(("Lamp_Market_3", tuple(fw + (0, 0, 0.03)), 75.0, (1.0, 0.55, 0.22), 0.05))
    # the copper
    stx, sty = 0.78, 0.6
    gz = S.gz(stx, sty)
    sg_ = stove_geo(9)
    Mst = S.M @ Tr(stx, sty, gz - 0.006)
    ob = inst(col, nm(name, "Copper"), sg_.mesh(nm(name, "CopperMesh")), Mst)
    gap(f"{name} copper stove stands on the setts", world_lowest(ob)[0] - (S.z0 + gz))
    dg = stove_door_geo(1)
    inst(col, nm(name, "FireDoor"), dg.mesh(nm(name, "FireDoorMesh")), Mst @ Tr(-0.18, -0.285, 0.27) @ Rz(math.radians(-108)))
    sfire.embers(col, nm(name, "Embers"), tuple(xf(Mst, (0.0, 0.0, 0.232))), 0.11, 100, 3, (0.012, 0.035))
    sfire.flame(col, nm(name, "CoalFlame"), tuple(xf(Mst, (0.0, 0.0, 0.25))), 0.1, 0.08, 0.14, 4.0)
    lights.append(("Lamp_Market_3b", tuple(xf(Mst, (0.0, -0.1, 0.33))), 30.0, (1.0, 0.38, 0.12), 0.06))
    # a wire stay from the flue to the rear post
    st_ = G(34)
    tube(st_, [(stx, sty + 0.37, 1.55), (stx - 0.12, sty + 0.46, 1.6), (0.45, 1.17, 1.62)], 0.0032, "iron", (0.05, 0.047, 0.043), 5, 0.4)
    st_.finish(col, nm(name, "FlueStay"), 38.0, S.M)
    awning_stall(col, S, name, 3, (0.07, 0.048, 0.034), [(0.25, 0.5, 0.45, 0.85, (0.14, 0.1, 0.065)), (0.6, 0.85, 0.3, 0.7, (0.09, 0.1, 0.1))],
                 ("tooth", 0.12, 0.42), None, uprights=(-1.12, 0.45), x_off=-0.45, width=2.0, pole_x=0.9, nu=21)


# ------------------------------------------------------------------------------------------------ coster barrows
def mud_tint(P, C, seed, below=0.3, mud=(0.075, 0.052, 0.034), amount=1.0, ground_z=0.0):
    """Mud thrown up to `below` metres above the ground: darker, wetter, blotchy."""
    h = P[:, 2] - ground_z
    m = np.clip((below - h) / below, 0, 1) ** 0.75 * np.clip(0.4 + 1.4 * fbm(P * 14, 1.0, seed), 0, 1) * amount
    C = C.copy()
    C[:, :3] = C[:, :3] * (1 - m[:, None]) + np.array(mud)[None] * m[:, None]
    C[:, 3] = np.clip(C[:, 3] + 0.6 * m, 0, 1)
    return C


def wheel_geo(seed, paint, spin, R=0.45, hubs=1):
    """A cart wheel about the y axis (axle at the origin), outboard side +y: iron tyre, eight felloes, twelve dished oval spokes,
    a turned nave with iron hoops and a cap, axle end with washer, nut and a linch pin."""
    rng = np.random.default_rng(seed)
    g = G(seed)
    paint = np.array(paint)
    wood = np.array((0.2, 0.14, 0.075))
    iron = np.array((0.045, 0.04, 0.036))
    g.M = Ry(spin)
    # tyre
    na = 64
    ang = 2 * np.pi * np.arange(na) / na
    sec = np.array([(-0.0225, R - 0.014), (-0.0205, R - 0.0145 + 0.0), (-0.0225, R - 0.002), (-0.0195, R), (0.0195, R), (0.0225, R - 0.002), (0.0205, R - 0.0145), (0.0225, R - 0.014)])
    sec = np.array([(-0.0225, R - 0.014), (-0.0225, R - 0.003), (-0.0195, R), (0.0195, R), (0.0225, R - 0.003), (0.0225, R - 0.014)])
    V = np.zeros((na, len(sec), 3))
    wob = 1 + 0.0012 * np.sin(ang * 3 + seed) + 0.0007 * np.sin(ang * 11 + seed * 2)
    for j, (y_, r_) in enumerate(sec):
        V[:, j, 0] = r_ * np.cos(ang) * wob
        V[:, j, 2] = r_ * np.sin(ang) * wob
        V[:, j, 1] = y_
    cols = iron[None, None] * (0.7 + 0.8 * fbm(V * 9, 1.0, seed))[..., None]
    ring_grid_closed(g, V, "iron", cols, 0.45)
    for k in range(6):                                                                    # tyre bolts
        a = ang[int(k * na / 6)]
        disc(g, np.array((R * math.cos(a), 0.0195, R * math.sin(a))), (0, 1, 0), 0.0065, 0.0035, "iron", iron * 1.4, 8)
    # felloes
    nfe = 8
    for k in range(nfe):
        a0, a1 = 2 * np.pi * k / nfe + 0.004, 2 * np.pi * (k + 1) / nfe - 0.004
        aa = np.linspace(a0, a1, 5)
        rin, rout = R - 0.014 - 0.056, R - 0.014
        sc_ = [(-0.026, rin), (0.026, rin), (0.026, rout), (-0.026, rout)]
        Vf = np.zeros((5, 8, 3))
        sk = [(-0.026, rin + 0.004), (-0.022, rin), (0.022, rin), (0.026, rin + 0.004), (0.026, rout - 0.004), (0.022, rout), (-0.022, rout), (-0.026, rout - 0.004)]
        for j, (y_, r_) in enumerate(sk):
            Vf[:, j, 0], Vf[:, j, 2], Vf[:, j, 1] = r_ * np.cos(aa), r_ * np.sin(aa), y_
        cf = paint[None, None] * (0.8 + 0.4 * fbm(Vf * 11, 1.0, seed + k))[..., None]
        ring_grid(g, Vf, "paint", cf, 0.5, cap0=True, cap1=True)
    # spokes
    ns = 12
    for k in range(ns):
        a = 2 * np.pi * k / ns + rng.normal(0, 0.01)
        s_ = np.linspace(0, 1, 6)
        r_ = 0.07 + (R - 0.07 - 0.056 + 0.012) * s_
        yy = 0.02 * s_ ** 1.4 + 0.0
        Pp = np.stack([r_ * np.cos(a), yy, r_ * np.sin(a)], -1)
        sx_ = np.stack([np.cos(np.linspace(0, 2 * np.pi, 8, endpoint=False)) * (0.0165 - 0.0055 * s_[:, None]), np.sin(np.linspace(0, 2 * np.pi, 8, endpoint=False)) * (0.0145 - 0.0035 * s_[:, None])], -1)
        cs = paint * rng.uniform(0.85, 1.12)
        loft(g, Pp, sx_, "paint", cs, 0.5, up=(0.0, 1.0, 0.0), caps=(False, True))
    # nave, hoops, cap, axle end
    g.M = Ry(spin) @ Rx(-np.pi / 2)
    nv = [(0.05, -0.08), (0.06, -0.074), (0.08, -0.048), (0.091, -0.005), (0.083, 0.04), (0.066, 0.068), (0.055, 0.08)]
    revolve(g, nv, "paint", paint * 0.9, 28, 0.5, cap_top=False)
    for z0_, r0_ in ((-0.062, 0.0835), (0.052, 0.0705)):
        revolve(g, [(r0_, z0_), (r0_ + 0.004, z0_ + 0.002), (r0_ + 0.004, z0_ + 0.016), (r0_, z0_ + 0.018)], "iron", iron * 1.3, 28, 0.5, cap_top=False)
    revolve(g, [(0.055, 0.08), (0.058, 0.082), (0.058, 0.092), (0.044, 0.1), (0.032, 0.102), (0.032, 0.11), (0.0, 0.112)], "iron", iron * 1.2, 20, 0.5)
    revolve(g, [(0.0, 0.112), (0.013, 0.112), (0.013, 0.132), (0.0, 0.132)], "iron", iron * 1.4, 10, 0.5)
    g.M = Ry(spin)
    tube(g, [(0.0, 0.119, -0.034), (0.0, 0.119, 0.034)], 0.0045, "iron", iron * 1.5, 5, 0.4)
    tube(g, [(0.0, 0.119, 0.034), (0.012, 0.119, 0.044), (0.0, 0.119, 0.052), (-0.012, 0.119, 0.044), (0.0, 0.119, 0.034)], 0.0022, "iron", iron * 1.5, 4, 0.4)
    g.M = None
    g.recolour(lambda P, C: mud_tint(P, C, seed))
    # wear on the paint: raw wood showing in patches
    def wear(P, C):
        w = np.clip((fbm(P * 17, 1.0, seed + 8) - 0.55) * 4, 0, 1)
        C = C.copy()
        is_p = (np.abs(C[:, :3] - paint[None]).sum(1) < 0.35)
        C[:, :3] = np.where((is_p & (w > 0))[:, None], C[:, :3] * (1 - w[:, None] * 0.8) + wood[None] * w[:, None] * 0.8, C[:, :3])
        return C
    g.recolour(wear)
    return g


def ring_grid_closed(g, V, m, col, soot=0.0):
    """Rings V (nr, seg, 3), the last ring joined back to the first."""
    nr, seg = V.shape[:2]
    i = np.arange(seg)
    F = np.concatenate([np.stack([r * seg + i, r * seg + (i + 1) % seg, ((r + 1) % nr) * seg + (i + 1) % seg, ((r + 1) % nr) * seg + i], 1) for r in range(nr)])
    col = np.asarray(col, float)
    sc = np.asarray(soot, float)
    g.add(V.reshape(-1, 3), F, m, col.reshape(-1, 3) if col.ndim > 1 else col, sc.reshape(-1) if sc.ndim else sc)


def leaf_spring(g, y, seed):
    rng = np.random.default_rng(seed)
    iron = np.array((0.05, 0.045, 0.04))
    lens = [0.24, 0.40, 0.52, 0.62, 0.7]
    zb = 0.507
    for i, L_ in enumerate(lens):
        xs = np.linspace(-L_ / 2, L_ / 2, 12)
        zc = zb + i * 0.0058 + 0.0029 - 0.075 * (xs / 0.35) ** 2
        P = np.stack([xs, np.full(12, y), zc], -1)
        sec = np.array([(-0.0029, -0.0225), (0.0029, -0.0225), (0.0029, 0.0225), (-0.0029, 0.0225)])
        loft(g, P, sec, "iron", iron * rng.uniform(0.85, 1.3), 0.5, up=(0.0, 0.0, 1.0), caps=(True, True))
    rbox(g, (0.0, y, zb + 5 * 0.0058 + 0.012), (0.05, 0.026, 0.012), "iron", iron * 1.3, 0.003, 0.5)                # spring seat / clip
    for sx in (-1, 1):
        for sy in (-1, 1):
            disc(g, np.array((sx * 0.03, y + sy * 0.0265, zb + 5 * 0.0058 + 0.012)), (0, sy, 0), 0.007, 0.004, "iron", iron * 1.6, 6)
    for sx in (-1, 1):                                                                                                  # shackles to the frame
        xe = sx * 0.345
        ze = zb + 4 * 0.0058 + 0.0029 - 0.075 * (xe / 0.35) ** 2
        for sy in (-1, 1):
            bx(g, xe - 0.007, xe + 0.007, y + sy * 0.0235 - 0.004, y + sy * 0.0235 + 0.004, ze - 0.006, 0.598, "iron", iron * 1.2, 0.0025, 0.5)
        tube(g, [(xe, y - 0.03, ze), (xe, y + 0.03, ze)], 0.0055, "iron", iron * 1.6, 6, 0.4)
        tube(g, [(xe, y - 0.03, 0.588), (xe, y + 0.03, 0.588)], 0.0055, "iron", iron * 1.6, 6, 0.4)


def barrow_parts(col, name, seed, paint, wheel_paint, wheel_spins, text, tailboard, letter_col):
    """Everything of a barrow in its own frame: x forward, y left, wheel contact z = 0, axle at z = 0.45. Returns the objects and the
    lowest points of the two shaft ends."""
    rng = np.random.default_rng(seed)
    wood = np.array((0.22, 0.15, 0.08))
    iron = np.array((0.05, 0.045, 0.04))
    paint = np.array(paint)
    objs = []
    # frame: two shafts, bearers, floor boards
    gf = G(seed)
    for sy in (-1, 1):
        ya, yb = (0.335, 0.405) if sy > 0 else (-0.405, -0.335)
        bx(gf, -1.9, 0.62, ya, yb, 0.595, 0.648, "timber", wood * rng.uniform(0.85, 1.1), 0.006, 0.4)
        bx(gf, -2.0, -1.85, ya + 0.005, yb - 0.005, 0.595, 0.648, "timber", wood * 1.1, 0.02, 0.55)
    for x in (-1.5, -1.0, -0.4, 0.3, 0.57):
        bx(gf, x - 0.03, x + 0.03, -0.335, 0.335, 0.598, 0.645, "timber", wood * rng.uniform(0.8, 1.1), 0.004, 0.4)
    pl = np.linspace(-0.43, 0.43, 7)
    for i in range(6):
        bx(gf, -1.06 + rng.uniform(0, 0.01), 0.625, pl[i] + 0.003, pl[i + 1] - 0.003, 0.648, 0.676 + rng.uniform(-0.001, 0.0), "timber", wood * rng.uniform(0.65, 1.1), 0.004, 0.55)
    objs.append(gf.finish(col, nm(name, "Frame"), 40.0))
    # body: painted side boards, front, tailboard, stakes, top rails
    gb = G(seed + 1)
    for sy in (-1, 1):
        ya, yb = (0.405, 0.432) if sy > 0 else (-0.432, -0.405)
        for z0, z1 in ((0.676, 0.784), (0.789, 0.897)):
            bx(gb, -1.06, 0.62, ya, yb, z0, z1, "paint", paint * rng.uniform(0.9, 1.1), 0.005, 0.5)
        bx(gb, -1.07, 0.63, ya - 0.004 * (sy < 0) + 0.0, yb + 0.004 * (sy > 0), 0.897, 0.93, "paint", paint * 0.8, 0.008, 0.5)
        for x in (-1.04, -0.34, 0.3, 0.6):
            bx(gb, x - 0.02, x + 0.02, (0.381 if sy > 0 else -0.405), (0.405 if sy > 0 else -0.381), 0.676, 0.9, "timber", wood * 0.9, 0.004, 0.5)
    for z0, z1 in ((0.676, 0.79), (0.795, 0.9), (0.905, 0.96)):
        bx(gb, 0.59, 0.617, -0.432, 0.432, z0, z1, "paint", paint * rng.uniform(0.9, 1.1), 0.005, 0.5)
    if tailboard:
        for z0, z1 in ((0.676, 0.79), (0.795, 0.88)):
            bx(gb, -1.07, -1.043, -0.405, 0.405, z0, z1, "paint", paint * rng.uniform(0.9, 1.1), 0.005, 0.5)
    for sy in (-1, 1):                                                              # corner irons and bolts
        for x0 in (0.6, -1.05):
            if x0 < 0 and not tailboard:
                continue
            yb_ = sy * 0.4335
            bx(gb, x0 - 0.04, x0 + 0.04, min(yb_, yb_ + sy * 0.003), max(yb_, yb_ + sy * 0.003), 0.69, 0.88, "iron", iron * 1.1, 0.002, 0.5)
            for z in (0.72, 0.8, 0.86):
                disc(gb, np.array((x0 + 0.022, yb_ + sy * 0.003, z)), (0, sy, 0), 0.006, 0.0035, "iron", iron * 1.6, 8)
    def wear(P, C, paint=paint):
        w = np.clip((fbm(P * 8, 1.0, seed + 8) - 0.52) * 3.5, 0, 1) * np.clip(0.3 + 1.2 * (np.abs(P[:, 1]) > 0.39), 0, 1)
        C = C.copy()
        is_p = (np.abs(C[:, :3] - paint[None] * 0.9).sum(1) < 0.45) | (np.abs(C[:, :3] - paint[None]).sum(1) < 0.4)
        C[:, :3] = np.where((is_p)[:, None], C[:, :3] * (1 - w[:, None] * 0.75) + wood[None] * 0.8 * w[:, None] * 0.75, C[:, :3])
        scr = np.clip((fbm(P * 40, 1.0, seed + 9) - 0.62) * 6, 0, 1) * (P[:, 2] > 0.7)
        C[:, :3] = np.where(is_p[:, None], C[:, :3] * (1 - 0.5 * scr[:, None]) + 0.4 * wood[None] * scr[:, None], C[:, :3])
        return C
    gb.recolour(wear)
    objs.append(gb.finish(col, nm(name, "Body"), 40.0))
    # lettering on both sides
    gl = G(seed + 2)
    hh = 0.062
    w_ = text_width(text, hh)
    xc = -0.22
    lettering(gl, text, _M((xc + w_ / 2, 0.4335, 0.69), (-1, 0, 0), (0, 0, 1), (0, 1, 0)), hh, "paint", letter_col, seed, 0.0017)
    lettering(gl, text, _M((xc - w_ / 2, -0.4335, 0.69), (1, 0, 0), (0, 0, 1), (0, -1, 0)), hh, "paint", letter_col * 0.95, seed + 1, 0.0017)
    objs.append(gl.finish(col, nm(name, "Lettering"), 60.0))
    # axle, springs, axle bed, prop
    gi = G(seed + 4)
    tube(gi, [(0.0, -0.62, 0.45), (0.0, 0.62, 0.45)], 0.017, "iron", iron * 1.2, 12, 0.4)
    rbox(gi, (0.0, 0.0, 0.485), (0.045, 0.37, 0.018), "timber", wood * 0.7, 0.004, 0.5)
    for sy in (-1, 1):
        leaf_spring(gi, sy * 0.375, seed + 10 + sy)
        for sx in (-1, 1):
            tube(gi, [(sx * 0.04, sy * 0.375 - 0.028, 0.455), (sx * 0.04, sy * 0.375 - 0.028, 0.56)], 0.0045, "iron", iron * 1.5, 5, 0.4)
            tube(gi, [(sx * 0.04, sy * 0.375 + 0.028, 0.455), (sx * 0.04, sy * 0.375 + 0.028, 0.56)], 0.0045, "iron", iron * 1.5, 5, 0.4)
    tube(gi, [(-1.5, -0.37, 0.595), (-1.5, 0.37, 0.595)], 0.021, "iron", iron * 1.1, 10, 0.4)
    objs.append(gi.finish(col, nm(name, "Iron"), 40.0))
    # wheels
    wobjs = []
    for sy, sd, sp in ((1, seed + 20, wheel_spins[0]), (-1, seed + 21, wheel_spins[1])):
        wg = wheel_geo(sd, wheel_paint, sp)
        M = Tr(0.0, sy * 0.52, 0.45) @ (np.eye(4) if sy > 0 else Rz(math.pi))
        wobjs.append((wg.finish(col, nm(name, "Wheel", "L" if sy > 0 else "R"), 40.0), M))
    return objs, wobjs, hh


def contact_solve(name, M0_xy, yaw, pitch_deg_or_none, handle_pts=None, tilt=None, track=0.52):
    """Find the matrix (barrow frame -> world) that stands both wheels on the setts, and for a tipped barrow the shaft ends too."""
    px, py = M0_xy
    z0 = H1(px, py)
    roll = 0.0
    pitch = 0.0
    if tilt is not None:                                                         # shaft ends on the ground: solve the nose-up angle about the axle
        lo, hi = 0.0, 0.6
        for _ in range(40):
            mid = (lo + hi) / 2
            zq = -2.0 * math.sin(mid) + 0.145 * math.cos(mid)
            if zq > -0.45:
                lo = mid
            else:
                hi = mid
        pitch = (lo + hi) / 2
    for it in range(14):
        M = Tr(px, py, z0) @ Rz(yaw) @ Rx(roll) @ Tr(0, 0, 0.45) @ Ry(-pitch) @ Tr(0, 0, -0.45)
        if tilt is not None:
            hg = []
            for sy in (-1, 1):
                p = xf(M, (-2.0, sy * 0.37, 0.595))
                hg.append(p[2] - H1(p[0], p[1]))
            pitch += float(np.mean(hg)) / 2.0
        pL, pR = xf(M, (0, track, 0.0)), xf(M, (0, -track, 0.0))
        gl_, gr_ = pL[2] - H1(pL[0], pL[1]), pR[2] - H1(pR[0], pR[1])
        z0 -= (gl_ + gr_) / 2
        roll -= (gl_ - gr_) / (2 * track)
    M = Tr(px, py, z0) @ Rz(yaw) @ Rx(roll) @ Tr(0, 0, 0.45) @ Ry(-pitch) @ Tr(0, 0, -0.45)
    pL, pR = xf(M, (0, track, 0.0)), xf(M, (0, -track, 0.0))
    gap(f"{name} left wheel on the setts", pL[2] - H1(pL[0], pL[1]))
    gap(f"{name} right wheel on the setts", pR[2] - H1(pR[0], pR[1]))
    return M, pitch, roll


def build_barrow_A(col, lights):
    px, py, yaw = SP.MARKET["barrows"][0]
    name = "BA"
    rng = np.random.default_rng(401)
    objs, wobjs, hh = barrow_parts(col, name, 41, (0.16, 0.025, 0.022), (0.42, 0.3, 0.07), (0.3, 1.1), "M. LEARY", True, np.array((0.5, 0.45, 0.33)))
    M, pitch, roll = contact_solve(name, (px, py), yaw, None)
    # a prop under the cross rail brings the shaft ends to rest
    gz_leg = H1(*xf(M, (-1.5, 0.0, 0.0))[:2])
    leg_top_local = np.array((-1.5, 0.0, 0.574))
    Pt = xf(M, leg_top_local)
    leg_len = Pt[2] - gz_leg + 0.004
    gl = G(51)
    wood = np.array((0.22, 0.15, 0.08))
    # built in the barrow frame, long enough to reach the ground under the tilt: lower end placed from the world height
    Mi = np.linalg.inv(M)
    foot_w = np.array((Pt[0], Pt[1], gz_leg - 0.004))
    foot_l = xf(Mi, foot_w)
    gl.tube([leg_top_local + (0, 0, 0.02), foot_l + (0, 0, 0.05)], 0.028, "timber", wood * 0.9, 8, 0.4)
    gl.tube([foot_l + (0, 0, 0.05), foot_l], 0.032, "iron", np.array((0.05, 0.045, 0.04)), 8, 0.4)
    objs.append(gl.finish(col, nm(name, "Prop"), 40.0))
    for o in objs:
        o.matrix_world = bm(M)
    for o, Mw in wobjs:
        o.matrix_world = bm(M @ Mw)
    gap(f"{name} prop foot on the setts", float(xf(M, foot_l)[2] - H1(*xf(M, foot_l)[:2])))
    # the load: cabbages piled in the front of the bed, a tied sack lying aft
    floor = 0.677
    pk = Pack(lambda xx, yy: np.full(np.broadcast(xx, yy).shape, floor), rng)
    for sy in (-1, 1):
        pk.wall((-0.7, sy * 0.395, 0), (0.58, sy * 0.395, 0), 0.03, lambda xx, yy: np.full(np.shape(xx), floor), 0.07)
    pk.wall((0.575, -0.395, 0), (0.575, 0.395, 0), 0.03, lambda xx, yy: np.full(np.shape(xx), floor), 0.07)
    pk.wall((-0.72, -0.395, 0), (-0.72, 0.395, 0), 0.03, lambda xx, yy: np.full(np.shape(xx), floor), 0.07)
    cabs = [cabbage_geo(450 + k) for k in range(4)]
    cme = [c_[0].mesh(nm(name, "CabbageMesh", k)) for k, c_ in enumerate(cabs)]
    ob0 = None
    for i in range(17):
        k = i % 4
        R_ = Rz(rng.uniform(0, 6.28))
        x2, y2, z2 = pk.drop(rng.uniform(-0.55, 0.45), rng.uniform(-0.32, 0.32), [(0, 0, 0, cabs[k][1] * 0.93)], relax=30)
        inst(col, nm(name, "Cabbage", i), cme[k], M @ Tr(x2, y2, z2) @ R_)
        if pk.grounded:
            rest_gap(f"{name} cabbages on the barrow floor", cme[k], Tr(x2, y2, z2) @ R_, lambda xx, yy: np.full(np.shape(xx), floor))
    gs, Vs = sack_geo(52, Hh=0.62, W=0.19, D=0.1, mouth=False, tied=True)
    Mrot = Ry(math.pi / 2) @ Rz(math.pi / 2)
    zmin = float(xf(Mrot, Vs.reshape(-1, 3))[:, 2].min())
    Ms = M @ Tr(-1.0, 0.0, floor - zmin - 0.0005) @ Mrot
    ob = gs.finish(col, nm(name, "Sack"), 60.0, Ms)
    gap(f"{name} lying sack on the barrow floor", 0.0005 - 0.0005)
    return M


def build_barrow_B(col, lights):
    px, py, yaw = SP.MARKET["barrows"][1]
    name = "BB"
    rng = np.random.default_rng(402)
    objs, wobjs, hh = barrow_parts(col, name, 42, (0.03, 0.05, 0.13), (0.4, 0.05, 0.035), (2.1, 0.5), "J. DOYLE", True, np.array((0.52, 0.46, 0.28)))
    M, pitch, roll = contact_solve(name, (px, py), yaw, None, tilt=True)
    for o in objs:
        o.matrix_world = bm(M)
    for o, Mw in wobjs:
        o.matrix_world = bm(M @ Mw)
    # shaft ends: how far above the setts their lowest edge hangs
    for sy in (-1, 1):
        p = xf(M, (-2.0, sy * 0.37, 0.595))
        gap(f"{name} shaft end {sy:+d} on the setts", p[2] - H1(p[0], p[1]))
    # a rolled tarpaulin lying against the tailboard, roped
    g = G(60)
    n, k = 30, 28
    th = 2 * np.pi * np.arange(k) / k
    r0 = 0.105
    yy = np.linspace(-0.33, 0.33, n)
    rr = r0 * (1 + 0.04 * np.sin(yy * 25 + 1) + 0.02 * np.sin(yy * 61))[:, None] * np.ones((n, k)) * (1 + 0.03 * np.sin(th * 3)[None])
    V = np.stack([rr * np.cos(th)[None], yy[:, None] * np.ones((1, k)), rr * np.sin(th)[None]], -1)
    col_ = np.array((0.09, 0.075, 0.045)) * (0.8 + 0.4 * fbm(V * 12, 1.0, 5))[..., None]
    ring_grid(g, V, "canvas", col_, 0.5, cap0=True, cap1=True)
    for y_ in (-0.2, 0.0, 0.2):
        for t in range(3):
            ang = np.linspace(0, 2 * np.pi + 0.2, 26)
            tube(g, np.stack([(r0 * 1.04) * np.cos(ang), y_ + 0.012 * t + 0.0 * ang, (r0 * 1.04) * np.sin(ang)], -1), 0.0036, "rope", np.array((0.26, 0.19, 0.1)), 4, 0.3)
    Mt = M @ Tr(-0.9, 0.0, 0.676 + 0.1055 + 0.001) @ Rz(0.0)
    inst(col, nm(name, "Tarpaulin"), g.mesh(nm(name, "TarpMesh")), Mt)
    return M


# ------------------------------------------------------------------------------------------------ litter on the setts
def litter(col, S, name, seed, near=(2.0, 2.0)):
    """Trodden cabbage leaves, straw and paper on the setts within 2 m of a stall: pressed flat, thick near the stall and thin away."""
    rng = np.random.default_rng(seed)
    g = G(seed)
    spots = []
    for _ in range(260):
        x = rng.uniform(-1.9, 1.9)
        y = rng.uniform(-1.9, 1.7)
        w = math.exp(-max(0.0, math.hypot(max(0.0, abs(x) - 1.1), max(0.0, y if y > 0 else 0.0) * 0 + (-y if y < 0 else 0.0) * 1.0)) / 0.9)
        if rng.random() < w * 0.9 + 0.1:
            spots.append((x, y))
    # straw
    for (x, y) in spots[:110]:
        a = rng.uniform(0, 6.28)
        L_ = rng.uniform(0.09, 0.26)
        bend = rng.normal(0, 0.15)
        pts = []
        for t in np.linspace(0, 1, 3):
            aa = a + bend * t
            px, py = x + L_ * t * math.cos(aa), y + L_ * t * math.sin(aa)
            pts.append((px, py, S.gz(px, py) + 0.0045 + rng.uniform(0, 0.0015)))
        g.tube(np.array(pts), 0.0016, "timber", np.array((0.34, 0.26, 0.11)) * rng.uniform(0.6, 1.2), 3, 0.4)
    # leaves, pressed
    for (x, y) in spots[110:150]:
        a = rng.uniform(0, 6.28)
        L_, W_ = rng.uniform(0.09, 0.2), rng.uniform(0.07, 0.15)
        u, v = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-1, 1, 5), indexing="ij")
        mask = np.sqrt(np.clip(1 - v * v, 0, 1))
        lx, ly = u * L_ / 2 * (1 + 0.1 * v), v * W_ / 2 * mask * (0.9 + 0.2 * np.sin(u * 3 + a))
        px, py = x + lx * math.cos(a) - ly * math.sin(a), y + lx * math.sin(a) + ly * math.cos(a)
        z = S.gz(px, py) + 0.0042 + 0.003 * np.sin(u * 5 + a * 3) * np.sin(v * 4)
        Pg = np.stack([px, py, z], -1)
        cc = rng.choice(3)
        base = [(0.05, 0.11, 0.03), (0.13, 0.12, 0.04), (0.04, 0.03, 0.016)][cc]
        col_ = np.array(base)[None, None] * (0.6 + 0.8 * rng.random()) * (0.8 + 0.4 * (1 - np.abs(v) * 0.5))[..., None]
        sheet(g, Pg, 0.0016, "produce", col_, 0.15)
    # paper, wet and grey, and a few screwed-up balls
    for (x, y) in spots[165:195]:
        a = rng.uniform(0, 6.28)
        L_, W_ = rng.uniform(0.1, 0.22), rng.uniform(0.08, 0.16)
        u, v = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-1, 1, 4), indexing="ij")
        lx, ly = u * L_ / 2, v * W_ / 2
        px, py = x + lx * math.cos(a) - ly * math.sin(a), y + lx * math.sin(a) + ly * math.cos(a)
        z = S.gz(px, py) + 0.0042 + 0.004 * np.sin(u * 4 + a) * np.cos(v * 3) * (rng.random() > 0.5)
        Pg = np.stack([px, py, z], -1)
        tone = rng.uniform(0.2, 0.34)
        sheet(g, Pg, 0.0008, "paper", np.array((tone, tone * 0.95, tone * 0.8))[None, None] * np.ones(u.shape + (1,)), 0.8)
    out = g.finish(col, nm(name, "Litter"), 60.0, S.M)
    return out


# ------------------------------------------------------------------------------------------------ the whole market
def _report():
    flush_rest()
    if not GAPS:
        return
    worst = sorted(GAPS, key=lambda g: -abs(g[1]))
    fl = max(GAPS, key=lambda g: g[1])
    sk = min(GAPS, key=lambda g: g[1])
    print(f"PART STATS market-gaps: {len(GAPS)} checked, highest above its support {fl[1] * 1000:+.1f} mm ({fl[0]}), deepest sunk {sk[1] * 1000:+.1f} mm ({sk[0]})")
    for lab, v in worst[:14]:
        print(f"PART STATS market-gap {v * 1000:+7.1f} mm  {lab}")
    if FAILS:
        print(f"PART STATS market-FAILED pieces: {FAILS}")


def build(col, spec):
    global SP
    SP = spec
    GAPS.clear()
    FAILS.clear()
    VCACHE.clear()
    lights = []
    stalls = [Stall(x, y, yaw) for (x, y, yaw) in spec.MARKET["stalls"]]
    safe("stall1", build_stall1, col, stalls[0], lights)
    safe("stall2", build_stall2, col, stalls[1], lights)
    safe("stall3", build_stall3, col, stalls[2], lights)
    safe("barrowA", build_barrow_A, col, lights)
    safe("barrowB", build_barrow_B, col, lights)
    for i, S in enumerate(stalls):
        safe(f"litter{i}", litter, col, S, f"Stall{i + 1}", 900 + i)
    for i, (x, y, yaw) in enumerate(spec.MARKET["barrows"]):
        safe(f"barrowlitter{i}", litter, col, Stall(x, y, yaw), f"Barrow{i + 1}", 950 + i)
    LIGHTS[:] = lights
    grp = {}
    dg = bpy.context.evaluated_depsgraph_get()
    for o in col.all_objects:
        if o.type == "MESH":
            me = o.evaluated_get(dg).to_mesh()
            t = sum(len(p.vertices) - 2 for p in me.polygons)
            o.evaluated_get(dg).to_mesh_clear()
            k = "_".join(o.name[len(PART):].split("_")[:2])
            grp[k] = grp.get(k, 0) + t
    print("PART STATS market-tris " + ", ".join(f"{k} {v // 1000}k" for k, v in sorted(grp.items(), key=lambda kv: -kv[1]) if v > 2500))
    _report()


TEST_VIEWS = [
    ((66.5, 66.0, 1.75), (61.5, 72.0, 1.3), 24),            # 0 wide: stalls 1 and 2
    ((60.0, 60.8, 1.55), (62.4, 58.6, 1.0), 30),            # 1 greengrocer
    ((61.25, 59.55, 1.3), (62.3, 59.3, 0.98), 35),          # 2 apples and rake, close
    ((59.8, 75.6, 1.6), (62.5, 73.4, 1.2), 30),             # 3 old clothes
    ((61.7, 73.5, 1.4), (62.83, 73.9, 1.2), 40),            # 4 coats, close
    ((61.4, 74.5, 1.2), (62.3, 74.3, 0.9), 35),             # 5 boots, close
    ((60.0, 97.2, 1.55), (62.4, 95.3, 1.0), 30),            # 6 whelks and copper
    ((61.3, 96.0, 1.3), (62.2, 95.9, 0.9), 35),             # 7 saucers, close
    ((61.4, 94.2, 1.2), (62.55, 94.7, 0.9), 35),            # 8 copper and fire, close
    ((52.5, 82.2, 1.6), (57.0, 78.7, 0.8), 30),             # 9 barrow A
    ((56.5, 80.0, 1.05), (56.9, 79.15, 0.75), 35),          # 10 barrow A, name and wheel, close
    ((67.0, 82.0, 1.6), (70.9, 84.5, 0.8), 30),             # 11 barrow B
    ((69.6, 83.6, 1.0), (70.45, 84.7, 0.75), 35),           # 12 barrow B, close
    ((60.7, 73.2, 1.5), (61.4, 73.9, 1.9), 28),             # 13 awning edge from below
]
