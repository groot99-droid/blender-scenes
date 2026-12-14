"""street2 part `vehicles`: a hansom cab and a carrier's cart, unharnessed, standing at spec.VEHICLES in the wet street.

Everything is written as numpy meshes through one Geo subclass (`VG`) that works in a vehicle's own frame (x forward, y left, z up,
origin on the ground under the axle) and maps to the street on the way in, so the whole vehicle is ONE rigid body: its roll and
height come from the setts under the two wheels, the cart's pitch from its shaft tips, the prop stick and chock stone are cut to
fit the ground they stand on.  Mud is a vertex value (alpha of st_c) read by the MAT_wc2_vehicles_* materials, which also take the
street's wet control (value node "st_wet").  build(col, spec) never touches the scene except to add its own objects.
"""
import math

import bpy
import numpy as np
from mathutils import Matrix

from setkit import core, street as st

PFX = "WC2_Vehicles_"
TEST_ZONES = ("ground", "near")
LIGHTS = []
GAPS = {}                                     # filled by build(): name -> metres between the part and the ground under it
TEST_VIEWS = [
    ((62.6, 64.6, 1.7), (69.5, 71.0, 1.25), 32),           # 0 hansom, wide from the street (behind, left)
    ((64.9, 75.6, 1.6), (69.3, 71.1, 1.25), 34),           # 1 hansom, medium: front left three-quarter
    ((67.7, 70.2, 0.95), (68.6, 70.5, 0.72), 32),          # 2 hansom, close: left hub, spokes, linch pin, spring, mud
    ((68.3, 67.9, 1.75), (69.3, 69.7, 1.72), 26),          # 3 hansom, close: the back, plate, step-irons and the driver's seat
    ((68.0, 72.9, 1.55), (69.4, 71.1, 1.3), 28),           # 4 hansom, close: the sweep, knee doors, lamp, splashboard
    ((65.8, 70.4, 0.3), (69.3, 70.6, 0.55), 32),           # 5 hansom, low: wheel, axle, springs, chock stone
    ((69.4, 76.4, 1.3), (69.4, 70.4, 1.25), 32),           # 6 hansom, from the front over the shafts and prop
    ((52.6, 79.3, 1.7), (45.2, 82.0, 0.95), 28),          # 7 cart, wide
    ((48.6, 79.2, 1.4), (45.2, 82.0, 0.95), 32),           # 8 cart, medium: left side and name
    ((46.6, 80.5, 0.85), (45.6, 81.4, 0.55), 32),          # 9 cart, close: left wheel, hub, spring, chock
    ((49.2, 82.2, 1.55), (46.8, 82.1, 1.05), 30),          # 10 cart, from behind: tailboard, chains, load
    ((42.4, 80.3, 1.2), (45.0, 82.1, 0.8), 30),            # 11 cart, from the front: shafts, headboard, tarpaulin
    ((45.5, 79.0, 0.3), (45.5, 82.0, 0.5), 32),            # 12 cart, low from the south
    ((69.2, 72.35, 1.62), (69.45, 70.3, 1.2), 24),         # 13 hansom, close: over the knee doors to the buttoned seat
    ((62.0, 71.4, 1.25), (69.4, 71.4, 1.25), 40),          # 14 hansom, side on: the whole silhouette
    ((69.4, 79.5, 1.3), (69.4, 70.5, 1.3), 60),            # 15 hansom, square from the front
    ((69.4, 61.5, 1.3), (69.4, 70.5, 1.3), 60),            # 16 hansom, square from behind
    ((67.7, 69.3, 0.45), (68.55, 70.05, 0.1), 35),         # 17 hansom, close: the broken sett behind the left wheel
]

# ------------------------------------------------------------------------------------------------ materials
_MP = {
    "varnish": dict(rough=0.2, coat=1.0, coatr=0.03, bump=0.00012, bs=22.0, vary=0.1, wetr=0.1),
    "paint": dict(rough=0.55, bump=0.0012, bs=60.0, vary=0.22, wetr=0.14),
    "wood": dict(rough=0.8, bump=0.0016, bs=70.0, vary=0.4, stretch=(1, 1, 0.12), wetr=0.2),
    "iron": dict(rough=0.5, metal=0.8, bump=0.001, bs=60.0, vary=0.4, wetr=0.22),
    "brass": dict(rough=0.28, metal=1.0, bump=0.0004, bs=80.0, vary=0.3, wetr=0.2),
    "leather": dict(rough=0.5, coat=0.18, coatr=0.2, bump=0.0009, bs=240.0, vary=0.3, wetr=0.25),
    "cloth": dict(rough=0.95, bump=0.0014, bs=380.0, vary=0.32, wetr=0.5),
    "rope": dict(rough=0.92, bump=0.001, bs=300.0, vary=0.3, wetr=0.5),
    "wicker": dict(rough=0.82, bump=0.001, bs=140.0, vary=0.35, wetr=0.4),
    "enamel": dict(rough=0.12, coat=0.6, coatr=0.05, bump=0.0001, bs=60.0, vary=0.08, wetr=0.1),
    "mud": dict(rough=0.9, bump=0.004, bs=34.0, vary=0.5, nomud=True, wetr=0.3),
    "stone": dict(rough=0.8, bump=0.003, bs=28.0, vary=0.35, nomud=True, wetr=0.25),
}
MUD = (0.05, 0.036, 0.024)


def _vm(k):
    p = _MP[k]
    m = bpy.data.materials.new("MAT_wc2_vehicles_" + k)
    m.use_nodes = True
    nt = m.node_tree
    b, N, L = nt.nodes["Principled BSDF"], nt.nodes.new, nt.links.new

    def math_(op, a, c, clamp=False):
        n = N("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        for i, v in enumerate((a, c)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]

    def remap(v, a, c, d, e):
        n = N("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        L(v, n.inputs[0])
        for i, q in enumerate((a, c, d, e)):
            n.inputs[i + 1].default_value = q
        return n.outputs[0]

    def mixc(f, a, c, mode="MIX"):
        n = N("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", mode
        for sock, v in ((n.inputs[0], f), (n.inputs[6], a), (n.inputs[7], c)):
            if isinstance(v, (int, float)):
                sock.default_value = v
            elif isinstance(v, tuple):
                sock.default_value = (*v, 1)
            else:
                L(v, sock)
        return n.outputs[2]

    def mixf(f, a, c):
        n = N("ShaderNodeMix")
        L(f, n.inputs[0]) if not isinstance(f, (int, float)) else setattr(n.inputs[0], "default_value", f)
        for i, v in ((2, a), (3, c)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]
    geo, mp = N("ShaderNodeNewGeometry"), N("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = p.get("stretch", (1, 1, 1))
    L(geo.outputs["Position"], mp.inputs[0])

    def noise(s, det=4.0):
        n = N("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = s, det, 0.62
        L(mp.outputs[0], n.inputs["Vector"])
        return n.outputs[0]
    n0, n1, n2, nf = noise(0.8, 3.0), noise(5.0), noise(11.0, 5.0), noise(p["bs"], 3.0)
    at = N("ShaderNodeAttribute")
    at.attribute_name = "st_c"
    cv = N("ShaderNodeCombineColor")
    for i in range(3):
        L(math_("ADD", remap(n1, 0.25, 0.75, 1 - p["vary"], 1 + p["vary"]), remap(nf, 0.3, 0.7, -0.08, 0.08)), cv.inputs[i])
    col = mixc(1.0, at.outputs["Color"], cv.outputs[0], "MULTIPLY")
    mf = None
    if not p.get("nomud"):
        mf = remap(math_("MULTIPLY", at.outputs["Alpha"], remap(math_("ADD", math_("MULTIPLY", n2, 0.7), math_("MULTIPLY", n0, 0.5)), 0.3, 0.62, 0.45, 1.9), True), 0.26, 0.5, 0.0, 1.0)
        mc = mixc(remap(n2, 0.3, 0.7, 0, 1), MUD, (0.095, 0.066, 0.04))
        col = mixc(mf, col, mc)
    w = N("ShaderNodeValue")
    w.name = w.label = "st_wet"
    m["st_wet"] = 1.0
    w.outputs[0].default_value = 1.0
    film = math_("MULTIPLY", w.outputs[0], remap(math_("ADD", math_("MULTIPLY", n0, 0.6), math_("MULTIPLY", n1, 0.4)), 0.34, 0.58, 0.4, 1.0), True)
    col = mixc(math_("MULTIPLY", film, 0.42), col, (0.0, 0.0, 0.0))
    rough = remap(n1, 0.25, 0.75, p["rough"] * 0.82, min(1.0, p["rough"] * 1.18))
    rough = mixf(film, rough, p["wetr"])
    if mf is not None:
        rough = mixf(mf, rough, 0.66)
    L(col, b.inputs["Base Color"])
    L(rough, b.inputs["Roughness"])
    met = p.get("metal", 0.0)
    if met:
        L(math_("MULTIPLY", math_("SUBTRACT", 1.0, mf) if mf is not None else 1.0, met) if mf is not None else math_("MULTIPLY", 1.0, met), b.inputs["Metallic"])
    if p.get("coat"):
        if mf is not None:
            L(math_("MULTIPLY", math_("SUBTRACT", 1.0, math_("MULTIPLY", mf, 0.97)), p["coat"]), b.inputs["Coat Weight"])
        else:
            b.inputs["Coat Weight"].default_value = p["coat"]
        b.inputs["Coat Roughness"].default_value = p["coatr"]
    b.inputs["Specular IOR Level"].default_value = 0.5
    bp = N("ShaderNodeBump")
    bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = 0.9, p["bump"]
    L(math_("ADD", nf, math_("MULTIPLY", n1, 0.5)), bp.inputs["Height"])
    L(bp.outputs[0], b.inputs["Normal"])
    return m


def _mat(k):
    if k in _MP:
        return bpy.data.materials.get("MAT_wc2_vehicles_" + k) or _vm(k)
    return st.mat(k)


# ------------------------------------------------------------------------------------------------ frames and geometry kit
def _unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


class Rig:
    """local -> world: p_world = R p + t.  sub() chains a child frame."""

    def __init__(self, R=None, t=(0.0, 0.0, 0.0)):
        self.R = np.eye(3) if R is None else np.asarray(R, float)
        self.t = np.asarray(t, float)

    def W(self, P):
        return np.asarray(P, float) @ self.R.T + self.t

    def sub(self, R=None, t=(0.0, 0.0, 0.0)):
        R = np.eye(3) if R is None else R
        return Rig(self.R @ R, self.R @ np.asarray(t, float) + self.t)

    def matrix(self):
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = self.R, self.t
        return Matrix(M.tolist())


def basis(axis, ref=(0.0, 0.0, 1.0)):
    e3 = _unit(axis)
    ref = np.asarray(ref, float)
    if abs(e3 @ _unit(ref)) > 0.95:
        ref = np.array((1.0, 0.0, 0.0)) if abs(e3[0]) < 0.9 else np.array((0.0, 1.0, 0.0))
    e1 = _unit(np.cross(ref, e3))
    return e1, np.cross(e3, e1), e3


def newell(P):
    P = np.asarray(P, float)
    return np.cross(P - P.mean(0), np.roll(P, -1, 0) - P.mean(0)).sum(0)


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def curve(pts, n=24):
    """Catmull-Rom through control points (open), n samples per span."""
    P = np.asarray(pts, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1:i + 3]
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1][None])
    return np.vstack(out)


class VG(st.Geo):
    """st.Geo that writes through a frame (`rig`) and adds mud (alpha of st_c) from the height above the setts."""

    def __init__(self, seed=1, mud=None):
        super().__init__(seed)
        self.rig, self.mudfn, self.mg, self.mh = Rig(), mud, 1.0, 0.95

    def add(self, V, F, m, col, soot=0.0):
        V = np.asarray(V, float).reshape(-1, 3)
        if len(V) == 0 or len(F) == 0:
            return
        Vw = self.rig.W(V)
        if self.mudfn is not None:
            soot = np.maximum(np.asarray(soot, float), self.mudfn(Vw, m, self.mg, self.mh))
        super().add(Vw, F, m, col, soot)

    def mesh(self, name, angle=38.0):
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
            me.materials.append(_mat(k))
        me.polygons.foreach_set("use_smooth", np.ones(len(size), bool))
        me.set_sharp_from_angle(angle=math.radians(angle))
        return me

    # ---- shapes, all in the current frame
    def bx(self, x0, x1, y0, y1, z0, z1, m, col, r=0.004, soot=0.0):
        """Axis-aligned chamfered box."""
        self.obox([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2], [abs(x1 - x0) / 2, abs(y1 - y0) / 2, abs(z1 - z0) / 2], None, m, col, r, soot)

    def obox(self, c, h, R, m, col, r=0.004, soot=0.0):
        """Chamfered boxes: centres c (n, 3), half sizes h (n, 3), rotations R (3, 3) or (n, 3, 3) (box axes in columns)."""
        pos, off, Fq, Ft = st._BOX
        c, h = np.atleast_2d(np.asarray(c, float)), np.atleast_2d(np.asarray(h, float))
        n = len(c)
        R = np.broadcast_to(np.eye(3) if R is None else np.asarray(R, float), (n, 3, 3))
        rr = np.minimum(r, h.min(1) * 0.6)
        p = h[:, None] * pos[None] + rr[:, None, None] * off[None]
        p = np.einsum("nij,nkj->nki", R, p) + c[:, None]
        k, base = self.n, np.arange(n)[:, None, None] * 24
        colr = np.repeat(np.broadcast_to(np.asarray(col, float), (n, 3)), 24, 0)
        self.add(p.reshape(-1, 3), (base + Fq[None]).reshape(-1, 4), m, colr, np.repeat(np.broadcast_to(soot, (n,)), 24))
        self.f.append(((base + Ft[None]).reshape(-1, 3) + k, self.mats.index(m)))

    def turn(self, o, axis, prof, m, col, seg=18, soot=0.0, caps=True):
        """Lathe-turned shape about an axis through o; prof [(radius, s along the axis)..]."""
        p = np.array(prof, float)
        e1, e2, e3 = basis(axis)
        th = 2 * np.pi * np.arange(seg) / seg
        ring = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
        V = np.asarray(o, float) + p[:, 0, None, None] * ring[None] + p[:, 1, None, None] * e3
        n, i = len(p), np.arange(seg)
        F = np.concatenate([np.stack([r * seg + i, r * seg + (i + 1) % seg, (r + 1) * seg + (i + 1) % seg, (r + 1) * seg + i], 1) for r in range(n - 1)])
        self.add(V.reshape(-1, 3), F, m, col, soot)
        if caps:
            if p[0, 0] > 1e-4:
                self.add(V[0], [list(range(seg))[::-1]], m, col, soot)
            if p[-1, 0] > 1e-4:
                self.add(V[-1], [list(range(seg))], m, col, soot)

    def loft(self, S, m, col, wrap=False, caps=True, soot=0.0, flip=False):
        """A skin through stations S (ns, nk, 3), each a closed ring; wrap joins last station to first. Faces turn outward."""
        S = np.asarray(S, float)
        ns, nk = S.shape[:2]
        last = ns if wrap else ns - 1
        i, k = np.arange(last)[:, None], np.arange(nk)[None]
        i1, k1 = (i + 1) % ns, (k + 1) % nk
        Q = np.stack([i * nk + k, i1 * nk + k, i1 * nk + k1, i * nk + k1], -1).reshape(-1, 4)
        V = S.reshape(-1, 3)
        cen, p = S.mean(1), V[Q]
        fc, rc = p.mean(1), 0.5 * (cen[Q[:, 0] // nk] + cen[Q[:, 1] // nk])
        bad = np.einsum("ij,ij->i", np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), fc - rc) < 0
        Q[bad] = Q[bad][:, ::-1]
        if flip:
            Q = Q[:, ::-1]
        colA = np.asarray(col, float)
        self.add(V, Q, m, colA.reshape(-1, 3) if colA.ndim > 1 else colA, soot)
        if caps and not wrap:
            for ring, other, cc in ((S[0], S[1], colA[0] if colA.ndim > 2 else colA), (S[-1], S[-2], colA[-1] if colA.ndim > 2 else colA)):
                idx = np.arange(nk)
                if newell(ring) @ (ring.mean(0) - other.mean(0)) < 0:
                    idx = idx[::-1]
                self.add(ring, [list(idx)], m, cc, soot)

    def sheet(self, P, m, col, soot=0.0, toward=None):
        """A grid sheet; if `toward` is given the faces are turned to look at that point."""
        P = np.asarray(P, float)
        if toward is not None:
            n = np.cross(P[-1, 0] - P[0, 0], P[0, -1] - P[0, 0])
            if n @ (np.asarray(toward, float) - P.reshape(-1, 3).mean(0)) < 0:
                P = P[::-1]
        self.grid(P, m, col, soot)

    def slab(self, S, nu, nv, th, mo, co, mi=None, ci=None, u=(0.0, 1.0), v=(0.0, 1.0), soot=0.0, me=None, ce=None):
        """A thick panel from a surface function S(u, v) -> (..., 3) whose normal (dS/du x dS/dv) points out; inside is `th` deep."""
        U, V = np.meshgrid(np.linspace(*u, nu), np.linspace(*v, nv), indexing="ij")
        P = S(U, V)
        e = 1e-4
        du = S(np.minimum(U + e, 1), V) - S(np.maximum(U - e, 0), V)
        dv = S(U, np.minimum(V + e, 1)) - S(U, np.maximum(V - e, 0))
        Q = P - _unit(np.cross(du, dv)) * th
        self.grid(P, mo, co, soot)
        self.grid(Q[::-1], mi or mo, ci if ci is not None else co, soot)
        for A, B in ((P[0], Q[0]), (P[-1], Q[-1]), (P[:, 0], Q[:, 0]), (P[:, -1], Q[:, -1])):
            self.grid(np.stack([A, B], 0), me or mo, ce if ce is not None else co, soot)

    def bar(self, path, w, t, m, col, up=(0.0, 0.0, 1.0), soot=0.0, c=0.18, taper=None):
        """A flat bar of section w (across) x t (thick) along a path; taper scales it per point."""
        P = np.asarray(path, float)
        T = _unit(np.gradient(P, axis=0) if len(P) > 2 else np.broadcast_to(P[-1] - P[0], P.shape))
        up = np.broadcast_to(np.asarray(up, float), P.shape)
        N1 = _unit(np.cross(T, up) + 1e-9 * np.array((0, 0, 1.0)))
        N2 = np.cross(N1, T)
        sc = np.ones(len(P)) if taper is None else np.asarray(taper, float)
        a, b, cc = w / 2, t / 2, min(w, t) * c
        sec = np.array([(-a + cc, -b), (a - cc, -b), (a, -b + cc), (a, b - cc), (a - cc, b), (-a + cc, b), (-a, b - cc), (-a, -b + cc)])
        S = P[:, None] + sc[:, None, None] * (sec[None, :, 0, None] * N1[:, None] + sec[None, :, 1, None] * N2[:, None])
        self.loft(S, m, col, caps=True, soot=soot)

    def ring_pts(self, c, axis, r):
        e1, e2, _ = basis(axis)
        th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        return np.asarray(c) + r * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)

    def blob(self, c, r3, m, col, seed=0, rough=0.25, R=None, nu=10, nv=7, soot=0.0):
        """A lumpy ellipsoid (mud, stone, a wad of cloth) centre c, semi-axes r3."""
        rg = np.random.default_rng(seed)
        ph, am = rg.uniform(0, 6.3, (5, 3)), rg.uniform(0.4, 1.0, 5)
        v = np.linspace(0.04, math.pi - 0.04, nv)
        u = np.linspace(0, 2 * math.pi, nu, endpoint=False)
        D = np.stack([np.sin(v)[:, None] * np.cos(u)[None], np.sin(v)[:, None] * np.sin(u)[None], np.cos(v)[:, None] * np.ones(nu)[None]], -1)
        k = 1 + rough * sum(a * np.sin(D @ (rg.normal(size=3) * 2.4) + p[0]) for a, p in zip(am, ph)) / 2.5
        P = D * k[..., None] * np.asarray(r3, float)
        if R is not None:
            P = P @ np.asarray(R, float).T
        P = P + np.asarray(c, float)
        self.loft(P, m, col, caps=True, soot=soot)

    def label(self, text, o, A, U, Nrm, size, m, col, bold=0.0, shadow=None, depth=0.0012, wob=0.0, seed=0, shear=0.0):
        """Raised painted lettering: glyph outlines laid on a surface at o, reading along A, up U, out N (all in this frame)."""
        V, F = glyphs(text, size, depth, bold, shear)
        rg = np.random.default_rng(seed)
        x, y = V[:, 0].copy(), V[:, 1].copy()
        if wob:
            y += wob * size * (np.sin(x / size * 1.3 + rg.uniform(0, 6)) + 0.6 * np.sin(x / size * 3.1 + rg.uniform(0, 6)))
            x += wob * size * 0.5 * np.sin(y / size * 4 + rg.uniform(0, 6))
        A, U, Nrm = (np.asarray(q, float) for q in (A, U, Nrm))
        if shadow is not None:
            d = size * 0.07
            self.add(np.asarray(o) + (x - d)[:, None] * A + (y - d)[:, None] * U + (V[:, 2] - depth * 0.6)[:, None] * Nrm, F, m, shadow)
        self.add(np.asarray(o) + x[:, None] * A + y[:, None] * U + V[:, 2][:, None] * Nrm, F, m, col)


def glyphs(text, size, depth=0.0012, bold=0.0, shear=0.0):
    """Outline-font text as a mesh in the plane z = 0: (vertices (n, 3), triangles (m, 3)), centred on the origin."""
    cu = bpy.data.curves.new("WC2_Vehicles_tmp_text", "FONT")
    cu.body, cu.size, cu.extrude, cu.offset = text, size, depth / 2, bold * size
    cu.align_x, cu.align_y, cu.resolution_u, cu.shear = "CENTER", "CENTER", 5, shear
    ob = bpy.data.objects.new("WC2_Vehicles_tmp_text", cu)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    V = np.array([v.co[:] for v in me.vertices], float).reshape(-1, 3)
    me.calc_loop_triangles()
    F = np.array([t.vertices[:] for t in me.loop_triangles], int).reshape(-1, 3)
    ev.to_mesh_clear()
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    return V, F


def instance(col, name, me, rig, shift=(0.0, 0.0, 0.0), scale=1.0, rot=None):
    ob = core.link(col, name, me)
    r = rig.sub(rot, shift)
    r.R = r.R * scale
    ob.matrix_world = r.matrix()
    return ob


# ------------------------------------------------------------------------------------------------ colours
IRON = (0.026, 0.027, 0.03)
IRON2 = (0.05, 0.047, 0.045)
BRASS = (0.6, 0.42, 0.15)
OAK = (0.34, 0.23, 0.13)
ASH = (0.31, 0.22, 0.13)
LEATHER = (0.085, 0.045, 0.028)
STEEL = (0.17, 0.165, 0.16)


def tone(rg, c, s=0.12):
    return np.asarray(c, float) * np.exp(rg.normal(0, s)) * (1 + rg.normal(0, 0.04, 3))


# ------------------------------------------------------------------------------------------------ the wheel
def tyre_section(p):
    tw, R, tt = p["tw"], p["R"], p["tt"]
    aa = np.linspace(tw / 2 - 0.003, -(tw / 2 - 0.003), 7)
    return np.array([(R - tt, -tw / 2), (R - tt, tw / 2), (R - 0.0035, tw / 2)] + [(R - p["crown"] * (a / (tw / 2)) ** 2, a) for a in aa] + [(R - 0.0035, -tw / 2)])


def wheel_zmin(p, a):
    """Lowest point of the tyre (relative to the wheel centre) when the wheel is turned about x by a."""
    th = np.linspace(-math.pi / 2 - 0.4, -math.pi / 2 + 0.4, 321)
    sec = tyre_section(p)
    return float((sec[:, 1][None] * math.sin(a) + sec[:, 0][None] * np.sin(th)[:, None] * math.cos(a)).min())


def wheel(g, p, seed):
    """One wheel about its own origin: rim plane y = 0, outward +y, nave dished inboard by p["dish"]. Written through g.rig."""
    rg = np.random.default_rng(seed)
    R, ns, nf, dish = p["R"], p["ns"], p["nf"], p["dish"]
    g.mg, g.mh = p.get("mudgain", 1.4), p.get("mudreach", 1.25)
    ph = rg.uniform(0, 2 * math.pi)
    paint, Ri = p["paint"], p["R"] - p["tt"]
    # iron tyre: crowned, a hair out of true, with bolt heads staggered along the tread and one weld
    n = 220
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    sec = tyre_section(p)
    er = np.stack([np.cos(th), np.zeros(n), np.sin(th)], 1)
    wob = 0.0007 * np.sin(2 * th + ph) + 0.0003 * np.sin(5 * th + 2 * ph) + 0.0002 * rg.normal(size=n).cumsum() / 12
    S = er[:, None] * (sec[None, :, 0] + wob[:, None])[..., None] + np.array((0, 1.0, 0)) * sec[None, :, 1, None]
    g.loft(S, "iron", IRON2 * np.array(1.6), wrap=True)
    nb = int(2 * math.pi * R / 0.115)
    for j in range(nb):
        t = ph + (j + 0.5) * 2 * math.pi / nb
        e, a = np.array((math.cos(t), 0, math.sin(t))), (0.013 if j % 2 else -0.013)
        g.turn(e * (R - p["crown"] * (a / (p["tw"] / 2)) ** 2 + 0.0004) + np.array((0, a, 0)), e, [(0.0, 0.0006), (0.0062, 0.0006), (0.0078, 0.0), (0.0078, -0.003)], "iron", IRON, 8, caps=False)
    # felloes
    fw, fr0, fr1 = p["fw"], Ri - p["fd"], Ri - 0.0005
    cch = 0.004
    for k in range(nf):
        t0, t1 = ph + k * 2 * math.pi / nf + 0.0028, ph + (k + 1) * 2 * math.pi / nf - 0.0028
        t = np.linspace(t0, t1, 13)
        f0, f1 = fr0 * (1 + rg.normal(0, 0.003)), fr1
        sc = [(f0 + cch, -fw / 2), (f1 - cch, -fw / 2), (f1, -fw / 2 + cch), (f1, fw / 2 - cch), (f1 - cch, fw / 2), (f0 + cch, fw / 2), (f0, fw / 2 - cch), (f0, -fw / 2 + cch)]
        sc = np.array(sc)
        e = np.stack([np.cos(t), np.zeros(13), np.sin(t)], 1)
        g.loft(e[:, None] * sc[None, :, 0, None] + np.array((0, 1.0, 0)) * sc[None, :, 1, None], "varnish", tone(rg, paint, 0.1), caps=True)
        # a dowel head on the joint and one on the tread side of each felloe's middle
    # turned spokes, tenoned into nave and felloe
    r0, r1 = 0.045, fr0 + 0.016
    tt = np.linspace(0, 1, 11)
    for i in range(ns):
        t = ph + (i + 0.5) * 2 * math.pi / ns + rg.normal(0, 0.003)
        e = np.array((math.cos(t), 0, math.sin(t)))
        path = e[None] * (r0 + (r1 - r0) * tt)[:, None] + np.array((0, 1.0, 0)) * (-dish * (1 - tt))[:, None]
        rad = (p["spe"] + (p["sp0"] - p["spe"]) * (1 - tt) ** 1.5 + 0.004 * np.exp(-((tt - 0.17) / 0.035) ** 2) - 0.002 * np.exp(-((tt - 0.3) / 0.05) ** 2)) * (1 + rg.normal(0, 0.03))
        rad[-2:] = p["spe"] * 0.86
        g.tube(path, rad, "varnish", tone(rg, paint, 0.1), 10)
    # nave: turned oak, iron hoops, axle box
    yc, nl, rm, re = -dish, p["nave"], p["rmid"], p["rend"]
    ax = np.array((0, 1.0, 0))
    prof = [(re, -nl), (re + 0.003, -nl * 0.96), (re + 0.012, -nl * 0.76), (rm - 0.008, -nl * 0.4), (rm, -nl * 0.12), (rm, nl * 0.12), (rm - 0.008, nl * 0.4), (re + 0.012, nl * 0.76), (re + 0.003, nl * 0.96), (re, nl)]
    g.turn((0, yc, 0), ax, prof, "varnish", tone(rg, paint, 0.08), 22)
    for s in (-0.82 * nl, 0.84 * nl):
        r_in = float(np.interp(s, [q[1] for q in prof], [q[0] for q in prof]))
        g.turn((0, yc, 0), ax, [(r_in - 0.004, s - 0.013), (r_in + 0.005, s - 0.013), (r_in + 0.005, s + 0.013), (r_in - 0.004, s + 0.013)], "iron", IRON, 22)
    g.turn((0, yc, 0), ax, [(re * 0.7, nl * 0.9), (re * 0.92, nl * 0.9), (re * 0.8, nl * 1.0 + 0.012), (0.04, nl + 0.05), (0.043, nl + 0.09), (0.036, nl + 0.098)], "iron", IRON2, 18)
    ye = yc + nl + 0.098
    g.turn((0, yc, 0), ax, [(0.0, nl + 0.098), (0.034, nl + 0.098), (0.034, nl + 0.103), (0.019, nl + 0.103), (0.019, nl + 0.148), (0.0, nl + 0.148)], "iron", IRON, 14)
    # linch pin through the axle end, with its ring head
    ypin = yc + nl + 0.128
    g.tube([(0.0, ypin, 0.045), (0.0, ypin, 0.01), (0.0, ypin, -0.032)], [0.0058, 0.0048, 0.002], "iron", IRON2, 6)
    ang = np.linspace(0, 2 * math.pi, 18)
    g.tube(np.stack([0.011 * np.cos(ang), np.full(18, ypin), 0.054 + 0.011 * np.sin(ang)], 1), 0.0028, "iron", IRON2, 6)
    # flange bolts on the iron hoops are left to the hoops themselves; mud clinging to the felloes and tyre sides
    for j in range(int(p.get("lumps", 46))):
        t = -math.pi / 2 + rg.normal(0, 1.1) if rg.random() < 0.75 else rg.uniform(0, 2 * math.pi)
        e = np.array((math.cos(t), 0, math.sin(t)))
        s_ = rg.uniform(0.007, 0.026)
        kind = rg.random()
        if kind < 0.45:                                                   # caked on the felloe and tyre edges
            side = rg.choice([-1, 1])
            rr = rg.uniform(fr0 + 0.004, R - 0.002)
            pos = e * rr + np.array((0, side * (p["tw"] / 2 + s_ * 0.15 if rr > Ri else fw / 2), 0))
        elif kind < 0.8:                                                  # on a spoke, swallowing its section
            i = int(rg.integers(ns))
            tq = rg.uniform(0.25, 0.95)
            ts = ph + (i + 0.5) * 2 * math.pi / ns
            es = np.array((math.cos(ts), 0, math.sin(ts)))
            pos = es * (r0 + (r1 - r0) * tq) + np.array((0, -dish * (1 - tq), 0)) + np.array((0, rg.choice([-1, 1]) * 0.006, 0))
        else:                                                             # round the nave
            pos = np.array((rg.normal(0, 0.05), yc + rg.uniform(-nl, nl), rg.normal(0, 0.05)))
            pos = pos / max(np.linalg.norm(pos[[0, 2]]) / (rm * 0.95), 1.0) if np.linalg.norm(pos[[0, 2]]) > 0.01 else pos
        g.blob(pos, (s_ * rg.uniform(0.9, 1.5), s_ * rg.uniform(0.55, 1.0), s_ * rg.uniform(0.8, 1.2)), "mud", tone(rg, MUD, 0.2), int(rg.integers(1e6)), 0.3, nu=7, nv=5)
    g.mh = 0.95


# ------------------------------------------------------------------------------------------------ fitting a vehicle to the setts
def fit(spec, x0, y0, yaw, hz, wheels, half_track, pitch=0.0, sink=0.004):
    """Rig for a vehicle whose local frame has the ground at z = 0 under the axle, hub axis at height hz. `wheels` are two arrays
    of tyre points (left, right) in that frame; roll and height are solved so both tyres just meet the setts."""
    roll, dz = 0.0, 0.0
    for _ in range(10):
        R = Rz(yaw) @ Rx(roll) @ Ry(pitch)
        rig = Rig(R, np.array((x0, y0, hz + dz)) - R @ np.array((0, 0, hz)))
        g = []
        for P in wheels:
            W = rig.W(P)
            g.append(float((W[:, 2] - spec.height(W[:, 0], W[:, 1])).min()))
        roll -= (g[0] - g[1]) / (2 * half_track)
        dz -= (g[0] + g[1]) / 2 + sink
    return rig, roll


def ground_gap(spec, rig, P):
    W = rig.W(P)
    return float((W[:, 2] - spec.height(W[:, 0], W[:, 1])).min())


def ground_at(spec, x, y):
    return float(spec.height(np.array([x]), np.array([y]))[0])


def make_mud(spec):
    def mud(V, m, gain, reach):
        if m in ("glass", "glow", "mud", "stone"):
            return 0.0
        h = V[:, 2] - spec.height(V[:, 0], V[:, 1])
        n1 = st.vn(V[:, 0] * 5.3 + V[:, 2] * 3.1, V[:, 1] * 4.7 - V[:, 2] * 2.3, 11)
        n2 = st.vn(V[:, 0] * 23.0 + V[:, 1] * 17.0, V[:, 2] * 19.0 - V[:, 0] * 11.0, 17)
        base = np.clip((reach - h) / (reach * 0.8), 0, 1) ** 1.15
        spl = np.clip((n2 - 0.62) * 5, 0, 1) * np.clip((reach * 1.5 - h) / (reach * 0.9), 0, 1)       # flicks of spray higher up
        return np.clip(base * (0.4 + 1.3 * n1) * gain + spl * 0.8 * gain, 0, 1)
    return mud


# ------------------------------------------------------------------------------------------------ chassis pieces shared by both vehicles
def leaf_spring(g, c, along, leaves, k, w=0.05, t=0.0068, rg=None, col=STEEL, zstep=None):
    """Semi-elliptic spring of separate leaves; `along` is "x" or "y"; the master leaf's centreline is z = c_z + k * s^2 (smile when k > 0).
    leaves = [lengths, longest first]. The leaves are nested; each is tapered at the ends. Returns the master leaf's end points."""
    rg = rg or np.random.default_rng(1)
    c = np.asarray(c, float)
    step = zstep or t * 1.12
    ends = None
    for j, L in enumerate(leaves):
        s = np.linspace(-L / 2, L / 2, 19)
        z = k * s ** 2 - j * step + rg.normal(0, 0.0003)
        P = np.stack([s, np.zeros_like(s), z], 1) if along == "x" else np.stack([np.zeros_like(s), s, z], 1)
        taper = 0.78 + 0.22 * np.clip(1 - (np.abs(s) / (L / 2)) ** 6, 0, 1)
        w_ = w * (1 - 0.02 * j)
        if along == "x":
            g.bar(P + c, w_, t, "iron", tone(rg, col, 0.1), up=(0, 0, 1), taper=taper)
        else:
            g.bar(P + c, w_, t, "iron", tone(rg, col, 0.1), up=(0, 0, 1), taper=taper)
        if j == 0:
            ends = (P[0] + c, P[-1] + c)
    return ends


def bolt(g, p, axis, r=0.011, h=0.008, col=IRON2, seg=6, shank=0.0):
    """A hex-headed bolt / nut at p pointing along axis."""
    prof = [(0.0, 0.0), (r, 0.0), (r, h), (r * 0.8, h * 1.15), (0.0, h * 1.15)]
    g.turn(p, axis, prof, "iron", col, seg)
    if shank:
        g.turn(np.asarray(p) - _unit(axis) * shank, axis, [(0.0, 0.0), (r * 0.45, 0.0), (r * 0.45, shank), (0.0, shank)], "iron", col, 6)


def strap(g, pts, w, m="leather", col=LEATHER, t=0.005, buckle=None, holes=0, up=(0, 0, 1), rg=None):
    """A leather strap through 3D points: real thickness, stitched edge lines, optional iron buckle at the end with a tongue and keeper,
    and a row of punched holes near the other end."""
    rg = rg or np.random.default_rng(3)
    P = curve(pts, 8) if len(pts) > 2 else np.asarray(pts, float)
    g.bar(P, w, t, m, tone(rg, col, 0.1), up=up, c=0.3)
    T = _unit(P[-1] - P[-2])
    if holes:
        T0 = _unit(P[1] - P[0])
        N1 = _unit(np.cross(T0, up))
        for i in range(holes):
            q = P[0] + T0 * (0.05 + 0.032 * i) + np.cross(N1, T0) * (t / 2 + 0.0004)
            g.turn(q, np.cross(N1, T0), [(0.0, 0.0), (0.0042, 0.0), (0.0042, 0.0006), (0.0, 0.0006)], m, (0.01, 0.006, 0.004), 8)
    if buckle:
        N1 = _unit(np.cross(T, up))
        N2 = np.cross(N1, T)
        e = P[-1]
        bw = w + 0.012
        for sgn in (-1, 1):
            g.tube([e + N1 * sgn * bw / 2 - T * 0.004, e + N1 * sgn * bw / 2 + T * 0.034], 0.0026, "iron", IRON2, 6)
        g.tube([e - N1 * bw / 2 + T * 0.034, e + N1 * bw / 2 + T * 0.034], 0.0026, "iron", IRON2, 6)
        g.tube([e - N1 * bw / 2 - T * 0.004, e + N1 * bw / 2 - T * 0.004], 0.0028, "iron", IRON2, 6)
        g.tube([e - T * 0.004 + N2 * 0.002, e + T * 0.03 + N2 * 0.002], 0.002, "iron", IRON2, 5)
        # keeper loop
        g.bar([e - T * 0.06 - N1 * (w / 2 + 0.002), e - T * 0.06 + N1 * (w / 2 + 0.002)], 0.012, t * 2.6, m, tone(rg, col, 0.05), up=up)


# ------------------------------------------------------------------------------------------------ the hansom: body
# Forder's hansom, side view (x forward from the axle, z from the ground): a short tall body hung between the wheels, its floor at
# ZF and its roof crown at 2.25; below the waist ZW the sloping apron doors close it, above it the front is open and the edge of
# each side panel sweeps from the roof to the waist in the S-curve SC.
BLACK = (0.012, 0.0175, 0.016)
CLARET = (0.27, 0.032, 0.026)
OCHRE = (0.5, 0.36, 0.1)
BUFF = (0.17, 0.155, 0.13)
OXBLOOD = (0.25, 0.07, 0.05)
ZB, ZF, ZW, ZT, XR = 0.46, 0.492, 1.22, 2.10, -0.57
WIN = (-0.335, -0.035, 1.455, 1.755)                  # the side light: x0, x1, z0, z1
SC = curve([(0.55, 2.10), (0.42, 2.01), (0.305, 1.87), (0.235, 1.70), (0.225, 1.55), (0.285, 1.425), (0.40, 1.365), (0.515, 1.325), (0.595, 1.275), (0.637, 1.22)], 12)
LAMP = (0.44, 0.662, 1.17)                            # foot of the left lamp's stem


def ys(z):
    """Half width of the body: turned under to the floor, 1.15 m at the waist, a hair narrower at the roof."""
    z = np.asarray(z, float)
    return 0.42 + 0.155 * smooth((z - 0.46) / 0.5) - 0.02 * smooth((z - 1.2) / 0.9)


def xd(z):
    """The front below the waist: the line of the apron doors, bowed and sloping back."""
    return 0.83 - 0.193 * np.clip((np.asarray(z, float) - 0.46) / 0.76, 0, 1) ** 1.6


def xf(z):
    z = np.asarray(z, float)
    return np.where(z < ZW, xd(z), np.interp(z, SC[::-1, 1], SC[::-1, 0]))


def xr(z):
    q = np.clip((0.60 - np.asarray(z, float)) / 0.14, 0, 1)
    return XR + 0.09 * (1 - np.sqrt(np.maximum(1 - q * q, 0)))


def side_surf(sg, xa=xr, xb=xf, z0=None, z1=None):
    """A piece of side panel between the lines xa(z) and xb(z); its normal points out of the cab."""
    z0, z1 = ZB if z0 is None else z0, ZT if z1 is None else z1

    def S(u, v):
        z = z0 + (z1 - z0) * v
        t = 1 - u if sg > 0 else u
        a, b = xa(z), xb(z)
        return np.stack([a + (b - a) * t, sg * ys(z) + 0 * u, z + 0 * u], -1)
    return S


def rear(u, v):
    """The back panel, bowed 30 mm in plan, its head cut to the roof."""
    yn = 1 - 2 * u
    top = roof_z(XR + 0 * yn, yn * 0.544 / 0.60) - 0.014
    z = ZB + (top - ZB) * v
    return np.stack([xr(z) - 0.03 * (1 - yn ** 2), yn * (ys(z) - 0.008), z], -1)


def xback(y, z):
    return float(xr(z) - 0.03 * (1 - min(1.0, abs(y) / float(ys(z))) ** 2))


def leaf(y0, y1, z0, z1, off=0.0):
    """A piece of the door surface between y0 < y1, standing `off` proud of it."""
    def S(u, v):
        z = z0 + (z1 - z0) * v
        return np.stack([xd(z) + off + 0 * u, y0 + (y1 - y0) * u, z + 0 * u], -1)
    return S


def roof_z(x, yy):
    ridge = 2.25 - 0.075 * np.clip((np.asarray(x) + 0.05) / 0.70, 0, 1) ** 2 - 0.05 * np.clip((-0.05 - np.asarray(x)) / 0.60, 0, 1) ** 2
    return 2.10 + (ridge - 2.10) * (1 - np.abs(yy) ** 2.3)


def roof(u, v):
    x, yy = -0.645 + 1.305 * u, 2 * v - 1
    return np.stack([x + 0 * yy, 0.60 * yy + 0 * x, roof_z(x + 0 * yy, yy)], -1)


def ribbon(g, S, uv, w, col, m="paint", lift=0.0012):
    """A thin painted line following a polyline of (u, v) points on surface S."""
    uv = np.asarray(uv, float)
    P = S(uv[:, 0], uv[:, 1])
    e = 1e-4
    du = S(np.minimum(uv[:, 0] + e, 1), uv[:, 1]) - S(np.maximum(uv[:, 0] - e, 0), uv[:, 1])
    dv = S(uv[:, 0], np.minimum(uv[:, 1] + e, 1)) - S(uv[:, 0], np.maximum(uv[:, 1] - e, 0))
    n = _unit(np.cross(du, dv))
    T = _unit(np.gradient(P, axis=0))
    B = _unit(np.cross(n, T))
    P = P + n * lift
    g.grid(np.stack([P + B * w / 2, P - B * w / 2], 0), m, col)


def scratches(g, S, rg, count, u=(0.05, 0.95), v=(0.1, 0.9), L=(0.02, 0.16)):
    """Fine scratches in the varnish, lying on the surface itself."""
    for _ in range(count):
        a, b, l_ = rg.uniform(*u), rg.uniform(*v), rg.uniform(*L)
        t = np.linspace(-0.5, 0.5, 6)
        uv = np.stack([np.clip(a + t * l_, 0.01, 0.99), np.clip(b + t * l_ * rg.normal(0, 0.12) + 0.002 * np.sin(t * 5), 0.01, 0.99)], 1)
        ribbon(g, S, uv, rg.uniform(0.0007, 0.0018), tone(rg, (0.1, 0.092, 0.08), 0.25), lift=0.0005)


def hansom_body(g, rg):
    """Shell of the cab, in its own frame. Everything overlaps its neighbours so no light shows through a seam."""
    wx0, wx1, wz0, wz1 = WIN
    blk = tone(rg, BLACK, 0.04)

    def k(c):
        return lambda z: c + 0 * np.asarray(z, float)
    for sg in (1, -1):
        for xa, xb, z0, z1, nu, nv in ((xr, xf, ZB, wz0, 30, 66), (xr, k(wx0), wz0, wz1, 8, 12), (k(wx1), xf, wz0, wz1, 10, 20), (xr, xf, wz1, ZT, 24, 24)):
            g.slab(side_surf(sg, xa, xb, z0, z1), nu, nv, 0.026, "varnish", blk, "cloth", BUFF, me="varnish")
        # painted lines: round the lower panel, and following the sweep of the opening; a half-round bead on its edge and at the waist
        S = side_surf(sg)

        def uv(x, z, sg=sg):
            x, z = np.asarray(x, float), np.asarray(z, float)
            t = (x - xr(z)) / (xf(z) - xr(z))
            return np.stack([1 - t if sg > 0 else t, (z - ZB) / (ZT - ZB)], 1)
        zz = np.linspace(0.66, 1.17, 14)
        loop = np.vstack([np.stack([np.linspace(XR + 0.05, float(xd(1.17)) - 0.05, 16), np.full(16, 1.17)], 1), np.stack([xd(zz[::-1]) - 0.05, zz[::-1]], 1),
                          np.stack([np.linspace(float(xd(0.66)) - 0.05, XR + 0.05, 16), np.full(16, 0.66)], 1), np.stack([np.full(8, XR + 0.05), np.linspace(0.66, 1.17, 8)], 1)])
        for a, b in ((0, 16), (16, 30), (30, 46), (46, 54)):
            ribbon(g, S, uv(loop[a:b, 0], loop[a:b, 1]), 0.0045, OCHRE, lift=0.0007)
        sw = SC[4:-14]
        tn = _unit(np.gradient(sw, axis=0))
        ins = sw + 0.04 * np.stack([tn[:, 1], -tn[:, 0]], 1)
        ribbon(g, S, uv(ins[:, 0], ins[:, 1]), 0.0045, OCHRE, lift=0.0007)
        ze = np.linspace(1.2, ZB, 20)
        edge = np.vstack([SC, np.stack([xd(ze), ze], 1)])
        g.tube(np.stack([edge[:, 0], sg * (ys(edge[:, 1]) - 0.006), edge[:, 1]], 1), 0.0125, "varnish", blk, 10)
        for z, rr in ((ZW, 0.0095), (0.50, 0.0075)):
            x = np.linspace(float(xr(z)), float(xd(z)), 24)
            g.tube(np.stack([x, np.full(24, sg * (float(ys(z)) + 0.001)), np.full(24, z)], 1), rr, "varnish", blk, 8)
        z = np.linspace(ZB, 2.09, 30)
        g.tube(np.stack([xr(z) - 0.001, sg * (ys(z) - 0.004), z], 1), 0.0115, "varnish", blk, 8)                              # the back corner bead
        scratches(g, side_surf(sg, xr, xf, 0.95, 1.2), rg, 26)
        # the side light: brass frame, glass, and inside it a spring blind on its roller, half drawn
        yy = float(ys((wz0 + wz1) / 2))
        for (a0, a1, b0, b1) in ((wx0 - 0.016, wx1 + 0.016, wz0 - 0.016, wz0 + 0.003), (wx0 - 0.016, wx1 + 0.016, wz1 - 0.003, wz1 + 0.016), (wx0 - 0.016, wx0 + 0.003, wz0, wz1), (wx1 - 0.003, wx1 + 0.016, wz0, wz1)):
            g.bx(a0, a1, *sorted((sg * (yy - 0.018), sg * (yy + 0.009))), b0, b1, "brass", tone(rg, BRASS, 0.1), 0.0035)
        yg = sg * (yy - 0.010)
        g.sheet(np.array([[(wx0, yg, wz0), (wx0, yg, wz1)], [(wx1, yg, wz0), (wx1, yg, wz1)]]), "glass", (1, 1, 1), toward=(0.0, sg * 3, 1.6))
        yb = yy - 0.036
        g.turn((wx0 - 0.02, sg * yb, wz1 + 0.012), (1, 0, 0), [(0.0, 0.0), (0.013, 0.0), (0.013, wx1 - wx0 + 0.04), (0.0, wx1 - wx0 + 0.04)], "wood", tone(rg, OAK, 0.1), 12)
        drop = 0.135 if sg > 0 else 0.17

        def blind(u, v, sg=sg, drop=drop, yb=yb):
            x = wx0 - 0.012 + (wx1 - wx0 + 0.024) * u
            zc = wz1 + 0.012 - drop * (1 - v)
            return np.stack([x, sg * (yb + 0.003 * np.sin(u * 14 + v * 4) * (1 - v)) + 0 * u, zc + 0.004 * np.sin(u * 9) * (1 - v)], -1)
        g.slab(blind, 22, 9, 0.0016, "cloth", tone(rg, (0.16, 0.12, 0.06), 0.08))
        zl = wz1 + 0.012 - drop
        g.turn((wx0 - 0.012, sg * yb, zl), (1, 0, 0), [(0.0, 0.0), (0.0055, 0.0), (0.0055, wx1 - wx0 + 0.024), (0.0, wx1 - wx0 + 0.024)], "wood", tone(rg, OAK, 0.1), 8)
        xm = (wx0 + wx1) / 2
        g.tube([(xm, sg * yb, zl), (xm, sg * yb, zl - 0.045)], 0.0016, "rope", (0.3, 0.2, 0.08), 5)
        g.turn((xm, sg * yb, zl - 0.08), (0, 0, 1), [(0.0, 0.0), (0.0075, 0.0), (0.006, 0.026), (0.004, 0.036), (0.0, 0.038)], "rope", (0.32, 0.2, 0.07), 10)
        # a brass grab handle beside the opening
        hx = ((0.165, 1.50), (0.175, 1.72))
        y0 = float(ys(1.6))
        g.tube(curve([(0.165, sg * y0, 1.50), (0.165, sg * (y0 + 0.035), 1.512), (0.160, sg * (y0 + 0.045), 1.57), (0.165, sg * (y0 + 0.045), 1.65), (0.175, sg * (y0 + 0.035), 1.71), (0.175, sg * y0, 1.722)], 5), 0.0075, "brass", tone(rg, BRASS, 0.08), 8)
        for hx_, hz in hx:
            g.turn((hx_, sg * (y0 - 0.001), hz), (0, sg, 0), [(0.0, 0.0), (0.018, 0.0), (0.018, 0.003), (0.01, 0.006), (0.0, 0.006)], "brass", tone(rg, BRASS, 0.1), 12)
    # back panel with its lines and scratches
    g.slab(rear, 16, 44, 0.026, "varnish", blk, "cloth", BUFF, me="varnish")
    for v in (0.12, 0.43):
        ribbon(g, rear, [(u, v) for u in np.linspace(0.05, 0.95, 18)], 0.0045, OCHRE, lift=0.0007)
    for u in (0.05, 0.95):
        ribbon(g, rear, [(u, v) for v in np.linspace(0.12, 0.43, 12)], 0.0045, OCHRE, lift=0.0007)
    scratches(g, rear, rg, 34, v=(0.2, 0.62))
    # roof: black painted canvas on boards, a gutter bead round the edge, a bowed rail under its front
    ROOFC = tone(rg, (0.014, 0.014, 0.014), 0.05)
    g.slab(roof, 44, 34, 0.03, "paint", ROOFC, "cloth", (0.18, 0.17, 0.145), me="paint")
    x = np.linspace(-0.645, 0.66, 34)
    for s in (1, -1):
        g.tube(np.stack([x, np.full(34, s * 0.60), roof_z(x, np.ones(34)) - 0.012], 1), 0.0135, "paint", ROOFC, 8)
    yv = np.linspace(-1, 1, 34)
    for xe in (-0.645, 0.66):
        g.tube(np.stack([np.full(34, xe), 0.60 * yv, roof_z(np.full(34, xe), yv) - 0.012], 1), 0.0135, "paint", ROOFC, 8)
    yv = np.linspace(-0.93, 0.93, 26)
    g.bar(np.stack([np.full(26, 0.575), 0.60 * yv, roof_z(np.full(26, 0.575), yv) - 0.052], 1), 0.04, 0.05, "varnish", blk, up=(0, 0, 1))
    # the folding glass, stowed flat under the roof on two brass runners, held by straps
    for s in (1, -1):
        g.bx(-0.10, 0.415, *sorted((s * 0.494, s * 0.535)), 2.012, 2.024, "brass", tone(rg, BRASS, 0.1), 0.003)
        strap(g, [(0.17, s * 0.40, 2.155), (0.17, s * 0.385, 2.06), (0.17, s * 0.33, 2.013), (0.17, s * 0.22, 2.011)], 0.024, buckle=True, holes=0, up=(1, 0, 0), rg=rg)
    for i, (x0, x1) in enumerate(((-0.07, 0.37), (-0.04, 0.40))):
        z0 = 2.024 + 0.026 * i
        for a0, a1, b0, b1 in ((x0, x0 + 0.032, -0.512, 0.512), (x1 - 0.032, x1, -0.512, 0.512), (x0, x1, -0.512, -0.48), (x0, x1, 0.48, 0.512), (x0, x1, -0.014, 0.014)):
            g.bx(a0, a1, b0, b1, z0, z0 + 0.022, "varnish", tone(rg, (0.05, 0.022, 0.012), 0.08), 0.003)
        g.sheet(np.array([[(x0, -0.49, z0 + 0.011), (x0, 0.49, z0 + 0.011)], [(x1, -0.49, z0 + 0.011), (x1, 0.49, z0 + 0.011)]]), "glass", (1, 1, 1), toward=(0.3, 0, 0))
    for yq in (-0.36, 0.36):
        g.turn((-0.055, yq - 0.03, 2.048), (0, 1, 0), [(0.0, 0.0), (0.008, 0.0), (0.008, 0.06), (0.0, 0.06)], "brass", tone(rg, BRASS, 0.1), 10)
    # floor boards and the toe-board under the doors, with the post behind each door's hinge
    yb = np.linspace(-0.42, 0.42, 12)
    for i in range(11):
        g.bx(-0.45 + rg.uniform(-0.004, 0.004), 0.82, yb[i] + 0.002, yb[i + 1] - 0.002, ZB - 0.005, ZF + rg.normal(0, 0.0006), "wood", tone(rg, ASH, 0.12), 0.0025)
    g.slab(leaf(-0.425, 0.425, ZB, 0.515, -0.004), 12, 4, 0.03, "varnish", blk, "cloth", BUFF, me="varnish")
    for s in (1, -1):
        zq = np.linspace(ZB + 0.01, ZW - 0.004, 18)
        g.bar(np.stack([xd(zq) - 0.032, s * (ys(zq) - 0.036), zq], 1), 0.036, 0.04, "varnish", blk, up=(1, 0, 0))
    for s in (1, -1):
        door(g, rg, s)
    # the licence plate on the back, screwed to a varnished board
    zp, ox, mg = 0.92, XR - 0.054, g.mg
    g.mg = 0.35                                       # the law wants it wiped
    g.bx(XR - 0.054, XR - 0.018, -0.14, 0.14, zp - 0.12, zp + 0.12, "varnish", blk, 0.01)
    ang = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    for rx, rz, cl, dd in ((0.115, 0.092, (0.55, 0.53, 0.46), 0.0), (0.102, 0.08, (0.62, 0.6, 0.53), 0.0015)):
        V = np.concatenate([[(ox - 0.003 - dd, 0.0, zp)], np.stack([np.full(40, ox - 0.003 - dd), rx * np.cos(ang), zp + rz * np.sin(ang)], 1)])
        g.add(V, np.stack([np.zeros(40, int), 1 + (np.arange(40) + 1) % 40, 1 + np.arange(40)], 1), "enamel", cl)
    th = np.linspace(0, 2 * math.pi, 41)
    g.tube(np.stack([np.full(41, ox - 0.002), 0.115 * np.cos(th), zp + 0.092 * np.sin(th)], 1), 0.0035, "enamel", (0.012, 0.012, 0.012), 6)
    g.label("5817", (ox - 0.0055, 0.0, zp + 0.002), (0, -1, 0), (0, 0, 1), (-1, 0, 0), 0.055, "enamel", (0.012, 0.012, 0.012), bold=0.02, depth=0.0016, seed=5)
    g.label("LONDON", (ox - 0.0055, 0.0, zp + 0.05), (0, -1, 0), (0, 0, 1), (-1, 0, 0), 0.016, "enamel", (0.012, 0.012, 0.012), depth=0.001, seed=6)
    for a in (-0.122, 0.122):
        for b in (zp - 0.1, zp + 0.1):
            g.turn((ox + 0.0005, a, b), (-1, 0, 0), [(0.0, 0.0), (0.0065, 0.0), (0.0065, 0.0025), (0.0, 0.0035)], "brass", tone(rg, BRASS, 0.1), 10)
    g.mg = mg


def door(g, rg, s):
    """One bowed knee door: panelled leaf with a raised frame, brass straps, knob and a padded top roll (s = +1 left, -1 right)."""
    blk = tone(rg, BLACK, 0.04)
    z0, z1 = 0.52, 1.212

    def L(a0, a1, b0, b1, off):
        """A piece whose hinge side follows the turn-under of the body; a = 0 at the meeting edge, 1 at the hinge."""
        def S(u, v):
            z = b0 + (b1 - b0) * v
            w = ys(z) - 0.018
            y = 0.004 + (w - 0.004) * (a0 + (a1 - a0) * (u if s > 0 else 1 - u))
            return np.stack([xd(z) + off + 0 * u, s * y, z + 0 * u], -1)
        return S
    g.slab(L(0, 1, z0, z1, 0.0), 10, 24, 0.022, "varnish", blk, "leather", OXBLOOD, me="varnish")
    for a0, a1, b0, b1 in ((0, 0.11, z0, z1), (0.89, 1, z0, z1), (0.11, 0.89, z0, z0 + 0.065), (0.11, 0.89, z1 - 0.065, z1)):
        g.slab(L(a0, a1, b0, b1, 0.009), 5, 18 if b1 - b0 > 0.1 else 4, 0.012, "varnish", blk)
    for a0, a1, b0, b1 in ((0.16, 0.84, z0 + 0.095, z0 + 0.099), (0.16, 0.84, z1 - 0.099, z1 - 0.095), (0.16, 0.169, z0 + 0.095, z1 - 0.095), (0.831, 0.84, z0 + 0.095, z1 - 0.095)):
        g.slab(L(a0, a1, b0, b1, 0.0008), 6, 14, 0.001, "paint", OCHRE)
    zt = np.full(12, z1 + 0.004)
    g.tube(np.stack([xd(zt) - 0.008, s * np.linspace(0.008, 0.545, 12), zt], 1), 0.017, "leather", tone(rg, LEATHER, 0.08), 10)
    for zz in (z0 + 0.11, z1 - 0.11):
        w = float(ys(zz)) - 0.018
        x, n = float(xd(zz)) + 0.0105, np.array((1.0, 0, 0.25))
        g.bar([(x, s * (w - 0.17), zz), (x, s * (w - 0.08), zz), (x, s * (w + 0.004), zz)], 0.03, 0.004, "brass", tone(rg, BRASS, 0.1), up=n, taper=[0.75, 0.9, 1.0])
        for aa in (0.04, 0.145):
            g.turn((x + 0.0015, s * (w - aa), zz), n, [(0.0, 0.0), (0.0065, 0.0), (0.0065, 0.003), (0.0, 0.004)], "brass", tone(rg, BRASS, 0.1), 8)
        g.turn((x - 0.001, s * (w + 0.006), zz - 0.025), (-0.25, 0, 1), [(0.0, 0.0), (0.0095, 0.0), (0.0095, 0.05), (0.0, 0.05)], "brass", tone(rg, BRASS, 0.1), 12)
    g.turn((float(xd(1.0)) + 0.0085, s * 0.036, 1.0), (1, 0, 0.3), [(0.0, 0.0), (0.016, 0.0), (0.016, 0.004), (0.009, 0.009), (0.009, 0.016), (0.016, 0.022), (0.013, 0.03), (0.0, 0.033)], "brass", tone(rg, BRASS, 0.1), 14)


# ------------------------------------------------------------------------------------------------ the hansom: seat, driver's perch, rails, lamps
def tufted(g, o, A, B, N, size, pitch, bulge, col, toward, div=8):
    """A buttoned leather cushion: diamond-tufted skin on a rectangle at o spanned by A, B (unit), standing out along N."""
    step = pitch / div                                                                     # the folds run through the mesh points
    u, v = (np.append(np.arange(0, s - step * 0.3, step), s) for s in size)
    U, V = np.meshgrid(u, v, indexing="ij")
    a, b = math.pi * (U + V) / (2 * pitch), math.pi * (U - V) / (2 * pitch)
    edge = smooth(np.minimum(np.minimum(U, size[0] - U), np.minimum(V, size[1] - V)) / 0.05)
    h = bulge * (np.abs(np.cos(a)) * np.abs(np.cos(b))) ** 0.55 * (0.25 + 0.75 * edge) + 0.012 * edge
    P = np.asarray(o) + U[..., None] * np.asarray(A) + V[..., None] * np.asarray(B) + h[..., None] * np.asarray(N)
    shade = (0.8 + 0.35 * (h / (bulge + 0.012)))[..., None]
    nu, nv = P.shape[:2]
    q = np.arange(nu * nv).reshape(nu, nv)
    c00, c10, c11, c01 = (w.ravel() for w in (q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]))
    um, vm = (U[:-1, :-1] + U[1:, 1:]) / 2, (V[:-1, :-1] + V[1:, 1:]) / 2
    anti = (np.abs(np.cos(math.pi * (um + vm) / (2 * pitch))) < np.abs(np.cos(math.pi * (um - vm) / (2 * pitch)))).ravel()[:, None]
    F = np.concatenate([np.where(anti, np.stack([c00, c10, c01], 1), np.stack([c00, c10, c11], 1)), np.where(anti, np.stack([c10, c11, c01], 1), np.stack([c00, c11, c01], 1))])
    if np.cross(A, B) @ (np.asarray(toward, float) - P.reshape(-1, 3).mean(0)) < 0:
        F = F[:, ::-1]
    g.add(P, F, "leather", (np.asarray(col) * shade).reshape(-1, 3))
    for i in range(int(size[0] / pitch) + 1):                                             # a button in every hollow where the folds cross
        for j in range(int(size[1] / pitch) + 1):
            x, y = i * pitch, j * pitch
            if (i + j) % 2 == 1 and 0.04 < x < size[0] - 0.04 and 0.04 < y < size[1] - 0.04:
                q = np.asarray(o) + x * np.asarray(A) + y * np.asarray(B) + 0.013 * np.asarray(N)
                g.turn(q, N, [(0.0, 0.0), (0.0085, 0.0), (0.0085, 0.0014), (0.005, 0.0036), (0.0, 0.004)], "leather", np.asarray(col) * 0.8, 8)


def hansom_interior(g, rg):
    """A seat for two at 0.95 m: box, deep buttoned cushion and back, padded sides, mat."""
    LE, blk, mg = np.array(OXBLOOD), tone(rg, BLACK, 0.05), g.mg
    g.mg = 0.0                                                                             # no wheel throws mud in here
    g.bx(-0.50, -0.03, -0.46, 0.46, ZF - 0.004, 0.70, "varnish", blk, 0.006)
    g.bx(-0.55, -0.015, -0.49, 0.49, 0.69, 0.79, "varnish", blk, 0.006)
    g.bx(-0.55, -0.015, -0.53, 0.53, 0.78, 0.845, "varnish", blk, 0.006)
    g.bx(-0.54, 0.02, -0.535, 0.535, 0.84, 0.90, "leather", LE * 0.85, 0.022)                          # the cushion's body and its rolled front
    g.turn((0.016, -0.535, 0.885), (0, 1, 0), [(0.0, 0.0), (0.03, 0.004), (0.036, 0.02), (0.036, 1.05), (0.03, 1.066), (0.0, 1.07)], "leather", LE * 0.95, 14)
    tufted(g, (-0.50, -0.53, 0.898), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.52, 1.06), 0.106, 0.04, LE, (0.0, 0, 3.0))
    tufted(g, (-0.485, -0.53, 0.93), _unit((-0.06, 0, 1.0)), (0, 1, 0), _unit((1.0, 0, 0.06)), (0.86, 1.06), 0.106, 0.042, LE, (3.0, 0, 1.3))
    g.tube([(-0.525, -0.53, 1.795), (-0.525, 0.0, 1.795), (-0.525, 0.53, 1.795)], 0.018, "leather", LE * 0.9, 10)
    for s in (1, -1):
        g.bx(-0.50, 0.10, *sorted((s * 0.515, s * 0.553)), 0.90, 1.21, "leather", LE * 0.85, 0.012)
        tufted(g, (-0.49, s * 0.516, 0.94), (1, 0, 0), (0, 0, 1), (0, -s, 0), (0.58, 0.265), 0.0966, 0.026, LE, (0, -s * 3, 1.0))
        g.bx(-0.48, 0.20, *sorted((s * 0.47, s * 0.552)), 1.205, 1.25, "leather", LE * 0.9, 0.018)             # arm rest
    g.mg = mg * 0.5
    g.bx(0.0, 0.76, -0.40, 0.40, ZF - 0.001, ZF + 0.008, "cloth", (0.06, 0.05, 0.035), 0.002)
    g.obox([(0.60, 0.0, 0.565)], [(0.12, 0.36, 0.009)], Ry(-0.5), "wood", tone(rg, OAK, 0.1), 0.003)          # sloping foot-rest
    for s in (1, -1):
        g.bx(0.66, 0.69, *sorted((s * 0.30, s * 0.33)), ZF, 0.60, "wood", tone(rg, OAK, 0.1), 0.003)
    g.mg = mg


def perch(g, rg):
    """The dickey: a small sprung seat on two curved irons fixed to the back panel, its footboard, step-irons, and the rein irons."""
    for s in (1, -1):
        y = s * 0.20
        xb = xback(y, 1.3)
        path = curve([(xb - 0.006, y, 1.17), (xb - 0.007, y, 1.32), (xb - 0.05, y, 1.45), (xb - 0.17, y, 1.56), (xb - 0.31, y, 1.69), (xb - 0.385, y, 1.86), (xb - 0.36, y, 2.02), (xb - 0.335, y, 2.066)], 9)
        g.bar(path, 0.04, 0.017, "iron", tone(rg, IRON, 0.05), up=(0, 1, 0), taper=np.linspace(1.15, 0.85, len(path)))
        g.bx(xb - 0.011, xb + 0.012, y - 0.03, y + 0.03, 1.13, 1.37, "iron", IRON, 0.003)
        for z in (1.16, 1.25, 1.345):
            bolt(g, (xb - 0.011, y + s * 0.0205, z), (-1, 0, 0), 0.0085, 0.007)
        # the upper iron: from the back panel under the roof's edge out to the seat frame
        up = curve([(xb + 0.004, y, 1.93), (xb - 0.10, y, 1.945), (xb - 0.20, y, 2.00), (xb - 0.27, y, 2.05), (xb - 0.33, y, 2.066)], 7)
        g.bar(up, 0.032, 0.015, "iron", tone(rg, IRON, 0.05), up=(0, 1, 0))
        g.bx(xb - 0.009, xb + 0.012, y - 0.028, y + 0.028, 1.885, 1.975, "iron", IRON, 0.003)
        for z in (1.90, 1.962):
            bolt(g, (xb - 0.009, y + s * 0.0185, z), (-1, 0, 0), 0.0085, 0.007)
    X0, X1 = XR - 0.56, XR - 0.235                                    # the seat, back to front
    g.bx(X0, X1, -0.235, 0.235, 2.062, 2.078, "iron", tone(rg, IRON2, 0.05), 0.003)
    for xq in (X0 + 0.05, X1 - 0.05):
        for yq in (-0.17, 0.17):
            t = np.linspace(0, 1, 60)
            r_ = 0.026 - 0.006 * np.sin(math.pi * t)
            g.tube(np.stack([xq + r_ * np.cos(t * 8 * math.pi), yq + r_ * np.sin(t * 8 * math.pi), 2.078 + 0.058 * t], 1), 0.0036, "iron", STEEL, 6)
    g.bx(X0 - 0.01, X1 + 0.01, -0.25, 0.25, 2.134, 2.158, "wood", tone(rg, OAK, 0.1), 0.005)
    g.bx(X0, X1 + 0.012, -0.24, 0.24, 2.155, 2.195, "leather", tone(rg, LEATHER, 0.05), 0.02)
    tufted(g, (X0 + 0.012, -0.228, 2.192), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.31, 0.456), 0.0912, 0.018, np.array(LEATHER) * 1.2, (XR, 0, 9), div=7)
    rail = curve([(X1 - 0.01, 0.245, 2.145), (X1 - 0.025, 0.268, 2.26), (X1 - 0.09, 0.272, 2.325), (X0 + 0.06, 0.268, 2.37), (X0 - 0.045, 0.21, 2.43), (X0 - 0.075, 0.0, 2.455),
                  (X0 - 0.045, -0.21, 2.43), (X0 + 0.06, -0.268, 2.37), (X1 - 0.09, -0.272, 2.325), (X1 - 0.025, -0.268, 2.26), (X1 - 0.01, -0.245, 2.145)], 8)
    g.tube(rail, 0.0095, "iron", IRON, 8)
    for yq in (-0.2, 0.0, 0.2):
        zt, xt = (2.43, X0 - 0.045) if yq else (2.455, X0 - 0.075)
        g.tube(curve([(X0, yq, 2.146), (X0 - 0.018, yq, 2.2), (X0 - 0.03, yq * 1.03, 2.32), (xt, yq * 1.05, zt)], 5), 0.0075, "iron", IRON, 7)
    g.bar(curve([(X0 - 0.028, -0.205, 2.36), (X0 - 0.036, 0.0, 2.365), (X0 - 0.028, 0.205, 2.36)], 8), 0.085, 0.02, "leather", tone(rg, LEATHER, 0.05), up=(1, 0, 0.12), c=0.45)      # the padded back strap
    # footboard on the curved irons
    xb = xback(0, 1.65)
    g.bx(xb - 0.275, xb + 0.006, -0.27, 0.27, 1.685, 1.709, "wood", tone(rg, ASH, 0.1), 0.004)
    for i in range(4):
        g.bx(xb - 0.245 + i * 0.062, xb - 0.23 + i * 0.062, -0.25, 0.25, 1.709, 1.7145, "iron", tone(rg, IRON2, 0.1), 0.0015)
    for s in (1, -1):
        g.bar(curve([(xb + 0.01, s * 0.235, 1.60), (xb - 0.015, s * 0.235, 1.645), (xb - 0.12, s * 0.235, 1.68), (xb - 0.24, s * 0.235, 1.681)], 6), 0.024, 0.009, "iron", IRON, up=(0, 1, 0))
        bolt(g, (xb - 0.2, s * 0.235, 1.709), (0, 0, 1), 0.009, 0.004)
    # two step-irons on the near side, riveted to the back; a grab iron by the roof
    for z, y in ((0.74, 0.40), (1.22, 0.40)):
        xs_ = xback(y, z)
        g.bx(xs_ - 0.012, xs_ + 0.014, y - 0.028, y + 0.028, z - 0.085, z + 0.02, "iron", IRON, 0.003)
        for zz in (z - 0.068, z - 0.005):
            bolt(g, (xs_ - 0.012, y, zz), (-1, 0, 0), 0.0085, 0.007)
        g.bar(curve([(xs_ - 0.008, y, z - 0.07), (xs_ - 0.04, y, z - 0.05), (xs_ - 0.085, y, z - 0.012), (xs_ - 0.15, y, z - 0.006)], 6), 0.026, 0.012, "iron", IRON, up=(0, 1, 0))
        g.bx(xs_ - 0.165, xs_ - 0.06, y - 0.075, y + 0.075, z - 0.004, z + 0.007, "iron", tone(rg, IRON2, 0.1), 0.003)
        for i in range(6):
            g.bx(xs_ - 0.158, xs_ - 0.067, y - 0.068 + i * 0.025, y - 0.058 + i * 0.025, z + 0.007, z + 0.011, "iron", tone(rg, IRON2, 0.1), 0.0015)
    hy = 0.42
    xh = xback(hy, 1.7)
    g.tube(curve([(xh, hy, 1.52), (xh - 0.045, hy, 1.54), (xh - 0.055, hy, 1.62), (xh - 0.055, hy, 1.78), (xh - 0.045, hy, 1.86), (xh, hy, 1.88)], 5), 0.009, "iron", IRON, 8)
    for z in (1.52, 1.88):
        g.turn((xh + 0.002, hy, z), (-1, 0, 0), [(0.0, 0.0), (0.02, 0.0), (0.02, 0.004), (0.012, 0.008), (0.0, 0.008)], "iron", IRON, 12)
    # the trap in the roof through which the fare speaks to the driver
    zq = float(roof_z(np.array([-0.36]), np.array([0.0]))[0])
    g.obox([(-0.36, 0.0, zq - 0.002)], [(0.125, 0.135, 0.02)], Ry(-0.05), "paint", (0.016, 0.016, 0.016), 0.005)
    for yq in (-0.08, 0.08):
        g.turn((-0.232, yq - 0.02, zq + 0.016), (0, 1, 0), [(0.0, 0.0), (0.007, 0.0), (0.007, 0.04), (0.0, 0.04)], "brass", tone(rg, BRASS, 0.1), 10)
    g.turn((-0.455, 0.0, zq + 0.012), (0, 0, 1), [(0.0, 0.0), (0.013, 0.0), (0.013, 0.004), (0.006, 0.008), (0.006, 0.014), (0.012, 0.02), (0.0, 0.026)], "brass", tone(rg, BRASS, 0.1), 12)
    # rein irons on the roof, front and middle: a forged stand with two rings
    for xq, h in REIN_IRONS:
        z = float(roof_z(np.array([xq]), np.array([0.0]))[0])
        g.bx(xq - 0.03, xq + 0.03, -0.06, 0.06, z - 0.012, z + 0.007, "iron", IRON, 0.003)
        for yq in (-0.045, 0.045):
            bolt(g, (xq, yq, z + 0.007), (0, 0, 1), 0.008, 0.005)
        g.tube([(xq, 0, z), (xq, 0, z + h * 0.5), (xq, 0, z + h)], [0.012, 0.0085, 0.0075], "iron", IRON, 8)
        g.tube([(xq, -0.052, z + h), (xq, 0.052, z + h)], 0.0065, "iron", IRON, 8)
        a = np.linspace(0, 2 * math.pi, 22)
        for yq in (-0.052, 0.052):
            g.tube(np.stack([np.full(22, xq), yq + 0.024 * np.cos(a), z + h + 0.024 + 0.024 * np.sin(a)], 1), 0.004, "iron", IRON, 6)


REIN_IRONS = ((0.50, 0.125), (-0.06, 0.085))                   # x, height over the roof


def reins(g, rg):
    """Two reins left hitched to the seat rail, lying through the rein irons over the roof and down to the splashboard's rail."""
    z2, z1 = (float(roof_z(np.array([x]), np.array([0.0]))[0]) + h + 0.008 for x, h in REIN_IRONS)
    e = dash_top(0.0)
    for s in (1, -1):
        y = s * 0.052
        xa, za = XR - 0.265, 2.29
        P = curve([(xa - 0.012, s * 0.286, za - 0.02), (xa, s * 0.262, za + 0.026), (xa + 0.07, s * 0.20, za + 0.018), (-0.40, s * 0.085, 2.318), (-0.06, y, z1), (0.22, y, z2 - 0.022), (0.50, y, z2), (0.62, y * 1.05, z2 - 0.05),
                   (0.84, s * 0.065, 1.94), (1.02, s * 0.08, 1.62), (e[0] - 0.02, s * 0.09, e[2] + 0.07), (e[0], s * 0.09, e[2] + 0.014), (e[0] + 0.017, s * 0.09, e[2] - 0.012), (e[0] + 0.022, s * 0.093, e[2] - 0.10), (e[0] + 0.016, s * 0.097, e[2] - 0.17)], 7)
        g.bar(P, 0.019, 0.0036, "leather", tone(rg, LEATHER, 0.05) * 0.8, up=np.where(P[:, :1] > 0.62, np.array((1.0, 0, 0.3)), np.array((0, 0, 1.0))), c=0.3)


def cab_lamp(lit):
    """One brass side lamp in its own frame: front +x, z up from the base plate. -> VG (flame separate)."""
    g = VG(31 + lit)
    rg = g.rng
    B = tone(rg, BRASS, 0.05)
    g.bx(-0.115, 0.1, -0.09, 0.09, 0.0, 0.024, "brass", B, 0.006)
    g.bx(-0.12, 0.105, -0.096, 0.096, 0.02, 0.03, "brass", B, 0.004)
    lo, hi = (0.087, 0.066), (0.102, 0.078)
    zl, zh = 0.03, 0.262
    cx = -0.012
    cr = [(sx, sy) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    low = np.array([(cx + sx * lo[0], sy * lo[1], zl) for sx, sy in cr])
    high = np.array([(cx + sx * hi[0], sy * hi[1], zh) for sx, sy in cr])
    for i in range(4):
        k = (i + 1) % 4
        g.tube([low[i], high[i]], 0.0075, "brass", B, 6)
        if i != 2:
            fc = (low[i] + low[k] + high[i] + high[k]) / 4
            g.sheet(np.array([[low[i], high[i]], [low[k], high[k]]]), "glass", (1, 1, 1), toward=fc + (fc - np.array((cx, 0, 0.15))) * 2)
    g.bx(-0.105, -0.094, -0.07, 0.07, zl, zh, "brass", tone(rg, BRASS, 0.06) * 0.8, 0.003)               # reflector back
    for a, b in ((zl + 0.0, zl + 0.012), (zh - 0.012, zh)):
        for i in range(4):
            k = (i + 1) % 4
            p0, p1 = (low[i] if a < 0.1 else high[i]), (low[k] if a < 0.1 else high[k])
            g.tube([p0, p1], 0.0065, "brass", B, 6)
    sc = [(0.104, 0.080, zh), (0.112, 0.088, zh + 0.006), (0.108, 0.084, zh + 0.012), (0.056, 0.044, zh + 0.052), (0.05, 0.04, zh + 0.058)]
    S = np.array([[(cx + sx * a, sy * b, z) for sx, sy in cr] for a, b, z in sc])
    g.loft(S, "brass", B, caps=True)
    g.turn((cx, 0, zh + 0.052), (0, 0, 1), [(0.0, 0.0), (0.03, 0.0), (0.034, 0.008), (0.03, 0.03), (0.036, 0.04), (0.04, 0.047), (0.012, 0.055), (0.0, 0.06)], "brass", B, 14)
    g.turn((cx, 0, 0.03), (0, 0, 1), [(0.0, 0.0), (0.016, 0.0), (0.016, 0.07), (0.011, 0.07), (0.011, 0.0), (0.0, 0.0)], "brass", tone(rg, (0.55, 0.5, 0.38), 0.05), 12)
    # candle in its socket
    g.turn((cx, 0, 0.03), (0, 0, 1), [(0.0, 0.0), (0.0105, 0.0), (0.0105, 0.1), (0.0, 0.1)], "cloth", (0.5, 0.46, 0.34), 10)
    # front lens boss, hinge pins on the door side
    g.turn((cx + lo[0] + 0.01, 0.0, 0.14), (1, 0, 0), [(0.0, 0.0), (0.012, 0.0), (0.012, 0.004), (0.0, 0.004)], "brass", B, 12)
    # scroll bracket under the lamp, to the post
    g.tube([(-0.115, 0.0, 0.012), (-0.2, 0.0, -0.01), (-0.205, 0.0, -0.06), (-0.17, 0.0, -0.075)], 0.0085, "iron", IRON, 8)
    return g


def flame_mesh():
    g = VG(7)
    zz, w = np.array([0, 0.012, 0.03, 0.05, 0.065]), np.array([0.004, 0.011, 0.016, 0.012, 0.002])
    U, I = np.meshgrid(np.linspace(-1, 1, 7), np.arange(5), indexing="ij")
    C = np.array([(0.5, 0.6, 1.5), (9, 5, 2), (30, 17, 6), (26, 14, 5), (10, 5, 1.6)])[I]
    for turn_ in (0, 90):
        c, s = math.cos(math.radians(turn_)), math.sin(math.radians(turn_))
        x, y = U * w[I], 0.003 * np.sin(U * 3) + 0 * U
        P = np.stack([-0.012 + x * c - y * s, x * s + y * c, 0.1 + 0.03 + zz[I] * (1 + 0.15 * np.cos(U * 6))], -1)
        g.grid(P, "glow", C)
    return g


def hansom_lamp():
    """A slim carriage lamp in its own frame, 0.35 m from the foot of the candle tube to the cap: front +x, z up from the foot."""
    g = VG(36)
    rg = g.rng
    B, J = tone(rg, BRASS, 0.04), (0.018, 0.018, 0.02)
    g.turn((0, 0, 0), (0, 0, 1), [(0.0, 0.0), (0.008, 0.002), (0.012, 0.01), (0.008, 0.018), (0.0145, 0.026), (0.0145, 0.118), (0.019, 0.122), (0.019, 0.13), (0.03, 0.14), (0.0, 0.1405)], "brass", B, 18)
    zl, zh, a, b = 0.142, 0.268, 0.034, 0.043
    g.bx(-0.04, 0.04, -0.04, 0.04, 0.136, zl + 0.002, "brass", B, 0.003)
    cr = ((1, 1), (1, -1), (-1, -1), (-1, 1))
    low, high = (np.array([(sx * q, sy * q, z) for sx, sy in cr]) for q, z in ((a, zl), (b, zh)))
    for i in range(4):
        k = (i + 1) % 4
        g.tube([low[i], high[i]], 0.0036, "brass", B, 6)
        g.tube([low[i], low[k]], 0.0036, "brass", B, 6)
        g.tube([high[i], high[k]], 0.0042, "brass", B, 6)
        if i != 2:                                                                                          # corners 2 and 3 are the back
            fc = (low[i] + low[k] + high[i] + high[k]) / 4
            g.sheet(np.array([[low[i], high[i]], [low[k], high[k]]]), "glass", (1, 1, 1), toward=fc * np.array((9, 9, 1)))
    S = np.array([[(x - (0.009 if z > 0.2 else 0.0), sy * y, z) for sy, z, y in ((-1, zl, a), (1, zl, a), (1, zh, b), (-1, zh, b))] for x in (-0.036, -0.030)])
    g.loft(S, "brass", tone(rg, BRASS, 0.05) * 0.8)                                                            # the silvered back
    sc = [(0.045, zh), (0.051, zh + 0.004), (0.049, zh + 0.009), (0.026, zh + 0.034), (0.022, zh + 0.037)]
    g.loft(np.array([[(sx * q, sy * q, z) for sx, sy in cr] for q, z in sc]), "varnish", J)
    g.turn((0, 0, zh + 0.034), (0, 0, 1), [(0.0, 0.0), (0.016, 0.0), (0.016, 0.02), (0.023, 0.024), (0.026, 0.03), (0.018, 0.039), (0.006, 0.044), (0.006, 0.048), (0.0, 0.05)], "brass", B, 16)
    g.turn((0, 0, zl), (0, 0, 1), [(0.0, 0.0), (0.012, 0.0), (0.012, 0.008), (0.0, 0.008)], "brass", B, 12)
    g.turn((0, 0, zl), (0, 0, 1), [(0.0, 0.0), (0.0085, 0.0), (0.0082, 0.04), (0.0, 0.041)], "cloth", (0.5, 0.46, 0.34), 10)
    return g


# ------------------------------------------------------------------------------------------------ the hansom: axle, springs, shafts
def eye(g, c, axis, rg, w=0.052, col=STEEL):
    g.turn(c, axis, [(0.0074, -w / 2), (0.0145, -w / 2), (0.0145, w / 2), (0.0074, w / 2)], "iron", tone(rg, col, 0.08), 18)
    a = _unit(axis)
    g.tube([np.asarray(c) - a * (w / 2 + 0.012), np.asarray(c) + a * (w / 2 + 0.012)], 0.0062, "iron", IRON2, 8)
    bolt(g, np.asarray(c) + a * (w / 2 + 0.012), a, 0.0115, 0.008)
    g.turn(np.asarray(c) - a * (w / 2 + 0.012), -a, [(0.0, 0.0), (0.0095, 0.0), (0.0095, 0.0035), (0.0, 0.0035)], "iron", IRON2, 12)


def hansom_chassis(g, rg, Hc, d, A):
    """Cranked axle, underslung side springs of separate leaves, cross spring, sills, hangers and U-bolts. Hc = left hub centre, d = its
    outward axis, A = where the arm meets the crank (y = 0.60)."""
    tt = np.linspace(0, 1, 14)[1:]
    crank = np.stack([np.zeros(13), 0.60 - 0.14 * tt, A[2] - (A[2] - 0.36) * smooth(tt)], 1)
    left = np.vstack([Hc, A, crank, [(0, 0.30, 0.36), (0, 0, 0.36)]])
    full = np.vstack([left, left[::-1][1:] * np.array((1, -1, 1))])
    rad = 0.031 - np.clip((np.abs(full[:, 1]) - 0.6) / 0.2, 0, 1) * 0.009
    g.tube(full, rad, "iron", tone(rg, IRON, 0.1), 14)
    ZC = 0.235
    for sg in (1, -1):
        y0 = sg * 0.38
        g.bx(-0.075, 0.075, y0 - 0.034, y0 + 0.034, 0.236, 0.332, "wood", tone(rg, OAK, 0.1), 0.004)                       # axle bed
        leaf_spring(g, (0, y0, ZC), "x", [1.10, 0.97, 0.82, 0.66, 0.50, 0.34], 0.248, rg=rg)
        for xs in (-0.26, 0.26):
            g.bx(xs - 0.011, xs + 0.011, y0 - 0.0305, y0 + 0.0305, ZC - 0.043, ZC + 0.007 + 0.248 * xs ** 2, "iron", tone(rg, IRON, 0.1), 0.0025)      # rebound clips
        for xu in (-0.05, 0.05):                                                                                       # U-bolts round the axle through the spring plate
            for yu in (y0 - 0.03, y0 + 0.03):
                g.tube([(xu, yu, ZC - 0.058), (xu, yu, 0.36)], 0.0058, "iron", IRON2, 6)
            g.tube([(xu, y0 - 0.03, 0.36), (xu, y0 - 0.03, 0.396), (xu, y0 + 0.03, 0.396), (xu, y0 + 0.03, 0.36)], 0.0058, "iron", IRON2, 6)
            for yu in (y0 - 0.03, y0 + 0.03):
                bolt(g, (xu, yu, ZC - 0.058), (0, 0, -1), 0.0095, 0.0075)
        g.bx(-0.07, 0.07, y0 - 0.04, y0 + 0.04, ZC - 0.049, ZC - 0.041, "iron", IRON, 0.002)
        g.bx(-0.62, 0.80, y0 - 0.04, y0 + 0.04, ZS, ZB + 0.001, "wood", tone(rg, ASH, 0.1), 0.003)                              # the sill
        for xe in (0.55, -0.55):
            ze = ZC + 0.248 * xe ** 2 + 0.0105
            eye(g, (xe, y0, ze), (0, 1, 0), rg)
            for s2 in (-1, 1):
                g.bx(xe - 0.027, xe + 0.027, y0 + s2 * 0.036 - 0.005, y0 + s2 * 0.036 + 0.005, ze - 0.012, ZS + 0.004, "iron", tone(rg, IRON, 0.1), 0.003)
            g.bx(xe - 0.045, xe + 0.045, y0 - 0.047, y0 + 0.047, ZS - 0.006, ZS + 0.002, "iron", tone(rg, IRON, 0.1), 0.003)
            for xb in (xe - 0.032, xe + 0.032):
                bolt(g, (xb, y0, ZS - 0.006), (0, 0, -1), 0.0095, 0.0075)
    for xb, w in ((-0.62, 0.075), (0.72, 0.08)):
        g.bx(xb, xb + w, -0.42, 0.42, ZS, ZB + 0.001, "wood", tone(rg, ASH, 0.1), 0.003)
    # cross spring under the rear bearer, its eyes tied by links to the side springs' rear pins
    leaf_spring(g, (-0.60, 0, 0.286), "y", [0.88, 0.74, 0.58, 0.42, 0.28], 0.2, w=0.05, rg=rg)
    g.bx(-0.64, -0.56, -0.06, 0.06, 0.286 - 0.04, ZS + 0.002, "wood", tone(rg, OAK, 0.1), 0.004)
    for sg in (1, -1):
        ze = 0.286 + 0.2 * 0.44 ** 2 + 0.0105
        eye(g, (-0.60, sg * 0.44, ze), (1, 0, 0), rg, 0.05)
        g.tube([(-0.60, sg * 0.44, ze), (-0.575, sg * 0.41, ze - 0.007), (-0.553, sg * 0.38, 0.3205)], 0.0058, "iron", IRON2, 6)
    # the step under the doors: a ribbed iron plate on two forged arms from the front bearer
    for s in (1, -1):
        g.bar(curve([(0.74, s * 0.27, ZS - 0.004), (0.84, s * 0.27, ZS - 0.012), (0.92, s * 0.27, 0.372), (1.04, s * 0.27, 0.364)], 7), 0.03, 0.014, "iron", IRON, up=(0, 1, 0))
        for xb in (0.745, 0.785):
            bolt(g, (xb, s * 0.27, ZS - 0.02), (0, 0, -1), 0.009, 0.007)
    g.bx(0.89, 1.06, -0.36, 0.36, 0.376, 0.388, "iron", tone(rg, IRON2, 0.1), 0.004)
    for i in range(9):
        g.bx(0.90, 1.05, -0.335 + i * 0.082, -0.321 + i * 0.082, 0.388, 0.392, "iron", tone(rg, IRON2, 0.1), 0.0015)


ZS = 0.412                                            # underside of the sills, clear of the cranked axle


def shaft_line(x):
    """Centre line of the left shaft: (y, z) at x. Flat along the body's side at 1.0 m, then a gentle rise, drawn in round the horse and
    flared again at the tip."""
    x = np.asarray(x, float)
    return 0.6045 - 0.05 * smooth((x - 1.15) / 0.9) + 0.045 * smooth((x - 2.3) / 0.8), 1.0 + 0.17 * smooth((x - 0.55) / 2.2) - 0.02 * smooth((x - 2.6) / 0.5)


def dash_surf(u, v):
    """The splashboard: leather on an iron frame, standing on the shafts, bowed forward in plan and rolled forward at the top."""
    y = 2 * u - 1
    return np.stack([1.09 + 0.055 * (1 - y ** 2) + 0.02 * v + 0.11 * v ** 2.6, 0.615 * y * (1 - 0.06 * v ** 3), 1.062 + 0.25 * v - 0.03 * v ** 4 + 0.012 * (1 - y ** 2) * v], -1)


def dash_top(y):
    return dash_surf(np.array([0.5 + y / 1.23]), np.array([1.0]))[0]


def hansom_shafts(g, rg):
    """Shafts: ash, tapering, plated to the body's sides, ironed at the tips, with a splinter bar and the splashboard on them.
    Returns the splinter bar's (x, z)."""
    xs = np.linspace(-0.26, 3.05, 60)
    yc, zc_ = shaft_line(xs)
    taper = (1.0 - 0.38 * smooth((xs - 0.9) / 2.15)) * (0.7 + 0.3 * smooth((xs + 0.26) / 0.06))
    for sg in (1, -1):
        g.bar(np.stack([xs, sg * yc, zc_ + 0.0004 * np.sin(xs * 5)], 1), 0.042, 0.058, "varnish", tone(rg, (0.11, 0.05, 0.026), 0.1), taper=taper, c=0.2)
        # the body plate between shaft and panel, three clips round the shaft, bolts through them
        g.bx(-0.25, 0.69, *sorted((sg * 0.572, sg * 0.585)), 0.962, 1.038, "iron", tone(rg, IRON, 0.1), 0.003)
        for xb in (-0.16, 0.17, 0.50):
            g.bx(xb - 0.02, xb + 0.02, *sorted((sg * 0.58, sg * 0.632)), 0.965, 1.035, "iron", tone(rg, IRON, 0.1), 0.004)
            for zb in (0.983, 1.017):
                bolt(g, (xb, sg * 0.632, zb), (0, sg, 0), 0.0085, 0.006)
        # forged stay from the front of the body's foot up to the shaft
        ysf, zsf = (float(q) for q in shaft_line(0.98))
        g.bar(curve([(0.79, sg * 0.425, 0.49), (0.86, sg * 0.47, 0.56), (0.93, sg * 0.54, 0.78), (0.98, sg * ysf, zsf - 0.032)], 8), 0.03, 0.012, "iron", IRON, up=(1, 0, 0.2), c=0.25)
        g.bx(0.945, 1.015, *sorted((sg * (ysf - 0.017), sg * (ysf + 0.017))), zsf - 0.037, zsf - 0.026, "iron", IRON, 0.003)
        bolt(g, (0.80, sg * 0.428, 0.494), (0.4, sg, 0), 0.0105, 0.007)
        tip_y, tip_z = (float(q) for q in shaft_line(3.05))
        tip = np.array((3.05, sg * tip_y, tip_z))
        y2, z2 = (float(q) for q in shaft_line(3.0))
        ax = _unit(tip - np.array((3.0, sg * y2, z2)))
        g.turn(tip - ax * 0.15, ax, [(0.0225, 0.0), (0.0262, 0.0), (0.0255, 0.13), (0.03, 0.145), (0.034, 0.158), (0.024, 0.168), (0.0, 0.17)], "iron", tone(rg, IRON, 0.1), 14)
        yq, zq = (float(q) for q in shaft_line(2.62))
        g.turn((2.62, sg * yq, zq), (1, 0, 0.02), [(0.0245, 0.0), (0.031, 0.0), (0.031, 0.022), (0.0245, 0.022)], "iron", tone(rg, IRON, 0.1), 14)
        yq, zq = (float(q) for q in shaft_line(2.0))                                                          # the tug staple
        g.tube(curve([(1.97, sg * yq, zq + 0.016), (1.97, sg * yq, zq + 0.045), (2.05, sg * yq, zq + 0.047), (2.05, sg * yq, zq + 0.018)], 5), 0.005, "iron", IRON2, 6)
        # splashboard feet, bolted down on the shafts
        yq, zq = (float(q) for q in shaft_line(1.09))
        g.bx(1.05, 1.16, *sorted((sg * (yq - 0.019), sg * (yq + 0.019))), zq + 0.024, zq + 0.036, "iron", IRON, 0.003)
        for xb in (1.065, 1.125):
            bolt(g, (xb, sg * yq, zq + 0.036), (0, 0, 1), 0.0085, 0.006)
        g.tube([(1.095, sg * yq, zq + 0.03), (1.093, sg * 0.613, 1.072)], 0.0105, "iron", IRON, 8)
        g.tube(curve([(1.145, sg * yq, zq + 0.034), (1.20, sg * 0.606, zq + 0.09), (1.155, sg * 0.603, 1.235)], 6), 0.0065, "iron", IRON, 7)
    LEA = np.array(LEATHER) * 0.55
    g.slab(dash_surf, 30, 14, 0.009, "leather", LEA, "leather", LEA)
    t, o, n0 = np.linspace(0, 1, 30), np.ones(30), np.zeros(30)
    for a, b, r in ((t, o, 0.0105), (t, n0, 0.0105), (n0, t, 0.009), (o, t, 0.009)):
        g.tube(dash_surf(a, b) - np.array((0.004, 0, 0)), r, "iron", IRON, 8)
    for u in (0.27, 0.5, 0.73):
        g.tube(dash_surf(np.full(12, u), np.linspace(0, 1, 12)) - np.array((0.013, 0, 0)), 0.0062, "iron", IRON, 6)
    for v in (0.07, 0.93):
        for u in np.linspace(0.04, 0.96, 34):                                                                # close nailing along the edges
            g.turn(dash_surf(np.array([u]), np.array([v]))[0], (1, 0, -0.2), [(0.0, 0.0), (0.0036, 0.0), (0.002, 0.0018), (0.0, 0.002)], "brass", tone(rg, BRASS, 0.1), 6)
    # splinter bar between the shafts, tenoned, strapped, bolted, with two trace hooks
    xc = 1.36
    yq, zc = (float(q) for q in shaft_line(xc))
    k = yq / 0.585
    g.turn((xc, 0.0, zc), (0, 1, 0), [(r, s * k) for r, s in ((0.024, -0.6), (0.028, -0.58), (0.033, -0.48), (0.03, -0.35), (0.026, -0.2), (0.025, 0.0), (0.026, 0.2), (0.03, 0.35), (0.033, 0.48), (0.028, 0.58), (0.024, 0.6))], "wood", tone(rg, ASH, 0.08), 14)
    for sg in (1, -1):
        g.turn((xc, sg * (yq - 0.07), zc), (0, sg, 0), [(0.036, 0.0), (0.036, 0.048), (0.0, 0.048)], "iron", tone(rg, IRON, 0.1), 14, caps=False)
        bolt(g, (xc, sg * (yq + 0.018), zc), (0, sg, 0), 0.012, 0.008)
        g.turn((xc, sg * 0.33, zc), (0, sg, 0), [(0.0295, -0.012), (0.0345, -0.012), (0.0345, 0.012), (0.0295, 0.012)], "iron", IRON, 14)
        g.tube(curve([(xc + 0.03, sg * 0.33, zc), (xc + 0.075, sg * 0.33, zc - 0.004), (xc + 0.095, sg * 0.33, zc + 0.018), (xc + 0.07, sg * 0.33, zc + 0.036)], 5), 0.006, "iron", IRON, 7)
    return xc, zc


def broken_sett(g, c, half, R, col, seed):
    """A granite sett with a corner and an edge struck off: flat worn faces, sharp breaks, a closed skin. -> its vertices (n, 3)."""
    rg = np.random.default_rng(seed)
    n = 27
    t = np.linspace(-1, 1, n)
    U, V = np.meshgrid(t, t, indexing="ij")
    half = np.asarray(half, float)
    cuts = [(_unit(np.array(q, float)), k) for q, k in (((0.9, 0.35, 0.8), 0.072), ((-0.75, -0.8, 0.45), 0.078), ((0.25, 1.0, -0.6), 0.079), ((-0.5, 0.1, 1.0), 0.072))]
    ph = rg.uniform(0, 6, (6, 3))
    out = []
    for ax in range(3):
        for s in (-1, 1):
            P = np.zeros((n, n, 3))
            P[..., ax], P[..., (ax + 1) % 3], P[..., (ax + 2) % 3] = s, U, V
            Q = P / np.linalg.norm(P, axis=-1, keepdims=True) ** 0.16 * half                                 # worn corners
            for nrm, k in cuts:
                e = np.maximum(Q @ nrm - k, 0)
                rough = 0.0024 * np.sin(Q @ (nrm[[1, 2, 0]] * 170) + ph[0, 0]) + 0.0014 * np.sin(Q @ (nrm[[2, 0, 1]] * 310) + ph[1, 0])
                Q = Q - (e + rough * smooth(e / 0.012))[..., None] * nrm
            Q = Q + sum(0.0011 * np.sin(Q @ (np.array((1, 0.7, 0.4)) * (60 + 45 * i)) + ph[i, 1])[..., None] * _unit(ph[i] - 3) for i in range(3))
            W = Q @ np.asarray(R).T + np.asarray(c)
            g.grid(W if s > 0 else W[::-1], "stone", col)
            out.append(W.reshape(-1, 3))
    return np.concatenate(out)


# ------------------------------------------------------------------------------------------------ assembling the hansom
HW = dict(R=0.70, ns=14, nf=7, tw=0.056, tt=0.018, crown=0.0018, fd=0.056, fw=0.060, dish=0.045, nave=0.13, rmid=0.088, rend=0.06,
          sp0=0.028, spe=0.0165, paint=CLARET, lumps=90, mudgain=1.0, mudreach=1.1)
HY = 0.785
GLOW = 3.5                                            # watts of street light caught under the cab's roof


def tyre_points(p):
    th = np.linspace(0, 2 * math.pi, 360, endpoint=False)
    sec = tyre_section(p)
    er = np.stack([np.cos(th), np.zeros_like(th), np.sin(th)], 1)
    return (er[:, None] * sec[None, :, 0, None] + np.array((0, 1.0, 0)) * sec[None, :, 1, None]).reshape(-1, 3)


def build_hansom(col, spec, lights):
    x0, y0, yaw = spec.VEHICLES["hansom"]
    mud = make_mud(spec)
    p = dict(HW)
    cam = -math.atan2(p["dish"], 0.58)
    hz = -wheel_zmin(p, cam)
    wl = Rig().sub(Rx(cam), (0, HY, hz))
    wr = Rig().sub(Rz(math.pi) @ Rx(cam), (0, -HY, hz))
    pts = tyre_points(p)
    rig, roll = fit(spec, x0, y0, yaw, hz, (wl.W(pts), wr.W(pts)), HY)
    out = {}
    GAPS["hansom roll deg"] = round(math.degrees(roll), 2)

    def new(seed):
        g = VG(seed, mud)
        g.rig = rig
        return g

    def done(g, name):
        out[name] = g.obj(col, PFX + "Hansom_" + name)
        return out[name]
    # wheels
    for nm, wrig, seed in (("WheelL", wl, 11), ("WheelR", wr, 12)):
        g = new(seed)
        g.rig = rig.sub(wrig.R, wrig.t)
        wheel(g, p, seed)
        done(g, nm)
    Hc = wl.W((0, -p["dish"], 0))
    d = wl.R @ np.array((0, 1.0, 0))
    A = Hc + d * ((0.60 - Hc[1]) / d[1])
    g = new(21)
    hansom_chassis(g, g.rng, Hc, d, A)
    done(g, "Chassis")
    g = new(22)
    g.mg = 0.9
    hansom_body(g, g.rng)
    hansom_interior(g, g.rng)
    done(g, "Body")
    g = new(24)
    perch(g, g.rng)
    reins(g, g.rng)
    done(g, "Perch")
    g = new(23)
    xc, zc = hansom_shafts(g, g.rng)
    Vs = np.concatenate(g.v)
    shaft_low = (Vs[:, 2] - spec.height(Vs[:, 0], Vs[:, 1])).min()
    done(g, "Shafts")
    # lamps: one slim body mesh shared by both, the flame only on the lit (right) side
    me = hansom_lamp().mesh(PFX + "Hansom_Lamp")
    FS = 0.62
    yb = float(ys(1.24))
    for nm, sg in (("LampL", 1), ("LampR", -1)):
        pos = np.array((LAMP[0], sg * LAMP[1], LAMP[2]))
        g = new(30)
        for z in (0.045, 0.1):                                                                                  # the socket: two arms and collars round the candle tube
            g.turn(pos + np.array((0, 0, z - 0.007)), (0, 0, 1), [(0.0135, 0.0), (0.0195, 0.0), (0.0195, 0.014), (0.0135, 0.014)], "iron", IRON, 14)
            g.tube(curve([(pos[0], sg * (yb - 0.004), pos[2] + z), (pos[0], sg * (yb + 0.03), pos[2] + z - 0.006), (pos[0], sg * (LAMP[1] - 0.016), pos[2] + z)], 5), 0.0065, "iron", IRON, 8)
        g.bx(pos[0] - 0.017, pos[0] + 0.017, *sorted((sg * (yb - 0.006), sg * (yb + 0.006))), pos[2] + 0.02, pos[2] + 0.125, "iron", IRON, 0.003)
        for z in (0.03, 0.115):
            bolt(g, (pos[0], sg * (yb + 0.006), pos[2] + z), (0, sg, 0), 0.007, 0.005)
        done(g, nm + "_Bracket")
        out[nm] = instance(col, PFX + "Hansom_" + nm, me, rig, pos)
    wick = np.array((LAMP[0], -LAMP[1], LAMP[2] + 0.181))
    out["Flame"] = instance(col, PFX + "Hansom_Flame", flame_mesh().mesh(PFX + "Hansom_Flame"), rig, wick - np.array((-0.012, 0.0, 0.128)) * FS, FS)
    out["Flame"].visible_shadow = False
    lights.append(("Lamp_Cab", tuple(rig.W(wick + np.array((0.0, 0.0, 0.022)))), 25.0, (1.0, 0.68, 0.37), 0.02))
    lights.append(("Lamp_CabGlow", tuple(rig.W((0.36, 0.0, 1.78))), GLOW, (1.0, 0.74, 0.48), 0.16))             # what the street throws in under the roof
    # prop stick under the splinter bar, its foot cut to the setts it stands on
    rcr = 0.0288
    cradle_bottom = zc - rcr - 0.00375
    top = rig.W((xc, 0.0, cradle_bottom + 0.0003))
    fwd = np.array((math.cos(yaw), math.sin(yaw), 0.0))
    fx, fy = top[0] + fwd[0] * 0.13, top[1] + fwd[1] * 0.13
    fz = ground_at(spec, fx, fy)
    g = VG(41, mud)
    foot = np.array((fx, fy, fz - 0.004))
    ax = _unit(top - foot)
    Ls = float(np.linalg.norm(top - foot))
    g.turn(foot, ax, [(0.0, 0.0), (0.021, 0.0), (0.0295, 0.004), (0.0295, 0.075), (0.0245, 0.08), (0.0245, 0.09), (0.0205, 0.1), (0.0205, Ls - 0.07), (0.0235, Ls - 0.06), (0.0235, Ls)], "wood", tone(g.rng, ASH, 0.08), 16)
    ang = np.linspace(-math.pi * 0.6, math.pi * 0.6, 13)
    cr = np.array([rig.W((xc + rcr * math.sin(a), 0.0, zc - rcr * math.cos(a))) for a in ang])
    g.bar(cr, 0.05, 0.0075, "iron", IRON, up=np.array([_unit(rig.W((xc, 0.0, zc)) - q) for q in cr]))
    g.turn(top - ax * 0.05, ax, [(0.0, 0.0), (0.027, 0.0), (0.027, 0.055), (0.0, 0.055)], "iron", IRON, 14)
    out["Prop"] = g.obj(col, PFX + "Hansom_Prop")
    GAPS["hansom prop foot to setts"] = round(float(foot[2] + 0.004 - fz), 4)
    GAPS["hansom prop head to yoke"] = round(float(np.linalg.norm(top - rig.W((xc, 0.0, cradle_bottom)))), 4)
    GAPS["hansom yoke to splinter bar"] = round(rcr - 0.00375 - 0.025, 4)
    # a broken sett wedged behind the left tyre: set down on the setts, then pushed up until it bites the iron
    wc, wa = rig.W((0, HY, hz)), _unit(rig.R @ d)
    Rs = Rz(yaw + 0.22) @ Ry(0.07) @ Rx(-0.05)
    HS = (0.088, 0.066, 0.07)

    def place(x):
        q = rig.W((x, HY + 0.005, 0.0))
        P = broken_sett(VG(43), (q[0], q[1], 0.0), HS, Rs, (1, 1, 1), 4)
        dz = -0.007 - float((P[:, 2] - spec.height(P[:, 0], P[:, 1])).min())
        P = P + np.array((0, 0, dz))
        r = P - wc
        a = r @ wa
        rad = np.linalg.norm(r - a[:, None] * wa, axis=1)
        return (q[0], q[1], dz), float(rad[np.abs(a) < p["tw"] / 2].min()) - p["R"], P
    lo, hi = -0.65, -0.15                                                                                        # clear of the tyre .. under it
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if place(mid)[1] > -0.003 else (lo, mid)
    c, bite, P = place(lo)
    g = VG(42, mud)
    broken_sett(g, c, HS, Rs, tone(g.rng, (0.17, 0.165, 0.16), 0.08), 4)
    out["Chock"] = g.obj(col, PFX + "Hansom_Chock")
    GAPS["hansom chock to tyre"] = round(bite, 4)
    GAPS["hansom chock to setts"] = round(float((P[:, 2] - spec.height(P[:, 0], P[:, 1])).min()), 4)
    GAPS["hansom wheel L"] = round(ground_gap(spec, rig, wl.W(pts)), 4)
    GAPS["hansom wheel R"] = round(ground_gap(spec, rig, wr.W(pts)), 4)
    GAPS["hansom shafts lowest to setts (held up by the prop)"] = round(float(shaft_low), 3)
    joints()
    return out, rig


def joints():
    """Clearances (+) and bites (-) between the hansom's own parts, and its size, for the PART STATS line."""
    sy = float(shaft_line(0.17)[0])
    GAPS["cab shaft plate to body side"] = round(0.572 - float(ys(1.0)), 4)
    GAPS["cab shaft to its plate"] = round(sy - 0.021 - 0.585, 4)
    GAPS["cab body side to nave end"] = round(HY - HW["dish"] - HW["nave"] - float(ys(0.70)), 3)
    GAPS["cab roof to side panel head"] = round(float(roof_z(np.array([0.0]), np.array([float(ys(2.1)) / 0.6]))[0]) - 0.03 - ZT, 4)
    GAPS["cab lamp tube to its collar"] = round(0.0135 - 0.0145, 4)
    GAPS["cab axle to sill (spring travel)"] = round(ZS - 0.391, 3)
    GAPS["cab size"] = dict(floor=ZF, seat=0.95, waist=ZW, roof=round(float(roof_z(np.array([-0.05]), np.array([0.0]))[0]), 3), width=round(2 * float(ys(1.1)), 3),
                            length_at_seat=round(float(xd(0.95)) - XR + 0.03, 3), driver_seat=2.21, driver_rail=2.46)


def chock_report(name, spec, g, tyre_pts_vehicle, rig):
    V = np.concatenate(g.v)
    T = rig.W(tyre_pts_vehicle)
    d = np.sqrt(((V[:, None, :] - T[None, ::3, :]) ** 2).sum(-1)).min()
    GAPS[name + " chock to tyre"] = round(float(d), 4)
    GAPS[name + " chock to setts"] = round(float((V[:, 2] - spec.height(V[:, 0], V[:, 1])).min()), 4)


# ------------------------------------------------------------------------------------------------ small kit for the cart
def chain_links(g, p0, p1, sag, link=0.032, wire=0.0035, rg=None):
    """Interlocked oval iron links from p0 to p1 hanging in a bight `sag` deep; each link turned a quarter from the last."""
    rg = rg or np.random.default_rng(2)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(3, int(np.linalg.norm(p1 - p0) * 1.25 / (link * 0.8)))
    t = np.linspace(0, 1, n + 1)
    P = p0[None] + (p1 - p0)[None] * t[:, None] - np.array((0, 0, 1.0))[None] * (sag * 4 * t * (1 - t))[:, None]
    a, b = link / 2, link * 0.31
    for i in range(n):
        T = _unit(P[i + 1] - P[i])
        c = (P[i] + P[i + 1]) / 2
        side = _unit(np.cross(T, (0, 0, 1.0)) + 1e-9)
        nrm = side if i % 2 == 0 else np.cross(T, side)
        other = np.cross(T, nrm)
        th = np.linspace(0, 2 * math.pi, 16, endpoint=False)
        path = c + a * 1.15 * np.cos(th)[:, None] * T + b * np.sin(th)[:, None] * other
        ring = []
        for k in range(16):
            tan = _unit(path[(k + 1) % 16] - path[k - 1])
            rad = _unit(path[k] - c - np.dot(path[k] - c, np.cross(tan, nrm)) * np.cross(tan, nrm) * 0)
            e2 = _unit(np.cross(tan, nrm))
            e1 = np.cross(e2, tan)
            ph = np.linspace(0, 2 * math.pi, 6, endpoint=False)
            ring.append(path[k] + wire * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2))
        g.loft(np.array(ring), "iron", tone(rg, IRON2, 0.15), wrap=True)


def hook(g, p, up, outward, size=0.06, r=0.0065, col=IRON, rg=None):
    """A forged hook: eye at the top, shank, curl: p is the top of the eye, `outward` the way the point turns."""
    p, up, outward = np.asarray(p, float), _unit(up), _unit(outward)
    pts = [p, p - up * 0.012, p - up * size * 0.5, p - up * size * 0.82 + outward * size * 0.1, p - up * size * 1.0 + outward * size * 0.42, p - up * size * 0.82 + outward * size * 0.7, p - up * size * 0.66 + outward * size * 0.55]
    g.tube(curve(pts, 5), r, "iron", col, 7)


def rope(g, pts, r=0.0085, col=(0.36, 0.28, 0.15), rg=None, lay=0.032):
    """Laid rope along a path: three strands twisted round each other."""
    rg = rg or np.random.default_rng(5)
    P = curve(pts, 6)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(8, int(L[-1] / 0.006))
    s = np.linspace(0, L[-1], n)
    Q = np.stack([np.interp(s, L, P[:, k]) for k in range(3)], 1)
    T = _unit(np.gradient(Q, axis=0))
    e1 = _unit(np.cross(T, (0.3, 0.2, 0.93)) + 1e-9)
    e2 = np.cross(T, e1)
    for k in range(3):
        a = s / lay * 2 * math.pi + k * 2 * math.pi / 3
        c = Q + r * 0.55 * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
        g.tube(c, r * 0.58, "rope", tone(rg, col, 0.1), 5)


def wear(g, o, A, B, N, ext, count, rg, col, m="wood", size=(0.04, 0.2), width=(0.006, 0.03), lift=0.0008, edge=0.0):
    """Paint worn off to bare grey boards: thin ragged patches lying on a surface at o spanned by A (grain), B, standing out along N;
    ext = (a0, a1, b0, b1). With edge > 0 the patches keep within that distance of the b edges."""
    A, B, N = (np.asarray(q, float) for q in (A, B, N))
    for i in range(count):
        a = rg.uniform(ext[0], ext[1])
        b = rg.uniform(ext[2], ext[3])
        if edge:
            b = ext[2] + rg.uniform(0, edge) if rg.random() < 0.5 else ext[3] - rg.uniform(0, edge)
        L, Wd = rg.uniform(*size), rg.uniform(*width)
        th = np.linspace(0, 2 * math.pi, 14, endpoint=False)
        rr = 1 + 0.35 * rg.normal(size=14)
        px, py = np.cos(th) * L / 2 * np.abs(rr), np.sin(th) * Wd / 2 * np.abs(rr)
        P = np.asarray(o) + (a + px)[:, None] * A + (b + py)[:, None] * B + lift * N
        C = np.vstack([P.mean(0, keepdims=True), P])
        F = np.stack([np.zeros(14, int), 1 + np.arange(14), 1 + (np.arange(14) + 1) % 14], 1)
        g.add(C, F if np.cross(A, B) @ N > 0 else F[:, ::-1], m, tone(rg, col, 0.12))


def sack(g, c, axis, L, Wd, H, rg, col, mouth=1):
    """A sack lying on its side: sagging, creased, tied at one end (mouth = +1/-1 which end), standing on z = c_z - H/2... centre c."""
    ax = _unit(axis)
    side = _unit(np.cross(ax, (0, 0, 1.0)))
    up = np.cross(side, ax)
    ns, nk = 22, 24
    s = np.linspace(-0.5, 0.5, ns)
    ph = rg.uniform(0, 6, 4)
    env = (1 - np.abs(2 * s) ** 3.2) ** 0.55
    env = np.where(np.sign(s) == mouth, env * (1 - 0.35 * smooth((np.abs(2 * s) - 0.55) / 0.45)), env)
    pinch = np.where(np.sign(s) == mouth, 0.055 + 0.95 * np.clip(env, 0, 1) ** 1.0, 0.1 + 0.9 * np.clip(env, 0, 1))
    th = np.linspace(0, 2 * math.pi, nk, endpoint=False)
    S = []
    for i in range(ns):
        k = np.clip(env[i], 0.0, 1.0) ** 0.8
        w = Wd / 2 * (0.12 + 0.88 * k) * (1 + 0.05 * math.sin(s[i] * 9 + ph[0]))
        h = H / 2 * (0.1 + 0.9 * k)
        cr = 1 + 0.045 * np.sin(th * 5 + ph[1] + s[i] * 11) * k + 0.03 * np.sin(th * 3 + ph[2])
        x = np.cos(th) * w * cr
        z = np.sin(th) * h * cr
        z = np.where(z < -H * 0.38 * k, -H * 0.38 * k + 0.1 * (z + H * 0.38 * k), z)
        S.append(np.asarray(c) + s[i] * L * ax + x[:, None] * side + z[:, None] * up)
    g.loft(np.array(S), "cloth", tone(rg, col, 0.1), caps=True)
    # the tie: two turns of cord round the neck and a frill of cloth above it
    i = 2 if mouth < 0 else ns - 3
    ctr = S[i].mean(0)
    ang = np.linspace(0, 2 * math.pi, 14)
    rn = np.linalg.norm(S[i] - ctr, axis=1).mean() * 1.02
    for dz in (0.0, 0.012):
        cp = ctr + dz * ax * mouth + rn * (np.cos(ang)[:, None] * side + np.sin(ang)[:, None] * up)
        g.tube(cp, 0.0045, "rope", (0.3, 0.24, 0.12), 5)


def basket(g, c, rg, R0=0.17, R1=0.235, Hh=0.31, n=26):
    """A wicker basket (over-and-under weave on staves) with a hooped handle, standing on z = c_z."""
    c = np.asarray(c, float)
    nu, nz = n * 4, 56
    th = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    zz = np.linspace(0, Hh, nz)
    T, Z = np.meshgrid(th, zz, indexing="ij")
    rad = R0 + (R1 - R0) * (Z / Hh) ** 1.1 + 0.012 * np.sin((Z / Hh) * 3.0)
    wv = np.tanh(2.4 * np.sin(n * T + np.floor(Z / (Hh / 14)) * math.pi * 0.5 * 0 + (np.floor(Z / (Hh / 14)) % 2) * math.pi) * np.sin(Z / Hh * 14 * math.pi + 0.5))
    rad = rad + 0.0055 * wv + 0.002 * rg.normal(size=rad.shape) * 0.3
    P = np.stack([c[0] + rad * np.cos(T), c[1] + rad * np.sin(T), c[2] + Z], -1)
    P = np.concatenate([P, P[:1]], 0)
    colg = tone(rg, (0.3, 0.19, 0.07), 0.1)
    g.sheet(P.transpose(1, 0, 2), "wicker", colg, toward=c + np.array((0, 0, 5.0)) * 0 + np.array((R1 * 3, 0, Hh * 3)))
    # base ring and a twisted rim, then the bottom and inside
    for z, r_ in ((0.004, R0 + 0.006), (Hh + 0.004, R1 + 0.004), (Hh - 0.012, R1 + 0.002)):
        a = np.linspace(0, 2 * math.pi, 60)
        g.tube(np.stack([c[0] + r_ * np.cos(a), c[1] + r_ * np.sin(a), np.full(60, c[2] + z)], 1), 0.0095, "wicker", tone(rg, (0.26, 0.16, 0.06), 0.1), 6)
    g.add(np.vstack([c + (0, 0, 0.012), np.stack([c[0] + (R0 - 0.003) * np.cos(th), c[1] + (R0 - 0.003) * np.sin(th), np.full(nu, c[2] + 0.012)], 1)]),
          np.stack([np.zeros(nu, int), 1 + np.arange(nu), 1 + (np.arange(nu) + 1) % nu], 1), "wicker", (0.2, 0.12, 0.05))
    hp = rg.uniform(0, math.pi)
    a = np.linspace(0, math.pi, 22)
    ex = np.array((math.cos(hp), math.sin(hp), 0.0))
    for off in (-0.008, 0.008):
        g.tube(np.stack([c[0] + ex[0] * R1 * np.cos(a) * 0.96 - ex[1] * off, c[1] + ex[1] * R1 * np.cos(a) * 0.96 + ex[0] * off, c[2] + Hh + 0.19 * np.sin(a) + 0.004], 1), 0.0075, "wicker", tone(rg, (0.28, 0.17, 0.06), 0.1), 6)
    return np.array((c[0], c[1], c[2] + Hh + 0.194))


# ------------------------------------------------------------------------------------------------ the carrier's cart
CW = dict(R=0.57, ns=12, nf=6, tw=0.07, tt=0.014, crown=0.0006, fd=0.05, fw=0.072, dish=0.035, nave=0.12, rmid=0.095, rend=0.07,
          sp0=0.033, spe=0.021, paint=(0.3, 0.045, 0.034), lumps=90, mudgain=1.1, mudreach=1.1)
CY = 0.70
BLUE = (0.05, 0.12, 0.25)
CREAM = (0.62, 0.55, 0.38)
GREYWOOD = (0.2, 0.16, 0.11)
RED = (0.3, 0.045, 0.034)
FZ0, FZ1 = 0.765, 0.80
BX0, BX1, BYI = -1.42, 0.55, 0.545
POSTS = (-1.34, -0.78, -0.22, 0.30)
SHY, SHZ = 0.515, 0.68


def cart_wheels_axle(g_axle, rg, Hc, d):
    A = Hc + d * ((0.55 - Hc[1]) / d[1])
    full = np.array([Hc, A, A * np.array((1, -1, 1)), Hc * np.array((1, -1, 1))])
    g_axle.tube(curve(full, 8), np.interp(np.abs(curve(full, 8)[:, 1]), [0, 0.55, 0.7, 0.9], [0.031, 0.031, 0.026, 0.021]), "iron", tone(rg, IRON, 0.1), 14)
    return A


def dented(g, o, A, B, N, w, h, th, col, rg, mat="paint", ncol=None):
    """A thick board seen from its outer face at o (A along its length w, B up its width h, N out): a few knocks and dents pressed in,
    fine surface waviness, rounded arrises left to the neighbours. Only dents (never bumps) so painted lettering still lies on it."""
    A, B, N = (_unit(q) for q in (A, B, N))
    o = np.asarray(o, float)
    if np.cross(A, B) @ N < 0:
        o, A = o + w * A, -A
    nu, nv = max(4, int(w / 0.03) + 2), max(3, int(h / 0.03) + 2)
    dn = [(rg.uniform(0, 1), rg.uniform(0, 1), rg.uniform(0.0015, 0.005), rg.uniform(0.015, 0.045)) for _ in range(int(2 + 3 * w * h * 4))]
    seed = int(rg.integers(1000))

    def S(u, v):
        d = 0.0004 * (st.vn(u * w * 55, v * h * 55, seed) - 0.5) - 0.0004 * st.vn(u * w * 7, v * h * 7, seed + 1)
        for cu, cv, dep, sg_ in dn:
            d = d - dep * np.exp(-(((u - cu) * w) ** 2 + ((v - cv) * h) ** 2) / (2 * sg_ ** 2))
        return o + (u * w)[..., None] * A + (v * h)[..., None] * B + d[..., None] * N
    g.slab(S, nu, nv, th, mat, col, mat, (0.04, 0.035, 0.03) if ncol is None else ncol)


def cart_frame(g, rg, A):
    """Bed, sills, springs, posts, raves, head and tail boards in the cart's frame (x forward, floor top z = 0.80)."""
    az = float(A[2])
    zc = 0.6824
    for sg in (1, -1):
        y0 = sg * 0.44
        leaf_spring(g, (0, y0, zc), "x", [1.10, 0.97, 0.82, 0.66, 0.50, 0.34], -0.2, rg=rg)
        g.bx(-0.08, 0.08, y0 - 0.04, y0 + 0.04, az + 0.031, zc - 0.0414, "wood", tone(rg, OAK, 0.1), 0.004)
        g.bx(-0.07, 0.07, y0 - 0.034, y0 + 0.034, zc + 0.0036, zc + 0.0112, "iron", tone(rg, IRON, 0.1), 0.002)
        for xu in (-0.05, 0.05):
            for yu in (y0 - 0.03, y0 + 0.03):
                g.tube([(xu, yu, zc + 0.016), (xu, yu, az - 0.045)], 0.0058, "iron", IRON2, 6)
                bolt(g, (xu, yu, zc + 0.0112), (0, 0, 1), 0.0095, 0.0075)
            g.tube([(xu, y0 - 0.03, az - 0.045), (xu, y0 + 0.03, az - 0.045)], 0.0058, "iron", IRON2, 6)
        for xe in (0.55, -0.55):
            ze = zc - 0.2 * xe ** 2 + 0.0105
            eye(g, (xe, y0, ze), (0, 1, 0), rg)
            for s2 in (-1, 1):
                g.bx(xe - 0.027, xe + 0.027, y0 + s2 * 0.036 - 0.005, y0 + s2 * 0.036 + 0.005, ze - 0.012, 0.704, "iron", tone(rg, IRON, 0.1), 0.003)
            g.bx(xe - 0.045, xe + 0.045, y0 - 0.047, y0 + 0.047, 0.698, 0.706, "iron", tone(rg, IRON, 0.1), 0.003)
        g.bx(-1.40, 0.50, y0 - 0.04, y0 + 0.04, 0.70, FZ0, "paint", tone(rg, RED, 0.1), 0.004)
    for xb in (-1.30, -0.90, -0.50, -0.10, 0.20, 0.46):
        g.bx(xb - 0.035, xb + 0.035, -0.545, 0.545, 0.705, FZ0, "paint", tone(rg, RED, 0.1), 0.004)
    # floor: planks along the bed, each its own wear
    yb = np.linspace(-BYI, BYI, 9)
    for i in range(8):
        g.bx(BX0 + rg.uniform(-0.004, 0.004), BX1, yb[i] + 0.0015, yb[i + 1] - 0.0015, FZ0, FZ1 + rg.normal(0, 0.0007), "wood", tone(rg, (0.3, 0.22, 0.13), 0.15), 0.003)
    # sides: two planks and a rave on each, blue paint worn at the edges; stakes inside; the rave overhangs
    for sg in (1, -1):
        for z0, z1 in ((FZ0, 0.957), (0.961, 1.112)):
            x0, x1 = -1.452, BX1 + 0.03
            dented(g, (x0, sg * (BYI + 0.026), z0), (1, 0, 0), (0, 0, 1), (0, sg, 0), x1 - x0, z1 - z0, 0.026, tone(rg, BLUE, 0.12), rg)
        g.bx(-1.462, BX1 + 0.04, *sorted((sg * 0.52, sg * 0.632)), 1.112, 1.152, "paint", tone(rg, BLUE, 0.1), 0.006)
        for xp in POSTS:
            g.bx(xp - 0.026, xp + 0.026, *sorted((sg * 0.505, sg * BYI)), FZ1, 1.112, "paint", tone(rg, BLUE, 0.1), 0.004)
            for zb in (0.9, 1.05):
                bolt(g, (xp, sg * (BYI + 0.026), zb), (0, sg, 0), 0.0105, 0.007)
        for xp in (-1.40, -0.62, 0.10, 0.45):
            for zb in (0.86, 1.095):
                bolt(g, (xp, sg * (BYI + 0.026), zb), (0, sg, 0), 0.0075, 0.005)
        wear(g, (0, sg * (BYI + 0.0262), 0), (1, 0, 0), (0, 0, 1), (0, sg, 0), (-1.4, 0.55, 0.8, 1.1), 26, rg, GREYWOOD, size=(0.05, 0.22), width=(0.006, 0.03), edge=0.05)
    # head board and tail board
    for z0, z1 in ((FZ0, 1.0), (1.004, 1.14), (1.144, 1.27)):
        dented(g, (BX1 + 0.034, -BYI - 0.026, z0), (0, 1, 0), (0, 0, 1), (1, 0, 0), 2 * (BYI + 0.026), z1 - z0, 0.034, tone(rg, BLUE, 0.1), rg)
    g.bx(BX1 - 0.012, BX1 + 0.05, -BYI - 0.04, BYI + 0.04, 1.27, 1.31, "paint", tone(rg, BLUE, 0.08), 0.007)
    for yk in (-0.57, 0.57):
        g.turn((BX1 + 0.02, yk, 1.31), (0, 0, 1), [(0.0, 0.0), (0.03, 0.0), (0.03, 0.04), (0.02, 0.07), (0.0, 0.085)], "paint", tone(rg, BLUE, 0.05), 12)
    for yb_ in (-0.35, 0.35):
        g.bar([(BX1 + 0.034, yb_, 0.93), (BX1 + 0.034 + 0.002, yb_, 1.31)], 0.05, 0.009, "iron", IRON, up=(1, 0, 0))
        for zb in (0.95, 1.08, 1.2):
            bolt(g, (BX1 + 0.0365, yb_, zb), (1, 0, 0), 0.0105, 0.007)
    wear(g, (BX1 + 0.0342, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), (-0.5, 0.5, 0.82, 1.25), 8, rg, GREYWOOD, size=(0.05, 0.2), width=(0.006, 0.03), edge=0.05)
    for z0, z1 in ((0.80, 0.95), (0.954, 1.10)):
        dented(g, (-1.452, -BYI, z0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 2 * BYI, z1 - z0, 0.032, tone(rg, BLUE, 0.12), rg)
    for yy in (-0.5, 0.5):
        g.bx(-1.462, -1.45, yy - 0.04, yy + 0.04, 0.82, 0.84, "iron", IRON, 0.003)
        g.bx(-1.462, -1.45, yy - 0.04, yy + 0.04, 1.06, 1.08, "iron", IRON, 0.003)
        g.bx(-1.462, -1.45, yy - 0.012, yy + 0.012, 0.84, 1.06, "iron", IRON, 0.003)
        g.turn((-1.462, yy, 0.83), (0, 1, 0), [(0.0095, -0.04), (0.0095, 0.04)], "iron", IRON, 8, caps=False)
    wear(g, (-1.4525, 0, 0), (0, -1, 0), (0, 0, 1), (-1, 0, 0), (-0.5, 0.5, 0.82, 1.08), 10, rg, GREYWOOD, size=(0.05, 0.2), width=(0.006, 0.025), edge=0.04)
    # tail chains from the board's top corners to staples on the side boards, and hooks for the ropes
    for sg in (1, -1):
        g.bx(-1.468, -1.452, sg * 0.5 - 0.02, sg * 0.5 + 0.02, 1.07, 1.09, "iron", IRON, 0.003)
        g.turn((-1.468, sg * 0.5, 1.08), (-1, 0, 0), [(0.0, 0.0), (0.014, 0.0), (0.014, 0.003), (0.0, 0.003)], "iron", IRON, 10)
        chain_links(g, (-1.472, sg * 0.5, 1.075), (-1.368, sg * (BYI + 0.052), 1.0), 0.04, 0.03, 0.0033, rg)
        g.bx(-1.384, -1.348, *sorted((sg * (BYI + 0.024), sg * (BYI + 0.034))), 0.99, 1.012, "iron", IRON, 0.002)
        hook(g, (-1.366, sg * (BYI + 0.03), 1.0), (0, 0, 1), (-1, 0, 0), 0.05)
        for xh in (0.36, -0.02, -0.40, -0.62):
            g.bx(xh - 0.018, xh + 0.018, *sorted((sg * (BYI + 0.026), sg * (BYI + 0.034))), 1.06, 1.1, "iron", IRON, 0.002)
            hook(g, (xh, sg * (BYI + 0.034), 1.095), (0, 0, 1), (0, sg, 0), 0.07, 0.0068)


def cart_shafts(g, rg, tipx):
    """Two ash shafts bolted under the bed, ironed at the tips, tied by a turned stretcher and stayed to the head board."""
    def tp(x):
        return 1.0 - 0.3 * smooth((np.asarray(x) - 0.8) / 1.4)
    for sg in (1, -1):
        xs = np.linspace(-0.95, tipx[sg], 40)
        P = np.stack([xs, np.full_like(xs, sg * SHY), np.full_like(xs, SHZ)], 1)
        g.bar(P, 0.05, 0.065, "paint", tone(rg, RED, 0.1), taper=tp(xs), c=0.15)
        yo = sg * (SHY + 0.025)
        for xb in (-0.8, 0.2):
            g.bx(xb - 0.032, xb + 0.032, *sorted((sg * 0.478, sg * (SHY + 0.026))), SHZ + 0.03, SHZ + 0.04, "iron", tone(rg, IRON, 0.1), 0.003)
            g.bx(xb - 0.032, xb + 0.032, *sorted((yo, yo + sg * 0.008)), SHZ - 0.034, SHZ + 0.04, "iron", tone(rg, IRON, 0.1), 0.003)
            bolt(g, (xb, yo + sg * 0.008, SHZ + 0.012), (0, sg, 0), 0.0105, 0.007)
            bolt(g, (xb, yo + sg * 0.008, SHZ - 0.018), (0, sg, 0), 0.0105, 0.007)
        g.bx(-0.95, -0.35, *sorted((yo, yo + sg * 0.007)), SHZ - 0.03, SHZ + 0.03, "iron", tone(rg, IRON, 0.1), 0.003)
        for xb in (-0.88, -0.65, -0.42):
            bolt(g, (xb, yo + sg * 0.007, SHZ), (0, sg, 0), 0.0098, 0.006)
        # forged stay from the head board's top corner down to the shaft
        g.bar(curve([(BX1 + 0.034, sg * 0.50, 1.22), (BX1 + 0.17, sg * 0.52, 1.0), (BX1 + 0.33, yo + sg * 0.012, SHZ + 0.05)], 8), 0.034, 0.011, "iron", IRON, up=(1, 0, 0), c=0.25)
        bolt(g, (BX1 + 0.036, sg * 0.50, 1.22), (1, 0, 0), 0.011, 0.007)
        # iron tip and a hook for the trace
        tip = np.array((tipx[sg], sg * SHY, SHZ))
        g.turn(tip - np.array((0.17, 0, 0)), (1, 0, 0), [(0.0236, 0.0), (0.0285, 0.0), (0.0283, 0.15), (0.0325, 0.165), (0.0325, 0.178), (0.0235, 0.186), (0.0, 0.19)], "iron", tone(rg, IRON, 0.1), 14)
        g.turn(tip - np.array((0.5, 0, 0)), (1, 0, 0), [(0.0295, 0.0), (0.0345, 0.0), (0.0345, 0.022), (0.0295, 0.022)], "iron", tone(rg, IRON, 0.1), 14)
        hook(g, (tip[0] - 0.44, sg * (SHY + 0.03), SHZ + 0.014), (0, 0, 1), (1, 0, 0), 0.06)
    xc = 1.35
    g.turn((xc, 0.0, SHZ), (0, 1, 0), [(0.026, -0.56), (0.03, -0.54), (0.034, -0.44), (0.03, -0.33), (0.026, -0.2), (0.025, 0.0), (0.026, 0.2), (0.03, 0.33), (0.034, 0.44), (0.03, 0.54), (0.026, 0.56)], "paint", tone(rg, RED, 0.08), 14)
    for sg in (1, -1):
        g.turn((xc, sg * 0.48, SHZ), (0, sg, 0), [(0.036, 0.0), (0.036, 0.05), (0.0, 0.05)], "iron", tone(rg, IRON, 0.1), 14, caps=False)
        bolt(g, (xc, sg * (SHY + 0.0265), SHZ), (0, sg, 0), 0.012, 0.008)


def pile_height(sacks, X, Y):
    H = np.full(X.shape, FZ1)
    for c, axis, L, Wd, Hh in sacks:
        dx, dy = (X - c[0]) / (Wd / 2), (Y - c[1]) / (L / 2)
        q = 1 - np.abs(dx) ** 2.4 - np.abs(dy) ** 3.6
        top = c[2] - Hh * 0.18 + (Hh * 0.68) * np.clip(q, 0, None) ** 0.45
        H = np.where(q > 0, np.maximum(H, top), H)
    return H


def blur(Z, n):
    k = np.exp(-0.5 * (np.arange(-3 * n, 3 * n + 1) / n) ** 2)
    k /= k.sum()
    P = np.pad(Z, 3 * n, mode="edge")
    P = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 0, P)
    P = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, P)
    return P[3 * n:-3 * n, 3 * n:-3 * n]


def cart_load(g, rg, loads):
    """Sacks, the roped tarpaulin and two baskets, standing on the bed floor."""
    sacks = []
    rows = (((0.31, 0.90), (-0.13, 0.90), (-0.57, 0.90)), ((0.09, 1.098), (-0.35, 1.098)))
    cols = ((0.37, 0.27, 0.14), (0.4, 0.3, 0.17), (0.33, 0.25, 0.14), (0.43, 0.38, 0.28), (0.36, 0.27, 0.13))
    k = 0
    for r, row in enumerate(rows):
        for x, z in row:
            L, Wd, H = rg.uniform(0.88, 0.94), rg.uniform(0.43, 0.46), 0.28 - 0.01 * r
            c = np.array((x + rg.normal(0, 0.01), rg.normal(0, 0.012), z))
            sack(g, c, (0, 1, 0), L, Wd, H, rg, cols[k % 5], mouth=1 if rg.random() < 0.5 else -1)
            sacks.append((c, (0, 1, 0), L, Wd, H))
            k += 1
    # tarpaulin: draped over the pile, resting on the raves, hemmed, roped down
    xs, ys = np.linspace(-0.50, 0.52, 46), np.linspace(-0.60, 0.60, 48)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    H0 = pile_height(sacks, X, Y)
    env = blur(H0, 4)
    Z = np.maximum(env, H0 + 0.009)
    rave = 1.168 + 0.0 * Y
    side = smooth((np.abs(Y) - 0.40) / 0.14)
    Z = Z * (1 - side) + np.maximum(rave, 0) * side
    Z = np.maximum(Z, H0 * (np.abs(Y) < 0.5) + 0.006)
    Z = Z + 0.007 * np.sin(X * 17 + Y * 5 + 0.6) * (0.4 + 0.6 * side * 0) + 0.005 * np.sin(Y * 23 - X * 9) + 0.004 * rg.normal(size=Z.shape).clip(-2, 2) * 0
    Z = np.maximum(Z, H0 * (np.abs(Y) < 0.5) + 0.005)

    def bil(u, v):
        fu, fv = np.clip(u, 0, 1) * (len(xs) - 1), np.clip(v, 0, 1) * (len(ys) - 1)
        i0, j0 = np.minimum(fu.astype(int), len(xs) - 2), np.minimum(fv.astype(int), len(ys) - 2)
        a, b = fu - i0, fv - j0
        return (Z[i0, j0] * (1 - a) * (1 - b) + Z[i0 + 1, j0] * a * (1 - b) + Z[i0, j0 + 1] * (1 - a) * b + Z[i0 + 1, j0 + 1] * a * b)

    def S(u, v):
        x, y = xs[0] + (xs[-1] - xs[0]) * u, ys[0] + (ys[-1] - ys[0]) * v
        return np.stack([x + 0 * v, y + 0 * u, bil(u + 0 * v, v + 0 * u)], -1)
    TARP = (0.05, 0.056, 0.047)
    g.slab(S, len(xs), len(ys), 0.007, "cloth", tone(rg, TARP, 0.08), "cloth", (0.03, 0.03, 0.026))
    for A_, B_ in ((np.linspace(0, 1, 30), np.zeros(30)), (np.linspace(0, 1, 30), np.ones(30)), (np.zeros(30), np.linspace(0, 1, 30)), (np.ones(30), np.linspace(0, 1, 30))):
        g.tube(S(A_, B_) + np.array((0, 0, 0.002)), 0.0068, "cloth", tone(rg, TARP, 0.06), 6)
    # ropes over the tarp from hook to hook
    def zt(x, y):
        u, v = (x - xs[0]) / (xs[-1] - xs[0]), (y - ys[0]) / (ys[-1] - ys[0])
        return float(bil(np.array([u]), np.array([v]))[0])
    for xh in (0.36, -0.02, -0.40):
        yy = np.linspace(-0.56, 0.56, 13)
        top = [(xh + 0.008 * math.sin(y * 4), y, zt(xh, y) + 0.0105) for y in yy]
        pts = [(xh, 0.605, 1.045), (xh, 0.64, 1.1)] + [(xh, 0.612, zt(xh, 0.612) + 0.0105)] + top[::-1][:] + [(xh, -0.612, zt(xh, -0.612) + 0.0105), (xh, -0.64, 1.1), (xh, -0.605, 1.045)]
        rope(g, pts, 0.0085, (0.36, 0.28, 0.15), rg)
    # baskets behind the sacks, one heaped with potatoes, one with cabbages
    b1, b2 = (-1.04, 0.275, FZ1 - 0.002), (-1.03, -0.275, FZ1 - 0.002)
    apex1 = basket(g, b1, rg)
    basket(g, b2, rg, R0=0.165, R1=0.23, Hh=0.3)
    # a leather strap from the heaped basket's handle to the stake behind it, buckled
    P0, P1 = apex1 + np.array((0.0, 0.0, -0.004)), np.array((-1.31, 0.495, 1.075))
    strap(g, [P0, (P0 + P1) / 2 + np.array((0.0, 0.0, -0.045)), P1], 0.026, buckle=True, holes=5, up=(0, 0, 1), rg=rg)
    bolt(g, P1 + np.array((0.0, 0.0, 0.0)), (0, 0, 1), 0.011, 0.006)
    for i in range(34):
        a, r_ = rg.uniform(0, 2 * math.pi), 0.19 * math.sqrt(rg.uniform(0, 1))
        zh = FZ1 + 0.22 + 0.1 * (1 - (r_ / 0.19) ** 2) * rg.uniform(0.7, 1.1) + 0.02
        g.blob((b1[0] + r_ * math.cos(a), b1[1] + r_ * math.sin(a), min(zh, FZ1 + 0.36)), (0.032 * rg.uniform(0.9, 1.3), 0.026 * rg.uniform(0.9, 1.2), 0.025), "mud", tone(rg, (0.3, 0.22, 0.12), 0.15), int(rg.integers(1e6)), 0.22, nu=8, nv=5)
    for i in range(4):
        a, r_ = rg.uniform(0, 2 * math.pi), 0.1 * rg.uniform(0.2, 1)
        g.blob((b2[0] + r_ * math.cos(a), b2[1] + r_ * math.sin(a), FZ1 + 0.25 + 0.05 * rg.uniform(0, 1)), (0.1, 0.1, 0.08), "cloth", tone(rg, (0.1, 0.16, 0.05), 0.2), int(rg.integers(1e6)), 0.2, nu=12, nv=8)
    loads["sacks"] = sacks


def build_cart(col, spec, lights):
    x0, y0, yaw = spec.VEHICLES["cart"]
    mud = make_mud(spec)
    p = dict(CW)
    cam = -math.atan2(p["dish"], 0.45)
    hz = -wheel_zmin(p, cam)
    wl = Rig().sub(Rx(cam), (0, CY, hz))
    wr = Rig().sub(Rz(math.pi) @ Rx(cam), (0, -CY, hz))
    pts = tyre_points(p)
    Pw = (wl.W(pts), wr.W(pts))

    def tp(x):
        return 1.0 - 0.3 * smooth((x - 0.8) / 1.4)

    def tip_gap(pitch, sgn, x=2.45):
        rig, _ = fit(spec, x0, y0, yaw, hz, Pw, CY, pitch)
        b = rig.W((x, sgn * SHY, SHZ - 0.0325 * tp(x)))
        return float(b[2] - ground_at(spec, b[0], b[1]))
    lo, hi = 0.0, 0.6
    for _ in range(22):
        mid = (lo + hi) / 2
        if 0.5 * (tip_gap(mid, 1) + tip_gap(mid, -1)) > 0:
            lo = mid
        else:
            hi = mid
    pitch = (lo + hi) / 2
    rig, roll = fit(spec, x0, y0, yaw, hz, Pw, CY, pitch)
    GAPS["cart pitch deg"], GAPS["cart roll deg"] = round(math.degrees(pitch), 1), round(math.degrees(roll), 2)
    tipx = {}
    for sg in (1, -1):
        x = 2.45
        for _ in range(8):
            gp = tip_gap(pitch, sg, x)
            x = float(np.clip(x + (gp + 0.004) / max(math.tan(pitch), 0.05), 2.1, 3.0))
        tipx[sg] = x
    out = {}

    def new(seed):
        g = VG(seed, mud)
        g.rig = rig
        return g

    def done(g, name):
        out[name] = g.obj(col, PFX + "Cart_" + name)
        return out[name]
    for nm, wrig, seed in (("WheelL", wl, 51), ("WheelR", wr, 52)):
        g = new(seed)
        g.rig = rig.sub(wrig.R, wrig.t)
        wheel(g, p, seed)
        done(g, nm)
    Hc = wl.W((0, -p["dish"], 0))
    d = wl.R @ np.array((0, 1.0, 0))
    g = new(61)
    A = cart_wheels_axle(g, g.rng, Hc, d)
    cart_frame(g, g.rng, A)
    # the owner's name, painted on both sides of the rave boards: cream with a dark shadow, a little wavy as a signwriter's is
    for sg, ax in ((1, (-1, 0, 0)), (-1, (1, 0, 0))):
        g.label("J. HOLLAND", (-1.07, sg * (BYI + 0.0263), 1.036), ax, (0, 0, 1), (0, sg, 0), 0.092, "paint", CREAM, bold=0.012, shadow=(0.012, 0.012, 0.014), depth=0.0012, wob=0.004, seed=3 + sg, shear=0.08)
    g.label("No 7", (-1.4527, 0.0, 0.96), (0, -1, 0), (0, 0, 1), (-1, 0, 0), 0.07, "paint", CREAM, bold=0.01, shadow=(0.012, 0.012, 0.014), depth=0.001, wob=0.004, seed=9)
    done(g, "Bed")
    g = new(62)
    cart_shafts(g, g.rng, tipx)
    done(g, "Shafts")
    g = new(63)
    loads = {}
    cart_load(g, g.rng, loads)
    done(g, "Load")
    # a small candle lamp on a bracket at the near-side tail: lit, so the load and the name can be read
    lamp = cab_lamp(2)
    me = lamp.mesh(PFX + "Cart_Lamp")
    LP, LR, LSC = (-1.40, 0.69, 1.02), Rz(math.pi / 2), 0.52
    out["Lamp"] = instance(col, PFX + "Cart_Lamp", me, rig, LP, LSC, LR)
    out["Flame"] = instance(col, PFX + "Cart_Flame", flame_mesh().mesh(PFX + "Cart_Flame"), rig, LP, LSC, LR)
    out["Flame"].visible_shadow = False
    g = new(65)
    g.bx(-1.43, -1.37, *sorted((0.571, 0.58)), 0.925, 1.015, "iron", IRON, 0.003)
    bolt(g, (-1.43, 0.58, 0.95), (0, 1, 0), 0.0095, 0.006)
    bolt(g, (-1.37, 0.58, 0.99), (0, 1, 0), 0.0095, 0.006)
    g.bar([(-1.40, 0.58, 0.955), (-1.40, 0.625, 0.975), (-1.40, 0.658, 1.016)], 0.03, 0.008, "iron", IRON, up=(1, 0, 0))
    done(g, "LampBracket")
    lights.append(("Lamp_CartTail", tuple(rig.W(np.asarray(LP) + LR @ np.array((-0.012, 0.0, 0.165)) * LSC)), 14.0, (1.0, 0.68, 0.37), 0.03))
    # chock: a broken sett wedged in front of the left tyre, touching tyre and setts
    g = VG(64, mud)
    gx = 0.2546 + 0.085 - 0.024
    pos = rig.W((gx, CY + 0.0, 0.0))
    gz = ground_at(spec, pos[0], pos[1])
    g.blob((pos[0], pos[1], gz + 0.062), (0.085, 0.065, 0.062), "stone", tone(g.rng, (0.17, 0.16, 0.15), 0.15), 8, 0.22, R=Rz(yaw), nu=12, nv=8)
    out["Chock"] = g.obj(col, PFX + "Cart_Chock")
    chock_report("cart", spec, g, wl.W(pts), rig)
    GAPS["cart wheel L"] = round(ground_gap(spec, rig, wl.W(pts)), 4)
    GAPS["cart wheel R"] = round(ground_gap(spec, rig, wr.W(pts)), 4)
    for sg in (1, -1):
        GAPS["cart shaft tip %s" % ("L" if sg > 0 else "R")] = round(tip_gap(pitch, sg, tipx[sg]), 4)
    return out, rig


def build(col, spec):
    LIGHTS.clear()
    GAPS.clear()
    build_hansom(col, spec, LIGHTS)
    build_cart(col, spec, LIGHTS)
    print("PART STATS vehicles gaps (m, negative = sunk into the setts):", dict(GAPS))
