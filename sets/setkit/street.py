"""setkit.street: a Victorian London street in real geometry (brick by brick, sett by sett), for night and dusk exteriors.

Everything is numpy arrays written straight to meshes, one object per house, so a near house (about 110k triangles) takes a
second or two. Colour lives in one point attribute "st_c" (rgb = the piece's own colour, a = soot), read by the MAT_st_*
materials. Every wall is a Face: a point on it, `normal` out to the street; a runs to the viewer's RIGHT, z up, d out.
Functions that light something return (objects, lights): entries (name, (x, y, z), watts, (r, g, b), radius) named "Lamp_*" are
gas lamps, "Shop_*" the burner inside a shop window; entries named "Window_*" carry a sixth item, the wall normal, and are area lights spilling out of a lit window.
"""
import math

import bpy
import numpy as np

from . import core

GAS = (1.0, 0.68, 0.37)
STOCK, RED, PLUM, GREY = (0.29, 0.205, 0.11), (0.25, 0.092, 0.052), (0.165, 0.098, 0.068), (0.2, 0.17, 0.13)
PORTLAND, YORK, GRANITE, SLATE = (0.42, 0.40, 0.35), (0.2, 0.185, 0.155), (0.15, 0.15, 0.155), (0.06, 0.065, 0.078)
UP = np.array((0.0, 0.0, 1.0))


# ------------------------------------------------------------------------------------------------ materials
def _nodes(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    return m, nt, nt.nodes["Principled BSDF"], nt.nodes.new, nt.links.new


def _surface(name, scale=3.0, vary=0.35, rough=(0.65, 0.95), soot=1.0, bump=0.25, dist=0.004, wet=0.0, fine=60.0, stretch=(1, 1, 1), spec=0.4):
    """st_c rgb x two noises, soot from st_c alpha, a bump, and a wet film (value node "st_wet", set by set_wet)."""
    m, nt, b, N, L = _nodes(name)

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

    def mix(f, a, c, mode="MIX"):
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
    geo, mp = N("ShaderNodeNewGeometry"), N("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = stretch
    L(geo.outputs["Position"], mp.inputs[0])

    def noise(s, det=5.0):
        n = N("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = s, det, 0.62
        L(mp.outputs[0], n.inputs["Vector"])
        return n.outputs[0]
    n0, n1, n2 = noise(0.45, 3.0), noise(scale), noise(fine, 3.0)
    at = N("ShaderNodeAttribute")
    at.attribute_name = "st_c"
    val = math_("ADD", remap(n1, 0.25, 0.75, 1 - vary, 1 + vary), remap(n2, 0.3, 0.7, -0.16, 0.16))
    cv = N("ShaderNodeCombineColor")
    for i in range(3):
        L(val, cv.inputs[i])
    col = mix(1.0, at.outputs["Color"], cv.outputs[0], "MULTIPLY")
    sf = math_("MULTIPLY", math_("MULTIPLY", at.outputs["Alpha"], soot), remap(math_("ADD", math_("MULTIPLY", n0, 0.6), math_("MULTIPLY", n1, 0.4)), 0.34, 0.6, 0.35, 1.25), True)
    col = mix(sf, col, (0.016, 0.0145, 0.0135))
    w = N("ShaderNodeValue")
    w.name = w.label = "st_wet"
    m["st_wet"] = wet
    w.outputs[0].default_value = wet
    film = math_("MULTIPLY", w.outputs[0], remap(math_("ADD", math_("MULTIPLY", n0, 0.6), math_("MULTIPLY", n1, 0.4)), 0.38, 0.6, 0.35, 1.0), True)
    col = mix(math_("MULTIPLY", film, 0.45), col, (0.0, 0.0, 0.0))
    r = N("ShaderNodeMix")
    L(film, r.inputs[0])
    L(remap(n1, 0.25, 0.75, *rough), r.inputs[2])
    r.inputs[3].default_value = 0.13
    L(col, b.inputs["Base Color"])
    L(r.outputs[0], b.inputs["Roughness"])
    b.inputs["Specular IOR Level"].default_value = spec
    bp = N("ShaderNodeBump")
    bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = min(1.0, bump * 2), dist
    L(math_("ADD", n1, math_("MULTIPLY", n2, 0.35)), bp.inputs["Height"])
    L(bp.outputs[0], b.inputs["Normal"])
    return m


def _glass():
    m, nt, b, N, L = _nodes("MAT_st_glass")
    nt.nodes.remove(b)
    tr, df, mx, mx2, lw, ns, bp, geo, mr = (N("ShaderNode" + k) for k in ("BsdfTransparent", "BsdfDiffuse", "MixShader", "MixShader", "Fresnel", "TexNoise", "Bump", "NewGeometry", "MapRange"))
    try:
        gl = N("ShaderNodeBsdfAnisotropic")
    except RuntimeError:
        gl = N("ShaderNodeBsdfGlossy")
    tr.inputs[0].default_value = (0.86, 0.88, 0.84, 1)
    gl.inputs["Roughness"].default_value = 0.035
    df.inputs[0].default_value = (0.035, 0.032, 0.028, 1)
    ns.inputs["Scale"].default_value = 5.0
    L(geo.outputs["Position"], ns.inputs["Vector"])
    bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = 0.35, 0.004
    L(ns.outputs[0], bp.inputs["Height"])
    L(bp.outputs[0], gl.inputs["Normal"])
    lw.inputs[0].default_value = 1.75
    L(ns.outputs[0], mr.inputs[0])                                      # grime, thick on some panes and thin on others
    for i, v in enumerate((0.35, 0.75, 0.04, 0.3)):
        mr.inputs[i + 1].default_value = v
    for a, c in ((mr.outputs[0], mx2.inputs[0]), (tr.outputs[0], mx2.inputs[1]), (df.outputs[0], mx2.inputs[2]), (lw.outputs[0], mx.inputs[0]), (mx2.outputs[0], mx.inputs[1]), (gl.outputs[0], mx.inputs[2]),
                 (mx.outputs[0], nt.nodes["Material Output"].inputs[0])):
        L(a, c)
    return m


def _glow():
    """Emission = st_c rgb x the value node "st_lit" (rooms are baked into the attribute when they are built)."""
    m, nt, b, N, L = _nodes("MAT_st_glow")
    nt.nodes.remove(b)
    em, at, v, ns, mr, mu, geo = (N("ShaderNode" + k) for k in ("Emission", "Attribute", "Value", "TexNoise", "MapRange", "Math", "NewGeometry"))
    at.attribute_name = "st_c"
    v.name = v.label = "st_lit"
    v.outputs[0].default_value = 1.0
    ns.inputs["Scale"].default_value = 9.0
    mu.operation = "MULTIPLY"
    for i, q in enumerate((0.3, 0.7, 0.8, 1.2)):
        mr.inputs[i + 1].default_value = q
    for a, c in ((geo.outputs["Position"], ns.inputs["Vector"]), (ns.outputs[0], mr.inputs[0]), (mr.outputs[0], mu.inputs[0]), (v.outputs[0], mu.inputs[1]), (at.outputs["Color"], em.inputs[0]), (mu.outputs[0], em.inputs[1]),
                 (em.outputs[0], nt.nodes["Material Output"].inputs[0])):
        L(a, c)
    m.cycles.emission_sampling = "NONE"
    return m


def _water():
    m, nt, b, N, L = _nodes("MAT_st_water")
    b.inputs["Base Color"].default_value = (0.012, 0.011, 0.009, 1)
    b.inputs["Roughness"].default_value = 0.03
    b.inputs["Specular IOR Level"].default_value = 0.6
    return m


_MAKE = {
    "brick": lambda: _surface("MAT_st_brick", 14.0, 0.28, (0.72, 0.96), 0.95, 0.35, 0.003, 0.22, 110.0),
    "mortar": lambda: _surface("MAT_st_mortar", 9.0, 0.3, (0.85, 1.0), 0.9, 0.4, 0.003, 0.1, 140.0),
    "stone": lambda: _surface("MAT_st_stone", 5.0, 0.22, (0.6, 0.9), 1.0, 0.25, 0.003, 0.35, 90.0),
    "flag": lambda: _surface("MAT_st_flag", 4.0, 0.3, (0.5, 0.85), 1.0, 0.22, 0.004, 0.85, 70.0),
    "granite": lambda: _surface("MAT_st_granite", 22.0, 0.3, (0.42, 0.75), 1.0, 0.25, 0.003, 0.95, 160.0, spec=0.5),
    "mud": lambda: _surface("MAT_st_mud", 12.0, 0.4, (0.5, 0.9), 1.0, 0.5, 0.008, 0.5, 60.0),
    "slate": lambda: _surface("MAT_st_slate", 7.0, 0.3, (0.4, 0.75), 1.0, 0.2, 0.002, 0.7, 60.0, spec=0.5),
    "paint": lambda: _surface("MAT_st_paint", 8.0, 0.25, (0.3, 0.6), 0.9, 0.15, 0.0012, 0.15, 90.0, (1, 1, 0.25), spec=0.5),
    "timber": lambda: _surface("MAT_st_timber", 16.0, 0.45, (0.6, 0.9), 1.0, 0.35, 0.002, 0.2, 90.0, (1, 1, 0.08)),
    "plaster": lambda: _surface("MAT_st_plaster", 2.2, 0.3, (0.75, 0.95), 1.0, 0.2, 0.004, 0.12, 40.0),
    "iron": lambda: _surface("MAT_st_iron", 18.0, 0.35, (0.35, 0.62), 0.8, 0.2, 0.001, 0.25, 90.0, spec=0.5),
    "cloth": lambda: _surface("MAT_st_cloth", 10.0, 0.2, (0.9, 1.0), 0.8, 0.2, 0.001, 0.0, 220.0, spec=0.1),
    "glass": _glass, "glow": _glow, "water": _water}


def mat(key):
    """A shared street material: brick mortar stone flag granite mud slate paint timber plaster iron cloth glass glow water."""
    return bpy.data.materials.get("MAT_st_" + key) or _MAKE[key]()


def set_wet(k=1.0):
    """How wet the street is: 0 dry, 1 the default after rain."""
    for m in bpy.data.materials:
        if "st_wet" in m:
            m.node_tree.nodes["st_wet"].outputs[0].default_value = min(1.0, m["st_wet"] * k)


def set_lit(k=1.0):
    """Brightness of every lit window and flame."""
    mat("glow").node_tree.nodes["st_lit"].outputs[0].default_value = k


def picture(art):
    """A material showing sets/art/<art>, its transparent edges cut out, dirtied."""
    nm = "MAT_st_pic_" + art.split("/")[-1].rsplit(".", 1)[0]
    if nm in bpy.data.materials:
        return bpy.data.materials[nm]
    m, nt, b, N, L = _nodes(nm)
    im, mx, ns, mr, cb = (N("ShaderNode" + k) for k in ("TexImage", "Mix", "TexNoise", "MapRange", "CombineColor"))
    im.image = bpy.data.images.load(str(core.SETS / "art" / art), check_existing=True)
    ns.inputs["Scale"].default_value, ns.inputs["Detail"].default_value = 3.0, 6.0
    L(ns.outputs[0], mr.inputs[0])
    for i, v in enumerate((0.3, 0.75, 0.95, 0.35)):
        mr.inputs[i + 1].default_value = v
    for i, k in enumerate((1.0, 0.95, 0.85)):
        mu = N("ShaderNodeMath")
        mu.operation = "MULTIPLY"
        mu.inputs[1].default_value = k
        L(mr.outputs[0], mu.inputs[0])
        L(mu.outputs[0], cb.inputs[i])
    mx.data_type, mx.blend_type = "RGBA", "MULTIPLY"
    mx.inputs[0].default_value = 1.0
    L(im.outputs["Color"], mx.inputs[6])
    L(cb.outputs[0], mx.inputs[7])
    L(mx.outputs[2], b.inputs["Base Color"])
    L(im.outputs["Alpha"], b.inputs["Alpha"])
    b.inputs["Roughness"].default_value = 0.55
    return m


# ------------------------------------------------------------------------------------------------ geometry
def vn(x, y, seed=0):
    """Value noise 0..1 on arrays."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    T = np.random.default_rng(977 + seed).random((64, 64))
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x - xi, y - yi
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)

    def g(i, j):
        return T[(xi + i) % 64, (yi + j) % 64]
    return (g(0, 0) * (1 - u) + g(1, 0) * u) * (1 - v) + (g(0, 1) * (1 - u) + g(1, 1) * u) * v


def sm(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Face:
    """A wall plane: origin, normal (out to the viewer); `up` tilts it (roof slopes). P(a, z, d) -> points."""

    def __init__(self, origin, normal, up=(0, 0, 1)):
        self.O, self.N, self.U = np.array(origin, float), core.unit(normal), core.unit(up)
        self.A = np.cross(self.U, self.N)

    def P(self, a, z, d=0.0):
        a, z, d = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float), np.asarray(d, float))
        return self.O + a[..., None] * self.A + z[..., None] * self.U + d[..., None] * self.N

    def sub(self, a=0.0, z=0.0, d=0.0, turn=0.0):
        """Another Face with its origin at (a, z, d), turned about the up axis by `turn` degrees (90 = facing along +a)."""
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        return Face(self.P(a, z, d), c * self.N + s * self.A, self.U)

    def rolled(self, t):
        """The same plane with its axes rolled by t radians (things hung a little crooked)."""
        f = Face(self.O, self.N, self.U)
        f.A, f.U = self.A * math.cos(t) + self.U * math.sin(t), self.U * math.cos(t) - self.A * math.sin(t)
        return f


def _box_template():
    """A unit box with chamfered edges: corner signs, inset directions, outward quads and corner triangles."""
    corners = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    idx = {s: i for i, s in enumerate(corners)}
    S, K = np.array([s for s in corners for _ in range(3)], float), np.array([k for _ in corners for k in range(3)])
    off = -S.copy()
    off[np.arange(24), K] = 0

    def v(k, **q):
        return idx[(q["x"], q["y"], q["z"])] * 3 + k
    ax, quads = "xyz", []
    for k in range(3):
        a, b = [i for i in range(3) if i != k]
        for s in (-1, 1):
            quads.append([v(k, **{ax[k]: s, ax[a]: p, ax[b]: q}) for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    for k, a in ((0, 1), (0, 2), (1, 2)):
        b = 3 - k - a
        for s in (-1, 1):
            for t in (-1, 1):
                lo, hi = {ax[k]: s, ax[a]: t, ax[b]: -1}, {ax[k]: s, ax[a]: t, ax[b]: 1}
                quads.append([v(k, **lo), v(k, **hi), v(a, **hi), v(a, **lo)])
    tris = [[i * 3, i * 3 + 1, i * 3 + 2] for i in range(8)]
    P = S + off * 0.2

    def orient(fs):
        out = []
        for f in fs:
            p = P[f]
            out.append(f if np.cross(p[1] - p[0], p[2] - p[0]) @ p.mean(0) > 0 else f[::-1])
        return np.array(out)
    return S, off, orient(quads), orient(tris)


_BOX = _box_template()


class Geo:
    """Collects vertices, faces, materials and colours; obj() writes one mesh object."""

    def __init__(self, seed=1):
        self.v, self.c, self.f, self.n, self.mats = [], [], [], 0, []
        self.rng = np.random.default_rng(seed)

    def add(self, V, F, m, col, soot=0.0):
        """V (n, 3); F (m, k) indices into V; m material key; col (3,) or (n, 3); soot scalar or (n,)."""
        V, F = np.asarray(V, float).reshape(-1, 3), np.asarray(F, int)
        if len(V) == 0 or len(F) == 0:
            return
        if m not in self.mats:
            self.mats.append(m)
        C = np.empty((len(V), 4))
        C[:, :3], C[:, 3] = col, soot
        self.v.append(V)
        self.c.append(C)
        self.f.append((F + self.n, self.mats.index(m)))
        self.n += len(V)

    def quads(self, P, m, col, soot=0.0):
        """Separate quads P (n, 4, 3); col (3,) or (n, 3)."""
        P = np.asarray(P, float).reshape(-1, 4, 3)
        n = len(P)
        self.add(P, np.arange(4 * n).reshape(n, 4), m, np.repeat(np.broadcast_to(np.asarray(col, float), (n, 3)), 4, 0), np.repeat(np.broadcast_to(soot, (n,)), 4))

    def grid(self, P, m, col, soot=0.0):
        """A sheet P (nu, nv, 3); col (3,) or (nu, nv, 3)."""
        nu, nv = P.shape[:2]
        i = np.arange(nu * nv).reshape(nu, nv)
        F = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
        col, soot = np.asarray(col, float), np.asarray(soot, float)
        self.add(P, F, m, col.reshape(-1, 3) if col.ndim > 1 else col, soot.ravel() if soot.ndim else soot)

    def blocks(self, f, Q, d0, d1, r, m, col, soot=0.0, jit=0.0):
        """Chamfered prisms standing on face f: Q (n, 4, 2) corners (a, z) anticlockwise from bottom left, from depth d0 to d1."""
        Q = np.asarray(Q, float).reshape(-1, 4, 2)
        n = len(Q)
        d1 = np.broadcast_to(np.broadcast_to(np.asarray(d1, float), (n,))[:, None] + (self.rng.normal(0, jit, (n, 4)) if jit else 0.0), (n, 4))
        e1, e2 = np.roll(Q, -1, 1) - Q, np.roll(Q, 1, 1) - Q
        e1, e2 = (e / np.maximum(np.linalg.norm(e, axis=2, keepdims=True), 1e-9) for e in (e1, e2))
        I = Q + r * (e1 + e2)
        R = np.stack([f.P(Q[..., 0], Q[..., 1], d0), f.P(Q[..., 0], Q[..., 1], d1 - r), f.P(I[..., 0], I[..., 1], d1)], 1)
        t = [(k * 4 + i, k * 4 + (i + 1) % 4, k * 4 + 4 + (i + 1) % 4, k * 4 + 4 + i) for k in range(2) for i in range(4)] + [(8, 9, 10, 11)]
        self.add(R, (np.arange(n)[:, None, None] * 12 + np.array(t)[None]).reshape(-1, 4), m, np.repeat(np.broadcast_to(np.asarray(col, float), (n, 3)), 12, 0), np.repeat(np.broadcast_to(soot, (n,)), 12))

    def rects(self, f, R, d0, d1, r, m, col, soot=0.0, jit=0.0):
        """blocks from rectangles R [(a0, a1, z0, z1), ..]."""
        R = np.asarray(R, float).reshape(-1, 4)
        self.blocks(f, np.stack([R[:, [0, 2]], R[:, [1, 2]], R[:, [1, 3]], R[:, [0, 3]]], 1), d0, d1, r, m, col, soot, jit)

    def box(self, f, B, m, col, r=0.004, soot=0.0):
        """Closed chamfered boxes B [(a0, a1, z0, z1, d0, d1), ..] on face f; r chamfer."""
        B = np.asarray(B, float).reshape(-1, 6)
        pos, off, Fq, Ft = _BOX
        n, k = len(B), self.n
        c, h = (B[:, 1::2] + B[:, 0::2]) / 2, np.abs(B[:, 1::2] - B[:, 0::2]) / 2
        rr = np.minimum(r, h.min(1) * 0.6)
        p = c[:, None] + h[:, None] * pos[None] + rr[:, None, None] * off[None]
        base = np.arange(n)[:, None, None] * 24
        self.add(f.P(p[..., 0], p[..., 1], p[..., 2]), (base + Fq[None]).reshape(-1, 4), m, np.repeat(np.broadcast_to(np.asarray(col, float), (n, 3)), 24, 0), np.repeat(np.broadcast_to(soot, (n,)), 24))
        self.f.append(((base + Ft[None]).reshape(-1, 3) + k, self.mats.index(m)))

    def extrude(self, f, prof, a0, a1, m, col, soot=0.0):
        """A closed profile [(d, z), ..] drawn along a from a0 to a1, with ends."""
        p = np.array(prof, float)
        if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) > 0:
            p = p[::-1]
        n = len(p)
        V = np.concatenate([f.P(a, p[:, 1], p[:, 0]) for a in (a0, a1)])
        i = np.arange(n)
        self.add(V, np.stack([i, (i + 1) % n, (i + 1) % n + n, i + n], 1), m, col, soot)
        self.add(V[:n], [list(range(n))[::-1]], m, col, soot)
        self.add(V[n:], [list(range(n))], m, col, soot)

    def lathe(self, f, a, d, prof, m, col, seg=16, soot=0.0, flute=0.0, sq=False):
        """A turned shape [(radius, z), ..] (bottom up) standing at (a, d) on face f; flute 0..1 cuts flutes; sq = a square plan."""
        p = np.array(prof, float)
        seg = 4 if sq else seg
        th = 2 * np.pi * np.arange(seg) / seg + (np.pi / 4 if sq else 0)
        k = (1 - flute * (np.arange(seg) % 2)) if flute else np.ones(seg)
        V = f.P(a + p[:, 0:1] * np.cos(th) * k, p[:, 1:2] + th * 0, d + p[:, 0:1] * np.sin(th) * k)
        n, i = len(p), np.arange(seg)
        F = np.concatenate([np.stack([r * seg + i, r * seg + (i + 1) % seg, (r + 1) * seg + (i + 1) % seg, (r + 1) * seg + i], 1) for r in range(n - 1)])
        self.add(V, F[:, ::-1], m, col, soot)
        if p[-1, 0] > 1e-4:
            self.add(V[-1], [list(range(seg))[::-1]], m, col, soot)

    def tube(self, pts, r, m, col, seg=10, soot=0.0):
        """A round rod through world points."""
        P = np.array(pts, float)
        T = np.gradient(P, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        ref = np.array((0.31, 0.17, 0.93)) if abs(T[0, 2]) < 0.8 else np.array((0.9, 0.3, 0.1))
        X = np.cross(T, ref)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Y = np.cross(T, X)
        th = 2 * np.pi * np.arange(seg) / seg
        rr = np.broadcast_to(np.asarray(r, float), (len(P),))[:, None, None]
        V = P[:, None] + rr * (np.cos(th)[None, :, None] * X[:, None] + np.sin(th)[None, :, None] * Y[:, None])
        i = np.arange(seg)
        F = np.concatenate([np.stack([k * seg + i, k * seg + (i + 1) % seg, (k + 1) * seg + (i + 1) % seg, (k + 1) * seg + i], 1) for k in range(len(P) - 1)])
        self.add(V, F, m, col, soot)
        self.add(V[0], [list(range(seg))[::-1]], m, col, soot)
        self.add(V[-1], [list(range(seg))], m, col, soot)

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
            me.materials.append(mat(k))
        me.polygons.foreach_set("use_smooth", np.ones(len(size), bool))
        me.set_sharp_from_angle(angle=math.radians(angle))
        return me

    def obj(self, col, name, angle=38.0):
        return core.link(col, name, self.mesh(name, angle))


def _tones(rng, colour, n, s=0.17):
    """n variations of a colour."""
    return np.array(colour)[None] * np.exp(rng.normal(0, s, n))[:, None] * np.stack([1 + rng.normal(0, 0.06, n), np.ones(n), 1 + rng.normal(0, 0.08, n)], 1)


# ------------------------------------------------------------------------------------------------ brickwork
MORTAR = (0.15, 0.135, 0.11)


def hole(a0, a1, z0, z1):
    """A rectangular hole for brick_wall: rows return their blocked span."""
    return lambda z: (a0, a1) if z0 < z < z1 else None


def brick_wall(g, f, a0, a1, z0, z1, holes=(), colour=STOCK, soot=0.35, stain=None, bond="flemish", patches=(), detail=2, seed=1, proud=0.009, mortar=MORTAR):
    """Real bricks (225 x 75 mm gauge, recessed joints) on face f. holes: functions z -> (a0, a1) or None (see hole, arch_hole).
    stain(a, z) -> extra soot 0..1; patches [(a, z, half width, half height, colour)] are later repairs. detail 1 = true rectangles."""
    rng = np.random.default_rng(100 + seed)
    H, B, M = 0.075, [], []
    for row in range(int(round((z1 - z0) / H))):
        z = z0 + row * H
        segs, x = [], a0
        for lo, hi in sorted(h for h in (fn(z + H / 2) for fn in holes) if h):
            if lo > x + 0.01:
                segs.append((x, min(lo, a1)))
            x = max(x, hi)
        if x < a1 - 0.01:
            segs.append((x, a1))
        if bond == "english":
            u = 0.225 if row % 2 else 0.1125
            e = a0 - (0.05625 if row % 2 else 0.0) + u * np.arange(int((a1 - a0) / u) + 3)
        else:
            e = a0 - (0.16875 if row % 2 else 0.0) + np.concatenate([[0], np.cumsum(np.tile((0.225, 0.1125), int((a1 - a0) / 0.3375) + 3))])
        for s0, s1 in segs:
            lo, hi = np.maximum(e[:-1], s0), np.minimum(e[1:], s1)
            k = hi - lo > 0.03
            B.append(np.stack([lo[k], hi[k], np.full(k.sum(), z), np.full(k.sum(), min(z + H, z1))], 1))
            M.append((s0, s1, z, min(z + H, z1)))
    if not B:
        return
    B, M = np.concatenate(B), np.array(M)
    n = len(B)
    am, zm = (B[:, 0] + B[:, 1]) / 2, (B[:, 2] + B[:, 3]) / 2

    def so(a, z):
        return np.clip(soot * (0.55 + 0.9 * vn(a * 0.7 + seed, z * 0.6, seed)) + (stain(a, z) if stain else 0.0), 0, 0.93)
    C = _tones(rng, colour, n)
    for pa, pz, ha, hz, pc in patches:
        k = (np.abs(am - pa) < ha * (0.8 + 0.4 * vn(zm * 6, 0.0, seed + 3))) & (np.abs(zm - pz) < hz)
        C[k] = _tones(rng, pc, int(k.sum())) * 1.1
    C[rng.random(n) < 0.045] *= 0.42                                       # over-fired headers
    d = proud + rng.normal(0, 0.0013, n)
    spall = rng.random(n) < 0.02                                           # faces blown by frost
    d[spall] -= 0.007
    C[spall] *= 1.25
    J = rng.uniform(0.0035, 0.0062, (n, 4))
    R = np.stack([B[:, 0] + J[:, 0], B[:, 1] - J[:, 1], B[:, 2] + J[:, 2], B[:, 3] - J[:, 3]], 1)
    Q = np.stack([R[:, [0, 2]], R[:, [1, 2]], R[:, [1, 3]], R[:, [0, 3]]], 1)
    if detail > 1:
        Q += rng.normal(0, 0.0012, Q.shape)
    g.blocks(f, Q, -0.004, d, 0.0032, "brick", C, so(am, zm), 0.0008 if detail > 1 else 0.0)
    g.quads(f.P(M[:, [0, 1, 1, 0]], M[:, [2, 2, 3, 3]], 0.001), "mortar", mortar, so((M[:, 0] + M[:, 1]) / 2, M[:, 2]) * 0.9)


def jambs(g, f, a0, a1, z0, z1, depth, colour=STOCK, soot=0.3, paint=None, seed=1):
    """The brick sides of an opening (or lime-rendered, paint=(r, g, b)), and its soffit."""
    rng = np.random.default_rng(seed)
    for a, turn in ((a0, 90.0), (a1, -90.0)):
        s = f.sub(a, 0, 0, turn)
        lo, hi = (-depth, 0.0) if s.A @ f.N > 0 else (0.0, depth)
        if paint is not None:
            g.box(s, [(lo, hi, z0, z1, -0.02, 0.004)], "plaster", paint, 0.003, soot)
            continue
        n = max(1, int(round((z1 - z0) / 0.075)))
        z = z0 + 0.075 * np.arange(n)
        g.rects(s, np.stack([np.full(n, lo + 0.002), np.full(n, hi - 0.002), z + 0.004, np.minimum(z + 0.071, z1)], 1), -0.004, 0.004, 0.003, "brick", _tones(rng, colour, n), soot)
        g.quads(s.P([lo, hi, hi, lo], [z0, z0, z1, z1], -0.001), "mortar", MORTAR, soot)
    g.quads(f.P([a0, a1, a1, a0], z1, [-depth, -depth, 0.0, 0.0]), "mortar", (0.12, 0.1, 0.08), soot)


def flat_arch(g, f, a0, a1, z, h=0.3, kind="rubbed", colour=RED, soot=0.3, seed=1):
    """A window head on face f over a0..a1 at height z: "rubbed" (splayed gauged bricks), "segment" (rough brick ring) or
    "stone" (a Portland lintel, sometimes with a raised keystone). Returns the hole it needs in the wall."""
    rng = np.random.default_rng(seed)
    w, c = a1 - a0, (a0 + a1) / 2
    if kind == "stone":
        g.box(f, [(a0 - 0.11, a1 + 0.11, z, z + 0.225, -0.1, 0.022)], "stone", PORTLAND, 0.008, soot)
        if seed % 2:
            g.blocks(f, [[(c - 0.07, z - 0.012), (c + 0.07, z - 0.012), (c + 0.1, z + 0.262), (c - 0.1, z + 0.262)]], -0.02, 0.05, 0.008, "stone", PORTLAND, soot)
        return hole(a0 - 0.11, a1 + 0.11, z - 0.01, z + 0.225)
    n = int(round(w / 0.0775)) | 1
    rub = kind == "rubbed"
    sp, bow, j = (0.12, 0.0, 0.0012) if rub else (0.07, 0.09, 0.005)
    e0, e1 = np.linspace(a0, a1, n + 1), np.linspace(a0 - sp, a1 + sp, n + 1)

    def b(e):
        return bow * np.clip(1 - ((e - c) / (w / 2 + 0.1)) ** 2, 0, 1)
    Q = np.stack([np.stack([e0[:-1] + j, z + b(e0[:-1])], 1), np.stack([e0[1:] - j, z + b(e0[1:])], 1), np.stack([e1[1:] - j, z + h + b(e1[1:])], 1), np.stack([e1[:-1] + j, z + h + b(e1[:-1])], 1)], 1)
    g.blocks(f, Q, -0.1, 0.012, 0.0022, "brick", _tones(rng, colour, n, 0.1), soot)
    if not rub:                                                                            # the board that fills the curve over a square frame
        g.box(f, [(a0, a1, z - 0.012, z + 0.1, -0.16, -0.085)], "paint", (0.16, 0.15, 0.12), 0.004, soot)
    t = 0.0 if rub else 0.05
    g.quads(f.P([a0 - 0.035, a1 + 0.035, a1 + sp + 0.035, a0 - sp - 0.035], [z, z, z + h + t, z + h + t], 0.003), "mortar", (0.17, 0.155, 0.13), soot)

    def fn(q):
        t = sp * min(max((q - z) / h, 0.0), 1.0)
        return (a0 - t, a1 + t) if z - 0.01 < q < z + h + (0.0 if rub else 0.04) else None
    return fn


# ------------------------------------------------------------------------------------------------ rooms, curtains, windows, doors
PAPERS = [(0.5, 0.4, 0.26), (0.34, 0.4, 0.28), (0.5, 0.28, 0.2), (0.45, 0.42, 0.36), (0.3, 0.33, 0.4)]


def lit_room(g, f, a0, a1, z0, z1, d, depth=1.5, power=1.0, seed=1, lamp=None):
    """A shallow room behind an opening, its gaslight baked into the glow material: wallpaper, ceiling, floor, a rail and a
    picture. power 0 = an unlit room. lamp = (a, z, d) of its burner."""
    rng = np.random.default_rng(seed)
    dark = power <= 0
    pap, ceil, flo = np.array(PAPERS[seed % len(PAPERS)]), np.array((0.5, 0.46, 0.38)), np.array((0.16, 0.1, 0.06))
    la, lz, ld = lamp or (rng.uniform(a0 + 0.2, a1 - 0.2), z0 + (z1 - z0) * rng.uniform(0.55, 0.8), d - depth * rng.uniform(0.35, 0.7))
    Lp = f.P(la, lz, ld)
    X, Y = np.meshgrid(np.linspace(0, 1, 2 if dark else 9), np.linspace(0, 1, 2 if dark else 9), indexing="ij")
    A, Z, D = a0 + (a1 - a0) * X, z0 + (z1 - z0) * Y, d - depth * X
    AY = a0 + (a1 - a0) * Y
    for P, N, c in ((f.P(A, Z, d - depth), f.N, pap), (f.P(a0, Z, D), f.A, pap * 0.9), (f.P(a1, Z, D), -f.A, pap * 0.9), (f.P(AY, z1, D), -f.U, ceil), (f.P(AY, z0, D), f.U, flo)):
        if dark:
            g.grid(P, "plaster", c * 0.03)
            continue
        r = Lp - P
        dd = np.sum(r * r, -1) + 0.06
        E = np.clip(np.sum(r * N, -1) / np.sqrt(dd), 0.0, 1) / dd * 1.5 + 0.16
        g.grid(P, "glow", c[None, None] * np.array(GAS)[None, None] * (power * E)[..., None])
    if not dark and depth > 1.0:
        k, h = a0 + (a1 - a0) * rng.uniform(0.15, 0.6), z1 - z0
        dk = np.array((0.05, 0.028, 0.014)) * power
        g.box(f, [(k, k + 0.45, z0 + 0.42 * h, z0 + 0.58 * h, d - depth + 0.02, d - depth + 0.05)], "glow", dk * 2, 0.003)
        g.box(f, [(a0, a1, z0 + h * 0.3, z0 + h * 0.325, d - depth, d - depth + 0.03)], "glow", dk, 0.003)


def drape(g, f, a0, a1, z0, z1, d, power, colour, folds=5, gather=1.0, seed=1, tie=False):
    """A hanging curtain with folds from a0 to a1 (a0 = the fixed side), lit from behind when power > 0."""
    u, v = np.meshgrid(np.linspace(0, 1, folds * 8 + 1), np.linspace(0, 1, 9), indexing="ij")
    ph = u * folds * 2 * np.pi + 0.8 * np.sin(u * 5 + seed) + 0.25 * np.sin(v * 3 + u * 9)
    w = 1 - 0.55 * np.exp(-((v - 0.4) / 0.28) ** 2) if tie else 1.0
    P = f.P(a0 + (a1 - a0) * u * w, z0 + (z1 - z0) * v + 0.012 * np.sin(u * 7 + seed), d + 0.028 * gather * np.sin(ph) * (0.6 + 0.4 * (1 - v)))
    col = np.array(colour)
    if power > 0:
        t = 0.5 + 0.5 * np.cos(ph + 0.6)
        g.grid(P, "glow", col[None, None] * np.array(GAS)[None, None] * (power * (0.12 + 0.5 * t ** 2) * (0.75 + 0.5 * vn(u * 3 + seed, v * 3, seed)))[..., None])
    else:
        g.grid(P, "cloth", col * 0.8, 0.2)


def sash(g, f, a, z, w, h, depth=0.11, bars=(2, 2), paint=(0.34, 0.32, 0.26), lit=0.0, dress="curtains", broken=0.0, raised=0.0, reveal=STOCK, render=None, soot=0.35, seed=1):
    """A sliding sash window seen from the street, its sill at z and left edge at a: reveals, box frame, two sashes with bars and
    horns, panes each a little out of true, and the room behind. lit 0 dark .. 1 bright; bars = panes (across, up) per sash.
    dress: curtains blind net bare rags boards. broken = share of panes boarded, stuffed with rag or holed."""
    rng = np.random.default_rng(seed)
    a1, z1 = a + w, z + h
    jambs(g, f, a, a1, z, z1, depth + 0.03, reveal, soot * 0.8, render, seed)
    dF, pc = -depth, np.array(paint)
    g.box(f, [(a, a + 0.035, z, z1, dF - 0.13, dF), (a1 - 0.035, a1, z, z1, dF - 0.13, dF), (a, a1, z1 - 0.035, z1, dF - 0.13, dF + 0.002), (a, a1, z - 0.005, z + 0.04, dF - 0.13, dF + 0.015)], "paint", pc * 0.9, 0.004, soot * 0.6)
    ia, ib, iz, it = a + 0.035, a1 - 0.035, z + 0.04, z1 - 0.035
    mid, (nx, ny) = (iz + it) / 2, bars
    for lower in (False, True):
        d = dF - (0.075 if lower else 0.03)
        lo, hi = (iz + raised, mid + 0.02 + raised) if lower else (mid - 0.02, it)
        if not lower and not raised:
            s = rng.choice((0.0, 0.0, 0.0, 0.015, 0.05))                                   # an upper sash that has dropped
            lo, hi = lo - s, hi - s
        st, rb, rt = 0.045, (0.075 if lower else 0.035), (0.035 if lower else 0.05)
        pa, pb, pz, pt = ia + st, ib - st, lo + rb, hi - rt
        B = [(ia, pa, lo, hi), (pb, ib, lo, hi), (pa, pb, lo, pz), (pa, pb, pt, hi)]
        B += [(x - 0.009, x + 0.009, pz, pt) for x in np.linspace(pa, pb, nx + 1)[1:-1]] + [(pa, pb, y - 0.009, y + 0.009) for y in np.linspace(pz, pt, ny + 1)[1:-1]]
        g.box(f, [(*b, d - 0.04, d) for b in B], "paint", pc, 0.005, soot * 0.5)
        if not lower:
            g.box(f, [(ia + 0.004, pa - 0.004, lo - 0.055, lo, d - 0.034, d - 0.006), (pb + 0.004, ib - 0.004, lo - 0.055, lo, d - 0.034, d - 0.006)], "paint", pc, 0.008, soot * 0.5)
        ex, ey, dg = np.linspace(pa, pb, nx + 1), np.linspace(pz, pt, ny + 1), d - 0.02
        for i in range(nx):
            for j in range(ny):
                x0, x1, y0, y1 = ex[i], ex[i + 1], ey[j], ey[j + 1]
                if rng.random() >= broken:
                    g.quads(f.P([x0, x1, x1, x0], [y0, y0, y1, y1], dg + rng.normal(0, 0.0022, 4)), "glass", (1, 1, 1))
                    continue
                kind = rng.integers(3)
                if kind == 0:
                    g.box(f, [(x0, x1, y0, y1, dg - 0.004, dg + 0.008)], "timber", (0.2, 0.14, 0.085), 0.002, 0.3)
                elif kind == 1:
                    drape(g, f, x0 + 0.01, x1 - 0.01, y0 + 0.01, y1 - 0.01, dg, 0, (0.3, 0.27, 0.22), 2, 0.7, seed + i + 7 * j)
                else:                                                                     # a hole with its corners still in the putty
                    for cx, cy, sx, sy in ((x0, y0, 1, 1), (x1, y1, -1, -1), (x1, y0, -1, 1)):
                        ww, hh = sx * (x1 - x0) * rng.uniform(0.3, 0.75), sy * (y1 - y0) * rng.uniform(0.25, 0.8)
                        g.quads(f.P([cx, cx + ww, cx + ww * 0.3, cx], [cy, cy, cy + hh * 0.35, cy + hh], dg), "glass", (1, 1, 1))
    db = dF - 0.15
    if dress == "boards":
        n = int(h / 0.17)
        for y in z + (h - 0.03) * np.arange(n) / n + rng.normal(0, 0.01, n):
            g.box(f.sub((a + a1) / 2, y, dF + 0.012).rolled(rng.normal(0, 0.02)), [(-w / 2 + 0.004, w / 2 - 0.004, 0, 0.15, 0.0, 0.022)], "timber", np.array((0.17, 0.125, 0.08)) * rng.uniform(0.7, 1.2), 0.003, 0.35)
        return
    pw = lit * rng.uniform(0.75, 1.2)
    lit_room(g, f, a - 0.35, a1 + 0.35, z - 0.5, z1 + 0.25, db - 0.04, 1.5, pw, seed)
    cc = [(0.55, 0.5, 0.4), (0.5, 0.2, 0.13), (0.3, 0.34, 0.24), (0.62, 0.58, 0.5), (0.5, 0.38, 0.2)][int(rng.integers(5))]
    if dress == "curtains":
        ti = bool(rng.integers(2))
        drape(g, f, a + 0.01, a + w * rng.uniform(0.28, 0.45), z + 0.02, z1, db, pw, cc, 4, 1.0, seed, ti)
        drape(g, f, a1 - 0.01, a1 - w * rng.uniform(0.25, 0.45), z + 0.02, z1, db, pw, cc, 4, 1.0, seed + 5, ti)
    elif dress == "blind":
        y = z + h * rng.uniform(0.1, 0.6)
        X, Y = np.meshgrid(np.linspace(a + 0.02, a1 - 0.02, 6), np.linspace(y, z1, 6), indexing="ij")
        C = np.array((0.62, 0.52, 0.34))
        if pw > 0:
            e = pw * (0.28 + 0.42 * np.exp(-((X - a - w * rng.uniform(0.2, 0.8)) ** 2 + (Y - z - h * 0.6) ** 2) / 0.25))
            g.grid(f.P(X, Y, db), "glow", C * np.array(GAS) * e[..., None])
        else:
            g.grid(f.P(X, Y, db), "cloth", C * 0.7, 0.25)
        g.box(f, [(a + 0.02, a1 - 0.02, y - 0.012, y + 0.008, db - 0.006, db + 0.006)], "timber", (0.1, 0.06, 0.03), 0.003)
    elif dress == "net":
        drape(g, f, a + 0.01, a1 - 0.01, z + 0.02, z + h * 0.52, db, pw * 0.8, (0.6, 0.56, 0.47), 8, 0.6, seed)
    elif dress == "rags":
        drape(g, f, a + 0.01, a1 - 0.01, z + h * 0.15, z + h * 0.97, db, pw * 0.8, (0.33, 0.27, 0.2), 3, 0.6, seed)


def sill(g, f, a0, a1, z, soot=0.35, seed=1, colour=PORTLAND, out=0.07):
    """A weathered stone sill with a drip, its top at z."""
    g.extrude(f, [(-0.14, z), (out - 0.012, z - 0.018), (out, z - 0.028), (out, z - 0.08), (out - 0.02, z - 0.085), (out - 0.03, z - 0.075), (0.0, z - 0.078), (-0.14, z - 0.078)], a0 - 0.06, a1 + 0.06, "stone",
              np.array(colour) * (0.8 + 0.07 * (seed * 7 % 5)), soot)


def door(g, f, a, w=0.95, h=2.08, paint=(0.05, 0.075, 0.05), depth=0.16, case="plain", fan=True, lit=0.0, steps=1, soot=0.35, seed=1, base=0.0):
    """A four- or six-panel front door in its opening (left edge a): steps, frame, fanlight, panels, knocker, knob, letter plate,
    and with case="hood" pilasters and a bracketed stone hood. Returns the height of the opening."""
    pc = np.array(paint)
    zt = base + 0.15 * steps
    z1 = zt + h + (0.42 if fan else 0.0)
    jambs(g, f, a, a + w, base, z1, depth + 0.02, soot=soot, seed=seed)
    g.box(f, [(a - 0.1 * (steps > 0), a + w + 0.1 * (steps > 0), base + 0.15 * k - 0.04, base + 0.15 * (k + 1), -depth, 0.04 + 0.28 * (steps - k)) for k in range(steps)] or [(a, a + w, base - 0.06, base + 0.02, -depth, 0.0)], "stone", np.array(YORK) * 1.35, 0.016, 0.12)
    dF = -depth
    fr = np.array((0.24, 0.22, 0.17)) if seed % 3 else pc * 1.1
    B = [(a, a + 0.06, zt, z1), (a + w - 0.06, a + w, zt, z1), (a, a + w, z1 - 0.06, z1)] + ([(a + 0.06, a + w - 0.06, zt + h - 0.03, zt + h + 0.05)] if fan else [])
    g.box(f, [(*b, dF - 0.07, dF + 0.02) for b in B], "paint", fr, 0.006, soot * 0.6)
    x0, x1, top, d, m = a + 0.06, a + w - 0.06, zt + h - (0.03 if fan else 0.06), dF - 0.01, 0.1
    W, Hh, c = x1 - x0, top - zt, (x0 + x1) / 2
    g.box(f, [(x0, x1, zt + 0.01, top, d - 0.045, d - 0.02)], "paint", pc, 0.002, soot * 0.4)
    rails = [(zt + 0.01, zt + 0.22), (zt + 0.4 * Hh, zt + 0.49 * Hh)] + ([(zt + 0.76 * Hh, zt + 0.81 * Hh)] if seed % 2 else []) + [(zt + 0.945 * Hh, top)]
    g.box(f, [(x0 + 0.003, x0 + m, zt + 0.01, top, d - 0.04, d), (x1 - m, x1 - 0.003, zt + 0.01, top, d - 0.04, d), (c - 0.045, c + 0.045, zt + 0.01, top, d - 0.04, d - 0.0005)] + [(x0 + m, x1 - m, p, q, d - 0.04, d - 0.001) for p, q in rails], "paint", pc, 0.004, soot * 0.4)
    g.rects(f, [(p0 + 0.02, p1 - 0.02, lo + 0.02, hi - 0.02) for (_, lo), (hi, _) in zip(rails[:-1], rails[1:]) for p0, p1 in ((x0 + m, c - 0.045), (c + 0.045, x1 - m))], d - 0.022, d - 0.006, 0.013, "paint", pc * 1.05, soot * 0.4)
    brass, iron = (0.12, 0.085, 0.03), (0.02, 0.02, 0.02)
    g.lathe(Face(f.P(x1 - 0.05 if seed % 2 else x0 + 0.05, zt + 0.98, d), -f.U, f.N), 0, 0, [(0.028, 0), (0.028, 0.006), (0.011, 0.012), (0.011, 0.03), (0.03, 0.045), (0.032, 0.058), (0.02, 0.072), (0.0, 0.075)], "iron", brass, 14)
    g.box(f, [(c - 0.1, c + 0.1, zt + 1.0, zt + 1.05, d, d + 0.008)], "iron", brass, 0.003)
    th = np.linspace(0, 2 * np.pi, 13)
    g.tube(f.P(c + 0.045 * np.sin(th), zt + 1.42 - 0.05 * np.cos(th), d + 0.022), 0.008, "iron", iron, 6)
    g.box(f, [(c - 0.02, c + 0.02, zt + 1.45, zt + 1.5, d, d + 0.03), (c - 0.016, c + 0.016, zt + 1.345, zt + 1.365, d, d + 0.012)], "iron", iron, 0.006)
    if fan:
        y0, y1 = zt + h + 0.05, z1 - 0.06
        g.quads(f.P([x0, x1, x1, x0], [y0, y0, y1, y1], dF - 0.03), "glass", (1, 1, 1))
        g.box(f, [(x0 + W * q - 0.009, x0 + W * q + 0.009, y0, y1, dF - 0.045, dF - 0.015) for q in (0.25, 0.5, 0.75)], "paint", fr, 0.004, 0.2)
        lit_room(g, f, x0 - 0.05, x1 + 0.05, y0 - 0.3, y1 + 0.1, dF - 0.08, 0.9, lit * 0.4, seed)                          # one weak jet far down the hall
    if case == "hood":
        B = [(p, p + 0.16, base, z1 + 0.04, -0.01, 0.06) for p in (a - 0.17, a + w + 0.01)] + [(p, p + 0.195, base, base + 0.2, -0.01, 0.08) for p in (a - 0.19, a + w - 0.005)] + [(a - 0.17, a + w + 0.17, z1 + 0.04, z1 + 0.29, -0.01, 0.035)]
        g.box(f, B, "paint", fr, 0.008, soot)
        for s in (a - 0.15, a + w + 0.03):
            g.extrude(f, [(0, z1 - 0.02), (0.07, z1 - 0.02), (0.09, z1 + 0.06), (0.16, z1 + 0.12), (0.26, z1 + 0.2), (0.3, z1 + 0.29), (0, z1 + 0.29)], s, s + 0.12, "paint", fr, soot)
        g.extrude(f, [(0, z1 + 0.29), (0.33, z1 + 0.29), (0.34, z1 + 0.33), (0.39, z1 + 0.36), (0.4, z1 + 0.41), (0, z1 + 0.46)], a - 0.24, a + w + 0.24, "stone", PORTLAND, soot)
    return z1


# ------------------------------------------------------------------------------------------------ shop fronts
def sheet(col, name, f, a0, a1, z0, z1, d, art, curl=0.0, seed=1):
    """A printed or painted picture as a thin curved sheet standing d off face f (fascia lettering, plates, bills)."""
    n = 9 if curl else 2
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    D = d + (curl * (np.clip(u - 0.6, 0, 1) * np.clip(0.4 - v, 0, 1) * 5) ** 1.5 + 0.0025 * vn(u * 4 + seed, v * 6, seed) if curl else 0.0)
    P = f.P(a0 + (a1 - a0) * u, z0 + (z1 - z0) * v, D)
    i = np.arange(n * n).reshape(n, n)
    F = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new(name)
    me.from_pydata(P.reshape(-1, 3).tolist(), [], F.tolist())
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.stack([u.ravel(), v.ravel()], 1)[F.ravel()].astype(np.float32).ravel())
    me.materials.append(picture(art))
    return core.link(col, name, me)


def bills(col, name, f, spots, seed=1):
    """Pasted bills on face f: spots [(a centre, z centre, width, "police_02_murder_100_reward"), ..] (files in art/print)."""
    out = []
    for i, (a, z, w, art) in enumerate(spots):
        img = next(n.image for n in picture(f"print/{art}.png").node_tree.nodes if n.type == "TEX_IMAGE")
        h = w * img.size[1] / max(1, img.size[0])
        fr = f.sub(a, z).rolled(np.random.default_rng(seed + i).normal(0, 0.018))
        out.append(sheet(col, f"{name}_{i}", fr, -w / 2, w / 2, -h / 2, h / 2, 0.0135 + 0.002 * (i % 4), f"print/{art}.png", 0.03 if i % 2 else 0.012, seed + i))
    return out


def shop_front(g, col, name, f, a0, a1, paint=(0.04, 0.07, 0.05), art="fascia_08_w_catchpole__co", height=3.3, door_at="right", lit=1.0, shutters=False, goods="jars", bars=4, blind=False, corner=None, base=0.0, seed=1):
    """A complete timber shop front between a0 and a1 on face f, drawn into Geo g: panelled stallriser, pilasters with consoles,
    glazed window with a lit display behind, recessed glazed door, fascia with lettering (art/print), cornice and lead flashing.
    shutters=True: the night shutters are up. blind=True: the canvas blind is out. goods: jars | loaves | boxes | curtain | None.
    corner="left"|"right": the window runs on round that corner of the house. Returns (objects, lights); cut the wall with hole(a0, a1, base, base + height)."""
    rng = np.random.default_rng(seed)
    pc, out, li, so = np.array(paint), [], [], 0.25
    zf, zs, pil, dw = base + height - 0.62, base + 0.62, 0.24, 0.9                        # underside of the fascia, top of the stallriser
    dl, dr = (a1 - pil - dw, a1 - pil) if door_at == "right" else (a0 + pil, a0 + pil + dw)
    wl, wr = (a0 + pil, dl - 0.1) if door_at == "right" else (dr + 0.1, a1 - pil)
    for p0 in (a0, a1 - pil):                                                             # pilasters: plinth, sunk panel, cap, console
        g.box(f, [(p0, p0 + pil, base, zf, -0.5, 0.08), (p0 - 0.012, p0 + pil + 0.012, base, base + 0.28, -0.1, 0.105), (p0 - 0.01, p0 + pil + 0.01, zf - 0.1, zf - 0.04, -0.1, 0.11)], "paint", pc, 0.008, so)
        g.box(f, [(p0 + 0.04, p0 + 0.055, base + 0.36, zf - 0.18, 0.08, 0.092), (p0 + pil - 0.055, p0 + pil - 0.04, base + 0.36, zf - 0.18, 0.08, 0.092), (p0 + 0.04, p0 + pil - 0.04, base + 0.35, base + 0.365, 0.08, 0.092), (p0 + 0.04, p0 + pil - 0.04, zf - 0.19, zf - 0.175, 0.08, 0.092)], "paint", pc * 1.2, 0.003, so)
        g.extrude(f, [(0.0, zf - 0.04), (0.1, zf - 0.04), (0.125, zf + 0.02), (0.12, zf + 0.12), (0.15, zf + 0.25), (0.22, zf + 0.4), (0.27, zf + 0.5), (0.27, zf + 0.6), (0.0, zf + 0.6)], p0 + 0.02, p0 + pil - 0.02, "paint", pc * 1.1, so)
    g.box(f, [(a0 + pil, a1 - pil, zf - 0.09, zf, -0.12, 0.05), (a0, a1, zf, zf + 0.6, -0.12, 0.045), (wr if door_at == "right" else dr, dl if door_at == "right" else wl, base, zf, -0.5, 0.02)], "paint", pc, 0.008, so)
    g.extrude(f, [(0.04, zf), (0.085, zf), (0.165, zf + 0.46), (0.04, zf + 0.46)], a0 + pil, a1 - pil, "paint", pc * 0.8, so)
    ff, ln = Face(f.P(a0 + pil, zf, 0.085), f.N * 0.46 - UP * 0.08, UP * 0.46 + f.N * 0.08), math.hypot(0.46, 0.08)
    fw = a1 - a0 - 2 * pil - 0.06
    fh = min(ln - 0.05, fw / 8.0)
    out.append(sheet(col, name + "_Fascia", ff, 0.03, 0.03 + fw, (ln - fh) / 2, (ln + fh) / 2, 0.006, f"print/{art}.png"))
    g.box(ff, [(0.0, fw + 0.06, y, y + 0.018, 0, 0.016) for y in ((ln - fh) / 2 - 0.018, (ln + fh) / 2)], "paint", (0.3, 0.2, 0.06), 0.004, 0.3)
    g.extrude(f, [(0.0, zf + 0.46), (0.2, zf + 0.46), (0.21, zf + 0.5), (0.28, zf + 0.53), (0.32, zf + 0.58), (0.33, zf + 0.62), (0.0, zf + 0.68)], a0 - 0.03, a1 + 0.03, "paint", pc, so)
    g.extrude(f, [(0.0, zf + 0.685), (0.34, zf + 0.625), (0.34, zf + 0.635), (0.0, zf + 0.7)], a0 - 0.04, a1 + 0.04, "iron", (0.09, 0.095, 0.1), 0.3)
    if blind:                                                                             # a striped canvas blind on iron arms
        u, v = np.meshgrid(np.linspace(a0 + 0.1, a1 - 0.1, 49), np.linspace(0, 1, 13), indexing="ij")
        P = f.P(u, zf + 0.42 - 0.75 * v - 0.06 * np.sin(np.pi * v) * (0.7 + 0.3 * np.cos((u - a0) * 9)), 0.22 + 1.35 * v)
        C = np.where(((u - a0) / 0.22).astype(int)[..., None] % 2 == 0, np.array((0.4, 0.36, 0.27)), np.array((0.13, 0.045, 0.035)))
        g.grid(P, "cloth", C, 0.25 + 0.3 * vn(u * 2, v * 2, seed))
        e = P[:, -1]
        g.grid(np.stack([e, e - UP * (0.13 + 0.03 * np.abs(np.sin((u[:, 0] - a0) * np.pi / 0.11)))[:, None]], 1), "cloth", C[:, -2:], 0.35)
        for q in (a0 + 0.12, a1 - 0.12):
            g.tube([f.P(q, zf - 0.5, 0.06), f.P(q, zf - 0.36, 1.55)], 0.012, "iron", (0.02, 0.02, 0.02), 8)
        g.tube([f.P(a0 + 0.1, zf - 0.34, 1.57), f.P(a1 - 0.1, zf - 0.34, 1.57)], 0.022, "timber", (0.1, 0.07, 0.04), 8)
    g.box(f, [(wl, wr, base, zs, -0.1, 0.01), (wl, wr, base, base + 0.16, -0.1, 0.05), (wl, wr, zs - 0.06, zs, -0.16, 0.075)], "paint", pc, 0.007, so * 1.4)
    e = np.linspace(wl, wr, max(1, int(round((wr - wl) / 0.75))) + 1)
    g.rects(f, [(p + 0.06, q - 0.06, base + 0.22, zs - 0.11) for p, q in zip(e[:-1], e[1:])], 0.0, 0.028, 0.016, "paint", pc * 1.15, so)
    d, xs, zb = -0.04, np.linspace(wl, wr, (bars or 2) + 1), zs + (zf - zs) * 0.66
    g.box(f, [(x - 0.016, x + 0.016, zs, zf - 0.09, d - 0.05, d + 0.015) for x in xs] + [(wl, wr, zb, zb + 0.03, d - 0.05, d + 0.012)], "paint", pc * 1.1, 0.007, so)
    if shutters:
        e = np.linspace(wl, wr, int(round((wr - wl) / 0.42)) + 1)
        m = len(e) - 1
        g.box(f, [(p + 0.003, q - 0.003, zs + 0.005, zf - 0.09, 0.02, 0.05) for p, q in zip(e[:-1], e[1:])], "paint", pc[None] * np.exp(rng.normal(0, 0.15, (m, 1))), 0.005, 0.35)
        for lo, hi in ((0.08, 0.45), (0.52, 0.93)):
            g.rects(f, [(p + 0.05, q - 0.05, zs + (zf - 0.09 - zs) * lo, zs + (zf - 0.09 - zs) * hi) for p, q in zip(e[:-1], e[1:])], 0.045, 0.058, 0.01, "paint", pc * 1.15, 0.3)
        g.box(f, [(wl - 0.05, wr + 0.05, zs + 0.86, zs + 0.91, 0.058, 0.068)], "iron", (0.025, 0.025, 0.025), 0.002)
    else:
        for p, q in zip(xs[:-1], xs[1:]):
            for y0, y1 in ((zs, zb), (zb + 0.03, zf - 0.09)):
                g.quads(f.P([p, q, q, p], [y0, y0, y1, y1], d - 0.02 + rng.normal(0, 0.002, 4)), "glass", (1, 1, 1))
        b0, b1 = wl + (0.95 if corner == "left" else 0.0), wr - (0.95 if corner == "right" else 0.0)
        dk, zc = d - 0.95, zf + 0.12
        n = max(2, int((b1 - b0) / 0.16))                                                  # the display: boarded back, floor, ceiling, cheeks
        e = np.linspace(b0, b1, n + 1)
        g.box(f, [(p + 0.001, q - 0.001, zs - 0.02, zc, dk - 0.02, dk) for p, q in zip(e[:-1], e[1:])], "paint", np.array((0.2, 0.12, 0.06))[None] * np.exp(rng.normal(0, 0.12, (n, 1))), 0.004, 0.15)
        g.box(f, [(wl, wr, zs - 0.05, zs - 0.005, dk, d - 0.05), (wl, wr, zc, zc + 0.03, dk, d - 0.05)] + [(q - 0.02, q + 0.02, zs - 0.02, zc, dk, d - 0.05) for q, c in ((wl, "left"), (wr, "right")) if corner != c], "timber", (0.2, 0.14, 0.085), 0.004, 0.1)
        if goods == "curtain":
            drape(g, f, wl + 0.02, wr - 0.02, zs + 0.02, zs + (zf - zs) * 0.6, d - 0.1, 0, (0.45, 0.4, 0.32), int((wr - wl) / 0.13), 0.7, seed)
            g.tube([f.P(wl, zs + (zf - zs) * 0.6 + 0.01, d - 0.1), f.P(wr, zs + (zf - zs) * 0.6 + 0.01, d - 0.1)], 0.008, "iron", (0.12, 0.085, 0.03), 8)
        elif goods:
            _goods(g, f, b0, b1, zs, zf, d - 0.1, dk, goods, rng)
        if lit > 0:
            for q in ((wl + wr) / 2,) if wr - wl < 4 else (wl + (wr - wl) * 0.25, wl + (wr - wl) * 0.75):
                g.tube([f.P(q, zc, d - 0.42), f.P(q, zf - 0.2, d - 0.42)], 0.007, "iron", (0.12, 0.085, 0.03), 6)
                g.lathe(f, q, d - 0.42, [(0.0, zf - 0.335), (0.03, zf - 0.33), (0.05, zf - 0.315), (0.064, zf - 0.29), (0.068, zf - 0.265), (0.062, zf - 0.235), (0.045, zf - 0.21), (0.025, zf - 0.2)], "glow", np.array(GAS) * 6 * lit, 24)
                li.append((f"Shop_{name}_{q:.1f}", tuple(f.P(q, zf - 0.27, d - 0.42)), 135.0 * lit, GAS, 0.07))
    dp, zd = 0.45, base + 0.12                                                            # the door: set back on a step, glazed above
    g.box(f, [(dl - 0.02, dr + 0.02, base - 0.05, zd, -dp - 0.1, 0.04)], "stone", np.array(YORK) * 1.2, 0.015, 0.2)
    g.box(f, [(dl, dr, zf - 0.5, zf - 0.43, -dp - 0.05, -dp + 0.02), (dl, dl + 0.09, zd, zf - 0.5, -dp - 0.04, -dp), (dr - 0.09, dr, zd, zf - 0.5, -dp - 0.04, -dp), (dl, dr, zd, zd + 0.2, -dp - 0.04, -dp), (dl, dr, zd + 0.72, zd + 0.84, -dp - 0.04, -dp), (dl, dr, zf - 0.6, zf - 0.5, -dp - 0.04, -dp),
              (dl + 0.09, dr - 0.09, zd + 0.2, zd + 0.72, -dp - 0.035, -dp - 0.02)], "paint", pc * 1.1, 0.005, so)
    g.quads(np.stack([f.P([dl + 0.09, dr - 0.09, dr - 0.09, dl + 0.09], [zd + 0.84, zd + 0.84, zf - 0.6, zf - 0.6], -dp - 0.02), f.P([dl, dr, dr, dl], [zf - 0.43, zf - 0.43, zf, zf], -dp - 0.02)]), "glass", (1, 1, 1))
    lit_room(g, f, dl - 0.05, dr + 0.05, zd, zf + 0.05, -dp - 0.1, 1.2, 0.0 if shutters else lit * 0.45, seed + 2)
    if not shutters:
        drape(g, f, dl + 0.07, dr - 0.07, zd + 0.84, zf - 0.75, -dp - 0.07, lit * 0.35, (0.5, 0.45, 0.35), 6, 0.6, seed)
    g.lathe(Face(f.P(dr - 0.045, zd + 0.95, -dp), -f.U, f.N), 0, 0, [(0.02, 0), (0.01, 0.01), (0.01, 0.03), (0.026, 0.045), (0.022, 0.06), (0, 0.064)], "iron", (0.12, 0.085, 0.03), 12)
    return out, li


def _goods(g, f, a0, a1, z, top, d0, d1, kind, rng):
    """Stock in a shop window: the floor, stepped shelves up the back and a rail of hanging things."""
    n = max(2, int((top - z - 0.5) / 0.36))
    S = [(z, d0 - 0.16), (z, d0 - 0.36)] + [(z + 0.16 + 0.36 * k, d1 + 0.34 - 0.06 * k) for k in range(n)]
    g.box(f, [(a0, a1, y - 0.02, y, d1, dd + 0.1) for y, dd in S[2:]], "timber", (0.22, 0.14, 0.075), 0.003, 0.1)
    P = np.array([(0.4, 0.27, 0.12), (0.3, 0.08, 0.04), (0.1, 0.15, 0.07), (0.5, 0.45, 0.34), (0.09, 0.055, 0.03), (0.12, 0.16, 0.2)])
    for y, dd in S:
        x = a0 + 0.1
        while x < a1 - 0.15:
            s, c = rng.uniform(0.75, 1.35), P[int(rng.integers(6))] * rng.uniform(0.6, 1.2)
            q = dd + rng.normal(0, 0.02)
            if rng.random() < 0.12:
                x += rng.uniform(0.08, 0.25)
                continue
            if kind == "jars":
                r_ = 0.05 * rng.uniform(0.8, 1.25)
                h = 0.2 * s
                g.lathe(f, x, q, [(0.0, y), (r_ * 0.9, y), (r_, y + 0.02), (r_, y + h * 0.66), (r_ * 0.55, y + h * 0.82), (r_ * 0.62, y + h * 0.9), (r_ * 0.66, y + h), (0, y + h + 0.01)], "paint", c, 16)
                x += 2 * r_ + rng.uniform(0.01, 0.05)
            elif kind == "loaves":
                r_, k, c = 0.09 * s, rng.random(), np.array((0.36, 0.2, 0.085)) * rng.uniform(0.45, 1.35) * (1.0, rng.uniform(0.85, 1.1), rng.uniform(0.7, 1.2))
                if k < 0.4:                                                                 # cottage loaf
                    g.lathe(f, x, q, [(0.0, y), (r_ * 0.8, y + 0.005), (r_, y + r_ * 0.45), (r_ * 0.85, y + r_ * 0.8), (r_ * 0.55, y + r_), (r_ * 0.6, y + r_ * 1.25), (r_ * 0.42, y + r_ * 1.5), (0, y + r_ * 1.6)], "plaster", c, 16, rng.uniform(0, 0.3))
                elif k < 0.7:                                                               # cob
                    g.lathe(f, x, q, [(0.0, y), (r_ * 0.9, y + 0.004), (r_ * 1.1, y + r_ * 0.3), (r_ * 0.95, y + r_ * 0.62), (r_ * 0.55, y + r_ * 0.85), (0, y + r_ * 0.92)], "plaster", c, 16, rng.uniform(0, 0.3))
                else:                                                                       # tin loaf
                    b = f.sub(x, y, q, rng.normal(0, 12))
                    g.box(b, [(-r_ * 0.7, r_ * 0.7, 0, 0.1 * s, -0.11, 0.1)], "plaster", c * 0.9, 0.012, 0.1)
                    g.box(b, [(-r_ * 0.8, r_ * 0.8, 0.085 * s, 0.15 * s, -0.12, 0.11)], "plaster", c * 0.7, 0.03, 0.2)
                x += 2 * r_ + rng.uniform(0.0, 0.05)
            else:
                w, h = rng.uniform(0.12, 0.3), rng.uniform(0.07, 0.24)
                b = f.sub(x + w / 2, y, q, rng.normal(0, 5))
                g.box(b, [(-w / 2, w / 2, 0, h, -0.09, 0.07)], "paint", c, 0.004, 0.1)
                g.box(b, [(-w / 2 - 0.003, w / 2 + 0.003, h * 0.7, h + 0.003, -0.093, 0.073), (-w * 0.3, w * 0.3, h * 0.15, h * 0.55, 0.0, 0.072)], "paint", np.array((0.5, 0.45, 0.34)) * rng.uniform(0.5, 1.1), 0.002, 0.1)
                x += w + rng.uniform(0.01, 0.06)
    for x in np.arange(a0 + 0.2, a1 - 0.1, 0.3):                                            # hanging: pans, boots, hams, baskets by any other name
        if rng.random() < 0.7:
            h, r_ = rng.uniform(0.14, 0.28), rng.uniform(0.035, 0.07)
            y = top - 0.08 - h - rng.uniform(0.03, 0.12)
            g.tube([f.P(x, y + h, d0 - 0.1), f.P(x, top, d0 - 0.1)], 0.003, "iron", (0.05, 0.04, 0.03), 4)
            g.lathe(f, x, d0 - 0.1, [(0, y), (r_ * 0.8, y + 0.01), (r_, y + h * 0.3), (r_ * 0.5, y + h * 0.8), (0.01, y + h)], "paint", P[int(rng.integers(6))], 12)


# ------------------------------------------------------------------------------------------------ roofs, chimneys, pipes
def slates(g, f, a0, a1, length, soot=0.3, seed=1, gauge=0.2, width=0.26, hip=(0.0, 0.0)):
    """Welsh slates laid in half-lapped courses on a slope (Face whose z runs up the slope); a few slipped or missing.
    hip = how far the left and right ends draw in by the top of the slope."""
    rng = np.random.default_rng(seed)
    Q = []
    for r in range(int(length / gauge)):
        e = np.arange(a0 - (width / 2 if r % 2 else 0), a1, width)
        lo, hi = np.maximum(e, a0 + hip[0] * r * gauge / length) + 0.002, np.minimum(e + width, a1 - hip[1] * r * gauge / length) - 0.002
        k = (hi - lo > 0.04) & (rng.random(len(e)) > 0.006)
        lo, hi, m = lo[k], hi[k], int(k.sum())
        z = r * gauge + np.where(rng.random(m) < 0.015, -0.07, 0.0) + rng.normal(0, 0.004, m)
        Q.append(np.stack([np.stack([lo, z], 1), np.stack([hi, z + rng.normal(0, 0.003, m)], 1), np.stack([hi, z + gauge * 1.15], 1), np.stack([lo, z + gauge * 1.15], 1)], 1))
    Q = np.concatenate(Q)
    m = len(Q)
    lift = np.tile((0.016, 0.016, 0.004, 0.004), (m, 1)) + rng.normal(0, 0.0012, (m, 1))
    V = np.concatenate([f.P(Q[..., 0], Q[..., 1], lift - 0.007), f.P(Q[..., 0], Q[..., 1], lift)], 1)
    t = np.array([(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (3, 0, 4, 7)])
    g.add(V, (np.arange(m)[:, None, None] * 8 + t[None]).reshape(-1, 4), "slate", np.repeat(_tones(rng, SLATE, m, 0.2), 8, 0), np.repeat(soot * rng.uniform(0.3, 1, m), 8))
    g.quads(f.P([a0, a1, a1 - hip[1], a0 + hip[0]], [0, 0, length, length], -0.012), "timber", (0.03, 0.025, 0.02))


def chimney(g, f, a, d, z0, z1, w=0.52, deep=1.3, pots=4, colour=STOCK, soot=0.65, detail=2, seed=1):
    """A brick stack with oversailing courses, flaunching and clay pots, centred at (a, d) on face f, from z0 to z1."""
    rng = np.random.default_rng(seed)
    c = f.sub(a, 0, d)
    top = z0 + 0.075 * round((z1 - 0.3 - z0) / 0.075)
    for turn, half, off in ((0, w / 2, deep / 2), (90, deep / 2, w / 2), (180, w / 2, deep / 2), (270, deep / 2, w / 2)):
        s = c.sub(0, 0, 0, turn)
        s.O = s.O + s.N * off
        brick_wall(g, s, -half, half, z0, top, (), colour, soot, None, "flemish", (), detail, seed + turn)
    g.box(c, [(-w / 2 - e, w / 2 + e, top + 0.075 * k, top + 0.075 * k + 0.069, -deep / 2 - e, deep / 2 + e) for k, e in enumerate((0.03, 0.06, 0.06, 0.02))], "brick", np.array(colour) * 0.9, 0.006, soot)
    z1 = top + 0.3
    g.box(c, [(-w / 2 + 0.03, w / 2 - 0.03, z1 - 0.01, z1 + 0.05, -deep / 2 + 0.03, deep / 2 - 0.03)], "mortar", (0.14, 0.13, 0.11), 0.03, soot)
    for k in range(pots):
        h, r = rng.uniform(0.35, 0.75), rng.uniform(0.095, 0.12)
        g.lathe(c, rng.normal(0, 0.015), -deep / 2 + deep * (k + 0.5) / pots, [(r * 1.15, z1), (r * 1.1, z1 + 0.05), (r, z1 + 0.08), (r * 0.86, z1 + h - 0.08), (r * 1.08, z1 + h - 0.06), (r * 1.08, z1 + h), (r * 0.8, z1 + h), (r * 0.78, z1 + h - 0.2), (0.0, z1 + h - 0.2)], "brick",
                (0.27, 0.12, 0.065) if rng.random() < 0.7 else (0.3, 0.24, 0.15), 14, soot * 0.9)


def rain_pipe(g, f, a, z1, z0=0.1, soot=0.2, hopper=True):
    """A cast-iron rainwater pipe with collars, ears, hopper head and shoe."""
    c = (0.028, 0.028, 0.026)
    g.tube([f.P(a, z1, 0.075), f.P(a, z0 + 0.16, 0.075), f.P(a, z0 + 0.1, 0.085), f.P(a, z0, 0.17)], 0.038, "iron", c, 12, soot)
    for z in np.arange(z0 + 1.5, z1 - 0.3, 1.83):
        g.lathe(f, a, 0.075, [(0.038, z), (0.05, z), (0.05, z + 0.015), (0.046, z + 0.07), (0.052, z + 0.09), (0.038, z + 0.1)], "iron", c, 12, soot)
        g.box(f, [(a - 0.085, a + 0.085, z + 0.02, z + 0.075, 0.0, 0.03)], "iron", c, 0.004, soot)
    if hopper:
        g.lathe(f, a, 0.1, [(0.055, z1 - 0.05), (0.06, z1), (0.12, z1 + 0.16), (0.14, z1 + 0.18), (0.14, z1 + 0.24), (0.12, z1 + 0.24), (0.1, z1 + 0.1)], "iron", c, 4, soot, sq=True)


def railings(col, name, p0, p1, height=1.15, base=0.12, gaps=(), seed=1):
    """Wrought-iron railings with cast spearheads on a stone plinth from plan point p0 to p1; gaps [(s0, s1)] along it for gates or steps."""
    g = Geo(seed)
    p0, p1 = np.array((*p0, base), float), np.array((*p1, base), float)
    L = float(np.linalg.norm(p1 - p0))
    f = Face(p0, np.cross((p1 - p0) / L, UP))
    iron, x = (0.022, 0.024, 0.023), 0.0
    for s0, s1 in [*sorted(gaps), (L, L)]:
        if s0 - x > 0.3:
            n = max(1, int((s0 - x) / 1.2))
            e = np.linspace(x, s0, n + 1)
            g.box(f, [(e[i] + 0.002, e[i + 1] - 0.002, -0.06, 0.16, -0.12, 0.12) for i in range(n)], "stone", PORTLAND, 0.015, 0.5)
            g.box(f, [(x, s0, height, height + 0.012, -0.02, 0.02), (x, s0, 0.25, 0.262, -0.02, 0.02)], "iron", iron, 0.002, 0.1)
            for k, a in enumerate(np.arange(x + 0.07, s0, 0.125)):
                big = k % 10 == 0
                r, t = (0.017, height + 0.22) if big else (0.0095, height + 0.16)
                g.lathe(f, a, 0, [(r, 0.16), (r, t - 0.12), (r * 1.7, t - 0.115), (r * 1.7, t - 0.1), (r, t - 0.095), (r * 2.1, t - 0.04), (0.001, t + 0.07)], "iron", iron, 8 if big else 6, 0.1)
        x = s1
    return [g.obj(col, name)]


# ------------------------------------------------------------------------------------------------ the house
def terrace_house(col, name, origin, normal, width, storeys=3, ground="door", colour=STOCK, bays=2, heights=(3.0, 2.8, 2.55, 2.3), heads="rubbed", bond="flemish", soot=0.4, roof="parapet", depth=8.0,
                  shop=None, door_at=0.12, door_paint=(0.04, 0.06, 0.045), case="plain", paint=(0.34, 0.32, 0.26), bars=(2, 2), lit=0.3, decay=0.15, ends=(False, False), stack=(True, False), shutters=False,
                  passage=None, steps=1, pipe=True, detail=2, seed=1):
    """A terrace house front in full depth, standing at `origin` (its LEFT foot seen from the street) and facing `normal`.
    ground "door" (door + windows) | "shop" (shop = dict for shop_front) | "blank"; passage = (a, half width, spring, rise) also cuts an
    archway for passage_arch. heads rubbed|segment|stone; roof parapet|eaves; lit = share of windows with a light; decay = share of
    broken panes and boarded windows; ends = which gable ends are seen (left, right), stack = chimney stacks on the (left, right)
    party wall; an end may also be "hip" (a corner house: its other front stands there and the roof is hipped); detail 2 near, 1 further off, 0 a far house with simple windows. -> (objects, lights)"""
    rng = np.random.default_rng(5000 + seed)
    g, f = Geo(seed), Face(origin, normal)
    objs, li, colour = [], [], np.array(colour)
    hs = list(heights)[:storeys]
    if ground == "shop":
        hs[0] = max(hs[0], 3.75)
    fl = np.concatenate([[0.0], np.cumsum(hs)])
    H = float(fl[-1])
    top = round((H + (rng.uniform(0.55, 0.85) if roof == "parapet" else 0.0)) / 0.075) * 0.075
    holes, wins, streak = [], [], []
    w0 = min(1.02, width / bays * 0.48)
    red = RED if heads != "stone" and rng.random() < 0.75 else colour
    if ground == "shop":
        s = dict(a0=0.1, a1=width - 0.1, seed=seed, lit=1.0)
        s.update(shop or {})
        a0, a1 = s.pop("a0"), s.pop("a1")
        o, l = shop_front(g, col, name + "_Shop", f, a0, a1, **s)
        objs += o
        li += l
        holes.append(hole(a0, a1, 0, s.get("height", 3.3)))
    elif ground == "door":
        da = door_at * width if door_at < 1 else door_at
        zt = door(g, f, da, 0.95, 2.08, door_paint, case=case, fan=rng.random() < 0.7, lit=0.8 if rng.random() < lit else 0.0, steps=steps, soot=soot, seed=seed)
        holes.append(hole(da, da + 0.95, 0, zt))
        if case != "hood":
            holes.append(flat_arch(g, f, da, da + 0.95, zt, 0.225, "segment" if heads == "segment" else "rubbed", red, soot, seed))
        free = [(0.35, da - 0.35), (da + 1.3, width - 0.35)]
        if passage:
            pa, ph = passage[0], passage[1]
            free = [q for a, b in free for q in ((a, min(b, pa - ph - 0.45)), (max(a, pa + ph + 0.45), b))]
        for a, b in free:
            n = min(int((b - a) // 1.45), 2) or (1 if b - a >= 0.95 else 0)
            w = min(w0, (b - a) / max(n, 1) - 0.1)
            wins += [(a + (b - a) * (k + 0.5) / n - w / 2, 0.85 + 0.12 * steps, w, hs[0] - 1.4 - 0.12 * steps, 0) for k in range(n)]
    if passage:
        holes.append(arch_hole(*passage))
    for s in range(1, storeys):
        wins += [(width * (b + 0.5) / bays - w0 / 2, float(fl[s]) + 0.62, w0, hs[s] - (1.05 if s < storeys - 1 or storeys < 3 else 1.2), s) for b in range(bays)]
    for i, (a, z, w, h, s) in enumerate(wins):
        z, h = round(z / 0.075) * 0.075, round(h / 0.075) * 0.075                          # to brick courses
        sd = seed * 37 + i
        holes += [hole(a, a + w, z - 0.078, z + h), flat_arch(g, f, a, a + w, z + h, 0.3 if heads == "rubbed" else 0.225, heads, red, soot, sd)]
        sill(g, f, a, a + w, z, soot, sd)
        streak.append((a, a + w, z))
        on, r = rng.random() < lit, rng.random()
        dress = "boards" if (not on and r < decay * 0.6) else str(rng.choice(["curtains", "blind", "net", "bare", "curtains", "rags"] if decay > 0.1 else ["curtains", "blind", "net"]))
        if detail:
            sash(g, f, a, z, w, h, 0.11, bars, paint, rng.uniform(0.45, 1.0) if on else 0.0, dress, decay * 0.45, 0.12 if rng.random() < 0.08 and not on else 0.0, colour, None if sd % 4 else (0.3, 0.28, 0.23), soot, sd)
        else:
            jambs(g, f, a, a + w, z, z + h, 0.12, colour, soot, None, sd)
            g.box(f, [(a, a + w, z + h / 2 - 0.02, z + h / 2 + 0.02, -0.14, -0.1), (a + w / 2 - 0.012, a + w / 2 + 0.012, z, z + h, -0.14, -0.1)], "paint", paint, 0.004, 0.3)
            g.quads(f.P([a, a + w, a + w, a], [z, z, z + h, z + h], -0.12), "glow" if on else "slate", np.array((0.4, 0.3, 0.16)) * np.array(GAS) * rng.uniform(0.3, 0.8) if on else (0.012, 0.013, 0.015))
        if s == 0 and shutters and not on:                                                # outside flap shutters folded back
            for x0 in (a - w / 2 - 0.02, a + w + 0.02):
                if x0 > 0.02 and x0 + w / 2 < width:
                    g.box(f, [(x0, x0 + w / 2, z, z + h, 0.012, 0.045)], "paint", door_paint, 0.005, soot)
                    g.rects(f, [(x0 + 0.06, x0 + w / 2 - 0.06, z + 0.08, z + h * 0.45), (x0 + 0.06, x0 + w / 2 - 0.06, z + h * 0.53, z + h - 0.08)], 0.04, 0.055, 0.012, "paint", np.array(door_paint) * 1.15, soot)
        if on and s == 0:
            li.append((f"Window_{name}_{i}", tuple(f.P(a + w / 2, z + h * 0.5, 0.06)), 13.0, GAS, 0.7, tuple(f.N)))

    def stain(a, z):
        out = 0.12 + 0.3 * sm(z, top - 0.9, top) + 0.22 * (1 - sm(z, 0.1, 0.7))
        for a0, a1, zs in streak:
            near = np.maximum(np.exp(-((a - a0 + 0.02) / 0.07) ** 2), np.exp(-((a - a1 - 0.02) / 0.07) ** 2)) + 0.35 * ((a > a0) & (a < a1))
            out = out + 0.38 * near * np.where(z < zs, np.exp(-np.clip(zs - z, 0, 50) / 0.55), 0.0)
        return out
    pt = [(rng.uniform(0.5, width - 0.5), rng.uniform(1, H - 0.5), rng.uniform(0.3, 0.9), rng.uniform(0.2, 0.7), np.array([GREY, PLUM, tuple(0.75 * c for c in RED)][int(rng.integers(3))])) for _ in range(int(rng.integers(0, 3)))]
    brick_wall(g, f, 0, width, 0.0, top, holes, colour, soot, stain, bond, pt if detail else (), max(detail, 1), seed)
    if rng.random() < 0.6 and storeys > 2 and ground != "shop":                             # string course
        z, st = float(fl[1]) + 0.1, heads == "stone"
        g.extrude(f, [(0.0, z), (0.05, z + 0.01), (0.055, z + 0.11), (0.0, z + 0.15)], 0.0, width, "stone" if st else "brick", PORTLAND if st else colour * 0.9, soot)
    if roof == "parapet":                                                                   # cornice and coping
        z = H - 0.1
        if seed % 3:
            g.extrude(f, [(0.0, z), (0.06, z + 0.02), (0.07, z + 0.07), (0.14, z + 0.11), (0.2, z + 0.16), (0.21, z + 0.21), (0.0, z + 0.25)], 0.0, width, "stone", np.array(PORTLAND) * 0.9, soot + 0.2)
        else:
            n = int(width / 0.15)
            g.box(f, [(i * width / n + 0.02, i * width / n + 0.11, z, z + 0.07, -0.02, 0.06) for i in range(n)] + [(0, width, z + 0.075, z + 0.145, -0.02, 0.08)], "brick", colour * 0.9, 0.004, soot + 0.15)
        e = np.linspace(0, width, max(2, int(width / 0.9)) + 1)
        g.box(f, [(p + 0.002, q - 0.002, top, top + 0.07, -0.3, 0.05) for p, q in zip(e[:-1], e[1:])], "stone", np.array(PORTLAND) * 0.85, 0.012, soot + 0.25)
        g.quads(f.P([width, 0, 0, width], [H - 0.3, H - 0.3, top, top], -0.25), "mortar", (0.1, 0.09, 0.07), 0.5)
        y0, d0 = H - 0.15, -0.35
    else:
        g.box(f, [(0.0, width, H - 0.1, H + 0.02, -0.05, 0.16)], "paint", np.array(paint) * 0.7, 0.006, soot)
        g.tube([f.P(0, H + 0.04, 0.2), f.P(width, H + 0.04, 0.2)], 0.055, "iron", (0.03, 0.03, 0.028), 10, 0.3)
        y0, d0 = H + 0.02, 0.17
    run = depth / 2 + d0
    rise = run * math.tan(math.radians(rng.uniform(34, 42)))
    sl, L, rz = Face(f.P(0, y0, d0), f.N * rise + UP * run, -f.N * run + UP * rise), math.hypot(run, rise), y0 + rise
    if detail:
        hp = [run if e == "hip" else 0.0 for e in ends]
        slates(g, sl, 0.0, width, L, soot * 0.6, seed, hip=hp)
        for q, e in ((0.0, hp[0]), (width, -hp[1])):                                        # lead rolls on the hips
            if e:
                g.tube([sl.P(q, 0, 0.0), sl.P(q + e, L, 0.0)], 0.05, "iron", (0.09, 0.095, 0.1), 8, 0.3)
        g.tube([sl.P(hp[0], L, 0.0), sl.P(width - hp[1], L, 0.0)], 0.07, "brick", (0.14, 0.07, 0.045), 8, 0.5)
    else:
        g.quads(sl.P([0, width, width, 0], [0, 0, L, L], 0), "slate", SLATE, 0.3)
    if "hip" not in ends:
        g.quads(f.P([width, 0, 0, width], [H - 0.2, H - 0.2, rz, rz], [-depth, -depth, -depth / 2, -depth / 2]), "slate", SLATE, 0.5)
        if passage:                                                                         # the arch goes right through
            brick_wall(g, Face(f.P(width, 0, -depth), -f.N), 0, width, 0.0, round(H / 0.075) * 0.075, [arch_hole(width - passage[0], *passage[1:], 0.0)], colour, soot, None, bond, (), 1, seed)
        else:
            g.quads(f.P([width, 0, 0, width], [0, 0, H, H], -depth), "mortar", colour * 0.6, 0.5)
    for k, (a, seen) in enumerate(zip((0.0, width), ends)):                                  # gable ends
        if seen == "hip":
            continue
        s = f.sub(a, 0, 0, -90.0 if k == 0 else 90.0)
        lo, hi = (0.0, depth) if s.A @ f.N < 0 else (-depth, 0.0)
        mid, h1 = (lo + hi) / 2, round(H / 0.075) * 0.075
        g.add(s.P([lo, hi, hi, mid, lo], [0, 0, H - 0.2, rz - 0.05, H - 0.2], -0.005), [(0, 1, 2, 3, 4)], "mortar", colour * 0.5, 0.6)
        if seen:
            brick_wall(g, s, lo, hi, 0.0, h1, (), colour * 0.92, soot + 0.1, None, bond, (), detail, seed + 7 + k)
            for r in range(int((rz - h1) / 0.075)):
                q = (1 - 0.075 * r / (rz - h1)) * depth / 2
                brick_wall(g, s, mid - q, mid + q, h1 + 0.075 * r, h1 + 0.075 * (r + 1), (), colour * 0.9, soot + 0.15, None, bond, (), 1, seed + r)
    for k, on in enumerate(stack):
        if on:
            chimney(g, f, 0.28 if k == 0 else width - 0.28, -depth / 2 + rng.uniform(-0.2, 0.9), rz - 1.4, rz + rng.uniform(0.7, 1.3), pots=int(rng.integers(3, 6)), deep=rng.uniform(1.1, 1.6), colour=colour, detail=1, seed=seed + k)
    if pipe and detail:
        rain_pipe(g, f, width - 0.09 if seed % 2 else 0.09, (H - 0.35) if roof == "parapet" else H - 0.15, 0.08 if ground != "shop" else 3.7)
    objs.insert(0, g.obj(col, name))
    return objs, li


# ------------------------------------------------------------------------------------------------ passage, pavement, road, lamp
def arch_hole(a, half, spring, rise, ring=0.23):
    """The hole a passage arch needs: segmental or round head over a, the ring included."""
    R = (half ** 2 + rise ** 2) / (2 * rise)
    zc = spring + rise - R

    def fn(z):
        if z < spring:
            return (a - half, a + half)
        q = (R + ring) ** 2 - (z - zc) ** 2
        w = min(math.sqrt(q), half + ring) if q > 0 else 0
        return (a - w, a + w) if w else None
    return fn


def passage_arch(col, name, origin, normal, a, half=0.55, spring=1.95, rise=0.3, length=7.6, wash=(0.4, 0.38, 0.32), seed=1):
    """A covered passage through a house: two rowlock arch rings, limewashed and scuffed brick walls, joisted ceiling, flagged floor
    with a gully, iron corner guards. Give terrace_house passage=(a, half, spring, rise) with the same numbers."""
    g, f = Geo(seed), Face(origin, normal)
    rng = g.rng
    R = (half ** 2 + rise ** 2) / (2 * rise)
    zc, t0, ztop = spring + rise - R, math.asin(min(1.0, half / R)), spring + rise
    for k in range(2):
        r0, r1 = R + 0.115 * k + 0.003, R + 0.115 * (k + 1) - 0.003
        n = int(2 * t0 * r0 / 0.078)
        e, j = np.linspace(-t0, t0, n + 1), 0.004 / r0
        Q = np.stack([np.stack([a + r * np.sin(t), zc + r * np.cos(t)], 1) for r, t in ((r0, e[:-1] + j), (r0, e[1:] - j), (r1, e[1:] - j), (r1, e[:-1] + j))], 1)
        g.blocks(f, Q, -0.22, 0.014 + 0.004 * k, 0.003, "brick", _tones(rng, RED, n, 0.15), 0.45)
    t, r = np.linspace(-t0, t0, 17), np.array([0.0, 0.0, 0.23, 0.23]) + R
    g.quads(np.stack([f.P(a + r * np.sin(t[[q, q + 1, q + 1, q]]), zc + r * np.cos(t[[q, q + 1, q + 1, q]]), 0.003) for q in range(16)]), "mortar", MORTAR, 0.4)

    def grime(aa, z):
        return 0.55 * (1 - sm(z, 0.1, 1.0)) * (0.4 + 0.9 * vn(aa * 2, z * 3, seed)) + 0.15 * vn(aa * 5, z * 5, seed + 1)
    for x, turn in ((a - half, 90.0), (a + half, -90.0)):
        s = f.sub(x, 0, 0, turn)
        lo, hi = (-length, 0.0) if s.A @ f.N > 0 else (0.0, length)
        brick_wall(g, s, lo, hi, 0.0, round((ztop + 0.3) / 0.075) * 0.075, (), wash, 0.12, grime, "english", (), 2, seed + int(turn), 0.0045, tuple(0.8 * c for c in wash))
    g.box(f, [(a - half - 0.05, a + half + 0.05, ztop + 0.1, ztop + 0.27, q - 0.065, q) for q in np.arange(-0.28, -length, -0.36)], "timber", (0.1, 0.07, 0.045), 0.006, 0.5)
    g.box(f, [(a - half + i * 0.2 - 0.02, a - half + i * 0.2 + 0.172, ztop + 0.27, ztop + 0.29, -length, -0.22) for i in range(int(2 * half / 0.2) + 1)], "timber", (0.09, 0.065, 0.04), 0.002, 0.5)
    g.quads(f.P([a + half + 0.2, a - half - 0.2, a - half - 0.2, a + half + 0.2], [ztop, ztop, ztop + 0.32, ztop + 0.32], -0.22), "mortar", (0.1, 0.09, 0.07), 0.5)
    y, B = 0.1, []
    while y > -length - 0.3:
        w = rng.uniform(0.5, 0.85)
        B += [(p, q, -0.1, rng.normal(-0.004, 0.004), y - w + 0.006, y) for p, q in ((a - half - 0.02, a - 0.06), (a + 0.06, a + half + 0.02))]
        y -= w
    g.box(f, B, "flag", _tones(rng, YORK, len(B)), 0.012, 0.2)
    g.box(f, [(a - 0.07, a + 0.07, -0.1, -0.03, -length - 0.3, 0.1)], "granite", (0.08, 0.08, 0.08), 0.01, 0.2)
    for s in (-1, 1):
        c = a + s * half
        g.box(f, [(min(c, c - s * 0.012), max(c, c - s * 0.012), 0.0, 1.35, -0.08, 0.024), (min(c - s * 0.012, c + s * 0.07), max(c - s * 0.012, c + s * 0.07), 0.0, 1.35, 0.012, 0.024)], "iron", (0.03, 0.025, 0.022), 0.003, 0.1)
    return [g.obj(col, name)]


def camber(v, half, along=0.0, crown=0.1, ruts=(0.72,), seed=1):
    """Height of a cambered road at distance v from its centre line: crown in the middle, 0 at the gutters, wheel ruts at +-ruts."""
    v, s = np.broadcast_arrays(np.asarray(v, float), np.asarray(along, float))
    h = crown * (1 - np.clip(np.abs(v) / half, 0, 1) ** 1.7)
    wander = 0.12 * (vn(s * 0.13, 0.0, seed) - 0.5)
    for r in ruts:
        h = h - 0.02 * np.exp(-((np.abs(v - wander) - r) / 0.16) ** 2) * (0.5 + vn(s * 0.35, 3.0, seed + 1))
    return h + 0.028 * (vn(s * 0.5, v * 0.6, seed + 2) - 0.5) + 0.012 * (vn(s * 1.9, v * 1.9, seed + 3) - 0.5)


def setts(col, name, x0, y0, x1, y1, height, along="x", seed=1, gutters=True, detail=2):
    """Granite setts in courses across a carriageway that runs along "x" or "y": each stone separate, worn round, tilted, on the
    surface height(x, y); two lengthwise rows along each gutter; mud in the joints. 54 triangles a stone (detail 1: 20)."""
    rng = np.random.default_rng(300 + seed)
    g = Geo(seed)
    L0, L1, W0, W1 = (x0, x1, y0, y1) if along == "x" else (y0, y1, x0, x1)
    gw, S = 0.25 if gutters else 0.0, []
    for r in range(int((L1 - L0) / 0.108)):
        s = L0 + r * 0.108
        e = W0 + gw - rng.uniform(0, 0.15) + np.concatenate([[0], np.cumsum(rng.uniform(0.15, 0.235, int((W1 - W0) / 0.15) + 2))])
        lo, hi = np.maximum(e[:-1], W0 + gw), np.minimum(e[1:], W1 - gw)
        k = hi - lo > 0.05
        S.append(np.stack([np.full(k.sum(), s), np.full(k.sum(), s + 0.108), lo[k], hi[k]], 1))
    for q in (W0, W0 + 0.125, W1 - 0.25, W1 - 0.125) if gutters else ():
        e = L0 + np.concatenate([[0], np.cumsum(rng.uniform(0.17, 0.26, int((L1 - L0) / 0.17)))])
        e = e[e < L1]
        S.append(np.stack([e[:-1], e[1:], np.full(len(e) - 1, q), np.full(len(e) - 1, q + 0.125)], 1))
    S = np.concatenate(S)
    if along == "y":
        S = S[:, [2, 3, 0, 1]]
    n, e = len(S), 0.05
    cx, cy = (S[:, 0] + S[:, 1]) / 2 + rng.normal(0, 0.003, n), (S[:, 2] + S[:, 3]) / 2 + rng.normal(0, 0.003, n)
    hx, hy = (S[:, 1] - S[:, 0]) / 2 - rng.uniform(0.004, 0.009, n), (S[:, 3] - S[:, 2]) / 2 - rng.uniform(0.004, 0.009, n)
    h0 = height(cx, cy) + rng.normal(0, 0.0035, n)
    gx, gy = ((height(cx + a, cy + b) - height(cx - a, cy - b)) / (2 * e) + rng.normal(0, 0.025, n) for a, b in ((e, 0), (0, e)))
    c = 0.32
    ring = np.array([(-1 + c, -1), (1 - c, -1), (1, -1 + c), (1, 1 - c), (1 - c, 1), (-1 + c, 1), (-1, 1 - c), (-1, -1 + c)]) if detail > 1 else np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)
    K, tw, V = len(ring), rng.normal(0, 0.03, n)[:, None], []
    for ins, z in ((0.0, -0.06), (0.0, -0.017), (0.010, -0.005), (0.026, 0.0)) if detail > 1 else ((0.0, -0.05), (0.004, -0.012), (0.018, 0.0)):
        px, py = ring[None, :, 0] * (hx[:, None] - ins), ring[None, :, 1] * (hy[:, None] - ins)
        px, py = px - tw * py, py + tw * px
        V.append(np.stack([cx[:, None] + px, cy[:, None] + py, h0[:, None] + z + gx[:, None] * px + gy[:, None] * py], -1))
    nr, i = len(V), np.arange(K)
    T = np.concatenate([np.stack([r * K + i, r * K + (i + 1) % K, (r + 1) * K + (i + 1) % K, (r + 1) * K + i], 1) for r in range(nr - 1)])
    b = np.arange(n)[:, None] * K * nr
    g.add(np.stack(V, 1), (b[:, None] + T[None]).reshape(-1, 4), "granite", np.repeat(_tones(rng, GRANITE, n, 0.24), K * nr, 0), np.repeat(0.15 + 0.4 * vn(cx * 0.8, cy * 0.8, seed), K * nr))
    g.f.append((b + (nr - 1) * K + i[None], 0))
    X, Y = np.meshgrid(np.linspace(x0 - 0.02, x1 + 0.02, int((x1 - x0) / 0.06) + 1), np.linspace(y0 - 0.02, y1 + 0.02, int((y1 - y0) / 0.06) + 1), indexing="ij")
    g.grid(np.stack([X, Y, height(X, Y) - 0.0165 + 0.012 * (vn(X * 3.1, Y * 3.1, seed + 5) - 0.35)], -1), "mud", (0.06, 0.05, 0.038), 0.2)
    return [g.obj(col, name, 70.0)]


def hollows(x, y, spots, deep=0.03):
    """How much to take off a road's height for the puddles lying in it."""
    out = np.zeros(np.broadcast(x, y).shape)
    for px, py, r in spots:
        out += deep * np.exp(-((x - px) ** 2 + (y - py) ** 2) / (0.6 * r * r))
    return out


def puddles(col, name, spots, height, seed=1):
    """Standing water: spots [(x, y, radius), ..]; each lies level and the stones rise through it. Let height() dip
    about 0.03 under each spot (`hollows`), or the sheet shows its edge."""
    g, n = Geo(seed), 40
    t, i = 2 * np.pi * np.arange(n) / n, np.arange(n)
    for k, (x, y, r) in enumerate(spots):
        rr = r * (0.65 + 0.7 * vn(np.cos(t) * 1.6 + 5 + k, np.sin(t) * 1.6 + 5, seed + k))
        z = float(np.mean(height(x + 0.45 * r * np.cos(t), y + 0.45 * r * np.sin(t)))) - 0.003
        g.add(np.concatenate([np.stack([x + rr * np.cos(t), y + rr * np.sin(t), np.full(n, z)], 1), [[x, y, z]]]), np.stack([i, (i + 1) % n, np.full(n, n)], 1), "water", (0.01, 0.01, 0.01))
    return [g.obj(col, name)]


def dung(col, name, spots, height, seed=1):
    """Horse dung, trodden and fresh, with straw: spots [(x, y, size), ..]."""
    g = Geo(seed)
    rng = g.rng

    def at(x, y):
        return float(height(np.array([x]), np.array([y]))[0])
    for x, y, s in spots:
        for _ in range(int(16 * s)):
            q, t = rng.exponential(0.13) * s, rng.uniform(0, 7)
            px, py, r, fl = x + q * math.cos(t), y + q * math.sin(t), rng.uniform(0.02, 0.038), rng.uniform(0.35, 0.9)
            g.lathe(Face((px, py, at(px, py) - 0.006), (math.cos(t), math.sin(t), 0)), 0, 0, [(0, 0), (r * 0.8, 0.002), (r, r * fl * 0.7), (r * 0.75, r * fl * 1.35), (0, r * fl * 1.65)], "mud", np.array((0.075, 0.052, 0.026)) * rng.uniform(0.6, 1.3), 8)
        for _ in range(int(22 * s)):
            q, t, u, l = rng.exponential(0.22) * s, rng.uniform(0, 7), rng.uniform(0, 7), rng.uniform(0.04, 0.13)
            px, py = x + q * math.cos(t), y + q * math.sin(t)
            z = at(px, py) + 0.004
            g.tube([(px, py, z), (px + l * math.cos(u), py + l * math.sin(u), z + rng.uniform(0, 0.012))], 0.0018, "timber", (0.3, 0.23, 0.11), 4)
    return [g.obj(col, name, 80.0)]


def pavement(col, name, x0, y0, x1, y1, kerb="s", z=0.12, fall=0.025, seed=1):
    """York stone slabs in courses with a granite kerb on side(s) kerb (any of "nsew"); z is the height at the back, it falls to the kerb."""
    rng = np.random.default_rng(700 + seed)
    g, f, kw, j = Geo(seed), Face((0, 0, 0), (0, -1, 0)), 0.3, 0.0035                      # on f: a = x, d = -y
    kx0, kx1, ky0, ky1 = x0 + kw * ("w" in kerb), x1 - kw * ("e" in kerb), y0 + kw * ("s" in kerb), y1 - kw * ("n" in kerb)

    def h(x, y):
        d = np.full(np.shape(x), 9.0)
        for s, v in (("s", y - y0), ("n", y1 - y), ("w", x - x0), ("e", x1 - x)):
            if s in kerb:
                d = np.minimum(d, v)
        return z - fall * np.clip(1 - d / 1.5, 0, 1) + 0.014 * (vn(x * 0.5, y * 0.7, seed) - 0.5)
    long_x = (x1 - x0) < (y1 - y0)                                                        # courses run across the pavement
    L0, L1, W0, W1 = (kx0, kx1, ky0, ky1) if long_x else (ky0, ky1, kx0, kx1)
    e = np.concatenate([[0], np.cumsum(rng.uniform(0.8, 1.25, max(1, int(round((W1 - W0) / 0.62)))))])
    e, S = W0 + e / e[-1] * (W1 - W0), []
    for p, q in zip(e[:-1], e[1:]):
        x = L0 - rng.uniform(0, 0.5)
        while x < L1:
            w = rng.uniform(0.55, 1.15)
            a, b = max(x, L0), min(x + w, L1)
            if b - a > 0.05:
                S.append((a, b, p, q) if long_x else (p, q, a, b))
            x += w
    S = np.array(S)
    n = len(S)
    cr = np.stack([S[:, [0, 2]] + j, S[:, [1, 2]] + (-j, j), S[:, [1, 3]] - j, S[:, [0, 3]] + (j, -j)], 1)
    H = h(cr[..., 0], cr[..., 1]) + rng.normal(0, 0.0022, (n, 4)) + rng.normal(0, 0.0025, (n, 1))
    inn = cr + np.sign(cr.mean(1, keepdims=True) - cr) * 0.005
    V = np.stack([np.concatenate([cr, H[..., None] - 0.09], -1), np.concatenate([cr, H[..., None] - 0.003], -1), np.concatenate([inn, H[..., None]], -1)], 1)
    t = [(k * 4 + i, k * 4 + (i + 1) % 4, k * 4 + 4 + (i + 1) % 4, k * 4 + 4 + i) for k in range(2) for i in range(4)] + [(8, 9, 10, 11)]
    g.add(V, (np.arange(n)[:, None, None] * 12 + np.array(t)[None]).reshape(-1, 4), "flag", np.repeat(_tones(rng, YORK, n, 0.16), 12, 0), np.repeat(rng.uniform(0.05, 0.4, n), 12))
    zm = z - fall - 0.018
    g.quads([[(x0, y0, zm), (x1, y0, zm), (x1, y1, zm), (x0, y1, zm)]], "mud", (0.045, 0.04, 0.03), 0.3)
    for s in kerb:
        u, hi, B = (*((x0, x1) if s in "ns" else (y0, y1)), [])
        while u < hi - 0.02:
            w, zk = min(rng.uniform(0.75, 1.25), hi - u), z - fall + rng.normal(0.004, 0.003)
            p, q = u + 0.003, u + w - 0.003
            B.append({"s": (p, q, -0.15, zk, -y0 - kw, -y0), "n": (p, q, -0.15, zk, -y1, -y1 + kw), "w": (x0, x0 + kw, -0.15, zk, -q, -p), "e": (x1 - kw, x1, -0.15, zk, -q, -p)}[s])
            u += w
        g.box(f, B, "granite", _tones(rng, np.array(GRANITE) * 1.5, len(B), 0.14), 0.018, 0.2)
    return [g.obj(col, name)]


def _lantern(g, f, z, s=1.0, lit=True):
    """The four-sided copper lantern: tapering glazed cage, hipped roof, vent and finial, a fishtail flame."""
    ir = (0.02, 0.026, 0.022)
    b, t, h = 0.184 * s, 0.304 * s, 0.42 * s                                               # corner radii at foot and head
    g.lathe(f, 0, 0, [(0.03 * s, z - 0.06 * s), (b * 0.92, z - 0.02 * s), (b * 1.03, z), (b * 1.03, z + 0.018 * s), (0.0, z + 0.018 * s)], "iron", ir, sq=True)
    th = math.pi / 4 + math.pi / 2 * np.arange(4)
    lo, hi = f.P(b * np.cos(th), z + 0.01, b * np.sin(th)), f.P(t * np.cos(th), z + h, t * np.sin(th))
    for i in range(4):
        k = (i + 1) % 4
        g.tube([lo[i], hi[i]], 0.009 * s, "iron", ir, 6)
        g.tube([hi[i], hi[k]], 0.012 * s, "iron", ir, 6)
        g.quads([[lo[i], lo[k], hi[k], hi[i]]], "glass", (1, 1, 1))
    y = z + h
    g.lathe(f, 0, 0, [(t * 1.08, y - 0.005), (t * 1.1, y + 0.015 * s), (t * 0.5, y + 0.15 * s), (t * 0.36, y + 0.16 * s), (t * 0.36, y + 0.22 * s), (t * 0.48, y + 0.225 * s), (t * 0.15, y + 0.3 * s), (0.0, y + 0.31 * s)], "iron", ir, sq=True)
    g.lathe(f, 0, 0, [(0.012 * s, y + 0.29 * s), (0.026 * s, y + 0.33 * s), (0.008, y + 0.36 * s), (0.02 * s, y + 0.385 * s), (0.0, y + 0.43 * s)], "iron", ir, 10)
    g.tube([f.P(0, z, 0), f.P(0, z + 0.14 * s, 0)], 0.007, "iron", (0.1, 0.07, 0.03), 6)
    if lit:
        zz, w = np.array([0, 0.02, 0.05, 0.08, 0.1]), np.array([0.006, 0.02, 0.042, 0.036, 0.004])
        U, I = np.meshgrid(np.linspace(-1, 1, 7), np.arange(5), indexing="ij")
        C = np.array([(0.5, 0.6, 1.5), (9, 5, 2), (34, 19, 7.5), (30, 16, 6), (12, 6, 2)])[I]
        for turn in (0, 90):
            g.grid(f.sub(0, 0, 0, turn).P(U * w[I] * s, z + (0.145 + zz[I] * (1 + 0.15 * np.cos(U * 6))) * s, 0.004 * np.sin(U * 3)), "glow", C)


def gas_lamp(col, name, x, y, z=0.12, yaw=0.0, height=3.35, lit=True, watts=330.0):
    """A cast-iron street lamp: stepped base, fluted shaft, collars, ladder bar, four-sided lantern and flame. Repeats share one mesh. -> (objects, lights)"""
    key = f"ST_gas_lamp_{int(height * 100)}_{int(lit)}"
    me = bpy.data.meshes.get(key)
    if me is None:
        g, f, ir, h = Geo(5), Face((0, 0, 0), (0, -1, 0)), (0.022, 0.03, 0.025), height
        g.lathe(f, 0, 0, [(0.2, -0.1), (0.2, 0.06), (0.17, 0.09), (0.17, 0.5), (0.185, 0.52), (0.185, 0.56), (0.12, 0.62)], "iron", ir, sq=True, soot=0.3)
        g.lathe(f, 0, 0, [(0.11, 0.6), (0.115, 0.66), (0.09, 0.72), (0.075, 0.8), (0.095, 0.84), (0.095, 0.87), (0.07, 0.9)], "iron", ir, 20, 0.2)
        g.lathe(f, 0, 0, [(0.066, 0.9), (0.06, 1.6), (0.05, h - 0.75)], "iron", ir, 32, 0.15, 0.14)
        g.lathe(f, 0, 0, [(0.05, h - 0.76), (0.075, h - 0.74), (0.078, h - 0.71), (0.055, h - 0.68), (0.042, h - 0.62), (0.036, h - 0.3), (0.05, h - 0.28), (0.052, h - 0.25), (0.03, h - 0.2), (0.028, h - 0.05)], "iron", ir, 20, 0.1)
        g.tube([f.P(-0.36, h - 0.55, 0), f.P(0.36, h - 0.55, 0)], 0.013, "iron", ir, 8)
        for s in (-1, 1):
            g.lathe(f, s * 0.37, 0, [(0.0, h - 0.575), (0.022, h - 0.565), (0.028, h - 0.55), (0.022, h - 0.535), (0.0, h - 0.525)], "iron", ir, 10)
            g.tube([f.P(s * 0.045, h - 0.28, 0), f.P(s * 0.13, h - 0.2, 0), f.P(s * 0.17, h - 0.08, 0), f.P(s * 0.13, h + 0.005, 0)], 0.009, "iron", ir, 6)
        me = g.mesh(key)
        g = Geo(6)
        _lantern(g, f, h, 1.0, lit)
        g.mesh(key + "_lantern")
    obs = [core.link(col, name, me), core.link(col, name + "_Lantern", bpy.data.meshes[key + "_lantern"])]
    for ob in obs:
        ob.location, ob.rotation_euler = (x, y, z), (0, 0, yaw)
    obs[1].visible_shadow = False
    return obs, ([(f"Lamp_{name}", (x, y, z + height + 0.2), watts, GAS, 0.045)] if lit else [])


def wall_lamp(col, name, f, a, z, reach=0.75, lit=True, watts=150.0, scale=0.9):
    """The same lantern on a scrolled iron bracket from a wall. -> (objects, lights)"""
    g, ir = Geo(3), (0.02, 0.026, 0.022)
    g.box(f, [(a - 0.05, a + 0.05, z - 0.55, z - 0.02, 0.0, 0.025)], "iron", ir, 0.006)
    g.tube([f.P(a, z - 0.09, 0.02), f.P(a, z - 0.07, reach * 0.6), f.P(a, z - 0.06, reach)], 0.014, "iron", ir, 8)
    t, u = np.linspace(0, 1, 15), np.linspace(0, 5.2, 18)
    g.tube(f.P(a, z - 0.5 + 0.4 * t ** 1.6, 0.02 + reach * 0.8 * np.sin(t * np.pi / 2)), 0.01, "iron", ir, 8)
    g.tube(f.P(a, z - 0.27 + (0.1 - 0.014 * u) * np.sin(u), 0.17 + (0.1 - 0.014 * u) * np.cos(u)), 0.008, "iron", ir, 6)
    q, g2 = f.sub(a, 0, reach), Geo(4)
    _lantern(g2, q, z, scale, lit)
    obs = [g.obj(col, name), g2.obj(col, name + "_Lantern")]
    obs[1].visible_shadow = False
    return obs, ([(f"Lamp_{name}", tuple(q.P(0, z + 0.2 * scale, 0)), watts, GAS, 0.045)] if lit else [])
