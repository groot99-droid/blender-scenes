"""London round the Whitechapel street: smog sky, the houses behind the church, six layers of roofs, the Clock Tower of Westminster.

build(col, spec) makes everything beyond the built street; sky(world, preset) paints the sky (called by whitechapel2.light()).
Far things do not rely on the fog box (it ends at x -14 .. 116, y 24 .. 136): their materials mix towards the sky colour in the
viewing direction (the same node group the world uses) by the object's custom property "haze", 0 clear .. 1 gone. Change that
number on an object to bring a thing nearer or push it back.

FILM CHEAT: Dorset Street looks due west and Commercial Street due south, so no single spot shows in both. Westminster therefore stands
twice, as linked copies: WC2_Skyline_West_* (seen down Dorset Street and from Aerial) and WC2_Skyline_South_* (seen down
Commercial Street). They are 80 degrees apart as seen from the crossing: never pan a wide lens from one to the other.
"""
import math

import bpy
import numpy as np

import spec as SP
from setkit import core
from setkit import street as st

P, M = "WC2_Skyline_", "MAT_wc2_skyline_"
LIGHTS = []
POTS = []                                                # tops of chimney pots near enough to be seen smoking
TEST_ZONES = ("ground", "near", "far", "court", "church")
_views = {**SP.CAMERAS, **SP.DETAILS}
TEST_VIEWS = [_views[k] for k in ("Setts", "DorsetEast", "Dorset", "HighStreet", "Commercial", "Aerial")] + [
    ((56.6, 81.0, 1.65), (30.0, 81.1, 7.6), 110), ((70.6, 99.0, 1.7), (65.9, 66.0, 9.0), 85), ((64.0, 84.0, 3.0), (100.0, 103.0, 5.0), 40), ((66.0, 80.0, 24.0), (20.0, 60.0, 20.0), 24)]
STOCK, RED, PLUM, GREY, SLATE = (np.array(c) for c in (st.STOCK, st.RED, st.PLUM, st.GREY, st.SLATE))
LIME, LIME_DK, LEAD, GILT = np.array((0.36, 0.31, 0.22)), np.array((0.085, 0.072, 0.055)), np.array((0.075, 0.08, 0.082)), np.array((0.62, 0.42, 0.12))
WIND = np.array((0.93, 0.36, 0.0))                       # the smoke drifts east-north-east
MOON = (-0.09, -0.935, 0.344)                            # low in the south, behind cloud

# sky: colours at the top, half way up and along the horizon, the cloud bellies, light the street receives, cloud contrast, moon, window glow
SKY = {"dusk": dict(top=(0.066, 0.082, 0.108), mid=(0.200, 0.214, 0.216), glow=(0.780, 0.475, 0.175), ambient=(0.46, 0.50, 0.555), power=1.0, contrast=1.35, moon=0.0, lit=1.6, haze=1.0),
       "night": dict(top=(0.0055, 0.0095, 0.0195), mid=(0.0200, 0.0255, 0.0350), glow=(0.1250, 0.0800, 0.0340), ambient=(0.035, 0.047, 0.070), power=1.0, contrast=1.5, moon=1.0, lit=0.8, haze=1.0)}


# ------------------------------------------------------------------------------------------------ shader helpers
class _N:
    """Short hands for building a node tree."""

    def __init__(self, nt):
        self.nt, self.L = nt, nt.links.new

    def new(self, kind, **props):
        n = self.nt.nodes.new("ShaderNode" + kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.L(v, sock)
        elif isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == "RGBA":
            sock.default_value = (*v, 1)
        else:
            sock.default_value = v

    def math(self, op, a, b=0.0, clamp=False):
        n = self.new("Math", operation=op, use_clamp=clamp)
        self.put(n.inputs[0], a)
        self.put(n.inputs[1], b)
        return n.outputs[0]

    def vec(self, op, a, b=None):
        n = self.new("VectorMath", operation=op)
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[3 if op == "SCALE" else 1], b)
        return n.outputs["Value" if op in ("DOT_PRODUCT", "LENGTH") else "Vector"]

    def ramp(self, v, a, b, c=0.0, d=1.0):
        n = self.new("MapRange", interpolation_type="SMOOTHSTEP")
        for i, q in enumerate((v, a, b, c, d)):
            self.put(n.inputs[i], q)
        return n.outputs[0]

    def mix(self, f, a, b, mode="MIX"):
        n = self.new("Mix", data_type="RGBA", blend_type=mode)
        for s, v in ((n.inputs[0], f), (n.inputs[6], a), (n.inputs[7], b)):
            self.put(s, v)
        return n.outputs[2]

    def noise(self, v, scale, detail=5.0, rough=0.55, distortion=0.0):
        n = self.new("TexNoise")
        self.put(n.inputs["Vector"], v)
        for k, q in (("Scale", scale), ("Detail", detail), ("Roughness", rough), ("Distortion", distortion)):
            n.inputs[k].default_value = q
        return n.outputs[0]

    def value(self, name, v=1.0):
        n = self.new("Value")
        n.name = n.label = name
        n.outputs[0].default_value = v
        return n.outputs[0]

    def rgb(self, name, v):
        n = self.new("RGB")
        n.name = n.label = name
        n.outputs[0].default_value = (*v, 1)
        return n.outputs[0]


def _sky_group():
    """Colour of the smog in a direction: torn overcast, slate above, gaslit coal smoke along the horizon."""
    gr = bpy.data.node_groups.get("WC2_Smog")
    if gr:
        return gr
    gr = bpy.data.node_groups.new("WC2_Smog", "ShaderNodeTree")
    gr.interface.new_socket("Direction", in_out="INPUT", socket_type="NodeSocketVector")
    gr.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    n, S = _N(gr), SKY["dusk"]
    d = n.vec("NORMALIZE", gr.nodes.new("NodeGroupInput").outputs[0])
    sp = n.new("SeparateXYZ")
    n.L(d, sp.inputs[0])
    e = n.math("MAXIMUM", sp.outputs[2], 0.0)
    k = n.math("DIVIDE", 1.0, n.math("ADD", e, 0.16))
    cb = n.new("CombineXYZ")                                                                    # the cloud deck, seen from below in perspective
    n.L(n.math("MULTIPLY", sp.outputs[0], k), cb.inputs[0])
    n.L(n.math("MULTIPLY", sp.outputs[1], k), cb.inputs[1])
    n.L(n.math("MULTIPLY", e, 1.5), cb.inputs[2])
    big, small = n.noise(cb.outputs[0], 0.62, 4.0, 0.5, 0.5), n.noise(cb.outputs[0], 1.9, 7.0, 0.6, 0.35)
    rag = n.noise(d, 5.5, 6.0, 0.6, 0.8)                                                        # smoke banks near the horizon, not flattened
    c = n.math("ADD", n.math("MULTIPLY", big, 0.5), n.math("ADD", n.math("MULTIPLY", small, 0.32), n.math("MULTIPLY", rag, 0.18)))
    c = n.ramp(c, 0.36, 0.64)
    con = n.value("contrast", S["contrast"])
    col = n.mix(n.ramp(e, 0.05, 0.5), n.rgb("mid", S["mid"]), n.rgb("top", S["top"]))
    br = n.math("ADD", 1.0, n.math("MULTIPLY", con, n.math("SUBTRACT", n.math("MULTIPLY", c, 1.35), 0.62)))
    col = n.vec("SCALE", col, br)
    low = n.math("EXPONENT", n.math("MULTIPLY", e, -4.4))
    g = n.math("MULTIPLY", low, n.math("ADD", 0.5, n.math("ADD", n.math("MULTIPLY", c, 0.34), n.math("MULTIPLY", rag, 0.3))), True)
    col = n.mix(g, col, n.vec("SCALE", n.rgb("glow", S["glow"]), n.math("ADD", 0.72, n.math("MULTIPLY", c, 0.45))))
    m = n.vec("DOT_PRODUCT", d, tuple(np.array(MOON) / np.linalg.norm(MOON)))
    thin = n.math("POWER", n.math("SUBTRACT", 1.05, c), 1.5)
    halo = n.math("ADD", n.math("MULTIPLY", n.math("POWER", n.ramp(m, 0.90, 1.0), 4.0), 0.10), n.math("MULTIPLY", n.ramp(m, 0.99993, 0.99998), 0.26))
    moon = n.vec("SCALE", (0.82, 0.88, 1.0), n.math("MULTIPLY", n.math("MULTIPLY", halo, thin), n.value("moon", 0.0)))
    col = n.vec("ADD", col, moon)
    n.L(col, gr.nodes.new("NodeGroupOutput").inputs[0])
    return gr


def sky(world, preset):
    """Paint the world for a preset. The eye and the wet stones see the smog; walls and fog get an even light of the old strength."""
    S, gr = SKY[preset], _sky_group()
    for k in ("top", "mid", "glow"):
        gr.nodes[k].outputs[0].default_value = (*S[k], 1)
    for k in ("contrast", "moon"):
        gr.nodes[k].outputs[0].default_value = S[k]
    nt = world.node_tree
    bg = nt.nodes["Background"]
    if "ambient" not in nt.nodes:
        n = _N(nt)
        tc, lp, s = n.new("TexCoord"), n.new("LightPath"), n.new("Group", node_tree=gr)
        n.L(tc.outputs["Generated"], s.inputs[0])
        eye = n.math("MAXIMUM", lp.outputs["Is Camera Ray"], n.math("MAXIMUM", lp.outputs["Is Glossy Ray"], lp.outputs["Is Transmission Ray"]))
        n.L(n.mix(eye, n.rgb("ambient", S["ambient"]), s.outputs[0]), bg.inputs[0])
    nt.nodes["ambient"].outputs[0].default_value = (*S["ambient"], 1)
    bg.inputs[1].default_value = S["power"]
    for m in bpy.data.materials:
        if m.name.startswith(M):
            for k in ("lit", "haze"):
                if k in m.node_tree.nodes:
                    m.node_tree.nodes[k].outputs[0].default_value = S[k]


def _start(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    m.cycles.emission_sampling = "NONE"
    n = _N(m.node_tree)
    geo = n.new("NewGeometry")
    s = n.new("Group", node_tree=_sky_group())
    n.L(n.vec("SCALE", geo.outputs["Incoming"], -1.0), s.inputs[0])
    at = n.new("Attribute", attribute_name="st_c")
    return m, n, geo, s.outputs[0], at


def _haze(n, geo):
    """Share of smog between the eye and the thing: its "haze", thicker near the ground and in drifting banks."""
    ob = n.new("Attribute", attribute_name="haze", attribute_type="OBJECT")
    h = n.math("MULTIPLY", ob.outputs["Fac"], n.value("haze"))
    sp = n.new("SeparateXYZ")
    n.L(geo.outputs["Position"], sp.inputs[0])
    low = n.math("EXPONENT", n.math("MULTIPLY", n.math("MAXIMUM", sp.outputs[2], 0.0), -0.045))
    bank = n.math("SUBTRACT", n.noise(geo.outputs["Position"], 0.021, 4.0), 0.5)
    k = n.math("ADD", 1.0, n.math("ADD", n.math("MULTIPLY", low, 0.35), n.math("MULTIPLY", bank, 0.5)))
    melt = n.new("Attribute", attribute_name="melt", attribute_type="OBJECT")                    # below this height the thing dissolves into the smog
    foot = n.ramp(n.math("SUBTRACT", sp.outputs[2], melt.outputs["Fac"]), -22.0, 0.0, 0.55, 0.0)
    return n.math("MINIMUM", n.math("ADD", n.math("MULTIPLY", h, k), foot), 0.94)


def _solid(kind):
    m, n, geo, air, at = _start(M + kind)
    pos = geo.outputs["Position"]
    v = n.math("ADD", n.ramp(n.noise(pos, 0.55, 6.0, 0.62), 0.28, 0.72, 0.62, 1.3), n.ramp(n.noise(pos, 7.0, 3.0), 0.3, 0.7, -0.14, 0.14))
    col = n.vec("SCALE", at.outputs["Color"], v)
    if kind == "wall":                                                                          # brick courses, 75 mm, on every upright face
        sp, cb = n.new("SeparateXYZ"), n.new("CombineXYZ")
        n.L(pos, sp.inputs[0])
        n.L(n.math("ADD", sp.outputs[0], sp.outputs[1]), cb.inputs[0])
        n.L(sp.outputs[2], cb.inputs[1])
        bt = n.new("TexBrick")
        n.L(cb.outputs[0], bt.inputs["Vector"])
        for k, q in (("Color1", (0.72, 0.72, 0.72, 1)), ("Color2", (1.3, 1.3, 1.3, 1)), ("Mortar", (0.8, 0.8, 0.78, 1)), ("Scale", 1.0), ("Mortar Size", 0.008), ("Bias", 0.0), ("Brick Width", 0.225), ("Row Height", 0.075)):
            bt.inputs[k].default_value = q
        col = n.mix(1.0, col, bt.outputs["Color"], "MULTIPLY")
    soot = n.math("MULTIPLY", at.outputs["Alpha"], n.ramp(n.noise(pos, 0.3, 4.0), 0.3, 0.65, 0.4, 1.2), True)
    col = n.mix(soot, col, (0.014, 0.013, 0.012))
    b = n.new("BsdfPrincipled")
    n.L(col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.9 if kind == "wall" else 0.5
    em, mx = n.new("Emission"), n.new("MixShader")
    n.L(air, em.inputs[0])
    for a, c in ((_haze(n, geo), mx.inputs[0]), (b.outputs[0], mx.inputs[1]), (em.outputs[0], mx.inputs[2]), (mx.outputs[0], n.new("OutputMaterial").inputs[0])):
        n.L(a, c)
    return m


def _glow():
    m, n, geo, air, at = _start(M + "glow")
    h = _haze(n, geo)
    v = n.math("MULTIPLY", n.value("lit"), n.ramp(n.noise(geo.outputs["Position"], 1.7, 2.0), 0.3, 0.7, 0.6, 1.35))
    em = n.new("Emission")
    n.L(n.mix(n.math("MULTIPLY", h, 0.8), n.vec("SCALE", at.outputs["Color"], v), air), em.inputs[0])
    n.L(em.outputs[0], n.new("OutputMaterial").inputs[0])
    return m


def _smoke():
    """Soft smoke on a closed plume: nothing at the silhouette, torn by noise. st_c alpha = how thick, red = how pale."""
    m, n, geo, air, at = _start(M + "smoke")
    lw = n.new("LayerWeight")
    lw.inputs[0].default_value = 0.5
    face = n.ramp(n.math("SUBTRACT", 1.0, lw.outputs["Facing"]), 0.04, 0.8)
    tear = n.ramp(n.noise(geo.outputs["Position"], 0.16, 6.0, 0.62, 0.6), 0.34, 0.68)
    a = n.math("MULTIPLY", n.math("MULTIPLY", face, tear), at.outputs["Alpha"], True)
    em, tr, mx = n.new("Emission"), n.new("BsdfTransparent"), n.new("MixShader")
    n.L(n.vec("SCALE", air, at.outputs["Color"]), em.inputs[0])
    for p, q in ((a, mx.inputs[0]), (tr.outputs[0], mx.inputs[1]), (em.outputs[0], mx.inputs[2]), (mx.outputs[0], n.new("OutputMaterial").inputs[0])):
        n.L(p, q)
    return m


def _halo():
    """Light scattered round a dial: adds, never covers, and is nothing at its edge."""
    m, n, geo, air, at = _start(M + "halo")
    em, tr, ad = n.new("Emission"), n.new("BsdfTransparent"), n.new("AddShader")
    em.inputs[0].default_value = (1.0, 0.72, 0.38, 1)
    n.L(n.math("MULTIPLY", n.math("POWER", at.outputs["Alpha"], 2.4), n.math("MULTIPLY", n.value("lit"), 0.16)), em.inputs[1])
    for p, q in ((em.outputs[0], ad.inputs[0]), (tr.outputs[0], ad.inputs[1]), (ad.outputs[0], n.new("OutputMaterial").inputs[0])):
        n.L(p, q)
    return m


_MAKE = {"wall": lambda: _solid("wall"), "plain": lambda: _solid("plain"), "glow": _glow, "smoke": _smoke, "halo": _halo}
_KEY = {"brick": "wall", "glow": "glow", "cloth": "smoke", "glass": "halo"}                      # Geo material key -> my material; every other key is "plain"


def put(g, col, name, haze, loc=(0, 0, 0), turn=0.0, scale=1.0, me=None, melt=0.0):
    """Write a Geo (or another copy of a mesh) as an object with my own materials."""
    if me is None:
        me = g.mesh(P + name)
        for i, k in enumerate(g.mats):
            k = _KEY.get(k, "plain")
            me.materials[i] = bpy.data.materials.get(M + k) or _MAKE[k]()
    ob = core.link(col, P + name, me)
    ob.location, ob.rotation_euler, ob.scale = loc, (0, 0, turn), (scale,) * 3
    ob["haze"], ob["melt"] = float(haze), float(melt)
    if any(m.name.startswith((M + "smoke", M + "halo")) for m in me.materials):
        ob.visible_shadow = ob.visible_diffuse = ob.visible_volume_scatter = False
    return ob


# ------------------------------------------------------------------------------------------------ houses
LAMPLIGHT = np.array([(1.0, 0.52, 0.19), (1.0, 0.62, 0.28), (1.0, 0.72, 0.42), (0.95, 0.42, 0.14)])


def _lamp(rng, n=None):
    c = LAMPLIGHT[rng.integers(0, 4, n)]
    return c * (rng.uniform(0.25, 1.0, n)[:, None] if n else rng.uniform(0.25, 1.0))


def windowed(g, rng, f, a0, a1, z1, rows, colour, soot, lit, lod, pitch=2.0, storey=2.9, size=(0.95, 1.55), arch=False, z0=0.0):
    """A wall from z0 to z1 with `rows` storeys of windows counted down from the top. lod 2 cuts real openings, 1 lays framed ones on, 0 only panes."""
    w, h = size
    n = max(1, int((a1 - a0 - 0.5) / pitch))
    c = a0 + (a1 - a0) * (np.arange(n) + 0.5) / n
    sills = [z for z in (z1 - 0.75 - h - storey * k for k in range(rows)) if z > z0 + 0.5]
    if lod < 2 or not sills:
        g.quads(f.P([a0, a1, a1, a0], [z0, z0, z1, z1], 0.0), "brick", colour, soot)
    else:
        e = sorted([z0, z1] + [q for s in sills for q in (s, s + h)])
        for lo, hi in zip(e[:-1], e[1:]):
            if any(abs(lo - s) < 1e-6 for s in sills):
                x = np.concatenate([[a0], np.stack([c - w / 2, c + w / 2], 1).ravel(), [a1]]).reshape(-1, 2)
            else:
                x = np.array([[a0, a1]])
            g.quads(np.stack([f.P(x[:, i], z, 0.0) for i, z in ((0, lo), (1, lo), (1, hi), (0, hi))], 1), "brick", colour, soot)
    if not sills:
        return
    C, Z = (q.ravel() for q in np.meshgrid(c, sills))
    k = rng.random(len(C)) > (0.45, 0.04, -1)[lod]                                              # a cut opening always gets its window
    C, Z = C[k], Z[k]
    m = len(C)
    if not m:
        return
    d = -0.14 if lod == 2 else 0.02
    q = np.stack([f.P(C + s * w / 2, Z + t * h, d) for s, t in ((-1, 0), (1, 0), (1, 1), (-1, 1))], 1)
    on = rng.random(m) < lit
    half = on & (rng.random(m) < 0.3)                                                           # a blind half drawn
    q[half, 2:] = q[half, 2:] - np.array((0, 0, h * 0.45))
    if on.any():
        c, o = _lamp(rng, int(on.sum())) * (0.8 if lod == 2 else 1.0), q[on]
        if lod:                                                                                 # curtains drawn part way in from the sides
            u, v = rng.uniform(0.12, 0.3, (2, len(o), 1))
            p0, p1, p3, p2 = o[:, 0] + (o[:, 1] - o[:, 0]) * u, o[:, 1] - (o[:, 1] - o[:, 0]) * v, o[:, 3] + (o[:, 2] - o[:, 3]) * u, o[:, 2] - (o[:, 2] - o[:, 3]) * v
            g.quads(np.stack([p0, p1, p2, p3], 1), "glow", c)
            g.quads(np.concatenate([np.stack([o[:, 0], p0, p3, o[:, 3]], 1), np.stack([p1, o[:, 1], o[:, 2], p2], 1)]), "glow", np.tile(c * (0.42, 0.3, 0.22), (2, 1)))
        else:
            g.quads(o, "glow", c)
    if (~on).any():
        g.quads(q[~on], "slate", np.array((0.02, 0.021, 0.024)) * rng.uniform(0.5, 2.2, int((~on).sum()))[:, None], 0.0)
    if not lod:
        return
    if lod == 1:
        T = lambda x0, x1, y0, y1, dd: np.stack([f.P(C + x, Z + y, dd) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], 1)
        g.quads(T(-w / 2 - 0.1, w / 2 + 0.1, -0.16, 0.0, 0.05), "stone", np.array(st.PORTLAND) * 0.6, soot * 0.7)
        g.quads(T(-w / 2 - 0.12, w / 2 + 0.12, h, h + 0.24, 0.03), "brick", RED * 0.9 if arch else colour * 1.25, soot * 0.8)
        g.quads(np.concatenate([T(-0.03, 0.03, 0, h, 0.04), T(-w / 2, w / 2, h / 2 - 0.035, h / 2 + 0.035, 0.04)]), "paint", (0.3, 0.28, 0.23), 0.4)
        return
    B = lambda x0, x1, y0, y1, d0, d1: np.stack([np.broadcast_to(v, (m,)) for v in (C + x0, C + x1, Z + y0, Z + y1, d0, d1)], 1)
    g.box(f, B(-w / 2 - 0.1, w / 2 + 0.1, -0.12, 0.0, -0.1, 0.1), "stone", np.array(st.PORTLAND) * 0.6, 0.01, soot * 0.7)
    g.box(f, B(-w / 2 - 0.12, w / 2 + 0.12, h, h + 0.24, -0.05, 0.03), "brick", RED * 0.9 if arch else colour * 1.25, 0.01, soot * 0.8)
    if lod == 2:
        for x0, x1 in ((-w / 2, -w / 2 + 0.02), (w / 2 - 0.02, w / 2)):
            g.box(f, B(x0, x1, 0.0, h, -0.15, -0.002), "brick", colour * 0.8, 0.002, soot)
        g.box(f, B(-w / 2, w / 2, h - 0.03, h - 0.001, -0.15, -0.002), "stone", colour * 0.5, 0.002, soot)
    P_ = np.array((0.3, 0.28, 0.23))
    g.box(f, np.concatenate([B(-0.025, 0.025, 0, h, d, d + 0.05), B(-w / 2, w / 2, h / 2 - 0.03, h / 2 + 0.03, d, d + 0.06)]), "paint", P_, 0.004, 0.4)


def stack(g, rng, f, a, d, z0, z1, colour, lod, pots=4, along=True):
    """A chimney stack with its oversailing courses and a row of odd pots."""
    L, w = 0.32 * pots + 0.25, 0.56
    ha, hd = (w / 2, L / 2) if along else (L / 2, w / 2)
    g.box(f, [(a - ha, a + ha, z0, z1, d - hd, d + hd), (a - ha - 0.08, a + ha + 0.08, z1 - 0.3, z1 - 0.1, d - hd - 0.08, d + hd + 0.08)], "brick", colour * rng.uniform(0.6, 1.0), 0.015, 0.65)
    if lod:
        o = L * (0.5 / pots - 0.5)
        POTS.append(f.P(a + (0 if along else o), z1 + 0.5, d + (o if along else 0)))
    for k in range(pots):
        if k and rng.random() < 0.08:
            continue
        o, h, r = (k + 0.5) / pots * L - L / 2, rng.uniform(0.4, 1.0), rng.uniform(0.1, 0.135)
        pr = [(r * 1.2, z1 - 0.05), (r, z1 + h - 0.08), (r * 1.25, z1 + h - 0.06), (r * 1.2, z1 + h)] if lod else [(r * 1.25, z1 - 0.05), (r * 1.1, z1 + h)]
        g.lathe(f, a + (0 if along else o), d + (o if along else 0), pr, "stone", np.array((0.25, 0.115, 0.06)) if rng.random() < 0.65 else np.array((0.3, 0.24, 0.15)), 8 if lod > 1 else 6 if lod else 4, 0.5)


def house(g, rng, x, y, ang, w, d, top, colour, roof="gable", lit=0.16, lod=1, rows=3, stacks=True, pitch=2.0, arch=False, z0=0.0):
    """A brick building whose front faces `ang`; (x, y) is the middle of its front, `top` the ridge."""
    f, soot = st.Face((x, y, 0), (math.cos(ang), math.sin(ang), 0)), rng.uniform(0.25, 0.65)
    colour, sl, h = np.array(colour) * rng.uniform(0.75, 1.2), SLATE * rng.uniform(0.75, 1.5), w / 2
    if rng.random() < 0.15 and roof != "flat":
        sl = np.array((0.16, 0.075, 0.045))                                                     # old pantiles
    run = h if roof == "cross" else d / 2
    rise = {"flat": 0.0, "saw": 2.2, "mansard": 3.4}.get(roof, run * math.tan(math.radians(rng.uniform(33, 45))))
    e, par = top - rise, 0.0
    big = dict(storey=3.4, size=(1.25, 2.0)) if w > 10 else {}
    if roof == "flat" or (roof == "gable" and rng.random() < 0.4):
        par = rng.uniform(0.4, 0.9)
    windowed(g, rng, f, -h, h, e + par, rows, colour, soot, lit, lod, pitch, arch=arch, z0=z0, **big)
    if par:
        g.box(f, [(-h, h, e + par, e + par + 0.1, -0.32, 0.07)], "stone", np.array(st.PORTLAND) * 0.55, 0.01, soot)
    for s, turn in ((-h, -90.0), (h, 90.0)):
        fs = f.sub(s, 0, -d / 2, turn)
        windowed(g, rng, fs, -d / 2, d / 2, e, min(rows, 2) if w > 10 else 0, colour * 0.9, soot, lit, min(lod, 1), 3.0, z0=z0, **big)
    windowed(g, rng, f.sub(0, 0, -d, 180.0), -h, h, e, rows, colour * 0.85, soot, lit, min(lod, 1), pitch + 0.5, z0=z0, **big)
    o, ov = 0.0 if par else 0.22, 0.25
    if roof in ("gable", "hip", "mansard"):
        zr, q = top, {"hip": min(run, h * 0.8), "mansard": 0.0}.get(roof, 0.0)
        if roof == "mansard":
            k = 1.5
            g.quads([f.P([-h, h, h, -h], [e, e, e + 2.4, e + 2.4], [0, 0, -k, -k]), f.P([h, -h, -h, h], [e, e, e + 2.4, e + 2.4], [-d, -d, -d + k, -d + k]), f.P([-h, h, h, -h], [e + 2.4, e + 2.4, zr, zr], [-k, -k, -d / 2, -d / 2]),
                     f.P([h, -h, -h, h], [e + 2.4, e + 2.4, zr, zr], [-d + k, -d + k, -d / 2, -d / 2])], "slate", sl, 0.35)
            for s in (-h, h):
                g.add(f.P([s] * 5, [e, e, e + 2.4, zr, e + 2.4], [0, -d, -d + k, -d / 2, -k]), [(0, 1, 2, 3, 4)], "brick", colour * 0.85, soot)
        else:
            drop = rise * o / run
            g.quads([f.P([-h, h, h - q, -h + q], [e - drop, e - drop, zr, zr], [o, o, -d / 2, -d / 2]), f.P([h, -h, -h + q, h - q], [e - drop, e - drop, zr, zr], [-d - o, -d - o, -d / 2, -d / 2])], "slate", sl, 0.35)
            for s, i in ((-h, 1), (h, -1)):
                g.add(f.P([s, s, s + i * q], [e, e, zr], [0, -d, -d / 2]), [(0, 1, 2)], "slate" if q else "brick", sl if q else colour * 0.85, soot)
            if lod:
                g.box(f, [(-h + q, h - q, zr - 0.05, zr + 0.09, -d / 2 - 0.1, -d / 2 + 0.1)], "stone", np.array((0.13, 0.07, 0.045)), 0.02, 0.5)
        if lod and roof != "hip" and rng.random() < 0.45:                                       # dormers
            for c in ([-h * 0.5, h * 0.5] if w > 5.5 else [0.0]):
                zb, dd = e + rise * 0.22, -d / 2 * 0.22
                if roof == "mansard":
                    zb, dd = e + 0.4, -0.25
                g.box(f, [(c - 0.6, c + 0.6, zb, zb + 1.35, dd - 1.6, dd)], "slate", sl * 0.8, 0.01, 0.4)
                g.quads([f.P([c - 0.42, c + 0.42, c + 0.42, c - 0.42], [zb + 0.2, zb + 0.2, zb + 1.2, zb + 1.2], dd + 0.01)], *(("glow", _lamp(rng) * 0.6) if rng.random() < lit * 2 else ("slate", (0.02, 0.02, 0.023))))
    elif roof == "cross":
        o = 0.2
        g.quads([f.P([-h - ov, 0, 0, -h - ov], [e - rise * ov / h, top, top, e - rise * ov / h], [o, o, -d, -d]), f.P([0, h + ov, h + ov, 0], [top, e - rise * ov / h, e - rise * ov / h, top], [o, o, -d, -d])], "slate", sl, 0.35)
        for dd in (0.0, -d):
            g.add(f.P([-h, h, 0], [e, e, top], dd), [(0, 1, 2)], "brick", colour, soot)
        if rng.random() < 0.6:
            g.quads([f.P([-0.4, 0.4, 0.4, -0.4], [e + 0.2, e + 0.2, e + 1.2, e + 1.2], 0.02)], *(("glow", _lamp(rng)) if rng.random() < lit * 2 else ("slate", (0.02, 0.02, 0.023))))
    elif roof == "saw":                                                                         # a workshop's north lights
        n = max(2, int(w / 4.0))
        b = np.linspace(-h, h, n + 1)
        for p, q in zip(b[:-1], b[1:]):
            g.quads([f.P([p, q, q, p], [e, top, top, e], [0, 0, -d, -d])], "slate", sl, 0.35)
            g.quads([f.P([q, q, q, q], [e, e, top - 0.2, top - 0.2], [0, -d, -d, 0])], *(("glow", _lamp(rng) * 0.12) if rng.random() < 0.3 else ("slate", (0.05, 0.055, 0.06))))
            g.add(f.P([p, q, q], [e, e, top], 0.0), [(0, 1, 2)], "brick", colour, soot)
    else:
        g.quads([f.P([-h, h, h, -h], e, [0, 0, -d, -d])], "slate", LEAD * 0.7, 0.4)
        if w > 8:                                                                               # tank, hoist house, skylight
            t = rng.uniform(-h * 0.5, h * 0.5)
            g.box(f, [(t - 1.4, t + 1.4, e, e + 2.6, -d * 0.6 - 1.2, -d * 0.6 + 1.2), (t + 2.0, t + 4.0, e, e + 1.5, -d * 0.3 - 0.8, -d * 0.3 + 0.8)], "brick", colour * 0.6, 0.02, 0.6)
    if stacks:
        for s in ((-h + 0.3, h - 0.3) if w > 5 and rng.random() < 0.5 else (h - 0.3,)):
            stack(g, rng, f, s, -d / 2 + rng.uniform(-0.5, 1.0), e - 0.4 if roof in ("cross", "hip") else e + rise * 0.4, top + rng.uniform(0.7, 1.7), colour, lod, int(rng.integers(3, 7)), roof != "cross")


# ------------------------------------------------------------------------------------------------ the layers of the city
R0 = (-18.0, 21.0, 122.0, 139.0)                                                                # the built street, its back yards and the church
LAYERS = [  # offset beyond R0, elevation of the roofs seen from the street, haze, level of detail, house width
    (9.0, 6.5, 0.20, 1, 5.6), (27.0, 7.1, 0.30, 1, 6.0), (52.0, 7.9, 0.44, 0, 6.4), (86.0, 8.7, 0.57, 0, 7.5), (130.0, 9.4, 0.69, 0, 9.0), (185.0, 10.0, 0.78, 0, 11.0)]


def _layer(col, k, off, theta, haze, lod, width):
    rng = np.random.default_rng(400 + k)
    x0, y0, x1, y1 = R0[0] - off, R0[1] - off, R0[2] + off, R0[3] + off
    sides = (("W", x0, (y0, y1), 0.0, 0.0), ("S", y0, (x0, x1), math.pi / 2, 0.0), ("E", x1, (y0, y1), math.pi, 1.6), ("N", y1, (x0, x1), -math.pi / 2, 1.8))
    for tag, at, (t, t1), ang, more in sides:
        g = st.Geo(k)
        while t < t1:                                                                           # one terrace, yard or works after another
            kind, n = rng.random(), int(rng.integers(3, 8))
            works = kind < 0.2
            colour = (STOCK, STOCK, RED, PLUM, GREY)[int(rng.integers(5))]
            turn, back, lift = rng.normal(0, 0.11), rng.uniform(-5, 7) * (1 + 0.25 * k), rng.normal(0, 0.45)
            roof = str(rng.choice(["saw", "flat", "cross", "gable"])) if works else str(rng.choice(["gable", "gable", "gable", "hip", "cross", "mansard"]))
            n = 1 if works else n
            for _ in range(n):
                w = rng.uniform(12, 22) if works else width * rng.uniform(0.85, 1.15)
                c, s = t + w / 2, math.sin(turn) * (n * width / 2)
                x, y = (at - math.cos(ang) * (back + s), c) if tag in "WE" else (c, at - math.sin(ang) * (back + s))
                w_, s_ = (math.degrees(math.atan2(y - v, x - u)) % 360 for u, v in ((56.6, 81.0), (70.6, 99.0)))
                if k == 1 and tag == "S" and -5 < x < 115:                                          # nothing before the viaduct
                    t += w
                    continue
                low = k > 3 and (168 < w_ < 192 or 244 < s_ < 284)                                  # under the Clock Tower the far roofs stay below the nearer ones
                # how far off it stands from where a street camera would look at it
                D = math.hypot(x - 60, y - 80) + {"W": 0, "S": 14, "E": 12, "N": 14}[tag]
                top = 1.7 + D * math.tan(math.radians(6.8 + lift if low else theta + more + (1.9 if tag == "S" and k > 1 else 0.0) + lift + rng.normal(0, 0.14) + (rng.uniform(0.1, 0.8) if works else 0)))
                house(g, rng, x, y, ang + turn, w, rng.uniform(12, 18) if works else rng.uniform(7.5, 9.5), top, colour, roof, 0.16 if lod else 0.34, lod, 4 if works else 3 if lod else 2, not works or rng.random() < 0.3,
                      rng.uniform(1.9, 2.5) if lod else 2.6, rng.random() < 0.4, z0=max(0.0, top - 16.0) if k else 0.0)
                t += w
            t += rng.uniform(2.5, 8.0) if rng.random() < 0.6 else 0.0
        put(g, col, f"Layer{k + 1}_{tag}", haze)


def _infill(col):
    """The backs, sheds and workshops inside the blocks, seen from the rooftops."""
    rng, g = np.random.default_rng(77), st.Geo(3)
    for x0, x1, rows in ((-14, 25, (101, 114, 126)), (44, 50, (101, 114)), (-12, 50, (59, 46, 34)), (86, 112, (119, 131)), (86, 112, (48, 34))):
        for y in rows:
            x = x0 + rng.uniform(0, 3)
            while x < x1 - 4:
                w = rng.uniform(4.5, 7.5) if rng.random() < 0.75 else rng.uniform(9, 13)
                w = min(w, x1 - x)
                house(g, rng, x + w / 2, y + rng.uniform(-1, 1), math.pi / 2 * (1 if rng.random() < 0.5 else -1), w, rng.uniform(6, 8.5), rng.uniform(6.5, 9.8), (STOCK, RED, PLUM, GREY)[int(rng.integers(4))],
                      str(rng.choice(["gable", "gable", "cross", "saw" if w > 8 else "hip"])), 0.2, 1, 2)
                x += w + (rng.uniform(1, 4) if rng.random() < 0.4 else 0)
    put(g, col, "Backlands", 0.05)
    g = st.Geo(4)                                                                               # the ground of the whole city
    g.quads([[(-420, -420, -0.4), (520, -420, -0.4), (520, 560, -0.4), (-420, 560, -0.4)]], "mud", (0.03, 0.027, 0.023), 0.3)
    put(g, col, "Ground", 0.3)


# ------------------------------------------------------------------------------------------------ behind and beside the church
def _tree(g, rng, height=9.0):
    """A bare London plane: each limb bends, forks and thins to twigs."""
    bark, todo = np.array((0.045, 0.04, 0.033)), [(np.zeros(3), np.array((rng.normal(0, 0.06), rng.normal(0, 0.06), 1.0)), height * 0.3, height * 0.026, 0)]
    while todo:
        p, d, L, r, lv = todo.pop()
        n = 5 if lv < 2 else 4
        pts, dirs = [p], []
        for _ in range(n - 1):
            d = core.unit(d + rng.normal(0, 0.16 if lv else 0.06, 3) + np.array((0, 0, 0.10)))
            dirs.append(d)
            pts.append(pts[-1] + d * L / (n - 1))
        rr = np.linspace(r, r * 0.62, n)
        if lv == 0:
            rr[0] *= 1.5
        g.tube(pts, rr, "timber", bark * rng.uniform(0.7, 1.3), (9, 7, 5, 4, 3, 3)[lv], 0.3)
        if lv == 5:
            continue
        for j in range(int(rng.integers(3, 5)) if lv < 3 else int(rng.integers(2, 4))):
            i = n - 1 if j < 2 else int(rng.integers(max(1, n - 3), n))
            side = core.unit(np.cross(dirs[min(i, n - 2)], rng.normal(0, 1, 3)))
            todo.append((pts[i], core.unit(dirs[min(i, n - 2)] + side * rng.uniform(0.5, 1.0)), L * rng.uniform(0.62, 0.86), max(rr[i] * rng.uniform(0.55, 0.72), 0.007), lv + 1))


def _wall(g, p0, p1, h, seed, real):
    """A yard wall with piers and a stone coping; `real` lays it brick by brick on the side facing left of p0 -> p1."""
    p0, p1 = np.array((*p0, 0.0), float), np.array((*p1, 0.0), float)
    L = float(np.linalg.norm(p1 - p0))
    f = st.Face(p0, np.cross((p1 - p0) / L, st.UP))
    if real:
        st.brick_wall(g, f, 0, L, 0, h, (), STOCK * 0.8, 0.6, None, "english", (), 1, seed)
        g.box(f, [(0, L, 0, h, -0.34, -0.02)], "mortar", STOCK * 0.5, 0.01, 0.7)
    else:
        g.box(f, [(0, L, 0, h, -0.34, 0.0)], "brick", STOCK * 0.75, 0.01, 0.6)
    n = max(2, int(L / 3.6))
    for a in np.linspace(0.25, L - 0.25, n):
        g.box(f, [(a - 0.24, a + 0.24, 0, h + 0.12, -0.42, 0.09)], "brick", STOCK * 0.8, 0.012, 0.6)
        g.box(f, [(a - 0.3, a + 0.3, h + 0.12, h + 0.24, -0.48, 0.15)], "stone", np.array(st.PORTLAND) * 0.7, 0.03, 0.6)
    e = np.linspace(0, L, max(2, int(L / 0.9)))
    g.box(f, [(p + 0.004, q - 0.004, h, h + 0.09, -0.4, 0.06) for p, q in zip(e[:-1], e[1:])], "stone", np.array(st.PORTLAND) * 0.6, 0.025, 0.65)


def _near_ring(col, spec):
    rng = np.random.default_rng(9)
    g = st.Geo(11)                                                                              # ground: churchyard mud and grass, the lane north of it
    X, Y = np.meshgrid(np.arange(81.0, 118.5, 0.75), np.arange(57.0, 101.0, 0.75), indexing="ij")
    Z = 0.02 + 0.1 * st.vn(X * 0.6, Y * 0.6, 3) + 0.05 * st.vn(X * 1.9, Y * 1.9, 4)
    g.grid(np.stack([X, Y, Z], -1), "mud", np.array((0.045, 0.047, 0.028)) * (0.6 + 0.8 * st.vn(X, Y, 8))[..., None], 0.2)
    X, Y = np.meshgrid(np.arange(76.2, 121.0, 0.4), np.linspace(101.0, 106.6, 17), indexing="ij")
    g.grid(np.stack([X, Y, 0.10 - 0.09 * st.sm(np.abs(Y - 103.8), 2.6, 1.6) + 0.03 * st.vn(X * 2.2, Y * 3, 5)], -1), "granite", np.array(st.GRANITE) * (0.55 + 0.7 * st.vn(X * 2.6, Y * 4, 6))[..., None], 0.35)
    _wall(g, (109.0, 73.5), (109.0, 62.6), 2.3, 3, True)
    _wall(g, (109.0, 100.6), (109.0, 94.5), 2.3, 4, True)
    _wall(g, (109.0, 100.6), (90.0, 100.6), 2.0, 6, False)
    _wall(g, (90.0, 100.6), (82.0, 100.6), 2.0, 7, True)
    _wall(g, (84.4, 62.8), (109.0, 62.8), 2.2, 8, False)
    for i in range(26):                                                                         # leaning headstones, some sunk
        x, y = rng.uniform(86, 107.5), rng.uniform(64.5, 72.0) if i < 17 else rng.uniform(95.5, 99.3)
        f = st.Face((x, y, -0.1), (-math.cos(rng.normal(0, 0.2)), rng.normal(0, 0.2), rng.normal(0, 0.09))).rolled(rng.normal(0, 0.07))
        w, h, t = rng.uniform(0.26, 0.36), rng.uniform(0.7, 1.35), np.linspace(0, math.pi, 9)
        o = [(-w, 0), (w, 0)] + [(w * math.cos(q), h + (w * 0.8 if i % 3 else w * 0.3) * math.sin(q)) for q in t]
        V, n = np.concatenate([f.P([p[0] for p in o], [p[1] for p in o], dd) for dd in (0.0, 0.1)]), len(o)
        g.add(V, [tuple(range(n, 2 * n))], "stone", np.array(st.PORTLAND) * 0.55, 0.6)
        g.add(V, [tuple(range(n))[::-1]], "stone", np.array(st.PORTLAND) * 0.5, 0.6)
        g.add(V, [(j, (j + 1) % n, n + (j + 1) % n, n + j) for j in range(n)], "stone", np.array(st.PORTLAND) * 0.5, 0.6)
    g.obj(col, P + "Churchyard")
    trees = []
    for s in (1, 4, 8):
        t = st.Geo(s)
        _tree(t, np.random.default_rng(s), 9.5)
        trees.append(t.mesh(f"{P}Tree{s}"))
    for i, (x, y, s) in enumerate(((88.5, 70.2, 1.0), (96.5, 66.6, 1.2), (105.5, 70.6, 1.1), (86.8, 97.6, 1.05), (99.0, 97.4, 1.2), (106.5, 65.2, 0.9), (107.0, 97.0, 0.95))):
        ob = core.link(col, f"{P}Tree_{i}", trees[i % 3])
        ob.location, ob.rotation_euler, ob.scale = (x, y, 0.02), (0, 0, i * 2.1), (s,) * 3
    # the lane beside the Ten Bells: two houses brick by brick, then the rest of the row
    x = 83.0
    for i, (w, s, c, r) in enumerate(((5.6, 3, st.PLUM, "eaves"), (6.0, 3, st.STOCK, "parapet"))):
        st.terrace_house(col, f"{P}Lane{i}", (x, 106.5, 0.12), (0, -1, 0), w, s, colour=c, heads="segment", roof=r, door_at=0.1 if i else 0.66, door_paint=(0.07, 0.035, 0.018), lit=0.45, decay=0.3, detail=1, seed=71 + i)
        x += w
    g = st.Geo(12)
    while x < 115:
        w = rng.uniform(5.0, 6.2)
        house(g, rng, x + w / 2, 106.5, -math.pi / 2, w, 8.0, rng.uniform(9.5, 12.0), (STOCK, RED, PLUM)[int(rng.integers(3))], "gable", 0.3, 2, 3, arch=True)
        x += w
    # backs of the houses beyond the churchyard wall, each with its outshot and yard
    y = 57.5
    while y < 95:
        w = rng.uniform(5.0, 6.0)
        c, top = (STOCK, STOCK, RED, PLUM, GREY)[int(rng.integers(5))], rng.uniform(10.5, 13.8)
        house(g, rng, 116.5 + rng.uniform(0, 0.8), y + w / 2, math.pi, w, 8.5, top, c, str(rng.choice(["gable", "gable", "mansard"])), 0.34, 2, 4, arch=rng.random() < 0.5)
        if rng.random() < 0.8 and not 69 < y < 95:                                              # the nave reaches x 111 in between
            h = rng.uniform(4.2, 7.0)
            house(g, rng, 112.6, y + 1.35, math.pi, 2.6, 4.2, h, c * 0.9, str(rng.choice(["cross", "gable"])), 0.35, 2, 2 if h > 5.6 else 1, False)
        g.box(st.Face((109.4 if not 72 < y < 95.5 else 112.0, y, 0), (0, -1, 0)), [(0, 3.4, 0, 1.9, -0.12, 0.12)], "brick", STOCK * 0.7, 0.01, 0.6)
        y += w
    # the warehouse closing the lane, with its loading doors, hoist beam and a counting house lit late
    house(g, rng, 118.5, 104.2, math.pi, 13.5, 15.0, 17.2, STOCK * 0.9, "flat", 0.42, 2, 4, False, 2.2, True)
    f = st.Face((118.5, 104.2, 0), (-1, 0, 0))
    for z in (1.0, 4.9, 8.3, 11.7):
        g.box(f, [(-0.9, 0.9, z, z + 2.3, 0.0, 0.07), (-1.1, 1.1, z - 0.22, z - 0.04, 0.0, 0.5)], "timber", (0.06, 0.04, 0.025), 0.02, 0.4)
    g.box(f, [(-0.14, 0.14, 15.2, 15.55, -0.5, 1.7), (-0.75, 0.75, 14.6, 16.6, 0.0, 0.25)], "timber", (0.05, 0.035, 0.022), 0.02, 0.4)
    g.tube([f.P(0, 15.2, 1.5), f.P(0.03, 11.0, 1.5), f.P(0, 8.4, 1.5)], 0.03, "iron", (0.03, 0.03, 0.03), 6)
    # the row closing the churchyard on the south
    x = 85.0
    while x < 114:
        w = rng.uniform(5.0, 6.2)
        house(g, rng, x + w / 2, 59.6 + rng.uniform(-0.6, 0.2), math.pi / 2, w, 8.0, rng.uniform(9.5, 12.5), (STOCK, RED, GREY)[int(rng.integers(3))], str(rng.choice(["gable", "mansard", "gable"])), 0.32, 2, 3)
        x += w
    put(g, col, "NearRing", 0.07)
    for i, (x, y, yaw, w) in enumerate(((87.2, 101.9, math.pi / 2, 220.0), (104.5, 101.9, math.pi / 2, 180.0))):
        LIGHTS.extend(st.gas_lamp(col, f"{P}Lamp{i}", x, y, 0.1, yaw, watts=w)[1])


# ------------------------------------------------------------------------------------------------ landmarks, each built about the origin, in metres
def _square(g, h, prof, m, c, soot=0.2):
    g.lathe(h, 0, 0, [(r * math.sqrt(2), z) for r, z in prof], m, c, sq=True, soot=soot)


def _gothic(g, f, a0, a1, z0, z1, d, n, soot=0.25, rib=0.17, proud=0.3, light=LIME):
    """A bay of blind panelling on a dark ground: n panels between ribs, each with a pointed head."""
    e = np.linspace(a0, a1, n + 1)
    g.box(f, [(p - rib, p + rib, z0, z1, d - 0.1, d + proud) for p in e], "stone", light, 0.05, soot)
    h = (e[1] - e[0]) / 2
    for p in (e[:-1] + e[1:]) / 2:
        for s in (-1, 1):
            g.add(f.P([p + s * h, p + s * h, p + s * h * 0.55, p], [z1, z1 - 1.9 * h, z1 - 0.8 * h, z1], d + proud * 0.55), [(0, 1, 2, 3)], "stone", light * 0.85, soot)


def _pinnacle(g, f, a, d, z0, z1, r, seg=8, c=LIME):
    k = z0 + (z1 - z0) * 0.45
    g.lathe(f, a, d, [(r, z0), (r, k), (r * 1.25, k + 0.1), (r * 1.2, k + 0.35), (r * 0.8, k + 0.5), (r * 0.12, z1 - 0.4), (r * 0.3, z1 - 0.25), (0.02, z1)], "stone", c, seg, 0.25)


def clock_tower():
    """The Clock Tower at Westminster, 96 m: shaft, clock stage, belfry, the two iron roofs and the lantern between them."""
    g, c = st.Geo(21), st.Face((0, 0, 0), (1, 0, 0))
    F = [c.sub(0, 0, 0, 90.0 * k) for k in range(4)]
    _square(g, c, [(5.75, 0), (5.75, 51), (6.75, 51.5), (6.75, 62.5), (5.2, 62.6), (5.2, 69.2)], "stone", LIME_DK, 0.1)
    levels = (0.0, 9.0, 17.4, 25.8, 34.2, 42.6, 50.4)
    for f in F:
        for lo, hi in zip(levels[:-1], levels[1:]):
            _gothic(g, f, -4.35, 4.35, lo + 0.5, hi - 0.5, 5.75, 7)
            g.box(f, [(-5.9, 5.9, hi - 0.5, hi + 0.05, 5.6, 6.35), (-5.9, 5.9, hi + 0.18, hi + 0.5, 5.6, 6.2)], "stone", LIME * 1.1, 0.06, 0.25)
            g.quads([f.P([a - 0.2, a + 0.2, a + 0.2, a - 0.2], [lo + 3.0, lo + 3.0, lo + 5.6, lo + 5.6], 5.82) for a in (-1.24, 0.0, 1.24)], "slate", (0.012, 0.012, 0.014))      # the stair lights
        # corbels, clock stage
        g.box(f, [(-6.9 - o, 6.9 + o, z, z + 0.45, 5.9, 6.6 + o) for o, z in ((-0.5, 50.5), (-0.2, 51.0), (0.1, 51.5))] + [(-7.1, 7.1, 62.0, 62.6, 6.4, 7.3), (-7.3, 7.3, 62.6, 63.0, 6.4, 7.55)], "stone", LIME * 1.1, 0.08, 0.2)
        _gothic(g, f, -6.1, 6.1, 60.6, 62.0, 6.75, 13, 0.2, 0.1, 0.2)
        g.box(f, [(-4.55, 4.55, 51.9, 52.35, 6.7, 7.1), (-4.55, 4.55, 60.15, 60.6, 6.7, 7.1), (-4.55, -4.1, 51.9, 60.6, 6.7, 7.1), (4.1, 4.55, 51.9, 60.6, 6.7, 7.1)], "stone", GILT * 0.8, 0.06, 0.15)
        _gothic(g, f, -6.3, -4.75, 52.0, 60.5, 6.75, 2, 0.2, 0.12, 0.25)
        _gothic(g, f, 4.75, 6.3, 52.0, 60.5, 6.75, 2, 0.2, 0.12, 0.25)
        # dial: opal glass lit from behind, iron tracery, chapter ring, hands at ten to six
        zc, t = 56.25, np.linspace(0, 2 * math.pi, 61)[:-1]
        ring = lambda r0, r1, d, m, col: g.quads(np.stack([f.P(r * np.sin(q), zc + r * np.cos(q), d) for r, q in ((r0, t), (r1, t), (r1, t + math.pi / 30), (r0, t + math.pi / 30))], 1), m, col, 0.1)
        ring(0.0, 3.42, 6.95, "glow", (1.55, 1.18, 0.66))
        ring(3.42, 3.95, 7.02, "stone", GILT * 0.5)
        iron = (0.012, 0.012, 0.014)
        for r0, r1 in ((2.28, 2.36), (3.16, 3.24), (1.0, 1.06)):
            ring(r0, r1, 6.98, "iron", iron)

        def bars(q, r0, r1, w0, w1, d, m="iron", col=iron):
            q = np.atleast_1d(np.asarray(q, float))
            s, k = np.sin(q), np.cos(q)
            g.quads(np.stack([f.P(r * s + o * w * k, zc + r * k - o * w * s, d) for r, w, o in ((r0, w0, -1), (r0, w0, 1), (r1, w1, 1), (r1, w1, -1))], 1), m, col, 0.0)
        bars(np.arange(60) * math.pi / 30, 3.16, 3.4, 0.03, 0.03, 6.985)
        bars(np.arange(24) * math.pi / 12, 0.4, 2.3, 0.018, 0.018, 6.98)
        for n, k in enumerate((4, 1, 2, 3, 3, 2, 3, 4, 5, 3, 2, 3)):                            # strokes of each Roman numeral
            bars(n * math.pi / 6 + (np.arange(k) - (k - 1) / 2) * 0.058, 2.42, 3.1, 0.05, 0.055, 6.985)
        hour, minute = math.radians(175.0), math.radians(300.0)
        bars(hour, -0.7, 2.15, 0.2, 0.09, 7.05)
        bars(minute, -1.0, 3.1, 0.14, 0.06, 7.08)
        ring(0.0, 0.3, 7.1, "iron", iron)
        # the glow round the dial
        n, rr = 48, np.array((0.0, 2.5, 5.0, 8.0, 11.0))
        q = np.linspace(0, 2 * math.pi, n + 1)
        a, b = np.meshgrid(rr, q, indexing="ij")
        g.grid(f.P(a * np.sin(b), zc + a * np.cos(b), 7.9), "glass", np.ones((5, n + 1, 3)), 1 - a / 11.0)
        # belfry: seven tall open arches a side, the dark bell chamber behind, a little light on the louvres
        e = np.linspace(-5.3, 5.3, 8)
        g.box(f, [(p - 0.24, p + 0.24, 63.0, 69.2, 5.1, 6.15) for p in e], "stone", LIME, 0.06, 0.2)
        _gothic(g, f, -5.3, 5.3, 66.6, 69.2, 5.6, 7, 0.2, 0.15, 0.4)
        g.quads([f.P([p - 0.5, p + 0.5, p + 0.5, p - 0.5], [63.4, 63.4, 67.6, 67.6], 5.25) for p in (e[:-1] + e[1:]) / 2], "glow", (0.16, 0.085, 0.03))
        g.box(f, [(-6.5, 6.5, 69.2, 69.8, 5.0, 6.6), (-6.2, 6.2, 69.8, 70.4, 5.0, 6.25)], "stone", LIME * 1.1, 0.08, 0.2)
        g.box(f, [(p - 0.18, p + 0.18, 70.4, 71.1, 5.85, 6.2) for p in np.linspace(-5.9, 5.9, 12)], "iron", GILT * 0.6, 0.04, 0.2)
        # lower roof: gilded gablets in two rows
        for z, k, w in ((71.6, 3, 0.62), (75.2, 2, 0.5)):
            half = 5.7 - (z - 70.3) * 0.335
            for p in np.linspace(-half * 0.55, half * 0.55, k):
                g.box(f, [(p - w, p + w, z, z + 1.5, half - 2.0, half + 0.12)], "iron", LEAD, 0.04, 0.1)
                g.add(f.P([p - w * 1.3, p + w * 1.3, p, p], [z + 1.5, z + 1.5, z + 2.9, z + 2.9], [half + 0.22, half + 0.22, half + 0.22, half - 2.0]), [(0, 1, 2), (1, 3, 2), (0, 2, 3)], "iron", GILT * 0.45, 0.2)
                g.quads([f.P([p - w * 0.55, p + w * 0.55, p + w * 0.55, p - w * 0.55], [z + 0.25, z + 0.25, z + 1.35, z + 1.35], half + 0.14)], "slate", (0.01, 0.01, 0.012))
        # the lantern over the belfry, the Ayrton light burning in it
        g.box(f, [(-3.2, 3.2, 79.6, 80.1, 2.0, 3.25), (-3.35, 3.35, 84.4, 84.9, 2.0, 3.4)], "iron", GILT * 0.7, 0.06, 0.15)
        g.box(f, [(p - 0.13, p + 0.13, 80.1, 84.4, 2.6, 2.95) for p in np.linspace(-2.75, 2.75, 6)], "iron", GILT * 0.5, 0.04, 0.2)
        _gothic(g, f, -2.75, 2.75, 83.0, 84.4, 2.7, 5, 0.2, 0.08, 0.25, GILT * 0.5)
        g.box(f, [(-0.4, 0.4, 87.4, 88.5, 0.9, 1.95)], "iron", GILT * 0.4, 0.04, 0.2)
        for p in (-6.0, 6.0):                                                                   # buttress turrets and their pinnacles
            g.lathe(f, p, 6.0, [(1.2, 0), (1.2, 50.4), (1.45, 51.5), (1.45, 62.2), (1.6, 62.5), (1.6, 63.0)], "stone", LIME * 0.95, 8, 0.25)
            for z in levels[1:]:
                g.lathe(f, p, 6.0, [(1.2, z - 0.5), (1.42, z - 0.4), (1.42, z + 0.1), (1.2, z + 0.2)], "stone", LIME * 1.15, 8, 0.2)
            _pinnacle(g, f, p + (0.3 if p > 0 else -0.3), 6.3, 63.0, 73.2, 0.75)
            g.tube([f.P(p / 6.0 * 5.95, 70.3, 5.95), f.P(p / 6.0 * 4.0, 75.0, 4.0), f.P(p / 6.0 * 2.75, 79.7, 2.75)], 0.16, "iron", GILT * 0.6, 6, 0.2)
            g.tube([f.P(p / 6.0 * 3.0, 85.0, 3.0), f.P(p / 6.0 * 1.45, 89.0, 1.45), f.P(p / 6.0 * 0.3, 94.2, 0.3)], 0.1, "iron", GILT * 0.6, 6, 0.2)
    _square(g, c, [(6.0, 70.2), (4.95, 72.6), (3.9, 75.6), (2.7, 79.7)], "iron", LEAD, 0.15)
    g.lathe(c, 0, 0, [(1.1, 80.2), (1.1, 83.6), (0.1, 84.2)], "glow", (1.3, 0.95, 0.5), 10)
    _square(g, c, [(3.1, 84.9), (2.35, 86.4), (1.4, 89.2), (0.28, 94.3)], "iron", LEAD, 0.15)
    g.lathe(c, 0, 0, [(0.3, 94.2), (0.55, 94.5), (0.3, 94.8), (0.12, 95.1), (0.42, 95.5), (0.42, 95.7), (0.1, 96.1), (0.06, 98.6), (0.0, 98.7)], "iron", GILT, 8, 0.1)
    g.box(c, [(-0.7, 0.7, 97.3, 97.5, -0.07, 0.07), (-0.07, 0.07, 97.3, 97.5, -0.7, 0.7)], "iron", GILT, 0.02, 0.1)
    return g


def parliament(length=150.0):
    """The river range of the Houses of Parliament, running from a = 0 to the viewer's left, with the central lantern spire."""
    g, f, rng = st.Geo(22), st.Face((0, 0, 0), (1, 0, 0)), np.random.default_rng(22)
    g.box(f, [(-length, 0, 0, 22.0, -18, 0)], "stone", LIME_DK * 1.4, 0.1, 0.2)
    bays = int(length / 5.0)
    for i in range(bays):
        a = -length + 5.0 * i
        tower = i in (int(bays * 0.28), int(bays * 0.72))
        g.box(f, [(a - 0.5, a + 0.5, 0, 23.5, 0, 1.1)], "stone", LIME, 0.08, 0.3)
        _pinnacle(g, f, a, 0.5, 23.5, 30.0 + (i % 2), 0.62, 6)
        for z in (3.0, 9.5, 16.0):
            _gothic(g, f, a + 0.7, a + 4.3, z - 0.6, z + 5.0, 0.0, 3, 0.25, 0.13, 0.25)
            on = rng.random(3) < 0.4
            e = a + 1.3 + 1.2 * np.arange(3)
            Q = np.stack([f.P(e + s * 0.45, zz, 0.05) for s, zz in ((-1, z), (1, z), (1, z + 3.7), (-1, z + 3.7))], 1)
            if on.any():
                g.quads(Q[on], "glow", _lamp(rng, int(on.sum())) * 0.8)
        g.box(f, [(a, a + 5, 21.6, 22.3, -0.2, 0.5)] + [(a + 0.6 + 1.1 * k, a + 1.2 + 1.1 * k, 22.3, 23.2, 0.0, 0.35) for k in range(4)], "stone", LIME * 1.05, 0.05, 0.25)
        if tower:
            g.box(f, [(a - 4.5, a + 4.5, 20, 33.0, -11, -1.5)], "stone", LIME * 0.75, 0.1, 0.3)
            _gothic(g, f, a - 4.0, a + 4.0, 23.5, 32.4, -1.5, 5)
            for s in (-4.4, 4.4):
                _pinnacle(g, f, a + s, -1.6, 20, 40.5, 1.0)
                _pinnacle(g, f, a + s, -10.9, 20, 40.5, 1.0)
            fr = f.sub(a, 0, -6.2)
            _square(g, fr, [(4.2, 33.0), (1.8, 39.5), (0.1, 41.0)], "slate", LEAD, 0.3)
        elif i % 3 == 1:
            g.lathe(f, a + 2.5, -9.0, [(1.0, 29.5), (1.0, 33.0), (1.3, 33.2), (0.1, 37.5)], "slate", LEAD * 1.2, 8, 0.2)
    g.quads([f.P([-length, 0, 0, -length], [22.3, 22.3, 31.0, 31.0], [-1, -1, -9, -9]), f.P([0, -length, -length, 0], [22.3, 22.3, 31.0, 31.0], [-17, -17, -9, -9])], "slate", LEAD, 0.3)
    for a in (-length, 0.0):
        g.add(f.P([a] * 3, [22.3, 22.3, 31.0], [-1, -17, -9]), [(0, 1, 2)], "stone", LIME * 0.7, 0.3)
    g.box(f, [(a, a + 0.12, 31.0, 31.9, -9.05, -8.95) for a in np.arange(-length, 0, 0.8)], "iron", LEAD * 0.6, 0.01, 0.2)
    c = f.sub(-length * 0.5, 0, -28)                                                            # the central tower
    g.lathe(c, 0, 0, [(7.5, 0), (7.5, 38), (8.0, 38.3), (8.0, 39.2), (6.2, 39.4), (6.2, 50), (6.6, 50.3), (6.6, 51), (4.8, 51.4), (1.5, 67), (0.2, 78), (0.05, 81)], "stone", LIME * 0.8, 8, 0.3)
    for k in range(8):
        h = c.sub(0, 0, 0, 45.0 * k)
        _pinnacle(g, h, 0, 7.6, 37, 48, 0.8)
        _pinnacle(g, h, 0, 6.2, 49, 57, 0.6)
        g.quads([c.sub(0, 0, 0, 45.0 * k + 22.5).P([-1.2, 1.2, 1.2, -1.2], [41, 41, 48.5, 48.5], 5.85)], "slate", (0.012, 0.012, 0.015))
    return g


def victoria_tower():
    """The great square tower at the far end: four turrets, huge traceried windows, an iron flagstaff."""
    g, c = st.Geo(23), st.Face((0, 0, 0), (1, 0, 0))
    _square(g, c, [(10.5, 0), (10.5, 80.0), (9.0, 80.2)], "stone", LIME_DK * 1.5, 0.15)
    for f in (c.sub(0, 0, 0, 90.0 * k) for k in range(4)):
        for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 72)):
            _gothic(g, f, -8.4, 8.4, lo + 0.8, hi - 0.9, 10.5, 9, 0.25, 0.22, 0.45)
            g.box(f, [(-10.4, 10.4, hi - 0.9, hi + 0.3, 10.2, 11.4)], "stone", LIME * 1.1, 0.1, 0.25)
            if lo in (40, 60):
                g.quads([f.P([a - 1.5, a + 1.5, a + 1.5, a - 1.5], [lo + 3, lo + 3, hi - 3, hi - 3], 10.62) for a in (-5.6, 0.0, 5.6)], "slate", (0.012, 0.012, 0.015))
        _gothic(g, f, -8.4, 8.4, 73.0, 79.0, 10.5, 12, 0.25, 0.16, 0.4)
        g.box(f, [(a - 0.35, a + 0.35, 79.5, 81.6, 10.2, 10.8) for a in np.linspace(-8.6, 8.6, 13)] + [(-9.0, 9.0, 79.0, 80.0, 10.2, 11.2)], "stone", LIME * 1.1, 0.06, 0.2)
        g.lathe(f, 10.2, 10.2, [(2.5, 0), (2.5, 79), (2.9, 79.5), (2.9, 80.5), (2.2, 81), (2.2, 89), (2.6, 89.3), (2.5, 90), (1.8, 91), (0.9, 95.5), (0.25, 98), (0.5, 98.6), (0.02, 101)], "stone", LIME, 8, 0.3)
    _square(g, c, [(8.0, 80.0), (3.0, 86.0), (0.5, 86.5)], "slate", LEAD, 0.3)
    g.lathe(c, 0, 0, [(0.35, 86), (0.22, 104), (0.12, 116), (0.4, 116.3), (0.02, 117)], "iron", LEAD, 6, 0.2)
    return g


def st_pauls():
    """The dome of St Paul's with its colonnade, stone lantern and the two west towers."""
    g, c = st.Geo(24), st.Face((0, 0, 0), (1, 0, 0))
    P0 = np.array(st.PORTLAND) * 0.8
    g.box(c, [(-19, 19, 0, 33, -38, 38), (-38, 38, 0, 33, -19, 19)], "stone", P0 * 0.8, 0.2, 0.45)
    g.lathe(c, 0, 0, [(22, 33), (22, 41), (21, 41.2), (17.3, 41.4), (17.3, 55), (20.6, 55), (21.2, 56), (21.2, 58.3), (19.5, 58.3), (17.2, 58.5), (17.2, 65.5), (18.0, 66), (18.0, 67.4), (16.6, 67.6)], "stone", P0, 48, 0.4)
    t = np.linspace(0, 1, 13)
    g.lathe(c, 0, 0, [(16.5 * math.cos(q * 1.37), 67.6 + 18.2 * math.sin(q * 1.37)) for q in t], "slate", LEAD * 1.5, 48, 0.2)
    g.lathe(c, 0, 0, [(4.1, 85.0), (4.3, 86.4), (3.2, 86.6), (3.0, 93), (3.6, 93.4), (3.3, 94.2), (2.0, 94.6), (1.9, 97.5), (2.2, 98), (0.7, 101), (0.5, 103), (1.1, 104), (1.1, 105), (0.2, 106), (0.12, 111), (0.02, 111.1)], "stone", P0, 16, 0.3)
    g.box(c, [(-1.4, 1.4, 108.6, 109.0, -0.15, 0.15)], "iron", GILT, 0.02, 0.1)
    for k in range(32):
        a = 2 * math.pi * k / 32
        g.lathe(c, 20.0 * math.cos(a), 20.0 * math.sin(a), [(0.85, 41.2), (0.72, 53.6), (1.05, 54.2), (1.05, 55.1)], "stone", P0 * 1.15, 6, 0.3)
        h = c.sub(0, 0, 0, 360.0 * k / 32)
        g.box(h, [(-0.16, 0.16, 67.5, 68.5, 16.2, 16.9), (-0.9, 0.9, 60, 64, 17.0, 17.25)], "slate", LEAD * 0.5, 0.02, 0.3)
        q = np.linspace(0, 1.3, 9)
        g.tube(h.P(np.zeros(9), 67.6 + 18.3 * np.sin(q), 16.6 * np.cos(q)), 0.2, "slate", LEAD * 1.1, 4, 0.2)
        if k % 2:
            g.quads([h.P([-1.1, 1.1, 1.1, -1.1], [43, 43, 51.5, 51.5], 17.5)], "slate", (0.015, 0.015, 0.018))
    for s in (-1, 1):
        g.lathe(c, s * 22, 44, [(6.5, 0), (6.5, 41), (7.0, 41.3), (7.0, 42.4), (4.8, 42.6), (4.8, 52), (5.6, 52.4), (5.6, 53.4), (3.9, 53.8), (3.6, 58), (2.4, 60.5), (2.0, 63), (0.7, 65), (0.2, 67), (0.02, 68)], "stone", P0, 12, 0.35)
    return g


def steeple(kind):
    """Parish spires: 0 a tall ribbed needle, 1 a Wren tower in stages, 2 a Gothic tower with pinnacles."""
    g, c = st.Geo(30 + kind), st.Face((0, 0, 0), (1, 0, 0))
    S = np.array(st.PORTLAND) * (0.62, 0.75, 0.5)[kind]
    H = (26, 24, 30)[kind]
    _square(g, c, [(3.6, 0), (3.6, H), (4.0, H + 0.3), (4.0, H + 1.0), (3.4, H + 1.1)], "stone", S, 0.4)
    for f in (c.sub(0, 0, 0, 90.0 * k) for k in range(4)):
        g.quads([f.P([-1.1, 1.1, 1.1, 0.0], [H - 8, H - 8, H - 3.4, H - 2.2], 3.65), f.P([-1.1, 0.0, 0.0, -1.1], [H - 3.4, H - 2.2, H - 2.2, H - 8], 3.65)], "slate", (0.012, 0.012, 0.015))
        g.box(f, [(-3.9, 3.9, z, z + 0.5, 3.3, 3.9) for z in (H - 9.6, H - 18)], "stone", S * 1.1, 0.05, 0.35)
        if kind != 1:
            _pinnacle(g, f, 3.4, 3.4, H, H + (6.5 if kind else 4.5), 0.6, 6, S)
    if kind == 1:
        g.lathe(c, 0, 0, [(2.9, H + 1), (2.9, H + 7), (3.5, H + 7.3), (3.5, H + 8), (2.2, H + 8.2), (2.2, H + 13), (2.7, H + 13.3), (2.7, H + 13.9), (1.5, H + 14.2), (1.5, H + 17.6), (1.8, H + 18), (1.1, H + 18.4), (0.25, H + 28), (0.45, H + 28.5), (0.02, H + 30.5)], "stone", S, 12, 0.35)
        for k in range(8):
            h = c.sub(0, 0, 0, 45.0 * k)
            g.lathe(h, 0, 3.15, [(0.3, H + 1), (0.26, H + 7.2)], "stone", S * 1.2, 6, 0.3)
            g.quads([h.P([-0.5, 0.5, 0.5, -0.5], [H + 9, H + 9, H + 12.4, H + 12.4], 2.2)], "slate", (0.012, 0.012, 0.015))
    else:
        L = 34 if kind == 0 else 24
        g.lathe(c, 0, 0, [(3.5, H + 1), (2.9, H + 4), (0.2, H + L), (0.35, H + L + 0.5), (0.02, H + L + 3)], "stone", S * 0.85, 8, 0.45)
        for k in range(4):
            h = c.sub(0, 0, 0, 90.0 * k + 45)
            g.box(h, [(-0.55, 0.55, H + 8, H + 10.4, 1.4, 2.6)], "stone", S, 0.05, 0.4)
            g.add(h.P([-0.75, 0.75, 0], [H + 10.4, H + 10.4, H + 12], [2.65] * 3), [(0, 1, 2)], "stone", S, 0.4)
    return g


def stackshaft(kind):
    """Works chimneys, 40 m: round with an oversailing cap, or square and panelled."""
    g, c = st.Geo(40 + kind), st.Face((0, 0, 0), (1, 0, 0))
    b = (STOCK, RED, PLUM)[kind] * 0.8
    if kind == 1:
        _square(g, c, [(2.0, 0), (1.9, 9), (2.2, 9.2), (2.2, 9.9), (1.5, 10.2), (1.1, 36.5), (1.7, 37.2), (1.8, 38.6), (1.4, 39), (1.3, 40), (0.95, 40), (0.95, 38)], "brick", b, 0.4)
    else:
        g.lathe(c, 0, 0, [(2.3, 0), (2.2, 8), (2.45, 8.2), (2.45, 8.8), (1.75, 9.2), (1.12, 35.6), (1.5, 36.2), (1.75, 37.3), (1.75, 38.2), (1.4, 38.6), (1.32, 40), (1.0, 40), (1.0, 38)], "brick", b, 16 if kind else 8, 0.45)
    for z in (15, 21, 27, 33):
        r = 1.75 - (z - 9.2) * 0.0239
        g.lathe(c, 0, 0, [(r, z), (r + 0.07, z + 0.02), (r + 0.07, z + 0.16), (r, z + 0.18)], "iron", (0.03, 0.028, 0.026), 16, 0.2, sq=kind == 1)
    return g


def gasholder():
    """Two lifts of riveted iron inside a guide frame of twenty columns."""
    g, c, n, R = st.Geo(45), st.Face((0, 0, 0), (1, 0, 0)), 20, 21.0
    iron = np.array((0.05, 0.048, 0.045))
    g.lathe(c, 0, 0, [(19.2, 0), (19.2, 13.0), (19.5, 13.1), (19.5, 13.5), (18.6, 13.6), (18.6, 22.5), (18.2, 23.0), (12, 24.6), (5, 25.4), (0.1, 25.6)], "iron", iron * 1.5, 48, 0.3)
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        p, q = (np.array((R * math.cos(a), R * math.sin(a), 0.0)) for a in (a0, a1))
        g.lathe(c, *(p[:2] @ np.stack([c.A[:2], c.N[:2]], 1)), [(0.62, 0), (0.5, 1), (0.42, 15), (0.6, 15.2), (0.6, 15.6), (0.4, 15.8), (0.34, 31), (0.6, 31.3), (0.6, 32.2), (0.25, 32.6), (0.3, 33.4), (0.02, 34)], "iron", iron, 8, 0.2)
        for z in (14.6, 15.9, 30.2, 31.6):
            g.tube([p + (0, 0, z), q + (0, 0, z)], 0.13, "iron", iron, 4, 0.2)
        for z in (14.6, 30.2):
            m = 5
            for j in range(m):
                u, v = p + (q - p) * j / m, p + (q - p) * (j + 1) / m
                g.tube([u + (0, 0, z + (1.35 if j % 2 else 0)), v + (0, 0, z + (0 if j % 2 else 1.35))], 0.06, "iron", iron, 3, 0.2)
    return g


def viaduct(length, top):
    """The Blackwall Railway on its brick arches, a train of lit carriages standing at a signal."""
    g, f = st.Geo(46), st.Face((0, 0, 0), (0, 1, 0))
    pitch, half, b = 9.2, 3.75, STOCK * 0.75
    n, spring, t = int(length / pitch), top - 1.6 - 3.75, np.linspace(0, math.pi, 15)
    for i in range(n):                                                                          # open arches: the smog shows through them
        c = -length / 2 + pitch * (i + 0.5)
        ax, az = c - half * np.cos(t), spring + half * np.sin(t)
        x = np.concatenate([[c - pitch / 2], ax, [c + pitch / 2]])
        for d in (0.0, -8.5):
            g.quads(np.stack([f.P(ax[:-1], az[:-1], d), f.P(ax[1:], az[1:], d), f.P(ax[1:], top - 1.3, d), f.P(ax[:-1], top - 1.3, d)], 1), "brick", b, 0.5)
            g.quads([f.P([x[0], x[1], x[1], x[0]], [0, 0, top - 1.3, top - 1.3], d), f.P([x[-2], x[-1], x[-1], x[-2]], [0, 0, top - 1.3, top - 1.3], d)], "brick", b, 0.5)
        ex, ez = np.concatenate([[ax[0]], ax, [ax[-1]]]), np.concatenate([[0], az, [0]])
        g.quads(np.stack([f.P(ex[:-1], ez[:-1], 0.0), f.P(ex[1:], ez[1:], 0.0), f.P(ex[1:], ez[1:], -8.5), f.P(ex[:-1], ez[:-1], -8.5)], 1), "brick", b * 0.6, 0.7)
        g.box(f, [(c - pitch / 2 - 0.5, c - pitch / 2 + 0.5, 0, top + 0.3, 0.0, 0.45)], "brick", b, 0.03, 0.5)
    g.box(f, [(-length / 2, length / 2, top - 1.35, top - 1.1, -8.8, 0.3), (-length / 2, length / 2, top - 1.1, top, -0.4, 0.0), (-length / 2, length / 2, top, top + 0.16, -0.5, 0.12), (-length / 2, length / 2, top - 1.1, top, -8.5, -8.1)], "brick", b * 0.9, 0.03, 0.55)
    for i in range(5):
        a, z = -46.0 + 8.6 * i, top - 1.0
        g.box(f, [(a, a + 8.2, z + 0.6, z + 3.0, -4.6, -2.0)], "paint", (0.05, 0.025, 0.018), 0.08, 0.4)
        g.extrude(f, [(-4.7, z + 3.0), (-1.9, z + 3.0), (-2.4, z + 3.3), (-4.2, z + 3.3)], a, a + 8.2, "slate", LEAD, 0.4)
        g.quads([f.P([a + q, a + q + 0.75, a + q + 0.75, a + q], [z + 1.85, z + 1.85, z + 2.5, z + 2.5], -1.97) for q in (0.5, 1.6, 3.2, 4.3, 5.9, 7.0)], "glow", (0.5, 0.28, 0.12))
    for a in (-30.0, 52.0):
        g.tube([f.P(a, top - 1, -1.0), f.P(a, top + 7, -1.0)], 0.14, "timber", (0.05, 0.04, 0.03), 6, 0.3)
        g.box(f, [(a - 1.9, a, top + 5.6, top + 6.0, -0.95, -0.88)], "paint", (0.25, 0.04, 0.02), 0.01, 0.4)
    return g


def plume(seed, length=90.0, rise=16.0, r1=9.0, thick=0.75, dark=0.5):
    """Smoke leaning over and drifting down the wind: one closed, swelling tube."""
    g, n, m, s = st.Geo(seed), 46, 28, seed * 7.3
    u = np.linspace(0, 1, n)
    c = WIND[None] * (length * u ** 1.35)[:, None] + np.array((0, 0, 1.0))[None] * (rise * (1 - np.exp(-3.2 * u)))[:, None]
    c[:, 1] += 3.0 * (st.vn(u * 4, s, 2) - 0.5) * u * 4
    c[:, 2] += 3.0 * (st.vn(u * 5, s + 9, 3) - 0.5) * u * 2
    T = np.gradient(c, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    X = np.cross(T, (0.2, -0.9, 0.1))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Y = np.cross(T, X)
    th = np.linspace(0, 2 * math.pi, m + 1)
    U, TH = np.meshgrid(u, th, indexing="ij")
    r = (0.9 + (r1 - 0.9) * U ** 0.75) * (0.68 + 0.64 * st.vn(U * 13 + s, 2.2 * np.sin(TH) + 5 + s, seed)) * (1 + 0.25 * (st.vn(U * 30, 3 * np.cos(TH) + 5, seed + 1) - 0.5))
    V = c[:, None] + r[..., None] * (np.cos(TH)[..., None] * X[:, None] + np.sin(TH)[..., None] * Y[:, None])
    g.grid(V, "cloth", np.full((n, m + 1, 3), dark) + 0.28 * U[..., None], thick * st.sm(U, 0.0, 0.02) * (1 - U) ** 1.15)
    return g


# ------------------------------------------------------------------------------------------------ placing
def _at(cam, px, D, lens=None):
    """Where a thing must stand, D metres from a spec camera, to appear at column px of its 1920 wide frame. -> x, y, yaw facing the camera."""
    (x, y, z), (lx, ly, lz), mm = SP.CAMERAS[cam]
    a = math.atan2(ly - y, lx - x) - math.atan((px - 960) / (mm / 36 * 1920))
    return x + D * math.cos(a), y + D * math.sin(a), a + math.pi


def _westminster(col, tag, cam, clock, body, vict, dome, me):
    """One setting of the landmark group; each entry (px, distance, elevation of its top in degrees, haze)."""
    z = SP.CAMERAS[cam][0][2]
    for name, height, spot in (("ClockTower", 96.0, clock), ("Parliament", 31.5, body), ("VictoriaTower", 101.0, vict), ("StPauls", 111.0, dome)):
        if spot:
            px, D, el, haze, s, turn = spot
            x, y, yaw = _at(cam, px, D)
            put(None, col, f"{tag}_{name}", haze, (x, y, z + D * math.tan(math.radians(el)) - height * s), yaw + math.radians(turn), s, me[name], z + D * math.tan(math.radians(10.8)))


def build(col, spec):
    LIGHTS.clear()
    POTS.clear()
    _near_ring(col, spec)
    _infill(col)
    pots = POTS[3::7]
    for k, L in enumerate(LAYERS):
        _layer(col, k, *L)
    me = {}
    for name, fn in (("ClockTower", clock_tower), ("Parliament", parliament), ("VictoriaTower", victoria_tower), ("StPauls", st_pauls)):
        g = fn()
        ob = put(g, col, "tmp", 0.5)
        me[name] = ob.data
        me[name].name = P + name
        bpy.data.objects.remove(ob)
    # px, distance, elevation of the top, haze, scale, turn
    _westminster(col, "West", "Dorset", (1012, 262.0, 19.4, 0.27, 0.96, 9.0), (985, 300.0, 11.2, 0.64, 0.9, 14.0), (893, 330.0, 14.6, 0.62, 0.62, 12.0), (640, 215.0, 14.5, 0.62, 0.5, 0.0), me)
    _westminster(col, "South", "HighStreet", (668, 262.0, 19.0, 0.29, 0.96, -10.0), (645, 300.0, 11.4, 0.64, 0.9, -8.0), (392, 345.0, 14.4, 0.66, 0.62, -6.0), (812, 225.0, 14.2, 0.60, 0.5, 0.0), me)
    things = {f"Steeple{k}": steeple(k) for k in range(3)} | {f"Shaft{k}": stackshaft(k) for k in range(3)} | {"Gasholder": gasholder()} | {f"Smoke{k}": plume(k + 1, *q) for k, q in enumerate(((95, 15, 9.5), (70, 20, 7.5), (120, 12, 12.0)))}
    things["Hearth"] = plume(9, 13.0, 9.0, 1.3, 0.26, 0.22)
    for k, g in things.items():
        ob = put(g, col, "tmp", 0.5)
        me[k] = ob.data
        me[k].name = P + k
        bpy.data.objects.remove(ob)
    tall = {"Steeple0": 63.0, "Steeple1": 54.5, "Steeple2": 57.0, "Shaft0": 40.0, "Shaft1": 40.0, "Shaft2": 40.0, "Gasholder": 34.0}
    spots = [  # what, camera, px, distance, elevation of its top, haze, scale, smoke
        ("Gasholder", "Commercial", 690, 175.0, 14.2, 0.50, 0.9, None), ("Shaft0", "Commercial", 868, 150.0, 19.5, 0.36, 1.0, 0), ("Steeple1", "Commercial", 610, 235.0, 16.5, 0.62, 0.9, None),
        ("Shaft1", "Commercial", 800, 225.0, 15.6, 0.58, 0.9, 1), ("Shaft2", "Commercial", 1075, 190.0, 19.0, 0.45, 1.0, 2), ("Shaft2", "DorsetEast", 762, 190.0, 20.5, 0.42, 1.0, 1), ("Steeple0", "DorsetEast", 1226, 210.0, 17.5, 0.55, 0.9, None),
        ("Shaft0", "DorsetEast", 1330, 165.0, 19.5, 0.36, 1.0, 0), ("Shaft0", "HighStreet", 352, 150.0, 15.5, 0.34, 1.0, 0), ("Shaft1", "HighStreet", 528, 205.0, 12.8, 0.50, 0.8, 1), ("Steeple2", "HighStreet", 462, 240.0, 13.6, 0.62, 0.75, None),
        ("Shaft2", "Dorset", 1088, 165.0, 13.6, 0.40, 0.8, 1), ("Steeple1", "Dorset", 846, 200.0, 13.0, 0.55, 0.75, None)]
    n = 0
    for what, cam, px, D, el, haze, s, smoke in spots:
        x, y, yaw = _at(cam, px, D)
        z = SP.CAMERAS[cam][0][2] + D * math.tan(math.radians(el))
        n += 1
        put(None, col, f"{what}_{n}", haze, (x, y, z - tall[what] * s), yaw + 0.5, s, me[what])
        if smoke is not None:
            put(None, col, f"Smoke_{n}", haze, (x, y, z - 0.4), 0.0, 1.0, me[f"Smoke{smoke}"])
    rng = np.random.default_rng(90)                                                             # the rest, all round, for any other camera
    for i in range(16):
        a, D = 2 * math.pi * (i + rng.uniform(0.2, 0.8)) / 16, rng.uniform(150, 290)
        what = str(rng.choice(["Shaft0", "Shaft1", "Shaft2", "Steeple0", "Steeple1", "Steeple2", "Shaft0"]))
        deg = math.degrees(a) % 360
        if 165 < deg < 195 or 245 < deg < 285:                                                  # keep clear of Westminster
            continue
        z, haze = 1.7 + D * math.tan(math.radians(rng.uniform(11.5, 15))), 0.15 + D / 480
        x, y = 62 + D * math.cos(a), 80 + D * math.sin(a)
        put(None, col, f"{what}_r{i}", haze, (x, y, z - tall[what]), a, 1.0, me[what])
        if what.startswith("Shaft") and rng.random() < 0.75:
            put(None, col, f"Smoke_r{i}", haze, (x, y, z - 0.4), 0.0, 1.0, me[f"Smoke{int(rng.integers(3))}"])
    put(viaduct(340.0, 21.5), col, "Viaduct", 0.22, (52.0, -15.0, 0.0), math.radians(-3.0))
    for i, p in enumerate(pots):                                                                # a hearth smoking here and there
        put(None, col, f"Hearth_{i}", 0.2, tuple(p), 0.15 * (i % 5 - 2), 0.6 + 0.12 * (i % 6), me["Hearth"])
