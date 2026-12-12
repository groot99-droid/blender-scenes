"""Shared building blocks for the exterior sets (Whitechapel 1888, Frankenstein's castle).

Everything is made in code: meshes from boxes, prisms and rings, and materials from procedural textures laid out by
the surface's own position, so a wall of any size or direction gets bricks the right size with no texture files.
Ground materials read one shared WET value (see conditions.py) and turn dark and glossy as it rises.
"""
import math
import random

import bmesh
import bpy
from mathutils import Vector

M = {}


# ---------------------------------------------------------------- node helpers ----------------------------------------
def _group(name, build):
    g = bpy.data.node_groups.get(name)
    if g is None:
        g = bpy.data.node_groups.new(name, "ShaderNodeTree")
        build(g)
    return g


def wall_coords():
    """A vector that runs along a surface whichever way it faces: (along, up, 0) on walls, (x, y, 0) on floors."""
    def build(g):
        g.interface.new_socket("UV", in_out="OUTPUT", socket_type="NodeSocketVector")
        N = g.nodes.new
        out, geo = N("NodeGroupOutput"), N("ShaderNodeNewGeometry")
        pos, nor = N("ShaderNodeSeparateXYZ"), N("ShaderNodeSeparateXYZ")
        g.links.new(geo.outputs["Position"], pos.inputs[0])
        g.links.new(geo.outputs["True Normal"], nor.inputs[0])
        ax, az = N("ShaderNodeMath"), N("ShaderNodeMath")
        ax.operation = az.operation = "ABSOLUTE"
        g.links.new(nor.outputs["X"], ax.inputs[0])
        g.links.new(nor.outputs["Z"], az.inputs[0])
        facing_x, flat = N("ShaderNodeMath"), N("ShaderNodeMath")
        facing_x.operation = flat.operation = "GREATER_THAN"
        facing_x.inputs[1].default_value, flat.inputs[1].default_value = 0.7, 0.7
        g.links.new(ax.outputs[0], facing_x.inputs[0])
        g.links.new(az.outputs[0], flat.inputs[0])
        along, up = N("ShaderNodeMix"), N("ShaderNodeMix")
        g.links.new(facing_x.outputs[0], along.inputs["Factor"])
        g.links.new(pos.outputs["X"], along.inputs["A"])
        g.links.new(pos.outputs["Y"], along.inputs["B"])
        g.links.new(flat.outputs[0], up.inputs["Factor"])
        g.links.new(pos.outputs["Z"], up.inputs["A"])
        g.links.new(pos.outputs["Y"], up.inputs["B"])
        along2 = N("ShaderNodeMix")
        g.links.new(flat.outputs[0], along2.inputs["Factor"])
        g.links.new(along.outputs["Result"], along2.inputs["A"])
        g.links.new(pos.outputs["X"], along2.inputs["B"])
        comb = N("ShaderNodeCombineXYZ")
        g.links.new(along2.outputs["Result"], comb.inputs["X"])
        g.links.new(up.outputs["Result"], comb.inputs["Y"])
        g.links.new(comb.outputs[0], out.inputs["UV"])
    return _group("KIT_WallCoords", build)


def conditions_group():
    """One shared set of weather values every material can read. conditions.py sets them."""
    def build(g):
        for n in ("Wet", "Snow", "Lamps"):
            g.interface.new_socket(n, in_out="OUTPUT", socket_type="NodeSocketFloat")
        out = g.nodes.new("NodeGroupOutput")
        for n in ("Wet", "Snow", "Lamps"):
            v = g.nodes.new("ShaderNodeValue")
            v.name = v.label = n
            v.outputs[0].default_value = 1.0 if n == "Lamps" else 0.0
            g.links.new(v.outputs[0], out.inputs[n])
    return _group("KIT_Conditions", build)


def material(name, build):
    if name in M:
        return M[name]
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    uv = nt.nodes.new("ShaderNodeGroup")
    uv.node_tree = wall_coords()
    build(nt, bsdf, uv.outputs["UV"])
    M[name] = m
    return m


def _noise(nt, coords, scale, detail=6.0, rough=0.6):
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
    nt.links.new(coords, n.inputs["Vector"])
    return n


def _ramp(nt, fac, stops):
    r = nt.nodes.new("ShaderNodeValToRGB")
    el = r.color_ramp.elements
    el[0].position, el[0].color = stops[0][0], (*stops[0][1], 1)
    el[1].position, el[1].color = stops[-1][0], (*stops[-1][1], 1)
    for pos, col in stops[1:-1]:
        e = el.new(pos)
        e.color = (*col, 1)
    nt.links.new(fac, r.inputs["Fac"])
    return r


def _bump(nt, bsdf, height, strength=0.4, distance=0.02):
    b = nt.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = strength, distance
    nt.links.new(height, b.inputs["Height"])
    nt.links.new(b.outputs["Normal"], bsdf.inputs["Normal"])
    return b


def _wet(nt, bsdf, colour, rough, puddle_coords=None):
    """Rain: the surface darkens and goes glossy, in patches (puddles) first and everywhere when soaked."""
    cg = nt.nodes.new("ShaderNodeGroup")
    cg.node_tree = conditions_group()
    amount = cg.outputs["Wet"]
    if puddle_coords is not None:
        pn = _noise(nt, puddle_coords, 0.35, 3.0, 0.5)
        thr = nt.nodes.new("ShaderNodeMapRange")                     # more of the surface floods as Wet rises
        nt.links.new(pn.outputs["Fac"], thr.inputs["Value"])
        sub = nt.nodes.new("ShaderNodeMath")
        sub.operation = "SUBTRACT"
        sub.inputs[0].default_value = 0.95
        nt.links.new(cg.outputs["Wet"], sub.inputs[1])
        nt.links.new(sub.outputs[0], thr.inputs["From Min"])
        thr.inputs["From Max"].default_value = 1.0
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        nt.links.new(thr.outputs["Result"], mul.inputs[0])
        nt.links.new(cg.outputs["Wet"], mul.inputs[1])
        amount = mul.outputs[0]
    dark = nt.nodes.new("ShaderNodeMix")
    dark.data_type = "RGBA"
    dark.blend_type = "MULTIPLY"
    dark.inputs["B"].default_value = (0.45, 0.45, 0.48, 1)
    nt.links.new(cg.outputs["Wet"], dark.inputs["Factor"])
    nt.links.new(colour, dark.inputs["A"])
    nt.links.new(dark.outputs["Result"], bsdf.inputs["Base Color"])
    r = nt.nodes.new("ShaderNodeMix")
    nt.links.new(amount, r.inputs["Factor"])
    nt.links.new(rough, r.inputs["A"])
    r.inputs["B"].default_value = 0.04
    nt.links.new(r.outputs["Result"], bsdf.inputs["Roughness"])


def _value(nt, v):
    n = nt.nodes.new("ShaderNodeValue")
    n.outputs[0].default_value = v
    return n.outputs[0]


# ---------------------------------------------------------------- materials -----------------------------------------
def brick(name="MAT_brick_stock", a=(0.19, 0.13, 0.09), b=(0.11, 0.075, 0.055), mortar=(0.07, 0.065, 0.06), soot=0.55):
    got = _auto(name, "red_brick_sooty" if a[0] > 1.7 * a[1] else "glazed_brick_white" if min(a) > 0.4 else "london_stock_brick", 2.0, tuple((x + y) / 2 for x, y in zip(a, b)), bump=0.8)
    if got:
        return got
    def build(nt, bsdf, uv):
        t = nt.nodes.new("ShaderNodeTexBrick")
        t.inputs["Color1"].default_value, t.inputs["Color2"].default_value, t.inputs["Mortar"].default_value = (*a, 1), (*b, 1), (*mortar, 1)
        t.inputs["Scale"].default_value = 1.0
        t.inputs["Brick Width"].default_value, t.inputs["Row Height"].default_value, t.inputs["Mortar Size"].default_value = 0.225, 0.075, 0.008
        nt.links.new(uv, t.inputs["Vector"])
        grime = _noise(nt, uv, 0.5, 5.0)
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        g2 = _ramp(nt, grime.outputs["Fac"], [(0.3, (1 - soot,) * 3), (0.75, (1, 1, 1))])
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(t.outputs["Color"], mix.inputs["A"])
        nt.links.new(g2.outputs["Color"], mix.inputs["B"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.9
        _bump(nt, bsdf, t.outputs["Fac"], -0.5, 0.01)
    return material(name, build)


def stone(name="MAT_stone_block", a=(0.2, 0.19, 0.17), b=(0.11, 0.105, 0.1), w=0.7, h=0.35, moss=0.0):
    got = _auto(name, "castle_rubble" if w < 0.4 else "castle_ashlar", 3.0, tuple((x + y) / 2 for x, y in zip(a, b)), bump=0.8)
    if got:
        return got
    def build(nt, bsdf, uv):
        t = nt.nodes.new("ShaderNodeTexBrick")
        t.inputs["Color1"].default_value, t.inputs["Color2"].default_value, t.inputs["Mortar"].default_value = (*a, 1), (*b, 1), (0.05, 0.05, 0.05, 1)
        t.inputs["Scale"].default_value = 1.0
        t.inputs["Brick Width"].default_value, t.inputs["Row Height"].default_value, t.inputs["Mortar Size"].default_value = w, h, 0.02
        nt.links.new(uv, t.inputs["Vector"])
        n = _noise(nt, uv, 3.0, 8.0, 0.7)
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        g = _ramp(nt, n.outputs["Fac"], [(0.25, (0.45, 0.45, 0.45)), (0.8, (1.1, 1.08, 1.0))])
        nt.links.new(t.outputs["Color"], mix.inputs["A"])
        nt.links.new(g.outputs["Color"], mix.inputs["B"])
        col = mix.outputs["Result"]
        if moss:
            mn = _noise(nt, uv, 0.8, 4.0)
            mm = nt.nodes.new("ShaderNodeMix")
            mm.data_type = "RGBA"
            mk = _ramp(nt, mn.outputs["Fac"], [(0.55, (0, 0, 0)), (0.7, (moss,) * 3)])
            nt.links.new(mk.outputs["Color"], mm.inputs["Factor"])
            nt.links.new(col, mm.inputs["A"])
            mm.inputs["B"].default_value = (0.06, 0.09, 0.04, 1)
            col = mm.outputs["Result"]
        nt.links.new(col, bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.92
        add = nt.nodes.new("ShaderNodeMath")
        nt.links.new(t.outputs["Fac"], add.inputs[0])
        add.operation = "SUBTRACT"
        nt.links.new(n.outputs["Fac"], add.inputs[1])
        _bump(nt, bsdf, add.outputs[0], -0.6, 0.03)
    return material(name, build)


def cobble(name="MAT_cobble", size=0.11, colour=(0.105, 0.1, 0.095)):
    got = _auto(name, "granite_setts", 2.5, colour, wet=True, bump=1.0, rough_map=False)
    if got:
        return got
    def build(nt, bsdf, uv):
        v = nt.nodes.new("ShaderNodeTexVoronoi")
        v.feature = "DISTANCE_TO_EDGE"
        v.inputs["Scale"].default_value = 1 / size
        nt.links.new(uv, v.inputs["Vector"])
        cells = nt.nodes.new("ShaderNodeTexVoronoi")
        cells.inputs["Scale"].default_value = 1 / size
        nt.links.new(uv, cells.inputs["Vector"])
        tone = _ramp(nt, cells.outputs["Color"], [(0.0, tuple(c * 0.55 for c in colour)), (1.0, tuple(c * 1.5 for c in colour))])
        gap = _ramp(nt, v.outputs["Distance"], [(0.0, (0.15, 0.15, 0.15)), (0.12, (1, 1, 1))])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(tone.outputs["Color"], mix.inputs["A"])
        nt.links.new(gap.outputs["Color"], mix.inputs["B"])
        dome = _ramp(nt, v.outputs["Distance"], [(0.0, (0, 0, 0)), (0.35, (1, 1, 1))])
        _bump(nt, bsdf, dome.outputs["Color"], 0.8, 0.03)
        _wet(nt, bsdf, mix.outputs["Result"], _value(nt, 0.75), uv)
    return material(name, build)


def flags(name="MAT_flagstone", size=0.6, colour=(0.16, 0.155, 0.145)):
    got = _auto(name, "york_flagstones", 3.0, colour, wet=True, bump=0.7, rough_map=False)
    if got:
        return got
    def build(nt, bsdf, uv):
        t = nt.nodes.new("ShaderNodeTexBrick")
        t.inputs["Color1"].default_value = (*colour, 1)
        t.inputs["Color2"].default_value = (*[c * 0.7 for c in colour], 1)
        t.inputs["Mortar"].default_value = (0.04, 0.04, 0.04, 1)
        t.inputs["Scale"].default_value = 1.0
        t.inputs["Brick Width"].default_value, t.inputs["Row Height"].default_value, t.inputs["Mortar Size"].default_value = size * 1.4, size, 0.012
        nt.links.new(uv, t.inputs["Vector"])
        _bump(nt, bsdf, t.outputs["Fac"], -0.4, 0.01)
        _wet(nt, bsdf, t.outputs["Color"], _value(nt, 0.8), uv)
    return material(name, build)


def slate(name="MAT_slate", colour=(0.055, 0.06, 0.07)):
    got = _auto(name, "slate_roof", 3.0, colour, wet=True, bump=0.8)
    if got:
        return got
    def build(nt, bsdf, uv):
        t = nt.nodes.new("ShaderNodeTexBrick")
        t.inputs["Color1"].default_value = (*colour, 1)
        t.inputs["Color2"].default_value = (*[c * 1.5 for c in colour], 1)
        t.inputs["Mortar"].default_value = (0.015, 0.015, 0.02, 1)
        t.inputs["Scale"].default_value = 1.0
        t.inputs["Brick Width"].default_value, t.inputs["Row Height"].default_value, t.inputs["Mortar Size"].default_value = 0.3, 0.22, 0.006
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        nt.links.new(geo.outputs["Position"], t.inputs["Vector"])
        _bump(nt, bsdf, t.outputs["Fac"], -0.5, 0.01)
        _wet(nt, bsdf, t.outputs["Color"], _value(nt, 0.55))
    return material(name, build)


def plain(name, colour, rough=0.8, metal=0.0, emit=0.0, lamp=False):
    if not emit and not lamp:
        low = name.lower()
        timber = any(k in low for k in ("wood", "oak", "deal", "timber", "mahog", "beam"))
        tex = "cast_iron_painted" if "iron" in low else "coarse_linen" if ("sheet" in low or "linen" in low or "ticking" in low or "blanket" in low) else "dark_oak_panel" if timber else None
        got = _auto(name, tex, 1.2 if timber else 1.0, colour, bump=0.35 if timber else 0.12, metal=metal, rough_scale=max(0.6, rough / 0.6) if timber else 1.0) if tex else None
        if got:
            return got
    """A flat colour. With `lamp` its glow follows the shared Lamps value, so conditions.py can light or douse it."""
    def build(nt, bsdf, uv):
        bsdf.inputs["Base Color"].default_value = (*colour, 1)
        bsdf.inputs["Roughness"].default_value, bsdf.inputs["Metallic"].default_value = rough, metal
        if emit:
            bsdf.inputs["Emission Color"].default_value = (*colour, 1)
            if lamp:
                cg = nt.nodes.new("ShaderNodeGroup")
                cg.node_tree = conditions_group()
                mul = nt.nodes.new("ShaderNodeMath")
                mul.operation = "MULTIPLY"
                mul.inputs[1].default_value = emit
                nt.links.new(cg.outputs["Lamps"], mul.inputs[0])
                nt.links.new(mul.outputs[0], bsdf.inputs["Emission Strength"])
            else:
                bsdf.inputs["Emission Strength"].default_value = emit
    return material(name, build)


def rough_ground(name, a, b, scale=1.5, wet=True):
    def build(nt, bsdf, uv):
        n = _noise(nt, uv, scale, 8.0, 0.65)
        c = _ramp(nt, n.outputs["Fac"], [(0.3, a), (0.75, b)])
        _bump(nt, bsdf, n.outputs["Fac"], 0.5, 0.05)
        if wet:
            _wet(nt, bsdf, c.outputs["Color"], _value(nt, 0.9), uv)
        else:
            nt.links.new(c.outputs["Color"], bsdf.inputs["Base Color"])
            bsdf.inputs["Roughness"].default_value = 0.95
    return material(name, build)


def water(name="MAT_water"):
    def build(nt, bsdf, uv):
        bsdf.inputs["Base Color"].default_value = (0.01, 0.02, 0.025, 1)
        bsdf.inputs["Roughness"].default_value = 0.05
        n = _noise(nt, uv, 4.0, 3.0)
        _bump(nt, bsdf, n.outputs["Fac"], 0.25, 0.05)
    return material(name, build)


# ---------------------------------------------------------------- mesh builder ---------------------------------------
class Mesh:
    """Collects boxes, quads and rings, then makes one object: a whole building is one mesh."""
    def __init__(self):
        self.v, self.f, self.m, self.mats = [], [], [], []

    def _mat(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def face(self, pts, mat):
        n = len(self.v)
        self.v += [tuple(p) for p in pts]
        self.f.append(tuple(range(n, n + len(pts))))
        self.m.append(self._mat(mat))

    def box(self, lo, hi, mat, top=None):
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        for q in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            self.face([c[i] for i in q], mat)
        self.face([c[i] for i in (4, 5, 6, 7)], top or mat)
        self.face([c[i] for i in (3, 2, 1, 0)], mat)

    def gable(self, x0, y0, x1, y1, z, rise, along_x, roof, wall):
        """A pitched roof over a rectangle, ridge along x or y."""
        if along_x:
            ym = (y0 + y1) / 2
            self.face([(x0, y0, z), (x1, y0, z), (x1, ym, z + rise), (x0, ym, z + rise)], roof)
            self.face([(x1, y1, z), (x0, y1, z), (x0, ym, z + rise), (x1, ym, z + rise)], roof)
            self.face([(x0, y1, z), (x0, y0, z), (x0, ym, z + rise)], wall)
            self.face([(x1, y0, z), (x1, y1, z), (x1, ym, z + rise)], wall)
        else:
            xm = (x0 + x1) / 2
            self.face([(x1, y0, z), (x1, y1, z), (xm, y1, z + rise), (xm, y0, z + rise)], roof)
            self.face([(x0, y1, z), (x0, y0, z), (xm, y0, z + rise), (xm, y1, z + rise)], roof)
            self.face([(x0, y0, z), (x1, y0, z), (xm, y0, z + rise)], wall)
            self.face([(x1, y1, z), (x0, y1, z), (xm, y1, z + rise)], wall)

    def tube(self, cx, cy, r0, r1, z0, z1, mat, n=20, cap=None):
        """A round tower or cone: radius r0 at z0, r1 at z1."""
        ring0 = [(cx + r0 * math.cos(2 * math.pi * i / n), cy + r0 * math.sin(2 * math.pi * i / n), z0) for i in range(n)]
        ring1 = [(cx + r1 * math.cos(2 * math.pi * i / n), cy + r1 * math.sin(2 * math.pi * i / n), z1) for i in range(n)]
        for i in range(n):
            j = (i + 1) % n
            if r1 < 1e-4:
                self.face([ring0[i], ring0[j], (cx, cy, z1)], mat)
            else:
                self.face([ring0[i], ring0[j], ring1[j], ring1[i]], mat)
        if r1 >= 1e-4:
            self.face(ring1, cap or mat)

    def crenels(self, x0, y0, x1, y1, z, mat, h=0.9, w=0.8, t=0.45):
        """Battlements round the top of a rectangle."""
        for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
            length = math.hypot(bx - ax, by - ay)
            n = max(2, int(length / (2 * w)))
            for k in range(n):
                s = (k + 0.25) / n
                e = (k + 0.75) / n
                px, py = ax + (bx - ax) * s, ay + (by - ay) * s
                qx, qy = ax + (bx - ax) * e, ay + (by - ay) * e
                lo = (min(px, qx) - (t / 2 if ax == bx else 0), min(py, qy) - (t / 2 if ay == by else 0), z)
                hi = (max(px, qx) + (t / 2 if ax == bx else 0), max(py, qy) + (t / 2 if ay == by else 0), z + h)
                self.box(lo, hi, mat)

    def sphere(self, cx, cy, cz, r, mat, n=14, m=8):
        for j in range(m):
            a0, a1 = math.pi * j / m - math.pi / 2, math.pi * (j + 1) / m - math.pi / 2
            for i in range(n):
                b0, b1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
                p = [(cx + r * math.cos(a) * math.cos(b), cy + r * math.cos(a) * math.sin(b), cz + r * math.sin(a))
                     for a, b in ((a0, b0), (a0, b1), (a1, b1), (a1, b0))]
                self.face(p[:3] if j == m - 1 else (p[1:] if j == 0 else p), mat)

    def arc_floor(self, cx, cy, r0, r1, a0, a1, z, t, mat, n=24):
        """A flat curved strip (part of a ring) with thickness: a gallery or a kerb."""
        for i in range(n):
            b0, b1 = a0 + (a1 - a0) * i / n, a0 + (a1 - a0) * (i + 1) / n
            c = [(cx + r * math.cos(b), cy + r * math.sin(b)) for r, b in ((r0, b0), (r1, b0), (r1, b1), (r0, b1))]
            self.face([(x, y, z) for x, y in c], mat)
            self.face([(x, y, z - t) for x, y in reversed(c)], mat)
            self.face([(c[0][0], c[0][1], z - t), (c[3][0], c[3][1], z - t), (c[3][0], c[3][1], z), (c[0][0], c[0][1], z)], mat)
            self.face([(c[2][0], c[2][1], z - t), (c[1][0], c[1][1], z - t), (c[1][0], c[1][1], z), (c[2][0], c[2][1], z)], mat)

    def rod(self, p, q, r, mat, n=6):
        """A thin bar between any two points: chains, cables, rails, spokes."""
        p, q = Vector(p), Vector(q)
        d = (q - p).normalized()
        u = d.orthogonal().normalized()
        v = d.cross(u)
        ring = [u * (r * math.cos(2 * math.pi * i / n)) + v * (r * math.sin(2 * math.pi * i / n)) for i in range(n)]
        for i in range(n):
            j = (i + 1) % n
            self.face([p + ring[i], p + ring[j], q + ring[j], q + ring[i]], mat)

    def build(self, name, collection):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", self.m)
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(name, me)
        collection.objects.link(ob)
        return ob


def collection(name, parent=None):
    c = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    par = parent or bpy.context.scene.collection
    if c.name not in [k.name for k in par.children]:
        par.children.link(c)
    return c


def windows(mesh, x0, y0, x1, y1, z0, z1, frame, glass_dark, glass_lit, rng, lit=0.3, storey=3.0, bay=2.2, sides="NSEW", first=1.2, w=1.0, h=1.7):
    """Rows of sash windows on the outside of a rectangular building: a frame and a pane each, some lit from inside."""
    def row(ax, ay, bx, by, nx, ny):
        length = math.hypot(bx - ax, by - ay)
        n = int(length / bay)
        if n < 1:
            return
        z = z0 + first
        while z + h < z1 - 0.4:
            for k in range(n):
                s = (k + 0.5) / n
                cx, cy = ax + (bx - ax) * s, ay + (by - ay) * s
                tx, ty = (bx - ax) / length, (by - ay) / length
                g = glass_lit if rng.random() < lit else glass_dark
                for half, depth, mat, dz in ((w / 2 + 0.08, 0.03, frame, 0.08), (w / 2, 0.045, g, 0.0)):
                    p = [(cx - tx * half + nx * depth, cy - ty * half + ny * depth, z - dz), (cx + tx * half + nx * depth, cy + ty * half + ny * depth, z - dz),
                         (cx + tx * half + nx * depth, cy + ty * half + ny * depth, z + h + dz), (cx - tx * half + nx * depth, cy - ty * half + ny * depth, z + h + dz)]
                    mesh.face(p, mat)
            z += storey
    if "S" in sides:
        row(x0, y0, x1, y0, 0, -1)
    if "N" in sides:
        row(x1, y1, x0, y1, 0, 1)
    if "E" in sides:
        row(x1, y0, x1, y1, 1, 0)
    if "W" in sides:
        row(x0, y1, x0, y0, -1, 0)


def gas_lamp(name, x, y, col, height=3.4, power=900.0, colour=(1.0, 0.62, 0.28), z=0.0, model=None):
    """A street lamp: iron post, glazed lantern, and a light that conditions.py turns up and down (custom 'lamp_power')."""
    m = Mesh()
    iron = plain("MAT_iron", (0.02, 0.022, 0.02), 0.5, 0.8)
    flame = plain("MAT_flame_%02x%02x%02x" % tuple(int(c * 255) for c in colour), colour, 0.4, 0.0, 14.0, lamp=True)
    if model:                                                           # a sculpted post; only the flame is made here
        prop(model, name + "_Post", (x, y, z), 0.0, height + 0.45, col)
        m.tube(x, y, 0.035, 0.012, z + height - 0.22, z + height - 0.02, flame, 6)
    else:
        m.tube(x, y, 0.09, 0.05, z, z + 0.5, iron, 10)
        m.tube(x, y, 0.045, 0.035, z + 0.5, z + height - 0.35, iron, 8)
        m.box((x - 0.3, y - 0.02, z + height - 0.6), (x + 0.3, y + 0.02, z + height - 0.56), iron)
        m.tube(x, y, 0.1, 0.19, z + height - 0.35, z + height + 0.12, flame, 6)
        m.tube(x, y, 0.21, 0.0, z + height + 0.12, z + height + 0.34, iron, 6)
    ob = m.build(name, col)
    li = bpy.data.lights.new(name + "_Light", "POINT")
    li.energy, li.color, li.shadow_soft_size = power, colour, 0.12
    lo = bpy.data.objects.new(name + "_Light", li)
    lo.location = (x, y, z + height - 0.1)
    lo["lamp_power"] = power
    col.objects.link(lo)
    return ob


def _battlement_wall(mesh, p, q, thick, z0, z1, mat, crenel=True):
    """A straight wall between two points on the ground plan, with battlements."""
    p, q = Vector((p[0], p[1], 0)), Vector((q[0], q[1], 0))
    d = (q - p).normalized()
    n = Vector((-d.y, d.x, 0)) * thick / 2
    a, b, c, e = p - n, q - n, q + n, p + n
    lo = [(v.x, v.y, z0) for v in (a, b, c, e)]
    hi = [(v.x, v.y, z1) for v in (a, b, c, e)]
    for i in range(4):
        j = (i + 1) % 4
        mesh.face([lo[i], lo[j], hi[j], hi[i]], mat)
    mesh.face(hi, mat)
    if crenel:
        length = (q - p).length
        k = max(2, int(length / 1.7))
        for i in range(k):
            s0, s1 = p + d * length * (i + 0.2) / k, p + d * length * (i + 0.7) / k
            for side in (1, -1):
                o = n * side * 0.72
                w = n * 0.28
                pts = [s0 + o - w, s1 + o - w, s1 + o + w, s0 + o + w]
                l2, h2 = [(v.x, v.y, z1) for v in pts], [(v.x, v.y, z1 + 0.9) for v in pts]
                for u in range(4):
                    v = (u + 1) % 4
                    mesh.face([l2[u], l2[v], h2[v], h2[u]], mat)
                mesh.face(h2, mat)


def camera(name, loc, look, lens=24, col=None):
    cd = bpy.data.cameras.new(name)
    cd.lens, cd.clip_start, cd.clip_end = lens, 0.05, 2000
    ob = bpy.data.objects.new(name, cd)
    ob.location = loc
    ob.rotation_euler = (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    (col or bpy.context.scene.collection).objects.link(ob)
    return ob


def rng(seed):
    return random.Random(seed)


def glass(name="MAT_glass_pane", tint=(0.6, 0.7, 0.75), clear=0.75):
    """Window glass that lets light and lightning through (a mix of clear and mirror, so it never blocks a light)."""
    if name in M:
        return M[name]
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out, mix, tr, gl = (nt.nodes.new(t) for t in ("ShaderNodeOutputMaterial", "ShaderNodeMixShader", "ShaderNodeBsdfTransparent", "ShaderNodeBsdfGlossy"))
    tr.inputs["Color"].default_value = (*tint, 1)
    gl.inputs["Roughness"].default_value = 0.04
    mix.inputs[0].default_value = 1 - clear
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(gl.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    M[name] = m
    return m


def wound(name="MAT_copper_coil", colour=(0.55, 0.22, 0.08), turns=90.0):
    """Copper wire wound round a former: fine horizontal ridges."""
    def build(nt, bsdf, uv):
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geo.outputs["Position"], sep.inputs[0])
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = turns
        nt.links.new(sep.outputs["Z"], mul.inputs[0])
        sn = nt.nodes.new("ShaderNodeMath")
        sn.operation = "SINE"
        nt.links.new(mul.outputs[0], sn.inputs[0])
        bsdf.inputs["Base Color"].default_value = (*colour, 1)
        bsdf.inputs["Metallic"].default_value, bsdf.inputs["Roughness"].default_value = 1.0, 0.32
        _bump(nt, bsdf, sn.outputs[0], 0.6, 0.004)
    return material(name, build)


def point_light(name, loc, power, colour, col, radius=0.08):
    li = bpy.data.lights.new(name, "POINT")
    li.energy, li.color, li.shadow_soft_size = power, colour, radius
    ob = bpy.data.objects.new(name, li)
    ob.location = loc
    ob["lamp_power"] = power
    col.objects.link(ob)
    return ob


def boards(name="MAT_floorboards", colour=(0.09, 0.06, 0.04), width=0.14, length=2.4, rough=0.6):
    tex = "mahogany_polished" if rough < 0.35 else "dark_oak_panel" if width >= 0.3 else "deal_boards_dirty" if rough >= 0.75 else "oak_boards_floor"
    got = _auto(name, tex, 2.0, colour, bump=0.5, rough_scale=0.55 if rough < 0.35 else 1.0)
    if got:
        return got
    """Timber planks: floors, counters, panelling."""
    def build(nt, bsdf, uv):
        t = nt.nodes.new("ShaderNodeTexBrick")
        t.inputs["Color1"].default_value = (*colour, 1)
        t.inputs["Color2"].default_value = (*[c * 0.7 for c in colour], 1)
        t.inputs["Mortar"].default_value = (*[c * 0.25 for c in colour], 1)
        t.inputs["Scale"].default_value = 1.0
        t.inputs["Brick Width"].default_value, t.inputs["Row Height"].default_value, t.inputs["Mortar Size"].default_value = length, width, 0.004
        nt.links.new(uv, t.inputs["Vector"])
        grain = _noise(nt, uv, 14.0, 4.0)
        grain.inputs["Scale"].default_value = 9.0
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        g = _ramp(nt, grain.outputs["Fac"], [(0.3, (0.6, 0.6, 0.6)), (0.8, (1.1, 1.1, 1.1))])
        nt.links.new(t.outputs["Color"], mix.inputs["A"])
        nt.links.new(g.outputs["Color"], mix.inputs["B"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = rough
        _bump(nt, bsdf, t.outputs["Fac"], -0.3, 0.004)
    return material(name, build)


def tiles(name="MAT_glazed_tile", a=(0.55, 0.6, 0.5), b=(0.5, 0.55, 0.46), size=0.15, grout=(0.25, 0.24, 0.22)):
    got = _auto(name, "victorian_wall_tile_green" if a[1] > a[0] * 1.03 or a[2] > a[0] else "victorian_wall_tile_cream", 1.2, tuple((x + y) / 2 for x, y in zip(a, b)), bump=0.4)
    if got:
        return got
    """Glazed wall tiles."""
    def build(nt, bsdf, uv):
        t = nt.nodes.new("ShaderNodeTexBrick")
        t.inputs["Color1"].default_value, t.inputs["Color2"].default_value, t.inputs["Mortar"].default_value = (*a, 1), (*b, 1), (*grout, 1)
        t.inputs["Scale"].default_value = 1.0
        t.offset = 0.0
        t.inputs["Brick Width"].default_value, t.inputs["Row Height"].default_value, t.inputs["Mortar Size"].default_value = size, size, 0.004
        nt.links.new(uv, t.inputs["Vector"])
        nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.12
        _bump(nt, bsdf, t.outputs["Fac"], -0.25, 0.003)
    return material(name, build)


def plaster(name="MAT_plaster", a=(0.3, 0.27, 0.21), b=(0.16, 0.14, 0.11), damp=0.5):
    got = _auto(name, "plaster_aged", 2.5, tuple((x + y) / 2 for x, y in zip(a, b)), bump=0.35, patches=("whitewash_flaking", 0.22, 0.3) if "whitewash" in name else None)
    if got:
        return got
    """Old limewashed plaster: blotched, stained toward the darker colour."""
    def build(nt, bsdf, uv):
        n1 = _noise(nt, uv, 0.9, 7.0, 0.7)
        n2 = _noise(nt, uv, 6.0, 5.0)
        c = _ramp(nt, n1.outputs["Fac"], [(0.5 - damp * 0.3, b), (0.75, a)])
        nt.links.new(c.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.92
        _bump(nt, bsdf, n2.outputs["Fac"], 0.25, 0.01)
    return material(name, build)


def wall(mesh_or_p, *args, **kw):          # kept for castle.py: wall(mesh, p, q, thick, z0, z1, mat)
    return _battlement_wall(mesh_or_p, *args, **kw)


def panel(mesh, p0, p1, z0, z1, mat, openings=()):
    """An upright wall from p0 to p1 (plan points) between two heights, with rectangular holes.
    openings: (distance along from p0 to the hole's start, to its end, bottom height, top height)."""
    p0, p1 = Vector((p0[0], p0[1], 0)), Vector((p1[0], p1[1], 0))
    length = (p1 - p0).length
    d = (p1 - p0) / length
    us = sorted({0.0, length} | {u for o in openings for u in o[:2]})
    vs = sorted({z0, z1} | {v for o in openings for v in o[2:]})
    for ua, ub in zip(us, us[1:]):
        for va, vb in zip(vs, vs[1:]):
            um, vm = (ua + ub) / 2, (va + vb) / 2
            if any(o[0] < um < o[1] and o[2] < vm < o[3] for o in openings):
                continue
            a, b = p0 + d * ua, p0 + d * ub
            mesh.face([(a.x, a.y, va), (b.x, b.y, va), (b.x, b.y, vb), (a.x, a.y, vb)], mat)


def text(name, body, loc, rot, size, mat, col, extrude=0.004, align="CENTER"):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body, cu.size, cu.align_x, cu.align_y, cu.extrude = body, size, align, "CENTER", extrude
    ob = bpy.data.objects.new(name, cu)
    ob.location, ob.rotation_euler = loc, rot
    cu.materials.append(mat)
    col.objects.link(ob)
    return ob


PROPS = __import__("pathlib").Path(__file__).resolve().parent / "props"
_PROP_CACHE = {}


def prop(file, name, loc, rz=0.0, size=None, col=None, parent=None):
    """Place a sculpted prop (a GLB under props/) standing on `loc`, turned by rz, its longest side `size` metres.
    Every copy shares one mesh, so twenty lamp posts cost one."""
    import numpy as np
    from mathutils import Matrix
    key = str(PROPS / file)
    if key not in _PROP_CACHE:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=key)
        new = [o for o in bpy.data.objects if o not in before]
        meshes = [o for o in new if o.type == "MESH"]
        for o in bpy.context.view_layer.objects:
            o.select_set(o in meshes)
        bpy.context.view_layer.objects.active = meshes[0]
        if len(meshes) > 1:
            bpy.ops.object.join()
        ob = meshes[0]
        mw = ob.matrix_world.copy()
        ob.parent = None
        ob.matrix_world = mw
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        co = np.empty(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        lo, hi = co.min(0), co.max(0)
        ob.data.transform(Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])))
        data = ob.data
        data.use_fake_user = True
        for o in new:
            bpy.data.objects.remove(o)
        _PROP_CACHE[key] = (data, float((hi - lo).max()))
    data, extent = _PROP_CACHE[key]
    ob = bpy.data.objects.new(name, data)
    ob["prop"] = 1
    s = size / extent if size else 1.0
    ob.location, ob.scale = loc, (s, s, s)
    ob.rotation_euler = (0, 0, rz)
    (col or bpy.context.scene.collection).objects.link(ob)
    if parent is not None:
        ob.parent = parent
    return ob


# ---- joinery and plasterwork: mouldings run along a wall, frames round openings, panelling -----------------------------
SKIRTING = [(0, 0), (0.028, 0), (0.028, 0.14), (0.02, 0.155), (0.02, 0.17), (0.01, 0.2), (0, 0.2)]
RAIL = [(0, 0), (0.014, 0.004), (0.032, 0.02), (0.038, 0.035), (0.024, 0.05), (0.012, 0.066), (0, 0.07)]
CORNICE = [(0, 0), (0.016, 0), (0.022, 0.02), (0.04, 0.03), (0.06, 0.07), (0.1, 0.1), (0.11, 0.125), (0.15, 0.14), (0.16, 0.18), (0, 0.18)]


def _frame(p0, p1):
    a, b = Vector((p0[0], p0[1], 0)), Vector((p1[0], p1[1], 0))
    d = (b - a).normalized()
    return a, d, Vector((-d.y, d.x, 0)), (b - a).length            # start, along, into the room (the wall's left), length


def trim(mesh, p0, p1, z, profile, mat, gaps=(), scale=1.0):
    """Run a moulding along the wall from p0 to p1 with its foot at height z. The room is on the left of p0 -> p1.
    profile: (out from the wall, up) points; gaps: (from, to) distances along the wall left clear, for doors and hearths.
    Two runs meeting in a room's corner pass through each other, which reads as a mitre."""
    a, d, n, length = _frame(p0, p1)
    cuts = sorted((max(0.0, g[0]), min(length, g[1])) for g in gaps if g[1] > 0 and g[0] < length)
    runs, u = [], 0.0
    for g0, g1 in cuts:
        if g0 - u > 0.02:
            runs.append((u, g0))
        u = max(u, g1)
    if length - u > 0.02:
        runs.append((u, length))
    pr = [(o * scale, h * scale) for o, h in profile]
    for u0, u1 in runs:
        e0 = [a + d * u0 + n * o + Vector((0, 0, z + h)) for o, h in pr]
        e1 = [a + d * u1 + n * o + Vector((0, 0, z + h)) for o, h in pr]
        for i in range(len(pr) - 1):
            mesh.face([e0[i], e1[i], e1[i + 1], e0[i + 1]], mat)
        mesh.face(e0[::-1], mat)
        mesh.face(e1, mat)


def wall_block(mesh, p0, p1, u0, u1, z0, z1, out, mat, back=0.0):
    """A block standing `out` proud of the wall, between two distances along it and two heights."""
    a, d, n, _ = _frame(p0, p1)
    q = [a + d * u0 - n * back, a + d * u1 - n * back, a + d * u1 + n * out, a + d * u0 + n * out]
    lo = [Vector((p.x, p.y, z0)) for p in q]
    hi = [Vector((p.x, p.y, z1)) for p in q]
    mesh.face(lo[::-1], mat)
    mesh.face(hi, mat)
    for i in range(4):
        j = (i + 1) % 4
        mesh.face([lo[i], lo[j], hi[j], hi[i]], mat)


def architrave(mesh, p0, p1, hole, mat, w=0.11, out=0.035, sill=None, head=0.0):
    """A frame round an opening (from, to, bottom, top) in the wall: two jambs and a head, a sill board if asked,
    and a deeper head (an entablature) when `head` is given."""
    u0, u1, v0, v1 = hole
    wall_block(mesh, p0, p1, u0 - w, u0, v0, v1 + w, out, mat)
    wall_block(mesh, p0, p1, u1, u1 + w, v0, v1 + w, out, mat)
    wall_block(mesh, p0, p1, u0 - w, u1 + w, v1, v1 + w, out, mat)
    wall_block(mesh, p0, p1, u0 - w + 0.012, u1 + w - 0.012, v1 + w * 0.25, v1 + w * 0.75, out + 0.012, mat)   # a bead round the head
    if head:
        wall_block(mesh, p0, p1, u0 - w - 0.05, u1 + w + 0.05, v1 + w, v1 + w + head, out + 0.05, mat)
        wall_block(mesh, p0, p1, u0 - w - 0.09, u1 + w + 0.09, v1 + w + head, v1 + w + head + 0.04, out + 0.09, mat)
    if sill is not None:
        wall_block(mesh, p0, p1, u0 - w - 0.04, u1 + w + 0.04, v0 - 0.045, v0, sill, mat)
        wall_block(mesh, p0, p1, u0 - w, u1 + w, v0 - 0.16, v0 - 0.045, out, mat)                               # apron under the sill


def panelling(mesh, p0, p1, u0, u1, z0, z1, mat, bay=0.7, rails=(), board=0.02, proud=0.022, stile=0.09, field=None):
    """Framed panelling on a wall: a backing board, stiles every `bay`, top and bottom rails and any between,
    and a raised field in each panel."""
    wall_block(mesh, p0, p1, u0, u1, z0, z1, board, mat)
    count = max(1, round((u1 - u0) / bay))
    step = (u1 - u0) / count
    levels = [z0] + [r for r in rails if z0 < r < z1] + [z1]
    for k in range(count + 1):
        c = u0 + k * step
        wall_block(mesh, p0, p1, max(u0, c - stile / 2), min(u1, c + stile / 2), z0, z1, board + proud, mat)
    for i, zz in enumerate(levels):
        za, zb = (zz, zz + stile) if i == 0 else (zz - stile, zz) if i == len(levels) - 1 else (zz - stile / 2, zz + stile / 2)
        wall_block(mesh, p0, p1, u0, u1, za, zb, board + proud, mat)
    for k in range(count):
        ca, cb = u0 + k * step + stile / 2 + 0.05, u0 + (k + 1) * step - stile / 2 - 0.05
        for za, zb in zip(levels, levels[1:]):
            if zb - za > 0.3 and cb - ca > 0.1:
                wall_block(mesh, p0, p1, ca, cb, za + stile + 0.03, zb - stile - 0.03, board + proud * 0.7, field or mat)


def ceiling_rose(mesh, x, y, z, r, mat):
    """Plaster rose on a ceiling at height z: stepped rings with a boss."""
    for r0, r1, d0, d1 in ((r, r * 0.92, 0.0, 0.025), (r * 0.92, r * 0.6, 0.025, 0.03), (r * 0.6, r * 0.5, 0.03, 0.06), (r * 0.5, r * 0.16, 0.06, 0.07), (r * 0.16, 0.02, 0.07, 0.12)):
        mesh.tube(x, y, r1, r0, z - d1, z - d0, mat, 24)


# ---- painted and photographed detail: tiling surface maps, pictures, hangings, flames (files under art/) ---------------
ART = __import__("pathlib").Path(__file__).resolve().parent / "art"
_MEAN = {}


def _image(path, colour=True):
    img = bpy.data.images.load(str(path), check_existing=True)
    if not colour:
        img.colorspace_settings.name = "Non-Color"
    if img.packed_file is None:
        img.pack()                                                    # the set's file carries its pictures with it
    return img


def _mean_linear(path):
    """Average colour of a picture, in linear light, so a tint can pull it to the colour a set asked for."""
    if path not in _MEAN:
        import numpy as np
        img = _image(path)
        px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
        img.pixels.foreach_get(px)
        _MEAN[path] = tuple(float(v) for v in px.reshape(-1, 4)[::97, :3].mean(0))    # Blender hands pixels back already linear
    return _MEAN[path]


def has_surface(tex):
    return (ART / "surfaces" / f"{tex}_color.png").exists()


def surface(name, tex, tile_m, target=None, wet=False, bump=0.6, rough_scale=1.0, metal=0.0, rough_map=True, patches=None):
    """A material from a tiling colour / roughness / height set, laid out by surface position so no unwrap is needed.
    target: the average colour the caller wants; the picture is tinted toward it. A broad stain breaks up the repeat."""
    base = ART / "surfaces"

    def build(nt, bsdf, uv):
        N = nt.nodes.new
        mp = N("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1.0 / tile_m, 1.0 / tile_m, 1.0)
        nt.links.new(uv, mp.inputs["Vector"])
        col = N("ShaderNodeTexImage")
        col.image = _image(base / f"{tex}_color.png")
        nt.links.new(mp.outputs[0], col.inputs["Vector"])
        colour = col.outputs["Color"]
        if target is not None:
            mean = _mean_linear(base / f"{tex}_color.png")
            tint = [max(0.25, min(3.0, t / max(m_, 1e-3))) for t, m_ in zip(target, mean)]
            mul = N("ShaderNodeMix")
            mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
            mul.inputs["Factor"].default_value = 1.0
            mul.inputs["B"].default_value = (*tint, 1)
            nt.links.new(colour, mul.inputs["A"])
            colour = mul.outputs["Result"]
        if patches and has_surface(patches[0]):                      # a second state of the same surface (damp, flaking), in patches only
            other, amount, scale = patches
            c2 = N("ShaderNodeTexImage")
            c2.image = _image(base / f"{other}_color.png")
            nt.links.new(mp.outputs[0], c2.inputs["Vector"])
            where = _noise(nt, uv, scale, 3.0, 0.5)
            edge = N("ShaderNodeMapRange")
            edge.inputs["From Min"].default_value, edge.inputs["From Max"].default_value = 1.0 - amount * 0.9 - 0.08, 1.0 - amount * 0.9 + 0.04
            nt.links.new(where.outputs["Fac"], edge.inputs["Value"])
            pm = N("ShaderNodeMix")
            pm.data_type = "RGBA"
            nt.links.new(edge.outputs["Result"], pm.inputs["Factor"])
            nt.links.new(colour, pm.inputs["A"])
            nt.links.new(c2.outputs["Color"], pm.inputs["B"])
            colour = pm.outputs["Result"]
        stain = _noise(nt, uv, 0.23, 4.0, 0.55)                       # metres-wide unevenness, so tiles of the picture differ
        sr = _ramp(nt, stain.outputs["Fac"], [(0.3, (0.72, 0.7, 0.68)), (0.7, (1.08, 1.08, 1.08))])
        mix = N("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(colour, mix.inputs["A"])
        nt.links.new(sr.outputs["Color"], mix.inputs["B"])
        colour = mix.outputs["Result"]
        rough = _value(nt, 0.8 * rough_scale)
        if rough_map and (base / f"{tex}_rough.png").exists():
            r = N("ShaderNodeTexImage")
            r.image = _image(base / f"{tex}_rough.png", False)
            nt.links.new(mp.outputs[0], r.inputs["Vector"])
            rm = N("ShaderNodeMath")
            rm.operation, rm.use_clamp = "MULTIPLY", True
            rm.inputs[1].default_value = rough_scale
            nt.links.new(r.outputs["Color"], rm.inputs[0])
            rough = rm.outputs[0]
        if wet:
            _wet(nt, bsdf, colour, rough, uv)
        else:
            nt.links.new(colour, bsdf.inputs["Base Color"])
            nt.links.new(rough, bsdf.inputs["Roughness"])
        bsdf.inputs["Metallic"].default_value = metal
        if (base / f"{tex}_height.png").exists():
            h = N("ShaderNodeTexImage")
            h.image = _image(base / f"{tex}_height.png", False)
            nt.links.new(mp.outputs[0], h.inputs["Vector"])
            _bump(nt, bsdf, h.outputs["Color"], bump, 0.03)
    return material(name, build)


def picture_mat(name, file, alpha=False, glow=0.0, glow_map=None, mirror_mask=None, rough=0.65, height=None):
    """A material showing one picture by the mesh's own UVs. alpha cuts its shape out; glow makes it give light
    (flames, lit glass); mirror_mask makes the white parts of a second picture into silvered mirror."""
    if name in M:
        return M[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = _image(file)
    tex.extension = "CLIP" if alpha else "EXTEND"
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    if alpha:
        nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        if hasattr(m, "surface_render_method"):
            m.surface_render_method = "DITHERED"
    if glow:
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = glow
        if glow_map:
            g = nt.nodes.new("ShaderNodeTexImage")
            g.image = _image(glow_map, False)
            mul = nt.nodes.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            mul.inputs[1].default_value = glow
            nt.links.new(g.outputs["Color"], mul.inputs[0])
            nt.links.new(mul.outputs[0], bsdf.inputs["Emission Strength"])
    if mirror_mask:
        k = nt.nodes.new("ShaderNodeTexImage")
        k.image = _image(mirror_mask, False)
        nt.links.new(k.outputs["Color"], bsdf.inputs["Metallic"])
        inv = nt.nodes.new("ShaderNodeMapRange")
        inv.inputs["To Min"].default_value, inv.inputs["To Max"].default_value = 0.45, 0.04
        nt.links.new(k.outputs["Color"], inv.inputs["Value"])
        nt.links.new(inv.outputs["Result"], bsdf.inputs["Roughness"])
    if height:
        hh = nt.nodes.new("ShaderNodeTexImage")
        hh.image = _image(height, False)
        _bump(nt, bsdf, hh.outputs["Color"], 0.5, 0.01)
    m["art_file"] = str(file)
    m["art_alpha"] = 1 if alpha else 0
    m["art_glow"] = float(glow)
    M[name] = m
    return m


def _sheet(name, corners, mat, col, cols=1, wave=0.0, kind="art"):
    """A flat picture sheet: corners are bottom-left, bottom-right, top-right, top-left as the viewer sees it."""
    bl, br, tr, tl = (Vector(c) for c in corners)
    rows = 1 if cols == 1 else max(2, cols)
    n = ((br - bl).cross(tl - bl)).normalized()
    verts, uvs, faces = [], [], []
    for j in range(rows + 1):
        for i in range(cols + 1):
            u, v = i / cols, j / rows
            p = bl.lerp(br, u).lerp(tl.lerp(tr, u), v)
            if wave:
                p = p + n * wave * math.sin(u * math.pi * cols * 0.5 + v * 1.3) * (1.0 - 0.6 * v)
            verts.append(p)
            uvs.append((u, v))
    for j in range(rows):
        for i in range(cols):
            a = j * (cols + 1) + i
            faces.append((a, a + 1, a + cols + 2, a + cols + 1))
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    layer = me.uv_layers.new(name="art")
    for loop in me.loops:
        layer.data[loop.index].uv = uvs[loop.vertex_index]
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    ob[kind] = 1
    (col or bpy.context.scene.collection).objects.link(ob)
    return ob


def picture(name, file, p0, p1, u, z, width, height, col, frame=None, frame_w=0.06, out=0.02, mesh=None, **mat_kw):
    """Hang a picture flat on the wall p0 -> p1 (room on the left), centred `u` along it and `z` up, with a moulded frame."""
    a, d, n, _ = _frame(p0, p1)
    c = a + d * u + n * out
    L, R = c + d * (width / 2), c - d * (width / 2)                    # seen from the room, the wall's run goes right to left
    zb, zt = Vector((0, 0, z - height / 2)), Vector((0, 0, z + height / 2))
    ob = _sheet(name, (L + zb, R + zb, R + zt, L + zt), picture_mat("PIC_" + __import__("pathlib").Path(file).stem, file, **mat_kw), col)
    if frame is not None and mesh is not None:
        u0, u1, z0, z1 = u - width / 2, u + width / 2, z - height / 2, z + height / 2
        for (ua, ub, za, zb_) in ((u0 - frame_w, u0, z0 - frame_w, z1 + frame_w), (u1, u1 + frame_w, z0 - frame_w, z1 + frame_w),
                                  (u0, u1, z0 - frame_w, z0), (u0, u1, z1, z1 + frame_w)):
            wall_block(mesh, p0, p1, ua, ub, za, zb_, out + 0.025, frame)
        for (ua, ub, za, zb_) in ((u0 - frame_w * 0.75, u0 - frame_w * 0.3, z0 - frame_w * 0.75, z1 + frame_w * 0.75), (u1 + frame_w * 0.3, u1 + frame_w * 0.75, z0 - frame_w * 0.75, z1 + frame_w * 0.75),
                                  (u0 - frame_w * 0.3, u1 + frame_w * 0.3, z0 - frame_w * 0.75, z0 - frame_w * 0.3), (u0 - frame_w * 0.3, u1 + frame_w * 0.3, z1 + frame_w * 0.3, z1 + frame_w * 0.75)):
            wall_block(mesh, p0, p1, ua, ub, za, zb_, out + 0.04, frame)     # a raised bead round the frame
    return ob


def hanging(name, file, top_centre, rz, width, height, col, wave=0.03):
    """A cloth hung free from a pole or beam: a banner or pennon, cut to its picture's outline, falling in soft folds."""
    c = Vector(top_centre)
    d = Vector((math.cos(rz), math.sin(rz), 0))
    L, R = c - d * (width / 2), c + d * (width / 2)
    down = Vector((0, 0, -height))
    return _sheet(name, (L + down, R + down, R, L), picture_mat("PIC_" + __import__("pathlib").Path(file).stem, file, alpha=True, rough=0.9), col, cols=8, wave=wave)


def flames(name, files, loc, width, height, col, glow=14.0, count=3, spread=0.0, seed=0):
    """Fire as crossed sheets of painted flame that give light: `count` sheets turned about the upright, each its own flame."""
    r = rng(seed or hash(name) % 9973)
    made = []
    for k in range(count):
        f = files[k % len(files)]
        a = math.pi * k / count + r.uniform(-0.2, 0.2)
        d = Vector((math.cos(a), math.sin(a), 0))
        c = Vector(loc) + Vector((r.uniform(-spread, spread), r.uniform(-spread, spread), 0))
        w, h = width * r.uniform(0.8, 1.1), height * r.uniform(0.8, 1.15)
        mat = picture_mat("FLAME_" + __import__("pathlib").Path(f).stem, f, alpha=True, glow=glow, rough=1.0)
        made.append(_sheet(f"{name}_{k}", (c - d * w / 2, c + d * w / 2, c + d * w / 2 + Vector((0, 0, h)), c - d * w / 2 + Vector((0, 0, h))), mat, col, kind="flame"))
    return made


def art(group, pattern):
    """Files of one kind from an art folder, in name order."""
    return sorted((ART / group).glob(pattern))


_TILE = {}


def _auto(name, tex, tile_m, target, **kw):
    """The picture-based version of a material when its maps are on disk; None leaves the plain version in place."""
    if name in M:
        return M[name]
    if not has_surface(tex):
        return None
    if not _TILE:
        mf = ART / "surfaces" / "manifest.json"
        if mf.exists():
            import json
            for e in json.loads(mf.read_text(encoding="utf-8")):
                if e.get("tile_m"):
                    _TILE[e["name"]] = float(e["tile_m"])
        _TILE.setdefault("_read", 1.0)
    return surface(name, tex, _TILE.get(tex, tile_m), target, **kw)
