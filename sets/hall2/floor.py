"""hall2 part: FLOOR. Flagstones (each its own slab), dirt-filled joints, the dais and its two moulded steps, floor dressing.

Layout (metres, see spec.py):
  main floor      x -14 .. 9.168, y -7 .. 7, slab tops at about z = 0 (never above +0.002)
  lower step      x 9.11 (nose tip) .. 9.525, top z = 0.15, riser face at x = 9.17
  dais kerb       x 9.46 (nose tip) .. 9.97, top z = 0.30, riser face at x = 9.52
  dais flagstones x 9.97 .. 14, tops at about z = 0.30
Every slab is generated on its own (worn rounded arris, chips, dish, tilt, cracks), then slabs are gathered into a few
objects per area. Straw, crumbs and cinders are face instances (one small quad per instance on a hidden carrier mesh).
"""
import math
import random

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt, tessellate_polygon

SEED = 1931
SKIRT = 0.045            # how far each slab's side goes down below its top
Z_SHIFT = -0.002         # whole floor nudged down so no slab top stands above about z = 0
STEP_X = 9.168           # main flags stop here (lower riser at 9.17)
DAIS_FLAGS_X = 9.97      # dais flags start here (behind the kerb stones)

TEST_VIEWS = [
    ((-12.6, -3.6, 2.7), (3.0, 1.2, 0.0), 18),          # wide: down the hall from near the door
    ((-8.2, 1.3, 0.5), (-3.6, 3.3, 0.0), 30),           # medium, 0.5 m up, firelight raking across towards the camera
    ((-4.5, 2.35, 0.3), (-3.85, 2.9, 0.0), 35),         # close-up within 1 m
    ((6.6, -2.3, 0.75), (9.5, -0.3, 0.12), 28),         # dais steps
    ((-9.4, 5.2, 0.45), (-7.6, 6.9, 0.0), 30),          # rushes drifted against the north wall
    ((3.4, 2.6, 0.6), (0.6, 4.9, 0.0), 28),             # soot, ash and cinders before the hearth
    ((-4.6, 2.3, 0.5), (-2.9, 0.9, 0.0), 30),           # straw, crumbs and bones where the table stands
]


# ------------------------------------------------------------------------------------------------ numpy noise
def _hash(ix, iy, seed):
    h = (ix * 374761393 + iy * 668265263 + seed * 982451653) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return h.astype(np.float64) / 4294967295.0


def vnoise(x, y, seed=0):
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    xf, yf = np.floor(x), np.floor(y)
    ix, iy = xf.astype(np.int64), yf.astype(np.int64)
    tx, ty = x - xf, y - yf
    tx = tx * tx * (3 - 2 * tx)
    ty = ty * ty * (3 - 2 * ty)
    a = _hash(ix, iy, seed)
    b = _hash(ix + 1, iy, seed)
    c = _hash(ix, iy + 1, seed)
    d = _hash(ix + 1, iy + 1, seed)
    return (a + (b - a) * tx) * (1 - ty) + (c + (d - c) * tx) * ty


def fbm(x, y, seed=0, octaves=4):
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    tot, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        tot = tot + amp * vnoise(x * (2 ** o) + 17.3 * o, y * (2 ** o) - 9.1 * o, seed + o * 7)
        norm += amp
        amp *= 0.5
    return tot / norm


def _seg_dist(x, y, a, b):
    ax, ay = a
    bx, by = b
    abx, aby = bx - ax, by - ay
    t = np.clip(((x - ax) * abx + (y - ay) * aby) / (abx * abx + aby * aby), 0, 1)
    return np.hypot(x - (ax + t * abx), y - (ay + t * aby))


# ------------------------------------------------------------------------------------------------ where feet have gone
_PATHS = [
    ([(-14.4, 0.0), (-9.6, 0.0)], 0.95, 1.0),                                                    # in at the great door
    ([(-9.6, 0.0), (-8.75, 1.85), (7.7, 1.85), (8.6, 0.4), (9.2, 0.0)], 0.55, 0.9),               # round the table, north side
    ([(-9.6, 0.0), (-8.75, -1.85), (7.7, -1.85), (8.6, -0.4), (9.2, 0.0)], 0.55, 0.9),            # south side
    ([(0.0, 1.9), (0.0, 5.0)], 0.8, 0.7),                                                        # across to the fire
    ([(-2.3, 4.85), (2.3, 4.85)], 0.6, 0.8),                                                     # standing before the fire
    ([(-9.3, -0.6), (-5.0, -4.6), (-5.0, -6.4)], 0.5, 0.65),                                      # to the foot of the stair
    ([(-8.0, 0.86), (7.0, 0.86)], 0.2, 0.45),                                                    # sitters' feet under the table
    ([(-8.0, -0.86), (7.0, -0.86)], 0.2, 0.45),
    ([(9.0, 0.0), (9.95, 0.0)], 0.95, 0.9),                                                      # up the steps
    ([(9.95, 0.0), (12.3, 0.0)], 1.1, 0.6),                                                      # on the dais
]


def wear_at(x, y):
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    w = np.zeros(np.broadcast(x, y).shape)
    for pts, width, s in _PATHS:
        for a, b in zip(pts[:-1], pts[1:]):
            w = np.maximum(w, s * np.exp(-(_seg_dist(x, y, a, b) / width) ** 2))
    return np.clip(w * (0.6 + 0.8 * fbm(x * 1.3, y * 1.3, 11, 3)), 0, 1)


def ground_at(x, y):
    """Broad shape shared by slabs and joint dirt: the trodden path is lower, and the whole floor has settled unevenly."""
    return -0.004 * wear_at(x, y) - 0.004 * fbm(x / 3.5, y / 3.5, 23, 3) + Z_SHIFT


def soot_at(x, y):
    d = _seg_dist(x, y, (-1.9, 5.45), (1.9, 5.45))
    return np.clip(np.exp(-(d / 1.9) ** 2) * 1.7 * (0.7 + 0.6 * fbm(x * 1.1, y * 1.1, 37, 3)), 0, 1)


def damp_at(x, y, dais=False):
    dw = np.minimum(np.minimum(y + 7.0, 7.0 - y), 14.0 - x)
    if not dais:
        dw = np.minimum(dw, x + 14.0)
    d = np.exp(-np.maximum(dw, 0) / 0.9) + 0.6 * np.exp(-np.hypot(x + 14.0, y) / 2.5)
    return np.clip(d * (0.55 + 0.9 * fbm(x * 0.8, y * 0.8, 41, 3)), 0, 1)


# ------------------------------------------------------------------------------------------------ mesh helpers
def make_mesh(name, xyz, faces, mat=None, attrs=None, smooth=True):
    xyz = np.ascontiguousarray(xyz, np.float32)
    faces = np.ascontiguousarray(faces, np.int32)
    k = faces.shape[1]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(xyz))
    me.vertices.foreach_set("co", xyz.ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(len(faces), dtype=np.int32) * k)
    me.update(calc_edges=True)
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    for an, arr in (attrs or {}).items():
        a = me.attributes.new(an, "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", np.ascontiguousarray(arr, np.float32).ravel())
    if mat is not None:
        me.materials.append(mat)
    return me


def link(name, me, col):
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    return ob


# ------------------------------------------------------------------------------------------------ materials
class _NT:
    def __init__(self, name):
        m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        self.m, self.nt = m, nt
        self.out = nt.nodes.new("ShaderNodeOutputMaterial")
        self.bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(self.bsdf.outputs[0], self.out.inputs[0])

    def set(self, sock, v):
        if v is None:
            return
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, sock)
        else:
            if isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == "RGBA":
                v = (*v, 1.0)
            sock.default_value = v

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.nt.nodes.new("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        for i, v in enumerate((a, b, c)):
            self.set(n.inputs[i], v)
        return n.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        n = self.nt.nodes.new("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", blend
        self.set(n.inputs[0], fac)
        self.set(n.inputs[6], a)
        self.set(n.inputs[7], b)
        return n.outputs[2]

    def noise(self, vec, scale, detail=4.0, rough=0.55):
        n = self.nt.nodes.new("ShaderNodeTexNoise")
        self.set(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        return n.outputs[0]

    def voronoi(self, vec, scale):
        n = self.nt.nodes.new("ShaderNodeTexVoronoi")
        self.set(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value = scale
        return n.outputs[0]

    def ramp(self, fac, stops):
        n = self.nt.nodes.new("ShaderNodeValToRGB")
        el = n.color_ramp.elements
        while len(el) < len(stops):
            el.new(0.5)
        for e, (p, c) in zip(el, stops):
            e.position, e.color = p, (*c, 1.0)
        self.set(n.inputs[0], fac)
        return n.outputs[0]

    def mr(self, v, a, b, c, d, smooth=False):
        n = self.nt.nodes.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        self.set(n.inputs[0], v)
        for i, k in enumerate((a, b, c, d)):
            n.inputs[i + 1].default_value = k
        return n.outputs[0]

    def sep(self, vec):
        n = self.nt.nodes.new("ShaderNodeSeparateXYZ")
        self.set(n.inputs[0], vec)
        return n.outputs[0], n.outputs[1], n.outputs[2]

    def comb(self, x, y, z):
        n = self.nt.nodes.new("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self.set(n.inputs[i], v)
        return n.outputs[0]

    def attr(self, name):
        n = self.nt.nodes.new("ShaderNodeAttribute")
        n.attribute_name = name
        return n.outputs["Vector"]

    def vmul(self, a, b):
        n = self.nt.nodes.new("ShaderNodeVectorMath")
        n.operation = "MULTIPLY"
        self.set(n.inputs[0], a)
        self.set(n.inputs[1], b)
        return n.outputs[0]

    def pos(self):
        return self.nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"]

    def bump(self, height, strength, distance):
        n = self.nt.nodes.new("ShaderNodeBump")
        self.set(n.inputs["Height"], height)
        self.set(n.inputs["Strength"], strength)
        n.inputs["Distance"].default_value = distance
        self.nt.links.new(n.outputs[0], self.bsdf.inputs["Normal"])

    def finish(self, colour, rough):
        self.set(self.bsdf.inputs["Base Color"], colour)
        self.set(self.bsdf.inputs["Roughness"], rough)
        return self.m


DIRT = (0.026, 0.022, 0.018)


def stone_material():
    """Attributes: h2_uvw = (slab u, slab v, slab random), h2_a = (wear, edge dirt, kind), h2_b = (wet, damp, soot)."""
    t = _NT("MAT_h2_floor_stone")
    u, v, rnd = t.sep(t.attr("h2_uvw"))
    wear, edge, kind = t.sep(t.attr("h2_a"))
    wet, damp, soot = t.sep(t.attr("h2_b"))
    p = t.comb(u, v, t.math("MULTIPLY", rnd, 53.0))
    pos = t.pos()

    n1 = t.noise(p, 2.2, 6.0, 0.6)
    base = t.ramp(n1, [(0.3, (0.075, 0.068, 0.06)), (0.72, (0.165, 0.145, 0.12))])
    r2 = t.math("FRACT", t.math("MULTIPLY", rnd, 7.31))
    base = t.mix(1.0, base, t.ramp(r2, [(0.0, (0.86, 0.89, 0.92)), (0.5, (1, 1, 1)), (1.0, (1.12, 1.03, 0.92))]), "MULTIPLY")
    base = t.mix(1.0, base, t.mr(rnd, 0, 1, 0.82, 1.1), "MULTIPLY")
    k1 = t.math("SUBTRACT", 1.0, t.math("ABSOLUTE", t.math("SUBTRACT", kind, 1.0)), clamp=True)
    k2 = t.math("SUBTRACT", kind, 1.0, clamp=True)
    base = t.mix(k1, base, t.ramp(n1, [(0.3, (0.092, 0.084, 0.072)), (0.7, (0.195, 0.175, 0.145))]))       # a newer, paler stone
    base = t.mix(k2, base, t.ramp(n1, [(0.3, (0.05, 0.052, 0.056)), (0.7, (0.1, 0.1, 0.105))]))       # a dark blue-grey stone
    strata = t.noise(t.vmul(p, (1.5, 13.0, 1.0)), 1.0, 4.0, 0.5)
    base = t.mix(1.0, base, t.mr(strata, 0.35, 0.65, 0.8, 1.08), "MULTIPLY")
    speck = t.noise(p, 75.0, 2.0, 0.5)
    base = t.mix(1.0, base, t.mr(speck, 0.3, 0.7, 0.86, 1.12), "MULTIPLY")

    mott = t.noise(p, 9.0, 5.0, 0.65)
    base = t.mix(1.0, base, t.mr(mott, 0.3, 0.7, 0.62, 1.18), "MULTIPLY")
    rust = t.mr(t.noise(p, 1.4, 4.0, 0.6), 0.56, 0.72, 0.0, 1.0, True)
    base = t.mix(t.math("MULTIPLY", rust, 0.4), base, (0.15, 0.085, 0.04))                              # iron staining in the stone
    h1 = t.noise(p, 7.0, 8.0, 0.7)
    cav = t.math("MULTIPLY", t.mr(h1, 0.36, 0.52, 1.0, 0.0, True), t.math("SUBTRACT", 1.0, t.math("MULTIPLY", wear, 0.6)))
    base = t.mix(t.math("MULTIPLY", cav, 0.68), base, DIRT)                                              # dirt lies in the hollows
    dust = t.math("MULTIPLY", t.mr(t.noise(pos, 2.2, 4.0, 0.6), 0.4, 0.75, 0.0, 1.0, True), t.math("SUBTRACT", 1.0, wear, clamp=True))
    base = t.mix(t.math("MULTIPLY", dust, 0.16), base, (0.2, 0.18, 0.15))
    polished = t.mix(1.0, base, (1.22, 1.19, 1.15), "MULTIPLY")
    base = t.mix(t.math("MULTIPLY", wear, 0.6), base, polished)
    grime = t.mr(t.noise(pos, 0.9, 5.0, 0.6), 0.36, 0.7, 0.0, 1.0, True)
    grime = t.math("MULTIPLY", grime, t.math("SUBTRACT", 1.0, t.math("MULTIPLY", wear, 0.75)))
    base = t.mix(t.math("MULTIPLY", grime, 0.55), base, DIRT)
    en = t.mr(t.noise(p, 16.0, 3.0, 0.6), 0.2, 0.8, 0.45, 1.35)
    ef = t.math("MULTIPLY", t.math("MULTIPLY", edge, en), t.math("SUBTRACT", 1.0, t.math("MULTIPLY", wear, 0.35)), clamp=True)
    base = t.mix(t.math("MULTIPLY", ef, 0.88), base, DIRT)

    df = t.math("MULTIPLY", damp, t.mr(t.noise(pos, 1.7, 4.0, 0.6), 0.3, 0.7, 0.35, 1.45), clamp=True)
    base = t.mix(t.math("MULTIPLY", df, 0.6), base, t.mix(1.0, base, (0.4, 0.45, 0.42), "MULTIPLY"))
    base = t.mix(t.math("MULTIPLY", df, 0.14), base, (0.04, 0.06, 0.035))
    sf = t.math("MULTIPLY", soot, t.mr(t.noise(pos, 2.6, 5.0, 0.65), 0.25, 0.75, 0.35, 1.5), clamp=True)
    base = t.mix(t.math("MULTIPLY", sf, 0.96), base, (0.006, 0.0055, 0.005))
    drift = t.math("MULTIPLY", t.mr(t.noise(pos, 5.5, 4.0, 0.6), 0.52, 0.7, 0.0, 1.0, True), sf)
    base = t.mix(t.math("MULTIPLY", drift, 0.5), base, (0.1, 0.095, 0.09))                              # grey ash drifts
    flakes = t.math("MULTIPLY", t.mr(t.noise(pos, 160.0, 2.0, 0.5), 0.66, 0.72, 0.0, 1.0), t.math("MULTIPLY", soot, 1.6), clamp=True)
    flakes = t.math("MULTIPLY", flakes, t.mr(t.noise(pos, 3.3, 3.0, 0.6), 0.42, 0.66, 0.0, 1.0, True))               # in drifts, not evenly
    base = t.mix(t.math("MULTIPLY", flakes, 0.75), base, (0.34, 0.33, 0.31))                            # ash flecks

    wf = t.mr(t.math("MULTIPLY", wet, t.mr(t.noise(pos, 4.5, 3.0, 0.5), 0.3, 0.7, 0.55, 1.3)), 0.25, 0.8, 0.0, 0.85, True)
    base = t.mix(wf, base, t.mix(1.0, base, (0.42, 0.42, 0.43), "MULTIPLY"))                            # wet stone is darker

    rough = t.math("SUBTRACT", 0.88, t.math("MULTIPLY", wear, 0.26))
    rough = t.math("ADD", rough, t.mr(speck, 0.3, 0.7, -0.07, 0.07))
    rough = t.math("ADD", rough, t.mr(mott, 0.3, 0.7, 0.1, -0.1))
    rough = t.math("ADD", rough, t.math("MULTIPLY", cav, 0.2))
    rough = t.math("SUBTRACT", rough, t.math("MULTIPLY", df, 0.2))
    rough = t.math("SUBTRACT", rough, t.math("MULTIPLY", k2, 0.12))
    rough = t.math("ADD", rough, t.math("MULTIPLY", sf, 0.2), clamp=True)
    rough = t.math("ADD", t.math("MULTIPLY", rough, t.math("SUBTRACT", 1.0, wf)), t.math("MULTIPLY", wf, t.mr(speck, 0.3, 0.7, 0.16, 0.3)))             # a damp sheen, not a mirror

    h2 = t.noise(p, 170.0, 3.0, 0.5)
    pits = t.math("MULTIPLY", t.mr(t.voronoi(p, 75.0), 0.0, 0.25, 0.6, 0.0, True), t.mr(t.noise(p, 5.0, 2.0, 0.5), 0.4, 0.58, 0.0, 1.0))
    pits = t.math("ADD", pits, t.mr(t.noise(p, 38.0, 5.0, 0.7), 0.24, 0.37, 1.3, 0.0, True))                 # ragged weathered pits
    pits = t.math("ADD", pits, t.mr(t.noise(p, 11.0, 4.0, 0.65), 0.2, 0.33, 1.6, 0.0, True))                 # a few broad scabs
    lam = t.math("DIVIDE", t.math("FLOOR", t.math("MULTIPLY", t.noise(p, 3.2, 5.0, 0.55), 7.0)), 7.0)       # the stone flakes away in thin beds
    w = t.nt.nodes.new("ShaderNodeTexWave")
    w.wave_type, w.bands_direction, w.wave_profile = "BANDS", "X", "SAW"
    t.set(w.inputs["Vector"], p)
    w.inputs["Scale"].default_value = 11.0
    w.inputs["Distortion"].default_value = 2.2
    w.inputs["Detail"].default_value = 2.0
    w.inputs["Detail Scale"].default_value = 1.6
    unworn = t.math("SUBTRACT", 1.0, wear, clamp=True)
    tooled = t.math("GREATER_THAN", t.math("FRACT", t.math("MULTIPLY", rnd, 13.7)), 0.4)
    tool = t.math("MULTIPLY", t.math("MULTIPLY", w.outputs[1], t.math("MULTIPLY", unworn, unworn)), tooled)
    h = t.math("ADD", t.math("MULTIPLY", h1, 0.7), t.math("MULTIPLY", h2, 0.3))
    h = t.math("ADD", h, t.math("MULTIPLY", t.math("MULTIPLY", lam, 4.5), t.math("SUBTRACT", 1.0, t.math("MULTIPLY", k1, 0.8))))
    h = t.math("SUBTRACT", h, t.math("MULTIPLY", pits, 0.7))
    h = t.math("SUBTRACT", h, t.math("MULTIPLY", tool, 0.6))
    strength = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, t.math("MULTIPLY", wf, 0.85)), t.math("SUBTRACT", 1.0, t.math("MULTIPLY", wear, 0.3)))
    t.bump(h, strength, 0.005)
    return t.finish(base, rough)


def dirt_material():
    t = _NT("MAT_h2_floor_dirt")
    pos = t.pos()
    wet, damp, soot = t.sep(t.attr("h2_b"))
    n = t.noise(pos, 28.0, 5.0, 0.65)
    base = t.ramp(n, [(0.3, (0.016, 0.0135, 0.011)), (0.7, (0.045, 0.037, 0.028))])
    grit = t.mr(t.noise(pos, 420.0, 2.0, 0.5), 0.66, 0.72, 0.0, 1.0)
    base = t.mix(t.math("MULTIPLY", grit, 0.5), base, (0.14, 0.125, 0.1))
    base = t.mix(t.math("MULTIPLY", soot, 0.8), base, (0.012, 0.011, 0.01))
    rough = t.math("SUBTRACT", 0.96, t.math("MULTIPLY", t.math("ADD", wet, t.math("MULTIPLY", damp, 0.4), clamp=True), 0.55))
    h = t.math("ADD", t.noise(pos, 120.0, 4.0, 0.6), t.math("MULTIPLY", n, 0.8))
    t.bump(h, 0.8, 0.004)
    return t.finish(base, rough)


def rush_material():
    """Strewn rushes and straw; h2_s = (distance along the stem 0..1, 0, shade of this stem)."""
    t = _NT("MAT_h2_floor_rush")
    info = t.nt.nodes.new("ShaderNodeObjectInfo")
    s, _, shade = t.sep(t.attr("h2_s"))
    r = t.math("FRACT", t.math("ADD", info.outputs["Random"], t.math("MULTIPLY", shade, 0.61)))
    base = t.ramp(r, [(0.0, (0.05, 0.042, 0.028)), (0.25, (0.13, 0.105, 0.06)), (0.5, (0.25, 0.21, 0.115)), (0.62, (0.2, 0.175, 0.1)),
                      (0.8, (0.1, 0.095, 0.065)), (1.0, (0.04, 0.035, 0.025))])
    along = t.noise(t.comb(t.math("MULTIPLY", s, 6.0), t.math("MULTIPLY", r, 91.0), 0.0), 1.0, 3.0, 0.6)
    base = t.mix(1.0, base, t.mr(along, 0.3, 0.7, 0.6, 1.15), "MULTIPLY")
    t.bsdf.inputs["Specular IOR Level"].default_value = 0.35
    return t.finish(base, t.mr(r, 0, 1, 0.45, 0.7))


def plain_material(name, a, b, rough, scale=40.0):
    t = _NT(name)
    info = t.nt.nodes.new("ShaderNodeObjectInfo")
    pos = t.nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    n = t.noise(t.comb(t.sep(pos)[0], t.sep(pos)[1], t.math("MULTIPLY", info.outputs["Random"], 31.0)), scale, 4.0, 0.6)
    base = t.ramp(n, [(0.3, a), (0.7, b)])
    base = t.mix(1.0, base, t.mr(info.outputs["Random"], 0, 1, 0.65, 1.15), "MULTIPLY")
    t.bump(n, 0.5, 0.002)
    return t.finish(base, rough)


# ------------------------------------------------------------------------------------------------ flagstone layout
COURSES = (0.42, 0.48, 0.55, 0.62, 0.7, 0.78, 0.88, 0.98)


def layout(rng, xa, xb, ya, yb, lmin, lmax, wide=1.0, swap=False):
    """Random-coursed: bands of differing width across the hall, each cut into slabs of differing length with staggered joints.
    swap: the bands run the other way (along x)."""
    if swap:
        return [(c[2], c[3], c[0], c[1]) for c in layout(rng, ya, yb, xa, xb, lmin, lmax, wide)]
    cells, x, prev = [], xa, []
    while x < xb - 1e-6:
        w = rng.choice(COURSES) * wide
        rem = xb - x
        if rem - w < 0.42:
            w = rem if rem <= 1.05 * wide else rem / 2
        y, joints = ya, []
        while y < yb - 1e-6:
            for _ in range(16):
                ln = lmin + (lmax - lmin) * rng.random() ** 1.3
                if yb - (y + ln) < lmin:
                    ln = yb - y
                    if ln > lmax * 1.15:
                        ln = ln / 2
                j = y + ln
                if j >= yb - 1e-6 or all(abs(j - q) > 0.1 for q in prev):
                    break
            if w >= 0.7 and ln >= 0.55 and rng.random() < 0.13:           # two narrow stones side by side in a wide course
                f = rng.uniform(0.42, 0.58)
                cells.append((x, x + w * f, y, y + ln))
                cells.append((x + w * f, x + w, y, y + ln))
            else:
                cells.append((x, x + w, y, y + ln))
            joints.append(y + ln)
            y += ln
        prev = joints
        x += w
    return cells


def slab_params(cells, rng, base_z, quality):
    """quality 0 = the old hall floor, 1 = the dais (better stone, fewer faults)."""
    cx = np.array([(c[0] + c[1]) / 2 for c in cells])
    cy = np.array([(c[2] + c[3]) / 2 for c in cells])
    wears = wear_at(cx, cy)
    out = []
    for i, c in enumerate(cells):
        w = float(wears[i])
        lx, ly = c[1] - c[0], c[3] - c[2]
        roll = rng.random()
        kind, sunk = 0, False
        if roll < 0.045 * (1 - 0.5 * quality):
            sunk = True
        elif roll < 0.085:
            kind = 1
        elif roll < 0.105:
            kind = 2
        new = kind != 0
        p = dict(cell=c, base=base_z, kind=kind, rnd=rng.random(), wear=w, gap=rng.uniform(0.003, 0.0075),
                 theta=rng.uniform(0, math.pi), seed=rng.randrange(1, 100000))
        p["z0"] = -rng.uniform(0.005, 0.012) if sunk else -rng.uniform(0.0, 0.0012 if new else 0.0026)
        tilt = 0.004 if sunk else 0.0005 if new else 0.0012
        p["ax"], p["ay"] = rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt)
        p["dish"] = 0.0002 if new else rng.uniform(0.0003, 0.002) + 0.004 * w
        p["r0"] = rng.uniform(0.0028, 0.0042) if new else rng.uniform(0.003, 0.0075) + 0.004 * w
        p["wob"] = 0.0015 if new else rng.uniform(0.002, 0.005)
        p["rc"] = [rng.uniform(0.004, 0.008) if new else rng.uniform(0.008, 0.03) for _ in range(4)]
        p["na"] = 0.0005 if new else rng.uniform(0.0008, 0.0016)
        chips = []
        nchip = 0 if new and rng.random() < 0.6 else rng.choice((1, 2, 2, 3, 3, 4, 5, 6)) if quality == 0 else rng.choice((0, 1, 1, 2, 3))
        for _ in range(nchip):
            if rng.random() < 0.4:
                chips.append(("corner", rng.randrange(4), rng.uniform(0.02, 0.055), rng.uniform(0.005, 0.013)))
            else:
                big = rng.random() < 0.25
                chips.append(("edge", rng.randrange(4), rng.random(), rng.uniform(0.04, 0.09) if big else rng.uniform(0.02, 0.04),
                              rng.uniform(0.015, 0.03) if big else rng.uniform(0.007, 0.015), rng.uniform(0.005, 0.012) if big else rng.uniform(0.0025, 0.006)))
        if not new and rng.random() < 0.035 * (1 - 0.6 * quality):       # a corner broken clean off
            chips.append(("corner", rng.randrange(4), rng.uniform(0.08, 0.15), rng.uniform(0.02, 0.03)))
        p["chips"] = chips
        p["crack"] = None
        if not new and min(lx, ly) > 0.4 and rng.random() < (0.07 + 0.08 * w + (0.06 if max(lx, ly) > 0.95 else 0)) * (1 - 0.5 * quality):
            along_y = (lx < ly) != (rng.random() < 0.2)                 # usually across the short way
            f0 = rng.uniform(0.25, 0.75)
            f1 = min(0.85, max(0.15, f0 + rng.uniform(-0.25, 0.25)))
            p["crack"] = (along_y, f0, f1, [rng.uniform(-0.022, 0.022) for _ in range(6)], rng.uniform(0.0004, 0.0013) * rng.choice((-1, 1)))
            p["chips"].append(("edge", 0 if along_y else 3, 0.0, 0.016, 0.016, 0.008, "crack0"))
            p["chips"].append(("edge", 2 if along_y else 1, 0.0, 0.016, 0.016, 0.008, "crack1"))
        out.append(p)
    return out


# ring j of a slab's border: distance in from the edge = RING_F * r + RING_A, height = RING_Z * r (r = local arris radius)
RING_F = np.array([0.0, 0.15, 0.45, 1.0, 1.0, 1.0, 1.0])
RING_A = np.array([0.0, 0.0, 0.0, 0.0, 0.010, 0.028, 0.055])
RING_Z = np.array([-1.0, -(1 - math.sqrt(1 - 0.85 ** 2)), -(1 - math.sqrt(1 - 0.55 ** 2)), 0.0, 0.0, 0.0, 0.0])
RING_E = np.array([1.0, 1.0, 0.85, 0.5, 0.25, 0.08, 0.0])
J = len(RING_F)


def _crack_line(p, x0, x1, y0, y1):
    along_y, f0, f1, jit, _ = p["crack"]
    n = len(jit) + 2
    pts = []
    for i in range(n):
        s = i / (n - 1)
        off = (f0 + (f1 - f0) * s)
        lat = 0.0 if i in (0, n - 1) else jit[i - 1]
        if along_y:      # runs from the y0 edge to the y1 edge
            pts.append((x0 + off * (x1 - x0) + lat, y0 + s * (y1 - y0)))
        else:
            pts.append((x0 + s * (x1 - x0), y0 + off * (y1 - y0) + lat))
    return pts


def _poly_sd(px, py, pts):
    best = np.full(px.shape, 1e9)
    sgn = np.zeros(px.shape)
    ext = list(pts)
    a, b = np.array(ext[0]), np.array(ext[1])
    ext[0] = tuple(a + (a - b) / np.linalg.norm(a - b) * 0.2)
    a, b = np.array(ext[-1]), np.array(ext[-2])
    ext[-1] = tuple(a + (a - b) / np.linalg.norm(a - b) * 0.2)
    for (ax, ay), (bx, by) in zip(ext[:-1], ext[1:]):
        abx, aby = bx - ax, by - ay
        t = np.clip(((px - ax) * abx + (py - ay) * aby) / (abx * abx + aby * aby), 0, 1)
        d2 = (px - (ax + t * abx)) ** 2 + (py - (ay + t * aby)) ** 2
        cr = abx * (py - ay) - aby * (px - ax)
        m = d2 < best
        best = np.where(m, d2, best)
        sgn = np.where(m, np.sign(cr), sgn)
    return np.sqrt(best) * sgn


def build_slab(p):
    """One flagstone: returns (xyz, tris, uvw, edge). z is relative to the slab's own level (ground_at added later)."""
    g = p["gap"]
    cx0, cx1, cy0, cy1 = p["cell"]
    x0, x1, y0, y1 = cx0 + g, cx1 - g, cy0 + g, cy1 - g
    lx, ly = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    seed = p["seed"]
    rs = np.random.default_rng(seed)
    ds = 0.025
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    dirs = ((1, 0), (0, 1), (-1, 0), (0, -1))
    nrms = ((0, 1), (-1, 0), (0, -1), (1, 0))
    lens = (lx, ly, lx, ly)
    ox, oy, dx, dy, nx, ny, tt, ls, er = [], [], [], [], [], [], [], [], []
    for k in range(4):
        n = max(6, int(round(lens[k] / ds)))
        t = (np.arange(n) + 0.5) / n * lens[k]
        cs, ce = p["rc"][k], p["rc"][(k + 1) % 4]
        e = np.where(t < cs, cs - np.sqrt(np.maximum(cs * cs - (cs - t) ** 2, 0)), 0.0)
        te = lens[k] - t
        e = e + np.where(te < ce, ce - np.sqrt(np.maximum(ce * ce - (ce - te) ** 2, 0)), 0.0)
        for lst, val in ((ox, corners[k][0]), (oy, corners[k][1]), (dx, dirs[k][0]), (dy, dirs[k][1]),
                         (nx, nrms[k][0]), (ny, nrms[k][1]), (ls, lens[k])):
            lst.append(np.full(n, float(val)))
        tt.append(t)
        er.append(e)
    ox, oy, dx, dy, nx, ny, tt, ls, er = (np.concatenate(a) for a in (ox, oy, dx, dy, nx, ny, tt, ls, er))
    N = len(tt)
    sp = np.arange(N) * ds
    wob = p["wob"] * vnoise(sp * 7.0, seed * 0.37, 3)
    r = np.clip(p["r0"] * (0.35 + 1.5 * vnoise(sp * 6.0, seed * 0.11, 4) ** 1.5), 0.0022, 0.02)

    ring_xy = np.empty((J, N, 2))
    for j in range(J):
        o = RING_F[j] * r + RING_A[j]
        ta = o + tt * (ls - 2 * o) / ls
        sh = o + (wob + er) * np.clip(1 - o / 0.06, 0, 1)
        ring_xy[j, :, 0] = ox + dx * ta + nx * sh
        ring_xy[j, :, 1] = oy + dy * ta + ny * sh

    # chips
    chips = []
    crack_pts = _crack_line(p, x0, x1, y0, y1) if p["crack"] else None
    for ch in p["chips"]:
        if ch[0] == "corner":
            _, k, rad, dep = ch
            c = corners[k]
            a = np.array(dirs[k], float)
            b = np.array(nrms[k], float)
            chips.append((c[0], c[1], a[0], a[1], b[0], b[1], rad, rad, dep))
        else:
            k, f, ra, rb, dep = ch[1:6]
            if len(ch) > 6:
                q = crack_pts[0] if ch[6] == "crack0" else crack_pts[-1]
                c = q
            else:
                c = (corners[k][0] + dirs[k][0] * f * lens[k], corners[k][1] + dirs[k][1] * f * lens[k])
            chips.append((c[0], c[1], dirs[k][0], dirs[k][1], nrms[k][0], nrms[k][1], ra, rb, dep))

    step = p["crack"][4] if p["crack"] else 0.0
    o1, o2 = (seed % 97) * 1.37, (seed % 89) * 2.11

    def height(x, y):
        """-> (z, edge dirt)"""
        u = (x - cx) / (lx / 2)
        v = (y - cy) / (ly / 2)
        z = p["z0"] + p["ax"] * u + p["ay"] * v - p["dish"] * np.clip(1 - u * u, 0, 1) * np.clip(1 - v * v, 0, 1)
        z = z + p["na"] * 2 * (fbm(x * 5.0 + o1, y * 5.0 + o2, 5, 2) - 0.5)
        cz = np.zeros(x.shape)
        for (qx, qy, ax_, ay_, bx_, by_, ra, rb, dep) in chips:
            da = (x - qx) * ax_ + (y - qy) * ay_
            db = (x - qx) * bx_ + (y - qy) * by_
            cz = cz - dep * np.clip(1 - (da / ra) ** 2 - (db / rb) ** 2, 0, 1) ** 1.3
        e = np.clip(-cz / 0.005, 0, 1)
        z = z + cz
        if crack_pts:
            sd = _poly_sd(x, y, crack_pts)
            groove = np.exp(-(sd / 0.0034) ** 2)
            z = z - 0.009 * groove + step * np.tanh(sd / 0.005)
            e = np.maximum(e, np.exp(-(sd / 0.007) ** 2))
        return z, e

    # interior points
    m = 0.095
    gsp = 0.056
    nxg = max(2, int(math.ceil((lx - 2 * m) / gsp)) + 1)
    nyg = max(2, int(math.ceil((ly - 2 * m) / gsp)) + 1)
    gx, gy = np.meshgrid(np.linspace(x0 + m, x1 - m, nxg), np.linspace(y0 + m, y1 - m, nyg), indexing="ij")
    gx = gx.ravel() + rs.uniform(-0.012, 0.012, gx.size)
    gy = gy.ravel() + rs.uniform(-0.012, 0.012, gy.size)
    if crack_pts:
        keep = np.abs(_poly_sd(gx, gy, crack_pts)) > 0.022
        gx, gy = gx[keep], gy[keep]
        px, py = [], []
        for (ax_, ay_), (bx_, by_) in zip(crack_pts[:-1], crack_pts[1:]):
            ln = math.hypot(bx_ - ax_, by_ - ay_)
            n = max(2, int(ln / 0.012))
            s = (np.arange(n) + 0.5) / n
            qx, qy = ax_ + (bx_ - ax_) * s, ay_ + (by_ - ay_) * s
            tx_, ty_ = -(by_ - ay_) / ln, (bx_ - ax_) / ln
            for off in (0.0, 0.004, -0.004, 0.012, -0.012):
                px.append(qx + tx_ * off)
                py.append(qy + ty_ * off)
        px, py = np.concatenate(px), np.concatenate(py)
        mm = 0.088
        keep = (px > x0 + mm) & (px < x1 - mm) & (py > y0 + mm) & (py < y1 - mm)
        gx, gy = np.concatenate([gx, px[keep]]), np.concatenate([gy, py[keep]])

    inner = ring_xy[J - 1]
    pts2 = [Vector((float(a), float(b))) for a, b in inner] + [Vector((float(a), float(b))) for a, b in zip(gx, gy)]
    vo, _, fo, ov, _, _ = delaunay_2d_cdt(pts2, [], [list(range(N))], 1, 1e-7)
    base_inner = (J) * N                    # index of innermost ring in the slab's vertex list (after skirt + J-1 rings)
    n_fixed = (J + 1) * N
    gidx = np.empty(len(vo), np.int64)
    ix, iy = [], []
    for i, v in enumerate(vo):
        src = ov[i][0] if ov[i] else -1
        if 0 <= src < N:
            gidx[i] = base_inner + src
        else:
            gidx[i] = n_fixed + len(ix)
            ix.append(v.x)
            iy.append(v.y)
    ix, iy = np.array(ix), np.array(iy)
    ftri = np.array([f for f in fo if len(f) == 3], np.int64).reshape(-1, 3)
    if len(ftri):
        vx = np.array([v.x for v in vo])
        vy = np.array([v.y for v in vo])
        a, b, c = ftri[:, 0], ftri[:, 1], ftri[:, 2]
        area = (vx[b] - vx[a]) * (vy[c] - vy[a]) - (vx[c] - vx[a]) * (vy[b] - vy[a])
        flip = area < 0
        ftri[flip] = ftri[flip][:, ::-1]
        ftri = gidx[ftri]

    # vertices: skirt, rings 0..J-1, interior
    nv = n_fixed + len(ix)
    xyz = np.empty((nv, 3))
    edge = np.zeros(nv)
    for j in range(J):
        sl = slice((j + 1) * N, (j + 2) * N)
        z, e = height(ring_xy[j, :, 0], ring_xy[j, :, 1])
        xyz[sl, 0], xyz[sl, 1], xyz[sl, 2] = ring_xy[j, :, 0], ring_xy[j, :, 1], z + RING_Z[j] * r
        edge[sl] = np.maximum(RING_E[j], e)
    xyz[:N] = xyz[N:2 * N]
    xyz[:N, 2] = np.minimum(xyz[N:2 * N, 2], p["z0"] - 0.01) - SKIRT
    edge[:N] = 1.0
    if len(ix):
        z, e = height(ix, iy)
        xyz[n_fixed:, 0], xyz[n_fixed:, 1], xyz[n_fixed:, 2] = ix, iy, z
        edge[n_fixed:] = e

    i0 = np.arange(N)
    i1 = (i0 + 1) % N
    tris = []
    for j in range(J):                         # strip between ring j-1 (or the skirt) and ring j
        a, b, c, d = j * N + i0, j * N + i1, (j + 1) * N + i1, (j + 1) * N + i0
        tris.append(np.stack([a, b, c], 1))
        tris.append(np.stack([a, c, d], 1))
    tris.append(ftri)
    tris = np.concatenate(tris)

    ct, st = math.cos(p["theta"]), math.sin(p["theta"])
    rx, ry = xyz[:, 0] - cx, xyz[:, 1] - cy
    uvw = np.stack([ct * rx + st * ry + o1 * 0.1, -st * rx + ct * ry + o2 * 0.1, np.full(nv, p["rnd"])], 1)
    xyz[:, 2] += p["base"]
    return xyz, tris, uvw, edge


def slab_surface(params, x, y):
    """Vectorised top-of-slab height (no chips or arris) for many slabs/points: params given as arrays per point."""
    u = (x - params["cx"]) / params["hx"]
    v = (y - params["cy"]) / params["hy"]
    return params["base"] + params["z0"] + params["ax"] * u + params["ay"] * v


def build_flags(name, params, col, mat, dais, bands):
    """Builds every slab and gathers them into len(bands)-1 objects by x."""
    groups = [[] for _ in range(len(bands) - 1)]
    for p in params:
        cxm = (p["cell"][0] + p["cell"][1]) / 2
        gi = min(len(groups) - 1, max(0, int(np.searchsorted(bands, cxm) - 1)))
        groups[gi].append(build_slab(p))
    top = -1e9
    for gi, parts in enumerate(groups):
        if not parts:
            continue
        off, xyzs, tris, uvws, edges = 0, [], [], [], []
        for xyz, tri, uvw, edge in parts:
            xyzs.append(xyz)
            tris.append(tri + off)
            uvws.append(uvw)
            edges.append(edge)
            off += len(xyz)
        xyz, tri, uvw, edge = np.concatenate(xyzs), np.concatenate(tris), np.concatenate(uvws), np.concatenate(edges)
        x, y = xyz[:, 0], xyz[:, 1]
        base = 0.3 if dais else 0.0
        xyz[:, 2] += ground_at(x, y)
        zrel = xyz[:, 2] - base - Z_SHIFT
        wear = wear_at(x, y)
        kind = np.zeros(len(xyz))
        o = 0
        for pp, part in zip([q for q in params if min(len(groups) - 1, max(0, int(np.searchsorted(bands, (q["cell"][0] + q["cell"][1]) / 2) - 1))) == gi], parts):
            kind[o:o + len(part[0])] = pp["kind"]
            o += len(part[0])
        wear = np.where(kind > 0, wear * 0.6, wear)
        damp = damp_at(x, y, dais)
        soot = np.zeros(len(xyz)) if dais else soot_at(x, y)
        blobs = fbm(x / 1.6, y / 1.6, 61, 3)
        thr = 0.7 - 0.22 * damp
        low = np.clip((-zrel - 0.003) / 0.006, 0, 1) * (0.35 + 0.65 * np.clip((fbm(x * 2.7, y * 2.7, 67, 3) - 0.42) / 0.2, 0, 1))
        wet = np.clip((blobs - thr) / 0.09, 0, 1) * low * (1 - 0.7 * wear) * (1 - soot)
        if dais:
            wet *= 0.3
        top = max(top, float(xyz[edge < 0.05, 2].max()))
        me = make_mesh(f"{name}_{gi}", xyz, tri, mat, {"h2_uvw": uvw, "h2_a": np.stack([wear, edge, kind], 1),
                                                         "h2_b": np.stack([wet, damp, soot], 1)})
        link(f"{name}_{gi}", me, col)
    return top


# ------------------------------------------------------------------------------------------------ id raster: which slab is under a point
class Lookup:
    RES = 0.02
    OX, OY = -14.06, -7.06

    def __init__(self, sets):
        self.nx, self.ny = int(28.12 / self.RES) + 1, int(14.12 / self.RES) + 1
        self.ids = np.full((self.nx, self.ny), -1, np.int32)
        allp = [p for s in sets for p in s]
        for i, p in enumerate(allp):
            c = p["cell"]
            i0, i1 = int(round((c[0] - self.OX) / self.RES)), int(round((c[1] - self.OX) / self.RES))
            j0, j1 = int(round((c[2] - self.OY) / self.RES)), int(round((c[3] - self.OY) / self.RES))
            self.ids[i0:i1, j0:j1] = i
        f = lambda k: np.array([p[k] for p in allp])
        self.arr = dict(z0=f("z0"), ax=f("ax"), ay=f("ay"), base=f("base"), dish=f("dish"),
                        cx=np.array([(p["cell"][0] + p["cell"][1]) / 2 for p in allp]), cy=np.array([(p["cell"][2] + p["cell"][3]) / 2 for p in allp]),
                        hx=np.array([(p["cell"][1] - p["cell"][0]) / 2 for p in allp]), hy=np.array([(p["cell"][3] - p["cell"][2]) / 2 for p in allp]))

    def slab(self, x, y, dais):
        x = np.clip(x, DAIS_FLAGS_X + 0.011, 13.989) if dais else np.clip(x, -13.989, STEP_X - 0.011)
        y = np.clip(y, -6.989, 6.989)
        i = ((x - self.OX) / self.RES).astype(np.int64)
        j = ((y - self.OY) / self.RES).astype(np.int64)
        return self.ids[i, j]

    def plane(self, x, y, dais):
        """Height of the slab plane under each point (tilt and sink, no dish)."""
        k = self.slab(x, y, dais)
        a = self.arr
        u = (x - a["cx"][k]) / a["hx"][k]
        v = (y - a["cy"][k]) / a["hy"][k]
        return a["base"][k] + a["z0"][k] + a["ax"][k] * u + a["ay"][k] * v + ground_at(x, y), k, u, v

    def top(self, x, y, dais):
        z, k, u, v = self.plane(x, y, dais)
        return z - self.arr["dish"][k] * np.clip(1 - u * u, 0, 1) * np.clip(1 - v * v, 0, 1)


def build_dirt(name, lk, xa, xb, dais, col, mat):
    """The packed dirt in the joints: one sheet lying a little below the lower of the neighbouring slabs."""
    res = 0.05
    xs = np.linspace(xa, xb, int(round((xb - xa) / res)) + 1)
    ys = np.linspace(-7.03, 7.03, int(round(14.06 / res)) + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    z, _, _, _ = lk.plane(gx, gy, dais)
    pad = np.pad(z, 1, mode="edge")
    zmin = z.copy()
    for di in (0, 1, 2):
        for dj in (0, 1, 2):
            zmin = np.minimum(zmin, pad[di:di + z.shape[0], dj:dj + z.shape[1]])
    n = fbm(gx * 9.0, gy * 9.0, 71, 3)
    holes = np.clip((fbm(gx * 2.3, gy * 2.3, 73, 2) - 0.68) / 0.1, 0, 1)
    z = zmin - 0.0045 - 0.004 * (n - 0.5) - 0.012 * holes
    nxv, nyv = z.shape
    xyz = np.stack([gx.ravel(), gy.ravel(), z.ravel()], 1)
    i, j = np.meshgrid(np.arange(nxv - 1), np.arange(nyv - 1), indexing="ij")
    a = (i * nyv + j).ravel()
    faces = np.stack([a, a + nyv, a + nyv + 1, a + 1], 1)
    x, y = xyz[:, 0], xyz[:, 1]
    damp = damp_at(x, y, dais)
    soot = np.zeros(len(x)) if dais else soot_at(x, y)
    wet = np.clip((fbm(x / 1.6, y / 1.6, 61, 3) - (0.6 - 0.22 * damp)) / 0.05, 0, 1) * (1 - soot)
    me = make_mesh(name, xyz, faces, mat, {"h2_b": np.stack([wet, damp, soot], 1)})
    link(name, me, col)


# ------------------------------------------------------------------------------------------------ moulded step stones
def kerb_profile(xr, zt, zb, xb):
    """Closed section (x, z) of a step stone: flat top, bullnose, small soffit, cavetto, riser. Returns pts, tag, pseudo-angle."""
    nose, rc, rb = 0.03, 0.022, 0.006
    xc, zc = xr - 0.03, zt - nose
    zs = zt - 2 * nose
    pts, tag, ang = [], [], []

    def add(x, z, tg, an):
        pts.append((x, z))
        tag.append(tg)
        ang.append(an)

    for z in np.linspace(zb, zt - rb, max(3, int((zt - rb - zb) / 0.05) + 1))[:-1]:
        add(xb, z, 4, 9.0)
    for a in np.linspace(0, math.pi / 2, 4):
        add(xb - rb + rb * math.cos(a), zt - rb + rb * math.sin(a), 4 if a < 0.1 else 0, 9.0)
    for x in np.linspace(xb - rb, xc, max(3, int((xb - rb - xc) / 0.03) + 1))[1:-1]:
        add(x, zt, 0, math.pi / 2 - (x - xc) / nose)
    for a in np.linspace(math.pi / 2, 1.5 * math.pi, 13):
        add(xc + nose * math.cos(a), zc + nose * math.sin(a), 1, a)
    add(xr - rc - 0.001, zs, 2, 1.5 * math.pi + 0.25)
    for a in np.linspace(0, math.pi / 2, 7)[1:]:
        add(xr - rc + rc * math.sin(a), zs - rc + rc * math.cos(a), 2, 1.5 * math.pi + 0.3 + a)
    for z in np.linspace(zs - rc, zb, max(3, int((zs - rc - zb) / 0.035) + 1))[1:]:
        add(xr, z, 3, 9.0)
    return np.array(pts), np.array(tag), np.array(ang), (xc, zc, nose)


def build_kerb(name, xr, zt, zb, xb, rng, col, mat, tread):
    pts, tag, ang, (xc, zc, nose) = kerb_profile(xr, zt, zb, xb)
    P = len(pts)
    nxt = np.roll(pts, -1, 0)
    d = nxt - pts
    en = np.stack([d[:, 1], -d[:, 0]], 1)
    en /= np.maximum(np.linalg.norm(en, axis=1, keepdims=True), 1e-9)
    vn = en + np.roll(en, 1, 0)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
    seg = np.linalg.norm(d, axis=1)
    sarc = np.concatenate([[0], np.cumsum(seg)[:-1]])
    inward = np.stack([xc + 0.02 - pts[:, 0], zc - 0.015 - pts[:, 1]], 1)
    inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-9)
    wtop = np.where(tag == 0, np.clip(1 - (pts[:, 0] - xc) / tread, 0, 1) ** 0.7, 0.0)
    wnose = np.where(tag == 1, np.clip(np.sin(np.clip(ang - 0.35, 0, math.pi)), 0, 1) * 0.5 + np.where(ang < 2.2, 0.5, 0.0), 0.0)
    cap = np.array(tessellate_polygon([[Vector((x, 0.0, z)) for x, z in pts]]), np.int64)
    a, b, c = pts[cap[:, 0]], pts[cap[:, 1]], pts[cap[:, 2]]
    ccw = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) > 0
    cap_ccw = np.where(ccw[:, None], cap, cap[:, ::-1])              # counter-clockwise in (x, z): faces -y

    xyzs, tris, uvws, aas = [], [], [], []
    off = 0
    y = -7.0
    while y < 7.0 - 1e-6:
        ln = rng.uniform(0.85, 1.75)
        if 7.0 - (y + ln) < 0.7:
            ln = 7.0 - y
        ya, yb = y + 0.002, y + ln - 0.002
        y += ln
        nst = max(4, int(round((yb - ya - 0.008) / 0.02)) + 1)
        ys = np.concatenate([[ya], np.linspace(ya + 0.004, yb - 0.004, nst), [yb]])
        ins = np.zeros(len(ys))
        ins[0] = ins[-1] = 0.004
        S = len(ys)
        seed = rng.randrange(1, 100000)
        rnd = rng.random()
        chips = [(rng.uniform(ya, yb), rng.uniform(1.7, 3.6), rng.uniform(0.018, 0.06), rng.uniform(0.004, 0.012)) for _ in range(rng.choice((1, 2, 3, 3, 4)))]
        chips += [(q, rng.uniform(1.6, 3.2), rng.uniform(0.012, 0.03), rng.uniform(0.004, 0.009)) for q in (ya, yb) if rng.random() < 0.6]
        Y = np.repeat(ys, P)
        X = np.tile(pts[:, 0], S) - np.tile(vn[:, 0], S) * np.repeat(ins, P)
        Z = np.tile(pts[:, 1], S) - np.tile(vn[:, 1], S) * np.repeat(ins, P)
        tg, an = np.tile(tag, S), np.tile(ang, S)
        inx, inz = np.tile(inward[:, 0], S), np.tile(inward[:, 1], S)
        wy = np.clip(np.exp(-(Y / 1.5) ** 2) * (0.75 + 0.5 * vnoise(Y * 2.3, 0.5, seed)) + 0.12, 0, 1)
        wt, wn = np.tile(wtop, S), np.tile(wnose, S)
        Z = Z - 0.007 * wy * wt
        X = X + inx * 0.007 * wy * wn
        Z = Z + inz * 0.007 * wy * wn
        chip = np.zeros(len(X))
        for (yc, ac, hw, dep) in chips:
            f = np.clip(1 - ((Y - yc) / hw) ** 2 - ((an - ac) / 0.85) ** 2, 0, 1) ** 1.2
            chip = np.maximum(chip, f * dep)
        X = X + inx * chip
        Z = Z + inz * chip
        nz = 0.0012 * (fbm(Y * 7.0, np.tile(sarc, S) * 9.0, seed, 3) - 0.5) * (tg != 4)
        X = X - np.tile(vn[:, 0], S) * nz
        Z = Z - np.tile(vn[:, 1], S) * nz
        xyz = np.stack([X, Y, Z], 1)
        k, i = np.meshgrid(np.arange(S - 1), np.arange(P), indexing="ij")
        k, i = k.ravel(), i.ravel()
        i2 = (i + 1) % P
        keep = np.tile(tag, S - 1) != 99
        a0, a1, a2, a3 = k * P + i, (k + 1) * P + i, (k + 1) * P + i2, k * P + i2
        t1 = np.stack([a0, a1, a2], 1)[keep]
        t2 = np.stack([a0, a2, a3], 1)[keep]
        tri = np.concatenate([t1, t2, cap_ccw, cap_ccw[:, ::-1] + (S - 1) * P])
        endf = np.zeros(len(X))
        endf[:P] = endf[-P:] = 1.0
        endf[P:2 * P] = endf[-2 * P:-P] = 0.7
        edge = np.maximum.reduce([endf, np.where(tg == 2, 0.9, 0.0), np.clip(chip / 0.005, 0, 1) * 0.8,
                                  np.where(tg == 3, np.clip(1 - (Z - (zb + 0.03)) / 0.05, 0, 1), 0.0), np.where(tg == 4, 1.0, 0.0)])
        wear = np.clip(wy * np.maximum(wt, wn), 0, 1)
        uvw = np.stack([Y - (ya + yb) / 2 + seed % 13, np.tile(sarc, S) + seed % 7, np.full(len(X), rnd)], 1)
        damp = damp_at(X, Y, True) * 0.6
        xyzs.append(xyz)
        tris.append(tri + off)
        uvws.append(uvw)
        aas.append(np.stack([wear, edge, np.zeros(len(X)), np.zeros(len(X)), damp, np.zeros(len(X))], 1))
        off += len(xyz)
    aa = np.concatenate(aas)
    me = make_mesh(name, np.concatenate(xyzs), np.concatenate(tris), mat, {"h2_uvw": np.concatenate(uvws), "h2_a": aa[:, :3], "h2_b": aa[:, 3:]})
    link(name, me, col)


# ------------------------------------------------------------------------------------------------ dressing: rushes, straw, bones, crumbs, cinders
def _tube(path, radii, shade, sides=5, flat=0.8):
    n = len(path)
    tang = np.gradient(path, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    side = np.cross(tang, np.array([0.0, 0.0, 1.0]))
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    up = np.cross(side, tang)
    a = np.arange(sides) / sides * 2 * math.pi
    v = path[:, None, :] + radii[:, None, None] * (np.cos(a)[None, :, None] * side[:, None, :] + flat * np.sin(a)[None, :, None] * up[:, None, :])
    v = v.reshape(-1, 3)
    k, i = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij")
    k, i = k.ravel(), i.ravel()
    i2 = (i + 1) % sides
    a0, a1, a2, a3 = k * sides + i, k * sides + i2, (k + 1) * sides + i2, (k + 1) * sides + i
    tri = [np.stack([a0, a1, a2], 1), np.stack([a0, a2, a3], 1)]
    c0, c1 = len(v), len(v) + 1
    v = np.concatenate([v, path[:1], path[-1:]])
    j = np.arange(sides)
    tri.append(np.stack([np.full(sides, c0), (j + 1) % sides, j], 1))
    tri.append(np.stack([np.full(sides, c1), (n - 1) * sides + j, (n - 1) * sides + (j + 1) % sides], 1))
    s = np.concatenate([np.repeat(np.linspace(0, 1, n), sides), [0, 1]])
    at = np.stack([s, np.zeros(len(s)), np.full(len(s), shade)], 1)
    return v, np.concatenate(tri), at


def _stem(rng, length, rad, n=9, bend=1.0, lift=1.0):
    s = np.linspace(0, 1, n)
    head = bend * rng.uniform(-0.25, 0.25) * (s - 0.5) * (1.5 if length > 0.4 else 1.0)
    if bend > 1.0:                                              # bowed, or folded where a foot came down
        head = head + rng.choice((-1, 1)) * rng.uniform(0.5, 1.6) * (s - 0.5) + rng.uniform(-0.5, 0.5) * np.sin(s * rng.uniform(4, 9))
    for _ in range(rng.choice((0, 0, 1, 1, 2)) if bend <= 1.0 else rng.choice((1, 2, 2, 3))):
        head = head + bend * rng.uniform(-0.45, 0.45) * (s > rng.uniform(0.15, 0.85))
    dx, dy = np.cos(head), np.sin(head)
    x = np.concatenate([[0], np.cumsum((dx[:-1] + dx[1:]) / 2)]) * length / (n - 1)
    y = np.concatenate([[0], np.cumsum((dy[:-1] + dy[1:]) / 2)]) * length / (n - 1)
    x, y = x - x.mean(), y - y.mean()
    th = -math.atan2(y[-1] - y[0], x[-1] - x[0])
    x, y = x * math.cos(th) - y * math.sin(th), x * math.sin(th) + y * math.cos(th)
    radii = rad * (1.0 - 0.45 * s) * (1 + 0.15 * np.sin(s * 9 + rng.random() * 6))
    z = radii * 0.8 + lift * (rng.uniform(0, 0.02) * (1 - s) ** 3 * (rng.random() < 0.4) + rng.uniform(0, 0.025) * s ** 3 * (rng.random() < 0.5)
                              + rng.uniform(0, 0.006) * np.sin(math.pi * s))
    return np.stack([x, y, z], 1), radii


def strand_meshes(rng, mat):
    """Variants at unit scale: 8 straws, 4 long rushes, 4 loose handfuls, 3 chaff, 5 bent, 5 trodden flat, 3 joint bits."""
    out = []

    def one(length, rad, n=9, bend=1.0, lift=1.0, flat=0.8):
        path, radii = _stem(rng, length, rad, n, bend, lift)
        if flat < 0.5:
            path[:, 2] = radii * flat + 0.0002
        return _tube(path, radii, rng.random(), flat=flat)

    def pack(parts, name):
        off, vs, ts, ats = 0, [], [], []
        for v, t, at in parts:
            vs.append(v)
            ts.append(t + off)
            ats.append(at)
            off += len(v)
        return make_mesh(name, np.concatenate(vs), np.concatenate(ts), mat, {"h2_s": np.concatenate(ats)})

    for i in range(8):
        out.append(pack([one(rng.uniform(0.14, 0.36), rng.uniform(0.0013, 0.0021))], f"HALL2_Floor_StrawMesh_{i}"))
    for i in range(4):
        out.append(pack([one(rng.uniform(0.42, 0.72), rng.uniform(0.0022, 0.0032))], f"HALL2_Floor_RushMesh_{i}"))
    for i in range(4):
        parts = []
        for _ in range(rng.randrange(7, 12)):
            v, t, at = one(rng.uniform(0.16, 0.5), rng.uniform(0.0014, 0.0028))
            a = rng.uniform(0, math.pi) if rng.random() < 0.35 else rng.gauss(0, 0.35)
            ca, sa = math.cos(a), math.sin(a)
            ti = rng.uniform(-0.06, 0.06)
            x, y, z = v[:, 0], v[:, 1], v[:, 2]
            v = np.stack([x * ca - y * sa + rng.uniform(-0.05, 0.05), x * sa + y * ca + rng.uniform(-0.05, 0.05),
                          z + np.abs(x) * abs(ti) + rng.uniform(0, 0.022)], 1)
            parts.append((v, t, at))
        out.append(pack(parts, f"HALL2_Floor_HandfulMesh_{i}"))
    for i in range(3):                                         # chaff: a scatter of short broken bits
        parts = []
        for _ in range(rng.randrange(10, 17)):
            v, t, at = one(rng.uniform(0.02, 0.075), rng.uniform(0.0008, 0.0016))
            a = rng.uniform(0, math.pi)
            ca, sa = math.cos(a), math.sin(a)
            x, y, z = v[:, 0], v[:, 1], v[:, 2]
            v = np.stack([x * ca - y * sa + rng.gauss(0, 0.06), x * sa + y * ca + rng.gauss(0, 0.06), z * 0.3 + 0.0008], 1)
            parts.append((v, t, at))
        out.append(pack(parts, f"HALL2_Floor_ChaffMesh_{i}"))
    for i in range(5):                                         # 19..23: bowed and folded stems
        out.append(pack([one(rng.uniform(0.2, 0.55), rng.uniform(0.0014, 0.0027), 15, 2.2)], f"HALL2_Floor_BentMesh_{i}"))
    for i in range(5):                                         # 24..28: trodden flat, split wide, some bent as well
        out.append(pack([one(rng.uniform(0.16, 0.5), rng.uniform(0.0026, 0.0042), 13, rng.choice((1.0, 2.0)), 0.0, 0.22)], f"HALL2_Floor_FlatMesh_{i}"))
    for i in range(3):                                         # 29..31: short broken ends that lie in the joints
        out.append(pack([one(rng.uniform(0.035, 0.11), rng.uniform(0.0012, 0.0022), 6, 1.0, 0.0)], f"HALL2_Floor_JointBitMesh_{i}"))
    return out


def instancer(name, child_me, pts, ang, scl, tilt, rs, col):
    """A hidden carrier mesh with one quad per instance; `child_me` is drawn on every quad (face instancing, scaled by the quad)."""
    n = len(pts)
    nrm = np.stack([rs.normal(0, tilt, n), rs.normal(0, tilt, n), np.ones(n)], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    a = np.stack([np.cos(ang), np.sin(ang), np.zeros(n)], 1)
    e1 = a - nrm * (a * nrm).sum(1, keepdims=True)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(nrm, e1)
    h = (scl / 2)[:, None]
    quad = np.stack([pts - h * e1 - h * e2, pts + h * e1 - h * e2, pts + h * e1 + h * e2, pts - h * e1 + h * e2], 1).reshape(-1, 3)
    faces = np.arange(4 * n).reshape(n, 4)
    par = link(name, make_mesh(name, quad, faces, None, None, smooth=False), col)
    par.instance_type = "FACES"
    par.use_instance_faces_scale = True
    par.instance_faces_scale = 1.0
    par.show_instancer_for_render = False
    par.show_instancer_for_viewport = False
    ch = link(name + "_piece", child_me, col)
    ch.parent = par
    return par


def straw_density(x, y, dais):
    if dais:
        dw = np.minimum(np.minimum(y + 7.0, 7.0 - y), 14.0 - x)
        d = 12 + 380 * np.exp(-dw / 0.4)
    else:
        dw = np.minimum(np.minimum(y + 7.0, 7.0 - y), x + 14.0)
        edge = 1.25 + 0.5 * (fbm(x * 0.7, y * 0.7, 87, 3) - 0.5)
        table = np.clip((edge - np.abs(y)) / 0.7, 0, 1) ** 1.5 * np.clip((x + 8.6) / 0.7, 0, 1) * np.clip((7.6 - x) / 0.7, 0, 1)
        d = 18 + 560 * np.exp(-dw / 0.5) + 330 * table + 90 * np.exp(-np.maximum(STEP_X - x, 0) / 0.25)
        d = d * (1 - 0.92 * soot_at(x, y))
        d = np.where((np.abs(x) < 3.35) & (y > 5.45), 0.0, d)            # the hearth stone lies here
        d = np.where((np.abs(y) < 1.5) & (x < -13.3), d * 0.1, d)         # the door sweeps its threshold
    patch = 0.45 + 1.1 * fbm(x * 0.9, y * 0.9, 83, 3)
    return d * (1 - 0.93 * wear_at(x, y)) * patch


def scatter(rs, xa, xb, ya, yb, dens, dmax):
    n = int((xb - xa) * (yb - ya) * dmax)
    x, y = rs.uniform(xa, xb, n), rs.uniform(ya, yb, n)
    d = dens(x, y)
    keep = rs.uniform(0, dmax, n) < d
    return x[keep], y[keep], d[keep]


def bone_mesh(rng, name, length, rad, mat):
    n, m = 26, 12
    t = np.linspace(0, 1, n)
    th = np.arange(m) / m * 2 * math.pi
    r = rad * (0.85 + 0.3 * (2 * t - 1) ** 2) + rad * rng.uniform(1.0, 1.5) * np.exp(-((t - 0.05) / 0.07) ** 2) + rad * rng.uniform(0.8, 1.3) * np.exp(-((t - 0.95) / 0.06) ** 2)
    r = r * np.clip(np.sin(math.pi * t) * 7, 0.08, 1) ** 0.5
    endw = np.exp(-((t - 0.05) / 0.1) ** 2) + np.exp(-((t - 0.95) / 0.1) ** 2)
    rr = r[:, None] * (1 + 0.22 * np.cos(2 * th + rng.random())[None, :] * endw[:, None])
    x = (t - 0.5) * length
    bend = rng.uniform(-0.06, 0.06) * length * np.sin(math.pi * t)
    v = np.stack([np.repeat(x, m), (bend[:, None] + rr * np.cos(th)[None, :]).ravel(), (rr * np.sin(th)[None, :] * 0.85).ravel()], 1)
    k, i = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
    k, i = k.ravel(), i.ravel()
    i2 = (i + 1) % m
    a0, a1, a2, a3 = k * m + i, k * m + i2, (k + 1) * m + i2, (k + 1) * m + i
    tri = [np.stack([a0, a2, a1], 1), np.stack([a0, a3, a2], 1)]
    c0, c1 = len(v), len(v) + 1
    v = np.concatenate([v, [[x[0] - rad * 0.1, bend[0], 0]], [[x[-1] + rad * 0.1, bend[-1], 0]]])
    j = np.arange(m)
    tri.append(np.stack([np.full(m, c0), j, (j + 1) % m], 1))
    tri.append(np.stack([np.full(m, c1), (n - 1) * m + (j + 1) % m, (n - 1) * m + j], 1))
    return make_mesh(name, v, np.concatenate(tri), mat)


def lump_mesh(name, seed, mat, squash=0.7, rough=0.35, subdiv=2, smooth=True):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=0.5)
    co = np.array([v.co[:] for v in bm.verts])
    d = 1 + rough * 2 * (fbm(co[:, 0] * 2.5 + seed, co[:, 1] * 2.5 + co[:, 2] * 3.1, seed, 3) - 0.5)
    co = co * d[:, None] * np.array([1.0, 0.8, squash])
    co[:, 2] -= co[:, 2].min()
    for v, c in zip(bm.verts, co):
        v.co = c
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", np.full(len(me.polygons), smooth))
    me.materials.append(mat)
    return me


def build_dressing(col, lk, rng, rs):
    parent = col
    sub = bpy.data.collections.new("HALL2_Floor_Dressing")
    parent.children.link(sub)
    rush = rush_material()
    meshes = strand_meshes(rng, rush)
    xs, ys, zs, ds = [], [], [], []
    for dais, (xa, xb) in ((False, (-13.97, STEP_X - 0.06)), (True, (DAIS_FLAGS_X + 0.05, 13.97))):
        x, y, d = scatter(rs, xa, xb, -6.97, 6.97, lambda a, b: straw_density(a, b, dais), 1000.0)
        xs.append(x)
        ys.append(y)
        zs.append(lk.top(x, y, dais))
        ds.append(d)
    x, y, z, d = (np.concatenate(a) for a in (xs, ys, zs, ds))
    n = len(x)
    u = rs.random(n)
    pc = np.clip(d / 430.0, 0, 1) * 0.25                     # handfuls where it lies thick
    pr = 0.12 + 0.25 * np.clip(d / 300.0, 0, 1)              # long rushes swept to the sides
    var = np.where(u < pc, 12 + rs.integers(0, 4, n), np.where(u < pc + pr, 8 + rs.integers(0, 4, n),
                   np.where(u < pc + pr + 0.2, 16 + rs.integers(0, 3, n), np.where(u < pc + pr + 0.36, 19 + rs.integers(0, 5, n),
                            np.where(u < pc + pr + 0.36 + 0.1 + 0.3 * wear_at(x, y), 24 + rs.integers(0, 5, n), rs.integers(0, 8, n))))))
    ang = rs.uniform(0, 2 * math.pi, n)
    scl = rs.uniform(0.75, 1.3, n)
    pts = np.stack([x, y, z + 0.0006], 1)
    for vi, me in enumerate(meshes[:29]):
        m = var == vi
        if m.any():
            instancer(f"HALL2_Floor_Rushes_{vi:02d}", me, pts[m], ang[m], scl[m], 0.02 if vi < 12 else 0.004 if vi >= 24 else 0.01, rs, sub)
    # broken ends caught down in the joints, lying along them
    a = lk.arr
    nJ = 2600
    k = rs.integers(0, len(a["cx"]), nJ)
    side = rs.integers(0, 4, nJ)
    tpos = rs.uniform(-0.92, 0.92, nJ)
    jx = a["cx"][k] + np.where(side < 2, tpos * a["hx"][k], np.where(side == 2, -a["hx"][k], a["hx"][k]))
    jy = a["cy"][k] + np.where(side < 2, np.where(side == 0, -a["hy"][k], a["hy"][k]), tpos * a["hy"][k])
    jz = a["base"][k] + a["z0"][k] + ground_at(jx, jy) - 0.003
    ja = np.where(side < 2, 0.0, math.pi / 2) + rs.normal(0, 0.1, nJ) + math.pi * rs.integers(0, 2, nJ)
    keep = (rs.random(nJ) > 0.75 * wear_at(jx, jy)) & (np.abs(jx) < 13.95) & (np.abs(jy) < 6.95) & ~((np.abs(jx) < 3.35) & (jy > 5.45)) \
        & ~((jx > STEP_X - 0.03) & (jx < DAIS_FLAGS_X + 0.03))
    jv = rs.integers(0, 3, nJ)
    for vi in range(3):
        m = keep & (jv == vi)
        instancer(f"HALL2_Floor_JointStraw_{vi}", meshes[29 + vi], np.stack([jx[m], jy[m], jz[m]], 1), ja[m], rs.uniform(0.8, 1.25, m.sum()), 0.03, rs, sub)

    # bones the dogs have left, crumbs under the table
    bone = plain_material("MAT_h2_floor_bone", (0.3, 0.25, 0.17), (0.5, 0.44, 0.32), 0.5, 60.0)
    bones = [bone_mesh(rng, "HALL2_Floor_BoneMesh_0", 0.19, 0.008, bone), bone_mesh(rng, "HALL2_Floor_BoneMesh_1", 0.12, 0.006, bone),
             bone_mesh(rng, "HALL2_Floor_BoneMesh_2", 0.26, 0.011, bone)]
    spots = [(-3.2, 1.52, 0), (-2.85, -1.62, 1), (1.4, 0.32, 1), (4.6, 1.6, 2), (-6.1, -0.25, 0), (2.2, -1.48, 0), (5.35, -0.42, 1),
             (-0.6, 1.38, 1), (-7.3, 1.25, 2), (0.55, 4.1, 0)]
    for i, (bx, by, bi) in enumerate(spots):
        ob = link(f"HALL2_Floor_Bone_{i}", bones[bi], sub)
        bz = float(lk.top(np.array([bx]), np.array([by]), False)[0])
        ob.location = (bx, by, bz + (0.007, 0.005, 0.009)[bi])
        ob.rotation_euler = (rng.uniform(-0.1, 0.1), 0, rng.uniform(0, 6.28))
    crumb = plain_material("MAT_h2_floor_crumb", (0.16, 0.11, 0.06), (0.36, 0.27, 0.15), 0.85, 150.0)
    nC = 260
    cx_ = rs.uniform(-8.2, 7.2, nC)
    cy_ = np.clip(rs.normal(0, 0.75, nC), -1.7, 1.7)
    cz_ = lk.top(cx_, cy_, False)
    for i in range(2):
        m = (np.arange(nC) % 2) == i
        instancer(f"HALL2_Floor_Crumbs_{i}", lump_mesh(f"HALL2_Floor_CrumbMesh_{i}", 3 + i, crumb, 0.5, 0.5, 2),
                  np.stack([cx_[m], cy_[m], cz_[m]], 1), rs.uniform(0, 6.28, m.sum()), rs.uniform(0.003, 0.009, m.sum()) * (1 + 2 * (rs.random(m.sum()) < 0.06)), 0.05, rs, sub)
    # cinders and charcoal spat out of the fire
    cinder = plain_material("MAT_h2_floor_cinder", (0.008, 0.008, 0.008), (0.05, 0.047, 0.045), 0.9, 200.0)
    nK = 1600
    kx = rs.normal(0, 1.5, nK)
    ky = 5.5 - np.abs(rs.normal(0, 0.75, nK)) - 0.02
    m = (np.abs(kx) < 3.2) & (ky > 3.0)
    kx, ky = kx[m], ky[m]
    kz = lk.top(kx, ky, False)
    for i in range(2):
        m = (np.arange(len(kx)) % 2) == i
        instancer(f"HALL2_Floor_Cinders_{i}", lump_mesh(f"HALL2_Floor_CinderMesh_{i}", 11 + i, cinder, 0.4, 0.7, 1, False),
                  np.stack([kx[m], ky[m], kz[m]], 1), rs.uniform(0, 6.28, m.sum()), rs.uniform(0.002, 0.008, m.sum()) * (1 + 2.5 * (rs.random(m.sum()) < 0.06)), 0.08, rs, sub)


# ------------------------------------------------------------------------------------------------ build
def build(col, spec):
    rng = random.Random(SEED)
    rs = np.random.default_rng(SEED)
    stone = stone_material()
    dirt = dirt_material()

    hx0, hx1, hy = spec.HEARTH["x0"] - 0.35, spec.HEARTH["x1"] + 0.35, spec.HEARTH["y_front"] - 1.25
    px = spec.GALLERY["x_front"]
    cells = layout(rng, spec.X0, px, spec.Y0, spec.Y1, 0.45, 1.25, swap=True)            # screens passage: laid the other way
    cells += layout(rng, px, hx0, spec.Y0, spec.Y1, 0.45, 1.25)
    cells += layout(rng, hx0, hx1, spec.Y0, hy, 0.45, 1.25)
    cells += layout(rng, hx0, hx1, hy, spec.Y1, 0.7, 1.45, 1.15, swap=True)              # big stones before the hearth
    cells += layout(rng, hx1, STEP_X, spec.Y0, spec.Y1, 0.45, 1.25)
    main = slab_params(cells, rng, 0.0, 0)
    dais = slab_params(layout(rng, DAIS_FLAGS_X, spec.X1, spec.Y0, spec.Y1, 0.6, 1.35, 1.1), rng, spec.DAIS["top"], 1)
    lk = Lookup([main, dais])

    top_main = build_flags("HALL2_Floor_Flags", main, col, stone, False, np.linspace(spec.X0, STEP_X, 5))
    top_dais = build_flags("HALL2_Floor_DaisFlags", dais, col, stone, True, np.array([DAIS_FLAGS_X, spec.X1]))
    build_dirt("HALL2_Floor_JointDirt", lk, spec.X0 - 0.03, STEP_X + 0.03, False, col, dirt)
    build_dirt("HALL2_Floor_DaisJointDirt", lk, DAIS_FLAGS_X - 0.03, spec.X1 + 0.03, True, col, dirt)

    build_kerb("HALL2_Floor_StepLower", 9.17, 0.15, -0.04, 9.525, rng, col, stone, 0.36)
    build_kerb("HALL2_Floor_StepDaisKerb", 9.52, spec.DAIS["top"], 0.11, DAIS_FLAGS_X, rng, col, stone, 0.3)

    build_dressing(col, lk, rng, rs)
    print(f"HALL2 floor: {len(main)} + {len(dais)} flagstones; highest slab top z = {top_main:.4f} (hall), {top_dais:.4f} (dais)")
