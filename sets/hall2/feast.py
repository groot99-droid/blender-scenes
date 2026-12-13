"""The feast on the long table (hall2): cuts the generated roast board down to pig, goose and board, and builds the rest by hand."""
import math
import os
import random
import struct
import json
import tempfile
from pathlib import Path

import numpy as np

try:
    import bpy
    import bmesh
    from mathutils import Vector, Matrix
except ImportError:                                    # the cut itself can be tested without Blender
    bpy = None

HERE = Path(__file__).resolve().parent
GLB = HERE.parent / "props" / "feast_v2.glb"
ZSHIFT = 0.318
BOARD_TOP = 0.192


# ------------------------------------------------------------------------------------------------ the generated model
def read_glb(path=GLB):
    f = open(path, "rb").read()
    n = struct.unpack("<I", f[12:16])[0]
    j = json.loads(f[20:20 + n])
    b0 = 20 + n + 8
    bv = j["bufferViews"]

    def view(i):
        v = bv[i]
        o = b0 + v.get("byteOffset", 0)
        return f[o:o + v["byteLength"]]
    pos = np.frombuffer(view(1), np.float32).reshape(-1, 3)
    uv = np.frombuffer(view(2), np.float32).reshape(-1, 2)
    nor = np.frombuffer(view(3), np.float32).reshape(-1, 3)
    idx = np.frombuffer(view(0), np.uint32).reshape(-1, 3)
    P = np.stack([pos[:, 0], -pos[:, 2], pos[:, 1] + ZSHIFT], 1)          # glTF y-up -> z-up; floor at z = 0
    N = np.stack([nor[:, 0], -nor[:, 2], nor[:, 1]], 1)
    return P, uv, N, idx, {k: view(k) for k in (4, 5, 6)}


def _ell(P, cx, cy, rx, ry, rot=0.0):
    c, s = math.cos(rot), math.sin(rot)
    dx, dy = P[:, 0] - cx, P[:, 1] - cy
    u, v = dx * c + dy * s, -dx * s + dy * c
    return (u / rx) ** 2 + (v / ry) ** 2 < 1.0


def _px(poly):
    """Corners read off the plan picture of the model (pixels, 1000 per metre) as model coordinates."""
    return np.array([((x - 5) / 1000 - 0.9522, 0.5009 - (y - 5) / 1000) for x, y in poly])


def _grow(poly, f):
    c = poly.mean(0)
    return c + (poly - c) * f


PIG_POLY = _px([(0, 640), (0, 830), (140, 845), (330, 790), (560, 700), (640, 600), (790, 560), (900, 490), (1020, 450), (1090, 380), (1090, 200),
                (1060, 120), (1080, 40), (1030, 0), (790, 0), (740, 110), (520, 140), (300, 250), (150, 390), (60, 520)])
GOOSE_POLY = _px([(1060, 110), (1230, 110), (1400, 110), (1560, 230), (1680, 450), (1690, 610), (1520, 650), (1280, 590), (1110, 480), (1030, 390)])
PIG_POLY, GOOSE_POLY = _grow(PIG_POLY, 1.035), _grow(GOOSE_POLY, 1.06)
# whatever else stands on the board in the generated model is rebuilt by hand: these ellipses (cx, cy, rx, ry, rotation) catch it where it overlaps the pig
ZONES = {
    "grapes": [(-0.66, -0.295, 0.15, 0.15, 0), (0.118, -0.013, 0.16, 0.17, 0), (0.63, -0.31, 0.15, 0.15, 0)],
    "fruit": [(-0.47, -0.314, 0.105, 0.105, 0), (-0.32, -0.404, 0.085, 0.085, 0), (0.70, -0.087, 0.085, 0.085, 0), (0.80, -0.21, 0.095, 0.095, 0),
              (0.76, -0.384, 0.085, 0.085, 0)],
}
BLOCKS = [(0.293, -0.164, 0.17, 0.17, 0.0, 0.32), (0.413, -0.364, 0.12, 0.10, 0.35, 0.32), (0.15, -0.03, 0.08, 0.08, 0.0, 0.30)]    # cheese wheel, the square block, a bunch of grapes
PALE_BLOCKS = [(0.748, 0.197, 0.17, 0.17, 0.0, 0.30), (-0.207, -0.16, 0.235, 0.20, 0.3, 0.34), (-0.02, -0.33, 0.22, 0.16, 0.0, 0.34)]   # round pie tin, the two loaves
MOUTH = (-0.8573, -0.2079, 0.3292, 0.052)            # (cx, cy, cz, r): the apple that was generated in pig skin


def in_poly(P, poly):
    x, y = P[:, 0], P[:, 1]
    inside = np.zeros(len(P), bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi, xj, yj = poly[i, 0], poly[i, 1], poly[j, 0], poly[j, 1]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        inside ^= cond
        j = i
    return inside


def classify(P, C, uv):
    """Per-vertex class: 0 keep, 9 stood on the board outside the pig and goose (rebuilt by hand), 6 herb on them, 7 the apple in the mouth."""
    Cf = C.astype(np.float32)
    mx, mn = Cf.max(1), Cf.min(1)
    sat = (mx - mn) / (mx + 1e-6)
    rg = Cf[:, 0] / (Cf[:, 1] + 1.0)
    pig_in, goose_in = in_poly(P, PIG_POLY), in_poly(P, GOOSE_POLY)
    cls = np.zeros(len(P), np.int8)
    cls[(P[:, 2] > BOARD_TOP + 0.005) & ~(pig_in | goose_in)] = 9
    purple = (Cf[:, 2] > 0.72 * Cf[:, 0]) & (Cf[:, 0] > 25) & (mx < 140)
    veryred = (rg > 2.6) & (Cf[:, 0] > 100)
    yellow = (mx > 150) & (Cf[:, 2] < 0.45 * Cf[:, 1]) & (Cf[:, 0] > 0.8 * Cf[:, 1])
    fruity = purple | veryred | yellow                                    # where a zone overlaps the pig or goose only the fruit is taken
    for name in ZONES:
        for z in ZONES[name]:
            hit = (P[:, 2] > BOARD_TOP) & _ell(P, *z)
            cls[hit & ~goose_in & (~pig_in | fruity)] = 9
    for (cx, cy, rx, ry, rot, zmax) in BLOCKS:
        hit = (P[:, 2] > BOARD_TOP + 0.005) & (P[:, 2] < zmax) & _ell(P, cx, cy, rx, ry, rot) & ~(rg > 1.5)
        cls[hit] = 9
    band = (uv[:, 1] < 0.12) | (uv[:, 0] > 0.88)
    tan = (mx > 95) & (sat < 0.62) & (sat > 0.12) & (rg < 1.52) & (Cf[:, 1] > Cf[:, 2]) & (P[:, 2] > BOARD_TOP + 0.005)
    low = P[:, 2] < 0.30
    dark_herb = (mx > 45) & (rg < 1.5) & (Cf[:, 1] > Cf[:, 2]) & (sat < 0.6)
    cls[(cls == 0) & pig_in & (tan | dark_herb) & low] = 6
    if MOUTH is not None:
        cx, cy, cz, r = MOUTH
        cls[((P[:, 0] - cx) ** 2 + (P[:, 1] - cy) ** 2 + (P[:, 2] - cz) ** 2) < r * r] = 7
    return cls


def weld_labels(P, idx):
    """Connected pieces of the surface (welded by position, so a UV seam does not cut a piece in two): a label per vertex."""
    q = np.round(P * 2e5).astype(np.int64)
    key = (q[:, 0] + 1_000_000) * 4_000_000_000_000 + (q[:, 1] + 1_000_000) * 2_000_000 + (q[:, 2] + 1_000_000)
    _, inv = np.unique(key, return_inverse=True)
    inv = inv.ravel()
    nv = int(inv.max()) + 1
    a = np.concatenate([inv[idx[:, 0]], inv[idx[:, 1]], inv[idx[:, 2]]])
    b = np.concatenate([inv[idx[:, 1]], inv[idx[:, 2]], inv[idx[:, 0]]])
    lab = np.arange(nv)
    for _ in range(200):
        la, lb = lab[a], lab[b]
        m = np.minimum(la, lb)
        np.minimum.at(lab, la, m)
        np.minimum.at(lab, lb, m)
        while True:
            nl = lab[lab]
            if (nl == lab).all():
                break
            lab = nl
        if (lab[a] == lab[b]).all():
            break
    return lab[inv]


def prune_small_herb(P, idx, cls, min_faces=5000):
    """Herb colour also matches hooves and highlights on the pig: only the big connected sprigs are taken."""
    herb = cls == 6
    ok = herb[idx[:, 0]] & herb[idx[:, 1]] & herb[idx[:, 2]]
    sub = idx[ok]
    lab = weld_labels(P, sub)
    cnt = np.bincount(lab[sub[:, 0]])
    cx = np.bincount(lab[sub[:, 0]], weights=P[sub[:, 0], 0]) / np.maximum(cnt, 1)
    big = (cnt[lab[sub[:, 0]]] >= min_faces) | (cx[lab[sub[:, 0]]] > -0.55)        # only the little pieces at the front hooves are given back
    keep = np.zeros(len(cls), bool)
    keep[np.unique(sub[big])] = True
    cls[(cls == 6) & ~keep] = 0
    return cls


def cut_faces(P, idx, cls, min_faces=6000):
    """Faces that survive: no vertex of theirs belongs to anything that is rebuilt, and no loose scrap is left floating."""
    bad = cls != 0
    ok = ~(bad[idx[:, 0]] | bad[idx[:, 1]] | bad[idx[:, 2]])
    sub = idx[ok]
    lab = weld_labels(P, sub)
    cnt = np.bincount(lab[sub[:, 0]])
    return sub[cnt[lab[sub[:, 0]]] > min_faces]


# ------------------------------------------------------------------------------------------------ Blender side
DEBUG = False
GRID = False
_CACHE = {}


def _dump_textures(tex):
    d = Path(tempfile.gettempdir()) / "hall2_feast_tex"
    d.mkdir(exist_ok=True)
    out = []
    for k, ext in ((4, "jpg"), (5, "png"), (6, "png")):
        f = d / f"feast_{k}.{ext}"
        if not f.exists() or f.stat().st_size != len(tex[k]):
            f.write_bytes(tex[k])
        out.append(str(f))
    return out


def _sample_colours(path, uv):
    small = bpy.data.images.load(path)
    small.scale(1024, 1024)
    w, h = small.size
    px = np.empty(w * h * 4, np.float32)
    small.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[..., :3]
    ix = np.clip((uv[:, 0] * w).astype(int), 0, w - 1)
    iy = np.clip(h - 1 - (uv[:, 1] * h).astype(int), 0, h - 1)
    col = (px[iy, ix] * 255.0).astype(np.uint8)
    bpy.data.images.remove(small)
    return col


def load_base():
    """The generated roast board cut down to board, pig and goose, as one mesh shared by every spread."""
    if "mesh" in _CACHE:
        return _CACHE["mesh"]
    P, uv, N, idx, tex = read_glb()
    files = _dump_textures(tex)
    C = _sample_colours(files[0], uv)
    cls = prune_small_herb(P, idx, classify(P, C, uv))
    print("PART STATS feast classes", np.bincount(cls, minlength=10).tolist())
    faces = cut_faces(P, idx, cls)
    used = np.unique(faces)
    remap = np.zeros(len(P), np.int64)
    remap[used] = np.arange(len(used))
    f = remap[faces]
    cen = P[faces].mean(1)
    cc = C[faces].astype(np.float32).mean(1)
    rg = cc[:, 0] / (cc[:, 1] + 1.0)
    pigf = in_poly(cen, PIG_POLY) & (cen[:, 2] > BOARD_TOP + 0.02)
    goof = in_poly(cen, GOOSE_POLY) & (cen[:, 2] > BOARD_TOP + 0.02)
    pigf |= in_poly(cen, PIG_POLY) & (rg > 1.5)
    mat = np.zeros(len(f), np.int32)                     # 0 board, 1 pig, 2 goose
    mat[pigf] = 1
    mat[goof & ~pigf] = 2
    # the board is centred on its own middle, with its feet at zero
    lo = np.array([-0.93, -0.485])
    centre = np.array([0.0, -0.055])
    Q = P[used].copy()
    Q[:, :2] -= centre
    Nn = N[used]
    me = bpy.data.meshes.new("HALL2_FeastBase")
    nv, nf = len(Q), len(f)
    me.vertices.add(nv)
    me.vertices.foreach_set("co", Q.astype(np.float32).ravel())
    me.loops.add(nf * 3)
    me.loops.foreach_set("vertex_index", f.astype(np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", (np.arange(nf) * 3).astype(np.int32))
    me.polygons.foreach_set("material_index", mat)
    me.update(calc_edges=True)
    uvl = me.uv_layers.new(name="UVMap")
    U = uv[used][f].reshape(-1, 2).astype(np.float32)
    U[:, 1] = 1.0 - U[:, 1]
    uvl.data.foreach_set("uv", U.ravel())
    me.normals_split_custom_set_from_vertices(Nn.astype(np.float32).tolist())
    me.polygons.foreach_set("use_smooth", np.ones(nf, bool))
    me["files"] = files
    for i in range(3):
        me.materials.append(None)
    _CACHE["mesh"] = me
    print("PART STATS feast base tris", nf, "verts", nv, "pig faces", int((mat == 1).sum()), "goose faces", int((mat == 2).sum()))
    return me


def _dbg_mat(name, rgb):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs[0].default_value = (*rgb, 1)
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(e.outputs[0], o.inputs[0])
    return m


# ------------------------------------------------------------------------------------------------ shader helpers
class NT:
    """A small wrapper that keeps node building short."""

    def __init__(self, name, surface=True):
        self.m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.nt = self.m.node_tree
        self.nt.nodes.clear()
        self.out = self.nt.nodes.new("ShaderNodeOutputMaterial")
        self.b = self.nt.nodes.new("ShaderNodeBsdfPrincipled")
        self.nt.links.new(self.b.outputs[0], self.out.inputs["Surface"])

    def n(self, kind, **kw):
        node = self.nt.nodes.new(kind)
        for k, v in kw.items():
            setattr(node, k, v)
        return node

    def put(self, sock, v):
        if v is None:
            return
        if hasattr(v, "node"):
            self.nt.links.new(v, sock)
        elif isinstance(v, (int, float)):
            sock.default_value = v
        else:
            sock.default_value = (*v, 1.0) if len(v) == 3 and sock.type in ("RGBA",) else v

    def coord(self, scale=1.0, offset=(0, 0, 0), kind="Object"):
        tc = self.n("ShaderNodeTexCoord")
        mp = self.n("ShaderNodeMapping")
        s = scale if isinstance(scale, (tuple, list)) else (scale, scale, scale)
        mp.inputs["Scale"].default_value = s
        if any(hasattr(o, "node") for o in offset):                      # an offset that comes from the object's random number
            cx = self.n("ShaderNodeCombineXYZ")
            for k, o in enumerate(offset):
                if hasattr(o, "node"):
                    self.nt.links.new(o, cx.inputs[k])
                else:
                    cx.inputs[k].default_value = o
            self.nt.links.new(cx.outputs[0], mp.inputs["Location"])
        else:
            mp.inputs["Location"].default_value = offset
        self.nt.links.new(tc.outputs[kind], mp.inputs[0])
        return mp.outputs[0]

    def noise(self, vec, scale, detail=4.0, rough=0.5, distort=0.0):
        t = self.n("ShaderNodeTexNoise")
        t.inputs["Scale"].default_value, t.inputs["Detail"].default_value, t.inputs["Roughness"].default_value = scale, detail, rough
        t.inputs["Distortion"].default_value = distort
        self.nt.links.new(vec, t.inputs["Vector"])
        return t.outputs["Fac"]

    def vor(self, vec, scale, feature="F1", rand=1.0, smooth=1.0):
        t = self.n("ShaderNodeTexVoronoi")
        t.feature = feature
        t.inputs["Scale"].default_value, t.inputs["Randomness"].default_value = scale, rand
        if feature == "SMOOTH_F1":
            t.inputs["Smoothness"].default_value = smooth
        self.nt.links.new(vec, t.inputs["Vector"])
        return t

    def ramp(self, fac, stops, const=False):
        r = self.n("ShaderNodeValToRGB")
        cr = r.color_ramp
        if const:
            cr.interpolation = "CONSTANT"
        while len(cr.elements) < len(stops):
            cr.elements.new(0.5)
        for e, (pos, c) in zip(cr.elements, stops):
            e.position = pos
            e.color = (*c, 1.0) if len(c) == 3 else c
        self.nt.links.new(fac, r.inputs[0])
        return r.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        node = self.n("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        self.put(node.inputs[0], fac)
        self.put(node.inputs[6], a)
        self.put(node.inputs[7], b)
        return node.outputs[2]

    def fmix(self, fac, a, b):
        node = self.n("ShaderNodeMix", data_type="FLOAT")
        self.put(node.inputs[0], fac)
        self.put(node.inputs[2], a)
        self.put(node.inputs[3], b)
        return node.outputs[0]

    def math(self, op, a, b=None, clamp=False):
        node = self.n("ShaderNodeMath", operation=op)
        node.use_clamp = clamp
        self.put(node.inputs[0], a)
        if b is not None:
            self.put(node.inputs[1], b)
        return node.outputs[0]

    def vmath(self, op, a, b):
        node = self.n("ShaderNodeVectorMath", operation=op)
        self.put(node.inputs[0], a)
        self.put(node.inputs[1], b)
        return node.outputs[0]

    def maprange(self, v, a0, a1, b0=0.0, b1=1.0, clamp=True):
        node = self.n("ShaderNodeMapRange")
        node.clamp = clamp
        self.put(node.inputs["Value"], v)
        node.inputs["From Min"].default_value, node.inputs["From Max"].default_value = a0, a1
        node.inputs["To Min"].default_value, node.inputs["To Max"].default_value = b0, b1
        return node.outputs[0]

    def sep(self, vec):
        node = self.n("ShaderNodeSeparateXYZ")
        self.nt.links.new(vec, node.inputs[0])
        return node.outputs[0], node.outputs[1], node.outputs[2]

    def bump(self, h, strength=0.5, dist=0.005, invert=False, normal=None):
        node = self.n("ShaderNodeBump", invert=invert)
        node.inputs["Strength"].default_value, node.inputs["Distance"].default_value = strength, dist
        self.put(node.inputs["Height"], h)
        if normal is not None:
            self.nt.links.new(normal, node.inputs["Normal"])
        return node.outputs[0]

    def geo(self, name):
        g = self.n("ShaderNodeNewGeometry")
        return g.outputs[name]

    def attr(self, name):
        a = self.n("ShaderNodeAttribute", attribute_name=name)
        return a.outputs["Fac"]

    def rnd(self):
        return self.n("ShaderNodeObjectInfo").outputs["Random"]

    def set(self, **kw):
        for k, v in kw.items():
            self.put(self.b.inputs[k.replace("_", " ")], v)
        return self.m


def lin(r, g, b):
    return (r, g, b)


def skin_material(name, atlas, normal, pal, cell, blisters, glaze, score, char):
    """Roast skin. The generated atlas carries the colour variation; on top of it: crackling in cells with charred, cracked edges,
    blistered bubbles that sit paler, a fat glaze that is glossy in broad patches and dry and matte in the rest, darker where the
    skin turns over an edge (the char), and (pig) score marks across the back."""
    m = NT(name)
    c1 = m.coord(1.0)
    img = m.n("ShaderNodeTexImage")
    img.image = atlas
    img.interpolation = "Smart"
    img.extension = "EXTEND"
    base = img.outputs["Color"]
    nrm_img = m.n("ShaderNodeTexImage")
    nrm_img.image = normal
    nrm_img.image.colorspace_settings.name = "Non-Color"
    nmap = m.n("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 0.30
    m.nt.links.new(nrm_img.outputs["Color"], nmap.inputs["Color"])
    lum = m.math("MINIMUM", base_lum(m, base), 0.30)
    big = m.noise(m.coord(3.2, (1.7, 0.3, 0.9)), 1.0, 5.0, 0.55)                     # slow variation of the roast
    cells = m.vor(m.coord(cell), 1.0, "F1", 1.0)
    cellv = m.sep(cells.outputs["Color"])[0]                                           # a random value for each blister
    bubble = m.math("SUBTRACT", 1.0, m.maprange(cells.outputs["Distance"], 0.0, 0.85, 0.0, 1.0))
    edges = m.vor(m.coord(cell * 0.42, (9.0, 2.0, 4.0)), 1.0, "DISTANCE_TO_EDGE", 1.0)
    crackmask = m.maprange(m.noise(m.coord(4.5, (5.0, 1.0, 8.0)), 1.0, 3.0, 0.5), 0.55, 0.70)
    crack = m.math("MULTIPLY", m.math("SUBTRACT", 1.0, m.maprange(edges.outputs["Distance"], 0.0, 0.022, 0.0, 1.0)), crackmask)     # a few split seams
    fine = m.vor(m.coord(cell * 3.3), 1.0, "F1", 1.0)
    fine_d = fine.outputs["Distance"]
    grain = m.noise(m.coord(cell * 1.6), 1.0, 6.0, 0.6)
    blister = m.maprange(m.noise(m.coord(cell * 0.18, (4.0, 1.0, 2.0)), 1.0, 3.0, 0.5), 0.50, 0.70)  # bubbled, puffy patches that blanch
    # colour: the atlas gives the pattern, the palette gives the roast
    golden, amber, mahog, burnt = pal
    ramp = m.ramp(m.math("ADD", m.math("MULTIPLY", big, 0.55), m.math("MULTIPLY", lum, 0.9)), [(0.15, burnt), (0.36, mahog), (0.62, amber), (0.85, golden)])
    col = m.mix(m.math("MULTIPLY", cellv, 0.30), ramp, m.mix(0.5, ramp, golden, "SOFT_LIGHT"), "MIX")
    col = m.mix(m.math("MULTIPLY", blister, 0.45), col, golden, "MIX")
    col = m.mix(m.math("MULTIPLY", crack, 0.6), col, burnt, "MIX")                        # charred cracks
    # edges of the form, where the skin turns, go darker
    pt = m.geo("Pointiness")
    edge = m.maprange(pt, 0.50, 0.62, 0.0, 1.0)
    col = m.mix(m.math("MULTIPLY", edge, char), col, (burnt[0] * 0.6, burnt[1] * 0.6, burnt[2] * 0.6), "MIX")
    cav = m.maprange(pt, 0.50, 0.40, 0.0, 1.0)
    col = m.mix(m.math("MULTIPLY", cav, 0.5), col, (mahog[0] * 0.5, mahog[1] * 0.5, mahog[2] * 0.5), "MIX")
    # score marks: set only on the back, as crossed diagonals
    height = m.math("ADD", m.math("MULTIPLY", bubble, 0.55), m.math("MULTIPLY", fine_d, -0.18))
    height = m.math("ADD", height, m.math("MULTIPLY", grain, 0.25))
    height = m.math("SUBTRACT", height, m.math("MULTIPLY", crack, 0.6))
    if score:
        x, y, z = m.sep(m.coord(1.0))
        a = math.radians(score["angle"])
        x = m.math("SUBTRACT", x, score["x0"])
        y = m.math("SUBTRACT", y, score["y0"])
        u = m.math("ADD", m.math("MULTIPLY", x, math.cos(a)), m.math("MULTIPLY", y, math.sin(a)))
        w = m.math("ADD", m.math("MULTIPLY", x, -math.sin(a)), m.math("MULTIPLY", y, math.cos(a)))
        sp = score["pitch"]
        line1 = m.math("SINE", m.math("MULTIPLY", m.math("ADD", u, w), 2 * math.pi / sp))
        line2 = m.math("SINE", m.math("MULTIPLY", m.math("SUBTRACT", u, w), 2 * math.pi / sp))
        line1 = m.math("SINE", m.math("MULTIPLY", u, 2 * math.pi / sp))
        cut = m.maprange(m.math("ABSOLUTE", line1), 0.20, 0.05, 0.0, 1.0)
        zone = m.math("MULTIPLY", m.maprange(z, score["z0"], score["z1"]), m.maprange(m.math("ABSOLUTE", w), score["w"], score["w"] * 0.6, 0.0, 1.0))
        zone = m.math("MULTIPLY", zone, m.maprange(u, score["u0"], score["u0"] + 0.06))
        zone = m.math("MULTIPLY", zone, m.maprange(u, score["u1"], score["u1"] - 0.06))
        cutm = m.math("MULTIPLY", cut, zone)
        col = m.mix(m.math("MULTIPLY", cutm, 0.8), col, (0.30, 0.15, 0.06), "MIX")
        height = m.math("SUBTRACT", height, m.math("MULTIPLY", cutm, 1.3))
    nrm_final = m.bump(height, 0.9, 0.004, normal=nmap.outputs[0])
    # gloss: a fat glaze lies in patches, the rest is dry crisp
    gl = m.maprange(m.noise(m.coord(7.0, (3.0, 8.0, 1.0)), 1.0, 4.0, 0.55), 0.42, 0.62)
    rough = m.fmix(gl, glaze[1], glaze[0])
    rough = m.fmix(m.math("MULTIPLY", crack, 0.9), rough, 0.85)
    rough = m.fmix(m.math("MULTIPLY", blister, 0.6), rough, 0.62)
    m.set(Base_Color=col, Roughness=rough, Normal=nrm_final)
    m.b.inputs["Coat Weight"].default_value = 0.0
    m.put(m.b.inputs["Coat Weight"], m.math("MULTIPLY", gl, glaze[2] * 0.55))
    m.b.inputs["Coat Roughness"].default_value = 0.22
    m.b.inputs["Subsurface Weight"].default_value = 0.04
    m.b.inputs["Subsurface Radius"].default_value = (0.4, 0.12, 0.06)
    m.b.inputs["Subsurface Scale"].default_value = 0.01
    m.b.inputs["Specular IOR Level"].default_value = 0.45
    return m.m


def base_lum(m, color):
    """The brightness of a colour socket as a float."""
    node = m.n("ShaderNodeRGBToBW")
    m.nt.links.new(color, node.inputs[0])
    return node.outputs[0]

def grid_material():
    """Debug: grey with coloured lines every 5 cm of the object's own x (red), y (green) and z (blue)."""
    m = NT("MAT_dbg_grid")
    x, y, z = m.sep(m.coord(1.0))
    def lines(v, k):
        f = m.math("FRACT", m.math("MULTIPLY", m.math("ADD", v, 1.0), 20.0))
        return m.maprange(m.math("ABSOLUTE", m.math("SUBTRACT", f, 0.5)), 0.5, 0.44, 0.0, 1.0)
    lx, ly, lz = lines(x, 0), lines(y, 1), lines(z, 2)
    comb = m.n("ShaderNodeCombineXYZ")
    m.nt.links.new(lx, comb.inputs[0]); m.nt.links.new(ly, comb.inputs[1]); m.nt.links.new(lz, comb.inputs[2])
    m.set(Base_Color=(0.5, 0.5, 0.5), Roughness=0.8)
    m.nt.links.new(comb.outputs[0], m.b.inputs["Emission Color"])
    m.b.inputs["Emission Strength"].default_value = 2.0
    return m.m


def board_material(name, atlas, normal):
    """The serving board: the generated dark oak, with grease rings, knife scars and soot on it."""
    m = NT(name)
    img = m.n("ShaderNodeTexImage")
    img.image = atlas
    img.extension = "EXTEND"
    nimg = m.n("ShaderNodeTexImage")
    nimg.image = normal
    nimg.image.colorspace_settings.name = "Non-Color"
    nmap = m.n("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 0.8
    m.nt.links.new(nimg.outputs["Color"], nmap.inputs["Color"])
    grease = m.maprange(m.noise(m.coord(9.0, (2.0, 5.0, 1.0)), 1.0, 5.0, 0.55), 0.50, 0.66)
    col = m.mix(0.6, img.outputs["Color"], (0.045, 0.03, 0.02), "MULTIPLY")
    col = m.mix(m.math("MULTIPLY", grease, 0.6), col, (0.012, 0.009, 0.007))
    m.set(Base_Color=col, Roughness=m.fmix(grease, 0.55, 0.22), Normal=nmap.outputs[0])
    m.b.inputs["Specular IOR Level"].default_value = 0.4
    return m.m


def make_materials():
    if "mats" in _CACHE:
        return _CACHE["mats"]
    files = _CACHE["mesh"]["files"]
    atlas = bpy.data.images.load(files[0])
    normal = bpy.data.images.load(files[2])
    mats = {}
    mats["board"] = board_material("MAT_h2_feast_board", atlas, normal)
    mats["pig"] = skin_material("MAT_h2_feast_pig", atlas, normal,
                                [(0.27, 0.105, 0.03), (0.15, 0.052, 0.016), (0.075, 0.022, 0.008), (0.016, 0.008, 0.005)], 120.0, 0.4, (0.20, 0.56, 0.55),
                                dict(angle=31.0, pitch=0.042, x0=-0.45, y0=0.14, z0=0.40, z1=0.44, w=0.14, u0=-0.30, u1=0.42), 0.8)
    mats["goose"] = skin_material("MAT_h2_feast_goose", atlas, normal,
                                  [(0.22, 0.10, 0.04), (0.13, 0.058, 0.022), (0.07, 0.03, 0.012), (0.018, 0.010, 0.006)], 190.0, 0.3, (0.24, 0.5, 0.45), None, 0.9)
    _CACHE["mats"] = mats
    return mats




# ------------------------------------------------------------------------------------------------ hand-made geometry
_LAT = {}


def vnoise(p, seed=0, freq=1.0):
    """Smooth value noise in -1..1 at points p (N, 3)."""
    tab = _LAT.get(seed)
    if tab is None:
        tab = np.random.RandomState(seed).uniform(-1, 1, (16, 16, 16)).astype(np.float32)
        _LAT[seed] = tab
    q = np.asarray(p, np.float64) * freq
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3 - 2 * f)
    i0, i1 = i & 15, (i + 1) & 15
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ix = (i1 if dx else i0)[:, 0]
                iy = (i1 if dy else i0)[:, 1]
                iz = (i1 if dz else i0)[:, 2]
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * tab[ix, iy, iz]
    return out


def fbm(p, seed=0, freq=1.0, octaves=3):
    tot, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        tot = tot + amp * vnoise(p, seed + o * 7, freq * 2 ** o)
        norm += amp
        amp *= 0.5
    return tot / norm


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def rotz(V, a):
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return V @ R.T


def rotx(V, a):
    c, s = math.cos(a), math.sin(a)
    return V @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).T


def roty(V, a):
    c, s = math.cos(a), math.sin(a)
    return V @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T


class Soup:
    """Collects vertices, faces, per-face material numbers and per-vertex attributes from several pieces into one mesh."""

    def __init__(self):
        self.V, self.F, self.M, self.A = [], [], [], {}
        self.n = 0

    def add(self, V, F, mat=0, **attrs):
        V = np.asarray(V, np.float64)
        k = len(V)
        self.V.append(V)
        for f in F:
            self.F.append(tuple(i + self.n for i in f))
        self.M.extend([mat] * len(F) if np.isscalar(mat) else list(mat))
        for name in set(attrs) | set(self.A):
            cur = self.A.setdefault(name, [np.zeros(self.n)])
            cur.append(np.asarray(attrs.get(name, np.zeros(k)), np.float64) * np.ones(k))
        self.n += k
        return self

    def arrays(self):
        return np.concatenate(self.V) if self.V else np.zeros((0, 3))

    def build(self, name, mats, cls=None):
        V = self.arrays()
        me = bpy.data.meshes.new(name)
        me.from_pydata(V.tolist(), [], self.F)
        for m in mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", np.asarray(self.M, np.int32)[:len(me.polygons)])
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        for an, parts in self.A.items():
            arr = np.concatenate(parts)
            at = me.attributes.new(an, "FLOAT", "POINT")
            at.data.foreach_set("value", arr.astype(np.float32))
        me.update()
        me.validate(clean_customdata=False)
        return me


def grid_faces(nu, nv, wrap=True, base=0):
    """Quads of an nu x nv vertex grid stored row by row (index = j * nu + i)."""
    F = []
    for j in range(nv - 1):
        for i in range(nu if wrap else nu - 1):
            i2 = (i + 1) % nu
            F.append((base + j * nu + i, base + j * nu + i2, base + (j + 1) * nu + i2, base + (j + 1) * nu + i))
    return F


def revolve(R, Z, nu, phase=0.0, twist=None):
    """A surface of revolution round z. R, Z: the profile top to bottom. Returns V, F with pole vertices where the radius is zero."""
    R, Z = np.asarray(R, float), np.asarray(Z, float)
    th = phase + np.linspace(0, 2 * np.pi, nu, endpoint=False)
    V, F = [], []
    rows = []
    for j in range(len(R)):
        if R[j] <= 1e-9:
            rows.append(("pole", len(V)))
            V.append((0.0, 0.0, Z[j]))
        else:
            rows.append(("ring", len(V)))
            for t in th:
                V.append((R[j] * math.cos(t), R[j] * math.sin(t), Z[j]))
    for j in range(len(R) - 1):
        (ka, a), (kb, b) = rows[j], rows[j + 1]
        for i in range(nu):
            i2 = (i + 1) % nu
            if ka == "pole":
                F.append((a, b + i2, b + i))
            elif kb == "pole":
                F.append((a + i, a + i2, b))
            else:
                F.append((a + i, a + i2, b + i2, b + i))
    return np.array(V), F


def tube(path, radii, seg=6):
    """A tube round a polyline: V, F (open ends capped by points)."""
    path = np.asarray(path, float)
    n = len(path)
    T = np.gradient(path, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    ref = np.array([0, 0, 1.0])
    V = []
    for k in range(n):
        a = np.cross(T[k], ref)
        if np.linalg.norm(a) < 1e-4:
            a = np.cross(T[k], np.array([0, 1.0, 0]))
        a /= np.linalg.norm(a)
        b = np.cross(T[k], a)
        for t in np.linspace(0, 2 * np.pi, seg, endpoint=False):
            V.append(path[k] + radii[k] * (a * math.cos(t) + b * math.sin(t)))
    V.append(path[0] - T[0] * radii[0] * 0.5)
    V.append(path[-1] + T[-1] * radii[-1] * 0.5)
    F = grid_faces(seg, n)
    for i in range(seg):
        F.append((n * seg, (i + 1) % seg, i))
        F.append((n * seg + 1, (n - 1) * seg + i, (n - 1) * seg + (i + 1) % seg))
    return np.array(V), F


def sphere(r, nu=14, nv=10, scale=(1, 1, 1)):
    t = np.linspace(0, np.pi, nv)
    V, F = revolve(r * np.sin(t), r * np.cos(t), nu)
    return V * np.array(scale), F


def leaf_mesh(length, width, curl=0.2, droop=0.2, nu=14, nv=5, rib=0.0015, tipsharp=0.8):
    """A leaf lying along +x from the origin, with its midrib raised. Returns V, F and a 0..1 'along' attribute."""
    u = np.linspace(0, 1, nu)
    v = np.linspace(-1, 1, nv)
    V, A = [], []
    for ui in u:
        w = 0.5 * width * (math.sin(math.pi * ui ** tipsharp) ** 0.85 if ui < 1 else 0.0) * (1.0 - 0.15 * ui)
        for vi in v:
            x = ui * length
            y = vi * w
            z = curl * w * (vi * vi) - droop * length * ui * ui + rib * (1 - abs(vi)) * math.sin(math.pi * min(ui, 1))
            V.append((x, y, z))
            A.append(ui)
    return np.array(V), grid_faces(nv, nu, wrap=False), np.array(A)


# ------------------------------------------------------------------------------------------------ fruit
def apple_geom(rng, size=0.078, nu=44, nv=34, bite=None, cut=False):
    """An apple on its side-less rest: stem up. Returns V, F, face materials (0 skin, 1 flesh), 'flesh' attr. Optionally bitten or cut in half."""
    a = size / 2
    h = size * 0.86
    t = np.linspace(0, np.pi, nv)
    r = a * np.sin(t) * (1 + 0.11 * np.cos(t))
    z = h / 2 * np.cos(t)
    z = z - 0.19 * h * np.exp(-(t / 0.30) ** 2) + 0.07 * h * np.exp(-((np.pi - t) / 0.34) ** 2)
    V, F = revolve(r, z, nu)
    th = np.arctan2(V[:, 1], V[:, 0])
    tt = np.arccos(np.clip((V[:, 2] / (h / 2)), -1, 1))
    V[:, :2] *= (1 + 0.035 * np.cos(5 * th + rng.uniform(0, 6)) * smooth(1.2, 2.6, tt) + 0.02 * np.cos(2 * th + rng.uniform(0, 6)))[:, None]
    n = fbm(V * 22, rng.randint(0, 1000), 1.0, 2)
    V[:, :3] *= (1 + 0.018 * n)[:, None]
    mats = [0] * len(F)
    flesh = np.zeros(len(V))
    if bite is not None:                                          # a bite out of one side
        ang = bite
        c = np.array([a * 0.95 * math.cos(ang), a * 0.95 * math.sin(ang), h * 0.08])
        R = a * 0.50
        d = V - c
        dist = np.linalg.norm(d, axis=1)
        wob = 1 + 0.10 * np.sin(9 * np.arctan2(d[:, 2], d[:, 0] * math.cos(ang) + d[:, 1] * math.sin(ang)))
        inside = dist < R * wob
        V[inside] = c + d[inside] / dist[inside, None] * (R * wob[inside])[:, None]
        flesh[inside] = 1.0
        mats = [1 if flesh[list(f)].min() > 0.5 else 0 for f in F]
    if cut:
        bm = bmesh.new()
        vs = [bm.verts.new(v) for v in V]
        for f, m in zip(F, mats):
            try:
                fc = bm.faces.new([vs[i] for i in f])
                fc.material_index = m
            except ValueError:
                pass
        bm.faces.ensure_lookup_table()
        ang = rng.uniform(0, 6.28)
        nrm = Vector((math.cos(ang), math.sin(ang), 0.0))
        co = Vector((0.0, 0.0, 0.0))
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=co + nrm * (a * 0.05), plane_no=nrm, clear_outer=True)
        edges = [e for e in bm.edges if e.is_boundary]
        res = bmesh.ops.holes_fill(bm, edges=edges, sides=0)
        for f in res["faces"]:
            f.material_index = 1
        bm.verts.ensure_lookup_table()
        V2 = np.array([v.co[:] for v in bm.verts])
        flesh = np.array([1.0 if abs((Vector(v.co)).dot(nrm) - a * 0.05) < 1e-5 else 0.0 for v in bm.verts])
        F2 = [tuple(v.index for v in f.verts) for f in bm.faces]
        mats = [f.material_index for f in bm.faces]
        bm.free()
        V, F = V2, F2
    V[:, 2] -= V[:, 2].min()
    return V, F, mats, flesh


def stem_geom(rng, base, length=0.022, r0=0.0017, bend=0.6):
    k = np.linspace(0, 1, 7)
    d = np.array([math.cos(rng.uniform(0, 6.28)), math.sin(rng.uniform(0, 6.28)), 0]) * bend
    path = np.array([base + np.array([d[0] * x * x * length * 0.6, d[1] * x * x * length * 0.6, x * length]) for x in k])
    return tube(path, r0 * (1 - 0.35 * k) + 0.0004, 6)


def pear_geom(rng, height=0.125, rb=0.040, nu=40, nv=38, cut=False):
    s = np.linspace(0, 1, nv)
    prof = rb * (np.sin(np.pi * s) ** 0.55) * (1 - 0.60 * s ** 1.3)
    prof[0] = prof[-1] = 0
    z = s * height
    R = prof[::-1]
    Z = z[::-1]
    V, F = revolve(R, Z, nu)
    th = np.arctan2(V[:, 1], V[:, 0])
    V[:, 0] += 0.010 * (V[:, 2] / height) ** 2.2                    # the neck leans
    V[:, :2] *= (1 + 0.02 * np.cos(3 * th + rng.uniform(0, 6)))[:, None]
    n = fbm(V * 18, rng.randint(0, 1000), 1.0, 2)
    V *= (1 + 0.02 * n)[:, None]
    mats = [0] * len(F)
    flesh = np.zeros(len(V))
    if cut:
        bm = bmesh.new()
        vs = [bm.verts.new(v) for v in V]
        for f in F:
            try:
                bm.faces.new([vs[i] for i in f])
            except ValueError:
                pass
        ang = rng.uniform(0, 6.28)
        nrm = Vector((math.cos(ang), math.sin(ang), 0.0))
        bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), plane_co=Vector((0.012, 0, 0)), plane_no=nrm, clear_outer=True)
        res = bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0)
        for f in res["faces"]:
            f.material_index = 1
        bm.verts.ensure_lookup_table()
        flesh = np.array([1.0 if abs(Vector(v.co).dot(nrm) - Vector((0.012, 0, 0)).dot(nrm)) < 1e-5 else 0.0 for v in bm.verts])
        V = np.array([v.co[:] for v in bm.verts])
        F = [tuple(v.index for v in f.verts) for f in bm.faces]
        mats = [f.material_index for f in bm.faces]
        bm.free()
    return V, F, mats, flesh


def fruit_leaf(rng, length=0.07):
    V, F, A = leaf_mesh(length, length * 0.42, curl=0.35, droop=0.18, nu=16, nv=5, rib=0.0012)
    F = [f[::-1] for f in F]
    return V, F, A


def grape_bunch(rng, n_target=52, rmean=0.0118, shrivel=3, length=0.19):
    """A bunch hung from a woody stem: grapes of different sizes packed into a tapering cone round a branching rachis, each on its own thin stalk.
    The bunch hangs along -x from the cap stalk. Returns the stem soup and the grape soup."""
    stem = Soup()
    gr = Soup()
    main_n = 10
    ts = np.linspace(0, 1, main_n)
    main = np.array([[-length * t, 0.010 * math.sin(2.6 * t + 0.4), -0.010 * t] for t in ts])
    V, F = tube(main, np.linspace(0.0030, 0.0010, main_n), 6)
    stem.add(V, F, 0, grain=np.zeros(len(V)))
    cap = np.array([[0.0, 0, 0], [0.012, 0.004, 0.012], [0.02, 0.0, 0.030], [0.022, -0.004, 0.044]])
    V, F = tube(cap, [0.0036, 0.0031, 0.0027, 0.0022], 6)
    stem.add(V, F, 0, grain=np.zeros(len(V)))
    centres, radii = [], []
    env = lambda t: (0.020 + 0.038 * math.sin(math.pi * min(0.18 + 0.82 * t, 1.0)) ** 0.9) * (1 - 0.65 * t ** 2.5)
    tries = 0
    while len(centres) < n_target and tries < 4000:
        tries += 1
        t = rng.random() ** 0.85
        ang = rng.uniform(0, 6.2832)
        rc = env(t) * math.sqrt(rng.random())
        axis = main[min(int(t * (main_n - 1)), main_n - 1)]
        c = axis + np.array([0.0, rc * math.cos(ang), rc * math.sin(ang) - 0.004])
        r = rmean * rng.uniform(0.78, 1.14)
        if all(np.linalg.norm(c - c2) > 0.96 * (r + r2) for c2, r2 in zip(centres, radii)):
            centres.append(c)
            radii.append(r)
    for c, r in zip(centres, radii):                                        # a stalk from each grape in to the rachis, with a kink
        k = min(max(int(-c[0] / length * (main_n - 1) + 0.5), 0), main_n - 1)
        a = main[k]
        mid = (a + c) / 2 + np.array([0.0, 0.0006, 0.0008])
        V, F = tube(np.array([a, mid, c]), [0.0011, 0.0009, 0.0008], 4)
        stem.add(V, F, 0, grain=np.zeros(len(V)))
    order = np.arange(len(centres))
    rng.shuffle(order)
    shr = set(order[:shrivel].tolist())
    for k, (c, r) in enumerate(zip(centres, radii)):
        e = rng.uniform(1.0, 1.26)
        V, F = sphere(r, 18, 12, (1, 1, e))
        V = rotz(roty(V, rng.uniform(-0.6, 0.6)), rng.uniform(0, 6.28))
        isshr = k in shr
        if isshr:
            n = fbm(V * 190, rng.randint(0, 1000), 1.0, 2)
            V = V * 0.80 * (1 + 0.16 * n)[:, None]
        V = V + c
        gr.add(V, F, 0, shrivel=np.full(len(V), 1.0 if isshr else 0.0))
    return stem, gr, centres, radii


def loose_grape(rng, shr=False):
    r = 0.0102 * rng.uniform(0.85, 1.1)
    V, F = sphere(r, 16, 11, (1, 1, rng.uniform(1.0, 1.25)))
    if shr:
        V = V * 0.78 * (1 + 0.16 * fbm(V * 190, rng.randint(0, 1000), 1.0, 2))[:, None]
    V = V.copy()
    V = rotz(roty(V, rng.uniform(-0.5, 0.5)), rng.uniform(0, 6.28))
    return V, F


# ------------------------------------------------------------------------------------------------ herbs
def rosemary_sprig(rng, length=0.22, curve=0.25):
    """A woody stem set with narrow needles in a spiral: V, F, attr 'along'."""
    nn = int(length / 0.0026)
    t = np.linspace(0, 1, nn)
    ph = rng.uniform(0, 6.28)
    bend = curve * rng.choice([-1, 1])
    path = np.stack([t * length * np.cos(bend * t), t * length * np.sin(bend * t) * 0.5, 0.004 * np.sin(t * 5 + ph) + 0.006 * t * t], 1)
    V = []
    F = []
    A = []
    sv, sf = tube(path[::3], np.linspace(0.0016, 0.0007, len(path[::3])), 5)
    stem_V, stem_F = sv, sf
    ang = rng.uniform(0, 6.28)
    for k in range(nn):
        pk = path[k]
        tk = path[min(k + 1, nn - 1)] - path[max(k - 1, 0)]
        tk /= np.linalg.norm(tk) + 1e-9
        side = np.cross(tk, np.array([0, 0, 1.0]))
        side /= np.linalg.norm(side) + 1e-9
        up = np.cross(side, tk)
        for q in range(3):
            ang += 2.39996 + rng.uniform(-0.2, 0.2)
            dirn = np.cos(ang) * side + np.sin(ang) * up
            L = (0.015 + 0.010 * math.sin(math.pi * min(t[k] * 1.1, 1.0))) * rng.uniform(0.8, 1.15) * (1 - 0.5 * t[k] ** 3)
            axis = tk * 0.55 + dirn * 0.85
            axis /= np.linalg.norm(axis)
            wv = np.cross(axis, tk)
            wv /= np.linalg.norm(wv) + 1e-9
            wv = wv * 0.00115
            b = len(V)
            p0 = pk
            p1 = pk + axis * L * 0.5 + dirn * 0.0006
            p2 = pk + axis * L + dirn * 0.0016 + tk * 0.002
            V += [p0 - wv * 0.6, p0 + wv * 0.6, p1 - wv, p1 + wv, p2]
            F += [(b, b + 1, b + 3, b + 2), (b + 2, b + 3, b + 4)]
            A += [t[k]] * 5
    V = np.array(V)
    return np.array(stem_V), stem_F, V, F, np.array(A)


def bay_leaf(rng, length=0.085):
    V, F, A = leaf_mesh(length, length * 0.32, curl=0.6, droop=rng.uniform(0.0, 0.10), nu=18, nv=5, rib=0.0016, tipsharp=0.62)
    F = [f[::-1] for f in F]
    return V, F, A


# ------------------------------------------------------------------------------------------------ bread
def loaf_geom(rng, L=0.40, Wd=0.20, H=0.115, slashes=((0.55, 3),), tear=None, nu=160, nv=150, wide_ends=0.75):
    """A baked loaf lying along x with its underside near z = 0: a floury, slashed crust. tear = position along the loaf (-0.5..0.5 of L) where it was broken off.
    Returns V, F, face materials (0 crust, 1 crumb) and the point attributes slash (the opened cut), ridge (the dark baked lips beside it)."""
    phi = np.linspace(0, np.pi, nv)
    th = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    jmax = nv
    if tear is not None:
        jmax = int(np.searchsorted(-np.cos(phi), -(2 * tear / L)))        # rings past the break are dropped
        jmax = max(10, min(jmax, nv - 2))
    rows = []
    V = []
    Vp = []
    for j in range(jmax):
        sp = math.sin(phi[j])
        x = (L / 2) * math.cos(phi[j])
        if j == 0 or (j == nv - 1 and jmax == nv):
            V.append((x, 0.0, 0.0))
            rows.append(("pole", len(V) - 1))
            continue
        rows.append(("ring", len(V)))
        w = (Wd / 2) * sp ** wide_ends
        hh = H * sp ** 0.8
        for t in th:
            sn = math.sin(t)
            fl = 0.22 + 0.78 * (0.5 + 0.5 * math.tanh(sn * 4.0))
            V.append((x, w * math.cos(t), hh * sn * fl))
    V = np.array(V)
    top = np.clip(V[:, 2] / H, 0, 1)
    # oven spring bulge
    V[:, 2] += 0.12 * H * top * (1 - (V[:, 0] / (L / 2)) ** 2)
    slash = np.zeros(len(V))
    ridge = np.zeros(len(V))
    dz = np.zeros(len(V))
    for alpha, count in slashes:
        for sgn in ((1,) if not isinstance(alpha, tuple) else (1, -1)):
            al = alpha * sgn if not isinstance(alpha, tuple) else alpha[0] * sgn
            xs = np.linspace(-0.30 * L, 0.30 * L, count) if count > 1 else np.array([0.0])
            for xk in xs:
                dl = (V[:, 0] - xk) * math.sin(al) - V[:, 1] * math.cos(al)
                tt = (V[:, 0] - xk) * math.cos(al) + V[:, 1] * math.sin(al)
                m = smooth(0.45 * Wd, 0.30 * Wd, np.abs(tt)) * smooth(0.25, 0.55, top)
                valley = np.exp(-(dl / 0.0052) ** 2)
                lip = np.exp(-((np.abs(dl) - 0.0125) / 0.0062) ** 2) * (1 + 0.45 * np.sign(dl))
                swell = np.exp(-(dl / 0.030) ** 2)
                dz += m * (-0.0075 * valley + 0.0105 * lip + 0.0045 * swell)
                slash = np.maximum(slash, m * valley)
                ridge = np.maximum(ridge, m * np.exp(-((np.abs(dl) - 0.0125) / 0.0072) ** 2))
    V[:, 2] += dz
    n = fbm(V * 30, rng.randint(0, 1000), 1.0, 3)
    V[:, :3] *= (1 + 0.012 * n)[:, None]
    V[:, 1] += 0.006 * fbm(V * 5, rng.randint(0, 1000), 1.0, 2)
    F = []
    for j in range(jmax - 1):
        (ka, a), (kb, b) = rows[j], rows[j + 1]
        for i in range(nu):
            i2 = (i + 1) % nu
            if ka == "pole":
                F.append((a, b + i, b + i2))
            elif kb == "pole":
                F.append((a + i, b, a + i2))
            else:
                F.append((a + i, b + i, b + i2, a + i2))
    mats = [0] * len(F)
    if jmax < nv:                                                  # the break: a ragged cap of open crumb
        base = (rows[jmax - 1][1])
        ring = V[base:base + nu]
        ctr = ring.mean(0)
        K = 9
        cap_v, cap_f = [], []
        n0 = len(V)
        rings_idx = [list(range(base, base + nu))]
        for k in range(1, K):
            f = 1 - k / K
            for i in range(nu):
                p = ctr + (ring[i] - ctr) * f
                cap_v.append(p)
            rings_idx.append(list(range(n0 + (k - 1) * nu, n0 + k * nu)))
        cap_v.append(ctr)
        rings_idx.append([n0 + (K - 1) * nu])
        for k in range(K - 1):
            for i in range(nu):
                i2 = (i + 1) % nu
                F.append((rings_idx[k][i], rings_idx[k][i2], rings_idx[k + 1][i2], rings_idx[k + 1][i]))
                mats.append(1)
        for i in range(nu):
            i2 = (i + 1) % nu
            F.append((rings_idx[K - 1][i], rings_idx[K - 1][i2], rings_idx[K][0]))
            mats.append(1)
        cap_v = np.array(cap_v)
        V = np.concatenate([V, cap_v])
        slash = np.concatenate([slash, np.zeros(len(cap_v))])
        ridge = np.concatenate([ridge, np.zeros(len(cap_v))])
        cap_idx = np.arange(base, base + nu).tolist() + list(range(n0, len(V)))
        cv = V[cap_idx]
        rip = fbm(cv[:, [1, 2, 1]] * 22, rng.randint(0, 1000), 1.0, 3)
        rip2 = fbm(cv[:, [2, 1, 0]] * 60, rng.randint(0, 1000), 1.0, 2)
        dist = np.linalg.norm(cv[:, 1:] - ctr[1:], axis=1)
        edge_w = smooth(0.0, 0.03, dist.max() - dist)
        V[cap_idx, 0] += 0.020 * rip * (0.4 + 0.6 * edge_w) + 0.004 * rip2 - 0.012 * (1 - edge_w) * (0.5 + 0.5 * rip)
        # the crust just behind the break is pulled forward in ragged teeth
        for j in range(max(1, jmax - 6), jmax - 1):
            b2 = rows[j][1]
            V[b2:b2 + nu, 0] += 0.004 * (jmax - j) / 6 * fbm(V[b2:b2 + nu] * 40, 3, 1.0, 2)
    V = np.array(V)
    return V, F, mats, slash, ridge


def crumbs(rng, n, area, rmax=0.0045):
    """Small broken bits scattered over (cx, cy, rx, ry): V, F, per-face material (0 crust, 1 crumb)."""
    S = Soup()
    for k in range(n):
        r = rmax * rng.uniform(0.25, 1.0) ** 1.4
        V, F = sphere(r, 7, 5, (rng.uniform(0.8, 1.4), rng.uniform(0.7, 1.2), rng.uniform(0.35, 0.7)))
        V = rotz(V, rng.uniform(0, 6.28))
        V = V * (1 + 0.25 * np.array([[rng.uniform(-1, 1) for _ in range(3)] for _ in range(len(V))]))
        ang, rad = rng.uniform(0, 6.28), math.sqrt(rng.random())
        V[:, 0] += area[0] + area[2] * rad * math.cos(ang)
        V[:, 1] += area[1] + area[3] * rad * math.sin(ang)
        V[:, 2] -= V[:, 2].min()
        S.add(V, F, rng.choice([0, 1]))
    return S


# ------------------------------------------------------------------------------------------------ the raised pie
def pie_geom(rng, Rb=0.098, H=0.108, gap_deg=58.0, gap_at=-1.5708, n_flute=46, leaves=6, nth=230):
    """A hand-raised pie: bulging wall, pinched and crimped rim, a lid with a vent and leaf-shaped cut-outs, pastry leaves laid on it, and one slice taken
    out so the crust, the meat and the jelly show. Faces: 0 crust outside, 1 crust cut, 2 meat, 3 jelly. Attributes: crimp, rim."""
    S = Soup()
    gap = math.radians(gap_deg)
    th0, th1 = gap_at + gap / 2, gap_at - gap / 2 + 2 * math.pi
    th = np.linspace(th0, th1, nth + 1)

    def flute(t, phase=0.0):
        return np.abs(np.sin(n_flute * t / 2 + phase)) ** 0.75

    # outer surface profile (r, z): wall, rim band, lid out to the vent
    wz = np.linspace(0.0, H - 0.014, 9)
    wr = Rb * (1 + 0.040 * np.sin(np.pi * wz / H)) + 0.008 * np.exp(-(wz / 0.009) ** 2)
    rim = [(Rb * 1.016 + 0.004, H - 0.010), (Rb * 1.016 + 0.012, H - 0.003), (Rb * 1.016 + 0.010, H + 0.005), (Rb * 1.016 + 0.000, H + 0.012)]
    prof = [(r, z, 0.0) for r, z in zip(wr, wz)] + [(r, z, 1.0) for r, z in rim]
    lid_r = np.linspace(Rb * 1.016 - 0.008, 0.024, 38)
    for r in lid_r:
        zz = H + 0.012 + 0.022 * (1 - (r / (Rb * 1.016)) ** 2) + 0.0
        prof.append((r, zz, 0.0))
    prof = np.array(prof)
    # holes in the lid: leaf-shaped cut-outs
    skip = np.zeros((len(prof) - 1, nth), bool)
    lid0 = len(wz) + len(rim) - 1
    for k in range(lid0, len(prof) - 1):
        r = 0.5 * (prof[k, 0] + prof[k + 1, 0])
        for q in range(leaves):
            ang = gap_at + math.pi / leaves * (1 + 2 * q) + 0.0
            r1, r2 = 0.036, 0.074
            if r1 < r < r2:
                wcut = 0.0125 * math.sin(math.pi * (r - r1) / (r2 - r1)) ** 0.8
                for i in range(nth):
                    tm = 0.5 * (th[i] + th[i + 1])
                    d = ((tm - ang + math.pi) % (2 * math.pi)) - math.pi
                    if abs(d) * r < wcut:
                        skip[k, i] = True
    # vertices
    nrow = len(prof)
    V = np.zeros((nrow, nth + 1, 3))
    crimp = np.zeros((nrow, nth + 1))
    fl_o = flute(th)
    for k in range(nrow):
        r, z, isrim = prof[k]
        rr = r * np.ones_like(th)
        zz = z * np.ones_like(th)
        if isrim > 0.5 or (len(wz) - 1 <= k <= lid0 + 2):
            amp = 0.0042 if k < lid0 + 1 else 0.0030 * (1 - (k - lid0) / 3)
            rr = rr + amp * (fl_o ** 0.8 - 0.55)
            crimp[k] = fl_o
        n = fbm(np.stack([th * 6, rr * 40, zz * 40], 1), 5 + int(k), 1.0, 2)
        rr = rr + 0.0014 * n
        zz = zz + 0.0012 * n
        V[k, :, 0] = rr * np.cos(th)
        V[k, :, 1] = rr * np.sin(th)
        V[k, :, 2] = zz
    Vf = V.reshape(-1, 3)
    F, M = [], []
    for k in range(nrow - 1):
        for i in range(nth):
            if skip[k, i]:
                continue
            a = k * (nth + 1) + i
            F.append((a, a + 1, a + (nth + 1) + 1, a + (nth + 1)))
    attr_crimp = crimp.reshape(-1)
    # the lid's cut edges: a skirt down into the pie
    skirt_v, skirt_f = [], []
    base = len(Vf)

    def vid(k, i):
        return k * (nth + 1) + i

    for k in range(lid0, len(prof) - 1):
        for i in range(nth):
            if not skip[k, i]:
                continue
            for (ka, ia, kb, ib) in ((k, i, k, i + 1), (k + 1, i, k + 1, i + 1), (k, i, k + 1, i), (k, i + 1, k + 1, i + 1)):
                kn = {(k, i, k, i + 1): (k - 1, i), (k + 1, i, k + 1, i + 1): (k + 1, i), (k, i, k + 1, i): (k, i - 1), (k, i + 1, k + 1, i + 1): (k, i + 1)}[(ka, ia, kb, ib)]
                ok = 0 <= kn[0] < len(prof) - 1 and 0 <= kn[1] < nth and not skip[kn[0], kn[1]]
                if ok:
                    p, q = Vf[vid(ka, ia)], Vf[vid(kb, ib)]
                    n0 = base + len(skirt_v)
                    skirt_v += [p, q, q - np.array([0, 0, 0.005]), p - np.array([0, 0, 0.005])]
                    skirt_f.append((n0, n0 + 1, n0 + 2, n0 + 3))
    S.add(Vf, F, 0, crimp=attr_crimp)
    if skirt_v:
        S.add(np.array(skirt_v), [tuple(i - base for i in f) for f in skirt_f], 0, crimp=np.zeros(len(skirt_v)))
    # inner offset polyline for the cut cross-sections (crust thickness)
    out_pts = prof[:, :2]
    tang = np.gradient(out_pts, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    inward = np.stack([-tang[:, 1], tang[:, 0]], 1)            # to the left of the path, which is the inside of the shell
    thick = np.where(np.arange(len(prof)) <= lid0, 0.0115, 0.0085)
    in_pts = out_pts + inward * thick[:, None]
    for plane_th in (th0, th1):
        c, s = math.cos(plane_th), math.sin(plane_th)
        Vp, Fp = [], []

        def P3(r, z):
            return (r * c, r * s, z)

        for k in range(len(prof) - 1):
            n0 = len(Vp)
            Vp += [P3(*out_pts[k]), P3(*out_pts[k + 1]), P3(*in_pts[k + 1]), P3(*in_pts[k])]
            Fp.append((n0, n0 + 1, n0 + 2, n0 + 3) if plane_th == th0 else (n0 + 3, n0 + 2, n0 + 1, n0))
        S.add(np.array(Vp), Fp, 1, crimp=np.zeros(len(Vp)))
        # inside the crust wall: meat and jelly, as bands
        r_in = in_pts[:len(wz), 0].min() - 0.001
        zf = H - 0.012
        bands = [(0.008, zf - 0.016, 2), (zf - 0.016, zf, 3)]
        Vp, Fp, Mp = [], [], []
        for (z0, z1, m) in bands:
            n0 = len(Vp)
            Vp += [P3(0.0, z0), P3(r_in, z0), P3(r_in, z1), P3(0.0, z1)]
            Fp.append((n0, n0 + 1, n0 + 2, n0 + 3) if plane_th == th0 else (n0 + 3, n0 + 2, n0 + 1, n0))
            Mp.append(m)
        S.add(np.array(Vp), Fp, Mp, crimp=np.zeros(len(Vp)))
    # the floor of the gap, and the filling's top (seen through the vent and cut-outs)
    nr = 10
    rr = np.linspace(0.0, r_in, nr)
    for z0, mat, jag in ((0.008, 1, 0.0), (zf, 3, 0.0018)):
        Vd = np.zeros((nr, nth + 1, 3))
        for k in range(nr):
            Vd[k, :, 0] = rr[k] * np.cos(th)
            Vd[k, :, 1] = rr[k] * np.sin(th)
            Vd[k, :, 2] = z0 + jag * fbm(np.stack([rr[k] * np.cos(th) * 30, rr[k] * np.sin(th) * 30, np.full(nth + 1, 1.0)], 1), 91, 1.0, 2)
        Fd = [(k * (nth + 1) + i, k * (nth + 1) + i + 1, (k + 1) * (nth + 1) + i + 1, (k + 1) * (nth + 1) + i) for k in range(nr - 1) for i in range(nth)]
        S.add(Vd.reshape(-1, 3), Fd, mat, crimp=np.zeros(nr * (nth + 1)))
    # pastry leaves laid on the lid between the cut-outs, and a rolled rim round the vent
    for q in range(leaves):
        ang = gap_at + math.pi / leaves * (2 * q) + 0.0
        if abs(((ang - gap_at + math.pi) % (2 * math.pi)) - math.pi) < gap / 2 + 0.12:
            continue
        lv, lf, la = leaf_mesh(0.034, 0.015, curl=0.4, droop=0.0, nu=10, nv=5, rib=0.0010)
        lf = [f[::-1] for f in lf]
        r_pos = 0.063
        zl = H + 0.012 + 0.022 * (1 - (r_pos / (Rb * 1.016)) ** 2) + 0.0035
        lv = rotz(lv, ang)
        lv = lv + np.array([r_pos * math.cos(ang), r_pos * math.sin(ang), zl])
        S.add(lv, lf, 0, crimp=np.zeros(len(lv)))
    return S


# ------------------------------------------------------------------------------------------------ materials of the hand-made things
def _flat(m, v):
    return v


def mat_loaf_crust():
    m = NT("MAT_h2_feast_crust")
    n1 = m.noise(m.coord(6.0, (1, 2, 3)), 1.0, 6.0, 0.6, 0.6)
    n2 = m.noise(m.coord(30.0, (4, 1, 7)), 1.0, 5.0, 0.65)
    n3 = m.noise(m.coord(110.0, (2, 9, 1)), 1.0, 3.0, 0.6)
    slash = m.attr("slash")
    ridge = m.attr("ridge")
    blis = m.noise(m.coord(22.0, (8, 3, 5)), 1.0, 4.0, 0.7, 0.4)                          # large soft blisters
    base = m.ramp(m.math("ADD", m.math("MULTIPLY", n1, 0.9), m.math("MULTIPLY", n2, 0.35)),
                  [(0.30, (0.040, 0.016, 0.007)), (0.48, (0.10, 0.042, 0.016)), (0.66, (0.20, 0.09, 0.032)), (0.84, (0.30, 0.15, 0.058))])
    col = m.mix(m.math("MULTIPLY", m.maprange(blis, 0.58, 0.78), 0.55), base, (0.34, 0.17, 0.065))   # blisters blanch where they puffed
    nrm_up = m.sep(m.geo("Normal"))[2]
    flour = m.math("MULTIPLY", m.maprange(m.noise(m.coord(9.0, (8, 3, 1)), 1.0, 6.0, 0.6, 0.5), 0.47, 0.64), m.maprange(nrm_up, 0.1, 0.7))
    flour = m.math("MAXIMUM", flour, m.math("MULTIPLY", m.maprange(n3, 0.62, 0.72), 0.55))
    col = m.mix(m.math("MULTIPLY", flour, 0.85), col, (0.52, 0.47, 0.38))                 # flour dusted on top, thickest on the tops of the swells
    col = m.mix(m.math("MULTIPLY", ridge, 0.9), col, (0.035, 0.014, 0.006))                # dark baked lips
    col = m.mix(m.math("MULTIPLY", slash, 0.85), col, (0.46, 0.29, 0.13))                 # the cut, opened pale
    h = m.math("ADD", m.math("MULTIPLY", blis, 0.9), m.math("MULTIPLY", n3, 0.8))
    h = m.math("ADD", h, m.math("MULTIPLY", n2, 0.5))
    nrm = m.bump(h, 1.1, 0.0035)
    rough = m.fmix(flour, 0.7, 0.96)
    rough = m.fmix(m.math("MULTIPLY", ridge, 0.7), rough, 0.5)
    m.set(Base_Color=col, Roughness=rough, Normal=nrm)
    m.b.inputs["Specular IOR Level"].default_value = 0.2
    return m.m


def mat_loaf_crumb():
    m = NT("MAT_h2_feast_crumb")
    pores = m.vor(m.coord(120.0), 1.0, "F1", 1.0)
    d = pores.outputs["Distance"]
    big = m.noise(m.coord(26.0, (3, 3, 3)), 1.0, 4.0, 0.55)
    holes = m.maprange(d, 0.0, 0.42, 1.0, 0.0)
    d = m.math("MULTIPLY", d, 0.45)
    col = m.mix(m.math("MULTIPLY", holes, 0.55), (0.50, 0.35, 0.17), (0.16, 0.085, 0.035))
    col = m.mix(m.math("MULTIPLY", m.maprange(big, 0.4, 0.7), 0.5), col, (0.34, 0.20, 0.08))   # toasting/dry bands
    h = m.math("ADD", m.math("MULTIPLY", d, 1.0), m.math("MULTIPLY", big, 0.5))
    nrm = m.bump(h, 1.4, 0.004)
    m.set(Base_Color=col, Roughness=0.93, Normal=nrm)
    m.b.inputs["Sheen Weight"].default_value = 0.4
    return m.m


def mat_apple_skin():
    m = NT("MAT_h2_feast_apple")
    r = m.rnd()
    x, y, z = m.sep(m.coord(1.0))
    streak = m.noise(m.coord((11.0, 11.0, 2.2), (m.math('MULTIPLY', r, 17.0), 2, 1)), 1.0, 5.0, 0.6)
    p1 = m.ramp(streak, [(0.3, (0.075, 0.012, 0.010)), (0.55, (0.23, 0.045, 0.03)), (0.8, (0.30, 0.16, 0.045))])     # crimson, streaked
    p2 = m.ramp(streak, [(0.3, (0.14, 0.12, 0.025)), (0.6, (0.30, 0.17, 0.04)), (0.85, (0.30, 0.075, 0.03))])         # green-gold, blushed
    p3 = m.ramp(streak, [(0.3, (0.050, 0.008, 0.008)), (0.6, (0.13, 0.022, 0.018)), (0.9, (0.22, 0.07, 0.03))])      # dark russet red
    sel1 = m.maprange(r, 0.40, 0.46)
    sel2 = m.maprange(r, 0.70, 0.76)
    col = m.mix(sel1, p1, p2)
    col = m.mix(sel2, col, p3)
    spk = m.vor(m.coord(260.0), 1.0, "F1", 1.0)
    dots = m.maprange(spk.outputs["Distance"], 0.14, 0.07, 0.0, 1.0)
    col = m.mix(m.math("MULTIPLY", dots, 0.5), col, (0.36, 0.30, 0.15))                       # lenticels
    bruise = m.maprange(m.noise(m.coord(9.0, (m.math('MULTIPLY', r, 31.0), 4, 2)), 1.0, 3.0, 0.6), 0.60, 0.72)
    col = m.mix(m.math("MULTIPLY", bruise, 0.75), col, (0.060, 0.032, 0.018))                 # a bruise, dull and brown
    topz = m.maprange(z, 0.045, 0.075)
    col = m.mix(m.math("MULTIPLY", topz, 0.25), col, (0.10, 0.06, 0.02))
    rough = m.fmix(bruise, 0.30, 0.62)
    h = m.math("MULTIPLY", m.noise(m.coord(40.0), 1.0, 3.0, 0.5), 0.3)
    nrm = m.bump(h, 0.3, 0.002)
    m.set(Base_Color=col, Roughness=rough, Normal=nrm)
    m.b.inputs["Coat Weight"].default_value = 0.04
    m.b.inputs["Coat Roughness"].default_value = 0.4
    m.b.inputs["Subsurface Weight"].default_value = 0.05
    m.b.inputs["Subsurface Radius"].default_value = (0.5, 0.3, 0.15)
    m.b.inputs["Subsurface Scale"].default_value = 0.004
    return m.m


def mat_flesh():
    m = NT("MAT_h2_feast_flesh")
    x, y, z = m.sep(m.coord(1.0))
    r = m.rnd()
    ox = m.noise(m.coord(24.0, (m.math('MULTIPLY', r, 23.0), 1, 2)), 1.0, 4.0, 0.55)
    col = m.mix(m.maprange(ox, 0.45, 0.70, 0.0, 0.85), (0.48, 0.42, 0.24), (0.20, 0.11, 0.04))     # cream going brown where it has stood
    rad = m.math("POWER", m.math("ADD", m.math("MULTIPLY", x, x), m.math("MULTIPLY", y, y)), 0.5)
    core = m.maprange(rad, 0.016, 0.010, 0.0, 1.0)
    col = m.mix(m.math("MULTIPLY", core, 0.8), col, (0.10, 0.065, 0.03))
    grain = m.noise(m.coord(70.0), 1.0, 3.0, 0.6)
    nrm = m.bump(grain, 0.25, 0.002)
    m.set(Base_Color=col, Roughness=0.34, Normal=nrm)
    m.b.inputs["Subsurface Weight"].default_value = 0.25
    m.b.inputs["Subsurface Radius"].default_value = (0.7, 0.5, 0.3)
    m.b.inputs["Subsurface Scale"].default_value = 0.006
    return m.m


def mat_pear_skin():
    m = NT("MAT_h2_feast_pear")
    r = m.rnd()
    x, y, z = m.sep(m.coord(1.0))
    n = m.noise(m.coord((8.0, 8.0, 3.0), (m.math('MULTIPLY', r, 19.0), 3, 1)), 1.0, 5.0, 0.6)
    base = m.ramp(n, [(0.3, (0.20, 0.16, 0.025)), (0.55, (0.34, 0.22, 0.035)), (0.8, (0.36, 0.14, 0.03))])
    base = m.mix(m.maprange(r, 0.6, 0.9), base, (0.20, 0.17, 0.03))
    russet = m.maprange(m.noise(m.coord(14.0, (m.math('MULTIPLY', r, 29.0), 1, 3)), 1.0, 5.0, 0.6), 0.55, 0.72)
    ends = m.math("MAXIMUM", m.maprange(z, 0.075, 0.115), m.maprange(z, 0.025, 0.0))
    col = m.mix(m.math("MAXIMUM", m.math("MULTIPLY", russet, 0.55), m.math("MULTIPLY", ends, 0.8)), base, (0.13, 0.065, 0.022))
    spk = m.vor(m.coord(240.0), 1.0, "F1", 1.0)
    dots = m.maprange(spk.outputs["Distance"], 0.16, 0.08, 0.0, 1.0)
    col = m.mix(m.math("MULTIPLY", dots, 0.8), col, (0.075, 0.04, 0.02))                      # brown speckles
    bruise = m.maprange(m.noise(m.coord(8.0, (m.math('MULTIPLY', r, 13.0), 9, 2)), 1.0, 3.0, 0.6), 0.62, 0.76)
    col = m.mix(m.math("MULTIPLY", bruise, 0.7), col, (0.055, 0.035, 0.015))
    nrm = m.bump(m.noise(m.coord(55.0), 1.0, 3.0, 0.5), 0.35, 0.002)
    m.set(Base_Color=col, Roughness=m.fmix(m.math("MAXIMUM", russet, bruise), 0.56, 0.8), Normal=nrm)
    m.b.inputs["Subsurface Weight"].default_value = 0.05
    m.b.inputs["Subsurface Scale"].default_value = 0.004
    return m.m


def mat_grape():
    m = NT("MAT_h2_feast_grape")
    shr = m.attr("shrivel")
    n = m.noise(m.coord(40.0), 1.0, 4.0, 0.6)
    fac = m.geo("Normal")
    lw = m.n("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    bloom = m.math("MULTIPLY", m.maprange(m.noise(m.coord(34.0, (3, 5, 1)), 1.0, 5.0, 0.55), 0.42, 0.70), 0.7)
    thumb = m.maprange(m.noise(m.coord(8.0, (9, 2, 7)), 1.0, 3.0, 0.5), 0.62, 0.72)                  # where a thumb rubbed the bloom away
    bl = m.math("MULTIPLY", bloom, m.math("SUBTRACT", 1.0, thumb))
    base = m.mix(m.math("MULTIPLY", n, 0.3), (0.038, 0.008, 0.030), (0.020, 0.005, 0.020))
    col = m.mix(m.math("MULTIPLY", bl, 0.42), base, (0.115, 0.095, 0.15))
    col = m.mix(shr, col, (0.024, 0.010, 0.016))
    wr = m.vor(m.coord(210.0), 1.0, "F1", 1.0)
    h = m.math("ADD", m.math("MULTIPLY", n, 0.25), m.math("MULTIPLY", wr.outputs["Distance"], 0.8))
    nrm = m.bump(m.math("MULTIPLY", h, shr), 0.9, 0.003)
    rough = m.fmix(bl, 0.16, 0.50)
    rough = m.fmix(shr, rough, 0.62)
    m.set(Base_Color=col, Roughness=rough, Normal=nrm)
    m.b.inputs["Specular IOR Level"].default_value = 0.5
    return m.m


def mat_wood(name, c1, c2, rough=0.6, grain=(2.0, 60.0, 60.0)):
    m = NT(name)
    n = m.noise(m.coord(grain), 1.0, 5.0, 0.55)
    col = m.ramp(n, [(0.35, c1), (0.7, c2)])
    m.set(Base_Color=col, Roughness=rough, Normal=m.bump(n, 0.4, 0.002))
    return m.m


def mat_leaf_green(name, c1, c2, rib=(0.1, 0.12, 0.04)):
    m = NT(name)
    x, y, z = m.sep(m.coord(1.0))
    n = m.noise(m.coord(60.0), 1.0, 4.0, 0.55)
    col = m.mix(m.math("MULTIPLY", n, 0.7), c1, c2)
    midrib = m.maprange(m.math("ABSOLUTE", y), 0.0045, 0.0005)
    col = m.mix(m.math("MULTIPLY", midrib, 0.7), col, rib)
    scorch = m.maprange(m.noise(m.coord(30.0, (rnd_off(), 2, 4)), 1.0, 3.0, 0.5), 0.58, 0.72)
    col = m.mix(m.math("MULTIPLY", scorch, 0.6), col, (0.12, 0.07, 0.025))
    m.set(Base_Color=col, Roughness=0.42, Normal=m.bump(m.math("ADD", m.math("MULTIPLY", n, 0.2), m.math("MULTIPLY", midrib, 0.6)), 0.5, 0.002))
    m.b.inputs["Subsurface Weight"].default_value = 0.1
    m.b.inputs["Subsurface Radius"].default_value = (0.3, 0.5, 0.15)
    m.b.inputs["Subsurface Scale"].default_value = 0.003
    return m.m


def rnd_off():
    return 3.0


def mat_pie_crust():
    m = NT("MAT_h2_feast_piecrust")
    crimp = m.attr("crimp")
    n1 = m.noise(m.coord(9.0, (2, 4, 7)), 1.0, 5.0, 0.55)
    n2 = m.noise(m.coord(34.0, (5, 1, 3)), 1.0, 4.0, 0.6)
    wash = m.maprange(m.noise(m.coord(12.0, (7, 7, 1)), 1.0, 4.0, 0.5), 0.42, 0.60)                     # egg wash: glossy and darker where it pooled
    base = m.ramp(m.math("ADD", m.math("MULTIPLY", n1, 0.9), m.math("MULTIPLY", n2, 0.3)),
                  [(0.25, (0.12, 0.045, 0.014)), (0.5, (0.22, 0.095, 0.03)), (0.8, (0.31, 0.15, 0.052))])
    col = m.mix(m.math("MULTIPLY", wash, 0.5), base, (0.14, 0.05, 0.015))
    col = m.mix(m.math("MULTIPLY", crimp, 0.35), col, (0.09, 0.034, 0.012))                            # crimped ridges bake darker
    fl = m.maprange(m.noise(m.coord(18.0, (1, 8, 3)), 1.0, 4.0, 0.55), 0.62, 0.75)
    col = m.mix(m.math("MULTIPLY", fl, 0.6), col, (0.34, 0.28, 0.20))                                  # flour in the folds
    h = m.math("ADD", m.math("MULTIPLY", n2, 0.5), m.math("MULTIPLY", crimp, 0.8))
    m.set(Base_Color=col, Roughness=m.fmix(wash, 0.7, 0.30), Normal=m.bump(h, 0.6, 0.003))
    m.b.inputs["Coat Weight"].default_value = 0.0
    m.b.inputs["Specular IOR Level"].default_value = 0.3
    return m.m


def mat_pie_cut():
    m = NT("MAT_h2_feast_piecut")
    n = m.noise(m.coord((6.0, 6.0, 70.0), (1, 2, 3)), 1.0, 5.0, 0.6)
    col = m.ramp(n, [(0.3, (0.36, 0.20, 0.07)), (0.6, (0.52, 0.34, 0.14)), (0.8, (0.30, 0.16, 0.05))])
    m.set(Base_Color=col, Roughness=0.8, Normal=m.bump(n, 0.6, 0.002))
    return m.m


def mat_pie_meat():
    m = NT("MAT_h2_feast_piemeat")
    v = m.vor(m.coord(190.0), 1.0, "F1", 1.0)
    cv = m.sep(v.outputs["Color"])[0]
    d = v.outputs["Distance"]
    seam = m.math("MULTIPLY", m.maprange(m.vor(m.coord(190.0), 1.0, "DISTANCE_TO_EDGE", 1.0).outputs["Distance"], 0.0, 0.05, 1.0, 0.0), 0.5)
    chunk = m.ramp(cv, [(0.0, (0.17, 0.08, 0.055)), (0.5, (0.24, 0.12, 0.085)), (1.0, (0.30, 0.17, 0.13))])
    col = m.mix(m.math("MULTIPLY", seam, 0.8), chunk, (0.28, 0.12, 0.03))
    nrm = m.bump(m.math("SUBTRACT", d, m.math("MULTIPLY", seam, 0.5)), 1.0, 0.003)
    m.set(Base_Color=col, Roughness=0.55, Normal=nrm)
    m.b.inputs["Coat Weight"].default_value = 0.25
    m.b.inputs["Coat Roughness"].default_value = 0.2
    return m.m


def mat_jelly():
    m = NT("MAT_h2_feast_jelly")
    n = m.noise(m.coord(30.0), 1.0, 3.0, 0.5)
    col = m.mix(m.maprange(n, 0.4, 0.7), (0.30, 0.13, 0.02), (0.17, 0.07, 0.012))
    m.set(Base_Color=col, Roughness=0.10, Normal=m.bump(n, 0.15, 0.001))
    m.b.inputs["Coat Weight"].default_value = 0.5
    m.b.inputs["Coat Roughness"].default_value = 0.05
    return m.m


def mat_plate():
    m = NT("MAT_h2_feast_plate")
    x, y, z = m.sep(m.coord(1.0))
    grain = m.noise(m.coord((2.5, 70.0, 40.0), (1, 2, 3)), 1.0, 6.0, 0.6)
    plank = m.noise(m.coord((0.6, 0.5, 0.5), (3, 1, 2)), 1.0, 2.0, 0.5)
    col = m.ramp(m.math("ADD", grain, m.math("MULTIPLY", plank, 0.4)), [(0.3, (0.020, 0.012, 0.008)), (0.55, (0.056, 0.034, 0.020)), (0.8, (0.080, 0.050, 0.030))])
    sc = m.noise(m.coord((9.0, 140.0, 9.0), (4, 4, 4)), 1.0, 2.0, 0.5)
    scar = m.math("MULTIPLY", m.maprange(sc, 0.66, 0.74), 0.5)
    ang = m.noise(m.coord((120.0, 8.0, 9.0), (2, 5, 4)), 1.0, 2.0, 0.5)
    scar2 = m.math("MULTIPLY", m.maprange(ang, 0.68, 0.76), 0.4)
    col = m.mix(m.math("MAXIMUM", scar, scar2), col, (0.14, 0.09, 0.055))
    grease = m.maprange(m.noise(m.coord(7.0, (5, 2, 9)), 1.0, 4.0, 0.55), 0.50, 0.62)
    col = m.mix(m.math("MULTIPLY", grease, 0.7), col, (0.008, 0.005, 0.003))
    nrm = m.bump(m.math("ADD", m.math("MULTIPLY", grain, 0.3), m.math("MULTIPLY", m.math("MAXIMUM", scar, scar2), -1.0)), 0.25, 0.0012)
    m.set(Base_Color=col, Roughness=m.fmix(grease, 0.55, 0.15), Normal=nrm)
    return m.m


def mat_grease():
    m = NT("MAT_h2_feast_grease")
    m.set(Base_Color=(0.020, 0.010, 0.004), Roughness=0.08)
    m.b.inputs["Coat Weight"].default_value = 0.6
    return m.m


def mat_teeth():
    m = NT("MAT_h2_feast_teeth")
    n = m.noise(m.coord(90.0), 1.0, 3.0, 0.5)
    m.set(Base_Color=m.mix(m.maprange(n, 0.4, 0.7), (0.38, 0.30, 0.17), (0.18, 0.12, 0.055)), Roughness=0.4, Normal=m.bump(n, 0.2, 0.001))
    m.b.inputs["Subsurface Weight"].default_value = 0.2
    m.b.inputs["Subsurface Scale"].default_value = 0.003
    return m.m


def mat_mouth():
    m = NT("MAT_h2_feast_mouth")
    n = m.noise(m.coord(35.0), 1.0, 4.0, 0.55)
    m.set(Base_Color=m.mix(m.maprange(n, 0.4, 0.7), (0.09, 0.025, 0.018), (0.035, 0.010, 0.008)), Roughness=0.35, Normal=m.bump(n, 0.4, 0.002))
    return m.m


def item_mats():
    if "item" in _CACHE:
        return _CACHE["item"]
    d = dict(crust=mat_loaf_crust(), crumb=mat_loaf_crumb(), apple=mat_apple_skin(), flesh=mat_flesh(), pear=mat_pear_skin(), grape=mat_grape(),
             stem=mat_wood("MAT_h2_feast_stem", (0.035, 0.022, 0.012), (0.12, 0.08, 0.04), 0.7),
             vine=mat_wood("MAT_h2_feast_vine", (0.040, 0.030, 0.018), (0.115, 0.085, 0.045), 0.65, (4.0, 70.0, 70.0)),
             rosemary=mat_leaf_green("MAT_h2_feast_rosemary", (0.018, 0.034, 0.016), (0.040, 0.060, 0.030)),
             bay=mat_leaf_green("MAT_h2_feast_bay", (0.026, 0.046, 0.012), (0.060, 0.075, 0.020), (0.15, 0.17, 0.06)),
             piecrust=mat_pie_crust(), piecut=mat_pie_cut(), meat=mat_pie_meat(), jelly=mat_jelly(), plate=mat_plate(), grease=mat_grease(),
             teeth=mat_teeth(), mouth=mat_mouth())
    _CACHE["item"] = d
    return d


BT = 0.2                         # the top of the board's own plate, in the model's frame
TOP = 0.86                       # table top
PLAN_ROT = (0.0, math.pi, 0.0)


def mat_baked_apple():
    m = NT("MAT_h2_feast_bakedapple")
    split = m.attr("split")
    x, y, z = m.sep(m.coord(1.0))
    n = m.noise(m.coord(9.0, (1, 5, 3)), 1.0, 5.0, 0.6)
    wr = m.noise(m.coord(55.0, (2, 2, 9)), 1.0, 5.0, 0.6)
    col = m.ramp(m.math("ADD", m.math("MULTIPLY", n, 0.8), m.math("MULTIPLY", wr, 0.3)), [(0.2, (0.030, 0.008, 0.005)), (0.5, (0.12, 0.030, 0.014)), (0.8, (0.26, 0.085, 0.03))])
    caramel = m.maprange(m.noise(m.coord(14.0, (6, 1, 2)), 1.0, 3.0, 0.5), 0.5, 0.7)
    col = m.mix(m.math("MULTIPLY", caramel, 0.45), col, (0.33, 0.14, 0.04))
    col = m.mix(split, col, (0.44, 0.33, 0.16))
    h = m.math("ADD", m.math("MULTIPLY", wr, 0.8), m.math("MULTIPLY", split, -1.0))
    m.set(Base_Color=col, Roughness=m.fmix(split, m.fmix(caramel, 0.55, 0.18), 0.7), Normal=m.bump(h, 1.2, 0.004))
    m.b.inputs["Coat Weight"].default_value = 0.25
    m.b.inputs["Coat Roughness"].default_value = 0.15
    return m.m


def baked_apple(rng, size=0.098):
    """A roasted apple: skin shrunk into wrinkles and split in several places so the pale flesh shows. V, F, 'split'."""
    a = size / 2
    h = size * 0.93
    t = np.linspace(0, np.pi, 44)
    r = a * np.sin(t) * (1 + 0.07 * np.cos(t))
    z = h / 2 * np.cos(t) - 0.16 * h * np.exp(-(t / 0.3) ** 2) + 0.05 * h * np.exp(-((np.pi - t) / 0.34) ** 2)
    V, F = revolve(r, z, 64)
    th = np.arctan2(V[:, 1], V[:, 0])
    split = np.zeros(len(V))
    for k in range(5):
        a0 = rng.uniform(0, 6.28)
        d = np.abs(((th - a0 + math.pi) % (2 * math.pi)) - math.pi) * np.hypot(V[:, 0], V[:, 1])
        along = smooth(-0.30 * h, 0.0, V[:, 2]) * smooth(0.46 * h, 0.15 * h, V[:, 2])
        w = rng.uniform(0.0045, 0.008)
        wob = 1 + 0.5 * fbm(np.stack([V[:, 2] * 40, np.full(len(V), k * 3.0), np.zeros(len(V))], 1), 7 + k, 1.0, 2)
        m = np.exp(-(d / (w * wob)) ** 2) * along
        split = np.maximum(split, m)
    wr = fbm(V * 45, rng.randint(0, 1000), 1.0, 3)
    wr2 = fbm(V * 14, rng.randint(0, 1000), 1.0, 2)
    rad = np.hypot(V[:, 0], V[:, 1]) + 1e-9
    push = 0.0055 * wr + 0.004 * wr2 - 0.0055 * split
    V[:, 0] += V[:, 0] / rad * push
    V[:, 1] += V[:, 1] / rad * push
    V[:, 2] += 0.003 * wr
    V *= (1 + 0.04 * fbm(V * 6, 4, 1.0, 2))[:, None]
    return V, F, split


def tooth(rng, h=0.011, w=0.0034):
    t = np.linspace(0, 1, 7)
    R = w * (0.5 + 0.5 * np.sin(np.pi * (1 - t) ** 0.7 * 0.9)) * (1 - 0.8 * t ** 3)
    R[0] = 0
    Z = h * (1 - t)
    Z[0] = h
    R[-1] = 0
    V, F = revolve(R, Z, 10)
    V[:, 1] *= 0.7
    return V, F


def rest(V, x, y, rz, zrest=BT, tilt=None):
    V = np.asarray(V, float).copy()
    if tilt is not None:
        V = rotx(V, tilt[0])
        V = roty(V, tilt[1])
    V = rotz(V, rz)
    V[:, 0] += x
    V[:, 1] += y
    V[:, 2] += zrest - V[:, 2].min()
    return V


def occupancy(Q, cell=0.02):
    hi = Q[:, 2] > BT + 0.012
    ix = ((Q[hi, 0] + 1.0) / cell).astype(int)
    iy = ((Q[hi, 1] + 0.6) / cell).astype(int)
    occ = np.zeros((int(2.0 / cell) + 2, int(1.2 / cell) + 2), bool)
    occ[ix, iy] = True
    return occ


def touches(occ, V, cell=0.02):
    ix = ((V[:, 0] + 1.0) / cell).astype(int)
    iy = ((V[:, 1] + 0.6) / cell).astype(int)
    ok = (ix >= 0) & (ix < occ.shape[0]) & (iy >= 0) & (iy < occ.shape[1])
    return int(occ[ix[ok], iy[ok]].sum())


def rounded_plate(hx, hy, rad, z_top, z_bot, n=9):
    pts = []
    for cx, cy, a0 in ((hx - rad, hy - rad, 0), (-hx + rad, hy - rad, 90), (-hx + rad, -hy + rad, 180), (hx - rad, -hy + rad, 270)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    pts = np.array(pts)
    m = len(pts)
    ch = 0.003
    ctr = pts.mean(0)
    inner = ctr + (pts - ctr) * (1 - ch / min(hx, hy))
    V = np.concatenate([np.c_[inner, np.full(m, z_top)], np.c_[pts, np.full(m, z_top - ch)], np.c_[pts, np.full(m, z_bot)], [[ctr[0], ctr[1], z_top]]])
    F = []
    for i in range(m):
        i2 = (i + 1) % m
        F.append((i, i2, 3 * m))
        F.append((i, m + i, m + i2, i2))
        F.append((m + i, 2 * m + i, 2 * m + i2, m + i2))
    return V, F


def disc(rx, ry, z, n=36, wobble=0.0, seed=0):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    w = 1 + wobble * fbm(np.stack([np.cos(t) * 2, np.sin(t) * 2, np.full(n, seed)], 1), seed, 1.0, 2)
    V = np.concatenate([np.stack([rx * w * np.cos(t), ry * w * np.sin(t), np.full(n, z)], 1), [[0, 0, z]]])
    F = [(i, (i + 1) % n, n) for i in range(n)]
    return V, F


# ------------------------------------------------------------------------------------------------ the three spreads
def plan(k):
    """What stands where on spread k: (kind, x, y, rotation, options). Different on every table."""
    if k == 0:
        return [("loaf", -0.24, -0.215, 0.20, dict(slashes=((0.55, 3),), L=0.40)),
                ("torn", 0.00, -0.30, -0.35, dict(L=0.34, tear=0.10)),
                ("pie", 0.35, -0.195, 0.0, dict(gap_at=-1.35)),
                ("grapes", -0.66, -0.27, 0.35, dict(shr=3)),
                ("grapes", 0.62, -0.30, -0.5, dict(shr=2)),
                ("pear", -0.48, -0.32, 0.6, dict(cut=False)),
                ("apple", -0.33, -0.375, 0.2, dict(cut=True)),
                ("apple", 0.74, -0.075, 1.0, dict(bite=1.6)),
                ("pear", 0.83, -0.22, 2.2, dict(cut=False)),
                ("apple", 0.56, -0.355, 0.3, dict()),
                ("loose", 0.52, -0.20, 0, dict()), ("loose", 0.49, -0.165, 1, dict(shr=True)), ("loose", -0.52, -0.205, 2, dict()),
                ("sprig", -0.78, -0.14, 0.6, dict()), ("sprig", -0.55, 0.28, 0.3, dict()), ("sprig", -0.32, 0.04, 0.9, dict()), ("sprig", 0.12, 0.06, 0.4, dict()),
                ("sprig", 0.52, 0.12, 3.3, dict()), ("sprig", 0.84, 0.02, 2.4, dict()), ("sprig", -0.2, 0.36, 0.1, dict()), ("sprig", 0.2, -0.05, 4.1, dict()),
                ("bay", -0.62, -0.10, 0.5, dict()), ("bay", -0.10, 0.02, 2.6, dict()), ("bay", 0.16, 0.12, 1.2, dict()), ("bay", 0.70, 0.07, 4.0, dict()), ("bay", -0.80, 0.18, 5.3, dict()),
                ("bay", 0.30, -0.04, 3.0, dict())]
    if k == 1:
        return [("torn", -0.30, -0.225, 0.15, dict(L=0.38, tear=0.12)),
                ("loaf", 0.02, -0.325, -0.12, dict(slashes=((0.7, 3),), L=0.34, Wd=0.23)),
                ("grapes", 0.20, 0.00, -0.2, dict(shr=3)),
                ("pie", 0.60, -0.22, 0.0, dict(gap_at=-0.5)),
                ("pear", -0.62, -0.28, -0.4, dict(cut=True)),
                ("apple", -0.42, -0.36, 0.8, dict(bite=0.2)),
                ("apple", -0.70, -0.37, 1.4, dict()),
                ("pear", 0.37, -0.31, 1.0, dict()),
                ("apple", 0.38, -0.12, 2.2, dict()),
                ("grapes", 0.86, -0.11, 0.2, dict(shr=1)),
                ("loose", 0.16, -0.18, 1, dict(shr=True)), ("loose", 0.12, -0.14, 0, dict()), ("loose", 0.40, -0.40, 3, dict()), ("loose", -0.17, -0.40, 2, dict()),
                ("sprig", -0.70, -0.12, 0.2, dict()), ("sprig", -0.46, 0.24, 3.6, dict()), ("sprig", -0.22, 0.04, 0.2, dict()), ("sprig", 0.14, -0.03, 2.2, dict()),
                ("sprig", 0.48, 0.10, 3.1, dict()), ("sprig", 0.78, 0.04, 0.6, dict()), ("sprig", 0.0, 0.36, 5.1, dict()),
                ("bay", -0.80, -0.04, 1.4, dict()), ("bay", -0.35, 0.00, 3.3, dict()), ("bay", 0.05, 0.10, 0.8, dict()), ("bay", 0.55, 0.0, 2.0, dict()), ("bay", 0.88, 0.2, 4.6, dict())]
    return [("loaf", -0.30, -0.31, -0.05, dict(slashes=((0.35, 4),), L=0.42, Wd=0.19)),
            ("loaf", 0.05, -0.30, 0.15, dict(slashes=((0.6, 2),), L=0.28, Wd=0.26, H=0.125)),
            ("torn", 0.33, -0.22, 2.9, dict(L=0.32, tear=0.09)),
            ("pie", 0.70, -0.20, 0.0, dict(gap_at=-1.9)),
            ("grapes", -0.52, -0.37, 0.0, dict(shr=2)),
            ("grapes", 0.12, 0.00, 0.6, dict(shr=4)),
            ("apple", -0.15, -0.14, 0.4, dict(cut=True)),
            ("pear", 0.22, -0.39, 0.5, dict(cut=False)),
            ("apple", 0.50, -0.38, 0.1, dict(bite=3.4)),
            ("apple", 0.86, -0.40, 2.0, dict()),
            ("pear", 0.10, -0.12, 1.7, dict()),
            ("loose", 0.30, -0.06, 0, dict()), ("loose", -0.60, -0.14, 3, dict(shr=True)), ("loose", 0.33, -0.02, 1, dict()),
            ("sprig", -0.74, -0.12, 0.7, dict()), ("sprig", -0.50, 0.30, 0.4, dict()), ("sprig", -0.28, 0.06, 4.0, dict()), ("sprig", 0.20, 0.06, 0.6, dict()),
            ("sprig", 0.50, 0.12, 3.5, dict()), ("sprig", 0.80, 0.05, 2.1, dict()), ("sprig", 0.0, 0.34, 0.3, dict()), ("sprig", 0.58, -0.38, 0.1, dict()),
            ("bay", -0.62, -0.07, 0.2, dict()), ("bay", 0.02, 0.08, 2.0, dict()), ("bay", 0.47, 0.03, 5.0, dict()), ("bay", 0.88, 0.1, 3.7, dict()), ("bay", -0.9, 0.15, 5.1, dict())]


def build_spread(k, col, spec, base_me, mats, imats, occ):
    rng = random.Random(900 + 37 * k)
    nprng = rng
    tag = f"HALL2_Feast_{k}"
    parent = bpy.data.objects.new(tag, None)
    col.objects.link(parent)
    X0 = (-4.2, 0.4, 4.6)[k]
    parent.location = (X0, 0.0, spec.TABLE["top"] + 0.0005)
    parent.rotation_euler = (0, 0, (0.05 * k) + (math.pi if k == 1 else 0.0))
    if k == 2:
        parent.scale = (1.0, -1.0, 1.0)

    def obj(name, me, loc=(0, 0, 0)):
        o = bpy.data.objects.new(f"{tag}_{name}", me)
        o.parent = parent
        o.location = loc
        col.objects.link(o)
        return o

    base = obj("Board", base_me)
    gaps = {}
    S = Soup()
    P = plan(k)
    # --- the board's own plate, so the top reads as one clean oak surface
    V, F = rounded_plate(0.905, 0.405, 0.06, BT, 0.19)
    S0 = Soup().add(V, F, 0)
    obj("Plate", S0.build(tag + "_PlateMesh", [imats["plate"]]))
    # --- grease and juices
    G = Soup()
    for (gx, gy, rx, ry, sd) in ((-0.84, -0.22, 0.075, 0.05, 1), (-0.2, -0.08, 0.16, 0.05, 2), (0.45, 0.10, 0.14, 0.07, 3), (0.1, 0.25, 0.10, 0.04, 4)):
        dv, df = disc(rx, ry, BT + 0.0004, 36, 0.25, sd + 7 * k)
        dv[:, 0] += gx
        dv[:, 1] += gy
        G.add(dv, df, 0)
    obj("Grease", G.build(tag + "_GreaseMesh", [imats["grease"]]))
    # --- the roasted apple that fills the mouth, and the few teeth at the lips
    cA = np.array([-0.8573, -0.2079 + 0.055, 0.3292])
    av, af, asplit = baked_apple(rng, 0.119)
    av = roty(rotx(av, math.pi / 2 + 0.25), -0.35) + cA
    SA = Soup().add(av, af, 0, split=asplit)
    sv, sf = stem_geom(rng, np.array([0.0, 0.0, 0.040]), length=0.022, r0=0.0026, bend=0.2)
    sv = roty(rotx(sv, math.pi / 2 + 0.25), -0.35) + cA
    SA.add(sv, sf, 0, split=np.zeros(len(sv)))
    obj("MouthApple", SA.build(tag + "_MouthApple", [imats["bakedapple"]]))
    ST = Soup()
    for (dx, dy, dz, rot, hgt, up) in ((-0.040, -0.040, -0.050, 0.0, 0.016, 1), (-0.012, -0.052, -0.052, 0.2, 0.018, 1), (0.018, -0.050, -0.052, -0.2, 0.015, 1),
                                       (-0.030, -0.045, 0.054, 0.1, 0.015, -1), (0.000, -0.054, 0.056, 0.0, 0.017, -1), (0.028, -0.046, 0.054, 0.3, 0.014, -1)):
        tv, tf = tooth(rng, hgt)
        tv = rotz(tv * np.array([1, 1, up]), rot) + cA + np.array([dx, dy, dz])
        ST.add(tv, tf, 0)
    # teeth left out on purpose: in close-ups they floated round the apple (the random stream above is still consumed)
    # --- the items
    sprigS, sprigNeedle = Soup(), Soup()
    bayS = Soup()
    for (kind, x, y, rz, opt) in P:
        r = random.Random(rng.randint(0, 10 ** 6))
        name = f"{kind}_{x:+.2f}_{y:+.2f}"
        if kind in ("loaf", "torn"):
            kw = dict(L=opt.get("L", 0.40), Wd=opt.get("Wd", 0.20), H=opt.get("H", 0.115), slashes=opt.get("slashes", ((0.55, 3),)))
            if kind == "torn":
                kw["tear"] = opt["tear"]
            lv, lf, lm, sl, rd = loaf_geom(r, **kw)
            lv = rest(lv, x, y, rz)
            SL = Soup().add(lv, lf, lm, slash=sl, ridge=rd)
            o = obj(name, SL.build(tag + "_" + name, [imats["crust"], imats["crumb"]]))
            gaps[name] = (float(lv[:, 2].min() - BT), touches(occ, lv))
            if kind == "torn":                                                 # the piece torn away lies beside it
                cv, cf, cm, csl, crd = loaf_geom(r, L=0.15, Wd=kw["Wd"] * 0.9, H=kw["H"] * 0.9, slashes=(), tear=0.0)
                cv = rest(cv, x + 0.20 * math.cos(rz + 0.9), y + 0.20 * math.sin(rz + 0.9) - 0.02, rz + 2.4, tilt=(0.0, 0.35))
                CS = Soup().add(cv, cf, cm, slash=csl, ridge=crd)
                obj(name + "_piece", CS.build(tag + "_" + name + "_piece", [imats["crust"], imats["crumb"]]))
            cr = crumbs(r, 55, (x, y, 0.22, 0.12))
            cr.V = [v + np.array([0, 0, BT]) for v in cr.V]
            obj(name + "_crumbs", cr.build(tag + "_" + name + "_crumbs", [imats["crust"], imats["crumb"]]))
        elif kind == "pie":
            S1 = pie_geom(r, gap_at=opt["gap_at"])
            V1 = S1.arrays()
            V1 = V1 + np.array([x, y, BT - V1[:, 2].min()])
            S1.V = [V1]
            obj(name, S1.build(tag + "_" + name, [imats["piecrust"], imats["piecut"], imats["meat"], imats["jelly"]]))
            gaps[name] = (float(V1[:, 2].min() - BT), touches(occ, V1))
        elif kind == "apple":
            av, af, am, fl = apple_geom(r, size=r.uniform(0.072, 0.086), bite=opt.get("bite"), cut=opt.get("cut", False))
            sv, sf = stem_geom(r, np.array([0.0, 0.0, av[:, 2].max() - 0.007]))
            lv, lf, la = fruit_leaf(r)
            lv = rotz(lv, r.uniform(0, 6.28)) + np.array([0, 0, av[:, 2].max() - 0.004]) + np.array([0.0, 0.0, 0.0])
            nv = len(av)
            SF = Soup().add(av, af, am, flesh=fl)
            SF.add(sv, sf, 0)
            SF.add(lv, lf, 0)
            allv = SF.arrays()
            sh = np.array([x, y, 0])
            tilt = (r.uniform(-0.25, 0.25), r.uniform(-0.25, 0.25)) if not opt.get("cut") else (0.0, 0.0)
            allv = rest(allv, x, y, rz, tilt=tilt)
            SF.V = [allv - np.array([x, y, 0.0])]
            obj(name, SF.build(tag + "_" + name, [imats["apple"], imats["flesh"]]), (x, y, 0.0))
            gaps[name] = (float(allv[:, 2].min() - BT), touches(occ, allv))
        elif kind == "pear":
            pv, pf, pm, fl = pear_geom(r, cut=opt.get("cut", False))
            sv, sf = stem_geom(r, np.array([0.0125, 0.0, pv[:, 2].max() - 0.005]), length=0.03, r0=0.0021, bend=0.3)
            SP = Soup().add(pv, pf, pm, flesh=fl).add(sv, sf, 0)
            if not opt.get("cut", False):
                lv, lf, la = fruit_leaf(r, 0.06)
                SP.add(rotz(lv, r.uniform(0, 6.28)) + np.array([0.012, 0, pv[:, 2].max() - 0.004]), lf, 0)
            allv = SP.arrays()
            allv = rest(rotx(allv, math.pi / 2 + r.uniform(-0.2, 0.2)) if True else allv, x, y, rz)
            SP.V = [allv - np.array([x, y, 0.0])]
            obj(name, SP.build(tag + "_" + name, [imats["pear"], imats["flesh"]]), (x, y, 0.0))
            gaps[name] = (float(allv[:, 2].min() - BT), touches(occ, allv))
        elif kind == "grapes":
            stem, gr, cs, rs = grape_bunch(r, shrivel=opt.get("shr", 3))
            sv, gv = stem.arrays(), gr.arrays()
            both = np.concatenate([sv, gv])
            both = rest(rotx(both, math.pi / 2 + 0.2), x, y, rz)
            sv2, gv2 = both[:len(sv)], both[len(sv):]
            stem.V, gr.V = [sv2], [gv2]
            obj(name + "_stem", stem.build(tag + "_" + name + "_stem", [imats["vine"]]))
            obj(name, gr.build(tag + "_" + name, [imats["grape"]]))
            gaps[name] = (float(both[:, 2].min() - BT), touches(occ, both))
        elif kind == "loose":
            gv, gf = loose_grape(r, opt.get("shr", False))
            gv = rest(gv, x, y, 0)
            SG = Soup().add(gv, gf, 0, shrivel=np.full(len(gv), 1.0 if opt.get("shr") else 0.0))
            obj(name, SG.build(tag + "_" + name, [imats["grape"]]))
            gaps[name] = (float(gv[:, 2].min() - BT), 0)
        elif kind == "sprig":
            stv, stf, nv_, nf_, na = rosemary_sprig(r, length=r.uniform(0.17, 0.24), curve=r.uniform(0.1, 0.4))
            allv = np.concatenate([stv, nv_])
            allv = rest(allv, x, y, rz, zrest=BT + 0.001)
            sprigS.add(allv[:len(stv)], stf, 1)
            sprigNeedle.add(allv[len(stv):], nf_, 0)
        elif kind == "bay":
            bv, bf, ba = bay_leaf(r, r.uniform(0.07, 0.09))
            bv = rest(bv, x, y, rz, zrest=BT + r.uniform(0.0008, 0.004))
            bayS.add(bv, bf, 0)
    SS = Soup()
    SS.add(sprigNeedle.arrays(), sprigNeedle.F, 0)
    SS.add(sprigS.arrays(), sprigS.F, 1)
    obj("Rosemary", SS.build(tag + "_Rosemary", [imats["rosemary"], imats["stem"]]))
    obj("Bay", bayS.build(tag + "_Bay", [imats["bay"]]))
    return gaps


TEST_VIEWS = [
    ((-4.2, -2.35, 1.95), (-4.2, 0.0, 1.0), 26),                              # spread 0, the whole board
    ((-5.50, -0.63, 1.38), (-5.075, -0.21, 1.19), 38),                        # 0.6 m: the apple in the mouth
    ((-4.65, -0.60, 1.80), (-4.55, 0.12, 1.30), 36),                          # the scored back
    ((-4.55, -0.82, 1.36), (-4.44, -0.215, 1.11), 38),                        # a slashed loaf
    ((-4.10, -0.88, 1.36), (-4.20, -0.30, 1.10), 38),                         # the torn loaf and its crumb
    ((-3.80, -0.76, 1.42), (-3.85, -0.195, 1.12), 38),                        # the raised pie
    ((-4.95, -0.78, 1.34), (-4.86, -0.27, 1.10), 38),                         # grapes
    ((-4.55, -0.90, 1.34), (-4.52, -0.34, 1.08), 38),                         # pear, cut apple
    ((-3.70, -0.30, 1.78), (-3.75, 0.20, 1.20), 36),                          # the goose and the herbs
    ((-5.45, -0.78, 1.34), (-5.05, -0.30, 1.08), 38),                         # the trotter
    ((0.40, 2.35, 1.95), (0.40, 0.0, 1.0), 26),                               # spread 1 from its item side
    ((4.60, 2.35, 1.95), (4.60, 0.0, 1.0), 26),                               # spread 2 from its item side
    ((-2.65, -0.80, 1.24), (-2.65, 0.0, 0.88), 40),                           # 0.6 m: a bunch in the runner
    ((-8.75, -0.55, 1.05), (-8.0, 0.0, 0.80), 36),                            # the runner hanging off the end, fringe and border
    ((-6.3, -1.0, 1.35), (-5.2, 0.0, 0.88), 28),                              # the runner past the first spread
    ((-2.0, -0.70, 1.25), (-2.0, 0.0, 0.88), 40),                             # 0.6 m: the runner between two spreads
    ((2.4, -0.70, 1.25), (2.4, 0.0, 0.88), 40),
]


def build(col, spec):
    standalone = bpy.data.objects.get("HALL2_Joinery_Table_Top") is None
    if standalone:                                                         # tested alone: a stand-in table and the runner on it
        me0 = bpy.data.meshes.new("HALL2_FeastTable")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(me0)
        bm.free()
        t = bpy.data.objects.new("HALL2_FeastTableProxy", me0)
        t.scale, t.location = (15, 1.2, 0.08), (-0.5, 0, TOP - 0.04)
        col.objects.link(t)
        mt0 = bpy.data.materials.new("MAT_feast_testtable")
        mt0.diffuse_color = (0.05, 0.03, 0.02, 1)
        me0.materials.append(mt0)
        import cloth
        cloth.build_runner(col, spec)
    me = load_base()
    mt = make_materials()
    for i, kk in enumerate(("board", "pig", "goose")):
        me.materials[i] = mt[kk]
    im = item_mats()
    im["bakedapple"] = mat_baked_apple()
    Q = np.zeros((len(me.vertices), 3), np.float32)
    me.vertices.foreach_get("co", Q.ravel())
    occ = occupancy(Q)
    print(f"PART STATS feast base: lowest point of the pig {Q[:, 2][(Q[:, 2] > 0.19)].min() * 1000:.1f} mm above the board's feet; board plate top at {BT:.3f}")
    for k in range(3):
        gaps = build_spread(k, col, spec, me, mt, im, occ)
        for name, (g, tch) in gaps.items():
            print(f"PART STATS feast spread {k} {name}: gap to board {g * 1000:+.1f} mm, cells shared with pig/goose {tch}")
