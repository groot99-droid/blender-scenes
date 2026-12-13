"""exterior2 part: gatecourt - gatehouse dressing and courtyard furniture (see BRIEFS.md, Brief 2).

build(col, spec) makes everything; TEST_VIEWS / TEST_ZONES / LIGHTS are read by the harness.
Gargoyles and the gibbet bones come from props/gargoyle.glb and props/skeleton_stand.glb (already in the project, weathered here with the
castle's stone and wet material); everything else is modelled here.
"""
import math
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector

from setkit import core, fire, mats, metal, stone, timber
from setkit import castle as C
from setkit import landscape as L

PREFIX = "EXT2_Gatecourt_"
PROPS = Path(__file__).resolve().parent.parent / "props"
UPV = np.array((0.0, 0.0, 1.0))
LIGHTS = []
TEST_ZONES = ("land", "gate", "hall", "keep", "court")
TEST_VIEWS = []
GAPS = []                                    # (what, gap in metres) printed at the end of build
DEBUG = False


# ------------------------------------------------------------------------------------------------ helpers
def gz(x, y):
    from castle_exterior2 import ground_z
    return ground_z(np.asarray(x, float), np.asarray(y, float))


def gz1(x, y):
    return float(gz(np.array(x), np.array(y)))


def mk(col, name, V, F, mat, smooth=True, uv=None, attr=None):
    """Object from numpy vertices / faces. uv: (n, 2) per vertex written as UV map `h2uv` (for the oak materials)."""
    ob = L.mesh(col, PREFIX + name, np.asarray(V, float), F, mat, smooth, attr)
    if uv is not None:
        me = ob.data
        lay = me.uv_layers.new(name="h2uv")
        li = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", li)
        lay.data.foreach_set("uv", np.asarray(uv, np.float32)[li].ravel())
    return ob


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array(((1, 0, 0), (0, c, -s), (0, s, c)))


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)))


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def fb(x, y, z=0.0, o=3):
    return L.fbm(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float), o)


def blur(a, sigma):
    """Gaussian blur of a 2D array (cells)."""
    ky = np.fft.fftfreq(a.shape[0])[:, None]
    kx = np.fft.rfftfreq(a.shape[1])[None, :]
    g = np.exp(-2 * (math.pi * sigma) ** 2 * (kx ** 2 + ky ** 2))
    return np.fft.irfft2(np.fft.rfft2(a) * g, a.shape)


def _mat(name, make):
    m = bpy.data.materials.get(name)
    if m is None:
        g = core.src("masonry")._G(name)
        make(g)
        m = g.m
    return m


def _img_node(g, image, noncolor=False):
    t = g.nt.nodes.new("ShaderNodeTexImage")
    t.image = image
    t.interpolation = "Cubic"
    if noncolor:
        image.colorspace_settings.name = "Non-Color"
    return t


def carved_stone(name, base=None, normal=None, lum=(0.06, 0.098, 0.135), tint=(1.0, 1.0, 1.0)):
    """The castle's weathered limestone for carved work: optional Meshy colour (as tone only) and normal map, with moss, soot,
    arris dirt from the `h2m` vertex colour, and the shared wet finish."""
    def make(g):
        big, med, fine = g.noise(0.22, 5.0, 0.6), g.noise(4.5, 7.0, 0.68), g.noise(45.0, 5.0, 0.7)
        tone = g.math("ADD", g.math("ADD", g.math("MULTIPLY", g.R, 0.5), g.math("MULTIPLY", med, 0.4)), 0.06)
        if base is not None:
            t = _img_node(g, base)
            bw = g.nt.nodes.new("ShaderNodeRGBToBW")
            g.nt.links.new(t.outputs[0], bw.inputs[0])
            tone = g.math("ADD", g.math("MULTIPLY", g.ramp(bw.outputs[0], [(lum[0], (0.0,) * 3), (lum[2], (1.0,) * 3)]), 0.6), g.math("MULTIPLY", tone, 0.55))
        col = g.ramp(tone, [(0.2, (0.056, 0.057, 0.055)), (0.5, (0.125, 0.126, 0.12)), (0.85, (0.22, 0.22, 0.205))])
        col = g.mix(g.ramp(big, [(0.5, (0,) * 3), (0.75, (0.3,) * 3)]), col, (0.09, 0.08, 0.065))
        col = g.mix(g.math("MULTIPLY", g.G, 0.8, True), col, (0.018, 0.017, 0.016))
        up = g.nt.nodes.new("ShaderNodeSeparateXYZ")
        g.nt.links.new(g.nt.nodes.new("ShaderNodeNewGeometry").outputs["Normal"], up.inputs[0])
        moss = g.math("MULTIPLY", g.math("ADD", g.B, g.ramp(up.outputs[2], [(0.45, (0,) * 3), (0.9, (0.7,) * 3)]), True), g.ramp(med, [(0.36, (0,) * 3), (0.52, (1,) * 3)]))
        col = g.mix(moss, col, g.ramp(fine, [(0.3, (0.018, 0.026, 0.008)), (0.7, (0.06, 0.068, 0.026))]))
        col = g.mix(g.A, col, g.mix(1.0, col, (0.45, 0.44, 0.42), "MULTIPLY"))
        L.wet_finish(g, col, 0.9, L.wet_node(g), None, 0.42, 0.4)
        if normal is not None:
            t = _img_node(g, normal, True)
            nm = g.nt.nodes.new("ShaderNodeNormalMap")
            nm.inputs["Strength"].default_value = 1.0
            g.nt.links.new(t.outputs[0], nm.inputs["Color"])
            bp = g.nt.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = 0.6, 0.01
            g.nt.links.new(g.math("ADD", g.math("MULTIPLY", fine, 0.5), med), bp.inputs["Height"])
            g.nt.links.new(nm.outputs["Normal"], bp.inputs["Normal"])
            g.nt.links.new(bp.outputs["Normal"], g.bsdf.inputs["Normal"])
        else:
            g.bump(g.math("ADD", g.math("MULTIPLY", fine, 0.5), med), 0.9, 0.022)
    return _mat(name, make)


def plain_wet(name, colour, rough=0.8, metal_=0.0, grain=0.0, bump=0.004, wet_gloss=0.35, bumpscale=60.0):
    """A one-colour outdoor material with a little noise, darkened and glossed by the shared wet value."""
    def make(g):
        n, m = g.noise(bumpscale, 4.0, 0.6), g.noise(3.0, 4.0, 0.6)
        col = g.mix(g.ramp(n, [(0.3, (0.0,) * 3), (0.75, (1.0,) * 3)]), tuple(c * 0.55 for c in colour), colour)
        col = g.mix(g.ramp(m, [(0.4, (0,) * 3), (0.7, (0.5,) * 3)]), col, tuple(c * 0.6 for c in colour), "MIX")
        L.wet_finish(g, col, rough, L.wet_node(g), None, wet_gloss, 0.4)
        if metal_:
            g.bsdf.inputs["Metallic"].default_value = metal_
        if bump:
            g.bump(n, 0.8, bump)
    return _mat(name, make)


def darkened(mat, name, factor=(0.45, 0.43, 0.4)):
    """A copy of a material with its base colour multiplied down and greyed (weathered, rain-soaked), keeping everything else."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = mat.copy()
    m.name = name
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    sock = bsdf.inputs["Base Color"]
    mixn = nt.nodes.new("ShaderNodeMix")
    mixn.data_type, mixn.blend_type = "RGBA", "MULTIPLY"
    mixn.inputs[0].default_value = 1.0
    mixn.inputs[7].default_value = (*factor, 1.0)
    if sock.links:
        l = sock.links[0]
        nt.links.new(l.from_socket, mixn.inputs[6])
        nt.links.remove(l)
    else:
        mixn.inputs[6].default_value = sock.default_value
    nt.links.new(mixn.outputs[2], sock)
    return m


def hull_obj(col, name, pts, mat, smooth=False):
    bm = bmesh.new()
    vs = [bm.verts.new(tuple(p)) for p in pts]
    res = bmesh.ops.convex_hull(bm, input=vs)
    bmesh.ops.delete(bm, geom=res["geom_interior"], context="VERTS")
    me = bpy.data.meshes.new(PREFIX + name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    if smooth:
        me.shade_smooth()
    return core.link(col, PREFIX + name, me)


# ------------------------------------------------------------------------------------------------ props from glb
_TMPL = {}


def decimated(me, ratio):
    """A decimated copy of a mesh (keeps UVs): the props are 30 to 50 thousand triangles each, too many to repeat within the part's budget."""
    ob = bpy.data.objects.new("T_dec", me.copy())
    bpy.context.scene.collection.objects.link(ob)
    m = ob.modifiers.new("D", "DECIMATE")
    m.ratio = ratio
    bpy.context.view_layer.update()
    new = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(ob)
    return new


def template(fname, ratio=None):
    """The mesh of a props glb: (mesh data, base colour image, normal image), vertices in Blender axes (z up)."""
    if (fname, ratio) in _TMPL:
        return _TMPL[(fname, ratio)]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(PROPS / fname))
    new = [o for o in bpy.data.objects if o not in before]
    ob = next(o for o in new if o.type == "MESH")
    me = ob.data.copy()
    me.transform(ob.matrix_world)
    if ratio:
        me = decimated(me, ratio)
    me.name = "T_" + fname
    me.use_fake_user = True
    base = nrm = None
    for m in ob.data.materials:
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image:
                for l in n.outputs[0].links:
                    if l.to_node.type == "NORMAL_MAP":
                        nrm = n.image
                    elif l.to_socket.name == "Base Color":
                        base = n.image
    for o in new:
        bpy.data.objects.remove(o)
    for img in (base, nrm):
        if img is not None:
            img.use_fake_user = True
    _TMPL[(fname, ratio)] = (me, base, nrm)
    return _TMPL[(fname, ratio)]


def vcos(me):
    a = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def vnormals(me):
    a = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("normal", a)
    return a.reshape(-1, 3)


def set_vcos(me, V):
    me.vertices.foreach_set("co", np.asarray(V, np.float32).ravel())
    me.update()


def attr_h2m(me, arr):
    if "h2m" in me.color_attributes:
        me.color_attributes.remove(me.color_attributes["h2m"])
    me.color_attributes.new("h2m", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.asarray(arr, np.float32).ravel())


def weather_attr(P, N, seed, moss=1.0, soot=0.5, streak=1.0, mouth=None):
    """h2m per vertex (tone, soot, damp/moss, arris dirt) from world positions and normals: moss on the tops, vertical rain streaks,
    soot patches, and (if `mouth` is a point) a long wash running down from it."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    up = N[:, 2]
    tone = np.clip(0.5 + 0.9 * (fb(x * 1.7 + seed, y * 1.7, z * 1.7, 3) - 0.5), 0, 1)
    sootv = np.clip((fb(x * 0.9 + seed * 3, y * 0.9 + 4, z * 0.9, 3) - 0.46) * 2.4, 0, 1) * soot
    mossv = np.clip(up * 1.3 - 0.25, 0, 1) * (0.35 + 0.65 * fb(x * 2.3 + seed, y * 2.3, z * 2.3, 3)) * moss
    st = np.clip((fb(x * 22 + seed, y * 22 + 9, z * 1.1, 3) - 0.52) * 4, 0, 1) * np.clip(1 - up, 0, 1) * streak
    wash = 0.0
    if mouth is not None:
        m = np.asarray(mouth, float)
        d = np.hypot(x - m[0], y - m[1])
        wash = np.exp(-(d / 0.12) ** 2) * (z < m[2] + 0.05) * np.clip(1 - (m[2] - z) / 1.0, 0.2, 1) * 0.9
    damp = np.clip(mossv + 0.6 * st + wash, 0, 1)
    arris = np.clip(0.08 + 0.5 * (fb(x * 9 + seed, y * 9, z * 9, 2) - 0.5), 0, 0.5)
    return np.stack([tone, np.clip(sootv + 0.5 * st, 0, 1), damp, arris], 1)


# ------------------------------------------------------------------------------------------------ gargoyles
def gargoyle(col, name, anchor, facing, seed, scale=0.6, pitch=0.5, roll=0.0, flip=False, twist=0.0, lean=0.0, sink=0.1, ratio=0.5):
    """One of props/gargoyle.glb, posed, scaled, twisted and weathered on its own: anchor = where the plinth's back-bottom centre sits
    (point in the wall), facing = horizontal direction its face points (plan vector), pitch = how far it leans out over the drop."""
    me0, base, nrm = template("gargoyle.glb", ratio)
    me = me0.copy()
    me.name = PREFIX + name
    V = vcos(me)
    rs = np.random.default_rng(seed)
    z0 = V[:, 2].min()
    V = V - np.array((0.0, 0.0, z0))
    h = V[:, 2].max()
    # twist the head and shoulders, bend and lean a little: no two alike
    a = twist * smoothstep(0.35 * h, 0.95 * h, V[:, 2])
    c, s = np.cos(a), np.sin(a)
    V = np.stack([V[:, 0] * c - V[:, 1] * s, V[:, 0] * s + V[:, 1] * c, V[:, 2]], 1)
    V[:, 0] += lean * (V[:, 2] / h) ** 2
    V *= np.array((1.0 + 0.1 * rs.uniform(-1, 1), 1.0 + 0.1 * rs.uniform(-1, 1), 1.0))
    if flip:
        V[:, 0] *= -1
    # erosion: low-frequency lumpiness and fine pitting along the normals
    N = vnormals(me)
    if flip:
        N[:, 0] *= -1
    d = 0.012 * (fb(V[:, 0] * 6 + seed, V[:, 1] * 6, V[:, 2] * 6, 3) - 0.5) + 0.004 * (fb(V[:, 0] * 40, V[:, 1] * 40 + seed, V[:, 2] * 40, 2) - 0.5)
    V = V + N * d[:, None]
    # the model faces -y; turn it to `facing`, lean it out, scale, place
    ang = math.atan2(facing[1], facing[0])
    R = rot_z(ang + math.pi / 2) @ rot_y(0.0)
    P = V * scale
    P = P - np.array((0.0, 0.0, 0.0))
    P = P @ rot_x(pitch).T                     # lean the face down and out (about the plinth's foot)
    P = P @ rot_y(roll).T
    P = P @ R.T + np.asarray(anchor, float)
    set_vcos(me, P)
    if flip:
        me.flip_normals()
    me.update()
    me.shade_smooth()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    nn = vnormals(me)
    mouth = None
    attr_h2m(me, weather_attr(P, nn, seed, mouth=mouth))
    me.materials.clear()
    me.materials.append(carved_stone("MAT_ext2_gatecourt_gargoyle", base, nrm))
    ob = core.link(col, PREFIX + name, me)
    return ob


# ------------------------------------------------------------------------------------------------ iron and bones: the gibbet
def band(col, name, centre, rx, ry, yaw, width, thick, seed, n=44, wobble=0.012, material=None):
    """A flat iron hoop (an ellipse rx x ry turned by yaw, `width` tall, `thick` thick) with a rivetted lap where it closes."""
    rs = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    k = 1 + wobble * (fb(np.cos(t) * 2 + seed, np.sin(t) * 2, seed * 0.3, 2) - 0.5) * 2
    c = np.asarray(centre, float)
    V = []
    for rad, dz in ((0.0, width / 2), (0.0, -width / 2), (thick, -width / 2), (thick, width / 2)):
        ex, ey = (rx + rad) * k, (ry + rad) * k
        x, y = ex * np.cos(t), ey * np.sin(t)
        V.append(np.stack([x * math.cos(yaw) - y * math.sin(yaw), x * math.sin(yaw) + y * math.cos(yaw), np.full(n, dz)], 1) + c)
    V = np.concatenate(V)
    i = np.arange(n)
    j = (i + 1) % n
    F = []
    for a in range(4):
        b = (a + 1) % 4
        F.append(np.stack([a * n + i, a * n + j, b * n + j, b * n + i], 1))
    return mk(col, name, V, np.concatenate(F), material or mats.wrought_iron(), False)


def bone_material(base, nrm):
    def make(g):
        t = _img_node(g, base)
        n, m, f = g.noise(2.2, 5.0, 0.6), g.noise(12.0, 5.0, 0.6), g.noise(90.0, 3.0, 0.6)
        col = g.mix(1.0, t.outputs[0], (0.30, 0.28, 0.25), "MULTIPLY")
        col = g.mix(g.ramp(n, [(0.4, (0,) * 3), (0.66, (0.8,) * 3)]), col, (0.02, 0.02, 0.016))              # tar and grime
        col = g.mix(g.ramp(m, [(0.58, (0,) * 3), (0.7, (0.7,) * 3)]), col, (0.025, 0.04, 0.012))             # moss and lichen
        L.wet_finish(g, col, 0.72, L.wet_node(g), None, 0.4, 0.4)
        if nrm is not None:
            tn = _img_node(g, nrm, True)
            nm = g.nt.nodes.new("ShaderNodeNormalMap")
            g.nt.links.new(tn.outputs[0], nm.inputs["Color"])
            g.nt.links.new(nm.outputs["Normal"], g.bsdf.inputs["Normal"])
    return _mat("MAT_ext2_gatecourt_bone", make)


def _components(me, V):
    """Welded connected-component label for every vertex of a mesh (so UV seams do not split a bone)."""
    key = np.round(V * 1e4).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    ne = len(me.edges)
    e = np.empty(ne * 2, np.int32)
    me.edges.foreach_get("vertices", e)
    a, b = inv[e[0::2]], inv[e[1::2]]
    par = np.arange(inv.max() + 1)

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for p, q in zip(a.tolist(), b.tolist()):
        rp, rq = find(p), find(q)
        if rp != rq:
            par[rp] = rq
    lab = np.array([find(i) for i in range(len(par))])
    return lab[inv]


def skeleton_mesh(name, seed, scale=0.97, slump=0.12, head=0.35, yaw=0.0, lean=0.04):
    """props/skeleton_stand.glb with its base and support rods cut away, slumped: spine bent, head dropped. Returns (mesh, feet z offset).
    Vertices are in metres about the origin with the soles at z = 0, facing -y."""
    me0, base, nrm = template("skeleton_stand.glb", 0.6)
    me = me0.copy()
    me.name = PREFIX + name
    V = vcos(me)
    lab = _components(me, V)
    keep = np.ones(len(V), bool)
    for c in np.unique(lab):
        m = lab == c
        lo, hi = V[m].min(0), V[m].max(0)
        e = hi - lo
        # Blender axes: x, y = -gltf z, z = gltf y
        base_part = hi[2] < -0.8425
        rod = (e[0] < 0.04) and (e[2] > 0.25) and (hi[1] > 0.035) and (abs(lo[0]) < 0.06)
        if base_part or rod:
            keep &= ~m
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.where(~keep)[0]], context="VERTS")
    bm.to_mesh(me)
    bm.free()
    V = vcos(me)
    V[:, 2] -= V[:, 2].min()
    h = V[:, 2].max()
    # slump: lean the trunk forward (-y) from the pelvis, drop the head from the neck, twist the shoulders a little
    pel, neck = 0.50 * h, 0.83 * h
    a = slump * smoothstep(pel, neck, V[:, 2]) + head * smoothstep(neck, 0.97 * h, V[:, 2])
    piv = np.array((0.0, 0.0, 0.5 * (pel + neck)))
    d = V - piv
    c, s = np.cos(-a), np.sin(-a)
    y2 = d[:, 1] * c - d[:, 2] * s
    z2 = d[:, 1] * s + d[:, 2] * c
    V = np.stack([V[:, 0], y2 + piv[1], z2 + piv[2]], 1)
    V[:, 0] += lean * (V[:, 2] / h)
    V *= scale
    V[:, 2] -= V[:, 2].min()
    c, s = math.cos(yaw), math.sin(yaw)
    V = np.stack([V[:, 0] * c - V[:, 1] * s, V[:, 0] * s + V[:, 1] * c, V[:, 2]], 1)
    set_vcos(me, V)
    return me, base, nrm


def gibbet(col, spec, theta_deg=203.0, z_arm=5.5, seed=40):
    """A rusted gibbet cage on an iron arm from the south drum, facing the road, with a real skeleton in it."""
    G = spec.GATE
    cx, cy = G["drums"][1]
    th = math.radians(theta_deg)
    u = np.array((math.cos(th), math.sin(th), 0.0))
    side = np.array((-u[1], u[0], 0.0))
    rz = G["r"] * (1 - 0.05 * (z_arm + 4.0) / 16.0)
    wall = np.array((cx, cy, 0.0)) + u * rz
    iron = mats.wrought_iron()
    # arm: a flat bar from deep in the stone out 1.55 m, curling up at the tip, with a diagonal brace under it and two wall plates
    reach = 1.55
    def P(out, z, lat=0.0):
        return tuple(wall + u * out + side * lat + UPV * z)
    metal.bar(col, PREFIX + "Gibbet_Arm", [P(-0.35, z_arm), P(0.2, z_arm + 0.01), P(reach - 0.1, z_arm + 0.02), P(reach, z_arm + 0.07), P(reach + 0.05, z_arm + 0.17)], (0.075, 0.05), taper=0.7)
    metal.bar(col, PREFIX + "Gibbet_Brace", [P(-0.3, z_arm - 1.05), P(0.3, z_arm - 0.8), P(reach * 0.55, z_arm - 0.25), P(reach - 0.12, z_arm - 0.02)], (0.045, 0.035), taper=0.8)
    for i, zz in enumerate((z_arm - 0.02, z_arm - 1.0)):
        plate = metal.bars(col, PREFIX + f"Gibbet_Plate{i}", [(P(-0.02, zz - 0.1), P(-0.02, zz + 0.1), (0.2, 0.03))], round_=False)
    # hook ring at the arm tip and the chain to the cage
    tip = np.array(P(reach + 0.05, z_arm + 0.17))
    ring_z = z_arm - 0.95
    cage_c = np.array(P(reach + 0.05, 0.0))
    metal.chain(col, PREFIX + "Gibbet_Chain", tuple(tip - UPV * 0.03), tuple(cage_c + UPV * (ring_z - 0.06)), link=0.11, wire=0.013, sag=0.01, seed=seed)
    # cage
    zb = ring_z - 1.88
    yaw = th + 0.35
    profile = [(1.88, 0.07, 0.07), (1.74, 0.13, 0.14), (1.56, 0.11, 0.11), (1.44, 0.31, 0.17), (1.22, 0.30, 0.18), (0.97, 0.29, 0.17), (0.79, 0.30, 0.17), (0.46, 0.22, 0.14), (0.14, 0.13, 0.11)]
    for k, (hh, rx, ry) in enumerate(profile):
        band(col, f"Gibbet_Band{k}", (*cage_c[:2], zb + hh), rx, ry, yaw, 0.036, 0.008, seed + k, material=iron)
    # vertical straps along 10 angles, through all the hoops, converging on the ring and the foot plate
    for j in range(10):
        ph = 2 * np.pi * (j + 0.3 * math.sin(j * 2.1)) / 10
        pts = []
        for hh, rx, ry in [(0.0, 0.15, 0.12)] + profile[::-1] + [(1.9, 0.0, 0.0)]:
            x, y = (rx + 0.012) * math.cos(ph), (ry + 0.012) * math.sin(ph)
            pts.append((cage_c[0] + x * math.cos(yaw) - y * math.sin(yaw), cage_c[1] + x * math.sin(yaw) + y * math.cos(yaw), zb + hh))
        metal.bar(col, PREFIX + f"Gibbet_Strap{j}", pts, (0.036, 0.009), smooth=3)
    # foot plate and top ring
    band(col, "Gibbet_Foot", (*cage_c[:2], zb - 0.02), 0.15, 0.115, yaw, 0.03, 0.04, seed + 30, material=iron)
    tt = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    Vp = np.concatenate([np.stack([0.16 * np.cos(tt), 0.125 * np.sin(tt), np.zeros(24)], 1), np.stack([0.16 * np.cos(tt), 0.125 * np.sin(tt), np.full(24, -0.014)], 1), [[0, 0, 0], [0, 0, -0.014]]])
    Vp = Vp @ rot_z(yaw).T + np.array((cage_c[0], cage_c[1], zb - 0.002))
    Tp = [[48, j, (j + 1) % 24] for j in range(24)] + [[49, 24 + (j + 1) % 24, 24 + j] for j in range(24)]
    Qp = [[j, 24 + j, 24 + (j + 1) % 24, (j + 1) % 24] for j in range(24)]
    mk(col, "Gibbet_FloorPlate", Vp, [np.array(Qp), np.array(Tp)], iron, False)
    band(col, "Gibbet_Top", (*cage_c[:2], zb + 1.9), 0.07, 0.07, yaw, 0.05, 0.012, seed + 31, material=iron)
    # the bones
    me, base, nrm = skeleton_mesh("Gibbet_Bones", seed, 0.96, 0.14, 0.45, yaw=0.0)
    V = vcos(me)
    V = V @ rot_z(th - math.pi / 2).T + np.array((cage_c[0], cage_c[1], zb + 0.0))
    set_vcos(me, V)
    me.shade_smooth()
    nn = vnormals(me)
    attr_h2m(me, np.stack([np.full(len(V), 0.5)] * 4, 1))
    me.materials.clear()
    me.materials.append(bone_material(base, nrm))
    core.link(col, PREFIX + "Gibbet_Bones", me)
    GAPS.append(("gibbet bone soles above foot plate", float(V[:, 2].min() - (zb + 0.0))))
    return cage_c


# ------------------------------------------------------------------------------------------------ carved panel
def _capsule(U, V, p0, p1, r, hgt, taper=1.0):
    """Rounded relief of a swollen line from p0 to p1: height hgt at the spine falling to 0 at distance r."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    ll = float(d @ d) + 1e-12
    t = np.clip(((U - p0[0]) * d[0] + (V - p0[1]) * d[1]) / ll, 0, 1)
    dist = np.hypot(U - (p0[0] + t * d[0]), V - (p0[1] + t * d[1]))
    rr = r * (1 + (taper - 1) * t)
    q = np.clip(1 - (dist / rr) ** 2, 0, 1)
    return hgt * np.sqrt(q)


def _poly(U, V, pts, r, hgt, taper=1.0):
    h = np.zeros_like(U)
    for a, b in zip(pts[:-1], pts[1:]):
        h = np.maximum(h, _capsule(U, V, a, b, r, hgt, taper))
    return h


def panel(col, spec, seed=7):
    """The heraldic panel over the gate: a slab with a moulded frame, a sunk field with two chevrons and a lion rampant in worn relief
    (4 cm), a corner of the slab gone. A height field on the gate wall face, 4 mm cells."""
    G = spec.GATE
    fr = C.face((G["x"], G["y"] + 2.6), (G["x"], G["y"] - 2.6))
    uc, zc = 2.6, 5.34                               # centre of the panel on the wall face (u, z)
    W, H = 1.40, 1.04
    cell = 0.006
    nu, nz = int(W / cell) + 1, int(H / cell) + 1
    uu = np.linspace(-W / 2, W / 2, nu)
    vv = np.linspace(-H / 2, H / 2, nz)
    U, V = np.meshgrid(uu, vv, indexing="ij")
    rs = np.random.default_rng(seed)
    # slab outline: rounded rectangle, edge distance inside
    ex = W / 2 - np.abs(U)
    ey = H / 2 - np.abs(V)
    ed = np.minimum(ex, ey)                          # distance to the outer edge
    slab = 0.052
    frame_w = 0.062
    prof = np.where(ed < frame_w, 0.095 - 0.012 * np.cos(np.clip(ed / frame_w, 0, 1) * math.pi) - 0.012, 0.0)
    # moulding: a bead and a hollow on the frame
    bead = 0.012 * np.exp(-((ed - 0.022) / 0.009) ** 2)
    hollow = -0.006 * np.exp(-((ed - 0.047) / 0.007) ** 2)
    base = np.where(ed < frame_w, 0.082 + bead + hollow, 0.052)
    base = base * smoothstep(0.0, 0.006, ed) + (-0.03) * (1 - smoothstep(0.0, 0.006, ed))
    # chevrons: two V bands across the field behind the beast
    rel = np.zeros_like(U)
    for k, y0 in enumerate((-0.36, -0.20)):
        vline = y0 + 0.30 * np.abs(U) * 0.9
        dv = (V - vline) / 1.0
        band = np.clip(1 - np.abs(dv) / 0.045, 0, 1)
        rel = np.maximum(rel, 0.020 * np.sqrt(band))
    # lion rampant facing left
    lion = np.zeros_like(U)
    lion = np.maximum(lion, _poly(U, V, [(-0.07, 0.15), (0.05, 0.02), (0.10, -0.10)], 0.105, 0.040))                       # body
    lion = np.maximum(lion, _poly(U, V, [(-0.07, 0.17), (-0.15, 0.28)], 0.075, 0.042))                                        # neck
    lion = np.maximum(lion, _poly(U, V, [(-0.21, 0.30), (-0.215, 0.305)], 0.098, 0.048))                                      # head
    lion = np.maximum(lion, _poly(U, V, [(-0.255, 0.285), (-0.35, 0.265)], 0.048, 0.040))                                     # snout
    lion = np.maximum(lion, _poly(U, V, [(-0.34, 0.235), (-0.37, 0.222)], 0.02, 0.036))                                       # tongue
    lion = np.maximum(lion, _poly(U, V, [(-0.19, 0.37), (-0.165, 0.405)], 0.024, 0.038))                                      # ear
    mane = 0.05 * np.clip(1 - np.hypot(U + 0.12, V - 0.27) / 0.19, 0, 1) ** 0.5 * (0.85 + 0.15 * np.sin(np.arctan2(V - 0.27, U + 0.12) * 6))
    lion = np.maximum(lion, mane)
    lion = np.maximum(lion, _poly(U, V, [(0.10, -0.10), (0.19, -0.23), (0.13, -0.35)], 0.068, 0.036, 0.65))               # hind leg
    lion = np.maximum(lion, _poly(U, V, [(0.13, -0.35), (0.22, -0.375)], 0.038, 0.032))                                      # foot
    lion = np.maximum(lion, _poly(U, V, [(0.02, -0.12), (0.02, -0.26), (-0.09, -0.36)], 0.06, 0.032, 0.65))                 # other hind leg
    lion = np.maximum(lion, _poly(U, V, [(-0.11, -0.37), (-0.15, -0.375)], 0.032, 0.03))
    lion = np.maximum(lion, _poly(U, V, [(-0.07, 0.12), (-0.21, 0.13), (-0.33, 0.21)], 0.05, 0.034, 0.8))                 # raised foreleg
    lion = np.maximum(lion, _poly(U, V, [(-0.04, 0.08), (-0.18, 0.02), (-0.30, 0.06)], 0.045, 0.031, 0.8))                 # lower foreleg
    for p in ((-0.35, 0.235), (-0.355, 0.2), (-0.375, 0.215)):                                                              # claws
        lion = np.maximum(lion, _poly(U, V, [p, (p[0] - 0.025, p[1] - 0.02)], 0.012, 0.028))
    lion = np.maximum(lion, _poly(U, V, [(-0.34, 0.07), (-0.36, 0.05)], 0.014, 0.026))
    lion = np.maximum(lion, _poly(U, V, [(0.10, -0.08), (0.24, -0.02), (0.33, 0.10), (0.28, 0.24), (0.32, 0.31)], 0.03, 0.030))  # tail
    lion = np.maximum(lion, _poly(U, V, [(0.32, 0.30), (0.325, 0.33)], 0.05, 0.033))                                          # tuft
    # the beast stands proud of the chevrons
    field = np.maximum(rel * (lion < 0.003), lion)
    # eye, nostril, rib lines: small cuts in the lion
    field = field - 0.009 * np.exp(-((U + 0.235) ** 2 + (V - 0.315) ** 2) / 0.00008) - 0.006 * np.exp(-((U + 0.345) ** 2 + (V - 0.275) ** 2) / 0.00006)
    for r in range(4):
        field = field - 0.004 * (lion > 0.02) * np.exp(-((U - (-0.02 + 0.025 * r) - 0.6 * (V - 0.05)) ** 2) / 0.00004) * (np.abs(V - 0.03) < 0.09)
    mask = (field > 0.004).astype(float)
    moat = np.clip(blur(mask, 4.0) * 2.2, 0, 1) * (1 - mask)
    field = blur(field, 1.2) - 0.012 * moat                           # soft, worn, with a crisp shadow-gap round the figure
    inner = ed >= frame_w
    # weather: erode the relief, pit it, crack it
    wear = 0.72 + 0.28 * fb(U * 7 + seed, V * 7, 0.3, 4)
    pit = 0.003 * (fb(U * 90, V * 90, seed, 2) - 0.45)
    h = base + inner * (np.maximum(field * wear, 0) + pit - 0.001)
    h = h + (~inner) * 0.0015 * (fb(U * 55 + seed, V * 55, 1, 2) - 0.5)
    crack = np.abs(fb(U * 6.5 + 4, V * 4.5, 2.2, 3) - 0.5)
    h = h - 0.0035 * (crack < 0.006) * (ed > 0.01)
    # the corner gone: lower right, ragged
    ragged = 0.07 * (fb(U * 9 + 5, V * 9, 0.7, 4) - 0.5) + 0.02 * (fb(U * 40, V * 40, 0.1, 2) - 0.5)
    gone = (U / (W / 2) - 0.55 * V / (H / 2) * -1) + 0.0 > 1.18 + ragged * 3.0
    gone = ((U / (W / 2)) * 0.6 + (-V / (H / 2)) * 0.8) > 0.95 + ragged * 2.4
    h = np.where(gone, -0.03, h)
    # chipped arris round the break
    near = ((U / (W / 2)) * 0.6 + (-V / (H / 2)) * 0.8) > 0.88 + ragged * 2.4
    h = h - near * (~gone) * 0.012 * fb(U * 50, V * 50, 4, 2)
    Pw = np.asarray(fr.to3(uc + U, zc + V, h))
    ii = np.arange(nu * nz).reshape(nu, nz)
    F = np.stack([ii[:-1, :-1], ii[1:, :-1], ii[1:, 1:], ii[:-1, 1:]], -1).reshape(-1, 4)
    P = Pw.reshape(-1, 3)
    # stone attributes: recess dirt, damp low down, a stain under the beast
    hh = h.ravel()
    dirt = np.clip((0.07 - hh) * 10, 0, 1) * 0.6 + 0.3 * (fb(U.ravel() * 30, V.ravel() * 30, 5, 2) - 0.4)
    damp = np.clip(0.1 + 0.9 * np.clip(-V.ravel() / H * 1.4 + 0.1, 0, 1) * fb(U.ravel() * 5, V.ravel() * 5, 8, 3), 0, 1)
    attr = np.stack([0.4 + 0.3 * (fb(U.ravel() * 3, V.ravel() * 3, 6, 3) - 0.5), np.clip(damp * 0.5, 0, 1), damp * 0.5, np.clip(dirt, 0, 1)], 1)
    ob = mk(col, "Panel", P, F, C.castle_stone(), True, attr=("h2m", attr))
    ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
    return ob


# ------------------------------------------------------------------------------------------------ small mesh toolkit
class Acc:
    """Collects numpy meshes (quads and triangles, optional UV per vertex) and writes one object."""

    def __init__(self):
        self.V, self.Q, self.T, self.UV = [], [], [], []
        self.n = 0

    def add(self, V, Q=None, T=None, uv=None):
        V = np.asarray(V, float).reshape(-1, 3)
        if Q is not None and len(Q):
            self.Q.append(np.asarray(Q, int).reshape(-1, 4) + self.n)
        if T is not None and len(T):
            self.T.append(np.asarray(T, int).reshape(-1, 3) + self.n)
        self.V.append(V)
        self.UV.append(np.zeros((len(V), 2)) if uv is None else np.asarray(uv, float).reshape(-1, 2))
        self.n += len(V)

    def transform(self, R=None, t=(0, 0, 0)):
        R = np.eye(3) if R is None else R
        self.V = [v @ R.T + np.asarray(t, float) for v in self.V]

    def build(self, col, name, mat, smooth=True, attr=None, uv=False):
        V = np.concatenate(self.V)
        F = [np.concatenate(self.Q)] if self.Q else []
        if self.T:
            F.append(np.concatenate(self.T))
        return mk(col, name, V, F, mat, smooth, uv=np.concatenate(self.UV) if uv else None, attr=attr)


def grid_quads(nu, nv, wrap=False):
    i = np.arange(nu if wrap else nu - 1)[:, None]
    j = np.arange(nv - 1)[None, :]
    a = i * nv + j
    b = ((i + 1) % nu) * nv + j
    return np.stack([a, b, b + 1, a + 1], -1).reshape(-1, 4)


def rope(col, name, path, r=0.014, strands=3, twist=22.0, seed=1, mat=None):
    """A laid rope along a polyline: `strands` tubes twisting round the line (`twist` radians per metre)."""
    path = np.asarray(path, float)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    T = L.unit_rows(np.gradient(path, axis=0))
    ref = np.where(np.abs(T[:, 2:3]) < 0.9, UPV, np.array((1.0, 0, 0)))
    N = L.unit_rows(np.cross(T, ref))
    B = np.cross(T, N)
    paths = []
    for k in range(strands):
        a = 2 * math.pi * k / strands + twist * s
        paths.append(path + (np.cos(a)[:, None] * N + np.sin(a)[:, None] * B) * r * 0.55)
    V, F = L.tubes(np.array(paths), np.full((strands, len(path)), r * 0.6), 6)
    return mk(col, name, V, F, mat or rope_mat(), True)


def rope_mat():
    return plain_wet("MAT_ext2_gatecourt_rope", (0.19, 0.15, 0.09), 0.9, bump=0.003, bumpscale=260.0)


def cloth_mat(name, colour, rough=0.95):
    return plain_wet(name, colour, rough, bump=0.003, bumpscale=380.0)


def ring_acc(acc, z, r, width, thick, n=36, jitter=0.0, seed=0, axis_scale=(1.0, 1.0)):
    """A flat hoop about the z axis, centred at height z."""
    rs = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    k = 1 + jitter * (rs.random(n) - 0.5)
    V = []
    for rad, dz in ((0.0, width / 2), (0.0, -width / 2), (thick, -width / 2), (thick, width / 2)):
        V.append(np.stack([(r + rad) * k * np.cos(t) * axis_scale[0], (r + rad) * k * np.sin(t) * axis_scale[1], np.full(n, z + dz)], 1))
    i = np.arange(n)
    j = (i + 1) % n
    Q = np.concatenate([np.stack([a * n + i, a * n + j, ((a + 1) % 4) * n + j, ((a + 1) % 4) * n + i], 1) for a in range(4)])
    acc.add(np.concatenate(V), Q)


def barrel(col, name, base_xy, kind, lay, yaw, seed, ground_sink=0.06, wood_hoops=False, tilt=0.0, up_z=None):
    """A staved barrel or firkin from 22 separate staves with V-joints, a recessed head, chimes and hoops. kind: 'barrel' 0.9 tall, 'firkin' 0.5.
    lay: 'up' standing on its foot, 'side' lying on its bulge (axis along yaw direction). Returns the objects."""
    rs = np.random.default_rng(seed)
    h, rmid, rend = (0.92 * rs.uniform(0.95, 1.05), 0.31 * rs.uniform(0.96, 1.04), 0.255) if kind == "barrel" else (0.52 * rs.uniform(0.95, 1.05), 0.2 * rs.uniform(0.96, 1.04), 0.165)
    ns, nz, sub = (22 if kind == "barrel" else 16), 22, 3
    wood, iron, headacc = Acc(), Acc(), Acc()
    zz = np.linspace(0, h, nz)
    Rz = rend + (rmid - rend) * (1 - (2 * zz / h - 1) ** 2)
    for i in range(ns):
        a0, a1 = 2 * np.pi * i / ns, 2 * np.pi * (i + 1) / ns
        cols = np.linspace(a0, a1, sub + 1)
        t = (cols - a0) / (a1 - a0)
        off, dz0, dz1 = rs.normal(0, 0.0014), rs.normal(0, 0.004), rs.normal(0, 0.004)
        rr = Rz[:, None] + off + 0.0022 * (1 - (2 * t - 1) ** 2)[None, :] - 0.0045 * np.abs(2 * t - 1)[None, :] ** 6
        zg = zz[:, None] + (dz0 * (1 - zz / h) + dz1 * zz / h)[:, None] + 0 * t[None, :]
        zg = np.where((np.arange(nz) == 0)[:, None] | (np.arange(nz) == nz - 1)[:, None], np.clip(zg, -0.0, None) if False else zg, zg)
        V = np.stack([rr * np.cos(cols)[None, :], rr * np.sin(cols)[None, :], zg + 0 * rr], -1).reshape(-1, 3)
        uv = np.stack([zg + 0 * rr, (cols[None, :] * rmid) + 0 * rr], -1).reshape(-1, 2)
        wood.add(V, grid_quads(nz, sub + 1), uv=uv)
        # top and bottom end faces of the stave (rim) and the inner face above the head
        for end, zt, sgn in ((1, zz[-1], 1), (0, zz[0], -1)):
            ro, ri = rr[-1 if end else 0], rr[-1 if end else 0] - 0.022
            zt_ = zg[-1 if end else 0]
            Vr = np.concatenate([np.stack([ro * np.cos(cols), ro * np.sin(cols), zt_], 1), np.stack([ri * np.cos(cols), ri * np.sin(cols), zt_], 1)])
            Qr = np.array([[k, k + 1, sub + 1 + k + 1, sub + 1 + k] for k in range(sub)])
            if end == 0:
                Qr = Qr[:, ::-1]
            wood.add(Vr, Qr, uv=np.zeros((len(Vr), 2)))
            zin = zt_ + (-0.07 if end else 0.07)
            Vi = np.concatenate([np.stack([ri * np.cos(cols), ri * np.sin(cols), zt_], 1), np.stack([ri * np.cos(cols), ri * np.sin(cols), zin], 1)])
            Qi = np.array([[k, k + 1, sub + 1 + k + 1, sub + 1 + k] for k in range(sub)])
            if end == 1:
                Qi = Qi[:, ::-1]
            wood.add(Vi, Qi, uv=np.zeros((len(Vi), 2)))
    # heads: planked discs, dished, recessed 5 cm; seams between planks
    for end, zh in ((1, h - 0.052), (0, 0.052)):
        ri = (Rz[-1 if end else 0] - 0.022)
        n, m = 36, 7
        rad = np.linspace(0, ri, m)[:, None] * np.ones((1, n))
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)[None, :] * np.ones((m, 1))
        x, y = rad * np.cos(ang), rad * np.sin(ang)
        plank = np.floor((x + ri) / (2 * ri) * 5)
        seam = np.abs(((x + ri) / (2 * ri) * 5) % 1.0 - 0.0)
        seam = np.minimum(seam, 1 - seam)
        zhd = zh + (0.01 * (1 - (rad / ri) ** 2) + 0.0018 * (plank % 2) - 0.0025 * np.exp(-(seam / 0.03) ** 2)) * (1 if end else -1) * -1
        Vh = np.stack([x, y, zhd], -1).reshape(-1, 3)
        Qh = grid_quads(m, n)
        # wrap around: grid_quads wraps the first index; here the wrap is the second, so build explicitly
        Qh = []
        for a in range(m - 1):
            for b in range(n):
                b1 = (b + 1) % n
                q = [a * n + b, (a + 1) * n + b, (a + 1) * n + b1, a * n + b1]
                Qh.append(q if end else q[::-1])
        wood.add(Vh, np.array(Qh), uv=np.stack([x.ravel() * 0 + 0.0 + (np.asarray(y).ravel()), np.asarray(x).ravel()], 1))
    # hoops
    n_h = 3
    zs = [0.07, 0.2, 0.36] if kind == "barrel" else [0.05, 0.14, 0.24]
    zs = [z * h / (0.92 if kind == "barrel" else 0.52) for z in zs]
    for zh in zs + [h - z for z in zs]:
        rh = np.interp(zh, zz, Rz) + 0.0
        tgt = wood if wood_hoops else iron
        ring_acc(tgt, zh, rh + 0.0005 + 0.0, 0.034 if kind == "barrel" else 0.03, 0.007, 40, jitter=0.004, seed=seed + int(zh * 100))
    # transform
    lo = 0.0
    for a in (wood, iron):
        pass
    gx, gy = base_xy
    if lay == "up":
        Rm = rot_z(yaw)
        origin = np.array((gx, gy, 0.0))
        zdrop = 0.0
        pts = np.array([(gx + rend * math.cos(q), gy + rend * math.sin(q)) for q in np.linspace(0, 2 * np.pi, 12, endpoint=False)])
        gmax, gmin = float(gz(pts[:, 0], pts[:, 1]).max()), float(gz(pts[:, 0], pts[:, 1]).min())
        z0 = gmax - ground_sink
        t = np.array((gx, gy, z0))
        gap = z0 - gmin
    else:
        Rm = rot_z(yaw) @ rot_x(math.pi / 2)
        axis = Rm @ np.array((0, 0, 1.0))
        # lying: local z -> horizontal; the bulge radius rests on the ground
        cen = np.array((gx, gy))
        pts = np.array([cen + axis[:2] * s for s in np.linspace(-h * 0.35, h * 0.35, 7)])
        gg = gz(pts[:, 0], pts[:, 1])
        z0 = float(gg.max()) - ground_sink + rmid
        t = np.array((gx, gy, z0)) - Rm @ np.array((0, 0, h / 2))
        gap = z0 - rmid - float(gg.min())
    for a in (wood, iron):
        a.transform(Rm, t)
    GAPS.append((f"{name} bottom above lowest ground under it", float(gap)))
    out = [wood.build(col, name, mats.dark_oak("oak"), True, uv=True)]
    if iron.V:
        out.append(iron.build(col, name + "_Hoops", mats.wrought_iron(), False))
    return out


def sack(col, name, base_xy, yaw, seed, size=1.0, lean=(0.0, 0.0), z_base=None, cloth=(0.2, 0.155, 0.1)):
    """A slumped grain sack with a rolled open top and a mound of grain in the mouth (about 0.62 tall x 0.55 across at size 1): lumpy,
    creased and leaning, standing on its flat bottom."""
    rs = np.random.default_rng(seed)
    nt, na = 34, 44
    tt = np.linspace(0, 1, nt)
    a = np.linspace(0, 2 * np.pi, na, endpoint=False)
    prof = 0.5 * 0.55 * size * np.interp(tt, [0, 0.04, 0.18, 0.5, 0.78, 0.88, 0.93, 0.97, 1.0], [0.8, 0.96, 1.04, 0.98, 0.9, 0.84, 0.95, 0.9, 0.78])
    hh = 0.62 * size
    z = tt * hh * (1 - 0.06 * np.sin(tt * math.pi))
    ph = rs.uniform(0, 6.28, 4)
    crease = 0.07 * np.sin(a[None, :] * 5 + ph[0] + tt[:, None] * 4) * (0.3 + tt[:, None]) + 0.04 * np.sin(a[None, :] * 9 + ph[1] - tt[:, None] * 7)
    lump = 0.12 * (fb(np.cos(a)[None, :] * 1.8 + seed, np.sin(a)[None, :] * 1.8 + tt[:, None] * 2.5, seed * 0.7, 3) - 0.5) * 2
    rr = prof[:, None] * (1 + crease + lump)
    # the mouth rolls over: the rim flares at t ~ 0.93
    x = rr * np.cos(a)[None, :] * 1.1
    y = rr * np.sin(a)[None, :] * 0.9
    bend = lean[0] * tt ** 2 * hh
    V = np.stack([x + bend[:, None], y + lean[1] * tt[:, None] ** 2 * hh, np.broadcast_to(z[:, None], x.shape) + 0.025 * np.sin(a)[None, :] * np.sin(tt * np.pi)[:, None]], -1)
    Q = []
    for i in range(nt - 1):
        for j in range(na):
            j1 = (j + 1) % na
            Q.append([i * na + j, i * na + j1, (i + 1) * na + j1, (i + 1) * na + j])
    # grain mound closing the mouth
    ring = V[-1]
    cen = ring.mean(0) + np.array((0, 0, 0.045))
    mound = [cen + (ring[j] - cen) * 0.0 for j in range(1)]
    inner = np.array([cen + (ring[j] - ring[:, :].mean(0)) * 0.55 + np.array((0, 0, 0.0)) for j in range(na)])
    inner[:, 2] = cen[2] + 0.02 * (fb(inner[:, 0] * 20, inner[:, 1] * 20, seed, 2) - 0.5)
    Vall = np.concatenate([V.reshape(-1, 3), inner, [cen + np.array((0, 0, 0.03))]])
    base_n = nt * na
    for j in range(na):
        j1 = (j + 1) % na
        Q.append([(nt - 1) * na + j, (nt - 1) * na + j1, base_n + j1, base_n + j])
    Tm = [[base_n + na, base_n + j, base_n + (j + 1) % na] for j in range(na)]
    cap = [[j, (j + 1) % na, 0] for j in range(1, na - 1)]
    Vf = Vall @ rot_z(yaw).T
    gx, gy = base_xy
    pts = np.array([(gx + 0.22 * math.cos(q), gy + 0.22 * math.sin(q)) for q in np.linspace(0, 2 * np.pi, 8, endpoint=False)])
    gg = gz(pts[:, 0], pts[:, 1])
    z0 = float(gg.max()) - 0.07 if z_base is None else z_base
    P = Vf + np.array((gx, gy, z0))
    GAPS.append((f"{name} sack base above lowest ground", float(z0 - gg.min())))
    return mk(col, name, P, [np.array(Q), np.array(Tm + cap)], cloth_mat("MAT_ext2_gatecourt_sack", cloth), True)


def bucket(col, name, base, yaw, seed, hung=False, tilt=0.0, bail=True):
    """An oak stave bucket with two iron hoops and a rope-handled iron bail, as 14 staves; base = its foot centre."""
    rs = np.random.default_rng(seed)
    ns, nz = 14, 8
    h, rb, rt = 0.3, 0.155, 0.19
    wood, iron = Acc(), Acc()
    zz = np.linspace(0, h, nz)
    Rz = rb + (rt - rb) * zz / h
    for i in range(ns):
        a0, a1 = 2 * np.pi * i / ns, 2 * np.pi * (i + 1) / ns
        cols = np.linspace(a0, a1, 3)
        off = rs.normal(0, 0.001)
        rr = Rz[:, None] + off - 0.003 * np.abs(2 * (cols - a0) / (a1 - a0) - 1)[None, :] ** 6 + 0.0018
        zg = zz[:, None] + 0 * rr
        V = np.stack([rr * np.cos(cols)[None, :], rr * np.sin(cols)[None, :], zg], -1).reshape(-1, 3)
        uv = np.stack([zg.ravel(), (cols[None, :] * rb + 0 * rr).ravel()], 1)
        wood.add(V, grid_quads(nz, 3), uv=uv)
        ri = rr[-1] - 0.016
        Vr = np.concatenate([np.stack([rr[-1] * np.cos(cols), rr[-1] * np.sin(cols), np.full(3, h)], 1), np.stack([ri * np.cos(cols), ri * np.sin(cols), np.full(3, h)], 1)])
        wood.add(Vr, [[0, 1, 4, 3], [1, 2, 5, 4]], uv=np.zeros((6, 2)))
        Vi = np.concatenate([np.stack([ri * np.cos(cols), ri * np.sin(cols), np.full(3, h)], 1), np.stack([(ri + 0.004) * np.cos(cols), (ri + 0.004) * np.sin(cols), np.full(3, 0.02)], 1)])
        wood.add(Vi, [[1, 0, 3, 4], [2, 1, 4, 5]][::-1], uv=np.zeros((6, 2)))
    # inner floor (dark) so it is not hollow
    t = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    Vf = np.concatenate([np.stack([0.14 * np.cos(t), 0.14 * np.sin(t), np.full(20, 0.02)], 1), [[0, 0, 0.02]]])
    wood.add(Vf, T=[[20, (j + 1) % 20, j] for j in range(20)], uv=np.zeros((21, 2)))
    for zh in (0.05, 0.24):
        ring_acc(iron, zh, float(np.interp(zh, zz, Rz)) + 0.001, 0.03, 0.006, 30, seed=seed)
    # bail: iron arc from ears
    if bail:
        th = np.linspace(0, math.pi, 14)
        ear = 0.185
        arc = np.stack([ear * np.cos(th), np.zeros(14), h - 0.02 + 0.2 * np.sin(th) ** 0.9], 1)
        P = arc[None]
        V, F = L.tubes(P, np.full((1, 14), 0.0045), 5)
        iron.add(V, F)
    R = rot_z(yaw) @ rot_x(tilt)
    z0 = float(gz1(base[0], base[1])) - 0.05 if not hung else base[2]
    t_ = np.array((base[0], base[1], z0))
    for a in (wood, iron):
        a.transform(R, t_)
    out = [wood.build(col, name, mats.dark_oak("oak"), True, uv=True), iron.build(col, name + "_Iron", mats.wrought_iron(), False)]
    if not hung:
        GAPS.append((f"{name} foot above ground", float(z0 - gz1(base[0], base[1]))))
    return out


# ------------------------------------------------------------------------------------------------ the well
def ring_course(col, name, c, z0, z1, r_in, r_out, n_blocks, phase, seed, groove_at=None, top_z=None, tone=0.5):
    """One course of a round kerb: separate wedge blocks (6 mm joints), rounded top edges, each block its own height and face; the top
    course may carry worn rope grooves (groove_at = angles). Returns (object, ground gap)."""
    rs = np.random.default_rng(seed)
    cuts = np.cumsum(rs.uniform(0.75, 1.25, n_blocks))
    cuts = phase + 2 * np.pi * np.concatenate([[0], cuts]) / cuts[-1]
    acc = Acc()
    attr = []
    gapw = 0.006
    for b in range(n_blocks):
        a0, a1 = cuts[b], cuts[b + 1]
        na, nr = 14, 10
        ang = np.linspace(a0, a1, na)
        # per block tilt and height
        dh = rs.normal(0, 0.004)
        ro = r_out + rs.normal(0, 0.004)
        ri = r_in + rs.normal(0, 0.004)
        rad = np.linspace(ri, ro, nr)
        A, R = np.meshgrid(ang, rad, indexing="ij")
        # edge distance (m) to the block's outline for rounding and joints
        da = np.minimum(A - a0, a1 - A) * (0.5 * (r_in + r_out))
        dr = np.minimum(R - ri, ro - R)
        de = np.minimum(da, dr)
        rnd = 0.018
        top = z1 + dh - rnd * (1 - np.sqrt(np.clip(1 - np.clip(1 - de / rnd, 0, 1) ** 2, 0, 1))) * 0.9
        top = top + 0.007 * (fb(A * 5 + seed, R * 9, b, 3) - 0.5) + 0.012 * (fb(A * 2.4, R * 3 + seed, 1.5, 2) - 0.5)
        if groove_at is not None:
            for ga in groove_at:
                dd = (A - ga) * 0.5 * (r_in + r_out)
                top = top - 0.016 * np.exp(-(dd / 0.026) ** 2) * (1 - 0.3 * fb(R * 20, A * 5, 2, 2))
            top = top - 0.0045 * np.clip(fb(A * 14, R * 14, seed, 2) - 0.5, 0, 1) * 4
        top = np.maximum(top, z0 + 0.05)
        # top surface vertices; shrink ends by half a joint
        Aj = A + (np.where(np.arange(na)[:, None] == 0, 1, 0) - np.where(np.arange(na)[:, None] == na - 1, 1, 0)) * gapw / (0.5 * (r_in + r_out)) * 0.5
        top_v = np.stack([c[0] + R * np.cos(Aj), c[1] + R * np.sin(Aj), top], -1).reshape(-1, 3)
        acc.add(top_v, grid_quads(na, nr))
        # outer and inner wall (columns of 3), end walls
        for rr_, flip in ((ro, False), (ri, True)):
            zs = np.array([z0, 0.5 * (z0 + z1), z1])
            aa = np.linspace(a0, a1, na)
            Aw = aa[:, None] * np.ones((1, 3)) + (np.where(np.arange(na)[:, None] == 0, 1, 0) - np.where(np.arange(na)[:, None] == na - 1, 1, 0)) * gapw / (0.5 * (r_in + r_out)) * 0.5
            Rw = rr_ + 0.005 * (fb(Aw * 7 + seed, zs[None, :] * 8, b, 3) - 0.5) * np.array((0.2, 1.0, 1.0))[None, :]
            ztop = np.interp(rr_, rad, top[0]) if False else None
            tz = np.array([top[i, -1 if not flip else 0] for i in range(na)])
            Zw = np.stack([np.full(na, z0), 0.5 * (z0 + tz), tz], 1)
            Vw = np.stack([c[0] + Rw * np.cos(Aw), c[1] + Rw * np.sin(Aw), Zw], -1).reshape(-1, 3)
            q = grid_quads(na, 3)
            acc.add(Vw, q[:, ::-1] if flip else q)
        for a_, sgn in ((a0, 1), (a1, -1)):
            aj = a_ + sgn * gapw / (0.5 * (r_in + r_out)) * 0.5
            Ve = np.array([(c[0] + ri * math.cos(aj), c[1] + ri * math.sin(aj), z0), (c[0] + ro * math.cos(aj), c[1] + ro * math.sin(aj), z0),
                           (c[0] + ro * math.cos(aj), c[1] + ro * math.sin(aj), top[0 if sgn > 0 else -1, -1]), (c[0] + ri * math.cos(aj), c[1] + ri * math.sin(aj), top[0 if sgn > 0 else -1, 0])])
            acc.add(Ve, [[0, 1, 2, 3]] if sgn > 0 else [[3, 2, 1, 0]])
        # attributes per vertex written in the same order as the vertices above: tone per block, damp by height
        attr.append(None)
    V = np.concatenate(acc.V)
    base = z0
    t = np.clip(tone + 0.3 * (fb(V[:, 0] * 3 + seed, V[:, 1] * 3, V[:, 2] * 3, 3) - 0.5), 0, 1)
    damp = np.clip(1.0 - (V[:, 2] - c[2]) / 0.6, 0, 1) * 0.8 * (0.5 + fb(V[:, 0] * 4, V[:, 1] * 4, 2, 3))
    moss = np.clip((fb(V[:, 0] * 6 + seed, V[:, 1] * 6, V[:, 2] * 3, 3) - 0.55) * 3, 0, 1) * 0.35
    A4 = np.stack([t, np.clip(0.25 * fb(V[:, 0] * 2, V[:, 1] * 2, 5, 3), 0, 1), np.clip(damp + moss, 0, 1), np.full(len(V), 0.25)], 1)
    ob = acc.build(col, name, C.castle_stone(), True, attr=("h2m", A4))
    return ob


def well(col, spec, seed=300):
    wx, wy = spec.WELL
    g0 = float(gz(np.array([wx + 0.9 * math.cos(q) for q in np.linspace(0, 6.28, 16)]), np.array([wy + 0.9 * math.sin(q) for q in np.linspace(0, 6.28, 16)])).max())
    gmin = float(gz(np.array([wx + 0.9 * math.cos(q) for q in np.linspace(0, 6.28, 16)]), np.array([wy + 0.9 * math.sin(q) for q in np.linspace(0, 6.28, 16)])).min())
    cz = g0 - 0.12                       # foot of the kerb, sunk into the mud
    R_out, R_in = 0.95, 0.60
    hts = [0.24, 0.23, 0.22, 0.19]
    zs = np.concatenate([[cz], cz + np.cumsum(hts)])
    ztop = zs[-1]
    c = (wx, wy, cz)
    rot = 0.3
    objs = []
    for k in range(4):
        grooves = (rot + 3.38, rot + 3.47, rot + 3.58, rot + 3.7, rot + 0.2) if k == 3 else None
        objs.append(ring_course(col, f"Well_Kerb{k}", c, zs[k], zs[k + 1], R_in + 0.01 * (k == 3) * -1, R_out + (0.02 if k == 3 else 0.0), 11 + (k % 2), seed + k * 0.6 + 0.5 * k, seed + k, grooves, tone=0.45 + 0.05 * k))
    GAPS.append(("well kerb foot above lowest ground under it", float(cz - gmin)))
    # the shaft below: a dark stone cylinder, and the water
    zw = g0 - 0.55
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    nz = 10
    zz = np.linspace(ztop - 0.1, zw - 0.8, nz)
    Vs = np.stack([wx + (R_in - 0.005 + 0.012 * (fb(np.cos(t)[None, :] * 4 + seed, np.sin(t)[None, :] * 4, zz[:, None] * 3, 3) - 0.5)) * np.cos(t)[None, :],
                   wy + (R_in - 0.005 + 0.012 * (fb(np.cos(t)[None, :] * 4 + seed, np.sin(t)[None, :] * 4, zz[:, None] * 3, 3) - 0.5)) * np.sin(t)[None, :],
                   zz[:, None] + 0 * t[None, :]], -1).reshape(-1, 3)
    Qs = []
    for i in range(nz - 1):
        for j in range(40):
            j1 = (j + 1) % 40
            Qs.append([i * 40 + j1, i * 40 + j, (i + 1) * 40 + j, (i + 1) * 40 + j1])
    at = np.stack([np.full(len(Vs), 0.3), np.full(len(Vs), 0.4), np.full(len(Vs), 0.9), np.full(len(Vs), 0.4)], 1)
    objs.append(mk(col, "Well_Shaft", Vs, np.array(Qs), C.castle_stone(), True, attr=("h2m", at)))
    # water, black and glossy
    rr = np.linspace(0, R_in, 5)
    Vw = np.concatenate([np.stack([wx + r * np.cos(t), wy + r * np.sin(t), np.full(40, zw)], 1) for r in rr[1:]] + [[(wx, wy, zw)]])
    Fw = []
    for i in range(3):
        for j in range(40):
            j1 = (j + 1) % 40
            Fw.append([i * 40 + j, i * 40 + j1, (i + 1) * 40 + j1, (i + 1) * 40 + j])
    Tw = [[4 * 40, (j + 1) % 40, j] for j in range(40)]
    objs.append(mk(col, "Well_Water", Vw, [np.array(Fw), np.array(Tw)], water_mat(), True))
    # --- oak frame: two posts at the ends of the windlass, tie beams, rafters, ridge, purlins, braces
    yaw = 0.35 + 0.5 * 0   # axis of the windlass (plan angle)
    a = np.array((math.cos(yaw), math.sin(yaw), 0.0))
    b = np.array((-math.sin(yaw), math.cos(yaw), 0.0))
    cen = np.array((wx, wy, 0.0))
    PA = 1.2                                         # posts at +-PA along the windlass axis
    gl = lambda p: float(gz1(p[0], p[1]))
    items = []
    zt_post = 2.7
    zr_axis = ztop + 0.78                            # windlass roller axis
    for s in (-1, 1):
        base = cen + a * PA * s
        zb = gl(base) - 0.2
        items.append(dict(p0=tuple(base + UPV * zb), p1=tuple(base + UPV * (g0 + zt_post)), b=0.2, d=0.2, up=tuple(b), chamfer=0.02))
        # tie beam on top, across
        tb0, tb1 = base - b * 1.02, base + b * 1.02
        items.append(dict(p0=tuple(tb0 + UPV * (g0 + zt_post + 0.09)), p1=tuple(tb1 + UPV * (g0 + zt_post + 0.09)), b=0.14, d=0.18, sag=0.006))
        # knee braces from the post down toward the kerb side (along the axis) and across
        for sd in (-1, 1):
            items.append(dict(p0=tuple(base + UPV * (g0 + zt_post - 0.95)), p1=tuple(base + b * sd * 0.62 + UPV * (g0 + zt_post - 0.1)), b=0.09, d=0.11))
        # feet stones
    # roof: rafters from tie beam ends up to the ridge
    zridge = g0 + zt_post + 0.09 + 0.72
    for s in (-1, 1):
        base = cen + a * PA * s
        for sd in (-1, 1):
            items.append(dict(p0=tuple(base + b * sd * 1.02 + UPV * (g0 + zt_post + 0.2)), p1=tuple(base + UPV * (zridge - 0.06)), b=0.09, d=0.12))
        items.append(dict(p0=tuple(base + UPV * (g0 + zt_post + 0.18)), p1=tuple(base + UPV * (zridge - 0.12)), b=0.1, d=0.1))
    # ridge and purlins
    items.append(dict(p0=tuple(cen - a * 1.42 + UPV * (zridge - 0.02)), p1=tuple(cen + a * 1.42 + UPV * (zridge - 0.02)), b=0.13, d=0.14, sag=0.012))
    for sd in (-1, 1):
        items.append(dict(p0=tuple(cen - a * 1.4 + b * sd * 0.52 + UPV * (g0 + zt_post + 0.2 + 0.36 - 0.02)), p1=tuple(cen + a * 1.4 + b * sd * 0.52 + UPV * (g0 + zt_post + 0.2 + 0.36 - 0.02)), b=0.1, d=0.1))
        items.append(dict(p0=tuple(cen - a * 1.35 + b * sd * 1.02 + UPV * (g0 + zt_post + 0.2)), p1=tuple(cen + a * 1.35 + b * sd * 1.02 + UPV * (g0 + zt_post + 0.2)), b=0.1, d=0.1))
        # rafters between the frames (common rafters in the overhang) are the roof boards; windlass bearings
    objs += timber.members(col, PREFIX + "Well_Frame", items, seed=seed + 7)
    # roof
    rhalf = 1.08
    objs += C.pitched_roof(col, PREFIX + "Well_Roof", tuple(cen - a * 1.32 + (0, 0, 0))[:2], tuple(cen + a * 1.32)[:2], rhalf, g0 + zt_post + 0.2 + 0.08 - (zridge - 0.06 - (g0 + zt_post + 0.2)) * (rhalf - 1.02) / 1.02, zridge + 0.1, 0.22, 0.03, 0.24, 0.3, 0.02, [(1, 0.7, 0.4, 0.28)], seed + 4)
    # windlass: oak roller on iron gudgeons, crank at one end, rope coiled with the bucket hanging
    r0 = cen + UPV * zr_axis
    roller = timber.turned(col, PREFIX + "Well_Roller", tuple(r0 - a * 1.15), [(0.05, 0), (0.055, 0.12), (0.105, 0.13), (0.105, 2.5), (0.07, 2.52), (0.05, 2.6)], seed + 5, axis=tuple(a), sides=18)
    objs += roller
    # crank: an iron arm off the end of the roller, a short drop, and an oak grip
    cr0 = r0 + a * 1.43
    objs += metal.bar(col, PREFIX + "Well_Crank", [tuple(cr0 - a * 0.05), tuple(cr0 + a * 0.03), tuple(cr0 + a * 0.03 - UPV * 0.14), tuple(cr0 + a * 0.03 - UPV * 0.3), tuple(cr0 + a * 0.2 - UPV * 0.3)], (0.035, 0.03), round_=True, smooth=3, sides=8)
    objs += timber.turned(col, PREFIX + "Well_CrankGrip", tuple(cr0 + a * 0.12 - UPV * 0.3), [(0.02, 0.0), (0.03, 0.03), (0.036, 0.1), (0.03, 0.19), (0.02, 0.22)], seed + 6, axis=tuple(a), sides=12)
    for s in (-1, 1):
        post = cen + a * PA * s
        objs += metal.bars(col, PREFIX + f"Well_Bearing{'LR'[(s + 1) // 2]}", [(tuple(post + UPV * (zr_axis - 0.12) - b * 0.14), tuple(post + UPV * (zr_axis - 0.12) + b * 0.14), (0.05, 0.02))], round_=False)
    # rope: 5 turns on the roller, then down into the well with the bucket
    turns = 7
    th = np.linspace(0, 2 * np.pi * turns, 140)
    coil = np.array([r0 + a * (-0.5 + 0.0165 * 3 * t_ / (2 * np.pi)) + (b * math.cos(t_) + UPV * math.sin(t_)) * 0.118 for t_ in th])
    last = coil[-1]
    drop = np.array([last + (b * 0.0 - UPV * 0.0) + b * 0.0, last + UPV * -0.05])
    bz = ztop + 0.14
    bkt = np.array((last[0], last[1], bz + 0.0))
    path = list(coil) + [last + (np.array((0, 0, -1.0)) * 0.25), np.array((last[0], last[1], 0.5 * (last[2] + bz + 0.46)))] + [np.array((last[0], last[1], bz + 0.46))]
    # bucket hangs from the rope end, 14 cm above the kerb top, off the shaft centre
    objs.append(rope(col, PREFIX + "Well_Rope", path, 0.013, seed=seed))
    objs += bucket(col, PREFIX + "Well_Bucket", (last[0], last[1], bz), 0.4, seed + 9, hung=True)
    GAPS.append(("well bucket swings above the kerb top", float(bz - ztop)))
    # puddle ring round the foot of the kerb: flat water at the lowest local ground level, irregular outline
    zp = float(np.percentile(gz(wx + 1.6 * np.cos(np.linspace(0, 6.28, 24)), wy + 1.6 * np.sin(np.linspace(0, 6.28, 24))), 60)) + 0.012
    nA, nR = 60, 5
    aa = np.linspace(0, 2 * np.pi, nA, endpoint=False)
    outer = 1.55 + 0.38 * (fb(np.cos(aa) * 1.6 + seed, np.sin(aa) * 1.6, 0.5, 3) - 0.35)
    radii = np.linspace(R_out - 0.02, 1.0, nR)[:, None] * 0 + np.linspace(0, 1, nR)[:, None] * (outer[None, :] - (R_out - 0.03)) + (R_out - 0.03)
    Vp = np.stack([wx + radii * np.cos(aa)[None, :], wy + radii * np.sin(aa)[None, :], np.full(radii.shape, zp)], -1).reshape(-1, 3)
    Qp = []
    for i in range(nR - 1):
        for j in range(nA):
            j1 = (j + 1) % nA
            Qp.append([i * nA + j, i * nA + j1, (i + 1) * nA + j1, (i + 1) * nA + j])
    objs.append(mk(col, "Well_Puddle", Vp, np.array(Qp), water_mat(), True))
    return objs


def water_mat():
    def make(g):
        g.bsdf.inputs["Base Color"].default_value = (0.012, 0.016, 0.018, 1)
        g.bsdf.inputs["Roughness"].default_value = 0.04
        g.bsdf.inputs["Specular IOR Level"].default_value = 0.9
        g.bump(g.noise(14.0, 3.0, 0.5), 0.08, 0.004)
    return _mat("MAT_ext2_gatecourt_water", make)


# ------------------------------------------------------------------------------------------------ the hay cart
def straw_blade_mesh(name):
    me = bpy.data.meshes.get(name)
    if me is not None:
        return me
    sides, seg = 4, 4
    V, F = [], []
    for k in range(seg + 1):
        t = k / seg
        r = 0.0035 * (1 - 0.85 * t ** 2.0)
        for q in range(sides):
            a = 2 * math.pi * q / sides
            V.append((r * math.cos(a), r * math.sin(a), -0.5 + t))
    for k in range(seg):
        for q in range(sides):
            q1 = (q + 1) % sides
            F.append((k * sides + q, k * sides + q1, (k + 1) * sides + q1, (k + 1) * sides + q))
    me = bpy.data.meshes.new(name)
    me.from_pydata(V, [], F)
    me.materials.append(mats.straw())
    return me


def cart(col, spec, axle_xy=(-3.8, 11.2), yaw=math.pi + 0.28, seed=500):
    """A two-wheeled hay cart tipped forward on its shafts: spoked oak wheels with iron tyres, a boarded bed with side boards and stakes, a
    dropped tail-board, a load of straw spilling out. Local frame: x forward along the shafts, y across, z up, origin at the axle."""
    rs = np.random.default_rng(seed)
    R_w = 0.72
    ax, ay = axle_xy
    c, s = math.cos(yaw), math.sin(yaw)
    fwd = np.array((c, s, 0.0))
    lat = np.array((-s, c, 0.0))
    ywh = 0.64                                    # wheel centres across the axle
    # ground under the wheels and the shaft tips
    def Gz(px, py):
        return float(gz1(px, py))
    gw = [Gz(*(np.array((ax, ay)) + lat[:2] * y)) for y in (-ywh, ywh)]
    zax = max(gw) + R_w - 0.05                    # axle height, wheels sunk 5 cm
    tip_len, bz_ = 2.32, 0.1
    # tilt: solve so the shaft ends rest on the ground
    def tip_z(a, y):
        x = tip_len
        zloc = -x * math.sin(a) + bz_ * math.cos(a) - 0.06 / math.cos(a)
        return zax + zloc
    best = None
    for a in np.linspace(0.15, 0.5, 120):
        e = 0
        for y in (-0.45, 0.45):
            p = np.array((ax, ay)) + fwd[:2] * (tip_len * math.cos(a)) + lat[:2] * y
            e += abs(tip_z(a, y) - (Gz(*p) - 0.02))
        if best is None or e < best[0]:
            best = (e, a)
    tilt = best[1]

    def T(p):
        x, y, z = p
        xr = x * math.cos(tilt) + z * math.sin(tilt)
        zr = -x * math.sin(tilt) + z * math.cos(tilt)
        return tuple(np.array((ax, ay, zax)) + fwd * xr + lat * y + UPV * zr)
    objs = []
    # wheels
    for wi, y in enumerate((-ywh, ywh)):
        tag = "LR"[wi]
        th0 = rs.uniform(0, 1)
        sp = []
        for k in range(12):
            a = 2 * math.pi * (k + th0 * 0.05) / 12
            p0 = (0.075 * math.cos(a), y, 0.075 * math.sin(a))
            p1 = (0.63 * math.cos(a), y, 0.63 * math.sin(a))
            sp.append(dict(p0=T(p0), p1=T(p1), a=0.05, b=0.062, a1=0.04))
        sp = [dict(p0=it["p0"], p1=it["p1"], a=0.052, b=0.06, chamfer=0.006, wear=0.7) for it in sp]
        objs += timber.joinery(col, PREFIX + f"Cart_Spokes{tag}", sp, seed=seed + wi)
        fel = []
        for k in range(12):
            a0, a1 = 2 * math.pi * k / 12, 2 * math.pi * (k + 1) / 12
            rr = 0.655
            fel.append(dict(p0=T((rr * math.cos(a0), y, rr * math.sin(a0))), p1=T((rr * math.cos(a1), y, rr * math.sin(a1))), a=0.075, b=0.07, chamfer=0.004, stop=0.0, wear=0.6))
        objs += timber.joinery(col, PREFIX + f"Cart_Felloes{tag}", fel, seed=seed + 5 + wi)
        hub_base = T((0, y - 0.11, 0))
        ax_dir = (0.0, 1.0, 0.0)
        objs += timber.turned(col, PREFIX + f"Cart_Hub{tag}", hub_base, [(0.05, 0), (0.07, 0.015), (0.098, 0.05), (0.108, 0.11), (0.098, 0.17), (0.07, 0.205), (0.05, 0.22)], seed + wi, axis=ax_dir, sides=20)
        iron = mats.wrought_iron()
        tyre = C.lathe(col, PREFIX + f"Cart_Tyre{tag}", T((0, y, 0)), [(0.672, -0.042), (0.725, -0.042), (0.727, 0.042), (0.672, 0.042), (0.672, -0.042)], iron, 64, ax_dir, False)
        objs += [tyre]
        for hz in (-0.085, 0.085):
            objs.append(C.lathe(col, PREFIX + f"Cart_HubBand{tag}{int(hz * 100)}", T((0, y + hz, 0)), [(0.098, -0.014), (0.112, -0.014), (0.112, 0.014), (0.098, 0.014), (0.098, -0.014)], iron, 20, ax_dir, False))
        # nails in the tyre
        nails = [T((0.726 * math.cos(2 * math.pi * (k + 0.4) / 18), y + (-0.025 if k % 2 else 0.025), 0.726 * math.sin(2 * math.pi * (k + 0.4) / 18))) for k in range(18)]
        # axle ends: linch pin
        objs += metal.bars(col, PREFIX + f"Cart_Linch{tag}", [(T((0.0, y + 0.15 * (1 if y > 0 else -1), -0.02)), T((0.0, y + 0.15 * (1 if y > 0 else -1), -0.12)), (0.03, 0.012))], round_=False)
        # ground check under the tyre
        pwheel = np.array(T((0, y, -0.725)))
        GAPS.append((f"cart wheel {tag} tyre above ground", float(pwheel[2] - Gz(pwheel[0], pwheel[1]))))
    for y_ in (-0.47, 0.47):
        pt = np.array(T((tip_len, y_ * 0.88, bz_ - 0.06)))
        GAPS.append((f"cart shaft tip {'LR'[y_ > 0]} underside above ground", float(pt[2] - Gz(pt[0], pt[1]))))
    # axle
    objs += timber.joinery(col, PREFIX + "Cart_Axle", [dict(p0=T((0, -0.86, -0.0)), p1=T((0, 0.86, -0.0)), a=0.11, b=0.12, chamfer=0.01)], seed=seed + 9)
    # bearers and shafts (continuous), cross members, floor
    bearers = []
    for y in (-0.47, 0.47):
        bearers.append(dict(p0=T((-1.08, y, 0.07)), p1=T((tip_len, y * 0.88, 0.1)), a=0.075, b=0.12, chamfer=0.009, wear=0.8))
    objs += timber.joinery(col, PREFIX + "Cart_Shafts", bearers, seed=seed + 10)
    cross = [dict(p0=T((x, -0.5, 0.09)), p1=T((x, 0.5, 0.09)), a=0.09, b=0.1, chamfer=0.006) for x in (-1.0, -0.45, 0.1, 0.62, 0.95)]
    objs += timber.joinery(col, PREFIX + "Cart_Cross", cross, seed=seed + 11)
    # bracket brace shaft to cross bar at the front
    # floor boards: 8 boards along x, uneven, one split
    fl = []
    yy = np.linspace(-0.545, 0.545, 9)
    for i in range(8):
        y = 0.5 * (yy[i] + yy[i + 1])
        x0 = -1.06 + rs.uniform(-0.02, 0.0)
        x1 = 1.02 + rs.uniform(0, 0.02)
        fl.append(dict(p0=T((x0, y, 0.162 + rs.normal(0, 0.002))), p1=T((x1, y, 0.162 + rs.normal(0, 0.002))), a=yy[i + 1] - yy[i] - 0.006, b=0.026, chamfer=0.002, wear=0.9))
    objs += timber.joinery(col, PREFIX + "Cart_Floor", fl, seed=seed + 12, kind="floor")
    # side boards (3 each side), stakes
    side = []
    for y, sg in ((-0.56, -1), (0.56, 1)):
        for k in range(3):
            z = 0.17 + 0.15 * k
            x0, x1 = (-1.07, 1.03) if not (k == 2 and sg < 0) else (-1.07, 0.35 + 0.0)   # one top board broken short
            side.append(dict(p0=T((x0, y, z + 0.075)), p1=T((x1, y, z + 0.075)), a=0.022, b=0.138, chamfer=0.003, wear=0.8))
    objs += timber.joinery(col, PREFIX + "Cart_Sides", side, seed=seed + 13, kind="floor")
    stakes = []
    for y in (-0.6, 0.6):
        for x in (-1.0, -0.5, 0.0, 0.5, 0.98):
            stakes.append(dict(p0=T((x, y, 0.1)), p1=T((x + rs.normal(0, 0.01), y, 0.72 + rs.normal(0, 0.02))), a=0.055, b=0.07, chamfer=0.007, stop=0.05))
    objs += timber.joinery(col, PREFIX + "Cart_Stakes", stakes, seed=seed + 14)
    # head board (front) and the tail-board let down on chains: hanging from one side, resting on the ground? keep it hung at 45 degrees by two chains
    objs += timber.joinery(col, PREFIX + "Cart_Head", [dict(p0=T((1.03, -0.56, 0.17 + 0.075 + 0.15 * k)), p1=T((1.03, 0.56, 0.17 + 0.075 + 0.15 * k)), a=0.024, b=0.14, chamfer=0.003, wear=0.8) for k in range(3)], seed=seed + 15, kind="floor")
    # the tail board: dropped, hanging from its lower hinges and held by two short chains from the stakes
    tb_hinge = np.array((-1.1, 0.0, 0.17))
    fall = math.radians(55)
    # tail board (3 planks) hinged at the bed's rear, hanging down behind: planks lie along y
    tail = []
    for k in range(3):
        z = 0.17 - 0.16 * k - 0.07
        tail.append(dict(p0=T((-1.13 - 0.0 * k, -0.56, z)), p1=T((-1.13, 0.56, z)), a=0.024, b=0.15, chamfer=0.003, wear=0.8))
    objs += timber.joinery(col, PREFIX + "Cart_Tail", tail, seed=seed + 16, kind="floor")
    # iron: strap hinges on the tail board, corner straps on the side boards
    objs += metal.bars(col, PREFIX + "Cart_Straps", [(T((-1.1, y, 0.19)), T((-1.1, y, -0.05)), (0.05, 0.008)) for y in (-0.5, 0.0, 0.5)] +
                       [(T((x, -0.6, 0.2)), T((x, -0.6, 0.62)), (0.04, 0.007)) for x in (-0.25, 0.75)] + [(T((x, 0.6, 0.2)), T((x, 0.6, 0.62)), (0.04, 0.007)) for x in (-0.25, 0.75)], round_=False)
    # the load: a heap of straw in the bed, blades combed over it and spilling out
    blade = straw_blade_mesh("EXT2_Gatecourt_StrawBlade_mesh")
    nx, ny = 56, 28
    xs = np.linspace(-1.0, 0.98, nx)
    ys = np.linspace(-0.55, 0.55, ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    dome = (0.36 * np.sqrt(np.clip(1 - (X / 1.12 + 0.12) ** 2, 0, 1)) * np.sqrt(np.clip(1 - (Y / 0.62) ** 2, 0, 1)) + 0.04) * (0.8 + 0.4 * fb(X * 1.5 + seed, Y * 2, 0.2, 3))
    dome = dome + 0.05 * (fb(X * 7, Y * 7, 1, 3) - 0.5)
    ztop_ = 0.18 + dome
    Hp = np.stack([X, Y, ztop_], -1).reshape(-1, 3)
    Hw = np.array([T(p) for p in Hp])
    Qh = grid_quads(nx, ny)
    # flatten the edge of the mound into the bed
    objs.append(mk(col, "Cart_Heap", Hw, Qh, mats.straw(), True))
    # blades: over the dome (lying along random horizontal directions, a little tilted), plus a drift out of the tail and on the ground
    nb = 2600
    bx = rs.uniform(-1.0, 0.98, nb)
    by = rs.uniform(-0.58, 0.58, nb)
    dm = (0.36 * np.sqrt(np.clip(1 - (bx / 1.12 + 0.12) ** 2, 0, 1)) * np.sqrt(np.clip(1 - (by / 0.62) ** 2, 0, 1)) + 0.04)
    bz_dome = 0.18 + dm * 0.95 + 0.02
    pts = np.array([T((x, y, z)) for x, y, z in zip(bx, by, bz_dome)])
    ang = rs.uniform(0, 2 * np.pi, nb)
    upv = np.stack([np.cos(ang) * 0.92, np.sin(ang) * 0.92, rs.uniform(-0.1, 0.35, nb)], 1)
    upv = np.array([(np.array(T((v[0], v[1], v[2]))) - np.array(T((0, 0, 0)))) for v in upv])
    objs += L.scatter_at(col, PREFIX + "Cart_Straw", blade, pts, upv, None, rs.uniform(0.35, 0.8, nb), seed + 3)
    # spill on the ground under and behind the tail
    nsp = 900
    sx = rs.normal(-1.75, 0.5, nsp)
    sy = rs.normal(0.1, 0.55, nsp)
    sp_pts = np.array([np.array(T((x, y, -0.5))) for x, y in zip(sx, sy)])
    gzs = gz(sp_pts[:, 0], sp_pts[:, 1])
    sp_pts[:, 2] = gzs + 0.012 + rs.uniform(0, 0.02, nsp)
    a2 = rs.uniform(0, 2 * np.pi, nsp)
    up2 = np.stack([np.cos(a2), np.sin(a2), rs.uniform(0.0, 0.08, nsp)], 1)
    objs += L.scatter_at(col, PREFIX + "Cart_Spill", blade, sp_pts, up2, None, rs.uniform(0.25, 0.6, nsp), seed + 4)
    return objs


# ------------------------------------------------------------------------------------------------ courtyard furniture
def notched_beam(col, name, p0, p1, height, thick, notches, seed, edge="low"):
    """An oak beam from p0 to p1 (centre line), `height` tall, `thick` thick, with half-round notches cut into its lower or upper edge:
    notches = [(distance along, radius)]. A ribbon sampled every 4 mm round an 8-point section with eased arrises: real holes."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    Lx = float(np.linalg.norm(p1 - p0))
    t = (p1 - p0) / Lx
    nrm = np.cross(UPV, t)
    nrm /= np.linalg.norm(nrm)
    n = int(Lx / 0.004)
    xs = np.linspace(0, Lx, n)
    lo = np.full(n, -height / 2)
    hi = height / 2 + 0.004 * (fb(xs * 9 + seed, np.full(n, 0.5), 0.2, 2) - 0.5)
    for d, r in notches:
        k = np.abs(xs - d) < r
        prof = np.sqrt(np.clip(r * r - (xs - d) ** 2, 0, None))
        if edge == "low":
            lo = np.where(k, np.maximum(lo, -height / 2 + prof), lo)
        else:
            hi = np.where(k, np.minimum(hi, height / 2 - prof), hi)
    wob = 0.003 * (fb(xs * 14 + seed, np.full(n, 1.5), 0.7, 3) - 0.5)
    h2 = thick / 2
    e = 0.012
    # section loop (z offset kind, lateral): bottom-left arris, left face bottom, left face top, top-left arris, top-right arris, right face top, right face bottom, bottom-right arris
    rows = [(lo, -(h2 - e)), (lo + e, -h2), (hi - e, -h2), (hi, -(h2 - e)), (hi, h2 - e), (hi - e, h2), (lo + e, h2), (lo, h2 - e)]
    pts = np.array([p0 + np.outer(xs, t) + np.outer(arr, UPV) + np.outer(off + wob, nrm) for arr, off in rows])      # (8, n, 3)
    nr = len(rows)
    Q = []
    for a in range(nr):
        b = (a + 1) % nr
        i = np.arange(n - 1)
        Q.append(np.stack([a * n + i, a * n + i + 1, b * n + i + 1, b * n + i], 1))
    Q = np.concatenate(Q)
    T_ = []
    for i in (0, n - 1):
        ring = [k * n + i for k in range(nr)]
        for k in range(1, nr - 1):
            T_.append([ring[0], ring[k], ring[k + 1]])
    UV = np.stack([np.tile(xs, nr), np.repeat(np.array([0.0, 0.0, 0.1, 0.1, 0.1, 0.1, 0.0, 0.0]), n)], 1)
    acc = Acc()
    acc.add(pts.reshape(-1, 3), Q, T_, uv=UV)
    return acc.build(col, name, mats.dark_oak("oak"), False, uv=True)


def stocks(col, spec, base_xy=(-12.6, 12.4), yaw=-0.35, seed=600):
    """Village stocks on a low stone step: two posts, a fixed lower beam and a hinged upper beam with three holes each for ankles, an iron hasp,
    a seat plank behind; the oak grey and mossy at the foot."""
    x, y = base_xy
    f = np.array((math.cos(yaw), math.sin(yaw), 0.0))
    n = np.array((-math.sin(yaw), math.cos(yaw), 0.0))
    g = float(gz(np.array([x + dx for dx in (-1.1, 1.1) for _ in (0,)]), np.array([y, y])).max())
    step_top = g + 0.12
    objs = []
    objs += C.dress(stone.blocks(col, PREFIX + "Stocks_Step", [(-1.45, 1.45, -0.75, 0.75, -0.14, 0.12), (-1.5, -0.4, 0.0, 0.5, 0.0, 0.0)][:1], origin=(x, y, g), x_dir=(f[0], f[1]), seed=seed, stain=C.weather(g - 1.5, seed)))
    ox = np.array((x, y, step_top - 0.015))
    P = lambda a, b, z: tuple(ox + f * a + n * b + UPV * z)
    # posts
    posts = [dict(p0=P(a_, 0.0, -0.12), p1=P(a_ + 0.028 * (1 if a_ > 0 else -1) + 0.0 * a_, 0.012 * (1 if a_ > 0 else -1), 1.06 + 0.05 * (a_ < 0)), a=0.13, b=0.16, chamfer=0.008, stop=0.1, wear=0.2) for a_ in (-0.78, 0.78)]
    objs += timber.joinery(col, PREFIX + "Stocks_Posts", posts, seed=seed + 1)
    # the beams: lower fixed at z 0.52..0.68 ... notches on its top edge; upper hinged: notches on the lower edge
    zl, zu = 0.68, 0.78
    objs.append(notched_beam(col, PREFIX + "Stocks_Lower", P(-0.69, 0.0, zl - 0.07), P(0.69, 0.0, zl - 0.07), 0.14, 0.12, [(0.69 + d, 0.055) for d in (-0.27, 0.0, 0.27)], seed + 2, edge="top"))
    notches = [(0.42, 0.055), (0.69, 0.055), (0.96, 0.055)]
    # lower beam's upper edge notched: flip by building then using a mirrored version: simply make the notched upper beam and a lower one with notches on top
    objs.append(notched_beam(col, PREFIX + "Stocks_Upper", P(-0.69, 0.0, zu + 0.07), P(0.69, 0.0, zu + 0.07), 0.14, 0.12, [(0.69 + d, 0.055) for d in (-0.27, 0.0, 0.27)], seed + 3))
    # seat plank
    objs += timber.joinery(col, PREFIX + "Stocks_Seat", [dict(p0=P(-0.74, 0.5, 0.31), p1=P(0.74, 0.5, 0.31), a=0.28, b=0.045, wear=0.9), dict(p0=P(-0.5, 0.5, 0.0), p1=P(-0.5, 0.5, 0.29), a=0.09, b=0.09), dict(p0=P(0.5, 0.5, 0.0), p1=P(0.5, 0.5, 0.29), a=0.09, b=0.09)], seed=seed + 4, kind="floor")
    # iron hasp and hinge and a rusty padlock
    objs += metal.bars(col, PREFIX + "Stocks_Iron", [(P(0.72, -0.075, zu - 0.02), P(0.72, -0.075, zl + 0.02), (0.035, 0.008)), (P(-0.72, -0.075, zu + 0.01), P(-0.45, -0.075, zu + 0.01), (0.03, 0.007)), (P(-0.72, -0.075, zl), P(-0.45, -0.075, zl), (0.03, 0.007)),
                                                    (P(0.72, 0.075, zl + 0.01), P(0.72, 0.075, zu + 0.12), (0.03, 0.007))], round_=False)
    GAPS.append(("stocks step foot above lowest ground", float(g - 0.14 - float(gz(np.array([x - 1.4, x + 1.4, x]), np.array([y - 0.7, y + 0.7, y])).min()))))
    return objs


def chop_block(col, spec, xy=(11.9, 12.9), seed=700):
    """A chopping block (a hacked oak round) with a felling axe driven into it, chips and a split log round about."""
    rs = np.random.default_rng(seed)
    x, y = xy
    g = gz1(x, y)
    nt, nr = 48, 12
    t = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    h = 0.5
    z0 = g - 0.08
    r0 = 0.24
    zs = np.linspace(0, h, 7)
    Rk = r0 * (1 + 0.12 * (1 - zs / h) ** 2)[:, None] * (1 + 0.05 * (fb(np.cos(t)[None, :] * 3 + seed, np.sin(t)[None, :] * 3, zs[:, None] * 4, 3) - 0.5) * 2)
    top_z = h - 0.012 * (fb(np.cos(t)[None, :] * 3, np.sin(t)[None, :] * 3, 9, 2))
    V = np.stack([x + Rk * np.cos(t)[None, :], y + Rk * np.sin(t)[None, :], z0 + zs[:, None] + 0 * Rk], -1)
    # hacked top: concentric rings with a deep gouge pattern
    rr = np.linspace(0, 1, nr)
    Tt = np.stack([x + (rr[:, None] * Rk[-1][None, :]) * np.cos(t)[None, :], y + (rr[:, None] * Rk[-1][None, :]) * np.sin(t)[None, :], z0 + h + 0 * rr[:, None] + 0 * t[None, :]], -1)
    X0, Y0 = Tt[..., 0] - x, Tt[..., 1] - y
    hack = -0.03 * np.clip(fb(X0 * 14 + seed, Y0 * 14, 0.3, 3) - 0.35, 0, 1) - 0.07 * np.exp(-((X0 * 0.7 + Y0 * 0.7 - 0.03) / 0.015) ** 2) * (np.abs(X0 - Y0) < 0.12) - 0.045 * np.exp(-((Y0 + 0.07 * 0 - 0.03 + 0.4 * X0) / 0.012) ** 2) * (np.abs(X0) < 0.16)
    Tt[..., 2] += hack - 0.015 * (rr[:, None] ** 2)
    Ws = V.reshape(-1, 3)
    Wt = Tt.reshape(-1, 3)
    Qs = []
    for i in range(6):
        for j in range(nt):
            j1 = (j + 1) % nt
            Qs.append([i * nt + j, i * nt + j1, (i + 1) * nt + j1, (i + 1) * nt + j])
    Qt = []
    for i in range(nr - 1):
        for j in range(nt):
            j1 = (j + 1) % nt
            Qt.append([6 * 0 + i * nt + j, i * nt + j1, (i + 1) * nt + j1, (i + 1) * nt + j][::-1])
    acc = Acc()
    acc.add(Ws, Qs, uv=np.stack([Ws[:, 2], np.tile(t, 7) * 0.24], 1))
    acc.add(Wt, Qt, uv=np.stack([Wt[:, 0], Wt[:, 1]], 1))
    ob = acc.build(col, PREFIX + "ChopBlock", mats.dark_oak("floor"), True, uv=True)
    # axe: the blade driven 4 cm into the top of the block, the haft leaning back and up from the eye
    ang = 0.9
    cth, sth = math.cos(ang), math.sin(ang)
    top = np.array((x + 0.02, y - 0.02, z0 + h))
    loc = lambda a_, b_, c_: tuple(top + np.array((a_ * cth - b_ * sth, a_ * sth + b_ * cth, c_)))        # a_ along the cut direction (blade faces -a_), b_ across, c_ up
    iron = mats.wrought_iron()
    head = [(0.0, w_, -0.04) for w_ in (-0.065, 0.065)] + [(0.012, w_, -0.02) for w_ in (-0.072, 0.072)] + [(0.0, w_, 0.13) for w_ in (-0.088, 0.088)] + [(0.05, w_, 0.13) for w_ in (-0.05, 0.05)] + [(0.045, w_, 0.0) for w_ in (-0.04, 0.04)]
    objs = [ob, hull_obj(col, "Axe_Head", [loc(*p) for p in head], iron)]
    objs.append(hull_obj(col, "Axe_Eye", [loc(a_, b_, c_) for a_ in (0.0, 0.085) for b_ in (-0.032, 0.032) for c_ in (0.095, 0.165)], iron))
    tilt = 0.5
    p0 = np.array((0.042, 0.0, 0.13))
    p1 = p0 + np.array((math.sin(tilt) * 0.7, 0.0, math.cos(tilt) * 0.7))
    objs += timber.joinery(col, PREFIX + "Axe_Haft", [dict(p0=loc(*p0), p1=loc(*p1), a=0.03, b=0.042, chamfer=0.006, stop=0.06, wear=1.0)], seed=seed + 1, kind="floor")
    GAPS.append(("axe head edge sunk into block top", -0.04))
    # chips: 70 small wedge instances on the ground around
    chip = bpy.data.meshes.get("EXT2_Gatecourt_Chip_mesh")
    if chip is None:
        chip = bpy.data.meshes.new("EXT2_Gatecourt_Chip_mesh")
        chip.from_pydata([(-0.5, -0.3, 0), (0.5, -0.25, 0), (0.45, 0.3, 0), (-0.55, 0.28, 0), (-0.4, -0.2, 0.18), (0.45, -0.1, 0.1), (0.4, 0.2, 0.12), (-0.45, 0.2, 0.16)], [], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        chip.materials.append(mats.dark_oak("floor"))
    rc = np.abs(rs.normal(0.7, 0.4, 80)) + 0.3
    aa = rs.uniform(0, 6.28, 80)
    cp = np.stack([x + rc * np.cos(aa), y + rc * np.sin(aa), gz(x + rc * np.cos(aa), y + rc * np.sin(aa)) - 0.004], 1)
    objs += L.scatter_at(col, PREFIX + "ChopChips", chip, cp, np.tile(UPV, (80, 1)), None, rs.uniform(0.04, 0.12, 80), seed + 3)
    GAPS.append(("chopping block foot above lowest ground", float(z0 - float(gz(x + 0.27 * np.cos(t), y + 0.27 * np.sin(t)).min()))))
    return objs


_LOGV = {}


def log_mesh(kind, r, ln, seed):
    """A split or round log (setkit's firewood: bark, split faces, end grain) as a unit mesh along z, for instancing."""
    key = (kind, round(r, 3), round(ln, 2), seed)
    if key in _LOGV:
        return _LOGV[key]
    tmp = bpy.data.collections.new("T_logs")
    ob = fire.logs(tmp, "T_log", [((-ln / 2, 0.0, 0.0), (ln / 2, 0.0, 0.0), r, kind)], seed=seed)[0]
    me = ob.data
    bpy.data.objects.remove(ob)
    bpy.data.collections.remove(tmp)
    me.transform(Matrix.Rotation(-math.pi / 2, 4, "Y"))
    me.name = f"EXT2_Gatecourt_Log_mesh_{kind}_{seed}"
    me.use_fake_user = True
    if me.materials:
        me.materials[0] = darkened(me.materials[0], "MAT_ext2_gatecourt_log_weathered", (0.34, 0.33, 0.31))
    _LOGV[key] = me
    return me


def log_pile(col, spec, seed=800):
    """Split logs stacked end-on against the keep wall (x = 13.5) between y = 12 and 14.9, in a hexagonal pack of instanced logs (six
    different logs), held by two leaning stakes."""
    rs = np.random.default_rng(seed)
    y0, y1 = 12.1, 14.85
    x_wall = 13.4
    yy = np.linspace(y0, y1, 8)
    gbase = float(gz(np.full(8, 13.0), yy).max()) - 0.04
    variants = [("round", 0.085, 0.46, 31), ("half", 0.09, 0.46, 32), ("round", 0.1, 0.46, 33), ("quarter", 0.095, 0.46, 34)]
    meshes = [log_mesh(*v) for v in variants]
    groups = [([], [], [], []) for _ in variants]
    for row in range(9):
        y = y0 + 0.07 + (0.085 if row % 2 else 0.0) + 0.04 * rs.random()
        zc = gbase + 0.08 + row * 0.148
        while y < y1 - 0.06:
            k = int(rs.integers(0, len(variants)))
            kind, r, ln, _ = variants[k]
            sc = rs.uniform(0.85, 1.2)
            length = ln * sc
            slide = rs.uniform(0.0, 0.16)                         # sticks out of the stack by different amounts
            P = (x_wall - length / 2 + slide * 0.0 - 0.02 + rs.uniform(0, 0.12) * (-1), y + r * sc * 0.5, zc + rs.normal(0, 0.008))
            ax = np.array((1.0, rs.normal(0, 0.05), rs.normal(0, 0.04)))
            groups[k][0].append(P)
            groups[k][1].append(ax / np.linalg.norm(ax))
            groups[k][2].append(rs.uniform(0, 6.28))
            groups[k][3].append(sc)
            y += 2 * r * sc * 0.93 + 0.012
    objs = []
    for k, (P, U, A, S) in enumerate(groups):
        if P:
            objs += L.scatter_at(col, PREFIX + f"LogPile{k}", meshes[k], np.array(P), np.array(U), np.array(A), np.array(S), seed + k)
    st = []
    for yy_ in (y0 - 0.08, y1 + 0.06):
        st.append(dict(p0=(12.62, yy_, gbase - 0.12), p1=(12.62 + rs.normal(0, 0.02), yy_ + (-0.03 if yy_ < 13 else 0.03), gbase + 1.45), a=0.07, b=0.08, chamfer=0.01, stop=0.05, wear=0.4))
    objs += timber.joinery(col, PREFIX + "LogPile_Stakes", st, seed=seed + 1)
    GAPS.append(("log pile bottom row above ground", float(gbase + 0.08 - 0.1 - float(gz(np.full(8, 13.0), yy).min()))))
    return objs


def grindstone(col, spec, xy=(9.0, 14.4), yaw=0.5, seed=900):
    """A grindstone on an oak trestle: a worn stone wheel (0.62 across, 9 cm thick, dished by use) on an iron axle with a crank, in a water trough."""
    x, y = xy
    g = float(gz(np.array([x - 0.4, x + 0.4, x, x]), np.array([y, y, y - 0.3, y + 0.3])).max())
    f = np.array((math.cos(yaw), math.sin(yaw), 0.0))
    n = np.array((-math.sin(yaw), math.cos(yaw), 0.0))
    o = np.array((x, y, g - 0.04))
    P = lambda a, b, z: tuple(o + f * a + n * b + UPV * z)
    objs = []
    legs = []
    for s in (-1, 1):
        legs.append(dict(p0=P(0, s * 0.3, 0.0), p1=P(s * 0.0, s * 0.05, 0.75), a=0.08, b=0.07, chamfer=0.007))
    # trestle: two A frames across the axle (axle along the n direction)
    frames = []
    for s in (-1, 1):
        for sd in (-1, 1):
            frames.append(dict(p0=P(sd * 0.32, s * 0.3, 0.0), p1=P(sd * 0.04, s * 0.26, 0.78), a=0.075, b=0.07, chamfer=0.007, stop=0.05))
        frames.append(dict(p0=P(-0.16, s * 0.28, 0.32), p1=P(0.16, s * 0.28, 0.32), a=0.06, b=0.05, chamfer=0.005))
    frames.append(dict(p0=P(0, -0.33, 0.78), p1=P(0, 0.33, 0.78), a=0.07, b=0.08, chamfer=0.006))
    objs += timber.joinery(col, PREFIX + "Grindstone_Trestle", frames, seed=seed)
    # stone wheel: lathe about the axle axis (n), dished face, with chips
    wc = o + UPV * 0.78 + n * 0.0
    ax_dir = tuple(n)
    prof = [(0.03, -0.045), (0.2, -0.045), (0.3, -0.040), (0.315, -0.02), (0.31, 0.02), (0.3, 0.04), (0.2, 0.045), (0.03, 0.045), (0.03, -0.045)]
    wheel = C.lathe(col, PREFIX + "Grindstone_Wheel", tuple(wc), prof, carved_stone("MAT_ext2_gatecourt_millstone", None, None), 56, ax_dir, True)
    objs.append(wheel)
    # axle and crank
    objs += metal.bars(col, PREFIX + "Grindstone_Axle", [(P(0, -0.42, 0.78), P(0, 0.4, 0.78), (0.035, 0.035))])
    cr = o + UPV * 0.78 + n * 0.42
    objs += metal.bar(col, PREFIX + "Grindstone_Crank", [tuple(cr), tuple(cr + n * 0.04), tuple(cr + n * 0.04 + f * 0.0 + UPV * 0.0 + f * 0.17), tuple(cr + n * 0.04 + f * 0.17 + n * 0.08)], (0.03, 0.03), round_=True, smooth=3, sides=8)
    # water trough under the wheel: a trough of oak
    objs += timber.joinery(col, PREFIX + "Grindstone_Trough", [dict(p0=P(-0.0, -0.32, 0.4), p1=P(0.0, 0.32, 0.4), a=0.34, b=0.025, chamfer=0.003, wear=0.9),
                                                              dict(p0=P(-0.17, -0.32, 0.46), p1=P(-0.17, 0.32, 0.46), a=0.025, b=0.13, chamfer=0.003), dict(p0=P(0.17, -0.32, 0.46), p1=P(0.17, 0.32, 0.46), a=0.025, b=0.13, chamfer=0.003),
                                                              dict(p0=P(-0.17, -0.32, 0.46), p1=P(0.17, -0.32, 0.46), a=0.34, b=0.13, chamfer=0.003), dict(p0=P(-0.17, 0.32, 0.46), p1=P(0.17, 0.32, 0.46), a=0.34, b=0.13, chamfer=0.003)], seed=seed + 2, kind="floor")
    GAPS.append(("grindstone trestle feet above lowest ground", float(g - 0.04 - float(gz(np.array([x - 0.4, x + 0.4, x, x]), np.array([y, y, y - 0.3, y + 0.3])).min()))))
    return objs


def saddle_bar(col, spec, x0=-0.1, x1=0.95, seed=950):
    """A wall-mounted saddle bar by the stable arch: an oak pole on two forged brackets sunk into the stone, a worn leather halter and a
    horse blanket hung on it, with two buckets below."""
    wy = spec.RANGE["y0"]                       # wall face y
    z = 1.08
    objs = []
    brk = []
    for xx in (x0 + 0.05, x1 - 0.05):
        brk.append((xx, wy))
        objs += metal.bar(col, PREFIX + f"SaddleBracket{len(brk)}", [(xx, wy + 0.06, z + 0.02), (xx, wy - 0.12, z + 0.0), (xx, wy - 0.36, z - 0.02), (xx, wy - 0.42, z + 0.04)], (0.035, 0.03), smooth=3, taper=0.8)
        objs += metal.bar(col, PREFIX + f"SaddleBrace{len(brk)}", [(xx, wy + 0.06, z - 0.32), (xx, wy - 0.12, z - 0.18), (xx, wy - 0.36, z - 0.04)], (0.03, 0.025), smooth=3, taper=0.8)
    objs += timber.joinery(col, PREFIX + "SaddlePole", [dict(p0=(x0, wy - 0.4, z + 0.075), p1=(x1, wy - 0.4, z + 0.075), a=0.11, b=0.12, chamfer=0.02, stop=0.0, wear=0.9)], seed=seed)
    # a halter: leather straps hanging, a blanket draped
    leather = cloth_mat("MAT_ext2_gatecourt_leather", (0.07, 0.045, 0.03), 0.75)
    # a horse blanket thrown over the pole: back drop, over the top, front drop, with pleats and a ragged hem
    acc = Acc()
    nu, nv = 40, 30
    u = np.linspace(0, 1, nu)
    v = np.linspace(0, 1, nv)
    U, Vv = np.meshgrid(u, v, indexing="ij")
    y0p = wy - 0.4
    zp = z + 0.135                                         # top of the pole
    # profile in (y, z): back hem up to the top, over a 7 cm arc, down the front
    seg = [(y0p + 0.075, zp - 0.42), (y0p + 0.075, zp - 0.02), (y0p + 0.04, zp + 0.012), (y0p - 0.04, zp + 0.012), (y0p - 0.075, zp - 0.02), (y0p - 0.12, zp - 0.62)]
    sy = np.array([p[0] for p in seg])
    sz = np.array([p[1] for p in seg])
    d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(sy), np.diff(sz)))])
    sv = Vv * d[-1]
    yy = np.interp(sv, d, sy)
    zz = np.interp(sv, d, sz)
    pleat = 0.025 * np.sin(U * 31 + 2.0 * np.sin(U * 5)) * np.clip((np.abs(sv - 0.5 * d[-1]) / (0.5 * d[-1])) ** 1.5, 0, 1)
    yy = yy - np.sign(yy - y0p) * 0 + pleat * np.sign(yy - y0p)
    zz = zz + 0.05 * (fb(U * 6 + seed, Vv * 3, 1.0, 2) - 0.5) * (np.abs(sv - 0.5 * d[-1]) / (0.5 * d[-1])) ** 2
    xb = x0 + 0.2 + 0.6 * U + 0.015 * np.sin(Vv * 9)
    hem = 0.04 * (fb(U * 12, 0.5, seed, 2) - 0.5)
    zz = np.where(Vv < 0.02, zz + hem, zz)
    zz = np.where(Vv > 0.98, zz + 0.05 * (fb(U * 10, 1.5, seed, 2) - 0.5), zz)
    acc.add(np.stack([xb, yy, zz], -1), grid_quads(nu, nv))
    # thickness: a second, slightly offset sheet so the edge is not paper-thin (stitched hem)
    bl = acc.build(col, PREFIX + "SaddleBlanket", cloth_mat("MAT_ext2_gatecourt_blanket", (0.1, 0.045, 0.04), 0.97), True)
    sm = bl.modifiers.new("Thick", "SOLIDIFY")
    sm.thickness, sm.offset = 0.008, 0.0
    objs.append(bl)
    objs += metal.bars(col, PREFIX + "SaddleBit", [((x1 - 0.25, wy - 0.4, z - 0.08), (x1 - 0.25, wy - 0.4, z - 0.35), (0.012, 0.012))])
    return objs


def stone_steps_keepdoor(col, spec, seed=980):
    """Two shallow worn steps at the keep door (x = 13.5, y = 8). The sill is at ground level, so the steps climb 8 and 16 cm to a threshold slab."""
    objs = []
    g = float(gz(np.array([12.8, 13.3]), np.array([8.0, 8.0])).max())
    boxes = [(-0.02, 0.5, -1.45, 1.45, -0.14, 0.085), (0.5, 0.98, -1.25, 1.25, -0.14, 0.16)]
    objs += C.dress(stone.blocks(col, PREFIX + "KeepSteps", [(0.0, 0.52, -1.45, 1.45, -0.14, 0.085), (0.5, 0.98, -1.28, 1.28, -0.14, 0.165)], origin=(13.5 - 0.98, 8.0, g), x_dir=(1, 0, 0), seed=seed, stain=C.weather(g, seed), r=0.016))
    GAPS.append(("keep steps foot above lowest ground", float(g - 0.14 - float(gz(np.array([12.55, 13.4, 12.6, 13.4]), np.array([6.6, 6.6, 9.4, 9.4])).min()))))
    return objs


def wheel_guards(col, spec, seed=990):
    G = spec.GATE
    objs = []
    for k, (xx, yy) in enumerate(((-34.35, G["y"] - 1.25), (-34.35, G["y"] + 1.25), (-28.6, G["y"] - 1.25), (-28.6, G["y"] + 1.25))):
        g = float(gz(np.array([xx - 0.3, xx + 0.3]), np.array([yy, yy])).max())
        sg = -1 if yy < G["y"] else 1
        boxes = [(-0.27, 0.27, -0.27, 0.27, -0.12, 0.34), (-0.23, 0.23, -0.23, 0.23, 0.34, 0.62), (-0.2, 0.2, -0.2, 0.2, 0.62, 0.78)]
        objs += C.dress(stone.blocks(col, PREFIX + f"WheelGuard{k}", boxes, origin=(xx, yy, g - 0.02), x_dir=(1, 0, 0), seed=seed + k, stain=C.weather(g, seed + k), r=0.025, chip=1.6))
        GAPS.append((f"wheel guard {k} above lowest ground", float(g - 0.14 - float(gz(np.array([xx - 0.3, xx + 0.3]), np.array([yy, yy])).min()))))
    return objs


def crate(col, name, centre, size, yaw, seed, lid=True):
    """A slatted crate of 12 slats on 4 corner posts, one slat sprung; stands on the ground at `centre`."""
    rs = np.random.default_rng(seed)
    cx, cy = centre
    w, d, h = size
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(cx + dx * c - dy * s, cy + dx * s + dy * c) for dx in (-w / 2, w / 2) for dy in (-d / 2, d / 2)]
    gg = gz(np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
    z0 = float(gg.max()) - 0.05
    P = lambda a, b, z: (cx + a * c - b * s, cy + a * s + b * c, z0 + z)
    items = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            items.append(dict(p0=P(sx * (w / 2 - 0.025), sy * (d / 2 - 0.025), 0), p1=P(sx * (w / 2 - 0.025), sy * (d / 2 - 0.025), h), a=0.05, b=0.05, chamfer=0.004))
    n = int(h / 0.115)
    for k in range(n):
        z = 0.04 + k * (h - 0.06) / max(n - 1, 1)
        for sy in (-1, 1):                                 # long sides
            if rs.random() < 0.06:
                continue
            items.append(dict(p0=P(-w / 2 + 0.0, sy * d / 2, z + 0.04), p1=P(w / 2, sy * d / 2, z + 0.04 + rs.normal(0, 0.006)), a=0.016, b=0.095, chamfer=0.003, wear=0.9))
        for sx in (-1, 1):                                 # end slats
            items.append(dict(p0=P(sx * w / 2, -d / 2, z + 0.04), p1=P(sx * w / 2, d / 2, z + 0.04), a=0.016, b=0.095, chamfer=0.003, wear=0.9))
    if lid:
        for k in range(4):
            y = -d / 2 + (k + 0.5) * d / 4
            items.append(dict(p0=P(-w / 2 - 0.01, y, h + 0.01), p1=P(w / 2 + 0.01, y, h + 0.01), a=d / 4 - 0.012, b=0.018, chamfer=0.003, wear=0.9))
    GAPS.append((f"{name} above lowest ground", float(z0 - gg.min())))
    return timber.joinery(col, PREFIX + name, items, seed=seed, kind="floor")


def cresset(col, spec, xy, seed, lit=True, height=1.85):
    """An iron fire basket on an oak post set in a stone footing, with iron stays; logs, embers and a lit flame. Returns the lights."""
    x, y = xy
    g = float(gz(np.array([x - 0.35, x + 0.35, x, x]), np.array([y, y, y - 0.35, y + 0.35])).max())
    gmin = float(gz(np.array([x - 0.35, x + 0.35, x, x]), np.array([y, y, y - 0.35, y + 0.35])).min())
    rs = np.random.default_rng(seed)
    objs = C.dress(stone.blocks(col, PREFIX + f"Cresset{seed}_Foot", [(-0.34, 0.34, -0.34, 0.34, -0.15, 0.22), (-0.27, 0.27, -0.27, 0.27, 0.22, 0.4)], origin=(x, y, g), seed=seed, stain=C.weather(g, seed), r=0.02, chip=1.5))
    ztop = g + 0.4 + height
    objs += timber.joinery(col, PREFIX + f"Cresset{seed}_Post", [dict(p0=(x, y, g + 0.3), p1=(x + rs.normal(0, 0.015), y + rs.normal(0, 0.015), ztop - 0.18), a=0.15, b=0.15, chamfer=0.02, stop=0.2, wear=0.3)], seed=seed + 1)
    # iron stays from the post to the footing (3) and an iron collar
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.4
        objs += metal.bar(col, PREFIX + f"Cresset{seed}_Stay{k}", [(x + 0.08 * math.cos(a), y + 0.08 * math.sin(a), g + 1.3), (x + 0.17 * math.cos(a), y + 0.17 * math.sin(a), g + 0.95), (x + 0.28 * math.cos(a), y + 0.28 * math.sin(a), g + 0.42)], (0.04, 0.012), smooth=3)
    # basket: a flared bowl of iron ribs and bands on the post head
    cz = ztop - 0.14
    iron = mats.wrought_iron()
    ribs = []
    nrib = 9
    for k in range(nrib):
        a = 2 * math.pi * (k + rs.uniform(-0.1, 0.1)) / nrib
        pts = [(x + r * math.cos(a), y + r * math.sin(a), cz + dz) for r, dz in ((0.025, -0.06), (0.08, -0.04), (0.17, 0.02), (0.24, 0.12), (0.275, 0.24))]
        objs += metal.bar(col, PREFIX + f"Cresset{seed}_Rib{k}", pts, (0.028, 0.007), smooth=3)
    for k, (rr, dz) in enumerate(((0.155, 0.0), (0.275, 0.24))):
        objs.append(band(col, f"Cresset{seed}_Band{k}", (x, y, cz + dz), rr + 0.0, rr + 0.0, rs.uniform(0, 3), 0.035, 0.008, seed + k, n=36, material=iron))
    # a bowl of plate under the ribs
    objs.append(C.lathe(col, PREFIX + f"Cresset{seed}_Bowl", (x, y, cz - 0.07), [(0.0, 0.0), (0.07, 0.0), (0.16, 0.03), (0.2, 0.08), (0.19, 0.082), (0.15, 0.05), (0.07, 0.025), (0.0, 0.025)], iron, 24, (0, 0, 1), True))
    items = []
    for k in range(2):
        a = rs.uniform(0, math.pi) + k * 1.9
        r = rs.uniform(0.035, 0.05)
        dd = np.array((math.cos(a), math.sin(a), rs.uniform(-0.1, 0.2))) * 0.15
        c0 = np.array((x + rs.normal(0, 0.02), y + rs.normal(0, 0.02), cz + 0.07 + r + (0 if k < 3 else 0.07)))
        items.append((tuple(c0 - dd), tuple(c0 + dd), r, ("round", "half", "quarter")[k % 3]))
    heart = (x, y, cz + 0.2)
    objs += fire.logs(col, PREFIX + f"Cresset{seed}_Logs", items, seed=seed + 3, fire=heart)
    objs += fire.embers(col, PREFIX + f"Cresset{seed}_Embers", (x, y, cz + 0.075), 0.17, 90, seed=seed + 4)
    lights = []
    fo, li = fire.flame(col, PREFIX + f"Cresset{seed}_Flame", heart, 0.5, 0.45, 0.95, watts=620.0)
    objs += fo
    GAPS.append((f"cresset {seed} footing above lowest ground", float(g - 0.15 - gmin)))
    return [("Fire_" + n if not n.startswith("Fire") else n, *rest) for n, *rest in li]


# ------------------------------------------------------------------------------------------------ chain slots with iron hoods
def chain_slots(col, spec, seed=60):
    """Where the drawbridge chains enter the gate wall: a stone-framed slot and an iron hood over each chain's upper end."""
    G = spec.GATE
    fr = C.face((G["x"], G["y"] + 2.6), (G["x"], G["y"] - 2.6))
    iron = mats.wrought_iron()
    for i, yy in enumerate((2.55, -0.55)):
        u = 3.6 - yy
        zc = 5.6
        # stone block with a slot cut through it: two jambs, a lintel and a sill, standing 0.12 proud of the wall
        quads = np.concatenate([C.box_quads(u - 0.19, u - 0.085, zc - 0.5, zc + 0.43), C.box_quads(u + 0.085, u + 0.19, zc - 0.5, zc + 0.43),
                                C.box_quads(u - 0.2, u + 0.2, zc + 0.43, zc + 0.58), C.box_quads(u - 0.19, u + 0.19, zc - 0.58, zc - 0.5)])
        C.prisms(col, PREFIX + f"ChainSlot{i}", fr, quads, -0.25, 0.12, 0.012, seed + i)
        # dark back to the slot
        C.prisms(col, PREFIX + f"ChainSlotBack{i}", fr, C.box_quads(u - 0.09, u + 0.09, zc - 0.5, zc + 0.43), -0.3, -0.02, 0.004, seed + 5 + i, mat=C.joint())
        # the iron hood: a bent plate over the slot running out to meet the chain, with cheeks; the last chain link goes up inside
        p0 = np.array(fr.to3(u, zc + 0.46, 0.12))
        out = np.array((-1.0, 0.0, 0.0))
        lat = np.array((0.0, -1.0, 0.0))
        W = 0.2
        tipx = -35.38
        top = [(-34.72, zc + 0.5), (-34.95, zc + 0.5), (-35.2, zc + 0.46), (tipx, zc + 0.36)]
        hoodV, hoodF = [], []
        for k, (x, z) in enumerate(top):
            for s_ in (-1, 1):
                hoodV += [(x, yy + s_ * W / 2, z), (x, yy + s_ * W / 2, z - 0.012)]
        hoodV = np.array(hoodV)
        # strip faces between consecutive stations on top and across
        for k in range(len(top) - 1):
            a = 4 * k
            b = 4 * (k + 1)
            hoodF += [(a, a + 2, b + 2, b), (a + 1, b + 1, b + 3, a + 3), (a, b, b + 1, a + 1), (a + 2, a + 3, b + 3, b + 2)]
        hoodF += [(0, 1, 3, 2), (4 * (len(top) - 1), 4 * (len(top) - 1) + 2, 4 * (len(top) - 1) + 3, 4 * (len(top) - 1) + 1)]
        mk(col, f"ChainHood{i}", hoodV, np.array(hoodF), iron, False)
        # cheeks of the hood, each a flat plate in the x-z plane, sloping with the top
        for s_ in (-1, 1):
            cheek = [(-34.72, zc + 0.5), (-34.95, zc + 0.5), (-35.2, zc + 0.46), (tipx, zc + 0.36), (tipx + 0.0, zc + 0.12), (-35.2, zc + 0.14), (-34.95, zc + 0.16), (-34.72, zc + 0.18)]
            V = []
            for x, z in cheek:
                V += [(x, yy + s_ * (W / 2 - 0.006), z), (x, yy + s_ * (W / 2 + 0.008), z)]
            n = len(cheek)
            Fq = [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(n - 1)]
            Fq.append((2 * (n - 1), 2 * (n - 1) + 1, 1, 0))
            # fill the plate: fan from first row
            Ft = [(0, 2 * k, 2 * k + 2) for k in range(1, n - 1)] + [(1, 2 * k + 3, 2 * k + 1) for k in range(1, n - 1)]
            mk(col, f"ChainHoodCheek{i}{'LR'[(s_ + 1) // 2]}", np.array(V), [np.array([f for f in Fq[:-1]]), np.array(Ft)], iron, False)
        # a pin through the cheeks that the chain's end link hangs from
        metal.bars(col, PREFIX + f"ChainPin{i}", [((-35.22, yy - W / 2 - 0.02, zc + 0.3), (-35.22, yy + W / 2 + 0.02, zc + 0.3), (0.03, 0.03))])
        # staples fixing the hood to the wall
        metal.bars(col, PREFIX + f"ChainStaple{i}", [((-34.72, yy - 0.12, zc + 0.47), (-34.72, yy - 0.12, zc + 0.3), (0.03, 0.012)), ((-34.72, yy + 0.12, zc + 0.47), (-34.72, yy + 0.12, zc + 0.3), (0.03, 0.012))], round_=False)


# ------------------------------------------------------------------------------------------------ placing everything
def spouts(col, spec):
    """Two gargoyles on the gate parapet jutting west, four waterspouts on the hall's north wall, each on a stone corbel."""
    G = spec.GATE
    fr = C.face((G["x"], G["y"] + 2.6), (G["x"], G["y"] - 2.6))
    # gate: (y, z), pose
    gate = [dict(y=-1.05, z=10.75, scale=0.92, pitch=1.18, roll=0.06, yaw=-0.1, flip=False, twist=0.5, lean=0.03, seed=11),
            dict(y=3.05, z=10.75, scale=0.88, pitch=1.3, roll=-0.08, yaw=0.12, flip=True, twist=-0.4, lean=-0.02, seed=12)]
    for i, d in enumerate(gate):
        ang = math.pi + d["yaw"]
        ob = gargoyle(col, f"GateGargoyle{i}", (G["x"] - 0.22, d["y"], d["z"]), (math.cos(ang), math.sin(ang)), d["seed"], d["scale"], d["pitch"], d["roll"], d["flip"], d["twist"], d["lean"])

    hall = [dict(x=-7.3, pitch=1.22, scale=0.58, roll=0.05, yaw=0.1, flip=False, twist=0.45, lean=0.02, seed=21),
            dict(x=-2.7, pitch=1.34, scale=0.55, roll=-0.07, yaw=-0.14, flip=True, twist=-0.5, lean=-0.03, seed=22),
            dict(x=6.7, pitch=1.12, scale=0.6, roll=0.1, yaw=-0.05, flip=False, twist=-0.2, lean=0.04, seed=23),
            dict(x=11.3, pitch=1.28, scale=0.56, roll=-0.04, yaw=0.16, flip=True, twist=0.35, lean=0.0, seed=24)]
    nf = C.face((17.0, -6.0), (-13.0, -6.0))
    for i, d in enumerate(hall):
        ang = math.pi / 2 + d["yaw"]
        z = 8.42
        gargoyle(col, f"HallSpout{i}", (d["x"], -6.0 - 0.3, z), (math.cos(ang), math.sin(ang)), d["seed"], d["scale"], d["pitch"], d["roll"], d["flip"], d["twist"], d["lean"], ratio=0.35)


ERRORS = []


def step(fn, name):
    import traceback
    try:
        return fn()
    except Exception:
        ERRORS.append(name)
        print("STEP FAILED", name)
        traceback.print_exc()


def build(col, spec):
    LIGHTS[:] = []
    ERRORS[:] = []
    G = spec.GATE
    step(lambda: panel(col, spec), 'panel')
    step(lambda: chain_slots(col, spec), 'chain_slots')
    step(lambda: spouts(col, spec), 'spouts')
    step(lambda: gibbet(col, spec), 'gibbet')
    step(lambda: well(col, spec), 'well')
    step(lambda: cart(col, spec), 'cart')
    step(lambda: stocks(col, spec), 'stocks')
    step(lambda: chop_block(col, spec), 'chop_block')
    step(lambda: log_pile(col, spec), 'log_pile')
    step(lambda: grindstone(col, spec), 'grindstone')
    step(lambda: saddle_bar(col, spec), 'saddle_bar')
    step(lambda: stone_steps_keepdoor(col, spec), 'stone_steps_keepdoor')
    step(lambda: wheel_guards(col, spec), 'wheel_guards')
    # barrels, firkins, crates and sacks against the range wall (y = 15.5), clear of the doors at x = -8.4 and -2
    wy = spec.RANGE["y0"]
    rs = np.random.default_rng(5)
    step(lambda: barrel(col, "Barrel0", (-5.55, wy - 0.42), "barrel", "up", 0.3, 101), 'Barrel0')
    step(lambda: barrel(col, "Barrel1", (-4.75, wy - 0.5), "barrel", "up", 1.1, 102, wood_hoops=True), 'Barrel1')
    step(lambda: barrel(col, "Firkin0", (-5.15, wy - 0.45), "firkin", "up", 0.5, 103, ground_sink=0.05), 'Firkin0')
    step(lambda: barrel(col, "Barrel2", (-4.45, wy - 1.35), "barrel", "side", 0.12, 104), 'Barrel2')
    step(lambda: barrel(col, "Barrel3", (2.0, wy - 0.45), "barrel", "up", 2.2, 105), 'Barrel3')
    step(lambda: barrel(col, "Barrel4", (2.85, wy - 0.46), "barrel", "up", 0.7, 106, wood_hoops=True), 'Barrel4')
    step(lambda: barrel(col, "Barrel5", (3.75, wy - 0.5), "barrel", "side", 1.62, 107), 'Barrel5')
    step(lambda: barrel(col, "Firkin1", (4.55, wy - 0.4), "firkin", "up", 1.0, 108), 'Firkin1')
    step(lambda: barrel(col, "Firkin2", (2.4, wy - 1.3), "firkin", "side", 0.2, 109, wood_hoops=True), 'Firkin2')
    step(lambda: barrel(col, "Barrel6", (1.15, wy - 0.45), "barrel", "up", 0.9, 110), 'Barrel6')
    step(lambda: crate(col, "Crate0", (0.55, wy - 0.45), (0.62, 0.42, 0.4), 0.05, 111), 'Crate0')
    step(lambda: crate(col, "Crate1", (-5.9, wy - 1.55), (0.7, 0.45, 0.42), 0.3, 112), 'Crate1')
    step(lambda: crate(col, "Crate2", (4.2, wy - 1.0), (0.55, 0.4, 0.34), -0.25, 113), 'Crate2')
    step(lambda: sack(col, "Sack0", (3.2, wy - 1.55), 0.4, 121, 1.0, (0.0, 0.0)), 'Sack0')
    step(lambda: sack(col, "Sack1", (3.85, wy - 1.85), 1.9, 122, 0.9, (0.04, 0.0)), 'Sack1')
    step(lambda: sack(col, "Sack2", (-6.5, wy - 0.4), 0.1, 123, 1.05, (0.03, -0.02)), 'Sack2')
    step(lambda: sack(col, "Sack3", (-6.55, wy - 1.0), 2.2, 124, 0.85, (-0.05, 0.0)), 'Sack3')
    step(lambda: bucket(col, "Bucket0", (0.15, wy - 0.38, 0.0), 0.3, 131), 'Bucket0')
    step(lambda: bucket(col, "Bucket1", (0.65, wy - 0.7, 0.0), 1.9, 132, tilt=math.pi / 2), 'Bucket1')
    for k, xy in enumerate(((-20.0, -2.0), (6.0, 4.0))):
        r = step(lambda xy=xy, k=k: cresset(col, spec, xy, 201 + k), f"cresset{k}")
        LIGHTS.extend(r or [])
    print("GAPS (metres below / above the ground or support under each loose piece):")
    for n, v in GAPS:
        print(f"  {n}: {v:+.3f}")
    # outdoor timber: the library's oak is indoor-clean; grey it and darken it the same way for every piece of this part
    for ob in col.all_objects:
        if ob.type != "MESH":
            continue
        for i, m in enumerate(ob.data.materials):
            if m is not None and m.name in ("MAT_sk_oak_oak", "MAT_sk_oak_floor", "MAT_sk_hewn_oak", "MAT_sk_oak_table", "MAT_sk_plank_oak"):
                ob.data.materials[i] = darkened(m, "MAT_ext2_gatecourt_wood_" + m.name[7:], (0.62, 0.6, 0.58))
    print("STEP ERRORS:", ERRORS)
    bpy.context.view_layer.update()
    cnt = sorted(((core.tri_count([o]), o.name) for o in col.all_objects), reverse=True)
    print("TRIS top:", [(n, f"{t:,}") for t, n in cnt[:22]])


TEST_ZONES = ("land", "gate", "hall", "keep", "court")
TEST_VIEWS = [
    ((-24.5, 10.5, 1.7), (10.0, -0.5, 12.0), 17),                 # 0 courtyard camera
    ((-67.0, -2.2, -0.75), (-24.0, 3.0, 9.0), 24),                # 1 approach camera
    ((-12.0, 0.8, 1.7), (-9.0, 4.5, 1.3), 35),                    # 2 well medium
    ((-9.7, 3.5, 1.55), (-8.4, 4.8, 0.9), 40),                    # 3 well close
    ((-12.5, 6.5, 1.7), (-4.5, 11.0, 0.8), 32),                   # 4 cart
    ((-3.8, 9.3, 1.0), (-4.0, 10.6, 0.7), 30),                    # 5 cart close
    ((-36.4, -1.9, 9.45), (-35.2, -1.0, 9.0), 32),                # 6 gate gargoyle close
    ((-35.7, 1.0, 5.45), (-34.8, 1.0, 5.4), 20),                  # 7 panel close
    ((-46.0, -8.0, 3.0), (-36.0, -5.4, 3.9), 40),                 # 8 gibbet
    ((-38.3, -6.3, 3.8), (-37.4, -5.9, 3.8), 35),                 # 9 gibbet close
    ((-6.5, -2.6, 5.0), (-7.3, -6.0, 8.3), 40),                   # 10 hall spout
    ((-2.0, 12.4, 1.6), (2.0, 15.5, 0.5), 28),                    # 11 barrels
    ((-10.8, 10.4, 1.4), (-12.6, 12.4, 0.7), 30),                   # 12 stocks
    ((10.0, 10.6, 1.5), (13.0, 13.5, 0.8), 30),                   # 13 logs, block
    ((-18.2, -3.2, 1.6), (-20.0, -2.0, 1.9), 35),                 # 14 cresset
    ((-46.5, -3.5, 2.0), (-34.8, 1.0, 7.0), 26),                  # 15 gate overview
    ((-3.9, -1.6, 8.4), (-7.3, -5.3, 8.3), 45),                   # 16 hall spout from the side
    ((-41.0, 3.0, 6.2), (-35.3, 3.0, 8.5), 45),                    # 17 gate gargoyle from the road
    ((-38.0, 1.0, 5.0), (-34.8, 1.0, 5.4), 30),                    # 18 panel medium
    ((-67.0, -2.2, -0.75), (-34.8, 1.0, 5.0), 75),                 # 19 approach, gate tele
]
