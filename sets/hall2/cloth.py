"""hall2 part: cloth. Heraldic banners on poles slung under the hammer-beam ends, the great tapestry behind the dais, three hangings
over the west gallery, and the table runner.

Every cloth is a real sheet: built flat (or wrapped round its pole as a sewn sleeve), given slack, pinned only where it is
really held (sleeve, rings), dropped under gravity with Blender's cloth solver inside build(), then baked, subdivided,
moth-eaten and frayed in bmesh, and given thickness with a Solidify modifier. Fringe and tassels are real strands (curves).
All geometry is made in world coordinates (objects sit at the origin).
"""
import math
import random
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector, noise

ART = Path(__file__).resolve().parent.parent / "art" / "castle"
PRE = "HALL2_Cloth_"
SIM_FRAMES = 60

BANNER_W, BANNER_L, BANNER_Y, BANNER_TOP = 1.15, 3.4, 3.75, 6.95   # cloth width, length, |y| of the cloth plane (under the hammer-beam ends), top
POLE_R, SLEEVE_R = 0.022, 0.027
RING_R, RING_T = 0.040, 0.0042
TAP_OFF = 0.06                                           # tapestry / hangings: distance of the cloth from the wall face
RUNNER_W, RUNNER_DROP, RUNNER_T = 0.5, 0.5, 0.0025

BANNER_ART = ["banner_01_eagle_per_pale.png", "banner_02_fleurs_chevron.png", "banner_03_quarterly_tower_wolf.png",
              "banner_04_stags_bend.png", "banner_05_keys_cross.png", "banner_06_lion_bordure.png"]


def _tail(art_i, u):
    """Length of the banner at u (0..1 across) as a fraction of its full length: odd pictures are swallow-tailed, even pointed."""
    t = 1.0 - abs(2.0 * u - 1.0)
    return (1.0 - 0.150 * t) if art_i % 2 == 0 else (0.840 + 0.160 * t)


# ------------------------------------------------------------------------------------------------ materials
def _img(path):
    for im in bpy.data.images:
        if im.filepath == str(path):
            return im
    return bpy.data.images.load(str(path))


def _mat(name):
    m = bpy.data.materials.get(name)
    if m:
        return m, None, None
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree, m.node_tree.nodes["Principled BSDF"]


def _mix(nt, blend, fac, a, b):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type, n.blend_type = "RGBA", blend
    for sock, val in ((n.inputs[0], fac), (n.inputs[6], a), (n.inputs[7], b)):
        if hasattr(val, "links") or hasattr(val, "is_linked"):
            nt.links.new(val, sock)
        elif isinstance(val, (int, float)):
            sock.default_value = val
        else:
            sock.default_value = (*val, 1.0)
    return n.outputs[2]


def _math(nt, op, a, b=None):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    for sock, val in ((n.inputs[0], a), (n.inputs[1], b)):
        if val is None:
            continue
        if isinstance(val, (int, float)):
            sock.default_value = val
        else:
            nt.links.new(val, sock)
    return n.outputs[0]


def _ramp(nt, fac, stops, constant=False):
    n = nt.nodes.new("ShaderNodeValToRGB")
    cr = n.color_ramp
    if constant:
        cr.interpolation = "CONSTANT"
    while len(cr.elements) < len(stops):
        cr.elements.new(0.5)
    for e, (p, c) in zip(cr.elements, stops):
        e.position, e.color = p, (*c, 1.0)
    nt.links.new(fac, n.inputs[0])
    return n.outputs[0]


def _noise(nt, vec, scale, detail, rough):
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
    nt.links.new(vec, n.inputs["Vector"])
    return n.outputs[0]


def _cloth_mat(name, image, size, pitch, rough, sheen, fade, soot, grime=0.36, wear=0.5, ribs=0.0, bands=None, bump=0.55, value=0.92):
    """Woven cloth: the picture (or woven bands) as colour, faded, smoke-darkened toward the top, stained in broad patches and
    worn threadbare in small ones (different on every object), with warp and weft in the bump at `pitch` metres per thread."""
    m, nt, bsdf = _mat(name)
    if nt is None:
        return m
    N, L = nt.nodes.new, nt.links.new
    uv = N("ShaderNodeUVMap")
    uv.uv_map = "art"
    uvs = N("ShaderNodeSeparateXYZ")
    L(uv.outputs[0], uvs.inputs[0])
    if image:
        tex = N("ShaderNodeTexImage")
        tex.image, tex.extension = _img(ART / image), "EXTEND"
        L(uv.outputs[0], tex.inputs[0])
        col = tex.outputs["Color"]
    else:
        col = _ramp(nt, uvs.outputs[0], bands, constant=True)
    met = N("ShaderNodeVectorMath")
    met.operation = "MULTIPLY"
    met.inputs[1].default_value = (size[0], size[1], 1.0)
    L(uv.outputs[0], met.inputs[0])
    oi = N("ShaderNodeObjectInfo")
    off = N("ShaderNodeCombineXYZ")
    L(_math(nt, "MULTIPLY", oi.outputs["Random"], 53.0), off.inputs[2])
    pm = N("ShaderNodeVectorMath")
    L(met.outputs[0], pm.inputs[0])
    L(off.outputs[0], pm.inputs[1])
    pm = pm.outputs[0]
    hsv = N("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value, hsv.inputs["Value"].default_value = 1.0 - fade, value
    L(col, hsv.inputs["Color"])
    col = hsv.outputs[0]
    stain = _ramp(nt, _noise(nt, pm, 1.25, 5.0, 0.62), [(0.36, (grime, grime * 0.9, grime * 0.76)), (0.68, (1, 1, 1))])
    col = _mix(nt, "MULTIPLY", 1.0, col, stain)
    sm = N("ShaderNodeMapRange")
    sm.inputs["From Min"].default_value, sm.inputs["From Max"].default_value = 0.3, 1.0
    sm.inputs["To Min"].default_value, sm.inputs["To Max"].default_value = 1.0, soot
    L(uvs.outputs[1], sm.inputs["Value"])
    col = _mix(nt, "MULTIPLY", 1.0, col, sm.outputs[0])
    col = _mix(nt, "MIX", 0.12 + 0.2 * fade, col, (0.2, 0.17, 0.13))                      # dust and bleaching
    worn = _ramp(nt, _noise(nt, pm, 7.0, 7.0, 0.72), [(0.60, (0, 0, 0)), (0.74, (1, 1, 1))])
    wf = _math(nt, "MULTIPLY", worn, wear)
    col = _mix(nt, "MIX", wf, col, (0.33, 0.28, 0.2))                                    # threadbare: the bare warp shows
    L(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Sheen Weight"].default_value = sheen
    bsdf.inputs["Sheen Roughness"].default_value = 0.45
    bsdf.inputs["Sheen Tint"].default_value = (0.55, 0.45, 0.35, 1.0)
    ms = N("ShaderNodeSeparateXYZ")
    L(met.outputs[0], ms.inputs[0])
    k = 2.0 * math.pi / pitch
    sx = _math(nt, "SINE", _math(nt, "MULTIPLY", ms.outputs[0], k))
    sy = _math(nt, "SINE", _math(nt, "MULTIPLY", ms.outputs[1], k))
    h = _math(nt, "MULTIPLY", sx, sy)
    if ribs:
        h = _math(nt, "ADD", h, _math(nt, "MULTIPLY", sx, ribs))
    slub = N("ShaderNodeTexNoise")
    slub.inputs["Scale"].default_value, slub.inputs["Detail"].default_value = 1.0, 3.0
    sv = N("ShaderNodeVectorMath")
    sv.operation = "MULTIPLY"
    sv.inputs[1].default_value = (0.25 / pitch, 0.02 / pitch, 1.0)                        # long slubs along the weft
    L(pm, sv.inputs[0])
    L(sv.outputs[0], slub.inputs["Vector"])
    h = _math(nt, "ADD", h, _math(nt, "MULTIPLY", slub.outputs[0], 1.6))
    h = _math(nt, "ADD", h, _math(nt, "MULTIPLY", worn, -1.2))                           # worn patches sit lower
    bn = N("ShaderNodeBump")
    bn.inputs["Strength"].default_value, bn.inputs["Distance"].default_value = bump, pitch * 0.45
    L(h, bn.inputs["Height"])
    L(bn.outputs[0], bsdf.inputs["Normal"])
    return m


def _plain_mat(name, colour, rough, metal=0.0, grain=None, sheen=0.0):
    m, nt, bsdf = _mat(name)
    if nt is None:
        return m
    N, L = nt.nodes.new, nt.links.new
    co = N("ShaderNodeTexCoord")
    mp = N("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = grain or (30, 30, 30)
    L(co.outputs["Object"], mp.inputs[0])
    n = _noise(nt, mp.outputs[0], 1.0, 6.0, 0.65)
    L(_ramp(nt, n, [(0.3, tuple(c * 0.45 for c in colour)), (0.72, tuple(min(1.0, c * 1.5) for c in colour))]), bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value, bsdf.inputs["Metallic"].default_value = rough, metal
    bsdf.inputs["Sheen Weight"].default_value = sheen
    bn = N("ShaderNodeBump")
    bn.inputs["Strength"].default_value, bn.inputs["Distance"].default_value = 0.5, 0.002
    L(n, bn.inputs["Height"])
    L(bn.outputs[0], bsdf.inputs["Normal"])
    return m


RUNNER_ARC_R, RUNNER_HANG = 0.022, 0.50


def _runner_length(spec_table):
    return (spec_table["x1"] - spec_table["x0"]) + 2 * (RUNNER_HANG + math.pi / 2 * RUNNER_ARC_R)


def _runner_mat(total=16.07):
    """Plain linen, tightly and evenly woven (about a millimetre a thread), with a clean woven border of a red band between dark pin-stripes along the
    edges and across the hanging ends, a drawn-thread hem, a pressed crease, and old stains: wine soaked in with a darker tide-line, and grease spots."""
    m, nt, bsdf = _mat("MAT_h2_cloth_runner")
    if nt is None:
        return m
    N, L = nt.nodes.new, nt.links.new
    uv = N("ShaderNodeUVMap")
    uv.uv_map = "art"
    uvs = N("ShaderNodeSeparateXYZ")
    L(uv.outputs[0], uvs.inputs[0])
    X = _math(nt, "MULTIPLY", uvs.outputs[0], RUNNER_W)            # metres across
    Y = _math(nt, "MULTIPLY", uvs.outputs[1], total)               # metres along
    comb = N("ShaderNodeCombineXYZ")
    L(X, comb.inputs[0])
    L(Y, comb.inputs[1])
    pm = comb.outputs[0]
    d_side = _math(nt, "MINIMUM", X, _math(nt, "SUBTRACT", RUNNER_W, X))
    d_end = _math(nt, "MINIMUM", Y, _math(nt, "SUBTRACT", total, Y))

    def band(d, a, b):
        lo = _math(nt, "GREATER_THAN", d, a)
        hi = _math(nt, "LESS_THAN", d, b)
        return _math(nt, "MULTIPLY", lo, hi)

    linen = (0.30, 0.245, 0.165)
    slub = _noise(nt, _vmul(nt, pm, (30.0, 4.0, 1.0)), 1.0, 3.0, 0.5)
    low = _noise(nt, _vmul(nt, pm, (0.7, 0.7, 1.0)), 1.0, 2.0, 0.5)
    col = _mix(nt, "MULTIPLY", 1.0, linen, _ramp(nt, _math(nt, "ADD", _math(nt, "MULTIPLY", slub, 0.5), _math(nt, "MULTIPLY", low, 0.5)),
                                                  [(0.3, (0.82, 0.82, 0.82)), (0.7, (1.07, 1.06, 1.04))]))
    red, navy = (0.105, 0.014, 0.016), (0.018, 0.020, 0.040)
    for dd, scale in ((d_side, 1.0), (d_end, 1.0)):
        col = _mix(nt, "MIX", band(dd, 0.016, 0.030), col, red)
        col = _mix(nt, "MIX", _math(nt, "ADD", band(dd, 0.0125, 0.0143), band(dd, 0.0317, 0.0335)), col, navy)
    col = _mix(nt, "MIX", _math(nt, "MULTIPLY", band(d_side, 0.0025, 0.0036), 0.8), col, (0.14, 0.11, 0.07))          # the drawn-thread hem
    # stains, each set at a place: wine soaked in (with a darker tide line round it, and a few droplets), and grease spots
    X0 = 0.0
    def blob(cx, cy, r, seed):
        dxn = _math(nt, "SUBTRACT", X, cx)
        dyn = _math(nt, "SUBTRACT", Y, cy)
        d = _math(nt, "POWER", _math(nt, "ADD", _math(nt, "MULTIPLY", dxn, dxn), _math(nt, "MULTIPLY", dyn, dyn)), 0.5)
        wob = _math(nt, "MULTIPLY", _noise(nt, _vmul(nt, pm, (23.0 + seed, 23.0 - seed, 1.0)), 1.0, 3.0, 0.5), r * 0.55)
        return _math(nt, "ADD", d, wob), r

    wine_spots = [(-3.35, 0.18, 0.085), (2.05, 0.31, 0.07), (-6.3, 0.22, 0.06), (5.35, 0.12, 0.05), (-3.27, 0.28, 0.012), (-3.43, 0.09, 0.010), (-3.20, 0.14, 0.008),
                  (2.15, 0.20, 0.009), (1.96, 0.40, 0.011)]
    grease_spots = [(-2.0, 0.30, 0.030), (-0.9, 0.20, 0.022), (3.9, 0.26, 0.034), (0.2, 0.12, 0.020), (6.0, 0.34, 0.028), (-7.2, 0.18, 0.030), (-1.95, 0.36, 0.012)]
    off = 8.0 + RUNNER_HANG + math.pi / 2 * RUNNER_ARC_R
    for k, (px, cx, r) in enumerate(wine_spots):
        d, r = blob(cx, px + off, r, k * 3.0)
        body = _ramp(nt, d, [(r * 0.7, (1, 1, 1)), (r, (0, 0, 0))])
        tide = _ramp(nt, d, [(r * 0.78, (0, 0, 0)), (r * 0.98, (1, 1, 1)), (r * 1.2, (0, 0, 0))])
        col = _mix(nt, "MIX", _math(nt, "MULTIPLY", body, 0.85), col, (0.075, 0.012, 0.02))
        col = _mix(nt, "MULTIPLY", _math(nt, "MULTIPLY", tide, 0.55), col, (0.50, 0.30, 0.25))
    greases = None
    for k, (px, cx, r) in enumerate(grease_spots):
        d, r = blob(cx, px + off, r, 7.0 + k * 5.0)
        g = _ramp(nt, d, [(r * 0.5, (1, 1, 1)), (r, (0, 0, 0))])
        greases = g if greases is None else _math(nt, "MAXIMUM", greases, g)
        col = _mix(nt, "MULTIPLY", _math(nt, "MULTIPLY", g, 0.62), col, (0.50, 0.42, 0.30))
    grease = greases
    dust = _ramp(nt, _noise(nt, _vmul(nt, pm, (2.0, 2.0, 1.0)), 1.0, 5.0, 0.6), [(0.4, (0, 0, 0)), (0.75, (1, 1, 1))])
    col = _mix(nt, "MIX", _math(nt, "MULTIPLY", dust, 0.12), col, (0.14, 0.12, 0.10))
    L(col, bsdf.inputs["Base Color"])
    # the weave: plain, about 1.1 mm a thread, with the red band slightly corded
    k = 2.0 * math.pi / 0.0011
    wx = _math(nt, "SINE", _math(nt, "MULTIPLY", X, k))
    wy = _math(nt, "SINE", _math(nt, "MULTIPLY", Y, k))
    h = _math(nt, "ADD", _math(nt, "MULTIPLY", wx, wy), _math(nt, "MULTIPLY", _math(nt, "ADD", wx, wy), 0.25))
    h = _math(nt, "ADD", h, _math(nt, "MULTIPLY", slub, 0.35))
    bn = N("ShaderNodeBump")
    bn.inputs["Strength"].default_value, bn.inputs["Distance"].default_value = 0.5, 0.0008
    L(h, bn.inputs["Height"])
    L(bn.outputs[0], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.86
    bsdf.inputs["Sheen Weight"].default_value = 0.35
    bsdf.inputs["Sheen Roughness"].default_value = 0.5
    bsdf.inputs["Sheen Tint"].default_value = (0.6, 0.5, 0.38, 1.0)
    return m


def _vmul(nt, vec, scale):
    n = nt.nodes.new("ShaderNodeVectorMath")
    n.operation = "MULTIPLY"
    n.inputs[1].default_value = scale
    nt.links.new(vec, n.inputs[0])
    return n.outputs[0]


def _materials():
    M = {}
    for i, f in enumerate(BANNER_ART):
        M["banner", i] = _cloth_mat(f"MAT_h2_cloth_banner_{i + 1}", f, (BANNER_W, BANNER_L), 0.0011, 0.62, 0.15, -0.25, 0.4, grime=0.3, wear=0.25, value=0.5)
    M["great"] = _cloth_mat("MAT_h2_cloth_tapestry_great", "tapestry_great_unicorn_hunt.png", (8.0, 4.8), 0.0026, 0.95, 0.25, 0.22, 0.5, ribs=0.8, bump=0.55, wear=0.35, value=0.85)
    for key, f, s in (("achievement", "tapestry_achievement.png", 2.3), ("tree", "tapestry_tree_of_life.png", 2.4), ("diaper", "tapestry_diaper.png", 2.4)):
        M[key] = _cloth_mat(f"MAT_h2_cloth_tapestry_{key}", f, (s, s), 0.0026, 0.95, 0.25, 0.2, 0.5, ribs=0.8, bump=0.55, wear=0.35, value=0.7)
    g, b, r = (0.33, 0.23, 0.07), (0.035, 0.04, 0.075), (0.12, 0.018, 0.018)
    M["runner"] = _runner_mat()
    M["wood"] = _plain_mat("MAT_h2_cloth_pole", (0.085, 0.045, 0.022), 0.55, grain=(220, 9, 9))
    M["iron"] = _plain_mat("MAT_h2_cloth_iron", (0.035, 0.03, 0.027), 0.62, metal=0.9, grain=(60, 60, 60))
    M["trim"] = _plain_mat("MAT_h2_cloth_fringe", (0.17, 0.115, 0.04), 0.6, grain=(400, 400, 400), sheen=0.5)
    M["tab"] = _plain_mat("MAT_h2_cloth_tab", (0.05, 0.03, 0.018), 0.8, grain=(150, 150, 150))
    M["warp"] = _plain_mat("MAT_h2_cloth_warp", (0.3, 0.25, 0.17), 0.9, grain=(400, 400, 400), sheen=0.3)
    return M


# ------------------------------------------------------------------------------------------------ hardware (bmesh)
def _basis(axis):
    a = axis.normalized()
    p = a.cross(Vector((0, 0, 1)))
    if p.length < 1e-4:
        p = a.cross(Vector((0, 1, 0)))
    p.normalize()
    return a, p, a.cross(p)


def _lathe(bm, origin, axis, profile, mat, seg=18):
    """Turned work: profile is [(distance along axis, radius)]."""
    a, p, q = _basis(axis)
    rings = []
    for t, r in profile:
        rings.append([bm.verts.new(origin + a * t + (p * math.cos(2 * math.pi * k / seg) + q * math.sin(2 * math.pi * k / seg)) * max(r, 0.0006)) for k in range(seg)])
    for r0, r1 in zip(rings, rings[1:]):
        for k in range(seg):
            f = bm.faces.new((r0[k], r0[(k + 1) % seg], r1[(k + 1) % seg], r1[k]))
            f.material_index, f.smooth = mat, True
    for ring, flip in ((rings[0], True), (rings[-1], False)):
        f = bm.faces.new(ring[::-1] if flip else ring)
        f.material_index = mat


def _bar(bm, pts, wv, w, th, mat, taper=1.0):
    """A flat iron bar swept along the polyline pts; wv is the (constant) direction of its width."""
    rows, n = [], len(pts)
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized()
        nv = wv.cross(t).normalized()
        s = 1.0 + (taper - 1.0) * i / (n - 1)
        rows.append([bm.verts.new(p + wv * (sw * w * 0.5) + nv * (st * th * 0.5 * s)) for sw, st in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    for r0, r1 in zip(rows, rows[1:]):
        for k in range(4):
            bm.faces.new((r0[k], r0[(k + 1) % 4], r1[(k + 1) % 4], r1[k])).material_index = mat
    bm.faces.new(rows[0][::-1]).material_index = mat
    bm.faces.new(rows[-1]).material_index = mat


def _torus(bm, centre, axis, R, r, mat, tilt=0.0, seg=22, sub=8):
    a, p, q = _basis(axis)
    if tilt:
        rot = Matrix.Rotation(tilt, 3, q)
        a, p = rot @ a, rot @ p
    rings = []
    for i in range(seg):
        ang = 2 * math.pi * i / seg
        d = p * math.cos(ang) + q * math.sin(ang)
        rings.append([bm.verts.new(centre + d * (R + r * math.cos(2 * math.pi * k / sub)) + a * (r * math.sin(2 * math.pi * k / sub))) for k in range(sub)])
    for i in range(seg):
        r0, r1 = rings[i], rings[(i + 1) % seg]
        for k in range(sub):
            f = bm.faces.new((r0[k], r0[(k + 1) % sub], r1[(k + 1) % sub], r1[k]))
            f.material_index, f.smooth = mat, True


def _ball(bm, centre, r, mat, squash=1.0):
    res = bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=r, matrix=Matrix.Translation(centre) @ Matrix.Diagonal((1, 1, squash, 1)))
    for f in {f for v in res["verts"] for f in v.link_faces}:
        f.material_index, f.smooth = mat, True


def _bracket(bm, wall_pt, n, along, reach, pole_r, mat, brace=True):
    """A forged wall bracket: plate on the wall at wall_pt (the point on the wall face level with the pole centre), arm out
    `reach` to a cradle the pole lies in, a curved brace below. n = unit vector into the room, along = pole direction."""
    up = Vector((0, 0, 1))
    rc, th, w = pole_r + 0.007, 0.012, 0.03
    P = lambda dn, dz: wall_pt + n * dn + up * dz
    arm = [P(0.0, -rc), P(reach * 0.5, -rc), P(reach, -rc)]
    for k in range(1, 10):
        ang = math.radians(-90 + k * 17)
        arm.append(P(reach + rc * math.cos(ang), rc * math.sin(ang)))
    last = arm[-1]
    arm += [last + (n * 0.012 + up * 0.012), last + (n * 0.03 + up * 0.014), last + (n * 0.04 + up * 0.004)]      # the lip turned out
    _bar(bm, arm, along, w, th, mat, taper=0.6)
    if brace:
        a = min(0.34, reach * 0.7)
        _bar(bm, [P(0.012 + a * math.sin(t), -rc - a + a * (1 - math.cos(t)) - 0.006) for t in (math.radians(d) for d in range(0, 91, 10))], along, w * 0.8, 0.01, mat)
        _bar(bm, [P(0.006, -rc - a - 0.07), P(0.006, 0.07)], along, 0.045, 0.012, mat)                             # wall plate
        for dz in (-rc - a - 0.045, 0.045):
            _ball(bm, P(0.014, dz), 0.011, mat, squash=1.0)                                                         # nail heads
    else:
        _bar(bm, [P(0.005, -rc - 0.05), P(0.005, 0.04)], along, 0.04, 0.01, mat)
        _ball(bm, P(0.012, 0.022), 0.009, mat)


def _pole(bm, centre, along, half, r, mat, iron=False):
    """A turned pole with finials at both ends, centred at `centre`, `half` long each way before the finials."""
    prof = [(-half, r)]
    if iron:
        fin = [(0.0, r), (0.004, r * 1.5), (0.012, r * 1.5), (0.016, r * 0.9), (0.03, r * 1.3), (0.05, r * 1.7), (0.07, r * 1.2), (0.1, r * 0.25), (0.105, 0.0)]
    else:
        fin = [(0.0, r), (0.003, r * 1.45), (0.014, r * 1.5), (0.02, r * 1.1), (0.028, r * 0.75), (0.036, r * 1.2), (0.05, r * 1.9), (0.066, r * 2.05),
               (0.082, r * 1.8), (0.094, r * 1.2), (0.1, r * 0.7), (0.108, r * 0.75), (0.118, r * 0.45), (0.13, 0.0)]
    full = [(-half - t, rr) for t, rr in reversed(fin)] + [(half + t, rr) for t, rr in fin]
    _lathe(bm, centre, along, full, mat)


def _hardware_object(name, bm, mats, col):
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    return ob


# ------------------------------------------------------------------------------------------------ cloth sheets
def _sheet(name, nu, nv, pos, uv, mat, col):
    verts = [pos(i, j) for j in range(nv + 1) for i in range(nu + 1)]
    faces = [(j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i) for j in range(nv) for i in range(nu)]
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    layer = me.uv_layers.new(name="art")
    uvs = [uv(i, j) for j in range(nv + 1) for i in range(nu + 1)]
    for loop in me.loops:
        layer.data[loop.index].uv = uvs[loop.vertex_index]
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    return ob


def _simulate_setup(ob, pins, mass, tension, shear, bend, grow, collide, damp=4.0):
    if pins:
        vg = ob.vertex_groups.new(name="pin")
        vg.add(pins, 1.0, "REPLACE")
    md = ob.modifiers.new("Cloth", "CLOTH")
    s = md.settings
    s.quality = 7
    s.mass = mass
    s.tension_stiffness = s.compression_stiffness = tension
    s.shear_stiffness = shear
    s.bending_stiffness = bend
    s.tension_damping = s.compression_damping = s.shear_damping = 8.0
    s.bending_damping = 1.0
    s.air_damping = damp
    s.shrink_min = -grow                                   # negative shrink: the cloth is that much bigger than its hung span (slack)
    if pins:
        s.vertex_group_mass = "pin"
        s.pin_stiffness = 1.0
    c = md.collision_settings
    c.use_collision = collide
    c.use_self_collision = False
    c.distance_min = 0.012
    c.collision_quality = 2
    md.point_cache.frame_start, md.point_cache.frame_end = 1, SIM_FRAMES
    sub = ob.modifiers.new("Sub", "SUBSURF")
    sub.levels = sub.render_levels = 1
    sub.boundary_smooth = "PRESERVE_CORNERS"


def _collider(name, verts, faces, col, friction=30.0):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    ob.modifiers.new("Collision", "COLLISION")
    ob.collision.thickness_outer = 0.004
    ob.collision.thickness_inner = 0.2
    ob.collision.cloth_friction = friction
    ob.collision.damping = 0.9
    return ob


def _bake(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    me.name = old.name
    bpy.data.meshes.remove(old)
    ob.vertex_groups.clear()
    return me


def _wear(me, size, seed, bottom_d, holes, bites, keep_top=0.3, tips=()):
    """Moth holes and bitten edges cut into the baked sheet. bottom_d(u, v) = metres from the lower edge.
    Returns (bm, uv of each vert)."""
    bm = bmesh.new()
    bm.from_mesh(me)
    L = bm.loops.layers.uv.active
    w, h = size
    edge0 = {v for v in bm.verts if v.is_boundary}
    kill = []
    for f in bm.faces:
        u = sum(l[L].uv.x for l in f.loops) / len(f.loops)
        v = sum(l[L].uv.y for l in f.loops) / len(f.loops)
        if (1.0 - v) * h < keep_top or any(math.hypot((u - tu) * w, (v - tv) * h) < 0.07 for tu, tv in tips):
            continue
        x, y = u * w, v * h
        db, ds = bottom_d(u, v), min(u, 1.0 - u) * w
        low = 0.35 + 0.65 * (1.0 - v)                                               # more damage lower down
        patch = noise.noise(Vector((x * 1.1, y * 1.1, seed * 3.1)))                 # the moths found some parts tastier
        tasty = min(1.0, max(0.0, (patch - 0.12) / 0.3)) * low
        hole = noise.noise(Vector((x * 14.0, y * 14.0, seed * 7.3 + 5.0)))
        pin = noise.noise(Vector((x * 47.0, y * 47.0, seed * 2.9 + 8.0)))
        if hole > 0.72 - holes * 0.26 * tasty or pin > 0.8 - holes * 0.2 * tasty:
            kill.append(f)
            continue
        bite = noise.noise(Vector((x * 9.0, y * 9.0, seed * 1.7 + 11.0))) + 0.5 * noise.noise(Vector((x * 31.0, y * 31.0, seed + 2.0)))
        if db < 0.09 and bite > 0.72 - bites * 0.5 + db * 9.0:
            kill.append(f)
        elif ds < 0.05 and bite > 0.78 - bites * 0.3 + ds * 14.0:
            kill.append(f)
    if kill:
        bmesh.ops.delete(bm, geom=kill, context="FACES")
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        ragged = [v for v in bm.verts if v.is_boundary and v not in edge0]
        for _ in range(2):
            bmesh.ops.smooth_vert(bm, verts=ragged, factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    return bm, L


def _strands(bm, L, on_edge, spacing, length, seed, lost=0.3, sway=0.004):
    """Fringe: polylines hanging straight down from every boundary edge whose two ends satisfy on_edge(u, v)."""
    r = random.Random(seed)
    out = []
    uvof = lambda v: v.link_loops[0][L].uv
    for e in bm.edges:
        if not e.is_boundary:
            continue
        a, b = e.verts
        ua, ub = uvof(a), uvof(b)
        if not (on_edge(ua.x, ua.y) and on_edge(ub.x, ub.y)):
            continue
        n = max(1, round(e.calc_length() / spacing))
        for k in range(n):
            p = a.co.lerp(b.co, (k + r.random()) / n)
            gone = noise.noise(Vector((p.x * 7.0, p.y * 7.0 + p.z * 7.0, seed * 0.37)))
            if gone > 0.5 - lost or r.random() < 0.06:
                continue
            ln = length * (0.75 + 0.4 * r.random()) * (0.45 if r.random() < 0.08 else 1.0)
            jx, jy = r.uniform(-sway, sway), r.uniform(-sway, sway)
            out.append([p + Vector((0, 0, 0.004)), p + Vector((jx * 0.3, jy * 0.3, -ln * 0.3)), p + Vector((jx * 0.8, jy * 0.8, -ln * 0.68)), p + Vector((jx * 1.3, jy * 1.3, -ln))])
    return out


def _tassel(hbm, strands, anchor, seed, mat):
    r = random.Random(seed)
    head = anchor + Vector((0, 0, -0.04))
    strands.append([anchor + Vector((0, 0, 0.005)), anchor + Vector((0.001, 0, -0.015)), head])
    strands.append([anchor + Vector((0.0015, 0.001, 0.005)), anchor + Vector((-0.001, 0.001, -0.015)), head])
    _ball(hbm, head, 0.013, mat, squash=1.25)
    _torus(hbm, head + Vector((0, 0, -0.015)), Vector((0, 0, 1)), 0.0085, 0.003, mat, seg=12, sub=6)
    for k in range(44):
        a, rad = 2 * math.pi * k / 44 + r.uniform(-0.1, 0.1), 0.009 * math.sqrt(r.uniform(0.15, 1.0))
        d = Vector((math.cos(a), math.sin(a), 0))
        ln = 0.11 * r.uniform(0.8, 1.1)
        strands.append([head + Vector((0, 0, -0.008)), head + d * rad + Vector((0, 0, -0.022)), head + d * rad * 1.5 + Vector((0, 0, -0.022 - ln * 0.5)),
                        head + d * rad * 1.7 + Vector((r.uniform(-0.003, 0.003), r.uniform(-0.003, 0.003), -0.022 - ln))])


def _strand_object(name, strands, mat, col, thick=0.0011):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth, cu.bevel_resolution, cu.use_fill_caps = thick, 0, False
    for pts in strands:
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for p, co in zip(sp.points, pts):
            p.co = (co.x, co.y, co.z, 1.0)
    cu.materials.append(mat)
    ob = bpy.data.objects.new(name, cu)
    col.objects.link(ob)
    return ob


def _finish(ob, bm, thickness):
    me = ob.data
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    so = ob.modifiers.new("Thickness", "SOLIDIFY")
    so.thickness, so.offset, so.use_rim, so.use_even_offset = thickness, 0.0, True, False


# ------------------------------------------------------------------------------------------------ banners
def _banner_setup(k, cfg, spec, M, col):
    x, side, art, rings, grow, tear, droop = cfg
    yb = side * (4.1 if (side > 0 and abs(x) < 3.5) else BANNER_Y)   # the middle north truss has only a stub hammer beam
    yaw = Matrix.Rotation(((k * 37) % 9 - 4) * 0.014, 3, "Z")        # hung free: none is quite square to the hall
    nrm = yaw @ Vector((0, -side, 0))                              # the face toward the middle of the hall
    du = yaw @ (Vector((1, 0, 0)) * side)                          # the picture's left-to-right as seen from there
    wh, lb = BANNER_W * (1 + 0.5 * grow) / (1 + grow), BANNER_L / (1 + grow)
    res = 0.026
    nu = round(wh / res)
    if rings:
        zp = BANNER_TOP + (RING_R - RING_T - POLE_R) + RING_R - 0.007          # cloth top edge hangs from the ring bottoms at BANNER_TOP
        ls, ns = 0.0, 0
    else:
        zp = BANNER_TOP - SLEEVE_R - 0.002                                      # top of the sleeve at BANNER_TOP
        ls, ns = 2 * math.pi * SLEEVE_R, 7
    nv = ns + round((lb - ls) / res)
    centre = Vector((x, yb, zp))
    top = (zp - (RING_R - RING_T - POLE_R) - RING_R + 0.007) if rings else zp

    def sdist(i, j):
        u = i / nu
        if j <= ns and ns:
            return ls * j / ns
        return ls + (lb * _tail(art, u) - ls) * (j - ns) / (nv - ns)

    def pos(i, j):
        u = i / nu
        a = (u - 0.5) * wh
        s = sdist(i, j)
        if not rings and j <= ns:                                                    # the sewn sleeve, wrapped once round the pole
            th = -math.pi / 2 - 2 * math.pi * j / ns
            rr = SLEEVE_R * (1.0 + 0.16 * noise.noise(Vector((a * 11.0, k * 3.7, j * 0.2))) + 0.1 * math.sin(a * 60.0 + k))
            if j in (0, ns):
                rr = SLEEVE_R
            return centre + du * a + nrm * (rr * math.cos(th)) + Vector((0, 0, rr * math.sin(th)))
        d = s - ls
        wob = 0.055 * noise.noise(Vector((a * 4.2, d * 0.35, k * 5.3))) * min(1.0, d / 0.25)
        return Vector((centre.x, centre.y, top)) + du * a + nrm * wob + Vector((0, 0, -d - (SLEEVE_R if not rings else 0.0)))

    ob = _sheet(f"{PRE}Banner_{k + 1}", nu, nv, pos, lambda i, j: (i / nu, 1.0 - sdist(i, j) / lb), M["banner", art], col)
    ob.pass_index = k
    ring_u = []
    if rings:
        nr = 7
        pins = []
        for q in range(nr):
            u = (q + 0.5) / nr
            ring_u.append(u)
            if droop and q >= nr - droop:
                continue                                                             # the stitching gave way: this corner hangs loose
            i = round(u * nu)
            pins += [i - 1, i, i + 1] if 0 < i < nu else [i]
    else:
        pins = list(range((ns + 1) * (nu + 1)))
    if tear:                                                                         # a rip running up from the lower edge
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bm.verts.ensure_lookup_table()
        r = random.Random(100 + k)
        i, path = round(nu * tear[0]), []
        for j in range(nv, nv - round(tear[1] / res), -1):
            path.append(j * (nu + 1) + i)
            if r.random() < 0.3:
                i += r.choice((-1, 1))
                path.append(j * (nu + 1) + i)
        edges = []
        for a, b in zip(path, path[1:]):
            e = bm.edges.get((bm.verts[a], bm.verts[b]))
            if e:
                edges.append(e)
        bmesh.ops.split_edges(bm, edges=edges)
        bm.to_mesh(ob.data)
        bm.free()
    _simulate_setup(ob, pins, 0.35, 18.0, 6.0, 1.2 + 0.8 * (k % 3), grow, False, damp=3.0)
    return dict(kind="banner", ob=ob, k=k, art=art, rings=rings, ring_u=ring_u, droop=droop, centre=centre, du=du, nrm=nrm, wh=wh,
                beam_z=7.1)


def _banner_finish(rec, M, col):
    ob, k, art = rec["ob"], rec["k"], rec["art"]
    me = _bake(ob)
    tips = ((0.0, 0.0), (1.0, 0.0)) if art % 2 == 0 else ((0.5, 0.0),)
    bottom = lambda u, v: (_tail(art, u) - (1.0 - v)) * BANNER_L
    bm, L = _wear(me, (BANNER_W, BANNER_L), 20 + k * 1.37, bottom, holes=0.55 + 0.45 * ((k * 7) % 5) / 4, bites=0.5 + 0.5 * ((k * 3) % 4) / 3, tips=tips)
    strands = _strands(bm, L, lambda u, v: bottom(u, v) < 0.004, 0.0032, 0.075, 300 + k, lost=0.12 + 0.1 * (k % 3))
    hbm = bmesh.new()
    for tu, tv in tips:
        best = min(bm.verts, key=lambda v: (v.link_loops[0][L].uv.x - tu) ** 2 * 0.1 + (v.link_loops[0][L].uv.y - tv) ** 2)
        if not (k == 5 and tu == 1.0):                                               # one tassel long since lost
            _tassel(hbm, strands, best.co.copy(), 900 + k * 10 + int(tu * 2), 2)
    _finish(ob, bm, 0.0022)
    _strand_object(f"{PRE}Banner_{k + 1}_Fringe", strands, M["trim"], col)
    c, du, nrm, wh = rec["centre"], rec["du"], rec["nrm"], rec["wh"]
    half = wh / 2 + 0.17
    _pole(hbm, c, du, half, POLE_R, 0)
    rc, zt = POLE_R + 0.007, rec["beam_z"] - 0.006 - c.z                     # a forged yoke under the hammer beam, a hook at each end
    back = c - nrm * rc
    xe = wh / 2 + 0.09
    _bar(hbm, [back + du * (-xe - 0.015) + Vector((0, 0, zt)), back + du * -0.1 + Vector((0, 0, zt)), back + du * 0.1 + Vector((0, 0, zt)), back + du * (xe + 0.015) + Vector((0, 0, zt))], nrm, 0.036, 0.012, 1)
    for sgn in (-1, 1):
        e = c + du * (sgn * xe)
        path = [e - nrm * rc + Vector((0, 0, zt)), e - nrm * rc + Vector((0, 0, zt * 0.5))]
        path += [e + nrm * (rc * math.cos(math.radians(a))) + Vector((0, 0, rc * math.sin(math.radians(a)))) for a in range(180, 391, 15)]
        last = path[-1]
        path += [last + nrm * 0.012 + Vector((0, 0, 0.012)), last + nrm * 0.028 + Vector((0, 0, 0.012))]
        _bar(hbm, path, du, 0.03, 0.01, 1, taper=0.6)
        for q in (-1, 1):                                                           # the straps that nail the yoke up into the beam
            sx = c + du * (sgn * 0.09) + nrm * (q * 0.045 - rc)
            _bar(hbm, [sx + Vector((0, 0, zt - 0.004)), sx + Vector((0, 0, zt + 0.004)), sx + nrm * (q * 0.012) + Vector((0, 0, zt + 0.05)), sx + nrm * (q * 0.012) + Vector((0, 0, zt + 0.16))], du, 0.03, 0.008, 1)
            _ball(hbm, sx + nrm * (q * 0.018) + Vector((0, 0, zt + 0.12)), 0.009, 1)
    r = random.Random(40 + k)
    for q, u in enumerate(rec["ring_u"]):
        a = (u - 0.5) * wh
        if rec["droop"] and q >= len(rec["ring_u"]) - rec["droop"]:
            a += 0.03 * (q - len(rec["ring_u"]) + 1) + 0.02                           # empty rings slid along the pole
        _torus(hbm, c + du * a + Vector((0, 0, -(RING_R - RING_T - POLE_R))), du, RING_R, RING_T, 1, tilt=r.uniform(-0.2, 0.2))
    _hardware_object(f"{PRE}Banner_{k + 1}_Pole", hbm, (M["wood"], M["iron"], M["trim"]), col)


# ------------------------------------------------------------------------------------------------ wall hangings
def _hanging_setup(name, key, wall_x, yc, zc, w, h, nrings, res, grow, seed, M, col, bend=5.0):
    """A tapestry on rings from an iron rod. wall_x = the wall face; the room is toward x = 0."""
    nrm = Vector((-1 if wall_x > 0 else 1, 0, 0))
    du = Vector((0, -1 if wall_x > 0 else 1, 0))
    wh, hb = w / (1 + grow), h / (1 + grow)
    nu, nv = round(wh / res), round(hb / res)
    top = zc + h / 2
    org = Vector((wall_x, yc, top)) + nrm * TAP_OFF

    def pos(i, j):
        a, d = (i / nu - 0.5) * wh, hb * j / nv
        billow = 0.035 * noise.noise(Vector((a * 0.9, d * 0.9, seed))) + 0.012 * noise.noise(Vector((a * 4.0, d * 4.0, seed + 9.0)))
        return org + du * a + nrm * (billow * min(1.0, d / 0.3) + 0.02 * min(1.0, d / 0.3)) + Vector((0, 0, -d))

    ob = _sheet(PRE + name, nu, nv, pos, lambda i, j: (i / nu, 1.0 - j / nv), M[key], col)
    pins, ring_a = [], []
    for q in range(nrings):
        u = (q + 0.5) / nrings if nrings < 8 else 0.012 + (1 - 0.024) * q / (nrings - 1)
        i = min(nu, max(0, round(u * nu)))
        ring_a.append((i / nu - 0.5) * wh)
        pins += [p for p in (i - 1, i, i + 1) if 0 <= p <= nu] if res < 0.045 else [i]
    _simulate_setup(ob, pins, 0.9, 40.0, 15.0, bend, grow, True, damp=5.0)
    return dict(kind="hanging", ob=ob, name=name, key=key, org=org, du=du, nrm=nrm, wh=wh, ring_a=ring_a, size=(w, h), seed=seed,
                wall=Vector((wall_x, yc, top)))


def _hanging_finish(rec, M, col):
    ob, (w, h), seed = rec["ob"], rec["size"], rec["seed"]
    me = _bake(ob)
    bm, L = _wear(me, (w, h), seed, lambda u, v: v * h, holes=0.3, bites=0.75, keep_top=0.25)
    wall, nrm = rec["wall"], rec["nrm"]
    for v in bm.verts:                                                               # belt and braces: nothing may end inside the wall
        d = (v.co - wall).dot(nrm)
        if d < 0.014:
            v.co += nrm * (0.014 - d)
    warp = _strands(bm, L, lambda u, v: v < 0.004, 0.006, 0.035, int(seed * 10), lost=0.42, sway=0.006)      # loose warp ends along the worn hem
    _finish(ob, bm, 0.005)
    if warp:
        _strand_object(PRE + rec["name"] + "_Warp", warp, M["warp"], col, thick=0.0009)
    hbm = bmesh.new()
    rod_r, R, T = 0.016, 0.034, 0.004
    zr = (R - T - rod_r) + R - 0.007                                                 # rod centre above the cloth's top edge
    c = rec["org"] + Vector((0, 0, zr))
    half = rec["wh"] / 2 + 0.12
    _pole(hbm, c, rec["du"], half, rod_r, 0, iron=True)
    r = random.Random(int(seed * 100))
    for a in rec["ring_a"]:
        _torus(hbm, c + rec["du"] * a + Vector((0, 0, -(R - T - rod_r))), rec["du"], R, T, 0, tilt=r.uniform(-0.25, 0.25))
        _bar(hbm, [c + rec["du"] * a + Vector((0, 0, -zr + 0.012)), c + rec["du"] * a + Vector((0, 0, -zr - 0.03))], rec["du"], 0.022, 0.006, 1)   # sewn tab
    nb = max(2, round(rec["wh"] / 1.9) + 1)
    for q in range(nb):
        a = -half + 0.06 + (2 * half - 0.12) * q / (nb - 1)
        if nb > 2 and 0 < q < nb - 1:
            a += 0.11                                                                # keep clear of a ring
        _bracket(hbm, rec["wall"] + rec["du"] * a + Vector((0, 0, zr)), rec["nrm"], rec["du"], TAP_OFF, rod_r, 0, brace=False)
    _hardware_object(PRE + rec["name"] + "_Rod", hbm, (M["iron"], M["tab"]), col)


# ------------------------------------------------------------------------------------------------ table runner
def _runner_xz(s, xa, xb, zc):
    """Where the cloth is at arclength s from the bottom of its west drop: down the west edge, over the table, down the east edge."""
    rr, hang = RUNNER_ARC_R, RUNNER_HANG
    arc = math.pi / 2 * rr
    flat = xb - xa
    if s < hang:
        return xa - rr, zc - rr - hang + s, True
    s -= hang
    if s < arc:
        al = math.pi - s / rr
        return xa + rr * math.cos(al), zc - rr + rr * math.sin(al), False
    s -= arc
    if s < flat:
        return xa + s, zc, False
    s -= flat
    if s < arc:
        al = s / rr
        return xb + rr * math.sin(al), zc - rr + rr * math.cos(al), False
    s -= arc
    return xb + rr, zc - rr - s, True


def build_runner(col, spec, M=None):
    """The table runner, laid as a finished sheet: soft rolling bunches (kept clear of the three spreads), hanging at both ends with a fringe."""
    T = spec.TABLE
    M = M or {"runner": _runner_mat(_runner_length(T)), "trim": _plain_mat("MAT_h2_cloth_fringe", (0.17, 0.115, 0.04), 0.6, grain=(400, 400, 400), sheen=0.5)}
    xa, xb = T["x0"], T["x1"]
    zc = T["top"] + 0.0125
    total = _runner_length(T)
    res = 0.0125
    nu, nv = round(RUNNER_W / 0.0125), round(total / res)
    # x, half-length of the bunch, height, lean, wavelength, phase
    rucks = [(-7.05, 0.45, 0.034, 0.45, 0.17, 0.4), (-6.0, 0.28, 0.022, -0.5, 0.15, 2.1), (-2.65, 0.42, 0.036, -0.7, 0.19, 1.2), (2.35, 0.40, 0.032, 0.35, 0.16, 3.0),
             (3.0, 0.25, 0.020, -0.4, 0.14, 0.2), (6.15, 0.45, 0.038, 0.6, 0.18, 4.4)]

    def pos(i, j):
        s = total * j / nv
        x, z, hang = _runner_xz(s, xa, xb, zc)
        yy = (i / nu - 0.5) * RUNNER_W
        y = T["y"] + yy + 0.05 * noise.noise(Vector((x * 0.35, 0.0, 4.2)))                         # not laid dead straight
        z += 0.0014 * noise.noise(Vector((x * 7.0, yy * 11.0, 1.5)))
        if hang:
            x += 0.010 * math.sin(yy * 2 * math.pi / 0.21 + 1.3 * noise.noise(Vector((yy * 3, 0, 2)))) * 0.5          # a little pleating where it hangs
            x += (-0.004 if x < 0 else 0.004) * noise.noise(Vector((yy * 9, z * 5, 1.0)))
        elif xa < x < xb:
            for (rx, sp, ht, lean, lam, ph) in rucks:
                d = x - rx + lean * yy
                env = math.exp(-(d / sp) ** 2) * (0.55 + 0.45 * noise.noise(Vector((x * 2.0, yy * 3.1, rx))))
                env *= 0.30 + 0.70 * (0.5 + 0.5 * math.tanh((yy * (1 if lean > 0 else -1) + 0.04) * 10.0))        # pushed up from one side
                a = d * 2 * math.pi / lam + ph + 1.6 * noise.noise(Vector((x * 2.6, yy * 4.0, rx + 7.0)))
                f = 0.62 * math.sin(a) + 0.28 * math.sin(2.07 * a + 1.1) + 0.16 * math.sin(0.5 * a)
                z += ht * env * (0.5 + 0.5 * f / 1.06)
                y += 0.02 * math.exp(-(d / sp) ** 2) * math.sin(rx * 3.0)
        return Vector((x, y, z))

    ob = _sheet(PRE + "Runner", nu, nv, pos, lambda i, j: (i / nu, j / nv), M["runner"], col)
    me = ob.data
    bm, Lyr = _wear(me, (RUNNER_W, total), 77.0, lambda u, v: min(v, 1.0 - v) * total, holes=0.05, bites=0.25, keep_top=0.0)
    strands = _strands(bm, Lyr, lambda u, v: v < 0.0004 or v > 0.9996, 0.0032, 0.055, 555, lost=0.10)
    _finish(ob, bm, RUNNER_T)
    bm2 = None
    up = sum(f.normal.z for f in ob.data.polygons) > 0
    ob.modifiers["Thickness"].offset = 1.0 if up else -1.0                           # thickness grows upward, off the table
    _strand_object(PRE + "Runner_Fringe", strands, M["trim"], col)
    return ob


# ------------------------------------------------------------------------------------------------ build
def build(col, spec):
    sc = bpy.context.scene
    M = _materials()
    linked_here = False
    if col.name not in {c.name for c in sc.collection.children_recursive}:
        sc.collection.children.link(col)                                             # the solver needs the cloth in the scene
        linked_here = True

    recs = []
    piers = list(spec.TRUSS_X[1:spec.BAYS])
    #         art  rings  slack  tear(u, metres)  loose rings
    south = [(0, False, 0.3, None, 0), (1, True, 0.13, None, 0), (2, False, 0.38, (0.36, 0.9), 0), (3, False, 0.33, None, 0), (4, True, 0.16, None, 2)]
    north = [(5, True, 0.15, None, 0), (4, False, 0.35, None, 0), (0, False, 0.28, None, 0), (2, False, 0.3, (0.62, 0.55), 0), (1, False, 0.42, None, 0)]
    k = 0
    for side, row in ((-1, south), (1, north)):
        for x, cfg in zip(piers, row):
            recs.append(_banner_setup(k, (x, side, *cfg), spec, M, col))
            k += 1
    recs.append(_hanging_setup("GreatTapestry", "great", spec.X1, 0.0, 4.0, 8.4, 4.8, 11, 0.05, 0.085, 3.3, M, col, bend=6.0))
    recs.append(_hanging_setup("Achievement", "achievement", spec.X0, 0.0, 6.45, 2.3, 2.3, 6, 0.04, 0.04, 5.1, M, col))
    recs.append(_hanging_setup("TreeOfLife", "tree", spec.X0, -4.3, 5.6, 2.4, 2.4, 6, 0.04, 0.05, 6.4, M, col))
    recs.append(_hanging_setup("Diaper", "diaper", spec.X0, 4.3, 5.6, 2.4, 2.4, 6, 0.04, 0.03, 7.9, M, col))

    T = spec.TABLE
    tmp = []
    for xw in (spec.X1, spec.X0):                                                    # temporary colliders: the two end walls and the table top
        s = 1 if xw > 0 else -1
        tmp.append(_collider(PRE + "tmp_wall", [(xw, -7, 0), (xw, 7, 0), (xw, 7, 11), (xw, -7, 11), (xw + s, -7, 0), (xw + s, 7, 0), (xw + s, 7, 11), (xw + s, -7, 11)],
                             [(3, 2, 1, 0), (4, 5, 6, 7)] if s > 0 else [(0, 1, 2, 3), (7, 6, 5, 4)], col, friction=5.0))   # front face must look INTO the room
    a, b, c, d, zt, zb = T["x0"], T["x1"], T["y"] - T["half_w"], T["y"] + T["half_w"], T["top"] - 0.014, T["top"] - 0.3
    tmp.append(_collider(PRE + "tmp_table", [(a, c, zb), (b, c, zb), (b, d, zb), (a, d, zb), (a, c, zt), (b, c, zt), (b, d, zt), (a, d, zt)],
                         [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (3, 2, 1, 0)], col, friction=40.0))

    for f in range(1, SIM_FRAMES + 1):
        sc.frame_set(f)
    for rec in recs:
        {"banner": _banner_finish, "hanging": _hanging_finish}[rec["kind"]](rec, M, col)
    build_runner(col, spec, M)
    for ob in tmp:
        me = ob.data
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
    sc.frame_set(1)
    if linked_here:
        sc.collection.children.unlink(col)


TEST_VIEWS = [
    ((-8.4, -0.4, 1.7), (14.0, 0.6, 3.6), 18),            # wide, from the door
    ((2.2, -0.8, 4.6), (4.4, -3.75, 5.9), 26),              # medium: a sleeved banner and its neighbour
    ((4.25, -2.95, 3.95), (4.75, -3.75, 3.82), 32),         # close: lower edge of a banner, under 1 m
    ((12.75, 0.9, 6.15), (13.94, 0.25, 6.42), 30),        # close: tapestry top, rod and rings
    ((9.5, 1.8, 2.6), (14.0, -0.6, 3.6), 24),             # medium: the great tapestry
    ((-8.5, 0.5, 5.6), (-14.0, 0.0, 6.1), 20),            # the west wall hangings from the gallery front
    ((3.0, -0.9, 1.45), (5.6, 0.0, 0.86), 28),             # the runner: rucks and the far end
    ((8.75, -2.8, 6.6), (9.33, -3.75, 6.85), 30),           # close: pole, bracket and rings
]
