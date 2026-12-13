"""CELLAR2 cellarage: tuns on cradles, barrels, racked bottles, ice, hook rail, trestle, the crypt gate and the wall chains.

Everything is built in code from numpy-made meshes (casks, bottles, ice, cloth, cobwebs) and setkit parts (cradle runners, trestle,
bars, chains, boards).  build(col, spec) is deterministic.  Object names start CELLAR2_Cellarage_, materials MAT_cellar2_cellarage_.
"""
import math
import time
import traceback

import bmesh
import bpy
import numpy as np

from setkit import core, mats, metal, scatter, timber

PRE = "CELLAR2_Cellarage_"
MP = "MAT_cellar2_cellarage_"
TAU = 2.0 * math.pi
FLOOR = -0.008
TEST_ROOMS = ("wine", "dissect", "tunnel", "crypt")
LIGHTS = []
FAILS = []


# ===================================================================================================== mesh toolkit
def rot_axes(axis, ref=(0.0, 0.0, 1.0)):
    """3x3 matrix whose columns are ex, ey, ez = axis (right handed)."""
    ez = np.asarray(axis, float)
    ez = ez / np.linalg.norm(ez)
    r = np.asarray(ref, float)
    if abs(ez @ r) > 0.95:
        r = np.array([1.0, 0.0, 0.0]) if abs(ez[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    ex = np.cross(r, ez)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    return np.stack([ex, ey, ez], 1)


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def fnoise(P, seed=0, octaves=3, scale=1.0):
    """Cheap smooth 3D noise, roughly -1..1: sums of random plane waves."""
    P = np.atleast_2d(np.asarray(P, float)) * scale
    rng = np.random.default_rng(1000 + seed)
    out = np.zeros(len(P))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        for _ in range(3):
            w = rng.normal(size=3)
            w = w / np.linalg.norm(w) * rng.uniform(2.0, 4.0) * (2 ** o)
            out += amp * np.sin(P @ w + rng.uniform(0, TAU))
            tot += amp
        amp *= 0.5
    return out / tot * 1.5


class Acc:
    """Accumulates many parts into one mesh object (per-vertex UV 'h2uv' and a 'bt' colour attribute read by the shaders)."""

    def __init__(s):
        s.V, s.F, s.UV, s.BT, s.MI, s.n = [], [], [], [], [], 0

    def add(s, V, F, uv=None, bt=None, mi=0, xf=None):
        V = np.asarray(V, float)
        if xf is not None:
            V = V @ np.asarray(xf[0], float).T + np.asarray(xf[1], float)
        k = len(V)
        s.V.append(V)
        s.UV.append(np.zeros((k, 2)) if uv is None else np.asarray(uv, float).reshape(k, 2))
        s.BT.append(np.zeros((k, 4)) if bt is None else np.broadcast_to(np.asarray(bt, float), (k, 4)).copy())
        for f in F:
            s.F.append(tuple(int(i) + s.n for i in f))
            s.MI.append(mi)
        s.n += k

    def finish(s, col, name, mlist, sharp=38.0, bevel=0.0, damp=False, bev_seg=2):
        if not s.F:
            return None
        if not isinstance(mlist, (list, tuple)):
            mlist = [mlist]
        V = np.concatenate(s.V)
        UV = np.concatenate(s.UV)
        BT = np.concatenate(s.BT)
        if damp:
            BT[:, 1] = np.clip(1.15 * np.exp(-(V[:, 2] + 0.01) / 0.30), 0.0, 1.0)
        me = bpy.data.meshes.new(name)
        me.from_pydata(V.tolist(), [], s.F)
        me.update()
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        if sharp:
            bm = bmesh.new()
            bm.from_mesh(me)
            thr = math.radians(sharp)
            for e in bm.edges:
                if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > thr:
                    e.smooth = False
            bm.to_mesh(me)
            bm.free()
        for m in mlist:
            me.materials.append(m)
        if len(mlist) > 1:
            me.polygons.foreach_set("material_index", s.MI)
        uvl = me.uv_layers.new(name="h2uv")
        vi = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", vi)
        uvl.data.foreach_set("uv", UV[vi].ravel())
        ca = me.color_attributes.new("bt", "FLOAT_COLOR", "POINT")
        ca.data.foreach_set("color", BT.ravel())
        ob = core.link(col, name, me)
        if bevel:
            m = ob.modifiers.new("Bevel", "BEVEL")
            m.width = bevel
            m.segments = bev_seg
            m.limit_method = "ANGLE"
            m.angle_limit = math.radians(40.0)
        return ob


def lathe(prof, seg=48, a0=0.0, a1=TAU, mod=None, loop=False):
    """Surface of revolution about z. prof [(r, z)..] bottom to top; loop=True closes the profile (a solid ring: walk it
    outer-bottom -> outer-top -> inner-top -> inner-bottom). Partial arcs get end caps when loop. -> V, F, UV."""
    prof = np.asarray(prof, float)
    m = len(prof)
    full = abs((a1 - a0) - TAU) < 1e-9
    ns = seg if full else seg + 1
    th = np.linspace(a0, a1, seg + 1)[:ns]
    rows, idx, n = [], [], 0
    uv = []
    for j in range(m):
        r, z = prof[j]
        if r < 1e-9:
            rows.append(np.array([[0.0, 0.0, z]]))
            idx.append(np.full(ns, n))
            uv.append(np.array([[z, 0.0]]))
            n += 1
        else:
            rr = np.full(ns, r)
            if mod is not None:
                rr = rr * mod(th, np.full(ns, z))
            rows.append(np.column_stack([rr * np.cos(th), rr * np.sin(th), np.full(ns, z)]))
            idx.append(np.arange(n, n + ns))
            uv.append(np.column_stack([np.full(ns, z), th * r]))
            n += ns
    V = np.concatenate(rows)
    UV = np.concatenate(uv)
    F = []
    pairs = [(j, j + 1) for j in range(m - 1)] + ([(m - 1, 0)] if loop else [])
    for j, k in pairs:
        for i in range(ns if full else ns - 1):
            i2 = (i + 1) % ns
            a, b, c, d = idx[j][i], idx[j][i2], idx[k][i2], idx[k][i]
            if a == b and c == d:
                continue
            if a == b:
                F.append((a, c, d))
            elif c == d:
                F.append((a, b, c))
            else:
                F.append((a, b, c, d))
    if loop and not full:
        F.append(tuple(int(idx[j][0]) for j in range(m)))
        F.append(tuple(int(idx[j][ns - 1]) for j in range(m - 1, -1, -1)))
    return V, F, UV


def sweep(path, rad, sides=8, caps=True, closed=False):
    """Round tube along a polyline; rad is a number or an array per path point. -> V, F, UV."""
    P = np.asarray(path, float)
    n = len(P)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0] @ np.array([0.0, 0.0, 1.0])) < 0.9 else np.array([1.0, 0.0, 0.0])
    N0 = np.cross(T[0], ref)
    N0 /= np.linalg.norm(N0)
    Ns = [N0]
    for i in range(1, n):
        v = Ns[-1] - T[i] * (Ns[-1] @ T[i])
        ln = np.linalg.norm(v)
        Ns.append(v / ln if ln > 1e-9 else Ns[-1])
    Ns = np.array(Ns)
    Bs = np.cross(T, Ns)
    rad = np.broadcast_to(np.asarray(rad, float), (n,))
    ph = np.linspace(0, TAU, sides, endpoint=False)
    V = np.concatenate([P[i] + rad[i] * (np.cos(ph)[:, None] * Ns[i] + np.sin(ph)[:, None] * Bs[i]) for i in range(n)])
    F = []
    for j in range(n - 1):
        for i in range(sides):
            i2 = (i + 1) % sides
            F.append((j * sides + i, j * sides + i2, (j + 1) * sides + i2, (j + 1) * sides + i))
    if caps:
        F.append(tuple(range(sides - 1, -1, -1)))
        F.append(tuple(range((n - 1) * sides, n * sides)))
    return V, F, np.zeros((len(V), 2))


def prism(poly, z0, z1):
    """Convex or simple polygon (ccw, n x 2) extruded from z0 to z1. -> V, F, UV (u, v = polygon x, y)."""
    poly = np.asarray(poly, float)
    n = len(poly)
    V = np.concatenate([np.column_stack([poly, np.full(n, z0)]), np.column_stack([poly, np.full(n, z1)])])
    F = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    for i in range(n):
        i2 = (i + 1) % n
        F.append((i, i2, n + i2, n + i))
    return V, F, np.concatenate([poly, poly])


def rbox(hx, hy, hz, r, seg=3, cuts=2):
    """Rounded box (bmesh bevel + subdivision), outward normals. -> V, F."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    for v in bm.verts:
        v.co.x *= hx
        v.co.y *= hy
        v.co.z *= hz
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=r, segments=seg, profile=0.5, affect="EDGES")
    if cuts:
        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=cuts, use_grid_fill=True)
    bm.verts.ensure_lookup_table()
    V = np.array([tuple(v.co) for v in bm.verts])
    F = [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    return V, F


def disc_poly(cx, cy, rx, ry, rng, n=36, wob=0.2, rot=0.0):
    a = np.linspace(0, TAU, n, endpoint=False)
    k1, k2, k3 = rng.uniform(0, TAU, 3)
    r = 1.0 + wob * (0.5 * np.sin(2 * a + k1) + 0.3 * np.sin(3 * a + k2) + 0.2 * np.sin(5 * a + k3))
    x, y = rx * r * np.cos(a), ry * r * np.sin(a)
    c, s = math.cos(rot), math.sin(rot)
    return np.column_stack([cx + c * x - s * y, cy + s * x + c * y])


# ===================================================================================================== materials
def _in(t, node, idx, v):
    if v is None:
        return
    sk = node.inputs[idx]
    if isinstance(v, bpy.types.NodeSocket):
        t.links.new(v, sk)
    else:
        if hasattr(v, "__len__") and len(v) == 3 and hasattr(sk.default_value, "__len__") and len(sk.default_value) == 4:
            v = tuple(v) + (1.0,)
        sk.default_value = v


def _nt(m):
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    return t


def _mth(t, op, a, b=None, c=None, clamp=False):
    n = t.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    _in(t, n, 0, a)
    _in(t, n, 1, b)
    _in(t, n, 2, c)
    return n.outputs[0]


def _mix(t, fac, a, b, blend="MIX"):
    n = t.nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    n.blend_type = blend
    _in(t, n, 0, fac)
    _in(t, n, 6, a)
    _in(t, n, 7, b)
    return n.outputs[2]


def _rng(t, v, a0, a1, b0=0.0, b1=1.0, smooth=True):
    n = t.nodes.new("ShaderNodeMapRange")
    n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
    n.clamp = True
    for i, x in enumerate((v, a0, a1, b0, b1)):
        _in(t, n, i, x)
    return n.outputs[0]


def _noise(t, vec, scale, detail=4.0, rough=0.55):
    n = t.nodes.new("ShaderNodeTexNoise")
    n.noise_dimensions = "3D"
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    if vec is not None:
        t.links.new(vec, n.inputs["Vector"])
    return n.outputs["Fac"]


def _xyz(t, x, y, z):
    n = t.nodes.new("ShaderNodeCombineXYZ")
    _in(t, n, 0, x)
    _in(t, n, 1, y)
    _in(t, n, 2, z)
    return n.outputs[0]


def _ramp(t, fac, stops):
    n = t.nodes.new("ShaderNodeValToRGB")
    els = n.color_ramp.elements
    while len(els) < len(stops):
        els.new(0.5)
    for e, (p, c) in zip(els, stops):
        e.position = p
        e.color = tuple(c) + (1.0,)
    t.links.new(fac, n.inputs[0])
    return n.outputs[0]


def _attr(t):
    at = t.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "bt"
    at.attribute_type = "GEOMETRY"
    sep = t.nodes.new("ShaderNodeSeparateColor")
    t.links.new(at.outputs["Color"], sep.inputs[0])
    return at, sep


def _geo(t):
    g = t.nodes.new("ShaderNodeNewGeometry")
    sp = t.nodes.new("ShaderNodeSeparateXYZ")
    t.links.new(g.outputs["Position"], sp.inputs[0])
    sn = t.nodes.new("ShaderNodeSeparateXYZ")
    t.links.new(g.outputs["Normal"], sn.inputs[0])
    return g, sp, sn


def _uv(t, name="h2uv"):
    u = t.nodes.new("ShaderNodeUVMap")
    u.uv_map = name
    sp = t.nodes.new("ShaderNodeSeparateXYZ")
    t.links.new(u.outputs[0], sp.inputs[0])
    return sp.outputs[0], sp.outputs[1]


def _bump(t, height, strength, dist):
    b = t.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = strength
    b.inputs["Distance"].default_value = dist
    t.links.new(height, b.inputs["Height"])
    return b.outputs[0]


def _principled(t, **kw):
    p = t.nodes.new("ShaderNodeBsdfPrincipled")
    for k, v in kw.items():
        if k in p.inputs:
            _in(t, p, k, v)
    return p


def _out(t, shader):
    o = t.nodes.new("ShaderNodeOutputMaterial")
    t.links.new(shader, o.inputs["Surface"])
    return o


def mat_wood():
    nm = MP + "oak"
    m = bpy.data.materials.get(nm)
    if m:
        return m
    m = bpy.data.materials.new(nm)
    t = _nt(m)
    at, sep = _attr(t)
    tone, damp, stain, tide = sep.outputs[0], sep.outputs[1], sep.outputs[2], at.outputs["Alpha"]
    g, pz, nz = _geo(t)
    u, v = _uv(t)
    vec = _xyz(t, _mth(t, "MULTIPLY", u, 2.2), _mth(t, "MULTIPLY", v, 46.0), _mth(t, "MULTIPLY", tone, 37.0))
    vec2 = _xyz(t, _mth(t, "MULTIPLY", u, 7.0), _mth(t, "MULTIPLY", v, 190.0), _mth(t, "MULTIPLY", tone, 91.0))
    g1 = _noise(t, vec, 1.0, 5.0, 0.55)
    g2 = _noise(t, vec2, 1.0, 3.0, 0.5)
    grain = _mth(t, "ADD", _mth(t, "MULTIPLY", g1, 0.65), _mth(t, "MULTIPLY", g2, 0.35))
    gr = _rng(t, grain, 0.3, 0.75, 0.0, 1.0, False)
    c0 = _ramp(t, gr, [(0.0, (0.010, 0.006, 0.0035)), (0.5, (0.048, 0.029, 0.015)), (1.0, (0.100, 0.062, 0.034))])
    c1a = _mix(t, 1.0, c0, _mth(t, "ADD", 0.55, _mth(t, "MULTIPLY", tone, 0.95)), "MULTIPLY")
    pos = g.outputs["Position"]
    px_, py_ = t.nodes.new("ShaderNodeSeparateXYZ"), None
    t.links.new(pos, px_.inputs[0])
    gm = _rng(t, _noise(t, pos, 2.6, 5.0, 0.62), 0.28, 0.72, 0.30, 1.0)
    c1b = _mix(t, 1.0, c1a, gm, "MULTIPLY")
    strv = _xyz(t, _mth(t, "MULTIPLY", px_.outputs[0], 24.0), _mth(t, "MULTIPLY", px_.outputs[1], 24.0), _mth(t, "MULTIPLY", px_.outputs[2], 2.2))
    streak = _rng(t, _noise(t, strv, 1.0, 4.0, 0.6), 0.45, 0.72)
    c1 = _mix(t, _mth(t, "MULTIPLY", streak, 0.6), c1b, (0.008, 0.006, 0.004))
    big = _noise(t, pos, 9.0, 4.0, 0.6)
    damp_e = _mth(t, "MULTIPLY", damp, _rng(t, big, 0.25, 0.7, 0.4, 1.0))
    c2 = _mix(t, _mth(t, "MULTIPLY", damp_e, 0.7), c1, (0.028, 0.026, 0.020))
    mould = _mth(t, "MULTIPLY", _rng(t, _noise(t, pos, 22.0, 5.0, 0.6), 0.52, 0.72), _mth(t, "MULTIPLY", damp, 0.9))
    c3 = _mix(t, _mth(t, "MULTIPLY", mould, 0.65), c2, (0.115, 0.135, 0.100))
    # tide mark: darker below the line, a dark rim on it (only where the tide height is set)
    on = _mth(t, "GREATER_THAN", tide, 0.02)
    wob = _mth(t, "MULTIPLY", _noise(t, pos, 11.0, 3.0), 0.045)
    dz = _mth(t, "SUBTRACT", _mth(t, "ADD", pz.outputs[2], wob), tide)
    below = _mth(t, "MULTIPLY", _rng(t, dz, 0.010, -0.010), on)
    rim = _mth(t, "MULTIPLY", _mth(t, "EXPONENT", _mth(t, "MULTIPLY", _mth(t, "MULTIPLY", dz, dz), -6500.0)), on)
    c4 = _mix(t, _mth(t, "MULTIPLY", below, 0.72), c3, (0.014, 0.012, 0.009))
    c5 = _mix(t, _mth(t, "MULTIPLY", rim, 0.92), c4, (0.006, 0.004, 0.003))
    c6 = _mix(t, _mth(t, "MULTIPLY", stain, _mth(t, "ADD", 0.55, _mth(t, "MULTIPLY", g1, 0.45))), c5, (0.040, 0.006, 0.009))
    dust = _mth(t, "MULTIPLY", _rng(t, nz.outputs[2], 0.30, 0.95), _rng(t, _noise(t, pos, 31.0, 4.0), 0.25, 0.8, 0.35, 1.0))
    dust_s = _mth(t, "MULTIPLY", _rng(t, _noise(t, pos, 17.0, 4.0, 0.6), 0.5, 0.85), 0.2)
    c7 = _mix(t, _mth(t, "MAXIMUM", _mth(t, "MULTIPLY", dust, 0.38), dust_s), c6, (0.085, 0.079, 0.07))
    rough = _mth(t, "SUBTRACT", _mth(t, "ADD", 0.62, _mth(t, "MULTIPLY", dust, 0.3)), _mth(t, "MULTIPLY", damp_e, 0.3))
    nrm = _bump(t, grain, 0.45, 0.004)
    p = _principled(t, **{"Base Color": c7, "Roughness": rough, "Normal": nrm})
    _out(t, p.outputs[0])
    return m


def mat_glass():
    nm = MP + "bottle_glass"
    m = bpy.data.materials.get(nm)
    if m:
        return m
    m = bpy.data.materials.new(nm)
    t = _nt(m)
    at, sep = _attr(t)
    dustiness = at.outputs["Alpha"]
    g, pz, nz = _geo(t)
    pos = g.outputs["Position"]
    gl = _principled(t, **{"Base Color": at.outputs["Color"], "Roughness": 0.045, "IOR": 1.5, "Transmission Weight": 1.0})
    dmask = _mth(t, "MULTIPLY", _mth(t, "MULTIPLY", _rng(t, nz.outputs[2], 0.15, 0.85), _rng(t, _noise(t, pos, 38.0, 4.0), 0.3, 0.75, 0.3, 1.0)), dustiness)
    smudge = _mth(t, "MULTIPLY", _rng(t, _noise(t, pos, 70.0, 3.0), 0.55, 0.8), 0.45)
    mask = _mth(t, "ADD", dmask, _mth(t, "MULTIPLY", smudge, dustiness))
    dust = _principled(t, **{"Base Color": (0.19, 0.175, 0.15), "Roughness": 0.95})
    mx = t.nodes.new("ShaderNodeMixShader")
    _in(t, mx, 0, _mth(t, "MINIMUM", mask, 0.92))
    t.links.new(gl.outputs[0], mx.inputs[1])
    t.links.new(dust.outputs[0], mx.inputs[2])
    _out(t, mx.outputs[0])
    return m


def mat_attr_colour(key, rough=0.6, dust=0.0, bump=0.0, metallic=0.0, sheen_noise=True):
    """Principled material whose colour is the per-vertex 'bt' RGB (wax seals, labels, sacking)."""
    nm = MP + key
    m = bpy.data.materials.get(nm)
    if m:
        return m
    m = bpy.data.materials.new(nm)
    t = _nt(m)
    at, sep = _attr(t)
    g, pz, nz = _geo(t)
    pos = g.outputs["Position"]
    col = at.outputs["Color"]
    if dust:
        mask = _mth(t, "MULTIPLY", _rng(t, nz.outputs[2], 0.2, 0.9), _rng(t, _noise(t, pos, 40.0, 4.0), 0.3, 0.8, 0.3, 1.0))
        col = _mix(t, _mth(t, "MULTIPLY", mask, dust), col, (0.18, 0.17, 0.15))
    kw = {"Base Color": col, "Roughness": rough, "Metallic": metallic}
    if bump:
        kw["Normal"] = _bump(t, _noise(t, pos, 260.0, 3.0), bump, 0.002)
    p = _principled(t, **kw)
    _out(t, p.outputs[0])
    return m


def mat_ice():
    nm = MP + "ice"
    m = bpy.data.materials.get(nm)
    if m:
        return m
    m = bpy.data.materials.new(nm)
    t = _nt(m)
    at, sep = _attr(t)
    off = _mth(t, "MULTIPLY", sep.outputs[0], 40.0)
    g, pz, nz = _geo(t)
    sp = t.nodes.new("ShaderNodeSeparateXYZ")
    t.links.new(g.outputs["Position"], sp.inputs[0])
    shifted = _xyz(t, _mth(t, "ADD", sp.outputs[0], off), sp.outputs[1], sp.outputs[2])
    cloud = _noise(t, shifted, 6.0, 5.0, 0.6)
    fine = _noise(t, shifted, 60.0, 3.0, 0.5)
    cl = _rng(t, cloud, 0.38, 0.72)
    rough = _mth(t, "ADD", 0.07, _mth(t, "MULTIPLY", cl, 0.30))
    p = _principled(t, **{"Base Color": (0.36, 0.42, 0.44), "Roughness": rough, "IOR": 1.31, "Transmission Weight": _mth(t, "SUBTRACT", 0.95, _mth(t, "MULTIPLY", cl, 0.45)),
                          "Subsurface Weight": _mth(t, "ADD", 0.10, _mth(t, "MULTIPLY", cl, 0.35)), "Subsurface Scale": 0.03,
                          "Emission Color": (0.55, 0.75, 1.0), "Emission Strength": 0.0,
                          "Coat Weight": 0.5, "Coat Roughness": 0.04, "Normal": _bump(t, fine, 0.2, 0.003)})
    if "Subsurface Radius" in p.inputs:
        p.inputs["Subsurface Radius"].default_value = (0.35, 0.55, 0.9)
    _out(t, p.outputs[0])
    return m


def mat_sack():
    nm = MP + "sacking"
    m = bpy.data.materials.get(nm)
    if m:
        return m
    m = bpy.data.materials.new(nm)
    t = _nt(m)
    u, v = _uv(t)
    at, sep = _attr(t)
    g, pz, nz = _geo(t)
    wa = t.nodes.new("ShaderNodeTexWave")
    wa.wave_type = "BANDS"
    wa.bands_direction = "X"
    wa.inputs["Scale"].default_value = 1.0
    wb = t.nodes.new("ShaderNodeTexWave")
    wb.wave_type = "BANDS"
    wb.bands_direction = "Y"
    uvv = _xyz(t, _mth(t, "MULTIPLY", u, 55.0), _mth(t, "MULTIPLY", v, 55.0), 0.0)
    for w in (wa, wb):
        w.inputs["Scale"].default_value = 1.0
        w.inputs["Distortion"].default_value = 1.2
        w.inputs["Detail"].default_value = 2.0
        t.links.new(uvv, w.inputs["Vector"])
    weave = _mth(t, "MULTIPLY", wa.outputs["Fac"], wb.outputs["Fac"])
    blot = _noise(t, g.outputs["Position"], 6.0, 5.0, 0.6)
    c = _ramp(t, _mth(t, "ADD", _mth(t, "MULTIPLY", weave, 0.5), _mth(t, "MULTIPLY", blot, 0.7)),
              [(0.0, (0.035, 0.024, 0.013)), (0.55, (0.11, 0.075, 0.04)), (1.0, (0.20, 0.145, 0.08))])
    damp = _mix(t, _mth(t, "MULTIPLY", sep.outputs[1], 0.6), c, (0.05, 0.035, 0.022))
    p = _principled(t, **{"Base Color": damp, "Roughness": 0.96, "Normal": _bump(t, weave, 1.0, 0.004)})
    _out(t, p.outputs[0])
    return m


def mat_chalk():
    nm = MP + "chalk"
    m = bpy.data.materials.get(nm)
    if m:
        return m
    m = bpy.data.materials.new(nm)
    t = _nt(m)
    g, pz, nz = _geo(t)
    br = _rng(t, _noise(t, g.outputs["Position"], 380.0, 3.0, 0.6), 0.38, 0.62)
    d = _principled(t, **{"Base Color": (0.62, 0.60, 0.54), "Roughness": 1.0})
    tr = t.nodes.new("ShaderNodeBsdfTransparent")
    mx = t.nodes.new("ShaderNodeMixShader")
    _in(t, mx, 0, _mth(t, "SUBTRACT", 1.0, _mth(t, "MULTIPLY", br, 0.92)))
    t.links.new(d.outputs[0], mx.inputs[1])
    t.links.new(tr.outputs[0], mx.inputs[2])
    _out(t, mx.outputs[0])
    return m


def mat_web():
    nm = MP + "cobweb"
    m = bpy.data.materials.get(nm)
    if m:
        return m
    m = bpy.data.materials.new(nm)
    t = _nt(m)
    d = _principled(t, **{"Base Color": (0.30, 0.30, 0.285), "Roughness": 0.6, "Alpha": 0.32})
    _out(t, d.outputs[0])
    return m


def _soft_alpha(t, edge0=1.3, edge1=0.55, wob=0.4):
    u, v = _uv(t)
    g = t.nodes.new("ShaderNodeNewGeometry")
    n = _noise(t, g.outputs["Position"], 14.0, 3.0)
    rr = _mth(t, "SQRT", _mth(t, "ADD", _mth(t, "MULTIPLY", u, u), _mth(t, "MULTIPLY", v, v)))
    return _rng(t, _mth(t, "ADD", rr, _mth(t, "MULTIPLY", _mth(t, "SUBTRACT", n, 0.5), wob)), edge0, edge1)


def _fade(t, shader, alpha):
    tr = t.nodes.new("ShaderNodeBsdfTransparent")
    mx = t.nodes.new("ShaderNodeMixShader")
    _in(t, mx, 0, alpha)
    t.links.new(tr.outputs[0], mx.inputs[1])
    t.links.new(shader, mx.inputs[2])
    return mx.outputs[0]


def mat_wine(key="wine", rough=0.16, col=(0.030, 0.004, 0.007)):
    nm = MP + key
    m = bpy.data.materials.get(nm)
    if m:
        return m
    m = bpy.data.materials.new(nm)
    t = _nt(m)
    g, pz, nz = _geo(t)
    n = _noise(t, g.outputs["Position"], 25.0, 4.0)
    c = _mix(t, _rng(t, n, 0.3, 0.7, 0.0, 0.5), col, (0.012, 0.0, 0.002))
    p = _principled(t, **{"Base Color": c, "Roughness": _mth(t, "ADD", rough, _mth(t, "MULTIPLY", n, 0.2)), "Coat Weight": 0.3, "Coat Roughness": 0.05})
    _out(t, _fade(t, p.outputs[0], _soft_alpha(t)))
    return m


def mat_water():
    nm = MP + "meltwater"
    m = bpy.data.materials.get(nm)
    if m:
        return m
    m = bpy.data.materials.new(nm)
    t = _nt(m)
    p = _principled(t, **{"Base Color": (0.02, 0.025, 0.03), "Roughness": 0.03, "Coat Weight": 0.5})
    _out(t, _fade(t, p.outputs[0], _soft_alpha(t, 1.25, 0.5)))
    return m


def mat_brass_old():
    nm = MP + "brass_old"
    m = bpy.data.materials.get(nm)
    if m:
        return m
    m = bpy.data.materials.new(nm)
    t = _nt(m)
    g, pz, nz = _geo(t)
    pos = g.outputs["Position"]
    n1 = _noise(t, pos, 16.0, 5.0, 0.6)
    n2 = _noise(t, pos, 110.0, 3.0, 0.5)
    c = _mix(t, _mth(t, "MULTIPLY", _rng(t, n1, 0.40, 0.68), 0.85), (0.50, 0.33, 0.115), (0.07, 0.052, 0.025))
    c = _mix(t, _mth(t, "MULTIPLY", _rng(t, n2, 0.58, 0.8), 0.5), c, (0.06, 0.11, 0.08))
    p = _principled(t, **{"Base Color": c, "Metallic": 1.0, "Roughness": _mth(t, "ADD", 0.30, _mth(t, "MULTIPLY", n1, 0.35)),
                          "Normal": _bump(t, n2, 0.15, 0.001)})
    _out(t, p.outputs[0])
    return m


def mat_plain(key, col, rough=0.7, metal=0.0):
    return mats.plain(MP + key, col, rough, metal)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _tube_faces(ng, ns, caps=True):
    F = []
    for j in range(ng - 1):
        for k in range(ns):
            k2 = (k + 1) % ns
            F.append((j * ns + k, j * ns + k2, (j + 1) * ns + k2, (j + 1) * ns + k))
    if caps:
        F.append(tuple(range(ns - 1, -1, -1)))
        F.append(tuple(range((ng - 1) * ns, ng * ns)))
    return F


def _angdiff(a, b):
    return (a - b + math.pi) % TAU - math.pi


def frame_cyl(th, g):
    """Local cask frame at angle th: columns tangential, axial, radial."""
    ct, st = math.cos(th), math.sin(th)
    return np.array([[-st, 0.0, ct], [ct, 0.0, st], [0.0, 1.0, 0.0]])


# ===================================================================================================== casks
def cask(col, name, c, axis, L, rb, rh, rng, nst=None, t=0.022, tide=0.0, hoop_f=(0.455, 0.33, 0.17), hoop_w=0.036, hoop_t=0.0045,
         recess=0.03, head_t=0.02, nheads=5, stove=None, slip=0.005, tiltdeg=0.5, rivet=0.0048, bung=None, cross_bar=False, lap=0.10,
         bung_g=0.0, tone0=None, stain_dir=None):
    """A coopered cask about axis through c (its middle): separate tapered staves with a bilge, heads of boards in the croze,
    riveted lapped iron hoops, a bung.  -> dict(R3, c, Rf, L, objs)."""
    oak, iron = mat_wood(), mats.wrought_iron()
    R3 = rot_axes(axis)
    c = np.asarray(c, float)
    xf = (R3, c)

    def Rf(g):
        return rh + (rb - rh) * (1.0 - (2.0 * np.asarray(g, float) / L) ** 2)

    st, hd, hp = Acc(), Acc(), Acc()
    nst = nst or max(12, int(round(TAU * rb / (0.098 if rb < 0.45 else 0.150))))
    w = rng.uniform(0.75, 1.3, nst)
    edges = np.concatenate([[0.0], np.cumsum(w)]) / w.sum() * TAU + rng.uniform(0, TAU)
    thf = None
    tone0 = rng.uniform(0.15, 0.85) if tone0 is None else tone0
    ths = None if stain_dir is None else math.atan2(np.asarray(stain_dir, float) @ R3[:, 1], np.asarray(stain_dir, float) @ R3[:, 0])
    hit = []
    hole = None
    if stove is not None:
        d = np.asarray(stove, float)
        thf = math.atan2(d @ R3[:, 1], d @ R3[:, 0])
        mids = (edges[:-1] + edges[1:]) / 2
        hit = [i for i in range(nst) if abs(_angdiff(mids[i], thf)) < 0.21 / rb]
        hole = (-0.30 * L, 0.16 * L)

    def stave(a0, a1, g, dr, tone, voff, bend=None, jit=None, stain=0.0):
        ng = len(g)
        angs = np.linspace(a0, a1, 5)
        ro = (Rf(g) + dr)[:, None] * np.ones((1, 5))
        if bend is not None:
            gb, amp = bend
            push = amp * (np.clip(1.0 - np.abs(g - gb) / 0.30, 0.0, 1.0) ** 2)
            ro = ro - push[:, None]
        ri = ro - t
        ring = np.zeros((ng, 10, 3))
        ring[:, :5, 0] = ro * np.cos(angs)
        ring[:, :5, 1] = ro * np.sin(angs)
        ring[:, 5:, 0] = (ri * np.cos(angs))[:, ::-1]
        ring[:, 5:, 1] = (ri * np.sin(angs))[:, ::-1]
        ring[:, :, 2] = g[:, None]
        if jit is not None:
            ring[-1 if jit[0] > 0 else 0, :, 2] += jit[1]
        arc = (angs - a0) * rb * 0.95
        uu = np.broadcast_to((g + L / 2)[:, None], (ng, 10))
        vv = np.broadcast_to(np.concatenate([arc, arc[::-1]])[None, :], (ng, 10)) + voff
        uv = np.stack([uu, vv], -1).reshape(-1, 2)
        bt = (tone, 0.0, stain, tide + rng.normal(0, 0.012) if tide else 0.0)
        st.add(ring.reshape(-1, 3), _tube_faces(ng, 10), uv, bt, xf=xf)

    nr = 25
    gs0 = (L / 2) * np.sin(np.linspace(-1, 1, nr) * math.pi / 2)
    gap = 0.0018
    for i in range(nst):
        a0, a1 = edges[i] + gap / rb * 1.0, edges[i + 1] - gap / rb * 1.0
        dr = rng.normal(0, 0.0009)
        tone, voff = float(np.clip(tone0 + rng.normal(0, 0.17), 0, 1)), rng.uniform(0, 2.0)
        stain = rng.uniform(0, 0.22)
        if ths is not None and abs(_angdiff((a0 + a1) / 2, ths)) < 0.22:
            stain = rng.uniform(0.55, 0.9)
        if i in hit:
            g_hi = rng.uniform(hole[1] - 0.05, hole[1] + 0.07) * 1.0
            g_lo = rng.uniform(hole[0] - 0.07, hole[0] + 0.05) * 1.0
            jt = rng.uniform(-0.04, 0.04, 10)
            jb = rng.uniform(-0.04, 0.04, 10)
            gt = np.linspace(g_hi, L / 2, 14)
            gb_ = np.linspace(-L / 2, g_lo, 14)
            stave(a0, a1, gt, dr, tone, voff, (g_hi, rng.uniform(0.03, 0.09)), (-1, jt), stain)
            stave(a0, a1, gb_, dr, tone, voff, (g_lo, rng.uniform(0.02, 0.07)), (1, jb), stain)
        else:
            stave(a0, a1, gs0, dr, tone, voff, stain=stain)

    # heads: boards cut from a disc, set a hair into the staves (the croze)
    for sg in (-1, 1):
        gh = sg * (L / 2 - recess)
        Rh = float(Rf(gh)) - t + 0.0035
        ph = rng.uniform(-0.25, 0.25)
        cuts = np.sort(rng.uniform(-0.8, 0.8, nheads - 1)) * Rh
        cuts = np.concatenate([[-Rh], cuts, [Rh]])
        rotm = rz(ph)
        for x0, x1 in zip(cuts[:-1], cuts[1:]):
            xs = np.linspace(x0 + 0.0006, x1 - 0.0006, 8)
            ys = np.sqrt(np.maximum(Rh * Rh - xs * xs, 1e-8))
            poly = np.vstack([np.column_stack([xs, -ys]), np.column_stack([xs[::-1], ys[::-1]])])
            dz = rng.normal(0, 0.0009)
            z0, z1 = (gh - head_t + dz, gh + dz) if sg > 0 else (gh + dz, gh + head_t + dz)
            V, F, uv = prism(poly, z0, z1)
            V = V @ rotm.T
            uv = np.column_stack([uv[:, 1], uv[:, 0]])
            hd.add(V, F, uv, (float(np.clip(tone0 + rng.normal(0, 0.15), 0, 1)), 0.0, rng.uniform(0, 0.2), 0.0), xf=xf)
        if cross_bar:
            hw = 0.06
            ell = math.sqrt(max(Rh * Rh - hw * hw, 1e-6)) - 0.004
            poly = np.array([[-ell, -hw], [ell, -hw], [ell, hw], [-ell, hw]])
            z0, z1 = (gh, gh + 0.042) if sg > 0 else (gh - 0.042, gh)
            V, F, uv = prism(poly, z0, z1)
            V = V @ rz(ph + rng.normal(0, 0.03)).T
            hd.add(V, F, np.column_stack([uv[:, 0], uv[:, 1]]), (rng.random(), 0.0, 0.0, 0.0), xf=xf)

    # hoops (riveted, lapped, a little slipped, a little out of round)
    cm = 0.0011
    for f in hoop_f:
        for sg in (-1, 1):
            g = sg * f * L
            slipped = rng.random() < 0.55
            if slipped:
                g += rng.normal(0, slip) * (1 if f < 0.4 else 0.5)
            hwid = hoop_w * rng.uniform(0.92, 1.1)
            g0, g1 = g - hwid / 2, g + hwid / 2
            if abs(g1) > L / 2 - 0.006:
                g0, g1 = (g0 - (abs(g1) - (L / 2 - 0.006)) * np.sign(g1), L / 2 - 0.006) if g1 > 0 else (-L / 2 + 0.006, g1 + (-L / 2 + 0.006 - g0))
            gm = (g0 + g1) / 2
            ro = lambda gg: float(Rf(gg)) + hoop_t
            ri = lambda gg: float(Rf(gg)) - 0.0004
            prof = [(ro(g0), g0 + cm), (ro(gm), gm), (ro(g1), g1 - cm), (ro(g1) - cm, g1), (ri(g1), g1), (ri(g0), g0), (ro(g0) - cm, g0)]
            e1, p1, e2, p2 = rng.uniform(0.0004, 0.0011), rng.uniform(0, TAU), rng.uniform(0.0002, 0.0007), rng.uniform(0, TAU)
            modf = lambda th, z, e1=e1, p1=p1, e2=e2, p2=p2: 1.0 + e1 * np.cos(th - p1) + e2 * np.cos(3 * th - p2)
            arc = (0.0, TAU)
            if stove is not None and hole[0] - 0.06 < gm < hole[1] + 0.06:
                arc = (thf + 0.95 * 0.24 / rb * 1.6, thf + TAU - 0.95 * 0.24 / rb * 1.6)
            V, F, uv = lathe(prof, seg=96, a0=arc[0], a1=arc[1], mod=modf, loop=True)
            if slipped and rng.random() < 0.7:
                tl = math.radians(rng.uniform(-tiltdeg, tiltdeg) * 1.6)
                V = (V - np.array([0, 0, gm])) @ rx(tl).T @ ry(math.radians(rng.uniform(-tiltdeg, tiltdeg))).T + np.array([0, 0, gm])
            hp.add(V, F, uv, (0, 0, 0, 0), xf=xf)
            ar = rng.uniform(0, TAU)
            if arc[1] - arc[0] < TAU - 1e-6:
                ar = thf + math.pi
            sp = lap / (2 * ro(gm))
            lp = [(ro(g0 + 0.003) + 0.0042, g0 + 0.003), (ro(g1 - 0.003) + 0.0042, g1 - 0.003), (ro(g1 - 0.003), g1 - 0.003), (ro(g0 + 0.003), g0 + 0.003)]
            V, F, uv = lathe(lp, seg=10, a0=ar - sp, a1=ar + sp, loop=True)
            hp.add(V, F, uv, (0, 0, 0, 0), xf=xf)
            for da in (-0.55, 0.0, 0.55):
                for gg in (g0 + hwid * 0.28, g1 - hwid * 0.28):
                    th = ar + da * sp
                    Fm = frame_cyl(th, gg)
                    p = np.array([ro(gg) * math.cos(th), ro(gg) * math.sin(th), gg]) + Fm[:, 2] * 0.0042
                    rv = [(rivet, 0.0), (rivet * 1.03, 0.0013), (rivet * 0.82, 0.0027), (rivet * 0.45, 0.0038), (0.0, 0.0042)]
                    V, F, uv = lathe(rv, seg=10)
                    hp.add(V @ Fm.T + p, F, uv, (0, 0, 0, 0), xf=xf)

    # bung
    objs = []
    if bung is not None:
        d = np.asarray(bung, float)
        th = math.atan2(d @ R3[:, 1], d @ R3[:, 0])
        Fm = frame_cyl(th, bung_g)
        p = np.array([float(Rf(bung_g)) * math.cos(th), float(Rf(bung_g)) * math.sin(th), bung_g])
        pr = [(0.021, -0.03), (0.026, -0.012), (0.0335, 0.002), (0.0345, 0.0075), (0.032, 0.0105), (0.019, 0.0118), (0.0, 0.0118)]
        V, F, uv = lathe(pr, seg=48, mod=lambda a, z: 1 + 0.02 * np.sin(5 * a + 1.3))
        hd.add(V @ Fm.T + p - Fm[:, 2] * 0.002, F, uv, (rng.random(), 0.0, 0.5, 0.0), xf=xf)
        rg = [(0.0345, -0.002), (0.0345, 0.0004), (0.0455, 0.001), (0.0455, -0.002)]
        # worn ring of the bung hole, a darker band round it
        V, F, uv = lathe([(0.039, 0.0), (0.0425, 0.0013), (0.046, 0.0006), (0.0485, -0.001)], seg=48)
        hd.add(V @ Fm.T + p - Fm[:, 2] * 0.0004, F, uv, (rng.random(), 0.0, 0.75, 0.0), xf=xf)

    o1 = st.finish(col, name + "_Staves", oak, sharp=35.0, bevel=0.0012, damp=True)
    o2 = hd.finish(col, name + "_Heads", oak, sharp=35.0, bevel=0.0010, damp=True)
    o3 = hp.finish(col, name + "_Hoops", iron, sharp=40.0, bevel=0.0)
    return dict(R3=R3, c=c, Rf=Rf, L=L, objs=[o for o in (o1, o2, o3) if o], thf=thf, xf=xf)


def cask_surface(info, th, g, off=0.0006):
    """World point and outward normal on a cask surface at angle th (local) and axial g."""
    R3, c, Rf = info["R3"], info["c"], info["Rf"]
    r = float(Rf(g)) + off
    p = R3 @ np.array([r * math.cos(th), r * math.sin(th), g]) + c
    n = R3 @ np.array([math.cos(th), math.sin(th), 0.0])
    return p, n


def th_from_dir(info, d):
    R3 = info["R3"]
    d = np.asarray(d, float)
    return math.atan2(d @ R3[:, 1], d @ R3[:, 0])


# a few chalk glyphs: strokes as (x, y) polylines in a 1 x 1 box
GLYPHS = {
    "I": [[(0.5, 0.0), (0.5, 1.0)]],
    "V": [[(0.1, 1.0), (0.5, 0.0), (0.9, 1.0)]],
    "X": [[(0.1, 1.0), (0.9, 0.0)], [(0.9, 1.0), (0.1, 0.0)]],
    "L": [[(0.2, 1.0), (0.2, 0.0), (0.85, 0.0)]],
    "C": [[(0.85, 0.88), (0.5, 1.0), (0.18, 0.78), (0.15, 0.3), (0.5, 0.02), (0.85, 0.15)]],
    "/": [[(0.1, 0.0), (0.9, 1.0)]],
    "T": [[(0.1, 1.0), (0.9, 1.0)], [(0.5, 1.0), (0.5, 0.0)]],
    "N": [[(0.15, 0.0), (0.15, 1.0), (0.85, 0.0), (0.85, 1.0)]],
    "O": [[(0.5, 1.0), (0.15, 0.78), (0.1, 0.25), (0.5, 0.0), (0.88, 0.25), (0.85, 0.78), (0.5, 1.0)]],
    "A": [[(0.1, 0.0), (0.5, 1.0), (0.9, 0.0)], [(0.28, 0.4), (0.72, 0.4)]],
    "4": [[(0.7, 0.0), (0.7, 1.0), (0.1, 0.3), (0.95, 0.3)]],
}


def chalk(acc, info, text, th, g, height, rng, slope=0.0, spacing=1.0):
    """Chalk writing that follows the cask surface: text centred at (th, g), glyph height `height` m."""
    R3, c, Rf = info["R3"], info["c"], info["Rf"]
    gw = height * 0.62
    xtot = len(text) * gw * spacing
    x0 = -xtot / 2
    ca, sa = math.cos(slope), math.sin(slope)
    for ci, chx in enumerate(text):
        for stroke in GLYPHS.get(chx, []):
            pts = []
            for (px, py) in stroke:
                lx = x0 + (ci + 0.0) * gw * spacing + (px - 0.5) * gw * 0.9 + rng.normal(0, height * 0.02)
                ly = (py - 0.5) * height + rng.normal(0, height * 0.02)
                pts.append((lx * ca - ly * sa, lx * sa + ly * ca))
            # densify
            dense = []
            for a, b in zip(pts[:-1], pts[1:]):
                for k in range(4):
                    f = k / 4
                    dense.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f))
            dense.append(pts[-1])
            dense = np.array(dense)
            tg = np.gradient(dense, axis=0)
            tg /= np.linalg.norm(tg, axis=1)[:, None] + 1e-9
            nrm = np.column_stack([-tg[:, 1], tg[:, 0]])
            wd = height * rng.uniform(0.045, 0.065)
            wv = wd * (0.7 + 0.5 * np.sin(np.linspace(0, math.pi, len(dense))) ** 0.5)
            left = dense + nrm * wv[:, None]
            right = dense - nrm * wv[:, None]
            Vs = []
            for P in (left, right):
                for (lx, ly) in P:
                    gg = g + ly
                    rr = float(Rf(gg)) + 0.0006
                    thh = th + lx / rr
                    Vs.append(R3 @ np.array([rr * math.cos(thh), rr * math.sin(thh), gg]) + c)
            n = len(dense)
            F = [(k, k + 1, n + k + 1, n + k) for k in range(n - 1)]
            acc.add(np.array(Vs), F, None, (0, 0, 0, 0))


def blob(acc, cx, cy, rx, ry, rng, z=0.0009, wob=0.25, rot=0.0, n=40, bt=(0, 0, 0, 0)):
    """A flat irregular stain / puddle lying on the flags (just above their tops)."""
    poly = disc_poly(cx, cy, rx, ry, rng, n, wob, rot)
    V = np.vstack([[cx, cy, z], np.column_stack([poly, np.full(len(poly), z)])])
    F = [(0, 1 + (i + 1) % len(poly), 1 + i) for i in range(len(poly))]
    uv = np.vstack([[0.0, 0.0], np.column_stack([(poly[:, 0] - cx) / rx, (poly[:, 1] - cy) / ry])])
    acc.add(V, F, uv, bt)


def make_tap(acc, origin, d, rng, scale=1.0, open_=0.35):
    """Brass cask tap: flange, body, bent spout, key and lever. d = outward direction (horizontal). Spout turns down."""
    d = np.asarray(d, float)
    d /= np.linalg.norm(d)
    ey = np.array([0.0, 0.0, 1.0])
    ex = np.cross(ey, d)
    ex /= np.linalg.norm(ex)
    ey = np.cross(d, ex)
    Fm = np.stack([ex, ey, d], 1)
    s = scale
    xf = (Fm, np.asarray(origin, float))
    V, F, uv = lathe([(0.0, 0.0), (0.046 * s, 0.0), (0.048 * s, 0.003 * s), (0.046 * s, 0.0065 * s), (0.034 * s, 0.0075 * s), (0.024 * s, 0.012 * s),
                      (0.0215 * s, 0.03 * s), (0.0245 * s, 0.034 * s), (0.0245 * s, 0.042 * s), (0.0215 * s, 0.046 * s), (0.0205 * s, 0.1 * s),
                      (0.017 * s, 0.103 * s), (0.0, 0.103 * s)], seg=40)
    acc.add(V, F, None, (0, 0, 0, 0), xf=xf)
    for k in range(4):
        a = k * math.pi / 2 + 0.4
        V, F, uv = lathe([(0.0045 * s, 0.0), (0.0048 * s, 0.001 * s), (0.0035 * s, 0.0021 * s), (0.0, 0.0026 * s)], seg=8)
        acc.add(V + np.array([0.036 * s * math.cos(a), 0.036 * s * math.sin(a), 0.0072 * s]), F, uv, (0, 0, 0, 0), xf=xf)
    rho, Lb = 0.032 * s, 0.1 * s
    ph = np.linspace(0, math.pi / 2, 10)
    path = [(0.0, -rho + rho * math.cos(a), Lb + rho * math.sin(a)) for a in ph] + [(0.0, -rho, Lb + rho - k * 0.012 * s) for k in range(1, 6)]
    rad = np.linspace(0.0125 * s, 0.0105 * s, len(path))
    V, F, uv = sweep(path, rad, 16)
    acc.add(V, F, uv, (0, 0, 0, 0), xf=xf)
    # key: stem up through the body, lever across the top
    V, F, uv = lathe([(0.0095 * s, 0.0), (0.0095 * s, 0.026 * s), (0.0065 * s, 0.030 * s), (0.0065 * s, 0.040 * s), (0.0, 0.0415 * s)], seg=16)
    acc.add(V @ rx(-math.pi / 2).T + np.array([0.0, 0.0215 * s, 0.062 * s]), F, uv, (0, 0, 0, 0), xf=xf)
    Vb, Fb = rbox(0.052 * s, 0.0075 * s, 0.012 * s, 0.0035 * s, 2, 1)
    Vb = Vb @ ry(open_).T + np.array([0.0, 0.0215 * s + 0.0415 * s - 0.004, 0.062 * s])
    acc.add(Vb, Fb, None, (0, 0, 0, 0), xf=xf)
    Vb, Fb = rbox(0.0125 * s, 0.0075 * s, 0.0125 * s, 0.003 * s, 2, 1)
    acc.add(Vb @ ry(open_).T + np.array([0.0, 0.0215 * s + 0.0415 * s - 0.004, 0.062 * s]) + (np.array([0.0525 * s, 0, 0]) @ ry(open_).T), Fb, None, (0, 0, 0, 0), xf=xf)
    return np.asarray(origin, float) + Fm @ np.array(path[-1])


def thread(acc, pts, r=0.0010):
    V, F, uv = sweep(np.asarray(pts, float), r, 3, caps=False)
    acc.add(V, F, uv, (0, 0, 0, 0))


def web(acc, apex, e1, e2, size, rng, rings=5, sagk=0.12):
    """A cobweb spun in a corner: radial threads from apex across the plane of e1, e2 and sagging spiral rings."""
    apex = np.asarray(apex, float)
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    nrad = int(rng.integers(6, 9))
    fs = np.sort(np.concatenate([[0.0, 1.0], rng.uniform(0.1, 0.9, nrad - 2)]))
    dirs = [(e1 * (1 - f) + e2 * f) for f in fs]
    dirs = [d / np.linalg.norm(d) for d in dirs]
    reach = [size * rng.uniform(0.78, 1.1) for _ in dirs]
    down = np.array([0.0, 0.0, -1.0])
    for d, rc in zip(dirs, reach):
        pts = [apex + d * rc * k / 6 + down * (0.04 * rc * math.sin(math.pi * k / 6)) for k in range(7)]
        thread(acc, pts, 0.0007)
    for k in range(1, rings + 1):
        for a in range(len(dirs) - 1):
            if rng.random() < 0.12:
                continue
            ra = reach[a] * k / (rings + 0.5) * rng.uniform(0.94, 1.04)
            rb_ = reach[a + 1] * k / (rings + 0.5) * rng.uniform(0.94, 1.04)
            pa, pb = apex + dirs[a] * ra, apex + dirs[a + 1] * rb_
            seglen = np.linalg.norm(pb - pa)
            pts = []
            for q in range(6):
                f = q / 5
                p = pa + (pb - pa) * f
                p = p - (p - apex) * (sagk * math.sin(math.pi * f) * 0.5) + down * (sagk * 0.45 * seglen * math.sin(math.pi * f))
                pts.append(p)
            thread(acc, pts, 0.0006)


def web_anchor(acc, apex, anchors, rng, rings=3):
    """A web hung from one apex point to a row of anchor points, with sagging cross threads."""
    apex = np.asarray(apex, float)
    A = [np.asarray(a, float) for a in anchors]
    down = np.array([0.0, 0.0, -1.0])
    for a in A:
        pts = [apex + (a - apex) * k / 6 + down * (0.03 * math.sin(math.pi * k / 6)) for k in range(7)]
        thread(acc, pts, 0.0007)
    for r_ in range(1, rings + 1):
        f = r_ / (rings + 0.6)
        for i in range(len(A) - 1):
            if rng.random() < 0.15:
                continue
            pa, pb = apex + (A[i] - apex) * f, apex + (A[i + 1] - apex) * f
            ln = np.linalg.norm(pb - pa)
            pts = [pa + (pb - pa) * q / 5 + down * (0.14 * ln * math.sin(math.pi * q / 5)) for q in range(6)]
            thread(acc, pts, 0.0006)


def festoon(acc, p0, p1, rng, sag=0.05, r=0.0009, n=7):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    pts = [p0 + (p1 - p0) * (k / (n - 1)) + np.array([0, 0, -sag * math.sin(math.pi * k / (n - 1))]) + rng.normal(0, 0.003, 3) * (0 < k < n - 1) for k in range(n)]
    thread(acc, pts, r)


# ===================================================================================================== bottles
KINDS = {
    # rb, body top, shoulder top, neck r, height, shoulder style, punt
    "bordeaux": (0.0375, 0.185, 0.225, 0.0155, 0.295, "round", 0.018),
    "burgundy": (0.0385, 0.160, 0.226, 0.0158, 0.300, "slope", 0.020),
    "hock": (0.0345, 0.160, 0.256, 0.0145, 0.330, "slope", 0.012),
    "port": (0.0365, 0.172, 0.215, 0.0165, 0.268, "round", 0.016),
    "squat": (0.0460, 0.118, 0.152, 0.0155, 0.225, "round", 0.014),
}
GLASS_TINTS = [(0.075, 0.250, 0.095), (0.050, 0.180, 0.070), (0.085, 0.140, 0.050), (0.030, 0.085, 0.040), (0.32, 0.14, 0.032),
               (0.14, 0.065, 0.020), (0.020, 0.035, 0.020), (0.40, 0.60, 0.48), (0.10, 0.20, 0.17)]
GLASS_P = np.array([0.22, 0.16, 0.12, 0.14, 0.08, 0.07, 0.08, 0.04, 0.09])
WAX = [(0.07, 0.006, 0.005), (0.008, 0.008, 0.008), (0.015, 0.035, 0.012), (0.075, 0.048, 0.012), (0.05, 0.012, 0.005)]


def bottle_profile(rng, kind, scale=1.0):
    rb, hb, hs, rn, h, style, punt = KINDS[kind]
    k = rng.uniform(0.95, 1.05) * scale
    kz = k * rng.uniform(0.96, 1.05)
    rb, rn, hb, hs, h, punt = rb * k, rn * (0.5 + 0.5 * k), hb * kz, hs * kz, h * kz, punt * kz
    w = rng.uniform(0.0027, 0.0034)
    base = 0.011
    out = [(0.0, punt), (0.3 * rb, punt * 0.9), (0.55 * rb, punt * 0.5 + 0.0015), (0.72 * rb, 0.0048), (rb - 0.0065, 0.0013), (rb - 0.0025, 0.0030),
           (rb - 0.0005, 0.0075), (rb, 0.016), (rb * 1.003, hb * 0.5), (rb, hb)]
    for q in (0.1, 0.22, 0.36, 0.5, 0.64, 0.78, 0.9):
        if style == "round":
            out.append((rn + (rb - rn) * math.cos(q * math.pi / 2) ** 0.9, hb + (hs - hb) * math.sin(q * math.pi / 2)))
        else:
            out.append((rn + (rb - rn) * (1 - q) ** 1.5, hb + (hs - hb) * q))
    out += [(rn, hs), (rn * 0.975, h - 0.03), (rn + 0.0042, h - 0.027), (rn + 0.0048, h - 0.021), (rn + 0.0048, h - 0.0085), (rn + 0.0032, h - 0.0028), (rn - 0.0008, h)]
    out = np.array(out)
    inn = []
    for i, (r, z) in enumerate(out):
        if i < 7:
            inn.append((max(r - w, 0.0) if r > 0.001 else 0.0, z + base if i else punt + base))
        else:
            inn.append((max(r - w, 0.001), z))
    inn[0] = (0.0, punt + base)
    inn[-1] = (rn - 0.0034, h - 0.0004)
    return out, np.array(inn), dict(rb=rb, rn=rn, h=h, hb=hb, hs=hs, w=w)


def bottle_mesh(rng, kind, seg=28):
    out, inn, info = bottle_profile(rng, kind)
    prof = list(map(tuple, out)) + list(map(tuple, inn[::-1]))
    a, b, ph = rng.uniform(0.002, 0.006), rng.uniform(0.001, 0.003), rng.uniform(0, TAU)
    V, F, uv = lathe(prof, seg=seg, loop=True, mod=lambda th, z: 1.0 + a * np.cos(th - ph) + b * np.cos(2 * th + ph))
    return V, F, uv, info


def bottle(accs, p, R3, rng, kind, dust=0.5, label_p=0.3, seg=28, cork_p=0.82, rest=None):
    """One bottle (glass shell with punt, cork, wax or foil, maybe a label) at world base point p with frame R3 (z = neck)."""
    V, F, uv, info = bottle_mesh(rng, kind, seg)
    if rest is not None:
        p = np.array([p[0], p[1], rest + info["rb"] + 0.0005])
    tint = GLASS_TINTS[int(rng.choice(len(GLASS_TINTS), p=GLASS_P / GLASS_P.sum()))]
    tint = tuple(np.clip(np.array(tint) * rng.uniform(0.8, 1.2, 3), 0.002, 0.7))
    xf = (R3, np.asarray(p, float))
    accs["glass"].add(V, F, uv, tint + (float(np.clip(dust + rng.normal(0, 0.12), 0.0, 1.0)),), xf=xf)
    h, rn, w = info["h"], info["rn"], info["w"]
    q = rng.random()
    cz = rng.uniform(-0.004, 0.012)
    rc = rn - w + 0.0004
    if q < cork_p:
        pr = [(0.0, h - 0.022), (rc, h - 0.022), (rc * 1.01, h + cz - 0.0015), (rc - 0.0012, h + cz), (0.0, h + cz + 0.0008)]
        V, F, uv = lathe(pr, seg=24, mod=lambda th, z: 1.0 + 0.04 * np.sin(4 * th + 0.7))
        accs["cork"].add(V, F, uv, (0.5, 0, 0.5, 0), xf=xf)
        if rng.random() < 0.55:
            col = WAX[int(rng.integers(len(WAX)))]
            dz = rng.uniform(0.006, 0.022)
            pr = [(rn + 0.0098, h - 0.0215 - dz), (rn + 0.0072, h - 0.026), (rn + 0.0068, h - 0.012), (rn + 0.0062, h - 0.004), (rn + 0.004, h + max(cz, 0) + 0.0016),
                  (rn * 0.5, h + max(cz, 0) + 0.0034), (0.0, h + max(cz, 0) + 0.0036)]
            seg_w = 30
            V, F, uv = lathe(pr, seg=seg_w, mod=lambda th, z: 1.0)
            kk, ph = rng.integers(2, 5), rng.uniform(0, TAU)
            V[:seg_w, 2] -= np.maximum(0.0, np.sin(kk * np.arange(seg_w) * TAU / seg_w + ph)) ** 2 * rng.uniform(0.004, 0.02)
            accs["wax"].add(V, F, uv, col + (0.0,), xf=xf)
    elif q < cork_p + 0.1:
        col = (0.07, 0.052, 0.016)
        pr = [(rn + 0.0075, h - 0.040), (rn + 0.0068, h - 0.026), (rn + 0.0062, h - 0.004), (rn + 0.004, h + 0.0016), (0.0, h + 0.0025)]
        V, F, uv = lathe(pr, seg=30, mod=lambda th, z: 1.0 + 0.016 * np.sin(3 * th + 1.0))
        accs["wax"].add(V, F, uv, col + (0.0,), xf=xf)
    if rng.random() < label_p:
        z0, z1 = info["hb"] * rng.uniform(0.2, 0.34), info["hb"] * rng.uniform(0.7, 0.9)
        half = min(0.034, info["rb"] * 0.85) / info["rb"] * rng.uniform(0.8, 1.0)
        nc = 9
        ph = np.linspace(-half, half, nc) + rng.uniform(-math.pi, math.pi)
        zt = np.full(nc, z1)
        if rng.random() < 0.4:
            zt = z1 - (z1 - z0) * np.clip(np.cumsum(rng.normal(0.08, 0.14, nc)), 0.0, 0.8)
        rr = info["rb"] + 0.0006
        top = np.column_stack([rr * np.cos(ph), rr * np.sin(ph), zt])
        bot = np.column_stack([rr * np.cos(ph), rr * np.sin(ph), np.full(nc, z0)])
        Fl = [(k, k + 1, nc + k + 1, nc + k) for k in range(nc - 1)]
        pcol = [(0.62, 0.55, 0.40), (0.50, 0.40, 0.26), (0.58, 0.56, 0.47), (0.36, 0.28, 0.17)][int(rng.integers(4))]
        accs["label"].add(np.vstack([bot, top]), Fl, None, pcol + (0.0,), xf=xf)


def _interp_r(prof, zc):
    sub = prof[8:]
    return float(np.interp(zc, sub[:, 1], sub[:, 0]))


def bottle_piece(acc, kind, rng, upper, p, R3, seg=20):
    """A broken bottle half: the base (upper False) or the shoulder and neck (upper True), ragged edge."""
    out, inn, info = bottle_profile(rng, kind)
    zc = rng.uniform(0.12, 0.17) if upper else rng.uniform(0.07, 0.12)
    ro, ri = _interp_r(out, zc), max(_interp_r(inn, zc), 0.001)
    ko = [(r, z) for (r, z) in out if (z >= zc if upper else z <= zc)]
    ki = [(r, z) for (r, z) in inn if (z >= zc if upper else z <= zc)]
    if upper:
        ko, ki = [(ro, zc)] + ko, [(ri, zc)] + ki
    else:
        ko, ki = ko + [(ro, zc)], ki + [(ri, zc)]
    prof = ko + ki[::-1]
    V, F, uv = lathe(prof, seg=seg, loop=True)
    m = np.abs(V[:, 2] - zc) < 1e-7
    th = np.arctan2(V[m, 1], V[m, 0])
    V[m, 2] += 0.012 * (np.sin(5 * th + rng.uniform(0, TAU)) + 0.6 * np.sin(11 * th + rng.uniform(0, TAU)))
    tint = GLASS_TINTS[int(rng.choice(len(GLASS_TINTS), p=GLASS_P / GLASS_P.sum()))]
    acc.add(V, F, uv, tint + (0.3,), xf=(R3, np.asarray(p, float)))
    return info


# ===================================================================================================== generic parts
def plate(acc, poly, origin, ex, ey, thick, bt=(0, 0, 0, 0)):
    """Polygon (x', y') ccw extruded thick, centred on its plane; x' along ex, y' along ey."""
    ex, ey = np.asarray(ex, float), np.asarray(ey, float)
    V, F, uv = prism(poly, -thick / 2, thick / 2)
    ez = np.cross(ex, ey)
    W = np.asarray(origin, float) + V[:, 0:1] * ex + V[:, 1:2] * ey + V[:, 2:3] * ez
    acc.add(W, F, uv, bt)


def fpath(acc, pts, w, t, nrm, bt=(0, 0, 0, 0), wob=0.0006, seed=0, caps=True, uvs=1.0):
    """Flat (rectangular) bar along a polyline: width w in the plane, thickness t along nrm; forged, slightly wobbling."""
    P = np.asarray(pts, float)
    n = len(P)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    N = np.asarray(nrm, float)
    N /= np.linalg.norm(N)
    ring = np.array([[0.5, -0.5], [0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5]])
    V = []
    for i in range(n):
        B = np.cross(N, T[i])
        B /= np.linalg.norm(B)
        N2 = np.cross(T[i], B)
        wi = w[i] if hasattr(w, "__len__") else w
        for a, b in ring:
            V.append(P[i] + B * a * wi + N2 * b * t)
    V = np.array(V)
    if wob:
        nz = np.column_stack([fnoise(V, seed + k, 2, 7.0) for k in range(3)])
        V = V + nz * wob
    F = _tube_faces(n, 4, caps)
    L = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) * uvs
    uv = np.column_stack([np.repeat(L, 4), np.tile([0.0, 0.05, 0.1, 0.15], n)])
    acc.add(V, F, uv, bt)


def straight(p0, p1, n=None):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = n or max(3, int(np.linalg.norm(p1 - p0) / 0.12) + 1)
    return [p0 + (p1 - p0) * k / (n - 1) for k in range(n)]


def cradle_block(acc, cx, cy, side, Rs, zc, half_w, thick, zbase, bt):
    s = np.linspace(half_w, -half_w, 25)
    top = zc - np.sqrt(np.maximum(Rs * Rs - s * s, 1e-6))
    poly = np.vstack([[[-half_w, zbase], [half_w, zbase]], np.column_stack([s, top])])
    plate(acc, poly, (cx, cy, 0.0), (side[0], side[1], 0.0), (0, 0, 1), thick, bt)


def teardrop(rr=0.0042, h=0.016, seg=14):
    pr = [(0.0, 0.0), (rr * 0.55, 0.0015), (rr, h * 0.35), (rr * 0.85, h * 0.62), (rr * 0.38, h * 0.88), (0.0, h)]
    return lathe(pr, seg=seg)


G = {}


def _reset():
    G.clear()
    G["web"] = Acc()
    G["wine"] = Acc()
    G["chalk"] = Acc()
    G["brass"] = Acc()
    G["tin"] = Acc()


# ===================================================================================================== the two tuns
def tun(col, name, xc, yc, rng):
    oak = mat_wood()
    L, rb, rh = 1.95 * rng.uniform(0.985, 1.015), 0.67 * rng.uniform(0.99, 1.01), 0.50 * rng.uniform(0.99, 1.01)
    zc = 0.84
    info = cask(col, name, (xc, yc, zc), (0, 1, 0), L, rb, rh, rng, nst=int(rng.integers(30, 34)), t=0.045, hoop_f=(0.465, 0.37, 0.2, 0.065), hoop_w=0.07,
                hoop_t=0.0085, recess=0.05, head_t=0.04, nheads=7, slip=0.014, tiltdeg=0.9, rivet=0.008, bung=(0, 0.0, 1.0), cross_bar=True, lap=0.18)
    # cradle: two sleepers along the tun, two saddles cut to its curve, ties and wedges
    cr = Acc()
    ys = (yc - 0.55, yc + 0.55)
    for yy in ys:
        gs_ = yy - yc
        Rs = float(info["Rf"](gs_)) + 0.0015
        cradle_block(cr, xc, yy, (1, 0, 0), Rs, zc, 0.53, 0.20, 0.118, (rng.random(), 0.0, 0.0, 0.0))
    for k, (dx, dy, ln) in enumerate(((0.40, 0, 0.98), (-0.40, 0, 0.98))):
        timber.joinery(col, f"{name}_Runner{k}", [((xc + dx, yc - ln, 0.06), (xc + dx, yc + ln, 0.06), 0.16, 0.13)], seed=int(rng.integers(1, 999)))
    for k, yy in enumerate((yc - 0.86, yc + 0.86)):
        timber.joinery(col, f"{name}_Tie{k}", [((xc - 0.62, yy, 0.05), (xc + 0.62, yy, 0.05), 0.14, 0.10)], seed=int(rng.integers(1, 999)))
    cr.finish(col, name + "_Cradle", oak, sharp=35.0, bevel=0.003, damp=True)
    # head (south): tap, drip, nail, cup on a chain
    yh = yc - L / 2 + 0.05
    tz = zc - 0.27 * rng.uniform(0.95, 1.05)
    tip = make_tap(G["brass"], (xc + rng.uniform(-0.02, 0.02), yh, tz), (0, -1, 0), rng, 1.25, open_=0.4)
    w = G["wine"]
    # rivulets down the head, a drop on the spout, a puddle and a rivulet on the flags
    for rv in range(3):
        kk = 11
        zlen = rng.uniform(0.10, 0.36) if rv else 0.42
        zz = np.linspace(tz - 0.02, tz - 0.02 - zlen, kk)
        wd = rng.uniform(0.0015, 0.0028) + 0.0025 * (0.5 + 0.5 * fnoise(np.column_stack([zz * 13, zz * 0 + rv, zz * 0]), 3 + rv)) + 0.003 * smoothstep((tz - zz) / 0.35)
        cx_ = xc + rng.uniform(-0.022, 0.022) + 0.012 * np.sin(zz * 17 + rng.uniform(0, 6)) + np.cumsum(rng.normal(0, 0.0015, kk))
        Vs = np.concatenate([np.column_stack([cx_ - wd, np.full(kk, yh - 0.0012), zz]), np.column_stack([cx_ + wd, np.full(kk, yh - 0.0012), zz])])
        w.add(Vs, [(k, kk + k, kk + k + 1, k + 1) for k in range(kk - 1)],
              np.concatenate([np.column_stack([np.full(kk, -0.9), np.zeros(kk)]), np.column_stack([np.full(kk, 0.9), np.zeros(kk)])]), (0, 0, 0, 0))
    V, F, uv = teardrop(0.0042, 0.017)
    w.add(V @ rx(math.pi).T + np.array([tip[0], tip[1], tip[2] - 0.006]), F, uv, (0, 0, 0, 0))
    blob(w, tip[0], tip[1] - 0.04, 0.17, 0.12, rng, wob=0.3, rot=rng.uniform(0, 3))
    blob(w, tip[0] + 0.1, tip[1] - 0.30, 0.16, 0.055, rng, wob=0.35, rot=1.45)
    # nail + chain + tin cup
    nx, nz = xc + 0.20, zc - 0.11
    V, F, uv = lathe([(0.0, 0.0), (0.0042, 0.0), (0.0046, 0.0025), (0.0022, 0.0034), (0.0022, 0.05), (0.0, 0.052)], seg=10)
    iron = Acc()
    iron.add(V, F, uv, (0, 0, 0, 0), xf=(rot_axes((0, 1, 0)), np.array([nx, yh - 0.012, nz])))
    cup_rim = np.array([nx + 0.03, yh - 0.095, zc - 0.43])
    ctop = cup_rim + np.array([0.01, 0.0, 0.056])
    G.setdefault("cups", []).append((cup_rim, rng.uniform(0, TAU)))
    metal.chain(col, name + "_CupChain", (nx, yh - 0.012, nz), tuple(ctop), link=0.026, wire=0.0034, sag=0.012, seed=int(rng.integers(1, 99)))
    iron.finish(col, name + "_Nail", mats.wrought_iron(), sharp=40.0)
    return info


def cup(acc, rim_c, rng, h=0.078):
    """Tin cup standing with its rim at rim_c (centre); handle and seam; dented."""
    pr = [(0.0, 0.0), (0.0285, 0.0), (0.0312, 0.0035), (0.0362, h - 0.006), (0.0382, h - 0.0035), (0.0390, h), (0.0378, h + 0.0017), (0.0360, h), (0.0348, h - 0.004),
          (0.0300, 0.0045), (0.0, 0.0042)]
    ph = rng.uniform(0, TAU)
    V, F, uv = lathe(pr, seg=48, loop=True, mod=lambda th, z: 1.0 + 0.012 * np.sin(3 * th + ph) * (z / h) + 0.006 * np.sin(5 * th + 2 * ph))
    base = np.array(rim_c) - np.array([0, 0, h])
    acc.add(V + base, F, uv, (0, 0, 0, 0))
    hp = [(0.0372, 0, h - 0.004), (0.050, 0, h - 0.008), (0.060, 0, h - 0.030), (0.052, 0, h - 0.055), (0.0332, 0, h - 0.060)]
    pts = np.array(hp)
    t = np.linspace(0, 1, 12)
    # smooth through the handle points
    sm = []
    for i in range(len(pts) - 1):
        for f in np.linspace(0, 1, 5, endpoint=False):
            sm.append(pts[i] + (pts[i + 1] - pts[i]) * f)
    sm.append(pts[-1])
    sm = np.array(sm)
    for _ in range(2):
        sm[1:-1] = 0.25 * sm[:-2] + 0.5 * sm[1:-1] + 0.25 * sm[2:]
    V, F, uv = sweep(sm + base, 0.0036, 8)
    acc.add(V, F, uv, (0, 0, 0, 0))


def tuns(col, spec):
    rng = np.random.default_rng(71)
    pos = [(7.85, 4.10), (11.45, 4.10)]
    for i, (x, y) in enumerate(pos):
        tun(col, f"{PRE}Tun{i + 1}", x, y, np.random.default_rng(710 + i))
    tin = G["tin"]
    for (rim, ph) in G.get("cups", []):
        cup(tin, rim, np.random.default_rng(int(ph * 1000)))


# ===================================================================================================== barrels
def barrels(col, spec):
    B = spec.BARRELS
    wc = G["chalk"]
    rows = [
        # x, y, base z (or 'on': index), L, rb, rh, extra
        dict(x=1.20, y=4.50, L=1.00, rb=0.375, rh=0.310, stove=None, text="XIV"),
        dict(x=1.19, y=4.51, on=0, L=0.84, rb=0.335, rh=0.275, text="IIII/"),
        dict(x=2.05, y=4.50, L=0.94, rb=0.360, rh=0.300, tap=True, text="C"),
        dict(x=2.86, y=4.52, L=0.90, rb=0.350, rh=0.290, stove=(0.1, -1.0, 0.0), text=None),
        dict(x=3.70, y=4.50, L=0.96, rb=0.365, rh=0.300, text="LV"),
        dict(x=3.72, y=4.51, on=4, L=0.56, rb=0.240, rh=0.200, text="T"),
        dict(x=4.68, y=4.45, L=0.92, rb=0.350, rh=0.290, lying=True, text="VIII"),
        dict(x=5.72, y=4.50, L=0.92, rb=0.355, rh=0.295, text="N/V"),
        dict(x=5.70, y=4.51, on=7, L=0.78, rb=0.310, rh=0.260, text=None),
        dict(x=6.56, y=4.54, L=0.50, rb=0.225, rh=0.190, text="XX"),
    ]
    tops = {}
    for i, r in enumerate(rows):
        rng = np.random.default_rng(900 + i)
        L, rb, rh = r["L"], r["rb"], r["rh"]
        name = f"{PRE}Barrel{i + 1:02d}"
        yy = r["y"] + rng.uniform(-0.02, 0.02)
        if r.get("lying"):
            zc = 0.075 + rb
            info = cask(col, name, (r["x"], yy, zc), (1, 0, 0), L, rb, rh, rng, hoop_f=(0.45, 0.30, 0.15), bung=(0, 0, 1), bung_g=0.02)
            cr = Acc()
            for sgn in (-1, 1):
                gx = sgn * 0.27
                Rs = float(info["Rf"](gx)) + 0.0015
                cradle_block(cr, r["x"] + gx, yy, (0, 1, 0), Rs, zc, 0.22, 0.10, 0.0, (rng.random(), 0, 0, 0))
            cr.finish(col, name + "_Chocks", mat_wood(), sharp=35.0, bevel=0.003, damp=True)
            tops[i] = None
        else:
            z0 = 0.0 if "on" not in r else tops[r["on"]] - 0.031        # the upper cask stands on the lower one's recessed head (croze 30 mm), bedded 1 mm
            ox = r["x"] + (rng.uniform(-0.012, 0.012) if "on" in r else 0.0)
            tide = rng.uniform(0.13, 0.26) if "on" not in r else 0.0
            nbung = (rng.uniform(-0.6, 0.6), -1.0, 0.0)
            if r.get("stove"):
                nbung = (-0.8, -0.6, 0.0)                              # the bung goes on a sound stave, never in the stove-in gap
            info = cask(col, name, (ox, yy, FLOOR + 0.004 + z0 + L / 2), (0, 0, 1), L, rb, rh, rng, tide=tide, stove=r.get("stove"), bung=nbung,
                        hoop_f=(0.455, 0.33, 0.17) if L > 0.7 else (0.42, 0.2), hoop_w=0.036 if L > 0.7 else 0.03, hoop_t=0.0045 if L > 0.7 else 0.0038,
                        t=0.022 if L > 0.7 else 0.018, stain_dir=(0.25, -1.0, 0.0) if r.get("tap") else None)
            tops[i] = z0 + L
        if "on" in r and not r.get("lying"):
            top_z = -0.004 + tops[i]
            ang = np.radians(np.linspace(35, 145, 6))
            rr_ = rh * 0.97
            anc = [(ox + rr_ * math.cos(a_), yy + rr_ * math.sin(a_), top_z + 0.002) for a_ in ang]
            web_anchor(G["web"], (ox + rng.uniform(-0.15, 0.15), 4.985, top_z + rng.uniform(0.32, 0.5)), anc, rng)
        # chalk marks on the face toward the aisle
        if r.get("text"):
            th = th_from_dir(info, (0.0, -1.0, 0.0)) if r.get("lying") else th_from_dir(info, nbung) + rng.choice([-0.8, 0.8])
            chalk(wc, info, r["text"], th, rng.uniform(-0.05, 0.06), rng.uniform(0.075, 0.11), rng, slope=rng.uniform(-0.18, 0.18))
        if r.get("tap"):
            th = th_from_dir(info, (0.25, -1.0, 0.0))
            p, n = cask_surface(info, th, -0.26, 0.0)
            d = np.array([n[0], n[1], 0.0])
            tip = make_tap(G["brass"], p - d * 0.004, d, rng, 0.95, open_=0.25)
            w = G["wine"]
            V, F, uv = teardrop(0.0035, 0.015)
            w.add(V @ rx(math.pi).T + np.array([tip[0], tip[1], tip[2] - 0.006]), F, uv, (0, 0, 0, 0))
            blob(w, tip[0], tip[1] - 0.05, 0.16, 0.11, rng, wob=0.3, rot=0.6)
            blob(w, tip[0] - 0.05, tip[1] - 0.45, 0.12, 0.06, rng, wob=0.4, rot=1.5)
            blob(w, tip[0] + 0.12, tip[1] - 0.15, 0.06, 0.035, rng, wob=0.3, rot=0.2)


def barrel_extras(col):
    pass


# ===================================================================================================== bottle racks
def racks(col, spec):
    R = spec.RACKS
    broken = Acc()
    spots = []
    total = 0
    for ri, xc in enumerate(R["x"]):
        rng = np.random.default_rng(300 + ri)
        accs = dict(glass=Acc(), cork=Acc(), wax=Acc(), label=Acc())
        n_here = 0
        for i in range(R["shelves"]):
            zt = FLOOR + 0.2 + i * (2.0 - 0.2 - 0.08) / 5
            state = rng.random() < 0.6
            fill_hi = rng.uniform(0.7, 0.9)
            for k in range(17):
                if k and rng.random() < 0.18:
                    state = not state
                p_here = fill_hi if state else 0.12
                if rng.random() > p_here:
                    continue
                kind = ["bordeaux", "burgundy", "hock", "port", "squat"][int(rng.choice(5, p=[0.38, 0.28, 0.14, 0.14, 0.06]))]
                x = xc + (k - 8) * 0.0845 + rng.uniform(-0.004, 0.004)
                yb = -4.945 + rng.uniform(0.0, 0.045) * (rng.random() < 0.5)
                R3 = rz(rng.normal(0, 0.025)) @ rot_axes((0, 1, 0)) @ rz(rng.uniform(0, TAU))
                bottle(accs, (x, yb, 0.0), R3, rng, kind, dust=rng.uniform(0.3, 0.95), label_p=0.28, rest=zt, seg=48)
                n_here += 1
        total += n_here
        glass_m = mat_glass()
        accs["glass"].finish(col, f"{PRE}Rack{ri + 1}_Glass", glass_m, sharp=0.0)
        accs["cork"].finish(col, f"{PRE}Rack{ri + 1}_Corks", mat_plain("cork", (0.30, 0.20, 0.10), 0.92), sharp=45.0)
        accs["wax"].finish(col, f"{PRE}Rack{ri + 1}_Wax", mat_attr_colour("seal_wax", 0.32, dust=0.5), sharp=45.0)
        accs["label"].finish(col, f"{PRE}Rack{ri + 1}_Labels", mat_attr_colour("label_paper", 0.85, dust=0.9, bump=0.2), sharp=0.0)
        # cobwebs in the rack corners
        W = G["web"]
        top = FLOOR + 1.97
        for sx in (-1, 1):
            if rng.random() < 0.75:
                web(W, (xc + sx * 0.77, -4.965, top), (-sx, 0, 0), (0, 0, -1), rng.uniform(0.28, 0.42), rng)
        zt2 = FLOOR + 0.2 + int(rng.integers(1, 4)) * (2.0 - 0.2 - 0.08) / 5 + 0.09
        web(W, (xc - 0.77, -4.965, zt2), (1, 0, 0), (0, 0, 1), rng.uniform(0.2, 0.3), rng)
        spots.append((xc + rng.uniform(-0.5, 0.5), rng.uniform(-4.35, -4.05)))
    print(f"PART STATS cellarage detail: bottles in racks {total}")
    # broken bottles on the flags below
    rng = np.random.default_rng(377)
    shard_pts = []
    w = G["wine"]
    for (x, y) in spots:
        for kind, up in (("bordeaux", False), ("burgundy", True)):
            rr = rng.uniform(0, TAU)
            R3 = rz(rr) @ rot_axes((1, 0, 0)) @ rz(rng.uniform(0, TAU))
            info = bottle_piece(broken, kind, rng, up, (x + rng.uniform(-0.25, 0.25), y + rng.uniform(-0.2, 0.2), 0.0), R3, seg=20)
        blob(w, x, y, rng.uniform(0.2, 0.3), rng.uniform(0.14, 0.2), rng, wob=0.35, rot=rng.uniform(0, 3), bt=(0, 0, 0, 0))
        for _ in range(48):
            a, rd = rng.uniform(0, TAU), abs(rng.normal(0, 0.30))
            shard_pts.append((x + rd * math.cos(a), y + rd * math.sin(a) * 0.7, -0.004))
    fl = dict(glass=Acc(), cork=Acc(), wax=Acc(), label=Acc())
    for k, (x, y) in enumerate(spots[:2]):
        R3 = rz(rng.uniform(0, TAU)) @ rot_axes((1, 0, 0)) @ rz(rng.uniform(0, TAU))
        bottle(fl, (x + rng.uniform(0.35, 0.6), y + rng.uniform(-0.25, 0.1), 0.0), R3, rng, "bordeaux" if k else "port", dust=0.7, label_p=0.6, rest=-0.004, seg=48)
    fl["glass"].finish(col, f"{PRE}FloorBottle_Glass", mat_glass(), sharp=0.0)
    fl["cork"].finish(col, f"{PRE}FloorBottle_Cork", mat_plain("cork", (0.30, 0.20, 0.10), 0.92), sharp=45.0)
    fl["wax"].finish(col, f"{PRE}FloorBottle_Wax", mat_attr_colour("seal_wax", 0.32, dust=0.5), sharp=45.0)
    fl["label"].finish(col, f"{PRE}FloorBottle_Label", mat_attr_colour("label_paper", 0.85, dust=0.9, bump=0.2), sharp=0.0)
    # the broken pieces are placed on their sides: lift them so they rest on the flags
    for ob in (broken,):
        pass
    obj = broken.finish(col, f"{PRE}BrokenBottles", mat_glass(), sharp=0.0)
    if obj is not None:
        # drop each piece onto the floor: shift so the lowest point of the object sits at the flags
        bm = obj.data
        zs = np.empty(len(bm.vertices) * 3)
        bm.vertices.foreach_get("co", zs)
        zs = zs.reshape(-1, 3)
        # pieces were built at z = 0 about their own axis: they hang below the flags; raise by 0.04 (radius of a lying bottle)
        zs[:, 2] += 0.0375
        bm.vertices.foreach_set("co", zs.ravel())
        bm.update()
    sh_mat = mats.old_glass((0.05, 0.16, 0.08), 0.05, MP + "shard_glass")
    for vi in range(3):
        rng2 = np.random.default_rng(500 + vi)
        n = int(rng2.integers(4, 7))
        ang = np.sort(rng2.uniform(0, TAU, n))
        rad = rng2.uniform(0.012, 0.03, n)
        poly = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
        V, F, uv = prism(poly, -0.0012, 0.0012)
        me = bpy.data.meshes.new(f"{PRE}Shard{vi}_mesh")
        me.from_pydata(V.tolist(), [], F)
        me.update()
        me.materials.append(sh_mat)
        pts = shard_pts[vi::3]
        scatter.instances(col, f"{PRE}Shards{vi + 1}", me, pts, scales=[float(rng2.uniform(0.45, 1.7)) for _ in pts], tilt=0.12, seed=40 + vi)


# ===================================================================================================== ice
def ice(col, spec):
    I = spec.ICE
    rng = np.random.default_rng(555)
    ac = Acc()
    blocks = []
    nx, ny = 6, 3
    for j in range(ny):
        for k in range(nx):
            if rng.random() < 0.1 and not (j == 1 and k in (1, 2, 3)):
                continue
            hx, hy, hz = 0.23 * rng.uniform(0.94, 1.06), 0.155 * rng.uniform(0.95, 1.05), 0.150 * rng.uniform(0.9, 1.03)
            x = I["x0"] + 0.25 + k * 0.472 + rng.uniform(-0.012, 0.012)
            y = I["y0"] + 0.19 + j * 0.325 + rng.uniform(-0.01, 0.01)
            blocks.append((x, y, hz + 0.012, hx, hy, hz, rng.normal(0, 0.05) * 0.4, 0))
    for j in range(2):
        for k in range(nx - 1):
            if rng.random() < 0.28:
                continue
            hx, hy, hz = 0.23 * rng.uniform(0.92, 1.05), 0.155 * rng.uniform(0.95, 1.05), 0.145 * rng.uniform(0.85, 1.0)
            x = I["x0"] + 0.25 + (k + 0.5) * 0.472 + rng.uniform(-0.02, 0.02)
            y = I["y0"] + 0.19 + (j + 0.5) * 0.325 + rng.uniform(-0.015, 0.015)
            sup = [b[2] + b[5] for b in blocks if b[7] == 0 and abs(b[0] - x) < b[3] + 0.1 and abs(b[1] - y) < b[4] + 0.1]
            if not sup:
                continue
            blocks.append((x, y, max(sup) - 0.002 + hz, hx, hy, hz, rng.normal(0, 0.09), 1))
    foot = []
    for (x, y, z, hx, hy, hz, yaw, lv) in blocks:
        V, F = rbox(hx, hy, hz, 0.022, 3, 3)
        d = 0.0035 * fnoise(V * 11.0, int(x * 100 + y * 17), 3) + 0.004 * fnoise(V * 3.0, int(x * 31), 2)
        dirn = V / (np.linalg.norm(V, axis=1)[:, None] + 1e-9)
        top = V[:, 2] > hz * 0.5
        V = V + dirn * d[:, None]
        V[top, 2] -= 0.004 * (1 + fnoise(V[top] * 9, 5, 2))                     # melted slump
        ac.add(V @ rz(yaw).T + np.array([x, y, z]), F, None, (rng.random(), 0.3, 0.0, 0.0))
        foot.append((x, y, z + hz, hx, hy, hz, yaw, lv))
    ac.finish(col, f"{PRE}Ice", mat_ice(), sharp=0.0)
    # sacking thrown over a group of the top blocks
    g = [b for b in foot if b[7] == 1][1:4]
    if g:
        xs = [b[0] for b in g]
        ys = [b[1] for b in g]
        x0, x1, y0, y1 = min(xs) - 0.42, max(xs) + 0.42, min(ys) - 0.30, max(ys) + 0.30
        nx_, ny_ = 70, 44
        X, Y = np.meshgrid(np.linspace(x0, x1, nx_), np.linspace(y0, y1, ny_))
        H = np.zeros_like(X)
        for (x, y, zt, hx, hy, hz, yaw, lv) in foot:
            c, s = math.cos(-yaw), math.sin(-yaw)
            lx, ly = (X - x) * c - (Y - y) * s, (X - x) * s + (Y - y) * c
            inside = np.clip(1.0 - np.maximum(np.abs(lx) - hx, np.abs(ly) - hy) / 0.05, 0.0, 1.0)
            H = np.maximum(H, (zt + 0.001) * smoothstep(inside * 1.4) + 0.0)
        Z = H.copy()
        edge = np.zeros_like(Z)
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = 1
        for _ in range(60):
            Zn = Z.copy()
            Zn[1:-1, 1:-1] = 0.25 * (Z[:-2, 1:-1] + Z[2:, 1:-1] + Z[1:-1, :-2] + Z[1:-1, 2:]) - 0.0005
            Z = np.maximum(H, Zn)
            Z[edge > 0] = 0.015
        Z = Z + 0.0045
        folds = fnoise(np.column_stack([X.ravel() * 14, Y.ravel() * 14, np.zeros(X.size)]), 8, 3).reshape(X.shape)
        Z = Z + 0.011 * folds * (Z > 0.03)
        sc = Acc()
        Vtop = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        Fq = [(j * nx_ + k, j * nx_ + k + 1, (j + 1) * nx_ + k + 1, (j + 1) * nx_ + k) for j in range(ny_ - 1) for k in range(nx_ - 1)]
        # ragged outline: drop quads whose centre is outside a wobbly ellipse
        cx_, cy_ = (x0 + x1) / 2, (y0 + y1) / 2
        keep = []
        for f in Fq:
            px = np.mean([Vtop[i] for i in f], axis=0)
            rr = math.hypot((px[0] - cx_) / ((x1 - x0) / 2), (px[1] - cy_) / ((y1 - y0) / 2))
            ang = math.atan2(px[1] - cy_, px[0] - cx_)
            if rr < 0.93 + 0.05 * math.sin(5 * ang + 1.0) + 0.03 * math.sin(11 * ang):
                keep.append(f)
        u = (Vtop[:, 0] - x0)
        v = (Vtop[:, 1] - y0)
        sc.add(Vtop, keep, np.column_stack([u, v]), (rng.random(), 0.4, 0.0, 0.0))
        Vb = Vtop - np.array([0, 0, 0.0035])
        sc.add(Vb, [tuple(reversed(f)) for f in keep], np.column_stack([u, v]), (rng.random(), 0.4, 0.0, 0.0))
        sc.finish(col, f"{PRE}Sacking", mat_sack(), sharp=0.0)
    # meltwater on the flags
    w = Acc()
    for (x, y, z, hx, hy, hz, yaw, lv) in foot:
        if lv == 0 and rng.random() < 0.7:
            blob(w, x + rng.uniform(-0.05, 0.05), y - hy - rng.uniform(0.0, 0.06), rng.uniform(0.12, 0.22), rng.uniform(0.06, 0.1), rng, wob=0.35, z=0.0012)
    w.finish(col, f"{PRE}Meltwater", mat_water(), sharp=0.0)


# ===================================================================================================== hook rail
def vault_z(y):
    return 2.6 + 2.4 * math.sqrt(max(1.0 - (y / 5.0) ** 2, 1e-6))


def hook_path(y, zr, drop, rho2, rng, rho=0.036, loop_deg=300.0):
    """Points (y, z) of an S-hook from its tip: lower curl, shank, then a loop round the rail (centre y, zr)."""
    cy, cz = y + rho + rho2, zr - drop
    a = np.radians(np.linspace(400.0, 180.0, 22))
    curl = [(cy + rho2 * math.cos(t), cz + rho2 * math.sin(t)) for t in a]
    shank = [(y + rho, cz + (zr - cz) * f) for f in np.linspace(0.08, 1.0, 8)]
    la = np.radians(np.linspace(0.0, loop_deg, 28))[1:]
    loop = [(y + rho * math.cos(t), zr + rho * math.sin(t)) for t in la]
    return curl + shank + loop


def hook_rail(col, spec):
    Hr = spec.HOOK_RAIL
    y, zr = Hr["y"], Hr["z"]
    rng = np.random.default_rng(88)
    ac = Acc()
    p0, p1 = (Hr["x0"], y, zr), (Hr["x1"], y, zr)
    fpath(ac, straight(p0, p1, 41), 0.052, 0.030, (0, 0, 1), seed=3, wob=0.0012)
    # end caps: the rail ends are forged round-ended and turned down a little
    for x in (Hr["x0"], Hr["x1"]):
        V, F, uv = lathe([(0.0, 0.0), (0.0145, 0.0), (0.0145, 0.002), (0.0, 0.003)], seg=16)
        ac.add(V @ rx(math.pi / 2).T * 1.0 + np.array([x, y, zr]), F, uv, (0, 0, 0, 0))
    rods = (Hr["x0"] + 0.5, (Hr["x0"] + Hr["x1"]) / 2 + 0.25, Hr["x1"] - 0.3)
    rho = 0.04
    for k, x in enumerate(rods):
        yy = y + rho
        vz = vault_z(yy)
        n = 14
        rod = [(x, yy, vz + 0.05 - (vz + 0.05 - zr) * f) for f in np.linspace(0, 1, n)]
        la = np.radians(np.linspace(0.0, 320.0, 26))[1:]
        loop = [(x, y + rho * math.cos(t), zr + rho * math.sin(t)) for t in la]
        path = np.array(rod + loop)
        V, F, uv = sweep(path, np.concatenate([np.full(n, 0.0105), np.linspace(0.0105, 0.0075, len(loop))]), 12)
        ac.add(V, F, uv, (0, 0, 0, 0))
        fp = -2.4 * (yy / 25.0) / math.sqrt(1 - (yy / 5.0) ** 2)
        ey = np.array([0.0, 1.0, fp])
        ey /= np.linalg.norm(ey)
        plate(ac, np.array([[-0.065, -0.065], [0.065, -0.065], [0.065, 0.065], [-0.065, 0.065]]), (x, yy, vz - 0.007), (1, 0, 0), tuple(ey), 0.014)
        for sx in (-0.045, 0.045):
            for sy in (-0.045, 0.045):
                V, F, uv = lathe([(0.0085, 0.0), (0.0085, 0.004), (0.0, 0.0055)], seg=6)
                ac.add(V @ np.diag([1, 1, -1.0]) + np.array([x + sx, yy + sy * ey[1], vz - 0.016 - sy * fp * 0.0 + sy * ey[2]]), [tuple(reversed(f)) for f in F], uv, (0, 0, 0, 0))
        # hex nut under the plate
        pr = [(0.0165, 0.0), (0.0185, 0.002), (0.0185, 0.0135), (0.0165, 0.0155), (0.0, 0.0155)]
        V, F, uv = lathe(pr, seg=6)
        ac.add(V + np.array([x, yy, vz - 0.0235 + 0.0 - 0.016 * math.tan(0.0)]), F, uv, (0, 0, 0, 0))
    hooks = (8.55, 9.3, 9.95, 10.8, 11.4, 12.0)
    for k, x in enumerate(hooks):
        x += rng.uniform(-0.1, 0.1)
        drop = rng.uniform(0.2, 0.42)
        path2 = hook_path(y, zr, drop, rng.uniform(0.04, 0.06), rng, loop_deg=rng.uniform(280, 320))
        yaw = rng.normal(0, 0.28)
        P = np.array([(x, py_, pz_) for (py_, pz_) in path2])
        P[:, :2] = (P[:, :2] - np.array([x, y])) @ rz(yaw)[:2, :2].T + np.array([x, y])
        nn = len(P)
        n_curl = 22
        rad = np.concatenate([np.linspace(0.0036, 0.0098, n_curl), np.full(8, 0.0098), np.linspace(0.0098, 0.0060, nn - n_curl - 8)]) * rng.uniform(0.9, 1.15)
        V, F, uv = sweep(P, rad, 12)
        ac.add(V, F, uv, (0, 0, 0, 0))
    ob = ac.finish(col, f"{PRE}HookRail", mats.wrought_iron(), sharp=45.0, bevel=0.0012)
    W = G["web"]
    for x, sg in ((8.0, 1), (9.7, -1), (11.2, 1)):
        festoon(W, (x, y + 0.03, zr - 0.02), (x + sg * 0.25, y + 0.02, zr - 0.12), rng, sag=0.06)
    web(W, (Hr["x0"] + 0.02, y, zr + 0.02), (1, 0, 0), (0, 0.6, 0.35), 0.3, rng)


# ===================================================================================================== trestle
def trestle(col, spec):
    T = spec.TRESTLE
    x0, yc = T["x"], T["y"]
    top = T["top"]
    rng = np.random.default_rng(66)
    length, width = 2.14, 0.9
    timber.boards(col, f"{PRE}TrestleTop", (x0 - length / 2, yc - width / 2, 0.0), (1, 0, 0), length, width, top, 0.045, n=5, seed=12)
    pieces = []
    for k, dx in enumerate((-0.76, 0.76)):
        x = x0 + dx
        pieces += [((x, yc - 0.36, top - 0.045 - 0.035), (x, yc + 0.36, top - 0.045 - 0.035), 0.09, 0.07)]
        for sy in (-1, 1):
            pieces += [((x, yc + sy * 0.30, top - 0.08), (x, yc + sy * 0.43, 0.0), 0.075, 0.07)]
        pieces += [((x, yc - 0.405, 0.30), (x, yc + 0.405, 0.30), 0.05, 0.06)]
    pieces += [((x0 - 0.76, yc, 0.24), (x0 + 0.76, yc, 0.24), 0.06, 0.05)]
    timber.joinery(col, f"{PRE}TrestleFrames", pieces, seed=19)


# ===================================================================================================== the gate
def gate(col, spec):
    rng = np.random.default_rng(4242)
    Gs = spec.GATE
    px, py = Gs["x"], Gs["hinge_y"]
    W = 1.78
    sc = W / 2
    hw, zs, apex = 0.86, 1.34, 2.34
    h = apex - zs
    cc = (h * h - hw * hw) / (2 * hw)
    rho = hw + cc
    a_top = math.acos(cc / rho)
    X = (1.0, 0.0, 0.0)

    def gp(s, z, dx=0.0):
        return np.array([px + dx, py - s, z])

    def arch_z(s):
        if s > sc:
            s = 2 * sc - s
        ca = np.clip((sc + cc - s) / rho, -1, 1)
        return zs + rho * math.sin(math.acos(ca))

    fr, hg, lk = Acc(), Acc(), Acc()
    moving = []
    for k, s in enumerate((0.03, W - 0.03)):
        fpath(fr, straight(gp(s, 0.06), gp(s, zs), 9), 0.050, 0.016, X, seed=10 + k)
    for k, z in enumerate((0.20, 0.78, zs)):
        fpath(fr, straight(gp(0.03, z), gp(W - 0.03, z), 16), 0.042, 0.013, X, seed=20 + k)
    al = np.linspace(0.0, a_top, 12)
    left = [gp(sc + cc - rho * math.cos(t), zs + rho * math.sin(t)) for t in al]
    right = [gp(2 * sc - (sc + cc - rho * math.cos(t)), zs + rho * math.sin(t)) for t in al[::-1][1:]]
    fpath(fr, left + right, 0.046, 0.016, X, seed=30)
    # nine uprights with forged spear points, collars where they pierce the rails
    leaf = np.array([(-0.011, 0), (-0.0125, 0.012), (-0.026, 0.03), (-0.0285, 0.055), (-0.018, 0.082), (0, 0.118), (0.018, 0.082), (0.0285, 0.055),
                     (0.026, 0.03), (0.0125, 0.012), (0.011, 0)])[::-1]
    for i in range(9):
        s = 0.03 + 1.72 * (i + 1) / 10 + rng.normal(0, 0.002)
        zt = arch_z(s)
        fpath(fr, straight(gp(s, 0.06), gp(s, zt + 0.045), 14), 0.018, 0.018, X, seed=40 + i, wob=0.0009)
        Vb, Fb = rbox(0.0125, 0.0165, 0.012, 0.003, 2, 1)
        fr.add(Vb + gp(s, zt + 0.048), Fb, None, (0, 0, 0, 0))
        lf = leaf * rng.uniform(0.94, 1.06)
        plate(fr, lf, gp(s, zt + 0.054), (0, -1, 0), (0, 0, 1), 0.0085)
        for z in (0.20, 0.78, zs):
            Vb, Fb = rbox(0.0125, 0.0165, 0.026, 0.0035, 2, 1)
            fr.add(Vb + gp(s, z), Fb, None, (0, 0, 0, 0))
    # strap hinges and their eyes
    strap = np.array([(0.0, -0.026), (0.5, -0.023), (0.585, -0.013), (0.625, 0.0), (0.585, 0.013), (0.5, 0.023), (0.0, 0.026)])
    for zh in (0.46, 1.22):
        plate(hg, strap, gp(0.0, zh, 0.0125), (0, -1, 0), (0, 0, 1), 0.0095)
        for s in (0.085, 0.19, 0.3, 0.41, 0.52):
            V, F, uv = lathe([(0.0085, 0.0), (0.0088, 0.0012), (0.0066, 0.0026), (0.0030, 0.0036), (0.0, 0.0039)], seg=10)
            hg.add(V @ rot_axes((1, 0, 0)).T + gp(s, zh, 0.0172), F, uv, (0, 0, 0, 0))
        prof = [(0.0215, zh - 0.033), (0.0235, zh - 0.030), (0.0235, zh + 0.030), (0.0215, zh + 0.033), (0.0095, zh + 0.033), (0.0095, zh - 0.033)]
        V, F, uv = lathe(prof, seg=48, loop=True, mod=lambda th, z: 1.0 + 0.012 * np.sin(2 * th))
        hg.add(V + np.array([px, py, 0.0]), F, uv, (0, 0, 0, 0))
    # lock box, escutcheon, hasp, eye bolt, chain and padlock
    ls, lz = 1.655, 1.02
    Vb, Fb = rbox(0.025, 0.078, 0.044, 0.005, 3, 2)
    lk.add(Vb @ rz(math.pi).T + gp(ls, lz, 0.033), Fb, None, (0, 0, 0, 0))
    for ds in (-0.058, 0.058):
        for dz in (-0.028, 0.028):
            V, F, uv = lathe([(0.0062, 0.0), (0.0065, 0.0011), (0.0048, 0.0023), (0.0022, 0.0031), (0.0, 0.0033)], seg=10)
            lk.add(V @ rot_axes((1, 0, 0)).T + gp(ls + ds, lz + dz, 0.0585), F, uv, (0, 0, 0, 0))
    esc = np.array([(-0.014, -0.016), (0.014, -0.016), (0.016, 0.0), (0.014, 0.016), (-0.014, 0.016), (-0.016, 0.0)])
    plate(lk, esc, gp(ls - 0.02, lz - 0.004, 0.0607), (0, -1, 0), (0, 0, 1), 0.004)
    hasp = np.array([(-0.019, 0.0), (0.019, 0.0), (0.019, 0.125), (0.0, 0.142), (-0.019, 0.125)])
    phi = 0.42
    ey = np.array([math.sin(phi), 0.0, -math.cos(phi)])
    exh = np.array([0.0, -1.0, 0.0])
    ezh = np.cross(exh, ey)
    Vb, Fb = rbox(0.019, 0.0715, 0.0035, 0.0028, 2, 2)
    lk.add(gp(ls + 0.04, lz + 0.046, 0.058) + Vb[:, 0:1] * exh + (Vb[:, 1:2] + 0.0715) * ey + Vb[:, 2:3] * ezh, Fb, None, (0, 0, 0, 0))
    ring_c = gp(ls - 0.03, lz - 0.0435, 0.036)
    rp = [ring_c + np.array([0.0, 0.0145 * math.sin(t), 0.0145 * math.cos(t) - 0.0145]) for t in np.linspace(0, TAU, 20, endpoint=False)]
    rp.append(rp[0])
    V, F, uv = sweep(rp, 0.0042, 8, caps=False)
    lk.add(V, F, uv, (0, 0, 0, 0))
    # padlock
    pz_top = 0.50
    pc = gp(ls - 0.03, pz_top - 0.045, 0.040)
    Vb, Fb = rbox(0.0125, 0.0315, 0.0345, 0.006, 3, 2)
    lk.add(Vb @ rz(math.pi).T + pc, Fb, None, (0, 0, 0, 0))
    sp = [pc + np.array([0.0, -0.0185 * math.cos(t), 0.0345 + 0.0185 * math.sin(t) * 1.0]) for t in np.linspace(0, math.pi, 13)]
    sp = [sp[0] - np.array([0, 0, 0.012])] + sp + [sp[-1] - np.array([0, 0, 0.012])]
    V, F, uv = sweep(sp, 0.0048, 8)
    lk.add(V, F, uv, (0, 0, 0, 0))
    V, F, uv = lathe([(0.0, 0.0), (0.0028, 0.0), (0.0028, 0.002), (0.0, 0.002)], seg=8)
    lk.add(V @ rot_axes((1, 0, 0)).T + pc + np.array([0.0125, 0.0, -0.006]), F, uv, (0, 0, 0, 0))
    iron = mats.wrought_iron()
    for ac_, nm in ((fr, "GateFrame"), (hg, "GateHinges"), (lk, "GateLock")):
        o = ac_.finish(col, f"{PRE}{nm}", iron, sharp=42.0, bevel=0.0013 if nm != "GateLock" else 0.0008)
        moving.append(o)
    chain_top = ring_c + np.array([0.0, 0.0, -0.029 + 0.004])
    moving += metal.chain(col, f"{PRE}GateChain", tuple(chain_top), tuple(pc + np.array([0.0, 0.0, 0.0345 + 0.0185 + 0.004])), link=0.034, wire=0.0046, sag=0.035, seed=5)
    # pintles leaded into the north jamb (these stay put while the gate swings)
    pt, ld = Acc(), Acc()
    for zh in (0.46, 1.22):
        V, F, uv = sweep([np.array([px, py, zh - 0.09 + 0.0]), np.array([px, py, zh + 0.065])], 0.0082, 14)
        pt.add(V, F, uv, (0, 0, 0, 0))
        V, F, uv = lathe([(0.0, 0.0), (0.0075, 0.0008), (0.0095, 0.004), (0.0082, 0.0075), (0.0, 0.0095)], seg=14)
        pt.add(V + np.array([px, py, zh + 0.065]), F, uv, (0, 0, 0, 0))
        V, F, uv = lathe([(0.0128, 0.0), (0.0128, 0.007), (0.0082, 0.0075), (0.0082, 0.0)], seg=16, loop=True)
        pt.add(V + np.array([px, py, zh - 0.038]), F, uv, (0, 0, 0, 0))
        arm = [np.array([px, py, zh - 0.07]), np.array([px, py + 0.06, zh - 0.07]), np.array([px - 0.014, py + 0.1, zh - 0.07]), np.array([px - 0.14, py + 0.1, zh - 0.07])]
        sm = []
        for a_, b_ in zip(arm[:-1], arm[1:]):
            for f in np.linspace(0, 1, 6, endpoint=False):
                sm.append(a_ + (b_ - a_) * f)
        sm.append(arm[-1])
        sm = np.array(sm)
        for _ in range(2):
            sm[1:-1] = 0.25 * sm[:-2] + 0.5 * sm[1:-1] + 0.25 * sm[2:]
        V, F, uv = sweep(sm, 0.0095, 10)
        pt.add(V, F, uv, (0, 0, 0, 0))
        lp = [(0.056, 0.0), (0.054, 0.007), (0.038, 0.017), (0.02, 0.0245), (0.0105, 0.0215)]
        V, F, uv = lathe(lp, seg=32, mod=lambda th, z: 1.0 + 0.09 * np.sin(3 * th + z * 90) + 0.05 * np.sin(5 * th + 1.0))
        V[:, 2] *= 1.0 + 0.18 * fnoise(V * 60, 9 + int(zh * 10), 2)
        V = V + 0.0025 * np.column_stack([fnoise(V * 80, 11 + k, 2) for k in range(3)])
        ld.add(V @ rot_axes((1, 0, 0)).T + np.array([36.25 - 0.0005, py + 0.1, zh - 0.07]), F, uv, (0, 0, 0, 0))
    pt.finish(col, f"{PRE}GatePintles", iron, sharp=42.0)
    ld.finish(col, f"{PRE}GatePintleLead", mat_plain("lead", (0.045, 0.045, 0.05), 0.95, 0.0), sharp=0.0)
    pivot = bpy.data.objects.new(f"{PRE}GatePivot", None)
    pivot.empty_display_type = "ARROWS"
    pivot.empty_display_size = 0.3
    pivot.location = (px, py, 0.0)
    col.objects.link(pivot)
    from mathutils import Matrix, Vector
    inv = Matrix.Translation(-Vector((px, py, 0.0)))
    for o in moving:
        if o is not None and o.parent is None:
            o.parent = pivot
            o.matrix_parent_inverse = inv
    pivot.rotation_euler = (0.0, 0.0, math.radians(24.0))
    pivot["open_degrees"] = 24.0
    G["gate_moving"] = [o.name for o in moving if o is not None]


# ===================================================================================================== wall chains
def wall_chains(col, spec):
    iron = mats.wrought_iron()
    for k, x in enumerate(spec.WALL_CHAINS):
        rng = np.random.default_rng(6000 + k)
        yw, z0 = -5.0, 2.2
        stp = [(x, yw - 0.035, z0 + 0.042), (x, yw + 0.03, z0 + 0.042), (x, yw + 0.056, z0 + 0.030), (x, yw + 0.056, z0 - 0.030), (x, yw + 0.03, z0 - 0.042),
               (x, yw - 0.035, z0 - 0.042)]
        sm = []
        for a_, b_ in zip(stp[:-1], stp[1:]):
            for f in np.linspace(0, 1, 5, endpoint=False):
                sm.append(np.array(a_) + (np.array(b_) - np.array(a_)) * f)
        sm.append(np.array(stp[-1]))
        sm = np.array(sm)
        for _ in range(2):
            sm[1:-1] = 0.25 * sm[:-2] + 0.5 * sm[1:-1] + 0.25 * sm[2:]
        sa = Acc()
        V, F, uv = sweep(sm, 0.0068, 10)
        sa.add(V, F, uv, (0, 0, 0, 0))
        sa.finish(col, f"{PRE}Staple{k + 1}", iron, sharp=45.0)
        drop = 0.78 + 0.28 * k
        end = np.array([x + (0.05 if k == 0 else -0.04), yw + 0.095, z0 - drop])
        cz = 0.0485 + 0.0125 + 0.004
        ac = Acc()
        yaw = rng.uniform(-0.5, 0.5)
        # cuff frame: local z = axis (toward the wall), local y = up, local x = right
        ax = rz(yaw) @ np.array([0.0, 1.0, 0.0])
        ex_ = np.cross(np.array([0.0, 0.0, 1.0]), ax)
        ex_ /= np.linalg.norm(ex_)
        Fm = np.stack([ex_, np.array([0.0, 0.0, 1.0]), np.cross(ex_, np.array([0.0, 0.0, 1.0]))], 1)
        if np.linalg.det(Fm) < 0:
            Fm[:, 2] *= -1
        centre = end - Fm @ np.array([0.0, 0.0435 + 0.0125 * 2 - 0.004, 0.0])
        prof = [(0.0425, -0.0225), (0.0435, -0.0215), (0.0435, 0.0215), (0.0425, 0.0225), (0.0365, 0.0225), (0.0365, -0.0225)]
        V, F, uv = lathe(prof, seg=22, a0=0.0, a1=math.pi, loop=True)
        ac.add(V, F, uv, (0, 0, 0, 0), xf=(Fm, centre))
        V, F, uv = lathe(prof, seg=22, a0=math.pi, a1=TAU, loop=True)
        psi = rng.uniform(1.1, 1.7)
        hpt = np.array([0.040, 0.0, 0.0])
        V = (V - hpt) @ rz(psi).T + hpt
        ac.add(V, F, uv, (0, 0, 0, 0), xf=(Fm, centre))
        V, F, uv = lathe([(0.0, -0.0265), (0.0088, -0.0265), (0.0088, 0.0265), (0.0, 0.0265)], seg=14)
        ac.add(V + hpt, F, uv, (0, 0, 0, 0), xf=(Fm, centre))
        Vb, Fb = rbox(0.0075, 0.0085, 0.0235, 0.0025, 2, 1)
        ac.add(Vb + np.array([-0.040, 0.0, 0.0]), Fb, None, (0, 0, 0, 0), xf=(Fm, centre))
        ep = [np.array([0.0, 0.0435 + 0.0125 + 0.0125 * math.sin(t), 0.0125 * math.cos(t)]) for t in np.linspace(0, TAU, 20, endpoint=False)]
        ep.append(ep[0])
        V, F, uv = sweep(ep, 0.0045, 8, caps=False)
        ac.add(V, F, uv, (0, 0, 0, 0), xf=(Fm, centre))
        ac.finish(col, f"{PRE}WallCuff{k + 1}", iron, sharp=42.0, bevel=0.0008)
        metal.chain(col, f"{PRE}WallChain{k + 1}", (x, yw + 0.056, z0), tuple(end + np.array([0.0, 0.0, 0.002])), link=0.052, wire=0.0066, sag=0.05 + 0.04 * k, seed=70 + k)


# ===================================================================================================== assembly
def finalize(col):
    G["web"].finish(col, f"{PRE}Cobwebs", mat_web(), sharp=0.0)
    G["wine"].finish(col, f"{PRE}WineStains", mat_wine(), sharp=0.0)
    G["chalk"].finish(col, f"{PRE}Chalk", mat_chalk(), sharp=0.0)
    G["brass"].finish(col, f"{PRE}Taps", mat_brass_old(), sharp=40.0, bevel=0.0006)
    G["tin"].finish(col, f"{PRE}TinCups", mat_plain("tin", (0.16, 0.165, 0.17), 0.5, 1.0), sharp=40.0)


def build(col, spec):
    _reset()
    FAILS.clear()
    for nm, fn in (("tuns", tuns), ("barrels", barrels), ("racks", racks), ("ice", ice), ("hook_rail", hook_rail), ("trestle", trestle),
                   ("gate", gate), ("wall_chains", wall_chains)):
        t0 = time.time()
        try:
            fn(col, spec)
        except Exception:
            traceback.print_exc()
            FAILS.append(nm)
        print(f"PART STATS cellarage detail: {nm} {time.time() - t0:.1f}s")
    try:
        finalize(col)
    except Exception:
        traceback.print_exc()
        FAILS.append("finalize")
    print("PART STATS cellarage detail: FAILS", FAILS)


TEST_VIEWS = [
    ((0.9, -1.2, 1.65), (11.5, 1.2, 1.3), 18),                 # 0 Wine camera
    ((27.2, 0.1, 1.55), (44.0, 0.0, 1.3), 22),                 # 1 Tunnel camera
    ((9.6, 0.9, 1.5), (9.7, 4.1, 0.95), 24),                   # 2 both tuns and the trestle
    ((3.7, -2.0, 1.5), (3.7, -5.0, 1.05), 24),                 # 3 racks
    ((8.15, 2.3, 0.80), (7.9, 3.2, 0.62), 35),                 # 4 tun head and tap (within 1 m)
    ((2.1, 3.45, 1.15), (2.05, 4.2, 0.65), 30),                # 5 barrel and its tap
    ((3.7, -3.95, 1.0), (3.7, -4.7, 0.95), 35),                # 6 bottles in a rack
    ((38.0, -0.2, 1.2), (37.0, -0.64, 1.0), 35),               # 7 gate lock
    ((37.0, 1.4, 1.35), (36.32, 0.9, 1.2), 35),                # 8 gate hinge
    ((9.6, -1.1, 1.4), (9.6, -3.8, 0.3), 28),                  # 9 ice
    ((10.0, 0.2, 1.7), (10.0, 2.2, 3.5), 24),                  # 10 hook rail
    ((39.2, -0.2, 1.5), (36.5, 0.0, 1.3), 24),                 # 11 the gate from the crypt
    ((21.8, -3.9, 1.5), (21.7, -5.0, 1.6), 30),                # 12 wall chains
    ((1.0, 1.2, 1.5), (3.8, 4.5, 0.9), 22),                    # 13 barrels
    ((6.9, 1.6, 1.6), (11.8, 4.0, 1.0), 24),                   # 14 tun 2 and the north wall
    ((6.4, 2.6, 1.0), (4.7, 4.4, 0.6), 30),                    # 15 stove-in and lying barrel
    ((3.7, -3.0, 0.9), (3.7, -4.2, 0.0), 28),                  # 16 broken bottles below a rack
    ((21.7, -3.9, 2.3), (21.5, -5.0, 2.2), 35),                # 17 wall staple and chain
    ((7.9, 2.6, 1.95), (7.9, 4.1, 1.45), 28),                  # 18 top of a tun: bung and hoops
    ((22.5, -4.4, 2.3), (21.5, -5.0, 2.15), 40),               # 19 wall staple from the side
    ((9.2, 2.3, 0.5), (8.0, 4.0, 0.35), 28),                   # 20 cradle under a tun
]
