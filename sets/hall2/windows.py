"""hall2 part: the ten tall pointed windows of the great hall.

Everything inside each rough opening: splayed reveal built of separate stones (jamb courses and voussoirs, two rings
deep), a sloping sill, moulded bar tracery (two cusped lancet lights, a quatrefoil eye and a small eyelet), iron saddle
bars with ties, lead cames as raised geometry and every piece of glass as its own slightly tilted pane.

Local frame of one window: x along the wall, y OUT through the wall (0 = inner wall face, 1 = outer face), z up.
Glass plane at y = GY. North windows use the frame as it is; south windows are turned half a turn about z.

build(col, spec) only makes this part. Test-only switches, read from the environment and never set by the assembler
(everything they add is named T_* and linked to the scene root, not to `col`):
  HALL2_WINDOWS_TEST_WALL=1        a plain wall and floor;  =masonry  builds the real masonry part instead
  HALL2_WINDOWS_TEST_HAZE=0.03     a haze box of that density and a stronger test moon, to check the shafts
  HALL2_WINDOWS_TEST_SKY=8         a brighter test sky behind the glass, to check no pane glows out of range
  HALL2_WINDOWS_VIEWS=1,3          render only those TEST_VIEWS
"""
import math
import os
import random
from types import SimpleNamespace

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector, kdtree, noise

PRE = "HALL2_Windows_"
MP = "MAT_h2_windows_"
GY = 0.68            # glass plane, metres out from the inner wall face (outer third of the 1 m wall)
DAY = 0.19           # the daylight opening at the glass is this much smaller all round than the clear opening
CAV = 0.045          # width of the hollow chamfer on the tracery bars
TH = 0.08            # tracery half thickness (its faces are at GY -/+ TH)

# views: wide on the south wall, medium on one south window, close-up 0.85 m from the glass, the tracery head,
# a north (firelit) window, the sill and reveal
TEST_VIEWS = [
    ((1.0, 4.5, 1.7), (-1.0, -7.0, 4.2), 20),
    ((-1.2, -3.0, 1.7), (-2.333, -7.5, 4.6), 28),
    ((-2.55, -6.85, 3.75), (-2.05, -7.68, 4.0), 30),
    ((-2.333, -6.55, 5.7), (-2.333, -7.68, 6.2), 32),
    ((-12.9, 3.2, 1.7), (-11.667, 7.6, 4.4), 30),
    ((-1.75, -6.45, 3.15), (-2.65, -7.5, 2.75), 30),
    ((-12.0, 2.5, 1.7), (2.0, -6.0, 3.4), 20),
    ((-11.4, 6.85, 3.55), (-11.85, 7.68, 3.6), 30),
    ((-2.1, -6.75, 5.55), (-2.68, -7.62, 5.85), 35),         # upper corner of a light: cobwebs and threads
    ((-6.9, 6.5, 2.9), (-6.2, 7.25, 3.2), 30),               # inner reveal stones at under 1 m
    ((-3.0, -4.5, 1.7), (-9.3, 7.0, 4.6), 20),               # north-west pair
    ((3.0, -4.5, 1.7), (9.3, 7.0, 4.6), 20),                 # north-east pair            # inner reveal stones at under 1 m
]

if os.environ.get("HALL2_WINDOWS_VIEWS"):                   # test only: render just some of the views, e.g. "1,3"
    TEST_VIEWS = [TEST_VIEWS[int(i)] for i in os.environ["HALL2_WINDOWS_VIEWS"].split(",")]


# ------------------------------------------------------------------------------------------------ measurements
def _params(spec):
    w = spec.WINDOW
    p = SimpleNamespace()
    p.hw, p.sill, p.spring, p.apex = w["half_w"], w["sill"], w["spring"], w["apex"]
    rise = p.apex - p.spring
    p.a = (rise * rise - p.hw * p.hw) / (2 * p.hw)        # arc centres sit at x = -/+ a on the springing line
    p.R = p.hw + p.a
    p.rough = spec.ROUGH + 0.01                           # stones bed 1 cm into the masonry
    p.hwd, p.Rd = p.hw - DAY, p.R - DAY                   # daylight outline at the glass
    p.mull = 0.065                                        # half width of the mullion at the glass
    p.hwl = (p.hwd - p.mull) / 2                          # half width of one light
    p.xcl = p.mull + p.hwl
    p.Rl = 2 * p.hwl                                      # equilateral heads on the lights
    p.zb = p.sill + 0.30                                  # bottom of the light openings in the tracery (buried in the sill)
    p.zs = p.sill + 0.36                                  # sill top where the glass sits
    lo, hi = 0.3, 1.0                                     # eye: the circle touching both light heads and the main arch
    for _ in range(40):
        h = (lo + hi) / 2
        f = math.hypot(p.xcl + p.hwl, h) - p.Rl - (p.Rd - math.hypot(p.a, h))
        lo, hi = (h, hi) if f < 0 else (lo, h)
    p.eye_z = p.spring + lo
    p.eye_r = math.hypot(p.xcl + p.hwl, lo) - p.Rl - 0.062
    p.lobe_r = 0.50 * p.eye_r
    p.lobe_d = p.eye_r - p.lobe_r
    p.bars = [p.sill + 0.9 + 0.55 * i for i in range(5)]
    return p


# ------------------------------------------------------------------------------------------------ 2D polygon helpers
def _area(p):
    return 0.5 * sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))


def _ccw(p):
    return p if _area(p) > 0 else p[::-1]


def _centroid(p):
    a = cx = cz = 0.0
    for i in range(len(p)):
        x0, z0 = p[i]
        x1, z1 = p[(i + 1) % len(p)]
        c = x0 * z1 - x1 * z0
        a += c
        cx += (x0 + x1) * c
        cz += (z0 + z1) * c
    if abs(a) < 1e-12:
        return (sum(q[0] for q in p) / len(p), sum(q[1] for q in p) / len(p))
    return (cx / (3 * a), cz / (3 * a))


def _clean(p, eps=0.0012):
    out = []
    for q in p:
        if not out or (q[0] - out[-1][0]) ** 2 + (q[1] - out[-1][1]) ** 2 > eps * eps:
            out.append(q)
    while len(out) > 1 and (out[0][0] - out[-1][0]) ** 2 + (out[0][1] - out[-1][1]) ** 2 <= eps * eps:
        out.pop()
    res, n = [], len(out)
    for i in range(n):
        a, b, c = out[i - 1], out[i], out[(i + 1) % n]
        if abs((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) > 2e-8:
            res.append(b)
    return res


def _clip_half(p, nx, nz, d):
    """Keep the part of polygon p where nx*x + nz*z <= d."""
    out, n = [], len(p)
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        da, db = nx * a[0] + nz * a[1] - d, nx * b[0] + nz * b[1] - d
        if da <= 0:
            out.append(a)
        if (da < 0 < db) or (db < 0 < da):
            t = da / (da - db)
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


def _split(p, nx, nz, d):
    return [q for q in (_clip_half(p, nx, nz, d), _clip_half(p, -nx, -nz, -d)) if len(q) >= 3]


def _clip_convex(p, clip):
    n = len(clip)
    for i in range(n):
        a, b = clip[i], clip[(i + 1) % n]
        ex, ez = b[0] - a[0], b[1] - a[1]
        p = _clip_half(p, ez, -ex, ez * a[0] - ex * a[1])
        if len(p) < 3:
            return []
    return p


def _inset(p, d):
    """Mitred inset of a counter-clockwise polygon (negative d grows it). None when the polygon is too small for it."""
    n = len(p)
    if n < 3:
        return None
    out = []
    for i in range(n):
        a, b, c = p[i - 1], p[i], p[(i + 1) % n]
        e0x, e0z, e1x, e1z = b[0] - a[0], b[1] - a[1], c[0] - b[0], c[1] - b[1]
        l0, l1 = math.hypot(e0x, e0z), math.hypot(e1x, e1z)
        if l0 < 1e-9 or l1 < 1e-9:
            return None
        n0x, n0z, n1x, n1z = -e0z / l0, e0x / l0, -e1z / l1, e1x / l1
        k = max(0.12, 1 + n0x * n1x + n0z * n1z)
        out.append((b[0] + d * (n0x + n1x) / k, b[1] + d * (n0z + n1z) / k))
    for i in range(n):
        a, b, A, B = p[i], p[(i + 1) % n], out[i], out[(i + 1) % n]
        if (b[0] - a[0]) * (B[0] - A[0]) + (b[1] - a[1]) * (B[1] - A[1]) <= 0:
            return None
    return out


def _subdiv(p, maxlen, skip=None):
    out, n = [], len(p)
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        out.append(a)
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length > maxlen and not (skip and skip(a, b)):
            k = int(math.ceil(length / maxlen))
            out.extend((a[0] + (b[0] - a[0]) * j / k, a[1] + (b[1] - a[1]) * j / k) for j in range(1, k))
    return out


# ------------------------------------------------------------------------------------------------ mesh helpers
class _MB:
    def __init__(self):
        self.v, self.f, self.keep, self.tag, self.joint = [], [], [], [], []

    def sweep(self, rings, caps=True, keep=None, tag=0):
        base, n = len(self.v), len(rings[0])
        for ri, r in enumerate(rings):
            self.v.extend(r)
            self.keep.extend(keep or [False] * n)
            self.tag.extend([tag] * n)
            self.joint.extend([1.0 if ri in (0, len(rings) - 1) else 0.0] * n)
        for k in range(len(rings) - 1):
            for i in range(n):
                j = (i + 1) % n
                self.f.append((base + k * n + i, base + k * n + j, base + (k + 1) * n + j, base + (k + 1) * n + i))
        if caps:
            self.f.append(tuple(base + i for i in reversed(range(n))))
            self.f.append(tuple(base + (len(rings) - 1) * n + i for i in range(n)))


def _into_bmesh(bm, mb, mat):
    vs = [bm.verts.new(c) for c in mb.v]
    fs = []
    for f in mb.f:
        try:
            face = bm.faces.new([vs[i] for i in f])
        except ValueError:
            continue
        face.material_index = mat
        face.smooth = True
        fs.append(face)
    return vs, fs


def _finish(me, angle=40.0, smooth=True):
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        try:
            me.set_sharp_from_angle(angle=math.radians(angle))
        except Exception:
            pass
    me.update()
    return me


def _mesh(name, verts, faces, mats=(), mat_index=None, angle=40.0):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    for m in mats:
        me.materials.append(m)
    if mat_index:
        me.polygons.foreach_set("material_index", mat_index)
    return _finish(me, angle)


def _obj(name, me, col, mat):
    ob = bpy.data.objects.new(name, me)
    ob.matrix_world = mat
    col.objects.link(ob)
    return ob


# ------------------------------------------------------------------------------------------------ materials
def _nt(name):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    return m, nt, out


class _N:
    """Small wrapper so node graphs read as arithmetic."""

    def __init__(self, nt):
        self.nt = nt

    def new(self, kind, **props):
        n = self.nt.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, sock)
        elif v is not None:
            sock.default_value = v

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.new("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.put(n.inputs[0], a)
        self.put(n.inputs[1], b)
        self.put(n.inputs[2], c)
        return n.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        n = self.new("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        self.put(n.inputs[0], fac)
        self.put(n.inputs[6], a if isinstance(a, bpy.types.NodeSocket) else (*a, 1))
        self.put(n.inputs[7], b if isinstance(b, bpy.types.NodeSocket) else (*b, 1))
        return n.outputs[2]

    def noise(self, vec, scale, detail=4.0, rough=0.55):
        n = self.new("ShaderNodeTexNoise")
        self.put(n.inputs["Vector"], vec)
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        return n.outputs[0]

    def ramp(self, fac, stops):
        n = self.new("ShaderNodeValToRGB")
        el = n.color_ramp.elements
        while len(el) < len(stops):
            el.new(0.5)
        for e, (pos, c) in zip(el, stops):
            e.position = pos
            e.color = (*c, 1) if len(c) == 3 else c
        self.put(n.inputs[0], fac)
        return n.outputs[0]

    def bump(self, height, strength, dist, normal=None):
        n = self.new("ShaderNodeBump")
        if strength is not None:
            n.inputs["Strength"].default_value = strength
        n.inputs["Distance"].default_value = dist
        self.put(n.inputs["Height"], height)
        if normal is not None:
            self.put(n.inputs["Normal"], normal)
        return n.outputs[0]

    def shader_mix(self, fac, a, b):
        n = self.new("ShaderNodeMixShader")
        self.put(n.inputs[0], fac)
        self.nt.links.new(a, n.inputs[1])
        self.nt.links.new(b, n.inputs[2])
        return n.outputs[0]

    def attr(self, name):
        return self.new("ShaderNodeAttribute", attribute_name=name)


def _mat_stone(name, lift=1.0, mortar=False):
    """Same family and value as MAT_h2_masonry_stone. The mesh's point colour attribute h2w says where the dirt lies:
    R grime in hollows and joints, G soot high in the arch, B water runs, A dust on up-facing stone."""
    m, nt, out = _nt(name)
    N = _N(nt)
    bsdf = N.new("ShaderNodeBsdfPrincipled")
    geo = N.new("ShaderNodeNewGeometry")
    pos = geo.outputs["Position"]
    att = N.attr("h2w")
    sep = N.new("ShaderNodeSeparateColor")
    nt.links.new(att.outputs["Color"], sep.inputs[0])
    aR, aG, aB, aA = sep.outputs[0], sep.outputs[1], sep.outputs[2], att.outputs["Alpha"]
    big, med, fine = N.noise(pos, 1.3, 3.0, 0.5), N.noise(pos, 6.0, 5.0, 0.62), N.noise(pos, 70.0, 4.0, 0.7)
    mid, pit = N.noise(pos, 26.0, 4.0, 0.65), N.noise(pos, 240.0, 2.0, 0.5)
    if mortar:
        col = N.ramp(N.noise(pos, 45.0, 4.0, 0.7), [(0.3, (0.030, 0.028, 0.025)), (0.75, (0.075, 0.07, 0.06))])
    else:
        tone = N.math("ADD", N.math("ADD", N.math("MULTIPLY", geo.outputs["Random Per Island"], 0.26), N.math("MULTIPLY", med, 0.55)), 0.2)
        k = lift
        col = N.ramp(tone, [(0.22, (0.026 * k, 0.024 * k, 0.022 * k)), (0.55, (0.055 * k, 0.051 * k, 0.045 * k)),
                            (0.9, (0.092 * k, 0.084 * k, 0.071 * k))])
        col = N.mix(N.ramp(big, [(0.52, (0, 0, 0)), (0.72, (0.5, 0.5, 0.5))]), col, (0.062, 0.045, 0.029))      # ochre iron staining
        col = N.mix(1.0, col, N.ramp(fine, [(0.3, (0.74, 0.74, 0.74)), (0.72, (1.12, 1.12, 1.12))]), "MULTIPLY")
    dust = N.math("MULTIPLY", aA, N.math("MULTIPLY_ADD", big, 0.7, 0.35), clamp=True)
    col = N.mix(N.math("MULTIPLY", dust, 0.75), col, (0.085, 0.08, 0.07))
    run_map = N.new("ShaderNodeMapping")
    run_map.inputs["Scale"].default_value = (16.0, 1.2, 1.2)
    nt.links.new(pos, run_map.inputs["Vector"])
    runs = N.ramp(N.noise(run_map.outputs[0], 1.0, 4.0, 0.6), [(0.34, (0, 0, 0)), (0.82, (1, 1, 1))])
    wet = N.math("MULTIPLY", aB, runs, clamp=True)
    col = N.mix(wet, col, N.mix(1.0, col, (0.48, 0.55, 0.45), "MULTIPLY"))
    grime = N.math("MULTIPLY", aR, N.math("MULTIPLY_ADD", med, 0.9, 0.5), clamp=True)
    col = N.mix(N.math("MULTIPLY", grime, 0.88), col, (0.009, 0.008, 0.0075))
    soot = N.math("MULTIPLY", aG, N.math("MULTIPLY_ADD", med, 1.1, 0.4), clamp=True)
    col = N.mix(N.math("MULTIPLY", soot, 0.85), col, (0.009, 0.008, 0.0075))
    nt.links.new(col, bsdf.inputs["Base Color"])
    nt.links.new(N.math("SUBTRACT", 0.93, N.math("MULTIPLY", wet, 0.25)), bsdf.inputs["Roughness"])
    tool_map = N.new("ShaderNodeMapping")                                   # drag marks of the mason's chisel
    tool_map.inputs["Rotation"].default_value = (0.5, 0.3, 0.6)
    tool_map.inputs["Scale"].default_value = (7.0, 7.0, 70.0)
    nt.links.new(pos, tool_map.inputs["Vector"])
    tool = N.noise(tool_map.outputs[0], 1.0, 2.0, 0.5)
    h = N.math("ADD", N.math("ADD", N.math("MULTIPLY", fine, 0.5), N.math("MULTIPLY", mid, 0.8)), N.math("MULTIPLY", pit, 0.3))
    h = N.math("ADD", h, N.math("MULTIPLY", tool, 0.0 if mortar else 0.4))
    nt.links.new(N.bump(h, 1.0, 0.004 if mortar else 0.011), bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return m


def _set_h2w(me, rgba):
    ca = me.color_attributes.new("h2w", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.clip(rgba, 0.0, 1.0).astype(np.float32).ravel())


def _mat_lead(name):
    m, nt, out = _nt(name)
    N = _N(nt)
    bsdf = N.new("ShaderNodeBsdfPrincipled")
    pos = N.new("ShaderNodeNewGeometry").outputs["Position"]
    ox = N.ramp(N.noise(pos, 38.0, 6.0, 0.7), [(0.38, (0, 0, 0)), (0.66, (1, 1, 1))])
    nt.links.new(N.mix(ox, (0.016, 0.017, 0.019), (0.07, 0.072, 0.074)), bsdf.inputs["Base Color"])
    nt.links.new(N.math("MULTIPLY_ADD", ox, -0.35, 0.4), bsdf.inputs["Metallic"])
    nt.links.new(N.math("MULTIPLY_ADD", ox, 0.35, 0.5), bsdf.inputs["Roughness"])
    nt.links.new(N.bump(N.noise(pos, 300.0, 4.0, 0.6), 0.25, 0.0008), bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return m


def _mat_iron(name):
    m, nt, out = _nt(name)
    N = _N(nt)
    bsdf = N.new("ShaderNodeBsdfPrincipled")
    pos = N.new("ShaderNodeNewGeometry").outputs["Position"]
    rust = N.ramp(N.noise(pos, 60.0, 8.0, 0.7), [(0.35, (0, 0, 0)), (0.6, (1, 1, 1))])
    nt.links.new(N.mix(rust, (0.012, 0.011, 0.011), (0.07, 0.028, 0.012)), bsdf.inputs["Base Color"])
    nt.links.new(N.math("MULTIPLY_ADD", rust, -0.5, 0.5), bsdf.inputs["Metallic"])
    nt.links.new(N.math("MULTIPLY_ADD", rust, 0.35, 0.5), bsdf.inputs["Roughness"])
    nt.links.new(N.bump(N.noise(pos, 220.0, 6.0, 0.7), 0.6, 0.0015), bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return m


def _mat_glass(name):
    """Old leaded glass. Camera rays see a faintly distorting pane with a dirty, light-catching film; shadow rays pass
    straight through tinted by the piece's colour, so moonlight lands on the floor and cuts shafts through haze."""
    m, nt, out = _nt(name)
    N = _N(nt)
    tint = N.attr("h2_tint").outputs["Color"]
    edge = N.attr("h2_edge").outputs["Fac"]
    rnd = N.attr("h2_rnd").outputs["Fac"]
    old = N.attr("h2_old").outputs["Fac"]
    pos = N.new("ShaderNodeNewGeometry").outputs["Position"]
    off = N.new("ShaderNodeVectorMath", operation="SCALE")
    off.inputs[0].default_value = (3.1, 5.7, 7.3)
    nt.links.new(rnd, off.inputs["Scale"])
    vec = N.new("ShaderNodeVectorMath", operation="ADD")
    nt.links.new(pos, vec.inputs[0])
    nt.links.new(off.outputs[0], vec.inputs[1])
    vec = vec.outputs[0]
    wave = N.noise(vec, 11.0, 1.5, 0.5)                                     # slow ripple of hand-blown sheet
    seed = N.noise(vec, 70.0, 2.0, 0.5)                                     # reams and seeds
    h = N.math("ADD", wave, N.math("MULTIPLY", seed, 0.12))
    nrm = N.bump(h, None, 0.012)
    nt.links.new(N.math("MULTIPLY_ADD", old, 0.5, 0.03), nrm.node.inputs["Strength"])
    grime = N.noise(pos, 5.0, 6.0, 0.7)
    low = N.noise(pos, 23.0, 5.0, 0.7)
    e3 = N.math("POWER", edge, 2.2)
    dirt = N.math("ADD", N.math("MULTIPLY", e3, 0.6), N.math("MULTIPLY", N.math("SUBTRACT", grime, 0.36), 1.3))
    dirt = N.math("ADD", dirt, N.math("MULTIPLY", N.math("SUBTRACT", low, 0.5), 0.5))
    dirt = N.math("MULTIPLY", N.math("MAXIMUM", dirt, 0.0), old, clamp=True)
    refr = N.new("ShaderNodeBsdfRefraction")
    seen_col = N.mix(1.0, N.mix(0.97, (1, 1, 1), tint), (0.8, 0.8, 0.8), "MULTIPLY")
    nt.links.new(N.mix(N.math("MULTIPLY", dirt, 0.75), seen_col, (0.05, 0.045, 0.04)), refr.inputs["Color"])       # dirt dims the view out
    nt.links.new(N.math("MULTIPLY_ADD", dirt, 0.3, 0.015), refr.inputs["Roughness"])
    refr.inputs["IOR"].default_value = 1.12
    nt.links.new(nrm, refr.inputs["Normal"])
    glos = N.new("ShaderNodeBsdfGlossy")
    nt.links.new(N.math("MULTIPLY_ADD", dirt, 0.35, 0.03), glos.inputs["Roughness"])
    nt.links.new(nrm, glos.inputs["Normal"])
    fres = N.new("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = 1.5
    nt.links.new(nrm, fres.inputs["Normal"])
    clear = N.shader_mix(N.math("MULTIPLY_ADD", fres.outputs[0], 1.0, 0.02, clamp=True), refr.outputs[0], glos.outputs[0])
    trans = N.new("ShaderNodeBsdfTranslucent")
    nt.links.new(N.mix(1.0, N.mix(0.9, (0.8, 0.8, 0.8), tint), (0.6, 0.6, 0.6), "MULTIPLY"), trans.inputs["Color"])
    diff = N.new("ShaderNodeBsdfDiffuse")
    nt.links.new(N.mix(0.35, (0.16, 0.14, 0.11), tint), diff.inputs["Color"])
    film = N.shader_mix(0.14, trans.outputs[0], diff.outputs[0])
    filmfac = N.math("ADD", N.math("MULTIPLY", old, N.math("MULTIPLY_ADD", rnd, 0.2, 0.12)), N.math("MULTIPLY", dirt, 0.6), clamp=True)
    seen = N.shader_mix(filmfac, clear, film)
    through = N.new("ShaderNodeBsdfTransparent")
    nt.links.new(N.mix(N.math("MULTIPLY", dirt, 0.6), N.mix(0.92, (1, 1, 1), tint), (0.1, 0.09, 0.08)), through.inputs["Color"])
    lp = N.new("ShaderNodeLightPath")
    nt.links.new(N.shader_mix(lp.outputs["Is Shadow Ray"], seen, through.outputs[0]), out.inputs[0])
    return m


def _mat_web(name):
    m, nt, out = _nt(name)
    N = _N(nt)
    uv = N.attr("h2_web").outputs["Vector"]                                  # x: along the threads, y: across
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.5, 70.0, 1.0)
    nt.links.new(uv, mp.inputs["Vector"])
    strands = N.ramp(N.noise(mp.outputs[0], 6.0, 5.0, 0.75), [(0.50, (0, 0, 0)), (0.62, (1, 1, 1))])
    mp2 = N.new("ShaderNodeMapping")
    mp2.inputs["Scale"].default_value = (40.0, 2.0, 1.0)
    nt.links.new(uv, mp2.inputs["Vector"])
    cross = N.ramp(N.noise(mp2.outputs[0], 5.0, 4.0, 0.7), [(0.56, (0, 0, 0)), (0.66, (1, 1, 1))])
    veil = N.ramp(N.noise(uv, 9.0, 6.0, 0.7), [(0.45, (0, 0, 0)), (0.8, (1, 1, 1))])
    a = N.math("ADD", N.math("MULTIPLY", strands, 0.8), N.math("MULTIPLY", cross, 0.45))
    a = N.math("ADD", a, N.math("MULTIPLY", veil, 0.27), clamp=True)
    a = N.math("MULTIPLY", a, N.attr("h2_fade").outputs["Fac"])
    a = N.math("MAXIMUM", a, N.attr("h2_thr").outputs["Fac"])
    diff = N.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (0.42, 0.42, 0.4, 1)
    tr = N.new("ShaderNodeBsdfTranslucent")
    tr.inputs["Color"].default_value = (0.45, 0.45, 0.45, 1)
    body = N.shader_mix(0.5, diff.outputs[0], tr.outputs[0])
    clear = N.new("ShaderNodeBsdfTransparent")
    nt.links.new(N.shader_mix(a, clear.outputs[0], body), out.inputs[0])
    return m


def _materials():
    names = ("stone", "mortar", "tracery", "lead", "iron", "glass", "web")
    have = {n: bpy.data.materials.get(MP + n) for n in names}
    if all(have.values()):
        return have
    return dict(
        stone=_mat_stone(MP + "stone"), mortar=_mat_stone(MP + "mortar", mortar=True), tracery=_mat_stone(MP + "tracery", lift=1.08),
        lead=_mat_lead(MP + "lead"), iron=_mat_iron(MP + "iron"), glass=_mat_glass(MP + "glass"), web=_mat_web(MP + "web"))


# ------------------------------------------------------------------------------------------------ stonework
def _profiles(p):
    """Cross-sections of the reveal in (y, o): y = depth into the wall, o = offset outward from the clear opening line."""
    r = p.rough
    arc = [(0.50 - 0.06 * math.cos(f), -0.145 + 0.063 * math.sin(f)) for f in (0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5208)]
    A = [(-0.02, r), (-0.02, 0.045), (0.018, -0.006), (0.4343, -0.1433)] + arc + [(0.497, r)]
    roll = [(0.565 - 0.03 * math.cos(t), -0.088 - 0.03 * math.sin(t)) for t in [math.pi * i / 10 for i in range(11)]]
    B = [(0.503, r), (0.503, -0.082), (0.533, -0.082)] + roll + [(0.599, -0.092), (0.599, -0.138), (0.761, -0.138),
                                                                 (0.761, -0.095), (0.84, -0.03), (1.02, -0.03), (1.02, r)]
    M = A[:-1] + B[2:]

    def hidden(a, b):
        return (a[1] >= r - 1e-6 and b[1] >= r - 1e-6) or (0.49 < a[0] < 0.51 and 0.49 < b[0] < 0.51 and abs(a[0] - b[0]) < 1e-6) \
            or (a[0] > 0.598 and b[0] > 0.598 and a[1] < -0.13 and b[1] < -0.13)

    A, B = _ccw(_subdiv(A, 0.014, hidden)), _ccw(_subdiv(B, 0.03, hidden))
    Mi = _inset(_ccw(M), 0.012) or [(y, o + 0.012) for y, o in _ccw(M)]
    return A, B, Mi


def _sill_o(y):
    """How far the jamb face stands out from the clear opening line at depth y (for fitting the sill between the jambs)."""
    pts = [(-0.04, 0.075), (-0.021, 0.075), (-0.019, 0.045), (0.018, -0.006), (0.44, -0.145), (0.4576, -0.1005),
           (0.478, -0.087), (0.50, -0.082), (0.534, -0.082), (0.536, -0.090), (0.544, -0.109), (0.565, -0.118),
           (0.586, -0.109), (0.594, -0.090), (0.598, -0.092), (0.600, -0.138), (0.760, -0.138), (0.762, -0.095),
           (0.84, -0.03), (1.04, -0.03)]
    for (y0, o0), (y1, o1) in zip(pts, pts[1:]):
        if y <= y1:
            return o0 + (o1 - o0) * max(0.0, (y - y0)) / (y1 - y0) + 0.006
    return pts[-1][1] + 0.006


_SILL_Y = [-0.04, -0.021, -0.019, 0.018, 0.44, 0.4576, 0.478, 0.50, 0.534, 0.536, 0.544, 0.565, 0.586, 0.594, 0.598,
           0.600, 0.760, 0.762, 0.84]


def _stone_mesh(p, seed, name, mats):
    rng = random.Random(seed)
    A, B, Mi = _profiles(p)
    stones, mortar = _MB(), _MB()
    gap, ch, step = 0.003, 0.004, 0.025

    def jit(prof):
        dy, do = rng.uniform(-0.0015, 0.0015), rng.uniform(-0.0018, 0.0018)
        vis = [(y + (dy if o < p.rough - 1e-6 else 0), o + (do if o < p.rough - 1e-6 else 0)) for y, o in prof]
        return vis, (_inset(vis, 0.0035) or vis)

    for ring_i, (prof, lo_c, hi_c, nv) in enumerate(((A, 0.27, 0.43, 6), (B, 0.22, 0.38, 7))):
        step = 0.014 if ring_i == 0 else 0.025                              # the inner ring is the one a camera gets close to
        back = [o >= p.rough - 1e-6 for _, o in prof]                       # the edge bedded in the wall keeps its line
        for sgn in (1, -1):
            z, top = p.sill - p.rough, p.spring                             # jamb courses
            cuts = [z]
            while top - cuts[-1] > hi_c + 0.2:
                cuts.append(cuts[-1] + rng.uniform(lo_c, hi_c))
            cuts.append(top)
            for z0, z1 in zip(cuts, cuts[1:]):
                full, small = jit(prof)
                zs = [z0 + gap, z0 + gap + ch]
                k = max(1, int((z1 - z0 - 2 * gap - 2 * ch) / step))
                zs += [z0 + gap + ch + (z1 - z0 - 2 * gap - 2 * ch) * i / k for i in range(1, k)] + [z1 - gap - ch, z1 - gap]
                rings = [[(sgn * (p.hw + o), y, zz) for y, o in (small if i in (0, len(zs) - 1) else full)] for i, zz in enumerate(zs)]
                stones.sweep(rings, keep=back, tag=ring_i)
            last = math.radians(54.0)                                       # voussoirs; the apex is a joint, not a keystone
            th = [0.0] + [last * (i + rng.uniform(-0.12, 0.12)) / (nv - 1) for i in range(1, nv - 1)] + [last, None]
            for t0, t1 in zip(th, th[1:]):
                full, small = jit(prof)

                def end(o, t1=t1):
                    return math.acos((p.a + gap) / (p.R + o)) if t1 is None else t1 - gap / p.R

                span = (math.radians(66) if t1 is None else t1) - t0
                k = max(2, int(span * p.R / step))
                fr = [0.0, ch / (span * p.R)] + [i / k for i in range(1, k)] + [1 - ch / (span * p.R), 1.0]
                rings = []
                for i, f in enumerate(fr):
                    ring = []
                    for y, o in (small if i in (0, len(fr) - 1) else full):
                        a0 = t0 + gap / p.R
                        t = a0 + f * (end(o) - a0)
                        ring.append((sgn * (-p.a + (p.R + o) * math.cos(t)), y, p.spring + (p.R + o) * math.sin(t)))
                    rings.append(ring)
                stones.sweep(rings, keep=back, tag=ring_i)
    for sgn in (1, -1):                                                     # mortar: one continuous bed set back in the joints
        rings = [[(sgn * (p.hw + o), y, z) for y, o in Mi] for z in (p.sill - p.rough, p.spring)]
        for i in range(1, 25):
            rings.append([(sgn * (-p.a + (p.R + o) * math.cos(t)), y, p.spring + (p.R + o) * math.sin(t))
                          for y, o in Mi for t in [math.acos(p.a / (p.R + o)) * i / 24]])
        mortar.sweep(rings)

    step = 0.025
    # sill: three stones across, sloping up to the glass, weathered outward beyond it
    slope = (p.zs - p.sill) / (GY - 0.012)
    ys = sorted(set(_SILL_Y + [i * 0.025 for i in range(0, 27)] + [GY - 0.012, GY + 0.012, 0.9, 1.03]))
    top = []
    for y in ys:
        if y < -0.03:
            z = p.sill - 0.028
        elif y < 0:
            z = p.sill - 0.028 * (y / -0.03) ** 2
        elif y <= GY - 0.012:
            z = p.sill + slope * y
        elif y <= GY + 0.012:
            z = p.zs
        else:
            z = p.zs - (y - GY - 0.012) * 0.6
        top.append((y, z))
    T = _ccw([(-0.04, p.sill - p.rough)] + top + [(1.03, p.sill - p.rough)])
    def lower(prof, d):                                                    # the same section set back by d (top down, nose in)
        return [(min(max(y, -0.04 + d), 1.03 - d), z - d if z > p.sill - 0.2 else z) for y, z in prof]

    Tm = lower(T, 0.012)
    cuts = [-1.0, -0.36 + rng.uniform(-0.1, 0.1), 0.33 + rng.uniform(-0.1, 0.1), 1.0]
    for u0, u1 in zip(cuts, cuts[1:]):
        g = 0.003 / p.hw
        full = [(y + rng.uniform(-0.001, 0.001), z + rng.uniform(-0.0015, 0.0015)) for y, z in T]
        small = lower(full, 0.0035)
        k = max(2, int((u1 - u0) * p.hw / step))
        us = [u0 + g, u0 + g + ch / p.hw] + [u0 + (u1 - u0) * i / k for i in range(1, k)] + [u1 - g - ch / p.hw, u1 - g]
        rings = [[(u * (p.hw + _sill_o(y)), y, z) for y, z in (small if i in (0, len(us) - 1) else full)] for i, u in enumerate(us)]
        stones.sweep(rings, tag=2)
    mortar.sweep([[(u * (p.hw + _sill_o(y) - 0.003), y, z) for y, z in Tm] for u in (-1.0, 1.0)])

    bm = bmesh.new()
    vs, fs = _into_bmesh(bm, stones, 0)
    bmesh.ops.recalc_face_normals(bm, faces=fs)
    bm.normal_update()
    # worn arrises: scooped chips out of the sharp convex edges (deeper and several vertices wide on the fine inner ring),
    # a few spalled patches on the inner ring, and a little undulation everywhere
    chip = {}
    for v, fixed, tag in zip(vs, stones.keep, stones.tag):
        if fixed:
            continue
        for e in v.link_edges:
            if len(e.link_faces) == 2 and e.is_convex and e.calc_face_angle(0.0) > 0.45:
                c = v.co
                n1 = noise.noise(Vector((c.x * 9.0 + seed, c.y * 9.0, c.z * 9.0)))
                n2 = noise.noise(Vector((c.x * 31.0, c.y * 31.0 + seed, c.z * 31.0)))
                cap = 0.015 if tag == 0 else 0.006
                chip[v] = min(cap, max(0.0, n1 * 0.6 + n2 * 0.4 - 0.1) * 0.075) + 0.0006
                break
    spread = dict(chip)
    for fall in (0.62, 0.5, 0.45):                                          # each pass carries the chip one vertex row further in
        nxt = {}
        for v in spread:
            for e in v.link_edges:
                o = e.other_vert(v)
                if o not in chip and spread[v] * fall > nxt.get(o, 0.0):
                    nxt[o] = spread[v] * fall
        chip.update(nxt)
        spread = nxt
    fine_vs = [v for v, fixed, tag in zip(vs, stones.keep, stones.tag) if tag == 0 and not fixed and v.co.y < 0.42]
    spall = {}
    for _ in range(4):
        c0 = fine_vs[rng.randrange(len(fine_vs))]
        cen, nrm = c0.co.copy(), c0.normal.copy()
        rad, depth = rng.uniform(0.035, 0.085), rng.uniform(0.003, 0.0065)
        for v in fine_vs:
            d = (v.co - cen).length
            if d < rad and v.normal.dot(nrm) > 0.6:
                w = min(1.0, (1 - d / rad) * 3.5)
                rough = 0.75 + 0.5 * noise.noise(Vector((v.co.x * 70.0, v.co.y * 70.0, v.co.z * 70.0 + seed)))
                spall[v] = max(spall.get(v, 0.0), depth * w * rough)
    for v, fixed in zip(vs, stones.keep):
        c = v.co
        d = chip.get(v, 0.0) + spall.get(v, 0.0)
        if not fixed:
            d -= 0.0012 * noise.noise(Vector((c.x * 5.0, c.y * 5.0, c.z * 5.0 + seed)))
        v.co -= v.normal * d
    _, mf = _into_bmesh(bm, mortar, 1)
    bmesh.ops.recalc_face_normals(bm, faces=mf)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mats["stone"])
    me.materials.append(mats["mortar"])
    _finish(me, 38.0)
    # where the dirt lies (see _mat_stone)
    n = len(me.vertices)
    co, nr = np.empty(n * 3, np.float32), np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    me.vertices.foreach_get("normal", nr)
    co, nr = co.reshape(-1, 3), nr.reshape(-1, 3)
    tag = np.array(stones.tag + [3] * (n - len(stones.tag)))
    joint = np.array(stones.joint + [0.0] * (n - len(stones.joint)))
    y, z, nz = co[:, 1], co[:, 2], nr[:, 2]
    is_sill = tag == 2
    hollow = np.maximum(np.clip(1 - np.abs(y - 0.487) / 0.055, 0, 1), 0.8 * np.clip(1 - np.abs(y - 0.535) / 0.014, 0, 1))
    hollow = np.maximum(hollow, 0.7 * np.clip((y - 0.585) / 0.02, 0, 1))
    grime = np.where(is_sill, 0.6 * np.clip((y - 0.6) / 0.06, 0, 1), np.maximum(hollow, 0.9 * joint))
    grime = np.maximum(grime, np.where(is_sill, 0.8 * joint, 0.0))
    soot = np.clip((z - p.spring + 0.25) / 1.3, 0, 1) * np.where(nz < -0.1, 1.0, 0.7)
    runs = np.where(is_sill, np.where(y < 0.0, 1.0, 0.45 + 0.55 * np.clip(y / 0.67, 0, 1)), 0.4 * np.clip(1 - (z - p.sill) / 0.7, 0, 1))
    dust = np.clip((nz - 0.35) / 0.4, 0, 1)
    _set_h2w(me, np.stack([grime, soot, runs, dust], 1))
    return me


# ------------------------------------------------------------------------------------------------ tracery
def _sd_arch(x, z, xc, hw, zs, R):
    dx = np.abs(x - xc)
    return np.where(z >= zs, np.sqrt((dx + (R - hw)) ** 2 + (z - zs) ** 2) - R, dx - hw)


def _openings(p):
    """Signed distance functions (negative inside) of every pierced opening in the tracery, with bounding boxes."""
    def light(xc):
        def f(x, z):
            d = np.maximum(_sd_arch(x, z, xc, p.hwl, p.spring, p.Rl), p.zb - z)
            dz = z - p.spring
            keep = np.minimum(dz - 0.07, np.sqrt((np.abs(x - xc) - 0.115) ** 2 + (dz - 0.07) ** 2) - 0.19)
            keep = np.minimum(keep, np.sqrt((x - xc) ** 2 + (dz - 0.31) ** 2) - 0.15)
            return np.maximum(d, keep)
        return f, (xc - p.hwl, xc + p.hwl, p.zb, p.spring + p.Rl)

    def eye(x, z):
        ax, az = np.abs(x), np.abs(z - p.eye_z)
        lobes = np.minimum(np.sqrt((ax - p.lobe_d) ** 2 + az ** 2), np.sqrt(ax ** 2 + (az - p.lobe_d) ** 2)) - p.lobe_r
        return np.minimum(lobes, np.sqrt(ax ** 2 + az ** 2) - p.lobe_d)

    ops = [light(-p.xcl), light(p.xcl), (eye, (-p.eye_r, p.eye_r, p.eye_z - p.eye_r, p.eye_z + p.eye_r))]
    zz = np.linspace(p.spring + 0.02, p.eye_z - p.eye_r, 200)                # eyelet in the spandrel over the mullion
    g = np.minimum(_sd_arch(0.0, zz, -p.xcl, p.hwl, p.spring, p.Rl), (p.eye_z - zz) - p.eye_r)
    i = int(np.argmax(g))
    p.let_z, p.let_r = float(zz[i]), float(g[i]) - 0.055
    if p.let_r > 0.03:
        ops.append((lambda x, z: np.sqrt(x ** 2 + (z - p.let_z) ** 2) - p.let_r,
                    (-p.let_r, p.let_r, p.let_z - p.let_r, p.let_z + p.let_r)))
    else:
        p.let_r = 0.0
    return ops


def _contours(f, box, h):
    x0, x1, z0, z1 = box[0] - 4 * h, box[1] + 4 * h, box[2] - 4 * h, box[3] + 4 * h
    xs = x0 + np.arange(int((x1 - x0) / h) + 2) * h
    zs = z0 + np.arange(int((z1 - z0) / h) + 2) * h
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    V = f(X, Z)
    ins = V < 0
    pts = {}
    for i, j in zip(*np.nonzero(ins[:-1, :] != ins[1:, :])):
        a, b = V[i, j], V[i + 1, j]
        pts[(0, i, j)] = (float(xs[i] + h * a / (a - b)), float(zs[j]))
    for i, j in zip(*np.nonzero(ins[:, :-1] != ins[:, 1:])):
        a, b = V[i, j], V[i, j + 1]
        pts[(1, i, j)] = (float(xs[i]), float(zs[j] + h * a / (a - b)))
    cnt = ins[:-1, :-1].astype(np.int8) + ins[1:, :-1] + ins[1:, 1:] + ins[:-1, 1:]
    adj = {}
    for i, j in zip(*np.nonzero((cnt > 0) & (cnt < 4))):
        ks = [k for k in ((0, i, j), (1, i + 1, j), (0, i, j + 1), (1, i, j)) if k in pts]
        for a, b in ([(ks[0], ks[1])] if len(ks) == 2 else [(ks[0], ks[1]), (ks[2], ks[3])] if len(ks) == 4 else []):
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    loops, seen = [], set()
    for start in adj:
        if start in seen:
            continue
        loop, prev, cur = [], None, start
        while cur not in seen:
            seen.add(cur)
            loop.append(pts[cur])
            nb = adj[cur]
            nxt = nb[0] if nb[0] != prev else nb[-1]
            prev, cur = cur, nxt
        if len(loop) > 8:
            loops.append(_ccw(loop))
    return loops


def _decimate(loop, tol=1.5e-5, far=0.05):
    out = [loop[0]]
    n = len(loop)
    for i in range(1, n):
        a, b, c = out[-1], loop[i], loop[(i + 1) % n]
        ex, ez = c[0] - a[0], c[1] - a[1]
        length = math.hypot(ex, ez)
        dev = abs(ex * (b[1] - a[1]) - ez * (b[0] - a[0])) / max(length, 1e-9)
        if dev > tol or length > far:
            out.append(b)
    return out


def _tracery_mesh(p, name, mats):
    ops = _openings(p)
    dense, loops = [], []
    for f, box in ops:
        for lp in _contours(f, box, 0.0025):
            dense.extend(lp)
            loops.append(_decimate(lp))
    kd = kdtree.KDTree(len(dense))
    for i, q in enumerate(dense):
        kd.insert((q[0], q[1], 0.0), i)
    kd.balance()

    def outline(x, z):
        return max(float(_sd_arch(x, z, 0.0, p.hwd, p.spring, p.Rd)), p.zb - z)

    front = [(CAV * s, 0.012 + (TH - 0.012) * (1 - math.sqrt(1 - s * s))) for s in (0, 0.22, 0.42, 0.6, 0.74, 0.85, 0.93, 0.98)]
    front += [(CAV + 0.003, TH), (0.072, TH), (0.076, TH - 0.004), (0.092, TH - 0.024), (9.0, TH - 0.024)]   # bar, then a sunk spandrel
    back = [(0.0, 0.012), (CAV * 0.5, 0.026), (CAV * 0.85, 0.05), (CAV + 0.003, TH), (9.0, TH)]

    def height(prof, t):
        for (e0, h0), (e1, h1) in zip(prof, prof[1:]):
            if t <= e1:
                return h0 + (h1 - h0) * (t - e0) / (e1 - e0)
        return prof[-1][1]

    verts, faces = [], []
    for lp in loops:
        n = len(lp)
        samples = []                                                        # (point, unit normal into the stone)
        for i in range(n):
            a, b, c = lp[i - 1], lp[i], lp[(i + 1) % n]
            n0 = Vector((b[1] - a[1], -(b[0] - a[0]))).normalized()
            n1 = Vector((c[1] - b[1], -(c[0] - b[0]))).normalized()
            ang = n0.angle_signed(n1, 0.0)
            turn = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if turn > 0 and abs(ang) > math.radians(22):                    # convex corner of the opening: fan the normals round it
                k = int(abs(ang) / math.radians(12)) + 1
                for j in range(k + 1):
                    samples.append((b, n0.slerp(n1, j / k).normalized()))
            else:
                samples.append((b, (n0 + n1).normalized() if (n0 + n1).length > 1e-6 else n0))
        cols = [(e, h, -1, front) for e, h in reversed(front)] + [(e, h, 1, back) for e, h in back]
        base = len(verts)
        for (pt, nv) in samples:
            def ok(t):
                x, z = pt[0] + nv.x * t, pt[1] + nv.y * t
                return kd.find((x, z, 0.0))[2] >= t - 0.0012 and outline(x, z) <= CAV + 0.02
            lo, hi = 0.0, 0.5
            if not ok(hi):
                for _ in range(13):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if ok(mid) else (lo, mid)
            else:
                lo = hi
            for e, h, sgn, prof in cols:
                t = min(e, lo + 0.0005)
                verts.append((pt[0] + nv.x * t, GY + sgn * height(prof, t), pt[1] + nv.y * t))
        m, k = len(samples), len(cols)
        for i in range(m):
            j = (i + 1) % m
            for c in range(k - 1):
                faces.append((base + i * k + c, base + i * k + c + 1, base + j * k + c + 1, base + j * k + c))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.00004)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=0.00002)
    f0 = max(bm.faces, key=lambda f: f.calc_area() if abs(f.normal.y) > 0.99 and f.calc_center_median().y < GY else 0.0)
    if f0.normal.y > 0:                                                     # room-side faces must look into the room (-y)
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mats["tracery"])
    _finish(me, 35.0)
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    y, z = co[:, 1], co[:, 2]
    grime = np.where(y < GY, 0.95 * np.clip((y - (GY - TH) - 0.002) / 0.04, 0, 1), 0.5)      # hollow chamfers and sunk spandrels
    soot = np.clip((z - p.spring + 0.25) / 1.3, 0, 1) * 0.8
    runs = np.maximum(0.7 * np.clip(1 - (z - p.zb) / 1.1, 0, 1), 0.6 * np.clip(1 - np.abs(z - (p.spring - 0.25)) / 0.35, 0, 1))
    _set_h2w(me, np.stack([grime, soot, runs, np.zeros(n)], 1))
    return me


# ------------------------------------------------------------------------------------------------ glazing layout
WHITES = [(0.76, 0.86, 0.74), (0.87, 0.85, 0.68), (0.78, 0.84, 0.87), (0.85, 0.80, 0.72), (0.70, 0.82, 0.70), (0.83, 0.86, 0.80)]
RUBY, BLUE, AMBER, GREEN, PURPLE, YELLOW = (0.62, 0.03, 0.04), (0.05, 0.13, 0.55), (0.90, 0.52, 0.07), (0.07, 0.40, 0.13), \
    (0.36, 0.08, 0.36), (0.95, 0.80, 0.22)
STRONG = [RUBY, BLUE, AMBER, GREEN, PURPLE]


def _white(rng):
    c = rng.choice(WHITES)
    k = rng.uniform(0.72, 1.05)
    return tuple(min(1.0, v * k) for v in c)


def _shade(c, rng, amt=0.18):
    k = rng.uniform(1 - amt, 1 + amt)
    return tuple(min(1.0, v * k) for v in c)


def _mute(c):
    """Old pot-metal colour as it looks in the small head lights: darker and greyer than the big panels."""
    g = 0.3 * c[0] + 0.5 * c[1] + 0.2 * c[2]
    return tuple(0.62 * (0.75 * v + 0.25 * g) for v in c)


def _light_hull(p, xc, grow=0.002):
    hw, R, zb = p.hwl + grow, p.Rl + grow, p.zs - 0.003
    pts = [(xc - hw + 2 * hw * i / 24, zb) for i in range(24)]
    corner = len(pts)
    k = int((p.spring - zb) / 0.025)
    pts += [(xc + hw, zb + (p.spring - zb) * i / k) for i in range(k)]
    ta = math.acos(p.hwl / R)
    na = int(math.degrees(ta) / 2.0)
    pts += [(xc - p.hwl + R * math.cos(ta * i / na), p.spring + R * math.sin(ta * i / na)) for i in range(na)]
    pts += [(xc + p.hwl - R * math.cos(ta * i / na), p.spring + R * math.sin(ta * i / na)) for i in range(na, 0, -1)]
    pts += [(xc - hw, p.spring - (p.spring - zb) * i / k) for i in range(k)]
    return pts, corner


def _quarries(cells, region, inside, xc, z0, z1, zref, rng, st):
    w, h = st["qw"], st["qh"]
    j0, j1 = int(math.floor((z0 - zref) / h)) - 1, int(math.ceil((z1 - zref) / h)) + 1
    for j in range(2 * j0, 2 * j1 + 1):
        cz = zref + j * h / 2
        for i in range(-4, 5):
            cx = xc + (i + (0.5 if j % 2 else 0.0)) * w
            d = [(cx - w / 2, cz), (cx, cz - h / 2), (cx + w / 2, cz), (cx, cz + h / 2)]
            if cz + h / 2 <= z0 or cz - h / 2 >= z1:
                continue
            if cz - h / 2 < z0:
                d = _clip_half(d, 0, -1, -z0)
            if cz + h / 2 > z1:
                d = _clip_half(d, 0, 1, z1)
            if len(d) >= 3 and not all(inside(x, z) for x, z in d):
                d = _clip_convex(d, region)
            d = _clean(d)
            if len(d) < 3 or _area(d) < 2.5e-5:
                continue
            if st["chequer"] and (i + j // 2) % 2 == 0:
                col = _shade(st["chq"], rng, 0.08)
            elif rng.random() < st["accent"]:
                col = _shade(rng.choice([YELLOW, AMBER, YELLOW, rng.choice(STRONG)]), rng)
            else:
                col = _white(rng)
            cells.append(dict(poly=d, col=col, kind=0))


def _shield(cells, x0, x1, z0, z1, rng, st):
    xc = (x0 + x1) / 2
    sw = 0.62 * (x1 - x0)
    zt = z1 - 0.06
    zm = zt - max(0.04, (zt - z0 - 0.05) - 0.866 * sw)
    left = [(xc - sw / 2, zt), (xc - sw / 2, zm)]
    left += [(xc + sw / 2 + sw * math.cos(a), zm + sw * math.sin(a)) for a in [math.radians(180 + 60 * i / 8) for i in range(1, 8)]]
    base = (xc, zm - 0.866 * sw)
    right = [(2 * xc - x, z) for x, z in reversed(left)]
    shield = left + [base] + right
    metal, colour = rng.choice([YELLOW, (0.9, 0.9, 0.86)]), rng.choice(STRONG)
    other = rng.choice([c for c in STRONG if c != colour])
    kind = rng.choice(["pale", "fess", "quarterly", "chevron", "bend", "chief", "paly"])
    parts = []
    if kind == "pale":
        parts = list(zip(_split(shield, 1, 0, xc), (metal, colour)))
    elif kind == "fess":
        up, dn = _split(shield, 0, -1, -(zm + 0.03)), None
        mid = _split(up[1], 0, -1, -(zm - 0.07)) if len(up) > 1 else []
        parts = [(up[0], colour)] + list(zip(mid, (metal, colour)))
    elif kind == "quarterly":
        for half, cols in zip(_split(shield, 1, 0, xc), ((colour, metal), (metal, colour))):
            parts += list(zip(_split(half, 0, -1, -(zm - 0.01)), cols))
    elif kind == "chevron":
        lh, rh = _split(shield, 1, 0, xc)
        for half, s in ((lh, -1), (rh, 1)):
            a = _split(half, s * 0.7, 0.7, s * 0.7 * xc + 0.7 * (zm + 0.02))           # above / below the upper chevron line
            if len(a) == 2:
                b = _split(a[0], s * 0.7, 0.7, s * 0.7 * xc + 0.7 * (zm - 0.07))
                parts += [(a[1], colour)] + list(zip(b, (colour, metal))) if len(b) == 2 else [(a[0], metal), (a[1], colour)]
            else:
                parts += [(q, colour) for q in a]
    elif kind == "bend":
        a = _split(shield, 0.7, 0.7, 0.7 * xc + 0.7 * (zm + 0.05))
        b = _split(a[0], 0.7, 0.7, 0.7 * xc + 0.7 * (zm - 0.04)) if a else []
        parts = list(zip(b, (colour, metal))) + ([(a[1], colour)] if len(a) > 1 else [])
    elif kind == "chief":
        a = _split(shield, 0, -1, -(zt - 0.085))
        parts = list(zip(a, (other, None)))
        parts = [(a[0], other)] + list(zip(_split(a[1], 1, 0, xc), (metal, colour))) if len(a) > 1 else [(a[0], colour)]
    else:
        q = shield
        cols = [colour, metal, colour, metal]
        for i in range(3):
            a = _split(q, 1, 0, xc - sw / 2 + sw * (i + 1) / 4)
            if len(a) < 2:
                break
            parts.append((a[0], cols[i]))
            q = a[1]
        parts.append((q, cols[len(parts) % 4]))
    for poly, c in parts:
        cells.append(dict(poly=_clean(poly), col=_shade(c, rng, 0.12), kind=0))
    ground = st["ground"]
    for q in _split([(x0, zt), (x1, zt), (x1, z1), (x0, z1)], 1, 0, xc):
        cells.append(dict(poly=q, col=_shade(ground, rng), kind=0))
    ll = [(x0, z0), (xc, z0), base] + right[::-1][:0] + left[::-1] + [(x0, zt)]
    rr = [(xc, z0), (x1, z0), (x1, zt)] + right[::-1] + [base]
    for q in (ll, rr):
        for piece in _split(_ccw(q), 0, -1, -zm):
            cells.append(dict(poly=_clean(piece), col=_shade(ground, rng), kind=0))


def _roundel(cells, x0, x1, z0, z1, rng, st):
    xc, zc = (x0 + x1) / 2, (z0 + z1) / 2
    r, ri = 0.40 * (x1 - x0), 0.25 * (x1 - x0)
    ground, ring, heart = st["ground"], rng.choice([YELLOW, AMBER]), rng.choice(STRONG)

    def arc(rad, a0, a1, k=10):
        return [(xc + rad * math.cos(math.radians(a0 + (a1 - a0) * i / k)), zc + rad * math.sin(math.radians(a0 + (a1 - a0) * i / k)))
                for i in range(k + 1)]

    for q in range(4):
        a0 = 90 * q
        cx, cz = (x1 if q in (0, 3) else x0), (z1 if q in (0, 1) else z0)
        e0 = (xc + (cx - xc) * (1 if q in (0, 2) else 0), zc + (cz - zc) * (0 if q in (0, 2) else 1))
        e1 = (xc + (cx - xc) * (0 if q in (0, 2) else 1), zc + (cz - zc) * (1 if q in (0, 2) else 0))
        cells.append(dict(poly=_clean(_ccw([e0, (cx, cz), e1] + arc(r, a0 + 90, a0))), col=_shade(ground, rng), kind=0))
        for s in range(2):
            b0 = a0 + 45 * s
            cells.append(dict(poly=_ccw(arc(r, b0, b0 + 45, 6) + arc(ri, b0 + 45, b0, 6)), col=_shade(ring if s == q % 2 else (0.88, 0.88, 0.84), rng, 0.1), kind=0))
    inner = arc(ri, 0, 360, 36)[:-1]
    for i, half in enumerate(_split(inner, 0.7, 0.7, 0.7 * xc + 0.7 * zc)):
        cells.append(dict(poly=_clean(half), col=_shade(heart if i == 0 else rng.choice([c for c in STRONG if c != heart]), rng, 0.1), kind=0))


def _glazing(p, rng, st):
    """Every piece of glass in one window as a list of cells: polygon in (x, z), colour, kind (0 old, 1 new plain, 2 gone)."""
    cells = []
    for li, xc in enumerate((-p.xcl, p.xcl)):
        hull, corner = _light_hull(p, xc)
        bw = st["border"]
        region = hull
        if bw:
            inner = _inset(hull, bw)
            if inner:
                region = inner
                brk = sorted(set(list(range(0, len(hull), 5)) + [0, corner]))
                seq = st["border_cols"]
                for n, (i0, i1) in enumerate(zip(brk, brk[1:] + [len(hull)])):
                    idx = [i % len(hull) for i in range(i0, i1 + 1)]
                    poly = _clean([hull[i] for i in idx] + [inner[i] for i in reversed(idx)])
                    c = seq[n % len(seq)]
                    cells.append(dict(poly=poly, col=_shade(c, rng, 0.15) if c else _white(rng), kind=0))
        hw_i, R_i, zb_i = p.hwl + 0.002 - bw - 0.0015, p.Rl + 0.002 - bw - 0.0015, p.zs - 0.003 + bw + 0.0015

        def inside(x, z, xc=xc, hw_i=hw_i, R_i=R_i, zb_i=zb_i):
            return z > zb_i and float(_sd_arch(x, z, xc, hw_i, p.spring, R_i)) < 0

        x0, x1 = xc - (p.hwl + 0.002 - bw), xc + (p.hwl + 0.002 - bw)
        edges = [p.zs - 0.003 + bw] + p.bars + [p.spring + p.Rl]
        for bi, (z0, z1) in enumerate(zip(edges, edges[1:])):
            what = st["bands"][li].get(bi)
            if what == "shield":
                _shield(cells, x0, x1, z0, z1, rng, st)
            elif what == "roundel":
                _roundel(cells, x0, x1, z0, z1, rng, st)
            else:
                _quarries(cells, region, inside, xc, z0, z1, p.bars[0], rng, st)
    # the quatrefoil eye: a heart and four petals, leads on the diagonals behind the cusps
    R = p.eye_r + 0.002
    if st["eye"] == "petals":
        ri = 0.3 * R
        heart, petal = st["eye_cols"]
        cells.append(dict(poly=[(ri * math.cos(math.radians(a)), p.eye_z + ri * math.sin(math.radians(a))) for a in range(0, 360, 15)],
                          col=_mute(_shade(heart, rng, 0.1)), kind=0))
        rm = 0.66 * R

        def sector(r0, r1, a0, a1):
            k = max(4, int((a1 - a0) / 6))
            out = [(r1 * math.cos(math.radians(a0 + (a1 - a0) * i / k)), p.eye_z + r1 * math.sin(math.radians(a0 + (a1 - a0) * i / k))) for i in range(k + 1)]
            inn = [(r0 * math.cos(math.radians(a1 - (a1 - a0) * i / k)), p.eye_z + r0 * math.sin(math.radians(a1 - (a1 - a0) * i / k))) for i in range(k + 1)]
            return out + inn

        for q in range(4):                                                  # each petal in three pieces so its leads show in the lobe
            a0 = 45 + 90 * q
            c = petal[q % len(petal)]
            cells.append(dict(poly=sector(ri, rm, a0, a0 + 90), col=_mute(_shade(c, rng, 0.12)), kind=0))
            cells.append(dict(poly=sector(rm, R, a0, a0 + 45), col=_mute(_shade(c, rng, 0.2)), kind=0))
            cells.append(dict(poly=sector(rm, R, a0 + 45, a0 + 90), col=_mute(_shade(rng.choice([c, c, WHITES[0]]), rng, 0.2)), kind=0))
    else:
        circ = [(R * math.cos(math.radians(a)), p.eye_z + R * math.sin(math.radians(a))) for a in range(0, 360, 6)]
        _quarries(cells, circ, lambda x, z: math.hypot(x, z - p.eye_z) < R - 0.002, 0.0, p.eye_z - R, p.eye_z + R, p.eye_z, rng, st)
    if p.let_r:
        r = p.let_r + 0.002
        cells.append(dict(poly=[(r * math.cos(math.radians(a)), p.let_z + r * math.sin(math.radians(a))) for a in range(0, 360, 20)],
                          col=_mute(_shade(st["let_col"], rng, 0.1)), kind=0))
    # damage: patches reglazed in plain modern glass, cracked quarries, the odd pane gone altogether
    cents = [_centroid(c["poly"]) for c in cells]
    for _ in range(st["patches"]):
        cx, cz = cents[rng.randrange(len(cells))]
        rad = rng.uniform(0.07, 0.17)
        for c, (x, z) in zip(cells, cents):
            if math.hypot(x - cx, z - cz) < rad:
                c["kind"], c["col"] = 1, (0.93, 0.95, 0.94)
    for _ in range(st["cracks"]):
        cells[rng.randrange(len(cells))]["crack"] = True
    for _ in range(st["gone"]):
        cells[rng.randrange(len(cells))]["kind"] = 2
    return cells


def _style(rng, n):
    """What one window's glazing is made of: ten layouts for the ten windows, so no two match."""
    st = dict(qw=rng.choice([0.099, 0.105, 0.112]), qh=rng.choice([0.150, 0.158, 0.166]), chequer=False, chq=(0.8, 0.85, 0.62),
              accent=0.02, border=0.0, border_cols=[None], bands=[{}, {}], eye="petals",
              eye_cols=(rng.choice([RUBY, AMBER, BLUE]), [rng.choice([BLUE, GREEN, RUBY]), rng.choice([YELLOW, AMBER, (0.85, 0.87, 0.8)])]),
              let_col=rng.choice(STRONG), ground=rng.choice([BLUE, RUBY, GREEN, (0.8, 0.84, 0.78)]),
              patches=rng.randint(1, 3), cracks=rng.randint(3, 9), gone=rng.choice([0, 0, 1, 1, 2]))
    straw, green = (0.86, 0.82, 0.55), (0.62, 0.8, 0.66)
    layouts = [
        dict(border=0.045, border_cols=[rng.choice([GREEN, PURPLE, BLUE]), None], bands=[{1: "roundel", 3: "shield"}] * 2),   # stacked devices
        dict(accent=0.045, patches=rng.randint(3, 5), cracks=rng.randint(8, 14), eye="quarries"),                            # plain, much mended
        dict(border=0.04, border_cols=[None, YELLOW, None, None], bands=[{3: "roundel"}] * 2),                               # roundels, white border
        dict(chequer=True, chq=straw, bands=[{2: "shield"}, {}], qw=0.112, qh=0.166),                                        # chequer, one shield
        dict(border=0.045, border_cols=[BLUE, None, None], bands=[{3: "shield"}, {1: "shield"}], qw=0.099, qh=0.150),        # shields staggered
        dict(chequer=True, chq=green, eye="quarries", qw=0.099, qh=0.158, accent=0.0),                                       # green chequer only
        dict(border=0.045, border_cols=[rng.choice([RUBY, BLUE]), None, rng.choice([AMBER, YELLOW]), None], bands=[{2: "shield"}] * 2),
        dict(bands=[{2: "roundel"}] * 2, accent=0.03, qw=0.112, qh=0.150),                                                   # roundels, no border
        dict(border=0.04, border_cols=[PURPLE, YELLOW], bands=[{1: "shield", 2: "shield"}] * 2, qw=0.105, qh=0.166),         # shields in pairs
        dict(chequer=True, chq=straw, border=0.045, border_cols=[None, RUBY, None], bands=[{}, {3: "roundel"}], eye="quarries", qw=0.105, qh=0.150),
    ]
    st.update(layouts[n % 10])
    return st


def _glass_and_lead(p, cells, rng, names, mats):
    gv, gf, tint, edge, rnd, old = [], [], [], [], [], []
    lv, lf = [], []
    rings_d = [(0.0, 0.0034), (0.0017, 0.0031), (0.0034, 0.0021), (0.0044, 0.0002)]      # came profile: inset, height off the glass
    for c in cells:
        poly = _ccw(_clean(c["poly"]))
        if len(poly) < 3:
            continue
        rings = [poly] + [_inset(poly, d) for d, _ in rings_d[1:]]
        if any(r is None for r in rings) or _area(rings[-1]) < 1e-5:                    # too small for glass: solid lead
            for sgn in (-1, 1):
                b = len(lv)
                lv.extend((x, GY + sgn * 0.0032, z) for x, z in poly)
                lf.append(tuple(range(b, b + len(poly))) if sgn < 0 else tuple(range(b + len(poly) - 1, b - 1, -1)))
            continue
        n = len(poly)
        for sgn in (-1, 1):
            b = len(lv)
            for r, (_, h) in zip(rings, rings_d):
                lv.extend((x, GY + sgn * h, z) for x, z in r)
            for k in range(len(rings) - 1):
                for i in range(n):
                    j = (i + 1) % n
                    q = (b + k * n + i, b + k * n + j, b + (k + 1) * n + j, b + (k + 1) * n + i)
                    lf.append(q if sgn < 0 else q[::-1])
        if c["kind"] == 2:
            continue
        pane = _inset(poly, 0.0015) or poly
        pieces = [pane]
        if c.get("crack"):
            cx, cz = _centroid(pane)
            a = rng.uniform(0, math.pi)
            nx, nz = math.cos(a), math.sin(a)
            d = nx * (cx + rng.uniform(-0.012, 0.012)) + nz * (cz + rng.uniform(-0.012, 0.012))
            pieces = [_clean(q) for q in _split(pane, nx, nz, d)]
            if c["kind"] == 0 and len(pieces) == 2 and rng.random() < 0.5:              # a second break across one half
                cx2, cz2 = _centroid(pieces[0])
                more = [_clean(q) for q in _split(pieces[0], -nz, nx, -nz * cx2 + nx * cz2)]
                pieces = more + pieces[1:]
            pieces = [q for q in pieces if len(q) >= 3]
        is_old = 0.0 if c["kind"] == 1 else 1.0
        tilt = 0.004 if c["kind"] == 1 else 0.014
        for q in pieces:
            cx, cz = _centroid(q)
            ta, tb, off, rv = rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), rng.uniform(-0.0004, 0.0004), rng.random()
            inner = _inset(q, 0.017)
            b = len(gv)
            for ring, e in ((q, 1.0), (inner, 0.0)):
                if ring is None:
                    continue
                for x, z in ring:
                    gv.append((x, GY + off + ta * (x - cx) + tb * (z - cz), z))
                    tint.append(c["col"])
                    edge.append(e)
                    rnd.append(rv)
                    old.append(is_old)
            m = len(q)
            if inner is None:
                gf.append(tuple(range(b, b + m)))
            else:
                gf.extend((b + i, b + (i + 1) % m, b + m + (i + 1) % m, b + m + i) for i in range(m))
                gf.append(tuple(range(b + m, b + 2 * m)))
    gm = bpy.data.meshes.new(names[0])
    gm.from_pydata(gv, [], gf)
    ca = gm.color_attributes.new("h2_tint", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", [v for c in tint for v in (*c, 1.0)])
    for nm, data in (("h2_edge", edge), ("h2_rnd", rnd), ("h2_old", old)):
        gm.attributes.new(nm, "FLOAT", "POINT").data.foreach_set("value", data)
    gm.materials.append(mats["glass"])
    gm.update()
    lm = bpy.data.meshes.new(names[1])
    lm.from_pydata(lv, [], lf)
    bm = bmesh.new()
    bm.from_mesh(lm)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.00003)
    bm.to_mesh(lm)
    bm.free()
    lm.materials.append(mats["lead"])
    return gm, _finish(lm, 55.0)


# ------------------------------------------------------------------------------------------------ ironwork
def _iron_mesh(p, name, mats):
    rng = random.Random(5)
    v, f, mi = [], [], []
    yb, rad = GY - 0.0034 - 0.0075, 0.0072

    def tube(path, r, sides, mat):
        base = len(v)
        for i, c in enumerate(path):
            c = Vector(c)
            t = (Vector(path[min(i + 1, len(path) - 1)]) - Vector(path[max(i - 1, 0)])).normalized()
            u = t.cross(Vector((0, 0, 1)))
            u = u.normalized() if u.length > 1e-4 else Vector((1, 0, 0))
            w = t.cross(u)
            rr = r * (1 + rng.uniform(-0.05, 0.05))
            v.extend(tuple(c + (u * math.cos(2 * math.pi * s / sides) + w * math.sin(2 * math.pi * s / sides)) * rr) for s in range(sides))
        for i in range(len(path) - 1):
            for s in range(sides):
                t2 = (s + 1) % sides
                f.append((base + i * sides + s, base + i * sides + t2, base + (i + 1) * sides + t2, base + (i + 1) * sides + s))
                mi.append(mat)

    for z in p.bars:
        x0, x1 = -p.hwd - 0.03, p.hwd + 0.03
        k = 40
        tube([(x0 + (x1 - x0) * i / k, yb + rng.uniform(-0.0006, 0.0006), z + rng.uniform(-0.0006, 0.0006)) for i in range(k + 1)], rad, 10, 0)
        for sgn in (-1, 1):                                                 # lead ties twisted round the bar
            for fx in (0.18, 0.5, 0.82):
                tx = sgn * (p.mull + 2 * p.hwl * fx) + rng.uniform(-0.02, 0.02)
                loop = [(tx + 0.004 * a / 6.3, yb + (rad + 0.0016) * math.cos(a), z + (rad + 0.0016) * math.sin(a))
                        for a in [0.5 + 5.6 * i / 14 for i in range(15)]]
                loop += [(tx + 0.004 + 0.003 * i, yb + rad + 0.002 + 0.0015 * i, z + 0.004 + 0.004 * i) for i in range(1, 4)]
                tube(loop, 0.0014, 5, 1)
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.materials.append(mats["iron"])
    me.materials.append(mats["lead"])
    me.polygons.foreach_set("material_index", mi)
    return _finish(me, 60.0)


# ------------------------------------------------------------------------------------------------ cobwebs
def _tube(v, f, path, r, sides=4):
    base = len(v)
    for i, c in enumerate(path):
        t = (path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)])
        t = t.normalized() if t.length > 1e-9 else Vector((0, 0, 1))
        u = t.cross(Vector((0, 0, 1)))
        u = u.normalized() if u.length > 1e-4 else Vector((1, 0, 0))
        w = t.cross(u)
        v.extend(tuple(c + (u * math.cos(2 * math.pi * k / sides) + w * math.sin(2 * math.pi * k / sides)) * r) for k in range(sides))
    for i in range(len(path) - 1):
        for k in range(sides):
            k2 = (k + 1) % sides
            f.append((base + i * sides + k, base + i * sides + k2, base + (i + 1) * sides + k2, base + (i + 1) * sides + k))
    return len(v) - base


def _web_mesh(p, rng, name, mats):
    """Dusty old webs: sagging sheets, each held by real threads, most of them in the upper corners of the lights."""
    slope = (p.zs - p.sill) / (GY - 0.012)
    fy = GY - TH - 0.003                                                    # just clear of the tracery face

    def jamb(sgn, y, z):                                                    # a point on the splayed reveal
        return Vector((sgn * (p.hw - 0.33 * y - 0.003), y, z))

    def sill(x, y):
        return Vector((x, y, p.sill + slope * y + 0.003))

    def soffit(x, y):
        return Vector((x, y, p.spring + math.sqrt(max(0.0, (p.R - 0.33 * y - 0.004) ** 2 - (abs(x) + p.a) ** 2))))

    high, low = [], []
    u = rng.uniform
    for sgn in (-1, 1):
        xc = sgn * p.xcl
        for side in (-1, 1):                                                # across each upper corner of each light head
            high.append((Vector((xc + side * u(0.2, 0.27), fy, p.spring + u(0.0, 0.1))), Vector((xc + side * u(0.0, 0.06), fy, p.spring + u(0.4, 0.5))),
                         Vector((xc + side * u(0.05, 0.15), GY - 0.014, p.spring + u(0.12, 0.25))), 0.02))
        high.append((Vector((xc - 0.2, fy, p.spring + 0.17)), Vector((xc + u(-0.04, 0.04), fy, p.spring + 0.47)),
                     Vector((xc + 0.2, fy, p.spring + u(0.1, 0.22))), 0.03))
        for zb in p.bars[3:]:                                               # top two saddle bars, against jamb and mullion
            for edge, inward in ((sgn * (p.hwd - 0.004), -sgn), (sgn * (p.mull + 0.004), sgn)):
                high.append((Vector((edge, GY - 0.06, zb + u(0.12, 0.3))), Vector((edge + inward * 0.006, GY - 0.014, zb + 0.004)),
                             Vector((edge + inward * u(0.14, 0.3), GY - 0.014, zb + 0.008)), 0.012))
        xq = sgn * u(0.2, 0.5)
        high.append((soffit(xq, 0.12), soffit(xq * 0.2, 0.42), soffit(sgn * 0.6, 0.38), 0.07))
        high.append((soffit(sgn * 0.45, 0.47), Vector((sgn * 0.42, fy, p.spring + 0.75)), Vector((sgn * 0.1, fy, p.eye_z + p.eye_r + 0.06)), 0.04))
        low.append((jamb(sgn, u(0.1, 0.2), p.sill + u(0.3, 0.5)), jamb(sgn, 0.42, p.sill + slope * 0.42 + 0.01),
                    sill(sgn * u(0.3, 0.5), u(0.2, 0.36)), 0.03))
    high.append((soffit(-0.3, 0.2), soffit(0.0, 0.06), soffit(0.32, 0.3), 0.1))
    high.append((Vector((-0.2, fy, p.eye_z + 0.05)), Vector((0.02, fy, p.eye_z + p.eye_r - 0.02)), Vector((0.2, fy, p.eye_z - 0.03)), 0.025))
    rng.shuffle(high)
    chosen = high[:rng.randint(7, 10)] + ([rng.choice(low)] if rng.random() < 0.6 else [])
    v, f, uv, fade, thr = [], [], [], [], []
    n = 14
    for a, b, c, sag in chosen:
        base = len(v)
        idx, pts = {}, {}
        for i in range(n + 1):
            for j in range(n + 1 - i):
                s, t = i / n, j / n
                pt = a * (1 - s - t) + b * s + c * t
                w = 4 * min(s, t, 1 - s - t)                                 # 0 on the edges, about 1 in the middle
                hang = min(1.0, 1.6 * (1 - max(s, t, 1 - s - t)))           # 0 only at the three fixings, so the edges sag too
                nz = noise.noise(Vector((s * 5.0 + base, t * 5.0, 0.3 * base)))
                pt.z -= sag * hang * (0.85 + 0.3 * nz)
                pt.y -= 0.25 * sag * hang * (0.5 + 0.5 * nz)
                idx[(i, j)], pts[(i, j)] = len(v), pt
                v.append(tuple(pt))
                uv.append((s * 3 + base * 0.01, t * 3 + base * 0.013, 0.0))
                fade.append((0.55 if sag >= 0.07 else 1.0) * (0.3 + 0.7 * min(1.0, max(0.0, w) * 1.5) ** 0.7) * max(0.0, min(1.0, 0.68 + 1.4 * nz)))
                thr.append(0.0)
        for i in range(n):
            for j in range(n - i):
                f.append((idx[(i, j)], idx[(i + 1, j)], idx[(i, j + 1)]))
                if j < n - i - 1:
                    f.append((idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]))
        lines = [[pts[(i, 0)] for i in range(n + 1)], [pts[(0, j)] for j in range(n + 1)], [pts[(i, n - i)] for i in range(n + 1)]]
        for _ in range(rng.randint(2, 3)):                                  # threads through the sheet, both ways
            i = rng.randint(2, n - 3)
            lines.append([pts[(i, j)] for j in range(n + 1 - i)])
            j = rng.randint(2, n - 3)
            lines.append([pts[(i, j)] for i in range(n + 1 - j)])
        for _ in range(rng.randint(1, 3)):                                  # loose ends hanging with dust on them
            i = rng.randint(1, n - 2)
            q = pts[(i, rng.randint(0, n - i))]
            ln, dx = u(0.04, 0.16), u(-0.02, 0.02)
            lines.append([q + Vector((dx * (k / 6) ** 2, -0.01 * (k / 6), -ln * k / 6)) for k in range(7)])
        for path in lines:
            m = _tube(v, f, path, rng.uniform(0.0005, 0.0009))
            uv.extend([(0.0, 0.0, 0.0)] * m)
            fade.extend([1.0] * m)
            thr.extend([1.0] * m)
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.attributes.new("h2_web", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", [x for q in uv for x in q])
    me.attributes.new("h2_fade", "FLOAT", "POINT").data.foreach_set("value", fade)
    me.attributes.new("h2_thr", "FLOAT", "POINT").data.foreach_set("value", thr)
    me.materials.append(mats["web"])
    return _finish(me, 180.0)


# ------------------------------------------------------------------------------------------------ test-only wall
def _test_wall(spec, p):
    sc = bpy.context.scene.collection
    m = bpy.data.materials.new("T_wall")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.11, 0.105, 0.095, 1)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    for side in (1, -1):
        bm = bmesh.new()
        loops = [[(spec.X0 - 1, 0), (spec.X1 + 1, 0), (spec.X1 + 1, spec.EAVE), (spec.X0 - 1, spec.EAVE)]]
        r = spec.ROUGH
        for b in spec.WINDOW_BAYS[side]:
            cx = spec.bay_centre(b)
            ta = math.acos(p.a / (p.R + r))
            lp = [(cx - p.hw - r, p.sill - r), (cx + p.hw + r, p.sill - r)]
            lp += [(cx - p.a + (p.R + r) * math.cos(ta * i / 16), p.spring + (p.R + r) * math.sin(ta * i / 16)) for i in range(17)]
            lp += [(cx + p.a - (p.R + r) * math.cos(ta * i / 16), p.spring + (p.R + r) * math.sin(ta * i / 16)) for i in range(15, -1, -1)]
            loops.append(lp)
        edges = []
        y = spec.Y1 if side > 0 else spec.Y0
        for lp in loops:
            vs = [bm.verts.new((x, y, z)) for x, z in lp]
            edges += [bm.edges.new((vs[i], vs[(i + 1) % len(vs)])) for i in range(len(vs))]
        bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=edges)
        me = bpy.data.meshes.new("T_wall")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(m)
        ob = bpy.data.objects.new("T_wall", me)
        sol = ob.modifiers.new("s", "SOLIDIFY")
        sol.thickness, sol.offset = spec.WALL_T, 0.0
        ob.location.y = side * spec.WALL_T / 2
        sc.objects.link(ob)
    me = bpy.data.meshes.new("T_floor")
    me.from_pydata([(spec.X0, spec.Y0, 0), (spec.X1, spec.Y0, 0), (spec.X1, spec.Y1, 0), (spec.X0, spec.Y1, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(m)
    sc.objects.link(bpy.data.objects.new("T_floor", me))



def _test_haze(spec):
    bpy.data.lights["T_Moon"].energy = 8.0
    bpy.ops.mesh.primitive_cube_add(size=1)
    box = bpy.context.active_object
    box.name = "T_haze"
    box.scale = (spec.L, spec.W, spec.EAVE)
    box.location = (0, 0, spec.EAVE / 2)
    hm, nt, out = _nt("T_haze")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Density"].default_value = float(os.environ["HALL2_WINDOWS_TEST_HAZE"])
    nt.links.new(vol.outputs[0], out.inputs["Volume"])
    box.data.materials.append(hm)


# ------------------------------------------------------------------------------------------------ build
def build(col, spec):
    p = _params(spec)
    mats = _materials()
    stone = [_stone_mesh(p, 11 + 12 * i, f"{PRE}Stone_{'ABC'[i]}", mats) for i in range(3)]
    tracery = _tracery_mesh(p, PRE + "Tracery", mats)
    iron = _iron_mesh(p, PRE + "Iron", mats)
    n = 0
    for side in (1, -1):
        for b in spec.WINDOW_BAYS[side]:
            tag = f"{'N' if side > 0 else 'S'}{b}"
            mat = Matrix.Translation((spec.bay_centre(b), spec.Y1 if side > 0 else spec.Y0, 0.0))
            if side < 0:
                mat = mat @ Matrix.Rotation(math.pi, 4, "Z")
            rng = random.Random(7919 * (n + 1))
            cells = _glazing(p, rng, _style(rng, n))
            gm, lm = _glass_and_lead(p, cells, rng, (f"{PRE}{tag}_Glass", f"{PRE}{tag}_Lead"), mats)
            _obj(f"{PRE}{tag}_Stone", stone[n % 3], col, mat)
            _obj(f"{PRE}{tag}_Tracery", tracery, col, mat)
            _obj(f"{PRE}{tag}_Iron", iron, col, mat)
            _obj(f"{PRE}{tag}_Glass", gm, col, mat)
            _obj(f"{PRE}{tag}_Lead", lm, col, mat)
            _obj(f"{PRE}{tag}_Web", _web_mesh(p, rng, f"{PRE}{tag}_Web", mats), col, mat)
            n += 1
    if os.environ.get("HALL2_WINDOWS_TEST_WALL") == "masonry":             # test only: stand in the real walls
        import masonry
        c2 = bpy.data.collections.new("T_masonry")
        bpy.context.scene.collection.children.link(c2)
        masonry.build(c2, spec)
        fl = bpy.data.meshes.new("T_floor")
        fl.from_pydata([(spec.X0, spec.Y0, 0), (spec.X1, spec.Y0, 0), (spec.X1, spec.Y1, 0), (spec.X0, spec.Y1, 0)], [], [(0, 1, 2, 3)])
        bpy.context.scene.collection.objects.link(bpy.data.objects.new("T_floor", fl))
    elif os.environ.get("HALL2_WINDOWS_TEST_WALL"):
        _test_wall(spec, p)
    if os.environ.get("HALL2_WINDOWS_TEST_HAZE"):
        _test_haze(spec)
    if os.environ.get("HALL2_WINDOWS_TEST_SKY"):                           # test only: a bright sky behind the glass
        bpy.context.scene.world.node_tree.nodes["Background"].inputs[1].default_value = float(os.environ["HALL2_WINDOWS_TEST_SKY"])
