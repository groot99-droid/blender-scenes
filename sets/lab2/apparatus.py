"""LAB2 apparatus: the galvanic apparatus of Frankenstein's laboratory (terminals, coils, resonators, spark ladder, generator,
switch wall, Leyden battery, cables, arcs).  Everything is built in code; one object per material per assembly."""
import bpy, bmesh, math, random, time, traceback
import numpy as np
from mathutils import Matrix, Vector
from setkit import core, mats, timber, metal

PFX = "LAB2_Apparatus_"
FL = -0.008


def polar(a, r, z=0.0):
    a = math.radians(a)
    return (r * math.cos(a), r * math.sin(a), z)


def facing(a):
    a = math.radians(a)
    return (-math.cos(a), -math.sin(a), 0.0)


TERMS = ((0.2, 2.3), (0.2, -2.3))
SPH_Z = 3.52
SPH_R = 0.38
COILS = ((30.0, 4.7, 2.6), (45.0, 4.6, 2.95), (60.0, 4.7, 3.3))
RESON = ((330.0, 4.85), (120.0, 4.6))
LADDER = (345.0, 4.3)
GEN = (160.0, 3.7)
SWB = dict(angle=225.0, width=2.2, z0=0.7, z1=3.3)
LEYD = (292.0, 5.3)
LUGS = ((1.25, 0.6, 1.0), (1.25, -0.6, 1.0))

LIGHTS = [
    ("Arc_Hero", (0.2, 0.0, 3.5), 1600.0, (0.6, 0.78, 1.0), 0.25),
    ("Arc_Ladder", (polar(345, 4.05)[0], polar(345, 4.05)[1], 1.35), 260.0, (0.6, 0.78, 1.0), 0.15),
    ("Arc_Res1", (polar(330, 4.85)[0], polar(330, 4.85)[1], 2.9), 70.0, (0.6, 0.78, 1.0), 0.1),
    ("Arc_Res2", (polar(120, 4.6)[0], polar(120, 4.6)[1], 2.9), 40.0, (0.6, 0.78, 1.0), 0.1),
]

_sw = polar(225, 6.2)
_sn = facing(225)
_cp = polar(45, 4.6)
_lb = polar(292, 5.3)
TEST_VIEWS = [
    ((-3.2, -3.3, 1.9), (1.2, 1.2, 2.2), 17),                                   # wide: the room's south-west side to the apparatus
    ((-0.9, -1.8, 1.9), (1.6, 3.0, 2.0), 20),                                   # medium: terminals and coil bank from by the table
    ((-0.5, 1.45, 1.35), (0.2, 2.3, 1.1), 28),                                  # close: terminal foot and sheds
    ((_cp[0] - 0.85, _cp[1] - 0.85, 1.7), (_cp[0], _cp[1], 1.55), 30),         # close: the middle induction coil
    ((_sw[0] + _sn[0] * 2.0, _sw[1] + _sn[1] * 2.0, 1.8), (_sw[0] + _sn[0] * 0.2, _sw[1] + _sn[1] * 0.2, 2.0), 24),   # the switch wall, whole
    ((_lb[0] - 0.4, _lb[1] + 0.95, 1.35), (_lb[0] + 0.1, _lb[1], 1.02), 30),   # close: the Leyden jars
    ((-0.6, -1.0, 3.15), (0.2, 0.3, 3.55), 30),                                 # close: the hero arc
    ((polar(345, 4.3)[0] - 1.1, polar(345, 4.3)[1] + 0.2, 1.3), (polar(345, 4.3)[0], polar(345, 4.3)[1], 1.35), 28),   # spark ladder
    ((polar(160, 3.7)[0] + 2.0, polar(160, 3.7)[1] - 1.6, 1.7), (polar(160, 3.7)[0], polar(160, 3.7)[1] + 0.6, 0.7), 24),   # generator
    ((_sw[0] + _sn[0] * 0.95 - _sn[1] * 0.0, _sw[1] + _sn[1] * 0.95, 2.45), (_sw[0] + _sn[0] * 0.2, _sw[1] + _sn[1] * 0.2, 2.8), 30),   # close: dials and lamps
    ((_sw[0] + _sn[0] * 0.9 + _sn[1] * 0.3, _sw[1] + _sn[1] * 0.9 - _sn[0] * 0.3, 1.55), (_sw[0] + _sn[0] * 0.2, _sw[1] + _sn[1] * 0.2, 1.4), 30),   # close: knife switches and lever
    ((2.35, 1.9, 0.9), (1.45, 0.85, 0.55), 26),                                 # close: cables rising to the table lug
    ((-1.4, 1.6, 0.9), (0.2, 2.3, 0.6), 22),
    ((polar(330, 4.85)[0] - 1.0, polar(330, 4.85)[1] + 0.9, 2.2), (polar(330, 4.85)[0], polar(330, 4.85)[1], 2.35), 30),   # close: resonator toroid
    ((_sw[0] + _sn[0] * 1.1 + _sn[1] * 1.0, _sw[1] + _sn[1] * 1.1 - _sn[0] * 1.0, 0.8), (_sw[0] + _sn[0] * 0.2 - _sn[1] * 0.9, _sw[1] + _sn[1] * 0.2 + _sn[0] * 0.9, 0.35), 26),   # close: cable run and cleats at the foot of the switch wall
    ((polar(160, 3.7)[0] - 0.4, polar(160, 3.7)[1] + 3.0, 1.2), (polar(160, 3.7)[0] - 0.2, polar(160, 3.7)[1] + 1.9, 0.5), 26),   # close: dynamo end of the generator
    ((polar(120, 4.6)[0] + 1.0, polar(120, 4.6)[1] - 0.7, 0.9), (polar(120, 4.6)[0], polar(120, 4.6)[1], 0.6), 28),   # close: resonator primary,                                    # cable and terminal foot
    ((polar(330, 4.85)[0] - 1.0, polar(330, 4.85)[1] + 0.9, 2.55), (polar(330, 4.85)[0], polar(330, 4.85)[1], 2.95), 30),   # close: resonator arcs
]


# ------------------------------------------------------------------------------------------------ materials
def mk(name, base, metal=0.0, rough=0.5, var=0.35, scale=4.0, patina=None, pat=0.0, dust=0.0, bump=0.12, bscale=90.0,
       coat=0.0, scorch=False, emit=None, emit_s=0.0, grain=None, soot=0.0, glow_mix=None, grime=0.0, grime_col=(0.012, 0.01, 0.008)):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, Lk = nt.nodes, nt.links.new
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    bs = N.new('ShaderNodeBsdfPrincipled')
    tc = N.new('ShaderNodeTexCoord')
    vec = tc.outputs['Object']
    if grain:
        mp = N.new('ShaderNodeMapping')
        mp.inputs['Scale'].default_value = grain
        Lk(vec, mp.inputs['Vector'])
        vec = mp.outputs['Vector']

    def noise(sc, det=7, rg=0.55, v=None):
        n = N.new('ShaderNodeTexNoise')
        n.inputs['Scale'].default_value = sc
        n.inputs['Detail'].default_value = det
        n.inputs['Roughness'].default_value = rg
        Lk(v or vec, n.inputs['Vector'])
        return n.outputs['Fac']

    def ramp(fac, a, b, pa=0.3, pb=0.75):
        r = N.new('ShaderNodeValToRGB')
        r.color_ramp.elements[0].position = pa
        r.color_ramp.elements[1].position = pb
        r.color_ramp.elements[0].color = (*a, 1.0) if len(a) == 3 else a
        r.color_ramp.elements[1].color = (*b, 1.0) if len(b) == 3 else b
        Lk(fac, r.inputs['Fac'])
        return r.outputs['Color']

    def mix(fac, a, b):
        x = N.new('ShaderNodeMix')
        x.data_type = 'RGBA'
        Lk(fac, x.inputs[0])
        for i, s in ((6, a), (7, b)):
            if isinstance(s, (tuple, list)):
                x.inputs[i].default_value = (*s, 1.0)
            else:
                Lk(s, x.inputs[i])
        return x.outputs[2]

    n1 = noise(scale, 7)
    col = ramp(n1, tuple(c * (1 - var) for c in base), tuple(min(1.0, c * (1 + var * 0.6)) for c in base))
    if patina and pat > 0:
        n2 = noise(scale * 1.6 + 1.7, 8, 0.65)
        mk_ = N.new('ShaderNodeMapRange')
        Lk(n2, mk_.inputs['Value'])
        mk_.inputs['From Min'].default_value = 0.7 - 0.45 * pat
        mk_.inputs['From Max'].default_value = 0.8
        col = mix(mk_.outputs['Result'], col, patina)
    if soot > 0:
        sp = N.new('ShaderNodeSeparateXYZ')
        Lk(vec if not grain else tc.outputs['Object'], sp.inputs['Vector'])
        mr = N.new('ShaderNodeMapRange')
        Lk(sp.outputs['Z'], mr.inputs['Value'])
        mr.inputs['From Min'].default_value = 1.5
        mr.inputs['From Max'].default_value = 3.6
        mr.inputs['To Max'].default_value = soot
        mu = N.new('ShaderNodeMath')
        mu.operation = 'MULTIPLY'
        Lk(mr.outputs['Result'], mu.inputs[0])
        Lk(noise(9, 5), mu.inputs[1])
        mu.use_clamp = True
        col = mix(mu.outputs[0], col, (0.025, 0.02, 0.018))
    if dust > 0:
        ge = N.new('ShaderNodeNewGeometry')
        sp2 = N.new('ShaderNodeSeparateXYZ')
        Lk(ge.outputs['Normal'], sp2.inputs['Vector'])
        mr2 = N.new('ShaderNodeMapRange')
        Lk(sp2.outputs['Z'], mr2.inputs['Value'])
        mr2.inputs['From Min'].default_value = 0.35
        mr2.inputs['From Max'].default_value = 0.95
        mr2.inputs['To Max'].default_value = dust
        mu2 = N.new('ShaderNodeMath')
        mu2.operation = 'MULTIPLY'
        Lk(mr2.outputs['Result'], mu2.inputs[0])
        Lk(noise(14, 4), mu2.inputs[1])
        mu2.use_clamp = True
        col = mix(mu2.outputs[0], col, (0.22, 0.2, 0.17))
    if grime > 0:
        ao = N.new('ShaderNodeAmbientOcclusion')
        ao.inputs['Distance'].default_value = 0.06
        ao.samples = 4
        mr3 = N.new('ShaderNodeMapRange')
        Lk(ao.outputs['AO'], mr3.inputs['Value'])
        mr3.inputs['From Min'].default_value = 0.0
        mr3.inputs['From Max'].default_value = 0.8
        mr3.inputs['To Min'].default_value = grime
        mr3.inputs['To Max'].default_value = 0.0
        mr3.clamp = True
        col = mix(mr3.outputs['Result'], col, grime_col)
    rough_out = None
    if scorch:                              # a soft blue-black heat bloom in the brass (no hard edge)
        at = N.new('ShaderNodeAttribute')
        at.attribute_name = 'sc'
        at.attribute_type = 'GEOMETRY'
        hm = N.new('ShaderNodeMapRange')
        hm.interpolation_type = 'SMOOTHSTEP'
        Lk(at.outputs['Fac'], hm.inputs['Value'])
        hm.inputs['From Min'].default_value = 0.04
        hm.inputs['From Max'].default_value = 0.95
        hm.inputs['To Max'].default_value = 0.88
        col = mix(hm.outputs['Result'], col, (0.016, 0.022, 0.05))
    Lk(col, bs.inputs['Base Color'])
    bs.inputs['Metallic'].default_value = metal
    rm = N.new('ShaderNodeMapRange')
    Lk(noise(scale * 1.9 + 3, 5), rm.inputs['Value'])
    rm.inputs['To Min'].default_value = max(0.02, rough - 0.14)
    rm.inputs['To Max'].default_value = min(1.0, rough + 0.2)
    Lk(rm.outputs['Result'], bs.inputs['Roughness'])
    if coat > 0:
        bs.inputs['Coat Weight'].default_value = coat
        bs.inputs['Coat Roughness'].default_value = 0.08
    if bump > 0:
        bp = N.new('ShaderNodeBump')
        bp.inputs['Strength'].default_value = bump
        bp.inputs['Distance'].default_value = 0.02
        Lk(noise(bscale, 5, 0.6), bp.inputs['Height'])
        Lk(bp.outputs['Normal'], bs.inputs['Normal'])
    if emit:
        bs.inputs['Emission Color'].default_value = (*emit, 1.0)
        bs.inputs['Emission Strength'].default_value = emit_s
    if glow_mix is not None:
        tr = N.new('ShaderNodeBsdfTransparent')
        mx = N.new('ShaderNodeMixShader')
        mx.inputs[0].default_value = 1.0 - glow_mix
        Lk(tr.outputs['BSDF'], mx.inputs[1])
        Lk(bs.outputs['BSDF'], mx.inputs[2])
        Lk(mx.outputs['Shader'], out.inputs['Surface'])
    else:
        Lk(bs.outputs['BSDF'], out.inputs['Surface'])
    return m


def materials():
    M = {}
    M['iron'] = mk("MAT_lab2_apparatus_castiron", (0.06, 0.056, 0.052), 0.85, 0.5, 0.45, 6, (0.22, 0.09, 0.04), 0.22, 0.45, 0.4, 140, grime=0.8)
    M['brass'] = mk("MAT_lab2_apparatus_brass", (0.55, 0.37, 0.12), 1.0, 0.36, 0.5, 5, (0.1, 0.055, 0.025), 0.45, 0.3, 0.15, 120, scorch=True, grime=0.9)
    M['copper'] = mk("MAT_lab2_apparatus_copper", (0.6, 0.25, 0.11), 1.0, 0.32, 0.55, 8, (0.05, 0.26, 0.19), 0.3, 0.3, 0.1, 160, coat=0.5, grime=0.9)
    M['porcelain'] = mk("MAT_lab2_apparatus_porcelain", (0.5, 0.46, 0.37), 0.0, 0.2, 0.3, 4, (0.22, 0.16, 0.09), 0.55, 0.8, 0.07, 200, coat=0.6, soot=1.0, grime=1.0, grime_col=(0.04, 0.03, 0.02))
    M['ebonite'] = mk("MAT_lab2_apparatus_ebonite", (0.012, 0.012, 0.012), 0.0, 0.45, 0.3, 5, None, 0, 0.1, 0.06, 150, coat=0.0)
    M['slate'] = mk("MAT_lab2_apparatus_slate", (0.05, 0.055, 0.06), 0.0, 0.42, 0.35, 3, (0.12, 0.12, 0.12), 0.3, 0.12, 0.06, 90, grime=0.7)
    M['varnish'] = mk("MAT_lab2_apparatus_varnish", (0.33, 0.15, 0.035), 0.0, 0.22, 0.45, 6, None, 0, 0.2, 0.05, 120, coat=1.0)
    M['shellac'] = mk("MAT_lab2_apparatus_shellac", (0.45, 0.17, 0.03), 0.0, 0.12, 0.3, 7, None, 0, 0.0, 0.0, 100, coat=1.0)
    M['oak'] = mk("MAT_lab2_apparatus_oak", (0.06, 0.03, 0.012), 0.0, 0.6, 0.5, 3, (0.008, 0.006, 0.005), 0.4, 0.2, 0.25, 200, grain=(0.12, 2.5, 2.5), grime=0.9)
    M['oakz'] = mk("MAT_lab2_apparatus_oakz", (0.06, 0.03, 0.012), 0.0, 0.6, 0.5, 3, (0.008, 0.006, 0.005), 0.4, 0.2, 0.25, 200, grain=(2.5, 2.5, 0.12), grime=0.9)
    M['rubber'] = mk("MAT_lab2_apparatus_cable", (0.012, 0.011, 0.010), 0.0, 0.72, 0.35, 30, (0.05, 0.045, 0.04), 0.25, 0.0, 0.1, 200, coat=0.0, grime=0.7)
    M['linen'] = mk("MAT_lab2_apparatus_linen", (0.5, 0.44, 0.33), 0.0, 0.92, 0.3, 20, (0.1, 0.07, 0.04), 0.4, 0.2, 0.3, 300)
    M['foil'] = mk("MAT_lab2_apparatus_foil", (0.62, 0.64, 0.66), 1.0, 0.36, 0.45, 12, (0.18, 0.17, 0.15), 0.4, 0.4, 0.9, 190)
    M['enamel'] = mk("MAT_lab2_apparatus_enamel", (0.86, 0.8, 0.66), 0.0, 0.3, 0.16, 5, (0.4, 0.3, 0.15), 0.3, 0.3, 0.1, 150, coat=0.3, soot=0.35)
    M['leather'] = mk("MAT_lab2_apparatus_leather", (0.2, 0.1, 0.045), 0.0, 0.5, 0.4, 5, (0.04, 0.03, 0.02), 0.3, 0.2, 0.5, 130)
    M['arc'] = _arc_mat("MAT_lab2_apparatus_arc_core", (0.55, 0.74, 1.0), 80.0)      # opaque emission; the glow is the camera bloom (setkit/glow.py)
    M['arc_hot'] = M['arc_glow'] = M['arc_halo'] = M['arc']
    M['lamp_a'] = mk("MAT_lab2_apparatus_lamp_amber", (1.0, 0.5, 0.1), 0.0, 0.2, 0.1, 5, None, 0, 0.0, 0.0, 10, emit=(1.0, 0.45, 0.08), emit_s=6.0)
    M['lamp_r'] = mk("MAT_lab2_apparatus_lamp_red", (0.9, 0.1, 0.05), 0.0, 0.2, 0.1, 5, None, 0, 0.0, 0.0, 10, emit=(1.0, 0.1, 0.04), emit_s=5.0)
    M['lamp_g'] = mk("MAT_lab2_apparatus_lamp_green", (0.2, 0.8, 0.2), 0.0, 0.2, 0.1, 5, None, 0, 0.0, 0.0, 10, emit=(0.3, 0.9, 0.2), emit_s=3.0)
    M['glass'] = mats.old_glass()
    M['glass_c'] = mats.old_glass((0.78, 0.86, 0.84), 0.04, "MAT_lab2_apparatus_clearglass")
    M['wick'] = mats.plain("MAT_lab2_apparatus_black", (0.01, 0.01, 0.01), 0.5, 0.0)
    return M


# ------------------------------------------------------------------------------------------------ geometry kernels (return V, F, SC)
def _bm_vf(bm):
    bm.verts.ensure_lookup_table()
    V = [tuple(v.co) for v in bm.verts]
    F = [tuple(v.index for v in f.verts) for f in bm.faces]
    return np.array(V, float), F, None


def box(sx, sy, sz, c=(0, 0, 0), bev=0.003, seg=2, rz=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sy
        v.co.z *= sz
    if bev > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(bev, min(sx, sy, sz) * 0.45), segments=seg, affect='EDGES')
    M = Matrix.Translation(c) @ Matrix.Rotation(rz, 4, 'Z')
    bmesh.ops.transform(bm, matrix=M, verts=list(bm.verts))
    r = _bm_vf(bm)
    bm.free()
    return r


def _fillet(prof, n=3):
    pts = [(p[0], p[1], (p[2] if len(p) > 2 else 0.0)) for p in prof]
    out = []
    for i, (r, z, f) in enumerate(pts):
        if f <= 0 or n < 1 or i == 0 or i == len(pts) - 1:
            out.append((r, z))
            continue
        a = np.array(pts[i - 1][:2])
        b = np.array((r, z))
        c = np.array(pts[i + 1][:2])
        la, lc = np.linalg.norm(a - b), np.linalg.norm(c - b)
        if la < 1e-9 or lc < 1e-9:
            out.append((r, z))
            continue
        t =min(f, 0.48 * la, 0.48 * lc)
        p0, p2 = b + (a - b) / la * t, b + (c - b) / lc * t
        for k in range(n + 1):
            s = k / n
            q = (1 - s) ** 2 * p0 + 2 * s * (1 - s) * b + s * s * p2
            out.append((float(q[0]), float(q[1])))
    return out


def lathe(prof, seg=64, fn=3):
    P = _fillet(prof, fn)
    V, idx = [], []
    for r, z in P:
        if r < 1e-9:
            idx.append((len(V), True))
            V.append((0.0, 0.0, z))
        else:
            idx.append((len(V), False))
            for k in range(seg):
                a = 2 * math.pi * k / seg
                V.append((r * math.cos(a), r * math.sin(a), z))
    F = []
    for i in range(len(P) - 1):
        (a, ax), (b, bx) = idx[i], idx[i + 1]
        if ax and bx:
            continue
        for k in range(seg):
            k2 = (k + 1) % seg
            if ax:
                F.append((a, b + k2, b + k))
            elif bx:
                F.append((a + k, a + k2, b))
            else:
                F.append((a + k, a + k2, b + k2, b + k))
    return np.array(V, float), F, None


def sphere(R, seg=96, rings=48, c=(0, 0, 0)):
    prof = [(R * math.sin(math.pi * i / rings), c[2] - R * math.cos(math.pi * i / rings)) for i in range(rings + 1)]
    prof[0] = (0.0, prof[0][1])
    prof[-1] = (0.0, prof[-1][1])
    V, F, _ = lathe(prof, seg, 0)
    V[:, 0] += c[0]
    V[:, 1] += c[1]
    return V, F, None


def torus(R, r, seg=96, rseg=32, c=(0, 0, 0)):
    V, F = [], []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        for j in range(rseg):
            b = 2 * math.pi * j / rseg
            rr = R + r * math.cos(b)
            V.append((c[0] + rr * math.cos(a), c[1] + rr * math.sin(a), c[2] + r * math.sin(b)))
    for i in range(seg):
        for j in range(rseg):
            i2, j2 = (i + 1) % seg, (j + 1) % rseg
            F.append((i * rseg + j, i2 * rseg + j, i2 * rseg + j2, i * rseg + j2))
    return np.array(V, float), F, None


def spline(pts, n=8, closed=False):
    P = [np.asarray(p, float) for p in pts]
    if len(P) < 3:
        return P
    out = []
    m = len(P)
    rng = range(m) if closed else range(m - 1)
    for i in rng:
        p0 = P[(i - 1) % m] if (closed or i > 0) else 2 * P[0] - P[1]
        p1 = P[i]
        p2 = P[(i + 1) % m]
        p3 = P[(i + 2) % m] if (closed or i + 2 < m) else 2 * P[-1] - P[-2]
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    if not closed:
        out.append(P[-1])
    return out


def sweep(path, sec, rad=1.0, closed=False, caps=True, up=None, lobe=None, sc=None):
    """sec: list of (a, b) section points (about the path); rad scalar or per-point; up: fixed direction for rectangular work."""
    P = np.asarray(path, float)
    n = len(P)
    rad = np.full(n, float(rad)) if np.isscalar(rad) else np.asarray(rad, float)
    T = np.zeros_like(P)
    T[1:-1] = P[2:] - P[:-2]
    T[0] = P[1] - P[0]
    T[-1] = P[-1] - P[-2]
    if closed:
        T[0] = P[1] - P[-1]
        T[-1] = P[0] - P[-2]
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
    s = len(sec)
    sec = np.asarray(sec, float)
    V = np.zeros((n * s, 3))
    Nv = None
    for i in range(n):
        if up is not None:
            B = np.cross(T[i], up)
            B /= np.linalg.norm(B) + 1e-12
            Nn = np.cross(B, T[i])
        else:
            if Nv is None:
                ax = np.array([1.0, 0, 0]) if abs(T[0][0]) < 0.8 else np.array([0, 1.0, 0])
                Nn = np.cross(T[0], ax)
            else:
                Nn = Nv - np.dot(Nv, T[i]) * T[i]
            Nn /= np.linalg.norm(Nn) + 1e-12
            Nv = Nn
            B = np.cross(T[i], Nn)
        sa = sec[:, 0].copy()
        sb = sec[:, 1].copy()
        if lobe is not None:
            k, amp, pitch = lobe
            th = np.arctan2(sec[:, 1], sec[:, 0])
            f = 1 + amp * np.cos(k * th - 2 * math.pi * i / pitch)
            sa, sb = sa * f, sb * f
        V[i * s:(i + 1) * s] = P[i] + rad[i] * (sa[:, None] * Nn + sb[:, None] * B)
    F = []
    last = n if closed else n - 1
    for i in range(last):
        i2 = (i + 1) % n
        for j in range(s):
            j2 = (j + 1) % s
            F.append((i * s + j, i * s + j2, i2 * s + j2, i2 * s + j))
    Vl = V.tolist()
    if caps and not closed:
        for end in (0, n - 1):
            c = len(Vl)
            Vl.append(tuple(P[end]))
            for j in range(s):
                j2 = (j + 1) % s
                F.append((c, end * s + j, end * s + j2))
    return np.array(Vl, float), F, None


def circ(sides, ph=0.0):
    return [(math.cos(2 * math.pi * k / sides + ph), math.sin(2 * math.pi * k / sides + ph)) for k in range(sides)]


def tube(path, rad, sides=8, closed=False, caps=True, lobe=None):
    return sweep(path, circ(sides), rad, closed, caps, None, lobe)


def rrect(a, b, p=5.0, n=20):
    pts = []
    for k in range(n):
        t = 2 * math.pi * k / n
        c, s = math.cos(t), math.sin(t)
        pts.append((a * np.sign(c) * abs(c) ** (2 / p), b * np.sign(s) * abs(s) ** (2 / p)))
    return pts


def xf(vf, M):
    V, F, S = vf
    V = np.asarray(V, float)
    A = np.array(M.to_3x3())
    return V @ A.T + np.array(M.translation), F, S


def rot_x(a): return Matrix.Rotation(a, 4, 'X')
def rot_y(a): return Matrix.Rotation(a, 4, 'Y')
def rot_z(a): return Matrix.Rotation(a, 4, 'Z')
def mov(x, y, z): return Matrix.Translation((x, y, z))


def chip(V, theta, width, depth, rmin, zmax=None):
    V = np.array(V, float)
    r = np.hypot(V[:, 0], V[:, 1])
    a = np.arctan2(V[:, 1], V[:, 0])
    d = (a - theta + math.pi) % (2 * math.pi) - math.pi
    w = np.exp(-(d / width) ** 2) * (r > rmin)
    if zmax is not None:
        w *= V[:, 2] < zmax
    k = 1 - depth * w / np.maximum(r, 1e-6)
    V[:, 0] *= k
    V[:, 1] *= k
    V[:, 2] += 0.5 * depth * w * 0.3
    return V


class Part:
    def __init__(self, col, name, M):
        self.col, self.name, self.M = col, name, M
        self.d = {}

    def add(self, vf, mat, T=None):
        if T is not None:
            vf = xf(vf, T)
        V, F, S = vf
        V = np.asarray(V, float)
        key = mat.name
        e = self.d.setdefault(key, [mat, [], [], [], 0])
        e[1].append(V)
        e[2].extend([tuple(i + e[4] for i in f) for f in F])
        e[3].append(np.zeros(len(V)) if S is None else np.asarray(S, float))
        e[4] += len(V)

    def flush(self, sharp=0.65):
        objs = []
        for key, (mat, Vs, F, Ss, _) in self.d.items():
            V = np.vstack(Vs)
            S = np.concatenate(Ss)
            short = key.replace("MAT_lab2_apparatus_", "")
            me = bpy.data.meshes.new(f"{PFX}{self.name}_{short}")
            me.from_pydata(V.tolist(), [], F)
            me.update()
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            for e in bm.edges:
                try:
                    ang = e.calc_face_angle(None)
                except Exception:
                    ang = None
                e.smooth = not (ang is not None and ang > sharp)
            for f in bm.faces:
                f.smooth = True
            bm.to_mesh(me)
            bm.free()
            if S.any():
                at = me.attributes.new("sc", 'FLOAT', 'POINT')
                at.data.foreach_set("value", S.tolist())
            me.materials.append(mat)
            ob = bpy.data.objects.new(f"{PFX}{self.name}_{short}", me)
            self.col.objects.link(ob)
            objs.append(ob)
        self.d = {}
        return objs


def text(col, name, body, T, size, mat, ext=0.0007):
    try:
        cu = bpy.data.curves.new(name, 'FONT')
        cu.body = body
        cu.size = size
        cu.align_x = 'CENTER'
        cu.align_y = 'CENTER'
        cu.extrude = ext
        cu.materials.append(mat)
        ob = bpy.data.objects.new(name, cu)
        ob.matrix_world = T @ Matrix(((-1, 0, 0, 0), (0, 0, 1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
        col.objects.link(ob)
        return ob
    except Exception:
        traceback.print_exc()
        return None


def bolt(P, mat, loc, rz, r=0.012, h=0.01, washer=True, M=None):
    """A hex bolt head with washer; loc in the part's frame (z = seat), axis +z."""
    T = (M or Matrix.Identity(4)) @ mov(*loc) @ rot_z(rz)
    if washer:
        P.add(lathe([(0, 0), (r * 1.7, 0, 0.0012), (r * 1.7, 0.0025, 0.0012), (0, 0.0025)], 20, 1), mat, T)
    z0 = 0.0025 if washer else 0.0
    P.add(lathe([(0, z0), (r * 1.05, z0, 0.0012), (r * 1.05, z0 + h, 0.0012), (r * 0.8, z0 + h + 0.0015), (0, z0 + h + 0.0015)], 6, 1), mat, T)


class _TP:
    def __init__(self, P, T):
        self.P, self.T = P, T

    def add(self, vf, mat, T=None):
        self.P.add(vf, mat, T if T is not None else self.T)


def jag(p0, p1, rng, amp=0.16, depth=6):
    pts = [np.array(p0, float), np.array(p1, float)]
    for lvl in range(depth):
        new = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            d = b - a
            ln = np.linalg.norm(d)
            u = d / (ln + 1e-9)
            perp = np.cross(u, rng.normalvariate(0, 1) * np.array([1, 0, 0]) + rng.normalvariate(0, 1) * np.array([0, 1, 0]) + rng.normalvariate(0, 1) * np.array([0, 0, 1]))
            nrm = np.linalg.norm(perp)
            perp = perp / nrm if nrm > 1e-9 else np.array([0, 0, 1.0])
            new.append((a + b) / 2 + perp * ln * amp * rng.uniform(0.2, 1.0))
            new.append(b)
        pts = new
    return pts


# ------------------------------------------------------------------------------------------------ electric arcs
# An arc is ONE opaque, continuous, emissive tube per channel (fractal midpoint displacement, uneven splits, wide wander first and
# finer kinks after), starting and ending on metal; forward branches start inside their parent, thin to a 0.3 mm hair and fall
# in brightness along their length.  There are no glow shells and no transparency: the glow is the camera's bloom
# (setkit/glow.py, a compositor Glare node run on linear light before the view transform).  Every vertex carries a brightness
# in the point attribute "sc"; the material reads it, so a branch tip is dim as well as thin.
_ARC_K = (0.07, 0.11, 0.15, 0.18, 0.19, 0.18, 0.17, 0.16, 0.15, 0.14, 0.13)
_METAL = ("brass", "copper", "castiron", "foil")


def _arc_mat(name, col, E):
    """Opaque emission, strength E * (0.2 + 0.8 * sc): never darker than the thing behind it, full strength on the main channel."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, Lk = nt.nodes, nt.links.new
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    at = N.new('ShaderNodeAttribute')
    at.attribute_name = 'sc'
    at.attribute_type = 'GEOMETRY'
    ma = N.new('ShaderNodeMath')
    ma.operation = 'MULTIPLY_ADD'
    Lk(at.outputs['Fac'], ma.inputs[0])
    ma.inputs[1].default_value = 0.8 * E
    ma.inputs[2].default_value = 0.2 * E
    em = N.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = (*col, 1.0)
    Lk(ma.outputs[0], em.inputs['Strength'])
    Lk(em.outputs['Emission'], out.inputs['Surface'])
    return m


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _perp(u, rng):
    for _ in range(5):
        q = np.cross(u, np.array([rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)]))
        n = np.linalg.norm(q)
        if n > 1e-6:
            return q / n
    return np.array([0.0, 0.0, 1.0])


def _cum(P):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def _tan(P):
    T = np.zeros_like(P)
    T[1:-1] = P[2:] - P[:-2]
    T[0] = P[1] - P[0]
    T[-1] = P[-1] - P[-2]
    return T / (np.linalg.norm(T, axis=1)[:, None] + 1e-12)


def _frac(p0, p1, rng, amp=0.25, depth=7, minseg=0.002):
    """Midpoint displacement between two pinned points: uneven split points, sideways kicks (clipped, so the path never folds back
    into a loop), large at the first levels and smaller at each finer scale."""
    pts = [np.array(p0, float), np.array(p1, float)]
    for lvl in range(depth):
        k = _ARC_K[min(lvl, len(_ARC_K) - 1)] * amp / 0.25
        new = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            d = b - a
            ln = np.linalg.norm(d)
            if ln < minseg * 2:
                new.append(b)
                continue
            t = rng.uniform(0.27, 0.73)
            g = max(-1.7, min(1.7, rng.gauss(0, 1)))
            new.append(a + d * t + _perp(d / ln, rng) * (ln * k * g))
            new.append(b)
        pts = new
    return np.array(pts)


def _vtube(path, rad, bri, sides):
    V, F, _ = tube(path, rad, sides)
    S = np.concatenate([np.repeat(np.asarray(bri, float), sides), [bri[0], bri[-1]]])
    return V, F, S


def _emit(P, M, path, rad, bri, sides=8):
    P.add(_vtube(path, rad, bri, sides), M['arc'])


def _blob(P, M, c, w):
    """Hot spot where a channel meets metal: a small bright bead."""
    V, F, _ = sphere(2.2 * w, 16, 8, tuple(c))
    P.add((V, F, np.ones(len(V))), M['arc'])


def _twig(P, M, base, tang, length, rng, r0, b0, level, amp, aim=None):
    """A forward branch: leaves its parent at an acute angle (or along `aim`), thins to a 0.3 mm hair and dims along its length;
    it starts a little inside the parent so the joint is continuous.  Splits again on the way."""
    if aim is None:
        th = math.radians(rng.uniform(14, 45))
        d = _unit(tang * math.cos(th) + _perp(tang, rng) * math.sin(th))
    else:
        d = _unit(aim)
    start = base - d * min(0.003, 0.5 * length)
    end = base + d * length
    dep = int(max(3, min(8, math.log2(max(length / 0.004, 2.0)))))
    pts = _frac(start, end, rng, amp * 0.9, dep)
    s = _cum(pts)
    u = s / s[-1]
    rad = r0 * (1.0 - u) ** 1.2 + 0.00015
    bri = b0 * (1.0 - u) ** 0.9
    _emit(P, M, pts, rad, bri, 6)
    if level < 3 and length > 0.06:
        T = _tan(pts)
        for _ in range(rng.randint(0, 2 if level == 1 else 1)):
            i = min(len(pts) - 2, rng.randint(max(1, len(pts) // 5), max(2, int(len(pts) * 0.75))))
            _twig(P, M, pts[i], T[i], length * (1.0 - u[i]) * rng.uniform(0.4, 0.8), rng, rad[i] * 0.75, bri[i] * 0.85, level + 1, amp)


def _attach(col, p, rad, fb, label=""):
    """Snap an arc end to the real metal: nearest point on the brass, copper, iron or foil meshes already built in `col`,
    pushed 0.5 mm into it.  Returns (point, outward normal); unchanged point and fallback normal when nothing is near."""
    p = np.array(p, float)
    fb = _unit(np.array(fb, float))
    best = None
    try:
        from mathutils.bvhtree import BVHTree
        for ob in col.all_objects:
            if ob.type != 'MESH' or '_Arc_' in ob.name or ob.name.rsplit('_', 1)[-1] not in _METAL:
                continue
            me = ob.data
            nv = len(me.vertices)
            if nv == 0:
                continue
            co = np.empty(nv * 3)
            me.vertices.foreach_get('co', co)
            V = co.reshape(-1, 3)
            dd = V - p
            if np.min(np.einsum('ij,ij->i', dd, dd)) > (rad * 3.0) ** 2:
                continue
            me.calc_loop_triangles()
            bvh = BVHTree.FromPolygons(V.tolist(), [tuple(t.vertices) for t in me.loop_triangles])
            loc, nor, _i, dist = bvh.find_nearest(Vector(p.tolist()))
            if loc is not None and (best is None or dist < best[3]):
                best = (np.array(loc), np.array(nor), ob.name, dist)
    except Exception:
        traceback.print_exc()
    if best is None or best[3] > rad:
        gap = None if best is None else best[3]
        pt, nr = p, fb
    else:
        nr = _unit(best[1])
        if np.dot(nr, fb) < 0:
            nr = -nr
        pt = best[0] - nr * 0.0005
        gap = best[3]
    import os
    if os.environ.get("TEST_GPU"):
        print(f"PART STATS arcgap {label}: nominal end {'-' if gap is None else format(gap * 1000, '.1f')} mm from metal"
              f"{'' if best is None else ' (' + best[2].replace(PFX, '') + ')'}, after snap 0.5 mm inside")
    return pt, nr


def _arc_flags(objs):
    for ob in objs:                         # arcs light the room through their emission and their lights, not by casting shadows
        ob.visible_shadow = False
    return objs


def arc(P, M, p0, p1, rng, w=0.0008, branches=3, amp=0.25, depth=7, T=None, n0=None, n1=None, bow=0.0):
    """One discharge between two points on metal.  w = main channel radius (m), branches = forward forks (more on long arcs),
    amp = wander scale, depth = fractal levels, n0/n1 = outward normals of the metal at the two ends, bow = lift in z."""
    P = _TP(P, T)
    p0 = np.array(p0, float)
    p1 = np.array(p1, float)
    ax = p1 - p0
    L = float(np.linalg.norm(ax))
    u0 = _unit(ax)
    a0 = _unit(0.8 * _unit(np.array(n0, float)) + 0.2 * u0) if n0 is not None else u0
    a1 = _unit(0.8 * _unit(np.array(n1, float)) - 0.2 * u0) if n1 is not None else -u0
    lead = min(0.14, 0.03 + 0.03 * L)
    mid = _frac(p0 + a0 * lead, p1 + a1 * lead, rng, amp, depth)
    main = np.vstack([p0, mid, p1])
    s = _cum(main)
    Lt = s[-1]
    uu = s / Lt
    if bow:
        main = main + np.array([0.0, 0.0, 1.0]) * (bow * np.sin(np.pi * uu))[:, None]
    ph = [rng.uniform(0, 6.283) for _ in range(3)]
    nz = 0.55 * np.sin(2 * np.pi * 2.6 * uu + ph[0]) + 0.35 * np.sin(2 * np.pi * 8.3 * uu + ph[1]) + 0.2 * np.sin(2 * np.pi * 23.0 * uu + ph[2])
    flare = np.exp(-s / 0.02) + np.exp(-(Lt - s) / 0.02)
    rad = w * np.exp(0.3 * nz) * (1.0 + 0.9 * flare)
    hf = np.array([rng.gauss(0, 1) for _ in range(len(main))])
    hf = np.convolve(np.concatenate([hf[:2][::-1], hf, hf[-2:][::-1]]), np.ones(3) / 3, mode='valid')[:len(main)]
    bri = np.clip(0.85 + 0.2 * nz + 0.12 * hf, 0.55, 1.0)           # flickers along its length, never breaks
    _emit(P, M, main, rad, bri, 8)
    # forward forks all leaving the same way along the channel, each thinning to a hair
    Tm = _tan(main)
    nb = branches + int(L * 0.8)
    way = rng.choice((1.0, -1.0))
    for _ in range(nb):
        i = rng.randint(max(2, int(len(main) * 0.12)), len(main) - max(3, int(len(main) * 0.12)))
        ln = min(0.4, max(0.05, Lt * rng.uniform(0.03, 0.1)))
        _twig(P, M, main[i], Tm[i] * way, ln, rng, rad[i] * 0.5, 0.9, 1, amp)
    # two faint filaments close beside the main channel, merging into it at both ends
    for _ in range(2):
        u_a = rng.uniform(0.0, 0.5)
        u_b = min(1.0, u_a + rng.uniform(0.25, 0.45))
        i0, i1 = int(u_a * (len(main) - 1)), int(u_b * (len(main) - 1))
        if i1 - i0 < 8:
            continue
        seg = main[i0:i1 + 1]
        e = np.sin(np.pi * np.linspace(0, 1, len(seg))) ** 0.8
        t1 = _tan(seg)
        e1 = _unit(np.cross(t1[len(seg) // 2], np.array([0.0, 0.0, 1.0]))) if abs(t1[len(seg) // 2][2]) < 0.95 else np.array([1.0, 0, 0])
        e2 = _unit(np.cross(t1[len(seg) // 2], e1))
        ang = rng.uniform(0, 6.283)
        dirv = e1 * math.cos(ang) + e2 * math.sin(ang)
        off_amp = rng.uniform(0.008, 0.02) * (0.6 + 0.4 * min(L, 2.0))
        sc_ = np.sin(2 * np.pi * rng.uniform(1.0, 2.2) * np.linspace(0, 1, len(seg)) + rng.uniform(0, 6.283))
        fil = seg + dirv[None, :] * (off_amp * e * (0.5 + 0.5 * sc_))[:, None]
        _emit(P, M, fil, w * rng.uniform(0.35, 0.5) * e ** 0.6 + 0.00015, 0.35 * e + 0.001, 6)
    # hot bead and two hair-thin creeping spurs where the channel meets the metal
    for pc, nn in ((p0, a0), (p1, a1)):
        _blob(P, M, pc + nn * 0.4 * w, w)
        for _ in range(2):
            tang = _perp(nn, rng)
            aim = nn * 0.7 + tang * rng.uniform(0.3, 0.6)
            _twig(P, M, pc, tang, rng.uniform(0.015, 0.04), rng, w * 0.35, 0.7, 3, amp, aim=aim)


def winding(R, z0, z1, wire, rng, ppt=24, sides=7, slips=3, riders=2, pitch_f=1.035):
    """Single-layer wound coil about the z axis: returns the wire path (list of points) and the radius per point."""
    pitch = 2 * wire * pitch_f
    nt = int((z1 - z0) / pitch)
    slip_at = sorted(rng.sample(range(3, max(4, nt - 3)), min(slips, max(1, nt - 6))))
    ride_at = sorted(rng.sample(range(5, max(6, nt - 5)), min(riders, max(1, nt - 10))))
    pts, rads = [], []
    z = z0 + wire
    extra = 0.0
    for t in range(nt):
        gap = 0.0
        if t in slip_at:
            gap = rng.uniform(0.7, 1.7) * wire
        for k in range(ppt):
            f = k / ppt
            a = 2 * math.pi * (t + f)
            zz = z + pitch * f + gap * (f * f * (3 - 2 * f))
            rr = R + wire
            if t in ride_at:
                rr += wire * 1.7 * math.sin(math.pi * f) ** 2 * 0.0 + wire * 1.0 * (math.sin(math.pi * f) if f < 1 else 0)
            pts.append((rr * math.cos(a), rr * math.sin(a), zz))
        z += pitch + gap
    return pts, nt


def drip(P, M, x, y, z, rng, L=0.05, T=None):
    r = rng.uniform(0.003, 0.006)
    P.add(lathe([(0, 0), (r * 0.5, 0.0, 0.002), (r, L * 0.35, 0.002), (r * 0.85, L * 0.55, 0.002), (r * 0.6, L * 0.9, 0.002), (0, L)], 12, 2), M['shellac'], (T or Matrix.Identity(4)) @ mov(x, y, z - L))


# ------------------------------------------------------------------------------------------------ cables
def cable(P, M, pts, r=0.017, seed=1, floor=False, n=10, sag=0.0):
    rng = random.Random(seed)
    pts = [np.array(p, float) for p in pts]
    path = spline(pts, n)
    if sag > 0:
        L = len(path)
        for i, p in enumerate(path):
            t = i / (L - 1)
            p[2] -= sag * 4 * t * (1 - t)
    if floor:
        for i, p in enumerate(path):
            p[2] = max(p[2], FL + r * 0.95)
    pa = np.array(path)
    seglen = np.linalg.norm(np.diff(pa, axis=0), axis=1)
    # resample to even spacing about 1.4 cm
    s = np.concatenate([[0], np.cumsum(seglen)])
    m = max(8, int(s[-1] / 0.014))
    ts = np.linspace(0, s[-1], m)
    res = np.array([[np.interp(t, s, pa[:, d]) for d in range(3)] for t in ts])
    P.add(tube(res, r, 14, lobe=(5, 0.07, 9.0 + rng.uniform(-1, 1))), M['rubber'])
    return res


def ferrule(P, M, p, d, r=0.021, L=0.07):
    d = np.array(d, float)
    d /= np.linalg.norm(d)
    # lathe along z, orient to d
    z = np.array([0, 0, 1.0])
    ax = np.cross(z, d)
    ang = math.acos(max(-1, min(1, float(np.dot(z, d)))))
    R = Matrix.Rotation(ang, 4, Vector(ax)) if np.linalg.norm(ax) > 1e-6 else (Matrix.Identity(4) if d[2] > 0 else Matrix.Rotation(math.pi, 4, 'X'))
    T = mov(*p) @ R
    P.add(lathe([(0, 0), (r * 1.15, 0, 0.004), (r * 1.15, L * 0.55, 0.004), (r * 1.0, L * 0.6), (r * 1.0, L, 0.003), (0, L)], 24, 2), M['brass'], T)


# ------------------------------------------------------------------------------------------------ the pieces
def build_terminal(col, M, idx, x, y, lugs):
    P = Part(col, f"Terminal{idx}", M)
    rng = random.Random(100 + idx)
    T0 = mov(x, y, FL)
    sgn = 1 if y > 0 else -1
    # cast iron foot with flange, bolts, a cast ring and lettering plate
    P.add(lathe([(0, 0), (0.47, 0, 0.012), (0.47, 0.055, 0.014), (0.36, 0.075, 0.02), (0.30, 0.14, 0.05), (0.22, 0.30, 0.07), (0.185, 0.40, 0.02), (0.185, 0.44, 0.01), (0, 0.44)], 72), M['iron'], T0)
    for k in range(8):
        a = 2 * math.pi * (k + rng.uniform(-0.04, 0.04)) / 8
        bolt(P, M['iron'], (0.415 * math.cos(a), 0.415 * math.sin(a), 0.07), a, 0.016, 0.014, True, T0)
    # cast bead ring on the dome
    P.add(torus(0.252, 0.012, 72, 12, (0, 0, 0.215)), M['iron'], T0)
    # brass base collar and clamp
    P.add(lathe([(0.0, 0.44), (0.21, 0.44, 0.006), (0.21, 0.45, 0.004), (0.185, 0.46), (0.185, 0.52, 0.004), (0.215, 0.525, 0.005), (0.215, 0.56, 0.005), (0.19, 0.57, 0.004), (0.0, 0.57)], 72), M['brass'], T0)
    # cast cable bosses on the foot collar, one for each cable, pointing at where it goes
    lug_pts = []
    for li, (tx, ty) in enumerate(lugs):
        ang = math.atan2(ty - y, tx - x)
        LUG = rot_z(ang)
        P.add(box(0.1, 0.055, 0.055, (0.265, 0, 0.495), 0.009, 2), M['brass'], T0 @ LUG)
        P.add(lathe([(0, 0), (0.026, 0, 0.004), (0.026, 0.02, 0.004), (0.019, 0.026), (0.019, 0.04), (0, 0.04)], 28, 2), M['brass'], T0 @ LUG @ mov(0.318, 0, 0.495) @ rot_y(math.pi / 2))
        for dy in (-0.019, 0.019):
            bolt(P, M['brass'], (0.265, dy, 0.5225), 0.3 + li, 0.007, 0.007, True, T0 @ LUG)
        lug_pts.append((x + 0.358 * math.cos(ang), y + 0.358 * math.sin(ang), 0.495 + FL, ang))
    # porcelain stack
    z = 0.57
    n = 14
    cracks = rng.sample(range(n), 3)
    for i in range(n):
        f = i / (n - 1)
        h = 0.165 + rng.uniform(-0.004, 0.004)
        R = 0.30 - 0.085 * f + rng.uniform(-0.006, 0.006)
        prof = [(0, 0), (0.07, 0), (0.07, h * 0.25), (0.105, h * 0.42, 0.012), (R - 0.07, h * 0.13, 0.03), (R - 0.01, h * 0.02, 0.012), (R, 0.0, 0.006),
                (R - 0.004, h * 0.2, 0.006), (R * 0.78, h * 0.5, 0.05), (0.14, h * 0.86, 0.04), (0.085, h * 0.97, 0.006), (0.07, h), (0, h)]
        V, F, _ = lathe(prof, 72)
        if rng.random() < 0.55:
            V = chip(V, rng.uniform(-math.pi, math.pi), rng.uniform(0.07, 0.16), rng.uniform(0.012, 0.03), R * 0.8, h * 0.4)
        sc = None
        P.add((V, F, sc), M['porcelain'], T0 @ mov(0, 0, z) @ rot_z(rng.uniform(0, 6.28)))
        if i in cracks:
            th = rng.uniform(0, 6.28)
            cpts = []
            for k in range(14):
                rr = 0.15 + (R - 0.18) * k / 13
                zz = h * 0.82 - (rr - 0.14) * (h * 0.4 / (R * 0.78 - 0.14)) + 0.0012
                a = th + rng.uniform(-0.03, 0.03) + 0.02 * math.sin(k)
                cpts.append((rr * math.cos(a), rr * math.sin(a), zz))
            P.add(tube(cpts, 0.0011, 4), M['ebonite'], T0 @ mov(0, 0, z))
        z += h
        if i % 4 == 3 and i < n - 1:
            P.add(lathe([(0.0, 0), (0.12, 0, 0.003), (0.138, 0.004, 0.003), (0.138, 0.032, 0.003), (0.12, 0.036, 0.003), (0.0, 0.036)], 48), M['iron'], T0 @ mov(0, 0, z))
            for q in range(3):
                a = 2 * math.pi * q / 3 + rng.uniform(0, 0.2)
                bolt(P, M['iron'], (0.14 * math.cos(a), 0.14 * math.sin(a), 0.018), a, 0.0035, 0.004, False, T0 @ mov(0, 0, z) @ rot_y(math.pi / 2) @ rot_x(a))
            z += 0.036
    # brass collar with ring clamps for the slung cables
    zc = z
    P.add(lathe([(0, 0), (0.115, 0, 0.004), (0.14, 0.012, 0.005), (0.14, 0.05, 0.005), (0.115, 0.064, 0.005), (0.1, 0.15, 0.03), (0.07, 0.2, 0.02), (0.045, 0.3, 0.01), (0.0, 0.3)], 72), M['brass'], T0 @ mov(0, 0, zc))
    for q in range(3):
        zz = zc + 0.015 + q * 0.0
        pass
    # slung-cable clamp rings
    for q, zz in enumerate((zc + 0.02, zc + 0.04, zc + 0.062)):
        P.add(torus(0.152 - 0.004 * q, 0.012, 60, 10, (0, 0, zz - 0.014 + 0.0)), M['brass'], T0)
    # sphere (brass, spun seam, dents, scorch where the arc lands)
    zs = SPH_Z - FL
    V, F, _ = sphere(SPH_R, 128, 64, (0, 0, 0))
    dirp = np.array([0.0, -sgn, 0.0])
    # low-frequency undulation + a few dents
    r0 = np.linalg.norm(V, axis=1)
    nrm = V / np.maximum(r0[:, None], 1e-9)
    dis = 0.0035 * (np.sin(V[:, 0] * 23.0 + 1.3) * np.sin(V[:, 1] * 19.0 + 0.4) * np.sin(V[:, 2] * 17.0 + 2.1))
    for _ in range(7):
        d = np.array([rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)])
        d[2] = abs(d[2]) * 0.3
        d /= np.linalg.norm(d)
        w = np.exp(-((1 - nrm @ d) / rng.uniform(0.004, 0.018)))
        dis -= rng.uniform(0.003, 0.009) * w
    cosd = nrm @ dirp
    scorch = np.exp(-((1 - cosd) / 0.012)) * 1.0 + 0.45 * np.exp(-((1 - cosd) / 0.09)) * (nrm[:, 2] > -0.3)
    scorch = np.clip(scorch, 0, 1)
    V = V + nrm * dis[:, None]
    # dent pulling the surface where the arc strikes
    V = V - nrm * (0.006 * np.exp(-((1 - cosd) / 0.003)))[:, None]
    P.add((V, F, scorch), M['brass'], T0 @ mov(0, 0, zs))
    # spun seam bead at the equator and a spinning mark at the pole
    P.add(torus(SPH_R, 0.0055, 128, 10, (0, 0, 0)), M['brass'], T0 @ mov(0, 0, zs) @ rot_z(0.3))
    P.add(lathe([(0, SPH_R - 0.003), (0.03, SPH_R - 0.002, 0.004), (0.036, SPH_R + 0.004, 0.003), (0, SPH_R + 0.006)], 32), M['brass'], T0 @ mov(0, 0, zs))
    # neck from collar to sphere
    P.add(lathe([(0, 0), (0.05, 0, 0.004), (0.045, 0.1), (0.07, 0.17, 0.02), (0, 0.17)], 48), M['brass'], T0 @ mov(0, 0, zc + 0.28))
    # soot on the iron foot is in the material; chains of dust: small pile of grit at the foot
    return P.flush(), dict(lugs=lug_pts, collar=(x, y, zc + FL), zc=zc + FL)


def build_hero_arc(col, M, sph_a, sph_b):
    P = Part(col, "Arc_Hero", M)
    rng = random.Random(7)
    a = np.array(sph_a, float)
    b = np.array(sph_b, float)
    d = (b - a) / np.linalg.norm(b - a)
    p0, n0 = _attach(col, a + d * SPH_R, 0.04, d, "hero sphere A")
    p1, n1 = _attach(col, b - d * SPH_R, 0.04, -d, "hero sphere B")
    arc(P, M, p0, p1, rng, 0.0008, 6, 0.25, 10, n0=n0, n1=n1)
    return _arc_flags(P.flush())


# ------------------------------------------------------------------------------------------------ coils
def build_coil(col, M, idx, ang, r, H):
    P = Part(col, f"Coil{idx}", M)
    rng = random.Random(200 + idx * 11)
    x, y, _ = polar(ang, r)
    T0 = mov(x, y, FL) @ rot_z(math.radians(ang + 180) + rng.uniform(-0.05, 0.05))
    # oak plinth in two tiers on bun feet
    P.add(box(0.92, 0.9, 0.12, (0, 0, 0.1), 0.014, 3), M['oak'], T0)
    P.add(box(0.8, 0.78, 0.06, (0, 0, 0.19), 0.01, 3), M['oak'], T0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            P.add(lathe([(0, 0), (0.05, 0, 0.01), (0.06, 0.02, 0.02), (0.045, 0.04, 0.01), (0.03, 0.04), (0, 0.04)], 32, 3), M['oakz'], T0 @ mov(sx * 0.4, sy * 0.39, 0.0))
    # ebonite flange discs, varnished former and the winding
    z0, z1 = 0.28, H - 0.52
    P.add(lathe([(0, z0), (0.28, z0, 0.012), (0.28, z0 + 0.042, 0.012), (0.2, z0 + 0.046), (0, z0 + 0.046)], 96), M['ebonite'], T0)
    P.add(lathe([(0, z1 - 0.046), (0.2, z1 - 0.046), (0.28, z1 - 0.042, 0.01), (0.28, z1, 0.012), (0, z1)], 96), M['ebonite'], T0)
    P.add(lathe([(0, z0 + 0.04), (0.19, z0 + 0.04), (0.19, z1 - 0.04), (0, z1 - 0.04)], 72, 0), M['varnish'], T0)
    wire = 0.0062 + 0.0004 * idx
    pts, nt = winding(0.19, z0 + 0.046, z1 - 0.046, wire, rng, ppt=24, slips=3 + idx, riders=2)
    P.add(tube(pts, wire, 7), M['copper'], T0)
    # shellac drips from the lower flange and a few over the turns
    for _ in range(5 + idx):
        a = rng.uniform(0, 6.28)
        drip(P, M, 0.277 * math.cos(a), 0.277 * math.sin(a), z0 + 0.0, rng, rng.uniform(0.03, 0.07), T0)
    for _ in range(4):
        a = rng.uniform(0, 6.28)
        zz = rng.uniform(z0 + 0.15, z1 - 0.3)
        drip(P, M, 0.205 * math.cos(a), 0.205 * math.sin(a), zz, rng, rng.uniform(0.03, 0.09), T0)
    # linen tape bands
    for zz in (z0 + 0.1, (z0 + z1) / 2 + rng.uniform(-0.1, 0.1), z1 - 0.1):
        P.add(lathe([(0.0, zz), (0.2, zz, 0.001), (0.2, zz + 0.026, 0.001), (0.0, zz + 0.026)], 72, 1), M['linen'], T0)
    # four oak pillars with bolted brass caps, oak top cap
    zt = H - 0.52 + 0.06
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = (sx * 0.34, sy * 0.33)
            P.add(box(0.055, 0.055, zt - 0.25, (c[0], c[1], 0.25 + (zt - 0.25) / 2), 0.006, 2), M['oakz'], T0)
            P.add(lathe([(0, 0), (0.036, 0, 0.004), (0.036, 0.008), (0.026, 0.016, 0.004), (0, 0.016)], 24, 2), M['brass'], T0 @ mov(c[0], c[1], zt))
    P.add(box(0.86, 0.84, 0.06, (0, 0, zt - 0.03), 0.012, 3), M['oak'], T0)
    P.add(box(0.5, 0.5, 0.02, (0, 0, zt + 0.01), 0.006, 2), M['ebonite'], T0)
    # brass rod, sleeve and ball
    P.add(lathe([(0, zt), (0.032, zt, 0.004), (0.032, zt + 0.05, 0.004), (0.02, zt + 0.07, 0.006), (0.0, zt + 0.07)], 40), M['brass'], T0)
    P.add(lathe([(0, zt + 0.06), (0.011, zt + 0.06), (0.011, H - 0.09), (0, H - 0.09)], 24, 0), M['brass'], T0)
    P.add(sphere(0.07, 96, 48, (0, 0, H - 0.07)), M['brass'], T0)
    P.add(lathe([(0.0, 0), (0.026, 0, 0.004), (0.026, 0.04, 0.004), (0, 0.04)], 32, 2), M['brass'], T0 @ mov(0, 0, H - 0.25))
    bolt(P, M['brass'], (0, 0, 0), 0.4, 0.006, 0.006, True, T0 @ mov(0.026, 0, H - 0.23) @ rot_y(math.pi / 2))
    P.add(torus(0.07, 0.0035, 96, 8, (0, 0, H - 0.07)), M['brass'], T0 @ rot_z(0.4))
    # binding posts on the plinth front and leads
    posts = []
    for k, sy in enumerate((-0.27, 0.27)):
        px = 0.37
        P.add(lathe([(0, 0), (0.035, 0, 0.004), (0.035, 0.012), (0.012, 0.02, 0.005), (0.012, 0.075, 0.003), (0.02, 0.08, 0.004), (0.02, 0.105, 0.004), (0.01, 0.11), (0, 0.11)], 36), M['brass'], T0 @ mov(px, sy, 0.22))
        P.add(lathe([(0, 0), (0.021, 0), (0.021, 0.014), (0, 0.014)], 8, 0), M['brass'], T0 @ mov(px, sy, 0.265))
        posts.append((px, sy, 0.31))
    # bottom lead: from the foot of the winding out through the flange to the post
    a0 = 0.0
    lead = [(0.205, 0, z0 + 0.05), (0.26, 0.02, z0 + 0.06), (0.30, 0.1, 0.24), (0.34, 0.2, 0.26), (0.37, -0.27 * -1 * 0.0 + 0.27, 0.31)]
    P.add(tube(spline(lead, 8), 0.0055, 8), M['copper'], T0)
    # top lead: from the last turn up to the rod foot
    lead2 = [(0.2 * math.cos(2 * math.pi * 0.0), 0.0, z1 - 0.05), (0.15, 0.1, z1 + 0.0), (0.06, 0.06, zt + 0.03), (0.0, 0.0, zt + 0.08)]
    P.add(tube(spline(lead2, 6), 0.0045, 7), M['copper'], T0)
    # a nameplate screwed to the plinth
    P.add(box(0.2, 0.004, 0.05, (0.462, 0.0, 0.1), 0.0012, 1), M['brass'], T0 @ rot_z(math.pi / 2))
    for dx in (-0.085, 0.085):
        bolt(P, M['brass'], (0, 0, 0), 0.2, 0.004, 0.003, False, T0 @ mov(0.464, dx, 0.1) @ rot_y(math.pi / 2))
    objs = P.flush()
    # a base frame wired to the floor-cable end: world position of the lead post
    post_w = T0 @ Vector((0.37, 0.27, 0.31))
    top_w = T0 @ Vector((0, 0, H))
    return objs, dict(post=tuple(post_w), top=tuple(top_w), T0=T0)


# ------------------------------------------------------------------------------------------------ resonators
def build_resonator(col, M, idx, ang, r):
    P = Part(col, f"Resonator{idx}", M)
    rng = random.Random(300 + idx)
    x, y, _ = polar(ang, r)
    T0 = mov(x, y, FL) @ rot_z(rng.uniform(0, 6.28))
    # turned oak base on a plinth
    P.add(lathe([(0, 0), (0.66, 0, 0.018), (0.66, 0.045, 0.02), (0.6, 0.075, 0.025), (0.5, 0.1, 0.02), (0, 0.1)], 96), M['oak'], T0)
    P.add(lathe([(0, 0.1), (0.5, 0.1, 0.004), (0.5, 0.125, 0.006), (0, 0.125)], 96), M['ebonite'], T0)
    for k in range(6):
        a = 2 * math.pi * (k + 0.5) / 6
        bolt(P, M['brass'], (0.545 * math.cos(a), 0.545 * math.sin(a), 0.075), a, 0.012, 0.01, True, T0)
    # primary: flat spiral of heavy copper tube on glass stand-offs
    turns = 6.5
    r0, r1 = 0.2, 0.5
    z0, z1 = 0.55, 0.64
    pts = []
    steps = int(turns * 40)
    for i in range(steps + 1):
        t = i / steps
        a = 2 * math.pi * turns * t
        rr = r0 + (r1 - r0) * t
        pts.append((rr * math.cos(a), rr * math.sin(a), z0 + (z1 - z0) * t + 0.0015 * math.sin(a * 3)))
    P.add(tube(pts, 0.0105, 12), M['copper'], T0)
    for k in range(6):
        th0 = math.radians(60 * k + 15)
        t = (k + th0 / (2 * math.pi)) / turns
        th = 2 * math.pi * turns * t
        rr = r0 + (r1 - r0) * t
        zz = z0 + (z1 - z0) * t
        px, py = rr * math.cos(th), rr * math.sin(th)
        top = zz - 0.015
        # glass stand-off, ribbed
        P.add(lathe([(0, 0.0), (0.03, 0, 0.004), (0.03, 0.03, 0.004), (0.02, 0.04, 0.006), (0.02, 0.06), (0.036, 0.075, 0.01), (0.02, 0.09, 0.006), (0.02, 0.12), (0.034, 0.135, 0.01), (0.02, 0.15, 0.006),
                     (0.02, top - 0.125 - 0.02), (0.0, top - 0.125 - 0.02)], 48), M['glass'], T0 @ mov(px, py, 0.125))
        P.add(lathe([(0, 0), (0.026, 0), (0.026, 0.01), (0.017, 0.02, 0.004), (0.017, 0.032), (0.009, 0.04), (0, 0.04)], 24, 2), M['brass'], T0 @ mov(px, py, top - 0.02))
        # saddle strap over the tube
        P.add(box(0.012, 0.03, 0.006, (px, py, zz + 0.0106), 0.002, 1, th + math.pi / 2), M['brass'], T0)
        bolt(P, M['brass'], (px, py, zz + 0.0136), th, 0.004, 0.004, False, T0)
    # primary leads to terminal posts
    for k, (pp, sg) in enumerate(((pts[0], 1), (pts[-1], -1))):
        lead = [pp, (pp[0] * 1.1, pp[1] * 1.1, 0.4), (0.62 * sg * 0.9, 0.2 * sg, 0.25), (0.595 * sg, 0.168 * sg, 0.205)]
        P.add(tube(spline(lead, 6), 0.007, 8), M['copper'], T0)
    rposts = []
    for sg in (1, -1):
        px, py = 0.595 * sg, 0.168 * sg
        P.add(lathe([(0, 0), (0.03, 0, 0.004), (0.03, 0.012), (0.012, 0.02, 0.005), (0.012, 0.07, 0.003), (0.019, 0.075, 0.004), (0.019, 0.1), (0.0, 0.104)], 32), M['brass'], T0 @ mov(px, py, 0.125))
        rposts.append(tuple(T0 @ Vector((px, py, 0.125 + 0.08))))
    # secondary former: varnished tube on an ebonite foot, fine wire turns
    zf0, zf1 = 0.18, 2.28
    P.add(lathe([(0, 0.125), (0.14, 0.125, 0.006), (0.14, 0.18, 0.01), (0.1, 0.24, 0.02), (0.095, zf0 + 0.1), (0, zf0 + 0.1)], 64), M['ebonite'], T0)
    P.add(lathe([(0, zf0), (0.088, zf0, 0.003), (0.088, zf1, 0.003), (0, zf1)], 64, 1), M['varnish'], T0)
    wire = 0.0022
    zw0, zw1 = 0.52, 2.12
    wp, nt = winding(0.088, zw0, zw1, wire, rng, ppt=16, sides=5, slips=4, riders=3, pitch_f=1.04)
    P.add(tube(wp, wire, 5), M['copper'], T0)
    for _ in range(5):
        a = rng.uniform(0, 6.28)
        drip(P, M, 0.093 * math.cos(a), 0.093 * math.sin(a), rng.uniform(zw0 + 0.1, zw1 - 0.2), rng, rng.uniform(0.025, 0.06), T0)
    # varnish-blob bands at the ends of the winding and silk binding
    for zz in (zw0 - 0.02, zw1 + 0.0):
        P.add(lathe([(0.0, zz), (0.0925, zz, 0.001), (0.0925, zz + 0.022, 0.001), (0.0, zz + 0.022)], 48, 1), M['linen'], T0)
    # top ebonite cap, brass neck, spun disc and the toroid
    P.add(lathe([(0, zf1 - 0.0), (0.12, zf1, 0.006), (0.12, zf1 + 0.04, 0.008), (0.06, zf1 + 0.06, 0.01), (0.0, zf1 + 0.06)], 64), M['ebonite'], T0)
    P.add(lathe([(0, zf1 + 0.05), (0.04, zf1 + 0.05), (0.034, zf1 + 0.25, 0.02), (0.05, zf1 + 0.3, 0.02), (0.0, zf1 + 0.3)], 48), M['brass'], T0)
    zt = 2.58
    V, F, _ = torus(0.33, 0.105, 128, 40)
    n = len(V)
    # dents and a weld seam
    for _ in range(5):
        d = np.array([rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 0.3)])
        d[:2] /= np.linalg.norm(d[:2]) + 1e-9
        cen = np.array([d[0] * 0.33, d[1] * 0.33, 0.0])
        dist = np.linalg.norm(V - cen, axis=1)
        w = np.exp(-(dist / rng.uniform(0.05, 0.1)) ** 2) * rng.uniform(0.003, 0.008)
        ctr = np.array([V[:, 0] - (V[:, 0] / np.maximum(np.hypot(V[:, 0], V[:, 1]), 1e-9)) * 0.33, V[:, 1] - (V[:, 1] / np.maximum(np.hypot(V[:, 0], V[:, 1]), 1e-9)) * 0.33, V[:, 2]]).T
        nn = ctr / (np.linalg.norm(ctr, axis=1)[:, None] + 1e-9)
        V = V - nn * w[:, None]
    ar = np.arctan2(V[:, 1], V[:, 0])
    P.add((V, F, None), M['brass'], T0 @ mov(0, 0, zt))
    # seam bead around the torus tube at one angle and an inner spun disc
    sa = rng.uniform(0, 6.28)
    P.add(torus(0.105, 0.004, 40, 8, (0, 0, 0)), M['brass'], T0 @ mov(0.33 * math.cos(sa), 0.33 * math.sin(sa), zt) @ rot_z(sa) @ rot_x(math.pi / 2))
    P.add(lathe([(0, 0), (0.1, -0.012, 0.006), (0.3, 0.02, 0.01), (0.31, 0.03), (0.3, 0.036, 0.004), (0.1, 0.006), (0.0, 0.018)], 96), M['brass'], T0 @ mov(0, 0, zt - 0.04))
    # discharge point on top
    P.add(lathe([(0, 0), (0.01, 0), (0.0035, 0.1), (0, 0.11)], 16, 0), M['brass'], T0 @ mov(0, 0, zt + 0.1))
    # a nameplate
    P.add(box(0.14, 0.004, 0.05, (0.64, 0, 0.05), 0.001, 1, math.pi / 2), M['brass'], T0)
    objs = P.flush()
    return objs, dict(T0=T0, top=tuple(T0 @ Vector((0, 0, zt + 0.21))), posts=rposts, toroid=tuple(T0 @ Vector((0.33, 0, zt))))


def build_res_arc(col, M, idx, top, toroid):
    """Two discharges per resonator: the discharge point on top to the toroid, and one arching over the toroid from rim to rim."""
    P = Part(col, f"Arc_Res{idx}", M)
    rng = random.Random(400 + idx)
    tip = np.array(top, float)
    tor = np.array(toroid, float)
    c = np.array([tip[0], tip[1], tor[2]])
    rd = _unit(np.array([tor[0] - c[0], tor[1] - c[1], 0.0]))
    pd = np.array([-rd[1], rd[0], 0.0])
    TR, Tr = 0.33, 0.105

    def ring(phi, v):
        ctr = c + TR * (math.cos(phi) * rd + math.sin(phi) * pd)
        return ctr + Tr * _unit(np.asarray(v, float)), _unit(np.asarray(v, float))

    phi_a = rng.uniform(0, 6.283)
    ctr_a = c + TR * (math.cos(phi_a) * rd + math.sin(phi_a) * pd)
    pa, na_ = ring(phi_a, tip - ctr_a)
    q0, m0 = _attach(col, tip, 0.03, [0, 0, 1.0], f"res{idx} needle tip")
    q1, m1 = _attach(col, pa, 0.04, na_, f"res{idx} toroid (needle arc)")
    arc(P, M, q0, q1, rng, 0.0007, 2, 0.25, 8, n0=m0, n1=m1)
    phi_b = phi_a + rng.uniform(2.0, 2.7) * rng.choice((-1, 1))
    phi_c = phi_b + rng.uniform(1.9, 2.5) * rng.choice((-1, 1))
    pb, nb_ = ring(phi_b, [0.0, 0.0, 1.0])
    pc_, nc_ = ring(phi_c, [0.0, 0.0, 1.0])
    r0, k0 = _attach(col, pb, 0.04, nb_, f"res{idx} toroid rim A")
    r1, k1 = _attach(col, pc_, 0.04, nc_, f"res{idx} toroid rim B")
    arc(P, M, r0, r1, rng, 0.0008, 2, 0.25, 8, n0=k0, n1=k1, bow=0.16)
    for _ in range(rng.randint(3, 5)):          # short streamers leaving the rim into the air and fading out
        phi = rng.uniform(0, 6.283)
        v = _unit(np.array([math.cos(phi) * rd[0] - math.sin(phi) * rd[1], math.cos(phi) * rd[1] + math.sin(phi) * rd[0], 0.0]) * 0.7 + np.array([0, 0, 0.7]))
        sp, sn = ring(phi, v)
        sp, sn = _attach(col, sp, 0.04, sn, f"res{idx} streamer root")
        aim = _unit(sn * 0.8 + _perp(sn, rng) * rng.uniform(0.2, 0.5) + np.array([0, 0, 0.25]))
        _twig(P, M, sp, sn, rng.uniform(0.12, 0.3), rng, 0.0006, 0.95, 1, 0.25, aim=aim)
    return _arc_flags(P.flush())


# ------------------------------------------------------------------------------------------------ spark ladder
def build_ladder(col, M, ang, r):
    P = Part(col, "Ladder", M)
    PA = Part(col, "Arc_Ladder", M)
    rng = random.Random(500)
    x, y, _ = polar(ang, r)
    rz = math.radians(ang) + math.pi / 2           # local x = tangent, y = radial out
    T0 = mov(x, y, FL) @ rot_z(rz)
    # oak sole plank with two porcelain feet and brass pillars
    P.add(box(1.2, 0.3, 0.05, (0, 0, 0.025), 0.01, 3), M['oak'], T0)
    for sx in (-1, 1):
        zbase = 0.05
        P.add(lathe([(0, 0), (0.07, 0, 0.006), (0.07, 0.02, 0.006), (0.045, 0.05, 0.015), (0.03, 0.1), (0.055, 0.13, 0.012), (0.03, 0.16), (0.055, 0.19, 0.012), (0.03, 0.22), (0.05, 0.25, 0.012), (0.04, 0.28, 0.01), (0, 0.28)], 56), M['porcelain'], T0 @ mov(sx * 0.1, 0, zbase))
        P.add(lathe([(0, 0), (0.05, 0, 0.004), (0.05, 0.02, 0.004), (0.028, 0.032, 0.005), (0.028, 0.06), (0.0, 0.06)], 32), M['brass'], T0 @ mov(sx * 0.1, 0, zbase + 0.28))
        for k in range(3):
            a = 2 * math.pi * k / 3 + rng.uniform(0, 1)
            bolt(P, M['iron'], (0.045 * math.cos(a) + sx * 0.1, 0.045 * math.sin(a), 0.05), a, 0.01, 0.01, True, T0)
        # diverging rod
        base = np.array([sx * 0.1, 0, zbase + 0.34])
        top = np.array([sx * 0.52, 0.0, 2.4])
        P.add(tube([base, top], 0.0125, 24), M['brass'], T0)
        P.add(sphere(0.026, 48, 24, tuple(top + [0, 0, 0.02])), M['brass'], T0)
        P.add(lathe([(0, 0), (0.02, 0, 0.003), (0.02, 0.012), (0, 0.012)], 24, 0), M['brass'], T0 @ mov(*base))
        # steady stays: porcelain spacers across the rods at three heights (not electrically bridging, mounted to a rear oak stay post)
    P.add(box(0.06, 0.06, 2.25, (0, -0.2, 1.17), 0.008, 2), M['oakz'], T0)
    P.add(box(0.26, 0.14, 0.05, (0, -0.2, 0.025), 0.008, 2), M['oak'], T0)
    for zz in (0.8, 1.35, 1.9):
        f = (zz - 0.34 - 0.05) / (2.4 - 0.39)
        xx = 0.1 + (0.52 - 0.1) * f
        P.add(lathe([(0, 0), (0.016, 0, 0.003), (0.016, 0.02, 0.004), (0.012, 0.03), (0.012, 0.18), (0.0, 0.18)], 24, 1), M['porcelain'], T0 @ mov(0, -0.2, zz) @ rot_y(math.pi / 2) @ mov(0, 0, 0) if False else T0 @ mov(0, -0.2, zz))
    for zz in (0.85, 1.4, 1.95):
        f = (zz - 0.39) / (2.4 - 0.39)
        for sx in (-1, 1):
            xx = sx * (0.1 + (0.52 - 0.1) * f)
            P.add(lathe([(0.0125, -0.02), (0.022, -0.02, 0.004), (0.022, 0.02, 0.004), (0.0125, 0.02)], 28, 2), M['brass'], T0 @ mov(xx, 0, zz))
            P.add(tube([(xx - sx * 0.02, 0, zz), (xx - sx * 0.05, 0, zz)], 0.007, 12), M['brass'], T0)
            P.add(sphere(0.0095, 24, 12, (xx - sx * 0.054, 0, zz)), M['brass'], T0)
    # arcs at three rungs, ball tip to ball tip (ends snapped to the real brass)
    objs = P.flush()
    for k, zz in enumerate((0.85, 1.4, 1.95)):
        f = (zz - 0.39) / (2.4 - 0.39)
        xx = 0.1 + (0.52 - 0.1) * f
        rr = random.Random(510 + k)
        wa = np.array(T0 @ Vector((-(xx - 0.0635), 0, zz)))
        wb = np.array(T0 @ Vector((xx - 0.0635, 0, zz)))
        ux = _unit(wb - wa)
        e0, f0 = _attach(col, wa, 0.02, ux, f"ladder rung {k} left ball")
        e1, f1 = _attach(col, wb, 0.02, -ux, f"ladder rung {k} right ball")
        arc(PA, M, e0, e1, rr, 0.0006, 2, 0.25, 7, n0=f0, n1=f1)
    objs = objs + _arc_flags(PA.flush())
    bot = tuple(T0 @ Vector((-0.1, 0, 0.39)))
    bot2 = tuple(T0 @ Vector((0.1, 0, 0.39)))
    return objs, dict(T0=T0, rod_a=bot, rod_b=bot2)


# ------------------------------------------------------------------------------------------------ generator and flywheel
def build_generator(col, M, ang, r):
    P = Part(col, "Generator", M)
    rng = random.Random(600)
    gx, gy, _ = polar(ang, r)
    n_in = np.array(facing(ang)[:2])
    t_dir = np.array([-n_in[1], n_in[0]])           # tangent: rotate inward normal by 90
    t_dir = t_dir if t_dir[1] > 0 else -t_dir
    base = np.array([gx, gy]) + 0.12 * t_dir
    # local frame: shaft axis = local +x = radial inward, local y = tangent (+ toward y>0), z up
    rz = math.atan2(n_in[1], n_in[0])
    T0 = mov(base[0], base[1], FL) @ rot_z(rz)
    if (T0.to_3x3() @ Vector((0, 1, 0))).y < 0:
        T0 = mov(base[0], base[1], FL) @ rot_z(rz + math.pi)
    # oak bed: two sleepers and a planked deck with a pit and a belt slot for the flywheel
    yw0, yw1 = -0.55, 2.15
    for sx in (-0.6, 0.5):
        P.add(box(0.24, yw1 - yw0 + 0.1, 0.15, (sx * 1.0, (yw0 + yw1) / 2, 0.075), 0.012, 3), M['oak'], T0)
    for x0_, x1_ in ((-1.02, -0.15), (0.15, 0.92)):
        n_pl = 4
        for i in range(n_pl):
            ya, yb_ = -0.6 + i * 1.1 / n_pl, -0.6 + (i + 1) * 1.1 / n_pl
            P.add(box(x1_ - x0_, yb_ - ya - 0.004, 0.05, ((x0_ + x1_) / 2 + rng.uniform(-0.004, 0.004), (ya + yb_) / 2, 0.175), 0.008, 2), M['oak'], T0)
    for i in range(7):
        ya, yb_ = 0.5 + i * 1.7 / 7, 0.5 + (i + 1) * 1.7 / 7
        P.add(box(1.94, yb_ - ya - 0.004, 0.05, (-0.05 + rng.uniform(-0.004, 0.004), (ya + yb_) / 2, 0.175), 0.008, 2), M['oak'], T0)
    for yy in (-0.45, 0.95, 2.05):
        P.add(box(1.94, 0.06, 0.03, (-0.05, yy, 0.215), 0.006, 2), M['iron'], T0) if False else None
    zb = 0.2
    # flywheel on axis y=0, z axle
    ZA = 0.95
    Rw = 0.85
    # pillow blocks
    for sx in (-0.38, 0.38):
        P.add(box(0.2, 0.26, 0.16, (sx, 0.0, zb + 0.08), 0.014, 3), M['iron'], T0)
        P.add(box(0.2, 0.26, 0.24, (sx, 0.0, zb + 0.28), 0.02, 3), M['iron'], T0)
    # cast A-frame stands under the shaft
    for sx in (-0.38, 0.38):
        P.add(lathe([(0, 0), (0.14, 0, 0.01), (0.14, 0.05), (0.1, 0.2, 0.05), (0.09, ZA - zb - 0.1), (0.13, ZA - zb - 0.03, 0.02), (0.0, ZA - zb)], 40), M['iron'], T0 @ mov(sx, 0, zb) @ rot_z(0))
        P.add(torus(0.12, 0.016, 48, 10, (0, 0, 0.0)), M['iron'], T0 @ mov(sx, 0, ZA) @ rot_y(math.pi / 2))
        for k in range(4):
            a = 2 * math.pi * k / 4 + 0.4
            bolt(P, M['iron'], (sx + 0.0, 0.0, 0.0), a, 0.011, 0.01, True, T0 @ mov(0.0, 0.1 * math.cos(a) + 0.0, zb + 0.16 + 0.0) if False else T0 @ mov(sx + 0.0, 0.0, zb + 0.16))
    # oil cups on top of the bearings
    for sx in (-0.38, 0.38):
        P.add(lathe([(0, 0), (0.016, 0), (0.016, 0.03), (0.034, 0.045, 0.01), (0.034, 0.075, 0.006), (0.03, 0.08), (0.02, 0.07), (0.0, 0.07)], 36), M['brass'], T0 @ mov(sx, 0.05, ZA + 0.14 - 0.0))
    # shaft
    P.add(lathe([(0, -0.62), (0.05, -0.62, 0.004), (0.05, 0.62, 0.004), (0, 0.62)], 48, 1), M['iron'], T0 @ mov(0, 0, ZA) @ rot_y(math.pi / 2))
    # hub and rim of the flywheel
    fx = 0.0
    FW = mov(0, 0, ZA) @ rot_y(math.pi / 2)         # lathe axis z -> shaft direction x ... wheel in the y-z plane
    ZW = T0 @ FW
    # hub
    P.add(lathe([(0, -0.1), (0.1, -0.1, 0.008), (0.14, -0.08, 0.02), (0.14, 0.08, 0.02), (0.1, 0.1, 0.008), (0, 0.1)], 56), M['iron'], ZW)
    P.add(lathe([(0.05, -0.06), (0.1, -0.06), (0.1, 0.06), (0.05, 0.06)], 40, 0), M['iron'], ZW)
    for k in range(6):
        a = 2 * math.pi * k / 6 + 0.1
        bolt(P, M['iron'], (0.115 * math.cos(a), 0.115 * math.sin(a), 0.085), a, 0.009, 0.008, True, ZW)
    # rim: cast section with flats and bevels
    P.add(lathe([(Rw - 0.055, -0.08), (Rw - 0.01, -0.08, 0.012), (Rw, -0.065, 0.01), (Rw, 0.065, 0.01), (Rw - 0.01, 0.08, 0.012), (Rw - 0.055, 0.08, 0.01), (Rw - 0.09, 0.05, 0.015), (Rw - 0.09, -0.05, 0.015), (Rw - 0.055, -0.08)], 160), M['iron'], ZW)
    # spokes: eight tapering ellipses meeting the hub and rim
    for k in range(8):
        a = 2 * math.pi * k / 8 + 0.03
        d = np.array([math.cos(a), math.sin(a), 0.0])
        pp = [d * 0.12, d * (Rw - 0.07)]
        n2 = 24
        pts = [pp[0] + (pp[1] - pp[0]) * i / (n2 - 1) for i in range(n2)]
        rad = [(0.036 * (1 - 0.45 * i / (n2 - 1))) for i in range(n2)]
        sec = [(math.cos(2 * math.pi * q / 16) * 1.0, math.sin(2 * math.pi * q / 16) * 0.55) for q in range(16)]
        P.add(sweep(pts, sec, rad, False, True, up=np.array([0, 0, 1.0])), M['iron'], ZW)
    # the belt pulley on the shaft, a cast boss, and a flange with set screw
    P.add(lathe([(0.04, 0.17), (0.07, 0.17, 0.006), (0.07, 0.34, 0.006), (0.04, 0.34)], 40, 1), M['iron'], ZW)
    P.add(lathe([(0, -0.22), (0.06, -0.22, 0.004), (0.06, -0.12, 0.004), (0, -0.12)], 40), M['iron'], ZW)
    Pd = Part(col, 'Dynamo', M)
    T0d = T0 @ mov(-0.3, 0, 0)
    # --- the dynamo, at y = 1.65: armature drum, commutator, field magnets, brushes, oil cups, belt pulley
    DY = 1.62
    DZ = zb + 0.6
    # pedestals
    for sx in (-0.38, 0.38):
        Pd.add(box(0.14, 0.22, 0.1, (sx, DY, zb + 0.05), 0.01, 2), M['iron'], T0d)
        Pd.add(lathe([(0, 0), (0.1, 0, 0.01), (0.07, 0.06, 0.02), (0.06, DZ - zb - 0.04), (0.09, DZ - zb - 0.0, 0.01), (0.0, DZ - zb)], 36), M['iron'], T0d @ mov(sx, DY, zb))
        Pd.add(box(0.12, 0.14, 0.012, (sx, DY, DZ + 0.052), 0.004, 1), M['iron'], T0d)
    Pd.add(lathe([(0, -0.55), (0.034, -0.55, 0.004), (0.034, 0.5, 0.004), (0, 0.5)], 32, 1), M['iron'], T0d @ mov(0, DY, DZ) @ rot_y(math.pi / 2))
    DA = T0d @ mov(0, DY, DZ) @ rot_y(math.pi / 2)
    # armature: laminated core with wire turns
    Pd.add(lathe([(0, -0.16), (0.12, -0.16, 0.006), (0.12, 0.16, 0.006), (0, 0.16)], 56, 1), M['iron'], DA)
    wp = []
    ww = 0.0035
    for i in range(78):
        for k in range(18):
            a = 2 * math.pi * (i * 18 + k) / 18.0
            wp.append((0.126 * math.cos(a), 0.126 * math.sin(a), -0.15 + 0.3 * (i + k / 18.0) / 78.0))
    Pd.add(tube(wp, ww, 6), M['copper'], DA)
    for zz in (-0.155, 0.155):
        Pd.add(lathe([(0, 0), (0.135, 0, 0.003), (0.135, 0.012, 0.003), (0, 0.012)], 48, 1), M['ebonite'], DA @ mov(0, 0, zz - 0.006))
    # commutator: 24 bars
    for k in range(24):
        a = 2 * math.pi * k / 24
        bw = 0.074 * math.pi * 2 / 24 * 0.85
        Pd.add(box(0.012, bw, 0.12, (0.0, 0.0, 0.0), 0.0012, 1), M['copper'], DA @ mov(0.0, 0.0, -0.31 + 0.0) @ rot_z(a) @ mov(0.073, 0.0, 0.0))
    Pd.add(lathe([(0, 0), (0.07, 0, 0.004), (0.07, 0.015), (0, 0.015)], 32, 1), M['ebonite'], DA @ mov(0, 0, -0.38))
    Pd.add(lathe([(0, 0), (0.07, 0, 0.004), (0.07, 0.015), (0, 0.015)], 32, 1), M['ebonite'], DA @ mov(0, 0, -0.245))
    # brush holders on a rocker arm
    for q in range(2):
        a = math.pi * q + 0.8
        Pd.add(box(0.03, 0.03, 0.05, (0, 0, 0), 0.004, 1), M['brass'], DA @ mov(0, 0, -0.31) @ rot_z(a) @ mov(0.115, 0, 0.0))
        Pd.add(box(0.016, 0.016, 0.04, (0, 0, 0), 0.002, 1), M['ebonite'], DA @ mov(0, 0, -0.31) @ rot_z(a) @ mov(0.092, 0, 0.0))
    Pd.add(torus(0.12, 0.007, 56, 8, (0, 0, 0)), M['brass'], DA @ mov(0, 0, -0.31))
    # field magnets: two iron cores either side, wound with thick coils, joined by a yoke above
    for sg in (-1, 1):
        cx = 0.0
        # pole shoes
        Pd.add(box(0.34, 0.22, 0.12, (0, sg * 0.0, 0.0), 0.012, 3), M['iron'], T0d @ mov(0, DY + sg * 0.0, DZ + sg * 0.0))  if False else None
    # horseshoe: iron limbs vertical either side of the armature, pole shoes face the drum
    for sy in (-1, 1):
        # limb and pole shoe
        Pd.add(lathe([(0, 0), (0.07, 0, 0.006), (0.07, 0.4, 0.006), (0, 0.4)], 40, 1), M['iron'], T0d @ mov(0, DY + sy * 0.34, DZ + 0.0))
        Pd.add(lathe([(0.14, -0.1), (0.15, -0.1, 0.004), (0.15, 0.1, 0.004), (0.14, 0.1)], 4, 0), M['iron'], T0d) if False else None
        # field winding about the limb
        fp = []
        nt = 38
        for i in range(nt):
            for k in range(20):
                a = 2 * math.pi * (i + k / 20.0)
                fp.append((0.085 * math.cos(a), 0.085 * math.sin(a), 0.06 + 0.3 * (i + k / 20.0) / nt))
        Pd.add(tube(fp, 0.0045, 6), M['copper'], T0d @ mov(0, DY + sy * 0.34, DZ))
        Pd.add(box(0.2, 0.09, 0.1, (0, sy * 0.19, 0.0), 0.012, 3), M['iron'], T0d @ mov(0, DY + 0.0, DZ + 0.0))
        for z in (0.06, 0.36):
            Pd.add(lathe([(0.0, 0), (0.1, 0, 0.003), (0.1, 0.012, 0.003), (0.0, 0.012)], 40, 1), M['ebonite'], T0d @ mov(0, DY + sy * 0.34, DZ + z - 0.006))
    Pd.add(box(0.2, 0.82, 0.1, (0, 0, 0), 0.016, 3), M['iron'], T0d @ mov(0, DY, DZ + 0.46))
    for sx in (-1, 1):
        for sy in (-1, 1):
            bolt(Pd, M['iron'], (sx * 0.07, DY + sy * 0.34, DZ + 0.51), sx + sy, 0.011, 0.01, True, T0d)
    # name plate and terminals on the yoke
    Pd.add(box(0.12, 0.004, 0.05, (0.0, 0.0, 0.0), 0.001, 1), M['brass'], T0d @ mov(0.1, DY, DZ + 0.46))
    posts = []
    for k, sy in enumerate((-0.2, 0.2)):
        Pd.add(lathe([(0, 0), (0.025, 0, 0.004), (0.025, 0.012), (0.01, 0.02, 0.005), (0.01, 0.07, 0.003), (0.016, 0.075, 0.004), (0.016, 0.095), (0.0, 0.098)], 32), M['brass'], T0d @ mov(0.0, DY + sy, DZ + 0.51))
        posts.append(tuple(T0d @ Vector((0.0, DY + sy, DZ + 0.51 + 0.05))))
    # belt pulley on the dynamo shaft
    Pd.add(lathe([(0.034, 0.0), (0.075, 0, 0.006), (0.095, 0.015, 0.01), (0.095, 0.11, 0.01), (0.075, 0.125, 0.006), (0.034, 0.125)], 48, 1), M['iron'], DA @ mov(0, 0, 0.3))
    # belt: open belt from the flywheel rim to the dynamo pulley, in the plane x = 0 (y, z coordinates)
    cF = np.array([0.0, ZA])
    cP = np.array([DY, DZ])
    RF, RP = Rw + 0.006, 0.1
    d = cP - cF
    dist = float(np.linalg.norm(d))
    ang0 = math.atan2(d[1], d[0])
    off = math.acos((RF - RP) / dist)
    loop = []
    def seg_pts(c0, Rr, a0, a1, n):
        return [(0.0, c0[0] + Rr * math.cos(a0 + (a1 - a0) * i / n), c0[1] + Rr * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n)]
    loop += seg_pts(cF, RF, ang0 + off, ang0 + 2 * math.pi - off, 60)
    ta, tb = np.array(loop[-1]), None
    pb = seg_pts(cP, RP, ang0 - off, ang0 + off, 16)
    def straight(p, q):
        p, q = np.array(p), np.array(q)
        k = max(2, int(np.linalg.norm(q - p) / 0.05))
        return [tuple(p + (q - p) * i / k) for i in range(1, k)]
    path = list(loop)
    path += straight(loop[-1], pb[0])
    path += pb
    path += straight(pb[-1], loop[0])
    P.add(sweep([np.array(q) for q in path], rrect(0.07, 0.0055, 5.0, 24), 1.0, True, False, up=np.array([1.0, 0.0, 0.0])), M['leather'], T0)
    # a laced joint in the belt
    P.add(box(0.07, 0.012, 0.02, (0, 0, 0), 0.003, 1), M['iron'], T0 @ mov(0.0, (cF[0] + cP[0]) / 2 + 0.12, 0.3))  if False else None
    P.add(box(0.2, 0.12, 0.05, (-0.8, 2.0, 0.305), 0.006, 2), M['porcelain'], T0)
    for dy in (-0.03, 0.03):
        P.add(lathe([(0, 0), (0.02, 0, 0.004), (0.02, 0.01), (0.009, 0.016, 0.004), (0.009, 0.1), (0.015, 0.104, 0.004), (0.015, 0.12), (0, 0.124)], 28), M['brass'], T0 @ mov(-0.8 + dy * 0, 2.0 + dy * 1.0, 0.33))
    objs = P.flush() + Pd.flush()
    posts = [tuple(T0 @ Vector(((-0.3), DY + sy, DZ + 0.51 + 0.05))) for sy in (-0.2, 0.2)]
    return objs, dict(T0=T0, posts=posts)



# ------------------------------------------------------------------------------------------------ the switch wall
def knife_switch(P, M, T, rng, thrown, handle=0.06):
    """Local frame: x across the board, y out of the board, z up. Hinge at the origin, blade runs +z, jaw at z = 0.34."""
    # ebonite base plate
    P.add(box(0.1, 0.014, 0.5, (0, 0.007, 0.17), 0.003, 2), M['ebonite'], T)
    # hinge block and jaw plates
    P.add(box(0.07, 0.03, 0.04, (0, 0.03, -0.0), 0.004, 2), M['brass'], T)
    P.add(lathe([(0, -0.045), (0.011, -0.045, 0.002), (0.011, 0.045, 0.002), (0, 0.045)], 20, 1), M['brass'], T @ mov(0, 0.032, 0.0) @ rot_y(math.pi / 2))
    bolt(P, M['brass'], (0.0, 0.0, 0.0), 0, 0.007, 0.006, True, T @ mov(0.045, 0.03, 0.0) @ rot_y(math.pi / 2))
    for sx in (-0.016, 0.016):
        P.add(box(0.006, 0.04, 0.07, (sx, 0.034, 0.34), 0.0015, 1), M['brass'], T)
    P.add(box(0.06, 0.03, 0.04, (0, 0.025, 0.40), 0.004, 2), M['brass'], T)
    # terminal screws
    for zz in (-0.04, 0.45):
        P.add(lathe([(0, 0), (0.013, 0, 0.003), (0.013, 0.012, 0.003), (0, 0.012)], 20, 1), M['brass'], T @ mov(0, 0.014, zz) @ rot_x(-math.pi / 2))
    # blade (a pair of flat bars with a turned handle) pivoting about the hinge pin
    ang = (math.radians(rng.uniform(55, 80)) if thrown else 0.0)
    Rb = T @ mov(0, 0.032, 0.0) @ rot_x(ang)
    for sx in (-0.011, 0.011):
        P.add(box(0.006, 0.016, 0.33, (sx, 0.0, 0.18), 0.0025, 2), M['brass'], Rb)
    P.add(box(0.032, 0.012, 0.01, (0, 0.0, 0.345), 0.003, 1), M['brass'], Rb)
    P.add(lathe([(0, 0.335), (0.012, 0.335, 0.003), (0.014, 0.35, 0.004), (0.017, 0.38, 0.006), (0.014, 0.42, 0.006), (0.0, 0.43)], 24), M['ebonite'], Rb @ rot_x(0) @ mov(0, 0, 0.0) @ rot_x(math.pi / 2) @ rot_x(-math.pi / 2) @ mov(0, 0, 0.0)) if False else None
    # handle: a turned ebonite knob on the end
    P.add(lathe([(0, 0), (0.011, 0, 0.003), (0.014, 0.012, 0.004), (0.02, 0.03, 0.008), (0.017, 0.056, 0.008), (0.0, 0.062)], 28), M['ebonite'], Rb @ mov(0, 0.0, 0.34) @ rot_x(-math.pi / 2) @ rot_x(math.pi / 2))
    # a cable lug on the hinge (copper strap down)
    P.add(box(0.04, 0.006, 0.12, (0.0, 0.052, -0.07), 0.002, 1), M['copper'], T)
    bolt(P, M['brass'], (0, 0.0, 0), 0.5, 0.006, 0.004, True, T @ mov(0.0, 0.056, -0.07) @ rot_x(-math.pi / 2))


def meter(P, M, T, rng, R=0.14, seed=0):
    """Dial meter facing +y (T maps the meter's y to the board's y)."""
    A = T @ rot_x(-math.pi / 2)         # lathe axis z -> board +y ... so use lathe() with z up and apply A
    # outer brass bezel with mounting flange
    P.add(lathe([(R + 0.03, 0), (R + 0.03, 0.01, 0.004), (R + 0.012, 0.012), (R + 0.012, 0.034, 0.005), (R - 0.006, 0.04, 0.005), (R - 0.012, 0.03), (R - 0.012, 0.012), (R - 0.03, 0.01),
                 (R - 0.03, 0.0)], 72), M['brass'], A)
    # enamel face
    P.add(lathe([(0, 0.004), (R - 0.01, 0.004, 0.002), (R - 0.01, 0.018), (0, 0.018)], 72, 1), M['enamel'], A)
    # screws on the flange
    for k in range(3):
        a = 2 * math.pi * k / 3 + rng.uniform(0, 1)
        P.add(lathe([(0, 0), (0.007, 0, 0.001), (0.007, 0.004, 0.002), (0, 0.005)], 14, 1), M['brass'], A @ mov((R + 0.021) * math.cos(a), (R + 0.021) * math.sin(a), 0.01))
    # scale: ticks on an arc above the pivot (board frame: x across, z up)
    piv = np.array([0.0, 0.0, -0.03 * R / 0.14])
    for i in range(21):
        t = -55 + 110 * i / 20
        a = math.radians(t)
        major = (i % 5 == 0)
        L = 0.017 if major else 0.01
        rr = R * 0.72
        cx = piv[0] + (rr) * math.sin(a)
        cz = piv[2] + (rr) * math.cos(a)
        P.add(box(0.0022 if major else 0.0012, 0.0012, L, (cx, 0.0185, cz), 0.0003, 1, -a) if False else box(0.0022 if major else 0.0012, 0.0012, L, (0, 0, 0), 0.0003, 1), M['wick'], T @ mov(cx, 0.0187, cz) @ rot_y(-a) if False else T @ mov(cx, 0.0187, cz) @ Matrix.Rotation(-a, 4, 'Y'))
    # red danger sector
    P.add(tube([(piv[0] + R * 0.8 * math.sin(math.radians(a)), 0.0189, piv[2] + R * 0.8 * math.cos(math.radians(a))) for a in np.linspace(30, 55, 9)], 0.0013, 5, caps=True), M['lamp_r'] if False else M['lamp_r'], T) if False else None
    # glass, bulged
    gR = R - 0.012
    P.add(lathe([(0, 0.032), (gR * 0.5, 0.0315), (gR * 0.82, 0.029, 0.01), (gR, 0.022), (gR, 0.0205), (gR * 0.82, 0.027), (gR * 0.5, 0.0295), (0, 0.0305)], 64, 0), M['glass_c'], A)
    # needle behind the glass with a hub
    na = math.radians(rng.uniform(-40, 40))
    nl = R * 0.8
    P.add(sweep([(0, 0.022, 0), (0, 0.022, nl)], [(0.0012, 0), (0.0003, 0.0008), (-0.0012, 0), (-0.0003, -0.0008)], 1.0, False, True, up=np.array([0, 1.0, 0])) if False else box(0.0022, 0.0015, nl, (0, 0, nl / 2), 0.0004, 1), M['wick'], T @ mov(piv[0], 0.0235, piv[2]) @ Matrix.Rotation(-na, 4, 'Y'))
    P.add(lathe([(0, 0), (0.008, 0, 0.002), (0.008, 0.004, 0.002), (0.004, 0.007), (0, 0.007)], 20, 1), M['brass'], A @ mov(piv[0], -piv[2] * 0 + 0.0, 0.0) @ mov(0, 0, 0.0235) if False else T @ mov(piv[0], 0.0235, piv[2]) @ rot_x(-math.pi / 2))


def lamp(P, M, T, kind):
    A = T @ rot_x(-math.pi / 2)
    P.add(lathe([(0.0, 0), (0.034, 0, 0.003), (0.034, 0.008, 0.004), (0.024, 0.012), (0.024, 0.024, 0.004), (0.03, 0.026, 0.003), (0.03, 0.036, 0.004), (0.0, 0.036)], 40), M['brass'], A)
    P.add(sphere(0.019, 40, 20, (0, 0, 0.052)), M[kind], A)


def lever(P, M, T, rng):
    # quadrant plate of ebonite with brass scale, iron pivot, long arm and handle, pawl stop
    P.add(lathe([(0, 0), (0.3, 0, 0.003), (0.3, 0.02, 0.003), (0, 0.02)], 60, 1), M['ebonite'], T @ rot_x(-math.pi / 2)) if False else None
    # quadrant as a swept arc of ebonite
    pts = [(0.28 * math.sin(math.radians(a)), 0.02, 0.28 * math.cos(math.radians(a)) - 0.0) for a in np.linspace(-62, 62, 30)]
    P.add(sweep(pts, [(0.012, 0.012), (-0.012, 0.012), (-0.012, -0.012), (0.012, -0.012)], 1.0, False, True, up=np.array([0, 1.0, 0])), M['brass'], T)
    P.add(box(0.5, 0.04, 0.34, (0, 0.025, 0.17), 0.012, 3), M['ebonite'], T)
    for k, a in enumerate(np.linspace(-62, 62, 13)):
        r_ = math.radians(a)
        P.add(box(0.003, 0.002, 0.02 if k % 2 == 0 else 0.012, (0, 0, 0), 0.0005, 1), M['brass'], T @ mov(0.24 * math.sin(r_), 0.047, 0.24 * math.cos(r_)) @ Matrix.Rotation(-r_, 4, 'Y'))
    P.add(lathe([(0, 0), (0.05, 0, 0.004), (0.05, 0.02, 0.004), (0.03, 0.03, 0.004), (0.03, 0.06), (0.0, 0.06)], 40), M['iron'], T @ mov(0, 0.045, 0.02) @ rot_x(-math.pi / 2))
    # the arm (thrown to about +25 degrees) and handle
    a = math.radians(24)
    Rb = T @ mov(0, 0.1, 0.02) @ Matrix.Rotation(-a, 4, 'Y')
    P.add(box(0.028, 0.012, 0.36, (0, 0, 0.18), 0.004, 2), M['iron'], Rb)
    P.add(lathe([(0, 0), (0.016, 0, 0.004), (0.022, 0.03, 0.01), (0.023, 0.1, 0.012), (0.016, 0.14, 0.008), (0.0, 0.148)], 36), M['ebonite'], Rb @ mov(0, 0, 0.34))
    P.add(box(0.02, 0.1, 0.014, (0, 0.0, 0.0), 0.003, 1), M['brass'], Rb @ mov(0, 0.0, 0.3)) if False else None
    bolt(P, M['brass'], (0, 0, 0.0), 0, 0.012, 0.008, True, T @ mov(0, 0.108, 0.02) @ rot_x(-math.pi / 2))


def build_switch_wall(col, M, ang, width, z0, z1):
    P = Part(col, "SwitchWall", M)
    rng = random.Random(700)
    O = np.array(polar(ang, 6.2))
    n = np.array(facing(ang))
    along = np.array([n[1], -n[0], 0.0])
    rz = math.atan2(along[1], along[0])
    T0 = mov(O[0], O[1], 0.0) @ rot_z(rz)
    yb = 0.17           # board back from the wall tangent plane
    t = 0.05            # slate thickness
    ys = yb + t / 2
    W, Hh = width, z1 - z0
    zc = (z0 + z1) / 2
    # oak battens and the slate
    for u in (-0.95, 0.0, 0.95):
        off = 6.2 - math.sqrt(6.2 ** 2 - u * u)
        P.add(box(0.1, yb - off + 0.03, Hh + 0.2, (u, (yb + off - 0.03) / 2 + 0.0, zc), 0.01, 2), M['oakz'], T0)
    P.add(box(W, t, Hh, (0, ys, zc), 0.006, 3), M['slate'], T0)
    # oak frame round the slate, proud of it
    fw = 0.07
    for (cx, cz, sx, sz) in ((0, z1 - fw / 2 + 0.0, W + 0.12, fw), (0, z0 + fw / 2, W + 0.12, fw)):
        P.add(box(sx, 0.07, sz, (cx, ys + 0.002, cz), 0.01, 3), M['oak'], T0)
    for cx in (-W / 2 - 0.03, W / 2 + 0.03):
        P.add(box(0.07, 0.07, Hh, (cx, ys + 0.002, zc), 0.01, 3), M['oak'], T0)
    yf = yb + t           # front face of the slate
    # bolts through the slate with washers
    for (u, v) in ((-W / 2 + 0.07, z1 - 0.1), (W / 2 - 0.07, z1 - 0.1), (-W / 2 + 0.07, z0 + 0.1), (W / 2 - 0.07, z0 + 0.1), (0.0, z1 - 0.1), (0.0, z0 + 0.1)):
        bolt(P, M['iron'], (0, 0, 0), rng.uniform(0, 1.0), 0.013, 0.012, True, T0 @ mov(u, yf, v) @ rot_x(-math.pi / 2))
    # --- dials (6) --------------------------------------------------------------
    labels = []
    for i in range(6):
        u = -0.85 + 0.34 * i
        R = 0.125 + rng.uniform(-0.006, 0.006)
        meter(P, M, T0 @ mov(u, yf, z1 - 0.22) @ rot_y(0), random.Random(710 + i), R, i)
        labels.append((u, z1 - 0.22 - R - 0.045, ["VOLTS", "AMPS", "KW", "CYCLES", "AMPS", "EARTH"][i]))
    txt = []
    for (u, zz, body) in labels:
        P.add(box(0.2, 0.004, 0.034, (u, yf + 0.002, zz), 0.0012, 1), M['enamel'], T0)
        txt.append(text(col, PFX + "SW_Txt_" + body, body, T0 @ mov(u, yf + 0.0045, zz), 0.022, M['wick']))
    # --- pilot lamps ----------------------------------------------------------
    kinds = ['lamp_a', 'lamp_r', 'lamp_g', 'lamp_a', 'lamp_a', 'lamp_r']
    for i in range(6):
        u = -0.85 + 0.34 * i + rng.uniform(-0.004, 0.004)
        lamp(P, M, T0 @ mov(u, yf, z1 - 0.5), kinds[i])
    # --- knife switches (2 rows of 4) ------------------------------------------
    k = 0
    for row, zz in enumerate((z1 - 1.1, z1 - 1.68)):
        for c in range(4):
            u = -0.78 + c * 0.52 + rng.uniform(-0.01, 0.01)
            thrown = (k in (1, 4, 6))
            knife_switch(P, M, T0 @ mov(u, yf, zz), random.Random(720 + k), thrown)
            P.add(box(0.075, 0.003, 0.03, (u - 0.11, yf + 0.0015, zz + 0.27), 0.001, 1), M['brass'], T0)
            text(col, PFX + f"SW_Txt_No{k}", f"No. {k + 1}", T0 @ mov(u - 0.11, yf + 0.0035, zz + 0.27), 0.017, M['wick'])
            k += 1
    # common copper bars along each row with porcelain standoffs, and a bus at the foot of the board
    for zz, tag in ((z1 - 1.1 - 0.07, 0), (z1 - 1.68 - 0.07, 1)):
        P.add(box(W - 0.3, 0.006, 0.026, (0, yf + 0.0345, zz), 0.002, 1), M['copper'], T0)
        for u in (-0.78, -0.26, 0.26, 0.78):
            bolt(P, M['brass'], (0, 0, 0), 0.3, 0.005, 0.004, True, T0 @ mov(u, yf + 0.0375, zz) @ rot_x(-math.pi / 2))
    zb = z0 + 0.07
    for off, th in ((0.0, 0.032), (0.07, 0.032)):
        P.add(box(W - 0.2, 0.012, th, (0, yf + 0.052, zb + off), 0.003, 1), M['copper'], T0)
    for u in np.linspace(-W / 2 + 0.2, W / 2 - 0.2, 6):
        P.add(lathe([(0, 0), (0.024, 0, 0.004), (0.024, 0.008), (0.015, 0.015, 0.004), (0.015, 0.03), (0.026, 0.036, 0.005), (0.026, 0.044), (0.015, 0.05, 0.004), (0.015, 0.06), (0, 0.06)], 32), M['porcelain'], T0 @ mov(u, yf + 0.0, zb + 0.035) @ rot_x(-math.pi / 2))
    # --- the big lever ------------------------------------------------------------
    lever(P, M, T0 @ mov(0, yf, z0 + 0.3), rng)
    # --- cleats and the cable down the wall ---------------------------------------
    objs = P.flush()
    cab_top = T0 @ Vector((0.75, yf + 0.05, zb + 0.02))
    return objs, dict(T0=T0, yf=yf, cab=tuple(cab_top), n=tuple(n), along=tuple(along))


# ------------------------------------------------------------------------------------------------ Leyden battery
def build_leyden(col, M, ang, r, top):
    P = Part(col, "Leyden", M)
    rng = random.Random(800)
    x, y, _ = polar(ang, r)
    rz = math.radians(ang) + math.pi / 2
    objs = timber.table(col, PFX + "Leyden_Bench", (x, y, FL), 2.4, 0.72, 0.86, rot_z=rz, seed=11, benches=False)
    T0 = mov(x, y, FL) @ rot_z(rz)
    zt = top - FL
    jars = []
    k = 0
    for row, yy in enumerate((-0.17, 0.17)):
        row_balls = []
        for c in range(6):
            xx = -1.0 + c * 0.4 + rng.uniform(-0.01, 0.01)
            yj = yy + rng.uniform(-0.01, 0.01)
            h = 0.31 + rng.uniform(-0.025, 0.025)
            R = 0.1 + rng.uniform(-0.006, 0.006)
            Tj = T0 @ mov(xx, yj, zt) @ rot_z(rng.uniform(0, 6.28))
            sc = rng.uniform(0.0, 1.0)
            # thick blown glass: outer wall, shoulder, neck and a rolled lip, inner surface
            outer = [(0, 0.0), (R - 0.012, 0.0, 0.01), (R, 0.014, 0.01), (R, h * 0.78, 0.012), (R * 0.72, h * 0.9, 0.04), (R * 0.48, h * 0.96, 0.02), (R * 0.46, h * 1.0, 0.004),
                     (R * 0.5, h * 1.012, 0.004), (R * 0.4, h * 1.012, 0.004), (R * 0.4, h * 0.96), (R * 0.58, h * 0.9, 0.02), (R - 0.011, h * 0.75, 0.02), (R - 0.011, 0.016, 0.01), (0.0, 0.012)]
            P.add(lathe(outer, 72, 3), M['glass'], Tj)
            # tin-foil coat: crinkled, torn at the top edge, partly lifted
            fh = h * (0.5 + 0.1 * rng.uniform(-1, 1))
            V, F, _ = lathe([(0, 0.012), (R + 0.0006, 0.012), (R + 0.0006, fh), (R, fh), (R, 0.012)], 72, 0)
            ang_ = np.arctan2(V[:, 1], V[:, 0])
            top_m = (V[:, 2] > fh - 0.001)
            V[top_m, 2] += 0.012 * np.sin(ang_[top_m] * rng.randint(5, 9) + rng.uniform(0, 6)) * np.sin(ang_[top_m] * 3 + sc) + 0.008 * rng.uniform(-1, 1)
            rr = np.hypot(V[:, 0], V[:, 1])
            crink = 0.0011 * np.sin(V[:, 2] * 150 + ang_ * 14) * np.sin(ang_ * 23 + V[:, 2] * 40 + sc * 9)
            V[:, 0] += np.cos(ang_) * crink
            V[:, 1] += np.sin(ang_) * crink
            P.add((V, F, None), M['foil'], Tj)
            # foil lap seam strip
            sa = rng.uniform(0, 6.28)
            P.add(box(0.003, 0.0015, fh - 0.03, (0, 0, 0), 0.0006, 1), M['foil'], Tj @ rot_z(sa) @ mov(R + 0.0012, 0, fh / 2 + 0.0))
            # turned oak lid with a brass rod through it, chain link, and the ball
            P.add(lathe([(0, 0), (R * 0.54, 0, 0.004), (R * 0.54, 0.012, 0.004), (R * 0.42, 0.016, 0.004), (R * 0.42, 0.03), (0.0, 0.03)], 48, 2), M['oakz'], Tj @ mov(0, 0, h * 1.012 - 0.002))
            rod_top = h * 1.012 + 0.2
            P.add(lathe([(0, 0.0), (0.0055, 0.0), (0.0055, rod_top - h * 1.012 - 0.02), (0, rod_top - h * 1.012 - 0.02)], 16, 0), M['brass'], Tj @ mov(0, 0, h * 1.012))
            bz = h * 1.012 + 0.2
            P.add(sphere(0.021, 72, 36, (0, 0, bz)), M['brass'], Tj)
            P.add(torus(0.021, 0.0016, 72, 6, (0, 0, bz)), M['brass'], Tj @ rot_z(0.2))
            row_balls.append(tuple(Tj @ Vector((0, 0, bz + 0.005))))
            jars.append(row_balls[-1])
            k += 1
        # copper bus: sagging wire from ball to ball
        for a, b in zip(row_balls[:-1], row_balls[1:]):
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2 - 0.035)
            pts = [(a[0], a[1], a[2] + 0.0), (a[0] * 0.75 + b[0] * 0.25, a[1] * 0.75 + b[1] * 0.25, a[2] - 0.016), mid, (a[0] * 0.25 + b[0] * 0.75, a[1] * 0.25 + b[1] * 0.75, b[2] - 0.016), (b[0], b[1], b[2])]
            P.add(tube(spline(pts, 6), 0.0032, 8), M['copper'])
    # a cross bus between the rows at one end and the lead post
    ends = [jars[0], jars[6]]
    pts = [ends[0], ((ends[0][0] + ends[1][0]) / 2, (ends[0][1] + ends[1][1]) / 2, ends[0][2] + 0.05), ends[1]]
    P.add(tube(spline(pts, 8), 0.0042, 8), M['copper'])
    # brass lead post on the end of the bench top
    lp = T0 @ Vector((-1.12, 0.0, zt))
    P.add(lathe([(0, 0), (0.035, 0, 0.004), (0.035, 0.012), (0.014, 0.02, 0.005), (0.014, 0.12, 0.004), (0.022, 0.125, 0.005), (0.022, 0.15, 0.005), (0.0, 0.155)], 36), M['brass'], mov(lp.x, lp.y, lp.z))
    # a wiring link from the first jar of the front row to this post
    j0 = jars[0]
    pts2 = [j0, (j0[0], j0[1], j0[2] + 0.05), ((j0[0] + lp.x) / 2, (j0[1] + lp.y) / 2, j0[2] + 0.02), (lp.x, lp.y, lp.z + 0.14)]
    P.add(tube(spline(pts2, 8), 0.0042, 8), M['copper'])
    objs2 = P.flush()
    return objs + objs2, dict(T0=T0, post=(lp.x, lp.y, lp.z + 0.15), jars=jars)


# ------------------------------------------------------------------------------------------------ cables
def cleat(P, M, base, nrm, up_dir=(0, 0, 1.0)):
    """A two-part porcelain cleat holding a vertical cable against the wall; base = wall-side point on the cable axis, nrm = out of the wall."""
    n = np.array(nrm, float)
    n /= np.linalg.norm(n)
    ang = math.atan2(n[1], n[0])
    T = mov(*base) @ rot_z(ang)
    P.add(box(0.025, 0.07, 0.05, (0.0125, 0, 0), 0.005, 2), M['porcelain'], T)
    P.add(box(0.012, 0.07, 0.05, (0.043, 0, 0), 0.004, 2), M['porcelain'], T)
    for dy in (-0.022, 0.022):
        bolt(P, M['iron'], (0, 0, 0), 0.4, 0.006, 0.005, True, T @ mov(0.049, dy, 0) @ rot_y(math.pi / 2))


def build_cables(col, M, info):
    P = Part(col, "Cables", M)
    rng = random.Random(900)
    r = 0.0185

    def V(*a):
        return np.array(a, float)

    def run(pts, sag=0.0, floor=False, seed=0, rr=r, ends=(True, True)):
        res = cable(P, M, pts, rr, seed, floor, 10, sag)
        dS = res[4] - res[0]
        dE = res[-1] - res[-5]
        if ends[0]:
            ferrule(P, M, res[0], dS, rr * 1.2, 0.06)
        if ends[1]:
            ferrule(P, M, res[-1], -dE, rr * 1.2, 0.06)
        return res

    def wob(pts, a, seed):
        q = random.Random(seed)
        out = [pts[0]]
        for p_ in pts[1:-1]:
            out.append(V(p_[0] + q.uniform(-a, a), p_[1] + q.uniform(-a, a), p_[2]))
        out.append(pts[-1])
        return out

    # 1: terminals to the table lugs ------------------------------------------------------------
    for i in (0, 1):
        tm = info.get(f"T{i}")
        if not tm:
            continue
        sg = 1 if i == 0 else -1
        lx, ly, lz, ang = tm['lugs'][0]
        d = V(math.cos(ang), math.sin(ang), 0)
        s0 = V(lx, ly, lz)
        pts = [s0, s0 + d * 0.15 + V(0, 0, -0.04), s0 + d * 0.3 + V(0, 0, -0.22), s0 + d * 0.5 + V(0, 0, -0.46), V(lx + d[0] * 0.75, ly + d[1] * 0.75, 0.02)]
        pts += [V(1.35 + 0.15 * sg * 0, 1.55 * sg, 0.02), V(1.75, 1.18 * sg, 0.03), V(1.78, 1.03 * sg, 0.1), V(1.7, 0.92 * sg, 0.32), V(1.52, 0.74 * sg, 0.72), V(1.34, 0.64 * sg, 0.97), V(1.27, 0.61 * sg, 1.0)]
        pts = wob(pts, 0.05, 10 + i)
        pts[5] = V(1.3 + 0.1, 1.5 * sg, 0.02)
        run(pts, 0.0, True, 20 + i)
    # 2: the induction coils slung to the +y terminal ------------------------------------------
    t0 = info.get("T0")
    for ci in range(3):
        c = info.get(f"C{ci}")
        if not t0 or not c:
            continue
        top = V(*c['top'])
        a = V(top[0], top[1], top[2] - 0.2 + 0.0)
        tcol = V(t0['collar'][0], t0['collar'][1], t0['zc'])
        u = tcol - V(a[0], a[1], tcol[2])
        u[2] = 0
        u /= np.linalg.norm(u)
        zr = t0['zc'] + (0.006, 0.026, 0.048)[ci]
        e = V(tcol[0] - u[0] * (0.165 - 0.004 * ci), tcol[1] - u[1] * (0.165 - 0.004 * ci), zr)
        a0 = a + u * 0.03 * 0
        pts = [a + V(0, 0, 0), a + u * 0.14 + V(0, 0, -0.06)]
        n = 4
        for k in range(1, n + 1):
            t = k / (n + 1)
            pts.append((a + u * 0.14 + V(0, 0, -0.06)) * (1 - t) + (e - u * 0.16) * t)
        pts += [e - u * 0.16, e - u * 0.02]
        run(pts, 0.38 + 0.12 * ci, False, 30 + ci)
    # 3: Leyden battery slung to the -y terminal -------------------------------------------------
    t1 = info.get("T1")
    y = info.get("Y")
    if t1 and y:
        a = V(*y['post'])
        tcol = V(t1['collar'][0], t1['collar'][1], t1['zc'])
        u = V(tcol[0] - a[0], tcol[1] - a[1], 0)
        u /= np.linalg.norm(u)
        e = V(tcol[0] - u[0] * 0.165, tcol[1] - u[1] * 0.165, t1['zc'] + 0.026)
        pts = [a, a + V(0, 0, 0.1), a + V(u[0] * 0.2, u[1] * 0.2, 0.2)]
        n = 5
        s_ = pts[-1]
        for k in range(1, n + 1):
            t = k / (n + 1)
            pts.append(s_ * (1 - t) + (e - u * 0.18) * t)
        pts += [e - u * 0.18, e - u * 0.02]
        run(pts, 0.5, False, 40)
    # 4: ladder -> -y terminal (floor), ladder -> resonator 0 posts -----------------------------
    L = info.get("L")
    if L and t1 and len(t1['lugs']) > 1:
        lx, ly, lz, ang = t1['lugs'][1]
        d = V(math.cos(ang), math.sin(ang), 0)
        s0 = V(lx, ly, lz)
        a = V(*L['rod_a'])
        pts = [s0, s0 + d * 0.15 + V(0, 0, -0.04), s0 + d * 0.3 + V(0, 0, -0.22), s0 + d * 0.5 + V(0, 0, -0.46), V(lx + d[0] * 0.75, ly + d[1] * 0.75, 0.02),
               V(1.6, -1.95, 0.02), V(2.7, -1.5, 0.02), V(3.5, -1.45, 0.02), V(a[0] - 0.55, a[1] - 0.25, 0.02), V(a[0] - 0.3, a[1] - 0.12, 0.1), V(a[0] - 0.12, a[1] - 0.04, 0.3), V(a[0], a[1], a[2] - 0.02)]
        pts = wob(pts, 0.05, 50)
        run(pts, 0.0, True, 51)
    R0 = info.get("R0")
    if L and R0:
        b = V(*L['rod_b'])
        e = V(*R0['posts'][1])
        pts = [b, V(b[0] + 0.15, b[1] + 0.05, b[2] - 0.15), V(b[0] + 0.35, b[1] + 0.1, 0.05), V((b[0] + e[0]) / 2, (b[1] + e[1]) / 2 - 0.1, 0.02), V(e[0] - 0.25, e[1] + 0.25, 0.03), V(e[0], e[1], e[2] - 0.1), e + V(0, 0, 0.0)]
        run(wob(pts, 0.04, 60), 0.0, True, 61)
    # 5: resonator 1 -> +y terminal second boss --------------------------------------------------
    R1 = info.get("R1")
    if R1 and t0 and len(t0['lugs']) > 1:
        lx, ly, lz, ang = t0['lugs'][1]
        d = V(math.cos(ang), math.sin(ang), 0)
        s0 = V(lx, ly, lz)
        e = V(*R1['posts'][0])
        pts = [s0, s0 + d * 0.15 + V(0, 0, -0.04), s0 + d * 0.3 + V(0, 0, -0.22), s0 + d * 0.5 + V(0, 0, -0.46), V(lx + d[0] * 0.75, ly + d[1] * 0.75, 0.02),
               V(-0.9, 3.15, 0.02), V(e[0] + 0.6, e[1] - 0.45, 0.02), V(e[0] + 0.25, e[1] - 0.2, 0.05), V(e[0] + 0.05, e[1] - 0.05, 0.22), e + V(0, 0, 0.0)]
        run(wob(pts, 0.05, 70), 0.0, True, 71)
    # 6: generator -> switch wall (left end) ------------------------------------------------------
    G, S = info.get("G"), info.get("S")
    if G and S:
        TG = G['T0']
        gp = TG @ Vector((-0.3, 1.82, 1.14))
        blk = TG @ Vector((-0.8, 2.03, 0.46))
        wps = [TG @ Vector(q) for q in ((-0.3, 1.82, 1.14), (-0.45, 1.88, 1.2), (-0.7, 1.98, 0.9), (-0.8, 2.03, 0.46))]
        run([V(*q) for q in wps], 0.0, False, 80)
        blk2 = TG @ Vector((-0.8, 1.97, 0.46))
        # from the second block post down off the bed and round the room to the board
        f = [TG @ Vector(q) for q in ((-0.8, 1.97, 0.46), (-0.8, 2.12, 0.42), (-0.78, 2.3, 0.2), (-0.82, 2.5, 0.05))]
        fl = [V(*q) for q in f]
        fl[-1][2] = 0.02
        T0s = S['T0']
        yf = S['yf']
        W_L = T0s @ Vector((-1.22, 0.16, 0.0))
        wall_pts = [T0s @ Vector(q) for q in ((-1.0, yf + 0.052, 0.82), (-1.09, yf + 0.06, 0.80), (-1.2, 0.2, 0.74), (-1.22, 0.165, 0.5), (-1.22, 0.165, 0.2), (-1.23, 0.17, 0.05))]
        mid = [V(-4.0, 4.3, 0.02), V(-4.95, 3.0, 0.02), V(-5.1, 1.7, 0.02), V(-4.95, 0.55, 0.02), V(-4.9, -0.55, 0.02), V(-5.0, -1.9, 0.02), V(-5.05, -3.0, 0.02)]
        full = fl + wob([fl[-1]] + mid, 0.1, 81)[1:] + [V(*wall_pts[-1])] + [V(*q) for q in wall_pts[::-1][1:]]
        run(full, 0.0, True, 82)
        # cleats up the wall on the left run
        for zc_ in (0.12, 0.34, 0.58):
            wl = T0s @ Vector((-1.22, 0.0, zc_))
            nn = T0s.to_3x3() @ Vector((0, 1, 0))
            cleat(P, M, (wl.x + nn.x * 0.1 - nn.x * 0.0, wl.y + nn.y * 0.1, wl.z), (nn.x, nn.y, 0))
        # the cover plank across the walking line
        P.add(box(0.2, 0.95, 0.05, (-4.92, 0.0, FL + 0.025), 0.014, 3), M['oak'])
        P.add(box(0.012, 0.95, 0.052, (-4.92 - 0.1, 0.0, FL + 0.026), 0.003, 1), M['iron'])
        P.add(box(0.012, 0.95, 0.052, (-4.92 + 0.1, 0.0, FL + 0.026), 0.003, 1), M['iron'])
        # 7: switch wall (right end) -> -y terminal third boss
        if t1 and len(t1['lugs']) > 2:
            lx, ly, lz, ang = t1['lugs'][2]
            d = V(math.cos(ang), math.sin(ang), 0)
            s0 = V(lx, ly, lz)
            wr = [T0s @ Vector(q) for q in ((1.0, yf + 0.052, 0.89), (1.09, yf + 0.06, 0.87), (1.2, 0.2, 0.74), (1.22, 0.165, 0.5), (1.22, 0.165, 0.2), (1.23, 0.17, 0.05))]
            pts = [V(*q) for q in wr] + [V(-3.55, -4.5, 0.02), V(-2.7, -3.9, 0.02), V(-1.8, -3.3, 0.02), V(-1.0, -2.9, 0.02), s0 + d * 0.75 + V(0, 0, 0)]
            pts[-1][2] = 0.02
            pts += [s0 + d * 0.5 + V(0, 0, -0.46), s0 + d * 0.3 + V(0, 0, -0.22), s0 + d * 0.15 + V(0, 0, -0.04), s0]
            run(wob(pts, 0.05, 90), 0.0, True, 91)
            for zc_ in (0.12, 0.34, 0.58):
                wl = T0s @ Vector((1.22, 0.0, zc_))
                nn = T0s.to_3x3() @ Vector((0, 1, 0))
                cleat(P, M, (wl.x + nn.x * 0.1, wl.y + nn.y * 0.1, wl.z), (nn.x, nn.y, 0))
    return P.flush()


# ------------------------------------------------------------------------------------------------ build
def build(col, spec):
    t0 = time.time()
    M = materials()
    out = []
    info = {}

    def run(label, fn, *a):
        try:
            return fn(*a)
        except Exception:
            print("APPARATUS FAILED:", label)
            traceback.print_exc()
            return None

    # terminals: each cast boss points at the thing its cable goes to
    lug_targets = [[(LUGS[0][0], LUGS[0][1]), polar(120, 4.6)[:2]],
                   [(LUGS[1][0], LUGS[1][1]), polar(345, 4.3)[:2], polar(225, 6.2)[:2]]]
    for i, (x, y) in enumerate(TERMS):
        r = run(f"terminal{i}", build_terminal, col, M, i, x, y, lug_targets[i])
        if r:
            out += r[0]
            info[f"T{i}"] = r[1]
    # hero arc
    out += run("heroarc", build_hero_arc, col, M, (TERMS[0][0], TERMS[0][1], SPH_Z), (TERMS[1][0], TERMS[1][1], SPH_Z)) or []
    for i, (a, rr, H) in enumerate(COILS):
        r = run(f"coil{i}", build_coil, col, M, i, a, rr, H)
        if r:
            out += r[0]
            info[f"C{i}"] = r[1]
    for i, (a, rr) in enumerate(RESON):
        r = run(f"res{i}", build_resonator, col, M, i, a, rr)
        if r:
            out += r[0]
            info[f"R{i}"] = r[1]
            out += run(f"resarc{i}", build_res_arc, col, M, i, r[1]['top'], r[1]['toroid']) or []
    r = run("ladder", build_ladder, col, M, *LADDER)
    if r:
        out += r[0]
        info['L'] = r[1]
    r = run("generator", build_generator, col, M, *GEN)
    if r:
        out += r[0]
        info['G'] = r[1]
    r = run("switch", build_switch_wall, col, M, SWB['angle'], SWB['width'], SWB['z0'], SWB['z1'])
    if r:
        out += r[0]
        info['S'] = r[1]
    r = run("leyden", build_leyden, col, M, LEYD[0], LEYD[1], 0.86 + FL)
    if r:
        out += r[0]
        info['Y'] = r[1]
    out += run("cables", build_cables, col, M, info) or []
    print("APPARATUS built", len(out), "objects", round(time.time() - t0, 1), "s")
    return out
