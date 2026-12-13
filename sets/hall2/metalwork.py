"""hall2 part: metalwork. Wheel chandeliers on chain, wall torches, everything laid on the long table, fire-irons.

Every piece is real geometry made with bmesh lathes (turned and spun work), sweeps along splines (forged bar, scrolls,
chain links, wax runs) and a few baked modifiers. Repeated things are a handful of differing meshes instanced with
random turns. Flames are three nested teardrop shells (veil, bright body, dark core) around a charred wick.

Assembler notes are at the bottom of the file (ASSEMBLER).
"""
import math
import os
import random

import bmesh
import bpy
from mathutils import Matrix, Vector, noise

try:
    import spec as _spec
except Exception:                                                     # pragma: no cover - the assembler always has spec
    _spec = None

PRE = "HALL2_Metalwork_"
MP = "MAT_h2_metalwork_"
TAU = 2 * math.pi
cos, sin, pi = math.cos, math.sin, math.pi

PIER_PROUD = 0.15          # how far the pier face stands into the room from the wall face; the torch back plates sit on it
RING_R = 1.3
PAN_X, PAN_Z, PAN_R = 0.11, 0.14, 0.078      # candle pan centre relative to the hoop (radial out, up) and its radius
HOOK_Z = 10.8
GATHER_Z = 7.6
N_CANDLES = (14, 16, 12)

# table candlesticks: x, y, kind, stem height, [(candle radius, candle height)]
STICKS = [
    (-7.3, 0.04, "pewter", 0.26, [(0.024, 0.11)]),
    (-6.3, -0.02, "candelabrum", 0.44, [(0.021, 0.17), (0.021, 0.075), (0.021, 0.12)]),
    (-1.35, 0.03, "iron", 0.42, [(0.027, 0.16)]),
    (2.5, -0.03, "candelabrum", 0.44, [(0.021, 0.09), (0.021, 0.15), (0.021, 0.055)]),
    (6.45, 0.02, "iron", 0.40, [(0.027, 0.07)]),
]
CANDELABRUM_ARM = (0.17, 0.33)                 # arm pan centre (x off the stem, z above the foot)


def _S(name, default):
    return getattr(_spec, name, default) if _spec else default


def _torch_sites(sp=None):
    X0, BAY, BAYS = _S("X0", -14.0), _S("BAY", 28.0 / 6), _S("BAYS", 6)
    Y0, Y1, TZ = _S("Y0", -7.0), _S("Y1", 7.0), _S("TORCH_Z", 2.45)
    out = []
    for side, y in ((1, Y1), (-1, Y0)):
        for b in range(1, BAYS):
            x = X0 + b * BAY
            if side == 1 and abs(x) < 3.5:
                continue
            out.append((x, y - side * PIER_PROUD, TZ, side))
    return out


TORCH_CUP = (0.30, 0.05, math.radians(16))     # cup foot (out from the plate, up) and its outward lean
TORCH_FLAME = 0.50                             # flame centre height along the torch axis from the cup foot


def _torch_flame_pos(site):
    x, y, z, side = site
    out = TORCH_CUP[0] + sin(TORCH_CUP[2]) * TORCH_FLAME
    return (x, y - side * out, z + TORCH_CUP[1] + cos(TORCH_CUP[2]) * TORCH_FLAME + 0.04)


def _stick_flames():
    top = _S("TABLE", {"top": 0.86})["top"] + 0.003
    out = []
    for (x, y, kind, H, cds) in STICKS:
        if kind == "candelabrum":
            pts = [(x - CANDELABRUM_ARM[0], y, top + CANDELABRUM_ARM[1]), (x, y, top + H), (x + CANDELABRUM_ARM[0], y, top + CANDELABRUM_ARM[1])]
        else:
            pts = [(x, y, top + H)]
        out.append([(p[0], p[1], p[2] + c[1] + 0.03) for p, c in zip(pts, cds)])
    return out


def _lights():
    L = []
    cz = _S("CHANDELIERS", {"z": 5.6})["z"]
    for i, x in enumerate(_S("CHANDELIERS", {"xs": (-8.5, -1.0, 6.5)})["xs"]):
        L.append((f"Metalwork_Chandelier_{i}", (x, 0.0, cz + 0.44), 300.0, (1.0, 0.6, 0.27), 0.45))
    for i, s in enumerate(_torch_sites()):
        L.append((f"Metalwork_Torch_{i}", _torch_flame_pos(s), 110.0, (1.0, 0.47, 0.15), 0.1))
    for i, fl in enumerate(_stick_flames()):
        c = [sum(p[k] for p in fl) / len(fl) for k in range(3)]
        L.append((f"Metalwork_TableCandle_{i}", (c[0], c[1], c[2] + 0.05), 9.0 * len(fl) + 5.0, (1.0, 0.62, 0.3), 0.03))
    return L


LIGHTS = _lights()

_SF = _stick_flames()
_SEAT_X = -8.0 + 6.5 * 15.0 / 14
TEST_VIEWS = [
    ((-8.4, -0.4, 1.7), (14.0, 0.6, 3.2), 18),                                   # 0 wide, the Door camera
    ((-6.85, -1.25, 5.05), (-8.3, -0.1, 5.8), 24),                               # 1 medium on a chandelier, ~2 m from its centre
    ((_SEAT_X + 0.22, -0.9, 1.2), (_SEAT_X - 0.1, -0.38, 0.875), 35),          # 2 place setting from 0.6 m
    ((_SF[2][0][0] + 0.2, -0.3, _SF[2][0][2] + 0.02), (_SF[2][0][0], _SF[2][0][1], _SF[2][0][2] - 0.03), 50),   # 3 a table candle flame from 0.4 m
    ((-1.0 + 1.75, -0.55, 5.95), (-1.0 + 1.36, 0.25, 5.84), 35),                 # 4 chandelier candles from under 1 m
    ((-3.75, -5.75, 2.65), (-4.667, -6.55, 2.72), 35),                           # 5 a wall torch
    ((-3.0, -1.5, 1.5), (-1.3, 0.05, 0.98), 28),                                 # 6 the table laid, medium
    ((-3.35, 4.1, 0.95), (-4.15, 5.3, 0.42), 30),
    ((-5.55, -0.85, 1.4), (-6.05, 0.05, 1.02), 35),                              # 8 west candelabrum and the flagon beside it                                 # 7 fire-irons and log basket
]


# ---------------------------------------------------------------------------------------------------------------- geometry kit
def _lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def chaikin(pts, it=2):
    """Corner-cutting: every corner of a hand-set profile comes out round."""
    for _ in range(it):
        out = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            out.append(_lerp(a, b, 0.25))
            out.append(_lerp(a, b, 0.75))
        out.append(pts[-1])
        pts = out
    return pts


def spline(pts, per=6):
    P = [Vector(p) for p in pts]
    out = []
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, len(P) - 1)]
        for k in range(per):
            t = k / per
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1])
    return out


def xz(pts, y=0.0):
    return [(p[0], y, p[1]) for p in pts]


def circ(r, n=8):
    return [(r * cos(TAU * i / n), r * sin(TAU * i / n)) for i in range(n)]


def rect(w, h, c=None):
    a, b = w / 2, h / 2
    c = min(a, b) * 0.35 if c is None else c
    return [(a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c), (-a + c, -b)]


def volute(p, heading, r0, r1, turns, sign=1, n=12):
    """A spiral leaving p along `heading`, curling to the `sign` side while its radius shrinks r0 -> r1."""
    cx, cy = p[0] + r0 * cos(heading + sign * pi / 2), p[1] + r0 * sin(heading + sign * pi / 2)
    a0 = heading - sign * pi / 2
    N = int(n * turns) + 1
    out = []
    for i in range(1, N + 1):
        t = i / N
        a, r = a0 + sign * TAU * turns * t, r0 + (r1 - r0) * t
        out.append((cx + r * cos(a), cy + r * sin(a)))
    return out


def heading(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def T(x, y=0.0, z=0.0):
    return Matrix.Translation((x, y, z))


def R(a, axis="Z"):
    return Matrix.Rotation(a, 4, axis)


class G:
    """A bmesh being filled with clean closed shells."""

    def __init__(self):
        self.bm = bmesh.new()
        self.gl = self.bm.verts.layers.float.new("glow")

    def loft(self, rings, mat=0, loop=False, cap=(False, False), glow=None, umat=None, capmat=None):
        bm, rv = self.bm, []
        for i, ring in enumerate(rings):
            vs = [bm.verts.new(p) for p in ring]
            gv = 0.0 if glow is None else glow[i]
            if gv:
                for v in vs:
                    v[self.gl] = gv
            rv.append(vs)
        m = len(rv)
        for i in range(m if loop else m - 1):
            a, b = rv[i], rv[(i + 1) % m]
            if len(a) == 1 and len(b) == 1:
                continue
            n = max(len(a), len(b))
            for j in range(n):
                k = (j + 1) % n
                if len(a) == 1:
                    f = (a[0], b[k], b[j])
                elif len(b) == 1:
                    f = (a[j], a[k], b[0])
                else:
                    f = (a[j], a[k], b[k], b[j])
                face = bm.faces.new(f)
                face.material_index = umat[j] if umat else mat
                face.smooth = True
        for want, vs in zip(cap, (rv[0], rv[-1])):
            if want and len(vs) > 2:
                face = bm.faces.new(vs)
                face.material_index = mat if capmat is None else capmat
                face.smooth = True
        return [v for r in rv for v in r]

    def lathe(self, prof, n=32, mat=0, M=None, f=None, glow=None, loop=False):
        rings, gl = [], []
        for (r, z) in prof:
            if r < 1e-7:
                p = Vector((0, 0, z))
                p = f(p, 0.0) if f else p
                rings.append([M @ p if M else p])
            else:
                ring = []
                for j in range(n):
                    a = TAU * j / n
                    p = Vector((r * cos(a), r * sin(a), z))
                    p = f(p, a) if f else p
                    ring.append(M @ p if M else p)
                rings.append(ring)
            gl.append(glow(r, z) if glow else 0.0)
        return self.loft(rings, mat, loop=loop, glow=gl)

    def sweep(self, path, sec, scale=None, twist=None, up=None, mat=0, M=None, cap=True, glow=None, umat=None, capmat=None):
        path = [Vector(p) for p in path]
        m = len(path)
        u = Vector(up) if up else None
        rings = []
        for i in range(m):
            t = (path[min(i + 1, m - 1)] - path[max(i - 1, 0)]).normalized()
            if u is None:
                u = Vector((0, 0, 1)) if abs(t.z) < 0.9 else Vector((1, 0, 0))
            u = u - t * u.dot(t)
            if u.length < 1e-6:
                u = t.orthogonal()
            u.normalize()
            v = t.cross(u)
            s = 1.0 if scale is None else scale[i]
            sx, sy = (s, s) if isinstance(s, (int, float)) else s
            if abs(sx) < 1e-6 and abs(sy) < 1e-6:
                ring = [path[i].copy()]
            else:
                tw = twist[i] if twist else 0.0
                c, sn = cos(tw), sin(tw)
                ring = [path[i] + u * (x * sx * c - y * sy * sn) + v * (x * sx * sn + y * sy * c) for x, y in sec]
            if M:
                ring = [M @ p for p in ring]
            rings.append(ring)
        return self.loft(rings, mat, cap=(cap, cap), glow=glow, umat=umat, capmat=capmat)

    def torus(self, M, rmaj, rmin, n=24, k=8, mat=0, f=None):
        return self.lathe([(rmaj + rmin * cos(TAU * i / k), rmin * sin(TAU * i / k)) for i in range(k)], n, mat, M, f, loop=True)

    def dome(self, M, r, h=None, n=8, mat=0):
        h = r * 0.62 if h is None else h
        return self.lathe([(r, -h * 0.2), (r, 0.0), (r * 0.9, h * 0.45), (r * 0.62, h * 0.82), (r * 0.3, h * 0.97), (0, h)], n, mat, M)

    def mesh(self, name, mats, sharp=38):
        bm = self.bm
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        me = bpy.data.meshes.new(PRE + name)
        bm.to_mesh(me)
        bm.free()
        for m in mats:
            me.materials.append(m)
        try:
            me.set_sharp_from_angle(angle=math.radians(sharp))
        except Exception:
            pass
        return me


def bake(me, col, mods):
    """Run real modifiers over a mesh once and keep the result, so instances stay cheap."""
    ob = bpy.data.objects.new(PRE + "tmp", me)
    col.objects.link(ob)
    for kind, props in mods:
        m = ob.modifiers.new(kind, kind)
        for k, v in props.items():
            setattr(m, k, v)
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    out = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
    name = me.name
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    out.name = name
    return out


def put(name, me, col, M=None):
    ob = bpy.data.objects.new(PRE + name, me)
    col.objects.link(ob)
    if M is not None:
        ob.matrix_world = M
    return ob


def child(col, name):
    c = bpy.data.collections.new(PRE + name)
    col.children.link(c)
    return c


# ------------------------------------------------------------------------------------------------------------------ materials
class NT:
    def __init__(self, name, principled=True):
        old = bpy.data.materials.get(MP + name)
        if old:
            bpy.data.materials.remove(old)
        self.m = bpy.data.materials.new(MP + name)
        self.m.use_nodes = True
        self.nt = self.m.node_tree
        self.nt.nodes.clear()
        self.out = self.new("ShaderNodeOutputMaterial")
        self.b = None
        if principled:
            self.b = self.new("ShaderNodeBsdfPrincipled")
            self.link(self.b.outputs[0], self.out.inputs[0])
        self._co = None

    def new(self, t):
        return self.nt.nodes.new(t)

    def link(self, a, b):
        self.nt.links.new(a, b)

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.link(v, sock)
        else:
            if isinstance(v, tuple) and len(v) == 3 and sock.type == "RGBA":
                v = (*v, 1.0)
            sock.default_value = v

    def set(self, name, v):
        self.put(self.b.inputs[name], v)

    def co(self, scale=None, rot=None):
        if self._co is None:
            tc, oi = self.new("ShaderNodeTexCoord"), self.new("ShaderNodeObjectInfo")
            mul = self.new("ShaderNodeVectorMath")
            mul.operation = "SCALE"
            mul.inputs[0].default_value = (31.0, 17.0, 23.0)
            self.link(oi.outputs["Random"], mul.inputs["Scale"])
            add = self.new("ShaderNodeVectorMath")
            self.link(tc.outputs["Object"], add.inputs[0])
            self.link(mul.outputs[0], add.inputs[1])
            self._co = add.outputs[0]
        if scale is None and rot is None:
            return self._co
        mp = self.new("ShaderNodeMapping")
        self.link(self._co, mp.inputs["Vector"])
        mp.inputs["Scale"].default_value = scale or (1, 1, 1)
        mp.inputs["Rotation"].default_value = rot or (0, 0, 0)
        return mp.outputs[0]

    def noise(self, scale, detail=4.0, rough=0.55, vec=None):
        n = self.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        self.link(vec or self.co(), n.inputs["Vector"])
        return n.outputs[0]

    def voro(self, scale, vec=None, feature="SMOOTH_F1"):
        n = self.new("ShaderNodeTexVoronoi")
        n.feature = feature
        n.inputs["Scale"].default_value = scale
        self.link(vec or self.co(), n.inputs["Vector"])
        return n.outputs[0]

    def ramp(self, fac, stops, interp="LINEAR"):
        r = self.new("ShaderNodeValToRGB")
        r.color_ramp.interpolation = interp
        el = r.color_ramp.elements
        for i, (pos, c) in enumerate(stops):
            e = el[i] if i < 2 else el.new(pos)
            e.position = pos
            e.color = (c, c, c, 1) if isinstance(c, (int, float)) else (*c, 1)
        self.put(r.inputs["Fac"], fac)
        return r.outputs[0]

    def math(self, op, a, b=None, clamp=False):
        n = self.new("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        return n.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        n = self.new("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", blend
        self.put(n.inputs[0], fac)
        self.put(n.inputs[6], a)
        self.put(n.inputs[7], b)
        return n.outputs[2]

    def bump(self, height, strength=0.3, dist=0.001, normal=None):
        n = self.new("ShaderNodeBump")
        n.inputs["Strength"].default_value, n.inputs["Distance"].default_value = strength, dist
        self.put(n.inputs["Height"], height)
        if normal is not None:
            self.link(normal, n.inputs["Normal"])
        if self.b:
            self.link(n.outputs[0], self.b.inputs["Normal"])
        return n.outputs[0]

    def attr(self, name="glow"):
        n = self.new("ShaderNodeAttribute")
        n.attribute_name = name
        return n.outputs["Fac"]


def mat_iron(name="iron", rust=0.5):
    t = NT(name)
    big, mid, fine = t.noise(3.2, 5, 0.6), t.noise(17, 3, 0.5), t.noise(140, 3, 0.6)
    rm = t.ramp(t.math("ADD", t.math("MULTIPLY", big, 0.72), t.math("MULTIPLY", fine, 0.28)), [(0.62 - rust * 0.16, 0.0), (0.72 - rust * 0.12, 1.0)])
    scale_c = t.mix(mid, (0.025, 0.024, 0.023), (0.085, 0.08, 0.075))
    rust_c = t.mix(fine, (0.06, 0.026, 0.012), (0.15, 0.07, 0.03))
    t.set("Base Color", t.mix(rm, scale_c, rust_c))
    t.set("Metallic", t.math("SUBTRACT", 0.82, t.math("MULTIPLY", rm, 0.75)))
    t.set("Roughness", t.math("ADD", t.ramp(mid, [(0.3, 0.36), (0.7, 0.56)]), t.math("MULTIPLY", rm, 0.35), clamp=True))
    ham = t.voro(46)
    pit = t.math("MULTIPLY", fine, 0.35)
    n1 = t.bump(ham, 0.55, 0.004)
    t.bump(t.math("ADD", pit, t.math("MULTIPLY", rm, 0.5)), 0.4, 0.0012, n1)
    return t.m


def mat_pewter(name="pewter", bright=(0.47, 0.485, 0.52), dark=(0.045, 0.047, 0.052), tarnish=0.35, rough=0.2, rust=False):
    t = NT(name)
    big, fine = t.noise(6.5, 5, 0.6), t.noise(70, 3, 0.6)
    tn = t.ramp(t.math("ADD", t.math("MULTIPLY", big, 0.75), t.math("MULTIPLY", fine, 0.25)), [(0.6 - tarnish * 0.3, 0.0), (0.82 - tarnish * 0.2, 1.0)])
    scr = None
    for k, (rz, ln) in enumerate(((0.5, 24), (1.45, 30), (2.3, 20), (2.95, 36), (0.05, 28), (1.9, 44))):
        sk = t.ramp(t.noise(1.0, 1, 0.4, t.co((ln, 900, 900), (0.08 * k, -0.06 * k, rz))), [(0.66, 0.0), (0.7, 1.0)])
        scr = sk if scr is None else t.math("MAXIMUM", scr, sk)
    geo = t.new("ShaderNodeNewGeometry")
    worn = t.ramp(geo.outputs["Pointiness"], [(0.535, 0.0), (0.61, 1.0)])           # rims and beads rubbed bright
    recess = t.ramp(geo.outputs["Pointiness"], [(0.43, 1.0), (0.495, 0.0)])         # tarnish lies in the hollows
    tn = t.math("MULTIPLY", t.math("MAXIMUM", t.math("MULTIPLY", tn, 0.75), recess), t.math("SUBTRACT", 1.0, t.math("MULTIPLY", worn, 0.9)))
    col = t.mix(t.math("MULTIPLY", worn, 0.4), t.mix(tn, bright, dark), (0.8, 0.82, 0.86))
    if rust:
        rm = t.ramp(t.noise(55, 4, 0.7), [(0.6, 0.0), (0.7, 1.0)])
        col = t.mix(rm, col, (0.16, 0.065, 0.025))
        t.set("Metallic", t.math("SUBTRACT", 1.0, t.math("MULTIPLY", rm, 0.8)))
    else:
        t.set("Metallic", 1.0)
    t.set("Base Color", t.mix(t.math("MULTIPLY", scr, 0.35), col, (0.75, 0.74, 0.72)))
    t.set("Roughness", t.math("SUBTRACT", t.math("ADD", t.math("ADD", rough, t.math("MULTIPLY", tn, 0.4)), t.math("MULTIPLY", scr, 0.14)), t.math("MULTIPLY", worn, 0.07), clamp=True))
    h = t.math("SUBTRACT", t.math("MULTIPLY", fine, 0.2), scr)
    t.bump(h, 0.35, 0.0006)
    return t.m


def mat_wax():
    t = NT("tallow")
    c = t.mix(t.noise(30, 3, 0.5), (0.74, 0.58, 0.31), (0.56, 0.41, 0.2))
    dirt = t.ramp(t.noise(9, 4, 0.6), [(0.45, 0.0), (0.75, 0.45)])
    c = t.mix(dirt, c, (0.28, 0.2, 0.1))
    gl = t.attr()
    t.set("Base Color", c)
    t.set("Roughness", 0.4)
    t.set("Subsurface Weight", 0.55)
    t.set("Subsurface Radius", (1.0, 0.5, 0.22))
    t.set("Subsurface Scale", 0.02)
    t.set("Emission Color", (1.0, 0.42, 0.1))
    t.set("Emission Strength", t.math("MULTIPLY", gl, 1.6))
    t.bump(t.noise(160, 3, 0.6), 0.12, 0.0006)
    return t.m


def mat_molten():
    t = NT("tallow_molten")
    t.set("Base Color", (0.9, 0.6, 0.24))
    t.set("Roughness", 0.06)
    t.set("Subsurface Weight", 0.6)
    t.set("Subsurface Radius", (1.0, 0.5, 0.2))
    t.set("Subsurface Scale", 0.01)
    t.set("Emission Color", (1.0, 0.5, 0.14))
    t.set("Emission Strength", 2.2)
    return t.m


def mat_wick():
    t = NT("wick")
    gl = t.attr()
    t.set("Base Color", (0.012, 0.01, 0.009))
    t.set("Roughness", 1.0)
    t.set("Emission Color", (1.0, 0.28, 0.04))
    t.set("Emission Strength", t.math("MULTIPLY", t.math("POWER", gl, 3.0), 9.0))
    return t.m


def mat_flame(name, colours, strength, alpha, power=1.4, mult=1.0, breakup=False):
    t = NT(name, principled=False)
    h = t.attr()
    lw = t.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.42
    face = t.math("POWER", t.math("SUBTRACT", 1.0, lw.outputs["Facing"], clamp=True), power)
    lp = t.new("ShaderNodeLightPath")
    a = t.math("MULTIPLY", t.math("MULTIPLY", face, t.ramp(h, alpha)), t.math("SUBTRACT", 1.0, lp.outputs["Is Shadow Ray"]))
    if breakup:                                                                    # streaks torn out of the fire, more toward the tips
        br = t.ramp(t.noise(1.0, 3, 0.6, t.co((34, 34, 9))), [(0.36, 0.0), (0.6, 1.0)])
        keep = t.math("MAXIMUM", br, t.ramp(h, [(0.08, 1.0), (0.4, 0.0)]))
        a = t.math("MULTIPLY", a, keep)
    em = t.new("ShaderNodeEmission")
    t.put(em.inputs["Color"], t.ramp(h, colours))
    t.put(em.inputs["Strength"], t.math("MULTIPLY", t.ramp(h, strength), mult))
    tr = t.new("ShaderNodeBsdfTransparent")
    mx = t.new("ShaderNodeMixShader")
    t.put(mx.inputs[0], a)
    t.link(tr.outputs[0], mx.inputs[1])
    t.link(em.outputs[0], mx.inputs[2])
    t.link(mx.outputs[0], t.out.inputs[0])
    try:
        t.m.cycles.emission_sampling = "NONE"
    except Exception:
        pass
    return t.m


def mat_core():
    t = NT("flame_core", principled=False)
    lw = t.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5
    tr = t.new("ShaderNodeBsdfTransparent")
    t.put(tr.inputs["Color"], t.ramp(lw.outputs["Facing"], [(0.2, (0.16, 0.08, 0.06)), (0.95, (1.0, 1.0, 1.0))]))
    t.link(tr.outputs[0], t.out.inputs[0])
    return t.m


def mat_wood(name, a, b, grain=(4, 90, 90), rough=0.6):
    t = NT(name)
    g = t.noise(1.0, 5, 0.6, t.co(grain))
    st = t.ramp(t.noise(7, 4, 0.6), [(0.35, 0.55), (0.7, 1.0)])
    t.set("Base Color", t.mix(1.0, t.mix(t.ramp(g, [(0.3, 0.0), (0.7, 1.0)]), a, b), st, "MULTIPLY"))
    t.set("Roughness", t.ramp(g, [(0.3, rough - 0.12), (0.7, rough + 0.15)]))
    cuts = t.ramp(t.noise(1.0, 2, 0.5, t.co((14, 700, 700), (0.1, 0.2, 0.9))), [(0.62, 0.0), (0.66, 1.0)])
    t.bump(t.math("SUBTRACT", g, t.math("MULTIPLY", cuts, 1.5)), 0.5, 0.0012)
    return t.m


def mat_bark():
    t = NT("bark")
    v = t.voro(1.0, t.co((5, 26, 26)), "DISTANCE_TO_EDGE")
    n = t.noise(40, 4, 0.6)
    crack = t.ramp(v, [(0.0, 0.0), (0.3, 1.0)])
    t.set("Base Color", t.mix(crack, (0.012, 0.009, 0.007), t.mix(n, (0.02, 0.015, 0.011), (0.055, 0.042, 0.03))))
    t.set("Roughness", 0.92)
    t.bump(t.math("ADD", crack, t.math("MULTIPLY", n, 0.4)), 0.9, 0.008)
    return t.m


def mat_logend():
    t = NT("log_end")
    w = t.new("ShaderNodeTexWave")
    w.wave_type, w.rings_direction = "RINGS", "X"
    w.inputs["Scale"].default_value, w.inputs["Distortion"].default_value = 28.0, 3.0
    t.link(t.co(), w.inputs["Vector"])
    t.set("Base Color", t.mix(w.outputs[0], (0.1, 0.065, 0.035), (0.2, 0.135, 0.075)))
    t.set("Roughness", 0.85)
    t.bump(w.outputs[0], 0.4, 0.002)
    return t.m


def mat_clay():
    t = NT("stoneware")
    n, sp = t.noise(9, 4, 0.6), t.ramp(t.noise(260, 2, 0.5), [(0.62, 0.0), (0.7, 1.0)])
    t.set("Base Color", t.mix(sp, t.mix(n, (0.07, 0.032, 0.016), (0.2, 0.105, 0.045)), (0.03, 0.02, 0.012)))
    t.set("Roughness", t.ramp(n, [(0.3, 0.16), (0.7, 0.4)]))
    t.set("Coat Weight", 0.5)
    t.set("Coat Roughness", 0.12)
    t.bump(t.math("ADD", t.noise(60, 3, 0.5), sp), 0.15, 0.001)
    return t.m


def mat_plain(name, colour, rough, **kw):
    t = NT(name)
    t.set("Base Color", colour)
    t.set("Roughness", rough)
    for k, v in kw.items():
        t.set(k, v)
    return t.m


def mat_salt():
    t = NT("salt")
    t.set("Base Color", (0.72, 0.7, 0.66))
    t.set("Roughness", 0.85)
    t.set("Subsurface Weight", 0.3)
    t.set("Subsurface Scale", 0.004)
    t.bump(t.noise(900, 2, 0.8), 0.9, 0.001)
    return t.m


def mat_rag():
    """Pitch-soaked sacking: a coarse weave low down, black alligatored char near the fire, where only the cracks glow (attribute "glow")."""
    t = NT("pitch_rag")
    h = t.attr()
    n, f = t.noise(55, 4, 0.7), t.noise(260, 3, 0.7)
    weave = t.math("MULTIPLY", t.ramp(t.noise(1.0, 2, 0.5, t.co((90, 90, 620))), [(0.35, 0.0), (0.65, 1.0)]), t.ramp(t.noise(1.0, 2, 0.5, t.co((520, 520, 60))), [(0.30, 0.25), (0.65, 1.0)]))
    wet = t.ramp(t.noise(18, 4, 0.65), [(0.42, 0.0), (0.60, 1.0)])                 # where the pitch lies thick and shines a little
    cloth = t.mix(weave, (0.012, 0.0085, 0.0055), (0.060, 0.041, 0.024))
    cloth = t.mix(t.math("MULTIPLY", wet, 0.85), cloth, (0.0060, 0.0048, 0.0040))
    char = t.mix(n, (0.0040, 0.0037, 0.0035), (0.0165, 0.0155, 0.0150))
    grey = t.ramp(t.math("ADD", t.math("MULTIPLY", n, 0.6), t.math("MULTIPLY", f, 0.4)), [(0.60, 0.0), (0.72, 0.40)])
    char = t.mix(t.math("MULTIPLY", grey, h), char, (0.045, 0.042, 0.040))         # a bloom of ash
    burnt = t.ramp(t.math("ADD", h, t.math("MULTIPLY", t.math("SUBTRACT", n, 0.5), 0.5)), [(0.04, 0.0), (0.22, 1.0)])
    t.set("Base Color", t.mix(burnt, cloth, char))
    t.set("Roughness", t.math("SUBTRACT", 0.95, t.math("MULTIPLY", t.math("MULTIPLY", wet, t.math("SUBTRACT", 1.0, burnt)), 0.55)))
    warp = t.new("ShaderNodeVectorMath")
    warp.operation = "ADD"
    nv = t.new("ShaderNodeTexNoise")
    nv.inputs["Scale"].default_value = 70.0
    t.link(t.co(), nv.inputs["Vector"])
    sv = t.new("ShaderNodeVectorMath")
    sv.operation = "SCALE"
    sv.inputs["Scale"].default_value = 0.017
    t.link(nv.outputs["Color"], sv.inputs[0])
    t.link(t.co(), warp.inputs[0])
    t.link(sv.outputs[0], warp.inputs[1])
    crk = t.voro(95, warp.outputs[0], "DISTANCE_TO_EDGE")
    line = t.ramp(crk, [(0.0, 1.0), (0.045, 0.0)])
    patch = t.ramp(t.noise(42, 3, 0.6), [(0.50, 0.0), (0.64, 1.0)])                # the fire breathes in some places only
    glow = t.math("MULTIPLY", t.math("MULTIPLY", line, patch), t.ramp(h, [(0.16, 0.0), (0.60, 1.0)]))
    t.set("Emission Color", t.mix(glow, (1.0, 0.10, 0.006), (1.0, 0.36, 0.05)))
    t.set("Emission Strength", t.math("MULTIPLY", glow, 11.0))
    n1 = t.bump(t.math("MULTIPLY", t.ramp(crk, [(0.0, 0.0), (0.16, 1.0)]), burnt), 0.9, 0.0030)
    t.bump(t.math("ADD", t.math("MULTIPLY", weave, t.math("SUBTRACT", 1.0, burnt)), t.math("MULTIPLY", f, 0.5)), 0.8, 0.0014, n1)
    return t.m


def make_materials():
    M = {}
    M["iron"] = mat_iron()
    M["pewter"] = mat_pewter()
    M["steel"] = mat_pewter("knife_steel", (0.5, 0.51, 0.53), (0.09, 0.085, 0.08), 0.35, 0.24, rust=True)
    M["wax"], M["molten"], M["wick"] = mat_wax(), mat_molten(), mat_wick()
    M["flame"] = mat_flame("flame_candle",
                           [(0.0, (0.05, 0.16, 1.0)), (0.13, (0.1, 0.12, 0.55)), (0.3, (1.0, 0.3, 0.03)), (0.55, (1.0, 0.5, 0.09)), (0.85, (1.0, 0.32, 0.035)), (1.0, (0.95, 0.25, 0.03))],
                           [(0.0, 2.0), (0.14, 0.6), (0.36, 3.4), (0.62, 4.5), (0.9, 2.8), (1.0, 0.8)],
                           [(0.0, 0.45), (0.14, 0.25), (0.36, 0.85), (0.85, 0.85), (1.0, 0.15)], power=1.7)
    M["veil"] = mat_flame("flame_veil", [(0.0, (0.2, 0.25, 1.0)), (0.3, (1.0, 0.42, 0.08)), (1.0, (1.0, 0.25, 0.03))],
                          [(0.0, 0.8), (0.4, 1.6), (1.0, 0.4)], [(0.0, 0.1), (0.5, 0.22), (1.0, 0.0)], power=2.6)
    M["tflame"] = mat_flame("flame_torch",
                            [(0.0, (1.0, 0.8, 0.42)), (0.14, (1.0, 0.5, 0.1)), (0.35, (1.0, 0.27, 0.025)), (0.7, (1.0, 0.15, 0.008)), (1.0, (0.45, 0.03, 0.0))],
                            [(0.0, 8.0), (0.14, 4.5), (0.4, 2.6), (0.75, 1.8), (1.0, 0.4)],
                            [(0.0, 0.75), (0.5, 0.55), (0.85, 0.3), (1.0, 0.0)], power=1.5, breakup=True)
    M["tveil"] = mat_flame("flame_torch_veil", [(0.0, (1.0, 0.25, 0.02)), (1.0, (0.7, 0.07, 0.004))],
                           [(0.0, 0.9), (0.5, 1.1), (1.0, 0.2)], [(0.0, 0.2), (0.5, 0.25), (1.0, 0.0)], power=2.4, breakup=True)
    M["core"] = mat_core()
    M["trencher"] = mat_wood("trencher_wood", (0.05, 0.03, 0.016), (0.2, 0.125, 0.065))
    M["handle"] = mat_wood("handle_wood", (0.016, 0.01, 0.006), (0.07, 0.04, 0.02), (60, 60, 4), 0.42)
    M["shaft"] = mat_wood("torch_shaft", (0.03, 0.02, 0.012), (0.11, 0.07, 0.04), (70, 70, 5), 0.75)
    M["bark"], M["logend"], M["clay"], M["salt"], M["rag"] = mat_bark(), mat_logend(), mat_clay(), mat_salt(), mat_rag()
    M["tar"] = mat_plain("pitch_tar", (0.0045, 0.0038, 0.0032), 0.20)
    M["pottage"] = mat_plain("pottage", (0.1, 0.06, 0.025), 0.35)
    M["wine"] = mat_plain("wine", (0.05, 0.002, 0.004), 0.03, **{"IOR": 1.35})
    return M


# -------------------------------------------------------------------------------------------------------------- flames and wax
def teardrop(g, base, axis, fh, rad, mat, sway=(0, 0), n=16, rows=14, wob=None, rag=0.0, seed=0.0):
    """One closed flame shell: round at the foot, widest a third up, drawn to a point."""
    axis = Vector(axis).normalized()
    u = axis.orthogonal().normalized()
    v = axis.cross(u)
    rings, gl = [], []
    for i in range(rows + 1):
        t = i / rows
        c = Vector(base) + axis * (fh * t) + u * (sway[0] * t * t) + v * (sway[1] * t * t)
        if wob:
            c += u * (wob[0] * sin(t * wob[1] + wob[2]) * t) + v * (wob[0] * 0.6 * sin(t * wob[1] * 1.3 + wob[3]) * t)
        r = rad * 2.8 * math.sqrt(t) * (1 - t) ** 1.2
        if r < 1e-7:
            rings.append([c])
        elif rag:                                                                  # torn edge: lobes and licks that grow toward the tip
            ring = []
            for j in range(n):
                a = TAU * j / n
                k = 1 + rag * (0.25 + 0.75 * t) * (noise.noise(Vector((cos(a) * 1.6 + seed, sin(a) * 1.6, t * 5.0))) * 1.5
                                                  + 0.6 * noise.noise(Vector((cos(a) * 4.5, sin(a) * 4.5 + seed, t * 13.0))))
                lift = fh * rag * 0.22 * t * noise.noise(Vector((cos(a) * 2.2, sin(a) * 2.2, seed + t * 3.0)))
                ring.append(c + (u * cos(a) + v * sin(a)) * (r * max(0.12, k)) + axis * lift)
            rings.append(ring)
        else:
            rings.append([c + u * (r * cos(TAU * j / n)) + v * (r * sin(TAU * j / n)) for j in range(n)])
        gl.append(max(t, 0.001))
    g.loft(rings, mat, glow=gl)


C_WAX, C_MOLTEN, C_WICK, C_FLAME, C_CORE, C_VEIL = range(6)


def candle_mats(M):
    return [M["wax"], M["molten"], M["wick"], M["flame"], M["core"], M["veil"]]


def candle_mesh(name, M, rnd, r, h, fh=0.058):
    """A thick tallow candle burnt down to h: sunk cup, guttered rim, runs of wax, curled wick, layered flame."""
    g = G()
    n = 28
    a0 = rnd.uniform(0, TAU)
    ph = [rnd.uniform(0, TAU) for _ in range(4)]
    melt = rnd.uniform(0.008, 0.028)
    lump = rnd.uniform(0.02, 0.05)

    def swell(ang, z):
        return 1 + lump * sin(3 * ang + ph[0]) * (0.25 + 0.75 * z / h) + 0.018 * sin(5 * ang + ph[1] + z * 45)

    def f(p, ang):
        if abs(p.x) + abs(p.y) > 1e-7:
            k = swell(ang, p.z)
            p.x, p.y = p.x * k, p.y * k
        top = max(0.0, (p.z - (h - 0.045)) / 0.045)
        p.z -= top * top * (melt * max(0.0, cos(ang - a0)) ** 4 + 0.0025 * sin(4 * ang + ph[2]) + 0.0025)
        return p

    def rim_z(ang):
        return f(Vector((r * cos(ang), r * sin(ang), h)), ang).z

    rows = max(3, int(h / 0.016))
    prof = [(0, 0), (r * 0.9, 0), (r, 0.003)] + [(r, 0.003 + (h - 0.007) * i / rows) for i in range(1, rows + 1)] + [(r * 0.985, h - 0.001), (r * 0.94, h), (r * 0.86, h - 0.0012)]
    g.lathe(prof, n, C_WAX, f=f, glow=lambda rr, z: max(0.0, (z - (h - 0.07)) / 0.07) ** 2)
    g.lathe([(r * 0.86, h - 0.0012), (r * 0.7, h - 0.006), (r * 0.4, h - 0.009), (0.0025, h - 0.0095), (0, h - 0.0095)], n, C_MOLTEN, f=f)
    for k in range(rnd.randint(9, 16)):                                            # runs of wax down the side
        ang = a0 + rnd.gauss(0, 0.55) if rnd.random() < 0.7 else rnd.uniform(0, TAU)
        w0 = rnd.uniform(0.0035, 0.0085)
        z = rim_z(ang) + 0.0005
        z_end = max(0.004, z - rnd.uniform(0.25, 1.05) * h) if rnd.random() < 0.8 else z - rnd.uniform(0.012, 0.03)
        path, sc = [Vector((r * 0.9 * cos(ang), r * 0.9 * sin(ang), z + 0.0008))], [0.55]
        steps = max(3, int((z - z_end) / 0.006))
        for i in range(steps + 1):
            t = i / steps
            zz = z - (z - z_end) * t
            ang += rnd.gauss(0, 0.035)
            rr = r * swell(ang, zz) + w0 * 0.3
            path.append(Vector((rr * cos(ang), rr * sin(ang), zz)))
            sc.append(0.75 + 0.25 * sin(t * 9 + k) + (0.75 * max(0.0, (t - 0.8) / 0.2) if z_end > 0.006 else 0.3 * t))
        path.append(path[-1] + Vector((0, 0, -w0 * 1.1)))
        sc.append(0.0)
        g.sweep(spline(path, 2), circ(w0, 8), [sc[min(i // 2, len(sc) - 1)] if i < 2 * (len(path) - 1) else 0.0 for i in range(2 * (len(path) - 1) + 1)],
                mat=C_WAX, glow=[max(0.0, (p.z - (h - 0.07)) / 0.07) ** 2 for p in spline(path, 2)])
    wa = rnd.uniform(0, TAU)                                                       # charred wick, curled over
    wpts = [(0, 0, h - 0.0095), (0, 0, h - 0.004), (0.0006, 0, h + 0.002), (0.0024, 0, h + 0.0058), (0.0052, 0, h + 0.0072), (0.0074, 0, h + 0.0062)]
    wp = [R(wa) @ Vector(p) for p in wpts]
    sp = spline(wp, 3)
    g.sweep(sp, circ(0.0012, 6), [1.0 - 0.45 * i / (len(sp) - 1) for i in range(len(sp) - 1)] + [0.0], mat=C_WICK,
            glow=[(i / (len(sp) - 1)) for i in range(len(sp))])
    base = (0, 0, h - 0.006)
    sway = (rnd.uniform(-0.006, 0.006), rnd.uniform(-0.006, 0.006))
    rad = fh * rnd.uniform(0.165, 0.195)
    teardrop(g, base, (0, 0, 1), fh, rad, C_FLAME, sway)
    teardrop(g, (0, 0, h - 0.004), (0, 0, 1), fh * 0.5, rad * 0.58, C_CORE, (sway[0] * 0.3, sway[1] * 0.3), 12, 8)
    teardrop(g, (0, 0, h - 0.011), (0, 0, 1), fh * 1.2, rad * 1.45, C_VEIL, (sway[0] * 1.3, sway[1] * 1.3), 16, 12)
    return g.mesh(name, candle_mats(M))


def panwax_mesh(name, M, rnd, pr, rim_h, runs=None, heavy=1.0):
    """Wax pooled in a drip pan, slumped over the rim and hanging in stalactites."""
    g = G()
    ph = [rnd.uniform(0, 50) for _ in range(2)]

    def dish(rr):
        return rim_h * min(1.0, rr / pr) ** 3

    def edge(ang):
        return pr * min(0.9, 0.6 + 0.32 * noise.noise(Vector((cos(ang) * 1.3 + ph[0], sin(ang) * 1.3, ph[1]))) + 0.12)

    def f(p, ang):
        k = edge(ang)
        p.x, p.y = p.x * k, p.y * k
        p.z += dish(math.hypot(p.x, p.y)) + 0.0006 * sin(7 * ang + ph[0])
        return p

    g.lathe(chaikin([(0, 0.0075), (0.5, 0.007), (0.82, 0.0055), (0.98, 0.003), (1.0, 0.0008), (0.9, -0.0005), (0, -0.0005)], 1), 32, 0, f=f)
    for k in range(rnd.randint(3, 7) if runs is None else runs):
        ang = rnd.uniform(0, TAU)
        ln = rnd.uniform(0.025, 0.13) * heavy
        w = rnd.uniform(0.005, 0.009)
        d = Vector((cos(ang), sin(ang), 0))
        pts = [d * (pr * 0.62) + Vector((0, 0, dish(pr * 0.62) + 0.003)), d * (pr * 0.9) + Vector((0, 0, rim_h + 0.0005)),
               d * (pr + 0.002) + Vector((0, 0, rim_h + 0.003)), d * (pr + w * 0.9) + Vector((0, 0, rim_h - 0.004)),
               d * (pr + w * 0.8) + Vector((0, 0, rim_h - 0.016)), d * (pr + w * 0.4) + Vector((0, 0, rim_h - 0.016 - ln * 0.5)),
               d * (pr + w * 0.2) + Vector((rnd.uniform(-0.002, 0.002), rnd.uniform(-0.002, 0.002), rim_h - 0.016 - ln))]
        sp = spline(pts, 5)
        m = len(sp) - 1
        sc = []
        for i in range(m + 1):
            t = i / m
            s = 1.15 if t < 0.55 else 1.15 - 0.85 * ((t - 0.55) / 0.45) ** 0.8
            if t > 0.93:
                s = 0.42 * (1 - ((t - 0.93) / 0.07) ** 2) ** 0.5 if t < 1 else 0.0
            elif t > 0.84:
                s = max(s, 0.42)
            sc.append(s)
        g.sweep(sp, circ(w, 8), sc, mat=0)
        if rnd.random() < 0.6:                                                    # a second thinner drip beside it
            off = Vector((-d.y, d.x, 0)) * w * 1.5
            sp2 = [p + off * min(1.0, i / 6) for i, p in enumerate(sp[: int(m * rnd.uniform(0.6, 0.85))])]
            sc2 = [0.6 * (1 - (i / (len(sp2) - 1)) ** 2 * 0.6) for i in range(len(sp2) - 1)] + [0.0]
            g.sweep(sp2, circ(w, 6), sc2, mat=0)
    return g.mesh(name, [M["wax"]])


# ------------------------------------------------------------------------------------------------------------- chain and hoop
def link(g, Mx, Lk, Wk, wr, nseg=8, nsec=8, mat=0):
    rc = Wk / 2 - wr
    a = Lk / 2 - wr - rc
    path = []
    for sgn, a0 in ((1, -pi / 2), (-1, pi / 2)):
        for i in range(nseg + 1):
            ang = a0 + pi * i / nseg
            path.append((Vector((sgn * a + rc * cos(ang), rc * sin(ang), 0)), Vector((cos(ang), sin(ang), 0))))
    rings = [[Mx @ (p + o * (wr * cos(TAU * j / nsec)) + Vector((0, 0, wr * sin(TAU * j / nsec)))) for j in range(nsec)] for p, o in path]
    g.loft(rings, mat, loop=True)


def chain(g, p0, p1, Lk, Wk, wr, rnd):
    """Interlocked oval links from p0 to p1, each turned a quarter from the last."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    dist = d.length
    d.normalize()
    pitch0 = Lk - 3.7 * wr
    n = max(1, round(dist / pitch0))
    pitch = dist / n
    Q = d.to_track_quat("X", "Z").to_matrix().to_4x4()
    for i in range(n):
        Mx = Matrix.Translation(p0 + d * ((i + 0.5) * pitch)) @ Q @ R((i % 2) * pi / 2 + rnd.uniform(-0.22, 0.22), "X")
        link(g, Mx, pitch + 3.7 * wr, Wk, wr)


def hoop_mesh(name, M, seed):
    rnd = random.Random(seed)
    g = G()
    Rr, hh, th = RING_R, 0.062, 0.008
    off = rnd.uniform(0, 50)

    def f(p, a):
        nz = noise.noise(Vector((cos(a) * 2.2 + off, sin(a) * 2.2, p.z * 9)))
        n2 = noise.noise(Vector((cos(a) * 9 + off, sin(a) * 9, 3.1)))
        k = 1 + (0.004 * nz + 0.0015 * n2) / Rr
        return Vector((p.x * k, p.y * k, p.z + 0.005 * noise.noise(Vector((cos(a) * 1.5, sin(a) * 1.5, off)))))

    c = 0.0025
    prof = [(Rr - th, -hh + c), (Rr - th + c, -hh), (Rr + th - c, -hh), (Rr + th, -hh + c), (Rr + th, -0.02), (Rr + th, 0.02), (Rr + th, hh - c),
            (Rr + th - c, hh), (Rr - th + c, hh), (Rr - th, hh - c), (Rr - th, 0.02), (Rr - th, -0.02)]
    g.lathe(prof, 192, 0, f=f, loop=True)
    for z in (-hh, hh):                                                            # rolled edge bars forge-welded to the band
        g.lathe([(Rr + 0.003 + 0.0105 * cos(TAU * i / 8), z + 0.0105 * sin(TAU * i / 8)) for i in range(8)], 192, 0, f=f, loop=True)
    for k in range(64):                                                            # rivets, two rows, not quite evenly set
        a = TAU * (k + rnd.uniform(-0.12, 0.12)) / 64
        for z in (-0.034, 0.034):
            g.dome(R(a) @ T(Rr + th - 0.001, 0, z + rnd.uniform(-0.003, 0.003)) @ R(pi / 2, "Y"), rnd.uniform(0.0065, 0.0085))
    for k in range(4):                                                             # scarf plates where the band is lapped
        a = TAU * (k + 0.37) / 4 + rnd.uniform(-0.1, 0.1)
        arc = [(R(a + da) @ Vector((Rr + th + 0.0035, 0, 0))) for da in [(-0.085 + 0.17 * i / 12) for i in range(13)]]
        g.sweep(arc, rect(0.112, 0.007, 0.002), up=(0, 0, 1))
        for da in (-0.06, -0.02, 0.02, 0.06):
            for z in (-0.036, 0.036):
                g.dome(R(a + da) @ T(Rr + th + 0.006, 0, z) @ R(pi / 2, "Y"), 0.0105)
    return g.mesh(name, [M["iron"]])


def stay_angles(nc, rot0):
    return [rot0 + TAU * (round(nc * (0.125 + 0.25 * j)) + 0.25) / nc for j in range(4)]


def hub_mesh(name, M, seed):
    rnd = random.Random(seed)
    g = G()
    g.lathe(chaikin([(0, -0.06), (0.05, -0.06), (0.09, -0.035), (0.1, 0), (0.09, 0.035), (0.05, 0.055), (0.028, 0.075), (0.022, 0.12), (0.034, 0.135), (0.02, 0.155), (0, 0.16)], 2), 32)
    g.lathe(chaikin([(0, -0.05), (0.03, -0.055), (0.02, -0.075), (0.05, -0.105), (0.05, -0.125), (0.02, -0.155), (0.013, -0.18), (0.026, -0.2), (0.012, -0.24), (0.006, -0.32), (0, -0.4)], 2), 24)
    for k in range(6):
        Mk = R(TAU * k / 6)
        m = 72
        path = [Mk @ Vector((0.07 + (RING_R - 0.076) * i / m, 0, 0)) for i in range(m + 1)]
        tw, sc = [], []
        turns = rnd.choice((1.5, 2.0, 2.5)) * rnd.choice((-1, 1))
        for i in range(m + 1):
            t = i / m
            tw.append(TAU * turns * min(1.0, max(0.0, (t - 0.32) / 0.36)))
            col = max(0.0, 1 - abs(t - 0.3) / 0.025) + max(0.0, 1 - abs(t - 0.7) / 0.025) + max(0.0, 1 - abs(t - 0.985) / 0.03)
            sc.append(1.0 + 0.4 * min(1.0, col))
        g.sweep(path, rect(0.024, 0.024, 0.004), sc, tw, up=(0, 0, 1))
        for s in (-1, 1):                                                          # scrolls in the corner of spoke and hoop
            pts = [(RING_R - 0.33, s * 0.012), (RING_R - 0.22, s * 0.028), (RING_R - 0.11, s * 0.085), (RING_R - 0.04, s * 0.16)]
            pts += volute(pts[-1], heading(pts[-2], pts[-1]), 0.034, 0.008, 1.15, s)
            sp = spline([(p[0], p[1], 0) for p in pts], 3)
            sc = [0.6 + 0.4 * min(1.0, i / 6) for i in range(len(sp))]
            sc = [a * (1.0 - 0.45 * max(0.0, (i / (len(sp) - 1) - 0.6) / 0.4)) for i, a in enumerate(sc)]
            g.sweep(sp, rect(0.018, 0.009, 0.003), sc, up=(0, 0, 1), M=Mk)
    return g.mesh(name, [M["iron"]])


def bracket_mesh(name, M, seed):
    """One candle arm: flat bar riveted to the hoop, swept out to a drip pan, with scrolls above and below."""
    rnd = random.Random(seed)
    g = G()
    j = lambda a: a + rnd.uniform(-0.004, 0.004)
    low = [(0.013, -0.05), (0.013, -0.078), (j(0.024), j(-0.103)), (j(0.047), j(-0.114)), (j(0.067), j(-0.098))]
    low += volute(low[-1], heading(low[-2], low[-1]), 0.02, 0.006, 1.2, 1)
    main = [(0.013, -0.02), (0.013, 0.03), (0.016, 0.075), (0.036, j(0.116)), (0.076, 0.134), (PAN_X, 0.137)]
    sp = spline(xz(list(reversed(low)) + main), 3)
    m = len(sp) - 1
    sc = [(1.0, 1.0) if i > 14 else (0.5 + 0.5 * i / 14, 0.75 + 0.25 * i / 14) for i in range(m + 1)]
    g.sweep(sp, rect(0.027, 0.0075, 0.002), sc, up=(0, 1, 0))
    under = [(PAN_X - 0.004, 0.13), (j(0.147), j(0.12)), (j(0.168), j(0.088)), (j(0.157), j(0.054)), (j(0.126), j(0.037)), (j(0.096), j(0.045))]
    under += volute(under[-1], heading(under[-2], under[-1]), 0.022, 0.006, 1.25, -1)
    sp = spline(xz(under), 3)
    m = len(sp) - 1
    g.sweep(sp, rect(0.02, 0.006, 0.0018), [(1.0 - 0.5 * max(0.0, (i / m - 0.55) / 0.45), 1.0) for i in range(m + 1)], up=(0, 1, 0))
    for z in (-0.036, 0.03):
        g.dome(T(0.0165, 0, z) @ R(pi / 2, "Y"), 0.0075)
    ph = rnd.uniform(0, 50)

    def f(p, a):                                                                   # a hand-raised pan is never quite round or level
        k = 1 + 0.035 * noise.noise(Vector((cos(a) * 1.4 + ph, sin(a) * 1.4, 0.0)))
        return Vector((p.x * k, p.y * k, p.z + 0.0025 * noise.noise(Vector((cos(a) * 2 + ph, sin(a) * 2, 5.0))) * min(1.0, math.hypot(p.x, p.y) / 0.05)))

    pan = chaikin([(0, 0), (0.03, 0), (0.06, 0.004), (0.073, 0.013), (0.0775, 0.0195), (0.08, 0.022), (0.0785, 0.0245), (0.075, 0.0215), (0.07, 0.0155),
                   (0.057, 0.0075), (0.03, 0.0035), (0.006, 0.0035), (0.0035, 0.02), (0, 0.03)], 1)
    g.lathe(pan, 40, 0, T(PAN_X, 0, PAN_Z), f)
    g.lathe(chaikin([(0, -0.02), (0.008, -0.016), (0.012, -0.008), (0.006, 0.0), (0.014, 0.004), (0, 0.004)], 1), 12, 0, T(PAN_X, 0, PAN_Z - 0.004))
    return g.mesh(name, [M["iron"]])


def spike_mesh(name, M, seed):
    """A forged spear between the candles: twisted shank, leaf point, two curled barbs."""
    rnd = random.Random(seed)
    g = G()
    Hh = rnd.uniform(0.2, 0.27)
    m = 40
    path, sc, tw = [], [], []
    for i in range(m + 1):
        t = i / m
        z = -0.045 + (Hh + 0.045) * t
        path.append((0.0145, 0, z))
        zt = (z - (Hh - 0.1)) / 0.1
        if zt <= 0:
            sc.append((1.0, 1.0))
        else:
            w = 2.6 * math.sqrt(max(zt, 0.0)) * (1 - zt) ** 0.9 * 1.9 + (1 - zt) * 1.0
            sc.append((w if zt < 1 else 0.0, (0.75 * (1 - zt) + 0.12) if zt < 1 else 0.0))
        tw.append(TAU * 1.0 * min(1.0, max(0.0, (z - 0.05) / max(0.02, Hh - 0.16))))
    tw_end = tw[-1]
    tw = [a - tw_end for a in tw]
    g.sweep(path, rect(0.013, 0.013, 0.002), sc, tw, up=(0, 1, 0))
    for s in (-1, 1):
        pts = [(s * 0.004, 0.05), (s * 0.012, 0.085), (s * 0.03, 0.112), (s * 0.05, 0.11)]
        pts += volute(pts[-1], heading(pts[-2], pts[-1]), 0.014, 0.004, 1.1, -s)
        sp = spline([(0.0145, p[0], p[1]) for p in pts], 3)
        g.sweep(sp, circ(0.0048, 8), [1.0 - 0.45 * i / (len(sp) - 1) for i in range(len(sp))], up=(1, 0, 0))
    g.torus(T(0.0145, 0, 0.048), 0.0105, 0.004, 12, 6)
    g.dome(T(0.0165, 0, 0.0) @ R(pi / 2, "Y"), 0.007)
    return g.mesh(name, [M["iron"]])


def chains_mesh(name, M, seed, nc, rot0):
    """Four stay chains gathered on a ring, the main chain, and the eye bolt through the ridge. Origin = hoop centre."""
    rnd = random.Random(seed)
    g = G()
    gz = GATHER_Z - _S("CHANDELIERS", {"z": 5.6})["z"]
    hz = HOOK_Z - _S("CHANDELIERS", {"z": 5.6})["z"]
    for a in stay_angles(nc, rot0):
        d = Vector((cos(a), sin(a), 0))
        g.torus(R(a) @ T(RING_R - 0.03, 0, 0.078) @ R(pi / 2, "X"), 0.027, 0.0085, 20, 8)        # staple eye on the hoop
        g.sweep([R(a) @ Vector((RING_R - 0.012, 0, z)) for z in (-0.03, 0.0, 0.03, 0.055)], rect(0.03, 0.008, 0.002), up=(0, 1, 0))
        p0 = d * (RING_R - 0.03) + Vector((0, 0, 0.078))
        p1 = Vector((0, 0, gz)) + d * 0.05 - Vector((0, 0, 0.035))
        dd = (p1 - p0).normalized()
        chain(g, p0 + dd * 0.012, p1, 0.078, 0.047, 0.0072, rnd)
    g.torus(T(0, 0, gz) @ R(pi / 2, "X"), 0.062, 0.013, 32, 10)                                   # gathering ring
    g.torus(T(0, 0, gz) @ R(pi / 2, "Y"), 0.062, 0.013, 32, 10)
    chain(g, (0, 0, gz + 0.045), (0, 0, hz - 0.055), 0.115, 0.072, 0.0115, rnd)
    g.torus(T(0, 0, hz - 0.02) @ R(pi / 2, "X"), 0.05, 0.015, 28, 10)                             # eye bolt at the ridge
    g.lathe(chaikin([(0, 0.02), (0.02, 0.022), (0.03, 0.04), (0.019, 0.055), (0.017, 0.06), (0.017, 0.3), (0, 0.3)], 1), 16, 0, T(0, 0, hz))
    g.sweep([(0, 0, hz + 0.058), (0, 0, hz + 0.064), (0, 0, hz + 0.07)], rect(0.15, 0.15, 0.012), [0.94, 1.0, 0.94], twist=[0.5, 0.5, 0.5])
    return g.mesh(name, [M["iron"]])


# ------------------------------------------------------------------------------------------------------------------- torches
def torch_bracket_mesh(name, M, seed):
    rnd = random.Random(seed)
    g = G()
    m = 30                                                                         # back plate: a leaf-ended strap
    path, sc = [], []
    for i in range(m + 1):
        t = i / m
        z = -0.2 + 0.4 * t
        path.append((0.005, 0, z))
        e = min(t, 1 - t) / 0.22
        sc.append((min(1.0, math.sqrt(max(e, 0.0)) * 1.05) if 0 < t < 1 else 0.0, 1.0 if 0 < t < 1 else 0.0))
    g.sweep(path, rect(0.085, 0.01, 0.003), sc, up=(0, 1, 0))
    for z, y in ((-0.15, 0), (0.15, 0), (-0.06, 0.024), (-0.06, -0.024), (0.07, 0.024), (0.07, -0.024)):
        g.dome(T(0.009, y, z) @ R(pi / 2, "Y") @ R(rnd.uniform(0, 1)), 0.0095, 0.008, 4)       # square-headed nails
    for z in (-0.12, 0.11):                                                        # tangs driven back into the pier
        g.sweep([(0.0, 0, z), (-0.14, 0, z), (-0.28, 0, z - 0.01)], rect(0.016, 0.016, 0.003), [1.0, 0.8, 0.0])
    cx, cz, lean = TORCH_CUP
    arm = [(0.008, -0.07), (0.07, -0.085), (0.15, -0.075), (0.22, -0.045), (cx - 0.02, cz - 0.035), (cx - 0.006, cz - 0.004)]
    sp = spline(xz(arm), 8)
    mm = len(sp) - 1
    tw = [TAU * 1.5 * min(1.0, max(0.0, (i / mm - 0.25) / 0.45)) for i in range(mm + 1)]
    sc = [1.0 + 0.35 * max(0.0, 1 - abs(i / mm - 0.2) / 0.04) + 0.35 * max(0.0, 1 - abs(i / mm - 0.74) / 0.04) for i in range(mm + 1)]
    g.sweep(sp, rect(0.021, 0.021, 0.0035), sc, tw, up=(0, 1, 0))
    brace = [(0.01, -0.175), (0.035, -0.17), (0.085, -0.15), (0.125, -0.115), (0.14, -0.085)]
    brace = list(reversed(volute(brace[0], pi, 0.0, 0.0, 0.0))) + brace
    low = [(0.01, -0.13), (0.03, -0.165), (0.07, -0.175), (0.11, -0.155), (0.135, -0.118), (0.15, -0.085)]
    lowv = [(0.012, -0.1)] + low
    sp = spline(xz(lowv), 5)
    g.sweep(sp, rect(0.02, 0.007, 0.002), up=(0, 1, 0))
    sc_pts = [(0.15, -0.085), (0.175, -0.1), (0.2, -0.13), (0.195, -0.165), (0.17, -0.18)]
    sc_pts += volute(sc_pts[-1], heading(sc_pts[-2], sc_pts[-1]), 0.022, 0.006, 1.2, -1)
    sp = spline(xz(sc_pts), 3)
    g.sweep(sp, rect(0.02, 0.007, 0.002), [(1.0 - 0.5 * i / (len(sp) - 1), 1.0) for i in range(len(sp))], up=(0, 1, 0))
    Mc = T(cx, 0, cz) @ R(lean, "Y")                                               # the cresset cup
    g.lathe(chaikin([(0, -0.012), (0.02, -0.012), (0.04, -0.004), (0.047, 0.008), (0.049, 0.012), (0.046, 0.012), (0.038, 0.002), (0.02, -0.004), (0, -0.004)], 1), 24, 0, Mc)
    g.lathe(chaikin([(0, -0.012), (0.012, -0.016), (0.016, -0.03), (0.008, -0.04), (0.012, -0.052), (0, -0.07)], 1), 12, 0, Mc)
    g.torus(Mc @ T(0, 0, 0.055), 0.036, 0.0055, 24, 8)
    g.torus(Mc @ T(0, 0, 0.135), 0.056, 0.0065, 28, 8)
    for k in range(6):
        a = TAU * k / 6 + 0.3
        pts = [(0.03, 0.0), (0.034, 0.05), (0.047, 0.11), (0.06, 0.145), (0.075, 0.165)]
        pts += volute(pts[-1], heading(pts[-2], pts[-1]), 0.013, 0.004, 1.0, -1)
        sp = spline(xz(pts), 3)
        g.sweep(sp, rect(0.012, 0.005, 0.0015), [(1.0 - 0.4 * max(0.0, i / (len(sp) - 1) - 0.5), 1.0) for i in range(len(sp))], up=(0, 1, 0), M=Mc @ R(a))
    return g.mesh(name, [M["iron"]])


def torch_head(g, rh, ph, z0, z1):
    """The head of a torch, z0..z1 up the stave: torn burlap strips wound over each other and bound with wire, soaked in pitch that has run and set
    in drips below, charred and crumbling away toward the top. Material slots: 1 rag (float "glow" = how near the fire), 4 wire, 5 pitch."""
    pz = [z0 - 0.010, z0 - 0.004, z0 + 0.015, z0 + 0.06, z0 + 0.11, z0 + 0.150, z1 - 0.008, z1 + 0.008]
    pr = [0.019, 0.026, 0.0365, 0.0430, 0.0455, 0.0400, 0.0270, 0.0100]

    def rad(z):
        z = min(max(z, pz[0]), pz[-1])
        for k in range(len(pz) - 1):
            if z <= pz[k + 1]:
                t = (z - pz[k]) / (pz[k + 1] - pz[k])
                t = t * t * (3 - 2 * t) * 0.5 + t * 0.5
                return pr[k] + (pr[k + 1] - pr[k]) * t
        return pr[-1]

    def heat(z):
        return min(1.0, max(0.0, (z - z0 - 0.055) / (z1 - z0 - 0.060))) ** 1.6

    def crumble(x, y, z):                                                          # how much has burnt away here: nothing low down, deep bites at the top
        h = heat(z)
        n = noise.noise(Vector((x * 38 + ph, y * 38, z * 34))) + 0.6 * noise.noise(Vector((x * 95 + ph, y * 95, z * 90)))
        return -0.021 * h * max(0.0, n + 0.18)

    def core(p, a):
        rr = math.hypot(p.x, p.y)
        if rr > 1e-6:
            d = 0.0022 * noise.noise(Vector((p.x * 60 + ph, p.y * 60, p.z * 60))) + crumble(p.x, p.y, p.z) - 0.0015
            k = max(0.3, (rr + d) / rr)
            p.x, p.y = p.x * k, p.y * k
        return p
    zs = [z0 - 0.010 + (z1 + 0.018 - z0) * i / 34 for i in range(35)]
    g.lathe([(0, zs[0])] + [(rad(z), z) for z in zs] + [(0, zs[-1] + 0.003)], 40, 1, f=core, glow=lambda r, z: heat(z))

    def strip(a0, zs0, pitch, turns, w, lay, dirn):                                # one strip of sacking: a thin band with frayed edges and slack folds
        m = max(12, int(turns * 44))
        o = rh.uniform(0, 40)
        rings, gl = [], []
        for i in range(m + 1):
            t = i / m
            a = a0 + dirn * TAU * turns * t
            zc = zs0 + pitch * turns * t + 0.0035 * noise.noise(Vector((t * 7 + o, 0.3, 0.1)))
            ww = w * (1 + 0.35 * noise.noise(Vector((t * 23 + o, 2.2, 0.4)))) * (0.35 + 0.65 * min(1.0, min(t, 1 - t) * 14))
            lift = 0.0016 * max(0.0, noise.noise(Vector((t * 11 + o, 7.7, 0.2)))) + (0.0065 * max(0.0, 1 - min(t, 1 - t) * 24) if lay > 1 else 0.0)
            sec = []
            cols = 7
            for side in (1, 0):                                                    # the outer face across the width, then the inner face back
                for k in range(cols):
                    q = (k / (cols - 1)) * 2 - 1
                    q = q if side else -q
                    z = zc + q * ww / 2 + 0.0016 * noise.noise(Vector((a * 9 + o, q * 2, 5.0))) * abs(q)
                    fold = 0.0013 * math.sin(q * 5.2 + o + 3 * t) + 0.0008 * math.sin(q * 11 + a * 4)
                    r = rad(z) - 0.0012 + 0.0019 * lay + lift + (fold + 0.0024 * (1 - 0.25 * q * q) if side else -0.0040)
                    x, y = cos(a) * r, sin(a) * r
                    r = max(0.004, r + crumble(x, y, z) * (1.25 if side else 1.0))
                    sec.append(Vector((r * cos(a), r * sin(a), z)))
            rings.append(sec)
            gl.append(max(0.001, heat(zc)))
        g.loft(rings, 1, cap=(True, True), glow=gl)
    n = 9
    for k in range(n):                                                             # overlapping turns from the collar up
        zc = z0 + 0.002 + (z1 - z0 - 0.022) * k / (n - 1) - 0.006 * (k > 5)
        strip(rh.uniform(0, TAU), zc, rh.uniform(0.018, 0.034), rh.uniform(1.0, 1.35), rh.uniform(0.019, 0.027), (0.6, 1.7, 1.1)[k % 3], 1)
    for k in range(3):                                                             # and a few laid on across them
        strip(rh.uniform(0, TAU), z0 + 0.012 + 0.030 * k, rh.uniform(0.075, 0.11), rh.uniform(0.55, 0.85), rh.uniform(0.015, 0.021), 2.6, -1)
    for dirn, turns, za, zb, rw in ((1, 5.3, z0 + 0.004, z0 + 0.135, 0.00125), (-1, 3.2, z0 + 0.010, z0 + 0.120, 0.00110)):     # binding wire, drawn tight
        o = rh.uniform(0, TAU)
        m = int(turns * 30)
        pts = []
        for i in range(m + 1):
            t = i / m
            a, z = o + dirn * TAU * turns * t, za + (zb - za) * t + 0.003 * noise.noise(Vector((t * 9, o, 0)))
            r = rad(z) + 0.0052 + 0.0008 * math.sin(a * 3 + o) + 0.5 * crumble(cos(a) * rad(z), sin(a) * rad(z), z)
            pts.append((r * cos(a), r * sin(a), z))
        e = Vector(pts[-1])                                                        # the twisted tail stands off
        out = Vector((e.x, e.y, 0)).normalized()
        pts += [tuple(e + out * 0.005 + Vector((0, 0, 0.003))), tuple(e + out * 0.012 + Vector((0, 0, 0.001))), tuple(e + out * 0.016 + Vector((0, 0, -0.005)))]
        g.sweep(pts, circ(rw, 6), mat=4)
    for k in range(9):                                                             # pitch that ran down and set: thick at the foot, necked, ending in a bead
        a = rh.uniform(0, TAU)
        zt = z0 + rh.uniform(0.0, 0.050)
        ln = rh.uniform(0.018, 0.052)
        r0 = rh.uniform(0.0022, 0.0040)
        pts, sc = [], []
        for i in range(19):
            t = i / 18
            z = zt - ln * t
            r = rad(z) + 0.0030 if z > z0 - 0.006 else None
            if r is None:
                r = max(0.0215, pts_r - 0.0016)
            pts_r = r
            b = a + 0.10 * math.sin(t * 4 + k)
            pts.append((r * cos(b), r * sin(b), z))
            sc.append((0.55 + 0.45 * (1 - t) ** 2 + 0.75 * math.exp(-((t - 0.92) / 0.07) ** 2)) * (1.0 if i < 18 else 0.25) * (0.4 if i == 0 else 1.0))
        g.sweep(pts, circ(r0, 9), sc, mat=5)
    for k in range(15):                                                            # crumbs of char standing on the burnt end
        a, z = rh.uniform(0, TAU), z1 - abs(rh.gauss(0, 0.030))
        r, s = max(0.0, rad(z) - 0.004), rh.uniform(0.0035, 0.0085)
        o = rh.uniform(0, 40)

        def lump(p, b, o=o):
            k_ = 1 + 0.55 * noise.noise(Vector((p.x * 190 + o, p.y * 190, p.z * 190)))
            return Vector((p.x * k_, p.y * k_, p.z * k_))
        g.lathe([(0, -s), (s * 0.7, -s * 0.75), (s, 0), (s * 0.75, s * 0.7), (0, s * 0.95)], 8, 1, M=T(r * cos(a), r * sin(a), z) @ R(rh.uniform(0, 3), "X") @ R(rh.uniform(0, 3)), f=lump, glow=lambda q, w, h=heat(z): max(0.001, h))


def torch_mesh(name, M, col, seed):
    """Stave, pitch-soaked rag head and the fire on it, in the cup's own frame (z along the stave)."""
    rnd = random.Random(seed)
    g = G()
    ph = rnd.uniform(0, 50)
    m = 14
    g.sweep([(0.002 * sin(i * 0.9 + ph), 0.002 * cos(i * 0.7 + ph), -0.002 + 0.3 * i / m) for i in range(m + 1)], circ(0.019, 12),
            [1.0 + 0.06 * sin(i * 1.7 + ph) for i in range(m + 1)], mat=0)

    z0, z1 = 0.25, 0.43
    torch_head(g, random.Random(seed * 7 + 3), ph, z0, z1)
    up = R(-TORCH_CUP[2], "Y") @ Vector((0, 0, 1))                                 # fire rises plumb though the torch leans
    tongues = [((0, 0, z1 - 0.06), 0.36, 0.046)]
    for k in range(rnd.randint(4, 6)):
        a = rnd.uniform(0, TAU)
        d = rnd.uniform(0.012, 0.035)
        tongues.append(((d * cos(a), d * sin(a), z1 - 0.07 + rnd.uniform(-0.03, 0.03)), rnd.uniform(0.14, 0.27), rnd.uniform(0.02, 0.034)))
    for i, (b, fh, rad) in enumerate(tongues):
        wob = (rnd.uniform(0.012, 0.03), rnd.uniform(5, 9), rnd.uniform(0, TAU), rnd.uniform(0, TAU))
        sway = (rnd.uniform(-0.03, 0.03), rnd.uniform(-0.03, 0.03))
        teardrop(g, b, up, fh, rad, 2, sway, 24, 30, wob, rag=0.75, seed=ph + i * 7.3)
        if i < 1:
            teardrop(g, Vector(b) - up * 0.02, up, fh * 1.15, rad * 1.7, 3, (sway[0] * 1.2, sway[1] * 1.2), 20, 22, wob, rag=0.6, seed=ph + 3.1)
    for k in range(5):                                                             # licks of flame low round the head
        a = rnd.uniform(0, TAU)
        b = (0.050 * cos(a), 0.050 * sin(a), z0 + 0.04 + rnd.uniform(0.04, 0.12))             # standing on the rag, not cut off by it
        teardrop(g, b, up, rnd.uniform(0.07, 0.13) * 0.85, rnd.uniform(0.016, 0.024) * 0.5, 2, (rnd.uniform(-0.02, 0.02), rnd.uniform(-0.02, 0.02)), 14, 14, rag=0.6, seed=ph + k * 3.7)
    return g.mesh(name, [M["shaft"], M["rag"], M["tflame"], M["tveil"], M["iron"], M["tar"]])


# ------------------------------------------------------------------------------------------------------------------ tableware
def dents(rnd, n, r0, r1, z0, z1, depth=0.003, sigma=0.014):
    return [(rnd.uniform(0, TAU), rnd.uniform(r0, r1), rnd.uniform(z0, z1), rnd.uniform(0.4, 1.0) * depth, rnd.uniform(0.7, 1.4) * sigma) for _ in range(n)]


def plate_mesh(name, M, seed, rad=0.125):
    rnd = random.Random(seed)
    g = G()
    k = rad / 0.125
    ds = dents(rnd, rnd.randint(2, 5), 0.1 * k, 0.125 * k, 0, 0, 0.0035, 0.016)
    wa, wp = rnd.uniform(0.0006, 0.002), rnd.uniform(0, TAU)

    def f(p, a):
        rr = math.hypot(p.x, p.y)
        dz = wa * sin(2 * a + wp) * (rr / rad) ** 2
        for (da, dr, _, dep, sg) in ds:
            d2 = (p.x - dr * cos(da)) ** 2 + (p.y - dr * sin(da)) ** 2
            dz -= dep * math.exp(-d2 / (sg * sg)) * min(1.0, rr / (0.08 * k))
        p.z = max(p.z + dz, 0.0003 if rr < 0.09 * k else -1)
        return p

    prof = [(0, 0.0042), (0.045, 0.004), (0.068, 0.0042), (0.08, 0.007), (0.087, 0.015), (0.092, 0.0215), (0.1, 0.0238), (0.117, 0.0252), (0.1225, 0.0288),
            (0.1272, 0.0272), (0.1272, 0.024), (0.1225, 0.0228), (0.117, 0.0224), (0.1, 0.021), (0.0935, 0.019), (0.089, 0.0125), (0.083, 0.0045),
            (0.079, 0.0), (0.06, 0.0), (0.056, 0.0016), (0, 0.0018)]
    g.lathe(chaikin([(r * k, z) for r, z in prof], 1), 72, 0, f=f)
    return g.mesh(name, [M["pewter"]], 30)


def vessel_dent(ds):
    def f(p, a):
        rr = math.hypot(p.x, p.y)
        if rr < 1e-6:
            return p
        kk = 1.0
        for (da, _, dz, dep, sg) in ds:
            dd = math.atan2(sin(a - da), cos(a - da)) * rr
            kk -= dep / rr * math.exp(-(dd * dd + (p.z - dz) ** 2) / (sg * sg))
        p.x, p.y = p.x * kk, p.y * kk
        return p
    return f


def goblet_mesh(name, M, seed, wine=True):
    rnd = random.Random(seed)
    g = G()
    s, b = rnd.uniform(0.9, 1.12), rnd.uniform(0.9, 1.1)
    Hh = 0.168 * s
    ds = dents(rnd, rnd.randint(1, 3), 0, 0, 0.1 * s, 0.155 * s, 0.003, 0.012)
    out = [(0, 0), (0.03, 0), (0.0385, 0.0005), (0.0395, 0.004), (0.034, 0.007), (0.02, 0.011), (0.0095, 0.02), (0.0075, 0.036), (0.0075, 0.046), (0.0155, 0.05),
           (0.0165, 0.056), (0.0155, 0.062), (0.0075, 0.066), (0.007, 0.08), (0.011, 0.086), (0.024, 0.091), (0.034, 0.102), (0.0385, 0.125), (0.0405, 0.16), (0.0418, 0.1675),
           (0.0408, 0.1685), (0.0392, 0.1675), (0.038, 0.16), (0.036, 0.126), (0.0315, 0.105), (0.022, 0.0955), (0, 0.0935)]
    prof = chaikin([(r * b if z > 0.08 else r, z * s) for r, z in out], 2)
    g.lathe(prof, 48, 0, f=vessel_dent(ds))
    if wine:
        zw = rnd.uniform(0.11, 0.145) * s
        g.lathe([(0.0375 * b, zw), (0.03 * b, zw - 0.0008), (0, zw - 0.001)], 32, 1)
    return g.mesh(name, [M["pewter"], M["wine"]], 30)


def handle(g, top, bot, out, sec, mat=0, curl=True):
    """A cast strap handle on the +X side between two heights."""
    (x0, z0), (x1, z1) = top, bot
    pts = [(x0 - 0.004, z0), (x0 + out * 0.55, z0 + 0.012), (x0 + out, z0 - 0.02), (x0 + out * 0.95, (z0 + z1) / 2), (x1 + out * 0.45, z1 + 0.012), (x1 - 0.003, z1)]
    if curl:
        pts = pts[:-1] + [(x1 + 0.006, z1 - 0.002), (x1 + 0.016, z1 - 0.012), (x1 + 0.024, z1 - 0.006)]
    sp = spline(xz(pts), 6)
    m = len(sp) - 1
    g.sweep(sp, sec, [(1.0 - 0.35 * (i / m), 1.0 - 0.25 * (i / m)) for i in range(m + 1)], up=(0, 1, 0), mat=mat)


def tankard_mesh(name, M, seed):
    rnd = random.Random(seed)
    g = G()
    s = rnd.uniform(0.9, 1.15)
    ds = dents(rnd, rnd.randint(1, 3), 0, 0, 0.03, 0.11 * s, 0.003, 0.014)
    out = [(0, 0), (0.044, 0), (0.05, 0.001), (0.051, 0.006), (0.047, 0.01), (0.0465, 0.02), (0.0455, 0.045), (0.047, 0.048), (0.047, 0.053), (0.045, 0.056),
           (0.043, 0.09), (0.0415, 0.122), (0.043, 0.128), (0.0425, 0.1305), (0.0408, 0.129), (0.0395, 0.122), (0.041, 0.09), (0.0425, 0.03), (0.04, 0.012), (0, 0.011)]
    g.lathe(chaikin([(r, z * s) for r, z in out], 2), 48, 0, f=vessel_dent(ds))
    handle(g, (0.043, 0.112 * s), (0.046, 0.03 * s), 0.036, rect(0.016, 0.0065, 0.002))
    zw = rnd.uniform(0.06, 0.1) * s
    g.lathe([(0.041, zw), (0.03, zw - 0.0008), (0, zw - 0.001)], 32, 1)
    return g.mesh(name, [M["pewter"], M["wine"]], 30)


def flagon_mesh(name, M, seed):
    rnd = random.Random(seed)
    g = G()
    ds = dents(rnd, 3, 0, 0, 0.05, 0.22, 0.004, 0.02)
    out = [(0, 0), (0.07, 0), (0.078, 0.002), (0.078, 0.01), (0.07, 0.016), (0.064, 0.03), (0.062, 0.06), (0.064, 0.064), (0.064, 0.07), (0.061, 0.074),
           (0.056, 0.15), (0.0525, 0.2), (0.054, 0.204), (0.054, 0.21), (0.0515, 0.214), (0.05, 0.245), (0.0535, 0.252), (0.0545, 0.256)]
    lid = [(0.0575, 0.257), (0.0575, 0.262), (0.05, 0.268), (0.035, 0.282), (0.014, 0.288), (0.008, 0.293), (0.013, 0.3), (0.012, 0.308), (0.005, 0.315), (0, 0.316)]
    g.lathe(chaikin(out + lid, 2), 56, 0, f=vessel_dent(ds))
    handle(g, (0.052, 0.235), (0.061, 0.07), 0.062, rect(0.022, 0.009, 0.003))
    g.sweep(spline(xz([(0.05, 0.258), (0.062, 0.262), (0.072, 0.275), (0.07, 0.292), (0.078, 0.298)]), 4), rect(0.014, 0.006, 0.002), up=(0, 1, 0))   # thumb piece
    g.sweep([(0.06, -0.012, 0.26), (0.06, 0.012, 0.26)], circ(0.005, 8))                                                                                    # hinge pin
    return g.mesh(name, [M["pewter"]], 30)


def jug_mesh(name, M, seed, mat):
    rnd = random.Random(seed)
    g = G()
    s = rnd.uniform(0.9, 1.1)
    zt = 0.235 * s

    def f(p, a):                                                                   # pinch the lip into a spout opposite the handle
        d = math.atan2(sin(a - pi), cos(a - pi))
        k = max(0.0, (p.z - 0.19 * s) / (zt - 0.19 * s))
        rr = math.hypot(p.x, p.y)
        if rr > 1e-6 and k > 0:
            e = math.exp(-(d * d) / 0.1) * k * k
            q = 1 + 0.5 * e - 0.1 * k * k * math.exp(-((abs(d) - 0.75) ** 2) / 0.08)
            p.x, p.y = p.x * q, p.y * q
            p.z -= 0.008 * e
        k2 = 1 + 0.012 * sin(2 * a + seed) + 0.006 * sin(p.z * 260)                # thrown, not turned: finger rings and a little squint
        p.x, p.y = p.x * k2, p.y * k2
        return p

    out = [(0, 0), (0.05, 0), (0.056, 0.003), (0.058, 0.012), (0.072, 0.05), (0.08, 0.09), (0.076, 0.13), (0.058, 0.165), (0.043, 0.185), (0.04, 0.2), (0.045, 0.225),
           (0.049, 0.235), (0.0475, 0.2365), (0.0445, 0.234), (0.041, 0.225), (0.036, 0.2), (0.039, 0.185), (0.054, 0.165), (0.072, 0.13), (0.076, 0.09), (0.068, 0.05), (0.05, 0.012), (0, 0.01)]
    g.lathe(chaikin([(r, z * s) for r, z in out], 2), 56, 0, f=f)
    handle(g, (0.043, 0.215 * s), (0.074, 0.1 * s), 0.05, rect(0.024, 0.011, 0.0045), curl=False)
    return g.mesh(name, [mat], 30)


def salt_mesh(name, M, seed):
    rnd = random.Random(seed)
    g = G()
    out = [(0, 0), (0.03, 0), (0.036, 0.001), (0.036, 0.006), (0.026, 0.01), (0.016, 0.02), (0.016, 0.028), (0.026, 0.034), (0.036, 0.044), (0.04, 0.052),
           (0.0405, 0.055), (0.039, 0.0555), (0.036, 0.05), (0.02, 0.042), (0, 0.04)]
    g.lathe(chaikin(out, 2), 40, 0)
    ph = rnd.uniform(0, 50)
    g.lathe(chaikin([(0.034, 0.047), (0.028, 0.05), (0.015, 0.056), (0, 0.059)], 2), 32, 1,
            f=lambda p, a: Vector((p.x, p.y, p.z + 0.003 * noise.noise(Vector((p.x * 90 + ph, p.y * 90, 0))))))
    return g.mesh(name, [M["pewter"], M["salt"]], 30)


def trencher_mesh(name, M, seed):
    rnd = random.Random(seed)
    g = G()
    a, b = rnd.uniform(0.1, 0.125), rnd.uniform(0.08, 0.1)
    ph = rnd.uniform(0, 50)

    def f(p, ang):
        s = (abs(cos(ang) / a) ** 5 + abs(sin(ang) / b) ** 5) ** (-1 / 5)
        p.x, p.y = p.x * s, p.y * s
        p.z += 0.0012 * noise.noise(Vector((p.x * 25 + ph, p.y * 25, 0))) * (1 if p.z > 0.004 else 0)
        return p

    prof = chaikin([(0, 0.0105), (0.45, 0.0105), (0.68, 0.012), (0.8, 0.0165), (0.86, 0.0185), (0.965, 0.0185), (1.0, 0.015), (1.0, 0.004), (0.97, 0.0), (0, 0.0)], 2)
    g.lathe(prof, 72, 0, f=f)
    return g.mesh(name, [M["trencher"]], 30)


def knife_mesh(name, M, seed):
    rnd = random.Random(seed)
    g = G()
    Lh, Lb = rnd.uniform(0.09, 0.105), rnd.uniform(0.12, 0.15)
    zc = 0.0068
    rings = []
    m = 12
    for i in range(m + 1):                                                         # handle, a little waisted, swelling to the butt
        t = i / m
        x = -Lh + Lh * t
        k = 1.0 + 0.22 * (1 - t) ** 2 - 0.08 * sin(pi * t)
        if i == 0:
            k *= 0.55
        rings.append([Vector((x, 0.0085 * k * cos(TAU * j / 12), zc + 0.0064 * k * sin(TAU * j / 12))) for j in range(12)])
    rings.insert(0, [Vector((-Lh - 0.002, 0, zc))])
    g.loft(rings, 1, cap=(False, True))
    g.lathe([(0.0085, -0.004), (0.0098, -0.003), (0.0098, 0.003), (0.0085, 0.004)], 14, 2, T(0.003, 0, zc) @ R(pi / 2, "Y"),
            f=lambda p, a: Vector((p.x * 0.78, p.y, p.z)))
    for x in (-Lh * 0.75, -Lh * 0.45, -Lh * 0.18):
        g.dome(T(x, 0, zc + 0.0058), 0.0016, 0.0012, 6, 2)
    ys = 0.0088
    w0 = rnd.uniform(0.019, 0.024)
    rings = []
    m = 26
    for i in range(m + 1):
        t = i / m
        x = 0.006 + Lb * t
        w = w0 * (1 - 0.12 * t) * (1.0 if t < 0.55 else math.sqrt(max(0.0, 1 - ((t - 0.55) / 0.45) ** 2)))
        ts, te = 0.0026 * (1 - 0.6 * t), 0.00025
        drop = 0.003 * max(0.0, (t - 0.7) / 0.3) ** 2
        if w < 1e-5:
            rings.append([Vector((x, ys - drop, zc))])
        else:
            rings.append([Vector((x, ys - drop, zc + ts / 2)), Vector((x, ys - drop, zc - ts / 2)), Vector((x, ys - drop - w, zc - te / 2)), Vector((x, ys - drop - w, zc + te / 2))])
    g.loft(rings, 0, cap=(True, False))
    return g.mesh(name, [M["steel"], M["handle"], M["pewter"]], 25)


def spoon_mesh(name, M, seed):
    rnd = random.Random(seed)
    g = G()
    bl, bw = rnd.uniform(0.027, 0.032), rnd.uniform(0.018, 0.022)

    def f(p, a):
        return Vector((p.x * bl, p.y * bw * (1 + 0.2 * cos(a)), p.z))

    g.lathe(chaikin([(0, 0.0012), (0.55, 0.0022), (0.85, 0.0052), (0.97, 0.0082), (1.0, 0.009), (1.02, 0.0084), (0.9, 0.0046), (0.6, 0.001), (0, 0.0)], 2), 32, 0, f=f)
    Ls = rnd.uniform(0.11, 0.13)
    sp = spline([(-bl * 0.93, 0, 0.0078), (-bl - 0.02, 0, 0.0095), (-bl - Ls * 0.55, 0, 0.0075), (-bl - Ls, 0, 0.0035)], 8)
    m = len(sp) - 1
    g.sweep(sp, rect(0.0065, 0.0028, 0.0009), [(0.75 + 0.55 * (i / m) ** 2, 1.0) for i in range(m + 1)], up=(0, 1, 0))
    g.lathe(chaikin([(0, -0.004), (0.004, -0.003), (0.0048, 0.0), (0.003, 0.004), (0, 0.006)], 1), 10, 0, T(-bl - Ls, 0, 0.0035) @ R(-pi / 2, "Y"))
    return g.mesh(name, [M["pewter"]], 30)


def bowl_mesh(name, M, seed):
    rnd = random.Random(seed)
    g = G()
    ds = dents(rnd, 2, 0, 0, 0.015, 0.04, 0.003, 0.014)
    out = [(0, 0), (0.03, 0), (0.035, 0.001), (0.036, 0.005), (0.046, 0.012), (0.062, 0.028), (0.067, 0.043), (0.0685, 0.0455), (0.067, 0.0465), (0.0645, 0.043),
           (0.059, 0.029), (0.044, 0.0145), (0.03, 0.008), (0, 0.007)]
    g.lathe(chaikin(out, 2), 56, 0, f=vessel_dent(ds))
    ear = [(0.064, 0.0, 0.043), (0.08, 0.0, 0.0445), (0.098, 0.0, 0.0445), (0.108, 0.0, 0.044)]
    g.sweep(spline(ear, 4), rect(0.05, 0.003, 0.001), [(1.0, 1.0)] * 4 + [(0.95, 1.0)] * 4 + [(0.75, 1.0)] * 3 + [(0.4, 1.0), (0.0, 0.0)], up=(0, 1, 0))
    if rnd.random() < 0.7:                                                         # dregs of pottage
        g.lathe([(0.05, 0.02), (0.03, 0.019), (0, 0.0185)], 32, 1)
    return g.mesh(name, [M["pewter"], M["pottage"]], 30)


def puddle_mesh(name, M, seed, rad):
    rnd = random.Random(seed)
    g = G()
    ph = rnd.uniform(0, 50)

    def f(p, a):
        k = rad * (0.55 + 0.4 * noise.noise(Vector((cos(a) * 1.2 + ph, sin(a) * 1.2, 0))) + 0.25 * max(0.0, cos(a)) ** 3)
        return Vector((p.x * k + rad * 0.3, p.y * k, p.z))

    g.lathe(chaikin([(0, 0.0012), (0.7, 0.0012), (0.95, 0.001), (1.0, 0.0), (0, 0.0)], 2), 48, 0, f=f)
    return g.mesh(name, [M["wine"]])


def stick_profile(H, pr, base=0.078):
    return [(0, 0), (base * 0.9, 0), (base, 0.002), (base, 0.008), (base * 0.88, 0.013), (base * 0.6, 0.018), (base * 0.36, 0.03), (0.017, 0.05), (0.013, 0.07),
            (0.012, 0.085), (0.024, 0.095), (0.026, 0.103), (0.024, 0.111), (0.012, 0.12), (0.0105, H * 0.55), (0.02, H * 0.58), (0.022, H * 0.61), (0.02, H * 0.64),
            (0.0105, H * 0.67), (0.0105, H - 0.04), (0.02, H - 0.028), (pr * 0.6, H - 0.014), (pr * 0.92, H - 0.006), (pr, H + 0.005), (pr + 0.002, H + 0.009),
            (pr, H + 0.0105), (pr - 0.003, H + 0.008), (pr * 0.85, H + 0.002), (pr * 0.4, H), (0.006, H), (0.003, H + 0.02), (0, H + 0.024)]


def candlestick_mesh(name, M, seed, H, mat, pr=0.058):
    rnd = random.Random(seed)
    g = G()
    ds = dents(rnd, 3, 0, 0, 0.0, H, 0.002, 0.012)
    g.lathe(chaikin(stick_profile(H, pr), 2), 48, 0, f=vessel_dent(ds))
    return g.mesh(name, [mat], 30)


def candelabrum_mesh(name, M, seed, H):
    rnd = random.Random(seed)
    g = G()
    pr = 0.046
    g.lathe(chaikin(stick_profile(H, pr, 0.095), 2), 48, 0)
    ax, az = CANDELABRUM_ARM
    for s in (-1, 1):
        Ms = R(0 if s > 0 else pi)
        arm = [(0.009, 0.2), (0.05, 0.168), (0.105, 0.172), (0.145, 0.21), (ax - 0.002, az - 0.05), (ax, az - 0.012)]
        sp = spline(xz(arm), 6)
        m = len(sp) - 1
        g.sweep(sp, rect(0.012, 0.012, 0.002), twist=[TAU * 1.5 * min(1.0, max(0.0, (i / m - 0.2) / 0.5)) for i in range(m + 1)], up=(0, 1, 0), M=Ms)
        scr = [(0.012, 0.3), (0.045, 0.31), (0.085, 0.285), (0.1, 0.25)]
        scr += volute(scr[-1], heading(scr[-2], scr[-1]), 0.022, 0.006, 1.15, -1)
        sp = spline(xz(scr), 3)
        g.sweep(sp, circ(0.0048, 8), [1.0 - 0.4 * i / (len(sp) - 1) for i in range(len(sp))], up=(0, 1, 0), M=Ms)
        scr = [(0.012, 0.15), (0.04, 0.125), (0.075, 0.13), (0.09, 0.155)]
        scr += volute(scr[-1], heading(scr[-2], scr[-1]), 0.018, 0.005, 1.1, 1)
        sp = spline(xz(scr), 3)
        g.sweep(sp, circ(0.0048, 8), [1.0 - 0.4 * i / (len(sp) - 1) for i in range(len(sp))], up=(0, 1, 0), M=Ms)
        pan = [(0, -0.014), (0.008, -0.014), (0.012, -0.006), (pr * 0.6, -0.003), (pr * 0.92, 0.003), (pr, 0.008), (pr + 0.0015, 0.0105), (pr - 0.001, 0.011),
               (pr * 0.85, 0.004), (pr * 0.4, 0.0), (0.006, 0.0), (0.003, 0.02), (0, 0.024)]
        g.lathe(chaikin(pan, 1), 32, 0, Ms @ T(ax, 0, az))
    for k in range(3):                                                             # three ball-and-claw feet
        g.lathe(chaikin([(0, -0.012), (0.012, -0.012), (0.017, -0.002), (0.012, 0.008), (0, 0.01)], 2), 16, 0, R(TAU * k / 3 + 0.4) @ T(0.08, 0, 0.004))
    return g.mesh(name, [M["iron"]], 30)


# -------------------------------------------------------------------------------------------------------------- fire-irons
def ring_handle(g, top, rmaj=0.022, rmin=0.0055):
    g.torus(T(0, 0, top - rmaj) @ R(pi / 2, "X"), rmaj, rmin, 24, 8)
    return top - 2 * rmaj + rmin


def shank(g, z_top, z_bot, w=0.012, turns=3.0, seed=0):
    m = 60
    path = [(0, 0, z_top + (z_bot - z_top) * i / m) for i in range(m + 1)]
    tw = [TAU * turns * min(1.0, max(0.0, (i / m - 0.2) / 0.4)) for i in range(m + 1)]
    sc = [1.0 + 0.5 * max(0.0, 1 - abs(i / m - 0.17) / 0.03) + 0.5 * max(0.0, 1 - abs(i / m - 0.63) / 0.03) for i in range(m + 1)]
    g.sweep(path, rect(w, w, w * 0.16), sc, tw, up=(1, 0, 0))


def poker_mesh(name, M):
    g = G()
    z = ring_handle(g, 0.0)
    shank(g, z, -0.6, 0.0125, 3.0)
    g.sweep([(0, 0, -0.6), (0, 0, -0.66), (0, 0, -0.71)], rect(0.0125, 0.0125, 0.002), [1.0, 0.75, 0.0], up=(1, 0, 0))
    spur = [(0, -0.6), (0.012, -0.612), (0.03, -0.61), (0.04, -0.59), (0.036, -0.572)]
    sp = spline(xz(spur), 5)
    g.sweep(sp, rect(0.011, 0.011, 0.002), [1.0 - 0.75 * i / (len(sp) - 1) for i in range(len(sp))], up=(0, 1, 0))
    return g.mesh(name, [M["iron"]])


def shovel_mesh(name, M, col):
    g = G()
    z = ring_handle(g, 0.0)
    shank(g, z, -0.5, 0.0125, 2.5)
    g.sweep([(0, 0, -0.5), (0, 0.004, -0.53), (0, 0.012, -0.56)], rect(0.02, 0.008, 0.002), [(1.0, 1.0), (1.6, 0.7), (2.0, 0.5)], up=(1, 0, 0))
    me = g.mesh(name, [M["iron"]])
    bm = bmesh.new()                                                               # the pan: a raised sheet, thickened and bevelled by modifiers
    nu, nv = 14, 14
    vs = [[None] * (nv + 1) for _ in range(nu + 1)]
    for i in range(nu + 1):
        for j in range(nv + 1):
            u, v = -1 + 2 * i / nu, j / nv
            x = u * 0.062 * (1 - 0.12 * v)
            lift = 0.024 * abs(u) ** 5 + 0.03 * (1 - v) ** 8
            vs[i][j] = bm.verts.new((x, 0.012 + lift * 0.9 - 0.004 * v, -0.545 - 0.15 * v + 0.004 * abs(u) ** 3 * v))
    for i in range(nu):
        for j in range(nv):
            bm.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1])).smooth = True
    pan = bpy.data.meshes.new(PRE + name + "_pan")
    bm.to_mesh(pan)
    bm.free()
    pan.materials.append(M["iron"])
    pan = bake(pan, col, [("SOLIDIFY", dict(thickness=0.0035, offset=0.0)), ("BEVEL", dict(width=0.0009, segments=2, limit_method="ANGLE"))])
    return me, pan


def tongs_mesh(name, M):
    g = G()
    bow = 0.024
    pts = [(-0.035, -0.62), (-0.03, -0.45), (-0.024, -0.2), (-bow, -bow)]
    pts += [(-bow * cos(a), -bow + bow * sin(a)) for a in [pi * i / 8 for i in range(1, 8)]]
    pts += [(bow, -bow), (0.024, -0.2), (0.03, -0.45), (0.035, -0.62)]
    sp = spline(xz(pts), 4)
    g.sweep(sp, rect(0.016, 0.006, 0.0018), up=(0, 1, 0))
    for s in (-1, 1):
        g.lathe(chaikin([(0, -0.004), (0.02, -0.004), (0.023, 0), (0.02, 0.004), (0, 0.004)], 1), 20, 0, T(s * 0.033, 0, -0.635) @ R(pi / 2, "Y"))
    g.sweep([(-0.03, 0, -0.14), (0.03, 0, -0.14)], circ(0.004, 8))
    for s in (-1, 1):
        g.dome(T(s * 0.03, 0, -0.14) @ R(s * pi / 2, "Y"), 0.007)
    return g.mesh(name, [M["iron"]])


STAND_H = 0.78
PEGS = (-0.1, 0.0, 0.1)


def stand_mesh(name, M):
    g = G()
    ph = 3.3

    def f(p, a):
        return Vector((p.x, p.y, p.z + 0.003 * noise.noise(Vector((p.x * 9 + ph, p.y * 9, 0))) * min(1.0, math.hypot(p.x, p.y) / 0.1)))

    g.lathe(chaikin([(0, 0.012), (0.15, 0.012), (0.165, 0.016), (0.168, 0.022), (0.16, 0.027), (0.1, 0.034), (0.04, 0.045), (0.022, 0.06), (0, 0.062)], 2), 48, 0, f=f)
    for k in range(3):
        g.lathe(chaikin([(0, 0), (0.016, 0), (0.022, 0.008), (0.016, 0.018), (0, 0.02)], 2), 16, 0, R(TAU * k / 3 + 0.5) @ T(0.135, 0, 0))
    m = 70
    path = [(0, 0, 0.05 + (STAND_H - 0.05) * i / m) for i in range(m + 1)]
    tw = [TAU * 3 * min(1.0, max(0.0, (i / m - 0.25) / 0.4)) for i in range(m + 1)]
    sc = [1.0 + 0.5 * max(0.0, 1 - abs(i / m - 0.22) / 0.025) + 0.5 * max(0.0, 1 - abs(i / m - 0.68) / 0.025) for i in range(m + 1)]
    g.sweep(path, rect(0.02, 0.02, 0.003), sc, tw, up=(1, 0, 0))
    bar = [(-0.165, 0.035)] + [(-0.15, 0.0), (-0.1, -0.012), (0, 0), (0.1, -0.012), (0.15, 0.0)] + [(0.165, 0.035)]
    ends_l = list(reversed(volute((-0.165, 0.035), heading((-0.15, 0.0), (-0.165, 0.035)), 0.02, 0.006, 1.1, -1)))
    ends_r = volute((0.165, 0.035), heading((0.15, 0.0), (0.165, 0.035)), 0.02, 0.006, 1.1, 1)
    sp = spline([(p[0], 0, STAND_H - 0.03 + p[1]) for p in ends_l + bar + ends_r], 3)
    g.sweep(sp, rect(0.018, 0.008, 0.002), up=(0, 1, 0))
    for x in PEGS:
        zb = STAND_H - 0.03 + (-0.012 if x else 0.0)
        g.sweep(spline([(x, 0.0, zb), (x, -0.03, zb), (x, -0.05, zb + 0.004), (x, -0.058, zb + 0.02)], 5), circ(0.0055, 8), up=(1, 0, 0))
    g.lathe(chaikin([(0, 0), (0.014, 0.004), (0.02, 0.02), (0.012, 0.036), (0.006, 0.05), (0.012, 0.062), (0, 0.085)], 2), 20, 0, T(0, 0, STAND_H - 0.012))
    return g.mesh(name, [M["iron"]])


def log_mesh(name, M, seed):
    rnd = random.Random(seed)
    g = G()
    Lg, rad = rnd.uniform(0.5, 0.62), rnd.uniform(0.05, 0.08)
    ph = rnd.uniform(0, 50)
    split = rnd.random() < 0.45
    n = 20
    if split:
        sec = [(rad * cos(pi * i / 13), rad * sin(pi * i / 13)) for i in range(14)] + [(-rad * 0.6, -rad * 0.04), (-rad * 0.2, 0.01), (rad * 0.2, -0.012), (rad * 0.6, 0.006)]
        n = len(sec)
        umat = [0] * 13 + [1] * (n - 13)
    else:
        sec, umat = circ(rad, n), [0] * n
    m = 18
    rings = []
    for i in range(m + 1):
        x = -Lg / 2 + Lg * i / m
        bend = 0.012 * sin(i / m * pi + ph)
        ring = []
        for j, (a, b) in enumerate(sec):
            k = 1 + 0.1 * noise.noise(Vector((a * 14 + ph, b * 14, x * 3))) + 0.05 * noise.noise(Vector((a * 50, b * 50, x * 12 + ph)))
            ring.append(Vector((x + (0.006 * noise.noise(Vector((a * 30, b * 30, ph + i))) if i in (0, m) else 0), a * k + bend, b * k)))
        rings.append(ring)
    g.loft(rings, 0, cap=(True, True), umat=umat, capmat=1)
    if not split and rnd.random() < 0.6:                                           # a lopped branch stub
        a = rnd.uniform(0, TAU)
        x = rnd.uniform(-0.15, 0.15)
        d = Vector((0.3, cos(a), sin(a))).normalized()
        g.sweep([Vector((x, 0, 0)) + d * (rad * 0.7), Vector((x, 0, 0)) + d * (rad + 0.03)], circ(0.014, 8), [1.2, 0.9], capmat=1)
    return g.mesh(name, [M["bark"], M["logend"]]), rad


def basket_mesh(name, M):
    """A wrought log cradle: two U hoops on scrolled feet joined by rails."""
    g = G()
    Lx, Wy, Hh = 0.52, 0.2, 0.3
    for x in (-Lx / 2, Lx / 2):
        u = [(-Wy - 0.03, Hh + 0.02), (-Wy, Hh), (-Wy, 0.12), (-Wy * 0.8, 0.07), (-Wy * 0.4, 0.05), (Wy * 0.4, 0.05), (Wy * 0.8, 0.07), (Wy, 0.12), (Wy, Hh), (Wy + 0.03, Hh + 0.02)]
        ends_l = list(reversed(volute(u[0], heading(u[1], u[0]), 0.022, 0.007, 1.1, 1)))
        ends_r = volute(u[-1], heading(u[-2], u[-1]), 0.022, 0.007, 1.1, -1)
        sp = spline([(x, p[0], p[1]) for p in ends_l + u + ends_r], 4)
        g.sweep(sp, rect(0.03, 0.009, 0.002), up=(1, 0, 0))
        for s in (-1, 1):                                                          # feet
            ft = [(s * Wy * 0.55, 0.05), (s * Wy * 0.62, 0.02), (s * Wy * 0.8, 0.006), (s * (Wy + 0.02), 0.012)]
            sp = spline([(x, p[0], p[1]) for p in ft], 5)
            g.sweep(sp, rect(0.026, 0.01, 0.002), up=(1, 0, 0))
    for (y, z) in ((-Wy, 0.27), (Wy, 0.27), (-Wy, 0.16), (Wy, 0.16), (-Wy * 0.45, 0.058), (Wy * 0.45, 0.058)):
        m = 30
        g.sweep([(-Lx / 2 - 0.02 + (Lx + 0.04) * i / m, y, z) for i in range(m + 1)], rect(0.013, 0.013, 0.002),
                twist=[TAU * 2 * min(1.0, max(0.0, (i / m - 0.25) / 0.5)) for i in range(m + 1)], up=(0, 0, 1))
        for x in (-Lx / 2 - 0.02, Lx / 2 + 0.02):
            g.lathe(chaikin([(0, -0.012), (0.011, -0.01), (0.013, 0), (0.011, 0.01), (0, 0.012)], 1), 12, 0, T(x, y, z) @ R(pi / 2, "Y"))
    return g.mesh(name, [M["iron"]])


# ------------------------------------------------------------------------------------------------------------------- build
def build(col, spec):
    M = make_materials()
    LIGHTS[:] = _lights()
    cz = spec.CHANDELIERS["z"]

    # shared candle and wax variants
    rnd = random.Random(1931)
    thick = []                                                                     # chandelier candles: (mesh, height)
    for k, h in enumerate((0.04, 0.06, 0.08, 0.1, 0.125, 0.15, 0.175, 0.2, 0.235, 0.11, 0.07, 0.165)):
        r = rnd.uniform(0.034, 0.041)
        thick.append((candle_mesh(f"CandleThick_{k}", M, rnd, r, h + rnd.uniform(-0.01, 0.01), rnd.uniform(0.052, 0.068)), h))
    panwax = [panwax_mesh(f"PanWax_{k}", M, rnd, PAN_R - 0.004, 0.02, heavy=rnd.uniform(0.7, 1.3)) for k in range(7)]
    brackets = [bracket_mesh(f"Bracket_{k}", M, 40 + k) for k in range(4)]
    spikes = [spike_mesh(f"Spike_{k}", M, 60 + k) for k in range(4)]

    # ---- chandeliers
    for i, x in enumerate(spec.CHANDELIERS["xs"]):
        c = child(col, f"Chandelier_{i}")
        rnd = random.Random(700 + i)
        nc = N_CANDLES[i % len(N_CANDLES)]
        rot0 = rnd.uniform(0, TAU)
        C = T(x, 0, cz)
        put(f"Chandelier_{i}_Hoop", hoop_mesh(f"Hoop_{i}", M, 11 + i), c, C)
        put(f"Chandelier_{i}_Hub", hub_mesh(f"Hub_{i}", M, 21 + i), c, C @ R(rot0 + 0.2))
        put(f"Chandelier_{i}_Chains", chains_mesh(f"Chains_{i}", M, 31 + i, nc, rot0), c, C)
        for k in range(nc):
            a = rot0 + TAU * k / nc
            Mk = C @ R(a) @ T(RING_R, 0, 0)
            put(f"Chandelier_{i}_Bracket_{k}", brackets[rnd.randrange(len(brackets))], c, Mk)
            Mp = Mk @ T(PAN_X, 0, PAN_Z + 0.0035)
            put(f"Chandelier_{i}_PanWax_{k}", panwax[rnd.randrange(len(panwax))], c, Mp @ R(rnd.uniform(0, TAU)))
            me, _ = thick[rnd.randrange(len(thick))]
            off = (rnd.uniform(-0.008, 0.008), rnd.uniform(-0.008, 0.008))
            put(f"Chandelier_{i}_Candle_{k}", me, c, Mp @ T(off[0], off[1], 0.001) @ R(rnd.uniform(0, TAU)) @ R(rnd.uniform(-0.035, 0.035), "X") @ R(rnd.uniform(-0.035, 0.035), "Y"))
            Ms = C @ R(a + TAU / (2 * nc)) @ T(RING_R, 0, 0) @ R(rnd.uniform(-0.05, 0.05), "X") @ R(rnd.uniform(-0.03, 0.06), "Y")
            put(f"Chandelier_{i}_Spike_{k}", spikes[rnd.randrange(len(spikes))], c, Ms)

    # ---- wall torches
    c = child(col, "Torches")
    tb = [torch_bracket_mesh(f"TorchBracket_{k}", M, 80 + k) for k in range(2)]
    tm = [torch_mesh(f"Torch_{k}", M, col, 90 + k) for k in range(4)]
    rnd = random.Random(55)
    for i, (x, y, z, side) in enumerate(_torch_sites()):
        Mw = T(x, y, z) @ R(-side * pi / 2)
        put(f"Torch_{i}_Bracket", tb[i % len(tb)], c, Mw)
        put(f"Torch_{i}_Brand", tm[i % len(tm)], c, Mw @ T(TORCH_CUP[0], 0, TORCH_CUP[1]) @ R(TORCH_CUP[2], "Y"))

    # ---- the table
    c = child(col, "Table")
    tab = spec.TABLE
    z0 = tab["top"]
    zr = z0 + 0.003                                                                # on the cloth runner
    rnd = random.Random(8642)
    plates = [plate_mesh(f"Plate_{k}", M, 100 + k) for k in range(6)]
    goblets = [goblet_mesh(f"Goblet_{k}", M, 120 + k, wine=k % 3 != 2) for k in range(5)]
    goblet_empty = goblet_mesh("Goblet_spilt", M, 129, wine=False)
    tankards = [tankard_mesh(f"Tankard_{k}", M, 130 + k) for k in range(4)]
    knives = [knife_mesh(f"Knife_{k}", M, 140 + k) for k in range(5)]
    trenchers = [trencher_mesh(f"Trencher_{k}", M, 150 + k) for k in range(4)]
    puddle = puddle_mesh("WinePuddle", M, 160, 0.085)
    spoons = [spoon_mesh(f"Spoon_{k}", M, 162 + k) for k in range(3)]
    bowls = [bowl_mesh(f"Bowl_{k}", M, 166 + k) for k in range(3)]
    nseat = 14
    pitch = (tab["x1"] - tab["x0"]) / nseat
    n = 0

    def lay(name, me, c, m):
        """Nothing is laid where one of the three roast boards stands (hall2/feast.py: x -4.2, 0.4, 4.6)."""
        q = m.translation
        if abs(q.y) < 0.56 and any(abs(q.x - bx) < 1.16 for bx in (-4.2, 0.4, 4.6)):
            return None
        return put(name, me, c, m)
    for s in (-1, 1):
        for i in range(nseat):
            xc = tab["x0"] + (i + 0.5) * pitch + rnd.uniform(-0.07, 0.07)
            tag = f"{'S' if s < 0 else 'N'}{i:02d}"
            spilt = (s == -1 and i == 6)
            roll = rnd.random()
            if roll < 0.07 and not spilt:
                continue                                                          # an empty place
            pushed = rnd.random() < 0.18
            px, py = xc + (rnd.uniform(-0.14, 0.14) if pushed else rnd.uniform(-0.02, 0.02)), s * (0.375 + rnd.uniform(-0.035, 0.03) - (0.04 if pushed else 0))
            has_plate = roll < 0.78 or spilt
            if has_plate:
                lay(f"Plate_{tag}", plates[rnd.randrange(len(plates))], c, T(px, py, z0) @ R(rnd.uniform(0, TAU)))
            if not has_plate or rnd.random() < 0.22:
                tx, ty = (px, py) if not has_plate else (xc + s * rnd.uniform(0.3, 0.36), s * rnd.uniform(0.38, 0.45))
                lay(f"Trencher_{tag}", trenchers[rnd.randrange(len(trenchers))], c, T(tx, ty, z0) @ R((pi / 2 if rnd.random() < 0.3 else 0) + rnd.uniform(-0.3, 0.3)))
            kn = knives[rnd.randrange(len(knives))]
            kn_across = has_plate and rnd.random() < 0.25
            if kn_across:                                                          # knife left across the plate rim
                a = rnd.uniform(0, TAU)
                lay(f"Knife_{tag}", kn, c, T(px + 0.02 * cos(a), py + 0.02 * sin(a), z0 + 0.0225) @ R(a + rnd.uniform(-0.3, 0.3)))
            else:
                lay(f"Knife_{tag}", kn, c, T(xc - s * rnd.uniform(0.17, 0.215), s * rnd.uniform(0.39, 0.44), z0) @ R(-s * pi / 2 + rnd.uniform(-0.45, 0.45)) @ R(0.045, "Y"))
            on_plate = has_plate and not kn_across
            if rnd.random() < 0.45:
                lay(f"Spoon_{tag}", spoons[rnd.randrange(len(spoons))], c, T(xc - s * rnd.uniform(0.24, 0.28), s * rnd.uniform(0.38, 0.45), z0) @ R(s * pi / 2 + rnd.uniform(-0.5, 0.5)))
            if on_plate and rnd.random() < 0.3:
                lay(f"Bowl_{tag}", bowls[rnd.randrange(len(bowls))], c, T(px + rnd.uniform(-0.012, 0.012), py + rnd.uniform(-0.012, 0.012), z0 + 0.0044) @ R(rnd.uniform(0, TAU)))
            dx, dy = xc + s * rnd.uniform(0.13, 0.2), s * rnd.uniform(0.285, 0.325)
            if spilt:                                                              # a goblet knocked over, its wine run out toward the diner
                a = -pi / 2 - 0.55
                gx, gy = xc - 0.2, -0.3
                lay(f"Goblet_{tag}_spilt", goblet_empty, c, T(gx, gy, z0 + 0.0412) @ R(a) @ R(pi / 2 + 0.012, "Y"))
                lay(f"WinePuddle_{tag}", puddle, c, T(gx + 0.15 * cos(a), gy + 0.15 * sin(a), z0 + 0.0002) @ R(a))
            elif rnd.random() < 0.5:
                lay(f"Goblet_{tag}", goblets[rnd.randrange(len(goblets))], c, T(dx, dy, z0) @ R(rnd.uniform(0, TAU)))
            else:
                lay(f"Tankard_{tag}", tankards[rnd.randrange(len(tankards))], c, T(dx, dy, z0) @ R(rnd.uniform(0, TAU)))
            n += 1
    flagons = [flagon_mesh(f"Flagon_{k}", M, 170 + k) for k in range(2)]
    jugs = [jug_mesh("Jug_0", M, 180, M["clay"]), jug_mesh("Jug_1", M, 181, M["pewter"]), jug_mesh("Jug_2", M, 182, M["clay"])]
    for k, (x, y, kind) in enumerate(((-5.92, 0.14, "f"), (-2.8, -0.07, "j"), (-0.8, 0.1, "f"), (1.8, 0.08, "j"), (3.25, -0.09, "f"), (6.82, 0.08, "j"), (-7.75, -0.08, "j"))):
        me = flagons[k % 2] if kind == "f" else jugs[k % 3]
        put(f"{'Flagon' if kind == 'f' else 'Jug'}_{k}", me, c, T(x, y, zr) @ R(rnd.uniform(0, TAU)))
    salts = [salt_mesh(f"Salt_{k}", M, 190 + k) for k in range(2)]
    for k, (x, y) in enumerate(((-6.78, 0.13), (-2.35, 0.1), (2.08, -0.13), (5.64, -0.1))):
        put(f"Salt_{k}", salts[k % 2], c, T(x, y, zr) @ R(rnd.uniform(0, TAU)))
    big = plate_mesh("Charger", M, 199, 0.17)
    for k, (x, y) in enumerate(((-3.0, 0.16), (2.95, 0.17))):
        put(f"Charger_{k}", big, c, T(x, y, zr if abs(y) < 0.1 else z0) @ R(rnd.uniform(0, TAU)))
    for k, (x, y, kind, H, cds) in enumerate(STICKS):
        rnd2 = random.Random(300 + k)
        if kind == "candelabrum":
            put(f"Candelabrum_{k}", candelabrum_mesh(f"Candelabrum_{k}", M, 200 + k, H), c, T(x, y, zr))
            spots = [(T(x - CANDELABRUM_ARM[0], y, zr + CANDELABRUM_ARM[1]), 0.046, 0.0105), (T(x, y, zr + H), 0.046, 0.0105), (T(x + CANDELABRUM_ARM[0], y, zr + CANDELABRUM_ARM[1]), 0.046, 0.0105)]
        else:
            put(f"Candlestick_{k}", candlestick_mesh(f"Candlestick_{k}", M, 200 + k, H, M["iron"] if kind == "iron" else M["pewter"]), c, T(x, y, zr) @ R(rnd2.uniform(0, TAU)))
            spots = [(T(x, y, zr + H), 0.058, 0.0105)]
        for j, ((Ms, pr, rim), (cr, ch)) in enumerate(zip(spots, cds)):
            put(f"TableCandle_{k}_{j}", candle_mesh(f"TableCandle_{k}_{j}", M, rnd2, cr, ch, rnd2.uniform(0.05, 0.06)), c, Ms @ R(rnd2.uniform(0, TAU)) @ R(rnd2.uniform(-0.03, 0.03), "X"))
            put(f"TableCandleWax_{k}_{j}", panwax_mesh(f"TableWax_{k}_{j}", M, rnd2, pr - 0.004, rim, heavy=1.3 if kind != "candelabrum" else 0.8), c, Ms @ R(rnd2.uniform(0, TAU)))

    # ---- fire-irons and log basket
    c = child(col, "FireIrons")
    rnd = random.Random(77)
    S = T(-3.9, 5.0, 0.0) @ R(0.35)
    put("FireIrons_Stand", stand_mesh("FireIronStand", M), c, S)
    shv, pan = shovel_mesh("FireShovel", M, col)
    tools = [(poker_mesh("FirePoker", M), None), (shv, pan), (tongs_mesh("FireTongs", M), None)]
    for (me, extra), x, nm in zip(tools, PEGS, ("Poker", "Shovel", "Tongs")):
        zb = STAND_H - 0.03 + (-0.012 if x else 0.0)
        Mt = S @ T(x, -0.042, zb + 0.0055 + 0.022 * 2 - 0.0055 - 0.0055) @ R(rnd.uniform(-0.05, 0.05), "Y") @ R(rnd.uniform(0.02, 0.06), "X") @ R(pi / 2 + rnd.uniform(-0.2, 0.2))
        put(f"FireIrons_{nm}", me, c, Mt)
        if extra:
            put(f"FireIrons_{nm}_Pan", extra, c, Mt)
    Bm = T(-4.75, 5.95, 0.0) @ R(0.12)
    put("LogBasket", basket_mesh("LogBasket", M), c, Bm)
    lay = [(-0.115, 0.0), (0.0, 0.0), (0.115, 0.0), (-0.06, 1.0), (0.06, 1.0), (0.0, 2.0), (-0.13, 1.7)]
    zrow = [0.06, 0.06, 0.06]
    for k, (y, row) in enumerate(lay):
        me, rad = log_mesh(f"Log_{k}", M, 400 + k)
        z = 0.062 + rad + row * 0.105
        put(f"Log_{k}", me, c, Bm @ T(rnd.uniform(-0.03, 0.03), y, z) @ R(rnd.uniform(-0.08, 0.08)) @ R(rnd.uniform(0, TAU), "X"))
    me, rad = log_mesh("Log_floor", M, 410)
    put("Log_floor", me, c, T(-4.25, 5.6, rad * 0.95) @ R(1.1) @ R(2.0, "X"))

    if os.environ.get("HALL2_STANDIN"):                                            # test-only stand-ins for other builders' parts
        _standins(col, spec)


def _standins(col, spec):
    g = G()
    t = spec.TABLE
    g.sweep([(t["x0"], 0, t["top"] - 0.03), (t["x1"], 0, t["top"] - 0.03)], rect(0.06, 2 * t["half_w"], 0.004), up=(0, 0, 1))
    g.sweep([(spec.X0, 0, -0.05), (spec.X1, 0, -0.05)], rect(0.1, spec.W, 0.004), up=(0, 0, 1))
    for y in (spec.Y0 - 0.25, spec.Y1 + 0.25):
        g.sweep([(spec.X0, y, 4.0), (spec.X1, y, 4.0)], rect(8.0, 0.5, 0.004), up=(0, 0, 1))
    for (x, y, z, side) in _torch_sites():
        g.sweep([(x, y + side * (PIER_PROUD / 2 + 0.01), 0.0), (x, y + side * (PIER_PROUD / 2 + 0.01), 7.0)], rect(PIER_PROUD + 0.02, 0.6, 0.004), up=(0, 1, 0))
    put("STANDIN_room", g.mesh("STANDIN_room", [mat_wood("standin", (0.05, 0.035, 0.025), (0.12, 0.085, 0.055), (2, 30, 30), 0.6)]), col)


ASSEMBLER = """
- LIGHTS: one point light per chandelier (300 W, at the candle flames' height on the wheel axis), per wall torch (110 W) and per
  table candlestick (14 to 32 W). Flame meshes are emissive but are not sampled as lights (emission_sampling NONE).
- Chains: main chain runs up the wheel axis to an eye bolt at z = 10.8; a square washer plate sits at z = 10.86 to 10.87 and the
  bolt shank carries on to z = 11.1 so it buries into the ridge piece whatever its depth.
- Torches: back plates sit PIER_PROUD (0.15 m) in from the wall faces at y = +/-7; two tangs run 0.28 m back into the masonry.
  Set metalwork.PIER_PROUD before build() if the piers stand out by a different amount.
- Table: the centre strip |y| < 0.22 is left clear for 0.95 m either side of x = -4.2, 0.4 and 4.6 (food props). Centre-line
  pieces stand 3 mm high for the cloth runner and keep 0.3 m or more from its rucks at x = -5.6, -1.9, 1.3, 4.4, 6.0.
- HALL2_STANDIN=1 in the environment adds a plain table/floor/wall stand-in for test renders only.
"""
