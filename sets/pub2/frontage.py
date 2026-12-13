"""pub2 part: frontage. The street door, the five windows, glass, the four advertising mirrors, the snob screens and
all the gaslight of the Ten Bells public bar.

Everything is made in code. Local frame of anything set in or hung on a wall: x along the wall (to the RIGHT of someone
in the room facing that wall), y INTO the wall (0 = the nominal inner wall face, so the room is at negative y), z up.

Lettered glass reads the right way round from inside the room (LETTER_READS_INSIDE); a real pub window reads from the
street. Set it False to flip.
"""
import importlib.util
import math
import random
from math import cos, pi, sin
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector, noise

PRE = "PUB2_Frontage_"
MP = "MAT_p2_frontage_"
TAU = 2 * pi
ART = Path(__file__).resolve().parent.parent / "art"
LETTER_READS_INSIDE = True

try:
    import spec as _S
except ImportError:                                           # imported from somewhere that has not put pub2 on the path
    _sp = importlib.util.spec_from_file_location("p2_frontage_spec", Path(__file__).resolve().parent / "spec.py")
    _S = importlib.util.module_from_spec(_sp)
    _sp.loader.exec_module(_S)

GAS = (1.0, 0.72, 0.4)
BRACKET_W, BURNER_W = 70, 90          # watts: one light per wall bracket, one per gasolier burner
MIRROR_BACK = 0.022                   # the back of a mirror frame stands this far off the nominal wall plane
OVERMANTEL_LIFT = 0.085               # the overmantel is hung this much higher than WALL_ITEMS says, to clear the dado cap
PORTER_GLASS = (0.72, 0.48)           # the porter mirror is made smaller than WALL_ITEMS: the pier is only 0.90 m between architraves


def _bracket_frame(b):
    x, y, nx, ny = b
    return Vector((x, y, _S.BRACKET_Z)), Vector((nx, ny, 0.0))


def _lights():
    out = []
    for i, b in enumerate(_S.BRACKETS):
        o, n = _bracket_frame(b)
        p = o + n * 0.37 + Vector((0, 0, -0.13))
        out.append((f"Gas_bracket_{i}", tuple(round(c, 3) for c in p), BRACKET_W, GAS, 0.04))
    for i, (x, y) in enumerate(_S.GASOLIERS):
        for k in range(3):
            a = _gasolier_angle(i, k)
            r = _S.GASOLIER["arm_r"] + 0.07
            out.append((f"Gas_gasolier_{i}_{k}", (round(x + r * cos(a), 3), round(y + r * sin(a), 3), _S.GASOLIER["burner_z"] - 0.135),
                        BURNER_W, GAS, 0.04))
    return out


def _gasolier_angle(i, k):
    return (0.35, 1.25)[i % 2] + k * TAU / 3


LIGHTS = _lights()

TEST_VIEWS = [
    _S.CAMERAS["Hearth"],                                             # 0 the set camera that sees the west windows and the overmantel
    ((-3.5, -0.5, 1.6), (-6.0, -0.5, 2.0), 24),                       # 1 a west window from 2.5 m
    ((-5.2, -0.35, 1.65), (-6.12, -0.5, 1.72), 28),                   # 2 its lettered pane from 0.8 m
    ((-4.9, -4.3, 1.5), (-4.9, -5.6, 1.2), 20),                       # 3 the street door from inside at 1.2 m
    ((0.72, 4.98, 2.9), (1.02, 5.48, 3.07), 28),                      # 4 a mirror frame corner within 0.6 m
    ((-3.6, 3.3, 1.7), (-3.6, 5.05, 2.4), 24),                        # 5 the overmantel mirror
    ((-0.55, 4.72, 2.22), (-1.0, 5.25, 2.27), 35),                    # 6 a wall bracket within 0.8 m
    ((-2.3, 0.95, 2.62), (-3.0, 1.5, 2.95), 28),                      # 7 a gasolier within 0.8 m
    ((4.25, 2.4, 1.55), (4.25, 1.5, 1.42), 24),                       # 8 the snob screens from the room side at 0.9 m
    ((-4.45, -4.75, 0.75), (-4.9, -5.45, 0.3), 28),                   # 9 door foot: kick plates, threshold, hinges
    ((-5.3, -0.45, 2.5), (-6.1, -0.6, 2.7), 35),                      # 10 a leaded top light close
    ((-5.3, 3.0, 1.35), (-6.05, 2.6, 1.25), 28),                      # 11 window board, curtain and rail close
    _S.CAMERAS["Door"],                                               # 12 the Door camera: how the gaslight falls
    ((0.3, 3.7, 1.7), (0.3, 5.5, 2.6), 28),                           # 13 the gin mirror whole
    ((-5.25, -4.55, 2.32), (-5.72, -5.0, 2.31), 50),                   # 14 the bracket with the missing globe: a bare fishtail
    ((-5.0, 2.7, 1.2), (-6.05, 2.55, 1.08), 50),                       # 15 the half-curtain's lower folds, hem and tears from 1 m
]


# ------------------------------------------------------------------------------------------------------------------ small maths
def T(x, y=0.0, z=0.0):
    return Matrix.Translation((x, y, z))


def R(a, axis="Z"):
    return Matrix.Rotation(a, 4, axis)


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


def circ(r, n=8, ry=None):
    ry = r if ry is None else ry
    return [(r * cos(TAU * i / n), ry * sin(TAU * i / n)) for i in range(n)]


def _area(p):
    return 0.5 * sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))


def _clip_half(p, nx, nz, d):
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


def _clip_rect(p, xa, xb, za, zb):
    for (nx, nz, d) in ((1, 0, xb), (-1, 0, -xa), (0, 1, zb), (0, -1, -za)):
        p = _clip_half(p, nx, nz, d)
        if len(p) < 3:
            return []
    return p


def _inset(p, d):
    """Mitred inset of a counter-clockwise polygon. None when it is too small."""
    n = len(p)
    out = []
    for i in range(n):
        a, b, c = p[i - 1], p[i], p[(i + 1) % n]
        e0x, e0z, e1x, e1z = b[0] - a[0], b[1] - a[1], c[0] - b[0], c[1] - b[1]
        l0, l1 = math.hypot(e0x, e0z), math.hypot(e1x, e1z)
        if l0 < 1e-6 or l1 < 1e-6:
            return None
        n0x, n0z, n1x, n1z = -e0z / l0, e0x / l0, -e1z / l1, e1x / l1
        k = max(0.2, 1 + n0x * n1x + n0z * n1z)
        out.append((b[0] + d * (n0x + n1x) / k, b[1] + d * (n0z + n1z) / k))
    for i in range(n):
        a, b, A, B = p[i], p[(i + 1) % n], out[i], out[(i + 1) % n]
        if (b[0] - a[0]) * (B[0] - A[0]) + (b[1] - a[1]) * (B[1] - A[1]) <= 0:
            return None
    return out


def wall_M(wall, a, z=0.0):
    S = _S
    if wall == "W":
        o, ax, out = (S.X0, a, z), (0, 1, 0), (-1, 0, 0)
    elif wall == "S":
        o, ax, out = (a, S.Y0, z), (-1, 0, 0), (0, -1, 0)
    elif wall == "N":
        o, ax, out = (a, S.Y1, z), (1, 0, 0), (0, 1, 0)
    elif wall == "E":
        o, ax, out = (S.X1, a, z), (0, -1, 0), (1, 0, 0)
    else:                                                     # the chimney breast face
        o, ax, out = (a, S.HEARTH["y_front"], z), (1, 0, 0), (0, 1, 0)
    return Matrix(((ax[0], out[0], 0, o[0]), (ax[1], out[1], 0, o[1]), (0, 0, 1, o[2]), (0, 0, 0, 1)))


# ---------------------------------------------------------------------------------------------------------------- geometry kit
class G:
    """A bmesh being filled with clean closed pieces. Every vertex carries p2t (a per-piece tone) and p2g (a 0..1 height)."""

    def __init__(self, seed=0, uv=False):
        self.bm = bmesh.new()
        self.lt = self.bm.verts.layers.float.new("p2t")
        self.lg = self.bm.verts.layers.float.new("p2g")
        self.uv = None
        if uv:
            L = self.bm.loops.layers.uv
            self.uv = (L.new("p2uv"), L.new("p2m"), L.new("p2sz"))
        self.rnd = random.Random(seed)
        self.tone = 0.5
        self.M = None

    def retone(self, lo=0.0, hi=1.0):
        self.tone = lo + (hi - lo) * self.rnd.random()

    def _v(self, p, g=0.0):
        p = Vector(p)
        if self.M is not None:
            p = self.M @ p
        v = self.bm.verts.new(p)
        v[self.lt] = self.tone
        if g:
            v[self.lg] = g
        return v

    def loft(self, rings, mat=0, loop=False, cap=(False, False), glow=None):
        bm, rv = self.bm, []
        for i, ring in enumerate(rings):
            gv = 0.0 if glow is None else glow[i]
            rv.append([self._v(p, gv) for p in ring])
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
                try:
                    face = bm.faces.new(f)
                except ValueError:
                    continue
                face.material_index = mat
        for want, vs in zip(cap, (rv[0], rv[-1])):
            if want and len(vs) > 2:
                bm.faces.new(vs).material_index = mat
        return rv

    def grid(self, rows, mat=0, skip=(), mat2=None, row2=None):
        """An open sheet: rows of points, not wrapped. skip: (row, column) quads left out (a tear); mat2 from row row2 on."""
        rv = [[self._v(p) for p in row] for row in rows]
        for r, (a, b) in enumerate(zip(rv, rv[1:])):
            for j in range(len(a) - 1):
                if (r, j) in skip:
                    continue
                self.bm.faces.new((a[j], a[j + 1], b[j + 1], b[j])).material_index = mat2 if (mat2 is not None and r >= row2) else mat

    def box(self, x0, x1, y0, y1, z0, z1, mat=0):
        self.loft([[(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]],
                  mat, cap=(True, True))

    def ext(self, prof, fa, fb, mat=0):
        """A profile [(u, v)] placed by fa(u, v) at one end and fb(u, v) at the other: a straight moulding with any end cut."""
        self.loft([[fa(u, v) for (u, v) in prof], [fb(u, v) for (u, v) in prof]], mat, cap=(True, True))

    def frame(self, x0, x1, z0, z1, prof, mat=0, y=0.0, d=1.0, sides="BRTL", retone=True):
        """Four mitred lengths of moulding round a rectangle in the xz plane. prof = [(u out from the edge, v added to y)]."""
        C = {"B": ((x0, z0, -1, -1), (x1, z0, 1, -1)), "R": ((x1, z0, 1, -1), (x1, z1, 1, 1)),
             "T": ((x1, z1, 1, 1), (x0, z1, -1, 1)), "L": ((x0, z1, -1, 1), (x0, z0, -1, -1))}
        for k in sides:
            if retone:
                self.retone()
            self.loft([[(cx + sx * u * d, y + v, cz + sz * u * d) for (u, v) in prof] for (cx, cz, sx, sz) in C[k]], mat, cap=(True, True))

    def lathe(self, prof, n=24, mat=0, M=None, f=None, glow=None, loop=False):
        rings, gl = [], []
        for (r, z) in prof:
            if r < 1e-7:
                p = Vector((0, 0, z))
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

    def sweep(self, path, sec, scale=None, up=None, mat=0, M=None, cap=True, glow=None):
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
            if abs(sx) < 1e-7 and abs(sy) < 1e-7:
                ring = [path[i].copy()]
            else:
                ring = [path[i] + u * (x * sx) + v * (y * sy) for x, y in sec]
            if M:
                ring = [M @ p for p in ring]
            rings.append(ring)
        return self.loft(rings, mat, cap=(cap, cap), glow=glow)

    def torus(self, M, rmaj, rmin, n=20, k=8, mat=0):
        return self.lathe([(rmaj + rmin * cos(TAU * i / k), rmin * sin(TAU * i / k)) for i in range(k)], n, mat, M, loop=True)

    def ball(self, c, r, n=10, k=5, mat=0, M=None, sc=(1, 1, 1)):
        prof = [(r * sin(pi * i / k), -r * cos(pi * i / k)) for i in range(k + 1)]
        prof[0], prof[-1] = (0, -r), (0, r)
        Mb = T(*c) @ Matrix.Diagonal((sc[0], sc[1], sc[2], 1))
        self.lathe(prof, n, mat, (M @ Mb) if M else Mb)

    def pane(self, poly, y, th, mat=0, rect=None, art=None, tilt=(0.0, 0.0), flip=False):
        """A flat piece of glass: polygon [(x, z)] extruded th about y, tilted a hair about its centre, with the three UV sets."""
        xs, zs = [p[0] for p in poly], [p[1] for p in poly]
        xa, xb, za, zb = rect or (min(xs), max(xs), min(zs), max(zs))
        cx, cz, hw, hh = (xa + xb) / 2, (za + zb) / 2, (xb - xa) / 2, (zb - za) / 2
        ax = art or (xa, xb, za, zb)
        Mt = T(cx, y, cz) @ R(tilt[0], "X") @ R(tilt[1], "Z") @ T(-cx, -y, -cz)
        fr = [self._v(Mt @ Vector((x, y - th / 2, z))) for (x, z) in poly]
        bk = [self._v(Mt @ Vector((x, y + th / 2, z))) for (x, z) in poly]
        src = {}
        for vs in (fr, bk):
            for v, q in zip(vs, poly):
                src[v] = q
        n = len(poly)
        faces = [fr, bk[::-1]] + [(fr[i], fr[(i + 1) % n], bk[(i + 1) % n], bk[i]) for i in range(n)]
        for f in faces:
            face = self.bm.faces.new(f)
            face.material_index = mat
            if self.uv:
                for lp in face.loops:
                    x, z = src[lp.vert]
                    u01 = (x - ax[0]) / (ax[1] - ax[0])
                    lp[self.uv[0]].uv = ((1 - u01) if flip else u01, (z - ax[2]) / (ax[3] - ax[2]))
                    lp[self.uv[1]].uv = (x - cx, z - cz)
                    lp[self.uv[2]].uv = (hw, hh)

    def mesh(self, name, mats, sharp=35.0):
        bm = self.bm
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        me = bpy.data.meshes.new(PRE + name)
        bm.to_mesh(me)
        bm.free()
        for m in mats:
            me.materials.append(m)
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        try:
            me.set_sharp_from_angle(angle=math.radians(sharp))
        except Exception:
            pass
        me.update()
        return me


def put(col, name, g, mats, M=None, bevel=0.0, sharp=35.0, solid=0.0):
    ob = bpy.data.objects.new(PRE + name, g.mesh(name, mats, sharp))
    col.objects.link(ob)
    if M is not None:
        ob.matrix_world = M
    if solid:
        m = ob.modifiers.new("Solidify", "SOLIDIFY")
        m.thickness, m.offset = solid, 0.0
    if bevel:
        m = ob.modifiers.new("Bevel", "BEVEL")
        m.width, m.segments, m.limit_method, m.angle_limit = bevel, 2, "ANGLE", math.radians(40)
    return ob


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

    def co(self, scale=None):
        if self._co is None:
            self._co = self.new("ShaderNodeTexCoord").outputs["Object"]
        if scale is None:
            return self._co
        mp = self.new("ShaderNodeMapping")
        self.link(self._co, mp.inputs["Vector"])
        mp.inputs["Scale"].default_value = scale
        return mp.outputs[0]

    def sep(self, vec):
        n = self.new("ShaderNodeSeparateXYZ")
        self.link(vec, n.inputs[0])
        return n.outputs

    def uvmap(self, name):
        n = self.new("ShaderNodeUVMap")
        n.uv_map = name
        return n.outputs[0]

    def noise(self, scale, detail=4.0, rough=0.55, vec=None):
        n = self.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        self.link(vec or self.co(), n.inputs["Vector"])
        return n.outputs[0]

    def voro(self, scale, vec=None, feature="F1"):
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

    def bump(self, height, strength=0.3, dist=0.001):
        n = self.new("ShaderNodeBump")
        n.inputs["Strength"].default_value, n.inputs["Distance"].default_value = strength, dist
        self.put(n.inputs["Height"], height)
        if self.b:
            self.link(n.outputs[0], self.b.inputs["Normal"])
        return n.outputs[0]

    def attr(self, name):
        n = self.new("ShaderNodeAttribute")
        n.attribute_name = name
        return n.outputs["Fac"]

    def point(self, lo, hi):
        g = self.new("ShaderNodeNewGeometry")
        return self.ramp(g.outputs["Pointiness"], [(lo, 0.0), (hi, 1.0)])

    def shmix(self, fac, a, b):
        n = self.new("ShaderNodeMixShader")
        self.put(n.inputs[0], fac)
        self.link(a, n.inputs[1])
        self.link(b, n.inputs[2])
        return n.outputs[0]

    def image(self, path, vec, noncolor=False, ext="CLIP"):
        img = bpy.data.images.load(str(path), check_existing=True)
        n = self.new("ShaderNodeTexImage")
        n.image, n.extension = img, ext
        if noncolor:
            try:
                img.colorspace_settings.name = "Non-Color"
            except Exception:
                pass
        self.link(vec, n.inputs["Vector"])
        return n


def m_wood(name, dark, pale, bare=(0.30, 0.2, 0.115), rough=0.3, wear=0.7, dirt=0.5, door=False, rings=False):
    t = NT(name)
    g = t.noise(1.0, 5, 0.6, t.co((9, 9, 0.7)))
    fine = t.noise(1.0, 3, 0.6, t.co((190, 190, 7)))
    tone = t.attr("p2t")
    base = t.mix(t.ramp(g, [(0.3, 0.0), (0.72, 1.0)]), dark, pale)
    base = t.mix(t.math("MULTIPLY", fine, 0.45), base, (0.012, 0.006, 0.003))
    hsv = t.new("ShaderNodeHueSaturation")
    t.put(hsv.inputs["Value"], t.math("ADD", 0.6, t.math("MULTIPLY", tone, 0.8)))
    t.put(hsv.inputs["Color"], base)
    base = hsv.outputs[0]
    w = t.math("MULTIPLY", t.math("MULTIPLY", t.point(0.52, 0.64), t.ramp(t.noise(11), [(0.3, 0.25), (0.7, 1.0)])), wear, clamp=True)
    if door:                                                   # hands round the handle and along the meeting stile; mud low down
        s = t.sep(t.co())
        hx = t.math("DIVIDE", t.math("SUBTRACT", s[0], 0.47), 0.3)
        hz = t.math("DIVIDE", t.math("SUBTRACT", s[2], 1.2), 0.55)
        hand = t.math("SUBTRACT", 1.0, t.math("SQRT", t.math("ADD", t.math("MULTIPLY", hx, hx), t.math("MULTIPLY", hz, hz))), clamp=True)
        strip = t.math("MULTIPLY", t.ramp(s[0], [(0.5, 0.0), (0.535, 1.0)]), t.ramp(s[2], [(0.3, 0.0), (0.9, 1.0)]))
        hw = t.math("MULTIPLY", t.math("MAXIMUM", hand, strip), t.ramp(t.noise(34, 3), [(0.3, 0.35), (0.65, 1.0)]))
        w = t.math("MAXIMUM", w, t.math("MULTIPLY", hw, 0.9), clamp=True)
    base = t.mix(w, base, bare)
    gr = t.math("MULTIPLY", t.ramp(t.noise(2.6, 4), [(0.38, 0.0), (0.75, 1.0)]), dirt)
    base = t.mix(gr, base, (0.012, 0.009, 0.006))
    r = t.math("ADD", t.math("ADD", rough, t.math("MULTIPLY", w, 0.4)), t.math("MULTIPLY", gr, 0.25), clamp=True)
    if door:
        mud = t.math("MULTIPLY", t.ramp(s[2], [(0.02, 1.0), (0.6, 0.0)]), t.ramp(t.noise(17, 4, 0.7), [(0.28, 0.0), (0.58, 1.0)]))
        base = t.mix(mud, base, (0.075, 0.058, 0.04))
        r = t.math("MAXIMUM", r, t.math("MULTIPLY", mud, 0.92))
    if rings:                                                  # pot rings on the window boards
        v = t.voro(4.5, t.co((1, 1, 0.01)))
        ring = t.math("MULTIPLY", t.math("LESS_THAN", t.math("ABSOLUTE", t.math("SUBTRACT", v, 0.19)), 0.012),
                      t.ramp(t.noise(30), [(0.35, 0.0), (0.6, 1.0)]))
        base = t.mix(t.math("MULTIPLY", ring, 0.75), base, (0.2, 0.17, 0.13))
        r = t.math("MAXIMUM", r, t.math("MULTIPLY", ring, 0.8))
    t.set("Base Color", base)
    t.set("Roughness", r)
    t.bump(t.math("ADD", fine, t.math("MULTIPLY", g, 0.5)), 0.35, 0.0008)
    return t.m


def m_brass(name="brass", verd=0.4, tarnish=(0.04, 0.022, 0.009)):
    t = NT(name)
    n, f = t.noise(16, 4), t.noise(130, 3, 0.6)
    tone = t.attr("p2t")
    pol = t.math("ADD", t.math("MULTIPLY", t.point(0.62, 0.78), 0.3),
                 t.math("ADD", t.ramp(tone, [(0.9, 0.0), (0.95, 1.0)]), t.math("MULTIPLY", t.ramp(n, [(0.42, 0.0), (0.75, 1.0)]), 0.5)), clamp=True)
    vm = t.math("MULTIPLY", t.math("MULTIPLY", t.ramp(t.noise(7, 4, 0.65), [(0.56, 0.0), (0.72, 1.0)]), t.math("SUBTRACT", 1.0, pol)), verd)
    base = t.mix(pol, tarnish, (0.68, 0.45, 0.14))
    base = t.mix(vm, base, t.mix(f, (0.07, 0.2, 0.15), (0.2, 0.36, 0.28)))
    t.set("Base Color", base)
    t.set("Metallic", t.math("SUBTRACT", 1.0, t.math("MULTIPLY", vm, 0.8)))
    t.set("Roughness", t.math("ADD", t.mix(pol, (0.5, 0.5, 0.5), (0.17, 0.17, 0.17)), t.math("MULTIPLY", vm, 0.4), clamp=True))
    t.bump(t.math("ADD", f, t.math("MULTIPLY", n, 2.0)), 0.25, 0.0006)
    return t.m


def m_gilt():
    t = NT("gilt")
    tone = t.attr("p2t")
    n = t.noise(28, 4, 0.6)
    gold = t.mix(n, (0.36, 0.22, 0.06), (0.6, 0.39, 0.11))
    rub = t.math("MULTIPLY", t.point(0.51, 0.57), t.ramp(n, [(0.2, 0.15), (0.55, 1.0)]))
    grime = t.new("ShaderNodeNewGeometry")
    rec = t.ramp(grime.outputs["Pointiness"], [(0.44, 1.0), (0.5, 0.0)])
    base = t.mix(t.math("MULTIPLY", rub, 0.8), gold, (0.2, 0.045, 0.024))
    base = t.mix(t.math("MULTIPLY", rec, 0.9), base, (0.022, 0.016, 0.009))
    smoke = t.ramp(t.noise(3.0, 3), [(0.25, 0.05), (0.8, 0.7)])
    base = t.mix(smoke, base, (0.03, 0.02, 0.01))
    pl = t.math("GREATER_THAN", tone, 1.5)
    base = t.mix(pl, base, t.mix(n, (0.55, 0.52, 0.46), (0.78, 0.76, 0.7)))
    t.set("Base Color", base)
    t.set("Metallic", t.math("MULTIPLY", t.math("SUBTRACT", 1.0, t.math("MAXIMUM", t.math("MAXIMUM", rub, rec), smoke), clamp=True),
                             t.math("SUBTRACT", 1.0, pl)))
    t.set("Roughness", t.math("ADD", 0.42, t.math("MULTIPLY", t.math("MAXIMUM", rec, pl), 0.5), clamp=True))
    t.bump(t.noise(160, 3, 0.6), 0.25, 0.0005)
    return t.m


def m_plain(name, colour, rough, metallic=0.0, bump=None, vary=0.0, **kw):
    t = NT(name)
    c = colour
    if vary:
        n = t.noise(vary, 4, 0.6)
        c = t.mix(n, tuple(x * 0.45 for x in colour), tuple(min(1, x * 1.35) for x in colour))
    t.set("Base Color", c)
    t.set("Roughness", rough)
    t.set("Metallic", metallic)
    for k, v in kw.items():
        t.set(k, v)
    if bump:
        t.bump(t.noise(bump[0], 4, 0.6), bump[1], bump[2])
    return t.m


def m_stone(name="stone", wet=0.5):
    t = NT(name)
    n, f = t.noise(5, 5, 0.6), t.noise(90, 4, 0.7)
    t.set("Base Color", t.mix(n, (0.05, 0.047, 0.042), (0.17, 0.16, 0.145)))
    w = t.ramp(t.noise(2.2, 3), [(0.45 - 0.2 * wet, 0.0), (0.7, 1.0)])
    t.set("Roughness", t.mix(w, (0.85, 0.85, 0.85), (0.22, 0.22, 0.22)))
    t.bump(t.math("ADD", f, n), 0.5, 0.0015)
    return t.m


def m_glass(name, mode, art=None, bands=(0.028, 0.050, 0.064, 0.071), frost_r=0.48, wet=True):
    """Window glass. mode: frost (acid-etched with clear cut border lines), letter (frost plus the lettered panel from the art's
    alpha), plain (frosted all over), clear, lead (coloured or rolled glass for the leaded lights, colour from p2t)."""
    t = NT(name, principled=False)
    sm, ss = t.sep(t.uvmap("p2m")), t.sep(t.uvmap("p2sz"))
    du = t.math("SUBTRACT", ss[0], t.math("ABSOLUTE", sm[0]))
    dv = t.math("SUBTRACT", ss[1], t.math("ABSOLUTE", sm[1]))
    d = t.math("MINIMUM", du, dv)

    def band(a, b):
        return t.math("MULTIPLY", t.math("GREATER_THAN", d, a), t.math("LESS_THAN", d, b))

    tint = (0.8, 0.87, 0.84)
    gold_f = None
    if mode in ("frost", "letter"):
        frost = t.math("SUBTRACT", 1.0, t.math("MAXIMUM", band(bands[0], bands[1]), band(bands[2], bands[3])))
        if mode == "letter":
            uv = t.uvmap("p2uv")
            su = t.sep(uv)
            inside = t.math("MULTIPLY", t.math("MULTIPLY", t.math("GREATER_THAN", su[0], 0.004), t.math("LESS_THAN", su[0], 0.996)),
                            t.math("MULTIPLY", t.math("GREATER_THAN", su[1], 0.002), t.math("LESS_THAN", su[1], 0.998)))
            img = t.image(ART / "victorian" / art, uv)
            a = t.ramp(img.outputs["Alpha"], [(0.25, 0.0), (0.7, 1.0)])
            frost = t.math("ADD", frost, t.math("MULTIPLY", inside, t.math("SUBTRACT", a, frost)))
            gold_f = t.math("MULTIPLY", t.math("MULTIPLY", inside, t.math("SUBTRACT", 1.0, a)), 0.92)
    elif mode == "plain":
        frost = t.math("ADD", 0.9, t.math("MULTIPLY", t.noise(3), 0.1))
    elif mode == "lead":
        frost = 0.22
        tint = t.ramp(t.attr("p2t"), [(0.0, (0.85, 0.5, 0.08)), (0.2, (0.55, 0.03, 0.03)), (0.4, (0.1, 0.4, 0.16)), (0.55, (0.08, 0.2, 0.55)),
                                      (0.7, (0.5, 0.6, 0.48)), (0.85, (0.62, 0.56, 0.36))], "CONSTANT")
    else:
        frost = 0.0
    rough = t.math("ADD", t.math("MULTIPLY", frost, frost_r), 0.015)
    co = t.co()
    if wet:                                                    # condensation misting the clear glass, rain beads and runs
        mist = t.math("MULTIPLY", t.ramp(t.noise(4.5, 4, 0.6), [(0.4, 0.0), (0.8, 1.0)]), 0.16)
        rough = t.math("ADD", rough, mist, clamp=True)
    drops = t.ramp(t.voro(210), [(0.0, 1.0), (0.32, 0.0)])
    runs = t.ramp(t.noise(1.0, 2, 0.5, t.co((130, 130, 2.2))), [(0.62, 0.0), (0.7, 1.0)])
    h = t.math("ADD", t.math("MULTIPLY", drops, 0.6), runs)
    if mode == "lead":
        h = t.math("ADD", h, t.math("MULTIPLY", t.noise(55, 3, 0.6), 3.0))
    bmp = t.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value, bmp.inputs["Distance"].default_value = (0.3 if wet or mode == "lead" else 0.05), 0.0005
    t.put(bmp.inputs["Height"], h)
    b = t.new("ShaderNodeBsdfPrincipled")
    if mode != "lead":                                        # etched glass scatters light back: darker and uneven in transmission
        film = t.ramp(t.noise(1.0, 4, 0.6, t.co((7, 7, 1.1))), [(0.3, 0.0), (0.8, 1.0)])
        tint = t.mix(t.math("MULTIPLY", t.math("ADD", t.math("MULTIPLY", frost, 0.55), t.math("MULTIPLY", film, 0.3)), 1.0, clamp=True), tint, (0.3, 0.33, 0.3))
    t.put(b.inputs["Base Color"], tint)
    t.put(b.inputs["Transmission Weight"], 1.0)
    t.put(b.inputs["Roughness"], rough)
    t.put(b.inputs["IOR"], 1.5)
    t.link(bmp.outputs[0], b.inputs["Normal"])
    tr = t.new("ShaderNodeBsdfTransparent")
    grey = t.ramp(frost, [(0.0, 0.95), (1.0, 0.6)])
    t.put(tr.inputs["Color"], t.mix(1.0, tint, grey, "MULTIPLY"))
    lp = t.new("ShaderNodeLightPath")
    glass = t.shmix(lp.outputs["Is Shadow Ray"], b.outputs[0], tr.outputs[0])
    if gold_f is not None:                                    # the cut letters and ornament are gilded: from inside, dull gold against the light
        gd = t.new("ShaderNodeBsdfPrincipled")
        t.put(gd.inputs["Base Color"], t.mix(t.noise(40, 3), (0.22, 0.13, 0.035), (0.5, 0.33, 0.1)))
        t.put(gd.inputs["Metallic"], 1.0)
        t.put(gd.inputs["Roughness"], 0.42)
        glass = t.shmix(gold_f, glass, gd.outputs[0])
    g1 = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, t.math("DIVIDE", d, 0.05), clamp=True), 0.85)
    g3 = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, t.math("DIVIDE", t.math("ADD", sm[1], ss[1]), 0.3), clamp=True), 0.45)
    g1 = t.math("MAXIMUM", g1, g3)
    g2 = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, t.math("DIVIDE", t.math("ADD", du, dv), 0.22), clamp=True), 0.7)
    grime = t.math("MULTIPLY", t.math("ADD", t.math("MAXIMUM", g1, g2), 0.1), t.ramp(t.noise(26, 3, 0.6, co), [(0.25, 0.45), (0.7, 1.0)]), clamp=True)
    df = t.new("ShaderNodeBsdfDiffuse")
    t.put(df.inputs["Color"], (0.028, 0.023, 0.016))
    t.link(t.shmix(grime, glass, df.outputs[0]), t.out.inputs[0])
    return t.m


def m_plate():
    """The front of a mirror: 6 mm plate with a film of smoke on it."""
    t = NT("mirror_plate")
    t.set("Base Color", (0.93, 0.88, 0.79))
    t.set("Transmission Weight", 1.0)
    t.set("IOR", 1.5)
    t.set("Roughness", t.ramp(t.noise(6, 4, 0.6), [(0.3, 0.0), (0.85, 0.09)]))
    return t.m


def m_silver(name, art):
    """The back of the plate: silvering where the mask is white (foxed, spotted, creeping black from the edges), paint elsewhere."""
    t = NT(name, principled=False)
    uv = t.uvmap("p2uv")
    col = t.image(ART / "victorian" / f"{art}.png", uv, ext="EXTEND")
    msk = t.image(ART / "victorian" / f"{art}_mask.png", uv, noncolor=True, ext="EXTEND")
    sm, ss = t.sep(t.uvmap("p2m")), t.sep(t.uvmap("p2sz"))
    d = t.math("MINIMUM", t.math("SUBTRACT", ss[0], t.math("ABSOLUTE", sm[0])), t.math("SUBTRACT", ss[1], t.math("ABSOLUTE", sm[1])))
    edge = t.ramp(d, [(0.0, 1.0), (0.16, 0.0)])
    n1, n2 = t.noise(60, 4, 0.7, t.uvmap("p2m")), t.noise(9, 4, 0.6, t.uvmap("p2m"))
    fox = t.ramp(t.math("ADD", t.math("ADD", t.math("MULTIPLY", n1, 0.55), t.math("MULTIPLY", n2, 0.45)), t.math("MULTIPLY", edge, 0.33)),
                 [(0.6, 0.0), (0.68, 1.0)])
    sil = t.new("ShaderNodeBsdfPrincipled")
    t.put(sil.inputs["Base Color"], t.mix(t.ramp(n2, [(0.3, 0.0), (0.8, 0.5)]), (0.8, 0.79, 0.75), (0.42, 0.36, 0.26)))
    t.put(sil.inputs["Metallic"], 1.0)
    t.put(sil.inputs["Roughness"], t.ramp(n2, [(0.3, 0.03), (0.9, 0.2)]))
    dk = t.new("ShaderNodeBsdfPrincipled")
    t.put(dk.inputs["Base Color"], t.mix(n1, (0.012, 0.009, 0.006), (0.07, 0.045, 0.025)))
    t.put(dk.inputs["Roughness"], 0.6)
    pa = t.new("ShaderNodeBsdfPrincipled")
    hs = t.new("ShaderNodeHueSaturation")
    t.put(hs.inputs["Value"], 0.6)
    t.put(hs.inputs["Saturation"], 0.9)
    t.link(col.outputs["Color"], hs.inputs["Color"])
    t.link(hs.outputs[0], pa.inputs["Base Color"])
    t.put(pa.inputs["Roughness"], 0.42)
    t.put(pa.inputs["Metallic"], 0.25)
    s2 = t.shmix(fox, sil.outputs[0], dk.outputs[0])
    t.link(t.shmix(t.ramp(msk.outputs["Color"], [(0.35, 0.0), (0.65, 1.0)]), pa.outputs[0], s2), t.out.inputs[0])
    return t.m


def m_globe(name, frost=0.34, glow=1.0, etched=False):
    """A gas globe: frosted glass of real thickness with a cut band, smoked brown towards the top, lit from inside by its flame."""
    t = NT(name)
    h = t.attr("p2g")
    soot = t.ramp(h, [(0.35, 0.0), (0.7, 0.5), (1.0, 1.0)])
    soot = t.math("MULTIPLY", soot, t.ramp(t.noise(18, 3), [(0.2, 0.55), (0.7, 1.0)]))
    t.set("Base Color", t.mix(soot, (0.9, 0.86, 0.78), (0.11, 0.05, 0.018)))
    t.set("Transmission Weight", 1.0)
    t.set("IOR", 1.5)
    cut = t.math("LESS_THAN", t.voro(75 if not etched else 45), 0.3)
    band = t.math("LESS_THAN", t.math("ABSOLUTE", t.math("SUBTRACT", h, 0.42)), 0.2 if etched else 0.1)
    line = t.math("LESS_THAN", t.math("ABSOLUTE", t.math("SUBTRACT", t.math("ABSOLUTE", t.math("SUBTRACT", h, 0.42)), 0.24 if etched else 0.14)), 0.012)
    clear = t.math("MAXIMUM", t.math("MULTIPLY", cut, band), line)
    t.set("Roughness", t.math("ADD", t.math("MULTIPLY", t.math("SUBTRACT", 1.0, clear), frost), t.math("MULTIPLY", soot, 0.3), clamp=True))
    t.set("Emission Color", (1.0, 0.6, 0.24))
    t.set("Emission Strength", t.math("MULTIPLY", t.math("MULTIPLY", t.ramp(h, [(0.0, 0.5), (0.3, 1.0), (0.7, 0.4), (1.0, 0.05)]), glow),
                                      t.math("SUBTRACT", 1.0, t.math("MULTIPLY", clear, 0.8))))
    try:
        t.m.cycles.emission_sampling = "NONE"
    except Exception:
        pass
    return t.m


def m_flame():
    t = NT("flame", principled=False)
    h = t.attr("p2g")
    lw = t.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    face = t.math("POWER", t.math("SUBTRACT", 1.0, lw.outputs["Facing"], clamp=True), 1.2)
    lp = t.new("ShaderNodeLightPath")
    a = t.math("MULTIPLY", t.math("MULTIPLY", face, t.ramp(h, [(0.0, 0.35), (0.12, 0.3), (0.3, 0.9), (0.85, 0.95), (1.0, 0.35)])),
               t.math("SUBTRACT", 1.0, lp.outputs["Is Shadow Ray"]))
    em = t.new("ShaderNodeEmission")
    t.put(em.inputs["Color"], t.ramp(h, [(0.0, (0.04, 0.12, 1.0)), (0.14, (0.1, 0.16, 0.8)), (0.3, (1.0, 0.55, 0.12)), (0.6, (1.0, 0.7, 0.26)),
                                         (1.0, (1.0, 0.45, 0.08))]))
    t.put(em.inputs["Strength"], t.ramp(h, [(0.0, 2.0), (0.14, 1.5), (0.32, 4.5), (0.7, 6.5), (1.0, 3.5)]))
    tr = t.new("ShaderNodeBsdfTransparent")
    t.link(t.shmix(a, tr.outputs[0], em.outputs[0]), t.out.inputs[0])
    try:
        t.m.cycles.emission_sampling = "NONE"
    except Exception:
        pass
    return t.m


def m_net(hem=False):
    """Net half-curtain: a fine open net of threads (thin, mostly see-through), tobacco yellow, dirtier towards the hem. hem: the closed cotton hem band."""
    t = NT("net_curtain_hem" if hem else "net_curtain", principled=False)
    s = t.sep(t.co())
    lump = t.ramp(t.noise(7, 3, 0.55), [(0.3, 0.78), (0.7, 1.18)])                               # the net is denser here and thinner there
    if hem:
        alpha = t.math("MULTIPLY", t.ramp(t.noise(1100, 2, 0.5), [(0.3, 0.8), (0.7, 1.0)]), 0.94)
    else:
        mesh = t.voro(430, t.co((1.0, 0.0, 1.0)), "DISTANCE_TO_EDGE")                              # cell edges of a fine net are the threads
        thread = t.ramp(mesh, [(0.035, 1.0), (0.1, 0.0)])
        alpha = t.math("MULTIPLY", t.math("ADD", t.math("MULTIPLY", thread, 0.72), 0.1), lump)     # threads 0.8, the holes between 0.1
    dirt = t.ramp(t.math("SUBTRACT", s[2], 1.0), [(0.03, 1.0), (0.4, 0.25)])
    c = t.mix(t.math("MULTIPLY", dirt, t.ramp(t.noise(9, 4), [(0.3, 0.3), (0.7, 1.0)])), (0.5, 0.4, 0.24), (0.1, 0.075, 0.04))
    df, tl, tr = t.new("ShaderNodeBsdfDiffuse"), t.new("ShaderNodeBsdfTranslucent"), t.new("ShaderNodeBsdfTransparent")
    t.put(df.inputs["Color"], c)
    t.put(tl.inputs["Color"], c)
    t.link(t.shmix(alpha, tr.outputs[0], t.shmix(0.4, df.outputs[0], tl.outputs[0])), t.out.inputs[0])
    return t.m


def make_materials():
    M = {}
    M["wood"] = m_wood("mahogany", (0.016, 0.006, 0.0035), (0.07, 0.022, 0.01))
    M["board"] = m_wood("window_board", (0.02, 0.008, 0.0045), (0.08, 0.03, 0.014), wear=1.0, rings=True, rough=0.36)
    M["door"] = m_wood("door_paint", (0.02, 0.028, 0.02), (0.045, 0.06, 0.04), bare=(0.26, 0.18, 0.1), door=True, rough=0.34, wear=0.9)
    M["outer"] = m_wood("outside_paint", (0.012, 0.016, 0.013), (0.03, 0.04, 0.03), bare=(0.12, 0.1, 0.08), rough=0.5, dirt=0.8)
    M["ebony"] = m_wood("ebonised", (0.006, 0.005, 0.005), (0.018, 0.014, 0.012), bare=(0.1, 0.06, 0.03), rough=0.24, wear=0.9, dirt=0.3)
    M["deal"] = m_wood("deal_back", (0.09, 0.06, 0.035), (0.2, 0.14, 0.08), rough=0.7, wear=0.2)
    M["putty"] = m_plain("putty", (0.2, 0.18, 0.14), 0.9, vary=40, bump=(120, 0.5, 0.001))
    M["stone"] = m_stone()
    M["brass"] = m_brass()
    M["brass_door"] = m_brass("brass_door", verd=0.1, tarnish=(0.11, 0.065, 0.025))
    M["gilt"] = m_gilt()
    M["lead"] = m_plain("lead_came", (0.1, 0.105, 0.11), 0.55, metallic=0.75, vary=30, bump=(200, 0.4, 0.0005))
    M["leather"] = m_plain("leather", (0.03, 0.02, 0.013), 0.75, vary=25)
    M["fly"] = m_plain("fly", (0.004, 0.004, 0.005), 0.4)
    M["pewter"] = m_plain("pewter", (0.3, 0.3, 0.31), 0.36, metallic=1.0, vary=14, bump=(60, 0.3, 0.0008))
    M["steatite"] = m_plain("burner_tip", (0.55, 0.5, 0.42), 0.7, vary=50)
    M["g_frost"] = m_glass("glass_etched", "frost")
    M["g_pub"] = m_glass("glass_public_bar", "letter", "glass_public_bar.png")
    M["g_sal"] = m_glass("glass_saloon_bar", "letter", "glass_saloon_bar.png")
    M["g_plain"] = m_glass("glass_plain_frosted", "plain")
    M["g_lead"] = m_glass("glass_leaded", "lead", wet=False)
    M["g_door"] = m_glass("glass_door", "frost", bands=(0.02, 0.034, 0.044, 0.049))
    M["g_snob"] = m_glass("glass_snob", "frost", bands=(0.012, 0.02, 0.026, 0.029), wet=False)
    M["plate"] = m_plate()
    M["globe"] = m_globe("globe_frosted")
    M["tulip"] = m_globe("shade_etched", frost=0.2, glow=0.6, etched=True)
    M["opal"] = m_globe("globe_opal_replacement", frost=0.75, glow=1.8)
    M["flame"] = m_flame()
    M["net"] = m_net()
    M["net_hem"] = m_net(hem=True)
    return M


# ---------------------------------------------------------------------------------------------------------- shared mouldings
ARCH_PROF = [(0.000, 0.0), (0.000, -0.012), (0.004, -0.017), (0.010, -0.017), (0.014, -0.012), (0.020, -0.011), (0.052, -0.013),
             (0.074, -0.020), (0.094, -0.031), (0.110, -0.034), (0.124, -0.032), (0.136, -0.024), (0.140, -0.012), (0.140, 0.0)]
BEAD = [(0.0, -0.042), (0.004, -0.042), (0.010, -0.036), (0.015, -0.024), (0.017, -0.004), (0.0, -0.004)]     # sash ovolo, v from the glass plane
PUTTY = [(0.0, 0.003), (0.013, 0.003), (0.004, 0.012), (0.0, 0.017)]


def architrave(g, hw, zb, z1, plinth=False):
    """Moulded architrave with corner blocks round an opening of half width hw: jambs from zb up, head at z1."""
    top = z1 - 0.004
    zj = zb + (0.30 if plinth else 0.0)
    for s in (-1, 1):
        g.retone()
        g.ext(ARCH_PROF, lambda u, v, s=s: (s * (hw + u), v, zj), lambda u, v, s=s: (s * (hw + u), v, top))
        g.retone()
        x0, x1 = sorted((s * (hw - 0.004), s * (hw + 0.15)))
        g.box(x0, x1, -0.036, 0.0, top, z1 + 0.15)
        Mr = T(s * (hw + 0.073), -0.036, z1 + 0.073) @ R(pi / 2, "X")
        g.lathe([(0.058, -0.002), (0.058, 0.004), (0.05, 0.008), (0.043, 0.004), (0.035, 0.004), (0.029, 0.009), (0.017, 0.009), (0.012, 0.005),
                 (0.0, 0.007)], 24, 0, Mr)
        if plinth:
            g.retone()
            g.box(x0, x1, -0.042, 0.0, zb, zj)
    g.retone()
    g.ext(ARCH_PROF, lambda u, v: (-hw + 0.004, v, z1 + u), lambda u, v: (hw - 0.004, v, z1 + u))


def quarries(xa, xb, za, zb, rnd, b=0.062):
    """The pieces of one leaded light: a coloured border and a field of diamonds. [(polygon, tone)]."""
    out = []
    ia, ib, ja, jb = xa + b, xb - b, za + b, zb - b
    for (x0, x1) in ((xa, ia), (ib, xb)):
        for (z0, z1) in ((za, ja), (jb, zb)):
            out.append(([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], 0.3))
    cols = (0.1, 0.47, 0.1, 0.62)
    n = max(2, round((ib - ia) / 0.115))
    for k in range(n):
        x0, x1 = ia + (ib - ia) * k / n, ia + (ib - ia) * (k + 1) / n
        for (z0, z1) in ((za, ja), (jb, zb)):
            out.append(([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], cols[k % 4]))
    m = max(2, round((jb - ja) / 0.115))
    for k in range(m):
        z0, z1 = ja + (jb - ja) * k / m, ja + (jb - ja) * (k + 1) / m
        for (x0, x1) in ((xa, ia), (ib, xb)):
            out.append(([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], cols[(k + 1) % 4]))
    dx, dz = 0.072, 0.108
    cx, cz = (ia + ib) / 2, (ja + jb) / 2
    ni, nj = int((ib - ia) / dx) + 2, int((jb - ja) / dz) + 2
    for i in range(-ni, ni + 1):
        for j in range(-nj, nj + 1):
            if (i + j) % 2:
                continue
            x, z = cx + i * dx, cz + j * dz
            p = _clip_rect([(x + dx, z), (x, z + dz), (x - dx, z), (x, z - dz)], ia, ib, ja, jb)
            if len(p) >= 3 and _area(p) > 1.5e-4:
                tone = 0.72 + 0.27 * rnd.random()
                if i == 0 and j == 0:
                    tone = 0.3                                # a ruby lozenge at the centre
                out.append((p, tone))
    return out


def leaded(gg, gl, xa, xb, za, zb, y, rnd, mat=0):
    """One leaded light: every quarry its own tilted piece of glass in a ring of lead came."""
    for poly, tone in quarries(xa, xb, za, zb, rnd):
        ins = _inset(poly, 0.0036)
        if ins is None:
            continue
        cx, cz = sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)
        r = math.sqrt(abs(_area(poly))) / 2
        gg.tone = tone
        g2 = _inset(poly, 0.002) or ins
        gg.pane(g2, y, 0.003, mat, rect=(cx - r, cx + r, cz - r, cz + r), tilt=(rnd.uniform(-0.012, 0.012), rnd.uniform(-0.012, 0.012)))
        gl.retone()
        dy = 0.0042 + rnd.uniform(-0.0004, 0.0006)
        gl.loft([[(p[0], y - dy, p[1]), (q[0], y - dy, q[1]), (q[0], y + dy, q[1]), (p[0], y + dy, p[1])] for p, q in zip(poly, ins)], 0, loop=True)


# ------------------------------------------------------------------------------------------------------------------- windows
def window(col, M, k, wall, a0, a1, z0, z1, art, plain=False, crack=None, curtain=None, pot=False):
    S = _S
    rnd = random.Random(1000 + k * 17)
    hw = (a1 - a0) / 2
    Mw = wall_M(wall, (a0 + a1) / 2)
    name = f"Window{k}"
    FR, RG, MW = 0.055, S.ROUGH - 0.002, 0.07
    yf0, yf1, GY = 0.07, 0.17, S.GLASS_OUT
    zs, zt0, zt1, zh = z0 + 0.075, z0 + 1.31, z0 + 1.39, z1 - FR
    n = 2 if hw * 2 < 2.0 else 3
    lw = (2 * hw - 2 * FR - (n - 1) * MW) / n
    lights = [(-hw + FR + i * (lw + MW), -hw + FR + i * (lw + MW) + lw) for i in range(n)]
    li = 0 if n == 2 else 1                                       # the light with the lettered panel

    g = G(k * 7 + 1)
    for s in (-1, 1):
        g.retone()
        x0, x1 = sorted((s * hw, s * (hw + RG)))
        g.box(x0, x1, 0.0, 0.19, z0 - RG, z1 + RG)                # reveal lining
        g.retone()
        x0, x1 = sorted((s * (hw - FR), s * hw))
        g.box(x0, x1, yf0, yf1, zs, z1)                           # frame jamb
        g.retone()
        x0, x1 = sorted((s * hw, s * (hw + RG)))
        g.box(x0, x1, 0.19, S.WALL_T, z0 - RG, z1 + RG, 2)        # outside lining
    g.retone()
    g.box(-hw, hw, 0.0, 0.19, z1, z1 + RG)
    g.box(-hw, hw, 0.19, S.WALL_T, z1, z1 + RG, 2)
    g.retone()
    g.box(-hw, hw, 0.0, 0.19, z0 - RG, 0.96)
    g.retone()
    g.box(-hw, hw, yf0, 0.19, 0.96, zs)                           # sill member
    g.retone()
    g.box(-hw + FR, hw - FR, yf0, yf1, zh, z1)                    # head
    g.retone()
    g.box(-hw + FR, hw - FR, yf0 - 0.004, yf1, zt0, zt1)          # transom, with a moulded shelf on the room side
    tp = [(yf0 - 0.004, zt0 + 0.008), (yf0 - 0.018, zt0 + 0.016), (yf0 - 0.026, zt0 + 0.04), (yf0 - 0.03, zt1 - 0.014), (yf0 - 0.024, zt1 - 0.004),
          (yf0 - 0.004, zt1 - 0.004)]
    g.ext(tp, lambda u, v: (-hw + FR, u, v), lambda u, v: (hw - FR, u, v))
    roll = [(0.015 * cos(pi * i / 6), yf0 + 0.006 - 0.013 * sin(pi * i / 6)) for i in range(7)]
    for i in range(n - 1):
        xm = lights[i][1] + MW / 2
        for (za, zb) in ((zs, zt0), (zt1, zh)):
            g.retone()
            g.box(xm - MW / 2, xm + MW / 2, yf0 + 0.005, yf1 - 0.005, za, zb)
            g.ext(roll, lambda u, v, xm=xm, za=za: (xm + u, v, za), lambda u, v, xm=xm, zb=zb: (xm + u, v, zb))
    panes = []                                                    # (xa, xb, za, zb, kind)
    for i, (xa, xb) in enumerate(lights):
        if i == li:
            panes.append((xa, xb, zs, zt0, "plain" if plain else "letter"))
        else:
            zb = z0 + 0.47 + rnd.uniform(-0.01, 0.01)
            g.retone()
            g.box(xa, xb, yf0 + 0.015, yf1 - 0.015, zb - 0.014, zb + 0.014)       # glazing bar
            panes.append((xa, xb, zs, zb - 0.014, "frost"))
            panes.append((xa, xb, zb + 0.014, zt0, "frost"))
    tops = [(xa, xb, zt1, zh) for (xa, xb) in lights]
    for (xa, xb, za, zb, *_) in panes + tops:
        g.frame(xa, xb, za, zb, BEAD, 0, GY, -1.0)
        g.frame(xa, xb, za, zb, PUTTY, 1, GY, -1.0)
    g.tone = 0.5                                                  # stone sill outside, weathered to a slope
    sp = [(0.19, 0.943), (S.WALL_T, 0.943), (S.WALL_T, 0.9), (S.WALL_T + 0.07, 0.9), (S.WALL_T + 0.07, 0.95), (0.19, 0.997)]
    g.ext(sp, lambda u, v: (-hw - RG, u, v), lambda u, v: (hw + RG, u, v), 3)
    put(col, name + "_Frame", g, [M["wood"], M["putty"], M["outer"], M["stone"]], Mw, 0.002)

    ga = G(k * 7 + 2)                                             # architrave, window board and what lies on it
    architrave(ga, hw, 1.02, z1)
    ga.retone()
    nose = [(0.0, 0.96), (0.0, 1.02), (-0.06, 1.02), (-0.071, 1.017), (-0.078, 1.009), (-0.08, 0.998), (-0.079, 0.984), (-0.073, 0.971),
            (-0.062, 0.962), (-0.045, 0.96)]
    ga.ext(nose, lambda u, v: (-hw - 0.17, u, v), lambda u, v: (hw + 0.17, u, v), 1)
    ga.box(-hw, hw, 0.0, 0.07, 0.96, 1.02, 1)
    for _ in range(rnd.randint(3, 7)):                            # dead flies
        fx, fy, fa = rnd.uniform(-hw + 0.05, hw - 0.05), rnd.uniform(-0.05, 0.06), rnd.uniform(0, TAU)
        Mf = T(fx, fy, 1.0212) @ R(fa) @ R(rnd.choice((0.0, 0.0, pi)), "X")
        ga.ball((0, 0, 0), 0.0022, 6, 4, 2, Mf, (1.6, 0.9, 0.7))
        ga.ball((0.0035, 0, 0.0002), 0.0012, 6, 3, 2, Mf)
    if pot:
        pewter_pot(ga, T(rnd.uniform(-hw + 0.2, hw - 0.2), 0.012, 1.02) @ R(rnd.uniform(0, TAU)), 3, rnd)
    put(col, name + "_Architrave", ga, [M["wood"], M["board"], M["fly"], M["pewter"]], Mw, 0.002)

    gg, gl = G(k * 7 + 3, uv=True), G(k * 7 + 4)
    kinds = {"frost": 0, "letter": 1, "plain": 2}
    for pi_, (xa, xb, za, zb, kind) in enumerate(panes):
        e = 0.006
        rect = (xa - e, xb + e, za - e, zb + e)
        artr = None
        if kind == "letter":
            aw = min(0.62, (xb - xa) - 0.1)
            ah = min(2 * aw, (zb - za) - 0.08)
            aw = ah / 2
            cx, cz = (xa + xb) / 2, (za + zb) / 2
            artr = (cx - aw / 2, cx + aw / 2, cz - ah / 2, cz + ah / 2)
        tl = (rnd.uniform(-0.004, 0.004), rnd.uniform(-0.004, 0.004))
        if crack == pi_:                                          # cracked corner to corner: two pieces that no longer lie in one plane
            x0, x1, y0, y1 = rect
            A, B = (x0, y0 + 0.07 * (y1 - y0)), (x1, y1 - 0.1 * (y1 - y0))
            K1, K2 = (x0 + 0.38 * (x1 - x0), y0 + 0.45 * (y1 - y0)), (x0 + 0.62 * (x1 - x0), y0 + 0.5 * (y1 - y0))
            gg.pane([(x0, y0), (x1, y0), B, K2, K1, A], GY, 0.004, kinds[kind], rect, artr, tl)
            gg.pane([A, K1, K2, B, (x1, y1), (x0, y1)], GY, 0.004, kinds[kind], rect, artr, (tl[0] + 0.007, tl[1] - 0.006))
        else:
            gg.pane([(rect[0], rect[2]), (rect[1], rect[2]), (rect[1], rect[3]), (rect[0], rect[3])], GY, 0.004, kinds[kind], rect, artr, tl,
                    flip=not LETTER_READS_INSIDE)
    for (xa, xb, za, zb) in tops:
        leaded(gg, gl, xa - 0.004, xb + 0.004, za - 0.004, zb + 0.004, GY, rnd, 3)
    put(col, name + "_Glass", gg, [M["g_frost"], M["g_pub"] if art == "pub" else M["g_sal"], M["g_plain"], M["g_lead"]], Mw, 0.0005)
    put(col, name + "_Lead", gl, [M["lead"]], Mw, 0.0008)

    if curtain:                                                   # brass rail on brackets and a net half-curtain on rings
        gb, gc = G(k * 7 + 5), G(k * 7 + 6)
        ry, rz = 0.034, z0 + 0.90
        gb.retone()
        gb.sweep([(-hw + (2 * hw) * i / 12, ry, rz - 0.003 * sin(pi * i / 12)) for i in range(13)], circ(0.0055, 8))
        for s in (-1, 1):
            gb.lathe([(0.0, 0.0), (0.017, 0.0), (0.017, 0.003), (0.012, 0.006), (0.009, 0.012), (0.0, 0.012)], 12, 0, T(s * hw, ry, rz) @ R(-s * pi / 2, "Y"))
        for i in range(n - 1):
            xm = lights[i][1] + MW / 2
            gb.sweep([(xm, yf0 + 0.006, rz + 0.012), (xm, ry + 0.012, rz + 0.012), (xm, ry, rz + 0.004), (xm, ry, rz - 0.008)], circ(0.003, 6))
        for (i, frac, side) in curtain:
            xa, xb = lights[i]
            wd = (xb - xa) * frac
            x0 = xa + 0.01 if side < 0 else xb - 0.01 - wd
            nf = max(4, round((xb - xa) * 0.9 / 0.06))            # the same cloth however far it is drawn: more gathered when pushed aside
            # soft net, not stiff strips: the rings sit at uneven spacings, each gap between two rings falls into its own fold of its own
            # depth (front or back, mostly alternating), the head sags between rings, the hem rides up where a fold gathers it, and a few
            # small tears are left as holes in the net
            cr = random.Random(7000 + k * 31 + i)                 # its own stream: the window's shared one must not move
            ru = [f / nf for f in range(nf + 1)]
            for f in range(1, nf):
                ru[f] += cr.uniform(-0.3, 0.3) / nf
            fold_a, fold_s, sag_k, sg = [], [], [], 1
            for f in range(nf):
                fold_a.append(cr.uniform(0.008, 0.036) * min(1.0, 0.03 / (wd / nf) + 0.45))
                sg = -sg if cr.random() < 0.8 else sg
                fold_s.append(sg)
                sag_k.append(cr.uniform(0.5, 1.5))
            nu, nv = nf * 10, 64
            hem = z0 + 0.045
            hemh = 0.024                                          # the closed hem band
            row_hem = int(round(nv * (1.0 - hemh / (rz - 0.014 - hem))))
            rows = []
            for iv in range(nv + 1):
                v = iv / nv
                row = []
                for iu in range(nu + 1):
                    u = iu / nu
                    uu = min(1.0, max(0.0, u + 0.012 * v * noise.noise(Vector((u * 3.0 + k, 4.0, k * 1.7)))))     # the fold lines wander a little as they hang
                    f = min(nf - 1, max(0, next(q for q in range(nf) if uu <= ru[q + 1] or q == nf - 1)))
                    sx = (uu - ru[f]) / (ru[f + 1] - ru[f])
                    sx = min(1.0, max(0.0, sx))
                    shape = sin(pi * sx) ** 0.85
                    fv = fold_s[f] * fold_a[f] * shape * (0.4 + 0.9 * v ** 1.1)
                    nz = noise.noise(Vector((u * 9 + k, v * 2.2, k * 3.1)))
                    rip = 0.0045 * noise.noise(Vector((u * 31, v * 4.0, k + 4.0))) * (0.3 + v)
                    sag = 0.016 * sag_k[f] * sin(pi * sx) ** 0.9
                    top = rz - 0.014 - 0.002 * (1 - shape) - sag * (1.0 - v) ** 3
                    bot = hem + 0.026 * noise.noise(Vector((u * 3.0, 0.0, k * 5.0))) + 0.012 * abs(fv) / 0.036 + 0.004 * noise.noise(Vector((u * 14.0, 1.0, k)))
                    row.append((x0 + wd * u + 0.006 * nz * v, ry + fv + rip + 0.006 * v * noise.noise(Vector((u * 2.5, v, k + 9.0))), top + (bot - top) * v))
                rows.append(row)
            tears = set()
            for tn in range(3):
                tr_, tc_ = cr.randint(int(nv * 0.3), int(nv * 0.8)), cr.randint(int(nu * 0.12), int(nu * 0.88))
                for st in range(cr.randint(2, 4)):
                    tears.add((tr_ + st, tc_ + (1 if cr.random() < 0.25 else 0)))
            tears.add((row_hem - 1, cr.randint(int(nu * 0.2), int(nu * 0.8))))               # one gnawed into the hem
            gc.grid(rows, mat=0, skip=tears, mat2=1, row2=row_hem)
            for f in range(nf + 1):
                gb.retone()
                xr = x0 + wd * f / nf
                gb.torus(T(xr, ry, rz - 0.006) @ R(pi / 2, "Y") @ R(rnd.uniform(-0.3, 0.3), "X"), 0.0105, 0.0012, 14, 6)
        put(col, name + "_Rail", gb, [M["brass"]], Mw, 0.0, 50)
        put(col, name + "_Curtain", gc, [M["net"], M["net_hem"]], Mw, 0.0, 60, solid=0.0009)


def pewter_pot(g, Mp, mat, rnd):
    h, r = 0.115 + rnd.uniform(-0.01, 0.01), 0.04
    prof = [(r * 1.08, 0.0), (r * 1.1, 0.006), (r * 1.0, 0.012), (r * 0.94, h * 0.5), (r * 0.98, h - 0.006), (r * 1.03, h), (r * 0.99, h),
            (r * 0.9, h * 0.5), (r * 0.9, 0.01), (0.0, 0.01)]
    dent = (rnd.uniform(0, TAU), rnd.uniform(0.03, 0.08))

    def f(p, a):
        dd = math.hypot((a - dent[0] + pi) % TAU - pi, (p.z - dent[1]) * 12)
        k = 1 - 0.07 * math.exp(-dd * dd * 6)
        return Vector((p.x * k, p.y * k, p.z))
    g.lathe([(0.0, 0.0)] + prof, 24, mat, Mp, f)
    g.sweep(spline([(r * 0.97, 0, h * 0.86), (r * 1.5, 0, h * 0.9), (r * 1.75, 0, h * 0.62), (r * 1.5, 0, h * 0.3), (r * 0.97, 0, h * 0.24)], 5),
            [(-0.006, -0.0025), (0.006, -0.0025), (0.006, 0.0025), (-0.006, 0.0025)], up=(0, 1, 0), mat=mat, M=Mp)


# ---------------------------------------------------------------------------------------------------------------------- door
def door(col, M):
    S = _S
    a0, a1, z0, z1 = S.DOOR
    rnd = random.Random(77)
    hw = (a1 - a0) / 2
    Mw = wall_M("S", (a0 + a1) / 2)
    RG, PW = S.ROUGH - 0.002, 0.055
    xi = hw - PW                                                  # inner face of the posts
    zt0, zt1, zh = 2.05, 2.11, z1 - PW
    g = G(701)
    for s in (-1, 1):
        g.retone()
        x0, x1 = sorted((s * xi, s * (hw + RG)))
        g.box(x0, x1, 0.0, 0.14, 0.0, z1 + RG)
        g.retone()
        x0, x1 = sorted((s * hw, s * (hw + RG)))
        g.box(x0, x1, 0.14, S.WALL_T, 0.0, z1 + RG, 2)
    g.retone()
    g.box(-xi, xi, 0.0, 0.14, zh, z1 + RG)
    g.box(-hw, hw, 0.14, S.WALL_T, z1, z1 + RG, 2)
    g.retone()
    g.box(-xi, xi, 0.02, 0.13, zt0, zt1)                          # transom under the fanlight
    tp = [(0.02, zt0 + 0.006), (0.006, zt0 + 0.014), (0.0, zt0 + 0.034), (-0.002, zt1 - 0.012), (0.004, zt1 - 0.003), (0.02, zt1 - 0.003)]
    g.ext(tp, lambda u, v: (-xi, u, v), lambda u, v: (xi, u, v))
    fan = []
    bars = (-xi, -0.18, 0.18, xi)
    for i in range(3):
        xa, xb = bars[i] + (0.011 if i else 0), bars[i + 1] - (0.011 if i < 2 else 0)
        fan.append((xa, xb, zt1, zh))
        g.frame(xa, xb, zt1, zh, BEAD, 0, 0.075, -1.0)
        g.frame(xa, xb, zt1, zh, PUTTY, 1, 0.075, -1.0)
    for x in (-0.18, 0.18):
        g.retone()
        g.box(x - 0.011, x + 0.011, 0.04, 0.11, zt1, zh)
    # threshold: a stone slab worn hollow where everyone treads, a brass nosing on the room edge
    g.tone = 0.5
    rings = []
    for i in range(15):
        x = -hw - RG + (2 * hw + 2 * RG) * i / 14
        dip = 0.007 * math.exp(-(x / 0.3) ** 2)
        rings.append([(x, -0.004, -0.03), (x, S.WALL_T + 0.08, -0.03), (x, S.WALL_T + 0.08, 0.008 - dip * 0.4), (x, 0.17, 0.016 - dip),
                      (x, -0.004, 0.014 - dip * 0.8)])
    g.loft(rings, 3, cap=(True, True))
    put(col, "Door_Frame", g, [M["wood"], M["putty"], M["outer"], M["stone"]], Mw, 0.002)

    ga = G(702)
    architrave(ga, hw, 0.0, z1, plinth=True)
    put(col, "Door_Architrave", ga, [M["wood"]], Mw, 0.002)

    gg = G(703, uv=True)
    for (xa, xb, za, zb) in fan:
        e = 0.006
        gg.pane([(xa - e, za - e), (xb + e, za - e), (xb + e, zb + e), (xa - e, zb + e)], 0.075, 0.004, 0, tilt=(rnd.uniform(-0.004, 0.004), rnd.uniform(-0.004, 0.004)))
    put(col, "Door_Fanlight", gg, [M["g_door"]], Mw, 0.0005)

    gb = G(704)                                                   # brass nosing strip and its screws
    gb.tone = 0.97
    nz = [(-0.022, 0.0), (-0.022, 0.006), (-0.016, 0.014), (-0.006, 0.0165), (0.012, 0.0165), (0.012, 0.0)]
    gb.ext(nz, lambda u, v: (-hw - 0.02, u, v), lambda u, v: (hw + 0.02, u, v))
    for i in range(7):
        gb.retone(0.3, 1.0)
        gb.lathe([(0.0045, 0.0), (0.004, 0.0012), (0.0, 0.0016)], 8, 0, T(-hw + 0.1 + i * (2 * hw - 0.2) / 6, 0.002, 0.0165))
    put(col, "Door_Threshold_Brass", gb, [M["brass_door"]], Mw, 0.0008)

    LW, TH = xi - 0.0035, 0.044
    zb0, zb1 = 0.024, zt0 - 0.004
    for li, (s, ang) in enumerate(((1, math.radians(-0.8)), (-1, math.radians(9.0)))):
        Ml = Mw @ T(-s * xi + s * 0.0015, 0.078, 0.0) @ R(ang) @ Matrix.Diagonal((s, 1, 1, 1))
        leaf(col, M, f"Door_Leaf{li}", Ml, LW, TH, zb0, zb1, li, random.Random(90 + li))


def leaf(col, M, name, Ml, LW, TH, zb0, zb1, li, rnd):
    """One narrow half-glazed swing door. Local: x from the hinge edge, y through the door (room side negative), z up."""
    h = TH / 2
    ST, BR, LR0, LR1, TR = 0.092, 0.24, 0.93, 1.075, zb1 - 0.105
    g = G(710 + li)
    for (x0, x1) in ((0.0, ST), (LW - ST, LW)):
        g.retone()
        g.box(x0, x1, -h, h, zb0, zb1)
    for (za, zb) in ((zb0, BR), (LR0, LR1), (TR, zb1)):
        g.retone()
        g.box(ST, LW - ST, -h, h, za, zb)
    px0, px1 = ST, LW - ST
    g.retone()                                                    # raised and fielded lower panel
    fi = 0.05
    def rect(x0, x1, za, zb, y):
        return [(x0, y, za), (x1, y, za), (x1, y, zb), (x0, y, zb)]
    g.loft([rect(px0 + fi, px1 - fi, BR + fi, LR0 - fi, -0.015), rect(px0 - 0.004, px1 + 0.004, BR - 0.004, LR0 + 0.004, -0.006),
            rect(px0 - 0.004, px1 + 0.004, BR - 0.004, LR0 + 0.004, 0.006), rect(px0 + fi, px1 - fi, BR + fi, LR0 - fi, 0.015)], cap=(True, True))
    for sg in (-1, 1):                                            # bolection mouldings standing proud of the framing, both faces
        yf = sg * h
        bol = [(-0.014, yf), (-0.012, yf + sg * 0.006), (-0.004, yf + sg * 0.012), (0.006, yf + sg * 0.011), (0.014, yf + sg * 0.004),
               (0.02, yf - sg * 0.004), (0.022, yf - sg * 0.012), (0.0, yf - sg * 0.012)]
        g.frame(px0, px1, BR, LR0, bol, 0, 0.0, -1.0)
        gb_ = [(0.0, yf), (0.0, yf + sg * 0.004), (0.006, yf + sg * 0.004), (0.012, yf - sg * 0.004), (0.015, yf - sg * 0.018), (0.0, yf - sg * 0.018)]
        g.frame(px0, px1, LR1, TR, gb_, 0, 0.0, -1.0)             # glazing beads of the upper light
    g.tone = 0.3
    g.box(0.004, LW - 0.004, -h - 0.004, -h, 0.012, 0.05, 1)      # leather draught strip
    put(col, name + "_Wood", g, [M["door"], M["leather"]], Ml, 0.002)

    gg = G(720 + li, uv=True)
    e = 0.007
    gg.pane([(px0 - e, LR1 - e), (px1 + e, LR1 - e), (px1 + e, TR + e), (px0 - e, TR + e)], 0.0, 0.005, 0,
            tilt=(rnd.uniform(-0.003, 0.003), rnd.uniform(-0.003, 0.003)))
    put(col, name + "_Glass", gg, [M["g_door"]], Ml, 0.0005)

    b = G(730 + li)
    for sg in (-1, 1):
        y = sg * h
        b.retone(0.0, 0.5)                                        # kick plate, dented, and its screws
        kp = []
        for i in range(13):
            x = 0.02 + (LW - 0.04) * i / 12
            fr_ = []
            for j in range(7):
                z = zb0 + 0.008 + (BR - zb0 - 0.02) * j / 6
                dz = 0.0016 * noise.noise(Vector((x * 9, z * 9, li * 3 + sg))) + 0.0022
                fr_.append((x, y + sg * dz, z))
            kp.append(fr_ + [(x, y, fr_[-1][2]), (x, y, fr_[0][2])])
        b.loft(kp, cap=(True, True))
        for (sx, sz) in ((0.035, zb0 + 0.02), (LW - 0.035, zb0 + 0.02), (0.035, BR - 0.024), (LW - 0.035, BR - 0.024), (LW / 2, zb0 + 0.02), (LW / 2, BR - 0.024)):
            b.lathe([(0.004, 0.0), (0.0035, 0.0012), (0.0, 0.0016)], 8, 0, T(sx, y + sg * 0.0028, sz) @ R(-sg * pi / 2, "X"))
        b.tone = 0.96                                             # finger plate, rubbed to the base metal
        x0, x1 = LW - 0.08, LW - 0.014
        b.box(x0, x1, min(y, y + sg * 0.002), max(y, y + sg * 0.002), 1.1, 1.44)
        for (sx, sz) in ((x0 + 0.01, 1.11), (x1 - 0.01, 1.11), (x0 + 0.01, 1.43), (x1 - 0.01, 1.43)):
            b.lathe([(0.0035, 0.0), (0.003, 0.001), (0.0, 0.0014)], 8, 0, T(sx, y + sg * 0.002, sz) @ R(-sg * pi / 2, "X"))
    b.tone = 0.98                                                 # pull handle on the room side
    xh = LW - 0.047
    b.sweep(spline([(xh, -h - 0.002, 1.16), (xh, -h - 0.03, 1.165), (xh, -h - 0.055, 1.2), (xh, -h - 0.058, 1.27), (xh, -h - 0.055, 1.34),
                    (xh, -h - 0.03, 1.375), (xh, -h - 0.002, 1.38)], 5), circ(0.008, 10))
    for zz in (1.16, 1.38):
        b.lathe([(0.02, 0.0), (0.02, 0.003), (0.014, 0.007), (0.011, 0.012), (0.0, 0.012)], 16, 0, T(xh, -h - 0.002, zz) @ R(pi / 2, "X"))
    if li == 0:                                                   # letter flap in the lock rail
        b.retone(0.3, 0.8)
        for sg in (-1, 1):
            y = sg * h
            b.box(0.16, 0.38, min(y, y + sg * 0.003), max(y, y + sg * 0.003), 0.965, 1.04)
            b.box(0.172, 0.368, min(y + sg * 0.003, y + sg * 0.0055), max(y + sg * 0.003, y + sg * 0.0055), 0.978, 1.027)
            b.sweep([(0.18, y + sg * 0.004, 1.03), (0.36, y + sg * 0.004, 1.03)], circ(0.003, 8))
    for hz in (0.26, 1.0, 1.82):                                  # butt hinges: knuckles on the room side
        b.retone(0.0, 0.6)
        prof = []
        for q in range(5):
            zq = -0.045 + q * 0.018
            prof += [(0.0045, zq), (0.0068, zq + 0.0008), (0.0068, zq + 0.0164), (0.0045, zq + 0.0172)]
        b.lathe([(0.0, -0.047), (0.006, -0.047)] + prof + [(0.006, 0.045), (0.0, 0.045)], 10, 0, T(-0.001, -h - 0.004, hz))
        b.box(0.0, 0.03, -h - 0.0015, -h, hz - 0.045, hz + 0.045)
    put(col, name + "_Brass", b, [M["brass_door"]], Ml, 0.0007)


# -------------------------------------------------------------------------------------------------------------- snob screens
def snob(col, M):
    S = _S
    sn = S.SNOB_SCREEN
    x0, x1 = sn["x0"], sn["x1"]
    L = x1 - x0
    Ms = T((x0 + x1) / 2, sn["y"], sn["z0"])
    rnd = random.Random(55)
    nb = 6
    bay = (L - 0.02) / nb
    xs = [-L / 2 + 0.01 + bay * i for i in range(nb + 1)]
    g, b, gg = G(801), G(802), G(803, uv=True)
    zr0, zr1, zt0, zt1 = 0.022, 0.05, 0.50, 0.524
    g.retone()
    g.box(-L / 2, L / 2, -0.017, 0.017, zr0, zr1)
    g.retone()
    g.box(-L / 2, L / 2, -0.015, 0.015, zt0, zt1)
    cap = [(-0.02, zt1), (0.02, zt1), (0.022, zt1 + 0.004), (0.018, zt1 + 0.009), (0.008, zt1 + 0.012), (-0.008, zt1 + 0.012), (-0.018, zt1 + 0.009),
           (-0.022, zt1 + 0.004)]
    g.ext(cap, lambda u, v: (-L / 2 - 0.004, u, v), lambda u, v: (L / 2 + 0.004, u, v))
    post = [(0.0, zr1), (0.013, zr1), (0.013, zr1 + 0.012), (0.009, zr1 + 0.02), (0.0075, zr1 + 0.05), (0.0105, zr1 + 0.06), (0.0075, zr1 + 0.07),
            (0.0065, 0.27), (0.0095, 0.28), (0.0065, 0.29), (0.0075, zt0 - 0.05), (0.0105, zt0 - 0.04), (0.0075, zt0 - 0.03), (0.012, zt0 - 0.012),
            (0.012, zt0), (0.0, zt0)]
    fin = [(0.0, zt1 + 0.011), (0.009, zt1 + 0.012), (0.006, zt1 + 0.02), (0.012, zt1 + 0.034), (0.013, zt1 + 0.045), (0.008, zt1 + 0.058),
           (0.003, zt1 + 0.064), (0.004, zt1 + 0.07), (0.0, zt1 + 0.074)]
    for i, x in enumerate(xs):
        g.retone()
        g.lathe(post, 14, 0, T(x, 0, 0))
        g.lathe(fin, 12, 0, T(x, 0, 0) @ R(rnd.uniform(-0.03, 0.03), "X"))
    for i in range(nb):                                           # a low scalloped cresting between the finials
        g.retone()
        xa, xb = xs[i] + 0.012, xs[i + 1] - 0.012
        g.sweep([(xa + (xb - xa) * q / 10, 0.0, zt1 + 0.012 + 0.03 * sin(pi * q / 10)) for q in range(11)],
                [(-0.004, -0.005), (0.004, -0.005), (0.004, 0.005), (-0.004, 0.005)], up=(0, 1, 0))
    for x in (xs[0] + 0.05, xs[2], xs[4], xs[-1] - 0.05):         # small brass feet
        b.retone()
        b.lathe([(0.0, 0.0), (0.012, 0.0), (0.015, 0.006), (0.013, 0.013), (0.008, 0.017), (0.012, zr0), (0.0, zr0)], 14, 0, T(x, 0, 0))
    angs = [14, -38, 66, -9, 41, -72]
    pw, pz0, pz1, st = bay - 0.05, zr1 + 0.036, zt0 - 0.036, 0.017
    for i in range(nb):
        xc = (xs[i] + xs[i + 1]) / 2
        Mp = T(xc, 0, 0) @ R(math.radians(angs[i] + rnd.uniform(-4, 4)))
        g.M = b.M = gg.M = Mp
        g.retone()
        fr = [(0.0, -0.007), (0.0, 0.007), (-st + 0.004, 0.007), (-st, 0.003), (-st, -0.003), (-st + 0.004, -0.007)]
        g.frame(-pw / 2 + st, pw / 2 - st, pz0 + st, pz1 - st, fr, 0, 0.0, -1.0, retone=False)
        b.retone(0.5, 1.0)
        for (za, zb) in ((zr1, pz0), (pz1, zt0)):
            b.sweep([(0, 0, za), (0, 0, zb)], circ(0.0035, 8))
            b.lathe([(0.0, 0.0), (0.008, 0.0), (0.008, 0.003), (0.0, 0.004)], 10, 0, T(0, 0, zb - 0.004 if za == zr1 else za))
        b.lathe([(0.0, 0.0), (0.003, 0.0), (0.003, 0.008), (0.007, 0.011), (0.007, 0.016), (0.0, 0.018)], 10, 0,
                T(pw / 2 - st / 2, -0.007, (pz0 + pz1) / 2) @ R(pi / 2, "X"))
        if i != 3:                                                # one screen has lost its glass
            e = 0.004
            gg.pane([(-pw / 2 + st - e, pz0 + st - e), (pw / 2 - st + e, pz0 + st - e), (pw / 2 - st + e, pz1 - st + e), (-pw / 2 + st - e, pz1 - st + e)],
                    0.0, 0.003, 0, tilt=(rnd.uniform(-0.004, 0.004), 0.0))
    g.M = b.M = gg.M = None
    put(col, "Snob_Frame", g, [M["wood"]], Ms, 0.0012)
    put(col, "Snob_Brass", b, [M["brass"]], Ms, 0.0006)
    put(col, "Snob_Glass", gg, [M["g_snob"]], Ms, 0.0004)


# ------------------------------------------------------------------------------------------------------------------- mirrors
GILT_PROF = [(-0.004, 0.0165), (-0.004, 0.02), (0.003, 0.0225), (0.007, 0.0205), (0.011, 0.0235), (0.018, 0.031), (0.028, 0.039), (0.04, 0.045),
             (0.053, 0.047), (0.064, 0.044), (0.072, 0.036), (0.078, 0.028), (0.086, 0.0255), (0.092, 0.029), (0.098, 0.0255), (0.1, 0.012),
             (0.1, 0.0), (0.006, 0.0), (0.006, 0.0165)]


def _plane_M(cx, cz, y, ang):
    """Design frame lying on a mirror frame: X, Y in the wall plane turned by ang, Z proud of it (towards the room)."""
    c, s = cos(ang), sin(ang)
    return Matrix(((c, -s, 0, cx), (0, 0, -1, y), (s, c, 0, cz), (0, 0, 0, 1)))


def _leaf(g, Mp, ang, L, w, lift, mat=0):
    """A composition leaf: a pointed lobe lying along `ang`, humped along its length."""
    pts, sc = [], []
    for i in range(9):
        t = i / 8
        pts.append((cos(ang) * L * t, sin(ang) * L * t, lift * sin(pi * t) * 0.9 + 0.002))
        sc.append(max(0.0, sin(pi * (t ** 0.75)) ** 0.8) if 0 < i < 8 else 0.0)
    g.sweep(pts, circ(w, 8, w * 0.3), scale=sc, up=(0, 0, 1), mat=mat, M=Mp)


def mirror(col, M, key, art, style, seed, glass=None, lift=0.0, chip=None, tilt=1.0):
    S = _S
    owner, wall, a, zc, gw, gh = S.WALL_ITEMS[key]
    if glass:
        gw, gh = glass
    zc += lift
    rnd = random.Random(seed)
    th = math.radians(tilt)
    Mw = wall_M(wall, a, zc)
    Mm = Mw @ T(0, -MIRROR_BACK, 0) @ R(th, "X")
    hx, hz = gw / 2, gh / 2
    fw = {"gilt": 0.10, "gilt2": 0.092, "ebony": 0.07}[style]
    name = "Mirror_" + key.replace("mirror_", "")

    g = G(seed)                                                   # frame, back board
    g.retone()
    g.box(-hx - fw + 0.012, hx + fw - 0.012, -0.007, 0.0, -hz - fw + 0.012, hz + fw - 0.012, 1)
    if style == "ebony":
        k = fw / 0.07
        eb = [(0.008, 0.0165), (0.008, 0.026), (0.014, 0.032), (0.022, 0.035), (0.026, 0.0335), (0.03, 0.0355), (0.036, 0.0355), (0.04, 0.0335),
              (0.044, 0.035), (0.056, 0.031), (0.064, 0.024), (0.07, 0.019), (0.07, 0.0), (0.008, 0.0)]
        g.frame(-hx, hx, -hz, hz, [(u * k, -h) for (u, h) in eb], 2)
        g.frame(-hx, hx, -hz, hz, [(u, -h) for (u, h) in [(-0.004, 0.0165), (-0.004, 0.0195), (0.002, 0.022), (0.008, 0.0245), (0.008, 0.0165)]], 0)
    else:
        k = fw / 0.1
        g.frame(-hx, hx, -hz, hz, [(u * k, -h * (1.0 if u < 0.01 else 0.94 + 0.06 * k)) for (u, h) in GILT_PROF], 0)
    put(col, name + "_Frame", g, [M["gilt"], M["deal"], M["ebony"]], Mm, 0.0012)

    if style != "ebony":                                          # running ornament, corner cartouches, a shell at the top: all modelled
        o = G(seed + 1)
        k = fw / 0.1

        def run(u, pitch):
            pts = []
            for (xa, za, xb, zb) in ((-hx - u, -hz - u, hx + u, -hz - u), (hx + u, -hz - u, hx + u, hz + u), (hx + u, hz + u, -hx - u, hz + u),
                                     (-hx - u, hz + u, -hx - u, -hz - u)):
                ln = math.hypot(xb - xa, zb - za)
                m = max(1, round(ln / pitch))
                ang = math.atan2(zb - za, xb - xa)
                pts += [(xa + (xb - xa) * (i + 0.5) / m, za + (zb - za) * (i + 0.5) / m, ang) for i in range(m)]
            return pts
        gap = 0
        for (x, z, ang) in run(0.0125 * k, 0.0105):                # pearls by the sight edge, with runs knocked off
            if gap:
                gap -= 1
                continue
            if rnd.random() < 0.012:
                gap = rnd.randint(2, 9)
                continue
            o.retone()
            o.ball((x, -0.0245, z), 0.0043 * rnd.uniform(0.92, 1.06), 8, 4)
        gap = 0
        for (x, z, ang) in run(0.053 * k, 0.019):                  # gadrooning along the crest
            if abs(abs(x) - hx - 0.053 * k) < 0.05 and abs(abs(z) - hz - 0.053 * k) < 0.05:
                continue                                          # the corners belong to the cartouches
            if gap:
                gap -= 1
                continue
            if rnd.random() < 0.01:
                gap = rnd.randint(1, 4)
                continue
            o.retone()
            Mp = _plane_M(x, z, -0.0445 * (0.94 + 0.06 * k), ang + 0.6)
            o.ball((0, 0, 0), 0.0075, 8, 4, 0, Mp, (1.75, 0.92, 0.75))
        for ci, (sx, sz) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            cx, cz = sx * (hx + 0.047 * k), sz * (hz + 0.047 * k)
            A = math.atan2(sz, sx)
            Mp = _plane_M(cx, cz, -0.043, A)
            broken = chip == ci
            o.retone()
            if broken:
                o.tone = 2.5                                      # the white composition showing where the corner was knocked
                for q in range(5):
                    o.ball((rnd.uniform(-0.005, 0.035), rnd.uniform(-0.03, 0.03), rnd.uniform(0.002, 0.007)), rnd.uniform(0.01, 0.018), 7, 4, 0, Mp,
                           (1.0, rnd.uniform(0.6, 1.0), 0.45))
                o.retone()
            else:
                o.lathe([(0.021, -0.004), (0.021, 0.004), (0.016, 0.009), (0.011, 0.009), (0.008, 0.013), (0.0, 0.0145)], 14, 0, Mp)
            for da in ((-2.2, -1.5, -0.75, 0.0, 0.75, 1.5, 2.2) if not broken else (-2.2, -1.5, 1.5, 2.2)):
                o.retone()
                L = (0.062 if abs(da) > 1.0 else 0.05) * rnd.uniform(0.92, 1.08)
                _leaf(o, Mp, da + rnd.uniform(-0.05, 0.05), L, 0.02 * rnd.uniform(0.9, 1.1), 0.011)
        Mp = _plane_M(0.0, hz + 0.062 * k, -0.04, pi / 2)           # shell cresting at the middle of the top rail
        o.retone()
        o.lathe([(0.018, -0.006), (0.018, 0.006), (0.012, 0.011), (0.0, 0.013)], 14, 0, Mp)
        for q in range(9):
            o.retone()
            da = -1.45 + 2.9 * q / 8
            _leaf(o, Mp, da, 0.058 * (1 - 0.25 * abs(da) / 1.45) * rnd.uniform(0.95, 1.05), 0.014, 0.009)
        for s in (-1, 1):
            o.retone()
            _leaf(o, Mp, pi / 2 + s * pi / 2 + s * 0.25, 0.085, 0.012, 0.006)
            _leaf(o, _plane_M(0.0, -hz - 0.055 * k, -0.04, -pi / 2), pi / 2 + s * pi / 2 - s * 0.2, 0.075, 0.013, 0.007)
        o.retone()
        o.lathe([(0.016, -0.006), (0.016, 0.005), (0.009, 0.011), (0.0, 0.012)], 12, 0, _plane_M(0.0, -hz - 0.055 * k, -0.04, 0))
        put(col, name + "_Ornament", o, [M["gilt"]], Mm, 0.0, 62)

    p = G(seed + 2, uv=True)                                      # the silvering (behind) and the bevelled plate (in front)
    e = 0.004
    p.pane([(-hx - e, -hz - e), (hx + e, -hz - e), (hx + e, hz + e), (-hx - e, hz + e)], -0.0078, 0.0015, 0, rect=(-hx, hx, -hz, hz))
    q = G(seed + 3)
    bw = 0.02

    def rr(ex, y):
        return [(-hx - ex, y, -hz - ex), (hx + ex, y, -hz - ex), (hx + ex, y, hz + ex), (-hx - ex, y, hz + ex)]
    q.loft([rr(e, -0.0088), rr(e, -0.0118), rr(-bw, -0.0148)], cap=(True, True))
    put(col, name + "_Silver", p, [M["silver_" + art]], Mm)
    put(col, name + "_Plate", q, [M["plate"]], Mm, 0.0005)

    c = G(seed + 4)                                               # two chains from screw eyes on the top edge to hooks over the picture rail
    zr = S.PICTURE_RAIL - zc
    ztop = (hz + fw) * cos(th)
    yc = -MIRROR_BACK - 0.03 - (hz + fw) * sin(th)
    for s in (-1, 1):
        x = s * (hx - 0.16 - rnd.uniform(0, 0.05))
        c.retone()
        c.torus(T(x, yc, ztop + 0.006) @ R(pi / 2, "Y"), 0.006, 0.0014, 12, 6)
        c.sweep([(x, yc, ztop - 0.012), (x, yc, ztop)], circ(0.002, 6))
        z, alt = ztop + 0.014, 0
        while z < zr - 0.018:
            c.retone()
            c.torus(T(x, yc, z) @ R(alt * pi / 2 + rnd.uniform(-0.2, 0.2)) @ R(pi / 2, "X") @ Matrix.Diagonal((1, 1.7, 1, 1)), 0.0034, 0.0011, 10, 5)
            z += 0.0088
            alt ^= 1
        c.retone()
        hook = spline([(x, yc, z - 0.006), (x, yc - 0.004, z + 0.012), (x, min(yc, -0.062), zr + 0.03), (x, -0.056, zr + 0.066), (x, -0.03, zr + 0.078),
                       (x, -0.008, zr + 0.07), (x, -0.004, zr + 0.052)], 5)
        c.sweep(hook, circ(0.0024, 8), up=(1, 0, 0))
    put(col, name + "_Chains", c, [M["brass"]], Mw, 0.0, 50)


# ------------------------------------------------------------------------------------------------------------------ gaslight
def burner(b, sg, fg, B, shade, rnd, chip=False):
    """Everything above the end of an arm: burner, gallery, shade and flame. B puts the origin at the flame's foot, z up,
    x along the broad way of the fishtail. shade: 0 frosted globe, 1 etched tulip, 2 opal replacement globe, None missing."""
    b.retone(0.0, 0.7)
    b.lathe([(0.0, -0.064), (0.0085, -0.064), (0.011, -0.058), (0.011, -0.05), (0.0075, -0.046), (0.0065, -0.03), (0.0085, -0.027),
             (0.0085, -0.02), (0.0055, -0.016)], 14, 0, B)
    b.lathe([(0.0055, -0.016), (0.0048, -0.004), (0.0032, 0.0), (0.0, 0.0005)], 12, 1, B)                 # steatite tip
    b.lathe([(0.04, -0.052), (0.047, -0.052), (0.0475, -0.049), (0.0475, -0.041), (0.0455, -0.04), (0.045, -0.047), (0.04, -0.048)], 28, 0, B, loop=True)
    a0 = rnd.uniform(0, TAU)
    for q in range(3):
        a = a0 + q * TAU / 3
        c, s = cos(a), sin(a)
        b.sweep([(c * 0.006, s * 0.006, -0.05), (c * 0.022, s * 0.022, -0.053), (c * 0.042, s * 0.042, -0.05)],
                [(-0.0035, -0.0012), (0.0035, -0.0012), (0.0035, 0.0012), (-0.0035, 0.0012)], up=(0, 0, 1), M=B)
        a2 = a + TAU / 6                                          # thumbscrews that pinch the shade
        b.lathe([(0.0, 0.0), (0.0018, 0.0), (0.0018, 0.009), (0.0045, 0.01), (0.0045, 0.013), (0.0, 0.014)], 8, 0,
                B @ T(cos(a2) * 0.046, sin(a2) * 0.046, -0.045) @ R(a2) @ R(pi / 2, "Y"))
    if shade is not None:
        thk = 0.0026
        if shade == 1:                                            # tulip shade, scalloped rim
            outer = [(0.0405, -0.047), (0.041, -0.036), (0.05, -0.02), (0.06, 0.0), (0.062, 0.02), (0.057, 0.045), (0.056, 0.065), (0.064, 0.09),
                     (0.08, 0.112), (0.086, 0.118)]
        else:
            Rg, zc = 0.078, 0.036
            t0, t1 = -math.acos(0.0405 / Rg), math.acos(0.046 / Rg)
            outer = [(0.0405, -0.047)] + [(Rg * cos(t0 + (t1 - t0) * i / 16), zc + Rg * sin(t0 + (t1 - t0) * i / 16)) for i in range(17)]
            outer += [(0.048, zc + Rg * sin(t1) + 0.006)]
        inner = []
        for i in range(len(outer) - 1, -1, -1):                   # the inside surface: the outside moved in by the wall thickness
            r, z = outer[i]
            r0, z0 = outer[max(i - 1, 0)]
            r1, z1 = outer[min(i + 1, len(outer) - 1)]
            dr, dz = r1 - r0, z1 - z0
            ln = math.hypot(dr, dz) or 1.0
            inner.append((r - thk * dz / ln, z + thk * dr / ln))
        zlo, zhi = outer[0][1], outer[-1][1]
        ca, cw, cd = rnd.uniform(0, TAU), rnd.uniform(0.35, 0.6), rnd.uniform(0.03, 0.05)

        def f(p, a):
            t = (p.z - zlo) / (zhi - zlo)
            if shade == 1 and t > 0.7:
                p = Vector((p.x, p.y, p.z + 0.007 * cos(8 * a) * (t - 0.7) / 0.3))
            if chip:
                da = abs((a - ca + pi) % TAU - pi)
                if da < cw:
                    lim = zhi - cd * (1 - (da / cw) ** 2) * (0.75 + 0.5 * noise.noise(Vector((a * 9, 0, 3.3))))
                    if p.z > lim:
                        p = Vector((p.x, p.y, lim))
            return p
        sg.retone()
        sg.lathe(outer + inner, 40, {0: 0, 1: 1, 2: 2}[shade], B, f, glow=lambda r, z: min(1.0, max(0.001, (z - zlo) / (zhi - zlo))), loop=True)
    # the flame: a flat fan, the fishtail of a slit burner, blue at the root
    fh, fw_, lean = rnd.uniform(0.04, 0.05), rnd.uniform(0.027, 0.034), rnd.uniform(-0.004, 0.004)
    rings, gl = [], []
    rows = 13
    for i in range(rows + 1):
        t = i / rows
        if t < 0.8:
            a = 0.0028 + fw_ * (t / 0.8) ** 0.6
        else:
            a = (0.0028 + fw_) * math.sqrt(max(0.0, 1 - ((t - 0.8) / 0.2) ** 2))
        bth = 0.0026 * (1 - 0.55 * t)
        if a < 1e-4:
            rings.append([B @ Vector((lean * t, 0, 0.001 + fh * t))])
        else:
            ring = []
            for j in range(16):
                an = TAU * j / 16
                x = a * cos(an)
                notch = -0.007 * t * t * math.exp(-(x / 0.007) ** 2)        # the dip where the two jets meet
                wob = 0.0016 * t * sin(x * 260 + rnd.random() * 0.2)
                ring.append(B @ Vector((x + lean * t, bth * sin(an) + wob, 0.001 + fh * t + notch * (1 if t > 0.5 else 0))))
            rings.append(ring)
        gl.append(max(t, 0.001))
    fg.loft(rings, 0, glow=gl, cap=(True, False))


def tap(b, P, axis, lever, rnd):
    """A gas tap on a pipe at P: a plug through the pipe along `axis` with a flat thumb lever turned to `lever`."""
    ax = Vector(axis).normalized()
    q = Vector((0, 0, 1)).rotation_difference(ax).to_matrix().to_4x4()
    Mt = T(*P) @ q
    b.tone = 0.97                                                 # the one bright thing: fingers turn it every night
    b.lathe([(0.0, -0.016), (0.006, -0.016), (0.0075, -0.012), (0.0095, -0.009), (0.0095, 0.009), (0.0075, 0.012), (0.005, 0.016), (0.0, 0.016)], 12, 0, Mt)
    Ml = Mt @ T(0, 0, 0.016) @ R(lever)
    b.sweep([(0, 0, 0.0), (0, 0, 0.004), (0.01, 0, 0.006), (0.03, 0, 0.006)], [(-0.0045, -0.0016), (0.0045, -0.0016), (0.0045, 0.0016), (-0.0045, 0.0016)],
            scale=[(0.6, 1), (0.8, 1), (1.0, 1), (1.5, 0.8)], up=(0, 1, 0), M=Ml)


def volute(p, hd, r0, r1, turns, sign=1, n=12):
    cx, cy = p[0] + r0 * cos(hd + sign * pi / 2), p[1] + r0 * sin(hd + sign * pi / 2)
    a0 = hd - sign * pi / 2
    N = int(n * turns) + 1
    return [(cx + (r0 + (r1 - r0) * i / N) * cos(a0 + sign * TAU * turns * i / N), cy + (r0 + (r1 - r0) * i / N) * sin(a0 + sign * TAU * turns * i / N))
            for i in range(1, N + 1)]


FLAT = [(-0.0022, -0.005), (0.0022, -0.005), (0.0022, 0.005), (-0.0022, 0.005)]


def bracket(col, M, i, spec_b, shade, lever, chip=False):
    o, nrm = _bracket_frame(spec_b)
    out = -nrm
    Mb = Matrix(((out.y, out.x, 0, o.x), (-out.x, out.y, 0, o.y), (0, 0, 1, o.z), (0, 0, 0, 1)))
    rnd = random.Random(300 + i)
    b, sg, fg = G(310 + i), G(330 + i), G(350 + i)

    def P(u, z, x=0.0):
        return (x, -u, z)
    b.retone(0.0, 0.5)                                            # cast back plate: a fluted rosette

    def flute(p, a):
        k = 1 + 0.035 * cos(12 * a) * min(1.0, math.hypot(p.x, p.y) / 0.05)
        return Vector((p.x * k, p.y * k, p.z))
    b.lathe([(0.0, 0.0), (0.054, 0.0), (0.054, 0.006), (0.047, 0.011), (0.039, 0.011), (0.034, 0.016), (0.024, 0.02), (0.017, 0.027), (0.012, 0.03),
             (0.0, 0.03)], 40, 0, T(*P(0.0, -0.15)) @ R(pi / 2, "X"), flute)
    for q in range(3):
        a = pi / 2 + q * TAU / 3
        b.lathe([(0.004, 0.0), (0.0035, 0.0015), (0.0, 0.002)], 8, 0, T(0.043 * cos(a), -0.011, -0.15 + 0.043 * sin(a)) @ R(pi / 2, "X"))
    path = spline([P(0.02, -0.15), P(0.07, -0.15), P(0.125, -0.158), P(0.18, -0.185), P(0.235, -0.192), P(0.28, -0.165), P(0.3, -0.115), P(0.3, -0.064)], 6)
    b.retone(0.0, 0.5)
    b.sweep(path, circ(0.0072, 12), up=(1, 0, 0))
    for (u, z, ax) in ((0.034, -0.15, (0, -1, 0)), (0.3, -0.075, (0, 0, 1))):             # union joints
        qm = Vector((0, 0, 1)).rotation_difference(Vector(ax)).to_matrix().to_4x4()
        b.lathe([(0.0072, -0.011), (0.0105, -0.009), (0.012, -0.004), (0.012, 0.004), (0.0105, 0.009), (0.0072, 0.011)], 6, 0, T(*P(u, z)) @ qm)
    b.retone(0.0, 0.5)                                            # a scrolled stay under the arm
    sc = [(0.03, -0.185)] + [(0.06, -0.21), (0.11, -0.228), (0.16, -0.222)]
    sc = [Vector(p) for p in spline([(p[0], p[1], 0) for p in sc], 5)]
    v1 = volute((sc[-1].x, sc[-1].y), 0.25, 0.022, 0.006, 1.25, 1)
    v0 = volute((sc[0].x, sc[0].y), pi + 0.7, 0.014, 0.004, 1.1, -1)
    pts = [P(u, z) for (u, z) in v0[::-1]] + [P(p.x, p.y) for p in sc] + [P(u, z) for (u, z) in v1]
    b.sweep(pts, FLAT, up=(1, 0, 0))
    b.sweep([P(0.11, -0.226), P(0.115, -0.19), P(0.118, -0.163)], circ(0.003, 6), up=(1, 0, 0))
    tap(b, P(0.085, -0.151), (1, 0, 0), lever, rnd)
    burner(b, sg, fg, T(*P(0.30, 0.0)), shade, rnd, chip)
    put(col, f"Bracket{i}_Brass", b, [M["brass"], M["steatite"]], Mb, 0.0005, 42)
    if shade is not None:
        put(col, f"Bracket{i}_Shade", sg, [M["globe"], M["tulip"], M["opal"]], Mb, 0.0, 50)
    put(col, f"Bracket{i}_Flame", fg, [M["flame"]], Mb, 0.0, 70)


def gasolier(col, M, i, xy, shades, chip=None):
    S = _S
    rnd = random.Random(400 + i)
    Mg = T(xy[0], xy[1], 0.0)
    H, bz, ar = S.H, S.GASOLIER["burner_z"], S.GASOLIER["arm_r"]
    b, sg, fg = G(410 + i), G(430 + i), G(450 + i)
    b.retone(0.0, 0.4)

    def flute(p, a):
        k = 1 + 0.05 * cos(12 * a) * min(1.0, math.hypot(p.x, p.y) / 0.06)
        return Vector((p.x * k, p.y * k, p.z))
    b.lathe([(0.0, H + 0.002), (0.078, H + 0.002), (0.078, H - 0.007), (0.066, H - 0.013), (0.052, H - 0.015), (0.045, H - 0.022), (0.03, H - 0.03),
             (0.02, H - 0.042), (0.013, H - 0.05)], 36, 0, None, flute)
    zj = H - 0.27
    b.sweep([(0, 0, H - 0.04), (0, 0, zj + 0.03)], circ(0.012, 12))
    b.lathe([(0.012, zj + 0.05), (0.024, zj + 0.042), (0.034, zj + 0.022), (0.036, zj + 0.004), (0.03, zj + 0.0)], 20)       # the cup of the ball joint
    b.M = T(0, 0, zj) @ R(math.radians(rnd.choice((-1, 1)) * rnd.uniform(0.9, 1.5)), "X") @ R(math.radians(rnd.uniform(-1.2, 1.2)), "Y") @ T(0, 0, -zj)
    b.ball((0, 0, zj), 0.03, 16, 8)
    sg.M = fg.M = b.M
    b.retone(0.0, 0.4)
    b.sweep([(0, 0, zj - 0.02), (0, 0, 3.33)], circ(0.012, 12))
    b.lathe([(0.012, 3.66), (0.019, 3.652), (0.025, 3.63), (0.019, 3.608), (0.012, 3.6)], 16)
    b.retone(0.0, 0.4)

    def gad(p, a):
        k = 1 + 0.06 * cos(9 * a) * max(0.0, min(1.0, (math.hypot(p.x, p.y) - 0.03) / 0.04))
        return Vector((p.x * k, p.y * k, p.z))
    b.lathe([(0.012, 3.35), (0.03, 3.34), (0.036, 3.318), (0.024, 3.298), (0.02, 3.276), (0.046, 3.25), (0.072, 3.215), (0.08, 3.172), (0.071, 3.128),
             (0.047, 3.096), (0.03, 3.076), (0.036, 3.054), (0.022, 3.03), (0.012, 3.0), (0.017, 2.978), (0.009, 2.95), (0.004, 2.93), (0.007, 2.918),
             (0.0, 2.908)], 36, 0, None, gad)
    for q in range(9):                                            # cast leaves hanging round the shoulder of the body, and a bead ring
        b.retone(0.0, 0.5)
        aq = TAU * q / 9
        Mq = R(aq) @ T(0.05, 0, 3.248) @ R(math.radians(52), "Y")
        _leaf(b, Mq, 0.0, 0.085 * rnd.uniform(0.92, 1.06), 0.02, 0.01)
    for q in range(24):
        aq = TAU * q / 24
        b.ball((0.081 * cos(aq), 0.081 * sin(aq), 3.172), 0.006, 8, 4)
    for q in range(6):
        b.retone(0.0, 0.5)
        Mq = R(TAU * q / 6 + 0.3) @ T(0.03, 0, 3.07) @ R(math.radians(118), "Y")
        _leaf(b, Mq, 0.0, 0.07, 0.016, 0.008)
    for k in range(3):
        a = _gasolier_angle(i, k) + rnd.uniform(-0.03, 0.03)
        A = R(a)
        dz = rnd.uniform(-0.006, 0.006)                           # no two arms hang quite alike
        prz = [(0.055, 3.172), (0.12, 3.222), (0.21, 3.2), (0.295, 3.09), (0.342, 2.935), (0.358, 2.83), (0.382, bz - 0.086), (0.412, bz - 0.086),
               (ar, bz - 0.064)]
        path = spline([(r, 0, z + dz * min(1.0, r / 0.3)) for (r, z) in prz], 6)
        b.retone(0.0, 0.5)
        b.sweep(path, circ(0.008, 12), up=(0, 1, 0), M=A)
        b.lathe([(0.008, -0.011), (0.0115, -0.009), (0.013, -0.004), (0.013, 0.004), (0.0115, 0.009), (0.008, 0.011)], 6, 0,
                A @ T(ar, 0, bz - 0.076 + dz))
        b.retone(0.0, 0.5)                                        # scrolls above and below each arm
        v = volute((0.12, 3.222), pi - 0.3, 0.03, 0.008, 1.2, -1)
        b.sweep([(0.2, 0, 3.206 + dz * 0.6), (0.16, 0, 3.228 + dz * 0.4)] + [(u, 0, z + 0.012) for (u, z) in v], FLAT, up=(0, 1, 0), M=A)
        v = volute((0.3, 3.04), -1.9, 0.034, 0.008, 1.3, -1)
        b.sweep([(0.085, 0, 3.12), (0.16, 0, 3.1), (0.24, 0, 3.07), (0.3, 0, 3.04)] + [(u, 0, z) for (u, z) in v], FLAT, up=(0, 1, 0), M=A)
        b.sweep([(0.3, 0, 3.052), (0.303, 0, 3.07)], circ(0.003, 6), M=A)
        tap(b, A @ Vector((0.349, 0, 2.89 + dz)), A @ Vector((0, 1, 0)), rnd.uniform(-1.4, 1.4) + a, rnd)
        for q in range(5):                                        # a leaf cup under each burner
            b.retone(0.0, 0.5)
            Mq = A @ T(ar, 0, bz - 0.07 + dz) @ R(TAU * q / 5) @ T(0.008, 0, 0) @ R(math.radians(-58), "Y")
            _leaf(b, Mq, 0.0, 0.04, 0.014, 0.006)
        Bk = A @ T(ar, 0, bz + dz) @ R(pi / 2)
        burner(b, sg, fg, Bk, shades[k], rnd, chip == k)
    b.M = sg.M = fg.M = None
    put(col, f"Gasolier{i}_Brass", b, [M["brass"], M["steatite"]], Mg, 0.0005, 42)
    put(col, f"Gasolier{i}_Shades", sg, [M["globe"], M["tulip"], M["opal"]], Mg, 0.0, 50)
    put(col, f"Gasolier{i}_Flames", fg, [M["flame"]], Mg, 0.0, 70)


# --------------------------------------------------------------------------------------------------------------------- build
def build(col, spec):
    M = make_materials()
    for art in ("mirror_fine_ales", "mirror_old_tom_gin", "mirror_imported_cigars", "mirror_porter_wines"):
        M["silver_" + art] = m_silver("silver_" + art.replace("mirror_", ""), art)

    W, Sw = spec.WIN_W, spec.WIN_S
    window(col, M, 0, "W", *W[0], art="pub", plain=True, curtain=[(0, 0.55, -1), (2, 1.0, 1)], pot=True)
    window(col, M, 1, "W", *W[1], art="sal", crack=0)
    window(col, M, 2, "W", *W[2], art="pub", curtain=[(1, 0.7, 1)])
    window(col, M, 3, "S", *Sw[0], art="sal", curtain=[(0, 1.0, -1), (2, 0.4, 1)])
    window(col, M, 4, "S", *Sw[1], art="pub", crack=3)
    door(col, M)
    snob(col, M)
    mirror(col, M, "mirror_fine_ales", "mirror_fine_ales", "gilt", 501, lift=OVERMANTEL_LIFT, chip=1, tilt=1.0)
    mirror(col, M, "mirror_old_tom_gin", "mirror_old_tom_gin", "gilt2", 511, chip=3, tilt=1.2)
    mirror(col, M, "mirror_imported_cigars", "mirror_imported_cigars", "gilt2", 521, tilt=1.2)
    mirror(col, M, "mirror_porter_wines", "mirror_porter_wines", "ebony", 531, glass=PORTER_GLASS, tilt=1.8)
    order = {0: 0, 1: None, 2: 1, 3: 0, 4: 1, 5: 0}      # bracket 1 (by the door) has lost its globe: a bare fishtail
    levers = [0.3, -1.1, 1.5, 0.0, 2.3, -0.5]
    for i, bspec in enumerate(spec.BRACKETS):
        bracket(col, M, i, bspec, order[i], levers[i], chip=(i == 3))
    gasolier(col, M, 0, spec.GASOLIERS[0], [0, 0, 2], chip=1)
    gasolier(col, M, 1, spec.GASOLIERS[1], [0, 1, 0])
