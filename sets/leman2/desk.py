"""leman2 desk: the charge desk of Leman Street station with its ledgers and fittings, the pigeonholes and the telegraph.

Everything is built in code: a small mesh builder (MB) writes rounded boxes, ring-lofted mouldings and raised panels,
lathes, sweeps and grid surfaces into a few objects with wood grain UVs ("h2uv", u = metres along the grain).
Deterministic; never touches the scene settings.
"""
import math
from contextlib import contextmanager

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from setkit import core, mats, metal, timber, victorian as vic

PRE, MPRE = "LEMAN2_Desk_", "MAT_leman2_desk_"
TEST_ROOMS = ("charge",)
LIGHTS = []
TEST_VIEWS = [
    ((-0.2, -2.9, 1.65), (2.0, 0.8, 1.3), 18),          # 0 Entrance
    ((-1.6, -1.4, 1.55), (2.2, 0.2, 1.4), 24),          # 1 Desk
    ((3.6, -1.9, 1.95), (-3.5, 0.8, 1.0), 18),          # 2 BehindDesk
    ((2.85, -0.15, 1.78), (2.05, -0.2, 1.38), 32),      # 3 charge book from the clerk's side
    ((0.95, -1.0, 1.0), (1.6, -1.2, 0.8), 26),          # 4 front panels, boots height
    ((3.35, 1.2, 1.95), (4.4, 1.2, 2.0), 24),           # 5 pigeonholes
    ((3.45, 0.85, 1.45), (4.2, 1.2, 1.1), 30),          # 6 telegraph
    ((1.0, 0.9, 1.62), (1.9, 0.3, 1.36), 28),           # 7 ledge and bell from the public side
    ((2.95, 1.55, 1.88), (2.1, 1.5, 1.42), 40),         # 8 the keys, wax, handcuffs, inkwells
    ((1.0, 0.0, 1.55), (1.65, 0.7, 1.4), 40),           # 9 bell, lantern and truncheon from the public side
    ((2.95, -1.7, 1.92), (2.08, -1.7, 1.42), 40),       # 10 the ledgers
    ((0.9, 1.7, 1.45), (1.6, 1.9, 1.22), 30),           # 11 the north end of the front and its dentils
    ((3.3, -0.2, 1.15), (2.15, -0.1, 0.8), 32),         # 12 the clerk's side: drawers, knee space, shelf of books
    ((3.0, 0.5, 2.1), (4.4, 1.2, 2.05), 28),            # 13 pigeonholes, wider
    ((3.85, 1.7, 1.55), (4.35, 1.4, 2.25), 50),         # 14 pigeonholes close
    ((2.3, 0.55, 1.78), (1.95, 1.0, 1.46), 40),         # 15 inkwells and pens close
    ((2.55, 1.25, 1.62), (2.25, 1.36, 1.38), 45),       # 16 wax stick and seal close
    ((1.2, 0.2, 1.6), (1.68, 0.3, 1.32), 30),           # 17 the ledge top: ink rings
    ((2.6, 0.2, 1.6), (2.1, -0.55, 1.45), 55),          # 18 the open charge book at 0.5 m
]
X0, X1, Y0, Y1 = 1.60, 2.15, -2.40, 2.20
L = Y1 - Y0
SLOPE_A = math.atan(0.268)


def slope_z(x):
    return 1.495 - 0.268 * (x - 1.80)


# ------------------------------------------------------------------------------------------------ small maths
def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def frame(n, v=(0, 0, 1)):
    n, v = unit(n), unit(v)
    u = unit(np.cross(v, n))
    return u, np.cross(n, u), n


def mat4(origin, ex, ez):
    ex, ez = unit(ex), unit(ez)
    ey = unit(np.cross(ez, ex))
    ex = np.cross(ey, ez)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = ex, ey, ez, origin
    return M


def rotz(a, o=(0, 0, 0)):
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    M[:3, 3] = o
    return M


_RB = {}


def _rbox_geom(dx, dy, dz, r, seg):
    key = (round(dx, 5), round(dy, 5), round(dz, 5), round(r, 5), seg)
    if key in _RB:
        return _RB[key]
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    for v in bm.verts:
        v.co = (v.co.x * dx / 2, v.co.y * dy / 2, v.co.z * dz / 2)
    if r > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=r, offset_type="OFFSET", segments=seg, profile=0.55, affect="EDGES")
    bm.verts.index_update()
    pts = np.array([v.co[:] for v in bm.verts])
    fs = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    if len(_RB) < 400:
        _RB[key] = (pts, fs)
    return pts, fs


class MB:
    """Mesh builder: geometry goes in as points and faces, with a material index, a grain axis (wood UVs) or explicit UVs."""

    def __init__(self, mats_list, seed=0, uvname="h2uv"):
        self.mats, self.V, self.UV, self.F = mats_list, [], [], []
        self.rng = np.random.default_rng(seed)
        self.M = None
        self.uvname = uvname

    @contextmanager
    def at(self, M):
        old = self.M
        self.M = M if old is None else old @ M
        try:
            yield self
        finally:
            self.M = old

    def _t(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 3)
        if self.M is not None:
            pts = pts @ self.M[:3, :3].T + self.M[:3, 3]
        return pts

    def add(self, pts, faces, mat=0, grain=2, uv=None, jit=0.0):
        pts = self._t(pts)
        if jit:
            pts = pts + self.rng.normal(0, jit, pts.shape)
        base = len(self.V)
        self.V.extend(map(tuple, pts))
        self.UV.extend([None] * len(pts) if uv is None else map(tuple, np.asarray(uv, float)))
        off = tuple(self.rng.uniform(0, 9, 2))
        for f in faces:
            self.F.append((tuple(base + i for i in f), mat, grain, off))

    # -- shapes
    def box(self, x0, x1, y0, y1, z0, z1, r=0.003, seg=2, mat=0, grain=2, jit=0.0, uvf=None):
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        r = min(r, 0.42 * min(dx, dy, dz))
        pts, fs = _rbox_geom(dx, dy, dz, r, seg if r > 0 else 1)
        pts = pts + np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
        self.add(pts, fs, mat, grain, jit=jit, uv=None if uvf is None else uvf(pts))

    def loft(self, org, u, v, rect, prof, cap=True, mat=0, grain=1):
        """Rings of the rectangle `rect` (u0, u1, v0, v1) in the plane (org, u, v) grown by each profile offset o at height h
        along n = u x v. The profile runs from outside to inside (o never increases), solid lies below."""
        org, u, v = np.asarray(org, float), np.asarray(u, float), np.asarray(v, float)
        n = np.cross(u, v)
        u0, u1, v0, v1 = rect
        k, pts, faces = len(prof), [], []
        for o, h in prof:
            for a, b in ((u0 - o, v0 - o), (u1 + o, v0 - o), (u1 + o, v1 + o), (u0 - o, v1 + o)):
                pts.append(org + u * a + v * b + n * h)
        for i in range(k - 1):
            for c in range(4):
                c2 = (c + 1) % 4
                faces.append([i * 4 + c, i * 4 + c2, (i + 1) * 4 + c2, (i + 1) * 4 + c])
        if cap:
            faces.append([(k - 1) * 4 + c for c in range(4)])
        self.add(pts, faces, mat, grain)

    def poly(self, org, u, v, pts2, thick, mat=0, grain=0, r=0.0015):
        """A convex-ish polygon (u, v points, counter-clockwise from +n) extruded `thick` along -n..0 with rounded arrises."""
        org, u, v = np.asarray(org, float), np.asarray(u, float), np.asarray(v, float)
        n = np.cross(u, v)
        bm = bmesh.new()
        top = [bm.verts.new(tuple(org + u * a + v * b)) for a, b in pts2]
        bot = [bm.verts.new(tuple(org + u * a + v * b - n * thick)) for a, b in pts2]
        m = len(pts2)
        bm.faces.new(top)
        bm.faces.new(bot[::-1])
        for i in range(m):
            j = (i + 1) % m
            bm.faces.new([top[i], bot[i], bot[j], top[j]])
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        if r > 0:
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=r, offset_type="OFFSET", segments=2, profile=0.55, affect="EDGES")
        bm.verts.index_update()
        P = np.array([x.co[:] for x in bm.verts])
        fs = [[x.index for x in f.verts] for f in bm.faces]
        bm.free()
        pp = self._t(P)
        base = len(self.V)
        self.V.extend(map(tuple, pp))
        self.UV.extend([None] * len(pp))
        off = tuple(self.rng.uniform(0, 9, 2))
        for f in fs:
            self.F.append((tuple(base + i for i in f), mat, grain, off))

    def lathe(self, prof, sides=28, mat=0, a0=0.0, a1=2 * math.pi, grain=2, wob=0.0, closed=True, uv_h=None):
        """Revolve [(radius, z)..] about local z, bottom to top (outside normals). a0..a1 gives a part turn. uv_h: give it a
        UV map, u round the turn, v = z / uv_h."""
        prof = np.asarray(prof, float)
        full = (a1 - a0) >= 2 * math.pi - 1e-6 and uv_h is None
        ang = np.linspace(a0, a1, sides if full else sides + 1, endpoint=not full)
        ns = len(ang)
        pts, uvs = [], []
        for r, z in prof:
            for t in ang:
                rr = r * (1 + (self.rng.normal(0, wob) if wob else 0))
                pts.append((rr * math.cos(t), rr * math.sin(t), z))
                uvs.append(((t - a0) / (a1 - a0), z / uv_h) if uv_h else (0, 0))
        faces = []
        for i in range(len(prof) - 1):
            for k in range(ns if full else ns - 1):
                k2 = (k + 1) % ns
                faces.append([i * ns + k, i * ns + k2, (i + 1) * ns + k2, (i + 1) * ns + k])
        self.add(pts, faces, mat, grain, uv=uvs if uv_h else None)

    def tube(self, path, radius, sides=10, mat=0, cap=True, grain=2, flat=None):
        """A tube along a polyline; radius a number or list; flat=(a, b) makes an elliptic section a x b."""
        path = np.asarray(path, float)
        n = len(path)
        rad = np.broadcast_to(np.asarray(radius, float), (n,)) if np.ndim(radius) == 0 else np.asarray(radius, float)
        T = np.zeros((n, 3))
        T[1:-1] = path[2:] - path[:-2]
        T[0], T[-1] = path[1] - path[0], path[-1] - path[-2]
        T = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-12)
        ref = np.array([0, 0, 1.0]) if abs(T[0][2]) < 0.9 else np.array([1.0, 0, 0])
        N = unit(np.cross(ref, T[0]))
        pts = []
        for i in range(n):
            N = N - T[i] * np.dot(N, T[i])
            N = unit(N)
            B = np.cross(T[i], N)
            for k in range(sides):
                t = 2 * math.pi * k / sides
                a, b = (flat if flat else (1, 1))
                pts.append(path[i] + rad[i] * (a * math.cos(t) * N + b * math.sin(t) * B))
        faces = []
        for i in range(n - 1):
            for k in range(sides):
                k2 = (k + 1) % sides
                faces.append([i * sides + k, i * sides + k2, (i + 1) * sides + k2, (i + 1) * sides + k])
        if cap:
            faces.append([k for k in range(sides)][::-1])
            faces.append([(n - 1) * sides + k for k in range(sides)])
        self.add(pts, faces, mat, grain)

    def text(self, string, size=0.01, depth=0.0006, mat=0, jit=0.0):
        """Real lettering (Blender's own font) lying on local XY, centred on the origin."""
        pts, fs = text_geom(string, size, depth)
        self.add(pts, fs, mat, 2, jit=jit)

    def surf(self, fn, nu, nv, mat=0, uvfn=None, flip=False, grain=2):
        u = np.linspace(0, 1, nu + 1)
        v = np.linspace(0, 1, nv + 1)
        U, Vv = np.meshgrid(u, v, indexing="ij")
        P = np.asarray(fn(U, Vv), float).reshape(-1, 3)
        uv = None
        if uvfn is not None:
            uv = np.asarray(uvfn(U, Vv), float).reshape(-1, 2)
        faces = []
        for i in range(nu):
            for j in range(nv):
                a, b, c, d = i * (nv + 1) + j, (i + 1) * (nv + 1) + j, (i + 1) * (nv + 1) + j + 1, i * (nv + 1) + j + 1
                faces.append([a, b, c, d][::-1] if flip else [a, b, c, d])
        self.add(P, faces, mat, grain, uv=uv)

    def build(self, col, name, attrs=None, sharp=52.0, smooth=True):
        bm = bmesh.new()
        vs = [bm.verts.new(v) for v in self.V]
        uvl = bm.loops.layers.uv.new(self.uvname)
        bm.verts.ensure_lookup_table()
        pend = []
        for idx, mat, grain, off in self.F:
            try:
                f = bm.faces.new([vs[i] for i in idx])
            except ValueError:
                continue
            f.material_index = mat
            f.smooth = smooth
            pend.append((f, idx, grain, off))
        bm.normal_update()
        for f, idx, grain, off in pend:
            nrm = f.normal
            for lp, i in zip(f.loops, idx):
                if self.UV[i] is not None:
                    lp[uvl].uv = self.UV[i]
                else:
                    co = lp.vert.co
                    others = [a for a in (0, 1, 2) if a != grain]
                    va = min(others, key=lambda a: abs(nrm[a]))
                    lp[uvl].uv = (co[grain] + off[0], co[va] + off[1])
        if smooth:
            lim = math.radians(sharp)
            for e in bm.edges:
                if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > lim:
                    e.smooth = False
        me = bpy.data.meshes.new(PRE + name)
        bm.to_mesh(me)
        bm.free()
        for m in self.mats:
            me.materials.append(m)
        if attrs:
            co = np.array([v.co[:] for v in me.vertices])
            for an, fn in attrs.items():
                a = me.attributes.new(an, "FLOAT", "POINT")
                a.data.foreach_set("value", np.asarray(fn(co), float))
        ob = core.link(col, PRE + name, me)
        return ob


_TXT = {}


def text_geom(string, size, depth):
    key = (string, round(size, 5), round(depth, 5))
    if key in _TXT:
        return _TXT[key]
    cu = bpy.data.curves.new("tmp_desk_txt", "FONT")
    cu.body, cu.size, cu.extrude, cu.align_x, cu.align_y, cu.resolution_u = string, size, depth / 2, "CENTER", "CENTER", 3
    ob = bpy.data.objects.new("tmp_desk_txt", cu)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = bpy.data.meshes.new_from_object(ev)
    pts = np.array([v.co[:] for v in me.vertices]).reshape(-1, 3)
    fs = [list(p.vertices) for p in me.polygons]
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    bpy.data.meshes.remove(me)
    _TXT[key] = (pts, fs)
    return pts, fs


# ------------------------------------------------------------------------------------------------ materials
def _newmat(name):
    m = bpy.data.materials.get(MPRE + name)
    if m is not None:
        return m, False
    m = bpy.data.materials.new(MPRE + name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    return m, True


def _n(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        if k in n.inputs:
            n.inputs[k].default_value = v
        else:
            setattr(n, k, v)
    return n


def _ramp(nt, stops, src=None):
    r = nt.nodes.new("ShaderNodeValToRGB")
    el = r.color_ramp.elements
    while len(el) > 2:
        el.remove(el[-1])
    el[0].position, el[0].color = stops[0][0], (*stops[0][1], 1)
    el[1].position, el[1].color = stops[-1][0], (*stops[-1][1], 1)
    for p, c in stops[1:-1]:
        e = el.new(p)
        e.color = (*c, 1)
    if src is not None:
        nt.links.new(src, r.inputs["Fac"])
    return r


def _mix(nt, blend="MIX", fac=1.0):
    """Colour mix node: use .inputs[0] factor, [6] A, [7] B, .outputs[2]."""
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    n.blend_type = blend
    n.inputs[0].default_value = fac
    return n


def _out(nt, shader):
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(shader.outputs[0], o.inputs["Surface"])


def edge_mask(nt, radius=0.004, gain=6.0):
    """A 0..1 socket that is high along rounded arrises (true normal against the bevelled one)."""
    bv = _n(nt, "ShaderNodeBevel", Radius=radius, samples=6)
    geo = _n(nt, "ShaderNodeNewGeometry")
    dot = _n(nt, "ShaderNodeVectorMath", operation="DOT_PRODUCT")
    nt.links.new(bv.outputs["Normal"], dot.inputs[0])
    nt.links.new(geo.outputs["Normal"], dot.inputs[1])
    inv = _n(nt, "ShaderNodeMath", operation="SUBTRACT", use_clamp=True)
    inv.inputs[0].default_value = 1.0
    nt.links.new(dot.outputs["Value"], inv.inputs[1])
    g = _n(nt, "ShaderNodeMath", operation="MULTIPLY", use_clamp=True)
    g.inputs[1].default_value = gain
    nt.links.new(inv.outputs[0], g.inputs[0])
    return g.outputs[0]


def m_oak(name, dark=(0.016, 0.0085, 0.004), light=(0.05, 0.027, 0.012), pale=(0.17, 0.1, 0.05), wear=1.0, dirt=0.6, gloss=0.22, ring=22.0, scratch=1.0, kick=0.0,
          rings=0.0, nicks=0.0, dents=0.0, dust=0.0, rub=0.0):
    """Varnished oak gone dark: grain along UV u (metres), rings across v, pores, paler wood where edges and hands have rubbed. rings: ink
    rings of inkwell bases on the upward faces; nicks: knife nicks; dents: knocks; dust: dust in the corners and recesses; rub: edges
    worn pale at the front lip, the gallery rails and the clerk's side (object coordinates are the room's)."""
    m, new = _newmat(name)
    if not new:
        return m
    nt = m.node_tree
    uv = _n(nt, "ShaderNodeUVMap", uv_map="h2uv")
    mp1 = _n(nt, "ShaderNodeMapping")
    mp1.inputs["Scale"].default_value = (0.06, 1.0, 1.0)
    mp2 = _n(nt, "ShaderNodeMapping")
    mp2.inputs["Scale"].default_value = (0.015, 1.0, 1.0)
    nt.links.new(uv.outputs["UV"], mp1.inputs["Vector"])
    nt.links.new(uv.outputs["UV"], mp2.inputs["Vector"])
    wv = _n(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="Y", Scale=ring, Distortion=6.0, Detail=2.0)
    nt.links.new(mp1.outputs[0], wv.inputs["Vector"])
    fib = _n(nt, "ShaderNodeTexNoise", Scale=110.0, Detail=9.0, Roughness=0.62)
    nt.links.new(mp2.outputs[0], fib.inputs["Vector"])
    mid = _n(nt, "ShaderNodeTexNoise", Scale=14.0, Detail=4.0)
    nt.links.new(mp1.outputs[0], mid.inputs["Vector"])
    tc = _n(nt, "ShaderNodeTexCoord")
    dn = _n(nt, "ShaderNodeTexNoise", Scale=3.0, Detail=6.0, Roughness=0.65)
    nt.links.new(tc.outputs["Object"], dn.inputs["Vector"])
    a = _n(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    nt.links.new(wv.outputs["Fac"], a.inputs[0])
    a.inputs[1].default_value = 0.4
    nt.links.new(fib.outputs["Fac"], a.inputs[2])
    a2 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    a2.inputs[1].default_value = 0.4
    nt.links.new(a.outputs[0], a2.inputs[0])
    t2 = _n(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    nt.links.new(mid.outputs["Fac"], t2.inputs[0])
    t2.inputs[1].default_value = 0.3
    nt.links.new(a2.outputs[0], t2.inputs[2])
    base = _ramp(nt, [(0.22, dark), (0.62, light)], t2.outputs[0])
    edge = edge_mask(nt, 0.0045, 7.0)
    wn0 = _n(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    nt.links.new(dn.outputs["Fac"], wn0.inputs[0])
    wn0.inputs[1].default_value = 0.5 * wear
    nt.links.new(edge, wn0.inputs[2])
    sc = None
    for rot, sx in ((0.5, 520.0), (2.1, 700.0), (1.2, 380.0)):
        mp = _n(nt, "ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (18.0, sx, sx)
        mp.inputs["Rotation"].default_value = (0.0, 0.0, rot)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nz2 = _n(nt, "ShaderNodeTexNoise", Scale=1.0, Detail=1.0)
        nt.links.new(mp.outputs[0], nz2.inputs["Vector"])
        cut = _ramp(nt, [(0.6, (0.0,) * 3), (0.66, (1.0,) * 3)], nz2.outputs["Fac"])
        if sc is None:
            sc = cut.outputs["Color"]
        else:
            ad_ = _n(nt, "ShaderNodeMath", operation="ADD", use_clamp=True)
            nt.links.new(sc, ad_.inputs[0])
            nt.links.new(cut.outputs["Color"], ad_.inputs[1])
            sc = ad_.outputs[0]
    gate = _n(nt, "ShaderNodeTexNoise", Scale=2.5, Detail=3.0)
    nt.links.new(tc.outputs["Object"], gate.inputs["Vector"])
    gr = _ramp(nt, [(0.35, (0.0,) * 3), (0.6, (1.0,) * 3)], gate.outputs["Fac"])
    scm = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(sc, scm.inputs[0])
    nt.links.new(gr.outputs["Color"], scm.inputs[1])
    scw = _n(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    nt.links.new(scm.outputs[0], scw.inputs[0])
    scw.inputs[1].default_value = 0.55 * scratch
    if rub > 0:
        ob = _n(nt, "ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Object"], ob.inputs["Vector"])
        cl = _ramp(nt, [(2.04, (0.0,) * 3), (2.2, (1.0,) * 3)], ob.outputs["X"])                   # the clerk's side
        fl = _ramp(nt, [(1.60, (1.0,) * 3), (1.72, (0.0,) * 3)], ob.outputs["X"])                  # the front lip of the ledge ...
        fz = _ramp(nt, [(1.22, (0.0,) * 3), (1.26, (1.0,) * 3)], ob.outputs["Z"])
        fm = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(fl.outputs["Color"], fm.inputs[0])
        nt.links.new(fz.outputs["Color"], fm.inputs[1])
        ay = _n(nt, "ShaderNodeMath", operation="ABSOLUTE")
        nt.links.new(ob.outputs["Y"], ay.inputs[0])
        gr_ = _ramp(nt, [(2.2, (0.0,) * 3), (2.3, (1.0,) * 3)], ay.outputs[0])                      # ... and the gallery rails at the ends
        rm = _n(nt, "ShaderNodeMath", operation="ADD", use_clamp=True)
        nt.links.new(cl.outputs["Color"], rm.inputs[0])
        nt.links.new(fm.outputs[0], rm.inputs[1])
        rm2 = _n(nt, "ShaderNodeMath", operation="ADD", use_clamp=True)
        nt.links.new(rm.outputs[0], rm2.inputs[0])
        nt.links.new(gr_.outputs["Color"], rm2.inputs[1])
        rme = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(rm2.outputs[0], rme.inputs[0])
        nt.links.new(edge_mask(nt, 0.008, 16.0), rme.inputs[1])
        rmk = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(rme.outputs[0], rmk.inputs[0])
        rmk.inputs[1].default_value = 0.9 * rub
        wn1 = _n(nt, "ShaderNodeMath", operation="ADD")
        nt.links.new(wn0.outputs[0], wn1.inputs[0])
        nt.links.new(rmk.outputs[0], wn1.inputs[1])
        nt.links.new(wn1.outputs[0], scw.inputs[2])
    else:
        nt.links.new(wn0.outputs[0], scw.inputs[2])
    wn = _n(nt, "ShaderNodeMath", operation="ADD", use_clamp=True)
    nt.links.new(scw.outputs[0], wn.inputs[0])
    sepz = _n(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sepz.inputs["Vector"])
    kr = _ramp(nt, [(0.12, (1.0,) * 3), (0.5, (0.0,) * 3)], sepz.outputs["Z"])
    kk = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(kr.outputs["Color"], kk.inputs[0])
    kk.inputs[1].default_value = kick
    kk2 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(kk.outputs[0], kk2.inputs[0])
    nt.links.new(dn.outputs["Fac"], kk2.inputs[1])
    nt.links.new(kk2.outputs[0], wn.inputs[1])
    wr = _ramp(nt, [(0.42, (0.0,) * 3), (0.9, (1.0,) * 3)], wn.outputs[0])
    dirtm = _ramp(nt, [(0.35, (1.0 - 0.5 * dirt,) * 3), (0.7, (1.0,) * 3)], dn.outputs["Fac"])
    c1 = _mix(nt, "MULTIPLY")
    nt.links.new(base.outputs["Color"], c1.inputs[6])
    nt.links.new(dirtm.outputs["Color"], c1.inputs[7])
    c2 = _mix(nt)
    nt.links.new(c1.outputs[2], c2.inputs[6])
    c2.inputs[7].default_value = (*pale, 1)
    nt.links.new(wr.outputs["Color"], c2.inputs[0])
    col_out = c2.outputs[2]
    if rings > 0:                                    # ink rings: the foot of an inkwell stood in ink, on upward faces only
        mp = _n(nt, "ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (4.0, 4.0, 0.0)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        vr = _n(nt, "ShaderNodeTexVoronoi", voronoi_dimensions="2D", Scale=1.0)
        nt.links.new(mp.outputs[0], vr.inputs["Vector"])
        ab = _n(nt, "ShaderNodeMath", operation="SUBTRACT")
        nt.links.new(vr.outputs["Distance"], ab.inputs[0])
        ab.inputs[1].default_value = 0.13                                  # ring radius 32 mm
        ab2 = _n(nt, "ShaderNodeMath", operation="ABSOLUTE")
        nt.links.new(ab.outputs[0], ab2.inputs[0])
        rg = _ramp(nt, [(0.0, (1.0,) * 3), (0.006, (0.75,) * 3), (0.022, (0.0,) * 3)], ab2.outputs[0])
        gt = _n(nt, "ShaderNodeTexNoise", Scale=1.7, Detail=2.0)
        nt.links.new(tc.outputs["Object"], gt.inputs["Vector"])
        gtr = _ramp(nt, [(0.4, (0.0,) * 3), (0.47, (1.0,) * 3)], gt.outputs["Fac"])
        br = _n(nt, "ShaderNodeTexNoise", Scale=85.0, Detail=3.0)
        nt.links.new(tc.outputs["Object"], br.inputs["Vector"])
        brr = _ramp(nt, [(0.34, (0.0,) * 3), (0.52, (1.0,) * 3)], br.outputs["Fac"])
        nz_ = _n(nt, "ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Normal"], nz_.inputs["Vector"])
        up = _ramp(nt, [(0.7, (0.0,) * 3), (0.9, (1.0,) * 3)], nz_.outputs["Z"])
        r1 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(rg.outputs["Color"], r1.inputs[0])
        nt.links.new(gtr.outputs["Color"], r1.inputs[1])
        r2 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(r1.outputs[0], r2.inputs[0])
        nt.links.new(brr.outputs["Color"], r2.inputs[1])
        r3 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(r2.outputs[0], r3.inputs[0])
        nt.links.new(up.outputs["Color"], r3.inputs[1])
        r4 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(r3.outputs[0], r4.inputs[0])
        r4.inputs[1].default_value = 0.75 * rings
        cr = _mix(nt)
        nt.links.new(col_out, cr.inputs[6])
        cr.inputs[7].default_value = (0.008, 0.011, 0.04, 1)
        nt.links.new(r4.outputs[0], cr.inputs[0])
        col_out = cr.outputs[2]
    if nicks > 0:                                    # knife nicks: little pale cuts through the varnish, 1-2 cm long, scattered, never in networks
        nsum = None
        for sc3 in ((230.0, 34.0, 230.0), (34.0, 230.0, 230.0), (230.0, 230.0, 34.0)):
            mpn = _n(nt, "ShaderNodeMapping")
            mpn.inputs["Scale"].default_value = sc3
            nt.links.new(tc.outputs["Object"], mpn.inputs["Vector"])
            nzn = _n(nt, "ShaderNodeTexNoise", Scale=1.0, Detail=1.0)
            nt.links.new(mpn.outputs[0], nzn.inputs["Vector"])
            cutn = _ramp(nt, [(0.805, (0.0,) * 3), (0.835, (1.0,) * 3)], nzn.outputs["Fac"])
            if nsum is None:
                nsum = cutn.outputs["Color"]
            else:
                adn = _n(nt, "ShaderNodeMath", operation="ADD", use_clamp=True)
                nt.links.new(nsum, adn.inputs[0])
                nt.links.new(cutn.outputs["Color"], adn.inputs[1])
                nsum = adn.outputs[0]
        nm2_ = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(nsum, nm2_.inputs[0])
        nm2_.inputs[1].default_value = 0.6 * nicks
        cn = _mix(nt)
        nt.links.new(col_out, cn.inputs[6])
        cn.inputs[7].default_value = (0.2, 0.12, 0.065, 1)
        nt.links.new(nm2_.outputs[0], cn.inputs[0])
        col_out = cn.outputs[2]
        nick_h = nm2_.outputs[0]
    else:
        nick_h = None
    if dust > 0:                                     # dust where the surface is shut in: panel corners, mouldings, under the overhang
        ao = _n(nt, "ShaderNodeAmbientOcclusion", samples=8, Distance=0.035)
        inv_ = _n(nt, "ShaderNodeMath", operation="SUBTRACT", use_clamp=True)
        inv_.inputs[0].default_value = 1.0
        nt.links.new(ao.outputs["AO"], inv_.inputs[1])
        dn_ = _n(nt, "ShaderNodeMath", operation="MULTIPLY", use_clamp=True)
        nt.links.new(inv_.outputs[0], dn_.inputs[0])
        dn_.inputs[1].default_value = 2.4 * dust
        dgn = _n(nt, "ShaderNodeTexNoise", Scale=40.0, Detail=5.0)
        nt.links.new(tc.outputs["Object"], dgn.inputs["Vector"])
        dgr = _ramp(nt, [(0.35, (0.55,) * 3), (0.7, (1.0,) * 3)], dgn.outputs["Fac"])
        dm_ = _n(nt, "ShaderNodeMath", operation="MULTIPLY", use_clamp=True)
        nt.links.new(dn_.outputs[0], dm_.inputs[0])
        nt.links.new(dgr.outputs["Color"], dm_.inputs[1])
        dd_ = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(dm_.outputs[0], dd_.inputs[0])
        dd_.inputs[1].default_value = 0.8
        cd = _mix(nt)
        nt.links.new(col_out, cd.inputs[6])
        cd.inputs[7].default_value = (0.2, 0.17, 0.13, 1)
        nt.links.new(dd_.outputs[0], cd.inputs[0])
        col_out = cd.outputs[2]
    b = _n(nt, "ShaderNodeBsdfPrincipled", Roughness=0.4)
    b.inputs["Coat Weight"].default_value = gloss
    b.inputs["Coat Roughness"].default_value = 0.18
    nt.links.new(col_out, b.inputs["Base Color"])
    rr = _ramp(nt, [(0.0, (0.3,) * 3), (1.0, (0.72,) * 3)], wr.outputs["Color"])
    nt.links.new(rr.outputs["Color"], b.inputs["Roughness"])
    vo = _n(nt, "ShaderNodeTexVoronoi", Scale=28.0)
    nt.links.new(tc.outputs["Object"], vo.inputs["Vector"])
    hsum = _n(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    nt.links.new(vo.outputs["Distance"], hsum.inputs[0])
    hsum.inputs[1].default_value = 0.6
    nt.links.new(fib.outputs["Fac"], hsum.inputs[2])
    bump = _n(nt, "ShaderNodeBump", Strength=0.5, Distance=0.0008)
    nt.links.new(hsum.outputs[0], bump.inputs["Height"])
    nrm = bump.outputs[0]
    if dents > 0 or nick_h is not None:              # knocks (round dents) and the nick cuts as relief
        vd = _n(nt, "ShaderNodeTexVoronoi", voronoi_dimensions="3D", Scale=14.0)
        nt.links.new(tc.outputs["Object"], vd.inputs["Vector"])
        dr_ = _ramp(nt, [(0.0, (1.0,) * 3), (0.12, (0.6,) * 3), (0.26, (0.0,) * 3)], vd.outputs["Distance"])
        dg = _n(nt, "ShaderNodeTexNoise", Scale=4.0, Detail=2.0)
        nt.links.new(tc.outputs["Object"], dg.inputs["Vector"])
        dgr2 = _ramp(nt, [(0.55, (0.0,) * 3), (0.62, (1.0,) * 3)], dg.outputs["Fac"])
        dh = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(dr_.outputs["Color"], dh.inputs[0])
        nt.links.new(dgr2.outputs["Color"], dh.inputs[1])
        dh2 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(dh.outputs[0], dh2.inputs[0])
        dh2.inputs[1].default_value = dents
        hh_ = _n(nt, "ShaderNodeMath", operation="SUBTRACT")
        hh_.inputs[0].default_value = 1.0
        nt.links.new(dh2.outputs[0], hh_.inputs[1])
        if nick_h is not None:
            h3 = _n(nt, "ShaderNodeMath", operation="SUBTRACT")
            nt.links.new(hh_.outputs[0], h3.inputs[0])
            nt.links.new(nick_h, h3.inputs[1])
            hfin = h3.outputs[0]
        else:
            hfin = hh_.outputs[0]
        bump2 = _n(nt, "ShaderNodeBump", Strength=1.0, Distance=0.004)
        nt.links.new(hfin, bump2.inputs["Height"])
        nt.links.new(nrm, bump2.inputs["Normal"])
        nrm = bump2.outputs[0]
    nt.links.new(nrm, b.inputs["Normal"])
    _out(nt, b)
    return m


def m_metal(name, bright, dark, rough=(0.22, 0.5), scale=26.0):
    """Hand-worn metal (brass, copper): bright where the edges are rubbed, dark and dull in the hollows."""
    m, new = _newmat(name)
    if not new:
        return m
    nt = m.node_tree
    tc = _n(nt, "ShaderNodeTexCoord")
    geo = _n(nt, "ShaderNodeNewGeometry")
    n1 = _n(nt, "ShaderNodeTexNoise", Scale=scale, Detail=8.0, Roughness=0.62)
    n2 = _n(nt, "ShaderNodeTexNoise", Scale=3.5, Detail=3.0)
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])
    mix = _n(nt, "ShaderNodeMath", operation="ADD", use_clamp=True)
    pm = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    pm.inputs[1].default_value = 1.6
    nt.links.new(geo.outputs["Pointiness"], pm.inputs[0])
    nt.links.new(pm.outputs[0], mix.inputs[0])
    nm = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    nm.inputs[1].default_value = 0.55
    nt.links.new(n1.outputs["Fac"], nm.inputs[0])
    nm2 = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    nm2.inputs[1].default_value = 0.4
    nt.links.new(n2.outputs["Fac"], nm2.inputs[0])
    a2 = _n(nt, "ShaderNodeMath", operation="ADD")
    nt.links.new(nm.outputs[0], a2.inputs[0])
    nt.links.new(nm2.outputs[0], a2.inputs[1])
    nt.links.new(a2.outputs[0], mix.inputs[1])
    col = _ramp(nt, [(0.45, dark), (0.95, bright)], mix.outputs[0])
    rr = _ramp(nt, [(0.4, (rough[1],) * 3), (0.95, (rough[0],) * 3)], mix.outputs[0])
    b = _n(nt, "ShaderNodeBsdfPrincipled", Metallic=1.0)
    nt.links.new(col.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(rr.outputs["Color"], b.inputs["Roughness"])
    bump = _n(nt, "ShaderNodeBump", Strength=0.04, Distance=0.001)
    nt.links.new(n1.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], b.inputs["Normal"])
    _out(nt, b)
    return m


def brass():
    return m_metal("brass", (0.88, 0.62, 0.22), (0.16, 0.09, 0.03))


def copper():
    return m_metal("copper", (0.85, 0.42, 0.2), (0.12, 0.05, 0.03), scale=40.0)


def m_leather(name, col, wear_col, rough=0.5, grain=260.0, use_wear=True):
    m, new = _newmat(name)
    if not new:
        return m
    nt = m.node_tree
    tc = _n(nt, "ShaderNodeTexCoord")
    geo = _n(nt, "ShaderNodeNewGeometry")
    big = _n(nt, "ShaderNodeTexNoise", Scale=5.0, Detail=5.0, Roughness=0.7)
    fine = _n(nt, "ShaderNodeTexVoronoi", Scale=grain)
    mid = _n(nt, "ShaderNodeTexNoise", Scale=60.0, Detail=6.0)
    for n in (big, fine, mid):
        nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    wearn = _n(nt, "ShaderNodeAttribute", attribute_name="wear")
    w = _n(nt, "ShaderNodeMath", operation="ADD", use_clamp=True)
    pm = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    pm.inputs[1].default_value = 0.5
    nt.links.new(edge_mask(nt, 0.003, 5.0), pm.inputs[0])
    bm_ = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    bm_.inputs[1].default_value = 0.35
    nt.links.new(big.outputs["Fac"], bm_.inputs[0])
    s1 = _n(nt, "ShaderNodeMath", operation="ADD")
    nt.links.new(bm_.outputs[0], s1.inputs[0])
    if use_wear:
        wm = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
        wm.inputs[1].default_value = 1.1
        nt.links.new(wearn.outputs["Fac"], wm.inputs[0])
        nt.links.new(wm.outputs[0], s1.inputs[1])
    else:
        s1.inputs[1].default_value = 0.0
    s2 = _n(nt, "ShaderNodeMath", operation="ADD")
    nt.links.new(s1.outputs[0], s2.inputs[0])
    nt.links.new(pm.outputs[0], s2.inputs[1])
    nt.links.new(s2.outputs[0], w.inputs[0])
    w.inputs[1].default_value = -0.3
    wr = _ramp(nt, [(0.08, (0.0,) * 3), (0.55, (1.0,) * 3)], w.outputs[0])
    mixc = _mix(nt)
    mixc.inputs[6].default_value = (*col, 1)
    mixc.inputs[7].default_value = (*wear_col, 1)
    nt.links.new(wr.outputs["Color"], mixc.inputs[0])
    dark = _mix(nt, "MULTIPLY")
    nt.links.new(mixc.outputs[2], dark.inputs[6])
    dr = _ramp(nt, [(0.3, (0.7, 0.7, 0.7)), (0.7, (1.1, 1.1, 1.1))], mid.outputs["Fac"])
    nt.links.new(dr.outputs["Color"], dark.inputs[7])
    b = _n(nt, "ShaderNodeBsdfPrincipled", Roughness=rough)
    b.inputs["Specular IOR Level"].default_value = 0.3
    nt.links.new(dark.outputs[2], b.inputs["Base Color"])
    rr = _ramp(nt, [(0.0, (rough * 0.8,) * 3), (1.0, (min(0.95, rough * 1.5),) * 3)], wr.outputs["Color"])
    nt.links.new(rr.outputs["Color"], b.inputs["Roughness"])
    bump = _n(nt, "ShaderNodeBump", Strength=0.35, Distance=0.0008)
    nt.links.new(fine.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], b.inputs["Normal"])
    _out(nt, b)
    return m


def m_stripes(name, col_a, col_b, rough=0.9, freq=420.0):
    """Page edges: fine cream and brown lines along UV u."""
    m, new = _newmat(name)
    if not new:
        return m
    nt = m.node_tree
    uv = _n(nt, "ShaderNodeUVMap")
    sp = _n(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sp.inputs["Vector"])
    wv = _n(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="X", Scale=freq, Distortion=1.2, Detail=1.0)
    nt.links.new(uv.outputs["UV"], wv.inputs["Vector"])
    nz = _n(nt, "ShaderNodeTexNoise", Scale=70.0, Detail=5.0)
    nt.links.new(uv.outputs["UV"], nz.inputs["Vector"])
    ad = _n(nt, "ShaderNodeMath", operation="ADD")
    nt.links.new(wv.outputs["Fac"], ad.inputs[0])
    nt.links.new(nz.outputs["Fac"], ad.inputs[1])
    r = _ramp(nt, [(0.5, col_b), (0.95, col_a)], ad.outputs[0])
    b = _n(nt, "ShaderNodeBsdfPrincipled", Roughness=rough)
    nt.links.new(r.outputs["Color"], b.inputs["Base Color"])
    bump = _n(nt, "ShaderNodeBump", Strength=0.3, Distance=0.0006)
    nt.links.new(wv.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], b.inputs["Normal"])
    _out(nt, b)
    return m


def m_paper(name, tint=(0.62, 0.58, 0.46), image=None, rough=0.85, stain=0.35):
    """Old paper: its own image (UV) or plain, foxed and stained by noise."""
    m, new = _newmat(name)
    if not new:
        return m
    nt = m.node_tree
    tc = _n(nt, "ShaderNodeTexCoord")
    nz = _n(nt, "ShaderNodeTexNoise", Scale=9.0, Detail=6.0, Roughness=0.7)
    fx = _n(nt, "ShaderNodeTexNoise", Scale=70.0, Detail=4.0)
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], fx.inputs["Vector"])
    sr = _ramp(nt, [(0.3, (1.0, 1.0, 1.0)), (0.7, (0.93 + stain * 0.04, 0.9 + stain * 0.03, 0.82 + stain * 0.03))], nz.outputs["Fac"])
    fr_ = _ramp(nt, [(0.6, (1.0, 1.0, 1.0)), (0.8, (0.86, 0.77, 0.58))], fx.outputs["Fac"])
    base = _mix(nt, "MULTIPLY")
    if image is not None:
        it = _n(nt, "ShaderNodeTexImage")
        it.image = image
        uv = _n(nt, "ShaderNodeUVMap")
        nt.links.new(uv.outputs["UV"], it.inputs["Vector"])
        nt.links.new(it.outputs["Color"], base.inputs[6])
    else:
        base.inputs[6].default_value = (*tint, 1)
    m2 = _mix(nt, "MULTIPLY")
    nt.links.new(sr.outputs["Color"], base.inputs[7])
    nt.links.new(base.outputs[2], m2.inputs[6])
    nt.links.new(fr_.outputs["Color"], m2.inputs[7])
    b = _n(nt, "ShaderNodeBsdfPrincipled", Roughness=rough)
    nt.links.new(m2.outputs[2], b.inputs["Base Color"])
    bump = _n(nt, "ShaderNodeBump", Strength=0.15, Distance=0.0004)
    nt.links.new(fx.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], b.inputs["Normal"])
    _out(nt, b)
    return m


def m_painted(name, col, rough=0.4, chip=(0.1, 0.07, 0.04), amount=0.5, metal=0.0):
    """Gloss paint chipped to what lies under it, along the arrises and in odd patches."""
    m, new = _newmat(name)
    if not new:
        return m
    nt = m.node_tree
    tc = _n(nt, "ShaderNodeTexCoord")
    n1 = _n(nt, "ShaderNodeTexNoise", Scale=45.0, Detail=7.0, Roughness=0.7)
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    e = _n(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    nt.links.new(edge_mask(nt, 0.003, 6.0), e.inputs[0])
    e.inputs[1].default_value = 1.4 * amount
    nt.links.new(n1.outputs["Fac"], e.inputs[2])
    sub = _n(nt, "ShaderNodeMath", operation="SUBTRACT")
    nt.links.new(e.outputs[0], sub.inputs[0])
    sub.inputs[1].default_value = 0.18
    r = _ramp(nt, [(0.5, (0.0,) * 3), (0.62, (1.0,) * 3)], sub.outputs[0])
    mx = _mix(nt)
    mx.inputs[6].default_value = (*col, 1)
    mx.inputs[7].default_value = (*chip, 1)
    nt.links.new(r.outputs["Color"], mx.inputs[0])
    b = _n(nt, "ShaderNodeBsdfPrincipled", Roughness=rough, Metallic=metal)
    nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    _out(nt, b)
    return m


def plain(name, col, rough=0.6, metal=0.0):
    return mats.plain(MPRE + name, col, rough, metal)


def image(name, arr):
    """A float RGBA image from a (h, w, 4) array."""
    im = bpy.data.images.get(MPRE + name)
    if im is not None:
        return im
    h, w = arr.shape[:2]
    im = bpy.data.images.new(MPRE + name, w, h, alpha=False)
    im.pixels.foreach_set(np.clip(arr, 0, 1).astype(np.float32).ravel())
    im.pack()
    return im


# ------------------------------------------------------------------------------------------------ the desk carcase
def woods():
    """0 the varnished faces, 1 plain inner stuff, 2 the plinth, scuffed by boots."""
    return [m_oak("oak_front", scratch=0.45, kick=0.9, rings=1.0, nicks=1.0, dents=0.9, dust=1.0, rub=1.0),
            m_oak("oak_inner", dark=(0.03, 0.017, 0.008), light=(0.085, 0.048, 0.022), dirt=0.9, wear=0.5, gloss=0.1, scratch=0.15, dust=0.6),
            m_oak("oak_plinth", wear=1.8, dirt=1.0, gloss=0.25, light=(0.07, 0.04, 0.018), scratch=0.7, kick=1.6, nicks=0.6, dents=0.7, dust=1.0)]


def fbox(mb, org, u, v, s0, s1, z0, z1, h0, h1, r=0.003, mat=0, grain=None, jit=0.0, seg=2):
    """A box given in a face frame: s along u, z along v, h out along n = u x v (h0 < h1)."""
    org, u, v = np.asarray(org, float), np.asarray(u, float), np.asarray(v, float)
    n = np.cross(u, v)
    a = org + u * s0 + v * z0 + n * h0
    b = org + u * s1 + v * z1 + n * h1
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    if grain is None:
        grain = 2 if abs(v[2]) > 0.5 and (z1 - z0) > (s1 - s0) else int(np.argmax(np.abs(u)))
    mb.box(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], r=r, seg=seg, mat=mat, grain=grain, jit=jit)


def panelled(mb, org, u, v, length, nb, rng, pil=0.12):
    """Two tiers of raised panels between flat pilasters on a face whose base plane (panel flats) is at org; the pilaster
    face stands 0.045 out of it. A plinth of two boards is below."""
    org, u, v = np.asarray(org, float), np.asarray(u, float), np.asarray(v, float)
    bay = (length - (nb + 1) * pil) / nb
    pitch = bay + pil
    tiers = [(0.30, 0.67), (0.75, 1.03)]
    prof = [(0.026, 0.033), (0.022, 0.0375), (0.014, 0.041), (0.006, 0.0405), (0.0, 0.036), (-0.003, 0.02), (-0.004, 0.007),
            (-0.03, 0.007), (-0.034, 0.013), (-0.052, 0.0235)]
    for k in range(nb + 1):
        s0 = k * pitch
        fbox(mb, org, u, v, s0, s0 + pil, 0.24, 1.165, -0.02, 0.045, r=0.0025, grain=2, jit=0.0003)
        fbox(mb, org, u, v, s0 - 0.01, s0 + pil + 0.01, 0.24, 0.30, -0.02, 0.054, r=0.003, grain=int(np.argmax(np.abs(u))))   # foot block
        fbox(mb, org, u, v, s0 - 0.008, s0 + pil + 0.008, 1.105, 1.165, -0.02, 0.056, r=0.0035, grain=int(np.argmax(np.abs(u))), mat=1)  # capital
        fbox(mb, org, u, v, s0 + 0.012, s0 + pil - 0.012, 1.075, 1.105, 0.045, 0.058, r=0.002, grain=int(np.argmax(np.abs(u))))
    for k in range(nb):
        a0 = k * pitch + pil
        a1 = a0 + bay
        for z0, z1 in ((0.24, 0.30), (0.67, 0.75), (1.03, 1.165)):
            fbox(mb, org, u, v, a0 - 0.002, a1 + 0.002, z0 + (0.0 if z0 > 0.3 else 0.0), z1, -0.02, 0.033, r=0.002, jit=0.0002)
        for z0, z1 in tiers:
            mb.loft(org, u, v, (a0, a1, z0, z1), prof, cap=True, grain=2)
        fbox(mb, org, u, v, a0, a1, 0.30, 1.03, -0.03, 0.002, r=0.0, mat=1)
        # the plinth: two boards, scuffed and out of line
        for z0, z1 in ((0.0, 0.098), (0.1, 0.19)):
            o = rng.uniform(-0.002, 0.004)
            fbox(mb, org, u, v, a0 - pil + 0.002, a1 + 0.003, z0, z1, -0.02, 0.066 + o, r=0.0045, mat=2, grain=int(np.argmax(np.abs(u))), jit=0.0006)
    s0 = nb * pitch
    for z0, z1 in ((0.0, 0.098), (0.1, 0.19)):
        fbox(mb, org, u, v, s0, s0 + pil, z0, z1, -0.02, 0.066, r=0.0045, mat=2, grain=int(np.argmax(np.abs(u))), jit=0.0006)


def carcase(col):
    mb = MB(woods(), seed=11)
    rng = np.random.default_rng(5)
    ez, ex = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    # public face (x0, facing west), the two ends
    u, v, n = frame((-1, 0, 0))
    panelled(mb, (X0 + 0.045, Y1, 0.0), u, v, L, 5, rng)
    u, v, n = frame((0, -1, 0))
    panelled(mb, (X0, Y0 + 0.045, 0.0), u, v, X1 - X0, 1, rng)
    u, v, n = frame((0, 1, 0))
    panelled(mb, (X1, Y1 - 0.045, 0.0), u, v, X1 - X0, 1, rng)
    # plinth cap moulding all round
    mb.loft((0, 0, 0.19), ex, np.array([0, 1.0, 0]), (X0 - 0.02, X1 + 0.02, Y0 - 0.02, Y1 + 0.02),
            [(0.0, 0.0), (0.0, 0.012), (-0.004, 0.02), (-0.012, 0.026), (-0.014, 0.034), (-0.012, 0.041), (-0.02, 0.05)], cap=False, mat=2, grain=1)
    # the frieze: a solid board 9 cm deep closing the carcase from the drawer rails up to the underside of the top along the whole
    # front, both ends and the clerk's side; a bead under it; the bed moulding above; and the dentils fixed to the frieze, touching
    # the moulding. Nothing can be seen through the desk from any side.
    zf0, zf1 = 1.165, 1.2565
    fx, fy0, fy1, fx1 = X0 + 0.004, Y0 + 0.004, Y1 - 0.004, X1 + 0.004          # the faces of the frieze
    mb.box(fx, X0 + 0.075, fy0, fy1, zf0, zf1, r=0.002, mat=0, grain=1)
    mb.box(fx, fx1, fy0, fy0 + 0.071, zf0, zf1, r=0.002, mat=0, grain=0)
    mb.box(fx, fx1, fy1 - 0.071, fy1, zf0, zf1, r=0.002, mat=0, grain=0)
    mb.box(X1 - 0.03, fx1, fy0, fy1, zf0, zf1, r=0.002, mat=0, grain=1)

    def band(pf, pe, z0, z1, r=0.0025):
        """A run of moulding round the carcase standing pf out of the front face and pe out of the ends and the clerk's side."""
        mb.box(fx - pf, X0 + 0.075, fy0 - pe, fy1 + pe, z0, z1, r=r, mat=0, grain=1)
        mb.box(fx - pf, fx1 + pe, fy0 - pe, fy0 + 0.071, z0, z1, r=r, mat=0, grain=0)
        mb.box(fx - pf, fx1 + pe, fy1 - 0.071, fy1 + pe, z0, z1, r=r, mat=0, grain=0)
        mb.box(X1 - 0.03, fx1 + pe, fy0 - pe, fy1 + pe, z0, z1, r=r, mat=0, grain=1)

    band(0.010, 0.010, zf0, zf0 + 0.014, r=0.004)                                # the bead under the dentils
    band(0.014, 0.014, 1.2055, 1.2195)                                           # the bed moulding, three steps, the top one under the slab
    band(0.024, 0.018, 1.2195, 1.2385)
    band(0.034, 0.021, 1.2385, zf1)
    GAPS.append(("frieze top into the slab underside (1.255)", (1.255 - zf1) * 1000, (1.255 - zf1) * 1000))
    GAPS.append(("dentils embedded in the frieze / overlap into the bed moulding above", -4.0, (1.2055 - 1.2058) * 1000))
    DW, DP, DH, DPROUD = 0.018, 0.030, (1.18, 1.2058), 0.012                      # dentils: 18 mm wide, 30 mm pitch, 12 mm proud of the frieze
    s = 0.020
    while s + DW < L - 0.012:
        w = DW + rng.uniform(-0.0006, 0.0006)
        fbox(mb, (X0 + 0.045, Y1, 0.0), np.array([0, -1.0, 0]), ez, s, s + w, DH[0], DH[1], 0.045 - (fx - X0) - 0.004, 0.045 - (fx - X0) + DPROUD, r=0.0004, seg=1, grain=1, jit=0.0002)
        s += DP
    for yy, nn in ((fy0, -1), (fy1, 1)):
        for xx in np.arange(X0 + 0.02, X1 - 0.02, DP):
            lo, hi = (yy - DPROUD, yy + 0.004) if nn < 0 else (yy - 0.004, yy + DPROUD)
            mb.box(xx, xx + DW, lo, hi, DH[0], DH[1], r=0.0004, seg=1, grain=0, jit=0.0002)
    # back boards of the knee spaces and the east pedestals
    for k in range(20):
        yy0 = Y0 + 0.06 + k * (L - 0.12) / 20
        mb.box(X0 + 0.065, X0 + 0.088, yy0 + 0.002, yy0 + (L - 0.12) / 20 - 0.002, 0.23, 1.165, r=0.002, mat=1, grain=2, jit=0.0003)
    mb.box(X0 + 0.065, X1, Y0 + 0.06, Y1 - 0.06, 0.205, 0.235, r=0.003, mat=2, grain=1)
    seg = L / 5
    for j in range(5):
        y0, y1 = Y0 + seg * j, Y0 + seg * (j + 1)
        if j % 2 == 0:
            pedestal(mb, y0, y1, rng, j)
        else:
            mb.box(X0 + 0.088, X1 - 0.02, y0 + 0.03, y1 - 0.03, 0.235, 0.255, r=0.002, mat=2, grain=0)   # knee-hole kick board
            mb.tube([(1.99, y0 + 0.015, 0.40), (1.99, y1 - 0.015, 0.40)], 0.021, sides=16, mat=0, grain=1)  # a turned foot rail
    # corbels under the overhang of the top, one at each pedestal side
    for j in range(6):
        yy = Y0 + seg * j + (0.0 if j == 0 else (-0.04 if j == 5 else -0.02))
        mb.poly(np.array([0, yy, 0.0]), ex, ez, [(X1, 1.255), (2.395, 1.255), (2.395, 1.232), (2.35, 1.205), (2.28, 1.185), (2.2, 1.172), (X1, 1.165)],
                0.04, mat=0, grain=0, r=0.002)
    # the apron of the top and the slab
    SL = (X0 - 0.06, 2.42, Y0 - 0.02, Y1 + 0.02)
    mb.box(SL[0], SL[1], SL[2], SL[3], 1.255, 1.32, r=0.006, mat=0, grain=1, jit=0.0004)
    mb.loft((0, 0, 1.255), ex, np.array([0, 1.0, 0]), (SL[0], SL[1], SL[2], SL[3]), [(0.0, 0.0), (0.0, 0.01), (-0.006, 0.02), (-0.014, 0.03), (-0.022, 0.04), (-0.028, 0.05)], cap=False, mat=0, grain=1)
    # a few boot knocks on the plinth caps
    return mb.build(col, "Carcase")


def pedestal(mb, y0, y1, rng, j):
    """Three drawers in a pedestal on the clerk's side (east face x = X1); the pulls are added in fittings()."""
    u, v = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    org = np.array([X1, 0.0, 0.0])
    mb.box(X0 + 0.088, X1 - 0.002, y0 + 0.02, y1 - 0.02, 0.22, 1.165, r=0.002, mat=1, grain=2)
    fbox(mb, org, u, v, y0, y0 + 0.07, 0.22, 1.165, -0.03, 0.008, r=0.003, grain=2, jit=0.0003)
    fbox(mb, org, u, v, y1 - 0.07, y1, 0.22, 1.165, -0.03, 0.008, r=0.003, grain=2, jit=0.0003)
    for z0, z1 in ((0.22, 0.30), (0.56, 0.58), (0.84, 0.86), (1.14, 1.165)):
        fbox(mb, org, u, v, y0 + 0.06, y1 - 0.06, z0, z1, -0.03, 0.008, r=0.002, grain=1)
    prof = [(0.0, 0.0), (0.0, 0.0105), (-0.004, 0.0125), (-0.014, 0.0135), (-0.018, 0.0125)]
    for i, (z0, z1) in enumerate(((0.30, 0.56), (0.58, 0.84), (0.86, 1.14))):
        rr = np.random.default_rng(100 * j + i)
        a0 = y0 + 0.072 + rr.uniform(0, 0.0015)
        a1 = y1 - 0.072 - rr.uniform(0, 0.0015)
        z0, z1 = z0 + 0.002, z1 - 0.002 - rr.uniform(0, 0.0012)
        mb.loft(org, u, v, (a0, a1, z0, z1), prof, cap=True, grain=1)
        fbox(mb, org, u, v, a0, a1, z0, z1, -0.025, 0.0004, r=0.0015, grain=1)


# ------------------------------------------------------------------------------------------------ the top: ledge, slope, gallery
def top(col):
    mb = MB(woods(), seed=21)
    ex, ey, ez = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    YS0, YS1 = -2.30, 2.10
    mb.box(1.76, 1.80, YS0, YS1, 1.32, 1.52, r=0.004, grain=1, jit=0.0003)
    mb.loft((0, 0, 1.52), ex, ey, (1.77, 1.79, YS0 + 0.012, YS1 - 0.012), [(0.012, 0.0), (0.012, 0.003), (0.008, 0.008), (0.0, 0.011)], cap=True, grain=1)
    mb.box(2.36, 2.42, YS0, YS1, 1.32, 1.385, r=0.012, grain=1, jit=0.0003)
    for y0 in (YS0, YS1 - 0.03):
        mb.poly(np.array([0, y0, 0.0]), ex, ez, [(1.76, 1.32), (2.42, 1.32), (2.42, 1.385), (2.36, 1.385), (2.36, 1.36), (1.80, 1.51), (1.76, 1.52)], 0.03, grain=0, r=0.003)
    # gallery rails with turned balusters at both ends
    bal = [(0.0, 0.0), (0.013, 0.0), (0.016, 0.006), (0.0115, 0.016), (0.011, 0.03), (0.0195, 0.048), (0.0125, 0.068), (0.0105, 0.082), (0.0155, 0.098), (0.0125, 0.108), (0.0, 0.108)]
    for yc in (YS0 - 0.075, YS1 + 0.075):
        mb.box(1.575, 2.405, yc - 0.022, yc + 0.022, 1.32, 1.345, r=0.004, grain=0, jit=0.0003)
        mb.box(1.575, 2.405, yc - 0.024, yc + 0.024, 1.455, 1.49, r=0.007, grain=0, jit=0.0004)
        for i in range(7):
            with mb.at(np.array([[1, 0, 0, 1.655 + i * 0.1], [0, 1, 0, yc], [0, 0, 1, 1.345], [0, 0, 0, 1.0]])):
                mb.lathe([(r * (1 + 0.04 * math.sin(i * 1.3)), z) for r, z in bal], sides=18, wob=0.0006)
        for xp in (1.60, 2.38):
            mb.box(xp - 0.025, xp + 0.025, yc - 0.025, yc + 0.025, 1.32, 1.50, r=0.005, grain=2, jit=0.0004)
            with mb.at(np.array([[1, 0, 0, xp], [0, 1, 0, yc], [0, 0, 1, 1.50], [0, 0, 0, 1.0]])):
                mb.lathe([(0.0, 0.0), (0.02, 0.0), (0.0255, 0.012), (0.026, 0.026), (0.02, 0.04), (0.009, 0.05), (0.0, 0.053)], sides=24, wob=0.0004)
    return mb.build(col, "Top")


def leather_slope(col):
    L_ = m_leather("leather_green", (0.025, 0.075, 0.042), (0.07, 0.1, 0.06), rough=0.55)
    gilt = brass()
    mb = MB([L_, gilt], seed=41, uvname="UVMap")
    ya, yb = -2.27, 2.07
    xa, xb = 1.80, 2.36
    pr = np.random.default_rng(3)
    ph = pr.uniform(0, 6.28, (6, 2))

    def fn(U, V):
        y = ya + (yb - ya) * U
        x = xa + (xb - xa) * V
        edge = np.minimum.reduce([U * (yb - ya), (1 - U) * (yb - ya), V * (xb - xa), (1 - V) * (xb - xa)])
        tuck = -0.012 * np.exp(-edge / 0.006)
        w = 0.0009 * np.sin(y * 2.3 + ph[0, 0]) * np.sin(x * 9 + ph[0, 1]) + 0.0007 * np.sin(y * 11 + x * 5 + ph[1, 0]) + 0.0004 * np.sin(y * 37 + ph[2, 0]) * np.sin(x * 29 + ph[2, 1])
        return np.stack([x, y, slope_z(x) + w + tuck - 0.002], -1)

    mb.surf(fn, 200, 36, mat=0, uvfn=lambda U, V: np.stack([U, V], -1))
    # tooled gilt border and a fillet inside it
    for inset, wd in ((0.035, 0.0035), (0.05, 0.0014)):
        xs0, xs1, ys0, ys1 = xa + inset, xb - inset, ya + inset, yb - inset
        for (p0, p1) in (((xs0, ys0), (xs0, ys1)), ((xs1, ys0), (xs1, ys1)), ((xs0, ys0), (xs1, ys0)), ((xs0, ys1), (xs1, ys1))):
            pts = []
            for t in np.linspace(0, 1, 40 if abs(p1[1] - p0[1]) > 0.1 else 8):
                x = p0[0] + (p1[0] - p0[0]) * t
                y = p0[1] + (p1[1] - p0[1]) * t
                pts.append((x, y, slope_z(x) + 0.0006 + 0.0004 * math.sin(7 * y)))
            mb.tube(pts, wd / 2, sides=4, mat=1, cap=False, flat=(1.0, 0.35))

    def wear(co):
        x, y = co[:, 0], co[:, 1]
        arm = np.clip((x - 2.05) / 0.25, 0, 1) ** 1.3
        work = np.exp(-((y - 0.2) / 1.1) ** 2)
        rub = 0.5 + 0.5 * np.sin(y * 3.1 + 1.0) * np.sin(x * 4.7)
        return np.clip(0.15 + 0.55 * arm * work + 0.2 * rub * work, 0, 1)

    return mb.build(col, "Leather", attrs={"wear": wear}, sharp=80)


def brass_fittings(col):
    mb = MB([brass()], seed=31, uvname="UVMap")
    pil = 0.12
    bay = (L - 6 * pil) / 5
    pitch = bay + pil
    ys = [Y1 - (pil / 2 + k * pitch) for k in range(6)]
    xr, zr = X0 - 0.083, 0.95
    ya, yb = ys[4] - 0.25, ys[1] + 0.25
    mb.tube([(xr, ya, zr), (xr, yb, zr)], 0.0165, sides=18, mat=0, grain=1)
    for yy, d in ((ya, -1), (yb, 1)):
        with mb.at(mat4((xr, yy, zr), (1, 0, 0), (0, d, 0))):
            mb.lathe([(0.0, 0.0), (0.019, 0.0), (0.023, 0.01), (0.021, 0.024), (0.012, 0.034), (0.0, 0.037)], sides=20)
    for yy in (ys[1], (ys[2] + ys[3]) / 2, ys[4]):
        with mb.at(mat4((X0 + 0.0005, yy, zr), (0, -1, 0), (-1, 0, 0))):
            mb.lathe([(0.0, 0.0), (0.03, 0.0), (0.032, 0.003), (0.027, 0.0085), (0.0, 0.0105)], sides=24)   # rose on the face
        mb.tube([(X0 - 0.004, yy, zr - 0.075), (X0 - 0.03, yy, zr - 0.07), (X0 - 0.06, yy, zr - 0.045), (X0 - 0.078, yy, zr - 0.012), (xr, yy, zr - 0.0165)], 0.0085, sides=10, mat=0)
        mb.tube([(X0 - 0.004, yy, zr - 0.075), (X0 + 0.0, yy, zr - 0.02)], 0.011, sides=10, mat=0)
        with mb.at(mat4((xr, yy - 0.016, zr), (1, 0, 0), (0, 1, 0))):
            mb.lathe([(0.0, 0.0), (0.0225, 0.0), (0.0235, 0.004), (0.0235, 0.028), (0.0225, 0.032), (0.0, 0.032)], sides=22)
    # the cup pulls and escutcheons on the clerk's side drawers
    seg = L / 5
    for j in (0, 2, 4):
        yc = Y0 + seg * j + seg / 2
        for i, (za, zb) in enumerate(((0.302, 0.558), (0.582, 0.838), (0.862, 1.138))):
            zc = (za + zb) / 2 + 0.02
            mb.box(X1 + 0.0125, X1 + 0.0175, yc - 0.045, yc + 0.045, zc - 0.022, zc + 0.022, r=0.0022, mat=0, grain=1)
            with mb.at(mat4((X1 + 0.0175, yc, zc + 0.012), (1, 0, 0), (0, 0, 1))):
                mb.lathe([(0.0, -0.022), (0.012, -0.0205), (0.021, -0.0135), (0.0265, -0.003), (0.0275, 0.012), (0.0255, 0.012), (0.0245, -0.002), (0.019, -0.0115), (0.011, -0.0185), (0.0, -0.0195)],
                         sides=20, a0=-math.pi / 2, a1=math.pi / 2)
            if i == 2:
                mb.box(X1 + 0.0125, X1 + 0.016, yc + 0.07, yc + 0.095, zc - 0.034, zc - 0.006, r=0.002, mat=0, grain=1)
                with mb.at(mat4((X1 + 0.0161, yc + 0.0825, zc - 0.02), (1, 0, 0), (0, 0, 1))):
                    mb.lathe([(0.0, 0.0), (0.0105, 0.0), (0.0105, 0.0014), (0.0, 0.0014)], sides=16, mat=0)
    return mb.build(col, "Brass")


# ------------------------------------------------------------------------------------------------ books
def slope_M(x, y, yaw=0.0, lift=None):
    """Frame on the slope at (x, y); by default its base plane is the leather there (sunk 0.4 mm so it rests, never floats)."""
    if lift is None:
        lift = float(leather_dz(x, y)) - 0.0004
    M = mat4((x, y, slope_z(x) + lift), (math.cos(SLOPE_A), 0, -math.sin(SLOPE_A)), (math.sin(SLOPE_A), 0, math.cos(SLOPE_A)))
    return M @ rotz(yaw)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def page_uv(p):
    return np.stack([p[:, 2] * 1.0, p[:, 0] + p[:, 1]], -1)


def ledger(mb, w, h, t, LEA, PAGE, GILT, rng, label=None, jit=0.0007, flip=True):
    """A shut ledger lying in its local frame: spine at x = 0 running along y, width w along x, thickness t along z."""
    cb = 0.0055
    mb.box(-0.004, w + 0.008, 0.0, h, 0.0, cb, r=0.0025, mat=LEA, grain=1, jit=jit)
    mb.box(-0.004, w + 0.008 - rng.uniform(0, 0.002), 0.0, h, t - cb, t, r=0.0025, mat=LEA, grain=1, jit=jit)
    mb.box(0.006, w - 0.002, 0.005, h - 0.005, cb, t - cb, r=0.0008, seg=1, mat=PAGE, uvf=page_uv, jit=0.0002)
    r_ = t / 2
    mb.surf(lambda U, V: np.stack([-0.004 - r_ * 0.9 * np.cos(-math.pi / 2 + math.pi * V), h * U, r_ + r_ * np.sin(-math.pi / 2 + math.pi * V)], -1), 10, 12, mat=LEA, flip=True)
    # gilt tooling pressed into the spine: fillets 1 mm wide, standing 0.2 mm proud of the leather, two close lines per band
    th = np.linspace(-math.pi / 2 + 0.12, math.pi / 2 - 0.12, 18)
    for yb in (0.1 * h, 0.22 * h, 0.78 * h, 0.9 * h):
        for dy in (-0.0028, 0.0028):
            mb.tube([(-0.004 - r_ * 0.9 * math.cos(a), yb + dy, r_ + r_ * math.sin(a)) for a in th], 0.00055, sides=6, mat=GILT, cap=False, flat=(1.0, 0.3))
    if label:
        # the label reads head to tail along the spine, upright for a clerk standing on the spine side (flip turns it 180 degrees)
        ex_ = (0, -1, 0) if flip else (0, 1, 0)
        with mb.at(mat4((-0.004 - r_ * 0.9 - 0.0008, h * 0.5, r_), ex_, (-1, 0, 0))):
            mb.box(-h * 0.17, h * 0.17, -r_ * 0.62, r_ * 0.62, -0.0007, 0.0007, r=0.0004, seg=1, mat=LEA if LEA != 1 else 2, grain=1)
        with mb.at(mat4((-0.004 - r_ * 0.9 - 0.0016, h * 0.5, r_), ex_, (-1, 0, 0))):
            mb.text(label, size=min(0.009, r_ * 0.75), depth=0.0004, mat=GILT)


def charge_book(col):
    imgL, imgR, imgR2 = ledger_page("page_L", -1, 7), ledger_page("page_R", 1, 8), ledger_page("page_R2", 1, 9, fill=0.6)
    cover = m_leather("leather_book", (0.03, 0.016, 0.011), (0.13, 0.08, 0.055), rough=0.5, grain=300, use_wear=False)
    ms = [cover, m_paper("page_L", image=imgL), m_paper("page_R", image=imgR), m_paper("page_R2", image=imgR2), m_stripes("page_edge", (0.74, 0.71, 0.62), (0.5, 0.46, 0.38)),
          plain("ribbon", (0.3, 0.035, 0.03), 0.6), brass()]
    mb = MB(ms, seed=51, uvname="UVMap")
    z0, TL, TR = 0.008, 0.020, 0.030

    def ztop(y, T):
        yy = np.abs(y)
        return z0 + T - 0.011 * np.exp(-yy / 0.045) + 0.004 * (yy / 0.36) ** 2

    def bow(x):
        return -0.0016 * (x / 0.23) ** 2

    def lift(x, y, a):
        return a * np.exp(-(((x - 0.23) ** 2 + (y - 0.36) ** 2) / 0.0018)) + 0.3 * a * np.exp(-(((x + 0.23) ** 2 + (y - 0.36) ** 2) / 0.0012))

    Mcb = slope_M(2.07, -0.55, math.radians(2.0))
    gap("open charge book cover corners", Mcb, [(-0.242, -0.376, 0), (0.242, -0.376, 0), (-0.242, 0.376, 0), (0.242, 0.376, 0)])
    with mb.at(Mcb):
        mb.box(-0.242, 0.242, -0.376, -0.004, 0.0, z0, r=0.003, mat=0, grain=1, jit=0.0006)
        mb.box(-0.242, 0.242, 0.004, 0.376, 0.0, z0, r=0.003, mat=0, grain=1, jit=0.0006)
        mb.box(-0.242, 0.242, -0.006, 0.006, 0.0, 0.0045, r=0.002, mat=0, grain=1)
        # the pages: a curved sheet on each side, the right one with a lifted corner
        mb.surf(lambda U, V: np.stack([-0.23 + 0.46 * U, 0.003 + 0.357 * V, ztop(0.003 + 0.357 * V, TR) + bow(-0.23 + 0.46 * U) - 0.0015 - 0.3 * lift(-0.23 + 0.46 * U, 0.003 + 0.357 * V, 0.03)], -1),
                80, 50, mat=3, uvfn=lambda U, V: np.stack([V, 1 - U], -1))
        mb.surf(lambda U, V: np.stack([-0.23 + 0.46 * U, 0.003 + 0.357 * V, ztop(0.003 + 0.357 * V, TR) + bow(-0.23 + 0.46 * U) + lift(-0.23 + 0.46 * U, 0.003 + 0.357 * V, 0.034)], -1),
                80, 50, mat=2, uvfn=lambda U, V: np.stack([V, 1 - U], -1))
        mb.surf(lambda U, V: np.stack([-0.23 + 0.46 * U, -0.003 - 0.357 * V, ztop(-0.003 - 0.357 * V, TL) + bow(-0.23 + 0.46 * U) + lift(-0.23 + 0.46 * U, 0.003 + 0.357 * V, 0.0) ], -1),
                80, 50, mat=1, flip=True, uvfn=lambda U, V: np.stack([1 - V, 1 - U], -1))
        # the block's sides, finely lined
        for sgn, T in ((1, TR), (-1, TL)):
            yy = sgn * 0.36
            mb.surf(lambda U, V: np.stack([-0.23 + 0.46 * U + 0 * V, yy + 0 * U, (z0 + (ztop(yy, T) + bow(-0.23 + 0.46 * U) - z0) * (1 - V))], -1), 40, 4, mat=4,
                    flip=(sgn < 0), uvfn=lambda U, V: np.stack([(1 - V) * 0.04, U * 0.46], -1))
            ys_ = lambda U: sgn * (0.003 + 0.357 * U)
            mb.surf(lambda U, V: np.stack([-0.23 + 0 * U, ys_(U), z0 + (ztop(ys_(U), T) + bow(-0.23) - z0) * (1 - V)], -1), 50, 4, mat=4, flip=(sgn < 0),
                    uvfn=lambda U, V: np.stack([(1 - V) * 0.04, U * 0.357], -1))
            mb.surf(lambda U, V: np.stack([0.23 + 0 * U, ys_(U), z0 + (ztop(ys_(U), T) + bow(0.23) - z0) * V], -1), 50, 4, mat=4, flip=(sgn < 0),
                    uvfn=lambda U, V: np.stack([V * 0.04, U * 0.357], -1))
        rib = lambda U, V: np.stack([0.17 + 0.2 * U, 0.032 + (V - 0.5) * 0.011 + 0.004 * np.sin(U * 8.5), 0.0016 + (ztop(0.03, TR) + bow(0.17 + 0.2 * U) + 0.0014 - 0.0016) * (1 - smoothstep(0.215, 0.255, 0.17 + 0.2 * U))], -1)
        mb.surf(rib, 40, 3, mat=5)
    return mb.build(col, "ChargeBook", sharp=70)


# ------------------------------------------------------------------------------------------------ the whole
def build(col, spec):
    global LIGHTS
    LIGHTS = []
    del GAPS[:]
    carcase(col)
    top(col)
    leather_slope(col)
    brass_fittings(col)
    charge_book(col)
    shelf_books(col)
    slope_ledgers(col)
    desk_things(col)
    ledge_things(col)
    pigeonholes(col, spec)
    telegraph(col, spec)
    # gaps: each thing standing on the leather, in mm above (+) or into (-) the leather; the rest are by construction
    spots = [g for g in GAPS if g[0].startswith("ink spot")]
    for label, lo, hi in [g for g in GAPS if not g[0].startswith("ink spot")] + ([("ink spots (%d)" % len(spots), min(g[1] for g in spots), max(g[2] for g in spots))] if spots else []):
        print(f"PART STATS gap {label}: {lo:+.2f} .. {hi:+.2f} mm")


# ------------------------------------------------------------------------------------------------ drawn things: handwriting, rules
class Canvas:
    """Ink on paper drawn with soft anti-aliased strokes; a (h, w) coverage array."""

    def __init__(self, w, h):
        self.w, self.h, self.a = w, h, np.zeros((h, w), np.float32)

    def seg(self, p0, p1, r=1.2, k=1.0):
        x0, y0 = p0
        x1, y1 = p1
        xa, xb = int(max(0, min(x0, x1) - r - 2)), int(min(self.w, max(x0, x1) + r + 3))
        ya, yb = int(max(0, min(y0, y1) - r - 2)), int(min(self.h, max(y0, y1) + r + 3))
        if xb <= xa or yb <= ya:
            return
        xs, ys = np.arange(xa, xb)[None, :], np.arange(ya, yb)[:, None]
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((xs - x0) * dx + (ys - y0) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
        d = np.hypot(xs - (x0 + t * dx), ys - (y0 + t * dy))
        v = np.clip(r + 0.6 - d, 0, 1) * k
        sub = self.a[ya:yb, xa:xb]
        np.maximum(sub, v, out=sub)

    def line(self, pts, r=1.2, k=1.0):
        for p, q in zip(pts[:-1], pts[1:]):
            self.seg(p, q, r, k)

    def arc(self, c, rad, a0, a1, r=1.2, k=1.0, n=18):
        t = np.linspace(a0, a1, n)
        self.line([(c[0] + rad * math.cos(a), c[1] + rad * math.sin(a)) for a in t], r, k)

    def disc(self, c, rad, k=1.0):
        xa, xb, ya, yb = int(max(0, c[0] - rad - 2)), int(min(self.w, c[0] + rad + 3)), int(max(0, c[1] - rad - 2)), int(min(self.h, c[1] + rad + 3))
        xs, ys = np.arange(xa, xb)[None, :], np.arange(ya, yb)[:, None]
        v = np.clip(rad + 0.6 - np.hypot(xs - c[0], ys - c[1]), 0, 1) * k
        sub = self.a[ya:yb, xa:xb]
        np.maximum(sub, v, out=sub)


_LET = {
    "n": [(0, 0.0), (0.02, 0.8), (0.12, 0.45), (0.38, 0.95), (0.66, 0.85), (0.7, 0.0)],
    "m": [(0, 0.0), (0.02, 0.8), (0.1, 0.45), (0.3, 0.95), (0.45, 0.6), (0.62, 0.95), (0.84, 0.85), (0.88, 0.0)],
    "u": [(0, 0.9), (0.06, 0.15), (0.3, 0.0), (0.55, 0.3), (0.62, 0.95), (0.7, 0.0)],
    "o": [(0.5, 0.95), (0.1, 0.8), (0.0, 0.4), (0.25, 0.0), (0.6, 0.15), (0.62, 0.7), (0.4, 0.95)],
    "e": [(0.0, 0.4), (0.5, 0.6), (0.4, 0.95), (0.1, 0.8), (0.05, 0.25), (0.35, 0.0), (0.6, 0.1)],
    "a": [(0.6, 0.85), (0.15, 0.85), (0.0, 0.4), (0.2, 0.0), (0.55, 0.3), (0.6, 0.9), (0.62, 0.0)],
    "i": [(0.0, 0.0), (0.05, 0.9), (0.15, 0.0)],
    "r": [(0.0, 0.0), (0.04, 0.9), (0.1, 0.5), (0.3, 0.95), (0.5, 0.8)],
    "s": [(0.5, 0.85), (0.1, 0.9), (0.1, 0.55), (0.5, 0.4), (0.5, 0.05), (0.0, 0.05)],
    "l": [(0.0, 0.0), (0.1, 0.9), (0.3, 1.9), (0.1, 1.7), (0.05, 0.9), (0.2, 0.0)],
    "t": [(0.0, 0.0), (0.12, 1.1), (0.1, 1.4), (0.1, 0.2), (0.4, 0.0)],
    "d": [(0.55, 0.8), (0.1, 0.85), (0.0, 0.3), (0.3, 0.0), (0.55, 0.3), (0.55, 1.9), (0.7, 1.7), (0.6, 0.0)],
    "h": [(0.0, 0.0), (0.1, 1.9), (0.0, 1.0), (0.1, 0.5), (0.38, 0.9), (0.6, 0.5), (0.58, 0.0)],
    "g": [(0.55, 0.85), (0.1, 0.8), (0.0, 0.4), (0.3, 0.0), (0.55, 0.4), (0.55, -0.5), (0.3, -0.9), (0.0, -0.5)],
    "B": [(0.0, 0.0), (0.0, 1.8), (0.5, 1.7), (0.4, 1.0), (0.0, 0.95), (0.6, 0.7), (0.4, 0.0), (0.0, 0.0)],
    "W": [(0.0, 1.8), (0.15, 0.0), (0.4, 1.2), (0.65, 0.0), (0.85, 1.8)],
    "J": [(0.2, 1.8), (0.6, 1.8), (0.4, 0.2), (0.0, -0.3)],
}


def _chaikin(p, n=2):
    p = np.asarray(p, float)
    for _ in range(n):
        q = np.empty((len(p) * 2 - 2, 2))
        q[0::2], q[1::2] = 0.75 * p[:-1] + 0.25 * p[1:], 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.vstack([p[:1], q, p[-1:]])
    return p


def hand_word(cv, x, y, length, h, rng, r=1.15, k=1.0):
    """A word in a clerk's slanting hand, letter by letter (n m u o e a i r s l t d h g) joined along the baseline."""
    keys = list("nnmuoeeaiirsltdhg")
    if rng.random() < 0.3:
        keys = ["B", "W", "J"] + keys[:4]
    cx, slant = x, rng.uniform(0.2, 0.38)
    prev = None
    while cx < x + length - h * 0.5:
        ch = keys[rng.integers(len(keys))]
        if cx > x + h * 0.3 and ch in "BWJ":
            ch = "e"
        w = h * rng.uniform(0.55, 0.8)
        pts = _chaikin([(px * w, -py * h * 0.6 * rng.uniform(0.92, 1.08)) for px, py in _LET[ch]], 2)
        pts = pts + np.array([cx, y]) + np.stack([-pts[:, 1] * slant, np.zeros(len(pts))], -1)
        if prev is not None:
            cv.line([prev, tuple(pts[0])], r * 0.8, k * 0.85)
        cv.line([tuple(p) for p in pts], r, k)
        prev = tuple(pts[-1])
        cx += w * rng.uniform(0.95, 1.2)
    if rng.random() < 0.15:
        cv.line([(x, y + h * 0.2), (cx, y + h * 0.18 + rng.normal(0, 1))], r * 0.7, k * 0.8)


def hand_line(cv, x0, x1, y, rng, h=12.0, r=1.15, fill=0.9):
    x = x0 + rng.uniform(0, 5)
    k0 = rng.uniform(0.65, 1.0)
    while x < x1 - 14:
        wl = min(rng.uniform(22, 86), x1 - x - 4)
        if wl < 12:
            break
        hand_word(cv, x, y, wl, h * rng.uniform(0.85, 1.1), rng, r, k0 * rng.uniform(0.82, 1.0))
        x += wl + rng.uniform(7, 13)
        if rng.random() > fill:
            break


# single-stroke italic clerk's hand. y up: baseline 0, x-height 0.5, ascender 1.0, descender -0.45. (strokes, dots/crossbars)
_SCRIPT = {}


def _glyph(ch, w, main, extra=(), nojoin=False):
    _SCRIPT[ch] = (w, [main] if isinstance(main[0], tuple) else main, list(extra), nojoin)


_glyph("a", 0.62, [(0.46, 0.40), (0.30, 0.50), (0.12, 0.43), (0.04, 0.22), (0.13, 0.04), (0.30, 0.05), (0.45, 0.24), (0.47, 0.50), (0.47, 0.08), (0.60, 0.0)])
_glyph("b", 0.56, [(0.03, 1.0), (0.05, 0.5), (0.05, 0.0), (0.07, 0.25), (0.22, 0.47), (0.42, 0.42), (0.52, 0.22), (0.4, 0.03), (0.2, 0.03), (0.07, 0.14), (0.2, 0.06), (0.5, 0.05)])
_glyph("c", 0.48, [(0.46, 0.42), (0.3, 0.50), (0.1, 0.42), (0.04, 0.22), (0.12, 0.04), (0.3, 0.03), (0.46, 0.08)])
_glyph("d", 0.62, [(0.46, 0.40), (0.30, 0.50), (0.12, 0.43), (0.04, 0.22), (0.13, 0.04), (0.30, 0.05), (0.45, 0.24), (0.50, 0.6), (0.52, 1.0), (0.5, 0.5), (0.49, 0.08), (0.62, 0.0)])
_glyph("e", 0.5, [(0.05, 0.24), (0.3, 0.28), (0.46, 0.38), (0.36, 0.50), (0.14, 0.46), (0.04, 0.24), (0.12, 0.04), (0.3, 0.03), (0.48, 0.1)])
_glyph("f", 0.52, [(0.5, 0.95), (0.38, 1.0), (0.26, 0.85), (0.24, 0.4), (0.2, -0.2), (0.1, -0.42), (0.0, -0.3), (0.12, -0.1), (0.24, 0.0), (0.42, 0.08)], [[(0.04, 0.5), (0.42, 0.5)]])
_glyph("g", 0.56, [(0.46, 0.40), (0.30, 0.50), (0.12, 0.43), (0.04, 0.22), (0.13, 0.04), (0.30, 0.05), (0.45, 0.24), (0.47, 0.50), (0.46, -0.2), (0.36, -0.45), (0.15, -0.45), (0.04, -0.32)], nojoin=True)
_glyph("h", 0.58, [(0.03, 1.0), (0.05, 0.5), (0.05, 0.0), (0.06, 0.3), (0.2, 0.5), (0.38, 0.45), (0.46, 0.28), (0.46, 0.0), (0.58, 0.05)])
_glyph("i", 0.32, [(0.05, 0.5), (0.08, 0.2), (0.2, 0.0), (0.32, 0.06)], [[(0.1, 0.72), (0.11, 0.74)]])
_glyph("j", 0.3, [(0.2, 0.5), (0.2, -0.2), (0.1, -0.42), (0.0, -0.38)], [[(0.2, 0.72), (0.21, 0.74)]], nojoin=True)
_glyph("k", 0.52, [(0.03, 1.0), (0.05, 0.0), (0.05, 0.18), (0.2, 0.3), (0.42, 0.5), (0.2, 0.3), (0.3, 0.22), (0.5, 0.0)])
_glyph("l", 0.4, [(0.05, 0.0), (0.2, 0.55), (0.32, 1.0), (0.24, 0.95), (0.1, 0.5), (0.12, 0.1), (0.28, 0.0), (0.4, 0.05)])
_glyph("m", 0.8, [(0.02, 0.5), (0.05, 0.0), (0.06, 0.3), (0.17, 0.5), (0.3, 0.42), (0.32, 0.0), (0.33, 0.3), (0.45, 0.5), (0.6, 0.42), (0.62, 0.0), (0.76, 0.05)])
_glyph("n", 0.56, [(0.02, 0.5), (0.05, 0.0), (0.06, 0.3), (0.2, 0.5), (0.38, 0.42), (0.42, 0.0), (0.55, 0.05)])
_glyph("o", 0.5, [(0.28, 0.5), (0.1, 0.42), (0.03, 0.22), (0.12, 0.04), (0.3, 0.03), (0.43, 0.2), (0.38, 0.42), (0.28, 0.5), (0.4, 0.3), (0.5, 0.05)])
_glyph("p", 0.54, [(0.05, 0.5), (0.06, -0.5), (0.05, 0.2), (0.2, 0.47), (0.4, 0.42), (0.5, 0.22), (0.38, 0.04), (0.2, 0.04), (0.06, 0.14)], nojoin=True)
_glyph("q", 0.56, [(0.46, 0.40), (0.30, 0.50), (0.12, 0.43), (0.04, 0.22), (0.13, 0.04), (0.30, 0.05), (0.45, 0.24), (0.47, 0.50), (0.48, -0.5), (0.58, -0.4)], nojoin=True)
_glyph("r", 0.42, [(0.02, 0.5), (0.05, 0.0), (0.06, 0.3), (0.2, 0.5), (0.38, 0.5)])
_glyph("s", 0.46, [(0.42, 0.45), (0.26, 0.5), (0.1, 0.42), (0.14, 0.3), (0.32, 0.24), (0.44, 0.12), (0.32, 0.02), (0.08, 0.06), (0.4, 0.12)])
_glyph("t", 0.44, [(0.2, 0.85), (0.15, 0.2), (0.25, 0.0), (0.42, 0.06)], [[(0.02, 0.52), (0.4, 0.52)]])
_glyph("u", 0.58, [(0.02, 0.5), (0.04, 0.15), (0.18, 0.02), (0.34, 0.1), (0.42, 0.5), (0.42, 0.1), (0.46, 0.0), (0.58, 0.05)])
_glyph("v", 0.42, [(0.02, 0.5), (0.14, 0.04), (0.32, 0.5)])
_glyph("w", 0.58, [(0.02, 0.5), (0.12, 0.04), (0.26, 0.45), (0.4, 0.04), (0.54, 0.5)])
_glyph("x", 0.46, [(0.02, 0.5), (0.4, 0.0)], [[(0.4, 0.5), (0.02, 0.0)]])
_glyph("y", 0.54, [(0.02, 0.5), (0.04, 0.15), (0.18, 0.02), (0.34, 0.1), (0.42, 0.5), (0.42, -0.2), (0.32, -0.45), (0.12, -0.45), (0.02, -0.32)], nojoin=True)
_glyph("z", 0.5, [(0.04, 0.5), (0.4, 0.5), (0.04, 0.0), (0.4, 0.0), (0.5, 0.05)])
_glyph("A", 0.62, [(0.0, 0.0), (0.25, 1.0), (0.5, 0.0)], [[(0.1, 0.35), (0.42, 0.35)]])
_glyph("B", 0.62, [(0.05, 0.0), (0.05, 1.0), (0.35, 1.0), (0.5, 0.85), (0.45, 0.55), (0.1, 0.52), (0.4, 0.5), (0.55, 0.3), (0.45, 0.05), (0.05, 0.0)])
_glyph("C", 0.62, [(0.58, 0.85), (0.4, 1.0), (0.15, 0.9), (0.04, 0.5), (0.15, 0.1), (0.4, 0.0), (0.58, 0.1)])
_glyph("D", 0.66, [(0.05, 0.0), (0.05, 1.0), (0.3, 1.0), (0.55, 0.8), (0.58, 0.4), (0.4, 0.05), (0.05, 0.0)])
_glyph("E", 0.56, [(0.5, 0.95), (0.3, 1.0), (0.1, 0.85), (0.1, 0.7), (0.35, 0.55), (0.1, 0.5), (0.02, 0.3), (0.15, 0.05), (0.35, 0.0), (0.5, 0.1)])
_glyph("F", 0.54, [(0.55, 1.0), (0.1, 1.0), (0.08, 0.0)], [[(0.08, 0.55), (0.4, 0.55)]])
_glyph("G", 0.66, [(0.58, 0.85), (0.4, 1.0), (0.15, 0.9), (0.04, 0.5), (0.15, 0.1), (0.4, 0.0), (0.58, 0.2), (0.58, 0.4), (0.35, 0.4)])
_glyph("H", 0.62, [(0.05, 1.0), (0.05, 0.0), (0.05, 0.5), (0.5, 0.5), (0.5, 1.0), (0.5, 0.0)])
_glyph("I", 0.3, [(0.1, 1.0), (0.1, 0.0)], [[(0.0, 1.0), (0.2, 1.0)]])
_glyph("J", 0.45, [(0.35, 1.0), (0.33, 0.1), (0.2, -0.1), (0.05, 0.0)], nojoin=True)
_glyph("K", 0.6, [(0.08, 1.0), (0.08, 0.0), (0.08, 0.4), (0.5, 1.0), (0.2, 0.45), (0.55, 0.0)])
_glyph("L", 0.55, [(0.1, 1.0), (0.1, 0.0), (0.5, 0.0)])
_glyph("M", 0.82, [(0.02, 0.0), (0.1, 1.0), (0.38, 0.3), (0.66, 1.0), (0.74, 0.0)])
_glyph("N", 0.62, [(0.05, 0.0), (0.05, 1.0)], [[(0.05, 1.0), (0.5, 0.0)], [(0.5, 0.0), (0.5, 1.0)]])
_glyph("O", 0.66, [(0.3, 1.0), (0.1, 0.85), (0.03, 0.5), (0.12, 0.12), (0.32, 0.0), (0.52, 0.15), (0.58, 0.5), (0.5, 0.85), (0.3, 1.0)])
_glyph("P", 0.56, [(0.06, 0.0), (0.06, 1.0), (0.38, 1.0), (0.52, 0.8), (0.4, 0.55), (0.06, 0.5)])
_glyph("Q", 0.66, [(0.3, 1.0), (0.1, 0.85), (0.03, 0.5), (0.12, 0.12), (0.32, 0.0), (0.52, 0.15), (0.58, 0.5), (0.5, 0.85), (0.3, 1.0)], [[(0.35, 0.2), (0.62, -0.15)]])
_glyph("R", 0.62, [(0.06, 0.0), (0.06, 1.0), (0.38, 1.0), (0.52, 0.8), (0.4, 0.55), (0.06, 0.5), (0.25, 0.5), (0.55, 0.0)])
_glyph("S", 0.58, [(0.52, 0.88), (0.35, 1.0), (0.12, 0.9), (0.15, 0.65), (0.4, 0.5), (0.5, 0.3), (0.35, 0.05), (0.1, 0.0), (0.02, 0.15)])
_glyph("T", 0.56, [(0.0, 1.0), (0.55, 1.0), (0.28, 1.0), (0.28, 0.0)])
_glyph("U", 0.6, [(0.05, 1.0), (0.06, 0.2), (0.2, 0.0), (0.4, 0.05), (0.5, 0.3), (0.52, 1.0), (0.5, 0.0)])
_glyph("V", 0.6, [(0.0, 1.0), (0.28, 0.0), (0.58, 1.0)])
_glyph("W", 0.84, [(0.0, 1.0), (0.16, 0.0), (0.4, 0.8), (0.64, 0.0), (0.8, 1.0)])
_glyph("X", 0.6, [(0.0, 1.0), (0.55, 0.0)], [[(0.55, 1.0), (0.0, 0.0)]])
_glyph("Y", 0.6, [(0.0, 1.0), (0.28, 0.45), (0.55, 1.0)], [[(0.28, 0.45), (0.25, -0.1), (0.1, -0.4)]])
_glyph("Z", 0.58, [(0.0, 1.0), (0.5, 1.0), (0.0, 0.0), (0.55, 0.0)])
_glyph("0", 0.5, [(0.25, 0.95), (0.08, 0.8), (0.03, 0.45), (0.1, 0.1), (0.25, 0.0), (0.4, 0.1), (0.46, 0.5), (0.4, 0.82), (0.25, 0.95)])
_glyph("1", 0.34, [(0.05, 0.75), (0.22, 0.95), (0.22, 0.0)])
_glyph("2", 0.5, [(0.05, 0.75), (0.18, 0.95), (0.38, 0.9), (0.42, 0.7), (0.0, 0.0), (0.45, 0.0)])
_glyph("3", 0.5, [(0.05, 0.85), (0.25, 0.95), (0.42, 0.82), (0.25, 0.55), (0.1, 0.5), (0.25, 0.5), (0.45, 0.3), (0.35, 0.05), (0.15, 0.0), (0.03, 0.12)])
_glyph("4", 0.5, [(0.38, 0.0), (0.38, 0.95), (0.0, 0.3), (0.5, 0.3)])
_glyph("5", 0.5, [(0.42, 0.95), (0.1, 0.95), (0.06, 0.55), (0.3, 0.6), (0.45, 0.4), (0.35, 0.08), (0.15, 0.0), (0.02, 0.12)])
_glyph("6", 0.5, [(0.38, 0.95), (0.15, 0.7), (0.04, 0.3), (0.15, 0.02), (0.35, 0.02), (0.45, 0.25), (0.3, 0.5), (0.1, 0.4)])
_glyph("7", 0.5, [(0.0, 0.95), (0.45, 0.95), (0.15, 0.0)])
_glyph("8", 0.5, [(0.25, 0.55), (0.08, 0.75), (0.25, 0.95), (0.42, 0.75), (0.25, 0.55), (0.05, 0.3), (0.12, 0.05), (0.3, 0.0), (0.45, 0.08), (0.42, 0.3), (0.25, 0.55)])
_glyph("9", 0.5, [(0.4, 0.6), (0.25, 0.5), (0.06, 0.6), (0.1, 0.88), (0.3, 0.95), (0.45, 0.75), (0.42, 0.4), (0.3, 0.1), (0.1, 0.0)])
_glyph(".", 0.2, [(0.05, 0.03), (0.06, 0.0)])
_glyph(",", 0.2, [(0.06, 0.03), (0.0, -0.18)])
_glyph("'", 0.18, [(0.06, 0.98), (0.03, 0.7)])
_glyph("-", 0.36, [(0.02, 0.36), (0.32, 0.38)])
_glyph("/", 0.36, [(0.0, -0.1), (0.34, 1.0)])
_glyph(":", 0.2, [(0.05, 0.03), (0.06, 0.0)], [[(0.05, 0.5), (0.06, 0.47)]])
_glyph("&", 0.6, [(0.5, 0.0), (0.1, 0.65), (0.15, 0.95), (0.3, 0.9), (0.3, 0.7), (0.05, 0.3), (0.1, 0.05), (0.3, 0.0), (0.5, 0.3)])
_glyph(" ", 0.42, [(0.0, 0.0), (0.0, 0.0)])


def script_width(s, h):
    return sum(_SCRIPT.get(c, _SCRIPT[" "])[0] * (1.0 if c == ' ' else 1.16) for c in s) * h * 0.62


def write_script(cv, s, x, y, h, rng, r=1.3, k=1.0, slant=0.26, jit=0.0):
    """Write `s` in the clerk's hand: baseline at image row y, ascender height h px (the x-height is h/2), joined letters.
    Returns the pen x after the last letter. Tiny random changes of size, rise and ink per letter."""
    cx, prev = float(x), None
    sc = h * 0.62
    for ch in s:
        w, strokes, extra, nojoin = _SCRIPT.get(ch, _SCRIPT[" "])
        if ch == " ":
            cx += w * sc * rng.uniform(0.9, 1.15)
            prev = None
            continue
        kk = k * rng.uniform(0.85, 1.0)
        ls = rng.uniform(0.94, 1.06)
        rise = rng.normal(0, jit)
        sx = rng.uniform(0.93, 1.07)
        ax = lambda P: np.stack([cx + (P[:, 0] * sx * 1.1 + P[:, 1] * slant) * sc, y - P[:, 1] * sc * ls + rise], -1)
        first = None
        for si, st in enumerate(strokes):
            P = ax(_chaikin(st, 2))
            if first is None:
                first = P[0]
                if prev is not None:
                    cv.line([tuple(prev), tuple(P[0])], r * 0.75, kk * 0.8)
            cv.line([tuple(p) for p in P], r, kk)
            last = P[-1]
        for st in extra:
            P = ax(_chaikin(st, 1))
            cv.line([tuple(p) for p in P], r * 0.95, kk)
        prev = None if nojoin or ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789,.:/'&" else last
        cx += w * sc * sx * 1.16
    return cx


def smooth_noise(h, w, cell, rng):
    gh, gw = h // cell + 3, w // cell + 3
    g = rng.random((gh, gw))
    ys, xs = np.linspace(0, gh - 2.001, h), np.linspace(0, gw - 2.001, w)
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a, b = g[y0][:, x0], g[y0][:, x0 + 1]
    c, d = g[y0 + 1][:, x0], g[y0 + 1][:, x0 + 1]
    return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy


def ledger_page(name, side, seed, W=860, H=1100, cols=None, rows_from=180, fill=0.78):
    """A page of the charge book, ruled in red and blue and written up in a clerk's hand. side: -1 left page (gutter on the
    right of the image), 1 right page (gutter on the left)."""
    im = bpy.data.images.get(MPRE + name)
    if im is not None:
        return im
    rng = np.random.default_rng(seed)
    paper = np.ones((H, W, 3), np.float32) * np.array([0.80, 0.75, 0.60], np.float32)
    paper *= (0.95 + 0.07 * smooth_noise(H, W, 90, rng) + 0.04 * smooth_noise(H, W, 14, rng))[..., None]
    xs = np.linspace(0, 1, W)[None, :]
    g = (xs if side < 0 else 1 - xs)
    paper *= (1 - 0.42 * np.exp(-((1 - g) / 0.07) ** 2) - 0.1 * g ** 6)[..., None]
    ys = np.linspace(0, 1, H)[:, None]
    paper *= (1 - 0.12 * ys ** 4 - 0.07 * (1 - ys) ** 6)[..., None]
    cols = cols or ([0.08, 0.20, 0.50, 0.78, 1.0] if side < 0 else [0.30, 0.52, 0.76, 0.9, 1.0])
    mx0, mx1 = int(W * 0.045), int(W * 0.955)
    xb = [mx0] + [int(mx0 + (mx1 - mx0) * c) for c in cols]
    red, blue, ink = Canvas(W, H), Canvas(W, H), Canvas(W, H)
    rowh = 38
    rows_from = 196
    for y in range(rows_from, H - 60, rowh):
        blue.seg((mx0 - 6, y), (mx1 + 6, y), 0.7, 0.55 + 0.1 * rng.random())
    for x in xb:
        red.seg((x, 60), (x, H - 55), 0.8, 0.85)
        red.seg((x + 4, 60), (x + 4, H - 55), 0.7, 0.8)
    red.seg((mx0 - 6, rows_from - rowh), (mx1 + 6, rows_from - rowh), 0.9, 0.85)
    red.seg((mx0 - 6, 60), (mx1 + 6, 60), 0.9, 0.85)
    red.seg((mx0 - 6, rows_from - rowh + 4), (mx1 + 6, rows_from - rowh + 4), 0.7, 0.7)

    def put(text, c, y, h, r=2.2, k=1.0, pad=8):
        """one entry written in column c, shrunk to fit, its baseline at row y"""
        x0, x1 = xb[c] + pad, xb[c + 1] - 6
        hh = min(h, h * (x1 - x0) / max(1.0, script_width(text, h)))
        write_script(ink, text, x0 + rng.uniform(0, 3), y + rng.normal(0, 0.8), hh, rng, r=r * (hh / h) ** 0.5, k=k, slant=0.24 + rng.uniform(-0.04, 0.05), jit=0.4)

    heads_l = ["No.", "Date", "Name and Age", "Charge", "By whom"]
    heads_r = ["Place of offence", "Time", "Disposal", "Property", "Init."]
    for c, t in enumerate(heads_l if side < 0 else heads_r):
        put(t, c, rows_from - rowh - 10, 22, r=2.1, pad=6)
    for c, t in enumerate(["No.", "when", "Prisoner", "Charged with", "Constable"] if side < 0 else ["", "", "", "", ""]):
        if t:
            put(t, c, rows_from - 12, 15, r=0.95, k=0.7, pad=6)
    write_script(ink, "CHARGE BOOK . H DIVISION . LEMAN STREET" if side < 0 else "NIGHT CHARGES . 1888", int(W * 0.14), 44, 30, rng, r=1.9, slant=0.2)
    firsts = ["James", "Mary Ann", "William", "Eliza", "Thomas", "Hannah", "Samuel", "Ellen", "Joseph", "Martha", "Henry", "Bridget", "Charles", "Sarah", "Jas.", "Wm.", "Thos."]
    lasts = ["Hallam", "Pettit", "Drover", "Crane", "Quill", "Voss", "Bellweather", "Marlow", "Tansley", "Yorke", "Cobbett", "Fenn", "Lorimer", "Dunmore", "Haskell", "Pardoe", "Wetherby", "Gorse"]
    charges = ["Drunk and disorderly", "Larceny of a watch", "Assault on P.C.", "Wilful damage", "Vagrancy", "Obscene language", "Found in an area", "Obstructing footway", "Drunk and incapable",
               "Larceny of a coat", "Cruelty to a horse", "Furious driving", "Unlawful pawning", "Breach of peace"]
    consts = ["H Division 272", "H 118", "H 304", "H 91", "H Div. 226", "H 337", "Sgt. 12 H", "H 245"]
    places = ["Commercial Rd.", "Leman Street", "Goulston St.", "Whitechapel Rd.", "Backchurch Lane", "Royal Mint St.", "Mansell St.", "Cable Street"]
    disp = ["Bailed", "Cells", "Remanded", "Fined 5s.", "7 days H.L.", "Discharged", "To Thames Ct.", "Fined 10s.", "14 days"]
    props = ["1 watch", "none", "2s. 6d.", "a coat", "knife", "4d.", "none", "pipe"]
    inits = ["J.W.", "T.R.", "A.B.", "H.M.", "S.K.", "J.W."]
    num = 4200 + seed * 37
    day = 3 + seed % 4
    ri = 0
    for y in range(rows_from + rowh, H - 62, rowh):
        ri += 1
        if rng.random() > fill:
            continue
        k = rng.uniform(0.9, 1.0)
        yb = y - 9
        if side < 0:
            if rng.random() < 0.3:
                day += 1
            put(str(num + ri), 0, yb, 24, k=k)
            put(f"{day} Oct.", 1, yb, 24, k=k)
            fn, ln = firsts[rng.integers(len(firsts))], lasts[rng.integers(len(lasts))]
            put(f"{fn} {ln} {rng.integers(17, 62)}", 2, yb, 25, k=k)
            put(charges[rng.integers(len(charges))], 3, yb, 25, k=k * rng.uniform(0.85, 1.0))
            put(consts[rng.integers(len(consts))], 4, yb, 24, k=k)
        else:
            put(places[rng.integers(len(places))], 0, yb, 25, k=k)
            put(f"{rng.integers(1, 12)}.{rng.integers(0, 6)}{rng.integers(0, 10)} {'p.m.' if rng.random() < 0.6 else 'a.m.'}", 1, yb, 23, k=k)
            put(disp[rng.integers(len(disp))], 2, yb, 25, k=k)
            put(props[rng.integers(len(props))], 3, yb, 24, k=k)
            put(inits[rng.integers(len(inits))], 4, yb, 24, k=k)
        if rng.random() < 0.07:                                    # a ruled-through slip
            ink.seg((xb[2] + 8, y - 16), (xb[4] - 10, y - 20), 1.0, 0.8)
    for _ in range(rng.integers(3, 6)):                            # blots, a pen-spatter and a thumb mark
        cx, cy, rr = rng.uniform(60, W - 60), rng.uniform(200, H - 100), rng.uniform(3, 8)
        ink.disc((cx, cy), rr, 0.85)
        for _ in range(rng.integers(3, 8)):
            ink.disc((cx + rng.normal(0, rr * 2.2), cy + rng.normal(0, rr * 2.2)), rng.uniform(0.7, 1.9), 0.7)
    out = paper.copy()
    for cv, col, amt in ((blue, (0.4, 0.45, 0.62), 0.55), (red, (0.52, 0.12, 0.08), 0.9), (ink, (0.03, 0.02, 0.016), 1.0)):
        a = (cv.a * amt)[..., None]
        out = out * (1 - a) + np.array(col, np.float32) * a
    thumb = np.exp(-(((np.arange(W)[None, :] - rng.uniform(0.3, 0.7) * W) / 70) ** 2 + ((np.arange(H)[:, None] - rng.uniform(0.5, 0.9) * H) / 55) ** 2))
    out *= (1 - 0.16 * thumb * (0.6 + 0.4 * smooth_noise(H, W, 8, rng)))[..., None]
    arr = np.ones((H, W, 4), np.float32)
    arr[..., :3] = out[::-1]
    return image(name, arr)


# ------------------------------------------------------------------------------------------------ shelf books and ledgers
def leathers():
    return [m_leather("leather_brown", (0.045, 0.024, 0.014), (0.15, 0.09, 0.055), rough=0.5, grain=300, use_wear=False),
            m_leather("leather_black", (0.016, 0.014, 0.013), (0.09, 0.075, 0.065), rough=0.45, grain=300, use_wear=False),
            m_leather("leather_oxblood", (0.1, 0.02, 0.016), (0.22, 0.08, 0.06), rough=0.5, grain=300, use_wear=False),
            m_leather("cloth_green", (0.02, 0.055, 0.03), (0.08, 0.11, 0.07), rough=0.8, grain=900, use_wear=False)]


def shelf_books(col):
    ms = leathers() + [m_stripes("page_edge", (0.74, 0.71, 0.62), (0.5, 0.46, 0.38)), brass(), woods()[1]]
    mb = MB(ms, seed=61, uvname="UVMap")
    rng = np.random.default_rng(61)
    seg = L / 5
    ya, yb = Y0 + seg - 0.02, Y0 + 2 * seg + 0.02
    sz = 0.62
    mb.box(X0 + 0.088, X1 - 0.004, ya, yb, sz - 0.022, sz, r=0.003, mat=6, grain=1)
    labels = ["DAY BOOK", "CHARGES", "OCC. BOOK", "STATION", "LOST PROP.", "WARRANTS", "H DIV.", "PRISONERS", "SUMMONS"]
    y = ya + 0.035
    i = 0
    while y < yb - 0.1:
        t = rng.uniform(0.022, 0.065)
        h = rng.uniform(0.24, 0.40)
        w = h * rng.uniform(0.62, 0.75)
        if rng.random() < 0.18:
            y += rng.uniform(0.02, 0.07)
        phi = rng.normal(0, 0.012) if rng.random() < 0.8 else rng.uniform(0.08, 0.2)
        cph, sph = math.cos(phi), math.sin(phi)
        M = mat4((X1 - 0.026 - rng.uniform(0, 0.02), y, sz), (-1, 0, 0), (0, cph, -sph))
        lea = int(rng.integers(0, 4))
        with mb.at(M):
            ledger(mb, w, h, t, lea, 4, 5, rng, label=labels[i % len(labels)] if rng.random() < 0.65 else None, jit=0.0006)
        y += t + rng.uniform(0.0, 0.006) + (h * sph if phi > 0.05 else 0.0)
        i += 1
    return mb.build(col, "ShelfBooks", sharp=60)


def slope_ledgers(col):
    ms = leathers() + [m_stripes("page_edge", (0.74, 0.71, 0.62), (0.5, 0.46, 0.38)), brass()]
    mb = MB(ms, seed=63, uvname="UVMap")
    rng = np.random.default_rng(63)
    up = lambda z: np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, z], [0, 0, 0, 1.0]])
    Ml = place_on_slope(2.07, -1.72, math.radians(186), 0.30, 0.42)
    gap("slope ledger 1 (charge book 1888) base corners", Ml, [(0, 0, 0), (0.30, 0, 0), (0, 0.42, 0), (0.30, 0.42, 0)])
    with mb.at(Ml):
        ledger(mb, 0.30, 0.42, 0.062, 0, 4, 5, rng, label="CHARGE BOOK  1888", jit=0.0008)
    with mb.at(place_on_slope(2.08, -1.70, math.radians(171), 0.28, 0.37) @ up(0.0615)):
        ledger(mb, 0.28, 0.37, 0.05, 2, 4, 5, rng, label="OCCURRENCE", jit=0.0008)
    Ml3 = place_on_slope(2.12, -1.10, math.radians(88), 0.24, 0.32)
    gap("slope ledger 3 (green) base corners", Ml3, [(0, 0, 0), (0.24, 0, 0), (0, 0.32, 0), (0.24, 0.32, 0)])
    with mb.at(Ml3):
        ledger(mb, 0.24, 0.32, 0.034, 3, 4, 5, rng, label=None, jit=0.0008)
    return mb.build(col, "Ledgers", sharp=60)


def place_on_slope(cx, cy, yaw, w, h, lift=None):
    """Frame for a thing w x h (local x, y) whose middle goes at the slope point (cx, cy)."""
    c, s = math.cos(yaw), math.sin(yaw)
    ox = cx - (c * w / 2 - s * h / 2) / math.cos(SLOPE_A)
    oy = cy - (s * w / 2 + c * h / 2)
    return slope_M(ox, oy, yaw, lift)


def ring_path(c, r, a0=0.0, a1=2 * math.pi, n=24, plane="xy"):
    t = np.linspace(a0, a1, n)
    if plane == "xy":
        return [(c[0] + r * math.cos(a), c[1] + r * math.sin(a), c[2]) for a in t]
    return [(c[0] + r * math.cos(a), c[1], c[2] + r * math.sin(a)) for a in t]


# ------------------------------------------------------------------------------------------------ things on the slope
def emblem_image():
    """VR under a crown, in gilt and red, for the truncheon (u round, v along)."""
    W, H = 384, 1280
    im = bpy.data.images.get(MPRE + "emblem")
    if im is not None:
        return im
    rng = np.random.default_rng(5)
    gold, red = Canvas(W, H), Canvas(W, H)
    cx, cy = W // 2, 330
    g = lambda pts, r=2.4: gold.line(pts, r, 1.0)
    g([(cx - 66, cy + 38), (cx + 66, cy + 38), (cx + 66, cy + 6), (cx - 66, cy + 6), (cx - 66, cy + 38)], 2.6)
    for x in (cx - 40, cx - 14, cx + 14, cx + 40):
        g([(x, cy + 6), (x, cy + 38)], 1.4)
    for x in np.linspace(cx - 62, cx + 62, 5):
        gold.disc((x, cy - 4), 4.5, 1.0)
        g([(x, cy + 6), (x - 2, cy - 4)], 2.0)
    for sgn in (-1, 1):
        g([(cx + sgn * 62, cy), (cx + sgn * 60, cy - 30), (cx + sgn * 36, cy - 58), (cx + sgn * 8, cy - 72)], 2.6)
        g([(cx + sgn * 40, cy - 6), (cx + sgn * 34, cy - 40), (cx + sgn * 14, cy - 62)], 1.8)
    gold.disc((cx, cy - 82), 9, 1.0)
    g([(cx, cy - 90), (cx, cy - 112)], 3.0)
    g([(cx - 9, cy - 104), (cx + 9, cy - 104)], 3.0)
    red.disc((cx, cy - 25), 1, 0)
    for y in range(cy - 56, cy + 4, 3):
        w2 = 56 * (1 - ((y - (cy - 26)) / 36.0) ** 2) ** 0.5 if abs(y - (cy - 26)) < 36 else 0
        if w2 > 4:
            red.seg((cx - w2, y), (cx + w2, y), 1.6, 0.9)
    # V R
    g([(cx - 78, 480), (cx - 48, 580), (cx - 18, 480)], 5.0)
    g([(cx + 22, 480), (cx + 22, 582)], 5.0)
    g([(cx + 22, 482), (cx + 52, 482), (cx + 66, 498), (cx + 58, 526), (cx + 22, 532)], 5.0)
    g([(cx + 40, 532), (cx + 70, 582)], 5.0)
    g([(cx - 66, 640), (cx + 66, 640)], 2.0)
    g([(cx - 52, 650), (cx + 52, 650)], 1.2)
    # worn: drop strokes at random
    for _ in range(40):
        x, y = rng.uniform(0, W), rng.uniform(250, 700)
        gold.a[int(max(0, y - 3)):int(y + 3), int(max(0, x - 3)):int(x + 3)] *= rng.uniform(0.1, 0.6)
        red.a[int(max(0, y - 3)):int(y + 3), int(max(0, x - 3)):int(x + 3)] *= rng.uniform(0.1, 0.6)
    arr = np.zeros((H, W, 4), np.float32)
    a = np.maximum(gold.a, red.a)
    col = np.zeros((H, W, 3), np.float32)
    col[...] = np.array([0.45, 0.3, 0.07])
    ro = red.a > gold.a
    col[ro] = np.array([0.4, 0.04, 0.03])
    col *= (0.75 + 0.5 * smooth_noise(H, W, 6, rng))[..., None]
    arr[..., :3], arr[..., 3] = col[::-1], a[::-1]
    return image("emblem", arr)


def m_emblem(name, im, base=(0.012, 0.008, 0.005)):
    m, new = _newmat(name)
    if not new:
        return m
    nt = m.node_tree
    uv = _n(nt, "ShaderNodeUVMap")
    it = _n(nt, "ShaderNodeTexImage")
    it.image = im
    nt.links.new(uv.outputs["UV"], it.inputs["Vector"])
    tc = _n(nt, "ShaderNodeTexCoord")
    nz = _n(nt, "ShaderNodeTexNoise", Scale=40.0, Detail=6.0)
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    edge = edge_mask(nt, 0.003, 5.0)
    wr = _n(nt, "ShaderNodeMath", operation="MULTIPLY_ADD", use_clamp=True)
    nt.links.new(nz.outputs["Fac"], wr.inputs[0])
    wr.inputs[1].default_value = 0.3
    nt.links.new(edge, wr.inputs[2])
    rr = _ramp(nt, [(0.35, (0.0,) * 3), (0.7, (1.0,) * 3)], wr.outputs[0])
    c1 = _mix(nt)
    c1.inputs[6].default_value = (*base, 1)
    c1.inputs[7].default_value = (0.2, 0.12, 0.06, 1)
    nt.links.new(rr.outputs["Color"], c1.inputs[0])
    c2 = _mix(nt)
    nt.links.new(c1.outputs[2], c2.inputs[6])
    nt.links.new(it.outputs["Color"], c2.inputs[7])
    nt.links.new(it.outputs["Alpha"], c2.inputs[0])
    b = _n(nt, "ShaderNodeBsdfPrincipled", Roughness=0.35)
    b.inputs["Coat Weight"].default_value = 0.35
    nt.links.new(c2.outputs[2], b.inputs["Base Color"])
    _out(nt, b)
    return m


def blotter_image():
    W, H = 640, 480
    im = bpy.data.images.get(MPRE + "blotter")
    if im is not None:
        return im
    rng = np.random.default_rng(17)
    cv = Canvas(W, H)
    for i in range(9):
        hand_line(cv, rng.uniform(20, 160), rng.uniform(300, 620), rng.uniform(40, H - 30), rng, h=16, r=2.2, fill=0.8)
    for _ in range(14):
        cv.disc((rng.uniform(20, W - 20), rng.uniform(20, H - 20)), rng.uniform(2, 14), rng.uniform(0.2, 0.6))
    cv.a = cv.a[:, ::-1] * 0.55                                      # mirrored, as blotting paper takes it
    col = np.ones((H, W, 3), np.float32) * np.array([0.78, 0.55, 0.5], np.float32)
    col *= (0.82 + 0.25 * smooth_noise(H, W, 40, rng) + 0.08 * smooth_noise(H, W, 6, rng))[..., None]
    a = cv.a[..., None]
    col = col * (1 - a) + np.array([0.16, 0.12, 0.2], np.float32) * a
    arr = np.ones((H, W, 4), np.float32)
    arr[..., :3] = col[::-1]
    return image("blotter", arr)


_LPH = np.random.default_rng(3).uniform(0, 6.28, (6, 2))


def leather_dz(x, y):
    """Height of the leather above the plane slope_z at (x, y) inside the border (the same waves leather_slope() puts in it)."""
    w = (0.0009 * np.sin(y * 2.3 + _LPH[0, 0]) * np.sin(x * 9 + _LPH[0, 1]) + 0.0007 * np.sin(y * 11 + x * 5 + _LPH[1, 0])
         + 0.0004 * np.sin(y * 37 + _LPH[2, 0]) * np.sin(x * 29 + _LPH[2, 1]))
    return w - 0.002


def on_leather(x, y, yaw=0.0, sink=0.0002):
    """Frame of a thing standing on the leather at (x, y): its base plane is the plane slope under the leather there."""
    return slope_M(x, y, yaw, float(leather_dz(x, y)) - sink)


GAPS = []


def gap(label, M, pts):
    """Record how far above (+) or into (-) the leather the local base points `pts` (x, y, z in the frame M) lie, in mm."""
    P = np.array([(M @ np.array([x, y, z, 1.0]))[:3] for x, y, z in pts])
    d = (P[:, 2] - (slope_z(P[:, 0]) + leather_dz(P[:, 0], P[:, 1]))) * 1000
    GAPS.append((label, float(d.min()), float(d.max())))


def inkwell(mb, stand, ink_z, sd):
    """A glass inkwell with ink in it, standing in a stand: stand = 'pewter' (a tray with a rim and a pen rest) or 'wood' (a turned
    base). Local frame: the base on z = 0, the pen rest towards +y. ink_z is the height of the ink; sd seeds the drips."""
    r = np.random.default_rng(sd)
    if stand == "pewter":
        mb.lathe([(0.0, 0.0), (0.049, 0.0), (0.0525, 0.003), (0.0525, 0.0095), (0.0495, 0.0118), (0.0465, 0.0105), (0.0462, 0.0055), (0.0, 0.0055)], sides=36, mat=0, wob=0.0004)
        mb.box(-0.017, 0.017, 0.036, 0.062, 0.0, 0.019, r=0.003, mat=0, grain=1)
        mb.box(-0.0125, 0.0125, 0.0425, 0.0565, 0.0145, 0.0205, r=0.002, mat=0, grain=1)
        mb.lathe([(0.0, 0.0055), (0.0262, 0.0055), (0.0262, 0.0), (0.0, 0.0)], sides=8, mat=0)
        z0 = 0.0055
    else:
        mb.lathe([(0.0, 0.0), (0.050, 0.0), (0.0545, 0.004), (0.0535, 0.009), (0.0495, 0.0125), (0.0445, 0.0135), (0.0432, 0.0165), (0.0445, 0.019), (0.0405, 0.0215), (0.0375, 0.0185), (0.0, 0.0185)],
                 sides=36, mat=2, wob=0.0004)
        mb.box(-0.011, 0.011, 0.040, 0.060, 0.0, 0.016, r=0.004, mat=2, grain=1)
        z0 = 0.0185
    # the bottle: thick faceted glass, a neck with a lip; the ink inside it
    gl = [(0.0, z0), (0.0305, z0), (0.0335, z0 + 0.004), (0.0338, z0 + 0.019), (0.0305, z0 + 0.026), (0.0215, z0 + 0.0305), (0.0195, z0 + 0.0385), (0.0215, z0 + 0.045),
          (0.0232, z0 + 0.0485), (0.0188, z0 + 0.0485), (0.0170, z0 + 0.041), (0.0182, z0 + 0.0325), (0.0262, z0 + 0.0265), (0.0286, z0 + 0.0185), (0.0286, z0 + 0.0075), (0.0, z0 + 0.0072)]
    mb.lathe(gl, sides=8, mat=10)
    mb.lathe([(0.0, z0 + 0.0074), (0.0284, z0 + 0.0074), (0.0284, ink_z), (0.0182, ink_z + 0.0006), (0.0, ink_z + 0.0006)], sides=8, mat=1)
    # ink run down the outside of the neck and a drop on the lip, ink dried on the rim of the stand
    th = r.uniform(0, 6.28)
    zs_, rs_ = [0.0305, 0.0385, 0.045, 0.0485], [0.0215, 0.0195, 0.0215, 0.0232]
    run = []
    for zz in (0.0475, 0.044, 0.039, 0.0345, 0.0310):
        rr_ = float(np.interp(zz, zs_, rs_)) + 0.0004
        run.append((rr_ * math.cos(th), rr_ * math.sin(th), z0 + zz))
    mb.tube(run, [0.0006, 0.0006, 0.0005, 0.0005, 0.0007], sides=5, mat=1, cap=True, flat=(1.0, 0.45))
    with mb.at(mat4((run[-1][0], run[-1][1], run[-1][2] - 0.0006), (math.cos(th), math.sin(th), 0), (0, 0, 1))):
        mb.lathe([(0.0, -0.0014), (0.0009, -0.0011), (0.0013, 0.0), (0.0009, 0.0009), (0.0, 0.0011)], sides=8, mat=1)
    with mb.at(mat4((0.036 * math.cos(th + 1.9), 0.036 * math.sin(th + 1.9), z0 + 0.0003), (1, 0, 0), (0, 0, 1))):
        mb.lathe([(0.0, 0.0), (0.0044, 0.0), (0.0048, 0.0004), (0.0, 0.0008)], sides=12, mat=12, wob=0.0007)


def desk_things(col):
    """Pewter inkwells and dip pens, the blotter, sealing wax, cell keys, handcuffs."""
    iron, steel, pewter = mats.wrought_iron(), mats.steel(), mats.pewter()
    ink = plain("ink", (0.006, 0.008, 0.028), 0.05)
    wax = plain("wax", (0.38, 0.025, 0.02), 0.28)
    waxb = plain("wax_burnt", (0.02, 0.012, 0.01), 0.55)
    holder = woods()[0]
    lea = leathers()[3]
    blot = m_paper("blotter", image=blotter_image(), rough=0.95)
    glass = mats.old_glass((0.78, 0.84, 0.8), 0.02, "MAT_sk_old_glass_clear")
    bone = plain("bone", (0.5, 0.45, 0.32), 0.35)
    ink_dry = plain("ink_dry", (0.008, 0.01, 0.03), 0.3)
    seal = plain("seal_wax", (0.2, 0.012, 0.01), 0.22)
    seal.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 0.5
    seal.node_tree.nodes["Principled BSDF"].inputs["Subsurface Weight"].default_value = 0.2
    ms = [pewter, ink, holder, steel, iron, wax, waxb, lea, blot, brass(), glass, bone, ink_dry, seal]
    mb = MB(ms, seed=71, uvname="UVMap")
    rng = np.random.default_rng(71)
    # two glass inkwells at the head of the slope, one in a pewter tray, one in a turned wooden stand
    wells = ((1.87, 0.95, 0.2, "pewter", 0.0235), (1.87, 1.26, -0.4, "wood", 0.0205))
    for k, (wx, wy, wyaw, kind, iz) in enumerate(wells):
        M = on_leather(wx, wy, wyaw)
        with mb.at(M):
            inkwell(mb, kind, iz, 5 + k)
        gap(f"inkwell {k} base", M, [(0.05 * math.cos(a), 0.05 * math.sin(a), 0.0) for a in np.linspace(0, 6.28, 9)])
    # ink spots on the leather where the pen was shaken
    for k in range(9):
        px, py = 1.87 + rng.normal(0, 0.045), 1.05 + rng.normal(0, 0.17)
        rr_ = rng.uniform(0.0012, 0.0038)
        if min(math.hypot(px - 1.87, py - 0.95), math.hypot(px - 1.87, py - 1.26)) < 0.062:
            continue
        M = on_leather(px, py)
        with mb.at(M):
            mb.lathe([(0.0, 0.0), (rr_, 0.0), (rr_ * 0.97, 0.0004), (0.0, 0.0005)], sides=10, mat=12, wob=0.0004)
        gap(f"ink spot {k}", M, [(rr_, 0.0, 0.0), (-rr_, 0.0, 0.0)])

    def lz(M, x, y):
        """height of the leather above the local base plane of frame M at local (x, y)"""
        P = (M @ np.array([x, y, 0.0, 1.0]))[:3]
        return float((slope_z(P[0]) + leather_dz(P[0], P[1]) - P[2]) * math.cos(SLOPE_A))

    def dip_pen(M, butt, d, holder_mat):
        """A dip pen in frame M: butt point and unit axis d (butt to nib). A turned holder (wood or bone) with a brass ferrule, a steel
        nib curled round the axis and ink on the neck and the point."""
        Mp = M @ mat4(tuple(butt), (0, 0, 1), tuple(d))
        with mb.at(Mp):
            prof = [(0.0, 0.0), (0.0025, 0.0004), (0.0036, 0.003), (0.0044, 0.009), (0.0048, 0.014), (0.0043, 0.019), (0.0046, 0.026), (0.0050, 0.05), (0.0056, 0.085), (0.0062, 0.108),
                    (0.0062, 0.122), (0.0055, 0.131), (0.0046, 0.139), (0.0041, 0.146), (0.0043, 0.150), (0.0037, 0.1525), (0.0036, 0.158)]
            mb.lathe(prof, sides=14, mat=holder_mat, wob=0.00015)
            mb.lathe([(0.0036, 0.150), (0.0046, 0.1505), (0.0046, 0.170), (0.0043, 0.1745), (0.0034, 0.1765), (0.0, 0.1765)], sides=14, mat=9)
            mb.lathe([(0.00415, 0.1388), (0.00432, 0.1392), (0.00432, 0.1478), (0.00415, 0.1482)], sides=14, mat=12)

            def nib(U, V):
                R = 0.0030 * (1 - 0.35 * U)
                half = 1.25 * (1 - U ** 2.2) ** 0.5 + 0.03
                phi = (V - 0.5) * 2 * half
                return np.stack([R * np.cos(phi), R * np.sin(phi), 0.172 + 0.030 * U + 0 * V], -1)
            mb.surf(nib, 10, 8, mat=3)
            mb.surf(lambda U, V: nib(0.8 + 0.2 * U, V) + np.array([0.0003, 0, 0]), 5, 8, mat=12)

    def lay_pen(x, y, yaw, holder_mat, label):
        """A pen lying on the leather: it rests on the butt bead (r 4.8 mm) and the grip (r 6.2 mm); the nib hangs over."""
        M = slope_M(x, y, yaw, 0.0)
        z1 = lz(M, 0.014, 0.0) + 0.0048 - 0.0002
        z2 = lz(M, 0.115, 0.0) + 0.0062 - 0.0002
        sl = (z2 - z1) / (0.115 - 0.014)
        d = np.array([1.0, 0.0, sl])
        d /= np.linalg.norm(d)
        butt = np.array([0.0, 0.0, z1 - 0.014 * sl])
        dip_pen(M, butt, d, holder_mat)
        tip = butt + d * 0.2025
        GAPS.append((label + " bead contact", -0.2, -0.2))
        GAPS.append((label + " grip contact", -0.2, -0.2))
        GAPS.append((label + " nib point over leather", (tip[2] - lz(M, tip[0], tip[1])) * 1000, (tip[2] - lz(M, tip[0], tip[1])) * 1000))

    # pen A rests across the pen rest of the first well, nib over the tray, butt on the leather
    MA = on_leather(1.87, 0.95, 0.2)
    zr = 0.0205 + 0.0046 - 0.0002
    Rr = np.array([0.0, 0.0495, zr])
    phi = 0.35
    hb = np.array([math.cos(phi), math.sin(phi)])
    for _ in range(3):                                           # the butt on the leather: solve its height and the distance
        Bxy = Rr[:2] + 0.162 * hb
        zb_ = lz(MA, Bxy[0], Bxy[1]) + 0.0048 - 0.0002
        Hh = math.sqrt(max(0.162 ** 2 - (zr - zb_) ** 2, 1e-6))
        Bxy = Rr[:2] + Hh * hb
    Bp = np.array([Bxy[0], Bxy[1], zb_])
    dA = (Rr - Bp) / np.linalg.norm(Rr - Bp)
    dip_pen(MA, Bp, dA, 2)
    tipA = Bp + dA * 0.2025
    GAPS.append(("pen A ferrule on rest", 0.0, 0.0))
    GAPS.append(("pen A butt on leather", -0.2, -0.2))
    GAPS.append(("pen A nib point over the tray (tip z, mm)", float(tipA[2] * 1000), float(tipA[2] * 1000)))
    lay_pen(2.12, 0.80, 1.72, 11, "pen B (bone)")
    lay_pen(1.97, 1.50, -0.72, 2, "pen C (wood)")

    # a used stick of sealing wax: square in section, cut at one end, the other end melted, blackened and dripped
    MW = on_leather(2.30, 1.20, 1.9)
    with mb.at(MW):
        mb.box(0.0, 0.064, -0.0053, 0.0053, 0.0, 0.0106, r=0.0043, seg=3, mat=13, grain=0, jit=0.0001)
        with mb.at(mat4((0.0615, 0.0, 0.0053), (0, 0, 1), (1, 0, 0))):
            mb.lathe([(0.0049, 0.0), (0.0050, 0.003), (0.0047, 0.0062)], sides=14, mat=13, wob=0.0003)
            mb.lathe([(0.0047, 0.0062), (0.0043, 0.0085), (0.0035, 0.0108), (0.0021, 0.0124), (0.0006, 0.0132), (0.0, 0.0133)], sides=14, mat=6, wob=0.0006)
        with mb.at(mat4((0.0752, 0.0, 0.0), (1, 0, 0), (0, 0, 1))):
            mb.lathe([(0.0, 0.0), (0.0034, 0.0), (0.0031, 0.0014), (0.0, 0.0019)], sides=10, mat=13, wob=0.0004)   # a drop that ran off the end
    gap("wax stick", MW, [(0.0, -0.0053, 0.0), (0.0, 0.0053, 0.0), (0.064, -0.0053, 0.0), (0.064, 0.0053, 0.0), (0.0752, 0.0, 0.0)])
    # an irregular spill of wax with a seal pressed into it
    MS = on_leather(2.25, 1.36, 0.0)
    sr = np.random.default_rng(77)
    pa = sr.uniform(0, 6.28, 4)

    def Rpuddle(t):
        tongue = 0.016 * np.exp(-((np.cos(t - 0.5) - 1) / 0.35) ** 2)
        return 0.0225 * (1 + 0.14 * np.sin(2 * t + pa[0]) + 0.09 * np.sin(3 * t + pa[1]) + 0.05 * np.sin(5 * t + pa[2])) + tongue
    Rs, T = 0.0112, 0.0034

    def puddle(U, V):
        t = 2 * math.pi * U
        r = Rpuddle(t) * V
        rn = V
        edge = np.clip((1 - rn) / 0.16, 0, 1)
        h = T * np.sin(edge * math.pi / 2) ** 0.8 * (1 + 0.04 * np.sin(5 * t))
        rr = r / 0.0225
        impress = -0.0011 * (1 - smoothstep(0.0085, 0.0108, r)) + 0.0007 * np.exp(-((r - 0.0121) / 0.0008) ** 2)
        h = h + np.where(r < 0.0138, impress, 0.0) * (edge > 0.99)
        return np.stack([r * np.cos(t), r * np.sin(t), h + 0.0001], -1)
    with mb.at(MS):
        mb.surf(puddle, 64, 70, mat=13, flip=True)
        with mb.at(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, T - 0.0011 + 0.0003], [0, 0, 0, 1.0]])):
            mb.text("H", size=0.0078, depth=0.0006, mat=13)
    gap("wax spill", MS, [(Rpuddle(t) * math.cos(t) * 0.9, Rpuddle(t) * math.sin(t) * 0.9, 0.0) for t in np.linspace(0, 6.28, 12)])
    # blotter pad
    Mbl = place_on_slope(2.12, 0.55, math.radians(5), 0.34, 0.26)
    gap("blotter pad base corners", Mbl, [(0, 0, 0), (0.34, 0, 0), (0, 0.26, 0), (0.34, 0.26, 0)])
    with mb.at(Mbl):
        mb.box(0.0, 0.34, 0.0, 0.26, 0.0, 0.007, r=0.003, mat=7, grain=1, jit=0.0005)
        mb.surf(lambda U, V: np.stack([0.012 + 0.316 * U, 0.012 + 0.236 * V, 0.0072 + 0.0012 * np.sin(U * 5 + V * 3) + 0.006 * np.exp(-((U - 1) ** 2 + (V - 0.0) ** 2) / 0.003)], -1), 30, 24, mat=8,
                uvfn=lambda U, V: np.stack([U, V], -1))
        for cx_, cy_ in ((0.0, 0.0), (0.29, 0.0), (0.0, 0.21), (0.29, 0.21)):
            mb.box(cx_, cx_ + 0.05, cy_, cy_ + 0.05, 0.0066, 0.0082, r=0.0006, seg=1, mat=7, grain=1)
    # ring of cell keys, heaped on one side
    with mb.at(place_on_slope(2.2, 1.72, 0.7, 0.2, 0.2)):
        c0 = np.array([0.1, 0.1, 0.0052])
        mb.tube(ring_path(c0, 0.027, n=26), 0.0032, sides=8, mat=4)
        for i in range(6):
            a = 0.2 + i * 0.34 + rng.uniform(-0.1, 0.1)
            ln = rng.uniform(0.085, 0.125)
            ux, uy = math.cos(a), math.sin(a)
            zk = 0.0072 + 0.0075 * (i % 3)
            cb = c0 + np.array([ux * 0.036, uy * 0.036, zk - 0.0052])
            mb.tube(ring_path(cb, 0.0125, n=18), 0.0034, sides=6, mat=4)
            p0, p1 = cb + np.array([ux * 0.0125, uy * 0.0125, 0]), cb + np.array([ux * (0.0125 + ln), uy * (0.0125 + ln), 0])
            mb.tube([p0, p1], 0.0042, sides=8, mat=4)
            with mb.at(mat4(p1, (ux, uy, 0), (0, 0, 1))):
                mb.box(-0.026, 0.001, -0.0055, 0.0055, -0.0055, 0.0055, r=0.001, seg=1, mat=4, grain=0)
                for tx in (-0.022, -0.0145, -0.007):
                    mb.box(tx, tx + 0.004, -0.0055, 0.0055, -0.0105 + 0.003 * (tx < -0.012), -0.0055, r=0.0006, seg=1, mat=4, grain=0)
    # darby handcuffs: two cuffs and a short chain, lying open
    with mb.at(place_on_slope(2.02, 1.86, -0.5, 0.27, 0.1)):
        for dx, ang in ((0.04, 0.2), (0.225, math.pi - 0.3)):
            with mb.at(rotz(ang, (dx, 0.05, 0.0))):
                mb.tube(ring_path((0.0, 0.0, 0.0046), 0.029, 0.4, 2 * math.pi - 0.4, n=30), 0.0046, sides=10, mat=4)
                mb.box(0.011, 0.048, -0.0115, 0.0115, 0.0, 0.0125, r=0.002, mat=4, grain=0)
                mb.tube(ring_path((-0.036, 0.0, 0.0046), 0.007, n=12), 0.0024, sides=6, mat=4)
        ell, rr = 0.012, 0.0062
        loop = []
        for a in np.linspace(math.pi / 2, -math.pi / 2, 9):
            loop.append((ell + rr * math.cos(a) * 0 + rr * math.sin(-a + math.pi / 2) * 0 + rr * math.cos(a), rr * math.sin(a)))
        for a in np.linspace(-math.pi / 2, -3 * math.pi / 2, 9):
            loop.append((-ell + rr * math.cos(a), rr * math.sin(a)))
        loop.append(loop[0])
        for k in range(3):
            c = (0.086 + k * 0.031, 0.05, 0.0035 if k % 2 == 0 else 0.0045)
            M = mat4(c, (1, 0, 0), (0, 0, 1) if k % 2 == 0 else (0, 1, 0))
            with mb.at(M):
                mb.tube([(x, 0.0, z) for x, z in loop], 0.0017, sides=6, mat=4, cap=False)
    return mb.build(col, "DeskThings", sharp=58)


# ------------------------------------------------------------------------------------------------ on the ledge
def ledge_things(col):
    """The brass counter bell, the bull's-eye lantern and the painted truncheon on the flat ledge; the candlestick (lit)."""
    global LIGHTS
    japan = m_painted("japan", (0.012, 0.012, 0.012), rough=0.3, chip=(0.12, 0.05, 0.022), amount=0.8)
    tin = m_painted("tin", (0.09, 0.09, 0.085), rough=0.5, chip=(0.2, 0.19, 0.18), amount=0.3, metal=0.8)
    ms = [brass(), japan, mats.old_glass((0.7, 0.78, 0.74), 0.03, "MAT_sk_old_glass_clear"), m_emblem("truncheon", emblem_image()), tin]
    mb = MB(ms, seed=81, uvname="UVMap")
    zl = 1.3205
    with mb.at(mat4((1.65, -0.34, zl), (1, 0, 0), (0, 0, 1))):
        mb.lathe([(0.0, 0.0), (0.054, 0.0), (0.057, 0.003), (0.056, 0.007), (0.05, 0.010), (0.03, 0.014), (0.014, 0.018), (0.012, 0.03), (0.0, 0.03)], sides=36, mat=0, wob=0.0004)
        mb.lathe([(0.0475, 0.024), (0.0505, 0.026), (0.05, 0.034), (0.0455, 0.046), (0.037, 0.058), (0.025, 0.066), (0.015, 0.07), (0.0075, 0.0715), (0.0, 0.0725),
                  (0.006, 0.0685), (0.013, 0.066), (0.023, 0.062), (0.034, 0.054), (0.0425, 0.043), (0.047, 0.033), (0.0465, 0.024)], sides=36, mat=0, wob=0.0004)
        mb.lathe([(0.0, 0.07), (0.004, 0.07), (0.004, 0.078), (0.011, 0.0815), (0.012, 0.088), (0.007, 0.093), (0.0, 0.094)], sides=20, mat=0)
    # bull's-eye lantern
    with mb.at(mat4((1.645, 0.88, zl), (math.cos(3.55), math.sin(3.55), 0), (0, 0, 1))):
        mb.lathe([(0.0, 0.0), (0.052, 0.0), (0.054, 0.004), (0.047, 0.01), (0.045, 0.016), (0.045, 0.095), (0.047, 0.1), (0.043, 0.108), (0.03, 0.12), (0.018, 0.13), (0.016, 0.15), (0.02, 0.158), (0.02, 0.165), (0.0, 0.168)],
                 sides=32, mat=1, wob=0.0006)
        with mb.at(mat4((0, 0, 0.064), (0, 1, 0), (1, 0, 0))):
            mb.lathe([(0.0285, 0.02), (0.0285, 0.062), (0.0315, 0.0625), (0.0315, 0.07), (0.0245, 0.0705), (0.0245, 0.05)], sides=28, mat=0)
            mb.lathe([(0.0245, 0.054), (0.0245, 0.058), (0.02, 0.0645), (0.01, 0.0675), (0.0, 0.0685)], sides=28, mat=2)
        mb.tube([(-0.03, 0.0, 0.13), (-0.036, 0.0, 0.17), (-0.022, 0.0, 0.2), (0.0, 0.0, 0.21), (0.022, 0.0, 0.2), (0.036, 0.0, 0.17), (0.03, 0.0, 0.13)], 0.0028, sides=8, mat=4)
        for sgn in (-1, 1):
            mb.box(sgn * 0.031 - 0.004, sgn * 0.031 + 0.004, -0.005, 0.005, 0.12, 0.138, r=0.0015, seg=1, mat=4)
        mb.lathe([(0.0, 0.0), (0.022, 0.0), (0.0235, 0.004), (0.0215, 0.008), (0.0, 0.01)], sides=18, mat=0)
    # the truncheon, lying with its emblem turned to the public
    with mb.at(mat4((1.635, 1.5, zl + 0.0194), (-0.8, 0.0, 0.6), (0, 1, 0))):
        mb.lathe([(0.0, 0.0), (0.011, 0.0), (0.0135, 0.004), (0.0125, 0.02), (0.0115, 0.09), (0.012, 0.1), (0.0165, 0.115), (0.0185, 0.16), (0.0195, 0.3), (0.0185, 0.36), (0.0165, 0.385), (0.01, 0.397), (0.0, 0.4)],
                 sides=36, mat=3, uv_h=0.4)
        if True:
            for z in (0.036, 0.047, 0.058):                                    # turned grip rings
                mb.lathe([(0.0125, z), (0.0138, z + 0.0012), (0.0125, z + 0.0024)], sides=28, mat=3, uv_h=0.4)
        # the leather wrist thong
    ob = mb.build(col, "LedgeThings", sharp=58)
    from setkit import metal as _metal
    objs, li = _metal.candle(col, PRE + "Candlestick", (1.65, -1.05, zl), 0.14, stick=0.22, seed=4, watts=12.0)
    LIGHTS += li
    return ob


# ------------------------------------------------------------------------------------------------ the pigeonholes
def rotx(a, o=(0, 0, 0)):
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[1:3, 1:3] = [[c, -s], [s, c]]
    M[:3, 3] = o
    return M


def roty(a, o=(0, 0, 0)):
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[0, 0], M[0, 2], M[2, 0], M[2, 2] = c, s, -s, c
    M[:3, 3] = o
    return M


# material slots of the pigeonholes part (see pigeonholes()): sheet edges in four ages, tops in four tones, written dockets, faded tape
PG_EDGE, PG_TOP, PG_DOCKET, PG_TAPE = (15, 16, 17, 18), (4, 5, 19, 20), (21, 22, 23), 6


def paper_stack(mb, x0, x1, y0, y1, z0, hh, rng, dog=0.28):
    """A pile of sheets in blocks of a few leaves: every block its own age of paper (cream, buff, grey, old), a little out of line with
    the one below and its edges uneven; two loose sheets on top, domed and sagging at their edges, sometimes with a dog-eared corner.
    Returns top(x, y), the height of the top sheet there, for whatever is tied round it."""
    cx, cy, wx, wy = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    z = z0
    tone = int(rng.integers(len(PG_EDGE)))
    while z < z0 + hh - 0.0065:
        t = float(min(rng.uniform(0.003, 0.0072), z0 + hh - 0.0065 - z))
        if t < 0.002:
            break
        if rng.random() < 0.3:
            tone = int(rng.integers(len(PG_EDGE)))
        dx, dy, ya = rng.uniform(-0.0016, 0.0016), rng.uniform(-0.0016, 0.0016), rng.normal(0, 0.006)
        with mb.at(rotz(ya, (cx + dx, cy + dy, z))):
            mb.box(-wx / 2 + rng.normal(0, 0.0008), wx / 2 + rng.normal(0, 0.0008), -wy / 2 + rng.normal(0, 0.0008), wy / 2 + rng.normal(0, 0.0008), 0.0, t, r=0.0007, seg=1,
                   mat=PG_EDGE[tone], uvf=page_uv, jit=0.00025)
        z += t
    zt = z0 + hh - 0.0065 if z > z0 + hh - 0.0075 else z
    ph = rng.uniform(0, 6.28)
    drop = rng.uniform(0.0018, 0.0034)
    lean = rng.normal(0, 0.0007, 2)

    def top(x, y, k=0):
        u, v = np.clip((np.asarray(x) - x0) / wx, 0, 1), np.clip((np.asarray(y) - y0) / wy, 0, 1)
        e = np.maximum(np.abs(2 * u - 1), np.abs(2 * v - 1)) ** 2
        return zt + 0.0007 + 0.0005 * k + (drop * (1 - e)) + lean[0] * (2 * u - 1) + lean[1] * (2 * v - 1) + 0.0004 * np.sin(u * 5 + v * 3 + ph)
    for k, mt in ((0, PG_TOP[int(rng.integers(len(PG_TOP)))]), (1, PG_TOP[int(rng.integers(len(PG_TOP)))])):
        ins = 0.0012 + 0.0016 * k
        mb.surf(lambda U, V, ins=ins, k=k: np.stack([x0 + ins + (wx - 2 * ins) * U, y0 + ins + (wy - 2 * ins) * V, top(x0 + ins + (wx - 2 * ins) * U, y0 + ins + (wy - 2 * ins) * V, k)], -1), 8, 8, mat=mt)
    if rng.random() < dog:                                          # a dog-eared corner folded flat over the top sheet
        a = rng.uniform(0.022, 0.035)
        sx, sy = (1, 1) if rng.random() < 0.5 else (-1, -1)
        px, py = (x1 - 0.003, y1 - 0.003) if sx > 0 else (x0 + 0.003, y0 + 0.003)
        zf = float(top(px - sx * a * 0.4, py - sy * a * 0.4, 1)) + 0.0012
        mb.add([(px - sx * a, py, zf), (px, py - sy * a, zf), (px - sx * a, py - sy * a, zf + 0.0004)], [[0, 1, 2]], PG_TOP[int(rng.integers(len(PG_TOP)))])
        mb.add([(px - sx * a, py, zf), (px - sx * a, py - sy * a, zf + 0.0004), (px, py - sy * a, zf)], [[0, 1, 2]], PG_TOP[int(rng.integers(len(PG_TOP)))])
    return top


def tie_bundle(mb, rng, x0, x1, y0, y1, z0, d, top):
    """Two turns of faded red tape round a bundle, laid on its sides and over its top, knotted in a loose bow with tails."""
    for fr in (0.28, 0.66):
        xa, bw = x0 + d * fr, 0.011
        ys = np.linspace(y0 - 0.0006, y1 + 0.0006, 14)
        mb.surf(lambda U, V: np.stack([xa + bw * V + 0 * U, ys[0] + (ys[-1] - ys[0]) * U, top(xa + bw * V, ys[0] + (ys[-1] - ys[0]) * U, 1) + 0.0014], -1), 14, 1, mat=PG_TAPE)
        for yy, sg in ((y0, -1), (y1, 1)):
            zlo = z0 + 0.0004
            mb.box(xa, xa + bw, yy - (0.0034 if sg < 0 else 0.0006), yy + (0.0006 if sg < 0 else 0.0034), zlo, float(top(xa, yy, 1)) + 0.0012, r=0.0004, seg=1, mat=PG_TAPE)
        if fr < 0.5:
            kx, ky = xa + bw / 2, y0 + (y1 - y0) * rng.uniform(0.3, 0.7)
            kz = float(top(kx, ky, 1)) + 0.0016
            mb.box(kx - 0.0055, kx + 0.0055, ky - 0.0055, ky + 0.0055, kz, kz + 0.0035, r=0.0016, seg=1, mat=PG_TAPE, jit=0.0003)
            for sg in (-1, 1):
                lp = [(kx + 0.007 * math.sin(a) * (1 if sg > 0 else -1) * 0.8, ky + sg * (0.005 + 0.014 * (1 - math.cos(a)) / 1.0), kz + 0.0012 + 0.003 * math.sin(a) ** 2 + 0.0008) for a in np.linspace(0, 2 * math.pi, 14)]
                mb.tube(lp, 0.0017, sides=4, mat=PG_TAPE, cap=False, flat=(1.0, 0.45))
                tl = [(kx + 0.003 * sg, ky + sg * 0.004, kz + 0.0018)]
                for q in range(1, 5):
                    ty = ky + sg * (0.004 + 0.011 * q * rng.uniform(0.9, 1.1))
                    tl.append((kx + 0.004 * q * rng.uniform(0.6, 1.1) * -sg * 0.5, ty, float(top(kx, ty, 1)) + 0.0012))
                mb.tube(tl, 0.0021, sides=4, mat=PG_TAPE, cap=False, flat=(1.0, 0.3))


def fill_cell(mb, rng, ya, yb, zb, zt, xf, xb, PG, depth=0):
    """One pigeonhole, stuffed its own way. (ya, yb) across, (zb, zt) clear height, xf front plane, xb back wall."""
    w, h = yb - ya, zt - zb
    yc = (ya + yb) / 2
    if depth == 0 and rng.random() < 0.3:
        ym = ya + w * rng.uniform(0.42, 0.58)
        fill_cell(mb, rng, ya, ym - 0.004, zb, zt, xf, xb, PG, 1)
        fill_cell(mb, rng, ym + 0.004, yb, zb, zt, xf, xb, PG, 1)
        return
    if depth:
        kind = rng.choice(["bundle", "forms", "env", "stack", "bundle"], p=[0.3, 0.25, 0.15, 0.1, 0.2])
    else:
        kind = rng.choice(["empty", "bundle", "forms", "env", "pad", "loose", "bundle2", "forms", "stack"], p=[0.1, 0.17, 0.17, 0.12, 0.07, 0.12, 0.1, 0.08, 0.07])
    if kind == "bundle" or kind == "bundle2":
        n = 1 if kind == "bundle" else 2
        zc = zb
        for q in range(n):
            ww = w * rng.uniform(0.6, 0.85) * (0.75 if n == 2 else 1.0)
            hh = h * rng.uniform(0.38, 0.62) / n * (1.0 if n == 1 else 1.1)
            d = rng.uniform(0.16, 0.26)
            x1 = xb - 0.006 - rng.uniform(0.0, 0.05)
            x0 = x1 - d
            y0 = yc + rng.uniform(-0.03, 0.03) - ww / 2
            top = paper_stack(mb, x0, x1, y0, y0 + ww, zc, hh, rng)
            tie_bundle(mb, rng, x0, x1, y0, y0 + ww, zc, d, top)
            zc += hh
    elif kind == "forms":
        # Victorian dockets: foolscap folded in half lengthwise, standing on the fold with the two leaves a little apart and a title
        # written on the outside
        n = int(rng.integers(4, 9))
        span = w * rng.uniform(0.6, 0.85)
        y = yc - span / 2
        for i in range(n):
            hh = rng.uniform(0.092, 0.118)
            d = rng.uniform(0.23, 0.29)
            lean = rng.normal(0.1, 0.07)
            opening = rng.uniform(0.025, 0.07)
            x1 = xb - 0.006
            mt = PG_DOCKET[int(rng.integers(len(PG_DOCKET)))]
            for sgn in (1, -1):
                with mb.at(rotx(lean + sgn * opening, (0, y, zb))):
                    if sgn > 0:                                    # the leaf facing -y: its writing runs the other way
                        uvf = lambda p, d=d, x1=x1, hh=hh: np.stack([(p[:, 0] - (x1 - d)) / d, p[:, 2] / hh], -1)
                    else:
                        uvf = lambda p, d=d, x1=x1, hh=hh: np.stack([(x1 - p[:, 0]) / d, p[:, 2] / hh], -1)
                    mb.box(x1 - d, x1, -0.0007, 0.0007, 0.0, hh, r=0.0003, seg=1, mat=mt, jit=0.0006, uvf=uvf)
            y += span / n * rng.uniform(0.7, 1.2)
    elif kind == "env":
        n = int(rng.integers(5, 10))
        z = zb
        for i in range(n):
            ww, dd = rng.uniform(0.15, 0.18), rng.uniform(0.09, 0.105)
            ang = rng.normal(0, 0.28)
            cx, cy = xb - 0.012 - dd / 2 - rng.uniform(0, 0.06), yc + rng.uniform(-0.03, 0.03)
            with mb.at(rotz(ang, (cx, cy, z))):
                mb.box(-dd / 2, dd / 2, -ww / 2, ww / 2, 0.0, 0.0019, r=0.0005, seg=1, mat=5, jit=0.0005)
                mb.box(-dd * 0.5 + 0.0, dd * 0.5, -0.0006, 0.0006, 0.0019, 0.0022, r=0.0002, seg=1, mat=1)
            z += 0.0021
    elif kind == "pad":
        t = rng.uniform(0.02, 0.05)
        with mb.at(mat4((xb - 0.01, yc + 0.07, zb), (-1, 0, 0), (0, 0, 1)) @ rotz(rng.normal(0, 0.1), (0.0, 0.0, 0.0))):
            ledger(mb, rng.uniform(0.15, 0.2), rng.uniform(0.18, 0.24), t, 10 + int(rng.integers(0, 4)), 15, 9, rng, jit=0.0006)
    elif kind == "loose":
        n = int(rng.integers(2, 5))
        z = zb
        pile_front = xb
        for i in range(n):
            ww, dd = rng.uniform(0.17, 0.23), rng.uniform(0.2, 0.3)
            ang = rng.normal(0, 0.2)
            cx, cy = xb - 0.01 - dd / 2 + rng.uniform(-0.04, 0.0), yc + rng.uniform(-0.03, 0.03)
            pile_front = min(pile_front, cx - dd / 2 - 0.025)
            ph = rng.uniform(0, 6)
            mt = PG_TOP[int(rng.integers(len(PG_TOP)))]
            with mb.at(rotz(ang, (cx, cy, z))):
                mb.surf(lambda U, V, ww=ww, dd=dd, ph=ph: np.stack([-dd / 2 + dd * V, -ww / 2 + ww * U, 0.0018 + 0.0025 * np.sin(U * 3 + V * 2 + ph)], -1), 10, 8, mat=mt)
            z += 0.0032
        if rng.random() < 0.75:
            # one sheet lying on that pile and sticking out past the shelf edge: it rests on the pile, comes down to the shelf board and
            # hangs over the edge, drooping more and more with its own weight (never rising, never floating)
            ww = rng.uniform(0.15, 0.2)
            yy = yc + rng.uniform(-0.05, 0.05)
            xp = pile_front + 0.05                                      # where the pile under it ends (it lies on the pile behind this)
            xs0, xe = min(xp + 0.09, xb - 0.02), xf - rng.uniform(0.04, 0.09)
            zp = z + 0.0006
            ph = rng.uniform(0, 6)
            mt = PG_TOP[int(rng.integers(len(PG_TOP)))]

            def sheet(U, V):
                x = xs0 + (xe - xs0) * V
                ramp = np.clip((x - (xp - 0.05)) / 0.05, 0, 1)         # 1 on the pile, 0 once it has come down to the shelf
                ramp = ramp * ramp * (3 - 2 * ramp)
                zz = zb + 0.0008 + (zp - zb - 0.0008) * ramp
                ov = np.clip(xf + 0.004 - x, 0, None)                  # how far past the shelf edge: it droops more and more
                zz = zz - 6.0 * ov ** 2 - 0.6 * ov
                return np.stack([x, yy - ww / 2 + ww * U + 0.01 * ov * np.sin(U * 4 + ph), zz + 0.0008 * np.sin(U * 5 + ph) * ramp], -1)
            mb.surf(sheet, 10, 18, mat=mt)
    elif kind == "stack":
        n = int(rng.integers(2, 4))
        z = zb
        for i in range(n):
            hh = rng.uniform(0.03, 0.06)
            ww, dd = rng.uniform(0.18, 0.26), rng.uniform(0.2, 0.28)
            with mb.at(rotz(rng.normal(0, 0.1), (xb - 0.01 - dd / 2 - rng.uniform(0, 0.03), yc + rng.uniform(-0.02, 0.02), z))):
                paper_stack(mb, -dd / 2, dd / 2, -ww / 2, ww / 2, 0.0, hh, rng)
            z += hh + 0.0012


def docket_image(k):
    """The outside of a docket: foolscap folded lengthwise, gone cream, buff or grey, the title written along it in ink (u along the
    length from the back of the pigeonhole, v up the folded width, the fold at the bottom)."""
    im = bpy.data.images.get(MPRE + f"docket{k}")
    if im is not None:
        return im
    W, H = 768, 288
    rng = np.random.default_rng(300 + k)
    base = [(0.66, 0.6, 0.45), (0.62, 0.49, 0.3), (0.64, 0.62, 0.54)][k % 3]
    paper = np.ones((H, W, 3), np.float32) * np.array(base, np.float32)
    paper *= (0.93 + 0.09 * smooth_noise(H, W, 60, rng) + 0.05 * smooth_noise(H, W, 9, rng))[..., None]
    ys = np.linspace(0, 1, H)[:, None]
    paper *= (1 - 0.28 * np.exp(-(ys / 0.06) ** 2) - 0.1 * np.exp(-((1 - ys) / 0.05) ** 2))[..., None]          # the fold below, the worn edge above
    xs = np.linspace(0, 1, W)[None, :]
    paper *= (1 - 0.14 * np.exp(-(xs / 0.04) ** 2) - 0.16 * np.exp(-((1 - xs) / 0.03) ** 2))[..., None]
    ink = Canvas(W, H)
    t1, t2 = [("Rex v. Hallam", "Larceny. 3 Oct. 1888"), ("Re Pettit", "Drunk and disorderly"), ("Crane  &  Voss", "Wilful damage. Bailed")][k % 3]
    write_script(ink, t1, int(W * 0.2), int(H * 0.52), 74, rng, r=2.4, slant=0.22, jit=0.5)
    write_script(ink, t2, int(W * 0.2), int(H * 0.8), 42, rng, r=1.8, slant=0.22, jit=0.4)
    write_script(ink, "No. %d" % (4200 + 17 * k), int(W * 0.05), int(H * 0.2), 30, rng, r=1.5, k=0.6, slant=0.2)
    ink.seg((W * 0.2, H * 0.58), (W * 0.2 + script_width(t1, 74), H * 0.6), 1.6, 0.8)
    for _ in range(3):
        ink.disc((rng.uniform(40, W - 40), rng.uniform(40, H - 40)), rng.uniform(1.5, 5), 0.6)
    a = ink.a[..., None]
    out = paper * (1 - a) + np.array((0.03, 0.02, 0.018), np.float32) * a
    arr = np.ones((H, W, 4), np.float32)
    arr[..., :3] = out[::-1]
    return image(f"docket{k}", arr)


def pigeonholes(col, spec):
    P = spec.PIGEONHOLES
    ms = woods() + [m_stripes("page_edge", (0.74, 0.71, 0.62), (0.5, 0.46, 0.38)), m_paper("paper_cream", (0.58, 0.54, 0.42)), m_paper("paper_buff", (0.54, 0.42, 0.25), stain=0.5),
                    plain("tape_faded", (0.34, 0.085, 0.065), 0.9), plain("card", (0.62, 0.58, 0.46), 0.9), plain("card_ink", (0.02, 0.016, 0.014), 0.6), brass()] + leathers() + [m_paper("form", image=form_image(), rough=0.9)]
    ms += [m_stripes("edge_cream", (0.52, 0.47, 0.34), (0.32, 0.27, 0.17)), m_stripes("edge_buff", (0.5, 0.38, 0.2), (0.3, 0.22, 0.11)),
           m_stripes("edge_grey", (0.5, 0.47, 0.4), (0.33, 0.3, 0.24)), m_stripes("edge_old", (0.42, 0.33, 0.2), (0.25, 0.19, 0.11)),
           m_paper("paper_aged", (0.5, 0.44, 0.31), stain=0.8), m_paper("paper_grey", (0.55, 0.53, 0.47), stain=0.5)]
    ms += [m_paper(f"docket{k}", image=docket_image(k), rough=0.9, stain=0.5) for k in range(3)]
    mb = MB(ms, seed=91)
    rng = np.random.default_rng(91)
    xf, xb = 4.50 - P["depth"], 4.50
    ya, yb = P["y0"], P["y1"]
    z0, z1, rows, cols = P["z0"], P["z1"], P["rows"], P["cols"]
    base = 0.04
    zc0, zc1 = z0 + base + 0.02, z1 - 0.16
    ths = 0.016
    pitch = (zc1 - zc0 - ths) / rows
    dth = 0.014
    sidew = 0.022
    cw = (yb - ya - 2 * sidew - (cols - 1) * dth) / cols
    # carcase
    mb.box(xf - 0.025, xb, ya - 0.02, yb + 0.02, z0, z0 + base, r=0.004, mat=0, grain=1)
    mb.loft((0, 0, z0 + base), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), (xf, xb, ya, yb), [(0.026, 0.0), (0.026, 0.005), (0.019, 0.011), (0.009, 0.017), (0.0, 0.02)], cap=False, mat=0, grain=1)
    for sy in (ya, yb - sidew):
        mb.box(xf, xb, sy, sy + sidew, z0 + base, z1 - 0.16, r=0.003, mat=0, grain=2, jit=0.0003)
    mb.box(xb - 0.012, xb, ya, yb, z0 + base, z1 - 0.16, r=0.0, mat=1, grain=2)
    for k in range(rows + 1):
        zk = zc0 + k * pitch
        mb.box(xf + 0.004, xb, ya + sidew - 0.001, yb - sidew + 0.001, zk, zk + ths, r=0.0025, mat=1, grain=1, jit=0.0004)
    for c in range(1, cols):
        yy = ya + sidew + c * cw + (c - 1) * dth
        mb.box(xf + 0.006, xb, yy, yy + dth, zc0, zc1, r=0.0025, mat=1, grain=0, jit=0.0003)
    # cornice: a plain frieze, bed mould, dentils and a crown
    mb.box(xf - 0.006, xb, ya - 0.004, yb + 0.004, z1 - 0.16, z1 - 0.07, r=0.003, mat=0, grain=1)
    mb.loft((0, 0, z1), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]), (ya, yb, xf, xb), [(0.044, 0.0), (0.044, 0.012), (0.038, 0.024), (0.029, 0.036), (0.02, 0.046), (0.017, 0.052), (0.01, 0.058), (0.0, 0.062), (0.0, 0.07)], cap=False, mat=0, grain=1)
    for yy in np.arange(ya + 0.01, yb - 0.02, 0.043):
        mb.box(xf - 0.02, xf - 0.003, yy, yy + 0.024, z1 - 0.07, z1 - 0.045, r=0.002, seg=1, mat=0, grain=1)
    for xx in np.arange(xf - 0.012, xb - 0.02, 0.043):
        for yy in (ya - 0.022, yb - 0.003):
            mb.box(xx, xx + 0.024, yy, yy + 0.025, z1 - 0.07, z1 - 0.045, r=0.002, seg=1, mat=0, grain=0)
    # contents and card labels on the shelf fronts
    words = ["WARRANTS", "RETURNS", "A", "B", "C", "H DIV", "CHARGES", "LOST", "FORMS", "OCCUR.", "SUMMONS", "REPORTS", "D", "E", "F", "ARMY", "COURT", "NOV.", "OCT.", "INQUEST"]
    wi = 0
    for r in range(rows):
        zb, zt = zc0 + r * pitch + ths, zc0 + (r + 1) * pitch
        for c in range(cols):
            y0c = ya + sidew + c * (cw + dth)
            fill_cell(mb, rng, y0c + 0.006, y0c + cw - 0.006, zb, zt, xf, xb, P)
            if rng.random() < 0.72:
                wd = words[wi % len(words)]
                wi += 1
                yl = y0c + cw / 2 + rng.uniform(-0.04, 0.04)
                zs = zc0 + r * pitch
                fx = xf + 0.004
                cwid = 0.062 + 0.005 * max(0, len(wd) - 6)
                mb.box(fx - 0.0014, fx, yl - cwid / 2 - 0.004, yl + cwid / 2 + 0.004, zs + 0.001, zs + 0.015, r=0.0004, seg=1, mat=9)
                mb.box(fx - 0.0021, fx - 0.0012, yl - cwid / 2, yl + cwid / 2, zs + 0.0025, zs + 0.0135, r=0.0002, seg=1, mat=7, jit=0.0002)
                with mb.at(mat4((fx - 0.0024, yl + rng.normal(0, 0.003), zs + 0.008), (0, -1, 0), (-1, 0, 0))):
                    mb.text(wd, size=0.0058, depth=0.0003, mat=8)
    return mb.build(col, "Pigeonholes", sharp=58)


# ------------------------------------------------------------------------------------------------ the telegraph
def form_image():
    W, H = 640, 880
    im = bpy.data.images.get(MPRE + "form")
    if im is not None:
        return im
    rng = np.random.default_rng(23)
    cv, pr = Canvas(W, H), Canvas(W, H)
    pr.seg((40, 60), (W - 40, 60), 1.4, 1.0)
    pr.seg((40, 66), (W - 40, 66), 0.8, 1.0)
    for i in range(3):
        hand_line(pr, 150 + 60 * i, 330 + 60 * i, 36, rng, h=14 - 2 * i, r=1.5, fill=1.0)
    for y in range(110, H - 60, 34):
        pr.seg((40, y), (W - 40, y), 0.8, 0.8)
    for x in (40, 150, 330, W - 40):
        pr.seg((x, 60), (x, H - 60), 0.8, 0.9)
    for y in range(110, H - 100, 34):
        if rng.random() < 0.45:
            hand_line(cv, 160, 320, y - 6, rng, h=15, r=1.2, fill=0.8)
            hand_line(cv, 340, W - 60, y - 6, rng, h=15, r=1.2, fill=0.6)
    col = np.ones((H, W, 3), np.float32) * np.array([0.82, 0.78, 0.64], np.float32)
    col *= (0.93 + 0.1 * smooth_noise(H, W, 60, rng))[..., None]
    for c_, amt, k in ((pr, (0.12, 0.1, 0.09), 0.85), (cv, (0.04, 0.03, 0.05), 1.0)):
        a = (c_.a * k)[..., None]
        col = col * (1 - a) + np.array(amt, np.float32) * a
    arr = np.ones((H, W, 4), np.float32)
    arr[..., :3] = col[::-1]
    return image("form", arr)


def telegraph(col, spec):
    T = spec.TELEGRAPH
    tab = vic.table(col, PRE + "TelegraphTable", (T["x"], T["y"]), T["w"], T["d"], T["top"] - T["z0"], yaw=-math.pi / 2, legs="turned", drawer=True, wood_key="wood", z=T["z0"], seed=3)
    iron, steel = mats.wrought_iron(), mats.steel()
    enamel = plain("enamel", (0.62, 0.6, 0.52), 0.25)
    ivory = plain("ivory", (0.55, 0.5, 0.38), 0.35)
    black = plain("lettering", (0.012, 0.01, 0.01), 0.4)
    glass = mats.old_glass((0.85, 0.9, 0.88), 0.02, "MAT_sk_old_glass_clear")
    cop = copper()
    porc = plain("porcelain", (0.7, 0.68, 0.62), 0.12)
    form = m_paper("form", image=form_image(), rough=0.9)
    ms = [woods()[0], brass(), enamel, ivory, black, glass, steel, iron, cop, porc, form, woods()[1], m_stripes("page_edge", (0.74, 0.71, 0.62), (0.5, 0.46, 0.38))]
    mb = MB(ms, seed=101, uvname="UVMap")
    rng = np.random.default_rng(101)
    zt = T["top"]
    cx, cy = 4.20, 1.12
    # the instrument: a plinth, a drum case brass-bound, an enamel dial with its letters, a ring of finger keys
    mb.box(cx - 0.2, cx + 0.2, cy - 0.205, cy + 0.205, zt, zt + 0.032, r=0.006, mat=0, grain=1, jit=0.0003)
    mb.loft((0, 0, zt + 0.032), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), (cx - 0.19, cx + 0.19, cy - 0.195, cy + 0.195), [(0.01, 0.0), (0.01, 0.004), (0.004, 0.009), (0.0, 0.012)], cap=False, mat=0, grain=1)
    zb = zt + 0.044
    with mb.at(mat4((cx, cy, zb), (1, 0, 0), (0, 0, 1))):
        mb.lathe([(0.0, 0.0), (0.131, 0.0), (0.134, 0.004), (0.134, 0.03), (0.128, 0.036), (0.118, 0.0375), (0.1, 0.0385), (0.0, 0.0385)], sides=64, mat=0, wob=0.0003)
        for z in (0.0, 0.026):
            mb.lathe([(0.1335, z), (0.1375, z + 0.002), (0.1375, z + 0.007), (0.1335, z + 0.009)], sides=64, mat=1)
        # key plate: a brass annulus with 26 ivory pegs
        zf = 0.0388
        mb.lathe([(0.121, zf), (0.121, zf + 0.0012), (0.0, zf + 0.0012)][::-1], sides=64, mat=2)       # the enamel face, facing up
        for i in range(26):
            a = 2 * math.pi * i / 26 + math.pi / 2
            ch = chr(65 + i)
            ca, sa = math.cos(a), math.sin(a)
            with mb.at(mat4((0.094 * ca, 0.094 * sa, zf + 0.0013), (sa, -ca, 0), (0, 0, 1))):
                mb.text(ch, size=0.0125, depth=0.0006, mat=4)
        # brass bezel and the glass over the dial
        mb.lathe([(0.119, zf - 0.0002), (0.1235, zf + 0.0006), (0.1245, zf + 0.0085), (0.1225, zf + 0.0105), (0.1195, zf + 0.0095), (0.1205, zf + 0.0085), (0.1215, zf + 0.0006), (0.119, zf + 0.0)], sides=64, mat=1)
        mb.lathe([(0.1195, zf + 0.0086), (0.113, zf + 0.0112), (0.08, zf + 0.0135), (0.04, zf + 0.0148), (0.0, zf + 0.015), (0.0, zf + 0.0143), (0.04, zf + 0.0141), (0.08, zf + 0.0127), (0.113, zf + 0.0104), (0.1185, zf + 0.0086)], sides=64, mat=5)
        # pointer and boss
        mb.lathe([(0.0, zf + 0.0012), (0.012, zf + 0.0012), (0.012, zf + 0.004), (0.006, zf + 0.0075), (0.0, zf + 0.0075)], sides=24, mat=1)
        mb.tube([(0.0, 0.0, zf + 0.0045), (0.078 * math.cos(1.1), 0.078 * math.sin(1.1), zf + 0.0045)], [0.0032, 0.0008], sides=6, mat=1)
    # 26 ivory finger keys round the drum, each a turned peg with a lettered cap
    for i in range(26):
        a = 2 * math.pi * i / 26 + math.pi / 2
        ca, sa = math.cos(a), math.sin(a)
        r_ = 0.155
        with mb.at(mat4((cx + r_ * ca, cy + r_ * sa, zt + 0.032), (1, 0, 0), (0, 0, 1))):
            mb.lathe([(0.0, 0.0), (0.0075, 0.0), (0.0075, 0.012 + 0.0004 * (i % 3)), (0.0095, 0.0145), (0.0095, 0.0175), (0.0, 0.0178)], sides=14, mat=3)
            with mb.at(mat4((0, 0, 0.0179), (sa, -ca, 0), (0, 0, 1))):
                mb.text(chr(65 + i), size=0.0072, depth=0.0003, mat=4)
    # the crank handle at the side, and the bell box with its gong and wire terminals
    mb.tube([(cx + 0.168, cy - 0.17, zt + 0.032), (cx + 0.168, cy - 0.17, zt + 0.1)], 0.0045, sides=10, mat=1)
    mb.tube([(cx + 0.168, cy - 0.17, zt + 0.095), (cx + 0.168, cy - 0.215, zt + 0.1), (cx + 0.168, cy - 0.255, zt + 0.098)], 0.0045, sides=8, mat=1, cap=True)
    with mb.at(mat4((cx + 0.168, cy - 0.255, zt + 0.092), (1, 0, 0), (0, 0, 1))):
        mb.lathe([(0.0, 0.0), (0.009, 0.0), (0.0115, 0.008), (0.0115, 0.02), (0.008, 0.026), (0.0, 0.027)], sides=16, mat=0)
    bx, by = 4.33, 0.66
    mb.box(bx - 0.06, bx + 0.06, by - 0.045, by + 0.045, zt, zt + 0.15, r=0.004, mat=0, grain=2, jit=0.0003)
    mb.box(bx - 0.066, bx + 0.066, by - 0.05, by + 0.05, zt + 0.15, zt + 0.162, r=0.004, mat=0, grain=1)
    with mb.at(mat4((bx, by, zt + 0.162), (1, 0, 0), (0, 0, 1))):
        mb.lathe([(0.0, 0.0), (0.04, 0.0), (0.0425, 0.004), (0.039, 0.016), (0.031, 0.03), (0.02, 0.04), (0.008, 0.045), (0.0, 0.046),
                  (0.007, 0.043), (0.018, 0.038), (0.029, 0.028), (0.0365, 0.015), (0.0385, 0.005), (0.0, 0.0)][:13], sides=36, mat=1)
    mb.tube([(bx - 0.045, by, zt + 0.1), (bx - 0.075, by, zt + 0.12), (bx - 0.07, by, zt + 0.17), (bx - 0.035, by, zt + 0.19)], 0.0016, sides=5, mat=6, cap=False)
    for sy in (-0.022, 0.022):
        with mb.at(mat4((bx - 0.062, by + sy, zt + 0.09), (0, 0, 1), (-1, 0, 0))):
            mb.lathe([(0.0, 0.0), (0.0075, 0.0), (0.0075, 0.006), (0.0045, 0.0085), (0.0, 0.009)], sides=14, mat=1)
    # wires: from the terminals to the wall, along it past the pigeonholes and up to z = 3.3, stapled
    xw = 4.4975
    paths = []
    for k, sy in enumerate((-0.022, 0.022)):
        t0 = (bx - 0.066, by + sy, zt + 0.09)
        run = [t0, (bx - 0.09, by + sy, zt + 0.09), (bx - 0.09, by + sy, zt + 0.05), (xw - 0.02, 0.9 + sy, zt + 0.05 + 0.2 * k)]
        wall_pts = []
        zrun = zt + 0.07 + 0.045 * k
        yy = 0.9 + sy
        wall_pts.append((xw, yy, zrun))
        yv = 2.31 + 0.03 * k
        n_ = int(abs(yv - yy) / 0.3) + 1
        for i in range(1, n_ + 1):
            wall_pts.append((xw, yy + (yv - yy) * i / n_ + rng.normal(0, 0.002), zrun + 0.004 * math.sin(i * 1.7 + k) - 0.004))
        n2 = int((3.3 - zrun) / 0.28)
        for i in range(1, n2 + 1):
            wall_pts.append((xw + 0.0, yv + rng.normal(0, 0.0015), zrun + (3.3 - zrun) * i / n2))
        paths.append((run, wall_pts))
    for run, wp in paths:
        pts = [np.array(p, float) for p in run]
        mb.tube(pts + [np.array(wp[0])], 0.0016, sides=6, mat=8, cap=False)
        smooth = [np.array(wp[0])]
        for a_, b_ in zip(wp[:-1], wp[1:]):
            a_, b_ = np.array(a_), np.array(b_)
            for t in (0.25, 0.5, 0.75, 1.0):
                p = a_ + (b_ - a_) * t
                p[0] = xw - 0.0035 * math.sin(math.pi * t) * 0.0
                p[2] -= 0.0 if abs(b_[2] - a_[2]) > 0.01 else 0.0
                smooth.append(p)
        mb.tube(smooth, 0.0016, sides=6, mat=8, cap=True)
        for p in wp[1:]:                                                   # staple: a porcelain bobbin and a pin
            with mb.at(mat4((xw + 0.0015, p[1], p[2]), (0, 1, 0), (1, 0, 0))):
                mb.lathe([(0.0, 0.0), (0.007, 0.0), (0.007, 0.0015), (0.0035, 0.0035), (0.0035, 0.006), (0.0065, 0.007), (0.0065, 0.0095), (0.0, 0.0095)], sides=12, mat=9, wob=0.0003)
    # pad of forms with its card back, a torn top sheet, and a pencil stub
    with mb.at(mat4((3.99, 1.58, zt), (1, 0, 0), (0, 0, 1)) @ rotz(0.25)):
        mb.box(0.0, 0.17, 0.0, 0.235, 0.0, 0.003, r=0.0006, seg=1, mat=11)
        mb.box(0.002, 0.168, 0.002, 0.233, 0.003, 0.021, r=0.0008, seg=1, mat=12, uvf=page_uv, jit=0.0007)
        mb.surf(lambda U, V: np.stack([0.003 + 0.164 * U, 0.003 + 0.23 * V, 0.0212 + 0.0014 * np.sin(U * 4 + V * 2) + 0.012 * np.exp(-((U - 1) ** 2 + (V - 1) ** 2) / 0.02)], -1), 16, 22, mat=10,
                uvfn=lambda U, V: np.stack([V, 1 - U], -1))
    with mb.at(mat4((4.14, 1.85, zt + 0.0035), (1, 0, 0), (0, 0, 1)) @ rotz(0.9)):
        mb.tube([(0, 0, 0), (0.07, 0, 0)], 0.0035, sides=6, mat=11)
        mb.tube([(0.07, 0, 0), (0.081, 0, 0)], [0.0035, 0.0006], sides=6, mat=11)
    # a three-legged stool for the operator
    sx, sy = 3.55, 1.47
    zs0 = T["z0"]
    with mb.at(mat4((sx, sy, zs0 + 0.44), (1, 0, 0), (0, 0, 1))):
        mb.lathe([(0.0, 0.0), (0.158, 0.0), (0.166, 0.006), (0.168, 0.024), (0.16, 0.03), (0.0, 0.031)], sides=40, mat=11, wob=0.0012)
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.4
        top = np.array([sx + 0.1 * math.cos(a), sy + 0.1 * math.sin(a), zs0 + 0.44])
        foot = np.array([sx + 0.165 * math.cos(a), sy + 0.165 * math.sin(a), zs0])
        d = top - foot
        L_ = np.linalg.norm(d)
        with mb.at(mat4(foot, (-math.sin(a), math.cos(a), 0), d / L_)):
            mb.lathe([(0.0, 0.0), (0.016, 0.0), (0.0145, L_ * 0.12), (0.0185, L_ * 0.4), (0.013, L_ * 0.6), (0.0165, L_ * 0.95), (0.0, L_)], sides=14, mat=11, wob=0.0004)
    for k in range(3):
        a0, a1 = 2 * math.pi * k / 3 + 0.4, 2 * math.pi * (k + 1) / 3 + 0.4
        p0 = np.array([sx + 0.148 * math.cos(a0), sy + 0.148 * math.sin(a0), zs0 + 0.17])
        p1 = np.array([sx + 0.148 * math.cos(a1), sy + 0.148 * math.sin(a1), zs0 + 0.17])
        mb.tube([p0, p1], 0.0085, sides=8, mat=11)
    return mb.build(col, "Telegraph", sharp=58), tab
