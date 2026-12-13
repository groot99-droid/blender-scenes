"""lab2 part `table`: the operating table, its hoist, the specimen jars on the shelving and the loose instruments.

build(col, spec) makes everything in collection `col`. Names LAB2_Table_*, materials MAT_lab2_table_*.
"""
import math
import os
import random
import traceback

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, noise

from setkit import core, mats, timber, metal

PI = math.pi
TAU = 2 * math.pi
LIGHTS = []

# ---------------------------------------------------------------------------------------------------------------- geometry kit


def rnd(pts, rad=None, n=5):
    """Round the corners of a 2D polyline (r, z): corner i is filleted with distance rad[i]."""
    pts = [Vector(p) for p in pts]
    if rad is None:
        return [tuple(p) for p in pts]
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        r = rad[i]
        if r <= 0:
            out.append(pts[i])
            continue
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        d1, d2 = (p0 - p1).length, (p2 - p1).length
        t = min(r, d1 * 0.5, d2 * 0.5)
        a = p1 + (p0 - p1).normalized() * t
        b = p1 + (p2 - p1).normalized() * t
        for k in range(n + 1):
            u = k / n
            out.append(a * (1 - u) ** 2 + p1 * 2 * u * (1 - u) + b * u * u)
    out.append(pts[-1])
    return [tuple(p) for p in out]


def rot_to(axis):
    """4x4 rotation taking +z onto `axis`."""
    a = Vector(axis).normalized()
    return Vector((0, 0, 1)).rotation_difference(a).to_matrix().to_4x4()


def frame(t, up=(0, 0, 1)):
    """Matrix columns x,y,z with z along t."""
    z = Vector(t).normalized()
    u = Vector(up)
    if abs(z.dot(u.normalized())) > 0.98:
        u = Vector((1, 0, 0))
    x = u.cross(z).normalized()
    y = z.cross(x).normalized()
    m = Matrix.Identity(4)
    for i in range(3):
        m[i][0], m[i][1], m[i][2] = x[i], y[i], z[i]
    return m


class B:
    """Accumulates geometry in one bmesh; make() turns it into an object."""

    def __init__(s):
        s.bm = bmesh.new()

    # -- raw
    def merge(s, bm2, T=None):
        if T is not None:
            bmesh.ops.transform(bm2, matrix=T, verts=bm2.verts)
        me = bpy.data.meshes.new("_tmp")
        bm2.to_mesh(me)
        bm2.free()
        s.bm.from_mesh(me)
        bpy.data.meshes.remove(me)

    def lathe(s, prof, loc=(0, 0, 0), sides=48, M=None, phase=0.0, scale=None):
        T = Matrix.Translation(loc)
        if M is not None:
            T = T @ M
        if scale is not None:
            T = T @ Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
        rings = []
        for (r, z) in prof:
            if abs(r) < 1e-7:
                rings.append([s.bm.verts.new(T @ Vector((0, 0, z)))] * sides)
            else:
                rings.append([s.bm.verts.new(T @ Vector((r * math.cos(phase + TAU * j / sides), r * math.sin(phase + TAU * j / sides), z)))
                              for j in range(sides)])
        for i in range(len(prof) - 1):
            a, b = rings[i], rings[i + 1]
            for j in range(sides):
                j2 = (j + 1) % sides
                q = []
                for v in (a[j], a[j2], b[j2], b[j]):
                    if v not in q:
                        q.append(v)
                if len(q) >= 3:
                    try:
                        s.bm.faces.new(q)
                    except ValueError:
                        pass

    def box(s, c, size, r=0.003, M=None, seg=2):
        bm2 = bmesh.new()
        bmesh.ops.create_cube(bm2, size=1.0)
        for v in bm2.verts:
            v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
        rr = min(r, min(size) * 0.42)
        if rr > 1e-5:
            bmesh.ops.bevel(bm2, geom=list(bm2.edges), offset=rr, segments=seg, profile=0.5, affect='EDGES')
        T = Matrix.Translation(c)
        if M is not None:
            T = T @ M
        s.merge(bm2, T)

    def sphere(s, c, r, seg=40, scale=(1, 1, 1), M=None):
        n = max(8, seg // 2)
        prof = [(r * math.sin(PI * k / n), -r * math.cos(PI * k / n)) for k in range(n + 1)]
        prof[0] = (0, -r)
        prof[-1] = (0, r)
        s.lathe(prof, c, seg, M=M, scale=scale)

    def tube(s, pts, rad, sides=12, closed=False, cap=True, up=None, M=None):
        P = [Vector(p) for p in pts]
        n = len(P)
        rs = list(rad) if isinstance(rad, (list, tuple)) else [rad] * n
        T = Matrix.Identity(4) if M is None else M
        tans = []
        for i in range(n):
            if closed:
                t = P[(i + 1) % n] - P[(i - 1) % n]
            else:
                t = (P[min(i + 1, n - 1)] - P[max(i - 1, 0)])
            tans.append(t.normalized())
        rings = []
        nv = None
        for i in range(n):
            t = tans[i]
            if up is not None:
                nv = Vector(up) - t * Vector(up).dot(t)
                if nv.length < 1e-6:
                    nv = t.orthogonal()
                nv = nv.normalized()
            else:
                if nv is None:
                    nv = t.orthogonal().normalized()
                else:
                    nv = (nv - t * nv.dot(t))
                    nv = nv.normalized() if nv.length > 1e-6 else t.orthogonal().normalized()
            bv = t.cross(nv).normalized()
            ring = []
            for j in range(sides):
                a = TAU * j / sides
                ring.append(s.bm.verts.new(T @ (P[i] + (nv * math.cos(a) + bv * math.sin(a)) * rs[i])))
            rings.append(ring)
        cnt = n if closed else n - 1
        for i in range(cnt):
            a, b = rings[i], rings[(i + 1) % n]
            for j in range(sides):
                j2 = (j + 1) % sides
                try:
                    s.bm.faces.new((a[j], b[j], b[j2], a[j2]))
                except ValueError:
                    pass
        if cap and not closed:
            for ring in (rings[0], rings[-1]):
                try:
                    f = s.bm.faces.new(ring)
                except ValueError:
                    pass

    def sweep(s, path, prof, wdir=(1, 0, 0)):
        """Sweep a flat profile [(u, v)] (u along wdir, v along the in-plane normal) along `path` (points in one plane)."""
        P = [Vector(p) for p in path]
        W = Vector(wdir).normalized()
        n = len(P)
        rings = []
        for i in range(n):
            t = (P[min(i + 1, n - 1)] - P[max(i - 1, 0)]).normalized()
            nrm = W.cross(t).normalized()
            rings.append([s.bm.verts.new(P[i] + W * u + nrm * v) for (u, v) in prof])
        m = len(prof)
        for i in range(n - 1):
            for j in range(m):
                j2 = (j + 1) % m
                try:
                    s.bm.faces.new((rings[i][j], rings[i + 1][j], rings[i + 1][j2], rings[i][j2]))
                except ValueError:
                    pass
        for ring in (rings[0], rings[-1]):
            try:
                s.bm.faces.new(ring)
            except ValueError:
                pass

    def prism(s, pts2d, thick, M=None):
        """Extrude a convex-ish 2D outline (x, y) by thick along z (centred)."""
        top = [s.bm.verts.new((x, y, thick / 2)) for (x, y) in pts2d]
        bot = [s.bm.verts.new((x, y, -thick / 2)) for (x, y) in pts2d]
        if M is not None:
            for v in top + bot:
                v.co = M @ v.co
        try:
            s.bm.faces.new(top[::-1])
            s.bm.faces.new(bot)
        except ValueError:
            pass
        m = len(pts2d)
        for i in range(m):
            j = (i + 1) % m
            try:
                s.bm.faces.new((bot[i], bot[j], top[j], top[i]))
            except ValueError:
                pass

    def deform(s, fn):
        for v in s.bm.verts:
            v.co = fn(v.co.copy())

    def bounds(s):
        xs = [v.co for v in s.bm.verts]
        lo = Vector((min(p.x for p in xs), min(p.y for p in xs), min(p.z for p in xs)))
        hi = Vector((max(p.x for p in xs), max(p.y for p in xs), max(p.z for p in xs)))
        return lo, hi

    def xform(s, M):
        bmesh.ops.transform(s.bm, matrix=M, verts=s.bm.verts)

    def make(s, col, name, mat, sharp=42, smooth=True):
        bm = s.bm
        if not bm.verts:
            bm.free()
            return None
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
        bm.normal_update()
        for e in bm.edges:
            if len(e.link_faces) == 2:
                try:
                    e.smooth = e.link_faces[0].normal.angle(e.link_faces[1].normal) < math.radians(sharp)
                except ValueError:
                    e.smooth = True
        for f in bm.faces:
            f.smooth = smooth
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        if mat is not None:
            me.materials.append(mat)
        return core.link(col, name, me)


def resample(path, step):
    """Points along a polyline at a fixed step: [(point, tangent)]."""
    P = [Vector(p) for p in path]
    out = []
    carry = 0.0
    for a, b in zip(P[:-1], P[1:]):
        L = (b - a).length
        if L < 1e-9:
            continue
        d = (b - a) / L
        t = carry
        while t < L:
            out.append((a + d * t, d))
            t += step
        carry = t - L
    return out


def smooth_path(pts, per=6):
    """Catmull-Rom through points."""
    P = [Vector(p) for p in pts]
    out = []
    n = len(P)
    for i in range(n - 1):
        p0, p1, p2, p3 = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, n - 1)]
        for k in range(per):
            t = k / per
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1])
    return out


def hull_upper(pts):
    """Upper convex hull of (y, h) points, left to right."""
    pts = sorted(set(pts))
    h = []
    for p in pts:
        while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) >= 0:
            h.pop()
        h.append(p)
    return h


# ---------------------------------------------------------------------------------------------------------------- materials


def _in(sock, v):
    if v is None:
        return
    if hasattr(v, "node"):
        sock.id_data.links.new(v, sock)
    else:
        try:
            sock.default_value = v
        except (TypeError, ValueError):
            sock.default_value = tuple(v) + (1.0,)


class G:
    def __init__(s, m):
        m.use_nodes = True
        s.nt = m.node_tree
        s.nt.nodes.clear()
        s.out = s.n("ShaderNodeOutputMaterial")
        s.b = s.n("ShaderNodeBsdfPrincipled")
        s.nt.links.new(s.b.outputs["BSDF"], s.out.inputs["Surface"])
        s._co = None
        s._geo = None

    def n(s, t, **k):
        nd = s.nt.nodes.new(t)
        for a, v in k.items():
            setattr(nd, a, v)
        return nd

    def co(s):
        if s._co is None:
            s._co = s.n("ShaderNodeTexCoord").outputs["Object"]
        return s._co

    def geo(s):
        if s._geo is None:
            s._geo = s.n("ShaderNodeNewGeometry")
        return s._geo

    def scaled(s, sc=(1, 1, 1)):
        mp = s.n("ShaderNodeMapping")
        _in(mp.inputs["Vector"], s.co())
        mp.inputs["Scale"].default_value = sc
        return mp.outputs["Vector"]

    def noise(s, scale, detail=5.0, rough=0.5, dist=0.0, vec=None):
        nn = s.n("ShaderNodeTexNoise", noise_dimensions="3D")
        _in(nn.inputs["Vector"], vec if vec is not None else s.co())
        nn.inputs["Scale"].default_value = scale
        nn.inputs["Detail"].default_value = detail
        nn.inputs["Roughness"].default_value = rough
        nn.inputs["Distortion"].default_value = dist
        return nn.outputs["Fac"]

    def vor(s, scale, vec=None, edge=False, rand=1.0):
        v = s.n("ShaderNodeTexVoronoi", voronoi_dimensions="3D", feature="DISTANCE_TO_EDGE" if edge else "F1")
        _in(v.inputs["Vector"], vec if vec is not None else s.co())
        v.inputs["Scale"].default_value = scale
        v.inputs["Randomness"].default_value = rand
        return v.outputs["Distance"]

    def ramp(s, fac, stops, color=False):
        r = s.n("ShaderNodeValToRGB")
        els = r.color_ramp.elements
        while len(els) < len(stops):
            els.new(0.5)
        for e, (p, c) in zip(els, stops):
            e.position = p
            if not isinstance(c, (tuple, list)):
                c = (c, c, c, 1.0)
            elif len(c) == 3:
                c = tuple(c) + (1.0,)
            e.color = c
        _in(r.inputs["Fac"], fac)
        return r.outputs["Color"]

    def ramp1(s, fac, a, b, c, d):
        """float ramp: below a -> 0, above b -> 1 (c,d are the output levels)."""
        r = s.n("ShaderNodeMapRange", clamp=True)
        _in(r.inputs["Value"], fac)
        r.inputs["From Min"].default_value = a
        r.inputs["From Max"].default_value = b
        r.inputs["To Min"].default_value = c
        r.inputs["To Max"].default_value = d
        return r.outputs["Result"]

    def math(s, op, a, b=None, c=None, clamp=False):
        m = s.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        _in(m.inputs[0], a)
        if b is not None:
            _in(m.inputs[1], b)
        if c is not None:
            _in(m.inputs[2], c)
        return m.outputs[0]

    def mix(s, fac, a, b):
        m = s.n("ShaderNodeMix", data_type="RGBA")
        _in(m.inputs[0], fac)
        rg = [i for i in m.inputs if i.type == "RGBA"]
        _in(rg[0], a)
        _in(rg[1], b)
        return [o for o in m.outputs if o.type == "RGBA"][0]

    def edge(s, radius=0.003, k=12.0):
        bv = s.n("ShaderNodeBevel")
        bv.inputs["Radius"].default_value = radius
        d = s.n("ShaderNodeVectorMath", operation="DOT_PRODUCT")
        _in(d.inputs[0], bv.outputs["Normal"])
        _in(d.inputs[1], s.geo().outputs["Normal"])
        one = s.math("SUBTRACT", 1.0, d.outputs["Value"])
        return s.math("MULTIPLY", one, k, clamp=True)

    def up_mask(s, lo=0.35, k=2.5):
        sp = s.n("ShaderNodeSeparateXYZ")
        _in(sp.inputs[0], s.geo().outputs["Normal"])
        return s.math("MULTIPLY", s.math("SUBTRACT", sp.outputs["Z"], lo), k, clamp=True)

    def dust(s, color, amount=1.0, scale=30.0):
        up = s.up_mask()
        nz = s.ramp1(s.noise(scale, 4, 0.6), 0.35, 0.7, 0.0, 1.0)
        m = s.math("MULTIPLY", s.math("MULTIPLY", up, nz), amount, clamp=True)
        return s.mix(s.math('MULTIPLY', m, 0.3), color, (0.12, 0.108, 0.09)), m

    def bump(s, h, strength=0.3, dist=0.002):
        b = s.n("ShaderNodeBump")
        _in(b.inputs["Height"], h)
        b.inputs["Strength"].default_value = strength
        b.inputs["Distance"].default_value = dist
        s.nt.links.new(b.outputs["Normal"], s.b.inputs["Normal"])

    def set(s, name, v):
        _in(s.b.inputs[name], v)


def _get(name, fn):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    try:
        fn(m)
    except Exception:
        traceback.print_exc()
    return m


def metal_mat(name, ca, cb, rough=0.4, patch=None, patch_amt=0.5, patch_scale=2.0, patch_rough=0.8, patch_metal=0.2,
              edge_col=(0.45, 0.42, 0.38), pit=0.4, scale=6.0, dusty=0.7):
    def fn(m):
        g = G(m)
        base = g.ramp(g.noise(scale, 6, 0.6), [(0.3, ca), (0.7, cb)])
        col = base
        pm = None
        if patch is not None:
            lo = 1.0 - patch_amt
            pm = g.ramp1(g.noise(patch_scale, 5, 0.62, 0.3), lo - 0.03, lo + 0.14, 0.0, 1.0)
            pcol = g.ramp(g.noise(patch_scale * 3.0, 4, 0.5), [(0.3, patch[0]), (0.7, patch[1])])
            col = g.mix(pm, col, pcol)
        ed = g.edge(0.0025, 14.0)
        col = g.mix(g.math("MULTIPLY", ed, 0.85, clamp=True), col, edge_col)
        col, dm = g.dust(col, dusty, 26.0)
        g.set("Base Color", col)
        r = rough
        if pm is not None:
            r = g.math("ADD", rough, g.math("MULTIPLY", pm, patch_rough - rough))
            g.set("Metallic", g.math("SUBTRACT", 1.0, g.math("MULTIPLY", pm, 1.0 - patch_metal)))
        else:
            g.set("Metallic", 1.0)
        r = g.math("ADD", r, g.math("MULTIPLY", dm, 0.6), clamp=True)
        g.set("Roughness", r)
        g.bump(g.math("ADD", g.noise(140.0, 3, 0.6), g.math("MULTIPLY", g.noise(22.0, 4, 0.55), 0.5)), pit, 0.0015)
    return _get(name, fn)


def m_iron():
    return metal_mat("MAT_lab2_table_iron", (0.03, 0.028, 0.027), (0.085, 0.072, 0.06), 0.5,
                     patch=((0.26, 0.09, 0.035), (0.46, 0.2, 0.07)), patch_amt=0.38, patch_scale=1.7, patch_rough=0.92, patch_metal=0.1)


def m_chain():
    return metal_mat("MAT_lab2_table_chain", (0.045, 0.04, 0.036), (0.11, 0.095, 0.08), 0.45,
                     patch=((0.25, 0.09, 0.035), (0.42, 0.18, 0.06)), patch_amt=0.3, patch_scale=3.5, patch_rough=0.9, patch_metal=0.1, edge_col=(0.4, 0.37, 0.33))


def _retex(objs, mat):
    for o in (objs if isinstance(objs, (list, tuple)) else [objs]):
        try:
            o.data.materials.clear()
            o.data.materials.append(mat)
        except Exception:
            pass


def m_brass():
    return metal_mat("MAT_lab2_table_brass", (0.5, 0.33, 0.09), (0.78, 0.55, 0.2), 0.28,
                     patch=((0.07, 0.04, 0.02), (0.18, 0.1, 0.04)), patch_amt=0.3, patch_scale=3.0, patch_rough=0.55, patch_metal=0.6,
                     edge_col=(0.95, 0.75, 0.38), pit=0.2)


def m_copper():
    return metal_mat("MAT_lab2_table_copper", (0.55, 0.22, 0.1), (0.8, 0.36, 0.18), 0.3,
                     patch=((0.07, 0.36, 0.3), (0.2, 0.55, 0.45)), patch_amt=0.33, patch_scale=2.4, patch_rough=0.75, patch_metal=0.05,
                     edge_col=(0.95, 0.55, 0.35), pit=0.3)


def m_leather(tag="strap", ca=(0.04, 0.02, 0.011), cb=(0.085, 0.045, 0.022), grain=900.0):
    def fn(m):
        g = G(m)
        mott = g.ramp(g.noise(7.0, 6, 0.6), [(0.25, ca), (0.75, cb)])
        wear = g.ramp1(g.noise(3.0, 4, 0.5), 0.5, 0.8, 0.0, 1.0)
        col = g.mix(g.math("MULTIPLY", wear, 0.4), mott, (0.14, 0.085, 0.05))
        ed = g.edge(0.0015, 10.0)
        col = g.mix(g.math("MULTIPLY", ed, 0.7, clamp=True), col, (0.03, 0.02, 0.012))
        col, dm = g.dust(col, 0.6, 40.0)
        g.set("Base Color", col)
        g.set("Roughness", g.ramp1(g.noise(11.0, 3, 0.5), 0.3, 0.7, 0.34, 0.66))
        g.set("Coat Weight", 0.06)
        g.set("Coat Roughness", 0.4)
        g.bump(g.math("ADD", g.vor(grain), g.math("MULTIPLY", g.noise(25.0, 4, 0.6), 0.5)), 0.18, 0.0006)
    return _get("MAT_lab2_table_leather_" + tag, fn)


def m_oak(tag, ca, cb, stain=0.6, stretch=(1.2, 70.0, 70.0), blotch=(0.02, 0.012, 0.008)):
    def fn(m):
        g = G(m)
        sv = g.scaled(stretch)
        grain = g.noise(1.0, 7, 0.65, 0.4, vec=sv)
        base = g.ramp(grain, [(0.3, ca), (0.7, cb)])
        fine = g.ramp1(g.noise(1.0, 3, 0.5, 0.0, vec=g.scaled((3.0, 260.0, 260.0))), 0.4, 0.62, 0.0, 0.5)
        base = g.mix(fine, base, (ca[0] * 0.5, ca[1] * 0.5, ca[2] * 0.5))
        bl = g.ramp1(g.noise(2.4, 5, 0.6, 0.5), 0.5 - 0.14 * stain, 0.7 - 0.1 * stain, 0.0, 1.0)
        base = g.mix(g.math("MULTIPLY", bl, 1.0), base, blotch)
        base, dm = g.dust(base, 0.7, 30.0)
        g.set("Base Color", base)
        g.set("Roughness", g.math("ADD", 0.5, g.math("MULTIPLY", g.noise(9.0, 3, 0.5), 0.35), clamp=True))
        g.bump(g.math("ADD", grain, g.math("MULTIPLY", g.noise(1.0, 3, 0.5, 0.0, vec=g.scaled((2.0, 400.0, 400.0))), 0.4)), 0.35, 0.0008)
    return _get("MAT_lab2_table_oak_" + tag, fn)


def m_pallet():
    return m_oak("pallet", (0.055, 0.03, 0.015), (0.13, 0.07, 0.032), 1.0, blotch=(0.014, 0.0055, 0.003))


def m_stool():
    return m_oak("stool", (0.13, 0.075, 0.04), (0.24, 0.14, 0.07), 0.5, stretch=(60.0, 60.0, 1.3))


def m_paper():
    def fn(m):
        g = G(m)
        col = g.ramp(g.noise(9.0, 5, 0.6), [(0.3, (0.62, 0.54, 0.36)), (0.7, (0.78, 0.7, 0.5))])
        col, dm = g.dust(col, 0.6)
        g.set("Base Color", col)
        g.set("Roughness", 0.9)
        g.bump(g.noise(180.0, 3, 0.6), 0.2, 0.0006)
    return _get("MAT_lab2_table_paper", fn)


def m_cork():
    def fn(m):
        g = G(m)
        v = g.vor(260.0)
        col = g.ramp(g.noise(30.0, 5, 0.6), [(0.3, (0.3, 0.19, 0.09)), (0.7, (0.5, 0.34, 0.17))])
        col = g.mix(g.ramp1(v, 0.0, 0.5, 1.0, 0.0), col, (0.1, 0.06, 0.03))
        col, dm = g.dust(col, 0.8)
        g.set("Base Color", col)
        g.set("Roughness", 0.85)
        g.bump(g.math("ADD", v, g.noise(60.0, 4, 0.6)), 0.8, 0.002)
    return _get("MAT_lab2_table_cork", fn)


def m_cloth():
    def fn(m):
        g = G(m)
        col = g.ramp(g.noise(8.0, 5, 0.6), [(0.3, (0.2, 0.14, 0.06)), (0.7, (0.38, 0.28, 0.13))])
        wax = g.ramp1(g.noise(5.0, 4, 0.5), 0.45, 0.65, 0.0, 1.0)
        col = g.mix(wax, col, (0.2, 0.12, 0.04))
        col, dm = g.dust(col, 0.5, 40.0)
        g.set("Base Color", col)
        g.set("Roughness", g.math("SUBTRACT", 0.85, g.math("MULTIPLY", wax, 0.4)))
        g.bump(g.math("ADD", g.noise(260.0, 2, 0.5), g.vor(420.0)), 0.5, 0.0008)
    return _get("MAT_lab2_table_cloth", fn)


def m_twine():
    def fn(m):
        g = G(m)
        g.set("Base Color", g.ramp(g.noise(300.0, 3, 0.5), [(0.3, (0.3, 0.22, 0.11)), (0.7, (0.5, 0.39, 0.2))]))
        g.set("Roughness", 0.9)
    return _get("MAT_lab2_table_twine", fn)


def m_wax():
    def fn(m):
        g = G(m)
        col = g.ramp(g.noise(14.0, 4, 0.5), [(0.3, (0.22, 0.02, 0.012)), (0.7, (0.4, 0.05, 0.03))])
        g.set("Base Color", col)
        g.set("Roughness", 0.35)
        g.set("Coat Weight", 0.3)
        g.bump(g.noise(40.0, 4, 0.6), 0.4, 0.002)
    return _get("MAT_lab2_table_sealwax", fn)


def m_porcelain():
    def fn(m):
        g = G(m)
        col = g.mix(g.ramp1(g.vor(55.0, edge=True), 0.0, 0.015, 1.0, 0.0), (0.74, 0.72, 0.66), (0.4, 0.35, 0.25))
        col, dm = g.dust(col, 0.5)
        g.set("Base Color", col)
        g.set("Roughness", 0.12)
        g.set("Coat Weight", 0.4)
        g.bump(g.noise(90.0, 3, 0.5), 0.1, 0.0005)
    return _get("MAT_lab2_table_porcelain", fn)


def m_enamel():
    def fn(m):
        g = G(m)
        col = g.mix(g.ramp1(g.noise(4.0, 4, 0.5), 0.45, 0.75, 0.0, 0.55), (0.62, 0.62, 0.55), (0.26, 0.2, 0.12))
        chip = g.math("MULTIPLY", g.edge(0.003, 14.0), g.ramp1(g.noise(30.0, 3, 0.6), 0.5, 0.58, 0.0, 1.0), clamp=True)
        col = g.mix(chip, col, (0.025, 0.022, 0.02))
        col, dm = g.dust(col, 0.7)
        g.set("Base Color", col)
        g.set("Roughness", g.math("ADD", 0.12, g.math("MULTIPLY", chip, 0.7)))
        g.set("Metallic", g.math("MULTIPLY", chip, 0.8, clamp=True))
        g.set("Coat Weight", 0.5)
        g.bump(g.noise(60.0, 3, 0.5), 0.12, 0.0006)
    return _get("MAT_lab2_table_enamel", fn)


def m_bone():
    def fn(m):
        g = G(m)
        col = g.ramp(g.noise(40.0, 5, 0.6), [(0.3, (0.5, 0.42, 0.28)), (0.7, (0.72, 0.64, 0.46))])
        g.set("Base Color", col)
        g.set("Roughness", 0.55)
        g.set("Subsurface Weight", 0.2)
        g.bump(g.noise(120.0, 4, 0.6), 0.3, 0.001)
    return _get("MAT_lab2_table_bone", fn)


def m_flesh(tag, ca, cb, sss=0.35, scale=18.0, bump=0.5, rough=0.45, vein=None):
    def fn(m):
        g = G(m)
        col = g.ramp(g.noise(scale, 6, 0.6), [(0.3, ca), (0.7, cb)])
        if vein is not None:
            vm = g.ramp1(g.vor(scale * 0.9, edge=True), 0.0, 0.07, 1.0, 0.0)
            col = g.mix(g.math("MULTIPLY", vm, 0.7), col, vein)
        g.set("Base Color", col)
        g.set("Roughness", rough)
        g.set("Subsurface Weight", sss)
        g.set("Subsurface Radius", (0.9, 0.3, 0.18))
        g.set("Subsurface Scale", 0.01)
        g.bump(g.math("ADD", g.noise(scale * 4.0, 4, 0.6), g.math("MULTIPLY", g.vor(scale * 2.2), 0.5)), bump, 0.0015)
    return _get("MAT_lab2_table_flesh_" + tag, fn)


def m_plain(name, col, rough=0.5, coat=0.0):
    def fn(m):
        g = G(m)
        g.set("Base Color", col)
        g.set("Roughness", rough)
        if coat:
            g.set("Coat Weight", coat)
    return _get("MAT_lab2_table_" + name, fn)


def m_fluid(tag, col, dens, absorb=None, scat=0.0, ior=1.33, cloud=0.0):
    def fn(m):
        g = G(m)
        gl = g.n("ShaderNodeBsdfGlossy")
        gl.inputs["Roughness"].default_value = 0.03
        tr = g.n("ShaderNodeBsdfTransparent")
        fr = g.n("ShaderNodeFresnel")
        fr.inputs["IOR"].default_value = ior
        mx = g.n("ShaderNodeMixShader")
        g.nt.links.new(fr.outputs["Fac"], mx.inputs[0])
        g.nt.links.new(tr.outputs[0], mx.inputs[1])
        g.nt.links.new(gl.outputs[0], mx.inputs[2])
        g.nt.links.new(mx.outputs[0], g.out.inputs["Surface"])
        vol = g.n("ShaderNodeVolumePrincipled")
        vol.inputs["Color"].default_value = (tuple(c * 0.6 + 0.4 for c in col) if cloud > 0 else tuple(col)) + (1.0,)
        vol.inputs["Density"].default_value = dens
        if cloud > 0:                                     # slightly cloudy: the density wanders through the spirit
            nzv = g.ramp1(g.noise(5.0, 3, 0.5), 0.3, 0.7, 1.0 - cloud * 0.6, 1.0 + cloud * 0.6)
            _in(vol.inputs["Density"], g.math("MULTIPLY", nzv, dens))
        try:
            vol.inputs["Absorption Color"].default_value = tuple(absorb or col) + (1.0,)
        except Exception:
            pass
        try:
            vol.inputs["Anisotropy"].default_value = 0.3
        except Exception:
            pass
        g.nt.links.new(vol.outputs["Volume"], g.out.inputs["Volume"])
    return _get("MAT_lab2_table_fluid_" + tag, fn)


def m_label(i):
    name = "MAT_lab2_table_label_%d" % i

    def fn(m):
        im = label_image(i)
        g = G(m)
        tx = g.n("ShaderNodeTexImage")
        tx.image = im
        col, dm = g.dust(tx.outputs["Color"], 0.5)
        g.set("Base Color", col)
        g.set("Roughness", 0.9)
    return _get(name, fn)


def label_image(seed, w=768, h=576):
    name = "LAB2_Table_label_img_%d" % seed
    im = bpy.data.images.get(name)
    if im is not None:
        return im
    sc = w / 256.0
    rng = np.random.default_rng(seed + 100)
    yy, xx = np.mgrid[0:h, 0:w]
    gy, gx = np.linspace(0, 3, h), np.linspace(0, 5, w)
    grid = rng.random((4, 6))
    gi = np.clip(gy.astype(int), 0, 2)
    gj = np.clip(gx.astype(int), 0, 4)
    fy, fx = (gy - gi)[:, None], (gx - gj)[None, :]
    low = (grid[gi][:, gj] * (1 - fy) * (1 - fx) + grid[gi + 1][:, gj] * fy * (1 - fx) + grid[gi][:, gj + 1] * (1 - fy) * fx + grid[gi + 1][:, gj + 1] * fy * fx)
    for _ in range(int(sc * 6)):
        low = (low + np.roll(low, 1, 0) + np.roll(low, -1, 0) + np.roll(low, 1, 1) + np.roll(low, -1, 1)) / 5.0
    img = np.ones((h, w, 3), np.float32) * np.array([0.82, 0.78, 0.66], np.float32)
    img *= (0.86 + 0.24 * low)[..., None]
    for _ in range(rng.integers(2, 5)):
        cx, cy, rr = rng.random() * w, rng.random() * h, (12 + rng.random() * 30) * sc
        img *= (1 - 0.3 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rr * rr)))[..., None] * np.array([1, 0.92, 0.8])
    img += (rng.random((h, w, 1)) - 0.5) * 0.04
    ink = np.zeros((h, w), np.float32)

    def stamp(x, y, r):
        x, y, r = x * sc, y * sc, r * sc
        pad = int(r + 2)
        y0, y1, x0, x1 = max(int(y) - pad, 0), min(int(y) + pad + 1, h), max(int(x) - pad, 0), min(int(x) + pad + 1, w)
        if y1 <= y0 or x1 <= x0:
            return
        sub = ink[y0:y1, x0:x1]
        d = np.hypot(xx[y0:y1, x0:x1] - x, yy[y0:y1, x0:x1] - y)
        np.maximum(sub, np.clip(r + 0.8 - d, 0, 1), out=sub)

    def seg(x0, y0, x1, y1, r):
        n = int(max(abs(x1 - x0), abs(y1 - y0)) * sc * 0.7) + 1
        for t in range(n + 1):
            u = t / n
            stamp(x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, r)
    k0 = int(sc * 2)
    ink[10 * int(sc):10 * int(sc) + k0, 10 * int(sc):w - 10 * int(sc)] = 0.5
    ink[h - 10 * int(sc) - k0:h - 10 * int(sc), 10 * int(sc):w - 10 * int(sc)] = 0.5
    ink[10 * int(sc):h - 10 * int(sc), 10 * int(sc):10 * int(sc) + k0] = 0.5
    ink[10 * int(sc):h - 10 * int(sc), w - 10 * int(sc) - k0:w - 10 * int(sc)] = 0.5
    nl = int(rng.integers(3, 6))
    for k in range(nl):
        y0 = 36 + k * 28 + rng.normal(0, 1.2)
        x = 28 + rng.random() * 6
        big = (k == 0)
        xe = 256 - 30 - (rng.random() * 60 if not big else 25)
        amp0 = 3.2 if big else 2.0
        while x < xe:
            ln = rng.uniform(10, 34) if not big else rng.uniform(18, 50)
            om = rng.uniform(1.3, 2.4)
            amp = amp0 * rng.uniform(0.6, 1.3)
            ph = rng.random() * 6
            px = x
            py = y0
            for t in range(int(ln * 1.5)):
                xx_ = x + t / 1.5
                yy_ = y0 + amp * math.sin(om * xx_ + ph) * (1 + 0.5 * math.sin(xx_ * 0.37)) - 0.04 * (xx_ - x)
                seg(px, py, xx_, yy_, 0.42 if not big else 0.75)
                px, py = xx_, yy_
                if xx_ >= xe:
                    break
            x += ln + 4 + rng.random() * 5
    img = img * (1 - ink[..., None] * 0.9) + np.array([0.04, 0.03, 0.025]) * ink[..., None] * 0.9
    v = np.clip(1.0 - 0.6 * (np.maximum(np.abs(xx - w / 2) / (w / 2), np.abs(yy - h / 2) / (h / 2)) ** 5), 0, 1)
    img *= (0.55 + 0.45 * v)[..., None]
    rgba = np.concatenate([np.clip(img, 0, 1), np.ones((h, w, 1), np.float32)], axis=2)
    im = bpy.data.images.new(name, w, h)
    im.pixels.foreach_set(rgba[::-1].astype(np.float32).ravel())
    try:
        im.pack()
    except Exception:
        pass
    return im


GLASS = {}


def glass(i):
    tints = [(0.62, 0.78, 0.66), (0.7, 0.8, 0.72), (0.6, 0.72, 0.7), (0.78, 0.74, 0.58)]
    k = i % len(tints)
    if k not in GLASS:
        GLASS[k] = mats.old_glass(tint=tints[k], rough=0.05 + 0.01 * k, name="MAT_lab2_table_glass_%d" % k)
    return GLASS[k]


def bottle_glass(kind):
    tints = {"amber": (0.75, 0.38, 0.1), "green": (0.2, 0.5, 0.22), "blue": (0.25, 0.4, 0.7), "clear": (0.8, 0.85, 0.82)}
    return mats.old_glass(tint=tints[kind], rough=0.05, name="MAT_lab2_table_bglass_" + kind)


# ---------------------------------------------------------------------------------------------------------------- small hardware


def rivet(b, loc, normal, r=0.0065, h=0.0045):
    prof = rnd([(0, 0), (r * 1.0, 0), (r * 0.98, h * 0.35), (r * 0.8, h * 0.85), (0, h)], [0, 0, 0.0015, 0.002, 0], 3)
    b.lathe(prof, loc, 16, M=rot_to(normal))


def bolt(b, loc, normal, af=0.016, h=0.009, washer=True, sides=6, phase=0.0):
    M = rot_to(normal)
    z0 = 0.0
    if washer:
        b.lathe(rnd([(0, 0), (af * 0.95, 0), (af * 0.95, 0.0022), (0, 0.0022)]), loc, 24, M=M)
        z0 = 0.0022
    r = af * 0.58
    prof = [(0, z0), (r * 0.96, z0), (r, z0 + h * 0.12), (r, z0 + h * 0.7), (r * 0.88, z0 + h), (0, z0 + h)]
    b.lathe(prof, loc, sides, M=M, phase=phase)


def wing_nut(b, loc, normal, s=0.012):
    M = rot_to(normal)
    b.lathe(rnd([(0, 0), (s * 0.55, 0), (s * 0.5, s * 0.5), (s * 0.3, s * 0.8), (0, s * 0.8)], [0, 0, 0.002, 0.002, 0], 3), loc, 24, M=M)
    for sg in (-1, 1):
        wing = Matrix.Translation(Vector(loc)) @ M
        b.box((0, 0, 0), (0.001, 0.001, 0.001), 0)  # noop keeps merge order simple
        b2 = bmesh.new()
        pts = [(sg * s * 0.3, 0.0), (sg * s * 1.5, s * 0.35), (sg * s * 1.55, s * 1.05), (sg * s * 0.9, s * 0.8), (sg * s * 0.3, s * 0.55)]
        top = [b2.verts.new((x, 0.002, z + s * 0.1)) for (x, z) in pts]
        bot = [b2.verts.new((x, -0.002, z + s * 0.1)) for (x, z) in pts]
        try:
            b2.faces.new(top[::-1] if sg > 0 else top)
            b2.faces.new(bot if sg > 0 else bot[::-1])
        except ValueError:
            pass
        for i in range(len(pts)):
            j = (i + 1) % len(pts)
            try:
                b2.faces.new((bot[i], bot[j], top[j], top[i]) if sg > 0 else (bot[j], bot[i], top[i], top[j]))
            except ValueError:
                pass
        b.merge(b2, wing)


def ring_link(b, c, R, wire, plane_normal, sides=14, seg=40):
    """A circular ring (torus) with centre c lying in the plane with `plane_normal`."""
    M = rot_to(plane_normal)
    pts = [(R * math.cos(TAU * k / seg), R * math.sin(TAU * k / seg), 0) for k in range(seg)]
    b.tube(pts, wire, sides, closed=True, up=(0, 0, 1), M=Matrix.Translation(c) @ M)


# ---------------------------------------------------------------------------------------------------------------- the table


STATIONS = {
    # station x: (lateral offset, height above the pallet) of the sheeted figure's cross-section, one side
    -0.58: [(0.313, 0.132), (0.288, 0.187), (0.263, 0.2), (0.238, 0.217), (0.213, 0.231), (0.188, 0.238), (0.138, 0.244), (0.113, 0.272), (0.088, 0.294), (0.038, 0.286), (0.0, 0.28)],
    -0.12: [(0.488, 0.006), (0.438, 0.039), (0.413, 0.09), (0.388, 0.113), (0.338, 0.125), (0.288, 0.117), (0.263, 0.111), (0.238, 0.148), (0.213, 0.275), (0.163, 0.307),
            (0.113, 0.315), (0.088, 0.339), (0.062, 0.339), (0.0, 0.324)],
    0.40: [(0.288, 0.054), (0.263, 0.074), (0.238, 0.085), (0.213, 0.189), (0.188, 0.237), (0.138, 0.243), (0.088, 0.232), (0.038, 0.255), (0.0, 0.214)],
}


def build_table(col, S):
    Zp = S.TABLE["top"]
    iron, brass, copper = m_iron(), m_brass(), m_copper()
    HX, HY = 1.15, 0.5

    # --- pallet (thin stained planks, top exactly at Zp)
    b = B()
    n = 4
    wpl = 0.97 / n
    for i in range(n):
        y = -0.485 + wpl * (i + 0.5)
        b.box((0, y, Zp - 0.0125), (2.26, wpl - 0.0018, 0.025), 0.0035)
    b.make(col, "LAB2_Table_Pallet", m_pallet(), sharp=50)

    # --- bed: oak planks under the pallet, inside the iron rails
    b = B()
    for i in range(6):
        y = -0.4 + 0.16 * i
        b.box((0, y, Zp - 0.025 - 0.028), (2.12, 0.157, 0.056), 0.004)
    b.make(col, "LAB2_Table_Bed", m_oak("bed", (0.09, 0.05, 0.026), (0.17, 0.1, 0.05), 0.9), sharp=50)

    # --- iron rail frame
    b = B()
    zc = Zp - 0.025 - 0.08  # rail centre: top at the underside of the pallet (touching)
    b.box((0, -0.465, zc), (2.30, 0.07, 0.16), 0.006)
    b.box((0, 0.465, zc), (2.30, 0.07, 0.16), 0.006)
    b.box((-1.115, 0, zc), (0.07, 0.86, 0.16), 0.006)
    b.box((1.115, 0, zc), (0.07, 0.86, 0.16), 0.006)
    # bottom flanges carrying the bed
    b.box((0, -0.41, zc - 0.07), (2.2, 0.04, 0.02), 0.003)
    b.box((0, 0.41, zc - 0.07), (2.2, 0.04, 0.02), 0.003)
    # cross bars under the bed
    for x in (-0.82, -0.41, 0.0, 0.41, 0.82):
        b.box((x, 0, zc - 0.09), (0.05, 0.9, 0.018), 0.003)
    b.box((0, 0, zc - 0.11), (2.1, 0.06, 0.02), 0.003)
    rng = random.Random(11)
    # rivets and bolts on the outer faces
    for side in (-1, 1):
        for k in range(21):
            x = -1.04 + 0.104 * k + rng.uniform(-0.004, 0.004)
            for zz in (zc - 0.05, zc + 0.05):
                rivet(b, (x, side * 0.5, zz), (0, side, 0), r=0.0062 + rng.uniform(-0.0006, 0.0006))
    for ex in (-1, 1):
        for k in range(8):
            y = -0.35 + 0.1 * k
            for zz in (zc - 0.05, zc + 0.05):
                rivet(b, (ex * 1.15, y, zz), (ex, 0, 0), r=0.0062 + rng.uniform(-0.0006, 0.0006))
    for sx in (-1, 1):
        for sy in (-1, 1):
            bolt(b, (sx * 1.15, sy * 0.44, zc + 0.0), (sx, 0, 0), 0.015, 0.011, phase=rng.uniform(0, 1))
    b.make(col, "LAB2_Table_Frame", iron, sharp=45)

    # --- legs: cast iron, turned, with floor pads
    b = B()
    legs = [(sx * 0.93, sy * 0.38) for sx in (-1, 1) for sy in (-1, 1)]
    zt = zc - 0.1
    zf = S.FLOOR
    for (x, y) in legs:
        prof = rnd([(0, zf), (0.078, zf), (0.078, zf + 0.018), (0.052, zf + 0.03), (0.036, zf + 0.075), (0.034, zf + 0.35), (0.042, zf + 0.5),
                    (0.047, zf + 0.52), (0.047, zf + 0.56), (0.037, zf + 0.58), (0.037, zt - zf - 0.1 + zf), (0.055, zt - 0.05), (0.055, zt), (0, zt)],
                   [0, 0, 0.004, 0.012, 0.02, 0.03, 0.006, 0.003, 0.003, 0.004, 0.006, 0.006, 0.003, 0], 3)
        b.lathe(prof, (x, y, 0), 48, phase=rng.uniform(0, 1))
        for k in range(4):
            a = TAU * k / 4 + 0.4
            bolt(b, (x + 0.063 * math.cos(a), y + 0.063 * math.sin(a), zf + 0.018), (0, 0, 1), 0.014, 0.01, phase=a)
    # stretchers
    for y in (-0.38, 0.38):
        b.box((0, y, zf + 0.26), (1.86, 0.03, 0.045), 0.004)
    for x in (-0.93, 0.93):
        b.box((x, 0, zf + 0.26), (0.03, 0.76, 0.045), 0.004)
    b.box((0, 0, zf + 0.30), (1.8, 0.04, 0.05), 0.004)
    b.make(col, "LAB2_Table_Legs", iron, sharp=45)

    # --- straps over the sheeted figure
    leather = m_leather()
    for si, (sx, prof) in enumerate(STATIONS.items()):
        build_strap(col, S, sx, prof, si, leather, iron, brass)

    # --- corner posts with forged rings
    b = B()
    rings = []
    for (sx, sy) in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        px, py = sx * 1.19, sy * 0.53
        # post (square section, chamfered) from the rail bottom region up
        b.box((px, py, zc + 0.15), (0.05, 0.05, 0.52), 0.004)
        # collar plates clasping the rail corner
        b.box((px - sx * 0.02, py - sy * 0.0, zc), (0.07, 0.05, 0.11), 0.004)
        b.box((px, py - sy * 0.02, zc - 0.045), (0.05, 0.07, 0.06), 0.004)
        for kk in range(2):
            bolt(b, (px + sx * 0.0, py + sy * 0.025, zc + 0.02 - 0.05 * kk), (0, sy, 0), 0.011, 0.008, phase=kk)
        # top cap and eye
        ztop = zc + 0.41
        b.lathe(rnd([(0, ztop), (0.03, ztop), (0.03, ztop + 0.012), (0.014, ztop + 0.02), (0, ztop + 0.02)], [0, 0, 0.003, 0.004, 0], 3), (px, py, 0), 24)
        ring_link(b, (px, py, ztop + 0.04), 0.022, 0.0075, (1, 0, 0) if sx else (0, 1, 0), 10, 28)
        # the big ring the chain hangs in
        ring_link(b, (px, py, ztop + 0.04 + 0.034), 0.048, 0.0105, (0, 1, 0), 14, 40)
        rings.append((px, py, ztop + 0.04 + 0.034 + 0.048))
    b.make(col, "LAB2_Table_CornerPosts", iron, sharp=45)

    # --- head clamp and copper electrode, brass terminal posts
    build_head(col, S, zc, iron, brass, copper)
    build_lugs(col, S, zc, iron, brass)
    return rings, zc


def build_strap(col, S, sx, prof, si, leather, iron, brass):
    Zp = S.TABLE["top"]
    pts = [(y, h) for (y, h) in prof]
    allp = [(y, h) for (y, h) in pts] + [(-y, h) for (y, h) in pts]
    hull = hull_upper(allp)
    t = 0.0046
    off = t / 2 + 0.0012
    path = []
    # anchor side (+y): up the rail face, over the pallet edge
    path += [(0.5028, 0.89), (0.5028, 1.0), (0.5028, 1.04), (0.4985, 1.0515), (0.4885, 1.0540), (0.47, Zp + off)]
    # hull from +y to -y, offset upwards
    hp = [(y, Zp + h + off) for (y, h) in hull]
    hp = sorted(hp, key=lambda p: -p[0])
    for (y, z) in hp:
        if y < 0.47 and y > -0.47:
            path.append((y, z))
    path += [(-0.47, Zp + off), (-0.4885, 1.0540), (-0.4985, 1.0515), (-0.5028, 1.04), (-0.5028, 1.0), (-0.5078, 0.975), (-0.5078, 0.9), (-0.5078, 0.80)]
    sp = smooth_path([(sx, y, z) for (y, z) in path], 4)
    w = 0.058
    prof2 = [(-w / 2 + 0.0012, -t / 2), (w / 2 - 0.0012, -t / 2), (w / 2, -t / 2 + 0.0012), (w / 2, t / 2 - 0.0012), (w / 2 - 0.0012, t / 2),
             (-w / 2 + 0.0012, t / 2), (-w / 2, t / 2 - 0.0012), (-w / 2, -t / 2 + 0.0012)]
    # normal of the sweep is W x t: with W = +x and the path running from +y to -y, it points up (+z) on top
    b = B()
    b.sweep(sp, prof2, (1, 0, 0))
    bmesh.ops.recalc_face_normals(b.bm, faces=b.bm.faces)
    strap = b.make(col, "LAB2_Table_Strap_%d" % si, leather, sharp=60)
    # holes through the tail: boolean with cylinders along y
    cut = B()
    for k in range(5):
        z = 0.925 - 0.026 * k
        cut.lathe([(0, -0.02), (0.0034, -0.02), (0.0034, 0.02), (0, 0.02)], (sx, -0.5078, z), 20, M=rot_to((0, 1, 0)))
    co = cut.make(col, "LAB2_Table_StrapCut", None)
    try:
        md = strap.modifiers.new("holes", 'BOOLEAN')
        md.operation = 'DIFFERENCE'
        md.object = co
        md.solver = 'EXACT'
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        ev = strap.evaluated_get(dg)
        me2 = bpy.data.meshes.new_from_object(ev)
        old = strap.data
        strap.modifiers.remove(md)
        strap.data = me2
        bpy.data.meshes.remove(old)
        strap.data.materials.clear()
        strap.data.materials.append(leather)
        for p in strap.data.polygons:
            c = p.center
            p.use_smooth = not (c.z < 1.0 and abs(p.normal.y) > 0.9)
    except Exception:
        traceback.print_exc()
    bpy.data.objects.remove(co, do_unlink=True)
    # stitching as relief along both edges
    b = B()
    L = resample(sp, 0.0085)
    for (p, tg) in L:
        nrm = Vector((1, 0, 0)).cross(tg).normalized()
        for sgn in (-1, 1):
            c = p + Vector((sgn * (w / 2 - 0.0042), 0, 0)) + nrm * (t / 2)
            M = Matrix.Translation(c) @ frame(tg, (1, 0, 0))
            b.box((0, 0, 0), (0.0012, 0.0011, 0.0055), 0.0004, M=M, seg=1)
    b.make(col, "LAB2_Table_StrapStitch_%d" % si, m_leather("thread", (0.2, 0.16, 0.1), (0.3, 0.24, 0.15), 700.0), sharp=60)
    # rail anchor plate and buckle chape plate
    b = B()
    zb = 0.955
    rr = random.Random(100 + si)
    # +y side: plate clamping the strap to the rail, riveted
    b.box((sx, 0.5076, 0.935), (0.082, 0.0045, 0.11), 0.0022)
    for (dx, dz) in ((-0.032, 0.04), (0.032, 0.04), (-0.032, -0.025), (0.032, -0.025), (0, 0.04), (0, -0.025)):
        rivet(b, (sx + dx + rr.uniform(-0.0008, 0.0008), 0.5098, 0.935 + dz), (0, 1, 0), r=0.0052)
    # -y side: chape plate against the rail, the strap passes in front of it, staples carry the buckle
    b.box((sx, -0.5025, 0.92), (0.082, 0.005, 0.12), 0.0022)
    for (dx, dz) in ((-0.034, -0.045), (0.034, -0.045), (-0.034, 0.045), (0.034, 0.045)):
        rivet(b, (sx + dx + rr.uniform(-0.0008, 0.0008), -0.505, 0.92 + dz), (0, -1, 0), r=0.0048)
    for sgx in (-1, 1):
        b.tube([(sx + sgx * 0.0325, -0.505, 0.9325), (sx + sgx * 0.0325, -0.5125, 0.9325), (sx + sgx * 0.0325, -0.517, 0.9325)], 0.0028, 8)
    b.make(col, "LAB2_Table_StrapPlates_%d" % si, iron, sharp=45)
    # buckle: rounded rectangular frame, centre bar, tongue pin
    b = B()
    bw, bh, wr = 0.066, 0.046, 0.0052
    yb = -0.517
    c = (sx, yb, zb)
    pts = []
    rc = 0.009
    for (cx, cz, a0) in ((bw / 2 - rc, bh / 2 - rc, 0), (-bw / 2 + rc, bh / 2 - rc, 90), (-bw / 2 + rc, -bh / 2 + rc, 180), (bw / 2 - rc, -bh / 2 + rc, 270)):
        for k in range(7):
            a = math.radians(a0 + 90 * k / 6)
            pts.append((cx + rc * math.cos(a), 0, cz + rc * math.sin(a)))
    b.tube([(p[0] + sx, yb, p[2] + zb) for p in pts], wr, 12, closed=True, up=(0, 1, 0))
    b.tube([(sx - bw / 2 + 0.004, yb, zb + 0.004), (sx + bw / 2 - 0.004, yb, zb + 0.004)], wr * 0.9, 12)
    # tongue
    tp = [(sx, yb, zb + 0.004), (sx, yb - 0.0012, zb - 0.006), (sx, yb + 0.003, zb - 0.02), (sx, -0.5085, 0.926)]
    b.tube(smooth_path(tp, 4), [0.0034, 0.0030, 0.0026, 0.0014, 0.0014][:0] or 0.0027, 10)
    b.make(col, "LAB2_Table_Buckle_%d" % si, m_plain("buckle_%d" % (si % 2), (0.42, 0.4, 0.37) if si % 2 else (0.6, 0.45, 0.2), 0.35) if False else (brass if si != 1 else iron), sharp=45)


def build_head(col, S, zc, iron, brass, copper):
    Zp = S.TABLE["top"]
    b = B()
    rr = random.Random(3)
    # a stout base block on the head rail and two adjusting rods
    xr = 1.07
    b.box((xr, 0, zc + 0.095), (0.12, 0.42, 0.05), 0.004)
    for sy in (-1, 1):
        y = sy * 0.17
        b.tube([(xr, y, zc + 0.12), (xr, y, 1.5)], 0.011, 20)
        # screw thread rings
        for k in range(26):
            z = 1.22 + 0.0095 * k
            b.tube([(xr + 0.0114 * math.cos(TAU * j / 20), y + 0.0114 * math.sin(TAU * j / 20), z) for j in range(20)], 0.0012, 6, closed=True, up=(0, 0, 1))
        bolt(b, (xr, y, zc + 0.12), (0, 0, 1), 0.024, 0.01, phase=rr.random())
        wing_nut(b, (xr, y, 1.19), (0, 0, 1), 0.016)
    # sliding yoke
    b.box((xr, 0, 1.40), (0.06, 0.40, 0.034), 0.005)
    for sy in (-1, 1):
        wing_nut(b, (xr, sy * 0.17, 1.4165), (0, 0, 1), 0.014)
    # cross swing arm forward over the head
    arm = [(xr, 0, 1.40), (xr - 0.08, 0, 1.40), (xr - 0.2, 0, 1.415), (xr - 0.27, 0, 1.43)]
    b.tube(smooth_path(arm, 6), 0.011, 16)
    b.box((xr - 0.03, 0, 1.38), (0.14, 0.05, 0.016), 0.003)
    b.make(col, "LAB2_Table_HeadClamp", iron, sharp=45)

    # copper electrode: a domed cap held over the head with a ring and rivets, leather-padded rim
    b = B()
    ex, ez = xr - 0.3, 1.302
    prof = rnd([(0.0, ez + 0.085), (0.04, ez + 0.078), (0.082, ez + 0.045), (0.098, ez + 0.0), (0.1, ez - 0.004), (0.092, ez - 0.004), (0.09, ez + 0.0), (0.078, ez + 0.04), (0.04, ez + 0.07), (0.0, ez + 0.077)],
               [0, 0.02, 0.03, 0.012, 0.003, 0.002, 0.003, 0.03, 0.02, 0], 4)
    b.lathe(prof, (ex, 0, 0), 64)
    # band ring and spun seam
    b.tube([(ex + 0.1 * math.cos(TAU * k / 64), 0.1 * math.sin(TAU * k / 64), ez + 0.012) for k in range(64)], 0.0042, 10, closed=True, up=(0, 0, 1))
    for k in range(10):
        a = TAU * k / 10 + 0.2
        rivet(b, (ex + 0.0905 * math.cos(a), 0.0905 * math.sin(a), ez + 0.03), (math.cos(a), math.sin(a), 0.25), r=0.0048)
    # terminal boss and cable lug on the crown
    b.lathe(rnd([(0, ez + 0.08), (0.02, ez + 0.08), (0.02, ez + 0.1), (0.013, ez + 0.112), (0, ez + 0.112)], [0, 0, 0.002, 0.004, 0], 3), (ex, 0, 0), 32)
    wing_nut(b, (ex, 0, ez + 0.112), (0, 0, 1), 0.016)
    # dents
    b.make(col, "LAB2_Table_Electrode", copper, sharp=45)
    # hanging adjuster straps joining cap to arm
    b = B()
    for sy in (-1, 1):
        b.tube([(ex, sy * 0.05, ez + 0.1), (ex + 0.1, sy * 0.05, 1.42), (xr - 0.27, sy * 0.025, 1.43)], 0.0045, 10)
    b.make(col, "LAB2_Table_ElectrodeStays", iron, sharp=45)
    # leather pad ring under the cap rim
    b = B()
    b.lathe(rnd([(0.075, ez - 0.003), (0.1, ez - 0.003), (0.1, ez - 0.012), (0.075, ez - 0.012), (0.075, ez - 0.003)], [0, 0.004, 0.004, 0.004, 0], 3), (ex, 0, 0), 56)
    b.make(col, "LAB2_Table_ElectrodePad", m_leather("pad"), sharp=45)
    return (ex, 0.0, ez + 0.112)


def build_lugs(col, S, zc, iron, brass):
    b = B()
    bb = B()
    rr = random.Random(5)
    for k, (lx, ly, lz) in enumerate(S.TABLE_LUGS):
        sy = 1 if ly > 0 else -1
        # iron bracket from the rail corner
        bb.box((1.205, sy * 0.545, zc + 0.01), (0.1, 0.09, 0.012), 0.003)
        bb.box((1.19, sy * 0.5, zc + 0.0), (0.04, 0.03, 0.08), 0.003)
        for j in range(2):
            bolt(bb, (1.205 + (j - 0.5) * 0.05, sy * 0.545, zc + 0.016), (0, 0, 1), 0.011, 0.007, phase=j)
        # brass post: turned, with a cross-drilled terminal and a wing nut
        zb0 = zc + 0.016
        prof = rnd([(0, zb0), (0.026, zb0), (0.026, zb0 + 0.008), (0.015, zb0 + 0.014), (0.013, zb0 + 0.05), (0.018, zb0 + 0.056), (0.018, zb0 + 0.062),
                    (0.012, zb0 + 0.068), (0.012, lz + 0.075 - 0.02), (0.017, lz + 0.075 - 0.012), (0.014, lz + 0.075), (0, lz + 0.075)],
                   [0, 0, 0.004, 0.006, 0.004, 0.002, 0.003, 0.003, 0.004, 0.003, 0.004, 0], 3)
        b.lathe(prof, (lx, ly, 0), 48, phase=rr.random())
        # horizontal terminal screw head at the cable height, facing out (+x)
        b.lathe(rnd([(0, 0), (0.0095, 0), (0.0095, 0.03), (0, 0.03)], [0, 0, 0, 0], 2), (lx, ly, lz), 24, M=rot_to((1, 0, 0)))
        wing_nut(b, (lx + 0.03, ly, lz), (1, 0, 0), 0.015)
        b.lathe(rnd([(0, 0), (0.021, 0), (0.021, 0.003), (0, 0.003)], [0, 0, 0, 0]), (lx + 0.0105, ly, lz), 32, M=rot_to((1, 0, 0)))
    b.make(col, "LAB2_Table_LugPosts", brass, sharp=45)
    bb.make(col, "LAB2_Table_LugBrackets", iron, sharp=45)


# ---------------------------------------------------------------------------------------------------------------- the hoist


def helical_chain(b, c, axis_dir, r, turns, pitch, link_len, wire, w_out, start_a=0.0, sides=8):
    """Links of a chain wound as a helix about the x axis; returns end point/tangent."""
    n_per = max(10, int(TAU * r / (link_len * 0.72)))
    total = int(turns * n_per)
    seg = 18
    out = None
    for i in range(total):
        a = start_a + TAU * i / n_per
        x = c[0] + pitch * i / n_per
        # position on the drum surface
        rad = r + w_out
        pos = Vector((x, c[1] + rad * math.sin(a), c[2] - rad * math.cos(a)))
        tg = Vector((pitch / n_per * 0.0, math.cos(a), math.sin(a)))
        radial = Vector((0, math.sin(a), -math.cos(a)))
        # link plane: alternate flat (plane normal radial) and edge-on (plane normal axial)
        nrm = radial if i % 2 == 0 else Vector((1, 0, 0))
        a_len, a_w = link_len / 2, link_len * 0.27
        pts = []
        for k in range(seg):
            u = TAU * k / seg
            # stadium: two straight bars, two half circles
            cu, su = math.cos(u), math.sin(u)
            xl = (a_len - a_w) * (1 if cu >= 0 else -1) + a_w * cu
            yl = a_w * su
            pts.append((xl, yl, 0.0))
        e1 = tg
        e2 = nrm.cross(tg).normalized() if nrm.cross(tg).length > 1e-6 else Vector((1, 0, 0))
        # local x along tangent, local y along e2, normal = nrm
        Mx = Matrix.Identity(4)
        for ii in range(3):
            Mx[ii][0], Mx[ii][1], Mx[ii][2] = tg[ii], e2[ii], nrm[ii]
        b.tube(pts, wire, sides, closed=True, up=(0, 0, 1), M=Matrix.Translation(pos) @ Mx)
        out = (pos, tg)
    return out


def build_hoist(col, S, rings, CURB_OUT=1.9):
    H = S.H
    Zc = H + 0.27
    Zt = Zc + 4.0
    iron, brass, copper = m_iron(), m_brass(), m_copper()
    chain_ends = []
    # ---- four chains, from the corner rings up through the hatch
    for (cx, cy, cz) in rings:
        try:
            ob = metal.chain(col, "LAB2_Table_Chain", (cx, cy, cz - 0.012), (cx, cy, Zt - 0.12), link=0.115, wire=0.0145, seed=int(abs(cx * 10 + cy * 100)))
            _retex(ob, m_chain())
        except Exception:
            traceback.print_exc()

    # ---- timber hoist frame standing on the curb
    px, py = 1.38, CURB_OUT - 0.07
    items = []
    pegs = []
    sec = 0.22
    for (sx, sy) in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        items.append(dict(p0=(sx * px, sy * py, Zc + 0.035), p1=(sx * px, sy * py, Zt - 0.30), b=sec, d=sec, up=(1, 0, 0), chamfer=0.018))
        for k in range(3):
            pegs.append(((sx * px, sy * py, Zc + 0.6 + 1.3 * k), (0, 1, 0), 0.13))
    for sy in (-1, 1):
        items.append(dict(p0=(-1.75, sy * py, Zt - 0.15), p1=(1.75, sy * py, Zt - 0.15), b=0.24, d=0.30, sag=0.01))
        # knee braces
        for sx in (-1, 1):
            items.append(dict(p0=(sx * px, sy * py, Zt - 1.35), p1=(sx * (px - 0.0), sy * py, Zt - 0.30), b=0.12, d=0.12))
    for sx in (-1, 1):
        # cross beams carry the chains
        items.append(dict(p0=(sx * 1.17, -py - 0.25, Zt + 0.1), p1=(sx * 1.17, py + 0.25, Zt + 0.1), b=0.22, d=0.20, sag=0.012))
        pegs.append(((sx * 1.17, py, Zt + 0.1), (1, 0, 0), 0.16))
        pegs.append(((sx * 1.17, -py, Zt + 0.1), (1, 0, 0), 0.16))
    # sills lying on the curb
    for sx in (-1, 1):
        pass
    # mast step beam across the cross beams, on the north side
    items.append(dict(p0=(-1.5, 1.25, Zt + 0.29), p1=(1.5, 1.25, Zt + 0.29), b=0.22, d=0.18))
    pegs.append(((-1.17, 1.25, Zt + 0.29), (0, 0, 1), 0.12))
    pegs.append(((1.17, 1.25, Zt + 0.29), (0, 0, 1), 0.12))
    try:
        timber.members(col, "LAB2_Table_HoistFrame", items, seed=21, pegs=pegs)
    except Exception:
        traceback.print_exc()

    # ---- iron: shoe plates, eye plates under the cross beams, stays
    b = B()
    rr = random.Random(9)
    for (sx, sy) in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        b.box((sx * px, sy * py, Zc + 0.0175), (0.40, 0.40, 0.035), 0.004)
        for (dx, dy) in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            bolt(b, (sx * px + dx * 0.16, sy * py + dy * 0.16, Zc + 0.035), (0, 0, 1), 0.028, 0.018, phase=rr.random())
        # strap irons up the post
        for dxs in (-1, 1):
            b.box((sx * px + dxs * 0.115, sy * py, Zc + 0.55), (0.012, 0.2, 0.9), 0.003)
        # corner of main beam: iron band
        b.box((sx * px, sy * py, Zt - 0.15), (0.26, 0.26, 0.03), 0.004)
    # eye plates under the cross beams and nuts on top
    for (cx, cy, cz) in rings:
        b.box((cx, cy, Zt - 0.0), (0.12, 0.2, 0.014), 0.003)
        b.tube([(cx, cy, Zt - 0.007), (cx, cy, Zt + 0.28)], 0.012, 12)
        bolt(b, (cx, cy, Zt + 0.2), (0, 0, 1), 0.04, 0.026, phase=rr.random())
        ring_link(b, (cx, cy, Zt - 0.03), 0.04, 0.0105, (1, 0, 0), 12, 32)
    b.make(col, "LAB2_Table_HoistIron", iron, sharp=45)

    # ---- windlass between the cross beams on the south side
    wy = -1.0
    wz = Zt + 0.2 + 0.52
    b = B()
    # pillow blocks on the cross beams
    for sx in (-1, 1):
        b.box((sx * 1.17, wy, Zt + 0.2 + 0.26), (0.2, 0.22, 0.52), 0.01)
    b.make(col, "LAB2_Table_WindlassCheeks", m_oak("windlass", (0.07, 0.04, 0.02), (0.14, 0.08, 0.04), 1.2, stretch=(50, 50, 1.2)), sharp=50)
    b = B()
    for sx in (-1, 1):
        # bearing caps
        b.lathe(rnd([(0, 0), (0.07, 0), (0.07, 0.035), (0.05, 0.045), (0, 0.045)], [0, 0, 0.005, 0.008, 0], 3), (sx * 1.17, wy, wz - 0.05), 32, M=rot_to((1, 0, 0)))
        for dz in (-0.085, 0.085):
            bolt(b, (sx * 1.17 + sx * 0.1, wy + dz, wz + 0.1), (sx, 0, 0), 0.025, 0.016)
    # axle
    b.tube([(-1.5, wy, wz), (1.5, wy, wz)], 0.04, 40)
    # drum flanges
    for x in (-0.95, 0.95):
        b.lathe(rnd([(0.0, 0), (0.3, 0), (0.3, 0.03), (0.0, 0.03)], [0, 0, 0, 0], 3), (x, wy, wz), 64, M=rot_to((1, 0, 0)))
    # ratchet wheel + pawl
    nT = 22
    rw = []
    for k in range(nT * 2):
        a = TAU * k / (nT * 2)
        rw.append((0.19 if k % 2 == 0 else 0.215, a))
    rp = []
    for k in range(nT):
        a0 = TAU * k / nT
        rp += [(0.215, a0), (0.17, a0 + TAU / nT * 0.82), (0.17, a0 + TAU / nT * 0.99)]
    ring2d = [(r * math.cos(a), r * math.sin(a)) for (r, a) in rp]
    wheelM = Matrix.Translation((1.32, wy, wz)) @ rot_to((1, 0, 0))
    b.prism(ring2d, 0.035, M=wheelM)
    b.lathe(rnd([(0.0, 0), (0.05, 0), (0.05, 0.05), (0, 0.05)], [0, 0, 0, 0]), (1.3, wy, wz), 32, M=rot_to((1, 0, 0)))
    # pawl arm
    b.box((1.32, wy + 0.17, wz + 0.24), (0.04, 0.05, 0.22), 0.006, M=Matrix.Translation((0, 0, 0)))
    b.box((1.32, wy + 0.2, wz + 0.195), (0.045, 0.06, 0.05), 0.006)
    # crank on the far end
    b.box((-1.45, wy, wz - 0.28), (0.04, 0.06, 0.6), 0.006, M=Matrix.Translation((0, 0, 0)))
    b.make(col, "LAB2_Table_WindlassIron", iron, sharp=45)
    # oak drum (staves)
    b = B()
    b.lathe(rnd([(0.04, -0.9), (0.2, -0.9), (0.2, 0.9), (0.04, 0.9)], [0, 0, 0, 0]), (0, wy, wz), 20, M=rot_to((1, 0, 0)))
    b.make(col, "LAB2_Table_WindlassDrum", m_oak("drum", (0.08, 0.045, 0.022), (0.17, 0.095, 0.045), 1.0, stretch=(1.2, 40, 40)), sharp=30, smooth=False)
    # crank handle
    b = B()
    b.lathe(rnd([(0, 0), (0.026, 0), (0.03, 0.05), (0.025, 0.2), (0.018, 0.22), (0, 0.22)], [0, 0, 0.02, 0.02, 0.01, 0], 3), (-1.45, wy - 0.02, wz - 0.56), 32, M=rot_to((-1, 0, 0)))
    b.make(col, "LAB2_Table_CrankGrip", m_oak("crank", (0.07, 0.04, 0.02), (0.15, 0.09, 0.045), 0.8, stretch=(1.0, 60, 60)), sharp=45)
    # wound chain on the drum
    b = B()
    try:
        end = helical_chain(b, (-0.55, wy, wz), (1, 0, 0), 0.2, 6, 0.052, 0.095, 0.0125, 0.012)
    except Exception:
        traceback.print_exc()
        end = None
    b.make(col, "LAB2_Table_WoundChain", iron, sharp=45)
    # free tail with a counterweight: hangs from the bottom of the last turn
    if end is not None:
        try:
            tx = end[0].x
            _retex(metal.chain(col, "LAB2_Table_ChainTail", (tx, wy, wz - 0.2), (tx, wy, wz - 1.6), link=0.095, wire=0.0125, seed=4), m_chain())
        except Exception:
            traceback.print_exc()
        b = B()
        wzb = wz - 1.6
        b.lathe(rnd([(0, wzb), (0.045, wzb), (0.06, wzb - 0.03), (0.1, wzb - 0.05), (0.1, wzb - 0.3), (0.085, wzb - 0.33), (0, wzb - 0.33)],
                    [0, 0, 0.01, 0.01, 0.004, 0.004, 0], 3), (tx, wy, 0), 48)
        ring_link(b, (tx, wy, wzb + 0.02), 0.04, 0.0105, (1, 0, 0), 12, 32)
        b.make(col, "LAB2_Table_Counterweight", iron, sharp=40)

    # ---- the lightning mast, its stays and the conductor
    mx, my = 0.0, 1.25
    z0 = Zt + 0.29 + 0.09
    b = B()
    b.box((mx, my, z0 + 0.12), (0.34, 0.34, 0.24), 0.01)
    for (dx, dy) in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        bolt(b, (mx + dx * 0.13, my + dy * 0.13, z0 + 0.24), (0, 0, 1), 0.03, 0.02, phase=rr.random())
    ztop = H + 9.0
    mp = rnd([(0, z0 + 0.24), (0.075, z0 + 0.24), (0.075, z0 + 0.5), (0.062, z0 + 0.6), (0.046, z0 + 3), (0.03, ztop - 1.2), (0.026, ztop - 0.3), (0.012, ztop - 0.02), (0.0, ztop + 0.14)],
             [0, 0, 0.02, 0.02, 0, 0, 0, 0, 0], 3)
    b.lathe(mp, (mx, my, 0), 32)
    for k in range(5):
        zz = z0 + 1.5 + k * 1.1
        b.lathe(rnd([(0.04, zz), (0.058, zz), (0.058, zz + 0.04), (0.04, zz + 0.04)], [0, 0.004, 0.004, 0], 2), (mx, my, 0), 32)
    # stays to the posts
    for (sx, sy) in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        b.tube([(mx + sx * 0.02, my + sy * 0.02, z0 + 2.6), (sx * px, sy * py, Zt - 0.15)], 0.0075, 8)
        ring_link(b, (sx * px, sy * py, Zt + 0.0), 0.03, 0.007, (0, 1, 0), 8, 24)
    b.make(col, "LAB2_Table_Mast", iron, sharp=40)
    # porcelain stand-off insulator at the foot and copper conductor to the head electrode
    b = B()
    for k in range(5):
        zz = z0 + 0.24 + 0.03 + 0.0
    b.make(col, "LAB2_Table_MastDummy", iron) if False else None
    ex, ez = 0.77, 1.302 + 0.112
    cp = [(mx, my, z0 + 0.5), (mx, my - 0.25, z0 + 0.35), (mx + 0.02, my - 0.6, Zt - 0.4), (0.1, 1.0, Zc + 1.5), (0.0, 0.9, Zc - 1.5), (-0.12, 0.74, 9.5), (-0.1, 0.66, 7.4), (0.0, 0.52, 5.6),
          (0.2, 0.36, 3.9), (0.42, 0.2, 2.6), (0.64, 0.07, 1.95), (0.74, 0.02, 1.6), (ex, 0, ez + 0.02)]
    cp = smooth_path(cp, 8)
    braided(col, "LAB2_Table_Conductor", cp, m_rubber(), copper, 0.0055, 0.0025, 12, 0.085)
    # ferrules and spacer insulators along the conductor
    b = B()
    bi = B()
    for k in range(14):
        i = int(len(cp) * (0.05 + 0.065 * k))
        if i >= len(cp) - 3:
            continue
        p = cp[i]
        t = (cp[i + 1] - cp[i - 1]).normalized()
        M = Matrix.Translation(p) @ frame(t)
        b.lathe(rnd([(0.0112, -0.02), (0.017, -0.02), (0.017, 0.02), (0.0112, 0.02)], [0, 0.003, 0.003, 0], 2), (0, 0, 0), 24, M=M)
        if k % 3 == 1:
            bi.lathe(rnd([(0.0112, -0.05), (0.03, -0.05), (0.03, -0.035), (0.04, -0.025), (0.04, -0.01), (0.03, 0), (0.04, 0.012), (0.04, 0.024), (0.03, 0.035), (0.03, 0.05),
                          (0.0112, 0.05)], [0, 0.004, 0.003, 0.004, 0.004, 0.003, 0.004, 0.004, 0.003, 0.004, 0], 2), (0, 0, 0), 32, M=M)
    b.make(col, "LAB2_Table_Ferrules", brass, sharp=45)
    bi.make(col, "LAB2_Table_Spacers", m_porcelain(), sharp=45)
    # the connection lug at the mast foot
    b = B()
    b.box((mx, my - 0.18, z0 + 0.4), (0.05, 0.05, 0.035), 0.004)
    b.make(col, "LAB2_Table_MastLug", brass, sharp=45)
    return cp


def m_rubber():
    def fn(m):
        g = G(m)
        g.set("Base Color", g.ramp(g.noise(30.0, 4, 0.5), [(0.3, (0.02, 0.016, 0.012)), (0.7, (0.05, 0.04, 0.03))]))
        g.set("Roughness", 0.55)
        g.bump(g.noise(220.0, 3, 0.6), 0.3, 0.0005)
    return _get("MAT_lab2_table_rubber", fn)


def braided(col, name, path, core_mat, strand_mat, r_core=0.0055, r_str=0.0025, n_str=12, pitch=0.085):
    R = resample(path, 0.011)
    P = [p for p, t in R]
    T = [t for p, t in R]
    nv = T[0].orthogonal().normalized()
    N, Bn = [], []
    for t in T:
        nv = nv - t * nv.dot(t)
        nv = nv.normalized() if nv.length > 1e-6 else t.orthogonal().normalized()
        N.append(nv)
        Bn.append(t.cross(nv).normalized())
    b = B()
    b.tube(P, r_core, 10)
    b.make(col, name + "_Core", core_mat, sharp=60)
    b = B()
    rr = r_core + r_str * 0.75
    arc = 0.0
    sl = [0.0]
    for i in range(1, len(P)):
        sl.append(sl[-1] + (P[i] - P[i - 1]).length)
    for k in range(n_str):
        dirn = 1 if k % 2 == 0 else -1
        ph0 = TAU * (k // 2) / (n_str / 2) + (0.0 if dirn > 0 else PI / (n_str / 2))
        pts = []
        for i in range(len(P)):
            a = ph0 + dirn * TAU * sl[i] / pitch
            pts.append(P[i] + (N[i] * math.cos(a) + Bn[i] * math.sin(a)) * rr)
        b.tube(pts, r_str, 6)
    b.make(col, name + "_Braid", strand_mat, sharp=60)


# ---------------------------------------------------------------------------------------------------------------- specimens


def _smoothstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------------------------------------------- specimen kit: one continuous skin, hollow vessels, ties, silt


def _tri(x):
    """Triangle wave, period 1, range 0..1."""
    return 1.0 - abs((x % 1.0) * 2.0 - 1.0)


def _nz(p, off, k):
    return noise.noise(Vector((p[0] * k + off.x, p[1] * k + off.y, p[2] * k + off.z)))


def remesh_union(b, vox, smooth=3, fac=0.5):
    """Union of overlapping closed shells into ONE continuous skin: voxel remesh through a temporary object, then relax the stair-steps."""
    bm = b.bm
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new("_rm_in")
    bm.to_mesh(me)
    ob = bpy.data.objects.new("_rm_tmp", me)
    bpy.context.scene.collection.objects.link(ob)
    me2 = None
    try:
        md = ob.modifiers.new("rm", 'REMESH')
        md.mode = 'VOXEL'
        md.voxel_size = vox
        md.adaptivity = 0.0
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        me2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    except Exception:
        traceback.print_exc()
    finally:
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
    if me2 is None or len(me2.polygons) < 50:
        if me2 is not None:
            bpy.data.meshes.remove(me2)
        return b
    bm.free()
    nb = bmesh.new()
    nb.from_mesh(me2)
    bpy.data.meshes.remove(me2)
    for _ in range(smooth):
        try:
            bmesh.ops.smooth_vert(nb, verts=nb.verts[:], factor=fac, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        except Exception:
            traceback.print_exc()
            break
    b.bm = nb
    return b


def mir_x(b):
    bmesh.ops.transform(b.bm, matrix=Matrix.Diagonal((-1.0, 1.0, 1.0, 1.0)), verts=b.bm.verts[:])
    bmesh.ops.recalc_face_normals(b.bm, faces=b.bm.faces[:])


def hollow_vessel(b, pts, rad, wall=0.0016, sides=18, cut0=False, cut1=True, jag=0.0012, seed=0.0):
    """A cut blood vessel: outer wall, inner lumen wall and a ragged annulus at each cut end, so the wall has real thickness."""
    bm = b.bm
    P = [Vector(p) for p in pts]
    n = len(P)
    rs = list(rad) if isinstance(rad, (list, tuple)) else [rad] * n
    if len(rs) != n:
        rs = [float(np.interp(k / max(n - 1, 1), np.linspace(0, 1, len(rs)), rs)) for k in range(n)]
    O, I = [], []
    nv = None
    for i in range(n):
        t = (P[min(i + 1, n - 1)] - P[max(i - 1, 0)]).normalized()
        if nv is None:
            nv = t.orthogonal().normalized()
        else:
            nv = nv - t * nv.dot(t)
            nv = nv.normalized() if nv.length > 1e-6 else t.orthogonal().normalized()
        bv = t.cross(nv).normalized()
        ro, ri = [], []
        cut = (i == 0 and cut0) or (i == n - 1 and cut1)
        for j in range(sides):
            a = TAU * j / sides
            d = nv * math.cos(a) + bv * math.sin(a)
            dz = jag * noise.noise(Vector((math.cos(a) * 2.4 + seed, math.sin(a) * 2.4 - seed, seed * 0.7))) if cut else 0.0
            wl = wall * (1.0 + 0.25 * noise.noise(Vector((math.cos(a) * 3.0 + seed, math.sin(a) * 3.0, i * 0.3)))) if cut else wall
            ro.append(bm.verts.new(P[i] + d * rs[i] + t * dz))
            ri.append(bm.verts.new(P[i] + d * max(rs[i] - wl, 0.0006) + t * dz))
        O.append(ro)
        I.append(ri)
    for i in range(n - 1):
        for j in range(sides):
            j2 = (j + 1) % sides
            try:
                bm.faces.new((O[i][j], O[i][j2], O[i + 1][j2], O[i + 1][j]))
                bm.faces.new((I[i][j], I[i + 1][j], I[i + 1][j2], I[i][j2]))
            except ValueError:
                pass
    for (i, cut, sgn) in ((0, cut0, -1), (n - 1, cut1, 1)):
        for j in range(sides):
            j2 = (j + 1) % sides
            q = (O[i][j], O[i][j2], I[i][j2], I[i][j])
            try:
                if cut:
                    bm.faces.new(q if sgn > 0 else q[::-1])
            except ValueError:
                pass
        if not cut:
            try:
                bm.faces.new(O[i] if sgn > 0 else O[i][::-1])
                bm.faces.new(I[i][::-1] if sgn > 0 else I[i])
            except ValueError:
                pass


def tie_cord(tw, center, axis, ru, rv, up_len, turns=2.0, cr=0.0011, seed=0.0):
    """Waxed cord wound round a stump or vessel (elliptical section ru x rv) with two tails knotted above; returns the point to hang it from."""
    t = Vector(axis).normalized()
    u = t.orthogonal().normalized()
    v = t.cross(u).normalized()
    C = Vector(center)
    per = 28
    n = int(per * turns)
    pts = []
    for k in range(n + 1):
        a = TAU * k / per
        wob = 1.0 + 0.05 * noise.noise(Vector((k * 0.2 + seed, seed, 0.3)))
        pts.append(C + (u * math.cos(a) * ru + v * math.sin(a) * rv) * wob + t * (0.0028 * k / per))
    tw.tube(pts, cr, 7)
    K = C + t * up_len
    for e in (pts[0], pts[-1]):
        mid = (e + K) * 0.5 + (u * 0.0015 if e is pts[0] else -u * 0.0015)
        tw.tube(smooth_path([e, mid, K], 4), cr * 0.9, 7)
    tw.sphere(K, cr * 2.5, 12, (1.0, 1.0, 0.8))
    for sg in (-1, 1):
        tw.tube([K, K + u * sg * 0.004 + t * 0.003, K + u * sg * 0.008 + t * 0.002 + v * 0.002], [cr * 0.9, cr * 0.8, cr * 0.5], 6)
    return K + t * cr * 2.5


def silt_layer(col, name, x, y, z0, rw, tb, seed):
    """Sediment settled on the jar floor: a thin lumpy bed with a drift on one side, plus a few flakes."""
    lr = random.Random(seed * 13 + 5)
    off = Vector((lr.uniform(0, 30), lr.uniform(0, 30), lr.uniform(0, 30)))
    rs = rw * 0.985
    sb = B()
    sb.lathe([(0, tb + 0.0004), (rs, tb + 0.0002), (rs, tb + 0.0016), (rs * 0.82, tb + 0.0028), (rs * 0.5, tb + 0.0030), (rs * 0.2, tb + 0.0031), (0, tb + 0.0031)], (x, y, z0), 40)
    drift = lr.uniform(0, TAU)

    def f(p):
        dx, dy = p.x - x, p.y - y
        a = math.atan2(dy, dx)
        r = math.hypot(dx, dy)
        h = 0.0011 * (0.5 + 0.5 * noise.noise(Vector((dx * 70 + off.x, dy * 70 + off.y, off.z)))) + 0.0016 * max(0.0, math.cos(a - drift)) * _smoothstep(0.0, rs, r)
        return Vector((p.x, p.y, p.z + h * (_smoothstep(tb + 0.0005, tb + 0.0025, p.z) * 0.9 + 0.1)))
    sb.deform(f)
    return sb.make(col, name + "_Sediment", m_silt(), sharp=70)


def flecks(col, name, x, y, z0, rw, tb, lvl, seed):
    """Fine motes hanging in the spirit."""
    lr = random.Random(seed * 17 + 9)
    fb = B()
    for _ in range(28):
        a = lr.uniform(0, TAU)
        r = rw * 0.88 * math.sqrt(lr.random())
        z = lr.uniform(tb + 0.006, lvl - 0.012)
        fb.sphere((x + r * math.cos(a), y + r * math.sin(a), z0 + z), lr.uniform(0.0004, 0.0011), 8, (1.0, 1.0, lr.uniform(0.4, 0.9)))
    return fb.make(col, name + "_Flecks", m_plain("fleck", (0.78, 0.7, 0.5), 0.6), sharp=60)


def flat_bottom(sb, frac=0.07):
    """Press the lowest part of a resting specimen flat so it sits on the glass with a real contact patch."""
    lo, hi = sb.bounds()
    thr = lo.z + (hi.z - lo.z) * frac
    for v in sb.bm.verts:
        if v.co.z < thr:
            t = (v.co.z - lo.z) / max(thr - lo.z, 1e-9)
            v.co.z = lo.z + (thr - lo.z) * t ** 2.2


# ---------------------------------------------------------------------------------------------------------------- specimen materials


def m_silt():
    def fn(m):
        g = G(m)
        g.set("Base Color", g.ramp(g.noise(120.0, 4, 0.6), [(0.3, (0.30, 0.25, 0.15)), (0.7, (0.5, 0.42, 0.28))]))
        g.set("Roughness", 0.85)
        g.bump(g.noise(300.0, 3, 0.6), 0.5, 0.001)
    return _get("MAT_lab2_table_silt", fn)


def m_tide():
    """The brown stain the spirit leaves on the glass at its old levels: translucent, patchy."""
    def fn(m):
        g = G(m)
        tr = g.n("ShaderNodeBsdfTransparent")
        mx = g.n("ShaderNodeMixShader")
        a = g.ramp1(g.noise(24.0, 4, 0.6), 0.35, 0.7, 0.15, 0.7)
        _in(mx.inputs[0], a)
        g.nt.links.new(tr.outputs[0], mx.inputs[1])
        g.nt.links.new(g.b.outputs["BSDF"], mx.inputs[2])
        g.nt.links.new(mx.outputs[0], g.out.inputs["Surface"])
        g.set("Base Color", (0.17, 0.11, 0.045))
        g.set("Roughness", 0.8)
    return _get("MAT_lab2_table_tide", fn)


def m_membrane(v=0):
    """Dried pig's-bladder / parchment cover: thin, translucent, mottled, with fine veins."""
    def fn(m):
        g = G(m)
        col = g.ramp(g.noise(9.0, 5, 0.6), [(0.3, (0.40, 0.30, 0.16)), (0.7, (0.62, 0.50, 0.30))])
        stain = g.ramp1(g.noise(5.0, 4, 0.5), 0.5, 0.72, 0.0, 1.0)
        col = g.mix(g.math("MULTIPLY", stain, 0.7), col, (0.28, 0.18, 0.09))
        vein = g.ramp1(g.math("ABSOLUTE", g.math("SUBTRACT", g.noise(70.0, 3, 0.5, 0.3), 0.5)), 0.0, 0.03, 1.0, 0.0)
        col = g.mix(g.math("MULTIPLY", vein, 0.35), col, (0.38, 0.26, 0.15))
        col, dm = g.dust(col, 0.5, 32.0)
        g.set("Base Color", col)
        g.set("Roughness", 0.42)
        g.set("Transmission Weight", 0.62)
        g.set("IOR", 1.0)
        g.set("Subsurface Weight", 0.2)
        g.bump(g.math("ADD", g.noise(380.0, 3, 0.6), g.math("MULTIPLY", g.noise(70.0, 3, 0.5, 0.5), 0.6)), 0.5, 0.0006)
    return _get("MAT_lab2_table_membrane", fn)


def m_wax_seal(v=0):
    """Sealing wax: dull, oxblood (v=0) or black (v=1), crazed with cracks, no gloss."""
    def fn(m):
        g = G(m)
        ca, cb = ((0.06, 0.006, 0.005), (0.15, 0.016, 0.012)) if v == 0 else ((0.018, 0.015, 0.015), (0.05, 0.036, 0.032))
        col = g.ramp(g.noise(16.0, 4, 0.5), [(0.3, ca), (0.7, cb)])
        macro = g.vor(38.0, edge=True)
        fine = g.vor(150.0, edge=True)
        gate = g.ramp1(g.noise(6.0, 3, 0.5), 0.38, 0.6, 0.0, 1.0)
        crack = g.math("MULTIPLY", g.ramp1(macro, 0.0, 0.035, 1.0, 0.0), gate)
        crack2 = g.math("MULTIPLY", g.ramp1(fine, 0.0, 0.05, 1.0, 0.0), g.math("MULTIPLY", gate, 0.6))
        ck = g.math("MAXIMUM", crack, crack2)
        col = g.mix(g.math("MULTIPLY", ck, 0.9), col, (0.004, 0.003, 0.003))
        col, dm = g.dust(col, 0.8, 26.0)
        g.set("Base Color", col)
        g.set("Roughness", g.math("ADD", 0.55, g.math("MULTIPLY", g.noise(30.0, 3, 0.5), 0.2)))
        height = g.math("SUBTRACT", g.math("ADD", g.noise(45.0, 4, 0.6), g.math("MULTIPLY", g.noise(12.0, 3, 0.5), 0.5)), g.math("MULTIPLY", ck, 1.2))
        g.bump(height, 0.9, 0.0025)
    return _get("MAT_lab2_table_sealwax%d" % v, fn)


def m_hand_skin(v):
    """Waterlogged, bleached preserved skin: grey-yellow, bruised, veined, crinkled. Attribute `cut` marks the raw cut face."""
    def fn(m):
        g = G(m)
        sh = (0.0, -0.035, 0.04)[v % 3]
        tone = g.ramp(g.noise(10.0, 5, 0.6), [(0.3, (0.46 + sh, 0.41 + sh, 0.30 + sh)), (0.7, (0.60 + sh, 0.54 + sh, 0.40 + sh))])
        bru = g.ramp1(g.noise(31.0, 4, 0.6, 0.3), 0.46, 0.60, 0.0, 1.0)
        col = g.mix(g.math("MULTIPLY", bru, 0.85), tone, (0.34, 0.26, 0.31))
        grn = g.ramp1(g.noise(19.0, 3, 0.5), 0.60, 0.74, 0.0, 1.0)
        col = g.mix(g.math("MULTIPLY", grn, 0.3), col, (0.56, 0.54, 0.30))
        vn = g.ramp1(g.math("ABSOLUTE", g.math("SUBTRACT", g.noise(55.0, 3, 0.5, 0.2), 0.5)), 0.0, 0.03, 1.0, 0.0)
        col = g.mix(g.math("MULTIPLY", vn, 0.35), col, (0.40, 0.43, 0.50))
        cell = g.math("ABSOLUTE", g.math("SUBTRACT", g.noise(110.0, 3, 0.5, 1.2), 0.5))
        crease = g.ramp1(cell, 0.0, 0.07, 0.0, 1.0)
        col = g.mix(g.math("MULTIPLY", g.math("SUBTRACT", 1.0, crease), 0.30), col, (0.30, 0.26, 0.17))
        at = g.n("ShaderNodeAttribute")
        at.attribute_name = "cut"
        cutf = at.outputs["Fac"]
        col = g.mix(cutf, col, (0.34, 0.17, 0.14))
        g.set("Base Color", col)
        g.set("Roughness", g.math("SUBTRACT", 0.44, g.math("MULTIPLY", cutf, 0.16)))
        g.set("Subsurface Weight", 0.08)
        g.set("Subsurface Radius", (1.0, 0.6, 0.35))
        g.set("Subsurface Scale", 0.01)
        g.set("Coat Weight", 0.12)
        g.set("Coat Roughness", 0.25)
        h = g.math("ADD", g.math("MULTIPLY", crease, 0.8), g.math("MULTIPLY", g.noise(45.0, 5, 0.65, 0.4), 0.3))
        g.bump(h, 0.8, 0.0009)
    return _get("MAT_lab2_table_handskin%d" % (v % 3), fn)


def m_horn():
    def fn(m):
        g = G(m)
        g.set("Base Color", g.ramp(g.noise(90.0, 3, 0.5), [(0.3, (0.55, 0.43, 0.22)), (0.7, (0.74, 0.62, 0.38))]))
        g.set("Roughness", 0.35)
        g.set("Coat Weight", 0.3)
        g.set("Subsurface Weight", 0.2)
        g.bump(g.noise(500.0, 2, 0.5), 0.3, 0.0004)
    return _get("MAT_lab2_table_horn", fn)


def m_heart(v):
    """Heart of an old spirit specimen: pale brown-grey, fibrous, wet."""
    def fn(m):
        g = G(m)
        sh = (0.0, -0.03, 0.035)[v % 3]
        col = g.ramp(g.noise(12.0, 5, 0.6), [(0.3, (0.17 + sh * 0.5, 0.135 + sh * 0.5, 0.11 + sh * 0.5)), (0.7, (0.30 + sh * 0.5, 0.24 + sh * 0.5, 0.20 + sh * 0.5))])
        dk = g.ramp1(g.noise(26.0, 4, 0.55, 0.3), 0.5, 0.68, 0.0, 1.0)
        col = g.mix(g.math("MULTIPLY", dk, 0.6), col, (0.15, 0.065, 0.05))
        vm = g.ramp1(g.vor(70.0, edge=True), 0.0, 0.05, 1.0, 0.0)
        col = g.mix(g.math("MULTIPLY", vm, 0.4), col, (0.42, 0.30, 0.22))
        g.set("Base Color", col)
        g.set("Roughness", 0.30)
        g.set("Coat Weight", 0.35)
        g.set("Coat Roughness", 0.18)
        g.set("Subsurface Weight", 0.25)
        g.set("Subsurface Radius", (0.9, 0.4, 0.25))
        g.set("Subsurface Scale", 0.01)
        fib = g.noise(260.0, 4, 0.6, 0.6)
        g.bump(g.math("ADD", g.math("MULTIPLY", fib, 0.7), g.math("MULTIPLY", g.noise(60.0, 3, 0.5), 0.6)), 1.0, 0.0016)
    return _get("MAT_lab2_table_heart%d" % (v % 3), fn)


def m_fat():
    def fn(m):
        g = G(m)
        g.set("Base Color", g.ramp(g.noise(60.0, 4, 0.5), [(0.3, (0.62, 0.46, 0.17)), (0.7, (0.80, 0.66, 0.30))]))
        g.set("Roughness", 0.32)
        g.set("Coat Weight", 0.2)
        g.set("Subsurface Weight", 0.5)
        g.set("Subsurface Radius", (1.0, 0.7, 0.3))
        g.set("Subsurface Scale", 0.01)
        g.bump(g.vor(180.0), 0.5, 0.0008)
    return _get("MAT_lab2_table_fat", fn)


def m_marrow():
    return m_flesh("marrow", (0.34, 0.17, 0.12), (0.52, 0.31, 0.2), 0.2, 80.0, 0.8, 0.5)


def m_cornea():
    def fn(m):
        g = G(m)
        gl = g.n("ShaderNodeBsdfGlossy")
        gl.inputs["Roughness"].default_value = 0.02
        tr = g.n("ShaderNodeBsdfTransparent")
        fr = g.n("ShaderNodeFresnel")
        fr.inputs["IOR"].default_value = 1.376
        mx = g.n("ShaderNodeMixShader")
        g.nt.links.new(fr.outputs["Fac"], mx.inputs[0])
        g.nt.links.new(tr.outputs[0], mx.inputs[1])
        g.nt.links.new(gl.outputs[0], mx.inputs[2])
        g.nt.links.new(mx.outputs[0], g.out.inputs["Surface"])
    return _get("MAT_lab2_table_cornea", fn)



def _sepz(g, vec):
    s = g.n("ShaderNodeSeparateXYZ")
    _in(s.inputs[0], vec)
    return s


def m_basin_enamel(cx, cy, wl):
    """Old enamel basin: chipped white-grey enamel with rust at the chips and the rim, brown drips down from the rim, a dried tide line and stain inside."""
    def fn(m):
        g = G(m)
        base = g.mix(g.ramp1(g.noise(4.0, 4, 0.5), 0.40, 0.70, 0.0, 0.6), (0.50, 0.49, 0.43), (0.26, 0.21, 0.14))
        edge = g.edge(0.003, 14.0)
        chip = g.math("MULTIPLY", g.edge(0.004, 10.0), g.ramp1(g.noise(26.0, 3, 0.6), 0.40, 0.50, 0.0, 1.0), clamp=True)
        rust_halo = g.math("MULTIPLY", g.edge(0.010, 5.0), g.ramp1(g.noise(18.0, 4, 0.6), 0.38, 0.55, 0.0, 1.0), clamp=True)
        col = g.mix(g.math("MULTIPLY", rust_halo, 0.9), base, (0.30, 0.13, 0.05))
        col = g.mix(chip, col, (0.24, 0.085, 0.035))
        sz = _sepz(g, g.co())
        z = sz.outputs["Z"]
        # brown drips running down from the rim (noise stretched in z)
        stk = g.noise(1.0, 4, 0.55, 0.0, vec=g.scaled((90.0, 90.0, 3.0)))
        drip = g.math("MULTIPLY", g.ramp1(stk, 0.56, 0.68, 0.0, 1.0), g.ramp1(z, wl - 0.04, wl + 0.03, 0.2, 1.0))
        col = g.mix(g.math("MULTIPLY", drip, 0.85), col, (0.20, 0.07, 0.03))
        # inside only: dried tide line at the old water level and a reddish film under it
        sn = _sepz(g, g.geo().outputs["Normal"])
        spx = g.n("ShaderNodeSeparateXYZ")
        _in(spx.inputs[0], g.geo().outputs["Position"])
        rx = g.math("SUBTRACT", spx.outputs["X"], cx)
        ry = g.math("SUBTRACT", spx.outputs["Y"], cy)
        dot = g.math("ADD", g.math("MULTIPLY", sn.outputs["X"], rx), g.math("MULTIPLY", sn.outputs["Y"], ry))
        inner = g.ramp1(dot, 0.0, -0.25, 0.0, 1.0)
        zj = g.math("ADD", z, g.math("MULTIPLY", g.math("SUBTRACT", g.noise(70.0, 3, 0.5), 0.5), 0.006))
        band = g.ramp1(g.math("ABSOLUTE", g.math("SUBTRACT", zj, wl + 0.002)), 0.0, 0.011, 1.0, 0.0)
        under = g.ramp1(zj, wl, wl - 0.03, 0.0, 0.55)
        col = g.mix(g.math("MULTIPLY", g.math("MULTIPLY", band, inner), 1.0), col, (0.12, 0.04, 0.02))
        col = g.mix(g.math("MULTIPLY", under, inner), col, (0.30, 0.10, 0.07))
        col, dm = g.dust(col, 0.6)
        g.set("Base Color", col)
        g.set("Roughness", g.math("ADD", g.math("ADD", 0.14, g.math("MULTIPLY", chip, 0.7)), g.math("MULTIPLY", rust_halo, 0.4)))
        g.set("Metallic", g.math("MULTIPLY", chip, 0.7, clamp=True))
        g.set("Coat Weight", 0.45)
        g.bump(g.math("ADD", g.noise(60.0, 3, 0.5), g.math("MULTIPLY", chip, -2.0)), 0.15, 0.0008)
    return _get("MAT_lab2_table_basinenamel", fn)


def m_basin_water(cx, cy, cz, rw):
    """Dark blood-stained water: opaque red-brown in the middle, clearing toward the rim; a wet mirror surface broken by darker clotted swirls."""
    def fn(m):
        g = G(m)
        gl = g.n("ShaderNodeBsdfGlossy")
        gl.inputs["Roughness"].default_value = 0.02
        tr = g.n("ShaderNodeBsdfTransparent")
        fr = g.n("ShaderNodeFresnel")
        fr.inputs["IOR"].default_value = 1.33
        mx = g.n("ShaderNodeMixShader")
        g.nt.links.new(fr.outputs["Fac"], mx.inputs[0])
        g.nt.links.new(tr.outputs[0], mx.inputs[1])
        g.nt.links.new(gl.outputs[0], mx.inputs[2])
        sw = g.noise(11.0, 5, 0.62, 2.2)
        swirl = g.ramp1(sw, 0.50, 0.64, 0.0, 0.9)
        specks = g.math("MULTIPLY", g.ramp1(g.vor(70.0), 0.0, 0.22, 1.0, 0.0), g.ramp1(g.noise(9.0, 3, 0.5), 0.5, 0.66, 0.0, 1.0))
        clot = g.math("MAXIMUM", swirl, specks)
        g.set("Base Color", (0.014, 0.003, 0.003))
        g.set("Roughness", 0.9)
        try:
            g.set("Specular IOR Level", 0.0)
        except Exception:
            pass
        g.set("Coat Roughness", 0.05)
        mx2 = g.n("ShaderNodeMixShader")
        _in(mx2.inputs[0], clot)
        g.nt.links.new(mx.outputs[0], mx2.inputs[1])
        g.nt.links.new(g.b.outputs["BSDF"], mx2.inputs[2])
        g.nt.links.new(mx2.outputs[0], g.out.inputs["Surface"])
        vol = g.n("ShaderNodeVolumePrincipled")
        vol.inputs["Color"].default_value = (0.05, 0.007, 0.005, 1.0)
        try:
            vol.inputs["Absorption Color"].default_value = (0.30, 0.035, 0.02, 1.0)
        except Exception:
            pass
        vd = g.n("ShaderNodeVectorMath", operation="DISTANCE")
        _in(vd.inputs[0], g.geo().outputs["Position"])
        vd.inputs[1].default_value = (cx, cy, cz)
        dens = g.math("MULTIPLY", g.ramp1(vd.outputs["Value"], 0.05, rw, 1.0, 0.42), g.math("ADD", 0.8, g.math("MULTIPLY", g.noise(14.0, 3, 0.5), 0.5)))
        _in(vol.inputs["Density"], g.math("MULTIPLY", dens, 120.0))
        g.nt.links.new(vol.outputs["Volume"], g.out.inputs["Volume"])
    return _get("MAT_lab2_table_basinwater", fn)


def m_rag(wl):
    """Linen rag: dirty cream above, blood-soaked below the water line, stains wicking up the cloth."""
    def fn(m):
        g = G(m)
        col = g.ramp(g.noise(14.0, 4, 0.6), [(0.3, (0.44, 0.40, 0.32)), (0.7, (0.60, 0.55, 0.45))])
        sz = _sepz(g, g.co())
        z = sz.outputs["Z"]
        wick = g.math("ADD", z, g.math("MULTIPLY", g.math("SUBTRACT", g.noise(22.0, 4, 0.6), 0.5), 0.035))
        soak = g.ramp1(wick, wl + 0.030, wl - 0.002, 0.0, 1.0)
        blot = g.ramp1(g.noise(9.0, 4, 0.55), 0.55, 0.75, 0.0, 0.5)
        col = g.mix(g.math("MAXIMUM", soak, blot), col, (0.17, 0.028, 0.02))
        g.set("Base Color", col)
        g.set("Roughness", g.math("SUBTRACT", 0.92, g.math("MULTIPLY", soak, 0.35)))
        g.bump(g.math("ADD", g.noise(700.0, 1, 0.5), g.math("MULTIPLY", g.noise(60.0, 4, 0.6), 0.4)), 0.5, 0.0008)
    return _get("MAT_lab2_table_rag", fn)




def sp_brain(rng):
    """Brain: two hemispheres divided by the longitudinal fissure, narrow sulci between broad gyri (zero-set of a noise field, so they connect),
    temporal lobes, cerebellum with its fine folia, stem turned back so the base rests flat."""
    off = Vector((rng.uniform(0, 50), rng.uniform(0, 50), rng.uniform(0, 50)))
    b = B()
    b.sphere((0, 0, 0), 0.5, 150, (1.0, 0.82, 0.72))

    def f(p):
        n = p.normalized()
        s1 = _smoothstep(0.0, 0.11, abs(noise.noise(p * 7.5 + off)))
        s2 = _smoothstep(0.0, 0.14, abs(noise.noise(p * 15.0 + off * 2)))
        d = 0.030 * (s1 - 1.0) + 0.011 * (s2 - 1.0) + 0.010 * noise.noise(p * 3.5 + off)
        fis = math.exp(-(p.y / 0.03) ** 2) * _smoothstep(-0.10, 0.20, p.z)
        d -= 0.07 * fis
        if p.z < -0.14:
            p.z = -0.14 + (p.z + 0.14) * 0.4
        return p + n * d
    b.deform(f)
    c = B()
    c.sphere((-0.34, 0, -0.15), 0.2, 90, (0.8, 1.05, 0.55))
    off2 = off * 0.5

    def f2(p):
        n = (p - Vector((-0.34, 0, -0.15))).normalized()
        return p + n * (0.013 * math.sin((p.z + 0.15) * 90) + 0.006 * noise.noise(p * 20 + off2))
    c.deform(f2)
    b.merge(c.bm)
    b.tube([(-0.06, 0, -0.15), (-0.14, 0.005, -0.17), (-0.24, 0.01, -0.18)], [0.075, 0.06, 0.045], 24)
    for sgn in (-1, 1):
        b.tube([(0.1, sgn * 0.04, -0.16), (0.2, sgn * 0.1, -0.21), (0.3, sgn * 0.12, -0.24)], 0.012, 10)
    return b, 1.0, "brain"


def _nail(nb, tip, d, n, r, w=0.0056, ln=0.0125, s0=0.0035):
    """A curved horn plate on the back of a fingertip. tip = centre of the tip sphere, d = finger direction, n = dorsal normal, r = tip radius."""
    bm = nb.bm
    d, n = Vector(d).normalized(), Vector(n).normalized()
    n = (n - d * n.dot(d)).normalized()
    side = d.cross(n).normalized()
    cu, cv = 7, 9
    Pt = Vector(tip)

    def P(i, j, off):
        u = (i / cu) * 2.0 - 1.0
        s = s0 - (j / cv) * ln
        rs = math.sqrt(max(r * r - max(s, 0.0) ** 2, (0.4 * r) ** 2))
        x = u * w
        hh = math.sqrt(max(rs * rs - x * x, (0.3 * r) ** 2))
        return Pt + d * s + side * x + n * (hh + off)
    T = [[bm.verts.new(P(i, j, 0.0006)) for j in range(cv + 1)] for i in range(cu + 1)]
    Bt = [[bm.verts.new(P(i, j, -0.0004)) for j in range(cv + 1)] for i in range(cu + 1)]
    for i in range(cu):
        for j in range(cv):
            try:
                bm.faces.new((T[i][j], T[i + 1][j], T[i + 1][j + 1], T[i][j + 1]))
                bm.faces.new((Bt[i][j], Bt[i][j + 1], Bt[i + 1][j + 1], Bt[i + 1][j]))
            except ValueError:
                pass
    for i in range(cu):
        for (j, rev) in ((0, False), (cv, True)):
            q = (T[i][j], T[i + 1][j], Bt[i + 1][j], Bt[i][j])
            try:
                bm.faces.new(q[::-1] if rev else q)
            except ValueError:
                pass
    for j in range(cv):
        for (i, rev) in ((0, True), (cu, False)):
            q = (T[i][j], T[i][j + 1], Bt[i][j + 1], Bt[i][j])
            try:
                bm.faces.new(q[::-1] if rev else q)
            except ValueError:
                pass


def sp_hand(rng):
    """A preserved human hand, cut through the lower forearm: one voxel-unioned skin (palm, wrist, thumb, four fingers with knuckles and tendons),
    ragged cut with the ends of radius and ulna, nails, a cord tied round the wrist."""
    off = Vector((rng.uniform(0, 50), rng.uniform(0, 50), rng.uniform(0, 50)))
    sg = rng.choice((-1, 1))
    cu = [rng.uniform(0.75, 1.25) for _ in range(5)]
    sk = B()

    def ell(c, r, M=None, seg=30):
        sk.sphere(c, 1.0, seg, scale=r, M=M)

    # palm, carpus, thenar and hypothenar eminences
    ell((0, 0.002, -0.062), (0.039, 0.0125, 0.040), seg=32)
    ell((0, 0.003, -0.086), (0.040, 0.0125, 0.019))
    ell((0, 0.0, -0.014), (0.030, 0.0165, 0.020))
    ell((0.024, 0.011, -0.046), (0.0165, 0.0125, 0.031), Matrix.Rotation(-0.30, 4, 'Y'))
    ell((-0.031, 0.006, -0.054), (0.0105, 0.0095, 0.033), Matrix.Rotation(0.08, 4, 'Y'))
    fa = B()
    fa.tube([(0, 0, -0.01), (0, 0, 0.02), (0, 0, 0.052)], [0.0300, 0.0292, 0.0285], 30)
    fa.xform(Matrix.Diagonal((1.0, 0.72, 1.0, 1.0)))
    sk.merge(fa.bm)
    # fingers: index, middle, ring, little. Each flexes a little at every joint, as a dead hand relaxes.
    mcp = [(0.0335, -0.0015, -0.097), (0.0115, -0.0015, -0.100), (-0.0110, -0.0015, -0.097), (-0.0315, -0.0015, -0.088)]
    seg = [(0.043, 0.026, 0.020), (0.047, 0.029, 0.022), (0.044, 0.028, 0.021), (0.034, 0.020, 0.019)]
    r0 = [0.0092, 0.0094, 0.0088, 0.0079]
    splay = [0.11, 0.015, -0.085, -0.20]
    flex = [(0.16, 0.40, 0.22), (0.18, 0.44, 0.24), (0.24, 0.50, 0.26), (0.30, 0.54, 0.28)]
    tips = []
    for i in range(4):
        c = cu[i]
        p = Vector(mcp[i])
        pts, rd = [p.copy()], [r0[i]]
        a = 0.0
        L = sum(seg[i])
        sacc = 0.0
        joints = []
        d = Vector((0, 0, -1))
        for k in range(3):
            a += flex[i][k] * c
            d = Vector((math.sin(splay[i]) * math.cos(a), math.sin(a), -math.cos(a) * math.cos(splay[i]))).normalized()
            for m_ in range(3):
                p = p + d * seg[i][k] / 3
                sacc += seg[i][k] / 3
                pts.append(p.copy())
                rd.append(r0[i] * (1.0 - 0.28 * sacc / L))
            joints.append((p.copy(), rd[-1], a))
        sk.tube(pts, rd, 16)
        sk.sphere(mcp[i], r0[i] * 1.10, 18, (1.0, 1.0, 1.0))
        sk.sphere((mcp[i][0], mcp[i][1] - 0.0035, mcp[i][2] + 0.002), r0[i] * 1.05, 18)         # the knuckle
        for (jp, jr, ja) in joints[:2]:
            nd = Vector((0, -math.cos(ja), -math.sin(ja)))
            sk.sphere(jp + nd * 0.0010, jr * 1.10, 16, (1.0, 0.95, 1.0))
        sk.sphere(p + d * 0.0016, rd[-1], 16, (1.0, 0.95, 1.1))
        nd = Vector((0, -math.cos(a), -math.sin(a)))
        tips.append((p + d * 0.0016, d.copy(), nd, rd[-1]))
    # webs between the fingers
    for i in range(3):
        c = (Vector(mcp[i]) + Vector(mcp[i + 1])) * 0.5
        ell((c.x, c.y + 0.0015, c.z - 0.006), (0.0085, 0.0045, 0.008), seg=20)
    # thumb: carpometacarpal, metacarpophalangeal and interphalangeal joints, relaxed alongside the index
    tp = [(0.026, 0.004, -0.034), (0.038, 0.007, -0.049), (0.048, 0.011, -0.064), (0.054, 0.015, -0.078), (0.058, 0.019, -0.090), (0.060, 0.021, -0.100), (0.060, 0.022, -0.108)]
    tr = [0.0138, 0.0128, 0.0120, 0.0112, 0.0105, 0.0097, 0.0090]
    tpp = smooth_path(tp, 3)
    trr = [float(np.interp(k / (len(tpp) - 1), np.linspace(0, 1, len(tr)), tr)) for k in range(len(tpp))]
    sk.tube(tpp, trr, 16)
    sk.sphere(tp[2], 0.0132, 16)
    sk.sphere(tp[4], 0.0115, 16)
    tdir = (Vector(tp[-1]) - Vector(tp[-2])).normalized()
    sk.sphere(Vector(tp[-1]) + tdir * 0.0014, 0.0090, 16, (1.0, 0.95, 1.1))
    tn = Vector((0.5, -0.85, 0.0))
    tips.append((Vector(tp[-1]) + tdir * 0.0014, tdir, tn, 0.0090))
    # tendons and metacarpal heads on the back of the hand
    for i in range(4):
        x1 = mcp[i][0]
        tpts = []
        for k in range(7):
            t = k / 6.0
            x = x1 * (0.55 + 0.45 * t)
            yb = 0.002 - 0.0125 * math.sqrt(max(0.06, 1 - (x / 0.039) ** 2))
            tpts.append((x, yb + 0.0003, -0.012 - t * 0.082))
        sk.tube(tpts, [0.0021] * 7, 8)
    # the continuous skin
    remesh_union(sk, 0.0012, 6, 0.55)
    bm = sk.bm
    cl = bm.verts.layers.float.new("cut")
    zt0 = 0.050
    for v in bm.verts:
        x, y, z = v.co
        if z > 0.036:
            rho = math.hypot(x / 0.0295, y / 0.0212)
            rim = _smoothstep(0.55, 1.0, rho)
            jag = 0.0045 * _nz((x, y, 0.0), off, 170.0) + 0.0022 * _nz((x, y, 0.0), off, 480.0)
            tgt = zt0 - 0.0055 * rim + jag * (0.35 + 0.65 * rim)
            v.co.z = z + (tgt - zt0) * _smoothstep(0.036, zt0, z)
    bm.normal_update()
    for v in bm.verts:
        v[cl] = _smoothstep(0.35, 0.75, v.normal.z) * _smoothstep(0.036, 0.046, v.co.z)
        p = v.co
        if v.co.z < 0.040:           # waterlogged skin: fine ripple in the geometry as well as the bump map
            v.co += v.normal * (0.0001 * _nz(p, off, 150.0) + 0.0005 * _nz(p, off, 55.0))
    # bones: the cut ends of radius (thumb side) and ulna, hollow cortex with a spongy floor
    bone, marrow, tend = B(), B(), B()
    for (bx_, by_, ro, ri, hh) in ((0.0125, 0.001, 0.0088, 0.0064, 0.0556), (-0.0165, -0.003, 0.0068, 0.0047, 0.0543)):
        bone.lathe([(ro, 0.040), (ro, hh), (ri, hh - 0.0004), (ri, hh - 0.0046), (0, hh - 0.0050)], (bx_, by_, 0), 28)
        marrow.lathe([(0, hh - 0.0049), (ri - 0.0002, hh - 0.0049), (ri - 0.0002, hh - 0.0042), (ri * 0.5, hh - 0.0036), (0, hh - 0.0033)], (bx_, by_, 0), 24)

    def chip(p):
        q = p.copy()
        if p.z > 0.046:
            q.z -= 0.0020 * max(0.0, _nz(p, off, 420.0) + 0.1) * _smoothstep(0.046, 0.0545, p.z)
            q.x += 0.0003 * _nz(p, off, 700.0)
        return q
    bone.deform(chip)
    marrow.deform(lambda p: p + Vector((0, 0, 0.0005 * _nz(p, off, 900.0))))
    for (tx, ty) in ((-0.003, 0.0), (-0.002, 0.012), (0.005, -0.012), (-0.0075, -0.012), (0.020, 0.010)):
        tend.tube([(tx, ty, 0.046), (tx, ty, 0.0518 + 0.0014 * _nz((tx, ty, 0), off, 300.0))], 0.0018, 10)
    # nails
    nails = B()
    for (tp_, td, tn_, tr_) in tips:
        _nail(nails, tp_, td, tn_, tr_)
    # cord tied round the wrist, tails knotted above the stump
    tw = B()
    K = tie_cord(tw, (0, 0, 0.0245), (0, 0, 1), 0.0302, 0.0218, 0.0425, 2.2, 0.0012, off.x)
    an = B()
    an.bm.verts.new(K)
    allp = [sk, nails, bone, marrow, tend, tw, an]
    if sg < 0:
        for p_ in allp:
            mir_x(p_)
    return (sk, [("Nail", nails, lambda i: m_horn()), ("Bone", bone, lambda i: m_bone()), ("Marrow", marrow, lambda i: m_marrow()),
                 ("Tendon", tend, lambda i: m_plain("tendon", (0.68, 0.62, 0.46), 0.4, 0.1)), ("Twine", tw, lambda i: m_twine()), ("@", an, None)]), 0.26, "hand"


def _aur(sk, c, a, n, la, lb, th, nl, lr):
    """Atrial appendage: a flat flap with a lobed, crinkled rim."""
    a = Vector(a).normalized()
    n = Vector(n).normalized()
    n = (n - a * n.dot(a)).normalized()
    b_ = n.cross(a).normalized()
    M = Matrix.Identity(4)
    for i in range(3):
        M[i][0], M[i][1], M[i][2] = a[i], b_[i], n[i]
    sk.sphere(c, 1.0, 24, scale=(la, lb, th), M=M)
    for k in range(nl):
        ph = -1.25 + 2.5 * k / (nl - 1)
        pos = Vector(c) + a * (la * math.cos(ph) * 0.98) + b_ * (lb * math.sin(ph) * 1.0) * 1.0
        rl = lr.uniform(0.0036, 0.0054)
        sk.sphere(pos, rl, 12, (1.0, 1.0, 0.8), M=M)


def sp_heart(rng):
    """Heart with the great vessels cut short: ventricles with their groove, both atria and crinkled auricles, aortic arch with its three branches,
    pulmonary trunk and arteries, caval and pulmonary vein stumps with wall thickness, coronary vessels embedded in lobed yellow fat."""
    off = Vector((rng.uniform(0, 50), rng.uniform(0, 50), rng.uniform(0, 50)))
    lr = random.Random(int(off.x * 100) + 7)
    sk = B()
    tilt = Matrix.Rotation(-0.42, 4, 'Y')

    def ell(c, r, M=None, seg=30):
        sk.sphere(c, 1.0, seg, scale=r, M=M)

    ell((0.012, 0.006, -0.012), (0.030, 0.027, 0.052), tilt, 34)       # left ventricle
    ell((-0.011, -0.015, -0.012), (0.029, 0.019, 0.045), tilt, 34)     # right ventricle
    ell((0.0, 0.0, 0.026), (0.034, 0.026, 0.020))                       # base
    ell((-0.036, -0.006, 0.030), (0.019, 0.018, 0.026), None, 28)       # right atrium
    ell((0.012, 0.017, 0.040), (0.026, 0.013, 0.016))                   # left atrium
    _aur(sk, (-0.016, -0.027, 0.044), (0.9, -0.2, 0.25), (0, -1, 0.1), 0.018, 0.012, 0.0055, 7, lr)
    _aur(sk, (0.026, -0.022, 0.040), (0.6, -0.25, -0.55), (0.3, -1, 0.2), 0.016, 0.009, 0.0050, 6, lr)
    # solid roots of the great vessels inside the union, so they grow out of the heart
    sk.tube([(-0.003, -0.002, 0.026), (-0.004, -0.002, 0.050)], [0.0135, 0.0130], 18)
    sk.tube([(0.004, -0.018, 0.030), (0.008, -0.021, 0.050)], [0.0125, 0.0122], 18)
    sk.tube([(-0.034, -0.004, 0.044), (-0.034, -0.003, 0.058)], [0.0105, 0.0105], 16)
    remesh_union(sk, 0.0015, 3, 0.5)
    bm = sk.bm
    bm.normal_update()
    for v in bm.verts:
        p = v.co
        v.co += v.normal * (0.0006 * _nz(p, off, 95.0) + 0.0012 * _nz(p, off, 38.0))
    bm.normal_update()
    try:
        from mathutils.bvhtree import BVHTree
        bvh = BVHTree.FromBMesh(bm)
    except Exception:
        bvh = None

    def snap(p, lift):
        p = Vector(p)
        if bvh is None:
            return p
        loc, nrm, _i, _d = bvh.find_nearest(p)
        return loc + nrm * lift if loc is not None else p
    vs = B()
    # great vessels (hollow, cut)
    ap = smooth_path([(-0.003, -0.002, 0.030), (-0.004, -0.003, 0.050), (-0.002, -0.001, 0.070), (0.006, 0.006, 0.082), (0.020, 0.011, 0.082), (0.030, 0.013, 0.070), (0.033, 0.013, 0.052)], 5)
    ar = [0.0135 - 0.0024 * k / (len(ap) - 1) for k in range(len(ap))]
    hollow_vessel(vs, ap, ar, 0.0019, 22, False, True, 0.0012, off.x)
    hollow_vessel(vs, smooth_path([(-0.001, 0.001, 0.078), (-0.005, 0.002, 0.095), (-0.010, 0.003, 0.113)], 4), 0.0066, 0.0014, 16, False, True, 0.0012, off.y)
    hollow_vessel(vs, smooth_path([(0.010, 0.005, 0.081), (0.012, 0.007, 0.100), (0.012, 0.008, 0.112)], 4), 0.0046, 0.0012, 14, False, True, 0.0010, off.z)
    hollow_vessel(vs, smooth_path([(0.021, 0.010, 0.081), (0.030, 0.012, 0.098), (0.040, 0.012, 0.108)], 4), 0.0052, 0.0013, 14, False, True, 0.0011, off.x + 3)
    hollow_vessel(vs, smooth_path([(0.004, -0.018, 0.030), (0.008, -0.021, 0.048), (0.010, -0.016, 0.064), (0.010, -0.008, 0.075)], 4), 0.0125, 0.0018, 20, False, False)
    hollow_vessel(vs, smooth_path([(0.010, -0.008, 0.073), (0.024, 0.000, 0.078), (0.040, 0.006, 0.077)], 4), 0.0090, 0.0015, 16, False, True, 0.0012, off.y + 2)
    hollow_vessel(vs, smooth_path([(0.010, -0.008, 0.073), (0.004, 0.010, 0.076), (-0.006, 0.021, 0.074), (-0.024, 0.024, 0.068), (-0.040, 0.024, 0.064)], 4), 0.0085, 0.0015, 16, False, True,
                  0.0012, off.z + 2)
    hollow_vessel(vs, smooth_path([(-0.034, -0.004, 0.044), (-0.034, -0.003, 0.075), (-0.033, -0.002, 0.095)], 4), 0.0105, 0.0016, 18, False, True, 0.0014, off.x + 5)
    hollow_vessel(vs, [(-0.032, 0.002, -0.004), (-0.031, 0.003, -0.020), (-0.030, 0.004, -0.032)], 0.0115, 0.0016, 18, False, True, 0.0014, off.y + 5)
    hollow_vessel(vs, [(0.030, 0.018, 0.042), (0.037, 0.021, 0.045), (0.045, 0.025, 0.048)], 0.0055, 0.0013, 12, False, True, 0.001, off.z + 5)
    hollow_vessel(vs, [(-0.006, 0.022, 0.040), (-0.014, 0.027, 0.043), (-0.022, 0.032, 0.046)], 0.0055, 0.0013, 12, False, True, 0.001, off.x + 7)
    sk.merge(vs.bm)
    # coronary arteries in the grooves, with lobed yellow fat
    fat, cor = B(), B()
    paths = [([(0.000, -0.030, 0.032), (0.004, -0.029, 0.012), (0.010, -0.026, -0.012), (0.017, -0.020, -0.034), (0.022, -0.012, -0.052)], 0.0046, 0.0024),
             ([(0.016, -0.018, 0.034), (0.030, -0.006, 0.030), (0.034, 0.008, 0.024), (0.026, 0.020, 0.014), (0.014, 0.026, 0.006)], 0.0060, 0.0022),
             ([(-0.014, -0.025, 0.032), (-0.030, -0.018, 0.024), (-0.040, -0.004, 0.012), (-0.038, 0.010, 0.000), (-0.026, 0.020, -0.012)], 0.0060, 0.0024)]
    for (pp, fr, cr) in paths:
        sp_ = smooth_path([snap(p, 0.0) for p in pp], 4)
        sp_ = [snap(p, 0.0) for p in sp_]
        for q in sp_:
            for _ in range(2):
                qq = snap(q + Vector((lr.uniform(-0.0035, 0.0035), lr.uniform(-0.0035, 0.0035), lr.uniform(-0.0035, 0.0035))), 0.0012)
                fat.sphere(qq, fr * lr.uniform(0.6, 1.1), 10, (1.0, 1.0, 0.7))
        cor.tube([snap(p, 0.0042) for p in sp_], cr, 8)
    # ligature round the brachiocephalic stump
    tw = B()
    K = tie_cord(tw, (-0.0072, 0.0026, 0.1040), (-0.009, 0.0025, 0.030), 0.0086, 0.0086, 0.0155, 2.0, 0.0011, off.y)
    an = B()
    an.bm.verts.new(K)
    return (sk, [("Fat", fat, lambda i: m_fat()), ("Coronary", cor, lambda i: m_plain("coronary", (0.30, 0.12, 0.09), 0.35, 0.2)),
                 ("Twine", tw, lambda i: m_twine()), ("@", an, None)]), 0.2, "heart"


def sp_eyes(rng):
    """A pair of eyes: pale yellowed sclera with muscle stumps and a trailing optic nerve resting on the floor, a clear glassy cornea over a brown/grey
    iris with a black pupil."""
    b = B()
    iris = B()
    pupil = B()
    cornea = B()
    for sgn in (-1, 1):
        c = Vector((rng.uniform(-0.004, 0.004), sgn * 0.0135, 0.0)) + Vector((0, 0, 0))
        ang = rng.uniform(-0.5, 0.5)
        M = Matrix.Rotation(ang, 4, 'Z')
        r = 0.0125
        sc = B()
        sc.sphere((0, 0, 0), r, 44)
        sc.tube([(-r * 0.9, 0, -r * 0.1), (-r * 1.8, sgn * 0.003, -r * 0.55), (-r * 2.8, sgn * 0.006, -r + 0.003), (-r * 3.8, sgn * 0.007, -r + 0.0021)], [0.0029, 0.0027, 0.0024, 0.0020], 10)
        for k in range(4):
            a = TAU * k / 4 + 0.4
            sc.tube([(-r * 0.2, 0.0, 0.0), (-r * 0.9, math.cos(a) * 0.011, math.sin(a) * 0.011)], [0.0020, 0.0024], 8)
        sc.xform(Matrix.Translation(c) @ M)
        b.merge(sc.bm)
        ic = B()
        ic.lathe(rnd([(0, r * 1.15), (0.0055, r * 1.115), (0.0072, r * 1.07), (0.0075, r * 0.97), (0, r * 0.97)], [0, 0, 0.002, 0.001, 0], 2), (0, 0, 0), 32, M=rot_to((1, 0, 0)))
        ic.xform(Matrix.Translation(c) @ M)
        iris.merge(ic.bm)
        pu = B()
        pu.lathe([(0, r * 1.162), (0.0026, r * 1.158), (0.0030, r * 1.146), (0.0030, r * 1.10)], (0, 0, 0), 20, M=rot_to((1, 0, 0)))
        pu.xform(Matrix.Translation(c) @ M)
        pupil.merge(pu.bm)
        co = B()
        co.sphere((r * 0.66, 0, 0), r * 0.55, 32)
        co.xform(Matrix.Translation(c) @ M)
        cornea.merge(co.bm)
    return (b, [("Iris", iris, lambda i: m_iris(i)), ("Pupil", pupil, lambda i: m_plain("pupil", (0.01, 0.01, 0.01), 0.1, 0.8)),
                ("Cornea", cornea, lambda i: m_cornea())]), 0.05, "eyes"


def sp_kidney(rng):
    """Bean-shaped kidney with the hilum notch, a ureter and cut renal vessels; lies on its side."""
    off = Vector((rng.uniform(0, 50), rng.uniform(0, 50), rng.uniform(0, 50)))
    b = B()
    b.sphere((0, 0, 0), 1.0, 96, (0.030, 0.0175, 0.055))

    def f(p):
        q = p.copy()
        ind = math.exp(-((q.z / 0.016) ** 2 + (q.x / 0.017) ** 2)) if q.y < 0 else 0.0
        q.y += 0.013 * ind
        q.y -= 0.30 * q.z * q.z / 0.055
        n = (q - Vector((0, 0, q.z))).normalized() if (q.x != 0 or q.y != 0) else Vector((1, 0, 0))
        return q + n * (0.0009 * noise.noise(q * 90 + off) + 0.0016 * noise.noise(q * 33 + off))
    b.deform(f)
    vs = B()
    hollow_vessel(vs, smooth_path([(0.0, -0.010, -0.004), (0.004, -0.019, -0.022), (0.008, -0.024, -0.046), (0.009, -0.026, -0.066)], 4), [0.0030, 0.0028, 0.0026, 0.0025], 0.0010, 12, False, True)
    hollow_vessel(vs, smooth_path([(0.0, -0.012, 0.008), (0.0, -0.022, 0.012), (-0.002, -0.032, 0.016)], 4), 0.0046, 0.0012, 14, False, True, 0.001, off.x)
    hollow_vessel(vs, smooth_path([(0.0, -0.011, 0.002), (0.004, -0.020, 0.0), (0.006, -0.028, -0.002)], 4), 0.0030, 0.0010, 12, False, True, 0.001, off.y)
    b.merge(vs.bm)
    return b, 0.13, "kidney"


def sp_lung(rng):
    """Both lungs as separate lobes (right three, left two) so the fissures are real creases, hilar bronchi and a ribbed trachea."""
    off = Vector((rng.uniform(0, 50), rng.uniform(0, 50), rng.uniform(0, 50)))
    b = B()

    def lobe(c, r, M=None):
        b.sphere(c, 1.0, 40, scale=r, M=M)
    # right lung (x < 0): upper, middle, lower
    lobe((-0.052, 0.0, 0.050), (0.036, 0.038, 0.038), Matrix.Rotation(0.1, 4, 'Y'))
    lobe((-0.060, -0.008, 0.012), (0.034, 0.036, 0.026))
    lobe((-0.052, 0.012, -0.032), (0.040, 0.044, 0.052), Matrix.Rotation(-0.08, 4, 'Y'))
    # left lung (x > 0): upper with lingula, lower
    lobe((0.052, 0.0, 0.042), (0.034, 0.038, 0.048), Matrix.Rotation(-0.1, 4, 'Y'))
    lobe((0.050, 0.010, -0.034), (0.038, 0.042, 0.050), Matrix.Rotation(0.08, 4, 'Y'))
    lobe((0.058, -0.012, -0.004), (0.022, 0.026, 0.040))
    remesh_union(b, 0.0022, 3, 0.5)
    for v in b.bm.verts:
        p = v.co
        n = Vector((p.x, p.y * 0.5, 0.0)).normalized() if abs(p.x) > 1e-6 else Vector((1, 0, 0))
        v.co += n * (0.0012 * noise.noise(p * 70 + off) + 0.0018 * noise.noise(p * 24 + off))
    vs = B()
    # trachea with cartilage rings, main bronchi into the hila
    n = 16
    tr = [(0.0, 0.004, 0.07 + 0.075 * k / (n - 1)) for k in range(n)]
    hollow_vessel(vs, tr, [0.0105 + 0.0010 * (k % 2) for k in range(n)], 0.0016, 18, False, True, 0.0014, off.x)
    for sgn in (-1, 1):
        hollow_vessel(vs, smooth_path([(0.0, 0.004, 0.07), (sgn * 0.016, 0.004, 0.058), (sgn * 0.034, 0.004, 0.040)], 4), [0.0085, 0.0072, 0.0060], 0.0013, 14, False, False)
    b.merge(vs.bm)
    return b, 0.4, "lung"


def sp_liver(rng):
    b = B()
    off = Vector((rng.uniform(0, 50), rng.uniform(0, 50), rng.uniform(0, 50)))
    b.sphere((0, 0, 0), 0.5, 48, (1.0, 0.65, 0.38))
    b.sphere((-0.44, -0.12, -0.02), 0.32, 36, (1.0, 0.7, 0.4))

    def f(p):
        n = p.normalized()
        return p + n * (0.03 * noise.noise(p * 5 + off) + 0.01 * noise.noise(p * 13 + off))
    b.deform(f)
    b.sphere((0.3, -0.3, -0.18), 0.14, 24, (1.0, 0.7, 0.7))
    return b, 0.2, "liver"


def sp_intestine(rng):
    b = B()
    off = rng.uniform(0, 10)
    pts = []
    n = 170
    for i in range(n):
        t = i / (n - 1)
        a = TAU * 5.0 * t + off
        R = 0.3 + 0.07 * math.sin(a * 2.3)
        pts.append((R * math.cos(a), R * math.sin(a), -0.5 + 1.0 * t + 0.07 * math.sin(a * 3.0)))
    b.tube(pts, [0.075 + 0.012 * math.sin(i * 0.6) for i in range(n)], 14)
    return b, 0.14, "gut"


def sp_spine(rng):
    """A run of vertebrae on a gentle S-curve: body with a waist, neural arch ring round the canal, spinous and transverse processes, articular
    facets; fibrous discs between them. Hung by its top."""
    n = rng.randint(8, 11)
    b = B()
    dsc = B()
    for i in range(n):
        s = 0.72 + 0.045 * i                       # cervical small -> lumbar large
        z = 0.0
        # cumulative height
        z = sum(0.021 * (0.72 + 0.045 * k) + 0.0065 * (0.72 + 0.045 * k) for k in range(i))
        yc = 0.012 * math.sin(i * 0.55)
        xc = 0.006 * math.sin(i * 0.4 + 1.0)
        ti = 0.05 * math.cos(i * 0.55)
        v = B()
        v.lathe(rnd([(0.0, 0.0), (0.0155 * s, 0.0), (0.0140 * s, 0.0105 * s), (0.0155 * s, 0.021 * s), (0.0, 0.021 * s)], [0, 0.002, 0.003, 0.002, 0], 3), (0, 0, 0), 28)
        ac = (0.0, -0.0225 * s, 0.0105 * s)
        ring = [(ac[0] + 0.0105 * s * math.cos(TAU * k / 20), ac[1] + 0.0100 * s * math.sin(TAU * k / 20), ac[2]) for k in range(20)]
        v.tube(ring, [0.0042 * s] * 20, 8, closed=True)
        v.tube([(0, -0.0300 * s, 0.0115 * s), (0, -0.050 * s, 0.003 * s), (0, -0.058 * s, -0.006 * s)], [0.0050 * s, 0.0036 * s, 0.0026 * s], 8)
        for sg in (-1, 1):
            v.tube([(sg * 0.012 * s, -0.021 * s, 0.0105 * s), (sg * 0.030 * s, -0.026 * s, 0.0115 * s), (sg * 0.040 * s, -0.027 * s, 0.0105 * s)], [0.0038 * s, 0.0030 * s, 0.0024 * s], 8)
            v.sphere((sg * 0.0092 * s, -0.030 * s, 0.021 * s), 0.0036 * s, 10)
        v.xform(Matrix.Translation((xc, yc, z)) @ Matrix.Rotation(ti, 4, 'X'))
        b.merge(v.bm)
        if i < n - 1:
            d = B()
            d.lathe(rnd([(0.0, 0.0), (0.0168 * s, 0.0), (0.0172 * s, 0.003), (0.0168 * s, 0.0065 * s), (0.0, 0.0065 * s)], [0, 0.001, 0.001, 0.001, 0], 2), (0, 0, 0), 28)
            d.xform(Matrix.Translation((xc, yc, z + 0.021 * s)) @ Matrix.Rotation(ti, 4, 'X'))
            dsc.merge(d.bm)
    tw = B()
    K = tie_cord(tw, (xc, yc, z + 0.010 * s), (0, 0, 1), 0.0170 * s, 0.0170 * s, 0.030, 2.0, 0.0011, 3.0)
    an = B()
    an.bm.verts.new(K)
    return (b, [("Disc", dsc, lambda i: m_plain("disc", (0.46, 0.40, 0.30), 0.5, 0.1)), ("Twine", tw, lambda i: m_twine()), ("@", an, None)]), 0.5, "spine"

def sp_teeth(rng):
    b = B()
    for i in range(18):
        t = B()
        t.lathe(rnd([(0.0, 0.0), (0.03, 0.0), (0.045, 0.04), (0.05, 0.1), (0.04, 0.14), (0.02, 0.15), (0.0, 0.145)], [0, 0, 0.02, 0.02, 0.02, 0.01, 0], 3), (0, 0, 0), 14)
        for sg in (-1, 1):
            t.tube([(sg * 0.02, 0, 0.0), (sg * 0.02, 0, -0.09), (sg * 0.012, 0, -0.14)], [0.022, 0.018, 0.008], 10)
        ang = Matrix.Rotation(rng.uniform(0, TAU), 4, 'Z') @ Matrix.Rotation(rng.uniform(1.2, 1.9), 4, 'X')
        r = 0.25 * math.sqrt(rng.random())
        a = rng.uniform(0, TAU)
        t.xform(Matrix.Translation((r * math.cos(a), r * math.sin(a), rng.uniform(0, 0.12))) @ ang)
        b.merge(t.bm)
    return b, 0.3, "teeth"


SPECIMENS = [sp_brain, sp_hand, sp_eyes, sp_heart, sp_kidney, sp_lung, sp_liver, sp_intestine, sp_spine, sp_teeth, sp_brain, sp_heart, sp_hand, sp_eyes, sp_kidney, sp_intestine]


def flesh_for(kind, i):
    v = i % 3
    if kind == "brain":
        c = [((0.36, 0.31, 0.24), (0.52, 0.45, 0.35)), ((0.32, 0.27, 0.21), (0.48, 0.40, 0.31)), ((0.40, 0.35, 0.28), (0.56, 0.49, 0.39))][v]
        return m_flesh("brain%d" % v, c[0], c[1], 0.3, 14.0, 0.9, 0.4, vein=(0.42, 0.22, 0.17))
    if kind == "hand":
        return m_hand_skin(v)
    if kind == "heart":
        return m_heart(v)
    if kind == "kidney":
        return m_flesh("kidney%d" % v, (0.34, 0.24, 0.19), (0.50, 0.38, 0.30), 0.3, 40.0, 0.55, 0.35, vein=(0.36, 0.2, 0.15))
    if kind == "lung":
        return m_flesh("lung%d" % v, (0.17, 0.14, 0.15), (0.34, 0.27, 0.26), 0.25, 30.0, 0.7, 0.4, vein=(0.07, 0.06, 0.08))
    if kind == "liver":
        return m_flesh("liver%d" % v, (0.16, 0.06, 0.03), (0.3, 0.12, 0.06), 0.25, 10.0, 0.3, 0.3)
    if kind == "gut":
        return m_flesh("gut%d" % v, (0.5, 0.3, 0.26), (0.68, 0.45, 0.38), 0.35, 20.0, 0.4, 0.3, vein=(0.4, 0.15, 0.15))
    if kind == "eyes":
        return m_flesh("sclera%d" % v, (0.46, 0.42, 0.33), (0.60, 0.55, 0.45), 0.2, 60.0, 0.3, 0.25, vein=(0.42, 0.14, 0.11))
    return m_bone()


def m_iris(i):
    cols = [((0.08, 0.2, 0.3), (0.2, 0.4, 0.5)), ((0.14, 0.07, 0.03), (0.3, 0.17, 0.07)), ((0.12, 0.2, 0.1), (0.28, 0.36, 0.14))]
    c = cols[i % 3]

    def fn(m):
        g = G(m)
        g.set("Base Color", g.ramp(g.noise(300.0, 5, 0.6), [(0.3, c[0]), (0.7, c[1])]))
        g.set("Roughness", 0.15)
        g.set("Coat Weight", 1.0)
        g.set("Coat Roughness", 0.02)
    return _get("MAT_lab2_table_iris_%d" % (i % 3), fn)


FLUIDS = [("pale", (0.92, 0.80, 0.45), 4.0), ("amber", (0.88, 0.55, 0.15), 5.5), ("green", (0.58, 0.72, 0.30), 5.5), ("amberb", (0.80, 0.50, 0.14), 6.5),
          ("olive", (0.70, 0.66, 0.28), 5.0), ("brown", (0.62, 0.38, 0.14), 6.0)]


def fluid_for(i):
    t, c, d = FLUIDS[i % len(FLUIDS)]
    return m_fluid(t, c, d, absorb=tuple(0.8 * v for v in c), cloud=0.5)


# ---------------------------------------------------------------------------------------------------------------- jars, bottles, books


JARLOG = []


def _sp_fallback(rng):
    b = B()
    b.sphere((0, 0, 0), 0.04, 24, (1.0, 0.8, 0.7))
    return b, 0.1, "brain"


def jar(col, name, x, y, z0, R, H, seed, idx):
    rng = random.Random(seed)
    objs = []
    wall = rng.uniform(0.0045, 0.0065)
    tb = rng.uniform(0.011, 0.016)
    Hb = H * rng.uniform(0.84, 0.9)
    Rn = R * rng.uniform(0.74, 0.86)
    lip = rng.uniform(0.003, 0.0055)
    outer = [(0, 0), (R, 0), (R, Hb), (Rn + lip, H - 0.012), (Rn + lip, H), (Rn - 0.004, H)]
    inner = [(Rn - 0.004, H), (Rn - 0.004, H - 0.014), (R - wall, Hb - 0.01), (R - wall, tb), (0, tb)]
    oprof = rnd(outer + inner, [0, 0.012, R * 0.45, 0.012, 0.004, 0.0015, 0.0015, 0.01, rng.uniform(0.004, 0.008), 0.004, 0], 4)
    b = B()
    b.lathe(oprof, (x, y, z0), 48, phase=rng.uniform(0, 1))
    g = b.make(col, name + "_Glass", glass(idx), sharp=48)
    objs.append(g)
    # fluid
    gap = 0.0006
    rw = R - wall - gap
    lvl = rng.uniform(0.82, 0.95) * (Hb - tb) + tb
    lvl = min(lvl, Hb - 0.012)
    fprof = [(0, tb + gap), (rw, tb + gap), (rw, lvl + 0.0045), (rw - 0.003, lvl + 0.0012), (rw - 0.011, lvl), (0, lvl)]
    fprof = rnd(fprof, [0, 0.008, 0.004, 0.003, 0.002, 0], 4)
    fb = B()
    fb.lathe(fprof, (x, y, z0), 48, phase=rng.uniform(0, 1))
    objs.append(fb.make(col, name + "_Fluid", fluid_for(rng.randrange(1000) + idx), sharp=60))
    top = rng.choice(["cork", "cloth", "cloth", "pewter", "cork_wax"])
    # tide stain on the glass at the waterline, silt on the floor, motes in the spirit
    tdb = B()
    tdb.lathe([(rw + 0.0001, z0 + lvl - 0.004), (rw + 0.0001, z0 + lvl + 0.010)], (x, y, 0), 48)
    to = tdb.make(col, name + "_Tide", m_tide(), sharp=60)
    if to:
        objs.append(to)
    objs.append(silt_layer(col, name, x, y, z0, rw, tb, seed))
    objs.append(flecks(col, name, x, y, z0, rw, tb, lvl, seed))
    # specimen
    kind_fn = SPECIMENS[idx % len(SPECIMENS)]
    srng = random.Random(seed * 7 + 1)
    try:
        res = kind_fn(srng)
    except Exception:
        traceback.print_exc()
        res = _sp_fallback(srng)
    sb, nat, kind = res
    extras = []
    if isinstance(sb, tuple):
        sb, extras = sb
    hang = kind in ("hand", "spine") or (kind == "heart" and srng.random() < 0.65)
    if not hang:
        extras = [e for e in extras if e[0] not in ("Twine", "@")]
    anchor = None
    for e in extras:
        if e[0] == "@":
            anchor = e[1]
    parts = [sb] + [e[1] for e in extras if e[0] != "@"]
    allp = parts + ([anchor] if anchor is not None else [])
    room = lvl - tb

    def bnds(ps):
        lo = Vector((1e9, 1e9, 1e9))
        hi = Vector((-1e9, -1e9, -1e9))
        for p_ in ps:
            l_, h_ = p_.bounds()
            lo = Vector((min(lo.x, l_.x), min(lo.y, l_.y), min(lo.z, l_.z)))
            hi = Vector((max(hi.x, h_.x), max(hi.y, h_.y), max(hi.z, h_.z)))
        return lo, hi
    if (not hang) and kind in ("brain", "kidney", "lung", "liver", "intestine"):
        flat_bottom(sb, 0.07)
    lo, hi = bnds(allp)
    avail_d = 2 * rw * 0.72
    avail_h = (room - 0.062) if hang else room * 0.82
    if kind == "kidney":
        pose = Matrix.Rotation(srng.uniform(0, TAU), 4, 'Z') @ Matrix.Rotation(srng.choice((-1, 1)) * srng.uniform(1.25, 1.5), 4, 'X')
    elif kind == "heart" and not hang:
        pose = Matrix.Rotation(srng.uniform(0, TAU), 4, 'Z') @ Matrix.Rotation(srng.choice((-1, 1)) * srng.uniform(1.15, 1.45), 4, 'X')
    elif kind in ("brain", "liver") and not hang:
        pose = Matrix.Rotation(srng.uniform(0, TAU), 4, 'Z') @ Matrix.Rotation(srng.uniform(-0.15, 0.15), 4, 'X')
    else:
        pose = Matrix.Rotation(srng.uniform(0, TAU), 4, 'Z')
    cen = (lo + hi) / 2
    for p_ in allp:
        p_.xform(Matrix.Translation(-cen))
        p_.xform(pose)
    lo2, hi2 = bnds(allp)
    dim = hi2 - lo2
    f = min(avail_h / max(dim.z, 1e-6), avail_d / max(max(dim.x, dim.y), 1e-6)) * srng.uniform(0.82, 1.0)
    if kind in ("teeth",):
        f = min(avail_d / 0.55, 0.12) * 1.0
    for p_ in allp:
        p_.xform(Matrix.Scale(f, 4))
    lo2, hi2 = bnds(allp)
    if hang:
        zc = (lvl - 0.034) - hi2.z                      # the cord's knot hangs 34 mm under the surface
    elif kind == "teeth":
        zc = tb + 0.0031 - lo2.z
    else:
        zc = tb + 0.0029 - lo2.z                        # resting on the silt, touching it
    T = Matrix.Translation((x, y, z0 + zc))
    for p_ in allp:
        p_.xform(T)
    lo2, hi2 = bnds(parts)
    att = None
    if hang:
        if anchor is not None and len(anchor.bm.verts):
            att = next(iter(anchor.bm.verts)).co.copy()
        else:
            top_v = max(sb.bm.verts, key=lambda v_: v_.co.z)
            att = top_v.co.copy()
    wr = max(math.hypot(v_.co.x - x, v_.co.y - y) for p_ in parts for v_ in p_.bm.verts)
    objs.append(sb.make(col, name + "_Specimen", flesh_for(kind, idx), sharp=55))
    for e in extras:
        if e[0] == "@" or e[2] is None:
            continue
        o_ = e[1].make(col, name + "_" + e[0], e[2](idx), sharp=55)
        if o_:
            objs.append(o_)
    # lid first (the cord starts from it)
    objs += jar_top(col, name, x, y, z0, Rn, H, top, rng, idx, lip, R, Hb)
    if hang and att is not None:
        zt = z0 + (H - 0.032 if top in ("cork", "cork_wax") else (H - 0.022 if top == "pewter" else H + 0.0016))
        lr = random.Random(seed * 5 + 3)
        P0 = Vector((x, y, zt))
        pts = []
        for k in range(9):
            t = k / 8.0
            q = P0 * (1 - t) + att * t
            q.x += 0.0016 * math.sin(t * 5.0 + seed) * math.sin(t * PI)
            q.y += 0.0016 * math.cos(t * 4.0 + seed) * math.sin(t * PI)
            pts.append(q)
        tb_ = B()
        tb_.tube(pts, 0.00095, 8)
        objs.append(tb_.make(col, name + "_Hang", m_twine(), sharp=60))
    gaps = "hung: cord %.0f mm, specimen bottom %.1f mm above floor, top %.1f mm under surface" % ((zt - att.z) * 1000 if hang and att is not None else 0.0, (lo2.z - (z0 + tb)) * 1000,
                                                                                                        (z0 + lvl - hi2.z) * 1000) if hang else \
        "rests: %.1f mm clear of silt, %.1f mm above glass floor" % ((lo2.z - (z0 + tb + 0.0031)) * 1000, (lo2.z - (z0 + tb)) * 1000)
    JARLOG.append("%s %-9s R=%.3f H=%.3f fluid %.3f | %s | widest %.1f mm from axis, wall gap %.1f mm" % (name[-5:], kind, R, H, lvl, gaps, wr * 1000, (rw - wr) * 1000))
    # label
    if rng.random() < 0.7:
        objs.append(label(col, name + "_Label", x, y, z0, R, H, rng, idx))
    return objs


def jar_membrane(col, name, x, y, z0, Rn, lip, H, ph, nfold, idx):
    """Bladder or parchment stretched over the mouth: a thin, translucent, finely creased drum, tied below the lip with waxed cord; the surplus hangs
    below the cord in sharp pleats with a ragged hem."""
    lr = random.Random(int(ph * 997) + idx * 31 + nfold)
    off = Vector((lr.uniform(0, 40), lr.uniform(0, 40), lr.uniform(0, 40)))
    rl = Rn + lip
    zs = H - 0.0165
    rm = rl + 0.0024
    rc = rl + 0.0014
    hang = lr.uniform(0.026, 0.036)
    key = [(rm + 0.013, zs - hang), (rm + 0.008, zs - hang * 0.55), (rm + 0.0030, zs - 0.006), (rm + 0.0004, zs - 0.0006), (rm, zs + 0.0025),
           (rm + 0.0008, H - 0.0105), (rc, H - 0.0045), (rc + 0.0004, H - 0.0010), (rc - 0.0014, H + 0.0014), (rc - 0.004, H + 0.0021), (rc * 0.62, H + 0.0022),
           (rc * 0.30, H + 0.0016), (0.0, H + 0.0010)]
    prof = [(p.x, p.y) for p in smooth_path([(r_, z_, 0.0) for (r_, z_) in key], 4)]
    prof = [(max(r_, 0.0), z_) for (r_, z_) in prof]
    prof[-1] = (0.0, prof[-1][1])
    b = B()
    b.lathe(prof, (x, y, z0), 120)

    def f(p):
        dx, dy = p.x - x, p.y - y
        r = math.hypot(dx, dy)
        if r < 1e-6:
            return p
        a = math.atan2(dy, dx)
        zl = p.z - z0
        kf = _smoothstep(zs - 0.001, zs - 0.020, zl)
        ku = _smoothstep(zs + 0.001, zs + 0.006, zl) * _smoothstep(H - 0.002, H - 0.012, zl)
        pl = _tri(a * nfold / TAU + ph) ** 1.4
        amp = 0.0052 * (0.55 + 0.8 * (0.5 + 0.5 * noise.noise(Vector((math.cos(a) * 1.7 + off.x, math.sin(a) * 1.7 + off.y, off.z)))))
        dr = kf * amp * pl + kf * 0.0016 * math.sin(a * nfold * 2.3 + ph * 2.0) + ku * 0.0006 * math.sin(a * nfold * 3.1 + ph)
        w = _smoothstep(zs - 0.022, zs - hang, zl)
        dz = w * 0.007 * noise.noise(Vector((math.cos(a) * 2.1 + off.y, math.sin(a) * 2.1 + off.z, off.x)))
        dr += w * 0.0025
        kz = _smoothstep(0.55, 0.95, r / rc) * _smoothstep(H - 0.004, H + 0.0002, zl)
        dz += kz * 0.0006 * math.sin(a * (nfold * 2 + 5) + ph * 3.0)
        return Vector((x + (r + dr) * math.cos(a), y + (r + dr) * math.sin(a), p.z + dz))
    b.deform(f)
    try:
        bmesh.ops.recalc_face_normals(b.bm, faces=b.bm.faces[:])
        bmesh.ops.solidify(b.bm, geom=list(b.bm.faces), thickness=0.0006)
    except Exception:
        traceback.print_exc()
    objs = []
    mo = b.make(col, name + "_Cloth", m_membrane(idx), sharp=70)
    if mo:
        objs.append(mo)
    # waxed cord: two close turns, a knot and two tails
    tw = B()
    rs = rm + 0.0010
    nt = 48
    pts = []
    for k in range(int(nt * 2.3) + 1):
        a = ph + TAU * k / nt
        pts.append((x + (rs + 0.0003 * math.sin(k * 0.7)) * math.cos(a), y + (rs + 0.0003 * math.sin(k * 0.7)) * math.sin(a), z0 + zs - 0.0012 + 0.0030 * k / (nt * 2.3)))
    tw.tube(pts, 0.0012, 8)
    kc = Vector(pts[-1])
    out = Vector((kc.x - x, kc.y - y, 0.0)).normalized()
    tw.sphere(kc + out * 0.0010, 0.0028, 12, (1.0, 1.0, 0.8))
    for sg in (-1, 1):
        tang = Vector((-out.y, out.x, 0.0)) * sg
        L = lr.uniform(0.016, 0.030)
        tw.tube(smooth_path([kc, kc + out * 0.004 + tang * 0.004 - Vector((0, 0, 0.006)), kc + out * 0.006 + tang * 0.006 - Vector((0, 0, L * 0.6)),
                             kc + out * 0.004 + tang * lr.uniform(0.0, 0.01) - Vector((0, 0, L))], 4), 0.0011, 7)
    to = tw.make(col, name + "_Twine", m_twine(), sharp=60)
    if to:
        objs.append(to)
    return objs


def jar_wax(col, name, x, y, z0, Rn, lip, R, Hb, H, seedv, idx):
    """Sealing wax poured over a cork: dull, oxblood or black, crazed, with drips and a thick bead at every tongue; runs down the neck."""
    lr = random.Random(int(seedv * 1e5) + idx * 7)
    off = Vector((lr.uniform(0, 40), lr.uniform(0, 40), lr.uniform(0, 40)))
    rl = Rn + lip
    rh = Rn + 0.0035
    ks = (R - rl) / max(H - 0.012 - Hb, 0.02)
    ntg = lr.randint(5, 8)
    tong = [(TAU * (k + lr.uniform(-0.3, 0.3)) / ntg, lr.uniform(0.012, 0.045), lr.uniform(0.15, 0.30)) for k in range(ntg)]
    ns = 120

    def dlen(a):
        d = 0.005 + 0.006 * (0.5 + 0.5 * noise.noise(Vector((math.cos(a) * 2.0 + off.x, math.sin(a) * 2.0 + off.y, off.z))))
        for (ak, L, w) in tong:
            da = (a - ak + PI) % TAU - PI
            d += L * math.exp(-(da / w) ** 2)
        return d
    dome = [(0.0, H + 0.0300), (0.3 * rh, H + 0.0298), (0.65 * rh, H + 0.0288), (rh * 0.94, H + 0.0262), (rh + 0.0010, H + 0.0215), (rh + 0.0016, H + 0.0150),
            (rh + 0.0020, H + 0.0080), (rl + 0.0040, H + 0.0012), (rl + 0.0046, H - 0.0035)]
    nsk = 12
    b = B()
    bm = b.bm
    rows = []
    for j, (r_, z_) in enumerate(dome):
        if j == 0:
            v0 = bm.verts.new((x, y, z0 + z_))
            rows.append([v0] * ns)
        else:
            rows.append([bm.verts.new((x + r_ * math.cos(TAU * i / ns), y + r_ * math.sin(TAU * i / ns), z0 + z_)) for i in range(ns)])
    for k in range(1, nsk + 1):
        s = k / nsk
        row = []
        for i in range(ns):
            a = TAU * i / ns
            zz = (H - 0.0035) - s * dlen(a)
            rg = rl + max(0.0, (H - 0.012) - zz) * ks
            th = 0.0030 * (1 - 0.55 * s) + 0.0026 * math.exp(-((s - 0.88) / 0.09) ** 2)
            th = th * (1.0 - _smoothstep(0.93, 1.0, s)) + 0.0003
            row.append(bm.verts.new((x + (rg + th) * math.cos(a), y + (rg + th) * math.sin(a), z0 + zz)))
        rows.append(row)
    for j in range(len(rows) - 1):
        for i in range(ns):
            i2 = (i + 1) % ns
            q = []
            for v_ in (rows[j][i], rows[j + 1][i], rows[j + 1][i2], rows[j][i2]):
                if v_ not in q:
                    q.append(v_)
            if len(q) >= 3:
                try:
                    bm.faces.new(q)
                except ValueError:
                    pass

    def f(p):
        dx, dy = p.x - x, p.y - y
        r = math.hypot(dx, dy)
        if r < 1e-6:
            return p + Vector((0, 0, 0.0008 * noise.noise(p * 80 + off)))
        a = math.atan2(dy, dx)
        dr = 0.0009 * noise.noise(p * 70 + off) + 0.0005 * noise.noise(p * 190 + off)
        return Vector((x + (r + dr) * math.cos(a), y + (r + dr) * math.sin(a), p.z + 0.0007 * noise.noise(p * 90 + off * 2)))
    b.deform(f)
    return b.make(col, name + "_Seal", m_wax_seal(0 if (idx % 3) else 1), sharp=70)


def jar_top(col, name, x, y, z0, Rn, H, top, rng, idx, lip=0.004, R=None, Hb=None):
    objs = []
    b = B()
    if top in ("cork", "cork_wax"):
        rc = Rn - 0.004
        zb = H - 0.03
        prof = rnd([(0, zb), (rc - 0.003, zb), (rc, H - 0.012), (rc + 0.004, H), (rc + 0.003, H + 0.022), (rc - 0.004, H + 0.026), (0, H + 0.026)],
                   [0, 0.002, 0.002, 0.002, 0.003, 0.003, 0], 3)
        b.lathe(prof, (x, y, z0), 40, phase=rng.random())
        b.deform(lambda p: p + Vector((noise.noise(p * 90) * 0.0007, noise.noise(p * 90 + Vector((5, 5, 5))) * 0.0007, 0)))
        objs.append(b.make(col, name + "_Cork", m_cork(), sharp=60))
        if top == "cork_wax":
            d1 = rng.uniform(0, 0.012)
            d2 = rng.uniform(0, 0.02)
            so = jar_wax(col, name, x, y, z0, Rn, lip, R if R else Rn * 1.3, Hb if Hb else H * 0.87, H, d1 + d2, idx)
            if so:
                objs.append(so)
    elif top == "cloth":
        ph = rng.random() * 6
        nfold = rng.randint(11, 17)
        objs += jar_membrane(col, name, x, y, z0, Rn, lip, H, ph, nfold, idx)
    else:
        rc = Rn + 0.003
        prof = rnd([(0, H - 0.02), (rc - 0.004, H - 0.02), (rc - 0.004, H - 0.002), (rc + 0.003, H), (rc + 0.005, H + 0.004), (rc + 0.005, H + 0.014), (rc * 0.7, H + 0.02),
                    (0.012, H + 0.02), (0.012, H + 0.032), (0.006, H + 0.038), (0, H + 0.038)], [0, 0, 0.002, 0.002, 0.002, 0.004, 0.004, 0.002, 0.004, 0.002, 0], 3)
        b.lathe(prof, (x, y, z0), 48, phase=rng.random())
        objs.append(b.make(col, name + "_Lid", mats.pewter(), sharp=50))
    return objs


# ---------------------------------------------------------------------------------------------------------------- hand-lettered labels and gilt spines
# The `_tex_*` functions are pure Python + numpy + PIL (no bpy): they draw the label and spine images once into tex/table/ (PC only,
# the folder uploads with the part). build() only loads the finished files, so it stays deterministic on the box.

TEX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "table")
_TEX_FONT = {"script": r"C:\Windows\Fonts\MTCORSVA.TTF", "script2": r"C:\Windows\Fonts\FRSCRIPT.TTF",
             "serif": r"C:\Windows\Fonts\GARA.TTF", "serifb": r"C:\Windows\Fonts\GARABD.TTF"}
_PXM = 7000.0           # spine image pixels per metre

# key -> (lines, lifted-corner side). Jars are keyed by specimen, bottles by tincture.
LABEL_TXT = {
    "brain_0": (("Cerebrum", "Aet. 34, 1816"), 1), "brain_1": (("Cerebellum", "No. 9"), -1),
    "hand_0": (("Manus sinistra", "1817"), -1), "hand_1": (("Manus dextra", "No. 21"), 1),
    "eyes_0": (("Oculi", "par. 1815"), 1), "eyes_1": (("Oculus dexter", "No. 6"), -1),
    "heart_0": (("Cor hominis, 1817", "Aet. 27"), 1), "heart_1": (("Cor", "Anno 1814"), -1),
    "kidney_0": (("Ren dexter", "1816"), -1), "kidney_1": (("Renes", "No. 12"), 1),
    "lung_0": (("Pulmo", "sinister"), 1), "lung_1": (("Pulmones", "1815"), -1),
    "liver_0": (("Hepar", "1817"), -1), "liver_1": (("Hepar cirrhot.", "No. 8"), 1),
    "intestine_0": (("Intestinum", "tenue, 1816"), 1), "intestine_1": (("Ileum", "No. 17"), -1),
    "spine_0": (("Columna", "vertebralis"), -1), "spine_1": (("Vertebrae", "No. 4"), 1),
    "teeth_0": (("Dentes", "1814"), 1), "teeth_1": (("Dentes molares", "No. 2"), -1),
    "bot_0": (("Aq. fort.",), 1), "bot_1": (("Sp. vini",), -1), "bot_2": (("Tinct. Opii",), 1),
    "bot_3": (("Ol. Vitrioli",), -1), "bot_4": (("Aq. regia",), 1), "bot_5": (("Sal ammon.",), -1),
}

# one entry per antique book: size (T thickness, D depth, H height) in metres, colour, spine style and title lines
BOOKS_SPEC = {
    "b1": dict(T=0.036, D=0.172, H=0.262, col="calf", style="gilt", label="oxblood", title=("MATERIA", "MEDICA"), vol="T. II", cords=5, seed=11),
    "b2": dict(T=0.029, D=0.150, H=0.236, col="black", style="gilt", label="oxblood", title=("PHARMA-", "COPOEIA", "LOND."), vol="1788", cords=5, seed=12),
    "b3": dict(T=0.046, D=0.186, H=0.272, col="oxblood", style="gilt", label="black", title=("HARVEY", "DE MOTU", "CORDIS"), vol=None, cords=5, seed=13),
    "b4": dict(T=0.025, D=0.140, H=0.214, col="vellum", style="vellum", label=None, title=("Pharmacopoeia",), vol="No. 4", cords=4, seed=14),
    "b5": dict(T=0.033, D=0.166, H=0.255, col="olive", style="gilt", label="black", title=("ALCHEMIA",), vol="T. I", cords=5, seed=15),
    "b6": dict(T=0.042, D=0.178, H=0.272, col="calf", style="gilt", label="oxblood", title=("GALENI", "OPERA", "T. V"), vol=None, cords=5, seed=16),
    "b7": dict(T=0.030, D=0.155, H=0.240, col="black", style="gilt", label=None, title=None, vol=None, cords=5, seed=17),
    "b8": dict(T=0.040, D=0.182, H=0.274, col="oxblood", style="gilt", label="black", title=("VESALII", "FABRICA"), vol="T. I", cords=5, seed=18),
    "b9": dict(T=0.031, D=0.160, H=0.252, col="calf", style="paper", label=None, title=("Chymia", "T. III"), vol=None, cords=4, seed=19),
    "f1": dict(T=0.046, D=0.190, H=0.222, col="black", style="gilt", label="oxblood", title=("ANATOMIA", "HUMANA"), vol="1791", cords=5, seed=21),
    "f2": dict(T=0.032, D=0.150, H=0.190, col="vellum", style="vellum", label=None, title=("Obs. Medicae",), vol="No. 11", cords=4, seed=22),
}


def _tex_layout(H, n):
    """Cord width and the heights of the raised cords on a spine of height H."""
    wc = 0.0055
    return wc, [H * (0.085 + 0.83 * k / (n - 1)) for k in range(n)]


def _tex_label_rect(T, H, n):
    """Leather label on the spine: (x0, x1, z0, z1) in metres, x from the spine centre. It sits in the top compartment."""
    wc, zs = _tex_layout(H, n)
    return (-0.40 * T, 0.40 * T, zs[-2] + wc / 2 + 0.0017, zs[-1] - wc / 2 - 0.0017)


def _tex_font(key, size):
    from PIL import ImageFont
    return ImageFont.truetype(_TEX_FONT[key], max(int(size), 6))


def _tex_field(h, w, gh, gw, seed, octaves=3):
    """Smooth value noise 0..1 (bicubic upsampled random grids, so no blocks)."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        g = rng.random((max(2, gh * 2 ** o), max(2, gw * 2 ** o))).astype(np.float32)
        acc += np.asarray(Image.fromarray(g, "F").resize((w, h), Image.BICUBIC), np.float32) * amp
        tot += amp
        amp *= 0.5
    acc /= tot
    lo, hi = float(acc.min()), float(acc.max())
    return (acc - lo) / max(hi - lo, 1e-6)


def _tex_ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _tex_fit(text, key, maxw, maxh, track=0.0):
    size = maxh
    while True:
        f = _tex_font(key, size)
        w = f.getlength(text) + track * size * max(len(text) - 1, 0)
        if w <= maxw or size <= 8:
            return f, size, w
        size -= 2


def _tex_text(layer, text, key, cx, cy, maxw, maxh, rng, track=0.0, jitter=0.0, tilt=0.0, fill=255):
    """Draw `text` char by char (hand jitter: baseline wobble, tilt) centred on (cx, cy); returns its bounding box."""
    from PIL import Image, ImageDraw
    f, size, w = _tex_fit(text, key, maxw, maxh, track)
    x = cx - w / 2
    asc, desc = f.getmetrics()
    top = cy - (asc + desc) / 2
    xs0, xs1 = x, x + w
    for i, ch in enumerate(text):
        adv = f.getlength(text[:i + 1]) - f.getlength(ch) + track * size * i
        if ch != " ":
            if jitter > 0 or tilt > 0:
                pad = int(size * 0.8)
                tile = Image.new("L", (int(f.getlength(ch)) + 2 * pad, asc + desc + 2 * pad), 0)
                ImageDraw.Draw(tile).text((pad, pad), ch, font=f, fill=255)
                if tilt > 0:
                    tile = tile.rotate(float(rng.normal(0, tilt)), resample=Image.BICUBIC)
                yj = float(rng.normal(0, jitter * size))
                layer.paste(255 if fill == 255 else fill, (int(x + adv - pad), int(top + yj - pad)), tile)
            else:
                ImageDraw.Draw(layer).text((x + adv, top), ch, font=f, fill=fill)
    return xs0, top, xs1, top + asc + desc


def _tex_label(path, lines, corner, seed, w=1280, h=1088, hand="script"):
    """A foxed, stained apothecary label in brown iron-gall ink: copperplate-style hand, ruled border, ink runs, a lifted corner."""
    from PIL import Image, ImageDraw, ImageFilter
    R = random.Random(seed)
    rng = np.random.default_rng(seed)
    s = w / 1280.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    f1, f2, f3 = _tex_field(h, w, 3, 3, seed + 1, 4), _tex_field(h, w, 8, 8, seed + 2, 3), _tex_field(h, w, 60, 60, seed + 3, 2)
    fib = _tex_field(h, w, 120, 14, seed + 4, 2)
    base = np.array([0.80, 0.70, 0.49], np.float32) * R.uniform(0.94, 1.04)
    img = base * (0.88 + 0.2 * f1[..., None]) * (0.97 + 0.06 * f3[..., None]) * (0.985 + 0.03 * fib[..., None])
    # tide marks and blotches (smooth contours of the low-frequency field, never blocks)
    ring = np.exp(-((f1 - R.uniform(0.42, 0.6)) / 0.014) ** 2) * 0.12 + np.exp(-((f2 - R.uniform(0.4, 0.6)) / 0.02) ** 2) * 0.08
    blot = _tex_ss(R.uniform(0.55, 0.64), 0.82, f2) * 0.30 * _tex_ss(0.2, 0.8, f1)
    img = img * (1 - ring[..., None] * np.array([0.35, 0.5, 0.75])) * (1 - blot[..., None] * np.array([0.22, 0.38, 0.62]))
    dx = np.minimum(xx, w - 1 - xx) / w
    dy = np.minimum(yy, h - 1 - yy) / h
    de = np.minimum(dx, dy * h / w)
    img *= (1 - 0.34 * np.exp(-de / 0.05) * (0.5 + f2))[..., None] * np.array([1.0, 0.96, 0.9])
    # foxing
    for _ in range(R.randint(30, 80)):
        cx, cy, rr = R.uniform(0, w), R.uniform(0, h), R.uniform(2, 11) * s
        x0, x1, y0, y1 = int(max(cx - 4 * rr, 0)), int(min(cx + 4 * rr, w)), int(max(cy - 4 * rr, 0)), int(min(cy + 4 * rr, h))
        if x1 <= x0 or y1 <= y0:
            continue
        d = np.hypot(xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy) / rr
        a = (np.exp(-d * d * 1.6) * 0.55 + np.exp(-((d - 1.0) / 0.35) ** 2) * 0.18) * R.uniform(0.35, 0.8)
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a[..., None]) + np.array([0.46, 0.24, 0.09], np.float32) * a[..., None]
    # ink layers
    ink = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(ink)

    def hand_line(pts, wd):
        for (a, b) in zip(pts[:-1], pts[1:]):
            dr.line([a, b], fill=235, width=wd)
    m0 = int(0.055 * w)
    for (inset, wd) in ((m0, max(3, int(5 * s))), (m0 + int(17 * s), max(2, int(2 * s)))):
        x0, y0, x1, y1 = inset, inset, w - inset, h - inset
        for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
            n = max(int(math.hypot(bx - ax, by - ay) / 14), 2)
            pts = [(ax + (bx - ax) * k / n + R.uniform(-1, 1) * s, ay + (by - ay) * k / n + R.uniform(-1, 1) * s) for k in range(n + 1)]
            hand_line(pts, wd)
    inner = m0 + int(40 * s)
    maxw = w - 2 * inner
    nl = len(lines)
    sizes = [0.30, 0.17, 0.14][:nl] if nl > 1 else [0.34]
    ys = [0.46, 0.74] if nl > 1 else [0.5]
    if nl > 1 and len(lines[0]) > 14:
        sizes[0] = 0.25
    bbs = []
    for k, ln in enumerate(lines):
        key = hand if k == 0 else hand
        bbs.append(_tex_text(ink, ln, key, w / 2 + R.uniform(-0.02, 0.02) * w, ys[k] * h, maxw * ((0.8 if nl == 1 else 1.0) if k == 0 else 0.7), sizes[k] * h, rng,
                             track=0.0, jitter=0.012, tilt=2.2))
    # swash under the main line
    bx0, by0, bx1, by1 = bbs[0]
    ya = by1 - 0.2 * (by1 - by0) + 6 * s
    xa, xb = bx0 + 0.05 * (bx1 - bx0), bx1 - R.uniform(0.0, 0.2) * (bx1 - bx0)
    amp = R.uniform(2, 5) * s
    n = int(xb - xa)
    for k in range(n):
        t = k / n
        x = xa + k
        y = ya + amp * math.sin(t * math.pi * R.uniform(1.3, 2.1)) + 4 * s * t
        r = (0.4 + 1.9 * math.sin(math.pi * t) ** 0.7) * s
        dr.ellipse([x - r, y - r * 0.8, x + r, y + r * 0.8], fill=235)
    ink_a = np.asarray(ink, np.float32) / 255.0
    # ink run: drips from a few strokes of the main line (soft, tapering, ending in a bead)
    drip = Image.new("L", (w, h), 0)
    dd = ImageDraw.Draw(drip)
    for _ in range(R.randint(1, 3)):
        cx = R.uniform(bx0 + 0.1 * (bx1 - bx0), bx1 - 0.1 * (bx1 - bx0))
        col = ink_a[int(by0):int(by1), int(max(cx - 2, 0)):int(cx + 3)]
        if col.size and col.max() > 0.5:
            ysr = np.where(col.max(axis=1) > 0.5)[0]
            y0 = by0 + ysr.max()
            ln = R.uniform(30, 95) * s
            k = 0.0
            while k < ln:
                t = k / ln
                rr = (1.9 - 1.0 * t) * s
                xo = cx + math.sin(k * 0.13) * 0.5 * s
                dd.ellipse([xo - rr, y0 + k - rr, xo + rr, y0 + k + rr], fill=int(210 - 70 * t))
                k += 0.8 * s
            rb = 3.6 * s
            dd.ellipse([cx - rb, y0 + ln - rb, cx + rb, y0 + ln + rb * 1.3], fill=215)
    ink_a = np.maximum(ink_a, np.asarray(drip.filter(ImageFilter.GaussianBlur(0.9 * s)), np.float32) / 255.0 * 1.1)
    # lifted corner: top-right (corner > 0) or top-left; the flap shows the paper's lighter back, with a shadow past the fold
    sf = 0.21 * w
    t = ((w - xx) if corner > 0 else xx) + yy
    flap = t < sf
    shadow = np.clip(1 - (t - sf) / (0.055 * w), 0, 1) ** 2 * (t >= sf) * 0.45
    ink_a = np.where(flap, 0.0, ink_a)
    img = np.where(flap[..., None], base * 1.13 * (0.88 + 0.22 * np.clip(t / sf, 0, 1))[..., None] * (0.95 + 0.1 * f3[..., None]), img)
    img *= (1 - shadow)[..., None]
    # ink onto paper: soaks into the fibres, bleeds a little
    inkp = np.asarray(Image.fromarray((ink_a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8 * s)), np.float32) / 255.0
    halo = np.asarray(Image.fromarray((ink_a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3.5 * s)), np.float32) / 255.0
    dens = np.clip(inkp * (0.78 + 0.34 * f3), 0, 1)
    icol = np.array([0.17, 0.085, 0.03], np.float32)
    img = img * (1 - 0.22 * halo[..., None]) * 1.0
    img = img * (1 - dens[..., None] * 0.93) + icol * dens[..., None] * 0.93
    img = np.where(flap[..., None], img, img)
    img = np.clip(img, 0, 1)
    Image.fromarray((img * 255 + 0.5).astype(np.uint8), "RGB").save(path, quality=93)


def _tex_gilt_text(dr, text, cx, cy, maxw, maxh, track=0.07, fill=255):
    from PIL import Image
    f, size, w = _tex_fit(text, "serifb", maxw, maxh, track)
    asc, desc = f.getmetrics()
    x = cx - w / 2
    for i, ch in enumerate(text):
        adv = f.getlength(text[:i + 1]) - f.getlength(ch) + track * size * i
        dr.text((x + adv, cy - (asc + desc) / 2 + 0.06 * size), ch, font=f, fill=fill)
    return size


def _tex_spine(path, spec):
    """The spine decal (RGBA, x across the spine, y up the height): gilt fillets between the cords, panels, lozenges, the lettering;
    or brown ink for vellum, or a pasted paper label. Gilt is worn away in places."""
    from PIL import Image, ImageDraw
    T, H, n = spec["T"], spec["H"], spec["cords"]
    iw, ih = int(round(T * _PXM)), int(round(H * _PXM))
    wc, zs = _tex_layout(H, n)
    R = random.Random(spec["seed"] * 7 + 3)
    rng = np.random.default_rng(spec["seed"] * 7 + 3)
    X = lambda x: (x + T / 2) * _PXM
    Y = lambda z: (H - z) * _PXM
    lw = max(2, int(0.0005 * _PXM))
    title, vol, style = spec["title"], spec["vol"], spec["style"]
    f1, f2 = _tex_field(ih, iw, 14, 3, spec["seed"] + 5, 3), _tex_field(ih, iw, 60, 8, spec["seed"] + 6, 2)
    rgb = np.zeros((ih, iw, 3), np.float32)
    al = Image.new("L", (iw, ih), 0)
    dr = ImageDraw.Draw(al)
    if style == "gilt":
        rgb[:] = np.array([0.80, 0.58, 0.20], np.float32)
        for zc in zs:                                         # thin gilt lines flanking every cord
            for sg in (-1, 1):
                for off, wd in ((wc / 2 + 0.0014, lw), (wc / 2 + 0.0027, max(1, lw - 1))):
                    y = Y(zc + sg * off)
                    if 0 < y < ih:
                        dr.line([(X(-0.44 * T) + R.uniform(-1, 1), y), (X(0.44 * T), y + R.uniform(-1, 1))], fill=255, width=wd)
        comps = [(0.0, zs[0])] + list(zip(zs[:-1], zs[1:])) + [(zs[-1], H)]
        tcomp = len(comps) - 2
        vcomp = len(comps) - 4 if n >= 4 else -1
        for ci, (z0, z1) in enumerate(comps):
            m = wc / 2 + 0.0027 + 0.0017
            if ci in (0, len(comps) - 1):                     # head and tail: two plain rolled lines
                zz = (z0 + 0.0042, z0 + 0.0056) if ci == 0 else (z1 - 0.0042, z1 - 0.0056)
                for z in zz:
                    dr.line([(X(-0.44 * T), Y(z)), (X(0.44 * T), Y(z))], fill=255, width=lw)
                continue
            cx, cy = X(0), Y((z0 + z1) / 2)
            if ci == tcomp and spec["label"] and title:
                x0, x1, lz0, lz1 = _tex_label_rect(T, H, n)
                pad = 0.0016
                dr.rectangle([X(x0 + pad), Y(lz1 - pad), X(x1 - pad), Y(lz0 + pad)], outline=255, width=lw)
                nl = len(title)
                hh = (lz1 - lz0 - 2 * pad) * _PXM
                for k, ln in enumerate(title):
                    zc = lz1 - pad - (k + 0.5) * (lz1 - lz0 - 2 * pad) / nl
                    _tex_gilt_text(dr, ln, cx, Y(zc), (x1 - x0 - 2 * pad - 0.0016) * _PXM * 0.70, hh / nl * 0.55, track=0.05)
            elif ci == vcomp and vol:
                dr.rectangle([X(-0.36 * T), Y(z1 - m), X(0.36 * T), Y(z0 + m)], outline=255, width=lw)
                _tex_gilt_text(dr, vol, cx, cy, 0.52 * T * _PXM, (z1 - z0 - 2 * m) * _PXM * 0.4)
            else:                                             # tooled compartment: panel, lozenge, dots
                if z1 - z0 < 2 * m + 0.006:
                    continue
                dr.rectangle([X(-0.36 * T), Y(z1 - m), X(0.36 * T), Y(z0 + m)], outline=255, width=lw)
                hw, hh = 0.20 * T * _PXM, min(0.5 * (z1 - z0 - 2 * m), 0.012) * _PXM * 0.8
                dr.polygon([(cx, cy - hh), (cx + hw, cy), (cx, cy + hh), (cx - hw, cy)], outline=255, width=lw)
                for (ox, oy) in ((0, 0), (0.62 * hw, 0), (-0.62 * hw, 0)):
                    dr.ellipse([cx + ox - 2.5, cy + oy - 2.5, cx + ox + 2.5, cy + oy + 2.5], fill=255)
        a = np.asarray(al, np.float32) / 255.0
        wear = 1.0 - 0.95 * _tex_ss(R.uniform(0.60, 0.70), 0.78, f1) - 0.8 * _tex_ss(0.74, 0.85, f2) * 0.6
        xx = np.arange(iw, dtype=np.float32)[None, :] / iw
        wear -= 0.6 * np.exp(-np.minimum(xx, 1 - xx) / 0.07) * _tex_ss(0.35, 0.7, f2)
        wear -= 0.35 * (rng.random((ih, iw)) > 0.93)
        a *= np.clip(wear, 0, 1)
        rgb *= (0.62 + 0.45 * f2)[..., None]
        al = Image.fromarray((a * 255).astype(np.uint8))
    elif style == "vellum":
        rgb[:] = np.array([0.20, 0.11, 0.05], np.float32)
        layer = Image.new("L", (iw, ih), 0)
        txt = title[0]
        f, size, wt = _tex_fit(txt, "script", H * 0.62 * _PXM, T * _PXM * 0.52)
        asc, desc = f.getmetrics()
        tile = Image.new("L", (int(wt) + 60, asc + desc + 40), 0)
        _tex_text(tile, txt, "script", tile.size[0] / 2, tile.size[1] / 2, wt + 40, size, rng, jitter=0.012, tilt=1.8)
        tile = tile.rotate(-90, expand=True, resample=Image.BICUBIC)
        layer.paste(255, (int(X(0) - tile.size[0] / 2), int(Y(H * 0.56) - tile.size[1] / 2)), tile)
        if vol:
            tl = Image.new("L", (int(T * _PXM * 0.7), 90), 0)
            _tex_text(tl, vol, "script", tl.size[0] / 2, 45, tl.size[0], 60, rng, jitter=0.01, tilt=1.5)
            layer.paste(255, (int(X(0) - tl.size[0] / 2), int(Y(zs[0] * 0.55))), tl)
        a = np.asarray(layer, np.float32) / 255.0
        a *= (0.7 + 0.35 * f2) * (1.0 - 0.7 * _tex_ss(0.7, 0.85, f1))
        al = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    else:                                                     # pasted paper label, hand-inked, torn edges
        x0, x1, lz0, lz1 = _tex_label_rect(T, H, n)
        rgbp = np.array([0.80, 0.72, 0.52], np.float32)
        rgb[:] = rgbp * (0.88 + 0.2 * f1[..., None])
        yy, xx = np.mgrid[0:ih, 0:iw].astype(np.float32)
        dxm = np.minimum(xx - X(x0), X(x1) - xx)
        dym = np.minimum(yy - Y(lz1), Y(lz0) - yy)
        dm = np.minimum(dxm, dym)
        edge = (dm + (f2 - 0.5) * 9.0) > 0
        layer = Image.new("L", (iw, ih), 0)
        d2 = ImageDraw.Draw(layer)
        d2.rectangle([X(x0) + 5, Y(lz1) + 5, X(x1) - 5, Y(lz0) - 5], outline=200, width=2)
        nl = len(title)
        bh = (Y(lz0) - Y(lz1))
        for k, ln in enumerate(title):
            _tex_text(layer, ln, "script", X(0), Y(lz1) + (k + 0.5) * bh / nl, (X(x1) - X(x0)) * 0.8, bh / nl * 0.6, rng, jitter=0.012, tilt=2.0)
        a_ink = np.asarray(layer, np.float32) / 255.0
        rgb = rgb * (1 - a_ink[..., None] * 0.9) + np.array([0.17, 0.085, 0.03], np.float32) * a_ink[..., None] * 0.9
        rgb *= (1 - 0.3 * np.exp(-np.maximum(dm, 0) / 14.0))[..., None]
        al = Image.fromarray((edge * 255).astype(np.uint8))
    out = np.zeros((ih, iw, 4), np.uint8)
    out[..., :3] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    out[..., 3] = np.asarray(al, np.uint8)
    Image.fromarray(out, "RGBA").save(path)


def _tex_image(fname, alpha=False):
    """Load a finished label/spine image from tex/table/ (None when it has not been drawn)."""
    p = os.path.join(TEX_DIR, fname)
    if not os.path.isfile(p):
        return None
    im = bpy.data.images.get(fname)
    if im is None:
        im = bpy.data.images.load(p)
        im.name = fname
        im.colorspace_settings.name = "sRGB"
        if alpha:
            im.alpha_mode = "STRAIGHT"
        try:
            im.pack()
        except Exception:
            pass
    return im


def m_label_img(key):
    """Label paper with its hand-lettered image (brown iron-gall ink, foxing, stains, lifted corner) - or None when missing."""
    name = "MAT_lab2_table_label_" + key
    old = bpy.data.materials.get(name)
    if old is not None:
        return old
    im = _tex_image("label_%s.jpg" % key)
    if im is None:
        return None

    def fn(m):
        g = G(m)
        tx = g.n("ShaderNodeTexImage")
        tx.image = im
        tx.interpolation = "Cubic"
        col, dm = g.dust(tx.outputs["Color"], 0.35)
        g.set("Base Color", col)
        g.set("Roughness", 0.88)
        g.bump(g.math("ADD", g.noise(260.0, 3, 0.6), g.math("MULTIPLY", g.noise(30.0, 3, 0.5), 0.6)), 0.08, 0.0004)
    return _get(name, fn)


def _label_key(name, idx):
    if "Bottle" in name:
        return "bot_%d" % (int(name.split("Bottle")[1][:2]) % 6)
    kind = SPECIMENS[idx % len(SPECIMENS)].__name__[3:]
    return "%s_%d" % (kind, (idx // 5) % 2)


def label(col, name, x, y, z0, R, H, rng, idx):
    """A paper label glued round a jar or bottle: hand-lettered image (see _tex_label), curved to the glass, one corner lifted."""
    key = _label_key(name, idx)
    mat = m_label_img(key)
    w = rng.uniform(0.38, 0.6) * min(TAU * R * 0.5, 0.2)
    h = rng.uniform(0.38, 0.6) * H * 0.55 + 0.03
    cornr = rng.choice((-1, 1))
    w = min(w, 1.5 * R)                                       # never wraps far round a narrow bottle
    if mat is not None:
        im = bpy.data.images.get("label_%s.jpg" % key)
        h = w * im.size[1] / max(im.size[0], 1)                 # the lettering keeps its proportions
        h = min(h, 0.62 * H)
        w = min(w, h * im.size[0] / max(im.size[1], 1))
        cornr = LABEL_TXT[key][1]
    zc = z0 + rng.uniform(0.3, 0.55) * H
    zc = max(zc, z0 + 0.03 + h / 2)
    jit = rng.uniform(-0.4, 0.4)
    a0 = math.atan2(-3.4 - y, -x) + (0.5 * jit if "Bottle" in name else (0.72 if jit >= 0 else -0.72) + 0.3 * jit)   # toward the room; on a jar, off to one side of the specimen
    th = 0.0007
    Rin = R + 0.0003
    cu, cv = 24, 16
    curl = rng.uniform(0.004, 0.012)
    b = B()
    bm = b.bm
    uvl = bm.loops.layers.uv.new("UVMap")

    def P(i, j, top):
        u, v = i / cu, j / cv
        ang = a0 + (u - 0.5) * w / R
        lift = curl * (max(0.0, (v - 0.55) / 0.45) ** 2) * (max(0.0, (u if cornr > 0 else 1 - u) - 0.45) / 0.55) ** 1.5
        rr = Rin + lift + (th if top else 0.0) + 0.0004 * math.sin(u * 7 + idx)
        zz = zc + (v - 0.5) * h
        return Vector((x + rr * math.cos(ang), y + rr * math.sin(ang), zz))
    T = [[bm.verts.new(P(i, j, True)) for j in range(cv + 1)] for i in range(cu + 1)]
    Bt = [[bm.verts.new(P(i, j, False)) for j in range(cv + 1)] for i in range(cu + 1)]
    uvmap = {}
    for i in range(cu + 1):
        for j in range(cv + 1):
            uvmap[T[i][j]] = (i / cu, j / cv)
    for i in range(cu):
        for j in range(cv):
            try:
                f = bm.faces.new((T[i][j], T[i + 1][j], T[i + 1][j + 1], T[i][j + 1]))
                for lp in f.loops:
                    lp[uvl].uv = uvmap[lp.vert]
                bm.faces.new((Bt[i][j], Bt[i][j + 1], Bt[i + 1][j + 1], Bt[i + 1][j]))
            except ValueError:
                pass
    for i in range(cu):
        for (j, rev) in ((0, False), (cv, True)):
            q = (T[i][j], T[i + 1][j], Bt[i + 1][j], Bt[i][j])
            try:
                bm.faces.new(q[::-1] if rev else q)
            except ValueError:
                pass
    for j in range(cv):
        for (i, rev) in ((0, True), (cu, False)):
            q = (T[i][j], T[i][j + 1], Bt[i][j + 1], Bt[i][j])
            try:
                bm.faces.new(q[::-1] if rev else q)
            except ValueError:
                pass
    return b.make(col, name, mat if mat is not None else m_label(idx % 6), sharp=70)


def bottle(col, name, x, y, z0, seed, idx):
    rng = random.Random(seed)
    objs = []
    R = rng.uniform(0.034, 0.05)
    H = rng.uniform(0.17, 0.27)
    kind = rng.choice(["amber", "green", "blue", "clear", "amber"])
    Hs = H * rng.uniform(0.5, 0.58)
    Rneck = rng.uniform(0.0125, 0.0165)
    wall = rng.uniform(0.0032, 0.0045)
    body = rng.choice(["cyl", "round", "tapered"])
    if body == "round":
        pts = [(0, 0), (R * 0.8, 0), (R, Hs * 0.35), (R, Hs * 0.7), (Rneck * 1.5, H * 0.78), (Rneck, H * 0.85), (Rneck, H - 0.012), (Rneck + 0.004, H - 0.008), (Rneck + 0.004, H)]
        rd = [0, 0.012, 0.03, 0.03, 0.04, 0.01, 0.003, 0.003, 0.002]
    elif body == "tapered":
        pts = [(0, 0), (R, 0), (R * 0.9, Hs), (Rneck * 1.3, H * 0.76), (Rneck, H * 0.82), (Rneck, H - 0.012), (Rneck + 0.004, H - 0.008), (Rneck + 0.004, H)]
        rd = [0, 0.008, 0.02, 0.03, 0.01, 0.003, 0.003, 0.002]
    else:
        pts = [(0, 0), (R, 0), (R, Hs), (Rneck * 1.1, H * 0.74), (Rneck, H * 0.8), (Rneck, H - 0.012), (Rneck + 0.004, H - 0.008), (Rneck + 0.004, H)]
        rd = [0, 0.008, 0.02, 0.025, 0.01, 0.003, 0.003, 0.002]
    outer = rnd(pts, rd, 4)
    inner_in = [(Rneck - wall, H), (Rneck - wall, H * 0.82), (R * 0.9 - wall, Hs * 0.9), (R - wall, Hs * 0.5), (R - wall, 0.01), (0, 0.012)]
    inner = rnd(inner_in, [0, 0.003, 0.02, 0.01, 0.006, 0], 3)
    b = B()
    b.lathe(outer + inner, (x, y, z0), 48, phase=rng.random())
    objs.append(b.make(col, name + "_Glass", bottle_glass(kind), sharp=48))
    # liquid
    lvl = rng.uniform(0.3, 0.9) * Hs * 0.9
    fb = B()
    rw = R - wall - 0.0006
    fb.lathe(rnd([(0, 0.0125), (rw, 0.0125), (rw, lvl), (rw - 0.01, lvl - 0.001), (0, lvl - 0.001)], [0, 0.005, 0.003, 0.002, 0], 3), (x, y, z0), 40)
    dark = kind in ("amber", "blue", "green")
    objs.append(fb.make(col, name + "_Liquid", m_fluid("tinct%d" % (idx % 3), [(0.35, 0.1, 0.02), (0.1, 0.18, 0.06), (0.28, 0.05, 0.05)][idx % 3], 10.0), sharp=60))
    # stopper
    sb = B()
    if rng.random() < 0.6:
        sb.lathe(rnd([(0, H - 0.03), (Rneck - wall - 0.001, H - 0.03), (Rneck - wall - 0.001, H - 0.004), (Rneck + 0.006, H), (Rneck + 0.01, H + 0.008),
                      (Rneck + 0.008, H + 0.022), (0.006, H + 0.03), (0, H + 0.032)], [0, 0, 0.002, 0.002, 0.003, 0.006, 0.003, 0], 3), (x, y, z0), 40)
        objs.append(sb.make(col, name + "_Stopper", glass(idx + 1), sharp=48))
    else:
        sb.lathe(rnd([(0, H - 0.03), (Rneck - wall - 0.001, H - 0.03), (Rneck - wall, H - 0.01), (Rneck + 0.004, H), (Rneck + 0.003, H + 0.02), (Rneck - 0.002, H + 0.024), (0, H + 0.024)],
                     [0, 0, 0.002, 0.002, 0.003, 0.003, 0], 3), (x, y, z0), 40)
        objs.append(sb.make(col, name + "_Cork", m_cork(), sharp=48))
    # small label
    if rng.random() < 0.75:
        objs.append(label(col, name + "_Label", x, y, z0 + 0.0, R, Hs * 0.9 * 1.0 + 0.04, rng, idx + 3))
    return objs, R


# ---------------------------------------------------------------------------------------------------------------- antique books
# colour -> (dark, light, rubbed-edge, crack/flake underside, roughness) of the leather
BOOK_LEATHER = {
    "calf": ((0.034, 0.017, 0.008), (0.105, 0.052, 0.022), (0.30, 0.18, 0.095), (0.20, 0.13, 0.075), 0.5),
    "black": ((0.009, 0.009, 0.009), (0.034, 0.031, 0.029), (0.16, 0.14, 0.12), (0.12, 0.10, 0.085), 0.46),
    "oxblood": ((0.045, 0.006, 0.006), (0.125, 0.017, 0.015), (0.30, 0.09, 0.06), (0.19, 0.07, 0.05), 0.48),
    "olive": ((0.017, 0.024, 0.009), (0.058, 0.07, 0.027), (0.21, 0.22, 0.10), (0.15, 0.14, 0.075), 0.52),
    "vellum": ((0.25, 0.18, 0.085), (0.43, 0.34, 0.19), (0.55, 0.45, 0.27), (0.17, 0.11, 0.05), 0.6),
}


def _book_vec(g):
    """Object coordinates shifted by the object's random number, so no two books share a mottle."""
    oi = g.n("ShaderNodeObjectInfo")
    cx = g.n("ShaderNodeCombineXYZ")
    for ax, k in (("X", 37.0), ("Y", 53.0), ("Z", 71.0)):
        g.nt.links.new(g.math("MULTIPLY", oi.outputs["Random"], k), cx.inputs[ax])
    ad = g.n("ShaderNodeVectorMath", operation="ADD")
    _in(ad.inputs[0], g.co())
    _in(ad.inputs[1], cx.outputs[0])
    return ad.outputs[0]


def _book_wear(g):
    """(joint cracks, corner wear, spine mask) painted into the 'Wear' colour attribute when the book was built."""
    at = g.n("ShaderNodeAttribute", attribute_name="Wear", attribute_type="GEOMETRY")
    sp = g.n("ShaderNodeSeparateColor")
    g.nt.links.new(at.outputs["Color"], sp.inputs[0])
    return sp.outputs[0], sp.outputs[1], sp.outputs[2]


def m_book_leather(kind):
    """Mottled calf / black / oxblood / olive leather or vellum: rubbed pale edges and corners, cracked joints, flaking on the
    spine, dust and soot on the tops."""
    ca, cb, rub, under, rough = BOOK_LEATHER[kind]
    vell = kind == "vellum"

    def fn(m):
        g = G(m)
        vec = _book_vec(g)
        mott = g.ramp(g.noise(70.0, 5, 0.6, vec=vec), [(0.3, ca), (0.72, cb)])
        blot = g.ramp1(g.noise(16.0, 3, 0.5, vec=vec), 0.35, 0.78, 0.0, 1.0)
        col = g.mix(g.math("MULTIPLY", blot, 0.4 if not vell else 0.55), mott, tuple(c * 0.45 for c in ca) if not vell else (0.2, 0.15, 0.08))
        spr = g.ramp1(g.vor(300.0, vec=vec), 0.02, 0.16, 1.0, 0.0)           # sprinkled flecks of the calf
        col = g.mix(g.math("MULTIPLY", spr, 0.45 if not vell else 0.12), col, tuple(c * 0.35 for c in ca))
        ed = g.edge(0.0016, 9.0)
        col = g.mix(g.math("MULTIPLY", ed, 0.9, clamp=True), col, rub)
        rj, rc, rs = _book_wear(g)
        # cracked joints: a network of fine cracks that opens where the hinge was bent
        net = g.ramp1(g.vor(480.0, vec=vec, edge=True), 0.0, 0.05, 1.0, 0.0)
        gate = g.ramp1(g.noise(90.0, 3, 0.5, vec=vec), 0.3, 0.6, 0.0, 1.0)
        crack = g.math("MULTIPLY", g.math("MULTIPLY", net, g.ramp1(rj, 0.25, 0.8, 0.0, 1.0)), gate, clamp=True)
        col = g.mix(g.math("MULTIPLY", crack, 0.9, clamp=True), col, under)
        # flaking on the spine and bare board at the corners
        flake = g.math("MULTIPLY", g.ramp1(g.noise(60.0, 5, 0.65, vec=vec), 0.6, 0.7, 0.0, 1.0), rs, clamp=True)
        col = g.mix(g.math("MULTIPLY", flake, 0.85), col, under)
        cwear = g.math("MULTIPLY", rc, g.ramp1(g.noise(230.0, 4, 0.6, vec=vec), 0.3, 0.6, 0.0, 1.0), clamp=True)
        col = g.mix(g.math("MULTIPLY", cwear, 0.9), col, (0.25, 0.21, 0.155))
        # dust and soot lying on the tops, a thin film everywhere
        top = g.up_mask(0.3, 2.0)
        dn = g.ramp1(g.noise(110.0, 4, 0.6, vec=vec), 0.28, 0.72, 0.0, 1.0)
        dm = g.math("MULTIPLY", g.math("MULTIPLY", top, dn), 0.8, clamp=True)
        col = g.mix(g.math("MULTIPLY", dm, 0.72), col, (0.135, 0.12, 0.10))
        film = g.math("MULTIPLY", g.ramp1(g.noise(40.0, 3, 0.5, vec=vec), 0.4, 0.8, 0.0, 1.0), 0.16, clamp=True)
        col = g.mix(film, col, (0.1, 0.092, 0.08))
        g.set("Base Color", col)
        r = g.math("ADD", g.ramp1(g.noise(30.0, 3, 0.5, vec=vec), 0.3, 0.7, rough - 0.14, rough + 0.14), g.math("MULTIPLY", g.math("ADD", flake, crack), 0.3))
        r = g.math("ADD", r, g.math("MULTIPLY", g.math("ADD", dm, cwear), 0.35), clamp=True)
        g.set("Roughness", r)
        g.set("Coat Weight", 0.0 if vell else 0.07)
        g.set("Coat Roughness", 0.35)
        grain = g.math("ADD", g.vor(1500.0 if not vell else 400.0, vec=vec), g.math("MULTIPLY", g.noise(300.0, 3, 0.6, vec=vec), 0.5))
        ht = g.math("SUBTRACT", g.math("ADD", grain, g.math("MULTIPLY", g.noise(45.0 if vell else 8.0, 3, 0.5, vec=vec), 1.4 if vell else 0.0)),
                    g.math("MULTIPLY", g.math("ADD", crack, flake), 1.2))
        g.bump(ht, 0.28, 0.0005)
    return _get("MAT_lab2_table_bookleather_" + kind, fn)


def m_book_pages(tint="plain"):
    """Page block: fine leaf lines, foxing, soot on the head, red-sprinkled edges when `tint` is 'red'; head and tail bands
    (painted into the 'Wear' attribute) in two silks."""
    def fn(m):
        g = G(m)
        vec = _book_vec(g)
        mp = g.n("ShaderNodeMapping")
        _in(mp.inputs["Vector"], vec)
        mp.inputs["Scale"].default_value = (950.0, 2.0, 2.0)
        leaf = g.ramp1(g.noise(1.0, 2, 0.5, 0.0, vec=mp.outputs["Vector"]), 0.3, 0.7, 0.0, 1.0)
        col = g.mix(leaf, (0.42, 0.34, 0.2), (0.64, 0.54, 0.36))
        fox = g.ramp1(g.noise(70.0, 4, 0.6, vec=vec), 0.5, 0.72, 0.0, 1.0)
        col = g.mix(g.math("MULTIPLY", fox, 0.7), col, (0.34, 0.19, 0.08))
        if tint == "red":
            sp = g.ramp1(g.noise(900.0, 2, 0.5, vec=vec), 0.45, 0.62, 0.0, 1.0)
            col = g.mix(g.math("MULTIPLY", sp, 0.8), col, (0.2, 0.035, 0.03))
        rj, rc, rs = _book_wear(g)
        mp2 = g.n("ShaderNodeMapping")
        _in(mp2.inputs["Vector"], vec)
        mp2.inputs["Scale"].default_value = (700.0, 1.0, 1.0)
        stripe = g.ramp1(g.noise(1.0, 1, 0.5, 0.0, vec=mp2.outputs["Vector"]), 0.45, 0.55, 0.0, 1.0)
        silk = g.mix(stripe, (0.5, 0.1, 0.07), (0.72, 0.62, 0.38))
        band = g.ramp1(rj, 0.4, 0.6, 0.0, 1.0)
        col = g.mix(band, col, silk)
        top = g.up_mask(0.3, 2.0)
        dn = g.ramp1(g.noise(160.0, 4, 0.6, vec=vec), 0.25, 0.7, 0.0, 1.0)
        dm = g.math("MULTIPLY", g.math("MULTIPLY", top, dn), 0.95, clamp=True)
        col = g.mix(g.math("MULTIPLY", dm, 0.78), col, (0.07, 0.065, 0.058))             # soot and dust on the head
        edge = g.edge(0.0012, 8.0)
        col = g.mix(g.math("MULTIPLY", edge, 0.35, clamp=True), col, (0.2, 0.15, 0.09))
        g.set("Base Color", col)
        g.set("Roughness", 0.9)
        g.bump(g.math("ADD", leaf, g.noise(500.0, 2, 0.5, vec=vec)), 0.25, 0.0004)
    return _get("MAT_lab2_table_bookpages_" + tint, fn)


def m_book_decal(key, gilt):
    """Spine lettering decal: gilt (worn, metallic) or matte ink/paper, alpha from the image."""
    name = "MAT_lab2_table_bookdecal_" + key
    old = bpy.data.materials.get(name)
    if old is not None:
        return old
    im = _tex_image("spine_%s.png" % key, alpha=True)
    if im is None:
        return None

    def fn(m):
        g = G(m)
        tx = g.n("ShaderNodeTexImage")
        tx.image = im
        tx.interpolation = "Cubic"
        tx.extension = "EXTEND"
        g.set("Base Color", tx.outputs["Color"])
        g.set("Alpha", tx.outputs["Alpha"])
        g.set("Metallic", 0.88 if gilt else 0.0)
        g.set("Roughness", 0.34 if gilt else 0.78)
        if gilt:
            g.bump(tx.outputs["Alpha"], 0.15, 0.0003)
    return _get(name, fn)


def _book_sheet(b, O, I, inc):
    """A thin closed shell between outer grid O and inner grid I (lists of Vectors), only over the cells in `inc`; returns its faces."""
    nu, nz = len(O) - 1, len(O[0]) - 1
    bm = b.bm
    vo = [[bm.verts.new(p) for p in row] for row in O]
    vi = [[bm.verts.new(p) for p in row] for row in I]
    out = []

    def face(*vs):
        try:
            out.append(bm.faces.new(vs))
        except ValueError:
            pass
    for i in range(nu):
        for j in range(nz):
            if not inc[i][j]:
                continue
            face(vo[i][j], vo[i][j + 1], vo[i + 1][j + 1], vo[i + 1][j])
            face(vi[i][j], vi[i + 1][j], vi[i + 1][j + 1], vi[i][j + 1])
            if i == 0 or not inc[i - 1][j]:
                face(vo[i][j], vo[i][j + 1], vi[i][j + 1], vi[i][j])
            if i == nu - 1 or not inc[i + 1][j]:
                face(vo[i + 1][j], vi[i + 1][j], vi[i + 1][j + 1], vo[i + 1][j + 1])
            if j == 0 or not inc[i][j - 1]:
                face(vo[i][j], vi[i][j], vi[i + 1][j], vo[i + 1][j])
            if j == nz - 1 or not inc[i][j + 1]:
                face(vo[i][j + 1], vo[i + 1][j + 1], vi[i + 1][j + 1], vi[i][j + 1])
    return out


def _book_board(sign, a, tb, y0, y1, H, rc0, rc1, rng, hinge_rot=0.0):
    """One leather-covered board: a slab in the y-z plane with rounded worn fore-edge corners, bevelled edges, slightly warped."""
    pts = []
    for (cy, cz, r, sy, sz) in ((y0, 0.0, rc0, 1, 1), (y1, 0.0, 0.0008, -1, 1), (y1, H, 0.0008, -1, -1), (y0, H, rc1, 1, -1)):
        n = 6
        a0 = {(1, 1): PI, (-1, 1): 1.5 * PI, (-1, -1): 0.0, (1, -1): 0.5 * PI}[(sy, sz)]
        for k in range(n + 1):
            t = a0 + (PI / 2) * k / n
            pts.append((cy + sy * r + r * math.cos(t), cz + sz * r + r * math.sin(t)))
    bm = bmesh.new()
    xo, xi = sign * a, sign * (a - tb)
    rb = 0.0008
    prof = [(0.0, rb), (0.29 * rb, 0.29 * rb), (rb, 0.0)]       # rounded edge: depth from the face, inset
    hy, hz, cyc = (y1 - y0) / 2, H / 2, (y0 + y1) / 2
    spec = [(xo - sign * d, ins) for (d, ins) in prof] + [(xi + sign * d, ins) for (d, ins) in reversed(prof)]
    rings = []
    for (x, ins) in spec:
        rings.append([bm.verts.new((x, cyc + (py - cyc) * (1 - ins / hy), hz + (pz - hz) * (1 - ins / hz))) for (py, pz) in pts])
    bm.faces.new(rings[0])
    bm.faces.new(rings[-1][::-1])
    npt = len(pts)
    for r in range(len(rings) - 1):
        for k in range(npt):
            k2 = (k + 1) % npt
            bm.faces.new((rings[r][k], rings[r][k2], rings[r + 1][k2], rings[r + 1][k]))
    ph = rng.uniform(0, 100)
    for v in bm.verts:
        v.co.x += sign * 0.0006 * noise.noise(Vector((v.co.y * 14 + ph, v.co.z * 14, 3.1)))
    if hinge_rot:                                           # a loose cover swung away on its hinge
        hx, hy = sign * a, y1
        M = Matrix.Translation((hx, hy, 0)) @ Matrix.Rotation(hinge_rot, 4, 'Z') @ Matrix.Translation((-hx, -hy, 0))
        bmesh.ops.transform(bm, matrix=M, verts=bm.verts)
    return bm


def make_antique_book(col, name, size, colour="calf", title=None, M=None, seed=0, spec_key=None, style="gilt", label=None, vol=None,
                      cords=5, damage=None, slips=(), edges="plain"):
    """An 18th/early-19th-century leather-bound book, standing in its own frame (x across the thickness, y depth with the spine at +y,
    z up, origin at the middle of the foot) and placed by the matrix M.

    size = (thickness T, depth D, height H) in metres; colour = calf | black | oxblood | olive | vellum; title = lines of the spine title
    (or None for an untitled book); label = colour of the leather title label (None: lettered straight on the spine); style = gilt |
    vellum (brown ink along the spine) | paper (pasted, hand-inked label); vol = volume mark; damage = 'spine' (leather torn away) or
    'board' (front cover hanging loose); slips = [('head' | 'fore', position 0..1)] paper slips sticking out; spec_key = name of the
    spine image tex/table/spine_<key>.png (drawn on the PC by _tex_spine; without it the spine is left unlettered).
    Parts: rounded back with raised cords that are part of the leather and fade into the joints (a groove each side), overhanging boards
    with rounded worn corners, uneven page block with head and tail bands, headcaps, cracked and flaking leather, soot on the head.
    Returns the objects (Leather, Pages, Label, Spine decal)."""
    T, D, H = size
    rng = random.Random(seed * 31 + 5)
    a = T / 2.0
    tb = min(0.0032, T * 0.13)
    bulge = T * 0.30
    ys = D / 2 - bulge                                       # where the spine leaves the boards
    tl = 0.0012                                              # leather thickness on the spine
    sq = 0.0028                                              # squares: how far the boards overhang the pages
    wc, zs = _tex_layout(H, cords)
    ch = min(0.0016, T * 0.045)                              # cord height
    xp = a - tb                                              # half width of the page block
    nu = 40
    nz = max(40, int(H / 0.0011))
    ph = rng.uniform(0, 50)
    hole = None
    if damage == "spine":                                    # the leather has torn away from the head downwards
        hole = (H * rng.uniform(0.50, 0.58), rng.uniform(0.34, 0.42))

    def ss(e0, e1, x):
        t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
        return t * t * (3 - 2 * t)

    def radial(u, z):
        """Radial offset of the spine leather: cords (part of the leather, fading into the joints), joint grooves, headcaps."""
        r = 0.0
        env = ss(0.03, 0.22, u) * ss(0.03, 0.22, 1 - u)
        for zc in zs:
            d = abs(z - zc) / (wc / 2)
            if d < 1.0:
                r += ch * (0.5 + 0.5 * math.cos(PI * d)) ** 0.8 * env
        r -= 0.0011 * (math.exp(-((u - 0.05) / 0.022) ** 2) + math.exp(-((1 - u - 0.05) / 0.022) ** 2))
        for zc in (0.0036, H - 0.0036):
            r += 0.0013 * math.exp(-((z - zc) / 0.0022) ** 2) * ss(0.02, 0.15, u) * ss(0.02, 0.15, 1 - u)
        r += 0.00045 * noise.noise(Vector((u * 9 + ph, z * 55, ph))) + 0.0003 * math.sin(PI * z / H * 2.0 + ph) * env
        return r

    def spine_pt(u, z, off=0.0, base=False):
        phi = PI * (1 - u)
        c, s = math.cos(phi), math.sin(phi)
        nx, ny = c / a, s / bulge
        ln = math.hypot(nx, ny)
        rr = off + (0.0 if base else radial(u, z))
        return Vector((a * c + nx / ln * rr, ys + bulge * s + ny / ln * rr, z))

    def in_hole(u, z):
        if hole is None:
            return False
        zlo, wmax = hole
        if z < zlo:
            return False
        tt = (z - zlo) / (H - zlo)
        w = wmax * tt ** 0.55 * (0.8 + 0.5 * noise.noise(Vector((z * 260, ph, 1.3))))
        return abs(u - 0.5 - 0.04 * math.sin(z * 90)) < w

    us = [i / nu for i in range(nu + 1)]
    zg = [H * j / nz for j in range(nz + 1)]
    inc = [[not in_hole((us[i] + us[i + 1]) / 2, (zg[j] + zg[j + 1]) / 2) for j in range(nz)] for i in range(nu)]

    # ---- leather: two boards and the spine as one thin shell, with 'Wear' masks for the material
    lb = B()
    rc = [rng.uniform(0.0028, 0.0075), rng.uniform(0.0028, 0.0075)]
    bd = []
    for sign in (-1, 1):
        rot = 0.0
        if damage == "board" and sign == -1:
            rot = -0.09
        bd.append(_book_board(sign, a, tb, -D / 2, ys + 0.0012, H, rc[0], rc[1], rng, rot))
    n0 = len(lb.bm.faces)
    for bmx in bd:
        lb.merge(bmx)
    n1 = len(lb.bm.faces)
    O = [[spine_pt(us[i], zg[j], 0.0) for j in range(nz + 1)] for i in range(nu + 1)]
    I = [[spine_pt(us[i], zg[j], -tl, base=True) for j in range(nz + 1)] for i in range(nu + 1)]
    spine_faces = set(_book_sheet(lb, O, I, inc))
    bm = lb.bm
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    wl = bm.loops.layers.color.new("Wear")
    for f in bm.faces:
        sp = f in spine_faces
        for lp in f.loops:
            p = lp.vert.co
            if sp:
                rj = ss(0.55 * a, a, abs(p.x)) ** 1.4
                lp[wl] = (rj, 0.0, 1.0, 1.0)
            else:
                dc = min(math.hypot(p.y + D / 2, p.z), math.hypot(p.y + D / 2, p.z - H))
                rjb = max(0.0, 1 - (ys + 0.0012 - p.y) / 0.016) * 0.6
                lp[wl] = (rjb, math.exp(-(dc / 0.011) ** 2), 0.0, 1.0)
    objs = []
    leather = lb.make(col, name + "_Leather", m_book_leather(colour), sharp=62)
    objs.append(leather)

    # ---- page block: uneven leaves, concave fore-edge, back following the spine, head and tail bands, paper slips
    pb = B()
    pbm = pb.bm
    zl0, zl1 = sq, H - sq
    yf0 = -D / 2 + sq * 1.15
    cav = 0.0032

    def yb(x):
        return ys + (bulge - tl - 0.0003) * math.sqrt(max(0.0, 1 - (x / (a - tl)) ** 2))
    outline = []
    nf = 16
    for k in range(nf + 1):                                  # fore-edge, left to right
        x = -xp + 2 * xp * k / nf
        outline.append((x, yf0 + cav * (1 - (x / xp) ** 2), "f"))
    nb = 18
    for k in range(nb + 1):                                  # back, right to left, hugging the spine
        x = xp - 2 * xp * k / nb
        outline.append((x, yb(x), "b"))
    zring = [zl0, zl0 + 0.0007, zl0 + 0.003] + [zl0 + (zl1 - zl0) * k / 12 for k in range(1, 12)] + [zl1 - 0.003, zl1 - 0.0007, zl1]
    rings = []
    for zi, z in enumerate(zring):
        inset = 0.0006 if zi in (0, len(zring) - 1) else (0.0002 if zi in (1, len(zring) - 2) else 0.0)
        ring = []
        for (x, y, kind) in outline:
            dxn = (-x / xp) * inset * 0.7
            if kind == "f":
                n_ = noise.noise(Vector((x * 170 + ph, z * 33, 2.2))) * 0.00085 + noise.noise(Vector((x * 900, z * 7, ph))) * 0.00035
                yy = y + n_ + inset
            else:
                yy = y - inset
            zz = z
            if zi == len(zring) - 1 or zi == 0:
                zz += noise.noise(Vector((x * 120 + ph, y * 120, 4.4))) * 0.0006
            ring.append(pbm.verts.new((x * (1 - 0.00 if kind == "b" else 1.0) + dxn, yy, zz)))
        rings.append(ring)
    nr = len(outline)
    for zi in range(len(rings) - 1):
        for k in range(nr):
            k2 = (k + 1) % nr
            try:
                pbm.faces.new((rings[zi][k], rings[zi][k2], rings[zi + 1][k2], rings[zi + 1][k]))
            except ValueError:
                pass
    for ring in (rings[0], rings[-1]):
        try:
            pbm.faces.new(ring)
        except ValueError:
            pass
    bandf = []
    for zb in (zl1 + 0.0004, zl0 - 0.0004):                  # head and tail bands
        n_before = len(pbm.faces)
        path = [(x, yb(x) - 0.0013, zb) for x in [-xp + 2 * xp * k / 12 for k in range(13)]]
        pb.tube(path, 0.00095, 8, closed=False)
        bandf += list(pbm.faces)[n_before:]
    sl_faces = []
    for (kind, pos) in slips:                                # paper slips marking places
        n_before = len(pbm.faces)
        sx = -xp * 0.6 + (xp * 1.2) * pos
        wd = rng.uniform(0.006, 0.009)
        ln = rng.uniform(0.02, 0.034)
        tilt = rng.uniform(-0.18, 0.18)
        if kind == "head":
            Ms = Matrix.Translation((sx, yb(sx) - 0.032 - rng.uniform(0, 0.03), zl1)) @ Matrix.Rotation(tilt, 4, 'X')
            pb.box((0, 0, ln / 2 - 0.006), (0.00022, wd, ln), 0.0, M=Ms, seg=1)
        else:
            Ms = Matrix.Translation((sx, yf0 + 0.002, H * rng.uniform(0.3, 0.7))) @ Matrix.Rotation(tilt, 4, 'Z')
            pb.box((0, -ln / 2 + 0.006, 0), (0.00022, ln, wd), 0.0, M=Ms, seg=1)
        sl_faces += list(pbm.faces)[n_before:]
    bmesh.ops.recalc_face_normals(pbm, faces=list(pbm.faces))
    pl = pbm.loops.layers.color.new("Wear")
    bset = set(bandf)
    for f in pbm.faces:
        v = 1.0 if f in bset else 0.0
        for lp in f.loops:
            lp[pl] = (v, 0.0, 0.0, 1.0)
    objs.append(pb.make(col, name + "_Pages", m_book_pages(edges), sharp=60))

    # ---- leather title label, and the lettering decal over the spine
    spec = dict(T=T, D=D, H=H, cords=cords, style=style, title=title, vol=vol, label=label, col=colour, seed=seed)
    lr = _tex_label_rect(T, H, cords) if (label and title) else None
    if lr is not None:
        x0, x1, z0, z1 = lr
        nl_u, nl_z = 14, 10
        Ol, Il, incl = [], [], [[True] * nl_z for _ in range(nl_u)]
        for i in range(nl_u + 1):
            xr = x0 + (x1 - x0) * i / nl_u
            u = 1 - math.acos(max(-1.0, min(1.0, xr / a))) / PI
            Ol.append([spine_pt(u, z0 + (z1 - z0) * j / nl_z, 0.00055) for j in range(nl_z + 1)])
            Il.append([spine_pt(u, z0 + (z1 - z0) * j / nl_z, -0.0001) for j in range(nl_z + 1)])
        eb = B()
        _book_sheet(eb, Ol, Il, incl)
        bmesh.ops.recalc_face_normals(eb.bm, faces=list(eb.bm.faces))
        lo = eb.make(col, name + "_Label", m_book_leather(label), sharp=70)
        if lo:
            objs.append(lo)
    if spec_key:
        fname = "spine_%s.png" % spec_key
        if not os.path.isfile(os.path.join(TEX_DIR, fname)):
            try:
                os.makedirs(TEX_DIR, exist_ok=True)
                _tex_spine(os.path.join(TEX_DIR, fname), spec)
            except Exception:
                pass
        dm = m_book_decal(spec_key, style == "gilt")
        if dm is not None:
            db = B()
            dbm = db.bm
            uvl = dbm.loops.layers.uv.new("UVMap")
            nd_u = 48

            def doff(x, z):
                if lr is None:
                    return 0.00035
                return 0.00035 + 0.00065 * ss(0.0, 1.0, 1.0 - max(max(lr[0] - x, x - lr[1]), max(lr[2] - z, z - lr[3])) / 0.0016)
            DO = [[None] * (nz + 1) for _ in range(nd_u + 1)]
            for i in range(nd_u + 1):
                u = i / nd_u
                xx = a * math.cos(PI * (1 - u))
                for j in range(nz + 1):
                    DO[i][j] = dbm.verts.new(spine_pt(u, zg[j], doff(xx, zg[j])))
            for i in range(nd_u):
                for j in range(nz):
                    if not inc[min(int((i + 0.5) / nd_u * nu), nu - 1)][j]:
                        continue
                    try:
                        f = dbm.faces.new((DO[i][j], DO[i][j + 1], DO[i + 1][j + 1], DO[i + 1][j]))
                    except ValueError:
                        continue
                    for lp in f.loops:
                        vx = lp.vert.co.x
                        lp[uvl].uv = (1.0 - (vx + a) / T, lp.vert.co.z / H)   # seen from +y the spine runs right to left in x
            bmesh.ops.recalc_face_normals(dbm, faces=list(dbm.faces))
            do = db.make(col, name + "_Spine", dm, sharp=80)
            if do:
                objs.append(do)
    for o in objs:
        if M is not None:
            o.matrix_world = M
    return objs


def book(b, x0, y0, z0, T, Hb, D, rng, lean=0.0, spine_to=(0, 1, 0)):
    """Kept for old callers: a single antique book at (x0, y0, z0)."""
    return make_antique_book(b, "LAB2_Table_Book", (T, D, Hb), "calf", None, Matrix.Translation((x0 + T / 2, y0, z0)), 1)


def build_books(col, x_start, y_c, z0, n, rng, lean_group=3, right_wall=None):
    """The row of antique books on the shelf, from x_start rightwards: standing books of every size and colour, two leaning against
    them, and a stack of two lying flat across the tallest two with a broken spine on top. Returns (objects, end x)."""
    for _ in range(n):                                       # keep the shared random stream exactly as before
        rng.uniform(0.026, 0.05)
        rng.uniform(0.22, 0.3)
        rng.uniform(0.15, 0.19)
        rng.randrange(4)
    objs = []
    ysp = y_c + 0.078                                        # the line the spines stand on
    jit = random.Random(5)
    x = x_start
    standing = ["b1", "b2", "b3", "b4", "b5", "b6", "b7"]
    xs = {}
    for k in standing:
        sp = BOOKS_SPEC[k]
        T, D, H = sp["T"], sp["D"], sp["H"]
        yc = ysp - D / 2 + jit.uniform(-0.004, 0.003)
        sl = {"b3": [("head", 0.4)], "b6": [("head", 0.65), ("fore", 0.5)], "b5": [("fore", 0.3)]}.get(k, [])
        objs += make_antique_book(col, "LAB2_Table_Book_" + k, (T, D, H), sp["col"], sp["title"], Matrix.Translation((x + T / 2, yc, z0)), sp["seed"],
                                  k, sp["style"], sp["label"], sp["vol"], sp["cords"], "board" if k == "b1" else None, sl,
                                  "red" if k in ("b2", "b6") else "plain")
        xs[k] = (x, x + T)
        x += T + 0.0007
    # two lean to the left against the last standing book, each resting on the shelf at its lower corner and on its neighbour
    last = BOOKS_SPEC["b7"]
    prev_right, prev_H = x - 0.0007, last["H"]
    for k, lean in (("b8", 0.12), ("b9", 0.12)):
        sp = BOOKS_SPEC[k]
        T, D, H = sp["T"], sp["D"], sp["H"]
        if k == "b8":
            px = prev_right + prev_H * math.tan(lean) + 0.0004
        else:
            px = prev_right + BOOKS_SPEC["b8"]["T"] / math.cos(lean) + 0.0006
        yc = ysp - D / 2 + jit.uniform(-0.003, 0.003)
        Mx = Matrix.Translation((px, yc, z0)) @ Matrix.Rotation(-lean, 4, 'Y') @ Matrix.Translation((T / 2, 0, 0))
        objs += make_antique_book(col, "LAB2_Table_Book_" + k, (T, D, H), sp["col"], sp["title"], Mx, sp["seed"], k, sp["style"], sp["label"], sp["vol"],
                                  sp["cords"], None, [("head", 0.5)] if k == "b9" else [], "plain")
        if k == "b8":
            prev_right = px
        x_end = px + T * math.cos(lean)
    # the flat stack bridges the two tallest standing books (b3 and b6 are the same height)
    base = z0 + BOOKS_SPEC["b3"]["H"]
    f1, f2 = BOOKS_SPEC["f1"], BOOKS_SPEC["f2"]
    cx1 = x_start + f1["H"] / 2 - 0.006
    yc1 = ysp - f1["D"] / 2 - 0.002
    M1 = Matrix.Translation((cx1, yc1, base + f1["T"] / 2 + 0.0002)) @ Matrix.Rotation(PI / 2, 4, 'Y') @ Matrix.Translation((0, 0, -f1["H"] / 2))
    objs += make_antique_book(col, "LAB2_Table_Book_f1", (f1["T"], f1["D"], f1["H"]), f1["col"], f1["title"], M1, f1["seed"], "f1", f1["style"], f1["label"],
                              f1["vol"], f1["cords"], None, [], "red")
    cx2 = cx1 + 0.012
    yc2 = ysp - f2["D"] / 2 - 0.012
    M2 = (Matrix.Translation((cx2, yc2, base + f1["T"] + f2["T"] / 2 + 0.0006)) @ Matrix.Rotation(math.radians(5.0), 4, 'Z')
          @ Matrix.Rotation(PI / 2, 4, 'Y') @ Matrix.Translation((0, 0, -f2["H"] / 2)))
    objs += make_antique_book(col, "LAB2_Table_Book_f2", (f2["T"], f2["D"], f2["H"]), f2["col"], f2["title"], M2, f2["seed"], "f2", f2["style"], f2["label"],
                              f2["vol"], f2["cords"], "spine", [("head", 0.5)], "plain")
    return objs, x_end


def m_pages():
    def fn(m):
        g = G(m)
        stripes = g.ramp1(g.noise(1.0, 2, 0.5, 0.0, vec=g.scaled((1.0, 1.0, 900.0))), 0.3, 0.7, 0.0, 1.0)
        col = g.mix(stripes, (0.55, 0.47, 0.3), (0.72, 0.64, 0.44))
        col, dm = g.dust(col, 0.9, 30.0)
        g.set("Base Color", col)
        g.set("Roughness", 0.9)
    return _get("MAT_lab2_table_pages", fn)


def m_gilt():
    return metal_mat("MAT_lab2_table_gilt", (0.35, 0.25, 0.08), (0.6, 0.45, 0.17), 0.4, patch=((0.06, 0.04, 0.02), (0.15, 0.1, 0.05)), patch_amt=0.6, scale=20.0)


def build_shelves(col, S):
    rng = random.Random(77)
    SH = S.SHELVES
    tops = [S.FLOOR + 0.35 + i * (2.9 - 0.35 - 0.08) / 4 for i in range(5)]
    YC = -5.985     # middle of the 0.30 m deep bay (wall face at the bay's back)
    plan = [
        # shelf 0: big jars
        [("j", 0.115, 0.43), ("j", 0.1, 0.38), ("b",), ("j", 0.118, 0.45), ("j", 0.085, 0.34), ("j", 0.105, 0.4), ("j", 0.09, 0.3)],
        [("j", 0.08, 0.34), ("j", 0.07, 0.3), ("b",), ("j", 0.085, 0.36), ("j", 0.075, 0.28), ("j", 0.08, 0.33), ("b",), ("j", 0.07, 0.32), ("j", 0.082, 0.37), ("j", 0.065, 0.26)],
        [("bk", 9), ("j", 0.066, 0.26), ("b",), ("j", 0.072, 0.3), ("j", 0.06, 0.22), ("b",), ("j", 0.07, 0.28), ("b",), ("j", 0.065, 0.31), ("j", 0.062, 0.24)],
        [("j", 0.07, 0.3), ("j", 0.063, 0.25), ("j", 0.075, 0.34), ("j", 0.06, 0.24), ("b",), ("j", 0.068, 0.3), ("j", 0.072, 0.27), ("j", 0.058, 0.2), ("b",), ("j", 0.065, 0.28),
         ("j", 0.07, 0.3)],
        [("j", 0.058, 0.26), ("b",), ("j", 0.06, 0.3), ("j", 0.052, 0.2), ("j", 0.056, 0.24), ("b",), ("j", 0.058, 0.28), ("j", 0.05, 0.21), ("b",), ("j", 0.055, 0.25), ("j", 0.06, 0.3),
         ("j", 0.05, 0.2), ("b",)],
    ]
    jn = 0
    bn = 0
    objs = []
    for si, row in enumerate(plan):
        z0 = tops[si] + 0.0
        # widths
        ws = []
        for it in row:
            if it[0] == "j":
                ws.append(2 * it[1])
            elif it[0] == "b":
                ws.append(0.1)
            else:
                ws.append(0.0)
        # books are measured when built; budget 0.36 for them
        tot = sum(ws) + (0.36 if any(i[0] == "bk" for i in row) else 0)
        avail = 1.9
        gap = max(0.004, (avail - tot) / max(len(row) + 1, 1))
        gap = min(gap, 0.05)
        x = -0.95 + max(0.0, (avail - tot - gap * (len(row) - 1)) / 2)
        for it in row:
            if it[0] == "j":
                R, H = it[1], it[2]
                R *= rng.uniform(0.95, 1.05)
                H *= rng.uniform(0.93, 1.05)
                jn += 1
                jy = YC + rng.uniform(-0.012, 0.012)
                jar(col, "LAB2_Table_Jar%02d" % jn, x + R, jy, z0, R, H, 1000 + jn, jn)
                x += 2 * R + gap
            elif it[0] == "b":
                bn += 1
                bo, R = bottle(col, "LAB2_Table_Bottle%02d" % bn, x + 0.045, YC + rng.uniform(-0.02, 0.02), z0, 3000 + bn, bn)
                x += 0.09 + gap
            else:
                bo, xe = build_books(col, x, YC, z0, it[1], rng, 3)
                x = xe + gap
    return tops


# ---------------------------------------------------------------------------------------------------------------- loose things


def build_loose(col, S):
    rng = random.Random(41)
    Zp = S.TABLE["top"]
    iron = m_iron()
    # ---- stool with basin
    sx, sy = -0.55, -1.42
    b = B()
    zf = S.FLOOR
    sh = 0.56
    b.lathe(rnd([(0, sh - 0.045), (0.16, sh - 0.045), (0.17, sh - 0.035), (0.17, sh - 0.01), (0.158, sh), (0, sh)], [0, 0.004, 0.004, 0.004, 0.004, 0], 3), (sx, sy, zf), 64)
    b.make(col, "LAB2_Table_StoolSeat", m_stool(), sharp=45)
    for k in range(3):
        a = TAU * k / 3 + 0.5
        base = (sx + 0.17 * math.cos(a) * 1.2, sy + 0.17 * math.sin(a) * 1.2, zf)
        top = Vector((sx + 0.11 * math.cos(a), sy + 0.11 * math.sin(a), zf + sh - 0.045))
        ax = top - Vector(base)
        lb = B()
        prof = rnd([(0, 0), (0.022, 0), (0.022, 0.03), (0.018, 0.06), (0.017, 0.3), (0.02, 0.42), (0.026, 0.5), (0.03, ax.length), (0, ax.length)], [0, 0, 0.004, 0.02, 0.05, 0.05, 0.03, 0.004, 0], 3)
        lb.lathe(prof, base, 32, M=rot_to(ax))
        lb.make(col, "LAB2_Table_StoolLeg%d" % k, m_stool(), sharp=45)
    # ring stretcher
    rb = B()
    pts = [(sx + 0.145 * math.cos(TAU * k / 48), sy + 0.145 * math.sin(TAU * k / 48), zf + 0.22) for k in range(48)]
    rb.tube(pts, 0.011, 12, closed=True, up=(0, 0, 1))
    rb.make(col, "LAB2_Table_StoolRing", m_stool(), sharp=45)
    # enamel basin
    zb = zf + sh
    b = B()
    R, d = 0.19, 0.075
    prof = rnd([(0, zb + 0.004), (0.1, zb + 0.004), (R * 0.9, zb + 0.03), (R, zb + d), (R + 0.006, zb + d + 0.004), (R + 0.003, zb + d + 0.008), (R - 0.004, zb + d + 0.004),
                (R * 0.9 - 0.003, zb + 0.03 + 0.0), (0.1, zb + 0.007), (0, zb + 0.007)], [0, 0.02, 0.03, 0.01, 0.003, 0.003, 0.003, 0.03, 0.02, 0], 4)
    b.lathe(prof, (sx, sy, 0), 72)
    b.lathe(rnd([(0.06, zb + 0.004), (0.12, zb + 0.004), (0.12, zb), (0.06, zb)], [0, 0, 0, 0], 2), (sx, sy, 0), 48)
    wl = zb + 0.044
    b.make(col, "LAB2_Table_Basin", m_basin_enamel(sx, sy, wl), sharp=45)
    # dark bloodied water: nearly opaque at the centre, thinner and clearer toward the rim, wet surface with a raised meniscus
    wb = B()
    rw = R * 0.9 + (wl - zb - 0.03) * (R - R * 0.9) / (d - 0.03) - 0.006
    wb.lathe(rnd([(0, zb + 0.008), (0.1, zb + 0.008), (rw - 0.002, zb + 0.032), (rw, wl + 0.0035), (rw - 0.004, wl + 0.0010), (rw - 0.012, wl - 0.0003), (0, wl - 0.001)],
                 [0, 0.02, 0.01, 0.004, 0.003, 0.003, 0], 3), (sx, sy, 0), 72)
    wb.make(col, "LAB2_Table_BasinWater", m_basin_water(sx, sy, wl - 0.02, rw), sharp=60)
    sb = B()
    for k in range(9):
        a = rng.uniform(0, TAU)
        r = rng.uniform(0.0, 0.1)
        sb.sphere((sx + r * math.cos(a), sy + r * math.sin(a), zb + 0.011), rng.uniform(0.008, 0.02), 12, (1, 1, 0.32))
    sb.make(col, "LAB2_Table_BasinSediment", m_flesh("sediment", (0.08, 0.015, 0.012), (0.2, 0.05, 0.035), 0.1, 30.0, 0.5, 0.7), sharp=60)
    # a stained rag: one end sunk in the water, lifted over the rim and hanging down the outside
    lrg = random.Random(88)
    th0 = math.radians(150)

    def rho_in(z):
        return 0.168 + (z - zb - 0.03) * 0.367

    def rho_out(z):
        return 0.171 + (z - zb - 0.03) * 0.422
    key = [(0.050, wl - 0.0110), (0.100, wl - 0.0090), (0.140, wl - 0.0060)]
    key += [(rho_in(zz) - 0.0030, zz) for zz in (wl + 0.004, wl + 0.013, wl + 0.023, wl + 0.032)]
    key += [(0.1885, zb + 0.0845), (0.1945, zb + 0.0868), (0.2010, zb + 0.0840)]
    key += [(rho_out(zz) + 0.0085, zz) for zz in (zb + 0.070, zb + 0.055, zb + 0.040, zb + 0.028)]
    pth = [(p.x, p.y) for p in smooth_path([(r_, z_, 0.0) for (r_, z_) in key], 4)]
    rb_ = B()
    rbm = rb_.bm
    nu = 16
    rows = []
    for i, (r_, z_) in enumerate(pth):
        i0, i1 = max(i - 1, 0), min(i + 1, len(pth) - 1)
        tr_, tz_ = pth[i1][0] - pth[i0][0], pth[i1][1] - pth[i0][1]
        nl = math.hypot(tr_, tz_) or 1.0
        n_r, n_z = -tz_ / nl, tr_ / nl
        s_ = i / (len(pth) - 1)
        Wd = 0.088 * (1.0 - 0.18 * s_)
        row = []
        for j in range(nu + 1):
            u = j / nu * 2.0 - 1.0
            rf = 0.0035 * math.sin(u * 8.0 + i * 0.33 + 2.0 * noise.noise(Vector((u * 1.5, i * 0.08, 3.0)))) * (0.3 + 0.7 * s_)
            rf += 0.0040 * math.sin(i * 0.55 + u * 2.3) * (1.0 - s_) + 0.0030 * noise.noise(Vector((u * 2.0, i * 0.15, 9.0)))
            rho = r_ + rf * n_r
            zz = z_ + rf * n_z
            if s_ > 0.9:
                zz += 0.004 * noise.noise(Vector((u * 3.0, 7.0, 1.0))) * (s_ - 0.9) / 0.1
            if i < 7:
                zz -= 0.006 * (7 - i) / 7.0 * max(0.0, noise.noise(Vector((u * 2.5, 4.0, i * 0.3))) + 0.3)      # frayed end
            ph_ = th0 + (u * Wd * 0.5) / max(rho, 0.05)
            row.append(rbm.verts.new((sx + rho * math.cos(ph_), sy + rho * math.sin(ph_), zz)))
        rows.append(row)
    for i in range(len(rows) - 1):
        for j in range(nu):
            try:
                rbm.faces.new((rows[i][j], rows[i][j + 1], rows[i + 1][j + 1], rows[i + 1][j]))
            except ValueError:
                pass
    try:
        bmesh.ops.recalc_face_normals(rbm, faces=rbm.faces[:])
        bmesh.ops.solidify(rbm, geom=list(rbm.faces), thickness=0.0012)
    except Exception:
        traceback.print_exc()
    rb_.make(col, "LAB2_Table_BasinRag", m_rag(wl), sharp=70)
    # a cloth over the basin rim
    # ---- bucket of staves
    bx, by = -0.12, -1.74
    bsb = B()
    ns = 24
    rb0, rb1, hb = 0.135, 0.165, 0.27
    gapa = 0.006
    for k in range(ns):
        a0 = TAU * k / ns + gapa / rb1 * 0.5
        a1 = TAU * (k + 1) / ns - gapa / rb1 * 0.5
        bm2 = bmesh.new()
        th = 0.012

        def pv(a, z, inner):
            r = rb0 + (rb1 - rb0) * z / hb - (th if inner else 0)
            return bm2.verts.new((r * math.cos(a), r * math.sin(a), z))
        v = [pv(a0, 0.008, False), pv(a1, 0.008, False), pv(a1, 0.008, True), pv(a0, 0.008, True), pv(a0, hb, False), pv(a1, hb, False), pv(a1, hb, True), pv(a0, hb, True)]
        for q in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
            try:
                bm2.faces.new([v[i] for i in q][::-1])
            except ValueError:
                pass
        bmesh.ops.recalc_face_normals(bm2, faces=bm2.faces)
        bmesh.ops.bevel(bm2, geom=list(bm2.edges), offset=0.0012, segments=1, affect='EDGES')
        bsb.merge(bm2, Matrix.Translation((bx, by, zf)) @ Matrix.Rotation(rng.uniform(-0.01, 0.01), 4, 'Z') @ Matrix.Translation((0, 0, rng.uniform(0, 0.004))))
    bsb.lathe(rnd([(0, 0.0), (rb0 - 0.004, 0.0), (rb0 - 0.004, 0.012), (0, 0.012)], [0, 0, 0, 0]), (bx, by, zf), 48)
    bsb.make(col, "LAB2_Table_BucketStaves", m_oak("bucket", (0.1, 0.06, 0.03), (0.2, 0.12, 0.06), 1.0, stretch=(60.0, 60.0, 1.5)), sharp=40, smooth=False)
    hb_ = B()
    for zz, rr_ in ((0.03, 0.0), (0.12, 0.0), (0.24, 0.0)):
        r = rb0 + (rb1 - rb0) * zz / hb
        hb_.lathe(rnd([(r - 0.004, zz - 0.012), (r + 0.004, zz - 0.012), (r + 0.004, zz + 0.012), (r - 0.004, zz + 0.012)], [0, 0.002, 0.002, 0], 2), (bx, by, zf), 72)
    # bail
    bail = [(bx + rb1 * math.cos(a) * 1.02 if False else bx - rb1 * 1.0 * math.cos(a), by + 0.0, zf + hb + 0.08 * math.sin(a) * 0 + (rb1 * 1.1) * math.sin(a)) for a in np.linspace(0, PI, 30)]
    hb_.tube(bail, 0.0045, 8)
    for sgn in (-1, 1):
        hb_.box((bx + sgn * rb1 * 1.0, by, zf + hb - 0.02), (0.012, 0.03, 0.05), 0.003)
    hb_.make(col, "LAB2_Table_BucketIron", iron, sharp=45)
    # dirty water in the bucket
    wb = B()
    wb.lathe(rnd([(0, zf + 0.012), (0.146, zf + 0.012), (0.152, zf + 0.215), (0.144, zf + 0.216), (0, zf + 0.215)], [0, 0, 0, 0.003, 0], 3), (bx, by, 0), 56)
    wb.make(col, "LAB2_Table_BucketWater", m_fluid("grey", (0.3, 0.28, 0.2), 14.0), sharp=60)
    # ---- instrument tray and instruments on the pallet
    build_tray(col, S, rng)


def blade_poly(L, w, kind):
    pts = []
    n = 14
    if kind == "scalpel":
        for k in range(n + 1):
            u = k / n
            pts.append((u * L, w * 0.5 * (1 - u ** 3) * (1 - 0.0) if u < 0.9 else w * 0.5 * (1 - (u - 0.9) * 10) * (0.1)))
    return pts


def build_tray(col, S, rng):
    Zp = S.TABLE["top"]
    steel = mats.steel()
    tx, ty = -0.87, 0.395
    b = B()
    # tinned tray: base, rolled walls
    b.box((tx, ty, Zp + 0.002), (0.40, 0.15, 0.004), 0.0012, seg=1)
    for sy in (-1, 1):
        b.box((tx, ty + sy * 0.0725, Zp + 0.0155), (0.40, 0.005, 0.023), 0.0014, seg=1)
        b.tube([(tx - 0.2, ty + sy * 0.075, Zp + 0.028), (tx + 0.2, ty + sy * 0.075, Zp + 0.028)], 0.0028, 8)
    for sx in (-1, 1):
        b.box((tx + sx * 0.1975, ty, Zp + 0.0155), (0.005, 0.15, 0.023), 0.0014, seg=1)
        b.tube([(tx + sx * 0.2, ty - 0.075, Zp + 0.028), (tx + sx * 0.2, ty + 0.075, Zp + 0.028)], 0.0028, 8)
    b.make(col, "LAB2_Table_Tray", m_plain("tin", (0.28, 0.28, 0.27), 0.35) if False else metal_mat("MAT_lab2_table_tin", (0.28, 0.28, 0.27), (0.45, 0.45, 0.42), 0.35,
                                                                                                     patch=((0.14, 0.1, 0.06), (0.25, 0.16, 0.08)), patch_amt=0.4, patch_scale=3.0, scale=8.0), sharp=50)
    zt = Zp + 0.004
    # cloth lining pad
    # bone saw: handle, back spine and toothed blade
    sb = B()
    sx0, sy0 = tx - 0.14, ty + 0.05
    sb.tube([(sx0, sy0, zt + 0.006), (sx0 + 0.22, sy0, zt + 0.006)], 0.0012, 6) if False else None
    blade = [(0, -0.009), (0.2, -0.0075), (0.205, 0.0), (0.2, 0.0075), (0, 0.009)]
    pts2 = [(0.0, -0.008), (0.19, -0.006), (0.2, 0.0), (0.19, 0.006), (0.0, 0.008)]
    sb.prism([(0.0, 0.0), (0.0, -0.006), (0.195, -0.0045), (0.2, 0.0), (0.195, 0.0045), (0.0, 0.006)], 0.0009, M=Matrix.Translation((sx0 + 0.07, sy0, zt + 0.0006)))
    # teeth
    for k in range(44):
        x = sx0 + 0.075 + k * 0.0043
        sb.prism([(x, 0.0046 - 0.0003 * k / 44), (x + 0.0038, 0.0046 - 0.0003 * k / 44), (x + 0.0038, 0.0072), ], 0.0009, M=Matrix.Translation((0, sy0 - 0.0046 + 0.0, zt + 0.0006 + 0.0)))
    sb.make(col, "LAB2_Table_SawBlade", steel, sharp=50)
    hbd = B()
    hbd.lathe(rnd([(0, 0), (0.012, 0), (0.015, 0.03), (0.012, 0.075), (0.016, 0.1), (0.0, 0.1)], [0, 0, 0.01, 0.015, 0.006, 0], 3), (sx0 + 0.07, sy0, zt + 0.015), 28, M=rot_to((-1, 0, 0)) @ Matrix.Rotation(0.0, 4, 'Z'),
              scale=(1.0, 0.75, 1.0))
    hbd.make(col, "LAB2_Table_SawHandle", m_oak("sawhandle", (0.12, 0.07, 0.035), (0.25, 0.15, 0.07), 0.7, stretch=(1, 50, 50)), sharp=45)
    # scalpels
    sb = B()
    hb2 = B()
    for k in range(3):
        y = ty - 0.045 + k * 0.014
        x0 = tx - 0.02 + rng.uniform(-0.01, 0.02)
        ang = rng.uniform(-0.12, 0.12)
        M = Matrix.Translation((x0, y, zt + 0.004)) @ Matrix.Rotation(ang, 4, 'Z')
        hb2.box((0.045, 0, 0.0), (0.09, 0.007, 0.0045), 0.0012, M=M, seg=1)
        for j in range(8):
            hb2.box((0.012 + 0.0095 * j, 0, 0.0027), (0.0013, 0.0075, 0.0007), 0.0002, M=M, seg=1)
        sb.prism([(0.088, 0.0015), (0.088, -0.0015), (0.13, -0.0022 + 0.003 * k * 0), (0.15, -0.002), (0.158 + 0.002 * k, 0.0), (0.14, 0.002 + 0.0007 * k), (0.12, 0.0023)], 0.0007,
                 M=M @ Matrix.Translation((0, 0, 0.0)))
    sb.make(col, "LAB2_Table_Scalpels", steel, sharp=50)
    hb2.make(col, "LAB2_Table_ScalpelHandles", steel, sharp=50)
    # forceps: two bars sprung apart with serrated tips
    fb = B()
    for k in range(2):
        y = ty + 0.01 + k * 0.03
        x0 = tx - 0.04 - 0.03 * k
        sp = 0.006 + 0.003 * k
        for sg in (-1, 1):
            pts = [(x0 + 0.0, y + sg * 0.002, zt + 0.004), (x0 + 0.05, y + sg * 0.004, zt + 0.005), (x0 + 0.1, y + sg * sp, zt + 0.0055), (x0 + 0.14, y + sg * sp * 0.4, zt + 0.0045)]
            fb.tube(smooth_path(pts, 4), 0.0022, 8)
        fb.sphere((x0, y, zt + 0.004), 0.0035, 10)
    fb.make(col, "LAB2_Table_Forceps", steel, sharp=60)
    # curved needles with thread
    nb = B()
    for k in range(4):
        cx, cy = tx + 0.08 + 0.018 * k, ty - 0.05 + 0.025 * (k % 2) + 0.015 * k
        r0 = 0.014 + 0.002 * k
        pts = [(cx + r0 * math.cos(a), cy + r0 * math.sin(a), zt + 0.001) for a in np.linspace(0.3, 3.4, 18)]
        nb.tube(pts, [0.0009] * 15 + [0.0006, 0.0003, 0.0001], 6)
    nb.make(col, "LAB2_Table_Needles", steel, sharp=60)
    # scissors
    cb = B()
    cx, cy = tx + 0.0, ty - 0.01
    for sg in (-1, 1):
        cb.prism([(0.0, 0.0), (0.075, sg * 0.0004), (0.077, sg * 0.0045), (0.0, sg * 0.0055)], 0.0014, M=Matrix.Translation((cx - 0.01, cy + 0.0, zt + 0.0035 + 0.0013 * (sg > 0))))
        ring_link(cb, (cx - 0.03, cy + sg * 0.015, zt + 0.0035 + 0.003), 0.0105, 0.0017, (0, 0, 1), 10, 24)
        cb.tube([(cx - 0.012, cy + sg * 0.0, zt + 0.004), (cx - 0.03, cy + sg * 0.009, zt + 0.004)], 0.0018, 8)
    cb.make(col, "LAB2_Table_Scissors", steel, sharp=60)
    # stained cloth under the instruments, a few blood-brown stains on the pallet near the tray (relief only)


# ---------------------------------------------------------------------------------------------------------------- assemble


def _safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception:
        traceback.print_exc()
        return None


def build(col, spec):
    bpy.context.view_layer.update()
    res = _safe(build_table, col, spec)
    rings = res[0] if res else [(sx * 1.19, sy * 0.53, 1.45) for sx in (-1, 1) for sy in (-1, 1)]
    _safe(build_hoist, col, spec, rings)
    tops = _safe(build_shelves, col, spec)
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "table_gaps.txt"), "w") as fh:
            fh.write("\n".join(JARLOG))
    except Exception:
        pass
    _safe(build_loose, col, spec)
    # a tallow candle on the shelving so the jars are seen by their own light
    try:
        tz = spec.FLOOR + 0.35 + 2 * (2.9 - 0.35 - 0.08) / 4
        objs, li = metal.candle(col, "LAB2_Table_ShelfCandle", (0.93, -5.9, tz), 0.1, stick=0.12, seed=3, watts=7.0)
        LIGHTS.clear()
        LIGHTS.extend(li)
    except Exception:
        traceback.print_exc()


def _polar(a, r, z):
    return (r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), z)


TEST_VIEWS = [
    ((-5.3, 0.35, 1.7), (1.2, -0.2, 2.6), 16),                       # wide, Door camera
    ((-2.6, -2.9, 1.5), (0.4, 0.3, 1.6), 24),                        # medium, Table camera
    ((-0.35, -1.25, 1.25), (-0.35, -0.5, 0.97), 40),                 # strap and buckle
    ((0.55, -0.85, 1.7), (0.95, 0.0, 1.32), 40),                     # head electrode
    ((0.0, -4.4, 1.6), (0.0, -6.0, 1.5), 28),                        # shelf of jars
    ((0.7, -5.2, 1.15), (0.2, -6.0, 1.0), 45),                       # close shelf
    (_polar(60, 4.85, 7.15), (0.0, -0.4, 16.9), 22),                 # windlass seen from the gallery
    ((-1.6, -2.4, 6.9), (0.2, 0.3, 12.6), 18),                       # chains through the hatch
    ((-1.55, -0.2, 1.5), (-0.5, -1.45, 0.6), 35),                    # stool, basin, bucket
    ((-1.25, 0.9, 1.5), (-0.87, 0.4, 1.05), 45),                     # instrument tray
    ((3.2, -3.4, 13.2), (0.0, -0.9, 17.0), 28),                      # windlass and frame from the roof
    ((-3.0, 2.4, 14.5), (0.2, 1.1, 19.6), 24),                       # mast and stays
    ((-0.55, -5.32, 1.82), (-0.73, -5.97, 1.72), 45),                # antique books on the shelf, 0.6 m
    # 13..: close views 0.55 m from single jars (jar numbers are build order), and the basin
    ((-0.695, -5.45, 0.54), (-0.695, -5.985, 0.54), 50),             # 13 jar 1 hand
    ((-0.01, -5.45, 0.54), (-0.01, -5.985, 0.54), 50),               # 14 jar 3 heart
    ((0.434, -5.45, 1.08), (0.434, -5.985, 1.08), 50),               # 15 jar 12 hand
    ((0.105, -5.45, 1.08), (0.105, -5.985, 1.08), 50),               # 16 jar 11 heart
    ((-0.1, -5.45, 1.06), (-0.1, -5.985, 1.06), 50),                 # 17 jar 10 brain
    ((-0.423, -5.45, 0.52), (-0.423, -5.985, 0.52), 50),             # 18 jar 2 eyes
    ((-0.634, -5.45, 1.08), (-0.634, -5.985, 1.08), 50),             # 19 jar 8 spine
    ((-0.5, -5.55, 1.08), (-0.5, -5.985, 1.08), 40),                 # 20 jars 7, 9 intestine, teeth
    ((0.244, -5.45, 0.52), (0.244, -5.985, 0.52), 50),               # 21 jar 4 kidney
    ((0.6, -5.5, 0.52), (0.6, -5.985, 0.52), 40),                    # 22 jars 5, 6 lung, liver
    ((-0.25, -1.05, 0.98), (-0.55, -1.42, 0.58), 40),                # 23 basin, close
    ((0.0, -5.05, 0.98), (0.0, -5.985, 0.72), 32),                   # 24 shelf 0 lids
    ((0.0, -5.05, 1.50), (0.0, -5.985, 1.27), 32),                   # 25 shelf 1 lids
    ((0.63, -5.5, 1.08), (0.63, -5.985, 1.08), 45),                  # 26 jar 13 eyes
]
