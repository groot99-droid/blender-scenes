"""street2 part: dressing. Everything that makes the houses lived in: barrels, crates, sacks, buckets, a chair, a mangle, the pump,
washing on lines (cloth simulated and baked), shop goods on rails, boards, a barber's pole, pawnbroker's balls, the Britannia lantern,
extra bills and chalk, boot scrapers, coal plates, gratings, and the litter of the gutters.

Every loose item is put on the ground by ray-casting the street's own setts and pavements, and the gap under it is printed (GAP lines).
Repeats share one mesh and differ by turn, scale and variant. Hand lettering is drawn as strokes with a wobble, never typed.
"""
import math
import os
import traceback

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from setkit import core, mats, street as st
from setkit.street import Geo, Face, vn

PRE = "WC2_Dressing_"
TEST_ZONES = ("ground", "near", "court")
LIGHTS = []
SECTIONS = []
S = dict(col=None, trees=None, audit=[], spec=None, count=0)

# ------------------------------------------------------------------------------------------------ materials
BRASS = lambda: mats.plain("MAT_wc2_dressing_brass", (0.62, 0.40, 0.11), 0.3, 1.0)
CHALK = lambda: mats.plain("MAT_wc2_dressing_chalk", (0.36, 0.34, 0.29), 0.97)


def _barber():
    m = bpy.data.materials.get("MAT_wc2_dressing_barber")
    if m:
        return m
    m = bpy.data.materials.new("MAT_wc2_dressing_barber")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    N = nt.nodes.new
    tc, sep, at, mul, add, mul2, fr, ramp = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ"), N("ShaderNodeMath"), N("ShaderNodeMath"), N("ShaderNodeMath"), N("ShaderNodeMath"), N("ShaderNodeMath"), N("ShaderNodeValToRGB")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    at.operation = "ARCTAN2"
    nt.links.new(sep.outputs[1], at.inputs[0])
    nt.links.new(sep.outputs[0], at.inputs[1])
    mul.operation, mul.inputs[1].default_value = "MULTIPLY", 3.0 / (2 * math.pi)
    nt.links.new(at.outputs[0], mul.inputs[0])
    mul2.operation, mul2.inputs[1].default_value = "MULTIPLY", 2.6
    nt.links.new(sep.outputs[2], mul2.inputs[0])
    add.operation = "ADD"
    nt.links.new(mul.outputs[0], add.inputs[0])
    nt.links.new(mul2.outputs[0], add.inputs[1])
    fr.operation = "FRACT"
    nt.links.new(add.outputs[0], fr.inputs[0])
    ramp.color_ramp.interpolation = "LINEAR"
    el = ramp.color_ramp.elements
    el[0].position, el[0].color = 0.0, (0.3, 0.015, 0.012, 1)
    el[1].position, el[1].color = 0.31, (0.3, 0.015, 0.012, 1)
    for p, c in ((0.34, (0.55, 0.52, 0.44, 1)), (0.64, (0.55, 0.52, 0.44, 1)), (0.67, (0.02, 0.04, 0.16, 1)), (0.98, (0.02, 0.04, 0.16, 1)), (1.0, (0.3, 0.015, 0.012, 1))):
        e = el.new(p)
        e.color = c
    nt.links.new(fr.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.22
    b.inputs["Specular IOR Level"].default_value = 0.8
    return m


st._MAKE["_brass"] = BRASS
st._MAKE["_chalk"] = CHALK
st._MAKE["_barber"] = _barber


# ------------------------------------------------------------------------------------------------ small maths
def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def merge(g, s, R=None, t=(0, 0, 0), k=1.0):
    """Add Geo s into Geo g, scaled by k, rotated by R (3x3), moved by t."""
    if not s.v:
        return
    R = np.eye(3) if R is None else np.asarray(R)
    V = (np.concatenate(s.v) * k) @ R.T + np.asarray(t, float)
    C = np.concatenate(s.c)
    for key in s.mats:
        if key not in g.mats:
            g.mats.append(key)
    g.v.append(V)
    g.c.append(C)
    for F, mi in s.f:
        g.f.append((F + g.n, g.mats.index(s.mats[mi])))
    g.n += len(V)


def loft(g, S_, mat, col, soot=0.0, caps=(True, True), closed=True):
    """Skin sections S_ (n, k, 3) or (M, n, k, 3); sections run along the progress axis, each ring anticlockwise about it."""
    S_ = np.asarray(S_, float)
    if S_.ndim == 3:
        S_ = S_[None]
    M, n, k, _ = S_.shape
    V = S_.reshape(-1, 3)
    kk = k if closed else k - 1
    ii = np.arange(kk)
    jj = (ii + 1) % k
    F = np.concatenate([np.stack([r * k + ii, r * k + jj, (r + 1) * k + jj, (r + 1) * k + ii], 1) for r in range(n - 1)])
    FF = (np.arange(M)[:, None, None] * n * k + F[None]).reshape(-1, 4)
    col = np.asarray(col, float)
    colv = col.reshape(-1, 3) if col.ndim == 3 else np.repeat(np.broadcast_to(col, (M, 3)), n * k, 0)
    so = soot(V) if callable(soot) else np.repeat(np.broadcast_to(np.asarray(soot, float), (M,)), n * k)
    base0 = g.n
    g.add(V, FF, mat, colv, so)
    mi = g.mats.index(mat)
    ring = np.arange(k)
    if caps[0]:
        g.f.append(((np.arange(M)[:, None] * n * k + ring[None])[:, ::-1] + base0, mi))
    if caps[1]:
        g.f.append(((np.arange(M)[:, None] * n * k + (n - 1) * k + ring[None]) + base0, mi))


def sweep_circle(g, R, z, w, t, nseg, mat, col, soot=0.0, cx=0.0, cy=0.0, rng=None):
    """A flat band (width w along z, thickness t radially) round a circle of radius R."""
    th = np.linspace(0, 2 * np.pi, nseg + 1)
    ez, er = np.array([0, 0, 1.0]), np.stack([np.cos(th), np.sin(th), 0 * th], 1)
    pts = []
    for dz, dr in ((-w / 2, 0.0), (w / 2, 0.0), (w / 2, t), (-w / 2, t)):
        pts.append(np.stack([cx + (R + dr) * np.cos(th), cy + (R + dr) * np.sin(th), z + dz + 0 * th], 1))
    loft(g, np.stack(pts, 1), mat, col, soot, caps=(False, False))


def prism(g, poly, z0, z1, mat, col, soot=0.0):
    """A vertical prism on a counter-clockwise plan polygon."""
    p = np.asarray(poly, float)
    n = len(p)
    V = np.concatenate([np.c_[p, np.full(n, z0)], np.c_[p, np.full(n, z1)]])
    i = np.arange(n)
    F = np.stack([i, (i + 1) % n, (i + 1) % n + n, i + n], 1)
    n0 = len(g.v)
    g.add(V, F, mat, col, 0.2 if callable(soot) else soot)
    fixsoot(g, n0, soot)
    mi = g.mats.index(mat)
    g.f.append((np.arange(n)[None, ::-1] + g.n - 2 * n, mi))
    g.f.append((np.arange(n)[None] + n + g.n - 2 * n, mi))


def fixsoot(g, n0, soot):
    if callable(soot):
        for i in range(n0, len(g.v)):
            g.c[i][:, 3] = soot(g.v[i])


def bx(g, x0, x1, y0, y1, z0, z1, m="timber", c=(0.2, 0.13, 0.07), r=0.004, soot=0.2):
    n0 = len(g.v)
    g.box(LF, [(y0, y1, z0, z1, x0, x1)], m, c, r, 0.2 if callable(soot) else soot)
    fixsoot(g, n0, soot)


def lt(g, x, y, prof, m="timber", c=(0.2, 0.13, 0.07), seg=16, soot=0.2, flute=0.0):
    n0 = len(g.v)
    g.lathe(LF, y, x, prof, m, c, seg, 0.2 if callable(soot) else soot, flute)
    fixsoot(g, n0, soot)


LF = Face((0, 0, 0), (1, 0, 0))        # P(a, z, d) -> (d, a, z): local x is d, local y is a


def MUD(V):
    return 0.12 + 0.7 * np.clip(1 - V[:, 2] / 0.3, 0, 1) ** 1.5


def tone(rng, c, s=0.15):
    return np.asarray(c, float) * np.exp(rng.normal(0, s)) * np.array([1 + rng.normal(0, 0.05), 1, 1 + rng.normal(0, 0.06)])


def mesh_of(g, name, angle=38.0):
    return g.mesh(PRE + name, angle)


# ------------------------------------------------------------------------------------------------ the ground
def init_ground(spec):
    dg = bpy.context.evaluated_depsgraph_get()
    T = []
    for ob in bpy.data.objects:
        if ob.type == "MESH" and ob.name.startswith(("WC2_Street_Setts", "WC2_Street_Pavement")):
            bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
            T.append((min(v.x for v in bb), max(v.x for v in bb), min(v.y for v in bb), max(v.y for v in bb), BVHTree.FromObject(ob, dg)))
    S["trees"] = T
    print("GROUND trees", len(T))


def _gz1(x, y):
    best = None
    for x0, x1, y0, y1, t in S["trees"]:
        if x0 - 0.01 <= x <= x1 + 0.01 and y0 - 0.01 <= y <= y1 + 0.01:
            h = t.ray_cast(Vector((x, y, 1.5)), Vector((0, 0, -1)), 4.0)
            if h[0] is not None and (best is None or h[0].z > best):
                best = h[0].z
    return best


def gz(x, y):
    """Top of the setts or slab at (x, y): the highest of five rays 6 mm apart, so a joint does not read as a hole."""
    hs = [h for h in (_gz1(x + dx, y + dy) for dx, dy in ((0, 0), (0.006, 0), (-0.006, 0), (0, 0.006), (0, -0.006))) if h is not None]
    if hs:
        return max(hs)
    sp = S["spec"]
    D = sp.DORSET
    return float(sp.height(x, y)) if (D["kerb_s"] < y < D["kerb_n"] or 61 < x < 72) else sp.PAVE - 0.01


def put(mesh, name, x, y, yaw=0.0, contacts=((0, 0, 0),), tilt=(0.0, 0.0), scale=1.0, sink=0.004, kind=None):
    """A linked object standing on the ground at (x, y): lowest contact point sinks `sink` into the setts or slab."""
    R = Matrix.Rotation(yaw, 3, "Z") @ Matrix.Rotation(tilt[1], 3, "Y") @ Matrix.Rotation(tilt[0], 3, "X")
    pts = [R @ (Vector(c) * scale) for c in contacts]
    gs = [gz(x + p.x, y + p.y) for p in pts]
    z0 = max(g - p.z for g, p in zip(gs, pts)) - sink
    ob = core.link(S["col"], PRE + name, mesh)
    ob.matrix_world = Matrix.Translation((x, y, z0)) @ R.to_4x4() @ Matrix.Diagonal((scale, scale, scale, 1.0))
    gaps = [(z0 + p.z) - g for g, p in zip(gs, pts)]
    S["audit"].append((kind or name, ob.name, min(gaps), max(gaps)))
    return ob, z0


def put_abs(mesh, name, loc, yaw=0.0, R=None, scale=1.0):
    M = Matrix.Translation(loc) @ (Matrix.Rotation(yaw, 4, "Z") if R is None else Matrix(R).to_4x4()) @ Matrix.Diagonal((scale, scale, scale, 1.0))
    ob = core.link(S["col"], PRE + name, mesh)
    ob.matrix_world = M
    return ob


def minx(mesh, Rl, scale=1.0):
    n = len(mesh.vertices)
    a = np.empty(n * 3)
    mesh.vertices.foreach_get("co", a)
    V = (a.reshape(-1, 3) * scale) @ np.asarray(Rl).T
    return float(V[:, 0].min())


class Fc:
    """A frontage: origin (ox, oy), outward normal; `a` runs to the right of a viewer in the street."""

    def __init__(s, ox, oy, nx, ny):
        s.o, s.n, s.A = np.array((ox, oy)), np.array((nx, ny), float), np.array((-ny, nx), float)
        s.yaw = math.atan2(ny, nx)

    def pt(s, a, d=0.0):
        p = s.o + s.A * a + s.n * d
        return float(p[0]), float(p[1])

    def face(s, z=0.12):
        return Face((s.o[0], s.o[1], z), (s.n[0], s.n[1], 0))


def on_wall(mesh, name, fc, a, gap=0.02, Rl=None, contacts=((0, 0, 0),), scale=1.0, kind=None, turn=0.0, sink=0.004):
    """Stand a mesh built with x out of the wall, y along it, z up, `gap` from the wall at its nearest point, at distance a along fc."""
    Rl = np.eye(3) if Rl is None else Rl
    d = gap - minx(mesh, Rl, scale)
    x, y = fc.pt(a, d)
    pts = [Vector(Rl @ (np.array(c) * scale)) for c in contacts]
    R = Matrix.Rotation(fc.yaw + turn, 3, "Z") @ Matrix(Rl.tolist())
    gs = []
    for p in pts:
        q = Matrix.Rotation(fc.yaw + turn, 3, "Z") @ p
        gs.append(gz(x + q.x, y + q.y))
    z0 = max(g - (Matrix.Rotation(fc.yaw + turn, 3, "Z") @ p).z for g, p in zip(gs, pts)) - sink
    ob = core.link(S["col"], PRE + name, mesh)
    ob.matrix_world = Matrix.Translation((x, y, z0)) @ R.to_4x4() @ Matrix.Diagonal((scale, scale, scale, 1.0))
    gaps = [(z0 + (Matrix.Rotation(fc.yaw + turn, 3, "Z") @ p).z) - g for g, p in zip(gs, pts)]
    S["audit"].append((kind or name, ob.name, min(gaps), max(gaps)))
    return ob, (x, y, z0)


# ------------------------------------------------------------------------------------------------ strokes: hand lettering
GLY = {
    "A": [[(0, 0), (.3, 1), (.6, 0)], [(.12, .38), (.48, .38)]],
    "B": [[(0, 0), (0, 1), (.38, 1), (.52, .9), (.52, .62), (.38, .52), (0, .52)], [(.38, .52), (.56, .42), (.56, .1), (.4, 0), (0, 0)]],
    "C": [[(.56, .85), (.4, 1), (.15, 1), (0, .85), (0, .15), (.15, 0), (.4, 0), (.56, .15)]],
    "D": [[(0, 0), (0, 1), (.3, 1), (.52, .85), (.56, .5), (.52, .15), (.3, 0), (0, 0)]],
    "E": [[(.5, 1), (0, 1), (0, 0), (.5, 0)], [(0, .52), (.4, .52)]],
    "F": [[(.5, 1), (0, 1), (0, 0)], [(0, .52), (.4, .52)]],
    "G": [[(.56, .85), (.4, 1), (.15, 1), (0, .85), (0, .15), (.15, 0), (.4, 0), (.56, .15), (.56, .45), (.32, .45)]],
    "H": [[(0, 0), (0, 1)], [(.55, 0), (.55, 1)], [(0, .5), (.55, .5)]],
    "I": [[(.1, 0), (.1, 1)]],
    "K": [[(0, 0), (0, 1)], [(.5, 1), (0, .4)], [(.15, .55), (.52, 0)]],
    "L": [[(0, 1), (0, 0), (.45, 0)]],
    "M": [[(0, 0), (0, 1), (.3, .4), (.6, 1), (.6, 0)]],
    "N": [[(0, 0), (0, 1), (.55, 0), (.55, 1)]],
    "O": [[(.28, 1), (.05, .85), (0, .5), (.05, .15), (.28, 0), (.5, .15), (.56, .5), (.5, .85), (.28, 1)]],
    "P": [[(0, 0), (0, 1), (.38, 1), (.54, .88), (.54, .62), (.38, .5), (0, .5)]],
    "Q": [[(.28, 1), (.05, .85), (0, .5), (.05, .15), (.28, 0), (.5, .15), (.56, .5), (.5, .85), (.28, 1)], [(.35, .2), (.6, -.05)]],
    "R": [[(0, 0), (0, 1), (.38, 1), (.54, .88), (.54, .62), (.38, .5), (0, .5)], [(.3, .5), (.55, 0)]],
    "S": [[(.52, .85), (.35, 1), (.15, 1), (0, .85), (.05, .62), (.5, .38), (.55, .15), (.4, 0), (.15, 0), (0, .15)]],
    "T": [[(0, 1), (.56, 1)], [(.28, 1), (.28, 0)]],
    "U": [[(0, 1), (0, .2), (.12, .03), (.28, 0), (.44, .03), (.56, .2), (.56, 1)]],
    "V": [[(0, 1), (.28, 0), (.56, 1)]],
    "W": [[(0, 1), (.14, 0), (.3, .6), (.46, 0), (.6, 1)]],
    "X": [[(0, 1), (.5, 0)], [(.5, 1), (0, 0)]],
    "Y": [[(0, 1), (.28, .5), (.56, 1)], [(.28, .5), (.28, 0)]],
    "Z": [[(0, 1), (.5, 1), (0, 0), (.5, 0)]],
    "0": [[(.28, 1), (.05, .85), (0, .5), (.05, .15), (.28, 0), (.5, .15), (.56, .5), (.5, .85), (.28, 1)]],
    "1": [[(.05, .8), (.25, 1), (.25, 0)]],
    "2": [[(0, .8), (.15, 1), (.4, 1), (.55, .85), (.5, .6), (0, 0), (.55, 0)]],
    "3": [[(0, .9), (.2, 1), (.45, 1), (.55, .85), (.5, .6), (.25, .52), (.5, .45), (.58, .25), (.45, .05), (.2, 0), (0, .1)]],
    "4": [[(.4, 0), (.4, 1), (0, .3), (.58, .3)]],
    "5": [[(.5, 1), (.05, 1), (0, .55), (.3, .62), (.5, .5), (.55, .2), (.4, 0), (.15, 0), (0, .1)]],
    "6": [[(.5, .95), (.25, 1), (.05, .7), (0, .3), (.12, .05), (.3, 0), (.5, .1), (.55, .3), (.4, .52), (.15, .5), (.02, .35)]],
    "7": [[(0, 1), (.55, 1), (.2, 0)]],
    "8": [[(.28, .52), (.08, .65), (.1, .9), (.28, 1), (.46, .9), (.48, .65), (.28, .52), (.05, .35), (.05, .1), (.28, 0), (.5, .1), (.52, .35), (.28, .52)]],
    "9": [[(.05, .05), (.3, 0), (.5, .3), (.55, .7), (.4, .97), (.2, 1), (.02, .85), (.02, .65), (.15, .5), (.4, .5), (.53, .65)]],
    ".": [[(.06, 0), (.06, .09), (.14, .09), (.14, 0), (.06, 0)]],
    "-": [[(0, .45), (.38, .45)]],
    "&": [[(.5, 0), (.05, .65), (.15, .95), (.3, 1), (.4, .85), (.0, .3), (.1, .05), (.3, 0), (.55, .3)]],
    "/": [[(0, 0), (.35, 1)]],
}


def chaikin(p, n=1):
    for _ in range(n):
        if len(p) < 3:
            return p
        q = [p[0]]
        for a, b in zip(p[:-1], p[1:]):
            q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        q.append(p[-1])
        p = np.array(q)
    return p


def resample(p, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if d[-1] < 1e-9:
        return p[:1]
    n = max(2, int(d[-1] / step) + 1)
    s = np.linspace(0, d[-1], n)
    return np.stack([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], 1)


def text_strokes(txt, H, rng, hand=1.0, stencil=False, slant=0.0, track=0.3):
    """Lettering as polylines (x right, y up from the baseline) and its width."""
    out, x = [], 0.0
    for ch in txt.upper():
        if ch == " ":
            x += 0.5 * H
            continue
        gl = GLY.get(ch)
        if gl is None:
            continue
        wch = max(q[0] for s_ in gl for q in s_)
        sc, rot, dy = H * (1 + rng.normal(0, 0.035 * hand)), rng.normal(0, 0.035 * hand), rng.normal(0, 0.018 * H * hand)
        c, s_ = math.cos(rot), math.sin(rot)
        for stroke in gl:
            p = np.array(stroke, float)
            p = p + rng.normal(0, 0.012 * hand, p.shape)
            p = chaikin(p, 2)
            p = resample(p * sc, 0.045 * H)
            pieces = [p]
            if stencil and len(p) > 8:
                m = len(p) // 2
                pieces = [p[:m - 1], p[m + 1:]]
            for q in pieces:
                if len(q) < 2:
                    continue
                out.append(np.stack([x + q[:, 0] * c - q[:, 1] * s_ + slant * q[:, 1], dy + q[:, 0] * s_ + q[:, 1] * c], 1))
        x += wch * sc + track * H
    return out, x - track * H


def ribbons(g, strokes, O, U, V, N, w, hgt, mat, col, rng, soot=0.1, ground=False, lift=0.0012):
    """Paint or chalk as raised ribbons following strokes on a plane (origin O, axes U, V, normal N)."""
    O, U, V, N = (np.asarray(a, float) for a in (O, U, V, N))
    for sk in strokes:
        p = resample(sk, max(w * 1.3, 0.006))
        if len(p) < 2:
            continue
        P3 = O + p[:, 0:1] * U + p[:, 1:2] * V
        if ground:
            P3[:, 2] = [gz(a, b) + lift for a, b in P3[:, :2]]
        T = np.gradient(P3, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        side = np.cross(N, T)
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
        wv = (w * (1 + 0.22 * np.sin(np.arange(len(p)) * 1.7 + rng.uniform(0, 6))))[:, None]
        sec = np.stack([P3 - side * wv / 2, P3 - side * wv / 2 + N * hgt, P3 + side * wv / 2 + N * hgt, P3 + side * wv / 2], 1)
        n_top = np.cross(sec[0, 2] - sec[0, 1], sec[1, 1] - sec[0, 1])
        if n_top @ N < 0:
            sec = sec[:, ::-1]
        loft(g, sec, mat, col, soot, caps=(True, True), closed=False)


# ------------------------------------------------------------------------------------------------ barrels
def barrel(seed, h=0.84, rb=0.27, re=0.225, n=16, wood=(0.2, 0.125, 0.07), hoop_z=(0.05, 0.14, 0.29, 0.55, 0.70, 0.79), open_top=False, water=False, bung=True, iron=(0.03, 0.027, 0.024)):
    rng, g = np.random.default_rng(seed), Geo(seed)
    zs = np.linspace(0, h, 9)
    t = zs / h
    ro = re + (rb - re) * (1 - (2 * t - 1) ** 2)
    th = 0.022
    S_, cols = [], []
    for k in range(n):
        a0, a1 = 2 * np.pi * k / n + 0.01, 2 * np.pi * (k + 1) / n - 0.01
        am = (a0 + a1) / 2
        zj = zs.copy()
        zj[0] += rng.uniform(0, 0.006)
        zj[-1] -= rng.uniform(0, 0.006) + (0.0 if not open_top else rng.uniform(0, 0.02))
        rj = ro + rng.normal(0, 0.0015) + 0.0004 * np.sin(zs * 20 + k)
        ring = [np.stack([rr * np.cos(a), rr * np.sin(a), zj], 1) for a, rr in ((a0, rj), (am, rj + 0.003), (a1, rj), (a1, rj - th), (am, rj - th), (a0, rj - th))]
        S_.append(np.stack(ring, 1))
        cols.append(tone(rng, wood, 0.13))
    loft(g, np.array(S_), "timber", np.array(cols), MUD)
    hr = re - th + 0.008
    for zh, c in ((0.045, 1.0), (h - 0.045 - (0.02 if open_top else 0), 1.15)):
        if open_top and zh > h / 2:
            continue
        xb = np.sort(np.r_[-hr, rng.uniform(-hr * 0.7, hr * 0.7, 4), hr])
        for xa, xb_ in zip(xb[:-1], xb[1:]):
            xs = np.linspace(xa, xb_, 5)
            poly = [(x, -math.sqrt(max(hr * hr - x * x, 0))) for x in xs] + [(x, math.sqrt(max(hr * hr - x * x, 0))) for x in xs[::-1]]
            prism(g, poly, zh - 0.011, zh + 0.011, "timber", tone(rng, np.array(wood) * c, 0.12), MUD)
    if water:
        prism(g, [(hr * math.cos(a), hr * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 28, endpoint=False)], h - 0.19, h - 0.185, "water", (0.01, 0.012, 0.01), 0.0)
    for zh in hoop_z:
        r_ = re + (rb - re) * (1 - (2 * zh / h - 1) ** 2) + 0.0035
        if open_top and zh > h - 0.04:
            continue
        sweep_circle(g, r_, zh, 0.03 if zh in (hoop_z[0], hoop_z[-1]) else 0.026, 0.007, 36, "iron", tone(rng, iron, 0.3) * (1 + 1.4 * (rng.random() < 0.3) * np.array([1.0, 0.4, 0.2])), 0.3)
    if bung:
        b = Geo(seed + 1)
        lt(b, 0, 0, [(0, 0), (0.026, 0), (0.026, 0.009), (0.02, 0.011), (0, 0.011)], "timber", (0.07, 0.04, 0.02), 14, 0.3)
        merge(g, b, ry(math.pi / 2), (rb + 0.002, 0.0, h / 2 + 0.01))
        ro_ = Geo(seed + 2)
        lt(ro_, 0, 0, [(0.04, 0), (0.04, 0.005), (0.027, 0.006), (0.027, 0)], "paint", (0.01, 0.008, 0.006), 14, 0.6)
        merge(g, ro_, ry(math.pi / 2), (rb + 0.0005, 0.0, h / 2 + 0.01))
    return g


def barrel_contacts(re, k=10):
    return [(0.8 * re * math.cos(a), 0.8 * re * math.sin(a), 0.0) for a in np.linspace(0, 2 * np.pi, k, endpoint=False)]


# ------------------------------------------------------------------------------------------------ crates and sacks
def crate(seed, L=0.62, W=0.40, H=0.36, kind="slat", text=("CHEESE", "W. HOPKINS"), wood=(0.24, 0.16, 0.085)):
    rng, g = np.random.default_rng(seed), Geo(seed)
    x0, x1, y0, y1 = -L / 2, L / 2, -W / 2, W / 2
    bx(g, x0 + 0.03, x1 - 0.03, y0 + 0.03, y1 - 0.03, 0.02, H - 0.02, "paint", (0.015, 0.013, 0.012), 0.002, 0.6)
    for cx_, cy_ in ((x0, y0), (x1 - 0.04, y0), (x0, y1 - 0.04), (x1 - 0.04, y1 - 0.04)):
        bx(g, cx_, cx_ + 0.04, cy_, cy_ + 0.04, 0.0, H, "timber", tone(rng, wood, 0.1), 0.003, MUD)
    nb = {"slat": 4, "tea": 3, "box": 3}[kind]
    gap = {"slat": 0.012, "tea": 0.003, "box": 0.004}[kind]
    bh = (H - 0.02 - gap * (nb - 1)) / nb
    for k in range(nb):
        z0 = 0.01 + k * (bh + gap)
        j = rng.normal(0, 0.002, 4)
        bx(g, x0 + 0.04, x1 - 0.04, y1 - 0.016 + j[0], y1 + 0.004 + j[0], z0, z0 + bh, "timber", tone(rng, wood, 0.12), 0.0025, MUD)
        bx(g, x0 + 0.04, x1 - 0.04, y0 - 0.004 + j[1], y0 + 0.016 + j[1], z0, z0 + bh, "timber", tone(rng, wood, 0.12), 0.0025, MUD)
        bx(g, x1 - 0.016 + j[2], x1 + 0.004 + j[2], y0 + 0.04, y1 - 0.04, z0, z0 + bh, "timber", tone(rng, wood, 0.12), 0.0025, MUD)
        bx(g, x0 - 0.004 + j[3], x0 + 0.016 + j[3], y0 + 0.04, y1 - 0.04, z0, z0 + bh, "timber", tone(rng, wood, 0.12), 0.0025, MUD)
    nl = 5
    lw = (W - 0.005 * (nl - 1)) / nl
    for k in range(nl):
        ya = y0 + k * (lw + 0.005)
        bx(g, x0 - 0.01, x1 + 0.01, ya, ya + lw, H - 0.002, H + 0.018, "timber", tone(rng, np.array(wood) * 1.05, 0.14), 0.003, 0.35)
    bx(g, x0 + 0.02, x1 - 0.02, y0 + 0.02, y1 - 0.02, H - 0.03, H + 0.0, "paint", (0.015, 0.013, 0.012), 0.002, 0.6)
    for s in (-1, 1):                                                                         # rope handles through two holes in each end
        xf = s * (L / 2 + 0.004)
        for yy in (-0.085, 0.085):
            bx(g, xf - 0.006 * s - 0.004, xf + 0.004, yy - 0.019, yy + 0.019, H * 0.6 - 0.011, H * 0.6 + 0.011, "paint", (0.012, 0.01, 0.009), 0.002, 0.7)
        pts = np.array([(xf, -0.085, H * 0.6), (xf + s * 0.03, -0.095, H * 0.6 + 0.012), (xf + s * 0.07, -0.05, H * 0.6 + 0.004), (xf + s * 0.08, 0, H * 0.6 - 0.004), (xf + s * 0.07, 0.05, H * 0.6 + 0.004), (xf + s * 0.03, 0.095, H * 0.6 + 0.012), (xf, 0.085, H * 0.6)])
        g.tube(pts, 0.0095, "cloth", tone(rng, (0.32, 0.25, 0.14), 0.12), 6, 0.35)
    for s, tx in ((1, text[0]), (-1, text[1] if len(text) > 1 else text[0])):                  # stencilled ends
        lines = [t_ for t_ in str(tx).split("|")]
        hh = 0.052 if len(lines) == 1 else 0.042
        for li, line in enumerate(lines):
            strokes, wd = text_strokes(line, hh, rng, 0.5, True, track=0.34)
            sc = min(1.0, (W - 0.1) / max(wd, 1e-6))
            strokes = [q * sc for q in strokes]
            yc = H * 0.5 + (len(lines) - 1) * 0.04 - li * 0.08 - hh * sc * 0.5 + (-0.04 if len(lines) == 1 else 0)
            n_ = np.array((s, 0, 0.0))
            Ux = np.cross((0, 0, 1.0), n_)
            ribbons(g, strokes, (s * (L / 2 + 0.0035), 0, 0) + np.array((0, 0, 0.0)) + Ux * (-wd * sc / 2) * 1.0 * 0 + np.array((0, 0, yc)) + Ux * (-wd * sc / 2), Ux, (0, 0, 1.0), n_, 0.0075, 0.0012, "paint", (0.02, 0.018, 0.016), rng, 0.4)
    return g


def coalsack(seed, h, r, lean):
    """A coalman's sack stood open: broad and slumped, its mouth rolled down, filled to the brim with house coal."""
    rng, g = np.random.default_rng(seed), Geo(seed)
    nz, k = 26, 44
    t, th = np.linspace(0, 1, nz), np.linspace(0, 2 * np.pi, k, endpoint=False)
    sec = np.zeros((nz, k, 3))
    for i in range(nz):
        wide = r * np.interp(t[i], (0, 0.05, 0.22, 0.55, 0.85, 1.0), (0.90, 1.02, 1.10, 1.01, 0.90, 0.88))
        crease = 0.030 * np.sin(4 * th + 5.5 * t[i] + seed) + 0.10 * (vn(np.cos(th) * 2 + 5, np.sin(th) * 2 + t[i] * 4.5, seed) - 0.5) + 0.035 * (vn(np.cos(th) * 6 + 5, np.sin(th) * 6 + t[i] * 13, seed + 1) - 0.5)
        rr = wide * (1 + crease)
        sag = 0.030 * np.sin(2 * th + seed) * t[i] + 0.012 * np.sin(5 * th + seed) * t[i]
        sec[i] = np.stack([lean * 0.6 * t[i] ** 2 + rr * np.cos(th) * 1.10, rr * np.sin(th) * 0.88, h * t[i] + sag * (i > 0)], 1)
    cx = sec[-1, :, 0].mean()
    c = tone(rng, (0.075, 0.060, 0.044), 0.15)
    loft(g, sec, "cloth", c, lambda V: np.clip(0.35 + 0.4 * np.clip(1 - V[:, 2] / 0.2, 0, 1), 0, 1), caps=(True, False))
    rim = sec[-1]
    out = rim - np.array((cx, 0, 0))
    out[:, 2] = 0
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    for n, (o, dz, rad) in enumerate(((0.008, -0.004, 0.017), (0.016, -0.030, 0.013))):          # the mouth rolled over twice
        ring = rim + out * o + (0, 0, dz)
        g.tube(np.vstack([ring, ring[:1]]), rad, "cloth", tone(rng, (0.090, 0.072, 0.052), 0.1), 8, 0.3)
    T_ = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 4, 2), (2, 5, 3), (3, 6, 1), (4, 5, 2), (5, 6, 3), (6, 4, 1), (4, 7, 5), (5, 7, 6), (6, 7, 4)])
    zr = rim[:, 2].mean()
    for n in range(150):
        a_, q = rng.uniform(0, 6.283), rng.random() ** 0.5 * 0.90
        s_ = rng.uniform(0.018, 0.044)
        D = rng.normal(size=(8, 3))
        D = D / np.linalg.norm(D, axis=1, keepdims=True) * s_ * rng.uniform(0.7, 1.1, (8, 1))
        D = D[np.argsort(D[:, 2])]
        z = zr - 0.035 + 0.075 * (1 - q ** 2) + rng.uniform(-0.02, 0.012)
        g.add(D + (cx + r * 0.93 * q * math.cos(a_), r * 0.74 * q * math.sin(a_), z), T_, "slate", tone(rng, (0.018, 0.017, 0.018), 0.3), 0.25)
    return g


def sack(seed, h=0.66, r=0.24, col=(0.42, 0.33, 0.2), lean=0.0, soot=0.2, coal=False):
    rng, g = np.random.default_rng(seed), Geo(seed)
    if coal:
        return coalsack(seed, h * 0.80, r * 1.04, lean)
    nz, k = 18, 24
    t = np.linspace(0, 1, nz)
    th = np.linspace(0, 2 * np.pi, k, endpoint=False)
    prof = r * (0.86 + 0.14 * np.sin(np.clip(t * 6, 0, 1.57))) * (1 - 0.2 * t ** 1.6) * (1 - 0.9 * np.clip((t - 0.8) / 0.2, 0, 1) ** 1.3)
    prof[0] *= 0.93
    sec = np.zeros((nz, k, 3))
    for i in range(nz):
        fold = 1 + 0.06 * np.sin(3 * th + 7 * t[i] + seed) + 0.04 * np.sin(5 * th - 4 * t[i]) + 0.05 * (vn(th * 1.3 + seed, np.full(k, t[i] * 4), seed) - 0.5)
        rr = prof[i] * fold
        rr = np.maximum(rr, 0.012)
        z = h * t[i]
        z = z + 0.012 * (1 - t[i]) * np.sin(2 * th + seed) * 0 + (0.014 * np.sin(th * 3 + seed) * t[i] if i > 0 else 0)
        cx = lean * t[i] ** 2 + 0.03 * np.sin(seed * 2.0) * t[i]
        sec[i] = np.stack([cx + rr * np.cos(th), rr * np.sin(th) * (1.05 - 0.1 * t[i]), z + 0 * th], 1)
    sec[0, :, 2] = 0.0
    mouth = [(0.050, 0.035), (0.062, 0.070), (0.078, 0.098), (0.060, 0.104)]                    # the gathered frill above the string
    top = sec[-1].copy()
    ex = []
    cxn = top[:, 0].mean()
    for rr_, dz in mouth:
        ex.append(np.stack([cxn + rr_ * np.cos(th) * (1 + 0.2 * np.sin(3 * th + seed)), rr_ * np.sin(th), top[:, 2].mean() + dz + 0.012 * np.sin(5 * th + seed)], 1))
    sec = np.concatenate([sec, np.array(ex)])
    c = tone(rng, col, 0.1)
    loft(g, sec, "cloth", c, (lambda V: np.clip(soot + 0.5 * np.clip(1 - V[:, 2] / 0.25, 0, 1), 0, 1)))
    for dz in (0.015, 0.03):                                                                   # the tie
        rr_ = 0.052
        pts = np.stack([cxn + rr_ * np.cos(np.linspace(0, 2 * np.pi, 14)), rr_ * np.sin(np.linspace(0, 2 * np.pi, 14)), np.full(14, top[:, 2].mean() - 0.025 + dz)], 1)
        g.tube(pts, 0.0065, "cloth", (0.3, 0.22, 0.12), 5, 0.3)
    return g


def bucket(seed, r0=0.14, r1=0.185, h=0.27, wood=False, bail_turn=0.0, water=False):
    rng, g = np.random.default_rng(seed), Geo(seed)
    if wood:
        n = 14
        S_, cols = [], []
        zs = np.linspace(0, h, 5)
        for k in range(n):
            a0, a1 = 2 * np.pi * k / n + 0.012, 2 * np.pi * (k + 1) / n - 0.012
            ring = []
            for a, rr in ((a0, r0 + (r1 - r0) * zs / h), (a1, r0 + (r1 - r0) * zs / h), (a1, r0 + (r1 - r0) * zs / h - 0.014), (a0, r0 + (r1 - r0) * zs / h - 0.014)):
                ring.append(np.stack([rr * np.cos(a), rr * np.sin(a), zs], 1))
            S_.append(np.stack(ring, 1))
            cols.append(tone(rng, (0.2, 0.14, 0.08), 0.12))
        loft(g, np.array(S_), "timber", np.array(cols), MUD)
        for zh in (0.05, h - 0.06):
            sweep_circle(g, r0 + (r1 - r0) * zh / h + 0.0005, zh, 0.024, 0.005, 30, "iron", (0.03, 0.026, 0.022), 0.3)
    else:
        prof = [(0.0, 0.0), (r0 * 0.96, 0.0), (r0 * 1.04, 0.012), (r0 + (r1 - r0) * 0.35, h * 0.35), (r0 + (r1 - r0) * 0.5, h * 0.5), (r1 * 0.99, h * 0.92), (r1 * 1.05, h * 0.95), (r1 * 1.06, h), (r1 * 1.0, h), (r1 * 0.985, h * 0.96)]
        pts = np.array(prof)
        th = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        sec = np.zeros((len(pts), 28, 3))
        for i, (rr, z) in enumerate(pts):
            dent = 1 + 0.025 * np.sin(2 * th + seed) * (0.3 + z / h) + 0.02 * (vn(th * 1.1 + seed, np.full(28, z * 5), seed) - 0.5)
            sec[i] = np.stack([rr * dent * np.cos(th), rr * dent * np.sin(th), z + 0 * th], 1)
        sec[0, :, :2] *= 0.3
        loft(g, sec, "iron", tone(rng, (0.12, 0.125, 0.12), 0.1), (lambda V: 0.3 + 0.4 * np.clip(1 - V[:, 2] / 0.25, 0, 1)), caps=(True, False))
        for zh in (h * 0.4,):
            sweep_circle(g, r0 + (r1 - r0) * zh / h + 0.001, zh, 0.012, 0.004, 28, "iron", (0.1, 0.1, 0.1), 0.3)
    if water:
        prism(g, [((r0 + (r1 - r0) * 0.8) * math.cos(a), (r0 + (r1 - r0) * 0.8) * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)], h * 0.78, h * 0.785, "water", (0.01, 0.012, 0.01), 0.0)
    bail_turn += rng.uniform(-0.4, 0.4)
    ang = np.linspace(bail_turn - np.pi / 2, bail_turn + np.pi / 2, 18)
    rb = r1 * 1.0 + 0.012
    pts = np.stack([rb * np.cos(ang), rb * np.sin(ang), np.full(18, h + 0.004) + 0.003 * np.sin(np.linspace(0, np.pi, 18))], 1)
    g.tube(pts, 0.0036, "iron", (0.05, 0.05, 0.05), 5, 0.3)
    return g


def contacts_ring(r, k=8, z=0.0):
    return [(r * math.cos(a), r * math.sin(a), z) for a in np.linspace(0, 2 * np.pi, k, endpoint=False)]


# ------------------------------------------------------------------------------------------------ litter
def build_litter(rng):
    sp = S["spec"]
    D, Cm = sp.DORSET, sp.COMMERCIAL
    regions = [(20.5, 76.2, 58.0, 84.7), (58.0, 50.0, 76.2, 108.0), (31.4, 92.6, 36.3, 100.4)]
    cams = [v[0] for v in sp.CAMERAS.values()] + [v[0] for v in sp.DETAILS.values()]
    lamps = list(sp.LAMPS)

    def density(x, y):
        w = 0.08
        if 31.3 <= x <= 36.4 and y >= 92.5:
            dw = min(x - 31.3, 36.4 - x, 100.5 - y)
            return 0.06 + 0.9 * math.exp(-dw / 0.5)
        if x < 58.5 and 76.2 <= y <= 84.7:
            dk = min(abs(y - 78.0), abs(y - 83.0))
            w += 0.95 * math.exp(-dk / 0.35)
            if y < 77.9 or y > 83.1:
                dwall = (y - 76.5) if y < 80 else (84.5 - y)
                w += 0.75 * math.exp(-dwall / 0.45)
        else:
            dk = min(abs(x - 61.0), abs(x - 72.0))
            w += 0.95 * math.exp(-dk / 0.35)
            if x < 61.0 or x > 72.0:
                dwall = (x - 58.0) if x < 66 else (76.2 - x)
                w += 0.6 * math.exp(-max(dwall, 0) / 0.5)
            for sy in sp.MARKET["stalls"]:
                w += 0.7 * math.exp(-((x - 62.5) ** 2 + (y - sy[1]) ** 2) / 5.0)
        return w
    cand = []
    for _ in range(70000):
        x0, y0, x1, y1 = regions[int(rng.choice(3, p=[0.38, 0.5, 0.12]))]
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if any(math.hypot(x - c[0], y - c[1]) < 1.5 for c in cams) or any(math.hypot(x - a, y - b) < 0.6 for a, b in lamps):
            continue
        if rng.random() < density(x, y) / 1.35:
            cand.append((x, y))
    cand = np.array(cand)
    rng.shuffle(cand)
    print("LITTER candidates", len(cand))
    gS, gP, gL, gR, gC = Geo(3), Geo(4), Geo(5), Geo(6), Geo(7)
    nS = nP = nL = nR = nC = 0
    for (x, y) in cand:
        r = rng.random()
        if r < 0.20 and nS < 760:                                                                # straw wisps
            nS += 1
            ang = rng.uniform(0, 6.28)
            for _ in range(int(rng.integers(5, 9))):
                a = ang + rng.normal(0, 0.5)
                c0 = np.array((x, y)) + rng.normal(0, 0.05, 2)
                ln = rng.uniform(0.09, 0.22)
                d = np.array((math.cos(a), math.sin(a)))
                pp = [c0 + d * ln * s_ + np.array((-d[1], d[0])) * 0.012 * math.sin(s_ * 3 + a) for s_ in (0, 0.5, 1.0)]
                pts = np.array([(q[0], q[1], gz(q[0], q[1]) + 0.0022 + 0.002 * (i % 2)) for i, q in enumerate(pp)])
                gS.tube(pts, 0.0016, "timber", tone(rng, (0.3, 0.22, 0.1), 0.25), 3, 0.55)
        elif r < 0.30 and nP < 170:                                                               # paper
            nP += 1
            w, h = rng.uniform(0.07, 0.19), rng.uniform(0.06, 0.16)
            a = rng.uniform(0, 6.28)
            ux, uy = math.cos(a), math.sin(a)
            nu, nv = 5, 4
            P = np.zeros((nu, nv, 3))
            ph = rng.uniform(0, 9)
            for i in range(nu):
                for j in range(nv):
                    u, v = (i / (nu - 1) - 0.5) * w, (j / (nv - 1) - 0.5) * h
                    px, py = x + u * ux - v * uy, y + u * uy + v * ux
                    cr = 0.004 * math.sin(u * 40 + ph) + 0.003 * math.sin(v * 33 + ph * 2) + 0.01 * (abs(i / (nu - 1) - 0.5) * 2) ** 3 * rng.uniform(0.3, 1)
                    P[i, j] = (px, py, gz(px, py) + 0.002 + cr)
            gP.grid(P, "plaster", tone(rng, (0.4, 0.36, 0.28), 0.22), 0.45)
            nr = 1
        elif r < 0.42 and nL < 170:                                                               # cabbage leaves
            nL += 1
            L_, W_ = rng.uniform(0.11, 0.22), rng.uniform(0.09, 0.16)
            a = rng.uniform(0, 6.28)
            nu, nv = 6, 6
            P = np.zeros((nu, nv, 3))
            C = np.zeros((nu, nv, 3))
            base = tone(rng, (0.05, 0.11, 0.028), 0.25)
            for i in range(nu):
                for j in range(nv):
                    u, v = i / (nu - 1) * 2 - 1, j / (nv - 1) * 2 - 1
                    rr = math.hypot(u, v)
                    sh = np.sqrt(max(1 - u * u * 0.9, 0.02))
                    px0, py0 = u * L_ / 2, v * W_ / 2 * sh
                    px, py = x + px0 * math.cos(a) - py0 * math.sin(a), y + px0 * math.sin(a) + py0 * math.cos(a)
                    rf = 0.012 * math.sin(rr * 9 + a) * rr ** 2
                    P[i, j] = (px, py, gz(px, py) + 0.004 + 0.016 * rr ** 2 + rf)
                    C[i, j] = base * (1.0 + 0.9 * math.exp(-(v * 4) ** 2) * (1 - abs(u) * 0.4)) * (0.7 + 0.3 * (1 - rr))
            gL.grid(P, "paint", C, 0.3)
        elif r < 0.45 and nR < 36:                                                               # rag
            nR += 1
            w, h = rng.uniform(0.18, 0.34), rng.uniform(0.1, 0.2)
            a = rng.uniform(0, 6.28)
            nu, nv = 9, 5
            P = np.zeros((nu, nv, 3))
            ph = rng.uniform(0, 9)
            for i in range(nu):
                for j in range(nv):
                    u, v = (i / (nu - 1) - 0.5) * w, (j / (nv - 1) - 0.5) * h
                    px, py = x + u * math.cos(a) - v * math.sin(a), y + u * math.sin(a) + v * math.cos(a)
                    P[i, j] = (px, py, gz(px, py) + 0.004 + 0.012 * abs(math.sin(u * 22 + ph) * math.cos(v * 14 + ph)) + 0.006 * (1 - 4 * (j / (nv - 1) - 0.5) ** 2))
            gR.grid(P, "cloth", tone(rng, rng.choice([(0.3, 0.27, 0.22), (0.2, 0.18, 0.2), (0.34, 0.3, 0.26)]).tolist(), 0.2), 0.5)
        elif nC < 2600:                                                                          # cinders
            for _ in range(int(rng.integers(1, 4))):
                nC += 1
                cx_, cy_ = x + rng.normal(0, 0.09), y + rng.normal(0, 0.09)
                s_ = rng.uniform(0.006, 0.026)
                c0 = np.array((cx_, cy_, gz(cx_, cy_) + s_ * 0.3))
                pts = c0 + rng.normal(0, s_, (5, 3)) * np.array((1, 1, 0.6))
                pts[:, 2] = np.maximum(pts[:, 2], c0[2] - s_ * 0.2)
                top = c0 + np.array((0, 0, s_ * 0.9))
                hull = [pts[i] for i in range(4)]
                V = np.array([hull[0], hull[1], hull[2], hull[3], top])
                F = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (0, 3, 2, 1)]
                gC.add(np.array([hull[0], hull[1], hull[2], hull[3], top]), [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], "slate", tone(rng, (0.045, 0.043, 0.04), 0.3), 0.8)
    out = []
    for gg, nm, cnt in ((gS, "Straw", nS), (gP, "Paper", nP), (gL, "Leaves", nL), (gR, "Rags", nR), (gC, "Cinders", nC)):
        if gg.v:
            out.append(core.link(S["col"], PRE + "Litter" + nm, mesh_of(gg, "Litter" + nm, 60.0)))
        print("LITTER", nm, cnt)
    return out


# ------------------------------------------------------------------------------------------------ furniture of the yard
def chair(seed):
    rng, g = np.random.default_rng(seed), Geo(seed)
    wd = (0.13, 0.082, 0.045)
    W, D, sh = 0.40, 0.38, 0.44
    for sx, sy, back in ((D / 2 - 0.02, -W / 2 + 0.02, 0), (D / 2 - 0.02, W / 2 - 0.02, 0), (-D / 2 + 0.02, -W / 2 + 0.02, 1), (-D / 2 + 0.02, W / 2 - 0.02, 1)):
        prof = [(0.014, 0), (0.017, 0.06), (0.021, 0.2), (0.026, 0.3), (0.03, 0.38), (0.026, sh)]
        if back:
            prof += [(0.019, sh + 0.02), (0.017, sh + 0.2), (0.016, 0.7), (0.015, 0.86), (0.0, 0.86)]
        else:
            prof += [(0.0, sh)]
        lt(g, sx, sy, prof, "timber", tone(rng, wd, 0.1), 10, MUD, 0.0)
    for (x0, x1, y0, y1) in ((-D / 2, D / 2, -W / 2, -W / 2 + 0.04), (-D / 2, D / 2, W / 2 - 0.04, W / 2), (-D / 2, -D / 2 + 0.04, -W / 2, W / 2), (D / 2 - 0.04, D / 2, -W / 2, W / 2)):
        bx(g, x0, x1, y0, y1, sh - 0.035, sh + 0.005, "timber", tone(rng, wd, 0.1), 0.004, 0.3)
    for k in range(7):                                                                           # rush seat, half gone: strands hanging
        y = -W / 2 + 0.05 + k * 0.045
        if k < 3:
            g.tube([(-D / 2 + 0.04, y, sh - 0.012), (0, y, sh - 0.03 - 0.01 * (k % 2)), (D / 2 - 0.04, y, sh - 0.012)], 0.006, "cloth", tone(rng, (0.3, 0.23, 0.1), 0.15), 4, 0.5)
        elif k == 3:
            g.tube([(-D / 2 + 0.04, y, sh - 0.012), (-0.06, y, sh - 0.06), (-0.04, y + 0.01, sh - 0.14)], 0.006, "cloth", (0.3, 0.23, 0.1), 4, 0.5)
    for z in (0.17,):
        for y in (-W / 2 + 0.02, W / 2 - 0.02):
            g.tube([(-D / 2 + 0.02, y, z), (D / 2 - 0.02, y, z)], 0.011, "timber", tone(rng, wd, 0.1), 6, 0.3)
        g.tube([(D / 2 - 0.02, -W / 2 + 0.02, z + 0.02), (D / 2 - 0.02, W / 2 - 0.02, z + 0.02)], 0.011, "timber", tone(rng, wd, 0.1), 6, 0.3)
    bx(g, -D / 2 + 0.005, -D / 2 + 0.035, -W / 2 + 0.02, 0.02, 0.78, 0.86, "timber", tone(rng, wd, 0.1), 0.004, 0.3)            # top rail: the half that is left
    g.tube([(-D / 2 + 0.02, 0.02, 0.84), (-D / 2 + 0.03, 0.035, 0.80), (-D / 2 + 0.03, 0.045, 0.79)], 0.011, "timber", (0.3, 0.2, 0.1), 4, 0.1)       # jagged end
    for y, top in ((-0.13, 0.78), (-0.045, 0.78), (0.04, 0.62)):
        g.tube([(-D / 2 + 0.02, y, sh), (-D / 2 + 0.02, y, top)], 0.0105 if top > 0.7 else 0.01, "timber", tone(rng, wd, 0.1), 6, 0.3)
        if top < 0.7:
            g.tube([(-D / 2 + 0.02, y, top), (-D / 2 + 0.02, y + 0.004, top + 0.018)], 0.006, "timber", (0.28, 0.19, 0.1), 4, 0.1)
    return g


def mangle(seed):
    rng, g = np.random.default_rng(seed), Geo(seed)
    wd, iron = (0.2, 0.135, 0.075), (0.032, 0.03, 0.028)
    for sx in (-0.43, 0.43):
        for sy in (-0.24, 0.24):
            bx(g, sx - 0.035, sx + 0.035, sy - 0.035, sy + 0.035, 0.0, 0.74, "timber", tone(rng, wd, 0.1), 0.004, MUD)
    for sy in (-0.24, 0.24):
        bx(g, -0.43, 0.43, sy - 0.02, sy + 0.02, 0.15, 0.19, "timber", tone(rng, wd, 0.1), 0.003, MUD)
    for sx in (-0.43, 0.43):
        bx(g, sx - 0.02, sx + 0.02, -0.24, 0.24, 0.15, 0.19, "timber", tone(rng, wd, 0.1), 0.003, MUD)
    bx(g, -0.5, 0.5, -0.32, 0.32, 0.735, 0.78, "timber", (0.3, 0.215, 0.13), 0.006, 0.12)
    for sx in (-0.36, 0.36):                                                                       # cast cheeks
        bx(g, sx - 0.03, sx + 0.03, -0.17, 0.17, 0.78, 1.42, "iron", iron, 0.01, 0.3)
        bx(g, sx - 0.034, sx + 0.034, -0.2, 0.2, 0.78, 0.83, "iron", iron, 0.008, 0.3)
        bx(g, sx - 0.034, sx + 0.034, -0.2, 0.2, 1.38, 1.44, "iron", iron, 0.008, 0.3)
    bx(g, -0.36, 0.36, -0.14, 0.14, 1.44, 1.48, "iron", iron, 0.006, 0.3)
    for zc, r in ((0.93, 0.072), (1.1, 0.072)):
        b = Geo(seed + 5)
        lt(b, 0, 0, [(0, -0.36), (r, -0.36), (r, 0.36), (0, 0.36)], "timber", tone(rng, (0.3, 0.22, 0.13), 0.08), 16, 0.3)
        merge(g, b, ry(math.pi / 2), (0.0, 0.0, zc))
    g.tube([(-0.40, 0, 0.93), (0.58, 0, 0.93)], 0.017, "iron", iron, 8, 0.3)
    g.tube([(-0.40, 0, 1.1), (0.40, 0, 1.1)], 0.017, "iron", iron, 8, 0.3)
    g.tube([(0, 0, 1.48), (0, 0, 1.25)], 0.021, "iron", iron, 8, 0.3)                          # the pressure screw
    b = Geo(seed + 6)
    lt(b, 0, 0, [(0, 0), (0.09, 0), (0.09, 0.016), (0, 0.016)], "iron", iron, 18, 0.3)
    merge(g, b, None, (0, 0, 1.46))
    g.tube([(-0.12, 0, 1.49), (0.12, 0, 1.49)], 0.011, "iron", iron, 6, 0.3)
    sweep = Geo(seed + 7)                                                                          # the flywheel
    sweep_circle(sweep, 0.27, 0, 0.03, 0.022, 40, "iron", iron, 0.3)
    for k in range(6):
        a = k * math.pi / 3
        sweep.tube([(0.06 * math.cos(a), 0.06 * math.sin(a), 0), (0.265 * math.cos(a), 0.265 * math.sin(a), 0)], 0.011, "iron", iron, 6, 0.3)
    lt(sweep, 0, 0, [(0, -0.03), (0.06, -0.03), (0.06, 0.05), (0.03, 0.06), (0, 0.06)], "iron", iron, 14, 0.3)
    sweep.tube([(0.27, 0, 0.0), (0.27, 0, 0.12), (0.27, 0.0, 0.2)], 0.012, "timber", (0.2, 0.13, 0.07), 6, 0.3)
    merge(g, sweep, ry(math.pi / 2) @ rz(0.0), (0.51, 0, 0.93))
    return g


def pump(seed):
    rng, g = np.random.default_rng(seed), Geo(seed)
    iron = (0.03, 0.034, 0.032)
    lt(g, 0, 0, [(0.0, 0.0), (0.17, 0.0), (0.17, 0.03), (0.13, 0.06), (0.105, 0.12), (0.095, 0.3), (0.088, 0.7), (0.09, 0.78), (0.115, 0.8), (0.115, 0.84), (0.09, 0.86), (0.075, 0.9), (0.08, 0.95), (0.06, 0.99), (0.0, 1.0)], "iron", iron, 20, (lambda V: 0.2 + 0.3 * np.clip(1 - V[:, 2] / 0.3, 0, 1)), 0.16)
    g.tube([(0.08, 0, 0.62), (0.2, 0, 0.64), (0.32, 0, 0.62), (0.42, 0, 0.56), (0.45, 0, 0.5)], np.linspace(0.036, 0.024, 5), "iron", iron, 12, 0.3)
    bx(g, -0.07, 0.07, -0.015, 0.015, 0.93, 1.02, "iron", iron, 0.006, 0.3)
    bx(g, -0.07, 0.07, -0.045, -0.02, 0.94, 0.99, "iron", iron, 0.006, 0.3)
    bx(g, -0.07, 0.07, 0.02, 0.045, 0.94, 0.99, "iron", iron, 0.006, 0.3)
    g.tube([(0.09, 0, 1.03), (-0.1, 0, 0.99), (-0.55, 0, 0.84), (-0.66, 0, 0.8)], np.linspace(0.016, 0.011, 4), "iron", iron, 8, 0.3)
    b = Geo(seed + 3)
    lt(b, 0, 0, [(0.0, -0.04), (0.03, -0.035), (0.045, 0), (0.03, 0.035), (0, 0.04)], "iron", iron, 12, 0.3)
    merge(g, b, None, (0.09, 0, 1.05))
    lt(g, -0.66, 0, [(0.0, 0.7), (0.025, 0.72), (0.03, 0.8), (0.0, 0.84)], "iron", iron, 10, 0.3)
    return g


def trough(seed):
    rng, g = np.random.default_rng(seed), Geo(seed)
    st_c = np.array((0.34, 0.32, 0.28))
    L, W, H = 1.2, 0.5, 0.34
    n0 = len(g.v)
    g.box(LF, [(-W / 2, W / 2, 0.0, 0.1, -L / 2, L / 2), (-W / 2, W / 2, 0.1, H, -L / 2, -L / 2 + 0.1), (-W / 2, W / 2, 0.1, H, L / 2 - 0.1, L / 2),
               (-W / 2, -W / 2 + 0.08, 0.1, H, -L / 2 + 0.1, L / 2 - 0.1), (W / 2 - 0.08, W / 2, 0.1, H, -L / 2 + 0.1, L / 2 - 0.1)], "stone", st_c, 0.012, 0.2)
    fixsoot(g, n0, lambda V: 0.18 + 0.5 * np.clip(1 - V[:, 2] / 0.2, 0, 1))
    prism(g, [(-L / 2 + 0.1, -W / 2 + 0.08), (L / 2 - 0.1, -W / 2 + 0.08), (L / 2 - 0.1, W / 2 - 0.08), (-L / 2 + 0.1, W / 2 - 0.08)], 0.2, 0.205, "water", (0.01, 0.012, 0.01), 0.0)
    prism(g, [(-L / 2 + 0.1, -W / 2 + 0.08), (L / 2 - 0.1, -W / 2 + 0.08), (L / 2 - 0.1, -W / 2 + 0.11), (-L / 2 + 0.1, -W / 2 + 0.11)], 0.1, 0.24, "paint", (0.03, 0.06, 0.02), 0.5)
    return g


def ashbin(seed, lid=True):
    rng, g = np.random.default_rng(seed), Geo(seed)
    k, h = 26, 0.64
    zs = np.array([0, 0.012, 0.03, 0.09, 0.1, 0.2, 0.21, 0.3, 0.31, 0.4, 0.41, 0.5, 0.51, 0.58, 0.6, 0.625, h])
    rr = np.array([0.205, 0.215, 0.22, 0.222, 0.231, 0.231, 0.222, 0.222, 0.231, 0.231, 0.222, 0.222, 0.231, 0.231, 0.236, 0.236, 0.232])
    th = np.linspace(0, 2 * np.pi, k, endpoint=False)
    sec = np.zeros((len(zs), k, 3))
    for i, (z, r) in enumerate(zip(zs, rr)):
        d = 1 + 0.022 * np.sin(2 * th + seed) * z + 0.018 * (vn(th * 1.2 + seed, np.full(k, z * 5), seed) - 0.5)
        sec[i] = np.stack([r * d * np.cos(th), r * d * np.sin(th), z + 0 * th], 1)
    sec[0, :, :2] *= 0.0 + 1.0
    loft(g, sec, "iron", (0.13, 0.135, 0.13), (lambda V: 0.35 + 0.35 * np.clip(1 - V[:, 2] / 0.3, 0, 1)), caps=(True, False))
    if lid:
        lz = np.array([0.0, 0.01, 0.045, 0.075, 0.085])
        lr = np.array([0.248, 0.25, 0.2, 0.09, 0.0])
        ls = np.zeros((5, k, 3))
        for i in range(5):
            ls[i] = np.stack([lr[i] * np.cos(th), lr[i] * np.sin(th), h + 0.0 + lz[i] + 0 * th], 1)
        loft(g, ls, "iron", (0.14, 0.14, 0.135), 0.4, caps=(True, True))
        lt(g, 0, 0, [(0.0, h + 0.082), (0.018, h + 0.085), (0.02, h + 0.1), (0.0, h + 0.105)], "iron", (0.1, 0.1, 0.1), 10, 0.3)
    for y in (-1, 1):
        ang = np.linspace(-0.9, 0.9, 10)
        pts = np.stack([0.0 * ang + 0.0, y * (0.232 + 0.035 * np.cos(ang * 1.2)), 0.5 + 0.045 * np.sin(ang)], 1)
        pts[:, 0] = 0.0
        g.tube(pts, 0.006, "iron", (0.08, 0.08, 0.08), 5, 0.3)
    return g


def wheel(seed, R=0.46):
    rng, g = np.random.default_rng(seed), Geo(seed)
    wd, iron = tone(rng, (0.2, 0.13, 0.07), 0.1), (0.04, 0.036, 0.032)
    w = Geo(seed + 1)
    sweep_circle(w, R - 0.075, 0, 0.065, 0.062, 48, "timber", wd, 0.3)               # felloes (rim), axis z
    sweep_circle(w, R - 0.013, 0, 0.056, 0.013, 48, "iron", iron, 0.4)               # the iron tyre
    for k in range(12):
        a = k * math.pi / 6 + rng.normal(0, 0.01)
        w.tube([(0.07 * math.cos(a), 0.07 * math.sin(a), 0), (0.2 * math.cos(a), 0.2 * math.sin(a), 0), ((R - 0.07) * math.cos(a), (R - 0.07) * math.sin(a), 0)], np.array([0.024, 0.019, 0.015]), "timber", tone(rng, wd, 0.08), 6, 0.3)
    lt(w, 0, 0, [(0.0, -0.1), (0.052, -0.1), (0.07, -0.08), (0.078, -0.03), (0.078, 0.03), (0.07, 0.08), (0.052, 0.1), (0.0, 0.1)], "timber", tone(rng, wd, 0.08), 18, 0.3)
    for z in (-0.095, 0.095):
        sweep_circle(w, 0.054, z, 0.014, 0.012, 20, "iron", iron, 0.3)
    merge(g, w, ry(math.pi / 2))                                                               # axis now along x; plane y-z
    return g


def ladder(seed, L=2.3, W=0.36):
    rng, g = np.random.default_rng(seed), Geo(seed)
    wd = (0.2, 0.14, 0.08)
    for y in (-W / 2, W / 2):
        bx(g, -0.02, 0.02, y - 0.022, y + 0.022, 0.0, L, "timber", tone(rng, wd, 0.1), 0.004, 0.25)
    for k in range(8):
        z = 0.2 + k * (L - 0.4) / 7
        g.tube([(0.0, -W / 2, z), (0.0, W / 2, z)], 0.013, "timber", tone(rng, wd, 0.12), 6, 0.25)
    return g


def hook(seed):
    g = Geo(seed)
    c = (0.04, 0.036, 0.032)
    bx(g, 0.0, 0.007, -0.03, 0.03, -0.05, 0.05, "iron", c, 0.002, 0.3)
    g.tube([(0.007, 0, 0.0), (0.09, 0, 0.0), (0.11, 0, 0.012), (0.118, 0, 0.04), (0.108, 0, 0.065)], 0.011, "iron", c, 6, 0.3)
    return g


def scraper(seed):
    g, rng = Geo(seed), np.random.default_rng(seed)
    c = (0.035, 0.032, 0.03)
    bx(g, -0.07, 0.07, -0.19, 0.19, 0.0, 0.016, "iron", c, 0.004, 0.4)
    for y in (-0.15, 0.15):
        bx(g, -0.012, 0.012, y - 0.012, y + 0.012, 0.016, 0.27, "iron", c, 0.003, 0.3)
        g.tube([(0.0, y, 0.27), (0.0, y, 0.285)], 0.014, "iron", c, 6, 0.3)
    bx(g, -0.035, 0.035, -0.17, 0.17, 0.18, 0.2, "iron", c, 0.003, 0.3)
    bx(g, -0.003, 0.003, -0.17, 0.17, 0.2, 0.245, "iron", c, 0.0015, 0.3)
    return g


def coalplate(seed):
    g = Geo(seed)
    c = (0.04, 0.037, 0.034)
    lt(g, 0, 0, [(0.0, 0.0), (0.155, 0.0), (0.155, 0.012), (0.14, 0.014), (0.0, 0.014)], "iron", c, 28, 0.35)
    for k in range(10):
        a = 2 * math.pi * k / 10
        lt(g, 0.09 * math.cos(a), 0.09 * math.sin(a), [(0.0, 0.014), (0.012, 0.014), (0.012, 0.018), (0.0, 0.0185)], "iron", c, 8, 0.3)
    lt(g, 0, 0, [(0.0, 0.014), (0.03, 0.014), (0.03, 0.019), (0.0, 0.019)], "iron", c, 12, 0.3)
    sweep_circle(g, 0.155, 0.006, 0.012, 0.018, 28, "iron", (0.12, 0.1, 0.09), 0.3)             # a lead ring round it
    return g


def grating(seed):
    g = Geo(seed)
    c = (0.04, 0.036, 0.032)
    L, W = 0.64, 0.3
    bx(g, -L / 2, L / 2, -W / 2, -W / 2 + 0.035, 0.0, 0.05, "iron", c, 0.004, 0.4)
    bx(g, -L / 2, L / 2, W / 2 - 0.035, W / 2, 0.0, 0.05, "iron", c, 0.004, 0.4)
    bx(g, -L / 2, -L / 2 + 0.035, -W / 2, W / 2, 0.0, 0.05, "iron", c, 0.004, 0.4)
    bx(g, L / 2 - 0.035, L / 2, -W / 2, W / 2, 0.0, 0.05, "iron", c, 0.004, 0.4)
    n = 9
    for k in range(n):
        x = -L / 2 + 0.06 + k * (L - 0.12) / (n - 1)
        bx(g, x - 0.011, x + 0.011, -W / 2 + 0.03, W / 2 - 0.03, 0.0, 0.05, "iron", c, 0.003, 0.4)
    bx(g, -L / 2 + 0.03, L / 2 - 0.03, -W / 2 + 0.03, W / 2 - 0.03, -0.02, 0.0, "paint", (0.004, 0.004, 0.004), 0.001, 0.8)
    return g


def doorstep(seed):
    g, rng = Geo(seed), np.random.default_rng(seed)
    bx(g, 0.0, 0.42, -0.58, 0.58, 0.0, 0.1, "stone", (0.5, 0.46, 0.4), 0.012, (lambda V: 0.03 + 0.15 * np.clip(1 - V[:, 2] / 0.1, 0, 1)))
    for k in range(7):                                                                           # scrub marks: wet pale arcs
        y = -0.5 + k * 0.17 + rng.normal(0, 0.02)
        bx(g, 0.02, 0.4, y, y + 0.012, 0.1, 0.1012, "plaster", (0.62, 0.58, 0.5), 0.0003, 0.0)
    b = Geo(seed + 1)                                                                            # the enamel basin
    lt(b, 0, 0, [(0.0, 0.0), (0.075, 0.0), (0.1, 0.015), (0.155, 0.07), (0.168, 0.09), (0.16, 0.092), (0.15, 0.08), (0.0, 0.016)], "paint", (0.28, 0.3, 0.32), 28, 0.15)
    lt(b, 0, 0, [(0.145, 0.082), (0.152, 0.084), (0.14, 0.05), (0.0, 0.046)], "water", (0.01, 0.012, 0.01), 18, 0.0)
    merge(g, b, None, (0.22, -0.15, 0.1))
    br = Geo(seed + 2)                                                                           # scrubbing brush
    bx(br, -0.04, 0.04, -0.1, 0.1, 0.012, 0.045, "timber", (0.3, 0.22, 0.13), 0.01, 0.25)
    bx(br, -0.032, 0.032, -0.09, 0.09, 0.0, 0.014, "plaster", (0.35, 0.3, 0.2), 0.004, 0.4)
    merge(g, br, rz(0.5), (0.2, 0.3, 0.1))
    return g


def ashheap(cx, cy, r, seed):
    """A tipped heap of ashes: low, lopsided, pale where it is dry and dark where the rain has got in, cinders and crocks all through it."""
    rng, g = np.random.default_rng(seed), Geo(seed)
    nu, nv = 46, 84
    q, a = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 2 * np.pi, nv), indexing="ij")
    edge = r * (0.80 + 0.42 * vn(np.cos(a) * 1.3 + 4, np.sin(a) * 1.3 + 4, seed) + 0.10 * vn(np.cos(a) * 5 + 9, np.sin(a) * 5 + 9, seed + 1))
    X, Y = cx + edge * q * np.cos(a), cy + edge * q * np.sin(a) * 0.82
    bump = lambda x, y: 0.5 * vn(x * 5, y * 5, seed) + 0.28 * vn(x * 13, y * 13, seed + 2) + 0.16 * vn(x * 34, y * 34, seed + 3) + 0.06 * vn(x * 80, y * 80, seed + 4)

    def high(x, y, q_):
        """The heap above the ground: two tips run together, slopes at the angle loose ash lies at, the foot thinned out to nothing."""
        h = np.maximum(0.27 * np.clip(1 - np.hypot(x - cx + 0.10 * r, y - cy - 0.06 * r) / (0.86 * r), 0, 1) ** 1.12, 0.19 * np.clip(1 - np.hypot(x - cx - 0.34 * r, y - cy + 0.16 * r) / (0.60 * r), 0, 1) ** 1.05)
        return h * (0.72 + 0.56 * bump(x, y)) + 0.030 * bump(x * 1.7, y * 1.7) * np.clip(1 - q_, 0, 1) ** 0.5
    G0 = np.vectorize(gz)(X, Y)
    Z = G0 + 0.002 + high(X, Y, q)
    damp = np.clip(1.7 * vn(X * 3.1 + 2, Y * 3.1, seed + 6) - 0.45 + 0.5 * q, 0, 1)[..., None]
    fleck = (vn(X * 60, Y * 60, seed + 7) - 0.5)[..., None]
    C = np.clip((np.array((0.200, 0.190, 0.172)) * (1 - damp) + np.array((0.060, 0.055, 0.050)) * damp) * (1 + 0.7 * fleck), 0.01, 1)
    g.grid(np.stack([X, Y, Z], -1)[::-1], "plaster", C[::-1], 0.35)
    for n in range(620):                                                                         # cinders, clinker, burnt coal
        a_, q_ = rng.uniform(0, 6.283), rng.uniform(0, 1) ** 0.6 * 1.12
        k = int(a_ / 6.283 * (nv - 1))
        x, y = cx + edge[0, k] * q_ * math.cos(a_), cy + edge[0, k] * q_ * math.sin(a_) * 0.82
        z = gz(x, y) + (float(high(np.array(x), np.array(y), np.array(min(q_, 1.0)))) if q_ < 1 else 0.0)
        s_ = 0.004 + 0.019 * rng.random() ** 2.6
        D = rng.normal(size=(8, 3))
        D = D / np.linalg.norm(D, axis=1, keepdims=True) * s_ * rng.uniform(0.65, 1.15, (8, 1)) * np.array((1, 1, 0.75))
        T_ = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 4, 2), (2, 5, 3), (3, 6, 1), (4, 5, 2), (5, 6, 3), (6, 4, 1), (4, 7, 5), (5, 7, 6), (6, 7, 4)])
        D = D[np.argsort(D[:, 2])]
        g.add(D + (x, y, z + 0.35 * s_), T_, "slate", tone(rng, (0.045, 0.040, 0.037) if rng.random() < 0.75 else (0.17, 0.085, 0.050), 0.35), 0.5)
    for n in range(11):                                                                          # broken crocks, curved as they broke
        a_, q_ = rng.uniform(0, 6.283), rng.uniform(0.15, 0.9)
        k = int(a_ / 6.283 * (nv - 1))
        x, y = cx + edge[0, k] * q_ * math.cos(a_), cy + edge[0, k] * q_ * math.sin(a_) * 0.82
        z = gz(x, y) + float(high(np.array(x), np.array(y), np.array(q_)))
        w_, R_ = rng.uniform(0.022, 0.050), rz(rng.uniform(0, 6)) @ rx(rng.uniform(-0.7, 0.7)) @ ry(rng.uniform(-0.6, 0.6))
        uu, vv = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 6), indexing="ij")
        uu = uu * (0.75 + 0.25 * vv * rng.uniform(-1, 1))
        for t_ in (0.0, 0.0045):
            S_ = np.stack([uu * w_, vv * w_ * 0.7, -0.35 * w_ * uu ** 2 + t_], -1)
            S_ = S_ @ R_.T + (x, y, z + 0.004)
            g.grid(S_ if t_ else S_[::-1], "plaster", tone(rng, (0.42, 0.38, 0.30), 0.2) if n % 3 else tone(rng, (0.20, 0.085, 0.045), 0.2), 0.3)
    return core.link(S["col"], PRE + "AshHeap", mesh_of(g, "AshHeap", 60.0))


def stillage(seed, nb=3):
    rng, g = np.random.default_rng(seed), Geo(seed)
    wd = (0.22, 0.15, 0.08)
    pitch, ba = 0.86, 0.25
    Ltot = nb * pitch
    for y in (-0.2, 0.2):
        bx(g, -Ltot / 2, Ltot / 2, y - 0.045, y + 0.045, 0.0, 0.09, "timber", tone(rng, wd, 0.1), 0.006, MUD)
    zc = None
    for k in range(nb):
        cx = -Ltot / 2 + pitch * (k + 0.5)
        h_, rb_, re_ = 0.80, 0.25, 0.21
        r_at = re_ + (rb_ - re_) * (1 - (2 * (0.5 + ba / h_) - 1) ** 2)
        for dx in (-ba, ba):
            bx(g, cx + dx - 0.045, cx + dx + 0.045, -0.3, 0.3, 0.09, 0.17, "timber", tone(rng, wd, 0.1), 0.006, MUD)
        zc = 0.17 + r_at
        b = barrel(seed * 10 + k, h=h_, rb=rb_, re=re_, n=16, hoop_z=(0.04, 0.12, 0.26, 0.54, 0.68, 0.76))
        merge(g, b, ry(math.pi / 2) @ rz(rng.uniform(0, 6.28)), (cx - h_ / 2, 0.0, zc + 0.0))
        for dx in (-ba, ba):
            for sy in (-1, 1):                                                                   # chocks nailed to each bearer
                bx(g, cx + dx - 0.04, cx + dx + 0.04, min(sy * 0.165, sy * 0.235), max(sy * 0.165, sy * 0.235), 0.17, 0.232, "timber", tone(rng, wd, 0.1), 0.01, MUD)
    return g, Ltot


# ------------------------------------------------------------------------------------------------ ground layout
def sec_ground():
    sp = S["spec"]
    rng = np.random.default_rng(55)
    DN, DS, CW = Fc(0, 84.5, 0, -1), Fc(0, 76.5, 0, 1), Fc(58.0, 0, 1, 0)
    CourtW, CourtE, CourtN = Fc(31.3, 0, 1, 0), Fc(36.4, 0, -1, 0), Fc(0, 100.5, 0, -1)
    # ---- barrels: the stillage by the Britannia, uprights beside it
    g, Lt = stillage(7, 3)
    m = mesh_of(g, "Stillage")
    on_wall(m, "Stillage", DN, 53.3, 0.12, Rl=rz(math.pi / 2), contacts=[(sx * (Lt / 2 - 0.05), sy, 0.0) for sx in (-1, 1) for sy in (-0.2, 0.2)], kind="stillage")
    ups = [barrel(21 + i, h=0.80 + 0.03 * i, rb=0.25 + 0.01 * i, re=0.21 + 0.005 * i, wood=tuple(np.array((0.2, 0.125, 0.07)) * (0.8 + 0.3 * i))) for i in range(4)]
    um = [mesh_of(b, f"BarrelU{i}") for i, b in enumerate(ups)]
    for i, (x, v) in enumerate(((55.55, 0), (56.2, 1))):
        on_wall(um[v], f"Barrel{i}", DN, x, 0.1, contacts=barrel_contacts(0.19), kind="barrel", turn=rng.uniform(0, 6))
    on_wall(um[2], "BarrelArch", DN, 32.35, 0.03, contacts=barrel_contacts(0.19), kind="barrel", turn=rng.uniform(0, 6))
    on_wall(um[3], "BarrelCW", CW, 88.6, 0.13, contacts=barrel_contacts(0.19), kind="barrel", turn=1.0)
    # ---- crates
    cr = [crate(31, text=("CHEESE", "W. HOPKINS")), crate(32, 0.58, 0.38, 0.30, "slat", ("APPLES", "No 14")), crate(33, 0.7, 0.44, 0.5, "tea", ("TEA", "LIVERPOOL")), crate(34, 0.5, 0.36, 0.28, "box", ("SOAP", "No 7"))]
    cm = [mesh_of(c, f"Crate{i}") for i, c in enumerate(cr)]
    cdim = [(0.62, 0.40), (0.58, 0.38), (0.7, 0.44), (0.5, 0.36)]
    for nm, fc, a, v, gap, turn in (("Dn4", DN, 44.5, 2, 0.13, 0.0), ("Arch", DN, 31.55, 0, 0.03, 0.0), ("Ds1", DS, -47.5, 1, 0.03, 0.0), ("Ds2", DS, -39.4, 3, 0.03, 0.0), ("Cw", CW, 61.6, 0, 0.13, 0.0)):
        w_, d_ = cdim[v]
        on_wall(cm[v], "Crate" + nm, fc, a, gap, contacts=[(sx * w_ * 0.42, sy * d_ * 0.42, 0.0) for sx in (-1, 1) for sy in (-1, 1)], kind="crate", turn=turn)
    # a stack: a second crate squarely on the first, a little turned
    sk = Geo(41)
    merge(sk, crate(35, 0.6, 0.4, 0.34, "tea", ("14 LB", "TEA")))
    merge(sk, crate(36, 0.56, 0.38, 0.3, "slat", ("RAISINS", "No 3")), rz(0.07), (0.01, 0.005, 0.362))
    on_wall(mesh_of(sk, "CrateStack"), "CrateStack", DS, -28.4, 0.03, contacts=[(sx * 0.25, sy * 0.17, 0.0) for sx in (-1, 1) for sy in (-1, 1)], kind="crate stack")
    # ---- sacks
    sks = [sack(60 + i, col=c, lean=l, soot=s, coal=cl) for i, (c, l, s, cl) in enumerate(
        ((np.array((0.42, 0.33, 0.2)), 0.07, 0.2, False), (np.array((0.5, 0.45, 0.36)), -0.04, 0.15, False), (np.array((0.03, 0.03, 0.028)), 0.08, 0.7, True), (np.array((0.035, 0.033, 0.03)), 0.0, 0.7, True), (np.array((0.38, 0.3, 0.19)), 0.06, 0.3, False)))]
    smm = [mesh_of(s_, f"Sack{i}") for i, s_ in enumerate(sks)]
    for nm, fc, a, v, gap, turn in (("A", DN, 30.0, 0, 0.02, 0.0), ("B", DN, 40.2, 4, 0.13, 0.0), ("C", DS, -39.0, 2, 0.03, 0.0), ("D", DS, -38.3, 3, 0.03, 0.0), ("E", CW, 72.6, 1, 0.13, 0.0), ("F", CourtE, -95.55, 2, 0.02, 0.0), ("G", CourtE, -96.2, 3, 0.02, 0.0)):
        # the sack leans toward +x of its mesh (the wall); face the wall by turning it half round
        on_wall(smm[v], "Sack" + nm, fc, a, gap, contacts=contacts_ring(0.19, 8), kind="sack", Rl=rz(math.pi + turn), sink=0.004)
    # ---- buckets
    bs = [mesh_of(bucket(70, wood=False, water=True), "Bucket0"), mesh_of(bucket(71, wood=True), "Bucket1"), mesh_of(bucket(72, wood=False), "Bucket2")]
    for nm, fc, a, v, gap in (("A", DN, 42.4, 1, 0.05), ("B", DS, -35.4, 0, 0.05), ("C", CourtN, 32.3, 2, 0.45)):
        on_wall(bs[v], "Bucket" + nm, fc, a, gap, contacts=contacts_ring(0.13, 8), kind="bucket", turn=rng.uniform(0, 6))
    # ---- the broken chair, the handcart wheel against the wall, an ash bin
    on_wall(mesh_of(chair(81), "Chair"), "Chair", DS, -34.0, 0.04, contacts=[(sx * 0.17, sy * 0.17, 0.0) for sx in (-1, 1) for sy in (-1, 1)], kind="chair", Rl=rz(0.2))
    wm = mesh_of(wheel(82), "Wheel")
    th = math.radians(13)
    Rl = ry(-th)
    on_wall(wm, "Wheel", DN, 23.7, 0.012, Rl=Rl, contacts=[(sx, 0, -0.46) for sx in (-0.02, 0.02)], kind="wheel", sink=0.003)
    on_wall(mesh_of(ashbin(83), "Bin"), "Bin", DS, -44.8, 0.03, contacts=contacts_ring(0.2, 8), kind="bin", turn=1.0)
    # ---- ladder resting on two hooks, against the wall under the cornice of a house
    lm, hm = mesh_of(ladder(84), "Ladder"), mesh_of(hook(85), "Hook")
    # ---- the court
    pm = mesh_of(pump(86), "Pump")
    on_wall(pm, "Pump", CourtN, 33.6, 0.14, Rl=rz(-math.pi / 2), contacts=contacts_ring(0.15, 8), kind="pump")
    on_wall(mesh_of(trough(87), "Trough"), "Trough", CourtN, 32.7, 0.01, contacts=[(sx * 0.55, sy * 0.2, 0.0) for sx in (-1, 1) for sy in (-1, 1)], kind="trough", Rl=rz(math.pi / 2))
    on_wall(mesh_of(ashbin(88, lid=True), "BinCourt"), "BinCourt", CourtN, 36.05, 0.02, contacts=contacts_ring(0.2, 8), kind="bin", turn=2.0)
    on_wall(mesh_of(doorstep(89), "Doorstep"), "Doorstep", CourtN, 35.05, 0.0, contacts=[(sx * 0.4 + 0.2, sy * 0.55, 0.0) for sx in (-0.5, 0.5) for sy in (-1, 1)], kind="doorstep", sink=0.002)
    on_wall(mesh_of(mangle(90), "Mangle"), "Mangle", CourtW, 96.9, 0.2, contacts=[(sx * 0.43, sy * 0.24, 0.0) for sx in (-1, 1) for sy in (-1, 1)], kind="mangle", Rl=rz(math.pi / 2))
    on_wall(mesh_of(chair(91), "Chair2"), "ChairCourt", CourtW, 94.9, 0.05, contacts=[(sx * 0.17, sy * 0.17, 0.0) for sx in (-1, 1) for sy in (-1, 1)], kind="chair", Rl=rz(3.3))
    ashheap(35.65, 93.55, 0.62, 92)
    # ---- scrapers at four doors, coal plates in the pavements, gratings in the gutters
    scm = mesh_of(scraper(95), "Scraper")
    for nm, fc, a in (("DN2", DN, 36.45), ("DN1", DN, 28.78), ("DS2", DS, -37.85), ("DS1", DS, -42.65)):
        on_wall(scm, "Scraper" + nm, fc, a, 0.34, contacts=[(sx * 0.06, sy * 0.17, 0.0) for sx in (-1, 1) for sy in (-1, 1)], kind="boot scraper", sink=0.003)
    cpm = mesh_of(coalplate(96), "CoalPlate")
    for i, (fc, a, d) in enumerate(((DN, 31.0, 0.7), (DN, 37.6, 0.62), (DN, 45.2, 0.7), (DS, -29.5, 0.65), (DS, -45.0, 0.6))):
        x, y = fc.pt(a, d)
        put(cpm, f"CoalPlate{i}", x, y, rng.uniform(0, 6), contacts=contacts_ring(0.14, 8), sink=0.008, kind="coal plate")
    gm = mesh_of(grating(97), "Grating")
    for i, (x, y, yaw) in enumerate(((38.6, 82.84, 0.0), (50.6, 78.16, 0.0), (26.5, 78.16, 0.0), (13.4, 82.84, 0.0), (61.15, 72.2, math.pi / 2), (61.15, 92.0, math.pi / 2), (71.86, 78.8, math.pi / 2), (71.86, 63.4, math.pi / 2))):
        put(gm, f"Grating{i}", x, y, yaw, contacts=[(sx * 0.3, sy * 0.13, 0.0) for sx in (-1, 1) for sy in (-1, 1)], sink=0.006, kind="grating")


SECTIONS += [("ground", sec_ground)]


# ------------------------------------------------------------------------------------------------ shop goods on rails
st._MAKE["_copper"] = lambda: mats.plain("MAT_wc2_dressing_copper", (0.5, 0.2, 0.08), 0.32, 1.0)
IRON = (0.03, 0.028, 0.026)


def shook(g, drop=0.09):
    """An S-hook over a rail whose centre is the mesh origin; its eye is at z = -drop."""
    pts = [(0.012, 0, -0.045), (0.016, 0, -0.012), (0.0, 0, 0.0155), (-0.016, 0, -0.012), (-0.016, 0, -0.05), (-0.008, 0, -drop + 0.01), (0.002, 0, -drop), (0.01, 0, -drop + 0.012)]
    g.tube(pts, 0.0028, "iron", IRON, 5, 0.3)


def ham(seed, wrapped=False):
    """A cured leg hung by the shank: thick and flat-sided at the butt, narrowing to the hock, dark dry rind over yellow fat, or tied up in muslin."""
    rng, g = np.random.default_rng(seed), Geo(seed)
    shook(g)
    nu, nv = 54, 48
    L = rng.uniform(0.47, 0.56)
    t, a = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 2 * np.pi, nv), indexing="ij")     # 0 at the hock, 1 at the butt
    r = np.interp(t, (0, 0.03, 0.12, 0.22, 0.36, 0.52, 0.68, 0.82, 0.92, 0.975, 1.0), (0.010, 0.023, 0.025, 0.030, 0.052, 0.088, 0.112, 0.116, 0.098, 0.060, 0.004))
    r = r * (1 + 0.10 * np.cos(a - 0.6) * t + 0.07 * np.cos(2 * a + 0.8) * t)                   # the round of the thigh on one side
    lump = vn(np.cos(a) * 1.6 + 7, np.sin(a) * 1.6 + t * 5, seed) - 0.5
    fine = vn(np.cos(a) * 9 + 3, np.sin(a) * 9 + t * 30, seed + 1) - 0.5
    x0, y0 = 0.035 * np.sin(t * 2.6), -0.020 * t ** 2
    z = -0.15 - L * t
    if wrapped:
        pl = np.cos(a * 13 + 2.2 * lump + 1.5 * np.sin(t * 5))
        r = r * 1.05 + 0.0055 * pl * np.exp(-((t - 0.16) / 0.16) ** 2) + 0.0020 * pl * t + 0.006 * lump + 0.0010 * fine
        base = np.array((0.33, 0.275, 0.185))
        C = base * (1 + 0.30 * lump[..., None] + 0.18 * fine[..., None])
        C = C * (1 - 0.55 * np.clip((vn(a * 1.1, t * 4, seed + 4) - 0.58) * 4, 0, 1)[..., None] * np.array((0.6, 0.85, 1.0)))    # grease coming through
    else:
        r = r + 0.014 * lump * np.sqrt(t) + 0.0022 * fine
        rind, fat, lean = np.array((0.085, 0.036, 0.018)), np.array((0.30, 0.19, 0.085)), np.array((0.075, 0.016, 0.013))
        f_ = np.clip((np.cos(a - 2.4) - 0.15 + 0.9 * lump) * 3, 0, 1)[..., None] * np.clip((t - 0.34) * 4, 0, 1)[..., None]
        m_ = np.clip((np.cos(a - 2.4) - 0.62 + 0.5 * lump) * 6, 0, 1)[..., None] * np.clip((t - 0.50) * 5, 0, 1)[..., None]
        C = (rind * (1 - f_) + fat * f_) * (1 - m_) + lean * m_
        C = C * (1 + 0.5 * lump[..., None] + 0.45 * fine[..., None])
    ties = (0.13,) + ((0.40, 0.56, 0.71, 0.85) if wrapped else (0.17,))
    for tt in ties:                                                                              # the string bites in
        r = r - (0.006 if wrapped else 0.003) * np.exp(-((t - tt) / 0.012) ** 2)
    P = np.stack([x0 + r * np.cos(a), y0 + r * np.sin(a), z], -1)
    g.grid(P[::-1], "cloth" if wrapped else "plaster", np.clip(C, 0.004, 1)[::-1], 0.25)
    for tt in ties:
        k = int(round(tt * (nu - 1)))
        ring = P[k] + 0.0016 * np.stack([np.cos(a[k]), np.sin(a[k]), 0 * a[k]], -1)
        g.tube(ring, 0.0021, "cloth", (0.21, 0.16, 0.085), 5, 0.2)
    if wrapped:
        for a0 in (0.4, 0.4 + np.pi / 2, 0.4 + np.pi, 0.4 + 1.5 * np.pi):                        # and runs down it between the hoops
            k = int(a0 / (2 * np.pi) * (nv - 1))
            g.tube(P[7:-2, k] + 0.0016 * np.array((math.cos(a0), math.sin(a0), 0)), 0.0019, "cloth", (0.21, 0.16, 0.085), 5, 0.2)
    k = int(round(0.13 * (nu - 1)))
    for s_ in (0, nv // 2):
        q_ = P[k, s_]
        g.tube([(0.002, 0, -0.092), (0.5 * q_[0] + 0.004, 0.5 * q_[1], -0.125), tuple(q_)], 0.0021, "cloth", (0.21, 0.16, 0.085), 5, 0.2)
    return g


def sausages(seed):
    rng, g = np.random.default_rng(seed), Geo(seed)
    shook(g)
    t = np.linspace(0, 1, 40)
    path = np.stack([0.0 * t, 0.5 * t, -0.09 - 0.13 * np.sin(np.pi * t)], 1)
    r = 0.019 * (0.62 + 0.38 * np.abs(np.sin(np.pi * t * 6)) ** 0.5)
    r[:2] = r[-2:] = 0.004
    g.tube(path, r, "paint", tone(rng, (0.26, 0.1, 0.06), 0.1), 8, 0.3)
    g2 = Geo(seed + 1)
    shook(g2)
    merge(g, g2, None, (0, 0.5, 0.0))
    return g


def boot(rng, wd=(0.025, 0.018, 0.014)):
    g = Geo(int(rng.integers(1, 1e6)))
    k = 16
    th = np.linspace(0, 2 * np.pi, k, endpoint=False)
    stations = [(-0.065, 0.03, 0.045, 0.052), (-0.04, 0.04, 0.05, 0.05), (0.04, 0.038, 0.036, 0.046), (0.11, 0.046, 0.038, 0.044), (0.18, 0.042, 0.032, 0.038), (0.24, 0.03, 0.024, 0.032), (0.275, 0.012, 0.014, 0.028)]
    sec = np.array([np.stack([x + 0 * th, ry_ * np.cos(th), cz + rz_ * np.sin(th)], 1) for x, ry_, rz_, cz in stations])
    loft(g, sec, "paint", wd, 0.25)
    zs = [0.08, 0.14, 0.22, 0.29, 0.335]
    rr = [(0.042, 0.04), (0.036, 0.036), (0.034, 0.036), (0.037, 0.039), (0.041, 0.043)]
    sh = np.array([np.stack([-0.03 + rx_ * np.cos(th), ry_ * np.sin(th), z + 0 * th], 1) for z, (rx_, ry_) in zip(zs, rr)])
    loft(g, sh, "paint", wd, 0.25, caps=(False, False))
    lt(g, -0.03, 0, [(0.0, 0.325), (0.037, 0.325), (0.04, 0.336), (0.0, 0.336)], "paint", (0.004, 0.004, 0.004), 14, 0.5)
    bx(g, -0.075, 0.285, -0.046, 0.046, -0.002, 0.012, "timber", (0.07, 0.04, 0.02), 0.006, 0.4)
    bx(g, -0.07, 0.01, -0.04, 0.04, -0.034, -0.002, "timber", (0.06, 0.035, 0.018), 0.006, 0.4)
    return g


def bootpair(seed):
    rng, g = np.random.default_rng(seed), Geo(seed)
    shook(g)
    for sy, turn in ((-1, rng.uniform(-0.5, 0.5)), (1, math.pi + rng.uniform(-0.5, 0.5))):
        b = boot(rng, tone(rng, (0.025, 0.018, 0.014), 0.2))
        R = ry(rng.normal(0, 0.06)) @ rz(turn)
        top = R @ np.array((-0.03, 0.0, 0.336))
        merge(g, b, R, (0.0 + 0.0, sy * 0.06, -0.19) - top * 1.0 + np.array((0.0, 0.0, 0.0)) + np.array((0, 0, 0)))
        g.tube([(0, 0, -0.09), (0, sy * 0.03, -0.13), (0.0, sy * 0.06, -0.19 + 0.0)], 0.0025, "cloth", (0.1, 0.08, 0.05), 4, 0.3)
    return g


def pan(seed, mat="_copper", col=(0.5, 0.22, 0.09)):
    rng, g = np.random.default_rng(seed), Geo(seed)
    shook(g)
    r = rng.uniform(0.075, 0.1)
    d = rng.uniform(0.06, 0.09)
    b = Geo(seed + 1)
    lt(b, 0, 0, [(0.0, 0.0), (r * 0.85, 0.0), (r * 0.98, 0.012), (r, d * 0.7), (r * 1.03, d), (r * 0.99, d), (r * 0.94, d * 0.8), (r * 0.9, 0.014), (0.0, 0.008)], mat, tone(rng, col, 0.15), 24, 0.35)
    zc = -0.09 - 0.19 - r
    merge(g, b, ry(math.pi / 2) @ rz(rng.uniform(0, 6)), (-d / 2 - 0.0, 0.0, zc))
    bx(g, -0.004, 0.004, -0.013, 0.013, zc + r - 0.005, -0.09 - 0.0, "iron", IRON, 0.002, 0.3)
    return g


def broom(seed):
    rng, g = np.random.default_rng(seed), Geo(seed)
    shook(g, 0.08)
    g.tube([(0, 0, -0.08), (0.003, 0, -0.11)], 0.003, "cloth", (0.3, 0.25, 0.15), 4, 0.3)
    g.tube([(0, 0, -0.1), (0, 0, -0.55)], 0.0115, "timber", tone(rng, (0.26, 0.19, 0.1), 0.1), 8, 0.3)
    for k in range(90):                                                                      # bristle bundles fanning from the binding
        u, v = rng.uniform(-1, 1), rng.uniform(-1, 1)
        top = np.array((0.026 * v, 0.03 * u, -0.5))
        mid = np.array((0.05 * v, 0.1 * u, -0.6))
        bot = np.array((0.055 * v + rng.normal(0, 0.008), 0.15 * u + rng.normal(0, 0.008), -0.69 + rng.uniform(-0.035, 0.0) - 0.02 * abs(u)))
        g.tube([top, mid, bot], np.array([0.012, 0.011, 0.004]), "cloth", tone(rng, (0.3, 0.21, 0.09), 0.2), 4, 0.35)
    for z in (-0.58, -0.64):
        bx(g, -0.04, 0.04, -0.13, 0.13, z, z + 0.012, "iron", (0.04, 0.035, 0.03), 0.003, 0.3)
    return g


def hung_bucket(seed):
    rng, g = np.random.default_rng(seed), Geo(seed)
    shook(g)
    b = bucket(seed, 0.12, 0.155, 0.22, False)
    g2 = Geo(seed + 2)
    merge(g2, b)
    # drop the lying bail, put an upright one over it
    # (the bucket mesh's own bail is the last tube; keep it simple: build a plain bucket and a bail here)
    h = 0.22
    pr = [(0.0, 0.0), (0.115, 0.0), (0.12, 0.01), (0.14, 0.11), (0.152, 0.21), (0.155, 0.22), (0.15, 0.22), (0.147, 0.2)]
    bb = Geo(seed + 3)
    lt(bb, 0, 0, pr, "iron", tone(rng, (0.13, 0.135, 0.13), 0.1), 22, 0.35)
    sweep_circle(bb, 0.12 + 0.032 * 0.5, 0.09, 0.012, 0.004, 22, "iron", (0.1, 0.1, 0.1), 0.3)
    ang = np.linspace(0, np.pi, 16)
    bb.tube(np.stack([0.0 * ang, 0.158 * np.cos(ang), h + 0.158 * np.sin(ang) * 0.95], 1), 0.0035, "iron", (0.06, 0.06, 0.06), 5, 0.3)
    merge(g, bb, ry(rng.normal(0, 0.05)), (0, 0, -0.09 - 0.158 * 0.95 - h + 0.158 * 0.95 - 0.035))
    return g


def rail_geo(fc, a_lo, a_hi, zr, seed, name):
    """The iron rail under a fascia on cradle brackets bolted to the transom; returns its centre height."""
    f = fc.face()
    g = Geo(seed)
    zc = zr - 0.0015
    g.tube([f.P(a_lo - 0.02, zc, 0.30), f.P(a_hi + 0.02, zc, 0.30)], 0.011, "iron", IRON, 8, 0.3)
    n = max(2, int((a_hi - a_lo) / 1.3) + 1)
    for a in np.linspace(a_lo, a_hi, n):
        g.box(f, [(a - 0.03, a + 0.03, zr - 0.04, zr + 0.035, 0.05, 0.057)], "iron", IRON, 0.002, 0.3)
        g.tube([f.P(a, zr, 0.055), f.P(a, zr, 0.27), f.P(a, zr - 0.012, 0.283), f.P(a, zr - 0.018, 0.30), f.P(a, zr - 0.012, 0.317), f.P(a, zr, 0.33)], 0.0055, "iron", IRON, 6, 0.3)
    return core.link(S["col"], PRE + name, g.mesh(PRE + name)), zc


def hang_row(fc, a_lo, a_hi, zr, kind, seed, name, n_items=None):
    rng = np.random.default_rng(seed)
    ob, zc = rail_geo(fc, a_lo, a_hi, zr, seed, name + "Rail")
    f = fc.face()
    variants = {"ham": [mesh_of(ham(seed + i, i % 2 == 1), f"{name}Ham{i}") for i in range(3)] + [mesh_of(sausages(seed + 9), f"{name}Saus")],
                "boot": [mesh_of(bootpair(seed + i), f"{name}Boots{i}") for i in range(3)],
                "oil": [mesh_of(pan(seed + 1), f"{name}Pan0"), mesh_of(pan(seed + 2, "iron", (0.05, 0.045, 0.04)), f"{name}Pan1"), mesh_of(broom(seed + 3), f"{name}Broom0"), mesh_of(broom(seed + 4), f"{name}Broom1"),
                        mesh_of(hung_bucket(seed + 5), f"{name}Bucket"), mesh_of(pan(seed + 6), f"{name}Pan2")]}[kind]
    a = a_lo + 0.14
    k = 0
    while a < a_hi - 0.12:
        m = variants[(k + int(rng.integers(0, 2))) % len(variants)] if kind != "ham" else variants[int(rng.integers(0, len(variants)))]
        sausage = m.name.endswith("Saus")
        x, y = fc.pt(a, 0.30)
        ob2 = put_abs(m, f"{name}Item{k}", (x, y, 0.12 + zc), fc.yaw + (rng.uniform(-0.25, 0.25) if not sausage else 0.0) + (math.pi * rng.integers(0, 2) if kind == "oil" else 0.0))
        S["audit"].append((f"hung {kind}", ob2.name, 0.0, 0.0))
        a += (0.33 if kind == "ham" else 0.30 if kind == "boot" else 0.27) * (1.0 + rng.uniform(-0.12, 0.2)) + (0.5 if sausage else 0.0)
        k += 1


def sec_goods():
    z = 0.0
    # (name, frontage, width, door side, corner, shop height, stock)
    SH = [("Purkiss1", Fc(58.0, 76.5, 0, 1), 6.2, "right", "left", 3.3, "ham"), ("Purkiss2", Fc(58.0, 70.3, 1, 0), 6.2, "left", "right", 3.3, "ham"),
          ("Tredgold", Fc(58.0, 52.0, 1, 0), 5.9, "right", None, 3.3, "boot"), ("Rickard", Fc(43.8, 84.5, 0, -1), 6.2, "left", None, 3.3, "oil")]
    for i, (nm, fc, w, door, corner, hgt, stock) in enumerate(SH):
        pil, a0, a1 = 0.24, 0.1, w - 0.1
        wl, wr = (a0 + pil, a1 - pil - 0.9 - 0.1) if door == "right" else (a0 + pil + 0.9 + 0.1, a1 - pil)
        if corner == "left":
            wl += 0.6
        if corner == "right":
            wr -= 0.6
        zr = hgt - 0.62 - 0.05
        hang_row(fc, wl + 0.2, wr - 0.2, zr, stock, 300 + i * 13, nm)


SECTIONS += [("goods", sec_goods)]


# ------------------------------------------------------------------------------------------------ boards, barber's pole, balls, lantern sign
def chalkboard(seed, lines):
    rng, g = np.random.default_rng(seed), Geo(seed)
    W, H = 0.5, 0.6
    bx(g, 0.0, 0.034, -W / 2, W / 2, 0.0, H, "timber", (0.2, 0.14, 0.08), 0.004, 0.3)
    bx(g, 0.034, 0.038, -W / 2 + 0.035, W / 2 - 0.035, 0.035, H - 0.035, "paint", (0.012, 0.014, 0.013), 0.001, 0.35)
    for k, line in enumerate(lines):
        hh = 0.078 if k == 0 else 0.052
        strokes, wd = text_strokes(line, hh, rng, 1.0, False, slant=0.06 * rng.uniform(-1, 1), track=0.34)
        sc = min(1.0, (W - 0.14) / max(wd, 1e-6))
        strokes = [q * sc for q in strokes]
        y0 = H - 0.12 - hh * sc - k * 0.16
        ribbons(g, strokes, (0.0378, -wd * sc / 2 + rng.normal(0, 0.01), y0 + 0.0), (0, 1.0, 0), (0, 0, 1.0), (1.0, 0, 0), 0.0075, 0.0018, "_chalk", (1, 1, 1), rng, 0.1)
    ribbons(g, [np.array([(-W / 2 + 0.07, 0.04), (W / 2 - 0.07, 0.045)]) * 1.0 + np.array((W / 2, 0))], (0.0378, -W / 2, 0.0), (0, 1.0, 0), (0, 0, 1.0), (1.0, 0, 0), 0.006, 0.0015, "_chalk", (1, 1, 1), rng, 0.1)
    return g


def barber_pole(seed):
    g = Geo(seed)
    c = IRON
    L = 1.05
    g.lathe(LF, 0, 0, [(0.0, 0.0), (0.045, 0.0), (0.045, L), (0.0, L)], "_barber", (1, 1, 1), 28, 0.0)
    lt(g, 0, 0, [(0.0, -0.01), (0.056, -0.01), (0.056, 0.03), (0.048, 0.05), (0.0, 0.05)], "_brass", (1, 1, 1), 22, 0.0)
    lt(g, 0, 0, [(0.0, L - 0.04), (0.048, L - 0.04), (0.056, L - 0.02), (0.056, L + 0.012), (0.0, L + 0.012)], "_brass", (1, 1, 1), 22, 0.0)
    lt(g, 0, 0, [(0.0, L + 0.012), (0.034, L + 0.02), (0.05, L + 0.075), (0.034, L + 0.13), (0.0, L + 0.145)], "_brass", (1, 1, 1), 22, 0.0)
    for z in (0.22, 0.84):
        bx(g, -0.075, -0.07, -0.04, 0.04, z - 0.07, z + 0.07, "iron", c, 0.002, 0.3)
        g.tube([(-0.07, 0, z), (-0.03, 0, z)], 0.007, "iron", c, 6, 0.3)
        sweep_circle(g, 0.049, z, 0.014, 0.008, 20, "iron", c, 0.3)
    return g


def ball_bracket(seed):
    rng, g = np.random.default_rng(seed), Geo(seed)
    c = IRON
    bx(g, 0.0, 0.014, -0.1, 0.1, -0.55, 0.12, "iron", c, 0.004, 0.3)
    g.tube([(0.01, 0, 0.0), (0.45, 0, 0.0), (0.9, 0, 0.0)], 0.017, "iron", c, 8, 0.3)
    g.tube([(0.01, 0, -0.42), (0.3, 0, -0.2), (0.6, 0, -0.04)], 0.013, "iron", c, 6, 0.3)
    g.tube([(0.9, -0.42, 0.0), (0.9, 0.42, 0.0)], 0.015, "iron", c, 8, 0.3)
    for y, drop in ((-0.4, 0.26), (0.4, 0.26), (0.0, 0.56)):
        g.tube([(0.9, y, -0.005), (0.9, y, -drop)], 0.0055, "iron", c, 5, 0.3)
        sweep_circle(g, 0.012, 0.0, 0.006, 0.004, 10, "iron", c, 0.3, 0.9, y)
        bz = -drop - 0.13
        pr = [(0.0, bz - 0.14), (0.06, bz - 0.128), (0.113, bz - 0.074), (0.14, bz), (0.113, bz + 0.074), (0.06, bz + 0.128), (0.016, bz + 0.14), (0.0, bz + 0.14)]
        lt(g, 0.9, y, pr, "_brass", (1, 1, 1), 26, 0.0)
    return g


def sec_boards():
    rng = np.random.default_rng(404)
    th = math.radians(14)
    for i, (nm, fc, a, lines) in enumerate((("Bed", Fc(38.4, 84.5, 0, -1), 2.2, ("BEDS", "4d A NIGHT")), ("Pie", Fc(58.0, 64.1, 1, 0), 2.6, ("HOT PIES", "1d EACH")), ("Tripe", Fc(58.0, 70.3, 1, 0), 4.0, ("TRIPE", "4d A LB")), ("Ale", Fc(58.0, 84.5, 1, 0), 5.2, ("BEST ALE", "2d A PINT")))):
        m = mesh_of(chalkboard(500 + i, lines), "Board" + nm)
        on_wall(m, "Board" + nm, fc, a, 0.078, Rl=ry(-th), contacts=[(0.0, sy * 0.2, 0.0) for sy in (-1, 1)], kind="chalk board", sink=0.003)
    # the barber's pole, on two stays from the right-hand pilaster of Pargeter's
    fc = Fc(58.0, 57.9, 1, 0)
    pm = mesh_of(barber_pole(510), "BarberPole")
    x, y = fc.pt(5.98, 0.08 + 0.075 + 0.0)
    put_abs(pm, "BarberPole", (x, y, 0.12 + 1.5), fc.yaw)
    S["audit"].append(("barber pole", "WC2_Dressing_BarberPole", 0.0, 0.0))
    # three balls at the Abendana shop (Commercial Street, y 98.3 .. 104.3), bracket at 4.2 m
    fc = Fc(58.0, 98.3, 1, 0)
    bm = mesh_of(ball_bracket(520), "Balls")
    x, y = fc.pt(3.0, 0.0)
    put_abs(bm, "Balls", (x, y, 4.2), fc.yaw)
    S["audit"].append(("balls on bracket", "WC2_Dressing_Balls", 0.0, 0.0))


SECTIONS += [("boards", sec_boards)]


def sec_sign():
    """The Britannia's lantern on a long bracket from the Commercial Street corner, and a painted board hung from the arm."""
    fc = Fc(58.0, 84.5, 1, 0)
    f = fc.face(0.0)
    obs, li = st.wall_lamp(S["col"], PRE + "BritLantern", f, 0.5, 4.15, 1.15, True, 60.0, 0.85)
    LIGHTS.extend(li)
    rng = np.random.default_rng(606)
    g = Geo(606)
    zt = 4.15 - 0.09
    xa = 0.62                                                                                  # board hangs from the arm at 0.62 out
    zb = zt - 0.36
    bw, bh = 0.62, 0.26
    for dd in (-0.22, 0.22):
        g.tube([f.P(0.5, zt + 0.012, xa + dd), f.P(0.5, zt - 0.06, xa + dd), f.P(0.5, zt - 0.1, xa + dd)], 0.0035, "iron", IRON, 5, 0.3)
    g.box(f, [(0.5 - 0.013, 0.5 + 0.013, zt - 0.1 - bh, zt - 0.1, xa - bw / 2, xa + bw / 2)], "paint", (0.02, 0.05, 0.03), 0.006, 0.3)
    for sgn in (-1, 1):
        n_ = f.A * sgn
        strokes, wd = text_strokes("BRITANNIA", 0.06, rng, 1.0, False, track=0.3)
        sc = min(1.0, (bw - 0.08) / wd)
        strokes = [q * sc for q in strokes]
        # reading left to right as seen from the side the board faces
        Uax = np.cross((0, 0, 1.0), n_)
        O = f.P(0.5, zt - 0.1 - bh / 2 - 0.03 * sc, xa) + n_ * (0.0135) - Uax * (wd * sc / 2)
        ribbons(g, strokes, O, Uax, (0, 0, 1.0), n_, 0.0085, 0.0014, "_brass", (1, 1, 1), rng, 0.0)
    core.link(S["col"], PRE + "BritBoard", mesh_of(g, "BritBoard"))


SECTIONS += [("sign", sec_sign)]


# ------------------------------------------------------------------------------------------------ walls: bills, chalk
def sec_walls():
    DN = Fc(0, 84.5, 0, -1)
    f = DN.face(0.12)
    st.bills(S["col"], PRE + "BillsArchL", f, [(31.95, 1.42, 0.38, "bill_09_auction_spitalfields"), (32.3, 1.82, 0.4, "bill_03_boxing_blue_anchor"), (32.1, 1.58, 0.34, "bill_04_lung_balsam"), (32.55, 1.3, 0.36, "bill_08_temperance_meeting"),
                                                     (32.12, 1.18, 0.34, "bill_05_primrose_soap")], 11)
    st.bills(S["col"], PRE + "BillsDoorR", f, [(36.45, 1.7, 0.4, "police_10_licensing_notice"), (36.55, 1.45, 0.36, "bill_02_playbill_eastern_star"), (36.3, 1.35, 0.3, "police_09_found_and_lost_property")], 21)
    # on the shutters of the oilman's: the panels stand 0.058 out
    sh = Face(f.P(43.8, 0, 0.062), f.N)
    st.bills(S["col"], PRE + "BillsShutters", Face((43.8, 84.5, 0.12), (0, -1, 0)).sub(0, 0, 0.062), [(2.15, 1.35, 0.44, "bill_07_emigration_anchor_globe"), (2.5, 1.62, 0.4, "bill_01_playbill_royal_albion"), (2.3, 1.1, 0.36, "bill_06_lodgings_single_men"), (4.2, 1.5, 0.42, "police_06_wanted_description_man")], 31)
    # chalk on brick: tally, a cross, a house number
    rng = np.random.default_rng(707)
    g = Geo(707)
    def chalk(f_, a, z, txt, H=0.14, tally=0):
        strokes = []
        if txt:
            s_, wd = text_strokes(txt, H, rng, 1.6, False, slant=0.08)
            strokes += [q + np.array((a - wd / 2, z)) for q in s_]
        for k in range(tally):
            x = a + k * 0.045
            strokes.append(np.array([(x, z), (x + rng.normal(0, 0.005), z + 0.14)]) + rng.normal(0, 0.003, (2, 2)))
        if tally == 5:
            strokes.append(np.array([(a - 0.03, z + 0.03), (a + 0.21, z + 0.1)]))
        ribbons(g, strokes, f_.P(0, 0, 0.0042), f_.A, f_.U, f_.N, 0.011, 0.0066, "_chalk", (1, 1, 1), rng, 0.0)
    chalk(f, 33.0, 0.62, "", tally=5)
    chalk(f, 32.2, 0.5, "X", 0.2)
    chalk(f, 35.6, 1.0, "14", 0.16)
    CN = Face((0, 100.5, 0.12), (0, -1, 0))
    chalk(CN, 31.6, 1.2, "9", 0.16)
    CW_ = Face((31.3, 0, 0.12), (1, 0, 0))
    chalk(CW_, 96.3, 1.0, "", tally=3)
    chalk(CW_, 93.1, 2.0, "12", 0.14)
    core.link(S["col"], PRE + "ChalkWalls", mesh_of(g, "ChalkWalls"))
    # hopscotch in chalk on the court flags and on the pavement by the arch
    g2 = Geo(708)
    for (x0, y0, nm) in ((35.0, 95.0, 0),):
        for k in range(8):
            row = (0.0 + (0.3 * k) * 1.0)
            cells = [(0, 0)] if k in (0, 1, 2, 4, 5, 7) else [(-0.15, 0), (0.15, 0)]
        yy = y0
        marks = []
        W = 0.34
        for k in range(7):
            if k in (3, 5):
                marks += [(-W / 2, yy, W / 2, yy + W / 1.0)]
            yy += W
        # squares as polylines
        strokes_ = []
        yy = y0
        for k in range(7):
            wide = k in (3, 5)
            xa_, xb_ = (x0 - W, x0 + W) if wide else (x0 - W / 2, x0 + W / 2)
            strokes_.append(np.array([(xa_, yy), (xb_, yy), (xb_, yy + W), (xa_, yy + W), (xa_, yy)]) + rng.normal(0, 0.004, (5, 2)))
            yy += W
        for k, nn in enumerate("1234567"):
            tx = x0 + rng.normal(0, 0.01)
            s_, wd = text_strokes(nn, 0.12, rng, 1.6, False)
            strokes_ += [q + np.array((tx - wd / 2, y0 + k * W + 0.1)) for q in s_]
        for sk in strokes_:
            pass
        ribbons(g2, strokes_, (0, 0, 0.0), (1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0), 0.011, 0.0012, "_chalk", (1, 1, 1), rng, 0.0, ground=True)
    core.link(S["col"], PRE + "Hopscotch", mesh_of(g2, "Hopscotch"))


SECTIONS += [("walls", sec_walls)]


# ------------------------------------------------------------------------------------------------ washing, cloth simulated and baked
def peg_geo():
    g = Geo(9)
    wdc = (0.2, 0.15, 0.09)
    for sy in (-1, 1):
        g.box(LF, [(sy * 0.0095 - 0.0035, sy * 0.0095 + 0.0035, -0.075, 0.028, -0.007, 0.007)], "timber", wdc, 0.0015, 0.3)
    g.box(LF, [(-0.0125, 0.0125, 0.02, 0.034, -0.0075, 0.0075)], "timber", wdc, 0.003, 0.3)
    return g


def line_geo(A, B, sag, seed, pulley_end=True, tail=1.15):
    """Rope between wall eyes with a pulley block at B; returns (Geo, rope z at s in metres, direction)."""
    A, B = np.array(A, float), np.array(B, float)
    L = np.linalg.norm(B - A)
    u = (B - A) / L
    g = Geo(seed)
    t = np.linspace(0, 1, 40)
    P = A[None] + (B - A)[None] * t[:, None]
    P[:, 2] -= sag * 4 * t * (1 - t)
    g.tube(P, 0.0065, "cloth", (0.26, 0.2, 0.11), 6, 0.35)
    def zrope(s):
        tt = s / L
        return A[2] + (B[2] - A[2]) * tt - sag * 4 * tt * (1 - tt)
    nA = np.array((-u[1], u[0], 0))
    return g, zrope, u, L


def wall_hardware(g, pt, n, kind, seed, tail=1.1):
    """Eye bolt (kind 'eye') or pulley block with a rope tail and cleat (kind 'pulley') at wall point pt, wall normal n (out of the wall)."""
    pt, n = np.array(pt, float), np.array(n, float)
    t = np.cross((0, 0, 1.0), n)
    Z = np.array((0, 0, 1.0))
    I, rope = IRON, (0.26, 0.2, 0.11)
    if kind == "eye":
        g.tube([pt - n * 0.04, pt + n * 0.03], 0.0065, "iron", I, 6, 0.3)
        a = np.linspace(0, 2 * np.pi, 16)
        g.tube([pt + n * (0.045 + 0.022 * math.cos(x)) + Z * 0.022 * math.sin(x) for x in a], 0.004, "iron", I, 5, 0.3)
        g.box(Face(pt, n), [(-0.03, 0.03, -0.03, 0.03, 0.0, 0.008)], "iron", I, 0.002, 0.3)
        return
    f = Face(pt, n)
    c = pt + n * 0.09 - Z * 0.048                                                                # the sheave centre; the rope arrives at its top
    g.box(f, [(-0.04, 0.04, -0.12, 0.03, 0.0, 0.01)], "iron", I, 0.003, 0.3)
    for s in (-1, 1):
        g.box(f, [(s * 0.024 - 0.004, s * 0.024 + 0.004, -0.11, 0.02, 0.01, 0.11)], "iron", I, 0.002, 0.3)
    g.lathe(Face(c, (0, 0, 1.0), t), 0, 0, [(0.0, -0.009), (0.043, -0.009), (0.048, 0.0), (0.043, 0.009), (0.0, 0.009)], "iron", I, 24, 0.3)
    g.tube([c - t * 0.03, c + t * 0.03], 0.006, "iron", I, 6, 0.3)
    ang = np.linspace(np.pi / 2, np.pi, 8)
    arc = [c + n * 0.049 * math.cos(x) + Z * 0.049 * math.sin(x) for x in ang]
    down = [c - n * 0.049 + Z * (-k) for k in np.linspace(0.0, tail, 12)]
    g.tube(arc + down[1:], 0.0065, "cloth", rope, 6, 0.35)
    zc = c[2] - tail
    cf = Face(np.array((c[0], c[1], zc)) - n * 0.049, n)
    g.box(cf, [(-0.07, 0.07, -0.012, 0.012, 0.0, 0.01), (-0.06, 0.06, -0.008, 0.008, 0.01, 0.055)], "iron", I, 0.002, 0.3)
    a2 = np.linspace(0, 5 * np.pi, 34)
    g.tube([cf.P(0.05 * math.sin(x), 0.03 * math.cos(x) + 0.0, 0.07 + 0.004 * k / 8) for k, x in enumerate(a2)], 0.0065, "cloth", rope, 5, 0.35)


def sec_washing():
    """Wet washing on three lines: sewn patterns solved as cloth (setkit.cloth), each garment held by its own dolly pegs.

    Solving is slow and cached. WC2_SOLVE="i/n" solves only every n-th garment, so n processes can fill the cache together."""
    from setkit import cloth as cl
    part, parts = (int(x) for x in os.environ.get("WC2_SOLVE", "0/1").split("/"))
    fab = {
        "sheet": cl.fabric("MAT_wc2_wash_sheet", "linen", (0.46, 0.44, 0.38), grime=0.5, damp=0.25),
        "sheet2": cl.fabric("MAT_wc2_wash_sheet2", "cotton", (0.38, 0.36, 0.31), grime=0.6, damp=0.25),
        "blue": cl.fabric("MAT_wc2_wash_blue", "cotton", (0.40, 0.40, 0.38), stripes=[((0.07, 0.10, 0.19), 0.022, 0.008)], grime=0.45, damp=0.2),
        "flannel": cl.fabric("MAT_wc2_wash_flannel", "cotton", (0.19, 0.045, 0.035), wear_to=(0.30, 0.12, 0.09), grime=0.4, damp=0.2),
        "buff": cl.fabric("MAT_wc2_wash_buff", "linen", (0.36, 0.31, 0.23), grime=0.5, damp=0.2),
        "dark": cl.fabric("MAT_wc2_wash_dark", "knitted", (0.035, 0.032, 0.033), wear_to=(0.10, 0.09, 0.085), grime=0.3),
        "grey": cl.fabric("MAT_wc2_wash_grey", "knitted", (0.27, 0.26, 0.23), grime=0.5),
        "brown": cl.fabric("MAT_wc2_wash_brown", "cotton", (0.11, 0.075, 0.045), stripes=[((0.20, 0.16, 0.11), 0.05, 0.004)], grime=0.5, damp=0.2),
    }
    weave = {"sheet": "linen", "buff": "linen", "dark": "knitted", "grey": "knitted"}
    # (garment, metres along the line, cloth, (size)); none shares its size or its pegging with another
    lines = [
        dict(name="Court1", A=(31.3, 94.6, 2.95), B=(36.4, 95.2, 2.9), nA=(1, 0, 0), nB=(-1, 0, 0), sag=0.14,
             items=[("rect", 1.05, "sheet", (1.22, 1.36)), ("shirt", 2.28, "blue", (0.80,)), ("stocking", 2.93, "dark", (0.60,)), ("stocking", 3.13, "dark", (0.57,)), ("skirt", 3.92, "brown", (0.86,))]),
        dict(name="Court2", A=(31.3, 97.8, 3.1), B=(36.4, 98.5, 3.05), nA=(1, 0, 0), nB=(-1, 0, 0), sag=0.13,
             items=[("shirt", 0.86, "flannel", (0.74,)), ("rect", 2.12, "sheet2", (1.36, 1.28)), ("stocking", 3.08, "grey", (0.55,)), ("rect", 3.68, "buff", (0.48, 0.74))]),
        dict(name="Dorset", A=(27.0, 76.51, 6.05), B=(27.0, 84.49, 6.0), nA=(0, 1, 0), nB=(0, -1, 0), sag=0.38,
             items=[("rect", 1.2, "sheet2", (1.42, 1.32)), ("shirt", 2.42, "buff", (0.84,)), ("rect", 3.62, "sheet", (1.30, 1.22)), ("stocking", 4.50, "dark", (0.61,)), ("stocking", 4.74, "grey", (0.56,)),
                    ("shirt", 5.50, "blue", (0.78,)), ("skirt", 6.50, "buff", (0.90,))]),
    ]
    geo, pegm, nth = Geo(77), None, 0
    for li, ln in enumerate(lines):
        A2 = np.array(ln["A"], float) + np.array(ln["nA"], float) * 0.045
        B2 = np.array(ln["B"], float) + np.array(ln["nB"], float) * 0.09
        g, zrope, u, L = line_geo(A2, B2, ln["sag"], 5 + li)
        merge(geo, g)
        wall_hardware(geo, ln["A"], ln["nA"], "eye", 1)
        wall_hardware(geo, ln["B"], ln["nB"], "pulley", 2)
        yaw = math.atan2(u[1], u[0])
        for k, (kind, at, cloth_, size) in enumerate(ln["items"]):
            nth += 1
            if nth % parts != part:
                continue
            if kind == "rect":
                w, h = size
                pat, e = cl.rect(w, h, h=0.012 if w < 0.7 else 0.019), w / 2 - 0.025
                xs = (-e, e) if w < 0.7 else (-e, -e * (0.30 + 0.05 * k), e * 0.36, e)
                sels = [("cloth", (x, h / 2 - 0.012), 0.022) for x in xs]
            elif kind == "shirt":
                pat = cl.shirt(0.013, size[0])
                sels = [[("back", (s_ * 0.175, -0.030), 0.018), ("frontP" if s_ > 0 else "frontM", (s_ * 0.175, -0.030), 0.018)] for s_ in (-1, 1)]
            elif kind == "skirt":
                pat = cl.skirt(0.016, size[0])
                sels = [[("frontBand", (s_ * 0.15, 0.022), 0.018), ("backBand", (s_ * 0.15, 0.022), 0.018)] for s_ in (-1, 1)]
            else:
                pat = cl.stocking(0.009, size[0])
                sels = [("near", (0.0, -0.012), 0.016)] if k % 2 else [("near", (-0.03, -0.012), 0.012), ("near", (0.03, -0.012), 0.012)]
            nm_ = f"wc2_wash_{ln['name']}_{k}"
            try:
                d, pts = cl.pegged_line(nm_, A2, B2, [(pat, at / L, sels)], weave.get(cloth_, "cotton"), sag=ln["sag"], seed=40 + nth, crumple=0.45, slack=(0.77 + 0.025 * k) if kind == "rect" else 0.94)[0]
            except Exception:
                traceback.print_exc()
                print("WASH FAILED", nm_)
                continue
            name = f"Wash_{ln['name']}_{k}_{kind.capitalize()}"
            hem_ = d.P[d.P[:, 2] < d.P[:, 2].min() + 0.10]                           # the water gathers along the whole lower edge
            wet = [(*map(float, q), 0.30, 0.22) for q in hem_[np.argsort(hem_ @ np.r_[u[:2], 0.0])[:: max(1, len(hem_) // 5)]]]
            d.finish(S["col"], PRE + name, fab[cloth_], inner="full" if kind == "rect" else "hem", hem=0.022 if kind == "rect" else 0.014, wear=0.4,
                     damp=wet)
            pegm = pegm or mesh_of(peg_geo(), "Peg")
            for j, q in enumerate(pts):
                put_abs(pegm, f"Peg_{ln['name']}_{k}_{j}", (q[0], q[1], zrope(float(np.dot(np.asarray(q) - A2, u))) - 0.005), yaw + 0.07 * ((j * 7 + k) % 5 - 2))
            S["audit"].append((f"wash {kind}", PRE + name, 0.0, 0.0))
    core.link(S["col"], PRE + "WashLines", mesh_of(geo, "WashLines"))


SECTIONS += [("washing", sec_washing)]


# ------------------------------------------------------------------------------------------------ build
def _try(name, fn, *a):
    try:
        fn(*a)
        print("SECTION", name, "ok")
    except Exception:
        print("SECTION", name, "FAILED")
        traceback.print_exc()


def sec_litter():
    build_litter(np.random.default_rng(101))


SECTIONS.insert(0, ("litter", sec_litter))


def build(col, spec):
    S.update(col=col, spec=spec, audit=[], count=0)
    init_ground(spec)
    for name, fn in SECTIONS:
        _try(name, fn)
    print("GAPS (kind, object, min_mm, max_mm); min is the sink, max the highest gap under the item")
    worst = 0.0
    for kind, nm, lo, hi in S["audit"]:
        print(f"GAP {nm:44s} {lo * 1000:+6.1f} {hi * 1000:+6.1f}")
        worst = max(worst, hi)
    print(f"GAP worst gap under any loose item {worst * 1000:.1f} mm over {len(S['audit'])} items")


TEST_VIEWS = [
    ((28.2, 80.0, 1.6), (70.0, 83.4, 7.4), 30),             # 0 DorsetEast
    ((56.6, 81.0, 1.65), (30.0, 80.2, 2.9), 28),            # 1 Dorset
    ((34.7, 78.9, 1.6), (33.85, 90.0, 2.0), 26),            # 2 MillersCourt
    ((33.9, 92.75, 1.6), (34.4, 100.0, 1.9), 20),           # 3 CourtIn
    ((63.6, 55.0, 1.65), (70.5, 86.0, 9.0), 22),            # 4 Commercial
    ((70.6, 99.0, 1.7), (59.0, 66.0, 3.6), 28),             # 5 HighStreet
    ((54.5, 82.0, 1.4), (53.3, 84.3, 0.7), 35),             # 6 stillage close
    ((32.0, 82.2, 1.2), (32.3, 84.4, 0.5), 35),             # 7 barrel and crates by the arch
    ((33.6, 96.2, 1.3), (33.0, 100.2, 0.7), 35),            # 8 pump, trough, bucket
    ((33.4, 96.8, 1.4), (31.7, 96.0, 0.9), 35),             # 9 mangle and chair
    ((34.0, 93.8, 1.6), (33.8, 98.0, 3.0), 28),             # 10 court washing
    ((29.5, 80.5, 1.7), (27.0, 80.5, 5.4), 35),             # 11 Dorset washing
    ((56.5, 80.5, 1.7), (54.5, 76.6, 2.4), 35),             # 12 hams
    ((62.5, 56.5, 1.6), (58.3, 56.0, 2.3), 35),             # 13 boots
    ((46.5, 81.5, 1.6), (46.5, 84.5, 2.4), 35),             # 14 oilman's goods
    ((61.0, 61.5, 1.6), (58.3, 63.9, 1.9), 35),             # 15 barber's pole
    ((64.0, 101.3, 1.8), (58.9, 101.3, 3.9), 30),           # 16 pawnbroker's balls
    ((62.0, 82.0, 2.0), (58.5, 84.9, 3.8), 35),             # 17 Britannia lantern and board
    ((34.9, 98.0, 1.2), (35.0, 100.3, 0.3), 35),            # 18 doorstep and basin
    ((34.4, 95.0, 1.2), (35.7, 93.6, 0.4), 40),             # 19 ash heap
    ((50.0, 79.0, 0.9), (52.0, 80.5, 0.0), 35),             # 20 gutter litter
    ((24.0, 81.5, 1.2), (24.0, 84.4, 0.4), 35),             # 21 wheel
    ((36.0, 81.5, 1.2), (36.5, 84.2, 0.1), 35),             # 22 scraper, coal plate
]
