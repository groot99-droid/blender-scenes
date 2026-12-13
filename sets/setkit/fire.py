"""setkit.fire: logs, embers and a volumetric flame. Built on hall2/hearth.py. The flame is a shaped volume with emission
(never a card); embers and the glow in charred logs are emissive geometry. fire() returns the light the flames throw.
"""
import math

import bpy
import numpy as np
from mathutils import Matrix

from . import core

_FIRE_MAT = {}


def _H(centre=None):
    H = core.src("hearth")
    H.P = ""
    c = np.array(centre if centre is not None else (0.0, 0.0, -1000.0), float)
    H.FIRE = tuple(c)
    H.fire_dist = lambda V: np.sqrt(((V[:, :2] - c[:2]) ** 2).sum(1) * 1.3 + (V[:, 2] - c[2]) ** 2)
    return H


def logs(col, name, items, seed=1, fire=None):
    """Split and round firewood: items [(p0, p1, radius, kind), ...] with kind "round", "half" or "quarter"; bark, split
    faces, end grain with rings and checks. fire: the heart of a fire (x, y, z); logs near it are charred and glow in
    their cracks. Without it they are plain stacked firewood. Returns [object]."""
    H = _H(fire)
    mb = H.MB()
    for i, (p0, p1, R, kind) in enumerate(items):
        H.log(mb, p0, p1, R, seed * 97 + i * 7, kind)
    return [mb.build(name, col, H.mat_wood(), soot=False, extra=True)]


def embers(col, name, centre, radius=0.3, count=160, seed=1, size=(0.008, 0.03)):
    """A bed of ember and charcoal lumps lying on `centre`, hottest (glowing) in the middle, dead and grey at the edge.
    Returns [object]."""
    H = _H(centre)
    rs = np.random.RandomState(seed)
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
    bm.verts.ensure_lookup_table()
    S = np.array([v.co[:] for v in bm.verts])
    F = np.array([[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    em = H.MB()
    c = np.asarray(centre, float)
    for i in range(count):
        dx, dy = np.clip(rs.randn(2) * 0.45, -1.3, 1.3) * radius
        sz = rs.uniform(size[0], size[1]) * np.array([rs.uniform(0.7, 1.6), rs.uniform(0.6, 1.2), rs.uniform(0.45, 0.9)])
        Rm = np.array(Matrix.Rotation(rs.uniform(0, 6.28), 3, "Z") @ Matrix.Rotation(rs.uniform(-0.5, 0.5), 3, "X"))
        d = 1.0 + 1.5 * (H.vnoise(S * 3.1 + rs.uniform(-9, 9, 3), 320 + i) - 0.5)
        V = (S * d[:, None] * sz) @ Rm.T + c + np.array([dx, dy, sz[2] * 0.35 + 0.012 * math.exp(-(dx * dx + dy * dy) / (0.3 * radius * radius + 1e-9))])
        near = math.exp(-(dx * dx + dy * dy) / (0.5 * radius * radius))
        heat = float(np.clip(near * rs.uniform(0.0, 1.5) - 0.3, 0, 1))
        em.add(V, H._orient(V, F, V.mean(0)), (rs.rand(), 0, heat, 1))
    return [em.build(name, col, H.mat_ember(), soot=False, smooth=False)]


def flame(col, name, centre, width=1.0, depth=0.5, height=1.4, watts=None):
    """The flames as a volume: tongues of warped noise with emission and a little smoke, about `width` x `depth` on plan and
    `height` tall, rising from `centre` (the heart of the fire, at the top of the fuel). Returns (objects, lights):
    one small practical for what the flames throw on things close by (default 60 W per square metre of flame face).
    The room's key light for a big fire belongs in the assembler, in front of the fire, not inside it."""
    H = _H(centre)
    m = _FIRE_MAT.get("m")
    try:
        ok = m is not None and bool(m.name)
    except ReferenceError:
        ok = False
    if not ok:
        held = H.NT.pos
        H.NT.pos = lambda self: self.n("TexCoord").outputs["Object"]        # the hall's fire is fixed in world space; this one follows its object
        H.FIRE = (0.0, 0.0, 0.5)
        try:
            old = bpy.data.materials.get("MAT_h2_hearth_fire")
            if old is not None:
                old.name = "MAT_h2_hearth_fire_held"
            m = H.mat_fire_procedural()
            m.name = "MAT_sk_fire"
            if old is not None:
                old.name = "MAT_h2_hearth_fire"
        finally:
            H.NT.pos = held
        _FIRE_MAT["m"] = m
    lo, hi = (-1.6, -0.35, 0.18), (1.6, 0.48, 3.55)                          # the hall fire's box about its own origin (heart at z 0.34)
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], F)
    me.materials.append(m)
    ob = core.link(col, name, me)
    sx, sy, sz = width / 1.72, depth / 0.8, height / 2.1
    ob.scale = (sx, sy, sz)
    ob.location = (centre[0], centre[1], centre[2] - 0.34 * sz)
    ob.visible_shadow = False
    w = watts if watts is not None else 60.0 * width * height
    return [ob], [(name, (centre[0], centre[1], centre[2] + 0.35 * height), w, (1.0, 0.44, 0.13), 0.25 * max(width, 0.3))]


def fire(col, name, centre, size=0.6, seed=1):
    """A small log fire complete: a few charred logs laid across each other, an ember bed and the flame volume, about `size`
    across, sitting on `centre`. For a brazier, a furnace mouth, a camp fire. Returns (objects, lights)."""
    rs = np.random.RandomState(seed)
    c = np.asarray(centre, float)
    s = size
    heart = c + (0, 0, 0.16 * s)
    items = []
    for k in range(5):
        a = rs.uniform(0, math.pi) + k * 1.1
        r = rs.uniform(0.07, 0.1) * s
        off = np.array([rs.uniform(-0.12, 0.12) * s, rs.uniform(-0.12, 0.12) * s, r + (0.0 if k < 3 else 0.15 * s)])
        d = np.array([math.cos(a), math.sin(a), rs.uniform(-0.08, 0.08)]) * 0.5 * s * rs.uniform(0.8, 1.1)
        items.append((tuple(c + off - d), tuple(c + off + d), r, ("round", "half", "quarter")[k % 3]))
    out = logs(col, name + "_Logs", items, seed, fire=tuple(heart))
    out += embers(col, name + "_Embers", tuple(c), 0.5 * s, int(140 * s / 0.6) + 20, seed)
    fo, lights = flame(col, name + "_Flame", tuple(heart), 0.9 * s, 0.7 * s, 1.5 * s)
    return out + fo, lights
