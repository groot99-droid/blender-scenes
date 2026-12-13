"""setkit.metal: forged iron bar and scrolls, chain, candles, wall torches, hanging lamps. Built on hall2/metalwork.py.

Functions that carry a flame return (objects, lights). `lights` is a list in the part LIGHTS format
(name, (x, y, z), watts, (r, g, b), radius): add it to your part's LIGHTS, or hand it to the assembler, which makes
the point lamps. No function here creates a lamp object.
"""
import math
import random

import numpy as np
from mathutils import Matrix, Vector

from . import core, mats

TAU = 2 * math.pi


def _MW():
    mats.metal_set()                      # sets the private copy's name prefixes and makes its materials
    return core.src("metalwork")


def _obj(col, name, me, Mx=None):
    me.name = name
    ob = core.link(col, name, me)
    if Mx is not None:
        ob.matrix_world = Mx
    return ob


def bar(col, name, points, section=(0.02, 0.02), twist=0.0, taper=1.0, up=None, round_=False, smooth=6, sides=10):
    """A forged iron bar through 3D points (a smooth curve through them): section (width, thickness) with eased corners, or
    a round rod with round_=True (sides: facets round it; raise it for a pipe or flue). twist: whole turns of barley-twist along its length; taper: scale at the far end (0 draws
    it to a point). For hooks, rails, stays, grilles, handles, cable. Returns [object]."""
    MW = _MW()
    g = MW.G()
    sp = MW.spline([tuple(p) for p in points], smooth) if len(points) > 2 else [Vector(points[0]), Vector(points[1])]
    m = len(sp) - 1
    sec = MW.circ(section[0] / 2, sides) if round_ else MW.rect(section[0], section[1])
    sc = [1.0 + (taper - 1.0) * i / m for i in range(m + 1)]
    tw = [TAU * twist * i / m for i in range(m + 1)] if twist else None
    g.sweep(sp, sec, sc, tw, up=up)
    return [_obj(col, name, g.mesh(name, [mats.wrought_iron()]))]


def bars(col, name, runs, section=(0.016, 0.016), round_=True):
    """Many straight iron bars in one object: runs [(p0, p1), ...] or [(p0, p1, (w, t)), ...]. For gates, grilles, cages,
    racks, window bars. Returns [object]."""
    MW = _MW()
    g = MW.G()
    for r in runs:
        s = r[2] if len(r) > 2 else section
        sec = MW.circ(s[0] / 2, 10) if round_ else MW.rect(s[0], s[1])
        g.sweep([r[0], r[1]], sec)
    return [_obj(col, name, g.mesh(name, [mats.wrought_iron()]))]


def scroll(col, name, origin, facing, reach=0.3, drop=0.25, section=(0.02, 0.007), seed=1):
    """A forged S-scroll wall bracket in a vertical plane: it leaves the wall at `origin`, runs out `reach` along `facing`
    (horizontal, out of the wall) and curls into volutes at both ends; `drop` is how far the lower curl hangs. A hook
    for a lamp or a sign, a stay under a shelf. Returns [object]; the tip of the arm is origin + facing * reach."""
    MW = _MW()
    rnd = random.Random(seed)
    g = MW.G()
    arm = [(0.0, 0.0), (reach * 0.3, 0.02), (reach * 0.7, 0.015), (reach, -0.01)]
    arm += MW.volute(arm[-1], MW.heading(arm[-2], arm[-1]), 0.035, 0.008, 1.15 + rnd.uniform(-0.1, 0.1), -1)
    sp = MW.spline(MW.xz(arm), 4)
    g.sweep(sp, MW.rect(section[0], section[1] * 1.6), [1.0 - 0.45 * i / (len(sp) - 1) for i in range(len(sp))], up=(0, 1, 0))
    low = [(0.004, -drop), (reach * 0.25, -drop * 0.92), (reach * 0.55, -drop * 0.55), (reach * 0.72, -0.03)]
    low = list(reversed(MW.volute(low[0], math.pi * 0.5, 0.03, 0.007, 1.1, 1))) + low
    sp = MW.spline(MW.xz(low), 4)
    g.sweep(sp, MW.rect(section[0], section[1]), up=(0, 1, 0))
    for z in (0.0, -drop * 0.5):
        g.dome(MW.T(0.006, 0, z - 0.03) @ MW.R(math.pi / 2, "Y"), 0.009, 0.007, 4)
    g.sweep([(0.004, 0, 0.05), (0.004, 0, -drop - 0.03)], MW.rect(0.03, 0.008), up=(0, 1, 0))          # back plate
    return [_obj(col, name, g.mesh(name, [mats.wrought_iron()]), core.frame_matrix(origin, facing))]


def chain(col, name, p0, p1, link=0.055, wire=0.006, sag=0.0, seed=1):
    """Interlocked oval iron links from p0 to p1, each turned a quarter from the last; sag > 0 hangs it in a curve that
    much below the straight line. link: length of a link; wire: half thickness of its bar. Returns [object]."""
    MW = _MW()
    rnd = random.Random(seed)
    g = MW.G()
    a, b = Vector(p0), Vector(p1)
    if sag > 0:
        n = max(4, int((b - a).length / (link * 4)))
        pts = [a.lerp(b, i / n) - Vector((0, 0, sag * 4 * (i / n) * (1 - i / n))) for i in range(n + 1)]
    else:
        pts = [a, b]
    for q0, q1 in zip(pts[:-1], pts[1:]):
        MW.chain(g, q0, q1, link, link * 0.62, wire, rnd)
    return [_obj(col, name, g.mesh(name, [mats.wrought_iron()]))]


def candle(col, name, loc, height=0.12, radius=0.02, seed=1, stick=0.0, watts=9.0):
    """A tallow candle burnt down to `height` standing on `loc`: sunk cup, guttered rim, runs of wax, curled wick and a
    three-layer flame. stick > 0 stands it on a turned pewter candlestick that tall. Returns (objects, lights)."""
    MW = _MW()
    rnd = random.Random(seed)
    M = mats.metal_set()
    out = []
    base = Vector(loc)
    if stick:
        out.append(_obj(col, name + "_Stick", MW.candlestick_mesh(name + "_Stick", M, seed, stick, M["pewter"]), Matrix.Translation(base)))
        base = base + Vector((0, 0, stick))
    fh = rnd.uniform(0.05, 0.066) * max(1.0, radius / 0.02) ** 0.5
    me = MW.candle_mesh(name, M, rnd, radius, height, fh)
    out.append(_obj(col, name, me, Matrix.Translation(base) @ Matrix.Rotation(rnd.uniform(0, TAU), 4, "Z")))
    lights = [(name, (base.x, base.y, base.z + height + fh * 0.6), watts, (1.0, 0.62, 0.3), 0.03)]
    return out, lights


def wall_torch(col, name, loc, facing, seed=1, watts=110.0):
    """A forged wall torch: leaf-ended back plate nailed to the wall, twisted arm with a brace and scroll, a cresset cup
    holding a pitch-soaked brand with a torn flame. loc: point on the wall face (the middle of the back plate, about
    2.4 m up); facing: horizontal unit vector out of the wall. Returns (objects, lights): the flame is 0.44 m out and
    0.57 m above loc."""
    MW = _MW()
    M = mats.metal_set()
    Mw = core.frame_matrix(loc, facing)
    cx, cz, lean = MW.TORCH_CUP
    out = [_obj(col, name + "_Bracket", MW.torch_bracket_mesh(name + "_Bracket", M, seed), Mw),
           _obj(col, name + "_Brand", MW.torch_mesh(name + "_Brand", M, col, seed + 17), Mw @ MW.T(cx, 0, cz) @ MW.R(lean, "Y"))]
    f = Vector(facing).normalized()
    o = cx + math.sin(lean) * MW.TORCH_FLAME
    p = Vector(loc) + f * o + Vector((0, 0, cz + math.cos(lean) * MW.TORCH_FLAME + 0.04))
    return out, [(name, tuple(p), watts, (1.0, 0.47, 0.15), 0.1)]


def flame_at(loc, facing):
    """Where wall_torch() puts its flame for a torch at loc: use it for stone.stains(flames=[...]) before the torch exists."""
    MW = _MW()
    cx, cz, lean = MW.TORCH_CUP
    f = Vector(facing).normalized()
    return tuple(Vector(loc) + f * (cx + math.sin(lean) * MW.TORCH_FLAME) + Vector((0, 0, cz + math.cos(lean) * MW.TORCH_FLAME + 0.04)))


def hanging_lamp(col, name, hook, drop, shade=0.36, seed=1, watts=420.0, colour=(1.0, 0.78, 0.5)):
    """An oil lamp on a chain: a hook and chain from `hook` (a point on the ceiling) hanging `drop` metres, a dented conical
    iron shade `shade` across, the reservoir, a glass chimney and the flame under it. Returns (objects, lights)."""
    MW = _MW()
    rnd = random.Random(seed)
    M = mats.metal_set()
    top = Vector(hook)
    low = top - Vector((0, 0, drop))                         # the top of the shade
    g = MW.G()
    g.sweep(MW.spline([(0, 0, 0.0), (0.0, 0, -0.05), (0.022, 0, -0.085), (0.0, 0, -0.115), (-0.02, 0, -0.09)], 5), MW.circ(0.006, 8),
            [1.0] * 15 + [0.9, 0.8, 0.7, 0.5, 0.3, 0.0], M=Matrix.Translation(top))
    MW.chain(g, top - Vector((0, 0, 0.1)), low + Vector((0, 0, 0.03)), 0.05, 0.03, 0.0052, rnd)
    r = shade / 2
    ph = [rnd.uniform(0, TAU) for _ in range(3)]

    def dent(p, a):
        k = 1 + 0.03 * math.sin(2 * a + ph[0]) + 0.02 * math.sin(5 * a + ph[1])
        p.x, p.y = p.x * k, p.y * k
        p.z += 0.006 * math.sin(3 * a + ph[2]) * (math.hypot(p.x, p.y) / r)
        return p
    Ml = Matrix.Translation(low)
    prof = [(0.0, 0.03), (0.016, 0.03), (0.02, 0.012), (0.03, 0.0), (r * 0.5, -0.05), (r * 0.96, -0.115), (r, -0.125), (r * 0.985, -0.128),
            (r * 0.94, -0.118), (r * 0.48, -0.056), (0.026, -0.008), (0.0, -0.008)]
    g.lathe(MW.chaikin(prof, 1), 40, 0, Ml, f=dent)
    for k in range(3):                                         # three stays down to the burner ring
        a = TAU * k / 3 + ph[0]
        g.sweep([(0.024 * math.cos(a), 0.024 * math.sin(a), -0.01), (0.05 * math.cos(a), 0.05 * math.sin(a), -0.14), (0.045 * math.cos(a), 0.045 * math.sin(a), -0.27)],
                MW.circ(0.003, 6), M=Ml)
    Mb = Ml @ Matrix.Translation((0, 0, -0.36))                # the reservoir, burner and flame
    g.lathe(MW.chaikin([(0, 0.0), (0.03, 0.0), (0.058, 0.012), (0.066, 0.035), (0.058, 0.06), (0.03, 0.074), (0.018, 0.08), (0.016, 0.098), (0.024, 0.102), (0.024, 0.108), (0.0, 0.108)], 1), 28, 1, Mb)
    g.torus(Mb @ Matrix.Translation((0, 0, 0.088)), 0.047, 0.003, 28, 6)
    glass = MW.chaikin([(0.022, 0.108), (0.03, 0.125), (0.034, 0.15), (0.03, 0.18), (0.021, 0.215), (0.019, 0.27), (0.0175, 0.27), (0.0195, 0.215), (0.0285, 0.18), (0.0325, 0.15), (0.0285, 0.125), (0.0205, 0.108)], 1)
    g.lathe(glass, 28, 2, Mb, loop=True)
    fb = Mb @ Vector((0, 0, 0.108))
    sway = (rnd.uniform(-0.004, 0.004), rnd.uniform(-0.004, 0.004))
    MW.teardrop(g, fb, (0, 0, 1), 0.075, 0.013, 3, sway)
    MW.teardrop(g, fb + Vector((0, 0, 0.002)), (0, 0, 1), 0.036, 0.0075, 4, (0, 0), 12, 8)
    MW.teardrop(g, fb - Vector((0, 0, 0.004)), (0, 0, 1), 0.09, 0.019, 5, sway, 16, 12)
    me = g.mesh(name, [M["iron"], M["pewter"], mats.old_glass((0.9, 0.93, 0.88), 0.03, "MAT_sk_lamp_glass"), M["flame"], M["core"], M["veil"]])
    p = fb + Vector((0, 0, 0.04))
    return [_obj(col, name, me)], [(name, tuple(p), watts, colour, 0.06)]
