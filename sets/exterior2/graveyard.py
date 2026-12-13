"""exterior2 graveyard: the castle's burial ground on the rock shelf below the south-west tower.

Headstones, crosses, a ledger, two table tombs, an obelisk, an iron-railed plot, the open grave, the lychgate, a rubble wall and
crows. build(col, spec) is deterministic. Everything is modelled in code:
  * headstones are solid slabs made from a signed-distance outline (round, shouldered, gothic, slab, cross ...) on a grid that is
    coarse over the plain stone and fine (3.5 mm) wherever there is cut relief: lettering in worn Roman capitals (the method of
    cellar2/tombs.py, with more letters), skulls, hourglasses and ruled borders, real cut 6 to 12 mm;
  * plain masonry uses setkit.stone and castle.prisms; timber uses setkit.timber; iron setkit.metal;
  * crows are lofted bodies with separate feathers.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils import geometry as mgeo

SETS = Path(__file__).resolve().parent.parent
if str(SETS) not in sys.path:
    sys.path.append(str(SETS))
from setkit import castle as C  # noqa: E402
from setkit import core, landscape as L, mats, metal, stone, timber  # noqa: E402
from cellar2 import tombs as T  # noqa: E402
from castle_exterior2 import ground_z  # noqa: E402

PRE = "EXT2_Graveyard_"
MP = "MAT_ext2_graveyard_"

TEST_ZONES = ("land", "plants", "walls")
TEST_VIEWS = [
    ((-64.0, -36.5, -7.3), (-30.0, -13.0, 5.0), 24),            # 0 the Graveyard camera
    ((-56.0, -33.5, -7.0), (-52.0, -27.5, -9.0), 30),           # 1 medium over the open grave
    ((-61.0, -23.0, -7.6), (-56.0, -15.5, -6.5), 28),           # 2 the lychgate
]
LIGHTS = []
STATS = {}
TRIS = {}

ss = T.ss
unit = T.unit


# ----------------------------------------------------------------------------------------------------------- small numerics
def nz(x, z, f, seed, o=3, y=0.0):
    """Value noise 0..1 on plan or face coordinates (arrays of any shape)."""
    x = np.asarray(x, float)
    P = np.stack([x.ravel(), np.full(x.size, y + seed * 3.17), np.asarray(z, float).ravel()], 1)
    return T.fbm(P, f, int(seed), o).reshape(x.shape)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def sd_box(x, z, cx, cz, hx, hz, r=0.0):
    qx, qz = np.abs(x - cx) - (hx - r), np.abs(z - cz) - (hz - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qx, qz), 0) - r


def sd_circle(x, z, cx, cz, r):
    return np.hypot(x - cx, z - cz) - r


def sd_seg(x, z, a, b, r):
    ax, az = a
    bx, bz = b
    dx, dz = bx - ax, bz - az
    t = np.clip(((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz), 0, 1)
    return np.hypot(x - ax - t * dx, z - az - t * dz) - r


def sd_poly(x, z, pts):
    return T._sd_poly(x, z, pts)


def rot2(x, z, a):
    c, s = math.cos(a), math.sin(a)
    return c * x + s * z, -s * x + c * z


# ----------------------------------------------------------------------------------------------------------- more Roman capitals
# The cellar's glyph set (I H A C E F L T V X N K M O D B R S 1 7 4 2) lacks half the alphabet; these are cut in the same way
# (a thick and a thin stroke, convex serif brackets) from the same primitives. Cap height 1, baseline 0.
_sb, _sg, _sr, _ssg, _sp, _st, _sf, _sv, _ws = T._sd_box, T._sd_seg, T._sd_ring, T._serif, T._sd_path, T._stem, T._clipy, T._sd_poly, T._WS


def _g_G(x, y):
    d = _sr(x, y, 0.5, 0.5, 0.47, 0.51, 0.05, 0.135, 28, 348, math.pi, True)
    return np.minimum.reduce([d, _sb(x, y, 0.5, 0.9, 0.43, 0.49), _sb(x, y, 0.83, 0.89, 0.04, 0.49), _sb(x, y, 0.815, 0.87, 0.6, 0.81)])


def _g_P(x, y):
    return np.minimum.reduce([_st(x, y, 0.17), _sr(x, y, 0.5, 0.735, 0.33, 0.265, 0.05, 0.125, -90, 90), _sb(x, y, 0.17, 0.5, 0.95, 1.0), _sb(x, y, 0.17, 0.5, 0.455, 0.505),
                              _ssg(x, y, 0.17, False, _ws, 0.13), _ssg(x, y, 0.17, True, _ws, 0.13)])


def _g_U(x, y):
    bowl = _sr(x, y, 0.47, 0.34, 0.31, 0.34, 0.05, 0.13, 180, 360, -math.pi / 2)
    L_, R_ = _sb(x, y, 0.1, 0.235, 0.34, 1.0), _sb(x, y, 0.745, 0.795, 0.34, 1.0)
    return np.minimum.reduce([bowl, L_, R_, _ssg(x, y, 0.17, True, _ws, 0.13), _ssg(x, y, 0.77, True, 0.05, 0.1)])


def _g_W(x, y):
    d = _sf(np.minimum.reduce([_sg(x, y, (0.05, 1.0), (0.32, 0.0), 0.062, 0.05), _sg(x, y, (0.32, 0.0), (0.53, 0.96), 0.026, 0.026),
                               _sg(x, y, (0.53, 1.0), (0.74, 0.0), 0.062, 0.05), _sg(x, y, (0.74, 0.0), (1.0, 1.0), 0.026, 0.026)]), y, -0.01)
    return np.minimum.reduce([d, _ssg(x, y, 0.05, True, 0.14, 0.12), _ssg(x, y, 0.53, True, 0.14, 0.1), _ssg(x, y, 1.0, True, 0.05, 0.12)])


def _g_Y(x, y):
    d = _sf(np.minimum(_sg(x, y, (0.08, 1.0), (0.48, 0.45), 0.062, 0.05), _sg(x, y, (0.9, 1.0), (0.5, 0.45), 0.026, 0.03)), y, 0.4)
    return np.minimum.reduce([d, _sb(x, y, 0.425, 0.555, 0.0, 0.5), _ssg(x, y, 0.49), _ssg(x, y, 0.08, True, 0.14, 0.12), _ssg(x, y, 0.9, True, 0.05, 0.12)])


def _g_Z(x, y):
    d = np.minimum.reduce([_sb(x, y, 0.08, 0.8, 0.945, 1.0), _sb(x, y, 0.08, 0.84, 0.0, 0.058), _sf(_sg(x, y, (0.76, 0.98), (0.1, 0.03), 0.04, 0.05), y),
                           _sb(x, y, 0.08, 0.135, 0.8, 1.0), _sb(x, y, 0.75, 0.805, 0.0, 0.2)])
    return d


def _g_0(x, y):
    return _sr(x, y, 0.4, 0.5, 0.34, 0.5, 0.05, 0.12, 0, 360)


def _g_3(x, y):
    return np.minimum.reduce([_sr(x, y, 0.4, 0.745, 0.3, 0.255, 0.045, 0.1, -110, 140), _sr(x, y, 0.4, 0.27, 0.33, 0.27, 0.05, 0.12, -125, 112), _sb(x, y, 0.09, 0.16, 0.75, 0.86)])


def _g_5(x, y):
    d = _sp(x, y, [(0.66, 0.96), (0.2, 0.95), (0.15, 0.58), (0.36, 0.64), (0.56, 0.54), (0.66, 0.31), (0.55, 0.09), (0.34, 0.0), (0.1, 0.07)],
            [0.024, 0.03, 0.036, 0.05, 0.06, 0.06, 0.055, 0.045, 0.028])
    return np.minimum.reduce([d, _sb(x, y, 0.15, 0.66, 0.95, 1.0), _sb(x, y, 0.62, 0.67, 0.8, 1.0)])


def _g_6(x, y):
    bowl = _sr(x, y, 0.4, 0.3, 0.33, 0.3, 0.05, 0.12, 0, 360)
    arm = _sp(x, y, [(0.08, 0.3), (0.1, 0.58), (0.24, 0.86), (0.45, 0.99), (0.62, 0.94)], [0.062, 0.058, 0.05, 0.035, 0.024])
    return np.minimum(bowl, arm)


def _g_9(x, y):
    return _g_6(0.8 - x, 1.0 - y)


def _g_8(x, y):
    return np.minimum(_sr(x, y, 0.4, 0.765, 0.26, 0.24, 0.04, 0.09, 0, 360), _sr(x, y, 0.4, 0.27, 0.32, 0.27, 0.045, 0.12, 0, 360))


def _g_H(x, y):
    return np.minimum.reduce([_st(x, y, 0.17), _st(x, y, 0.63), _sb(x, y, 0.17, 0.63, 0.46, 0.54)] + [_ssg(x, y, xc, t) for xc in (0.17, 0.63) for t in (False, True)])


GL = dict(T._GL)
GL.update({"H": (0.80, _g_H), "G": (0.96, _g_G), "P": (0.74, _g_P), "U": (0.92, _g_U), "W": (1.34, _g_W), "Y": (0.96, _g_Y), "Z": (0.86, _g_Z),
           "0": (0.80, _g_0), "3": (0.68, _g_3), "5": (0.68, _g_5), "6": (0.80, _g_6), "8": (0.74, _g_8), "9": (0.80, _g_9)})


def text_sdf(lines, cell, width, res=0.0007, gap=1.5, seed=0, uneven=1.0):
    """The method of cellar2.tombs.text_sdf (centred lines of Roman capitals, each letter a little different) with the extra letters.
    Returns (sd image in metres, negative inside the letters, row 0 at the top; height in metres)."""
    rng = np.random.RandomState(seed + 7)
    tr = 0.1
    plan, tot = [], 0.0
    for li, line in enumerate(lines):
        sc = line[1] if isinstance(line, tuple) else 1.0
        txt = line[0] if isinstance(line, tuple) else line
        Hc = 7 * cell * sc
        un = sum(GL.get(ch, GL[" "])[0] for ch in txt) + tr * (len(txt) - 1)
        if un * Hc > width * 0.95:
            Hc = width * 0.95 / un
        plan.append((txt, Hc, un))
        tot += Hc + (gap * cell * 1.2 if li else 0.0)
    height = tot + 0.03
    nx, ny = int(round(width / res)), int(round(height / res))
    img = np.full((ny, nx), 0.02, np.float32)
    yb = (height - tot) / 2
    for li, (txt, Hc, un) in enumerate(plan):
        yb += Hc + (gap * cell * 1.2 if li else 0.0)
        ox = (width - un * Hc) / 2
        for ch in txt:
            wd, fn = GL.get(ch, GL[" "])
            if fn is not None:
                h = Hc * (1 + uneven * np.clip(rng.normal(0, 0.025), -0.05, 0.05))
                rot = uneven * np.clip(rng.normal(0, 0.012), -0.03, 0.03)
                dy = uneven * rng.normal(0, 0.012) * h
                dw = 0.021 + uneven * rng.normal(0, 0.005)
                pad = 0.012
                j0, j1 = max(int((ox - pad) / res), 0), min(int((ox + wd * h + pad) / res) + 1, nx)
                i0, i1 = max(int((yb - h - pad - abs(dy)) / res), 0), min(int((yb + pad + abs(dy)) / res) + 1, ny)
                if j1 > j0 and i1 > i0:
                    jj, ii = np.meshgrid((np.arange(j0, j1) + 0.5) * res, (np.arange(i0, i1) + 0.5) * res)
                    gx, gy = (jj - ox) / h, (yb + dy - ii) / h
                    cx, cy = wd / 2, 0.5
                    c, s = math.cos(rot), math.sin(rot)
                    ux, uy = gx - cx, gy - cy
                    gx, gy = cx + c * ux + s * uy, cy - s * ux + c * uy
                    sd = ((fn(gx, gy) - dw) * h).astype(np.float32)
                    img[i0:i1, j0:j1] = np.minimum(img[i0:i1, j0:j1], sd)
            ox += (wd + tr) * Hc
    return img, height


# ----------------------------------------------------------------------------------------------------------- materials
def _mat(name, make):
    m = bpy.data.materials.get(name)
    if m is None:
        g = L._M()._G(name)
        make(g)
        m = g.m
    return m


def stone_mat():
    """Headstone stone: the castle's grey limestone made finer for a camera within a metre: honed faces that keep the letters legible, rain
    streaks, grey-green lichen and moss (attribute h2m: R tone, G soot, B moss and lichen, A arris dirt and the dark of cut letters), wet with the castle."""
    def make(g):
        big, med, fine = g.noise(0.3, 5.0, 0.6), g.noise(5.0, 7.0, 0.66), g.noise(70.0, 4.0, 0.7)
        mp = g.nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1.8, 1.8, 0.1)
        g.nt.links.new(g.pos, mp.inputs["Vector"])
        streak = g.noise(1.0, 6.0, 0.65, mp.outputs[0])
        tone = g.math("ADD", g.math("ADD", g.math("MULTIPLY", g.R, 0.55), g.math("MULTIPLY", med, 0.3)), 0.07)
        col = g.ramp(tone, [(0.2, (0.075, 0.07, 0.064)), (0.5, (0.15, 0.142, 0.128)), (0.85, (0.26, 0.245, 0.21))])
        col = g.mix(g.ramp(big, [(0.45, (0,) * 3), (0.7, (0.5,) * 3)]), col, (0.12, 0.1, 0.07))
        col = g.mix(g.ramp(streak, [(0.46, (0,) * 3), (0.7, (0.8,) * 3)]), col, g.mix(1.0, col, (0.3, 0.3, 0.3), "MULTIPLY"))
        col = g.mix(g.math("MULTIPLY", g.G, 0.8, True), col, (0.02, 0.019, 0.018))
        lich = g.math("MULTIPLY", g.ramp(g.noise(23.0, 6.0, 0.72), [(0.5, (0,) * 3), (0.62, (1,) * 3)]), g.math("MULTIPLY", g.B, 1.6, True))
        col = g.mix(lich, col, g.mix(g.ramp(fine, [(0.3, (0,) * 3), (0.8, (1,) * 3)]), (0.2, 0.215, 0.14), (0.32, 0.31, 0.2)))
        mossm = g.math("MULTIPLY", g.ramp(g.noise(8.0, 6.0, 0.7), [(0.45, (0,) * 3), (0.6, (1,) * 3)]), g.math("MULTIPLY", g.B, 1.0, True))
        col = g.mix(mossm, col, g.ramp(fine, [(0.3, (0.016, 0.026, 0.008)), (0.7, (0.055, 0.07, 0.026))]))
        col = g.mix(g.A, col, g.mix(1.0, col, (0.42, 0.41, 0.4), "MULTIPLY"))
        L.wet_finish(g, col, 0.84, L.wet_node(g), None, 0.45, 0.45)
        g.bump(g.math("ADD", g.math("MULTIPLY", fine, 0.6), g.math("MULTIPLY", med, 0.8)), 0.6, 0.0035)
    return _mat(MP + "stone", make)


def feather_mat():
    """Crow feathers: black with a blue-violet sheen, barbs drawn along the bird (object coordinates), different on every bird, wet with the rest."""
    def make(g):
        oi = g.nt.nodes.new("ShaderNodeObjectInfo")
        tc = g.nt.nodes.new("ShaderNodeTexCoord")
        mp = g.nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (12.0, 220.0, 220.0)
        g.nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        barbs = g.noise(1.0, 4.0, 0.62, mp.outputs[0])
        fine = g.noise(300.0, 3.0, 0.6)
        r = g.math("ADD", g.math("MULTIPLY", oi.outputs["Random"], 0.25), g.math("MULTIPLY", barbs, 0.75))
        L.wet_finish(g, g.ramp(r, [(0.2, (0.006, 0.006, 0.008)), (0.8, (0.032, 0.034, 0.046))]), 0.4, L.wet_node(g), None, 0.28, 0.6)
        g.bsdf.inputs["Coat Weight"].default_value = 0.3
        g.bsdf.inputs["Coat Roughness"].default_value = 0.2
        g.bump(g.math("ADD", g.math("MULTIPLY", barbs, 0.8), g.math("MULTIPLY", fine, 0.2)), 0.7, 0.0012)
    return _mat(MP + "feather", make)


def horn_mat():
    def make(g):
        L.wet_finish(g, g.ramp(g.noise(60.0, 3.0, 0.6), [(0.3, (0.012, 0.012, 0.013)), (0.7, (0.04, 0.038, 0.036))]), 0.35, L.wet_node(g), None, 0.22, 0.6)
    return _mat(MP + "horn", make)


def water_mat():
    return L.water()


# ----------------------------------------------------------------------------------------------------------- carved ornaments
def skull_cut(x, z, cx, cz, s, seed, depth=1.0, bones=True):
    """A worn memento-mori skull (about s tall) with crossed bones under it, as cut depth in metres (>= 0). Eroded, asymmetric."""
    tilt = 0.05 * math.sin(seed * 1.7)
    u, v = rot2((x - cx) / s, (z - cz) / s, tilt)
    u = u * (1.0 + 0.04 * math.cos(seed))
    er = (nz(x, z, 38, seed + 31) - 0.5) * 0.045
    cran = np.hypot(u / 0.40, (v - 0.13) / 0.375) * 0.375 - 0.375
    face = sd_poly(u, v, [(-0.30, 0.12), (0.30, 0.12), (0.275, -0.14), (0.20, -0.27), (-0.20, -0.27), (-0.275, -0.14)])
    mand = sd_poly(u, v, [(-0.235, -0.21), (0.235, -0.21), (0.20, -0.42), (0.10, -0.50), (-0.10, -0.50), (-0.20, -0.42)])
    out = smin(smin(cran, face, 0.11), mand, 0.04) + er
    wear = 0.62 + 0.38 * nz(x, z, 11, seed + 33)
    cut = 0.0048 * ss(-out * s / 0.0032)
    for sg in (-1, 1):                                                            # eye sockets: squarish, slanting, deep
        ou, ov = rot2(u - sg * 0.165, v - 0.055, -sg * 0.2)
        q = (np.abs(ou / 0.112) ** 2.6 + np.abs(ov / 0.092) ** 2.6) ** (1 / 2.6) - 1
        cut = cut + 0.0075 * ss(-(q * 0.092 + er * 0.6) * s / 0.003)
        zy = sd_seg(u, v, (sg * 0.30, 0.0), (sg * 0.17, -0.12), 0.012)            # cheek bone
        cut = cut + 0.0016 * ss(-zy * s / 0.0022)
    nose = sd_poly(u, v, [(-0.032, 0.005), (0.032, 0.005), (0.072, -0.135), (0.0, -0.105), (-0.072, -0.135)]) + er * 0.5
    cut = cut + 0.0042 * ss(-nose * s / 0.0028)
    for i in range(-3, 4):                                                        # teeth
        tooth = sd_box(u, v, i * 0.043 + 0.01 * math.sin(i * 2 + seed), -0.225, 0.0105, 0.04)
        cut = cut + 0.0028 * ss(-tooth * s / 0.0018) * (0.5 + 0.5 * nz(x, z, 90, seed + i))
    cut = cut + 0.0022 * ss(-(sd_seg(u, v, (-0.18, -0.265), (0.18, -0.26), 0.006)) * s / 0.0018)
    suture = np.abs(nz(u * 0.5, v * 0.5, 4.5, seed + 35) - 0.5) < 0.012
    cut = cut + 0.0022 * suture * ss(-cran * s / 0.01)
    bones_on, bones_ = bones, None
    bones = None
    for sg in (-1, 1):
        a, b = (sg * 0.36, -0.6), (-sg * 0.36, -0.86)
        bd = sd_seg(u, v, a, b, 0.036)
        for e in (a, b):
            bd = np.minimum(bd, np.minimum(sd_circle(u, v, e[0] + 0.045 * np.sign(e[0]), e[1] + 0.035, 0.05), sd_circle(u, v, e[0] - 0.01, e[1] - 0.045 * np.sign(e[1] + 0.78), 0.05)))
        bones = bd if bones is None else np.minimum(bones, bd)
    if bones is not None and bones_on:
        cut = cut + 0.0045 * ss(-(bones + er * 0.7) * s / 0.003)
    return cut * wear * depth


def hourglass_cut(x, z, cx, cz, s, seed, depth=1.0):
    u, v = rot2((x - cx) / s, (z - cz) / s, 0.04 * math.sin(seed))
    er = (nz(x, z, 40, seed + 41) - 0.5) * 0.03
    up = sd_poly(u, v, [(-0.36, 0.44), (0.36, 0.44), (0.035, 0.02), (-0.035, 0.02)])
    lo = sd_poly(u, v, [(-0.035, -0.02), (0.035, -0.02), (0.36, -0.44), (-0.36, -0.44)])
    line = lambda d, w: ss((w - np.abs(d + er)) * s / 0.0016)       # noqa: E731
    cut = 0.0055 * np.maximum(line(up, 0.03), line(lo, 0.03))
    cut = cut + 0.0045 * ss(-(sd_box(u, v, 0, 0.47, 0.44, 0.03) + er) * s / 0.0025) + 0.0045 * ss(-(sd_box(u, v, 0, -0.47, 0.44, 0.03) + er) * s / 0.0025)
    for sg in (-1, 1):
        cut = cut + 0.0045 * ss(-(sd_seg(u, v, (sg * 0.41, 0.46), (sg * 0.41, -0.46), 0.017) + er) * s / 0.0022)
    cut = cut + 0.0035 * ss(-(sd_poly(u, v, [(-0.22, -0.40), (0.22, -0.40), (0.08, -0.22), (-0.08, -0.22)]) + er) * s / 0.0022)          # sand heaped below
    return cut * (0.65 + 0.35 * nz(x, z, 12, seed + 43)) * depth


def border_cut(D, seed, x, z, depth=1.0, inset=0.036, wide=1):
    """Ruled grooves following the outline of any stone (a contour of its distance field), the worn kind."""
    er = (nz(x, z, 33, seed + 51) - 0.5) * 0.002
    g1 = ss((0.0042 - np.abs(D + inset + er)) / 0.0016) * 0.0052
    g2 = ss((0.0026 - np.abs(D + inset + 0.0135 + er)) / 0.0012) * 0.0034 if wide else 0.0
    return (g1 + g2) * (0.6 + 0.4 * nz(x, z, 9, seed + 52)) * depth


# ----------------------------------------------------------------------------------------------------------- slab builder
def _chains(edges):
    """Directed boundary edges [(a, b), ..] -> closed loops of vertex ids."""
    nxt = {}
    for a, b in edges:
        nxt.setdefault(a, []).append(b)
    loops = []
    for a0 in list(nxt):
        while nxt.get(a0):
            loop, a = [a0], nxt[a0].pop()
            guard = 0
            while a != a0 and guard < 100000:
                loop.append(a)
                lst = nxt.get(a)
                if not lst:
                    break
                a = lst.pop()
                guard += 1
            if len(loop) >= 3:
                loops.append(loop)
    return loops


def build_slab(sd, bbox, thick, c, k, cut_fn, seed, r0=0.013, tone=0.5, tilt=1.0, lichen=0.5, damp=0.5, zbase=0.0):
    """A solid slab in local coordinates: x across, z up, front face at -y (so it is seen from -y). sd(x, z): negative inside its
    outline. cut_fn(x, z, d): relief cut into the front, metres. Grid c over plain stone and c/k wherever there is relief.
    Returns dict(V, F (list of face arrays), A (h2m attributes), n_front)."""
    x0, x1, z0, z1 = bbox
    f = c / k
    nx, nz_ = int(np.ceil((x1 - x0) / c)) + 4, int(np.ceil((z1 - z0) / c)) + 4
    ox, oz = x0 - 2 * c, z0 - 2 * c
    NI, NJ = nx * k + 1, nz_ * k + 1
    xs, zs = ox + f * np.arange(NI), oz + f * np.arange(NJ)
    XX, ZZ = np.meshgrid(xs, zs, indexing="ij")
    D = sd(XX, ZZ)
    R = np.zeros((nx, nz_), bool)
    if k > 1:
        act = cut_fn(XX, ZZ, np.maximum(-D, 0)) > 2e-4
        ac = np.zeros((nx, nz_), bool)
        for a in range(k + 1):
            for b in range(k + 1):
                ac |= act[a:a + nx * k:k, b:b + nz_ * k:k]
        R = ac.copy()
        R &= D[k // 2:nx * k:k, k // 2:nz_ * k:k] < -1.8 * c
    ci, cj = np.meshgrid(np.arange(nx), np.arange(nz_), indexing="ij")
    ui, uj = ci[~R], cj[~R]
    dmin = np.minimum.reduce([D[ui * k, uj * k], D[(ui + 1) * k, uj * k], D[(ui + 1) * k, (uj + 1) * k], D[ui * k, (uj + 1) * k]])
    ui, uj = ui[dmin <= 0], uj[dmin <= 0]
    Rp = np.pad(R, 1)
    nb = np.stack([Rp[ui + 1, uj], Rp[ui + 2, uj + 1], Rp[ui + 1, uj + 2], Rp[ui, uj + 1]], 1)          # below, right, above, left are refined
    plain = ~nb.any(1)
    key = lambda I, J: I * NJ + J        # noqa: E731
    I0, J0 = ui[plain] * k, uj[plain] * k
    quads = [np.stack([key(I0, J0), key(I0 + k, J0), key(I0 + k, J0 + k), key(I0, J0 + k)], 1)]
    ngons, lerps = {}, []
    for i, j, (bb, rr, tt, ll) in zip(ui[~plain], uj[~plain], nb[~plain]):
        a0, b0 = i * k, j * k
        corner = [(a0, b0), (a0 + k, b0), (a0 + k, b0 + k), (a0, b0 + k)]
        ring = [corner[0]]
        for side, flag in enumerate((bb, rr, tt, ll)):
            if flag:
                p, q = corner[side], corner[(side + 1) % 4]
                for t in range(1, k):
                    pt = (p[0] + (q[0] - p[0]) * t // k, p[1] + (q[1] - p[1]) * t // k)
                    ring.append(pt)
                    lerps.append((key(*pt), key(*p), key(*q), t / k))
            ring.append(corner[(side + 1) % 4])
        ring = ring[:-1]
        ngons.setdefault(len(ring), []).append([key(*p) for p in ring])
    if R.any():
        ri, rj = ci[R], cj[R]
        a, b = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        I = (ri[:, None] * k + a.ravel()[None]).ravel()
        J = (rj[:, None] * k + b.ravel()[None]).ravel()
        quads.append(np.stack([key(I, J), key(I + 1, J), key(I + 1, J + 1), key(I, J + 1)], 1))
    quads = np.concatenate(quads)
    allk = np.concatenate([quads.ravel()] + [np.array(v).ravel() for v in ngons.values()])
    uk = np.unique(allk)
    remap = lambda a: np.searchsorted(uk, a)        # noqa: E731
    quads = remap(quads)
    ngons = {n: remap(np.array(v)) for n, v in ngons.items()}
    lerps = [(remap(a), remap(b), remap(c_), t) for a, b, c_, t in lerps]
    Ii, Jj = uk // NJ, uk % NJ
    px, pz = xs[Ii].copy(), zs[Jj].copy()
    Dv = D[Ii, Jj].copy()
    for _ in range(3):                                                  # vertices outside the outline slide onto it
        out = Dv > 0
        if not out.any():
            break
        e = 6e-4
        gx = (sd(px[out] + e, pz[out]) - sd(px[out] - e, pz[out])) / (2 * e)
        gz = (sd(px[out], pz[out] + e) - sd(px[out], pz[out] - e)) / (2 * e)
        gn = np.hypot(gx, gz) + 1e-9
        px[out] -= Dv[out] * gx / gn
        pz[out] -= Dv[out] * gz / gn
        Dv = sd(px, pz)
    d = np.maximum(-Dv, 0)
    cutv = cut_fn(px, pz, d)
    rr = r0 * (0.6 + 0.8 * nz(px, pz, 9, seed + 1)) * (1 + 1.6 * ss((nz(px, pz, 31, seed + 2) - 0.72) * 6))
    u = np.clip(d / rr, 0, 1)
    bev = rr * (1 - np.sqrt(np.maximum(1 - (1 - u) ** 2, 0)))
    pits = 0.003 * ss((nz(px, pz, 19, seed + 4) - 0.72) * 9) * (0.4 + ss(u * 3))
    yf = -thick / 2 + bev + 0.0016 * (nz(px, pz, 4.2, seed + 3, 2) - 0.5) * 2 + 0.0005 * (nz(px, pz, 27, seed + 5, 2) - 0.5) * 2 + pits + cutv
    for v_, a_, b_, t_ in lerps:                                         # a fine vertex on the edge of a plain cell lies exactly on that edge
        yf[v_] = yf[a_] * (1 - t_) + yf[b_] * t_
    # boundary edges
    ed = [np.stack([quads[:, i], quads[:, (i + 1) % 4]], 1) for i in range(4)] + [np.stack([p[:, i], p[:, (i + 1) % n]], 1) for n, p in ngons.items() for i in range(n)]
    ed = np.concatenate(ed)
    kk = np.minimum(ed[:, 0], ed[:, 1]).astype(np.int64) * (len(uk) + 1) + np.maximum(ed[:, 0], ed[:, 1])
    _, inv, cnt = np.unique(kk, return_inverse=True, return_counts=True)
    bd = ed[cnt[inv] == 1]
    loops = _chains([tuple(e) for e in bd])
    nf = len(uk)
    Vf = np.stack([px, yf, pz], 1)
    Vc, Vs, Vb, F_side, F_back = [], [], [], [], []
    base = nf
    for lp in loops:
        lp = np.array(lp)
        n = len(lp)
        zz = pz[lp]
        yb = thick / 2 - 0.004 + 0.012 * tilt * (1 - (zz - z0) / max(z1 - z0, 0.3)) + 0.0025 * (nz(px[lp], zz, 15, seed + 6) - 0.5)
        Vc.append(Vf[lp])
        Vs.append(np.stack([px[lp], yb, zz], 1))
        Vb.append(np.stack([px[lp], yb, zz], 1))
        fc, bw, bf = base, base + n, base + 2 * n
        j = np.arange(n)
        F_side.append(np.stack([fc + j, bw + j, bw + (j + 1) % n, fc + (j + 1) % n], 1))
        pts = np.stack([px[lp], yb, zz], 1)
        idx, last = [0], 0
        for i in range(1, n):
            if np.linalg.norm(pts[i] - pts[last]) > 2e-5:
                idx.append(i)
                last = i
        if len(idx) >= 3:
            poly = [Vector(pts[i]) for i in idx]
            for t in mgeo.tessellate_polygon([poly]):
                a, b, c_ = (idx[q] for q in t)
                nrm = np.cross(pts[b] - pts[a], pts[c_] - pts[a])
                tri = [bf + a, bf + b, bf + c_] if nrm[1] > 0 else [bf + a, bf + c_, bf + b]
                F_back.append(tri)
        base += 3 * n
    V = np.concatenate([Vf] + [np.concatenate([c_, s_, b_]) for c_, s_, b_ in zip(Vc, Vs, Vb)]) if Vs else Vf
    F = [quads] + [np.array(v) for v in ngons.values()]
    if F_side:
        F.append(np.concatenate(F_side))
    if F_back:
        F.append(np.array(F_back))
    # colours: R tone, G soot, B damp and moss (low on the stone, patches of lichen), A arris dirt and the dark of cut letters
    X, Z = V[:, 0], V[:, 2]
    cutall = np.concatenate([cutv, np.zeros(len(V) - nf)])
    dall = np.concatenate([d, np.zeros(len(V) - nf)])
    low = np.clip((0.24 - Z) / 0.3, 0, 1) ** 0.8
    patch = ss((nz(X, Z, 6.5, seed + 7, y=2.0) - (0.74 - 0.14 * lichen)) * 9)
    A = np.zeros((len(V), 4), np.float32)
    A[:, 0] = np.clip(tone + 0.3 * (nz(X, Z, 5, seed + 8) - 0.5), 0, 1)
    A[:, 1] = np.clip(0.18 * nz(X, Z, 3.2, seed + 9) + 0.3 * ss(cutall / 0.006) + 0.15 * low, 0, 1)
    A[:, 2] = np.clip(damp * 0.45 * low + 0.85 * patch * lichen + 0.25 * low * nz(X, Z, 14, seed + 10), 0, 1)
    A[:, 3] = np.clip(0.55 * ss(1 - dall / 0.016) + 0.95 * ss(cutall / 0.0035) + 0.15, 0, 1)
    return dict(V=V.astype(np.float32), F=F, A=A, nf=nf, ring=sum(len(lp) for lp in loops))


def stone_object(col, name, S, mat=None, M=None):
    """Make the object from build_slab output; M: 4x4 numpy (rotation, translation) applied to the vertices."""
    V = S["V"].astype(float)
    if M is not None:
        V = V @ M[:3, :3].T + M[:3, 3]
    TRIS[name] = sum(len(f) * (len(f[0]) - 2) for f in S["F"])
    return L.mesh(col, name, V, S["F"], mat or stone_mat(), True, ("h2m", S["A"]))


# ----------------------------------------------------------------------------------------------------------- headstone designs
FIRST = ["MARGARET", "ELIZABETH", "THOMAS", "IOHN", "HESTER", "EDMUND", "SARAH", "ABEL", "REUBEN", "DOROTHY", "PRUDENCE", "EBENEZER", "MARTHA", "ROBERT", "AMBROSE", "CATHERINE",
         "HANNAH", "SILAS", "WILLIAM", "ISABEL", "BARNABAS", "CONSTANCE", "MARY", "GILES", "HUMPHREY", "TABITHA", "ANNE", "SAMUEL"]
LAST = ["HOLLINGWORTH", "GRAYSTOKE", "WYLDE", "ASHBY", "MORTLAKE", "FENWICK", "BLACKTHORN", "CROFT", "DUNMOW", "WHITLOCK", "SELWYN", "PRATT", "MARLOWE", "VANE", "OAKLEY", "BARROW",
        "CHANDLER", "DRURY", "HASKETT", "TREWIN", "KESTLE", "AMORY"]
MONTH = ["MARCH", "APRIL", "MAY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER", "FEBRUARY"]
HEAD = ["HERE LYETH", "IN MEMORY OF", "HERE LIES", "REST IN PEACE"]
VERSE = ["MEMENTO MORI", "THY WILL BE DONE", "PRAY FOR HIS SOUL", "FLEETING IS LIFE", "ALSO HIS WIFE", "DEATH IS GAIN", "WAKE NOT THE SLEEPER"]


def epitaph(rng, nlines):
    """Invented names and dates before 1816, as (text, scale) lines for text_sdf."""
    first, last = FIRST[rng.integers(len(FIRST))], LAST[rng.integers(len(LAST))]
    year = int(rng.integers(1688, 1816))
    day = int(rng.integers(1, 29))
    age = int(rng.integers(3, 88))
    head = HEAD[rng.integers(len(HEAD))]
    L_ = [(head, 0.85), (first, 1.0), (last, 1.0), (f"DIED {day} {MONTH[rng.integers(len(MONTH))]}", 0.85), (f"{year} AGED {age}", 0.85)]
    if nlines >= 6:
        L_.append((VERSE[rng.integers(len(VERSE))], 0.8))
    if nlines <= 4:
        L_ = [L_[0], L_[1], L_[2], L_[4]]
    if nlines <= 3:
        L_ = [L_[1], L_[2], (f"{year}", 0.8)]
    return L_


_BO = {}


def base_outline(kind, w, h, rng, seed):
    """sd(x, z) of the plain outline, z = 0 at the ground (the foot runs down to -0.45) and (bbox)."""
    hw, zb = w / 2, (0.0 if kind == "plate" else -0.4 if kind in ("latin", "wheel") else -0.3)
    if kind == "plate":
        sd = lambda x, z: sd_box(x, z, 0, h / 2, hw, h / 2, 0.03)      # noqa: E731
    elif kind == "round":
        top = h - hw
        sd = lambda x, z: np.minimum(sd_box(x, z, 0, (zb + top) / 2, hw, (top - zb) / 2), sd_circle(x, z, 0, top, hw))      # noqa: E731
    elif kind == "gothic":
        spring = h - 0.62 * w
        rise = h - spring
        R = (rise * rise + hw * hw) / (2 * hw)

        def sd(x, z):
            rect = sd_box(x, z, 0, (zb + h) / 2, hw, (h - zb) / 2)
            arch = np.maximum(np.hypot(x - (R - hw), z - spring) - R, np.hypot(x + (R - hw), z - spring) - R)
            return np.maximum(rect, np.where(z > spring, arch, -9.0))
    elif kind == "shouldered":
        sh = 0.14 + 0.06 * rng.random()
        _BO["sh"] = sh
        nw = hw * (0.58 + 0.1 * rng.random())

        def sd(x, z):
            body = sd_box(x, z, 0, (zb + h - sh) / 2, hw, (h - sh - zb) / 2, 0.012)
            neck = sd_box(x, z, 0, (zb + h) / 2, nw, (h - zb) / 2, 0.03)
            return smin(body, neck, 0.05)
    elif kind in ("slab", "stump"):
        sag = 0.03 + 0.04 * rng.random()
        Ra = (hw * hw + sag * sag) / (2 * sag)

        def sd(x, z):
            return np.maximum(sd_box(x, z, 0, (zb + h) / 2, hw, (h - zb) / 2, 0.035), np.hypot(x, z - (h - sag - Ra)) - Ra)
    elif kind == "wheel":
        R = 0.5 * w * 0.72
        zc = h - R - 0.07
        sd = lambda x, z: smin(smin(sd_circle(x, z, 0, zc, R), sd_box(x, z, 0, zc, hw, 0.075, 0.025), 0.05),       # noqa: E731
                               smin(sd_box(x, z, 0, zc + (R + 0.1) / 2, 0.075, (R + 0.1) / 2, 0.02), sd_box(x, z, 0, (zb + zc) / 2, 0.115, (zc - zb) / 2, 0.01), 0.05), 0.05)
    elif kind == "latin":
        za = h * 0.70
        sd = lambda x, z: smin(sd_box(x, z, 0, (zb + h) / 2, 0.135, (h - zb) / 2, 0.012), sd_box(x, z, 0, za, hw, 0.115, 0.012), 0.05)      # noqa: E731
    else:
        raise ValueError(kind)
    return sd, (-hw - 0.03, hw + 0.03, zb - 0.02, h + 0.03)


def with_noise(sd0, seed, amp=0.004):
    def f(x, z):
        return sd0(x, z) + amp * (2 * nz(x, z, 11, seed + 60) - 1) + 0.0015 * (2 * nz(x, z, 47, seed + 61) - 1)
    return f


def with_chips(sd0, bbox, rng, n, zmin=0.08):
    bites = []
    tries = 0
    while len(bites) < n and tries < 400:
        tries += 1
        px, pz = rng.uniform(bbox[0], bbox[1]), rng.uniform(max(bbox[2], zmin), bbox[3])
        if abs(float(sd0(np.array(px), np.array(pz)))) < 0.012:
            bites.append((px, pz, rng.uniform(0.018, 0.06)))

    def f(x, z):
        d = sd0(x, z)
        for px, pz, r in bites:
            d = -smin(-d, np.hypot(x - px, z - pz) - r * (0.8 + 0.5 * nz(x, z, 25, int(px * 100) % 97)), 0.014)
        return d
    return f, bites


def design(kind, w, h, thick, seed, detail, ornament="skull", lines=None, border=False, bones=True, snap=None, cell=None, grid=None, nlines=None):
    """Everything about one headstone in its own coordinates: outline sd, bbox, relief function and grid. snap = (z, slope, which)
    cuts the stone across at a jagged break and keeps the 'low' or the 'high' piece."""
    rng = np.random.default_rng(seed)
    sd0, bbox = base_outline(kind, w, h, rng, seed)
    sd1 = with_noise(sd0, seed)
    sd2, _ = with_chips(sd1, bbox, rng, int(rng.integers(1, 4)) if detail != "far" else 1)
    sd = sd2
    if snap is not None:
        hb, slope, which = snap
        jag = lambda x, z: z - (hb + slope * x + 0.03 * (nz(x, z, 9, seed + 70) - 0.5) * 2 + 0.012 * (nz(x, z, 41, seed + 71) - 0.5) * 2)    # noqa: E731
        sd = (lambda x, z: np.maximum(sd2(x, z), jag(x, z))) if which == "low" else (lambda x, z: np.maximum(sd2(x, z), -jag(x, z)))      # noqa: E731
        if which == "high":
            bbox = (bbox[0], bbox[1], hb - 0.12 - abs(slope) * w, bbox[3])
        else:
            bbox = (bbox[0], bbox[1], bbox[2], hb + 0.12 + abs(slope) * w)
    cuts = []
    info = {}
    if detail == "near" and kind in ("round", "gothic", "shouldered", "slab", "stump", "plate"):
        hw = w / 2
        zu = {"round": h - 0.55 * hw, "gothic": h - 0.62 * w + 0.12 * w, "shouldered": h - 0.10, "slab": h - 0.10, "stump": h - 0.10, "plate": h - 0.08}[kind]
        nl = nlines or (4 if h > 0.8 else 3)
        cell = cell or float(np.clip(w * 0.0125, 0.0072, 0.0098))
        lines = lines or epitaph(rng, nl)
        pw = w * (0.86 if kind != "plate" else 0.8)
        gp = 2.5 if kind == "plate" else 1.5
        img, ht = text_sdf(lines, cell, pw, seed=seed, gap=gp)
        s_o = min(0.17, w * 0.30)
        if kind == "plate":
            ornament = None
        z_o = zu - 0.03 - 0.5 * s_o
        t_top = z_o - (1.05 if (bones or ornament != 'skull') else 0.62) * s_o - 0.035 if ornament else zu - 0.06
        if ornament and t_top - ht < 0.12:
            ornament, t_top = None, zu - 0.06
        if t_top - ht < 0.08 and len(lines) > 3:
            lines = lines[:3]
            img, ht = text_sdf(lines, cell, pw, seed=seed, gap=gp)
        if kind == "plate":
            t_top = h / 2 + ht / 2 - 0.015
        elif not ornament:
            t_top = 0.5 * (0.3 + (zu - 0.06 if kind != "shouldered" else h - _BO["sh"] - 0.05)) + ht / 2
        if kind == "shouldered":
            t_top = min(t_top, h - _BO["sh"] - 0.05)
        info = dict(lines=lines, ornament=ornament, t_top=t_top, z_o=z_o, s_o=s_o)

        def cut(x, z, d, img=img, ht=ht, pw=pw, t_top=t_top, ornament=ornament, z_o=z_o, s_o=s_o):
            sdv = T.sample_field(img, pw, ht, x + pw / 2, (t_top + 0.015) - z)
            lt = np.clip(-sdv * 3.4, 0, 0.0115) * (0.8 + 0.2 * nz(x, z, 13, seed + 80)) * (0.88 + 0.12 * nz(x, z, 60, seed + 81))
            lt = np.where((np.abs(x) < pw / 2) & (z < t_top + 0.015) & (z > t_top - ht), lt, 0.0)
            tot = lt
            if ornament == "skull":
                tot = tot + skull_cut(x, z, 0.0, z_o, s_o, seed + 5, bones=bones)
            elif ornament == "hourglass":
                tot = tot + hourglass_cut(x, z, 0.0, z_o, s_o * 1.15, seed + 6)
            if border:
                tot = tot + border_cut(sd0(x, z), seed, x, z)
            return tot
        cuts.append(cut)
    elif detail == "near" and kind in ("wheel", "latin"):
        grid = grid or (0.02, 3)

        def cut(x, z, d):
            tot = border_cut(sd0(x, z), seed, x, z) if border else 0.0 * x
            if kind == "wheel":
                R = 0.5 * w * 0.72
                zc = h - R - 0.07
                ang = np.arctan2(z - zc, x)
                rad = np.hypot(x, z - zc)
                for q in range(4):
                    a = math.pi / 4 + q * math.pi / 2
                    px, pz = 0.56 * R * math.cos(a), zc + 0.56 * R * math.sin(a)
                    tot = tot + 0.009 * ss((0.34 * R - np.hypot(x - px, z - pz)) / 0.004) * (0.7 + 0.3 * nz(x, z, 17, seed + 90))
                tot = tot + 0.005 * ss((0.012 - np.abs(rad - 0.82 * R)) / 0.004) * (rad < R)
                tot = tot + 0.006 * ss((0.075 * R - rad) / 0.004) * 0.8
            return tot
        cuts.append(cut)
    cut_fn = (lambda x, z, d: cuts[0](x, z, d)) if cuts else (lambda x, z, d: np.zeros(np.shape(x)))     # noqa: E731
    c, k = grid or {"near": (0.02, 5), "mid": (0.034, 1), "far": (0.05, 1)}[detail]
    return dict(sd=sd, bbox=bbox, cut=cut_fn, c=c, k=k, info=info, thick=thick, seed=seed)


def make_stone(col, name, kind, w, h, thick, seed, detail, M, tone=None, **kw):
    ds = design(kind, w, h, thick, seed, detail, **kw)
    rng = np.random.default_rng(seed + 500)
    S = build_slab(ds["sd"], ds["bbox"], thick, ds["c"], ds["k"], ds["cut"], seed, r0=0.012 + 0.006 * rng.random(), tone=tone if tone is not None else 0.35 + 0.3 * rng.random(),
                   lichen=0.25 + 0.7 * rng.random(), damp=0.4 + 0.5 * rng.random())
    ob = stone_object(col, name, S, None, M)
    return ob, S, ds


# ----------------------------------------------------------------------------------------------------------- placing things on the ground
def gz(x, y):
    return float(ground_z(np.array(float(x)), np.array(float(y))))


def gzs(x, y):
    return np.asarray(ground_z(np.asarray(x, float), np.asarray(y, float)), float)


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def M4(R, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def stone_matrix(x, y, yaw, lean=0.0, lean_dir=0.0, dz=0.0):
    """Local stone (z up, front -y) planted at (x, y) on the ground, front facing yaw - 90 degrees, leaning `lean` toward lean_dir (local)."""
    Rl = T.rotm((-math.sin(lean_dir), math.cos(lean_dir), 0.0), lean) if lean else np.eye(3)
    return M4(Rz(yaw) @ Rl, (x, y, gz(x, y) + dz))


def tilt_to(n):
    """Rotation taking +z onto unit vector n."""
    n = unit(n)
    ax = np.cross((0, 0, 1.0), n)
    s = np.linalg.norm(ax)
    if s < 1e-8:
        return np.eye(3)
    return T.rotm(ax, math.atan2(s, n[2]))


def lay_matrix(V, x, y, yaw=0.0, up="front", sink=0.035, name="piece", tilt=1.0):
    """4x4 that puts local vertices V lying on the ground (see lay)."""
    Rv = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]]) if up == "front" else np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])
    V = np.asarray(V, float)
    Vr = V @ Rv.T
    c = np.array([(Vr[:, 0].max() + Vr[:, 0].min()) / 2, (Vr[:, 1].max() + Vr[:, 1].min()) / 2, 0.0])
    R = Rz(yaw)
    Vc = (Vr - c) @ R.T
    sub = Vc[:: max(1, len(Vc) // 800)]
    Rt = np.eye(3)
    for _ in range(3 if tilt else 1):
        W = sub @ Rt.T
        co = np.linalg.lstsq(np.stack([W[:, 0], W[:, 1], np.ones(len(W))], 1), gzs(x + W[:, 0], y + W[:, 1]), rcond=None)[0]
        Rt = tilt_to((-co[0], -co[1], 1.0)) if tilt else np.eye(3)
    W = Vc @ Rt.T
    g = gzs(x + W[:, 0], y + W[:, 1])
    dz = -sink - float(np.min(W[:, 2] - g))
    bottom = W[:, 2] < W[:, 2].min() + 0.03
    gap = (W[bottom, 2] + dz) - g[bottom]
    STATS[name] = (float(gap.min()), float(gap.max()))
    print(f"GAP {name}: underside {gap.min() * 100:+.1f} .. {gap.max() * 100:+.1f} cm to the ground (buried {sink * 100:.0f} cm)")
    A = Rt @ R @ Rv                                     # V -> A V + t
    t = np.array((x, y, dz)) + Rt @ R @ (-c)
    return M4(A, t)


def facing_yaw(phi):
    """yaw that makes the front of a stone face the horizontal direction phi (radians)."""
    return phi + math.pi / 2


def seg_dist(P, x, y):
    P = np.asarray(P, float)
    d = np.full(np.broadcast(x, y).shape, 1e9)
    for a, b in zip(P[:-1], P[1:]):
        ab = b - a
        t = np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) / (ab @ ab), 0, 1)
        d = np.minimum(d, np.hypot(x - a[0] - t * ab[0], y - a[1] - t * ab[1]))
    return d


CAM = np.array((-64.0, -36.5))


class World:
    """Plan of the burial ground: where things may stand."""

    def __init__(self, spec):
        g = spec.GRAVES
        self.area, self.path = g["area"], g["path"]
        self.pit, self.gate = np.array(g["open_grave"]), np.array(g["lychgate"])
        self.trees = [(-62.0, -19.5, 1.7), (-40.5, -33.5, 1.5)]
        self.discs = []                                 # (x, y, r) taken by features

    def free(self, x, y, margin=0.0, edge=0.9):
        x, y = np.asarray(x, float), np.asarray(y, float)
        ok = core.inside(self.area, x, y) & (core.edge_dist(self.area, x, y) > edge)
        ok &= seg_dist(self.path, x, y) > 0.65 + 0.55 + margin
        ok &= np.hypot(x - self.pit[0], y - self.pit[1]) > 3.05 + margin
        ok &= np.hypot(x - self.gate[0], y - self.gate[1]) > 2.8 + margin
        ok &= np.hypot(x - CAM[0], y - CAM[1]) > 3.1 + margin
        for tx, ty, tr in self.trees:
            ok &= np.hypot(x - tx, y - ty) > tr * 0.8 + margin
        for dx, dy, dr in self.discs:
            ok &= np.hypot(x - dx, y - dy) > dr + margin
        return ok


def plan_graves(W, rng):
    """About 45 graves in broken rows, long axis east-west. Returns a list of dicts."""
    out = []
    for j in range(13):
        for i in range(11):
            x = -66.5 + 2.2 * i + 1.0 * (j % 2) + rng.normal(0, 0.28)
            y = -37.4 + 1.7 * j + 0.28 * math.sin(0.35 * x + j) + rng.normal(0, 0.25)
            yaw = rng.normal(0, math.radians(6))
            sx, sy = x - 1.0 * math.cos(yaw), y - 1.0 * math.sin(yaw)         # headstone at the west end
            pts_x = np.array([x, x + 1.1 * math.cos(yaw), x - 1.2 * math.cos(yaw), sx - 0.4])
            pts_y = np.array([y, y + 1.1 * math.sin(yaw), y - 1.2 * math.sin(yaw), sy])
            if not W.free(pts_x, pts_y, 0.0, 0.3).all() or rng.random() < 0.04:
                continue
            out.append(dict(c=(x, y), yaw=yaw, s=(sx, sy)))
    return out


def stone_dims(kind, rng):
    if kind == "round":
        return rng.uniform(0.50, 0.68), rng.uniform(0.85, 1.3), rng.uniform(0.09, 0.15)
    if kind == "gothic":
        return rng.uniform(0.52, 0.70), rng.uniform(1.0, 1.5), rng.uniform(0.10, 0.17)
    if kind == "shouldered":
        return rng.uniform(0.54, 0.72), rng.uniform(0.85, 1.3), rng.uniform(0.09, 0.16)
    if kind == "slab":
        return rng.uniform(0.58, 0.78), rng.uniform(0.7, 1.1), rng.uniform(0.11, 0.2)
    if kind == "wheel":
        return rng.uniform(0.66, 0.78), rng.uniform(1.05, 1.35), rng.uniform(0.10, 0.15)
    if kind == "latin":
        return rng.uniform(0.62, 0.74), rng.uniform(1.6, 1.9), rng.uniform(0.15, 0.2)
    return rng.uniform(0.5, 0.65), rng.uniform(0.9, 1.1), rng.uniform(0.10, 0.16)


def mound_mesh(g, rng, sunk, L_=2.0, W_=0.85):
    n_u, n_v = int((L_ + 0.95) / 0.14) + 1, int((W_ + 0.95) / 0.14) + 1
    u, v = np.linspace(-L_ / 2 - 0.48, L_ / 2 + 0.48, n_u), np.linspace(-W_ / 2 - 0.48, W_ / 2 + 0.48, n_v)
    UU, VV = np.meshgrid(u, v, indexing="ij")
    cs, sn = math.cos(g["yaw"]), math.sin(g["yaw"])
    wob = 0.07 * (nz(UU, VV, 2.5, int(g["c"][0] * 7) % 99) - 0.5)
    e = np.hypot(UU / (L_ / 2), VV / (W_ / 2)) + wob
    if sunk:
        h = 0.085 * ss((e - 0.15) / 0.55) * (1 - ss((e - 0.95) / 0.4)) + 0.012 * (1 - ss((e - 0.5) / 0.3))
    else:
        h = 0.17 * (1 - ss((e - 0.2) / 0.95)) ** 1.2
    h = h + 0.012 * (nz(UU, VV, 9, int(g["c"][1] * 5) % 99) - 0.5) - 0.055 * ss((e - 1.12) / 0.35)
    x, y = g["c"][0] + cs * UU - sn * VV, g["c"][1] + sn * UU + cs * VV
    z = gzs(x, y) + h
    idx = np.arange(n_u * n_v).reshape(n_u, n_v)
    Q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    A = np.zeros((n_u * n_v, 4), np.float32)
    A[:, 0] = np.clip(0.18 + 0.7 * ss(1 - e / 1.1) * nz(UU, VV, 6, 5).ravel().reshape(n_u, n_v) if False else 0.2 + 0.5 * ss(1 - e / 1.2) * (0.5 + nz(UU, VV, 5, 5)), 0, 1).ravel()
    A[:, 2] = 0.15 + 0.25 * (1 - ss(e / 1.2)).ravel() if False else (0.15 + 0.25 * ss(1.0 - e / 1.2)).ravel()
    return np.stack([x.ravel(), y.ravel(), z.ravel()], 1), Q, A


def place_headstones(col, W, spec):
    rng = np.random.default_rng(1816)
    graves = plan_graves(W, rng)
    n = len(graves)
    print(f"GRAVES planned {n}")
    order = np.argsort([np.hypot(*(np.array(g["s"]) - CAM)) for g in graves])
    kinds = (["round"] * 8 + ["shouldered"] * 7 + ["gothic"] * 6 + ["slab"] * 5 + ["wheel"] * 3 + ["latin"] * 2 + ["stump"] * 2 + ["snap"] * 3 + ["fallen"] * 3 + ["ledger"] * 2)
    rng.shuffle(kinds)
    kinds = (kinds + ["round", "shouldered", "gothic", "slab"] * 8)[:n]
    text_kinds = ("round", "gothic", "shouldered", "slab", "snap", "stump")
    # the dozen nearest the camera that can carry lettering get the carved detail; crosses stand in the middle distance
    near = []
    for gi in order:
        if kinds[gi] in text_kinds and len(near) < 12:
            near.append(gi)
    for gi in order[:12]:
        if gi not in near and kinds[gi] in ("fallen", "ledger", "wheel", "latin"):
            pass
    ledgers, mounds_h, mounds_s = [], [], []
    stats = dict(near=0, mid=0, far=0)
    for gi, g in enumerate(graves):
        kd = kinds[gi]
        dist = float(np.hypot(*(np.array(g["s"]) - CAM)))
        detail = "near" if gi in near else "mid" if dist < 21 else "far"
        if kd in ("wheel", "latin"):
            detail = "near" if (kd == "wheel" and dist < 14 and not stats.get("wheel")) else "mid"
            stats["wheel"] = stats.get("wheel", 0) + (detail == "near")
        stats[detail] += 1
        seed = 7000 + gi * 13
        sx, sy = g["s"]
        cx, cy = g["c"]
        if kd == "ledger":
            ledgers.append(g)
            continue
        phi = math.radians(rng.normal(205 if detail == "near" else 190, 22))
        base_kind = {"snap": rng.choice(["round", "slab", "shouldered"]), "fallen": rng.choice(["round", "gothic", "slab", "shouldered"]), "stump": rng.choice(["slab", "round", "shouldered"])}.get(kd, kd)
        w, h, t = stone_dims(base_kind, rng)
        if kd == "stump":
            h = rng.uniform(0.9, 1.1)
        lean = float(rng.uniform(0.0, math.radians(18.0))) * (0.45 if base_kind in ("latin", "wheel") else 1.0)
        if gi in near[:4]:
            lean = min(lean, math.radians(6.0))
        ldir = float(rng.uniform(0, 2 * math.pi))
        sunk = rng.random() < 0.4
        (mounds_s if sunk else mounds_h).append(g)
        tone = float(rng.uniform(0.3, 0.7))
        name = f"{PRE}Head_{gi:02d}_{base_kind}"
        rank = near.index(gi) if gi in near else 99
        opts = dict(ornament=rng.choice(["skull", "skull", "hourglass"]), bones=bool(rng.random() < 0.3), border=bool(detail == "near" and rank in (1, 6)))
        if detail == "near" and base_kind not in ("wheel", "latin"):
            opts["grid"] = (0.02, 5) if rank < 6 else (0.025, 5)
        if kd in ("fallen", "snap") and detail == "near" and (near.index(gi) if gi in near else 99) >= 6:
            detail = "mid"
        if kd == "fallen":
            M0 = np.eye(4)
            ds = design(base_kind, w, h, t, seed, detail, **opts)
            S = build_slab(ds["sd"], ds["bbox"], t, ds["c"], ds["k"], ds["cut"], seed, tone=tone * 0.8, lichen=0.85, damp=0.9)
            fx, fy = sx + 0.15, sy + 0.9 * (1 if rng.random() < 0.5 else -1)
            M = lay_matrix(S["V"], fx, fy, rng.uniform(0, 2 * math.pi), "front" if rng.random() < 0.6 else "back", float(rng.uniform(0.025, 0.06)), name)
            stone_object(col, name, S, None, M)
            SNAPS.append((fx, fy))
            continue
        if kd in ("snap", "stump"):
            hb = h * rng.uniform(0.45, 0.62)
            slope = rng.uniform(-0.35, 0.35)
            dsl = design(base_kind, w, h, t, seed, detail, snap=(hb, slope, "low"), **opts)
            dsh = design(base_kind, w, h, t, seed, detail, snap=(hb, slope, "high"), **opts)
            Sl = build_slab(dsl["sd"], dsl["bbox"], t, dsl["c"], dsl["k"], dsl["cut"], seed, tone=tone, lichen=0.5)
            Sh = build_slab(dsh["sd"], dsh["bbox"], t, dsh["c"], dsh["k"], dsh["cut"], seed + 3, tone=tone, lichen=0.5)
            stone_object(col, name + "_low", Sl, None, stone_matrix(sx, sy, facing_yaw(phi), lean * 0.6, ldir))
            if kd == "stump":
                continue
            side = 1 if rng.random() < 0.5 else -1
            px, py = sx + math.cos(phi) * 0.5 - math.sin(phi) * 0.55 * side, sy + math.sin(phi) * 0.5 + math.cos(phi) * 0.55 * side
            M = lay_matrix(Sh["V"], px, py, facing_yaw(phi) + rng.normal(0, 0.5), "front", float(rng.uniform(0.03, 0.06)), name + "_piece")
            stone_object(col, name + "_piece", Sh, None, M)
            SNAPS.append((px, py))
            continue
        Ms = stone_matrix(sx, sy, facing_yaw(phi), lean, ldir)
        ob, S, ds = make_stone(col, name, base_kind if kd != "stump" else "slab", w, h, t, seed, detail, Ms, tone=tone, **opts)
        STONES_DETAIL[name] = detail
        STONES.append(dict(kind=base_kind if kd != "stump" else "slab", M=Ms, h=h, w=w, t=t, detail=detail, sd=ds["sd"], pos=(sx, sy), phi=phi, name=name, lines=ds["info"].get("lines"), ornament=ds["info"].get("ornament"), z_o=ds["info"].get("z_o")))
        if detail == "near" and ds["info"].get("lines"):
            HEROES.append(len(STONES) - 1)
        if base_kind in ("latin", "wheel"):
            pl = stone.blocks(col, name + "_Plinth", [(-0.46, 0.46, -0.3, 0.3, -0.2, 0.13), (-0.34, 0.34, -0.22, 0.22, 0.13, 0.3)], origin=(sx, sy, gz(sx, sy)), x_dir=(math.cos(facing_yaw(phi)), math.sin(facing_yaw(phi))), seed=seed)
            C.dress(pl)
    print("DETAIL", stats)
    for k_, v_ in sorted(TRIS.items(), key=lambda kv: -kv[1])[:16]:
        print(f"TRIS {k_} {v_:,}")
    print(f"TRIS stones total {sum(TRIS.values()):,}")
    return graves, ledgers, mounds_h, mounds_s


def build_mounds(col, heap, sunk):
    rng = np.random.default_rng(2)
    for tag, lst, sk in (("Heap", heap, False), ("Sunk", sunk, True)):
        Vs, Fs, As, o = [], [], [], 0
        for g in lst:
            V, Q, A = mound_mesh(g, rng, sk, 1.9 + 0.3 * rng.random(), 0.8 + 0.2 * rng.random())
            Vs.append(V)
            Fs.append(Q + o)
            As.append(A)
            o += len(V)
        if Vs:
            L.mesh(col, f"{PRE}Mounds_{tag}", np.concatenate(Vs), np.concatenate(Fs), L.soil(), True, ("h2m", np.concatenate(As)))


# ----------------------------------------------------------------------------------------------------------- shared shapes
def lathe_mesh(name, profile, sides, mat, rough=0.0, seed=1):
    """Unit-scale lathe about z: profile [(radius, z), ...] bottom to top. Returns a mesh (not linked)."""
    prof = np.asarray(profile, float)
    th = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    V = np.concatenate([np.stack([r * np.cos(th), r * np.sin(th), np.full(sides, z)], 1) for r, z in prof])
    n = len(prof)
    i = np.arange(n - 1)[:, None]
    j = np.arange(sides)[None, :]
    Q = np.stack([i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j], -1).reshape(-1, 4)
    if rough:
        V = V + (np.random.default_rng(seed).normal(0, rough, V.shape))
    return L.mesh(None, name, V, Q, mat, True, link=False)


def quad_grid(P00, P10, P01, P11, na, nb):
    """Bilinear grid of vertices over a quad and its faces (counter-clockwise seen from where (P10 - P00) x (P01 - P00) points)."""
    a, b = np.meshgrid(np.linspace(0, 1, na), np.linspace(0, 1, nb), indexing="ij")
    V = (1 - a)[..., None] * (1 - b)[..., None] * P00 + a[..., None] * (1 - b)[..., None] * P10 + (1 - a)[..., None] * b[..., None] * P01 + a[..., None] * b[..., None] * P11
    idx = np.arange(na * nb).reshape(na, nb)
    Q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    return V.reshape(-1, 3), Q, a.ravel(), b.ravel()


def frustum(centre, half0, half1, z0, z1, yaw, seed, step=0.055, bevel=0.022, tone=0.5):
    """One course of an obelisk: a four-sided tapering block with softened arrises and a worn skin. Returns V, F, A."""
    rng = np.random.default_rng(seed)
    cs, sn = math.cos(yaw), math.sin(yaw)
    rot = lambda x, y: (cs * x - sn * y, sn * x + cs * y)        # noqa: E731
    cor = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    P0 = [np.array((*rot(half0 * a, half0 * b), 0.0)) + (*centre, z0) for a, b in cor]
    P1 = [np.array((*rot(half1 * a, half1 * b), 0.0)) + (*centre, z1) for a, b in cor]
    Vs, Fs, o = [], [], 0
    nzs = max(3, int((z1 - z0) / step))
    for k in range(4):
        a_, b_ = k, (k + 1) % 4
        V, Q, a, b = quad_grid(P0[a_], P0[b_], P1[a_], P1[b_], max(3, int(2 * half0 / step)), nzs)
        nrm = unit(np.cross(P0[b_] - P0[a_], P1[a_] - P0[a_]))
        e = np.minimum.reduce([a * 2 * half0, (1 - a) * 2 * half0, b * (z1 - z0), (1 - b) * (z1 - z0)])
        u = np.clip(e / bevel, 0, 1)
        bev = bevel * (1 - np.sqrt(np.maximum(1 - (1 - u) ** 2, 0)))
        wob = 0.004 * (nz(V[:, 0] + V[:, 1], V[:, 2], 9, seed + k) - 0.5) * 2 + 0.0015 * (nz(V[:, 0] + V[:, 1], V[:, 2], 40, seed + k + 9) - 0.5) * 2
        V = V - nrm * (bev - wob)[:, None]
        Vs.append(V)
        Fs.append(Q + o)
        o += len(V)
    for z, P, flip in ((z0, P0, True), (z1, P1, False)):
        V, Q, a, b = quad_grid(P[0], P[1], P[3], P[2], 4, 4)
        e = np.minimum.reduce([a, 1 - a, b, 1 - b]) * 2 * half0
        V[:, 2] += 0.0 * e
        Vs.append(V)
        Fs.append((Q if not flip else Q[:, ::-1]) + o)
        o += len(V)
    V = np.concatenate(Vs)
    F = np.concatenate(Fs)
    cen = V.mean(0)
    vol = 0.0
    for q in F:
        a, b, c_, d_ = V[q]
        vol += np.dot(a - cen, np.cross(b - cen, c_ - cen)) + np.dot(a - cen, np.cross(c_ - cen, d_ - cen))
    if vol < 0:
        F = F[:, ::-1]
    A = np.zeros((len(V), 4), np.float32)
    A[:, 0] = np.clip(tone + 0.25 * (nz(V[:, 0], V[:, 2], 5, seed + 3) - 0.5), 0, 1)
    A[:, 1] = 0.1 * nz(V[:, 0] + V[:, 1], V[:, 2], 3, seed + 4)
    A[:, 2] = np.clip(0.55 * ss((nz(V[:, 0] + V[:, 1], V[:, 2], 6.0, seed + 5) - 0.6) * 6) + 0.3 * ss((1.6 - V[:, 2] + gz(*centre)) / 1.2), 0, 1)
    A[:, 3] = 0.25
    return V, F, A


def spawn(col, name, V, F, mat, A=None):
    return L.mesh(col, name, V, F, mat, True, ("h2m", A) if A is not None else None)


def iron():
    return mats.wrought_iron()


def picket_mesh(name, seed=1):
    return lathe_mesh(name, [(0.0075, 0.0), (0.0078, 0.88), (0.0125, 0.9), (0.0078, 0.925), (0.0078, 0.955), (0.0165, 0.975), (0.0004, 1.045)], 8, iron(), 0.0003, seed)


def frame_to_world(origin, xdir, normal_out):
    """4x4 for a plate whose front (-y) faces normal_out on a vertical wall: x along xdir, z up, back into the wall."""
    X = unit(np.array((xdir[0], xdir[1], 0.0)))
    Y = -unit(np.array((normal_out[0], normal_out[1], 0.0)))
    Z = np.cross(X, Y)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = X, Y, Z, origin
    return M


def flat_matrix(x, y, z_centre, yaw, h):
    """A plate (x across, z along its length h, front -y) laid flat face up, centred at (x, y)."""
    Rv = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])
    R = Rz(yaw)
    return M4(R @ Rv, np.array((x, y, z_centre)) + R @ np.array((0.0, -h / 2, 0.0)))


# ----------------------------------------------------------------------------------------------------------- table tombs, ledgers, obelisk
def lines_for(rng, n=3):
    first, last = FIRST[rng.integers(len(FIRST))], LAST[rng.integers(len(LAST))]
    year, day, age = int(rng.integers(1688, 1816)), int(rng.integers(1, 29)), int(rng.integers(5, 90))
    return [("HERE LYETH", 0.8), (f"{first} {last}", 1.0), (f"DIED {day} {MONTH[rng.integers(len(MONTH))]} {year} AGED {age}", 0.8)][:n] if n >= 3 else [(f"{first} {last}", 1.0), (f"{year}", 0.8)]


def box_slab(col, name, O, yaw, cx, cy, z0, w, h, thick, n_out, seed, c=0.03, tone=0.45, big=True):
    """A monolithic dressed stone of a tomb: its big face (w along, h up) turned to the outward normal n_out, in the frame at O turned by yaw."""
    ds = design("plate", w, h, thick, seed, "far", grid=(c, 1))
    S = build_slab(ds["sd"], ds["bbox"], thick, c, 1, ds["cut"], seed, r0=0.009, tone=tone, lichen=0.5 + 0.3 * math.sin(seed), damp=0.5)
    nx, ny = n_out
    A = np.array([[-ny, -nx, 0.0], [nx, -ny, 0.0], [0.0, 0.0, 1.0]])
    R = Rz(yaw)
    M = M4(R @ A, np.array(O) + R @ np.array((cx, cy, z0)))
    return stone_object(col, name, S, None, M)


def flat_slab(col, name, O, yaw, cx, cy, ztop, w, d, thick, seed, c=0.03, tone=0.45):
    """A flat dressed slab (w along x, d along y) with its top face at ztop, in the frame at O turned by yaw."""
    ds = design("plate", w, d, thick, seed, "far", grid=(c, 1))
    S = build_slab(ds["sd"], ds["bbox"], thick, c, 1, ds["cut"], seed, r0=0.01, tone=tone, lichen=0.5, damp=0.5)
    Mw = M4(Rz(yaw), np.array(O)) @ flat_matrix(cx, cy, ztop - thick / 2, 0.0, d)
    return stone_object(col, name, S, None, Mw)


def table_tomb(col, W, name, x, y, yaw, lid="closed", seed=1, detail="near"):
    rng = np.random.default_rng(seed)
    z0 = gz(x, y)
    xd = (math.cos(yaw), math.sin(yaw))
    O = (x, y, z0)
    flat_slab(col, name + "_BaseA", O, yaw, -0.575, 0.0, 0.14, 1.25, 1.2, 0.46, seed)
    flat_slab(col, name + "_BaseB", O, yaw, 0.625, 0.0, 0.14, 1.15, 1.2, 0.46, seed + 1)
    tw = 0.22
    zc = (0.14, 0.53, 0.92)
    n_ = 0
    for k, sg in enumerate((-1, 1)):
        for lv in (0, 1):
            cut_x = (-0.12 + 0.5 * rng.random(), 0.1 - 0.55 * rng.random())[lv] * (1 if sg > 0 else -1)
            for (xa, xb) in ((-0.84, cut_x), (cut_x, 0.84)):
                n_ += 1
                box_slab(col, f"{name}_Side{n_}", O, yaw, (xa + xb) / 2, sg * (0.42 - tw / 2), zc[lv], xb - xa, zc[lv + 1] - zc[lv], tw, (0, sg), seed + 2 + n_)
        for lv in (0, 1):
            n_ += 1
            box_slab(col, f"{name}_End{n_}", O, yaw, sg * (1.06 - tw / 2), 0.0, zc[lv], 0.84, zc[lv + 1] - zc[lv], tw, (sg, 0), seed + 20 + n_)
    if lid != "closed":
        flat_slab(col, name + "_Floor", O, yaw, 0.0, 0.0, 0.3, 1.68, 0.4, 0.16, seed + 6)
        pcs = []
        for k_, yc in enumerate((-0.15, -0.075, 0.0, 0.075, 0.15)):
            if k_ == 3:
                continue
            pcs.append(dict(p0=(-0.74, yc, 0.4), p1=(0.74 - 0.05 * k_, yc, 0.4), a=0.07, b=0.02, wear=1.0))
        pcs += [dict(p0=(-0.74, -0.18, 0.35), p1=(0.74, -0.18, 0.35), a=0.02, b=0.09), dict(p0=(-0.74, 0.18, 0.35), p1=(0.7, 0.18, 0.35), a=0.02, b=0.09), dict(p0=(-0.74, -0.17, 0.35), p1=(-0.74, 0.17, 0.35), a=0.02, b=0.09)]
        pcs = [dict(p, p0=_loc(p["p0"], O, xd), p1=_loc(p["p1"], O, xd)) for p in pcs]
        timber.joinery(col, name + "_Coffin", pcs, seed + 2, "floor")
    # the lid
    T_ = 0.13 + 0.03 * rng.random()
    ds = design("plate", 2.3, 1.0, T_, seed + 3, detail if lid == "closed" else "far", lines=lines_for(rng, 3), border=False, cell=0.0105, grid=(0.03, 6) if lid == "closed" else (0.04, 1))
    S = build_slab(ds["sd"], ds["bbox"], T_, ds["c"], ds["k"], ds["cut"], seed + 3, r0=0.02, tone=0.45, lichen=0.6, damp=0.5)
    if lid == "closed":
        M = flat_matrix(0.0, 0.0, 0.92 + T_ / 2, 0.0, 1.0)
    else:
        M = flat_matrix(0.85, 0.02, 0.92 + T_ / 2, math.radians(4), 1.0)
        box_slab(col, name + "_Prop", O, yaw, 1.74, 0.0, -0.2, 0.68, 1.12, 0.48, (1, 0), seed + 4)
    Mw = M4(Rz(yaw), (x, y, z0)) @ M
    stone_object(col, name + "_Lid", S, None, Mw)
    LIDS.append((name + "_Lid", float(Mw[2, 3])))


def _loc(p, O, xd):
    return (O[0] + xd[0] * p[0] - xd[1] * p[1], O[1] + xd[1] * p[0] + xd[0] * p[1], O[2] + p[2])


LIDS = []
STONES = []
HEROES = []
CROWS = []
SNAPS = []


def ledger(col, g, seed, detail):
    rng = np.random.default_rng(seed)
    x, y = g["c"]
    yaw = g["yaw"]
    z0 = gz(x, y)
    flat_slab(col, f"{PRE}Ledger_{seed}_Base", (x, y, z0), yaw, 0.0, 0.0, 0.1, 1.76, 0.78, 0.34, seed)
    T_ = 0.1 + 0.04 * rng.random()
    ds = design("plate", 1.95, 0.85, T_, seed + 1, detail, lines=lines_for(rng, 2), border=False, cell=0.0098, grid=(0.03, 6) if detail == "near" else (0.04, 1))
    S = build_slab(ds["sd"], ds["bbox"], T_, ds["c"], ds["k"], ds["cut"], seed + 1, r0=0.016, tone=0.4 + 0.2 * rng.random(), lichen=0.5)
    Mw = M4(Rz(yaw), (x, y, z0)) @ flat_matrix(0.0, 0.0, 0.1 + T_ / 2, 0.0, 0.85)
    stone_object(col, f"{PRE}Ledger_{seed}", S, None, Mw)


def obelisk(col, W, x, y, seed=9):
    rng = np.random.default_rng(seed)
    z0 = gz(x, y)
    Vs, Fs, As, o = [], [], [], 0
    for i, (hf, za, zb) in enumerate(((0.82, -0.35, 0.16), (0.66, 0.16, 0.34), (0.52, 0.34, 1.2), (0.6, 1.2, 1.36))):
        V, F, A = frustum((x + 0.006 * i, y - 0.004 * i), hf, hf, z0 + za, z0 + zb, math.radians(rng.normal(0, 1.5)), seed + i, step=0.07, bevel=0.03, tone=0.4 + 0.1 * rng.random())
        Vs.append(V), Fs.append(F + o), As.append(A)
        o += len(V)
    zs = np.cumsum([1.36] + list(rng.uniform(0.42, 0.55, 5))) + z0
    h0, h1 = 0.36, 0.17
    tot = zs[-1] - zs[0]
    for i in range(5):
        a = h0 + (h1 - h0) * (zs[i] - zs[0]) / tot
        b = h0 + (h1 - h0) * (zs[i + 1] - zs[0]) / tot
        V, F, A = frustum((x + 0.004 * i, y - 0.003 * i), a, b, zs[i], zs[i + 1], math.radians(rng.normal(0, 1.2)), seed + 10 + i, tone=0.45 + 0.1 * rng.random())
        Vs.append(V), Fs.append(F + o), As.append(A)
        o += len(V)
    V, F, A = frustum((x, y), h1, 0.02, zs[-1], zs[-1] + 0.34, 0.0, seed + 20)
    Vs.append(V), Fs.append(F + o), As.append(A)
    spawn(col, PRE + "Obelisk", np.concatenate(Vs), np.concatenate(Fs), stone_mat(), np.concatenate(As))


# ----------------------------------------------------------------------------------------------------------- the railed plot
def railed_plot(col, W, cx, cy, yaw, seed=21):
    """A kerbed family plot 3.1 x 2.5 m with iron railings (one side leaning, pickets missing) and a gate hanging by one hinge."""
    rng = np.random.default_rng(seed)
    cs, sn = math.cos(yaw), math.sin(yaw)
    loc = lambda a, b: (cx + cs * a - sn * b, cy + sn * a + cs * b)       # noqa: E731
    hx, hy = 1.55, 1.25
    corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    # kerb: blocks along each side, each at its own ground height
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        L_ = math.hypot(b[0] - a[0], b[1] - a[1])
        n = int(math.ceil(L_ / 1.6))
        for i in range(n):
            t0, t1 = i / n, (i + 1) / n
            p0, p1 = (a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0), (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)
            mx, my = loc((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
            ang = yaw + math.atan2(b[1] - a[1], b[0] - a[0])
            ln = L_ / n / 2
            C.dress(stone.blocks(col, f"{PRE}Plot_Kerb{k}{i}", [(-ln, ln, -0.085, 0.085, -0.2, 0.15)], (mx, my, gz(mx, my) - 0.0), (math.cos(ang), math.sin(ang)), seed + 5 * k + i, r=0.014))
    # iron
    pk = picket_mesh(PRE + "Plot_Picket_mesh")
    pts, ups, scs = [], [], []
    posts = []
    lean_side = 2
    runs = []
    gate_side, gate_a, gate_w = 0, 0.9, 1.05
    for k in range(4):
        a, b = np.array(corners[k]), np.array(corners[(k + 1) % 4])
        lean = (math.radians(rng.uniform(9, 14)) if k == lean_side else math.radians(rng.normal(0, 1.2)))
        nrm = unit(np.array((b[1] - a[1], -(b[0] - a[0]))))                # outward (corners run anticlockwise)
        up = unit(np.array((nrm[0] * math.sin(lean), nrm[1] * math.sin(lean), math.cos(lean))))
        L_ = float(np.linalg.norm(b - a))
        n = int(L_ / 0.125)
        for i in range(n + 1):
            t = i / n
            if k == gate_side and gate_a <= t * L_ <= gate_a + gate_w:
                continue
            if rng.random() < (0.12 if k == lean_side else 0.05):
                continue
            p = a + (b - a) * t
            bx, by = loc(p[0] - nrm[0] * 0.0, p[1])
            cw, sw = cs, sn
            upw = np.array((cs * up[0] - sn * up[1], sn * up[0] + cs * up[1], up[2]))
            upw = unit(upw + rng.normal(0, 0.012, 3))
            pts.append((bx, by, gz(bx, by) + 0.1 * 0 - 0.05))
            ups.append(upw)
            scs.append(rng.uniform(0.93, 1.07) * 1.2)
        for q in (0.0, 1.0):
            pp = a + (b - a) * q
            bx, by = loc(*pp)
            upw = np.array((cs * up[0] - sn * up[1], sn * up[0] + cs * up[1], up[2]))
            posts.append(((bx, by, gz(bx, by) - 0.12), tuple(np.array((bx, by, gz(bx, by) - 0.12)) + upw * 1.5)))
        runs.append((k, a, b, up, lean))
    L.scatter_at(col, PRE + "Plot_Pickets", pk, np.array(pts), np.array(ups), None, np.array(scs), seed)
    metal.bars(col, PRE + "Plot_Posts", [(p0, p1, (0.05, 0.05)) for p0, p1 in posts], round_=True)
    caps = lathe_mesh(PRE + "Plot_Finial_mesh", [(0.02, 0.0), (0.032, 0.03), (0.034, 0.06), (0.02, 0.095), (0.0004, 0.12)], 10, iron(), 0.0004)
    L.scatter_at(col, PRE + "Plot_Finials", caps, np.array([p1 for p0, p1 in posts]) - np.array((0, 0, 0.02)), None, None, np.full(len(posts), 1.1), seed + 1)
    for k, a, b, up, lean in runs:
        for zr, sag in ((0.22, 0.012), (0.93, 0.02)):
            seg = [loc(*(a + (b - a) * t)) for t in (0.0, 0.5, 1.0)]
            P = [np.array((px, py, gz(px, py) - 0.05 + zr / up[2])) + np.array((0, 0, 0)) for px, py in seg]
            for i_, pp in enumerate(P):
                pp += np.array((cs * up[0] - sn * up[1], sn * up[0] + cs * up[1], 0)) * (zr / up[2]) * 0.0
            P[1] = P[1] + np.array((0, 0, -sag))
            if k == gate_side:                                          # the rails stop short of the gate
                L_ = float(np.linalg.norm(b - a))
                t0, t1 = gate_a / L_, (gate_a + gate_w) / L_
                for ta, tb in ((0.0, t0 - 0.01), (t1 + 0.01, 1.0)):
                    q = [loc(*(a + (b - a) * t)) for t in (ta, (ta + tb) / 2, tb)]
                    metal.bar(col, f"{PRE}Plot_Rail{k}_{int(zr * 100)}_{int(ta * 10)}", [(px, py, gz(px, py) - 0.05 + zr) for px, py in q], (0.034, 0.01))
            else:
                lead = np.array((0.0, 0.0, 0.0))
                nrm = unit(np.array((b[1] - a[1], -(b[0] - a[0]))))
                off = np.array((cs * nrm[0] - sn * nrm[1], sn * nrm[0] + cs * nrm[1], 0.0)) * math.tan(math.asin(min(0.5, math.hypot(up[0], up[1])))) * zr
                metal.bar(col, f"{PRE}Plot_Rail{k}_{int(zr * 100)}", [tuple(p + off) for p in P], (0.034, 0.01))
    # the gate, hanging by its top hinge from the left post, its free end on the ground
    a, b = np.array(corners[gate_side]), np.array(corners[(gate_side + 1) % 4])
    d = unit(b - a)
    hinge = a + d * gate_a
    hx_, hy_ = loc(*hinge)
    gate_yaw = yaw + math.atan2(d[1], d[0])
    open_ang = math.radians(rng.uniform(35, 55))
    leafL, leafH = gate_w - 0.04, 0.98
    # leaf in its own frame: x along the leaf from the hinge, z up from its bottom rail
    rails = [(0.0, leafL, 0.06, (0.034, 0.01)), (0.0, leafL, leafH - 0.06, (0.034, 0.01)), (0.0, leafL, leafH * 0.5, (0.03, 0.009))]
    pk_x = np.arange(0.035, leafL, 0.118)

    def leaf_world(tilt):
        Ry = T.rotm((0, 1, 0), tilt)                               # drops the free end
        Rg = Rz(gate_yaw + open_ang)
        origin = np.array((hx_, hy_, gz(hx_, hy_) + 0.2))
        return lambda p: origin + Rg @ (Ry @ np.asarray(p, float))
    lo, hi = 0.0, math.radians(25)
    for _ in range(24):
        tilt = (lo + hi) / 2
        f = leaf_world(tilt)
        zmin = min(f((leafL, 0, 0.0))[2] - gz(*f((leafL, 0, 0.0))[:2]), f((leafL, 0, 0.06))[2] - gz(*f((leafL, 0, 0.06))[:2]))
        lo, hi = (tilt, hi) if zmin > -0.012 else (lo, tilt)
    tilt = lo
    f = leaf_world(tilt)
    edge = f((leafL, 0, 0.0))
    print(f"GAP plot gate: free end {100 * (edge[2] - gz(*edge[:2])):+.1f} cm above the ground, tilt {math.degrees(tilt):.1f} deg")
    metal.bars(col, PRE + "Plot_GateFrame", [(f((x0, 0, z)), f((x1, 0, z)), sec) for x0, x1, z, sec in rails] +
               [(f((0.02, 0, 0.06)), f((leafL - 0.03, 0, leafH - 0.06), ), (0.024, 0.008)), (f((0.0, 0, 0.0)), f((0.0, 0, leafH)), (0.04, 0.012)), (f((leafL - 0.01, 0, 0.0)), f((leafL - 0.01, 0, leafH)), (0.04, 0.012))], round_=False)
    gp = np.array([f((x_, 0, 0.1)) for x_ in pk_x])
    gu = np.array([f((x_, 0, 1.0)) - f((x_, 0, 0.0)) for x_ in pk_x])
    L.scatter_at(col, PRE + "Plot_GatePickets", pk, gp - gu * 0.1 / 1.0 * 0.0 - np.array((0, 0, 0.0)), gu, None, np.full(len(gp), 0.96), seed + 2)
    # the hinge: a strap and the broken pintle
    metal.bar(col, PRE + "Plot_Hinge", [f((0.0, -0.02, leafH - 0.06)), f((0.18, -0.02, leafH - 0.06)), f((0.3, -0.02, leafH - 0.06))], (0.04, 0.008))
    # the grave inside
    inner = dict(c=loc(0.1, 0.0), yaw=yaw)
    return inner, loc(-1.1, 0.0), yaw


# ----------------------------------------------------------------------------------------------------------- the open grave
class Pit:
    """The open grave: heaped spoil over the unbroken ground, an earth-sided pit set inside the collar. u runs along the pit, v across it
    (+v is toward the path, where the spoil is kept low)."""

    def __init__(self, spec):
        self.P = np.array(spec.GRAVES["open_grave"], float)
        th = math.atan2(-0.8, 0.6)
        self.cu, self.su = math.cos(th), math.sin(th)
        self.hu, self.hv, self.rc = 1.05, 0.4, 0.13
        gx, gy = np.meshgrid(np.linspace(-1.1, 1.1, 9), np.linspace(-0.5, 0.5, 5))
        x, y = self.world(gx, gy)
        self.floor = float(gzs(x, y).max()) + 0.02

    def world(self, u, v):
        return self.P[0] + self.cu * u - self.su * v, self.P[1] + self.su * u + self.cu * v

    def local(self, x, y):
        dx, dy = x - self.P[0], y - self.P[1]
        return self.cu * dx + self.su * dy, -self.su * dx + self.cu * dy

    def dp(self, u, v):
        return sd_box(u, v, 0, 0, self.hu, self.hv, self.rc)

    def rise(self, u, v, de):
        """Height of the spoil above the natural ground at plan point (u, v), de = distance from the pit lip."""
        kside = 0.3 + 0.7 * ss((-v + 0.15) / 0.6)
        collar = 0.5 * (1 - ss((de - 0.1) / 0.8)) * kside
        heap = 0.36 * np.exp(-(((v + 1.0) / 0.55) ** 2)) * np.exp(-((u / 1.1) ** 2))
        heap = heap + 0.16 * np.exp(-(((v + 0.8) / 0.45) ** 2) - (((u - 1.15) / 0.45) ** 2)) + 0.12 * np.exp(-(((v + 0.9) / 0.4) ** 2) - (((u + 1.2) / 0.5) ** 2))
        clods = 0.09 * (nz(u, v, 3.3, 41) - 0.5) * 2 + 0.05 * (nz(u, v, 8.0, 42) - 0.5) * 2 + 0.02 * (nz(u, v, 21, 43) - 0.5) * 2
        return np.maximum(collar + heap + clods * np.clip(collar + heap, 0, 0.3) / 0.3, 0.0)

    def z(self, x, y):
        """Height of the finished surface (spoil, or the pit floor) at plan points."""
        u, v = self.local(np.asarray(x, float), np.asarray(y, float))
        d = self.dp(u, v)
        top = gzs(x, y) + self.rise(u, v, np.maximum(d, 0.0))
        return np.where(d < 0, self.floor, top)


def open_grave(col, spec):
    pit = Pit(spec)
    rng = np.random.default_rng(31)
    step = 0.075
    us, vs = np.arange(-2.7, 2.7 + 1e-6, step), np.arange(-2.7, 2.2 + 1e-6, step)
    U, Vv = np.meshgrid(us, vs, indexing="ij")
    D = pit.dp(U, Vv)
    x, y = pit.world(U, Vv)
    nu, nv = U.shape
    idx = np.arange(nu * nv).reshape(nu, nv)
    Q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    keep = np.maximum.reduce([D.ravel()[Q[:, 0]], D.ravel()[Q[:, 1]], D.ravel()[Q[:, 2]], D.ravel()[Q[:, 3]]]) >= 0
    Q = Q[keep]
    used = np.unique(Q)
    rm = -np.ones(nu * nv, int)
    rm[used] = np.arange(len(used))
    Q = rm[Q]
    pu, pv, d0 = U.ravel()[used].copy(), Vv.ravel()[used].copy(), D.ravel()[used].copy()
    proj = np.zeros(len(used), bool)
    for _ in range(3):
        o = d0 < 0
        if not o.any():
            break
        e = 5e-4
        gu = (pit.dp(pu[o] + e, pv[o]) - pit.dp(pu[o] - e, pv[o])) / (2 * e)
        gv = (pit.dp(pu[o], pv[o] + e) - pit.dp(pu[o], pv[o] - e)) / (2 * e)
        gn = np.hypot(gu, gv) + 1e-9
        pu[o] -= d0[o] * gu / gn
        pv[o] -= d0[o] * gv / gn
        proj |= o
        d0 = pit.dp(pu, pv)
    de = np.maximum(d0, 0.0)
    wx, wy = pit.world(pu, pv)
    edge_sink = ss(np.minimum.reduce([(pu + 2.7), (2.7 - pu), (pv + 2.7), (2.2 - pv)]) / 0.3)
    wz = gzs(wx, wy) + pit.rise(pu, pv, de) - 0.06 * (1 - edge_sink)
    V = np.stack([wx, wy, wz], 1)
    # lip: boundary loop of the kept quads that was projected
    ed = np.concatenate([np.stack([Q[:, i], Q[:, (i + 1) % 4]], 1) for i in range(4)])
    kk = np.minimum(ed[:, 0], ed[:, 1]) * (len(V) + 1) + np.maximum(ed[:, 0], ed[:, 1])
    _, inv, cnt = np.unique(kk, return_inverse=True, return_counts=True)
    bd = ed[cnt[inv] == 1]
    loops = [lp for lp in _chains([tuple(e) for e in bd]) if proj[lp].all()]
    Vs, Fs, o = [V], [Q], len(V)
    A = np.zeros((len(V), 4), np.float32)
    A[:, 0] = np.clip(0.55 + 0.45 * ss(1 - de / 1.4) + 0.2 * (nz(pu, pv, 12, 3) - 0.5), 0, 1)
    A[:, 1] = 0.0
    A[:, 2] = np.clip(0.35 + 0.4 * ss(1 - de / 0.6), 0, 1)
    As = [A]
    for lp in loops:
        lp = np.array(lp)
        n = len(lp)
        top = V[lp]
        nlev = 9
        lev = np.linspace(0, 1, nlev)
        W = np.zeros((n, nlev, 3))
        for j_, t in enumerate(lev):
            zt = top[:, 2] * (1 - t) + pit.floor * t
            bulge = (0.045 * (nz(pu[lp] * 3, np.full(n, t * 2.0), 7.0, 51) - 0.5) * 2 + 0.02 * (nz(pu[lp], t * 3.0 + pv[lp], 20.0, 52) - 0.5) * 2) * (0.4 + t)
            lu, lv = pu[lp], pv[lp]
            # push the wall into the earth by the bulge (outwards from the pit centre)
            ou, ov = np.sign(lu) * (np.abs(lu) > pit.hu - 0.2) * 0.6, np.sign(lv) * (np.abs(lv) > pit.hv - 0.2) * 1.0
            nn = np.hypot(ou, ov) + 1e-9
            lu2, lv2 = lu + ou / nn * bulge * (t > 0), lv + ov / nn * bulge * (t > 0)
            wx_, wy_ = pit.world(lu2, lv2)
            W[:, j_, :] = np.stack([wx_, wy_, zt], 1)
        Vw = W.reshape(-1, 3)
        base = o
        jj = np.arange(n)[:, None]
        kk_ = np.arange(nlev - 1)[None, :]
        a_ = base + jj * nlev + kk_
        b_ = base + ((jj + 1) % n) * nlev + kk_
        Qw = np.stack([a_, a_ + 1, b_ + 1, b_], -1).reshape(-1, 4)
        Vs.append(Vw)
        Fs.append(Qw)
        zz = np.tile(lev, n)
        Aw = np.zeros((len(Vw), 4), np.float32)
        Aw[:, 0] = 0.75
        Aw[:, 1] = np.clip(0.9 * ss((nz(np.repeat(pu[lp], nlev), zz * 3.0, 9.0, 55) - 0.55) * 5), 0, 1)       # a band of stony clay in the wall
        Aw[:, 2] = 0.55 + 0.4 * zz
        As.append(Aw)
        o += len(Vw)
        # floor
        ring = np.stack([W[:, -1, 0], W[:, -1, 1], np.full(n, pit.floor)], 1)
        idx_ = [0]
        for i in range(1, n):
            if np.linalg.norm(ring[i] - ring[idx_[-1]]) > 1e-4:
                idx_.append(i)
        poly = [Vector(ring[i]) for i in idx_]
        F_ = []
        for t in mgeo.tessellate_polygon([poly]):
            a, b, c_ = ring[idx_[t[0]]], ring[idx_[t[1]]], ring[idx_[t[2]]]
            tri = [o + idx_[t[0]], o + idx_[t[1]], o + idx_[t[2]]]
            if np.cross(b - a, c_ - a)[2] < 0:
                tri = tri[::-1]
            F_.append(tri)
        fl = ring + np.stack([np.zeros(n), np.zeros(n), 0.012 * (nz(ring[:, 0], ring[:, 1], 5, 3) - 0.5)], 1)
        Vs.append(fl)
        Fs.append(np.array(F_))
        Af = np.zeros((n, 4), np.float32)
        Af[:, 0], Af[:, 2] = 0.9, 1.0
        As.append(Af)
        o += n
    quads = [f for f in Fs if f.shape[1] == 4]
    tris = [f for f in Fs if f.shape[1] == 3]
    L.mesh(col, PRE + "Grave_Earth", np.concatenate(Vs), [np.concatenate(quads), np.concatenate(tris)] if tris else np.concatenate(quads), L.soil(), True, ("h2m", np.concatenate(As)))
    # standing water in the bottom
    cx, cy = pit.world(-0.2, 0.02)
    th = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    rr = 0.3 * (1 + 0.4 * np.sin(3 * th + 1) + 0.15 * np.sin(5 * th))
    pu_, pv_ = -0.25 + rr * np.cos(th) * 1.5, rr * np.sin(th) * 0.9
    wx_, wy_ = pit.world(pu_, pv_)
    Vw = np.concatenate([np.stack([wx_, wy_, np.full(28, pit.floor + 0.014)], 1), [[cx, cy, pit.floor + 0.014]]])
    L.mesh(col, PRE + "Grave_Water", Vw, np.stack([np.full(28, 28), np.arange(28), (np.arange(28) + 1) % 28], 1)[:, ::-1], L.water(), True)
    # stones in the spoil
    pu_, pv_ = rng.uniform(-2.4, 2.4, 80), rng.uniform(-2.8, 1.6, 80)
    ok = pit.dp(pu_, pv_) > 0.1
    pu_, pv_ = pu_[ok], pv_[ok]
    sx, sy = pit.world(pu_, pv_)
    L.boulders(col, PRE + "Grave_Stones", np.stack([sx, sy, pit.z(sx, sy)], 1), (0.04, 0.2), None, 61)
    cl = L.boulder_mesh(PRE + "Grave_Clod_mesh", 9, 0.6, 2, 0.5)
    cl.materials[0] = L.soil()
    pu_, pv_ = rng.uniform(-2.4, 2.3, 170), rng.uniform(-2.6, 1.9, 170)
    ok = (pit.dp(pu_, pv_) > 0.03) & (pit.rise(pu_, pv_, np.maximum(pit.dp(pu_, pv_), 0)) > 0.08)
    cx_, cy_ = pit.world(pu_[ok], pv_[ok])
    L.scatter_at(col, PRE + "Grave_Clods", cl, np.stack([cx_, cy_, pit.z(cx_, cy_) - 0.01], 1), None, None, rng.uniform(0.05, 0.16, ok.sum()), 62)
    # planks, spade, lantern, coffin end
    rim = lambda u, v: float(pit.z(*pit.world(np.array(u), np.array(v))))        # noqa: E731
    pl_z0, pl_z1 = rim(0.35, 0.62), rim(0.35, -0.62)
    p0, p1 = pit.world(0.35, 0.8), pit.world(0.3, -0.85)
    timber.joinery(col, PRE + "Grave_PlankA", [dict(p0=(p0[0], p0[1], rim(0.35, 0.8) + 0.027), p1=(p1[0], p1[1], rim(0.3, -0.85) + 0.027), a=0.27, b=0.045, wear=1.0)], 3, "floor")
    for tag, (pa_, pb_), (za_, zb_), th_ in (("A", (p0, p1), (rim(0.35, 0.8), rim(0.3, -0.85)), 0.045),):
        t_ = np.linspace(0, 1, 15)
        xs_, ys_ = pa_[0] + (pb_[0] - pa_[0]) * t_, pa_[1] + (pb_[1] - pa_[1]) * t_
        zl = za_ + 0.027 + (zb_ - za_) * t_ - th_ / 2
        cl_ = zl - pit.z(xs_, ys_)
        print(f"GAP grave plank {tag}: underside minus surface along its length {cl_.min() * 100:+.1f} .. {cl_.max() * 100:+.1f} cm (ends on the collar, the middle spans the open pit)")
    q0, q1 = pit.world(-0.7, 0.95), pit.world(-0.75, -0.55)
    _qa, _qb = np.array((q0[0], q0[1], rim(-0.7, 0.95))), np.array((q1[0], q1[1], rim(-0.75, -0.55)))
    print(f"GAP grave plank B: ends rest {(0.025 - 0.02) * 100:+.1f} cm above the collar at both ends; spans the pit")
    timber.joinery(col, PRE + "Grave_PlankB", [dict(p0=(q0[0], q0[1], rim(-0.7, 0.95) + 0.025), p1=(q1[0], q1[1], rim(-0.75, -0.55) + 0.025), a=0.25, b=0.04, wear=1.0)], 4, "floor")
    best = None
    for _ in range(400):                                                      # plank C: where on the heap does a plank lie with least daylight under it?
        uc, vc, ang = rng.uniform(-1.6, 1.8), rng.uniform(-2.0, -0.7), rng.uniform(0, math.pi)
        du, dv = math.cos(ang), math.sin(ang)
        t_ = np.linspace(-0.65, 0.65, 15)
        uu, vv = uc + du * t_, vc + dv * t_
        xs_, ys_ = pit.world(uu, vv)
        zs_ = pit.z(xs_, ys_)
        if (pit.dp(uu, vv) < 0.4).any() or zs_.min() < gz(*pit.world(uc, vc)) + 0.12:
            continue
        line = zs_[0] + (zs_[-1] - zs_[0]) * (t_ + 0.65) / 1.3
        # a stiff board rests on the higher points: lift the line until nothing is above it, then see how far it floats
        lift = float(np.max(zs_ - line))
        cl_ = line + lift - zs_
        score = cl_.max() + 0.5 * abs(lift)
        if best is None or score < best[0]:
            best = (score, uc, vc, ang, lift)
    _, uc, vc, ang, lift = best
    h0, h1 = pit.world(uc - 0.65 * math.cos(ang), vc - 0.65 * math.sin(ang)), pit.world(uc + 0.65 * math.cos(ang), vc + 0.65 * math.sin(ang))
    z0_, z1_ = float(pit.z(*h0)) + lift + 0.02, float(pit.z(*h1)) + lift + 0.02
    t_ = np.linspace(0, 1, 15)
    xs_, ys_ = h0[0] + (h1[0] - h0[0]) * t_, h0[1] + (h1[1] - h0[1]) * t_
    cl_ = (z0_ + (z1_ - z0_) * t_ - 0.02) - pit.z(xs_, ys_)
    print(f"GAP grave plank C on the spoil: underside minus surface {cl_.min() * 100:+.1f} .. {cl_.max() * 100:+.1f} cm")
    timber.joinery(col, PRE + "Grave_PlankC", [dict(p0=(h0[0], h0[1], z0_), p1=(h1[0], h1[1], z1_), a=0.26, b=0.04, wear=1.0)], 5, "floor")
    # spade standing in the heap
    sxp, syp = pit.world(-0.35, -1.0)
    sz = float(pit.z(sxp, syp))
    lean = np.array((0.16, 0.05, 1.0))
    lean = unit(lean)
    tip = np.array((sxp, syp, sz - 0.1))
    blade_top = tip + lean * 0.3
    metal.bar(col, PRE + "Grave_SpadeBlade", [tuple(tip), tuple(tip + lean * 0.15), tuple(blade_top)], (0.19, 0.006), taper=0.9)
    timber.beam(col, PRE + "Grave_SpadeShaft", tuple(blade_top - lean * 0.02), tuple(blade_top + lean * 0.78), 0.034, 0.034, seed=6, up=(0, 1, 0))
    gp = blade_top + lean * 0.78
    metal.bar(col, PRE + "Grave_SpadeGrip", [tuple(gp + np.array((0.0, -0.08, -0.03))), tuple(gp + np.array((0.0, -0.085, 0.02))), tuple(gp + np.array((0.0, 0.0, 0.045))), tuple(gp + np.array((0.0, 0.085, 0.02))), tuple(gp + np.array((0.0, 0.08, -0.03)))], (0.026, 0.026), round_=True)
    # lantern on the low collar on the path side
    lx, ly = pit.world(-0.7, 1.75)
    ang_ = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    surf = pit.z(lx + 0.09 * np.cos(ang_), ly + 0.09 * np.sin(ang_))
    lz = float(surf.max()) - 0.004
    print(f"GAP lantern: base rim minus surface {(lz - surf.max()) * 100:+.1f} .. {(lz - surf.min()) * 100:+.1f} cm")
    lantern(col, (float(lx), float(ly), lz), 5)
    # the old coffin showing in the end wall
    coffin_end(col, pit)
    return pit


def lantern(col, p, seed):
    x, y, z = p
    h = 0.24
    iron_ = iron()
    metal.bars(col, PRE + "Lantern_Frame", [((x + sx * 0.062, y + sy * 0.062, z + 0.02), (x + sx * 0.062, y + sy * 0.062, z + 0.02 + h), (0.012, 0.012)) for sx in (-1, 1) for sy in (-1, 1)] +
               [((x - 0.07, y + sy * 0.062, z + 0.02 + zz), (x + 0.07, y + sy * 0.062, z + 0.02 + zz), (0.014, 0.008)) for sy in (-1, 1) for zz in (0.0, h)] +
               [((x + sx * 0.062, y - 0.07, z + 0.02 + zz), (x + sx * 0.062, y + 0.07, z + 0.02 + zz), (0.014, 0.008)) for sx in (-1, 1) for zz in (0.0, h)], round_=False)
    base = lathe_mesh(PRE + "Lantern_Base_mesh", [(0.0, 0.0), (0.085, 0.0), (0.09, 0.012), (0.08, 0.024), (0.0, 0.024)], 14, iron_)
    ob = core.link(col, PRE + "Lantern_Base", base)
    ob.location = (x, y, z)
    cap = lathe_mesh(PRE + "Lantern_Cap_mesh", [(0.095, 0.0), (0.098, 0.012), (0.075, 0.03), (0.035, 0.07), (0.016, 0.085), (0.02, 0.095), (0.0, 0.11)], 14, iron_)
    ob = core.link(col, PRE + "Lantern_Cap", cap)
    ob.location = (x, y, z + 0.02 + h)
    metal.bar(col, PRE + "Lantern_Handle", [(x - 0.075, y, z + 0.02 + h + 0.04), (x, y, z + 0.02 + h + 0.2), (x + 0.075, y, z + 0.02 + h + 0.04)], (0.012, 0.012), round_=True)
    glass = mats.old_glass(tint=(0.9, 0.82, 0.62), rough=0.05, name=MP + "lantern_glass")
    for k in range(4):
        a = k * math.pi / 2
        c, s_ = math.cos(a), math.sin(a)
        P = [(x + c * 0.056 - s_ * w_, y + s_ * 0.056 + c * w_, z + 0.03 + zz) for w_, zz in ((-0.05, 0.0), (0.05, 0.0), (0.05, h - 0.02), (-0.05, h - 0.02))]
        L.mesh(col, f"{PRE}Lantern_Pane{k}", np.array(P), np.array([(0, 1, 2, 3)]), glass, True)
    objs, li = metal.candle(col, PRE + "Lantern_Candle", (x, y, z + 0.024), 0.1, 0.016, seed=seed, stick=0.0, watts=60)
    LIGHTS.append(("Graveyard_Lantern", (x, y, z + 0.14), 55.0, (1.0, 0.62, 0.3), 0.06))


def coffin_end(col, pit):
    """The end of an older coffin where the grave-digger cut through it: board ends, a split side and the dark inside."""
    zf = pit.floor
    pcs = []
    for k, vc in enumerate((-0.2, -0.1, 0.0, 0.1, 0.2)):
        u0 = -pit.hu + 0.02
        u1 = -pit.hu + 0.5 + 0.06 * math.sin(k * 2.3)
        pcs.append((pit.world(u0 - 0.1, vc), pit.world(u1, vc), zf + 0.27 + 0.004 * k, 0.095, 0.022))
    out = []
    for p0, p1, z, a, b in pcs:
        out.append(dict(p0=(p0[0], p0[1], z), p1=(p1[0], p1[1], z - 0.01), a=a, b=b, wear=1.0))
    for sd in (-1, 1):
        q0, q1 = pit.world(-pit.hu - 0.1, sd * 0.215), pit.world(-pit.hu + (0.45 if sd < 0 else 0.3), sd * 0.215)
        out.append(dict(p0=(q0[0], q0[1], zf + 0.14), p1=(q1[0], q1[1], zf + 0.14), a=0.022, b=0.24, wear=1.0))
    e0, e1 = pit.world(-pit.hu + 0.5, -0.215), pit.world(-pit.hu + 0.5, 0.215)
    out.append(dict(p0=(e0[0], e0[1], zf + 0.13), p1=(e1[0], e1[1], zf + 0.13), a=0.022, b=0.26, wear=1.0))
    timber.joinery(col, PRE + "Grave_CoffinEnd", out, 8, "floor")


# ----------------------------------------------------------------------------------------------------------- the lychgate
def lychgate(col, spec, seed=41):
    rng = np.random.default_rng(seed)
    G = np.array(spec.GRAVES["lychgate"], float)
    d = unit(np.array(spec.GRAVES["path"][1]) - np.array(spec.GRAVES["path"][0]))           # along the path
    c = np.array((-d[1], d[0]))                                                             # across it
    P = lambda a, b: G + d * a + c * b                                                       # noqa: E731
    pa, pb = 1.2, 1.5
    posts = [(a, b) for a in (-pa, pa) for b in (-pb, pb)]
    gzp = {k: gz(*P(*k)) for k in posts}
    zpl = max(gzp.values()) + 0.3
    zt = zpl + 2.45                                                                         # post tops
    mem, kids = [], []
    for k, (a, b) in enumerate(posts):
        p = P(a, b)
        C.dress(stone.blocks(col, f"{PRE}Lych_Plinth{k}", [(-0.26, 0.26, -0.26, 0.26, gzp[(a, b)] - gz(*p) - 0.3, zpl - gz(*p))], (p[0], p[1], gz(*p)), (d[0], d[1]), seed + k, r=0.02))
        mem.append(dict(p0=(p[0], p[1], zpl - 0.02), p1=(p[0], p[1], zt), b=0.23, d=0.23, up=(c[0], c[1], 0), chamfer=0.03))
    zp = zt                                                                                 # wall plates and tie beams
    for b in (-pb, pb):
        mem.append(dict(p0=(*P(-pa - 0.25, b), zp + 0.1), p1=(*P(pa + 0.25, b), zp + 0.1), b=0.2, d=0.22, sag=0.012))
    for a in (-pa, pa):
        mem.append(dict(p0=(*P(a, -pb - 0.2), zp - 0.1), p1=(*P(a, pb + 0.2), zp - 0.1), b=0.2, d=0.2, sag=0.015))
    for a, b, sa, sb in ((-pa, -pb, 1, 1), (-pa, pb, 1, -1), (pa, -pb, -1, 1), (pa, pb, -1, -1)):
        mem.append(dict(p0=(*P(a, b + sb * 0.08), zp - 0.62), p1=(*P(a + sa * 0.08, b + sb * 0.75), zp - 0.12), b=0.11, d=0.13))                 # knee braces across
        mem.append(dict(p0=(*P(a + sa * 0.08, b), zp - 0.62), p1=(*P(a + sa * 0.8, b - sb * 0.0), zp + 0.05), b=0.11, d=0.13))               # and along
    ridge = zp + 1.25
    for a in (-pa - 0.05, pa + 0.05):                                                       # principal rafters and the king post
        for sgn in (-1, 1):
            mem.append(dict(p0=(*P(a, sgn * (pb + 0.2)), zp + 0.12), p1=(*P(a, 0.0), ridge - 0.04), b=0.14, d=0.16))
        mem.append(dict(p0=(*P(a, 0.0), zp - 0.05), p1=(*P(a, 0.0), ridge - 0.06), b=0.1, d=0.1))
    mem.append(dict(p0=(*P(-pa - 0.5, 0.0), ridge - 0.1), p1=(*P(pa + 0.5, 0.0), ridge - 0.1), b=0.16, d=0.18, sag=0.15))
    timber.members(col, PRE + "Lych_Frame", mem, seed)
    C.pitched_roof(col, PRE + "Lych_Roof", tuple(P(-pa - 0.35, 0.0)), tuple(P(pa + 0.35, 0.0)), pb + 0.4, zp + 0.1, ridge, 0.3, 0.16, 0.24, 0.32, 0.03, holes=[(1, 0.3, 0.5, 0.35), (-1, 0.78, 0.3, 0.25)], seed=seed + 3)
    # the gate: two leaves between the north posts, one ajar
    a0 = -pa
    for side, ajar in ((-1, False), (1, True)):
        hb = side * (pb - 0.115)
        leaf_w, leaf_h, zb = 1.29, 1.0, gzp[(a0, side * pb)] + 0.28
        pcs = [dict(p0=(0.0, 0.0, 0.1), p1=(0.0, leaf_w * -side, 0.1), a=0.1, b=0.045), dict(p0=(0.0, 0.0, leaf_h - 0.1), p1=(0.0, leaf_w * -side, leaf_h - 0.1), a=0.1, b=0.045),
               dict(p0=(0.0, 0.0, leaf_h * 0.5), p1=(0.0, leaf_w * -side, leaf_h * 0.5), a=0.07, b=0.04),
               dict(p0=(0.0, 0.0, 0.0), p1=(0.0, 0.0, leaf_h), a=0.1, b=0.05), dict(p0=(0.0, -side * (leaf_w - 0.05), 0.0), p1=(0.0, -side * (leaf_w - 0.05), leaf_h), a=0.1, b=0.05),
               dict(p0=(0.0, -side * 0.05, 0.1), p1=(0.0, -side * (leaf_w - 0.07), leaf_h - 0.1), a=0.08, b=0.035)]
        for i in range(int(leaf_w / 0.15)):
            y = -side * (0.15 + 0.15 * i)
            pcs.append(dict(p0=(0.0, y, 0.05), p1=(0.0, y, leaf_h - 0.05 - 0.04 * ((i * 7) % 3)), a=0.055, b=0.028))
        ang = math.radians(rng.uniform(50, 62)) * (-side) if ajar else math.radians(rng.normal(0, 1.5))
        base = P(a0, hb)
        cs_, sn_ = math.cos(ang), math.sin(ang)
        # the leaf's local y runs across the gate; rotate it about the hinge (vertical) by ang and sag a little
        def at(p, base=base, cs_=cs_, sn_=sn_, zb=zb):
            y_, z_ = p[1], p[2]
            u = c * (y_ * cs_) + d * (y_ * sn_)                                  # swung about the hinge post by ang, its free end sagging
            return (base[0] + u[0], base[1] + u[1], zb + z_ - (0.025 * abs(y_) if ajar else 0.01 * abs(y_)))
        pcs2 = [dict(p, p0=at(p["p0"]), p1=at(p["p1"])) for p in pcs]
        timber.joinery(col, f"{PRE}Lych_Gate{'B' if ajar else 'A'}", pcs2, seed + 9 + side, "oak")
        for zz in (0.2, leaf_h - 0.2):
            metal.bar(col, f"{PRE}Lych_Strap{'B' if ajar else 'A'}{int(zz * 10)}", [at((0, 0.02 * -side, zz)), at((0, -side * 0.3, zz)), at((0, -side * 0.62, zz))], (0.04, 0.008), taper=0.4)
    # the coffin stone, and the leaning iron of an old lantern bracket on the king post is left out
    xs = P(0.0, -1.08)
    ang = math.atan2(d[1], d[0])
    zc = gz(*xs)
    C.dress(stone.blocks(col, PRE + "Lych_CoffinStone", [(-0.95, 0.95, -0.27, 0.27, 0.4 - 0.0, 0.55), (-0.82, -0.5, -0.22, 0.22, -0.2, 0.4), (0.5, 0.82, -0.22, 0.22, -0.2, 0.4)], (xs[0], xs[1], zc), (d[0], d[1]), seed + 20, r=0.02))


# ----------------------------------------------------------------------------------------------------------- crows
class Parts:
    """Accumulates one mesh from lofts, feathers and tubes."""

    def __init__(self):
        self.V, self.F, self.n = [], [], 0

    def add(self, V, Q=None, Tr=None):
        V = np.asarray(V, float)
        self.V.append(V)
        if Q is not None and len(Q):
            self.F.append(np.asarray(Q, np.int64) + self.n)
        if Tr is not None and len(Tr):
            self.F.append(np.asarray(Tr, np.int64) + self.n)
        self.n += len(V)

    def mesh(self, col, name, mat):
        return L.mesh(col, name, np.concatenate(self.V), self.F, mat, True)


def thigh(centre, sides=10):
    """A feathered thigh: a short teardrop swelling out of the belly and narrowing to the leg. Returns V, Q."""
    prof = [(0.014, 0.02), (0.02, 0.008), (0.0175, -0.006), (0.0125, -0.02), (0.009, -0.034), (0.0065, -0.046)]
    th = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    V = np.concatenate([np.stack([r * np.cos(th), r * np.sin(th) * 0.9, np.full(sides, z)], 1) for r, z in prof]) + centre
    i = np.arange(len(prof) - 1)[:, None]
    j = np.arange(sides)[None, :]
    Q = np.stack([i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j], -1).reshape(-1, 4)
    return V, Q


def rotx_(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def roty_(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def feather(P0, D, N, length, width, droop=0.0, camber=0.0035, nl=7, ns=5, edge=0.0):
    """One feather: a curved, cambered vane with a rounded tip. D along it, N the way it faces. Returns V, Q."""
    D = unit(D)
    N = unit(np.asarray(N, float) - D * np.dot(N, D))
    B = np.cross(N, D)
    t = np.linspace(0, 1, nl)[:, None]
    s = np.linspace(-1, 1, ns)[None, :]
    w = width * (np.clip(1 - t ** 3.2, 0, 1) ** 0.5) * (0.5 + 0.5 * np.minimum(1, t * 6))
    pos = P0[None, None, :] + (D * length)[None, None, :] * t[..., None] + B[None, None, :] * (s * w / 2 + 0.12 * w * t * 0)[..., None] + \
        N[None, None, :] * (camber * (1 - s ** 2) + droop * length * t ** 2 + edge * s ** 2)[..., None]
    idx = np.arange(nl * ns).reshape(nl, ns)
    Q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    return pos.reshape(-1, 3), Q


def tube(a, b, r0, r1, sides=7, mid=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax = unit(b - a)
    u = unit(np.cross(ax, (0, 0, 1.0)) if abs(ax[2]) < 0.95 else np.cross(ax, (1.0, 0, 0)))
    v = np.cross(ax, u)
    th = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ks = np.array([0.0, 0.5, 1.0])
    V = []
    for k in ks:
        c = a + (b - a) * k + (np.zeros(3) if mid is None else np.asarray(mid, float) * (1 - (2 * k - 1) ** 2))
        r = r0 + (r1 - r0) * k
        V.append(c[None] + r * (np.cos(th)[:, None] * u[None] + np.sin(th)[:, None] * v[None]))
    V = np.concatenate(V + [b[None] + 0 * u[None]])
    i = np.arange(2)[:, None]
    j = np.arange(sides)[None, :]
    Q = np.stack([i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j], -1).reshape(-1, 4)
    Tr = np.stack([np.full(sides, 3 * sides), 2 * sides + (np.arange(sides) + 1) % sides, 2 * sides + np.arange(sides)], 1)
    return V, Q, Tr


def crow(col, name, feet, yaw, pose="perch", seed=1, normals=None, look=0.0, hz=0.125, pitch=None):
    """A carrion crow, 45 cm beak to tail tip. feet: two world contact points (left, right). pose: perch, ground, launch.
    Lofted body, head and stout bill, about 100 separate wing, tail and contour feathers, legs in feather trousers and toes that stand
    exactly on the surface. Built in the bird's own frame (x forward) so the barbs of the material run along it."""
    rng = np.random.default_rng(seed)
    feet = [np.asarray(f, float) for f in feet]
    O = np.mean(feet, axis=0)
    Rw = Rz(yaw)
    fl = [Rw.T @ (f - O) for f in feet]
    nl_ = [Rw.T @ unit(np.asarray(n, float)) for n in (normals or [(0.0, 0.0, 1.0)] * 2)]
    pitch = math.radians({"perch": 24, "ground": 14, "launch": 52}[pose]) if pitch is None else pitch
    P = Parts()
    X = (-0.12, -0.06, 0.0, 0.06, 0.10, 0.125)
    body = T.loft([(x_, 0, z_) for x_, z_ in zip(X, (0.0, 0.01, 0.018, 0.03, 0.045, 0.058))], [0.016, 0.04, 0.056, 0.052, 0.038, 0.03], [0.018, 0.044, 0.06, 0.056, 0.042, 0.034], sides=16, step=0.012, caps=(True, True))
    P.add(*body)
    hd = rng.normal(0, 0.25) + look
    ph = -0.1 + 0.2 * rng.random()
    Rh = rotz_(hd) @ roty_(ph)
    pivot = np.array((0.105, 0, 0.048))
    head = T.loft([(0.1, 0, 0.046), (0.13, 0, 0.058), (0.158, 0, 0.065), (0.18, 0, 0.063), (0.198, 0, 0.056)], [0.032, 0.035, 0.035, 0.031, 0.022], [0.034, 0.037, 0.038, 0.034, 0.024], sides=14, step=0.01, caps=(False, True))
    up_b = T.loft([(0.185, 0, 0.058), (0.22, 0, 0.0585), (0.25, 0, 0.053), (0.276, 0, 0.037)], [0.0215, 0.0185, 0.0115, 0.002], [0.021, 0.0185, 0.0115, 0.002], sides=10, step=0.008, caps=(False, True))
    lo_b = T.loft([(0.19, 0, 0.044), (0.218, 0, 0.043), (0.244, 0, 0.042), (0.266, 0, 0.039)], [0.0165, 0.0125, 0.0075, 0.0015], [0.0115, 0.0095, 0.0065, 0.0015], sides=10, step=0.008, caps=(False, True))
    for part in (head, up_b, lo_b):
        V = (np.asarray(part[0]) - pivot) @ Rh.T + pivot
        P.add(V, part[1], part[2])
    for sg in (-1, 1):                                                                       # eyes
        e = (np.array((0.165, sg * 0.0305, 0.069)) - pivot) @ Rh.T + pivot
        V, Q, Tr = T.ellipsoid(e, (0.0065, 0.0042, 0.0065), 2)
        P.add(V, None, Tr)
    for k in range(10):                                                                      # the tail: ten feathers in a fan, drooping
        a = (k - 4.5) * math.radians(4.2) + rng.normal(0, 0.012)
        D = np.array((-math.cos(a), math.sin(a), -0.07 - 0.02 * (k % 2) + (0.14 if pose == "launch" else 0.0)))
        V, Q = feather(np.array((-0.095, math.sin(a) * 0.012, 0.004 + 0.0007 * (k % 3))), D, (0.0, 0.0, 1.0), 0.15 + 0.008 * rng.random(), 0.036, 0.1, 0.002)
        P.add(V, Q)
    for sg in (-1, 1):                                                                       # wings
        if pose == "launch":
            S = np.array((0.035, sg * 0.05, 0.055))
            sw = unit(np.array((-0.1, sg * 0.8, 0.6 + 0.12 * sg)))
            ch = unit(np.array((-1.0, 0.0, -0.1)))
            n0 = unit(np.cross(sw, ch)) * (1 if sg > 0 else -1)
            for lay, (nf, l0, l1, wd, dr) in enumerate(((11, 0.1, 0.27, 0.034, -0.06), (8, 0.05, 0.12, 0.027, -0.04))):
                for i in range(nf):
                    q = i / (nf - 1)
                    phi = math.radians(78) * (1 - q) ** 1.3 + rng.normal(0, 0.03)
                    D = unit(sw * math.cos(phi) + ch * math.sin(phi))
                    ln = l0 + (l1 - l0) * q ** 0.8 + rng.normal(0, 0.004)
                    V, Q = feather(S + sw * (0.03 + 0.13 * q) + n0 * (0.0012 * lay), D, n0, ln, wd, dr, 0.002)
                    P.add(V, Q)
        else:
            S = np.array((0.03, sg * 0.047, 0.042))
            for lay, (nf, ln0, ln1, wd, dz) in enumerate(((9, 0.2, 0.27, 0.03, 0.0), (7, 0.135, 0.185, 0.03, 0.002), (3, 0.1, 0.14, 0.036, 0.004), (7, 0.05, 0.075, 0.024, 0.006))):
                for i in range(nf):
                    q = i / (nf - 1)
                    root = S + np.array((-0.011 * i * (1.35 if lay < 2 else 1.0) - (0.02 if lay == 3 else 0), sg * (-0.004 * i), -0.0012 * i + dz))
                    a = rng.normal(0, 0.02)
                    out = 0.05 + 0.05 * q
                    D = unit(np.array((-math.cos(a), sg * out, -0.05 * (1 - q) - 0.02)))
                    n_out = unit(np.array((0.0, sg * 0.78, 0.62)))
                    ln = ln0 + (ln1 - ln0) * (1 - abs(2 * q - 0.7)) + rng.normal(0, 0.004)
                    V, Q = feather(root + n_out * 0.002 * lay, D, n_out, ln, wd, 0.04, 0.002)
                    P.add(V, Q)
    for _ in range(96):                                                                      # contour feathers on the back, breast and flanks, each lying down
        th = rng.uniform(0, 2 * np.pi)
        x = rng.uniform(-0.07, 0.12)
        kx = (-0.12, -0.06, 0.0, 0.06, 0.10, 0.125)
        r = np.interp(x, kx, (0.016, 0.04, 0.056, 0.052, 0.038, 0.03))
        rh = np.interp(x, kx, (0.018, 0.044, 0.06, 0.056, 0.042, 0.034))
        zc = np.interp(x, kx, (0.0, 0.01, 0.018, 0.03, 0.045, 0.058))
        p = np.array((x, r * math.cos(th), zc + rh * math.sin(th)))
        nrm = unit(np.array((0.0, math.cos(th) / r, math.sin(th) / rh)))
        D = unit(np.array((-1.0, 0.0, 0.0)) - nrm * 0.1)
        V, Q = feather(p - nrm * 0.001, D, nrm, rng.uniform(0.034, 0.055), rng.uniform(0.02, 0.028), 0.12, 0.0012, nl=5, ns=3)
        P.add(V, Q)
    Rb = roty_(-pitch)
    C0 = np.mean(fl, axis=0) + np.array((0.0, 0.0, hz)) + np.array((-0.02, 0, 0))
    out = Parts()
    out.V = [v @ Rb.T + C0 for v in P.V]
    out.F, out.n = P.F, P.n
    for i, (F_, n_) in enumerate(zip(fl, nl_)):                                              # legs in feather trousers, toes flat on the surface
        n_ = unit(n_)
        H = C0 + Rb @ np.array((0.02, (0.033 if i == 0 else -0.033), -0.03))
        for k in range(9):                                                                    # shaggy thigh feathers hanging over the top of the leg
            th_ = 2 * math.pi * k / 9 + rng.normal(0, 0.15)
            ou = np.array((math.cos(th_), math.sin(th_), 0.0))
            D = unit(np.array((0.15 + 0.4 * ou[0], 0.4 * ou[1], -1.0)))
            V, Q = feather(H + ou * 0.013 + np.array((0, 0, 0.016)), D, ou + np.array((0, 0, 0.3)), rng.uniform(0.04, 0.058), 0.021, 0.08, 0.0015, nl=5, ns=3)
            out.add(V, Q)
        V, Q, Tr = tube(H + np.array((0, 0, -0.025)), F_ + n_ * 0.004, 0.0056, 0.0043, 7)
        out.add(V, Q, Tr)
        fwd = np.array((1.0, 0, 0))
        fwd = unit(fwd - n_ * np.dot(fwd, n_))
        side = np.cross(n_, fwd)
        for ang, ln in ((0.0, 0.05), (0.5, 0.042), (-0.5, 0.042), (math.pi, 0.034)):
            dir_ = -fwd if ang == math.pi else unit(fwd * math.cos(ang) + side * math.sin(ang))
            a_ = F_ + n_ * 0.0035
            V, Q, Tr = tube(a_, a_ + dir_ * ln - n_ * 0.0007, 0.0035, 0.0017, 6)
            out.add(V, Q, Tr)
            cl = a_ + dir_ * ln
            V, Q, Tr = tube(cl, cl + dir_ * 0.011 - n_ * 0.0045, 0.0017, 0.0003, 5)
            out.add(V, Q, Tr)
    ob = out.mesh(col, name, feather_mat())
    ob.matrix_world = Matrix(M4(Rw, O))
    return ob


def rotz_(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
def top_at(sd, x, h):
    """Height of the top of a stone outline at local x (scanned down from above)."""
    zs = np.arange(h + 0.06, h - 0.45, -0.001)
    ins = sd(np.full(len(zs), x), zs) < 0
    return float(zs[np.argmax(ins)]) if ins.any() else h


def crow_on_stone(col, name, st, x_off, seed, pose="perch"):
    """A crow perched on a stone's top: each foot stands on the real outline, so the legs differ with the slope."""
    M = st["M"]
    feet, nrm = [], []
    for sgn in (-1, 1):
        xl = x_off + sgn * 0.035
        z0, z1 = top_at(st["sd"], xl - 0.01, st["h"]), top_at(st["sd"], xl + 0.01, st["h"])
        zt = top_at(st["sd"], xl, st["h"]) - 0.007
        feet.append((M @ np.array((xl, -0.0, zt, 1.0)))[:3])
        nl_ = unit(np.array((-(z1 - z0) / 0.02, 0.0, 1.0)))
        nrm.append(M[:3, :3] @ nl_)
    # the crow faces along the top edge of the stone (local x), turned a little
    fwd = (M[:3, :3] @ np.array((1.0, 0, 0)))[:2]
    yaw = math.atan2(fwd[1], fwd[0]) + (math.pi if seed % 2 else 0.0) + 0.4 * math.sin(seed * 2.1)
    # the left foot is the one on the crow's left once it is turned
    L_ = np.array((-math.sin(yaw), math.cos(yaw)))
    if np.dot(feet[0][:2] - feet[1][:2], L_) < 0:
        feet.reverse()
        nrm.reverse()
    print(f"GAP {name}: both feet on the stone top (contact by construction), legs {np.linalg.norm(feet[0] - feet[1]) * 100:.0f} cm apart")
    CROWS.append((name, np.mean(feet, 0), yaw))
    return crow(col, name, feet, yaw, pose, seed, nrm)


def wall_edge(col):
    L.dyke(col, PRE + "Wall", [(-46.35, -37.0), (-46.2, -31.0), (-46.45, -25.0), (-46.7, -19.8)], ground_z, 0.85, 0.56, 0.75, (0.2, 0.5), 5)


def build(col, spec):
    del TEST_VIEWS[3:]
    del LIGHTS[:]
    del LIDS[:], STONES[:], HEROES[:], CROWS[:], SNAPS[:]
    TRIS.clear()
    W = World(spec)
    feats = dict(tombA=(-59.7, -30.9, 0.12), tombB=(-51.4, -34.7, -0.08), obelisk=(-48.4, -22.7, 0.0), plot=(-59.0, -24.4, 0.07))
    for (fx, fy, _), r in zip(feats.values(), (2.0, 2.3, 1.25, 2.15)):
        W.discs.append((fx, fy, r))
    graves, ledgers, mh, ms = place_headstones(col, W, spec)
    # ledgers: the nearest one carries lettering
    for i, g in enumerate(sorted(ledgers, key=lambda g: np.hypot(*(np.array(g["c"]) - CAM)))):
        ledger(col, g, 800 + i, "near" if i == 0 else "mid")
    table_tomb(col, W, PRE + "TombA", *feats["tombA"][:2], feats["tombA"][2], "closed", 61)
    table_tomb(col, W, PRE + "TombB", *feats["tombB"][:2], feats["tombB"][2], "slid", 62, "far")
    obelisk(col, W, feats["obelisk"][0], feats["obelisk"][1])
    inner, sxy, yaw = railed_plot(col, W, *feats["plot"][:2], feats["plot"][2])
    mh.append(inner)
    sx, sy = sxy
    Ms = stone_matrix(sx, sy, yaw + math.pi / 2 + math.radians(190) - math.pi / 2 + 0.0, math.radians(4), 1.0)
    make_stone(col, PRE + "Plot_Head", "round", 0.55, 0.85, 0.11, 4242, "mid", Ms, tone=0.5)
    build_mounds(col, mh, ms)
    pit = open_grave(col, spec)
    lychgate(col, spec)
    wall_edge(col)
    crows(col, spec, pit)
    views(spec, pit)
    report(col)


def crows(col, spec, pit):
    """Seven crows: three on stones, one on the lychgate ridge, two on the ground, one launching."""
    cand = [st for st in STONES if st["kind"] in ("round", "slab", "shouldered") and 6.0 < np.hypot(*(np.array(st["pos"]) - CAM)) < 16]
    view = unit(np.array((34.0, 23.5)))
    cand.sort(key=lambda st: abs(np.cross(view, unit(np.array(st["pos"]) - CAM))) * 12 + np.hypot(*(np.array(st["pos"]) - CAM)) * 0.2)
    picked = []
    for st in cand:
        if all(np.hypot(*(np.array(st["pos"]) - np.array(p["pos"]))) > 4.0 for p in picked):
            picked.append(st)
        if len(picked) == 3:
            break
    for i, st in enumerate(picked):
        crow_on_stone(col, f"{PRE}Crow_Stone{i}", st, float(np.random.default_rng(i).uniform(-0.06, 0.06)), 300 + 7 * i, "perch")
    # on the lychgate ridge
    G = np.array(spec.GRAVES["lychgate"], float)
    d = unit(np.array(spec.GRAVES["path"][1]) - np.array(spec.GRAVES["path"][0]))
    rz = max(gz(*(G + d * a + np.array((-d[1], d[0])) * b)) for a in (-1.2, 1.2) for b in (-1.5, 1.5)) + 0.3 + 2.45 + 1.25
    s_ = (2.9 + 0.6) / 2 - 0.0
    dip = 0.16 * (0.35 + 0.65 + 0.35 * (L.fbm(np.array(s_ * 0.35), np.array(1.5), 44 + 1, 2) - 0.5))
    base = G + d * 0.35
    cdir = np.array((-d[1], d[0]))
    yaw = math.atan2(cdir[1], cdir[0])
    f0 = np.array((*(base + cdir * 0.03), float(rz - dip + 0.085)))
    f1 = np.array((*(base - cdir * 0.03), float(rz - dip + 0.085)))
    crow(col, PRE + "Crow_Lych", [f0, f1], yaw + math.pi, "perch", 330)
    CROWS.append((PRE + "Crow_Lych", (f0 + f1) / 2, yaw + math.pi))
    # on the ground: one on the spoil heap, one among the graves
    hx, hy = pit.world(0.5, -1.15)
    hz_ = float(pit.z(hx, hy))
    fl = [np.array((hx + 0.03, hy, float(pit.z(hx + 0.03, hy)))), np.array((hx - 0.03, hy + 0.02, float(pit.z(hx - 0.03, hy + 0.02))))]
    crow(col, PRE + "Crow_Heap", fl, 2.1, "ground", 340)
    CROWS.append((PRE + "Crow_Heap", (fl[0] + fl[1]) / 2, 2.1))
    gx, gy = -57.2, -33.4
    ft = [np.array((gx, gy + 0.03, gz(gx, gy + 0.03))), np.array((gx + 0.1, gy - 0.03, gz(gx + 0.1, gy - 0.03)))]
    crow(col, PRE + "Crow_Ground", ft, 0.6, "ground", 350)
    CROWS.append((PRE + "Crow_Ground", (ft[0] + ft[1]) / 2, 0.6))
    # launching from the ground, one foot still down
    lx, ly = -54.3, -33.0
    f_a = np.array((lx, ly + 0.03, gz(lx, ly + 0.03)))
    f_b = np.array((lx - 0.09, ly - 0.03, gz(lx - 0.09, ly - 0.03) + 0.045))
    crow(col, PRE + "Crow_Launch", [f_a, f_b], 3.6, "launch", 360, hz=0.14)
    CROWS.append((PRE + "Crow_Launch", (f_a + f_b) / 2, 3.6))


def views(spec, pit):
    del TEST_VIEWS[3:]
    c1 = pit.world(1.6, 3.6)
    TEST_VIEWS[1] = ((float(c1[0]), float(c1[1]), gz(*c1) + 2.0), (*[float(v) for v in pit.world(-0.2, -0.4)], pit.floor + 0.1), 30)
    if HEROES:
        best = [i for i in HEROES if STONES[i]["ornament"] and len(STONES[i]["lines"]) >= 4] or HEROES
        st = STONES[best[0]]
        M = st["M"]
        zt = (st["z_o"] - 0.28) if st["z_o"] else st["h"] * 0.5
        zo = st["z_o"] if st["z_o"] else st["h"] * 0.8
        for dist, zc, lens in ((0.9, zt, 35), (0.62, zo, 40)):                                                                              # 3 face-on at 0.9 m, 4 the skull
            cam = (M @ np.array((0.0, -dist, zc + 0.05, 1.0)))[:3]
            tgt = (M @ np.array((0.0, 0.0, zc, 1.0)))[:3]
            TEST_VIEWS.append((tuple(cam), tuple(tgt), lens))
    TEST_VIEWS.append(((-58.0, -34.2, gz(-58.0, -34.2) + 1.3), (-59.7, -30.9, gz(-59.7, -30.9) + 0.9), 30))                                  # 5 table tomb
    TEST_VIEWS.append(((-59.4, -32.2, LIDS[0][1] + 1.0), (-59.7, -30.9, LIDS[0][1]), 35))                                                      # lid lettering
    TEST_VIEWS.append(((-56.5, -27.0, gz(-56.5, -27.0) + 1.5), (-59.0, -24.4, gz(-59.0, -24.4) + 0.7), 32))
    TEST_VIEWS.append(((-54.0, -37.6, gz(-54.0, -37.6) + 1.9), (-51.4, -34.7, gz(-51.4, -34.7) + 1.0), 32))                                  # 6 railed plot
    TEST_VIEWS.append((tuple(pit.world(0.3, 2.3) + (gz(*pit.world(0.3, 2.3)) + 1.35,)), (*pit.world(-0.1, -0.5), pit.floor + 0.25), 32))                  # 7 into the open grave
    for k, (qx, qy) in enumerate(SNAPS[:3]):                                                                                              # fallen and snapped stones (after the crows)
        a_ = math.radians(215)
        cam = (qx + 1.7 * math.cos(a_), qy + 1.7 * math.sin(a_), gz(qx + 1.7 * math.cos(a_), qy + 1.7 * math.sin(a_)) + 1.0)
        TEST_VIEWS.append((cam, (qx, qy, gz(qx, qy) + 0.25), 32))
    byname = {n: (p, y) for n, p, y in CROWS}
    for nm in ("Crow_Stone0", "Crow_Launch", "Crow_Lych", "Crow_Stone1"):                                                                      # 9.. crow close-ups
        if PRE + nm in byname:
            p, y = byname[PRE + nm]
            q = 0.7 if nm != "Crow_Lych" else 1.1
            TEST_VIEWS.append(((p[0] + q * math.cos(y + 0.9), p[1] + q * math.sin(y + 0.9), p[2] + 0.2), (p[0] + 0.08 * math.cos(y), p[1] + 0.08 * math.sin(y), p[2] + 0.16), 45))


def report(col):
    """Triangle count per object group, printed for the log."""
    bpy.context.view_layer.update()
    rows = {}
    for o in col.all_objects:
        if o.type != "MESH":
            continue
        k = o.name[len(PRE):].split("_")[0] if o.name.startswith(PRE) else o.name
        if k == "Head":
            k = "Head_" + (STONES_DETAIL.get(o.name, "?"))
        rows[k] = rows.get(k, 0) + core.tri_count([o])
    for k, v in sorted(rows.items(), key=lambda kv: -kv[1]):
        print(f"TRIGROUP {k}: {v:,}")
    print(f"TRIGROUP total: {sum(rows.values()):,}")


STONES_DETAIL = {}
