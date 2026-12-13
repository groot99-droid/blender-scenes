"""pub2 bar: the L-shaped counter, beer engines, back bar, stillage and everything behind and on the counter.

Method (as hall2): every board, moulding, stave, bottle and pot is its own closed mesh island, collected as numpy
chunks and joined per assembly into a few dozen objects; a bevel modifier softens every arris. Square stock and
mouldings are extruded sections with real mitres, turned work and vessels are lathed with wall thickness, pipes, rails
and handles are swept sections. Point attributes carry per-piece tone (p2tone), wear / polish / wetness (p2wear), a
"public front" flag (p2zone) and a per-piece colour (p2col) into a small set of procedural materials.

Contract: build(col, spec), TEST_VIEWS, LIGHTS. Deterministic; touches nothing it did not make.
"""
import math
import os
import random
from pathlib import Path

import bmesh
import bpy
import numpy as np

PI = math.pi
TAU = 2 * PI
PRE = "PUB2_Bar_"
MP = "MAT_p2_bar_"
DP = "p2_bar_"
ART = Path(__file__).resolve().parent.parent / "art"
X, Y, Z = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
SINK = 0.005

# positions shared by the build, the lights and the test views
GAS_ARMS = [(-2.474, 2.325), (-0.378, 2.325)]            # (y, z) of the two small gas arms on back-bar columns; burner 0.33 off the column
GAS_X = 5.26

TEST_NO_LIGHTS = False      # test only: lets the harness hang its stand-in gasoliers. False for delivery.
LIGHTS = [] if (os.environ.get("PUB2_BAR_NOLIGHTS") or TEST_NO_LIGHTS) else [
    ("Gas_backbar_%d" % i, (GAS_X - 0.03, y, z + 0.02), 38.0, (1.0, 0.72, 0.4), 0.04) for i, (y, z) in enumerate(GAS_ARMS)]

TEST_VIEWS = [
    ((-0.4, -1.6, 1.55), (5.4, -1.0, 1.5), 24),            # 0 the Bar camera
    ((4.6, -3.6, 1.65), (-3.0, 1.5, 1.1), 18),             # 1 the BehindBar camera
    ((-4.7, -4.6, 1.65), (3.2, 0.6, 1.3), 18),             # 2 the Door camera
    ((3.68, -3.42, 1.72), (3.0, -2.9, 1.5), 24),          # 3 a beer engine from the staff side, 0.7 m
    ((1.95, -2.75, 0.72), (2.62, -1.95, 0.42), 24),        # 4 counter front, plinth and foot rail, 0.8 m
    ((5.02, -1.75, 2.12), (5.78, -1.42, 2.1), 30),         # 5 a shelf of bottles, 0.6 m
    ((4.2, -2.75, 0.95), (3.0, -1.95, 0.6), 20),           # 6 under the counter from the staff side
    ((4.05, 3.9, 1.0), (4.42, 4.68, 0.98), 26),            # 7 a cask head and tap, 0.7 m
    ((4.1, -2.05, 2.55), (5.55, -1.95, 3.14), 30),         # 8 back-bar cornice and lettering
    ((4.72, -1.35, 1.5), (5.62, -0.85, 1.22), 24),         # 9 back-bar base: spirit barrels, till, doors
    ((2.15, 0.75, 1.62), (2.98, 0.05, 1.12), 24),          # 10 counter top dressing from the public side
    ((2.0, 2.45, 0.9), (2.72, 1.52, 0.75), 24),            # 11 the canted corner, console and rail sweep
    ((0.9, -1.3, 1.5), (3.0, -1.2, 1.12), 40),             # 12 spills on the counter from the public side, low angle (the Bar camera's view of them)
    ((5.2, -1.8, 2.1), (5.9, -1.5, 2.06), 30),            # 13 the middle shelf from 0.5 m: labels and closures
    ((5.2, -2.9, 2.6), (5.9, -2.6, 2.56), 30),            # 14 the top shelf from 0.5 m
    ((4.95, -0.9, 1.3), (5.72, -0.9, 1.17), 30),            # 15 the spirit jars, the base top and the first shelf, 0.5 m
    ((3.9, -2.3, 0.85), (3.0, -1.95, 0.5), 28),            # 16 the sink bearers, brackets and bucket from the staff side, 0.8 m
    ((4.05, -2.45, 1.0), (3.15, -2.0, 0.78), 34),          # 17 the sink rim and its folded lead edge
    ((3.72, -3.5, 0.8), (3.72, -2.93, 0.05), 28),          # 18 the junction of two duckboards
    ((4.4, 3.95, 1.3), (4.4, 4.69, 1.1), 28),             # 19 a cask head: brand and chalk, 0.7 m
    ((3.55, 3.95, 1.3), (3.55, 4.69, 1.1), 28),            # 20 the first cask head, stencilled
    ((5.25, 3.95, 1.3), (5.25, 4.69, 1.1), 28),            # 21 the third cask head
]



TOP_BOARDS = []     # (x0, x1, y0, y1, z of the top face) of every counter-top board, so that spilt beer can lie on the board it is on


def top_z(x, y, default=1.1196):
    for x0, x1, y0, y1, z in reversed(TOP_BOARDS):
        if x0 <= x <= x1 and y0 <= y <= y1:
            return z
    return default


# ====================================================================================================== geometry collector
class Asm:
    """Collects separate closed pieces as numpy chunks and turns them into one object."""

    def __init__(self, seed, mats):
        self.mats = list(mats) if isinstance(mats, (list, tuple)) else [mats]
        self.v, self.lv, self.ps, self.uv, self.tone, self.wear, self.zone, self.colr, self.mi = [], [], [], [], [], [], [], [], []
        self.n = 0
        self.rng = np.random.default_rng(seed)

    def add(self, verts, loops, sizes, uvs, mat=0, tone=None, wear=0.0, zone=0.0, col=(1.0, 1.0, 1.0), uvjit=True):
        verts = np.asarray(verts, np.float64).reshape(-1, 3)
        n = len(verts)
        sizes = np.asarray(sizes, np.int64).ravel()
        self.v.append(verts)
        self.lv.append(np.asarray(loops, np.int64).ravel() + self.n)
        self.ps.append(sizes)
        uvs = np.asarray(uvs, np.float64).reshape(-1, 2)
        self.uv.append(uvs + self.rng.random(2) * (6.0, 3.0) if uvjit else uvs)
        self.tone.append(np.full(n, self.rng.random() if tone is None else tone))
        if callable(wear):
            wear = wear(verts)
        self.wear.append(np.broadcast_to(np.asarray(wear, np.float64), (n,)).copy())
        self.zone.append(np.full(n, float(zone)))
        c = np.asarray(col, np.float64)
        self.colr.append(np.broadcast_to(c, (n, 3)).copy())
        self.mi.append(np.full(len(sizes), mat, np.int32))
        self.n += n

    def tube(self, rings, caps=True, loop=False, **kw):
        """A stack of rings (k, n, 3), closed round each ring; grain (u) runs along the stack."""
        rings = np.asarray(rings, np.float64)
        k, n, _ = rings.shape
        d = np.linalg.norm(np.diff(rings, axis=0), axis=2)
        U = np.vstack([np.zeros((1, n)), np.cumsum(d, 0)])
        U = np.broadcast_to(U.mean(1, keepdims=True), U.shape)
        e = np.linalg.norm(np.roll(rings, -1, axis=1) - rings, axis=2)
        V = np.hstack([np.zeros((k, 1)), np.cumsum(e, 1)])
        V = np.broadcast_to(V.mean(0), V.shape)
        UV = np.stack([np.hstack([U, U[:, :1]]), V], -1)
        idx = np.arange(k * n).reshape(k, n)
        nxt = np.roll(idx, -1, axis=1)
        quads = [np.stack([idx[:-1], nxt[:-1], nxt[1:], idx[1:]], -1).reshape(-1)]
        quv = [np.stack([UV[:-1, :-1], UV[:-1, 1:], UV[1:, 1:], UV[1:, :-1]], 2).reshape(-1, 2)]
        nq = (k - 1) * n
        if loop:
            quads.append(np.stack([idx[-1], nxt[-1], nxt[0], idx[0]], -1).reshape(-1))
            ue = UV[-1].copy()
            ue[:, 0] += np.linalg.norm(rings[0] - rings[-1], axis=1).mean()
            quv.append(np.stack([UV[-1, :-1], UV[-1, 1:], ue[1:], ue[:-1]], 1).reshape(-1, 2))
            nq += n
        loops, sizes, uvs = quads, [np.full(nq, 4)], quv
        if caps and not loop:
            for ring, ids in ((rings[0], idx[0][::-1]), (rings[-1], idx[-1])):
                c = ring.mean(0)
                e1 = ring[0] - c
                e1 /= max(np.linalg.norm(e1), 1e-9)
                nrm = np.cross(ring[1] - ring[0], ring[2] - ring[1])
                if np.linalg.norm(nrm) < 1e-14:
                    nrm = np.cross(ring[1] - c, ring[2] - c)
                nrm /= max(np.linalg.norm(nrm), 1e-14)
                e2 = np.cross(nrm, e1)
                puv = np.stack([(ring - c) @ e2 * 0.2, (ring - c) @ e1], -1)
                loops.append(ids)
                sizes.append([n])
                uvs.append(puv[ids % n])
        self.add(rings.reshape(-1, 3), np.concatenate(loops), np.concatenate([np.ravel(s) for s in sizes]), np.concatenate(uvs), **kw)

    def grid(self, P, uv=None, **kw):
        """An open surface (nu, nv, 3); for cloth and paper (the object gets a solidify modifier)."""
        P = np.asarray(P, np.float64)
        nu, nv, _ = P.shape
        if uv is None:
            dj = np.linalg.norm(np.diff(P, axis=1), axis=2)
            di = np.linalg.norm(np.diff(P, axis=0), axis=2)
            uv = np.stack([np.hstack([np.zeros((nu, 1)), np.cumsum(dj, 1)]), np.vstack([np.zeros((1, nv)), np.cumsum(di, 0)])], -1)
        else:
            kw.setdefault("uvjit", False)
        idx = np.arange(nu * nv).reshape(nu, nv)
        a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
        quads = np.stack([a, b, c, d], -1).reshape(-1)
        quv = np.stack([uv[:-1, :-1], uv[1:, :-1], uv[1:, 1:], uv[:-1, 1:]], 2).reshape(-1, 2)
        self.add(P.reshape(-1, 3), quads, np.full((nu - 1) * (nv - 1), 4), quv, **kw)

    def obj(self, name, col, bevel=0.0015, seg=2, solid=0.0, recalc=True):
        if not self.v:
            return None
        v = np.concatenate(self.v)
        lv = np.concatenate(self.lv)
        ps = np.concatenate(self.ps)
        me = bpy.data.meshes.new(DP + name)
        me.vertices.add(len(v))
        me.vertices.foreach_set("co", v.ravel())
        me.loops.add(len(lv))
        me.loops.foreach_set("vertex_index", lv.astype(np.int32))
        me.polygons.add(len(ps))
        starts = np.concatenate([[0], np.cumsum(ps)[:-1]]).astype(np.int32)
        me.polygons.foreach_set("loop_start", starts)
        me.polygons.foreach_set("loop_total", ps.astype(np.int32))
        me.update(calc_edges=True)
        uvl = me.uv_layers.new(name="p2uv")
        uvl.uv.foreach_set("vector", np.concatenate(self.uv).ravel())
        for nm, arr in (("p2tone", self.tone), ("p2wear", self.wear), ("p2zone", self.zone)):
            at = me.attributes.new(nm, "FLOAT", "POINT")
            at.data.foreach_set("value", np.concatenate(arr))
        c = np.concatenate(self.colr)
        at = me.attributes.new("p2col", "FLOAT_COLOR", "POINT")
        at.data.foreach_set("color", np.column_stack([c, np.ones(len(c))]).ravel())
        me.polygons.foreach_set("material_index", np.concatenate(self.mi))
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        if recalc:                                                        # after the UVs are on the mesh, so that a face turned over keeps its own UVs
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            bm.to_mesh(me)
            bm.free()
        for m in self.mats:
            me.materials.append(m)
        ob = bpy.data.objects.new(PRE + name, me)
        col.objects.link(ob)
        if solid:
            s = ob.modifiers.new("Thick", "SOLIDIFY")
            s.thickness, s.offset = solid, 0.0
        if bevel:
            b = ob.modifiers.new("Arris", "BEVEL")
            b.width, b.segments, b.limit_method, b.angle_limit = bevel, seg, "ANGLE", math.radians(32)
            b.use_clamp_overlap = False
            b.miter_outer = "MITER_ARC"
        w = ob.modifiers.new("Normals", "WEIGHTED_NORMAL")
        w.keep_sharp, w.weight = False, 60
        return ob


def frame(o, A, B, G):
    M = np.array([A, B, G], np.float64)
    o = np.asarray(o, np.float64)
    return lambda p: np.asarray(p, np.float64) @ M + o


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c, s, 0.0]), np.array([-s, c, 0.0])


def upright(p, rot=0.0, tilt=(0.0, 0.0), flip=False):
    """Frame standing at p: local (a, b, g) with g up (or down when flipped), turned by rot about the vertical."""
    A, B = rotz(rot)
    G = Z + tilt[0] * A + tilt[1] * B
    G = G / np.linalg.norm(G)
    if flip:
        return frame(p, A, -B, -G)
    return frame(p, A, B, G)


def box(asm, fr, a0, a1, b0, b1, g0, g1, cuts=0, **kw):
    r = np.array([(a0, b0), (a1, b0), (a1, b1), (a0, b1)])
    gs = np.linspace(g0, g1, cuts + 2)
    asm.tube(fr(np.array([np.column_stack([r, np.full(4, g)]) for g in gs])), **kw)


def mould(asm, fr, sec, g0, g1, m0=0.0, m1=0.0, cuts=0, **kw):
    """A moulding: section (a, b) extruded along g with mitred ends (the end planes lean by m per unit of a)."""
    sec = np.asarray(sec, np.float64)
    a = sec[:, 0] - sec[:, 0].min()
    rings = [np.column_stack([sec, (g0 - m0 * a) * (1 - t) + (g1 + m1 * a) * t]) for t in np.linspace(0, 1, cuts + 2)]
    asm.tube(fr(np.array(rings)), **kw)


def slab(asm, fr, poly, g0, g1, grain=(1.0, 0.0), **kw):
    """A board cut to an outline poly (a, b), thickness along g; grain is a 2D direction in the outline plane."""
    poly = np.asarray(poly, np.float64)
    n = len(poly)
    gr = np.asarray(grain, np.float64)
    gr = gr / np.linalg.norm(gr)
    u, v = poly @ gr, poly @ np.array([-gr[1], gr[0]])
    verts = fr(np.vstack([np.column_stack([poly, np.full(n, g1)]), np.column_stack([poly, np.full(n, g0)])]))
    i0 = np.arange(n)
    i1 = np.roll(i0, -1)
    loops = [i0, (i0 + n)[::-1], np.stack([i0, i1, i1 + n, i0 + n], -1).ravel()]
    cap = np.column_stack([u, v])
    th = abs(g1 - g0)
    side = np.stack([np.column_stack([u[i0], v[i0]]), np.column_stack([u[i1], v[i1]]),
                     np.column_stack([u[i1], v[i1] + th]), np.column_stack([u[i0], v[i0] + th])], 1).reshape(-1, 2)
    asm.add(verts, np.concatenate(loops), np.concatenate([[n, n], np.full(n, 4)]), np.vstack([cap, cap[::-1], side]), **kw)


def lathe(asm, fr, prof, seg=20, rot=0.0, mod=None, loop=False, **kw):
    prof = np.asarray(prof, np.float64)
    th = rot + np.arange(seg) * TAU / seg
    r = prof[:, 0][:, None] * np.ones((1, seg))
    if mod is not None:
        r = r * mod(th[None, :] - rot, prof[:, 1][:, None])
    rings = np.stack([r * np.cos(th), r * np.sin(th), prof[:, 1][:, None] * np.ones((1, seg))], -1)
    asm.tube(fr(rings), loop=loop, **kw)


def shell(asm, fr, outer, wall, bottom, seg=20, **kw):
    """A lathed vessel with real wall thickness: outer profile from the bottom centre up to the lip, hollow above `bottom`."""
    outer = [(max(r, 0.0005), z) for r, z in outer]
    inner = [(max(r - wall, 0.0005), z) for r, z in reversed(outer) if z > bottom + 1e-6]
    prof = outer + inner + [(inner[-1][0], bottom), (0.0005, bottom)]
    lathe(asm, fr, prof, seg=seg, loop=True, **kw)


def circ(r, n=10, ry=None):
    t = np.arange(n) * TAU / n
    return np.column_stack([r * np.cos(t), (r if ry is None else ry) * np.sin(t)])


def chaikin(pts, it=2):
    pts = np.asarray(pts, np.float64)
    for _ in range(it):
        q = 0.75 * pts[:-1] + 0.25 * pts[1:]
        r = 0.25 * pts[:-1] + 0.75 * pts[1:]
        mid = np.empty((2 * len(q), pts.shape[1]))
        mid[0::2], mid[1::2] = q, r
        pts = np.vstack([pts[:1], mid, pts[-1:]])
    return pts


def sweep(asm, path, sec, up=None, scale=None, closed=False, caps=True, **kw):
    path = np.asarray(path, np.float64)
    sec = np.asarray(sec, np.float64)
    m = len(path)
    rings, u = [], None
    for i in range(m):
        if closed:
            t = path[(i + 1) % m] - path[i - 1]
        else:
            t = path[min(i + 1, m - 1)] - path[max(i - 1, 0)]
        t = t / max(np.linalg.norm(t), 1e-12)
        if u is None:
            u = np.asarray(up, np.float64) if up is not None else (Z if abs(t[2]) < 0.9 else X)
        u = u - t * (u @ t)
        if np.linalg.norm(u) < 1e-6:
            u = np.cross(t, X if abs(t[0]) < 0.9 else Y)
        u = u / np.linalg.norm(u)
        v = np.cross(t, u)
        s = 1.0 if scale is None else scale[i]
        rings.append(path[i] + s * (sec[:, :1] * u + sec[:, 1:] * v))
    asm.tube(np.array(rings), loop=closed, caps=caps and not closed, **kw)


def smooth(x, e0, e1):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def dents(rng, n, z0, z1, depth=0.003, sig=0.5, sz=0.02):
    ds = [(rng.uniform(0, TAU), rng.uniform(z0, z1), depth * rng.uniform(0.4, 1.3), sig * rng.uniform(0.6, 1.4), sz * rng.uniform(0.6, 1.5)) for _ in range(n)]

    def mod(th, z):
        m = np.ones(np.broadcast(th, z).shape)
        for a, zc, dp, sa, szz in ds:
            da = np.abs((th - a + PI) % TAU - PI)
            m = m - (dp / 0.04) * np.exp(-(da / sa) ** 2 - ((z - zc) / szz) ** 2)
        return m
    return mod


class Run:
    """A straight run of joinery: s along S from o, d out along N, z up."""

    def __init__(self, o, S, N):
        self.o, self.S, self.N = np.asarray(o, np.float64), np.asarray(S, np.float64), np.asarray(N, np.float64)
        self.fs = frame(self.o, self.N, Z, self.S)      # local (d, z, s): members lying along the run
        self.fz = frame(self.o, self.S, self.N, Z)      # local (s, d, z): upright members
        self.fd = frame(self.o, self.S, Z, self.N)      # local (s, z, d): members running front to back

    def at(self, s=0.0, d=0.0, z=0.0):
        return self.o + s * self.S + d * self.N + z * Z


# ====================================================================================================== label, jar and cask-head art (PC only)
# The _Art / tex_make code is pure Python + numpy + PIL (no bpy): it draws every label, jar name and cask-head brand once into tex/bar/ on the PC
# (python -c "import bar; bar.tex_make()" with bpy stubbed). build() only loads the finished files, so it stays deterministic on the box.
TEX = Path(__file__).resolve().parent / "tex" / "bar"
_WF = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
_FONTS = {"bodb": "BOD_B.TTF", "bodk": "BOD_BLAR.TTF", "bodcb": "BOD_CB.TTF", "bod": "BOD_R.TTF", "bodi": "BOD_I.TTF", "cast": "CASTELAR.TTF", "old": "OLDENGL.TTF",
          "engr": "ENGR.TTF", "cop": "COPRGTB.TTF", "goudb": "GOUDOSB.TTF", "bask": "BASKVILL.TTF", "perb": "PERB____.TTF", "rockeb": "ROCKEB.TTF",
          "roccb": "ROCCB___.TTF", "play": "PLAYBILL.TTF", "latw": "LATINWD.TTF", "elep": "ELEPHNT.TTF", "sten": "STENCIL.TTF", "garb": "GARABD.TTF",
          "gari": "GARAIT.TTF", "cent": "CENTAUR.TTF", "georb": "georgiab.ttf", "script": "MTCORSVA.TTF", "script2": "FRSCRIPT.TTF", "edw": "ITCEDSCR.TTF",
          "kun": "KUNSTLER.TTF", "pris": "PRISTINA.TTF", "brit": "BRITANIC.TTF"}
INK = {"blk": (0.06, 0.045, 0.04), "red": (0.52, 0.07, 0.05), "navy": (0.07, 0.11, 0.27), "grn": (0.08, 0.25, 0.12), "brn": (0.24, 0.11, 0.045), "gold": (0.66, 0.46, 0.1),
       "plum": (0.28, 0.07, 0.16)}
PAPER = {"cream": (0.86, 0.79, 0.62), "buff": (0.8, 0.7, 0.5), "salmon": (0.84, 0.6, 0.47), "blue": (0.6, 0.69, 0.76), "green": (0.6, 0.71, 0.56), "white": (0.84, 0.82, 0.75),
         "yellow": (0.88, 0.78, 0.42), "rose": (0.82, 0.58, 0.58)}


def _tfont(key, px):
    from PIL import ImageFont
    return ImageFont.truetype(str(_WF / _FONTS[key]), max(int(px), 4))


def _field(h, w, gh, gw, seed, octs=3):
    from PIL import Image
    rng = np.random.default_rng(seed)
    out, amp, tot = np.zeros((h, w), np.float32), 1.0, 0.0
    for o in range(octs):
        g = rng.random((gh * 2 ** o + 2, gw * 2 ** o + 2)).astype(np.float32)
        out += np.asarray(Image.fromarray(g, "F").resize((w, h), Image.BICUBIC), np.float32) * amp
        tot += amp
        amp *= 0.5
    return out / tot


def _ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class _Art:
    """Draws ink layers (name -> L image, supersampled) in output-pixel coordinates."""

    def __init__(self, w, h, seed, ss=2):
        self.w, self.h, self.ss = w, h, ss
        self.R = random.Random(seed)
        self.L = {}

    def ink(self, name):
        from PIL import Image, ImageDraw
        if name not in self.L:
            im = Image.new("L", (self.w * self.ss, self.h * self.ss), 0)
            self.L[name] = (im, ImageDraw.Draw(im))
        return self.L[name][1]

    def P(self, pts):
        return [(x * self.ss, y * self.ss) for x, y in pts]

    def line(self, ink, pts, wd=1.5, fill=255):
        self.ink(ink).line(self.P(pts), fill=fill, width=max(1, int(round(wd * self.ss))), joint="curve")

    def poly(self, ink, pts, fill=255):
        self.ink(ink).polygon(self.P(pts), fill=fill)

    def rect(self, ink, box, wd=1.5, fill=False, r=0):
        x0, y0, x1, y1 = [v * self.ss for v in box]
        d = self.ink(ink)
        if r:
            d.rounded_rectangle([x0, y0, x1, y1], radius=r * self.ss, outline=255, width=max(1, int(wd * self.ss)), fill=255 if fill else None)
        else:
            d.rectangle([x0, y0, x1, y1], outline=255, width=max(1, int(wd * self.ss)), fill=255 if fill else None)

    def ell(self, ink, box, wd=1.5, fill=False):
        x0, y0, x1, y1 = [v * self.ss for v in box]
        self.ink(ink).ellipse([x0, y0, x1, y1], outline=255, width=max(1, int(wd * self.ss)), fill=255 if fill else None)

    def _fit(self, s, key, maxw, maxh, track):
        lo, hi = 6, 900
        while hi - lo > 1:
            mid = (lo + hi) // 2
            f = _tfont(key, mid)
            bb = f.getbbox(s, anchor="ls")
            w = f.getlength(s) + track * mid * (len(s) - 1)
            if w <= maxw * self.ss and (bb[3] - bb[1]) <= maxh * self.ss:
                lo = mid
            else:
                hi = mid
        return lo

    def text(self, ink, s, key, cx, cy, maxw, maxh, track=0.0, fill=255, shade=None, jit=0.0):
        """Centred line of text no wider than maxw and no taller than maxh; shade=(ink, dx, dy) lays a block shadow behind it."""
        ss = self.ss
        size = self._fit(s, key, maxw, maxh, track)
        f = _tfont(key, size)
        bb = f.getbbox(s, anchor="ls")
        base = cy * ss - (bb[1] + bb[3]) / 2
        tot = f.getlength(s) + track * size * (len(s) - 1)
        x0 = cx * ss - tot / 2
        for lay, dx, dy, fl in ([(shade[0], shade[1] * ss, shade[2] * ss, 255)] if shade else []) + [(ink, 0, 0, fill)]:
            d = self.ink(lay)
            if track == 0.0 and jit == 0.0:
                d.text((cx * ss + dx, base + dy), s, font=f, fill=fl, anchor="ms")
            else:
                x = x0
                for ch in s:
                    d.text((x + dx, base + dy + (self.R.uniform(-jit, jit) * size if jit else 0.0)), ch, font=f, fill=fl, anchor="ls")
                    x += f.getlength(ch) + track * size

    def arc(self, ink, s, key, cx, cy, R, size, track=0.06, bottom=False):
        from PIL import Image, ImageDraw
        ss = self.ss
        f = _tfont(key, size * ss)
        ws = [f.getlength(c) + track * size * ss for c in s]
        x = -sum(ws) / 2
        self.ink(ink)
        im = self.L[ink][0]
        for c, w in zip(s, ws):
            a = (x + w / 2) / (R * ss)
            x += w
            tile = Image.new("L", (int(size * ss * 2.6),) * 2, 0)
            ImageDraw.Draw(tile).text((tile.width / 2, tile.height / 2), c, font=f, fill=255, anchor="mm")
            rot = tile.rotate(math.degrees(a) if bottom else -math.degrees(a), resample=Image.BICUBIC)
            px = cx * ss + R * ss * math.sin(a)
            py = cy * ss + (R * ss * math.cos(a) if bottom else -R * ss * math.cos(a))
            im.paste(255, (int(px - rot.width / 2), int(py - rot.height / 2)), rot)

    def hatch(self, ink, pts, ang=-35.0, step=4.0, wd=1.1):
        """Engraver's parallel lines clipped to a polygon."""
        from PIL import Image, ImageDraw, ImageChops
        ss = self.ss
        m = Image.new("L", (self.w * ss, self.h * ss), 0)
        ImageDraw.Draw(m).polygon(self.P(pts), fill=255)
        ln = Image.new("L", (self.w * ss, self.h * ss), 0)
        ld = ImageDraw.Draw(ln)
        cx, cy = np.mean([p[0] for p in pts]) * ss, np.mean([p[1] for p in pts]) * ss
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        big = max(self.w, self.h) * ss
        for k in range(-int(big / (step * ss)), int(big / (step * ss))):
            o = k * step * ss
            ld.line([(cx - c * big - s * o, cy - s * big + c * o), (cx + c * big - s * o, cy + s * big + c * o)], fill=255, width=max(1, int(wd * ss)))
        self.ink(ink)
        self.L[ink][0].paste(255, (0, 0), ImageChops.multiply(m, ln))

    def rule(self, ink, y, x0, x1, wd=1.6, gap=5.0, orn=True):
        self.line(ink, [(x0, y - gap / 2), (x1, y - gap / 2)], wd)
        self.line(ink, [(x0, y + gap / 2), (x1, y + gap / 2)], wd * 0.55)
        if orn:
            cx = (x0 + x1) / 2
            self.poly(ink, [(cx - 14, y), (cx, y - 8), (cx + 14, y), (cx, y + 8)])
            for dx in (-34, 34):
                self.ell(ink, (cx + dx - 4, y - 4, cx + dx + 4, y + 4), 1, True)

    def star(self, ink, cx, cy, r, n=5):
        pts = []
        for k in range(2 * n):
            rr = r if k % 2 == 0 else r * 0.4
            a = -math.pi / 2 + k * math.pi / n
            pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
        self.poly(ink, pts)

    def crown(self, ink, cx, cy, s):
        pts = [(-1.0, 0.55), (-1.1, -0.3), (-0.55, 0.05), (-0.35, -0.55), (0.0, -0.05), (0.35, -0.55), (0.55, 0.05), (1.1, -0.3), (1.0, 0.55)]
        self.poly(ink, [(cx + x * s, cy + y * s * 0.9) for x, y in pts])
        for x, y in ((-1.1, -0.3), (-0.35, -0.55), (0.35, -0.55), (1.1, -0.3), (0.0, -0.78)):
            self.ell(ink, (cx + x * s - s * 0.12, cy + y * s * 0.9 - s * 0.12, cx + x * s + s * 0.12, cy + y * s * 0.9 + s * 0.12), 1, True)
        self.rect(ink, (cx - s * 1.0, cy + s * 0.52, cx + s * 1.0, cy + s * 0.8), 1, True)
        self.line(ink, [(cx - s * 1.0, cy + s * 0.64), (cx + s * 1.0, cy + s * 0.64)], 1.2, 0)

    def anchor(self, ink, cx, cy, s):
        self.ell(ink, (cx - s * 0.16, cy - s * 1.0, cx + s * 0.16, cy - s * 0.68), s * 0.06)
        self.line(ink, [(cx, cy - s * 0.68), (cx, cy + s * 0.95)], s * 0.1)
        self.line(ink, [(cx - s * 0.42, cy - s * 0.45), (cx + s * 0.42, cy - s * 0.45)], s * 0.09)
        pts = [(cx + s * 0.85 * math.sin(a), cy + s * 0.95 - s * 0.7 * math.cos(a)) for a in np.linspace(-1.35, 1.35, 24)]
        self.line(ink, pts, s * 0.1)
        for sg in (-1, 1):
            tx, ty = cx + sg * s * 0.85 * math.sin(1.35), cy + s * 0.95 - s * 0.7 * math.cos(1.35)
            self.poly(ink, [(tx - sg * s * 0.18, ty - s * 0.05), (tx + sg * s * 0.08, ty - s * 0.38), (tx + sg * s * 0.16, ty + s * 0.0), (tx - sg * s * 0.02, ty + s * 0.1)])
        rope = [(cx + s * 0.28 * math.sin(k * 0.55), cy - s * 0.95 + k * s * 0.06) for k in range(30)]
        self.line(ink, rope, 2.2)

    def grapes(self, ink, cx, cy, s):
        r = s * 0.2
        for row, n in enumerate((4, 3, 3, 2, 1)):
            for j in range(n):
                x = cx + (j - (n - 1) / 2) * r * 1.9 + (0.4 * r if row % 2 else 0)
                y = cy - s * 0.3 + row * r * 1.55
                self.ell(ink, (x - r, y - r, x + r, y + r), 1.4, True)
                self.line(ink, [(x - r * 0.5, y - r * 0.2), (x - r * 0.3, y - r * 0.55)], 1.0, 0)
        self.line(ink, [(cx, cy - s * 0.35), (cx + s * 0.12, cy - s * 0.65), (cx + s * 0.32, cy - s * 0.78)], 3)
        lf = [(cx - s * 0.6, cy - s * 0.55), (cx - s * 0.3, cy - s * 0.85), (cx - s * 0.05, cy - s * 0.6), (cx - s * 0.12, cy - s * 0.42), (cx - s * 0.3, cy - s * 0.38), (cx - s * 0.5, cy - s * 0.3)]
        self.poly(ink, lf)

    def sun(self, ink, cx, cy, s):
        for k in range(24):
            a = k * math.pi / 12
            w = 0.07 if k % 2 == 0 else 0.05
            L = s if k % 2 == 0 else s * 0.72
            self.poly(ink, [(cx + s * 0.38 * math.cos(a - w), cy + s * 0.38 * math.sin(a - w)), (cx + L * math.cos(a), cy + L * math.sin(a)), (cx + s * 0.38 * math.cos(a + w), cy + s * 0.38 * math.sin(a + w))])
        self.ell(ink, (cx - s * 0.36, cy - s * 0.36, cx + s * 0.36, cy + s * 0.36), 3)
        self.ell(ink, (cx - s * 0.26, cy - s * 0.26, cx + s * 0.26, cy + s * 0.26), 1.4)

    def thistle(self, ink, cx, cy, s):
        self.line(ink, [(cx, cy + s), (cx, cy + s * 0.1)], 4)
        for sg in (-1, 1):
            self.poly(ink, [(cx, cy + s * 0.75), (cx + sg * s * 0.7, cy + s * 0.35), (cx + sg * s * 0.55, cy + s * 0.2), (cx, cy + s * 0.55)])
        self.poly(ink, [(cx - s * 0.32, cy + s * 0.15), (cx + s * 0.32, cy + s * 0.15), (cx + s * 0.4, cy - s * 0.1), (cx - s * 0.4, cy - s * 0.1)])
        for k in range(-5, 6):
            self.line(ink, [(cx + k * s * 0.06, cy - s * 0.12), (cx + k * s * 0.12, cy - s * 0.5)], 2.2)

    def barrel(self, ink, cx, cy, s):
        pts = [(cx - s * 0.75, cy - s * 0.55), (cx - s * 0.9, cy), (cx - s * 0.75, cy + s * 0.55), (cx + s * 0.75, cy + s * 0.55), (cx + s * 0.9, cy), (cx + s * 0.75, cy - s * 0.55)]
        self.poly(ink, pts)
        for x in (-0.45, 0.45):
            self.line(ink, [(cx + x * s * 1.5, cy - s * 0.58), (cx + x * s * 1.5, cy + s * 0.58)], 3, 0)

    def emblem(self, ink, kind, cx, cy, s):
        if kind == "star":
            self.star(ink, cx, cy, s)
        else:
            getattr(self, kind)(ink, cx, cy, s)

    def border(self, ink, style, inset, wd=5.0):
        w, h = self.w, self.h
        x0, y0, x1, y1 = inset, inset, w - inset, h - inset
        if style == "dbl":
            self.rect(ink, (x0, y0, x1, y1), wd)
            self.rect(ink, (x0 + 16, y0 + 16, x1 - 16, y1 - 16), wd * 0.4)
            for (px, py) in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
                self.rect(ink, (px - 9, py - 9, px + 9, py + 9), 1, True)
            return (x0 + 34, y0 + 34, x1 - 34, y1 - 34)
        if style == "notch":
            c = 34
            for off, wd2 in ((0, wd), (14, wd * 0.4)):
                a0, b0, a1, b1 = x0 + off, y0 + off, x1 - off, y1 - off
                arc = np.linspace(0, math.pi / 2, 10)
                path = [(a0 + c, b0), (a1 - c, b0)] + [(a1 - c + c * math.sin(t), b0 + c - c * math.cos(t)) for t in arc]
                path += [(a1, b1 - c)] + [(a1 - c + c * math.cos(t), b1 - c + c * math.sin(t)) for t in arc]
                path += [(a0 + c, b1)] + [(a0 + c - c * math.sin(t), b1 - c + c * math.cos(t)) for t in arc]
                path += [(a0, b0 + c)] + [(a0 + c - c * math.cos(t), b0 + c - c * math.sin(t)) for t in arc]
                path.append(path[0])
                self.line(ink, path, wd2)
            return (x0 + 38, y0 + 38, x1 - 38, y1 - 38)
        if style == "guil":
            self.rect(ink, (x0, y0, x1, y1), wd * 0.6)
            self.rect(ink, (x0 + 44, y0 + 44, x1 - 44, y1 - 44), wd * 0.6)
            amp, lam = 10.0, 26.0
            for (ax, ay, bx, by) in ((x0 + 44, y0 + 22, x1 - 44, y0 + 22), (x0 + 44, y1 - 22, x1 - 44, y1 - 22), (x0 + 22, y0 + 44, x0 + 22, y1 - 44), (x1 - 22, y0 + 44, x1 - 22, y1 - 44)):
                n = int(math.hypot(bx - ax, by - ay))
                for ph in (0, math.pi):
                    pts = []
                    for k in range(n):
                        t = k / n
                        o = amp * math.sin(2 * math.pi * k / lam + ph)
                        pts.append((ax + (bx - ax) * t + (o if ax == bx else 0), ay + (by - ay) * t + (o if ay == by else 0)))
                    self.line(ink, pts, 1.3)
            return (x0 + 58, y0 + 58, x1 - 58, y1 - 58)
        if style == "heavy":
            self.rect(ink, (x0, y0, x1, y1), wd * 2.6, r=26)
            self.rect(ink, (x0 + 22, y0 + 22, x1 - 22, y1 - 22), wd * 0.5, r=14)
            return (x0 + 40, y0 + 40, x1 - 40, y1 - 40)
        self.rect(ink, (x0, y0, x1, y1), wd * 0.5)
        self.rect(ink, (x0 + 10, y0 + 10, x1 - 10, y1 - 10), wd * 0.25)
        return (x0 + 26, y0 + 26, x1 - 26, y1 - 26)


def _t_classic(a, D):
    W, H = a.w, a.h
    cx = W / 2
    ib = a.border("k", D.get("border", "dbl"), 46)
    R = 0.42 * W
    size = min(0.062 * H, 0.6 * 2 * R / (0.74 * len(D["maker"])))
    a.arc("k", D["maker"], D.get("mf", "cast"), cx, 0.115 * H + R, R, size, 0.07)
    a.emblem("k", D["emb"], cx, 0.315 * H, 0.075 * H)
    if D.get("ring", True):
        a.ell("k", (cx - 0.1 * H, 0.315 * H - 0.1 * H, cx + 0.1 * H, 0.315 * H + 0.1 * H), 1.6)
    a.rule("k", 0.435 * H, ib[0] + 20, ib[2] - 20)
    n1, n2 = D["name"]
    sh = ("c", 3, 3)
    a.text("k", n1, D.get("nf", "bodk"), cx, 0.53 * H, W * 0.74, 0.10 * H, track=0.02, shade=sh)
    a.text("k", n2, D.get("nf2", D.get("nf", "bodk")), cx, 0.65 * H, W * 0.74, 0.12 * H, track=0.02, shade=sh)
    by = 0.76 * H
    a.poly("c", [(ib[0] + 10, by - 0.034 * H), (ib[2] - 10, by - 0.034 * H), (ib[2] - 34, by), (ib[2] - 10, by + 0.034 * H), (ib[0] + 10, by + 0.034 * H), (ib[0] + 34, by)])
    a.text("c", D["strap"], D.get("sf", "bodcb"), cx, by, W * 0.62, 0.042 * H, track=0.12, fill=0)
    a.rule("k", 0.835 * H, ib[0] + 20, ib[2] - 20, orn=False)
    a.text("k", D["addr"], "gari", cx, 0.875 * H, W * 0.74, 0.038 * H, track=0.01)
    a.text("k", D["foot"], "bodb", cx, 0.925 * H, W * 0.66, 0.03 * H, track=0.14)


def _t_oval(a, D):
    W, H = a.w, a.h
    cx, cy = W / 2, H * 0.5
    a.border("k", "thin", 36)
    rx, ry = W * 0.43, H * 0.45
    a.ell("k", (cx - rx, cy - ry, cx + rx, cy + ry), 7)
    a.ell("k", (cx - rx + 18, cy - ry + 18, cx + rx - 18, cy + ry - 18), 2.2)
    a.ell("k", (cx - rx + 70, cy - ry + 70, cx + rx - 70, cy + ry - 70), 1.4)
    a.arc("k", D["maker"], D.get("mf", "bodb"), cx, cy, ry - 46, min(0.044 * H, 520 / len(D["maker"])), 0.1)
    a.arc("k", D["foot"], "bodb", cx, cy, ry - 52, min(0.034 * H, 560 / len(D["foot"])), 0.12, True)
    a.emblem("k", D["emb"], cx, cy - 0.215 * H, 0.062 * H)
    sh = ("c", 3, 3)
    a.text("k", D["name"][0], D.get("nf", "bodk"), cx, cy - 0.04 * H, W * 0.62, 0.095 * H, track=0.02, shade=sh)
    a.text("k", D["name"][1], D.get("nf2", D.get("nf", "bodk")), cx, cy + 0.075 * H, W * 0.62, 0.095 * H, track=0.02, shade=sh)
    a.rule("k", cy + 0.14 * H, cx - W * 0.28, cx + W * 0.28)
    a.text("k", D["strap"], D.get("sf", "script"), cx, cy + 0.205 * H, W * 0.6, 0.06 * H)
    a.text("k", D["addr"], "gari", cx, cy + 0.285 * H, W * 0.55, 0.034 * H, track=0.02)
    for (px, py) in ((60, 60), (W - 60, 60), (60, H - 60), (W - 60, H - 60)):
        a.star("c", px, py, 20)


def _t_cartouche(a, D):
    W, H = a.w, a.h
    cx = W / 2
    ib = a.border("k", D.get("border", "guil"), 40)
    a.text("k", D["maker"], D.get("mf", "bodb"), cx, 0.15 * H, (ib[2] - ib[0]) * 0.8, 0.05 * H, track=0.14)
    a.rule("k", 0.205 * H, ib[0] + 30, ib[2] - 30)
    a.text("k", D["name"][0], D.get("nf", "engr"), cx, 0.33 * H, W * 0.7, 0.12 * H, track=0.03, shade=("c", 3, 3))
    a.text("k", D["name"][1], D.get("nf2", D.get("nf", "engr")), cx, 0.47 * H, W * 0.7, 0.12 * H, track=0.03, shade=("c", 3, 3))
    a.poly("c", [(ib[0] + 40, 0.555 * H), (ib[2] - 40, 0.555 * H), (ib[2] - 40, 0.625 * H), (ib[0] + 40, 0.625 * H)])
    a.text("c", D["strap"], D.get("sf", "bodcb"), cx, 0.59 * H, W * 0.62, 0.04 * H, track=0.12, fill=0)
    a.emblem("k", D["emb"], cx, 0.735 * H, 0.052 * H)
    a.rule("k", 0.81 * H, ib[0] + 30, ib[2] - 30, orn=False)
    a.text("k", D["addr"], "gari", cx, 0.86 * H, W * 0.7, 0.04 * H, track=0.01)
    a.text("k", D["foot"], "bodb", cx, 0.915 * H, W * 0.6, 0.028 * H, track=0.16)


def _t_hand(a, D):
    W, H = a.w, a.h
    cx = W / 2
    ib = a.border("k", "notch", 44)
    a.text("k", D["maker"], D.get("mf", "bod"), cx, 0.15 * H, W * 0.6, 0.04 * H, track=0.16)
    a.rule("k", 0.2 * H, ib[0] + 40, ib[2] - 40, orn=False)
    a.text("k", D["name"][0], D.get("nf", "script"), cx, 0.38 * H, W * 0.74, 0.17 * H, jit=0.004)
    a.text("k", D["name"][1], D.get("nf2", "script"), cx, 0.54 * H, W * 0.7, 0.14 * H, jit=0.004)
    a.line("k", [(cx - W * 0.3, 0.64 * H), (cx - W * 0.1, 0.65 * H), (cx + W * 0.1, 0.635 * H), (cx + W * 0.3, 0.65 * H)], 2.6)
    a.text("k", D["strap"], D.get("sf", "gari"), cx, 0.72 * H, W * 0.64, 0.05 * H, track=0.03)
    a.text("k", D["addr"], "gari", cx, 0.79 * H, W * 0.64, 0.045 * H)
    a.rule("k", 0.855 * H, ib[0] + 60, ib[2] - 60, orn=False)
    a.text("k", D["foot"], D.get("ff", "edw"), cx, 0.92 * H, W * 0.5, 0.06 * H)


def _t_poster(a, D):
    W, H = a.w, a.h
    cx = W / 2
    ib = a.border("k", "heavy", 34, 5.0)
    a.text("k", D["maker"], "play", cx, 0.145 * H, (ib[2] - ib[0]) * 0.84, 0.07 * H, track=0.06)
    a.rule("k", 0.21 * H, ib[0] + 30, ib[2] - 30, orn=False)
    a.text("k", D["name"][0], D.get("nf", "latw"), cx, 0.3 * H, W * 0.74, 0.085 * H, track=0.04)
    a.text("k", D["name"][1], D.get("nf2", "elep"), cx, 0.485 * H, W * 0.8, 0.22 * H, shade=("c", 5, 5))
    a.poly("c", [(ib[0] + 30, 0.64 * H), (ib[2] - 30, 0.64 * H), (ib[2] - 30, 0.71 * H), (ib[0] + 30, 0.71 * H)])
    a.text("c", D["strap"], "roccb", cx, 0.675 * H, W * 0.74, 0.048 * H, track=0.08, fill=0)
    a.emblem("k", D["emb"], cx, 0.8 * H, 0.052 * H)
    a.text("k", D["addr"], "play", cx, 0.885 * H, W * 0.76, 0.05 * H, track=0.04)
    a.text("k", D["foot"], "bodb", cx, 0.935 * H, W * 0.6, 0.026 * H, track=0.14)


def _t_wide(a, D):
    """Landscape label (stout, ginger beer)."""
    W, H = a.w, a.h
    cx = W / 2
    ib = a.border("k", D.get("border", "heavy"), 30, 5.0)
    a.text("k", D["maker"], D.get("mf", "bodb"), cx, 0.15 * H, W * 0.8, 0.07 * H, track=0.08)
    a.emblem("k", D["emb"], 0.11 * W, 0.45 * H, 0.1 * H)
    a.emblem("k", D["emb"], 0.89 * W, 0.45 * H, 0.1 * H)
    a.text("k", D["name"][0], D.get("nf", "elep"), cx, 0.38 * H, W * 0.62, 0.24 * H, shade=("c", 4, 4))
    a.text("k", D["name"][1], D.get("nf2", "latw"), cx, 0.6 * H, W * 0.64, 0.07 * H, track=0.06)
    a.poly("c", [(ib[0] + 18, 0.7 * H), (ib[2] - 18, 0.7 * H), (ib[2] - 18, 0.78 * H), (ib[0] + 18, 0.78 * H)])
    a.text("c", D["strap"], "roccb", cx, 0.74 * H, W * 0.8, 0.05 * H, track=0.08, fill=0)
    a.text("k", D["addr"], "gari", cx, 0.86 * H, W * 0.8, 0.05 * H)


_TEMPL = {"classic": _t_classic, "oval": _t_oval, "cartouche": _t_cartouche, "hand": _t_hand, "poster": _t_poster, "wide": _t_wide}
# design key -> dict. portrait (1024 x 1280) or landscape (1280 x 960); inks k (main) and c (second colour: shadows and banners)
LABELS = [
    dict(key="gin_tom", t="classic", paper="cream", k="blk", c="red", maker="WARRENDER & PYKE", name=("OLD TOM", "GIN"), strap="TRIPLE DISTILLED", emb="crown",
         addr="Bromley-by-Bow Distillery, London", foot="PROOF 22 UNDER", mf="cast", nf="bodk"),
    dict(key="gin_dry", t="cartouche", paper="white", k="grn", c="blk", maker="SPRATT & HOLLOWAY", name=("LONDON", "DRY GIN"), strap="UNSWEETENED ~ WARRANTED PURE", emb="star",
         addr="The Old Mill Distillery, Southwark", foot="IMPERIAL QUART", nf="engr", border="guil"),
    dict(key="gin_hol", t="hand", paper="blue", k="navy", c="navy", maker="J. VAN DER LINDEN & ZOON", name=("Hollands", "Geneva"), strap="Genuine Schiedam", addr="Imported by Orr & Pelham, Mark Lane",
         foot="No. 14", nf="script", ff="edw"),
    dict(key="rum_jam", t="classic", paper="salmon", k="blk", c="navy", maker="PORTMAN & ELLIS", name=("OLD JAMAICA", "RUM"), strap="NAVY STRENGTH", emb="anchor",
         addr="Imported from Kingston, landed at Wapping Dock", foot="OVER PROOF", mf="bodb", nf="elep", nf2="bodk"),
    dict(key="rum_dem", t="poster", paper="yellow", k="blk", c="red", maker="CARTWRIGHT & DUNN", name=("FINEST", "DEMERARA"), strap="RUM ~ TEN YEARS OLD", emb="anchor",
         addr="WAPPING WALL, LONDON", foot="SOLE IMPORTERS", nf2="elep"),
    dict(key="brandy_cog", t="oval", paper="cream", k="brn", c="gold", maker="MAISON DUVERNAY & FILS", name=("FINE OLD", "COGNAC"), strap="Vintage 1848", emb="grapes",
         addr="Chateau de la Garenne, Charente", foot="BOTTLED AT THE CHATEAU", mf="bodb", nf="cast", nf2="cast"),
    dict(key="brandy_3", t="cartouche", paper="buff", k="plum", c="blk", maker="HOLLIS & FENN", name=("THREE STAR", "BRANDY"), strap="WINE & SPIRIT MERCHANTS", emb="crown",
         addr="Aldgate High Street, London E.", foot="ESTABLISHED 1821", nf="bodb", border="notch"),
    dict(key="whisky_hl", t="classic", paper="cream", k="grn", c="red", maker="MACRAE & STIRLING", name=("OLD HIGHLAND", "WHISKY"), strap="PURE MALT", emb="thistle",
         addr="Distillers, Glasgow & Speyside", foot="TEN YEARS IN WOOD", mf="bodb", nf="bodk", nf2="bodk"),
    dict(key="whisky_irl", t="poster", paper="white", k="navy", c="red", maker="DUNLEARY DISTILLERY CO.", name=("IRISH", "WHISKEY"), strap="POT STILL ~ SEVEN YEARS OLD", emb="star",
         addr="Dun Laoghaire, Dublin", foot="REGISTERED", nf="latw", nf2="elep"),
    dict(key="port_crust", t="hand", paper="buff", k="brn", c="brn", maker="SANDFORD, REA & CO.", name=("Old Crusted", "Port"), strap="Bottled 1874", addr="Oporto & Mincing Lane",
         foot="Shipper's Reserve", nf="script2", nf2="script2", ff="script"),
    dict(key="port_vint", t="classic", paper="yellow", k="plum", c="plum", maker="QUINTA DOS FRADES", name=("VINTAGE", "PORT"), strap="THE GROWTH OF 1863", emb="grapes",
         addr="Shipped by Sandford, Rea & Co., Oporto", foot="WARRANTED PURE", mf="bodb", nf="bodk", ring=False),
    dict(key="sherry_pale", t="oval", paper="cream", k="red", c="blk", maker="AGUIRRE HERMANOS", name=("PALE", "SHERRY"), strap="Jerez de la Frontera", emb="sun",
         addr="Dry & Delicate", foot="IMPORTED DIRECT", mf="bodb", nf="bodk"),
    dict(key="sherry_am", t="cartouche", paper="buff", k="blk", c="grn", maker="CARR & BELLAMY", name=("FINE OLD", "AMONTILLADO"), strap="LAID DOWN IN BOND", emb="crown",
         addr="Mark Lane, London", foot="NO. 4 BIN", nf="bodb", nf2="bodb", border="dbl"),
    dict(key="claret", t="classic", paper="white", k="blk", c="red", maker="BARTON & ROWE", name=("ST. JULIEN", "CLARET"), strap="VINTAGE 1870", emb="grapes",
         addr="Wine Merchants, Bishopsgate Street", foot="CHATEAU BOTTLED", mf="bodb", nf="bodk", nf2="bodk"),
    dict(key="hock", t="hand", paper="green", k="blk", c="blk", maker="J. REINHARDT, COBLENZ", name=("Rudesheimer", "Hock, 1868"), strap="Prime Rhenish", addr="Direct from the Estate",
         foot="Hock", nf="edw", nf2="script2", ff="edw"),
    dict(key="champ", t="oval", paper="cream", k="blk", c="gold", maker="MAISON DELACOUR, REIMS", name=("CARTE D'OR", "CHAMPAGNE"), strap="Sec ~ Grand Vin", emb="crown",
         addr="Extra Quality", foot="SOLE AGENTS: OVEREND & CO., LONDON", mf="bodb", nf="cast", nf2="bodk"),
    dict(key="cordial_rasp", t="cartouche", paper="rose", k="red", c="blk", maker="HODGES & DUNN", name=("RASPBERRY", "CORDIAL"), strap="PREPARED FROM THE FRESH FRUIT", emb="grapes",
         addr="Temperance Drinks, Commercial Road", foot="DILUTE TO TASTE", nf="engr", nf2="engr", border="guil"),
    dict(key="cordial_lime", t="poster", paper="green", k="grn", c="blk", maker="LOVELOCK & CO.", name=("LIME JUICE", "CORDIAL"), strap="THE SAILOR'S FRIEND ~ ANTI-SCORBUTIC", emb="anchor",
         addr="BLACKWALL, LONDON", foot="WARRANTED", nf="latw", nf2="elep"),
    dict(key="bitters_or", t="classic", paper="blue", k="navy", c="red", maker="DR. FENWICK'S", name=("ORANGE", "BITTERS"), strap="AROMATIC STOMACHIC", emb="sun",
         addr="Prepared by T. Fenwick, Chemist, Whitechapel", foot="WINEGLASSFUL BEFORE MEALS", mf="bodb", nf="bodk", nf2="bodk"),
    dict(key="bitters_gen", t="hand", paper="buff", k="blk", c="blk", maker="H. PEPPERCORN, CHEMIST", name=("Gentian", "Bitters"), strap="Tonic & Stomachic", addr="Leman Street, E.",
         foot="Shake the bottle", nf="script", nf2="script", ff="edw"),
    dict(key="stout_pridham", t="wide", paper="white", k="blk", c="red", maker="PRIDHAM & CO., WHITECHAPEL BREWERY", name=("EXTRA STOUT", "BOTTLED BY THE BREWERS"), strap="NOURISHING ~ INVALIDS' STOUT",
         emb="sun", addr="Brick Lane Brewery, E. -- Trade Mark Registered"),
    dict(key="stout_th", t="wide", paper="yellow", k="plum", c="blk", maker="TRUMPER, HASLETT & CO.", name=("IMPERIAL", "STOUT ~ BOTTLED AT THE BREWERY"), strap="BREWERS TO THE TRADE", emb="star",
         addr="Whitechapel Road, London E.", nf="bodk", nf2="bodb", border="dbl"),
    dict(key="gb_cooper", t="wide", paper="salmon", k="blk", c="navy", maker="COOPER & PRATT'S", name=("GINGER BEER", "BREWED FROM THE ROOT"), strap="NON-INTOXICATING ~ REGISTERED", emb="sun",
         addr="Steam Bottling Works, Aldgate", nf="elep", nf2="latw"),
]
STONE = dict(key="gb_print", w=1024, h=900, text=("COOPER & PRATT", "GINGER BEER", "STEAM BOTTLING WORKS", "ALDGATE, E."))
LAB_KEYS = [d["key"] for d in LABELS] + [STONE["key"]]
LAB_TORN = {"gin_hol": 2, "port_crust": 1, "bitters_gen": 3, "rum_jam": 4, "claret": 5, "stout_th": 6}
LAB_AR = {d["key"]: (1280 / 960 if d["t"] == "wide" else 0.8) for d in LABELS}
LAB_AR["gb_print"] = 1024 / 900     # key -> the corner that is lost to a tear


def _finish(a, D, path, seed=0, torn=0, paper=True):
    """Composites the ink layers onto yellowed, stained, scuffed paper (or, for decals, just the worn ink) and saves it."""
    from PIL import Image, ImageFilter
    w, h = a.w, a.h
    R = random.Random(seed + 7)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    f1, f2, f3 = _field(h, w, 3, 3, seed + 1, 4), _field(h, w, 9, 9, seed + 2, 3), _field(h, w, 70, 70, seed + 3, 2)
    fib = _field(h, w, 140, 16, seed + 4, 2)
    pc = np.array(PAPER[D["paper"]], np.float32)
    if paper:
        img = pc * R.uniform(0.93, 1.03) * (0.86 + 0.24 * f1[..., None]) * (0.96 + 0.08 * f3[..., None]) * (0.975 + 0.05 * fib[..., None])
        ring = np.exp(-((f1 - R.uniform(0.4, 0.6)) / 0.016) ** 2) * 0.16 + np.exp(-((f2 - R.uniform(0.4, 0.6)) / 0.022) ** 2) * 0.10
        blot = _ss(R.uniform(0.54, 0.64), 0.84, f2) * 0.36 * _ss(0.2, 0.8, f1)
        img = img * (1 - ring[..., None] * np.array([0.3, 0.46, 0.7], np.float32)) * (1 - blot[..., None] * np.array([0.22, 0.38, 0.62], np.float32))
        dx, dy = np.minimum(xx, w - 1 - xx) / w, np.minimum(yy, h - 1 - yy) / h
        de = np.minimum(dx, dy * h / w)
        img *= (1 - 0.42 * np.exp(-de / 0.045) * (0.5 + f2))[..., None] * np.array([1.0, 0.95, 0.88], np.float32)
        for _ in range(R.randint(40, 110)):                       # foxing
            cx, cy, rr = R.uniform(0, w), R.uniform(0, h), R.uniform(1.5, 8) * w / 1024
            x0, x1, y0, y1 = int(max(cx - 4 * rr, 0)), int(min(cx + 4 * rr, w)), int(max(cy - 4 * rr, 0)), int(min(cy + 4 * rr, h))
            if x1 <= x0 or y1 <= y0:
                continue
            d = np.hypot(xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy) / rr
            al = (np.exp(-d * d * 1.6) * 0.55 + np.exp(-((d - 1.0) / 0.35) ** 2) * 0.16) * R.uniform(0.3, 0.8)
            img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - al[..., None]) + np.array([0.42, 0.22, 0.08], np.float32) * al[..., None]
        for _ in range(R.randint(1, 3)):                          # creases: a dark line with a light lip
            ang, px, py = R.uniform(-0.5, 0.5), R.uniform(0.15, 0.85) * w, R.uniform(0.15, 0.85) * h
            dist = (xx - px) * math.sin(ang + math.pi / 2) - (yy - py) * math.cos(ang + math.pi / 2)
            cr = np.exp(-(dist / 1.4) ** 2) * 0.22 - np.exp(-((dist - 3.0) / 2.2) ** 2) * 0.07
            img *= (1 - cr * _ss(0.2, 0.7, f2))[..., None]
    else:
        img = np.zeros((h, w, 3), np.float32)
    cov = np.zeros((h, w), np.float32)
    for name, (im, _) in sorted(a.L.items(), key=lambda kv: kv[0] == "k"):                # shadows and banners first, the main ink over them
        col = np.array(INK[D[name] if name in D else D["k"]], np.float32)
        m = np.asarray(im.resize((w, h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.55)), np.float32) / 255.0
        if name != "k":                                           # the second colour is printed a hair out of register
            m = np.roll(m, (R.randint(-2, 2), R.randint(-2, 2)), (0, 1))
        dens = np.clip(m * (0.78 + 0.36 * f3) * (0.84 + 0.3 * _field(h, w, 5, 5, seed + 9 + len(name), 3)), 0, 1)
        dens *= 1 - 0.55 * _ss(0.62, 0.8, _field(h, w, 12, 12, seed + 21, 3))       # ink rubbed thin and lost in patches
        c = col * (0.85 + 0.25 * fib[..., None])
        if paper:
            halo = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3.5)), np.float32) / 255.0
            img = img * (1 - 0.16 * halo[..., None])
            img = img * (1 - dens[..., None] * 0.94) + c * dens[..., None] * 0.94
        else:
            img = img * (1 - dens[..., None]) + c * dens[..., None]
        cov = np.maximum(cov, dens)
    alpha = np.ones((h, w), np.float32)
    if paper:
        for _ in range(R.randint(14, 34)):                        # scuffs and scratches lift the surface
            x0, y0, ang, n = R.uniform(0, w), R.uniform(0, h), R.uniform(0, 3.14), R.randint(30, 160)
            xs = x0 + np.cos(ang) * np.arange(n)
            ys = y0 + np.sin(ang) * np.arange(n) + np.sin(np.arange(n) * 0.2) * 2
            ok = (xs >= 1) & (xs < w - 1) & (ys >= 1) & (ys < h - 1)
            xi, yi = xs[ok].astype(int), ys[ok].astype(int)
            amt = R.uniform(0.1, 0.28)
            img[yi, xi] = img[yi, xi] * (1 - amt) + pc * 1.12 * amt
        scuff = _ss(0.64, 0.78, _field(h, w, 24, 24, seed + 31, 3)) * _ss(0.4, 0.7, f1)
        img = img * (1 - 0.22 * scuff[..., None]) + pc * 0.18 * scuff[..., None]
        e = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))         # a ragged edge; a torn label loses a corner
        alpha = _ss(1.0, 4.0, e + (_field(h, w, 40, 40, seed + 41, 3) - 0.5) * 7.0)
        if torn:
            cxn, cyn = (0 if torn in (1, 3) else w), (0 if torn in (1, 2) else h)
            dist = np.hypot(xx - cxn, yy - cyn) / (0.2 * w) + (_field(h, w, 14, 14, seed + 43, 4) - 0.5) * 0.55
            alpha = np.where(dist < 1.0, 0.0, alpha)
            img = np.where(((dist >= 1.0) & (dist < 1.09))[..., None], img * 0.6 + np.array([0.9, 0.85, 0.72], np.float32) * 0.4, img)
    else:
        alpha = np.clip(cov, 0, 1)
    img = np.clip(img, 0, 1)
    TEX.mkdir(parents=True, exist_ok=True)
    if paper and not torn:
        Image.fromarray((img * 255 + 0.5).astype(np.uint8), "RGB").save(path.with_suffix(".jpg"), quality=92)
    else:
        rgba = np.dstack([(img * 255 + 0.5).astype(np.uint8), (np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)])
        Image.fromarray(rgba, "RGBA").save(path.with_suffix(".png"), optimize=True)


def tex_label(D, seed):
    w, h = (1280, 960) if D["t"] == "wide" else (1024, 1280)
    a = _Art(w, h, seed)
    a.ink("k")
    a.ink("c")
    _TEMPL[D["t"]](a, D)
    _finish(a, D, TEX / ("lab_" + D["key"]), seed=seed, torn=LAB_TORN.get(D["key"], 0))


def tex_stone(D, seed):
    """Transfer-printed lettering straight on a stoneware bottle: no paper, just worn ink."""
    w, h = D["w"], D["h"]
    a = _Art(w, h, seed)
    a.ink("k")
    cx = w / 2
    a.rect("k", (40, 40, w - 40, h - 40), 6, r=40)
    a.rect("k", (60, 60, w - 60, h - 60), 2, r=30)
    a.text("k", D["text"][0], "latw", cx, 0.25 * h, w * 0.78, 0.13 * h, track=0.04)
    a.text("k", D["text"][1], "elep", cx, 0.5 * h, w * 0.78, 0.2 * h)
    a.rule("k", 0.7 * h, 120, w - 120, orn=False)
    a.text("k", D["text"][2], "bodb", cx, 0.79 * h, w * 0.7, 0.07 * h, track=0.1)
    a.text("k", D["text"][3], "bodb", cx, 0.88 * h, w * 0.5, 0.06 * h, track=0.1)
    _finish(a, {"k": "navy", "paper": "cream"}, TEX / ("lab_" + D["key"]), seed=seed, paper=False)


JARS = [("gin", "OLD TOM", "No. 1", "blk"), ("rum", "RUM", "No. 2", "navy"), ("brandy", "BRANDY", "No. 3", "blk"), ("whisky", "WHISKY", "No. 4", "navy")]


def tex_jar(key, name, num, ink, seed):
    """The name and number painted on a salt-glaze spirit jar: a ruled cartouche, the name with a gilt shadow, a gilt number."""
    w, h = 1024, 640
    a = _Art(w, h, seed)
    a.ink("k")
    a.ink("g")
    a.rect("k", (30, 30, w - 30, h - 30), 5, r=60)
    a.rect("k", (46, 46, w - 46, h - 46), 2, r=50)
    a.text("k", name, "bodk", w / 2, 0.45 * h, w * 0.8, 0.4 * h, track=0.05, shade=("g", 5, 5))
    a.rule("k", 0.72 * h, 120, w - 120, orn=True)
    a.text("g", num, "bodb", w / 2, 0.85 * h, w * 0.3, 0.08 * h, track=0.1)
    a.text("k", "SPIRITS", "bodb", w / 2, 0.16 * h, w * 0.3, 0.07 * h, track=0.3)
    _finish(a, {"k": ink, "g": "gold", "paper": "cream"}, TEX / ("jar_" + key), seed=seed, paper=False)


def _chalk_glyph(ch, x, cy, hh, R):
    j = lambda: R.uniform(-6, 6)
    if ch == "X":
        return [(x + j(), cy - hh / 2 + j()), (x + hh * 0.42 + j(), cy + hh / 2 + j())], [(x + hh * 0.42 + j(), cy - hh / 2 + j()), (x + j(), cy + hh / 2 + j())]
    if ch == "I":
        return [(x + j(), cy - hh / 2 + j()), (x + j(), cy + hh / 2 + j())],
    if ch == "K":
        return [(x + j(), cy - hh / 2), (x + j(), cy + hh / 2)], [(x + hh * 0.4, cy - hh / 2 + j()), (x + 3, cy + j()), (x + hh * 0.4, cy + hh / 2 + j())]
    if ch == "4":
        return [(x + hh * 0.3 + j(), cy + hh / 2), (x + hh * 0.3 + j(), cy - hh / 2), (x + j(), cy + hh * 0.12), (x + hh * 0.46, cy + hh * 0.12 + j())],
    return [(x + hh * 0.32, cy - hh / 2), (x + hh * 0.32, cy + hh / 2)], [(x + hh * 0.32, cy + hh * 0.05), (x, cy + hh * 0.1), (x, cy + hh * 0.42), (x + hh * 0.3, cy + hh * 0.5)]


def tex_cask(kind, i, lines, seed):
    """A cask-head mark. stencil: painted through a stencil; brand: burnt in with an iron; chalk: a cooper's tally in rough strokes."""
    from PIL import Image, ImageFilter
    w, h = (1024, 768) if kind != "chalk" else (768, 384)
    a = _Art(w, h, seed)
    R = a.R
    a.ink("k")
    if kind == "stencil":
        n = len(lines)
        for k, ln in enumerate(lines):
            a.text("k", ln, "rockeb", w / 2, h * (0.5 + (k - (n - 1) / 2) * 0.3), w * 0.86, h * 0.26, track=0.06)
        for k in range(1, 40):                                # the stencil's ties: little gaps across every letter
            xx0 = R.uniform(0.06, 0.94) * w
            pass
    elif kind == "brand":
        a.ell("k", (40, 40, w - 40, h - 40), 14)
        a.ell("k", (70, 70, w - 70, h - 70), 4)
        a.text("k", lines[0], "rockeb", w / 2, 0.38 * h, w * 0.6, 0.2 * h, track=0.05)
        a.rule("k", 0.52 * h, 200, w - 200, wd=5, gap=14, orn=False)
        a.text("k", lines[1], "rockeb", w / 2, 0.66 * h, w * 0.52, 0.13 * h, track=0.1)
    else:
        x = 60
        for ch in lines[0]:
            if ch == " ":
                x += 90
                continue
            for st in _chalk_glyph(ch, x, h * 0.5, h * 0.62, R):
                a.line("k", st, 15)
            x += h * 0.5 if ch != "I" else 80
    m = np.asarray(a.L["k"][0].resize((w, h), Image.LANCZOS), np.float32) / 255.0
    f3 = _field(h, w, 60, 60, seed + 3, 3)
    if kind == "chalk":                                            # chalk drags: broken grain, soft edge, dusty
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.6)), np.float32) / 255.0
        m = m * _ss(0.25, 0.75, _field(h, w, 150, 30, seed + 5, 3) * 0.7 + f3 * 0.5)
        dust = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(9)), np.float32) / 255.0
        m = np.clip(m + dust * 0.25, 0, 1)
        col = np.array([0.86, 0.85, 0.8], np.float32)
    else:
        m = m * _ss(0.15, 0.7, _field(h, w, 40, 40, seed + 5, 3) * 0.6 + f3 * 0.6)
        col = np.array([0.012, 0.01, 0.009] if kind == "stencil" else [0.03, 0.018, 0.01], np.float32)
    rgba = np.dstack([np.broadcast_to((col * 255 + 0.5).astype(np.uint8), (h, w, 3)), (np.clip(m, 0, 1) * 255 + 0.5).astype(np.uint8)])
    TEX.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save((TEX / ("cask_%s_%d" % (kind, i))).with_suffix(".png"), optimize=True)


CASK_MARKS = [("stencil", ["TRUMPER", "HASLETT", "STOUT"], "XXX"), ("brand", ["T.H.&Co", "MILD ALE"], "IIII  K"), ("stencil", ["TRUMPER", "HASLETT", "PORTER"], "4d")]


def tex_make(only=None):
    """Draws every image the bar uses (about a minute). Run on the PC only."""
    for i, D in enumerate(LABELS):
        if only is None or D["key"] in only:
            tex_label(D, 100 + i * 17)
    if only is None or "gb_print" in only:
        tex_stone(STONE, 777)
    if only is None or "jars" in only:
        for i, (k, n, nu, ink) in enumerate(JARS):
            tex_jar(k, n, nu, ink, 300 + i)
    if only is None or "casks" in only:
        for i, (kind, lines, chalk) in enumerate(CASK_MARKS):
            tex_cask(kind, i, lines, 500 + i)
            tex_cask("chalk", i, [chalk], 600 + i)


# ====================================================================================================== materials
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
        self.geo = self.new("ShaderNodeNewGeometry")
        self.tc = self.new("ShaderNodeTexCoord")
        self.P = self.geo.outputs["Position"]
        self.pt = self.geo.outputs["Pointiness"]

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

    def mapping(self, vec, scale=(1, 1, 1), rot=(0, 0, 0), loc=(0, 0, 0)):
        n = self.new("ShaderNodeMapping")
        n.inputs["Scale"].default_value, n.inputs["Rotation"].default_value, n.inputs["Location"].default_value = scale, rot, loc
        self.link(vec, n.inputs["Vector"])
        return n.outputs[0]

    def noise(self, scale, detail=4.0, rough=0.55, vec=None, dist=0.0):
        n = self.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = scale, detail
        n.inputs["Roughness"].default_value, n.inputs["Distortion"].default_value = rough, dist
        self.link(vec or self.P, n.inputs["Vector"])
        return n.outputs[0]

    def voro(self, scale, vec=None, feature="F1"):
        n = self.new("ShaderNodeTexVoronoi")
        n.feature = feature
        n.inputs["Scale"].default_value = scale
        self.link(vec or self.P, n.inputs["Vector"])
        return n.outputs[0]

    def ramp(self, fac, stops):
        r = self.new("ShaderNodeValToRGB")
        el = r.color_ramp.elements
        for i, (pos, c) in enumerate(stops):
            e = el[i] if i < 2 else el.new(pos)
            e.position = pos
            e.color = (c, c, c, 1) if isinstance(c, (int, float)) else (*c, 1)
        self.put(r.inputs[0], fac)
        return r.outputs[0]

    def math(self, op, a, b=None, clamp=False):
        n = self.new("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        return n.outputs[0]

    def mul(self, a, b):
        return self.math("MULTIPLY", a, b)

    def add(self, a, b):
        return self.math("ADD", a, b)

    def sub(self, a, b):
        return self.math("SUBTRACT", a, b, clamp=True)

    def mx(self, a, b):
        return self.math("MAXIMUM", a, b)

    def mix(self, fac, a, b, blend="MIX"):
        n = self.new("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", blend
        n.clamp_factor = True
        self.put(n.inputs[0], fac)
        self.put(n.inputs[6], a)
        self.put(n.inputs[7], b)
        return n.outputs[2]

    def step(self, x, e0, e1, lo=0.0, hi=1.0):
        n = self.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        self.put(n.inputs[0], x)
        for i, v in zip((1, 2, 3, 4), (e0, e1, lo, hi)):
            self.put(n.inputs[i], v)
        return n.outputs[0]

    def bump(self, height, strength=0.3, dist=0.001, normal=None):
        n = self.new("ShaderNodeBump")
        n.inputs["Strength"].default_value, n.inputs["Distance"].default_value = strength, dist
        self.put(n.inputs["Height"], height)
        if normal is not None:
            self.link(normal, n.inputs["Normal"])
        if self.b:
            self.link(n.outputs[0], self.b.inputs["Normal"])
        return n.outputs[0]

    def attr(self, name, colour=False):
        n = self.new("ShaderNodeAttribute")
        n.attribute_name = name
        return n.outputs[0] if colour else n.outputs[2]

    def xyz(self, vec):
        n = self.new("ShaderNodeSeparateXYZ")
        self.link(vec, n.inputs[0])
        return n.outputs

    def edge(self, lo=0.52, hi=0.62):
        return self.step(self.pt, lo, hi)

    def cav(self, lo=0.42, hi=0.495):
        return self.step(self.pt, lo, hi, 1.0, 0.0)


def mat_wood(name, stops, rough=(0.22, 0.66), bare=(0.17, 0.115, 0.07), gscale=(1.4, 70.0), top=False, wet=False, dust=0.25, grain_lines=0.0):
    t = NT(name)
    tone, wear, zone = t.attr("p2tone"), t.attr("p2wear"), t.attr("p2zone")
    uv = t.xyz(t.tc.outputs["UV"])
    comb = t.new("ShaderNodeCombineXYZ")
    t.link(uv[0], comb.inputs[0])
    t.link(uv[1], comb.inputs[1])
    t.link(t.mul(tone, 37.0), comb.inputs[2])
    g = comb.outputs[0]
    grain = t.noise(1.0, 5.0, 0.62, t.mapping(g, (gscale[0], gscale[1], 1.0)), 0.8)
    band = t.noise(1.0, 3.0, 0.5, t.mapping(g, (0.4, 6.0, 1.0)), 1.2)
    fibre = t.noise(1.0, 2.0, 0.5, t.mapping(g, (9.0, 500.0, 1.0)))
    fig = t.add(t.add(t.mul(grain, 0.46), t.mul(band, 0.4)), 0.07)
    col = t.ramp(fig, stops)
    col = t.mix(1.0, col, t.ramp(tone, [(0.0, (0.55, 0.52, 0.5)), (1.0, (1.35, 1.3, 1.2))]), "MULTIPLY")
    lines = pore = None
    if grain_lines:
        # fine figured grain running along each member (u is along the grain): sawtooth bands a few mm apart, wandering through noise-driven
        # distortion, with wide ribbons of figure and pin-prick pores, all at the real scale of mahogany
        wvx = t.new("ShaderNodeTexWave")
        wvx.wave_type, wvx.bands_direction, wvx.wave_profile = "BANDS", "Y", "SAW"
        for nm, val in (("Scale", 8.0), ("Distortion", 6.0), ("Detail", 3.0), ("Detail Scale", 1.7), ("Detail Roughness", 0.65)):
            wvx.inputs[nm].default_value = val
        t.link(t.mapping(g, (0.2, 1.0, 1.0)), wvx.inputs["Vector"])
        lines = wvx.outputs["Fac"]
        rib = t.noise(1.0, 2.0, 0.5, t.mapping(g, (0.45, 4.5, 1.0)), 1.2)
        pore = t.step(t.noise(1.0, 1.0, 0.5, t.mapping(g, (0.5, 650.0, 1.0))), 0.6, 0.72)
        col = t.mix(1.0, col, t.ramp(lines, [(0.05, (0.55, 0.52, 0.5)), (0.9, (1.45, 1.38, 1.3))]), "MULTIPLY")
        col = t.mix(1.0, col, t.ramp(rib, [(0.3, (0.78, 0.72, 0.7)), (0.7, (1.4, 1.3, 1.2))]), "MULTIPLY")
        col = t.mix(t.mul(pore, 0.55), col, (0.012, 0.005, 0.003))
    pos = t.xyz(t.P)
    z = pos[2]
    patch = t.noise(1.6, 4.0, 0.6)
    fine = t.noise(9.0, 4.0, 0.65)
    edge, cav = t.edge(), t.cav()
    # where customers lean (knee to hip) and where boots kick: only on pieces flagged as public front
    hip = t.mul(t.mul(t.step(z, 0.36, 0.62), t.step(z, 0.9, 1.05, 1.0, 0.0)), t.step(patch, 0.3, 0.62))
    hip = t.mul(hip, zone)
    low = t.mul(t.step(z, 0.0, 0.5, 1.0, 0.0), t.step(t.noise(3.0, 4.0, 0.7), 0.25, 0.7))
    kick = t.mul(t.mul(t.step(z, 0.03, 0.26, 1.0, 0.0), t.step(t.noise(3.5, 5.0, 0.75), 0.35, 0.6)), zone)
    scuff = t.mul(t.mul(t.step(z, 0.2, 0.5, 1.0, 0.0), t.step(t.noise(11.0, 4.0, 0.7), 0.6, 0.7)), zone)
    W = t.math("MAXIMUM", t.mx(wear, t.mul(edge, 0.4)), t.mx(t.mul(hip, 0.8), t.mx(kick, t.mul(scuff, 0.8))), clamp=True)
    if wet:
        W = t.mul(edge, 0.5)
    col = t.mix(t.mul(W, 0.85), col, t.mix(t.mul(fibre, 0.5), bare, (bare[0] * 0.6, bare[1] * 0.62, bare[2] * 0.66)))
    col = t.mix(t.mul(hip, 0.45), col, (0.085, 0.07, 0.055))                                   # grey grease over the worn band
    run = t.noise(1.0, 3.0, 0.6, t.mapping(t.P, (26.0, 26.0, 0.9)))
    runs = t.mul(t.mul(t.step(run, 0.6, 0.68), zone), t.mul(t.step(z, 0.28, 0.4), t.step(z, 0.86, 1.0, 1.0, 0.0)))
    col = t.mix(t.mul(runs, 0.7), col, (0.012, 0.007, 0.004))                                  # old beer runs down the panels
    col = t.mix(t.mul(cav, 0.8), col, (0.011, 0.008, 0.006))                                   # dirt in the quirks
    col = t.mix(t.mul(low, 0.55), col, (0.02, 0.015, 0.011))                                   # mud and wet low down
    smoke = t.step(t.noise(2.3, 5.0, 0.7), 0.35, 0.75)
    col = t.mix(t.mul(smoke, 0.35), col, (0.012, 0.008, 0.006))                                # uneven old varnish and smoke
    rgh = t.add(rough[0], t.mul(W, rough[1] - rough[0]))
    rgh = t.add(rgh, t.mul(fibre, 0.1))
    rgh = t.sub(rgh, t.mul(hip, 0.12))
    rgh = t.sub(rgh, t.mul(runs, 0.12))
    height = t.add(t.mul(fibre, 0.3), t.mul(grain, 0.5))
    if grain_lines:
        height = t.sub(t.add(height, t.mul(lines, 0.55)), t.mul(pore, 0.5))
        rgh = t.add(rgh, t.mul(lines, 0.06))
    if wet:
        wetn = t.math("MULTIPLY", wear, t.step(t.noise(2.2, 3.0, 0.6), 0.25, 0.7), clamp=True)
        col = t.mix(t.mul(wetn, 0.7), col, t.mix(0.72, col, (0.004, 0.003, 0.002)))
        rgh = t.sub(rgh, t.mul(wetn, 0.5))
        grime = t.step(t.noise(5.0, 4.0, 0.7), 0.4, 0.7)
        col = t.mix(t.mul(grime, 0.5), col, (0.018, 0.014, 0.01))
    if top:
        v1 = t.voro(9.5, t.mapping(t.P, (1, 1, 0.01)))
        v2 = t.voro(12.0, t.mapping(t.P, (1, 1, 0.01), loc=(3.7, 1.9, 0)))
        v3 = t.voro(7.0, t.mapping(t.P, (1, 1, 0.01), loc=(0.4, 7.3, 0)))
        ring = None
        for v, r0, wd in ((v1, 0.3, 0.035), (v2, 0.31, 0.05), (v3, 0.2, 0.03)):
            rr = t.mul(t.step(v, r0, r0 + wd * 0.4), t.step(v, r0 + wd * 0.6, r0 + wd, 1.0, 0.0))
            ring = rr if ring is None else t.mx(ring, rr)
        ring = t.mul(ring, t.step(t.noise(2.1, 3.0, 0.6), 0.42, 0.62))
        ring = t.mul(ring, t.step(t.noise(40.0, 2.0, 0.6), 0.3, 0.6))
        col = t.mix(t.mul(ring, 0.4), col, (0.13, 0.095, 0.065))                               # pale ring stains through the varnish
        slide = t.step(t.noise(0.8, 3.0, 0.6, t.mapping(t.P, (0.5, 1.0, 1.0))), 0.5, 0.72)
        col = t.mix(t.mul(slide, 0.5), col, bare)                                              # worn bare where pots are slid
        burn = t.step(t.noise(34.0, 2.0, 0.5), 0.74, 0.8)
        col = t.mix(burn, col, (0.004, 0.003, 0.002))
        nick = None
        for i, ang in enumerate((0.4, -0.7, 1.3)):
            sn = t.noise(1.0, 0.0, 0.5, t.mapping(t.mapping(t.P, rot=(0, 0, ang), loc=(i * 3.1, i * 1.7, 0)), (3.0, 170.0, 1.0)))
            s = t.step(sn, 0.76, 0.775)
            nick = s if nick is None else t.mx(nick, s)
        nick = t.mul(nick, t.step(t.noise(1.9, 2.0, 0.6), 0.52, 0.66))
        col = t.mix(t.mul(nick, 0.5), col, (0.16, 0.11, 0.07))
        wetp = t.step(t.noise(2.6, 3.0, 0.65, t.mapping(t.P, loc=(5.0, 2.0, 0))), 0.58, 0.7)      # soft-edged, thin: a wet sheen, never a mirror pool
        col = t.mix(t.mul(wetp, 0.4), col, (0.012, 0.0065, 0.0035))
        rgh = t.add(rgh, t.mul(slide, 0.25))
        rgh = t.mx(t.sub(rgh, t.mul(wetp, 0.3)), 0.12)
        rgh = t.sub(rgh, t.mul(ring, -0.1))
        height = t.sub(height, t.mul(nick, 2.0))
    nz = t.xyz(t.geo.outputs["Normal"])[2]
    dst = t.mul(t.mul(t.step(nz, 0.6, 0.95), dust), t.sub(1.0, W))
    col = t.mix(t.mul(dst, 0.5), col, (0.07, 0.062, 0.052))
    rgh = t.math("ADD", rgh, t.mul(dst, 0.4), clamp=True)
    t.set("Base Color", col)
    t.set("Roughness", rgh)
    if grain_lines:                                                                            # French polish, worn off where the wood is bare
        t.set("Coat Weight", t.mul(t.sub(1.0, W), 0.3))
        t.set("Coat Roughness", 0.1)
    t.bump(height, 0.5 if not grain_lines else 0.8, 0.0012)
    return t.m


def mat_brass(name="brass", base=0.72, bright=(0.83, 0.6, 0.25)):
    t = NT(name)
    wear = t.attr("p2wear")
    n1, n2 = t.noise(9.0, 5.0, 0.6), t.noise(70.0, 3.0, 0.6)
    tn = t.ramp(t.add(t.mul(n1, 0.7), t.mul(n2, 0.3)), [(0.3, base), (0.68, 1.0)])
    polish = t.math("MAXIMUM", wear, t.mul(t.edge(0.53, 0.63), 0.8), clamp=True)
    tn = t.mx(t.mul(tn, t.sub(1.0, polish)), t.mul(t.cav(), 0.9))
    tcol = t.mix(t.step(n2, 0.5, 0.8), (0.035, 0.019, 0.008), (0.035, 0.06, 0.04))
    t.set("Base Color", t.mix(tn, bright, tcol))
    t.set("Metallic", t.sub(1.0, t.mul(tn, 0.55)))
    t.set("Roughness", t.add(t.add(0.14, t.mul(tn, 0.42)), t.mul(n2, 0.08)))
    t.bump(n2, 0.15, 0.0004)
    return t.m


def mat_metal(name, bright, dark, rough=0.3, tarnish=0.5, rust=None, metallic=1.0, hammer=0.0):
    t = NT(name)
    wear = t.attr("p2wear")
    big, fine = t.noise(7.0, 5.0, 0.6), t.noise(80.0, 3.0, 0.6)
    tn = t.ramp(t.add(t.mul(big, 0.7), t.mul(fine, 0.3)), [(0.62 - tarnish * 0.4, 0.0), (0.85 - tarnish * 0.3, 1.0)])
    worn = t.math("MAXIMUM", wear, t.edge(0.535, 0.61), clamp=True)
    tn = t.mul(t.mx(t.mul(tn, 0.8), t.cav()), t.sub(1.0, t.mul(worn, 0.9)))
    col = t.mix(tn, bright, dark)
    met = metallic
    if rust is not None:
        rm = t.ramp(t.add(t.mul(t.noise(4.0, 5.0, 0.7), 0.6), t.mul(fine, 0.4)), [(0.5 - rust * 0.2, 0.0), (0.66 - rust * 0.14, 1.0)])
        col = t.mix(rm, col, t.mix(fine, (0.07, 0.028, 0.012), (0.17, 0.075, 0.03)))
        met = t.sub(1.0, t.mul(rm, 0.85))
        t.set("Roughness", t.math("ADD", t.add(rough, t.mul(tn, 0.3)), t.mul(rm, 0.4), clamp=True))
    else:
        t.set("Roughness", t.add(t.add(rough, t.mul(tn, 0.35)), t.mul(fine, 0.06)))
    t.set("Base Color", col)
    t.set("Metallic", met)
    hh = t.add(t.mul(fine, 0.4), t.mul(t.voro(40.0), 0.3))
    if hammer:                                                                      # beaten sheet: shallow dished facets a finger-tip wide
        hh = t.add(hh, t.mul(t.step(t.voro(20.0), 0.0, 0.42), hammer))
    t.bump(hh, 0.25 if not hammer else 0.7, 0.0006)
    return t.m


def mat_glass():
    """Old thick bottle glass: wavy, seeded with tiny bubbles, a moulding seam either side (V = 0 and p2tone, the half girth), grey dust on the shoulders,
    greasy finger smudges."""
    t = NT("glass")
    col = t.attr("p2col", True)
    nz = t.xyz(t.geo.outputs["Normal"])[2]
    v = t.xyz(t.tc.outputs["UV"])[1]
    half = t.attr("p2tone")
    dn = t.noise(14.0, 4.0, 0.7)
    dust = t.mul(t.step(nz, 0.25, 0.8), t.step(dn, 0.12, 0.5))
    dust = t.mul(dust, t.add(0.55, t.mul(t.noise(60.0, 3.0, 0.6), 0.8)))
    smear = t.step(t.noise(11.0, 4.0, 0.65), 0.45, 0.8)
    finger = t.mul(t.step(t.noise(1.0, 2.0, 0.5, t.mapping(t.P, (75.0, 75.0, 38.0))), 0.56, 0.68), t.step(t.noise(5.0, 2.0, 0.5), 0.35, 0.65))
    sm = t.step(t.math("ABSOLUTE", v), 0.0, 0.0014, 1.0, 0.0)
    sm = t.mx(sm, t.step(t.math("ABSOLUTE", t.math("SUBTRACT", v, half)), 0.0, 0.0014, 1.0, 0.0))
    seeds = t.mul(t.step(t.voro(1100.0), 0.0, 0.14, 1.0, 0.0), t.step(t.noise(30.0, 2.0, 0.5), 0.6, 0.72))
    c = t.mix(t.mul(dust, 0.8), col, (0.2, 0.18, 0.15))
    c = t.mix(t.mul(finger, 0.25), c, (0.5, 0.5, 0.46))
    c = t.mix(t.mul(seeds, 0.5), c, (0.85, 0.9, 0.85))
    t.set("Base Color", c)
    t.set("Transmission Weight", t.sub(1.0, t.mul(dust, 0.85)))
    t.set("Roughness", t.add(t.add(t.add(0.02, t.mul(dust, 0.7)), t.mul(smear, 0.07)), t.mul(finger, 0.3)))
    t.set("IOR", 1.5)
    t.bump(t.add(t.add(t.mul(t.noise(22.0, 3.0, 0.55), 0.5), t.mul(sm, 0.5)), t.mul(seeds, 0.4)), 0.12, 0.0008)
    return t.m


def mat_liquid():
    t = NT("liquid")
    t.set("Base Color", t.attr("p2col", True))
    t.set("Roughness", 0.04)
    t.set("Transmission Weight", 0.5)
    t.set("IOR", 1.34)
    return t.m


def mat_film():
    """Thin spilt beer on varnished mahogany: a tinted, mostly transparent layer (alpha), glossy but with the reflection held down, so it darkens the
    wood and shows small highlights where it catches the light, instead of mirroring the bright back bar at a low angle."""
    t = NT("wet_film")
    t.set("Base Color", (0.3, 0.17, 0.055))
    t.set("Roughness", t.add(0.15, t.mul(t.noise(30.0, 3.0, 0.6), 0.1)))
    t.set("Specular IOR Level", 0.3)
    t.set("IOR", 1.33)
    t.set("Alpha", t.add(0.3, t.mul(t.noise(5.0, 3.0, 0.55), 0.14)))
    return t.m


def mat_ceramic(name="ceramic", rough=0.1, craze=0.5, speck=0.0):
    t = NT(name)
    col = t.attr("p2col", True)
    wear = t.attr("p2wear")
    cz = t.step(t.voro(55.0, feature="DISTANCE_TO_EDGE"), 0.0, 0.035, 1.0, 0.0)
    cz = t.mul(cz, t.step(t.noise(5.0, 3.0, 0.6), 0.35, 0.7))
    col = t.mix(t.mul(cz, craze), col, (0.12, 0.085, 0.05))
    grime = t.step(t.noise(7.0, 5.0, 0.7), 0.45, 0.8)
    col = t.mix(t.mul(grime, 0.35), col, (0.16, 0.12, 0.07))
    if speck:
        col = t.mix(t.mul(t.step(t.noise(520.0, 2.0, 0.5), 0.66, 0.72), speck), col, (0.08, 0.05, 0.025))
    chip = t.math("MAXIMUM", t.step(wear, 0.5, 0.6), t.mul(t.edge(0.56, 0.66), t.step(t.noise(18.0, 3.0, 0.6), 0.55, 0.62)), clamp=True)
    col = t.mix(chip, col, (0.5, 0.42, 0.33))
    col = t.mix(t.mul(t.cav(), 0.6), col, (0.05, 0.035, 0.02))
    t.set("Base Color", col)
    t.set("Roughness", t.add(t.add(rough, t.mul(chip, 0.6)), t.mul(grime, 0.15)))
    t.set("Coat Weight", t.sub(1.0, chip))
    t.set("Coat Roughness", 0.06)
    return t.m


def mat_plain(name, rough=0.8, metallic=0.0, vary=0.3, bumpk=0.0, sheen=0.0, grime=0.3):
    t = NT(name)
    col = t.attr("p2col", True)
    n = t.noise(22.0, 4.0, 0.65)
    col = t.mix(1.0, col, t.ramp(n, [(0.25, 1.0 - vary), (0.75, 1.0 + vary * 0.4)]), "MULTIPLY")
    col = t.mix(t.mul(t.step(t.noise(4.0, 4.0, 0.7), 0.45, 0.8), grime), col, (0.05, 0.04, 0.03))
    col = t.mix(t.mul(t.cav(), 0.5), col, (0.02, 0.016, 0.012))
    t.set("Base Color", col)
    t.set("Roughness", rough)
    t.set("Metallic", metallic)
    if sheen:
        t.set("Sheen Weight", sheen)
    if bumpk:
        t.bump(t.noise(900.0, 2.0, 0.5), bumpk, 0.0005)
    return t.m


def mat_image(name, path, rough=0.75, tint=(0.8, 0.72, 0.58), grime=0.45):
    t = NT(name)
    im = t.new("ShaderNodeTexImage")
    im.image = bpy.data.images.load(str(path), check_existing=True)
    im.extension = "EXTEND"
    t.link(t.tc.outputs["UV"], im.inputs["Vector"])
    col = t.mix(1.0, im.outputs["Color"], tint, "MULTIPLY")
    col = t.mix(t.mul(t.step(t.noise(9.0, 4.0, 0.7), 0.4, 0.8), grime), col, (0.16, 0.11, 0.06))
    t.set("Base Color", col)
    t.set("Roughness", rough)
    return t.m


def mat_silver():
    """Mirror silvering seen through the plate: foxed and blackened at the edges and behind the shelves. UV 0..1 per plate."""
    t = NT("mirror_silver")
    uv = t.xyz(t.tc.outputs["UV"])
    u, v = uv[0], uv[1]
    eu = t.math("MINIMUM", u, t.math("SUBTRACT", 1.0, u))
    ev = t.math("MINIMUM", v, t.math("SUBTRACT", 1.0, v))
    e = t.math("MINIMUM", t.mul(eu, 1.0), t.mul(ev, 1.75))
    n1, n2 = t.noise(7.0, 5.0, 0.7), t.noise(55.0, 3.0, 0.6)
    reach = t.add(0.03, t.mul(n1, 0.2))
    fox = t.step(e, 0.0, reach, 1.0, 0.0)
    band = None
    for vs in (0.171, 0.457, 0.743):
        b = t.step(t.math("ABSOLUTE", t.math("SUBTRACT", v, vs - 0.012)), 0.0, 0.035, 1.0, 0.0)
        band = b if band is None else t.mx(band, b)
    fox = t.mx(fox, t.mul(band, t.step(n1, 0.35, 0.6)))
    spots = t.mul(t.step(n2, 0.7, 0.75), t.step(e, 0.0, 0.3, 1.0, 0.1))
    fox = t.math("MAXIMUM", t.mul(fox, t.step(n2, 0.2, 0.6)), spots, clamp=True)
    t.set("Base Color", t.mix(fox, (0.78, 0.77, 0.72), (0.012, 0.01, 0.008)))
    t.set("Metallic", t.sub(1.0, fox))
    t.set("Roughness", t.add(t.add(0.03, t.mul(fox, 0.5)), t.mul(t.step(n1, 0.4, 0.8), 0.07)))
    return t.m


def mat_gilt():
    t = NT("gilt")
    rub = t.mul(t.edge(0.54, 0.64), t.step(t.noise(25.0, 3.0, 0.6), 0.35, 0.6))
    dull = t.step(t.noise(8.0, 4.0, 0.7), 0.35, 0.75)
    col = t.mix(t.mul(dull, 0.6), (0.82, 0.58, 0.2), (0.3, 0.19, 0.06))
    col = t.mix(rub, col, (0.3, 0.07, 0.035))
    col = t.mix(t.mul(t.cav(), 0.8), col, (0.03, 0.02, 0.01))
    t.set("Base Color", col)
    t.set("Metallic", t.sub(1.0, rub))
    t.set("Roughness", t.add(0.24, t.mul(dull, 0.3)))
    return t.m


def mat_flame():
    t = NT("flame", principled=False)
    e = t.new("ShaderNodeEmission")
    w = t.attr("p2wear")
    e.inputs["Strength"].default_value = 28.0
    t.link(t.ramp(w, [(0.0, (0.1, 0.2, 1.0)), (0.3, (1.0, 0.55, 0.12)), (1.0, (1.0, 0.8, 0.35))]), e.inputs["Color"])
    t.link(e.outputs[0], t.out.inputs[0])
    return t.m


def _img(t, path):
    im = t.new("ShaderNodeTexImage")
    im.image = bpy.data.images.load(str(path), check_existing=True)
    im.extension = "EXTEND"
    t.link(t.tc.outputs["UV"], im.inputs["Vector"])
    return im


def mat_label(name, path):
    """A printed paper label (alpha where it is torn or where only ink is printed), dusty, a little grease on it."""
    t = NT(name)
    im = _img(t, path)
    grime = t.step(t.noise(9.0, 4.0, 0.7), 0.45, 0.85)
    t.set("Base Color", t.mix(t.mul(grime, 0.2), im.outputs["Color"], (0.18, 0.13, 0.07)))
    t.set("Roughness", t.add(0.7, t.mul(t.noise(30.0, 3.0, 0.5), 0.15)))
    if str(path).endswith(".png"):
        t.link(im.outputs["Alpha"], t.b.inputs["Alpha"])
    t.bump(t.add(t.noise(500.0, 2.0, 0.5), t.mul(im.outputs["Color"], 0.0)), 0.2, 0.0003)
    return t.m


def mat_decal(name, path, seams=(), rough=0.7, sunk=0.0):
    """Paint, brand or chalk on a cask head or jar. seams: u of each plank joint: the mark breaks there and over the grain."""
    t = NT(name)
    im = _img(t, path)
    a = im.outputs["Alpha"]
    u = t.xyz(t.tc.outputs["UV"])[0]
    for s_ in seams:
        a = t.mul(a, t.step(t.math("ABSOLUTE", t.math("SUBTRACT", u, s_)), 0.0035, 0.008))
    t.set("Base Color", im.outputs["Color"])
    t.set("Roughness", t.add(rough, t.mul(t.noise(40.0, 3.0, 0.5), 0.2)))
    t.link(a, t.b.inputs["Alpha"])
    if sunk:
        t.bump(t.sub(1.0, a), sunk, 0.0008)
    return t.m


def mat_wax():
    """Sealing wax: dull, a little waxy sheen, chipped paler at the edges, whiting flecks, dents."""
    t = NT("wax")
    col = t.attr("p2col", True)
    nz = t.xyz(t.geo.outputs["Normal"])[2]
    big = t.noise(30.0, 3.0, 0.55)
    col = t.mix(1.0, col, t.ramp(big, [(0.3, 0.7), (0.7, 1.25)]), "MULTIPLY")
    chip = t.mul(t.edge(0.5, 0.6), t.step(t.noise(160.0, 2.0, 0.5), 0.45, 0.62))
    col = t.mix(t.mul(chip, 0.8), col, (0.3, 0.2, 0.14))
    fleck = t.step(t.noise(900.0, 1.0, 0.5), 0.72, 0.78)
    col = t.mix(t.mul(fleck, 0.45), col, (0.45, 0.4, 0.3))
    col = t.mix(t.mul(t.step(nz, 0.6, 0.95), 0.4), col, (0.1, 0.09, 0.08))
    t.set("Base Color", col)
    t.set("Roughness", t.add(0.36, t.mul(t.noise(60.0, 3.0, 0.5), 0.3)))
    t.set("Coat Weight", 0.15)
    t.set("Coat Roughness", 0.35)
    t.set("Subsurface Weight", 0.03)
    t.bump(t.add(t.mul(t.noise(260.0, 3.0, 0.55), 0.35), t.mul(t.noise(26.0, 3.0, 0.55), 0.6)), 0.6, 0.0007)
    return t.m


def mat_cork():
    t = NT("cork")
    col = t.attr("p2col", True)
    pores = t.step(t.voro(700.0), 0.0, 0.17, 1.0, 0.0)
    col = t.mix(t.mul(t.mul(pores, 0.7), t.step(t.noise(40.0, 2.0, 0.5), 0.2, 0.6)), col, (0.1, 0.06, 0.03))
    col = t.mix(t.mul(t.step(t.noise(5.0, 3.0, 0.6), 0.45, 0.8), 0.45), col, (0.12, 0.05, 0.05))      # wine and age
    t.set("Base Color", col)
    t.set("Roughness", 0.92)
    t.bump(t.add(t.mul(pores, -0.6), t.noise(150.0, 3.0, 0.55)), 0.8, 0.0006)
    return t.m


def mat_salt():
    """Salt-glazed stoneware, two-tone: the dip (brown, glossier) above a buff salt-glaze body, with glaze runs, orange peel, craze, cracks, chips.
    p2wear is the height up the jar (0 base, 1 lid)."""
    t = NT("saltglaze")
    col = t.attr("p2col", True)
    hf = t.attr("p2wear")
    runs = t.noise(1.0, 2.0, 0.5, t.mapping(t.P, (11.0, 11.0, 1.2)))
    line = t.add(0.2, t.mul(runs, 0.22))
    brown = t.step(t.math("SUBTRACT", line, hf), -0.03, 0.03)
    peel = t.noise(320.0, 3.0, 0.55)
    base = t.mix(t.mul(t.step(t.noise(6.0, 4.0, 0.6), 0.4, 0.8), 0.3), col, (0.4, 0.28, 0.15))
    dip = t.mix(t.step(peel, 0.2, 0.9), (0.115, 0.052, 0.02), (0.14, 0.066, 0.025))
    c = t.mix(brown, base, dip)
    cz = t.mul(t.step(t.voro(110.0, feature="DISTANCE_TO_EDGE"), 0.0, 0.012, 1.0, 0.0), t.step(t.noise(5.0, 3.0, 0.6), 0.35, 0.65))
    c = t.mix(t.mul(cz, 0.22), c, (0.14, 0.1, 0.06))
    crack = t.mul(t.step(t.voro(7.0, feature="DISTANCE_TO_EDGE"), 0.0, 0.012, 1.0, 0.0), t.step(t.noise(2.2, 2.0, 0.5), 0.55, 0.62))
    c = t.mix(t.mul(crack, 0.9), c, (0.03, 0.02, 0.012))
    chip = t.mul(t.edge(0.54, 0.64), t.step(t.noise(14.0, 3.0, 0.6), 0.5, 0.62))
    c = t.mix(chip, c, (0.4, 0.34, 0.26))
    c = t.mix(t.mul(t.cav(), 0.55), c, (0.05, 0.035, 0.02))
    t.set("Base Color", c)
    t.set("Roughness", t.add(t.add(0.3, t.mul(brown, -0.14)), t.mul(chip, 0.5)))
    t.set("Coat Weight", t.sub(1.0, chip))
    t.set("Coat Roughness", 0.1)
    ring = t.math("SINE", t.mul(hf, 340.0))
    t.bump(t.add(t.add(t.mul(peel, 0.3), t.mul(ring, 0.15)), t.mul(crack, -0.8)), 0.5, 0.0005)
    return t.m


def make_materials():
    M = {}
    M["mahog"] = mat_wood("mahogany", [(0.25, (0.011, 0.004, 0.0025)), (0.5, (0.03, 0.009, 0.0042)), (0.78, (0.066, 0.021, 0.009))], grain_lines=1.0)
    M["top"] = mat_wood("mahogany_top", [(0.25, (0.011, 0.004, 0.0025)), (0.5, (0.027, 0.0095, 0.005)), (0.78, (0.055, 0.021, 0.0105))],
                        rough=(0.2, 0.6), top=True, dust=0.0)
    M["deal"] = mat_wood("deal", [(0.3, (0.05, 0.032, 0.018)), (0.5, (0.09, 0.06, 0.034)), (0.72, (0.15, 0.105, 0.06))],
                         rough=(0.6, 0.8), bare=(0.2, 0.15, 0.09), gscale=(1.0, 40.0), dust=0.5)
    M["dealwet"] = mat_wood("deal_wet", [(0.3, (0.04, 0.027, 0.016)), (0.5, (0.075, 0.05, 0.03)), (0.72, (0.12, 0.085, 0.05))],
                            rough=(0.62, 0.8), bare=(0.17, 0.125, 0.08), gscale=(1.0, 40.0), wet=True, dust=0.0)
    M["oak"] = mat_wood("cask_oak", [(0.3, (0.028, 0.018, 0.01)), (0.5, (0.058, 0.038, 0.02)), (0.72, (0.1, 0.068, 0.038))],
                        rough=(0.55, 0.8), bare=(0.17, 0.12, 0.07), gscale=(1.2, 55.0), wet=True, dust=0.3)
    M["ebony"] = mat_wood("ebony", [(0.3, (0.004, 0.0035, 0.003)), (0.5, (0.009, 0.007, 0.006)), (0.72, (0.02, 0.015, 0.012))],
                          rough=(0.16, 0.5), bare=(0.07, 0.05, 0.035), dust=0.0)
    M["brass"] = mat_brass()
    M["pewter"] = mat_metal("pewter", (0.5, 0.505, 0.53), (0.05, 0.052, 0.057), 0.24, 0.5)
    M["lead"] = mat_metal("lead_zinc", (0.3, 0.31, 0.33), (0.1, 0.105, 0.11), 0.5, 0.8, metallic=0.85)
    M["iron"] = mat_metal("iron_hoop", (0.1, 0.095, 0.09), (0.025, 0.024, 0.023), 0.45, 0.6, rust=0.75)
    M["copper"] = mat_metal("coin_bronze", (0.5, 0.3, 0.16), (0.07, 0.045, 0.03), 0.35, 0.7)
    M["silvercoin"] = mat_metal("coin_silver", (0.7, 0.7, 0.68), (0.12, 0.12, 0.12), 0.3, 0.4)
    M["glass"] = mat_glass()
    M["liquid"] = mat_liquid()
    M["film"] = mat_film()
    M["ceramic"] = mat_ceramic()
    M["stone"] = mat_ceramic("stoneware", rough=0.22, craze=0.15, speck=0.4)
    M["matte"] = mat_plain("matte", 0.9, bumpk=0.3)
    M["gloss"] = mat_plain("gloss", 0.32, vary=0.15)
    M["cloth"] = mat_plain("cloth", 0.95, vary=0.25, bumpk=0.6, sheen=0.3, grime=0.55)
    M["paper"] = mat_plain("paper", 0.8, vary=0.12, grime=0.5)
    M["wax"], M["cork"], M["salt"] = mat_wax(), mat_cork(), mat_salt()
    M["leadsheet"] = mat_metal("lead_sheet", (0.34, 0.345, 0.36), (0.1, 0.105, 0.11), 0.42, 0.85, metallic=0.9, hammer=1.7)
    M["silver"] = mat_silver()
    M["gilt"] = mat_gilt()
    M["flame"] = mat_flame()
    M["labels"] = [mat_label("lab_" + k, TEX / (("lab_%s.png" if (TEX / ("lab_%s.png" % k)).exists() else "lab_%s.jpg") % k)) for k in LAB_KEYS]
    M["jar"] = [mat_decal("jar_" + k, TEX / ("jar_%s.png" % k), (), 0.28, 0.0) for k, _, _, _ in JARS]
    M["news"] = mat_image("newspaper", ART / "print" / "newspaper_01_east_london_sentinel.png", tint=(0.72, 0.66, 0.52))
    M["notice"] = mat_image("licensing_notice", ART / "print" / "police_10_licensing_notice.png", tint=(0.78, 0.7, 0.55))
    M["dial"] = mat_image("clock_dial", ART / "victorian" / "clock_face.png", rough=0.5, tint=(0.85, 0.8, 0.66), grime=0.3)
    return M


# ====================================================================================================== small things
SMN = ["film", "glass", "liquid", "matte", "gloss", "stone", "ceramic", "pewter", "brass", "paper", "copper", "silvercoin", "lead", "iron", "deal",
       "mahog", "ebony", "wax", "cork", "dealwet", "leadsheet", "salt"]
K = {n: i for i, n in enumerate(SMN)}
CLEAR = (0.9, 0.95, 0.92)
BEER = (0.1, 0.038, 0.006)
PORTER = (0.02, 0.008, 0.004)
FOAM = (0.82, 0.74, 0.56)
CORK = (0.34, 0.23, 0.12)


def small(M, seed):
    return Asm(seed, [M[n] for n in SMN])


def axes(fr):
    p = fr(np.array([[0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]))
    return p[0], p[1] - p[0], p[2] - p[0], p[3] - p[0]


def foam_ring(A, fr, r, z, rng):
    lathe(A, fr, [(r - 0.009 * rng.uniform(0.6, 1.4), z), (r, z - 0.001), (r, z + 0.004 * rng.uniform(0.5, 1.5)), (r - 0.005, z + 0.002)],
          seg=16, loop=True, mat=K["matte"], col=FOAM)


def pot(A, p, rng, size=None, rot=None, flip=False, beer=None, tilt=(0.0, 0.0)):
    """A pewter pot, lathed with wall thickness, a handle, dents; pint or quart."""
    s = float(rng.choice([1.0, 1.0, 1.24])) if size is None else size
    h, r = 0.125 * s, 0.043 * s
    belly = rng.uniform(-0.002, 0.004)
    outer = [(0.0005, 0.004), (r * 0.9, 0.0), (r * 1.07, 0.0), (r * 1.08, 0.005), (r * 1.0, 0.012), (r * 0.975, 0.02), (r + belly, h * 0.36),
             (r * 0.965, h * 0.78), (r * 0.985, h * 0.9), (r * 1.035, h * 0.955), (r * 1.04, h * 0.985), (r * 1.02, h)]
    rot = rng.uniform(0, TAU) if rot is None else rot
    p = np.asarray(p, np.float64)
    fr = upright(p + (Z * h if flip else 0.0), rot, tilt, flip)
    w = rng.uniform(0.0, 0.45)
    shell(A, fr, outer, 0.0028, 0.012, seg=24, mod=dents(rng, int(rng.integers(1, 5)), h * 0.2, h * 0.9, 0.0022), mat=K["pewter"], wear=w)
    for zb in (h * 0.22, h * 0.72):
        lathe(A, fr, [(r * 0.97, zb), (r * 0.97 + 0.0022, zb + 0.002), (r * 0.97, zb + 0.004), (r * 0.97 - 0.001, zb + 0.002)], seg=24, loop=True,
              mat=K["pewter"], wear=w + 0.2)
    hp = chaikin([(r * 0.99, 0, h * 0.88), (r + 0.026 * s, 0, h * 0.93), (r + 0.04 * s, 0, h * 0.66), (r + 0.03 * s, 0, h * 0.34),
                  (r * 0.99, 0, h * 0.24)], 2)
    o, a, b, g = axes(fr)
    sweep(A, fr(hp), circ(0.0058 * s, 8, 0.0034 * s), up=b, mat=K["pewter"], wear=w + 0.35)
    ri = r * 0.97 - 0.0034
    beer = (rng.random() < 0.6) if beer is None else beer
    if beer and not flip:
        zl = h * rng.uniform(0.18, 0.86)
        lathe(A, fr, [(0.0005, 0.0125), (ri, 0.0125), (ri, zl), (0.0005, zl)], seg=24, mat=K["liquid"], col=BEER if rng.random() < 0.6 else PORTER)
        if rng.random() < 0.75:
            foam_ring(A, fr, ri, zl, rng)
    return h


GLASSES = {
    "tumbler": ([(0.0005, 0.003), (0.027, 0.0), (0.031, 0.0), (0.032, 0.004), (0.031, 0.012), (0.039, 0.106), (0.0395, 0.112)], 0.0036, 0.017),
    "rummer": ([(0.0005, 0.003), (0.03, 0.0), (0.034, 0.001), (0.034, 0.004), (0.013, 0.01), (0.0075, 0.02), (0.012, 0.03), (0.0075, 0.04),
                (0.013, 0.05), (0.033, 0.068), (0.041, 0.098), (0.0405, 0.132), (0.038, 0.15)], 0.003, 0.056),
    "wine": ([(0.0005, 0.002), (0.025, 0.0), (0.028, 0.001), (0.028, 0.003), (0.0065, 0.008), (0.0052, 0.045), (0.012, 0.052), (0.027, 0.07),
              (0.029, 0.095), (0.0265, 0.112)], 0.0022, 0.055),
    "mug": ([(0.0005, 0.004), (0.036, 0.0), (0.041, 0.0), (0.0425, 0.006), (0.0405, 0.016), (0.043, 0.12), (0.0445, 0.132)], 0.005, 0.02),
}


def glass(A, p, rng, kind="tumbler", flip=False, rot=None, dregs=None, scale=None):
    outer, wall, bottom = GLASSES[kind]
    k = rng.uniform(0.93, 1.07) if scale is None else scale
    kz = k * rng.uniform(0.96, 1.05)
    outer = [(r * k, z * kz) for r, z in outer]
    h = outer[-1][1]
    rot = rng.uniform(0, TAU) if rot is None else rot
    p = np.asarray(p, np.float64)
    fr = upright(p + (Z * h if flip else 0.0), rot, (rng.normal(0, 0.006), rng.normal(0, 0.006)), flip)
    shell(A, fr, outer, wall, bottom * kz, seg=24, mat=K["glass"], col=CLEAR)
    if kind == "mug":
        hp = chaikin([(0.0425 * k, 0, h * 0.84), (0.068 * k, 0, h * 0.88), (0.078 * k, 0, h * 0.58), (0.066 * k, 0, h * 0.26), (0.0415 * k, 0, h * 0.2)], 2)
        sweep(A, fr(hp), circ(0.0062, 8, 0.0048), up=axes(fr)[2], mat=K["glass"], col=CLEAR)
    dregs = (rng.random() < 0.45) if dregs is None else dregs
    if dregs and not flip:
        rs = np.array([q[0] for q in outer])
        zs = np.array([q[1] for q in outer])
        zl = bottom * kz + (h - bottom * kz) * rng.choice([0.06, 0.12, 0.3, 0.55, 0.8])
        zz = np.linspace(bottom * kz + 0.0006, zl, 5)
        rr = np.interp(zz, zs, rs) - wall - 0.0003
        lathe(A, fr, [(0.0005, zz[0])] + list(zip(rr, zz)) + [(0.0005, zl)], seg=24, mat=K["liquid"], col=BEER if rng.random() < 0.7 else PORTER)
        if rng.random() < 0.7:
            zf = min(zl + rng.uniform(0.0, 0.03), h - 0.01)
            foam_ring(A, fr, float(np.interp(zf, zs, rs)) - wall, zf, rng)
    return h


def sqmod(z0, z1, n=6.0):
    def mod(th, z):
        s = (np.abs(np.cos(th)) ** n + np.abs(np.sin(th)) ** n) ** (-1.0 / n)
        return 1 + (1 - smooth(z, z0, z1)) * (s - 1)
    return mod


def flatmod(z0, z1, f=0.5):
    def mod(th, z):
        s = 1.0 / np.sqrt(np.cos(th) ** 2 + (np.sin(th) / f) ** 2)
        return 1 + (1 - smooth(z, z0, z1)) * (s - 1)
    return mod


# kind: body r, body top, shoulder top, neck r, height, shoulder style, taper, glass tints, liquid tints
G_OLIVE, G_AMBER, G_BLACK, G_AQUA, G_COBALT, G_GREEN = (0.1, 0.2, 0.05), (0.42, 0.17, 0.03), (0.02, 0.03, 0.015), (0.72, 0.9, 0.84), (0.03, 0.06, 0.4), (0.04, 0.22, 0.07)
L_DARK, L_BRANDY, L_WHISKY, L_PALE, L_GREEN, L_RED = (0.03, 0.004, 0.006), (0.3, 0.09, 0.012), (0.5, 0.24, 0.04), (0.8, 0.82, 0.7), (0.1, 0.3, 0.05), (0.3, 0.01, 0.015)
BOTTLES = {
    "gin": (0.039, 0.165, 0.2, 0.0125, 0.265, "round", 0.0, [G_AQUA, CLEAR, G_AQUA], [L_PALE]),
    "port": (0.037, 0.172, 0.212, 0.013, 0.296, "round", 0.03, [G_BLACK, G_OLIVE, G_BLACK], [L_DARK, L_RED]),
    "hock": (0.033, 0.12, 0.268, 0.0118, 0.335, "slope", 0.0, [G_AMBER, G_GREEN], [L_WHISKY, L_PALE]),
    "burgundy": (0.041, 0.128, 0.225, 0.013, 0.295, "slope", 0.0, [G_OLIVE, G_GREEN, G_BLACK], [L_DARK, L_RED]),
    "stone": (0.036, 0.112, 0.142, 0.0135, 0.188, "round", 0.0, None, None),
    "case": (0.037, 0.2, 0.218, 0.0165, 0.248, "round", 0.2, [G_OLIVE, G_BLACK], [L_PALE, L_DARK]),
    "flask": (0.045, 0.108, 0.15, 0.011, 0.192, "round", 0.06, [G_AQUA, G_AMBER, CLEAR], [L_WHISKY, L_BRANDY]),
    "dumpy": (0.052, 0.084, 0.13, 0.014, 0.206, "round", 0.04, [G_BLACK, G_OLIVE], [L_DARK]),
    "champ": (0.043, 0.13, 0.242, 0.0135, 0.31, "slope", 0.0, [G_GREEN, G_OLIVE], [L_PALE]),
    "whisky": (0.036, 0.19, 0.216, 0.0125, 0.286, "round", 0.0, [CLEAR, G_AQUA, G_AMBER], [L_WHISKY, L_BRANDY]),
    "bitters": (0.026, 0.085, 0.106, 0.009, 0.152, "round", 0.0, [G_COBALT, G_AMBER, G_GREEN], [L_DARK, L_GREEN, L_RED]),
}
BKINDS = list(BOTTLES)


GAPS = {}           # what each kind of loose item stands on: lists of (gap in metres) between its lowest point and its support
LAB_CT = {}
LAB_GROUPS = {"gin": ["gin_tom", "gin_dry", "gin_hol", "cordial_lime", "whisky_irl", "cordial_rasp"],
              "port": ["port_crust", "port_vint", "sherry_pale", "sherry_am", "rum_jam", "claret", "rum_dem"],
              "hock": ["hock", "sherry_pale", "cordial_rasp", "gin_hol", "claret"],
              "burgundy": ["claret", "port_vint", "brandy_cog", "rum_jam", "brandy_3", "port_crust"],
              "case": ["gin_dry", "gin_hol", "rum_dem", "gin_tom", "whisky_irl"],
              "flask": ["whisky_hl", "whisky_irl", "brandy_3", "bitters_or", "bitters_gen", "brandy_cog"],
              "dumpy": ["stout_pridham", "stout_th", "gb_cooper", "port_crust", "bitters_gen"],
              "champ": ["champ"],
              "whisky": ["whisky_hl", "whisky_irl", "brandy_cog", "rum_dem", "brandy_3", "gin_tom"],
              "bitters": ["bitters_or", "bitters_gen", "cordial_rasp", "cordial_lime"],
              "stone": ["gb_print"]}


def note_gap(kind, g):
    GAPS.setdefault(kind, []).append(float(g))


def pick_label(kind, br):
    g = LAB_GROUPS[kind]
    LAB_CT[kind] = LAB_CT.get(kind, 0) + 1
    return g[(LAB_CT[kind] * 3 + int(br.integers(2))) % len(g)]


def wax_seal(A, fr, br, rn, h, c):
    """A blob of sealing wax over the cork: dull dark red or black, a pressed seal on top, a chipped rim, a finger dent, runs down the neck."""
    col = [(0.062, 0.006, 0.006), (0.1, 0.011, 0.008), (0.024, 0.021, 0.019), (0.075, 0.006, 0.005), (0.02, 0.04, 0.024)][int(br.choice(5, p=[0.3, 0.25, 0.3, 0.1, 0.05]))]
    top = h + max(c, 0.0) + 0.0035
    zb = h - 0.021 - br.uniform(0.004, 0.016)
    R = rn + 0.0032 + br.uniform(0, 0.0012)
    ad, ac, ph = br.uniform(0, TAU), br.uniform(0, TAU), br.uniform(0, TAU, 2)
    zm = (zb + top) * 0.5

    def mod(th, z):
        k = 1 + 0.03 * np.sin(2 * th + ph[0]) * smooth(z, zb, zb + 0.012) + 0.015 * np.sin(5 * th + ph[1])
        dent = 1 - 0.06 * np.exp(-(((th - ad + PI) % TAU - PI) / 0.5) ** 2 - ((z - zm) / 0.009) ** 2)
        chip = 1 - 0.13 * np.exp(-(((th - ac + PI) % TAU - PI) / 0.22) ** 2) * smooth(z, top - 0.0035, top - 0.0008)
        return k * dent * chip
    prof = [(rn + 0.0008, zb), (rn + 0.0016, zb + 0.0012), (R * 0.97, zb + 0.003), (R, zb + 0.0075), (R * 1.012, zm), (R, top - 0.0065), (R * 0.985, top - 0.003), (R * 0.93, top - 0.0008),
            (R * 0.84, top + 0.0009), (R * 0.76, top + 0.0005), (R * 0.7, top - 0.0013), (0.0005, top - 0.0013)]
    lathe(A, fr, prof, seg=26, mod=mod, mat=K["wax"], col=col)
    lathe(A, fr, [(R * 0.34, top - 0.0013), (R * 0.34, top - 0.0003), (R * 0.46, top - 0.0003), (R * 0.46, top - 0.0013)], seg=18, loop=True, mat=K["wax"], col=col)     # the seal's ring
    lathe(A, fr, [(0.0005, top - 0.0013), (R * 0.11, top - 0.0013), (R * 0.11, top - 0.0003), (0.0005, top - 0.0003)], seg=10, mat=K["wax"], col=col)
    for _ in range(int(br.integers(0, 4))):                               # runs
        a = br.uniform(0, TAU)
        ln = br.uniform(0.007, 0.022)
        zs = np.linspace(zb + 0.004, zb - ln, 8)
        path = fr(np.column_stack([np.full(8, (rn + 0.0015) * math.cos(a)), np.full(8, (rn + 0.0015) * math.sin(a)), zs]))
        rad = fr(np.array([[math.cos(a), math.sin(a), 0.0]]))[0] - fr(np.zeros((1, 3)))[0]
        sweep(A, path, circ(0.0013, 8, 0.0028), up=rad, scale=np.array([1.0, 1.0, 0.9, 0.8, 0.85, 1.25, 0.7, 0.2]), mat=K["wax"], col=col)


def bottle(A, LB, p, rng, kind, rot=0.0, lying=False, nlab=6, label=None, fill=None):
    br = np.random.default_rng(int(rng.integers(2 ** 62)))                # this bottle's own dice: its look does not disturb the shelf layout
    rb, hb, hs, rn, h, style, taper, tints, liqs = BOTTLES[kind]
    k = br.uniform(0.94, 1.06)
    kz = k * br.uniform(0.96, 1.05)
    rb, rn, hb, hs, h = rb * k, rn * (0.5 + 0.5 * k), hb * kz, hs * kz, h * kz
    r0 = rb * (1 - taper)
    outer = [(0.0005, 0.007), (r0 * 0.7, 0.002), (r0 - 0.002, 0.0), (r0, 0.004), (r0 + (rb - r0) * 0.5, hb * 0.5), (rb, hb)]
    for t in (0.2, 0.4, 0.6, 0.8):
        if style == "round":
            outer.append((rn + (rb - rn) * math.cos(t * PI / 2) ** 0.8, hb + (hs - hb) * math.sin(t * PI / 2)))
        else:
            outer.append((rn + (rb - rn) * (1 - t) ** 1.5, hb + (hs - hb) * t))
    lip = 0.003
    outer += [(rn, hs), (rn * 0.96, h - 0.024), (rn + lip, h - 0.021), (rn + lip, h - 0.009), (rn + lip * 0.3, h - 0.004), (rn - 0.001, h)]
    base = None
    if kind == "case":
        base = sqmod(hb * 0.98, hs)
    elif kind == "flask":
        base = flatmod(hb, hs, 0.5)
    wa, wk = br.uniform(0, TAU, 2), br.uniform(0.005, 0.012, 2) * np.array([1.0, 0.4])           # thick, uneven old glass: a slow wobble round and up the body
    zw = 40.0 + 50.0 * br.random()

    def mod(th, z):
        w = 1 + wk[0] * np.sin(2 * th + wa[0]) * smooth(z, 0.01, hb * 0.5) + wk[1] * np.sin(z * zw + wa[1]) * (1 - smooth(z, hs, h))
        return w * base(th, z) if base is not None else w
    p = np.asarray(p, np.float64)
    tilt = (br.normal(0, 0.004), br.normal(0, 0.004))
    ring = np.array([[r0 * math.cos(a), r0 * math.sin(a), 0.0] for a in np.linspace(0, TAU, 12, endpoint=False)])
    if lying:
        A_, B_ = rotz(rot)
        fr = frame(p + Z * (rb * (0.5 if kind == "flask" else 1.0) + 0.0005), B_, Z, A_)
        note_gap("bottle lying", 0.0005)
    else:
        fr = upright(p, rot, tilt)
        lowz = fr(ring)[:, 2].min()
        fr = upright(p + Z * (p[2] - lowz), rot, tilt)                    # stood so that its lowest point just touches what it stands on
        note_gap("bottle", fr(ring)[:, 2].min() - p[2])
    seg = 32
    wall, bottom = 0.0028, 0.012
    rs = np.array([q[0] for q in outer[:-5]])
    zs = np.array([q[1] for q in outer[:-5]])
    c1 = None
    if kind == "stone":
        c1 = [(0.5, 0.36, 0.18), (0.33, 0.2, 0.09), (0.56, 0.47, 0.3)][int(br.integers(3))]
        c2 = (0.6 * br.uniform(0.85, 1.05), 0.54 * br.uniform(0.85, 1.05), 0.42)
        if br.random() < 0.3:
            c1 = c2
        lathe(A, fr, outer[:6], seg=seg, caps=True, mod=mod, mat=K["stone"], col=c2)
        lathe(A, fr, [outer[5]] + outer[6:] + [(0.0005, h)], seg=seg, mod=mod, mat=K["stone"], col=c1)
    else:
        tint = tints[int(br.integers(len(tints)))]
        rad_ = np.array([max(q[0], 0.0005) for q in outer] + [max(r - wall, 0.0005) for r, z in reversed(outer) if z > bottom + 1e-6] + [0.0005, 0.0005])
        half_girth = float((rad_ * 2 * math.sin(PI / seg) * seg).mean()) / 2          # V at the opposite moulding seam
        shell(A, fr, outer, wall, bottom, seg=seg, mod=mod, mat=K["glass"], col=tint, tone=half_girth, uvjit=False)
        f = br.choice([0.0, 0.12, 0.3, 0.5, 0.7, 0.85, 0.95], p=[0.1, 0.08, 0.14, 0.18, 0.2, 0.18, 0.12]) if fill is None else fill
        if f > 0 and not lying:
            zl = bottom + 0.002 + f * (hs - bottom) * br.uniform(0.9, 1.0)
            zz = np.linspace(bottom + 0.0008, zl, 7)
            rr = np.maximum(np.interp(zz, zs, rs) - wall - 0.0003, 0.001)
            lq = liqs[int(br.integers(len(liqs)))]
            lathe(A, fr, [(0.0005, zz[0])] + list(zip(rr, zz)) + [(rr[-1] * 0.6, zl - 0.0006), (0.0005, zl - 0.0009)], seg=seg, mod=mod, mat=K["liquid"], col=lq)
        for _ in range(int(br.integers(2, 6))):                                  # seeds: bubbles caught in the glass
            zq, aq = hb * br.uniform(0.05, 0.95), br.uniform(0, TAU)
            rq = float(np.interp(zq, zs, rs)) - wall * 0.5
            o = fr(np.array([[rq * math.cos(aq), rq * math.sin(aq), zq]]))[0]
            lathe(A, upright(o), [(0.0001, -0.0007), (0.0004, -0.0003), (0.00055, 0.0), (0.0004, 0.0006), (0.0001, 0.0012)], seg=6, mat=K["glass"], col=CLEAR)
    # closure: wax, cork (plain, half drawn), lead foil, or a champagne cage
    cp = br.random()
    cc = br.uniform(-0.003, 0.012)
    rc = rn - wall + 0.0004
    if kind == "champ":
        cc = 0.0
    elif cp >= 0.38 and cp < 0.62:
        cc = br.uniform(-0.002, 0.006)
    elif cp >= 0.62 and cp < 0.8:
        cc = br.uniform(0.012, 0.026)                                          # half drawn
    ck = tuple(np.array([0.46, 0.33, 0.19]) * br.uniform(0.75, 1.15))
    if cp < 0.8 or kind == "champ":
        lathe(A, fr, [(0.0005, h - 0.02), (rc, h - 0.02), (rc * 1.01, h + cc * 0.5), (rc * (1.0 if cc < 0.012 else 0.94), h + cc), (rc * 0.9, h + cc + 0.0012), (0.0005, h + cc + 0.0008)], seg=12,
              mod=lambda th, z: 1 + 0.05 * np.sin(5 * th + 0.7) * smooth(z, h + cc - 0.003, h + cc + 0.002), mat=K["cork"], col=ck)
    if kind == "champ":
        zt = h + 0.012
        lathe(A, fr, [(rn * 0.98 + 0.001, h - 0.075), (rn + lip + 0.0008, h - 0.07), (rn + lip + 0.0014, h - 0.03), (rn + lip + 0.001, h - 0.012), (rn * 0.7, h + 0.002),
                      (0.0005, h + 0.003)], seg=20, mod=lambda th, z: 1 + 0.02 * np.sin(8 * th) * (z > h - 0.02), mat=K["brass"], wear=br.uniform(0.0, 0.3))
        Rw = rn + lip + 0.0026
        for zr in (h - 0.026, h - 0.012):
            th_ = np.linspace(0, TAU, 14, endpoint=False)
            sweep(A, fr(np.column_stack([Rw * np.cos(th_), Rw * np.sin(th_), np.full(14, zr)])), circ(0.0007, 5), closed=True, mat=K["iron"])
    elif cp < 0.38:
        wax_seal(A, fr, br, rn, h, cc)
    elif cp >= 0.8:
        zb = h - 0.021 - br.uniform(0.004, 0.02)
        top = h + 0.0035
        lathe(A, fr, [(rn * 0.98 + 0.001, zb), (rn + lip + 0.0008, zb + 0.004), (rn + lip + 0.0008, h - 0.008), (rn + lip + 0.0004, h + 0.0005), (rn * 0.7, top), (0.0005, top + 0.0005)], seg=24,
              mod=lambda th, z: 1 + 0.05 * np.sin(14 * th + 0.4) * (1 - smooth(z, zb, zb + 0.014)) + 0.02 * np.sin(3 * th + 1.7), mat=K["lead"], wear=br.uniform(0.0, 0.5))
    # paper label: a curved patch standing a hair proud of the glass; always a printed design, never blank
    q = br.random() if label is None else (1.0 if label else 0.0)
    if q > 0.06 and LB is not None and not lying or (lying and LB is not None and q > 0.06):
        key = pick_label(kind, br)
        ar = LAB_AR[key]
        z0 = hb * br.uniform(0.17, 0.3)
        half = min(0.034, rb * 0.85) / rb * br.uniform(0.8, 1.0)
        if kind == "case":
            half = 0.62
        wdt = 2 * half * rb
        z1 = min(z0 + wdt / ar, hb * 0.94)
        z0 = min(z0, z1 - 0.03)
        nc = 13
        ph = np.linspace(-half, half, nc) + (br.normal(0, 0.2) if kind not in ("case", "flask") else 0.0)
        slope = br.normal(0, 0.003)                                                  # hung a little crooked
        nr = 9
        tt = np.linspace(0.0, 1.0, nr)[:, None]
        zrow = z0 + (z1 - z0) * tt + slope * np.linspace(-1, 1, nc)[None, :]
        rr = np.interp(zrow, zs, rs)
        rr = rr * mod(ph[None, :], zrow) + 0.0007                                   # rows follow the wobbling glass, so nothing pokes through the paper
        Pg = fr(np.stack([rr * np.cos(ph)[None, :], rr * np.sin(ph)[None, :], zrow], -1).reshape(-1, 3)).reshape(nr, nc, 3)
        uv = np.stack([np.broadcast_to(np.linspace(0, 1, nc), (nr, nc)), np.broadcast_to(tt, (nr, nc))], -1)
        LB.grid(Pg, uv=uv, mat=1 + LAB_KEYS.index(key))
        note_gap("label to glass", 0.0007)
    return h, rb


def coin(A, p, rng, kind=None):
    kind = kind or ("copper" if rng.random() < 0.75 else "silvercoin")
    r = 0.0155 if kind == "copper" else rng.choice([0.0095, 0.012])
    fr = upright(p, rng.uniform(0, TAU), (rng.normal(0, 0.02), rng.normal(0, 0.02)))
    lathe(A, fr, [(r, 0.0), (r, 0.0016), (r - 0.0012, 0.0019), (r - 0.0016, 0.0014), (0.0005, 0.0015)], seg=14, mat=K[kind], wear=rng.uniform(0, 0.6))


def jug(A, p, rng, rot=0.0, col=(0.62, 0.5, 0.33), col2=(0.25, 0.12, 0.05), s=1.0):
    """An earthenware water jug: lathed body with wall thickness, pulled lip, strap handle."""
    h = 0.24 * s
    outer = [(0.0005, 0.005), (0.05 * s, 0.0), (0.055 * s, 0.004), (0.075 * s, 0.05 * s), (0.083 * s, 0.1 * s), (0.074 * s, 0.155 * s), (0.05 * s, 0.195 * s),
             (0.046 * s, 0.215 * s), (0.052 * s, 0.235 * s), (0.054 * s, h)]
    fr = upright(p, rot)

    def lipmod(th, z):
        return 1 + 0.32 * np.exp(-(((th + PI) % TAU - PI) / 0.35) ** 2) * smooth(z, 0.2 * s, h)
    n = len(outer)
    shell(A, fr, outer, 0.006, 0.014, seg=28, mod=lipmod, mat=K["stone"], col=col)
    hp = chaikin([(-0.05 * s, 0, 0.225 * s), (-0.085 * s, 0, 0.235 * s), (-0.115 * s, 0, 0.17 * s), (-0.1 * s, 0, 0.09 * s), (-0.079 * s, 0, 0.075 * s)], 2)
    sweep(A, fr(hp), circ(0.011 * s, 8, 0.006 * s), up=axes(fr)[2], mat=K["stone"], col=col)
    return h


def bucket(A, p, rng, r0=0.1, r1=0.125, h=0.26, water=None):
    """A coopered wooden pail: tapering staves bowed a little, set in a croze in the bottom, a rim of stave ends, three flat iron hoops lapped and riveted, two
    iron ears carrying the bail."""
    fr = upright(p, rng.uniform(0, TAU))
    note_gap("bucket", 0.0)
    n = 14
    rim = r1 - 0.0
    for i in range(n):                                                    # staves
        a0, a1 = i * TAU / n + 0.004, (i + 1) * TAU / n - 0.004
        am = (a0 + a1) / 2
        rings = []
        for t in np.linspace(0.0, 1.0, 6):
            z = t * (h + rng.uniform(-0.003, 0.003) * t)
            r = r0 + (r1 - r0) * t + 0.004 * math.sin(t * PI)              # a slight belly
            ro, ri = r, r - 0.011
            rings.append([(ro * math.cos(a), ro * math.sin(a), z) for a in (a0, am, a1)] + [(ri * math.cos(a), ri * math.sin(a), z) for a in (a1, am, a0)])
        A.tube(fr(np.array(rings)), mat=K["dealwet"], tone=rng.uniform(0.42, 0.6), wear=rng.uniform(0.2, 0.9))
    lathe(A, fr, [(0.0005, 0.012), (r0 - 0.008, 0.012), (r0 - 0.008, 0.024), (0.0005, 0.024)], seg=n, mat=K["dealwet"], wear=0.8, tone=0.5)
    for zc, wdt in ((h * 0.1, 0.02), (h * 0.5, 0.017), (h * 0.9, 0.02)):  # hoops: flat bands, each lapped over itself with two rivets
        r = r0 + (r1 - r0) * zc / h + 0.004 * math.sin(zc / h * PI) + 0.0006
        al = rng.uniform(0, TAU)
        lathe(A, fr, [(r, zc - wdt / 2), (r + 0.0034, zc - wdt / 2 + 0.0008), (r + 0.0034, zc + wdt / 2 - 0.0008), (r, zc + wdt / 2)], seg=48, loop=True, mat=K["iron"],
              mod=lambda th, z, r=r, al=al: 1 + 0.0032 / r * smooth(0.22 - np.abs((th - al + PI) % TAU - PI), 0.0, 0.03))      # the lap
        for da in (0.03, 0.17):
            ox = fr(np.array([[(r + 0.0075) * math.cos(al + da), (r + 0.0075) * math.sin(al + da), zc]]))[0]
            lathe(A, upright(ox), [(0.0005, 0.0023), (0.0028, 0.0018), (0.0033, 0.0), (0.0028, -0.0018), (0.0005, -0.0023)], seg=7, mat=K["iron"])
    for sg in (-1, 1):                                                    # the ears
        box(A, fr, sg * (r1 + 0.0035) - 0.0025, sg * (r1 + 0.0035) + 0.0025, -0.016, 0.016, h - 0.052, h - 0.012, mat=K["iron"])
    th = np.linspace(0, PI, 15)
    tl = rng.uniform(0.5, 1.2)
    path = np.column_stack([(r1 + 0.008) * np.cos(th), (r1 + 0.008) * np.sin(th) * math.cos(tl) * 0.9, h - 0.03 + (r1 + 0.008) * np.sin(th) * math.sin(tl) * 0.9])
    sweep(A, fr(path), circ(0.0035, 6), mat=K["iron"])
    if water is not None:
        lathe(A, fr, [(0.0005, 0.027), (r0 - 0.012, 0.027), (r0 + (r1 - r0) * water - 0.0125, h * water), (0.0005, h * water)], seg=n, mat=K["liquid"], col=(0.09, 0.08, 0.06))
    return h


def cloth_drape(C, o, along, down_dir, w, top_len, hang, rng, col=(0.62, 0.58, 0.5), edge_r=0.014, stripe=True):
    """A bar towel lying on a top and hanging over its edge: folds deepen down the hang."""
    along = np.asarray(along, np.float64)
    out = np.asarray(down_dir, np.float64)
    nu, nv = 22, 40
    us = np.linspace(-w / 2, w / 2, nu)
    L = top_len + hang
    ts = np.linspace(0, L, nv)
    ph = rng.uniform(0, TAU, 3)
    P = np.zeros((nv, nu, 3))
    skew = rng.uniform(-0.25, 0.25)
    for j, t in enumerate(ts):
        tt = t + skew * us
        for i, u in enumerate(us):
            t_ = tt[i]
            if t_ < top_len:
                q = out * (t_ - top_len) + Z * (0.003 + 0.007 * math.sin(31 * u + ph[0]) ** 2 * math.sin(19 * t_ + ph[1]) ** 2 + 0.004 * math.sin(55 * u + 23 * t_))
            else:
                dd = t_ - top_len
                arc = min(dd, edge_r * PI / 2)
                a = arc / edge_r
                q = out * (edge_r * math.sin(a)) + Z * (0.0025 - edge_r * (1 - math.cos(a))) - Z * max(dd - edge_r * PI / 2, 0.0)
                k = smooth(dd, 0.01, hang * 0.8)
                fold = 0.014 * k * math.sin(u / w * TAU * 2.3 + ph[2]) + 0.006 * k * math.sin(u / w * TAU * 5.1 + ph[0])
                q = q + out * (edge_r * 0.15 + fold + 0.004 * k)
            P[j, i] = np.asarray(o) + along * (u * (1 - 0.1 * smooth(t_ - top_len, 0, hang))) + q
    c = np.asarray(col) * rng.uniform(0.8, 1.05)
    C.grid(P, col=c)
    if stripe:
        for uu in (-w * 0.36, w * 0.36):
            i0 = int(np.argmin(np.abs(us - uu)))
            C.grid(P[:, i0:i0 + 2] + Z * 0.0012 + out * 0.0012, col=(0.3, 0.06, 0.05))


def cloth_heap(C, p, rng, sx=0.26, sy=0.2, col=(0.6, 0.56, 0.48)):
    """A crumpled cloth lying on a surface: a folded height field."""
    n = 26
    u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij")
    a = rng.uniform(0, TAU)
    ph = rng.uniform(0, TAU, 4)
    hgt = 0.004 + 0.016 * np.abs(np.sin(3.1 * u + 1.3 * v + ph[0])) * np.exp(-(u * u + v * v) * 0.8) + 0.008 * np.sin(5 * v - 2 * u + ph[1]) ** 2 + 0.005 * np.sin(9 * u + ph[2]) * np.sin(7 * v + ph[3])
    edge = np.maximum(np.abs(u), np.abs(v))
    hgt = hgt * (1 - smooth(edge, 0.75, 1.0)) + 0.0015
    ca, sa = math.cos(a), math.sin(a)
    x = u * sx / 2 * (1 + 0.08 * np.sin(4 * v + ph[1]))
    y = v * sy / 2 * (1 + 0.08 * np.sin(3 * u + ph[2]))
    P = np.stack([p[0] + ca * x - sa * y, p[1] + sa * x + ca * y, p[2] + hgt], -1)
    C.grid(P, col=np.asarray(col) * rng.uniform(0.75, 1.05))


def film(A, p, rng, rx, ry, z0=-0.006, z1=0.0008, mat=None, col=(1, 1, 1), n=40, on_top=False):
    """A puddle: an irregular thin blob (its underside sunk so it never floats over uneven boards).
    on_top: spilt liquid lying on the counter's own boards, as a lens under a millimetre thick that follows each board's real height and
    meets it at a low, rounded edge (a flat slab 1 to 2 mm proud of uneven boards had a steep wall that caught the light as torn white patches)."""
    th = np.arange(n) * TAU / n
    ph = rng.uniform(0, TAU, 4)
    r = 1 + 0.22 * np.sin(2 * th + ph[0]) + 0.16 * np.sin(3 * th + ph[1]) + 0.1 * np.sin(5 * th + ph[2]) + 0.06 * np.sin(8 * th + ph[3])
    if on_top:
        r = 1 + 0.2 * np.sin(2 * th + ph[0]) + 0.12 * np.sin(3 * th + ph[1]) + 0.04 * np.sin(5 * th + ph[2])       # a beer puddle's outline is round and soft
    a = rng.uniform(0, TAU)
    x, y = rx * r * np.cos(th), ry * r * np.sin(th)
    ring = np.column_stack([p[0] + math.cos(a) * x - math.sin(a) * y, p[1] + math.sin(a) * x + math.cos(a) * y])
    c = ring.mean(0)
    if on_top:
        prof = ((0.995, -0.0008), (1.0, 0.0001), (0.985, 0.00026), (0.93, 0.00046), (0.78, 0.00064), (0.5, 0.00076), (0.2, 0.00082), (0.02, 0.00084))
        rings = []
        for s_, h_ in prof:
            xy = c + (ring - c) * s_
            rings.append(np.column_stack([xy, np.array([top_z(x_, y_) for x_, y_ in xy]) + h_]))
        A.tube(np.array(rings), mat=K["liquid"] if mat is None else mat, col=col)
        return
    rings = [np.column_stack([c + (ring - c) * s, np.full(n, z)]) for s, z in ((0.98, z0), (1.0, z1 - 0.0005), (0.985, z1), (0.5, z1 + 0.0003), (0.02, z1 + 0.0003))]
    A.tube(np.array(rings), mat=K["liquid"] if mat is None else mat, col=col)


_FONT = [None]


def font():
    if _FONT[0] is None:
        cands = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / f for f in ("ROCKB.TTF", "ROCK.TTF", "BOOKOSB.TTF", "georgiab.ttf", "timesbd.ttf")]
        cands += [Path(q) for q in ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
                                    "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf")]
        for pth in cands:
            if pth.exists():
                try:
                    _FONT[0] = bpy.data.fonts.load(str(pth), check_existing=True)
                    break
                except Exception:
                    pass
        if _FONT[0] is None:
            _FONT[0] = False
    return _FONT[0] or None


def text_obj(col, name, body, size, depth, mat, o, ex, ey, bevel=0.0, bend=None, colr=None, space=1.0, align="CENTER", plain=False):
    """Real raised letters: a font curve turned into a mesh. ex, ey: world directions of the text's x and up; it faces ex x ey."""
    cu = bpy.data.curves.new(DP + name + "_cu", "FONT")
    cu.body, cu.size, cu.extrude, cu.bevel_depth, cu.bevel_resolution = body, size, depth / 2, bevel, 1
    cu.align_x, cu.resolution_u, cu.space_character = align, 3, space
    f = None if plain else font()
    if f:
        cu.font = f
    tmp = bpy.data.objects.new(PRE + name + "_tmp", cu)
    col.objects.link(tmp)
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg), depsgraph=dg)
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    me.name = DP + name
    n = len(me.vertices)
    co = np.zeros(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    co[:, 2] += depth / 2 + bevel
    ex, ey = np.asarray(ex, np.float64), np.asarray(ey, np.float64)
    ez = np.cross(ex, ey)
    if bend:                                                             # wrap round a vertical cylinder of radius bend whose axis is behind o
        a = co[:, 0] / bend
        r = bend + co[:, 2]
        w = np.outer(r * np.sin(a), ex) + np.outer(co[:, 1], ey) + np.outer(r * np.cos(a) - bend, ez)
    else:
        w = co @ np.array([ex, ey, ez])
    me.vertices.foreach_set("co", (w + np.asarray(o, np.float64)).ravel())
    c = np.asarray(colr if colr is not None else (1, 1, 1), np.float64)
    at = me.attributes.new("p2col", "FLOAT_COLOR", "POINT")
    at.data.foreach_set("color", np.tile(np.append(c, 1.0), n))
    me.materials.clear()
    me.materials.append(mat)
    me.update()
    ob = bpy.data.objects.new(PRE + name, me)
    col.objects.link(ob)
    return ob


# ====================================================================================================== joinery pieces
def vbox(F, run, sa, sb, d0, d1, z0, z1, ma=0.0, mb=0.0, **kw):
    """Upright member (grain up); its ends in s may lean with depth for a mitred corner."""
    poly = [(sa - ma * d0, d0), (sb + mb * d0, d0), (sb + mb * d1, d1), (sa - ma * d1, d1)]
    F.tube(run.fz(np.array([[(s, d, z) for s, d in poly] for z in (z0, z1)])), **kw)


def hbox(F, run, d0, d1, z0, z1, sa, sb, ma=0.0, mb=0.0, **kw):
    """Member lying along the run (grain along s), mitred at its ends."""
    mould(F, run.fs, [(d0, z0), (d1, z0), (d1, z1), (d0, z1)], sa - ma * d0, sb + mb * d0, ma, mb, **kw)


def frame4(F, run, sa, sb, za, zb, sec, **kw):
    """Four mitred lengths of moulding round an opening. sec: (a across, from the frame side towards the opening; b = d)."""
    sec = np.asarray(sec, np.float64)
    e = -sec[:, 0].min()
    for o, A, g0, g1 in ((run.at(0, 0, za), Z, sa - e, sb + e), (run.at(0, 0, zb), -Z, sa - e, sb + e)):
        mould(F, frame(o, A, run.N, run.S), sec, g0, g1, -1.0, -1.0, **kw)
    for o, A in ((run.at(sa, 0, 0), run.S), (run.at(sb, 0, 0), -run.S)):
        mould(F, frame(o, A, run.N, Z), sec, za - e, zb + e, -1.0, -1.0, **kw)


def raised(P, run, sa, sb, za, zb, d0, d1, rise, m, **kw):
    """A raised-and-fielded panel: thin at the edges where it sits in the groove, bevelled up to a flat field."""
    rings = []
    for z, f in ((za, 0.0), (za + m, 1.0), (zb - m, 1.0), (zb, 0.0)):
        rings.append([(sa, d0, z), (sb, d0, z), (sb, d1, z), (sb - m, d1 + f * rise, z), (sa + m, d1 + f * rise, z), (sa, d1, z)])
    P.tube(run.fz(np.array(rings)), **kw)


def bol_sec(df, depth, w=0.03):
    k = w / 0.03
    return [(-0.008 * k, df), (-0.008 * k, df + 0.006 * k), (-0.002 * k, df + 0.012 * k), (0.008 * k, df + 0.013 * k), (0.016 * k, df + 0.006 * k),
            (0.022 * k, df - depth * 0.45), (0.022 * k, df - depth), (0.0, df - depth)]


def framed(F, P, run, s0, s1, z0, z1, d0=0.0, t=0.022, stile=0.06, rail_b=0.1, rail_t=0.08, mun=0, bol=0.03, zone=0.0, m0=0.0, m1=0.0,
           special=None, pmat=0, fmat=0):
    """Frame-and-panel: stiles, rails, muntins, raised panels in the grooves, bolection mouldings mitred round each panel."""
    kw = dict(zone=zone, mat=fmat)
    vbox(F, run, s0, s0 + stile, d0, d0 + t, z0, z1, ma=m0, **kw)
    vbox(F, run, s1 - stile, s1, d0, d0 + t, z0, z1, mb=m1, **kw)
    hbox(F, run, d0, d0 + t, z0, z0 + rail_b, s0 + stile, s1 - stile, **kw)
    hbox(F, run, d0, d0 + t, z1 - rail_t, z1, s0 + stile, s1 - stile, **kw)
    mw = stile * 0.9
    pw = (s1 - s0 - 2 * stile - mun * mw) / (mun + 1)
    pz0, pz1 = z0 + rail_b, z1 - rail_t
    for i in range(mun + 1):
        a = s0 + stile + i * (pw + mw)
        b = a + pw
        if i < mun:
            vbox(F, run, b, b + mw, d0, d0 + t, pz0, pz1, **kw)
        dp = t * 0.6
        raised(P, run, a - 0.006, b + 0.006, pz0 - 0.006, pz1 + 0.006, d0 + t - dp - 0.006, d0 + t - dp, dp * 0.75, min(0.05, pw * 0.22, (pz1 - pz0) * 0.22),
               zone=zone, mat=pmat)
        if bol:
            sec = bol_sec(d0 + t, dp, bol)
            e = 0.008 * bol / 0.03
            sides = [(run.at(0, 0, pz0), Z, run.S, a - e, b + e), (run.at(0, 0, pz1), -Z, run.S, a - e, b + e),
                     (run.at(a, 0, 0), run.S, Z, pz0 - e, pz1 + e), (run.at(b, 0, 0), -run.S, Z, pz0 - e, pz1 + e)]
            for j, (o, A, G, g0, g1) in enumerate(sides):
                if special == "miss" and i == 0 and j == 0:
                    continue                                              # a length of moulding gone: the bare groove shows
                odd = special == "odd" and i == mun and j == 2
                mould(F, frame(o, A, run.N, G), sec, g0, g1, -1.0, -1.0, zone=zone, mat=1 if odd else fmat, tone=0.95 if odd else None)


PLINTH = [(0.0, -SINK), (0.05, -SINK), (0.05, 0.165), (0.044, 0.178), (0.044, 0.19), (0.036, 0.2), (0.03, 0.216), (0.024, 0.24), (0.0, 0.24)]
T22 = math.tan(PI / 8)


def pilaster(F, run, p, L, ma=0.0, mb=0.0, zone=1.0):
    kw = dict(zone=zone)

    def vb(h, d1, z0, z1):
        a, b = p - h, p + h
        vbox(F, run, max(a, 0.0), min(b, L), 0.0, d1, z0, z1, ma=ma if a <= 0.0 else 0.0, mb=mb if b >= L else 0.0, **kw)
    vb(0.08, 0.07, -SINK, 0.255)
    vb(0.074, 0.062, 0.255, 0.283)
    vb(0.07, 0.045, 0.24, 0.862)
    vb(0.08, 0.058, 0.862, 0.895)
    hr = [(0.013 * math.cos(t), 0.011 * math.sin(t)) for t in np.linspace(0, PI, 8)]
    for k in (-1, 0, 1):                                                  # three reeds down the shaft
        mould(F, frame(run.at(p + k * 0.034, 0.0445, 0), run.S, run.N, Z), hr, 0.335 + abs(k) * 0.02, 0.8 - abs(k) * 0.02, **kw)
    ctrl = [(0.028, 0.895), (0.045, 0.903), (0.046, 0.928), (0.031, 0.948), (0.032, 0.982), (0.052, 0.998), (0.071, 1.016), (0.074, 1.04), (0.07, 1.058)]
    curve = chaikin(ctrl, 2)
    poly = np.vstack([[(0.0, 0.895)], curve, [(0.0, 1.058)]])
    slab(F, frame(run.at(p, 0, 0), run.N, Z, run.S), poly, -0.05, 0.05, grain=(0.0, 1.0), **kw)      # the console
    for sgn in (-1, 1):
        for (d, z, r) in ((0.05, 1.03, 0.023), (0.034, 0.92, 0.0125)):
            lathe(F, frame(run.at(p + sgn * 0.05, d, z), run.N, Z, sgn * run.S), [(r, -0.001), (r, 0.004), (r * 0.78, 0.0065), (r * 0.62, 0.004), (r * 0.42, 0.0075), (0.0005, 0.0085)],
                  seg=14, **kw)
    for k in (-0.03, 0.0, 0.03):
        sweep(F, [run.at(p + k, d + 0.001, z) for d, z in curve[2:-2]], circ(0.0065, 6), up=run.S, **kw)


def front_run(F, P, run, L, pils, m0=0.0, m1=0.0, specials=None, zone=1.0):
    """A run of counter front: backing board, plinth, frame-and-panel bays between pilasters, frieze rail and bead."""
    kw = dict(zone=zone)
    hbox(F, run, -0.022, 0.0, -SINK, 1.06, 0.0, L, mat=1, wear=0.3)
    pw = 0.14
    edges = [0.0] + sum([[p - pw / 2, p + pw / 2] for p in pils], []) + [L]
    bays = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2) if edges[i + 1] - edges[i] > 0.01]
    bead = [(0.028, 0.944), (0.034, 0.947), (0.037, 0.953), (0.034, 0.959), (0.028, 0.962)]
    for i, (a, b) in enumerate(bays):
        ma, mb = (m0 if a <= 0.0 else 0.0), (m1 if b >= L else 0.0)
        if b - a < 0.25:
            vbox(F, run, a, b, 0.0, 0.022, 0.24, 0.95, ma=ma, mb=mb, **kw)
        else:
            framed(F, P, run, a, b, 0.24, 0.95, 0.0, 0.022, stile=0.065, rail_b=0.105, rail_t=0.085, mun=1 if b - a > 0.7 else 0, zone=zone, m0=ma, m1=mb,
                   special=(specials or {}).get(i))
        mould(F, run.fs, PLINTH, a, b, ma, mb, cuts=2, **kw)
        hbox(F, run, 0.0, 0.028, 0.95, 1.06, a, b, ma, mb, **kw)
        mould(F, run.fs, [(0.0, 0.944)] + bead + [(0.0, 0.962)], a, b, ma, mb, **kw)
    for p in pils:
        pilaster(F, run, p, L, m0, m1, zone)


def door(F, P, B, run, w, z0, z1, rng, knob=True, zone=0.5, bol=0.02):
    """A panelled cupboard door in its own (possibly swung) run: s from the hinge, d out of its face."""
    framed(F, P, run, 0.0, w, z0, z1, 0.0, 0.02, stile=0.058, rail_b=0.066, rail_t=0.06, mun=0, bol=bol, zone=zone)
    for z in (z0 + 0.09, z1 - 0.09):
        lathe(B, frame(run.at(-0.001, 0.016, z - 0.03), run.S, run.N, Z), [(0.0052, 0.0), (0.0052, 0.06), (0.0035, 0.064), (0.0005, 0.065)], seg=8, mat=K["brass"])
    if knob:
        zk = z0 + (z1 - z0) * 0.56
        lathe(B, frame(run.at(w - 0.03, 0.02, zk), run.S, Z, run.N), [(0.012, 0.0), (0.012, 0.002), (0.005, 0.004), (0.0045, 0.012), (0.011, 0.018), (0.013, 0.025), (0.009, 0.031), (0.0005, 0.033)],
              seg=14, mat=K["brass"], wear=rng.uniform(0.5, 1.0))
        slab(B, frame(run.at(w - 0.03, 0.02, zk - 0.075), run.S, Z, run.N), [(-0.007, 0.0), (0.007, 0.0), (0.007, 0.028), (0.0, 0.034), (-0.007, 0.028)], 0.0, 0.0015,
             mat=K["brass"])


def swung(run, s_h, d, ang, side=1):
    """The run of a door hinged at (s_h, d) on `run`, opening outward by ang; side=-1 hinges on the right."""
    S = side * run.S
    return Run(run.at(s_h, d, 0), math.cos(ang) * S + math.sin(ang) * run.N, -math.sin(ang) * S + math.cos(ang) * run.N)


def drawer(F, P, B, run, sa, sb, z0, z1, d, rng, out=0.0, zone=0.5, C=None):
    r = Run(run.at(sa, d + out, 0), run.S, run.N)
    w = sb - sa
    framed(F, P, r, 0.0, w, z0, z1, 0.0, 0.02, stile=0.034, rail_b=0.03, rail_t=0.03, mun=0, bol=0.014, zone=zone)
    for sx in ((w * 0.5,) if w < 0.4 else (w * 0.25, w * 0.75)):
        hp = chaikin([(sx - 0.035, 0.02, 0), (sx - 0.035, 0.036, -0.004), (sx, 0.04, -0.012), (sx + 0.035, 0.036, -0.004), (sx + 0.035, 0.02, 0)], 2)
        zc = (z0 + z1) / 2 + 0.004
        sweep(B, [r.at(s_, d_, zc + z_) for s_, d_, z_ in hp], circ(0.0038, 6), up=Z, mat=K["brass"], wear=rng.uniform(0.3, 1.0))
        for e in (-0.035, 0.035):
            lathe(B, frame(r.at(sx + e, 0.02, zc), r.S, Z, r.N), [(0.011, 0.0), (0.011, 0.002), (0.006, 0.0045), (0.0005, 0.005)], seg=10, mat=K["brass"])
    if out > 0.0 and C is not None:                                       # the drawer box behind its front
        for s_ in (0.004, w - 0.016):
            box(C, r.fd, s_, s_ + 0.012, z0 + 0.012, z1 - 0.012, -0.36, 0.0, wear=0.4)
        box(C, r.fd, 0.004, w - 0.004, z0 + 0.012, z0 + 0.022, -0.36, 0.0, wear=0.4)
        box(C, r.fs, -0.36, -0.348, z0 + 0.012, z1 - 0.012, 0.004, w - 0.004, wear=0.4)
    return r


# ====================================================================================================== the counter
CANT = 0.18
Y_S = -4.6            # south end of the west arm
X_E = 5.97            # the north arm stops a hair short of the east wall finishes
ENG_X = 2.96
PART_Y = [-3.55, -2.45, -1.35, -0.05, 0.87]
PART_X = [4.2, 5.1]


def counter(col, sp, M):
    F = Asm(11, [M["mahog"], M["deal"]])
    P = Asm(12, [M["mahog"]])
    T = Asm(13, [M["top"]])
    C = Asm(14, [M["deal"], M["mahog"]])
    BX, BY = sp.BX, sp.BY
    c = CANT
    q = math.sqrt(0.5)
    west = Run((BX, Y_S, 0), Y, -X)
    cant = Run((BX, BY - c, 0), (q, q, 0), (-q, q, 0))
    north = Run((BX + c, BY, 0), X, Y)
    south = Run((BX + 0.7, Y_S, 0), -X, -Y)
    Lw, Lc, Ln = BY - c - Y_S, c / q, X_E - BX - c
    front_run(F, P, west, Lw, [0.07, 1.06, 2.05, 3.04, 4.03, 5.03], 1.0, T22, {1: "odd", 3: "miss"})
    front_run(F, P, cant, Lc, [Lc / 2], T22, T22)
    front_run(F, P, north, Ln, [1.0, 2.05, 3.1], T22, 0.0)
    front_run(F, P, south, 0.7, [0.07, 0.63], 0.0, 1.0)

    # ---- top: boards with joints, a moulded nosing mitred round the public edge, notches for the drip troughs
    I3 = frame((0, 0, 0), X, Y, Z)
    g = 0.0005
    z0, z1 = 1.06, 1.12
    ya = BX - 0.05 + (BY - c - BX + 0.05 * 2 * q)            # where the board edge x = BX - 0.05 meets the cant
    xb = (BY + 0.05) - (BY - c - BX + 0.05 * 2 * q)
    xw, xs_ = BX - 0.05, [BX - 0.05, 2.81, 3.07, 3.33]
    ys, yn = Y_S - 0.05, BY + 0.05

    TOP_BOARDS.clear()

    def board(x0, x1, y0, y1, grain, poly=None):
        poly = poly or [(x0 + g, y0 + g), (x1 - g, y0 + g), (x1 - g, y1 - g), (x0 + g, y1 - g)]
        za = z0 + T.rng.uniform(-0.0006, 0.0006)
        zb = z1 + T.rng.uniform(-0.0008, 0.0004)
        pa = np.asarray(poly, np.float64)
        TOP_BOARDS.append((pa[:, 0].min(), pa[:, 0].max(), pa[:, 1].min(), pa[:, 1].max(), zb))
        slab(T, I3, poly, za, zb, grain=grain, wear=T.rng.uniform(0, 0.25))
    board(xs_[0], xs_[1], ys, -1.9, (0, 1))
    board(0, 0, 0, 0, (0, 1), [(xs_[0] + g, -1.9 + g), (xs_[1] - g, -1.9 + g), (xs_[1] - g, yn - g), (xb, yn - g), (xs_[0] + g, ya)])
    for a, b in ((ys, -3.2), (-3.2, 0.25), (0.25, yn)):
        board(xs_[1], xs_[2], a, b, (0, 1))
    e1, e2 = sp.BEER_ENGINES[0][1], sp.BEER_ENGINES[1][1]
    hw = 0.325
    for a, b in ((ys, e1 - hw), (e1 + hw, e2 - hw), (e2 + hw, yn)):
        board(xs_[2], xs_[3], a, b, (0, 1))
    for e in (e1, e2):
        board(xs_[2], 3.09, e - hw, e + hw, (0, 1))
        board(3.272, xs_[3], e - hw, e + hw, (0, 1))
    yy = [BY - 0.73, 1.13, 1.39, yn]
    for i, cuts in enumerate(([4.55], [3.95, 5.2], [4.9])):
        xx = [xs_[3]] + cuts + [X_E]
        for a, b in zip(xx[:-1], xx[1:]):
            board(a, b, yy[i], yy[i + 1], (1, 0))
    nose = [(0.0, 1.06), (0.012, 1.06), (0.016, 1.068), (0.024, 1.071), (0.03, 1.081), (0.032, 1.094), (0.029, 1.108), (0.02, 1.118), (0.0, 1.1205)]
    Q = [(xs_[3], ys), (xw, ys), (xw, -1.55), (xw, ya), (xb, yn), (4.35, yn), (X_E, yn)]
    mit = [0.0, 1.0, 0.0, T22, T22, 0.0, 0.0]
    for i in range(len(Q) - 1):
        a, b = np.array([*Q[i], 0.0]), np.array([*Q[i + 1], 0.0])
        S = (b - a) / np.linalg.norm(b - a)
        N = np.array([S[1], -S[0], 0.0])
        if N @ (np.array([4.0, -1.5, 0.0]) - a) > 0:
            N = -N
        mould(T, frame(a, N, Z, S), nose, 0.0, np.linalg.norm(b - a), mit[i], mit[i + 1], cuts=3, wear=lambda v: 0.25 + 0.5 * smooth(v[:, 2], 1.09, 1.12))

    # ---- staff side: an open carcase of uprights and shelves
    fzv = frame((0, 0, 0), X, Y, Z)       # (x, y, z) grain up
    fy = frame((0, 0, 0), X, Z, Y)        # (x, z, y) grain along y
    fx = frame((0, 0, 0), Y, Z, X)        # (y, z, x) grain along x
    xi0, xi1 = BX + 0.022, 3.3
    for y in PART_Y:
        box(C, fzv, xi0, xi1 - (0.0 if y < 0.8 else 0.0), y - 0.014, y + 0.014, -SINK, 1.06, wear=0.35)
    ybays = [Y_S + 0.022] + PART_Y
    for i, (a, b) in enumerate(zip(ybays[:-1], ybays[1:])):
        a, b = a + (0.014 if i else 0.0), b - 0.014
        box(C, fy, xi0, xi1 - 0.015, 0.1, 0.124, a, b, wear=0.5)                        # bottom shelf
        box(C, fy, xi1 - 0.06, xi1 - 0.04, -SINK, 0.1, a, b, wear=0.7)                  # kick board under it
        if i in (0, 4):
            box(C, fy, xi0, xi1 - 0.03, 0.56, 0.582, a, b, wear=0.4)                    # middle shelf
        if i in (1, 3):
            box(C, fy, xi0, xi0 + 0.3, 0.56, 0.582, a, b, wear=0.4)                     # a half shelf behind the pipes
    box(C, fy, xi1 - 0.024, xi1, 0.975, 1.06, Y_S + 0.02, 0.9, mat=1, wear=0.5)         # apron under the top
    yi0, yi1 = BY - 0.7, BY - 0.022
    for x in PART_X + [X_E - 0.016]:
        box(C, fzv, x - 0.014, x + 0.014, yi0, yi1, -SINK, 1.06, wear=0.35)
    xbays = [xi1] + PART_X + [X_E - 0.03]
    for i, (a, b) in enumerate(zip(xbays[:-1], xbays[1:])):
        a, b = a + (0.014 if i else 0.0), b - 0.014
        box(C, fx, yi0 + 0.015, yi1, 0.1, 0.124, a, b, wear=0.5)
        box(C, fx, yi0 + 0.04, yi0 + 0.06, -SINK, 0.1, a, b, wear=0.7)
        box(C, fx, yi0 + 0.03, yi1, 0.56, 0.582, a, b, wear=0.4)
    box(C, fx, yi0, yi0 + 0.024, 0.975, 1.06, xi1 - 0.024, X_E, mat=1, wear=0.5)
    box(C, fzv, xi1 - 0.05, xi1, yi0, yi0 + 0.05, -SINK, 1.06, mat=1, wear=0.5)         # the post at the inside corner

    F.obj("Counter_Front", col, 0.002)
    P.obj("Counter_Panels", col, 0.0015)
    T.obj("Counter_Top", col, 0.0028, 3)
    C.obj("Counter_Carcase", col, 0.002)


def foot_rail(col, sp, M):
    B = Asm(21, [M["brass"]])
    rng = B.rng
    BX, BY = sp.BX, sp.BY
    zr, out, r = sp.COUNTER["foot_rail_z"], sp.COUNTER["foot_rail_out"], 0.0225
    xr, yr, R = BX - out, BY + out, 0.35
    pts = [np.array([xr, y]) for y in np.arange(Y_S + 0.02, BY + out - R, 0.045)]
    pts += [np.array([xr + R - R * math.cos(a), yr - R + R * math.sin(a)]) for a in np.linspace(0, PI / 2, 14)]
    pts += [np.array([x, yr]) for x in np.arange(xr + R + 0.045, X_E - 0.02, 0.045)] + [np.array([X_E - 0.012, yr])]
    pts = np.array(pts)
    n = len(pts)
    sag = rng.normal(0, 0.0012, n)
    path = np.column_stack([pts, zr + np.convolve(sag, np.ones(9) / 9, "same")])
    sec = circ(r, 16)
    sc = np.ones(n)
    for i in rng.choice(n - 8, 9, replace=False) + 4:                     # dents where boots and barrels have hit it
        sc[i - 1:i + 2] *= np.array([0.97, rng.uniform(0.86, 0.93), 0.97])

    def polish(v):                                                        # bright along the top where boots rest
        return np.clip(smooth(v[:, 2], zr + 0.002, zr + r) * (0.35 + 0.65 * np.sin(v[:, 0] * 3.1 + v[:, 1] * 2.3) ** 2), 0, 1)
    sweep(B, path, sec, up=Z, scale=sc, wear=polish)
    for p, d in ((path[0], path[0] - path[1]), ):                         # end cap at the south end
        d = d / np.linalg.norm(d)
        lathe(B, frame(p, np.cross(d, Z), Z, d), [(r, -0.002), (r + 0.004, 0.0), (r + 0.004, 0.006), (r * 0.8, 0.014), (r * 0.4, 0.019), (0.0005, 0.02)], seg=16, wear=0.3)
    lathe(B, frame(path[-1], Y, Z, X), [(r + 0.016, 0.0125), (r + 0.016, 0.006), (r + 0.006, 0.002), (r + 0.002, -0.004), (r, -0.004)], seg=16, caps=True)   # wall flange
    # cast brackets every 0.9 m: a floor foot and stem, a collar round the rail, an arm back to the plinth
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    for sdist in np.arange(0.28, cum[-1] - 0.1, 0.9):
        i = int(np.searchsorted(cum, sdist))
        p = path[i]
        t = path[min(i + 1, n - 1)] - path[i - 1]
        t = t / np.linalg.norm(t)
        nin = np.array([-t[1], t[0], 0.0])
        if nin @ (np.array([4.0, -1.0, 0.0]) - p) < 0:
            nin = -nin
        lathe(B, frame(p - t * 0.02, nin, Z, t), [(r + 0.0015, 0.0), (r + 0.006, 0.003), (r + 0.007, 0.012), (r + 0.004, 0.02), (r + 0.007, 0.028), (r + 0.006, 0.037), (r + 0.0015, 0.04)],
              seg=16, caps=False)
        base = np.array([p[0], p[1], -SINK])
        lathe(B, frame(base, X, Y, Z), [(0.042, 0.0), (0.042, 0.009), (0.03, 0.014), (0.016, 0.02), (0.013, 0.05), (0.018, 0.062), (0.013, 0.074), (0.012, zr - r - 0.012 + SINK),
                                        (0.018, zr - r + 0.004 + SINK)], seg=14, mod=lambda th, z: 1 + 0.25 * (z < 0.012) * np.cos(th * 3) ** 2)
        for a in (0.5, 2.6, 4.7):
            lathe(B, frame(base + (0.033 * math.cos(a), 0.033 * math.sin(a), 0.009), X, Y, Z), [(0.0045, 0.0), (0.004, 0.002), (0.0005, 0.003)], seg=6, wear=0.2)
        reach = out - 0.05
        arm = chaikin([p + nin * (r * 0.9) - Z * 0.004, p + nin * (reach * 0.5) + Z * 0.012, p + nin * (reach + 0.004) + Z * 0.004], 2)
        sweep(B, arm, circ(0.011, 8, 0.008), up=Z)
        lathe(B, frame(p + nin * reach + Z * 0.004, t, Z, -nin), [(0.03, 0.0), (0.03, 0.005), (0.018, 0.01), (0.012, 0.018)], seg=14,
              mod=lambda th, z: 1 + 0.2 * (z < 0.007) * np.cos(th * 2) ** 2)
    B.obj("Foot_Rail", col, 0.0008)


def engines(col, sp, M):
    W = Asm(31, [M["mahog"], M["ebony"]])
    P = Asm(32, [M["mahog"]])
    A = small(M, 33)
    rng = A.rng
    for bi, (ex, ey) in enumerate(sp.BEER_ENGINES):
        x0, x1 = ex - 0.12, ex + 0.12
        hw = 0.34
        run = Run((x0 + 0.012, ey + hw, 0), -Y, -X)                       # the public (west) face
        framed(W, P, run, 0.0, 2 * hw, 1.145, 1.3, 0.0, 0.012, stile=0.04, rail_b=0.028, rail_t=0.028, mun=2, bol=0.014, zone=0.0)
        I3 = frame((0, 0, 0), Y, Z, X)                                    # (y, z, x)
        box(W, I3, ey - hw + 0.001, ey + hw - 0.001, 1.12, 1.3, x0 + 0.012, x1, wear=0.2)
        box(W, I3, ey - hw - 0.008, ey + hw + 0.008, 1.118, 1.146, x0 - 0.008, x1 + 0.008, wear=0.35)
        box(W, I3, ey - hw - 0.006, ey + hw + 0.006, 1.3, 1.316, x0 - 0.006, x1 + 0.006, wear=0.3)
        ys = [ey - 0.21, ey, ey + 0.21]
        cuts = [ey - hw + 0.02] + sum([[y - 0.009, y + 0.009] for y in ys], []) + [ey + hw - 0.02]
        Ib = frame((0, 0, 0), X, Y, Z)
        for a, b in zip(cuts[0::2], cuts[1::2]):                          # brass top plate, left open at the three lever slots
            box(A, Ib, x0 + 0.02, x1 - 0.02, a, b, 1.316, 1.3195, cuts=0, mat=K["brass"], wear=lambda v: 0.1 + 0.5 * np.exp(-((v[:, 0] - 3.0) / 0.05) ** 2))
        for y in ys:
            box(A, Ib, x0 + 0.02, ex - 0.03, y - 0.009, y + 0.009, 1.316, 1.3195, mat=K["brass"], wear=0.5)
            box(A, Ib, x1 - 0.034, x1 - 0.02, y - 0.009, y + 0.009, 1.316, 1.3195, mat=K["brass"], wear=0.5)
        for xs_, ys_ in ((x0 + 0.03, ey - hw + 0.03), (x1 - 0.03, ey - hw + 0.03), (x0 + 0.03, ey + hw - 0.03), (x1 - 0.03, ey + hw - 0.03)):
            lathe(A, frame((xs_, ys_, 1.3195), X, Y, Z), [(0.005, 0.0), (0.0045, 0.0015), (0.0005, 0.0022)], seg=8, mat=K["brass"])
        pulled = 1 if bi == 0 else None
        for i, y in enumerate(ys):
            th = math.radians(36.0) if i == pulled else math.radians(rng.uniform(-5, 7))
            piv = np.array([ex + 0.015, y, 1.292])
            G = np.array([math.sin(th), rng.normal(0, 0.012), math.cos(th)])
            G = G / np.linalg.norm(G)
            Aax = np.cross(Y, G)
            fr = frame(piv, Aax, np.cross(G, Aax), G)
            lathe(A, fr, [(0.0105, 0.0), (0.012, 0.05), (0.0092, 0.062), (0.0088, 0.19), (0.013, 0.196), (0.0142, 0.214), (0.0128, 0.221)], seg=14, mat=K["brass"], wear=0.85)
            hp = [(0.0125, 0.221), (0.0145, 0.236), (0.0122, 0.25), (0.0128, 0.262), (0.0165, 0.3), (0.0212, 0.39), (0.0232, 0.465), (0.021, 0.52), (0.0155, 0.566),
                  (0.0135, 0.578), (0.018, 0.585), (0.0192, 0.598), (0.0165, 0.612), (0.0085, 0.622), (0.0005, 0.624)]
            k = rng.uniform(0.96, 1.04)
            hp = [(r_ * k, z_) for r_, z_ in hp]
            if bi == 0:
                lathe(W, fr, hp, seg=20, mat=1, wear=lambda v: 0.5 * smooth(v[:, 2], 1.6, 1.85))                # ebony, rubbed grey where gripped
            else:
                cw = (0.8, 0.77, 0.68)
                lathe(A, fr, hp[:5], seg=20, caps=False, mat=K["ceramic"], col=cw)
                lathe(A, fr, hp[4:6], seg=20, caps=False, mat=K["ceramic"], col=(0.06, 0.1, 0.32))             # a blue band
                lathe(A, fr, hp[5:], seg=20, caps=False, mat=K["ceramic"], col=cw, wear=1.0 if i == 2 else 0.0)  # one chipped
            lathe(A, fr, [(0.0135, 0.566), (0.0165, 0.57), (0.0165, 0.582), (0.0135, 0.586)], seg=14, loop=True, mat=K["brass"], wear=0.9)
            for sy in (-1, 1):                                            # brass quadrant cheeks either side of the lever
                arc = [(0.108 * math.sin(a), 0.108 * math.cos(a)) for a in np.radians(np.linspace(-12, 54, 14))]
                poly = [(-0.03, 0.027)] + arc + [(0.108 * math.sin(math.radians(54)), 0.027)]
                slab(A, frame((piv[0], y + sy * 0.0115 - 0.0015, piv[2]), X, Z, Y), poly, 0.0, 0.003, mat=K["brass"], wear=0.35)
            sp_ = chaikin([(x1, y, 1.268), (x1 + 0.036, y, 1.268), (x1 + 0.07, y, 1.284), (x1 + 0.09, y, 1.32), (x1 + 0.106, y, 1.336), (x1 + 0.125, y, 1.32),
                           (x1 + 0.131, y, 1.287), (x1 + 0.131, y, 1.254)], 2)
            sc = np.ones(len(sp_))
            sc[-3:] = (1.1, 1.25, 1.4)
            sweep(A, sp_, circ(0.0078, 10), up=Y, scale=sc, mat=K["brass"], wear=lambda v: 0.25 + 0.5 * smooth(v[:, 2], 1.3, 1.34))
            lathe(A, frame((x1, y, 1.268), Y, Z, X), [(0.021, 0.0), (0.021, 0.004), (0.013, 0.008), (0.011, 0.016)], seg=14, mat=K["brass"])
            lathe(A, frame((x1 + 0.04, y - 0.017, 1.27), Z, X, Y), [(0.0075, 0.0), (0.0075, 0.034), (0.005, 0.037)], seg=10, mat=K["brass"], wear=0.4)
            box(A, frame((x1 + 0.04, y + 0.02, 1.27), X, Y, rotz(0)[0] * 0 + Z * math.cos(0.5 * i) + X * math.sin(0.5 * i)), -0.003, 0.003, -0.002, 0.002, 0.0, 0.03,
                mat=K["brass"], wear=0.9)
            # lead beer pipe dropping from the engine through the shelf and the floor
            jx, jy = rng.normal(0, 0.012), rng.normal(0, 0.012)
            pp = chaikin([(ex, y, 1.06), (ex, y, 0.82), (ex + 0.03 + jx, y + jy, 0.6), (ex + 0.05 + jx, y + jy * 2, 0.3), (ex + 0.05, y + jy, 0.05), (ex + 0.05, y + jy, -0.02)], 2)
            sc = np.ones(len(pp))
            j = int(rng.integers(5, len(pp) - 5))
            sc[j - 1:j + 2] = (1.25, 1.45, 1.25)
            sweep(A, pp, circ(0.0125, 10), scale=sc, mat=K["lead"])
        # pewter-lined drip trough let into the top, with a slatted grid and slops
        tx0, tx1, ty0, ty1, tz = 3.091, 3.271, ey - 0.324, ey + 0.324, 1.084
        box(A, Ib, tx0, tx1, ty0, ty1, tz, tz + 0.004, mat=K["pewter"])
        for (a, b, c_, d) in ((tx0, tx0 + 0.004, ty0, ty1), (tx1 - 0.004, tx1, ty0, ty1), (tx0, tx1, ty0, ty0 + 0.004), (tx0, tx1, ty1 - 0.004, ty1)):
            box(A, Ib, a, b, c_, d, tz, 1.1235, mat=K["pewter"], wear=0.5)
        for yb in np.arange(ty0 + 0.02, ty1 - 0.01, 0.034):
            box(A, frame((0, 0, rng.normal(0, 0.0006)), Y, Z, X), yb, yb + 0.013, 1.109, 1.1125, tx0 + 0.004, tx1 - 0.004, mat=K["pewter"], wear=rng.uniform(0, 0.6))
        box(A, Ib, tx0 + 0.004, tx1 - 0.004, ty0 + 0.004, ty1 - 0.004, tz + 0.004, tz + 0.012, mat=K["liquid"], col=PORTER)
        if bi == 0:
            pot(A, (x1 + 0.128, ys[1], 1.1126), rng, size=1.0, rot=1.0, beer=True)
        else:
            glass(A, (x1 + 0.12, ys[0] + 0.01, 1.1126), rng, "mug", dregs=True)
    W.obj("Engines_Wood", col, 0.0012)
    P.obj("Engines_Panels", col, 0.001)
    A.obj("Engines_Metal", col, 0.0006)


# ====================================================================================================== dressing
def banded(A, fr, prof, cols, seg=24, mod=None, **kw):
    """A lathed piece whose colour changes along the profile (cols: one per profile segment)."""
    i, n = 0, len(prof) - 1
    while i < n:
        j = i
        while j + 1 < n and cols[j + 1] == cols[i]:
            j += 1
        part = prof[i:j + 2]
        if i == 0 and j == n - 1:
            lathe(A, fr, part, seg=seg, mod=mod, col=cols[i], **kw)
        else:
            lathe(A, fr, ([(0.0005, part[0][1])] if i == 0 else []) + part + ([(0.0005, part[-1][1])] if j == n - 1 else []), seg=seg, mod=mod, caps=False,
                  col=cols[i], **kw)
        i = j + 1


def tap(A, p, d, rng, s=1.0, mat="brass", col=(1, 1, 1), wear=0.5):
    """A cock: body driven in along -d, a plug with a T key, a spout turned down. Returns the spout mouth."""
    p, d = np.asarray(p, np.float64), np.asarray(d, np.float64)
    side = np.cross(Z, d)
    kw = dict(mat=K[mat], col=col)
    lathe(A, frame(p, side, Z, d), [(0.019 * s, -0.004), (0.019 * s, 0.004 * s), (0.0115 * s, 0.011 * s), (0.0105 * s, 0.085 * s), (0.013 * s, 0.09 * s), (0.013 * s, 0.099 * s),
                                    (0.0005, 0.102 * s)], seg=12, wear=wear * 0.5, **kw)
    c = p + d * 0.06 * s
    lathe(A, frame(c - Z * 0.016 * s, side, d, Z), [(0.0005, 0.0), (0.0125 * s, 0.001), (0.0145 * s, 0.005 * s), (0.0145 * s, 0.03 * s), (0.011 * s, 0.034 * s), (0.008 * s, 0.04 * s),
                                                    (0.008 * s, 0.05 * s), (0.0005, 0.051 * s)], seg=12, wear=wear * 0.6, **kw)
    a = rng.uniform(0, PI)
    A1, B1 = rotz(a)
    box(A, frame(c + Z * 0.032 * s, B1, Z, A1), -0.0035 * s, 0.0035 * s, 0.0, 0.013 * s, -0.03 * s, 0.03 * s, wear=min(wear + 0.4, 1.0), **kw)
    sp = chaikin([p + d * 0.088 * s, p + d * 0.112 * s - Z * 0.003 * s, p + d * 0.124 * s - Z * 0.02 * s, p + d * 0.124 * s - Z * 0.046 * s], 2)
    sweep(A, sp, circ(0.0078 * s, 8), up=side, wear=wear * 0.5, **kw)
    return sp[-1]


def clay_pipe(A, p, rot, rng, L=0.15):
    A_, B_ = rotz(rot)
    path = [np.asarray(p) + A_ * t * L + Z * (0.004 + 0.004 * (t - 0.5) ** 2 + (0.012 * (t > 0.92))) for t in np.linspace(0, 1, 8)]
    sweep(A, path, circ(0.0032, 6), scale=np.linspace(0.75, 1.3, 8), up=B_, mat=K["matte"], col=(0.78, 0.74, 0.66))
    e = np.asarray(p) + A_ * L
    lathe(A, frame(e + Z * 0.004, A_, B_, Z + 0.35 * A_), [(0.004, 0.0), (0.008, 0.006), (0.0095, 0.022), (0.009, 0.03), (0.0065, 0.03), (0.006, 0.012), (0.0005, 0.01)],
          seg=10, mat=K["matte"], col=(0.78, 0.74, 0.66))


def plates(A, p, rng, n=6, r=0.105):
    z = p[2]
    for i in range(n):
        k = rng.uniform(0.97, 1.03)
        fr = upright((p[0] + rng.normal(0, 0.003), p[1] + rng.normal(0, 0.003), z), rng.uniform(0, TAU))
        lathe(A, fr, [(0.0005, 0.0), (r * 0.55 * k, 0.0), (r * 0.58 * k, 0.004), (r * k, 0.016), (r * k, 0.019), (r * 0.6 * k, 0.0075), (0.0005, 0.0065)], seg=28,
              mat=K["ceramic"], col=(0.72, 0.68, 0.58), wear=1.0 if rng.random() < 0.2 else 0.0)
        z += 0.0085


def crate(A, LB, p, rot, rng, w=0.46, d=0.31, h=0.24, bottles=True):
    A_, B_ = rotz(rot)
    p = np.asarray(p, np.float64)
    fr = frame(p, A_, B_, Z)
    fa = frame(p, B_, Z, A_)      # (b, z, a): boards along a
    fb = frame(p, A_, Z, B_)      # (a, z, b): boards along b
    kw = dict(mat=K["deal"])
    for z0, z1 in ((0.02, 0.085), (0.1, 0.165), (0.18, h)):
        for sgn in (-1, 1):
            b0 = sgn * d / 2
            box(A, fa, min(b0, b0 - sgn * 0.011), max(b0, b0 - sgn * 0.011), z0 + rng.uniform(-0.003, 0.003), z1, -w / 2, w / 2, wear=rng.uniform(0.2, 1.0), **kw)
            a0 = sgn * w / 2
            box(A, fb, min(a0 - sgn * 0.011, a0 - sgn * 0.024), max(a0 - sgn * 0.011, a0 - sgn * 0.024), z0, z1 + rng.uniform(-0.003, 0.0), -d / 2 + 0.011, d / 2 - 0.011,
                wear=rng.uniform(0.2, 1.0), **kw)
    for i in range(4):
        b0 = -d / 2 + 0.012 + i * (d - 0.024) / 4
        box(A, fa, b0 + 0.004, b0 + (d - 0.024) / 4 - 0.004, 0.0, 0.012, -w / 2 + 0.01, w / 2 - 0.01, wear=rng.uniform(0.4, 1.0), **kw)
    for sa in (-1, 1):
        for sb in (-1, 1):
            box(A, fr, sa * (w / 2 - 0.024) - 0.011, sa * (w / 2 - 0.024) + 0.011, sb * (d / 2 - 0.022) - 0.011, sb * (d / 2 - 0.022) + 0.011, 0.012, h - 0.004, wear=0.6, **kw)
    if bottles:
        for i in range(4):
            for j in range(3):
                if rng.random() < 0.2:
                    continue
                q = fr(np.array([[(-1.5 + i) * 0.098 + rng.normal(0, 0.004), (-1 + j) * 0.088 + rng.normal(0, 0.004), 0.013]]))[0]
                bottle(A, LB, q, rng, "stone" if rng.random() < 0.6 else "port", rng.uniform(0, TAU), label=False, fill=0.0 if rng.random() < 0.5 else 0.9)


def under_counter(col, sp, M):
    A = small(M, 41)
    F = Asm(42, [M["mahog"], M["deal"]])
    P = Asm(43, [M["mahog"]])
    Cl = Asm(44, [M["cloth"]])
    LB = Asm(45, [M["paper"]] + M["labels"])
    rng = A.rng
    zb, zm = 0.1245, 0.5825
    Ib = frame((0, 0, 0), X, Y, Z)
    # bay A (south): racks of pots and glasses upside down
    for x in (2.8, 3.0, 3.17):
        for y in np.arange(-4.47, -3.66, 0.118):
            if rng.random() < 0.82 and x < 3.1:
                pot(A, (x + rng.normal(0, 0.008), y + rng.normal(0, 0.006), zm), rng, flip=True, size=1.0 if x > 2.9 else None)
            if rng.random() < 0.85:
                glass(A, (x - 0.02 + rng.normal(0, 0.006), y + rng.normal(0, 0.006), zb), rng, "tumbler" if x > 2.9 else "rummer", flip=True)
    # bay B: bottles round the beer pipes
    for y in np.arange(-3.45, -2.56, 0.1):
        if rng.random() < 0.8:
            bottle(A, LB, (2.76 + rng.normal(0, 0.012), y, zm), rng, "stone", rng.uniform(0, TAU))
        if rng.random() < 0.7:
            bottle(A, LB, (3.14 + rng.normal(0, 0.02), y, zb), rng, BKINDS[int(rng.integers(len(BKINDS)))], rng.normal(0, 0.5))
    cloth_heap(Cl, (2.84, -3.2, zb), rng)
    # bay C: the lead-lined sink, its tap and a bucket
    sx0, sx1, sy0, sy1, sz0, sz1 = 2.7, 3.27, -2.4, -1.4, 0.7, 0.93
    # what carries the sink: a cleat screwed along each partition, two bearers laid across the bay on the cleats, cast-iron brackets under the cleats
    py0, py1 = PART_Y[1] + 0.014, PART_Y[2] - 0.014                         # the faces of the partitions that bound the bay
    zcl = sz0 - 0.06
    for yp, sgn in ((py0, 1), (py1, -1)):
        box(F, Ib, 2.66, 3.27, min(yp, yp + sgn * 0.03), max(yp, yp + sgn * 0.03), zcl - 0.045, zcl, mat=1, wear=0.5)
        for xb in (2.8, 3.1):
            wz = zcl - 0.045
            slab(A, frame((xb, 0.0, 0.0), Y, Z, X), [(yp, zcl - 0.045), (yp + sgn * 0.075, zcl - 0.045), (yp + sgn * 0.075, zcl - 0.052), (yp + sgn * 0.012, zcl - 0.1), (yp, zcl - 0.165)], -0.006, 0.006,
                 mat=K["iron"], wear=0.3)
            for zs_ in (zcl - 0.022,):
                ys_ = yp + sgn * 0.03
                lathe(A, frame((xb, ys_, zs_), X, Z, Y * sgn), [(0.0005, 0.0), (0.0075, 0.0), (0.0075, 0.003), (0.0035, 0.0045), (0.0005, 0.0048)], seg=6, mat=K["iron"], wear=0.2)
    for xb in (2.7, 3.14):
        box(F, Ib, xb, xb + 0.08, py0, py1, zcl, sz0, mat=1, wear=0.5)
    note_gap("sink bearer on cleat", 0.0)
    note_gap("sink frame on bearer", 0.0)
    wl = 0.022
    for (a, b, c, d) in ((sx0, sx1, sy0, sy0 + wl), (sx0, sx1, sy1 - wl, sy1)):
        box(F, frame((0, 0, 0), Y, Z, X), c, d, sz0, sz1, a, b, mat=1, wear=0.6)
    for (a, b) in ((sx0, sx0 + wl), (sx1 - wl, sx1)):
        box(F, frame((0, 0, 0), X, Z, Y), a, b, sz0, sz1, sy0 + wl, sy1 - wl, mat=1, wear=0.6)
    box(F, frame((0, 0, 0), X, Z, Y), sx0, sx1, sz0, sz0 + wl, sy0 + wl, sy1 - wl, mat=1, wear=0.6)
    li = 0.003                                                            # lead lining dressed over the rim
    ix0, ix1, iy0, iy1 = sx0 + wl, sx1 - wl, sy0 + wl, sy1 - wl
    box(A, Ib, ix0, ix1, iy0, iy1, sz0 + wl, sz0 + wl + li, mat=K["leadsheet"])
    for (a, b, c, d) in ((ix0, ix0 + li, iy0, iy1), (ix1 - li, ix1, iy0, iy1), (ix0, ix1, iy0, iy0 + li), (ix0, ix1, iy1 - li, iy1)):
        box(A, Ib, a, b, c, d, sz0 + wl, sz1 + 0.002, mat=K["leadsheet"])
    # the lining is dressed over the rim and folded under: a rolled, beaten edge all round (a closed sweep), with a lapped dog-ear at each corner
    rx0, rx1, ry0, ry1, rr_ = sx0 - 0.002, sx1 + 0.002, sy0 - 0.002, sy1 + 0.002, 0.03
    loop = []
    for (cxc, cyc, a0_) in ((rx1 - rr_, ry0 + rr_, -PI / 2), (rx1 - rr_, ry1 - rr_, 0.0), (rx0 + rr_, ry1 - rr_, PI / 2), (rx0 + rr_, ry0 + rr_, PI)):
        for a_ in np.linspace(a0_, a0_ + PI / 2, 7):
            loop.append((cxc + rr_ * math.cos(a_), cyc + rr_ * math.sin(a_), sz1 + 0.0004))
    roll = [(-0.028, 0.0), (-0.028, 0.0034), (-0.007, 0.0034), (-0.0052, 0.0085), (-0.0012, 0.0128), (0.0045, 0.0128), (0.0088, 0.0092), (0.0098, 0.0045), (0.0078, 0.0), (0.004, -0.0012), (-0.004, -0.0012)]
    sweep(A, np.array(loop), np.array([(u_, v_) for v_, u_ in roll]), up=Z, closed=True, mat=K["leadsheet"], wear=0.5)
    for (cx_, cy_, sa, sb) in ((rx0, ry0, 1, 1), (rx1, ry0, -1, 1), (rx1, ry1, -1, -1), (rx0, ry1, 1, -1)):          # the folded corners
        slab(A, frame((cx_, cy_, sz1 + 0.0125), X, Y, Z), [(-sa * 0.004, -sb * 0.004), (sa * 0.026, -sb * 0.002), (sa * 0.016, sb * 0.016), (-sa * 0.002, sb * 0.026)], 0.0, 0.0022,
             mat=K["leadsheet"], wear=0.7)
    box(A, Ib, ix0 + li, ix1 - li, iy0 + li, iy1 - li, sz0 + wl + li, sz0 + 0.12, mat=K["liquid"], col=(0.11, 0.1, 0.075))
    for ya_, yb_ in ((sy0 - 0.004, -2.05), (-2.047, -1.7), (-1.697, sy1 + 0.004)):                    # lead dressed down the front in sheets, tacked along the lower edge
        zl_ = sz1 - 0.07 - rng.uniform(0, 0.03)
        box(A, Ib, sx1, sx1 + 0.0035, ya_, yb_, zl_, sz1 + 0.002, cuts=0, mat=K["leadsheet"], wear=0.5)
        for yt in np.arange(ya_ + 0.03, yb_ - 0.02, 0.07):
            lathe(A, frame((sx1 + 0.0035, yt, zl_ + 0.01), Y, Z, X), [(0.0005, 0.0), (0.0042, 0.0), (0.0036, 0.0016), (0.0005, 0.002)], seg=7, mat=K["iron"], wear=0.3)
    for y_ in (sy0 + 0.16, sy1 - 0.16):
        box(A, Ib, sx1 + 0.0035, sx1 + 0.0075, y_ - 0.016, y_ + 0.016, sz0 - 0.05, sz1 - 0.06, mat=K["iron"], wear=0.2)          # an iron stay strap, rivetted through
        for zr_ in (sz0 - 0.03, sz0 + 0.04, sz1 - 0.1):
            lathe(A, frame((sx1 + 0.0075, y_, zr_), Y, Z, X), [(0.0005, 0.0), (0.0058, 0.0), (0.005, 0.0022), (0.0005, 0.0028)], seg=8, mat=K["iron"], wear=0.2)
    sweep(A, chaikin([(3.0, -1.9, sz0 + 0.01), (3.0, -1.9, 0.6), (3.02, -1.93, 0.5), (3.02, -2.0, 0.42)], 2), circ(0.016, 10), mat=K["lead"])
    pp = chaikin([(2.665, -1.52, -0.02), (2.665, -1.52, 0.6), (2.66, -1.5, 0.96), (2.68, -1.5, 1.01), (2.74, -1.5, 1.012)], 2)
    sweep(A, pp, circ(0.011, 10), mat=K["lead"])
    tap(A, (2.74, -1.5, 1.012), X, rng, 0.9, wear=0.7)
    bucket(A, (3.02, -2.05, zb), rng, water=0.5)
    glass(A, (2.95, -1.62, sz0 + wl + li), rng, "tumbler", dregs=False)
    # bay D: cash drawer under the top, clay pipes, rags, a cudgel on a hook
    dr = drawer(F, P, A, Run((3.3, -1.3, 0), Y, X), 0.0, 0.44, 0.845, 0.97, 0.0, rng, out=0.12, zone=0.5, C=F)
    for s_ in (0.11, 0.22, 0.33):
        box(F, dr.fd, s_ - 0.004, s_ + 0.004, 0.867, 0.93, -0.3, 0.0, mat=1, wear=0.5)
    for i in range(16):
        coin(A, dr.at(rng.uniform(0.03, 0.41), -rng.uniform(0.02, 0.1), 0.867 + (0.002 if i < 10 else 0.004)), rng)
    for s_ in (-0.012, 0.44):
        box(F, frame(dr.at(s_, 0, 0), dr.S, Z, dr.N), 0.0, 0.012, 0.97, 0.99, -0.62, -0.12, mat=1)
    px, py = 2.78, -1.12
    for (a, b, c, d) in ((px - 0.1, px + 0.1, py - 0.06, py - 0.053), (px - 0.1, px + 0.1, py + 0.053, py + 0.06), (px - 0.1, px - 0.093, py - 0.053, py + 0.053),
                         (px + 0.093, px + 0.1, py - 0.053, py + 0.053)):
        box(A, Ib, a, b, c, d, zm, zm + 0.045, mat=K["deal"], wear=0.3)
    box(A, Ib, px - 0.1, px + 0.1, py - 0.06, py + 0.06, zm, zm + 0.005, mat=K["deal"])
    for i in range(11):
        clay_pipe(A, (px - 0.085 + rng.uniform(0, 0.01), py - 0.04 + i * 0.008 + rng.normal(0, 0.002), zm + 0.006 + (i % 3) * 0.007), rng.normal(0, 0.06), rng)
    clay_pipe(A, (px - 0.02, py + 0.11, zm), 0.5, rng)
    cloth_heap(Cl, (2.82, -0.5, zm), rng, col=(0.45, 0.4, 0.33))
    cloth_heap(Cl, (3.05, -0.35, zb), rng, 0.3, 0.24, col=(0.5, 0.47, 0.42))
    for y in (-1.2, -1.02, -0.86):
        bottle(A, LB, (3.1 + rng.normal(0, 0.02), y, zb), rng, "stone", 0.0)
    jug(A, (2.82, -0.78, zb), rng, 2.0, col=(0.4, 0.26, 0.14), s=1.15)
    cy = PART_Y[3] - 0.014
    sweep(A, chaikin([(3.14, cy, 0.93), (3.14, cy - 0.03, 0.935), (3.14, cy - 0.036, 0.91), (3.14, cy - 0.02, 0.9)], 2), circ(0.004, 6), mat=K["iron"])
    th = np.linspace(0, TAU, 14, endpoint=False)
    sweep(A, np.column_stack([np.full(14, 3.14), cy - 0.034 + 0.012 * np.cos(th), 0.872 + 0.04 * np.sin(th)]), circ(0.0022, 5), closed=True, mat=K["matte"], col=(0.1, 0.06, 0.03))
    lathe(A, frame((3.14, cy - 0.036, 0.85), X, -Y, -Z + 0.04 * Y), [(0.0005, -0.004), (0.011, 0.0), (0.0125, 0.03), (0.0115, 0.12), (0.019, 0.3), (0.0255, 0.41), (0.022, 0.45), (0.0005, 0.462)],
          seg=14, mat=K["ebony"], wear=lambda v: 0.6 * smooth(v[:, 2], 0.7, 0.85))
    # bay E: glasses and plates
    for x in (2.76, 2.9, 3.04, 3.17):
        for y in np.arange(0.06, 0.78, 0.095):
            if rng.random() < 0.8:
                glass(A, (x + rng.normal(0, 0.005), y + rng.normal(0, 0.005), zm), rng, "tumbler" if x < 3.0 else "wine", flip=True)
    plates(A, (2.85, 0.2, zb), rng, 7)
    plates(A, (2.86, 0.46, zb), rng, 4)
    jug(A, (3.08, 0.6, zb), rng, 1.0)
    # north arm, staff side
    for x in np.arange(3.45, 4.12, 0.12):
        for y in (1.05, 1.2, 1.36):
            if rng.random() < 0.75:
                pot(A, (x + rng.normal(0, 0.006), y + rng.normal(0, 0.006), zm), rng, flip=True)
        if rng.random() < 0.8:
            bottle(A, LB, (x, 1.06 + rng.normal(0, 0.02), zb), rng, "stone", 0.0)
    for x in np.arange(4.3, 5.02, 0.1):
        bottle(A, LB, (x, 1.08 + rng.normal(0, 0.02), zm), rng, BKINDS[int(rng.integers(len(BKINDS)))], -PI / 2 + rng.normal(0, 0.4))
        if rng.random() < 0.7:
            glass(A, (x, 1.3, zm), rng, "rummer", flip=True)
    bucket(A, (4.5, 1.2, zb), rng, 0.09, 0.11, 0.22)
    cloth_heap(Cl, (4.85, 1.15, zb), rng, col=(0.5, 0.45, 0.38))
    for x in (5.3, 5.52, 5.74):
        jug(A, (x, 1.15 + rng.normal(0, 0.03), zm), rng, rng.uniform(0, TAU), col=[(0.55, 0.42, 0.24), (0.3, 0.17, 0.08), (0.6, 0.55, 0.42)][int(rng.integers(3))], s=rng.uniform(0.85, 1.1))
        bottle(A, LB, (x - 0.05, 1.1, zb), rng, "dumpy", 0.0)
        bottle(A, LB, (x + 0.07, 1.14, zb), rng, "port", 0.0)
    A.obj("Under_Things", col, 0.0006)
    F.obj("Under_Joinery", col, 0.0015)
    P.obj("Under_Panels", col, 0.001)
    Cl.obj("Under_Cloth", col, 0.0, solid=0.0022)
    LB.obj("Under_Labels", col, 0.0, solid=0.0002)


def counter_dressing(col, sp, M):
    A = small(M, 51)
    Cl = Asm(52, [M["cloth"]])
    Nw = Asm(53, [M["news"]])
    rng = A.rng
    zt = 1.1206
    for (x, y) in ((2.74, -3.98), (2.86, -3.86), (3.02, -4.02), (2.72, -1.28), (3.18, -3.72), (2.7, 0.92)):
        pot(A, (x, y, zt), rng)
    for (x, y, k) in ((2.92, -1.62, "tumbler"), (3.05, -1.5, "tumbler"), (2.98, -1.33, "rummer"), (3.16, -1.3, "mug"), (2.7, -2.2, "wine"), (2.74, -0.02, "tumbler"),
                      (2.86, 0.72, "rummer"), (3.2, 0.42, "tumbler"), (2.66, -3.3, "mug")):
        glass(A, (x, y, zt), rng, k)
    jug(A, (3.06, -3.52, zt), rng, 2.4)
    # slop bowl
    lathe(A, upright((3.17, -1.78, zt)), [(0.0005, 0.004), (0.04, 0.0), (0.05, 0.003), (0.075, 0.03), (0.092, 0.058), (0.094, 0.062), (0.088, 0.06), (0.07, 0.034),
                                          (0.046, 0.012), (0.0005, 0.01)], seg=28, mat=K["ceramic"], col=(0.66, 0.6, 0.48), wear=0.0)
    lathe(A, upright((3.17, -1.78, zt)), [(0.0005, 0.011), (0.05, 0.014), (0.068, 0.032), (0.0005, 0.032)], seg=28, mat=K["liquid"], col=(0.07, 0.035, 0.012))
    # brass match striker: a ribbed dome with a well of matches
    fr = upright((2.7, -1.5, zt), 0.4)
    lathe(A, fr, [(0.05, 0.0), (0.052, 0.006), (0.046, 0.012), (0.04, 0.03), (0.03, 0.05), (0.024, 0.058), (0.024, 0.07), (0.02, 0.07), (0.02, 0.045), (0.0005, 0.045)], seg=36,
          mod=lambda th, z: 1 + 0.035 * np.sin(18 * th) * (z > 0.011) * (z < 0.056), mat=K["brass"], wear=0.5)
    for i in range(9):
        a = rng.uniform(0, TAU)
        e = np.array([0.012 * math.cos(a), 0.012 * math.sin(a), 0.0])
        sweep(A, [fr(np.array([e * 0.6 + (0, 0, 0.046)]))[0], fr(np.array([e * 1.5 + (0, 0, 0.093 + rng.uniform(0, 0.006))]))[0]], circ(0.0012, 4), mat=K["matte"], col=(0.55, 0.42, 0.25))
    # ceramic spirit urn with a brass tap on the corner
    ux, uy = 2.95, 1.2
    fr = upright((ux, uy, zt), 0.0)
    prof = [(0.0005, 0.0), (0.075, 0.0), (0.078, 0.012), (0.056, 0.03), (0.05, 0.05), (0.075, 0.075), (0.108, 0.14), (0.12, 0.2), (0.121, 0.235), (0.118, 0.27), (0.1, 0.335),
            (0.072, 0.375), (0.068, 0.385), (0.077, 0.39), (0.076, 0.4), (0.05, 0.416), (0.02, 0.428), (0.014, 0.44), (0.02, 0.452), (0.014, 0.462), (0.0005, 0.465)]
    cr, bl, gd = (0.74, 0.69, 0.56), (0.05, 0.08, 0.27), (0.5, 0.36, 0.12)
    banded(A, fr, prof, [cr, cr, cr, bl, cr, cr, gd, bl, gd, cr, cr, bl, bl, cr, cr, cr, gd, gd, cr, cr], seg=32, mat=K["ceramic"])
    tap(A, (ux - 0.07, uy, zt + 0.085), -X, rng, 0.8, wear=0.8)
    # bell, cigar box, coins, towels, a puddle of slops, a folded newspaper
    fr = upright((3.14, 0.3, zt))
    lathe(A, fr, [(0.045, 0.0), (0.046, 0.004), (0.04, 0.008), (0.034, 0.02), (0.022, 0.036), (0.01, 0.042), (0.006, 0.05), (0.009, 0.056), (0.0005, 0.06)], seg=24, mat=K["brass"], wear=0.6)
    Ib = frame((2.76, 0.36, zt), *rotz(0.35), Z)
    for (a, b, c, d, e, f) in ((-0.11, 0.11, -0.065, 0.065, 0.0, 0.006), (-0.11, 0.11, -0.065, -0.059, 0.006, 0.05), (-0.11, 0.11, 0.059, 0.065, 0.006, 0.05),
                               (-0.11, -0.104, -0.059, 0.059, 0.006, 0.05), (0.104, 0.11, -0.059, 0.059, 0.006, 0.05)):
        box(A, Ib, a, b, c, d, e, f, mat=K["deal"], wear=0.1, tone=0.8)
    la, lb = rotz(0.35)
    lup = lb * math.cos(1.2) + Z * math.sin(1.2)
    box(A, frame(Ib(np.array([[0.0, 0.066, 0.051]]))[0], la, lup, np.cross(la, lup)), -0.11, 0.11, 0.0, 0.13, -0.003, 0.003, mat=K["deal"], wear=0.1, tone=0.8)   # the lid, open
    for i in range(7):                                                    # cigars
        o = Ib(np.array([[-0.09, -0.045 + i * 0.015 + rng.normal(0, 0.001), 0.006 + 0.0065]]))[0]
        lathe(A, frame(o, rotz(0.35)[1], Z, rotz(0.35)[0]), [(0.0005, 0.0), (0.005, 0.008), (0.0065, 0.05), (0.0062, 0.1), (0.004, 0.118), (0.0005, 0.12)], seg=8, mat=K["matte"],
              col=(0.16, 0.085, 0.04))
    for (x, y) in ((2.7, -1.92), (2.73, -1.9), (2.69, -1.87), (2.75, -1.95), (2.8, -0.6), (2.84, -0.63), (3.6, 1.1), (3.63, 1.14), (2.71, -3.0), (4.75, 1.02), (2.705, -1.925)):
        coin(A, (x, y, zt), rng)
    coin(A, (2.705, -1.922, zt + 0.0019), rng)
    cloth_drape(Cl, (3.332, -3.86, zt), Y, X, 0.34, 0.2, 0.26, rng)
    cloth_drape(Cl, (3.332, 0.1, zt), Y, X, 0.3, 0.16, 0.2, rng, col=(0.5, 0.48, 0.42))
    cloth_heap(Cl, (4.15, 1.12, zt), rng, 0.3, 0.2)
    film(A, (2.86, -1.02, zt), rng, 0.11, 0.07, mat=K["film"], on_top=True)
    film(A, (3.0, -2.36, zt), rng, 0.06, 0.04, mat=K["film"], on_top=True)
    film(A, (3.9, 1.2, zt), rng, 0.08, 0.05, mat=K["film"], on_top=True)
    n = 14
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    A_, B_ = rotz(-0.5)
    hgt = 0.006 + 0.004 * np.exp(-((u - 0.03) / 0.08) ** 2) + 0.002 * np.sin(6 * v + 1.0) * u + 0.006 * smooth(u, 0.85, 1.0) * smooth(v, 0.8, 1.0)
    Pn = np.array([2.66, -2.42, zt]) + (u * 0.21)[..., None] * A_ + (v * 0.3)[..., None] * B_ + hgt[..., None] * Z
    Nw.grid(Pn, uv=np.stack([0.02 + u * 0.47, 0.5 + v * 0.48], -1))
    # north arm (the snob-screen strip along y = 1.5 stays clear)
    for (x, y) in ((3.62, 0.98), (3.76, 1.06), (4.42, 1.0), (5.42, 1.1), (5.56, 1.28), (5.6, 1.02)):
        pot(A, (x, y, zt), rng)
    for (x, y) in ((3.5, 1.16), (3.86, 1.2), (4.55, 1.14), (4.66, 1.02), (5.3, 1.3), (5.74, 1.18), (5.82, 1.46)):
        glass(A, (x, y, zt), rng, ["tumbler", "rummer", "mug", "wine"][int(rng.integers(4))])
    jug(A, (4.95, 1.14, zt), rng, 0.8, col=(0.3, 0.17, 0.08), s=0.95)
    A.obj("Counter_Things", col, 0.0006)
    Cl.obj("Counter_Cloth", col, 0.0, solid=0.0022)
    Nw.obj("Counter_Newspaper", col, 0.0, solid=0.006)


# ====================================================================================================== the back bar
BB_L = 5.4
COLS = [0.08 + k * (BB_L - 0.16) / 5 for k in range(6)]


def shelf_fill(A, LB, BB, s0, s1, zt, rng, d_back=0.115, d_front=0.215, lying=False):
    s = s0 + rng.uniform(0.0, 0.05)
    n_b = 0
    while s < s1 - 0.05:
        q = rng.random()
        if q < 0.08:
            if lying and s < s1 - 0.4:
                bottle(A, LB, BB.at(s + 0.02, 0.17, zt), rng, "burgundy", PI / 2 + rng.normal(0, 0.12), lying=True)
                s += 0.36
                lying = False
            else:
                s += rng.uniform(0.06, 0.18)
            continue
        if q < 0.2:                                                       # a row of glasses upside down, two deep
            kind = ["tumbler", "rummer", "wine", "tumbler"][int(rng.integers(4))]
            for _ in range(int(rng.integers(2, 6))):
                if s > s1 - 0.05:
                    break
                for d in (d_back - 0.01, d_front - 0.015):
                    if rng.random() < 0.85:
                        glass(A, BB.at(s + rng.normal(0, 0.004), d + rng.normal(0, 0.005), zt), rng, kind, flip=True)
                s += 0.086 if kind != "wine" else 0.066
            s += 0.03
            continue
        kind = BKINDS[int(rng.integers(len(BKINDS)))]
        for _ in range(int(rng.integers(1, 6))):
            if s > s1 - 0.045:
                break
            k = kind if rng.random() < (0.45 if kind == "stone" else 0.75) else BKINDS[int(rng.integers(len(BKINDS)))]
            rb = BOTTLES[k][0]
            rot = PI + rng.normal(0, 0.4) + (PI if rng.random() < 0.05 else 0.0)
            bottle(A, LB, BB.at(s + rb, d_back + rng.normal(0, 0.012), zt), rng, k, rot)
            n_b += 1
            if rng.random() < 0.68:
                k2 = k if rng.random() < 0.6 else BKINDS[int(rng.integers(len(BKINDS)))]
                bottle(A, LB, BB.at(s + rb + rng.uniform(-0.02, 0.03), d_front + rng.normal(0, 0.012), zt), rng, k2, PI + rng.normal(0, 0.4))
                n_b += 1
            s += 2 * rb + rng.uniform(0.008, 0.03)
        s += rng.uniform(0.0, 0.05)
    return n_b


def spirit_barrel(col, A, M, BB, s, d, z, name, rng, c=(0.74, 0.69, 0.56), b=(0.05, 0.08, 0.27), g=(0.55, 0.4, 0.14), k=1.0, Jd=None, ji=0):
    """A salt-glazed stoneware spirit jar on a mahogany plinth: buff body dipped brown, throwing rings, glaze runs and cracks (in the material), a brass tap,
    and its name and a gilt number painted on the front (a curved decal patch in Jd)."""
    lathe(A, upright(BB.at(s, d, z)), [(0.0005, 0.0), (0.098 * k, 0.0), (0.102 * k, 0.008), (0.094 * k, 0.02), (0.084 * k, 0.04), (0.08 * k, 0.045), (0.0005, 0.045)], seg=24,
          mat=K["mahog"], wear=0.3)
    z0 = z + 0.045
    fr = upright(BB.at(s, d, z0), rng.normal(0, 0.05))
    prof = [(0.0005, 0.0), (0.082, 0.0), (0.088, 0.012), (0.094, 0.035), (0.106, 0.075), (0.114, 0.12), (0.116, 0.16), (0.114, 0.2), (0.106, 0.245), (0.094, 0.285),
            (0.088, 0.308), (0.082, 0.32), (0.06, 0.326), (0.03, 0.33), (0.012, 0.345), (0.018, 0.356), (0.0005, 0.362)]
    prof = [(r * k, zz * k) for r, zz in prof]
    # a few more rings in the profile so that the throwing ridges and the glaze line read
    zr = np.array([q[1] for q in prof])
    rr = np.array([q[0] for q in prof])
    zf = np.linspace(0.0, 0.362 * k, 46)
    prof = list(zip(np.interp(zf, zr, rr), zf))
    H = 0.362 * k
    lathe(A, fr, prof, seg=40, mod=lambda th, zz: 1 + 0.0035 * np.sin(zz * 260 / k) * (zz > 0.03 * k) * (zz < 0.31 * k) + 0.004 * np.sin(2 * th + 0.5) * smooth(zz, 0.02, 0.2),
          mat=K["salt"], col=c, wear=lambda v: np.clip((v[:, 2] - z0) / H, 0.0, 1.0))
    tap(A, BB.at(s, d + 0.09 * k, z0 + 0.035 * k), BB.N, rng, 0.7, wear=0.8)
    if Jd is not None:
        zc, hh = 0.215 * k, 0.042 * k
        wdt = hh * 2 * 1.6
        zrow = np.linspace(zc - hh, zc + hh, 5)
        rj = np.interp(zrow, zf, np.array([q[0] for q in prof])) + 0.0004
        nc = 15
        phs = PI + np.linspace(-wdt / 2, wdt / 2, nc) / float(rj.mean())
        Pg = fr(np.stack([rj[:, None] * np.cos(phs)[None, :], rj[:, None] * np.sin(phs)[None, :], np.broadcast_to(zrow[:, None], (5, nc))], -1).reshape(-1, 3)).reshape(5, nc, 3)
        uv = np.stack([np.broadcast_to(np.linspace(0, 1, nc), (5, nc)), np.broadcast_to(np.linspace(0, 1, 5)[:, None], (5, nc))], -1)
        Jd.grid(Pg, uv=uv, mat=ji)


def back_bar(col, sp, M):
    F = Asm(61, [M["mahog"], M["deal"]])
    P = Asm(62, [M["mahog"]])
    T = Asm(63, [M["top"]])
    A = small(M, 64)
    Gm = Asm(65, [M["glass"], M["silver"]])
    Tn = Asm(66, [M["mahog"]])
    Gt = Asm(67, [M["gilt"]])
    Bt = small(M, 68)
    LB = Asm(69, [M["paper"]] + M["labels"])
    Pp = Asm(70, [M["notice"], M["dial"], M["flame"]])
    Jd = Asm(71, M["jar"])
    rng = A.rng
    bb = sp.BACK_BAR
    BB = Run((bb["x1"] - 0.05, bb["y0"], 0), Y, -X)
    L = bb["y1"] - bb["y0"]
    kw = dict(zone=0.5)
    # ---- base: cupboards and drawers to z = 1.0
    hbox(F, BB, 0.02, 0.5, -SINK, 0.1, 0.0, L, mat=1, wear=0.7)
    hbox(F, BB, 0.0, 0.53, 0.1, 0.125, 0.0, L, mat=1)
    hbox(F, BB, 0.0, 0.012, 0.125, 0.96, 0.0, L, mat=1)
    hbox(F, BB, 0.012, 0.5, 0.5, 0.52, 0.03, L - 0.03, mat=1)
    div = [0.0] + COLS[1:5] + [L]
    for s in div[1:-1]:
        vbox(F, BB, s - 0.012, s + 0.012, 0.012, 0.528, 0.125, 0.96, mat=1)
    framed(F, P, Run(BB.at(0, 0.55, 0), -BB.N, -BB.S), 0.0, 0.55, 0.1, 0.96, -0.022, 0.022, stile=0.07, rail_b=0.09, rail_t=0.075, zone=0.5)
    framed(F, P, Run(BB.at(L, 0.0, 0), BB.N, BB.S), 0.0, 0.55, 0.1, 0.96, -0.022, 0.022, stile=0.07, rail_b=0.09, rail_t=0.075, zone=0.5)
    fd0, fd1, dd = 0.528, 0.55, 0.531
    edges = [(0.022, 0.08)] + [(s - 0.04, s + 0.04) for s in div[1:-1]] + [(L - 0.08, L - 0.022)]
    for a, b in edges:
        vbox(F, BB, a, b, fd0, fd1, 0.1, 0.96, **kw)
    kinds = ["DD", "dDD", "DR", "dDD", "DD"]
    g = 0.002
    for i in range(5):
        sa, sb = edges[i][1], edges[i + 1][0]
        hbox(F, BB, fd0, fd1, 0.885, 0.96, sa, sb, **kw)
        hbox(F, BB, fd0, fd1, 0.1, 0.17, sa, sb, **kw)
        zlo, zhi = 0.172, 0.883
        mid = (sa + sb) / 2
        if kinds[i] == "dDD":
            hbox(F, BB, fd0, fd1, 0.7, 0.722, sa, sb, **kw)
            vbox(F, BB, mid - 0.012, mid + 0.012, fd0, fd1, 0.722, 0.885, **kw)
            drawer(F, P, A, BB, sa + g, mid - 0.012 - g, 0.724, zhi, dd, rng, out=0.045 if i == 1 else 0.0, C=F)
            drawer(F, P, A, BB, mid + 0.012 + g, sb - g, 0.724, zhi, dd, rng)
            zhi = 0.698
        w = (sb - sa) / 2 - 1.5 * g
        if kinds[i] == "DR":
            vbox(F, BB, mid - 0.012, mid + 0.012, fd0, fd1, 0.17, 0.885, **kw)
            zz = [0.172, 0.41, 0.648, 0.883]
            for j in range(3):
                if j:
                    hbox(F, BB, fd0, fd1, zz[j] - 0.011, zz[j] + 0.011, sa, mid - 0.012, **kw)
                drawer(F, P, A, BB, sa + g, mid - 0.012 - g, zz[j] + (0.013 if j else 0.0), zz[j + 1] - (0.013 if j < 2 else 0.0), dd, rng)
            door(F, P, A, swung(BB, sb - g, dd, 0.0, -1), sb - mid - 0.012 - 2 * g, zlo, zhi, rng)
        else:
            ajar = 0.55 if i == 3 else (0.03 if i == 0 else 0.0)
            door(F, P, A, swung(BB, sa + g, dd, ajar, 1), w, zlo, zhi, rng)
            door(F, P, A, swung(BB, sb - g, dd, 0.012 if i == 4 else 0.0, -1), w, zlo, zhi, rng)
        if i == 3:                                                        # what the door standing ajar shows
            for s_ in np.arange(sa + 0.07, mid - 0.04, 0.095):
                bottle(Bt, LB, BB.at(s_, 0.36 + rng.normal(0, 0.02), 0.125), rng, "stone", 0.0)
                bottle(Bt, LB, BB.at(s_, 0.3 + rng.normal(0, 0.02), 0.52), rng, "dumpy" if rng.random() < 0.5 else "port", PI)
    fT = frame(BB.o, BB.S, BB.N, Z)
    for (d0, d1), cuts in (((0.0, 0.29), [2.1]), ((0.29, 0.578), [1.4, 3.7])):
        ss = [-0.004] + cuts + [L + 0.004]
        for a, b in zip(ss[:-1], ss[1:]):
            slab(T, fT, [(a + 0.0004, d0 + 0.0004), (b - 0.0004, d0 + 0.0004), (b - 0.0004, d1 - 0.0004), (a + 0.0004, d1 - 0.0004)], 0.96, 1.0, grain=(1, 0), wear=lambda v: 0.5 * smooth(5.95 - v[:, 0], 0.5, 0.58))
    # ---- upper: back board, mirror bays, turned and fluted columns
    hbox(F, BB, 0.0, 0.03, 1.0, 3.12, 0.0, L, mat=1)
    vbox(F, BB, 0.0, 0.025, 0.03, 0.3, 1.0, 2.9)
    vbox(F, BB, L - 0.025, L, 0.03, 0.3, 1.0, 2.9)
    for s in COLS:
        vbox(F, BB, s - 0.055, s + 0.055, 0.03, 0.062, 1.0, 2.9)
    za, zb = bb["mirror"]
    slip = [(-0.004, 0.062), (-0.004, 0.067), (0.003, 0.0695), (0.009, 0.064), (0.009, 0.043), (0.0, 0.043)]
    for k in range(5):
        sa, sb = COLS[k] + 0.055, COLS[k + 1] - 0.055
        hbox(F, BB, 0.03, 0.062, 1.0, za, sa, sb)
        frame4(Gt, BB, sa, sb, za, zb, slip)
        e = 0.0015
        Ps = np.array([[BB.at(s_, 0.0362, z_) for z_ in (za, zb)] for s_ in (sa, sb)])
        Gm.grid(Ps, uv=np.array([[(0.0, 0.0), (0.0, 1.0)], [(1.0, 0.0), (1.0, 1.0)]]), mat=1)
        gc = (0.84, 0.93, 0.87)
        a, b, c, d = sa + e, sb - e, za + e, zb - e
        if k != 3:
            tl = rng.normal(0, 0.0006, 2)
            rings = [[(s_, dd_ + tl[0] * (s_ - a) + tl[1] * (z_ - c), z_) for s_, z_ in pts] for dd_, pts in (
                (0.0366, [(a, c), (b, c), (b, d), (a, d)]), (0.0405, [(a, c), (b, c), (b, d), (a, d)]),
                (0.0426, [(a + 0.013, c + 0.013), (b - 0.013, c + 0.013), (b - 0.013, d - 0.013), (a + 0.013, d - 0.013)]))]
            Gm.tube(BB.fz(np.array(rings)), mat=0, col=gc)
        else:                                                             # this plate is cracked: three shards, each sprung a hair out of plane
            I, E, Ft, Gp = (a + 0.24, c + 0.47), (a, c + 0.66), (a + 0.52, d), (a + 0.4, c)
            j1, j2, j3 = (a + 0.11, c + 0.59), (a + 0.33, c + 0.95), (a + 0.36, c + 0.22)
            for sh in ([(a, c), Gp, j3, I, j1, E], [E, j1, I, j2, Ft, (a, d)], [Gp, (b, c), (b, d), Ft, j2, I, j3]):
                tl = rng.normal(0, 0.0025, 2)
                cs = np.mean(sh, 0)
                rings = [[(s_, dd_ + 0.0004 + tl[0] * (s_ - cs[0]) + tl[1] * (z_ - cs[1]), z_) for s_, z_ in sh] for dd_ in (0.0366, 0.0424)]
                Gm.tube(BB.fz(np.array(rings)), mat=0, col=gc)
    cx = 0.37
    for k, s in enumerate(COLS):
        vbox(F, BB, s - 0.065, s + 0.065, cx - 0.065, cx + 0.065, 1.0, 1.14)
        vbox(F, BB, s - 0.072, s + 0.072, cx - 0.072, cx + 0.072, 1.14, 1.157)
        vbox(F, BB, s - 0.073, s + 0.073, cx - 0.073, cx + 0.073, 1.0, 1.03)
        frame4(F, Run(BB.at(s - 0.065, cx + 0.065, 0), BB.S, BB.N), 0.018, 0.112, 1.045, 1.125, [(-0.008, 0.0), (-0.008, 0.004), (0.0, 0.006), (0.006, 0.003), (0.006, 0.0)])
        prof = [(0.058, 0.0), (0.058, 0.012), (0.064, 0.022), (0.058, 0.034), (0.05, 0.04), (0.05, 0.052), (0.056, 0.062), (0.05, 0.072), (0.0445, 0.08), (0.0435, 0.3),
                (0.043, 0.5), (0.05, 0.508), (0.05, 0.522), (0.044, 0.53), (0.05, 0.538), (0.05, 0.552), (0.0428, 0.56)]
        prof += [(0.0428 - 0.0068 * ((z_ - 0.56) / 1.04) ** 1.5, z_) for z_ in np.arange(0.6, 1.6, 0.04)]
        prof += [(0.036, 1.6), (0.041, 1.606), (0.041, 1.616), (0.036, 1.622), (0.036, 1.635), (0.039, 1.66), (0.048, 1.69), (0.06, 1.712), (0.066, 1.72), (0.06, 1.727),
                 (0.05, 1.74), (0.0005, 1.743)]

        def cmod(th, z):
            fl = 1 - 0.17 * smooth(z, 0.58, 0.66) * (1 - smooth(z, 1.5, 1.58)) * (0.5 + 0.5 * np.cos(12 * th)) ** 2.5
            return fl * (1 + 0.3 * smooth(z, 1.64, 1.71) * (1 - smooth(z, 1.722, 1.73)) * np.abs(np.cos(4 * th)) ** 0.6 - 0.1 * smooth(z, 1.63, 1.66) * (1 - smooth(z, 1.7, 1.72)) * (np.abs(np.sin(8 * th)) < 0.25))
        lathe(Tn, upright(BB.at(s, cx, 1.157), rng.uniform(0, TAU), (rng.normal(0, 0.0015), rng.normal(0, 0.0015))), prof, seg=96, mod=cmod,
              wear=0.0)
        vbox(F, BB, s - 0.075, s + 0.075, cx - 0.075, cx + 0.075, 2.873, 2.9)
    # ---- shelves on shaped brackets, each with a little brass gallery
    fB = lambda s_: frame(BB.at(s_, 0, 0), BB.N, Z, BB.S)
    for zt in bb["shelf_z"]:
        for a, b in ((0.025, 2.9), (2.9, L - 0.025)):
            hbox(F, BB, 0.043, 0.3, zt - 0.024, zt, a + 0.0005, b - 0.0005, wear=0.25)
            mould(F, BB.fs, [(0.3, zt - 0.03), (0.306, zt - 0.03), (0.309, zt - 0.02), (0.306, zt - 0.012), (0.309, zt - 0.004), (0.306, zt + 0.003), (0.3, zt + 0.003)], a + 0.0005, b - 0.0005, wear=0.4)
        for s in COLS + [(COLS[i] + COLS[i + 1]) / 2 for i in range(5)]:
            crv = chaikin([(0.268, zt - 0.03), (0.262, zt - 0.05), (0.215, zt - 0.058), (0.17, zt - 0.075), (0.125, zt - 0.115), (0.105, zt - 0.16), (0.075, zt - 0.185), (0.062, zt - 0.2)], 2)
            poly = np.vstack([[(0.05, zt - 0.024), (0.268, zt - 0.024)], crv, [(0.05, zt - 0.2)]])
            slab(F, fB(s), poly, -0.011, 0.011, grain=(1, 0))
        ss = np.arange(0.05, L - 0.04, 0.165)
        for s in ss:
            lathe(A, upright(BB.at(s, 0.29, zt)), [(0.0048, 0.0), (0.0048, 0.003), (0.0026, 0.006), (0.0038, 0.016), (0.0022, 0.029), (0.0042, 0.034), (0.003, 0.038)], seg=8, mat=K["brass"])
        rail = [BB.at(s, 0.29 + rng.normal(0, 0.0012), zt + 0.036 + rng.normal(0, 0.0008)) for s in np.append(ss - 0.02, ss[-1] + 0.02)]
        sweep(A, rail, circ(0.003, 8), up=Z, mat=K["brass"], wear=lambda v: 0.3 + 0.3 * np.sin(v[:, 1] * 4.0) ** 2)
    # ---- entablature: architrave, frieze with raised gilt lettering, dentil cornice, cresting over the centre bay
    hbox(F, BB, 0.03, 0.452, 2.9, 2.94, 0.0, L)
    hbox(F, BB, 0.03, 0.46, 2.94, 2.966, 0.0, L)
    hbox(F, BB, 0.03, 0.44, 2.966, 3.12, 0.0, L)
    hbox(F, BB, 0.03, 0.44, 3.12, 3.3, 0.0, L)
    for a, b in ((0.2, 0.62), (L - 0.62, L - 0.2)):                     # sunk panels either end of the frieze
        frame4(F, BB, a, b, 2.99, 3.095, [(-0.012, 0.44), (-0.012, 0.447), (-0.004, 0.451), (0.004, 0.447), (0.004, 0.44)])
    text_obj(col, "Lettering", "FINE ALES & STOUT", 0.165, 0.011, M["gilt"], BB.at(L / 2, 0.44, 2.988), -BB.S, Z, bevel=0.0014, space=1.75)
    csec = [(0.44, 3.12), (0.452, 3.124), (0.457, 3.138), (0.457, 3.19), (0.492, 3.193), (0.51, 3.197), (0.512, 3.235), (0.52, 3.24), (0.528, 3.26), (0.546, 3.284),
            (0.55, 3.3), (0.44, 3.3)]
    mould(F, BB.fs, csec, 0.0, L, 1.0, 1.0, cuts=4)
    rsec = [(a - 0.44, z) for a, z in csec]
    for R in (Run(BB.at(0, 0, 0), BB.N, -BB.S), Run(BB.at(L, 0, 0), BB.N, BB.S)):
        mould(F, R.fs, rsec, 0.03, 0.44, 0.0, 1.0)
        for d_ in np.arange(0.06, 0.44, 0.058):
            box(F, R.fz, d_, d_ + 0.032, 0.0, 0.021, 3.146, 3.186)
    for s in np.arange(0.012, L - 0.03, 0.058):
        if rng.random() < 0.025:
            continue                                                      # a dentil or two lost
        box(F, BB.fz, s, s + 0.032 + rng.normal(0, 0.0006), 0.455, 0.478, 3.146, 3.186, tone=rng.uniform(0.3, 0.7))
    sc = (COLS[2] + COLS[3]) / 2
    half = chaikin([(0.56, 3.3), (0.55, 3.345), (0.46, 3.375), (0.33, 3.42), (0.22, 3.49), (0.15, 3.525), (0.105, 3.5), (0.115, 3.46), (0.14, 3.44)], 2)
    right = [(q[0], q[1]) for q in half] + [(0.075, 3.4), (0.06, 3.4), (0.06, 3.43)]
    poly = [(sc + a, z) for a, z in right] + [(sc - a, z) for a, z in reversed(right)]
    slab(F, frame(BB.at(0, 0, 0), BB.S, Z, BB.N), poly, 0.39, 0.42, grain=(1, 0))
    for sg in (-1, 1):
        sweep(F, [BB.at(sc + sg * a, 0.428, z) for a, z in half[:-6]], circ(0.013, 8, 0.016), up=BB.N)
        lathe(F, frame(BB.at(sc + sg * 0.135, 0.42, 3.482), BB.S, Z, BB.N), [(0.036, 0.0), (0.036, 0.006), (0.028, 0.012), (0.02, 0.008), (0.012, 0.014), (0.0005, 0.017)], seg=16,
              mod=lambda th, z: 1 + 0.12 * np.cos(6 * th) * (z < 0.013))
    lathe(Tn, upright(BB.at(sc, 0.405, 3.43)), [(0.05, 0.0), (0.05, 0.012), (0.028, 0.02), (0.02, 0.035), (0.04, 0.06), (0.052, 0.085), (0.048, 0.105), (0.03, 0.118), (0.034, 0.124),
                                                (0.02, 0.132), (0.012, 0.15), (0.016, 0.158), (0.0005, 0.17)], seg=24, mod=lambda th, z: 1 + 0.06 * np.cos(10 * th) * (z > 0.04) * (z < 0.1))
    # ---- two small gas arms on the columns
    for k in (2, 4):
        s = COLS[k]
        lathe(A, upright(BB.at(s, cx, 2.225)), [(0.041, 0.0), (0.046, 0.004), (0.046, 0.022), (0.041, 0.026)], seg=24, caps=False, mat=K["brass"])
        arm = chaikin([BB.at(s, cx + 0.04, 2.238), BB.at(s, cx + 0.12, 2.23), BB.at(s, cx + 0.2, 2.2), BB.at(s, cx + 0.27, 2.2), BB.at(s, cx + 0.315, 2.225), BB.at(s, cx + 0.32, 2.262),
                       BB.at(s, cx + 0.32, 2.288)], 2)
        sweep(A, arm, circ(0.0065, 8), up=BB.S, mat=K["brass"], wear=0.15)
        lathe(A, upright(BB.at(s, cx + 0.32, 2.284)), [(0.008, 0.0), (0.011, 0.004), (0.011, 0.01), (0.006, 0.014), (0.0045, 0.024), (0.0005, 0.025)], seg=10, mat=K["brass"], wear=0.1)
        lathe(A, frame(BB.at(s - 0.012, cx + 0.14, 2.227), BB.N, Z, BB.S), [(0.008, 0.0), (0.008, 0.024), (0.0005, 0.025)], seg=10, mat=K["brass"], wear=0.9)
        box(A, frame(BB.at(s + 0.013, cx + 0.14, 2.227), BB.N, BB.S, Z + 0.5 * BB.N * (k - 3)), -0.003, 0.003, 0.0, 0.004, -0.006, 0.03, mat=K["brass"], wear=0.9)
        lathe(Pp, frame(BB.at(s, cx + 0.32, 2.306), BB.S, BB.N, Z), [(0.0005, 0.0), (0.005, 0.003), (0.017, 0.018), (0.022, 0.032), (0.015, 0.046), (0.0005, 0.054)], seg=16,
              mod=flatmod(9, 10, 0.2), mat=2, wear=lambda v: smooth(v[:, 2], 2.306, 2.335))
    # ---- what stands on the base top
    zt = 1.0005
    for (s, d, nm, kk, cs) in ((1.42, 0.2, "GIN", 1.0, 0), (1.9, 0.21, "RUM", 0.94, 1), (3.5, 0.2, "BRANDY", 1.05, 2), (4.0, 0.21, "WHISKY", 0.97, 0)):
        c_, b_ = [((0.74, 0.69, 0.56), (0.05, 0.08, 0.27)), ((0.7, 0.62, 0.45), (0.25, 0.04, 0.03)), ((0.78, 0.74, 0.63), (0.03, 0.16, 0.08))][cs]
        spirit_barrel(col, A, M, BB, s, d, zt, nm, rng, c_, b_, k=kk, Jd=Jd, ji=("GIN", "RUM", "BRANDY", "WHISKY").index(nm))
    # the till: a mahogany cash-drawer till with a bell
    tr = Run(BB.at(0.34, 0.46, 0), BB.S, BB.N)
    for (a, b, d0, d1, z0, z1) in ((0.0, 0.42, -0.36, 0.0, zt, zt + 0.012), (0.0, 0.42, -0.36, -0.012, zt + 0.012, zt + 0.14), (0.0, 0.012, -0.348, 0.0, zt + 0.012, zt + 0.14),
                                   (0.408, 0.42, -0.348, 0.0, zt + 0.012, zt + 0.14), (-0.006, 0.426, -0.366, 0.008, zt + 0.14, zt + 0.156)):
        vbox(F, tr, a, b, d0, d1, z0, z1, wear=0.4)
    dq = drawer(F, P, A, tr, 0.014, 0.406, zt + 0.014, zt + 0.138, -0.02, rng, out=0.06, C=F)
    for i in range(9):
        coin(A, dq.at(rng.uniform(0.03, 0.36), -rng.uniform(0.01, 0.05), zt + 0.024), rng)
    lathe(A, upright(tr.at(0.3, -0.18, zt + 0.156)), [(0.012, 0.0), (0.012, 0.012), (0.004, 0.016), (0.004, 0.03), (0.04, 0.034), (0.046, 0.04), (0.04, 0.056), (0.022, 0.07), (0.006, 0.075),
                                                      (0.008, 0.082), (0.0005, 0.085)], seg=24, mat=K["brass"], wear=0.5)
    lathe(A, upright(tr.at(0.11, -0.2, zt + 0.156)), [(0.0005, 0.003), (0.04, 0.0), (0.055, 0.012), (0.057, 0.016), (0.04, 0.008), (0.0005, 0.006)], seg=20, mat=K["pewter"])
    for i in range(5):
        coin(A, tr.at(0.11 + rng.normal(0, 0.015), -0.2 + rng.normal(0, 0.015), zt + 0.163 + i * 0.0012), rng)
    # spill jar, clock, rummers, slate, notice, loose bottles
    jr = upright(BB.at(1.66, 0.4, zt))
    lathe(A, jr, [(0.0005, 0.004), (0.03, 0.0), (0.034, 0.004), (0.036, 0.06), (0.03, 0.1), (0.034, 0.112), (0.03, 0.112), (0.026, 0.1), (0.031, 0.06), (0.029, 0.012), (0.0005, 0.012)],
          seg=20, mat=K["ceramic"], col=(0.3, 0.42, 0.3))
    for i in range(12):
        a, tl = rng.uniform(0, TAU), rng.uniform(0.05, 0.22)
        o = jr(np.array([[0.012 * math.cos(a), 0.012 * math.sin(a), 0.014]]))[0]
        lathe(A, frame(o, X, Y, Z + tl * np.array([math.cos(a), math.sin(a), 0])), [(0.0018, 0.0), (0.004, 0.13 + rng.uniform(0, 0.05)), (0.0005, 0.131 + 0.05)], seg=6,
              mat=K["paper"], col=(0.7, 0.62, 0.45))
    cs_ = 2.7
    ck = frame(BB.at(cs_, 0.13, zt), BB.S, Z, BB.N)
    arch = [(0.105 * math.cos(a), 0.2 + 0.105 * math.sin(a)) for a in np.linspace(0, PI, 15)]
    slab(F, ck, [(-0.105, 0.03), (0.105, 0.03)] + arch, 0.0, 0.1, grain=(0, 1), wear=0.2)
    slab(F, ck, [(-0.12, 0.0), (0.12, 0.0), (0.12, 0.022), (0.112, 0.03), (-0.112, 0.03), (-0.12, 0.022)], -0.006, 0.108, grain=(1, 0), wear=0.3)
    cc = BB.at(cs_, 0.2305, zt + 0.2)
    th = np.linspace(0, TAU, 32, endpoint=False)
    Pp.add(cc + np.outer(0.074 * np.cos(th), -BB.S) + np.outer(0.074 * np.sin(th), Z), np.arange(32), [32], np.column_stack([0.5 + 0.5 * np.cos(th), 0.5 + 0.5 * np.sin(th)]),
           mat=1, uvjit=False)
    lathe(A, frame(cc, BB.S, Z, BB.N), [(0.074, 0.0), (0.082, 0.001), (0.085, 0.006), (0.08, 0.011), (0.074, 0.009)], seg=32, loop=True, mat=K["brass"], wear=0.3)
    lathe(A, frame(cc + BB.N * 0.008, BB.S, Z, BB.N), [(0.076, 0.0), (0.066, 0.004), (0.035, 0.008), (0.0005, 0.009), (0.0005, 0.0075), (0.035, 0.0065), (0.066, 0.0025)], seg=32, loop=True,
          mat=K["glass"], col=CLEAR)
    for s in list(np.arange(2.34, 2.56, 0.085)) + list(np.arange(2.86, 3.08, 0.085)):
        for d in (0.14, 0.235):
            if rng.random() < 0.85:
                glass(A, BB.at(s + rng.normal(0, 0.004), d + rng.normal(0, 0.004), zt), rng, "rummer", flip=True)
    tb = math.radians(11)
    up_, out_ = math.cos(tb) * Z - math.sin(tb) * BB.N, math.cos(tb) * BB.N + math.sin(tb) * Z
    so = BB.at(4.62, 0.128, zt)
    fsl = frame(so, BB.S, up_, out_)
    box(A, fsl, -0.105, 0.105, 0.015, 0.315, 0.004, 0.009, mat=K["matte"], col=(0.035, 0.04, 0.045))
    for (a, b, c_, d) in ((-0.125, 0.125, 0.0, 0.022), (-0.125, 0.125, 0.308, 0.33), (-0.125, -0.103, 0.022, 0.308), (0.103, 0.125, 0.022, 0.308)):
        box(A, fsl, a, b, c_, d, 0.0, 0.014, mat=K["deal"], wear=0.5)
    text_obj(col, "Slate_Chalk", "Mrs K   4d\nDan    1/2\nJ.R.   7d\nLizzie  2d\nIIII  III", 0.034, 0.0004, M["matte"], so + up_ * 0.265 + out_ * 0.0092 - BB.S * 0.0, -BB.S, up_,
             colr=(0.8, 0.8, 0.76), plain=True)
    nw, nh, ns, nz = 0.2, 0.27, 3.86, 1.2
    u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 9), indexing="ij")
    curl = 0.02 * smooth(u, 0.7, 1.0) * smooth(1 - v, 0.7, 1.0) + 0.012 * smooth(1 - u, 0.75, 1.0) * smooth(v, 0.8, 1.0) + 0.0012
    Pn = BB.at(ns, 0.0452, nz) + (u * nw)[..., None] * (-BB.S + 0.04 * Z) + (v * nh)[..., None] * (Z + 0.04 * BB.S) + curl[..., None] * BB.N
    Pp.grid(Pn, uv=np.stack([u, v], -1), mat=0)
    for s in np.arange(4.86, 5.24, 0.085):
        bottle(Bt, LB, BB.at(s, 0.16 + rng.normal(0, 0.03), zt), rng, BKINDS[int(rng.integers(len(BKINDS)))], PI + rng.normal(0, 0.5))
    bottle(Bt, LB, BB.at(0.22, 0.2, zt), rng, "case", PI)
    bottle(Bt, LB, BB.at(0.9, 0.16, zt), rng, "champ", PI)
    glass(A, BB.at(0.86, 0.3, zt), rng, "wine", dregs=True)
    # ---- the bottles and glasses on the three shelves
    nb = 0
    for iz, zs in enumerate(bb["shelf_z"]):
        for k in range(5):
            nb += shelf_fill(Bt, LB, BB, COLS[k] + 0.075, COLS[k + 1] - 0.07, zs + 0.0003, rng, lying=(iz == 1 and k == 1))
    print("PUB2 bar: bottles on the shelves", nb)
    F.obj("Backbar_Joinery", col, 0.0018)
    P.obj("Backbar_Panels", col, 0.0012)
    T.obj("Backbar_Top", col, 0.003, 3)
    A.obj("Backbar_Things", col, 0.0006)
    Gm.obj("Backbar_Mirror", col, 0.0005, 1)
    Tn.obj("Backbar_Turned", col, 0.0)
    Gt.obj("Backbar_Gilt", col, 0.0008)
    Bt.obj("Backbar_Bottles", col, 0.0005, 1)
    LB.obj("Backbar_Labels", col, 0.0, solid=0.0002)
    Pp.obj("Backbar_Paper", col, 0.0, solid=0.0003)
    Jd.obj("Backbar_JarNames", col, 0.0, solid=0.0002)


# ====================================================================================================== casks, stillage, floor
def cask(S, A, o, G, U, rng, L=0.7, rb=0.275, rh=0.225, tapped=None, bung=True):
    """A coopered cask: separate staves with a bilge, heads of several boards set in the croze, six riveted iron hoops."""
    o, G, U = np.asarray(o, np.float64), np.asarray(G, np.float64), np.asarray(U, np.float64)
    Bx = np.cross(U, G)
    fr = frame(o, Bx, U, G)
    t = 0.024

    def R(g):
        return rh + (rb - rh) * (1 - (2 * np.asarray(g) / L) ** 2)
    n = 19
    w = rng.uniform(0.8, 1.25, n)
    edges = np.concatenate([[0], np.cumsum(w)]) / w.sum() * TAU + rng.uniform(0, TAU)
    gs = np.linspace(-L / 2, L / 2, 11)
    hoops = [(s * L * f, f > 0.4) for f in (0.47, 0.345, 0.17) for s in (-1, 1)]
    for i in range(n):
        a0, a1 = edges[i] + 0.004, edges[i + 1] - 0.004
        am = (a0 + a1) / 2
        dr = rng.normal(0, 0.0012)
        rings, wr = [], []
        for g in gs + rng.normal(0, 0.0015) * (np.abs(gs) > L / 2 - 0.01):
            r = float(R(g)) + dr
            rings.append([(r * math.cos(a), r * math.sin(a), g) for a in (a0, am, a1)] + [((r - t) * math.cos(a), (r - t) * math.sin(a), g) for a in (a1, am, a0)])
            st = max(math.exp(-((g - gh) / 0.04) ** 2) for gh, _ in hoops)
            wr += [0.15 + 0.75 * st * (0.35 + 0.65 * max(-math.sin(a), 0.0)) for a in (a0, am, a1, a1, am, a0)]
        S.tube(fr(np.array(rings)), wear=np.array(wr))
    for sg in (-1, 1):                                                    # heads
        g0 = sg * (L / 2 - 0.03)
        Rh = float(R(g0)) - t + 0.003
        ph = rng.uniform(-0.5, 0.5) * 0.2                      # the head boards run near enough upright for the brand to read straight
        A1, B1 = math.cos(ph) * Bx + math.sin(ph) * U, -math.sin(ph) * Bx + math.cos(ph) * U
        cuts = [-0.995 * Rh, Rh * rng.uniform(-0.55, -0.4), Rh * rng.uniform(-0.08, 0.08), Rh * rng.uniform(0.4, 0.55), 0.995 * Rh]
        if sg == -1:
            cask.head = dict(ph=ph, cuts=cuts, A1=A1, B1=B1, g0=g0)
        for x0, x1 in zip(cuts[:-1], cuts[1:]):
            xs = np.linspace(x0 + 0.0005, x1 - 0.0005, 8)
            ys = np.sqrt(np.maximum(Rh * Rh - xs * xs, 1e-8))
            poly = np.vstack([np.column_stack([xs, -ys]), np.column_stack([xs[::-1], ys[::-1]])])
            dz = rng.normal(0, 0.001) * 0.2
            slab(S, frame(o + G * (g0 + dz), A1, B1, G), poly, 0.0, -sg * 0.02, grain=(0, 1), wear=rng.uniform(0.1, 0.5))
    for gh, chime in hoops:
        wd = 0.042 if chime else 0.032
        g0, g1 = max(gh - wd / 2, -L / 2), min(gh + wd / 2, L / 2)
        lathe(A, fr, [(float(R(g0)) + 0.0006, g0), (float(R(g1)) + 0.0006, g1), (float(R(g1)) + 0.0034, g1), (float(R(g0)) + 0.0034, g0)], seg=48, loop=True, mat=K["iron"])
        ar = rng.uniform(0.3, 2.8)
        for k in (-1, 1):
            rr = float(R(gh)) + 0.0032
            pos = fr(np.array([[rr * math.cos(ar), rr * math.sin(ar), gh + k * wd * 0.22]]))[0]
            rad = math.cos(ar) * Bx + math.sin(ar) * U
            lathe(A, frame(pos, G, np.cross(rad, G), rad), [(0.0048, 0.0), (0.004, 0.002), (0.0005, 0.003)], seg=7, mat=K["iron"])
    if bung:
        lathe(A, frame(o + G * 0.02 + U * (rb - 0.006), Bx, G, U), [(0.031, 0.0), (0.031, 0.009), (0.013, 0.009), (0.013, 0.005), (0.0005, 0.005)], seg=16, mat=K["deal"], wear=0.2)
    if tapped:
        return tap(A, o - G * (L / 2 - 0.028) - U * rh * 0.66, -G, rng, 1.0, mat=tapped[0], col=tapped[1], wear=0.5)
    return None


def stillage(col, sp, M):
    S = Asm(81, [M["oak"]])
    W = Asm(82, [M["dealwet"]])
    A = small(M, 83)
    rng = A.rng
    cz, cy, Lc = 1.07, 5.01, 0.7
    xs = [3.55, 4.4, 5.25]
    fx, fy, fzv = frame((0, 0, 0), Y, Z, X), frame((0, 0, 0), X, Z, Y), frame((0, 0, 0), X, Y, Z)
    damp = lambda v: np.clip(0.75 - v[:, 2] * 0.7 + 0.2 * np.sin(v[:, 0] * 5.0), 0.1, 1.0)
    ry = (4.8, 5.22)
    for y in ry:
        box(W, fx, y - 0.045, y + 0.045, 0.69, 0.8, 3.14, 5.66, cuts=8, wear=damp)
        for x in (3.2, 3.975, 4.825, 5.6):
            box(W, fzv, x - 0.045 + rng.normal(0, 0.002), x + 0.045, y - 0.045, y + 0.045, -SINK, 0.69, cuts=3, wear=damp)
            lathe(W, frame((x, y - 0.046 if y < 5 else y + 0.046, 0.745), X, Z, (0, -1.0 if y < 5 else 1.0, 0)), [(0.009, -0.01), (0.009, 0.004), (0.006, 0.007), (0.0005, 0.0075)], seg=7, wear=0.2)
    box(W, fx, ry[1] - 0.03, ry[1] + 0.03, 0.3, 0.38, 3.2, 5.6, cuts=6, wear=damp)
    for x in (3.2, 3.975, 4.825, 5.6):
        box(W, fy, x - 0.032, x + 0.032, 0.2, 0.275, ry[0] - 0.04, ry[1] + 0.04, wear=damp)
    for x in (3.2 - 0.05, 5.6 + 0.05):                                    # raking braces at the ends
        d = np.array([0.0, ry[1] - ry[0], 0.4])
        ln = np.linalg.norm(d)
        d = d / ln
        box(W, frame((x, ry[0], 0.29), X, np.cross(d, X), d), -0.02, 0.02, -0.03, 0.03, -0.04, ln + 0.04, wear=damp)
    Dc = Asm(84, [])
    marks = [("stencil", 3.0), ("brand", 3.0), ("stencil", 3.0)]
    for i, x in enumerate(xs):
        c = np.array([x + rng.normal(0, 0.01), cy + rng.normal(0, 0.008), cz + rng.normal(0, 0.004)])
        roll = rng.normal(0, 0.2)
        U = math.cos(roll) * Z + math.sin(roll) * X
        kk = rng.uniform(0.97, 1.03)
        mouth = cask(S, A, c, Y, U, rng, Lc, 0.275 * kk, 0.225 * kk, tapped=("brass", (1, 1, 1)) if i != 1 else ("deal", (1, 1, 1)))
        hd = cask.head                                                    # stencilled or branded into the head boards, broken at their joints and by the grain
        Bx = np.cross(U, Y)
        exw = -(math.cos(hd["ph"]) * Bx + math.sin(hd["ph"]) * U)
        eyw = -math.sin(hd["ph"]) * Bx + math.cos(hd["ph"]) * U
        head_c = c + Y * hd["g0"]
        for (nm, wd, ht, xo, yo, rot_) in ((("cask_%s_%d" % (CASK_MARKS[i][0], i)), 0.29, 0.2175, 0.0, 0.03, 0.0), (("cask_chalk_%d" % i), 0.17, 0.085, 0.045, -0.115, rng.normal(0, 0.1))):
            cr, sr = math.cos(rot_), math.sin(rot_)
            ax, ay = exw * cr + eyw * sr, -exw * sr + eyw * cr
            ctr = head_c + exw * xo + eyw * yo - Y * 0.0005
            seams = [0.5 + (-cut - xo) / wd for cut in hd["cuts"][1:-1]]
            Dc.mats.append(mat_decal("mark_%d_%s" % (i, nm[5:10]), TEX / (nm + ".png"), seams, 0.75, 0.5 if nm.startswith("cask_brand") else 0.0))
            Pq = np.array([[ctr - ax * wd / 2 - ay * ht / 2, ctr - ax * wd / 2 + ay * ht / 2], [ctr + ax * wd / 2 - ay * ht / 2, ctr + ax * wd / 2 + ay * ht / 2]])
            Dc.grid(Pq, uv=np.array([[(0.0, 0.0), (0.0, 1.0)], [(1.0, 0.0), (1.0, 1.0)]]), mat=len(Dc.mats) - 1)
        note_gap("cask head mark", 0.0005)
        for y in ry:                                                      # scotches wedging the cask on the rails
            rr = 0.225 * kk + 0.05 * kk * (1 - (2 * (y - c[1]) / Lc) ** 2) + 0.004
            for sg in (-1, 1):
                pts = []
                for dx in (0.07, 0.11, 0.15, 0.175):
                    pts.append((sg * dx, c[2] - math.sqrt(rr * rr - dx * dx) - 0.8))
                poly = [(sg * 0.06, 0.0), (sg * 0.185, 0.0), (sg * 0.185, pts[-1][1] + 0.004)] + pts[::-1]
                slab(W, frame((c[0], y + rng.normal(0, 0.01), 0.8), X, Z, Y), poly, -0.035, 0.035, grain=(1, 0), wear=0.4)
        if i == 1:
            bucket(A, (mouth[0], mouth[1] + 0.005, -SINK), rng, water=0.3)
        else:
            lathe(A, upright((mouth[0] + rng.normal(0, 0.015), mouth[1], -SINK)), [(0.0005, 0.004), (0.085, 0.0), (0.1, 0.004), (0.115, 0.03), (0.118, 0.034), (0.112, 0.033), (0.096, 0.012), (0.0005, 0.011)],
                  seg=24, mod=dents(rng, 4, 0.0, 0.03, 0.004), mat=K["pewter"], wear=0.1)
            lathe(A, upright((mouth[0], mouth[1], -SINK)), [(0.0005, 0.012), (0.096, 0.013), (0.104, 0.02), (0.0005, 0.02)], seg=24, mat=K["liquid"], col=PORTER)
    film(A, (4.42, 4.72, 0.0), rng, 0.75, 0.17, mat=K["liquid"], col=(0.12, 0.08, 0.04))
    film(A, (3.5, 4.66, 0.0), rng, 0.2, 0.11, mat=K["liquid"], col=(0.12, 0.08, 0.04))
    S.obj("Stillage_Casks", col, 0.0015)
    W.obj("Stillage_Rack", col, 0.003, 3)
    A.obj("Stillage_Things", col, 0.0007)
    Dc.obj("Stillage_Marks", col, 0.0, solid=0.0002)


def floor_things(col, sp, M):
    W = Asm(91, [M["dealwet"]])
    A = small(M, 92)
    S = Asm(93, [M["oak"]])
    LB = Asm(94, [M["paper"]] + M["labels"])
    rng = A.rng
    for (y0, y1) in ((-4.42, -2.96), (-2.9, -1.44), (-1.38, -0.1)):
        a = rng.normal(0, 0.012)
        A_, B_ = rotz(a)
        c = np.array([3.72 + rng.normal(0, 0.015), (y0 + y1) / 2, 0.0])
        ln = (y1 - y0) / 2
        fsl, fbe = frame(c, A_, Z, B_), frame(c, B_, Z, A_)
        for b in (-ln + 0.12, 0.0, ln - 0.12):
            box(W, fbe, b - 0.024, b + 0.024, -SINK, 0.042, -0.268, 0.268, wear=0.9)         # the bearers stop short of the slat edges: no block left sticking out
        for i in range(6):
            a0 = -0.2775 + i * 0.096 + rng.normal(0, 0.003)
            sh = rng.uniform(0.03, 0.09) if rng.random() < 0.12 else 0.0     # a slat broken short, never so short that a bearer end is left bare
            box(W, fsl, a0, a0 + 0.075 + rng.normal(0, 0.003), 0.042, 0.064 + rng.normal(0, 0.0015), -ln + rng.uniform(0, 0.012), ln - sh - rng.uniform(0, 0.012), cuts=5,
                wear=lambda v: np.clip(0.55 + 0.45 * np.sin(v[:, 1] * 3.3 + v[:, 0] * 9.0), 0, 1))
    note_gap("duckboard bearer on floor", 0.0)
    film(A, (3.72, -2.1, 0.0), rng, 0.3, 0.55, mat=K["liquid"], col=(0.1, 0.075, 0.045))
    film(A, (3.66, -3.75, 0.0), rng, 0.22, 0.32, mat=K["liquid"], col=(0.1, 0.075, 0.045))
    film(A, (4.25, -0.9, 0.0), rng, 0.2, 0.3, mat=K["liquid"], col=(0.1, 0.075, 0.045))
    crate(A, LB, (4.0, -0.62, -SINK), 0.14, rng)
    crate(A, LB, (4.02, -0.6, 0.238), 0.55, rng, bottles=True)
    crate(A, LB, (5.1, 0.32, -SINK), -0.2, rng)
    cask(S, A, (3.78, 0.4, 0.33 - SINK), Z, X, rng, 0.66, 0.26, 0.215)
    glass(A, (3.74, 0.46, 0.33 * 2 - 0.03 - SINK + 0.0005), rng, "tumbler", dregs=True)
    W.obj("Floor_Duckboards", col, 0.0025)
    A.obj("Floor_Things", col, 0.0008)
    S.obj("Floor_Cask", col, 0.0015)
    LB.obj("Floor_Labels", col, 0.0, solid=0.0002)


def wicket(col, sp, M):
    F = Asm(96, [M["mahog"], M["deal"]])
    P = Asm(97, [M["mahog"]])
    A = small(M, 98)
    rng = A.rng
    ang = math.radians(13)
    S = np.array([math.sin(ang), -math.cos(ang), 0.0])
    N = np.array([-math.cos(ang), -math.sin(ang), 0.0])
    run = Run((2.95, -4.66, 0), S, N)
    w = 0.74
    framed(F, P, run, 0.0, w, 0.14, 0.86, -0.014, 0.028, stile=0.07, rail_b=0.1, rail_t=0.075, zone=1.0)
    vbox(F, run, 0.0, 0.07, -0.014, 0.014, 0.86, 0.985, zone=1.0)
    vbox(F, run, w - 0.07, w, -0.014, 0.014, 0.86, 0.985, zone=1.0)
    for s in np.arange(0.118, w - 0.09, 0.063):
        k = rng.uniform(0.94, 1.06)
        lathe(F, upright(run.at(s, 0, 0.858)), [(0.009, 0.0), (0.011, 0.006), (0.007, 0.014), (0.012 * k, 0.04), (0.014 * k, 0.055), (0.007, 0.085), (0.007, 0.105), (0.011, 0.118),
                                                (0.009, 0.128)], seg=10, zone=1.0)
    hbox(F, run, -0.024, 0.024, 0.985, 1.015, -0.006, w + 0.006, zone=1.0, wear=lambda v: 0.6 * smooth(v[:, 2], 0.99, 1.012))
    for z in (0.3, 0.8):
        lathe(A, frame(run.at(-0.007, 0.0, z - 0.035), run.S, run.N, Z), [(0.0005, 0.0), (0.0065, 0.001), (0.0065, 0.07), (0.004, 0.074), (0.0005, 0.075)], seg=8, mat=K["brass"])
    box(A, run.fs, 0.014, 0.019, 0.78, 0.81, w - 0.12, w + 0.02, mat=K["brass"], wear=0.6)
    lathe(A, frame(run.at(w - 0.1, 0.019, 0.795), run.S, Z, run.N), [(0.009, 0.0), (0.009, 0.01), (0.006, 0.014), (0.0005, 0.015)], seg=10, mat=K["brass"], wear=0.9)
    pfr = frame((2.95, -5.415, 0), X, Y, Z)
    box(F, pfr, -0.035, 0.035, -0.035, 0.035, -SINK, 1.0, zone=1.0)
    box(F, pfr, -0.042, 0.042, -0.042, 0.042, 1.0, 1.018, zone=1.0)
    lathe(F, upright((2.95, -5.415, 1.018)), [(0.03, 0.0), (0.02, 0.008), (0.016, 0.016), (0.034, 0.04), (0.036, 0.055), (0.026, 0.075), (0.008, 0.086), (0.0005, 0.088)], seg=16, wear=0.6)
    box(F, frame((2.95, -4.6, 0), X, Y, Z), -0.04, 0.04, -0.07, -0.05, 0.12, 1.0, zone=1.0)       # hanging stile on the counter end
    F.obj("Wicket", col, 0.002)
    P.obj("Wicket_Panel", col, 0.0015)
    A.obj("Wicket_Brass", col, 0.0006)


# ====================================================================================================== build
def build(col, spec):
    LAB_CT.clear()
    GAPS.clear()
    M = make_materials()
    counter(col, spec, M)
    foot_rail(col, spec, M)
    engines(col, spec, M)
    under_counter(col, spec, M)
    counter_dressing(col, spec, M)
    back_bar(col, spec, M)
    stillage(col, spec, M)
    floor_things(col, spec, M)
    wicket(col, spec, M)
    for kind, g in sorted(GAPS.items()):
        print("PUB2 bar gap %-22s n=%4d  min %+.4f m  max %+.4f m" % (kind, len(g), min(g), max(g)))
