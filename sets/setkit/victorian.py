"""setkit.victorian: the Ten Bells pub's generators (pub2/shell, frontage, bar, furnishings) opened up for any Victorian room.

Walls are described once by a Room (plan points with the room on the LEFT, so anticlockwise) and every wall function
takes (room, wall index, a) where a runs along that wall from its first point. The pub files are loaded as private
copies through core.src and never edited; their module constants are swapped only for the length of one call.
"""
import math
from contextlib import contextmanager
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import core

PI = math.pi
GAS = (1.0, 0.72, 0.4)
ROUGH, GAP = 0.06, 0.15
_MATS = {}


# ------------------------------------------------------------------------------------------------ loading the pub parts
def _sh():
    m = core.src("shell", "pub2")
    m.MPFX = "MAT_vic_"
    return m


def _fr():
    m = core.src("frontage", "pub2")
    m.MP = "MAT_vic_fr_"
    return m


def _ba():
    m = core.src("bar", "pub2")
    m.MP = "MAT_vic_ba_"
    return m


def _fu():
    m = core.src("furnishings", "pub2")
    m.MP = "MAT_vic_fu_"
    return m


def _cached(key, make):
    """Materials (or a dict of them) made once for the open file."""
    if key in _MATS:
        try:
            v = _MATS[key]
            for m in (v.values() if isinstance(v, dict) else [v]):
                for k in (m if isinstance(m, list) else [m]):
                    k.name
            return v
        except ReferenceError:                                  # a new file was opened since
            pass
    _MATS[key] = make()
    return _MATS[key]


def _pub():
    return core.src("spec", "pub2")


def _shm():
    return _cached("sh", lambda: _sh().materials(_pub()))


def _frm():
    def make():
        fr = _fr()
        M = fr.make_materials()
        M["g_clear"] = fr.m_glass("glass_clear", "clear")
        return M
    return _cached("fr", make)


def _bam():
    return _cached("ba", lambda: _ba().make_materials())


def _fum():
    return _cached("fu", lambda: _fu().materials(_pub()))


@contextmanager
def _as(mod, name, seed=0, **patch):
    """Run a pub function under another name prefix and seed, with some of its globals swapped."""
    key = "PFX" if hasattr(mod, "PFX") else "PRE"
    patch[key] = name + "_"
    if seed and hasattr(mod, "Geo"):
        base = mod.Geo
        patch.setdefault("Geo", type("Geo", (base,), {"__init__": lambda self, s: base.__init__(self, s + 1000 * seed)}))
    held = {k: getattr(mod, k) for k in patch}
    for k, v in patch.items():
        setattr(mod, k, v)
    try:
        yield mod
    finally:
        for k, v in held.items():
            setattr(mod, k, v)


def wood(paint="mahogany"):
    """Joinery wood for the shell generators: "mahogany", "deal" (bare, dirty), "dark" (stained), or an (r, g, b) paint
    worn through to pale wood at the edges."""
    if paint in ("mahogany", "deal"):
        return _shm()[paint]
    c = (0.035, 0.02, 0.012) if paint == "dark" else paint
    nm = "wood_" + "_".join(str(int(x * 1000)) for x in c)
    return _cached(nm, lambda: _sh().m_wood(nm, [(0.3, tuple(x * 0.7 for x in c)), (0.5, tuple(c)), (0.7, tuple(x * 1.3 for x in c))], (0.24, 0.17, 0.1), gloss=0.32))


def _bar_wood(paint):
    M = _bam()
    if paint in ("mahogany", "deal"):
        return M["mahog" if paint == "mahogany" else "deal"]
    c = (0.035, 0.02, 0.012) if paint == "dark" else paint
    nm = "paint_" + "_".join(str(int(x * 1000)) for x in c)
    return _cached("ba" + nm, lambda: _ba().mat_wood(nm, [(0.25, tuple(x * 0.65 for x in c)), (0.5, tuple(c)), (0.78, tuple(x * 1.3 for x in c))], rough=(0.34, 0.7)))


# ------------------------------------------------------------------------------------------------ the room
class Opening:
    """A clear hole in a wall, a0..a1 along it and z0..z1 up. rough: how much larger the hole in the finishes is (frames
    cover it). gap: how far beyond the clear opening mouldings stop."""

    def __init__(self, a0, a1, z0, z1, rough=ROUGH, gap=GAP):
        self.a0, self.a1, self.z0, self.z1, self.rough, self.gap = a0, a1, z0, z1, rough, gap

    @property
    def hole(self):
        r = self.rough
        return (self.a0 - r, self.a1 + r, self.z0 - r if self.z0 > 0.01 else -1.0, self.z1 + r)

    @property
    def stop(self):
        g = self.gap
        return (self.a0 - g, self.a1 + g, self.z0 - g if self.z0 > 0.01 else -1.0, self.z1 + g)


def fire_opening(a, scale=1.0):
    """The hole a `fireplace` of that scale needs in its wall, centred at a."""
    op = Opening(a - 0.42 * scale, a + 0.42 * scale, 0.0, 0.95 * scale, 0.0)
    op.gap = 0.315 * scale
    return op


class Room:
    """points: plan corners with the room on the left; openings: {wall index: [Opening, ...]}; closed=False for an open run."""

    def __init__(self, points, openings=None, closed=True):
        sh = _sh()
        P = [np.array(p, float) for p in points]
        n = len(P)
        m = n if closed else n - 1
        self.closed, self.openings = closed, {i: list((openings or {}).get(i, [])) for i in range(m)}
        seg = [(P[i], P[(i + 1) % n]) for i in range(m)]
        turn = []
        for i in range(n):
            if not closed and i in (0, n - 1):
                turn.append(True)
                continue
            d0, d1 = P[i] - P[i - 1], P[(i + 1) % n] - P[i]
            turn.append(d0[0] * d1[1] - d0[1] * d1[0] > 0)
        self.faces = [sh.Face(a, b, turn[i], turn[(i + 1) % n]) for i, (a, b) in enumerate(seg)]
        for i, f in enumerate(self.faces):
            for o in self.openings[i]:
                f.holes.append(o.hole)
                f.gaps.append(o.stop)

    def at(self, wall, a, z=0.0, d=0.0):
        """World point: a along the wall, z up, d out of it into the room."""
        return tuple(float(v) for v in self.faces[wall].P(a, z, d))

    def normal(self, wall):
        return (float(self.faces[wall].N[0]), float(self.faces[wall].N[1]), 0.0)

    def along(self, wall):
        return (float(self.faces[wall].A[0]), float(self.faces[wall].A[1]), 0.0)

    def length(self, wall):
        return self.faces[wall].L

    def matrix(self, wall, a, z=0.0):
        """Local x = to the viewer's right, y = out through the wall, z up (the frontage generators' frame)."""
        A, N, o = self.along(wall), self.normal(wall), self.at(wall, a, z)
        return Matrix(((-A[0], -N[0], 0, o[0]), (-A[1], -N[1], 0, o[1]), (0, 0, 1, o[2]), (0, 0, 0, 1)))

    def hang(self, wall, a, z):
        """The furnishings generators' frame: x to the viewer's right, y out of the wall into the room."""
        A, N = self.along(wall), self.normal(wall)
        return _fu().Fr(self.at(wall, a, z), M=np.array([(-A[0], -A[1], 0), N, (0, 0, 1)], float))


# ------------------------------------------------------------------------------------------------ fields shared by the finishes
def _fields(blobs, fi, A, Z, seed):
    """0..1 field from [(wall, a, z, radius)]: 1 in the middle, 0.5 at the radius, with a ragged edge."""
    vn = _sh().vnoise
    out = np.zeros(A.shape)
    for k, (w, a, z, r) in enumerate(blobs or ()):
        if w == fi:
            d = np.hypot(A - a, (Z - z) * 0.85) / r
            out = np.maximum(out, np.clip(1.0 - 0.5 * d, 0, 1) + 0.0)
    if blobs:
        out = np.where(out > 0.02, np.clip(out + 0.34 * (vn(A * 3.1 + 7 * seed, Z * 3.1, seed) - 0.5) + 0.2 * (vn(A * 11, Z * 11, seed + 3) - 0.5), 0, 1), 0.0)
    return out


def _soot(flames, P):
    """Smoke staining above flames [(x, y, z)]: a plume that widens as it climbs."""
    sm = _sh().smooth
    out = np.zeros(P.shape[:-1])
    for x, y, z in flames or ():
        up = P[..., 2] - z
        d = np.hypot(P[..., 0] - x, P[..., 1] - y)
        out = np.maximum(out, 0.75 * np.exp(-(d / (0.2 + 0.3 * np.clip(up, 0, 2))) ** 2) * sm(up, -0.1, 0.5) * (1.0 - 0.45 * sm(up, 0.5, 1.8)))
    return out


def _unduly(P, amp=0.003):
    """Hand-laid plaster is never flat: one slow wave shared by the plaster and whatever is pasted on it."""
    vn = _sh().vnoise
    q = P[..., 0] * 1.0 + P[..., 1] * 1.31
    return amp * (vn(q * 1.7, P[..., 2] * 1.7, 41) - 0.5) + amp * 0.5 * (vn(q * 5.1, P[..., 2] * 5.1, 43) - 0.5)


def _lines(lo, hi, step, extra):
    v = np.concatenate([np.linspace(lo, hi, max(2, int(math.ceil((hi - lo) / step)) + 1)), [e for e in extra if lo < e < hi]])
    v = np.unique(np.round(v, 5))
    return v


def _masked(g, P, uv, keep, flip=True, **kw):
    """A grid (nu, nv, 3) with only the cells in `keep` (nu-1, nv-1)."""
    nu, nv = P.shape[:2]
    idx = np.arange(nu * nv).reshape(nu, nv)
    q = [idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]]
    if flip:
        q = [q[0], q[3], q[2], q[1]]
    q = np.stack(q, -1)[keep]
    if len(q) == 0:
        return
    g.add(P.reshape(-1, 3), q.ravel(), np.full(len(q), 4), uv.reshape(-1, 2)[q.ravel()], **kw)


def _cells(aa, zz, holes):
    am, zm = (aa[:-1] + aa[1:]) / 2, (zz[:-1] + zz[1:]) / 2
    AM, ZM = np.meshgrid(am, zm, indexing="ij")
    keep = np.ones(AM.shape, bool)
    for a0, a1, z0, z1 in holes:
        keep &= ~((AM > a0) & (AM < a1) & (ZM > z0) & (ZM < z1))
    return keep


def _hole_lines(holes):
    return [v for h in holes for v in h[:2]], [v for h in holes for v in h[2:]]


# ------------------------------------------------------------------------------------------------ finishes: materials
def m_plaster(colour=(0.34, 0.31, 0.25), under="brick", cracks=0.5, sheen=0.1):
    """Distempered or painted lime plaster. p2col = (damp, soot, loss)."""
    nm = "plaster_" + "_".join(str(int(x * 1000)) for x in colour) + "_" + under + str(int(cracks * 100))

    def make():
        sh = _sh()
        q = sh.NT(nm)
        damp, soot, loss = q.sep(q.col)
        n1 = q.noise(q.obj, 1.5, 5.0, 0.65, 0.5)
        n2 = q.noise(q.obj, 8.0, 5.0, 0.7)
        n3 = q.noise(q.obj, 70.0, 4.0, 0.65)
        brush = q.noise(q.mapping(q.obj, (14.0, 14.0, 60.0), (0.5, 0.3, 0.2)), 1.0, 3.0, 0.6)
        col = q.mix(1.0, colour, q.ramp(q.add(q.mul(n1, 0.7), q.mul(brush, 0.3)), [(0.3, (0.7, 0.67, 0.6)), (0.55, (1.0, 0.99, 0.96)), (0.75, (1.14, 1.12, 1.08))]), "MULTIPLY")
        flake = q.mul(q.step(n2, 0.6, 0.64), q.step(n1, 0.42, 0.6))
        col = q.mix(q.mul(flake, 0.45), col, (0.46, 0.43, 0.36))                              # distemper gone to the older coat
        dirt = q.step(q.add(n1, q.mul(n2, 0.4)), 0.62, 0.95)
        col = q.mix(q.mul(dirt, 0.5), col, (0.09, 0.07, 0.045))
        dm = q.add(damp, q.mul(q.sub(q.add(q.mul(n1, 0.6), q.mul(n2, 0.4)), 0.5), 0.55))
        wet = q.step(dm, 0.38, 0.52)
        tide = q.mul(q.step(q.math("ABSOLUTE", q.sub(dm, 0.43)), 0.0, 0.04, 1.0, 0.0), q.step(damp, 0.05, 0.2))
        col = q.mix(q.mul(wet, 0.62), col, q.mix(n2, (0.055, 0.05, 0.03), (0.15, 0.135, 0.09)))
        col = q.mix(q.mul(tide, 0.5), col, (0.1, 0.065, 0.03))
        mould_ = q.mul(q.step(q.noise(q.obj, 34.0, 3.0, 0.7), 0.6, 0.68), q.step(dm, 0.5, 0.75))
        col = q.mix(q.mul(mould_, 0.8), col, (0.012, 0.016, 0.01))
        col = q.mix(q.mul(q.mul(soot, q.step(n1, 0.1, 0.9, 0.7, 1.0)), 0.88), col, (0.02, 0.016, 0.012))
        wob = q.N("ShaderNodeVectorMath")
        wob.operation = "ADD"
        q.L(q.obj, wob.inputs[0])
        q.L(q.comb(q.mul(n2, 0.35), q.mul(n1, 0.3), q.mul(q.noise(q.obj, 5.0, 3.0), 0.35)), wob.inputs[1])
        ck = q.voro(wob.outputs[0], 1.35).outputs["Distance"]
        crack = q.mul(q.step(ck, 0.0, 0.0045, 1.0, 0.0), q.step(q.noise(q.obj, 0.9, 2.0), 0.66 - 0.3 * cracks, 0.76 - 0.3 * cracks))
        col = q.mix(q.mul(crack, 0.85), col, (0.02, 0.016, 0.012))
        ls = q.add(loss, q.mul(q.sub(q.add(q.mul(n2, 0.6), q.mul(n3, 0.4)), 0.5), 0.4))
        gone = q.mul(q.step(ls, 0.5, 0.515), q.step(loss, 0.1, 0.2))
        deep = q.mul(q.step(ls, 0.74, 0.755), q.step(loss, 0.1, 0.2))
        rim = q.mul(q.mul(q.step(ls, 0.478, 0.5), q.sub(1.0, gone)), q.step(loss, 0.1, 0.2))
        col = q.mix(q.mul(rim, 0.6), col, (0.5, 0.47, 0.4))
        coat = q.mix(n3, (0.12, 0.09, 0.055), (0.25, 0.2, 0.135))
        if under == "brick":
            below = q.mix(1.0, q.image("surfaces/london_stock_brick_color.png", q.mapping(q.uv, (1 / 2.03, 1 / 2.03, 1.0))), (0.5, 0.42, 0.34), "MULTIPLY")
        else:                                                                                 # laths
            x, y, z = q.sep(q.obj)
            lane = q.math("FRACT", q.mul(q.add(z if under == "lath" else y, q.mul(n1, 0.02)), 1 / 0.036))
            below = q.mix(q.step(lane, 0.72, 0.76), q.mix(n2, (0.07, 0.048, 0.028), (0.16, 0.115, 0.07)), (0.006, 0.005, 0.004))
        col = q.mix(gone, col, coat)
        col = q.mix(deep, col, below)
        q.set(color=col, rough=q.sub(q.add(0.82 - sheen, q.mul(n3, 0.14)), q.mul(wet, 0.18)), spec=0.25)
        h = q.sub(q.add(q.add(q.mul(n3, 0.12), q.mul(brush, 0.2)), q.mul(n2, 0.22)), q.add(q.mul(crack, 0.9), q.add(q.mul(gone, 2.0), q.mul(deep, 2.5))))
        q.bump(h, 0.6, 0.003)
        return q.m
    return _cached(nm, make)


PATTERNS = {"sprig": "wall_sprig_drab", "damask": "wall_damask_faded", "flock": "wall_flock_red", "anaglypta": "dado_anaglypta_brown"}


def m_paper(pattern="sprig", tint=(0.75, 0.7, 0.6), smoke=0.4, tile=1.07):
    """Printed wallpaper. p2col = (damp, soot, torn): torn past one half is a hole with a white fibrous edge."""
    nm = "paper_%s_%s_%d" % (pattern, "_".join(str(int(x * 100)) for x in tint), smoke * 100)

    def make():
        q = _sh().NT(nm)
        damp, soot, torn = q.sep(q.col)
        uvm = q.mapping(q.uv, (1 / tile, 1 / tile, 1.0))
        f = PATTERNS[pattern]
        col, hgt = q.image(f"victorian/{f}.png", uvm), q.image(f"victorian/{f}_height.png", uvm, False)
        z = q.sep(q.obj)[2]
        n1, n2, n3 = q.noise(q.obj, 1.6, 5.0, 0.65, 0.6), q.noise(q.obj, 9.0, 4.0, 0.7), q.noise(q.obj, 90.0, 4.0, 0.7)
        col = q.mix(1.0, col, tint, "MULTIPLY")
        col = q.mix(1.0, col, q.ramp(q.tone, [(0.0, (0.86, 0.86, 0.85)), (1.0, (1.08, 1.07, 1.04))]), "MULTIPLY")           # each drop faded a little differently
        sm = q.add(q.mul(q.step(z, 0.3, 2.8), smoke), q.mul(q.sub(n1, 0.35), 0.5), True)
        col = q.mix(1.0, col, q.ramp(sm, [(0.0, (1.0, 0.98, 0.94)), (0.5, (0.66, 0.54, 0.38)), (1.0, (0.3, 0.21, 0.12))]), "MULTIPLY")
        col = q.mix(q.mul(q.mul(soot, q.step(n1, 0.1, 0.9, 0.7, 1.0)), 0.9), col, (0.02, 0.015, 0.01))
        dm = q.add(damp, q.mul(q.sub(q.add(q.mul(n1, 0.7), q.mul(n2, 0.3)), 0.5), 0.55))
        wet = q.step(dm, 0.4, 0.5)
        tide = q.mul(q.step(q.math("ABSOLUTE", q.sub(dm, 0.45)), 0.0, 0.035, 1.0, 0.0), q.step(damp, 0.05, 0.2))
        col = q.mix(q.mul(wet, 0.55), col, q.mix(n2, (0.06, 0.045, 0.025), (0.16, 0.13, 0.08)))
        col = q.mix(q.mul(tide, 0.6), col, (0.06, 0.038, 0.016))
        mould_ = q.mul(q.step(q.noise(q.obj, 38.0, 3.0, 0.7), 0.6, 0.68), q.step(dm, 0.56, 0.8))
        col = q.mix(q.mul(mould_, 0.75), col, (0.014, 0.017, 0.01))
        tr = q.add(torn, q.mul(q.sub(q.add(q.mul(n2, 0.65), q.mul(n3, 0.35)), 0.5), 0.22))
        edge = q.mul(q.step(tr, 0.476, 0.49), q.step(torn, 0.1, 0.2))
        col = q.mix(q.mul(edge, 0.85), col, q.mix(n3, (0.34, 0.3, 0.22), (0.55, 0.5, 0.4)))
        col = q.mix(q.geo.outputs["Backfacing"], col, (0.42, 0.36, 0.26))
        hole = q.mul(q.step(tr, 0.5, 0.503), q.step(torn, 0.1, 0.2))
        q.set(color=col, rough=q.add(0.8, q.mul(wet, -0.12)), spec=0.2, alpha=q.sub(1.0, hole))
        q.bump(q.add(hgt, q.mul(n2, 0.3)), 0.35, 0.0012)
        return q.m
    return _cached(nm, make)


# ------------------------------------------------------------------------------------------------ finishes: geometry
def plaster_wall(col, name, room, z0=0.0, z1=3.0, walls=None, colour=(0.34, 0.31, 0.25), damp=(), rising=0.0, lost=(), flames=(),
                 under="brick", cracks=0.5, reveal=0.0, step=0.03, seed=1):
    """Hand-laid plaster over the walls (all, or the indices in `walls`) from z0 to z1 round the openings: uneven, cracked,
    stained. damp, lost: [(wall, a, z, radius)] wet patches and places where the plaster has fallen to the undercoat and
    the `under` ("brick" or "lath"). rising: height damp climbs from the floor. flames: [(x, y, z)] that smoke the wall.
    reveal > 0 also builds the sides of every opening that deep into the wall."""
    sh = _sh()
    mat = m_plaster(tuple(colour), under, cracks)
    g = sh.Geo(3000 + seed)
    cum = 0.0
    for fi, f in enumerate(room.faces):
        if walls is None or fi in walls:
            a0, a1 = f.span(0.010)
            ea, ez = _hole_lines(f.holes)
            aa, zz = _lines(a0, a1, step, ea), _lines(z0, z1, step, ez)
            A, Zz = np.meshgrid(aa, zz, indexing="ij")
            ls = _fields(lost, fi, A, Zz, seed + fi)
            dp = _fields(damp, fi, A, Zz, seed + fi + 20)
            if rising:
                dp = np.maximum(dp, np.clip(1.0 - 0.5 * Zz / (rising * (0.6 + 0.8 * sh.vnoise(A * 1.3 + fi * 5, A * 0, seed))), 0, 1))
            P0 = f.P(A, Zz, 0.010)
            D = 0.010 + _unduly(P0) - 0.007 * sh.smooth(ls, 0.46, 0.54) - 0.009 * sh.smooth(ls, 0.7, 0.78)
            P = f.P(A, Zz, D)
            _masked(g, P, np.stack([A + cum, Zz], -1), _cells(aa, zz, f.holes), tone=0.5,
                    col=np.column_stack([dp.ravel(), _soot(flames, P).ravel(), ls.ravel(), np.zeros(A.size)]))
            if reveal:
                for h0, h1, hz0, hz1 in f.holes:
                    hz0 = max(hz0, 0.0)
                    c = f.P((h0 + h1) / 2, (hz0 + hz1) / 2, -reveal / 2)
                    for p, q in (((h0, hz0), (h0, hz1)), ((h1, hz0), (h1, hz1)), ((h0, hz1), (h1, hz1)), ((h0, hz0), (h1, hz0))):
                        pts = [f.P(p[0], p[1], 0.010), f.P(q[0], q[1], 0.010), f.P(q[0], q[1], -reveal), f.P(p[0], p[1], -reveal)]
                        sh.quad(g, *pts, c - (pts[0] + pts[2]) / 2, tone=0.5, col=(0.1, 0.1, 0.0, 0.0))
        cum += f.L
    with _as(sh, name):
        ob = g.obj("Plaster", col, mat, recalc=False, sharp=0)
    return [ob]


def ceiling(col, name, x0, y0, x1, y1, z, colour=(0.32, 0.28, 0.2), flames=(), damp=(), lost=(), cracks=0.8, step=0.04, seed=1):
    """A sagging lath-and-plaster ceiling. flames [(x, y, z)] smoke it; damp, lost: [(x, y, radius)] stains and fallen patches."""
    sh = _sh()
    g = sh.Geo(3500 + seed)
    X, Y = np.meshgrid(_lines(x0, x1, step, ()), _lines(y0, y1, step, ()), indexing="ij")
    sx, sy = (X - x0) / (x1 - x0), (Y - y0) / (y1 - y0)
    ls = _fields([(0, a, b, r) for a, b, r in lost], 0, X, Y, seed)
    dp = _fields([(0, a, b, r) for a, b, r in damp], 0, X, Y, seed + 9)
    so = np.zeros(X.shape)
    for fx, fy, fz in flames:
        so = np.maximum(so, np.exp(-(np.hypot(X - fx, Y - fy) / (0.3 + 0.3 * (z - fz))) ** 2) * min(1.0, 0.9 / max(z - fz, 0.5)))
    Zc = (z - 0.012 * np.sin(PI * sx) * np.sin(PI * sy) + 0.007 * (sh.vnoise(X * 1.3, Y * 1.3, seed) - 0.5) + 0.004 * (sh.vnoise(X * 4, Y * 4, seed + 1) - 0.5)
          + 0.008 * sh.smooth(ls, 0.46, 0.54) + 0.01 * sh.smooth(ls, 0.7, 0.78))
    _masked(g, np.stack([X, Y, Zc], -1), np.stack([X, Y], -1), np.ones((X.shape[0] - 1, X.shape[1] - 1), bool), tone=0.5,
            col=np.column_stack([dp.ravel(), so.ravel(), ls.ravel(), np.zeros(X.size)]))
    with _as(sh, name):
        return [g.obj("Ceiling", col, m_plaster(tuple(colour), "lath_flat", cracks), recalc=False, sharp=0)]


def papered_wall(col, name, room, z0, z1, walls=None, pattern="sprig", tint=(0.75, 0.7, 0.6), smoke=0.4, damp=(), rising=0.0, torn=(), flames=(),
                 lifting=0.15, spans=None, seed=1, step=0.03):
    """Wallpaper hung in 0.53 m drops a paper's thickness proud of `plaster_wall` (build that behind it: it shows through
    the tears). pattern: sprig, damask, flock, anaglypta; tint multiplies it. damp, torn: [(wall, a, z, radius)].
    lifting: the share of seams that have come unstuck. spans: {wall: (a0, a1)} papers only part of a wall."""
    sh = _sh()
    g = sh.Geo(4000 + seed)
    rng = g.rng
    cum = 0.0
    for fi, f in enumerate(room.faces):
        if walls is None or fi in walls:
            a0, a1 = f.span(0.012)
            if spans and fi in spans:
                a0, a1 = max(a0, spans[fi][0]), min(a1, spans[fi][1])
            ea, ez = _hole_lines(f.holes)
            zz = _lines(z0, z1, step, ez)
            a, first = a0, True
            while a < a1 - 1e-6:
                ae = min(a + (rng.uniform(0.3, 0.53) if first else 0.53), a1)
                ae = a1 if a1 - ae < 0.08 else ae
                first = False
                aa = _lines(a, ae, step, ea + [a + 0.008, ae - 0.008, ae - 0.02])
                A, Zz = np.meshgrid(aa, zz, indexing="ij")
                tr = _fields(torn, fi, A, Zz, seed + fi + 40)
                dp = _fields(damp, fi, A, Zz, seed + fi + 20)
                if rising:
                    dp = np.maximum(dp, np.clip(1.0 - 0.5 * Zz / (rising * (0.6 + 0.8 * sh.vnoise(A * 1.3 + fi * 5, A * 0, seed))), 0, 1))
                P0 = f.P(A, Zz, 0.010)
                D = 0.0122 + _unduly(P0) + 0.0005 * sh.smooth(A, ae - 0.012, ae) + rng.uniform(0, 0.0003)
                curl = sh.smooth(tr, 0.3, 0.5)                                                  # the paper stands off as it nears a tear
                D = D + curl * (0.004 + 0.022 * sh.vnoise(A * 7, Zz * 7, seed + 5) ** 2)
                if rng.random() < lifting:
                    zc, zs = rng.uniform(z0 + 0.2 * (z1 - z0), z1 - 0.1 * (z1 - z0)), rng.uniform(0.15, 0.45)
                    D = D + 0.014 * sh.smooth(A, ae - 0.05, ae) ** 2 * np.exp(-((Zz - zc) / zs) ** 2)
                if dp.any():                                                                    # blisters where it is wet
                    D = D + 0.005 * sh.smooth(dp, 0.35, 0.7) * sh.vnoise(A * 9, Zz * 9, seed + 8) ** 2
                P = f.P(A, Zz, D)
                keep = _cells(aa, zz, f.holes) & ~(np.minimum(np.minimum(tr[:-1, :-1], tr[1:, :-1]), np.minimum(tr[:-1, 1:], tr[1:, 1:])) > 0.66)
                _masked(g, P, np.stack([A + cum, Zz + rng.uniform(-0.004, 0.004)], -1), keep,
                        col=np.column_stack([dp.ravel(), _soot(flames, P).ravel(), tr.ravel(), np.zeros(A.size)]))
                a = ae
        cum += f.L
    with _as(sh, name):
        return [g.obj("Paper", col, m_paper(pattern, tuple(tint), smoke), recalc=False, sharp=0)]


def tile_dado(col, name, room, z0=0.15, courses=8, walls=None, colour=None, band=True, film=0.22, cracked=0.014, chipped=0.02, odd=(), seed=1):
    """Glazed 0.15 m tiles, each its own pillowed piece, from z0 up; band: the top course is the dark blue moulded one.
    colour None = the pub's bottle greens; film = grease. odd: [(wall, a0, a1, z0, z1, colour)] replaced tiles.
    Returns grout and tiles; the top is at z0 + 0.15 * (courses + band)."""
    sh = _sh()
    gt, gg = sh.Geo(5000 + seed), sh.Geo(5100 + seed)
    rng = gt.rng
    n = courses + (1 if band else 0)
    with _as(sh, name, PATCHES=list(odd), tile_film=lambda S, fi, x, y, z, r: np.clip(film * (0.5 + r) + 0.35 * sh.smooth(z, z0 + 0.35, z0), 0, 1)):
        for fi, f in enumerate(room.faces):
            if walls is not None and fi not in walls:
                continue
            a0, a1 = f.span(0.0145)
            sh.rect_quads(gg, f, sh.cut([(a0, a1, max(0.0, z0 - 0.1), z0 + 0.15 * n)], f.holes), 0.0145)
            a0, a1 = f.span(0.019)
            ce = list(np.arange(a0, a1 - 0.02, 0.15)) + [a1]
            body, top = [], []
            for c0, c1 in zip(ce[:-1], ce[1:]):
                for k in range(n):
                    (top if band and k == n - 1 else body).extend(sh.cut([(c0, c1, z0 + 0.15 * k, z0 + 0.15 * (k + 1))], f.holes))
            sh.tile_batch(gt, f, None, fi, np.array(body).reshape(-1, 4), False, rng, colour=colour, pflag=cracked, pchip=chipped)
            sh.tile_batch(gt, f, None, fi, np.array(top).reshape(-1, 4), True, rng)
        M = _shm()
        return [gg.obj("Grout", col, M["grout"], recalc=False), gt.obj("Tiles", col, M["tile"], recalc=False, sharp=60.0)]


def _runs(room, z, walls):
    """Plan polylines for a moulding at height z, stopped at openings and where `walls` ends."""
    sh, F = _sh(), room.faces
    extra = [(i, 0.0, f.L) for i, f in enumerate(F) if walls is not None and i not in walls]
    if not room.closed:
        extra.append((len(F) - 1, F[-1].L - 1e-6, F[-1].L))
    held = [f.gaps for f in F]
    for i, f in enumerate(F):
        if walls is not None and i not in walls:
            f.gaps = []                                          # the whole wall is already a gap
    try:
        return sh.runs(F, z, extra)
    finally:
        for f, g in zip(F, held):
            f.gaps = g


SECTIONS = {                                                     # (out of the wall, up) for a 1:1 moulding, base at 0
    "plain_skirting": [(0, 0), (0.02, 0), (0.021, 0.003), (0.021, 0.135), (0.018, 0.146), (0.013, 0.15), (0, 0.15)],
    "rail": [(0, 0), (0.016, 0), (0.02, 0.006), (0.03, 0.014), (0.032, 0.026), (0.028, 0.034), (0.018, 0.04), (0.014, 0.05), (0, 0.052)],
    "cornice": [(0, 0), (0.014, 0), (0.016, 0.012), (0.03, 0.02), (0.034, 0.034), (0.04, 0.07), (0.062, 0.104), (0.092, 0.124), (0.098, 0.134), (0.112, 0.138),
                (0.118, 0.15), (0.134, 0.156), (0.134, 0.17), (0, 0.17)],
}


def moulding(col, name, room, kind, z=0.0, scale=1.0, paint="mahogany", walls=None, wear=0.35, dirt=0.4, flames=(), seed=1):
    """A run of moulding with real mitres and butt joints, stopped at openings. kind: "skirting" (the pub's, 0.25 high),
    "plain_skirting" (0.15), "dado_cap" (0.07), "picture_rail" (0.07), "rail" (plain, 0.05), "cornice" (0.17, plaster) or
    your own [(out, up)..]. z is its underside; paint as `wood()`, ignored by the cornice."""
    sh = _sh()
    if isinstance(kind, str):
        sec = {"skirting": sh.SKIRT, "dado_cap": sh.CAP, "picture_rail": sh.RAIL}.get(kind) or SECTIONS[kind]
    else:
        sec = kind
    sec = np.array(sec, float)
    sec[:, 1] = (sec[:, 1] - sec[:, 1].min()) * scale + z
    sec[:, 0] *= scale
    g = sh.Geo(6000 + seed)
    plaster = kind == "cornice"
    for pts, closed in _runs(room, z + 0.02, walls):
        if plaster:
            sh.moulding(g, pts, closed, sec, maxlen=2.4, step=0.25, jit=0.0006, wearf=lambda r, p: np.clip(0.25 + 0.75 * _soot(flames, r), 0, 1),
                        auxf=lambda r, p: 0.2 * sh.vnoise(r[:, 0], r[:, 1], seed))
        else:
            sh.moulding(g, pts, closed, sec, maxlen=3.2, step=0.25, wearf=lambda r, p: np.clip(wear * (0.2 + 1.2 * sh.vnoise(r[:, 0] * 2.2, r[:, 1] * 2.2, seed)), 0, 1),
                        auxf=lambda r, p: np.clip(dirt * (0.4 + 0.9 * sh.vnoise(r[:, 0] * 1.1, r[:, 1] * 1.1, seed + 2)), 0, 1))
    with _as(sh, name):
        if plaster:
            return [g.obj("Cornice", col, _shm()["plasterwork"], recalc=True, sharp=42.0)]
        return [g.obj("Moulding", col, wood(paint), bevel=0.001, seg=2, angle=40.0)]


def matchboard(col, name, room, wall, a0, a1, z0, z1, board=0.14, paint=(0.2, 0.19, 0.15), ledges=(), gaps=True, seed=1):
    """Upright beaded boards nailed over a stretch of wall (a partition, a boxed-in corner, a WC door), with optional ledges at
    the heights given. Stands 0.012..0.034 off the wall plane."""
    sh = _sh()
    g, f = sh.Geo(6500 + seed), room.faces[wall]
    rng, fr, a = g.rng, f.fr(), a0
    while a < a1 - 0.02:
        w = min(board * rng.uniform(0.9, 1.12), a1 - a)
        b, d = a + w - (rng.uniform(0.001, 0.004) if gaps else 0.001), rng.uniform(0, 0.002)
        sec = [(a, 0.012), (b, 0.012), (b, 0.030 + d), (b - 0.002, 0.032 + d), (a + 0.016, 0.032 + d), (a + 0.013, 0.029 + d), (a + 0.010, 0.029 + d)]
        sec += [(a + 0.005 + 0.005 * math.cos(t), 0.029 + d + 0.005 * math.sin(t)) for t in np.linspace(0, PI, 6)]
        zs = np.linspace(z0 + rng.uniform(0, 0.004), z1 - rng.uniform(0, 0.004), 12)
        bow = rng.uniform(-0.002, 0.002)
        R = np.array([np.column_stack([np.array(sec), np.full(len(sec), z)]) + (0, bow * math.sin(PI * i / 11), 0) for i, z in enumerate(zs)])
        g.tube(fr(R[:, :, [0, 2, 1]]), uvo=True, wear=np.repeat(0.15 + 0.7 * sh.smooth(zs, z0 + 0.5, z0), len(sec)), aux=0.25 + 0.3 * rng.random())
        a += w
    for z in ledges:
        sh.box(g, fr, a0, a1, z - 0.045, z + 0.045, 0.03, 0.054, 0.003, uvo=True, wear=0.3, aux=0.3)
    with _as(sh, name):
        return [g.obj("Boards", col, wood(paint), bevel=0.0008)]


def board_floor(col, name, x0, y0, x1, y1, along="x", width=0.13, hearth=None, paths=(), dirt=1.0, seed=1):
    """Deal boards with gaps, nails, splits, patches and worn arrises. along: the way the boards run. hearth: (side "N" "S"
    "E" "W", centre along that wall, half width, depth) leaves the hole for a fireplace's slab; the boards then run
    parallel to that wall. paths: [([(x, y)..], width, strength)] trodden bare. Tops lie up to 5 mm below z = 0."""
    sh = _sh()
    side = hearth[0] if hearth else ("N" if along == "x" else "W")
    rz = {"N": 0.0, "W": PI / 2, "S": PI, "E": -PI / 2}[side]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    k = width / 0.13
    lx, ly = ((x1 - x0), (y1 - y0)) if side in "NS" else ((y1 - y0), (x1 - x0))
    lx, ly = lx / k, ly / k
    c, s = math.cos(rz), math.sin(rz)

    def world(x, y):
        return cx + k * (c * x - s * y), cy + k * (s * x + c * y)
    if hearth:
        wc = (hearth[1] - cx, 0) if side in "NS" else (0, hearth[1] - cy)
        hc = (c * wc[0] + s * wc[1]) / k
        H = dict(x0=hc - hearth[2] / k + 0.1, x1=hc + hearth[2] / k - 0.1, floor_y=ly / 2 - hearth[3] / k)
    else:
        H = dict(x0=lx / 2 + 0.1, x1=lx / 2 - 0.1, floor_y=ly / 2 - 0.13)     # no hearth: one set of rows right across
    S = SimpleNamespace(X0=-lx / 2, X1=lx / 2, Y0=-ly / 2, Y1=ly / 2, L=lx, HEARTH=H)

    def tread(_, x, y):
        X, Y = world(np.asarray(x, float), np.asarray(y, float))
        w = np.zeros(np.broadcast(X, Y).shape)
        for pts, sig, amp in paths:
            for p, q in zip(pts[:-1], pts[1:]):
                w = np.maximum(w, amp * np.exp(-(sh.seg_dist(X, Y, p, q) / sig) ** 2))
        return w

    def wall_dist(_, x, y):
        return np.minimum(np.minimum(x - S.X0, S.X1 - x), np.minimum(y - S.Y0, S.Y1 - y)) / max(dirt, 0.05)
    before = core.names(col)
    with _as(sh, name, seed, tread=tread, wall_dist=wall_dist):
        sh.build_floor(col, S, _shm())
    objs = core.new_objects(col, before)
    return core.place(objs, matrix=Matrix.Translation((cx, cy, 0)) @ Matrix.Rotation(rz, 4, "Z") @ Matrix.Scale(k, 4))


# ------------------------------------------------------------------------------------------------ windows and doors
def sash_window(col, name, room, wall, op, cols=2, rows=2, paint=(0.3, 0.28, 0.22), depth=0.3, trim="plain", broken=None, frosted=False, raised=0.0, bars=0, seed=1):
    """A box-frame sash window in an Opening: two sashes with ovolo bars, putty, separate panes, linings, sill board, trim
    ("plain" boards or the pub's "moulded" architrave) and a stone sill outside. broken: {(sash "L"/"U", row from the
    bottom, column from the viewer's left): "hole" | "crack"}; a hole keeps its jagged corners. raised: how far the lower
    sash is up. bars: iron bars outside, that many. `pane_at(op, ...)` gives a pane's place, for rags."""
    import random
    fr, M = _fr(), _frm()
    rnd, broken = random.Random(900 + seed), broken or {}
    hw, z0, z1 = (op.a1 - op.a0) / 2, op.z0, op.z1
    mtx = room.matrix(wall, (op.a0 + op.a1) / 2)
    out, r = [], op.rough - 0.002
    painted = _cached("frp%s" % (paint,), lambda: fr.m_wood("sash_" + "_".join(str(int(x * 1000)) for x in paint), tuple(x * 0.6 for x in paint), tuple(x * 1.15 for x in paint),
                                                            bare=(0.22, 0.16, 0.1), rough=0.5, wear=0.9, dirt=0.8))
    g = fr.G(seed * 7 + 1)
    for s in (-1, 1):
        for ya, yb, e, m in ((0.0, 0.19, 0.0, 0), (0.19, depth, 0.0, 2)):
            g.retone()
            xa, xb = sorted((s * (hw - e), s * (hw + r)))
            g.box(xa, xb, ya, yb, z0 - r, z1 + r, m)
        for ya, yb in ((0.052, 0.068), (0.116, 0.122), (0.166, 0.185)):                        # the beads the sashes slide between
            g.retone()
            xa, xb = sorted((s * (hw - 0.014), s * hw))
            g.box(xa, xb, ya, yb, z0, z1)
    for za, zb in ((z1, z1 + r), (z0 - r, z0)):
        g.retone()
        g.box(-hw, hw, 0.0, 0.19, za, zb)
        g.box(-hw, hw, 0.19, depth, za, zb, 2)
    g.ext([(0.19, z0 - 0.06), (depth + 0.07, z0 - 0.1), (depth + 0.07, z0 - 0.045), (0.19, z0 + 0.004)], lambda u, v: (-hw - r, u, v), lambda u, v: (hw + r, u, v), 3)
    bead = [(u * 0.75, v * 0.5) for u, v in fr.BEAD]
    gg = fr.G(seed * 7 + 3, uv=True)
    for sash, GY in (("L", 0.092), ("U", 0.144)):
        for (pa, pb, row, cl) in _sash_panes(op, sash, cols, rows, raised):
            g.frame(pa[0], pb[0], pa[1], pb[1], bead, 0, GY, -1.0)
            g.frame(pa[0], pb[0], pa[1], pb[1], [(u * 0.8, v) for u, v in fr.PUTTY], 1, GY, -1.0)
            e = 0.005
            rect = (pa[0] - e, pb[0] + e, pa[1] - e, pb[1] + e)
            xa, xb, za, zb = rect
            w, h = xb - xa, zb - za
            kind = broken.get((sash, row, cl))
            tl = (rnd.uniform(-0.006, 0.006), rnd.uniform(-0.006, 0.006))
            mat = 1 if frosted else 0
            if kind == "hole":                                                                 # what is left in the putty
                u = rnd.uniform
                gg.pane([(xa, za), (xa + w * u(0.45, 0.8), za), (xa + w * u(0.3, 0.42), za + h * u(0.05, 0.12)), (xa + w * u(0.1, 0.2), za + h * u(0.3, 0.5)), (xa, za + h * u(0.55, 0.75))], GY, 0.002, mat, rect, None, tl)
                gg.pane([(xb, zb), (xb - w * u(0.3, 0.6), zb), (xb - w * u(0.1, 0.22), zb - h * u(0.12, 0.25)), (xb, zb - h * u(0.4, 0.6))], GY, 0.002, mat, rect, None, tl)
            elif kind == "crack":
                K1, K2 = (xa + 0.4 * w, za + 0.42 * h), (xa + 0.6 * w, za + 0.58 * h)
                A, B = (xa, za + h * rnd.uniform(0.05, 0.3)), (xb, zb - h * rnd.uniform(0.05, 0.3))
                gg.pane([(xa, za), (xb, za), B, K2, K1, A], GY, 0.002, mat, rect, None, tl)
                gg.pane([A, K1, K2, B, (xb, zb), (xa, zb)], GY, 0.002, mat, rect, None, (tl[0] + 0.008, tl[1] - 0.006))
            else:
                gg.pane([(xa, za), (xb, za), (xb, zb), (xa, zb)], GY, 0.002, mat, rect, None, tl)
        x0, x1, za, zb, zr = _sash_box(op, sash, raised)
        st, bt, tp = 0.048, (0.085 if sash == "L" else 0.035), (0.035 if sash == "L" else 0.052)
        for bx in ((x0, x0 + st, za, zb), (x1 - st, x1, za, zb), (x0 + st, x1 - st, za, za + bt), (x0 + st, x1 - st, zb - tp, zb)):
            g.retone()
            g.box(bx[0], bx[1], GY - 0.023, GY + 0.018, bx[2], bx[3])
        pw, ph = (x1 - x0 - 2 * st - (cols - 1) * 0.02) / cols, (zb - za - bt - tp - (rows - 1) * 0.02) / rows
        for i in range(1, cols):
            x = x0 + st + i * pw + (i - 1) * 0.02
            g.retone()
            g.box(x, x + 0.02, GY - 0.02, GY + 0.016, za + bt, zb - tp)
        for j in range(1, rows):
            z = za + bt + j * ph + (j - 1) * 0.02
            g.retone()
            g.box(x0 + st, x1 - st, GY - 0.02, GY + 0.015, z, z + 0.02)
    with _as(fr, name):
        out.append(fr.put(col, "Frame", g, [painted, M["putty"], M["outer"], M["stone"]], mtx, 0.0015))
        out.append(fr.put(col, "Glass", gg, [M["g_clear"], M["g_plain"]], mtx, 0.0003))
        ga = fr.G(seed * 7 + 2)
        if trim == "moulded":
            fr.architrave(ga, hw, z0 + 0.02, z1)
        elif trim:
            for bx in ((-hw - 0.075, -hw + 0.006, z0 + 0.02, z1 + 0.075), (hw - 0.006, hw + 0.075, z0 + 0.02, z1 + 0.075), (-hw + 0.006, hw - 0.006, z1 - 0.006, z1 + 0.075)):
                ga.retone()
                ga.box(bx[0], bx[1], -0.034, 0.0, bx[2], bx[3])
        nose = [(0.06, z0 - 0.012), (0.06, z0 + 0.02), (-0.07, z0 + 0.02), (-0.084, z0 + 0.015), (-0.09, z0 + 0.004), (-0.084, z0 - 0.008), (-0.07, z0 - 0.012)]
        ga.retone()
        ga.ext(nose, lambda u, v: (-hw - 0.1, u, v), lambda u, v: (hw + 0.1, u, v))
        ga.ext([(0.0, z0 - 0.07), (-0.03, z0 - 0.07), (-0.034, z0 - 0.012), (0.0, z0 - 0.012)], lambda u, v: (-hw - 0.075, u, v), lambda u, v: (hw + 0.075, u, v))
        out.append(fr.put(col, "Trim", ga, [painted], mtx, 0.002))
        if bars:
            gb = fr.G(seed * 7 + 5)
            for i in range(bars):
                x = -hw + 2 * hw * (i + 0.5) / bars
                gb.sweep([(x, depth - 0.04, z0 - 0.05), (x, depth - 0.04, z1 + 0.05)], fr.circ(0.011, 10))
            for z in (z0 + 0.35 * (z1 - z0), z0 + 0.75 * (z1 - z0)):
                gb.box(-hw - 0.05, hw + 0.05, depth - 0.046, depth - 0.034, z - 0.02, z + 0.02)
            from . import mats
            out.append(fr.put(col, "Bars", gb, [mats.wrought_iron()], mtx, 0.001))
    return out


def _sash_box(op, sash, raised=0.0):
    hw, zm = (op.a1 - op.a0) / 2, (op.z0 + op.z1) / 2
    za, zb = (op.z0 + 0.004 + raised, zm + 0.018 + raised) if sash == "L" else (zm - 0.018, op.z1 - 0.004)
    return -hw + 0.004, hw - 0.004, za, zb, zm


def _sash_panes(op, sash, cols, rows, raised=0.0):
    x0, x1, za, zb, _ = _sash_box(op, sash, raised)
    st, bt, tp = 0.048, (0.085 if sash == "L" else 0.035), (0.035 if sash == "L" else 0.052)
    pw, ph = (x1 - x0 - 2 * st - (cols - 1) * 0.02) / cols, (zb - za - bt - tp - (rows - 1) * 0.02) / rows
    for j in range(rows):
        for i in range(cols):
            xa, zz = x0 + st + i * (pw + 0.02), za + bt + j * (ph + 0.02)
            yield (xa, zz), (xa + pw, zz + ph), j, i


def pane_at(room, wall, op, sash, row, cl, cols=2, rows=2):
    """(centre on the glass, width, height) of one pane of a `sash_window`."""
    for pa, pb, j, i in _sash_panes(op, sash, cols, rows):
        if (j, i) == (row, cl):
            p = room.matrix(wall, (op.a0 + op.a1) / 2) @ Vector(((pa[0] + pb[0]) / 2, 0.092 if sash == "L" else 0.144, (pa[1] + pb[1]) / 2))
            return tuple(p), pb[0] - pa[0], pb[1] - pa[1]
    raise KeyError((sash, row, cl))


def panelled_door(col, name, room, wall, op, paint="mahogany", swing=0.0, hinge=1, depth=0.12, trim="plain", lock="rim", fanlight=False, leaves=1, seed=1):
    """A four-panel door with both faces modelled, frame, stop, butts, rim lock and knob, in an Opening. hinge: 1 on the
    viewer's right (seen from the room), -1 left. swing: degrees open INTO the room. depth: thickness of wall it lines.
    fanlight: a glazed light over it (the leaf then stops 0.42 below the head). leaves: 2 = a pair, 0 = the cased opening only."""
    ba, fr = _ba(), _fr()
    rng = np.random.default_rng(700 + seed)
    W, Wp, M = op.a1 - op.a0, _bar_wood(paint), _bam()
    o, A, N = np.array(room.at(wall, (op.a0 + op.a1) / 2)), np.array(room.along(wall)), np.array(room.normal(wall))
    R_ = -A                                                                                     # the viewer's right
    lintel = op.z1 - (0.42 if fanlight else 0.0)
    out = []
    with _as(ba, name):
        F, P, B = ba.Asm(710 + seed, [Wp, M["deal"]]), ba.Asm(720 + seed, [Wp]), ba.small(M, 730 + seed)
        run = ba.Run(o, R_, N)
        r, t = op.rough - 0.002, 0.03
        for s in (-1, 1):                                                                       # linings, stops, trim boards
            a, b = sorted((s * W / 2, s * (W / 2 + r)))
            ba.vbox(F, run, a, b, -depth, 0.004, 0.0, op.z1 + r)
            a, b = sorted((s * (W / 2 - 0.013), s * W / 2))
            ba.vbox(F, run, a, b, -0.085, -0.052, 0.0, op.z1)
            if trim:
                a, b = sorted((s * (W / 2 - 0.004), s * (W / 2 + 0.095)))
                ba.vbox(F, run, a, b, 0.0, 0.032, 0.0, op.z1 + 0.095, zone=0.4)
                a, b = sorted((s * (W / 2 + 0.07), s * (W / 2 + 0.1)))
                ba.vbox(F, run, a, b, 0.0, 0.042, 0.0, op.z1 + 0.1, zone=0.2)
        ba.hbox(F, run, -depth, 0.004, op.z1, op.z1 + r, -W / 2, W / 2)
        ba.hbox(F, run, -0.085, -0.052, lintel - 0.013, lintel, -W / 2, W / 2)
        if trim:
            ba.hbox(F, run, 0.0, 0.031, op.z1 - 0.004, op.z1 + 0.094, -W / 2 + 0.004, W / 2 - 0.004)
            ba.hbox(F, run, 0.0, 0.041, op.z1 + 0.07, op.z1 + 0.099, -W / 2 - 0.07, W / 2 + 0.07)
        if fanlight:
            ba.hbox(F, run, -depth + 0.01, 0.012, lintel, lintel + 0.06, -W / 2, W / 2)
        for hg in ((hinge,) if leaves == 1 else (1, -1)[:leaves]):
            ang = math.radians(swing)
            hs = hg * (W / 2 - 0.002)
            S_ = -hg * R_                                                                        # along the leaf from its hinge
            d0 = -0.052 + 0.045                                                                     # the room-side face of the shut leaf
            hp = run.at(hs, d0, 0.0)
            Sl, Nl = math.cos(ang) * S_ + math.sin(ang) * N, -math.sin(ang) * S_ + math.cos(ang) * N
            w = (W if leaves == 1 else W / 2) - 0.006
            front, back = ba.Run(hp - Nl * 0.022, Sl, Nl), ba.Run(hp - Nl * 0.022, Sl, -Nl)
            zt, zm = lintel - 0.004, 0.95
            for rn in (front, back):
                kw = dict(t=0.022, stile=0.105, mun=1 if w > 0.6 else 0, bol=0.026, zone=0.6)
                ba.framed(F, P, rn, 0.002, w, 0.008, zm, 0.0, rail_b=0.2, rail_t=0.1, **kw)
                ba.framed(F, P, rn, 0.002, w, zm, zt, 0.0, rail_b=0.1, rail_t=0.11, **kw)
            for z in (0.25, zt - 0.22):                                                             # butts
                ba.lathe(B, ba.frame(front.at(-0.001, 0.024, z), Sl, Nl, ba.Z), [(0.006, 0.0), (0.006, 0.09), (0.0035, 0.095), (0.0005, 0.096)], seg=10, mat=ba.K["iron"])
            if lock and (leaves == 1 or hg == 1):
                zl = 1.0
                ba.box(B, front.fz, w - 0.15, w - 0.006, 0.022, 0.042, zl - 0.05, zl + 0.05, mat=ba.K["iron"])
                for rn, dz in ((front, 0.042), (back, 0.022)):
                    ba.lathe(B, ba.frame(rn.at(w - 0.06, dz, zl), rn.S, ba.Z, rn.N), [(0.02, 0.0), (0.02, 0.003), (0.009, 0.006), (0.008, 0.022), (0.02, 0.032), (0.027, 0.045), (0.022, 0.058), (0.0005, 0.063)],
                             seg=22, mat=ba.K["brass"], wear=0.7)
                ba.lathe(B, ba.frame(front.at(w - 0.115, 0.042, zl - 0.012), front.S, ba.Z, front.N), [(0.011, 0.0), (0.011, 0.002), (0.004, 0.003), (0.0005, 0.0005)], seg=14, mat=ba.K["brass"], wear=0.4)
                if leaves == 1:
                    ba.box(B, run.fz, -hg * (W / 2) - 0.02, -hg * (W / 2) + 0.02, 0.004, 0.034, zl - 0.045, zl + 0.045, mat=ba.K["iron"])
        out += [F.obj("Frame", col, 0.0018), P.obj("Panels", col, 0.001), B.obj("Iron", col, 0.0006)]
    if fanlight:
        with _as(fr, name):
            gg = fr.G(seed, uv=True)
            gg.pane([(-W / 2, lintel + 0.05), (W / 2, lintel + 0.05), (W / 2, op.z1), (-W / 2, op.z1)], 0.06, 0.004, 0)
            out.append(fr.put(col, "Fanlight", gg, [_frm()["g_clear"]], room.matrix(wall, (op.a0 + op.a1) / 2), 0.0))
    return [x for x in out if x]


# ------------------------------------------------------------------------------------------------ gaslight
def gas_bracket(col, name, room, wall, a, z=2.3, shade="globe", lever=0.3, chip=False, lit=True, watts=70.0, seed=1):
    """The pub's brass wall bracket: rosette, swan-neck arm, scroll stay, tap, burner, shade ("globe", "tulip", "opal",
    None = a bare fishtail) and flame. z is the burner. -> (objects, lights)"""
    fr = _fr()
    p, n = room.at(wall, a, 0.0, 0.008), room.normal(wall)
    before, held = core.names(col), fr._S.BRACKET_Z
    fr._S.BRACKET_Z = z
    try:
        with _as(fr, name):
            fr.bracket(col, _frm(), seed, (p[0], p[1], n[0], n[1]), {"globe": 0, "tulip": 1, "opal": 2, None: None}[shade], lever, chip)
    finally:
        fr._S.BRACKET_Z = held
    objs = core.new_objects(col, before)
    if not lit:
        for o in [o for o in objs if o.name.endswith("_Flame")]:
            objs.remove(o)
            bpy.data.objects.remove(o)
        return objs, []
    return objs, [("Gas_" + name, (p[0] + n[0] * 0.37, p[1] + n[1] * 0.37, z - 0.13), watts, GAS, 0.04)]


def flame_at(room, wall, a, z=2.3):
    """Where a `gas_bracket`'s flame will be (for `flames=` in the wall finishes)."""
    return room.at(wall, a, z, 0.31)


def gas_pendant(col, name, x, y, ceiling_z, burner_z=2.2, arms=2, reach=0.3, rot_z=0.0, shade="globe", cone=None, watts=90.0, seed=1):
    """A plain office pendant: ceiling rose, drop pipe, boss and 1 to 4 upturned arms with taps, burners and flames. shade as
    `gas_bracket`; cone: an (r, g, b) enamelled tin reflector over each burner. -> (objects, lights)"""
    import random
    fr, M = _fr(), _frm()
    rnd = random.Random(800 + seed)
    b, sg, fg, gc = fr.G(801 + seed), fr.G(802 + seed), fr.G(803 + seed), fr.G(804 + seed)
    T, R, lights = fr.T, fr.R, []
    H, zb = ceiling_z, burner_z - 0.15
    b.lathe([(0.0, H + 0.004), (0.07, H + 0.004), (0.07, H - 0.008), (0.058, H - 0.014), (0.044, H - 0.018), (0.03, H - 0.034), (0.016, H - 0.048), (0.0, H - 0.048)], 32)
    b.retone(0.0, 0.5)
    b.sweep([(0, 0, H - 0.04), (0.002, 0.001, (H + zb) / 2), (0, 0, zb)], fr.circ(0.0095, 12))
    b.lathe([(0.0095, zb + 0.05), (0.018, zb + 0.044), (0.03, zb + 0.02), (0.034, zb), (0.028, zb - 0.024), (0.014, zb - 0.04), (0.018, zb - 0.052), (0.01, zb - 0.066), (0.0, zb - 0.07)], 24)
    b.lathe([(0.0095, zb + 0.4), (0.014, zb + 0.39), (0.017, zb + 0.375), (0.014, zb + 0.36), (0.0095, zb + 0.35)], 14)
    fr.tap(b, (0, 0, zb + 0.2), (0, 1, 0), rnd.uniform(-1.2, 1.2), rnd)
    for k in range(arms):
        a = rot_z + k * 2 * PI / arms + rnd.uniform(-0.02, 0.02)
        A = R(a)
        b.retone(0.0, 0.5)
        b.sweep(fr.spline([(0.02, 0, zb), (reach * 0.5, 0, zb - 0.02), (reach * 0.86, 0, zb - 0.016), (reach, 0, zb + 0.03), (reach, 0, burner_z - 0.064)], 6), fr.circ(0.0068, 10), up=(0, 1, 0), M=A)
        v = fr.volute((reach * 0.62, zb - 0.02), PI + 0.4, 0.03, 0.008, 1.2, -1)
        b.sweep([(reach * 0.85, 0, zb - 0.022), (reach * 0.74, 0, zb - 0.03)] + [(u, 0, z - 0.004) for u, z in v], fr.FLAT, up=(0, 1, 0), M=A)
        fr.tap(b, A @ Vector((reach * 0.55, 0, zb - 0.02)), A @ Vector((0, 1, 0)), rnd.uniform(-1.3, 1.3), rnd)
        fr.burner(b, sg, fg, A @ T(reach, 0, burner_z) @ R(PI / 2), {"globe": 0, "tulip": 1, "opal": 2, None: None}[shade], rnd)
        if cone:
            zc = burner_z + (0.15 if shade else 0.09)
            prof = [(0.03, zc + 0.075), (0.038, zc + 0.075), (0.06, zc + 0.062), (0.15, zc + 0.006), (0.156, zc - 0.006), (0.152, zc - 0.007), (0.146, zc + 0.002), (0.058, zc + 0.056), (0.03, zc + 0.07)]
            gc.lathe(prof, 40, 0, A @ T(reach, 0, 0), glow=None, loop=True)
            for q in range(3):
                t = q * 2 * PI / 3 + 0.4
                b.sweep([(reach + 0.045 * math.cos(t), 0.045 * math.sin(t), burner_z - 0.045), (reach + 0.1 * math.cos(t), 0.1 * math.sin(t), burner_z + 0.03), (reach + 0.12 * math.cos(t), 0.12 * math.sin(t), zc + 0.02)],
                        fr.circ(0.0014, 6), M=A)
        c = A @ Vector((reach, 0, 0))
        lights.append((f"Gas_{name}_{k}", (x + c.x, y + c.y, burner_z - 0.14), watts, GAS, 0.05))
    with _as(fr, name):
        mtx = T(x, y, 0.0)
        out = [fr.put(col, "Brass", b, [M["brass"], M["steatite"]], mtx, 0.0005, 42), fr.put(col, "Flame", fg, [M["flame"]], mtx, 0.0, 70)]
        if shade:
            out.append(fr.put(col, "Shade", sg, [M["globe"], M["tulip"], M["opal"]], mtx, 0.0, 50))
        if cone:
            nm = "enamel_" + "_".join(str(int(v * 1000)) for v in cone)
            out.append(fr.put(col, "Cone", gc, [_cached(nm, lambda: fr.m_plain(nm, tuple(cone), 0.22, vary=8.0, bump=(50, 0.2, 0.0008)))], mtx, 0.0, 50))
    return out, lights


# ------------------------------------------------------------------------------------------------ fireplace
def _local_flame(scale):
    """The pub's coal flames are cut out in world space about its own grate: the same shader, about the object's origin."""
    sh = _sh()

    def make():
        patch = {"MPFX": "MAT_vic_s%d_" % round(scale * 100)}
        if hasattr(sh, "FL_K"):
            patch["FL_K"] = dict(sh.FL_K, gain=sh.FL_K.get("gain", 1.0) * 1.3 / scale)
        with _as(sh, "x", **patch):
            m = sh.m_flame()
        nt = m.node_tree
        for ln in [ln for ln in nt.links if ln.from_node.type == "NEW_GEOMETRY" and ln.from_socket.name == "Position"]:
            sock = ln.to_socket
            nt.links.remove(ln)                                                # (the link itself is dead from here on)
            nt.links.new(nt.nodes.new("ShaderNodeTexCoord").outputs["Object"], sock)
            if sock.node.type == "VECT_MATH" and sock.node.operation == "SUBTRACT":
                sock.node.inputs[1].default_value = (0.0, 0.0, 0.0)
        return m
    return _cached("flame%d" % round(scale * 100), make)


def fireplace(col, name, room, wall, a, scale=0.75, surround="iron", hearth=0.55, dress=("irons", "scuttle"), watts=60.0, seed=1):
    """The pub's register grate with its coal fire, brought down to a bedroom or parlour size: chimney-piece ("iron",
    "slate" or an (r, g, b) paint), arched plate, bars, coals, flames, ash and stone hearth reaching `hearth` into the
    room. The wall needs `fire_opening(a, scale)` and the floor hole (half width 1.3 * scale, `hearth`). dress, any of:
    "irons", "scuttle", "fender", "brush", "mantel". Shelf at 1.45 * scale, 0.87 * scale half width. -> (objects, lights)"""
    sh, M = _sh(), dict(_shm())
    if surround != "slate":
        M["slate"] = M["iron_paint"] if surround == "iron" else wood(surround)
    M["copper"], M["flame"] = M["iron_paint"], _local_flame(scale)
    H = dict(_pub().HEARTH, cx=0.0, y_front=0.0, floor_y=-hearth / scale)
    before = core.names(col)
    with _as(sh, name, seed):
        sh.build_fireplace(col, SimpleNamespace(**dict(vars(_pub()), HEARTH=H)), M)
    want = {"Hearth_irons": "irons", "Hearth_scuttle": "scuttle", "Hearth_brass": "fender", "Hearth_brush": "brush", "Mantel": "mantel"}
    objs = []
    for o in core.new_objects(col, before):
        tag = next((v for k, v in want.items() if o.name[len(name) + 1:].startswith(k)), None)
        if (tag and tag not in dress) or (tag == "mantel" and "fender" not in dress and "ceramics" not in o.name):
            bpy.data.objects.remove(o)
        else:
            objs.append(o)
    n, p = room.normal(wall), room.at(wall, a, 0.0, 0.010)
    mtx = Matrix.Translation(p) @ Matrix.Rotation(math.atan2(n[1], n[0]) + PI / 2, 4, "Z") @ Matrix.Scale(scale, 4)
    core.place(objs, matrix=mtx)
    lights = [("Fire_" + name, tuple(mtx @ Vector((0, 0.0, 0.64))), watts * 0.6, (1.0, 0.4, 0.1), 0.08),
              ("Fire_room_" + name, tuple(mtx @ Vector((0, -0.8, 0.42))), watts * 0.4, (1.0, 0.42, 0.12), 0.2),
              ("Fire_grate_" + name, tuple(mtx @ Vector((0, 0.1, 0.52))), watts * 0.1, (1.0, 0.35, 0.08), 0.04)]
    return objs, lights


# ------------------------------------------------------------------------------------------------ furniture and dressing
def _parts(name, seed, fine=1.0):
    return _fu().Parts(name, 5000 + 37 * seed, fine)


def _finish(P, col, name, M=None):
    fu = _fu()
    with _as(fu, name):
        P.group = "P"
        return P.objs(col, M or _fum())


def chair(col, name, xy, yaw=0.0, kind="windsor", quirk="", z=0.0, seed=1):
    """A worn kitchen chair at (x, y); it faces local +y turned by yaw. kind: windsor, lath, bentwood."""
    fu = _fu()
    P, r = _parts(name, seed), np.random.default_rng(seed)
    fu._chair(P, fu.Fr((xy[0], xy[1], z - 0.004), yaw=yaw), r, {"windsor": 0, "lath": 1, "bentwood": 2}[kind], quirk)
    return _finish(P, col, name)


def table(col, name, xy, width=0.9, depth=0.6, height=0.73, yaw=0.0, legs="turned", drawer=True, wood_key="deal", z=0.0, seed=1):
    """A plain table: a top of separate boards, aprons, four legs ("turned" or "square"), one knobbed drawer on the local -y
    side. wood_key: "deal" (scrubbed) or "wood" (stained). width along local x."""
    fu = _fu()
    P, r = _parts(name, seed), np.random.default_rng(seed)
    W = P[wood_key]
    F = fu.Fr((xy[0], xy[1], z - 0.003), yaw=yaw)
    th, n = 0.022, max(2, int(round(depth / 0.17)))
    ys = np.concatenate([[-depth / 2], np.sort(np.linspace(-depth / 2, depth / 2, n + 1)[1:-1] + r.uniform(-0.015, 0.015, n - 1)), [depth / 2]])
    for a, b in zip(ys[:-1], ys[1:]):
        dz = r.uniform(-0.001, 0.0006)
        fu.box(W, F, -width / 2 + r.uniform(0, 0.002), width / 2 - r.uniform(0, 0.002), a + 0.0006, b - 0.0006, height - th + dz, height + dz, wear=0.55, tone=r.uniform(0.2, 0.9))
    ix, iy, lg, zt = width / 2 - 0.05, depth / 2 - 0.045, 0.024, height - th - 0.0008
    for sy in (-1, 1):
        gap = 0.2 if (drawer and sy < 0 and width > 0.6) else 0.0
        y0, y1 = sorted((sy * iy + 0.011, sy * iy - 0.011))
        for x0, x1, z0, z1 in ([(-ix, ix, zt - 0.11, zt)] if not gap else [(-ix, -gap, zt - 0.11, zt), (gap, ix, zt - 0.11, zt), (-gap, gap, zt - 0.014, zt), (-gap, gap, zt - 0.11, zt - 0.1)]):
            fu.box(W, F, x0, x1, y0, y1, z0, z1, wear=0.2)
        if gap:
            ot = r.uniform(0.0, 0.012)
            fu.box(W, F, -gap + 0.002, gap - 0.002, -iy - 0.012 - ot, -iy + 0.008 - ot, zt - 0.0985, zt - 0.0155, wear=0.4)
            fu.lathe(P["wood"], fu.Fr(F((0, -iy - 0.012 - ot, zt - 0.056)), M=np.array([F.vec((1, 0, 0)), F.vec((0, 0, 1)), F.vec((0, -1, 0))])),
                     [(0.009, 0.0), (0.008, 0.008), (0.016, 0.016), (0.018, 0.024), (0.012, 0.031), (0.0005, 0.033)], seg=18, wear=0.8)
    for sx in (-1, 1):
        y0, y1, x = -iy, iy, sx * ix
        fu.box(W, F, x - 0.011, x + 0.011, y0, y1, zt - 0.11, zt, wear=0.2)
        for sy in (-1, 1):
            Fl = F.sub(o=(sx * ix, sy * iy, 0.0), yaw=r.normal(0, 0.01))
            zk = zt - 0.13
            fu.box(W, Fl, -lg, lg, -lg, lg, zk, zt, wear=0.35)
            if legs == "turned":
                prof = fu.turning([(0.0, 0.013), (0.012, 0.017), (0.045, 0.0165), (0.07, 0.012), (0.1, 0.016), (zk * 0.45, 0.021), (zk * 0.85, 0.024), (zk - 0.03, 0.017), (zk, 0.023)],
                                  beads=[(zk * 0.88, 0.005, 0.006), (0.085, 0.004, 0.005)], n=40)
                fu.lathe(W, Fl, prof, seg=22, wear=np.repeat(np.clip(0.75 - np.linspace(0, 1.4, len(prof)), 0.15, 1), 22))
            else:
                W.tube(Fl(np.array([[(-q, -q, zz), (q, -q, zz), (q, q, zz), (-q, q, zz)] for zz, q in ((0.0, 0.015), (0.2, 0.018), (zk, lg - 0.001))])), wear=0.5)
    return _finish(P, col, name)


def shelf(col, name, room, wall, a, z, width=0.9, depth=0.18, tiers=1, pitch=0.3, paint="deal", seed=1):
    """Wall shelves of one board each on forged iron brackets; the tops are at z + pitch * i. Things stand 0.03..depth - 0.02 off the wall."""
    ba, M = _ba(), _bam()
    rng = np.random.default_rng(seed)
    run = ba.Run(room.at(wall, a, 0.0, 0.013), -np.array(room.along(wall)), room.normal(wall))
    with _as(ba, name):
        F, B = ba.Asm(760 + seed, [_bar_wood(paint)]), ba.small(M, 770 + seed)
        for i in range(tiers):
            zt = z + pitch * i
            ba.hbox(F, run, 0.0, depth, zt - 0.02, zt, -width / 2, width / 2, zone=0.5)
            for s in (-0.36, 0.36):
                s = s * width + rng.uniform(-0.01, 0.01)
                ba.box(B, run.fz, s - 0.011, s + 0.011, 0.0, 0.005, zt - 0.02 - depth * 0.8, zt - 0.021, mat=ba.K["iron"])
                ba.box(B, run.fz, s - 0.011, s + 0.011, 0.0, depth * 0.86, zt - 0.0255, zt - 0.0205, mat=ba.K["iron"])
                pts = ba.chaikin([run.at(s, 0.004, zt - 0.02 - depth * 0.72), run.at(s, depth * 0.2, zt - 0.02 - depth * 0.52), run.at(s, depth * 0.62, zt - 0.06), run.at(s, depth * 0.78, zt - 0.026)], 2)
                ba.sweep(B, pts, ba.circ(0.004, 6), up=run.S, mat=ba.K["iron"])
        return [F.obj("Boards", col, 0.0018), B.obj("Brackets", col, 0.0006)]


def cupboard(col, name, room, wall, a, width=0.95, height=1.15, depth=0.42, doors=2, paint="deal", ajar=0.0, z=0.0, seed=1):
    """A panelled cupboard standing on the floor (or at z) with its back to a wall, centre at a; things stand on its top at
    z + height. ajar: degrees the viewer's right-hand door hangs open."""
    ba, M = _ba(), _bam()
    rng, Wp = np.random.default_rng(seed), _bar_wood(paint)
    run = ba.Run(room.at(wall, a, z, 0.03), -np.array(room.along(wall)), room.normal(wall))
    w2 = width / 2
    with _as(ba, name):
        F, P, B = ba.Asm(740 + seed, [Wp, M["deal"]]), ba.Asm(745 + seed, [Wp]), ba.small(M, 748 + seed)
        for s in (-w2, w2 - 0.02):
            ba.vbox(F, run, s, s + 0.02, 0.0, depth - 0.022, 0.0, height - 0.022)
        ba.vbox(F, run, -w2 + 0.02, w2 - 0.02, 0.0, 0.01, 0.05, height - 0.022, mat=1)
        for zs in (0.085, height * 0.52):
            ba.hbox(F, run, 0.01, depth - 0.03, zs - 0.018, zs, -w2 + 0.02, w2 - 0.02, mat=1)
        for s0, s1 in ((-w2, -w2 + 0.055), (w2 - 0.055, w2)):
            ba.vbox(F, run, s0, s1, depth - 0.022, depth, 0.0, height - 0.022, zone=0.5)
        ba.hbox(F, run, depth - 0.022, depth, 0.02, 0.085, -w2 + 0.055, w2 - 0.055, zone=0.6)
        ba.hbox(F, run, depth - 0.022, depth, height - 0.075, height - 0.022, -w2 + 0.055, w2 - 0.055, zone=0.4)
        ba.mould(F, run.fs, [(0.0, height - 0.022), (depth + 0.012, height - 0.022), (depth + 0.022, height - 0.016), (depth + 0.026, height - 0.008), (depth + 0.02, height), (0.0, height)], -w2 - 0.02, w2 + 0.02, cuts=2, zone=0.8)
        dw = (width - 0.11) / doors
        for i in range(doors):
            left = i < doors / 2
            side = 1 if left else -1
            s_h = -w2 + 0.055 + i * dw if left else -w2 + 0.055 + (i + 1) * dw
            ang = math.radians(ajar) if i == doors - 1 else math.radians(rng.uniform(0, 1.5))
            ba.door(F, P, B, ba.swung(run, s_h + side * 0.002, depth - 0.018, ang, side), dw - 0.005, 0.09, height - 0.08, rng)
        return [o for o in (F.obj("Carcase", col, 0.0015), P.obj("Panels", col, 0.001), B.obj("Brass", col, 0.0005)) if o]


def m_brick(paint=None, dado=None):
    """Brick by p2col; paint: an (r, g, b) limewash flaking off it; dado: (height, colour) of a darker painted band below."""
    nm = "brick_" + str(paint) + str(dado)

    def make():
        q = _sh().NT("brick_%d" % len(_MATS))
        n1, n2, n3 = q.noise(q.obj, 1.4, 5.0, 0.65, 0.5), q.noise(q.obj, 11.0, 4.0, 0.7), q.noise(q.obj, 90.0, 4.0, 0.65)
        col = q.mix(1.0, q.col, q.ramp(n2, [(0.25, (0.6, 0.58, 0.55)), (0.75, (1.3, 1.25, 1.2))]), "MULTIPLY")
        soot = q.step(q.add(n1, q.mul(q.wear, 0.5)), 0.4, 0.95)
        col = q.mix(q.mul(soot, 0.75), col, (0.016, 0.014, 0.012))
        rough = 0.88
        if paint is not None:
            coat = q.mix(1.0, tuple(paint), q.ramp(n1, [(0.3, (0.68, 0.64, 0.56)), (0.7, (1.08, 1.06, 1.02))]), "MULTIPLY")
            if dado:
                z = q.sep(q.obj)[2]
                edge = q.add(z, q.mul(q.sub(n2, 0.5), 0.012))
                coat = q.mix(q.step(edge, dado[0] - 0.002, dado[0] + 0.002, 1.0, 0.0), coat, q.mix(1.0, tuple(dado[1]), q.ramp(n2, [(0.3, (0.75, 0.75, 0.75)), (0.7, (1.2, 1.2, 1.2))]), "MULTIPLY"))
            coat = q.mix(q.mul(q.wear, 0.8), coat, (0.03, 0.024, 0.018))
            bare = q.step(q.add(q.add(q.mul(n2, 0.6), q.mul(n3, 0.4)), q.add(q.mul(q.edge(0.55, 0.75), 0.14), q.mul(q.aux, 0.22))), 0.665, 0.69)
            col = q.mix(q.sub(1.0, bare), col, coat)
            rough = 0.62 if dado else 0.8
        dm = q.add(q.aux, q.mul(q.sub(n1, 0.5), 0.6))
        wet = q.step(dm, 0.4, 0.55)
        col = q.mix(q.mul(wet, 0.6), col, q.mix(n2, (0.03, 0.032, 0.02), (0.1, 0.095, 0.065)))
        q.set(color=col, rough=q.sub(q.add(rough - 0.06, q.mul(n3, 0.16)), q.mul(wet, 0.25)), spec=0.3)
        q.bump(q.add(q.mul(n2, 0.7), q.mul(n3, 0.4)), 0.5, 0.0022)
        return q.m
    return _cached(nm, make)


def brickwork(col, name, room, wall, z0, z1, outside=None, paint=None, dado=None, rising=0.0, flames=(), reveal=0.0, colour=(0.2, 0.135, 0.08), seed=1):
    """Individual bricks in Flemish bond with raked joints on a wall's room face, or (outside=thickness) on its far face.
    paint: limewash colour for cells and passages, dado: (height, colour) painted band. rising, flames, reveal as `plaster_wall`."""
    sh, f = _sh(), room.faces[wall]
    g = sh.Geo(6800 + seed)
    rng, sgn, base = g.rng, (1.0 if outside is None else -1.0), (0.0 if outside is None else -outside)
    a0, a1 = (0.0, f.L) if outside is None else (-0.25, f.L + 0.25)
    rects, row = [], 0
    z = z0
    while z < z1 - 0.01:
        a, k = a0 - (0.0 if row % 2 else 0.165), row % 2
        while a < a1:
            w = 0.225 if k % 2 == 0 else 0.1125
            rects.append((max(a, a0), min(a + w, a1), z, min(z + 0.075, z1)))
            a, k = a + w, k + 1
        z, row = z + 0.075, row + 1
    R = np.array(sh.cut([r for r in rects if r[1] - r[0] > 0.02], f.holes))
    m = len(R)
    j = rng.uniform(0.003, 0.0062, (m, 4))
    A0, A1, Z0, Z1 = R[:, 0] + j[:, 0], R[:, 1] - j[:, 1], R[:, 2] + j[:, 2], R[:, 3] - j[:, 3]
    dd = rng.uniform(-0.0015, 0.0025, m)
    rings = []
    for d, e in ((-0.004, 0.0), (0.0065, 0.0), (0.0095, 0.0015), (0.0105, 0.005)):
        c = np.minimum(0.0035 + e, np.minimum(A1 - A0, Z1 - Z0) * 0.3)
        ring = [(A0 + c, Z0 + e), (A1 - c, Z0 + e), (A1 - e, Z0 + c), (A1 - e, Z1 - c), (A1 - c, Z1 - e), (A0 + c, Z1 - e), (A0 + e, Z1 - c), (A0 + e, Z0 + c)]
        rings.append(f.P(np.stack([x for x, _ in ring], 1), np.stack([y for _, y in ring], 1), base + sgn * (np.full((m, 8), d) + dd[:, None])))
    P = np.stack(rings, 1)
    am, zm = (A0 + A1) / 2, (Z0 + Z1) / 2

    def stain(a, zz, pts):
        dp = np.zeros(np.shape(a))
        if rising:
            dp = np.clip(1.0 - 0.5 * zz / (rising * (0.5 + sh.vnoise(a * 1.1, a * 0, seed))), 0, 1)
        return dp, _soot(flames, pts)
    dp, so = stain(am, zm, f.P(am, zm, 0.0))
    tint = np.array(colour)[None] * rng.uniform(0.55, 1.35, (m, 1)) * np.column_stack([rng.uniform(0.9, 1.2, m), np.ones(m), rng.uniform(0.75, 1.1, m)])
    n = 4 * 8
    g.tube(P, wear=np.repeat(so, n), aux=np.repeat(dp, n), col=np.repeat(tint, n, axis=0))
    ea, ez = _hole_lines(f.holes)
    aa, zz = _lines(a0, a1, 0.15, ea), _lines(z0, z1, 0.15, ez)
    A, Zz = np.meshgrid(aa, zz, indexing="ij")
    Pm = f.P(A, Zz, base + sgn * (0.0035 if paint is None else 0.0072))                     # limewash has half filled the joints
    dp, so = stain(A, Zz, Pm)
    gm = sh.Geo(6900 + seed)
    mort = (0.11, 0.1, 0.08, 0.0)
    _masked(gm, Pm, np.stack([A, Zz], -1), _cells(aa, zz, f.holes), flip=outside is None, wear=so.ravel(), aux=dp.ravel(), col=mort)
    if reveal:
        for h0, h1, hz0, hz1 in f.holes:
            hz0 = max(hz0, 0.0)
            c = f.P((h0 + h1) / 2, (hz0 + hz1) / 2, -reveal / 2)
            for p, q in (((h0, hz0), (h0, hz1)), ((h1, hz0), (h1, hz1)), ((h0, hz1), (h1, hz1)), ((h0, hz0), (h1, hz0))):
                pts = [f.P(p[0], p[1], 0.009), f.P(q[0], q[1], 0.009), f.P(q[0], q[1], -reveal), f.P(p[0], p[1], -reveal)]
                sh.quad(gm, *pts, c - (pts[0] + pts[2]) / 2, col=mort)
    with _as(sh, name):
        mat = m_brick(paint and tuple(paint), dado)
        return [g.obj("Bricks", col, mat, recalc=True, sharp=50.0), gm.obj("Mortar", col, mat, recalc=False)]


def counter(col, name, origin, along, normal, length, height=1.06, depth=0.6, pilasters=None, paint="mahogany", seed=1):
    """The pub's panelled counter front (plinth, frame-and-panel bays, pilasters with consoles, frieze) with a moulded top:
    origin = floor point at the start of the front, `normal` towards the public. The staff side is left open and plain."""
    ba, M = _ba(), _bam()
    n = max(1, int(round(length / 1.35)))
    pils = pilasters if pilasters is not None else [0.0] + [length * i / n for i in range(1, n)] + [length]
    Wp = _bar_wood(paint)
    run = ba.Run((0, 0, 0), ba.X, ba.Y)
    before = core.names(col)
    with _as(ba, name):
        F, P, T = ba.Asm(780 + seed, [Wp, M["deal"]]), ba.Asm(781 + seed, [Wp]), ba.Asm(782 + seed, [M["top"] if paint == "mahogany" else Wp])
        ba.front_run(F, P, run, length, pils)
        for s in (0.0, length - 0.022):
            ba.vbox(F, run, s, s + 0.022, -depth, -0.022, 0.0, 1.06)
        sec = [(-depth, 1.06), (0.06, 1.06), (0.074, 1.068), (0.08, 1.082), (0.08, 1.094), (0.074, 1.107), (0.062, 1.113), (-depth, 1.113)]
        ba.mould(T, run.fs, sec, -0.05, length + 0.05, cuts=4, zone=1.0)
        F.obj("Front", col, 0.002), P.obj("Panels", col, 0.0015), T.obj("Top", col, 0.0028, 3)
    objs = core.new_objects(col, before)
    A, N = np.array(along, float), np.array(normal, float)
    mtx = Matrix(((A[0], N[0], 0, origin[0]), (A[1], N[1], 0, origin[1]), (0, 0, height / 1.113, origin[2] if len(origin) > 2 else 0.0), (0, 0, 0, 1)))
    return core.place(objs, matrix=mtx)


def _image(P_M, art, stain=0.6, tint=(0.82, 0.74, 0.58)):
    fu, key = _fu(), "img_" + art.split("/")[-1].replace(".png", "")
    nm = "fu_%s_%d" % (key, stain * 100)
    P_M[key] = _cached(nm, lambda: fu.m_img(nm, art, tint=tint, stain=stain))
    return key


def framed_print(col, name, room, wall, a, z, width, height, art, style=0, rail_z=None, glazed=True, seed=1):
    """A print in a mitred frame behind glass ("victorian/print_cottage.png"; 0 ebonised and gilt, 1 maple), hung from a nail,
    or on cords from a picture rail whose underside is at rail_z. glazed=False for one that has lost its glass."""
    fu, M = _fu(), dict(_fum())
    key, P = _image(M, art, 0.3), _parts(name, seed, 0.7)
    fu.framed(P, SimpleNamespace(PICTURE_RAIL=rail_z), room.hang(wall, a, z), width, height, key, np.random.default_rng(seed), style, rail_z is not None)
    if not glazed:
        P.a.pop("pane", None)
    return _finish(P, col, name, M)


def bill(col, name, room, wall, a, z, width, height, art, peel=((1, 1, 0.06, 1.0),), rip=None, tear=0.5, crook=0.01, lift=0.002, stain=0.6, seed=1):
    """A pasted or pinned paper sheet with bubbles, jagged edges, peeled corners (u, v, size, curl) and a torn-off corner
    (u, v, size). lift: extra height off a papered or plastered wall (0.008 over tiles, 0.02+ over a notice board)."""
    fu, M = _fu(), dict(_fum())
    key, P = _image(M, art, stain), _parts(name, seed, 0.7)
    fu.bill(P, room.hang(wall, a, z), width, height, key, np.random.default_rng(seed), peel=peel, tear=tear, crook=crook, lift=lift, rip=rip)
    return _finish(P, col, name, M)


def notice_board(col, name, room, wall, a, z, width, height, colour=(0.02, 0.055, 0.032), paint="dark", seed=1):
    """A baize-covered board in a mitred frame, centre at (a, z); pin sheets to it with `bill(..., lift=0.012)`."""
    fu, M = _fu(), dict(_fum())
    P, F = _parts(name, seed), room.hang(wall, a, z)
    M["baize"] = _cached("baize%s" % (colour,), lambda: fu.m_cloth("baize_" + str(int(colour[1] * 1000)), tuple(colour), weave=900.0))
    fu.box(P["baize"], F, -width / 2 - 0.005, width / 2 + 0.005, 0.008, 0.022, -height / 2 - 0.005, height / 2 + 0.005)
    prof = [(-0.008, 0.02), (-0.008, 0.03), (0.0, 0.036), (0.01, 0.034), (0.016, 0.04), (0.045, 0.04), (0.054, 0.034), (0.056, 0.008), (0.0, 0.008), (0.0, 0.02)]
    fu.mitre_frame(P["wood"], F, width, height, prof, gap=0.0006, tone=0.4, wear=0.2)
    return _finish(P, col, name, M)


def clock(col, name, room, wall, a, z, width=0.42, height=0.85, seed=1):
    """The drop-dial wall clock (twenty to one), centre at (a, z)."""
    fu, M = _fu(), dict(_fum())
    P, F = _parts(name, seed, 0.7), room.hang(wall, a, z)
    with _as(fu, name, wall_fr=lambda *_: F):
        fu.clock(P, SimpleNamespace(WALL_ITEMS={"wall_clock": ("", "N", 0, 0, width, height)}), np.random.default_rng(seed))
    return _finish(P, col, name, M)


def newspaper(col, name, loc, yaw=0.0, art="print/newspaper_01_east_london_sentinel.png", width=0.3, height=0.2, seed=1):
    """A folded newspaper lying at loc."""
    fu, M = _fu(), dict(_fum())
    key, P = _image(M, art, 0.5, (0.8, 0.7, 0.52)), _parts(name, seed, 0.5)
    fu.newspaper(P, fu.Fr(loc, yaw=yaw), np.random.default_rng(seed), key, w=width, h=height)
    return _finish(P, col, name, M)


WARE = {                                                          # plain vessels: outer profile, wall, inside bottom, material, colour
    "cup": ([(0.0005, 0.003), (0.022, 0.0), (0.026, 0.003), (0.03, 0.012), (0.037, 0.04), (0.04, 0.068), (0.041, 0.072)], 0.0028, 0.008, "ceramic", (0.66, 0.63, 0.55)),
    "bowl": ([(0.0005, 0.003), (0.035, 0.0), (0.04, 0.004), (0.06, 0.02), (0.075, 0.048), (0.078, 0.06)], 0.0035, 0.01, "ceramic", (0.5, 0.4, 0.24)),
    "basin": ([(0.0005, 0.004), (0.08, 0.0), (0.088, 0.006), (0.125, 0.045), (0.152, 0.088), (0.172, 0.098), (0.174, 0.102)], 0.004, 0.012, "ceramic", (0.64, 0.62, 0.56)),
    "tin_mug": ([(0.0005, 0.002), (0.038, 0.0), (0.04, 0.002), (0.04, 0.08), (0.0415, 0.083)], 0.0012, 0.004, "pewter", (1, 1, 1)),
    "jar": ([(0.0005, 0.003), (0.045, 0.0), (0.049, 0.005), (0.05, 0.09), (0.043, 0.112), (0.043, 0.118), (0.048, 0.124), (0.046, 0.13)], 0.005, 0.01, "stone", (0.42, 0.32, 0.19)),
}


def ware(col, name, items, seed=1):
    """Bottles, crockery and pots in one object: items [(kind, (x, y, z)) or (kind, (x, y, z), {options})]. kinds: the bottles
    gin port hock burgundy stone case flask dumpy champ whisky bitters (options fill=0..1, lying=True, rot), and cup bowl
    basin tin_mug jar jug plates pewter tumbler kettle bucket (options s=scale, n=plates, flip)."""
    ba, M = _ba(), _bam()
    rng = np.random.default_rng(seed)
    with _as(ba, name):
        A, LB = ba.small(M, 900 + seed), ba.Asm(950 + seed, [M["paper"]] + M["labels"])
        for it in items:
            kind, p, kw = it[0], it[1], dict(it[2]) if len(it) > 2 else {}
            if kind in ba.BOTTLES:
                kw.setdefault("rot", rng.uniform(0, 6.28))
                ba.bottle(A, LB, p, rng, kind, **kw)
            elif kind == "jug":
                ba.jug(A, p, rng, rot=kw.pop("rot", rng.uniform(0, 6.28)), **kw)
            elif kind == "plates":
                ba.plates(A, p, rng, **kw)
            elif kind == "pewter":
                ba.pot(A, p, rng, **kw)
            elif kind == "tumbler":
                ba.glass(A, p, rng, **kw)
            elif kind == "kettle":
                fr_ = ba.upright(p, kw.get("rot", 0.0))
                q_ = kw.get("s", 1.0)
                body = [(0.0005, 0.0), (0.085, 0.0), (0.09, 0.005), (0.096, 0.04), (0.094, 0.075), (0.078, 0.105), (0.05, 0.122), (0.046, 0.128), (0.04, 0.133), (0.016, 0.141), (0.008, 0.146), (0.013, 0.158), (0.01, 0.166), (0.0005, 0.168)]
                ba.lathe(A, fr_, [(a * q_, b * q_) for a, b in body], seg=32, mod=ba.dents(rng, 4, 0.02, 0.09, 0.003), mat=ba.K["iron"], wear=0.3)
                sp = ba.chaikin([(0.085, 0, 0.045), (0.12, 0, 0.055), (0.135, 0, 0.1), (0.158, 0, 0.122)], 2) * q_
                ba.sweep(A, fr_(sp), ba.circ(0.011 * q_, 10), up=ba.axes(fr_)[2], scale=np.linspace(1.3, 0.75, len(sp)), mat=ba.K["iron"])
                ba.sweep(A, fr_(np.array([(0.085 * math.cos(t), 0, 0.115 + 0.105 * math.sin(t)) for t in np.linspace(0.12, PI - 0.12, 18)]) * q_), ba.circ(0.0045 * q_, 8), up=ba.axes(fr_)[2], mat=ba.K["iron"], wear=0.8)
            elif kind == "bucket":
                ba.bucket(A, p, rng, **kw)
            else:
                prof, wall_, bot, mat, colr = WARE[kind]
                s, fr_ = kw.get("s", 1.0) * rng.uniform(0.96, 1.04), ba.upright(p, rng.uniform(0, 6.28))
                prof = [(a * s, b * s) for a, b in prof]
                ba.shell(A, fr_, prof, wall_, bot * s, seg=36, mat=ba.K[mat], col=tuple(c * rng.uniform(0.92, 1.05) for c in kw.get("col", colr)), wear=rng.uniform(0.1, 0.7))
                if kind in ("cup", "tin_mug"):
                    h, r_ = prof[-1][1], prof[-2][0]
                    hp = ba.chaikin([(r_ * 0.96, 0, h * 0.86), (r_ + 0.02 * s, 0, h * 0.88), (r_ + 0.026 * s, 0, h * 0.5), (r_ * 0.9, 0, h * 0.26)], 2)
                    ba.sweep(A, fr_(hp), ba.circ(0.004 * s, 8, 0.0026 * s), up=ba.axes(fr_)[2], mat=ba.K[mat], col=colr)
        return [o for o in (A.obj("Ware", col, 0.0005), LB.obj("Labels", col, 0.0, solid=0.0002)) if o]


def bottle_candle(col, name, loc, height=0.09, watts=10.0, seed=1):
    """A lit tallow candle stuck in a green bottle down which old wax has run. -> (objects, lights)"""
    from . import metal
    fu = _fu()
    P = _parts(name, seed, 0.6)
    with _as(fu, name, candle=lambda *a, **k: None):
        fu.bottle_candle(P, fu.Fr(loc), np.random.default_rng(seed))
    objs = _finish(P, col, name)
    c, li = metal.candle(col, name + "_Candle", (loc[0], loc[1], loc[2] + 0.268), height, radius=0.0094, seed=seed, watts=watts)
    return objs + c, li
