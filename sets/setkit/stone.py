"""setkit.stone: walls, vaults, arches, piers, columns, moulded courses and dressed blocks of individual stones.

Built on hall2/masonry.py (the coursed wall stones, relieving arches, swept mouldings) and hall2/hearth.py (solid
dressed blocks). A wall is laid on a SURFACE: a mapping (u along, z up the surface, d out of the face into the
room) -> world. plane(), cylinder(), barrel() and revolved() make surfaces; wall() lays stones on any of them.
Everything is coloured by one material (mats.aged_stone) through the point colour attribute "h2m".
"""
import math
import random

import bpy
import numpy as np

from . import core, mats

Z = np.array((0.0, 0.0, 1.0))


def _M():
    return core.src("masonry")


def _H():
    return core.src("hearth")


# ------------------------------------------------------------------------------------------------ surfaces
class _Surface:
    curved_u = False
    curved_z = False

    def _set_flip(self, u, z):
        e = 1e-3
        p = self.to3(u, z, 0.0)
        du, dz, dn = self.to3(u + e, z, 0.0) - p, self.to3(u, z + e, 0.0) - p, self.to3(u, z, e) - p
        self.flip = float(np.dot(np.cross(du, dz), dn)) < 0

    def frame_at(self, u, z=0.0):
        """(point on the face, unit vector along +u, unit vector out of the face into the room) at (u, z)."""
        e = 1e-3
        p = self.to3(u, z, 0.0)
        return p, core.unit(self.to3(u + e, z, 0.0) - p), core.unit(self.to3(u, z, e) - p)


class _Plane(_Surface):
    def __init__(self, origin, along, normal):
        self.O, self.U, self.N = np.array(origin, float), core.unit(along), core.unit(normal)
        self._set_flip(0.0, 1.0)

    def to3(self, u, z, d):
        u, z, d = np.broadcast_arrays(np.asarray(u, float), np.asarray(z, float), np.asarray(d, float))
        return self.O + u[..., None] * self.U + z[..., None] * Z + d[..., None] * self.N


class _Cylinder(_Surface):
    curved_u = True

    def __init__(self, centre, radius, a0=0.0):
        self.C, self.R, self.a0 = np.array((centre[0], centre[1], centre[2] if len(centre) > 2 else 0.0), float), float(radius), a0
        self.length = 2 * math.pi * radius
        self._set_flip(1.0, 1.0)

    def u_at(self, angle_deg):
        """Arc length u at a compass angle (degrees anticlockwise from +x)."""
        return ((math.radians(angle_deg) - self.a0) % (2 * math.pi)) * self.R

    def to3(self, u, z, d):
        u, z, d = np.broadcast_arrays(np.asarray(u, float), np.asarray(z, float), np.asarray(d, float))
        a = self.a0 + u / self.R
        r = self.R - d
        return self.C + np.stack([r * np.cos(a), r * np.sin(a), z], -1)


class _Extruded(_Surface):
    """A cross-section polyline (lateral, height) extruded along a horizontal axis. z is arc length along the section."""
    curved_z = True

    def __init__(self, origin, axis, section):
        self.O, self.A = np.array(origin, float), core.unit(axis)
        self.S = np.cross(Z, self.A)
        P = np.asarray(section, float)
        self.P = P
        self.s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        self.length = float(self.s[-1])
        t = np.gradient(P, self.s, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        self.Nrm = np.stack([t[:, 1], -t[:, 0]], 1)            # right-hand normal of the direction of travel: into the room
        self._set_flip(1.0, self.length / 2)

    def to3(self, u, z, d):
        u, z, d = np.broadcast_arrays(np.asarray(u, float), np.asarray(z, float), np.asarray(d, float))
        lat = np.interp(z, self.s, self.P[:, 0]) + d * np.interp(z, self.s, self.Nrm[:, 0])
        hgt = np.interp(z, self.s, self.P[:, 1]) + d * np.interp(z, self.s, self.Nrm[:, 1])
        return self.O + u[..., None] * self.A + lat[..., None] * self.S + hgt[..., None] * Z


class _Revolved(_Surface):
    """A profile (radius, height) turned about a vertical axis. u is arc length at radius r_ref, z arc length up the profile."""
    curved_u = True
    curved_z = True

    def __init__(self, centre, profile, r_ref=None):
        self.C = np.array((centre[0], centre[1], 0.0), float)
        P = np.asarray(profile, float)
        self.P = P
        self.s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        self.length = float(self.s[-1])
        self.r_ref = float(r_ref if r_ref else P[:, 0].mean())
        self.around = 2 * math.pi * self.r_ref
        t = np.gradient(P, self.s, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        self.Nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        self._set_flip(1.0, self.length / 2)

    def to3(self, u, z, d):
        u, z, d = np.broadcast_arrays(np.asarray(u, float), np.asarray(z, float), np.asarray(d, float))
        r = np.interp(z, self.s, self.P[:, 0]) + d * np.interp(z, self.s, self.Nrm[:, 0])
        h = np.interp(z, self.s, self.P[:, 1]) + d * np.interp(z, self.s, self.Nrm[:, 1])
        a = u / self.r_ref
        return self.C + np.stack([r * np.cos(a), r * np.sin(a), h], -1)


def plane(origin, along, normal):
    """A flat wall face: origin (a point on the face at floor level), along (+u), normal (out of the face, into the room)."""
    return _Plane(origin, along, normal)


def cylinder(centre, radius):
    """The inside face of a round tower. u is arc length anticlockwise from +x (use .u_at(degrees)); .length is the way round."""
    return _Cylinder(centre, radius)


def barrel(origin, axis, half, spring, rise, n=240):
    """The underside of a barrel vault running along `axis` from `origin` (a floor point on the centre line): a half ellipse
    `half` wide each side, springing at height `spring`, rising `rise`. z runs across the vault 0 .. .length."""
    t = np.linspace(0.0, math.pi, n)
    return _Extruded(origin, axis, np.stack([-half * np.cos(t), spring + rise * np.sin(t)], 1))


def revolved(centre, profile, r_ref=None):
    """A dome, cone or shaft lining: profile [(radius, height), ...] from the bottom up, turned about the vertical through centre."""
    return _Revolved(centre, profile, r_ref)


def opening(c, half_w, sill, spring, apex, ring=0.31, surround=False):
    """An arched hole for wall(): centre c along u, half width, sill, springing and apex heights (apex - spring = half_w
    gives a round head, more gives a pointed one). ring: depth of the arch stones round the head. surround=True keeps the
    ring clear down the jambs too, for arch() or door_surround() to fill."""
    return _M().Opening(c, half_w, sill, spring, apex, ring, jamb_ring=surround)


def vault_shape(half, spring, rise):
    """left/right/top limits of an end or cross wall under a barrel vault: wall(..., **vault_shape(half, spring, rise))."""
    def lim(z):
        z = np.asarray(z, float)
        return half * np.sqrt(np.clip(1 - (np.maximum(z - spring, 0.0) / rise) ** 2, 0.0, 1.0))
    return dict(left=lambda z: -lim(z) + 0.0, right=lambda z: lim(z) + 0.0,
                top=lambda u: spring + rise * math.sqrt(max(0.0, 1 - min(1.0, abs(u) / half) ** 2)))


# ------------------------------------------------------------------------------------------------ staining
def stains(soot=0.1, soot_high=(2.2, 9.0, 0.45), flames=(), grime=0.4, damp=0.6, damp_floor=1.1, streaks=0.5, seed=0):
    """Returns a stain function for wall(), vault(), arch(), ...: world points -> (soot 0..1, damp 0..1).
    soot: level everywhere. soot_high (z0, z1, amount): soot gathering upward between two heights. flames: [(x, y, z), ...]
    of torches, lamps and fires; a smoke plume is drawn up the stone above each. grime: dirty patches. damp: strength of
    green damp; damp_floor: how high it creeps from the floor; streaks: seepage running down."""
    M = _M()
    o = 13.7 * seed

    def f(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        n1 = M.fbm(x * 0.7 + 3 + o, y * 0.7 + 9, z * 0.7 + 1, 3)
        z0, z1, amt = soot_high
        s = soot + amt * np.clip((z - z0) / max(z1 - z0, 1e-6), 0, 1) ** 1.3
        for fx, fy, fz in flames:
            up = z - fz
            wid = 0.42 + 0.12 * np.clip(up, 0, 3)
            lick = M.fbm(x * 11 + 2, y * 11 + 7, z * 0.9, 3)
            s = s + 2.6 * np.exp(-(np.hypot(x - fx, y - fy) / wid) ** 2) * M.smooth(-0.1, 0.3, up) * (1 - M.smooth(0.8, 2.2, up)) * np.clip((lick - 0.3) / 0.3, 0.4, 1.3)
        s = s + grime * np.clip((M.fbm(x * 1.7 + 5 + o, y * 1.7 + 1, z * 1.1 + 8, 3) - 0.47) / 0.18, 0, 1)
        s = np.clip(s * (0.5 + 1.0 * n1), 0, 1)
        streak = M.fbm(x * 2.3 + 11 + o, y * 2.3 + 4, z * 0.22, 3)
        d = np.clip((streak - 0.51) / 0.14, 0, 1) * streaks + np.clip(1 - z / max(damp_floor, 1e-6), 0, 1) * (0.25 + 0.9 * n1)
        return s, np.clip(d * damp / 0.6, 0, 1)
    return f


# ------------------------------------------------------------------------------------------------ coursed walls
def _core(mb, surf, u0, u1, zlo, topf, holes, T, du, dz):
    """The mortar backing just behind the stone faces, with the openings cut through and their reveals."""
    M = _M()
    us = set(np.linspace(u0, u1, max(2, int(math.ceil((u1 - u0) / du)) + 1)).tolist())
    for o in holes:
        for a in np.linspace(-1, 1, 29):
            us.add(o.c + o.hw * math.sin(a * math.pi / 2))
    us = sorted(u for u in us if u0 - 1e-9 <= u <= u1 + 1e-9)
    Q = []
    for ua, ub in zip(us[:-1], us[1:]):
        m = 0.5 * (ua + ub)
        h = next((o for o in holes if abs(m - o.c) < o.hw), None)
        ta, tb, ba, bb = float(topf(ua)), float(topf(ub)), float(zlo(ua)), float(zlo(ub))
        parts = [((ba, bb), (ta, tb))]
        if h is not None:
            parts = [((float(h.top(ua)), float(h.top(ub))), (ta, tb))]
            if h.sill > max(ba, bb) + 1e-6:
                parts.append(((ba, bb), (h.sill, h.sill)))
        for (la, lb), (xa, xb) in parts:
            span = max(xa - la, xb - lb)
            if span < 1e-4:
                continue
            k = max(1, int(math.ceil(span / dz)))
            for i in range(k):
                f0, f1 = i / k, (i + 1) / k
                Q.append([surf.to3(ua, la + f0 * (xa - la), -M.MORTAR), surf.to3(ub, lb + f0 * (xb - lb), -M.MORTAR),
                          surf.to3(ub, lb + f1 * (xb - lb), -M.MORTAR), surf.to3(ua, la + f1 * (xa - la), -M.MORTAR)])
    for o in holes:
        ring = [(o.c - o.hw, o.sill)] + [(u, float(o.top(u))) for u in us if abs(u - o.c) <= o.hw + 1e-9] + [(o.c + o.hw, o.sill)]
        for (ua, za), (ub, zb) in zip(ring, ring[1:] + ring[:1]):
            Q.append([surf.to3(ua, za, -M.MORTAR), surf.to3(ub, zb, -M.MORTAR), surf.to3(ub, zb, -T), surf.to3(ua, za, -T)])
    if Q:
        mb.quads(np.array(Q))


def wall(col, name, surf, u0, u1, z0, z1, openings=(), seed=1, stain=None, course=0.35, bands=(), left=None, right=None,
         top=None, piece=5.0, core_thick=1.0, rings=True):
    """Individual coursed stones on a surface between u0..u1 and z0..z1, with a mortar backing behind them.
    openings: [opening(...), ...] left clear (each gets its ring of arch stones unless it was made with surround=True).
    bands: extra heights where a course joint must fall. left/right: limits as functions of z, top: wall top as a function
    of u (see vault_shape) for walls that are not rectangles. piece: the wall is split into objects about this long.
    Returns the objects: <name>_0.. (stones) and <name>_Core."""
    M = _M()
    rnd = random.Random(seed)
    stain = stain or stains()
    zs = sorted({z0, z1} | {b for b in bands if z0 < b < z1} | {o.spring for o in openings if z0 + 0.2 < o.spring < z1 - 0.2})
    crs = M.courses(rnd, zs, course)
    n = max(1, int(math.ceil((u1 - u0) / piece)))
    mbs = [M.MB() for _ in range(n)]

    def pick(uc):
        return mbs[int(min(n - 1, max(0, (uc - u0) / (u1 - u0) * n)))]
    M.lay_wall(surf, rnd, crs, list(openings), left or M._const(u0), right or M._const(u1), pick)
    if rings:
        for o in openings:
            if not o.jamb_ring and o.ring > 0.02:
                M.arch_ring(surf, pick(o.c), rnd, o)
    out = [mb.finish(f"{name}_{i}", mats.aged_stone(), col, stain) for i, mb in enumerate(mbs)]
    cm = M.MB()
    holes = [M.Opening(o.c, o.hw + (0.03 if o.jamb_ring else 0.0), o.sill, o.spring, o.apex + (0.03 if o.jamb_ring else 0.0), 0.0) for o in openings]
    topf, m = top or (lambda u: z1), 0.05                      # the backing runs a little past every edge, so no slit shows where two surfaces meet
    _core(cm, surf, u0 - m, u1 + m, lambda u: z0 - m, lambda u: topf(u) + m, holes, core_thick,
          0.25 if (surf.curved_u or top is not None) else 1e9, 0.2 if surf.curved_z else 1e9)
    out.append(cm.finish(f"{name}_Core", mats.mortar(), col))
    return [o for o in out if o is not None]


def vault(col, name, origin, axis, length, half, spring, rise, seed=1, stain=None, course=0.42, piece=6.0):
    """A barrel vault of individual stones over a room `length` long (see barrel()). Returns the objects."""
    surf = barrel(origin, axis, half, spring, rise)
    return wall(col, name, surf, 0.0, length, 0.0, surf.length, seed=seed, stain=stain or stains(), course=course, piece=piece)


# ------------------------------------------------------------------------------------------------ solid dressed blocks
def _solid(hmb, name, col, stain):
    """Turns a hearth-style collector of closed stone islands into one object with the shared stone material."""
    if not hmb.v:
        return None
    V, C = np.concatenate(hmb.v), np.concatenate(hmb.c)
    L, S = np.concatenate(hmb.loops), np.concatenate(hmb.sizes)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(len(L))
    me.loops.foreach_set("vertex_index", L.astype(np.int32))
    me.polygons.add(len(S))
    me.polygons.foreach_set("loop_start", np.concatenate(([0], np.cumsum(S)[:-1])).astype(np.int32))
    me.update(calc_edges=True)
    me.validate(verbose=False)
    me.shade_smooth()
    s, d = (stain or stains())(V)
    A = np.zeros((len(V), 4), np.float32)
    A[:, 0], A[:, 1], A[:, 2] = C[:, 0], np.clip(s, 0, 1), d
    me.color_attributes.new("h2m", "FLOAT_COLOR", "POINT").data.foreach_set("color", A.ravel())
    me.materials.append(mats.aged_stone())
    ob = core.link(col, name, me)
    m = ob.modifiers.new("WN", "WEIGHTED_NORMAL")
    m.keep_sharp, m.weight = False, 60
    return ob


def _block(hmb, fr, x0, x1, y0, y1, z0, z1, seed, gap=0.004, r=0.012, chip=1.0):
    O, X, Y = fr
    x0, x1, y0, y1, z0, z1 = x0 + gap, x1 - gap, y0 + gap, y1 - gap, z0 + gap, z1 - gap
    if min(x1 - x0, y1 - y0, z1 - z0) < 0.02:
        return

    def mapf(a):
        return O + (x0 + a[:, 0:1] * (x1 - x0)) * X + (y0 + a[:, 2:3] * (y1 - y0)) * Y + (z0 + a[:, 1:2] * (z1 - z0)) * Z
    thin = min(1.0, min(x1 - x0, y1 - y0, z1 - z0) / 0.25)          # a thin slab cannot lose as much as a block can
    _H().stone(hmb, (x1 - x0, z1 - z0, y1 - y0), mapf, seed, r=r, chip=1.5 * chip * thin ** 2, lumpy=1.6 * thin)


def _frame(origin, x_dir):
    X = core.unit((x_dir[0], x_dir[1], 0.0))
    return np.array(origin, float), X, np.cross(Z, X)


def blocks(col, name, boxes, origin=(0, 0, 0), x_dir=(1, 0, 0), seed=1, stain=None, r=0.012, chip=1.0):
    """Dressed stones, one per box (x0, x1, y0, y1, z0, z1) in the frame at `origin` whose +x is x_dir (y to its left, z up):
    slabs, steps, kerbs, lintels, troughs. Each has rounded arrises, chips and its own tone. Returns [object]."""
    hmb = _H().MB()
    fr = _frame(origin, x_dir)
    for i, b in enumerate(boxes):
        _block(hmb, fr, *b, seed=seed * 1009 + i, r=r, chip=chip)
    return [o for o in [_solid(hmb, name, col, stain)] if o]


def ashlar(col, name, box, origin=(0, 0, 0), x_dir=(1, 0, 0), course=0.3, length=0.75, seed=1, stain=None, cap=0.0):
    """A solid mass (x0, x1, y0, y1, z0, z1) built of coursed blocks with broken joints: a pier, a plinth, a tomb chest, a
    bench, a stair core. cap > 0 adds one oversailing top slab of that thickness. Returns [object]."""
    rnd = random.Random(seed)
    x0, x1, y0, y1, z0, z1 = box
    hmb = _H().MB()
    fr = _frame(origin, x_dir)
    ztop = z1 - cap
    nz = max(1, int(round((ztop - z0) / course)))
    hs = np.array([rnd.uniform(0.8, 1.25) for _ in range(nz)])
    zs = z0 + np.concatenate(([0.0], np.cumsum(hs))) * (ztop - z0) / hs.sum()
    longx = (x1 - x0) >= (y1 - y0)
    a0, a1, b0, b1 = (x0, x1, y0, y1) if longx else (y0, y1, x0, x1)
    k = 0
    for za, zb in zip(zs[:-1], zs[1:]):
        na = max(1, int(round((a1 - a0) / (length * rnd.uniform(0.8, 1.25)))))
        ca = np.linspace(a0, a1, na + 1)
        ca[1:-1] += np.array([rnd.uniform(-0.3, 0.3) for _ in range(na - 1)]) * (a1 - a0) / na
        nb = 2 if (b1 - b0) > 0.85 else 1
        cb = [b0, b1] if nb == 1 else [b0, b0 + (b1 - b0) * rnd.uniform(0.4, 0.6), b1]
        for ua, ub in zip(ca[:-1], ca[1:]):
            for va, vb in zip(cb[:-1], cb[1:]):
                k += 1
                bx = (ua, ub, va, vb) if longx else (va, vb, ua, ub)
                _block(hmb, fr, bx[0], bx[1], bx[2], bx[3], za, zb, seed * 2003 + k)
    if cap:
        _block(hmb, fr, x0 - 0.04, x1 + 0.04, y0 - 0.04, y1 + 0.04, ztop, z1, seed * 2003 + k + 1, r=0.018)
    return [o for o in [_solid(hmb, name, col, stain)] if o]


def steps(col, name, origin, x_dir, width, n, rise=0.19, going=0.3, seed=1, stain=None):
    """A straight flight climbing along x_dir from origin (the foot, centre of the flight): n solid step stones. [object]"""
    bx = [(i * going, (i + 1) * going + (0.03 if i < n - 1 else 0.0), -width / 2, width / 2, i * rise if i else -0.02, (i + 1) * rise) for i in range(n)]
    return blocks(col, name, bx, origin, x_dir, seed, stain, r=0.02)


# ------------------------------------------------------------------------------------------------ arches
def _arch_path(hw, rise, kind):
    """Intrados from the left springing over to the right: points (x, z above the springing), outward normals, arc length."""
    if kind == "pointed" and rise > hw * 1.02:
        R = (hw * hw + rise * rise) / (2 * hw)
        cx = hw - R
        a_ap = math.acos(-cx / R)
        a = np.linspace(0.0, a_ap, 120)
        px, pz, nx, nz = cx + R * np.cos(a), R * np.sin(a), np.cos(a), np.sin(a)
    else:
        t = np.linspace(0.0, math.pi / 2, 120)
        px, pz = hw * np.cos(t), rise * np.sin(t)
        nx, nz = np.cos(t) / hw, np.sin(t) / rise
        ln = np.hypot(nx, nz)
        nx, nz = nx / ln, nz / ln
    P = np.stack([np.concatenate([-px, px[::-1][1:]]), np.concatenate([pz, pz[::-1][1:]])], 1)       # px runs from the springing in to the crown
    N = np.stack([np.concatenate([-nx, nx[::-1][1:]]), np.concatenate([nz, nz[::-1][1:]])], 1)
    k = np.ones(9) / 9
    N = np.stack([np.convolve(np.pad(N[:, i], 4, mode="edge"), k, mode="valid") for i in range(2)], 1)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    S = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))))
    return P, N, S


def arch(col, name, origin, along, half_w, spring, rise, depth, ring=0.3, kind="pointed", jambs=True, base=0.0,
         inside=False, seed=1, stain=None, stone_len=0.3, proud=0.012):
    """An arch of separate voussoirs running right through a wall, with coursed jamb stones under it.
    origin: floor point under the crown, in the middle of the wall's thickness. along: horizontal direction of the wall.
    half_w, spring, rise: the clear opening (kind "pointed" needs rise > half_w; "round" is a half ellipse, a true half
    circle when rise == half_w). depth: wall thickness the stones pass through (they stand `proud` of each face).
    ring: radial depth of the stones. inside=True hangs the stones BELOW the given curve instead (a vault rib: give the
    vault's half, spring and rise) and leaves out the jambs. Returns [object]."""
    rnd = random.Random(seed)
    O = np.array(origin, float)
    A = core.unit((along[0], along[1], 0.0))
    Nn = np.cross(Z, A)
    P, Nr, S = _arch_path(half_w, rise, kind)
    total = float(S[-1])
    lo, hi = (-ring, 0.0) if inside else (0.0, ring)
    y0, y1 = -depth / 2 - proud, depth / 2 + proud

    def at(s, off):
        return (np.interp(s, S, P[:, 0]) + off * np.interp(s, S, Nr[:, 0]), np.interp(s, S, P[:, 1]) + off * np.interp(s, S, Nr[:, 1]))
    n = max(3, int(round(total / stone_len)))
    pointed = kind == "pointed" and rise > half_w * 1.02
    if pointed and n % 2:
        n += 1
    if not pointed and n % 2 == 0:
        n += 1
    w = np.array([rnd.uniform(0.88, 1.12) for _ in range(n)])
    if not pointed:
        w[n // 2] = 1.3                                                  # the keystone
    else:
        w = (w + w[::-1]) / 2
    cuts = total * np.concatenate(([0.0], np.cumsum(w) / w.sum()))
    hmb = _H().MB()
    for i in range(n):
        sa, sb = cuts[i] + 0.004, cuts[i + 1] - 0.004

        def mapf(a, sa=sa, sb=sb):
            x, z = at(sa + a[:, 0] * (sb - sa), lo + a[:, 1] * (hi - lo))
            return O + x[:, None] * A + (y0 + a[:, 2:3] * (y1 - y0)) * Nn + (spring + z)[:, None] * Z
        _H().stone(hmb, (sb - sa, ring, y1 - y0), mapf, seed * 3001 + i, r=0.014, chip=1.4, lumpy=1.4)
    if jambs and not inside and spring - base > 0.1:
        nz = max(1, int(round((spring - base) / 0.32)))
        hs = np.array([rnd.uniform(0.8, 1.25) for _ in range(nz)])
        zs = base + np.concatenate(([0.0], np.cumsum(hs))) * (spring - base) / hs.sum()
        for sgn in (-1.0, 1.0):
            for j, (za, zb) in enumerate(zip(zs[:-1], zs[1:])):
                wj = ring * (1.3 if (j + (sgn > 0)) % 2 else 0.85) * rnd.uniform(0.92, 1.08)
                xa, xb = sorted((sgn * half_w, sgn * (half_w + wj)))
                _block(hmb, (O, A, Nn), xa, xb, y0, y1, za if j else za - 0.02, zb, seed * 3001 + 500 + j + (1000 if sgn > 0 else 0), r=0.014)
    return [o for o in [_solid(hmb, name, col, stain)] if o]


# ------------------------------------------------------------------------------------------------ mouldings, columns
def moulded_course(col, name, path, z, seed=1, stain=None, height=0.12, closed=False, piece=(0.95, 1.5)):
    """A moulded string course in separate lengths with eased joints, along a plan path [(x, y), ...] at height z..z+height.
    The moulding stands out to the LEFT of the direction of travel (walk the room anticlockwise to have it face inward).
    closed=True joins the last point back to the first. Returns [object]."""
    M = _M()
    rnd = random.Random(seed)
    M.STR_Z0, M.STR_Z1 = z, z + height
    sc = height / 0.12
    prof = M.string_profile()
    prof = np.stack([prof[:, 0] * sc, prof[:, 1]], 1)
    pts = [np.asarray(p, float) for p in path]
    if closed:
        pts.append(pts[0])
    pts = M.densify(np.array(pts), 0.12)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    mb = M.MB()
    fr = (np.zeros(3), np.array((1.0, 0.0, 0.0)), np.array((0.0, 1.0, 0.0)), Z)
    i0 = 0
    while i0 < len(pts) - 1:
        want = cum[i0] + rnd.uniform(*piece)
        i1 = int(np.searchsorted(cum, want))
        if i1 >= len(pts) - 3:
            i1 = len(pts) - 1
        i1 = max(i1, i0 + 1)
        pl = pts[i0:i1 + 1]
        p2, nrm = M.poly_frames(pl)
        p2, nrm, shrink = M.with_ends(p2, nrm, 0.004, 0.004)
        tone = min(1.0, max(0.0, rnd.gauss(0.5, 0.15)))
        M.sweep(mb, fr, p2, nrm, prof, rnd, (tone, 1.0, 1.0), (0.012 * sc, z + height / 2), shrink, caps=(True, True), wear=(0.0012, 0.008), freq=24.0)
        i0 = i1
    return [o for o in [mb.finish(name, mats.aged_stone(), col, stain or stains())] if o]


def column(col, name, base, radius, height, seed=1, stain=None, drum=0.42, sides=40):
    """A free-standing round column of separate drums on a moulded base with a moulded capital, standing on `base` (x, y, z).
    Returns [object]."""
    M = _M()
    rnd = random.Random(seed)
    mb = M.MB()
    O = np.array(base, float)
    X, Y = np.array((1.0, 0.0, 0.0)), np.array((0.0, 1.0, 0.0))
    r = radius
    bh, ch = min(0.32, height * 0.12), min(0.34, height * 0.13)

    def tone():
        return (min(1.0, max(0.0, rnd.gauss(0.5, 0.16))), 1.0, 1.0)
    bp = [(0.0, 0.0), (r * 1.42, 0.0), (r * 1.42, bh * 0.36), (r * 1.36, bh * 0.42)] + M.arc(r * 1.24, bh * 0.56, r * 0.12, bh * 0.14, -70, 90, 7) + \
         [(r * 1.12, bh * 0.74)] + M.arc(r * 1.08, bh * 0.86, r * 0.07, bh * 0.1, -80, 90, 6) + [(r * 1.0, bh), (0.0, bh)]
    M.lathe(mb, O, X, Y, Z, M.densify(M.fillet(bp, 0.003), 0.04), sides, tone(), rot=rnd.random())
    za, zb = bh + 0.004, height - ch - 0.004
    n = max(1, int(round((zb - za) / drum)))
    hs = np.array([rnd.uniform(0.8, 1.25) for _ in range(n)])
    zs = za + np.concatenate(([0.0], np.cumsum(hs))) * (zb - za) / hs.sum()
    for q0, q1 in zip(zs[:-1], zs[1:]):
        b = rnd.uniform(0.006, 0.012)
        q0, q1 = q0 + 0.004, q1 - 0.004
        rr = r + rnd.uniform(-0.004, 0.003)
        pr = [(0.0, q0), (rr - b, q0), (rr - 0.29 * b, q0 + 0.29 * b)] + [(rr, q) for q in np.linspace(q0 + b, q1 - b, max(2, int((q1 - q0) / 0.06)))] + \
             [(rr - 0.29 * b, q1 - 0.29 * b), (rr - b, q1), (0.0, q1)]
        M.lathe(mb, O, X, Y, Z, pr, sides, tone(), rot=rnd.random())
    c0 = height - ch
    cp = [(0.0, c0), (r * 0.99, c0)] + M.arc(r * 1.0, c0 + ch * 0.1, r * 0.07, ch * 0.08, -80, 80, 6) + \
         [(r * (1.0 + 0.36 * t ** 2.2), c0 + ch * (0.2 + 0.5 * t)) for t in np.linspace(0, 1, 9)] + \
         [(r * 1.4, c0 + ch * 0.74), (r * 1.46, c0 + ch * 0.78), (r * 1.46, c0 + ch * 0.97), (r * 1.43, height), (0.0, height)]
    M.lathe(mb, O, X, Y, Z, M.densify(M.fillet(cp, 0.003), 0.04), sides, tone(), rot=rnd.random())
    return [o for o in [mb.finish(name, mats.aged_stone(), col, stain or stains())] if o]


def door_surround(col, name, origin, along, normal, half_w, spring, apex, seed=1, stain=None):
    """The moulded stone surround of a pointed doorway (jamb stones and voussoirs, 0.30 m wide, running 0.5 m back through
    the wall with a rebate for the leaf 0.295 m behind the face). origin: floor point in the middle of the doorway on the
    wall face; along: +u of the wall; normal: out of the face into the room. Use with opening(..., ring=0.30,
    surround=True) in wall(). Returns [object]."""
    M = _M()
    rnd = random.Random(seed)
    w = M.Wall(name, origin, core.unit(along), core.unit(normal))
    o = M.Opening(0.0, half_w, 0.0, spring, apex, 0.30, jamb_ring=True)
    jz, z = [], 0.0
    while z < spring:
        z += rnd.uniform(0.28, 0.42)
        jz.append(z)
    mb = M.MB()
    M.door_surround(mb, w, o, jz, rnd)
    return [o for o in [mb.finish(name, mats.aged_stone(), col, stain or stains())] if o]
