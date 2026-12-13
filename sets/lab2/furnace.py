"""lab2 part: the furnace. A master mason's chimneypiece (a four-centred gothic arch in a square label, clustered shafts with foliate
capitals, carved spandrels and keystone, a corbelled mantel with a dogtooth cornice, a tapering hood with the arms of the house and a
motto) which a scientist has turned into an alchemist's furnace (iron doors, grate, andirons, crane and kettle, a riveted sheet-iron
flue with damper and gauge, crucibles on the mantel, ash, soot, cracks).

The room (castle_lab2.build_room) still builds the log fire at the same place; this part builds everything else of the furnace.
Local frame used below: x to the viewer's right, y INTO the wall (the room is at negative y), z up; the origin is on the wall at the
furnace's angle (spec.FURNACE), 0.02 m in front of the wall face on its axis. Every object carries that frame as its matrix_world.
If the room module still builds the old plain furnace (the test box has an older castle_lab2.py) those old objects are removed first.
"""
import math
import random
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

PRE, MP = "LAB2_Furnace_", "MAT_lab2_furnace_"
LIGHTS = []

# ---------------------------------------------------------------------------------------------------------- dimensions (local, metres)
YB, YW = -1.30, 0.25            # front face of the chimney breast; back plane buried in the tower wall
PL, HZ = 0.20, 0.262            # plinth top; firebox hearth top (the room's log fire stands on HZ)
A, ZS, HR, R1, R2 = 0.50, 0.90, 0.30, 0.13, 0.80   # opening half width, spring height, rise, haunch radius, crown radius (four-centred arch)
BW = 0.205                      # width of the arch band and jamb plates
XL, ZT, ZM = 0.82, 1.70, 1.82   # half width of the breast; underside and top of the mantel shelf
FLZ = -0.014                    # stones that stand on the floor are bedded a little into it
HUB, HUZ0, HUZ1 = 2.04, 1.82, 3.32   # hood: first tapering course, frieze bottom, top of the tapering courses
EYE_E = (0.050, 0.042, 0.036)   # shaft centre heights above the face
SH_R = (0.036, 0.027, 0.025)    # shaft radii of the clustered colonnette


def say(*a):
    print("PART STATS", *a)


def unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / (n if n > 1e-12 else 1.0)


def frame_uv(axis):
    a = unit(axis)
    h = np.array((1.0, 0.0, 0.0)) if abs(a[0]) < 0.9 else np.array((0.0, 1.0, 0.0))
    u = unit(np.cross(a, h))
    return u, np.cross(a, u), a


_FBM = []


def fbm(x, y, z, o=3):
    if not _FBM:
        from setkit import core
        _FBM.append(core.src("masonry"))
    return _FBM[0].fbm(x, y, z, o)


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------------------------------------- mesh collector
def _weld(V, F, tol=1e-6):
    key = np.round(np.asarray(V) / tol).astype(np.int64)
    seen, remap, new = {}, np.empty(len(V), int), []
    for i, k in enumerate(map(tuple, key)):
        j = seen.get(k)
        if j is None:
            j = len(new)
            seen[k] = j
            new.append(V[i])
        remap[i] = j
    out = []
    for f in F:
        g = [int(remap[i]) for i in f]
        h = [g[0]] + [b for a, b in zip(g, g[1:]) if b != a]
        while len(h) > 1 and h[-1] == h[0]:
            h.pop()
        if len(set(h)) >= 3:
            out.append(h)
    return np.array(new), out


class MB:
    """Collects closed shells; finish() makes one object. recalc=True makes every shell face outward."""

    def __init__(self, name):
        self.name, self.V, self.T, self.C, self.F, self.n = name, [], [], [], [], 0

    def add(self, V, F, tone=0.5, cav=0.0, weld=False):
        V = np.asarray(V, float).reshape(-1, 3)
        if weld:
            V, F = _weld(V, F)
        k = len(V)
        self.V.append(V)
        self.T.append(np.broadcast_to(np.asarray(tone, float), (k,)).copy())
        self.C.append(np.broadcast_to(np.asarray(cav, float), (k,)).copy())
        self.F.extend([[i + self.n for i in f] for f in F])
        self.n += k
        return self.n - k

    def mesh(self, sharp=36.0):
        V, T, C = np.concatenate(self.V), np.concatenate(self.T), np.concatenate(self.C)
        me = bpy.data.meshes.new(self.name)
        me.from_pydata(V.tolist(), [], self.F)
        me.validate(verbose=False)
        shade(me, sharp, recalc=True)
        return me, V, T, C


def shade(me, sharp=36.0, recalc=False):
    bm = bmesh.new()
    bm.from_mesh(me)
    if recalc:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    lim = math.radians(sharp)
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        e.smooth = not (len(e.link_faces) == 2 and e.calc_face_angle(0.0) > lim)
    bm.to_mesh(me)
    bm.free()


class Ctx:
    """What every emit() needs: the collection, the frame matrix, the stain function."""
    col = None
    M = None
    objs = []


def stone_stain(P):
    """Soot (0..1) and damp for local points P (n,3): black in the firebox, tongues licking up over the arch and the hood."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    n1 = fbm(x * 7.0 + 3, y * 7.0 + 1, z * 1.1 + 5)
    n2 = fbm(x * 2.1 + 9, y * 2.1 + 4, z * 2.1)
    n3 = fbm(x * 14.0 + 1, y * 14.0 + 2, z * 14.0 + 3, 2)
    s = 0.05 + 0.22 * n2
    inside = (y > YB + 0.015) & (np.abs(x) < A + 0.02) & (z < 1.45)
    s = s + 0.95 * inside
    up = z - 0.95
    plume = np.exp(-(x / (0.56 + 0.20 * np.clip(up, 0, 2.2))) ** 2) * smoothstep(0.0, 0.3, up) * (1.0 - smoothstep(1.2, 2.7, up))
    lick = np.clip((n1 - 0.22) / 0.36, 0.32, 1.4)
    s = s + 2.1 * plume * lick
    dm = np.hypot(np.maximum(np.abs(x) - A, 0.0), np.maximum(z - 0.55, 0.0))
    s = s + 1.5 * np.exp(-(dm / 0.26) ** 2) * (0.5 + n3)
    s = s + (0.25 + 1.35 * np.exp(-(x / (0.62 - 0.12 * np.clip(z - 1.8, 0, 1.5))) ** 2)) * smoothstep(1.80, 1.95, z) * (1.0 - 0.75 * smoothstep(2.2, 3.3, z)) * np.clip((n1 - 0.10) / 0.55, 0.30, 1.15)      # smoke climbs the hood
    d = np.clip(1.0 - z / 0.45, 0, 1) * (0.2 + 0.9 * n2) * 0.8 + 0.12 * (n3 > 0.62)
    return np.clip(s, 0, 1), np.clip(d, 0, 1)


def emit(mb, suffix, mat, stone=True, bevel=0.0, sharp=36.0, rounds=0, M=None):
    """Turns a collector into an object in the part collection."""
    if not mb.V:
        return None
    me, V, T, C = mb.mesh(sharp)
    name = PRE + suffix
    me.name = name
    if stone:
        s, d = stone_stain(V)
        att = me.color_attributes.new("h2m", "FLOAT_COLOR", "POINT")
        Arr = np.zeros((len(V), 4), np.float32)
        Arr[:, 0], Arr[:, 1], Arr[:, 2], Arr[:, 3] = T, s, d, C
        att.data.foreach_set("color", Arr.ravel())
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    Ctx.col.objects.link(ob)
    ob.matrix_world = M if M is not None else Ctx.M
    if bevel:
        b = ob.modifiers.new("Bev", "BEVEL")
        b.width, b.segments, b.limit_method, b.angle_limit = bevel, 2, "ANGLE", math.radians(35)
    Ctx.objs.append(ob)
    return ob


# ---------------------------------------------------------------------------------------------------------- primitives
HEXF = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]


def bevel_hex(mb, c, b, tone, rnd, jit=0.0012):
    """A dressed stone: 8 corners (bottom 0..3 anticlockwise seen from above, top 4..7) with a chamfer b on every arris."""
    c = np.asarray(c, float)
    lim = 0.3 * min(np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[3] - c[0]), np.linalg.norm(c[4] - c[0]))
    b = min(b, lim)
    vid, V = {}, []
    for fi, f in enumerate(HEXF):
        for j, ci in enumerate(f):
            p, pr, nx = c[ci], c[f[j - 1]], c[f[(j + 1) % 4]]
            q = p + b * (unit(pr - p) + unit(nx - p)) + (np.array([rnd.uniform(-jit, jit) for _ in range(3)]) if jit else 0)
            vid[(fi, ci)] = len(V)
            V.append(q)
    F = [[vid[(fi, ci)] for ci in f] for fi, f in enumerate(HEXF)]
    edges = {}
    for fi, f in enumerate(HEXF):
        for j in range(4):
            a, bb = f[j], f[(j + 1) % 4]
            edges.setdefault(frozenset((a, bb)), []).append((fi, a, bb))
    for lst in edges.values():
        (f1, a1, b1), (f2, _, _) = lst
        F.append([vid[(f1, a1)], vid[(f1, b1)], vid[(f2, b1)], vid[(f2, a1)]])
    for ci in range(8):
        fs = [fi for fi, f in enumerate(HEXF) if ci in f]
        F.append([vid[(fi, ci)] for fi in fs])
    return mb.add(np.array(V), F, tone)


def box_corners(x0, x1, y0, y1, z0, z1):
    return np.array([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], float)


def block(mb, box, rnd, b=0.005, tone=None, jit=0.0012):
    bevel_hex(mb, box_corners(*box), b, tone if tone is not None else min(1.0, max(0.0, rnd.gauss(0.55, 0.13))), rnd, jit)


def extrude(mb, poly, o, U, V, W, w0, w1, tone=0.5, cav=0.0):
    poly = np.asarray(poly, float)
    k = len(poly)
    o, U, V, W = (np.asarray(t, float) for t in (o, U, V, W))
    p0 = o + poly[:, 0:1] * U + poly[:, 1:2] * V + w0 * W
    p1 = o + poly[:, 0:1] * U + poly[:, 1:2] * V + w1 * W
    F = [list(range(k)), list(range(2 * k - 1, k - 1, -1))] + [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)]
    mb.add(np.vstack([p0, p1]), F, tone, cav)


def lathe(mb, base, axis, prof, sides=24, tone=0.5, cav=0.0, rot=0.0):
    """Turned shape from [(radius, height)] bottom to top; r = 0 closes at the axis."""
    u, v, a = frame_uv(axis)
    base = np.asarray(base, float)
    th = rot + np.linspace(0, 2 * math.pi, sides, endpoint=False)
    V, idx, F = [], [], []
    for r, h in prof:
        if r < 1e-6:
            V.append(base + a * h)
            idx.append(("p", len(V) - 1))
        else:
            st = len(V)
            for t in th:
                V.append(base + a * h + r * (math.cos(t) * u + math.sin(t) * v))
            idx.append(("r", st))
    for i in range(len(prof) - 1):
        p, q = idx[i], idx[i + 1]
        for s in range(sides):
            s2 = (s + 1) % sides
            if p[0] == "r" and q[0] == "r":
                F.append([p[1] + s, p[1] + s2, q[1] + s2, q[1] + s])
            elif p[0] == "p" and q[0] == "r":
                F.append([p[1], q[1] + s2, q[1] + s])
            elif p[0] == "r" and q[0] == "p":
                F.append([p[1] + s, p[1] + s2, q[1]])
    return mb.add(np.array(V), F, tone, cav)


def lathe_loop(mb, base, axis, prof, sides=24, tone=0.5, cav=0.0, rot=0.0):
    """Like lathe, but the profile is a closed loop of (radius, height) points that does not touch the axis (rings, tubes, torus)."""
    u, v, a = frame_uv(axis)
    base = np.asarray(base, float)
    th = rot + np.linspace(0, 2 * math.pi, sides, endpoint=False)
    V, F = [], []
    for r, h in prof:
        for t in th:
            V.append(base + a * h + r * (math.cos(t) * u + math.sin(t) * v))
    n = len(prof)
    for i in range(n):
        j = (i + 1) % n
        for s in range(sides):
            s2 = (s + 1) % sides
            F.append([i * sides + s, i * sides + s2, j * sides + s2, j * sides + s])
    return mb.add(np.array(V), F, tone, cav)


def ring3(mb, c, axis, R, r, sides=8, n=20, tone=0.5):
    """A torus: ring of radius R (about axis through c) made of a round bar of radius r."""
    u, v, a = frame_uv(axis)
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    P = np.array([np.asarray(c, float) + R * (math.cos(t) * u + math.sin(t) * v) for t in th])
    N = np.array([math.cos(t) * u + math.sin(t) * v for t in th])
    prof = [(r * math.cos(q), r * math.sin(q)) for q in np.linspace(0, 2 * math.pi, sides, endpoint=False)]
    sweep(mb, P, N, a, prof, closed=True, tone=tone, chip=0.0)


def ellipsoid(mb, c, r, R=None, ns=16, nr=10, tone=0.5, cav=0.0):
    V = [(0.0, 0.0, -1.0)]
    for i in range(1, nr):
        th = math.pi * i / nr
        for s in range(ns):
            ph = 2 * math.pi * s / ns
            V.append((math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), -math.cos(th)))
    V.append((0.0, 0.0, 1.0))
    F = [[0, 1 + (s + 1) % ns, 1 + s] for s in range(ns)]
    for i in range(nr - 2):
        for s in range(ns):
            s2 = (s + 1) % ns
            F.append([1 + i * ns + s, 1 + i * ns + s2, 1 + (i + 1) * ns + s2, 1 + (i + 1) * ns + s])
    top = len(V) - 1
    F += [[top, 1 + (nr - 2) * ns + s, 1 + (nr - 2) * ns + (s + 1) % ns] for s in range(ns)]
    V = np.array(V) * np.asarray(r, float)
    if R is not None:
        V = V @ np.asarray(R, float).T
    return mb.add(V + np.asarray(c, float), F, tone, cav)


def rot_to(axis_from, axis_to):
    a, b = unit(axis_from), unit(axis_to)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag((1.0, -1.0, -1.0))
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def rivet(mb, p, n, r=0.006, sides=8):
    lathe(mb, np.asarray(p, float) - unit(n) * 0.0008, n, [(0, 0), (r, 0), (r * 0.98, r * 0.35), (r * 0.8, r * 0.75), (r * 0.4, r * 0.98), (0, r)], sides)


def poly_area(P):
    P = np.asarray(P, float)
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


# ---------------------------------------------------------------------------------------------------------- swept mouldings
def mitre(path, pn, inside=None, side=1.0, closed=False):
    """Offset vectors (scaled so that d metres of profile offset is d metres between mitred runs) for a path in the plane with normal pn."""
    P = np.asarray(path, float)
    T = (np.roll(P, -1, 0) - P) if closed else np.diff(P, axis=0)
    T = T / np.maximum(np.linalg.norm(T, axis=1), 1e-12)[:, None]
    S = np.cross(T, np.asarray(pn, float))
    S = side * S / np.maximum(np.linalg.norm(S, axis=1), 1e-12)[:, None]
    if closed:
        Sp = np.roll(S, 1, 0)
        N = (Sp + S) / np.maximum(1 + np.sum(Sp * S, axis=1), 0.2)[:, None]
    else:
        N = np.zeros_like(P)
        N[0], N[-1] = S[0], S[-1]
        N[1:-1] = (S[:-1] + S[1:]) / np.maximum(1 + np.sum(S[:-1] * S[1:], axis=1), 0.2)[:, None]
    if inside is not None and np.mean(np.sum(N * (P - np.asarray(inside, float)), axis=1)) < 0:
        N = -N
    return N


def prof_attr(prof):
    P = np.array(prof, float)
    n = len(P)
    sgn = 1.0 if poly_area(P) > 0 else -1.0
    wear, cav, nrm = np.zeros(n), np.zeros(n), np.zeros((n, 2))
    for k in range(n):
        a, b = P[k] - P[k - 1], P[(k + 1) % n] - P[k]
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        if la < 1e-9 or lb < 1e-9:
            continue
        a, b = a / la, b / lb
        turn = math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)
        nn = sgn * (np.array((a[1], -a[0])) + np.array((b[1], -b[0])))
        nrm[k] = nn / max(np.linalg.norm(nn), 1e-9)
        convex = turn * sgn > 0
        if abs(turn) > math.radians(18):
            if convex:
                wear[k] = 1.0
            else:
                cav[k] = 0.8
    return wear, cav, nrm


def sweep(mb, path, N, B, prof, closed=False, tone=0.5, chip=0.0012, seed=1):
    """Profile [(d, e)] (d along N, e along B), a closed polygon, carried along path with offset vectors N."""
    P = np.asarray(path, float)
    n, K = len(P), len(prof)
    N = np.asarray(N, float)
    B = np.broadcast_to(np.asarray(B, float), P.shape)
    d = np.array([q[0] for q in prof])
    e = np.array([q[1] for q in prof])
    wear, cav, pn = prof_attr(prof)
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))))
    c = chip * np.clip((fbm(s * 29.0 + seed * 7.1, np.full_like(s, seed * 1.7), np.full_like(s, 0.3)) - 0.42) / 0.2, 0, 3.0)
    dd = d[None, :] - wear[None, :] * c[:, None] * pn[None, :, 0]
    ee = e[None, :] - wear[None, :] * c[:, None] * pn[None, :, 1]
    V = P[:, None, :] + dd[..., None] * N[:, None, :] + ee[..., None] * B[:, None, :]
    rows = n if closed else n - 1
    F = []
    for i in range(rows):
        j = (i + 1) % n
        for k in range(K):
            k2 = (k + 1) % K
            F.append([i * K + k, j * K + k, j * K + k2, i * K + k2])
    if not closed:
        F.append(list(range(K)))
        F.append([(n - 1) * K + k for k in range(K)][::-1])
    mb.add(V.reshape(-1, 3), F, tone, np.tile(cav, n))


def circ_profile(circles, plate, width, step=0.003):
    ds = np.arange(0.0, width + 1e-9, step)
    e = np.full_like(ds, plate)
    for dc, ec, r in circles:
        m = np.abs(ds - dc) < r
        e[m] = np.maximum(e[m], ec + np.sqrt(np.maximum(r * r - (ds[m] - dc) ** 2, 0)))
    return [(0.0, 0.0)] + [(float(a), float(b)) for a, b in zip(ds, e)] + [(width, 0.0)]


def arc2(cx, cy, r, a0, a1, n):
    t = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)


# ---------------------------------------------------------------------------------------------------------- carving tools
def spline3(P, n):
    """n points evenly spaced along a smooth (Catmull-Rom) curve through the points P."""
    P = np.asarray(P, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    t = np.linspace(0, 1, 14, endpoint=False)[:, None]
    out = []
    for i in range(1, len(Q) - 2):
        a, b, c, d = Q[i - 1:i + 3]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    out = np.vstack(out + [P[-1:]])
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))))
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, out[:, k]) for k in range(out.shape[1])], 1)


def tangents(S):
    tg = np.gradient(S, axis=0)
    return tg / np.maximum(np.linalg.norm(tg, axis=1), 1e-12)[:, None]


def acanthus(mb, ctrl, width, thick, side=None, hint=(0, -1, 0), lobes=3, cup=0.0, notch=0.45, env=None, n=52, nv=33, back=None, tone=0.55, sweepback=0.35, tipknob=0.0, flutes=1.0):
    """One carved leaf: a solid shell along the control points ctrl, with a raised midrib between two grooves, `lobes` swelling lobes a side
    cut apart by deep eyes, and a hollowed back. width = half width. side: the constant cross direction of a leaf that curls in one plane
    (a capital's leaf); without it the leaf lies on a surface whose outward direction is hint. cup > 0 turns the edges forward, < 0 back."""
    S = spline3(ctrl, n)
    tg = tangents(S)
    if side is None:
        sd = np.cross(tg, np.broadcast_to(np.asarray(hint, float), S.shape))
        sd /= np.maximum(np.linalg.norm(sd, axis=1), 1e-12)[:, None]
    else:
        sd = np.broadcast_to(unit(side), S.shape).copy()
    nr = np.cross(sd, tg)
    nr /= np.maximum(np.linalg.norm(nr, axis=1), 1e-12)[:, None]
    if float(nr[n // 6] @ np.asarray(hint, float)) < 0:
        nr = -nr
    u, v = np.linspace(0, 1, n), np.linspace(-1, 1, nv)
    av = np.abs(v)
    e_u, e_w = env if env is not None else ((0, 0.12, 0.45, 0.72, 0.9, 1.0), (0.50, 0.55, 1.0, 0.88, 0.55, 0.10))
    wu = width * np.interp(u, e_u, e_w)
    ph = np.clip((u - 0.04) / 0.96, 0, 1)
    lb = np.abs(np.sin(math.pi * lobes * ph)) ** 0.55                      # 0 in the eye between two lobes, 1 on the lobe's axis
    lb[u > 1 - 0.5 / lobes] = 1.0
    ed = 1.0 - notch * (1 - lb)[:, None] * np.clip((av - 0.25) / 0.75, 0, 1)[None, :] ** 1.2
    ed = ed * (1 - 0.10 * flutes * (1 - np.abs(np.sin(3 * math.pi * lobes * ph)) ** 0.6)[:, None] * np.clip((av - 0.6) / 0.4, 0, 1)[None, :])
    lat = wu[:, None] * v[None, :] * ed
    fwd = sweepback * wu[:, None] * (av ** 1.6)[None, :] * (0.35 + 0.65 * lb[:, None]) * np.interp(u, (0, 0.6, 0.9), (1.0, 1.0, 0.25 if side is not None else 0.8))[:, None]
    body = (1 - av ** 5)[None, :] * 0.42
    lobe = lb[:, None] ** 1.3 * (smoothstep(0.12, 0.42, av) * (1 - smoothstep(0.78, 1.0, av)))[None, :] * 0.50
    vph = lobes * (np.clip((u[:, None] - 0.04) / 0.96, 0, 1) - 0.10 * av[None, :])                     # flutes that sweep from the midrib out into each lobe
    flute = (np.abs(np.sin(3 * math.pi * vph)) ** 0.7 - 0.6) * (smoothstep(0.20, 0.45, av) * (1 - 0.5 * smoothstep(0.85, 1.0, av)))[None, :] * 0.42 * flutes
    rib = (0.60 * np.exp(-(v / 0.075) ** 2) - 0.34 * np.exp(-((av - 0.19) / 0.07) ** 2))[None, :]
    eye = -0.62 * (1 - lb)[:, None] * np.exp(-((av - 0.52) / 0.2) ** 2)[None, :]
    fade = np.interp(u, (0, 0.06, 0.9, 1.0), (0.7, 1.0, 1.0, 0.8))[:, None]
    h = thick * fade * (body + lobe + rib + eye + flute) + cup * wu[:, None] * (av ** 2)[None, :]
    if tipknob:
        h = h + tipknob * np.exp(-((u - 0.93) / 0.06) ** 2)[:, None] * np.exp(-(v / 0.6) ** 2)[None, :]
    bk = (back if back is not None else thick * 0.75) * (1 - 0.75 * av ** 2)[None, :] * np.interp(u, (0, 0.5, 1.0), (1.0, 1.0, 0.6))[:, None]
    mid = S[:, None, :] + sd[:, None, :] * lat[..., None] + tg[:, None, :] * fwd[..., None]
    top = mid + nr[:, None, :] * h[..., None]
    turned = smoothstep(0.42, 0.62, u)[:, None] if side is not None else 0.0      # where the leaf curls over, its back is what shows: rib and lobe it too
    vein = -0.30 * np.exp(-((av - 0.50) / 0.045) ** 2)[None, :] - 0.22 * np.exp(-((av - 0.74) / 0.04) ** 2)[None, :]
    bk = bk + turned * thick * (0.95 * lobe + 1.05 * rib + 1.25 * eye + vein + 0.10)
    bot = mid + nr[:, None, :] * (cup * wu[:, None] * (av ** 2)[None, :] - np.maximum(bk, 0.0006))[..., None]
    V = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3)])
    nb = n * nv
    F = []
    for i in range(n - 1):
        for j in range(nv - 1):
            a, b, c, d = i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1
            F.append([a, b, c, d])
            F.append([d + nb, c + nb, b + nb, a + nb])
        for j in (0, nv - 1):
            a, b = i * nv + j, (i + 1) * nv + j
            F.append([a, a + nb, b + nb, b])
    for i in (0, n - 1):
        for j in range(nv - 1):
            a, b = i * nv + j, i * nv + j + 1
            F.append([a, b, b + nb, a + nb])
    mb.add(V, F, tone, 0.0)


def tube(mb, pts, rad, sides=12, tone=0.5, sec=None, twist=0.0, up=None, squash=1.0):
    """A closed tapering bar along pts (n, 3): round, or with the section sec [(a, b)] scaled by rad; twist = whole turns along its length."""
    P = np.asarray(pts, float)
    n = len(P)
    r = np.broadcast_to(np.asarray(rad, float), (n,))
    tg = tangents(P)
    q = np.asarray(up, float) if up is not None else frame_uv(tg[0])[0]
    if sec is None:
        a = np.linspace(0, 2 * math.pi, sides, endpoint=False)
        sec = np.stack([np.cos(a), np.sin(a) * squash], 1)
    sec = np.asarray(sec, float)
    k = len(sec)
    V = []
    for i in range(n):
        q = q - tg[i] * float(q @ tg[i])
        q = unit(q)
        w = np.cross(tg[i], q)
        an = 2 * math.pi * twist * i / max(n - 1, 1)
        c, s = math.cos(an), math.sin(an)
        V.append(P[i] + r[i] * ((sec[:, 0:1] * c - sec[:, 1:2] * s) * q + (sec[:, 0:1] * s + sec[:, 1:2] * c) * w))
    F = [[i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j] for i in range(n - 1) for j in range(k)]
    F += [list(range(k))[::-1], [(n - 1) * k + j for j in range(k)]]
    mb.add(np.concatenate(V), F, tone, 0.0)


SQ = [(-1, -0.78), (-0.78, -1), (0.78, -1), (1, -0.78), (1, 0.78), (0.78, 1), (-0.78, 1), (-1, 0.78)]          # a forged square bar with eased arrises


def relief(mb, H, us, vs, Pt, floor_e, tone=0.5):
    """Closed slab whose face is the height map H[i, j] over us x vs, on the surface Pt(u, v, e)."""
    nu, nv = len(us), len(vs)
    U, Vv = np.meshgrid(us, vs, indexing="ij")
    top = Pt(U.ravel(), Vv.ravel(), np.maximum(H, floor_e + 0.001).ravel())
    bot = Pt(U.ravel(), Vv.ravel(), np.full(nu * nv, floor_e))
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
    a = (i * nv + j).ravel()
    q = np.stack([a, a + nv, a + nv + 1, a + 1], 1)
    nb = nu * nv
    F = q.tolist() + (q[:, ::-1] + nb).tolist()
    for jj in (0, nv - 1):
        for ii in range(nu - 1):
            F.append([ii * nv + jj, (ii + 1) * nv + jj, (ii + 1) * nv + jj + nb, ii * nv + jj + nb])
    for ii in (0, nu - 1):
        for jj in range(nv - 1):
            F.append([ii * nv + jj, ii * nv + jj + 1, ii * nv + jj + 1 + nb, ii * nv + jj + nb])
    mb.add(np.vstack([top, bot]), F, tone, 0.0)


def surface_net(f, org, h):
    """Quad mesh of the zero surface of the sampled distance field f[i, j, k] (negative inside); org = first sample, h = spacing."""
    f = np.asarray(f, np.float32)
    ins = f < 0
    n = np.array(f.shape) - 1
    acc = np.zeros((*n, 3), np.float32)
    cnt = np.zeros(n, np.float32)
    cr = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)]

    def cn(a, c):
        return a[c[0]:c[0] + n[0], c[1]:c[1] + n[1], c[2]:c[2] + n[2]]
    for a in range(8):
        for ax in range(3):
            if cr[a][ax] == 0:
                b = list(cr[a])
                b[ax] = 1
                fa, fb = cn(f, cr[a]), cn(f, b)
                m = cn(ins, cr[a]) != cn(ins, b)
                t = np.where(m, fa / np.where(m, fa - fb, 1), 0)
                for k in range(3):
                    acc[..., k] += np.where(m, cr[a][k] + (t if k == ax else 0), 0)
                cnt += m
    on = cnt > 0
    idx = np.full(n, -1, np.int64)
    idx[on] = np.arange(int(on.sum()))
    V = (np.argwhere(on) + acc[on] / cnt[on][:, None]) * h + np.asarray(org, float)
    Q = []
    for ax in range(3):
        o1, o2 = (ax + 1) % 3, (ax + 2) % 3
        sl = [slice(None)] * 3
        sl[ax] = slice(0, n[ax])
        sr = list(sl)
        sr[ax] = slice(1, n[ax] + 1)
        a, b = ins[tuple(sl)], ins[tuple(sr)]
        m = a != b
        for d in (o1, o2):
            e0 = [slice(None)] * 3
            e0[d] = 0
            m[tuple(e0)] = False
            e0[d] = -1
            m[tuple(e0)] = False
        p = np.argwhere(m)
        if not len(p):
            continue
        d1, d2 = np.zeros(3, int), np.zeros(3, int)
        d1[o1], d2[o2] = 1, 1
        q = np.stack([idx[tuple((p - d1 - d2).T)], idx[tuple((p - d2).T)], idx[tuple(p.T)], idx[tuple((p - d1).T)]], 1)
        fl = ~a[m]
        q[fl] = q[fl][:, ::-1]
        Q.append(q)
    return V, np.concatenate(Q)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def sd_ell(P, c, r, R=None):
    Q = P - np.asarray(c, np.float32)
    if R is not None:
        Q = Q @ np.asarray(R, np.float32)
    r = np.asarray(r, np.float32)
    k0 = np.linalg.norm(Q / r, axis=-1)
    k1 = np.linalg.norm(Q / (r * r), axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def sd_cap(P, a, b, ra, rb=None):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    rb = ra if rb is None else rb
    t = np.clip(((P - a) @ (b - a)) / max(float((b - a) @ (b - a)), 1e-12), 0, 1)
    return np.linalg.norm(P - a - t[..., None] * (b - a), axis=-1) - (ra + (rb - ra) * t)


def lap(V, E, it, lam=0.5):
    """Laplacian smoothing of a dense mesh (edges E) in numpy."""
    n = len(V)
    i = np.concatenate([E[:, 0], E[:, 1]])
    j = np.concatenate([E[:, 1], E[:, 0]])
    dg = np.maximum(np.bincount(i, minlength=n), 1)
    V = V.copy()
    for _ in range(it):
        for k in range(3):
            V[:, k] += lam * (np.bincount(i, V[j, k], n) / dg - V[:, k])
    return V


def mesh_np(me):
    n = len(me.vertices)
    V = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", V)
    N = np.empty(n * 3, np.float32)
    me.vertex_normals.foreach_get("vector", N)
    E = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", E)
    return V.reshape(-1, 3).astype(float), N.reshape(-1, 3).astype(float), E.reshape(-1, 2)


def carve_finish(me, h, tone=0.55, soot=1.0, weather=0.0004, smooth=1, gilt=None, dark=None, ham=0.0, seed=3.0, stone=True, heat=0.0):
    """Weathers a dense carved mesh and writes what the carved materials read: h2m (tone, soot, damp, hollow) and carve (rubbed high spot,
    hollow, deep hollow, gilding). h = the edge length of the mesh. gilt / dark: functions of the points giving 0..1."""
    V, N, E = mesh_np(me)
    if smooth:
        V = lap(V, E, smooth)
    if weather:
        V += N * (weather * 2.4 * (fbm(V[:, 0] * 60 + seed, V[:, 1] * 60, V[:, 2] * 60 + 7, 3) - 0.5))[:, None]
    if ham:                                                             # hammer marks: shallow overlapping flats
        V += N * (ham * 2.0 * (fbm(V[:, 0] * 130 + seed, V[:, 1] * 130, V[:, 2] * 130, 1) - 0.5))[:, None]
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.update()
    V, N, E = mesh_np(me)
    b = lap(V, E, 40)
    c = lap(b, E, 110)
    br, dp = ((V - b) * N).sum(1) / h, ((V - c) * N).sum(1) / h
    wear = np.clip((br - 0.10) / 0.75, 0, 1)
    cav = np.clip((-br - 0.08) / 0.65, 0, 1)
    deep = np.clip((-dp - 0.5) / 2.6, 0, 1)
    so, da = stone_stain(V) if stone else (np.zeros(len(V)), np.zeros(len(V)))
    dk = np.clip(dark(V), 0, 1) if dark is not None else 0.0
    A1 = np.stack([np.full(len(V), tone) if stone else np.full(len(V), heat), np.clip(so * soot * (1 - 0.55 * wear) + dk, 0, 1), da, np.clip(cav * 0.8 + dk, 0, 1)], 1)
    A2 = np.stack([wear * (1 - dk), cav, np.clip(deep + dk, 0, 1), np.clip(gilt(V), 0, 1) if gilt is not None else np.zeros(len(V))], 1)
    for nm, A_ in (("h2m", A1), ("carve", A2)):
        if nm in me.color_attributes:
            me.color_attributes.remove(me.color_attributes[nm])
        at = me.color_attributes.new(nm, "FLOAT_COLOR", "POINT")
        at.data.foreach_set("color", A_.astype(np.float32).ravel())
    me.shade_smooth()


def thin(me, ratio):
    """Collapses the flat parts of a dense carving (paint and shape of the detail stay): fewer faces for the same look."""
    if ratio >= 1:
        return me
    ob = bpy.data.objects.new("tmp_thin", me)
    Ctx.col.objects.link(ob)
    md = ob.modifiers.new("d", "DECIMATE")
    md.ratio = ratio
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    out = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    out.shade_smooth()
    return out


def place_mesh(name, me, mat):
    me.name = PRE + name
    me.materials.clear()
    me.materials.append(mat)
    ob = bpy.data.objects.new(PRE + name, me)
    Ctx.col.objects.link(ob)
    ob.matrix_world = Ctx.M
    Ctx.objs.append(ob)
    return ob


def sculpt(mb, suffix, mat, vox, clamp=None, drop=None, keep=0.42, **kw):
    """Fuses every shell in the collector into one skin (voxel size vox), as if carved from one stone, then weathers it. clamp(V) edits the
    points before fusing; drop(P) marks points buried in other work, whose faces are thrown away."""
    V = np.concatenate(mb.V)
    if clamp is not None:
        V = clamp(V.copy())
    me = bpy.data.meshes.new("tmp_" + suffix)
    me.from_pydata(V.tolist(), [], mb.F)
    me.validate(verbose=False)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("tmp_" + suffix, me)
    Ctx.col.objects.link(ob)
    md = ob.modifiers.new("r", "REMESH")
    md.mode, md.voxel_size, md.adaptivity = "VOXEL", vox, 0.0
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    out = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    carve_finish(out, vox, **kw)
    if drop is not None:
        P = mesh_np(out)[0]
        bad = np.asarray(drop(P), bool)
        bm = bmesh.new()
        bm.from_mesh(out)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(bad)[0]], context="VERTS")
        bm.to_mesh(out)
        bm.free()
    n0 = len(out.polygons) * 2
    out = thin(out, keep)
    say(f"FURNACE carved {suffix}: {n0:,} triangles at {vox * 1000:.1f} mm, thinned to {len(out.polygons):,}")
    return place_mesh(suffix, out, mat)


def shell_mesh(suffix, V, F, mat, h, **kw):
    """A ready dense mesh (from surface_net) weathered and placed."""
    me = bpy.data.meshes.new("tmp_" + suffix)
    me.from_pydata(np.asarray(V).tolist(), [], np.asarray(F).tolist())
    me.update()
    carve_finish(me, h, **kw)
    return place_mesh(suffix, thin(me, 0.5), mat)


def poly_dist(U, V, pts, w0, w1):
    """Distance to a polyline divided by its width there (tapering w0 -> w1): below 1 is inside the stroke."""
    P = np.asarray(pts, float)
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))))
    best = np.full(U.shape, 1e9)
    for k in range(len(P) - 1):
        a, b = P[k], P[k + 1]
        d = b - a
        t = np.clip(((U - a[0]) * d[0] + (V - a[1]) * d[1]) / max(float(d @ d), 1e-12), 0, 1)
        w = w0 + (w1 - w0) * (s[k] + t * (s[k + 1] - s[k])) / s[-1]
        best = np.minimum(best, np.hypot(U - a[0] - t * d[0], V - a[1] - t * d[1]) / w)
    return best


def jag(pts, rnd, amp=0.16, it=3):
    """Breaks a polyline into the small kinks of a crack or a lightning stroke."""
    P = [np.asarray(p, float) for p in pts]
    for _ in range(it):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            d = b - a
            m = a + d * rnd.uniform(0.35, 0.65) + np.array((-d[1], d[0])) * rnd.uniform(-amp, amp)
            Q += [m, b]
        P = Q
    return np.array(P)


# ---------------------------------------------------------------------------------------------------------- the four-centred arch
_ARCH = {}


def arch_params():
    if not _ARCH:
        prev = None
        for w in np.linspace(0.0, 3.0, 12001):
            d = (HR * (2 * w + HR) - (A - R1) ** 2 - 2 * R2 * R1 + R1 ** 2) / (2 * (A - R1))
            g = d * d + (HR + w) ** 2 - R2 ** 2
            if prev is not None and (g > 0) != (prev[1] > 0):
                w0 = prev[0] + prev[1] / (prev[1] - g) * (w - prev[0])
                d0 = (HR * (2 * w0 + HR) - (A - R1) ** 2 - 2 * R2 * R1 + R1 ** 2) / (2 * (A - R1))
                break
            prev = (w, g)
        else:
            raise RuntimeError("arch has no solution")
        Cl, Hr = np.array((-d0, ZS - w0)), np.array((A - R1, ZS))
        u = unit(Hr - Cl)
        _ARCH.update(Cl=Cl, Hr=Hr, tt=math.atan2(u[1], u[0]), ta=math.atan2(ZS + HR - Cl[1], 0.0 - Cl[0]), d=d0, w=w0)
        say(f"FURNACE arch: crown centre d={d0:.3f} w={w0:.3f}, pointed={d0 > 0}")
    return _ARCH


def arch_curve(D, step=0.008):
    """(x, z) of the arch edge offset D outward, left spring to right spring."""
    P = arch_params()
    n1 = max(4, int((R2 + D) * (P["ta"] - P["tt"]) / step))
    th = np.linspace(P["ta"], P["tt"], n1)
    big = np.stack([P["Cl"][0] + (R2 + D) * np.cos(th), P["Cl"][1] + (R2 + D) * np.sin(th)], 1)
    n2 = max(4, int((R1 + D) * P["tt"] / step))
    th2 = np.linspace(P["tt"], 0.0, n2)
    hau = np.stack([P["Hr"][0] + (R1 + D) * np.cos(th2), P["Hr"][1] + (R1 + D) * np.sin(th2)], 1)
    right = np.vstack([big, hau[1:]])
    left = right[::-1].copy()
    left[:, 0] *= -1
    return np.vstack([left[:-1], right])


def arch_z(D, x):
    c = arch_curve(D)
    return float(np.interp(x, c[:, 0], c[:, 1]))


# ---------------------------------------------------------------------------------------------------------- materials
def mat_noise(name, a, b, metal=0.0, rough=0.6, scale=30.0, bump=0.12, bump_dist=0.002, rough2=None):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bs = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = scale, 7.0
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    rp = nt.nodes.new("ShaderNodeValToRGB")
    rp.color_ramp.elements[0].color, rp.color_ramp.elements[1].color = (*a, 1), (*b, 1)
    nt.links.new(n.outputs["Fac"], rp.inputs["Fac"])
    nt.links.new(rp.outputs["Color"], bs.inputs["Base Color"])
    bs.inputs["Metallic"].default_value = metal
    bs.inputs["Roughness"].default_value = rough
    if rough2 is not None:
        rr = nt.nodes.new("ShaderNodeMapRange")
        rr.inputs["To Min"].default_value, rr.inputs["To Max"].default_value = rough, rough2
        nt.links.new(n.outputs["Fac"], rr.inputs["Value"])
        nt.links.new(rr.outputs["Result"], bs.inputs["Roughness"])
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = bump, bump_dist
    nt.links.new(n.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bs.inputs["Normal"])
    return m


def _gx(name):
    """A fresh node-graph helper (hall2 masonry's) for a furnace material, or None with the material if it exists already."""
    from setkit import core
    M = core.src("masonry")
    if M._existing(name):
        return None, M._existing(name)
    return M._G(name), None


def _attr(g, name):
    at = g.nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = name
    sp = g.nt.nodes.new("ShaderNodeSeparateColor")
    g.nt.links.new(at.outputs[0], sp.inputs[0])
    return sp.outputs[0], sp.outputs[1], sp.outputs[2], at.outputs[3]


def _map(g, scale, rot=(0, 0, 0)):
    v = g.pos
    for key, val in (("Rotation", rot), ("Scale", scale)):                      # turn first, then stretch: otherwise every stroke would stay upright
        mp = g.nt.nodes.new("ShaderNodeMapping")
        mp.inputs[key].default_value = val
        g.nt.links.new(v, mp.inputs["Vector"])
        v = mp.outputs[0]
    return v


def _edge(g, radius):
    """(0..1 on an arris, the rounded normal) from a bevel node: soft worn edges on plain-cut work."""
    bv = g.nt.nodes.new("ShaderNodeBevel")
    bv.samples = 4
    bv.inputs["Radius"].default_value = radius
    ge = g.nt.nodes.new("ShaderNodeNewGeometry")
    dt = g.nt.nodes.new("ShaderNodeVectorMath")
    dt.operation = "DOT_PRODUCT"
    g.nt.links.new(bv.outputs[0], dt.inputs[0])
    g.nt.links.new(ge.outputs["Normal"], dt.inputs[1])
    return g.math("MULTIPLY", g.math("SUBTRACT", 1.0, dt.outputs["Value"]), 5.0, clamp=True), bv.outputs[0]


def _hollow(g, dist):
    ao = g.nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = dist
    return g.math("SUBTRACT", 1.0, ao.outputs["AO"], clamp=True)


def _bumps(g, layers, normal=None):
    """Chained bump nodes: [(height socket, strength, distance)]."""
    for h, s, d in layers:
        b = g.nt.nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = s, d
        g.nt.links.new(h, b.inputs["Height"])
        if normal is not None:
            g.nt.links.new(normal, b.inputs["Normal"])
        normal = b.outputs["Normal"]
    g.nt.links.new(normal, g.bsdf.inputs["Normal"])


def mat_carved(kind="carved", normal_png=None):
    """Dressed freestone with a fine rubbed finish: faint drag lines of the chisel, darker soot in the hollows, paler rubbed high spots.
    "carved" reads the hollows and high spots of sculpted meshes (attribute carve); "dressed" finds the arrises of plain-cut work itself."""
    g, old = _gx(MP + kind)
    if g is None:
        return old
    carved = kind != "dressed"
    big, med, fine, grit = g.noise(1.7, 4.0, 0.55), g.noise(9.0, 5.0, 0.6), g.noise(120.0, 4.0, 0.65), g.noise(620.0, 2.0, 0.6)
    tone = g.math("ADD", g.math("ADD", g.math("MULTIPLY", g.R, 0.35), g.math("MULTIPLY", med, 0.45)), g.math("MULTIPLY", big, 0.22))
    col = g.ramp(tone, [(0.28, (0.050, 0.045, 0.038)), (0.52, (0.084, 0.076, 0.063)), (0.80, (0.128, 0.115, 0.094))])
    col = g.mix(g.ramp(big, [(0.50, (0, 0, 0)), (0.74, (0.45, 0.45, 0.45))]), col, (0.092, 0.066, 0.041))                    # iron in the stone
    col = g.mix(1.0, col, g.ramp(fine, [(0.32, (0.72, 0.71, 0.70)), (0.68, (1.18, 1.17, 1.15))]), "MULTIPLY")
    if carved:
        wear, cav, deep, gilt = _attr(g, "carve")
        deep = g.math("MULTIPLY", deep, 1.35, clamp=True)
        nrm = None
    else:
        wear, nrm = _edge(g, 0.0035)
        occ = _hollow(g, 0.035)
        cav = g.ramp(occ, [(0.42, (0, 0, 0)), (0.85, (1, 1, 1))])
        wear = g.math("MULTIPLY", wear, g.math("SUBTRACT", 1.0, g.math("MULTIPLY", occ, 1.3), clamp=True), clamp=True)
        deep, gilt = cav, None
    brk = g.ramp(g.noise(38.0, 4.0, 0.65), [(0.36, (0.15, 0.15, 0.15)), (0.60, (1, 1, 1))])                                   # wear comes and goes
    soot = g.math("MULTIPLY", g.math("MULTIPLY", g.G, g.math("ADD", g.math("MULTIPLY", med, 0.75), 0.62)), 0.93, clamp=True)
    col = g.mix(soot, col, (0.0090, 0.0078, 0.0066))
    grime = g.math("ADD", g.math("MULTIPLY", cav, 0.62), g.math("MULTIPLY", deep, 0.80), clamp=True)
    col = g.mix(g.math("MULTIPLY", grime, g.math("ADD", g.math("MULTIPLY", med, 0.8), 0.45), clamp=True), col, (0.0100, 0.0082, 0.0064))
    hi = g.math("MULTIPLY", g.math("MULTIPLY", wear, brk), g.math("SUBTRACT", 0.72, g.math("MULTIPLY", soot, 0.45)), clamp=True)
    col = g.mix(hi, col, (0.250, 0.224, 0.182))
    damp = g.math("MULTIPLY", g.B, g.math("ADD", g.math("MULTIPLY", big, 1.2), 0.2), clamp=True)
    col = g.mix(damp, col, g.mix(1.0, col, (0.36, 0.42, 0.32), "MULTIPLY"))
    rough = g.math("SUBTRACT", g.math("SUBTRACT", 0.88, g.math("MULTIPLY", hi, 0.22)), g.math("MULTIPLY", damp, 0.2))
    if gilt is not None:                                                                                                      # a little worn leaf over ochre size
        leaf = g.math("MULTIPLY", gilt, g.ramp(g.math("ADD", g.math("MULTIPLY", g.noise(75.0, 5.0, 0.7), 0.8), g.math("MULTIPLY", wear, 0.10)), [(0.455, (0, 0, 0)), (0.520, (1, 1, 1))]))
        leaf = g.math("MULTIPLY", leaf, g.math("SUBTRACT", 1.0, g.math("MULTIPLY", cav, 0.9), clamp=True), clamp=True)
        col = g.mix(g.math("MULTIPLY", gilt, 0.75), col, (0.088, 0.050, 0.022))
        col = g.mix(leaf, col, g.mix(fine, (0.27, 0.160, 0.048), (0.50, 0.325, 0.110)))
        g.put(g.bsdf.inputs["Metallic"], g.math("MULTIPLY", leaf, 0.85))
        rough = g.math("SUBTRACT", rough, g.math("MULTIPLY", leaf, 0.40))
    g.put(g.bsdf.inputs["Base Color"], col)
    g.put(g.bsdf.inputs["Roughness"], rough)
    # tooling: two sets of shallow drag lines, strongest on flat faces, broken up, plus a fine grain and a few pits
    t1 = g.noise(1.0, 2.0, 0.5, _map(g, (300.0, 120.0, 34.0), (0.35, 0.78, 0.0)))
    t2 = g.noise(1.0, 2.0, 0.5, _map(g, (250.0, 110.0, 28.0), (-0.30, -0.62, 0.35)))
    pick = g.ramp(g.noise(6.5, 3.0, 0.5), [(0.44, (0, 0, 0)), (0.56, (1, 1, 1))])
    tool = g.math("ADD", g.math("MULTIPLY", t1, pick), g.math("MULTIPLY", t2, g.math("SUBTRACT", 1.0, pick)))
    pits = g.ramp(g.noise(170.0, 2.0, 0.5), [(0.24, (0, 0, 0)), (0.33, (1, 1, 1))])
    if normal_png is not None:
        import os
        import tempfile
        fn = os.path.join(tempfile.gettempdir(), f"lab2_furnace_head_{os.getpid()}.png")
        open(fn, "wb").write(normal_png)
        im = bpy.data.images.load(fn)
        im.name = "lab2_furnace_head_normal"
        im.colorspace_settings.name = "Non-Color"
        im.pack()
        tx = g.nt.nodes.new("ShaderNodeTexImage")
        tx.image = im
        nm = g.nt.nodes.new("ShaderNodeNormalMap")
        nm.uv_map = "UVMap"
        nm.inputs["Strength"].default_value = 1.35
        g.nt.links.new(tx.outputs["Color"], nm.inputs["Color"])
        nrm = nm.outputs["Normal"]
    _bumps(g, [(med, 0.40, 0.0030), (tool, 0.62 if carved else 0.70, 0.0016), (g.math("ADD", g.math("MULTIPLY", fine, 0.8), g.math("MULTIPLY", grit, 0.45)), 0.70 if carved else 0.62, 0.0014 if carved else 0.0013), (pits, 0.60 if carved else 0.40, 0.0016)], nrm)
    return g.m


def mat_black_iron(kind="castiron"):
    """Blackened iron, dull: dark scale and old soot, rust creeping in from the edges and hollows. Attribute h2m R = how much the fire has
    had of it: heat-blued and brown patches, pale ash lying on the ledges."""
    g, old = _gx(MP + kind)
    if g is None:
        return old
    dense_ = kind == "castiron_carved"
    big, med, fine = g.noise(3.4, 4.0, 0.6), g.noise(24.0, 5.0, 0.65), g.noise(190.0, 3.0, 0.65)
    if dense_:
        wear, cav, deep, _ = _attr(g, "carve")
        nrm = None
    else:
        wear, nrm = _edge(g, 0.0022)
        cav = g.math("MULTIPLY", wear, 0.0)
    col = g.mix(med, (0.0048, 0.0049, 0.0052), (0.0185, 0.0182, 0.0185))
    heat = g.R
    tint = g.ramp(g.math("ADD", g.math("MULTIPLY", big, 0.75), g.math("MULTIPLY", med, 0.25)), [(0.30, (0.020, 0.013, 0.009)), (0.43, (0.018, 0.011, 0.017)), (0.52, (0.012, 0.019, 0.042)), (0.62, (0.013, 0.018, 0.027)), (0.75, (0.032, 0.029, 0.026))])
    col = g.mix(g.math("MULTIPLY", heat, 0.85, clamp=True), col, tint)
    rust = g.math("ADD", g.math("MULTIPLY", cav if dense_ else g.math("MAXIMUM", wear, g.math("MULTIPLY", cav, 0.8)), 0.16 if dense_ else 0.42), g.math("ADD", g.math("MULTIPLY", big, 0.42), g.math("MULTIPLY", med, 0.42)))
    rust = g.ramp(rust, [(0.63, (0, 0, 0)), (0.77, (1, 1, 1))])
    col = g.mix(g.math("MULTIPLY", rust, 0.85), col, g.mix(fine, (0.022, 0.0092, 0.0046), (0.066, 0.027, 0.0118)))
    if dense_:
        col = g.mix(g.math("MULTIPLY", wear, 0.55), g.mix(g.math("MULTIPLY", deep, 0.7), col, (0.004, 0.004, 0.004)), (0.060, 0.057, 0.055))          # the high parts of the casting brushed bare, the hollows sooty
    ge = g.nt.nodes.new("ShaderNodeNewGeometry")
    sz = g.nt.nodes.new("ShaderNodeSeparateXYZ")
    g.nt.links.new(ge.outputs["Normal"], sz.inputs[0])
    ash = g.math("MULTIPLY", g.ramp(g.math("ADD", sz.outputs[2], g.math("MULTIPLY", g.math("SUBTRACT", med, 0.5), 0.9)), [(0.18, (0, 0, 0)), (0.75, (1, 1, 1))]), heat, clamp=True)
    veil = g.math("MULTIPLY", g.math("MULTIPLY", g.ramp(g.noise(1.0, 5.0, 0.65, _map(g, (11.0, 11.0, 8.0))), [(0.52, (0, 0, 0)), (0.70, (1, 1, 1))]), heat), 0.13)
    dust = g.math("MAXIMUM", g.math("MULTIPLY", ash, 0.85), veil)
    col = g.mix(dust, col, (0.036, 0.035, 0.034))
    flake = g.ramp(g.math("ADD", g.math("MULTIPLY", big, 0.55), g.math("MULTIPLY", med, 0.45)), [(0.44, (0.30, 0.30, 0.32)), (0.53, (0.62, 0.61, 0.62)), (0.64, (0.42, 0.42, 0.45))])          # scale that has lifted in patches
    col = g.mix(1.0, col, flake, "MULTIPLY")

    g.put(g.bsdf.inputs["Base Color"], col)
    keep = g.math("SUBTRACT", 1.0, g.math("MAXIMUM", g.math("MULTIPLY", rust, 0.95), dust), clamp=True)
    cool = g.math("SUBTRACT", 1.0, g.math("MULTIPLY", heat, 0.0 if dense_ else 1.35), clamp=True)                 # burnt scale has no sheen: seen edgewise by firelight it would shine like brass
    g.put(g.bsdf.inputs["Metallic"], g.math("MULTIPLY", g.math("MULTIPLY", keep, 0.60), cool))
    g.put(g.bsdf.inputs["Roughness"], g.math("SUBTRACT", 0.94, g.math("MULTIPLY", g.math("MULTIPLY", keep, g.math("ADD", cool, 0.25)), g.math("ADD", g.math("MULTIPLY", med, 0.50), g.math("MULTIPLY", wear, 0.20)))))
    g.put(g.bsdf.inputs["Specular IOR Level"], g.math("ADD", 0.05, g.math("MULTIPLY", cool, 0.28)))
    _bumps(g, [(med, 0.35, 0.0030), (g.math("ADD", fine, g.math("MULTIPLY", rust, 0.8)), 0.65, 0.0011)], nrm)
    return g.m


def mat_flue():
    """Sheet iron gone dull and dark: soot and brown scale, only a breath of blueing in one band above the hood."""
    g, old = _gx(MP + "flue")
    if g is None:
        return old
    sp = g.nt.nodes.new("ShaderNodeSeparateXYZ")
    g.nt.links.new(g.pos, sp.inputs[0])
    big, med, fine = g.noise(4.0, 5.0, 0.62), g.noise(21.0, 5.0, 0.62), g.noise(150.0, 3.0, 0.6)
    streak = g.noise(1.0, 4.0, 0.6, _map(g, (26.0, 26.0, 1.6)))
    col = g.mix(g.math("ADD", g.math("MULTIPLY", med, 0.5), g.math("MULTIPLY", streak, 0.5)), (0.0105, 0.0100, 0.0098), (0.040, 0.0375, 0.0350))
    hz = g.math("ADD", sp.outputs[2], g.math("MULTIPLY", g.math("SUBTRACT", big, 0.5), 0.55))
    band = g.ramp(g.math("MULTIPLY", g.math("SUBTRACT", hz, 3.35), 1.0), [(0.05, (0.0, 0.0, 0.0)), (0.22, (1, 1, 1)), (0.36, (0.75, 0.75, 0.75)), (0.62, (0, 0, 0))])
    hue = g.ramp(g.math("SUBTRACT", hz, 3.35), [(0.08, (0.044, 0.030, 0.019)), (0.24, (0.032, 0.021, 0.024)), (0.36, (0.019, 0.024, 0.036)), (0.60, (0.020, 0.022, 0.025))])
    col = g.mix(g.math("MULTIPLY", band, 0.62), col, hue)
    wear, nrm = _edge(g, 0.0020)
    cav = wear
    rust = g.math("ADD", g.math("MULTIPLY", g.math("MAXIMUM", wear, cav), 0.30), g.math("ADD", g.math("MULTIPLY", big, 0.40), g.math("MULTIPLY", streak, 0.46)))
    rust = g.ramp(rust, [(0.57, (0, 0, 0)), (0.73, (1, 1, 1))])
    col = g.mix(g.math("MULTIPLY", rust, 0.80), col, g.mix(fine, (0.034, 0.0150, 0.0075), (0.088, 0.040, 0.0180)))
    g.put(g.bsdf.inputs["Base Color"], col)
    keep = g.math("SUBTRACT", 1.0, rust, clamp=True)
    g.put(g.bsdf.inputs["Metallic"], g.math("MULTIPLY", keep, 0.50))
    g.put(g.bsdf.inputs["Roughness"], g.math("SUBTRACT", 0.84, g.math("MULTIPLY", keep, g.math("MULTIPLY", med, 0.34))))
    _bumps(g, [(big, 0.22, 0.010), (g.math("ADD", fine, g.math("MULTIPLY", rust, 0.7)), 0.45, 0.0009)], nrm)
    return g.m


def mat_crucible():
    """Fired clay that has been in the furnace many times: buff to grey, black flashing, glassy brown runs (attribute h2m: R glaze, G scorch)."""
    g, old = _gx(MP + "crucible")
    if g is None:
        return old
    med, fine = g.noise(34.0, 5.0, 0.62), g.noise(330.0, 3.0, 0.65)
    col = g.ramp(med, [(0.32, (0.060, 0.046, 0.034)), (0.50, (0.135, 0.105, 0.076)), (0.70, (0.205, 0.168, 0.125))])
    sc = g.ramp(g.math("ADD", g.math("MULTIPLY", g.G, 0.75), g.math("MULTIPLY", med, 0.5)), [(0.42, (0, 0, 0)), (0.85, (1, 1, 1))])
    col = g.mix(g.math("MULTIPLY", sc, 0.92), col, (0.013, 0.011, 0.010))
    gz = g.ramp(g.math("ADD", g.R, g.math("MULTIPLY", g.math("SUBTRACT", med, 0.5), 0.8)), [(0.45, (0, 0, 0)), (0.60, (1, 1, 1))])
    col = g.mix(gz, col, g.mix(med, (0.016, 0.010, 0.007), (0.070, 0.033, 0.013)))
    g.put(g.bsdf.inputs["Base Color"], col)
    g.put(g.bsdf.inputs["Roughness"], g.math("SUBTRACT", 0.92, g.math("MULTIPLY", gz, 0.66)))
    _bumps(g, [(med, 0.25, 0.002), (fine, 0.45, 0.0007)])
    return g.m


def mat_bone():
    """Old dry bone: ivory to brown, grey dust on top, stain in the hollows and along the sutures (attribute carve)."""
    g, old = _gx(MP + "bone")
    if g is None:
        return old
    wear, cav, deep, _ = _attr(g, "carve")
    big, med, fine = g.noise(16.0, 4.0, 0.6), g.noise(62.0, 5.0, 0.62), g.noise(420.0, 3.0, 0.65)
    col = g.ramp(g.math("ADD", g.math("MULTIPLY", big, 0.6), g.math("MULTIPLY", med, 0.4)), [(0.34, (0.060, 0.038, 0.019)), (0.48, (0.165, 0.118, 0.066)), (0.68, (0.275, 0.215, 0.137))])
    col = g.mix(g.math("ADD", g.math("MULTIPLY", cav, 0.55), g.math("MULTIPLY", deep, 0.75), clamp=True), col, (0.026, 0.0155, 0.0080))
    col = g.mix(g.math("MULTIPLY", wear, 0.40), col, (0.36, 0.295, 0.200))
    col = g.mix(g.G, col, (0.008, 0.006, 0.005))
    g.put(g.bsdf.inputs["Base Color"], col)
    g.put(g.bsdf.inputs["Roughness"], g.math("ADD", 0.52, g.math("MULTIPLY", med, 0.25)))
    g.bsdf.inputs["Subsurface Weight"].default_value = 0.12
    g.bsdf.inputs["Subsurface Scale"].default_value = 0.003
    crz = g.nt.nodes.new("ShaderNodeTexVoronoi")
    crz.feature = "DISTANCE_TO_EDGE"
    crz.inputs["Scale"].default_value = 85.0
    g.nt.links.new(g.pos, crz.inputs["Vector"])
    _bumps(g, [(g.ramp(crz.outputs[0], [(0.0, (0, 0, 0)), (0.035, (1, 1, 1))]), 0.03, 0.0005), (med, 0.45, 0.0016), (fine, 0.50, 0.0007)])
    return g.m


def mats(S):
    from setkit import mats as km
    d = dict(stone=mat_carved("dressed"), carved=mat_carved("carved"), coarse=km.aged_stone(), iron=mat_black_iron("castiron"), iron_carved=mat_black_iron("castiron_carved"),
             crucible=mat_crucible(), pewter=km.pewter(), glass=km.old_glass(), tallow=km.tallow())
    d["oak"] = km.dark_oak("oak")
    d["flue"] = mat_flue()
    d["brass"] = mat_noise(MP + "brass", (0.30, 0.19, 0.05), (0.62, 0.42, 0.14), 1.0, 0.30, 55.0, 0.15, 0.001, 0.5)
    d["copper"] = mat_noise(MP + "copper", (0.30, 0.10, 0.04), (0.60, 0.26, 0.11), 1.0, 0.38, 22.0, 0.2, 0.001, 0.62)
    d["verdi"] = mat_noise(MP + "verdigris", (0.03, 0.08, 0.06), (0.07, 0.17, 0.13), 0.0, 0.85, 40.0, 0.5, 0.002)
    d["clay"] = mat_noise(MP + "clay", (0.04, 0.028, 0.02), (0.12, 0.085, 0.06), 0.0, 0.9, 80.0, 0.5, 0.0015)
    d["ash"] = mat_noise(MP + "ash", (0.0120, 0.0113, 0.0108), (0.056, 0.053, 0.050), 0.0, 1.0, 46.0, 0.7, 0.003)
    d["coal"] = mat_noise(MP + "coal", (0.0035, 0.0033, 0.0032), (0.0125, 0.0118, 0.0115), 0.0, 0.46, 90.0, 0.8, 0.002, 0.95)
    d["leather"] = mat_noise(MP + "leather", (0.035, 0.02, 0.012), (0.09, 0.05, 0.03), 0.0, 0.7, 50.0, 0.4, 0.001)
    d["dial"] = mat_noise(MP + "dial", (0.45, 0.40, 0.30), (0.68, 0.62, 0.48), 0.0, 0.5, 25.0, 0.1, 0.0005)
    d["ink"] = mat_noise(MP + "ink", (0.004, 0.004, 0.004), (0.02, 0.02, 0.02), 0.0, 0.5, 30.0, 0.1, 0.0005)
    d["red"] = mat_noise(MP + "red", (0.25, 0.02, 0.015), (0.5, 0.05, 0.03), 0.0, 0.5, 30.0, 0.1, 0.0005)
    d["sand"] = mat_noise(MP + "sand", (0.45, 0.33, 0.18), (0.75, 0.6, 0.35), 0.0, 0.9, 120.0, 0.6, 0.001)
    d["oldpewter"] = mat_noise(MP + "oldpewter", (0.045, 0.043, 0.040), (0.230, 0.222, 0.208), 0.85, 0.34, 38.0, 0.45, 0.0014, 0.68)
    d["oldcopper"] = mat_noise(MP + "oldcopper", (0.022, 0.0115, 0.0070), (0.235, 0.092, 0.040), 0.85, 0.38, 13.0, 0.35, 0.0020, 0.72)
    d["bone"] = mat_bone()
    d["slag"] = mat_noise(MP + "slag", (0.006, 0.005, 0.005), (0.045, 0.020, 0.009), 0.0, 0.14, 60.0, 0.5, 0.002, 0.5)
    d["bronze"] = mat_noise(MP + "bronze", (0.030, 0.026, 0.016), (0.135, 0.084, 0.032), 0.75, 0.42, 34.0, 0.25, 0.0012, 0.72)
    d["cork"] = mat_noise(MP + "cork", (0.070, 0.040, 0.020), (0.220, 0.135, 0.070), 0.0, 0.9, 260.0, 0.8, 0.0008)
    d["liquor"] = mat_noise(MP + "liquor", (0.020, 0.006, 0.003), (0.050, 0.016, 0.006), 0.0, 0.06, 20.0, 0.0, 0.0001)
    return d


# ---------------------------------------------------------------------------------------------------------- stone: base, hearth, body
def b_plinth(rnd, MT):
    mb = MB("Plinth")
    cap = [(-0.03, 0.0), (0.0, 0.0), (0.012, 0.014), (0.012, 0.032), (0.005, 0.044), (0.0, 0.056), (-0.03, 0.056)]
    for sx in (-1, 1):
        x0, x1 = (A, 0.885) if sx > 0 else (-0.885, -A)
        ys = [YW, -0.55 - rnd.uniform(0, 0.1), -1.00 - rnd.uniform(0, 0.1), -1.345]
        for ya, yb in zip(ys[:-1], ys[1:]):
            block(mb, (x0, x1, yb, ya, FLZ, PL), rnd, 0.006)
        path = [(sx * 0.885, YW, 0.14), (sx * 0.885, -1.345, 0.14), (sx * A, -1.345, 0.14)] if sx < 0 else [(sx * 0.885, YW, 0.14), (sx * 0.885, -1.345, 0.14), (sx * A, -1.345, 0.14)]
        N = mitre(path, (0, 0, 1), inside=(sx * 0.7, -0.3, 0.1))
        sweep(mb, path, N, (0, 0, 1), cap, tone=0.5, seed=3 + sx)
    # hearth: two courses, the top slabs are the firebox floor
    for ya, yb in ((YW, -0.62), (-0.62, -1.36)):
        block(mb, (-A - 0.01, A + 0.01, yb, ya, FLZ, PL), rnd, 0.006)
    block(mb, (-A - 0.01, A + 0.01, -0.80, -0.50, PL, HZ), rnd, 0.004)
    block(mb, (-A - 0.01, A + 0.01, -1.08, -0.80, PL, HZ), rnd, 0.004)
    block(mb, (-A - 0.01, 0.0, -1.36, -1.08, PL, HZ), rnd, 0.004)
    block(mb, (0.004, A + 0.01, -1.36, -1.08, PL, HZ), rnd, 0.004)
    # the raised apron in front of the hearth
    for xa, xb in ((-0.88, -0.30), (-0.30, 0.02), (0.026, 0.34), (0.34, 0.88)):
        block(mb, (xa, xb, -1.90, -1.36, FLZ, 0.115), rnd, 0.007)
    return emit(mb, "Plinth", MT["stone"], bevel=0.0)


def b_body(rnd, MT):
    mb = MB("Body")
    zs = [PL, 0.43, 0.66, ZS]
    for sx in (-1, 1):                                 # the two piers (their inner faces are the cheeks of the firebox)
        x0, x1 = (A, XL) if sx > 0 else (-XL, -A)
        for c, (za, zb) in enumerate(zip(zs[:-1], zs[1:])):
            sh = 0.12 * ((c + (sx > 0)) % 2)
            for ya, yb in ((YB, -0.88 + sh - 0.06), (-0.88 + sh - 0.06, -0.50)):
                block(mb, (x0, x1, ya, yb, za, zb), rnd, 0.005)
    zb2 = [PL, 0.43, 0.66, ZS, 1.30]                  # the buried back block, in courses so the sides read as masonry
    for c, (za, zb) in enumerate(zip(zb2[:-1], zb2[1:])):
        cut = (-0.12, 0.17, -0.05, 0.14)[c]
        block(mb, (-XL, cut, -0.50, YW, za, zb), rnd, 0.005)
        block(mb, (cut, XL, -0.50, YW, za, zb), rnd, 0.005)
    # the lintel zone above the spring: a block with the arch cut out of it
    a0 = arch_curve(0.0)
    poly = [(-XL, ZS), (-XL, 1.30), (XL, 1.30), (XL, ZS)] + [tuple(p) for p in a0[::-1]]
    extrude(mb, poly, (0, YB, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), 0.0, -0.50 - YB, 0.45)
    for xa, xb in ((-XL, -0.31), (-0.31, 0.27), (0.27, XL)):
        block(mb, (xa, xb, YB, YW, 1.30, ZT), rnd, 0.005)
    # firebrick back wall
    z = HZ
    row = 0
    while z < ZS + HR:
        h = 0.068 + rnd.uniform(-0.004, 0.004)
        x = -A + (0.0 if row % 2 else 0.09)
        while x < A - 0.02:
            ln = 0.19 + rnd.uniform(-0.02, 0.02)
            xc = x + ln / 2
            top = arch_z(0.0, min(abs(xc) + ln / 2, A - 0.001)) - 0.03
            if xc - ln / 2 > -A + 0.005 and xc + ln / 2 < A - 0.005 and z + h < top:
                block(mb, (xc - ln / 2 + 0.002, xc + ln / 2 - 0.002, -0.545 + rnd.uniform(-0.004, 0.002), -0.50 + 0.003, z + 0.002, z + h - 0.002), rnd, 0.004, tone=rnd.uniform(0.1, 0.3))
            x += ln
        z += h
        row += 1
    return emit(mb, "Body", MT["coarse"])


CAP_Z0, CAP_T = ZS - 0.166, 0.118                  # foot and height of the foliate capitals (the abacus sits on them)


def b_capital(rnd, MT, sx, circles):
    """A stiff-leaf capital over the three clustered shafts: two ranks of ribbed leaves that spring from an astragal, stand free of the bell and
    curl over outward, the tall ones into knops under the abacus."""
    mb = MB("Cap")
    lim = A + (0.013 if sx < 0 else 0.004)                                    # the open doors stand just inside the jambs: keep clear of them
    k_ = 0
    for k, (dc, ec, rc) in enumerate(circles):
        c = np.array((sx * (A + dc), YB - ec, CAP_Z0))
        lathe(mb, c, (0, 0, 1), [(0, -0.02), (rc * 1.012, -0.02), (rc * 1.012, 0.004), (rc * 1.02, 0.005), (rc + 0.0065, 0.009), (rc + 0.0080, 0.0135), (rc + 0.0065, 0.018), (rc * 1.02, 0.0215), (rc * 0.99, 0.026),
                                 (rc * 1.0, 0.050), (rc * 1.08, 0.075), (rc * 1.24, 0.096), (rc * 1.48, 0.108), (rc * 1.52, CAP_T + 0.004), (0, CAP_T + 0.004)], 48)
        s = rc / 0.036
        out = 1 if sx > 0 else -1                                             # +1: the outer side of the jamb lies toward +x
        low = [-90.0] + ([-90 + out * 78] if k == 2 else []) + ([-90 - out * 74] if k == 0 else [])
        tall = [-90 + out * 40] + ([-90 - out * 40] if k == 0 else []) + ([-90 + out * 112] if k == 2 else [])
        for kind, angs in (("tall", tall), ("low", low)):
            for an in angs:
                an = an + rnd.uniform(-5, 5)
                rad = np.array((math.cos(math.radians(an)), math.sin(math.radians(an)), 0.0))
                side = np.array((-rad[1], rad[0], 0.0))
                lean = rnd.uniform(-0.003, 0.003)
                if kind == "low":
                    pr = [(rc * 0.99, 0.024), (rc + 0.002, 0.042), (rc + 0.007, 0.060), (rc + 0.018, 0.073), (rc + 0.030, 0.074), (rc + 0.035, 0.064), (rc + 0.030, 0.055), (rc + 0.024, 0.057)]
                    w_, th, lb = 0.0275 * s ** 0.5, 0.0085, 3
                else:
                    pr = [(rc * 0.99, 0.024), (rc + 0.001, 0.050), (rc + 0.005, 0.078), (rc + 0.015, 0.100), (rc + 0.031, 0.110), (rc + 0.044, 0.104), (rc + 0.046, 0.092), (rc + 0.038, 0.085), (rc + 0.031, 0.090)]
                    w_, th, lb = 0.0260 * s ** 0.5, 0.0085, 4
                pts = [c + rad * r + side * (lean * z / 0.1) + np.array((0, 0, z * rnd.uniform(0.985, 1.015))) for r, z in pr]
                acanthus(mb, pts, w_, th, side=side, hint=rad, lobes=lb, cup=-0.16, notch=0.62, n=72, nv=37, back=0.0046, sweepback=0.55, tipknob=0.004,
                         env=((0, 0.12, 0.40, 0.66, 0.86, 1.0), (0.42, 0.50, 0.86, 1.0, 0.70, 0.22)))
                k_ += 1

    def clamp(V):
        a = V[:, 0] * sx
        V[:, 0] = sx * np.where(a < lim, lim + (a - lim) * 0.02, a)
        V[:, 2] = np.minimum(V[:, 2], CAP_Z0 + CAP_T + 0.004)
        V[:, 1] = np.minimum(V[:, 1], YB + 0.0)
        return V
    return sculpt(mb, "Capital" + ("R" if sx > 0 else "L"), MT["carved"], 0.00095, clamp=clamp, drop=lambda P: P[:, 2] < CAP_Z0 - 0.016, tone=0.62, weather=0.0004, smooth=1)


ABACUS = [(-0.055, 0.0), (-0.030, 0.0), (-0.0290, 0.0022), (-0.0262, 0.0052), (-0.0222, 0.0070), (-0.0182, 0.0066), (-0.0152, 0.0040), (-0.0140, 0.0066), (-0.0146, 0.0120), (-0.0130, 0.0172),
          (-0.0090, 0.0212), (-0.0040, 0.0232), (-0.0030, 0.0236), (-0.0030, 0.0262), (0.0005, 0.0278), (0.0028, 0.0312), (0.0030, 0.0352), (0.0012, 0.0392), (-0.0022, 0.0412), (-0.0060, 0.0418),
          (-0.0062, 0.0438), (-0.0140, 0.0480), (-0.055, 0.0480)]


def dense(path, step=0.004, margin=0.066):
    """Extra points along the straight runs of a path, none within margin of a corner (the inner side of a mitred profile would fold there)."""
    P = [np.asarray(path[0], float)]
    for a, b in zip(path[:-1], path[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        if L > 2 * margin + step:
            m = max(1, int((L - 2 * margin) / step))
            P += [a + (b - a) * (margin + (L - 2 * margin) * i / m) / L for i in range(m + 1)]
        P.append(b)
    return np.array(P)


def b_arch(rnd, MT):
    """Arch band, jamb plates, clustered shafts with moulded bases, foliate capitals and moulded abaci."""
    mb = MB("Arch")
    dcs, cur = [], 0.025
    for r in SH_R:
        dcs.append(cur + r)
        cur += 2 * r
    circles = [(dc, ec, r) for dc, ec, r in zip(dcs, EYE_E, SH_R)]
    prof = circ_profile(circles, 0.035, BW, 0.002)
    a0 = arch_curve(0.0, 0.005)
    path = np.stack([a0[:, 0], np.full(len(a0), YB), a0[:, 1]], 1)
    N = mitre(path, (0, 1, 0), inside=(0, YB, ZS - 0.3))
    sweep(mb, path, N, (0, -1, 0), prof, tone=0.5, chip=0.0016, seed=5)
    za = CAP_Z0 + CAP_T
    out = []
    for sx in (-1, 1):
        x0, x1 = (A, A + BW + 0.005) if sx > 0 else (-A - BW - 0.005, -A)
        zq = [PL, 0.43 + 0.02 * sx, 0.66 - 0.015 * sx, za]
        for z0, z1 in zip(zq[:-1], zq[1:]):                                         # jamb plate stones
            block(mb, (x0, x1, YB - 0.035, YB + 0.01, z0, z1), rnd, 0.004)
        xi, xo = A + (0.016 if sx < 0 else 0.008), A + BW + 0.016                   # abacus: hollow and roll mouldings returned round three sides
        yf = YB - 0.128
        pth = dense([(sx * xi, YB + 0.02, za), (sx * xi, yf, za), (sx * xo, yf, za), (sx * xo, YB + 0.02, za)])
        Nm = mitre(pth, (0, 0, 1), inside=(sx * (xi + xo) / 2, YB, za))
        sweep(mb, pth, Nm, (0, 0, 1), ABACUS, tone=0.62, chip=0.0014, seed=15 + sx)
        block(mb, (min(sx * (xi + 0.035), sx * (xo - 0.035)), max(sx * (xi + 0.035), sx * (xo - 0.035)), yf + 0.035, YB + 0.02, za + 0.0004, ZS - 0.0004), rnd, 0.001, tone=0.62, jit=0)
        for k, (dc, ec, rc) in enumerate(circles):
            cx, cy = sx * (A + dc), YB - ec
            lathe(mb, (cx, cy, PL), (0, 0, 1), [(0, 0), (rc * 1.38, 0), (rc * 1.38, 0.012), (rc * 1.34, 0.013)] + [(rc * 1.30 + 0.0055 * math.cos(q), 0.0195 + 0.0065 * math.sin(q)) for q in np.linspace(-1.3, 1.5, 8)]
                  + [(rc * 1.20, 0.0275), (rc * 1.10, 0.033), (rc * 1.09, 0.041), (rc * 1.13, 0.046)] + [(rc * 1.13 + 0.0048 * math.cos(q), 0.0525 + 0.0055 * math.sin(q)) for q in np.linspace(-1.4, 1.5, 8)]
                  + [(rc * 1.05, 0.062), (rc, 0.074), (rc, 0.085), (0, 0.085)], 48, 0.5, 0.1)
            lathe(mb, (cx, cy, PL + 0.08), (0, 0, 1), [(0, 0)] + [(rc, h) for h in np.linspace(0, CAP_Z0 - PL - 0.092, 24)] + [(0, CAP_Z0 - PL - 0.092)], 40, 0.5, 0.0)
        out.append(b_capital(rnd, MT, sx, circles))
        say(f"FURNACE capital {'left' if sx < 0 else 'right'}: inner edge of abacus at |x|={xi - 0.003:.3f}, foliage clamped at |x|>={A + (0.013 if sx < 0 else 0.004):.3f}; top of foliage {CAP_Z0 + CAP_T:.3f} = underside of abacus {za:.3f}, gap 0.000")
    jc = MB("JambCrack")                                                           # the jamb by the fire is split by heat
    crack_cut(jc, (0, YB - 0.035, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0), [(0.515, 0.25), (0.545, 0.33), (0.530, 0.40), (0.560, 0.47), (0.552, 0.56)], 0.0045, 0.016, random.Random(4))
    o = emit(mb, "Arch", MT["stone"], sharp=40)
    cut_by(o, jc, lambda P: P[:, 1] > YB - 0.033)
    return [o] + out


def crack_cut(mb, O, ex, t, n, pts, w0, depth, rnd, amp=0.20, it=3, w1=None):
    """Adds a V-section cutter along a jagged line (u, v) on the surface (O, ex, t, n): opens from a hair to w0 and closes again."""
    P = jag(pts, rnd, amp, it)
    O, ex, t, n = (np.asarray(a, float) for a in (O, ex, t, n))
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))))
    q = s / s[-1]
    w1 = w0 * 0.12 if w1 is None else w1
    w = np.array([max(0.0004, (w0 + (w1 - w0) * a) * rnd.uniform(0.6, 1.3)) for a in q])
    w[0] *= 0.6
    tg = np.gradient(P, axis=0)
    tg /= np.maximum(np.linalg.norm(tg, axis=1), 1e-9)[:, None]
    sd = np.stack([-tg[:, 1], tg[:, 0]], 1)
    V = []
    for p, d, ww in zip(P, sd, w):
        dp = min(depth, ww * 5.0)
        k = 1 + 0.010 / dp
        for a, e in ((-ww / 2 * k, 0.010), (ww / 2 * k, 0.010), (ww * 0.12, -dp), (-ww * 0.12, -dp)):
            uv = p + d * a
            V.append(O + ex * uv[0] + t * uv[1] + n * e)
    m = len(P)
    F = [[i * 4 + j, i * 4 + (j + 1) % 4, (i + 1) * 4 + (j + 1) % 4, (i + 1) * 4 + j] for i in range(m - 1) for j in range(4)] + [[3, 2, 1, 0], [(m - 1) * 4 + j for j in range(4)]]
    mb.add(np.array(V), F)


def cut_by(ob, cutter, below=None):
    """Cuts the cutter's shells out of ob; below(P) -> True for points down inside the cut, which are painted dark."""
    me, V, T, C = cutter.mesh(60.0)
    co = bpy.data.objects.new("tmp_cut", me)
    Ctx.col.objects.link(co)
    co.matrix_world = ob.matrix_world.copy()
    n0 = len(ob.data.polygons)
    boolean_cut(ob, [co])
    bpy.data.objects.remove(co)
    bpy.data.meshes.remove(me)
    m2 = ob.data
    at = m2.color_attributes.get("h2m")
    if at is not None:                                                             # points the cut made carry no paint of their own
        k = len(m2.vertices)
        P, A_ = np.empty(k * 3, np.float32), np.empty(k * 4, np.float32)
        m2.vertices.foreach_get("co", P)
        at.data.foreach_get("color", A_)
        P, A_ = P.reshape(-1, 3).astype(float), A_.reshape(-1, 4)
        so, da = stone_stain(P)
        new = A_[:, 0] < 0.02
        A_[new, 0], A_[new, 3] = 0.52, 0.10
        A_[:, 1], A_[:, 2] = so, da
        if below is not None:
            dn = np.asarray(below(P), bool) & new
            A_[dn, 1], A_[dn, 3] = 1.0, 0.95
        at.data.foreach_set("color", A_.astype(np.float32).ravel())
    say(f"FURNACE cracks cut into {ob.name}: {n0:,} -> {len(ob.data.polygons):,} faces")


def quatrefoil(cx, cz, Rr, n=16):
    rho = 0.42 * Rr
    dl = Rr - rho
    rc = dl * math.cos(math.pi / 4) + math.sqrt(rho * rho - (dl * math.sin(math.pi / 4)) ** 2)
    psi = math.atan2(rc * math.sin(math.pi / 4), rc * math.cos(math.pi / 4) - dl)
    pts = []
    for k in range(4):
        ph = k * math.pi / 2
        cxk, czk = cx + dl * math.cos(ph), cz + dl * math.sin(ph)
        for a in np.linspace(-psi, psi, n, endpoint=False):
            pts.append((cxk + rho * math.cos(ph + a), czk + rho * math.sin(ph + a)))
    return np.array(pts)


# ---------------------------------------------------------------------------------------------------------- label, spandrels, mantel
def b_label(rnd, MT):
    """The square label round the arch, the spandrels with blind quatrefoil tracery and a carved rose in each."""
    from setkit import core
    mb = MB("Label")
    lab = [(-0.06, -0.004), (-0.06, 0.022), (-0.057, 0.027), (-0.05, 0.030), (-0.040, 0.030), (-0.035, 0.028), (-0.030, 0.021), (-0.023, 0.016), (-0.015, 0.014), (-0.009, 0.016), (-0.005, 0.021), (-0.003, 0.028),
           (0.002, 0.037), (0.010, 0.044), (0.020, 0.0465), (0.029, 0.044), (0.035, 0.038), (0.038, 0.030), (0.040, 0.028), (0.058, 0.028), (0.060, 0.026), (0.060, -0.004)]
    path = dense([(-0.76, YB, PL), (-0.76, YB, 1.64), (0.76, YB, 1.64), (0.76, YB, PL)], 0.012)
    N = mitre(path, (0, 1, 0), inside=(0, YB, 0.9))
    sweep(mb, path, N, (0, -1, 0), lab, tone=0.5, chip=0.0016, seed=8)
    out = arch_curve(BW, 0.005)
    pq = [(-0.016, -0.004), (-0.016, 0.005), (-0.0135, 0.009), (-0.010, 0.0075), (-0.0075, 0.0095), (-0.0045, 0.0150), (0.0, 0.0172), (0.0045, 0.0150), (0.0075, 0.0095), (0.010, 0.0075), (0.0135, 0.009), (0.016, 0.005), (0.016, -0.004)]
    pan = MB("Panels")
    ros = MB("Roses")
    info = []
    for sx in (-1, 1):
        sel = out[(out[:, 0] * sx) >= 0.085]
        sel = sel[::-1] if sx > 0 else sel
        poly = [(p[0], p[1]) for p in sel] + [(sx * 0.085, 1.585), (sx * (A + BW), 1.585)]
        extrude(pan, poly, (0, YB, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0), -0.006, 0.016, 0.52)
        xs = np.linspace(min(p[0] for p in poly), max(p[0] for p in poly), 80)
        zs = np.linspace(min(p[1] for p in poly), max(p[1] for p in poly), 80)
        X, Zg = np.meshgrid(xs, zs)
        dist = np.where(core.inside(poly, X.ravel(), Zg.ravel()), core.edge_dist(poly, X.ravel(), Zg.ravel()), -1.0)
        k = int(np.argmax(dist))
        cx, cz, cl = float(X.ravel()[k]), float(Zg.ravel()[k]), float(dist[k])
        Rq = min(0.125, cl - 0.012)
        info.append((cx, cz, cl))
        qp = quatrefoil(cx, cz, Rq, 24)
        qpath = np.stack([qp[:, 0], np.full(len(qp), YB - 0.016), qp[:, 1]], 1)
        qN = mitre(qpath, (0, 1, 0), inside=(cx, YB, cz), closed=True)
        qN = qN / np.maximum(np.linalg.norm(qN, axis=1) / 1.2, 1.0)[:, None]            # no spikes at the cusps
        sweep(mb, qpath, qN, (0, -1, 0), pq, closed=True, tone=0.55, chip=0.0008, seed=11 + sx)
        y0 = YB - 0.014
        for ring, (nl, w_, reach, e1, ph) in enumerate(((4, 0.0270, 0.066, 0.020, 0.0), (4, 0.0240, 0.050, 0.023, 45.0), (5, 0.0135, 0.027, 0.030, 20.0))):
            for i in range(nl):                                                     # the rose: three ranks of petals, the outer ones leaves in the foils
                a = math.radians(ph + 360.0 * i / nl + rnd.uniform(-4, 4))
                d = np.array((math.cos(a), 0.0, math.sin(a)))
                pr = [(0.002, 0.004 + 0.004 * ring), (reach * 0.35, 0.010 + 0.005 * ring), (reach * 0.72, e1 - 0.002), (reach * 0.95, e1 + 0.001), (reach, e1 - 0.006)]
                acanthus(ros, [np.array((cx, y0 - e, cz)) + d * q for q, e in pr], w_ * Rq / 0.125, 0.0065, hint=(0, -1, 0), lobes=(3, 2, 1)[ring], cup=(-0.10, -0.06, 0.25)[ring], notch=0.45, n=44, nv=27, back=0.010, sweepback=0.35)
        lathe(ros, (cx, y0 - 0.020, cz), (0, -1, 0), [(0, -0.018), (0.010, -0.018), (0.0115, 0.0), (0.0095, 0.006), (0.005, 0.0095), (0, 0.0105)], 24)
        for i in range(7):
            a = 2 * math.pi * i / 7
            ellipsoid(ros, (cx + 0.0062 * math.cos(a), y0 - 0.0285, cz + 0.0062 * math.sin(a)), (0.0026, 0.0026, 0.0026), None, 8, 6)
    say("FURNACE spandrel quatrefoils (x, z, clearance):", [tuple(round(v, 3) for v in t) for t in info])
    o1 = emit(mb, "Label", MT["stone"])
    o2 = emit(pan, "Panels", MT["stone"])
    o3 = sculpt(ros, "Roses", MT["carved"], 0.0010, drop=lambda P: P[:, 1] > YB - 0.0150, tone=0.6)
    return [o1, o2, o3]


CORN = [(-0.03, 0.0), (0.020, 0.0), (0.027, 0.003), (0.032, 0.010), (0.0335, 0.014), (0.040, 0.0225), (0.050, 0.032), (0.061, 0.040), (0.072, 0.046), (0.080, 0.049), (0.080, 0.086), (0.087, 0.0865), (0.093, 0.089), (0.096, 0.0945),
        (0.0945, 0.100), (0.090, 0.1035), (0.094, 0.1055), (0.104, 0.1065), (0.114, 0.1085), (0.119, 0.1115), (0.1202, 0.1155), (0.1185, 0.1178), (0.1140, 0.1186), (-0.03, 0.1186)]


def b_mantel(rnd, MT):
    mb = MB("Mantel")
    for xa, xb in ((-0.84, -0.30), (-0.30, 0.26), (0.26, 0.84)):
        tn = rnd.uniform(0.5, 0.62)
        block(mb, (xa, xb, -1.46, YW, ZT, ZM - 0.004), rnd, 0.004, tone=tn)
        block(mb, (xa - 0.107 * (xa < -0.8), xb + 0.107 * (xb > 0.8) - 0.0012, -1.5665, YW, ZM - 0.010, ZM), rnd, 0.0022, tone=tn, jit=0.0004)      # the shelf's top slabs, right out to the lip
    path = dense([(-0.84, YW, ZT), (-0.84, -1.46, ZT), (0.84, -1.46, ZT), (0.84, YW, ZT)], 0.012)
    N = mitre(path, (0, 0, 1), inside=(0, -0.5, ZT + 0.05))
    sweep(mb, path, N, (0, 0, 1), CORN, tone=0.55, chip=0.0022, seed=21)
    # dogtooth: hollow-sided four-leaved pyramids standing on the vertical band of the cornice
    pts = np.array([(-0.84, YW), (-0.84, -1.46), (0.84, -1.46), (0.84, YW)])
    seg = np.diff(pts, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    cum = np.concatenate(([0], np.cumsum(ln)))
    s = 0.035
    while s < ln.sum() - 0.035:
        i = int(np.searchsorted(cum, s, side="right") - 1)
        t = seg[i] / ln[i]
        p = pts[i] + t * (s - cum[i])
        if min(s - cum[i], cum[i + 1] - s) > 0.03:
            n2 = np.array((-t[1], t[0]))
            if np.dot(n2, p - np.array((0.0, -0.5))) < 0:             # outward = away from the middle of the shelf
                n2 = -n2
            pf = p + n2 * 0.0795
            hgt = 0.017 * rnd.uniform(0.82, 1.05)
            V = [(*(pf + n2 * hgt * 0.62), ZT + 0.068)]
            nk, ns_ = 9, 8                                                          # rings from the middle out, so that the ribs run along edges of the mesh
            for a in range(1, nk + 1):
                m = a / nk
                for sd_ in range(4):
                    for b in range(ns_):
                        q = -1 + 2 * b / ns_
                        x, z = ((q, -1), (1, q), (-q, 1), (-1, -q))[sd_]
                        dg_ = abs(q)                                               # 1 on a diagonal (the rib of a petal), 0 in the furrow between two
                        e = hgt * ((1 - m) ** 0.85 * (0.26 + 0.74 * dg_ ** 1.4) + 0.36 * max(0.0, 1 - m * 2.2) ** 1.5) + 0.0022 * dg_ ** 3 * (m < 0.99)
                        pl_ = m * (1 - 0.30 * (1 - dg_) ** 1.5 * m)
                        V.append((*(pf + t * x * pl_ * 0.0190 + n2 * e), ZT + 0.068 + z * pl_ * 0.0172))
            k = 4 * ns_
            F = [[0, 1 + b, 1 + (b + 1) % k] for b in range(k)] + [[1 + a * k + b, 1 + (a + 1) * k + b, 1 + (a + 1) * k + (b + 1) % k, 1 + a * k + (b + 1) % k] for a in range(nk - 1) for b in range(k)]
            mb.add(V, F + [[1 + (nk - 1) * k + b for b in range(k)][::-1]], 0.55)
        s += 0.041
    o1 = emit(mb, "Mantel", MT["stone"])
    cb = MB("Corbels")
    outp = [(-0.03, ZT + 0.002), (0.180, ZT + 0.002), (0.1925, ZT + 0.0135), (0.2035, ZT + 0.0265), (0.205, ZT + 0.0265), (0.205, 1.672), (0.200, 1.664), (0.192, 1.661), (0.1845, 1.655), (0.183, 1.646), (0.185, 1.638), (0.185, 1.585)]
    ov1 = [tuple(p) for p in arc2(0.085, 1.585, 0.1, 0, -90, 18)[1:]]
    ov2 = [tuple(p) for p in arc2(0.0, 1.44, 0.085, 0, -90, 16)]
    poly = outp + ov1 + [(0.085, 1.44)] + ov2 + [(-0.03, 1.355)]
    for sx in (-1, 1):
        xc = sx * 0.755
        extrude(cb, poly, (0, YB, 0), (0, -1, 0), (0, 0, 1), (1, 0, 0), xc - 0.07, xc + 0.07, 0.58)
        for e_ in (-1, 1):                                                          # a bead down each edge of the bracket
            sp = [(0.183, 1.630)] + [(0.185, 1.60)] + ov1[::2] + [(0.085, 1.44)] + ov2[::2][:-1]
            tube(cb, spline3([(xc + e_ * 0.0615, YB - o - 0.0005, z) for o, z in sp], 90), 0.0062, 10)
        face = [(0.183, 1.628), (0.185, 1.60)] + ov1[2::3] + [(0.085, 1.44)] + ov2[2:13:3]
        top = [(xc, YB - o - 0.001, z) for o, z in face]
        acanthus(cb, [(xc, YB - 0.074, 1.395), (xc, YB - 0.096, 1.432), (xc, YB - 0.110, 1.470), (xc, YB - 0.140, 1.498), (xc, YB - 0.176, 1.532), (xc, YB - 0.195, 1.575), (xc, YB - 0.201, 1.612), (xc, YB - 0.210, 1.634), (xc, YB - 0.224, 1.630),
                      (xc, YB - 0.222, 1.616)], 0.052, 0.013, side=(1, 0, 0), hint=(0, -1, -0.2), lobes=6, cup=-0.06, notch=0.6, n=120, nv=45, back=0.020, sweepback=0.6, tipknob=0.005)
        for e_ in (-1, 1):                                                          # side scrolls cut on the cheeks
            th = np.linspace(0, 3.6 * math.pi, 70)
            rr = 0.052 * (1 - 0.80 * th / th[-1])
            tube(cb, np.stack([np.full(70, xc + e_ * 0.0705), YB - 0.108 - rr * np.cos(th), 1.585 + rr * np.sin(th)], 1), np.linspace(0.0075, 0.0035, 70), 10)
            tube(cb, np.stack([np.full(60, xc + e_ * 0.0705), YB - 0.040 - rr[:60] * 0.72 * np.cos(th[:60]), 1.445 - rr[:60] * 0.72 * np.sin(th[:60])], 1), np.linspace(0.0065, 0.0030, 60), 10)
    o2 = sculpt(cb, "Corbels", MT["carved"], 0.0015, drop=lambda P: P[:, 1] > YB - 0.002, tone=0.6, weather=0.0006)
    return [o1, o2]


def hwf(z):
    return 0.80 - 0.44 * (z - HUB) / (HUZ1 - HUB)


def yff(z):
    return -1.295 + 0.395 * (z - HUB) / (HUZ1 - HUB)


FLUE_Y, FLUE_R = -0.55, 0.20


# ---------------------------------------------------------------------------------------------------------- carved lettering
def glyphs():
    S = {}
    def arc(cx, cy, r, a0, a1, n=14):
        return [(cx + r * math.cos(math.radians(t)), cy + r * math.sin(math.radians(t))) for t in np.linspace(a0, a1, n)]
    T, t_ = 1.0, 0.62                    # stroke weights: stem, hairline
    S["I"] = (1.0, [([(0.5, 0.02), (0.5, 0.98)], T), ([(0.28, 0.0), (0.72, 0.0)], t_), ([(0.28, 1.0), (0.72, 1.0)], t_)])
    S["F"] = (0.95, [([(0.2, 0.0), (0.2, 1.0)], T), ([(0.2, 1.0), (0.85, 1.0)], t_), ([(0.2, 0.52), (0.7, 0.52)], t_), ([(0.0, 0.0), (0.42, 0.0)], t_),
                     ([(0.85, 1.0), (0.85, 0.82)], t_), ([(0.7, 0.52), (0.7, 0.66)], t_)])
    S["L"] = (0.95, [([(0.2, 0.0), (0.2, 1.0)], T), ([(0.2, 0.0), (0.85, 0.0)], t_), ([(0.0, 1.0), (0.42, 1.0)], t_), ([(0.85, 0.0), (0.85, 0.2)], t_)])
    S["E"] = (0.95, [([(0.2, 0.0), (0.2, 1.0)], T), ([(0.2, 1.0), (0.85, 1.0)], t_), ([(0.2, 0.5), (0.7, 0.5)], t_), ([(0.2, 0.0), (0.85, 0.0)], t_),
                     ([(0.85, 1.0), (0.85, 0.82)], t_), ([(0.85, 0.0), (0.85, 0.18)], t_), ([(0.7, 0.5), (0.7, 0.64)], t_), ([(0.0, 0.0), (0.2, 0.0)], t_), ([(0.0, 1.0), (0.2, 1.0)], t_)])
    S["N"] = (1.15, [([(0.15, 0.0), (0.15, 1.0)], t_), ([(0.95, 0.0), (0.95, 1.0)], t_), ([(0.15, 1.0), (0.95, 0.0)], T), ([(0.0, 0.0), (0.3, 0.0)], t_),
                     ([(0.0, 1.0), (0.3, 1.0)], t_), ([(0.8, 1.0), (1.1, 1.0)], t_), ([(0.8, 0.0), (1.1, 0.0)], t_)])
    S["M"] = (1.45, [([(0.12, 0.0), (0.12, 1.0)], t_), ([(1.28, 0.0), (1.28, 1.0)], t_), ([(0.12, 1.0), (0.7, 0.0)], T), ([(0.7, 0.0), (1.28, 1.0)], t_),
                     ([(0.0, 0.0), (0.28, 0.0)], t_), ([(1.14, 0.0), (1.42, 0.0)], t_), ([(0.0, 1.0), (0.28, 1.0)], t_), ([(1.14, 1.0), (1.42, 1.0)], t_)])
    S["V"] = (1.15, [([(0.05, 1.0), (0.55, 0.0)], T), ([(0.55, 0.0), (1.05, 1.0)], t_), ([(-0.08, 1.0), (0.22, 1.0)], t_), ([(0.88, 1.0), (1.18, 1.0)], t_)])
    S["R"] = (1.0, [([(0.2, 0.0), (0.2, 1.0)], T), ([(0.2, 1.0), (0.55, 1.0)] + arc(0.55, 0.74, 0.26, 90, -90, 14) + [(0.2, 0.48)], t_), ([(0.45, 0.48), (0.92, 0.0)], T),
                     ([(0.0, 0.0), (0.4, 0.0)], t_), ([(0.0, 1.0), (0.2, 1.0)], t_), ([(0.78, 0.0), (1.08, 0.0)], t_)])
    S["S"] = (0.85, [(arc(0.5, 0.75, 0.25, 40, 270, 14) + arc(0.5, 0.25, 0.25, 90, -140, 14)[1:], T)])
    S[" "] = (0.55, [])
    return S


def motto_cutter(text, H, xc, zc, y_face, depth_k=0.62):
    """V-cut letters as sharp-bottomed prisms that start in front of the face at y_face and bite into the stone."""
    G = glyphs()
    gap = 0.17
    total = sum(G[ch][0] + gap for ch in text) - gap
    x = xc - total * H / 2
    mb = MB("Cut")
    for ch in text:
        adv, strokes = G[ch]
        for pts, wt in strokes:
            w = (0.145 if wt >= 1.0 else 0.100) * H
            P = np.array([(x + p[0] * H, y_face, zc - H / 2 + p[1] * H) for p in pts])
            if len(P) < 2:
                continue
            keep = [0] + [i for i in range(1, len(P)) if np.linalg.norm(P[i] - P[i - 1]) > 1e-6]
            P = P[keep]
            N = mitre(P, (0, 1, 0))
            dep = w * depth_k
            k = 0.012 / dep
            prof = [(-w / 2 * (1 + k), 0.012), (w / 2 * (1 + k), 0.012), (0.0, -dep)]
            sweep(mb, P, N, (0, -1, 0), prof, chip=0.0, tone=0.5)
        x += (adv + gap) * H
    return mb


def boolean_cut(ob, cutters):
    for c in cutters:
        m = ob.modifiers.new("cut", "BOOLEAN")
        m.operation, m.solver, m.object = "DIFFERENCE", "EXACT", c
        m.use_self = True
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev)
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    me.name = old.name
    shade(me, 34.0)
    return me


# ---------------------------------------------------------------------------------------------------------- coat of arms, keystone head, cracks
def uv_frame(zc):
    O = np.array((0.0, yff(zc), zc))
    t = unit((0.0, 0.395, HUZ1 - HUB))
    n = unit((0.0, -(HUZ1 - HUB), 0.395))
    return O, np.array((1.0, 0.0, 0.0)), t, n


# ---------------------------------------------------------------------------------------------------------- coat of arms
SH_W, SH_T, SH_B = 0.165, 0.098, -0.295            # the shield: half width, top, point
TW_U, TW_K = -0.030, 1.11                                      # the tower's axis on the shield and its scale
_BOLT = {}


def bolt_strokes():
    """The lightning: one main stroke from the sinister chief to the battlements, with natural forks. [(points, w0, w1)]"""
    if not _BOLT:
        r = random.Random(5)
        main = jag([(0.152, 0.092), (0.112, 0.074), (0.127, 0.052), (0.086, 0.046), (0.097, 0.024), (0.062, 0.026), (0.052, 0.010), (0.026, 0.012)], r, 0.14, 2)
        f1 = jag([(0.127, 0.052), (0.139, 0.018), (0.117, -0.012), (0.133, -0.048), (0.110, -0.084), (0.117, -0.116)], r, 0.15, 2)
        f2 = jag([(0.086, 0.046), (0.072, 0.070), (0.060, 0.064), (0.048, 0.082)], r, 0.15, 2)
        f3 = jag([(0.097, 0.024), (0.090, -0.010), (0.068, -0.034), (0.080, -0.070), (0.058, -0.104), (0.064, -0.128)], r, 0.15, 2)
        f4 = jag([(0.117, -0.012), (0.098, -0.036), (0.103, -0.062)], r, 0.15, 2)
        _BOLT["s"] = [(main, 0.0118, 0.0062), (f1, 0.0074, 0.0018), (f2, 0.0060, 0.0018), (f3, 0.0070, 0.0017), (f4, 0.0045, 0.0015)]
        _BOLT["crack"] = jag([(0.026, 0.012), (0.008, -0.020), (0.014, -0.046), (-0.008, -0.074), (-0.004, -0.100)], r, 0.25, 3)
    return _BOLT["s"]


def bolt_near(U, V):
    d = np.full(U.shape, 1e9)
    for pts, w0, w1 in bolt_strokes():
        d = np.minimum(d, poly_dist(U, V, pts, w0, w1))
    return d


def shield_outline():
    def xs(v):
        return SH_W * np.clip((v - SH_B) / 0.235, 0, 1) ** 0.56
    vs = np.concatenate([np.linspace(SH_T, -0.06, 12), np.linspace(-0.075, SH_B + 0.0005, 26)])
    tp = [(u, SH_T - 0.010 * math.sin(math.pi * abs(u) / SH_W)) for u in np.linspace(SH_W, -SH_W, 25)[1:-1]]
    R = [(float(xs(v)), float(v)) for v in vs]
    return [(-a, b) for a, b in R[::-1]][:-1] + [(a, b) for a, b in reversed(tp)] + R


def arms_field(U, V):
    """Height map (metres off the ground) of shield, tower, bolt and helm, and the mask of the dark openings."""
    from setkit import core
    H = np.full(U.shape, -0.006)
    dark = np.zeros(U.shape)
    ol = shield_outline()
    d = core.edge_dist(ol, U, V) * np.where(core.inside(ol, U, V), 1.0, -1.0)
    dome = 0.017 + 0.013 * np.clip(1 - (U / SH_W) ** 2, 0, 1) * np.clip(1 - ((V + 0.06) / 0.30) ** 2, 0, 1)                # the field, gently domed
    rim = dome + 0.0075 * np.sqrt(np.clip(1 - ((d - 0.0065) / 0.0065) ** 2, 0, 1)) - 0.0022 * np.exp(-((d - 0.0155) / 0.0018) ** 2)
    sh = np.where(d > 0.013, dome - 0.0022 * np.exp(-((d - 0.0155) / 0.0018) ** 2), rim)
    H = np.where(d > 0, sh, H)
    field = d > 0.015
    sparse = np.sin((U * 0.8 + V) * 2 * math.pi / 0.034) * np.sin((U * 0.8 - V) * 2 * math.pi / 0.034)                   # a faint diapered ground
    H = H - np.where(d > 0.017, 0.0007 * np.clip((0.16 - np.abs(sparse)) / 0.16, 0, 1), 0)
    # ---- the tower: a round keep on a rock, with courses, a corbelled parapet, merlons, a pointed door and two loops
    Vs, x = V, (U - TW_U) / TW_K
    V = (V + 0.172) / TW_K - 0.172                                      # the tower is drawn at 1 : TW_K
    vb, vp, vm, vt = -0.172, -0.016, 0.012, 0.036
    hw = 0.044 + 0.010 * np.clip((vb + 0.035 - V) / 0.035, 0, 1) ** 1.6
    body = (np.abs(x) < hw) & (V > vb) & (V < vp + 0.004)
    rd = np.sqrt(np.clip(1 - (x / (hw + 0.002)) ** 2, 0, 1))
    tow = dome + 0.004 + 0.026 * rd
    ch = 0.0155
    row = np.floor((V - vb) / ch)
    gz = np.abs((V - vb) / ch - row - np.round((V - vb) / ch - row)) * ch
    ang = np.arcsin(np.clip(x / (hw + 0.002), -1, 1)) * 0.046
    gx = np.abs(((ang + (row % 2) * 0.012) / 0.024) - np.round((ang + (row % 2) * 0.012) / 0.024)) * 0.024
    tow = tow - 0.0021 * np.exp(-(np.minimum(gz, gx) / 0.00105) ** 2) + 0.0007 * np.sin(row * 12.9 + np.round((ang + (row % 2) * 0.012) / 0.024) * 4.1)
    H = np.where(body & field, np.maximum(H, tow), H)
    hp = 0.053
    rp = np.sqrt(np.clip(1 - (x / (hp + 0.002)) ** 2, 0, 1))
    par = dome + 0.010 + 0.029 * rp
    cren = np.abs(((x + 0.00885) / 0.0177) - np.round((x + 0.00885) / 0.0177)) * 0.0177                                   # 0 in the middle of a crenel
    up = (np.abs(x) < hp) & (V >= vp) & (V < vm)
    mer = (np.abs(x) < hp) & (V >= vm) & (V < vt) & (cren > 0.0040)
    H = np.where(up & field, par + 0.002 * np.exp(-((V - vm + 0.003) / 0.0022) ** 2), H)
    cop = 0.0030 * ((V > vt - 0.0055) | ((V > vm - 0.001) & (V < vm + 0.0015)))
    H = np.where(mer & field, par + cop, H)
    arc = np.abs((x / 0.0151) - np.round(x / 0.0151)) * 0.0151                                                            # corbel table under the parapet
    cz = vp - 0.012
    cb = (np.abs(x) < hp - 0.001) & (V < vp + 0.001) & (V > cz)
    void = (np.hypot(arc, V - cz - 0.0005) < 0.0052)
    H = np.where(cb & field & ~void, np.maximum(H, par - 0.0025 - 0.25 * (vp - V)), H)
    H = np.where(cb & field & void, dome + 0.004 + 0.026 * rd - 0.002, H)
    gap = (np.abs(x) < hp) & (V >= vm) & (V < vt) & (cren <= 0.0040) & field
    H = np.where(gap, dome + 0.006, H)
    dark = np.maximum(dark, 0.5 * gap)
    dw, ds, da = 0.0155, vb + 0.034, vb + 0.056                                                                          # the pointed door

    def lancet(xc, w, z0, zs, za):
        r = (w * w + (za - zs) ** 2) / (2 * w)
        a = np.where(V < zs, w - np.abs(x - xc), r - np.hypot(np.abs(x - xc) + r - w, np.maximum(V - zs, 0)))
        return np.minimum(a, V - z0)
    door = lancet(0.0, dw, vb - 0.001, ds, da)
    frame = (door > -0.0062) & (door <= 0)
    H = np.where(frame & field, dome + 0.032 + 0.0022 * np.cos(np.clip((door + 0.0031) / 0.0031, -1, 1) * math.pi / 2), H)
    H = np.where(door > 0, dome + 0.004, H)
    bars = (np.abs(x / 0.0078 - np.round(x / 0.0078)) * 0.0078 < 0.0011) | (np.abs((V - vb) / 0.0100 - np.round((V - vb) / 0.0100)) * 0.0100 < 0.0011)
    H = np.where((door > 0) & bars & (V > vb + 0.022), dome + 0.015, H)                                                  # a half-raised portcullis
    dark = np.maximum(dark, np.where(door > 0.0004, np.where(bars & (V > vb + 0.022), 0.5, 1.0), 0))
    for xc, z0 in ((0.013, -0.094), (-0.014, -0.062)):
        lo = lancet(xc, 0.0040, z0, z0 + 0.017, z0 + 0.024)
        H = np.where((lo > -0.0030) & (lo <= 0), H + 0.0022, H)
        H = np.where(lo > 0, dome + 0.006, H)
        dark = np.maximum(dark, (lo > 0.0003) * 1.0)
    V = Vs
    n1 = fbm(U * 34 + 2, V * 46 + 5, np.full_like(U, 1.7), 3)
    n2 = fbm(U * 90 + 2, V * 70 + 5, np.full_like(U, 4.2), 3)
    rock = (V < vb + 0.002 + 0.030 * (n1 - 0.42)) & (V > vb - 0.056 - 0.05 * (n2 - 0.5) + 2.6 * x ** 2) & field & (door <= 0)
    crag = np.clip(1 - 2.6 * np.abs(n1 - 0.5), 0, 1) * 0.7 + np.floor(n2 * 7) / 7 * 0.6
    H = np.where(rock, np.maximum(H, dome + 0.004 + 0.020 * crag), H)
    # ---- the bolt, and the crack it opens in the tower
    bolt_strokes()
    ck = poly_dist(U, V, _BOLT["crack"], 0.0022, 0.0008)
    H = np.where((ck < 1) & body & (door <= -0.006), H - 0.0060 * (1 - ck), H)
    dark = np.maximum(dark, np.where(body & (ck < 0.8), 0.9, 0))
    b = bolt_near(U, V)
    onb = (b < 1) & (d > 0.002)
    lift = np.maximum(dome + 0.0135, np.where(body | up | mer, H + 0.004, 0))
    H = np.where(onb, np.maximum(H, lift + 0.0105 * (1 - b)), H)
    dark = np.where(onb, 0, dark)
    # ---- the helm: a tilting helm seen full face, with a keel, eye slits, breaths, a riveted skirt and a twisted torse
    au = np.abs(U)
    ev = (0.070, 0.082, 0.094, 0.120, 0.150, 0.180, 0.205, 0.222, 0.233, 0.238)
    w = np.interp(V, ev, (0.070, 0.064, 0.053, 0.054, 0.060, 0.0605, 0.053, 0.040, 0.022, 0.001), left=0.0, right=0.0)
    hh = np.interp(V, ev, (0.050, 0.052, 0.050, 0.056, 0.062, 0.060, 0.052, 0.042, 0.030, 0.020))
    q = np.clip(au / np.maximum(w, 1e-6), 0, 1)
    on = (au < w) & (V > 0.070) & (V < 0.238)
    helm = 0.008 + hh * (1 - q ** 2.3) ** 0.55
    helm = helm + 0.0055 * np.exp(-(au / 0.0045) ** 1.3) * (V < 0.166) + 0.0030 * np.exp(-(au / 0.004) ** 2) * (V > 0.176)       # keel and comb
    ez = 0.166 - 0.10 * au
    lip = np.exp(-((V - ez - 0.0085) / 0.0032) ** 2) + 0.8 * np.exp(-((V - ez + 0.0085) / 0.0032) ** 2)
    helm = helm + 0.0042 * lip * (au < 0.054)
    slit = (np.abs(V - ez) < 0.0046) & (au > 0.0055) & (au < 0.0520)
    br = np.zeros(U.shape, bool)
    for k in range(4):
        for m in range(3):
            br |= np.hypot(au - 0.0165 - 0.0088 * m, V - 0.106 - 0.0100 * k - 0.0020 * m) < 0.0023
    band = (V > 0.0705) & (V < 0.0835)
    helm = helm + 0.0032 * band
    rv = np.hypot(au / 0.0135 - np.round(au / 0.0135), (V - 0.077) / 0.0135) * 0.0135
    helm = np.where(band & (rv < 0.0032), helm + 0.0026 * np.sqrt(np.clip(1 - (rv / 0.0032) ** 2, 0, 1)), helm)
    H = np.where(on, np.maximum(H, helm), H)
    H = np.where(on & slit, helm - 0.022, H)
    H = np.where(on & br, helm - 0.010, H)
    dark = np.where(on, 0, dark)
    dark = np.maximum(dark, np.where(on & (slit | br), 1.0, 0))
    tz = 0.234 - 1.9 * U ** 2
    td = np.abs(V - tz) / 0.0115
    ton = (td ** 2 + (au / 0.060) ** 6 < 1)
    tor = 0.030 + 0.022 * np.sqrt(np.clip(1 - td ** 2 - (au / 0.060) ** 6, 0, 1)) - 0.0050 * np.abs(np.sin((U + (V - tz) * 0.9) * math.pi / 0.0170)) ** 0.35 * -1 - 0.005
    H = np.where(ton, np.maximum(H, tor), H)
    dark = np.where(ton, 0, dark)
    return H, dark


def arms_parts(mb, Pt, es=1.0, du=0.0011, seed=9, lo=-0.008):
    """Everything of the achievement on the surface Pt(u, v, e): the relief, the foliate mantling, the crest and the thorn branches."""
    us, vs = np.arange(-0.178, 0.1781, du), np.arange(-0.305, 0.2501, du)
    U, V = np.meshgrid(us, vs, indexing="ij")
    H, _ = arms_field(U, V)
    relief(mb, np.where(H > 0, H * es, H), us, vs, Pt, lo)

    def P3(c):
        c = np.asarray(c, float)
        return Pt(c[:, 0], c[:, 1], c[:, 2] * es)
    nrm = unit(Pt(np.zeros(1), np.zeros(1), np.ones(1))[0] - Pt(np.zeros(1), np.zeros(1), np.zeros(1))[0])
    k = float(np.linalg.norm(Pt(np.ones(1), np.zeros(1), np.zeros(1))[0] - Pt(np.zeros(1), np.zeros(1), np.zeros(1))[0]))
    rnd = random.Random(seed)
    envl = ((0, 0.1, 0.35, 0.65, 0.88, 1.0), (0.45, 0.6, 1.0, 0.92, 0.62, 0.15))
    for sx in (-1, 1):
        j = lambda a=0.004: rnd.uniform(-a, a)                                                                              # noqa: E731
        L = [([(0.046, 0.120, 0.016), (0.110, 0.146, 0.018), (0.176, 0.122, 0.020), (0.208, 0.058, 0.018), (0.196, -0.010, 0.020), (0.212, -0.070, 0.026), (0.244, -0.088, 0.034), (0.250, -0.066, 0.030)], 0.034, 5),
             ([(0.050, 0.175, 0.024), (0.112, 0.196, 0.026), (0.178, 0.178, 0.030), (0.224, 0.126, 0.032), (0.232, 0.066, 0.036), (0.208, 0.040, 0.042), (0.190, 0.056, 0.040)], 0.034, 4),
             ([(0.036, 0.222, 0.024), (0.082, 0.256, 0.030), (0.142, 0.258, 0.034), (0.188, 0.226, 0.040), (0.190, 0.190, 0.046), (0.164, 0.180, 0.044)], 0.031, 4)]
        for c, w_, lb in L:
            c = [(sx * (a + j()), b + j(), e) for a, b, e in c]
            acanthus(mb, P3(c), w_ * k, 0.013 * k * es, hint=nrm, lobes=lb, cup=0.10 * es, notch=0.55, env=envl, n=76, back=0.016 * k * es, sweepback=0.55)
        # thorn branches: a main briar and a thinner one wound round it
        main = np.array([(-0.050, -0.352, 0.010), (0.020, -0.338, 0.016), (0.098, -0.304, 0.012), (0.166, -0.244, 0.016), (0.214, -0.172, 0.012), (0.262, -0.118, 0.014), (0.284, -0.040, 0.010), (0.276, 0.040, 0.014),
                         (0.292, 0.112, 0.012), (0.284, 0.180, 0.016), (0.300, 0.232, 0.012)])
        main[:, 2] += 0.004 * (sx > 0)
        S = spline3(main, 120)
        wind = np.linspace(0, 1, 120)
        tg = tangents(S)
        sd = np.stack([-tg[:, 1], tg[:, 0], np.zeros(120)], 1)
        S2 = S + sd * (0.0125 * np.sin(wind * 23 + sx))[:, None] + np.array((0, 0, 1.0)) * (0.009 * np.cos(wind * 23 + sx))[:, None]
        for Q, r0, r1, nt, ln in ((S, 0.0088, 0.0040, 15, 0.025), (S2[6:108], 0.0052, 0.0022, 11, 0.017)):
            m = len(Q)
            r = np.linspace(r0, r1, m) * (1 + 0.16 * np.abs(np.sin(np.linspace(0, nt * math.pi, m))) ** 8)
            q = Q.copy()
            q[:, 0] *= sx
            tube(mb, P3(q), r * k * max(es, 0.75), 12)
            for i in range(nt):
                a = int((i + 0.5) / nt * (m - 1))
                t_, s_ = tangents(Q)[a], np.array((-tangents(Q)[a][1], tangents(Q)[a][0], 0.0)) * (1 if i % 2 else -1)
                p0 = Q[a]
                l_ = ln * rnd.uniform(0.75, 1.15)
                th = np.array([p0, p0 + s_ * l_ * 0.45 + np.array((0, 0, 0.004)), p0 + s_ * l_ * 0.95 - t_ * l_ * 0.35 + np.array((0, 0, 0.007))])
                th[:, 0] *= sx
                tube(mb, spline3(P3(th), 9), np.linspace(0.0056 if r0 > 0.006 else 0.0040, 0.0006, 9) * k * max(es, 0.75), 9)
    for du_, tv, w_, e1 in ((-0.052, 0.335, 0.026, 0.050), (0.052, 0.335, 0.026, 0.050), (0.0, 0.372, 0.031, 0.062)):                # the crest: a panache of three leaves
        c = [(du_ * 0.25, 0.238, 0.030), (du_ * 0.5, 0.275, 0.036), (du_ * 0.85, tv - 0.034, e1 - 0.014), (du_ * 1.12, tv - 0.005, e1), (du_ * 1.30, tv - 0.012, e1 + 0.013)]
        acanthus(mb, P3(c), w_ * k, 0.013 * k * es, hint=nrm, lobes=4, cup=0.05 * es, notch=0.55, env=envl, n=64, back=0.018 * k * es, sweepback=0.7)


def arms_local(O, ex, t, n, k=1.0):
    """Maps points back to the (u, v) of the arms."""
    def f(P):
        Q = P - O
        return (Q @ ex) / k, (Q @ t) / k, Q @ n
    return f


ARMS_Z = 2.602


def b_arms(rnd, MT):
    """The arms of the house of Frankenstein (invented), one carved relief: a tower struck by lightning on a heater shield, helm, torse, crest and
    foliate mantling, between two branches of thorn. Traces of old gilding on the bolt."""
    O, ex, t, n = uv_frame(ARMS_Z)

    def Pt(u, v, e):
        u, v, e = (np.asarray(a, float)[:, None] for a in (u, v, e))
        return O + ex * u + t * v + n * e
    mb = MB("Arms")
    arms_parts(mb, Pt)
    loc = arms_local(O, ex, t, n)

    def gilt(P):
        u, v, e = loc(P)
        return np.where(e > 0.014, smoothstep(1.35, 0.9, bolt_near(u, v)), 0)

    def dark(P):
        u, v, e = loc(P)
        D = arms_field(u, v)[1]
        return D * (e < arms_field(u, v)[0] + 0.006)
    return sculpt(mb, "Arms", MT["carved"], 0.0014, drop=lambda P: loc(P)[2] < -0.0045, gilt=gilt, dark=dark, tone=0.62, weather=0.0005)


# ---------------------------------------------------------------------------------------------------------- the grotesque
def glb_part(path, keep):
    """Reads a one-mesh GLB in plain numpy, z up and facing -y: welded points, triangles and per-corner UVs of the pieces picked by keep(centroid), and the bytes of its normal map."""
    import json
    import struct
    f = open(path, "rb").read()
    n = struct.unpack("<I", f[12:16])[0]
    j, b = json.loads(f[20:20 + n]), f[28 + n:]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        c = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        return np.frombuffer(b, {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]], a["count"] * c, bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, c)
    pr = j["meshes"][0]["primitives"][0]
    V, UV, F = acc(pr["attributes"]["POSITION"]).astype(float), acc(pr["attributes"]["TEXCOORD_0"]).astype(float), acc(pr["indices"]).reshape(-1, 3).astype(int)
    _, first, inv = np.unique(np.round(V / 1e-5).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    W_, G = V[first], inv[F]
    ok = keep(W_[G].mean(1)) & (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])
    lab = np.arange(len(W_))                                                        # keep the one connected piece that is the head
    H = G[ok]
    for _ in range(400):
        m = lab[H].min(1)
        new = lab.copy()
        np.minimum.at(new, H.ravel(), np.repeat(m, 3))
        if (new == lab).all():
            break
        lab = new
    cnt = np.bincount(lab[H[:, 0]], minlength=len(W_))
    big = cnt[lab[H[:, 0]]] >= 60
    ok = np.nonzero(ok)[0][big]
    used = np.unique(G[ok])
    re_ = np.full(len(W_), -1)
    re_[used] = np.arange(len(used))
    img = None
    nt = j["materials"][0].get("normalTexture")
    if nt is not None:
        im = j["images"][j["textures"][nt["index"]]["source"]]
        bv = j["bufferViews"][im["bufferView"]]
        img = b[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
    P = W_[used]
    uv = UV[F[ok]].reshape(-1, 2).copy()
    uv[:, 1] = 1 - uv[:, 1]
    return np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1), re_[G[ok]], uv, img


HEAD_K, HEAD_YAW = 0.415, 0.10


def head_keep(c):
    """The gargoyle's head in the model's own frame (y up, facing +z): skull, horns, ears and jaw, without neck, wings and paws."""
    return (c[:, 1] > 0.215) & (np.abs(c[:, 0]) < 0.285) & (c[:, 2] > 0.30 + 0.55 * np.clip(0.36 - c[:, 1], 0, 1))


def b_boss(rnd, MT):
    """Keystone: a medieval grotesque (the head of the project's own gargoyle model) bursting out of a stone with a moulded frame and foliage."""
    from setkit import core
    za = arch_z(BW, 0.0) - 0.016
    zb = 1.585
    mb = MB("Key")
    poly = [(-0.078, za), (0.078, za), (0.108, zb), (-0.108, zb)]
    extrude(mb, poly, (0, YB, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0), -0.012, 0.040, 0.6)
    p3 = np.array([(x, YB - 0.038, z) for x, z in poly])
    N = mitre(p3, (0, 1, 0), inside=p3.mean(0), closed=True)
    sweep(mb, p3, N, (0, -1, 0), [(0.0, -0.01), (0.0, 0.004), (-0.003, 0.010), (-0.009, 0.012), (-0.015, 0.009), (-0.018, 0.002), (-0.018, -0.01)], closed=True, chip=0)
    zc = 0.5 * (za + zb)
    for sx in (-1, 1):                                                              # leaves springing from behind the head
        for c, w_ in (([(0.014, -0.060, 0.038), (0.036, -0.070, 0.043), (0.060, -0.066, 0.046), (0.074, -0.048, 0.050), (0.068, -0.038, 0.052)], 0.015),
                      ([(0.034, -0.022, 0.038), (0.056, -0.028, 0.044), (0.078, -0.016, 0.047), (0.086, 0.002, 0.052), (0.078, 0.010, 0.054)], 0.016),
                      ([(0.040, 0.040, 0.038), (0.060, 0.042, 0.043), (0.082, 0.052, 0.046), (0.092, 0.068, 0.051), (0.084, 0.076, 0.053)], 0.015)):
            acanthus(mb, [(sx * (u + rnd.uniform(-0.002, 0.002)), YB - e, zc + v) for u, v, e in c], w_, 0.0065, hint=(0, -1, 0), lobes=3, cup=-0.10, notch=0.55, n=60, back=0.012, sweepback=0.6)
    out = [sculpt(mb, "Keystone", MT["carved"], 0.0011, drop=lambda P: P[:, 1] > YB - 0.004, tone=0.6, weather=0.0005)]
    path = core.SETS / "props" / "gargoyle.glb"
    V, F, uv, img = glb_part(path, head_keep)
    c = np.array((0.0, -0.33, 0.485))                                               # middle of the cut behind the face -> the keystone's face
    R = rot_z(HEAD_YAW)
    V = (V - c) @ R.T * HEAD_K
    ca, sa = math.cos(-0.10), math.sin(-0.10)                                      # bowed a little, to glare down at whoever stands at the fire
    V = V @ np.array(((1, 0, 0), (0, ca, -sa), (0, sa, ca))).T
    V = V + np.array((0.0, YB - 0.036, zc - 0.014))
    me = bpy.data.meshes.new("tmp_head")
    me.from_pydata(V.tolist(), [], F.tolist())
    ul = me.uv_layers.new(name="UVMap")
    ul.data.foreach_set("uv", uv.astype(np.float32).ravel())
    me.shade_smooth()
    ob = bpy.data.objects.new("tmp_head", me)
    Ctx.col.objects.link(ob)
    md = ob.modifiers.new("s", "SUBSURF")
    md.levels = md.render_levels = 2
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    hm = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    hc = np.array((0.0, -0.47, 0.335)) - c                                         # the gullet: black with soot
    hc = (hc @ R.T * HEAD_K) @ np.array(((1, 0, 0), (0, ca, -sa), (0, sa, ca))).T + np.array((0.0, YB - 0.036, zc - 0.014))
    carve_finish(hm, 0.0010, tone=0.66, soot=0.8, weather=0.0009, smooth=0, dark=lambda P: 0.9 * np.exp(-(np.linalg.norm((P - hc) / np.array((0.019, 0.024, 0.030)), axis=1)) ** 4))
    out.append(place_mesh("GrotesqueHead", hm, mat_carved("carved_head", normal_png=img)))
    lo, hi = V.min(0), V.max(0)
    say(f"FURNACE grotesque: {len(F)} source faces, {len(hm.polygons):,} carved; x {lo[0]:.3f}..{hi[0]:.3f}, nose at y={lo[1]:.3f} (shelf edge at {-1.46 - 0.12:.3f}), z {lo[2]:.3f}..{hi[2]:.3f} (shelf underside {ZT}); back edge sunk to y={hi[1]:.3f}, stone face {YB - 0.040:.3f}")
    return out


# ---------------------------------------------------------------------------------------------------------- the hood
Z_STR = 2.232                                      # the string course round the foot of the hood


def b_hood(rnd, MT):
    """The hood laid in real stones with slightly uneven courses, faces and arrises, a moulded string course and cap, split by three cracks."""
    from setkit import core
    ms = core.src("masonry")
    mb = MB("Hood")
    sl = (yff(3.0) - yff(2.0))                                                       # run of the face per metre of height
    nf = unit((0.0, -1.0, sl))

    def stone(to3, P, Ls, Lt, outw, tone=None, chip=0.8, res=0.03):
        G, cav = ms.make_stone(P, Ls, Lt, rnd, tuple(rnd.uniform(0.003, 0.0065) for _ in range(4)), res=res, face=rnd.uniform(-0.0035, 0.0025), tilt=(rnd.gauss(0, 0.0018), rnd.gauss(0, 0.0016)),
                               chip=chip, side=0.10, corner_p=0.07, und=0.0011, chip_size=0.010)
        n_, m_ = G.shape[:2]
        V = to3(G[..., 0].ravel(), G[..., 1].ravel(), G[..., 2].ravel())
        F = [[i * m_ + j, (i + 1) * m_ + j, (i + 1) * m_ + j + 1, i * m_ + j + 1] for i in range(n_ - 1) for j in range(m_ - 1)]
        rim = [j for j in range(m_)] + [i * m_ + m_ - 1 for i in range(1, n_)] + [(n_ - 1) * m_ + j for j in range(m_ - 2, -1, -1)] + [i * m_ for i in range(n_ - 2, 0, -1)]
        mb.add(V, F + [rim], tone if tone is not None else float(np.clip(rnd.gauss(0.52, 0.15), 0.15, 0.9)), np.clip(cav.ravel(), 0, 1) * 0.8, weld=False)

    def front(u, z, d):                                                              # (x, height, out of the face); a stone's sides run straight back
        o = np.maximum(d, -0.004)
        return np.stack([u, yff(z) + o * nf[1] + np.maximum(-0.004 - d, 0), z + o * nf[2]], 1)
    J = 0.0022                                                                       # half a joint
    hw = hwf
    cl = lambda z: -0.415 + 0.075 * (z - Z_STR) / 0.76                               # noqa: E731  the carved stone's edges
    cr = lambda z: 0.415 - 0.075 * (z - Z_STR) / 0.76                                # noqa: E731
    le, re = (lambda z: -hw(z)), hw

    def vert(x0, x1=None):
        return lambda z: x0 + 0.0 * np.asarray(z, float)
    zt = Z_STR + 0.76
    rows = [(HUB, Z_STR, [le, vert(-0.33), vert(0.19), re])]
    for e0, e1, hs in ((le, cl, (0.262, 0.498)), (cr, re, (0.196, 0.455, 0.628))):
        zz = [Z_STR] + [Z_STR + h for h in hs] + [zt]
        for a, b in zip(zz[:-1], zz[1:]):
            rows.append((a, b, [e0, e1]))
    rows.append((Z_STR, zt, [cl, cr]))
    rows += [(zt, 3.168, [le, vert(0.085), re]), (3.168, HUZ1 + 0.004, [le, vert(-0.17), re])]
    for z0, z1, ed in rows:
        for a, b in zip(ed[:-1], ed[1:]):
            lo, hi = z0 + J, z1 - J

            def P(S, T, a=a, b=b, lo=lo, hi=hi):
                z = lo + T * (hi - lo)
                xa, xb = a(z) + (J if a is not le else 0.0), b(z) - (J if b is not re else 0.0)
                return xa + S * (xb - xa), z
            zm = (z0 + z1) / 2
            big = a is cl
            stone(front, P, float(b(zm) - a(zm)), hi - lo, nf, tone=0.60 if big else None, chip=0.35 if big else 0.8)
    for sx in (-1, 1):                                                               # the two cheeks, coursed differently and bonded behind the front stones
        def cheek(y, z, d, sx=sx):
            return np.stack([sx * (hw(z) + d), y, z], 1)
        zs = [HUB, Z_STR, 2.46 + 0.03 * sx, 2.70 - 0.02 * sx, 2.93, 3.14 + 0.02 * sx, HUZ1 + 0.004]
        for c, (z0, z1) in enumerate(zip(zs[:-1], zs[1:])):
            cuts = [None, -0.62 + 0.26 * (c % 2) + rnd.uniform(-0.05, 0.05), 0.16]
            for q in range(2):
                def P(S, T, z0=z0, z1=z1, q=q, cuts=cuts):
                    z = z0 + J + T * (z1 - z0 - 2 * J)
                    ya = yff(z) + 0.098 if cuts[q] is None else cuts[q] + J
                    return ya + S * (cuts[q + 1] - J - ya), z
                zm = (z0 + z1) / 2
                ya = yff(zm) + 0.098 if cuts[q] is None else cuts[q]
                stone(cheek, P, cuts[q + 1] - ya, z1 - z0, (sx, 0, 0))
    for za, zb in ((HUB + 0.002, HUZ1 + 0.002),):                                    # the mortar core, a finger behind the faces
        q = 0.011
        co = np.array([(-hw(za) + q, yff(za) + q, za), (hw(za) - q, yff(za) + q, za), (hw(za) - q, YW, za), (-hw(za) + q, YW, za),
                       (-hw(zb) + q, yff(zb) + q, zb), (hw(zb) - q, yff(zb) + q, zb), (hw(zb) - q, YW, zb), (-hw(zb) + q, YW, zb)])
        core_ = MB("HoodCore")
        bevel_hex(core_, co, 0.002, 0.2, rnd)
        emit(core_, "HoodCore", MT["coarse"])
    h1, y1 = hwf(HUZ1), yff(HUZ1)
    ob = emit(mb, "Hood", MT["stone"], sharp=50)
    cut = MB("HoodCracks")
    O, ex, t, n = uv_frame(ARMS_Z)
    r2 = random.Random(77)
    crack_cut(cut, O, ex, t, n, [(-0.50, -0.385), (-0.515, -0.30), (-0.475, -0.21), (-0.495, -0.12), (-0.455, -0.03), (-0.462, 0.05), (-0.425, 0.13)], 0.0062, 0.030, r2)
    crack_cut(cut, O, ex, t, n, [(-0.475, -0.21), (-0.520, -0.165), (-0.560, -0.150)], 0.0030, 0.014, r2)
    crack_cut(cut, O, ex, t, n, [(0.30, 0.600), (0.318, 0.520), (0.375, 0.455), (0.385, 0.370), (0.435, 0.300), (0.430, 0.215), (0.470, 0.140), (0.462, 0.07)], 0.0052, 0.026, r2)
    crack_cut(cut, O, ex, t, n, [(0.435, 0.300), (0.400, 0.245), (0.405, 0.200)], 0.0026, 0.012, r2)
    crack_cut(cut, O, ex, t, n, [(0.26, -0.375), (0.305, -0.43), (0.295, -0.49), (0.335, -0.55)], 0.0036, 0.016, r2)
    cut_by(ob, cut, lambda P: (P - O) @ n < -0.0065)
    tr = MB("HoodTrim")
    block(tr, (-h1, h1, y1, YW, HUZ1, HUZ1 + 0.124), rnd, 0.004, tone=0.58)
    cap = [(-0.03, 0.0), (0.010, 0.0), (0.0135, 0.0025), (0.0155, 0.008), (0.022, 0.015), (0.034, 0.0205), (0.045, 0.024), (0.054, 0.029), (0.0595, 0.036), (0.0600, 0.044), (0.057, 0.0515), (0.050, 0.056), (0.044, 0.058), (0.0405, 0.064),
           (0.0385, 0.072), (0.0405, 0.081), (0.048, 0.0885), (0.0500, 0.092), (0.0500, 0.114), (0.046, 0.118), (-0.03, 0.118)]
    path = dense([(-h1, YW, HUZ1), (-h1, y1, HUZ1), (h1, y1, HUZ1), (h1, YW, HUZ1)], 0.012)
    sweep(tr, path, mitre(path, (0, 0, 1), inside=(0, -0.3, HUZ1 + 0.05)), (0, 0, 1), cap, tone=0.56, chip=0.0020, seed=31)
    # string course: a weathered top, a roll, a deep hollow under it that throws a shadow
    hs, ys = hwf(Z_STR), yff(Z_STR)
    st = [(-0.04, -0.024), (0.004, -0.024), (0.0075, -0.0225), (0.0085, -0.019), (0.0065, -0.0155), (0.0070, -0.0115), (0.0110, -0.0075), (0.0190, -0.0050), (0.0235, -0.0045), (0.0275, -0.0025), (0.0300, 0.0015), (0.0300, 0.0060),
          (0.0275, 0.0100), (0.0235, 0.0120), (0.0215, 0.0125), (0.0040, 0.0240), (-0.04, 0.0250)]
    path = dense([(-hs, YW, Z_STR), (-hs, ys, Z_STR), (hs, ys, Z_STR), (hs, YW, Z_STR)], 0.010)
    sweep(tr, path, mitre(path, (0, 0, 1), inside=(0, -0.3, Z_STR)), (0, 0, 1), st, tone=0.60, chip=0.0026, seed=37)
    lathe(tr, (0, FLUE_Y, HUZ1 + 0.124 - 0.002), (0, 0, 1), [(0, 0), (0.27, 0), (0.27, 0.012), (0.267, 0.017), (0.255, 0.02), (0.248, 0.030), (0.245, 0.05), (0.235, 0.056), (0, 0.056)], 64, 0.56, 0.1)
    return [ob, emit(tr, "HoodTrim", MT["stone"])]


def b_motto(rnd, MT):
    """The frieze across the foot of the hood with the motto cut in deep smooth V capitals."""
    mb = MB("Motto")
    bevel_hex(mb, box_corners(-0.82, 0.82, YB, YW, HUZ0, HUB), 0.005, 0.57, rnd)
    ob = emit(mb, "Motto", MT["stone"])
    cut_by(ob, motto_cutter("FIRMVS IN FVLMINE", 0.068, 0.0, 1.945, YB), lambda P: P[:, 1] > YB + 0.003)
    return ob


def b_cracks(rnd, MT):
    """Cracks in the hearth apron, really cut into the slabs."""
    mb = MB("ApronCracks")
    F = ((1, 0, 0), (0, -1, 0), (0, 0, 1))
    crack_cut(mb, (0.0, -1.36, 0.115), *F, [(0.50, -0.03), (0.47, 0.09), (0.545, 0.20), (0.52, 0.33), (0.60, 0.46), (0.59, 0.57)], 0.0055, 0.030, rnd, w1=0.004)
    crack_cut(mb, (0.0, -1.36, 0.115), *F, [(-0.52, -0.03), (-0.58, 0.08), (-0.55, 0.18), (-0.64, 0.28), (-0.66, 0.38)], 0.0045, 0.022, rnd)
    ob = bpy.data.objects.get(PRE + "Plinth")
    if ob is not None:
        cut_by(ob, mb, lambda P: P[:, 2] < 0.111)


# ---------------------------------------------------------------------------------------------------------- ash, coals, wax
def raw_obj(name, V, F, mat, up=(0, 0, 1), sharp=60.0):
    V = np.asarray(V, float)
    G = []
    upv = np.asarray(up, float)
    for f in F:
        nrm = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
        G.append(list(f) if float(nrm @ upv) >= 0 else list(f)[::-1])
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], G)
    me.validate(verbose=False)
    shade(me, sharp)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    Ctx.col.objects.link(ob)
    ob.matrix_world = Ctx.M
    Ctx.objs.append(ob)
    return ob


def heap(mb_list, c, rx, ry, h, rnd, rot=0.0, nr=7, nt=26, power=1.7):
    """A low heap (ash, spilt wax) whose rim lies 2 mm into the surface it sits on; c = (x, y, z of the surface). Appends (V, F) to mb_list."""
    cx, cy, cz = c
    p = [rnd.uniform(0, 6.28) for _ in range(4)]
    V = [(cx, cy, cz + h)]
    F = []
    for i in range(1, nr + 1):
        r = i / nr
        for j in range(nt):
            th = 2 * math.pi * j / nt
            rho = 1 + 0.22 * math.sin(2 * th + p[0]) + 0.13 * math.sin(3 * th + p[1]) + 0.08 * math.sin(5 * th + p[2])
            x, y = r * rho * math.cos(th) * rx, r * rho * math.sin(th) * ry
            x, y = x * math.cos(rot) - y * math.sin(rot), x * math.sin(rot) + y * math.cos(rot)
            nz = 0.75 + 0.5 * float(fbm(np.array([cx + x]) * 31, np.array([cy + y]) * 31, np.array([p[3]]), 2)[0])
            z = cz + h * ((1 - r * r) ** power) * nz if i < nr else cz - 0.002
            V.append((cx + x, cy + y, z))
    for j in range(nt):
        F.append([0, 1 + j, 1 + (j + 1) % nt])
    for i in range(nr - 1):
        for j in range(nt):
            j2 = (j + 1) % nt
            F.append([1 + i * nt + j, 1 + (i + 1) * nt + j, 1 + (i + 1) * nt + j2, 1 + i * nt + j2])
    mb_list.append((np.array(V), F))


def join_raw(name, parts, mat):
    V, F, k = [], [], 0
    for v, f in parts:
        V.append(v)
        F += [[i + k for i in g] for g in f]
        k += len(v)
    return raw_obj(name, np.concatenate(V), F, mat)


def ash_drift(c, rx, ry, h, rnd, rot=0.0, nr=30, nt=84):
    """A drift of wood ash: ragged outline, soft slumped crust with little craters and slides, thinning to nothing at the rim."""
    cx, cy, cz = c
    p = [rnd.uniform(0, 6.28) for _ in range(4)]
    o = rnd.uniform(0, 30)
    r = np.linspace(0, 1, nr + 1)[1:] ** 0.85
    th = np.linspace(0, 2 * math.pi, nt, endpoint=False)
    R_, T_ = np.meshgrid(r, th, indexing="ij")
    rag = fbm(np.cos(T_) * 2.3 + o, np.sin(T_) * 2.3, np.full_like(T_, 1.3), 4)
    rho = 0.70 + 0.16 * np.sin(2 * T_ + p[0]) + 0.10 * np.sin(3 * T_ + p[1]) + 1.15 * (rag - 0.45)
    X, Y = R_ * rho * np.cos(T_) * rx, R_ * rho * np.sin(T_) * ry
    X, Y = X * math.cos(rot) - Y * math.sin(rot) + cx, X * math.sin(rot) + Y * math.cos(rot) + cy
    z1 = np.full_like(X, 2.2 + o)
    n = fbm(X * 26, Y * 26, z1, 4)
    f = fbm(X * 120, Y * 120, z1, 3)
    crust = np.floor(n * 9) / 9
    Z = cz + h * np.clip(1 - R_ ** 2, 0, 1) ** 1.15 * (0.35 + 1.0 * (0.6 * n + 0.4 * crust)) + np.clip(1 - R_, 0, 0.25) * 4 * (0.0035 * (f - 0.4) + 0.002 * (n - 0.4))
    Z = np.where(R_ > 0.999, cz - 0.002, np.maximum(Z, cz - 0.0015))
    V = np.vstack([[(cx, cy, float(Z[0].mean()))], np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)])
    F = [[0, 1 + j, 1 + (j + 1) % nt] for j in range(nt)]
    F += [[1 + i * nt + j, 1 + (i + 1) * nt + j, 1 + (i + 1) * nt + (j + 1) % nt, 1 + i * nt + (j + 1) % nt] for i in range(nr - 1) for j in range(nt)]
    return V, F


def lump(mb, c, r, rnd):
    """A broken bit of charcoal or clinker, its foot sunk a little into what it lies on."""
    o = rnd.uniform(0, 40)
    ellipsoid(mb, (0, 0, 0), (1, 1, 1), None, 18, 11, 0.5)
    v = mb.V[-1]
    n = fbm(v[:, 0] * 1.3 + o, v[:, 1] * 1.3, v[:, 2] * 1.3, 2)
    f = fbm(v[:, 0] * 4.5 + o, v[:, 1] * 4.5 + 3, v[:, 2] * 4.5, 3)
    for _ in range(5):                                                               # split faces
        d = unit([rnd.gauss(0, 1) for _ in range(3)])
        h = v @ d - rnd.uniform(0.45, 0.8)
        v = v - np.clip(h, 0, None)[:, None] * d
    v = v * (0.62 + 0.45 * n + 0.32 * (f - 0.5))[:, None] * 1.25 * np.array((rnd.uniform(1.0, 1.9), rnd.uniform(0.7, 1.1), rnd.uniform(0.6, 0.9))) * r
    v = v @ rot_y(rnd.uniform(-0.4, 0.4)).T @ rot_z(rnd.uniform(0, 6.28)).T
    v[:, 2] -= v[:, 2].min() + 0.22 * r
    mb.V[-1] = v + np.asarray(c, float)


def b_ash(rnd, MT):
    ash = []
    for (x, y, z, rx, ry, h) in ((-0.37, -0.80, HZ, 0.12, 0.16, 0.026), (0.37, -0.82, HZ, 0.12, 0.17, 0.022), (-0.33, -1.10, HZ, 0.17, 0.13, 0.016), (0.0, -0.60, HZ, 0.34, 0.07, 0.034), (0.0, -0.94, HZ, 0.36, 0.30, 0.020),
                                 (0.33, -1.14, HZ, 0.17, 0.12, 0.013), (0.06, -1.27, HZ, 0.36, 0.08, 0.009)):
        ash.append(ash_drift((x, y, z), rx, ry, h, rnd, rnd.uniform(-0.3, 0.3)))
    obs = [join_raw(PRE + "Ash", ash, MT["ash"])]
    coal, fl = MB("Clinker"), MB("AshFlakes")
    for i in range(150):                                                              # cinders and charcoal, most of them small and lying in the ash
        ap = i > 104
        x = rnd.uniform(-0.46, 0.46) if not ap else rnd.gauss(0.05, 0.28)
        y = rnd.uniform(-1.33, -0.58) if not ap else -1.39 - abs(rnd.gauss(0, 0.13))
        z = HZ + 0.004 if not ap else 0.115
        r = 0.0035 + 0.013 * rnd.random() ** 3.2
        lump(coal, (x, y, z), r, rnd)
    for i in range(240):                                                              # thin curled flakes of white ash
        ap = i > 170
        x = rnd.uniform(-0.46, 0.46) if not ap else rnd.gauss(0.05, 0.25)
        y = rnd.uniform(-1.33, -0.58) if not ap else -1.39 - abs(rnd.gauss(0, 0.12))
        z = HZ + 0.006 + 0.006 * rnd.random() if not ap else 0.1155
        r = rnd.uniform(0.0025, 0.0085)
        k = rnd.randint(5, 8)
        pl = [(r * rnd.uniform(0.6, 1.2) * math.cos(2 * math.pi * j / k), r * rnd.uniform(0.5, 1.0) * math.sin(2 * math.pi * j / k)) for j in range(k)]
        a, b = rot_z(rnd.uniform(0, 6.28)) @ rot_y(rnd.uniform(-0.4, 0.4)), 0.0006
        extrude(fl, pl, (x, y, z), a[:, 0], a[:, 1], a[:, 2], -b / 2, b / 2)
    obs.append(emit(coal, "Clinker", MT["coal"], stone=False))
    obs.append(emit(fl, "AshFlakes", MT["ash"], stone=False))
    return obs


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)))


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, -s, 0), (s, c, 0), (0, 0, 1.0)))


# ---------------------------------------------------------------------------------------------------------- ironwork
def bar_box(mb, p0, p1, w, t, up=(0, 0, 1), tone=0.5, b=0.0015):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = unit(p1 - p0)
    s = unit(np.cross(d, up)) * w / 2
    u = unit(np.cross(s, d)) * t / 2
    c = [p0 - s - u, p0 + s - u, p1 + s - u, p1 - s - u, p0 - s + u, p0 + s + u, p1 + s + u, p1 - s + u]
    bevel_hex(mb, np.array(c), b, tone, random.Random(7), 0.0)


def rod(mb, p0, p1, r, sides=10):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    lathe(mb, p0, p1 - p0, [(0, 0), (r, 0), (r, float(np.linalg.norm(p1 - p0))), (0, float(np.linalg.norm(p1 - p0)))], sides)


def W(p):
    return tuple(Ctx.M @ Vector(tuple(float(v) for v in p)))


def wbar(name, pts, sec=(0.016, 0.006), round_=False, taper=1.0, up=None, sides=10):
    from setkit import metal
    return metal.bar(Ctx.col, PRE + name, [W(p) for p in pts], sec, taper=taper, round_=round_, up=(None if up is None else tuple(Ctx.M.to_3x3() @ Vector(tuple(float(v) for v in up)))), sides=sides)


def heat_attr(ob, f):
    """Writes the h2m attribute the black iron reads: f(points) -> 0..1, how much the fire has had of it."""
    me = ob.data
    V = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", V)
    h = np.clip(f(V.reshape(-1, 3).astype(float)), 0, 1)
    A_ = np.zeros((len(h), 4), np.float32)
    A_[:, 0] = h
    at = me.color_attributes.new("h2m", "FLOAT_COLOR", "POINT")
    at.data.foreach_set("color", A_.ravel())
    return ob


def b_doors(rnd, MT):
    """Two arched fire doors of blackened iron standing open: plate with a riveted frame, strap hinges with scrolled ends, pintles, and a forged
    ring handle on a pierced plate. The sides that face the fire when shut are heat-blued and ashy."""
    mb, inn, hd = MB("Doors"), MB("DoorsInner"), MB("DoorHandles")
    wL = A - 0.045
    Z0 = HZ + 0.016
    scroll_pts = []
    for sx, theta in ((-1, math.radians(104)), (1, math.radians(97))):
        H = np.array((sx * wL, YB + 0.03))
        phi = sx * theta
        Rm = np.array(((math.cos(phi), -math.sin(phi)), (math.sin(phi), math.cos(phi))))
        d2, n2 = Rm @ np.array((-sx, 0.0)), Rm @ np.array((0.0, -1.0))
        U3, W3, V3 = np.array((d2[0], d2[1], 0.0)), np.array((n2[0], n2[1], 0.0)), np.array((0.0, 0.0, 1.0))
        O3 = np.array((H[0], H[1], 0.0))
        us = np.linspace(0, wL, 40)
        zt = np.array([arch_z(-0.012, sx * wL - sx * u) for u in us])
        # the plate: a fine grid, so that it can be warped and dinted by years of heat
        def plate(tgt, w0, sgn, seed):
            uu, vv = np.linspace(0, wL, 90), np.linspace(0, 1, 150)
            Ug, Tg = np.meshgrid(uu, vv, indexing="ij")
            Zg = Z0 + Tg * (np.interp(uu, us, zt)[:, None] - Z0)
            warp = 0.0034 * (fbm(Ug * 5.5 + seed, Zg * 5.5, np.full_like(Ug, 2.0), 2) - 0.5) + 0.0012 * (fbm(Ug * 38 + seed, Zg * 38, np.full_like(Ug, 5.0), 2) - 0.5)
            Pf = O3 + Ug.reshape(-1, 1) * U3 + Zg.reshape(-1, 1) * V3 + (w0 + sgn * warp.reshape(-1, 1)) * W3
            Pb = O3 + Ug.reshape(-1, 1) * U3 + Zg.reshape(-1, 1) * V3 + (w0 - sgn * 0.0030) * W3
            k = 150
            a = (np.arange(89)[:, None] * k + np.arange(149)[None, :]).ravel()
            q = np.stack([a, a + k, a + k + 1, a + 1], 1)
            nb = 90 * k
            rim = [(i * k, (i + 1) * k) for i in range(89)] + [(i * k + k - 1, (i + 1) * k + k - 1) for i in range(89)] + [(j, j + 1) for j in range(149)] + [(89 * k + j, 89 * k + j + 1) for j in range(149)]
            tgt.add(np.vstack([Pf, Pb]), q.tolist() + (q[:, ::-1] + nb).tolist() + [[a_, b_, b_ + nb, a_ + nb] for a_, b_ in rim])
        plate(mb, 0.0030, 1.0, 3.0 + sx)
        plate(inn, -0.0030, -1.0, 9.0 + sx)
        poly = [(0.0, Z0)] + [(u, z) for u, z in zip(us, zt)] + [(wL, Z0)]
        p3 = np.array([O3 + u * U3 + z * V3 for u, z in poly])
        N = mitre(p3, W3, inside=p3.mean(0), closed=True)
        pin = p3 - 0.016 * N
        fp = [(-0.0125, -0.002), (-0.0125, 0.0065), (-0.0115, 0.0085), (-0.0090, 0.0095), (0.0095, 0.0095), (0.0118, 0.0085), (0.0125, 0.0065), (0.0125, -0.002)]
        pid = dense([tuple(p) for p in pin] + [tuple(pin[0])], 0.012, 0.015)[:-1]
        Nd = mitre(pid, W3, inside=p3.mean(0), closed=True)
        sweep(mb, pid + 0.004 * W3, Nd, W3, fp, closed=True, tone=0.5, chip=0.0014, seed=50 + sx)
        sweep(inn, pid - 0.004 * W3, Nd, -W3, fp, closed=True, tone=0.5, chip=0.0014, seed=52 + sx)
        per = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(np.vstack([pin, pin[:1]]), axis=0), axis=1))))
        for s in np.arange(0.03, per[-1], 0.062):
            i = int(np.searchsorted(per, s) - 1)
            q = pin[i] + (pin[(i + 1) % len(pin)] - pin[i]) * ((s - per[i]) / max(per[i + 1] - per[i], 1e-9))
            rivet(mb, q + W3 * 0.0132, W3, 0.0062 * rnd.uniform(0.9, 1.1), 10)
            rivet(inn, q - W3 * 0.0132, -W3, 0.0050 * rnd.uniform(0.9, 1.1), 9)
        for k_ in (0.36, 0.70):                                                       # two battens riveted across the inside
            zz = Z0 + k_ * (zt[0] - Z0)
            a = O3 + zz * V3 - W3 * 0.0070
            pth = dense([tuple(a + U3 * 0.030), tuple(a + U3 * (wL - 0.030))], 0.014, 0.0)
            sweep(inn, pth, mitre(pth, -W3), -W3, [(-0.016, -0.004), (-0.016, 0.003), (-0.0145, 0.0042), (0.0145, 0.0042), (0.016, 0.003), (0.016, -0.004)], chip=0.0010, seed=70 + sx)
            for uu in np.linspace(0.06, wL - 0.06, 5):
                rivet(inn, a + U3 * uu - W3 * 0.0040, -W3, 0.0055, 9)
        zA, zB = Z0 + 0.13, zt[0] - 0.17
        for zz in (zA, zB):
            a = O3 + zz * V3 + W3 * 0.0075
            pth = dense([tuple(a), tuple(a + U3 * 0.33)], 0.012, 0.0)
            sweep(mb, pth, mitre(pth, W3), W3, [(-0.017, -0.0035), (-0.017, 0.0025), (-0.0155, 0.0035), (0.0155, 0.0035), (0.017, 0.0025), (0.017, -0.0035)], tone=0.5, chip=0.0012, seed=60)
            for uu in (0.10, 0.19, 0.28):
                rivet(mb, a + U3 * uu + W3 * 0.0033, W3, 0.0070, 10)
            for q0, q1 in ((-0.024, -0.009), (-0.008, 0.008), (0.009, 0.024)):        # three knuckles on the pintle
                lathe(mb, O3 + (zz + q0) * V3, V3, [(0, 0), (0.0155, 0), (0.0168, 0.0015), (0.0168, q1 - q0 - 0.0015), (0.0155, q1 - q0), (0, q1 - q0)], 24)
            lathe(mb, O3 + (zz - 0.050) * V3, V3, [(0, 0), (0.0055, 0.001), (0.0065, 0.004), (0.0065, 0.088), (0.0095, 0.089), (0.0105, 0.094), (0.0075, 0.101), (0, 0.103)], 16)
            bar_box(mb, O3 + zz * V3, np.array((sx * (A + 0.03), H[1], zz)), 0.024, 0.008)
            r0 = 0.028
            sp = []
            for aa in np.linspace(-90, 270, 14):
                rr = r0 * (1 - 0.72 * (aa + 90) / 360)
                sp.append((0.34 + rr * math.cos(math.radians(aa)), rr * math.sin(math.radians(aa)) + r0))
            scroll_pts.append((sx, [O3 + u * U3 + (zz + dz) * V3 + W3 * 0.0075 for u, dz in sp], W3))
        # ring handle: a lozenge plate with leaf ends, a staple, and a hand-forged ring hanging in it
        uh, zh = wL - 0.072, 0.5 * (Z0 + zt[-1]) + 0.03
        C = O3 + uh * U3 + zh * V3 + W3 * 0.0042
        out_ = [(0.0, 0.078), (0.008, 0.066), (0.0055, 0.056), (0.013, 0.044), (0.024, 0.020), (0.026, 0.0), (0.024, -0.020), (0.013, -0.044), (0.0055, -0.056), (0.008, -0.066), (0.0, -0.078)]
        pl = out_ + [(-a, b) for a, b in out_[-2:0:-1]]
        extrude(hd, pl, C, U3, V3, W3, 0.0, 0.0042)
        for a_, b_ in ((0.0, 0.052), (0.0, -0.052), (0.0165, 0.0), (-0.0165, 0.0)):
            rivet(hd, C + a_ * U3 + b_ * V3 + W3 * 0.0040, W3, 0.0042, 10)
        st_ = [C + W3 * 0.002 + V3 * 0.0105, C + W3 * 0.018 + V3 * 0.0105, C + W3 * 0.0265 + V3 * 0.0070, C + W3 * 0.0285, C + W3 * 0.0265 - V3 * 0.0070, C + W3 * 0.018 - V3 * 0.0105, C + W3 * 0.002 - V3 * 0.0105]
        tube(hd, spline3(st_, 26), 0.0040, 10)
        rr_, tilt = 0.034, 0.20                                                        # the ring hangs from the staple and leans back on the plate
        dn = unit(-V3 * math.cos(tilt) - W3 * math.sin(tilt))
        rc_ = C + W3 * 0.0240 + dn * (rr_ - 0.0010)
        th = np.linspace(0, 2 * math.pi, 49)[:-1]
        Pr = np.array([rc_ + rr_ * (math.cos(a_) * U3 - math.sin(a_) * dn) for a_ in th])
        rad = 0.0046 + 0.0017 * np.clip(-np.sin(th), 0, 1) ** 2
        fr_n = unit(np.cross(U3, dn))
        V_ = [p + r_ * (math.cos(q) * unit(p - rc_) + math.sin(q) * fr_n) for p, r_ in zip(Pr, rad) for q in np.linspace(0, 2 * math.pi, 11)[:-1]]
        hd.add(np.array(V_), [[i * 10 + j, i * 10 + (j + 1) % 10, ((i + 1) % 48) * 10 + (j + 1) % 10, ((i + 1) % 48) * 10 + j] for i in range(48) for j in range(10)])
        low = np.array(V_) @ W3
        say(f"FURNACE door {'left' if sx < 0 else 'right'}: open {math.degrees(theta):.0f} deg, free edge at ({(O3 + wL * U3)[0]:.3f}, {(O3 + wL * U3)[1]:.3f}); ring handle to its plate: gap {low.min() - float((C + W3 * 0.0042) @ W3):.4f}, "
              f"ring to staple: gap {0.0240 - 0.018 - 0.0046:.4f} (hangs in it)")
    o1, o2, o3 = emit(mb, "Doors", MT["iron"], stone=False, sharp=40.0), emit(inn, "DoorsInner", MT["iron"], stone=False, sharp=40.0), emit(hd, "DoorHandles", MT["iron"], stone=False, sharp=45.0)
    heat_attr(o1, lambda P: 0.10 + 0.0 * P[:, 0])
    heat_attr(o2, lambda P: 0.50 + 0.60 * fbm(P[:, 1] * 4, P[:, 0] * 4 + 2, P[:, 2] * 4, 3) * np.clip(1.5 - (P[:, 2] - HZ) / 0.8, 0.3, 1.2))
    heat_attr(o3, lambda P: 0.0 * P[:, 0])
    out = [o1, o2, o3]
    for k, (sx, pts, W3) in enumerate(scroll_pts):
        sc = wbar(f"HingeScroll{k}", pts, (0.016, 0.006), False, 0.45, up=W3)
        for ob in sc:
            ob.data.materials.clear()
            ob.data.materials.append(MT["iron"])
        out += sc
    return out


def b_andirons(rnd, MT):
    """Forged firedogs: a square standard, twisted at mid height, on splayed feet, with wrapped collars, ending in a ram's-horn scroll."""
    mb = MB("Andirons")
    for sx in (-1, 1):
        x, y = sx * 0.41, -1.20
        z0 = HZ
        tube(mb, dense([(x, y, z0 + 0.060), (x, y, z0 + 0.160)], 0.004, 0.0), 0.0128, sec=SQ, up=(1, 0, 0))
        tw = dense([(x, y, z0 + 0.158), (x, y, z0 + 0.300)], 0.0025, 0.0)
        tube(mb, tw, 0.0115 + 0.0012 * np.sin(np.linspace(0, math.pi, len(tw))), sec=SQ, up=(1, 0, 0), twist=1.5 * sx)
        tube(mb, dense([(x, y, z0 + 0.298), (x, y, z0 + 0.385)], 0.004, 0.0), 0.0108, sec=SQ, up=(1, 0, 0))
        for zc, h_, r_ in ((0.158, 0.015, 0.0185), (0.300, 0.015, 0.0178), (0.372, 0.010, 0.0150)):                                     # collars wrapped on hot, with a lap
            for q, rr in ((-h_ / 2, r_ * 0.86), (0.0, r_), (h_ / 2, r_ * 0.86)):
                tube(mb, [(x, y, z0 + zc + q - h_ * 0.27), (x, y, z0 + zc + q + h_ * 0.27)], rr, sec=SQ, up=(1, 0, 0))
            block(mb, (x - r_ * 0.5, x + r_ * 0.15, y - r_ - 0.0025, y - r_ + 0.002, z0 + zc - h_ * 0.7, z0 + zc + h_ * 0.7), rnd, 0.001)
        for e in (-1, 1):                                                                # the head: the bar split and rolled outward into two horns
            c = [(x, y, z0 + 0.378), (x + e * 0.008, y, z0 + 0.405), (x + e * 0.030, y - 0.002, z0 + 0.430)]
            cx_, cz_, r0 = x + e * 0.0375, z0 + 0.4045, 0.0265
            for a in np.linspace(100, -330, 22):
                q = (100 - a) / 430
                rr = r0 * (1 - 0.70 * q)
                c.append((cx_ + e * rr * math.cos(math.radians(a)), y - 0.002 - 0.004 * q, cz_ + rr * math.sin(math.radians(a))))
            S = spline3(c, 90)
            tube(mb, S, np.linspace(0.0094, 0.0046, 90), sec=[(a * 0.72, b * 1.05) for a, b in SQ], up=(0, 1, 0))
        for e in (-1, 1):                                                                # splayed feet with flattened toes
            S = spline3([(x, y, z0 + 0.072), (x + e * 0.020, y - 0.006, z0 + 0.070), (x + e * 0.046, y - 0.014, z0 + 0.045), (x + e * 0.060, y - 0.020, z0 + 0.016), (x + e * 0.072, y - 0.024, z0 + 0.0075), (x + e * 0.088, y - 0.028, z0 + 0.0075)], 40)
            S[:, 0] = np.clip(S[:, 0], -A + 0.012, A - 0.012)
            tube(mb, S, np.interp(np.linspace(0, 1, 40), (0, 0.6, 0.85, 1), (0.0125, 0.0100, 0.0082, 0.0078)), sec=SQ, up=(0, 1, 0))
        lathe(mb, (x, -0.675, HZ + 0.074), (0, 0, 1), [(0, 0), (0.014, 0), (0.0125, 0.12), (0.013, 0.14), (0, 0.143)], 12)
        bar_box(mb, (x, -1.205, HZ + 0.092), (x, -0.66, HZ + 0.092), 0.024, 0.036, (0, 0, 1))
        for y_ in (-0.685,):
            bar_box(mb, (x, y_, HZ - 0.001), (x, y_, HZ + 0.078), 0.026, 0.026, (0, 1, 0))
    ob = sculpt(mb, "Andirons", MT["iron_carved"], 0.00125, smooth=1, weather=0.0003, ham=0.00075, stone=False, heat=0.65)
    say(f"FURNACE andirons: feet stand at z={HZ:.3f} on the hearth (gap 0.000 +- 0.001), head at z={HZ + 0.435:.3f}; outermost toe |x|={A - 0.012 + 0.008:.3f} (cheek {A})")
    return [ob]


def b_fireback(rnd, MT):
    """The fireback: a cast-iron plate with a rope border carrying the arms of the house in low relief, blistered by fire."""
    z0 = HZ + 0.012
    mb = MB("Fireback")
    xs = np.linspace(-0.40, 0.40, 60)
    top = np.array([min(arch_z(-0.075, x), 1.0) for x in xs])
    poly = [(-0.40, z0)] + list(zip(xs, top)) + [(0.40, z0)]
    extrude(mb, poly, (0, -0.545, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0), 0.0, 0.016)
    p3 = np.array([(u, -0.561, z) for u, z in poly])
    cen = p3.mean(0)
    N = mitre(p3, (0, 1, 0), inside=cen, closed=True)
    ring = dense([tuple(p) for p in (p3 - 0.016 * N)] + [tuple((p3 - 0.016 * N)[0])], 0.006, 0.012)[:-1]
    sweep(mb, ring, mitre(ring, (0, 1, 0), inside=cen, closed=True), (0, -1, 0), [(-0.010, -0.002), (-0.010, 0.006), (-0.006, 0.010), (0.006, 0.010), (0.010, 0.006), (0.010, -0.002)], closed=True, chip=0)
    rp = dense([tuple(p) for p in (p3 - 0.040 * N)] + [tuple((p3 - 0.040 * N)[0])], 0.003, 0.0)
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(rp, axis=0), axis=1))))
    Nr = mitre(rp[:-1], (0, 1, 0), inside=cen, closed=True)
    Nr = np.vstack([Nr, Nr[:1]])
    for ph in (0.0, math.pi):                                                          # a two-strand rope
        a = s / 0.040 * 2 * math.pi + ph
        tube(mb, rp + Nr * (0.0052 * np.cos(a))[:, None] + np.array((0, -1.0, 0)) * (0.003 + 0.0045 * np.sin(a))[:, None], 0.0062, 8)
    k, zc = 0.76, 0.700
    O, ex, t, n = np.array((0, -0.5605, zc)), np.array((1.0, 0, 0)), np.array((0, 0, 1.0)), np.array((0, -1.0, 0))

    def Pt(u, v, e):
        u, v, e = (np.asarray(a, float)[:, None] for a in (u, v, e))
        return O + ex * u * k + t * v * k + n * e * k
    arms_parts(mb, Pt, es=0.52, du=0.0016, seed=3, lo=-0.010)
    ob = sculpt(mb, "Fireback", MT["iron_carved"], 0.0019, smooth=2, weather=0.0010, stone=False, heat=0.45, drop=lambda P: P[:, 1] > -0.550)
    say(f"FURNACE fireback: foot at z={z0:.3f} (hearth {HZ}), back at y=-0.545 against the firebricks; top of the cast arms z={zc + 0.385 * k:.3f}, plate top 1.000")
    return [ob]


def b_firebox_iron(rnd, MT):
    """Grate, crane and kettle (the andirons and the fireback are b_andirons and b_fireback)."""
    mb = MB("Firebox")
    # low grate: cross bars under the logs, carried by the andiron rails
    for y in (-0.70, -0.82, -0.94, -1.06, -1.18):
        bar_box(mb, (-0.41, y, HZ + 0.011), (0.41, y, HZ + 0.011), 0.016, 0.020, (0, 0, 1))
    # crane: a post fixed to the right cheek by two straps, an arm, a brace
    px, py = 0.468, -0.74
    rod(mb, (px, py, HZ + 0.03), (px, py, 0.88), 0.0125, 12)
    for zz in (HZ + 0.06, 0.84):
        bar_box(mb, (px, py, zz), (A + 0.03, py, zz), 0.024, 0.008, (0, 0, 1))
    ar = [(px, py, 0.80), (0.25, -0.80, 0.80)]
    rod(mb, ar[0], ar[1], 0.0085)
    rod(mb, (px, py, 0.60), (0.30, -0.78, 0.785), 0.006)
    ring3(mb, (0.25, -0.80, 0.80), (0, 1, 0), 0.016, 0.0045, 8, 14)
    out = [heat_attr(emit(mb, "Firebox", MT["iron"], stone=False, sharp=40.0), lambda P: 0.7 + 0.0 * P[:, 0])]
    # kettle on an S hook
    kb = MB("Kettle")
    kx, ky, kz = 0.25, -0.80, 0.585
    bd = [(0, 0), (0.058, 0.0), (0.064, 0.0015), (0.078, 0.010), (0.0875, 0.026), (0.0920, 0.046), (0.0915, 0.066), (0.0870, 0.086), (0.0780, 0.103), (0.0680, 0.113), (0.0640, 0.1150), (0.0635, 0.1185), (0.0, 0.1185)]
    lathe(kb, (kx, ky, kz), (0, 0, 1), [tuple(p) for p in np.vstack([bd[:1], np.maximum(spline3(bd[1:-1], 46), 0), bd[-1:]])], 72)
    v = kb.V[-1]                                                               # beaten by hand and dented by use
    dn = np.array((v[:, 0] - kx, v[:, 1] - ky, np.zeros(len(v)))).T
    kb.V[-1] = v + dn * (0.050 * (fbm(v[:, 0] * 24, v[:, 1] * 24, v[:, 2] * 24, 2) - 0.5) + 0.012 * (fbm(v[:, 0] * 95, v[:, 1] * 95, v[:, 2] * 95, 1) - 0.5))[:, None]
    lathe(kb, (kx, ky, kz + 0.117), (0, 0, 1), [(0, 0), (0.0655, 0), (0.0670, 0.0015), (0.0655, 0.0035), (0.058, 0.0050), (0.044, 0.0105), (0.024, 0.0155), (0.011, 0.0175), (0.0075, 0.0205), (0.0070, 0.0240), (0.0105, 0.0275), (0.0125, 0.0325), (0.0105, 0.0375), (0.005, 0.0400), (0, 0.0405)], 48)
    sp = spline3([(kx + 0.070, ky, kz + 0.034), (kx + 0.104, ky, kz + 0.046), (kx + 0.124, ky, kz + 0.074), (kx + 0.140, ky, kz + 0.104), (kx + 0.162, ky, kz + 0.116)], 40)
    tube(kb, sp, np.interp(np.linspace(0, 1, 40), (0, 0.3, 0.7, 0.95, 1.0), (0.0235, 0.0165, 0.0105, 0.0090, 0.0105)), 24)
    for sg in (-1, 1):                                                         # ears for the bail
        lathe(kb, (kx + sg * 0.0815, ky - 0.006, kz + 0.093), (0, 1, 0), [(0, 0), (0.0095, 0), (0.0105, 0.002), (0.0105, 0.010), (0.0095, 0.012), (0, 0.012)], 20)
    out.append(emit(kb, "Kettle", MT["kettle"], stone=False, sharp=40.0))
    hk = MB("KettleHook")
    rod(hk, (kx, ky, 0.806), (kx, ky, 0.772), 0.0035, 8)
    out.append(emit(hk, "KettleHook", MT["iron"], stone=False))
    out += wbar("KettleBail", [(kx - 0.088, ky, kz + 0.092), (kx - 0.06, ky, kz + 0.158), (kx, ky, kz + 0.188), (kx + 0.06, ky, kz + 0.158), (kx + 0.088, ky, kz + 0.092)],
                (0.008, 0.008), True, 1.0, sides=8)
    say("FURNACE kettle: bail top z=%.3f, hook from arm z=0.80 -> gap %.3f; kettle base %.3f above hearth, log tops about 0.45" % (kz + 0.188, 0.80 - 0.772, kz - HZ))
    return out


# ---------------------------------------------------------------------------------------------------------- the flue
def tube_rows(mb, rows_o, rows_i):
    """Thin-walled tube from rings (list of (sides, 3) arrays): outside rows, inside rows."""
    n, s = len(rows_o), len(rows_o[0])
    V = np.concatenate([np.concatenate(rows_o), np.concatenate(rows_i)])
    F = []
    off = n * s
    for i in range(n - 1):
        for j in range(s):
            j2 = (j + 1) % s
            F.append([i * s + j, (i + 1) * s + j, (i + 1) * s + j2, i * s + j2])
            F.append([off + i * s + j2, off + (i + 1) * s + j2, off + (i + 1) * s + j, off + i * s + j])
    for i in (0, n - 1):
        for j in range(s):
            j2 = (j + 1) % s
            F.append([i * s + j, i * s + j2, off + i * s + j2, off + i * s + j])
    mb.add(V, F, 0.5)


def b_flue(rnd, MT):
    """Riveted sheet-iron flue: stone collar, bolted flange, two sections with lap seams, slip collars, a damper with a brass lever and quadrant,
    a pressure gauge, wall brackets, a gored elbow, and a flange plate bolted to the wall."""
    mb = MB("Flue")
    gm = MB("FlueBrass")
    cx, cy = 0.0, FLUE_Y
    r = FLUE_R
    th = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    zb0, zb1 = HUZ1 + 0.124 + 0.056, 3.99          # from the top of the stone collar to the start of the bend

    def straight(z0, z1, rr=r, wall=0.003):
        tube_rows(mb, [np.stack([cx + rr * np.cos(th), cy + rr * np.sin(th), np.full(40, z)], 1) for z in (z0, z1)],
                  [np.stack([cx + (rr - wall) * np.cos(th), cy + (rr - wall) * np.sin(th), np.full(40, z)], 1) for z in (z0, z1)])
    straight(zb0 - 0.01, 3.70)
    straight(3.70, zb1)
    # flange on the stone collar: iron ring with bolts
    lathe_loop(mb, (cx, cy, zb0 - 0.004), (0, 0, 1), [(r + 0.002, 0), (0.290, 0), (0.290, 0.026), (0.262, 0.034), (0.226, 0.040), (r + 0.002, 0.040)], 40)
    for i in range(12):
        a = 2 * math.pi * (i + 0.5) / 12
        lathe(mb, (cx + 0.262 * math.cos(a), cy + 0.262 * math.sin(a), zb0 + 0.029), (0, 0, 1), [(0, 0), (0.0125, 0), (0.0125, 0.010), (0.009, 0.0125), (0, 0.0125)], 6, 0.5)
    # slip collar at the joint, riveted; damper sleeve lower down
    for (z0, z1, rr, nriv) in ((3.665, 3.745, r + 0.012, 18), (3.585, 3.695, r + 0.020, 20)):
        lathe_loop(mb, (cx, cy, z0), (0, 0, 1), [(r, 0), (rr, 0.006), (rr, z1 - z0 - 0.006), (r, z1 - z0)], 40)
    for z, rr, nriv in ((3.675, r + 0.012, 18), (3.735, r + 0.012, 18), (3.596, r + 0.020, 20), (3.684, r + 0.020, 20)):
        for i in range(nriv):
            a = 2 * math.pi * (i + 0.5 * (z > 3.7)) / nriv
            rivet(mb, (cx + rr * math.cos(a), cy + rr * math.sin(a), z), (math.cos(a), math.sin(a), 0), 0.0045)
    # lap seams with rivets
    for (phi, z0, z1) in ((math.radians(215), zb0, 3.66), (math.radians(325), 3.75, zb1)):
        pn = np.array((math.cos(phi), math.sin(phi), 0.0))
        tang = np.array((-math.sin(phi), math.cos(phi), 0.0))
        base = np.array((cx, cy, 0)) + pn * (r - 0.001)
        pth = np.array([base + np.array((0, 0, z0)), base + np.array((0, 0, z1))])
        sweep(mb, pth, mitre(pth, pn), pn, [(-0.016, -0.001), (-0.016, 0.0025), (-0.012, 0.0035), (0.012, 0.0035), (0.016, 0.0025), (0.016, -0.001)], tone=0.5, chip=0.0006, seed=80)
        for z in np.arange(z0 + 0.025, z1 - 0.01, 0.042):
            for sgn in (-1, 1):
                rivet(mb, base + pn * 0.0035 + tang * sgn * 0.011 + np.array((0, 0, z)), pn, 0.0042, 6)
    # damper: spindle through the pipe, quadrant plate on studs, brass lever
    zd = 3.64
    rod(mb, (cx - 0.25, cy, zd), (cx + 0.312, cy, zd), 0.0085, 10)
    lathe(mb, (cx - 0.258, cy, zd), (1, 0, 0), [(0, 0), (0.017, 0), (0.017, 0.006), (0, 0.006)], 10)
    qa = [math.radians(a) for a in np.linspace(-55, 25, 14)]
    quad = [(cy - 0.05 * math.cos(a), zd + 0.05 * math.sin(a)) for a in qa] + [(cy - 0.115 * math.cos(a), zd + 0.115 * math.sin(a)) for a in qa[::-1]]
    extrude(mb, quad, (0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), cx + 0.282, cx + 0.286)
    for a in (math.radians(-40), math.radians(10)):
        y0, z0 = cy - 0.08 * math.cos(a), zd + 0.08 * math.sin(a)
        xs = math.sqrt(max((r + 0.020) ** 2 - (y0 - cy) ** 2, 0)) if abs(y0 - cy) < r + 0.02 else 0.0
        rod(mb, (cx + xs - 0.004, y0, z0), (cx + 0.287, y0, z0), 0.0055, 8)
    for k in range(7):
        a = math.radians(-55 + 80 * k / 6)
        bar_box(mb, (cx + 0.286, cy - 0.113 * math.cos(a), zd + 0.113 * math.sin(a)), (cx + 0.292, cy - 0.121 * math.cos(a), zd + 0.121 * math.sin(a)), 0.004, 0.003, (1, 0, 0))
    la = math.radians(-18)
    d = np.array((0.0, -math.cos(la), math.sin(la)))
    bar_box(mb, (cx + 0.302, cy, zd), (cx + 0.302, cy + d[1] * 0.10, zd + d[2] * 0.10), 0.022, 0.007, (1, 0, 0))
    lathe(gm, (cx + 0.302, cy + d[1] * 0.095, zd + d[2] * 0.095), d, [(0, 0), (0.008, 0), (0.012, 0.012), (0.011, 0.030), (0.020, 0.050), (0.021, 0.066), (0.013, 0.082), (0.004, 0.092), (0, 0.094)], 18)
    # gauge on a nipple at the front of the pipe
    gz, gy = 3.84, cy - r
    rod(mb, (0, gy + 0.004, gz), (0, gy - 0.055, gz), 0.012, 12)
    lathe(gm, (0, gy - 0.052, gz), (0, -1, 0), [(0, 0), (0.060, 0), (0.063, 0.004), (0.063, 0.028), (0.0, 0.030)], 36)
    lathe_loop(gm, (0, gy - 0.080, gz), (0, -1, 0), [(0.056, 0.0), (0.067, 0.0), (0.070, 0.006), (0.070, 0.016), (0.066, 0.022), (0.056, 0.018)], 36)
    gd = MB("GaugeDial")
    lathe(gd, (0, gy - 0.0795, gz), (0, -1, 0), [(0, 0), (0.0575, 0), (0.0575, 0.003), (0, 0.003)], 36)
    gi = MB("GaugeInk")
    for i in range(33):
        a = math.radians(-120 + 240 * i / 32)
        big = i % 4 == 0
        rr0, rr1 = (0.040 if big else 0.046), 0.053
        P0 = np.array((rr0 * math.sin(a), 0, rr0 * math.cos(a)))
        P1 = np.array((rr1 * math.sin(a), 0, rr1 * math.cos(a)))
        bar_box(gi, np.array((0, gy - 0.0835, gz)) + P0, np.array((0, gy - 0.0835, gz)) + P1, 0.0035 if big else 0.0022, 0.0015, (0, 1, 0), b=0.0003)
    na = math.radians(63)
    bar_box(gi, np.array((0, gy - 0.0845, gz)) - 0.012 * np.array((math.sin(na), 0, math.cos(na))), np.array((0, gy - 0.0845, gz)) + 0.050 * np.array((math.sin(na), 0, math.cos(na))), 0.004, 0.0012, (0, 1, 0), b=0.0003)
    lathe(gi, (0, gy - 0.0842, gz), (0, -1, 0), [(0, 0), (0.007, 0), (0.005, 0.004), (0, 0.005)], 12)
    gr = MB("GaugeRed")
    for i in range(7):
        a = math.radians(70 + 35 * i / 6)
        P0 = np.array((0.032 * math.sin(a), 0, 0.032 * math.cos(a)))
        P1 = np.array((0.038 * math.sin(a), 0, 0.038 * math.cos(a)))
        bar_box(gr, np.array((0, gy - 0.0833, gz)) + P0, np.array((0, gy - 0.0833, gz)) + P1, 0.006, 0.0012, (0, 1, 0), b=0.0003)
    gg = MB("GaugeGlass")
    lathe(gg, (0, gy - 0.0875, gz), (0, -1, 0), [(0, 0.0045), (0.030, 0.0042), (0.052, 0.0028), (0.058, 0.0), (0.058, -0.0008), (0.0, -0.0008)], 36)
    # wall brackets: a strap round the pipe, an arm to a plate bolted to the wall
    for zz in (3.60, 3.87):
        lathe_loop(mb, (cx, cy, zz - 0.02), (0, 0, 1), [(r + 0.002, 0), (r + 0.011, 0.002), (r + 0.011, 0.038), (r + 0.002, 0.040)], 40)
        bar_box(mb, (cx, cy + r + 0.005, zz), (cx, 0.03, zz), 0.04, 0.008, (0, 0, 1))
        bar_box(mb, (cx - 0.05, 0.016, zz), (cx + 0.05, 0.016, zz), 0.10, 0.026, (0, 0, 1))
        bar_box(mb, (cx - 0.05, 0.016, zz - 0.05), (cx + 0.05, 0.016, zz - 0.05), 0.026, 0.10, (0, 0, 1)) if False else None
        for sx in (-0.035, 0.035):
            for sz in (-0.035, 0.035):
                lathe(mb, (cx + sx, 0.004, zz + sz), (0, -1, 0), [(0, 0), (0.0095, 0), (0.0095, 0.006), (0.0065, 0.009), (0, 0.009)], 6)
        rivet(mb, (cx, cy - r - 0.011, zz), (0, -1, 0), 0.0045)
    # elbow: five gores
    RB = 0.26
    n = 6
    thv = np.linspace(0, math.pi / 2, n)
    dth = thv[1] - thv[0]
    rows_o, rows_i = [], []
    for i, t_ in enumerate(thv):
        P = np.array((cx, cy + RB - RB * math.cos(t_), zb1 + RB * math.sin(t_)))
        T = np.array((0.0, math.sin(t_), math.cos(t_)))
        v = np.array((0.0, math.cos(t_), -math.sin(t_)))
        u = np.array((1.0, 0.0, 0.0))
        k = 1.0 if i in (0, n - 1) else 1.0 / math.cos(dth / 2)
        rows_o.append(np.array([P + r * (math.cos(a) * u + math.sin(a) * v * k) for a in th]))
        rows_i.append(np.array([P + (r - 0.003) * (math.cos(a) * u + math.sin(a) * v * k) for a in th]))
    tube_rows(mb, rows_o, rows_i)
    for i in range(1, n - 1):
        t_ = thv[i]
        P = np.array((cx, cy + RB - RB * math.cos(t_), zb1 + RB * math.sin(t_)))
        T = np.array((0.0, math.sin(t_), math.cos(t_)))
        v = np.array((0.0, math.cos(t_), -math.sin(t_)))
        for j in range(24):
            a = 2 * math.pi * (j + 0.5) / 24
            rivet(mb, P + (r + 0.0) * (math.cos(a) * np.array((1.0, 0, 0)) + math.sin(a) * v / math.cos(dth / 2)), math.cos(a) * np.array((1.0, 0, 0)) + math.sin(a) * v, 0.0042, 6)
    # horizontal run to the wall: flange joint, pipe, plate with bolts and a collar ring
    yh = cy + RB
    zh = zb1 + RB
    def horiz(y0, y1, rr=r, wall=0.003):
        tube_rows(mb, [np.stack([cx + rr * np.cos(th), np.full(40, y), zh + rr * np.sin(th)], 1) for y in (y0, y1)],
                  [np.stack([cx + (rr - wall) * np.cos(th), np.full(40, y), zh + (rr - wall) * np.sin(th)], 1) for y in (y0, y1)])
    horiz(yh - 0.001, 0.10)
    lathe_loop(mb, (cx, yh - 0.003, zh), (0, 1, 0), [(r + 0.002, 0), (0.275, 0), (0.275, 0.026), (0.245, 0.034), (0.22, 0.040), (r + 0.002, 0.040)], 40)
    for i in range(12):
        a = 2 * math.pi * (i + 0.5) / 12
        lathe(mb, (cx + 0.252 * math.cos(a), yh + 0.034, zh + 0.252 * math.sin(a)), (0, 1, 0), [(0, 0), (0.0125, 0), (0.0125, 0.010), (0.009, 0.0125), (0, 0.0125)], 6)
    lathe_loop(mb, (cx, -0.012, zh), (0, 1, 0), [(0.0, 0.0)] if False else [(r + 0.002, 0), (0.31, 0), (0.31, 0.034), (0.28, 0.042), (r + 0.002, 0.042)], 44)
    lathe_loop(mb, (cx, -0.030, zh), (0, 1, 0), [(r - 0.004, 0), (0.24, 0), (0.24, 0.020), (0.226, 0.028), (r - 0.004, 0.028)], 40)
    for i in range(10):
        a = 2 * math.pi * i / 10
        lathe(mb, (cx + 0.285 * math.cos(a), -0.014, zh + 0.285 * math.sin(a)), (0, -1, 0), [(0, 0), (0.0125, 0), (0.0125, 0.008), (0.009, 0.011), (0, 0.011)], 6)
    out = [emit(mb, "Flue", MT["flue"], stone=False, sharp=38.0), emit(gm, "FlueBrass", MT["brass"], stone=False, sharp=40.0), emit(gd, "GaugeDial", MT["dial"], stone=False),
           emit(gi, "GaugeInk", MT["ink"], stone=False), emit(gr, "GaugeRed", MT["red"], stone=False), emit(gg, "GaugeGlass", MT["glass"], stone=False)]
    say(f"FURNACE flue: vertical axis y={cy}, bend centre z={zb1}, horizontal run z={zh:.3f} into the wall; top of pipe at wall z={zh + r:.3f} (gallery braces start at 4.2 at the wall, x about 0.31)")
    return out


# ---------------------------------------------------------------------------------------------------------- floor props
def b_stand(rnd, MT):
    """Companion set: a tripod stand with three arms carrying poker, tongs and shovel."""
    sx0, sy0 = 1.14, -0.80
    mb = MB("Stand")
    for k in range(3):
        a = math.radians(90 + 120 * k)
        d = np.array((math.cos(a), math.sin(a), 0.0))
        bar_box(mb, (sx0, sy0, 0.0) , (sx0 + d[0] * 0.17, sy0 + d[1] * 0.17, 0.0), 0.022, 0.014, (0, 0, 1)) if False else None
        bar_box(mb, (sx0, sy0, FLZ + 0.014), (sx0 + d[0] * 0.17, sy0 + d[1] * 0.17, FLZ + 0.014), 0.022, 0.014, (0, 0, 1))
        lathe(mb, (sx0 + d[0] * 0.17, sy0 + d[1] * 0.17, FLZ + 0.002), (0, 0, 1), [(0, 0), (0.016, 0), (0.016, 0.02), (0, 0.025)], 10)
    rod(mb, (sx0, sy0, FLZ + 0.01), (sx0, sy0, 0.80), 0.011, 12)
    lathe(mb, (sx0, sy0, 0.78), (0, 0, 1), [(0, 0), (0.016, 0), (0.016, 0.018), (0.026, 0.034), (0.004, 0.06), (0, 0.062)], 14)
    arms = []
    for k, ang in enumerate((90, 210, 330)):
        a = math.radians(ang)
        d = np.array((math.cos(a), math.sin(a), 0.0))
        tip = np.array((sx0, sy0, 0.76)) + d * 0.105
        rod(mb, (sx0, sy0, 0.76), tuple(tip), 0.0055, 8)
        lathe(mb, tip + np.array((0, 0, 0.0)), (0, 0, 1), [(0, 0), (0.0075, 0), (0.0075, 0.014), (0, 0.016)], 8)
        arms.append((tip, d))
    # poker: round bar with a ring handle over its hook and a hammered point
    tip, d = arms[0]
    ring3(mb, tip, d, 0.0145, 0.0042, 8, 16)
    rod(mb, tip + np.array((0, 0, -0.0145)), tip + np.array((0, 0, -0.62)), 0.0062, 8)
    lathe(mb, tip + np.array((0, 0, -0.62)), (0, 0, -1), [(0, 0), (0.0062, 0), (0.0035, 0.03), (0, 0.045)], 8)
    # tongs
    tip, d = arms[1]
    side = np.array((-d[1], d[0], 0.0))
    ring3(mb, tip, d, 0.0145, 0.0042, 8, 16)
    zt0 = tip[2] - 0.0145
    for sg in (-1, 1):
        pts = [tip + np.array((0, 0, -0.0145)) + side * sg * 0.004, tip + np.array((0, 0, -0.10)) + side * sg * 0.005, tip + np.array((0, 0, -0.30)) + side * sg * 0.026,
               tip + np.array((0, 0, -0.50)) + side * sg * 0.030, tip + np.array((0, 0, -0.60)) + side * sg * 0.008]
        for a_, b_ in zip(pts[:-1], pts[1:]):
            bar_box(mb, a_, b_, 0.011, 0.006, tuple(d))
    lathe(mb, tip + np.array((0, 0, -0.10)) - side * 0.011, side, [(0, 0), (0.007, 0), (0.007, 0.022), (0, 0.022)], 10)
    # shovel
    tip, d = arms[2]
    side = np.array((-d[1], d[0], 0.0))
    ring3(mb, tip, d, 0.0145, 0.0042, 8, 16)
    rod(mb, tip + np.array((0, 0, -0.0145)), tip + np.array((0, 0, -0.40)), 0.0065, 8)
    blade = [(-0.045, 0.0), (-0.055, -0.07), (-0.05, -0.15), (0.0, -0.17), (0.05, -0.15), (0.055, -0.07), (0.045, 0.0)]
    extrude(mb, blade, tip + np.array((0, 0, -0.40)), side, (0, 0, 1), d, -0.0015, 0.0015)
    say("FURNACE stand: tools hang on arm tips, lowest point (poker tip) %.3f above floor" % (tip[2] - 0.62 - 0.045 - FLZ))
    return [emit(mb, "Stand", MT["iron"], stone=False, sharp=40.0)]


def b_scuttle(rnd, MT):
    mb = MB("Scuttle")
    sx0, sy0 = -1.22, -1.62
    lathe(mb, (sx0, sy0, FLZ), (0, 0, 1), [(0, 0), (0.10, 0), (0.125, 0.022), (0.17, 0.20), (0.182, 0.262), (0.174, 0.268), (0.162, 0.258), (0.118, 0.045), (0, 0.034)], 32)
    ring3(mb, (sx0, sy0, FLZ + 0.265), (0, 0, 1), 0.178, 0.0055, 8, 40)
    lathe(mb, (sx0, sy0, FLZ), (0, 0, 1), [(0.088, -0.002), (0.108, -0.002), (0.108, 0.014), (0.088, 0.014)] if False else [(0, 0), (0.0, 0)], 4) if False else None
    for sg in (-1, 1):
        lathe(mb, (sx0 + sg * 0.172, sy0, FLZ + 0.245), (sg, 0, 0), [(0, 0), (0.012, 0), (0.012, 0.012), (0.005, 0.018), (0, 0.02)], 10)
    out = [emit(mb, "Scuttle", MT["iron"], stone=False, sharp=40.0)]
    cl = MB("Coal")
    for i in range(18):
        a, rr = rnd.uniform(0, 6.28), rnd.uniform(0, 0.125) ** 1.0
        r = rnd.uniform(0.022, 0.04)
        ellipsoid(cl, (sx0 + rr * math.cos(a), sy0 + rr * math.sin(a), FLZ + 0.20 + r * 0.45 + 0.03 * (1 - rr / 0.13)), (r * 1.2, r, r * 0.8), rot_z(rnd.uniform(0, 6.28)), 7, 5, 0.5)
    for i in range(4):
        r = rnd.uniform(0.015, 0.025)
        ellipsoid(cl, (sx0 + rnd.uniform(0.2, 0.3), sy0 + rnd.uniform(-0.15, 0.15), FLZ + r * 0.6), (r * 1.2, r, r * 0.75), rot_z(rnd.uniform(0, 6.28)), 7, 5, 0.5)
    out.append(emit(cl, "Coal", MT["coal"], stone=False))
    out += wbar("ScuttleHandle", [(sx0 - 0.172, sy0, FLZ + 0.245), (sx0 - 0.16, sy0, FLZ + 0.37), (sx0, sy0, FLZ + 0.43), (sx0 + 0.16, sy0, FLZ + 0.37), (sx0 + 0.172, sy0, FLZ + 0.245)],
                (0.01, 0.01), True, 1.0, sides=8)
    return out


def b_bellows(rnd, MT):
    """Bellows leaning against the left cheek of the plinth and body, standing on the floor on the tail edge."""
    wb = MB("BellowsBoards")
    gu = MB("BellowsLeather")
    ir = MB("BellowsIron")
    ang = math.radians(23)
    ey = np.array((math.sin(ang), 0.0, math.cos(ang)))
    ez = np.array((-math.cos(ang), 0.0, math.sin(ang)))
    ex = np.array((0.0, -1.0, 0.0))
    Ox = -XL - (0.58 * math.sin(ang) + 0.045 * math.cos(ang)) - 0.0
    Ob = np.array((Ox, -0.78, 0.045 * math.sin(ang) + FLZ + 0.014))
    tail = [(-0.16 * math.cos(a), 0.16 + 0.16 * math.sin(a)) for a in np.radians(np.linspace(0, -180, 18))]
    outline = [(0.16 * math.cos(math.radians(a)), 0.16 + 0.16 * math.sin(math.radians(a))) for a in np.linspace(180, 360, 18)] + [(0.034, 0.58), (-0.034, 0.58)]
    outline = [(x, y) for x, y in outline]
    for zc in (-0.036, 0.036):
        extrude(wb, outline, Ob, ex, ey, ez, zc - 0.009, zc + 0.009, 0.5)
    pth = np.array([Ob + ex * x + ey * y for x, y in outline])
    N = mitre(pth, ez, inside=Ob + ey * 0.25, closed=True)
    prof = [(0.0, -0.027), (0.011, -0.016), (0.0, -0.004), (0.012, 0.007), (0.0, 0.018), (0.011, 0.027), (0.007, 0.027), (-0.004, 0.018), (0.005, 0.007), (-0.004, -0.004), (0.004, -0.016), (-0.004, -0.027)]
    sweep(gu, pth - 0.004 * N, N, ez, prof, closed=True, tone=0.5, chip=0.0, seed=90)
    for k in range(2):
        for sg in (-1, 1):
            rivet(wb, Ob + ex * sg * 0.1 + ey * (0.15 + 0.1 * k) + ez * (0.036 * (2 * k - 1) + (0.0095 if k else -0.0095)), ez * (1 if k else -1), 0.006)
    nz0 = Ob + ey * 0.58
    lathe(ir, nz0, ey, [(0, 0), (0.032, 0), (0.028, 0.02), (0.016, 0.10), (0.012, 0.17), (0.011, 0.178), (0, 0.18)], 16)
    bar_box(ir, Ob + ey * 0.17 + ez * 0.045 + ex * 0.0, Ob + ey * 0.17 + ez * 0.045 + ex * 0.0, 0.01, 0.01) if False else None
    out = [emit(wb, "BellowsBoards", MT["oak"], stone=False), emit(gu, "BellowsLeather", MT["leather"], stone=False), emit(ir, "BellowsIron", MT["iron"], stone=False)]
    rear_x = Ob[0] + 0.58 * ey[0] - 0.045 * ez[0]
    say(f"FURNACE bellows: rear face of the board end at x={rear_x:.3f} vs body side x={-XL}: gap {-XL - rear_x:.3f}; lowest point z={Ob[2] - 0.045 * ez[2] if False else Ob[2] - 0.045 * math.sin(ang) * 0 - 0.045 * ez[2]:.3f}")
    return out


def b_alembic(rnd, MT):
    """A beaten copper still on its trivet: cucurbit, lute of old verdigris at the joint, head, and a beak that grows out of the head."""
    ax, ay = 1.22, -1.40
    mb, vd = MB("Still"), MB("StillVerdigris")
    iron = MB("StillTrivet")
    for k in range(3):
        a = math.radians(30 + 120 * k)
        d = np.array((math.cos(a), math.sin(a), 0.0))
        rod(iron, (ax + d[0] * 0.10, ay + d[1] * 0.10, FLZ + 0.002), (ax + d[0] * 0.115, ay + d[1] * 0.115, 0.092), 0.009, 12)
    ring3(iron, (ax, ay, 0.088), (0, 0, 1), 0.114, 0.0075, 10, 56)
    zb = 0.09
    body = spline3([(0.004, 0.0), (0.050, 0.001), (0.084, 0.008), (0.115, 0.032), (0.133, 0.075), (0.127, 0.130), (0.098, 0.180), (0.068, 0.210), (0.056, 0.235)], 60)
    lathe(mb, (ax, ay, zb), (0, 0, 1), [(0, 0)] + [tuple(p) for p in body] + [(0.0, 0.235)], 72)
    head = spline3([(0.064, 0.0), (0.068, 0.010), (0.083, 0.036), (0.090, 0.062), (0.084, 0.092), (0.064, 0.122), (0.040, 0.142), (0.018, 0.153), (0.003, 0.156)], 50)
    lathe(mb, (ax, ay, zb + 0.228), (0, 0, 1), [(0, 0)] + [tuple(p) for p in head] + [(0.0, 0.156)], 72)
    for v in range(len(mb.V)):                                                  # hammer dints
        P = mb.V[v]
        dn = np.array((P[:, 0] - ax, P[:, 1] - ay, np.zeros(len(P)))).T
        mb.V[v] = P + dn * (0.030 * (fbm(P[:, 0] * 22, P[:, 1] * 22, P[:, 2] * 22, 2) - 0.5) + 0.014 * (fbm(P[:, 0] * 85, P[:, 1] * 85, P[:, 2] * 85, 1) - 0.5))[:, None]
    z1 = zb + 0.228 + 0.104
    bk = spline3([(ax - 0.050, ay, z1 - 0.004), (ax - 0.100, ay, z1 + 0.018), (ax - 0.165, ay, z1 + 0.006), (ax - 0.230, ay, z1 - 0.060), (ax - 0.275, ay, z1 - 0.150), (ax - 0.300, ay, z1 - 0.225)], 60)
    tube(mb, bk, np.interp(np.linspace(0, 1, 60), (0, 0.15, 0.9, 1), (0.026, 0.0205, 0.0085, 0.0090)), 24)
    ring3(mb, (ax, ay, zb + 0.231), (0, 0, 1), 0.066, 0.006, 10, 56)
    ring3(vd, (ax, ay, zb + 0.223), (0, 0, 1), 0.0625, 0.0050, 10, 56)
    for i in range(9):                                                          # rivets of the beak's collar
        a = 2 * math.pi * i / 9
        t = tangents(bk)[12]
        u, v, _ = frame_uv(t)
        rivet(mb, bk[12] + 0.0200 * (math.cos(a) * u + math.sin(a) * v), math.cos(a) * u + math.sin(a) * v, 0.0030, 8)
    say(f"FURNACE still: beak rooted {0.0865 - 0.050:.3f} m inside the head (gap 0), body sits in the trivet ring (z 0.088), beak tip at ({ax - 0.300:.3f}, {ay:.3f}, {z1 - 0.225:.3f})")
    return [emit(mb, "Still", MT["oldcopper"], stone=False, sharp=50.0), emit(vd, "StillBand", MT["verdi"], stone=False), emit(iron, "StillTrivet", MT["iron"], stone=False)]


# ---------------------------------------------------------------------------------------------------------- the dressing of the mantel
def skull_field(P):
    """Distance field of a human cranium without the jaw, standing on its upper teeth: face toward -y, 13.5 cm wide, 17.5 cm long."""
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    Q = np.stack([x, y, z], -1)
    d = sd_ell(Q, (0, 0.028, 0.085), (0.0665, 0.084, 0.0600))
    d = smin(d, sd_ell(Q, (0, 0.024, 0.098), (0.047, 0.066, 0.0510)), 0.016)                         # the crown
    d = smin(d, sd_ell(Q, (0, 0.066, 0.076), (0.052, 0.046, 0.044)), 0.018)                          # occiput
    d = smin(d, sd_ell(Q, (0, -0.026, 0.092), (0.0500, 0.036, 0.0440)), 0.020)                       # brow and forehead
    d = smin(d, sd_ell(Q, (0.030, 0.044, 0.104), (0.031, 0.044, 0.030)), 0.020)                      # parietal bosses
    d = smin(d, sd_ell(Q, (0, 0.028, 0.040), (0.046, 0.054, 0.024)), 0.014)                          # base
    d = smin(d, sd_ell(Q, (0.046, 0.036, 0.030), (0.0095, 0.011, 0.020)), 0.010)                     # mastoids
    d = smax(d, -sd_ell(Q, (0.077, -0.030, 0.074), (0.0240, 0.032, 0.030)), 0.014)                   # the temples hollowed
    d = smin(d, sd_cap(Q, (0.007, -0.0590, 0.0790), (0.026, -0.0595, 0.0815), 0.0062, 0.0062), 0.010)  # brow ridge
    d = smin(d, sd_cap(Q, (0.026, -0.0595, 0.0815), (0.0465, -0.0440, 0.0730), 0.0062, 0.0052), 0.008)
    d = smin(d, sd_cap(Q, (0.0465, -0.0440, 0.0730), (0.0490, -0.0420, 0.0500), 0.0048, 0.0070), 0.006)   # outer rim of the orbit, cheekbone
    d = smin(d, sd_cap(Q, (0.0490, -0.0420, 0.0500), (0.0300, -0.0560, 0.0400), 0.0080, 0.0070), 0.008)
    d = smin(d, sd_cap(Q, (0.0520, -0.0380, 0.0490), (0.0650, -0.0080, 0.0500), 0.0050, 0.0036), 0.006)   # zygomatic arch, standing free of the temple
    d = smin(d, sd_cap(Q, (0.0650, -0.0080, 0.0500), (0.0570, 0.0160, 0.0530), 0.0036, 0.0070), 0.008)
    d = smin(d, sd_ell(Q, (0, -0.0380, 0.0360), (0.0295, 0.0310, 0.0290)), 0.012)
    d = smin(d, sd_cap(Q, (0.0150, -0.0150, 0.0220), (0.0150, -0.0080, 0.0480), 0.0075, 0.0110), 0.008)  # pterygoid plates, joining face and base                    # maxilla
    d = smin(d, sd_ell(Q, (0, -0.0410, 0.0185), (0.0270, 0.0285, 0.0125)), 0.008)                    # the tooth bearing arch
    d = smin(d, sd_cap(Q, (0.0012, -0.0640, 0.0760), (0.0024, -0.0705, 0.0590), 0.0045, 0.0034), 0.007)   # nasal bones
    d = smin(d, sd_cap(Q, (0.0475, -0.0390, 0.0610), (0.0430, -0.0150, 0.0640), 0.0066, 0.0080), 0.004)     # the outer wall of the orbit
    e = smin(sd_ell(Q, (0.0250, -0.0640, 0.0625), (0.0175, 0.0300, 0.0150)), sd_ell(Q, (0.0215, -0.0420, 0.0610), (0.0100, 0.0150, 0.0090)), 0.006)
    d = smax(d, -e, 0.0035)                                                                           # orbits
    nz = smin(sd_ell(Q, (0.0058, -0.0720, 0.0385), (0.0068, 0.0280, 0.0090)), sd_ell(Q, (0.0, -0.0720, 0.0500), (0.0052, 0.0250, 0.0105)), 0.004)
    d = smax(d, -nz, 0.0018)                                                                          # the pear-shaped opening of the nose
    d = np.minimum(d, sd_cap(Q, (0, -0.0660, 0.0320), (0, -0.0400, 0.0480), 0.0014, 0.0016))          # septum
    d = smax(d, -sd_ell(Q, (0, -0.0300, 0.0050), (0.0175, 0.0240, 0.0150)), 0.004)                   # palate
    d = smax(d, -sd_ell(Q, (0.050, -0.012, 0.028), (0.0165, 0.026, 0.0190)), 0.006)                  # behind the cheekbones
    tooth = np.full(d.shape, 1.0, np.float32)                                                         # teeth: eight a side, one lost on the left, one on the right
    for k, (w, dp, ln) in enumerate(((0.0043, 0.0034, 0.0100), (0.0034, 0.0031, 0.0090), (0.0039, 0.0039, 0.0104), (0.0035, 0.0044, 0.0084), (0.0035, 0.0045, 0.0080), (0.0052, 0.0054, 0.0076), (0.0050, 0.0052, 0.0070))):
        th = math.radians((7, 22, 38, 54, 70, 91, 114)[k])
        c = np.array((0.0245 * math.sin(th), -0.0420 - 0.0262 * math.cos(th), 0.0))
        ca, sa = math.cos(th), math.sin(th)
        a = (x - c[0]) * ca + (y - c[1]) * sa
        b = -(x - c[0]) * sa + (y - c[1]) * ca
        q = np.stack([np.abs(a) / (0.90 * w * (1 - 0.22 * np.clip(z / ln - 0.5, 0, 1))), np.abs(b) / dp, np.abs(z - ln * 0.90) / (ln * 0.90)], -1)
        t = (np.power(np.power(q, 3.2).sum(-1), 1 / 3.2) - 1) * min(w, dp)
        if k in (1, 4):
            t = np.where((P[..., 0] > 0) == (k == 4), t, 1.0)
        tooth = np.minimum(tooth, t)
    return smin(d, tooth, 0.0006).astype(np.float32)


def skull_mesh(h=0.0011):
    ax = [np.arange(a, b, h, dtype=np.float32) for a, b in ((-0.0745, 0.0745), (-0.0850, 0.1200), (-0.0035, 0.1525))]
    G_ = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    return surface_net(skull_field(G_), (ax[0][0], ax[1][0], ax[2][0]), h)


def pot(mb, c, h, r0, rt, rnd, spout=0.0, wall=0.0045, R=None, glaze=0.3, n=56, full=None, sag=0.02):
    """A hollow thrown crucible: thick uneven wall, throwing ridges, a chipped rim and a pinched lip. Returns the outside profile radius at its rim."""
    out = [(0.0, 0.0), (r0 * 0.6, 0.0), (r0, 0.0006), (r0 + 0.0016, 0.003)]
    for q in np.linspace(0.08, 0.97, 20):
        out.append((r0 + (rt - r0) * (q ** 0.8) + 0.0005 * math.sin(q * 34), h * q))
    out += [(rt + 0.0011, h * 0.985), (rt + 0.0006, h * 1.0), (rt - wall * 0.4, h * 1.006), (rt - wall * 0.85, h * 0.995)]
    ins = [(max(r0 + (rt - r0) * (q ** 0.8) - wall, 0.002), h * q) for q in np.linspace(0.94, 0.14, 12)]
    out += ins + [(r0 * 0.45, h * 0.105), (0.0, h * 0.10)]
    ph = [rnd.uniform(0, 6.28) for _ in range(4)]
    sp = rnd.uniform(0, 6.28) if spout else 0.0
    V, ring = [], []
    for k, (r, z) in enumerate(out):
        q = z / h
        for j in range(n):
            a = 2 * math.pi * j / n
            da = math.atan2(math.sin(a - sp), math.cos(a - sp))
            lip = spout * math.exp(-(da / 0.30) ** 2) * max(0.0, q - 0.62) / 0.38 - spout * 0.35 * math.exp(-((abs(da) - 0.62) / 0.25) ** 2) * max(0.0, q - 0.7) / 0.3
            rr = r * (1 + sag * math.sin(2 * a + ph[0]) * q + 0.4 * sag * math.sin(3 * a + ph[1])) + lip * (r > 0.004)
            chip = 0.0022 * max(0.0, math.sin(5 * a + ph[2]) * math.sin(3 * a + ph[3]) - 0.45) * (q > 0.96) * 2.0
            V.append((rr * math.cos(a), rr * math.sin(a), z - chip))
    V = np.array(V)
    m = len(out)
    F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(m - 1) for j in range(n)]
    ang = np.arctan2(V[:, 1], V[:, 0])
    run = np.clip(np.sin(ang * 3 + ph[0]) * 0.6 + np.sin(ang * 7 + ph[1]) * 0.5, 0, 1)
    gl = np.clip(glaze + 0.9 * (V[:, 2] / h - 0.75 + 0.45 * run), 0, 1) * (np.arange(len(V)) // n < 28)
    inside = np.arange(len(V)) // n >= 27
    sc = np.where(inside, 0.95, np.clip(0.75 - 0.75 * V[:, 2] / h + 0.35 * np.sin(ang + ph[2]), 0, 1))
    if R is not None:
        V = V @ np.asarray(R, float).T
        V[:, 2] -= V[:, 2].min()
    mb.add(V + np.asarray(c, float), F, np.where(inside, 0.75, gl), sc)
    return V


def pot_emit(mb, suffix, mat):
    """Like emit, but h2m = (glaze, scorch)."""
    ob = emit(mb, suffix, mat, stone=False, sharp=60.0)
    T, C = np.concatenate(mb.T), np.concatenate(mb.C)
    A_ = np.zeros((len(T), 4), np.float32)
    A_[:, 0], A_[:, 1] = T, C
    at = ob.data.color_attributes.new("h2m", "FLOAT_COLOR", "POINT")
    at.data.foreach_set("color", A_.ravel())
    return ob


def b_mantel_dressing(rnd, MT):
    """What has been left on the shelf: a skull with a guttered candle beside it, crucibles where they were put down (one tipped over, its slag run
    out), tongs across the edge, a mortar, the hourglass pushed back, corked phials."""
    from setkit import metal
    out = []
    zz = ZM - 0.0005
    # ---- the skull, turned a little toward the room's middle, tipped back on the occiput by a missing jaw
    V, Q = skull_mesh()
    tl = math.radians(-7)
    Rx = np.array(((1, 0, 0), (0, math.cos(tl), -math.sin(tl)), (0, math.sin(tl), math.cos(tl))))
    Vs = V @ Rx.T @ rot_z(math.radians(27)).T
    Vs = Vs + np.array((-0.800, -1.428, zz - 0.0005 - Vs[:, 2].min()))

    def suture(P):                                                                   # coronal, sagittal and lambdoid sutures, as stain
        L = (P - np.array((-0.800, -1.428, 0)) - np.array((0, 0, zz))) @ rot_z(math.radians(27)) @ Rx
        wig = 0.0016 * np.sin(L[:, 0] * 900) + 0.0011 * np.sin(L[:, 2] * 1300 + 1)
        up = L[:, 2] > 0.070
        c1 = np.exp(-((L[:, 1] + 0.004 + 0.25 * (0.145 - L[:, 2]) * 0.35 + wig) / 0.0008) ** 2)
        c2 = np.exp(-((L[:, 0] + 0.0014 * np.sin(L[:, 1] * 1000)) / 0.0008) ** 2) * (L[:, 1] > -0.004) * (L[:, 1] < 0.088)
        return 0.75 * up * np.maximum(c1, c2)
    out.append(shell_mesh("Skull", Vs, Q, MT["bone"], 0.0011, stone=False, heat=0.0, weather=0.0004, smooth=1, dark=suture))
    # ---- crucibles
    cm = MB("Crucibles")
    pot(cm, (-0.605, -1.385, zz), 0.098, 0.027, 0.043, rnd, 0.010, glaze=0.25)
    pot(cm, (-0.515, -1.455, zz), 0.064, 0.020, 0.031, rnd, 0.008, glaze=0.45)
    inner = pot(cm, (-0.605, -1.385, zz + 0.0415), 0.070, 0.018, 0.0305, rnd, 0.007, glaze=0.2, R=rot_y(0.10))         # a small one nested in the large
    tip = rot_z(math.radians(-38)) @ rot_y(math.radians(99))
    pt = pot(cm, (-0.452, -1.415, zz), 0.082, 0.023, 0.037, rnd, 0.009, glaze=0.5, R=tip)                              # tipped over, mouth toward the room
    out.append(pot_emit(cm, "Crucibles", MT["crucible"]))
    d = tip @ np.array((0, 0, 1.0))
    mouth = np.array((-0.452, -1.415, 0)) + d * 0.084
    sl = []
    heap(sl, (mouth[0] + d[0] * 0.016, mouth[1] + d[1] * 0.016, ZM), 0.033, 0.019, 0.0048, rnd, math.atan2(d[1], d[0]), 9, 40, 0.8)
    out.append(join_raw(PRE + "Slag", sl, MT["slag"]))
    cb = MB("ShelfCharcoal")
    for i in range(34):
        r = 0.0012 + 0.0075 * rnd.random() ** 2.2
        lump(cb, (rnd.gauss(-0.48, 0.10), rnd.uniform(-1.555, -1.46), zz), r, rnd)
    out.append(emit(cb, "ShelfCharcoal", MT["coal"], stone=False))
    # ---- crucible tongs lying across the shelf, jaws over the edge
    tg = MB("ShelfTongs")
    J0, dr = np.array((-0.285, -1.485, ZM + 0.0062)), unit((0.28, -0.96, 0.0))
    sd = np.array((-dr[1], dr[0], 0.0))
    for e in (-1, 1):
        back = [J0 + sd * e * 0.0015 + np.array((0, 0, 0.0030 * e)), J0 - dr * 0.045 + sd * -e * 0.016 + np.array((0, 0, 0.001 * e)), J0 - dr * 0.10 - sd * e * 0.026, J0 - dr * 0.150 - sd * e * 0.021 - np.array((0, 0, 0.0005))]
        fwd = [J0 + dr * 0.030 + sd * e * 0.015, J0 + dr * 0.058 + sd * e * 0.023, J0 + dr * 0.088 + sd * e * 0.016, J0 + dr * 0.104 + sd * e * 0.0045]
        S = spline3(back[::-1] + fwd, 80)
        tube(tg, S, np.interp(np.linspace(0, 1, 80), (0, 0.1, 0.55, 0.62, 1), (0.0046, 0.0040, 0.0046, 0.0052, 0.0030)), sec=SQ, up=(0, 0, 1))
        lp = back[-1]
        th = np.linspace(0, 2 * math.pi, 25)
        tube(tg, np.array([lp - dr * 0.013 + 0.0125 * (math.cos(a) * dr + math.sin(a) * sd) for a in th]), 0.0032, 8, up=(0, 0, 1))
    lathe(tg, J0 - np.array((0, 0, 0.0060)), (0, 0, 1), [(0, 0), (0.0062, 0), (0.0066, 0.002), (0.0066, 0.0105), (0.005, 0.0135), (0, 0.0145)], 18)
    to = emit(tg, "ShelfTongs", MT["iron"], stone=False, sharp=45.0)
    heat_attr(to, lambda P: smoothstep(0.02, 0.10, (P - J0) @ dr))
    out.append(to)
    # ---- bronze mortar and its pestle leaning in it
    mo = MB("Mortar")
    mx, my = 0.560, -1.395
    pr = [(0, 0), (0.030, 0), (0.0315, 0.002), (0.0310, 0.005), (0.0265, 0.009), (0.0255, 0.013), (0.0290, 0.018), (0.0320, 0.028), (0.0325, 0.0285), (0.0333, 0.030), (0.0325, 0.0318), (0.0335, 0.045), (0.0360, 0.058), (0.0405, 0.0675), (0.0425, 0.0700),
          (0.0425, 0.0725), (0.0405, 0.0738), (0.0370, 0.0722), (0.0325, 0.064), (0.0290, 0.046), (0.0240, 0.026), (0.014, 0.0175), (0, 0.0155)]
    lathe(mo, (mx, my, zz), (0, 0, 1), pr, 56)
    a0, a1 = np.array((mx - 0.0115, my + 0.002, zz + 0.0215)), np.array((mx + 0.067, my - 0.026, zz + 0.118))
    lathe(mo, a0, a1 - a0, [(0, -0.0045), (0.006, -0.0035), (0.0088, 0.001), (0.0095, 0.006), (0.0080, 0.014), (0.0052, 0.030), (0.0050, 0.075), (0.0058, 0.095), (0.0085, 0.101), (0.0090, 0.106), (0.0060, 0.111), (0.0065, 0.116), (0.0085, 0.122), (0.0060, 0.129), (0, 0.131)], 24)
    out.append(emit(mo, "Mortar", MT["bronze"], stone=False, sharp=50.0))
    # ---- hourglass, pushed to the back of the shelf
    hb, gl, sdm = MB("HourglassWood"), MB("HourglassGlass"), MB("HourglassSand")
    hx, hy = 0.745, -1.375
    plate = [(0, 0), (0.050, 0), (0.0530, 0.0015), (0.0545, 0.004), (0.0545, 0.0075), (0.0520, 0.0095), (0.0500, 0.0100), (0.0485, 0.0125), (0.0455, 0.016), (0, 0.016)]
    lathe(hb, (hx, hy, zz), (0, 0, 1), plate, 48)
    lathe(hb, (hx, hy, zz + 0.212), (0, 0, -1), plate, 48)
    for k in range(3):
        a = math.radians(70 + 120 * k)
        lathe(hb, (hx + 0.041 * math.cos(a), hy + 0.041 * math.sin(a), zz + 0.0155), (0, 0, 1),
              [(0, 0), (0.0056, 0), (0.0062, 0.004), (0.0042, 0.009), (0.0060, 0.014), (0.0040, 0.020), (0.0046, 0.050), (0.0062, 0.078), (0.0048, 0.084), (0.0080, 0.0905), (0.0048, 0.097), (0.0062, 0.103), (0.0046, 0.131), (0.0040, 0.161), (0.0060, 0.167), (0.0042, 0.172), (0.0062, 0.177), (0.0056, 0.181), (0, 0.181)], 20)
    gprof = [(0.0, 0.0), (0.012, 0.0), (0.026, 0.012), (0.034, 0.035), (0.032, 0.06), (0.018, 0.078), (0.006, 0.088), (0.006, 0.094), (0.018, 0.104), (0.032, 0.122), (0.034, 0.147), (0.026, 0.170), (0.012, 0.182), (0.0, 0.182)]
    lathe(gl, (hx, hy, zz + 0.0155), (0, 0, 1), gprof, 48)
    lathe(sdm, (hx, hy, zz + 0.019), (0, 0, 1), [(0, 0), (0.0245, 0.004), (0.0290, 0.0135), (0.0270, 0.0160), (0.016, 0.0235), (0.006, 0.0320), (0, 0.0340)], 32)
    rod(sdm, (hx, hy, zz + 0.050), (hx, hy, zz + 0.112), 0.0009, 6)
    lathe(sdm, (hx, hy, zz + 0.1155), (0, 0, 1), [(0, 0), (0.0045, 0.0010), (0.0140, 0.0085), (0.0235, 0.0180), (0.0215, 0.0200), (0.010, 0.0165), (0.0, 0.0120)], 32)
    out += [emit(hb, "HourglassWood", MT["oak"], stone=False, sharp=50.0), emit(gl, "HourglassGlass", MT["glass"], stone=False), emit(sdm, "HourglassSand", MT["sand"], stone=False)]
    # ---- corked phials, one lying down
    ph, ck, lq = MB("Phials"), MB("PhialCorks"), MB("PhialLiquor")
    for (x, y, r, h, lv, ly) in ((0.655, -1.365, 0.0165, 0.082, 0.50, None), (0.628, -1.480, 0.0125, 0.060, 0.30, None), (0.470, -1.500, 0.0130, 0.066, 0.0, 1.9)):
        p_ = [(0, 0.0015), (r * 0.6, 0.0004), (r * 0.92, 0.0), (r, 0.003), (r, h * 0.62), (r * 0.90, h * 0.70), (r * 0.48, h * 0.80), (r * 0.44, h * 0.93), (r * 0.64, h * 0.95), (r * 0.66, h * 0.985), (r * 0.50, h)]
        q_ = [(r * 0.36, h * 0.985), (r * 0.36, h * 0.80), (r * 0.80, h * 0.685), (r - 0.0015, h * 0.60), (r - 0.0015, 0.005), (r * 0.5, 0.0042), (0, 0.0046)]
        ax_, b_ = ((0, 0, 1), (x, y, zz)) if ly is None else ((math.cos(ly), math.sin(ly), 0.0), (x, y, zz + r))
        lathe(ph, b_, ax_, p_ + q_, 32)
        lathe(ck, np.asarray(b_, float) + np.asarray(ax_, float) * h * 0.84, ax_, [(0, 0), (r * 0.345, 0), (r * 0.37, h * 0.13), (r * 0.44, h * 0.16), (r * 0.46, h * 0.28), (r * 0.36, h * 0.30), (0, h * 0.30)], 16)
        if lv:
            lathe(lq, b_, ax_, [(0, 0.0050), (r * 0.5, 0.0046), (r - 0.0016, 0.0056), (r - 0.0016, h * lv), (0, h * lv - 0.0004)], 32)
    out += [emit(ph, "Phials", MT["glass"], stone=False, sharp=60.0), emit(ck, "PhialCorks", MT["cork"], stone=False), emit(lq, "PhialLiquor", MT["liquor"], stone=False)]
    # ---- the candle, its wax run across the shelf and over the edge, every run lying on the moulding
    kx, ky = 0.872, -1.445
    objs, li = metal.candle(Ctx.col, PRE + "Candle", W((kx, ky, ZM)), 0.13, 0.019, seed=5, stick=0.17, watts=9.0)
    for ob in objs:                                                                  # the stick: dull, tarnished, not polished pewter
        if ob.name.endswith("_Stick"):
            ob.data.materials.clear()
            ob.data.materials.append(MT["oldpewter"])
    out += objs
    for nm, loc, wt, c, rad in li:
        LIGHTS.append(("Fire_Furnace" + nm, loc, wt, c, rad))
    wx = MB("Wax")
    for (x, y, rx, ry, h) in ((kx - 0.006, ky - 0.050, 0.050, 0.030, 0.0052), (kx - 0.030, ky - 0.078, 0.030, 0.026, 0.0046), (kx + 0.028, ky - 0.070, 0.024, 0.024, 0.0042), (kx - 0.052, ky - 0.030, 0.020, 0.014, 0.0035)):
        lathe(wx, (0, 0, 0), (0, 0, 1), [(0, -0.003), (1, -0.003), (1.0, 0.1), (0.93, 0.45), (0.72, 0.85), (0.35, 1.0), (0, 0.97)], 36)
        v = wx.V[-1]
        th = np.arctan2(v[:, 1], v[:, 0])
        k = 1 + 0.12 * np.sin(3 * th + x * 90) + 0.07 * np.sin(5 * th + y * 70)
        wx.V[-1] = np.stack([x + v[:, 0] * k * rx, y + v[:, 1] * k * ry, ZM + np.where(v[:, 2] < 0, -0.0025, v[:, 2] * h)], 1)
    th = np.linspace(0, 2 * math.pi, 60, endpoint=False)
    drops = []
    for x, hw_, dn, ln, r in ((kx - 0.050, 0.0150, 0.0100, 0.052, 0.0046), (kx - 0.026, 0.0110, 0.0040, 0.014, 0.0034), (kx - 0.004, 0.0170, 0.0120, 0.027, 0.0040), (kx + 0.027, 0.0120, 0.0090, 0.058, 0.0050), (kx + 0.041, 0.0070, 0.0020, 0.0, 0.0)):
        # a tongue of wax over the lip: a flat sheet lying on the shelf, folded down the edge
        pf = spline3([(0.060, 0.1215), (0.095, 0.1215), (0.1165, 0.1212), (0.1218, 0.1180), (0.1222, 0.1140), (0.1212, 0.1175 - 0.0065 - dn * 0.4)], 40)
        S = np.stack([np.full(40, x) + 0.0015 * np.sin(np.linspace(0, 5, 40) + x * 70), -1.46 - pf[:, 0], ZT + pf[:, 1]], 1)
        q = np.linspace(0, 1, 40)
        w_ = hw_ * (1.25 - 0.45 * q) * np.sqrt(np.clip(1 - np.clip((q - 0.72) / 0.29, 0, 1) ** 2, 0.06, 1))
        tg = tangents(S)
        nn = np.cross(np.array((1.0, 0, 0)), tg)
        V = np.concatenate([S[i] + np.outer(np.cos(th) * w_[i], (1.0, 0, 0)) + np.outer(np.sin(th) * (0.0021 + 0.0012 * q[i]), nn[i]) for i in range(40)])
        wx.add(V, [[i * 60 + k, i * 60 + (k + 1) % 60, (i + 1) * 60 + (k + 1) % 60, (i + 1) * 60 + k] for i in range(39) for k in range(60)] + [list(range(60))[::-1], [39 * 60 + k for k in range(60)]])
        if ln:                                                                       # and what dripped from it: a tapering icicle rooted in the tongue
            top = S[-1] + np.array((0.002 * math.sin(x * 300), 0.0010, 0.0035))
            P = np.array([top + np.array((0.0010 * math.sin(a * 5 + x * 90), 0.0004 * math.sin(a * 7), -a * (ln + 0.0035))) for a in np.linspace(0, 1, 40)])
            a = np.linspace(0, 1, 40)
            tube(wx, P, r * (0.34 + 0.95 * np.exp(-a / 0.22) + 0.36 * np.exp(-((a - 0.95) / 0.055) ** 2)) * np.interp(a, (0, 0.96, 1.0), (1, 1, 0.55)), 14)
            ellipsoid(wx, P[-1] + np.array((0, 0, 0.0006)), (r * 0.62, r * 0.62, r * 0.80), None, 14, 10)
            drops.append(float(P[-1][2]) - ZT)
    me_ob = sculpt(wx, "WaxRuns", MT["tallow"], 0.0010, smooth=3, weather=0.0, stone=False, drop=lambda P: (P[:, 2] < ZM - 0.0020) & (P[:, 1] > -1.46 - 0.112))
    out.append(me_ob)
    say("FURNACE mantel dressing gaps: skull, crucibles, mortar, hourglass, phials stand 0.5 mm into the shelf top (z=%.4f); the pestle's foot rests in the mortar's well (%.4f above its floor); tongs lie %.4f above the shelf; "
          "the wax lies on the shelf and is folded over its lip in one piece (gap 0), the drips grow out of it; their ends stand %s m above the shelf's underside"
          % (ZM, 0.0215 - 0.0045 - 0.0155, 0.0062 - 0.0046 - 0.0010, [round(v, 3) for v in drops]))
    say(f"FURNACE skull {np.ptp(Vs[:, 0]):.3f} x {np.ptp(Vs[:, 1]):.3f} x {np.ptp(Vs[:, 2]):.3f} m, front at y={Vs[:, 1].min():.3f}, back at {Vs[:, 1].max():.3f} (hood face {YB})")
    return out


# ---------------------------------------------------------------------------------------------------------- assembly
def build(col, spec):
    import re
    global LIGHTS
    LIGHTS = []
    Ctx.col, Ctx.objs = col, []
    fa, R = spec.FURNACE["angle"], spec.RAD
    f = np.array(spec.facing(fa))
    ex, ey = np.cross((0.0, 0.0, 1.0), f), -f
    O = np.array(spec.polar(fa, R - 0.02, 0.0))
    Ctx.M = Matrix(((ex[0], ey[0], 0, O[0]), (ex[1], ey[1], 0, O[1]), (0, 0, 1, O[2]), (0, 0, 0, 1)))
    for ob in list(bpy.data.objects):        # a room module that still builds the old plain block furnace and pipe: take them out
        if re.match(r"^LAB2_Room_Furnace[0-9]$", ob.name) or ob.name == "LAB2_Room_FurnaceFlue":
            say("FURNACE removed old", ob.name)
            me = ob.data
            bpy.data.objects.remove(ob)
            if me is not None and me.users == 0:
                bpy.data.meshes.remove(me)
    MT = mats(spec)
    MT["kettle"] = mat_noise(MP + "kettle", (0.0050, 0.0042, 0.0038), (0.060, 0.025, 0.0135), 0.60, 0.50, 15.0, 0.5, 0.0030, 0.85)
    rnd = random.Random(1816)
    import sys
    if any("test_part" in a for a in sys.argv):      # in the test harness only, never in the set: weak neutral lamps, so that carving in shadow can be judged
        LIGHTS.extend([("TestNeutralLow", W((-1.75, -2.75, 1.55)), 45.0, (1.0, 0.97, 0.93), 0.12), ("TestNeutralHigh", W((-1.9, -3.1, 3.35)), 42.0, (0.96, 0.98, 1.0), 0.18)])
    for fn in (b_plinth, b_body, b_arch, b_label, b_mantel, b_hood, b_motto, b_arms, b_boss, b_cracks, b_ash, b_doors, b_andirons, b_fireback, b_firebox_iron, b_flue, b_stand, b_scuttle, b_bellows, b_alembic,
               b_mantel_dressing):
        try:
            t0 = time.time()
            fn(rnd, MT)
            if time.time() - t0 > 5:
                say(f"FURNACE {fn.__name__} took {time.time() - t0:.0f}s")
        except Exception:
            import traceback
            say("FURNACE ERROR in", fn.__name__)
            traceback.print_exc()
    # print the heat the wall sees
    say("FURNACE objects:", len(Ctx.objs))


def w(x, y, z):
    return (x, 6.18 + y, z)


TEST_VIEWS = [
    (w(0.0, -4.8, 2.2), w(0.0, 0.0, 2.2), 22),                                   # 0 straight on, whole piece with the flue
    (w(-2.6, -3.0, 1.6), w(0.05, -0.8, 1.85), 26),                               # 1 three-quarter from the left
    (w(-0.5, -7.1, 1.6), w(0.0, 0.0, 2.0), 45),                                  # 2 from across the operating table
    (w(0.15, -2.7, 1.5), w(0.0, -1.3, 1.25), 35),                                # 3 arch and keystone
    (w(-0.9, -2.0, 0.80), w(-0.60, -1.33, 0.84), 55),                          # 4 capital and clustered shafts
    (w(0.0, -2.9, 2.3), w(0.0, -1.2, 2.3), 35),                                  # 5 coat of arms and motto
    (w(0.0, -2.4, 2.05), w(0.0, -1.3, 1.95), 28),                                # 6 motto close
    (w(-0.7, -2.35, 2.1), w(-0.7, -1.43, 1.9), 50),                              # 7 mantel dressing, left
    (w(0.8, -2.35, 2.1), w(0.8, -1.43, 1.9), 50),                                # 8 mantel dressing, right
    (w(-0.9, -2.3, 1.05), w(0.0, -1.0, 0.7), 40),                                # 9 iron doors and fire from the left
    (w(0.9, -2.3, 1.05), w(0.0, -1.0, 0.7), 40),                                 # 10 from the right
    (w(1.6, -2.8, 3.55), w(0.0, -0.45, 3.95), 45),                               # 11 flue joint, damper and gauge
    (w(1.8, -0.6, 4.2), w(0.0, -0.3, 4.1), 35),                                  # 12 elbow and wall plate
    (w(1.9, -2.5, 0.9), w(1.0, -1.1, 0.3), 32),                                  # 13 floor dressing: stand, still
    (w(-2.2, -2.3, 1.0), w(-1.1, -1.1, 0.4), 32),                                # 14 floor dressing: bellows, scuttle
    (w(0.22, -2.15, 1.42), w(0.0, -1.33, 1.50), 62),                             # 15 the grotesque on the keystone
    (w(-0.30, -2.25, 2.50), w(0.0, -1.15, 2.62), 48),                            # 16 the arms close
    (w(-0.16, -2.15, 0.95), w(0.02, -0.60, 0.70), 42),                           # 17 fireback, andirons and ash
    (w(0.62, -2.30, 1.86), w(0.86, -1.50, 1.84), 70),                            # 18 candle, wax over the edge, hourglass
    (w(-0.72, -2.15, 1.98), w(-0.66, -1.42, 1.88), 62),                          # 19 skull and crucibles
    ((3.70, 2.95, 2.72), (4.10, 4.10, 2.82), 70),                                # 20 the head of a wall torch (setkit)
    (w(1.35, -2.1, 1.75), w(0.74, -1.40, 1.58), 50),                             # 21 corbel, cornice and shelf end
]
