"""setkit.timber: hewn structural members, pegs, turned work, plank doors, shelving, trestle tables and benches.

Built on hall2/roof.py (hewn members with stopped chamfers, shakes and pegs), hall2/joinery.py (stop-chamfered square
stock, lathe work, boards cut to outlines, the oak material) and hall2/masonry.py (the plank door with strap hinges).
"""
import math
import random

import numpy as np

from . import core, mats

PI = math.pi
Z = (0.0, 0.0, 1.0)


def _R():
    return core.src("roof")


def _J():
    return core.src("joinery")


def members(col, name, items, seed=1, pegs=()):
    """Hewn oak members in one object. items: [(p0, p1, width, depth), ...] or dicts with p0, p1, b (width), d (depth) and
    optionally sag (m at mid span), bow, chamfer (max chamfer, default 0.028), hew (adze undulation, default 0.006),
    up (the direction `depth` is measured along, default z; for a post give a horizontal vector), stop (how far the
    chamfers stop from each end). Each member has stopped chamfers, hewn faces and shakes cut as real grooves.
    pegs: [(point, axis, half_length), ...] oak pegs driven through joints. Returns [object]."""
    R = _R()
    rng = np.random.default_rng(seed)
    acc = R.Acc()
    for it in items:
        if not isinstance(it, dict):
            it = dict(p0=it[0], p1=it[1], b=it[2], d=it[3])
        p0, p1 = np.asarray(it["p0"], float), np.asarray(it["p1"], float)
        t = core.unit(p1 - p0)
        up = np.asarray(it.get("up", Z), float)
        ua = np.cross(t, up)
        if np.linalg.norm(ua) < 1e-3:
            ua = np.cross(t, (1.0, 0.0, 0.0))
        L = float(np.linalg.norm(p1 - p0))
        stop = it.get("stop", 0.3 if L > 1.6 else max(0.04, L * 0.12))
        R.beam(acc, rng, [p0, p1], it["b"], it["d"], core.unit(ua), sag=it.get("sag", 0.0), bow=it.get("bow", 0.0),
               cmax=it.get("chamfer", 0.028), hew=it.get("hew", 0.006), ends=(stop, stop))
    for c, axis, half in pegs:
        R.peg(acc, rng, c, axis, half)
    return [acc.obj(name, col, [mats.hewn_oak()])]


def beam(col, name, p0, p1, width, depth, seed=1, **kw):
    """One hewn member between two points (see members() for the options: sag, bow, chamfer, hew, up, stop). [object]"""
    return members(col, name, [dict(p0=p0, p1=p1, b=width, d=depth, **kw)], seed)


def turned(col, name, base, profile, seed=1, axis=Z, sides=24, kind="oak"):
    """Lathe-turned oak: profile [(radius, height), ...] from the bottom up, standing on `base` along `axis` (a baluster, a
    leg, a finial, a bucket, a mallet). Returns [object]."""
    J = _J()
    asm = J.Asm(seed)
    ax = core.unit(axis)
    a = np.cross(ax, (1.0, 0.0, 0.0))
    if np.linalg.norm(a) < 1e-3:
        a = np.cross(ax, (0.0, 1.0, 0.0))
    a = core.unit(a)
    J.lathe(asm, J.frame(base, a, np.cross(ax, a), ax), profile, seg=sides, rot=random.Random(seed).random())
    return [asm.obj(name, col, mats.dark_oak(kind), bevel=0.001)]


def joinery(col, name, pieces, seed=1, kind="oak", bevel=0.002):
    """Square oak stock with real stopped chamfers, in one object. pieces: [(p0, p1, a, b), ...]: a member from p0 to p1,
    `a` wide and `b` deep (full sizes; `b` is measured as near to vertical as the member allows), or dicts with p0, p1, a,
    b and chamfer, stop, wear (0..1 handling wear), a1 (width at p1: a tapered plank, no chamfers). For frames, rails, legs, racks, cradles, trestles. Returns [object]."""
    J = _J()
    asm = J.Asm(seed)
    for it in pieces:
        if not isinstance(it, dict):
            it = dict(p0=it[0], p1=it[1], a=it[2], b=it[3])
        p0, p1 = np.asarray(it["p0"], float), np.asarray(it["p1"], float)
        g = core.unit(p1 - p0)
        A = np.cross(g, Z)
        if np.linalg.norm(A) < 1e-3:
            A = np.array((1.0, 0.0, 0.0))
        A = core.unit(A)
        B = np.cross(g, A)
        L = float(np.linalg.norm(p1 - p0))
        c = it.get("chamfer", min(0.012, 0.2 * min(it["a"], it["b"])))
        if "a1" in it:                                        # a tapered plank: width a at p0, a1 at p1
            J.post(asm, J.frame(p0, A, B, g), [(0.0, it["a"] / 2, it["b"] / 2, 0.004), (L, it["a1"] / 2, it["b"] / 2, 0.004)], wear=it.get("wear", 0.5))
            continue
        J.stopped(asm, J.frame(p0, A, B, g), it["a"] / 2, it["b"] / 2, 0.0, L, c=c, stop=it.get("stop", min(0.06, L * 0.15)),
                  wear=it.get("wear", 0.3))
    return [asm.obj(name, col, mats.dark_oak(kind), bevel=bevel)]


def plank_door(col, name, origin, along, normal, half_w, spring, apex, seed=1, stain=None, set_back=0.295):
    """A two-leaf door of oak planks filling a pointed doorway: five uneven planks a leaf, forged strap hinges with spear
    ends and knuckles, studs, clench nails, a ring handle, staples and an oak draw bar. origin: floor point in the middle
    of the doorway on the wall face; along: +u of the wall; normal: out of the face into the room. The leaf face stands
    set_back behind the wall face (0.295 suits stone.door_surround). Returns the objects (planks, iron, bar)."""
    from . import stone
    M = core.src("masonry")
    rnd = random.Random(seed)
    M.DOOR_SET = set_back
    w = M.Wall(name, origin, core.unit(along), core.unit(normal))
    o = M.Opening(0.0, half_w, 0.0, spring, apex, 0.30, jamb_ring=True)
    before = core.names(col)
    M.build_door(col, w, o, rnd, stain or stone.stains(soot=0.05, soot_high=(0, 1, 0), grime=0.2))
    return core.rename(core.new_objects(col, before), "HALL2_Masonry_Door", name + "_")


def shelving(col, name, origin, along, width, height, depth=0.34, shelves=4, seed=1, back=True, first=0.35):
    """Open oak shelving standing against a wall: four stop-chamfered uprights, shelves of two boards each resting on
    pegged bearers, optional rough back boards. origin: floor point at the middle of its back; along: direction of the
    wall; it stands out to the LEFT of `along`. Shelf tops are returned in .shelf_z on the object (custom property) so
    a builder can stand jars on them: tops at first + i * (height - first - 0.08) / (shelves - 1). Returns [object]."""
    J = _J()
    rng = np.random.default_rng(seed)
    asm = J.Asm(seed)
    A = core.unit((along[0], along[1], 0.0))
    B = np.cross(Z, A)
    O = np.asarray(origin, float)
    hw, ps = width / 2, 0.032
    fz = J.frame(O, A, B, Z)                                  # stock along z
    for sa in (-1, 1):
        for b in (ps + 0.018, depth - ps):
            J.stopped(asm, fz, ps, ps, 0.0, height + rng.uniform(-0.01, 0.015), c=0.009, stop=0.07, ca=sa * (hw - ps), cb=b, wear=0.35)
    fa = J.frame(O, B, Z, A)                                  # stock along the wall: section (out, up)
    fb = J.frame(O, A, Z, B)                                  # stock running out from the wall: section (along, up)
    tops = [first + i * (height - first - 0.08) / max(1, shelves - 1) for i in range(shelves)]
    for zt in tops:
        for sa in (-1, 1):                                    # bearers between the uprights, pegged
            J.stopped(asm, fb, 0.014, 0.022, ps * 2, depth - ps * 2, c=0.004, stop=0.02, ca=sa * (hw - ps * 2 - 0.014), cb=zt - 0.026 - 0.022, wear=0.2)
            for b in (ps + 0.018, depth - ps):
                J.peg(asm, O + sa * (hw + 0.001) * A + b * B + (zt - 0.05) * np.array(Z), sa * A)
        cut = depth * rng.uniform(0.42, 0.58)
        for b0, b1 in ((0.012, cut - 0.0015), (cut + 0.0015, depth - 0.004)):
            dz = rng.uniform(-0.0015, 0.0015)
            J.box(asm, fa, b0, b1, zt - 0.026 + dz, zt + dz, -hw + ps * 2 + 0.003 + rng.uniform(0, 0.004), hw - ps * 2 - 0.003 - rng.uniform(0, 0.004), c=0.004, wear=0.6)
    if back:
        n = max(2, int(round(width / 0.17)))
        ed = np.linspace(-hw + 0.005, hw - 0.005, n + 1) + np.concatenate([[0], rng.uniform(-0.012, 0.012, n - 1), [0]])
        for a0, a1 in zip(ed[:-1], ed[1:]):
            J.box(asm, fz, a0 + 0.0015, a1 - 0.0015, 0.004, 0.016, 0.03 + rng.uniform(0, 0.02), height - rng.uniform(0.0, 0.05), c=0.003, wear=0.1)
    ob = asm.obj(name, col, mats.dark_oak("oak"), bevel=0.0018)
    ob["shelf_z"] = [float(origin[2]) + t for t in tops]
    return [ob]


def _board(J, rng, asm, fr, a0, a1, g0, g1, ztop, thick, seg=0.22, cup=0.0012, wearv=0.3, rnd=0.006):
    """A board along g with a slightly cupped, uneven top and softly rounded arrises (from the hall's long table)."""
    ng = max(2, int((g1 - g0) / seg) + 1)
    gs = np.linspace(g0, g1, ng)
    t = np.linspace(0, 1, 9)
    ph = rng.random(4) * 6
    rings, wl = [], []
    for g in gs:
        wob = 0.0008 * math.sin(g * 2.1 + ph[0]) + 0.0005 * math.sin(g * 5.3 + ph[1])
        e0 = a0 + 0.0012 * math.sin(g * 1.7 + ph[2])
        e1 = a1 + 0.0012 * math.sin(g * 1.3 + ph[3])
        aa = e0 + (e1 - e0) * t
        zz = ztop - cup * (1 - (2 * t - 1) ** 2) * (0.6 + 0.4 * math.sin(g * 0.9 + ph[1])) - 0.0008 + wob
        zz = zz - rnd * (np.abs(2 * t - 1) ** 10)
        ring = [(a, z) for a, z in zip(aa, zz)]
        ring += [(e1, ztop - rnd * 2.2), (e1, ztop - thick + 0.004), (e1 - 0.004, ztop - thick), (e0 + 0.004, ztop - thick), (e0, ztop - thick + 0.004), (e0, ztop - rnd * 2.2)]
        rings.append(np.column_stack([np.array(ring), np.full(len(ring), g)]))
        wl.append(np.concatenate([wearv * (0.5 + 0.5 * np.abs(2 * t - 1) ** 2), np.full(6, wearv)]))
    asm.tube(fr(np.array(rings)), wear=np.concatenate(wl))


def boards(col, name, origin, along, length, width, top, thick=0.04, n=None, seed=1, kind="floor"):
    """Loose oak boards laid side by side: a staging, a shelf, a hatch cover, a bench top, a coffin lid. origin: the middle
    of one end at floor level; the boards run `length` along `along`, `width` in all, tops at height `top`. [object]"""
    J = _J()
    rng = np.random.default_rng(seed)
    asm = J.Asm(seed)
    A = core.unit((along[0], along[1], 0.0))
    B = np.cross(Z, A)
    n = n or max(1, int(round(width / 0.2)))
    ed = np.linspace(-width / 2, width / 2, n + 1) + np.concatenate([[0], rng.uniform(-0.015, 0.015, n - 1), [0]])
    fr = J.frame(np.asarray(origin, float), B, Z, A)
    for i in range(n):
        _board(J, rng, asm, fr, ed[i] + rng.uniform(0.001, 0.003), ed[i + 1] - rng.uniform(0.001, 0.003), rng.uniform(0.0, 0.01),
               length - rng.uniform(0.0, 0.012), top - rng.uniform(0, 0.002), thick, wearv=0.4)
    return [asm.obj(name, col, mats.dark_oak(kind), bevel=0.0015)]


def table(col, name, centre, length, width=1.0, height=0.86, rot_z=0.0, seed=1, benches=False, bench_gap=0.5, bench_top=0.48):
    """A heavy oak trestle table (the hall's long table at any size): a top of four boards with breadboard ends and pegs,
    shaped trestles with pierced quatrefoils on sledge feet, a wedged stretcher; optionally a bench along each side.
    centre: floor point under the middle; the long way runs along x turned by rot_z. The top is at `height`.
    Returns the objects (top, trestles, benches)."""
    J = _J()
    rng = np.random.default_rng(seed)
    X, Y = J.X, J.Y
    x0, x1, hw, top = -length / 2, length / 2, width / 2, height
    tp, tb = J.Asm(seed), J.Asm(seed + 1)
    th, bb, nb = 0.06, min(0.15, length * 0.08), 4
    edges = np.linspace(-hw, hw, nb + 1) + np.concatenate([[0], rng.uniform(-0.02, 0.02, nb - 1), [0]])
    fX = J.frame((0, 0, 0), Y, Z, X)
    for i in range(nb):
        g, endx = x0 + bb + 0.002, x1 - bb - 0.002
        while g < endx - 1e-6:
            g2 = min(endx, g + rng.uniform(3.2, 5.2))
            if endx - g2 < 1.6:
                g2 = endx
            _board(J, rng, tp, fX, edges[i] + rng.uniform(0.0012, 0.003), edges[i + 1] - rng.uniform(0.0012, 0.003), g + 0.001, g2 - rng.uniform(0.0008, 0.0025),
                   top - rng.uniform(0, 0.0012), th, wearv=0.25 + 0.5 * (i in (0, nb - 1)))
            g = g2
    fY = J.frame((0, 0, 0), J.neg(X), Z, Y)
    for xa, xb in ((x0, x0 + bb), (x1 - bb, x1)):
        _board(J, rng, tp, fY, -xb, -xa, -hw - 0.004, hw + 0.004, top, th + 0.002, wearv=0.7, rnd=0.008)
        for i in range(nb):
            for f in (0.3, 0.7):
                yy = edges[i] + (edges[i + 1] - edges[i]) * f
                xp = xa + (0.045 if xa == x0 else bb - 0.045)
                J.peg(tp, (xp + rng.uniform(-0.004, 0.004), yy, top - 0.0015), Z, r=0.006, proud=0.0012)
    inset = min(0.75, length * 0.2)
    ntr = max(2, int(round((length - 2 * inset) / 2.3)) + 1)
    txs = np.linspace(x0 + inset, x1 - inset, ntr)
    sw = min(1.0, width / 1.2)                                # trestles are narrowed for a narrow table
    zs0, zs1 = 0.1, top - th - 0.055
    t = np.linspace(0, 1, 49)
    wprof = (0.275 - 0.135 * np.sin(PI * t) ** 1.2 + 0.14 * t ** 4 + 0.036 * np.exp(-((t - 0.46) / 0.03) ** 2) + 0.02 * np.exp(-((t - 0.1) / 0.03) ** 2)) * sw
    zz = zs0 + (zs1 - zs0) * t
    slab = np.vstack([np.column_stack([wprof, zz]), np.column_stack([-wprof[::-1], zz[::-1]])])
    for j, x in enumerate(txs):
        tk = 0.035 * rng.uniform(0.95, 1.05)
        fT = J.frame((x, 0, 0), Y, Z, X)
        holes = [J.rect(-0.027, 0.027, 0.262, 0.388), J.foils((0, zs0 + (zs1 - zs0) * 0.75), 0.085 * sw, 4, PI / 4, 0.56, 0.44, 64)]
        tb.plate(slab, holes, fT, -tk, tk, grain=(0, 1))
        tt = np.linspace(-1, 1, 41)
        topz = 0.115 - 0.06 * J.smooth(np.abs(tt), 0.55, 1.0) + 0.012 * np.exp(-((np.abs(tt) - 0.58) / 0.05) ** 2)
        f43, f27, f25 = 0.43 * sw, 0.27 * sw, 0.25 * sw
        foot = np.vstack([np.column_stack([tt * f43, topz])[::-1], [(-f43, 0.0), (-f27, 0.0), (-f25, 0.018), (f25, 0.018), (f27, 0.0), (f43, 0.0)]])
        tb.plate(foot, [], fT, -0.055, 0.055, grain=(1, 0), wear=0.4)
        c54, c45 = min(0.54, hw - 0.04), min(0.45, hw - 0.1)
        cleat = [(-c54, top - th), (-c54, top - th - 0.022), (-c45, top - th - 0.062), (c45, top - th - 0.062), (c54, top - th - 0.022), (c54, top - th)]
        tb.plate(cleat, [], fT, -0.045, 0.045, grain=(1, 0))
        for sgx in (-1, 1):
            for yy, zc in ((-0.07, 0.07), (0.07, 0.07), (-0.12 * sw, top - th - 0.03), (0.12 * sw, top - th - 0.03)):
                J.peg(tb, (x + sgx * (0.055 if zc < 0.2 else 0.045), yy + rng.uniform(-0.005, 0.005), zc), (sgx, 0, 0), r=0.0065)
        sides = (-1, 1) if j in (0, len(txs) - 1) else ((1,) if j % 2 else (-1,))
        for sg in sides:
            kx = x + sg * (tk + 0.013)
            stn = [(0.2, 0.008, 0.016, 0.003), (0.46, 0.014, 0.016, 0.003), (0.475, 0.012, 0.014, 0.004)]
            J.post(tb, J.frame((kx, 0, 0), X, Y, (sg * 0.035, 0, 1)), stn, wear=0.5)
    cuts = np.linspace(txs[0] - 0.22, txs[-1] + 0.22, max(2, int(round((txs[-1] - txs[0]) / 5.0)) + 1))
    for a, b in zip(cuts[:-1], cuts[1:]):
        J.stopped(tb, J.frame((0, 0, 0.325), Y, Z, X), 0.024, 0.058, a + 0.002, b - 0.002, c=0.012, stop=min(0.3, (b - a) * 0.12), wear=0.5)
    out = [tp.obj(name + "_Top", col, mats.dark_oak("table"), bevel=0.0015), tb.obj(name + "_Trestles", col, mats.dark_oak("oak"), bevel=0.003)]
    if benches:
        out += _benches(J, rng, col, name + "_Benches", x0, x1, hw + bench_gap, bench_top, seed)
    core.place(out, centre, rot_z)
    return out


def _benches(J, rng, col, name, x0, x1, by, bt, seed, sides=(-1, 1)):
    X, Y = J.X, J.Y
    be = J.Asm(seed + 2)
    nben = max(1, int(round((x1 - x0) / 3.0)))
    Lb = (x1 - x0 - (nben - 1) * 0.07) / nben
    tl = np.linspace(0, 1, 33)
    for side in sides:
        for b in range(nben):
            bx0 = x0 + b * (Lb + 0.07) + rng.uniform(-0.015, 0.015)
            yb = side * by + rng.uniform(-0.012, 0.012)
            _board(J, rng, be, J.frame((0, yb, 0), Y, Z, X), -0.155, 0.155, bx0, bx0 + Lb, bt, 0.048, cup=0.0035, wearv=0.75, rnd=0.009)
            e = min(0.3, Lb * 0.18)
            legs = [bx0 + e, bx0 + Lb - e] if Lb < 1.9 else [bx0 + e, bx0 + Lb / 2, bx0 + Lb - e]
            hl = bt - 0.048
            for lx in legs:
                half = 0.135 + 0.02 * (1 - tl) ** 2 + 0.012 * np.exp(-((tl - 0.62) / 0.04) ** 2)
                zl = hl * tl
                ta_ = np.linspace(-1, 1, 25)
                archz = 0.17 * (1 - np.abs(ta_) ** 1.7) ** 0.6 * (1 - 0.15 * np.abs(ta_))
                outline = np.vstack([np.column_stack([half, zl]), np.column_stack([-half[::-1], zl[::-1]]), np.column_stack([ta_ * 0.075, archz])])
                be.plate(outline, [], J.frame((lx, yb, 0), Y, Z, X), -0.021, 0.021, grain=(0, 1), wear=0.3)
                for sy in (-1, 1):
                    J.box(be, J.frame((lx, yb + sy * 0.07, 0), X, Y, Z), -0.02, 0.02, -0.03, 0.03, bt - 0.02, bt + rng.uniform(0.0, 0.0018) - 0.0012, c=0.002, wear=0.8)
            for sy in (-1, 1):
                la, lb2 = bx0 + e * 0.4, bx0 + Lb - e * 0.4
                u = np.linspace(0, 1, 13)
                endz = hl - 0.1 + 0.075 * (1 - u) ** 2
                ee = min(0.14, (lb2 - la) * 0.2)
                outline = np.vstack([[(la, hl), (lb2, hl)], np.column_stack([lb2 - ee * u, endz]), np.column_stack([la + ee * u[::-1], endz[::-1]])])
                be.plate(outline, [], J.frame((0, yb + sy * 0.118, 0), X, Z, Y), -0.012, 0.012, grain=(1, 0))
                for lx in legs:
                    for dz_ in (0.03, 0.07):
                        J.peg(be, (lx + rng.uniform(-0.004, 0.004), yb + sy * 0.13, hl - dz_), (0, sy, 0))
    return [be.obj(name, col, mats.dark_oak("bench"), bevel=0.0022)]


def bench(col, name, centre, length, rot_z=0.0, seat=0.48, seed=1):
    """One plank bench on shaped board legs with pegged aprons, `length` long along x turned by rot_z. Returns [object]."""
    J = _J()
    out = _benches(J, np.random.default_rng(seed), col, name, -length / 2, length / 2, 0.0, seat, seed, sides=(1,))
    return core.place(out, centre, rot_z)
