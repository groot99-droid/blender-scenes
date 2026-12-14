"""Assembles the rebuilt 13 Miller's Court (millers2) and saves sets/millers_court2.blend.

Run:  blender -b --python millers_court2.py [-- part,part,...]      (default: every builder part file present in millers2/)
build_room(col, spec) builds the room itself from setkit.victorian and returns the lights its flames cast; the test harness
millers2/test_part.py calls it too. Builder parts: millers2/<part>.py (see millers2/spec.py OWNS and millers2/BRIEFS.md).
Controls (empty MILLERS2_CONTROLS): candle, fire, court (the lamp outside), haze, each 0..1.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "millers2"), str(HERE)]
P = "MILLERS2_Room_"
PARTS = ("bed", "linen")
CLOSE = {"Hearth": ((-0.75, -0.25, 0.95), (-1.85, 0.05, 0.55), 26), "Table": ((0.1, 0.85, 1.2), (-0.8, 1.5, 0.8), 30), "PaperTorn": ((0.3, -0.6, 1.4), (-0.4, -1.85, 1.35), 24),
         "SmallWindow": ((0.35, 0.95, 1.5), (0.15, 1.85, 1.4), 24), "Corner": ((-0.5, 0.2, 1.5), (-1.8, 1.6, 1.2), 22), "DoorWall": ((-1.2, -1.2, 1.5), (1.0, 1.85, 1.1), 20)}


# the cracks that run from each hole in spec.HOLES: (corner of the hole it starts at, [(x, z), ...] out to the edge of the pane)
CRACKS = {"large": [(2, [(-1.424, 1.150), (-1.398, 1.085), (-1.402, 0.9875)]), (4, [(-1.268, 1.190), (-1.205, 1.112), (-1.118, 1.040), (-1.092, 0.9875)]),
                    (6, [(-1.205, 1.276), (-1.130, 1.262), (-1.008, 1.205)]), (8, [(-1.190, 1.372), (-1.110, 1.385), (-1.008, 1.372)])],
          "small": [(2, [(0.372, 1.052), (0.450, 1.058)]), (3, [(0.378, 1.124), (0.412, 1.170), (0.450, 1.186)]), (5, [(0.338, 1.212), (0.352, 1.290), (0.340, 1.4105)]),
                    (7, [(0.248, 1.240), (0.208, 1.302)])]}


def broken_glass(col, name, room, op, key, spec):
    """Takes out the broken pane that sash_window made and puts in old glass that is mostly whole: the hole of spec.HOLES in its
    corner, cracks running from it, every piece a hair out of true so that the cracks catch the light."""
    import bmesh
    import numpy as np
    from setkit import victorian as vic
    fr, M, rnd = vic._fr(), vic._frm(), np.random.default_rng(5 if key == "large" else 8)
    mtx = room.matrix(2, (op.a0 + op.a1) / 2)
    (sash, r, c), = [k for k, v in spec.BROKEN[key].items() if v == "hole"]
    (cx, cy, cz), w, h = vic.pane_at(room, 2, op, sash, r, c, **spec.PANES)
    glass = next(o for o in col.all_objects if o.name.startswith(P + "Window_" + key) and "Glass" in o.name)
    bm = bmesh.new()
    bm.from_mesh(glass.data)
    W = glass.matrix_world
    gone = [v for v in bm.verts if abs((W @ v.co).x - cx) < w / 2 + 0.012 and abs((W @ v.co).z - cz) < h / 2 + 0.012 and abs((W @ v.co).y - cy) < 0.02]
    bmesh.ops.delete(bm, geom=gone, context="VERTS")
    bm.to_mesh(glass.data)
    bm.free()
    xa, xb, za, zb = cx - w / 2 - 0.002, cx + w / 2 + 0.002, cz - h / 2 - 0.002, cz + h / 2 + 0.002
    snap = lambda p: (xa if p[0] < xa + 0.006 else xb if p[0] > xb - 0.006 else p[0], za if p[1] < za + 0.006 else zb if p[1] > zb - 0.006 else p[1])
    hole = [snap(p) for p in spec.HOLES[key]]
    cracks = [(i, [snap(q) for q in pts]) for i, pts in CRACKS[key]]
    corners = [(xa, za), (xb, za), (xb, zb), (xa, zb)]

    def along(p):                                                              # how far round the pane's edge a point is, anticlockwise
        x, z = p
        return (x - xa) if z == za else (xb - xa) + (z - za) if x == xb else (xb - xa) + (zb - za) + (xb - x) if z == zb else 2 * (xb - xa) + (zb - za) + (zb - z)
    full = 2 * (xb - xa + zb - za)
    # the hole's jagged side runs clockwise round the glass that is left: the ends on the pane's edge close the first and last pieces
    jag = [(i, p) for i, p in enumerate(hole) if p not in corners]
    if key == "small":
        jag = jag[::1]
    ends = [jag[0][0], jag[-1][0]]
    cuts = [(ends[0], [])] + cracks + [(ends[1], [])]
    gg = fr.G(91 if key == "large" else 92, uv=True)
    for (i0, c0), (i1, c1) in zip(cuts, cuts[1:]):
        rim = [hole[i] for i in range(i0, i1 + 1)]
        a, b = (c1[-1] if c1 else hole[i1]), (c0[-1] if c0 else hole[i0])          # from the second crack's foot round the edge to the first's
        s0, s1 = along(b), along(a)
        s1 += full if s1 < s0 else 0
        between = [q for s, q in sorted(((along(q) + (full if along(q) < s0 else 0), q) for q in corners)) if s0 < s < s1]
        poly = list(c0) + between + list(reversed(c1)) + list(reversed(rim))
        clean = [p for k, p in enumerate(poly) if p != poly[k - 1]]
        mid = np.mean(clean, 0)
        shrunk = [tuple(np.asarray(p) + (mid - np.asarray(p)) / max(np.linalg.norm(mid - np.asarray(p)), 1e-6) * 0.00035) for p in clean]
        q = room.matrix(2, (op.a0 + op.a1) / 2).translation.x
        gg.pane([(x - q, z) for x, z in shrunk], 0.092 if sash == "L" else 0.144, 0.002, 0, (xa - q, xb - q, za, zb), None, tuple(rnd.uniform(-0.006, 0.006, 2)))
    with vic._as(fr, name):
        return fr.put(col, "Glass", gg, [M["g_clear"]], mtx, 0.0003)


def build_room(col, spec, only=None):
    from setkit import core, floor, victorian as vic
    S, LIGHTS = spec, []

    def add(r):
        LIGHTS.extend(r[1])
        return r[0]
    door, small, large = vic.Opening(*S.DOOR), vic.Opening(*S.WIN_SMALL), vic.Opening(*S.WIN_LARGE)
    sc = S.FIRE["scale"]
    af = S.Y1 - S.FIRE["y"]
    room = vic.Room([(S.X0, S.Y0), (S.X1, S.Y0), (S.X1, S.Y1), (S.X0, S.Y1)], {2: [door, small, large], 3: [vic.fire_opening(af, sc)]})
    smoke = [(S.CANDLE[0], S.CANDLE[1], 1.3), (S.X0, S.FIRE["y"], 0.95)]
    deal = (0.085, 0.07, 0.05)                                                    # the landlord's brown paint, long ago

    vic.board_floor(col, P + "Floor", S.X0, S.Y0, S.X1, S.Y1, hearth=("W", S.FIRE["y"], 1.3 * sc, S.FIRE["hearth"]), width=0.17, seed=3,
                    paths=[([(1.3, 1.8), (0.9, 0.9), (-0.2, 0.3), (-1.0, 0.1)], 0.35, 1.0), ([(0.5, 0.4), (0.55, -1.0)], 0.3, 0.8), ([(-0.4, 0.2), (-0.4, -1.1)], 0.28, 0.6)])
    vic.plaster_wall(col, P + "Plaster", room, 0.0, S.H, colour=(0.3, 0.3, 0.235), rising=0.5, damp=[(2, 3.5, 2.2, 0.5), (0, 2.1, 1.5, 0.55), (2, 1.15, 2.25, 0.35)],
                     lost=[(2, 1.18, 0.55, 0.26), (0, 2.35, 0.62, 0.3), (2, 2.15, 2.2, 0.16)], flames=smoke, cracks=0.9, reveal=S.WALL_T, seed=2)
    vic.papered_wall(col, P + "FirePaper", room, 0.13, S.H - 0.004, walls=(3,), tint=(0.9, 0.9, 0.82), smoke=0.5, rising=0.28, damp=[(3, 3.5, 2.1, 0.6)],
                     torn=[(3, 3.45, 2.3, 0.28), (3, 0.5, 0.35, 0.2)], flames=smoke, lifting=0.3, seed=4)
    vic.papered_wall(col, P + "SouthPaper", room, 0.13, S.H - 0.004, walls=(0,), spans={0: (0.0, 2.3)}, tint=(0.95, 0.93, 0.83), smoke=0.3, rising=0.7, damp=[(0, 1.9, 1.5, 0.7)],
                     torn=[(0, 2.35, 2.3, 0.5), (0, 2.4, 1.5, 0.42), (0, 2.35, 0.7, 0.6), (0, 1.75, 0.2, 0.45), (0, 1.2, 2.45, 0.22)], flames=smoke, lifting=0.5, seed=5)
    vic.matchboard(col, P + "Partition", room, 1, 0.01, room.length(1) - 0.01, 0.0, S.H, board=0.16, paint=(0.17, 0.18, 0.14), ledges=(0.16, 1.55), seed=6)
    vic.moulding(col, P + "Skirting", room, "plain_skirting", 0.0, 0.9, paint=deal, walls=(0, 2, 3), wear=0.7, dirt=0.8, seed=7)
    vic.ceiling(col, P + "Ceil", S.X0, S.Y0, S.X1, S.Y1, S.H, colour=(0.3, 0.27, 0.2), flames=smoke, damp=[(-1.5, 1.5, 0.6), (0.6, 1.8, 0.5)], lost=[(0.15, 1.45, 0.24)], cracks=1.0, seed=8)

    vic.panelled_door(col, P + "Door", room, 2, door, paint=(0.06, 0.05, 0.035), hinge=1, depth=0.14, seed=9)
    for name, op, sd in (("small", small, 10), ("large", large, 11)):
        vic.sash_window(col, P + "Window_" + name, room, 2, op, paint=(0.2, 0.185, 0.14), depth=S.WALL_T, broken=S.BROKEN[name], seed=sd, **S.PANES)
        broken_glass(col, P + "BrokenPane_" + name, room, op, name, S)
        for (sash, r, c), kind in S.BROKEN[name].items():
            if kind == "hole":
                print("BROKEN PANE", name, [round(v, 3) if not isinstance(v, tuple) else tuple(round(q, 3) for q in v) for v in vic.pane_at(room, 2, op, sash, r, c, **S.PANES)])
    vic.brickwork(col, P + "CourtFace", room, 2, 0.0, 3.0, outside=S.WALL_T, colour=(0.14, 0.1, 0.065), seed=12)                       # the court side of this wall, and the wall opposite
    vic.brickwork(col, P + "CourtOpposite", vic.Room([(3.6, 5.1), (-4.6, 5.1)], closed=False), 0, 0.0, 4.2, dado=None, paint=(0.34, 0.33, 0.29), rising=0.8, seed=13)
    floor.flagstones(col, P + "CourtPaving", core.rect(-3.4, S.Y1 + S.WALL_T, 3.0, 5.1), seed=14, damp=1.6)
    LIGHTS.append(("Court_lamp", (0.75, 4.3, 2.7), 260.0, (1.0, 0.68, 0.36), 0.12))
    LIGHTS.append(("Fire_bounce", (0.3, -0.2, 1.1), 17.0, (1.0, 0.66, 0.38), 0.40))                   # what the fire throws back off the walls into the bed corner
    LIGHTS.append(("Court_spill", (-0.1, 3.5, 2.35), 120.0, (0.62, 0.74, 1.0), 0.25))              # the cold light that falls through the panes onto the bed
    LIGHTS.append(("Court_sky", (-0.9, 3.3, 3.6), 90.0, (0.5, 0.66, 1.0), 0.6))              # foggy sky down the well of the court

    add(vic.fireplace(col, P + "Fire", room, 3, af, sc, hearth=S.FIRE["hearth"], dress=("irons", "scuttle"), watts=55.0, seed=1))
    vic.ware(col, P + "Kettle", [("kettle", (S.X0 + 0.34, S.FIRE["y"] + 0.47, 0.004), dict(rot=-0.9, s=0.95))], seed=3)
    sh = 1.45 * sc
    x = S.X0 + 0.1
    vic.ware(col, P + "MantelWare", [("jar", (x, 0.42, sh)), ("cup", (x + 0.01, 0.22, sh)), ("stone", (x - 0.01, -0.46, sh)), ("bitters", (x + 0.01, -0.36, sh), dict(fill=0.4)), ("tin_mug", (x, -0.2, sh))], seed=4)
    vic.framed_print(col, P + "Print", room, 3, af - 0.02, 1.5, 0.56, 0.42, "victorian/print_cottage.png", style=1, glazed=False, seed=5)
    vic.bill(col, P + "Ballad", room, 0, 0.78, 1.55, 0.27, 0.36, "victorian/print_ballad_sheet.png", peel=((1, 0, 0.08, 1.2), (0, 1, 0.03, 0.8)), lift=0.004, crook=0.03, seed=6)
    vic.bill(col, P + "MemorialCard", room, 1, 2.55, 1.42, 0.17, 0.23, "victorian/print_memorial_card.png", peel=(), lift=0.024, crook=-0.02, tear=0.1, stain=0.3, seed=7)
    vic.bill(col, P + "Photograph", room, 3, 2.62, 1.42, 0.1, 0.155, "victorian/photo_woman_bonnet.png", peel=(), lift=0.004, crook=0.04, tear=0.0, stain=0.3, seed=8)

    cu = S.CUPBOARD
    vic.cupboard(col, P + "Cupboard", room, 3, S.Y1 - cu["y"], cu["width"], cu["height"], cu["depth"], ajar=14, paint=(0.11, 0.085, 0.05), seed=2)
    xc, yc, zc = S.X0 + 0.2, cu["y"], cu["height"]
    vic.ware(col, P + "CupboardWare", [("plates", (xc, yc + 0.2, zc), dict(n=3)), ("bowl", (xc + 0.06, yc - 0.06, zc)), ("cup", (xc + 0.1, yc - 0.24, zc)), ("case", (xc - 0.05, yc - 0.33, zc), dict(fill=0.0))], seed=9)
    vic.shelf(col, P + "Shelf", room, 3, S.Y1 - yc, 1.74, 0.7, 0.16, seed=3)
    vic.ware(col, P + "ShelfWare", [("jar", (S.X0 + 0.1, yc + 0.24, 1.74)), ("jar", (S.X0 + 0.1, yc + 0.06, 1.74), dict(s=0.8)), ("tin_mug", (S.X0 + 0.11, yc - 0.1, 1.74)), ("gin", (S.X0 + 0.09, yc - 0.26, 1.74), dict(fill=0.0))], seed=10)
    t, b = S.TABLE, S.STAND
    vic.table(col, P + "Table", (t["x"], t["y"]), t["w"], t["d"], t["top"], yaw=0.03, seed=4)
    vic.table(col, P + "Stand", (b["x"], b["y"]), b["size"], b["size"], b["top"], yaw=-0.06, legs="square", drawer=False, wood_key="wood", seed=5)
    z = t["top"]
    add(vic.bottle_candle(col, P + "CandleBottle", S.CANDLE, 0.08, watts=20.0, seed=2))
    vic.ware(col, P + "TableWare", [("cup", (-0.38, 1.22, z)), ("plates", (-0.6, 1.2, z), dict(n=1, r=0.095)), ("pewter", (-0.28, 1.46, z), dict(beer=False)), ("gin", (-0.5, 1.53, z), dict(fill=0.25))], seed=11)
    vic.newspaper(col, P + "News", (-0.78, 1.16, z), yaw=0.35, width=0.24, height=0.17, seed=3)
    vic.ware(col, P + "StandWare", [("basin", (b["x"], b["y"], b["top"]), dict(s=0.8)), ("tumbler", (b["x"] - 0.16, b["y"] + 0.15, b["top"]))], seed=12)
    for i, ((xy, yaw), kind) in enumerate(zip(S.CHAIRS, ("windsor", "lath"))):
        vic.chair(col, f"{P}Chair{i}", xy, yaw, kind, seed=6 + i)
    return [(n, p, w, (1.0, 0.7, 0.42) if n.startswith(P) else (1.0, 0.5, 0.2) if n.startswith("Fire_room") else c, r) for n, p, w, c, r in LIGHTS]


if __name__ == "__main__":
    import spec
    from setkit import assemble
    assemble.run("MILLERS2", "millers2", "millers_court2.blend", spec, build_room, PARTS, {"candle": (P,), "fire": ("Fire",), "court": ("Court",)},
                 night=((0.03, 0.045, 0.08), 0.35), haze=0.01, close=CLOSE, first="Door", exposure=1.0)
