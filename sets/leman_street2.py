"""Assembles the rebuilt Leman Street police station (leman2) and saves sets/leman_street2.blend.

Run:  blender -b --python leman_street2.py [-- part,part,...]      (default: every builder part file present in leman2/)
build_room(col, spec) builds the charge room, the cell passage and the middle cell from setkit and returns the lights its
flames cast; the test harness leman2/test_part.py calls it too. Builder parts: leman2/<part>.py (spec.OWNS, BRIEFS.md).
Controls (empty LEMAN2_CONTROLS): gas, fire (the stove), street (blue lamp, street lamp, yard), haze, each 0..1.
"""
import math
import sys
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "leman2"), str(HERE)]
P = "LEMAN2_Room_"
PARTS = ("desk", "cells")
CLOSE = {"Pegs": ((-2.75, 2.6, 1.55), (-4.5, 2.6, 1.45), 26), "Bench": ((-2.7, 1.2, 1.35), (-4.3, -0.7, 0.6), 26), "CellBed": ((0.9, 6.5, 1.45), (-0.25, 8.4, 0.6), 22),
         "ChargeBook": ((2.75, 0.25, 1.75), (2.08, -0.5, 1.4), 38),
         "NoticeBoard": ((-2.9, -1.9, 1.75), (-4.5, -2.15, 2.1), 24), "Dado": ((-0.2, 2.3, 1.45), (0.8, 3.5, 1.2), 28), "Pendant": ((-2.9, -1.6, 1.7), (-1.9, -0.7, 2.5), 30),
         "StreetWall": ((1.2, 1.6, 1.6), (-1.6, -3.5, 1.5), 18), "NorthWall": ((-0.6, -0.6, 1.6), (-1.4, 3.5, 1.5), 18), "Doorway": ((-2.5, 1.4, 1.6), (-2.8, 5.7, 1.4), 20),
         "PassageEnd": ((3.6, 4.5, 1.6), (-3.5, 4.9, 1.2), 18), "CellIn": ((0.5, 5.1, 1.6), (-0.2, 8.7, 1.1), 18), "EastWall": ((0.9, 0.9, 1.75), (4.5, -0.6, 1.6), 20)}


def build_room(col, spec, only=None):
    from setkit import core, floor, metal, victorian as vic
    S, LIGHTS = spec, []
    rooms = set(only or S.ROOMS)

    def add(r):
        LIGHTS.extend(r[1])
        return r[0]
    oak = (0.06, 0.034, 0.018)
    lime, tar = (0.46, 0.45, 0.39), (1.15, (0.06, 0.042, 0.03))                  # cells: limewash over a tarred band
    green = (0.018, 0.1, 0.045)
    if "charge" in rooms:
        street, wins, cells = vic.Opening(*S.STREET_DOOR), [vic.Opening(*w) for w in S.WINDOWS], vic.Opening(*S.TO_CELLS)
        room = vic.Room([(S.X0, S.Y0), (S.X1, S.Y0), (S.X1, S.Y1), (S.X0, S.Y1)], {0: [street, *wins], 2: [cells]})
        pend = [(S.DESK_LAMP[0], S.DESK_LAMP[1], 2.2, math.pi / 2), (-1.9, -0.75, 2.4, 0.25)]
        brk = [(3, 3.7, "globe"), (1, 2.3, "globe"), (1, 6.45, "opal"), (2, 4.75, "tulip"), (0, 0.4, None), (0, 5.6, "globe")]        # wall, a, shade
        smoke = [vic.flame_at(room, w, a, 2.4) for w, a, _ in brk] + [(x, y, z + 0.1) for x, y, z, _ in pend]
        vic.board_floor(col, P + "Floor", S.X0, S.Y0, S.X1, S.Y1, along="x", width=0.15, seed=3,
                        paths=[([(-0.2, -3.4), (0.2, -1.6), (1.1, -0.2)], 0.5, 1.0), ([(1.15, -2.2), (1.15, 2.0)], 0.35, 0.9), ([(1.1, 0.2), (-1.0, 1.2), (-2.7, 3.4)], 0.45, 0.9), ([(-3.7, -2.6), (-3.7, 1.4)], 0.3, 0.7)])
        vic.plaster_wall(col, P + "Plaster", room, S.DADO - 0.05, S.H, colour=(0.4, 0.34, 0.215), damp=[(3, 0.3, 3.3, 0.6), (0, 8.8, 2.9, 0.5)], lost=[(0, 3.05, 3.05, 0.16)], flames=smoke, cracks=0.45, reveal=0.1, seed=2)
        vic.tile_dado(col, P + "Dado", room, 0.15, 7, odd=[(2, 5.05, 5.35, 0.45, 0.75, (0.03, 0.12, 0.05)), (3, 0.9, 1.05, 0.9, 1.2, (0.36, 0.31, 0.19)), (1, 1.65, 1.8, 0.3, 0.45, (0.03, 0.12, 0.05))], seed=3)
        vic.moulding(col, P + "Skirting", room, "plain_skirting", 0.0, 1.05, paint=oak, wear=0.6, dirt=0.6, seed=4)
        vic.moulding(col, P + "DadoCap", room, "dado_cap", S.DADO, paint=oak, seed=5)
        vic.moulding(col, P + "Cornice", room, "cornice", S.H - 0.17 * 1.25, 1.25, flames=smoke, seed=6)
        vic.ceiling(col, P + "Ceil", S.X0, S.Y0, S.X1, S.Y1, S.H, colour=(0.36, 0.31, 0.2), flames=smoke, damp=[(-4.0, 3.1, 0.7)], cracks=0.7, seed=7)
        vic.panelled_door(col, P + "StreetDoor", room, 0, street, paint=(0.02, 0.028, 0.06), depth=0.3, fanlight=True, leaves=2, seed=8)
        vic.panelled_door(col, P + "ToCells", room, 2, cells, paint=oak, depth=0.25, leaves=0, seed=9)
        for i, w in enumerate(wins):
            vic.sash_window(col, f"{P}Window{i}", room, 0, w, cols=3, rows=2, paint=(0.05, 0.036, 0.022), depth=0.35, trim="moulded", frosted=True, bars=9, seed=10 + i,
                            broken={("L", 1, 2): "crack"} if i else None)
        LIGHTS.append(("Street_blue_lamp_seen", (-0.2, S.Y0 - 0.75, 2.95), 130.0, (0.16, 0.36, 1.0), 0.12))
        LIGHTS.append(("Street_lamp", (-3.0, S.Y0 - 2.4, 3.2), 420.0, (1.0, 0.66, 0.34), 0.15))
        LIGHTS.append(("Street_lamp_east", (3.4, S.Y0 - 2.6, 3.2), 260.0, (0.6, 0.72, 1.0), 0.3))

        pf = S.PLATFORM                                                           # the raised floor behind the desk
        objs = vic.board_floor(col, P + "Platform", pf["x0"], pf["y0"], pf["x1"] - 0.02, pf["y1"], along="y", width=0.15, paths=[([(2.6, -2.2), (2.6, 2.0)], 0.4, 1.0)], seed=12)
        core.place(objs, (0, 0, pf["z"]))
        rise = vic.Room([(pf["x0"], pf["y1"]), (pf["x1"], pf["y1"])], closed=False), vic.Room([(pf["x1"], pf["y0"]), (pf["x0"], pf["y0"])], closed=False)
        for k, r in enumerate(rise):
            vic.moulding(col, f"{P}Riser{k}", r, [(-0.02, 0.0), (0.012, 0.0), (0.012, 0.175), (0.03, 0.18), (0.034, 0.19), (0.034, 0.206), (0.028, 0.213), (-0.02, 0.213)], 0.0, paint="deal", wear=0.8, seed=13 + k)

        for i, (x, y, z, r) in enumerate(pend):
            add(vic.gas_pendant(col, f"{P}Pendant{i}", x, y, S.H, z, arms=2, reach=0.34, rot_z=r, shade=None if i == 0 else "globe", cone=green if i == 0 else None, watts=130.0 if i == 0 else 62.0, seed=3 + i))
        for i, (w, a, shade) in enumerate(brk):
            add(vic.gas_bracket(col, f"{P}Bracket{i}", room, w, a, 2.4, shade, lever=0.5 * i, lit=i != 4, watts=42.0, seed=5 + i))

        # ---- notices: a full baize board, and bills pasted straight on the distemper
        vic.notice_board(col, P + "Board", room, 3, 5.6, 2.24, 2.1, 1.31, seed=1)
        B = "print/police_%s.png"
        pins = [("02_murder_100_reward", -0.74, 0.16, 0.5, 0.71), ("01_police_notice_occupier", -0.2, 0.2, 0.43, 0.61), ("06_wanted_description_man", 0.27, 0.13, 0.4, 0.57), ("05_caution_to_women", 0.75, 0.2, 0.44, 0.62),
                ("09_found_and_lost_property", -0.26, -0.39, 0.31, 0.44), ("08_coroners_inquest", 0.12, -0.41, 0.29, 0.41), ("10_licensing_notice", 0.55, -0.4, 0.33, 0.45)]
        for i, (f, dx, dz, w, h) in enumerate(pins):
            vic.bill(col, f"{P}Pinned{i}", room, 3, 5.6 - dx, 2.24 + dz, w, h, B % f, peel=(((0, 1)[i % 2], 0, 0.05 + 0.02 * (i % 3), 1.0),), lift=0.012 + 0.0016 * (i % 3), crook=(-1) ** i * 0.012 * (1 + i % 3), tear=0.25, stain=0.3 + 0.1 * (i % 4), seed=20 + i)
        for i, (w, a, z, ww, f) in enumerate([(2, 0.62, 2.12, 0.55, "03_ghastly_murder_east_end"), (2, 1.3, 2.08, 0.5, "04_facsimile_letter"), (2, 1.95, 2.14, 0.53, "07_vigilance_committee_reward"), (2, 3.15, 2.05, 0.47, "05_caution_to_women"),
                                              (3, 3.1, 2.1, 0.48, "02_murder_100_reward"), (1, 3.05, 2.15, 0.46, "01_police_notice_occupier")]):
            vic.bill(col, f"{P}Bill{i}", room, w, a, z, ww, ww * 1.414, B % f, peel=((i % 2, 1 - i % 2, 0.07, 1.1),), rip=(1, 0, 0.07) if i == 1 else None, crook=(-1) ** i * 0.015, tear=0.8, stain=0.5 + 0.08 * i, seed=30 + i)
        vic.clock(col, P + "Clock", room, 1, 0.6, 2.35, 0.46, 0.92, seed=2)

        # ---- behind the desk, and chairs
        vic.cupboard(col, P + "Cupboard", room, 1, 2.3, 1.9, 0.92, 0.42, doors=4, paint=oak, z=pf["z"], seed=3)
        zt = pf["z"] + 0.92
        vic.ware(col, P + "CupboardWare", [("stone", (4.3, -1.95, zt)), ("jug", (4.28, -0.5, zt)), ("cup", (4.2, -0.72, zt)), ("cup", (4.26, -0.86, zt)), ("tin_mug", (4.18, -1.78, zt))], seed=4)
        vic.newspaper(col, P + "News", (4.22, -1.3, zt), yaw=1.75, art="print/newspaper_02_aldgate_mercury.png", seed=5)
        vic.chair(col, P + "DeskChair", (2.95, 0.5), 1.75, "windsor", z=pf["z"], seed=6)
        vic.chair(col, P + "PublicChair", (0.95, 3.0), 2.5, "lath", seed=7)

        x, y = S.STOVE
        LIGHTS.append(("Fire_stove", (x, y - 0.62, 0.42), 45.0, (1.0, 0.42, 0.12), 0.12))

    if "passage" in rooms:
        ds, w2 = S.CELL_DOORS, S.CELL_DOOR["w"] / 2
        front = vic.Opening(S.X1 - S.TO_CELLS[1] - S.X0, S.X1 - S.TO_CELLS[0] - S.X0, 0.0, S.TO_CELLS[3])
        doors = [vic.Opening(S.X1 - x - w2, S.X1 - x + w2, 0.0, S.CELL_DOOR["h"], rough=0.0) for x in ds]
        pas = vic.Room([(S.X0, S.PY0), (S.X1, S.PY0), (S.X1, S.PY1), (S.X0, S.PY1)], {0: [front], 2: doors})
        jets = [(3.5, None), (7.2, None)]
        smoke = [vic.flame_at(pas, 0, a, 2.3) for a, _ in jets]
        floor.flagstones(col, P + "PassageFloor", core.rect(S.X0, S.Y1 + 0.02, S.X1, S.PY1 + 0.15), seed=40, paths=[([(-2.7, 3.6), (-2.4, 4.7), (4.2, 4.7)], 0.5, 1.0)], damp=0.8)
        for w in range(4):
            vic.brickwork(col, f"{P}PassageBrick{w}", pas, w, 0.0, S.CELL_H, paint=lime, dado=tar, rising=0.45, flames=smoke, reveal={0: 0.02, 2: S.CELL_DOOR["wall"]}.get(w, 0.0), seed=41 + w)
        vic.ceiling(col, P + "PassageCeil", S.X0, S.PY0, S.X1, S.PY1, S.CELL_H, colour=(0.36, 0.34, 0.28), flames=smoke, damp=[(3.6, 5.2, 0.8)], lost=[(3.2, 5.4, 0.25)], seed=45)
        vic.panelled_door(col, P + "PassageCasing", pas, 0, front, paint=oak, depth=0.02, leaves=0, seed=46)
        for i, (a, sh) in enumerate(jets):
            add(vic.gas_bracket(col, f"{P}Jet{i}", pas, 0, a, 2.3, sh, watts=62.0, seed=50 + i))
        vic.bill(col, P + "PassageNotice", pas, 0, 5.4, 1.75, 0.36, 0.51, "print/police_10_licensing_notice.png", lift=0.002, stain=0.8, seed=52)
        vic.ware(col, P + "PassageBuckets", [("bucket", (4.15, 4.05, S.FLOOR["passage"])), ("bucket", (3.8, 3.98, S.FLOOR["passage"]))], seed=53)

    if "cell" in rooms:
        x0, y0, x1, y1 = S.CELL
        din = vic.Opening(-x0 - S.CELL_DOOR["w"] / 2, -x0 + S.CELL_DOOR["w"] / 2, 0.0, S.CELL_DOOR["h"], rough=0.0)
        high = vic.Opening(x1 - 0.32, x1 + 0.32, 2.35, 2.85, rough=0.0)
        cell = vic.Room([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], {0: [din], 2: [high]})
        floor.flagstones(col, P + "CellFloor", core.rect(x0, y0 - 0.16, x1, y1), seed=60, paths=[([(0, 5.9), (0, 7.8)], 0.4, 0.8)], damp=1.3)
        for w in range(4):
            vic.brickwork(col, f"{P}CellBrick{w}", cell, w, 0.0, S.CELL_H, paint=(0.42, 0.41, 0.35), dado=tar, rising=0.8, reveal=0.35 if w == 2 else 0.0, seed=61 + w)
        vic.ceiling(col, P + "CellCeil", x0, y0, x1, y1, S.CELL_H, colour=(0.34, 0.33, 0.28), damp=[(0.9, 8.2, 0.7)], seed=65)
        metal.bars(col, P + "CellWindowBars", [((-0.24 + 0.12 * k, y1 + 0.12, 2.33), (-0.24 + 0.12 * k, y1 + 0.12, 2.87)) for k in range(5)], (0.022, 0.022))
        metal.bars(col, P + "CellWindowCross", [((-0.34, y1 + 0.135, 2.6), (0.34, y1 + 0.135, 2.6), (0.04, 0.01))], round_=False)
        vic.ware(col, P + "CellBucket", [("bucket", (-1.05, 6.45, S.FLOOR["cell"]))], seed=66)
        LIGHTS.append(("Street_yard", (0.2, y1 + 1.9, 3.6), 1100.0, (0.5, 0.64, 1.0), 0.25))
        LIGHTS.append(("Street_cell_fill", (0.0, y1 - 0.35, 2.55), 60.0, (0.55, 0.68, 1.0), 0.25))      # the yard light scattered off the window reveal
    if "passage" in rooms and not only:                                           # the two side cells are not built: darkness behind their doors
        from setkit import mats
        me = bpy.data.meshes.new(P + "SideCellDark")
        v, fs = [], []
        for x in (S.CELL_DOORS[0], S.CELL_DOORS[2]):
            k = len(v)
            v += [(x - 0.6, S.PY1 + 0.31, -0.05), (x + 0.6, S.PY1 + 0.31, -0.05), (x + 0.6, S.PY1 + 0.31, 2.2), (x - 0.6, S.PY1 + 0.31, 2.2)]
            fs.append((k, k + 1, k + 2, k + 3))
        me.from_pydata(v, [], fs)
        me.materials.append(mats.plain("MAT_leman2_room_dark", (0.004, 0.004, 0.004), 1.0))
        core.link(col, me.name, me)
    return LIGHTS


def props(spec):
    """The kept stove, with a pipe carried up from its own stub and through the north wall, on an iron hearth plate."""
    import kit
    import numpy as np
    from setkit import metal
    f, at, col = "potbelly_stove.glb", spec.KEPT["potbelly_stove"], kit.collection("LEMAN2_Kept")
    x, y, z = at[0], at[1], 1.1
    if (HERE / "props" / f).exists():
        ob = kit.prop(f, "LEMAN2_Prop_Stove", at, 0.0, 1.3, col)
        V = np.array([ob.matrix_basis @ v.co for v in ob.data.vertices])
        top = V[V[:, 2] > 0.94 * V[:, 2].max()]
        x, y, z = (float(v) for v in ((top[:, 0].min() + top[:, 0].max()) / 2, (top[:, 1].min() + top[:, 1].max()) / 2, top[:, 2].min()))
    else:
        print("PROP MISSING", f, "- left out")
    Q = "LEMAN2_Kept_"
    metal.bar(col, Q + "StovePipe", [(x, y, z - 0.02), (x, y, 2.5), (x, y, 2.78), (x, y + 0.14, 2.9), (x, spec.Y1 + 0.05, 2.93)], (0.15, 0.15), round_=True, sides=28, smooth=8)
    for k, zc in enumerate((z - 0.01, 1.75, 2.4)):
        metal.bar(col, f"{Q}StoveCollar{k}", [(x, y, zc), (x, y, zc + 0.035)], (0.168, 0.168), round_=True, sides=28, smooth=1)
    metal.bar(col, Q + "StoveWallPlate", [(x, spec.Y1 - 0.005, 2.93), (x, spec.Y1 - 0.025, 2.93)], (0.28, 0.28), round_=True, sides=32, smooth=1)
    metal.bars(col, Q + "StovePlate", [((at[0] - 0.5, at[1], 0.003), (at[0] + 0.5, at[1], 0.003), (0.012, 0.96))], round_=False)


if __name__ == "__main__":
    import spec
    from setkit import assemble
    assemble.run("LEMAN2", "leman2", "leman_street2.blend", spec, build_room, PARTS, {"gas": ("Gas",), "fire": ("Fire",), "street": ("Street",)},
                 night=((0.03, 0.045, 0.09), 0.5), haze=0.0045, close=CLOSE, first="Entrance", exposure=-0.15, props=props, glow=(0.45, 0.6, 8.0))
