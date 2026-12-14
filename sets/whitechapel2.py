"""Assembles the rebuilt Whitechapel street (street2): Dorset Street, its corner with Commercial Street, Miller's Court, Christ Church.

Run:  blender -b --python whitechapel2.py -- [night|dusk|both] [part,part,...]
      saves sets/whitechapel2_night.blend and / or sets/whitechapel2_dusk.blend (default both, every builder part found in street2/).
build_street(col, spec, zones) builds the street from setkit/street.py and returns its lights; light(spec, lights, preset) lights it.
street2/test_part.py calls both. Zones: "ground", "near", "far", "court", "church".
"""
import importlib
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "street2"), str(HERE)]
P = "WC2_Street_"
PARTS = ("market", "vehicles", "dressing", "church", "skyline")
ZONES = ("ground", "near", "far", "court", "church")
# fog density, share of the gas and window lights, glow of lit rooms, wetness, exposure
PRESETS = {"night": dict(fog=0.011, gas=0.85, window=1.0, lit=1.5, wet=1.0, exposure=0.5),
           "dusk": dict(fog=0.007, gas=0.5, window=0.9, lit=1.7, wet=0.8, exposure=-0.05)}


def build_street(col, spec, zones=None):
    from setkit import street as st
    Z, LIGHTS, D, C, A = set(zones or ZONES), [], spec.DORSET, spec.COMMERCIAL, spec.ARCH
    STOCK, RED, PLUM, GREY = st.STOCK, st.RED, st.PLUM, st.GREY
    z = spec.PAVE
    S, N, E, W = (0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0)

    def add(r):
        LIGHTS.extend(r[1])
        return r[0]

    def row(tag, normal, at, start, houses, **common):
        """Houses side by side along a frontage, from its left end as seen from the street."""
        right, x = np.cross((0, 0, 1), normal), start
        for i, h in enumerate(houses):
            h = {**common, **h}
            w = h.pop("w")
            o = (x, at, z) if abs(normal[1]) else (at, x, z)
            add(st.terrace_house(col, f"{P}{tag}{i}", o, normal, w, **h))
            x += w * (right[0] + right[1])
    if "ground" in Z:
        st.setts(col, P + "SettsDorset", 18.0, D["kerb_s"], D["x1"], D["kerb_n"], spec.height, "x", 1)
        st.setts(col, P + "SettsCommercial", C["kerb_w"], 52.0, C["kerb_e"], 106.0, spec.height, "y", 2)
        st.setts(col, P + "SettsDorsetFar", D["x0"], D["kerb_s"], 18.0, D["kerb_n"], spec.height, "x", 3, detail=1)
        st.setts(col, P + "SettsSouth", C["kerb_w"], C["y0"], C["kerb_e"], 52.0, spec.height, "y", 4, detail=1)
        st.setts(col, P + "SettsNorth", C["kerb_w"], 106.0, C["kerb_e"], C["y1"], spec.height, "y", 5, detail=1)
        for k, (x0, y0, x1, y1, kerb) in enumerate(((D["x0"], D["kerb_n"], 58.0, D["north"] + 0.15, "s"), (58.0, D["kerb_n"], 61.0, C["y1"], "se"), (D["x0"], D["south"] - 0.15, 58.0, D["kerb_s"], "n"),
                                                    (58.0, C["y0"], 61.0, D["kerb_s"], "ne"), (72.0, C["y0"], 76.2, C["y1"], "w"), (76.2, 66.0, 81.0, 101.0, ""), (30.8, 92.4, 37.0, 101.0, ""))):
            st.pavement(col, f"{P}Pavement{k}", x0, y0, x1, y1, kerb, z, seed=k + 1)
        g = st.Geo(1)
        g.quads([[(-40, 0, -0.2), (150, 0, -0.2), (150, 160, -0.2), (-40, 160, -0.2)]], "mud", (0.04, 0.035, 0.03), 0.3)
        g.obj(col, P + "Earth")
        st.puddles(col, P + "Puddles", spec.PUDDLES, spec.height, 2)
        st.dung(col, P + "Dung", [(64.8, 62.8, 0.8), (67.6, 73.0, 0.9), (65.2, 84.6, 0.7), (48.3, 81.3, 0.7), (36.0, 80.9, 0.6), (68.9, 94.0, 0.8)], spec.height, 3)
    black, green, blue, ox, brown, drab = (0.022, 0.022, 0.022), (0.025, 0.06, 0.035), (0.025, 0.04, 0.085), (0.11, 0.02, 0.016), (0.07, 0.035, 0.018), (0.2, 0.18, 0.13)
    if "near" in Z:
        row("DN", S, D["north"], 22.0, [                                                       # Dorset Street, north side, west to east
            dict(w=5.1, storeys=3, colour=PLUM, heads="segment", roof="eaves", door_at=0.66, door_paint=brown, decay=0.4, lit=0.25, shutters=True, seed=11),
            dict(w=5.1, storeys=3, colour=STOCK, heads="rubbed", door_at=0.08, door_paint=green, decay=0.3, lit=0.35, bars=(3, 2), seed=12, stack=(True, True)),
            dict(w=6.2, storeys=3, colour=STOCK, heads="segment", bays=3, door_at=0.46, door_paint=ox, decay=0.45, lit=0.4, soot=0.5, passage=(A["x"] - 32.2, A["half"], A["spring"], A["rise"]), seed=13),
            dict(w=5.4, storeys=3, colour=RED, heads="rubbed", roof="eaves", ground="shop", shop=dict(paint=drab, art="fascia_10_reeve_s_lodging_house", goods="curtain", lit=0.5, bars=5), lit=0.5, decay=0.25, seed=14),
            dict(w=6.2, storeys=3, colour=STOCK, heads="stone", bays=2, ground="shop", shop=dict(paint=blue, art="fascia_05_rickard_brothers", shutters=True, door_at="left"), lit=0.35, decay=0.1, seed=15, stack=(True, False))])
        pub = dict(storeys=3, colour=STOCK, heads="stone", bays=3, ground="shop", depth=8.0, lit=0.65, decay=0.0, heights=(3.9, 3.0, 2.7), bars=(1, 1), pipe=False, soot=0.35, seed=16)
        front = dict(paint=green, art="fascia_06_the_britannia_coffee_rooms", goods="jars", bars=3, height=3.5)
        # a corner house is two fronts sharing a hipped corner: doors at the far ends, the windows meeting at the corner
        row("Britannia", S, D["north"], 50.0, [dict(w=8.0, ends=(False, "hip"), stack=(True, False), shop=dict(front, door_at="left", corner="right"))], **pub)
        row("BritanniaE", E, C["west"], D["north"], [dict(w=8.0, ends=("hip", False), stack=(False, True), shop=dict(front, corner="left"))], **pub)
        shop = dict(paint=ox, art="fascia_04_t_purkiss", goods="boxes", bars=3)
        cor = dict(storeys=3, colour=RED, heads="rubbed", ground="shop", depth=6.2, lit=0.5, decay=0.05, pipe=False, soot=0.45, seed=21)
        row("CornerN", N, D["south"], 58.0, [dict(w=6.2, ends=("hip", False), stack=(False, True), shop=dict(shop, lit=0.8, corner="left"))], **cor)
        row("CornerE", E, C["west"], 70.3, [dict(w=6.2, ends=(False, "hip"), stack=(True, False), shop=dict(shop, door_at="left", corner="right"))], **cor)
        row("DS", N, D["south"], 51.8, [                                                       # south side, east to west
            dict(w=5.6, storeys=2, colour=PLUM, heads="segment", roof="eaves", door_at=0.1, door_paint=blue, decay=0.35, lit=0.3, shutters=True, heights=(2.9, 2.7), seed=22),
            dict(w=5.6, storeys=3, colour=STOCK, heads="rubbed", door_at=0.7, door_paint=black, decay=0.2, lit=0.4, case="hood", bars=(3, 2), seed=23),
            dict(w=7.2, storeys=4, colour=STOCK, heads="segment", bays=4, door_at=0.43, door_paint=brown, decay=0.3, lit=0.6, soot=0.5, seed=24, stack=(True, True)),
            dict(w=5.4, storeys=3, colour=PLUM, heads="rubbed", roof="eaves", door_at=0.08, door_paint=green, decay=0.45, lit=0.25, seed=25),
            dict(w=6.0, storeys=3, colour=STOCK, heads="stone", door_at=0.72, door_paint=ox, decay=0.2, lit=0.35, seed=26)])
        row("CW", E, C["west"], 52.0, [                                                        # Commercial Street, west side, south to north
            dict(w=5.9, storeys=3, colour=STOCK, heads="stone", ground="shop", shop=dict(paint=black, art="fascia_07_tredgold", goods="boxes", bars=4), lit=0.35, decay=0.0, seed=31),
            dict(w=6.2, storeys=4, colour=GREY, heads="rubbed", ground="shop", shop=dict(paint=black, art="fascia_09_e_pargeter_m_p_s", goods="jars", bars=3, door_at="left"), lit=0.4, decay=0.0, seed=32, bars=(2, 1)),
            dict(w=6.2, storeys=3, colour=STOCK, heads="segment", ground="shop", shop=dict(paint=green, art="fascia_08_w_catchpole__co", goods="loaves", bars=4, blind=True), lit=0.4, decay=0.05, seed=33)])
        row("CWN", E, C["west"], 92.5, [
            dict(w=5.8, storeys=3, colour=RED, heads="stone", ground="shop", shop=dict(paint=blue, art="fascia_01_j_hargreave__son", goods="boxes", shutters=True), lit=0.4, decay=0.0, seed=34),
            dict(w=6.0, storeys=4, colour=STOCK, heads="rubbed", ground="shop", shop=dict(paint=ox, art="fascia_02_s_abendana", goods="jars"), lit=0.4, decay=0.0, seed=35)])
        st.passage_arch(col, P + "Arch", (32.2, D["north"], z), S, A["x"] - 32.2, A["half"], A["spring"], A["rise"], A["length"], seed=4)
        fN, fS, fE = st.Face((0, D["north"], z), S), st.Face((0, D["south"], z), N), st.Face((C["west"], 0, z), E)         # a = x, -x, y
        add(st.wall_lamp(col, P + "ArchLamp", fN, 32.75, 3.0, 0.6, watts=120.0))
        st.sheet(col, P + "PlateDorset", fN, 48.6, 49.8, 4.1, 4.4, 0.03, "print/street_plate_03_dorset_street.png")
        st.sheet(col, P + "PlateCommercial", fE, 84.7, 85.9, 4.12, 4.42, 0.03, "print/street_plate_02_commercial_street_e.png")
        st.sheet(col, P + "PlateDorsetS", fS, -53.2, -52.0, 4.1, 4.4, 0.03, "print/street_plate_03_dorset_street.png")
        st.bills(col, P + "BillsArch", fN, [(34.72, 1.62, 0.42, "police_02_murder_100_reward"), (32.62, 1.55, 0.4, "police_05_caution_to_women")], 1)
        st.bills(col, P + "BillsS", fS, [(-46.5, 1.75, 0.5, "police_03_ghastly_murder_east_end"), (-45.95, 1.6, 0.46, "bill_06_lodgings_single_men"), (-34.0, 1.7, 0.5, "police_07_vigilance_committee_reward"), (-33.1, 1.6, 0.34, "bill_01_playbill_royal_albion")], 7)
    if "court" in Z:
        x0, y0, x1, y1 = spec.COURT
        cot = dict(storeys=2, heights=(2.6, 2.4), heads="segment", roof="eaves", depth=4.0, decay=0.4, steps=0, colour=(0.36, 0.34, 0.29), pipe=False, soot=0.3)
        row("CourtW", E, x0, y0, [dict(w=4.0, door_at=0.1, door_paint=green, lit=0.5, seed=41, stack=(False, True)), dict(w=4.0, door_at=0.65, door_paint=brown, lit=0.3, seed=42)], **cot)
        row("CourtE", W, x1, y1, [dict(w=4.0, door_at=0.1, door_paint=ox, lit=0.3, seed=43), dict(w=4.0, door_at=0.65, door_paint=black, lit=0.6, seed=44)], **cot)
        row("CourtN", S, y1, x0 - 0.5, [dict(w=6.1, door_at=0.62, door_paint=brown, lit=1.0, seed=45, colour=PLUM, storeys=3, heights=(2.6, 2.4, 2.3))], **cot)
        add(st.wall_lamp(col, P + "CourtLamp", st.Face((x1, 96.6, z), W), 0, 2.75, 0.6, watts=150.0))
    if "far" in Z:
        rng = np.random.default_rng(5)

        def rest(tag, normal, at, start, length, detail=1, storeys=(2, 3, 3, 4)):
            hs, seed = [], int(abs(start) * 7 + abs(at))
            while length > 0.5:
                w = float(rng.uniform(5.0, 6.4))
                w = length if length - w < 4 else w
                hs.append(dict(w=w, storeys=int(rng.choice(storeys)), colour=[STOCK, RED, PLUM, GREY][int(rng.integers(4))], heads=str(rng.choice(["segment", "stone", "rubbed"])), roof=str(rng.choice(["parapet", "eaves"])),
                               door_at=float(rng.choice((0.1, 0.68))), seed=seed + len(hs)))
                length -= w
            row(tag, normal, at, start, hs, detail=detail, lit=0.4, decay=0.1)
        rest("FarDN", S, D["north"], -8.0, 30.0)
        rest("FarDS", N, D["south"], 22.0, 30.0)
        rest("FarCWS", E, C["west"], 30.0, 22.0)
        rest("FarCWN", E, C["west"], 104.3, 26.0)
        rest("FarCES", W, C["east"], 65.5, 35.5)
        rest("FarCEN", W, C["east"], 130.0, 16.0)
        bells = dict(storeys=4, colour=STOCK, heads="stone", ground="shop", depth=7.0, lit=0.5, decay=0.0, pipe=False, seed=61)
        f = dict(paint=green, art="../victorian/sign_ten_bells", goods="jars")
        row("TenBells", W, C["east"], 114.0, [dict(w=7.5, ends=(False, "hip"), shop=dict(f, door_at="left", corner="right"))], **bells)
        row("TenBellsS", S, 106.5, C["east"], [dict(w=7.0, ends=("hip", False), stack=(False, True), shop=dict(f, corner="left"))], **bells)
        rest("EndW", E, -7.5, 70.0, 22.0, 0, (2, 2, 2, 2))                                                       # what closes each street in the fog
        rest("EndN", S, 129.0, 52.0, 28.0, 0)
        rest("EndS", N, 31.0, 80.0, 28.0, 0, (2, 2, 2, 2))                             # low, so the Clock Tower stands over them
    if "church" in Z:
        st.railings(col, P + "ChurchRail", (76.2, 66.2), (76.2, 100.0), 1.5, z, [(14.3, 21.3)], 3)
        if not (HERE / "street2" / "church.py").exists():
            church(col, spec)
    if Z & {"near", "ground"}:
        for i, (x, y) in enumerate(spec.LAMPS):
            add(st.gas_lamp(col, f"{P}Lamp{i}", x, y, z - 0.02, 0.0 if x > 58 else math.pi / 2, watts=340.0 if x > 58 else 220.0))
    return LIGHTS


def church(col, spec):
    """Christ Church standing in until street2/church.py exists: portico, tower with its arches, belfry, broach spire, nave."""
    from setkit import street as st
    g, K = st.Geo(7), spec.CHURCH
    X, Y, W, HW, ST = K["x"], K["y"], K["width"], K["width"] / 2, np.array(st.PORTLAND) * 1.15
    cos, sin, t = math.cos, math.sin, np.linspace(0, math.pi, 25)

    def ashlar(f, a0, a1, z0, z1, holes=(), course=0.55, length=1.15):
        R = []
        for r in range(int(round((z1 - z0) / course))):
            q0 = z0 + r * course
            segs, x = [], a0
            for lo, hi in sorted(h for h in (fn(q0 + course / 2) for fn in holes) if h):
                segs.append((x, lo))
                x = max(x, hi)
            for s0, s1 in segs + [(x, a1)]:
                e = np.arange(s0 - (length / 2 if r % 2 else 0), s1, length)
                R += [(max(p, s0) + 0.006, min(p + length, s1) - 0.006, q0 + 0.006, q0 + course - 0.006) for p in e if min(p + length, s1) - max(p, s0) > 0.1]
        R = np.array(R)
        g.rects(f, R, -0.5, 0.03, 0.014, "stone", st._tones(g.rng, ST, len(R), 0.09), 0.2 + 0.5 * st.vn(R[:, 0] * 0.35, R[:, 2] * 0.16, 3))

    def ring(f, c, zc, r0, r1, d0, d1):
        g.blocks(f, [[(c + r * cos(u), zc + r * sin(u)) for r, u in ((r0, p), (r1, p), (r1, q), (r0, q))] for p, q in zip(t[:-1], t[1:])], d0, d1, 0.012, "stone", ST, 0.4)

    def round_hole(c, h, z0, spring):
        def fn(q):
            if not z0 < q < spring + h:
                return None
            w = h if q < spring else math.sqrt(h * h - (q - spring) ** 2)
            return c - w, c + w
        return fn
    f = st.Face((X, Y + HW, 0.12), (-1, 0, 0))
    g.box(f, [(1.0 - 0.25 * k, W - 1.0 + 0.25 * k, 0.15 * (5 - k) - 0.2, 0.15 * (6 - k), -5.0, 0.2 + 0.32 * k) for k in range(6)], "stone", ST * 0.8, 0.02, 0.3)
    for a in (1.2, 4.4, W - 4.4, W - 1.2):
        g.box(f, [(a - 0.85, a + 0.85, 0.9, 1.3, -1.7, 0.0), (a - 0.8, a + 0.8, 8.9, 9.25, -1.65, -0.05)], "stone", ST, 0.02, 0.35)
        g.lathe(f, a, -0.85, [(0.82, 1.3), (0.82, 1.45), (0.7, 1.55), (0.68, 1.6), (0.67, 4.5), (0.58, 8.5), (0.63, 8.55), (0.63, 8.62), (0.58, 8.66), (0.76, 8.9)], "stone", ST, 40, 0.35)
    for s0, s1 in ((0.2, 5.3), (W - 5.3, W - 0.2)):
        g.box(f, [(s0, s1, 9.25, 10.5, -5, 0.0)], "stone", ST, 0.03, 0.4)
        g.extrude(f, [(-4.9, 10.5), (0.1, 10.5), (0.2, 10.7), (0.5, 10.95), (0.55, 11.2), (-4.9, 11.35)], s0 - 0.3, s1 + (0.0 if s1 < HW else 0.3), "stone", ST, 0.5)
    ring(f, HW, 10.5, 1.45, 2.2, -5.0, 0.15)
    ring(f, HW, 10.5, 2.2, 2.45, -5.0, 0.3)
    ashlar(f.sub(0, 0, -5.0), 0, W, 0.9, 12.45, [st.hole(HW - 1.2, HW + 1.2, 0, 5.5)])
    g.box(f, [(HW - 1.2, HW + 1.2, 0.9, 5.5, -5.6, -5.4)], "timber", (0.05, 0.03, 0.02), 0.01, 0.4)
    x0, x1 = X + 5.0, X + 10.5
    for z0, z1, hw, inn, half, sill, rise in ((11.5, 21.4, HW - 0.4, 0.0, 2.1, 13.2, 3.6), (21.4, 31.3, HW - 1.0, 0.3, 1.8, 23.4, 4.0), (31.3, 39.0, 3.9, 0.6, 1.1, 32.8, 2.9)):
        for fc, w in ((st.Face((x0 + inn, Y + hw, 0), (-1, 0, 0)), 2 * hw), (st.Face((x0 + inn, Y - hw, 0), (0, -1, 0)), x1 - x0 - 2 * inn), (st.Face((x1 - inn, Y + hw, 0), (0, 1, 0)), x1 - x0 - 2 * inn)):
            h, c = min(half, w * 0.28), w / 2
            ashlar(fc, 0, w, z0, z1, [round_hole(c, h, sill, sill + rise)], (z1 - z0) / round((z1 - z0) / 0.55))
            ring(fc, c, sill + rise, h - 0.02, h + 0.4, -0.4, 0.12)
            g.box(fc, [(c - h - 0.1, c + h + 0.1, sill - 0.3, sill, -0.5, 0.25), (-0.05, 0.7, z0, z1 - 0.4, -0.1, 0.14), (w - 0.7, w + 0.05, z0, z1 - 0.4, -0.1, 0.14)], "stone", ST, 0.03, 0.45)
            g.box(fc, [(c - h, c + h, q, q + 0.07, -0.75, -0.55) for q in np.arange(sill + 0.2, sill + rise + h, 0.36)], "timber", (0.04, 0.035, 0.03), 0.01, 0.5)
            g.extrude(fc, [(-0.6, z1 - 0.5), (0.1, z1 - 0.5), (0.15, z1 - 0.3), (0.45, z1 - 0.1), (0.5, z1 + 0.1), (-0.6, z1 + 0.3)], -0.45, w + 0.45, "stone", ST, 0.55)
        g.box(st.Face((x0 + inn, Y + hw, 0), (-1, 0, 0)), [(0.8, 2 * hw - 0.8, z0, z1 - 0.2, -(x1 - x0 - 2 * inn) + 0.8, -0.8)], "stone", ST * 0.12, 0.02, 0.8)
    c = st.Face(((x0 + x1) / 2, Y, 0), (-1, 0, 0))
    g.lathe(c, 0, 0, [(3.5, 38.8), (3.5, 39.1)] + [(3.3 * (1 - k / 23) + e, 39.1 + 1.05 * k + e * 12) for k in range(22) for e in (0.0, 0.05)] + [(0.02, 64.5)], "stone", ST, 8, 0.4)
    ashlar(st.Face((X + 10, Y - 10, 0), (0, -1, 0)), 0, 24, 0, 14.3, [round_hole(3.1 + 4.6 * k, 1.1, 4.5, 9.5) for k in range(5)])
    n = st.Face((X + 10, Y + 10, 0), (-1, 0, 0))
    g.box(n, [(0.1, 19.9, 0, 14.2, -24, -0.5), (-0.4, 20.4, 14.2, 14.9, -24, 0.4)], "stone", ST * 0.8, 0.03, 0.5)
    V = n.P([0, 20, 10, 0, 20, 10], [14.9, 14.9, 19.5, 14.9, 14.9, 19.5], [0, 0, 0, -24, -24, -24])
    g.add(V, [(0, 1, 2)], "stone", ST * 0.8, 0.5)
    g.add(V, [(0, 2, 5, 3), (1, 4, 5, 2)], "slate", st.SLATE, 0.3)
    g.obj(col, P + "ChurchStandIn")


def light(spec, lights, preset="night", col=None):
    """World, fog, gas and window lights for a preset. Every light keeps its full power in ["watts"]."""
    from setkit import street as st
    S, sc = PRESETS[preset], bpy.context.scene
    col = col or sc.collection
    sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure = "AgX", "AgX - Medium High Contrast", S["exposure"]
    for name, loc, watts, colour, size, *normal in lights:
        dl = bpy.data.lights.new("WC2_L_" + name, "AREA" if normal else "POINT")
        dl.color = colour
        ob = bpy.data.objects.new(dl.name, dl)
        ob.location = loc
        if normal:
            dl.shape, dl.size, dl.size_y, dl.spread = "RECTANGLE", size, size * 0.8, math.radians(150)
            ob.rotation_euler = (Vector(normal[0]) + Vector((0, 0, -0.35))).to_track_quat("-Z", "Y").to_euler()
        else:
            dl.shadow_soft_size = size
        dl["watts"], dl["kind"] = watts, "window" if name.startswith(("Window", "Shop")) else "gas"
        ob.visible_camera = ob.visible_transmission = False
        ob.visible_glossy = not normal                                  # the flames double in the wet setts
        col.objects.link(ob)
    for dl in bpy.data.lights:
        if "watts" in dl:
            dl.energy = dl["watts"] * S[dl["kind"]]
    st.set_wet(S["wet"])
    st.set_lit(S["lit"])
    w = bpy.data.worlds.get("WC2_Sky") or bpy.data.worlds.new("WC2_Sky")
    w.use_nodes = True
    import skyline                                                      # the smog sky (street2/skyline.py), shared with the far city's haze
    skyline.sky(w, preset)
    sc.world = w
    hm = bpy.data.materials.get("MAT_wc2_fog")
    if hm is None:
        hm = bpy.data.materials.new("MAT_wc2_fog")
        hm.use_nodes = True
        nt = hm.node_tree
        nt.nodes.clear()
        out, vol = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeVolumeScatter")
        vol.name = "fog"
        vol.inputs["Color"].default_value, vol.inputs["Anisotropy"].default_value = (0.82, 0.86, 0.9, 1), 0.45
        nt.links.new(vol.outputs[0], out.inputs["Volume"])
        me = bpy.data.meshes.new("WC2_Fog")
        a, b, c, d, e = -14.0, 116.0, 24.0, 136.0, 46.0
        me.from_pydata([(a, c, -0.3), (b, c, -0.3), (b, d, -0.3), (a, d, -0.3), (a, c, e), (b, c, e), (b, d, e), (a, d, e)], [],
                       [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        me.materials.append(hm)
        fog = bpy.data.objects.new("WC2_Fog", me)
        fog.display_type = "WIRE"
        col.objects.link(fog)
    hm.node_tree.nodes["fog"].inputs["Density"].default_value = S["fog"]


def cameras(spec, col):
    import kit
    for name, (loc, look, lens) in {**spec.CAMERAS, **spec.DETAILS}.items():
        kit.camera(f"CAM_WC2_{name}", loc, look, lens, col)


def render_setup():
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    c = sc.cycles
    c.samples, c.use_denoising, c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transparent_max_bounces, c.volume_bounces = 256, True, 6, 3, 3, 24, 1
    c.sample_clamp_indirect = 6.0
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080


if __name__ == "__main__":
    import kit
    import spec
    from setkit import core
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    which = argv[0] if argv and argv[0] in ("night", "dusk", "both") else "both"
    wanted = next((a.split(",") for a in argv if a not in ("night", "dusk", "both")), [p for p in PARTS if (HERE / "street2" / f"{p}.py").exists()])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc, total, lights = bpy.context.scene, 0, []
    for part in ["street"] + wanted:
        t0, col = time.time(), kit.collection("WC2_" + part.capitalize())
        if part == "street":
            lights += build_street(col, spec)
        else:
            mod = importlib.import_module(part)
            mod.build(col, spec)
            lights += list(getattr(mod, "LIGHTS", []))
        bpy.context.view_layer.update()
        n = core.tri_count(col.all_objects)
        total += n
        print(f"PART {part}: {len(col.all_objects)} objects, {n:,} tris in {time.time() - t0:.0f}s")
    cameras(spec, kit.collection("WC2_Cameras"))
    sc.camera = bpy.data.objects["CAM_WC2_DorsetEast"]
    render_setup()
    for i, p in enumerate(("night", "dusk") if which == "both" else (which,)):
        light(spec, [] if i else lights, p, kit.collection("WC2_Lights"))
        bpy.ops.wm.save_as_mainfile(filepath=str(HERE / f"whitechapel2_{p}.blend"), compress=True)
        print(f"WHITECHAPEL2 {p} saved, parts {wanted}, {len(bpy.data.objects)} objects, {total:,} tris")
