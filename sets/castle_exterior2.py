"""Assembles the rebuilt castle exterior (exterior2) and saves sets/castle_exterior2.blend with three lighting presets in it.

Run:  blender -b --python castle_exterior2.py [-- preset [part,part,...]]      preset: storm (default), dawn, moon = how the file is left
build_room(col, spec, only) builds land and castle from setkit.castle and setkit.landscape and returns the lights of its
flames; exterior2/test_part.py calls it too. Zones for `only`: land, plants, gate, walls, hall, keep, court.
set_preset(name) switches sky, suns, wetness, window light, mist and exposure of the open file; exterior2/render_views.py
calls it, so one .blend serves all three. The builder parts are in exterior2/<part>.py (see spec.OWNS and BRIEFS.md).
"""
import importlib
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "exterior2"), str(HERE)]
P = "EXT2_Room_"
PARTS = ("graveyard", "gatecourt", "towertop")
ZONES = ("land", "plants", "gate", "walls", "hall", "keep", "court")


GROUNDS = {}


def ground_z(x, y):
    """Height of the finished ground at plan points (arrays welcome), once build_room has made the land."""
    from setkit import core
    import spec
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.full(np.broadcast(x, y).shape, -1e9)
    for k, o in (("Ward", spec.CRAG), ("Causeway", spec.CAUSEWAY), ("Terrace", spec.TERRACE)):
        z = np.where(core.inside(o, x, y), np.maximum(z, GROUNDS[k].height(x, y)), z)
    return z


def build_room(col, spec, only=None, without=()):
    """without: builder parts that are present, whose plain stand-ins are left out."""
    from setkit import castle as C
    from setkit import core, floor, landscape as L, metal, stone, timber
    zones = only or ZONES
    lights = []
    clock = [time.time()]

    def done(tag):
        bpy.context.view_layer.update()
        print(f"  zone {tag}: {time.time() - clock[0]:.0f}s, {core.tri_count([o for o in col.all_objects if o.name.startswith(P + tag)]):,} tris")
        clock[0] = time.time()

    def op(c, hw, sill, spring, apex):
        return stone.opening(c, hw, sill, spring, apex, 0.24)

    def hill(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        r = np.hypot(x, y)
        z = spec.VALLEY + 9 * (L.fbm(x * 0.012 + 7, y * 0.012, 1, 4) - 0.5) * L.smooth(60, 160, r) * 2 + 2.5 * (L.fbm(x * 0.06, y * 0.06, 2, 4) - 0.5)
        z = z + 37 * np.exp(-((x + 178) / 48) ** 2 - ((y + 30) / 60) ** 2)                    # the hill the road comes over
        ridge = 1 - np.abs(2 * L.fbm(x * 0.0021 + 3, y * 0.0021 + 8, 4, 6) - 1)
        return z + L.smooth(330, 1500, r) * (60 + 330 * np.clip(ridge - 0.45, 0, 1) * 1.6) + L.smooth(200, 600, r) * 30 * (L.fbm(x * 0.006, y * 0.006, 9, 4) - 0.4) + L.smooth(300, 900, r) * 70 * (L.fbm(x * 0.009, y * 0.009, 5, 6) - 0.5)
    foot = lambda x, y: hill(x, y) - 2.0        # noqa: E731
    ward = [(-33, 0), (-31, -21), (-13, -22), (17, -22), (33, -20), (35, 19), (4, 26), (-27, 23)]
    grounds = {}
    if "land" in zones or "plants" in zones:
        road = L.Track(spec.ROAD, 3.0, 0.72, 0.10, 26, seed=4)
        yard = [L.Track([(-36.5, 1), (-27, 1.1), (-19, 2.5), (-8, 0.5), (4, 1.5), (13, 8)], 3.4, 0.72, 0.09, 6, 5), L.Track([(-19, 2.5), (-16.5, -8), (-14, -14)], 2.2, 0.0, 0.1, 2, 6)]
        path = L.Track(spec.GRAVES["path"], 1.3, 0.0, 0.08, 2, 7, 0.9)
        dug = spec.GRAVES["open_grave"]
        heap = lambda x, y: spec.terrace_z(x, y) + 0.5 * (L.fbm(x * 0.28, y * 0.28, 5, 3) - 0.5)        # noqa: E731
        grounds = {
            "Ward": L.ground(col, P + "land_Ward", spec.CRAG, spec.ward_z, 0.13, yard, margin=-0.9, mud=lambda x, y: core.inside(ward, x, y) * np.clip(1.6 * L.fbm(x * 0.13, y * 0.13, 2, 3) - 0.35, 0, 0.8)),
            "Causeway": L.ground(col, P + "land_Causeway", spec.CAUSEWAY, spec.road_z, 0.065, [road], margin=-0.9),
            "Terrace": L.ground(col, P + "land_Terrace", spec.TERRACE, heap, 0.10, [path], margin=-0.9, mud=lambda x, y: 0.9 * np.exp(-((x - dug[0]) ** 2 + (y - dug[1]) ** 2) / 4.0))}
        GROUNDS.update(grounds)
    if "land" in zones:
        rock = [L.crag(col, P + "land_Crag", spec.CRAG, spec.ward_z, foot, 0.36, rough=8.0, seed=1),
                L.crag(col, P + "land_CausewayRock", spec.CAUSEWAY, spec.road_z, lambda x, y: np.maximum(foot(x, y), -44.0), 0.36, slope=0.22, rough=3.0, seed=2),
                L.crag(col, P + "land_TerraceRock", spec.TERRACE, spec.terrace_z, foot, 0.36, slope=0.28, rough=4.0, seed=3)]
        for i, ((sx, sy), r, zt) in enumerate(spec.SPURS):
            q = np.linspace(0, 2 * np.pi, 14, endpoint=False)
            rr = r * (0.6 + 0.8 * L.rand(np.arange(14), i))
            rock.append(L.crag(col, f"{P}land_Spur{i}", np.stack([sx + rr * np.cos(q), sy + rr * np.sin(q)], 1), lambda x, y, zt=zt, i=i: zt + 5.0 * (L.fbm(x * 0.25 + i, y * 0.25, 4, 3) - 0.5), foot, 0.4,
                               slope=0.2, rough=3.5, soften=0.9, seed=10 + i))
            L.mesh(col, f"{P}land_SpurTop{i}", np.stack([sx + 0.75 * rr * np.cos(q), sy + 0.75 * rr * np.sin(q), np.full(14, zt - 0.3)], 1), np.arange(14)[None], L.rock())
        hills = L.hills(col, P + "land_Hills", hill)
        for i, r in enumerate(rock):                                                          # scree below, loose blocks on the ledges
            Pt, N = r.points(0.35, (0.35, 0.95), lambda x, y, z: L.smooth(-20, -34, z), 20 + i)
            L.boulders(col, f"{P}land_Scree{i}", Pt, (0.3, 2.6), N, 30 + i)
            Pt, N = r.points(0.25, (0.6, 1.0), lambda x, y, z: (z > -22) * 1.0, 25 + i)
            L.boulders(col, f"{P}land_Ledge{i}", Pt, (0.12, 0.8), N, 40 + i)
        for k in ("Causeway", "Terrace"):
            Pt, N = grounds[k].points(0.22, seed=50)
            m = grounds[k].mud(Pt[:, 0], Pt[:, 1]) < 0.3
            L.boulders(col, f"{P}land_Stones{k}", Pt[m], (0.07, 0.5), N[m], 51)
        Pt, N = grounds["Causeway"].points(14.0, seed=52, where=lambda x, y, z: (x > -76) * 0.8)
        L.boulders(col, P + "land_Pebbles", Pt, (0.02, 0.09), N, 53, sub=2)
        Pt, N = hills.points(0.02, (0, 1), lambda x, y, z: np.hypot(x, y) < 190, 60)
        L.boulders(col, P + "land_Erratics", Pt, (0.5, 3.5), N, 61)
        done("land")
        # ---- forest
        rs = np.random.default_rng(5)
        Pt, N = hills.points(0.028, (0.75, 1), lambda x, y, z: L.smooth(640, 250, np.hypot(x, y)) * np.clip((L.fbm(x * 0.014, y * 0.014, 6, 3) - 0.40) * 6, 0.03, 1), 62)
        cam = np.array(spec.CAMERAS["Hero"][0][:2])
        view = np.array((4.0, 0.0)) - cam
        view = view / np.linalg.norm(view)
        rel = Pt[:, :2] - cam
        ahead, side = rel @ view, np.abs(rel[:, 0] * view[1] - rel[:, 1] * view[0])
        keep = ~((ahead > -6) & (ahead < 70) & (side < 5 + 0.42 * np.maximum(ahead, 0))) & (np.hypot(Pt[:, 0], Pt[:, 1]) > 62)      # the hero view stays open
        Pt, N = Pt[keep], N[keep]
        near = np.linalg.norm(Pt[:, :2] - cam, axis=1) < 260
        k = rs.integers(0, 3, len(Pt))
        for i in range(3):
            me = L.pine_mesh(f"{P}land_Pine_mesh{i}", (15.0, 20.0, 12.0)[i], 70 + i, (0.75, 0.5, 0.7)[i])
            L.scatter_at(col, f"{P}land_Pine{i}", me, Pt[k == i] - np.array((0, 0, 0.3)), scale=rs.uniform(0.6, 1.25, (k == i).sum()), seed=80 + i)
        print(f"  pines {len(Pt)} ({near.sum()} near the hero camera)")
        for i, r in enumerate(rock):                                                          # stunted pines and bare trees that cling to the rock
            Pt, N = r.points(0.012, (0.5, 1.0), lambda x, y, z: (z < -6) * 1.0, 90 + i)
            L.scatter_at(col, f"{P}land_RockPine{i}", bpy.data.meshes[f"{P}land_Pine_mesh2"], Pt - np.array((0, 0, 0.3)), scale=np.random.default_rng(i).uniform(0.25, 0.6, len(Pt)), seed=95 + i)
        trees = [L.bare_tree_mesh(f"{P}land_Tree_mesh{i}", h, 100 + i, (0.5, 0.28), g) for i, (h, g) in enumerate(((10.0, 1.0), (8.0, 1.3), (12.0, 0.9)))]
        for j, (x, y, i, s, a) in enumerate(((-62.0, -19.5, 0, 1.0, 0.0), (-40.5, -33.5, 1, 1.0, 0.4), (-70.0, -30.0, 2, 0.8, -0.3), (-55, 4.8, 1, 0.9, 0.2), (-81, -9.6, 0, 1.05, -0.2), (-74, 1.6, 2, 0.7, 0.5),
                                              (-44, -14.2, 1, 0.75, 0.9), (38, -14, 0, 0.8, 0.1), (-20, 27, 2, 0.6, 0.3), (-92, -14.5, 1, 1.1, 0.0))):
            zf = spec.terrace_z if y < -12 and -74 < x < -38 else spec.road_z if x < -42 else spec.ward_z
            ob = core.link(col, f"{P}land_Tree{j}", trees[i])
            ob.location, ob.scale, ob.rotation_euler = (x, y, float(zf(np.array(x), np.array(y))) - 0.15), (s, s, s), (0, 0, a)
        done("land")
    if "plants" in zones:
        out = lambda x, y, z: 1.0 - core.inside(ward, x, y) * 0.8          # noqa: E731
        for i, (k, dens) in enumerate((("Ward", 5.0), ("Causeway", 9.0), ("Terrace", 10.0))):
            g = grounds[k]
            L.undergrowth(col, f"{P}plants_{k}", g, dens, 0.3, 0.35, lambda x, y, z, g=g, k=k: (out(x, y, z) if k == "Ward" else 1.0) * np.clip(1 - 1.6 * g.mud(x, y), 0, 1), seed=110 + i)
        if "land" in zones:
            for i, r in enumerate(rock):
                L.undergrowth(col, f"{P}plants_Rock{i}", r, 1.6, 0.12, 0.5, lambda x, y, z: (z > -26) * 1.0, (0.72, 1.0), 120 + i, 1.3)
        # ---- cobbles where the mud has not taken the yard
        g = grounds["Ward"]
        gx, gy = np.meshgrid(np.arange(-30, 14, 0.21), np.arange(-7, 17, 0.21), indexing="ij")
        rs = np.random.default_rng(9)
        x, y = (gx + 0.1 * (np.arange(gx.shape[1]) % 2)[None] + rs.normal(0, 0.045, gx.shape)).ravel(), (gy + 0.05 * np.sin(gx * 1.3) + rs.normal(0, 0.045, gx.shape)).ravel()
        ok = core.inside(ward, x, y) & (L.fbm(x * 0.16, y * 0.16, 12, 3) + 0.12 * L.fbm(x * 2, y * 2, 3, 2) > 0.57)
        x, y = x[ok], y[ok]
        z = g.height(x, y) - 0.015
        kind = rs.integers(0, 3, len(x))
        for i in range(3):
            m = kind == i
            me = L.boulder_mesh(f"{P}plants_Cobble_mesh{i}", 200 + i, 0.8, 3, 1.0)
            me.materials[0] = C.castle_stone()
            L.scatter_at(col, f"{P}plants_Cobble{i}", me, np.stack([x, y, z], 1)[m], scale=rs.uniform(0.21, 0.28, m.sum()), seed=130 + i)
        done("plants")

    if "gate" in zones:
        G = spec.GATE
        near = [(95, 265), (95, 265)]
        for i, (cx, cy) in enumerate(G["drums"]):
            s = C.drum((cx, cy, -4.0), G["r"])
            ops = [C.loop(s.u_at(a), z) for a, z in ((170 - 25 * i, 2.2), (215 - 60 * i, 6.0), (130 + 60 * i, 7.6))]
            C.round_tower(col, f"{P}gate_Drum{i}", (cx, cy), G["r"], G["top"] + 4.0, -4.0, taper=0.95, roof=(9.5, 0.0)[i], roof_lean=(-0.5, 0.6), openings=ops, near=(*near[i], 15.6), broken=(0.1, 0.45)[i], seed=210 + i)
        fr = C.face((G["x"], G["y"] + 2.6), (G["x"], G["y"] - 2.6))                             # the gate wall between the drums
        o = op(2.6, G["half"], 0.0, G["spring"], G["apex"])
        C.wall(col, P + "gate_Front", fr, 0, 5.2, -5.0, 9.2, [o, op(2.6, 0.32, 6.0, 7.2, 7.75)], "near", reveal=0.8, seed=220)
        C.lit_window(col, P + "gate_FrontWin", fr, op(2.6, 0.32, 6.0, 7.2, 7.75))
        C.battlements(col, P + "gate_FrontCrown", fr, 0.2, 5.0, 9.2, out=0.55, broken=0.1, seed=221)
        bk = C.face((G["back"], G["y"] - 5.0), (G["back"], G["y"] + 5.0))
        ob = op(5.0, G["half"], 0.0, G["spring"], G["apex"])
        wins = [op(1.9, 0.34, 5.6, 6.9, 7.5), op(8.1, 0.34, 5.6, 6.9, 7.5)]
        C.wall(col, P + "gate_Back", bk, 0, 10.0, -0.5, 9.2, [ob, *wins], "near", reveal=0.8, seed=222)
        for i, w in enumerate(wins):
            C.lit_window(col, f"{P}gate_BackWin{i}", bk, w, lit=i == 0)
        C.battlements(col, P + "gate_BackCrown", bk, 0, 10, 9.2, broken=0.2, seed=223)
        for i, (a, b) in enumerate((((G["x"] + 0.4, G["y"] - G["half"]), (G["back"] - 0.4, G["y"] - G["half"])), ((G["back"] - 0.4, G["y"] + G["half"]), (G["x"] + 0.4, G["y"] + G["half"])))):
            f = C.face(b, a)                                                                  # passage sides, facing each other
            C.wall(col, f"{P}gate_Side{i}", f, 0, f.length, -0.3, G["spring"], (), "near", seed=224 + i)
            f = C.face((G["x"] + 1.8, G["y"] + (-5 if i else 5)), (G["back"], G["y"] + (-5 if i else 5))) if i else C.face((G["back"], G["y"] + 5), (G["x"] + 1.8, G["y"] + 5))
            C.wall(col, f"{P}gate_Flank{i}", f, 0, f.length, -2.5, 9.2, seed=226 + i)
            C.battlements(col, f"{P}gate_FlankCrown{i}", f, 0, f.length, 9.2, seed=228 + i)
        C.dress(stone.vault(col, P + "gate_Vault", (G["x"] + 0.7, G["y"], 0), (1, 0, 0), G["back"] - G["x"] - 1.4, G["half"], G["spring"], G["apex"] - G["spring"] - 0.05, seed=230))
        L.mesh(col, P + "gate_Deck", np.array([(G["x"], G["y"] - 5, 9.3), (G["back"], G["y"] - 5, 9.3), (G["back"], G["y"] + 5, 9.3), (G["x"], G["y"] + 5, 9.3)]), np.array([(0, 1, 2, 3)]), C.joint(), False)
        C.portcullis(col, P + "gate_Portcullis", (G["x"] + 1.1, G["y"]), (0, 1, 0), G["half"] + 0.05, 2.15, 4.6, seed=231)
        C.drawbridge(col, P + "gate_Bridge", (G["x"] - 0.3, G["y"]), (-1, 0, 0), spec.BRIDGE["width"], spec.BRIDGE["length"], 0.06, chains=5.6, seed=232)
        s = C.drum((-33.0, -4.0, -4.0), G["r"], 16.0, G["r"] * 0.95)
        L.ivy(col, P + "gate_Ivy", s, s.u_at(196), s.u_at(258), 11.0, 150, 12, -4.0, seed=233)
        for k, (x, y) in enumerate(((-43.9, 4.6), (-43.9, -2.6))):                              # piers where the causeway ends
            z = float(spec.road_z(x, y))
            C.block_pier(col, f"{P}gate_Pier{k}", (x, y), (1.0, 1.0), z - 1.5, z + 2.1, 0.1 * k, 240 + k, "near", 0.8)
        for i, pts in enumerate(([(-45, -2.9), (-62, -4.2), (-77, -8.6), (-95, -16.0)], [(-45, 4.9), (-60, 4.6), (-77, 1.4), (-95, -6.6)])):      # what is left of the causeway's walls
            L.dyke(col, f"{P}gate_Dyke{i}", pts, spec.road_z, 1.05, seed=250 + i)
        done("gate")

    if "walls" in zones:
        W, T = spec.WALL_TOP, spec.TOWERS
        for i, (k, (x, y, r, z0, h, roof, lean, rl)) in enumerate(T.items()):
            s = C.drum((x, y, z0), r, h, r * 0.93, lean)
            ops = [C.loop(s.u_at(a), z0 + h * q) for a, q in ((200, 0.45), (260, 0.62), (320, 0.5), (80, 0.6))]
            lit = [op(s.u_at(a), 0.3, z0 + h - 3.2, z0 + h - 2.0, z0 + h - 1.5) for a in ((215, 275) if roof else ())]
            ruin = C.ragged(z0 + h, 4.5, 0.22, 3 + i, [(s.u_at(250 if k == "SW" else 200), 3.5, 4.0)]) if not roof else None
            C.round_tower(col, f"{P}walls_{k}", (x, y), r, h, z0, lean, 0.93, roof, rl, ops + lit, crown=False, top=ruin, seed=300 + 10 * i)
            for j, o in enumerate(lit):
                C.lit_window(col, f"{P}walls_{k}Win{j}", s, o, lit=j == 0 or k == "SE")
        runs = (("W1", (-27, 21), (-33, 8), -4, -0.2, (4, 10)), ("W2", (-33, -6), (-29.8, -19), -8, -0.2, (4, 9)), ("S1", (-27, -22), (-13, -22), -9, -0.2, (5, 10)), ("S2", (17, -22), (30, -20.5), -9, -0.2, (5,)),
                ("E", (33.5, -17), (35.4, 17.5), -6, -0.2, (7, 14, 21, 28)), ("N1", (32.5, 20.6), (6, 25.8), -5, -0.2, (8, 18)), ("N2", (2, 25.9), (-25, 23.6), -5, -0.2, (8, 18)))
        for i, (k, a, b, z0, zi, lp) in enumerate(runs):
            breach = C.ragged(W, 1.5, 0.3, 7, [(16.0, 5.0, 5.5)]) if k == "E" else None
            C.curtain(col, f"{P}walls_{k}", a, b, z0, W, 2.0, zi, loops=lp, top=breach, broken=(0.2, 0.35, 0.25, 0.1, 0, 0.3, 0.2)[i], seed=360 + 10 * i)
        s = C.drum((-29.0, -21.0, -9.0), 3.5, 20.5, 3.5 * 0.93)
        L.ivy(col, P + "walls_Ivy0", s, s.u_at(170), s.u_at(262), 15.0, 130, 16, -8.5, seed=450)
        L.ivy(col, P + "walls_Ivy1", C.face((-33, -6), (-29.8, -19), 0.03), 5.5, 12.0, 12.0, 120, 8, -7.5, seed=451)
        done("walls")

    if "hall" in zones:
        H, w = spec.HALL, spec.HALL_WIN
        x0, x1, y0, y1 = H["x0"], H["x1"], H["y0"], H["y1"]
        ln = x1 - x0
        sf, nf, ef, wf = C.face((x0, y0), (x1, y0)), C.face((x1, y1), (x0, y1)), C.face((x1, y0), (x1, y1)), C.face((x0, y1), (x0, y0))
        so = [op(x - x0, w["half_w"], w["sill"], w["spring"], w["apex"]) for x in spec.HALL_BAYS]
        no = [op(x1 - spec.HALL_BAYS[b], w["half_w"], w["sill"], w["spring"], w["apex"]) for b in spec.HALL_NORTH]
        C.wall(col, P + "hall_South", sf, 0, ln, -8.0, H["eaves"], so, quoins=(True, True), seed=500)
        C.wall(col, P + "hall_North", nf, 0, ln, -0.4, H["eaves"], no, "near", quoins=(True, True), seed=501)
        for i, o in enumerate(so):
            C.lit_window(col, f"{P}hall_WinS{i}", sf, o)
        for i, o in enumerate(no):
            C.lit_window(col, f"{P}hall_WinN{i}", nf, o)
        tops = C.gable(16.0, H["eaves"] - 0.2, H["ridge"], 0.55)
        for tag, f, ops in (("West", wf, [op(8.0, 1.25, 0.2, 2.6, 4.2), op(8.0, 0.3, 12.2, 13.2, 13.7)]), ("East", ef, [op(8.0, 0.3, 12.2, 13.2, 13.7)])):
            C.wall(col, P + "hall_" + tag, f, 0, 16.0, -0.4 if tag == "West" else -6.0, H["ridge"] + 0.6, ops, "near" if tag == "West" else "far", tops, quoins=(True, True), seed=503)
            u = np.linspace(0, 8, 12)                                                         # raking copings and a cross at the apex
            for sd in (0, 1):
                a = u if sd == 0 else 16 - u
                q = [[(a[i], tops(a[i])), (a[i + 1], tops(a[i + 1])), (a[i + 1], tops(a[i + 1]) + 0.2), (a[i], tops(a[i]) + 0.2)] for i in range(11)]
                C.prisms(col, f"{P}hall_{tag}Coping{sd}", f, np.array(q), -0.95, 0.12, 0.035, 505 + sd)
            zt = float(tops(8.0)) + 0.2
            C.prisms(col, f"{P}hall_{tag}Cross", f, C.box_quads([7.88, 7.45, 7.7], [8.12, 8.55, 8.3], [zt + 0.25, zt + 0.95, zt - 0.05], [zt + 1.7, zt + 1.18, zt + 0.25]), -0.6, -0.35, 0.03, 507)
        C.dress(stone.door_surround(col, P + "hall_DoorStone", (x0, -14.0, 0.2), (0, -1, 0), (-1, 0, 0), 1.2, 2.4, 3.9, seed=508))
        timber.plank_door(col, P + "hall_Door", (x0, -14.0, 0.2), (0, -1, 0), (-1, 0, 0), 1.2, 2.4, 3.9, seed=509)
        C.pitched_roof(col, P + "hall_Roof", (x0 + 0.9, -14.0), (x1 - 0.9, -14.0), 8.1, H["eaves"], H["ridge"], 0.0, 0.45, holes=[(1, 0.83, 0.42, 1.5), (-1, 0.2, 0.6, 1.1)], missing=0.02, seed=510)
        for f, tag in ((sf, "S"), (nf, "N")):                                                 # eaves course on corbels
            n = 34
            u = np.linspace(0, ln, n + 1)
            C.prisms(col, f"{P}hall_Eaves{tag}", f, np.concatenate([C.box_quads(u[:-1] + 0.005, u[1:] - 0.005, 8.55, 8.8), C.box_quads(u[:-1] + 0.3, u[:-1] + 0.56, 8.2, 8.54)]), -0.3, np.repeat((0.32, 0.22), n), 0.03, 511)
        C.chimney(col, P + "hall_Chimney", (2.0, -7.2, 6.0), (2.6, 1.3), 15.5, 4, seed=512)
        C.chimney(col, P + "hall_Chimney2", (13.5, -17.5, 10.0), (1.1, 0.9), 8.5, 2, 0.05, 513)
        for i in range(7):
            x = x0 + 0.45 if i == 0 else x1 - 0.45 if i == 6 else x0 + 1 + i * 28.0 / 6
            C.flying_buttress(col, f"{P}hall_Fly{i}", (x, y0), (0, -1), 3.6, -10.5, 3.6, 2.2, 7.6, 0.8, (1.5, 1.1), (3.4, 2.6, 3.4, 0.0, 3.2, 3.4, 2.2)[i], 520 + 10 * i)
            if 0 < i < 6:
                C.block_pier(col, f"{P}hall_ButtN{i}", (x, y1 + 0.45), (1.0, 0.9), -0.4, 6.4, 0, 600 + i, "near" if i < 3 else "far", 1.2)
        L.ivy(col, P + "hall_Ivy", nf, 19.5, 27.5, 8.0, 170, 14, 0.0, holes=no, seed=610)
        done("hall")

    if "keep" in zones:
        K, B, w = spec.KEEP, spec.LAB, spec.LAB_WINDOWS
        x0, x1, y0, y1, top = K["x0"], K["x1"], K["y0"], K["y1"], K["top"]
        fs = {"W": C.face((x0, y1), (x0, y0)), "S": C.face((x0, y0), (x1, y0)), "E": C.face((x1, y0), (x1, y1)), "N": C.face((x1, y1), (x0, y1))}
        notch = {"W": [(17.0, 5.5, 6.5), (4.0, 2.0, 1.6)], "S": [(0.0, 5.0, 6.5), (11.5, 2.2, 2.4)], "E": [(12.0, 3.0, 3.2)], "N": [(6.0, 3.5, 4.0)]}
        wins = {"W": [op(4.2, 0.42, 9.0, 10.4, 11.1), op(12.6, 0.42, 5.2, 6.6, 7.3), op(4.2, 0.3, 14.6, 15.6, 16.1)], "S": [op(9.5, 0.45, 9.2, 10.8, 11.5), op(13.4, 0.3, 14.4, 15.4, 15.9)],
                "E": [op(5.0, 0.4, 8.0, 9.4, 10.0)], "N": [op(5.0, 0.4, 8.0, 9.4, 10.0)]}
        door = op(8.5, 0.95, 0.0, 2.2, 3.6)
        for i, (k, f) in enumerate(fs.items()):
            rag = C.ragged(top, 2.6, 0.3, 40 + i, notch[k])
            if k == "W":
                C.wall(col, P + "keep_WLow", f, 0, 17.0, -0.4, 12.0, [door] + [o for o in wins[k] if o.apex < 12], "near", reveal=0.6, quoins=(True, True), seed=700)
                C.wall(col, P + "keep_WHigh", f, 0, 17.0, 12.0, top, [o for o in wins[k] if o.apex > 12], "far", rag, thick=1.7, quoins=(True, False), seed=701)
            else:
                C.wall(col, P + "keep_" + k, f, 0, 17.0, -2.5, top, wins[k], "far", rag, thick=1.7, quoins=(True, True), seed=702 + i)
            for j, o in enumerate(wins[k]):
                C.lit_window(col, f"{P}keep_Win{k}{j}", f, o, lit=(i + j) % 2 == 0, lights=1 if o.hw < 0.4 else 2)
            for u in (0.75, 16.25):                                                           # clasping corner buttresses
                p = f.to3(u, 0, 0.28)
                C.block_pier(col, f"{P}keep_Clasp{k}{int(u)}", p[:2], (1.5, 0.56) if k in "SN" else (0.56, 1.5), -2.5, 12.5 if (k, int(u)) not in (("W", 16), ("S", 0)) else 10.5, 0, 720 + i, "near" if k == "W" else "far", 0.7)
        C.dress(stone.door_surround(col, P + "keep_DoorStone", (x0, 8.0, 0.0), (0, -1, 0), (-1, 0, 0), 0.92, 2.2, 3.5, seed=730))
        timber.plank_door(col, P + "keep_Door", (x0, 8.0, 0.0), (0, -1, 0), (-1, 0, 0), 0.92, 2.2, 3.5, seed=731)
        cx, cy = B["centre"]
        q = np.linspace(0, 2 * np.pi, 4, endpoint=False) + math.pi / 4
        L.mesh(col, P + "keep_Floor", np.stack([cx + 11.2 * np.cos(q), cy + 11.2 * np.sin(q), np.full(4, 13.6)], 1), np.array([(0, 1, 2, 3)]), C.joint(), False)
        rs = np.random.default_rng(8)
        a, r = rs.uniform(0, 6.28, 320), rs.uniform(7.3, 10.5, 320)                           # fallen stones round the foot of the round tower
        L.boulders(col, P + "keep_Rubble", np.stack([cx + r * np.cos(a), cy + r * np.sin(a), 13.7 + 0.5 * rs.random(320)], 1), (0.25, 1.0), None, 732)
        h = B["top"] - B["z0"]
        d = C.drum((cx, cy, B["z0"]), B["r"], h, B["r"] * 0.985)
        ops = [op(spec.lab_window_u(d, a), w["half_w"], w["sill"], w["spring"], w["apex"]) for a in w["angles"]] + [C.loop(d.u_at(a), 24.5) for a in (200, 290, 340, 70)]
        C.round_tower(col, P + "keep_Lab", (cx, cy), B["r"], h, B["z0"], taper=0.985, roof=0.0, openings=ops, broken=0.3, plinth=False, seed=740)
        for i, o in enumerate(ops[:7]):
            C.lit_window(col, f"{P}keep_LabWin{i}", d, o, key="MAT_sk_castle_glow_lab", colour=(0.62, 0.80, 1.0), power=5.0)
        n = int(d.length / 0.8)
        u = np.linspace(0, d.length, n + 1)
        for j, z in enumerate((31.6, 41.4)):
            C.prisms(col, f"{P}keep_LabString{j}", d, C.box_quads(u[:-1] + 0.004, u[1:] - 0.004, z, z + 0.24), -0.2, 0.15, 0.06, 745 + j)
        t = spec.TURRET
        s = C.drum((*t["centre"], t["z0"]), t["r"], t["top"] - t["z0"], t["r"] * 0.94, (-0.014, -0.006))
        slits = [op(s.u_at(225 + 37 * k), 0.16, 14.0 + 4.1 * k, 15.0 + 4.1 * k, 15.25 + 4.1 * k) for k in range(8)]
        C.round_tower(col, P + "keep_Turret", t["centre"], t["r"], t["top"] - t["z0"], t["z0"], (-0.014, -0.006), 0.94, 9.0, (-0.8, -0.3), slits, crown=False, near=(100, 260, 11.5), seed=750)
        for i, o in enumerate(slits):
            C.lit_window(col, f"{P}keep_TurretWin{i}", s, o, lit=i % 3 != 1, tracery=False)
        for i, (x, y, r, z1, roof, rl) in enumerate(((x1, y0, 1.8, 25.5, 7.5, (0.6, -0.3)), (x0, y1, 1.7, 22.5, 0.0, (0, 0)), (x1, y1, 1.6, 23.0, 6.5, (0.3, 0.4)))):
            C.round_tower(col, f"{P}keep_Bartizan{i}", (x, y), r, z1 + 2.5, -2.5, roof=roof, roof_lean=rl, crown=False, top=None if roof else C.ragged(z1, 4.0, 0.4, 6), near=(90, 270, 12.0) if i == 1 else None, seed=770 + 10 * i)
        L.ivy(col, P + "keep_Ivy", fs["W"], 11.5, 16.8, 13.0, 160, 14, 0.0, holes=wins["W"] + [door], seed=790)
        if "towertop" not in without:                                                          # stand-ins: the deck, the hatch, a hoist frame and the mast
            q = np.linspace(0, 2 * np.pi, 33)
            zt, r1 = spec.HATCH["deck"], B["r"]
            V = np.concatenate([np.stack([cx + r * np.cos(q), cy + r * np.sin(q), np.full(33, zt)], 1) for r in (2.4, r1)])
            i = np.arange(32)
            L.mesh(col, P + "keep_TopDeck", V, np.stack([i, i + 33, i + 34, i + 1], 1), C.joint(), False)
            legs = [(cx + sx * 2.5, cy + sy * 1.7) for sx in (-1, 1) for sy in (-1, 1)]
            timber.members(col, P + "keep_TopFrame", [((x, y, zt - 0.2), (cx + (x - cx) * 0.75, cy + (y - cy) * 0.3, zt + 6.6), 0.3, 0.3) for x, y in legs] +
                           [((cx - 3.0, cy, zt + 6.7), (cx + 3.0, cy, zt + 6.7), 0.34, 0.4)] + [((cx + s_ * 2.2, cy - 1.2, zt + 2.6), (cx + s_ * 2.2, cy + 1.2, zt + 2.6), 0.2, 0.22) for s_ in (-1, 1)], seed=791)
            metal.bar(col, P + "keep_TopMast", [(cx + 4.6, cy + 2.2, zt - 0.2), (cx + 4.6, cy + 2.2, zt + 8), (cx + 4.7, cy + 2.2, spec.MAST_TOP)], (0.2, 0.2), taper=0.2, round_=True, sides=12)
        lights += [("Lab_Hatch", (cx, cy, spec.HATCH["deck"] + 1.2), 1400.0, (0.62, 0.8, 1.0), 0.9)]
        done("keep")

    if "court" in zones:
        R = spec.RANGE                                                                         # the north range: kitchens and stable
        x0, x1, y0, y1 = R["x0"], R["x1"], R["y0"], R["y1"]
        f = C.face((x0, y0), (x1, y0))
        ops = [op(2.6, 0.7, 0.0, 1.8, 2.5), op(6.0, 0.4, 1.3, 2.3, 2.8), op(9.0, 1.3, 0.0, 1.9, 3.1), op(12.6, 0.4, 1.3, 2.3, 2.8), op(15.6, 0.4, 1.3, 2.3, 2.8)]
        C.wall(col, P + "court_Range", f, 0, 18, -0.4, R["eaves"], ops, "near", reveal=0.4, seed=800)
        for i in (1, 3, 4):
            C.lit_window(col, f"{P}court_RangeWin{i}", f, ops[i], lit=i != 3)
        timber.plank_door(col, P + "court_RangeDoor", (x0 + 2.6, y0, 0), (1, 0, 0), (0, -1, 0), 0.68, 1.8, 2.5, seed=801)
        tp = C.gable(y1 - y0, R["eaves"] - 0.1, R["ridge"], 0.4)
        C.wall(col, P + "court_RangeW", C.face((x0, y1), (x0, y0)), 0, y1 - y0, -0.4, R["ridge"] + 0.4, (), "near", tp, quoins=(False, True), seed=802)
        C.wall(col, P + "court_RangeE", C.face((x1, y0), (x1, y1)), 0, y1 - y0, -0.4, R["ridge"] + 0.4, (), "far", tp, quoins=(True, False), seed=803)
        C.pitched_roof(col, P + "court_RangeRoof", (x0 + 0.4, (y0 + y1) / 2), (x1 - 0.4, (y0 + y1) / 2), (y1 - y0) / 2 + 0.1, R["eaves"], R["ridge"], 0.35, 0.4, missing=0.03, holes=[(1, 0.6, 0.45, 1.1)], seed=804)
        C.chimney(col, P + "court_RangeChimney", (x0 + 0.8, 18.7, 4.0), (1.5, 1.0), 8.5, 2, math.pi / 2, 805)
        stone_steps = stone.steps(col, P + "court_HallSteps", (-14.9, -14.0, -0.12), (1, 0, 0), 3.0, 2, 0.16, 0.5, seed=806)
        C.dress(stone_steps)
        for i, (p, fc) in enumerate(spec.TORCHES):
            _, li = metal.wall_torch(col, f"{P}court_Torch{i}", p, fc, seed=810 + i, watts=520.0)
            lights += li
        done("court")
    return lights


# ------------------------------------------------------------------------------------------------ lighting
def make_lighting(spec, lights):
    """Builds the skies, suns, flame lamps, haze and mist of every preset; set_preset() then chooses."""
    import kit
    from setkit import landscape as L
    from mathutils import Vector
    flames = kit.collection("EXT2_Flames")
    for name, loc, watts, colour, radius in lights:
        d = bpy.data.lights.new("EXT2_L_" + name, "POINT")
        d.color, d.shadow_soft_size, d.energy = colour, radius, watts
        ob = bpy.data.objects.new(d.name, d)
        ob.location, ob["watts"] = loc, watts
        ob.visible_camera = False
        flames.objects.link(ob)
    air = kit.collection("EXT2_Air")
    L.haze(air, "EXT2_Haze", (0, 0, 40), (1000, 1000, 190), 0.0007)
    L.mist(air, "EXT2_MistValley", (0, 0, -33), (620, 620, 34), 0.010, -46.0, 24.0, 0.016, 1)
    L.mist(air, "EXT2_MistGraves", (-56, -26, -6.5), (62, 50, 7), 0.035, -9.2, 4.4, 0.10, 2)
    for k, p in spec.PRESETS.items():
        col = kit.collection("EXT2_Suns_" + k)
        for i, (frm, power, colour, angle) in enumerate(p["suns"]):
            d = bpy.data.lights.new(f"EXT2_Sun_{k}{i}", "SUN")
            d.energy, d.color, d.angle = power, colour, math.radians(angle)
            ob = bpy.data.objects.new(d.name, d)
            ob.rotation_euler = Vector(frm).to_track_quat("Z", "Y").to_euler()
            col.objects.link(ob)
        L.sky("EXT2_Sky_" + k, **p["sky"]).use_fake_user = True


def set_preset(name, spec=None):
    """Switch the open file to a lighting preset."""
    if spec is None:
        import spec
    from setkit import landscape as L
    p, sc = spec.PRESETS[name], bpy.context.scene
    sc.world = bpy.data.worlds["EXT2_Sky_" + name]
    for k in spec.PRESETS:
        c = bpy.data.collections["EXT2_Suns_" + k]
        c.hide_render = c.hide_viewport = k != name
    L.set_wet(p["wet"])
    for key, level in (("MAT_sk_castle_glow_warm", p["windows"]), ("MAT_sk_castle_glow_lab", p["lab"])):
        if key in bpy.data.materials:
            bpy.data.materials[key].node_tree.nodes["POWER"].outputs[0].default_value = level
    for ob in bpy.data.collections["EXT2_Flames"].objects:
        ob.data.energy = ob["watts"] * (p["lab"] / 5.0 if ob.name.startswith("EXT2_L_Lab") else p["torches"])
    nd = bpy.data.materials["MAT_sk_land_haze_EXT2_Haze"].node_tree.nodes
    next(n for n in nd if n.bl_idname == "ShaderNodeVolumePrincipled").inputs["Density"].default_value = p["haze"]
    for m, d in (("EXT2_MistValley", 0.010), ("EXT2_MistGraves", 0.035)):
        bpy.data.materials["MAT_sk_land_mist_" + m].node_tree.nodes["DENSITY"].inputs[1].default_value = d * p["mist"]
    sc.view_settings.exposure = p["exposure"]
    sc["preset"] = name
    print("PRESET", name)


def new_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.view_settings.view_transform, sc.view_settings.look = "AgX", "AgX - Medium High Contrast"
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.volume_bounces, sc.cycles.max_bounces = 256, True, 0, 6
    sc.cycles.diffuse_bounces, sc.cycles.transparent_max_bounces, sc.cycles.volume_max_steps = 3, 16, 128
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    return sc


if __name__ == "__main__":
    import spec
    sys.modules["castle_exterior2"] = sys.modules["__main__"]                 # so a part's `from castle_exterior2 import ground_z` finds this one
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    name = argv[0] if argv else "storm"
    wanted = argv[1].split(",") if len(argv) > 1 else [p for p in PARTS if (HERE / "exterior2" / f"{p}.py").exists()]
    sc = new_scene()
    import kit
    from setkit import core
    t0 = time.time()
    room = kit.collection("EXT2_Room")
    lights = build_room(room, spec, without=wanted)
    print(f"ROOM: {len(room.all_objects)} objects, {core.tri_count(room.all_objects):,} real tris in {time.time() - t0:.0f}s")
    for part in wanted:
        col = kit.collection("EXT2_" + part)
        mod = importlib.import_module(part)
        mod.build(col, spec)
        lights += list(getattr(mod, "LIGHTS", []))
        bpy.context.view_layer.update()
        print(f"PART {part}: {len(col.all_objects)} objects, {core.tri_count(col.all_objects):,} tris")
    make_lighting(spec, lights)
    cams = kit.collection("EXT2_Cameras")
    for k, (loc, look, lens) in {**spec.CAMERAS, **getattr(spec, "CLOSE", {})}.items():
        kit.camera("CAM_EXT2_" + k, loc, look, lens, cams).data.clip_end = 6000
    sc.camera = bpy.data.objects["CAM_EXT2_Hero"]
    set_preset(name, spec)
    from setkit import glow
    glow.bloom(sc, 0.4, 0.65, 6.0)      # lens glow on torches and the laboratory windows
    bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "castle_exterior2.blend"), compress=True)
    print("EXT2 DONE parts", wanted, "objects", len(bpy.data.objects))
