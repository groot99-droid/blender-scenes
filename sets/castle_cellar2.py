"""Assembles the rebuilt castle cellars (cellar2) and saves sets/castle_cellar2.blend.

Run:  blender -b --python castle_cellar2.py [-- part,part,...]      (default: every builder part file present in cellar2/)
build_room(col, spec) builds the ROOMS THEMSELVES from the setkit library alone (floors, walls, vaults, ribs, cross
walls and arches, the west door, steps, the barred graveyard door, ledges, sink, torches, the slab lamp, rack frames)
and returns the lights its flames cast; cellar2/test_part.py calls it too, so every builder part is tested standing
in the real rooms. The parts in cellar2/<part>.py are built by builders (see cellar2/spec.py OWNS and
cellar2/BRIEFS.md). This file adds what nothing else owns: the kept prop models, the lamps for every LIGHTS entry,
night light at the graveyard door, haze, cameras and render defaults.
Controls (empty CELLAR2_CONTROLS): torches 0..1, lamp 0..1 (over the slab), moon 0..1, haze 0..1.
"""
import importlib
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "cellar2"), str(HERE)]
P = "CELLAR2_Room_"
PARTS = ("tombs", "cellarage", "bones")                  # bones after tombs: it takes the old code-made piles out
N, S, E, W = (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0)


def build_room(col, spec, only=None):
    """only: an optional tuple of room names from spec.ROOMS to build just those (the test harness uses it)."""
    from setkit import core, floor, metal, scatter, stone, timber
    lights = []
    rooms = {k: v for k, v in spec.ROOMS.items() if only is None or k in only}

    def room_of(x):
        return next((k for k, v in spec.ROOMS.items() if v[0] - 0.3 <= x <= v[1] + 0.3), None)
    torch = []
    # south-wall torches in the wine cellar hang on the free stone between the bottle racks (racks stand at x 1.0-2.6, 2.9-4.5, 4.8-6.4)
    REHUNG = {(2.2, -1): 2.75, (6.5, -1): 6.78}
    for x, s, z in spec.TORCHES:
        x = REHUNG.get((x, s), x)
        k = room_of(x)
        if k in rooms:
            torch.append(((x, s * (spec.ROOMS[k][2] - 0.005), z), (0, -s, 0)))
    lamp_hook = (spec.LAMP["x"], spec.LAMP["y"], spec.SPRING + spec.RISE - 0.02)
    st = stone.stains(flames=[metal.flame_at(p, f) for p, f in torch] + [(lamp_hook[0], lamp_hook[1], lamp_hook[2] - 1.2)],
                      soot=0.1, soot_high=(1.8, 5.0, 0.35), damp=1.0, damp_floor=1.5, streaks=0.9, grime=0.5)

    # ---- each vaulted room: floor, two side walls, the vault
    worn = {"wine": [([(0.3, 0.0), (12.7, 0.0)], 0.9, 0.9), ([(3.0, 0.0), (3.5, 3.6), (6.5, 3.6)], 0.5, 0.6), ([(4.0, 0.0), (4.0, -4.2)], 0.5, 0.5)],
            "dissect": [([(13.3, 0.0), (17.6, 0.0)], 0.9, 0.9), ([(21.4, 0.0), (25.7, 0.0)], 0.9, 0.9),
                        ([(17.6, 0.0), (18.0, 1.3), (21.0, 1.3), (21.4, 0.0), (21.0, -1.3), (18.0, -1.3), (17.6, 0.0)], 0.55, 1.0), ([(16.0, -1.0), (15.8, -4.0)], 0.5, 0.6)],
            "tunnel": [([(26.3, 0.0), (35.7, 0.0)], 0.7, 1.0)],
            "crypt": [([(36.3, 0.0), (43.2, 0.0)], 0.8, 0.9)]}
    floors = {}
    for i, (k, (x0, x1, half, spring, rise)) in enumerate(rooms.items()):
        tag = P + k.capitalize()
        floors[k] = floor.flagstones(col, tag + "_Floor", core.rect(x0 - 0.02, -half - 0.02, x1 + 0.02, half + 0.02), seed=60 + i, paths=worn[k],
                                     across=(k in ("tunnel",)), damp=1.3)
        stone.wall(col, tag + "_WallN", stone.plane((x0, half, 0), E, S), 0.0, x1 - x0, 0.0, spring, seed=70 + i, stain=st)
        stone.wall(col, tag + "_WallS", stone.plane((x0, -half, 0), E, N), 0.0, x1 - x0, 0.0, spring, seed=80 + i, stain=st)
        stone.vault(col, tag + "_Vault", (x0, 0, 0), E, x1 - x0, half, spring, rise, seed=90 + i, stain=st)
        scatter.lumps(col, tag + "_Grit", floors[k], density=35, seed=5 + i)
    if "wine" in floors:
        scatter.straw(col, P + "Wine_Straw", floors["wine"], density=55, seed=6, edges=4.0,
                      where=lambda x, y: 0.5 + 2.5 * ((x > 7.6) & (y < -2.6)))               # thick round the ice
    for k, x in enumerate(spec.RIBS):
        if room_of(x) in rooms:
            stone.arch(col, f"{P}Rib{k}", (x, 0, 0), N, spec.HALF - 0.01, spec.SPRING, spec.RISE - 0.01, 0.34, ring=0.24, kind="round", inside=True, seed=100 + k, stain=st)

    # ---- cross walls: a stone face on each room side, voussoir arches through the thickness, thresholds
    def face(name, xf, nx, room, door=None, seed=1, sill=0.0, round_head=False):
        _, _, half, spring, rise = spec.ROOMS[room]
        ops = []
        if door:
            apex = door["spring"] + (door["half_w"] if round_head else door["rise"])
            ops.append(stone.opening(0.0, door["half_w"], sill, door["spring"], apex, ring=0.30, surround=True))
        stone.wall(col, name, stone.plane((xf, 0, 0), N, (nx, 0, 0)), -half, half, 0.0, spring + rise, ops, seed=seed, stain=st, core_thick=0.24,
                   **stone.vault_shape(half, spring, rise))
    D = spec.DOORWAYS
    if "wine" in rooms:
        face(P + "Wine_EndW", 0.25, 1, "wine", D[0.0], 110)
        d = D[0.0]
        stone.door_surround(col, P + "WestDoorSurround", (0.25, 0, 0), S, E, d["half_w"], d["spring"], d["spring"] + d["rise"], seed=111, stain=st)
        timber.plank_door(col, P + "WestDoor", (0.25, 0, 0), S, E, d["half_w"], d["spring"], d["spring"] + d["rise"], seed=112, stain=st)
        face(P + "Wine_EndE", 12.75, -1, "wine", D[13.0], 113)
    if "dissect" in rooms:
        face(P + "Dissect_EndW", 13.25, 1, "dissect", D[13.0], 114)
        face(P + "Dissect_EndE", 25.75, -1, "dissect", D[26.0], 115)
    if "crypt" in rooms:
        face(P + "Crypt_EndW", 36.25, 1, "crypt", D[36.0], 116)
        gd = spec.GRAVE_DOOR
        face(P + "Crypt_EndE", 46.0, -1, "crypt", dict(half_w=gd["half_w"], spring=gd["spring"], rise=gd["rise"]), 117, sill=gd["sill"], round_head=True)
        stone.arch(col, P + "GraveDoorArch", (46.3, 0, 0), N, gd["half_w"], gd["spring"], gd["half_w"], 0.6, kind="round", base=gd["sill"], seed=118, stain=st)
        stone.blocks(col, P + "GraveDoorSill", [(46.0, 46.75, -1.15, 1.15, gd["sill"] - 0.2, gd["sill"])], seed=119, stain=st, r=0.02)
        runs = []
        for j in range(9):                                                       # the barred door: night beyond
            y = -0.72 + j * 0.18
            runs.append(((46.32, y, gd["sill"] + 0.01), (46.32, y, gd["spring"] + math.sqrt(max(0.0, gd["half_w"] ** 2 - y * y)) + 0.02), (0.022, 0.022)))
        for zz in (gd["sill"] + 0.22, gd["sill"] + 1.0, gd["spring"] - 0.05):
            runs.append(((46.35, -gd["half_w"] - 0.03, zz), (46.35, gd["half_w"] + 0.03, zz), (0.045, 0.012)))
        metal.bars(col, P + "GraveDoorBars", runs, round_=False)
        lights.append(("Moon_GraveDoor", (47.6, 0.0, 3.2), 420.0, (0.5, 0.65, 1.0), 0.5))
        s_ = spec.STEPS
        stone.steps(col, P + "CryptSteps", (s_["x0"], 0, 0), E, s_["width"], s_["n"], s_["rise"], s_["going"], seed=120, stain=st)
        for k, (x0, side) in enumerate(spec.LEDGES):
            ya, yb = sorted((side * 3.6, side * 2.7))
            stone.ashlar(col, f"{P}Ledge{k}", (x0, x0 + 2.1, ya, yb, 0.0, 0.62), course=0.25, length=0.7, seed=121 + k, stain=st, cap=0.12)
    for x, d in D.items():
        if x == 0.0 or not (room_of(x - 0.5) in rooms or room_of(x + 0.5) in rooms):
            continue
        stone.arch(col, f"{P}Arch{int(x)}", (x, 0, 0), N, d["half_w"], d["spring"], d["rise"], spec.CROSS_T, kind="pointed", seed=130 + int(x), stain=st)
        stone.blocks(col, f"{P}Threshold{int(x)}", [(x - 0.3, x + 0.3, -d["half_w"], 0.0, -0.1, -0.004), (x - 0.3, x + 0.3, 0.0, d["half_w"], -0.1, -0.006)], seed=140 + int(x), stain=st, r=0.015)

    # ---- the stone sink in the dissecting room: a trough on two piers
    if "dissect" in rooms:
        sk = spec.SINK
        ya, yb, zt = -spec.HALF + 0.03, -spec.HALF + 0.03 + sk["depth"], sk["top"]
        stone.blocks(col, P + "Sink", [(sk["x0"], sk["x0"] + 0.3, ya, yb, 0.0, zt - 0.3), (sk["x1"] - 0.3, sk["x1"], ya, yb, 0.0, zt - 0.3),
                                       (sk["x0"] - 0.03, sk["x1"] + 0.03, ya, yb, zt - 0.3, zt - 0.2), (sk["x0"] - 0.03, sk["x1"] + 0.03, yb - 0.1, yb, zt - 0.2, zt),
                                       (sk["x0"] - 0.03, sk["x1"] + 0.03, ya, ya + 0.1, zt - 0.2, zt), (sk["x0"] - 0.03, sk["x0"] + 0.08, ya + 0.1, yb - 0.1, zt - 0.2, zt),
                                       (sk["x1"] - 0.08, sk["x1"] + 0.03, ya + 0.1, yb - 0.1, zt - 0.2, zt)], seed=150, stain=st, r=0.018)
        # the hook and its rod run up into the crown (the soffit is at spec.SPRING + spec.RISE + 0.003), under a round iron plate bedded in the vault
        hook_in = (lamp_hook[0], lamp_hook[1], spec.SPRING + spec.RISE + 0.035)
        _, li = metal.hanging_lamp(col, P + "SlabLamp", hook_in, spec.LAMP["drop"] + (hook_in[2] - lamp_hook[2]), shade=0.5, seed=4, watts=650.0)
        import bmesh
        from setkit import mats
        for nm, rad, z0, dz in (("Plate", 0.1, 0.0, 0.026), ("Collar", 0.045, -0.02, 0.024)):
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, segments=28, radius1=rad, radius2=rad * 0.96, depth=dz)
            bmesh.ops.translate(bm, vec=(lamp_hook[0], lamp_hook[1], spec.SPRING + spec.RISE + 0.003 + z0 - dz / 2 + 0.012), verts=bm.verts)
            me = bpy.data.meshes.new(P + "SlabLamp_" + nm)
            bm.to_mesh(me)
            bm.free()
            for pl in me.polygons:
                pl.use_smooth = True
            me.materials.append(mats.metal_set()["iron"])
            col.objects.link(bpy.data.objects.new(me.name, me))
        lights += [("Lamp_Slab", loc, wt, c, rad) for _, loc, wt, c, rad in li]

    # ---- torches
    for i, (p, f) in enumerate(torch):
        _, li = metal.wall_torch(col, f"{P}Torch{i:02d}", p, f, seed=30 + i, watts=130.0)
        lights += li

    # ---- bottle-rack frames in the wine cellar (a builder fills them)
    if "wine" in rooms:
        rk = spec.RACKS
        for k, x in enumerate(rk["x"]):
            timber.shelving(col, f"{P}Rack{k}", (x, -spec.HALF + 0.03, spec.FLOOR), E, rk["width"], rk["height"], rk["depth"], rk["shelves"], seed=160 + k, back=False, first=0.2)
    return lights


if __name__ == "__main__":
    import kit
    import spec

    def prop(file, name, *a):
        if (HERE / "props" / file).exists():
            kit.prop(file, name, *a)
        else:
            print("PROP MISSING", file, "- left out")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    wanted = argv[0].split(",") if argv else [p for p in PARTS if (HERE / "cellar2" / f"{p}.py").exists()]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    controls = bpy.data.objects.new("CELLAR2_CONTROLS", None)
    controls.location = (0, 0, -1)
    sc.collection.objects.link(controls)
    for prop_name in ("torches", "lamp", "moon", "haze"):
        controls[prop_name] = 1.0
        controls.id_properties_ui(prop_name).update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0)

    def drive(id_data, path, control, value):
        dr = id_data.driver_add(path).driver
        dr.type = "SCRIPTED"
        v = dr.variables.new()
        v.name, v.targets[0].id, v.targets[0].data_path = "c", controls, f'["{control}"]'
        dr.expression = f"c * {value}"

    C_LIGHT, C_PROP, C_CAM = (kit.collection(n) for n in ("CELLAR2_Lights", "CELLAR2_Props", "CELLAR2_Cameras"))
    from setkit import core
    t0 = time.time()
    C_ROOM = kit.collection("CELLAR2_Room")
    lights = [("room", *l) for l in build_room(C_ROOM, spec)]
    bpy.context.view_layer.update()
    print(f"ROOM: {len(C_ROOM.all_objects)} objects, {core.tri_count(C_ROOM.all_objects):,} tris in {time.time() - t0:.0f}s")
    for part in wanted:                                                     # ---- the builder parts
        col = kit.collection("CELLAR2_" + part)
        t0 = time.time()
        mod = importlib.import_module(part)
        mod.build(col, spec)
        lights += [(part, *l) for l in getattr(mod, "LIGHTS", [])]
        bpy.context.view_layer.update()
        print(f"PART {part}: {len(col.all_objects)} objects, {core.tri_count(col.all_objects):,} tris in {time.time() - t0:.0f}s")

    cold, warm = (0.45, 0.6, 1.0), (1.0, 0.55, 0.22)                        # fill, so no corner of the set is unreadable
    lights += [("fill", "Moon_Crypt", (44.6, 0.3, 3.0), 300.0, cold, 0.8), ("fill", "Moon_CryptDeep", (40.6, -0.1, 3.1), 130.0, cold, 1.0),
               ("fill", "Lantern_Racks", (3.7, -3.1, 2.1), 75.0, warm, 0.12), ("fill", "Lantern_WestDoor", (1.7, 1.7, 2.3), 60.0, warm, 0.12),
               ("fill", "Moon_Coffin", (40.2, 1.9, 2.5), 34.0, cold, 0.35), ("fill", "Lantern_Coffin", (42.9, 2.0, 1.7), 16.0, warm, 0.1)]
    shut = bpy.data.meshes.new("CELLAR2_WestDoorDark")                      # no night sky under the shut west door
    shut.from_pydata([(-0.6, -2.5, -0.5), (-0.6, 2.5, -0.5), (-0.6, 2.5, 4.5), (-0.6, -2.5, 4.5), (0.2, -2.5, -0.06), (0.2, 2.5, -0.06), (-0.6, -2.5, -0.06), (-0.6, 2.5, -0.06)], [],
                     [(0, 1, 2, 3), (4, 5, 7, 6)])
    dark = bpy.data.materials.new("MAT_cellar2_dark")
    dark.use_nodes = True
    dark.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.004, 0.004, 0.004, 1)
    shut.materials.append(dark)
    C_PROP.objects.link(bpy.data.objects.new("CELLAR2_WestDoorDark", shut))
    for part, name, loc, watts, colour, radius in lights:                   # ---- the light the flames cast
        dl = bpy.data.lights.new("CELLAR2_L_" + name, "POINT")
        dl.color, dl.shadow_soft_size = colour, radius
        ob = bpy.data.objects.new("CELLAR2_L_" + name, dl)
        ob.location = loc
        C_LIGHT.objects.link(ob)
        drive(dl, "energy", "lamp" if name.startswith("Lamp") else "moon" if name.startswith("Moon") else "torches", watts)

    world = bpy.data.worlds.new("CELLAR2_Night")                            # only seen through the bars of the graveyard door
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value, bg.inputs[1].default_value = (0.02, 0.04, 0.1, 1), 0.8
    sc.world = world

    hm = bpy.data.materials.new("MAT_cellar2_haze")                         # damp air: one thin haze box in each room
    hm.use_nodes = True
    nt = hm.node_tree
    nt.nodes.clear()
    out, vol = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1)
    vol.inputs["Anisotropy"].default_value = 0.5
    nt.links.new(vol.outputs[0], out.inputs["Volume"])
    drive(vol.inputs["Density"], "default_value", "haze", 0.006)
    for k, (x0, x1, half, spring, rise) in spec.ROOMS.items():
        a, b, c = x0 + 0.05, x1 - 0.05, half - 0.05
        me = bpy.data.meshes.new("CELLAR2_Haze_" + k)
        zt = spring + rise * 0.55
        me.from_pydata([(a, -c, 0.02), (b, -c, 0.02), (b, c, 0.02), (a, c, 0.02), (a, -c * 0.8, zt), (b, -c * 0.8, zt), (b, c * 0.8, zt), (a, c * 0.8, zt)], [],
                       [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        me.materials.append(hm)
        hz = bpy.data.objects.new("CELLAR2_Haze_" + k, me)
        hz.visible_shadow = False
        C_LIGHT.objects.link(hz)

    # ---- the kept prop models
    K = spec.KEPT
    prop("sheeted_body.glb", "CELLAR2_Prop_SlabFigure", K["sheeted_body_slab"], 0.0, 2.0, C_PROP)
    prop("sheeted_body.glb", "CELLAR2_Prop_ColdFigure", K["sheeted_body_trestle"], math.pi, 1.9, C_PROP)
    prop("specimen_shelf.glb", "CELLAR2_Prop_Specimens", (K["specimen_shelf"][0], K["specimen_shelf"][1], spec.FLOOR), 0.0, 2.2, C_PROP)
    prop("instrument_table.glb", "CELLAR2_Prop_Instruments", (K["instrument_table"][0], K["instrument_table"][1], spec.FLOOR), math.pi, 1.25, C_PROP)
    for i, (x, y) in enumerate(K["sarcophagus"] if "tombs" in wanted else spec.TOMBS):      # all four are the old model until the tombs part exists
        prop("sarcophagus.glb", f"CELLAR2_Prop_Tomb_{i}", (x, y, spec.FLOOR), 0.0 if i % 2 == 0 else math.pi, 2.3, C_PROP)

    # ---- cameras: the five set views, then close views for judging detail
    for name, (loc, look, lens) in spec.CAMERAS.items():
        kit.camera("CAM_CELLAR2_" + name, loc, look, lens, C_CAM)
    CLOSE = {
        "WallClose": ((6.0, 4.1, 1.5), (6.9, 5.0, 1.8), 35), "VaultUp": ((6.5, -1.0, 1.6), (9.0, 1.5, 5.0), 20), "ArchThrough": ((10.2, -0.6, 1.6), (13.0, 0.3, 1.9), 28),
        "WestDoor": ((3.4, 1.0, 1.6), (0.25, 0.0, 1.5), 24), "Racks": ((3.6, -2.4, 1.5), (3.7, -5.0, 1.0), 28), "Sink": ((16.4, -2.6, 1.5), (15.8, -4.7, 0.7), 28),
        "Lamp": ((18.2, 1.6, 1.7), (19.5, 0.0, 2.75), 35), "Skull": ((38.85, -2.1, 1.12), (38.6, -3.05, 0.73), 42), "Bones": ((41.35, -1.95, 1.4), (41.75, -3.15, 0.68), 34), "Coffin": ((40.75, 1.9, 1.55), (41.35, 3.2, 0.78), 30), "TunnelIn": ((24.2, 0.3, 1.6), (30.0, 0.0, 1.4), 24), "Ledge": ((39.6, -0.6, 1.5), (38.6, -3.2, 0.6), 28), "LeaningSlab": ((42.5, -2.3, 1.45), (40.7, -3.4, 0.95), 35),
        "Steps": ((41.4, 1.2, 1.5), (46.0, 0.0, 2.2), 24), "Torch": ((6.0, 3.9, 1.9), (6.5, 5.0, 2.3), 35), "FloorRake": ((1.2, -0.8, 0.35), (7.0, 1.0, 0.0), 24),
    }
    for name, (loc, look, lens) in CLOSE.items():
        kit.camera("CAM_CELLAR2_" + name, loc, look, lens, C_CAM)
    sc.camera = bpy.data.objects["CAM_CELLAR2_Dissect"]
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.volume_bounces, sc.cycles.max_bounces = 256, True, 1, 8
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    from setkit import glow
    glow.bloom(bpy.context.scene, 0.4, 0.65, 8.0)      # lens glow on torches and lamps only
    bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "castle_cellar2.blend"), compress=True)
    print("CELLAR2 DONE parts", wanted, "objects", len(bpy.data.objects))
