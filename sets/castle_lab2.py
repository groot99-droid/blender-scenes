"""Assembles the rebuilt laboratory (lab2) and saves sets/castle_lab2.blend.

Run:  blender -b --python castle_lab2.py [-- part,part,...]      (default: every builder part file present in lab2/)
build_room(col, spec) builds the ROOM ITSELF from the setkit library alone (floor, round wall, windows, door, dome,
hatch, gallery, stair, torches, shelving frame, furnace) and returns the lights its flames cast; lab2/test_part.py
calls it too, so every builder part is tested standing in the real room. The parts in lab2/<part>.py are built by
builders (see lab2/spec.py OWNS and lab2/BRIEFS.md). This file adds what nothing else owns: the kept prop models,
the lamps for every LIGHTS entry, storm light, haze, cameras and render defaults.
Controls (empty LAB2_CONTROLS): torches 0..1, fire 0..1 (furnace), arcs 0..1, moon 0..1, haze 0..1.
"""
import importlib
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "lab2"), str(HERE)]
P = "LAB2_Room_"
PARTS = ("apparatus", "table", "furnace")


def build_room(col, spec):
    from setkit import core, fire, floor, glass, metal, scatter, stone, timber
    R, GAL, H = spec.RAD, spec.GAL, spec.H
    import bmesh
    from mathutils import Vector
    from setkit import mats
    Z = np.array((0.0, 0.0, 1.0))
    lights = []
    cyl = stone.cylinder((0, 0), R)
    torch = [(spec.polar(a, R - 0.005, z), spec.facing(a)) for a, z in spec.TORCHES]
    fa, fr = spec.FURNACE["angle"], spec.FURNACE["radius"]
    st = stone.stains(flames=[metal.flame_at(p, f) for p, f in torch] + [spec.polar(fa, R - 1.5, 0.75)], soot=0.08, soot_high=(6.0, 12.5, 0.5), damp=0.7, damp_floor=1.3)

    # ---- floor: flagstones, worn from the door to the table and round it; grit and plaster dust
    ring = [(1.9 * math.cos(math.radians(a)), 1.5 * math.sin(math.radians(a))) for a in range(0, 361, 30)]
    paths = [([(-6.4, 0.0), (-1.9, 0.0)], 0.7, 1.0), (ring, 0.55, 0.85), ([(0.0, -1.5), spec.polar(270, 4.9)[:2]], 0.5, 0.6),
             ([(-1.9, 0.0), spec.polar(150, 4.6)[:2]], 0.5, 0.6), ([(1.9, 0.0), spec.polar(0, 4.4)[:2]], 0.5, 0.6)]
    fl = floor.flagstones(col, P + "Floor", core.circle(0, 0, R + 0.03, 72), seed=31, paths=paths)
    scatter.lumps(col, P + "Grit", fl, density=45, seed=3)
    scatter.lumps(col, P + "Dust", fl, density=60, size=(0.002, 0.006), colours=((0.12, 0.11, 0.1), (0.3, 0.28, 0.25)), seed=4,
                  where=lambda x, y: np.exp(-(R - np.hypot(x, y)) / 0.5))

    # ---- the round wall, with rough openings for the windows and the door
    w, r, d = spec.WINDOW, spec.ROUGH, spec.DOOR
    ops = [stone.opening(cyl.u_at(a), w["half_w"] + r, w["sill"] - r, w["spring"], w["apex"] + r) for a in spec.WINDOW_ANGLES]
    ops.append(stone.opening(cyl.u_at(d["angle"]), d["half_w"], 0.0, d["spring"], d["apex"], ring=0.30, surround=True))
    stone.wall(col, P + "Wall", cyl, 0.0, cyl.length, 0.0, spec.WALL_TOP, ops, seed=1931, stain=st, bands=[GAL - 0.3], piece=cyl.length / 8)
    styles = (1, 5, 1, 7, 1, 5, 3)
    for i, a in enumerate(spec.WINDOW_ANGLES):
        p, _, n = cyl.frame_at(cyl.u_at(a))
        glass.gothic_window(col, f"{P}Window{i}", p + n * 0.035, -n, w["half_w"], w["sill"], w["spring"], w["apex"], rough=r, seed=i, style=styles[i % len(styles)])
    p, along, n = cyl.frame_at(cyl.u_at(d["angle"]))
    stone.door_surround(col, P + "DoorSurround", p + n * 0.03, along, n, d["half_w"], d["spring"], d["apex"], seed=7, stain=st)
    timber.plank_door(col, P + "Door", p + n * 0.03, along, n, d["half_w"], d["spring"], d["apex"], seed=8, stain=st)
    stone.moulded_course(col, P + "Cornice", core.circle(0, 0, R - 0.004, 180), spec.WALL_TOP - 0.08, seed=9, stain=st, height=0.18, closed=True)

    # ---- the dome up to the hatch: two bands of stones, eight raking struts, a heavy double curb, the leaves standing open
    t = np.linspace(0.0, math.pi / 2, 60)
    prof = np.stack([spec.EYE + (R - spec.EYE) * np.cos(t), spec.WALL_TOP + 0.1 + (H - spec.WALL_TOP - 0.1) * np.sin(t)], 1)
    for k, (i0, i1) in enumerate(((0, 30), (30, 59))):
        dome = stone.revolved((0, 0), prof[i0:i1 + 1])
        stone.wall(col, f"{P}Dome{k}", dome, 0.0, dome.around, 0.0, dome.length, seed=40 + k, stain=st, course=0.4, piece=dome.around / 4)
    hz = spec.HATCH
    curb = []
    for s in (-1, 1):
        for off, ln in ((0.19, 2.45), (0.56, 2.5)):
            curb.append(dict(p0=(-ln, s * (hz + off), H + 0.13), p1=(ln, s * (hz + off), H + 0.13), b=0.36, d=0.26, stop=0.2))
            curb.append(dict(p0=(s * (hz + off), -ln, H + 0.135), p1=(s * (hz + off), ln, H + 0.135), b=0.36, d=0.26, stop=0.2))
    timber.members(col, P + "HatchCurb", curb, seed=5)
    timber.members(col, P + "RoofStruts", [dict(p0=spec.polar(a, R - 0.1, spec.WALL_TOP + 0.3), p1=spec.polar(a, spec.EYE + 0.2, H - 0.16), b=0.2, d=0.24, sag=0.02)
                                           for a in range(0, 360, 45)], seed=6)
    CURB_TOP, HZ_HINGE, OPEN = H + 0.267, H + 0.262, math.radians(78)       # curb top; the leaf's hinge line sits on it (was 40 mm above)
    hbm = bmesh.new()

    def iron_box(c, ax, ay, az, hx, hy, hz_):
        ax, ay, az = Vector(ax).normalized(), Vector(ay).normalized(), Vector(az).normalized()
        m = Matrix(((ax.x * hx, ay.x * hy, az.x * hz_, c[0]), (ax.y * hx, ay.y * hy, az.y * hz_, c[1]), (ax.z * hx, ay.z * hy, az.z * hz_, c[2]), (0, 0, 0, 1)))
        bmesh.ops.create_cube(hbm, size=2.0, matrix=m)

    def iron_cyl(c, axis, rad, half):
        az = Vector(axis).normalized()
        ax = az.cross(Vector((1, 0, 0)) if abs(az.x) < 0.9 else Vector((0, 1, 0))).normalized()
        ay = az.cross(ax)
        m = Matrix(((ax.x, ay.x, az.x, c[0]), (ax.y, ay.y, az.y, c[1]), (ax.z, ay.z, az.z, c[2]), (0, 0, 0, 1)))
        bmesh.ops.create_cone(hbm, cap_ends=True, segments=14, radius1=rad, radius2=rad, depth=2 * half, matrix=m)
    for s in (-1, 1):
        leaf = timber.boards(col, f"{P}HatchLeaf{'W' if s < 0 else 'E'}", (0, 0, 0), (0, 1, 0), 2 * hz, 1.5, 0.02, 0.045, seed=10 + s)
        core.place(leaf, matrix=Matrix.Translation((s * (hz + 0.05), -hz, HZ_HINGE)) @ Matrix.Rotation(-s * OPEN, 4, "Y") @ Matrix.Translation((s * 0.76, 0, 0)))
        # real ironwork: two strap hinges (barrel on a plate bolted to the curb, strap along the leaf's inner face) and two iron props from the outer curb to the leaf's underside
        hp = Vector((s * (hz + 0.05), 0.0, HZ_HINGE))
        u = Vector((s * math.cos(OPEN), 0.0, math.sin(OPEN)))                # up the leaf
        nin = Vector((-s * math.sin(OPEN), 0.0, math.cos(OPEN)))             # out of the leaf's inner (upper) face
        for yy in (-1.0, 1.0):
            iron_box((hp.x + s * 0.045, yy, CURB_TOP + 0.004), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.12, 0.05, 0.004)
            iron_cyl((hp.x, yy, CURB_TOP + 0.016), (0, 1, 0), 0.016, 0.06)
            iron_box(hp + u * 0.26 + nin * 0.024, u, (0, 1, 0), nin, 0.26, 0.04, 0.004)
            iron_box(hp + u * 0.10 + nin * 0.024, u, (0, 1, 0), nin, 0.025, 0.05, 0.007)
        for yy in (-0.9, 0.9):
            base = Vector((s * 2.28, yy, CURB_TOP - 0.006))
            top = hp + u * 1.0 - nin * 0.022
            ax_ = (top - base).normalized()
            side = Vector((0, 1, 0)).cross(ax_).normalized()
            iron_box((base + top) / 2, ax_, (0, 1, 0), side, (top - base).length / 2, 0.016, 0.016)
            iron_box(base + Vector((0, 0, 0.012)), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.06, 0.05, 0.008)
            iron_box(top - ax_ * 0.01, ax_, (0, 1, 0), side, 0.04, 0.04, 0.006)
    me_ = bpy.data.meshes.new(P + "HatchIron")
    hbm.to_mesh(me_)
    hbm.free()
    for pl_ in me_.polygons:
        pl_.use_smooth = False
    me_.materials.append(mats.metal_set()["iron"])
    col.objects.link(bpy.data.objects.new(me_.name, me_))

    # ---- gallery: joists cantilevered from the wall, braces, a ring beam, tapered deck planks, an iron rail
    g = spec.GALLERY
    ri = g["r_in"]
    nj = 21
    ang = [g["a0"] + k * (g["a1"] - g["a0"]) / (nj - 1) for k in range(nj)]
    mem = []
    for k, a in enumerate(ang):
        mem.append(dict(p0=spec.polar(a, R + 0.25, GAL - 0.14), p1=spec.polar(a, ri - 0.06, GAL - 0.14), b=0.16, d=0.2, stop=0.25))
        mem.append(dict(p0=spec.polar(a, R + 0.05, GAL - 1.2), p1=spec.polar(a, ri + 0.3, GAL - 0.2), b=0.1, d=0.13, stop=0.12))
        if k:
            mem.append(dict(p0=spec.polar(ang[k - 1], ri + 0.02, GAL - 0.15), p1=spec.polar(a, ri + 0.02, GAL - 0.15), b=0.12, d=0.18, stop=0.1))
    timber.members(col, P + "GalleryFrame", mem, seed=11)
    arc = math.radians(g["a1"] - g["a0"])
    npl = int(arc * ri / 0.215)
    rng = np.random.default_rng(12)
    planks = []
    for k in range(npl):
        a = g["a0"] + (k + 0.5) * (g["a1"] - g["a0"]) / npl
        w0 = arc * ri / npl - 0.004
        planks.append(dict(p0=spec.polar(a, ri - 0.04 - rng.uniform(0, 0.03), GAL - 0.02 - rng.uniform(0, 0.003)), p1=spec.polar(a, R - 0.012, GAL - 0.02 - rng.uniform(0, 0.003)),
                           a=w0, a1=w0 * (R - 0.012) / ri, b=0.04, wear=float(rng.uniform(0.3, 0.8))))
    timber.joinery(col, P + "GalleryDeck", planks, seed=12, kind="floor", bevel=0.0015)
    runs = []
    for k, a in enumerate(ang):
        runs.append((spec.polar(a, ri + 0.02, GAL - 0.05), spec.polar(a, ri + 0.02, GAL + g["rail"]), (0.024, 0.024)))
        if k:
            for zz, sec in ((g["rail"], (0.036, 0.012)), (g["rail"] * 0.5, (0.02, 0.008)), (0.1, (0.02, 0.008))):
                runs.append((spec.polar(ang[k - 1], ri + 0.02, GAL + zz), spec.polar(a, ri + 0.02, GAL + zz), sec))
    for zz, sec in ((g["rail"], (0.036, 0.012)), (g["rail"] * 0.5, (0.02, 0.008))):          # the dead end at 145 degrees
        runs.append((spec.polar(ang[-1], ri + 0.02, GAL + zz), spec.polar(ang[-1], R - 0.03, GAL + zz), sec))
    metal.bars(col, P + "GalleryRail", runs, round_=False)

    # ---- stair: cantilevered oak treads with an iron strut under each and an iron rail on the open side
    s_ = spec.STAIR
    n_st = s_["steps"]
    da = (s_["a1"] - s_["a0"]) / n_st
    treads, runs, prev = [], [], None
    for i in range(n_st):
        a = s_["a0"] + i * da
        z = GAL * (i + 1) / n_st
        treads.append(dict(p0=spec.polar(a, R + 0.18, z - 0.032), p1=spec.polar(a, s_["r_in"], z - 0.032), a=0.36, b=0.064, chamfer=0.008, stop=0.25, wear=0.8))
        clear = abs(((a - d["angle"] + 180) % 360) - 180) > 10 or z - 0.8 > d["apex"] + 0.4
        if clear:
            runs.append((spec.polar(a, R + 0.02, z - 0.78), spec.polar(a, s_["r_in"] + 0.25, z - 0.07), (0.034, 0.012)))
        elif z - 0.35 > d["apex"] + 0.3:                                    # over the door: a shorter, shallower strut that starts above the door's surround
            runs.append((spec.polar(a, R + 0.02, max(z - 0.8, d["apex"] + 0.36)), spec.polar(a, s_["r_in"] + 0.25, z - 0.07), (0.034, 0.012)))
        top = spec.polar(a, s_["r_in"] + 0.05, z + 0.95)
        runs.append((spec.polar(a, s_["r_in"] + 0.05, z - 0.03), top, (0.02, 0.02)))
        if prev:
            runs.append((prev, top, (0.036, 0.012)))
        prev = top
    runs.append((prev, spec.polar(g["a0"], ri + 0.02, GAL + g["rail"]), (0.036, 0.012)))
    # an iron bearing shoe under each tread where it enters the wall: a shelf the tread lies on and a plate bolted to the stone (the 16 mm wall shell alone gave the tread too little to rest on)
    sbm = bmesh.new()
    for i in range(n_st):
        a = s_["a0"] + i * da
        z = GAL * (i + 1) / n_st
        rh = Vector((math.cos(math.radians(a)), math.sin(math.radians(a)), 0.0))
        th = Vector((-rh.y, rh.x, 0.0))
        for c, hx, hz_ in ((rh * (R - 0.09) + Vector((0, 0, z - 0.068)), 0.11, 0.006), (rh * (R - 0.002) + Vector((0, 0, z - 0.19)), 0.008, 0.125)):
            m = Matrix(((rh.x * hx, th.x * 0.06, 0, c.x), (rh.y * hx, th.y * 0.06, 0, c.y), (0, 0, hz_, c.z), (0, 0, 0, 1)))
            m[2][2] = hz_
            bmesh.ops.create_cube(sbm, size=2.0, matrix=m)
    me_s = bpy.data.meshes.new(P + "StairShoes")
    sbm.to_mesh(me_s)
    sbm.free()
    me_s.materials.append(mats.metal_set()["iron"])
    col.objects.link(bpy.data.objects.new(me_s.name, me_s))
    timber.joinery(col, P + "StairTreads", treads, seed=13, kind="floor", bevel=0.003)
    metal.bars(col, P + "StairIron", runs, round_=False)

    # ---- torches
    for i, (p, f) in enumerate(torch):
        _, li = metal.wall_torch(col, f"{P}Torch{i}", p, f, seed=20 + i)
        lights += li

    # ---- the specimen shelving frame on the south panel (a builder fills it)
    sh = spec.SHELVES
    f = np.array(spec.facing(sh["angle"]))
    timber.shelving(col, P + "Shelving", spec.polar(sh["angle"], R - 0.035, spec.FLOOR), np.cross(f, Z), sh["width"], sh["height"], sh["depth"], sh["n"], seed=14)

    # ---- the furnace: its stonework, ironwork and flue are the part lab2/furnace.py; the room keeps only the log fire it burns
    f = np.array(spec.facing(fa))
    X, O = np.cross(f, Z), np.array(spec.polar(fa, R - 0.02, 0.0))

    def at(lx, ly, lz):
        return tuple(O + lx * X + ly * f + lz * Z)
    _, li = fire.fire(col, P + "FurnaceFire", at(0.0, 0.95, 0.262), 0.55, seed=3)
    lights += [("Fire_" + nm, loc, wt, c, rad) for nm, loc, wt, c, rad in li]
    lights.append(("Fire_FurnaceMouth", at(0.0, 2.5, 0.55), 170.0, (1.0, 0.42, 0.12), 0.3))       # what the firebox throws out across the floor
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
    wanted = argv[0].split(",") if argv else [p for p in PARTS if (HERE / "lab2" / f"{p}.py").exists()]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    controls = bpy.data.objects.new("LAB2_CONTROLS", None)
    controls.location = (0, 0, -1)
    sc.collection.objects.link(controls)
    for prop_name in ("torches", "fire", "arcs", "moon", "haze"):
        controls[prop_name] = 1.0
        controls.id_properties_ui(prop_name).update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0)

    def drive(id_data, path, control, value):
        dr = id_data.driver_add(path).driver
        dr.type = "SCRIPTED"
        v = dr.variables.new()
        v.name, v.targets[0].id, v.targets[0].data_path = "c", controls, f'["{control}"]'
        dr.expression = f"c * {value}"

    C_LIGHT, C_PROP, C_CAM = (kit.collection(n) for n in ("LAB2_Lights", "LAB2_Props", "LAB2_Cameras"))
    t0 = time.time()
    C_ROOM = kit.collection("LAB2_Room")
    lights = [("room", *l) for l in build_room(C_ROOM, spec)]
    bpy.context.view_layer.update()
    from setkit import core
    print(f"ROOM: {len(C_ROOM.all_objects)} objects, {core.tri_count(C_ROOM.all_objects):,} tris in {time.time() - t0:.0f}s")
    for part in wanted:                                                     # ---- the builder parts
        col = kit.collection("LAB2_" + part)
        t0 = time.time()
        mod = importlib.import_module(part)
        mod.build(col, spec)
        lights += [(part, *l) for l in getattr(mod, "LIGHTS", [])]
        bpy.context.view_layer.update()
        print(f"PART {part}: {len(col.all_objects)} objects, {core.tri_count(col.all_objects):,} tris in {time.time() - t0:.0f}s")

    for part, name, loc, watts, colour, radius in lights:                   # ---- the light the flames and arcs cast
        dl = bpy.data.lights.new("LAB2_L_" + name, "POINT")
        dl.color, dl.shadow_soft_size = colour, radius
        ob = bpy.data.objects.new("LAB2_L_" + name, dl)
        ob.location = loc
        C_LIGHT.objects.link(ob)
        drive(dl, "energy", "arcs" if name.startswith("Arc") else "fire" if name.startswith("Fire") else "torches", watts)

    for ob in bpy.data.objects:                                             # arc geometry disappears when the arcs are off
        if "_Arc_" in ob.name and ob.type == "MESH":
            dr = ob.driver_add("hide_render").driver
            dr.type = "SCRIPTED"
            v = dr.variables.new()
            v.name, v.targets[0].id, v.targets[0].data_path = "c", controls, '["arcs"]'
            dr.expression = "c < 0.05"

    moon = bpy.data.lights.new("LAB2_Storm", "SUN")                        # cold storm light through the south-west windows
    moon.color, moon.angle = (0.45, 0.62, 1.0), math.radians(2.0)
    moon_ob = bpy.data.objects.new("LAB2_Storm", moon)
    moon_ob.rotation_euler = (math.radians(55), 0, math.radians(-35))
    C_LIGHT.objects.link(moon_ob)
    drive(moon, "energy", "moon", 6.0)
    sky = bpy.data.lights.new("LAB2_Sky", "SUN")                           # faint sky from the other side and down the hatch, so no glass is dead black
    sky.color, sky.angle = (0.45, 0.6, 1.0), math.radians(40)
    sky_ob = bpy.data.objects.new("LAB2_Sky", sky)
    sky_ob.rotation_euler = (math.radians(25), 0, math.radians(150))
    C_LIGHT.objects.link(sky_ob)
    drive(sky, "energy", "moon", 1.4)
    world = bpy.data.worlds.new("LAB2_Night")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value, bg.inputs[1].default_value = (0.02, 0.035, 0.08, 1), 0.7
    sc.world = world

    hz = 4.3                                                                # thin haze: shafts from the windows and the hatch
    haze_me = bpy.data.meshes.new("LAB2_Haze")
    haze_me.from_pydata([(-hz, -hz, 0.02), (hz, -hz, 0.02), (hz, hz, 0.02), (-hz, hz, 0.02), (-hz, -hz, 10.5), (hz, -hz, 10.5), (hz, hz, 10.5), (-hz, hz, 10.5)], [],
                        [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    haze = bpy.data.objects.new("LAB2_Haze", haze_me)
    hm = bpy.data.materials.new("MAT_lab2_haze")
    hm.use_nodes = True
    nt = hm.node_tree
    nt.nodes.clear()
    out, vol = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1)
    vol.inputs["Anisotropy"].default_value = 0.55
    nt.links.new(vol.outputs[0], out.inputs["Volume"])
    haze_me.materials.append(hm)
    haze.visible_shadow = False
    C_LIGHT.objects.link(haze)
    drive(vol.inputs["Density"], "default_value", "haze", 0.005)

    # ---- the kept prop models
    K = spec.KEPT
    for name, file, size in (("lab_bench", "lab_bench.glb", 2.2), ("skeleton_stand", "skeleton_stand.glb", 1.95)):
        a, r = K[name]
        q = spec.polar(a, r)
        prop(file, "LAB2_Prop_" + name, (q[0], q[1], spec.FLOOR), math.atan2(-q[1], -q[0]) + math.pi / 2, size, C_PROP)
    prop("instrument_table.glb", "LAB2_Prop_instrument_table", (K["instrument_table"][0], K["instrument_table"][1], spec.FLOOR), 2.6, 1.25, C_PROP)
    prop("sheeted_body.glb", "LAB2_Prop_Figure", (spec.TABLE["x"], spec.TABLE["y"], spec.TABLE["top"]), 0.0, 1.95, C_PROP)

    # ---- cameras: the four set views, then close views for judging detail
    for name, (loc, look, lens) in spec.CAMERAS.items():
        kit.camera("CAM_LAB2_" + name, loc, look, lens, C_CAM)
    CLOSE = {
        "WallClose": (spec.polar(40, 5.3, 1.6), spec.polar(47, 6.2, 1.9), 35), "WindowUp": (spec.polar(300, 3.6, 1.7), spec.polar(292.5, 6.4, 6.0), 24),
        "DoorIn": ((-3.6, 1.2, 1.6), (-6.2, 0.0, 1.6), 24), "StairFoot": (spec.polar(120, 3.6, 1.6), spec.polar(150, 5.6, 1.6), 24),
        "GalleryAlong": (spec.polar(300, 5.4, spec.GAL + 1.6), spec.polar(350, 5.3, spec.GAL + 1.0), 20), "DomeUp": ((1.5, -2.5, 6.9), (-0.5, 0.5, 12.4), 18),
        "Furnace": (spec.polar(70, 3.6, 1.3), spec.polar(90, 5.3, 0.8), 28), "Shelving": (spec.polar(262, 4.3, 1.5), spec.polar(270, 6.0, 1.5), 28),
        "Torch": (spec.polar(322, 5.0, 2.3), spec.polar(315, 6.1, 2.75), 35), "FloorRake": ((-4.6, -0.9, 0.35), (1.5, 0.8, 0.0), 24),
    }
    for name, (loc, look, lens) in CLOSE.items():
        kit.camera("CAM_LAB2_" + name, loc, look, lens, C_CAM)
    sc.camera = bpy.data.objects["CAM_LAB2_Door"]
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.volume_bounces, sc.cycles.max_bounces = 256, True, 1, 8
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    old = next((o for o in bpy.data.objects if "Furnace" in o.name and o.name.endswith("Skull")), None)
    if old and (HERE / "props" / "crypt_skull.glb").exists():                 # the sculpted skull takes the modelled one's place on the mantel
        import importlib.util
        sp = importlib.util.spec_from_file_location("crypt_bones", HERE / "cellar2" / "bones.py")
        crypt = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(crypt)
        bb = np.array([old.matrix_world @ v.co for v in old.data.vertices])
        f = spec.facing(spec.FURNACE["angle"])
        at = (*((bb.max(0) + bb.min(0))[:2] / 2), bb[:, 2].min() + 0.0005)
        crypt.lone_skull(old.users_collection[0], "LAB2_Furnace_MantelSkull", at, math.atan2(f[1], f[0]) + math.pi / 2 + 0.35)
        bpy.data.objects.remove(old, do_unlink=True)
        print("LAB2 mantel skull swapped at", np.round(at, 3))
    else:
        print("LAB2 mantel skull kept", bool(old))
    from setkit import glow
    glow.bloom(bpy.context.scene, 1.0, 0.75, 10.0, tint=(0.62, 0.78, 1.0))      # camera bloom: arcs, flame cores and lamps only
    bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "castle_lab2.blend"), compress=True)
    print("LAB2 DONE parts", wanted, "objects", len(bpy.data.objects))
