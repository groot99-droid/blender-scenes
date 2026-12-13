"""Builds one lab2 part standing in the real room and renders its TEST_VIEWS.

Run from the sets folder, on the rented box (never on the owner's PC):
    python box/boxtest.py lab2 <part> 1280 720 48 [views=0,2]
which uploads lab2/<part>.py, runs this file there on a GPU and brings lab2/tests/<part>_<n>.jpg back. Direct form:
    blender -b --python lab2/test_part.py -- <part> [width height samples] [views=0,3] [noroom]
Prints PART STATS (objects, evaluated triangles, build seconds, badly named objects and materials).

A part module is lab2/<part>.py with:
    def build(col, spec) -> None      # makes its objects in collection `col`; must not reset or save the scene or touch render settings
    TEST_VIEWS = [((x, y, z), (look x, y, z), lens_mm), ...]   # at least: one wide, one medium, one close-up within 1 m
    LIGHTS = [(name, (x, y, z), watts, (r, g, b), radius), ...]  # optional: point lights your flames and arcs need; the assembler adds
                                                                 # them too. A name starting "Arc" follows the arcs control, "Fire" the fire control.
The room (castle_lab2.build_room: floor, wall, windows, door, dome, gallery, stair, torches, shelving frame, furnace) is
built first so the part is judged where it will stand; `noroom` leaves it out (faster, for checking shapes only) and
lays a plain grey floor instead. `<part>` = room builds the room alone and renders the spec cameras.
The rig: the room's own torch and furnace lights, the part's LIGHTS, a cold storm sun through the south-west windows,
and a weak neutral fill from above that is NOT in the final set (it is there so shapes can be judged in the tests).
"""
import importlib
import math
import os
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import spec  # noqa: E402
import castle_lab2 as room  # noqa: E402

PRE, MATPRE = "LAB2_", "MAT_lab2_"
argv = sys.argv[sys.argv.index("--") + 1:]
part = argv[0]
nums = [a for a in argv[1:] if a.isdigit()]
width, height, samples = (int(a) for a in (nums[:3] + ["640", "360", "24"][len(nums[:3]):]))
views = next((a.split("=", 1)[1] for a in argv[1:] if a.startswith("views=")), None)
only = [int(i) for i in views.split(",")] if views else None

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
if os.environ.get("TEST_GPU"):                              # on the rented box: render the test views on a GPU
    _prefs = bpy.context.preferences.addons["cycles"].preferences
    _prefs.compute_device_type = "OPTIX"
    _prefs.get_devices()
    for _d in _prefs.devices:
        _d.use = _d.type == "OPTIX"
    sc.cycles.device = "GPU"
else:
    sc.render.threads_mode, sc.render.threads = "FIXED", 4
sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces = samples, True, 6
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = width, height, 100
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 90
sc.view_settings.view_transform = "AgX"
try:                                                        # camera bloom: arcs, flame cores and lamps only (threshold is high)
    from setkit import glow
    glow.bloom(sc, strength=1.0, size=0.65, threshold=10.0)
except Exception as _e:
    import traceback
    traceback.print_exc()
    print("PART STATS glow FAILED:", _e)
world = bpy.data.worlds.new("TestWorld")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.02, 0.035, 0.08, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.7
sc.world = world


def light(name, kind, loc, energy, colour, size=0.3, rot=None):
    d = bpy.data.lights.new(name, kind)
    d.energy, d.color = energy, colour
    if kind == "POINT":
        d.shadow_soft_size = size
    elif kind == "AREA":
        d.size = size
    ob = bpy.data.objects.new(name, d)
    ob.location = loc
    if rot:
        ob.rotation_euler = rot
    sc.collection.objects.link(ob)


lights = []
if "noroom" not in argv or part == "room":
    rc = bpy.data.collections.new(PRE + "Room")
    sc.collection.children.link(rc)
    t0 = time.time()
    lights += room.build_room(rc, spec)
    print(f"ROOM built in {time.time() - t0:.0f}s")
else:
    me = bpy.data.meshes.new("T_Floor")
    r = spec.RAD
    me.from_pydata([(-r, -r, -0.012), (r, -r, -0.012), (r, r, -0.012), (-r, r, -0.012)], [], [(0, 1, 2, 3)])
    mat = bpy.data.materials.new("T_FloorMat")
    mat.diffuse_color = (0.08, 0.075, 0.07, 1)
    me.materials.append(mat)
    sc.collection.objects.link(bpy.data.objects.new("T_Floor", me))

if part == "room":
    col, mod = rc, None
    test_views = list(spec.CAMERAS.values()) + [(spec.polar(40, 5.2, 1.6), spec.polar(47, 6.2, 1.9), 35), (spec.polar(120, 3.6, 1.6), spec.polar(150, 5.6, 1.6), 24),
                                                 ((1.5, -2.5, 6.9), (-0.5, 0.5, 12.4), 18), (spec.polar(70, 3.6, 1.3), spec.polar(90, 5.3, 0.8), 28)]
else:
    col = bpy.data.collections.new(PRE + part)
    sc.collection.children.link(col)
    t0 = time.time()
    mod = importlib.import_module(part)
    mod.build(col, spec)
    lights += list(getattr(mod, "LIGHTS", []))
    if "noarcs" in argv:                                    # for the darkening check: the arc geometry hidden, its lights kept
        for _ob in col.all_objects:
            if "_Arc_" in _ob.name:
                _ob.hide_render = True
    test_views = mod.TEST_VIEWS
for (name, loc, watts, colour, radius) in lights:
    light("T_" + name, "POINT", loc, watts, colour, radius)
light("T_Storm", "SUN", (0, 0, 20), 6.0, (0.45, 0.62, 1.0), rot=(math.radians(55), 0, math.radians(-35)))
light("T_Fill", "AREA", (0, 0, 9.5), 2500, (0.8, 0.85, 1.0), 7.0)
bpy.context.view_layer.update()

dg = bpy.context.evaluated_depsgraph_get()
tris = 0
for ob in col.all_objects:
    if ob.type == "MESH":
        me = ob.evaluated_get(dg).to_mesh()
        tris += sum(len(p.vertices) - 2 for p in me.polygons)
        ob.evaluated_get(dg).to_mesh_clear()
if mod is not None:
    prefix = f"{PRE}{part.capitalize()}_"
    bad = [ob.name for ob in col.all_objects if not ob.name.startswith(prefix)]
    badm = sorted({s.material.name for ob in col.all_objects for s in ob.material_slots
                   if s.material and not s.material.name.startswith((MATPRE + part + "_", "MAT_sk_", "MAT_h2_"))})
    print(f"PART STATS {part}: objects {len(col.all_objects)}, evaluated tris {tris:,}, build {time.time() - t0:.1f}s, "
          f"badly named objects {bad[:5]} ({len(bad)}), badly named materials {badm[:5]} ({len(badm)})")
else:
    print(f"PART STATS room: objects {len(col.all_objects)}, evaluated tris {tris:,}")

out = HERE / "tests"                                       # absolute: Blender resolves a relative render path against the drive root
out.mkdir(exist_ok=True)
for n, (loc, look, lens) in enumerate(test_views):
    if only is not None and n not in only:
        continue
    cd = bpy.data.cameras.new(f"T_Cam_{n}")
    cd.lens, cd.clip_start, cd.clip_end = lens, 0.02, 200
    cam = bpy.data.objects.new(f"T_Cam_{n}", cd)
    cam.location = loc
    cam.rotation_euler = (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.filepath = str(out / f"{part}_{n}.jpg")
    t1 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED {sc.render.filepath} in {time.time() - t1:.0f}s")
