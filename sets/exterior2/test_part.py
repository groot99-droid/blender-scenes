"""Builds one exterior2 part standing on the real castle and renders its TEST_VIEWS.

Run from the sets folder, on the rented box (never on the owner's PC):
    python box/boxtest.py exterior2 <part> 1280 720 48 [views=0,2] [preset=storm|dawn|moon] [fill] [noroom]
which uploads exterior2/<part>.py, runs this file there on a GPU and brings exterior2/tests/<part>_<n>.jpg back.
Prints PART STATS (objects, real triangles, build seconds, badly named objects and materials).

A part module is exterior2/<part>.py with:
    def build(col, spec) -> None      # makes its objects in collection `col`; must not reset or save the scene or touch render settings
    TEST_VIEWS = [((x, y, z), (look x, y, z), lens_mm), ...]   # at least: one wide, one medium, one close-up within 1 m
    TEST_ZONES = ("land", "gate")     # the zones of castle_exterior2.build_room built round the part (default: all)
    LIGHTS = [(name, (x, y, z), watts, (r, g, b), radius), ...]  # optional point lights of your flames; names starting "Lab" follow the laboratory
`fill` adds a soft neutral light that is NOT in the final set, so shapes can be judged. `noroom` leaves the castle out
(ground_z then needs "land": keep it in TEST_ZONES if you use it). `<part>` = room renders the spec cameras with no part.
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
import castle_exterior2 as room  # noqa: E402
from setkit import core  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
part = argv[0]
nums = [a for a in argv[1:] if a.isdigit()]
width, height, samples = (int(a) for a in (nums[:3] + ["640", "360", "24"][len(nums[:3]):]))
opt = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
only = [int(i) for i in opt["views"].split(",")] if "views" in opt else None

sc = room.new_scene()
if os.environ.get("TEST_GPU"):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    sc.cycles.device = "GPU"
else:
    sys.exit("render tests on the rented box only (box/boxtest.py)")
sc.cycles.samples = samples
sc.render.resolution_x, sc.render.resolution_y = width, height
sc.render.image_settings.file_format, sc.render.image_settings.quality = "JPEG", 90

mod = None if part == "room" else importlib.import_module(part)
lights, views = [], list(spec.CAMERAS.values())
rc = bpy.data.collections.new("EXT2_Room")
sc.collection.children.link(rc)
if "noroom" not in argv:
    lights += room.build_room(rc, spec, getattr(mod, "TEST_ZONES", None), (part,))
elif mod and "land" in getattr(mod, "TEST_ZONES", ()):
    room.build_room(rc, spec, ("land",))
if mod:
    col = bpy.data.collections.new("EXT2_" + part)
    sc.collection.children.link(col)
    t0 = time.time()
    mod.build(col, spec)
    lights += list(getattr(mod, "LIGHTS", []))
    views = mod.TEST_VIEWS
    bpy.context.view_layer.update()
    bad = [o.name for o in col.all_objects if not o.name.startswith(f"EXT2_{part.capitalize()}_")]
    badm = sorted({s.material.name for o in col.all_objects for s in o.material_slots if s.material and not s.material.name.startswith((f"MAT_ext2_{part}_", "MAT_sk_", "MAT_h2_"))})
    print(f"PART STATS {part}: objects {len(col.all_objects)}, real tris {core.tri_count(col.all_objects):,}, build {time.time() - t0:.1f}s, "
          f"badly named objects {bad[:5]} ({len(bad)}), badly named materials {badm[:5]} ({len(badm)})")
room.make_lighting(spec, lights)
room.set_preset(opt.get("preset", "storm"), spec)
if "fill" in argv:
    for i, (frm, e) in enumerate((((-0.6, -0.5, 0.7), 1.2), ((0.7, -0.3, 0.5), 0.5))):
        d = bpy.data.lights.new(f"T_Fill{i}", "SUN")
        d.energy, d.angle = e, math.radians(40)
        ob = bpy.data.objects.new(d.name, d)
        ob.rotation_euler = Vector(frm).to_track_quat("Z", "Y").to_euler()
        sc.collection.objects.link(ob)

out = HERE / "tests"
out.mkdir(exist_ok=True)
for n, (loc, look, lens) in enumerate(views):
    if only is not None and n not in only:
        continue
    cd = bpy.data.cameras.new(f"T_Cam_{n}")
    cd.lens, cd.clip_start, cd.clip_end = lens, 0.02, 6000
    cam = bpy.data.objects.new(cd.name, cd)
    cam.location, cam.rotation_euler = loc, (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.filepath = str(out / f"{part}_{n}.jpg")
    t1 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED {sc.render.filepath} in {time.time() - t1:.0f}s")
