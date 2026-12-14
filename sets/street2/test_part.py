"""Builds one street2 part standing in the real street and renders its TEST_VIEWS, or the street alone.

On the rented box only, from the sets folder on this PC:  python box/boxtest.py street2 <part> 1280 720 64 [views=0,2] [preset=night]
Direct form:  blender -b --python street2/test_part.py -- <part|street> [width height samples] [views=0,2 | views=Dorset,Lamp] [preset=night|dusk] [bare]
A part is street2/<part>.py with:
    def build(col, spec) -> None       # its objects in `col`; never resets or saves the scene or touches render settings
    TEST_VIEWS = [((x, y, z), (look x, y, z), lens_mm), ...]
    TEST_ZONES = ("ground", "near")    # which zones of the street to build round it (whitechapel2.ZONES); "bare" builds only the ground
    LIGHTS = [(name, (x, y, z), watts, (r, g, b), radius), ...]   # optional, for flames; names starting "Lamp"
Part `street` renders spec.CAMERAS and spec.DETAILS by name. Both presets are the film's own light: judge at night AND at dusk.
"""
import importlib
import os
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import spec  # noqa: E402
import whitechapel2 as wc  # noqa: E402
from setkit import core  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
part, kw = argv[0], dict(a.split("=", 1) for a in argv[1:] if "=" in a)
nums = [int(a) for a in argv[1:] if a.isdigit()]
width, height, samples = nums[:3] + [960, 540, 48][len(nums[:3]):]
presets = kw.get("preset", "night,dusk" if part == "street" else "dusk").split(",")
views = kw["views"].split(",") if "views" in kw else None

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
wc.render_setup()
sc.cycles.device = "CPU"
if os.environ.get("TEST_GPU"):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    sc.cycles.device = "GPU"
sc.cycles.samples = samples
sc.render.use_persistent_data = True
sc.render.resolution_x, sc.render.resolution_y = width, height
sc.render.image_settings.file_format, sc.render.image_settings.quality = "JPEG", 90


def collection(name):
    c = bpy.data.collections.new(name)
    sc.collection.children.link(c)
    return c


mod = None if part == "street" else importlib.import_module(part)
t0 = time.time()
street = collection("WC2_Street")
zones = ("ground",) if "bare" in argv else kw["zones"].split(",") if "zones" in kw else getattr(mod, "TEST_ZONES", None)
lights = wc.build_street(street, spec, zones)
bpy.context.view_layer.update()
print(f"PART STATS street: objects {len(street.all_objects)}, evaluated tris {core.tri_count(street.all_objects):,}, build {time.time() - t0:.0f}s")
if mod:
    t0, col = time.time(), collection("WC2_" + part)
    mod.build(col, spec)
    lights += list(getattr(mod, "LIGHTS", []))
    bpy.context.view_layer.update()
    bad = [o.name for o in col.all_objects if not o.name.startswith(f"WC2_{part.capitalize()}_")]
    ok = (f"MAT_wc2_{part}_", "MAT_st_", "MAT_sk_", "MAT_h2_", "MAT_vic_")
    badm = sorted({s.material.name for o in col.all_objects for s in o.material_slots if s.material and not s.material.name.startswith(ok)})
    print(f"PART STATS {part}: objects {len(col.all_objects)}, evaluated tris {core.tri_count(col.all_objects):,}, build {time.time() - t0:.0f}s, "
          f"badly named objects {bad[:5]} ({len(bad)}), badly named materials {badm[:5]} ({len(badm)})")
    shots = {str(i): v for i, v in enumerate(mod.TEST_VIEWS)}
else:
    shots = {**spec.CAMERAS, **spec.DETAILS}
out = HERE / "tests"
out.mkdir(exist_ok=True)
cam = bpy.data.objects.new("T_Cam", bpy.data.cameras.new("T_Cam"))
cam.data.clip_start, cam.data.clip_end = 0.05, 500
sc.collection.objects.link(cam)
sc.camera = cam
for i, p in enumerate(presets):
    wc.light(spec, [] if i else lights, p)
    for n, (loc, look, lens) in shots.items():
        if views and n not in views:
            continue
        cam.location, cam.data.lens = loc, lens
        cam.rotation_euler = (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = str(out / f"{part}_{p}_{n}.jpg")
        t1 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"RENDERED {part}_{p}_{n} in {time.time() - t1:.0f}s")
