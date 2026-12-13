"""Builds one hall2 part alone under a neutral firelight/moonlight rig and renders its TEST_VIEWS.

Run (never with --factory-startup; set BLENDER_USER_RESOURCES to the isolated profile first):
    blender -b --python hall2/test_part.py -- <part> [width height samples]
Writes hall2/tests/<part>_<n>.jpg and prints PART STATS. Default 640x360 at 24 samples (CPU, denoised): keep it light,
other builders share this machine.

A part module is hall2/<part>.py with:
    def build(col, spec) -> None      # makes its objects in collection `col`; must not reset or save the scene
    TEST_VIEWS = [((x, y, z), (look x, y, z), lens_mm), ...]   # at least: one wide, one medium, one close-up within 1 m
    LIGHTS = [(name, (x, y, z), watts, (r, g, b), radius), ...]  # optional: point lights your flames need; the assembler adds them too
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
sc.cycles.samples = samples
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 6
if not os.environ.get("TEST_GPU"):
    sc.render.threads_mode, sc.render.threads = "FIXED", 4     # eight builders share 14 cores
sc.render.resolution_x, sc.render.resolution_y = width, height
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 90
sc.view_settings.view_transform = "AgX"

world = bpy.data.worlds.new("TestWorld")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.03, 0.045, 0.08, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
sc.world = world


def light(name, kind, loc, energy, colour, size=0.3, rot=None):
    d = bpy.data.lights.new(name, kind)
    d.energy, d.color = energy, colour
    if kind == "POINT":
        d.shadow_soft_size = size
    ob = bpy.data.objects.new(name, d)
    ob.location = loc
    if rot:
        ob.rotation_euler = rot
    sc.collection.objects.link(ob)


light("T_Fire", "POINT", (0, 4.6, 1.0), float(os.environ.get("T_FIRE_W", "1500")), (1.0, 0.45, 0.14), 0.5)   # the real assembly places it here
for i, x in enumerate(spec.CHANDELIERS["xs"]):
    light(f"T_Chand_{i}", "POINT", (x, 0, spec.CHANDELIERS["z"] - 0.4), 320, (1.0, 0.62, 0.3), 0.6)
light("T_Moon", "SUN", (0, -20, 20), 1.2, (0.55, 0.7, 1.0), rot=(0.95, 0, 0))      # low moon from the south, through the south windows

col = bpy.data.collections.new("HALL2_" + part)
sc.collection.children.link(col)
t0 = time.time()
mod = importlib.import_module(part)
mod.build(col, spec)
for (name, loc, watts, colour, radius) in getattr(mod, "LIGHTS", []):
    light("T_" + name, "POINT", loc, watts, colour, radius)
bpy.context.view_layer.update()

dg = bpy.context.evaluated_depsgraph_get()
tris = 0
for ob in col.all_objects:
    if ob.type == "MESH":
        me = ob.evaluated_get(dg).to_mesh()
        tris += sum(len(p.vertices) - 2 for p in me.polygons)
        ob.evaluated_get(dg).to_mesh_clear()
bad = [ob.name for ob in col.all_objects if not ob.name.startswith("HALL2_")]
print(f"PART STATS {part}: objects {len(col.all_objects)}, evaluated tris {tris:,}, build {time.time() - t0:.1f}s, badly named {bad[:5]}")

out = HERE / "tests"
out.mkdir(exist_ok=True)
for n, (loc, look, lens) in enumerate(mod.TEST_VIEWS):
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
