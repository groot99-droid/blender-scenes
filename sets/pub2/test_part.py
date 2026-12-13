"""Builds one pub2 part alone under a warm gaslight / cold street-light rig and renders its TEST_VIEWS.

Run from the sets folder (never with --factory-startup; set BLENDER_USER_RESOURCES to the isolated profile first):
    blender -b --python pub2/test_part.py -- <part> [width height samples] [views=0,3]
`views=` is an optional comma list of TEST_VIEWS indices, to render only those.
Writes pub2/tests/<part>_<n>.jpg and prints PART STATS. Default 640x360 at 24 samples (CPU, denoised, 4 render
threads): keep it light, three other builders share this machine.

A part module is pub2/<part>.py with:
    def build(col, spec) -> None      # makes its objects in collection `col`; must not reset or save the scene or touch render settings
    TEST_VIEWS = [((x, y, z), (look x, y, z), lens_mm), ...]   # at least: one wide, one medium, one close-up within 1 m
    LIGHTS = [(name, (x, y, z), watts, (r, g, b), radius), ...]  # optional: point lights your flames need; the assembler adds them too.
                                                                 # A name starting "Fire" follows the fire control, any other the gas control.
The rig: two warm points where the gasoliers hang and one in front of the grate (each left out when the part brings
its own gas or fire LIGHTS), cold area lights outside the west and south street walls, a dim world. Any part but
the shell also gets a plain grey stand-in floor just below z = 0 so that it does not float in the dark.
"""
import importlib
import math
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
import os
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
    sc.render.threads_mode, sc.render.threads = "FIXED", 4     # four builders share this PC
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = width, height, 100
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 90
sc.view_settings.view_transform = "AgX"

world = bpy.data.worlds.new("TestWorld")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.05, 0.045, 0.04, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.35
sc.world = world


def light(name, kind, loc, energy, colour, size=0.3, rot=None, size_y=None):
    d = bpy.data.lights.new(name, kind)
    d.energy, d.color = energy, colour
    if kind == "POINT":
        d.shadow_soft_size = size
    elif kind == "AREA":
        d.shape, d.size, d.size_y = "RECTANGLE", size, size_y or size
    ob = bpy.data.objects.new(name, d)
    ob.location = loc
    if rot:
        ob.rotation_euler = rot
    sc.collection.objects.link(ob)


col = bpy.data.collections.new("PUB2_" + part)
sc.collection.children.link(col)
t0 = time.time()
mod = importlib.import_module(part)
mod.build(col, spec)
own = getattr(mod, "LIGHTS", [])
for (name, loc, watts, colour, radius) in own:
    light("T_" + name, "POINT", loc, watts, colour, radius)

GAS = (1.0, 0.72, 0.4)
if not any(not l[0].startswith("Fire") for l in own):                    # the two gasoliers
    for i, (x, y) in enumerate(spec.GASOLIERS):
        light(f"T_Gasolier_{i}", "POINT", (x, y, spec.GASOLIER["burner_z"] - 0.1), 260, GAS, 0.25)
    light("T_BackBar", "POINT", (spec.X1 - 1.3, -2.0, 2.6), 90, GAS, 0.15)   # stands for the brackets on the east side
if not any(l[0].startswith("Fire") for l in own):                        # the coal fire, in front of the grate, not inside it
    light("T_Fire", "POINT", (spec.HEARTH["cx"], spec.HEARTH["y_front"] - 0.55, 0.45), 160, (1.0, 0.4, 0.1), 0.2)
# the wet street outside: cold, through the west and south windows (area lights face the walls)
light("T_StreetW", "AREA", (spec.X0 - 2.5, 0.0, 2.3), 500, (0.5, 0.66, 1.0), 9.0, (0, -math.pi / 2, 0), 2.6)
light("T_StreetS", "AREA", (-0.5, spec.Y0 - 2.5, 2.3), 500, (0.5, 0.66, 1.0), 9.0, (math.pi / 2, 0, 0), 2.6)

if part != "shell":                                                      # a stand-in floor so the part does not float in the dark
    me = bpy.data.meshes.new("T_Floor")
    z = -0.012
    me.from_pydata([(spec.X0, spec.Y0, z), (spec.X1, spec.Y0, z), (spec.X1, spec.Y1, z), (spec.X0, spec.Y1, z)], [], [(0, 1, 2, 3)])
    mat = bpy.data.materials.new("T_FloorMat")
    mat.diffuse_color = (0.09, 0.07, 0.055, 1)
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.09, 0.07, 0.055, 1)
    mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.8
    me.materials.append(mat)
    sc.collection.objects.link(bpy.data.objects.new("T_Floor", me))
bpy.context.view_layer.update()

dg = bpy.context.evaluated_depsgraph_get()
tris = 0
for ob in col.all_objects:
    if ob.type == "MESH":
        me = ob.evaluated_get(dg).to_mesh()
        tris += sum(len(p.vertices) - 2 for p in me.polygons)
        ob.evaluated_get(dg).to_mesh_clear()
inst = sum(1 for i in dg.object_instances if i.is_instance and i.parent and i.parent.original.name in col.all_objects)
prefix, mprefix = f"PUB2_{part.capitalize()}_", f"MAT_p2_{part}_"
bad = [ob.name for ob in col.all_objects if not ob.name.startswith(prefix)]
badm = sorted({s.material.name for ob in col.all_objects for s in ob.material_slots if s.material and not s.material.name.startswith(mprefix)})
print(f"PART STATS {part}: objects {len(col.all_objects)}, evaluated tris {tris:,} (+ {inst:,} render instances), "
      f"build {time.time() - t0:.1f}s, badly named objects {bad[:5]} ({len(bad)}), badly named materials {badm[:5]} ({len(badm)})")

out = HERE / "tests"                                       # absolute: Blender resolves a relative render path against the drive root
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
