"""Assembles the rebuilt great hall (hall2) from its part files and saves sets/castle_hall2.blend.

Run:  blender -b --python castle_hall2.py [-- part,part,...]      (default: every part file present in hall2/)
Parts are built by hall2/<part>.py (see hall2/spec.py for measurements, look and ownership). This file adds only what
no part owns: the existing prop models, the lights, haze, moonlight, cameras and render defaults.
Controls (empty HALL_CONTROLS): fire 0..1, candles 0..1, moon 0..1, haze 0..1.
"""
import importlib
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "hall2"), str(HERE)]
import kit  # noqa: E402
import spec  # noqa: E402

PARTS = ("masonry", "windows", "roof", "hearth", "floor", "joinery", "metalwork", "cloth", "furnishings")
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
wanted = argv[0].split(",") if argv else [p for p in PARTS if (HERE / "hall2" / f"{p}.py").exists()]

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
X0, X1, Y0, Y1, W = spec.X0, spec.X1, spec.Y0, spec.Y1, spec.W

controls = bpy.data.objects.new("HALL_CONTROLS", None)
controls.location = (0, 0, -1)
sc.collection.objects.link(controls)
for prop_name in ("fire", "candles", "moon", "haze"):
    controls[prop_name] = 1.0
    controls.id_properties_ui(prop_name).update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0)


def drive(id_data, path, control, value):
    d = id_data.driver_add(path).driver
    d.type = "SCRIPTED"
    v = d.variables.new()
    v.name, v.targets[0].id, v.targets[0].data_path = "c", controls, f'["{control}"]'
    d.expression = f"c * {value}"


C_LIGHT, C_PROP, C_CAM = (kit.collection(n) for n in ("HALL2_Lights", "HALL2_Props", "HALL2_Cameras"))
lights = []
for part in wanted:                                                     # ---- the parts
    col = kit.collection("HALL2_" + part)
    t0 = time.time()
    mod = importlib.import_module(part)
    mod.build(col, spec)
    lights += [(part, *l) for l in getattr(mod, "LIGHTS", [])]
    print(f"PART {part}: {len(col.all_objects)} objects in {time.time() - t0:.0f}s")

for part, name, loc, watts, colour, radius in lights:                   # ---- the light the flames cast
    d = bpy.data.lights.new("HALL2_L_" + name, "POINT")
    d.color, d.shadow_soft_size = colour, radius
    ob = bpy.data.objects.new("HALL2_L_" + name, d)
    ob.location = loc
    C_LIGHT.objects.link(ob)
    drive(d, "energy", "fire" if part == "hearth" else "candles", watts)

moon = bpy.data.lights.new("HALL2_Moon", "SUN")                         # cold night through the south windows
moon.color, moon.angle = (0.55, 0.7, 1.0), math.radians(1.2)
moon_ob = bpy.data.objects.new("HALL2_Moon", moon)
moon_ob.rotation_euler = (math.radians(58), 0, math.radians(18))        # from the south, 32 degrees up, a little west of south
C_LIGHT.objects.link(moon_ob)
drive(moon, "energy", "moon", 4.0)
fill = bpy.data.lights.new("HALL2_NorthSky", "SUN")                    # faint sky on the north side, so the north glass is not dead black
fill.color, fill.angle = (0.45, 0.6, 1.0), math.radians(30)
fill_ob = bpy.data.objects.new("HALL2_NorthSky", fill)
fill_ob.rotation_euler = (math.radians(62), 0, math.radians(180))
C_LIGHT.objects.link(fill_ob)
drive(fill, "energy", "moon", 0.7)

world = bpy.data.worlds.new("HALL2_Night")
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value, bg.inputs[1].default_value = (0.02, 0.035, 0.07, 1), 0.35
sc.world = world

haze_me = bpy.data.meshes.new("HALL2_Haze")                             # thin smoke haze: shafts from the windows, depth down the hall
x0, x1, y0, y1, z0, z1 = X0 + 0.05, X1 - 0.05, Y0 + 0.05, Y1 - 0.05, 0.02, spec.RIDGE - 0.1
haze_me.from_pydata([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], [],
                    [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
haze = bpy.data.objects.new("HALL2_Haze", haze_me)
hm = bpy.data.materials.new("MAT_h2_haze")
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
drive(vol.inputs["Density"], "default_value", "haze", 0.004)

def pv(name):                                                           # the regenerated model when there is one
    return name + "_v2.glb" if (HERE / "props" / (name + "_v2.glb")).exists() else name + ".glb"


key = bpy.data.lights.new("HALL2_FireKey", "POINT")                     # what the great fire throws into the room
key.color, key.shadow_soft_size = (1.0, 0.42, 0.13), 0.6
key_ob = bpy.data.objects.new("HALL2_FireKey", key)
key_ob.location = (0.0, spec.HEARTH["y_front"] + 0.35, 1.0)
C_LIGHT.objects.link(key_ob)
drive(key, "energy", "fire", 2400)
FLOOR = -0.008                                                          # flagstone tops lie a few millimetres below zero
# ---- existing prop models that no part owns --------------------------------------------------------------------------
for k, (x, side) in enumerate(((-2.33, -1), (2.33, -1), (7.0, -1), (-7.0, 1), (7.0, 1), (-11.6, 1))):
    kit.prop(pv("plate_armour"), f"HALL2_Prop_Armour_{k}", (x, side * (W / 2 - 0.62), FLOOR), 0.0 if side > 0 else math.pi, 2.05, C_PROP)
OLD = "furnishings" not in wanted                                       # the old generated props stand in until that part exists
for x, back in ((spec.TABLE["x1"] + 0.7, 1), (spec.TABLE["x0"] - 0.7, -1)) if OLD else ():
    kit.prop(pv("throne_chair"), f"HALL2_Prop_HighChair_{back}", (x + back * 0.1, 0.0, FLOOR), -1.5708 * back, 1.95, C_PROP)
for k, (x, y, z) in enumerate(((-3.9, Y1 - 1.9, FLOOR), (3.9, Y1 - 1.9, FLOOR), (X1 - 4.0, -5.4, 0.3 + FLOOR), (X1 - 4.0, 5.4, 0.3 + FLOOR))) if OLD else ():
    kit.prop(pv("floor_candelabra"), f"HALL2_Prop_Candelabra_{k}", (x, y, z), k * 0.7, 1.85, C_PROP)
    d = bpy.data.lights.new(f"HALL2_L_Candelabra_{k}", "POINT")
    d.color, d.shadow_soft_size = (1.0, 0.6, 0.25), 0.12
    ob = bpy.data.objects.new(d.name, d)
    ob.location = (x, y, z + 1.95)
    C_LIGHT.objects.link(ob)
    drive(d, "energy", "candles", 45)
for k, yy in enumerate((-5.9, 5.9)):
    kit.prop("shield_swords.glb", f"HALL2_Prop_Arms_{k}", (X1 - 0.14, yy, 2.5), -math.pi / 2, 1.5, C_PROP)
    kit.prop("stag_head.glb", f"HALL2_Prop_Stag_{k}", (X1 - 0.32, yy, 4.3), -math.pi / 2, 1.3, C_PROP)
for k, fx in enumerate((-4.2, 0.4, 4.6) if OLD else ()):
    kit.prop(pv("feast"), f"HALL2_Prop_Feast_{k}", (fx, 0.0, spec.TABLE["top"] + 0.003), 0.05 * k, 1.9, C_PROP)

# ---- cameras: the four set views, then close views for judging detail ------------------------------------------------
for name, (loc, look, lens) in spec.CAMERAS.items():
    kit.camera("CAM_HALL2_" + name, loc, look, lens, C_CAM)
CLOSE = {
    "WallClose": ((5.6, -5.6, 3.0), (4.67, -7.0, 3.4), 35), "WindowClose": ((-2.3, -5.4, 3.6), (-2.33, -7.3, 4.4), 28),
    "RoofUp": ((-3.0, 0.5, 1.7), (2.0, -1.0, 10.0), 20), "FireClose": ((-1.6, 3.4, 1.2), (0.2, 6.3, 0.9), 35),
    "FloorRake": ((-8.6, -3.4, 0.4), (2.0, 3.5, 0.0), 24), "TableClose": ((-6.3, -1.0, 1.25), (-4.6, 0.1, 0.9), 40),
    "Chandelier": ((-4.0, -2.4, 4.2), (-1.0, 0.0, 5.7), 35), "BannerClose": ((-5.6, -2.2, 4.4), (-4.67, -3.75, 4.1), 35), "Corbel": ((-4.0, -5.2, 4.6), (-4.67, -6.6, 4.5), 35),
    "ScreenUp": ((-6.0, 1.5, 1.6), (-9.9, -0.5, 3.6), 24), "Tapestry": ((7.0, 0.8, 2.2), (14.0, -0.5, 4.2), 28), "StairFoot": ((-3.6, -3.6, 1.6), (-8.0, -6.6, 2.2), 28), "DoorIn": ((-7.5, 0.0, 1.7), (-14.0, 0.0, 1.9), 24), "Armour": ((6.0, -4.6, 1.5), (7.0, -6.4, 1.25), 35),
}
for name, (loc, look, lens) in CLOSE.items():
    kit.camera("CAM_HALL2_" + name, loc, look, lens, C_CAM)
sc.camera = bpy.data.objects["CAM_HALL2_Door"]

sc.cycles.samples = 256
sc.cycles.use_denoising = True
sc.cycles.volume_bounces = 1
sc.cycles.max_bounces = 8
sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "castle_hall2.blend"), compress=True)
print("HALL2 DONE parts", wanted, "objects", len(bpy.data.objects))
