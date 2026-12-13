"""Assembles the rebuilt Ten Bells (pub2) from its part files and saves sets/ten_bells2.blend.

Run:  blender -b --python ten_bells2.py [-- part,part,...]      (default: every part file present in pub2/)
Parts are built by pub2/<part>.py (see pub2/spec.py for measurements, look and ownership). This file adds only what
no part owns: the lights for each part's LIGHTS, the street light outside, haze, cameras and render defaults; and
plain stand-ins (a grey room box, two warm lights) for a shell or for gaslight that does not exist yet.
Controls (empty PUB2_CONTROLS): gas 0..1, fire 0..1, street 0..1, haze 0..1.
"""
import importlib
import math
import sys
import time
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "pub2"), str(HERE)]
import kit  # noqa: E402
import spec  # noqa: E402

PARTS = ("shell", "frontage", "bar", "furnishings")
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
wanted = argv[0].split(",") if argv else [p for p in PARTS if (HERE / "pub2" / f"{p}.py").exists()]

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
X0, X1, Y0, Y1, H = spec.X0, spec.X1, spec.Y0, spec.Y1, spec.H

controls = bpy.data.objects.new("PUB2_CONTROLS", None)
controls.location = (0, 0, -1)
sc.collection.objects.link(controls)
for prop_name in ("gas", "fire", "street", "haze"):
    controls[prop_name] = 1.0
    controls.id_properties_ui(prop_name).update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0)


def drive(id_data, path, control, value):
    d = id_data.driver_add(path).driver
    d.type = "SCRIPTED"
    v = d.variables.new()
    v.name, v.targets[0].id, v.targets[0].data_path = "c", controls, f'["{control}"]'
    d.expression = f"c * {value}"


C_LIGHT, C_CAM = (kit.collection(n) for n in ("PUB2_Lights", "PUB2_Cameras"))


def lamp(name, kind, loc, control, watts, colour, size=0.1, rot=None, size_y=None):
    d = bpy.data.lights.new(name, kind)
    d.color = colour
    if kind == "POINT":
        d.shadow_soft_size = size
    elif kind == "AREA":
        d.shape, d.size, d.size_y = "RECTANGLE", size, size_y or size
    ob = bpy.data.objects.new(name, d)
    ob.location = loc
    if rot:
        ob.rotation_euler = rot
    C_LIGHT.objects.link(ob)
    drive(d, "energy", control, watts)
    return ob


lights = []
for part in wanted:                                                     # ---- the parts
    col = kit.collection("PUB2_" + part)
    t0 = time.time()
    mod = importlib.import_module(part)
    mod.build(col, spec)
    lights += list(getattr(mod, "LIGHTS", []))
    print(f"PART {part}: {len(col.all_objects)} objects in {time.time() - t0:.0f}s")

GAS = (1.0, 0.72, 0.4)
for name, loc, watts, colour, radius in lights:                         # ---- the light the flames cast
    lamp("PUB2_L_" + name, "POINT", loc, "fire" if name.startswith("Fire") else "gas", watts, colour, radius)
if not any(not l[0].startswith("Fire") for l in lights):                # no gaslight part yet: two plain warm lights where the gasoliers hang
    for i, (x, y) in enumerate(spec.GASOLIERS):
        lamp(f"PUB2_L_StandIn_Gasolier_{i}", "POINT", (x, y, spec.GASOLIER["burner_z"] - 0.1), "gas", 260, GAS, 0.25)
    lamp("PUB2_L_StandIn_BackBar", "POINT", (X1 - 1.3, -2.0, 2.6), "gas", 90, GAS, 0.15)
if not any(l[0].startswith("Fire") for l in lights):                    # in front of the grate: inside it the light washes the fire out
    lamp("PUB2_L_StandIn_Fire", "POINT", (spec.HEARTH["cx"], spec.HEARTH["y_front"] - 0.55, 0.45), "fire", 160, (1.0, 0.4, 0.1), 0.2)

# ---- the street outside, a cold wet night: sky and wet-road glow through both street walls, and a gas street lamp on each street
COLD = (0.5, 0.66, 1.0)
lamp("PUB2_StreetGlow_W", "AREA", (X0 - 2.6, 0.0, 2.4), "street", 700, COLD, 10.0, (0, -math.pi / 2, 0), 3.0)      # faces east, at the west windows
lamp("PUB2_StreetGlow_S", "AREA", (-0.5, Y0 - 2.6, 2.4), "street", 700, COLD, 10.0, (math.pi / 2, 0, 0), 3.0)      # faces north, at the south windows and door
lamp("PUB2_StreetLamp_W", "POINT", (X0 - 2.2, 1.0, 3.2), "street", 350, (1.0, 0.66, 0.32), 0.15)                   # where the old set had them
lamp("PUB2_StreetLamp_S", "POINT", (-1.0, Y0 - 2.2, 3.2), "street", 350, (1.0, 0.66, 0.32), 0.15)

world = bpy.data.worlds.new("PUB2_Night")
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value, bg.inputs[1].default_value = (0.012, 0.02, 0.04, 1), 0.5
sc.world = world


def box(name, lo, hi, inward=False):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    me = bpy.data.meshes.new(name)
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me.from_pydata([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], [],
                   [f[::-1] for f in faces] if inward else faces)
    return bpy.data.objects.new(name, me)


haze = box("PUB2_Haze", (X0 + 0.05, Y0 + 0.05, 0.02), (X1 - 0.05, Y1 - 0.05, H - 0.05))    # tobacco smoke and fog let in at the door
hm = bpy.data.materials.new("MAT_p2_haze")
hm.use_nodes = True
nt = hm.node_tree
nt.nodes.clear()
out, vol = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeVolumePrincipled")
vol.inputs["Color"].default_value = (0.8, 0.76, 0.68, 1)
vol.inputs["Anisotropy"].default_value = 0.5
nt.links.new(vol.outputs[0], out.inputs["Volume"])
haze.data.materials.append(hm)
haze.visible_shadow = False
C_LIGHT.objects.link(haze)
drive(vol.inputs["Density"], "default_value", "haze", 0.004)

if "shell" not in wanted:                                               # a plain room so the other parts can be judged before the shell exists
    room = box("PUB2_StandIn_Room", (X0, Y0, 0.0), (X1, Y1, H), inward=True)
    rm = bpy.data.materials.new("MAT_p2_standin_room")
    rm.use_nodes = True
    rm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.16, 0.13, 0.09, 1)
    rm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.8
    room.data.materials.append(rm)
    kit.collection("PUB2_StandIn").objects.link(room)

# ---- cameras: the four set views, then close views of every part for judging detail ---------------------------------
# Re-aim the close views whenever a part moves something: a camera pointing at where a thing used to be proves nothing.
for name, (loc, look, lens) in spec.CAMERAS.items():
    if name == "Door":
        loc = (-4.5, -4.2, 1.65)                  # a step further in than the spec, so the coat stand stays out of the frame
    kit.camera("CAM_PUB2_" + name, loc, look, lens, C_CAM)
HX, HY = spec.HEARTH["cx"], spec.HEARTH["y_front"]
CLOSE = {
    # shell
    "FireClose": ((HX + 0.9, HY - 1.15, 0.95), (HX, HY, 0.55), 35), "MantelClose": ((HX - 0.7, HY - 0.8, 1.6), (HX + 0.1, HY, 1.4), 35),
    "DadoClose": ((4.9, 2.9, 1.35), (6.0, 3.3, 1.2), 35), "CeilingUp": ((-2.0, -1.5, 1.6), (-3.0, 1.5, H), 24),
    "CorniceClose": ((4.9, 4.4, 3.5), (6.0, 5.5, 4.05), 35), "FloorRake": ((-2.6, -4.4, 0.35), (0.5, -1.0, 0.0), 24),
    "ColumnFoot": ((-0.8, -2.3, 1.1), (-1.5, -1.6, 0.35), 35),
    # frontage
    "WindowClose": ((-5.1, -0.1, 1.7), (-6.1, -0.6, 2.0), 28), "WindowLetters": ((-4.4, 3.3, 1.8), (-6.1, 3.3, 2.0), 30),
    "DoorClose": ((-4.5, -4.5, 1.5), (-4.9, -5.6, 1.35), 28), "MirrorClose": ((-0.3, 4.6, 2.3), (0.3, 5.5, 2.6), 35),
    "Overmantel": ((-2.6, 3.9, 1.9), (-3.6, HY, 2.35), 30), "Gasolier": ((-2.2, 0.7, 2.25), (-3.0, 1.5, 2.9), 35),
    "Bracket": ((-1.5, 4.7, 2.05), (-1.0, 5.3, 2.32), 40), "SnobScreen": ((4.1, 2.4, 1.55), (4.3, 1.5, 1.5), 35),
    # bar
    "PumpClose": ((2.0, -2.2, 1.5), (2.96, -2.9, 1.35), 40), "BackBarClose": ((4.3, -2.0, 1.55), (5.9, -2.5, 1.8), 30),
    "CounterFront": ((1.7, -0.6, 0.75), (2.6, -1.4, 0.5), 35), "FootRail": ((1.9, 0.9, 0.5), (2.5, 1.7, 0.18), 35),
    "Stillage": ((3.3, 3.4, 1.25), (4.4, 5.0, 0.85), 28), "UnderCounter": ((4.7, -1.8, 1.35), (3.3, -2.5, 0.6), 24),
    "Till": ((4.6, -0.6, 1.5), (5.7, -0.9, 1.15), 35),
    # furnishings
    "TableClose": ((-3.15, -0.05, 1.15), (-3.9, -0.6, 0.76), 40), "ChairClose": ((1.35, -0.55, 0.95), (0.5, 0.2, 0.55), 35),
    "Piano": ((-1.35, -4.0, 1.35), (-0.4, -5.05, 1.0), 28), "Settle": ((0.95, 4.2, 1.15), (-0.2, 5.2, 0.9), 28),
    "CoatStand": ((-4.35, -4.25, 1.55), (-3.7, -5.05, 1.4), 35), "Bench": ((-4.9, 0.7, 0.95), (-5.8, -0.3, 0.5), 30),
    "Sawdust": ((-2.4, -2.6, 0.25), (-1.5, -1.6, 0.0), 35), "Prints": ((-1.5, 4.6, 2.2), (-1.95, 5.5, 2.55), 40),
}
for name, (loc, look, lens) in CLOSE.items():
    kit.camera("CAM_PUB2_" + name, loc, look, lens, C_CAM)
sc.camera = bpy.data.objects["CAM_PUB2_Door"]

sc.cycles.samples = 256
sc.cycles.use_denoising = True
sc.cycles.volume_bounces = 1
sc.cycles.max_bounces = 8
sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
from setkit import glow  # noqa: E402
glow.bloom(bpy.context.scene, 0.4, 0.65, 8.0)      # lens glow on flames and lamps only
bpy.ops.wm.save_as_mainfile(filepath=str(HERE / "ten_bells2.blend"), compress=True)
print("PUB2 DONE parts", wanted, "objects", len(bpy.data.objects))
