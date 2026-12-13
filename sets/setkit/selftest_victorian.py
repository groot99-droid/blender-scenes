"""Builds one of every setkit.victorian item in one room and renders views of it.

Run from the sets folder:   blender -b --python setkit/selftest_victorian.py -- [width height samples] [views=0,2]
Writes setkit/tests/selftest_victorian_<n>.jpg; prints one SELFTEST line per item and SELFTEST DONE.
"""
import math
import os
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
from setkit import core, victorian as vic  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
nums = [a for a in argv if a.isdigit()]
width, height, samples = (int(a) for a in (nums[:3] + ["960", "540", "32"][len(nums[:3]):]))
views = next((a.split("=", 1)[1] for a in argv if a.startswith("views=")), None)
only = [int(i) for i in views.split(",")] if views else None

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
if os.environ.get("TEST_GPU"):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    sc.cycles.device = "GPU"
else:
    sc.render.threads_mode, sc.render.threads = "FIXED", 4
sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces = samples, True, 6
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = width, height, 100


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


world = bpy.data.worlds.new("W")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.1, 0.14, 0.22, 1)
sc.world = world
sc.view_settings.view_transform = "AgX"
sc.render.image_settings.file_format, sc.render.image_settings.quality = "JPEG", 90
col, LIGHTS, total = sc.collection, [], 0


def item(fn, name, *a, **kw):
    """Builds one thing, prints its cost, keeps its lights."""
    global total
    t0 = time.time()
    r = fn(col, "ST_" + name, *a, **kw)
    objs, li = r if isinstance(r, tuple) else (r, [])
    LIGHTS.extend(li)
    bpy.context.view_layer.update()
    n = core.tri_count(objs)
    total += n
    print(f"SELFTEST {fn.__name__:14s} {name:12s} {len(objs):3d} objects {n:9,d} tris {time.time() - t0:5.1f}s")
    return objs


X0, X1, Y0, Y1, H = -3.0, 3.0, -2.5, 2.5, 3.0
WIN, WIN2, DOOR = vic.Opening(1.0, 1.95, 0.9, 2.2), vic.Opening(3.6, 4.4, 1.0, 2.3), vic.Opening(0.6, 1.45, 0.0, 2.35)
room = vic.Room([(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)], {0: [DOOR], 2: [WIN, WIN2], 3: [vic.fire_opening(2.5, 0.75)]})       # 0 S, 1 E, 2 N, 3 W
soot = [vic.flame_at(room, 1, 2.6, 2.1), (0.0, 0.0, 2.0)]
item(vic.board_floor, "Floor", X0, Y0, X1, Y1, hearth=("W", 0.0, 0.98, 0.55), width=0.16, paths=[([(-2, -2), (1, 1)], 0.5, 1.0)])
item(vic.plaster_wall, "Plaster", room, 0, H, rising=0.5, damp=[(2, 0.4, 2.6, 0.7)], lost=[(1, 4.3, 1.9, 0.35), (3, 1.0, 1.2, 0.4)], flames=soot, reveal=0.3)
item(vic.ceiling, "Ceiling", X0, Y0, X1, Y1, H, flames=soot, lost=[(2.2, 1.8, 0.4)], damp=[(-2.2, 1.8, 0.8)])
item(vic.papered_wall, "Paper", room, 0.15, 2.4, walls=(2, 3), damp=[(2, 5.6, 0.6, 0.8)], torn=[(3, 1.0, 1.25, 0.5), (2, 2.8, 2.3, 0.4)])
item(vic.tile_dado, "Dado", room, 0.15, 7, walls=(1,), odd=[(1, 1.0, 1.3, 0.4, 0.8, (0.4, 0.34, 0.2))])
item(vic.moulding, "Skirt", room, "plain_skirting", paint=(0.1, 0.07, 0.045), walls=(0, 2, 3))
item(vic.moulding, "Cap", room, "dado_cap", 1.35, walls=(1,))
item(vic.moulding, "Rail", room, "picture_rail", 2.4, 0.8, paint="dark")
item(vic.moulding, "Cornice", room, "cornice", H - 0.17, flames=soot)
item(vic.matchboard, "Boards", room, 0, 2.6, 4.4, 0.0, 2.38, ledges=(0.4, 1.9))
item(vic.sash_window, "Sash", room, 2, WIN, broken={("L", 0, 0): "hole", ("L", 1, 1): "crack"})
item(vic.sash_window, "Sash2", room, 2, WIN2, rows=1, trim="moulded", frosted=True, bars=5, paint=(0.035, 0.02, 0.012), seed=2)
item(vic.panelled_door, "Door", room, 0, DOOR, paint=(0.05, 0.07, 0.05), swing=35, fanlight=True)
item(vic.gas_bracket, "Bracket", room, 1, 2.6, 2.1, shade="tulip")
item(vic.gas_pendant, "Pendant", 0.0, 0.0, H, 2.1, cone=(0.02, 0.12, 0.05))
item(vic.fireplace, "Fire", room, 3, 2.5, 0.75, dress=("irons", "scuttle", "mantel"))
item(vic.chair, "Windsor", (-1.2, -0.9), 0.4)
item(vic.chair, "Bentwood", (0.2, 1.4), 2.6, "bentwood", seed=2)
item(vic.table, "Table", (-0.4, 0.2), 1.0, 0.6, yaw=0.15)
item(vic.table, "Stand", (2.5, -1.8), 0.5, 0.5, 0.68, legs="square", drawer=False, wood_key="wood", seed=3)
item(vic.shelf, "Shelf", room, 2, 5.45, 1.5, 0.8, tiers=2)
item(vic.counter, "Counter", (1.2, 1.4, 0.0), (0, -1, 0), (-1, 0, 0), 2.4, 1.06, paint="mahogany")
item(vic.cupboard, "Cupboard", room, 3, 4.2, ajar=40)
item(vic.brickwork, "Brick", vic.Room([(3.0, 2.5), (3.0, 5.0)], {0: [vic.Opening(1.5, 2.1, 1.4, 2.0)]}, closed=False), 0, 0.0, 3.0, paint=(0.5, 0.48, 0.42), dado=(1.2, (0.05, 0.03, 0.018)), rising=0.5, reveal=0.2)
item(vic.brickwork, "Outside", room, 2, 0.0, 3.2, outside=0.3)
item(vic.framed_print, "Print", room, 3, 2.5, 1.6, 0.5, 0.38, "victorian/print_cottage.png", rail_z=2.4)
item(vic.notice_board, "Board", room, 1, 4.0, 1.95, 0.9, 0.7)
item(vic.bill, "Bill", room, 1, 4.1, 1.95, 0.36, 0.5, "print/police_02_murder_100_reward.png", lift=0.012, peel=((0, 0, 0.06, 1.0),))
item(vic.clock, "Clock", room, 1, 1.4, 1.95)
item(vic.newspaper, "News", (-0.65, 0.2, 0.73), 0.4)
item(vic.ware, "Ware", [("gin", (-2.1 + 0.0, 2.4, 1.502)), ("jug", (-2.3, 2.4, 1.502)), ("jar", (-2.5, 2.4, 1.502)), ("cup", (-0.25, 0.1, 0.73)), ("basin", (2.5, -1.8, 0.68)), ("plates", (-2.2, 2.4, 1.802)),
                        ("bowl", (-2.5, 2.4, 1.802)), ("tin_mug", (-0.1, 0.35, 0.73)), ("pewter", (0.9, 0.5, 1.06)), ("bucket", (0.5, -1.9, 0.0)), ("kettle", (-2.6, -1.7, 1.15))])
item(vic.bottle_candle, "Candle", (-0.4, 0.3, 0.73))
print(f"SELFTEST DONE total {total:,} tris")

for (name, loc, watts, colour, radius) in LIGHTS:
    light("T_" + name, "POINT", loc, watts * 0.6, colour, radius)
light("T_Fill", "AREA", (0, 0, 2.8), 60, (0.85, 0.9, 1.0), 3.0)
light("T_Day", "AREA", (-0.5, 4.5, 2.5), 300, (0.6, 0.75, 1.0), 2.0, (math.radians(-80), 0, 0))

VIEWS = [((2.4, -2.1, 1.6), (-2.4, 1.6, 1.1), 17), ((-2.6, 1.9, 1.6), (2.0, -1.4, 1.2), 17), ((-0.9, -0.3, 1.2), (-3.0, 0.0, 0.7), 24), ((0.9, 1.2, 1.6), (1.5, 2.5, 1.5), 22),
         ((-1.4, 0.9, 1.5), (-2.9, -1.4, 1.2), 26), ((-0.1, -0.5, 1.15), (-0.4, 0.25, 0.8), 35), ((1.6, 0.3, 1.6), (3.0, 1.4, 1.7), 24), ((-1.2, -0.3, 1.5), (-3.0, -1.8, 0.8), 24), ((1.6, 4.9, 1.6), (3.0, 3.6, 1.4), 22), ((-0.3, 4.6, 1.6), (-0.9, 2.8, 1.5), 22)]
out = HERE / "tests"
out.mkdir(exist_ok=True)
for n, (loc, look, lens) in enumerate(VIEWS):
    if only is not None and n not in only:
        continue
    cd = bpy.data.cameras.new(f"T_Cam_{n}")
    cd.lens, cd.clip_start, cd.clip_end = lens, 0.02, 200
    cam = bpy.data.objects.new(f"T_Cam_{n}", cd)
    cam.location = loc
    cam.rotation_euler = (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.filepath = str(out / f"selftest_victorian_{n}.jpg")
    t1 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED {sc.render.filepath} in {time.time() - t1:.0f}s")
