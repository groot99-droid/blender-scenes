"""Builds one of every setkit item in an empty scene and renders views of it, to prove the library works on its own.

Run from the sets folder:   blender -b --python setkit/selftest.py -- [width height samples] [views=0,2]
(TEST_GPU=1 renders on the GPU, as the part harnesses do.) Writes setkit/tests/selftest_<n>.jpg, prints one
SELFTEST line per item (objects, evaluated triangles, seconds) and SELFTEST DONE with the total.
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
from setkit import core, fire, floor, glass, mats, metal, scatter, stone, timber  # noqa: E402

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
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 90
sc.view_settings.view_transform = "AgX"
world = bpy.data.worlds.new("TestWorld")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.03, 0.045, 0.08, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.5
sc.world = world
col = bpy.data.collections.new("SELFTEST")
sc.collection.children.link(col)
LIGHTS, TOTAL = [], [0]


def item(label, fn):
    t0 = time.time()
    r = fn()
    objs = r.objects if hasattr(r, "objects") else r
    if isinstance(objs, tuple):
        objs, lights = objs
        LIGHTS.extend(lights)
    bpy.context.view_layer.update()
    n = core.tri_count(objs)
    TOTAL[0] += n
    bad = [o.name for o in objs if not o.name.startswith("ST_")]
    print(f"SELFTEST {label}: {len(objs)} objects, {n:,} tris, {time.time() - t0:.1f}s" + (f", badly named {bad[:4]}" if bad else ""))
    return r


N, S, E, W = (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0)
torch_at = ((5.0, 4.0, 2.3), S)
fire_at = (4.2, 1.6, 0.0)
st = stone.stains(flames=[metal.flame_at(*torch_at), (fire_at[0], fire_at[1], 0.3)], soot_high=(2.0, 5.0, 0.4))

# ---- floor: a room 12 x 8 with a round apse at its west end, and a vaulted bay to the east
apse = stone.cylinder((-6.0, 0.0), 4.0)
outline = [(6, -4), (6, 4), (-6, 4)] + [(-6 + 4 * math.cos(math.radians(a)), 4 * math.sin(math.radians(a))) for a in range(100, 261, 10)] + [(-6, -4)]
paths = [([(2.5, 3.8), (2.0, 1.2), (-1.5, 1.0), (-7.5, 0.0)], 0.6, 0.9), ([(2.0, 1.2), (5.9, 0.0), (9.8, 0.0)], 0.6, 0.8)]
fl = item("floor.flagstones", lambda: floor.flagstones(col, "ST_Floor", outline, seed=3, paths=paths))
item("floor.flagstones (bay)", lambda: floor.flagstones(col, "ST_BayFloor", core.rect(6, -2.5, 10, 2.5), seed=4, paths=paths[1:], across=True))
item("scatter.straw", lambda: scatter.straw(col, "ST_Straw", fl, density=90, seed=2))
item("scatter.lumps", lambda: scatter.lumps(col, "ST_Grit", fl, density=30, seed=2))

# ---- stone
back = stone.plane((-6, 4, 0), E, S)                         # the north wall: u = x + 6
win = stone.opening(3.0, 1.0, 1.35, 3.4, 4.65)
door = stone.opening(8.5, 0.7, 0.0, 1.9, 2.8, ring=0.30, surround=True)
item("stone.wall (plane, window and door openings)", lambda: stone.wall(col, "ST_Back", back, 0, 12, 0, 5, [win, door], seed=1, stain=st))
item("stone.door_surround", lambda: stone.door_surround(col, "ST_DoorSurround", (2.5, 4, 0), E, S, 0.7, 1.9, 2.8, seed=2, stain=st))
item("stone.wall (cylinder)", lambda: stone.wall(col, "ST_Apse", apse, apse.u_at(90), apse.u_at(270), 0, 4, seed=5, stain=st, bands=[2.2, 2.32]))
item("stone.moulded_course", lambda: stone.moulded_course(col, "ST_String", [(-6 + 3.99 * math.cos(math.radians(a)), 3.99 * math.sin(math.radians(a))) for a in range(90, 271, 3)], 2.2, seed=6, stain=st))
item("stone.vault", lambda: stone.vault(col, "ST_Vault", (6, 0, 0), E, 4.0, 2.5, 2.0, 1.6, seed=7, stain=st))
for k, (y, nrm) in enumerate(((2.5, S), (-2.5, N))):
    item(f"stone.wall (bay side {k})", lambda y=y, nrm=nrm, k=k: stone.wall(col, f"ST_BaySide{k}", stone.plane((6, y, 0), E, nrm), 0, 4, 0, 2.0, seed=8 + k, stain=st))
end_door = stone.opening(0.0, 0.6, 0.0, 1.4, 2.0, ring=0.3, surround=True)
item("stone.wall (under the vault)", lambda: stone.wall(col, "ST_BayEnd", stone.plane((10, 0, 0), N, W), -2.5, 2.5, 0, 3.6, [end_door], seed=10, stain=st, core_thick=0.5,
                                                         **stone.vault_shape(2.5, 2.0, 1.6)))
item("stone.arch (round, through the wall)", lambda: stone.arch(col, "ST_EndArch", (10.25, 0, 0), N, 0.6, 1.4, 0.6, 0.6, kind="round", seed=11, stain=st))
item("stone.arch (vault rib)", lambda: stone.arch(col, "ST_Rib", (6.2, 0, 0), N, 2.5, 2.0, 1.6, 0.4, ring=0.24, kind="round", inside=True, seed=12, stain=st))
item("stone.column", lambda: stone.column(col, "ST_Column", (-2.6, 2.6, 0), 0.22, 3.2, seed=13, stain=st))
item("stone.ashlar", lambda: stone.ashlar(col, "ST_Chest", (-2.0, -0.2, -3.4, -2.6, 0.0, 0.82), seed=14, stain=st, cap=0.12))
item("stone.steps", lambda: stone.steps(col, "ST_Steps", (4.3, -3.0, 0), E, 1.2, 4, seed=15, stain=st))
item("stone.blocks", lambda: stone.blocks(col, "ST_Kerb", [(3.6, 4.8, 1.05, 1.2, 0.0, 0.14), (3.6, 3.75, 1.2, 2.2, 0.0, 0.14), (4.65, 4.8, 1.2, 2.2, 0.0, 0.14)], seed=16, stain=st))

# ---- timber
item("timber.members", lambda: timber.members(col, "ST_Frame", [
    dict(p0=(-2.2, 0, 0), p1=(-2.2, 0, 3.5), b=0.2, d=0.2, up=E), dict(p0=(2.2, 0, 0), p1=(2.2, 0, 3.5), b=0.2, d=0.2, up=E),
    dict(p0=(-2.6, 0, 3.62), p1=(2.6, 0, 3.62), b=0.2, d=0.24, sag=0.02),
    dict(p0=(-2.2, 0, 2.7), p1=(-1.4, 0, 3.5), b=0.1, d=0.14), dict(p0=(2.2, 0, 2.7), p1=(1.4, 0, 3.5), b=0.1, d=0.14)],
    seed=1, pegs=[((-2.2, 0, 3.6), N, 0.1), ((2.2, 0, 3.6), N, 0.1)]))
item("timber.beam", lambda: timber.beam(col, "ST_Beam", (-5.5, -3.9, 0.12), (-2.5, -3.9, 0.12), 0.22, 0.22, seed=2))
item("timber.turned", lambda: timber.turned(col, "ST_Turned", (3.3, -1.4, 0), [(0.06, 0), (0.06, 0.05), (0.035, 0.09), (0.05, 0.3), (0.03, 0.5), (0.045, 0.62), (0.03, 0.7), (0.0, 0.7)], seed=3))
item("timber.joinery", lambda: timber.joinery(col, "ST_Rack", [((3.0, -2.2, 0), (3.0, -2.2, 1.0), 0.06, 0.06), ((3.8, -2.2, 0), (3.8, -2.2, 1.0), 0.06, 0.06),
                                                              ((2.95, -2.2, 0.9), (3.85, -2.2, 0.9), 0.04, 0.07), ((2.95, -2.2, 0.3), (3.85, -2.2, 0.3), 0.04, 0.07)], seed=4))
item("timber.plank_door", lambda: timber.plank_door(col, "ST_Door", (2.5, 4, 0), E, S, 0.7, 1.9, 2.8, seed=5, stain=st))
item("timber.shelving", lambda: timber.shelving(col, "ST_Shelves", (-0.2, 3.985, 0), W, 1.6, 2.0, seed=6))
item("timber.table (with benches)", lambda: timber.table(col, "ST_Table", (0, 0, -0.008), 2.6, 0.9, seed=7, benches=True))
item("timber.bench", lambda: timber.bench(col, "ST_Bench", (-4.2, 3.4, -0.008), 1.6, rot_z=0.1, seed=8))
item("timber.boards", lambda: timber.boards(col, "ST_Boards", (3.0, -2.6, 0), E, 0.8, 0.5, 0.33, 0.03, seed=9))

# ---- metal
item("metal.wall_torch", lambda: metal.wall_torch(col, "ST_Torch", torch_at[0], torch_at[1], seed=1))
item("metal.hanging_lamp", lambda: metal.hanging_lamp(col, "ST_Lamp", (0, 0, 3.5), 1.3, seed=2, watts=300))
item("metal.candle (on a stick)", lambda: metal.candle(col, "ST_Candle", (0.5, 0.1, 0.853), 0.14, 0.02, seed=3, stick=0.22))
item("metal.candle (bare)", lambda: metal.candle(col, "ST_CandleB", (-0.6, -0.15, 0.853), 0.06, 0.03, seed=4))
item("metal.chain", lambda: metal.chain(col, "ST_Chain", (-2.2, -0.11, 2.2), (-2.2, -0.11, 0.9), seed=5))
item("metal.chain (sagging)", lambda: metal.chain(col, "ST_ChainSag", (-2.2, 0.11, 2.6), (2.2, 0.11, 2.6), sag=0.5, seed=6))
item("metal.scroll", lambda: metal.scroll(col, "ST_Scroll", (-4.6, 3.99, 2.4), S, 0.35, 0.28, seed=7))
item("metal.bar (twisted)", lambda: metal.bar(col, "ST_Bar", [(3.0, -2.25, 0.9), (3.2, -2.3, 1.4), (3.25, -2.25, 1.9), (3.1, -2.25, 2.05)], (0.018, 0.018), twist=4, taper=0.4))
item("metal.bars (grille)", lambda: metal.bars(col, "ST_Grille", [((5.4, -1.5 + 0.12 * i, 0.02), (5.4, -1.5 + 0.12 * i, 1.6)) for i in range(9)] +
                                             [((5.4, -1.52, z), (5.4, -0.52, z), (0.03, 0.01)) for z in (0.2, 0.85, 1.5)]))

# ---- glass
item("glass.gothic_window", lambda: glass.gothic_window(col, "ST_Window", (-3.0, 4.0, 0), N, 0.75, 1.6, 3.4, 4.4, seed=1))
item("glass.leaded_panel", lambda: glass.leaded_panel(col, "ST_Panel", (-1.1, -3.0, 0.83), E, 0.7, 0.9, seed=2))

# ---- fire
item("fire.fire (logs, embers, flame)", lambda: fire.fire(col, "ST_Fire", fire_at, 0.7, seed=1))
item("fire.logs (stacked)", lambda: fire.logs(col, "ST_Stack", [((5.2, 2.6 + 0.17 * i, 0.08), (5.8, 2.62 + 0.17 * i, 0.08), 0.075, ("round", "half", "quarter")[i % 3]) for i in range(4)], seed=2))
print(f"SELFTEST DONE {len(col.all_objects)} objects, {TOTAL[0]:,} tris, {len(LIGHTS)} lights")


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


for (name, loc, watts, colour, radius) in LIGHTS:
    light("T_" + name, "POINT", loc, watts, colour, radius)
light("T_Moon", "SUN", (0, 20, 20), 4.0, (0.5, 0.66, 1.0), rot=(math.radians(-52), 0, math.radians(8)))     # from the north, through the window
light("T_Fill", "AREA", (1.0, -1.0, 6.5), 900, (0.75, 0.8, 1.0), 6.0)

VIEWS = [((5.6, -3.5, 1.75), (-3.0, 2.6, 1.5), 17), ((-3.2, -2.6, 1.7), (8.0, 1.2, 1.2), 18),
         ((3.4, 2.3, 1.65), (5.0, 4.0, 2.2), 28), ((1.6, -1.5, 1.45), (0.0, 0.2, 0.95), 35),
         ((-1.4, 1.9, 1.7), (-3.0, 4.0, 2.6), 24), ((2.4, 0.8, 1.0), (4.3, 1.7, 0.3), 35)]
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
    sc.render.filepath = str(out / f"selftest_{n}.jpg")
    t1 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED {sc.render.filepath} in {time.time() - t1:.0f}s")
