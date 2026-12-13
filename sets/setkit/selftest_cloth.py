"""Builds one of every setkit.cloth thing on a plain plaster wall and floor and renders views of it.

Run from the sets folder, on the rented box:   blender -b --python setkit/selftest_cloth.py -- [width height samples] [views=0,2] [only=coat,wad]
Writes setkit/tests/selftest_cloth_<n>.jpg; prints the CLOTH lines (verts, seconds, stretch) and SELFTEST lines (triangles).
"""
import math
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
from setkit import cloth as cl, core  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
nums = [a for a in argv if a.isdigit()]
W, H, SPP = (int(a) for a in (nums[:3] + ["1280", "720", "48"][len(nums[:3]):]))
opt = lambda k: next((a.split("=", 1)[1].split(",") for a in argv if a.startswith(k + "=")), None)
views, only = opt("views"), opt("only")

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
if os.environ.get("TEST_GPU"):
    pf = bpy.context.preferences.addons["cycles"].preferences
    pf.compute_device_type = "OPTIX"
    pf.get_devices()
    for d in pf.devices:
        d.use = d.type == "OPTIX"
    sc.cycles.device = "GPU"
sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces = SPP, True, 6
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.image_settings.file_format, sc.render.image_settings.quality = "JPEG", 90
sc.view_settings.view_transform = "AgX"
w = bpy.data.worlds.new("W")
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.5, 0.6, 0.8, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.25
sc.world = w
col = sc.collection


def box(name, lo, hi, mat):
    lo, hi = np.array(lo, float), np.array(hi, float)
    V = [tuple(np.where([i & 1, i >> 1 & 1, i >> 2 & 1], hi, lo)) for i in range(8)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(V, [], [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)])
    me.materials.append(mat)
    ob = core.link(col, name, me)
    b = ob.modifiers.new("B", "BEVEL")
    b.width, b.segments = 0.006, 3
    return ob


plaster, wood, iron = cl.plain("MAT_t_plaster", (0.33, 0.31, 0.27), 0.9), cl.plain("MAT_t_wood", (0.12, 0.07, 0.04), 0.5), cl.plain("MAT_t_iron", (0.03, 0.03, 0.03), 0.4)
box("Wall", (-4, 0, 0), (4, 0.1, 2.6), plaster)
box("Floor", (-4, -4, -0.1), (4, 0.1, 0), wood)
for name, loc, e, size, c in (("Key", (-1.8, -2.4, 2.6), 75, 0.5, (1, 0.83, 0.62)), ("Rim", (2.6, -1.0, 2.3), 30, 0.7, (0.6, 0.75, 1.0))):
    d = bpy.data.lights.new(name, "AREA")
    d.energy, d.size, d.color = e, size, c
    o = bpy.data.objects.new(name, d)
    o.location = loc
    o.rotation_euler = (Vector((0, 0, 1.0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    col.objects.link(o)

black, brown, bone = cl.plain("MAT_t_thread", (0.02, 0.018, 0.016), 0.9), cl.plain("MAT_t_horn", (0.035, 0.022, 0.014), 0.3, 0.5), cl.plain("MAT_t_bone", (0.5, 0.44, 0.33), 0.4)
white = cl.plain("MAT_t_white", (0.5, 0.46, 0.38), 0.9)


def coat():
    m = cl.fabric("MAT_t_coat", "coat", (0.016, 0.016, 0.019), wear_to=(0.06, 0.055, 0.05), grime=0.5)
    n = (-3.0, -0.03, 1.95)
    p = cl.coat()
    d = cl.on_nail("t_coat", p, n, (0, -1), "coat", wall=(0, 0, 0)).finish(col, "T_Coat", m, inner="hem")
    d.buttons(col, "T_CoatButtons", [("frontM", (0.055, -y)) for y in (0.40, 0.54, 0.68)], brown, 0.014, black)
    d.stitches(col, "T_CoatSt", ["frontP.hem", "frontM.hem", "back.hem"], black)
    d.patch(col, "T_CoatFlaps", [("frontP", (0.10, 0.25, -0.66, -0.59)), ("frontM", (-0.25, -0.10, -0.66, -0.59))], m, 0.004, sag=0.004)


def jacket():
    m = cl.fabric("MAT_t_jacket", "serge", (0.10, 0.07, 0.05), grime=0.5)
    d = cl.on_nail("t_jacket", cl.jacket(), (-2.1, -0.03, 1.80), (0, -1), "serge", wall=(0, 0, 0)).finish(col, "T_Jacket", m)
    d.buttons(col, "T_JacketButtons", [("frontP", (-0.002, -y)) for y in np.arange(0.09, 0.47, 0.045)], brown, 0.0065, black)


def shirt():
    m = cl.fabric("MAT_t_shirt", "cotton", (0.42, 0.40, 0.35), stripes=[((0.12, 0.16, 0.28), 0.018, 0.18)], grime=0.4)
    d = cl.on_nail("t_shirt", cl.shirt(), (-1.25, -0.03, 1.85), (0, -1), "cotton", wall=(0, 0, 0), crumple=0.7).finish(col, "T_Shirt", m)
    d.stitches(col, "T_ShirtSt", ["frontP.hem", "frontM.hem"], white)


def cape():
    m = cl.fabric("MAT_t_cape", "velvet", (0.05, 0.012, 0.02), grime=0.3)
    cl.on_nail("t_cape", cl.cape(), (-0.45, -0.03, 1.80), (0, -1), "velvet", wall=(0, 0, 0)).finish(col, "T_Cape", m)


def rail():
    box("RailBar", (0.15, -0.14, 1.28), (0.95, -0.115, 1.305), wood)
    m = cl.fabric("MAT_t_towel", "linen", (0.50, 0.46, 0.38), checks=[((0.35, 0.05, 0.04), 0.8, 0.03, 0.37)])
    d = cl.over_edge("t_towel", cl.rect(0.42, 0.85, 0.011), (0.3, -0.128, 1.305), (0.8, -0.128, 1.305), "linen", [cl.collider("RailBar"), cl.slab((0, 0, 0), (0, -1, 0))], shift=0.08, gather=0.8).finish(col, "T_Towel", m)
    d.stitches(col, "T_TowelSt", ["cloth.bottom", "cloth.top"], white)


def heap():
    box("Seat", (1.25, -0.75, 0.42), (1.70, -0.30, 0.455), wood)
    hard = [cl.collider("Seat"), cl.slab((1.5, -0.5, 0), (0, 0, 1))]
    below = lambda *d: [cl.relief(hard + [x.as_collider() for x in d], (0.95, -1.05), (2.0, -0.02))]
    m = cl.fabric("MAT_t_pet", "cotton", (0.36, 0.33, 0.28), stripes=[((0.10, 0.11, 0.17), 0.034, 0.3)])
    a = cl.heap("t_heap", cl.skirt(length=0.8, top=0.5, hem=0.72), (1.48, -0.52, 0.455), "cotton", below(), yaw=0.5).finish(col, "T_Heap", m)
    m2 = cl.fabric("MAT_t_shawl", "knitted", (0.16, 0.04, 0.03))
    d = cl.heap("t_shawl", cl.rect(0.8, 0.8, 0.013), (1.44, -0.60, 0.50), "knitted", below(a), catch=0.08, hold=("cloth", (0.15, 0.1), 0.04), yaw=1.0).finish(col, "T_Shawl", m2, clear=[a.surface()])
    d.fray(col, "T_Fringe", ["cloth.bottom", "cloth.top", "cloth.left", "cloth.right"], m2, 0.05, 0.011, 0.0005, knots=True, floor=0.001)


def wad():
    hole = [(-0.08, -0.07), (0.0, -0.085), (0.075, -0.06), (0.085, 0.02), (0.05, 0.08), (-0.02, 0.07), (-0.085, 0.03)]
    c = np.array([2.3, -0.5, 1.4])
    n, k = [], 64
    ring = cl._resample(np.array(hole + hole[:1]), k)[:-1]
    th = np.arctan2(ring[:, 1], ring[:, 0])
    out = np.stack([0.2 * np.sign(np.cos(th)) * np.minimum(1, abs(np.cos(th)) * 1.5), 0.2 * np.sign(np.sin(th)) * np.minimum(1, abs(np.sin(th)) * 1.5)], 1)
    V = [(c[0] + u, c[1] + y, c[2] + z) for y in (-0.0015, 0.0015) for r in (ring, out) for u, z in r]
    F = []
    for i in range(k):
        j = (i + 1) % k
        F += [(i, j, k + j, k + i), (2 * k + i, 3 * k + i, 3 * k + j, 2 * k + j), (i, 2 * k + i, 2 * k + j, j)]
    me = bpy.data.meshes.new("Pane")
    me.from_pydata(V, [], F)
    me.materials.append(cl.plain("MAT_t_glass", (0.2, 0.25, 0.24), 0.1, 0.5))
    core.link(col, "Pane", me)
    m = cl.fabric("MAT_t_rag", "sacking", (0.16, 0.12, 0.08), damp=0.5)
    d = cl.wad("t_wad", hole, c, (1, 0, 0), (0, -1, 0), "sacking", colliders=[cl.collider("Pane", push=False)]).finish(col, "T_Wad", m)
    d.fray(col, "T_WadFray", ["rag.bottom", "rag.left"], m)


def pile():
    box("Chest", (1.95, -0.42, 0.0), (2.55, -0.06, 0.42), wood)
    m = cl.fabric("MAT_t_pile", "serge", (0.045, 0.05, 0.06), checks=[((0.13, 0.04, 0.03), 0.09, 0.1)], stripes=[((0.13, 0.04, 0.03), 0.09, 0.1)])
    cl.folded_pile("t_pile", 0.27, 1.1, 3, (2.10, -0.24, 0.422), 0.1, "serge", [cl.collider("Chest")]).finish(col, "T_Pile", m, hem=0.0)
    t = cl.fabric("MAT_t_pillow", "linen", (0.36, 0.33, 0.26))
    cl.stuffed("t_pillow", 0.30, 0.24, (2.39, -0.24, 0.47), 0.1, "linen", [cl.collider("Chest")], dent=(2.39, -0.24, 0.05, 0.03), h=0.010).finish(col, "T_Pillow", t, thick=0.0016, hem=0.0)


def line():
    m = cl.fabric("MAT_t_line", "cotton", (0.45, 0.43, 0.38))
    r = cl.pegged_line("t_line", (2.7, -0.4, 1.95), (3.9, -0.4, 1.95), [(cl.stocking(), 0.2, [("near", (-0.03, -0.01), 0.012), ("near", (0.03, -0.01), 0.012)]),
                                                                  (cl.rect(0.5, 0.6), 0.65, [("cloth", (-0.23, 0.29), 0.015), ("cloth", (0.23, 0.29), 0.015)])], "cotton")
    for k, (d, pegs) in enumerate(r):
        d.finish(col, f"T_Line{k}", m)


ITEMS = dict(coat=coat, jacket=jacket, shirt=shirt, cape=cape, rail=rail, heap=heap, wad=wad, pile=pile, line=line)
CAMS = [((-2.6, -1.9, 1.5), (-2.55, 0, 1.35), 30), ((-0.85, -1.9, 1.5), (-0.85, 0, 1.4), 30), ((1.0, -1.9, 1.35), (1.0, -0.2, 0.85), 28), ((3.3, -1.9, 1.6), (3.3, -0.4, 1.55), 32),
        ((-3.0, -1.7, 1.5), (-3.0, 0, 1.4), 32), ((-2.1, -1.3, 1.5), (-2.1, 0, 1.45), 32), ((1.5, -1.65, 1.05), (1.5, -0.5, 0.35), 32), ((2.3, -1.0, 1.45), (2.3, -0.5, 1.4), 45),
        ((-1.25, -1.5, 1.5), (-1.25, 0, 1.4), 32), ((-0.45, -1.0, 1.6), (-0.45, 0, 1.5), 35), ((0.55, -0.9, 1.25), (0.55, -0.1, 1.1), 35), ((2.25, -1.15, 0.95), (2.25, -0.24, 0.45), 35)]
for k, f in ITEMS.items():
    if only and k not in only:
        continue
    b4, t0 = core.names(col), time.time()
    try:
        f()
    except Exception:
        import traceback
        traceback.print_exc()
    bpy.context.view_layer.update()
    print(f"SELFTEST {k:8s} {core.tri_count(core.new_objects(col, b4)):9,d} tris {time.time() - t0:6.1f}s", flush=True)
(HERE / "tests").mkdir(exist_ok=True)
for i, (p, q, lens) in enumerate(CAMS):
    if views and str(i) not in views:
        continue
    cd = bpy.data.cameras.new("C")
    cd.lens, cd.clip_start = lens, 0.02
    o = bpy.data.objects.new("C", cd)
    o.location, o.rotation_euler = p, (Vector(q) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
    col.objects.link(o)
    sc.camera, sc.render.filepath = o, str(HERE / "tests" / f"selftest_cloth_{i}.jpg")
    bpy.ops.render.render(write_still=True)
print("SELFTEST DONE")
