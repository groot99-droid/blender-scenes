"""Renders cameras of an opened .blend to JPEG stills. Resumable: a still that already exists is skipped.

Run:  blender -b whitechapel2_night.blend --python street2/render_views.py -- <out dir> <cameras|all|set|close> [samples w h] [CPU|OPTIX|CUDA] [gpu index]
"cameras" is a comma list of names without the CAM_WC2_ prefix; "set" = the set views; "close" = the detail views.
With a gpu index only that card is used, so one Blender per card can run side by side on a multi-GPU box.
Writes <out dir>/<camera>.jpg and <out dir>/<camera>.done (the .done file is written after the image, so a killed job
never leaves a half-written still marked as finished).
"""
import sys
import time
from pathlib import Path

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
out = Path(argv[0]).resolve()          # Blender resolves a relative render path against the drive root, not the cwd
which = argv[1]
samples, width, height = (int(a) for a in (argv[2:5] + ["64", "960", "540"][len(argv[2:5]):]))
device = argv[5] if len(argv) > 5 else "CPU"
gpu = int(argv[6]) if len(argv) > 6 else None

sc = bpy.context.scene
SET = ("DorsetEast", "Dorset", "Commercial", "MillersCourt", "HighStreet", "Aerial")
names = [o.name[len("CAM_WC2_"):] for o in bpy.data.objects if o.type == "CAMERA" and o.name.startswith("CAM_WC2_")]
if which == "set":
    names = [n for n in names if n in SET]
elif which == "close":
    names = [n for n in names if n not in SET]
elif which != "all":
    names = [n for n in which.split(",") if n in names]

sc.cycles.samples = samples
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = width, height, 100
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 92
if device != "CPU":
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = device
    prefs.get_devices()
    cards = [d for d in prefs.devices if d.type == device]
    for d in prefs.devices:
        d.use = False
    for i, d in enumerate(cards):
        d.use = gpu is None or i == gpu
    sc.cycles.device = "GPU"
    print("RENDER DEVICES", [(d.name, d.use) for d in cards])
else:
    sc.cycles.device = "CPU"

out.mkdir(parents=True, exist_ok=True)
for n in names:
    done = out / f"{n}.done"
    if done.exists():
        print("SKIP", n)
        continue
    sc.camera = bpy.data.objects["CAM_WC2_" + n]
    sc.render.filepath = str(out / f"{n}.jpg")
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    done.write_text(f"{time.time() - t0:.0f}s {samples}spp {width}x{height}\n")
    print(f"RENDERED {n} in {time.time() - t0:.0f}s")
