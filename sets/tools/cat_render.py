"""Catalogue stills: renders the cameras of the opened .blend to JPEG. Resumable; shardable across GPUs.

    blender -b scene.blend --python cat_render.py -- <abs out dir> [samples w h] [shard i/n] [name filter]
Writes <out>/<camera>.jpg then <out>/<camera>.done. With shard i/n only cameras whose index % n == i are rendered,
so n processes (one per card, CUDA_VISIBLE_DEVICES set by the queue) share a scene.
"""
import sys
import time
from pathlib import Path

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
out = Path(argv[0]).resolve()
samples, width, height = (int(a) for a in (argv[1:4] + ["384", "1920", "1080"][len(argv[1:4]):]))
shard_i, shard_n = (int(x) for x in (argv[4] if len(argv) > 4 else "0/1").split("/"))
name_filter = argv[5] if len(argv) > 5 else ""

sc = bpy.context.scene
import os
if os.environ.get("PRESET"):                       # light the set with a conditions preset before rendering
    sys.path.insert(0, os.environ.get("SETS_DIR", "/workspace/job/sets"))
    import conditions
    conditions.preset(os.environ["PRESET"])
    print("PRESET", os.environ["PRESET"])
sc.render.engine = "CYCLES"
sc.cycles.denoising_use_gpu = True
try:
    sc.render.compositor_device = "GPU"
except (AttributeError, TypeError):
    pass
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = kind
        prefs.get_devices()
        cards = [d for d in prefs.devices if d.type == kind]
        if cards:
            for d in prefs.devices:
                d.use = d.type == kind
            sc.cycles.device = "GPU"
            print("DEVICE", kind, [d.name for d in cards])
            break
    except Exception as e:
        print("no", kind, e)
sc.cycles.samples = samples
sc.cycles.use_denoising = True
sc.cycles.use_adaptive_sampling = True
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = width, height, 100
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 94
sc.render.use_persistent_data = True

cams = sorted(o.name for o in bpy.data.objects if o.type == "CAMERA" and name_filter in o.name)
out.mkdir(parents=True, exist_ok=True)
for i, n in enumerate(cams):
    if i % shard_n != shard_i:
        continue
    short = n.replace("CAM_HALL2_", "").replace("CAM_", "")
    done = out / f"{short}.done"
    if done.exists():
        continue
    sc.camera = bpy.data.objects[n]
    sc.render.filepath = str(out / f"{short}.jpg")
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    done.write_text(f"{time.time() - t0:.0f}s {samples}spp {width}x{height}\n")
    print(f"RENDERED {short} in {time.time() - t0:.0f}s", flush=True)
print("CAT DONE", out)
