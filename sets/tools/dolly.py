"""Fly-through shots for the film sets: a camera gliding along a smooth path, looking at a moving point.

    blender -b <set>.blend --python dolly.py -- <shot> <abs out dir> [samples w h] [shard i/n] [frames] [every]
Writes <out>/f_####.jpg, skipping frames already there, so several processes (one per card) can share a shot.
`every` renders only each n-th frame: a quick look at the path.
"""
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
SHOT = argv.pop(0)
out = Path(argv[0]).resolve()
samples, width, height = (int(a) for a in (argv[1:4] + ["192", "1920", "1080"][len(argv[1:4]):]))
shard_i, shard_n = (int(x) for x in (argv[4] if len(argv) > 4 else "0/1").split("/"))
FRAMES = int(argv[5]) if len(argv) > 5 else 144
EVERY = int(argv[6]) if len(argv) > 6 else 1

sc = bpy.context.scene
sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "OPTIX"
sc.cycles.device = "GPU"
sc.cycles.samples = samples
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPENIMAGEDENOISE"
sc.cycles.denoising_use_gpu = True                  # a rented box allows far fewer processor cores than it shows
try:
    sc.render.compositor_device = "GPU"             # the lens glow
except (AttributeError, TypeError) as e:
    print("compositor stays on the processor:", e)
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = width, height, 100
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 93
sc.render.fps = 24
sc.render.use_persistent_data = True

cd = bpy.data.cameras.new("CAM_HALL2_Dolly")
cd.lens, cd.clip_start, cd.clip_end = 24, 0.05, 6000
cd.dof.use_dof, cd.dof.aperture_fstop = True, 2.8
cam = bpy.data.objects.new("CAM_HALL2_Dolly", cd)
aim = bpy.data.objects.new("HALL2_DollyAim", None)
for ob in (cam, aim):
    sc.collection.objects.link(ob)
cd.dof.focus_object = aim
con = cam.constraints.new("TRACK_TO")
con.target, con.track_axis, con.up_axis = aim, "TRACK_NEGATIVE_Z", "UP_Y"
# shot: (lens, f-stop, camera path, what it looks at); or lens, f-stop and camera names to glide between
SHOTS = {
    "hall": (24, 2.8, [(8.6, 2.6, 1.9), (5.5, 2.7, 1.8), (2.8, 2.6, 1.65), (1.0, 2.9, 1.45)], [(-9.0, 0.5, 2.6), (-3.0, 3.5, 2.2), (0.0, 6.2, 1.7), (0.0, 6.4, 1.1)]),
    "lab": (22, 4.0, [(-4.9, -0.7, 1.7), (-4.1, -2.2, 1.65), (-2.9, -3.1, 1.55), (-1.6, -3.3, 1.6)], [(1.2, 0.0, 3.0), (0.8, 0.0, 2.3), (0.2, 0.3, 1.6), (0.0, 0.6, 1.3)]),
    "castle": (26, 16.0, [(-100.0, -44.0, 40.0), (-92.0, -20.0, 24.0), (-79.0, -6.5, 9.5), (-63.0, -1.4, 2.0)], [(2.0, 2.0, 20.0), (-4.0, 2.0, 17.0), (-20.0, 2.0, 11.0), (-34.0, 1.0, 6.0)]),
    "pub": (22, 3.5, [(-4.5, -4.2, 1.65), (-2.6, -3.1, 1.6), (-0.6, -2.0, 1.55), (1.8, -1.3, 1.52)], [(3.2, 0.6, 1.3), (5.0, 0.0, 1.5), (5.6, -0.6, 1.6), (6.0, -1.0, 1.75)]),
    "station": (20, 4.0, [(-0.2, -2.9, 1.65), (-1.4, -1.0, 1.6), (-2.6, 1.5, 1.55), (-2.7, 4.35, 1.5)], [(2.0, 0.8, 1.3), (1.5, 2.4, 1.4), (-2.6, 6.0, 1.4), (0.6, 5.5, 1.3)]),
    "crypt": (24, 2.8, [(45.0, 0.1, 2.0), (43.7, -2.1, 1.75), (41.4, -2.15, 1.45), (39.4, -2.15, 1.18)], [(38.0, 0.3, 0.9), (40.0, -1.0, 0.8), (38.9, -2.9, 0.75), (38.62, -3.04, 0.73)]),
    "street": (27, 5.6, [(28.4, 80.6, 1.70), (33.0, 80.9, 1.72), (38.5, 81.2, 1.78), (45.0, 81.2, 1.95)], [(70.0, 83.4, 6.6), (70.0, 83.4, 7.2), (70.0, 83.6, 8.2), (70.0, 84.0, 9.6)]),
    "court": (24, 4.0, [(35.6, 78.2, 1.62), (34.2, 82.0, 1.62), (33.85, 87.0, 1.60), (33.90, 93.2, 1.62)], [(33.9, 88.0, 1.9), (33.9, 94.0, 1.9), (34.1, 99.0, 1.9), (34.5, 100.5, 2.1)]),
    "millers": (20, 3.5, [(1.35, 1.60, 1.60), (0.95, 1.10, 1.56), (0.55, 0.55, 1.50), (0.20, 0.20, 1.42)], [(-1.45, -1.35, 0.9), (-0.9, -1.5, 0.9), (-1.3, -0.9, 0.85), (-1.85, 0.10, 0.75)]),
    "sector4": (None, 4.0, ["Hero_Interviewer", "049_Interviewer", "049_Close"], None),
}
lens, stop, PATH, AIMS = SHOTS[SHOT]
if AIMS is None:
    cams = [next(o for o in bpy.data.objects if o.type == "CAMERA" and o.name.endswith(n)) for n in PATH]
    bpy.context.view_layer.update()
    head = next((o for o in bpy.data.objects if o.name.lower().startswith(("scp049", "049"))), None)
    AIMS = [c.matrix_world @ Vector((0, 0, -d)) for c, d in zip(cams, (3.5, 1.6, 1.0))]
    PATH = [c.matrix_world.translation.copy() for c in cams]
    lens = cams[0].data.lens
cd.lens, cd.dof.aperture_fstop = lens, stop


def along(points, t):
    """Catmull-Rom through the points, t in 0..1, eased at both ends."""
    t = t * t * (3 - 2 * t)
    n = len(points) - 1
    s = min(t * n, n - 1e-6)
    i = int(s)
    u = s - i
    p = [Vector(points[max(0, min(n, k))]) for k in (i - 1, i, i + 1, i + 2)]
    return 0.5 * ((2 * p[1]) + (-p[0] + p[2]) * u + (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3]) * u * u + (-p[0] + 3 * p[1] - 3 * p[2] + p[3]) * u ** 3)


for f in range(1, FRAMES + 1):
    t = (f - 1) / (FRAMES - 1)
    cam.location = along(PATH, t)
    aim.location = along(AIMS, t)
    cam.keyframe_insert("location", frame=f)
    aim.keyframe_insert("location", frame=f)
sc.camera = cam
sc.frame_start, sc.frame_end = 1, FRAMES
out.mkdir(parents=True, exist_ok=True)
for f in range(1, FRAMES + 1):
    if f % shard_n != shard_i or (f - 1) % EVERY:
        continue
    target = out / f"f_{f:04d}.jpg"
    if target.exists():
        continue
    sc.frame_set(f)
    sc.render.filepath = str(target)
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"FRAME {f} in {time.time() - t0:.0f}s", flush=True)
print("DOLLY DONE")
