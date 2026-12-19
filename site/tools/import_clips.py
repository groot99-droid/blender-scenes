"""Copies the finished fly-throughs into site/video/, makes a poster for each, and lists them in scenes.json.

    python site/tools/import_clips.py
"""
import json, shutil, subprocess
from pathlib import Path
SITE = Path(__file__).resolve().parent.parent
SRC = SITE.parent / "blender" / "flythroughs"
CLIPS = {"castle": ("castle-exterior", "Out of the storm, down to the torchlit gate"), "hall" if (SRC / "hall.mp4").exists() else "great_hall_dolly_v2": ("great-hall", "Down the long table to the fire"),
         "lab": ("castle-laboratory", "Round the operating table"), "crypt": ("castle-cellar", "Past the tombs to the skull"), "pub": ("ten-bells", "In from the street door, up to the bar"),
         "station": ("leman-street", "From the charge desk to the cells"), "sector4": ("sector-4", "A slow push in on SCP-049"), "street": ("whitechapel-1888", "Up Dorset Street to the church"),
         "court": ("whitechapel-1888", "Under the arch, into the court"), "millers": ("millers-court", "In at the door, towards the fire")}
import imageio_ffmpeg
FF, OUT = imageio_ffmpeg.get_ffmpeg_exe(), SITE / "video"
OUT.mkdir(exist_ok=True)
p = SITE / "data" / "scenes.json"
data = json.loads(p.read_text(encoding="utf-8"))
scenes = data if isinstance(data, list) else data["scenes"]
for s in scenes:
    s["clips"] = []
for name, (slug, title) in CLIPS.items():
    f = SRC / f"{name}.mp4"
    if not f.exists():
        continue
    shutil.copy2(f, OUT / f.name)
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(f), "-frames:v", "1", "-q:v", "3", str(OUT / f"{name}.jpg")], check=True)
    next(s for s in scenes if s["slug"] == slug)["clips"].append({"title": title, "src": f"video/{name}.mp4", "poster": f"video/{name}.jpg"})
    print(slug, name)
p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
