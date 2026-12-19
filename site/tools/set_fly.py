"""python site/tools/set_fly.py <slug> <fly.mp4> [title]

Fills a scene's waiting fly-through: copies the mp4 into site/video/ (under the name the placeholder asked for,
or <slug>.mp4), grabs a poster frame with ffmpeg if it is on the PATH, and turns the placeholder into a playable clip.
A scene with no waiting clip gets the fly-through added. The source mp4 is only read, never moved.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
p = SITE / "data" / "scenes.json"
slug, src = sys.argv[1], Path(sys.argv[2])
title = sys.argv[3] if len(sys.argv) > 3 else None
if not src.is_file():
    sys.exit(f"no such file: {src}")

d = json.loads(p.read_text(encoding="utf-8"))
s = next(x for x in d["scenes"] if x["slug"] == slug)
clips = s.setdefault("clips", [])
clip = next((c for c in clips if c.get("pending")), None)
if clip is None:
    clip = {"title": title or "Fly-through"}
    clips.append(clip)
rel = clip.get("pending") or f"video/{slug}.mp4"
dst = SITE / rel
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(src, dst)

poster = dst.with_suffix(".jpg")
ff = shutil.which("ffmpeg")
if ff:
    subprocess.run([ff, "-y", "-loglevel", "error", "-ss", "3", "-i", str(dst), "-frames:v", "1", "-vf", "scale=1920:-2", "-q:v", "3", str(poster)], check=False)
clip["src"] = rel
if poster.is_file():
    clip["poster"] = poster.relative_to(SITE).as_posix()
if title:
    clip["title"] = title
clip.pop("pending", None)
s["note"] = (s.get("note") or "").replace(" The fly-through is still rendering.", "").strip()
p.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(slug, "->", clip)
