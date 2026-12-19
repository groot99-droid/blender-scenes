#!/usr/bin/env python3
"""Rewrite every scene's images[] in data/scenes.json from what is in img/<slug>/.

Run from anywhere:

    python site/tools/refresh_images.py            # rewrite data/scenes.json
    python site/tools/refresh_images.py --dry-run  # only print what would change

For each scene in scenes.json the script lists img/<slug>/ and stores the image
paths (relative to the site root, forward slashes), sorted by name. A file
named hero.jpg (or hero.jpeg / .png / .webp) is put first: it is the still used
on the scene card and at the top of the scene page.

Nothing else in scenes.json is touched. A scene with no folder or no images
keeps an empty list and is reported; a folder with no matching scene is
reported and left alone. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
DATA = SITE / "data" / "scenes.json"
IMG = SITE / "img"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def natural_key(name: str):
    """Sort 'cam2' before 'cam10', ignoring case."""
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]


def scan(slug: str) -> list[str]:
    folder = IMG / slug
    if not folder.is_dir():
        return []
    files = [p for p in folder.iterdir()
             if p.is_file() and p.suffix.lower() in EXTS and not p.name.startswith(("_", "."))]
    files.sort(key=lambda p: (p.stem.lower() != "hero", natural_key(p.name)))
    return [f"img/{slug}/{p.name}" for p in files]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="print the changes, write nothing")
    args = ap.parse_args()

    doc = json.loads(DATA.read_text(encoding="utf-8"))
    scenes = doc["scenes"]
    slugs = {s["slug"] for s in scenes}
    changed = 0

    for scene in scenes:
        slug = scene["slug"]
        new = scan(slug)
        old = scene.get("images", [])
        if not new:
            print(f"  {slug}: no images in img/{slug}/ (list left empty)")
        if new != old:
            changed += 1
            added = len(set(new) - set(old))
            removed = len(set(old) - set(new))
            print(f"  {slug}: {len(old)} -> {len(new)} images (+{added} -{removed})")
        scene["images"] = new

    if IMG.is_dir():
        for folder in sorted(p for p in IMG.iterdir() if p.is_dir()):
            if folder.name not in slugs:
                print(f"  note: img/{folder.name}/ has no scene in scenes.json")

    hero = doc.get("site", {}).get("hero", {}).get("image")
    if hero and not (SITE / hero).is_file():
        print(f"  note: site.hero.image points at a missing file: {hero}")

    if args.dry_run:
        print(f"dry run: {changed} scene(s) would change")
        return 0
    DATA.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {DATA} ({changed} scene(s) changed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
