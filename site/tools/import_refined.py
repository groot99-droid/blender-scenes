#!/usr/bin/env python3
"""Add or update one refined scene on its project page (project.html?id=<project>).

    python site/tools/import_refined.py <project> <folder> [<folder> ...] [--scene NAME] [--name "Title"] [--refine FILE]

<project> is esc, lot or wdi. Each folder may be:
  * a queue result: <scene>/stills_r1/*.jpg or <scene>/stills_final/*.jpg with <scene>/refine.json
    (a parent holding many such scene folders imports every one of them, unless --scene picks one);
  * a test folder: <scene>__<camera>[__after|__before|__passN_after|__rebuild_after].jpg, a before/ folder,
    <scene>__refine.json and comparison sheets (<scene>..pairs.jpg, <scene>__before_after.jpg).
For each camera the newest "after" picture is kept, and the earliest-pass "before" if there is one; a camera with both
becomes a before/after pair. The newest comparison sheet is kept, unless it is older than the newest stills (then it shows an earlier pass). Debug frames (dbg_) and files whose camera part has no
"Cam" in it are skipped. Images are copied, resized for the web, into site/img/projects/<project>/<scene>/ (the
originals are only read). The scene's Poly Haven list comes from refine.json ("polyhaven"); names and authors missing
there are filled from room-3d/refine/props.json. Running again replaces the scene. Standard library + Pillow.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from PIL import Image

SITE = Path(__file__).resolve().parent.parent
DATA = SITE / "data" / "projects.json"
PROPS = SITE.parent / "refine" / "props.json"
STILL_W, SHEET_W = 1600, 2400

PROJECTS = {
    "esc": {"name": "esc-ZINE99", "story": "Escape-room stories",
            "blurb": "Rooms and campsites from the esc-ZINE99 stories, being refined from their game builds to film quality: real props in place of stand-in blocks, and new cameras that show each room as a player meets it."},
    "lot": {"name": "Look Over There", "story": "A city, a hotel, a mall",
            "blurb": "Scenes from Look Over There, refined from their game builds: surface wear, grime and grit, rounded edges, and the street furniture and fittings a real place collects."},
    "wdi": {"name": "Who-Did-It", "story": "HollowMere village and its caves",
            "blurb": "The village of HollowMere, its tavern, woods and caves, refined from the game's sections: hand-laid plaster and stone, dry-stone dykes, setts and puddles, and Poly Haven surfaces where they fit."},
}
IMG_EXT = {".jpg", ".jpeg", ".png"}
SHEET_RX = re.compile(r"(pairs|before_after|contact_sheet)", re.I)
PASS_RX = re.compile(r"pass(\d+)", re.I)


def web(src: Path, dst: Path, maxw: int) -> None:
    im = Image.open(src).convert("RGB")
    if im.width > maxw:
        im = im.resize((maxw, round(im.height * maxw / im.width)), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, "JPEG", quality=82, optimize=True, progressive=True)


def nice(s: str) -> str:
    s = re.sub(r"[_-]+", " ", s).strip()
    return s[:1].upper() + s[1:]


def cam_label(cam: str) -> str:
    c = re.sub(r"^(RF_Cam_|WDI_Cam_|CAM_)", "", cam)
    c = c.replace("_", " ")
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", c).strip()


def scene_dirs(folder: Path) -> list[tuple[str, Path]]:
    """Queue layout: folders holding refine.json or stills_* folders. Returns (scene, folder)."""
    out = []
    for d in [folder, *sorted(p for p in folder.rglob("*") if p.is_dir())]:
        if (d / "refine.json").is_file() or any(q.is_dir() and q.name.startswith("stills_") for q in d.iterdir()):
            if not d.name.startswith("stills_"):
                out.append((d.name, d))
    return out


def classify(f: Path, scene: str, root: Path):
    """-> (kind, camera, rank) or None. kind: sheet | before | after."""
    name = f.stem
    rel_parts = [p.lower() for p in f.relative_to(root).parts[:-1]]
    if "dbg_" in name.lower():
        return None
    if SHEET_RX.search(name):
        return ("sheet", name, f.stat().st_mtime) if name.lower().startswith(scene.lower()) else None
    if name.startswith(scene + "__"):
        rest = name[len(scene) + 2:]
    elif any(p.startswith("stills_") for p in rel_parts) or rel_parts == [] and root.name == scene:
        rest = name
    else:
        return None
    cam, _, suffix = rest.partition("__")
    if "cam" not in cam.lower():
        return None
    suffix = suffix.lower()
    m = PASS_RX.search(suffix)
    pas = int(m.group(1)) if m else 0
    before = "before" in suffix or any("before" in p for p in rel_parts)
    if before:
        return ("before", cam, (pas, -f.stat().st_mtime))          # lowest pass, then newest
    stage = 0
    for p in rel_parts:
        m2 = re.match(r"stills_r(\d+)$", p)
        if m2:
            stage = int(m2.group(1))
        elif p == "stills_final":
            stage = 10_000
    return ("after", cam, (stage, f.stat().st_mtime))             # final round, then newest


def polyhaven_credits(refine: dict | None, catalogue: dict) -> list | None:
    if not refine or "polyhaven" not in refine:
        return None
    out = []
    for a in refine.get("polyhaven") or []:
        pid = a.get("id")
        if not pid:
            continue
        c = catalogue.get(pid, {})
        title = a.get("title") or c.get("title") or nice(pid)
        authors = a.get("authors") or c.get("authors")
        kind = (a.get("type") or c.get("type") or "").split(" ")[0]
        out.append({"id": pid, "title": title, "authors": authors, "type": kind, "link": f"https://polyhaven.com/a/{pid}"})
    return out


def changed_lines(refine: dict | None) -> list[str]:
    if not refine:
        return []
    out = []
    for c in (refine.get("refine") or {}).get("changed") or []:
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, dict):
            if c.get("what"):
                out.append(c["what"])
            elif c.get("why"):
                out.append(c["why"])
    seen, uniq = set(), []
    for line in out:                                               # "prop tent-20 -> model tent" x5 -> once
        key = re.sub(r"[-_ ]?\d+\b", "", line)
        if key not in seen:
            seen.add(key)
            uniq.append(line)
    return uniq[:12]


def import_scene(project: str, scene: str, folders: list[Path], refine_file: Path | None, name: str | None, catalogue: dict) -> dict:
    picks: dict[tuple[str, str], tuple] = {}
    sheets = []
    refines = []
    for root in folders:
        files = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
        base = root.parent if root.is_file() else root
        for f in files:
            if f.name in ("refine.json", scene + "__refine.json"):
                refines.append(f)
                continue
            if f.suffix.lower() not in IMG_EXT:
                continue
            c = classify(f, scene, base)
            if not c:
                continue
            kind, cam, rank = c
            if kind == "sheet":
                sheets.append((rank, f))
                continue
            key = (kind, cam)
            if key not in picks or (rank > picks[key][0] if kind == "after" else rank < picks[key][0]):
                picks[key] = (rank, f)
    if refine_file:
        refines = [refine_file]
    refine = None
    if refines:
        newest = max(refines, key=lambda p: p.stat().st_mtime)
        refine = json.loads(newest.read_text(encoding="utf-8"))

    dest = SITE / "img" / "projects" / project / scene
    if dest.exists():
        shutil.rmtree(dest)
    rel = lambda p: p.relative_to(SITE).as_posix()

    entry_sheets = []
    newest_after = max((r[1] for (k, _), (r, _f) in picks.items() if k == "after"), default=0)
    if sheets and max(sheets, key=lambda t: t[0])[0] < newest_after - 300:
        print(f"  {scene}: the comparison sheet is older than the newest stills; left out")
        sheets = []
    if sheets:
        f = max(sheets, key=lambda t: t[0])[1]
        out = dest / ("sheet__" + f.stem + ".jpg")
        web(f, out, SHEET_W)
        entry_sheets.append({"src": rel(out), "title": "Before and after, side by side"})

    overview = []
    for root in folders:
        for fn, title in (("overview_overhead.jpg", "Overhead"), ("overview_map.jpg", "Map")):
            f = root / "overview" / fn
            if root.is_dir() and f.is_file():
                out = dest / ("overview__" + fn)
                web(f, out, 1280)
                overview.append({"src": rel(out), "title": title})
    cams = sorted({cam for (_, cam) in picks}, key=lambda c: (not re.search(r"wide", c, re.I), c.lower()))
    pairs, stills = [], []
    for cam in cams:
        after = picks.get(("after", cam))
        before = picks.get(("before", cam))
        if after and before:
            b, a = dest / f"pair__{cam}__before.jpg", dest / f"pair__{cam}__after.jpg"
            web(before[1], b, STILL_W)
            web(after[1], a, STILL_W)
            pairs.append({"camera": cam_label(cam), "before": rel(b), "after": rel(a)})
        elif after:
            o = dest / f"still__{cam}.jpg"
            web(after[1], o, STILL_W)
            stills.append({"camera": cam_label(cam), "src": rel(o)})
        elif before:
            print(f"  {scene}: {cam} has a before but no after; left out")

    family = (refine or {}).get("family")
    return {
        "slug": re.sub(r"[^a-z0-9]+", "-", scene.lower()).strip("-"),
        "scene": scene,
        "name": name or nice(scene),
        "family": nice(family) if family else None,
        "sheets": entry_sheets,
        "overview": overview,
        "pairs": pairs,
        "stills": stills,
        "changed": changed_lines(refine),
        "polyhaven": polyhaven_credits(refine, catalogue),
        "sources": sorted({str(f) for f in folders}),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("project", choices=sorted(PROJECTS))
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--scene", help="the scene's file prefix / folder name (default: every scene found)")
    ap.add_argument("--name", help="title shown on the page (default: from the scene name)")
    ap.add_argument("--refine", type=Path, help="refine.json to read when it is not in the folders")
    args = ap.parse_args()

    folders = [f.resolve() for f in args.folders]
    for f in folders:
        if not f.exists():
            print(f"no such folder: {f}")
            return 1

    catalogue = {}
    if PROPS.is_file():
        catalogue = {a["id"]: a for a in json.loads(PROPS.read_text(encoding="utf-8")).get("polyhaven", [])}

    # which scenes: --scene, else queue folders, else the prefixes of the test files
    jobs: dict[str, list[Path]] = {}
    if args.scene:
        jobs[args.scene] = folders
    else:
        for f in folders:
            found = scene_dirs(f) if f.is_dir() else []
            if found:
                for scene, d in found:
                    jobs.setdefault(scene, []).append(d)
            else:
                names = {p.name.split("__")[0] for p in (f.rglob("*") if f.is_dir() else [f]) if "__" in p.name}
                for n in sorted(names):
                    jobs.setdefault(n, []).append(f)
    if not jobs:
        print("no scenes found")
        return 1

    doc = json.loads(DATA.read_text(encoding="utf-8")) if DATA.is_file() else {"projects": []}
    proj = next((p for p in doc["projects"] if p["slug"] == args.project), None)
    if proj is None:
        proj = {"slug": args.project, **PROJECTS[args.project], "scenes": []}
        doc["projects"].append(proj)
        doc["projects"].sort(key=lambda p: list(PROJECTS).index(p["slug"]) if p["slug"] in PROJECTS else 99)

    for scene, fs in jobs.items():
        entry = import_scene(args.project, scene, fs, args.refine, args.name if args.scene else None, catalogue)
        n = len(entry["pairs"]) * 2 + len(entry["stills"]) + len(entry["sheets"]) + len(entry["overview"])
        if not n:
            print(f"  {scene}: no pictures found; left as it was")
            continue
        old = next((i for i, s in enumerate(proj["scenes"]) if s["slug"] == entry["slug"]), None)
        if old is None:
            proj["scenes"].append(entry)
        else:
            if not args.name and proj["scenes"][old].get("name"):
                entry["name"] = proj["scenes"][old]["name"]          # keep a title given earlier
            proj["scenes"][old] = entry
        ph = entry["polyhaven"]
        print(f"  {args.project}/{entry['slug']}: {len(entry['pairs'])} pairs, {len(entry['stills'])} stills, {len(entry['sheets'])} sheet(s), "
              f"Poly Haven: {'not known' if ph is None else len(ph)}")

    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {DATA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
