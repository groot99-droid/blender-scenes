"""Copies the 1080p catalogue stills from the render folder into the site and refreshes scenes.json.

    python site/tools/import_catalogue.py            (run from room-3d, or anywhere)

For each scene it replaces the stills in site/img/<slug>/ with those in blender/renders_box/catalogue/<folder>/.
A folder named <set>__<preset> is a weather or time-of-day version of <set>; its stills are prefixed with the preset.
Only scenes that have catalogue stills are touched. Contact sheets (names starting with "_") are skipped.
"""
import shutil
import subprocess
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
CAT = SITE.parent / "blender" / "renders_box" / "catalogue"
SLUGS = {"great_hall": "great-hall", "ten_bells": "ten-bells", "ten_bells2": "ten-bells", "castle_lab2": "castle-laboratory", "castle_cellar2": "castle-cellar",
         "millers_court2": "millers-court", "leman_street2": "leman-street", "whitechapel2": "whitechapel-1888", "whitechapel_1888": "whitechapel-1888",
         "frankenstein_castle": "castle-exterior", "castle_exterior2": "castle-exterior", "castle_lab": "castle-laboratory", "castle_cellar": "castle-cellar",
         "leman_street_station": "leman-street", "millers_court_13": "millers-court", "sector4_int04": "sector-4"}
FLOOR = {"great-hall": 10.0, "ten-bells": 10.0, "castle-laboratory": 12.0, "castle-cellar": 10.0, "millers-court": 10.0, "leman-street": 10.0, "whitechapel-1888": 8.0}          # a firelit interior is meant to be dark; only drop frames that show nothing
REBUILT = {"ten_bells": "ten_bells2", "castle_lab": "castle_lab2", "castle_cellar": "castle_cellar2", "millers_court_13": "millers_court2",
           "leman_street_station": "leman_street2", "whitechapel_1888": "whitechapel2", "frankenstein_castle": "castle_exterior2"}        # once the rebuilt set has stills, the old set's are left out
HERO = {"great-hall": "Door", "ten-bells": "PUB2_Bar", "castle-laboratory": "LAB2_Door", "castle-cellar": "CELLAR2_Crypt", "castle-exterior": "storm__Approach", "whitechapel-1888": "dusk__WC2_DorsetEast", "millers-court": "MILLERS2_Door", "leman-street": "LEMAN2_Entrance", "sector-4": "049_Interviewer"}          # preferred first image, matched on the file stem


def latest_round(name):
    rounds = sorted((q for q in CAT.glob(name + "_r*") if q.name.rsplit("_r", 1)[1].isdigit()), key=lambda p: int(p.name.rsplit("_r", 1)[1]))
    return rounds[-1] if rounds else None


def bright_enough(path, floor=20.0):
    """A still that is nearly black shows nothing; leave it out of the catalogue (and say so)."""
    try:
        from PIL import Image
    except ImportError:
        return True
    im = Image.open(path).convert("L").resize((96, 54))
    mean = sum(im.getdata()) / (96 * 54)
    if mean < floor:
        print(f"  skipped (too dark, mean {mean:.0f}/255): {path.parent.name}/{path.name}")
    return mean >= floor


found = {}
for folder in sorted(p for p in CAT.iterdir() if p.is_dir()):
    base, _, preset = folder.name.partition("__")
    if "_r" in base and base.rsplit("_r", 1)[1].isdigit():
        base = base.rsplit("_r", 1)[0]
        if folder != latest_round(base):
            continue
    elif "_r" in preset and preset.rsplit("_r", 1)[1].isdigit():              # a set with several looks: name__look_rN
        if folder != latest_round(folder.name.rsplit("_r", 1)[0]):
            continue
        preset = preset.rsplit("_r", 1)[0]
    elif not preset and latest_round(base):                                  # the same set rendered again as rounds
        continue
    if base in REBUILT and (latest_round(REBUILT[base]) or list(CAT.glob(REBUILT[base] + "__*_r*"))):
        continue
    if base in SLUGS:
        found.setdefault(SLUGS[base], []).append((preset, folder))

for slug, folders in found.items():
    stills = [(preset, f) for preset, folder in folders for f in sorted(folder.glob("*.jpg")) if not f.name.startswith("_") and bright_enough(f, FLOOR.get(slug, 20.0))]
    if not stills:
        continue
    dest = SITE / "img" / slug
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.glob("*.jpg"):
        old.unlink()
    for preset, f in stills:
        shutil.copy2(f, dest / ((preset + "__" if preset else "") + f.name))
    want = HERO.get(slug)
    pick = next((p for p in sorted(dest.glob("*.jpg")) if want and want in p.stem), None)
    if pick:
        shutil.copy2(pick, dest / "hero.jpg")
    print(f"{slug}: {len(stills)} stills")

subprocess.run([sys.executable, str(SITE / "tools" / "refresh_images.py")], check=True)
