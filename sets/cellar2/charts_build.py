"""cellar2 charts: makes the four engraving plates (tex/charts/*.png + .json) from the box's passes.

    python charts_build.py <raw folder>      (raw = what charts_render.py wrote on the box, pulled to this PC)

Each plate is an RGBA PNG (iron ink, alpha = amount) with a json of the leader end points: for every word a pixel deep inside the bone it names,
found in the region-id pass, so the leader ends exactly on that bone.
"""
import json, shutil, sys
from pathlib import Path
import numpy as np
import cv2
import charts_engrave as ce

HERE = Path(__file__).resolve().parent
RAW = Path(sys.argv[1])
OUT = HERE / "tex" / "charts"
OUT.mkdir(parents=True, exist_ok=True)


def band(res, nm, f0, f1, frac=0.6):
    """the deepest pixel of region nm in the band f0..f1 of its height (from the top)."""
    i = res["info"][nm]
    dt = i["_dt"]
    ys, xs = np.where(dt > 0)
    y0, y1 = ys.min(), ys.max()
    lo, hi = y0 + f0 * (y1 - y0), y0 + f1 * (y1 - y0)
    m = (dt >= frac * dt[int(lo):int(hi) + 1].max()) & (np.arange(dt.shape[0])[:, None] >= lo) & (np.arange(dt.shape[0])[:, None] <= hi)
    yy, xx = np.where(m)
    k = np.argmin(np.abs(yy - (lo + hi) / 2) + 0.2 * np.abs(xx - xs.mean()))
    x0, y0c = i["_x0y0"]
    return float(xx[k] - x0), float(yy[k] - y0c)


def put(info, lab, side, xy):
    info.setdefault("anchors", {})[lab] = {"xy": [round(xy[0], 1), round(xy[1], 1)], "side": side}


def img_side(res, base, side, back):
    """the region of a paired bone that lies on the image's left or right"""
    cands = [n for n in res["info"] if n.startswith(base + "_")]
    cands.sort(key=lambda n: res["info"][n]["cx"])
    return cands[0] if side == "L" else cands[-1]


def finish(name, res):
    jp = OUT / f"{name}.json"
    info = json.load(open(jp))
    return info, jp


def do_skel(job, name, back):
    cfg = {"ground": True, "beta": 11, "period": 7.0, "gamma": 1.2}
    res = ce.engrave(RAW, job, name, OUT, cfg)
    info, jp = finish(name, res)
    R = lambda b, s: img_side(res, b, s, back)
    A = ce.anchor
    if not back:
        put(info, "CRANIVM", "L", A(res, "cranium", "centre"))
        put(info, "MANDIBVLA", "R", A(res, "mandible", "centre", 0.5))
        put(info, "CLAVICVLA", "L", band(res, R("clavicle", "L"), 0.2, 0.8, 0.5))
        put(info, "COSTAE", "R", A(res, R("ribs", "R"), "centre"))
        put(info, "HVMERVS", "L", band(res, R("humerus", "L"), 0.35, 0.65))
        put(info, "RADIVS", "L", band(res, R("radius", "L"), 0.2, 0.5, 0.5))
        put(info, "VLNA", "R", band(res, R("ulna", "R"), 0.2, 0.5, 0.5))
        put(info, "PELVIS", "R", A(res, R("pelvis", "R"), "right", 0.55))
        put(info, "FEMVR", "L", band(res, R("femur", "L"), 0.5, 0.75))
        put(info, "PATELLA", "R", A(res, R("patella", "R"), "centre"))
        put(info, "TIBIA", "L", band(res, R("tibia", "L"), 0.35, 0.6))
        put(info, "FIBVLA", "R", band(res, R("fibula", "R"), 0.35, 0.6, 0.5))
    else:
        put(info, "CRANIVM", "L", A(res, "cranium", "centre"))
        put(info, "SCAPVLA", "L", A(res, R("scapula", "L"), "centre"))
        put(info, "HVMERVS", "L", band(res, R("humerus", "L"), 0.35, 0.65))
        put(info, "RADIVS", "L", band(res, R("radius", "L"), 0.2, 0.5, 0.5))
        put(info, "PELVIS", "L", A(res, R("pelvis", "L"), "left", 0.55))
        put(info, "TIBIA", "L", band(res, R("tibia", "L"), 0.35, 0.6))
        put(info, "VERTEBRAE", "R", band(res, "vertebrae", 0.3, 0.55, 0.7))
        put(info, "COSTAE", "R", A(res, R("ribs", "R"), "centre"))
        put(info, "VLNA", "R", band(res, R("ulna", "R"), 0.2, 0.5, 0.5))
        put(info, "SACRVM", "R", A(res, "sacrum", "centre"))
        put(info, "FEMVR", "R", band(res, R("femur", "R"), 0.5, 0.75))
        put(info, "FIBVLA", "R", band(res, R("fibula", "R"), 0.35, 0.6, 0.5))
    json.dump(info, open(jp, "w"))


def do_hand():
    cfg = {"beta": 11, "period": 7.0, "gamma": 1.2, "alb": 0.0, "trim": 0.07, "smask": 31, "bilat": 5, "range": 1.3, "dropshadow": [0.03, 0.02]}
    res = ce.engrave(RAW, "hand", "manus", OUT, cfg)
    info, jp = finish("manus", res)
    A = ce.anchor
    put(info, "CARPVS", "L", A(res, "carpus", "centre", 0.5))
    put(info, "METACARPVS", "R", A(res, "metacarpus", "centre", 0.5))
    put(info, "PHALANGES", "L", A(res, "phalanges", "centre", 0.5))
    json.dump(info, open(jp, "w"))


def do_skull(picks):
    cfg = {"beta": 11, "period": 7.0, "gamma": 1.15, "alb": 0.0, "bilat": 6, "range": 1.2, "inpaint": [[1690, 1840, 2800, 2270]], "dropshadow": [0.02, 0.02]}
    res = ce.engrave(RAW, "skull", "caput", OUT, cfg)
    info, jp = finish("caput", res)
    x0, y0 = res["crop"][:2]
    for lab, (side, px, py) in picks.items():
        put(info, lab, side, (px - x0, py - y0))
    json.dump(info, open(jp, "w"))


def do_thorax(picks=None):
    """a large detail of the front plate: the ribcage, spine and pelvis, enlarged and engraved afresh, softly ended at its edges"""
    cfg = {"ground": False, "beta": 11, "period": 7.0, "gamma": 1.2, "crop": [886, 523, 1566, 1643, 2.0], "sc": 1.0, "vignette": 0.05}
    res = ce.engrave(RAW, "skel", "thorax", OUT, cfg)
    info, jp = finish("thorax", res)
    A = ce.anchor
    R = lambda b, s: img_side(res, b, s, False)
    put(info, "CLAVICVLA", "L", band(res, R("clavicle", "L"), 0.2, 0.8, 0.5))
    put(info, "COSTAE", "L", A(res, R("ribs", "L"), "centre"))
    put(info, "PELVIS", "L", A(res, R("pelvis", "L"), "left", 0.55))
    for lab, v in (picks or {}).items():
        put(info, lab, v[0], v[1:])
    json.dump(info, open(jp, "w"))


if __name__ == "__main__":
    what = sys.argv[2:] or ["skel", "back", "thorax"]
    if "skel" in what:
        do_skel("skel", "osteologia", False)
    if "back" in what:
        do_skel("skel_back", "osteologia_ii", True)
    if "hand" in what:
        do_hand()
    if "thorax" in what:
        pk = HERE / "tex" / "charts" / "thorax_picks.json"
        do_thorax(json.load(open(pk)) if pk.exists() else None)
    if "skull" in what:
        picks = json.load(open(HERE / "tex" / "charts" / "skull_picks.json")) if (HERE / "tex" / "charts" / "skull_picks.json").exists() else {}
        do_skull(picks)
    tx = HERE / "tex" / "tombs"
    tx.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*"):
        if not f.name.endswith("_picks.json"):
            shutil.copy(f, tx / f.name)
