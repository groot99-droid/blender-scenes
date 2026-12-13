"""cellar2 charts: turns the box's orthographic passes (charts_render.py) into copperplate engravings.   PIL, numpy and cv2 on this PC.

    python charts_engrave.py <raw folder> <out folder> [job ...]

Per job it reads <job>_clay / _depth / _normal / _albedo / _id (16 bit) and <job>.json and writes <out>/<name>.png (RGBA: the iron-gall ink
colour, alpha = how much ink) and <out>/<name>.json with the leader anchors (pixels on the exact bone the label names).
Line work: contour lines of changing weight, swelling hatch lines that bend with the relief (their width follows the shade, two or three
directions as it darkens), a little ground shadow.
"""
import json, sys
from pathlib import Path
import cv2
import numpy as np


def ld(p):
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
    if a.ndim == 2:
        return a[..., None]
    return a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., [2, 1, 0]]


def ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def noise(shape, sigma, seed):
    r = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    n = blur(r, sigma)
    return n / (n.std() + 1e-9)


def family(x, y, th, p, hs, beta, wob, tone, t0, span, wmax, minpx=0.25):
    """A set of swelling lines: phase = rotated coordinate / period + beta * relief + a little wobble; width grows with tone above t0."""
    c, s = np.cos(th), np.sin(th)
    phi = ((x * c + y * s) / p + beta * hs + wob).astype(np.float32)
    gx = cv2.Sobel(phi, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(phi, cv2.CV_32F, 0, 1, ksize=3) / 8
    gm = np.maximum(np.hypot(gx, gy), 1e-3)
    u = phi - np.floor(phi)
    dist = np.abs(u - 0.5) / gm                                          # pixels from the line's centre
    w = np.clip((tone - t0) / span, 0, 1) ** 0.9 * wmax                  # fraction of the period
    half = np.maximum(w * 0.5 / gm, 0) * (w > 0.02)
    half = np.where(half > 0, np.maximum(half, minpx * 0.5), 0)
    return np.clip(half - dist + 0.5, 0, 1) * (half > 0)


def engrave(raw, job, name, out, cfg):
    meta = json.load(open(raw / f"{job}.json"))
    clay, dep, nor, ids = ld(raw / f"{job}_clay.png"), ld(raw / f"{job}_depth.png"), ld(raw / f"{job}_normal.png"), ld(raw / f"{job}_id.png")
    alb = ld(raw / f"{job}_albedo.png") if (raw / f"{job}_albedo.png").exists() else None
    if cfg.get("crop"):                                                  # a detail of the plate: cut out and enlarged, the lines are engraved afresh at the new size
        x0_, y0_, x1_, y1_, zm = cfg["crop"]
        def cz(a_, nearest=False):
            a_ = np.ascontiguousarray(a_[y0_:y1_, x0_:x1_], dtype=np.float32)
            r_ = cv2.resize(a_, None, fx=zm, fy=zm, interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_CUBIC)
            return r_[..., None] if r_.ndim == 2 else r_
        clay, dep, nor, ids = cz(clay), cz(dep), cz(nor), cz(ids, True)
        alb = cz(alb) if alb is not None else None
    H, W = clay.shape[:2]
    if cfg.get("inpaint"):                                               # stretched triangles of a mis-placed model piece: paint them out of every pass
        mk = np.zeros((H, W), np.uint8)
        for x0_, y0_, x1_, y1_ in cfg["inpaint"]:
            mk[y0_:y1_, x0_:x1_] = 1
        mk = cv2.dilate(mk, np.ones((5, 5), np.uint8))
        def ip(ch):                                                      # smooth fill from the surroundings, wider and wider (no streaks)
            out = np.ascontiguousarray(ch, dtype=np.float32).copy()
            known = (mk == 0).astype(np.float32)
            for sg in (20, 50, 110, 240):
                num = cv2.GaussianBlur(out * known, (0, 0), sg)
                den = cv2.GaussianBlur(known, (0, 0), sg)
                fill = (den > 0.04) & (known == 0)
                out = np.where(fill, num / np.maximum(den, 1e-6), out)
                known = np.where(fill, 1.0, known).astype(np.float32)
            return out
        clay = clay.copy(); dep = dep.copy(); nor = nor.copy(); ids = ids.copy()
        clay[..., 0] = ip(clay[..., 0])
        for x0_, y0_, x1_, y1_ in cfg["inpaint"]:                          # the outline: the silhouette runs on straight from above the patch to below it
            et = np.where(clay[y0_ - 10, :, 3] > 0.5)[0].max()
            eb = np.where(clay[y1_ + 10, :, 3] > 0.5)[0].max()
            for yy_ in range(y0_, y1_):
                ed = et + (eb - et) * (yy_ - y0_) / (y1_ - y0_)
                clay[yy_, x0_:x1_, 3] = (np.arange(x0_, x1_) <= ed).astype(np.float32)
        dep[..., 0] = ip(dep[..., 0])
        for c_ in range(3):
            nor[..., c_] = ip(nor[..., c_])
        ids[..., 0] = np.where(mk > 0, 0, ids[..., 0])
        if alb is not None:
            alb = alb.copy()
            for c_ in range(3):
                alb[..., c_] = ip(alb[..., c_])
    a = (clay[..., 3] > 0.5).astype(np.float32)
    af = clay[..., 3]
    af0 = af
    if cfg.get("smask"):                                                 # round off the zigzag of a coarse model's outline
        a = cv2.medianBlur((a * 255).astype(np.uint8), cfg["smask"]).astype(np.float32) / 255
        af = a
    obj = a > 0
    L = clay[..., 0]
    L = np.clip(L / np.percentile(L[obj], 99), 0, 1)
    if alb is not None:
        lum = alb[..., :3].mean(-1)
        lum = np.clip(lum / np.percentile(lum[obj], 92), 0, 1)
        L = L * (1 - cfg.get("alb", 0.2) + cfg.get("alb", 0.2) * lum)
    L = np.where(obj, L, 1.0)
    if cfg.get("bilat"):                                                 # smooth the model's surface noise but keep the edges between forms
        L = L.astype(np.float32)
        for _ in range(2):
            L = cv2.bilateralFilter(L, 0, cfg.get("bsig", 0.10), cfg["bilat"])
    h = dep[..., 0]
    h = np.where(obj, h, np.percentile(h[obj], 5))
    # --- tone: 0 paper .. 1 black.  The lit face stays white; the turned-away and hollow places take the lines
    tone = np.clip((cfg.get("lit", 0.95) - blur(L, cfg.get("tone_blur", 0.8))) / cfg.get("range", 1.05) - 0.05, 0, 1) ** cfg.get("gamma", 1.1)
    tone = np.where(obj, tone, 0)
    # --- relief for bending the lines
    hs = blur(h, cfg.get("relief_blur", 7)) * cfg.get("beta", 22)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sc = cfg.get("sc", H / 3200.0)
    p = cfg.get("period", 7.6) * sc
    wob = 0.16 * noise((H, W), 28 * sc, 7) + 0.06 * noise((H, W), 5, 8)
    wmod = 1 + 0.07 * noise((H, W), 9 * sc, 9)                           # a line swells and thins along its length
    tm = np.clip(tone * wmod, 0, 1)
    ang = [np.radians(v) for v in cfg.get("angles", (58, -28, 8))]
    f1 = family(xx, yy, ang[0], p, hs, 1.0, wob, tm, 0.04, 0.55, 0.82)
    f2 = family(xx, yy, ang[1], p * 1.08, hs, 1.0, wob * 0.8, tm, 0.42, 0.45, 0.55)
    f3 = family(xx, yy, ang[2], p * 1.15, hs, 1.0, wob * 0.6, tm, 0.70, 0.3, 0.45)
    hatch = 1 - (1 - f1) * (1 - f2) * (1 - f3)
    hatch *= obj
    # --- contours
    lw = cfg.get("line", 2.4) * sc
    ab = blur(af, 1.2)
    gx, gy = cv2.Sobel(ab, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ab, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.hypot(gx, gy) + 1e-6
    nxo, nyo = -gx / gm, -gy / gm                                        # outward normal of the silhouette
    shadow_side = np.clip(nxo * 0.6 + nyo * 0.8, 0, 1)                   # the light is upper left: the lower right edge is heavier
    d_in = cv2.distanceTransform((a > 0).astype(np.uint8), cv2.DIST_L2, 5)
    wsil = lw * (0.65 + 1.5 * blur(shadow_side, 6))
    sil = np.clip(wsil - d_in + 0.5, 0, 1) * obj
    # inner edges: where one bone passes in front of another (a jump in depth) or the surface creases
    hg = np.hypot(cv2.Sobel(blur(h, 0.7), cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(blur(h, 0.7), cv2.CV_32F, 0, 1, ksize=3)) / 8
    nb = blur(nor[..., :3], 0.7)
    ng = np.zeros((H, W), np.float32)
    for c in range(3):
        ng += np.hypot(cv2.Sobel(nb[..., c], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(nb[..., c], cv2.CV_32F, 0, 1, ksize=3)) / 8
    e_occ = ss((hg - cfg.get("occ0", 0.006)) / cfg.get("occ1", 0.012))
    e_cr = ss((ng - cfg.get("cr0", 0.20)) / cfg.get("cr1", 0.30)) * 0.9
    edge = np.maximum(e_occ, e_cr) * obj
    edge = cv2.dilate(edge, np.ones((2, 2), np.uint8)) if lw > 2.8 else edge
    edge = blur(edge, 0.55 * sc / 0.75)
    inner_w = 0.55 + 0.45 * blur(shadow_side, 8) + 0.5 * tone                # heavier where it is dark
    line = np.clip(np.maximum(sil, edge * np.clip(inner_w + 0.35, 0, 1.4) * 1.3), 0, 1)
    ink = 1 - (1 - hatch) * (1 - line)
    # --- ground shadow
    if cfg.get("ground"):
        ys, xs = np.where(obj)
        fy0 = cfg.get("ground_y")
        if fy0 is None:
            fy0 = ys.max()
        low = obj & (yy > fy0 - 0.045 * H)
        cx = xx[low].mean()
        rx = cfg.get("ground_rx", 0.22) * W
        ry = cfg.get("ground_ry", 0.014) * H
        r = np.hypot((xx - cx) / rx, (yy - (fy0 - 0.004 * H)) / ry)
        gt = np.clip(1 - r, 0, 1) ** 1.3 * 0.78
        gl = family(xx, yy, np.radians(1.5), p * 0.8, hs * 0 + 0.0, 1.0, 0.1 * noise((H, W), 20, 3), gt * (1 + 0.15 * noise((H, W), 6, 5)), 0.02, 0.5, 0.8)
        gl = gl * (1 - cv2.dilate(a, np.ones((5, 5), np.uint8)))
        ink = 1 - (1 - ink) * (1 - gl)
    if cfg.get("dropshadow"):                                            # a soft cast shadow, lower right, in flat horizontal hatching
        dx, dy = int(cfg["dropshadow"][0] * W), int(cfg["dropshadow"][1] * H)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        sh = cv2.warpAffine(a, M, (W, H))
        sh = blur(sh, 0.012 * W)
        sh = np.clip(sh - 0.25, 0, 1) * 1.3
        near = 1 - cv2.dilate(a, np.ones((9, 9), np.uint8))
        gl = family(xx, yy, np.radians(-6), p * 0.9, hs * 0, 1.0, 0.12 * noise((H, W), 22, 4), np.clip(sh * 0.9, 0, 1), 0.04, 0.5, 0.7)
        ink = 1 - (1 - ink) * (1 - gl * near)
    ink = np.clip(ink, 0, 1)
    if cfg.get("vignette"):                                              # a detail ends in a soft edge, not a cut
        v_ = cfg["vignette"]
        ey = np.minimum(yy, H - 1 - yy) / (v_ * H)
        ex = np.minimum(xx, W - 1 - xx) / (v_ * H)
        ink = ink * ss(np.minimum(ey, ex))
    if cfg.get("trim"):                                                  # the plate ends in a soft vignette where the model was cut (a wrist)
        ys_, _ = np.where(obj)
        hh_ = ys_.max() - ys_.min()
        cut = ys_.max() - cfg["trim"] * hh_
        ink = ink * (1 - ss((yy - cut) / (0.035 * hh_)))
    # --- the hand of an engraver: the finest lines break a little, no two lines quite alike
    ink = ink * np.clip(1 - 0.07 * ss((noise((H, W), 1.1, 11) - 0.7) * 2.5), 0, 1)
    # --- crop with a margin
    m = ink > 0.05
    ys, xs = np.where(m)
    mg = int(0.012 * max(H, W))
    y0, y1, x0, x1 = max(ys.min() - mg, 0), min(ys.max() + mg, H), max(xs.min() - mg, 0), min(xs.max() + mg, W)
    rgba = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 22, 14, 8                 # (BGR below)
    rgba[..., 3] = (ink[y0:y1, x0:x1] * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(str(out / f"{name}.png"), rgba[..., [2, 1, 0, 3]])
    # --- anchors: the pixel on each named bone that is deepest inside it
    idm = np.round(ids[..., 0] * 64).astype(int)
    idm = np.where(af0 > 0.97, idm, 0).astype(np.float32)
    k3 = np.ones((5, 5), np.uint8)                                       # blended pixels between two regions would read as a third id: keep only uniform neighbourhoods
    idm = np.where(cv2.erode(idm, k3) == cv2.dilate(idm, k3), idm, 0).astype(int)
    names = meta["names"]
    info = {}
    for i, nm in enumerate(names, 1):
        mk = (idm == i).astype(np.uint8)
        if mk.sum() < 40:
            continue
        dt = cv2.distanceTransform(mk, cv2.DIST_L2, 5)
        yy_, xx_ = np.where(mk > 0)
        info[nm] = {"cx": float(xx_.mean()) - x0, "cy": float(yy_.mean()) - y0, "dtmax": float(dt.max()), "area": int(mk.sum())}
        info[nm]["_dt"] = dt
        info[nm]["_x0y0"] = (x0, y0)
    json.dump({"w": int(x1 - x0), "h": int(y1 - y0), "full": [W, H], "crop": [int(x0), int(y0)]}, open(out / f"{name}.json", "w"))
    return dict(info=info, idm=idm, crop=(x0, y0, x1, y1), ink=ink, W=W, H=H)


def anchor(res, nm, want="centre", frac=0.55, at=None):
    """a pixel (crop coordinates) inside bone `nm`, deep enough that a leader ends on the bone, not on its edge.
    want: 'centre' = deepest point nearest the region's middle; 'outer-left' / 'outer-right' / 'top' / 'bottom': the extreme point of the deep set;
    at=(x, y) in full-render pixels: the deep point nearest to it."""
    i = res["info"][nm]
    dt = i["_dt"]
    x0, y0 = i["_x0y0"]
    dm = dt.max()
    cand = dt >= max(frac * dm, 2.0)
    ys, xs = np.where(cand)
    if at is not None:
        k = np.argmin((xs - (at[0] + 0)) ** 2 + (ys - at[1]) ** 2)
    elif want == "centre":
        k = np.argmin((xs - (i["cx"] + x0)) ** 2 + (ys - (i["cy"] + y0)) ** 2)
    elif want == "left":
        k = np.argmin(xs + 0.0 * ys)
    elif want == "right":
        k = np.argmax(xs)
    elif want == "top":
        k = np.argmin(ys)
    else:
        k = np.argmax(ys)
    return float(xs[k] - x0), float(ys[k] - y0)


if __name__ == "__main__":
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    print("use as a module")
