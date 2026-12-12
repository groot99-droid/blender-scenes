"""Four lancet stained-glass windows, 1024x2560 RGBA, plus *_glow.png emission maps."""
import sys
from castle_lib import *

W, H = 1024, 2560
M = 8
CX = W / 2
HALF = W / 2 - M
R = 2 * HALF
SP = M + HALF * math.sqrt(3) + 6       # springing line of the equilateral arch
BWID, FIL = 74, 22
QB = 100_000_000
JEWEL = dict(ruby=(.72, .07, .09), blue=(.08, .19, .60), green=(.08, .42, .20), gold=(.94, .68, .14),
             purple=(.42, .13, .46), white=(.86, .88, .80), flesh=(.94, .80, .68), brown=(.48, .27, .12),
             azure=(.30, .54, .80), amber=(.90, .50, .10), grey=(.62, .64, .62), olive=(.50, .56, .16))


class Win:
    def __init__(s, seed, border=('ruby', 'blue', 'green'), a=150., b=212.):
        s.seed = seed
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        s.xx, s.yy = xx, yy
        dside = HALF - np.abs(xx - CX)
        dopp = np.hypot(np.abs(xx - CX) + HALF, yy - SP)
        d = np.where(yy >= SP, dside, R - dopp)
        dbot = H - M - yy
        isbot = dbot < d
        d = np.minimum(d, dbot)
        s.d = d
        s.inside = d > 0
        phi = np.arctan2(np.maximum(SP - yy, 0), np.abs(xx - CX) + HALF)
        t = np.where(yy >= SP, H - M - yy, (H - M - SP) + R * phi)
        t = np.where(isbot, xx + 45, t)
        side = np.where(isbot, 2, (xx > CX).astype(np.int64))
        p = (xx - CX) / a + yy / b
        q = (xx - CX) / a - yy / b
        iu, iv = np.floor(p), np.floor(q)
        s.qa, s.qb = a, b
        s.fp = np.minimum(p - iu, 1 - (p - iu))
        s.fq = np.minimum(q - iv, 1 - (q - iv))
        L = (QB + (iu + 200) * 1000 + (iv + 200)).astype(np.int64)
        cyc = 210.0
        seg = np.floor(t / cyc)
        short = (t - seg * cyc) > 150
        L = np.where(d < BWID, (100 + side * 300 + seg * 2 + short).astype(np.int64), L)
        L = np.where((d >= BWID) & (d < BWID + FIL), (1000 + side * 300 + np.floor(t / 170)).astype(np.int64), L)
        s.bseg = seg
        s.base_border = d < BWID + FIL
        s.L = L
        s.cols, s.split, s.next = {}, set(), 2000
        s.border = border
        s.paint = Image.new('L', (W * 2, H * 2), 0)
        s.pd = ImageDraw.Draw(s.paint)
        s.matt = Image.new('L', (W, H), 0)
        s.md = ImageDraw.Draw(s.matt)
        s.stain = Image.new('L', (W, H), 0)
        s.sd = ImageDraw.Draw(s.stain)
        s.diapers = []
        s.extra_paint = np.zeros((H, W), np.float32)

    # ---- pieces
    def mask(s, pts=None, ell=None, smooth=0):
        im = Image.new('L', (W, H), 0)
        d = ImageDraw.Draw(im)
        if ell:
            cx, cy, rx, ry = ell
            d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
        else:
            if smooth:
                pts = chaikin(pts, smooth)
            d.polygon([tuple(p) for p in pts], fill=255)
        return np.asarray(im) > 127

    def add(s, m, col, split=False):
        i = s.next
        s.next += 1
        s.cols[i] = JEWEL[col] if isinstance(col, str) else col
        if split:
            s.split.add(i)
        s.L[m & ~s.base_border & s.inside] = i
        return i

    def piece(s, pts=None, col='white', split=False, ell=None, smooth=0, clip=None):
        m = s.mask(pts, ell, smooth)
        if clip is not None:
            m &= clip
        return s.add(m, col, split), m

    def rect(s, x0, y0, x1, y1, col, split=False):
        return s.piece([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], col, split)

    # ---- paint (grisaille)
    def pl(s, pts, w=3, smooth=0, v=255):
        if smooth:
            pts = chaikin(pts, smooth, closed=False)
        s.pd.line([(x * 2, y * 2) for x, y in pts], fill=v, width=max(1, int(w * 2)), joint='curve')

    def pe(s, cx, cy, rx, ry, w=3, fill=None):
        s.pd.ellipse([(cx - rx) * 2, (cy - ry) * 2, (cx + rx) * 2, (cy + ry) * 2], outline=255, width=max(1, int(w * 2)),
                     fill=fill)

    def pp(s, pts, v=255):
        s.pd.polygon([(x * 2, y * 2) for x, y in pts], fill=v)

    def ptext(s, x, y, text, size, fname='OLDENGL.TTF'):
        s.pd.text((x * 2, y * 2), text, font=font(size * 2, fname), fill=255, anchor='mm')

    def sh(s, pts, v=120):
        s.md.polygon([tuple(p) for p in pts], fill=v)

    def hatch(s, pts, n=10, ln=16, w=1.6, ang=.8):
        q = chaikin(pts, 2, closed=False)
        for i in np.linspace(0, len(q) - 1, n).astype(int):
            x, y = q[i]
            s.pl([(x, y), (x + ln * math.cos(ang), y + ln * math.sin(ang))], w)

    def fold(s, pts, w=3, h=True, ang=.8):
        s.pl(pts, w, 2)
        if h:
            s.hatch(pts, n=max(4, int(abs(pts[-1][1] - pts[0][1]) / 34)), ang=ang)

    def charge_paint(s, name, cx, cy, size, v=235, flip=False):
        t = charge_tile(name, size * 2, (255, 255, 255), (0, 0, 0), flip=flip)
        m = t.mask.resize((size * 2, size * 2), Image.LANCZOS)
        s.paint.paste(v, (int(cx * 2 - size), int(cy * 2 - size)), m)
        return t

    def charge_piece(s, name, cx, cy, size, col, flip=False):
        """Charge as its own piece of glass with painted trace lines."""
        t = charge_tile(name, size, (255, 255, 255), (0, 0, 0), flip=flip)
        rgb, mk = t.arrays()
        full = np.zeros((H, W), bool)
        x0, y0 = int(cx - size / 2), int(cy - size / 2)
        full[y0:y0 + size, x0:x0 + size] = mk > .5
        i = s.add(full, col)
        det = np.zeros((H, W), np.float32)
        det[y0:y0 + size, x0:x0 + size] = (1 - rgb[..., 0]) * (mk > .5)
        e = ndi.distance_transform_edt(full)
        det = np.maximum(det, ((e > 3) & (e < 5.5)).astype(np.float32) * .8)
        s.extra_paint = np.maximum(s.extra_paint, det)
        return i

    # ---- render
    def finish(s, name):
        xx, yy, seed = s.xx, s.yy, s.seed
        L = s.L.copy()
        for i in sorted(s.split):
            m = L == i
            sg = 1 if i % 2 else -1
            ci = np.floor((yy + .24 * (xx - CX) * sg) / 165).astype(np.int64) % 40
            cj = np.floor((xx + 34 * np.sin(yy / 80.0) + i * 37) / 200).astype(np.int64) % 20
            L[m] = i + 10000 * (1 + ci[m] * 20 + cj[m])
        uniq, inv = np.unique(L, return_inverse=True)
        inv = inv.reshape(H, W)
        rr = rng(seed + 77)
        cols = np.zeros((len(uniq), 3), np.float32)
        quarry = np.zeros(len(uniq), bool)
        for k, i in enumerate(uniq):
            i = int(i)
            if i >= QB:
                quarry[k] = True
                c = [(.80, .85, .73), (.85, .85, .70), (.77, .84, .78), (.88, .82, .60), (.82, .86, .80)][int(rr.integers(0, 5))]
            elif i >= 2000:
                c = s.cols[i % 10000]
            elif i >= 1000:
                c = JEWEL['gold'] if i % 2 else (.90, .88, .70)
            else:
                sgi = (i - 100) % 300
                c = JEWEL[s.border[(sgi // 2) % len(s.border)]] if sgi % 2 == 0 else ((.90, .88, .74) if (sgi // 2) % 2 else JEWEL['gold'])
            c = np.array(c, np.float32)
            v = rr.uniform(.72, 1.12)
            hs = rr.uniform(-.06, .06, 3)
            cols[k] = np.clip(c * v + hs * c.mean(), 0, 1.2)
        img = cols[inv]
        isq = quarry[inv]
        par = ((uniq * 2654435761 >> 7) & 1).astype(bool)[inv]
        st1 = noise(H, W, seed + 1, sx=5, sy=320, octaves=3) - .5
        st2 = noise(H, W, seed + 2, sx=320, sy=5, octaves=3) - .5
        tex = 1 + np.where(par, st1, st2) * .42
        tex *= 1 + (noise(H, W, seed + 3, sx=70, octaves=3) - .5) * .30
        bub = (rng(seed + 4).random((H, W)) > .9997).astype(np.float32)
        tex += ndi.gaussian_filter(bub, 1.6) * 6
        img = img * tex[..., None]
        # leads
        b = (L != np.roll(L, 1, 0)) | (L != np.roll(L, 1, 1))
        lead = ndi.maximum_filter(b.astype(np.uint8), 7).astype(bool)
        lead |= (s.d < 7)
        for yb in np.arange(H - M - 330, SP - 500, -410):
            lead |= (np.abs(yy - yb) < 5) & (s.d > 0)
        e = ndi.distance_transform_edt(~lead).astype(np.float32)
        leadA = np.clip(ndi.gaussian_filter(lead.astype(np.float32), .8) * 1.3, 0, 1)
        # paint layers
        P = arr(s.paint.resize((W, H), Image.LANCZOS))
        P = np.maximum(P, s.extra_paint)
        qedge = isq & (((s.fp > .055) & (s.fp < .075)) | ((s.fq > .055) & (s.fq < .075)))
        P = np.maximum(P, qedge * .8)
        for (pid, kind) in s.diapers:
            base = np.where(L >= QB, 0, np.where(L >= 10000, L % 10000, L))
            mm = base == pid
            if kind == 'rings':
                rr_ = np.hypot((xx % 46) - 23, ((yy + (np.floor(xx / 46) % 2) * 23) % 46) - 23)
                pat = (np.abs(rr_ - 15) < 1.5) | (rr_ < 3.5)
            elif kind == 'trellis':
                pat = (np.abs(((xx + yy) % 40) - 20) < 1.4) | (np.abs(((xx - yy) % 40) - 20) < 1.4) | \
                      (np.hypot((xx % 40) - 20, (yy % 40) - 20) < 3)
            else:
                pat = (np.sin(xx / 7.0 + 3 * np.sin(yy / 23.0)) > .86)
            P = np.maximum(P, (mm & pat) * .62)
        Mt = ndi.gaussian_filter(arr(s.matt), 7)
        wear = nrm(noise(H, W, seed + 5, sx=40, octaves=4))
        P = P * (.72 + .28 * wear)
        S = ndi.gaussian_filter(arr(s.stain), 1.5)
        img = img * (1 - S[..., None] * (1 - np.array([1.0, .80, .22], np.float32)))
        img = img * (1 - .55 * Mt)[..., None]
        img = img * (1 - .93 * P)[..., None] + np.array([.10, .06, .03], np.float32) * (.5 * P)[..., None]
        # grime gathered against the leads, pitting, uneven daylight behind
        img *= (.42 + .58 * (1 - np.exp(-e / 15)))[..., None]
        pit = nrm(noise(H, W, seed + 6, sx=3, octaves=2))
        img *= (1 - .35 * np.clip(pit - .78, 0, 1) * 4)[..., None]
        day = nrm(noise(H, W, seed + 7, sx=500, octaves=3))
        img *= (.80 + .30 * day)[..., None]
        glass = np.clip(img, 0, 1)
        lc = np.array([.075, .075, .085], np.float32) * (1 + .5 * bevel(leadA, 1.5))[..., None]
        out = glass * (1 - leadA[..., None]) + lc * leadA[..., None]
        alpha = np.clip(s.d + .5, 0, 1)
        rgba = np.dstack([np.clip(out, 0, 1), alpha])
        save(Image.fromarray((rgba * 255 + .5).astype(np.uint8), 'RGBA'), name + '.png')
        lum = (glass * np.array([.30, .54, .16], np.float32)).sum(-1)
        glow = np.clip(lum ** .75 * 1.25 + .06, 0, 1) * (1 - leadA) * alpha
        save(Image.fromarray((glow * 255 + .5).astype(np.uint8), 'L'), name + '_glow.png')

    def quarry_motifs(s, margin=40):
        a, b = s.qa, s.qb
        for iu in range(-12, 20):
            for iv in range(-20, 12):
                p, q = iu + .5, iv + .5
                x, y = CX + a * (p + q) / 2, b * (p - q) / 2
                if not (0 < x < W and 0 < y < H):
                    continue
                if s.L[int(y), int(x)] < QB or s.d[int(y), int(x)] < BWID + FIL + margin:
                    continue
                if any(s.L[int(np.clip(y + dy, 0, H - 1)), int(np.clip(x + dx, 0, W - 1))] < QB
                       for dx, dy in ((-34, 0), (34, 0), (0, -50), (0, 50))):
                    continue
                k = (iu + 2 * iv) % 3
                s.sd.ellipse([x - 24, y - 24, x + 24, y + 24], fill=235)
                if k == 0:
                    s.pe(x, y, 12, 12, 2)
                    for i in range(8):
                        th = i * math.pi / 4
                        s.pl([(x + 15 * math.cos(th), y + 15 * math.sin(th)), (x + 27 * math.cos(th), y + 27 * math.sin(th))], 2.4)
                elif k == 1:
                    for i in range(4):
                        th = i * math.pi / 2 + math.pi / 4
                        s.pe(x + 14 * math.cos(th), y + 14 * math.sin(th), 11, 11, 2)
                    s.pe(x, y, 4, 4, 2, fill=255)
                else:
                    s.pl([(x, y - 30), (x - 9, y - 8), (x, y + 4), (x + 9, y - 8), (x, y - 30)], 2)
                    for sg in (1, -1):
                        s.pl([(x, y + 4), (x + sg * 14, y - 6), (x + sg * 24, y - 18), (x + sg * 26, y - 2), (x + sg * 12, y + 8)], 2, 1)
                    s.pl([(x - 14, y + 10), (x + 14, y + 10)], 3)
                    s.pl([(x, y + 10), (x, y + 30)], 2.4)


def figure(seed, kind, name):
    king = kind == 'king'
    w = Win(seed, border=('ruby', 'blue', 'green') if king else ('blue', 'purple', 'ruby'))
    cx = CX
    x0, x1, y0, y1 = 190, 834, 640, 2160
    bgc = 'blue' if king else 'ruby'
    w.rect(x0 - 22, y0 - 22, x1 + 22, y1 + 22, 'gold', True)
    bg, _ = w.rect(x0, y0, x1, y1, bgc, True)
    w.diapers.append((bg, 'rings' if king else 'trellis'))
    # canopy
    can, _ = w.rect(x0, y0, x1, y0 + 250, (.93, .84, .50), True)
    op, _ = w.piece(ell=(cx, y0 + 290, 262, 200), col=bgc, clip=w.mask([(x0 + 50, y0 + 60), (x1 - 50, y0 + 60), (x1 - 50, y0 + 250), (x0 + 50, y0 + 250)]))
    w.diapers.append((op, 'rings' if king else 'trellis'))
    for gx in (cx - 214, cx, cx + 214):
        w.piece([(gx - 40, y0 + 60), (gx, y0 + 6), (gx + 40, y0 + 60)], 'ruby' if king else 'blue')
        w.pl([(gx - 100, y0 + 150), (gx, y0 + 4), (gx + 100, y0 + 150)], 4)
        w.pl([(gx - 84, y0 + 150), (gx, y0 + 30), (gx + 84, y0 + 150)], 2)
        for f in (.25, .5, .75):
            for sg in (1, -1):
                w.pe(gx + sg * 100 * (1 - f) - sg * 6, y0 + 150 - 146 * f - 6, 7, 7, 2.5)
        w.pe(gx, y0 + 110, 20, 20, 2.5)
    for gx in (cx - 107, cx + 107):
        w.pl([(gx - 12, y0 + 250), (gx - 12, y0 + 40), (gx, y0 + 8), (gx + 12, y0 + 40), (gx + 12, y0 + 250)], 3)
        for yv in range(int(y0 + 60), int(y0 + 240), 26):
            w.pl([(gx - 12, yv), (gx + 12, yv)], 1.6)
    w.pe(cx, y0 + 290, 262, 200, 5)
    w.pe(cx, y0 + 290, 274, 212, 2)
    for sx_ in (x0, x1 - 46):                    # side shafts
        w.rect(sx_, y0 + 250, sx_ + 46, y1 - 84, (.90, .88, .74), True)
        w.pl([(sx_ + 12, y0 + 250), (sx_ + 12, y1 - 84)], 2)
        w.pl([(sx_ + 34, y0 + 250), (sx_ + 34, y1 - 84)], 2)
        for yv in range(int(y0 + 290), int(y1 - 90), 44):
            w.pl([(sx_ + 12, yv), (sx_ + 34, yv + 22)], 1.6)
    # floor tiles and inscription
    fy = y1 - 190
    for k in range(8):
        xa = x0 + 46 + k * (x1 - x0 - 92) / 8
        xb = x0 + 46 + (k + 1) * (x1 - x0 - 92) / 8
        w.piece([(xa, fy + 50), (xb, fy + 50), (xb + (xb - cx) * .12, y1 - 84), (xa + (xa - cx) * .12, y1 - 84)],
                'white' if k % 2 else ('purple' if king else 'green'))
    w.rect(x0 + 46, fy, x1 - 46, fy + 50, 'green' if king else 'olive')
    for xg in range(x0 + 56, x1 - 50, 14):
        w.pl([(xg, fy + 50), (xg + 4, fy + 22 + (xg * 7) % 16)], 1.8)
    w.rect(x0, y1 - 84, x1, y1, (.90, .88, .76))
    w.ptext(cx, y1 - 44, 'Rex · Justus' if king else 'Fiat · Lux', 58)
    w.pl([(x0 + 8, y1 - 78), (x1 - 8, y1 - 78)], 2)
    w.pl([(x0 + 8, y1 - 8), (x1 - 8, y1 - 8)], 2)
    foot = fy + 44
    hy = 1010
    # halo
    if not king:
        w.piece(ell=(cx, hy - 6, 158, 158), col='gold')
        w.pe(cx, hy - 6, 146, 146, 3)
        w.pe(cx, hy - 6, 124, 124, 2)
        for i in range(24):
            th = i * math.pi / 12
            w.pe(cx + 135 * math.cos(th), hy - 6 + 135 * math.sin(th), 5, 5, 2)
    mc, rc = ('ruby', 'green') if king else ('blue', 'white')
    w.piece([(cx - 132, 1130), (cx + 132, 1130), (cx + 218, 1400), (cx + 268, foot), (cx - 268, foot), (cx - 218, 1400)], mc, True, smooth=1)
    w.piece([(cx - 84, 1126), (cx + 84, 1126), (cx + 108, 1500), (cx + 164, foot), (cx - 164, foot), (cx - 108, 1500)], rc, True)
    w.rect(cx - 104, 1440, cx + 104, 1474, 'gold')
    for xk in range(int(cx - 96), int(cx + 100), 24):
        w.pe(xk + 8, 1457, 7, 7, 2)
    w.piece([(cx - 60, 1126), (cx, 1210), (cx + 60, 1126)], 'gold' if king else 'azure')
    for sg in (1, -1):
        w.piece([(cx + sg * 134, 1140), (cx + sg * 212, 1392), (cx + sg * 150, 1486), (cx + sg * 72, 1432), (cx + sg * 86, 1200)],
                mc if king else 'azure', smooth=1)
        w.fold([(cx + sg * 120, 1190), (cx + sg * 160, 1330), (cx + sg * 140, 1440)], 3)
        w.fold([(cx + sg * 150, 1200), (cx + sg * 190, 1380)], 2.5)
        w.piece(ell=(cx + sg * 116, 1452, 36, 30), col='flesh')
        for k in range(4):
            w.pl([(cx + sg * (100 + k * 11), 1440), (cx + sg * (96 + k * 12), 1474)], 1.6)
        # mantle folds
        w.fold([(cx + sg * 170, 1420), (cx + sg * 205, 1720), (cx + sg * 240, foot - 6)], 3.5, ang=.8 * sg)
        w.fold([(cx + sg * 128, 1500), (cx + sg * 176, 1800), (cx + sg * 200, foot - 6)], 3)
        w.sh([(cx + sg * 110, 1500), (cx + sg * 172, 1500), (cx + sg * 215, foot), (cx + sg * 165, foot)], 100)
        w.piece(ell=(cx + sg * 72, foot - 8, 44, 20), col='brown')
    for k in range(-3, 4):
        w.fold([(cx + k * 22, 1480), (cx + k * 34, 1760), (cx + k * 46, foot - 6)], 3 if k % 2 else 2.2, ang=.8 if k < 0 else 2.3)
    w.sh([(cx - 30, 1480), (cx + 10, 1480), (cx + 20, foot), (cx - 60, foot)], 70)
    for k in (-2, -1, 1, 2):
        w.fold([(cx + k * 26, 1220), (cx + k * 30, 1430)], 2.2, h=False)
    # attributes
    if king:
        w.rect(cx - 128, 900, cx - 106, 1700, 'gold')
        w.piece([(cx - 117, 800), (cx - 90, 860), (cx - 70, 850), (cx - 80, 900), (cx - 154, 900), (cx - 164, 850), (cx - 144, 860)], 'gold')
        w.pl([(cx - 117, 812), (cx - 117, 900)], 2)
        w.piece(ell=(cx + 118, 1392, 54, 54), col='azure')
        w.pl([(cx + 64, 1392), (cx + 172, 1392)], 3)
        w.pl([(cx + 118, 1338), (cx + 118, 1392)], 3)
        w.piece([(cx + 108, 1340), (cx + 108, 1300), (cx + 92, 1300), (cx + 92, 1282), (cx + 108, 1282), (cx + 108, 1262),
                 (cx + 128, 1262), (cx + 128, 1282), (cx + 144, 1282), (cx + 144, 1300), (cx + 128, 1300), (cx + 128, 1340)], 'gold')
    else:
        w.piece([(cx - 128, 1462), (cx - 190, 1100), (cx - 214, 900), (cx - 176, 1000), (cx - 150, 1180), (cx - 104, 1456)], 'green', smooth=1)
        w.pl([(cx - 118, 1456), (cx - 170, 1150), (cx - 206, 920)], 2, 2)
        for f in np.linspace(.1, .9, 9):
            px, py = cx - 118 - 88 * f, 1456 - 536 * f
            w.pl([(px, py), (px - 20, py - 26)], 1.6)
            w.pl([(px, py), (px + 22, py - 20)], 1.6)
        w.piece([(cx + 70, 1340), (cx + 170, 1330), (cx + 176, 1450), (cx + 76, 1462)], 'ruby')
        w.pl([(cx + 82, 1352), (cx + 162, 1344), (cx + 166, 1438), (cx + 88, 1448), (cx + 82, 1352)], 2)
        w.pe(cx + 124, 1396, 14, 14, 2.5)
    # head
    w.rect(cx - 32, 1070, cx + 32, 1134, 'flesh')
    if king:
        w.piece(ell=(cx, hy, 112, 130), col='amber')
        for sg in (1, -1):
            for k in range(5):
                xo = 84 + k * 6
                w.pl([(cx + sg * (60 + k * 10), hy - 100 + k * 8), (cx + sg * xo, hy - 20), (cx + sg * (xo + 10), hy + 50), (cx + sg * (xo - 6), hy + 118)], 2, 2)
        w.piece([(cx - 88, hy - 78), (cx - 100, hy - 168), (cx - 54, hy - 122), (cx - 28, hy - 184), (cx, hy - 128), (cx + 28, hy - 184),
                 (cx + 54, hy - 122), (cx + 100, hy - 168), (cx + 88, hy - 78)], 'gold')
        w.pl([(cx - 86, hy - 92), (cx + 86, hy - 92)], 2.5)
        for xk in (-56, -28, 0, 28, 56):
            w.pe(cx + xk, hy - 106, 6, 6, 2)
    else:
        w.piece([(cx - 96, hy - 60), (cx - 60, hy - 124), (cx, hy - 140), (cx + 60, hy - 124), (cx + 96, hy - 60), (cx + 112, hy + 60),
                 (cx + 150, hy + 150), (cx + 60, hy + 130), (cx - 60, hy + 130), (cx - 150, hy + 150), (cx - 112, hy + 60)], 'white', smooth=2)
        for sg in (1, -1):
            w.pl([(cx + sg * 70, hy - 100), (cx + sg * 96, hy), (cx + sg * 120, hy + 130)], 2, 2)
            w.pl([(cx + sg * 84, hy - 40), (cx + sg * 100, hy + 60), (cx + sg * 96, hy + 126)], 1.6, 2)
    w.piece(ell=(cx, hy + 6, 76, 98), col='flesh')
    fx, fy_ = cx, hy + 6
    for sg in (1, -1):
        w.pl([(fx + sg * 54, fy_ - 30), (fx + sg * 34, fy_ - 42), (fx + sg * 10, fy_ - 32)], 3.4, 2)
        w.pl([(fx + sg * 50, fy_ - 12), (fx + sg * 32, fy_ - 23), (fx + sg * 13, fy_ - 12)], 3, 2)
        w.pl([(fx + sg * 50, fy_ - 12), (fx + sg * 32, fy_ - 5), (fx + sg * 13, fy_ - 12)], 2, 2)
        w.pe(fx + sg * 31, fy_ - 14, 6, 6, 2, fill=255)
        w.sh([(fx + sg * 76, fy_ - 40), (fx + sg * 50, fy_ - 20), (fx + sg * 52, fy_ + 60), (fx + sg * 70, fy_ + 40)], 80)
    w.pl([(fx - 8, fy_ - 30), (fx - 11, fy_ + 18), (fx - 17, fy_ + 31), (fx, fy_ + 37), (fx + 13, fy_ + 30)], 2.6, 2)
    w.pl([(fx - 24, fy_ + 58), (fx, fy_ + 54), (fx + 24, fy_ + 58)], 3.2, 2)
    w.pl([(fx - 12, fy_ + 68), (fx, fy_ + 71), (fx + 12, fy_ + 68)], 2, 2)
    if king:
        w.sh([(fx - 70, fy_ + 40), (fx + 70, fy_ + 40), (fx + 40, fy_ + 150), (fx, fy_ + 176), (fx - 40, fy_ + 150)], 90)
        w.piece([(fx - 66, fy_ + 62), (fx - 30, fy_ + 84), (fx, fy_ + 78), (fx + 30, fy_ + 84), (fx + 66, fy_ + 62), (fx + 40, fy_ + 150),
                 (fx, fy_ + 180), (fx - 40, fy_ + 150)], (.80, .60, .36), smooth=1)
        for k in range(-5, 6):
            w.pl([(fx + k * 10, fy_ + 84), (fx + k * 9 + 4, fy_ + 120), (fx + k * 6, fy_ + 160 - abs(k) * 5)], 1.8, 2)
        w.pl([(fx - 34, fy_ + 48), (fx - 8, fy_ + 44), (fx, fy_ + 48), (fx + 8, fy_ + 44), (fx + 34, fy_ + 48)], 4, 2)
    w.quarry_motifs()
    w.finish(name)


def shield_mask(w, cx, cy, sw, shh):
    pts = [(cx - sw, cy - shh), (cx + sw, cy - shh), (cx + sw, cy + shh * .15), (cx + sw * .72, cy + shh * .62), (cx, cy + shh * 1.05),
           (cx - sw * .72, cy + shh * .62), (cx - sw, cy + shh * .15)]
    return w.mask(pts, smooth=1)


def roundel_ring(w, cx, cy, r0, r1, n, cols):
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        pts = [(cx + r1 * 1.1 * math.cos(a), cy + r1 * 1.1 * math.sin(a)) for a in np.linspace(a0, a1, 8)] + [(cx, cy)]
        w.piece(pts, cols[i % len(cols)], clip=w.mask(ell=(cx, cy, r1, r1)))
    w.pe(cx, cy, (r0 + r1) / 2, (r0 + r1) / 2, 2)
    for i in range(n * 3):
        a = 2 * math.pi * (i + .5) / (n * 3)
        w.pe(cx + (r0 + r1) / 2 * math.cos(a), cy + (r0 + r1) / 2 * math.sin(a), 6, 6, 2.2)


def heraldic(seed, name):
    w = Win(seed, border=('blue', 'ruby', 'gold'))
    cx, cy = CX, 1340
    roundel_ring(w, cx, cy, 300, 340, 16, ('gold', 'white'))
    dsc, _ = w.piece(ell=(cx, cy, 300, 300), col='ruby', split=True)
    w.diapers.append((dsc, 'vine'))
    sm = shield_mask(w, cx, cy - 20, 190, 210)
    w.add(ndi.binary_dilation(sm, iterations=14), 'gold')
    q = [w.add(sm & (w.xx < cx) & (w.yy < cy - 20), 'blue'), w.add(sm & (w.xx >= cx) & (w.yy < cy - 20), (.92, .78, .30)),
         w.add(sm & (w.xx < cx) & (w.yy >= cy - 20), (.92, .78, .30)), w.add(sm & (w.xx >= cx) & (w.yy >= cy - 20), 'blue')]
    w.diapers.append((q[0], 'trellis'))
    w.diapers.append((q[3], 'trellis'))
    w.charge_piece('tower', cx - 95, cy - 122, 150, 'white')
    w.charge_piece('tower', cx + 88, cy + 80, 140, 'white')
    w.charge_paint('eagle', cx + 95, cy - 122, 160)
    w.charge_paint('eagle', cx - 84, cy + 76, 140)
    # crown above the shield, scroll below
    w.piece([(cx - 130, cy - 372), (cx - 150, cy - 470), (cx - 80, cy - 420), (cx - 40, cy - 500), (cx, cy - 426), (cx + 40, cy - 500),
             (cx + 80, cy - 420), (cx + 150, cy - 470), (cx + 130, cy - 372)], 'gold')
    w.pl([(cx - 128, cy - 392), (cx + 128, cy - 392)], 3)
    for xk in (-84, -42, 0, 42, 84):
        w.pe(cx + xk, cy - 410, 8, 8, 2.4)
    sc = [(cx - 330, cy + 380), (cx - 160, cy + 420), (cx, cy + 432), (cx + 160, cy + 420), (cx + 330, cy + 380), (cx + 322, cy + 470),
          (cx + 160, cy + 510), (cx, cy + 522), (cx - 160, cy + 510), (cx - 322, cy + 470)]
    w.piece(sc, (.92, .90, .78), smooth=1)
    for i, ch in enumerate('E TENEBRIS LUX'):
        f = (i - 6.5) / 6.5
        w.ptext(cx + f * 262, cy + 476 - 44 * f * f, ch, 56, 'palab.ttf')
    # small roundels
    for (ry_, c1, c2) in ((640, 'blue', 'gold'), (2060, 'green', 'gold')):
        roundel_ring(w, cx, ry_, 118, 142, 10, ('white', c2))
        for i in range(6):
            a0 = math.pi / 3 * i
            w.piece([(cx, ry_)] + [(cx + 118 * math.cos(a), ry_ + 118 * math.sin(a)) for a in np.linspace(a0, a0 + math.pi / 3, 6)],
                    c1 if i % 2 else 'ruby')
            w.pe(cx + 70 * math.cos(a0 + math.pi / 6), ry_ + 70 * math.sin(a0 + math.pi / 6), 24, 24, 2.5)
        w.piece(ell=(cx, ry_, 34, 34), col='gold')
        w.pe(cx, ry_, 18, 18, 2.5)
    w.quarry_motifs()
    w.finish(name)


def medallions(seed, name):
    w = Win(seed, border=('green', 'ruby', 'blue'))
    cx = CX
    xx, yy = w.xx, w.yy
    spec = [(700, 'ruby', 'eagle', 'white', 'rings'), (1310, 'blue', 'lion', 'gold', 'vine'), (1920, 'green', 'stag', 'white', 'trellis')]
    for k in range(len(spec) - 1):
        ym = (spec[k][0] + spec[k + 1][0]) / 2
        w.piece([(cx, ym - 70), (cx + 60, ym), (cx, ym + 70), (cx - 60, ym)], 'gold')
        w.piece([(cx, ym - 44), (cx + 38, ym), (cx, ym + 44), (cx - 38, ym)], 'purple')
        w.pe(cx, ym, 14, 14, 2.5)

    def quatre(cy, r, off):
        m = (np.abs(xx - cx) < off) & (np.abs(yy - cy) < off)
        for dx, dy in ((off, 0), (-off, 0), (0, off), (0, -off)):
            m |= np.hypot(xx - cx - dx, yy - cy - dy) < r
        return m
    for (cy, gc, ch, cc, dp) in spec:
        w.add(quatre(cy, 182, 130), 'gold', True)
        w.add(quatre(cy, 162, 130), 'white')
        g = w.add(quatre(cy, 146, 130), gc, True)
        w.diapers.append((g, dp))
        for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            w.piece(ell=(cx + dx * 150, cy + dy * 150, 26, 26), col='amber')
            w.pe(cx + dx * 150, cy + dy * 150, 12, 12, 2.5)
        w.piece(ell=(cx, cy, 138, 138), col=(.30, .05, .07) if gc == 'ruby' else gc)
        w.pe(cx, cy, 132, 132, 3)
        w.charge_piece(ch, cx, cy, 236, cc)
        ring = quatre(cy, 156, 130) & ~quatre(cy, 152, 130)
        w.extra_paint = np.maximum(w.extra_paint, ring * .8)
        beads = (np.sin(xx / 5.0) * np.sin(yy / 5.0) > .5) & quatre(cy, 176, 130) & ~quatre(cy, 166, 130)
        w.extra_paint = np.maximum(w.extra_paint, beads * .7)
    w.quarry_motifs()
    w.finish(name)


if __name__ == '__main__':
    jobs = dict(king=lambda: figure(901, 'king', 'glass_01_king'), lady=lambda: figure(902, 'lady', 'glass_02_lady_lux'),
                arms=lambda: heraldic(903, 'glass_03_arms_roundel'), med=lambda: medallions(904, 'glass_04_medallions'))
    for k in (sys.argv[1:] or jobs):
        jobs[k]()
