"""Two dark ancestor portraits (1536x2048) and a castle-at-dusk landscape (2048x1365), aged oil look."""
import sys
from castle_lib import *


class Canvas:
    def __init__(s, w, h, base):
        s.w, s.h = w, h
        s.yy, s.xx = np.mgrid[0:h, 0:w].astype(np.float32)
        s.a = np.ones((h, w, 3), np.float32) * np.array(base, np.float32)

    def ell(s, cx, cy, rx, ry, rot=0.0, soft=.25):
        c, sn = math.cos(rot), math.sin(rot)
        dx, dy = s.xx - cx, s.yy - cy
        u = (dx * c + dy * sn) / rx
        v = (-dx * sn + dy * c) / ry
        m = np.clip((1 - np.sqrt(u * u + v * v)) / soft, 0, 1)
        return m * m * (3 - 2 * m)

    def poly(s, pts, blur=6, smooth=0):
        im = Image.new('L', (s.w, s.h), 0)
        if smooth:
            pts = chaikin(pts, smooth)
        ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=255)
        m = arr(im)
        return ndi.gaussian_filter(m, blur) if blur else m

    def lay(s, m, col, a=1.0):
        m = (m * a)[..., None]
        s.a = s.a * (1 - m) + np.asarray(col, np.float32) * m

    def e(s, cx, cy, rx, ry, col, a=1.0, rot=0.0, soft=.6):
        s.lay(s.ell(cx, cy, rx, ry, rot, soft), col, a)


def portrait(kind, seed, name):
    W, H = 1536, 2048
    man = kind == 'man'
    c = Canvas(W, H, (.070, .056, .042) if man else (.060, .062, .048))
    xx, yy = c.xx, c.yy
    cx = W / 2 + (-20 if man else 16)
    c.e(cx + 250, 880, 760, 980, (.26, .20, .11) if man else (.20, .21, .13), .8, soft=1.0)
    c.a *= (1 + (nrm(noise(H, W, seed, sx=260, octaves=5)) - .5) * .7)[..., None]
    if man:      # heavy red drape, upper left
        m = c.poly([(0, 0), (560, 0), (470, 320), (330, 720), (200, 1100), (0, 1320)], 16, 1)
        fold = .5 + .5 * np.sin(xx / 34.0 + yy / 210.0 + 2 * np.sin(yy / 300.0))
        c.a = c.a * (1 - m[..., None] * .92) + (np.array([.36, .07, .055], np.float32) * (.25 + .95 * fold ** 2)[..., None]) * m[..., None] * .92
    else:        # stone niche
        c.e(cx, 860, 640, 1060, (.14, .14, .10), .6, soft=.12)
        c.e(cx + 40, 900, 560, 980, (.055, .055, .045), .8, soft=.3)
    # body
    sh = [(cx - 640, H), (cx - 560, 1560), (cx - 400, 1290), (cx - 150, 1150), (cx + 150, 1150), (cx + 400, 1290), (cx + 560, 1560), (cx + 640, H)]
    cloth = (.050, .048, .050) if man else (.085, .036, .046)
    c.lay(c.poly(sh, 7, 2), cloth, 1.0)
    sheen = (.21, .20, .20) if man else (.30, .13, .15)
    for sg in (1, -1):
        c.e(cx + sg * 400, 1640, 80, 360, sheen, .55 if sg < 0 else .25, rot=-sg * .22, soft=1)
        c.e(cx + sg * 250, 1500, 40, 300, sheen, .35 if sg < 0 else .15, rot=-sg * .12, soft=1)
        c.e(cx + sg * 470, 1460, 120, 90, sheen, .4 if sg < 0 else .2, soft=1)
    fld = (noise(H, W, seed + 1, sx=40, sy=300, octaves=3) - .5)
    bm = c.poly(sh, 7, 2)
    c.a *= (1 + bm * fld * 1.4)[..., None]
    gold = np.array([.74, .56, .20], np.float32)
    for y in range(1290, 2040, 62):
        c.e(cx - 4, y, 15, 15, gold * .55, .95, soft=.4)
        c.e(cx - 8, y - 4, 6, 6, (.98, .86, .52), .9, soft=.6)
        if not man:
            for sg in (1, -1):
                c.e(cx - 4 + sg * 46, y, 34, 5, gold * .7, .8, soft=.5)
    if man:
        for i in range(47):
            t = i / 46
            x = cx - 330 + 660 * t
            y = 1300 + 330 * (1 - (2 * t - 1) ** 2)
            slope = math.atan2(-330 * 4 * (2 * t - 1) / 660, 1)
            c.e(x, y, 17, 10, gold * .5, .95, rot=slope, soft=.4)
            c.e(x - 3, y - 3, 9, 4, (.96, .82, .46), .85, rot=slope, soft=.7)
        c.e(cx, 1690, 50, 60, gold * .6, .98, soft=.3)
        c.e(cx, 1690, 30, 38, (.34, .04, .05), .95, soft=.4)
        c.e(cx - 12, 1672, 10, 10, (.95, .6, .5), .8)
    # collar
    if man:
        c.e(cx, 1200, 420, 170, (.012, .012, .012), .7, soft=.6)
        rx, ry, ryc = 372, 148, 1125
        dx, dy = (xx - cx) / rx, (yy - ryc) / ry
        rho = np.sqrt(dx * dx + dy * dy)
        th = np.arctan2(dy, dx)
        m = np.clip((1 + .03 * np.sin(48 * th) - rho) / .035, 0, 1)
        pleat = np.abs(np.sin(24 * th + 2.2 * rho))
        val = (.38 + .62 * pleat ** .7 * (.3 + .7 * rho)) * (.40 + .60 * np.clip((rho - .28) / .5, 0, 1))
        val *= .62 + .38 * np.clip(dy + .45, 0, 1)
        val *= 1.0 - .35 * np.clip(dx, 0, 1)
        col = val[..., None] * np.array([.88, .86, .79], np.float32)
        c.a = c.a * (1 - m[..., None]) + col * m[..., None]
    else:
        c.e(cx, 1100, 84, 120, (.66, .54, .43), .95, soft=.3)
        c.e(cx - 70, 1120, 40, 120, (.05, .045, .04), .8, soft=.9)
        c.e(cx + 30, 1130, 60, 120, (.25, .15, .10), .6, soft=.9)
        pts = [(cx - 380, 1380), (cx - 290, 1170), (cx - 120, 1060), (cx, 1150), (cx + 120, 1060), (cx + 290, 1170), (cx + 380, 1380),
               (cx + 190, 1330), (cx, 1440), (cx - 190, 1330)]
        m = c.poly(pts, 2.5, 2)
        lace = .62 + .38 * ((np.sin(xx / 5.0 + yy / 9.0) * np.sin(yy / 5.0 - xx / 9.0)) > -.2)
        e_ = ndi.distance_transform_edt(m > .5)
        lace = np.where(e_ < 26, .55 + .45 * (np.sin(e_ / 2.2) > 0) * (np.sin(xx / 7.0) * np.sin(yy / 7.0) > -.5), lace)
        val = lace * (.95 - .40 * np.clip((xx - cx) / 400, 0, 1)) * (.75 + .25 * np.clip(e_ / 60, 0, 1))
        col = val[..., None] * np.array([.86, .84, .77], np.float32)
        c.a = c.a * (1 - m[..., None]) + col * m[..., None]
        for i in range(34):                       # pearls
            t = i / 33
            x = cx - 120 + 240 * t
            y = 1150 + 78 * (1 - (2 * t - 1) ** 2)
            c.e(x, y, 8, 8, (.80, .77, .68), .95, soft=.5)
            c.e(x - 2, y - 2, 3, 3, (1, 1, .95), .9)
        c.e(cx, 1262, 10, 34, gold * .8, .95, soft=.4)
        c.e(cx, 1252, 26, 9, gold * .8, .95, soft=.4)
    # head
    fx, fy, rx, ry = cx, 800, 182, 248
    hair = np.array([.20, .16, .13] if man else [.045, .040, .038], np.float32)
    if man:
        c.e(fx + 6, 770, 236, 300, hair * .8, .96, soft=.3)
        c.e(fx - 190, 830, 24, 50, (.58, .40, .30), .85, soft=.5)
    else:
        c.e(fx, 760, 262, 330, hair, .98, soft=.16)
        c.lay(c.poly([(fx - 250, 800), (fx - 300, 1150), (fx - 150, 1230), (fx - 120, 900)], 10, 1), hair, .95)
        c.lay(c.poly([(fx + 250, 800), (fx + 300, 1150), (fx + 150, 1230), (fx + 120, 900)], 10, 1), hair, .95)
        c.e(fx, 780, 204, 262, (.50, .49, .44), .75, soft=.22)       # white coif edge
        c.e(fx + 60, 800, 190, 260, (.10, .10, .09), .55, soft=.5)
    dyn = (yy - fy) / ry
    rxe = rx * (1 - .30 * np.clip(dyn, 0, 1) ** 1.6)
    dxn = (xx - fx) / rxe
    rho = np.sqrt(dxn * dxn + dyn * dyn)
    m = np.clip((1 - rho) / .05, 0, 1)
    nz = np.sqrt(np.clip(1 - rho * rho, 0, 1))
    Lv = np.array([-.56, -.42, .72])
    Lv /= np.linalg.norm(Lv)
    lam = np.clip(dxn * Lv[0] + dyn * Lv[1] + nz * Lv[2], 0, 1) ** .85
    skin = np.array([.82, .62, .46] if man else [.88, .75, .62], np.float32)
    shd = np.array([.17, .095, .055], np.float32)
    col = shd + (skin - shd) * lam[..., None]
    c.a = c.a * (1 - m[..., None]) + col * m[..., None]
    c.e(fx - 50, 662, 90, 56, skin * 1.12, .35, soft=1)
    c.e(fx + 126, 900, 64, 160, shd * 1.1, .55, soft=1)
    c.e(fx - 92, 884, 54, 48, (.80, .40, .32), .22 if man else .16, soft=1)
    brow = hair * (.6 if man else 1.6)
    for sg, ex in ((-1, fx - 84), (1, fx + 68)):
        c.e(ex, 772, 62, 36, (.27, .16, .10), .60, soft=.8)
        c.e(ex, 730 + (2 if sg > 0 else 0), 64, 11, brow, .88, rot=-sg * .16, soft=.6)
        c.e(ex, 774, 30, 12, (.60, .54, .48), .8, soft=.5)
        c.e(ex - 5, 774, 13, 13, (.09, .06, .045), .96, soft=.4)
        c.e(ex - 10, 769, 3.6, 3.6, (.96, .93, .86), .9)
        c.e(ex, 762, 35, 6, (.13, .08, .055), .85, soft=.6)
        c.e(ex, 750, 34, 8, skin * 1.02, .30, soft=.9)
        c.e(ex, 794, 36, 9, (.36, .21, .15), .40, soft=.9)
        c.e(fx - 8 + sg * 74, 936, 9, 54, (.33, .19, .12), .42, rot=-sg * .33, soft=.9)
    c.e(fx - 8, 752, 16, 30, (.30, .18, .12), .35, soft=.9)                   # frown
    c.e(fx - 14, 832, 10, 72, skin * 1.12, .45, soft=.9)
    c.e(fx + 24, 852, 22, 74, (.28, .16, .10), .55, soft=.9)
    c.e(fx - 8, 900, 31, 25, skin * 1.05, .6, soft=.8)
    c.e(fx - 16, 892, 7, 7, (1, .9, .78), .5)
    c.e(fx - 36, 916, 11, 7, (.13, .065, .045), .85)
    c.e(fx + 18, 918, 11, 7, (.13, .065, .045), .85)
    c.e(fx - 6, 934, 50, 10, (.28, .15, .10), .5, soft=.9)
    c.e(fx - 8, 960, 52, 10, (.50, .23, .19), .62, soft=.8)
    c.e(fx - 8, 986, 44, 13, (.64, .34, .28), .62, soft=.8)
    c.e(fx - 16, 982, 16, 4, (.86, .6, .52), .4)
    c.e(fx - 8, 971, 62, 5.5, (.16, .06, .05), .92, soft=.6)
    c.e(fx - 72, 978, 11, 6, (.19, .09, .065), .65, rot=-.55)
    c.e(fx + 56, 978, 11, 6, (.19, .09, .065), .65, rot=.55)
    c.e(fx - 8, 1014, 42, 10, (.30, .17, .11), .5, soft=.9)
    if man:
        b = hair * 1.25
        c.e(fx - 50, 950, 54, 15, b, .92, rot=.26, soft=.5)
        c.e(fx + 34, 950, 54, 15, b, .92, rot=-.26, soft=.5)
        bm_ = c.poly([(fx - 150, 900), (fx - 70, 1004), (fx - 8, 1016), (fx + 54, 1004), (fx + 140, 900), (fx + 120, 1060), (fx + 44, 1140),
                      (fx - 8, 1166), (fx - 60, 1140), (fx - 126, 1060)], 9, 2)
        strands = .7 + .6 * noise(H, W, seed + 2, sx=5, sy=90, octaves=3)
        colb = (b * 1.05)[None, None, :] * (strands * (1.1 - .5 * np.clip((xx - fx) / 150, -1, 1)))[..., None]
        c.a = c.a * (1 - bm_[..., None] * .93) + colb * bm_[..., None] * .93
        c.e(fx - 8, 990, 36, 10, (.56, .30, .25), .7, soft=.8)
        c.e(fx - 8, 976, 50, 5, (.14, .06, .05), .9, soft=.6)
        hm = c.ell(fx + 6, 770, 236, 300, soft=.3) * (1 - m)
        c.a *= (1 + hm * (noise(H, W, seed + 3, sx=6, sy=70, octaves=3) - .5) * 1.2)[..., None]
        c.e(fx - 40, 590, 150, 46, hair * .9, .55, soft=.9)         # receding hairline
    else:
        c.e(fx, 566, 190, 60, hair, .9, soft=.5)
        c.e(fx, 600, 170, 20, (.62, .60, .54), .7, soft=.6)
    c.a = ndi.gaussian_filter(c.a, (1.8, 1.8, 0))
    # inscription
    im = to_img(c.a)
    ov = Image.new('RGBA', im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = font(40, 'pala.ttf')
    lines = ('ÆTATIS SUÆ 57', 'ANNO DNI 1611') if man else ('ÆTATIS SUÆ 49', 'ANNO DNI 1634')
    for i, t in enumerate(lines):
        d.text((W - 150, 190 + i * 56), t, font=f, fill=(170, 130, 60, 150), anchor='rm')
    im = Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB')
    save(age_painting(arr(im), seed + 50, cell=22), name + '.png')


def landscape(seed, name):
    W, H = 2048, 1365
    c = Canvas(W, H, (0, 0, 0))
    xx, yy = c.xx, c.yy
    hz = H * .66
    t = np.clip(yy / hz, 0, 1)
    stops = [0, .45, .78, .93, 1.0]
    cols = np.array([[.07, .11, .21], [.20, .24, .36], [.52, .40, .40], [.90, .56, .30], [1.0, .74, .34]], np.float32)
    for k in range(3):
        c.a[..., k] = np.interp(t, stops, cols[:, k])
    c.e(1500, hz + 30, 700, 260, (1.0, .74, .36), .5, soft=1)         # afterglow behind the crag
    c.e(330, 230, 34, 34, (.93, .91, .80), .95, soft=.25)
    c.e(330, 230, 190, 190, (.55, .55, .50), .16, soft=1)
    n = nrm(noise(H, W, seed, sx=560, sy=130, octaves=5))
    cm = np.clip((n - .46) * 3.2, 0, 1) * np.clip(1.25 - yy / hz, 0, 1)
    lit = np.clip((np.roll(n, -16, 0) - n) * 7, 0, 1) * np.clip(yy / hz, 0, 1) ** 1.5
    cc = np.array([.10, .10, .15], np.float32) + lit[..., None] * np.array([.80, .40, .18], np.float32) + \
        (np.clip(yy / hz, 0, 1) ** 3)[..., None] * np.array([.25, .12, .08], np.float32)
    c.a = c.a * (1 - cm[..., None] * .92) + cc * cm[..., None] * .92
    for i in range(3):
        ridge = H * (.55 + .055 * i) - (110 - 22 * i) * nrm(noise(2, W, seed + 10 + i, sx=260 / (i + 1), octaves=5))[0]
        m = np.clip((yy - ridge[None, :]) / 2, 0, 1)
        colr = np.array([.40, .31, .34], np.float32) * (1 - i / 2.4) + np.array([.07, .07, .09], np.float32) * (i / 2.4)
        hazev = np.clip(1 - (yy - ridge[None, :]) / 240, 0, 1)[..., None]
        c.a = c.a * (1 - m[..., None]) + (colr + hazev * np.array([.16, .09, .05], np.float32)) * m[..., None]
    # crag
    x0 = 1180.0
    xs = np.arange(W, dtype=np.float32)
    n1 = nrm(noise(2, W, seed + 20, sx=110, octaves=5))[0]
    prof = 640 * np.exp(-((xs - x0) / 300) ** 2) ** .8 + 230 * np.exp(-((xs - x0 - 250) / 520) ** 2) + \
        150 * np.exp(-((xs - x0 + 380) / 300) ** 2) + 90 * (n1 - .5)
    peak = prof[int(x0)]
    prof = np.minimum(prof, peak - 26 + 10 * (n1 - .5))
    top = H * .92 - prof
    rm = np.clip((yy - top[None, :]) / 2, 0, 1)
    rn = nrm(noise(H, W, seed + 21, sx=70, sy=150, octaves=5))
    gx = np.gradient(ndi.gaussian_filter(rn, 2), axis=1)
    litr = np.clip(-gx * 60, 0, 1)
    strata = noise(H, W, seed + 22, sx=12, sy=200, octaves=3)
    rc = np.array([.085, .072, .066], np.float32) * (.45 + 1.1 * rn * strata * 2)[..., None] + \
        litr[..., None] * np.array([.50, .28, .13], np.float32) * (.75 * np.clip(1.3 - (yy - top[None, :]) / 500, 0, 1))[..., None]
    # castle
    yp = float(top[int(x0)])
    ly = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ly)
    wl = Image.new('L', (W, H), 0)
    dw = ImageDraw.Draw(wl)
    r = rng(seed + 30)
    dk, lt, roof, rlt = (38, 33, 31), (120, 78, 50), (22, 22, 28), (86, 54, 40)

    def block(xo, w, h, cone=0.0, cren=True, win=0):
        xa, xb, yt = x0 + xo - w / 2, x0 + xo + w / 2, yp - h
        d.rectangle([xa, yt, xb, yp + 500], fill=dk)
        d.rectangle([xa, yt, xa + w * .28, yp + 500], fill=lt)
        d.rectangle([xa + w * .28, yt, xa + w * .42, yp + 500], fill=mixc(lt, dk, .6))
        if cone:
            d.polygon([(xa - 6, yt), ((xa + xb) / 2, yt - cone), (xb + 6, yt)], fill=roof)
            d.polygon([(xa - 6, yt), ((xa + xb) / 2, yt - cone), (xa + w * .3, yt)], fill=rlt)
            d.line([((xa + xb) / 2, yt - cone), ((xa + xb) / 2, yt - cone - 22)], fill=roof, width=2)
        elif cren:
            for xm in np.arange(xa, xb - 4, 14):
                d.rectangle([xm, yt - 9, xm + 8, yt], fill=lt if xm < xa + w * .28 else dk)
        for _ in range(win):
            wx, wy = r.uniform(xa + w * .45, xb - 8), r.uniform(yt + 18, yp - 20)
            dw.rectangle([wx, wy, wx + 5, wy + 11], fill=255)
        for _ in range(int(h / 30)):
            wx, wy = r.uniform(xa + 6, xb - 8), r.uniform(yt + 14, yp)
            d.rectangle([wx, wy, wx + 3, wy + 9], fill=(16, 14, 14))

    block(-20, 430, 80, win=2)            # curtain wall
    block(240, 60, 130, cren=True)
    block(-215, 70, 150, cone=70, win=1)
    block(-30, 170, 210, win=3)           # keep
    block(-125, 58, 260, cone=86, win=1)
    block(70, 76, 350, cone=120, win=2)   # great tower
    block(150, 46, 190, cone=60)
    block(10, 40, 250, cren=True)
    cas = arr(ly.filter(__import__('PIL.ImageFilter', fromlist=['x']).GaussianBlur(.8)))
    c.a = c.a * (1 - cas[..., 3:4]) + cas[..., :3] * cas[..., 3:4]
    c.a = c.a * (1 - rm[..., None]) + rc * rm[..., None]
    wm = arr(wl) * (1 - rm)
    c.a += ndi.gaussian_filter(wm, 1.0)[..., None] * np.array([1.0, .72, .28], np.float32) * 1.2
    c.a += ndi.gaussian_filter(wm, 9)[..., None] * np.array([1.0, .55, .15], np.float32) * 2.2
    # mist, foreground, firs
    mist = nrm(noise(H, W, seed + 40, sx=500, sy=50, octaves=4)) * np.clip(1 - np.abs(yy - H * .74) / 150, 0, 1)
    c.lay(mist, (.50, .38, .34), .55)
    fr = H * .86 - 70 * nrm(noise(2, W, seed + 41, sx=400, octaves=4))[0] - 120 * np.clip((500 - xs) / 500, 0, 1) ** 1.5
    fm = np.clip((yy - fr[None, :]) / 2, 0, 1)
    fn_ = nrm(noise(H, W, seed + 42, sx=40, octaves=4))
    c.a = c.a * (1 - fm[..., None]) + (np.array([.045, .05, .038], np.float32) * (.5 + fn_)[..., None]) * fm[..., None]
    path = c.poly([(900, H), (1010, H), (880, 1270), (960, 1215), (900, 1190), (860, 1260), (760, 1330)], 5, 2) * fm
    c.lay(path, (.30, .22, .17), .6)
    tl = Image.new('L', (W, H), 0)
    dt = ImageDraw.Draw(tl)
    for _ in range(110):
        x = r.uniform(-20, W + 20)
        big = (x < 520 or x > 1820)
        hgt = r.uniform(90, 200) * (2.2 if big else 1.0)
        yb = float(fr[int(np.clip(x, 0, W - 1))]) + r.uniform(10, 120 if not big else 220)
        wd = hgt * .22
        for k in range(7):
            f = k / 7
            yk = yb - hgt * f
            wk = wd * (1 - f) + 3
            dt.polygon([(x - wk, yk), (x + r.uniform(-3, 3), yk - hgt * .26), (x + wk, yk)], fill=255)
        dt.rectangle([x - 2, yb, x + 2, yb + 12], fill=255)
    tm = ndi.gaussian_filter(arr(tl), .8)
    tn = nrm(noise(H, W, seed + 43, sx=8, octaves=3))
    c.a = c.a * (1 - tm[..., None]) + (np.array([.028, .045, .034], np.float32) * (.5 + 1.0 * tn)[..., None]) * tm[..., None]
    for _ in range(9):                       # rooks about the towers
        bx, by = r.uniform(x0 - 260, x0 + 380), r.uniform(yp - 460, yp - 230)
        s_ = r.uniform(5, 10)
        c.e(bx - s_, by, s_, 2.2, (.03, .03, .03), .9, rot=.4)
        c.e(bx + s_, by, s_, 2.2, (.03, .03, .03), .9, rot=-.4)
    c.a = ndi.gaussian_filter(c.a, (1.1, 1.1, 0))
    save(age_painting(c.a * 1.25, seed + 50, cell=24, varnish=.6, crack=.8), name + '.png')


if __name__ == '__main__':
    jobs = dict(man=lambda: portrait('man', 1001, 'painting_01_ancestor_baron'), lady=lambda: portrait('lady', 1002, 'painting_02_ancestor_lady'),
                land=lambda: landscape(1003, 'painting_03_castle_at_dusk'))
    for k in (sys.argv[1:] or jobs):
        jobs[k]()
