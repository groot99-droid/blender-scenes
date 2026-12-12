"""Great millefleurs tapestry (4096x2458) and three 2048x2048 hangings."""
import sys
from castle_lib import *


def ground(W, H, seed, c0=(20, 48, 46), c1=(30, 62, 44), c2=(22, 38, 62)):
    n1 = nrm(noise(H, W, seed, sx=520, octaves=4))[..., None]
    n2 = nrm(noise(H, W, seed + 1, sx=240, octaves=3))[..., None]
    a = f3(c0) * (1 - n1) + f3(c1) * n1
    a = a * (1 - .5 * n2) + f3(c2) * .5 * n2
    return to_img(a)


def scatter(d, r, x0, y0, x1, y1, step, s, kinds=None, skip=None):
    pts = []
    for j, y in enumerate(np.arange(y0 + step * .5, y1, step * .6)):
        for x in np.arange(x0, x1 + step, step):
            pts.append((x + r.uniform(-.42, .42) * step + (step / 2 if j % 2 else 0), y + r.uniform(-.28, .28) * step))
    pts.sort(key=lambda p: p[1])
    for (x, y) in pts:
        if skip and skip(x, y):
            continue
        k = None if kinds is None else int(kinds[int(r.integers(0, len(kinds)))])
        plant(d, r, x, y, s * r.uniform(.8, 1.2), k)


def spr(im, fn, cx, cy, scale, k=3.0, rot=0, flip=False, **kw):
    t = Tile(int(scale * k), scale, rot=rot, flip=flip)
    fn(t, **kw)
    paste(im, t.shaded(), cx, cy)


def castle(t):
    stone, roof, dk = (208, 196, 166), (156, 62, 48), (74, 62, 52)
    t.poly([(-.95, .6), (-.95, .08), (.95, .08), (.95, .6)], stone)
    for x in np.arange(-.95, .9, .2):
        t.poly([(x, .08), (x, -.03), (x + .1, -.03), (x + .1, .08)], stone)
    for (x, w, top) in ((-.75, .30, -.40), (0, .46, -.66), (.75, .30, -.30), (-.36, .2, -.2), (.38, .2, -.12)):
        t.poly([(x - w / 2, .6), (x - w / 2, top), (x + w / 2, top), (x + w / 2, .6)], stone)
        t.poly([(x - w / 2 - .05, top), (x, top - .5 * w * 2), (x + w / 2 + .05, top)], roof)
        t.dline((x, top + .12), (x, top + .28), .035, dk)
        t.dline((x - w / 2, top + .02), (x + w / 2, top + .02), .02, dk)
        t.tline((x, top - w), (x, top - w - .14), .015, .015, dk)
        t.poly([(x, top - w - .14), (x + .12, top - w - .10), (x, top - w - .06)], (196, 160, 62))
    for y in np.arange(.16, .6, .09):
        t.dline((-.95, y), (.95, y), .008, (150, 138, 112))
    t.dpoly([(-.1, .6), (-.1, .36), (.1, .36), (.1, .6)], dk)
    t.dot((0, .36), .1, dk)


def fence(d, cx, cy, rx, ry, hgt, front):
    n = 60
    angs = [2 * math.pi * (i + .5) / n for i in range(n)]
    angs = [a for a in angs if (math.sin(a) > 0) == front]
    angs.sort(key=lambda a: math.sin(a))
    for i, a in enumerate(angs):
        x, y = cx + rx * math.cos(a), cy + ry * math.sin(a)
        w = rx * 2 * math.pi / n * .40 * (.45 + .55 * abs(math.sin(a)))
        wood = (182, 146, 88) if (int(a * n / 6.283) % 2) else (150, 114, 66)
        if not front:
            wood = shade(wood, .78)
        d.polygon([(x - w, y), (x - w, y - hgt + w), (x, y - hgt - w * .7), (x + w, y - hgt + w), (x + w, y)], fill=wood,
                  outline=(46, 32, 22))
        d.line([(x - w * .35, y - 4), (x - w * .35, y - hgt + w)], fill=shade(wood, 1.25), width=3)
        d.line([(x + w * .45, y - 4), (x + w * .45, y - hgt + w)], fill=shade(wood, .7), width=3)
    lo, hi = (0, math.pi) if front else (math.pi, 2 * math.pi)
    for f in (.30, .74):
        pts = [(cx + rx * math.cos(a), cy + ry * math.sin(a) - hgt * f) for a in np.linspace(lo, hi, 60)]
        d.line(pts, fill=(60, 40, 24), width=18)
        d.line(pts, fill=(196, 158, 98) if front else (150, 118, 72), width=9)


def great():
    W, H, B = 4096, 2458, 230
    seed = 500
    r = rng(seed)
    im = ground(W, H, seed)
    d = ImageDraw.Draw(im)
    scatter(d, r, B, B, W - B, H - B + 80, 135, 1.0)
    # distant castle on a rise
    d.ellipse([720, 560, 1420, 760], fill=(44, 82, 52), outline=(20, 36, 28))
    scatter(d, r, 760, 600, 1380, 760, 90, .5)
    spr(im, castle, 1070, 470, 250, k=2.8)
    trees = [(600, 1600, 1220, 'oak'), (1500, 1250, 900, 'orange'), (2740, 1240, 920, 'apple'),
             (3500, 1620, 1240, 'pear')]
    for (x, y, h, k) in trees:
        tree(d, r, x, y, h, k)
        scatter(d, r, x - 130, y - 40, x + 130, y + 50, 80, .6)
    # birds in the trees and sky
    for (x, y, s, fl, c) in ((520, 560, 70, False, (74, 104, 146)), (1650, 520, 60, True, (160, 48, 42)),
                             (2600, 480, 64, False, (204, 168, 70)), (3620, 560, 72, True, (74, 104, 146)),
                             (3080, 330, 56, True, (226, 214, 184)), (2100, 300, 56, False, (116, 76, 116))):
        spr(im, bird, x, y, s, k=2.4, flip=fl, col=c)
    # mid-ground animals
    spr(im, quadruped, 1040, 1060, 300, rot=-14, kind='stag', pose='run')
    spr(im, quadruped, 330, 1010, 200, rot=-8, kind='hound', pose='run')
    spr(im, quadruped, 3080, 1560, 280, flip=True, kind='doe', pose='stand', head_down=False)
    spr(im, quadruped, 3120, 1010, 240, flip=True, kind='stag', pose='walk')
    spr(im, quadruped, 2420, 1060, 150, kind='fox', pose='walk', flip=True)
    # the enclosure with the unicorn under the pomegranate tree
    ex, ey, rx, ry = 2048, 1760, 620, 215
    d.ellipse([ex - rx, ey - ry, ex + rx, ey + ry], fill=(40, 78, 50), outline=(18, 34, 26))
    scatter(d, r, ex - rx + 60, ey - ry + 40, ex + rx - 60, ey + ry - 20, 95, .62,
            skip=lambda x, y: ((x - ex) / (rx - 50)) ** 2 + ((y - ey) / (ry - 30)) ** 2 > 1)
    fence(d, ex, ey, rx, ry, 180, False)
    tree(d, r, ex + 40, ey - 40, 1320, 'pome')
    spr(im, quadruped, ex - 60, ey - 95, 420, kind='unicorn', pose='lie', flip=True)
    fence(d, ex, ey, rx, ry, 150, True)
    # foreground: hunters, hounds, lady, rabbits
    spr(im, human, 480, 1850, 250, kind='spear')
    spr(im, quadruped, 860, 2020, 210, kind='hound', pose='run')
    spr(im, quadruped, 1220, 1930, 200, kind='hound', pose='walk', body=(176, 150, 110))
    spr(im, human, 3330, 1900, 240, kind='horn', flip=True, tunic=(44, 70, 110), hose=(150, 44, 38), hat=(150, 44, 38))
    spr(im, human, 3690, 1890, 240, kind='lady', flip=True, tunic=(116, 76, 116), hose=(196, 160, 62), hat=(150, 44, 38))
    spr(im, quadruped, 2900, 2080, 170, kind='hound', pose='stand', flip=True)
    for (x, y, s, fl) in ((1560, 2110, 70, False), (2560, 2130, 64, True), (300, 1640, 60, False), (1840, 1130, 56, True),
                          (3380, 880, 56, False), (980, 1500, 60, True), (2240, 880, 50, False)):
        spr(im, rabbit, x, y, s, k=2.4, flip=fl, col=(214, 196, 160) if int(x) % 2 else (176, 140, 100))
    for (x, y, fl) in ((1380, 1640, False), (2700, 1760, True), (700, 2160, True)):
        spr(im, bird, x, y, 62, k=2.4, flip=fl, col=(160, 48, 42) if fl else (226, 214, 184), breast=(204, 168, 70))
    frame_border(im, B, seed + 50)
    a = tapestry_finish(arr(im), seed + 90, rib=3, weft=2)
    save(a, 'tapestry_great_unicorn_hunt.png')


def motto_strip(text, L=1320, hh=150):
    pad = 90
    im = Image.new('RGBA', (L + 160, hh + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    iv, dk = (226, 212, 178), (40, 28, 24)
    x0, x1, y0, y1 = 80, 80 + L, pad, pad + hh
    for sg, xe in ((-1, x0), (1, x1)):   # folded ends behind
        d.polygon([(xe, y0 + 34), (xe + sg * 74, y0 + 46), (xe + sg * 44, y0 + 46 + hh / 2), (xe + sg * 74, y1 + 46),
                   (xe, y1 + 34)], fill=(168, 150, 118), outline=dk)
        d.polygon([(xe, y1), (xe, y1 + 34), (xe - sg * 40, y1)], fill=(110, 96, 72), outline=dk)
    d.rectangle([x0, y0, x1, y1], fill=iv, outline=dk, width=5)
    d.line([(x0 + 8, y0 + 12), (x1 - 8, y0 + 12)], fill=(150, 44, 38), width=5)
    d.line([(x0 + 8, y1 - 12), (x1 - 8, y1 - 12)], fill=(150, 44, 38), width=5)
    f = font(84)
    tw = sum(d.textlength(ch, font=f) for ch in text) + 12 * (len(text) - 1)
    x = (x0 + x1) / 2 - tw / 2
    for ch in text:
        d.text((x, (y0 + y1) / 2 - 2), ch, font=f, fill=(52, 26, 24), anchor='lm')
        x += d.textlength(ch, font=f) + 12
    a = np.asarray(im).copy()
    wd = a.shape[1]
    for xx in range(wd):
        dy = int(round(-46 * math.cos(math.pi * (xx / wd - .5) * 1.0) + 28 + 12 * math.sin(xx / wd * 6.283 * 2)))
        a[:, xx] = np.roll(a[:, xx], dy, axis=0)
    return Image.fromarray(a, 'RGBA')


def achievement():
    W = H = 2048
    B = 150
    seed = 600
    r = rng(seed)
    im = ground(W, H, seed, c0=(104, 36, 32), c1=(124, 46, 36), c2=(78, 30, 40))
    d = ImageDraw.Draw(im)
    scatter(d, r, B, B, W - B, H - B + 60, 118, .58)
    cx, cy, S = W / 2, 1010, 560
    woad, ivory, gold = (44, 70, 110), (226, 212, 178), (190, 148, 60)
    t = Tile(1900, S)
    fr = [[(.16, -.66), (.52, -.92), (.98, -.80), (1.14, -.46), (.92, -.26), (.76, -.40)],
          [(.20, -.52), (.62, -.50), (1.04, -.16), (1.16, .26), (.92, .44), (.80, .24)],
          [(.22, -.40), (.58, -.14), (.78, .32), (1.02, .70), (1.30, .66), (1.34, .44)],
          [(.20, -.30), (.50, .10), (.62, .56), (.60, .94), (.84, 1.14), (1.02, .98)],
          [(.14, -.72), (.30, -1.10), (.66, -1.26), (.90, -1.08), (.80, -.90)]]
    for sg in (1, -1):
        for layer in (0, 1):
            for f in fr:
                p = [(x * sg * .9, y * .92) for x, y in f]
                q = chaikin(p, 3, closed=False)
                n = len(q)
                if layer == 0:
                    t.path(p, .32, .06, woad, 3)
                for i in range(2, n - 1, 3):       # acanthus lobes along each frond
                    dx, dy = q[i + 1][0] - q[i][0], q[i + 1][1] - q[i][1]
                    L = math.hypot(dx, dy) or 1
                    dx, dy = dx / L, dy / L
                    w = .30 * (1 - .6 * i / n)
                    for sd in (1, -1):
                        tip = (q[i][0] + (dx * .75 - dy * sd) * w, q[i][1] + (dy * .75 + dx * sd) * w)
                        if layer == 0:
                            t.tline(tuple(q[i]), tip, .15 * (1 - .5 * i / n), .012, woad if sd * sg > 0 else (150, 44, 38))
                        else:
                            mid = ((q[i][0] + tip[0]) / 2, (q[i][1] + tip[1]) / 2)
                            t.dline(tuple(q[i]), mid, .022, ivory)
                if layer == 1:
                    for i in range(n - 1):
                        w = .085 * (1 - i / n) + .012
                        t.d.line([t.P(q[i]), t.P(q[i + 1])], fill=ivory, width=max(2, int(w * t.k)))
    # helm
    steel = (156, 162, 168)
    t.poly([(-.21, -.34), (-.24, -.62), (-.14, -.82), (.0, -.88), (.14, -.82), (.24, -.62), (.21, -.34), (.30, -.26),
            (-.30, -.26)], steel, 1)
    t.dpoly([(-.20, -.64), (.20, -.64), (.19, -.58), (-.19, -.58)], (26, 24, 26))
    t.dline((0, -.86), (0, -.34), .02, (96, 100, 108))
    t.dline((-.06, -.86), (-.06, -.34), .012, (214, 218, 222))
    for y in (-.5, -.44):
        for x in (-.12, -.07, .07, .12):
            t.dot((x, y), .012, (30, 28, 30))
    t.dline((-.29, -.28), (.29, -.28), .03, gold)
    for i in range(7):                      # torse
        x = -.24 + i * .07
        t.poly([(x, -.86), (x + .07, -.92), (x + .09, -.86), (x + .02, -.80)], ivory if i % 2 else woad)
    paste(im, t.shaded(rad=14), cx, cy)
    paste(im, charge_tile('eagle', 330, gold, shade(gold, .4)).shaded(), cx, cy - S * 1.16)
    # shield
    t = Tile(1100, S)
    sh = [(-.46, -.24), (.46, -.24), (.46, .22), (.34, .52), (0, .80), (-.34, .52), (-.46, .22)]
    t.poly([(x * 1.07, y * 1.06 + .012) for x, y in sh], gold, 1)
    t.poly(sh, ivory, 1)
    t.dpoly([(-.6, -.3), (0, -.3), (0, .19), (-.6, .19)], (150, 44, 38))
    t.dpoly([(0, .19), (.6, .19), (.6, .9), (0, .9)], (150, 44, 38))
    t.dline((0, -.25), (0, .8), .014, (60, 40, 26))
    t.dline((-.46, .19), (.46, .19), .014, (60, 40, 26))
    for i in np.arange(-.44, .46, .08):     # diapering strokes on the ivory quarters
        t.dline((i, -.22), (i + .04, -.18), .006, (190, 176, 140))
    stile = t.shaded(rad=22)
    paste(im, stile, cx, cy)
    for (name, col, ox, oy, sz, fl) in (('lion', gold, -.23, -.02, 210, False), ('eagle', (34, 30, 32), .23, -.02, 200, False),
                                        ('eagle', (34, 30, 32), -.17, .40, 170, False), ('lion', gold, .17, .40, 170, False)):
        paste(im, charge_tile(name, sz, col, shade(col, .45) if col == gold else (120, 110, 100)).shaded(),
              cx + ox * S, cy + oy * S)
    ms = motto_strip('E TENEBRIS LUX')
    im.paste(ms, (int(cx - ms.width / 2), 1570), ms)
    frame_border(im, B, seed + 50, names=('tower', 'fleur', 'stag', 'keys'), ground=(30, 44, 70), guard=(26, 26, 30))
    save(tapestry_finish(arr(im), seed + 90), 'tapestry_achievement.png')


def tree_of_life():
    W = H = 2048
    B = 150
    seed = 700
    r = rng(seed)
    im = ground(W, H, seed, c0=(198, 178, 134), c1=(210, 192, 150), c2=(170, 156, 122))
    d = ImageDraw.Draw(im)
    cx = W / 2
    # faint trellis on the pale ground
    for k in range(-40, 60):
        d.line([(k * 70, B), (k * 70 + H, H)], fill=(184, 164, 122), width=2)
        d.line([(k * 70, B), (k * 70 - H, H)], fill=(184, 164, 122), width=2)
    base = H - B - 120
    hill = [(B, H - B)] + [(x, base + 60 - 150 * math.exp(-((x - cx) / 520.0) ** 2) + 14 * math.sin(x / 60.0))
                           for x in range(B, W - B + 1, 20)] + [(W - B, H - B)]
    d.polygon(hill, fill=(44, 80, 54), outline=(20, 36, 28))
    scatter(d, r, B, base - 40, W - B, H - B + 50, 92, .55,
            skip=lambda x, y: y < base + 70 - 150 * math.exp(-((x - cx) / 520.0) ** 2))
    stems, leaves, flowers, perches = [], [], [], []
    wood, wood_d = (96, 58, 40), (44, 26, 20)
    LC = [(52, 92, 60), (74, 112, 66), (58, 96, 104), (44, 74, 104), (104, 130, 72), (120, 100, 52)]

    def branch(rr, x, y, ang, L, w, depth, side):
        n = max(6, int(L / 12))
        curv = side * rr.uniform(.030, .048) * (1.25 if depth < 2 else 1.0)
        a = ang
        pts = []
        for i in range(n):
            pts.append((x, y, w * (1 - .75 * i / n)))
            x += 12 * math.sin(a)
            y -= 12 * math.cos(a)
            a += curv * (.6 + 2.2 * (i / n) ** 1.5)
            if i % 6 == 3 and i < n - 3:
                sd = 1 if (i // 6) % 2 else -1
                leaves.append((x, y, a + sd * rr.uniform(.9, 1.4), rr.uniform(70, 120) * (.6 + .4 * w / 30),
                               LC[int(rr.integers(0, len(LC)))], sd))
            if depth > 0 and i in (int(n * .30), int(n * .58)):
                branch(rr, x, y, a - side * rr.uniform(.9, 1.3), L * .58, w * .55, depth - 1, -side)
        stems.append(pts)
        flowers.append((x, y, int(rr.integers(0, 4)), w))
        if depth == 1:
            perches.append((x, y))

    trunk = []
    for i in range(0, 110):
        f = i / 109
        trunk.append((cx + 46 * math.sin(f * 7.5) * (1 - f * .3), base - 40 - f * (base - B - 330), 62 * (1 - .72 * f)))
    stems.append(trunk)
    for k, f in enumerate((.16, .34, .52, .70, .86)):
        tx, ty, tw = trunk[int(f * 109)]
        L = 760 * (1 - .52 * f)
        for sg in (1, -1):
            rr = rng(seed + 10 + k)
            branch(rr, tx, ty, sg * (1.05 - .25 * f) if sg > 0 else -(1.05 - .25 * f), L, tw * .62, 2, sg * -1 if k % 2 else sg)
    branch(rng(seed + 30), trunk[-1][0], trunk[-1][1], .1, 300, 18, 1, 1)
    branch(rng(seed + 31), trunk[-1][0], trunk[-1][1], -.3, 260, 16, 1, -1)
    for pts in stems:
        for (colr, k) in ((wood_d, 1.0), (wood, .68), (shade(wood, 1.4), .22)):
            for i in range(len(pts) - 1):
                d.line([pts[i][:2], pts[i + 1][:2]], fill=colr, width=max(2, int(pts[i][2] * k)))
            if k == 1.0:
                for p in pts[::2]:
                    R = p[2] * .5
                    d.ellipse([p[0] - R, p[1] - R, p[0] + R, p[1] + R], fill=colr)
    for (x, y, a, L, c, sd) in leaves:
        leaf(d, x, y, a, L, L * .26, c, bend=.25 * sd, n=9)
        leaf(d, x, y, a + .05, L * .7, L * .10, shade(c, 1.28), bend=.25 * sd, outline=None, rib=False, n=7)
    for (x, y, kind, w) in flowers:
        s = .8 + w / 40
        if kind == 0:
            rosette(d, x, y, 46 * s, (160, 48, 42), n=6)
            rosette(d, x, y, 24 * s, (206, 138, 124), n=6, rot=.5)
        elif kind == 1:
            R = 36 * s
            c = (176, 70, 48)
            d.ellipse([x - R, y - R, x + R, y + R], fill=c, outline=shade(c, .45))
            d.polygon([(x - R * .4, y - R * .9), (x - R * .55, y - R * 1.6), (x, y - R * 1.2), (x + R * .55, y - R * 1.6),
                       (x + R * .4, y - R * .9)], fill=(204, 168, 70), outline=(90, 60, 30))
            d.ellipse([x - R * .45, y - R * .55, x + R * .45, y + R * .6], fill=(228, 196, 156))
            for i in range(9):
                berry(d, x + ((i % 3) - 1) * R * .26, y + ((i // 3) - 1) * R * .3, R * .11, (150, 40, 40))
        elif kind == 2:
            daisy(d, x, y, 44 * s, (204, 168, 70), cen=(120, 60, 40), n=14)
            rosette(d, x, y, 18 * s, (226, 214, 184), cen=(120, 60, 40))
        else:
            for a in (-.7, .7, -.35, .35, 0):
                leaf(d, x, y + 20, a, 80 * s, 20 * s, (74, 104, 146) if abs(a) > .2 else (128, 156, 178),
                     outline=(24, 36, 60))
            d.ellipse([x - 12 * s, y + 6, x + 12 * s, y + 34], fill=(204, 168, 70), outline=(90, 60, 30))
    cols = [(74, 104, 146), (160, 48, 42), (204, 168, 70), (116, 76, 116)]
    for i, (x, y) in enumerate(perches[::2][:8]):
        spr(im, bird, x, y - 44, 54, k=2.4, flip=(x > cx), col=cols[i % 4])
    spr(im, quadruped, cx - 420, base - 92, 210, kind='stag', pose='stand')
    spr(im, quadruped, cx + 420, base - 86, 200, kind='doe', pose='stand', flip=True)
    spr(im, rabbit, cx - 700, base + 50, 58, k=2.4)
    spr(im, rabbit, cx + 690, base + 60, 58, k=2.4, flip=True, col=(176, 140, 100))
    frame_border(im, B, seed + 50, names=('fleur', 'stag', 'eagle', 'tower'), ground=(34, 62, 50), guard=(60, 30, 28))
    save(tapestry_finish(arr(im), seed + 90), 'tapestry_tree_of_life.png')


def diaper():
    W = H = 2048
    B = 150
    seed = 800
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    a_, b_ = 292.0, 380.0
    u, v = (xx - W / 2) / a_, (yy - H / 2) / b_
    p, q = u + v, u - v
    ip, iq = np.floor(p), np.floor(q)
    chk = ((ip + iq) % 2)[..., None]
    n1 = nrm(noise(H, W, seed, sx=300, octaves=4))[..., None]
    img = np.where(chk > 0, f3((40, 64, 104)), f3((140, 44, 38))) * (.86 + .28 * n1)
    fp, fq = np.abs(p - np.round(p)), np.abs(q - np.round(q))
    # small tone-on-tone sprig pattern inside the lozenges
    sp = (np.sin(xx / 9.0) * np.sin(yy / 9.0) > .55)[..., None]
    img = img * np.where(sp, 1.14, 1.0)
    band = (fp < .05) | (fq < .05)
    core = (fp < .016) | (fq < .016)
    rope = .7 + .3 * np.sin((xx + yy) / 3.0)
    gold = f3((186, 146, 62))
    img = np.where(band[..., None], gold * rope[..., None], img)
    img = np.where(core[..., None], f3((96, 60, 30)) + 0 * img, img)
    edge = ((fp > .05) & (fp < .062)) | ((fq > .05) & (fq < .062))
    img = np.where(edge[..., None], f3((30, 24, 24)) + 0 * img, img)
    im = to_img(img)
    d = ImageDraw.Draw(im)
    gold_i = (190, 150, 62)
    tiles = {
        'fleur': charge_tile('fleur', 190, gold_i, shade(gold_i, .4)).shaded(),
        'lion': charge_tile('lion', 210, (226, 212, 178), (90, 70, 50)).shaded(),
        'tower': charge_tile('tower', 180, (226, 212, 178), (90, 70, 50)).shaded(),
    }
    for i in range(-10, 11):
        for j in range(-10, 11):
            pc, qc = i + .5, j + .5
            x = W / 2 + a_ * (pc + qc) / 2
            y = H / 2 + b_ * (pc - qc) / 2
            if not (B - 100 < x < W - B + 100 and B - 100 < y < H - B + 100):
                continue
            if (i + j) % 2:
                paste(im, tiles['fleur'], x, y)
            else:
                paste(im, tiles['lion' if (i - j) % 4 == 0 else 'tower'], x, y)
            xc, yc = W / 2 + a_ * (i + j) / 2, H / 2 + b_ * (i - j) / 2
            rosette(d, xc, yc, 30, (226, 212, 178), cen=(150, 44, 38), n=4, rot=.785)
    frame_border(im, B, seed + 50, names=('lion', 'fleur', 'fleur', 'lion'), ground=(36, 70, 48), guard=(28, 26, 30))
    save(tapestry_finish(arr(im), seed + 90), 'tapestry_diaper.png')


if __name__ == '__main__':
    jobs = dict(great=great, achievement=achievement, tree=tree_of_life, diaper=diaper)
    for k in (sys.argv[1:] or jobs):
        jobs[k]()
