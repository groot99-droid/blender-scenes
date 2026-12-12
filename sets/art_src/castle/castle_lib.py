"""Shared helpers for the procedural castle artwork (banners, tapestries, glass, paintings).
Pure PIL + numpy + scipy. All randomness is seeded."""
import os, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, '..', '..', 'art', 'castle'))
os.makedirs(OUT, exist_ok=True)
Image.MAX_IMAGE_PIXELS = None

PAL = dict(madder=(150, 44, 38), woad=(44, 70, 110), weld=(196, 160, 62), green=(46, 84, 54),
           black=(30, 28, 30), ivory=(222, 208, 174), gold=(184, 142, 58))


def rng(seed):
    return np.random.default_rng(seed)


def f3(c):
    return np.array(c, np.float32) / 255.0


def arr(img):
    return np.asarray(img).astype(np.float32) / 255.0


def to_img(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))


def font(size, name='palab.ttf'):
    for n in (name, 'palab.ttf', 'georgiab.ttf', 'timesbd.ttf'):
        try:
            return ImageFont.truetype(os.path.join('C:/Windows/Fonts', n), size)
        except Exception:
            pass
    return ImageFont.load_default()


def noise(h, w, seed, sx=64, sy=None, octaves=4, persist=0.5):
    """Value-noise fbm in 0..1 (centred on 0.5). sx/sy = feature size in px."""
    sy = sy or sx
    r = rng(seed)
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for _ in range(octaves):
        gw = max(2, int(w / sx) + 2)
        gh = max(2, int(h / sy) + 2)
        g = r.random((gh, gw)).astype(np.float32)
        im = Image.fromarray(g, mode='F').resize((w, h), Image.BICUBIC)
        out += np.asarray(im) * amp
        tot += amp
        amp *= persist
        sx = max(1.0, sx / 2)
        sy = max(1.0, sy / 2)
    return out / tot


def nrm(a):
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def chaikin(pts, n=2, closed=True):
    p = np.asarray(pts, float)
    for _ in range(n):
        if closed:
            a, q = p, np.roll(p, -1, 0)
        else:
            a, q = p[:-1], p[1:]
        Q = 0.75 * a + 0.25 * q
        R = 0.25 * a + 0.75 * q
        new = np.empty((len(Q) * 2, 2))
        new[0::2] = Q
        new[1::2] = R
        if not closed:
            new = np.vstack([p[:1], new, p[-1:]])
        p = new
    return p


def shade(c, k):
    return tuple(int(max(0, min(255, v * k))) for v in c)


def mixc(a, b, t):
    return tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3))


# ---------------------------------------------------------------- sprite tile
class Tile:
    """Small supersampled sprite drawn in unit coordinates, with a silhouette mask."""

    def __init__(s, size, scale, rot=0.0, flip=False, ss=2, center=(0, 0)):
        s.size = int(size)
        s.ss = ss
        s.n = s.size * ss
        s.img = Image.new('RGB', (s.n, s.n), (0, 0, 0))
        s.mask = Image.new('L', (s.n, s.n), 0)
        s.d = ImageDraw.Draw(s.img)
        s.dm = ImageDraw.Draw(s.mask)
        s.k = scale * ss
        s.rot = math.radians(rot)
        s.flip = flip
        s.c = center

    def P(s, p):
        x, y = p[0] + s.c[0], p[1] + s.c[1]
        ca, sa = math.cos(s.rot), math.sin(s.rot)
        xr = x * ca - y * sa
        yr = x * sa + y * ca
        if s.flip:
            xr = -xr
        return (s.n / 2 + s.k * xr, s.n / 2 + s.k * yr)

    def poly(s, pts, col, smooth=0, hole=False):
        if smooth:
            pts = chaikin(pts, smooth)
        q = [s.P(p) for p in pts]
        s.d.polygon(q, fill=col)
        s.dm.polygon(q, fill=0 if hole else 255)

    def circle(s, c, r, col, hole=False):
        x, y = s.P(c)
        R = r * s.k
        box = [x - R, y - R, x + R, y + R]
        s.d.ellipse(box, fill=col)
        s.dm.ellipse(box, fill=0 if hole else 255)

    def tline(s, p0, p1, w0, w1, col):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(dx, dy) or 1e-6
        nx, ny = -dy / L, dx / L
        s.poly([(p0[0] + nx * w0 / 2, p0[1] + ny * w0 / 2), (p1[0] + nx * w1 / 2, p1[1] + ny * w1 / 2),
                (p1[0] - nx * w1 / 2, p1[1] - ny * w1 / 2), (p0[0] - nx * w0 / 2, p0[1] - ny * w0 / 2)], col)
        s.circle(p0, w0 / 2, col)
        s.circle(p1, w1 / 2, col)

    def path(s, pts, w0, w1, col, smooth=2):
        p = chaikin(pts, smooth, closed=False) if smooth else np.asarray(pts, float)
        n = len(p)
        for i in range(n - 1):
            a = w0 + (w1 - w0) * i / (n - 1)
            b = w0 + (w1 - w0) * (i + 1) / (n - 1)
            s.tline(p[i], p[i + 1], a, b, col)

    # detail marks: colour only (inside the silhouette)
    def dot(s, c, r, col):
        x, y = s.P(c)
        R = r * s.k
        s.d.ellipse([x - R, y - R, x + R, y + R], fill=col)

    def dline(s, p0, p1, w, col):
        s.d.line([s.P(p0), s.P(p1)], fill=col, width=max(1, int(w * s.k)))

    def dpoly(s, pts, col, smooth=0):
        if smooth:
            pts = chaikin(pts, smooth)
        s.d.polygon([s.P(p) for p in pts], fill=col)

    def arrays(s):
        rgb = arr(s.img.resize((s.size, s.size), Image.LANCZOS))
        m = arr(s.mask.resize((s.size, s.size), Image.LANCZOS))
        return rgb, m

    def shaded(s, rad=None, outline=(34, 24, 20), hatch=5, levels=0.12, ol=1.8):
        """Woven-looking modelling: rounded tone from the silhouette, posterised with comb hatching."""
        rgb, m = s.arrays()
        mb = m > 0.5
        e = ndi.distance_transform_edt(mb)
        rad = rad or s.size * 0.03
        t = 1 - np.exp(-e / rad)
        g = ndi.gaussian_filter(m, rad * 1.2)
        gy, gx = np.gradient(g)
        bev = np.clip((gy * 0.8 + gx * 0.5) * rad * 2.4, -1, 1)
        tone = 0.64 + 0.36 * t + 0.24 * bev
        xx = np.arange(s.size)[None, :]
        tri = np.abs(((xx / hatch) % 2) - 1) - 0.5
        tone = tone + 0.11 * tri
        q = np.round(tone / levels) * levels
        col = rgb * q[..., None]
        over = np.clip(q - 1, 0, 1)[..., None]
        col = np.clip(col, 0, 1) + (1 - np.clip(col, 0, 1)) * over * 0.35
        edge = (e < ol) & mb
        col[edge] = f3(outline)
        out = np.dstack([np.clip(col, 0, 1), m])
        return Image.fromarray((out * 255 + 0.5).astype(np.uint8), 'RGBA')


def paste(im, tile, cx, cy):
    im.paste(tile, (int(cx - tile.width / 2), int(cy - tile.height / 2)), tile)


def mir(pts):
    return [(-x, y) for x, y in pts][::-1]


# ---------------------------------------------------------------- heraldic charges (unit box -1..1)
def charge_tower(t, col, dc):
    t.poly([(-.40, .86), (-.34, -.46), (.34, -.46), (.40, .86)], col)
    t.poly([(-.50, -.44), (-.50, -.64), (.50, -.64), (.50, -.44)], col)
    for x0 in (-.50, -.10, .30):
        t.poly([(x0, -.64), (x0, -.92), (x0 + .20, -.92), (x0 + .20, -.64)], col)
    t.poly([(-.56, .84), (-.56, .98), (.56, .98), (.56, .84)], col)
    for i, y in enumerate(np.arange(-.30, .84, .16)):
        t.dline((-.37, y), (.37, y), .014, dc)
        for x in np.arange(-.30 + (i % 2) * .12, .36, .24):
            t.dline((x, y), (x, y + .16), .014, dc)
    t.dline((-.5, -.46), (.5, -.46), .02, dc)
    t.dpoly([(-.13, .84), (-.13, .50), (.13, .50), (.13, .84)], dc)
    t.dot((0, .50), .13, dc)
    for x in (-.18, .18):
        t.dpoly([(x - .03, -.02), (x - .03, -.26), (x + .03, -.26), (x + .03, -.02)], dc)


def charge_fleur(t, col, dc):
    cen = [(0, -1), (.17, -.62), (.25, -.22), (.13, .12), (0, .2)]
    t.poly(cen + mir(cen)[1:-1], col, 2)
    side = [(.10, .18), (.16, -.15), (.36, -.52), (.66, -.60), (.92, -.38), (.96, -.08), (.82, .10), (.66, .02),
            (.74, -.14), (.68, -.30), (.52, -.32), (.42, -.14), (.36, .18)]
    t.poly(side, col, 2)
    t.poly(mir(side), col, 2)
    t.poly([(-.46, .17), (.46, .17), (.46, .33), (-.46, .33)], col, 1)
    t.poly([(-.11, .32), (.11, .32), (.14, .62), (0, 1.0), (-.14, .62)], col, 1)
    tail = [(.14, .32), (.36, .32), (.50, .48), (.68, .58), (.62, .80), (.42, .70), (.26, .54)]
    t.poly(tail, col, 2)
    t.poly(mir(tail), col, 2)
    t.dline((-.44, .21), (.44, .21), .018, dc)
    t.dline((-.44, .29), (.44, .29), .018, dc)
    t.dline((0, -.8), (0, .12), .014, dc)


def charge_eagle(t, col, dc):
    for sg in (1, -1):
        M = (lambda p: (p[0] * sg, p[1]))
        wrist = (.60, -.86)
        t.poly([M(p) for p in [(.06, -.36), (.26, -.70), (.48, -.96), (.70, -.98), (.74, -.70), (.52, -.30), (.20, -.06)]], col, 1)
        for i in range(7):
            f = i / 6
            root = (wrist[0] + (.16 - wrist[0]) * f, wrist[1] + (-.18 - wrist[1]) * f)
            th = math.radians(-22 + 100 * f)
            ln = .46 + .16 * math.sin(math.pi * f) - .08 * f
            tip = (root[0] + ln * math.cos(th), root[1] + ln * math.sin(th))
            t.tline(M(root), M(tip), .19, .05, col)
        t.tline(M((.09, .22)), M((.34, .50)), .10, .06, col)
        for a in (10, 55, 100):
            th = math.radians(a)
            t.tline(M((.34, .50)), M((.34 + .22 * math.cos(th), .50 + .22 * math.sin(th))), .045, .008, col)
    body = [(0, -.42), (.13, -.32), (.18, 0), (.13, .30), (0, .44)]
    t.poly(body + mir(body)[1:-1], col, 2)
    for a in (58, 75, 90, 105, 122):
        th = math.radians(a)
        t.tline((0, .34), (.58 * math.cos(th), .34 + .58 * math.sin(th)), .16, .06, col)
    t.poly([(.12, -.32), (.12, -.62), (.02, -.88), (-.15, -.88), (-.40, -.74), (-.48, -.56), (-.28, -.64),
            (-.17, -.58), (-.12, -.36)], col, 1)
    t.dot((-.09, -.74), .032, dc)
    t.dline((-.17, -.66), (-.42, -.63), .014, dc)
    for sg in (1, -1):
        for i in range(6):
            f = i / 6
            t.dline((sg * (.56 - .40 * f), -.80 + .62 * f), (sg * (.66 - .34 * f), -.62 + .62 * f), .012, dc)
    for y in (-.2, -.05, .1, .25):
        for x in (-.07, .07):
            t.dline((x - .05, y), (x, y + .06), .012, dc)
            t.dline((x + .05, y), (x, y + .06), .012, dc)


def _key(t, col, dc):
    t.poly([(-.05, -.62), (.05, -.62), (.05, .58), (-.05, .58)], col)
    t.circle((0, .76), .24, col)
    t.circle((0, .76), .13, col, hole=True)
    t.poly([(.05, -.62), (.32, -.62), (.32, -.28), (.05, -.28)], col)
    t.poly([(.14, -.52), (.24, -.52), (.24, -.44), (.14, -.44)], col, hole=True)
    t.poly([(.22, -.40), (.33, -.40), (.33, -.34), (.22, -.34)], col, hole=True)
    for y in (.36, .46):
        t.poly([(-.09, y), (.09, y), (.09, y + .05), (-.09, y + .05)], col)
    t.circle((0, -.66), .07, col)


def charge_keys(t, col, dc):
    r0 = t.rot
    for a, fl in ((40, False), (-40, True)):
        t.rot = r0 + math.radians(a)
        if fl:
            t.c = (0, 0)
        _key(t, col, dc)
    t.rot = r0


def charge_stag(t, col, dc):
    for sg in (1, -1):
        M = (lambda p: (p[0] * sg, p[1]))
        t.path([M(p) for p in [(.12, -.20), (.20, -.45), (.42, -.62), (.56, -.80), (.50, -.98)]], .10, .035, col)
        for a, b in (((.17, -.36), (.04, -.60)), ((.36, -.58), (.26, -.86)), ((.44, -.64), (.74, -.70)),
                     ((.55, -.80), (.82, -.94))):
            t.tline(M(a), M(b), .06, .012, col)
        t.poly([M(p) for p in [(.22, -.12), (.44, -.26), (.70, -.20), (.50, -.02), (.26, .05)]], col, 2)
    face = [(0, .92), (.15, .84), (.18, .55), (.25, .2), (.31, -.05), (.20, -.24), (0, -.28)]
    t.poly(face + mir(face)[1:-1], col, 2)
    for sg in (1, -1):
        t.dot((.17 * sg, .06), .04, dc)
        t.dot((.07 * sg, .80), .022, dc)
        t.dline((.10 * sg, .2), (.06 * sg, .6), .012, dc)


def charge_wolf(t, col, dc):
    t.poly([(-.92, .04), (-.86, -.10), (-.36, -.36), (-.15, -.52), (.02, -.98), (.26, -.52), (.56, -.22), (.72, .30),
            (.76, .86), (.52, .60), (.40, .96), (.22, .64), (.06, .98), (-.04, .60), (-.16, .76), (-.20, .42),
            (-.30, .32), (-.80, .30), (-.86, .22), (-.44, .14), (-.40, .08), (-.88, .12)], col)
    t.dot((-.28, -.22), .045, dc)
    t.dline((-.9, .0), (-.82, .04), .03, dc)
    for x in (-.74, -.64, -.54):
        t.dpoly([(x, .12), (x + .05, .12), (x + .025, .2)], dc)
    t.dline((.05, -.8), (.14, -.5), .014, dc)
    for a, b in (((.3, -.2), (.42, .1)), ((.2, 0), (.3, .3)), ((.45, .1), (.55, .4))):
        t.dline(a, b, .014, dc)


def charge_lion(t, col, dc):
    t.path([(.26, .40), (.56, .50), (.84, .26), (.70, -.10), (.86, -.44), (.72, -.74)], .08, .06, col)
    t.poly([(.70, -.64), (.56, -.78), (.62, -.90), (.72, -1.06), (.80, -.90), (.92, -.80), (.84, -.64)], col, 1)
    t.tline((.80, .05), (.96, .0), .07, .01, col)
    t.tline((.74, -.28), (.58, -.34), .07, .01, col)
    t.path([(.20, .38), (-.04, .56), (.14, .80), (-.02, .92)], .27, .11, col, 1)
    t.tline((-.04, .93), (-.22, .95), .13, .10, col)
    t.path([(.08, .34), (-.30, .34), (-.34, .60)], .26, .11, col, 1)
    t.tline((-.34, .60), (-.52, .64), .13, .10, col)
    t.tline((.18, .36), (-.12, -.26), .30, .50, col)
    t.circle((-.12, -.28), .27, col)
    t.path([(-.24, -.30), (-.56, -.32), (-.80, -.48)], .20, .10, col, 1)
    t.tline((-.80, -.48), (-.94, -.56), .13, .10, col)
    t.path([(-.14, -.06), (-.46, .06), (-.74, -.02)], .20, .10, col, 1)
    t.tline((-.74, -.02), (-.91, -.06), .13, .10, col)
    for (px, py, dx, dy) in ((-.22, .95, -1, .1), (-.52, .64, -1, .1), (-.94, -.56, -.9, -.5), (-.91, -.06, -1, -.1)):
        for o in (-.7, 0, .7):
            t.tline((px, py), (px + .11 * dx - o * .09 * dy, py + .11 * dy + o * .09 * dx), .045, .005, col)
    for a in range(-100, 135, 21):
        th = math.radians(a)
        t.circle((-.10 + .28 * math.cos(th), -.50 + .28 * math.sin(th)), .10, col)
    t.circle((-.12, -.50), .28, col)
    t.circle((-.32, -.76), .19, col)
    t.poly([(-.40, -.95), (-.60, -.92), (-.68, -.82), (-.64, -.73), (-.42, -.70)], col, 1)
    t.poly([(-.44, -.69), (-.62, -.63), (-.56, -.55), (-.34, -.58)], col, 1)
    t.circle((-.20, -.94), .08, col)
    t.path([(-.46, -.70), (-.60, -.71), (-.72, -.62)], .04, .012, col)
    t.dot((-.40, -.84), .032, dc)
    t.dot((-.65, -.83), .02, dc)
    t.dline((-.42, -.70), (-.62, -.71), .014, dc)
    for a in range(-90, 130, 21):
        th = math.radians(a)
        t.dline((-.12 + .10 * math.cos(th), -.50 + .10 * math.sin(th)),
                (-.11 + .32 * math.cos(th + .35), -.50 + .32 * math.sin(th + .35)), .013, dc)
    for k in range(4):
        t.dline((.02 + k * .045, -.05 + k * .09), (.14 + k * .04, -.10 + k * .09), .012, dc)


CHARGES = dict(tower=charge_tower, fleur=charge_fleur, eagle=charge_eagle, keys=charge_keys, stag=charge_stag,
               wolf=charge_wolf, lion=charge_lion)


def charge_tile(name, size, col, dc, margin=0.92, flip=False):
    t = Tile(size, size / 2 * margin, flip=flip)
    CHARGES[name](t, col, dc)
    return t


# ---------------------------------------------------------------- animals / people
QUAD = dict(
    stag=dict(depth=.40, neck=.44, na=62, nw=.17, hl=.27, hw=.13, ear=.15, leg=.64, lw=.085, body=(158, 104, 58),
              belly=(208, 184, 138), far=(108, 70, 40), hoof=(44, 32, 26), tail='stub'),
    doe=dict(depth=.38, neck=.42, na=60, nw=.15, hl=.25, hw=.12, ear=.16, leg=.60, lw=.08, body=(176, 124, 70),
             belly=(214, 192, 148), far=(122, 82, 46), hoof=(44, 32, 26), tail='stub'),
    unicorn=dict(depth=.44, neck=.48, na=58, nw=.21, hl=.31, hw=.15, ear=.10, leg=.62, lw=.10, body=(228, 220, 198),
                 belly=(242, 236, 218), far=(176, 166, 142), hoof=(120, 100, 70), tail='long'),
    hound=dict(depth=.28, neck=.26, na=32, nw=.14, hl=.25, hw=.105, ear=0, leg=.50, lw=.07, body=(216, 202, 170),
               belly=(232, 222, 196), far=(160, 144, 116), hoof=(96, 80, 62), tail='whip'),
    fox=dict(depth=.27, neck=.20, na=22, nw=.13, hl=.22, hw=.11, ear=.11, leg=.34, lw=.06, body=(180, 98, 44),
             belly=(226, 206, 170), far=(130, 70, 34), hoof=(40, 30, 25), tail='brush'),
)
POSES = dict(stand=[(8, -2), (-4, 2), (16, -20), (2, -14)], walk=[(28, 4), (-14, -6), (26, -18), (-16, -30)],
             run=[(72, 56), (56, 36), (-56, -76), (-44, -60)])


def quadruped(t, kind, pose='stand', body=None, head_down=False):
    K = dict(QUAD[kind])
    if body:
        K['body'] = body
    B, FAR, BL = K['body'], K['far'], K['belly']
    dp = K['depth']
    rc, rh = dp * .55, dp * .52
    lie = pose == 'lie'
    leg, lw = K['leg'], K['lw']
    S, Hp = (.34, .06), (-.38, .04)

    def do_leg(top, ang, col, off=(0, 0)):
        a, b = math.radians(ang[0]), math.radians(ang[1])
        top = (top[0] + off[0], top[1] + off[1])
        kn = (top[0] + leg * .48 * math.sin(a), top[1] + leg * .48 * math.cos(a))
        ft = (kn[0] + leg * .55 * math.sin(b), kn[1] + leg * .55 * math.cos(b))
        t.tline(top, kn, lw * 1.7, lw, col)
        t.tline(kn, ft, lw, lw * .62, col)
        t.tline(ft, (ft[0] + .05 * math.sin(b) + .02, ft[1] + .05 * math.cos(b)), lw * .8, lw * .7, K['hoof'])

    if not lie:
        P = POSES[pose]
        do_leg(S, P[0], FAR, (.05, -.01))
        do_leg(Hp, P[2], FAR, (.05, -.01))
    # tail
    if K['tail'] == 'stub':
        t.tline((-.56, -.10), (-.68, 0), .08, .04, BL)
    elif K['tail'] == 'long' and lie:
        t.path([(-.56, -.04), (-.78, .10), (-.66, .28), (-.36, .31)], .11, .04, BL)
    elif K['tail'] == 'long':
        t.path([(-.56, -.10), (-.78, -.02), (-.80, .30), (-.92, .52)], .10, .03, BL)
        t.path([(-.56, -.06), (-.72, .04), (-.72, .34), (-.80, .58)], .08, .02, shade(BL, .9))
    elif K['tail'] == 'whip':
        t.path([(-.54, -.08), (-.76, -.16), (-.86, -.40)], .055, .02, B)
    else:
        t.path([(-.50, -.04), (-.80, .02), (-1.02, -.10)], .10, .17, B, 2)
        t.circle((-1.04, -.11), .07, BL)
    # body
    t.circle((.32, 0), rc, B)
    t.circle((-.34, 0), rh, B)
    t.poly([(-.34, -rh), (.32, -rc), (.32, rc * .95), (-.34, rh * .8)], B)
    t.dpoly([(-.30, rh * .5), (.30, rc * .62), (.30, rc * .95), (-.30, rh * .8)], BL, 1)
    # neck + head
    na = math.radians(-35 if head_down else K['na'])
    nb = (.42, -.08)
    E = (nb[0] + K['neck'] * math.cos(na), nb[1] - K['neck'] * math.sin(na))
    t.tline(nb, E, K['nw'] * 1.45, K['nw'] * .85, B)
    hb = math.radians(60 if head_down else 22)
    Mz = (E[0] + K['hl'] * math.cos(hb), E[1] + K['hl'] * math.sin(hb))
    hw = K['hw']
    if kind == 'unicorn':
        nrm_ = (math.cos(na + 1.57), -math.sin(na + 1.57))
        for f in np.linspace(0.05, 1.0, 7):
            c = (nb[0] + (E[0] - nb[0]) * f - nrm_[0] * K['nw'] * .5, nb[1] + (E[1] - nb[1]) * f - nrm_[1] * K['nw'] * .5)
            t.circle(c, .075, (236, 226, 190))
        t.tline((E[0] + .06, E[1] - hw * .45), (E[0] + .30, E[1] - .50), .05, .006, (232, 214, 160))
        t.path([(Mz[0] - .08, Mz[1] + .05), (Mz[0] - .10, Mz[1] + .18)], .05, .01, (236, 226, 190), 0)
    if kind == 'stag':
        for off, c in (((.05, 0), (196, 176, 130)), ((0, 0), (226, 208, 164))):
            hx, hy = E[0] - .02 + off[0], E[1] - hw * .5
            t.path([(hx, hy), (hx - .08, hy - .24), (hx - .04, hy - .46), (hx + .10, hy - .60)], .05, .02, c)
            for (bx, by, tx, ty) in ((-.03, -.10, .12, -.20), (-.08, -.25, .10, -.36), (-.05, -.44, -.16, -.60)):
                t.tline((hx + bx, hy + by), (hx + tx, hy + ty), .035, .01, c)
    if K['ear']:
        t.tline((E[0] - .04, E[1] - hw * .35), (E[0] - .04 - K['ear'] * .5, E[1] - hw * .35 - K['ear']), .06, .012, B)
    t.circle(E, hw * .58, B)
    t.tline(E, Mz, hw, hw * .50, B)
    if kind == 'hound':
        t.poly([(E[0] - .04, E[1] - .05), (E[0] + .04, E[1] - .03), (E[0] + .0, E[1] + .18), (E[0] - .08, E[1] + .14)],
               (150, 96, 56), 1)
        cm = (nb[0] + (E[0] - nb[0]) * .6, nb[1] + (E[1] - nb[1]) * .6)
        nx, ny = -math.sin(na), -math.cos(na)
        t.dline((cm[0] - nx * .08, cm[1] - ny * .08), (cm[0] + nx * .08, cm[1] + ny * .08), .04, (150, 44, 38))
    t.dot((E[0] + hw * .25 * math.cos(hb), E[1] - hw * .12), .022, (20, 16, 14))
    t.dot(Mz, hw * .14, (30, 22, 20))
    # near legs
    if lie:
        t.circle((-.32, .08), rh * 1.0, B)
        t.tline((-.30, .16), (-.02, .24), lw * 1.5, lw, B)
        t.tline((-.02, .24), (-.24, .27), lw, lw * .7, B)
        t.tline((.34, .12), (.58, .22), lw * 1.4, lw, B)
        t.tline((.58, .22), (.36, .26), lw, lw * .7, B)
        t.tline((.36, .26), (.31, .26), lw * .8, lw * .7, K['hoof'])
        t.tline((-.24, .27), (-.29, .27), lw * .8, lw * .7, K['hoof'])
    else:
        do_leg(S, P[1], B)
        do_leg(Hp, P[3], B)
        t.circle((Hp[0] + .02, Hp[1]), rh * .85, B)
    if kind == 'doe':
        r = rng(7)
        for _ in range(16):
            t.dot((r.uniform(-.45, .35), r.uniform(-.17, .0)), .018, (226, 208, 170))


def rabbit(t, col=(214, 196, 160)):
    t.circle((-.1, .1), .34, col)
    t.circle((.12, .2), .24, col)
    t.circle((.36, -.16), .18, col)
    t.tline((.34, -.28), (.24, -.74), .10, .05, col)
    t.tline((.42, -.28), (.44, -.76), .10, .05, shade(col, .85))
    t.circle((-.44, .2), .10, (240, 232, 214))
    t.tline((.2, .4), (.42, .42), .09, .07, col)
    t.tline((-.2, .38), (.06, .43), .13, .09, col)
    t.dot((.42, -.18), .03, (20, 16, 14))
    t.dot((.53, -.12), .02, (120, 60, 50))


def bird(t, col=(74, 104, 146), breast=(198, 112, 52)):
    t.poly([(-.25, 0), (-.9, -.12), (-.86, .14)], shade(col, .8))
    t.poly([(-.42, -.12), (0, -.3), (.36, -.2), (.42, .08), (.1, .3), (-.3, .2)], col, 2)
    t.dpoly([(-.1, .1), (.3, .0), (.38, .12), (.1, .28)], breast, 2)
    t.circle((.42, -.26), .17, col)
    t.poly([(.56, -.30), (.82, -.24), (.56, -.18)], (204, 168, 70))
    t.dpoly([(-.3, -.08), (.12, -.16), (.0, .08), (-.4, .1)], shade(col, .72), 2)
    t.dot((.47, -.29), .03, (16, 14, 12))
    t.tline((.02, .26), (.0, .52), .03, .02, (60, 44, 30))
    t.tline((.14, .24), (.16, .52), .03, .02, (60, 44, 30))


def human(t, kind='spear', tunic=(150, 44, 38), hose=(44, 70, 110), hat=(46, 84, 54)):
    skin = (222, 184, 150)
    hair = (96, 62, 36)
    if kind == 'lady':
        t.poly([(-.2, -.5), (.2, -.5), (.24, -.1), (.52, .96), (-.52, .96), (-.24, -.1)], tunic, 1)
        t.dpoly([(-.06, -.1), (.06, -.1), (.2, .96), (-.2, .96)], shade(tunic, 1.25))
        t.dline((-.22, -.12), (.22, -.12), .05, (184, 142, 58))
        t.dline((-.5, .9), (.5, .9), .06, (184, 142, 58))
        t.path([(-.2, -.46), (-.34, -.2), (-.14, .02)], .14, .10, hose)
        t.path([(.2, -.46), (.34, -.2), (.12, .0)], .14, .10, hose)
        t.poly([(.28, -.2), (.42, -.1), (.36, .5), (.26, .3)], shade(hose, .8))
        t.circle((0, -.02), .055, skin)
        t.poly([(-.06, -.80), (.10, -.84), (-.42, -1.28)], hat)
        t.path([(-.42, -1.28), (-.5, -.9), (-.36, -.3)], .16, .04, (232, 224, 204))
        t.circle((0, -.68), .145, skin)
        t.dot((.05, -.70), .018, (20, 16, 14))
        t.dot((-.05, -.70), .018, (20, 16, 14))
        t.dline((-.03, -.62), (.03, -.62), .015, (150, 60, 50))
        return
    t.tline((-.10, .25), (-.15, .92), .16, .09, hose)
    t.tline((.10, .25), (.17, .92), .16, .09, shade(hose, 1.2) if kind == 'spear' else (196, 160, 62))
    t.tline((-.15, .94), (-.02, .97), .08, .04, (40, 30, 26))
    t.tline((.17, .94), (.33, .97), .08, .04, (40, 30, 26))
    t.poly([(-.24, -.52), (.24, -.52), (.30, .0), (.40, .40), (-.40, .40), (-.30, .0)], tunic, 1)
    t.dpoly([(-.07, -.5), (.07, -.5), (.12, .4), (-.12, .4)], shade(tunic, 1.25))
    t.dline((-.30, .0), (.30, .0), .05, (40, 30, 26))
    t.dline((-.38, .36), (.38, .36), .04, (184, 142, 58))
    t.path([(-.22, -.46), (-.42, -.18), (-.34, .08)], .14, .09, shade(tunic, .8))
    t.circle((-.34, .10), .05, skin)
    if kind == 'spear':
        t.tline((.50, .95), (.50, -1.10), .03, .03, (120, 88, 52))
        t.poly([(.50, -1.36), (.56, -1.12), (.50, -1.06), (.44, -1.12)], (190, 190, 180))
        t.path([(.22, -.46), (.42, -.36), (.50, -.52)], .14, .09, shade(tunic, .8))
        t.circle((.50, -.54), .05, skin)
    else:
        t.path([(.22, -.46), (.44, -.50), (.30, -.72)], .14, .09, shade(tunic, .8))
        t.path([(.16, -.68), (.40, -.72), (.62, -.86), (.70, -1.04)], .03, .12, (196, 160, 62))
        t.circle((.30, -.72), .05, skin)
    t.circle((0, -.72), .16, hair)
    t.circle((.03, -.68), .13, skin)
    t.poly([(-.20, -.76), (0, -.98), (.22, -.80), (.18, -.74), (-.18, -.72)], hat, 1)
    t.path([(-.14, -.86), (-.3, -.7), (-.3, -.4)], .07, .03, hat)
    t.dot((.09, -.70), .018, (20, 16, 14))
    t.dot((-.01, -.70), .018, (20, 16, 14))
    t.dline((.02, -.62), (.08, -.62), .015, (150, 60, 50))


# ---------------------------------------------------------------- millefleurs plants (pixel coords)
FLC = [(226, 214, 184), (160, 48, 42), (206, 138, 124), (204, 168, 70), (74, 104, 146), (128, 156, 178),
       (198, 112, 52), (116, 76, 116), (232, 224, 200)]
GRN = [(58, 94, 56), (78, 114, 62), (102, 132, 70), (48, 84, 64), (120, 138, 84), (62, 104, 92), (88, 122, 80)]
DKG = (22, 34, 28)


def leaf(d, x, y, ang, L, wd, col, bend=0.0, outline=DKG, rib=True, n=7):
    dx, dy = math.sin(ang), -math.cos(ang)
    px, py = -dy, dx
    Lp, Rp, C = [], [], []
    for i in range(n + 1):
        t = i / n
        b = bend * L * math.sin(math.pi * t * .5) ** 2
        cx = x + dx * L * t + px * b
        cy = y + dy * L * t + py * b
        w = wd * math.sin(math.pi * t ** .75)
        Lp.append((cx + px * w, cy + py * w))
        Rp.append((cx - px * w, cy - py * w))
        C.append((cx, cy))
    d.polygon(Lp + Rp[::-1], fill=col, outline=outline)
    if rib:
        d.line(C[:-1], fill=shade(col, 1.3), width=max(1, int(wd * .22)))
    return C[-1]


def rosette(d, x, y, r, col, cen=(204, 168, 70), n=5, rot=0.0):
    dk = shade(col, .6)
    lite = mixc(col, (255, 250, 235), .4)
    for i in range(n):
        a = rot + 2 * math.pi * i / n
        px, py = x + r * .55 * math.cos(a), y + r * .55 * math.sin(a)
        pr = r * .5
        d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=col, outline=dk)
    for i in range(n):
        a = rot + 2 * math.pi * i / n
        qx, qy = x + r * .66 * math.cos(a), y + r * .66 * math.sin(a)
        p2 = r * .24
        d.ellipse([qx - p2, qy - p2, qx + p2, qy + p2], fill=lite)
    c = r * .28
    d.ellipse([x - c, y - c, x + c, y + c], fill=cen, outline=shade(cen, .55))


def daisy(d, x, y, r, col, cen=(204, 168, 70), n=12, rot=0.0):
    for i in range(n):
        a = rot + 2 * math.pi * i / n
        d.line([(x, y), (x + r * math.cos(a), y + r * math.sin(a))], fill=shade(col, .6), width=max(2, int(r * .3)))
        d.line([(x, y), (x + r * .94 * math.cos(a), y + r * .94 * math.sin(a))], fill=col, width=max(1, int(r * .18)))
    c = r * .32
    d.ellipse([x - c, y - c, x + c, y + c], fill=cen, outline=shade(cen, .55))


def bell(d, x, y, r, col):
    d.polygon([(x - r * .3, y), (x + r * .3, y), (x + r * .6, y + r), (x + r * .25, y + r * .8), (x, y + r * 1.05),
               (x - r * .25, y + r * .8), (x - r * .6, y + r)], fill=col, outline=shade(col, .55))
    d.line([(x, y + r * .15), (x, y + r * .7)], fill=mixc(col, (255, 255, 255), .45), width=max(1, int(r * .18)))


def carnation(d, x, y, r, col):
    d.polygon([(x - r * .25, y), (x + r * .25, y), (x + r * .18, y + r * .7), (x - r * .18, y + r * .7)],
              fill=GRN[1], outline=DKG)
    pts = [(x - r * .2, y)]
    n = 9
    for i in range(n + 1):
        a = math.pi * (1.15 + .70 * i / n)
        rr = r * (1.0 if i % 2 == 0 else .72)
        pts.append((x + rr * math.cos(a) * 1.1, y + rr * math.sin(a)))
    pts.append((x + r * .2, y))
    d.polygon(pts, fill=col, outline=shade(col, .55))
    for i in range(1, n, 2):
        a = math.pi * (1.15 + .70 * i / n)
        d.line([(x, y), (x + r * .6 * math.cos(a), y + r * .6 * math.sin(a))], fill=mixc(col, (255, 240, 230), .45),
               width=max(1, int(r * .1)))


def berry(d, x, y, r, col=(160, 48, 42)):
    d.ellipse([x - r, y - r, x + r, y + r * 1.15], fill=col, outline=shade(col, .5))
    d.ellipse([x - r * .5, y - r * .6, x - r * .05, y - r * .15], fill=mixc(col, (255, 230, 210), .5))


def stem(d, x0, y0, x1, y1, col, w=3, sag=0.15):
    mx, my = (x0 + x1) / 2 + (y1 - y0) * sag, (y0 + y1) / 2 - (x1 - x0) * sag
    pts = chaikin([(x0, y0), (mx, my), (x1, y1)], 2, closed=False)
    d.line([tuple(p) for p in pts], fill=col, width=w)


def plant(d, r, x, y, s=1.0, kind=None):
    kind = int(r.integers(0, 10)) if kind is None else kind
    g = GRN[int(r.integers(0, len(GRN)))]
    g2 = GRN[int(r.integers(0, len(GRN)))]
    fc = FLC[int(r.integers(0, len(FLC)))]
    U = lambda a, b: float(r.uniform(a, b))
    if kind in (0, 1, 3, 5, 8):          # lanceolate rosette of leaves + tall flowers
        for _ in range(int(r.integers(5, 9))):
            a = U(-1.25, 1.25)
            leaf(d, x, y, a, s * U(55, 115), s * U(7, 13), g if r.random() < .6 else g2, bend=U(-.35, .35))
        for _ in range(int(r.integers(1, 4))):
            fx, fy = x + s * U(-70, 70), y - s * U(90, 170)
            stem(d, x, y, fx, fy, shade(g, .8), max(2, int(3 * s)), U(-.2, .2))
            R = s * U(15, 24)
            if kind == 0:
                rosette(d, fx, fy, R, fc, rot=U(0, 6))
            elif kind == 1:
                daisy(d, fx, fy, R * 1.05, (232, 224, 200) if r.random() < .7 else fc, rot=U(0, 6))
            elif kind == 3:
                carnation(d, fx, fy, R * 1.25, fc if fc[0] > 140 else (160, 48, 42))
            elif kind == 5:
                c = (74, 104, 146) if r.random() < .6 else (116, 76, 116)
                for a in (-.55, .55, 0):
                    leaf(d, fx, fy + R * .3, a, R * 1.9, R * .5, c, outline=shade(c, .5))
                d.ellipse([fx - R * .2, fy + R * .1, fx + R * .2, fy + R * .5], fill=(204, 168, 70))
            else:
                d.ellipse([fx - R * .7, fy - R * .3, fx + R * .7, fy + R * 1.0], fill=GRN[3], outline=DKG)
                for a in np.linspace(-.9, .9, 9):
                    d.line([(fx, fy), (fx + R * 1.3 * math.sin(a), fy - R * 1.3 * math.cos(a))], fill=(116, 76, 116),
                           width=max(2, int(R * .2)))
    elif kind == 2:                      # bluebells
        for _ in range(int(r.integers(4, 7))):
            leaf(d, x, y, U(-1.0, 1.0), s * U(70, 130), s * U(5, 9), g, bend=U(-.5, .5))
        for _ in range(int(r.integers(1, 3))):
            fx, fy = x + s * U(-60, 60), y - s * U(120, 180)
            stem(d, x, y, fx, fy, shade(g, .8), max(2, int(3 * s)), .25 * (1 if fx > x else -1))
            c = (74, 104, 146) if r.random() < .7 else (232, 224, 200)
            for k in range(4):
                f = .45 + .16 * k
                bx, by = x + (fx - x) * f + s * 8 * (1 if fx > x else -1), y + (fy - y) * f
                bell(d, bx, by, s * 13, c)
    elif kind == 4:                      # strawberry
        for _ in range(int(r.integers(4, 7))):
            lx, ly = x + s * U(-60, 60), y - s * U(10, 70)
            stem(d, x, y, lx, ly, shade(g, .8), max(2, int(2 * s)))
            for a in (-.9, 0, .9):
                leaf(d, lx, ly, a + U(-.2, .2), s * 30, s * 13, g, n=5)
        for _ in range(int(r.integers(2, 5))):
            bx, by = x + s * U(-75, 75), y - s * U(0, 60)
            stem(d, x, y - s * 20, bx, by, shade(g, .8), 2)
            if r.random() < .6:
                berry(d, bx, by, s * 10)
            else:
                rosette(d, bx, by, s * 12, (232, 224, 200))
    elif kind == 6:                      # violets: round leaves
        for _ in range(int(r.integers(5, 9))):
            lx, ly = x + s * U(-65, 65), y - s * U(15, 80)
            stem(d, x, y, lx, ly, shade(g, .8), 2)
            R = s * U(14, 22)
            d.ellipse([lx - R, ly - R * .85, lx + R, ly + R * .85], fill=g, outline=DKG)
            d.line([(lx, ly + R * .8), (lx, ly - R * .5)], fill=shade(g, 1.3), width=2)
        for _ in range(int(r.integers(2, 5))):
            fx, fy = x + s * U(-70, 70), y - s * U(60, 120)
            stem(d, x, y, fx, fy, shade(g, .8), 2)
            rosette(d, fx, fy, s * U(11, 16), (116, 76, 116) if r.random() < .6 else (204, 168, 70), rot=U(0, 6))
    elif kind == 7:                      # lily of the valley
        for a in (-.45, .4):
            leaf(d, x, y, a + U(-.15, .15), s * U(110, 150), s * U(20, 28), g, bend=a * .5)
        fx, fy = x + s * U(-60, 60), y - s * U(120, 170)
        pts = chaikin([(x, y), (x + (fx - x) * .3, fy), (fx, fy + s * 20)], 2, closed=False)
        d.line([tuple(p) for p in pts], fill=shade(g, .8), width=max(2, int(2 * s)))
        for p in pts[len(pts) // 2::2]:
            R = s * 7
            d.ellipse([p[0] - R, p[1], p[0] + R, p[1] + R * 2], fill=(236, 228, 206), outline=(120, 120, 100))
    else:                                # fern / grass tuft
        for _ in range(int(r.integers(7, 12))):
            leaf(d, x, y, U(-1.3, 1.3), s * U(60, 140), s * U(3, 7), g if r.random() < .5 else g2, bend=U(-.6, .6),
                 rib=False)


def tree(d, r, x, y, h, kind='orange'):
    U = lambda a, b: float(r.uniform(a, b))
    lean = h * U(-.05, .05)
    tw = h * .05
    n = 12
    Lp, Rp, C = [], [], []
    for i in range(n + 1):
        t = i / n
        cx = x + lean * t + math.sin(t * 5 + x) * h * .012
        cy = y - h * .62 * t
        w = tw * (1.5 - .9 * t) + (tw * .8 if t < .08 else 0)
        Lp.append((cx - w, cy))
        Rp.append((cx + w, cy))
        C.append((cx, cy))
    bark = (112, 78, 48)
    d.polygon(Lp + Rp[::-1], fill=bark, outline=(40, 28, 20))
    for k in range(5):
        f = (k + .5) / 5 - .5
        d.line([(C[i][0] + f * 1.6 * tw * (1.5 - .9 * i / n), C[i][1]) for i in range(n + 1)],
               fill=shade(bark, 1.35 if k < 2 else .62), width=max(2, int(tw * .18)))
    cx, cy = x + lean, y - h * .70
    rx, ry = h * .30, h * .29
    for a in (-.9, -.3, .4, 1.0):
        bx, by = cx + rx * .7 * math.sin(a), cy - ry * .2 * math.cos(a)
        d.line([C[-2], (bx, by)], fill=bark, width=int(tw * .7))
    for _ in range(18):
        a, q = U(0, 6.28), math.sqrt(U(0, 1)) * .55
        ex, ey = cx + rx * q * math.cos(a), cy + ry * q * math.sin(a)
        R = h * U(.10, .16)
        d.ellipse([ex - R, ey - R, ex + R, ey + R], fill=(20, 40, 32))
    spec = dict(orange=(.036, .40, (204, 120, 44)), pome=(.034, .34, (168, 52, 44)), oak=(.040, .50, None),
                apple=(.034, .46, (196, 84, 56)), pear=(.038, .36, (204, 176, 80)), holly=(.03, .42, (168, 40, 40)))[kind]
    N = int(330 * (h / 1200.0) ** 1.2)
    pts = []
    for _ in range(N):
        a, q = U(0, 6.28), math.sqrt(U(0, 1))
        pts.append((cx + rx * q * math.cos(a) * (1 + .12 * math.sin(3 * a + x)), cy + ry * q * math.sin(a)))
    pts.sort(key=lambda p: -(p[1] - cy) + U(-.5, .5) * ry)
    tones = [(36, 66, 46), (52, 88, 54), (72, 108, 60), (98, 128, 68), (124, 144, 82)]
    for (px, py) in pts:
        lit = (-(py - cy) / ry * .5 - (px - cx) / rx * .3 + .5) + U(-.3, .3)
        col = tones[int(np.clip(lit * 5, 0, 4))]
        base = U(0, 6.28)
        for k in range(5):
            a = base + (k - 2) * .55
            leaf(d, px, py, a, h * spec[0] * U(.8, 1.2), h * spec[0] * spec[1], col, bend=U(-.2, .2), n=5)
    if spec[2]:
        for _ in range(int(26 * h / 1200)):
            a, q = U(0, 6.28), math.sqrt(U(0, 1)) * .9
            fx, fy = cx + rx * q * math.cos(a), cy + ry * q * math.sin(a)
            R = h * (.017 if kind != 'holly' else .009)
            c = spec[2]
            d.ellipse([fx - R, fy - R, fx + R, fy + R], fill=c, outline=shade(c, .5))
            d.ellipse([fx - R * .55, fy - R * .6, fx - R * .05, fy - R * .1], fill=mixc(c, (255, 240, 210), .5))
            if kind == 'pome':
                d.polygon([(fx - R * .4, fy + R * .9), (fx, fy + R * 1.5), (fx + R * .4, fy + R * .9)], fill=shade(c, .7))
    else:
        for _ in range(int(20 * h / 1200)):
            a, q = U(0, 6.28), math.sqrt(U(0, 1)) * .9
            fx, fy = cx + rx * q * math.cos(a), cy + ry * q * math.sin(a)
            R = h * .011
            d.ellipse([fx - R, fy - R, fx + R, fy + R * 1.6], fill=(170, 130, 70), outline=(60, 40, 24))
            d.ellipse([fx - R * 1.1, fy - R * 1.2, fx + R * 1.1, fy], fill=(110, 80, 44))


def border_strip(L, Bw, seed, ground=(112, 38, 34), guard=(30, 34, 52), gold=(176, 138, 62)):
    im = Image.new('RGB', (L, Bw), ground)
    d = ImageDraw.Draw(im)
    r = rng(seed)
    g1, g2 = int(Bw * .06), int(Bw * .15)
    for (y0, y1) in ((0, g1), (Bw - g1, Bw)):
        d.rectangle([0, y0, L, y1], fill=guard)
    for (y0, y1) in ((g1, g2), (Bw - g2, Bw - g1)):
        d.rectangle([0, y0, L, y1], fill=gold)
        st = max(6, int((y1 - y0) * 1.1))
        for x in range(-st, L + st, st):
            d.line([(x, y1), (x + (y1 - y0), y0)], fill=shade(gold, .55), width=max(2, st // 4))
            d.line([(x + st // 2, y1), (x + st // 2 + (y1 - y0), y0)], fill=shade(gold, 1.3), width=max(1, st // 7))
        d.line([(0, y0), (L, y0)], fill=shade(gold, .4), width=2)
        d.line([(0, y1), (L, y1)], fill=shade(gold, .4), width=2)
    mid, A = Bw / 2, Bw * .16
    n = max(2, round(L / (Bw * 1.8)))
    P = L / n
    yv = lambda x: mid + A * math.sin(2 * math.pi * x / P)
    pts = [(x, yv(x)) for x in range(0, L + 1, 5)]
    vine = (86, 112, 62)
    d.line(pts, fill=shade(vine, .45), width=int(Bw * .075))
    d.line(pts, fill=vine, width=int(Bw * .045))
    sc = Bw / 230.0
    for i, x in enumerate(np.arange(P / 20, L, P / 10)):
        y = yv(x)
        sl = A * 2 * math.pi / P * math.cos(2 * math.pi * x / P)
        side = 1 if i % 2 == 0 else -1
        a = math.atan2(1, -sl) - side * 1.0 + float(r.uniform(-.25, .25))
        col = GRN[int(r.integers(0, len(GRN)))]
        leaf(d, x, y, a, sc * float(r.uniform(42, 60)), sc * 14, col, bend=.2 * side, n=6)
    for k in range(2 * n):
        x = (k + .5) * P / 2
        up = (k % 2 == 0)
        y = mid - A * 1.05 * math.sin(2 * math.pi * x / P) * 0.95
        kind = k % 4
        if kind == 0:
            rosette(d, x, y, sc * 34, (226, 214, 184), rot=float(r.uniform(0, 6)))
            rosette(d, x, y, sc * 17, (206, 138, 124), cen=(204, 168, 70), rot=.6)
        elif kind == 1:
            for j, (ox, oy) in enumerate(((-1, -1), (0, -1), (1, -1), (-.5, -.1), (.5, -.1), (0, .8))):
                berry(d, x + ox * sc * 15, y + oy * sc * 15, sc * 10, (62, 84, 124))
        elif kind == 2:
            daisy(d, x, y, sc * 32, (204, 168, 70), cen=(160, 48, 42), n=10, rot=float(r.uniform(0, 6)))
        else:
            R = sc * 26
            c = (176, 70, 48)
            d.ellipse([x - R, y - R, x + R, y + R], fill=c, outline=shade(c, .5))
            d.polygon([(x - R * .4, y - R * .9), (x - R * .5, y - R * 1.5), (x, y - R * 1.15), (x + R * .5, y - R * 1.5),
                       (x + R * .4, y - R * .9)], fill=(204, 168, 70), outline=(90, 60, 30))
            d.polygon([(x - R * .3, y - R * .5), (x + R * .3, y - R * .5), (x + R * .4, y + R * .5), (x - R * .4, y + R * .5)],
                      fill=(226, 190, 150))
            for sx_ in (-.18, .18):
                for sy_ in (-.25, 0, .25):
                    berry(d, x + sx_ * R, y + sy_ * R, R * .12, (150, 40, 40))
    return im


def medallion(size, name, seed, ground=(30, 34, 52), disc=(112, 38, 34), gold=(184, 142, 58)):
    im = Image.new('RGB', (size, size), ground)
    d = ImageDraw.Draw(im)
    c = size / 2
    for (R, col) in ((.47, shade(gold, .5)), (.45, gold), (.39, shade(gold, .5)), (.375, disc)):
        d.ellipse([c - R * size, c - R * size, c + R * size, c + R * size], fill=col)
    for i in range(24):
        a = 2 * math.pi * i / 24
        x, y = c + .42 * size * math.cos(a), c + .42 * size * math.sin(a)
        R = size * .016
        d.ellipse([x - R, y - R, x + R, y + R], fill=(226, 214, 184) if i % 2 else (112, 38, 34))
    for (sx_, sy_) in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x, y = sx_ * size, sy_ * size
        leaf(d, x + (1 - 2 * sx_) * size * .03, y + (1 - 2 * sy_) * size * .03,
             math.atan2((1 - 2 * sx_), -(1 - 2 * sy_)), size * .14, size * .05, GRN[2])
    t = charge_tile(name, int(size * .62), gold, shade(gold, .4))
    paste(im, t.shaded(), c, c)
    return im


def frame_border(im, Bw, seed, names=('lion', 'eagle', 'tower', 'fleur'), **kw):
    W, H = im.size
    top = border_strip(W - 2 * Bw, Bw, seed, **kw)
    bot = border_strip(W - 2 * Bw, Bw, seed + 1, **kw)
    lef = border_strip(H - 2 * Bw, Bw, seed + 2, **kw)
    rig = border_strip(H - 2 * Bw, Bw, seed + 3, **kw)
    im.paste(top, (Bw, 0))
    im.paste(bot.transpose(Image.FLIP_TOP_BOTTOM), (Bw, H - Bw))
    im.paste(lef.transpose(Image.ROTATE_90), (0, Bw))
    im.paste(rig.transpose(Image.ROTATE_270), (W - Bw, Bw))
    for i, (x, y) in enumerate(((0, 0), (W - Bw, 0), (0, H - Bw), (W - Bw, H - Bw))):
        im.paste(medallion(Bw, names[i], seed + 10 + i, ground=kw.get('guard', (30, 34, 52))), (x, y))


# ---------------------------------------------------------------- finishes
def stains(h, w, seed, n=6, size=0.12):
    r = rng(seed)
    m = np.zeros((h, w), np.float32)
    base = noise(h, w, seed + 5, sx=max(h, w) * size, octaves=5)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(n):
        cx, cy = r.uniform(0, w), r.uniform(0, h)
        R = r.uniform(.04, size) * max(h, w)
        dd = np.hypot(xx - cx, yy - cy) / R + (base - .5) * 1.4
        blob = np.clip(1.15 - dd, 0, 1)
        ring = np.clip(1 - np.abs(dd - .95) * 9, 0, 1) * .5
        m = np.maximum(m, np.clip(blob * .55 + ring, 0, 1) * r.uniform(.4, 1))
    return m


def tapestry_finish(a, seed, rib=3, weft=2, age=1.0):
    """a: float HxWx3. Quantise to woven cells, add rib relief, dye-lot streaks, fading, soot."""
    h, w, _ = a.shape
    r = rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wob = (noise(h, w, seed + 1, sx=420, sy=160, octaves=2) - .5) * 7.0
    yw = yy + wob
    row = np.floor(yw / rib).astype(np.int32)
    r0 = row - row.min()
    rowoff = r.integers(0, weft, size=r0.max() + 2)
    xo = xx + rowoff[r0]
    col = np.floor(xo / weft).astype(np.int32)
    ys = np.clip((row + .5) * rib - wob, 0, h - 1).astype(np.int32)
    xs = np.clip((col + .5) * weft - rowoff[r0], 0, w - 1).astype(np.int32)
    q = a[ys, xs]
    cell = r.random((r0.max() + 2, col.max() + 2)).astype(np.float32)
    lum = 1 + (cell[r0, col] - .5) * .20
    fy = (yw / rib) % 1.0
    fx = (xo / weft) % 1.0
    hgt = np.sin(np.pi * fy) ** .8 * (.82 + .18 * np.sin(np.pi * fx))
    out = q * (lum * (.66 + .46 * hgt))[..., None]
    del q, cell, lum, hgt, fy, fx, ys, xs, row, col, xo, yw
    # dye-lot streaks along the weft (vertical) and hue drift
    st = noise(h, w, seed + 2, sx=7, sy=260, octaves=2) - .5
    out *= (1 + st * .16 * age)[..., None]
    hue = noise(h, w, seed + 3, sx=500, octaves=3) - .5
    out[..., 0] *= 1 + hue * .10 * age
    out[..., 2] *= 1 - hue * .12 * age
    # fading towards a dusty tan in patches, strongest where light would fall
    fade = nrm(noise(h, w, seed + 4, sx=700, octaves=4)) ** 1.6 * .42 * age
    lumi = out.mean(-1, keepdims=True)
    faded = (out * .45 + lumi * .55) * .9 + f3((150, 132, 100)) * .22
    out = out * (1 - fade[..., None]) + faded * fade[..., None]
    # soot / age darkening: top band, edges, blotches
    dark = nrm(noise(h, w, seed + 6, sx=900, octaves=4))
    edge = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)) / (.09 * max(h, w))
    vig = np.clip(edge, 0, 1) ** .6
    topd = np.clip(1 - yy / (h * .35), 0, 1) ** 2
    out *= (1 - .30 * age * dark * (1 - vig * .6) - .16 * age * topd * dark)[..., None]
    s = stains(h, w, seed + 7, n=5, size=.10)
    out = out * (1 - s[..., None] * .22 * age) + f3((88, 70, 46)) * s[..., None] * .10 * age
    out = out * f3((250, 240, 222)) * 1.02 + f3((16, 12, 6)) * .5
    return np.clip(out, 0, 1)


def cloth_weave(h, w, seed, p=4):
    r = rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = xx // p, yy // p
    over = ((cx + cy) % 2) == 0
    wg = r.random(w // p + 2).astype(np.float32)
    fg = r.random(h // p + 2).astype(np.float32)
    fx = (xx % p + .5) / p
    fy = (yy % p + .5) / p
    warp = np.sin(np.pi * fx) * (.85 + .3 * wg[cx])
    weftv = np.sin(np.pi * fy) * (.85 + .3 * fg[cy])
    return np.where(over, warp, weftv * .92).astype(np.float32)


def bevel(m, rad, lx=-.55, ly=-.8):
    g = ndi.gaussian_filter(m.astype(np.float32), rad)
    gy, gx = np.gradient(g)
    return np.clip(-(gx * lx + gy * ly) * rad * 2.5, -1, 1)


def craquelure(h, w, seed, cell=34, aniso=0.75):
    r = rng(seed)
    n = int(h * w / (cell * cell))
    pts = r.random((n, 2)) * [h * aniso, w]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wy = (yy + (noise(h, w, seed + 1, sx=cell * 2.2, octaves=3) - .5) * cell * 1.6) * aniso
    wx = xx + (noise(h, w, seed + 2, sx=cell * 2.2, octaves=3) - .5) * cell * 1.6
    dist, _ = cKDTree(pts).query(np.stack([wy.ravel(), wx.ravel()], 1), k=2, workers=-1)
    e = (dist[:, 1] - dist[:, 0]).reshape(h, w).astype(np.float32)
    return e


def age_painting(a, seed, crack=1.0, cell=34, varnish=1.0):
    """Aged-oil treatment: brushwork, canvas, craquelure, yellowed varnish, grime."""
    h, w, _ = a.shape
    # brush strokes: anisotropic noise in two directions
    b1 = noise(h, w, seed + 1, sx=70, sy=9, octaves=3) - .5
    b2 = noise(h, w, seed + 2, sx=10, sy=60, octaves=3) - .5
    sel = nrm(noise(h, w, seed + 3, sx=240, octaves=2))
    br = b1 * sel + b2 * (1 - sel)
    lum = a.mean(-1)
    a = a * (1 + br * (.26 + .10 * lum))[..., None]
    gy, gx = np.gradient(ndi.gaussian_filter(br, 1.2))
    a = a + ((-gx - gy) * 1.6 * (.08 + lum))[..., None]
    cv = cloth_weave(h, w, seed + 4, p=3) - .6
    a = a * (1 + cv * .07)[..., None]
    # craquelure, two scales
    e1 = craquelure(h, w, seed + 5, cell=cell)
    e2 = craquelure(h, w, seed + 6, cell=cell * 2.6)
    vis = nrm(noise(h, w, seed + 7, sx=300, octaves=3)) * .6 + .4
    c1 = np.clip(1 - e1 / 1.5, 0, 1) * vis * .75
    c2 = np.clip(1 - e2 / 2.0, 0, 1) * .6
    c = np.clip(np.maximum(c1, c2) * crack, 0, 1)
    c = ndi.gaussian_filter(c, .6)
    hi = np.roll(c, (1, 1), (0, 1))
    a = a * (1 - c * .72)[..., None] + f3((52, 40, 26)) * (c * .42)[..., None]
    a = a + (np.clip(hi - c, 0, 1) * .10 * (.25 + lum))[..., None] + (c * .03)[..., None]
    # varnish yellowing + uneven grime
    yv = nrm(noise(h, w, seed + 8, sx=500, octaves=3))
    tint = f3((255, 226, 150))
    k = ((.55 + .35 * yv) * varnish)[..., None]
    a = a * (1 - k + k * tint) * .93 + f3((30, 22, 8)) * .55 * k
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)) / (.12 * max(h, w))
    a = a * (.70 + .30 * np.clip(edge, 0, 1) ** .5)[..., None]
    sp = rng(seed + 9).random((h, w)) > .9994
    sp = ndi.gaussian_filter(sp.astype(np.float32), 1.0) * 6
    a = a * (1 - np.clip(sp, 0, 1) * .5)[..., None]
    return np.clip(a, 0, 1)


def save(a_or_img, name):
    im = a_or_img if isinstance(a_or_img, Image.Image) else to_img(a_or_img)
    p = os.path.join(OUT, name)
    im.save(p, optimize=True)
    print('wrote', name, im.size, im.mode, os.path.getsize(p) // 1024, 'KB', flush=True)
    return p
