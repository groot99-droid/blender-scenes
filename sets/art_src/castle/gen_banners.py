"""Six heraldic banners, 1024x3072 RGBA, woven cloth with embroidered charges and gold borders."""
import sys
from castle_lib import *

W, H = 1024, 3072
BW = 66          # gold border width
HEM = 150

SPECS = [
    dict(name='banner_01_eagle_per_pale', title='Per pale gules and sable, an eagle displayed Or', div='pale',
         cols=('madder', 'black'), charges=[('eagle', .5, .29, .76, 'gold')], tail='swallow', seed=101,
         inset=('woad', 'madder')),
    dict(name='banner_02_fleurs_chevron', title='Azure, a chevron Or between three fleurs-de-lis argent',
         div='chevron', cols=('woad', 'weld'),
         charges=[('fleur', .27, .155, .30, 'ivory'), ('fleur', .73, .155, .30, 'ivory'), ('fleur', .5, .52, .36, 'ivory')],
         tail='point', seed=102, inset=('madder', 'woad')),
    dict(name='banner_03_quarterly_tower_wolf', title='Quarterly gules and argent, towers Or and wolf heads sable',
         div='quarterly', cols=('madder', 'ivory'),
         charges=[('tower', .27, .185, .30, 'gold'), ('wolf', .73, .185, .32, 'black'), ('wolf', .27, .52, .32, 'black'),
                  ('tower', .73, .52, .30, 'gold')], tail='swallow', seed=103, inset=('black', 'madder')),
    dict(name='banner_04_stags_bend', title='Vert, a bend argent between two stag heads caboshed Or', div='bend',
         cols=('green', 'ivory'), charges=[('stag', .68, .165, .40, 'gold'), ('stag', .32, .55, .40, 'gold')],
         tail='point', seed=104, inset=('madder', 'green')),
    dict(name='banner_05_keys_cross', title='Argent, a cross gules between four pairs of crossed keys azure',
         div='cross', cols=('ivory', 'madder'),
         charges=[('keys', .24, .165, .30, 'woad'), ('keys', .76, .165, .30, 'woad'), ('keys', .24, .44, .30, 'woad'),
                  ('keys', .76, .44, .30, 'woad')], tail='swallow', seed=105, inset=('woad', 'madder')),
    dict(name='banner_06_lion_bordure', title='Azure, a lion rampant Or within a bordure compony argent and gules',
         div='bordure', cols=('woad', 'ivory', 'madder'), charges=[('lion', .5, .34, .70, 'gold')], tail='point',
         seed=106, inset=('green', 'woad')),
]


def gold_tex(xx, yy, seed, ang=0.0):
    h, w = xx.shape
    ph = noise(h, w, seed, sx=40, octaves=2) * 4
    s = np.sin(2 * np.pi * (yy * math.cos(ang) + xx * math.sin(ang)) / 2.6 + ph)
    g = rng(seed).random((h, w)).astype(np.float32)
    glint = (g > .985) * .5
    return .74 + .26 * s + glint


def make(spec):
    seed = spec['seed']
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx = W / 2
    # ---- silhouette
    m = Image.new('L', (W * 2, H * 2), 0)
    d = ImageDraw.Draw(m)
    if spec['tail'] == 'swallow':
        pts = [(0, 0), (W, 0), (W, H), (cx, H - .15 * H), (0, H)]
    else:
        pts = [(0, 0), (W, 0), (W, H - .16 * H), (cx, H), (0, H - .16 * H)]
    d.polygon([(x * 2, y * 2) for x, y in pts], fill=255)
    alpha = arr(m.resize((W, H), Image.LANCZOS))
    inside = alpha > .5
    e = ndi.distance_transform_edt(np.pad(inside, 1)[1:-1, 1:-1] if False else inside).astype(np.float32)
    e = np.minimum(e, np.minimum(xx + 1, W - xx))      # sides count as edges
    # ---- field division
    div = spec['div']
    C = [f3(PAL[c]) for c in spec['cols']]
    lbl = np.zeros((H, W), np.int32)
    if div == 'pale':
        lbl = (xx > cx).astype(np.int32)
    elif div == 'chevron':
        yc = .27 * H + np.abs(xx - cx) * .75
        lbl = ((yy > yc) & (yy < yc + .075 * H)).astype(np.int32)
    elif div == 'quarterly':
        lbl = (((xx > cx).astype(np.int32) + np.floor((yy - HEM * .2) / (.335 * H)).astype(np.int32)) % 2)
    elif div == 'bend':
        f = yy - (.14 * H + xx * (.40 * H / W))
        lbl = (np.abs(f) < .058 * H).astype(np.int32)
    elif div == 'cross':
        lbl = ((np.abs(xx - cx) < 84) | (np.abs(yy - .305 * H) < 84)).astype(np.int32)
    elif div == 'bordure':
        bd = (e > BW - 2) & (e < BW + 112)
        chk = ((np.floor(xx / 128) + np.floor((yy + 40) / 128)) % 2).astype(np.int32)
        lbl = np.where(bd, 1 + chk, 0)
    img = np.zeros((H, W, 3), np.float32)
    for i, c in enumerate(C):
        img[lbl == i] = c
    # tone-on-tone damask in the field
    u, v = xx / 170.0, yy / 250.0
    f = np.cos(2 * np.pi * u) * np.cos(2 * np.pi * v)
    f2 = np.cos(2 * np.pi * (u + .5)) * np.cos(2 * np.pi * (v + .5))
    dm = ((f > .62) | (np.abs(f) < .07) | ((f2 > .86))).astype(np.float32)
    dm = ndi.gaussian_filter(dm, 1.2)
    lum = img.mean(-1)
    img *= (1 + dm * np.where(lum > .5, -.10, .16))[..., None]
    relief = np.zeros((H, W), np.float32)
    shadow = np.zeros((H, W), np.float32)
    gold = f3(PAL['gold'])
    gt = gold_tex(xx, yy, seed + 1)
    # cord along division lines
    edge = (ndi.maximum_filter(lbl, 7) != ndi.minimum_filter(lbl, 7)).astype(np.float32)
    edge = ndi.gaussian_filter(edge, 1.0)
    cord = np.clip(edge * 1.5, 0, 1)
    tw = .7 + .3 * np.sin(2 * np.pi * (xx + yy) / 7.0)
    img = img * (1 - cord[..., None]) + (gold * 1.0) * (tw * cord)[..., None]
    relief += bevel(cord, 2.0) * .5
    # ---- charges
    cmask_all = np.zeros((H, W), np.float32)
    for (name, fx, fy, fs, cname) in spec['charges']:
        size = int(fs * W)
        t = charge_tile(name, size, (255, 255, 255), (0, 0, 0))
        rgb, mk = t.arrays()
        x0, y0 = int(fx * W - size / 2), int(fy * H - size / 2)
        sl = (slice(y0, y0 + size), slice(x0, x0 + size))
        col = f3(PAL[cname])
        det = rgb[..., 0]
        sub = img[sl]
        if cname == 'gold':
            body = gold[None, None, :] * (gt[sl] * 1.08)[..., None]
        else:
            ang = rng(seed + size).uniform(.5, 1.0)
            ph = noise(size, size, seed + 3, sx=30, octaves=2) * 5
            st = np.sin(2 * np.pi * (xx[sl] * math.cos(ang) + yy[sl] * math.sin(ang)) / 3.2 + ph)
            body = col[None, None, :] * (1 + .13 * st)[..., None]
        body = body * (.30 + .70 * det)[..., None]
        # couched cord outline
        ring = np.clip(ndi.gaussian_filter((ndi.binary_dilation(mk > .5, iterations=4)).astype(np.float32), .8) - mk, 0, 1)
        rcol = gold * .55 if cname == 'gold' else f3((40, 30, 24))
        sub = sub * (1 - ring[..., None]) + rcol * ring[..., None]
        sub = sub * (1 - mk[..., None]) + body * mk[..., None]
        img[sl] = sub
        full = np.maximum(mk, ring)
        relief[sl] += bevel(full, 5.0) * 1.0 + bevel(mk, 1.5) * .35
        cmask_all[sl] = np.maximum(cmask_all[sl], full)
    sh = ndi.gaussian_filter(np.roll(cmask_all, (10, 7), (0, 1)), 7) * (1 - cmask_all)
    shadow += sh * .38
    # ---- gold border following the edge
    band = np.clip((BW - e) / 1.5, 0, 1)
    s = yy + xx * .0
    P = 104.0
    dc, hw = BW * .5, BW * .5 - 17
    lz = np.abs(((s % P) / P) - .5) * 2
    dn = np.abs(e - dc) / hw
    loz = ((lz * .95 + dn) < .82) & (dn < 1)
    pearl = (np.hypot((lz - 1) * P * .5, e - dc) < 6.5)
    core = (np.hypot(lz * P * .5, e - dc) < 6)
    cordz = ((e > 7) & (e < 15)) | ((e > BW - 15) & (e < BW - 7))
    I0, I1 = f3(PAL[spec['inset'][0]]), f3(PAL[spec['inset'][1]])
    alt = (np.floor(s / P) % 2)[..., None]
    bcol = gold[None, None, :] * gt[..., None]
    rope = .62 + .42 * np.sin(2 * np.pi * (s + e * 1.3) / 8.0)
    bcol = np.where(cordz[..., None], gold * rope[..., None] * 1.1, bcol)
    bcol = np.where(loz[..., None], np.where(alt > 0, I0, I1) * (1 + .1 * np.sin(yy * 2.2))[..., None], bcol)
    bcol = np.where(core[..., None], gold * 1.15, bcol)
    bcol = np.where(pearl[..., None], f3(PAL['ivory']) * 1.02, bcol)
    bcol = np.where((e < 5)[..., None], gold * .5, bcol)
    img = img * (1 - band[..., None]) + bcol * band[..., None]
    orn = (cordz | core | pearl | (~loz & (dn < 1) & (e < BW))).astype(np.float32) * band
    relief += bevel(orn, 1.6) * .8 + bevel(band, 2.5) * .8
    shadow += np.clip(ndi.gaussian_filter(band, 6) - band, 0, 1) * .5
    # ---- hem at the top
    hem = np.clip((HEM - yy) / 2, 0, 1)
    hc = f3(PAL[spec['inset'][0]]) * .8
    hcol = np.broadcast_to(hc, img.shape).copy()
    line = (np.abs(yy - (HEM - 10)) < 5) | (np.abs(yy - 12) < 5)
    hcol = np.where(line[..., None], gold * rope[..., None], hcol)
    stitch = (np.abs(yy - (HEM - 30)) < 2.5) & ((xx % 22) < 13)
    hcol = np.where(stitch[..., None], f3(PAL['ivory']) * .9, hcol)
    dia = (np.abs(((xx + yy) % 60) - 30) < 3) | (np.abs(((xx - yy) % 60) - 30) < 3)
    hcol = np.where((dia & (yy > 22) & (yy < HEM - 40))[..., None], gold * gt[..., None] * .95, hcol)
    img = img * (1 - hem[..., None]) + hcol * hem[..., None]
    relief += bevel(hem, 3) * .6
    shadow += np.clip(ndi.gaussian_filter(hem, 8) - hem, 0, 1) * .5
    img = img * (1 - np.clip(shadow, 0, .6))[..., None]
    img = img * (1 + .30 * np.clip(relief, -1, 1))[..., None]
    # ---- cloth
    wv = cloth_weave(H, W, seed + 10, p=3)
    img *= (.74 + .34 * wv)[..., None]
    slub = noise(H, W, seed + 11, sx=110, sy=2.2, octaves=2) - .5
    slub2 = noise(H, W, seed + 12, sx=2.2, sy=160, octaves=2) - .5
    img *= (1 + slub * .22 + slub2 * .14)[..., None]
    un = noise(H, W, seed + 13, sx=260, octaves=4) - .5
    img *= (1 + un * .22)[..., None]
    hue = noise(H, W, seed + 14, sx=420, octaves=3) - .5
    img[..., 0] *= 1 + hue * .10
    img[..., 2] *= 1 - hue * .14
    fade = nrm(noise(H, W, seed + 15, sx=520, sy=900, octaves=4)) ** 1.8 * .45
    lumi = img.mean(-1, keepdims=True)
    faded = (img * .5 + lumi * .5) * .92 + f3((166, 150, 118)) * .2
    img = img * (1 - fade[..., None]) + faded * fade[..., None]
    st = stains(H, W, seed + 16, n=7, size=.09)
    img = img * (1 - st[..., None] * .30) + f3((84, 66, 40)) * st[..., None] * .12
    # soft vertical folds, deeper towards the free end
    r = rng(seed + 17)
    fold = np.zeros((H, W), np.float32)
    for lam, amp in ((560, 1.0), (330, .7), (190, .45), (118, .22)):
        ph = r.uniform(0, 6.28)
        drift = np.sin(yy / r.uniform(500, 900) + r.uniform(0, 6)) * r.uniform(.5, 1.3)
        fold += amp * np.sin(2 * np.pi * xx / lam + ph + drift)
    fold /= 2.0
    depth = .55 + .65 * (yy / H)
    img *= (1 + .20 * fold * depth - .10 * depth * np.clip(-fold, 0, 1) ** 2)[..., None]
    img *= (1 - .25 * np.clip(1 - e / 14, 0, 1) * (1 - hem))[..., None]
    img *= (1 - .18 * (yy / H) ** 2)[..., None]       # dust and soot towards the tails
    img = img * f3((250, 242, 226)) + f3((10, 8, 5)) * .5
    # frayed edge
    fr = noise(H, W, seed + 18, sx=3, octaves=2)
    alpha = alpha * np.where((e < 3.2) & (fr > .58) & (yy > HEM), 0, 1)
    out = np.dstack([np.clip(img, 0, 1), alpha])
    save(Image.fromarray((out * 255 + .5).astype(np.uint8), 'RGBA'), spec['name'] + '.png')


if __name__ == '__main__':
    sel = sys.argv[1:]
    for sp in SPECS:
        if not sel or any(s in sp['name'] for s in sel):
            make(sp)
