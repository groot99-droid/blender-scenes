"""Run every generator (in parallel), then write manifest.json and the contact sheet _sheet.png.
Usage: python make_all.py            (regenerate everything)
       python make_all.py --sheet    (only manifest + contact sheet from existing PNGs)"""
import json, os, subprocess, sys
from PIL import Image, ImageDraw
from castle_lib import OUT, HERE, font

ITEMS = [
    ('banner_01_eagle_per_pale.png', 'banner', 0.9, 2.7, 'Per pale gules and sable, an eagle displayed Or'),
    ('banner_02_fleurs_chevron.png', 'banner', 0.9, 2.7, 'Azure, a chevron Or between three fleurs-de-lis argent'),
    ('banner_03_quarterly_tower_wolf.png', 'banner', 0.9, 2.7, 'Quarterly gules and argent, towers Or and wolf heads sable'),
    ('banner_04_stags_bend.png', 'banner', 0.9, 2.7, 'Vert, a bend argent between two stag heads caboshed Or'),
    ('banner_05_keys_cross.png', 'banner', 0.9, 2.7, 'Argent, a cross gules between four pairs of crossed keys azure'),
    ('banner_06_lion_bordure.png', 'banner', 0.9, 2.7, 'Azure, a lion rampant Or within a bordure compony'),
    ('tapestry_great_unicorn_hunt.png', 'tapestry', 5.0, 3.0, 'The Unicorn in the Enclosure with a Stag Hunt (millefleurs)'),
    ('tapestry_achievement.png', 'tapestry', 2.2, 2.2, 'Armorial achievement, motto E TENEBRIS LUX'),
    ('tapestry_tree_of_life.png', 'tapestry', 2.2, 2.2, 'Tree of Life verdure'),
    ('tapestry_diaper.png', 'tapestry', 2.2, 2.2, 'Lozenge diaper hanging with lions, towers and fleurs-de-lis'),
    ('glass_01_king.png', 'glass', 1.0, 2.5, 'Lancet: a king under a canopy (Rex Justus)'),
    ('glass_02_lady_lux.png', 'glass', 1.0, 2.5, 'Lancet: a veiled lady with palm and book (Fiat Lux)'),
    ('glass_03_arms_roundel.png', 'glass', 1.0, 2.5, 'Lancet: quartered arms in a roundel on quarries'),
    ('glass_04_medallions.png', 'glass', 1.0, 2.5, 'Lancet: three quatrefoil medallions (eagle, lion, stag)'),
    ('painting_01_ancestor_baron.png', 'painting', 0.9, 1.2, 'Ancestor portrait: the Baron, aetatis 57, 1611'),
    ('painting_02_ancestor_lady.png', 'painting', 0.9, 1.2, 'Ancestor portrait: the Baroness, aetatis 49, 1634'),
    ('painting_03_castle_at_dusk.png', 'painting', 1.8, 1.2, 'The castle on its crag at dusk'),
]


def manifest():
    out = []
    for f, kind, wm, hm, title in ITEMS:
        im = Image.open(os.path.join(OUT, f))
        e = dict(file=f, kind=kind, width_px=im.width, height_px=im.height, suggested_width_m=wm, suggested_height_m=hm,
                 has_alpha=im.mode == 'RGBA', title=title)
        if kind == 'glass':
            e['glow_file'] = f.replace('.png', '_glow.png')
        out.append(e)
    with open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2)
    return out


def sheet():
    SW, pad = 2400, 14
    rows = [([i for i in ITEMS if i[1] == 'banner'] + [i for i in ITEMS if i[1] == 'glass'], 760),
            ([ITEMS[6]] + [i for i in ITEMS if i[1] == 'painting'][2:], 640),
            (ITEMS[7:10] + [i for i in ITEMS if i[1] == 'painting'][:2], 520),
            ([(i[0].replace('.png', '_glow.png'), 'glow') for i in ITEMS if i[1] == 'glass'], 420)]
    tiles, Htot = [], pad
    for items, rh in rows:
        ims = []
        for it in items:
            names = [it[0]] + ([it[0].replace('.png', '_glow.png')] if it[1] == 'glass' and False else [])
            for nme in names:
                im = Image.open(os.path.join(OUT, nme))
                ims.append((nme, im))
        tw = sum(im.width * rh / im.height for _, im in ims) + pad * (len(ims) + 1)
        k = min(1.0, SW / tw)
        tiles.append((ims, rh * k))
        Htot += int(rh * k) + pad + 26
    sh = Image.new('RGB', (SW, Htot), (84, 84, 90))
    d = ImageDraw.Draw(sh)
    f = font(15, 'georgia.ttf')
    y = pad
    for ims, rh in tiles:
        x = pad
        for nme, im in ims:
            w = int(im.width * rh / im.height)
            t = im.resize((w, int(rh)), Image.LANCZOS)
            if t.mode == 'RGBA':
                sh.paste(t, (x, y), t)
            else:
                sh.paste(t.convert('RGB'), (x, y))
            d.text((x, y + int(rh) + 4), nme.replace('.png', '')[:int(w / 8)], font=f, fill=(230, 230, 230))
            x += w + pad
        y += int(rh) + pad + 26
    sh.save(os.path.join(OUT, '_sheet.png'))
    print('sheet', sh.size)


if __name__ == '__main__':
    if '--sheet' not in sys.argv:
        jobs = [['gen_banners.py'], ['gen_tapestries.py', 'great'], ['gen_tapestries.py', 'achievement', 'tree', 'diaper'],
                ['gen_glass.py', 'king', 'lady'], ['gen_glass.py', 'arms', 'med'], ['gen_paintings.py']]
        ps = [subprocess.Popen([sys.executable, os.path.join(HERE, j[0])] + j[1:], cwd=HERE) for j in jobs]
        if any(p.wait() for p in ps):
            sys.exit('a generator failed')
    manifest()
    sheet()
    tot = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
    print('total output MB: %.1f' % (tot / 1e6))
