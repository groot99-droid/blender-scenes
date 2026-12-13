"""setkit.glass: leaded lights. Built on hall2/windows.py: lead cames are raised geometry and every piece of glass is its
own slightly tilted pane; old glass passes moonlight (put some light outside every side that has windows).
"""
import math
import random
from types import SimpleNamespace

from mathutils import Matrix

from . import core, mats

_MESH = {}
_PARAMS = {}


def _alive(key):
    me = _MESH.get(key)
    try:
        return me if me is not None and me.name else None
    except ReferenceError:
        return None


def gothic_window(col, name, centre, outward, half_w=0.85, sill=2.4, spring=5.6, apex=6.9, rough=0.25, seed=1, style=None, webs=True):
    """Everything inside a pointed window opening in a wall 1 m thick: a splayed reveal of separate stones (jamb courses
    and voussoirs), a sloping sill, moulded bar tracery (two cusped lights and a quatrefoil eye), iron saddle bars, lead
    cames, every pane of glass, and dusty cobwebs. centre: the point on the INNER wall face under the middle of the
    window at floor level; outward: horizontal unit vector out through the wall. half_w/sill/spring/apex: the clear
    opening on the inner face (half_w about 0.6 to 1.0). The wall must leave a hole `rough` larger all round:
    stone.opening(c, half_w + rough, sill - rough, spring, apex + rough). style 0..9 picks the glazing (1 = plain and
    much mended, 5 = green chequer, others have borders, shields or roundels); default varies with seed. Returns the objects."""
    W = core.src("windows")
    M = mats.leaded()
    key = (round(half_w, 4), round(sill, 4), round(spring, 4), round(apex, 4), round(rough, 4))
    if _alive(key + ("Tracery",)) is None or key not in _PARAMS:          # the tracery builder also fills in parts of p the glazing needs
        _PARAMS[key] = W._params(SimpleNamespace(WINDOW=dict(half_w=half_w, sill=sill, spring=spring, apex=apex), ROUGH=rough))
        _MESH.pop(key + ("Tracery",), None)
    p = _PARAMS[key]
    shared = {}
    for part, make in (("Tracery", lambda n: W._tracery_mesh(p, n, M)), ("Stone%d" % (seed % 3), lambda n: W._stone_mesh(p, 11 + 12 * (seed % 3), n, M)),
                       ("Iron", lambda n: W._iron_mesh(p, n, M))):
        me = _alive(key + (part,))
        if me is None:
            me = _MESH[key + (part,)] = make(f"{name}_{part}_mesh")
        shared[part[:5] if part.startswith("Stone") else part] = me
    rng = random.Random(7919 * (seed + 1))
    cells = W._glazing(p, rng, W._style(rng, seed if style is None else style))
    gm, lm = W._glass_and_lead(p, cells, rng, (name + "_Glass", name + "_Lead"), M)
    z = (0.0, 0.0, 1.0)
    x = (outward[1], -outward[0], 0.0)                         # local +y must be `outward`
    Mx = core.frame_matrix((centre[0], centre[1], centre[2] if len(centre) > 2 else 0.0), x, z)
    out = [core.link(col, name + "_Stone", shared["Stone"]), core.link(col, name + "_Tracery", shared["Tracery"]), core.link(col, name + "_Iron", shared["Iron"]),
           core.link(col, name + "_Glass", gm), core.link(col, name + "_Lead", lm)]
    if webs:
        out.append(core.link(col, name + "_Web", W._web_mesh(p, rng, name + "_Web", M)))
    for o in out:
        o.matrix_world = Mx
    return out


def leaded_panel(col, name, origin, along, width, height, seed=1, quarry=(0.105, 0.158), accent=0.03, chequer=None, broken=2):
    """A flat rectangular leaded light of diamond quarries: raised lead cames, each pane its own tilted piece of old
    greenish-white glass, a few coloured, some cracked, `broken` of them missing. origin: bottom middle of the panel;
    it stands upright along `along`. chequer: an (r, g, b) to tint alternate quarries. For lanterns, cupboard doors,
    small casements, a skylight (rotate the objects). Returns [glass, lead]."""
    W = core.src("windows")
    rng = random.Random(seed)
    st = dict(qw=quarry[0], qh=quarry[1], chequer=bool(chequer), chq=chequer or (0.8, 0.85, 0.62), accent=accent)
    x0, x1 = -width / 2, width / 2
    region = [(x0, 0.0), (x1, 0.0), (x1, height), (x0, height)]

    def inside(x, z):
        return x0 - 1e-9 <= x <= x1 + 1e-9 and -1e-9 <= z <= height + 1e-9
    cells = []
    n = int(math.ceil(width / (8 * quarry[0])))
    for k in range(n):
        xa, xb = x0 + (x1 - x0) * k / n, x0 + (x1 - x0) * (k + 1) / n
        strip = [(xa, 0.0), (xb, 0.0), (xb, height), (xa, height)]
        W._quarries(cells, strip if n > 1 else region, (lambda x, z, xa=xa, xb=xb: xa - 1e-9 <= x <= xb + 1e-9 and inside(x, z)), (xa + xb) / 2, 0.0, height, 0.0, rng, st)
    for c in rng.sample(cells, min(len(cells), 3 + len(cells) // 12)):
        c["crack"] = True
    for c in rng.sample(cells, min(len(cells), broken)):
        c["kind"] = 2
    gm, lm = W._glass_and_lead(None, cells, rng, (name + "_Glass", name + "_Lead"), mats.leaded())
    Mx = core.frame_matrix(origin, along) @ Matrix.Translation((0.0, -W.GY, 0.0))
    out = [core.link(col, name + "_Glass", gm), core.link(col, name + "_Lead", lm)]
    for o in out:
        o.matrix_world = Mx
    return out
