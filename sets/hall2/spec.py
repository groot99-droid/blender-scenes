"""Shared measurements and rules for the great hall rebuild (hall2). Read this first; do not edit it.

Metres. x runs east along the hall, y north, floor at z = 0. Inner wall faces are at x = X0/X1 and y = Y0/Y1;
walls grow OUTWARD from those faces by WALL_T. Everything a camera inside the hall can see must be real geometry.
"""
L, W, EAVE, RIDGE = 28.0, 14.0, 7.5, 11.0
X0, X1, Y0, Y1 = -L / 2, L / 2, -W / 2, W / 2
WALL_T = 1.0
BAYS = 6
BAY = L / BAYS
TRUSS_X = [X0 + b * BAY + (0.3 if b == 0 else -0.3 if b == BAYS else 0.0) for b in range(BAYS + 1)]   # seven trusses


def bay_centre(b):
    return X0 + (b + 0.5) * BAY


# Pointed windows, one per bay, centred on the bay. Clear opening in the inner wall face:
WINDOW = dict(half_w=0.85, sill=2.4, spring=5.6, apex=6.9)       # straight jambs sill..spring, pointed arch to the apex
WINDOW_BAYS = {1: (0, 1, 4, 5), -1: (0, 1, 2, 3, 4, 5)}          # side +1 = north wall (y = Y1), -1 = south wall (y = Y0)
# masonry leaves each opening as a clean hole right through the wall, cut 0.25 m larger all round than WINDOW
# (a "rough opening"); the windows part owns everything inside that hole: splayed reveal stones, mouldings, tracery, lead, glass, sill.
ROUGH = 0.25

# Great hearth, centre of the north wall (bays 2 and 3 have no windows). The hearth part owns this whole envelope.
HEARTH = dict(x0=-3.3, x1=3.3, y_front=Y1 - 1.5, y_back=Y1, open_x0=-2.0, open_x1=2.0, lintel=3.1, top=EAVE)
DAIS = dict(x0=X1 - 4.5, x1=X1, top=0.3)                        # raised floor at the east end
GALLERY = dict(x_front=X0 + 4.2, floor=3.9, rail=1.0)           # gallery over the screens passage at the west end
STAIR = dict(x_top=X0 + 4.2, x_foot=X0 + 8.4, y0=Y0, y1=Y0 + 1.2, steps=14)   # up the south wall to the gallery
DOOR = dict(x=X0, y0=-1.4, y1=1.4, top=3.6)                     # great door, west wall, under the gallery
WAINSCOT_H = 2.0                                                # oak panelling on the long walls up to here
TABLE = dict(x0=-8.0, x1=7.0, y=0.0, half_w=0.6, top=0.86, bench_y=1.1, bench_top=0.48)
CHANDELIERS = dict(xs=(-8.5, -1.0, 6.5), z=5.6, r=1.3)
TORCH_Z = 2.45                                                  # wall torches on the piers between bays (x = X0 + b * BAY)
BANNER_TOP = 6.9

# The four existing cameras (location, look-at, lens mm). Final frames are taken from these and from close-ups near them.
CAMERAS = {
    "Door": ((X0 + 5.6, -0.4, 1.7), (X1, 0.6, 3.2), 18),
    "Gallery": ((X0 + 3.9, 2.55, GALLERY["floor"] + 1.65), (5, -1.5, 1.5), 18),      # at the rail, looking over it down the hall
    "Hearth": ((-5.5, -5.2, 1.6), (0.6, Y1 - 1.0, 2.2), 22),
    "Dais": ((X1 - 2.0, -3.0, 2.0), (-6, 0.5, 1.6), 20),
}

LOOK = """Gothic horror, film quality: the great hall of Frankenstein's castle in an SCP story. Think the 1930s Universal
and 1950s-60s Hammer castle interiors, built as a real, heavy, old place and not a stage flat. Cold blue night through
the windows against orange firelight; deep shadow between. Everything old and a little neglected: soot above the fire
and the torches, worn and cracked flagstones, chipped arrises on the stone, split and darkened oak, tarnished pewter,
candles guttered into heavy wax, frayed and faded cloth, cobwebs in the high corners. Carved grotesques and pointed
arches are welcome; cartoon or game-asset looks are not. Nothing may be a flat plane with a picture standing in for
shape that a camera 1 m away would see."""

OWNS = {
    "masonry": "the four walls as individual stones (inner faces, 1 m thick), gable ends, piers/shafts between bays, string course, "
               "the stone surround of the great door and the door itself (oak planks, iron straps, studs). Leaves rough openings for windows; "
               "plain backing wall behind the hearth envelope.",
    "windows": "everything inside each rough window opening: splayed reveal stones, moulded jambs and arch, tracery, lead cames, glass, sill.",
    "roof": "seven trusses at TRUSS_X with their stone corbels, wall plates, purlins, ridge, common rafters, roof boarding seen from below.",
    "hearth": "the whole HEARTH envelope: jambs, lintel, carved hood up to the eaves, fireback, hearth stone, firedogs, logs, ash, soot, the fire itself.",
    "floor": "flagstone floor wall to wall, the dais and its step(s), rushes/straw and floor dirt. Not the stair.",
    "joinery": "west gallery (floor, posts, carved screen with two openings, balustrade), the stair, oak wainscot on the long walls "
               "(not across the hearth envelope, not across the stair), the long table and two benches.",
    "metalwork": "three wheel chandeliers with chains, candles and flames; wall torch brackets with flames on the piers; everything laid on the "
                 "table (plates, goblets, candlesticks, knives, jugs, trenchers); fire-irons beside the hearth.",
    "furnishings": "the feast laid on the long table (three spreads centred x = -4.2, 0.4, 4.6), four tall floor candelabra "
                   "(two flanking the hearth, two on the dais) with candles and flames, and the two high chairs at the table ends.",
    "cloth": "banners hung above each pier, the great tapestry behind the dais (east wall), hangings on the west wall above the gallery, a table runner.",
}
