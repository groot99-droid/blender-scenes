"""Shared measurements and rules for the castle exterior rebuild (exterior2). Read this first; do not edit it.

Metres. x runs east, y north, z = 0 is the courtyard. The valley floor lies near z = -46. The road comes from the west along a
rock causeway, over a drawbridge, through the gatehouse. Walls are walked ANTICLOCKWISE (outside on the right).
The CASTLE AND LAND are built by castle_exterior2.build_room() from setkit.castle and setkit.landscape; the parts in OWNS
are built by builders.
"""
import math

import numpy as np

# ---- land ---------------------------------------------------------------------------------------------------------------
CRAG = [(-37, -6), (-36, -16), (-34, -27), (-22, -30), (-5, -32), (12, -31.5), (27, -29), (39, -24), (41, -8), (41, 10), (40, 24), (24, 29), (4, 32), (-16, 29),
        (-31, 28), (-36, 14), (-37, 7)]
CAUSEWAY = [(-42.5, -4), (-42.5, 6), (-58, 6.5), (-76, 3.5), (-98, -6), (-128, -12), (-128, -28), (-102, -22), (-80, -11.5), (-62, -6.5)]
TERRACE = [(-34, -34), (-34, -16), (-44, -11), (-60, -13), (-72, -20), (-74, -34), (-66, -44), (-48, -45)]      # the graveyard
ROAD = [(-128, -20), (-100, -14), (-79, -4), (-60, 0.2), (-42, 1)]
VALLEY = -46.0


def _s(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ward_z(x, y):
    """Ground on the castle rock: level inside the walls, falling away outside the south and east walls."""
    x = np.asarray(x, float)
    return -5.5 * _s(-22.6, -28.0, y) * (1 + 0.15 * np.sin(x * 0.21 + 1) + 0.12 * np.sin(x * 0.55) + 0.1 * np.sin(x * 1.27 + 2)) - 2.5 * _s(33.5, 39.0, x) - 2.0 * _s(23.5, 29.0, y) - 1.0 * _s(-34.0, -37.0, x)


def road_z(x, y):
    return np.minimum(0.0, 0.11 * (np.asarray(x, float) + 43.0)) - 0.02


def terrace_z(x, y):
    """Ground of the graveyard: a lumpy shelf falling to the south-west. Stand things on build_room's finer ground with ground_z()."""
    return -7.2 + 0.06 * (np.asarray(x, float) + 38.0) + 0.05 * (np.asarray(y, float) + 20.0)


SPURS = [((-15, -41), 7.0, -14.0), ((9, -43), 6.0, -20.0), ((34, -35), 7.5, -10.5), ((-31, -46), 8.0, -17.0), ((48, -8), 7.0, -15.0), ((46, 22), 6.5, -12.0), ((22, -47), 5.0, -29.0), ((-41, -27), 4.0, -3.8), ((-42.5, -15), 3.2, -4.2)]      # rock
# pinnacles standing against the crag: (centre, radius, top)


# ---- the castle (plan points are on OUTER faces or tower centres) --------------------------------------------------------
GATE = dict(x=-34.8, y=1.0, half=1.5, spring=2.5, apex=4.4, drums=((-33.0, 6.0), (-33.0, -4.0)), r=3.3, top=12.0, back=-28.0)
BRIDGE = dict(length=7.6, width=3.3)                                        # drawbridge from x = -35.2 west to the causeway
# The great hall, matching hall2/spec.py: hall (x, y, z) stands at world (x + 2, y - 14, z + 0.5); walls 1 m thick.
HALL = dict(x0=-13.0, x1=17.0, y0=-22.0, y1=-6.0, floor=0.5, eaves=8.8, ridge=18.5, centre=(2.0, -14.0))
HALL_BAYS = [2.0 - 14.0 + (b + 0.5) * 28.0 / 6 for b in range(6)]            # window centres, x
HALL_NORTH = (0, 1, 4, 5)                                                   # bays with a window on the courtyard side; the hearth chimney is in the middle
HALL_WIN = dict(half_w=0.85, sill=2.9, spring=6.1, apex=7.4)
# The keep: a square ruined base with the round laboratory tower of lab2/spec.py rising out of it.
KEEP = dict(x0=13.5, x1=30.5, y0=-0.5, y1=16.5, top=21.0, centre=(22.0, 8.0))
LAB = dict(centre=(22.0, 8.0), floor=30.0, r=7.2, z0=13.0, top=43.4)           # outer radius = lab2 RAD + wall; lab2 z = world z - 30
LAB_WINDOWS = dict(angles=(22.5, 67.5, 112.5, 157.5, 247.5, 292.5, 337.5), half_w=0.7, sill=33.0, spring=39.0, apex=40.0)
HATCH = dict(half=1.6, curb=42.4, deck=43.5)                                 # the open roof hatch over the middle of the laboratory, curb radius 2.3
TURRET = dict(centre=(14.1, 5.1), r=1.9, z0=-0.5, top=50.0)                   # the stair turret against the lab tower (lab door and stair side)
MAST_TOP = 61.0
TOWERS = {                                                                  # name: (x, y, radius, z0, height, roof height, lean per metre, roof lean)
    "SW": (-29.0, -21.0, 3.5, -9.0, 20.5, 0.0, (0.0, 0.0), (0, 0)),
    "SE": (32.0, -19.0, 3.8, -9.0, 25.0, 12.0, (0.012, -0.018), (0.9, -0.5)),
    "NE": (34.0, 19.0, 3.0, -5.0, 17.0, 0.0, (0.0, 0.0), (0, 0)),
    "N": (4.0, 25.0, 2.6, -5.0, 20.0, 9.0, (-0.02, 0.01), (-0.7, 0.2)),
    "NW": (-27.0, 22.0, 3.2, -5.0, 19.0, 10.0, (-0.03, 0.012), (-1.0, 0.3)),
}
WALL_TOP = 8.5
RANGE = dict(x0=-11.0, x1=7.0, y0=15.5, y1=22.0, eaves=4.2, ridge=9.2)         # kitchens and stable against the north wall
WELL = (-9.0, 4.5)

# Builder positions -------------------------------------------------------------------------------------------------------
GRAVES = dict(area=[(-66, -38), (-46, -38), (-46, -19), (-48, -15), (-60, -17), (-68, -24)], open_grave=(-52.0, -27.5), lychgate=(-56.0, -15.5), path=[(-56, -13), (-55, -22), (-49, -30)])
TORCHES = (((-34.85, 3.4, 3.1), (-1, 0, 0)), ((-34.85, -1.4, 3.1), (-1, 0, 0)), ((-27.95, 3.6, 3.0), (1, 0, 0)), ((13.45, 10.2, 2.9), (-1, 0, 0)), ((13.45, 5.8, 2.9), (-1, 0, 0)),
           ((-2.6, -5.95, 2.9), (0, 1, 0)), ((6.7, -5.95, 2.9), (0, 1, 0)))       # (back plate, facing)

CAMERAS = {
    "Hero": ((-33.0, -110.0, -36.0), (3.0, 0.0, 9.0), 29),
    "Approach": ((-67.0, -2.2, -0.75), (-24.0, 3.0, 9.0), 24),
    "Courtyard": ((-24.5, 10.5, 1.7), (10.0, -0.5, 12.0), 17),
    "Graveyard": ((-64.0, -36.5, -7.3), (-30.0, -13.0, 5.0), 24),
    "Aerial": ((-90.0, -84.0, 70.0), (4.0, 0.0, 13.0), 29),
}

CLOSE = {
    "Gate": ((-47.0, -0.5, 1.6), (-34.8, 1.5, 4.0), 28), "Wall": ((-11.5, -3.6, 1.6), (-8.5, -6.0, 2.6), 35), "KeepDoor": ((7.0, 5.0, 1.7), (13.5, 8.2, 3.2), 24),
    "Buttress": ((-17.0, -33.0, 1.0), (6.0, -22.0, 4.0), 28), "Tower": ((2.0, -24.0, 50.0), (22.0, 8.0, 42.0), 40), "Road": ((-62.0, 1.6, -0.9), (-52.0, 0.2, -1.2), 35),
}

# Lighting presets: sky(..) arguments, sun lamps [(direction the light comes FROM, strength, colour, angle in degrees)], and levels.
MOON = (0.40, 0.80, 0.40)
PRESETS = {
    "storm": dict(sky=dict(moon=MOON, glow=1.5, glow_tight=22.0, glow_colour=(0.62, 0.76, 1.0), zenith=(0.006, 0.010, 0.022), horizon=(0.03, 0.045, 0.078), cloud_dark=(0.005, 0.0075, 0.014),
                           cloud_light=(0.075, 0.105, 0.165), cover=0.8, scale=1.1, seed=3, strength=1.0),
                  suns=[((0.40, 0.80, 0.45), 1.5, (0.62, 0.76, 1.0), 3.0), ((-0.62, -0.42, 0.72), 0.62, (0.5, 0.65, 1.0), 12.0)],
                  wet=1.0, windows=3.2, lab=5.0, torches=1.0, haze=0.00045, mist=0.5, exposure=1.35),
    "dawn": dict(sky=dict(moon=(0.62, 0.78, 0.02), glow=0.6, glow_tight=6.0, glow_colour=(1.0, 0.55, 0.28), zenith=(0.075, 0.095, 0.125), horizon=(0.19, 0.19, 0.2), cloud_dark=(0.06, 0.07, 0.088),
                          cloud_light=(0.17, 0.17, 0.18), cover=0.55, scale=0.8, band=((0.85, 0.42, 0.20), 0.16), seed=5, strength=2.2),
                 suns=[((0.62, 0.78, 0.16), 0.7, (1.0, 0.62, 0.38), 5.0), ((-0.5, -0.4, 0.75), 0.75, (0.72, 0.82, 1.0), 50.0)],
                 wet=0.6, windows=3.0, lab=4.0, torches=0.5, haze=0.0009, mist=1.6, exposure=0.75),
    "moon": dict(sky=dict(moon=(0.50, 0.80, 0.53), moon_size=0.9, moon_strength=9.0, glow=0.5, glow_tight=40.0, glow_colour=(0.55, 0.68, 1.0), zenith=(0.008, 0.014, 0.034), horizon=(0.03, 0.045, 0.08),
                          cloud_dark=(0.010, 0.014, 0.026), cloud_light=(0.06, 0.08, 0.125), cover=0.25, scale=0.8, seed=8, strength=1.0),
                 suns=[((-0.62, -0.28, 0.62), 1.0, (0.6, 0.74, 1.0), 0.6), ((0.50, 0.80, 0.53), 0.5, (0.6, 0.74, 1.0), 0.6)],
                 wet=0.35, windows=2.4, lab=3.0, torches=0.8, haze=0.0004, mist=0.9, exposure=1.4),
}

LOOK = """Gothic horror, film quality: Frankenstein's castle in the tradition of the 1931 film and its Hammer descendants, built as
a real, heavy, ruinous place on a crag: individual weathered stones, broken battlements, leaning turrets with slipped slates,
rain-wet rock, dead grass laid over by the wind, storm-bent trees. Night, lightning behind cloud, a cold rim on every edge and
warm light in a few windows; dark, but every frame readable. Nothing clean, nothing symmetrical, no toy or game-asset look.
Anything a camera sees within 1 m is real geometry."""

OWNS = {
    "room (castle_exterior2.build_room, from setkit)": "land, crag, causeway, ground, plants, trees, sky, mist; gatehouse, drawbridge, portcullis, curtain walls, towers, hall, keep, laboratory tower "
        "(walls, windows, parapet), stair turret, north range, chimneys, ivy, seven wall torches, plain stand-ins for the parts below until they exist.",
    "graveyard": "everything on the terrace: headstones, crosses, table tombs, railings, the open grave, the lychgate, crows.",
    "gatecourt": "gatehouse dressing and courtyard furniture: gargoyles, well, cart, barrels, stocks, log pile, gibbet cage, heraldic panel, steps, lanterns.",
    "towertop": "the laboratory tower above the parapet: hatch curb and leaves, hoist frame and windlass, lightning mast with its cables, insulators, stays.",
}


def lab_window_u(drum, angle):
    return math.radians(angle) * drum.r0
