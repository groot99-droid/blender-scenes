"""Shared measurements and rules for the laboratory rebuild (lab2). Read this first; do not edit it.

Metres. The room is ROUND, centred on (0, 0), floor at z = 0. Angles are compass degrees anticlockwise from +x (east);
polar(angle, radius, z) gives a point. The inner wall face is at radius RAD; the wall is 1 m thick outward.
The ROOM (floor, wall, windows, door, dome, hatch curb and leaves, gallery, stair, torches, the specimen shelving frame,
the furnace) is built by castle_lab2.build_room() from the setkit library; the parts in OWNS are built by builders.
Everything a camera inside the room can see within 1 m must be real geometry.
"""
import math

RAD, WALL_T = 6.2, 1.0
WALL_TOP = 10.6            # the wall is plumb up to here; a stone dome rises from it to the hatch
H = 12.4                   # underside of the hatch curb: the dome's eye, radius EYE
EYE = 2.3
HATCH = 1.6                # half size of the square roof hatch over the middle of the room (open to the storm)
GAL = 5.4                  # top of the gallery deck
FLOOR = -0.008             # flagstone tops lie a few millimetres below zero: stand things at this height


def polar(a_deg, r, z=0.0):
    a = math.radians(a_deg)
    return (r * math.cos(a), r * math.sin(a), z)


def facing(a_deg):
    """Unit vector pointing from the wall at this angle toward the middle of the room."""
    a = math.radians(a_deg)
    return (-math.cos(a), -math.sin(a), 0.0)


# Seven tall pointed windows (the old set had an eighth at 202.5 degrees: the head of the stair needs that wall). Clear opening on the
# inner wall face (the windows are made by setkit.glass.gothic_window):
WINDOW = dict(half_w=0.70, sill=3.0, spring=9.0, apex=10.0)
WINDOW_ANGLES = (22.5, 67.5, 112.5, 157.5, 247.5, 292.5, 337.5)
ROUGH = 0.25
# The door: west, a pointed doorway with a moulded surround and a two-leaf plank door (shut).
DOOR = dict(angle=180.0, half_w=0.6, spring=2.0, apex=2.9)
# The plain wall panels between windows are centred on 0, 45, 90, 135, 270 and 315 degrees, each about 2.3 m wide; the wall from 190 to
# 235 degrees is plain too (the stair climbs across its upper part).

# Gallery: an oak deck on cantilevered joists with an iron rail, at z = GAL, from 215 degrees anticlockwise through 0 to 145.
GALLERY = dict(a0=215.0, a1=505.0, r_in=4.7, rail=1.0)
# Stair: 18 cantilevered oak treads against the wall, climbing anticlockwise from 132 degrees (floor) to 215 (gallery).
STAIR = dict(a0=132.2, a1=215.0, steps=18, r_in=4.75)        # it crosses above the door at z about 3.4

# Where things stand. (angle, radius) is the middle of the thing's footprint on the floor unless noted.
TABLE = dict(x=0.0, y=0.0, top=1.05, length=2.3, width=1.0)             # the operating table: long way along x, head at +x
TABLE_LUGS = ((1.25, 0.6, 1.0), (1.25, -0.6, 1.0))                     # brass terminal posts on the table frame (table part) where the apparatus cables end
TERMINALS = ((0.2, 2.3), (0.2, -2.3))                                   # (x, y) of the two great terminals flanking the table, 3.9 m tall
COIL_BANK = ((30.0, 4.7), (45.0, 4.6), (60.0, 4.7))                     # three tall induction coils, north-east
RESONATORS = ((330.0, 4.85), (120.0, 4.6))                              # two Tesla-style resonant coils with toroid tops
SPARK_LADDER = (345.0, 4.3)
GENERATOR = (160.0, 3.7)                                                # generator and flywheel (keep it under 1.4 m tall north of y = 2: the stair passes over)
SWITCH_WALL = dict(angle=225.0, width=2.2, z0=0.7, z1=3.3)              # slate switchboard on the wall panel beside the door
LEYDEN_BENCH = (292.0, 5.3)                                             # a bench 2.4 m long carrying the Leyden jar battery
SHELVES = dict(angle=270.0, width=2.2, height=2.9, depth=0.36, n=5)     # oak specimen shelving on the south panel (frame by the room; jars by a builder)
FURNACE = dict(angle=90.0, radius=5.25)                                 # the furnace: log fire by the room (castle_lab2.build_room), everything else by lab2/furnace.py
TORCHES = ((0.0, 2.5), (45.0, 2.4), (135.0, 2.6), (315.0, 2.4), (90.0, GAL + 2.2), (270.0, GAL + 2.2))    # (angle, z of the back plate)
# Existing prop models that are kept and placed by the assembler: do not rebuild them, leave their footprints clear.
KEPT = dict(lab_bench=(0.0, 5.35), skeleton_stand=(203.0, 5.3), instrument_table=(2.1, -1.5))   # (angle, radius); the instrument table is (x, y).
# The sheeted figure (sheeted_body.glb, 1.95 m long, head to +x) is kept too and lies on the operating table.

# The four existing cameras (location, look-at, lens mm). Final frames are taken from these and from close-ups near them.
CAMERAS = {
    "Door": ((-5.3, 0.35, 1.7), (1.2, -0.2, 2.6), 16),
    "Table": ((-2.6, -2.9, 1.5), (0.4, 0.3, 1.6), 24),
    "Gallery": (polar(60, 4.85, GAL + 1.75), (0, 0, 1.6), 20),
    "Hatch": ((-3.6, -1.6, 1.2), (0.2, 0.1, H - 1.0), 14),
}

LOOK = """Gothic horror, film quality: the laboratory at the top of the tower of Frankenstein's castle, the creation scene of
the 1931 film and its Hammer descendants, built as a real, heavy, old place. A round stone room twelve metres across
and twelve high: seven tall leaded windows with the storm outside, a roof hatch open to the rain, the operating table
on four chains that hoist it to the hatch, and round it the galvanic apparatus: great porcelain-stacked terminals with
brass spheres, wound copper induction coils, Tesla-style resonant coils, a spark ladder, a generator with its flywheel,
a slate switch wall, a battery of Leyden jars, cables slung between them, and blue-white arcs. Warm torch and furnace
light against the cold arcs; deep shadow between. Everything worked and a little neglected: verdigris on copper, burnt
contacts, cracked porcelain, scorch marks, dust, spilt mercury and acid stains on oak, cobwebs high up. Nothing may
be a flat plane with a picture standing in for shape that a camera 1 m away would see; no clean game-asset or toy looks:
turned and cast metal has seams, fixings, wear and dents; coils are wound wire you can see the turns of."""

OWNS = {
    "room (castle_lab2.build_room, from setkit)": "flagstone floor and grit, the round wall of individual stones, seven windows (reveals, "
        "tracery, leaded glass), the west door and its surround, cornice, stone dome, raking roof struts, hatch curb and open hatch leaves, "
        "the gallery (deck, joists, braces, iron rail), the stair (treads, struts, rail), six wall torches, the specimen shelving frame, the log fire "
        "of the furnace.",
    "apparatus": "all the electrical apparatus: the two terminals, the coil bank, the two resonant coils, the spark ladder, generator and flywheel, "
                 "the switch wall, the Leyden jar bench and battery, slung cables and bus bars, the arcs (emissive geometry) and their light.",
    "furnace": "the furnace, lab2/furnace.py: a gothic chimneypiece (four-centred arch in a square label, clustered shafts with foliate capitals, carved spandrels "
               "and keystone, corbelled mantel with dogtooth cornice, tapering hood with the arms of the house and a motto) turned alchemist's furnace: iron "
               "fire doors, grate, andirons, crane and kettle, riveted flue with damper and gauge, crucibles and candle on the mantel, ash, soot and cracks, "
               "companion set, coal scuttle, bellows and still beside it. The log fire inside it stays with the room.",
    "table": "the operating table with its straps and head electrode, the four hoist chains up through the hatch, the hoist frame and windlass over "
             "the hatch and the conductor from the mast; the specimen jars, bottles and books on the shelving; loose instruments and trays; "
             "the pallet under the sheeted figure (the figure itself is the kept prop, laid by the assembler on z = TABLE['top']).",
}
