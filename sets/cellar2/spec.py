"""Shared measurements and rules for the cellars rebuild (cellar2). Read this first; do not edit it.

Metres. x runs east through four vaulted rooms in a row, y north, floor at z = 0. Every room is a barrel vault along x:
plumb side walls at y = -/+ half up to the springing, then a half-ellipse vault rising `rise` to the crown.
    wine cellar and cold store   x  0.25 .. 12.75    half 5.0   springing 2.6   crown 5.0
    dissecting room              x 13.25 .. 25.75    half 5.0   springing 2.6   crown 5.0
    tunnel                       x 26.25 .. 35.75    half 1.2   springing 1.9   crown 2.7
    crypt                        x 36.25 .. 46.0     half 3.6   springing 2.2   crown 4.0
Cross walls 0.5 m thick stand at x = 0, 13, 26 and 36, each with a pointed doorway on the centre line.
The ROOM (floors, walls, vaults, ribs, cross walls and their arches, the west door, thresholds, the crypt steps and
barred graveyard door, stone ledges, the stone sink, torches, the lamp over the slab, the bottle-rack frames) is built by
castle_cellar2.build_room() from the setkit library; the parts in OWNS are built by builders.
Everything a camera inside the rooms can see within 1 m must be real geometry.
"""
HALF, SPRING, RISE = 5.0, 2.6, 2.4
CROSS_T = 0.5
ROOMS = {                                  # x0, x1, half, springing, rise
    "wine": (0.25, 12.75, HALF, SPRING, RISE),
    "dissect": (13.25, 25.75, HALF, SPRING, RISE),
    "tunnel": (26.25, 35.75, 1.2, 1.9, 0.8),
    "crypt": (36.25, 46.0, 3.6, 2.2, 1.8),
}
DOORWAYS = {                               # at x: clear half width, springing, rise of the pointed head (apex = spring + rise)
    0.0: dict(half_w=1.0, spring=2.0, rise=1.3),       # west: a shut plank door (the tower stair beyond is not built)
    13.0: dict(half_w=1.1, spring=2.1, rise=1.4),
    26.0: dict(half_w=0.9, spring=1.5, rise=1.1),
    36.0: dict(half_w=0.9, spring=1.5, rise=1.1),
}
RIBS = (4.3, 8.7, 17.3, 21.7)              # stone ribs across the two big vaults
FLOOR = -0.008                             # flagstone tops lie a few millimetres below zero: stand things at this height

# Crypt: seven steps climb east from x = 43.2 to a landing at z = 1.4 and the barred graveyard door in the east wall.
STEPS = dict(x0=43.2, n=7, rise=0.2, going=0.4, width=1.9)
GRAVE_DOOR = dict(half_w=0.8, sill=1.4, spring=2.7, rise=0.8)
LEDGES = ((37.6, 1), (40.2, 1), (37.6, -1), (40.2, -1))    # stone coffin ledges: (x0, side); 2.1 long, 0.9 deep, top z 0.62, against the side walls
TOMBS = ((39.05, 1.4), (41.85, 1.5), (42.05, -1.4), (39.35, -1.5))   # centres (x, y) of the four chest tombs, each about 2.3 x 0.95, long way along x
GATE = dict(x=36.32, hinge_y=0.9, width=1.8, height=2.45)   # iron gate on the crypt side of the x = 36 doorway, hinged on the north jamb, swinging into the crypt

# Dissecting room
SLAB = dict(x=19.5, y=0.0, top=0.92, length=2.7, width=1.24)           # the dissection slab, long way along x; the sheeted figure lies on it, head to +x
LAMP = dict(x=19.5, y=0.0, drop=2.05)                                  # oil lamp on a chain from the crown over the slab (by the room)
SINK = dict(x0=14.2, x1=17.4, depth=0.7, top=0.82)                     # stone sink trough against the south wall (by the room)
CHARTS = (20.6, 22.0, 23.4)                                            # x of three anatomical charts, 1.0 wide, z 1.1 .. 2.5, on the north wall
WALL_CHAINS = (21.5, 23.0)                                             # x of two chains with cuffs on the south wall, staple at z 2.2

# Wine cellar (west half) and cold store (east half)
RACKS = dict(x=(1.8, 3.7, 5.6), width=1.6, height=2.0, depth=0.45, shelves=6)    # bottle-rack frames on the south wall (frames by the room, bottles by a builder)
BARRELS = dict(x0=0.9, x1=6.6, y=4.45)                                 # standing barrels in a row along the north wall, some stacked two high
TUNS = ((8.3, 4.1), (10.6, 4.1))                                       # two great tuns lying on cradles, heads facing south, about 2.1 long and 1.5 across
ICE = dict(x0=8.2, x1=11.1, y0=-4.4, y1=-3.2)                          # ice blocks packed in straw on the south side
HOOK_RAIL = dict(x0=7.6, x1=12.6, y=2.2, z=3.6)                        # iron rail with meat hooks, hung from the vault
TRESTLE = dict(x=9.65, y=3.6, top=0.76)                                # a board trestle carrying a second sheeted figure (kept prop)

TORCHES = (                                # (x, side, z of the back plate): side +1 = north wall, -1 = south wall
    [(x, s, 1.9) for x in (2.2, 6.5, 10.8, 15.2, 19.5, 23.8) for s in (-1, 1) if (x, s) != (19.5, 1)]
    + [(29.0, 1, 1.25), (33.5, 1, 1.25), (38.5, -1, 1.55), (42.0, -1, 1.55)])
# Existing prop models that are kept and placed by the assembler: do not rebuild them, leave their footprints clear.
KEPT = dict(sheeted_body_slab=(19.5, 0.0, 0.92), sheeted_body_trestle=(9.65, 3.6, 0.76), specimen_shelf=(17.6, 4.72, 0.0), instrument_table=(20.3, 1.75, 0.0),
            sarcophagus=(TOMBS[0], TOMBS[3]))      # two of the four tombs are the kept model; a builder makes the other two (TOMBS[1], TOMBS[2]) differ

# The five existing cameras (location, look-at, lens mm). Final frames are taken from these and from close-ups near them.
CAMERAS = {
    "Wine": ((0.9, -1.2, 1.65), (11.5, 1.2, 1.3), 18),
    "Dissect": ((14.2, -2.6, 1.7), (20.2, 0.5, 1.1), 20),
    "Slab": ((21.6, -2.2, 1.45), (19.3, 0.1, 1.05), 28),
    "Tunnel": ((27.2, 0.1, 1.55), (44.0, 0.0, 1.3), 22),
    "Crypt": ((44.6, -2.4, 1.9), (37.5, 0.8, 0.7), 18),
}

LOOK = """Gothic horror, film quality: the cellars under Frankenstein's castle, as in the 1930s Universal and 1950s-60s Hammer
films, built as a real, heavy, old and damp place. Low barrel vaults of coursed stone lit by a few torches: a wine
cellar with great tuns on cradles, standing barrels and racks of dusty bottles; a cold store with ice in straw and
hooks on a rail; the dissecting room with a marble slab under a hanging lamp, a sheeted body, instruments laid out
on linen, shelves of specimen jars, a stone sink, chains on the wall; a low tunnel closed by an iron gate; and the
crypt, with carved chest tombs and their effigies, coffin ledges, and steps up to a barred door with cold night
beyond. Warm torchlight in pools with deep shadow between, one hard lamp over the slab, a little blue from the
graveyard door. Everything damp and long used: green seepage down the stone, soot above every flame, rust on iron,
limescale in the sink, wax, dust, cobwebs, straw. Nothing may be a flat plane with a picture standing in for shape
that a camera 1 m away would see; no clean game-asset looks: staves and hoops are separate, bottles differ, carving
is worn."""

OWNS = {
    "room (castle_cellar2.build_room, from setkit)": "flagstone floors, straw and grit, all side walls and vaults as individual stones, the four "
        "vault ribs, the cross walls with their voussoir arches, the west plank door and surround, thresholds, the crypt steps, the arch and iron "
        "bars of the graveyard door, the four coffin ledges, the stone sink, eighteen wall torches, the lamp over the slab, the three bottle-rack frames.",
    "tombs": "the crypt and the slab: two chest tombs with recumbent effigies at TOMBS[1] and TOMBS[2] (the other two are the kept model), coffins, "
             "bones and grave goods on the four ledges, cobwebs; in the dissecting room the marble slab on its stone supports with drain channels, the "
             "bucket, the three anatomical charts. The sheeted figure on the slab is the kept prop.",
    "cellarage": "everything in the wine cellar and cold store: the two tuns on cradles, the standing barrels, the bottles in the racks, ice blocks in "
                 "straw, the hook rail and hooks, the board trestle; and the ironwork: the gate at the tunnel mouth (GATE) with its hinges, lock and "
                 "chain, the two wall chains with cuffs.",
}
