"""Shared measurements and rules for the 13 Miller's Court rebuild (millers2). Read this first; do not edit it.

Metres, z up, floor at z = 0. One room twelve feet square: x runs east, y north; the court is NORTH.
The ROOM (floor, walls, paper, partition, ceiling, door, two sash windows, fireplace and its fire, tables, chairs, cupboard,
shelf, pictures, crockery, candle, the court wall outside) is built by millers_court2.build_room() from setkit; the parts in
OWNS are built by builders. Everything a camera in the room can see within 1 m must be real geometry.
"""
X0, X1, Y0, Y1, H = -1.85, 1.85, -1.85, 1.85, 2.4
FLOOR = -0.003                              # board tops: stand things here
WALL_T = 0.3                                # the court wall (north) grows outward from y = Y1
ROOMS = {"room": (X0, Y0, X1, Y1, H)}
# Walls by index for setkit.victorian: 0 south, 1 east (the boarded partition), 2 north, 3 west (the fire). a runs
#   0: from X0 east   1: from Y0 north   2: from X1 WEST (a = X1 - x)   3: from Y1 SOUTH (a = Y1 - y)
DOOR = (0.15, 0.95, 0.0, 1.95)              # north wall, its east end: a0, a1, z0, z1
WIN_SMALL = (1.35, 1.95, 0.95, 1.9)         # x 0.50 .. -0.10; by the door; sash 2 panes wide, 1 high each
WIN_LARGE = (2.35, 3.35, 0.9, 1.95)         # x -0.50 .. -1.50; same pattern
PANES = dict(cols=2, rows=1)                # vic.pane_at(room, 2, vic.Opening(*WIN_SMALL), "L", 0, 0, **PANES) -> centre, width, height
BROKEN = {"small": {("L", 0, 1): "hole", ("U", 0, 0): "crack"}, "large": {("L", 0, 0): "hole"}}    # (sash, row, column from the viewer's left inside)
HOLES = dict(small=[(0.208, 1.0375), (0.318, 1.0375), (0.312, 1.066), (0.334, 1.083), (0.306, 1.112), (0.312, 1.146), (0.276, 1.141), (0.252, 1.172), (0.232, 1.156), (0.208, 1.163)],
             large=[(-1.450, 1.4105), (-1.450, 1.243), (-1.418, 1.256), (-1.392, 1.231), (-1.345, 1.258), (-1.342, 1.290), (-1.310, 1.300), (-1.324, 1.340), (-1.312, 1.370), (-1.322, 1.4105)])   # (x, z) outline on the glass: a jagged hole in one corner, a hand or two wide
BROKEN_AT = dict(small=((0.262, 1.942, 1.098), 0.126, 0.134), large=((-1.374, 1.942, 1.325), 0.152, 0.179))   # (x, y, z) of each hole on the glass, width, height
GLASS_Y = 1.942                             # the lower sashes' glass; the inner sill board's top is at the window's z0 + 0.02, out to y = 1.76
FIRE = dict(y=0.0, scale=0.68, hearth=0.5)  # west wall: shelf top z 0.99, x to -1.70, half width 0.59; slab reaches x = -1.35, |y| < 0.88
CANDLE = (-0.86, 1.45, 0.72)                # on the table
CUPBOARD = dict(y=1.28, width=0.9, height=1.15, depth=0.4)     # west wall, corner north of the fire
TABLE = dict(x=-0.6, y=1.35, w=0.9, d=0.6, top=0.72)           # under the large window
STAND = dict(x=0.5, y=-1.55, size=0.46, top=0.68)              # bedside table at the bed's head
CHAIRS = [((-0.2, 0.72), 0.3), ((-1.12, -1.1), -0.95)]         # (x, y), yaw; the SECOND carries the clothes (seat 0.45, back towards the south-west)

# builders' places
BED = dict(x0=0.85, x1=1.80, y0=-1.79, y1=0.12, head="south", mattress_top=0.52, head_top=1.12, foot_top=0.82)
WASHSTAND = dict(x=-0.35, y=-1.60, w=0.72, d=0.42, top=0.76)   # back to the south wall
BOX = dict(x=-1.45, y=-1.62, w=0.6, d=0.36, h=0.3)             # a tin trunk or deal box of belongings in the south-west corner
CURTAIN = dict(x0=-1.62, x1=-0.40, z0=0.80, z1=2.02, y=1.78)   # a man's old black coat hung across the large window on a string between two nails
NAIL = (0.28, -1.85, 1.72)                                     # clothes on nails on the south wall

CAMERAS = {                                 # the four set views of the old room (location, look-at, lens mm)
    "Door": ((1.35, 1.6, 1.6), (-1.45, -1.35, 0.9), 16),
    "Fireplace": ((0.9, -0.2, 1.4), (-1.85, 0.1, 0.9), 22),
    "Bed": ((-1.35, 0.95, 1.5), (1.35, -0.95, 0.6), 18),
    "Window": ((-1.0, 2.75, 1.45), (0.85, -1.05, 0.7), 20),    # from the court, through the larger window (the coat curtain is pushed aside for it)
}
CAMERA_CLEAR = 0.4

LOOK = """A Jack the Ripper story, film quality: one small poor room let by the week in November 1888. Lived in, cold and damp,
with one woman's few things: not squalor for show, and NO body, blood or gore of any kind. A low coal fire and one candle
in a bottle; a little lamplight from the court through dirty panes, one stuffed with rag. Sprigged paper browned by the
chimney on the fire wall, a torn remnant of it on the south wall with bare damp plaster beside it, distemper round the windows,
a partition of painted boards behind the bed. Nothing new, nothing matching, nothing straight, but swept and kept.
Nothing may be a flat plane with a picture standing in for shape that a camera 1 m away would see."""

OWNS = {
    "room (millers_court2.build_room, from setkit)": "floor, walls, paper, partition, ceiling, skirting, door, windows with their broken panes, "
        "fireplace and fire, kettle, table, bedside table, two chairs, cupboard, shelf, pictures, crockery, bottles, candle, the brick court outside.",
    "bed": "the bedstead with its rumpled bedding, the box of belongings, the chamber pot under the bed.",
    "linen": "the washstand with jug, basin and towel, the clothes over the second chair and on nails, the rags in the broken panes, the coat at the window.",
}
