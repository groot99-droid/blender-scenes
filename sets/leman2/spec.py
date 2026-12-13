"""Shared measurements and rules for the Leman Street police station rebuild (leman2). Read this first; do not edit it.

Metres, z up, floor at z = 0. x runs east, y north. The charge room is 9 x 7 m; the street is SOUTH; a doorway in the north
wall opens on the cell passage, with three cells beyond it (only the middle one is built behind its door).
The ROOMS (floors, tiles, plaster, brick, mouldings, ceilings, street door, barred windows, platform behind the desk, gas
pendants and brackets, stove, notice boards and bills, clock, cupboard, chairs) are built by leman_street2.build_room() from
setkit; the parts in OWNS are built by builders. Everything a camera can see within 1 m must be real geometry.
"""
X0, X1, Y0, Y1, H = -4.5, 4.5, -3.5, 3.5, 3.6             # charge room
PY0, PY1 = 3.75, 5.70                                     # cell passage, the full width in x
CELL = (-1.35, 6.00, 1.35, 8.70)                          # the middle cell: x0, y0, x1, y1
CELL_H = 3.2                                              # ceiling of the passage and the cell
ROOMS = {"charge": (X0, Y0, X1, Y1, H), "passage": (X0, PY0, X1, PY1, CELL_H), "cell": (*CELL, CELL_H)}
FLOOR = dict(charge=-0.003, passage=-0.008, cell=-0.008)  # board and flagstone tops: stand things here
# Charge room walls for setkit.victorian: 0 south, 1 east, 2 north, 3 west. a runs
#   0: from X0 east   1: from Y0 north   2: from X1 WEST (a = X1 - x)   3: from Y1 SOUTH (a = Y1 - y)
STREET_DOOR = (3.6, 5.0, 0.0, 2.9)                        # a pair of doors with a fanlight, x -0.9 .. 0.5
WINDOWS = [(0.8, 2.6, 1.1, 2.9), (6.2, 8.2, 1.1, 2.9)]    # south wall, frosted, barred outside
TO_CELLS = (6.6, 7.8, 0.0, 2.2)                           # cased opening in the north wall, x -2.1 .. -3.3, always open
DADO = 1.35                                               # top of the green tiles; a moulded cap to 1.42; skirting 0.15 high, 0.02 out
PLATFORM = dict(x0=2.12, x1=4.5, y0=-2.4, y1=2.2, z=0.22) # the raised floor behind the desk; its west edge is closed by the desk

# builders' places
DESK = dict(x0=1.60, x1=2.15, y0=-2.40, y1=2.20, top=1.32, over=0.06)    # front face x0 to the WEST (public side); top may stand `over` beyond
DESK_LAMP = (1.95, -0.1)                                  # gas pendant over it, lowest part at z 2.0: keep below 1.9
PIGEONHOLES = dict(y0=0.20, y1=2.18, z0=1.25, z1=2.80, depth=0.30, cols=6, rows=5)      # on the east wall (face x = 4.5), over the platform
TELEGRAPH = dict(x=4.2, y=1.2, z0=0.22, w=1.5, d=0.5, top=0.98)         # a table under the pigeonholes with the ABC telegraph; its front edge x 3.95
CELL_DOORS = [-3.0, 0.0, 3.0]                             # centres in x; clear opening 0.90 wide, z 0 .. 2.05, in the passage's north wall (face y = 5.70)
CELL_DOOR = dict(w=0.90, h=2.05, wall=0.30, swing_middle=62.0)           # doors open INTO the passage, hinged on the west jamb; the middle one stands open by this much
CELL_BENCH = dict(x0=-1.30, x1=1.30, y0=8.05, y1=8.68, top=0.46)         # plank bed along the cell's north wall
PRISONERS_BENCH = dict(x0=-4.47, x1=-4.02, y0=-2.80, y1=1.60, seat=0.46, back=1.0, rail_z=1.08)         # against the west wall
PEGS = dict(y0=1.95, y1=3.25, z=1.80, n=5)                # peg rail on the west wall for capes and helmets

STOVE = (-1.15, 2.6)                                      # kept prop potbelly_stove.glb, 1.3 high, pipe to the north wall: keep 0.6 clear
KEPT = dict(potbelly_stove=(STOVE[0], STOVE[1], 0.0))
CAMERAS = {                                               # the five set views of the old set (location, look-at, lens mm)
    "Entrance": ((-0.2, -2.9, 1.65), (2.0, 0.8, 1.3), 18),
    "Desk": ((-1.6, -1.4, 1.55), (2.2, 0.2, 1.4), 24),
    "BehindDesk": ((3.6, -1.9, 1.95), (-3.5, 0.8, 1.0), 18),
    "Cells": ((-4.0, 4.6, 1.6), (4.5, 5.1, 1.2), 18),
    "InCell": ((0.0, 8.2, 1.2), (0.0, 4.2, 1.4), 18),
}
CAMERA_CLEAR = 0.4

LOOK = """A Jack the Ripper story, film quality: H Division's station in Leman Street, Whitechapel, on an autumn night in 1888. An
official room, hard-used and swept every morning: bottle-green glazed tiles with a dark blue band, buff distemper gone
brown above the gas, varnished oak and mahogany, scrubbed boards, an iron stove, a wall of police bills about the murders.
Everything is heavy, plain, numbered and worn at the edges. Gaslight in pools under green tin shades, brown shadow between;
blue light from the lamp over the street door. The cell passage is colder: limewashed brick with a tarred band, flagstones,
two bare fishtail jets, iron doors, one standing open on an empty cell with a plank bed. No people, no body, no blood.
Nothing may be a flat plane with a picture standing in for shape that a camera 1 m away would see."""

OWNS = {
    "room (leman_street2.build_room, from setkit)": "floors, the platform behind the desk, tiles, plaster, brick, mouldings, ceilings, street door, windows and bars, "
        "the cased opening to the passage, gas pendants and brackets, stove and pipe, notice boards and bills, clock, cupboard, two chairs, bucket in the cell.",
    "desk": "the high panelled charge desk with its ledgers and fittings, the pigeonholes, the telegraph table and instrument.",
    "cells": "three iron cell doors with locks and wickets, the plank bed and high-window grille in the cell, the prisoners' bench, the pegs with capes, helmets, lanterns.",
}
