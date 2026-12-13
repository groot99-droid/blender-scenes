"""Shared measurements and rules for the Ten Bells rebuild (pub2). Read this first; do not edit it.

Metres. x runs EAST, y NORTH, floor at z = 0, ceiling at z = H. The room is the public bar of the Ten Bells, on the
corner of Commercial Street (the WEST wall, x = X0) and Fournier Street (the SOUTH wall, y = Y0). The NORTH (y = Y1) and
EAST (x = X1) walls are party walls with no openings. Inner wall faces are the nominal planes x = X0/X1, y = Y0/Y1;
the two street walls grow OUTWARD from those planes by WALL_T. Every measurement below is taken from the old set
(whitechapel_interiors.py, pub()) so the footprint, door, windows, bar and cameras stay where they were; the few
things that moved are marked MOVED with the reason.

Everything a camera inside the room can see within 1 m must be real geometry (see LOOK and BRIEFS.md).
"""
X0, X1, Y0, Y1, H = -6.0, 6.0, -5.5, 5.5, 4.2          # 12 m east-west, 11 m north-south, 4.2 m floor to ceiling
L, W = X1 - X0, Y1 - Y0
WALL_T = 0.35                                          # thickness of the two street walls, outward from the inner face
FLOOR_SINK = 0.005                                     # board tops lie up to this far below z = 0: sink furniture by it

# ---- openings in the street walls: CLEAR openings in the inner wall face (a0, a1, z0, z1) ---------------------------
# West wall (x = X0): a = y. South wall (y = Y0): a = x.
WIN_W = [(2.1, 4.5, 1.0, 3.0), (-1.9, 0.9, 1.0, 3.0), (-4.5, -2.9, 1.0, 3.0)]     # three windows on Commercial Street
WIN_S = [(-3.6, -1.0, 1.0, 3.0), (0.2, 2.8, 1.0, 3.0)]                             # two windows on Fournier Street
DOOR = (-5.5, -4.3, 0.0, 2.4)                                                      # the street door, south wall, by the corner
ROUGH = 0.06        # shell leaves each opening as a clean hole right through the wall, this much larger all round than
#                     the clear opening (not below the floor at the door). frontage owns everything inside the hole.
ARCH = 0.15         # frontage's architrave covers the wall face out to this far beyond the clear opening, standing at
#                     most 0.045 proud. shell's skirting, dado cap and tiles run on behind/up to it: shell stops its
#                     skirting and dado-cap mouldings square at clear opening +- ARCH. Tiles and paper stop at the rough hole.
GLASS_OUT = 0.12    # the glazing plane lies this far OUTSIDE the inner wall face (a real reveal inside the room)
SILL = dict(z0=0.96, z1=1.02, out=0.08)   # window board: the only thing frontage puts below z = 1.0 inside the room; its nosing
#                                           stands at most `out` into the room. The west bench back stops at z = 0.94 under it.

# ---- wall finishes (shell), heights of the horizontal lines ----------------------------------------------------------
SKIRT_H = 0.25                 # mahogany skirting
TILE = 0.15                    # glazed dado tiles, bottle green, from the skirting up to DADO_TILE
DADO_TILE = 1.50               # top of the green tiling
DADO_BAND = 1.65               # a band of dark blue tiles DADO_TILE..DADO_BAND, then a moulded mahogany cap 0.07 high
DADO_CAP_TOP = 1.72
PICTURE_RAIL = 3.30            # mahogany picture rail (underside); faded damask paper from the dado cap up to the cornice
CORNICE = dict(drop=0.31, out=0.27)       # plaster cornice: occupies z = H - drop .. H and stands `out` from the wall
WALL_PROUD = 0.03   # shell keeps every wall finish within this of the nominal wall plane, EXCEPT skirting (<= 0.04),
#                     dado cap and picture rail (<= 0.05), the cornice and the chimney breast. Things other parts hang
#                     on a wall therefore sit with their backs 0.01..0.03 m off the nominal plane.

# ---- ceiling (shell) ------------------------------------------------------------------------------------------------
BEAMS_Y = (-3.0, 0.0, 3.0)                 # three boxed beams run east-west, wall to wall
BEAM = dict(half_w=0.10, drop=0.28)        # each 0.20 wide, underside at H - drop = 3.92, a moulding down each side
CEIL_PANEL = 0.60                          # pressed-tin panels, as real relief, in the four bays between beams and walls
# MOVED: the old roses sat at (-3.0, 0.4) and (1.2, -2.0) and ran into the beams. They now sit on bay centre lines.
GASOLIERS = [(-3.0, 1.5), (1.2, -1.5)]     # a plaster ceiling rose (shell, radius ROSE_R) at each; a gasolier (frontage) hangs from each
ROSE_R = 0.50
GASOLIER = dict(burner_z=2.85, arm_r=0.42, burners=3)
COLUMNS = [(-1.5, -1.6), (-1.5, 2.2)]      # two cast-iron columns, floor to ceiling (shell)
COLUMN = dict(base_r=0.14, shaft_r=0.07, cap_r=0.20, base_h=0.5, cap_h=0.35, keep_clear=0.30)

# ---- chimney breast and fireplace (shell), north wall ---------------------------------------------------------------
HEARTH = dict(x0=-4.8, x1=-2.4, y_front=Y1 - 0.45, y_back=Y1, top=H,      # the breast: floor to ceiling, 0.45 m into the room
              cx=-3.6, open_half_w=0.42, open_top=0.95,                  # the grate opening in the breast face
              mantel_top=1.45, mantel_out=0.22,                          # mantel shelf top and its projection from the breast face
              floor_y=Y1 - 1.25)                                         # hearth slab and fender reach this far into the room on the floor
# The dado, cap, picture rail and cornice return round the breast. Above the mantel shelf the breast face (y = y_front)
# is papered and carries the big overmantel advertising mirror (frontage) and nothing else.

# ---- the bar (bar) --------------------------------------------------------------------------------------------------
# An L-shaped counter. Public side faces west and north. BX, BY is the outside (public) corner of the L.
BX, BY = 2.6, 1.6
COUNTER = dict(depth=0.70, body_top=1.06, top=1.12, top_overhang=0.08,
               west_arm=(BX, BX + 0.70, -4.6, BY),         # x0, x1, y0, y1: runs south from the corner, stops 0.9 m short of the south wall
               north_arm=(BX, X1, BY - 0.70, BY),          # MOVED: now runs right to the east wall (the old one stopped 0.2 m short)
               foot_rail_z=0.18, foot_rail_out=0.12)       # brass foot rail on the public side, this far out from the counter front
STAFF_GAP = (-5.5, -4.6)       # y range: the way behind the bar is round the south end of the west arm (bar may hang a low wicket here)
BACK_BAR = dict(x0=X1 - 0.60, x1=X1, y0=-4.65, y1=BY - 0.85,   # against the east wall: cupboards to 1.0, mirror and shelves, cornice
                counter_top=1.00, shelf_z=(1.45, 1.95, 2.45), mirror=(1.15, 2.90), cornice=(3.10, 3.30))
BEER_ENGINES = [(BX + 0.36, -2.9), (BX + 0.36, -0.45)]     # two banks of three pulls on the west arm, handles on the staff (east) side
# MOVED: the stillage stood free in the corner at y 3.0..3.8; it now stands against the north wall.
STILLAGE = dict(x0=3.1, x1=5.7, y0=4.5, y1=Y1 - 0.05, top=1.45, casks=3)   # three casks on their sides in the north-east corner, taps to the south
SNOB_SCREEN = dict(x0=3.5, x1=5.0, y=BY - 0.10, z0=COUNTER["top"], z1=1.85)   # frontage: a run of pivoting etched-glass snob screens
#   standing on the north arm's counter top. bar keeps the counter top clear within 0.12 m of that line for x 3.4..5.1.
#   None on the west arm: the BehindBar and Bar cameras look across it.
BAR_KEEP_CLEAR = dict(x_max=BX - 0.35, y_max=BY + 0.35)    # furnishings puts nothing on the floor east of x_max for y < y_max
#                                                            (standing room and the foot rail), nor south of the north arm within 0.35 m.

# ---- furniture positions carried over (furnishings) -----------------------------------------------------------------
TABLES = [(-4.0, -3.4), (-3.9, -0.6), (-4.1, 2.4), (-1.0, -3.6), (0.4, 0.3), (-0.6, 3.6)]   # round, marble top on a cast-iron pedestal
TABLE = dict(top=0.74, r=0.375)
CHAIR = dict(seat=0.45, top=0.95, ring=0.74)     # two or three chairs to a table, about `ring` from its centre, pushed about at odd angles
BENCH_W = dict(x0=X0, x1=X0 + 0.45, y0=-4.3, y1=4.9, seat=0.45, back_top=0.94)   # fixed bench along the west wall under the windows.
#   MOVED: its south end stops at y = -4.3 (the old one ran to -4.9, across the corner by the door).
PIANO = dict(x=-0.4, y=Y0 + 0.47, w=1.45, d=0.62, h=1.30)      # upright, back to the south wall between the windows, keyboard facing north
PIANO_STOOL = (-0.4, Y0 + 1.15)
SETTLE = dict(x=-0.2, y=Y1 - 0.34, w=1.60, d=0.55, h=1.55)     # high-backed settle against the north wall
COAT_STAND = (X0 + 2.3, Y0 + 0.45)
SPITTOONS = [(-2.2, -4.6), (2.25, -1.8), (-2.9, 4.4)]          # the first is the old one; one by the bar, one by the fender

# ---- gas brackets (frontage): (x, y, wall normal x, wall normal y); burner at BRACKET_Z, about 0.30 m off the wall ----
# MOVED: the old eight stood partly in front of windows and pictures. These six are on clear wall.
BRACKET_Z = 2.30
BRACKETS = [(X0, 5.0, 1, 0), (X0, -5.0, 1, 0), (3.3, Y0, 0, 1), (-1.0, Y1, 0, -1), (2.4, Y1, 0, -1), (X1, 3.6, -1, 0)]

# ---- things hung on the walls: name -> (owner, wall, centre along the wall, centre z, width, height) of the picture/glass itself ----
# wall: "N" centre is x on y = Y1; "S" x on y = Y0; "W" y on x = X0; "E" y on x = X1; "BREAST" x on the chimney breast face.
WALL_ITEMS = {
    "mirror_fine_ales":       ("frontage", "BREAST", -3.6, 2.35, 1.80, 1.20),     # the overmantel
    "mirror_old_tom_gin":     ("frontage", "N", 0.3, 2.60, 1.50, 1.00),
    "mirror_imported_cigars": ("frontage", "S", 4.6, 2.55, 1.50, 1.00),           # MOVED 0.2 m east to clear a bracket
    "mirror_porter_wines":    ("frontage", "W", 1.5, 2.45, 1.05, 0.70),           # on the pier between the two northern windows
    "print_racehorse":        ("furnishings", "W", -2.4, 2.35, 0.72, 0.54),
    "print_prize_fighter":    ("furnishings", "N", -5.45, 2.30, 0.36, 0.48),
    "print_sailing_ship":     ("furnishings", "N", -1.95, 2.55, 0.60, 0.45),
    "print_bridge_river":     ("furnishings", "S", -0.4, 2.30, 0.56, 0.42),       # over the piano
    "bill_playbill":          ("furnishings", "S", -3.95, 2.30, 0.36, 0.78),      # pasted on the narrow pier by the door
    "wall_clock":             ("furnishings", "N", 1.4, 2.10, 0.42, 0.85),        # drop-dial clock
}
# Frames may add up to 0.12 m all round the sizes above. Hang nothing else above z = 1.75 within 0.25 m of these or of a bracket
# without saying so in your report.

# ---- cameras: the four set views of the old pub (location, look-at, lens mm) ----------------------------------------
CAMERAS = {
    "Door": ((X0 + 1.3, Y0 + 0.9, 1.65), (3.2, 0.6, 1.3), 18),          # just inside the street door, the whole room to the bar
    "Bar": ((-0.4, -1.6, 1.55), (5.4, -1.0, 1.5), 24),                  # standing in the room, square on to the counter and back bar
    "Hearth": ((1.6, -3.8, 1.6), (-3.8, 4.6, 1.2), 20),                 # from near the bar's south end to the fireplace and street windows
    "BehindBar": ((4.6, -3.6, 1.65), (-3.0, 1.5, 1.1), 18),             # the barman's view over the counter and pulls into the room
}
CAMERA_CLEAR = 0.45     # nothing solid within this of a camera position (the Door camera has chairs and the coat stand close by: keep them outside it)

LOOK = """A real East End gin palace and public house on a wet autumn night in 1888, in a Jack the Ripper story. Film
quality: a place that was built forty years ago, fitted out showily in the 1870s and has been drunk in every day
since; not a game level and not a theme pub. Gaslight: bare fishtail flames and frosted globes, warm and uneven, with
pools of light and brown shadow between; a coal fire; cold blue-grey wet-street light and the odd sodium-yellow street
lamp glow through the etched and lettered windows. The ceiling is smoke-yellowed to tobacco brown, darkest above each
burner. Worn mahogany gone pale and greasy at every edge a hand or a boot touches; the brass rail bright where it is
rubbed and brown where it is not; etched, brilliant-cut and gilt-lettered glass with a pane or two cracked or replaced
in plain glass; advertising mirrors with foxed silvering; bottle-green dado tiles crazed and chipped, a few replaced
in the wrong green; sawdust on the boards, trodden thin on the paths and thick and wet by the door and the bar;
pewter pots, thick glasses, clay pipes, spittoons. Crowded with objects, shabby rather than grand, nothing new,
nothing quite straight. Nothing may be a flat plane with a picture standing in for shape that a camera 1 m away would
see: mouldings, panels, tiles, pressed-tin relief, glazing bars, frames, bottles, chair spindles are all modelled.
A printed picture (a wallpaper pattern, the face of a bill, the lettering on a mirror, the etching on a pane) may be
an image, on a properly shaped thing."""

ART = """Reusable colour and pattern sources, read-only, never as a flat stand-in for shape:
  ../art/victorian/   wall_damask_faded(+_height), dado_anaglypta_brown(+_height), ceiling_pressed_tin(+_height) (use the
                      height map to DISPLACE real panels), floor_encaustic_tile(+_height), mirror_*.png with *_mask.png
                      (lettering, mask = where the silvering shows), glass_public_bar.png / glass_saloon_bar.png (etched
                      window panels, alpha), sign_ten_bells(+_height), clock_face*.png, clock_hands.png, print_*.png, photo_*.png
  ../art/print/       bill_01..09 (playbills, boxing, patent medicines, lodgings, auction), police_01..10 (murder reward,
                      caution to women, licensing notice ...), newspaper_01..03, wall_ad_01..06
  ../art/surfaces/    PBR sets <name>_color/_rough/_height.png; see manifest.json for tile sizes: mahogany_polished,
                      deal_boards_dirty, oak_boards_floor, dark_oak_panel, tarnished_brass, cast_iron_painted, rusty_iron,
                      victorian_wall_tile_green, victorian_wall_tile_cream, glazed_brick_white, plaster_smoke_stained,
                      plaster_aged, ceiling_pressed_tin, floor_encaustic_tile, coarse_linen, decal_soot_streaks,
                      decal_damp_ceiling_stain, decal_rising_damp, glow_gas_mantle_01/02 ..."""

OWNS = {
    "shell": "the room itself. Floor of individual deal boards wall to wall (also behind the bar), the stone hearth slab; the four "
             "walls: mahogany skirting, the green tile dado as individual tiles with its blue band and moulded cap, papered wall above, "
             "picture rail, gilt bead and plaster cornice with real mitres, all returned round the chimney breast; the solid of the two "
             "street walls with clean rough holes for the door and five windows; the ceiling: pressed-tin panels as real relief, three "
             "boxed beams with their mouldings, two ceiling roses; the two cast-iron columns; the whole HEARTH envelope: breast, "
             "chimney-piece, cast-iron register grate, tiled cheeks, mantel shelf and what stands on it, fender, fire-irons, coal "
             "scuttle, the coal fire itself and its LIGHT.",
    "frontage": "glass, frames and gaslight. Everything inside the six rough holes: door frame, the pair of half-glazed street doors "
                "with their furniture, fanlight, window frames, mullions, transoms, glazing bars, etched, cut and lettered glass, "
                "window boards, the architraves on the room side, outside sills; the snob screens on the bar's north arm; the four "
                "advertising mirrors in carved gilt frames (WALL_ITEMS owner frontage); the six gas wall brackets and two gasoliers "
                "with pipes, taps, globes, flames and their LIGHTS.",
    "bar": "everything inside the counter and behind it. The L-shaped counter: carcase, panelled front with pilasters and plinth, "
           "moulded top, brass foot rail on brackets, the staff side with its shelves, sink and pot racks; two banks of beer engines; "
           "what stands on the counter (pots, glasses, water jugs, bar towels, match strikers, a gin urn); the back bar on the east "
           "wall: cupboards, turned columns, mirror, shelves, cornice, raised gilt lettering, bottles, glasses, spirit casks with "
           "taps, the till; the stillage and three casks in the north-east corner; duckboards and crates on the floor behind the "
           "counter; an optional wicket across the STAFF_GAP.",
    "furnishings": "loose and fixed furniture and dressing in the public room. Six round tables, about fifteen chairs, the fixed "
                   "bench along the west wall, the settle, the upright piano and its stool, the coat stand with coats and hats, "
                   "spittoons, the wall clock, the framed prints and pasted bills (WALL_ITEMS owner furnishings), everything on the "
                   "tables, the settle, the bench and the piano top (pewter pots, glasses, clay pipes, dominoes, newspapers, candle "
                   "ends), and the sawdust and floor litter over the whole public floor.",
}
