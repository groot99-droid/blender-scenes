# leman2 builder briefs

The rooms themselves are built from the setkit library by `leman_street2.build_room()` (see `OWNS` in spec.py). Two
builder parts remain, one builder each.

---
## Brief 1: `desk` (write ONE file: `sets/leman2/desk.py`)

**Scope** (places in spec.py; the platform behind the desk is at z = 0.22):
- The charge desk at `DESK`: high, long, heavy, varnished oak gone dark, plainer than a shop counter. Public (west) face and
  both ends panelled in two tiers of raised panels between flat pilasters, a deep plinth scuffed by boots, a dentilled cornice
  under an overhanging top. The top: a flat ledge 0.2 m deep on the public side and behind it a clerk's slope covered in worn
  green leather, a low gallery rail with turned balusters at the ends, a brass rail for the prisoner to hold, 0.95 m up, on
  three brackets. The staff side: drawers with cup handles, knee space, a shelf of books.
- On it: the great charge book open on the slope (thick curved page blocks, ruled columns and handwriting drawn in code into an
  image), two shut ledgers with leather spines, pewter inkwells and dip pens, a blotter, a brass counter bell, a candlestick,
  sealing wax, a ring of cell keys, a truncheon painted with a crown and VR, Darby handcuffs, a bull's-eye lantern.
- The pigeonholes at `PIGEONHOLES`: a 6 x 5 oak rack with a cornice, each division stuffed differently (tied bundles, folded
  forms, envelopes, some empty), card labels, paper curling out.
- The telegraph at `TELEGRAPH`: a small oak table (`vic.table` is fine) with an ABC dial instrument (round brass-bound dials,
  finger keys, a bell box), its wires stapled up the wall to z = 3.3, a pad of forms, a stool.

**Envelope.** Desk: x 1.50 .. 2.60, y inside `DESK`, up to z = 1.75 (the lamp's lowest part is at 2.0); pigeonholes and table
inside their boxes plus 0.05 m. Keep clear: the cupboard (x > 4.05, y -2.15 .. -0.25), the desk chair at (2.95, 0.5), the
BehindDesk camera at (3.6, -1.9, 1.95) and its view over the desk.

**Rules.** Everything a camera can see within 1 m is real geometry: no raw primitives, every edge rounded and worn, nothing
clean, no two repeats alike (seed each). Pictures only for printed or written faces, on a shaped thing. Cloth is thick,
hemmed, gathered and creased by its own weight (simulate it and apply, or sculpt it with several scales of fold), never a flat sheet.
- Object names start `LEMAN2_Desk_`, your materials `MAT_leman2_desk_*`; library materials (`MAT_vic_*`, `MAT_sk_*`, `MAT_h2_*`) are fine.
- Plain parts come from setkit (`vic.table`, `vic.shelf`, `vic.ware`, `timber.turned`, `timber.joinery`, `metal.bar`, `metal.bars`, `mats.*`).
- The file has `build(col, spec)` (deterministic; never resets or saves the scene or touches render settings), `TEST_VIEWS`
  (the spec `Entrance`, `Desk` and `BehindDesk` cameras, close-ups within 1 m of the charge book, the front panels, the pigeonholes and the telegraph) and, if something burns, `LIGHTS`. Set `TEST_ROOMS = ("charge",)`.

**Read only:** `setkit/README.md`, `leman2/spec.py`, this brief.
**Test** on the rented box only, from the sets folder: `python box/boxtest.py leman2 desk 1280 720 48` (stills in `leman2/tests/`; add
`views=0,2` to repeat a few). Look at every still and fix what is wrong. Never run Blender on this PC; never rent, stop or
extend the box or touch processes you did not start. **Done:** PART STATS shows no badly named objects and under 600k tris, stills
look like a film set. Report in under 12 lines: what you built, tris, anything weak.

---
## Brief 2: `cells` (write ONE file: `sets/leman2/cells.py`)

**Scope** (places in spec.py):
- Three cell doors at `CELL_DOORS` in the passage's north wall (face y = 5.70; the opening is bare brick, 0.90 x 2.05 m): an
  iron angle frame fixed with big bolt heads, and a riveted iron-plate door 0.05 m thick with flat straps, a barred wicket with a
  sliding shutter at z 1.40 .. 1.62, a food trap, long strap hinges, a heavy box lock with its scutcheon, two round bolts with
  hasps, a painted number (1, 2, 3), grey paint chipped to rust at the edges. The outer two are shut; the middle one stands open
  into the passage by `CELL_DOOR["swing_middle"]` degrees about its west jamb. Both faces are seen.
- In the cell: the plank bed at `CELL_BENCH` (thick worn boards on iron bearers, a raised wooden head-block, a folded grey
  blanket), names and tally marks scratched in the limewash near it, a tin mug, a chain ring in the wall.
- The prisoners' bench at `PRISONERS_BENCH`: one long oak form with a plain back, hollows worn in the seat, iron bracket legs,
  and the iron rail above it on stanchions with one handcuff hanging from it.
- The pegs at `PEGS` on the west wall (tiles below z = 1.42, plaster above): an oak board with five iron hooks: two heavy
  constables' capes with lion-head clasps hanging in real folds, two helmets (1880s Metropolitan: six-panel cork shell covered
  in serge, band, rose top, the H Division star plate), a belt with a lantern on it, a whistle on its chain.

**Envelope.** Doors: inside the opening, hardware up to 0.12 m into the passage, plus the swing of the middle one; bench and bed
inside their boxes; pegs within 0.40 m of the wall, z 0.75 .. 2.25. Keep clear: the InCell camera at (0, 8.2, 1.2), the Cells
camera at (-4.0, 4.6, 1.6), the doorway (x -3.3 .. -2.1), the notice board (y -3.2 .. -1.0, z > 1.5).

**Rules.** Everything a camera can see within 1 m is real geometry: no raw primitives, every edge rounded and worn, nothing
clean, no two repeats alike (seed each). Pictures only for printed or written faces, on a shaped thing. Cloth is thick,
hemmed, gathered and creased by its own weight (simulate it and apply, or sculpt it with several scales of fold), never a flat sheet.
- Object names start `LEMAN2_Cells_`, your materials `MAT_leman2_cells_*`; library materials (`MAT_vic_*`, `MAT_sk_*`, `MAT_h2_*`) are fine.
- Plain parts come from setkit (`vic.table`, `vic.shelf`, `vic.ware`, `timber.turned`, `timber.joinery`, `metal.bar`, `metal.bars`, `mats.*`).
- The file has `build(col, spec)` (deterministic; never resets or saves the scene or touches render settings), `TEST_VIEWS`
  (the spec `Cells`, `InCell` and `BehindDesk` cameras, close-ups within 1 m of a door lock and wicket, the bed, the capes and helmets, the bench rail) and, if something burns, `LIGHTS`.

**Read only:** `setkit/README.md`, `leman2/spec.py`, this brief.
**Test** on the rented box only, from the sets folder: `python box/boxtest.py leman2 cells 1280 720 48` (stills in `leman2/tests/`; add
`views=0,2` to repeat a few). Look at every still and fix what is wrong. Never run Blender on this PC; never rent, stop or
extend the box or touch processes you did not start. **Done:** PART STATS shows no badly named objects and under 600k tris, stills
look like a film set. Report in under 12 lines: what you built, tris, anything weak.
