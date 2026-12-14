# millers2 builder briefs

The room itself is built from the setkit library by `millers_court2.build_room()` (see `OWNS` in spec.py). Two builder
parts remain, one builder each. No body, blood or gore anywhere in this set.

---
## Brief 1: `bed` (write ONE file: `sets/millers2/bed.py`)

**Scope** (places in spec.py):
- The bedstead at `BED`, head to the south wall, its east side against the boarded partition (inner face about x = 1.816): a cheap old
  stained-wood bed, 0.95 x 1.9 m: turned posts with worn finials, a head of two rails and a shaped board (top 1.12), a lower
  foot (0.82), side rails, a few visible slats, one leg on a folded wad of paper because the floor dips.
- The bedding, just slept in and thrown back: a lumpy straw-stuffed ticking mattress (woven blue-grey stripe, buttoned, sagging
  in the middle, straw at a burst seam), a greyed sheet pulled off one corner, a flat bolster and one pillow with a dent, two
  thin blankets (one brown army blanket with a stripe, one darned grey) rucked towards the foot and hanging over the west side
  to 0.15 m off the floor, a patchwork or crochet cover slipping off the foot. The bed is empty and unstained.
- Under the bed: an enamel or earthenware chamber pot and a pair of worn side-sprung boots, one fallen over.
- The box of belongings at `BOX`: a tin trunk with a domed lid, worn paint, straps and hasp, a bonnet on top of it.

**Envelope.** Inside `BED` plus 0.12 m of hanging bedding to the west and north, up to z = 1.2; inside `BOX` plus 0.04 m, up to
z = 0.55. Keep clear: the bedside table `STAND` and the Door camera at (1.35, 1.6).

**Rules.** Everything a camera can see within 1 m is real geometry: no raw primitives, every edge rounded and worn, nothing
clean, no two repeats alike (seed each). Pictures only for printed or written faces, on a shaped thing. Cloth is thick,
hemmed, gathered and creased by its own weight (simulate it and apply, or sculpt it with several scales of fold), never a flat sheet.
- Object names start `MILLERS2_Bed_`, your materials `MAT_millers2_bed_*`; library materials (`MAT_vic_*`, `MAT_sk_*`, `MAT_h2_*`) are fine.
- Plain parts come from setkit (`vic.table`, `vic.shelf`, `vic.ware`, `timber.turned`, `timber.joinery`, `metal.bar`, `metal.bars`, `mats.*`).
- The file has `build(col, spec)` (deterministic; never resets or saves the scene or touches render settings), `TEST_VIEWS`
  (the spec `Bed` and `Door` cameras, a medium view of the whole bed, close-ups within 1 m of the pillow end, the blanket folds and the trunk) and, if something burns, `LIGHTS`.

**Read only:** `setkit/README.md`, `millers2/spec.py`, this brief.
**Test** on the rented box only, from the sets folder: `python box/boxtest.py millers2 bed 1280 720 48` (stills in `millers2/tests/`; add
`views=0,2` to repeat a few). Look at every still and fix what is wrong. Never run Blender on this PC; never rent, stop or
extend the box or touch processes you did not start. **Done:** PART STATS shows no badly named objects and under 600k tris, stills
look like a film set. Report in under 12 lines: what you built, tris, anything weak.

---
## Brief 2: `linen` (write ONE file: `sets/millers2/linen.py`)

**Scope** (places in spec.py):
- The washstand at `WASHSTAND`, back to the south wall: painted deal worn to the wood, turned legs, a lower shelf, one drawer, a
  splash-back with a shaped top, a round hole in the top holding a big ironstone basin with a blue line and a chip, a
  jug that nearly matches standing on the shelf, a soap dish with a cracked sliver of soap, a comb, a small spotted mirror
  leaning on the splash-back, a thin huckaback towel over the side rail.
- Clothes over the second chair (`CHAIRS[1]`, seat top 0.45, yaw -0.95, its back on its local -y side): a dark stuff skirt folded
  over the back, a striped cotton petticoat and a fringed shawl on the seat, one stocking hanging to the floor.
- On two nails at `NAIL` on the south wall (face y = -1.838): a worn velvet-trimmed jacket and a straw bonnet by its ribbon.
- Rags in the broken panes: at each place in `BROKEN_AT` a wad of old cloth stuffed through the hole, bulging about 0.1 m on both
  sides of the glass plane (y = 1.942) and filling most of the hole, with a corner hanging inside.
- The coat hung as a curtain at `CURTAIN`: a man's heavy black pilot coat on a string between two nails, collar to the top,
  pulled aside to cover only the EAST half of the large window (x -0.98 .. -0.40) so that the `Window` camera sees past it.

**Envelope.** Washstand footprint plus 0.06 m, up to z = 1.35; the chair's own footprint plus 0.1 m; within 0.35 m of the nails;
coat and rags between y = 1.60 and y = 2.04. Nothing within 0.25 m of the candle flame at (-0.86, 1.45, 1.07).

**Rules.** Everything a camera can see within 1 m is real geometry: no raw primitives, every edge rounded and worn, nothing
clean, no two repeats alike (seed each). Pictures only for printed or written faces, on a shaped thing. Cloth is thick,
hemmed, gathered and creased by its own weight (simulate it and apply, or sculpt it with several scales of fold), never a flat sheet.
- Object names start `MILLERS2_Linen_`, your materials `MAT_millers2_linen_*`; library materials (`MAT_vic_*`, `MAT_sk_*`, `MAT_h2_*`) are fine.
- Plain parts come from setkit (`vic.table`, `vic.shelf`, `vic.ware`, `timber.turned`, `timber.joinery`, `metal.bar`, `metal.bars`, `mats.*`).
- The file has `build(col, spec)` (deterministic; never resets or saves the scene or touches render settings), `TEST_VIEWS`
  (the spec `Door`, `Fireplace` and `Window` cameras, close-ups within 1 m of the washstand top, the chair, each stuffed pane and the coat) and, if something burns, `LIGHTS`.

**Read only:** `setkit/README.md`, `millers2/spec.py`, this brief.
**Test** on the rented box only, from the sets folder: `python box/boxtest.py millers2 linen 1280 720 48` (stills in `millers2/tests/`; add
`views=0,2` to repeat a few). Look at every still and fix what is wrong. Never run Blender on this PC; never rent, stop or
extend the box or touch processes you did not start. **Done:** PART STATS shows no badly named objects and under 600k tris, stills
look like a film set. Report in under 12 lines: what you built, tris, anything weak.
