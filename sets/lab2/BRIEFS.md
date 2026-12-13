# lab2 builder briefs

The room itself (floor, wall, windows, door, dome, hatch, gallery, stair, torches, shelving frame, furnace) is already
built from the setkit library by `castle_lab2.build_room()`. Two builder parts remain. One builder per brief.

---
## Brief 1: `apparatus` (write ONE file: `sets/lab2/apparatus.py`)

**Scope.** All the galvanic apparatus of Frankenstein's laboratory, positions from `spec.py`:
- `TERMINALS`: two great terminals 3.9 m tall flanking the table: cast iron foot, stacked porcelain insulator sheds
  (cracked, sooted), brass sphere 0.38 m radius on top (spun seam, dents, scorch where the arc lands).
- `COIL_BANK`: three induction coils 2.6 to 3.3 m tall: oak base, a core wound with copper wire whose turns are real
  geometry (a helix sweep, with a few slipped turns and shellac drips), oak cap, brass rod and ball.
- `RESONATORS`: two Tesla-style resonant coils about 2.7 m: wide primary of heavy copper tube on glass stand-offs, tall
  thin secondary of fine wire on a varnished former, spun toroid or ball top. (They replace the old tesla_coil.glb.)
- `SPARK_LADDER`: two diverging brass rods on porcelain feet. `GENERATOR`: a belt generator with a spoked cast flywheel
  1.7 m across on an oak bed, wound armature, commutator, oil cups, a belt (keep it under 1.4 m tall north of y = 2).
- `SWITCH_WALL`: a slate board 2.2 x 2.6 m bolted to the wall at 225 degrees: eight knife switches (some thrown), six
  dial meters with glass and needles, pilot lamps, a big throw lever, bus bars behind on porcelain standoffs.
- `LEYDEN_BENCH`: a plain bench 2.4 m long (use `timber.table`) with a battery of twelve Leyden jars: glass, tinfoil
  coats, brass rods and balls, linked by a copper bus.
- Cables: heavy rubber or gutta-percha cable with braid, slung and sagging between the pieces, lying on the floor, and
  ending at the two table lugs `TABLE_LUGS`; porcelain cleats where they cross the wall.
- The arcs: jagged, branching, tapering emissive geometry between the two terminal spheres (the hero arc, z about 3.5),
  up the spark ladder (three rungs), and a small one at a resonator top. Name every arc object with `_Arc_` in its name
  (the assembler hides those when the arcs control is 0). Never a card or a flat strip.

**Envelope.** The floor inside radius 5.9, EXCEPT: the table column |x| < 1.6, |y| < 0.95 (table part); the kept props
(`KEPT`: bench at 0 degrees 2.2 x 0.8 m, skeleton at 203 degrees, instrument table 1.25 x 0.7 m at (2.1, -1.5)); the furnace
(90 degrees, radius 4.6 to 6.2, 1.9 m wide); the shelving (270 degrees, radius above 5.8, 2.3 m wide); the walking line
from the door (180 degrees) to the table, 1 m wide. Outside radius 4.4 stay below z = 4.0 (gallery braces); under the
stair (132 to 215 degrees, radius above 4.7) stay below the treads: z < 5.4 * (angle - 127.6) / 82.8 - 0.3. On the wall
you own only the `SWITCH_WALL` panel and cable cleats.

**Interfaces.** `LIGHTS`: one entry per arc, names starting `Arc_`, cold blue-white (0.6, 0.78, 1.0): the hero arc about
1600 W at (0.2, 0, 3.5) radius 0.25, the ladder about 260 W, others small. Pilot lamps are emissive only. Stand
everything on `spec.FLOOR` (z = -0.008). Cables to the table stop at `TABLE_LUGS`; do not model the lugs.

**Film-quality rules.**
- Everything a camera can see within 1 m is real geometry: wire turns, rivets, bolts with washers, knurling, seams,
  insulator sheds, switch blades and hinges, meter needles behind real glass. Relief under a centimetre may be bump.
- No raw primitives: every edge chamfered or bevelled, turned work from lathe profiles with fillets, no faceted spheres
  (64 or more segments, or subdivision). Nothing clean: verdigris, scorch, dust on top faces, oil, chipped porcelain.
- Repeats must differ: seed each one (size, wear, rotation, damage). No two coils, jars, switches or meters identical.
- Object names start `LAB2_Apparatus_`; your own materials `MAT_lab2_apparatus_*` (shared `MAT_sk_*` / `MAT_h2_*` are
  fine). `build(col, spec)` must be deterministic and must not reset or save the scene or touch render settings.
- The file needs `build(col, spec)`, `TEST_VIEWS` (a wide, a medium and close-ups within 1 m of a terminal, a coil, the
  switch wall, the jars, an arc) and `LIGHTS`.

**Read only:** `sets/setkit/README.md`, `sets/lab2/spec.py`, this brief. Use setkit for plain parts (`metal.bar`,
`metal.bars`, `metal.chain`, `timber.table`, `timber.joinery`, `mats.*`); do not read or copy other sets' files.

**Test (always on the rented box, never on this PC), from the sets folder:**
`python box/boxtest.py lab2 apparatus 1280 720 48`  (add `views=0,3` for some views; stills come back to `lab2/tests/`).
It uploads only your file; the room is built round your part so you judge it in place. Look at every still with the
Read tool, judge hard against the LOOK in spec.py, and iterate (four rounds is normal). Never run Blender locally.

**Report:** what you built; PART STATS (triangles, build time); which views you judged and what is still weak; exact
positions and sizes others need (terminal sphere centres, cable ends, anything near the envelope edge).

---
## Brief 2: `table` (write ONE file: `sets/lab2/table.py`)

**Scope.**
- The operating table at `spec.TABLE` (2.3 x 1.0 m, pallet top at z = 1.05, head to +x): a riveted iron frame on a
  pedestal or four legs, an oak bed, a thin stained pallet, three leather restraint straps with real buckles and holes,
  an adjustable head clamp with the copper head electrode, four corner posts with forged rings, the two brass terminal
  posts at `TABLE_LUGS`. The sheeted figure is the kept prop (1.95 m long); the assembler lays it on the pallet: leave
  the pallet top clear and exactly at z = 1.05.
- The hoist: four chains (`metal.chain`, heavy links) from the corner rings straight up through the roof hatch to a
  timber hoist frame standing on the hatch curb (curb top z = spec.H + 0.27; use `timber.members`, pegged), a windlass
  with a drum, pawl, crank and wound chain, and the copper conductor coming down from the foot of the lightning mast
  (an iron pole rising from the frame to z = spec.H + 9) to the head electrode.
- On the shelving (`spec.SHELVES`; shelf tops at spec.FLOOR + 0.35 + i * (2.9 - 0.35 - 0.08) / 4 for i = 0..4, bays 2.0 m
  wide and 0.30 m deep, at 270 degrees): about forty specimen jars of differing size with thick glass, fluid with a
  meniscus, a specimen in each (organs, a hand, a brain, eyes: modelled, not pictures), waxed cloth or cork tops, paper
  labels; a dozen stoppered bottles; a row of leaning books; dust.
- Loose by the table: an enamel basin with stained water on a stool, a bucket, a tray of instruments on the pallet edge
  (saw, scalpels, forceps, needles: real shapes with `mats.steel()`).

**Envelope.** The column |x| < 1.6, |y| < 0.95 from the floor up through the hatch; above the roof |x|, |y| < 2.7 from
z = spec.H + 0.27 to spec.H + 9; the shelf bays; a 0.8 m circle for the stool and bucket at about (-0.4, -1.5). The
hatch opening is 3.2 m square (|x|, |y| < 1.6): chains and conductor pass through it clear of the curb and the two open
leaves (which stand on the west and east sides, x = -/+ 1.65, leaning outward).

**Interfaces.** The apparatus builder ends its cables at `TABLE_LUGS`: put a brass post with a wing nut at each. The
table is at rest (not hoisted); no animation. No `LIGHTS` are needed unless you add a flame.

**Film-quality rules.**
- Everything a camera can see within 1 m is real geometry: chain links, rivets, buckles and strap holes, stitching as
  relief, glass with thickness, labels as curled paper with thickness. Relief under a centimetre may be bump.
- No raw primitives: every edge chamfered or bevelled; lathe profiles with fillets; 48 or more segments on anything
  round near a camera. Nothing clean: rust blooms, old stains on the oak and pallet, dust, cloudy fluid, fingerprints.
- Repeats must differ: seed each jar, bottle, book, strap and instrument (size, fill, tilt, damage).
- Object names start `LAB2_Table_`; your own materials `MAT_lab2_table_*` (shared `MAT_sk_*` / `MAT_h2_*` are fine).
  `build(col, spec)` must be deterministic and must not reset or save the scene or touch render settings.
- The file needs `build(col, spec)` and `TEST_VIEWS` (wide from the Door camera, medium on the table, close-ups within
  1 m of a strap and buckle, the head electrode, a shelf of jars, the windlass seen from the gallery).

**Read only:** `sets/setkit/README.md`, `sets/lab2/spec.py`, this brief. Use setkit for plain parts (`metal.chain`,
`metal.bar`, `timber.members`, `timber.joinery`, `timber.turned`, `mats.old_glass`, `mats.steel`, `mats.pewter`).

**Test (always on the rented box, never on this PC), from the sets folder:**
`python box/boxtest.py lab2 table 1280 720 48`  (add `views=0,3` for some views; stills come back to `lab2/tests/`).
It uploads only your file; the room is built round your part so you judge it in place. Look at every still with the
Read tool, judge hard against the LOOK in spec.py, and iterate (four rounds is normal). Never run Blender locally.

**Report:** what you built; PART STATS (triangles, build time); which views you judged and what is still weak; exact
positions others need (lug posts, chain lines through the hatch, hoist frame footprint, mast foot).
