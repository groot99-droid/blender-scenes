# cellar2 builder briefs

The rooms themselves (floors, walls, vaults, ribs, cross walls and arches, the west door, crypt steps, barred graveyard
door, coffin ledges, stone sink, torches, the slab lamp, bottle-rack frames) are already built from the setkit library
by `castle_cellar2.build_room()`. Two builder parts remain. One builder per brief.

---
## Brief 1: `tombs` (write ONE file: `sets/cellar2/tombs.py`)

**Scope.** The crypt's dead and the dissection slab, positions from `spec.py`:
- Two chest tombs at `TOMBS[1]` and `TOMBS[2]` (the other two are the kept model sarcophagus.glb, which the assembler
  places; yours must differ from it and from each other). Each about 2.3 x 0.95 m, chest 0.85 to 0.95 m high, long
  way along x: a moulded plinth and lid slab, sides carved with blind arcading or shields in real relief, and on the lid a
  recumbent effigy modelled in the round (one armoured knight with hands in prayer and feet on a hound, one lady in a
  long gown and wimple, head on two cushions), worn smooth on the high points, a nose or a hand broken off.
- On the four coffin ledges (`LEDGES`: stone benches 2.1 x 0.9 m, top z = 0.62, built by the room): two lead-sheathed
  coffins with seams and handles, one rotted oak coffin with a split lid, loose long bones and a skull, a fallen
  inscribed slab leaning on a ledge, rags; cobwebs in the corners between ledge, wall and vault.
- The dissection slab at `SLAB` (2.7 x 1.24 m, top z = 0.92): a grey-veined marble slab 0.14 m thick with a raised
  rim, drain grooves and a drain hole at the foot (-x end), on two coursed stone supports, stained; a wooden bucket
  under the drain; a pillow block at the head. The sheeted figure is the kept prop: the assembler lays it on z = 0.92.
- If time allows: the three anatomical charts on the north wall (`CHARTS`, each 1.0 m wide, z 1.1 to 2.5) as aged
  paper sheets with thickness, curl, pins and torn corners, the drawing generated in code into an image.

**Envelope.** Each tomb within 1.25 m of its centre along x and 0.55 m along y, up to z = 1.6. On the ledges from the
ledge top to z = 1.5, inside the ledge footprint. The slab within 1.5 m of its centre along x and 0.75 m along y, up to
z = 0.92 (nothing above the slab top except the pillow block: the figure and the lamp are there). The bucket within
0.4 m of (17.9, 0.5). The charts within 0.05 m of the north wall face (y = 5.0). Keep clear: the crypt's centre aisle
|y| < 0.75; the steps (x > 43.2); the kept props (`KEPT`); the instrument table at (20.3, 1.75).

**Interfaces.** Stand everything on `spec.FLOOR` (z = -0.008); ledge tops are at 0.62 exactly. No `LIGHTS` needed. Set
`TEST_ROOMS = ("dissect", "crypt")` in your file so only those two rooms are built round your part.

**Film-quality rules.**
- Everything a camera can see within 1 m is real geometry: carved relief as displaced or modelled surface (2 cm deep
  or more), mouldings as profiles with returns, faces, hands and folds modelled (metaballs or sculpted subdivision
  turned to mesh are fine). Relief under a centimetre (tooling, pitting) may be bump.
- No raw primitives: every arris rounded and chipped (the library blocks already are); nothing clean: damp at the
  base, dust on tops, old blood and limescale on the marble, lead oxide bloom, rot.
- Repeats must differ: seed each tomb, coffin, bone and panel (size, wear, damage).
- Object names start `CELLAR2_Tombs_`; your own materials `MAT_cellar2_tombs_*` (shared `MAT_sk_*` / `MAT_h2_*` are
  fine: use `mats.aged_stone()` for the tombs so they match the room). `build(col, spec)` must be deterministic and
  must not reset or save the scene or touch render settings.
- The file needs `build(col, spec)`, `TEST_ROOMS` and `TEST_VIEWS` (the Crypt and Slab cameras from spec, a medium on
  each tomb, close-ups within 1 m of an effigy's face and hands, a ledge, the slab's drain end).

**Read only:** `sets/setkit/README.md`, `sets/cellar2/spec.py`, this brief. Use setkit for plain parts (`stone.ashlar`,
`stone.blocks`, `timber.turned`, `timber.joinery`, `metal.bar`, `mats.*`); do not read or copy other sets' files.

**Test (always on the rented box, never on this PC), from the sets folder:**
`python box/boxtest.py cellar2 tombs 1280 720 48`  (add `views=0,3` for some views; stills come back to `cellar2/tests/`).
It uploads only your file; the rooms are built round your part so you judge it in place. Look at every still with the
Read tool, judge hard against the LOOK in spec.py, and iterate (four rounds is normal). Never run Blender locally.

**Report:** what you built; PART STATS (triangles, build time); which views you judged and what is still weak; whether
the kept sarcophagus and sheeted-figure models read as plastic beside your work (say so, do not rebuild them); sizes
others need (tomb footprints and heights, slab rim height).

---
## Brief 2: `cellarage` (write ONE file: `sets/cellar2/cellarage.py`)

**Scope.** The wine cellar, the cold store and the ironwork, positions from `spec.py`:
- `TUNS`: two great tuns lying on oak cradles (use `timber.joinery` for the cradles), about 2.1 m long and 1.5 m
  across, heads facing south: separate tapered staves with a real bilge, eight riveted iron hoops that have slipped a
  little, a head of boards with a cross bar, a bung, a brass tap with a drip stain and a tin cup on a chain.
- `BARRELS`: about ten standing barrels and firkins of differing size along the north wall, three stacked two high, one
  on its side on chocks, one stove in; chalk marks; wine stains on the flags below a tap.
- Bottles in the three rack frames (`RACKS`: 1.6 m wide, six shelves; shelf tops at spec.FLOOR + 0.2 + i * (2.0 - 0.2 -
  0.08) / 5, bays 1.47 m wide and 0.4 m deep): about 150 dark glass bottles lying neck out, of a few differing shapes
  and fills, dusty, some missing, a few broken on the floor below (use `scatter.instances` for shards), cobwebs.
- `ICE`: blocks of ice stacked two high, cloudy and wet, with sacking over some (the room already strews straw thick
  there). `HOOK_RAIL`: an iron rail hung from the vault on three rods with six S-hooks. `TRESTLE`: a board top at
  z = 0.76 on two trestles; the second sheeted figure is the kept prop, laid there by the assembler.
- `GATE`: the iron gate on the crypt side of the x = 36 doorway: a flat-bar frame 1.8 x 2.45 m with an arched top to fit
  the doorway head, nine upright bars with forged spear points through pierced rails, two strap hinges on pintles
  leaded into the north jamb, a lock box with a hasp, a chain and padlock hanging loose. It stands a quarter open,
  swung into the crypt. Parent every gate object to an empty named `CELLAR2_Cellarage_GatePivot` placed on the hinge
  line (x = 36.32, y = 0.9), rotated for the open angle, so the assembler can drive it.
- `WALL_CHAINS`: two chains with open cuffs on staples in the south wall of the dissecting room (`metal.chain`).

**Envelope.** Wine cellar x 0.4 to 7.2: barrels within 1.1 m of the north wall; bottles inside the rack bays and within
1 m of the racks on the floor. Cold store x 7.4 to 12.6: tuns within 2.3 m of the north wall, ice within `ICE`, the
trestle 2.2 x 0.9 m about `TRESTLE`. Keep the centre aisle |y| < 1.2 clear from x = 0.3 to 12.7, and the torches
(`TORCHES`: back plates at z 1.9, flames 0.44 m out and 0.57 m up) with 0.4 m of air round each flame. The gate
within 1.9 m of its pivot, in the crypt only, clear of the tombs (`TOMBS`).

**Interfaces.** Stand everything on `spec.FLOOR` (z = -0.008). The vault over the hook rail is at
z = 2.6 + 2.4 * sqrt(1 - (y / 5) ** 2) = 4.75 at y = 2.2: run the rods up into it. No `LIGHTS` needed.

**Film-quality rules.**
- Everything a camera can see within 1 m is real geometry: every stave, hoop and rivet, bottle glass with thickness and
  a punt, corks and wax, bar ends, hinge knuckles, links. Relief under a centimetre (grain, pitting) may be bump.
- No raw primitives: every edge chamfered or bevelled; lathe profiles with fillets; 48 or more segments on anything
  round near a camera. Nothing clean: rust runs below iron, tide marks on staves, dust on every upward face, mould.
- Repeats must differ: seed each barrel, stave, bottle variant, ice block, hook and bar (size, wear, tilt, damage).
- Object names start `CELLAR2_Cellarage_`; your own materials `MAT_cellar2_cellarage_*` (shared `MAT_sk_*` /
  `MAT_h2_*` are fine). `build(col, spec)` must be deterministic and must not reset or save the scene or touch render
  settings.
- The file needs `build(col, spec)` and `TEST_VIEWS` (the Wine and Tunnel cameras from spec, a medium on the tuns and on
  the racks, close-ups within 1 m of a tun head and tap, a barrel, bottles in a rack, the gate lock and a hinge).

**Read only:** `sets/setkit/README.md`, `sets/cellar2/spec.py`, this brief. Use setkit for plain parts (`metal.bar`,
`metal.bars`, `metal.chain`, `timber.joinery`, `timber.boards`, `timber.turned`, `scatter.instances`, `mats.*`).

**Test (always on the rented box, never on this PC), from the sets folder:**
`python box/boxtest.py cellar2 cellarage 1280 720 48`  (add `views=0,3` for some views; stills come back to `cellar2/tests/`).
It uploads only your file; the rooms are built round your part so you judge it in place. Look at every still with the
Read tool, judge hard against the LOOK in spec.py, and iterate (four rounds is normal). Never run Blender locally.

**Report:** what you built; PART STATS (triangles, build time); which views you judged and what is still weak; sizes
others need (tun and barrel footprints, the gate's swing, what stands near a torch).
