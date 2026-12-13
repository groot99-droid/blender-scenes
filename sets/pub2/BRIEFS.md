# Ten Bells rebuild (pub2): builder briefs

Four parts, one builder each: `shell`, `frontage`, `bar`, `furnishings`. Give a builder the **Common** section and
its own part's section; together they are the whole brief.

---

## Common (every builder)

You are building ONE part of a Blender 5.2 film set in Python: the public bar of the Ten Bells public house,
Whitechapel, on a wet autumn night in 1888, for a Jack the Ripper story. Three other builders are building the
other three parts at the same time. The previous version of this set was boxes with flat textures (a slab bar, a
ceiling that was only a picture of pressed tin, pictures on flat sheets, downloaded chairs) and the owner rejected
it. This one is modelled.

All paths are under `C:\Users\utopi\Pipelines-Plugin-main\room-3d\blender\sets\`.

### Read first
1. `pub2\spec.py`, all of it: the axis convention, every measurement, `LOOK`, `ART`, `OWNS`, `WALL_ITEMS`, the cameras.
   **Do not edit it.** If a measurement is wrong or missing for you, work round it and say so in your report.
2. `pub2\test_part.py` (its docstring is the part contract).
3. For what a finished part file looks like: the first 120 lines and `build()` of `hall2\joinery.py` (a part of
   another set built by this method: geometry collected as numpy chunks into a handful of joined objects, a bevel
   modifier on every arris, per-piece tone and wear attributes feeding the material).
4. The old pub, so you know the room: `whitechapel_interiors.py`, function `pub()`, and its renders in
   `..\renders_box\catalogue\ten_bells\*.jpg` (open them with the Read tool). Keep the room, layout and feel of
   those; replace the method.

### What you write
- **One file: `pub2\<part>.py`.** Nothing else, except your own test renders, which the harness writes to
  `pub2\tests\<part>_<n>.jpg`, and scratch files in your scratchpad. Do not touch `spec.py`, `test_part.py`,
  `ten_bells2.py`, another part's file, `kit.py`, `whitechapel_interiors.py` or anything in `hall2\`.
- The contract:
  ```python
  def build(col, spec) -> None        # make your objects in collection `col`
  TEST_VIEWS = [((x, y, z), (look x, y, z), lens_mm), ...]   # a wide, a medium, and close-ups within 1 m of each kind of thing you made
  LIGHTS = [(name, (x, y, z), watts, (r, g, b), radius), ...] # optional: point lights for what your flames cast
  ```
  `build()` must be deterministic (seed every random generator; the same file gives the same set), and must **not**
  reset, load or save the scene, change render or colour settings, add cameras, lights or a world, or delete anything it
  did not make. Lights come only through `LIGHTS` (the harness and the assembler create them). A light whose name
  starts `Fire` follows the fire control; any other follows the gas control.
- Names: every object `PUB2_<Part>_...` (`PUB2_Shell_`, `PUB2_Frontage_`, `PUB2_Bar_`, `PUB2_Furnishings_`); every
  material `MAT_p2_<part>_...` (lower case part). Meshes, images and node groups you create should carry `p2_<part>`
  too, so that nothing collides with another part. The harness prints anything badly named.

### The film-quality rules
- **Real geometry within 1 m of any camera.** The four set cameras are in `spec.CAMERAS`, but close-up cameras will
  be put within a metre of everything you make, so treat every surface as one a camera can come up to. No plane with
  a picture standing in for shape: mouldings, panels, tiles, relief, glazing bars, frames, turned work, bottles are
  modelled. Relief finer than about a centimetre (grain, crazing, pitting, weave) may stay in the material as bump.
  A printed or painted image (wallpaper pattern, the face of a bill, the lettering on a mirror, etching on a pane)
  may be an image, on a thing of the right shape and thickness.
- **Every edge chamfered or rounded.** No razor arris anywhere: bevel modifier or modelled chamfer, sized to the
  material (0.5 to 1 mm on glass and metal, 1.5 to 3 mm on joinery, more where worn).
- **Repeated elements differ.** Seed each one: size, tilt, tone, wear, damage. No two tiles, boards, bottles, chairs,
  spindles or panes should be recognisably the same thing side by side. Check your renders for it.
- **Each element is its own clean mesh island or an instance.** A board, a tile, a bottle is a closed piece, not a
  face of a shared slab. Join pieces per assembly into a handful of objects (hundreds of objects is fine, tens of
  thousands is not). For large counts (tiles, sawdust, bottles) instance or build with numpy; do not use bpy.ops in
  loops. Do not join, apply or unparent an instancing carrier and its child.
- **Age and use.** Everything here has been used daily for years. The brief below names the signs each thing should
  carry. Wear goes where hands, boots, pots and smoke actually go.
- **Triangle budget:** up to about 3 million evaluated triangles for your part (the harness prints the count). Spend
  them near where cameras go.
- **Materials** are procedural or use the read-only art listed in `spec.ART` (load with
  `bpy.data.images.load(path, check_existing=True)`; paths relative to your file: `Path(__file__).resolve().parent.parent / "art"`).
  Use that art for colour and pattern only. The `_height` maps may be used to displace real geometry.
- **No downloads, no paid or online services, no generated models** (no Meshy, no asset libraries, no `props\*.glb`).
  Everything is made in code in your file.
- Stay inside your envelope and honour the interfaces below; the other three builders rely on them and cannot see
  your work until assembly.

### Test command (Bash; never `--factory-startup`; never stop Blender by a process-name pattern, only your own PID)
```
cd "C:/Users/utopi/Pipelines-Plugin-main/room-3d/blender/sets" && BLENDER_USER_RESOURCES="C:/Users/utopi/AppData/Local/Temp/claude/s/841660041393/scratchpad/blender_iso" "/c/Program Files/Blender Foundation/Blender 5.2/blender.exe" -b --python pub2/test_part.py -- <part>
```
Optional arguments after the part: `width height samples` (default 640 360 24; keep it there or lower, the render is
capped at 4 threads because four builders share this PC) and `views=0,3` to render only some of your `TEST_VIEWS`.
It prints `PART STATS` (objects, triangles, build time, bad names) and writes `pub2\tests\<part>_<n>.jpg`. If you
set a render path yourself anywhere, make it absolute (Blender resolves a relative one against the drive root).
Run long builds in the background and wait for them; do not start a second Blender while your first is rendering.

**Look at your renders with the Read tool and judge them hard**, as a film art director would, against `spec.LOOK`.
Ask of each: is anything a box, a tube or a flat sheet? Do repeats repeat? Is it too clean, too even, too new?
Does it float, intersect or gap? Then fix and render again. Four rounds is normal; do not stop at the first one that
runs. A part tested alone looks lighter and cleaner than it will in the set: err darker and dirtier.

### Report back (short)
1. What you built (the list of things, how each is made).
2. `PART STATS`: triangles, objects, build time.
3. What is still weak or unfinished, honestly, and any shortcut you took (say what stands in for what).
4. What the other parts and the assembler need to know: exact sizes, positions and clearances of anything they
   touch, anything you moved from the spec, your `LIGHTS`, good close-up camera positions for your work.

---

## Part 1: `shell` — the room, its surfaces and the fireplace

**File:** `pub2\shell.py`. Prefixes `PUB2_Shell_`, `MAT_p2_shell_`. Test: `... pub2/test_part.py -- shell`.

**Envelope:** the inside surface of the box `X0..X1, Y0..Y1, 0..H`, finishes within `WALL_PROUD` (0.03 m) of the
nominal wall planes except the mouldings listed in the spec; the solid of the west and south street walls outward to
`WALL_T`; the chimney breast and hearth (`spec.HEARTH`: x -4.8..-2.4, 0.45 m deep, hearth slab and fender on the
floor out to `floor_y`); the ceiling down to the beam undersides (3.92) and the cornice; the two columns.

**Build:**
- **Floor.** Individual deal boards about 0.13 m wide running east-west, random lengths 1.8 to 4 m with staggered
  butt joints, wall to wall including behind the bar. Each board its own piece: slightly different height (within
  `FLOOR_SINK`, 5 mm), cupped or dished, gaps of 1 to 4 mm with dirt set below, rounded worn arrises, nail heads in
  pairs at the joists (joists run north-south, one every 0.4 m in x), a few boards split, a few replaced in paler
  wood, a patch let in. Worn paths: door to bar, along the counter front, round the fire: boards dished and paler
  there, darker and greasier along the walls. Ring stains and burns from dropped matches. No sawdust (furnishings).
- **Skirting** 0.25 high, mahogany, moulded top, in separate lengths with mitred corners and scarf joints, scuffed
  and kicked pale along the bottom, stopping square at `clear opening +- ARCH` at the door and round the breast.
- **Tile dado** from the skirting to 1.50: individual bottle-green glazed tiles 0.15 m (about 4,500 of them), each a
  thin pillowed piece with rounded edges and its own tilt (fractions of a millimetre), tone and gloss; recessed
  grey-brown grout; crazing in the material; a few dozen chipped at a corner, a few cracked across, three or four
  patches replaced in a slightly wrong green or cream, greasy darkening at shoulder and seat height where people
  lean (above the west bench at 0.5..1.0, beside the settle), soot-browned near the fire. Then the **band** of dark
  blue tiles 1.50..1.65 (a moulded/relief tile is welcome) and a **moulded mahogany cap** 0.07 high to 1.72.
  Tiles stop at the rough holes (clear opening + `ROUGH`) with cut tiles where needed. Under the windows the tiling
  simply runs up to the hole at z = 0.94.
- **Papered wall** from the cap to the cornice: faded damask (`art/victorian/wall_damask_faded` + height for an
  embossed feel). Paper is flat, so a plane is right here, but hung in drops 0.53 m wide with visible seams, a few
  lifting edges and one or two peeled corners modelled as real curled paper, damp stain in the north-east corner,
  smoke gradient (browner towards the ceiling), a paler rectangle or two where a picture once hung, and darker halos
  above each gas bracket position (`spec.BRACKETS`).
- **Picture rail** at 3.30 (mahogany, moulded, mitred, in lengths), a **gilt bead** under the cornice, and the
  **plaster cornice** (`spec.CORNICE`: 0.31 drop, 0.27 out): a real run moulding with an enrichment (egg-and-dart,
  dentils or modillions modelled, not bump), internal mitres at the four corners, external mitres round the breast,
  hairline cracks at the joints, a chipped length, a brown water stain, cobweb in a corner. All of these return round
  the chimney breast.
- **Street walls.** The west and south walls as solids 0.35 m thick with a clean rectangular hole right through at
  each opening, `ROUGH` (0.06) larger than the clear opening all round (door: not below the floor). Plain rendered
  reveal faces inside the holes (frontage covers them). Outer face: London stock brick, sooty (it is seen only as a
  blur through glass and at the door reveal).
- **Ceiling** at 4.2: the three **boxed beams** (`BEAMS_Y`, 0.20 wide, 0.28 deep, panelled soffit, a moulding down
  each side, stopping against the cornice) and, in the four bays between them, the **pressed-tin ceiling as real
  relief**: panels `CEIL_PANEL` 0.6 m square, each a displaced sheet (use `art/victorian/ceiling_pressed_tin_height.png`
  as the displacement source, or model the pattern) with real depth of 10 to 15 mm, lapped edges with nail heads, a
  moulded filler strip against the beams and cornice; a few panels dented, sagging at a seam or lifting at a corner,
  one replaced plain. Painted cream long ago, now smoke-yellowed to tobacco brown, nearly black in a halo above each
  gasolier (`spec.GASOLIERS`) and above each bracket. Two **ceiling roses**, radius `ROSE_R`, at `spec.GASOLIERS`:
  modelled acanthus leaves in rings, a 30 mm hole at the centre for the gas pipe, paint clogging the detail, soot.
- **Columns** at `spec.COLUMNS`: cast iron, floor to ceiling: a moulded octagonal or round base to 0.5 m, a slightly
  tapered fluted shaft, a foliage capital 0.35 high spreading to radius 0.20 under the beam line, casting seams,
  many coats of chipped dark paint showing an earlier colour, bare polished iron where hands grip at 1.0..1.5 m,
  boot scuffs on the base. Each stays inside radius `keep_clear`.
- **Fireplace** (`spec.HEARTH`). The breast with tiles, cap, paper, rail and cornice returned round it. A
  **chimney-piece** in painted or marbled slate or mahogany: jambs with consoles, frieze, mantel shelf at 1.45
  projecting 0.22. A **cast-iron register grate**: arched plate with cast ornament, fire bars, ash pan, trivet, canted
  tiled cheeks (pattern tiles, a few cracked by heat). **The fire**: a heap of individual coals, the top ones black
  and dull, the heart glowing (emission from the gaps, hottest low in the middle), small flames as real shaped
  volumes or modelled translucent tongues (not image cards), ash and clinker in the pan and spilled on the hearth,
  soot up the plate and smoke staining on the breast above the opening. A stone or slate **hearth slab**, a pierced
  brass or steel **fender** (dented, polished only on top), **fire-irons** (poker, tongs, shovel on a stand or leaning),
  a dented copper or iron **coal scuttle** with coal in it, a hearth brush. On the mantel shelf: a pair of spill
  vases with paper spills, a tobacco jar, a matchbox holder, a cheap pair of Staffordshire dogs or a candlestick,
  dust. Leave the breast face above the shelf (z > 1.72) bare for frontage's overmantel mirror.
  `LIGHTS`: `("Fire_coal", ...)` about 150 to 250 W, orange (1.0, 0.4, 0.1), placed **in front of** the grate
  (about 0.5 m out, 0.45 high), not inside it; a small lamp inside the grate is fine.

**Interfaces you must honour**
- frontage fills the six holes and laps an architrave 0.15 over your wall face round each: keep the wall face flat
  and finished out to the hole. Stop skirting and dado cap square at `clear +- ARCH`. Window boards sit at z 0.96..1.02.
- frontage hangs gasoliers from the rose centres (leave the 30 mm hole; pipe radius 12 mm) and fixes brackets at
  `spec.BRACKETS` and mirrors at `spec.WALL_ITEMS`: no moulding or relief of yours above 0.03 proud at those spots.
- bar stands on your floor against the east wall (`BACK_BAR`, to x = 5.40) and its counter's north arm butts the east
  wall; your tiles and skirting run behind them unbroken. furnishings' bench, settle and piano stand against your
  walls; sawdust lies on your boards.
- Nothing of yours on the floor outside the hearth zone and column bases.

**TEST_VIEWS** should include: the Door camera; the Hearth camera; a rake along the floor; the fire within 1 m; the
tile dado, cap and skirting within 0.6 m; the cornice and a ceiling panel from 1 m below; a column base and capital.

---

## Part 2: `frontage` — street door, windows, glass, mirrors and gaslight

**File:** `pub2\frontage.py`. Prefixes `PUB2_Frontage_`, `MAT_p2_frontage_`. Test: `... pub2/test_part.py -- frontage`.

**Envelope:** everything inside the six rough holes in the west and south walls, from the outside face to the room
side, plus an architrave on the room side out to `ARCH` (0.15) beyond each clear opening and at most 0.045 proud;
window boards (`spec.SILL`); the snob screens on the counter (`spec.SNOB_SCREEN`); the four mirrors at their
`WALL_ITEMS` places (frames up to 0.12 beyond the glass size, up to 0.09 proud of the wall); the six brackets
(`spec.BRACKETS`, within 0.40 of the wall) and two gasoliers (`spec.GASOLIERS`, hanging from the ceiling at 4.2 down
to about 2.6, within radius 0.55).

**Build:**
- **Five windows** (`WIN_W`, `WIN_S`: clear openings 2.4 to 2.8 m wide (one 1.6), sill 1.0, head 3.0). Each a real
  mahogany-grained or dark painted frame set in the reveal with the glass plane `GLASS_OUT` (0.12) outside the inner
  wall face: moulded frame, one or two mullions, a transom at about 2.35 with small top lights above, glazing bars
  with real putty lines, panelled linings to the reveal, a moulded **architrave** with corner blocks on the room
  side, a **window board** with a rounded nosing (dead flies, a pot left on it, ring marks), and a stone sill
  outside. **Glass** as separate panes of real thickness, each tilted a hair so reflections break: lower panes
  acid-etched/frosted with a clear cut border; the centre pane of each window carries the etched and gilt lettered
  panel (`art/victorian/glass_public_bar.png` and `glass_saloon_bar.png`, alternating, as the old set had them) as a
  pattern in the glass material (roughness/transmission), not a white sheet in front of it; top lights in
  brilliant-cut or coloured leaded glass with real lead cames. One pane cracked corner to corner, one replaced in
  plain frosted glass without lettering, condensation and runs of rain on the outside, grime in the corners.
  A brass rail on brackets across each window at about 1.9 with a short net or rep **half-curtain** on rings is
  welcome if modelled as cloth with folds (not a flat sheet). The glass must pass light: the street glow outside is
  the room's cold light.
- **The street door** (`spec.DOOR`, 1.2 wide, 2.4 high, south wall by the corner): frame, a pair of narrow
  half-glazed swing doors (or one door; say which) with etched glass in the upper panels reading through to the
  street glow, bolection-moulded lower panels, brass push plates worn to the base metal, kick plates dented and
  scuffed, a brass pull handle, hinges, a letter flap, a worn stone or brass-nosed threshold, draught strip, one
  door standing a few degrees off closed. Paint or varnish worn through round the handle and along the meeting
  stile; mud splash low down. The Door camera stands 0.9 m inside this door looking away from it; another camera
  will look straight at it from 1 m.
- **Snob screens** (`spec.SNOB_SCREEN`): on the bar's north arm counter top (z = 1.12), a run from x 3.5 to 5.0
  along y = 1.5: a slender mahogany frame on small brass feet with five or six pivoting etched-glass panes about
  0.25 x 0.35 in their own frames on brass pivots, each turned to a different angle, one missing its glass.
  Nothing on the west arm (two set cameras look across it).
- **Four advertising mirrors** (`WALL_ITEMS` owner frontage: fine ales overmantel 1.8 x 1.2 on the breast face at
  y = `HEARTH.y_front`; Old Tom gin on the north wall; imported cigars on the south wall; porter and wines on the
  west pier). Each: real bevelled plate glass of 6 mm with the silvering **behind** the glass, the lettering from
  `art/victorian/mirror_*.png` with `*_mask.png` deciding where the silver shows; foxing and black spots creeping in
  from the edges, a film of smoke; in a **carved and moulded frame** (gilt composition: modelled running ornament,
  corner cartouches; gilding rubbed to red bole on the high points, a chipped corner showing white plaster, one
  frame of ebonised wood with a gilt slip), hung from the picture rail on chains or cord with real hooks, tilted
  forward a degree or two.
- **Six gas wall brackets** at `spec.BRACKETS` (burner at z 2.30, 0.30 off the wall): a cast brass back plate, a
  swan-neck or scrolled arm of real pipe section with a joint, a tap with its lever at a different angle on each, a
  gallery holding a frosted or etched **glass globe or tulip shade** of real thickness (one chipped, one missing so
  the bare fishtail flame shows, all smoked brown at the top), the **flame** itself as a small shaped emissive
  volume or mesh (flat fan-shaped fishtail, yellow with a blue root; this is 1888, before mantles were common in a
  place like this). Brass tarnished brown, bright only at the tap.
- **Two gasoliers** at `spec.GASOLIERS`: a ceiling plate at the rose (z 4.2), a drop pipe with a ball joint, a
  central body, three scrolled arms (radius about 0.42), burners at z about 2.85 each with tap, gallery, globe and
  flame as above; verdigris and soot, the pipe not quite plumb, one globe a non-matching replacement.
- `LIGHTS`: one per bracket (about 60 to 100 W) and one per gasolier (about 200 to 300 W, or one per burner at a
  third of that), warm gaslight (1.0, 0.72, 0.4), placed just **below/in front of** the flame so the globe is not
  washed out, radius 0.05 to 0.25. Names must not start with `Fire`. These are the room's main light: after your
  first render, tune them so the room reads as warm pools with brown shadow between, not evenly lit.

**Interfaces you must honour**
- shell's wall face is the nominal plane (finishes within 0.03 of it); its tile dado, cap (to z 1.72), skirting and
  paper run up to your architraves. shell's holes are your clear opening + 0.06 all round. Outside the wall is open
  night; do not build a street.
- furnishings' bench runs along the west wall under the windows with its back top at z 0.94, and the piano (1.30
  high) stands 0.10 off the south wall between the two south windows, over-lapping their inner edges: keep
  everything of yours below z 1.0 within the hole, except the window board (z 0.96..1.02, at most 0.08 into the room).
- bar keeps the counter top clear for your snob screens within 0.12 of the line y = 1.5, x 3.4..5.1. The counter top
  is at z = 1.12.
- furnishings hangs prints and a clock at its `WALL_ITEMS` places; keep brackets and mirror frames inside the sizes
  above.
- The harness tests you without the shell, so walls are missing in your test renders: make a note of that when
  judging, and add no stand-in walls to your file.

**TEST_VIEWS** should include: the Hearth camera (it sees the west windows and the overmantel); one window from 2.5 m
and its lettered pane from 0.8 m; the door from inside at 1.2 m; a mirror and its frame corner within 0.6 m; a
bracket and a gasolier within 0.8 m; the snob screens from the room side at 0.9 m.

---

## Part 3: `bar` — counter, beer engines, back bar and casks

**File:** `pub2\bar.py`. Prefixes `PUB2_Bar_`, `MAT_p2_bar_`. Test: `... pub2/test_part.py -- bar`.

**Envelope:** the L-shaped counter (`spec.COUNTER`: west arm x 2.6..3.3, y -4.6..1.6; north arm y 0.9..1.6, x 2.6..6.0;
top at 1.12 with 0.08 overhang; foot rail 0.12 out on the public side); everything behind it (x 3.3..6.0, y -5.5..0.9)
up to the back bar cornice at 3.30; the back bar against the east wall (`spec.BACK_BAR`); the stillage in the
north-east corner (`spec.STILLAGE`); things standing on the counter top up to z about 2.0.

Three of the four set cameras are about your part. **Bar** looks square at the counter front and back bar from 3 m.
**BehindBar** stands behind the counter at (4.6, -3.6, 1.65), 0.8 m from the back bar and 1.3 m from the staff side
of the counter, looking over the pulls into the room: the staff side, the floor behind the bar and the counter top
are foreground. **Door** sees the whole L from across the room.

**Build:**
- **Counter carcase and front** (public side, west and north faces, and the south end): a mahogany front of framed
  **raised-and-fielded panels** between **pilasters** with carved consoles under the top, a deep moulded plinth and
  a frieze rail; real frame-and-panel construction (stiles, rails, panels in grooves, bolection mouldings mitred at
  the corners), a canted or rounded treatment at the outside corner (BX, BY). Varnish gone pale, grey and greasy in
  a band at knee and hip height where customers lean; the plinth kicked to bare wood, dented, a moulding length
  missing and one replaced in unmatched wood; old spilt-beer runs down the panels; a carved date or initials.
- **Counter top**: thick mahogany or zinc-covered boards with a rounded and moulded nosing, joints, a brass or
  pewter-lined **drip trough** let in beneath each engine, hundreds of overlapping ring stains, burns, knife nicks, a
  worn hollow where pots are slid across at each serving place, wet patches and a puddle of slops (roughness and a
  thin film). No hinged flap: staff go round the south end.
- **Brass foot rail** on the public side at z 0.18, 0.12 out: a real tube 45 mm with cast **brackets** every 0.9 m
  screwed to the plinth and floor, a mitred or swept corner at (BX, BY), end caps; polished bright along the top
  where boots rest, brown-green tarnish below and at the brackets, dents. Optionally a second brass elbow rail at
  the counter edge on short standards.
- **Beer engines**: two banks of three at `spec.BEER_ENGINES` on the west arm: each a mahogany-cased or brass
  box on the counter with three tall **pull handles** on the staff side (turned ebony or porcelain with brass
  ferrules, each at a slightly different rake, one pulled half down), brass quadrant slots, curved swan-neck spouts
  over the drip trough, a pot under one spout. Brass handled bright, verdigris at the joints, porcelain crazed and
  chipped. Handles top out about z 1.9.
- **On the counter**: twenty to thirty **pewter pots and thick glasses** (lathed with real wall thickness, handles
  on the pots, dents, each seeded; some with beer and a foam line, some dregs), a couple of earthenware water jugs,
  a brass match striker, a ceramic spirit urn or gin barrel with a tap, bar towels as draped cloth, a slop bowl, a
  bell, a cigar box, a few coins, a folded newspaper (`art/print/newspaper_*.png`). Keep the strip within 0.12 of
  y = 1.5 for x 3.4..5.1 on the north arm clear: frontage's snob screens stand there.
- **Staff side of the counter** (east face of the west arm, south face of the north arm): open carcase with real
  shelves and uprights: a lead-lined or zinc **sink** with a tap and a bucket, racks of pots and glasses upside
  down, the beer pipes dropping from the engines through the floor, a cash drawer, bottles, rags, a box of clay
  pipes, a cudgel on a hook. On the floor behind: slatted **duckboards**, wet, with a crate or two of bottles and a
  spare cask on end.
- **Back bar** (`spec.BACK_BAR`: x 5.40..6.0, y -4.65..0.75): a base of **cupboards** to z 1.0 with panelled doors
  (one ajar), drawers with brass pulls and a worn top; above, a **mirror** from 1.15 to 2.90 in bays between
  **turned and fluted columns** with carved capitals standing on the base; three **shelves** at 1.45, 1.95, 2.45 on
  shaped brackets, each with a little brass gallery rail; an entablature and **cornice** from 3.10 to 3.30 with
  dentils, a carved broken pediment or cresting over the centre bay, and **raised gilt lettering "FINE ALES & STOUT"**
  as real letters on the frieze. Mirror: bevelled plate, silvering foxed and blackened at the edges and behind the
  shelves, one bay cracked. **Bottles**: about 150 to 200 on the shelves, at least eight different lathed shapes
  (gin, port, hock, stoneware ginger beer, square case bottles, flasks) with real glass thickness, liquid levels
  that differ, corks and wax seals, paper labels (small images or plain tinted paper, some torn or missing), dust on
  the shoulders, not in ranks: gaps, a bottle lying down, two the wrong way round. Among them: rows of **glasses**
  and **rummers** upside down, three or four **spirit casks** or china spirit barrels on stands with brass taps and
  lettered bands (GIN, RUM, BRANDY, WHISKY), a **till**: a wooden cash drawer till with a bell or an early brass
  cash register (say which), a slate with chalked scores, a spill jar, a cheap clock or a stuffed bird in a case, a
  licensing notice pinned up (`art/print/police_10_licensing_notice.png`). You may add two small brass gas arms on
  the back-bar columns with flames and `LIGHTS` (40 W each at most) so the bottles sparkle.
- **Stillage** (`spec.STILLAGE`): a heavy timber rack against the north wall in the north-east corner carrying three
  **casks** on their sides, heads to the south: real coopered casks (separate staves with a bilge, chimes, heads of
  several boards, six iron hoops each with rivets and rust runs, a bung and shive, a brass or wooden tap with a drip
  bucket or drip tray under it, chalk marks and a branded brewer's name on the heads), wedged with scotches, wet
  floor beneath.
- Optional **wicket**: a low hinged gate across the staff gap at the south end (y -5.5..-4.6, about x 2.95).

**Interfaces you must honour**
- shell's floor is at z = 0 (board tops up to 5 mm lower: sink things 5 mm); its tiled east and north walls are
  behind your back bar and stillage (finishes within 0.03 of the wall planes, skirting 0.04, dado cap at 1.65..1.72
  0.05 proud): scribe to them or stand 0.05 clear. The cornice occupies the top 0.31 of the wall.
- furnishings keeps the floor clear west of the counter to x = 2.25 and north of the north arm to y = 1.95, apart
  from a spittoon at (2.25, -1.8). frontage has a gas bracket on the east wall at y = 3.6, z 2.30 and one on the
  north wall at x = 2.4; the cigars mirror hangs on the south wall centred x = 4.6, z 2.55; keep the stillage and
  anything tall clear of them (stillage top at most 1.45).
- A gasolier hangs at (1.2, -1.5), burners at z 2.85: no clash, but it is the light your brass and bottles will show
  in.

**TEST_VIEWS** should include: the Bar camera; the BehindBar camera; the Door camera; a beer engine within 0.7 m;
the counter front, plinth and foot rail within 0.8 m; a shelf of bottles within 0.6 m; the under-counter from the
staff side; a cask head and tap within 0.7 m; the back-bar cornice and lettering.

---

## Part 4: `furnishings` — furniture, pictures, table dressing and sawdust

**File:** `pub2\furnishings.py`. Prefixes `PUB2_Furnishings_`, `MAT_p2_furnishings_`. Test: `... pub2/test_part.py -- furnishings`.

**Envelope:** the public floor: x -6.0..2.25 for y < 1.95, and the whole width for y > 1.95 except the stillage
(x 3.1..5.7, y > 4.5); from the floor to about 2.0 m, plus your `WALL_ITEMS` on the walls. Keep `CAMERA_CLEAR`
(0.45 m) round each camera position in `spec.CAMERAS`, `COLUMN.keep_clear` round each column, and off the hearth
zone (x -4.9..-2.3, y > 4.2). **Chairs and tables are modelled here in code; no generated or downloaded props.**

**Build:**
- **Six round tables** at `spec.TABLES` (top at 0.74, radius 0.375): a white-grey **marble top** 25 mm thick with a
  moulded edge (stained, ring-marked, one with a chipped edge, one cracked and one replaced by a deal top), on a
  **cast-iron pedestal**: a real three-footed base with scrolled or lion-paw feet, a baluster column, a spider under
  the top with bolts; casting seams, chipped black or Brunswick-green paint, rust at the feet, one table packed
  level with a folded bill. At least two base patterns. Each rotated and seeded.
- **About fifteen chairs**, two or three to a table at about `CHAIR.ring` (0.74) from its centre, pushed back, turned
  aside, one tipped against a table, one lying on its side by the bench; plus one at the piano if you prefer it to a
  stool. Model at least **two patterns** of cheap Victorian pub chair: a **Windsor-type kitchen chair** (saddled elm
  seat with a real dished shape, four turned raked legs with H-stretcher, turned back spindles into a bent top
  rail) and a **bentwood or lath-back chair**; all turned parts lathed with real profiles, legs through-tenoned and
  wedged where they show, every chair seeded: leg rake, a loose stretcher, a missing spindle, a mended leg with a
  bound iron strap or string, a different-colour replacement. Dark varnish worn to bare pale wood on the seat front,
  the top rail and the stretchers where boots rest. Sink legs 5 mm.
- **Fixed bench along the west wall** (`spec.BENCH_W`: y -4.3..4.9, 0.45 deep, seat 0.45, back top 0.94 so it passes
  under the window boards): boarded seat on shaped standards every 1.2 m or so, a matchboarded or panelled back,
  moulded front edge; seat polished and dished by sitting, a split board, carved initials, a brass spittoon trough
  or foot bar below is welcome.
- **Settle** (`spec.SETTLE`, north wall): high panelled back 1.55, winged ends with shaped arms, boxed seat, a
  hinged lid; arms worn pale, the back greasy at head height.
- **Upright piano** (`spec.PIANO`, back to the south wall, 0.10 clear of it, keyboard to the north) and stool:
  panelled case with a fretwork or silk-backed front panel, turned or console legs, a hinged fall open showing
  **individual keys** (52 white, 36 black, a few stuck down, ivories yellowed, two missing their tops), two brass
  **candle sconces** on the front with guttered candles (unlit, or lit with a small `LIGHTS` entry of 8 W or less),
  pedals worn to brass, sheet music on the desk (`art/victorian/print_ballad_sheet.png`), pots and glass rings on
  the lid, veneer lifting at a corner, a cigarette burn row along the key slip.
- **Coat stand** at `spec.COAT_STAND`: a turned or bentwood stand with hooks and a drip tray, two or three **wet
  overcoats and a shawl as real cloth** (cloth simulation or modelled folds with thickness, not sheets), a bowler
  and a cloth cap, an umbrella dripping in the tray. It stands 1.1 m from the Door camera.
- **Three spittoons** at `spec.SPITTOONS`: lathed brass or enamelled iron with a real funnel top, dented, sawdust
  inside and around.
- **Wall clock** (`WALL_ITEMS["wall_clock"]`): a drop-dial clock with a turned and moulded case, a glazed bezel of
  real glass, a dial from `art/victorian/clock_face_blank.png` or `clock_face.png` with **modelled hands** set to about
  twenty to one (it is after closing-time talk; a Ripper night), a pendulum behind a little glazed door.
- **Framed prints** at their `WALL_ITEMS` places (racehorse, prize fighter, sailing ship, bridge): each a real
  moulded frame (black with a gilt slip, or maple), a mount, the print behind **glass** with a reflection, fly
  spots, hung on cord from the picture rail (3.30) or on a nail, each a little crooked. Pasted or pinned **bills**:
  the playbill on the south pier by the door, and a few more where the wall is free (for example
  `art/print/bill_03_boxing_blue_anchor.png`, `police_02_murder_100_reward.png`, `police_05_caution_to_women.png`,
  `police_07_vigilance_committee_reward.png` near the door; pin nothing to the columns, they are shell's): paper with curled corners and thickness, torn edges, one pasted over another. Say in your report where
  each extra one is.
- **On the tables, bench, settle and window boards**: pewter pots (quart and pint, dented, lathed with handles),
  thick-footed glasses with dregs and foam lines, a gin measure, **clay pipes** (one broken), a tobacco pouch, match
  boxes and spent matches, **dominoes** mid-game on one table (real tiles with pips), a cribbage board, playing
  cards, a folded newspaper (`art/print/newspaper_*.png`), a candle end in a bottle, a plate with a crust and a
  pickled-egg shell, a woman's glove, a few coins, spilt beer as a wet patch. Every table different; one empty and
  just wiped.
- **Sawdust and floor litter** over the whole public floor (not behind the bar): sawdust as instanced real
  particles/curls or a thin displaced layer with soft edges, **uneven**: trodden bare along the paths from the door
  to the bar and the fire, kicked into drifts against the skirting, bench standards, table feet and the bar's foot
  rail, thick, dark and wet inside the door and round the spittoons, with boot prints and drag marks; plus spent
  matches, pipe dottle, a dropped farthing, oyster or whelk shells, a crumpled bill, a trodden cigar end. Keep the
  render-time instance count sane (the harness prints it) and never join or apply the instancing carrier.

**Interfaces you must honour**
- shell's board tops lie between z = -0.005 and 0: sink feet 5 mm, lay sawdust from z = 0. shell's walls: finishes
  within 0.03 of the nominal planes, skirting to 0.25 high and 0.04 proud, dado cap at 1.65..1.72 standing 0.05
  proud, picture rail at 3.30. shell owns the hearth zone (fender, irons, scuttle) and the two columns.
- frontage's window boards project up to 0.08 into the room at z 0.96..1.02 on the west and south walls, and its
  architraves reach 0.15 beyond each clear opening (`WIN_W`, `WIN_S`, `DOOR`): the bench back stops at 0.94 and the
  piano stands 0.10 off the wall. frontage's mirrors and brackets are at `WALL_ITEMS` / `BRACKETS`; the street door
  swings in the corner x -5.5..-4.3: keep the floor clear for 1.0 m inside it (sawdust and litter excepted).
- bar's foot rail runs along x = 2.48 and y = 1.72; keep furniture west of x = 2.25 and north of y = 1.95 there.
  No bar stools (customers stood at an East End public bar; the old set had none).
- The gas brackets and gasoliers are frontage's; your only optional lights are the piano candles.
- The harness tests you without the shell: there are no walls behind your wall items in test renders. Add no
  stand-in walls to your file.

**TEST_VIEWS** should include: the Door camera; the Hearth camera; a table and its chairs from 1.5 m; a chair seat
and back within 0.7 m; a table top's dressing within 0.5 m; the piano keyboard within 0.8 m; the coat stand; the
bench end; a framed print within 0.5 m; the sawdust at a table foot from 0.3 m above the floor.
