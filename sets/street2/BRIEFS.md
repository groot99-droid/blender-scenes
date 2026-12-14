# street2 builder briefs

`whitechapel2.build_street()` already builds the ground, houses, shops, lamps, arch, court, railings, bills (see `OWNS` in spec.py).
Four parts remain, one builder each, in any order. Each builder reads `setkit/README.md`, `street2/spec.py`, RULES and its own brief.

---
## RULES (all four)
- Write ONE file, `sets/street2/<part>.py`, with `build(col, spec)` (deterministic; never resets or saves the scene, never touches render
  settings), `TEST_VIEWS` (one wide, one medium, one close-up within 1 m per main thing), `TEST_ZONES`, and `LIGHTS` if something burns.
- Object names start `WC2_<Part>_`, your own materials `MAT_wc2_<part>_*`; the `MAT_st_*`, `MAT_vic_*`, `MAT_sk_*`, `MAT_h2_*` library ones are fine.
- Use `street.Geo` (box, lathe, tube, extrude, grid) with the street's materials first: they take the same soot, wet and light.
- Film quality at 1 m: real thickness, rounded worn edges, dents, mud up to 0.3 m, wet upper surfaces. Cloth is thick, hemmed and sagging, never a
  flat sheet. Printed pictures only on a shaped thing. No two repeats alike: seed, turn, scale and stain each.
- Everything STANDS on the ground: z from `spec.height(x, y)` on the setts (array in, array out), `spec.PAVE` on the pavements (0.025 lower at the
  kerb). Wheels touch on both sides of the camber. Nothing hangs without a visible support.
- Keep clear: 0.6 m round every `spec.LAMPS` post, a walking line down every pavement, doors, the arch (x 33.2 .. 34.4), and 1.5 m in front of every spec camera.
- Repeats share one mesh (linked objects). No people, animals, bodies or blood.
- Test on the rented box only, from the sets folder: `python box/boxtest.py street2 <part> 1280 720 64` (stills land in `street2/tests/`), then
  again with `preset=night`; `views=0,2` repeats some. Look at every still and fix what is wrong. Never run Blender on this PC; never rent, stop or
  extend the box; never touch processes you did not start.
- Done: PART STATS shows no badly named objects or materials and the triangle limit holds; both presets look like a film set. Report in under 12 lines.

---
## Brief 1: `market` (limit 350k triangles, `TEST_ZONES = ("ground", "near")`)
The tail end of a Saturday night street market in Commercial Street, at `spec.MARKET` (z from `spec.height`).
- Three stalls in the west gutter, each 2.2 x 1.1 m on trestles or a coster's frame, each different: (1) greengrocer: wicker sieves and crates of
  cabbages, onions, potatoes, apples on a raked board with a sacking skirt; (2) old clothes and boots: coats on a rail with real folds, a heap of
  boots, hats on pegs; (3) whelks and hot eels: a scrubbed board, saucers, vinegar bottles, a copper with a chimney and a small charcoal fire.
- Awnings: patched canvas on bent poles with ropes to iron weights, sagging with rain between the poles, a scalloped or torn front edge.
- Light: one naphtha flare lamp a stall (tin reservoir, pipe, a ragged open flame 0.12 m high) or a paper-shaded candle lantern; 60 to 120 W
  each in LIGHTS, names starting `Lamp_Market`. They should throw colour on the goods and on the wet setts.
- Two coster barrows (two spoked wheels 0.9 m, shafts, iron tyres, springs, name painted on the side): one laden, one tipped up on its shafts.
- Trodden leaves, straw and paper on the setts within 2 m of each stall.

---
## Brief 2: `vehicles` (limit 400k triangles, `TEST_ZONES = ("ground", "near")`)
Two vehicles standing unharnessed at `spec.VEHICLES` (x, y, yaw of the way they face).
- A hansom cab, true to type: two wheels of 1.4 m with 14 turned spokes, dished, iron tyres; a curved black varnished body hung low between them on
  side and cross springs; double apron doors, folding glass front, curved roof; the driver's high seat BEHIND with its step-irons and rein rail on
  the roof; two brass side lamps (one lit, 25 W, name `Lamp_Cab`); buttoned leather seat inside; a cab number plate; shafts resting on a prop stick.
- A coster's or carrier's two-wheeled cart, shafts down on the setts: planked bed with raves and tailboard, worn blue and red paint with a plain
  owner's name, chains and hooks, half a load (sacks, a tarpaulin roped over, two baskets).
- Mud thrown up the wheels and body sides, wet varnish with street lights in it, scratches at hand height, wheels chocked with a stone.
- Both must pass a camera at 1 m: hubs with linch pins, bolts, leaf springs in separate leaves, real leather straps with buckles.

---
## Brief 3: `dressing` (limit 550k triangles, `TEST_ZONES = ("ground", "near", "court")`)
Everything that makes the houses lived in. Work from the spec cameras inwards: every camera in `spec.CAMERAS` should gain two or three things.
- Barrels (coopered staves, iron hoops, bungs; upright, on their side on a stillage by the Britannia in Dorset Street), crates with rope handles and
  stencilled ends, sacks that slump, a broken chair, a mangle, buckets, a dustbin or ash heap, coal sacks, a handcart wheel, a ladder on two hooks.
- Miller's Court: the parish pump with its stone trough against the end wall, the dustbin, a water butt under a pipe, a scrubbed doorstep with a basin.
- Washing lines on pulleys: two across the court, one high over Dorset Street at x = 27 (z above 5 m), iron eyes in the walls, wet heavy
  sheets, shirts, stockings with real folds (simulate and apply, or sculpt several scales of fold).
- At the shops: boot strings, hams, pans and brooms hung from rails under the fascias, chalked boards, a barber's pole, three pawnbroker's balls on
  an iron bracket at the Abendana shop (Commercial Street, y 98.3 .. 104.3, height 4.2 m), a projecting lantern sign for the Britannia at the corner.
- Walls: more bills in torn overlapping layers (`street.bills`) beside the arch and on the shutters, chalk marks, an iron boot scraper at four doors,
  coal plates set in the pavement, a drain grating in each gutter near the lamps.
- Ground: wet straw, cabbage leaves, paper, cinders and rag in the gutters and corners, thick there and thin in the open.

---
## Brief 4: `church` (limit 500k triangles, `TEST_ZONES = ("ground", "near", "far", "church")`)
Christ Church, Spitalfields (Hawksmoor), replacing `whitechapel2.church()`, which is left out as soon as your file exists. `spec.CHURCH`: portico front
at x = 77, centre y = 84, facing WEST. Read that function for the proportions and beat it. The railings are not yours.
- West front, full detail to 14 m: broad flight of worn steps, four giant Tuscan columns on high pedestals, each side pair under a straight
  entablature with triglyphs, the great semicircular barrel arch rising through the middle bay, coffered soffit; behind, the tall doors with their round window.
- Tower: the wide front with its concave-sided buttresses seen edge on, round-headed recesses, belfry arches with louvres, cornices, then the broached
  octagonal spire with ribs and lucarne openings to 65 m. The clock below the belfry is lit from behind: two dials, 15 W each, `Lamp_Clock_*`.
- Nave sides to x = 110: ashlar, a row of round-headed windows over small round ones, a plain parapet; simpler as it recedes.
- Portland stone as London leaves it: white where the rain runs, black in every sheltered hollow, streaked under each ledge. Put it in the soot value.
- Skyline: 25 to 40 cheap silhouettes 60 to 160 m off beyond the built houses (roofs with stacks and pots, a brewery chimney, a gasholder frame, a
  second steeple) under 80k triangles in all. Anything beyond the fog box (x -14 .. 116, y 24 .. 136) must be almost sky-coloured, or leave it out.
- Views that must hold: spec `DorsetEast`, `Commercial`, `Aerial`, and a low view from the steps looking up.
