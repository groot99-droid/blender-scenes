# Punch list (faults seen in full-size stills; remove a line only after looking at the fixed render)

Approved parts: lab2 arcs and bloom (setkit/glow.py), lab2 books, jars, lids, heart and labels (shelf distance), leman2 desk, leman2 doors, bench, capes, helmets, belt, scratched names, millers2 bed and washstand,
cellar2 slab, lettering and chips, pub2 bottles, labels, jars, dominoes, street2 skyline (Big Ben, London, smog sky), street2 church and cart, castle_exterior2 (land, castle, sky), whitechapel2 street shell.

## whitechapel2 / street2
- dressing: good = barrels, wheel, boots, brooms, pans, bills, pump, lantern, three balls. Redo in ONE pass when setkit/cloth.py is in:
  - washing: sheets look like corrugated iron, shirts like cut paper with ragged edges, stockings like drainpipes; line in the court hangs in front of the camera
  - ash heap is a smooth volcano with a hole in its top; hams look like punch bags; mangle is boxy; litter is loose black triangles
  - chalk tallies are raised sticks, not chalk; crate and chair too clean; gutter litter too sparse; check last gaps (stillage, arch crate, scraper)
  - never rendered at dusk or 1080p
- market: good = fruit and potato board, copper boiler, table with crockery, barrows, stall frames. Same cloth pass:
  - coats are flat card with buttons; awnings stiff with a saw-tooth edge; sacking skirt and tea towel stiff; boots are clay lumps
  - cabbages are smooth green balls; whelks read as folded dumplings; barrow names are crude scrawl; paper lantern blown out white
  - never rendered at dusk or 1080p; at the triangle limit (350k): raise it to 500k
- seen in full render r1 (night and dusk, 12 views each, catalogue/whitechapel2_*_r1):
  - coal sacks with tied tops read as two seated men in caps (CourtIn, Doorway, DorsetEast): reshape and move them
  - Doorway view nearly black at both times; CourtIn blocked by washing right in front of the lens
- vehicles: cart and hansom approved; small: mud patches have hard camouflage-like edges up close, cab's back very dark at night
- church (approved): spire too short and small for its tower (make it about 1.6 times as tall, steeper); round windows are visibly 10-sided;
  two of three nave windows lack their glazing bars (church_dusk_11)
- skyline (approved): Westminster stands twice (west and south) so that two fixed cameras see it; a pan across the crossing would show both: hide
  WC2_Skyline_South_* or _West_* for such a shot; moon is a plain grey disc at night
- fanlights over doors are flat white; lit upstairs rooms plain
- shop windows: jars and loaves are plain coloured shapes up close; hanging coloured drops in the windows are unexplained

## castle_exterior2
- r1 (storm, moon, dawn, 11 views each) looked at and good. For the final: no camera shows the open grave, lychgate or lettered stones: add
  two or three (exterior2/tests/graveyard_best has good positions); graves in the Graveyard view are dark in the storm
- towertop (approved). At assembly: drop EXT2_Room_keep_Lab_Deck (it closes the hatch; the part hides it), check the sky below the horizon for
  vertical streaks when land is in the scene, and the hoist's size in Hero
- gatecourt (approved for wide and medium shots): stocks are bare planks with pale blobs in the arm holes and stand on a clean slab right in
  front of the Courtyard camera (turn, age, or move them); gate gargoyles are squeezed between the wall corbels and hardly seen: lift them onto
  the parapet edge; gibbet arms hang outside the cage; well kerb too clean
- torchlit road mud reads as orange sand (Road, Approach); ivy leaves are folded stars (Wall); dawn Courtyard nearly black
- lit windows are flat glowing panels: no close shots until a room is visible behind them; puddles on the causeway barely show

## sector4
- refined and looked at (sector4_refined.blend): good. Open: owner on INT-04 brightness (Light_Int04_Fill); robe folds soft; ops room and
  checkpoint dark; floor stencil overlap; director.py shots untested on the new file

## castle_cellar2
- r5 (21 views) looked at: crypt, skull, bones, slab, tunnel good. Changed after it, check in r6: ice no longer glows, coffin lit (was black), charts'
  figures redrawn as engravings. Racks, Sink, VaultUp, WestDoor views very dark

## castle_lab2
- west roof hatch leaf overlaps the hoist frame (x 1.75); a rail post goes through a stair tread (StairIron I43)
- jar hand: skin crumbly and wrist boxy in close-up (fine on the shelf); a Meshy hand would fix it (30 credits, ask first); basin rag looks like red plastic
- r2 (14 views) looked at and good. For the final: skeleton has no visible support; DoorIn, GalleryAlong and DomeUp dark; the view's
  foreground insulators are very clean; only needs the hatch overlap and the basin rag

## leman_street2
- r2 (18 views) looked at and good: stray trim fixed, stove moved, new views Pegs, Bench, CellBed, ChargeBook. For the final: cell light raised
  (CellBed was nearly black, check), floor too clean (mud from the street door, papers, spittoon), Pegs a little dark
- lens glow: add to setkit/assemble.py run() as an option for all rooms built through it
- desk: pale plinth does not match the dark oak; corridor brick smooth and plastic-looking up close

## millers_court2
- bed corner too dark: add a faint warm fill near (0.3, -0.2, 1.1), 15 to 20 W

## great hall / ten bells
- r7 TableClose now shows the fire-lit middle board: good. Changed after it: fruit less shiny. Small black holes on the pig's haunch; pie crust glossy
- after food and bottle fixes: re-render the changed cameras, then 4K finals; add glow.bloom subtly

- pub: cap on the coat stand is a flat disc up close
- pub: stoneware jars' glaze edge is a soft blur (wants drips); under-counter views too dark

## every set before it is called done
- support check (box/support_check.py), repeated Qwen findings, bloom, full-size look at every close camera

## When the box is back (written 2026-12-13, owner approved 3 h / $4.98 on instance 65533448)
1. Fetch first: `out/fly_*` (six clips, 144 frames each), `out4k/*`, `setkit/cloth_cache`, `walk2/lemc`, `walk2/labc`.
2. Every Blender gets `-t 3` to `-t 5` (quota 20 cores) and `cycles.denoising_use_gpu`.
3. Great hall: stills after the food and log fixes. Cellar: r6 with the new charts, coffin light and dark ice.
4. Miller's Court: solve cloth, check `millers2_rag_end` and the greyer newspaper, warm fill at (0.3,-0.2,1.1) 15-20 W, full render.
5. Whitechapel: NEW, never run in Blender: `street2/dressing.py sec_washing` and `street2/market.py stall_coats` (both on setkit.cloth).
   Fill the cache with several processes, `WC2_SOLVE=0/5` to `4/5`, then build normally. Look at dressing views 10 and 11 and the clothes stall.
6. Walks: police station (3 atlases left), laboratory, Ten Bells; commands in the walk helper's report (`box/walk2_run.sh`).
7. Download everything, stop the box, confirm with `instances`.
Castle: the far mountains look like smooth clay from the air (fly-through, first 2 s).

## State after the box of 2026-12-13 (afternoon)
Done: all nine sets rendered at 1080p and 4K (139 stills in `renders_box/stills_4k`), ten fly-throughs in `flythroughs/`, eight walk versions in `sets/walk_new/` (all but the castle exterior), linked on the site.
Awaiting the owner: accept Whitechapel and Miller's Court (then: repo and release, Blender files are in `blender/release/`).
Left, small:
- Walk, church: the porch is black; some black joints in the setts. Walk, cellar: leaning slab and part of the bones black, hanging lamp lost half its shade, a 0.3 m step by the tombs. Walk, Sector 4: soft rust and floor grime in INT-04 left out.
- Castle exterior walk: 11,270 pines are 1.16 billion faces. Bake far forest and mountains to one backdrop, keep castle and crag solid.
- Castle: far mountains look like smooth clay from the air. Whitechapel: the ham and tripe shop has shoe boxes on its shelves.
- 4K stills are missing for some cameras (Whitechapel night 8 of 12, cellar 15 of 21, Ten Bells 24 of 34, Miller's 8 of 10, Sector 4 26 of 53, station 15 of 18).
Method notes: `box/bake_walk2.py` options added: whole, cutout (real holes instead of alpha), bounds, thicken (cloth), loose (bigger cage), procs. One bake per card; never put 4K renders on the same card.

## Model library on the site (2026-12-13, evening)
- `site/models.html` shows 10 characters and 64 props; chain: `site/tools/export_characters.py` (isolated Blender profile) -> `pack_models.mjs` -> `make_models.py`, thumbnails with `shoot_models.html` + `recv_thumbs.py`.
- Rig fault: the creature's fingers curl backwards in `assets/creature_rigged.blend` (curl axis flipped). The preview keeps its hands open; fix the rig, then drop the exception in `export_characters.py` and add it back to FINGERS in `make_models.py`.
- The glTF exporter does not sample fingers driven through hidden curl bones: `bake_fingers` writes them into the clips.
- Left out: pine_tree (no texture) and the first versions of feast, candelabra, armour and throne.
