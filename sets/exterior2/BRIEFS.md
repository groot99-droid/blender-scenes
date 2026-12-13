# exterior2 builder briefs

The land, castle, plants, trees, sky, mist and seven wall torches are already built by `castle_exterior2.build_room()`.
Three parts remain, one builder per brief, one file each: `sets/exterior2/<part>.py`.

## Rules for all three
- **Read only:** `sets/setkit/README.md`, `sets/exterior2/spec.py`, this section and your brief.
- The file has `build(col, spec)`, `TEST_VIEWS` (at least a wide, a medium and a close-up within 1 m), optional `LIGHTS`
  (from torches, lanterns), and `TEST_ZONES` (the zones of the castle built round your part; fewer = faster). Deterministic;
  never reset or save the scene or touch render settings.
- Object names start `EXT2_<Part>_` (`EXT2_Graveyard_`, `EXT2_Gatecourt_`, `EXT2_Towertop_`); own materials `MAT_ext2_<part>_*`.
  Stone: build with `stone.*` then pass the objects to `castle.dress(..)`, or `castle.prisms(..)`, so it matches the castle and
  gets wet with it. Give your own outdoor materials a wet value too: `landscape.wet_node`, `landscape.wet_finish`.
- Within 1 m everything is real geometry; every repeat is seeded differently; nothing clean, upright or symmetrical.
- Anything repeated over 20 times is instanced (`landscape.scatter_at`). At most 0.6 million real triangles per part (the castle itself uses 13.1 of the 15 million allowed).
- **Ground height:** `from castle_exterior2 import ground_z`; `ground_z(x, y)` gives the finished ground under any point (arrays welcome,
  needs the "land" zone). Sink things 5 to 20 cm into it.
- **Test on the rented box only, never Blender on this PC**, from the sets folder:
  `python box/boxtest.py exterior2 <part> 1280 720 48` (add `views=0,2` for some views, `fill` for extra neutral light to judge shapes,
  `preset=moon` for another light). Stills come back to `exterior2/tests/`. Look at each with the Read tool; four rounds is normal.
- **Report:** what you built, the PART STATS line, the views judged, what is still weak.

---
## Brief 1: `graveyard`
**Scope.** The castle's burial ground on the rock shelf below the south-west tower (`spec.GRAVES`, ground about z = -7.5 to -9.5).
- About 45 graves in broken rows inside `GRAVES["area"]`, long axis roughly east-west: at least 8 headstone shapes (round, shouldered,
  gothic-pointed, slab, ledger lying flat, small wheel cross, tall Latin cross, broken stump), 0.5 to 1.9 m tall, 8 to 20 cm thick, each
  leaning its own way up to 18 degrees, some fallen or snapped with the piece beside it; carved borders, worn skulls, hourglasses and
  lines of lettering as real cut relief (6 to 12 mm) on the dozen nearest the camera; lichen, moss, sunk grave mounds.
- Two table tombs (one with its lid slid aside), one obelisk or draped urn, one small iron-railed plot with a gate hanging off.
- The open grave at `open_grave`: a hole 2.1 x 0.8 m and 1.3 m deep (build an earth-sided pit and heaped spoil that covers the ground round it;
  the ground is not cut, so raise a spoil collar 0.5 m high and set the pit inside it), spade, lantern (lit), planks, coffin end showing.
- The lychgate at `lychgate` on the path: four oak posts on stone plinths, braced, a small sagging slate roof (`castle.pitched_roof`), one gate leaf
  ajar, coffin stone below. A low broken rubble wall or leaning iron railings along the north-east edge of the area.
- Six to eight crows: three on stones, one on the lychgate, the rest on the ground or taking off (feather layers, beak, legs; 45 cm long).
**Keep clear:** the path (`GRAVES["path"]`, 1.3 m wide); 2.5 m round the Graveyard camera; the two bare trees at (-62, -19.5) and (-40.5, -33.5).
**Test zones:** `("land", "plants", "walls")`. Views: the Graveyard camera, a medium over the open grave, the lychgate, a face-on headstone at 0.9 m.

---
## Brief 2: `gatecourt`
**Scope.** Dressing for the gatehouse and the courtyard (ground z = 0, muddy cobbles).
- Gatehouse front (wall face x = -34.8, gate centre y = 1): a carved stone panel about 1.1 x 1.4 m over the gate between z 4.75 and 5.9 (a heraldic
  beast and chevrons in 4 cm relief, weather-worn, a corner gone); two chain slots with iron hoods at z = 5.6; two gargoyles 1.1 m long
  jutting west from the parapet at z = 9, y = -1 and 3 (winged, open-mouthed, modelled in the round, rain-streaked); a rusted gibbet cage with
  bones hanging from an iron arm on the south drum (centre (-33, -4), radius 3.3) facing the road at z = 5.5.
- Four more gargoyles as hall waterspouts on the north wall (face y = -6, z = 8.3, at x = -7.3, 2 is the chimney so skip it, 6.7, 11.3).
- The well at `WELL`: coursed round kerb 1.9 m across and 0.85 m high, worn rope grooves, oak frame, windlass with crank, rope, iron-bound bucket,
  a small slate roof, a puddle ring.
- A two-wheeled hay cart tipped on its shafts near (-3, 11), 3.4 m long: spoked wheels with iron tyres, boarded bed, straw; about ten barrels and
  firkins, crates and sacks against the range wall (y = 15.5) between x = -6 and 5 (leave its doors at x = -8.4 and -2 clear).
- Stocks on a low stone step near (-18, 9.5); a chopping block with axe and a stacked log pile by the keep wall (x = 13.5, y 12 to 15.5); a grindstone;
  a saddle-bar and buckets by the stable arch; two iron cressets on posts (lit: `metal.flame_at`, `fire.flame`; add `LIGHTS`) near (-20, -2) and (6, 4).
- Two shallow stone steps at the keep door (x = 13.5, y = 8) and wheel-guard stones at both ends of the gate passage (|y - 1| = 1.5).
**Keep clear:** a 3.5 m wide way from the gate (-28, 1) to the keep door (13.5, 8); 3 m round the Courtyard camera; the drawbridge and the passage.
**Test zones:** `("land", "gate", "hall", "keep", "court")`. Views: the Courtyard and Approach cameras, the well, the cart, a gargoyle close-up, the panel.

---
## Brief 3: `towertop`
**Scope.** The top of the laboratory tower, the crown of the hero silhouette. Centre `LAB["centre"]` = (22, 8), outer radius 7.1, parapet walk z = 43.5
(`HATCH["deck"]`), merlon tops about z = 45.7. When this part exists the plain stand-ins (deck, frame, mast) are left out.
- The deck: lead sheets with standing seams on boards falling to the parapet, patched and torn, from radius 2.4 out to 7.0 at z = 43.5; puddles.
- The hatch: a round stone curb (radius 2.3 to 2.75, z 42.4 to 44.0) with a square iron-bound oak frame 3.2 m across on it, two oak leaves (each
  3.2 x 1.6 m, strap hinges, ring bolts) thrown open and leaning back on props, and a blue-white glow coming up from below (`LIGHTS`, name `Lab_..`).
- The hoist frame over it, bold enough to read from 150 m: two raking A-frames of 0.32 m oak 7 m tall, tied and braced with iron straps, a head beam
  6.4 m long with two sheaves, four chains (`metal.chain`, link 0.12) running down into the hatch and back to a windlass with ratchet and crank handles on
  the west side; one leg spliced with rope; a small tarred canvas hood torn to rags on the beam.
- The lightning mast at (26.6, 10.2): riveted iron lattice 0.7 m square at the foot, tapering, to z = 53, then a pole to `MAST_TOP` = 61 with a three-spike
  finial, two cross-arms carrying stacked porcelain insulators, a copper ball; three wire stays to ring bolts in the parapet; heavy cloth-wrapped cables
  sagging from the insulators to the hoist beam and down into the hatch; a smaller bent secondary rod and a copper weather vane on the north-west side.
- A storm lantern (lit) on the windlass post, a coil of rope, a toolbox, two broken merlons patched with timber.
**Keep clear:** the stair turret's cone, which passes the parapet at (13.5, 4.9), radius 2.6; the hatch opening itself (nothing solid across it but chains).
**Test zones:** `("keep",)`. Views: the Hero camera at lens 110 (aimed at (22, 8, 50)), a three-quarter view from (2, -22, 53) lens 45, one standing on the deck at
(17.5, 10.5, 45.1), close-ups of an insulator and a hinge.
