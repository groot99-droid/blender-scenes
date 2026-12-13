# setkit: shared film-set generators

`from setkit import core, mats, stone, floor, scatter, timber, metal, glass, fire, victorian as vic` (the sets folder is on `sys.path` in every harness and assembler).
Rules that hold for every function: metres, z up. `col` is the collection the objects go into. `name` is the full object name (start it with your own prefix, e.g. `LAB2_Table_Rail`); several objects get `name` plus a suffix. Every call RETURNS THE LIST OF OBJECTS it made; functions with a flame return `(objects, lights)` where `lights` is in the part `LIGHTS` format `(name, (x, y, z), watts, (r, g, b), radius)`: append it to your `LIGHTS` (nothing here creates a lamp). `seed` changes the random detail: give every repeat its own seed. Geometry is real (rounded arrises, chips, chamfers, shakes, links); materials are shared (`MAT_sk_*`, `MAT_h2_*`) and may be used on your own meshes. Builds are deterministic and never touch the scene or render settings. A "wall face" point means a point on the stone face; `facing`/`normal` is a horizontal unit vector out of the wall into the room.

## stone (one material, `mats.aged_stone()`; `stain=` takes a function from `stone.stains`)
A wall is laid on a surface: (u along, z up, d out of the face). Surfaces have `.frame_at(u, z)` -> (point, along, normal) and `.length`.
`plane(origin, along, normal)` - a flat wall face from a floor point; u runs along `along`.
`cylinder(centre, radius)` - inside face of a round tower; u = arc length anticlockwise from +x, `.u_at(degrees)`.
`barrel(origin, axis, half, spring, rise)` - underside of a barrel vault along `axis`; z runs across it 0..`.length`.
`revolved(centre, profile, r_ref=None)` - dome or cone: profile [(radius, height)..] bottom up; u runs 0..`.around`.
    cyl = stone.cylinder((0, 0), 6.2); p, along, n = cyl.frame_at(cyl.u_at(180))
    dome = stone.revolved((0, 0), [(6.2, 10.7), (5.0, 11.8), (2.3, 12.4)]); stone.wall(col, "X_Dome", dome, 0, dome.around, 0, dome.length)
`opening(c, half_w, sill, spring, apex, ring=0.31, surround=False)` - an arched hole for `wall` (apex - spring >= half_w); surround=True leaves the ring clear for `arch`/`door_surround`.
`vault_shape(half, spring, rise)` - dict(left, right, top) for an end wall under a barrel vault.
`stains(soot=0.1, soot_high=(2.2, 9.0, 0.45), flames=(), grime=0.4, damp=0.6, damp_floor=1.1, streaks=0.5, seed=0)` - stain function: soot plumes above `flames` [(x, y, z)], damp from the floor, seepage, grime.
    st = stone.stains(flames=[metal.flame_at(torch_loc, facing)], damp=1.0)
    win = stone.opening(3.0, 1.0, 1.35, 3.4, 4.65)                     # a rough hole 0.25 larger than the window that goes in it
`wall(col, name, surf, u0, u1, z0, z1, openings=(), seed=1, stain=None, course=0.35, bands=(), left=None, right=None, top=None, piece=5.0, core_thick=1.0, rings=True)` - individual coursed stones with recessed mortar; relieving arch round each opening; `<name>_0..` and `<name>_Core`.
    stone.wall(col, "X_North", stone.plane((-6, 4, 0), (1, 0, 0), (0, -1, 0)), 0, 12, 0, 5, [win], seed=1, stain=st)
    stone.wall(col, "X_End", stone.plane((10, 0, 0), (0, 1, 0), (-1, 0, 0)), -2.5, 2.5, 0, 3.6, seed=2, stain=st, **stone.vault_shape(2.5, 2.0, 1.6))
`vault(col, name, origin, axis, length, half, spring, rise, seed=1, stain=None, course=0.42, piece=6.0)` - a barrel vault of individual stones (side walls up to `spring` are separate `wall` calls).
    stone.vault(col, "X_Vault", (6, 0, 0), (1, 0, 0), 4.0, 2.5, 2.0, 1.6, seed=3, stain=st)
    stone.wall(col, "X_SideN", stone.plane((6, 2.5, 0), (1, 0, 0), (0, -1, 0)), 0, 4.0, 0, 2.0, seed=4, stain=st)
`arch(col, name, origin, along, half_w, spring, rise, depth, ring=0.3, kind="pointed", jambs=True, base=0.0, inside=False, seed=1, stain=None, stone_len=0.3, proud=0.012)` - voussoirs right through a wall `depth` thick plus jamb stones; origin = floor point under the crown mid-thickness; kind "pointed" (rise > half_w) or "round"; inside=True = a rib hanging under a vault of that shape.
    stone.arch(col, "X_Door", (13, 0, 0), (0, 1, 0), 1.1, 2.1, 1.4, 0.5, seed=5, stain=st)          # with opening(0, 1.1, 0, 2.1, 3.5, 0.3, surround=True) in each face
    stone.arch(col, "X_Rib", (4.3, 0, 0), (0, 1, 0), 5.0, 2.6, 2.4, 0.34, ring=0.24, kind="round", inside=True, seed=6, stain=st)
`door_surround(col, name, origin, along, normal, half_w, spring, apex, seed=1, stain=None)` - moulded jambs and arch of a pointed doorway, 0.30 wide, with a rebate for `timber.plank_door`.
    stone.door_surround(col, "X_Surround", (2.5, 4, 0), (1, 0, 0), (0, -1, 0), 0.7, 1.9, 2.8, stain=st)
    timber.plank_door(col, "X_Door", (2.5, 4, 0), (1, 0, 0), (0, -1, 0), 0.7, 1.9, 2.8, stain=st)
`blocks(col, name, boxes, origin=(0, 0, 0), x_dir=(1, 0, 0), seed=1, stain=None, r=0.012, chip=1.0)` - one dressed stone per box (x0, x1, y0, y1, z0, z1) in the frame at origin (slabs, lintels, kerbs, troughs, lids).
    stone.blocks(col, "X_Slab", [(-1.35, 1.35, -0.62, 0.62, 0.78, 0.92)], origin=(19.5, 0, 0), seed=7, r=0.02)
    stone.blocks(col, "X_Kerb", [(0, 1.2, 0, 0.15, 0, 0.14), (0, 0.15, 0.15, 1.0, 0, 0.14)], origin=(3.6, 1.0, 0), x_dir=(0, 1, 0), stain=st)
`ashlar(col, name, box, origin=(0, 0, 0), x_dir=(1, 0, 0), course=0.3, length=0.75, seed=1, stain=None, cap=0.0)` - a solid mass of coursed blocks (pier, plinth, tomb chest, bench, furnace cheek); cap = an oversailing top slab.
    stone.ashlar(col, "X_Chest", (-1.15, 1.15, -0.45, 0.45, 0.0, 0.8), origin=(39, 1.4, 0), seed=8, stain=st, cap=0.12)
    stone.ashlar(col, "X_Pier", (0, 0.6, 0, 0.6, 0, 3.0), origin=(2, 2, 0), course=0.35, length=0.6, seed=9)
`steps(col, name, origin, x_dir, width, n, rise=0.19, going=0.3, seed=1, stain=None)` - a straight flight of solid step stones climbing along x_dir from its foot.
    stone.steps(col, "X_Steps", (43.2, 0, 0), (1, 0, 0), 1.9, 7, 0.2, 0.4, seed=10, stain=st)
    top_z = 7 * 0.2                                                     # the landing
`moulded_course(col, name, path, z, seed=1, stain=None, height=0.12, closed=False, piece=(0.95, 1.5))` - a moulded string course in separate lengths along plan points; it stands out to the LEFT of the path.
    stone.moulded_course(col, "X_String", core.circle(0, 0, 6.19, 180), 10.5, closed=True, stain=st)   # anticlockwise = faces inward
    stone.moulded_course(col, "X_String2", [(-6, 3.99), (6, 3.99)][::-1], 2.2, stain=st)               # walk it so the room is on your left
`column(col, name, base, radius, height, seed=1, stain=None, drum=0.42, sides=40)` - round column of separate drums with moulded base and capital.
    stone.column(col, "X_Column", (-2.6, 2.6, 0), 0.22, 3.2, seed=11, stain=st)
    top = (-2.6, 2.6, 3.2)                                              # the abacus is 1.46 x radius wide
## floor and scatter
`floor.flagstones(col, name, outline, seed=1, z=0.0, paths=(), sizes=(0.45, 1.25), wide=1.0, across=False, soot=None, damp=1.0, quality=0)` - separate worn slabs with dirt-filled joints over a plan outline; `paths` [([(x, y)..], width, strength)] are trodden lower. Returns a Floor: `.objects`, `.height(x, y)`, `.wear(x, y)`. Tops lie 0-12 mm below z: stand things at z - 0.008.
    fl = floor.flagstones(col, "X_Floor", core.circle(0, 0, 6.2), seed=1, paths=[([(-6, 0), (0, 0)], 0.7, 1.0)])
    z = float(fl.height(np.array([1.0]), np.array([2.0]))[0])
`scatter.straw(col, name, fl, density=120.0, seed=1, edges=3.0, where=None)` - strewn straw and rushes as instances on a Floor, thick at the walls, thin on the paths.
    scatter.straw(col, "X_Straw", fl, density=60, seed=2, where=lambda x, y: 1.0 * (x < 0))
    # never join, apply or unparent the carrier objects it returns
`scatter.lumps(col, name, fl, density=40.0, size=(0.003, 0.012), colours=(dark, light), seed=1, where=None, rough=0.9)` - grit, crumbs, cinders, plaster dust, small rubble.
    scatter.lumps(col, "X_Cinders", fl, 80, (0.004, 0.015), ((0.008, 0.008, 0.008), (0.05, 0.047, 0.045)), seed=3,
                  where=lambda x, y: np.exp(-((x - 4) ** 2 + (y - 2) ** 2) / 0.5))
`scatter.instances(col, name, mesh, points, angles=None, scales=None, tilt=0.02, seed=1)` - your own unit-scale mesh drawn at many points (shards, bones, nails, leaves).
    me = bpy.data.meshes.new("X_Shard_mesh"); me.from_pydata(verts, [], faces); me.materials.append(mats.old_glass())
    scatter.instances(col, "X_Shards", me, [(x, y, fl.z) for x, y in spots], scales=sizes, seed=4)
## timber
`members(col, name, items, seed=1, pegs=())` - hewn oak members with stopped chamfers, adze marks and shakes: items [(p0, p1, width, depth)..] or dicts (p0, p1, b, d, sag, bow, chamfer, hew, up, stop); pegs [(point, axis, half_length)..].
    timber.members(col, "X_Frame", [((-2, 0, 0), (-2, 0, 3.5), 0.2, 0.2), dict(p0=(-2.4, 0, 3.6), p1=(2.4, 0, 3.6), b=0.2, d=0.24, sag=0.02)],
                   pegs=[((-2, 0, 3.6), (0, 1, 0), 0.1)])
`beam(col, name, p0, p1, width, depth, seed=1, **kw)` - one such member.
    timber.beam(col, "X_Lintel", (0, 0, 2.2), (1.6, 0, 2.2), 0.22, 0.2, seed=2, sag=0.01)
    timber.beam(col, "X_Post", (0, 0, 0), (0, 0, 2.2), 0.16, 0.16, up=(1, 0, 0))                      # a post needs a horizontal `up`
`joinery(col, name, pieces, seed=1, kind="oak", bevel=0.002)` - planed square stock with stopped chamfers: pieces [(p0, p1, a, b)..] or dicts (+ chamfer, stop, wear, a1 for a tapered plank); frames, legs, racks, cradles, treads.
    timber.joinery(col, "X_Rack", [((3, -2, 0), (3, -2, 1), 0.06, 0.06), ((3.8, -2, 0), (3.8, -2, 1), 0.06, 0.06), ((2.95, -2, 0.9), (3.85, -2, 0.9), 0.04, 0.07)])
    timber.joinery(col, "X_Tread", [dict(p0=(6.3, 0, 0.3), p1=(4.7, 0, 0.3), a=0.36, b=0.06, wear=0.8)], kind="floor")
`turned(col, name, base, profile, seed=1, axis=(0, 0, 1), sides=24, kind="oak")` - lathe-turned oak from [(radius, height)..] (leg, baluster, bucket, mallet).
    timber.turned(col, "X_Leg", (1, 1, 0), [(0.05, 0), (0.05, 0.05), (0.03, 0.1), (0.045, 0.4), (0.03, 0.7), (0.0, 0.7)])
    timber.turned(col, "X_Roller", (0, 0, 1), [(0.06, 0), (0.06, 1.2), (0, 1.2)], axis=(1, 0, 0))
`plank_door(col, name, origin, along, normal, half_w, spring, apex, seed=1, stain=None, set_back=0.295)` - two-leaf oak plank door for a pointed doorway with strap hinges, studs, ring handle, draw bar (example under `door_surround`).
`shelving(col, name, origin, along, width, height, depth=0.34, shelves=4, seed=1, back=True, first=0.35)` - open oak shelving standing out to the LEFT of `along`; the object's `["shelf_z"]` lists the shelf tops.
    sh = timber.shelving(col, "X_Shelves", (0, 3.98, -0.008), (-1, 0, 0), 1.6, 2.0, shelves=5)[0]
    tops = list(sh["shelf_z"])                                          # stand your jars at these heights, 0.03 .. depth - 0.03 out from the wall
`boards(col, name, origin, along, length, width, top, thick=0.04, n=None, seed=1, kind="floor")` - loose cupped boards side by side (staging, lid, hatch leaf, trestle top); turn the returned objects with `core.place`.
    timber.boards(col, "X_Stage", (3, -2.6, 0), (1, 0, 0), 2.0, 0.8, 0.45, 0.04)
    core.place(timber.boards(col, "X_Lid", (0, 0, 0), (1, 0, 0), 2.0, 0.7, 0.03, 0.03), (5, 1, 0.6), rot_z=0.3)
`table(col, name, centre, length, width=1.0, height=0.86, rot_z=0.0, seed=1, benches=False, bench_gap=0.5, bench_top=0.48)` - heavy trestle table (boards, breadboard ends, pierced trestles, wedged stretcher), optional benches.
    timber.table(col, "X_Table", (0, 0, -0.008), 2.6, 0.9, benches=True)
    timber.bench(col, "X_Bench", (-4, 3.4, -0.008), 1.6, rot_z=0.1)     # `bench(col, name, centre, length, rot_z=0.0, seat=0.48, seed=1)`: one plank bench
## metal (iron is `mats.wrought_iron()`)
`bar(col, name, points, section=(0.02, 0.02), twist=0.0, taper=1.0, up=None, round_=False, smooth=6, sides=10)` - forged bar on a smooth curve through 3D points; barley twist, taper, or a round rod / pipe.
    metal.bar(col, "X_Hook", [(0, 0, 2), (0.1, 0, 1.9), (0.12, 0, 1.75), (0.05, 0, 1.68)], (0.014, 0.014), taper=0.3)
    metal.bar(col, "X_Flue", [(0, 0, 1.7), (0, 0, 3.4), (0, 0.6, 4.2)], (0.4, 0.4), round_=True, sides=28)
`bars(col, name, runs, section=(0.016, 0.016), round_=True)` - many straight bars in one object: runs [(p0, p1)..] or [(p0, p1, (w, t))..] (gates, grilles, rails, cages).
    metal.bars(col, "X_Gate", [((0, 0.2 * i, 0.05), (0, 0.2 * i, 2.0)) for i in range(9)] + [((0, 0, z), (0, 1.6, z), (0.04, 0.012)) for z in (0.25, 1.0, 1.75)])
    # flat cross bars need round_=False: metal.bars(col, name, runs, round_=False)
`scroll(col, name, origin, facing, reach=0.3, drop=0.25, section=(0.02, 0.007), seed=1)` - forged S-scroll wall bracket with volutes and a back plate.
    metal.scroll(col, "X_Bracket", (-4.6, 3.99, 2.4), (0, -1, 0), 0.35, 0.28)
    tip = (-4.6, 3.99 - 0.35, 2.4)                                      # hang a chain or lamp from here
`chain(col, name, p0, p1, link=0.055, wire=0.006, sag=0.0, seed=1)` - interlocked oval links between two points, straight or sagging.
    metal.chain(col, "X_Chain", (1.2, 0.55, 12.0), (1.2, 0.55, 1.6), link=0.09, wire=0.011)
    metal.chain(col, "X_Swag", (-2, 0, 2.6), (2, 0, 2.6), sag=0.5)
`candle(col, name, loc, height=0.12, radius=0.02, seed=1, stick=0.0, watts=9.0)` - tallow candle with wax runs, wick, layered flame; stick > 0 adds a pewter candlestick. -> (objects, lights)
    objs, li = metal.candle(col, "X_Candle", (0.5, 0.1, 0.853), 0.14, stick=0.22, seed=3)
    LIGHTS += li
`wall_torch(col, name, loc, facing, seed=1, watts=110.0)` - forged bracket, cresset and burning brand; `flame_at(loc, facing)` gives its flame point beforehand (for `stains`). -> (objects, lights)
    objs, li = metal.wall_torch(col, "X_Torch", (5.0, 4.0, 2.3), (0, -1, 0), seed=1)
    LIGHTS += li
`hanging_lamp(col, name, hook, drop, shade=0.36, seed=1, watts=420.0, colour=(1.0, 0.78, 0.5))` - oil lamp on a chain: hook, links, dented iron shade, reservoir, glass chimney, flame. -> (objects, lights)
    objs, li = metal.hanging_lamp(col, "X_Lamp", (19.5, 0, 4.98), 2.05, shade=0.5, watts=650)
    LIGHTS += li
## glass
`gothic_window(col, name, centre, outward, half_w=0.85, sill=2.4, spring=5.6, apex=6.9, rough=0.25, seed=1, style=None, webs=True)` - everything in a pointed window of a 1 m wall: reveal stones, sill, tracery, saddle bars, leads, every pane, webs. centre = floor point on the inner face.
    glass.gothic_window(col, "X_Window", (-3.0, 4.0, 0), (0, 1, 0), 0.75, 1.6, 3.4, 4.4, seed=1, style=1)
    # the wall needs opening(c, 0.75 + 0.25, 1.6 - 0.25, 3.4, 4.4 + 0.25); put a little light outside or the glass is dead black
`leaded_panel(col, name, origin, along, width, height, seed=1, quarry=(0.105, 0.158), accent=0.03, chequer=None, broken=2)` - flat upright leaded light of diamond quarries (lantern, cupboard door, casement).
    glass.leaded_panel(col, "X_Panel", (-1.1, -3.0, 0.83), (1, 0, 0), 0.7, 0.9, seed=2)
    core.place(glass.leaded_panel(col, "X_Door", (0, 0, 0), (1, 0, 0), 0.4, 0.6), (2, 3, 1.0), rot_z=1.2)
## fire
`logs(col, name, items, seed=1, fire=None)` - firewood [(p0, p1, radius, "round"|"half"|"quarter")..]; with `fire` (x, y, z) those near it are charred and glow.
    fire.logs(col, "X_Stack", [((5.2, 2.6 + 0.17 * i, 0.08), (5.8, 2.6 + 0.17 * i, 0.08), 0.075, "half") for i in range(4)])
    fire.logs(col, "X_Burning", [((-0.3, 0, 0.1), (0.3, 0.05, 0.1), 0.08, "round")], fire=(0, 0, 0.15))
`embers(col, name, centre, radius=0.3, count=160, seed=1, size=(0.008, 0.03))` - a bed of ember and charcoal lumps, glowing in the middle.
    fire.embers(col, "X_Embers", (4.2, 1.6, 0.0), 0.3)
    fire.embers(col, "X_Brazier", (0, 0, 0.9), 0.18, 90, size=(0.01, 0.04))
`flame(col, name, centre, width=1.0, depth=0.5, height=1.4, watts=None)` - the flames as an emissive volume (never a card). -> (objects, lights)
    objs, li = fire.flame(col, "X_Flame", (4.2, 1.6, 0.12), 0.6, 0.5, 1.0)
    LIGHTS += [("Fire_" + n, *rest) for n, *rest in li]                 # a name starting "Fire" follows the fire control
`fire(col, name, centre, size=0.6, seed=1)` - a small log fire complete: charred logs, embers, flame. -> (objects, lights)
    objs, li = fire.fire(col, "X_Fire", (4.2, 1.6, 0.0), 0.7)
    LIGHTS += li
## victorian (the Ten Bells pub's generators, for any room of the 1880s; import as `vic`)
Describe the walls once, then pass (room, wall index, a): `a` runs along that wall from its first point, the room on your LEFT (anticlockwise plan).
    room = vic.Room([(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)], {0: [DOOR], 2: [WIN], 3: [vic.fire_opening(1.8, 0.7)]})      # walls 0 S, 1 E, 2 N, 3 W
    WIN = vic.Opening(1.0, 1.9, 0.9, 2.2)          # a0, a1, z0, z1 of the CLEAR opening; finishes stop 0.06 outside it, mouldings 0.15
`room.at(wall, a, z, d)` world point (d = out into the room), `.normal(wall)`, `.along(wall)`, `.hang(wall, a, z)`, `.matrix(wall, a, z)`. `walls=` in a finish limits it to those indices.
Finishes (real relief; every blob list is [(wall, a, z, radius)], every `flames` list [(x, y, z)] smokes the surface above it):
`plaster_wall(col, name, room, z0, z1, walls, colour, damp, rising, lost, flames, under="brick"|"lath", cracks, reveal)` - distempered plaster; lost = fallen patches; reveal = depth of opening sides.
`papered_wall(col, name, room, z0, z1, walls, pattern="sprig"|"damask"|"flock"|"anaglypta", tint, smoke, damp, rising, torn, flames, lifting, spans={wall: (a0, a1)})` - hang it over a plaster_wall. VARY pattern, tint, torn and damp from room to room.
`tile_dado(col, name, room, z0=0.15, courses=8, walls, colour=None, band=True, film, odd=[(wall, a0, a1, z0, z1, colour)])` - glazed tiles; top at z0 + 0.15 * (courses + 1).
`brickwork(col, name, room, wall, z0, z1, outside=None, paint=None, dado=(height, colour), rising, flames, reveal, colour)` - real bricks, bare or limewashed; outside=0.3 builds the far face.
`matchboard(col, name, room, wall, a0, a1, z0, z1, board, paint, ledges)`, `ceiling(col, name, x0, y0, x1, y1, z, colour, flames, damp, lost, cracks)` (damp, lost: [(x, y, radius)]).
`moulding(col, name, room, kind, z, scale, paint, walls)` - kind "skirting" "plain_skirting" "dado_cap" "picture_rail" "rail" "cornice"; paint "mahogany" "deal" "dark" or (r, g, b).
`board_floor(col, name, x0, y0, x1, y1, along="x"|"y", width, hearth=(side, centre, half width, depth), paths)` - nailed deal boards, tops 0..5 mm below 0 (stand things at -0.003).
    soot = [vic.flame_at(room, 1, 2.6, 2.1)]; vic.plaster_wall(col, "X_Plaster", room, 0, 3, colour=(0.4, 0.36, 0.26), rising=0.5, flames=soot)
Openings:
`sash_window(col, name, room, wall, op, cols, rows, paint, depth, trim="plain"|"moulded"|None, broken={("L"|"U", row, col): "hole"|"crack"}, frosted, raised, bars)`; `pane_at(room, wall, op, sash, row, col, cols, rows)` -> (centre, width, height).
`panelled_door(col, name, room, wall, op, paint, swing=degrees, hinge=1|-1, depth, lock, fanlight, leaves=1|2|0)` - leaves=0 is the cased opening alone.
    vic.sash_window(col, "X_Win", room, 2, WIN, rows=1, broken={("L", 0, 0): "hole"}); vic.panelled_door(col, "X_Door", room, 0, DOOR, paint=(0.05, 0.07, 0.05))
Light and fire (these return (objects, lights): `o, li = ...; LIGHTS += li`):
`gas_bracket(col, name, room, wall, a, z, shade="globe"|"tulip"|"opal"|None, lit, watts)`, `gas_pendant(col, name, x, y, ceiling_z, burner_z, arms, reach, rot_z, shade, cone=(r, g, b), watts)`.
`fireplace(col, name, room, wall, a, scale=0.75, surround="iron"|"slate"|(r, g, b), hearth, dress=("irons", "scuttle", "fender", "brush", "mantel"), watts)` - needs `fire_opening(a, scale)`; shelf top at 1.45 * scale.
`bottle_candle(col, name, loc, height, watts)`.
    o, li = vic.gas_pendant(col, "X_Pendant", 0, 0, 3.6, 2.3, cone=(0.02, 0.12, 0.05)); LIGHTS += li
Furniture and dressing:
`chair(col, name, (x, y), yaw, kind="windsor"|"lath"|"bentwood")` (faces local +y, seat 0.45), `table(col, name, (x, y), width, depth, height, yaw, legs="turned"|"square", drawer, wood_key="deal"|"wood")`.
`shelf(col, name, room, wall, a, z, width, depth, tiers, pitch)`, `cupboard(col, name, room, wall, a, width, height, depth, doors, paint, ajar, z)`.
`counter(col, name, origin, along, normal, length, height, depth, pilasters, paint)` - the pub's panelled bar front and moulded top; normal = towards the public.
`framed_print(col, name, room, wall, a, z, w, h, "victorian/print_cottage.png", style=0|1, rail_z=None)`, `bill(col, name, room, wall, a, z, w, h, "print/police_02_murder_100_reward.png", peel, rip, tear, crook, lift)`.
`notice_board(col, name, room, wall, a, z, w, h, colour)` (pin bills to it with lift=0.012), `clock(col, name, room, wall, a, z)`, `newspaper(col, name, loc, yaw, art)`.
`ware(col, name, [(kind, (x, y, z), {options})])` - bottles gin port hock burgundy stone case flask dumpy champ whisky bitters; cup bowl basin tin_mug jar jug plates pewter tumbler kettle bucket.
    vic.ware(col, "X_Ware", [("gin", (0.2, 0.1, 0.73), dict(fill=0.3)), ("cup", (0.3, 0.2, 0.73)), ("basin", (1, 1, 0.8))], seed=2)
Materials for your own joinery: `vic.wood(paint)`; its grain follows a UV map "p2uv" (u = metres along the grain). See it all: setkit/selftest_victorian.py and its stills in setkit/tests.
## street (Victorian exteriors; `from setkit import street as st`; worked example: whitechapel2.py)
A `st.Face(origin, normal)` is a wall plane seen from the street: a runs to the viewer's RIGHT, z up, d out; `.P(a, z, d)` gives world points, `.sub(a, z, d, turn)` a face on it. Colours are plain (r, g, b); `soot` is 0..1.
Functions with (objects, lights) return "Lamp_*" and "Shop_*" point lights and "Window_*" area lights (sixth item = wall normal); `whitechapel2.light()` turns them into lamps.
`terrace_house(col, name, origin, normal, width, storeys=3, ground="door"|"shop"|"blank", colour=st.STOCK|RED|PLUM|GREY, bays, heights, heads="rubbed"|"segment"|"stone", bond="flemish"|"english", soot, roof="parapet"|"eaves", depth, shop={..}, door_at, door_paint, case="plain"|"hood", bars=(across, up), lit, decay, ends, stack, shutters, passage, detail=2|1|0, seed)` - a whole house, brick by brick; origin = its LEFT foot seen from the street. -> (objects, lights)
    o, li = st.terrace_house(col, "X_House", (0, 0, 0.12), (0, -1, 0), 5.4, 3, colour=st.PLUM, heads="segment", roof="eaves", door_at=0.1, lit=0.3, decay=0.3, seed=4); LIGHTS += li
    o, li = st.terrace_house(col, "X_Shop", (5.4, 0, 0.12), (0, -1, 0), 6.0, ground="shop", shop=dict(paint=(0.03, 0.06, 0.04), art="fascia_03_abelson", goods="jars"), seed=5)      # art/print/<art>.png
    # corner house: two fronts with the same `depth`, ends=(False, "hip") and ("hip", False), shops with corner="right" / "left" and their doors at the far ends
Change colour, heads, storeys, bars, door_paint, lit, decay and seed from house to house. detail: 2 near, 1 beyond 35 m, 0 a silhouette. About 90k to 160k triangles a near house.
`shop_front(g, col, name, f, a0, a1, paint, art, height, door_at, lit, shutters, goods="jars"|"loaves"|"boxes"|"curtain"|None, bars, blind, corner)` - the shop alone, drawn into a Geo. -> (objects, lights)
`passage_arch(col, name, origin, normal, a, half, spring, rise, length, wash)` - covered way through a house; give that house passage=(a, half, spring, rise).
`setts(col, name, x0, y0, x1, y1, height, along="x"|"y", detail=2|1)` - granite carriageway on a surface height(x, y); `camber(v, half, along, crown, ruts, seed)` and `hollows(x, y, spots)` make that surface.
`puddles(col, name, [(x, y, radius)], height)`, `dung(col, name, [(x, y, size)], height)`, `pavement(col, name, x0, y0, x1, y1, kerb="s", z=0.12)` (York slabs, granite kerb on sides "nsew").
    H = lambda x, y: st.camber(y, 2.5, x) - st.hollows(x, y, WET); st.setts(col, "X_Setts", 0, -2.5, 30, 2.5, H); st.puddles(col, "X_Water", WET, H)
`gas_lamp(col, name, x, y, z, yaw, height, lit, watts)`, `wall_lamp(col, name, f, a, z, reach)` -> (objects, lights). `railings(col, name, (x, y), (x, y), height, base, gaps)`.
`bills(col, name, f, [(a, z, width, "police_02_murder_100_reward")])`, `sheet(col, name, f, a0, a1, z0, z1, d, "print/street_plate_03_dorset_street.png")`.
Pieces for your own building, drawn into `g = st.Geo(seed)` and written with `g.obj(col, name)`: `brick_wall(g, f, a0, a1, z0, z1, holes)`, `flat_arch` (returns its hole), `sash`, `sill`, `door`, `slates`, `chimney`, `rain_pipe`, `lit_room`, `drape`.
Your own shapes the same way: `g.box(f, [(a0, a1, z0, z1, d0, d1)], "timber", colour, chamfer, soot)`, `g.lathe(f, a, d, [(radius, z)], ..)`, `g.tube(points, radius, ..)`, `g.extrude(f, [(d, z)], a0, a1, ..)`, `g.grid(points, ..)`.
Material keys: brick mortar stone flag granite mud slate paint timber plaster iron cloth glass glow water (`st.mat(key)` gives the material; it needs the point colour "st_c", which Geo writes). `set_wet(k)`, `set_lit(k)` set the whole street.
## mats (each returns the one shared material; they work on any mesh unless noted)
`aged_stone()`, `mortar()` - wall stone (optional colour attribute "h2m": R tone, G soot, B damp, A arris dirt) and joint mortar. `flagstone()`, `floor_dirt()`, `straw()` - floor materials.
`dark_oak(kind="oak"|"table"|"floor"|"bench")` - joinery oak (its grain follows the "h2uv" UV map that timber writes: on your own mesh add a UV map of that name, u = metres along the grain). `hewn_oak()` - structural oak (needs timber's UV map). `plank_oak()` - door planks, grain up z.
`wrought_iron()`, `pewter()`, `steel()` - forged iron with rust, tarnished pewter, blade steel. `tallow()` - candle wax. `metal_set()` - dict with those plus "flame", "veil", "core", "wick", "tflame".
`old_glass(tint=(0.62, 0.78, 0.66), rough=0.06, name=None)` - thick blown glass for jars, flasks, chimneys (passes shadow rays). `leaded()` - dict "glass", "lead", "iron", "stone", "tracery", "web".
`plain(name, colour, rough=0.7, metal=0.0, emit=0.0)` - a simple one-colour material of your own (`MAT_<room>2_<part>_<what>`).
    jar_me.materials.append(mats.old_glass()); lid_me.materials.append(mats.pewter())
    brass = mats.plain("MAT_lab2_apparatus_brass", (0.6, 0.42, 0.14), 0.3, 1.0)
## core
`rect(x0, y0, x1, y1)`, `circle(cx, cy, r, n=48)` - plan outlines. `place(objs, loc=(0, 0, 0), rot_z=0.0, matrix=None)` - move objects built about the origin. `frame_matrix(origin, x_axis, z_axis=(0, 0, 1))` - a 4x4 from a point and a facing.
`link(col, name, data)` - new object for your mesh. `inside(poly, x, y)`, `edge_dist(poly, x, y)` - plan tests on arrays. `tri_count(objs)` - evaluated triangles.
    core.place(objs, (2.0, 1.0, 0.0), rot_z=math.radians(30))
    ob = core.link(col, "LAB2_Table_Strap", me); ob.matrix_world = core.frame_matrix((0, 0, 1.05), (0, 1, 0))
## castle and landscape (exteriors; see castle_exterior2.py for every call in use)
`from setkit import castle as C, landscape as L`. Walls here stand on surfaces that face OUTWARD, z is world height. `L.set_wet(0..1)` rains on every material below.
`C.face(a, b, batter=0)` - a straight wall's outer face from plan point a to b, facing RIGHT of the way you walk; `C.drum((x, y, z), radius, height, top_radius, lean=(dx, dy))` - the outside of a round tower (`.u_at(degrees)`, `.axis(z)`).
`C.wall(col, name, surf, u0, u1, z0, z1, openings, detail="near"|"far", top=None, quoins=(False, False), reveal=0.45)` - near = rounded, chipped stones (within 35 m of a camera), far = one bevelled block a stone, 100 x cheaper. `top=C.ragged(height, amount, notch=[(u, half, depth)])` breaks it, `C.gable(length, eaves, ridge)` makes an end wall.
    f = C.face((0, 0), (12, 0)); o = stone.opening(4, 0.8, 2, 4, 5.2, 0.24)
    C.wall(col, "X_Front", f, 0, 12, 0, 8, [o], "near"); C.lit_window(col, "X_Win", f, o, power=3.0); C.battlements(col, "X_Crown", f, 0, 12, 8)
`C.prisms(col, name, surf, quads, d0, d1, bevel=0.03)` - any dressed blocks from quads of (u, z) and two depths (`C.box_quads(u0, u1, z0, z1)`); `C.lathe(col, name, base, [(r, h)..], mat)`; `C.loop(u, z)` an arrow slit for openings.
`C.round_tower(col, name, (x, y), radius, height, z0, lean, taper, roof=8, roof_lean, openings, crown=True, top, near=(deg0, deg1, height))` -> (objects, surface). `C.curtain(col, name, a, b, z0, z1, thick, inner, detail, loops, top)` -> (objects, outer, inner).
`C.cone_roof(col, name, (x, y, z), radius, height, lean)`, `C.pitched_roof(col, name, a, b, half, eaves, ridge, holes=[(side, along, up, radius)])` - every slate separate. `C.chimney(col, name, base, size, height, pots)`, `C.block_pier(col, name, (x, y), size, z0, z1, yaw, cap=)`, `C.flying_buttress(col, name, foot, normal, span, base, pier_top, spring, crown)`.
`C.portcullis(col, name, (x, y), along, half, bottom, top)`, `C.drawbridge(col, name, hinge, outward, width, length, z, chains=)`. `C.dress(objs)` turns indoor `stone.*` objects into the outdoor castle stone; materials `C.castle_stone()`, `C.joint()`, `C.slate()`, `C.glow(name, colour, power)`.
`L.crag(col, name, outline, top, bottom, step, slope, rough, strata, dip, talus)` - bedded cliffs with ledges, joints and gullies round a plateau (anticlockwise outline; top/bottom numbers or functions of x, y). `L.ground(col, name, outline, height, step, tracks=[L.Track(path, width, ruts, depth, puddles)], mud=, margin=)` - turf, mud, ruts, standing water; `.height(x, y)`, `.mud(x, y)`. `L.hills(col, name, height)` - land to the skyline.
All three return a Land: `.points(density, up=(0.6, 1), where=f(x, y, z), seed)` -> (points, normals), to stand things on.
    g = L.ground(col, "X_Yard", core.rect(0, 0, 20, 12), lambda x, y: 0 * x, 0.08, [L.Track([(0, 6), (20, 7)])]); L.undergrowth(col, "X_Grass", g, 8, 0.3, 0.4)
`L.scatter_at(col, name, mesh, points, up, angle, scale)` - instances in any orientation. `L.boulders(col, name, points, (min, max), normals)`, `L.dyke(col, name, path, height)` a dry-stone wall, `L.undergrowth(col, name, land, grass, bracken, heather, where)` (per m2).
Meshes for scatter_at or linked objects: `L.bare_tree_mesh(name, height, seed, wind)`, `L.pine_mesh(name, height, seed, density)`, `L.boulder_mesh(name, seed, flat, sub, worn)`, `L.grass_mesh`, `L.bracken_mesh`, `L.heather_mesh`.
`L.ivy(col, name, surf, u0, u1, height, density, stems, base, holes=openings)` - stems and leaves on any wall surface.
`L.mist(col, name, centre, size, density, floor, depth)` ground mist; `L.haze(col, name, centre, size, density)`; `L.sky(name, moon=direction, moon_size=0, glow, cover, band, ..)` - a cloudy night or dawn world, lit from behind: `scene.world = L.sky("X_Sky")`.
## What the library does not make
Machinery, laboratory vessels and glassware, carving and figures, barrels, books and paper: model those yourself (bmesh lathes, sweeps, bevels, subdivision), reusing these materials and `metal.bar`, `timber.joinery`, `stone.blocks` for their plain parts.

## cloth (`from setkit import cloth as cl`; test: `selftest_cloth.py`)
Never model a garment by hand. Garments are flat patterns sewn and solved by Blender's cloth solver (about 1 to 5 minutes each on the box), applied as plain meshes, and cached in `setkit/cloth_cache/*.npz`: DOWNLOAD the cache from the box after solving and ship it with the code, or every build solves again. A pose returns a `Drape`; `.finish(...)` makes the mesh; everything after is placed by PATTERN metres and follows the cloth.
    m = cl.fabric("MAT_x_coat", "coat", (0.011, 0.011, 0.013), wear_to=(0.06, 0.057, 0.05))    # linen cotton serge coat velvet sacking canvas knitted; stripes= checks= [(colour, period, width, offset)]
    d = cl.on_nail("x_coat", cl.coat(), (x, y, z), facing=(0, 1), fabric="coat", wall=(x, y0, z))
    d.finish(col, "X_Coat", m, inner="hem", damp=[(x, y, z, r, 0.6)], dirt=[...])               # inner="hem" halves the triangles; lined= for turned lapels
    d.buttons(col, "X_Buttons", [("frontM", (0.055, -0.40))], horn, 0.014, thread); d.stitches(col, "X_St", ["back.hem"], thread)
    d.patch(col, "X_Flaps", [("frontP", (0.10, 0.25, -0.63, -0.565))], m, sag=0.005); d.fray(col, "X_Fray", ["cloth.bottom"], m, knots=True)
Patterns: `rect(w, l)`, `coat()`, `jacket()`, `shirt()`, `bodice(...)`, `skirt()`, `stocking()`, `cape()`; or your own `Pattern().panel(...).sew("a.side", "b.side")`. `h` is the mesh size (0.010 fine, 0.015 coarse).
Poses: `on_nail`, `drape` (any stages of pins and colliders) and
    cl.pegged("x_sheet", cl.rect(1, 1.2), [(("cloth", (-0.48, 0.59), 0.02), (x0, y, z)), (("cloth", (0.48, 0.59), 0.02), (x1, y, z))], at, (0, -1))
    cl.pegged_line("x_wash", a, b, [(cl.stocking(), 0.2, [("near", (0, -0.01), 0.02)])])         # washing on a line: [(Drape, peg points)]
    cl.over_edge("x_towel", cl.rect(0.42, 0.85), a, b, "linen", [cl.collider("X_Rail")], shift=0.08, gather=0.8)
    cl.heap("x_heap", cl.skirt(), seat_point, "cotton", [cl.relief(cl.collider("X_Chair", box), lo, hi)])
    cl.wad("x_rag", hole_outline, centre, along, normal, "linen", size=(0.5, 0.48), colliders=[glass])
    cl.stuffed("x_pillow", 0.6, 0.4, at, yaw, "linen", [bed], dent=(x, y, 0.105, 0.085)); cl.folded_pile("x_shawl", 0.26, 1.16, 3, at, yaw, "serge", [lid])
Colliders: `collider(objects or name part, box)` (always give the box), `slab(point, normal)` walls and floors, `panel(front, depth)` a hidden solid through anything SLATTED, `relief(colliders, lo, hi)` everything below as one solid (lids, beds, layered heaps). `drape.as_collider()` for the next layer.
Check the CLOTH line of every solve: stretch over about 8 % or a seam over 6 mm means it snagged. Causes, in order: thin bars or shells (use panel or relief), a start that crosses a wall, a start pose that is already stretched, cloth moving faster than 4 mm a substep (lower `fall`, raise `quality`).
No hanger or awning function: peg a coat at nape and shoulders (`build_coat` in `millers2/linen.py` is the model); an awning is `drape(rect(w, l, place=...), name, "canvas", cols, [dict(frames=90, pins=["cloth.top", "cloth.bottom"])])` (not tried yet).
Solve in parallel, one process per garment, `-t 5` or lower; nothing here may run on the owner's PC. For plain bedding with no seams, `millers2/bed.py` has a quicker numpy solver.
