"""Write data/models.json: the names and groups below plus the numbers in data/model_stats.json (made by pack_models.mjs)."""
import json
from pathlib import Path

S = Path(__file__).resolve().parents[1]
st = json.loads((S / "data/model_stats.json").read_text(encoding="utf8"))
CLIP = dict(idle="Idle", walk="Walk", run="Run", look_around="Look around", point="Point", press_button="Press a button",
            stop_hand="Stop", sit="Sit", hands_on_table="Hands on table", hold_cup="Hold a cup",
            watching="Watch the room", seated="Sit at the table", hands="Open hands")
LOOPS = {"idle", "walk", "run", "watching", "seated", "hands"}
JOINTS = {'ripper': 147, 'scp049': 83, 'victor': 77, 'creature': 86, 'constable': 86, 'inspector': 86, 'woman': 86, 'scientist': 86, 'operative': 62, 'hazmat': 74}      # bones that move the surface, from rig_more_joints.py
CLOTH = dict(scp049="robe", creature="coat", victor="apron", ripper="coat", inspector="coat", constable="tunic", woman="skirt", scientist="coat")
HIDE = {("woman", "run"), ("ripper", "run")}      # skirt and simulated coat still break at a full run
CHARS = [
    ("scp049", "SCP-049", "Sector 4", "The plague doctor, seated for his interview or on his feet. His eyelids and fingers move too."),
    ("creature", "The creature", "Frankenstein's Castle", "Barefoot, in a torn coat, and taller than anyone else in the cast."),
    ("victor", "Victor Frankenstein", "Frankenstein's Castle", "Shirtsleeves, leather apron and riding boots, dressed for the laboratory."),
    ("ripper", "The Ripper", "Whitechapel 1888", "Top hat, long black coat and gloves."),
    ("constable", "The constable", "Whitechapel 1888", "A beat officer with helmet, belt and lantern."),
    ("inspector", "The inspector", "Whitechapel 1888", "Bowler hat, grey beard and a brown overcoat."),
    ("woman", "The woman in the bonnet", "Whitechapel 1888", "Bonnet, shawl and a long apron over a dark skirt."),
    ("scientist", "The scientist", "Sector 4", "A researcher on the containment site."),
    ("operative", "The operative", "Sector 4", "A site guard in full kit with a closed visor."),
    ("hazmat", "The hazmat technician", "Sector 4", "A sealed protective suit with jointed gloves."),
]
C, W, P, F = "Castle and crypt", "Whitechapel streets", "Pub, home and station", "Sector 4"
# a trailing 1 = it hangs on a wall or is held, so it gets no floor shadow
PROPS = [
    ("plate_armour", "Suit of armour", C), ("throne_chair", "Gothic throne", C), ("feast", "Feast board", C),
    ("floor_candelabra", "Floor candelabra", C), ("stag_head", "Stag's head", C, 1), ("shield_swords", "Shield and swords", C, 1),
    ("torch_sconce", "Torch bracket", C, 1), ("log_fire", "Log fire", C), ("effigy_knight", "Knight's effigy", C),
    ("effigy_lady", "Lady's effigy", C), ("sarcophagus", "Sarcophagus", C), ("crypt_skull", "Skull", C),
    ("crypt_bones", "Heap of bones", C), ("skeleton_stand", "Skeleton on a stand", C), ("tesla_coil", "Tesla coil", C),
    ("electric_machine", "Electrical machine", C), ("lab_bench", "Laboratory bench", C), ("instrument_table", "Instrument table", C),
    ("specimen_shelf", "Specimen cabinet", C), ("sheeted_body", "Sheeted body", C), ("gargoyle", "Gargoyle", C),
    ("celtic_cross", "Celtic cross", C), ("dead_tree", "Dead tree", C), ("stone_well", "Stone well", C),
    ("hay_cart", "Hay cart", C), ("wine_barrels", "Wine barrels", C),
    ("hansom_cab", "Horse carriage", W), ("gas_lamp", "Gas street lamp", W), ("coster_barrow", "Coster's barrow", W),
    ("market_stall", "Crockery stall", W), ("stall_fish", "Fish stall", W), ("stall_fruit", "Fruit stall", W),
    ("stall_coffee", "Coffee stall", W), ("water_pump", "Water pump", W), ("crates_sacks", "Crates and sacks", W),
    ("beer_engine", "Beer engine", P), ("upright_piano", "Upright piano", P), ("pub_fireplace", "Pub fireplace", P),
    ("pub_settle", "Settle", P), ("pub_table", "Pub table", P), ("potbelly_stove", "Potbelly stove", P),
    ("wall_clock", "Wall clock", P, 1), ("gas_bracket", "Gas bracket", P, 1), ("coat_stand", "Coat stand", P),
    ("oil_lamp", "Oil lamp", P), ("slum_bed", "Wooden bed", P), ("washstand", "Washstand", P),
    ("pine_cupboard", "Pine cupboard", P), ("bedroom_grate", "Bedroom grate", P), ("kitchen_chair", "Kitchen chair", P),
    ("rifle", "Rifle", F, 1), ("recorder", "Tape recorder", F), ("deskphone", "Desk telephone", F),
    ("wallphone", "Wall telephone", F, 1), ("industrial_chair", "Steel chair", F), ("rack", "Equipment rack", F),
    ("filecab", "Filing cabinet", F), ("vend_drink", "Drinks machine", F), ("vend_snack", "Snack machine", F),
    ("fridge", "Fridge", F), ("microwave", "Microwave", F), ("coffee", "Coffee maker", F), ("cooler", "Water cooler", F),
    ("bin", "Waste bin", F),
]
TURN = {"rack": 0.12}                   # camera angle for models whose front does not suit the usual one
out = []
for slug, name, story, desc in CHARS:
    s = st[slug]
    lens = dict(s["clips"])
    first = ["seated", "watching", "hands"]
    order = [c for c in first + [c for c in CLIP if c not in first] if c in lens and (slug, c) not in HIDE]
    out.append(dict(slug=slug, kind="character", name=name, group=story, description=desc,
                    file=f"models/characters/{slug}.glb", thumb=f"img/models/{slug}.jpg", triangles=s["full"], bytes=s["bytes"],
                    joints=JOINTS[slug], cloth=CLOTH.get(slug), clips=[dict(id=c, label=CLIP[c], loop=c in LOOPS) for c in order]))
for slug, name, group, *hung in PROPS:
    s = st[slug]
    out.append(dict(slug=slug, kind="prop", name=name, group=group, file=f"models/props/{slug}.glb", thumb=f"img/models/{slug}.jpg",
                    triangles=s["full"], shown=s["shown"], bytes=s["bytes"], hung=bool(hung), **({"turn": TURN[slug]} if slug in TURN else {})))
(S / "data/models.json").write_text(json.dumps({"models": out}, indent=1, ensure_ascii=False), encoding="utf8")
print(len(CHARS), "characters", len(PROPS), "props; not listed:", set(st) - {m["slug"] for m in out})
