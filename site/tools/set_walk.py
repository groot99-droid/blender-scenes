"""python site/tools/set_walk.py <slug> <file.glb>   : points a scene's walk button at a checked new walk version."""
import json, sys
from pathlib import Path
p = Path(__file__).resolve().parent.parent / "data" / "scenes.json"
d = json.loads(p.read_text(encoding="utf-8")); S = d if isinstance(d, list) else d["scenes"]
s = next(x for x in S if x["slug"] == sys.argv[1])
s["walk"] = "../blender/sets/walk_new/index.html?walk=" + sys.argv[2]
for t in (" The walkable version still shows the earlier build of this room.", " The walkable version still shows the earlier build.", " There is no walkable version yet."):
    s["note"] = (s.get("note") or "").replace(t, "")
p.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"); print(s["slug"], "->", s["walk"], "|", s["note"])
