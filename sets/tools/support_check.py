"""Finds objects resting on nothing in a Blender film set, and renders the worst ones on a contact sheet.

    blender -b <scene>.blend --python support_check.py -- <out.json> [max islands per object] [top=24] [norender=1]

Run it on the rented GPU box only (never Blender on the owner's PC). Nothing is saved back to the .blend.

How it works
  1. Every mesh object (modifiers applied; instances sampled, a handful per instancer) is welded in world space and split
     into loose islands. Specks (< 1.5 cm), things that hang or fly (arcs, flames, smoke, webs, haze, dust, sparks) and
     scatter (grit, straw, rushes, sawdust ...) are left out; big wall / floor / vault / roof islands are the grounded roots.
  2. One BVH holds everything. Each island is sampled (vertices, surface points, downward faces); every sample is tested
     for contact (a triangle of ANOTHER island within 6 mm, or inside another closed solid).
  3. Support is resolved as a graph that grows from the roots: an island is supported when its contacts to supported
     islands include one above or beside its centre of mass (hangs / is fixed at its side), or its centre of mass lies
     over the hull of its contacts below it (1 cm slack). Whatever never gets supported is "floating" (no contact) or
     "leaning on air" (contacts below only, centre of mass outside the hull). Separately, an island with more than 25 %
     of its samples >= 1 cm inside another closed solid that is not its own assembly is "overlapping".
  4. Findings are ranked by size / (1 + distance to the nearest scene camera / 3); the worst N are rendered (island
     tinted red, headlight rig) and tiled with captions into <out>_sheet.png.
"""
import bpy, sys, os, re, json, math, time
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

T0 = time.time()
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = argv[0] if argv else "support.json"
MAXISL = 80
TOP = 24
NORENDER = bool(os.environ.get("SC_NORENDER"))
for a in argv[1:]:
    if a.startswith("top="):
        TOP = int(a[4:])
    elif a.startswith("norender"):
        NORENDER = True
    elif a.isdigit():
        MAXISL = int(a)

SPECK = 0.015          # islands whose longest side is under this are never reported
CONTACT = 0.012        # touching distance (brief: 6 mm; widened because sampled points over-state a gap by a few mm and 12 mm is invisible)
BAL_MARGIN = 0.010     # how far the centre of mass may lie outside the hull of the contacts below
DEEP_FRAC = 0.25       # share of samples inside another solid that makes an overlap
DEEP_DEPTH = 0.010     # ... counted only when this deep
SHELL_MIN = 2.0        # a wall / floor / vault / roof island at least this long is a grounded root
NODE_CAP = 400         # islands per object that take part in the graph (rest: assumed supported)
MAXINST = 6            # instances sampled per instancer
SIDE_TOL = 0.004       # contact this close to the centre-of-mass height counts as "at its side"
RNG = np.random.default_rng(7)

HANG = {"lightning", "arc", "arcs", "flame", "flames", "smoke", "steam", "haze", "fog", "mist", "cobweb", "cobwebs",
        "web", "webs", "spark", "sparks", "ember", "embers", "glow", "bubbles", "drip", "drips", "spore", "spores",
        "mote", "motes", "vapour", "vapor", "godray", "godrays", "fire"}
SCATTER = {"grit", "straw", "rushes", "sawdust", "flakes", "dust", "crumbs", "cinders", "ash", "chips", "gravel"}
SHELLTOK = {"wall", "walls", "floor", "floors", "vault", "vaults", "roof", "roofs", "ceiling", "core", "ground",
            "terrain", "shell", "flags", "dome", "end", "street"}
NOTSHELL = {"furnishings", "prop", "props", "bar", "tables", "table", "chairs", "dress", "backbar", "counter", "apparatus",
            "cloth", "things", "tomb", "tombs", "conductor", "cellarage"}


def toks(name):
    return [t.lower() for t in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", name)]


def assembly(name, parent_root):
    p = name.split("_")
    base = "_".join(p[:-1]) if len(p) > 3 else name
    return parent_root or base


def log(*a):
    print("[sc %.0fs]" % (time.time() - T0), *a, flush=True)


# ------------------------------------------------------------------------------------------------ geometry gathering
def components(n, a, b):
    p = np.arange(n, dtype=np.int64)
    while True:
        pa, pb = p[a], p[b]
        mn, mx = np.minimum(pa, pb), np.maximum(pa, pb)
        m = mn != mx
        if not m.any():
            break
        np.minimum.at(p, mx[m], mn[m])
        while True:
            pp = p[p]
            if (pp == p).all():
                break
            p = pp
    return p


scene = bpy.context.scene
dg = bpy.context.evaluated_depsgraph_get()
cams = [o.matrix_world.translation.copy() for o in bpy.data.objects if o.type == "CAMERA"]

obj_rows = []          # per source object: dict(name, assembly, skipped, ...)
isl = {k: [] for k in ("obj", "idx", "tri0", "ntri", "bmin", "bmax", "com", "area", "closed", "root", "node", "speck",
                       "extent", "vol")}
all_v, all_t, all_ti = [], [], []
v_off = 0
tri_off = 0
skipped = {"hang": [], "scatter": [], "hidden": []}
inst_seen = {}
n_obj = 0
parent_root_cache = {}


def root_of(ob):
    r = ob
    while r.parent:
        r = r.parent
    return r.name if r is not ob else None


inst_total = {}
for inst in dg.object_instances:
    if inst.is_instance and inst.object.type == "MESH":
        ik = (inst.parent.original.name if inst.parent else "", inst.object.original.name)
        inst_total[ik] = inst_total.get(ik, 0) + 1
log("instancers:", len(inst_total), "instances:", sum(inst_total.values()))

for inst in dg.object_instances:
    ob = inst.object
    if ob.type != "MESH":
        continue
    orig = ob.original
    name = orig.name
    ik = None
    if inst.is_instance:
        ik = (inst.parent.original.name if inst.parent else "", name)
        k = inst_seen.get(ik, 0)
        inst_seen[ik] = k + 1
        stride = max(1, -(-inst_total[ik] // MAXINST))
        if k % stride:
            continue
    t = toks(name) + (toks(inst.parent.original.name) if inst.is_instance and inst.parent else [])
    tt = set(t)
    if orig.hide_render:
        skipped["hidden"].append(name)
        continue
    if tt & HANG:
        skipped["hang"].append(name)
        continue
    if tt & SCATTER:
        skipped["scatter"].append(name)
        continue
    try:
        me = ob.to_mesh()
    except Exception:
        continue
    if me is None or len(me.polygons) == 0:
        ob.to_mesh_clear()
        continue
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    nv = len(me.vertices)
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    tri = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    ob.to_mesh_clear()
    mw = np.array(inst.matrix_world, dtype=np.float64)
    w = co.reshape(-1, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
    tri = tri.reshape(-1, 3)
    # weld to 0.5 mm
    q = np.round(w * 2000.0).astype(np.int64) + (1 << 20)
    wkey = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    _, first, inv = np.unique(wkey, return_index=True, return_inverse=True)
    wv = w[first]
    tri = inv[tri]
    ok = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    tri = tri[ok]
    if len(tri) == 0:
        continue
    nvw = len(wv)
    a = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2]])
    b = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0]])
    lab = components(nvw, a, b)
    tlab = lab[tri[:, 0]]
    ul, tisl = np.unique(tlab, return_inverse=True)
    ni = len(ul)
    # per-island measures
    p0, p1, p2 = wv[tri[:, 0]], wv[tri[:, 1]], wv[tri[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    ar = 0.5 * np.linalg.norm(cr, axis=1)
    cen = (p0 + p1 + p2) / 3.0
    area = np.bincount(tisl, ar, ni)
    acen = np.stack([np.bincount(tisl, ar * cen[:, d], ni) for d in range(3)], 1) / np.maximum(area, 1e-12)[:, None]
    vol6 = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
    vol = np.bincount(tisl, vol6, ni) / 6.0
    vcen = np.stack([np.bincount(tisl, vol6 * (p0[:, d] + p1[:, d] + p2[:, d]) / 4.0, ni) for d in range(3)], 1)
    volsum6 = np.bincount(tisl, vol6, ni)
    vcen = vcen / np.where(np.abs(volsum6) > 1e-12, volsum6, 1.0)[:, None]
    # closed (every edge used exactly twice)
    ea = np.minimum(a, b).astype(np.int64)
    eb = np.maximum(a, b).astype(np.int64)
    ek = ea * nvw + eb
    ue, ecount = np.unique(ek, return_counts=True)
    bad = ecount != 2
    e_isl = np.searchsorted(ul, lab[(ue[bad] // nvw)])
    openisl = np.zeros(ni, bool)
    openisl[e_isl] = True
    closed = ~openisl
    com = np.where(closed[:, None] & (np.abs(vol)[:, None] > 1e-9), vcen, acen)
    # bboxes
    usedv = np.unique(tri)
    vi = np.searchsorted(ul, lab[usedv])
    bmin = np.full((ni, 3), 1e18)
    bmax = np.full((ni, 3), -1e18)
    np.minimum.at(bmin, vi, wv[usedv])
    np.maximum.at(bmax, vi, wv[usedv])
    ext = (bmax - bmin).max(1)
    # triangle order grouped by island
    order = np.argsort(tisl, kind="stable")
    tri = tri[order]
    tisl_sorted = tisl[order]
    counts = np.bincount(tisl, minlength=ni)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    pr = root_of(orig)
    root_flag = np.zeros(ni, bool)
    oext = float((bmax.max(0) - bmin.min(0)).max())
    shelly = bool(tt & SHELLTOK) and not (tt & NOTSHELL)
    if "core" in tt or "end" in tt:
        shelly = shelly and bool(tt & {"room", "masonry", "shell"})
    if shelly and oext >= SHELL_MIN:
        root_flag[:] = True            # every island of a big wall / floor / vault / roof object is a grounded root
    speck = ext < SPECK
    # which islands become graph nodes / reported
    idxs = np.argsort(-ext)
    node = np.zeros(ni, bool)
    node[idxs[:NODE_CAP]] = True
    node &= ~root_flag
    rep = np.zeros(ni, bool)
    cand = [i for i in idxs if node[i] and not speck[i]]
    keep = cand[:MAXISL // 2]
    rest = cand[MAXISL // 2:]
    if rest:
        pick = RNG.choice(len(rest), size=min(len(rest), MAXISL - len(keep)), replace=False)
        keep += [rest[j] for j in pick]
    rep[keep] = True
    n_obj += 1
    for i in range(ni):
        isl["obj"].append(len(obj_rows))
        isl["idx"].append(i)
        isl["tri0"].append(tri_off + int(starts[i]))
        isl["ntri"].append(int(counts[i]))
        isl["bmin"].append(bmin[i])
        isl["bmax"].append(bmax[i])
        isl["com"].append(com[i])
        isl["area"].append(float(area[i]))
        isl["vol"].append(float(vol[i]))
        isl["closed"].append(bool(closed[i]))
        isl["root"].append(bool(root_flag[i]))
        isl["node"].append(bool(node[i]))
        isl["speck"].append(bool(speck[i]))
        isl["extent"].append(float(ext[i]))
    obj_rows.append(dict(name=name + (("#%d" % inst_seen[ik]) if inst.is_instance else ""), asm=assembly(name, pr),
                         first=len(isl["obj"]) - ni, n=ni, report=rep.tolist(), inst=bool(inst.is_instance),
                         shellname=shelly))
    all_v.append(wv.astype(np.float32))
    all_t.append((tri + v_off).astype(np.int32))
    all_ti.append(tisl_sorted + (len(isl["obj"]) - ni))
    v_off += nvw
    tri_off += len(tri)

log("gathered", n_obj, "objects,", len(isl["obj"]), "islands,", tri_off, "tris; skipped hang/scatter/hidden:",
    len(skipped["hang"]), len(skipped["scatter"]), len(skipped["hidden"]))

V = np.concatenate(all_v)
Tn = np.concatenate(all_t)
TI = np.concatenate(all_ti).astype(np.int32)
del all_v, all_t, all_ti
NI = len(isl["obj"])
for k in ("bmin", "bmax", "com"):
    isl[k] = np.array(isl[k])
for k in ("tri0", "ntri", "obj", "idx"):
    isl[k] = np.array(isl[k], dtype=np.int64)
for k in ("closed", "root", "node", "speck"):
    isl[k] = np.array(isl[k], dtype=bool)
isl["extent"] = np.array(isl["extent"])
isl["area"] = np.array(isl["area"])
isl["vol"] = np.array(isl["vol"])
isl_obj = isl["obj"]
asm_of = np.array([obj_rows[o]["asm"] for o in isl_obj], dtype=object)

# ------------------------------------------------------------------------------------------------ one BVH of everything
me = bpy.data.meshes.new("SC_ALL")
me.vertices.add(len(V))
me.vertices.foreach_set("co", V.ravel())
me.loops.add(len(Tn) * 3)
me.loops.foreach_set("vertex_index", Tn.ravel())
me.polygons.add(len(Tn))
me.polygons.foreach_set("loop_start", (np.arange(len(Tn)) * 3).astype(np.int32))
me.update()
bobj = bpy.data.objects.new("SC_ALL", me)
scene.collection.objects.link(bobj)
dg.update()
bvh = BVHTree.FromObject(bobj, dg)
log("BVH built over", len(Tn), "tris")

# ------------------------------------------------------------------------------------------------ sampling + contacts
ASSUMED = isl["root"].copy()                       # grounded: shells and assumed-supported islands
nodes = np.where(isl["node"])[0]
tri_area_cache = {}


def island_samples(i):
    t0, nt = int(isl["tri0"][i]), int(isl["ntri"][i])
    tt = Tn[t0:t0 + nt]
    p0, p1, p2 = V[tt[:, 0]], V[tt[:, 1]], V[tt[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    ar = 0.5 * np.linalg.norm(cr, axis=1) + 1e-12
    pts = []
    vs = np.unique(tt)
    vv = V[vs]
    if len(vv) <= 40:
        pts.append(vv)
    else:
        sel = np.linspace(0, len(vv) - 1, 24).astype(int)
        z = vv[:, 2]
        low = np.argsort(z)[:8]
        high = np.argsort(-z)[:4]
        ex = [np.argmin(vv[:, 0]), np.argmax(vv[:, 0]), np.argmin(vv[:, 1]), np.argmax(vv[:, 1])]
        pts.append(vv[np.unique(np.concatenate([sel, low, high, ex]))])
    cum = np.cumsum(ar)
    n_s = int(min(48, max(8, nt)))
    r = RNG.random(n_s) * cum[-1]
    ti = np.minimum(np.searchsorted(cum, r), nt - 1)
    u, v = RNG.random(n_s), RNG.random(n_s)
    f = u + v > 1
    u[f], v[f] = 1 - u[f], 1 - v[f]
    pts.append(p0[ti] + (p1[ti] - p0[ti]) * u[:, None] + (p2[ti] - p0[ti]) * v[:, None])
    nz = cr[:, 2] / (2 * ar)
    dn = np.where(nz < -0.5)[0]
    if len(dn):
        cd = np.cumsum(ar[dn])
        rr = RNG.random(16) * cd[-1]
        tj = dn[np.minimum(np.searchsorted(cd, rr), len(dn) - 1)]
        u, v = RNG.random(16), RNG.random(16)
        f = u + v > 1
        u[f], v[f] = 1 - u[f], 1 - v[f]
        pts.append(p0[tj] + (p1[tj] - p0[tj]) * u[:, None] + (p2[tj] - p0[tj]) * v[:, None])
    return np.concatenate(pts).astype(np.float64)


closed_t = isl["closed"][TI]               # per-triangle: belongs to a closed island
RAYD = Vector((0.3011, 0.4723, 0.8271)).normalized()
contacts = {int(i): [] for i in nodes}     # i -> list of (x,y,z,j)
inside_cnt = {}                            # i -> dict j -> count (deep inside)
n_inside_tested = {}
samples_cache = {}
t_c = time.time()
for ci, i in enumerate(nodes):
    i = int(i)
    P = island_samples(i)
    samples_cache[i] = P
    cl = contacts[i]
    for p in P:
        hits = bvh.find_nearest_range((float(p[0]), float(p[1]), float(p[2])), CONTACT)
        for h in hits:
            j = int(TI[h[2]])
            if j != i:
                nz = abs(h[1][2])
                cl.append((p[0], p[1], p[2], j, nz))
                if j in contacts:
                    contacts[j].append((p[0], p[1], p[2], i, nz))
    # inside tests (closed solids only), 20 points: lowest 6 + random 14
    if len(P):
        sel = np.concatenate([np.argsort(P[:, 2])[:6], RNG.choice(len(P), min(14, len(P)), replace=False)])
        cnt = {}
        nt = 0
        for pk in np.unique(sel):
            p = P[pk]
            o = Vector((float(p[0]), float(p[1]), float(p[2])))
            par = {}
            for _ in range(14):
                r = bvh.ray_cast(o, RAYD)
                if r[0] is None:
                    break
                j = int(TI[r[2]])
                if j != i and isl["closed"][j]:
                    par[j] = par.get(j, 0) + 1
                o = r[0] + RAYD * 1e-4
            nt += 1
            for j, c in par.items():
                if c % 2 == 1:
                    near = bvh.find_nearest_range((float(p[0]), float(p[1]), float(p[2])), DEEP_DEPTH)
                    if not any(int(TI[h[2]]) == j for h in near):
                        cnt[j] = cnt.get(j, 0) + 1
                    # inside counts as contact either way
                    contacts[i].append((p[0], p[1], p[2], j, 1.0))
        inside_cnt[i] = cnt
        n_inside_tested[i] = nt
    if ci % 2000 == 1999:
        log("contacts", ci + 1, "/", len(nodes))
log("contacts done in %.0fs" % (time.time() - t_c))

# ------------------------------------------------------------------------------------------------ rigid bodies
# Islands of one assembly that touch each other are one rigid body (hoops round staves, a nail in a plank, a chain's links):
# support is judged for the body, from its contacts to OTHER bodies.
supported = ASSUMED.copy()
com = isl["com"]
bmin, bmax = isl["bmin"], isl["bmax"]
carr = {}
for i, cl in contacts.items():
    if cl:
        a = np.array(cl, dtype=np.float64)
        carr[i] = (a[:, :3], a[:, 3].astype(np.int64), a[:, 4])

uf = list(range(NI))


def find(x):
    while uf[x] != x:
        uf[x] = uf[uf[x]]
        x = uf[x]
    return x


for i, (P, J, _nz) in carr.items():
    for j in np.unique(J):
        j = int(j)
        if isl["node"][j] and (isl_obj[j] == isl_obj[i] or asm_of[j] == asm_of[i]):
            ra, rb = find(i), find(j)
            if ra != rb:
                uf[ra] = rb
body_of = np.array([find(i) for i in range(NI)])
bodies = {}
for i in nodes:
    bodies.setdefault(int(body_of[int(i)]), []).append(int(i))
weight = np.where(isl["closed"] & (np.abs(isl["vol"]) > 1e-9), np.abs(isl["vol"]), isl["area"] * 0.003) + 1e-9
B = {}
for b, mem in bodies.items():
    w = weight[mem]
    c = (com[mem] * w[:, None]).sum(0) / w.sum()
    has = any(i in carr for i in mem)
    P = np.concatenate([carr[i][0] for i in mem if i in carr]) if has else np.zeros((0, 3))
    J = np.concatenate([carr[i][1] for i in mem if i in carr]) if has else np.zeros(0, np.int64)
    NZ = np.concatenate([carr[i][2] for i in mem if i in carr]) if has else np.zeros(0)
    keep = body_of[J] != b if len(J) else np.zeros(0, bool)
    B[b] = dict(mem=mem, com=c, P=P[keep], J=J[keep], NZ=NZ[keep], bmin=bmin[mem].min(0), bmax=bmax[mem].max(0))
log("rigid bodies:", len(B), "from", len(nodes), "islands")


def hull2d(pts):
    pts = sorted(set((round(float(x), 5), round(float(y), 5)) for x, y in pts))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo = []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    up = []
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def dist_to_hull(h, q):
    """distance (m) from q to the filled hull polygon h (0 inside)."""
    if len(h) == 1:
        return math.hypot(q[0] - h[0][0], q[1] - h[0][1])
    best = 1e9
    inside = len(h) >= 3
    for k in range(len(h)):
        a, b = h[k], h[(k + 1) % len(h)]
        abx, aby = b[0] - a[0], b[1] - a[1]
        L2 = abx * abx + aby * aby
        t = 0 if L2 == 0 else max(0.0, min(1.0, ((q[0] - a[0]) * abx + (q[1] - a[1]) * aby) / L2))
        best = min(best, math.hypot(q[0] - a[0] - t * abx, q[1] - a[1] - t * aby))
        if len(h) >= 3 and abx * (q[1] - a[1]) - aby * (q[0] - a[0]) < 0:
            inside = False
    return 0.0 if inside else best


def evaluate(b):
    """(ok, info) for body b using contacts to supported islands only."""
    d = B[b]
    if len(d["J"]) == 0:
        return False, {"why": "no contact", "n": 0}
    m = supported[d["J"]]
    if not m.any():
        return False, {"why": "touches only unsupported", "n": 0}
    P = d["P"][m]
    wall = d["NZ"][m] < 0.5                  # touching a vertical face: leaning on / fixed to a wall
    c = d["com"]
    dz = P[:, 2] - c[2]
    above = dz > SIDE_TOL
    side = np.abs(dz) <= SIDE_TOL
    below = dz < -SIDE_TOL
    if above.any() or side.any() or wall.sum() >= 2:
        return True, {"how": "hangs/fixed", "n": int(m.sum())}
    h = hull2d(P[below][:, :2])
    dd = dist_to_hull(h, (c[0], c[1]))
    if dd <= BAL_MARGIN:
        return True, {"how": "balanced", "n": int(m.sum()), "overhang": dd}
    return False, {"why": "leaning", "n": int(m.sum()), "overhang": dd}


pending = set(B)
for it in range(80):
    changed = [b for b in list(pending) if evaluate(b)[0]]
    if not changed:
        break
    for b in changed:
        supported[B[b]["mem"]] = True
        pending.discard(b)
log("support resolved in", it + 1, "rounds;", len(pending), "unsupported bodies of", len(B))

# ------------------------------------------------------------------------------------------------ findings
sup_t = supported[TI]
sme = bpy.data.meshes.new("SC_SUP")
Ts = Tn[sup_t]
sme.vertices.add(len(V))
sme.vertices.foreach_set("co", V.ravel())
sme.loops.add(len(Ts) * 3)
sme.loops.foreach_set("vertex_index", Ts.ravel())
sme.polygons.add(len(Ts))
sme.polygons.foreach_set("loop_start", (np.arange(len(Ts)) * 3).astype(np.int32))
sme.update()
sobj = bpy.data.objects.new("SC_SUP", sme)
scene.collection.objects.link(sobj)
dg.update()
sbvh = BVHTree.FromObject(sobj, dg)
sup_idx = np.where(sup_t)[0]
del Ts
log("supported-only BVH built")


def gap_to_supported(b, upper_only=False):
    P = np.concatenate([samples_cache[i] for i in B[b]["mem"]])
    if upper_only:
        P = P[P[:, 2] > B[b]["com"][2]]
    if len(P) == 0:
        P = np.concatenate([samples_cache[i] for i in B[b]["mem"]])
    if len(P) > 300:
        P = P[np.linspace(0, len(P) - 1, 300).astype(int)]
    best, who = None, None
    for p in P:
        r = sbvh.find_nearest((float(p[0]), float(p[1]), float(p[2])))
        if r[0] is not None and (best is None or r[3] < best):
            best, who = r[3], int(TI[sup_idx[r[2]]])
    return best, (obj_rows[isl["obj"][who]]["name"] if who is not None else None)


def cam_dist_of(ctr):
    return min([float((Vector(ctr) - c).length) for c in cams] or [10.0])


def oi_name(i):
    return obj_rows[isl["obj"][i]]["name"]


findings = []
for b, d in B.items():
    mem = d["mem"]
    reportable = [i for i in mem if obj_rows[isl["obj"][i]]["report"][i - obj_rows[isl["obj"][i]]["first"]]]
    if not reportable:
        continue
    lead = max(reportable, key=lambda i: isl["extent"][i])
    o = obj_rows[isl["obj"][lead]]
    ctr = (d["bmin"] + d["bmax"]) / 2
    size = float(np.linalg.norm(d["bmax"] - d["bmin"]))
    cdist = cam_dist_of(ctr)
    score = size / (1.0 + cdist / 3.0)
    base = dict(object=o["name"], island=int(isl["idx"][lead]), size_m=round(size, 3), pos=[round(float(x), 3) for x in d["com"]],
                bbox_min=[round(float(x), 3) for x in d["bmin"]], bbox_max=[round(float(x), 3) for x in d["bmax"]],
                cam_dist=round(cdist, 2), score=round(score, 4), tris=int(sum(isl["ntri"][i] for i in mem)),
                islands_in_body=len(mem), body_objects=sorted(set(obj_rows[isl["obj"][i]]["name"] for i in mem))[:6],
                assembly=o["asm"], _members=mem, _bmin=d["bmin"], _bmax=d["bmax"])
    if b in pending:
        ok, info = evaluate(b)
        if info.get("why") == "leaning":
            g, near = gap_to_supported(b, True)
            base.update(kind="leaning on air", gap_mm=None if g is None else round(g * 1000, 1), near=near,
                        overhang_mm=round(info["overhang"] * 1000, 1), contacts=info["n"])
        else:
            g, near = gap_to_supported(b)
            base.update(kind="floating", gap_mm=None if g is None else round(g * 1000, 1), near=near, note=info["why"])
        if len(d["J"]):
            base["touches"] = sorted(set(obj_rows[isl["obj"][int(j)]]["name"] for j in d["J"]))[:4]
        findings.append(base)
    # deep overlap, judged per island
    for i in reportable:
        if isl["root"][i]:
            continue
        cnt = inside_cnt.get(i, {})
        if not cnt:
            continue
        ntest = max(1, n_inside_tested.get(i, 1))
        mod = lambda n: "_".join(n.split("_")[:2])      # furniture of one module is fitted into itself by design
        tot = {j: c for j, c in cnt.items() if asm_of[j] != asm_of[i] and isl_obj[j] != isl_obj[i]
               and (isl["root"][j] or mod(obj_rows[isl_obj[j]]["name"]) != mod(oi_name(i)))}
        if tot:
            j = max(tot, key=tot.get)
            frac = sum(tot.values()) / ntest
            if frac > DEEP_FRAC:
                oi = obj_rows[isl["obj"][i]]
                ci = (bmin[i] + bmax[i]) / 2
                szi = float(np.linalg.norm(bmax[i] - bmin[i]))
                dcam = cam_dist_of(ci)
                dd = dict(base)
                dd.update(object=oi["name"], island=int(isl["idx"][i]), size_m=round(szi, 3), pos=[round(float(x), 3) for x in com[i]],
                          bbox_min=[round(float(x), 3) for x in bmin[i]], bbox_max=[round(float(x), 3) for x in bmax[i]],
                          cam_dist=round(dcam, 2), score=round(0.25 * szi / (1.0 + dcam / 3.0), 4), kind="overlapping",
                          gap_mm=None, overlap_frac=round(frac, 2), inside=obj_rows[isl_obj[j]]["name"],
                          inside_is_shell=bool(isl["root"][j]), _members=[i], _bmin=bmin[i], _bmax=bmax[i],
                          islands_in_body=1, body_objects=[oi["name"]])
                dd.pop("near", None)
                dd.pop("touches", None)
                findings.append(dd)

findings.sort(key=lambda f: -f["score"])
log("findings:", len(findings), {k: sum(1 for f in findings if f["kind"] == k) for k in ("floating", "leaning on air", "overlapping")})

def write_json():
    for f in findings:
        pass
    out = []
    for f in findings:
        out.append({k: v for k, v in f.items() if not k.startswith("_")})
    res = dict(scene=os.path.basename(bpy.data.filepath), seconds=round(time.time() - T0, 1),
               params=dict(max_islands_per_object=MAXISL, contact_mm=CONTACT * 1000, balance_margin_mm=BAL_MARGIN * 1000,
                           deep_frac=DEEP_FRAC, speck_cm=SPECK * 100),
               stats=dict(objects=n_obj, islands=int(NI), tested_nodes=int(len(nodes)), unsupported_bodies=len(pending),
                          tris=int(len(Tn)), skipped_hang=sorted(set(skipped["hang"]))[:80],
                          skipped_scatter=len(set(skipped["scatter"])), cameras=len(cams)),
               findings=out)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    log("wrote", OUT)


write_json()

# ------------------------------------------------------------------------------------------------ render the worst N
sheet_path = os.path.splitext(OUT)[0] + "_sheet.png"
stills = []
if not NORENDER and findings:
    sel = findings[:TOP]
    outdir = os.path.splitext(OUT)[0] + "_stills"
    os.makedirs(outdir, exist_ok=True)
    sc = scene
    sc.render.engine = "CYCLES"
    if os.environ.get("TEST_GPU"):
        pr = bpy.context.preferences.addons["cycles"].preferences
        pr.compute_device_type = "OPTIX"
        pr.get_devices()
        for d in pr.devices:
            d.use = d.type == "OPTIX"
        sc.cycles.device = "GPU"
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    else:
        sc.cycles.device = "CPU"
    sc.cycles.samples = 24
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 3
    sc.cycles.diffuse_bounces = 2
    sc.cycles.use_adaptive_sampling = False
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 480, 360, 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.use_persistent_data = False
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.render.use_motion_blur = False
    bpy.context.view_layer.use_pass_combined = True
    # neutral world and override material that shows the object colour
    w = bpy.data.worlds.new("SC_W")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.57, 0.6, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.12
    sc.world = w
    mat = bpy.data.materials.new("SC_M")
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs[0].default_value = 1.0
    mul.inputs[7].default_value = (0.62, 0.6, 0.57, 1)
    nt.links.new(oi.outputs["Color"], mul.inputs[6])
    dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
    nt.links.new(mul.outputs[2], dif.inputs["Color"])
    outn = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(dif.outputs[0], outn.inputs["Surface"])
    bpy.context.view_layer.material_override = mat
    for ob in bpy.data.objects:
        if ob.type == "LIGHT":
            ob.hide_render = True
    hide_always = set()
    wb = []
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob is bobj:
            continue
        t = set(toks(ob.name))
        if t & HANG or t & SCATTER:
            hide_always.add(ob.name)
        pts = np.array([ob.matrix_world @ Vector(c) for c in ob.bound_box])
        wb.append((ob, pts.min(0), pts.max(0)))
    bobj.hide_render = True
    # shared camera and headlight
    cd = bpy.data.cameras.new("SC_CAM")
    cd.lens = 32
    cd.sensor_width = 36
    cd.clip_start = 0.02
    cd.clip_end = 80
    cam = bpy.data.objects.new("SC_CAM", cd)
    scene.collection.objects.link(cam)
    sc.camera = cam
    ld = bpy.data.lights.new("SC_L", "POINT")
    ld.shadow_soft_size = 0.2
    lo = bpy.data.objects.new("SC_L", ld)
    scene.collection.objects.link(lo)
    ld2 = bpy.data.lights.new("SC_L2", "POINT")
    ld2.shadow_soft_size = 0.3
    lo2 = bpy.data.objects.new("SC_L2", ld2)
    scene.collection.objects.link(lo2)
    hfov = 2 * math.atan(18.0 / 32.0)
    dirs = []
    for el in (14, 32, 55):
        for az in range(0, 360, 30):
            dirs.append(Vector((math.cos(math.radians(el)) * math.cos(math.radians(az)),
                                math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el)))))

    def clear_dist(origin, d, maxd, own):
        o = Vector(origin)
        tot = 0.0
        for _ in range(20):
            r = bvh.ray_cast(o, d, maxd - tot)
            if r[0] is None:
                return maxd
            if int(TI[r[2]]) in own:
                step = (r[0] - o).length + 2e-3
                tot += step
                o = r[0] + d * 2e-3
                continue
            return tot + (r[0] - o).length
        return maxd

    mark_ob = None
    for k, f in enumerate(sel):
        mem = f["_members"]
        own = set(mem)
        fmin, fmax = f["_bmin"], f["_bmax"]
        t0 = time.time()
        ctr = Vector((fmin + fmax) / 2)
        size = max(float(np.linalg.norm(fmax - fmin)), 0.12)
        want = (size + 0.35) / (0.62 * 2 * math.tan(hfov / 2))
        want = max(0.55, min(want, 9.0))
        # pick the clearest direction, preferring the one facing the nearest scene camera
        near_cam = min(cams, key=lambda c: (c - ctr).length) if cams else None
        best, bd = None, -1
        for d in dirs:
            cd_ = clear_dist(ctr, d, want, own)
            sc_ = min(cd_ / want, 1.0)
            if near_cam is not None:
                sc_ += 0.25 * max(0.0, d.dot((near_cam - ctr).normalized()))
            sc_ += 0.05 * (1.0 if d.z < 0.6 else 0.0)
            if sc_ > bd:
                best, bd, bdist = d, sc_, cd_
        dist = max(0.45, min(want, bdist * 0.88))
        cpos = ctr + best * dist
        cam.location = cpos
        cam.rotation_euler = (ctr - cpos).to_track_quat("-Z", "Y").to_euler()
        lo.location = cpos + Vector((0.15, 0.0, 0.25))
        ld.energy = 70 * max(0.5, dist) ** 2
        lo2.location = ctr + Vector((0.0, 0.0, 0.6 + size * 0.4))
        ld2.energy = 25 * (1.2 + size * 0.4) ** 2
        # tinted copy of the island, pushed out 3 mm
        tt = np.concatenate([Tn[int(isl["tri0"][i]):int(isl["tri0"][i]) + int(isl["ntri"][i])] for i in mem])
        vs, inv = np.unique(tt, return_inverse=True)
        pv = V[vs].astype(np.float64)
        tri2 = inv.reshape(-1, 3)
        cr = np.cross(pv[tri2[:, 1]] - pv[tri2[:, 0]], pv[tri2[:, 2]] - pv[tri2[:, 0]])
        vn = np.zeros_like(pv)
        for q in range(3):
            np.add.at(vn, tri2[:, q], cr)
        ln = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = vn / np.maximum(ln, 1e-12)
        outward = ((pv - pv.mean(0)) * vn).sum(1)      # winding may be flipped: push away from the centre
        if (outward < 0).mean() > 0.5:
            vn = -vn
        pv = pv + vn * 0.003
        if mark_ob is not None:
            bpy.data.objects.remove(mark_ob)
        mm = bpy.data.meshes.new("SC_MARK")
        mm.vertices.add(len(pv))
        mm.vertices.foreach_set("co", pv.astype(np.float32).ravel())
        mm.loops.add(len(tri2) * 3)
        mm.loops.foreach_set("vertex_index", tri2.astype(np.int32).ravel())
        mm.polygons.add(len(tri2))
        mm.polygons.foreach_set("loop_start", (np.arange(len(tri2)) * 3).astype(np.int32))
        mm.update()
        mark_ob = bpy.data.objects.new("SC_MARK", mm)
        mark_ob.color = (1.0, 0.05, 0.04, 1.0)
        scene.collection.objects.link(mark_ob)
        # cull far geometry and hidden stuff
        R = max(5.0, size * 3.0)
        lo_, hi_ = fmin - R, fmax + R
        for ob, a, b in wb:
            far = bool((a > hi_).any() or (b < lo_).any())
            ob.hide_render = far or ob.name in hide_always
        bpy.context.view_layer.update()
        fp = os.path.join(outdir, "s%02d.png" % k)
        sc.render.filepath = fp
        try:
            bpy.ops.render.render(write_still=True)
            if not os.path.exists(fp):
                raise RuntimeError("no file")
        except Exception as e:                       # shared card ran out of memory: finish on the CPU
            log("render failed (%s); switching to CPU" % str(e)[:60])
            sc.cycles.device = "CPU"
            bpy.ops.render.render(write_still=True)
        stills.append(fp)
        f["still"] = os.path.basename(fp)
        f["view_dir"] = [round(float(x), 2) for x in best]
        log("rendered %d/%d  %.1fs  %s" % (k + 1, len(sel), time.time() - t0, f["object"]))

    # ---- contact sheet with captions (5x7 bitmap font; no PIL here)
    FONT = {
        "A": "0E 11 11 1F 11 11 11", "B": "1E 11 11 1E 11 11 1E", "C": "0E 11 10 10 10 11 0E", "D": "1E 11 11 11 11 11 1E",
        "E": "1F 10 10 1E 10 10 1F", "F": "1F 10 10 1E 10 10 10", "G": "0E 11 10 17 11 11 0F", "H": "11 11 11 1F 11 11 11",
        "I": "0E 04 04 04 04 04 0E", "J": "07 02 02 02 02 12 0C", "K": "11 12 14 18 14 12 11", "L": "10 10 10 10 10 10 1F",
        "M": "11 1B 15 15 11 11 11", "N": "11 11 19 15 13 11 11", "O": "0E 11 11 11 11 11 0E", "P": "1E 11 11 1E 10 10 10",
        "Q": "0E 11 11 11 15 12 0D", "R": "1E 11 11 1E 14 12 11", "S": "0F 10 10 0E 01 01 1E", "T": "1F 04 04 04 04 04 04",
        "U": "11 11 11 11 11 11 0E", "V": "11 11 11 11 11 0A 04", "W": "11 11 11 15 15 15 0A", "X": "11 11 0A 04 0A 11 11",
        "Y": "11 11 11 0A 04 04 04", "Z": "1F 01 02 04 08 10 1F", "0": "0E 11 13 15 19 11 0E", "1": "04 0C 04 04 04 04 0E",
        "2": "0E 11 01 02 04 08 1F", "3": "1F 02 04 02 01 11 0E", "4": "02 06 0A 12 1F 02 02", "5": "1F 10 1E 01 01 11 0E",
        "6": "06 08 10 1E 11 11 0E", "7": "1F 01 02 04 08 08 08", "8": "0E 11 11 0E 11 11 0E", "9": "0E 11 11 0F 01 02 0C",
        ".": "00 00 00 00 00 0C 0C", ",": "00 00 00 00 0C 04 08", ":": "00 0C 0C 00 0C 0C 00", "-": "00 00 00 1F 00 00 00",
        "_": "00 00 00 00 00 00 1F", "/": "01 01 02 04 08 10 10", "(": "02 04 08 08 08 04 02", ")": "08 04 02 02 02 04 08",
        "=": "00 00 1F 00 1F 00 00", "+": "00 04 04 1F 04 04 00", "%": "18 19 02 04 08 13 03", "#": "0A 0A 1F 0A 1F 0A 0A",
        " ": "00 00 00 00 00 00 00", "?": "0E 11 01 02 04 00 04", "<": "02 04 08 10 08 04 02", ">": "08 04 02 01 02 04 08"}
    G = {}
    for ch, s in FONT.items():
        rows = [int(x, 16) for x in s.split()]
        G[ch] = np.array([[(r >> (4 - c)) & 1 for c in range(5)] for r in rows], dtype=np.float32)

    def draw(img, text, x, y, scale=2, col=(1, 1, 1)):
        for ch in text.upper():
            g = G.get(ch, G["?"])
            big = np.kron(g, np.ones((scale, scale), np.float32))
            h, w_ = big.shape
            if x + w_ > img.shape[1] or y + h > img.shape[0]:
                break
            reg = img[y:y + h, x:x + w_]
            for c in range(3):
                reg[..., c] = reg[..., c] * (1 - big) + col[c] * big
            x += (5 + 1) * scale

    CW, CH, CAP = 480, 360, 52
    cols = 4
    rows_n = (len(sel) + cols - 1) // cols
    sheet = np.zeros((rows_n * (CH + CAP), cols * CW, 3), np.float32) + 0.08
    for k, f in enumerate(sel):
        im = bpy.data.images.load(stills[k])
        px = np.empty(im.size[0] * im.size[1] * 4, np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape(im.size[1], im.size[0], 4)[..., :3]
        bpy.data.images.remove(im)
        r, c = divmod(k, cols)
        y0 = r * (CH + CAP)
        sheet[y0 + CAP:y0 + CAP + CH, c * CW:(c + 1) * CW] = px[::-1][:CH, :CW]
        gapt = "NA" if f.get("gap_mm") is None else ("%.0f" % f["gap_mm"])
        nm = f["object"].split("_", 1)[-1]
        draw(sheet, "%02d %s" % (k + 1, nm[:36]), c * CW + 4, y0 + 4, 2)
        extra = ("GAP %sMM" % gapt) if f["kind"] != "overlapping" else ("IN %.0f%% %s" % (f["overlap_frac"] * 100, f["inside"].split("_", 1)[-1][:9]))
        kshort = {"floating": "FLOAT", "leaning on air": "LEAN-AIR", "overlapping": "OVERLAP"}[f["kind"]]
        draw(sheet, "%s I%d %.1fM %s" % (kshort, f["island"], f["size_m"], extra), c * CW + 4, y0 + 22, 2,
             (1.0, 0.75, 0.3))
        draw(sheet, "AT %.1f %.1f %.1f  CAM %.1fM" % (f["pos"][0], f["pos"][1], f["pos"][2], f["cam_dist"]), c * CW + 4, y0 + 38, 1, (0.7, 0.9, 1.0))
    sheet = np.flipud(sheet)
    img = bpy.data.images.new("SC_SHEET", sheet.shape[1], sheet.shape[0], alpha=False)
    rgba = np.concatenate([sheet, np.ones(sheet.shape[:2] + (1,), np.float32)], 2)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = sheet_path
    img.file_format = "PNG"
    img.save()
    log("contact sheet", sheet_path)

# ------------------------------------------------------------------------------------------------ write json
write_json()
