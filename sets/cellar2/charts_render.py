"""cellar2 charts: renders the project's own skeleton and skull orthographically (normal, height, clay light, albedo and region-id passes)
for the engraved anatomical sheets.  Runs on the rented GPU box only:

    blender -b --factory-startup --python charts_render.py -- '{"jobs": ["skel", "hand", "skull"], "out": "...", "props": "...", "scale": 1.0}'

Every pass is a 16 bit PNG (Raw view transform, so the numbers are the data).  A <job>.json beside them records the camera mapping.
"""
import bpy, bmesh, sys, json, math
import numpy as np
from mathutils import Vector

A = json.loads(sys.argv[sys.argv.index("--") + 1])
OUT, PROPS, SC = A["out"], A["props"], float(A.get("scale", 1.0))
CAMD = 10.0


def to_g(b):
    return np.stack([b[:, 0], b[:, 2], -b[:, 1]], 1)


def to_b(g):
    return np.stack([g[:, 0], -g[:, 2], g[:, 1]], 1)


def load(name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=f"{PROPS}/{name}")
    ob = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
    for o in bpy.context.scene.objects:
        o.select_set(o == ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return ob


def getv(ob):
    a = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", a)
    return to_g(a.reshape(-1, 3).astype(np.float64))


def setv(ob, g):
    ob.data.vertices.foreach_set("co", to_b(g).astype(np.float32).ravel())
    ob.data.update()


def tris(ob):
    me = ob.data
    assert len(me.loops) == 3 * len(me.polygons)
    t = np.empty(len(me.polygons) * 3, np.int32)
    me.polygons.foreach_get("vertices", t)
    return t.reshape(-1, 3)


def edit_faces(ob, region, drop):
    """region: int per face -> material_index; drop: bool per face -> deleted."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.faces.ensure_lookup_table()
    for f in bm.faces:
        f.material_index = int(region[f.index])
    dl = [bm.faces[i] for i in np.where(drop)[0]]
    if dl:
        bmesh.ops.delete(bm, geom=dl, context="FACES")
    lv = [v for v in bm.verts if not v.link_faces]
    if lv:
        bmesh.ops.delete(bm, geom=lv, context="VERTS")
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def rot2(g, px, py, ang):
    """rotate the xy plane (the image plane of the front view) about (px, py), weights apply per vertex (ang an array)."""
    dx, dy = g[:, 0] - px, g[:, 1] - py
    c, s = np.cos(ang), np.sin(ang)
    out = g.copy()
    out[:, 0] = px + dx * c - dy * s
    out[:, 1] = py + dx * s + dy * c
    return out


# ------------------------------------------------------------------------------------------------------------- materials / passes
def emission_mat(name, color=None, image=None, nodes_fn=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs[0], out.inputs[0])
    if image is not None:
        tx = nt.nodes.new("ShaderNodeTexImage")
        tx.image = image
        nt.links.new(tx.outputs[0], em.inputs[0])
    elif nodes_fn is not None:
        nodes_fn(nt, em)
    else:
        em.inputs[0].default_value = (color[0], color[1], color[2], 1)
    return m


def setup(res, S, center, depth_half, back=False):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    pr = bpy.context.preferences.addons["cycles"].preferences
    for t in ("OPTIX", "CUDA"):
        try:
            pr.compute_device_type = t
            pr.get_devices()
            if any(d.type == t for d in pr.devices):
                break
        except Exception:
            pass
    for d in pr.devices:
        d.use = d.type != "CPU"
    sc.cycles.device = "GPU"
    sc.render.resolution_x, sc.render.resolution_y = int(res[0] * SC), int(res[1] * SC)
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Raw"
    sc.view_settings.look = "None"
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "16"
    sc.render.image_settings.color_mode = "RGBA"
    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cam.ortho_scale = S
    cam.sensor_fit = "VERTICAL"
    cam.clip_start, cam.clip_end = 0.1, 50
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    co.location = (center[0], center[1] + (CAMD if back else -CAMD), center[2])
    co.rotation_euler = (math.pi / 2, 0, math.pi if back else 0)
    sc.camera = co
    return sc


def render(sc, name, samples, mat=None, denoise=False):
    sc.cycles.samples = samples
    sc.cycles.use_denoising = denoise
    sc.cycles.filter_width = 0.01 if samples <= 8 else 1.5
    sc.cycles.max_bounces = 3
    sc.view_layers[0].material_override = mat
    sc.render.filepath = f"{OUT}/{name}.png"
    bpy.ops.render.render(write_still=True)


def run_passes(job, ob, res, S, center, depth_half, names, light_dir=(0.55, 0.6, -0.62), back=False):
    sc = setup(res, S, center, depth_half, back)
    me = ob.data
    orig = [m for m in me.materials if m]
    img = None
    if orig:
        for n in orig[0].node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image:
                img = n.image
                break
    # region ids: one flat emission per slot
    ridx = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", ridx)
    me.materials.clear()
    for i in range(len(names) + 1):
        me.materials.append(emission_mat(f"id{i}", (i / 64.0, 0, 0)))
    me.polygons.foreach_set("material_index", ridx)
    me.update()
    render(sc, f"{job}_id", 4)
    # height: view z depth, near = 1
    def dn(nt, em):
        cd = nt.nodes.new("ShaderNodeCameraData")
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs[1].default_value, mr.inputs[2].default_value = CAMD - depth_half, CAMD + depth_half
        mr.inputs[3].default_value, mr.inputs[4].default_value = 1.0, 0.0
        nt.links.new(cd.outputs["View Z Depth"], mr.inputs[0])
        nt.links.new(mr.outputs[0], em.inputs[0])
    render(sc, f"{job}_depth", 4, emission_mat("depth", nodes_fn=dn))

    def nn(nt, em):
        g = nt.nodes.new("ShaderNodeNewGeometry")
        vm = nt.nodes.new("ShaderNodeVectorMath")
        vm.operation = "MULTIPLY_ADD"
        vm.inputs[1].default_value = (0.5, 0.5, 0.5)
        vm.inputs[2].default_value = (0.5, 0.5, 0.5)
        nt.links.new(g.outputs["Normal"], vm.inputs[0])
        nt.links.new(vm.outputs[0], em.inputs[0])
    render(sc, f"{job}_normal", 4, emission_mat("normal", nodes_fn=nn))
    if img is not None:
        render(sc, f"{job}_albedo", 16, emission_mat("albedo", image=img))
    # clay light, an engraver's: from the upper left and a little in front, plus a soft sky for the hollows
    dm = bpy.data.materials.new("clay")
    dm.use_nodes = True
    nt = dm.node_tree
    nt.nodes.clear()
    o_ = nt.nodes.new("ShaderNodeOutputMaterial")
    d_ = nt.nodes.new("ShaderNodeBsdfDiffuse")
    d_.inputs[0].default_value = (0.85, 0.85, 0.85, 1)
    nt.links.new(d_.outputs[0], o_.inputs[0])
    ld = bpy.data.lights.new("sun", "SUN")
    ld.energy, ld.angle = 3.2, 0.12
    lo = bpy.data.objects.new("sun", ld)
    bpy.context.scene.collection.objects.link(lo)
    lo.rotation_euler = Vector(light_dir).to_track_quat("-Z", "Y").to_euler()
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.5, 0.5, 0.5, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.55
    sc.world = w
    render(sc, f"{job}_clay", 192, dm, denoise=True)
    json.dump({"res": [sc.render.resolution_x, sc.render.resolution_y], "S": S, "center": list(center), "depth_half": depth_half, "camd": CAMD,
               "names": names, "light": list(light_dir), "back": back}, open(f"{OUT}/{job}.json", "w"))


# ------------------------------------------------------------------------------------------------------------- skeleton
def job_skel():
    ob = load("skeleton_stand.glb")
    g = getv(ob)
    T = tris(ob)
    c = g[T].mean(1)
    x, ax, y, z = c[:, 0], np.abs(c[:, 0]), c[:, 1], c[:, 2]
    side = np.where(x < 0, 0, 1)
    names = []
    reg = np.zeros(len(T), np.int32)

    def add(nm, mask, sided=True):
        for sd in ((0, 1) if sided else (None,)):
            key = f"{nm}_{'LR'[sd]}" if sided else nm
            if key not in names:
                names.append(key)
            m = mask & (side == sd) if sided else mask
            reg[m] = names.index(key) + 1
    add("cranium", y > 0.78, False)
    add("mandible", (y <= 0.78) & (y > 0.70) & (ax < 0.075) & (z > A.get("mandz", 0.02)), False)
    add("clavicle", (y > 0.635) & (y < 0.668) & (ax > 0.03) & (ax < 0.17))
    add("ribs", (y > 0.16) & (y < 0.60) & (ax > 0.035) & (ax < 0.175))
    add("humerus", (y > 0.33) & (y < 0.58) & (ax > 0.175))
    fore = (y > 0.03) & (y <= 0.30) & (ax > 0.15)
    inner = ax < A.get("forearm_split", 0.205)
    add("ulna" if A.get("ulna_inner", True) else "radius", fore & inner)
    add("radius" if A.get("ulna_inner", True) else "ulna", fore & ~inner)
    add("hand", (y <= 0.03) & (y > -0.22) & (ax > 0.17))
    add("pelvis", (y > 0.095) & (y < 0.27) & (ax < 0.15))
    add("femur", (y > -0.255) & (y <= 0.095) & (ax > 0.045) & (ax < 0.19))
    add("patella", (y > -0.345) & (y <= -0.255) & (ax > 0.045) & (ax < 0.13) & (z > A.get("patz", 0.04)))
    low = (y > -0.82) & (y <= -0.345) & (ax > 0.045) & (ax < 0.19)
    mid = A.get("leg_split", 0.095)
    add("tibia", low & (ax < mid))
    add("fibula", low & (ax >= mid))
    gv = g[T]
    rod = ((gv[..., 0] > -0.03) & (gv[..., 0] < 0.046) & (gv[..., 1] < 0.07) & (gv[..., 1] > -0.86)).any(1)
    ext = (gv[..., 1].max(1) - gv[..., 1].min(1)) > 0.2
    if A.get("view") == "back":
        add("scapula", (ax > 0.05) & (ax < 0.2) & (y > 0.45) & (y < 0.66) & (z < -0.04))
        add("vertebrae", (ax < 0.03) & (y > 0.2) & (y < 0.64) & (z < 0.0), False)
        add("sacrum", (ax < 0.045) & (y > 0.10) & (y < 0.22) & (z < -0.03), False)
        add("calcaneus", (y > -0.86) & (y < -0.74) & (z < -0.03) & (ax > 0.04) & (ax < 0.17))
    drop = (y < A.get("plate", -0.845)) | rod | ext
    edit_faces(ob, reg, drop)
    # the pose: arms out from the shoulders, legs a little apart, as on an old plate
    g0 = getv(ob)
    T2 = tris(ob)
    ls = np.linalg.norm(g0[T2] - g0[T2][:, [1, 2, 0]], axis=2).max(1)
    print("LONGEST TRI EDGE", ls.max(), "n>0.15:", int((ls > 0.15).sum()))
    key = np.round(g0 * 1e5).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    nw = inv.max() + 1
    wpos = np.zeros((nw, 3))
    wpos[inv] = g0
    ok = (wpos[:, 1] < 0.585) & (wpos[:, 1] > -0.25) & (np.abs(wpos[:, 0]) > A.get("armthr", 0.15))
    W = inv[T2]
    ev = np.concatenate([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]])
    ev = ev[ok[ev[:, 0]] & ok[ev[:, 1]]]
    lab = np.arange(nw)
    while True:
        m = np.minimum(lab[ev[:, 0]], lab[ev[:, 1]])
        new = lab.copy()
        np.minimum.at(new, ev[:, 0], m)
        np.minimum.at(new, ev[:, 1], m)
        new = new[new]
        if (new == lab).all():
            break
        lab = new
    armset = np.zeros(nw, bool)
    for sd in (-1, 1):
        seed = np.where(ok & (wpos[:, 0] * sd > 0.2) & (wpos[:, 1] < -0.05) & (wpos[:, 1] > -0.15))[0]
        cnt = np.bincount(lab[seed], minlength=nw)
        armset |= (lab == cnt.argmax()) & ok & (wpos[:, 0] * sd > 0)
    print("ARM VERTS", int(armset.sum()), "of", nw)
    armv = armset[inv]
    g = g0.copy()
    ang_a, ang_l = math.radians(A.get("arm", 24)), math.radians(A.get("leg", 5))
    for s in (-1, 1):
        sg = np.sign(g0[:, 0]) == s
        w = armv * ss((0.585 - g0[:, 1]) / 0.05) * sg
        wl = ss((0.07 - g0[:, 1]) / 0.10) * (~armv) * sg
        g = rot2(g, s * 0.205, 0.615, s * ang_a * w)
        g = rot2(g, s * 0.10, 0.07, s * ang_l * wl)
    setv(ob, g)
    T3 = tris(ob)
    gv3 = g[T3]
    el = np.linalg.norm(gv3 - gv3[:, [1, 2, 0]], axis=2).max(1)
    bad = el > A.get("maxedge", 0.12)
    print("POSED LONG TRIS", int(bad.sum()), "max edge", float(el.max()), "at", gv3[el.argmax()].round(3).tolist())
    ri = np.empty(len(T3), np.int32)
    ob.data.polygons.foreach_get("material_index", ri)
    edit_faces(ob, ri, bad)
    g = getv(ob)
    lo, hi = g.min(0), g.max(0)
    S = (hi[1] - lo[1]) * 1.04
    bk = A.get("view") == "back"
    run_passes("skel" + ("_back" if bk else ""), ob, (2400, 3200), S, ((lo[0] + hi[0]) / 2, 0.0, (lo[1] + hi[1]) / 2), 0.45, names,
               light_dir=(-0.55, -0.6, -0.62) if bk else (0.55, 0.6, -0.62), back=bk)


# ------------------------------------------------------------------------------------------------------------- hand
def job_hand():
    ob = load("skeleton_stand.glb")
    g = getv(ob)
    T = tris(ob)
    c = g[T].mean(1)
    sd = A.get("hand_side", 1)
    keep = (c[:, 0] * sd > 0.19) & (c[:, 1] < A.get("wrist", 0.05)) & (c[:, 1] > -0.25)
    t = (A.get("wrist", 0.05) - c[:, 1]) / (A.get("wrist", 0.05) + 0.2)
    names = ["carpus", "metacarpus", "phalanges"]
    reg = np.where(t < A.get("t1", 0.17), 1, np.where(t < A.get("t2", 0.50), 2, 3)).astype(np.int32)
    edit_faces(ob, reg, ~keep)
    g = getv(ob)
    rz = math.radians(A.get("hand_rot", 180))
    cen = (g.min(0) + g.max(0)) / 2
    g = rot2(g, cen[0], cen[1], np.full(len(g), rz))
    # turn the hand about its long axis (a turn of the forearm) to show the palm or the back
    ry = math.radians(A.get("hand_roll", 0))
    if ry:
        cen = (g.min(0) + g.max(0)) / 2
        dx, dz = g[:, 0] - cen[0], g[:, 2] - cen[2]
        g[:, 0] = cen[0] + dx * math.cos(ry) - dz * math.sin(ry)
        g[:, 2] = cen[2] + dx * math.sin(ry) + dz * math.cos(ry)
    setv(ob, g)
    T3 = tris(ob)
    gv3 = g[T3]
    el = np.linalg.norm(gv3 - gv3[:, [1, 2, 0]], axis=2).max(1)
    ri = np.empty(len(T3), np.int32)
    ob.data.polygons.foreach_get("material_index", ri)
    edit_faces(ob, ri, el > A.get("maxedge", 0.05))
    g = getv(ob)
    lo, hi = g.min(0), g.max(0)
    S = max(hi[1] - lo[1], (hi[0] - lo[0]) * 1.25) * 1.10
    run_passes("hand" + A.get("tag", ""), ob, (2400, 3000), S, ((lo[0] + hi[0]) / 2, 0.0, (lo[1] + hi[1]) / 2), 0.2, names)


# ------------------------------------------------------------------------------------------------------------- skull
def job_skull():
    ob = load("crypt_skull.glb")
    g = getv(ob)
    T = tris(ob)
    c = g[T].mean(1)
    jaw_f = c[:, 0] > A.get("jawx", 0.2)
    names = ["cranium", "mandible"]
    reg = np.where(jaw_f, 2, 1).astype(np.int32)
    edit_faces(ob, reg, np.zeros(len(T), bool))
    g = getv(ob)
    jv = g[:, 0] > A.get("jawx", 0.2)
    sk = g[~jv]
    skc = (sk.min(0) + sk.max(0)) / 2
    jw = g[jv]
    jc = (jw.min(0) + jw.max(0)) / 2
    off = np.array(A.get("jaw_off", [0.0, 0.0, 0.0]))
    g[jv] += np.array([skc[0] - jc[0], 0, 0]) + off
    # nod the head forward so the dome shows (about the middle of the skull)
    p = math.radians(A.get("pitch", 0.0))
    if p:
        dy, dz = g[:, 1] - skc[1], g[:, 2] - skc[2]
        g[:, 1] = skc[1] + dy * math.cos(p) - dz * math.sin(p)
        g[:, 2] = skc[2] + dy * math.sin(p) + dz * math.cos(p)
    setv(ob, g)
    lo, hi = g.min(0), g.max(0)
    S = (hi[1] - lo[1]) * 1.05
    run_passes("skull", ob, (3000, 3000), max(S, (hi[0] - lo[0]) * 1.05) * 1.08, ((lo[0] + hi[0]) / 2, 0.0, (lo[1] + hi[1]) / 2), (hi[2] - lo[2]) * 0.55, names,
               light_dir=(0.5, 0.6, -0.6))


for j in A["jobs"]:
    {"skel": job_skel, "hand": job_hand, "skull": job_skull}[j]()
    print("JOB DONE", j)
