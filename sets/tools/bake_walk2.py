"""Walkable browser version (GLB, light baked in) of a heavy film set. Runs on the rented box; see also ../bake_walk.py.

    blender -b --factory-startup <set>.blend --python bake_walk2.py -- prep  <config.json> <work dir>
    blender -b --factory-startup <work>/prep.blend --python bake_walk2.py -- bake <config.json> <work dir> [i/n]
    blender -b --factory-startup <work>/prep.blend --python bake_walk2.py -- pack <config.json> <work dir>

prep  Realises everything into one heavy mesh H (object coordinates, random numbers and UVs carried along as attributes, so the
      procedural materials look the same), finds where a visitor can stand, makes a light copy of every object, deletes what no
      standing place can see, shares out a triangle budget by size and distance, and unwraps the light copy into a few atlases
      whose texel density follows the distance.
bake  For every atlas: Cycles bakes colour and light of H onto the light copy (selected to active, with a cage fitted per
      vertex). Nails, grit, labels and stitches that were dropped from the light copy therefore still show as picture. The
      set's own view transform is applied. Flames are rendered to small cards. Finished atlases are skipped: resumable.
pack  Puts it together and writes <out>.glb and <out>.json for walk/index.html.
"""
import json
import math
import os
import pickle
import re
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
STAGE, CFG, WORK = argv[0], json.loads(Path(argv[1]).read_text()), Path(argv[2]).resolve()
WORK.mkdir(parents=True, exist_ok=True)
PICS = WORK / str(CFG.get("size", 4096))                                    # a small trial and the full bake do not mix
PICS.mkdir(exist_ok=True)
EYE = 1.65
T0 = time.time()
sc = bpy.context.scene
RX = {"haze": re.compile(CFG.get("haze", r"haze")),
      "flame": re.compile(CFG.get("flame", r"flame|_fire$|fire_sim")),
      "glow": re.compile(CFG.get("glow", r"arc_core")),
      "clear": re.compile(CFG.get("clear", r"old_glass|clearglass|furnishings_glass|glass_clear"))}


def log(*a):
    print(f"W2 {time.time() - T0:6.0f}s", *a, flush=True)


def klass(name):
    return next((k for k in ("haze", "flame", "glow", "clear") if RX[k].search(name)), "solid")


def short(name):
    return re.sub(r"[\d.#]+", "", name)


def arrays(me):
    """Vertices, triangles, material index per triangle."""
    me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    t = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", t)
    m = np.empty(len(me.loop_triangles), np.int32)
    me.loop_triangles.foreach_get("material_index", m)
    return v.reshape(-1, 3), t.reshape(-1, 3), m


def mesh_from(name, v, t):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", np.asarray(v, np.float32).ravel())
    me.loops.add(len(t) * 3)
    me.loops.foreach_set("vertex_index", np.asarray(t, np.int32).ravel())
    me.polygons.add(len(t))
    me.polygons.foreach_set("loop_start", np.arange(0, len(t) * 3, 3, dtype=np.int32))
    me.update(calc_edges=True)
    return me


def link(name, me):
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def compact(v, t):
    used = np.zeros(len(v), bool)
    used[t.ravel()] = True
    new = np.cumsum(used) - 1
    return v[used], new[t]


def labels(n, a, b):
    """Connected components of n things joined by pairs a-b."""
    lab = np.arange(n)
    while True:
        m = np.minimum(lab[a], lab[b])
        new = lab.copy()
        for k in (a, b, lab[a], lab[b]):
            np.minimum.at(new, k, m)
        new = new[new]
        new = new[new]
        if (new == lab).all():
            return np.unique(lab, return_inverse=True)[1].reshape(-1)
        lab = new


def islands(v, t):
    if not len(t):
        return np.zeros(0, int)
    lab = labels(len(v), np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])
    return np.unique(lab[t[:, 0]], return_inverse=True)[1].reshape(-1)


def tri_geo(v, t):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b - a, c - a)
    le = np.linalg.norm(n, axis=1)
    return (a + b + c) / 3, n / np.maximum(le, 1e-20)[:, None], le / 2


def decimate(v, t, target, weld=0.0, fuse=0.0):
    """Collapse to about target triangles; fuse first melts windings closer than that into one body."""
    me = mesh_from("_d", v, t)
    ob = link("_d", me)
    if weld:
        ob.modifiers.new("w", "WELD").merge_threshold = weld
    if fuse:
        f = ob.modifiers.new("f", "REMESH")
        f.mode, f.voxel_size = "VOXEL", fuse
        target = min(target, 60000)
    if target < len(t) or fuse:
        if fuse:
            n = len(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.polygons) * 2
            target, t = min(target, n), np.empty((max(n, 1), 3))
        d = ob.modifiers.new("d", "DECIMATE")
        d.ratio = max(target / len(t), 1e-5)
        d.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get()
    out = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    v2, t2, _ = arrays(out)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    bpy.data.meshes.remove(out)
    return v2, t2


def forked(fn, n):
    """fn(start, stop) over range(n) in child processes; returns the pieces joined."""
    procs = CFG.get("procs", 4)
    cuts = np.linspace(0, n, procs * 4 + 1).astype(int)
    kids = []
    for p in range(procs):
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r)
            try:
                blob = pickle.dumps([(i, fn(cuts[i], cuts[i + 1])) for i in range(p, procs * 4, procs)], 4)
            except BaseException as e:
                blob = pickle.dumps(repr(e))
            with os.fdopen(w, "wb") as f:
                f.write(blob)
            os._exit(0)
        os.close(w)
        kids.append((pid, r))
    got = {}
    for pid, r in kids:
        with os.fdopen(r, "rb") as f:
            res = pickle.loads(f.read())
        os.waitpid(pid, 0)
        if isinstance(res, str):
            raise RuntimeError(res)
        got.update(dict(res))
    return np.concatenate([got[i] for i in sorted(got)])


# ---------------------------------------------------------------------------------------------------------------------- prep
def patch_materials():
    """Coordinates that belong to an object become attributes, so objects can be joined without changing their look."""
    trees = [m.node_tree for m in bpy.data.materials if m.node_tree] + [g for g in bpy.data.node_groups if g.bl_idname == "ShaderNodeTree"]
    for nt in trees:
        def attr(name, sock):
            n = nt.nodes.new("ShaderNodeAttribute")
            n.attribute_name = name
            return n.outputs[sock]

        def uvnode():
            n = nt.nodes.new("ShaderNodeUVMap")
            n.uv_map = "walk_uv"
            return n.outputs[0]

        def swap(sock, src):
            for to in [l.to_socket for l in sock.links]:
                nt.links.new(src, to)
        for n in list(nt.nodes):
            if n.bl_idname == "ShaderNodeTexCoord":
                if n.outputs["Object"].is_linked and not n.object:
                    swap(n.outputs["Object"], attr("walk_oc", "Vector"))
                if n.outputs["Generated"].is_linked:
                    swap(n.outputs["Generated"], attr("walk_gen", "Vector"))
                if n.outputs["UV"].is_linked:
                    swap(n.outputs["UV"], uvnode())
            elif n.bl_idname == "ShaderNodeObjectInfo" and n.outputs["Random"].is_linked:
                swap(n.outputs["Random"], attr("walk_rnd", "Fac"))
            elif n.bl_idname == "ShaderNodeTexImage" and not n.inputs["Vector"].is_linked:
                nt.links.new(uvnode(), n.inputs["Vector"])
            elif n.bl_idname.startswith("ShaderNodeTex") and "Vector" in n.inputs and not n.inputs["Vector"].is_linked and n.inputs["Vector"].enabled:
                nt.links.new(attr("walk_gen", "Vector"), n.inputs["Vector"])
            elif n.bl_idname in ("ShaderNodeUVMap", "ShaderNodeNormalMap", "ShaderNodeTangent") and hasattr(n, "uv_map") and not n.uv_map:
                n.uv_map = "walk_uv"


def carry(me, rnd):
    """Object coordinates, generated coordinates, random number and the active UV layer as attributes."""
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    if not len(v):
        return
    me.attributes.new("walk_oc", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", v.ravel())
    lo, hi = v.min(0), v.max(0)
    me.attributes.new("walk_gen", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", ((v - lo) / np.maximum(hi - lo, 1e-6)).ravel())
    me.attributes.new("walk_rnd", "FLOAT", "POINT").data.foreach_set("value", np.full(len(v), rnd, np.float32))
    if me.uv_layers:
        src = next((la for la in me.uv_layers if la.active_render), me.uv_layers[0]).name
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers[src].uv.foreach_get("vector", uv)
        me.uv_layers.new(name="walk_uv")
        me.uv_layers["walk_uv"].uv.foreach_set("vector", uv)


def keep_materials(ob, want):
    """Drop the faces whose material index is not in want."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index not in want], context="FACES")
    bm.to_mesh(ob.data)
    bm.free()


def join(obs, name):
    if not obs:
        return None
    bpy.ops.object.select_all(action="DESELECT")
    for o in obs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]
    if len(obs) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = name
    return o


def realise():
    """Every rendered object as a plain world-space mesh object, split into classes. Also plain arrays for the light copy."""
    rng = np.random.default_rng(7)
    dg = bpy.context.evaluated_depsgraph_get()
    singles, inst = [], {}
    for i in dg.object_instances:
        o = i.object
        if o.type not in ("MESH", "CURVE", "FONT", "SURFACE", "META"):
            continue
        if i.is_instance:
            inst.setdefault(o.original.name, []).append(np.array(i.matrix_world, np.float64))
        elif i.show_self and not o.original.hide_render:
            singles.append(o.original.name)
    old = list(sc.objects)
    parts = {"solid": [], "clear": [], "glow": [], "flame": []}
    light = []                                                              # (name, class, vertices, triangles)

    def add(name, me, mats, m4):
        idx = np.empty(len(me.polygons), np.int32)                          # clearing the list would reset every face to the first one
        me.polygons.foreach_get("material_index", idx)
        me.materials.clear()
        for m in mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", idx)
        kl = [klass(m.name) if m else "solid" for m in mats] or ["solid"]
        carry(me, float(rng.random()))
        me.transform(Matrix(m4))
        if np.linalg.det(np.array(m4)[:3, :3]) < 0:
            me.flip_normals()
        v, t, mi = arrays(me)
        mi = np.clip(mi, 0, len(kl) - 1)
        here = sorted({kl[k] for k in np.unique(mi)}) if len(t) else []
        for c in here:
            if c == "haze":
                continue
            want = [k for k in range(len(kl)) if kl[k] == c]
            ob = link("H_" + name, me if len(here) == 1 else me.copy())
            if len(here) > 1:
                keep_materials(ob, set(want))
            parts[c].append(ob)
            if c != "flame":
                light.append((name, c) + compact(v, t[np.isin(mi, want)]))

    for name in singles:
        ob = bpy.data.objects[name]
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        if me is not None and len(me.polygons):
            add(name, me, [s.material for s in ob.material_slots], ob.matrix_world)
    for name, mats4 in inst.items():
        ob = bpy.data.objects[name]
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        if me is None or not len(me.polygons):
            continue
        if len(mats4) <= 120:
            for k, m4 in enumerate(mats4):
                add(f"{name}#{k}", me.copy(), [s.material for s in ob.material_slots], m4)
            continue
        v, t, _ = arrays(me)                                                # dust, grit, sawdust: light pieces, only ever seen as picture
        if len(t) > CFG.get("piece_tris", 24):
            v, t = decimate(v, t, CFG.get("piece_tris", 24))
        M = np.array(mats4)
        V = (np.einsum("nij,vj->nvi", M[:, :3, :3], v) + M[:, None, :3, 3]).reshape(-1, 3)
        T = (t[None] + (np.arange(len(M)) * len(v))[:, None, None]).reshape(-1, 3)
        big = mesh_from(name, V, T)
        big.attributes.new("walk_oc", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.tile(v.ravel(), len(M)).astype(np.float32))
        big.attributes.new("walk_rnd", "FLOAT", "POINT").data.foreach_set("value", np.repeat(rng.random(len(M)), len(v)).astype(np.float32))
        for s in ob.material_slots:
            big.materials.append(s.material)
        parts["solid"].append(link("H_" + name, big))
        log("pieces", name, len(M), "x", len(t), "tris")
    for o in old:
        if o.type == "VOLUME" and not any(s.material and RX["haze"].search(s.material.name) for s in o.material_slots):
            continue                                                        # a simulated fire stays as it is
        if o.type not in ("LIGHT", "CAMERA", "EMPTY"):                      # an empty may drive the lamps: without it they go out
            bpy.data.objects.remove(o)
    lamps = [round(o.data.energy, 1) for o in sc.objects if o.type == "LIGHT"]
    log("lamps", lamps)
    return parts, light


def stand_places(tree, starts):
    """Flood fill from the starting cameras over a 20 cm grid: where a visitor can get to (foot positions)."""
    G, R, B = CFG.get("grid", 0.2), 0.24, CFG.get("bounds")
    down = Vector((0, 0, -1))

    def ground(x, y, zfrom):
        if B and not (B[0] < x < B[1] and B[2] < y < B[3]):                 # "bounds": as far as a visitor is let go
            return None
        h = tree.ray_cast(Vector((x, y, zfrom)), down, 30.0)
        return h[0].z if h[0] else None
    todo, seen = [], {}
    for s in starts:
        z = ground(s[0], s[1], s[2] + 0.1)
        if z is not None and s[2] - z < 4:
            k = (round(s[0] / G), round(s[1] / G), round(z / 0.15))
            seen[k] = (k[0] * G, k[1] * G, z)
            todo.append(k)
    while todo:
        k = todo.pop()
        x, y, z = seen[k]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            d = Vector((dx, dy, 0))
            if any(tree.ray_cast(Vector((x, y, z + h)), d, G + R)[0] for h in (0.36, 0.6, 0.85, 1.1, 1.4, 1.65)):
                continue
            x2, y2 = x + dx * G, y + dy * G
            z2 = ground(x2, y2, z + 0.40)
            if z2 is None or z2 < z - 0.6:
                continue
            k2 = (k[0] + dx, k[1] + dy, round(z2 / 0.15))
            if any((k2[0], k2[1], k2[2] + e) in seen for e in (-1, 0, 1)):
                continue
            seen[k2] = (x2, y2, z2)
            todo.append(k2)
    return np.array(sorted(seen.values()))


def spread(p, n):
    """n points of p far from each other."""
    out = [0]
    d = np.linalg.norm(p - p[0], axis=1)
    while len(out) < min(n, len(p)):
        k = int(d.argmax())
        out.append(k)
        d = np.minimum(d, np.linalg.norm(p - p[k], axis=1))
    return p[out]


def look_at(V, T, occ, eyes):
    """For each triangle: 1 seen on its front, -1 seen only from behind, 0 not seen."""
    tree = BVHTree.FromPolygons(V.tolist(), T[occ].tolist())
    cen, nor, _ = tri_geo(V, T)
    pts = np.stack([cen] + [cen * 0.25 + V[T[:, k]] * 0.75 for k in range(3)], 1)
    E = [Vector(e) for e in eyes]
    tol = CFG.get("see_tol", 0.012)

    def run(a, b):
        out = np.zeros(b - a, np.int8)
        for f in range(a, b):
            c = cen[f]
            order = np.argsort(((eyes - c) ** 2).sum(1))
            order = np.r_[order[:6], order[6::2], order[7::2]]
            facing = ((eyes - c) @ nor[f]) > 0
            back = False
            for n, j in enumerate(order):
                if back and not facing[j]:
                    continue
                hit = False
                for q in (pts[f] if n < 10 else pts[f][:2]):
                    d = Vector(q) - E[j]
                    le = d.length
                    if le < 0.02 or tree.ray_cast(E[j], d / le, le - tol)[0] is None:
                        hit = True
                        break
                if hit:
                    if facing[j]:
                        out[f - a] = 1
                        break
                    back = True
            if out[f - a] == 0 and back:
                out[f - a] = -1
        return out
    return forked(run, len(T))


def nearest(p, q):
    """Distance of each p to the nearest q."""
    return np.concatenate([np.sqrt(((p[k:k + 4000, None] - q[None]) ** 2).sum(2)).min(1) for k in range(0, len(p), 4000)])


def cut_holes():
    """Sheets whose tears are only transparency in the material (cfg "cutout": object names) are really cut: a bake would turn the clear parts black.
    The mesh is divided finely, 1 - alpha is baked to its corners, and what is clear is deleted."""
    import bmesh
    if not CFG.get("cutout"):
        return
    sc.render.engine, sc.cycles.device, sc.cycles.samples = "CYCLES", "CPU", 1
    solid = []
    for o in [o for o in sc.objects if o.type == "MESH" and re.search(CFG["cutout"], o.name) and not o.hide_render]:
        me = o.data
        bm = bmesh.new()
        bm.from_mesh(me)
        size = max((e.calc_length() for e in bm.edges), default=0.0) * max(o.matrix_world.to_scale())
        cuts = int(np.clip(size / 0.005, 5, 400))                           # pieces of about 5 mm
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
        bm.to_mesh(me)
        bm.free()
        was = me.color_attributes.active_color_name if me.color_attributes.active_color else None
        ca = me.color_attributes.new("walk_cut", "FLOAT_COLOR", "CORNER")
        me.color_attributes.active_color = ca
        undo = []
        for m in {sl.material for sl in o.material_slots if sl.material}:
            nt = m.node_tree
            b = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED" and n.inputs["Alpha"].is_linked), None)
            out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
            old = out.inputs["Surface"].links[0].from_socket
            em = nt.nodes.new("ShaderNodeEmission")
            if b:
                nt.links.new(b.inputs["Alpha"].links[0].from_socket, em.inputs["Color"])
            nt.links.new(em.outputs[0], out.inputs["Surface"])
            undo.append((nt, b, out, old, em))
        for q in sc.objects:
            q.select_set(q == o)
        bpy.context.view_layer.objects.active = o
        sc.render.bake.use_selected_to_active = False
        bpy.ops.object.bake(type="EMIT", target="VERTEX_COLORS")
        c = np.empty(len(me.loops) * 4, np.float32)
        me.color_attributes["walk_cut"].data.foreach_get("color", c)
        c = c.reshape(-1, 4)[:, 0]
        st = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("loop_start", st)
        gone = np.add.reduceat(c, st) / np.diff(np.r_[st, len(c)]) < 0.5
        for nt, b, out, old, em in undo:
            nt.links.new(old, out.inputs["Surface"])
            nt.nodes.remove(em)
            if b:
                solid.append((nt, b))                                       # made solid after the last sheet: several may share a material
        me.color_attributes.remove(me.color_attributes["walk_cut"])
        if was:
            me.color_attributes.active_color = me.color_attributes[was]
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[k] for k in np.flatnonzero(gone)], context="FACES")
        bm.to_mesh(me)
        bm.free()
        log("cut", o.name, int(gone.sum()), "of", len(gone), "pieces")
    for nt, b in solid:
        if b.inputs["Alpha"].is_linked:
            nt.links.remove(b.inputs["Alpha"].links[0])
            b.inputs["Alpha"].default_value = 1.0


def prep():
    cams = {}
    for o in sc.objects:
        if o.type == "CAMERA":
            d = o.matrix_world.to_3x3() @ Vector((0, 0, -1))
            cams[o.name] = dict(position=[round(c, 3) for c in o.matrix_world.translation], yaw=round(math.atan2(d.x, d.y), 4))
    cut_holes()
    patch_materials()
    def watts():
        bpy.context.view_layer.update()
        return sum(o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.energy for o in sc.objects if o.type == "LIGHT")
    was = watts()
    parts, light = realise()
    if abs(watts() - was) > 0.01 * was:
        raise SystemExit(f"W2 the lamps changed: {was} to {watts()}")
    log("realised", {k: len(v) for k, v in parts.items()}, "tris", sum(len(li[3]) for li in light))
    heavy = {k: join(v, "HEAVY_" + k) for k, v in parts.items()}
    log("joined", {k: len(o.data.polygons) for k, o in heavy.items() if o})

    # ---- first pass: drop specks, weld, decimate to about three times the budget
    budget = CFG.get("tris", 480000)
    starts = [cams[c]["position"] for c in CFG["spawns"]]
    S = np.array(starts)
    items, dropped = [], 0
    for name, c, v, t in light:
        if re.search(CFG.get("drop", r"$^"), name):
            dropped += 1
            continue
        isl = islands(v, t)
        lo = np.full((isl.max() + 1, 3), 1e9)
        hi = -lo
        for k in range(3):
            np.minimum.at(lo, isl, v[t[:, k]])
            np.maximum.at(hi, isl, v[t[:, k]])
        diag, mid = np.linalg.norm(hi - lo, axis=1), (lo + hi) / 2
        dist = np.sqrt(((mid[:, None, :2] - S[None, :, :2]) ** 2).sum(2)).min(1) * 0.4 + np.maximum(0, mid[:, 2] - 3.0)
        keep = diag > CFG.get("speck", 0.022) + 0.004 * dist
        t = t[keep[isl]]
        if not len(t):
            dropped += 1
            continue
        v, t = compact(v, t)
        if CFG.get("thicken") and re.search(CFG["thicken"], name):           # cloth: its two faces lie 2 mm apart and would cut through each other once simplified
            n_ = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
            vn_ = np.zeros_like(v)
            for k in range(3):
                np.add.at(vn_, t[:, k], n_)
            v = v + vn_ / np.maximum(np.linalg.norm(vn_, axis=1), 1e-12)[:, None] * CFG.get("thicken_by", 0.007)
        items.append(dict(name=name, c=c, v=v, t=t, size=math.sqrt(max(tri_geo(v, t)[2].sum(), 1e-8)), dist=max(0.8, float(dist[keep].min()))))
    log("kept", len(items), "objects, dropped", dropped)

    FEW = CFG.get("few", 48)                                                # even the smallest thing keeps this many triangles

    def share(total, power):
        want = np.array([(i["size"] / max(1.0, i["dist"] ** 0.7)) ** power * (0.35 if i["c"] == "glow" else 1) for i in items])
        cap = np.array([len(i["t"]) for i in items], float)
        lo_, hi_ = 0.0, 1e9
        for _ in range(60):
            m = (lo_ + hi_) / 2
            if np.minimum(cap, np.maximum(FEW, want * m)).sum() > total:
                hi_ = m
            else:
                lo_ = m
        return np.minimum(cap, np.maximum(FEW, want * lo_)).astype(int)
    for i, n in zip(items, share(budget * 3, 1.0)):
        i["v"], i["t"] = decimate(i["v"], i["t"], int(n), 0.0002, CFG.get("fuse_size", 0.012) if CFG.get("fuse") and re.search(CFG["fuse"], i["name"]) else 0.0)
    items = [i for i in items if len(i["t"])]
    log("pass 1:", sum(len(i["t"]) for i in items), "tris")

    # ---- where can a visitor stand, and what can be seen from there
    n = np.cumsum([0] + [len(i["v"]) for i in items])
    V = np.concatenate([i["v"] for i in items])
    T = np.concatenate([i["t"] + n[k] for k, i in enumerate(items)])
    who = np.repeat(np.arange(len(items)), [len(i["t"]) for i in items])
    feet = stand_places(BVHTree.FromPolygons(V.tolist(), T.tolist()), starts)
    log("standing places", len(feet), "x y z from", feet.min(0).round(2), "to", feet.max(0).round(2))
    eyes = np.concatenate([spread(feet, CFG.get("eyes", 70)) + [0, 0, EYE], spread(feet, 24) + [0, 0, 1.0], np.array(CFG.get("extra_eyes", [])).reshape(-1, 3)])
    side = look_at(V, T, np.array([i["c"] == "solid" for i in items])[who], eyes)
    log("seen", (side == 1).sum(), "from behind", (side == -1).sum(), "never", (side == 0).sum())
    k0 = 0
    for i in items:
        v, t = i["v"], i["t"]
        s = side[k0:k0 + len(t)]
        if CFG.get("whole") and re.search(CFG["whole"], i["name"]):           # a wall seen only through small holes in what hangs before it
            s = np.ones_like(s)
        k0 += len(t)
        vis = np.zeros(len(v), bool)
        vis[t[s != 0].ravel()] = True                                       # keep a ring around what is seen
        keep = (s != 0) | (vis[t].sum(1) >= 2)
        isl, a = islands(v, t), tri_geo(v, t)[2]                            # sheets that face away are turned round
        turn = (np.bincount(isl, a * (s == -1)) > np.bincount(isl, a * (s == 1)) * 1.5)[isl]
        t = np.where(turn[:, None], t[:, ::-1], t)
        i["v"], i["t"] = compact(v, t[keep]) if keep.any() else (v[:0], t[:0])
    items = [i for i in items if len(i["t"])]
    for i in items:
        i["size"] = math.sqrt(max(tri_geo(i["v"], i["t"])[2].sum(), 1e-8))
        i["dist"] = max(0.8, float(nearest(i["v"][::max(1, len(i["v"]) // 3000)], eyes).min()))
    log("pass 2 from", sum(len(i["t"]) for i in items), "tris in", len(items), "objects")
    for i, n in zip(items, share(budget, CFG.get("power", 0.95))):
        i["v"], i["t"] = decimate(i["v"], i["t"], int(n))
    items = [i for i in items if len(i["t"])]

    # ---- share the objects out over the atlases: like with like, about the same texel need in each
    for i in items:
        c, _, a = tri_geo(i["v"], i["t"])
        i["scale"] = np.clip(CFG.get("near", 1.4) / np.maximum(nearest(c, eyes), 1e-3), CFG.get("far_scale", 0.22), 1.0)
        if i["size"] < 0.5:
            i["scale"] = i["scale"] * CFG.get("small_boost", 1.35)
        if re.search(CFG.get("coarse", r"_Core$|_dirt$|[gG]rout$|Mortar$|Ceiling_back$|JointDirt"), i["name"]):              # backing that only shows in the joints
            i["scale"] = i["scale"] * 0.25
        i["need"] = float((a * i["scale"] ** 2).sum())
        m = i["v"].mean(0)
        i["key"] = (0 if re.search(CFG.get("shell", r"_Room_|_Shell_"), i["name"]) else 1, short(i["name"])[:22], math.atan2(m[1], m[0]))
    groups = []
    for c, count in (("solid", CFG.get("atlases", 9)), ("clear", 1)):
        own = sorted([i for i in items if i["c"] == c], key=lambda i: i["key"])
        if not own:
            continue
        tot, run, cur, made = sum(i["need"] for i in own), 0.0, [], 0
        for i in own:
            if cur and run + i["need"] * 0.5 > tot / count and made < count - 1:
                groups.append((c, cur))
                cur, run, made = [], 0.0, made + 1
            cur.append(i)
            run += i["need"]
        groups.append((c, cur))
    log("budget now", sum(len(i["t"]) for i in items), "tris;", len(groups), "atlases")

    # ---- unwrap, and the cage: how far out to start looking for the heavy surface, per vertex
    dg = bpy.context.evaluated_depsgraph_get()
    trees = {c: BVHTree.FromObject(heavy[c], dg) for c in ("solid", "clear") if heavy[c]}
    log("heavy search trees ready")
    info = []
    for gi, (c, own) in enumerate(groups):
        n = np.cumsum([0] + [len(i["v"]) for i in own])
        v = np.concatenate([i["v"] for i in own])
        t = np.concatenate([i["t"] + n[k] for k, i in enumerate(own)])
        fs = np.concatenate([i["scale"] for i in own])
        ok = tri_geo(v, t)[2] > 1e-10
        t, fs = t[ok], fs[ok]
        name = f"L_{c}_{gi:02d}"
        ob = link(name, mesh_from(name, v, t))
        unwrap(ob, fs)
        _, fn, fa = tri_geo(v, t)
        vn = np.zeros((len(v), 3))
        for k in range(3):
            np.add.at(vn, t[:, k], fn * fa[:, None])
        vn /= np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None]
        base = np.concatenate([np.full(len(i["v"]), np.clip(0.010 * math.sqrt(i["size"]), 0.002, CFG.get("cage_max", 0.026)) if not (CFG.get("loose") and re.search(CFG["loose"], i["name"])) else CFG.get("loose_by", 0.14)) for i in own])
        tree = trees[c]

        def fit(a, b):
            out = base[a:b].copy()
            for k in range(a, b):
                d = Vector(vn[k])
                h = tree.ray_cast(Vector(v[k]) - d * 0.0004, d, 0.05)
                if h[0] is None:
                    continue
                if h[1].dot(d) > 0.1:                                       # inside the heavy surface: start just outside it
                    out[k - a] = max(out[k - a], h[3] + 0.003)
                elif h[1].dot(d) < -0.1 and h[3] > 0.0015:                  # something else close in front: start below it
                    out[k - a] = min(out[k - a], h[3] * 0.6)
            return out
        cage = link(name + "_cage", mesh_from(name + "_cage", v + vn * forked(fit, len(v))[:, None], t))
        cage.hide_render = ob.hide_render = True
        info.append(dict(name=name, c=c, tris=len(t), objects=[i["name"] for i in own]))
        log(name, len(t), "tris", len(own), "objects", sorted({short(i["name"]) for i in own})[:6])
    glow = [i for i in items if i["c"] == "glow"]
    if glow:
        n = np.cumsum([0] + [len(i["v"]) for i in glow])
        link("L_glow", mesh_from("L_glow", np.concatenate([i["v"] for i in glow]), np.concatenate([i["t"] + n[k] for k, i in enumerate(glow)]))).hide_render = True
    boxes = []
    if heavy["flame"]:
        v, t, _ = arrays(heavy["flame"].data)
        isl = islands(v, t)
        box = []
        for k in range(isl.max() + 1):
            p = v[t[isl == k].ravel()]
            box.append((p.min(0), p.max(0)))
        near = [(x, y) for x in range(len(box)) for y in range(x) if (box[x][0] - 0.02 < box[y][1]).all() and (box[y][0] - 0.02 < box[x][1]).all()]
        lab = labels(len(box), np.array([p[0] for p in near], int), np.array([p[1] for p in near], int)) if near else np.arange(len(box))
        for k in range(lab.max() + 1):
            ii = np.flatnonzero(lab == k)
            boxes.append((np.min([box[q][0] for q in ii], 0).tolist(), np.max([box[q][1] for q in ii], 0).tolist()))
    for o in sc.objects:
        if o.type == "VOLUME" and not o.hide_render:
            p = np.array([o.matrix_world @ Vector(c) for c in o.bound_box])
            lo, hi = p.min(0), p.max(0)
            for b in [b for b in boxes if (np.array(b[0]) < hi).all() and (np.array(b[1]) > lo).all()]:      # one picture for what burns together
                lo, hi = np.minimum(lo, b[0]), np.maximum(hi, b[1])
                boxes.remove(b)
            boxes.append((lo.tolist(), hi.tolist()))
    log("flames", len(boxes), [[round(float(h - lo), 2) for lo, h in zip(*b)] for b in boxes[:12]])
    (WORK / "prep.json").write_text(json.dumps(dict(cams=cams, groups=info, flames=boxes, feet=[[round(float(c), 2) for c in p] for p in feet])))
    bpy.ops.wm.save_as_mainfile(filepath=str(WORK / "prep.blend"), compress=False)
    log("PREP DONE")


DIRS = np.array([(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4), 0) for k in range(8)] + [(0, 0, 1), (0, 0, -1)])


def charts(v, t):
    """Cuts a mesh into few large patches, each facing roughly one of ten directions, and lays each flat along it.

    Blender's smart projection breaks a collapsed, knobbly surface into patches of two or three triangles, and then most of
    the atlas is margin. Here neighbours vote, so a patch keeps its direction across small bumps. Patches that fold over
    themselves (coils) are reported so that they can be cut finer.
    """
    _, nor, area = tri_geo(v, t)
    F = len(t)
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    ef = np.tile(np.arange(F), 3)
    el = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    per = np.bincount(ef, el, F)
    o = np.lexsort((e[:, 1], e[:, 0]))
    same = (e[o][1:] == e[o][:-1]).all(1)
    a, b, le = ef[o][:-1][same], ef[o][1:][same], el[o][:-1][same]
    A, B = np.r_[a, b], np.r_[b, a]
    w = np.r_[le, le] / np.maximum(per[A], 1e-12)
    dot = nor @ DIRS.T
    lab = dot.argmax(1)

    def vote(lab, pull, least):
        x = dot.copy()
        np.add.at(x, (A, lab[B]), w * pull)
        x[dot < least] -= 100
        return x.argmax(1)
    for _ in range(14):
        lab = vote(lab, 1.6, 0.38)
    for _ in range(4):                                                      # crumbs join the patch beside them
        cut = lab[a] == lab[b]
        ch = labels(F, a[cut], b[cut])
        crumb = (np.bincount(ch) < 5)[ch]
        lab = np.where(crumb, vote(lab, 6.0, 0.12), lab)
    cut = lab[a] == lab[b]
    ch = labels(F, a[cut], b[cut])
    side = np.stack([DIRS[:, 1] * -1, DIRS[:, 0], np.zeros(10)], 1)
    side[8:] = (1, 0, 0)
    up = np.cross(DIRS, side)
    P = v[t]                                                                # F, 3 corners, 3
    uv = np.stack([np.einsum("fkc,fc->fk", P, side[lab]), np.einsum("fkc,fc->fk", P, up[lab])], 2)
    deep = np.einsum("fkc,fc->fk", P, DIRS[lab])
    # folded over itself? set every patch apart and look along its direction for a second layer
    n = ch.max() + 1
    lo = np.full((n, 2), 1e9)
    for k in range(3):
        np.minimum.at(lo, ch, uv[:, k])
    wide = np.zeros(n)
    for k in range(3):
        np.maximum.at(wide, ch, uv[:, k, 0] - lo[ch, 0])
    start = np.cumsum(np.r_[0, wide[:-1] + 0.05])
    flat = np.stack([uv[:, :, 0] - lo[ch, 0][:, None] + start[ch][:, None], uv[:, :, 1] - lo[ch, 1][:, None], deep], 2)
    tree = BVHTree.FromPolygons(flat.reshape(-1, 3).tolist(), np.arange(F * 3).reshape(-1, 3).tolist())
    mid = flat.mean(1)
    up_, dn_ = Vector((0, 0, 1)), Vector((0, 0, -1))
    fold = np.zeros(n)
    for f in range(F):
        c = Vector(mid[f])
        if tree.ray_cast(c + up_ * 2e-4, up_)[0] is not None or tree.ray_cast(c + dn_ * 2e-4, dn_)[0] is not None:
            fold[ch[f]] += area[f]
    bad = (fold > 0.02 * np.bincount(ch, area))[ch]
    # lay every patch along its longest direction and cut what is longer than a few metres: one 15 m chain would otherwise
    # decide the scale of its whole atlas
    c2 = uv.mean(1)
    cnt = np.bincount(ch, area)
    m0 = np.stack([np.bincount(ch, area * c2[:, k]) / np.maximum(cnt, 1e-14) for k in (0, 1)], 1)
    d0 = c2 - m0[ch]
    xx, yy, xy = (np.bincount(ch, area * q) for q in (d0[:, 0] ** 2, d0[:, 1] ** 2, d0[:, 0] * d0[:, 1]))
    ang = 0.5 * np.arctan2(2 * xy, xx - yy)[ch]
    uv = uv - m0[ch][:, None]
    co, si = np.cos(ang)[:, None], np.sin(ang)[:, None]
    uv = np.stack([uv[:, :, 0] * co + uv[:, :, 1] * si, uv[:, :, 1] * co - uv[:, :, 0] * si], 2)
    cell = np.floor(uv.mean(1) / CFG.get("longest", 2.4) + 0.5).astype(int) + 500
    ch = np.unique(ch.astype(np.int64) * 1000000 + cell[:, 0] * 1000 + cell[:, 1], return_inverse=True)[1].reshape(-1)
    n = ch.max() + 1
    lo = np.full((n, 2), 1e9)
    for k in range(3):
        np.minimum.at(lo, ch, uv[:, k])
    uv = uv - lo[ch][:, None] + (np.random.default_rng(1).random((n, 2)) * 7)[ch][:, None]
    return uv, ch, bad


def unwrap(ob, face_scale):
    me = ob.data
    v, t, _ = arrays(me)
    uv3, fl, bad = charts(v, t)
    if bad.any():                                                           # the folded ones: Blender's finer cut
        ii = np.flatnonzero(bad)
        v2, t2 = compact(v, t[ii])
        tmp = link("_u", mesh_from("_u", v2, t2))
        bpy.ops.object.select_all(action="DESELECT")
        tmp.select_set(True)
        bpy.context.view_layer.objects.active = tmp
        tmp.data.uv_layers.new(name="bake")
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(CFG.get("angle", 66)), island_margin=0.0, area_weight=0.0, correct_aspect=False, scale_to_bounds=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        u = np.empty(len(t2) * 6, np.float32)
        tmp.data.uv_layers["bake"].uv.foreach_get("vector", u)
        u = u.reshape(-1, 2)
        key = np.stack([t2.ravel(), np.round(u[:, 0] * 1e5).astype(np.int64), np.round(u[:, 1] * 1e5).astype(np.int64)], 1)
        c3 = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1, 3)
        l2 = np.unique(labels(c3.max() + 1, np.r_[c3[:, 0], c3[:, 1]], np.r_[c3[:, 1], c3[:, 2]])[c3[:, 0]], return_inverse=True)[1].reshape(-1)
        q = u.reshape(-1, 3, 2)
        x, y = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
        flat = np.bincount(l2, np.abs(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]) / 2)
        q = q * np.sqrt(np.bincount(l2, tri_geo(v2, t2)[2]) / np.maximum(flat, 1e-14))[l2][:, None, None]      # back to metres
        uv3[ii] = q + (np.random.default_rng(2).random((l2.max() + 1, 2)) * 7)[l2][:, None]
        fl[ii] = l2 + fl.max() + 1
        fl = np.unique(fl, return_inverse=True)[1].reshape(-1)
        bpy.data.objects.remove(tmp)
    cnt = np.bincount(fl)
    s = np.bincount(fl, face_scale) / cnt
    uv3 = uv3 * s[fl][:, None, None]
    uv3 = uv3 + (np.random.default_rng(3).random((len(cnt), 2)) * 3)[fl][:, None]
    n = len(me.loops)
    me.uv_layers.new(name="bake")
    me.uv_layers["bake"].uv.foreach_set("vector", uv3.astype(np.float32).ravel())
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(udim_source="CLOSEST_UDIM", rotate=True, rotate_method="ANY" if len(cnt) < 4000 else "CARDINAL", scale=True,
                            margin_method="FRACTION", margin=CFG.get("margin", 0.0005), shape_method="CONCAVE" if len(cnt) < 3000 else "AABB")
    bpy.ops.object.mode_set(mode="OBJECT")
    uv2 = np.empty(n * 2, np.float32)
    me.uv_layers["bake"].uv.foreach_get("vector", uv2)
    q = uv2.reshape(-1, 3, 2)
    a, b = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    flat = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    area = tri_geo(v, t)[2]
    near = face_scale >= 0.8
    px = [math.sqrt(flat[m].sum() / max(area[m].sum(), 1e-9)) * 4096 if m.any() else 0 for m in (np.ones(len(t), bool), near)]
    log("  unwrap", ob.name, len(cnt), "patches (%d tris recut)," % bad.sum(), "fill %.2f," % flat.sum(), "px/m at 4096: mean %.0f, close by %.0f," % tuple(px), "range %.2f %.2f" % (uv2.min(), uv2.max()))


# ---------------------------------------------------------------------------------------------------------------------- bake
def bake():
    i, n = (int(x) for x in (argv[3] if len(argv) > 3 else "0/1").split("/"))
    P = json.loads((WORK / "prep.json").read_text())
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    cy = sc.cycles
    cy.device = "GPU"
    sc.render.use_compositing = False
    cy.samples = CFG.get("samples", 128)
    cy.use_adaptive_sampling = False
    cy.use_denoising = True
    cy.denoiser = "OPENIMAGEDENOISE"
    cy.denoising_use_gpu = True
    cy.denoising_prefilter = "ACCURATE"
    cy.sample_clamp_indirect = 4.0
    cy.sample_clamp_direct = CFG.get("clamp_direct", 20.0)
    cy.blur_glossy = 1.0
    cy.caustics_reflective = cy.caustics_refractive = False
    sc.render.use_persistent_data = True
    b = sc.render.bake
    b.use_pass_direct = b.use_pass_indirect = b.use_pass_color = b.use_pass_diffuse = b.use_pass_emit = b.use_pass_glossy = b.use_pass_transmission = True
    b.margin, b.margin_type, b.use_clear, b.target = 6, "EXTEND", True, "IMAGE_TEXTURES"
    size = CFG.get("size", 4096)
    for o in sc.objects:
        o.hide_render = o.name.startswith("L_")
    mat = bpy.data.materials.new("W_target")
    mat.use_nodes = True
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    mat.node_tree.nodes.active = node
    for g in [g for k, g in enumerate(P["groups"]) if k % n == i and not (PICS / (g["name"] + ".png")).exists() and re.search(CFG.get("only", "."), g["name"])]:
        t = time.time()
        low, hv = bpy.data.objects[g["name"]], bpy.data.objects["HEAVY_" + g["c"]]
        low.hide_render = False
        img = bpy.data.images.new("bake", size, size, alpha=True, float_buffer=True)
        node.image = img
        low.data.materials.clear()
        low.data.materials.append(mat)
        bpy.ops.object.select_all(action="DESELECT")
        hv.select_set(True)
        low.select_set(True)
        bpy.context.view_layer.objects.active = low
        bpy.ops.object.bake(type="COMBINED", use_selected_to_active=True, use_cage=True, cage_object=g["name"] + "_cage", margin=6, margin_type="EXTEND")
        low.hide_render = True
        px = np.empty(size * size * 4, np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(-1, 4)
        bad = ~np.isfinite(px).all(1)
        px[bad] = 0
        lum, on = px[:, :3].mean(1), px[:, 3] > 0
        log(g["name"], "baked", f"{time.time() - t:.0f}s", "covered %.2f" % on.mean(), "median %.4f" % (np.median(lum[on]) if on.any() else 0),
            "black %.4f" % ((lum < 1e-5) & on).mean(), "bad", int(bad.sum()))
        if on.mean() < 0.05 or (lum[on] < 1e-6).mean() > 0.9:               # the card had no room: Blender goes on with an empty picture
            log("NO ROOM on the card, nothing saved")
            sys.stdout.flush()
            os._exit(3)
        px[:, :3] *= CFG.get("gain", 1.0)
        px[:, 3] = 1
        img.pixels.foreach_set(px.ravel())
        img.update()
        s = sc.render.image_settings
        s.file_format, s.color_mode, s.color_depth = "PNG", "RGB", "8"
        part = PICS / (g["name"] + ".part.png")
        img.save_render(str(part), scene=sc)
        os.replace(part, PICS / (g["name"] + ".png"))
        bpy.data.images.remove(img)
    if i == 0 and P["flames"] and not (PICS / "flames.done").exists():
        flames(P["flames"])
    log("BAKE DONE", f"{i}/{n}")


def card(lo, hi):
    ext = np.array(hi) - np.array(lo)
    return max(ext[0], ext[1]) * 1.15 + 0.004, ext[2] * 1.1 + 0.004


def flames(boxes):
    """Each flame by itself on black, seen level from the middle of the room."""
    for o in sc.objects:
        o.hide_render = o.name != "HEAVY_flame" and o.type != "VOLUME"
    if sc.world and sc.world.node_tree:
        for nd in sc.world.node_tree.nodes:
            if nd.type == "BACKGROUND":
                for li in list(nd.inputs["Strength"].links):
                    sc.world.node_tree.links.remove(li)
                nd.inputs["Strength"].default_value = 0
    cam = link("W_cam", bpy.data.cameras.new("W_cam"))
    cam.data.type = "ORTHO"
    sc.camera = cam
    sc.cycles.samples = 48
    sc.render.resolution_percentage = 100
    for k, (lo, hi) in enumerate(boxes):
        w, h = card(lo, hi)
        lo, hi = Vector(lo), Vector(hi)
        mid, ext = (lo + hi) / 2, hi - lo
        d = Vector((mid.x, mid.y, 0))
        d = d.normalized() if d.length > 0.3 else Vector((0, 1, 0))
        r = max(ext.x, ext.y) + 0.05
        cam.matrix_world = Matrix.Translation(mid - d * r) @ d.to_track_quat("-Z", "Y").to_matrix().to_4x4()
        cam.data.clip_start, cam.data.clip_end, cam.data.ortho_scale = 0.001, r * 2, max(w, h)
        px = (128 if h < 0.15 else 384) / h
        sc.render.resolution_y, sc.render.resolution_x = max(16, round(px * h)), max(16, round(px * w))
        s = sc.render.image_settings
        s.file_format, s.color_mode = "PNG", "RGB"
        sc.render.filepath = str(PICS / f"flame_{k:02d}.png")
        bpy.ops.render.render(write_still=True)
    (PICS / "flames.done").write_text("ok")
    log("flames rendered", len(boxes))


# ---------------------------------------------------------------------------------------------------------------------- pack
def pack():
    P = json.loads((WORK / "prep.json").read_text())
    out = PICS / CFG["out"]
    keep = []

    def flat(name, path=None, colour=None):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        o, e = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeEmission")
        nt.links.new(e.outputs[0], o.inputs["Surface"])
        if path:
            tx = nt.nodes.new("ShaderNodeTexImage")
            tx.image = bpy.data.images.load(str(path))
            nt.links.new(tx.outputs["Color"], e.inputs["Color"])
        else:
            e.inputs["Color"].default_value = (*colour, 1)
        return m
    for g in P["groups"]:
        png = PICS / (g["name"] + ".png")
        if not png.exists():
            log("MISSING", png)
            continue
        ob = bpy.data.objects[g["name"]]
        ob.data.materials.clear()
        ob.data.materials.append(flat(("WALK_Pane_" if g["c"] == "clear" else "WALK_") + g["name"][2:], png))
        keep.append(ob)
    glow = bpy.data.objects.get("L_glow")
    if glow:
        v, t, _ = arrays(glow.data)
        _, fn, fa = tri_geo(v, t)
        vn = np.zeros((len(v), 3))
        for k in range(3):
            np.add.at(vn, t[:, k], fn * fa[:, None])
        v = v + vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None] * CFG.get("glow_fat", 0.003)      # thin wires vanish between pixels
        glow.data.vertices.foreach_set("co", v.astype(np.float32).ravel())
        glow.data.materials.clear()
        glow.data.materials.append(flat("WALK_Glow", None, CFG.get("glow_colour", [0.72, 0.84, 1.0])))
        keep.append(glow)
    for k, (lo, hi) in enumerate(P["flames"]):
        png = PICS / f"flame_{k:02d}.png"
        if not png.exists():
            continue
        w, h = card(lo, hi)
        mid = (np.array(lo) + np.array(hi)) / 2
        me = bpy.data.meshes.new(f"flame{k}")
        me.from_pydata([(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, 0, h), (-w / 2, 0, h)], [], [(0, 1, 2, 3)])
        me.uv_layers.new(name="bake").uv.foreach_set("vector", np.array([0, 0, 1, 0, 1, 1, 0, 1], np.float32))
        ob = link(f"WALK_FlameCard_{k:02d}", me)
        ob.location = (mid[0], mid[1], mid[2] - h / 2)
        me.materials.append(flat(f"WALK_FlameCard_{k:02d}", png))
        keep.append(ob)
    for o in list(sc.objects):
        if o not in keep:
            bpy.data.objects.remove(o)
    for o in keep:
        o.hide_render = False
        o.select_set(True)
    glb = str(out) + ".glb"
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True, export_apply=False, export_yup=True, export_normals=False,
                              export_image_format=CFG.get("image", "WEBP"), export_image_quality=CFG.get("quality", 84), export_animations=False,
                              export_cameras=False, export_lights=False)
    feet = np.array(P["feet"])
    spawns = []
    for c in CFG["spawns"]:
        s = P["cams"][c]
        gap = np.linalg.norm(feet[:, :2] - np.array(s["position"][:2]), axis=1).min()
        spawns.append(dict(name=c, **s))
        if gap > 0.3:
            log("NOTE spawn", c, "is %.2f m from a standing place" % gap)
    tris = sum(len(o.data.polygons) for o in keep)
    size = CFG.get("size", 4096)
    doc = dict(set=CFG["set"], preset=CFG["preset"], conditions=CFG["conditions"], sky=CFG["sky"], fog=CFG["fog"], rain=False, gain=1.0, wind=0.0,
               eye=EYE, body=True, rise=CFG.get("rise", 0.36), spawns=spawns, glb=Path(glb).name, objects=len(keep), triangles=tris,
               baked_megapixels=round(len(P["groups"]) * size * size / 1e6, 1))
    Path(str(out) + ".json").write_text(json.dumps(doc, indent=1))
    log("PACK DONE", Path(glb).name, round(os.path.getsize(glb) / 1e6, 1), "MB", tris, "tris", len(keep), "objects")


{"prep": prep, "bake": bake, "pack": pack}[STAGE]()
