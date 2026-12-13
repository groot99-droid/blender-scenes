"""cellar2.bones: the human remains on the crypt's south ledges, from two sculpted props (props/crypt_skull.glb, crypt_bones.glb).

build(col, spec) replaces the older code-made piles of cellar2/tombs.py (BonesC, BonesD and the two rags under them) when that part
has been built before this one. The props are darkened and dirtied here so that they belong to the damp crypt.
"""
import math

import bpy
import numpy as np

PRE = "CELLAR2_Bones_"
TOP = 0.62                                               # top of the stone ledges
LIGHTS = []
TEST_VIEWS = [
    ((38.75, -2.25, 1.12), (38.62, -3.05, 0.74), 45),     # 0 skull
    ((41.75, -2.05, 1.35), (41.78, -3.15, 0.68), 35),     # 1 the heap
    ((41.45, -2.55, 0.98), (41.75, -3.15, 0.70), 50),     # 2 heap, close
    ((40.0, -1.1, 1.65), (40.1, -3.2, 0.75), 22),         # 3 both ledges
    ((37.75, -2.45, 0.95), (37.95, -3.0, 0.68), 50),      # 4 the loose jaw
]


def islands(me):
    """Label per vertex of the connected pieces, welding the seams a GLB splits."""
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    _, w = np.unique(np.round(co.reshape(-1, 3), 5), axis=0, return_inverse=True)
    w = w.ravel()
    ed = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", ed)
    a, b = w[ed[0::2]], w[ed[1::2]]
    lab = np.arange(w.max() + 1)
    while True:
        m = np.minimum(lab[a], lab[b])
        new = lab.copy()
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        new = new[new]
        if (new == lab).all():
            return lab[w], co.reshape(-1, 3)
        lab = new


def keep(me, mask):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v, k in zip(bm.verts, mask) if not k], context="VERTS")
    bm.to_mesh(me)
    bm.free()


def dirty(mat, name, tone, grime=0.92):
    """A copy of the prop's material, darkened by `tone`, with dirt in the hollows and dust on what faces up."""
    m = mat.copy()
    m.name = name
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    inp = bsdf.inputs["Base Color"]
    src = inp.links[0].from_socket if inp.links else None

    def mix(kind, fac, a, b):
        n = nt.nodes.new("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", kind
        for s, v in ((n.inputs[0], fac), (n.inputs[6], a), (n.inputs[7], b)):
            if isinstance(v, bpy.types.NodeSocket):
                nt.links.new(v, s)
            elif v is not None:
                s.default_value = (*v, 1.0) if isinstance(v, tuple) else v
        return n.outputs[2]

    def ramp(v, p0, p1):
        n = nt.nodes.new("ShaderNodeMapRange")
        nt.links.new(v, n.inputs[0])
        n.inputs[1].default_value, n.inputs[2].default_value = p0, p1
        return n.outputs[0]

    def times(a, b):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = "MULTIPLY"
        for s, v in ((n.inputs[0], a), (n.inputs[1], b)):
            if isinstance(v, bpy.types.NodeSocket):
                nt.links.new(v, s)
            else:
                s.default_value = v
        return n.outputs[0]
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples, ao.inputs["Distance"].default_value = 16, 0.07
    hollow = ramp(ao.outputs["AO"], 0.97, 0.45)
    tc = nt.nodes.new("ShaderNodeNewGeometry")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = 14.0, 6.0
    nt.links.new(tc.outputs["Position"], nz.inputs["Vector"])
    patch = ramp(nz.outputs["Factor"] if "Factor" in nz.outputs else nz.outputs[0], 0.36, 0.56)
    c = mix("MULTIPLY", 1.0, src if src else (0.5, 0.45, 0.36), tone)
    c = mix("MULTIPLY", times(patch, 0.85), c, (0.42, 0.36, 0.29))
    c = mix("MIX", times(hollow, grime), c, (0.018, 0.014, 0.010))
    up = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Normal"], up.inputs[0])
    c = mix("MIX", times(ramp(up.outputs[2], 0.55, 1.0), 0.35), c, (0.10, 0.092, 0.08))
    nt.links.new(c, inp)
    r = bsdf.inputs["Roughness"]
    for lk in list(r.links):
        nt.links.remove(lk)
    r.default_value = 0.86
    return m


def lone_skull(col, name, at, rz, tone=(0.25, 0.225, 0.18)):
    """Just the skull (without the spare jaw) standing on `at`, for other sets to use. Faces -y at rz = 0."""
    import kit
    ob = kit.prop("crypt_skull.glb", name, at, rz, 0.335, col)
    ob.data = ob.data.copy()
    lab, co = islands(ob.data)
    ids, cnt = np.unique(lab, return_counts=True)
    order = ids[np.argsort(-cnt)]
    mid = [(co[lab == i].max(0) + co[lab == i].min(0))[:2] / 2 for i in order[:2]]
    near = np.linalg.norm(co[:, :2] - mid[1], axis=1) < np.linalg.norm(co[:, :2] - mid[0], axis=1)
    keep(ob.data, ~np.isin(lab, np.unique(lab[near & (lab != order[0])])))
    c = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", c)
    c = c.reshape(-1, 3)
    c -= np.array([*(c.max(0) + c.min(0))[:2] / 2, c[:, 2].min()], np.float32)
    ob.data.vertices.foreach_set("co", c.ravel())
    ob.data.update()
    for k, sl in enumerate(ob.data.materials):
        ob.data.materials[k] = dirty(sl, f"MAT_{name}_{k}", tone)
    return ob


def build(col, spec):
    import kit
    gone = [o for o in bpy.data.objects if o.name.startswith(("CELLAR2_Tombs_BonesC", "CELLAR2_Tombs_BonesD"))]
    for o in gone:
        bpy.data.objects.remove(o, do_unlink=True)
    rags = bpy.data.objects.get("CELLAR2_Tombs_Rags")     # the old card-like rags: the bone heap and the oak coffin have shrouds of their own
    if rags:
        bpy.data.objects.remove(rags, do_unlink=True)
    # the skull, and the spare jaw that came with it
    sk = kit.prop("crypt_skull.glb", PRE + "Skull", (38.62, -3.04, TOP), math.pi - 0.45, 0.335, col)
    sk.data = sk.data.copy()
    lab, co = islands(sk.data)
    ids, cnt = np.unique(lab, return_counts=True)
    big = [i for i in ids[np.argsort(-cnt)] if (lab == i).sum() > 0.04 * len(lab)]
    for i in big:
        p = co[lab == i]
        print("PART STATS skull piece", int((lab == i).sum()), "size", np.round(p.max(0) - p.min(0), 3), "centre", np.round((p.max(0) + p.min(0)) / 2, 3))
    cen = {i: (co[lab == i].max(0) + co[lab == i].min(0)) / 2 for i in big}
    main = big[0]
    spare = [i for i in big[1:] if np.linalg.norm((cen[i] - cen[main])[:2]) > 0.45 * np.ptp(co[lab == main][:, :2], axis=0).max()]
    if spare:
        s = spare[0]
        near = np.linalg.norm(co[:, :2] - cen[s][:2], axis=1) < np.linalg.norm(co[:, :2] - cen[main][:2], axis=1)
        other = np.isin(lab, np.unique(lab[near & (lab != main)]))
        jaw = sk.copy()
        jaw.data = sk.data.copy()
        jaw.name = PRE + "Jaw"
        col.objects.link(jaw)
        keep(jaw.data, other)
        keep(sk.data, ~other)
        for ob, at, rz in ((jaw, (37.98, -3.0, TOP), 2.5), (sk, (38.62, -3.04, TOP), math.pi - 0.45)):
            c = np.empty(len(ob.data.vertices) * 3, np.float32)
            ob.data.vertices.foreach_get("co", c)
            c = c.reshape(-1, 3)
            c -= np.array([*(c.max(0) + c.min(0))[:2] / 2, c[:, 2].min()], np.float32)
            ob.data.vertices.foreach_set("co", c.ravel())
            ob.data.update()
            ob.location, ob.rotation_euler = (at[0], at[1], at[2] - 0.0015), (0, 0, rz)
    else:
        print("PART STATS the spare jaw was not found as a separate piece")
    heap = kit.prop("crypt_bones.glb", PRE + "Heap", (41.78, -3.16, TOP - 0.006), math.pi + 0.12, 1.0, col)
    heap.data = heap.data.copy()
    for ob, tone in ((o, t) for o, t in ((sk, (0.25, 0.225, 0.18)), (bpy.data.objects.get(PRE + "Jaw"), (0.21, 0.185, 0.145)), (heap, (0.235, 0.21, 0.17))) if o):
        for k, sl in enumerate(ob.data.materials):
            ob.data.materials[k] = dirty(sl, f"MAT_cellar2_bones_{ob.name.rsplit('_', 1)[1]}_{k}", tone)
        print("PART STATS", ob.name, "tris", sum(len(p.vertices) - 2 for p in ob.data.polygons), "dims", [round(v, 3) for v in ob.dimensions])
