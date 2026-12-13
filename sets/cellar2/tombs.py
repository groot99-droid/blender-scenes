"""cellar2 tombs: two chest tombs with effigies, the coffin ledges of the crypt, the marble dissection slab, bucket and charts.

build(col, spec) is deterministic.  Everything is modelled in code: lofts (swept sections), height fields (carved relief),
icospheres with displacement (faces, skulls) and the setkit blocks/ashlar for plain masonry.
"""
import math
import random
import numpy as np
import bpy
import bmesh
from mathutils import Matrix
from setkit import core, mats, stone, timber, metal

PRE = "CELLAR2_Tombs_"
MP = "MAT_cellar2_tombs_"
FL = -0.008
TEST_ROOMS = ("dissect", "crypt")
SLABX, SLABY, SLABTOP, SLABL, SLABW = 19.5, 0.0, 0.92, 2.7, 1.24
LEDGES = ((37.6, 1), (40.2, 1), (37.6, -1), (40.2, -1))
LTOP = 0.62

TEST_VIEWS = [
    ((44.6, -2.4, 1.9), (37.5, 0.8, 0.7), 18),            # 0 Crypt camera
    ((21.6, -2.2, 1.45), (19.3, 0.1, 1.05), 28),          # 1 Slab camera
    ((42.2, -0.45, 1.55), (41.85, 1.5, 0.95), 24),        # 2 medium, knight tomb
    ((39.6, 0.45, 1.55), (39.35, -1.5, 0.95), 24),        # 3 medium, lady tomb
    ((42.65, 1.15, 1.95), (42.675, 1.5, 1.12), 50),       # 4 knight face
    ((42.3, 1.1, 1.95), (42.35, 1.5, 1.16), 50),          # 5 knight hands
    ((40.2, -1.15, 1.95), (40.175, -1.5, 1.14), 50),      # 6 lady face
    ((39.9, 0.5, 1.95), (38.8, 3.2, 0.8), 24),            # 7 ledges north west
    ((41.4, -1.5, 1.9), (41.3, -3.3, 0.8), 22),           # 8 ledge south east, slab, bones
    ((17.5, -0.75, 1.3), (18.4, 0.25, 0.8), 32),          # 9 slab drain end
    ((20.2, -1.0, 1.25), (20.6, 0.0, 0.95), 35),          # 10 pillow block end
    ((22.4, 3.2, 1.9), (22.0, 5.0, 1.8), 24),             # 11 charts
    ((41.85, 0.55, 2.2), (41.85, 1.5, 0.95), 32),         # 12 knight whole from above
    ((39.35, -0.55, 2.2), (39.35, -1.5, 0.95), 32),       # 13 lady whole from above
    ((39.6, -1.2, 1.7), (39.35, -1.5, 0.95), 40),         # 14 lady hands and gown folds
    ((40.9, 0.9, 1.7), (41.2, 1.5, 0.95), 35),            # 15 knight legs and hound
    ((41.75, -2.35, 1.0), (41.75, -3.05, 0.64), 35),      # 16 bones on the ledge, 0.7 m away
    ((40.75, -2.3, 1.25), (40.75, -3.35, 1.1), 35),       # 17 the lettering, 1 m away
    ((39.0, -2.15, 0.95), (38.9, -2.9, 0.68), 35),        # 18 skull and bones on the north ledge
    ((40.4, -2.45, 0.95), (40.4, -3.15, 0.63), 50),       # 19 the fragments below the slab's corner
    ((40.75, 2.1, 1.78), (41.2, 3.12, 0.76), 30),         # 20 oak coffin, 1.5 m away
    ((41.15, 2.5, 1.14), (41.12, 3.06, 0.80), 35),        # 21 oak coffin, the break, 0.6 m away
    ((22.35, 3.35, 1.85), (22.0, 5.0, 1.78), 24),         # 22 charts: the middle one and its neighbours
]

# ----------------------------------------------------------------------------------------------------------- numerics


def ss(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def gau(a, b, a0, b0, sa, sb=None):
    sb = sa if sb is None else sb
    return np.exp(-(((a - a0) / sa) ** 2 + ((b - b0) / sb) ** 2))


def _hash(ix, iy, iz, seed):
    n = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ ((seed * 2654435761) & 0xFFFFFFFF)
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return (n & 0xFFFF) / 65535.0


def vnoise(P, f, seed=0):
    x = np.asarray(P, float) * f
    i = np.floor(x)
    fr = x - i
    i = i.astype(np.int64)
    fr = fr * fr * (3 - 2 * fr)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1]) * (fr[:, 2] if dz else 1 - fr[:, 2])
                out = out + w * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out


def fbm(P, f, seed=0, octs=3):
    s, a, t = 0.0, 0.5, 0.0
    for o in range(octs):
        s = s + a * vnoise(P, f * 2 ** o, seed + o * 17)
        t += a
        a *= 0.5
    return s / t


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def rotm(axis, ang):
    a = unit(axis)
    c, s = math.cos(ang), math.sin(ang)
    x, y, z = a
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


# ----------------------------------------------------------------------------------------------------------- mesh accumulation
class Acc:
    def __init__(s):
        s.V, s.Q, s.T, s.n = [], [], [], 0

    def add(s, V, Q=None, T=None):
        V = np.asarray(V, float)
        s.V.append(V)
        if Q is not None and len(Q):
            s.Q.append(np.asarray(Q, np.int64) + s.n)
        if T is not None and len(T):
            s.T.append(np.asarray(T, np.int64) + s.n)
        s.n += len(V)

    def arrays(s):
        return (np.concatenate(s.V), np.concatenate(s.Q) if s.Q else np.zeros((0, 4), np.int64),
                np.concatenate(s.T) if s.T else np.zeros((0, 3), np.int64))

    def __len__(s):
        return s.n


def make(col, name, acc, mat, attr=None, recalc=True, smooth=True, uv_axis=None, extra_mats=(), solid=None, disp=None):
    V, Q, T = acc.arrays() if isinstance(acc, Acc) else acc
    V = np.asarray(V, np.float32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    loops = np.concatenate([Q.ravel(), T.ravel()]).astype(np.int32)
    sizes = np.concatenate([np.full(len(Q), 4), np.full(len(T), 3)]).astype(np.int32)
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops)
    me.polygons.add(len(sizes))
    me.polygons.foreach_set("loop_start", np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int32))
    me.update(calc_edges=True)
    me.validate(verbose=False)
    if recalc:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
    if disp is not None:
        a1, a2, ck, sd = disp
        me.update()
        P = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", P)
        P = P.reshape(-1, 3)
        N = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("normal", N)
        N = N.reshape(-1, 3)
        d = a1 * 2 * (fbm(P, 7.0, sd, 3) - 0.5) + a2 * 2 * (fbm(P, 38.0, sd + 3, 2) - 0.5) - ck * np.exp(-(((fbm(P, 5.5, sd + 9, 3) - 0.5) / 0.012) ** 2)) - 0.0022 * ss((fbm(P, 70.0, sd + 5, 2) - 0.64) * 9)
        P = P + N * d[:, None].astype(np.float32)
        me.vertices.foreach_set("co", P.ravel())
        me.update()
    if smooth:
        me.shade_smooth()
    me.materials.append(mat)
    for m in extra_mats:
        me.materials.append(m)
    if uv_axis is not None:
        ax = unit(uv_axis)
        pe = unit(np.cross(ax, (0.0, 0.0, 1.0)) if abs(ax[2]) < 0.9 else np.cross(ax, (1.0, 0.0, 0.0)))
        idx = np.array([l.vertex_index for l in me.loops], np.int32)
        P = np.array([v.co[:] for v in me.vertices], np.float32)[idx]
        uv = np.stack([P @ ax, P @ pe], 1).astype(np.float32)
        me.uv_layers.new(name="h2uv").data.foreach_set("uv", uv.ravel())
    if attr is not None:
        P = np.array([v.co[:] for v in me.vertices], np.float32)
        N = np.array([v.normal[:] for v in me.vertices], np.float32)
        for k, A in attr(P, N).items():
            ca = me.color_attributes.new(k, "FLOAT_COLOR", "POINT")
            ca.data.foreach_set("color", np.asarray(A, np.float32).ravel())
    ob = core.link(col, name, me)
    if solid:
        m = ob.modifiers.new("Solid", "SOLIDIFY")
        m.thickness, m.offset = solid, -1
    return ob


_ST = {}


def stainfn():
    if "f" not in _ST:
        _ST["f"] = stone.stains(soot=0.12, damp=0.9, damp_floor=0.8, streaks=0.35, grime=0.5, seed=5)
    return _ST["f"]


def stone_attr(seed, tone=0.5, dust=0.35):
    def f(P, N):
        s, d = stainfn()(P.astype(float))
        up = np.clip(N[:, 2], 0, 1)
        n = fbm(P, 9.0, seed, 3)
        A = np.zeros((len(P), 4), np.float32)
        A[:, 0] = tone + 0.2 * (n - 0.5)
        A[:, 1] = np.clip(s * 0.5 + dust * up ** 2, 0, 1)
        A[:, 2] = d
        A[:, 3] = np.clip(0.3 + 0.6 * fbm(P, 23.0, seed + 1, 2), 0, 1)
        return {"h2m": A}
    return f


# ----------------------------------------------------------------------------------------------------------- shapes
_ICO = {}


def ico(subd):
    if subd not in _ICO:
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=subd, radius=1.0)
        V = np.array([v.co[:] for v in bm.verts], float)
        T = np.array([[v.index for v in f.verts] for f in bm.faces], np.int64)
        bm.free()
        _ICO[subd] = (V, T)
    return _ICO[subd]


def ellipsoid(c, ax, subd=2, rot=None):
    V, T = ico(subd)
    P = V * np.asarray(ax, float)
    if rot is not None:
        P = P @ np.asarray(rot, float).T
    return P + np.asarray(c, float), None, T


def spline(K, step):
    K = np.asarray(K, float)
    k = len(K)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K[:, :3], axis=0), axis=1))]
    if d[-1] < 1e-9:
        d = np.arange(k, dtype=float)
    m = np.zeros_like(K)
    if k == 2:
        m[:] = (K[1] - K[0]) / (d[1] - d[0])
    else:
        m[1:-1] = (K[2:] - K[:-2]) / (d[2:] - d[:-2])[:, None]
        m[0] = (K[1] - K[0]) / (d[1] - d[0])
        m[-1] = (K[-1] - K[-2]) / (d[-1] - d[-2])
    n = max(4, int(d[-1] / step) + 1)
    s = np.linspace(0, d[-1], n)
    i = np.clip(np.searchsorted(d, s, side="right") - 1, 0, k - 2)
    h = (d[i + 1] - d[i])[:, None]
    t = ((s - d[i])[:, None]) / h
    h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    return h00 * K[i] + h10 * h * m[i] + h01 * K[i + 1] + h11 * h * m[i + 1]


def loft(P, rw, rh, sides=16, up=(0, 0, 1), step=0.012, sq=2.0, twist=0.0, mod=None, caps=(True, True)):
    P = np.asarray(P, float)
    k = len(P)
    K = np.column_stack([P, np.broadcast_to(rw, (k,)), np.broadcast_to(rh, (k,)), np.broadcast_to(twist, (k,))])
    S = spline(K, step)
    C, w, h, tw = S[:, :3], np.maximum(S[:, 3], 0.002), np.maximum(S[:, 4], 0.002), S[:, 5]
    n = len(C)
    T = np.gradient(C, axis=0)
    T = T / (np.linalg.norm(T, axis=1)[:, None] + 1e-12)
    up = np.asarray(up, float)
    B = np.cross(T, up)
    bad = np.linalg.norm(B, axis=1) < 1e-2
    if bad.any():
        B[bad] = np.cross(T[bad], (1.0, 0.0, 0.0))
    B = unit(B)
    A = np.cross(B, T)
    th = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ang = th[None, :] + tw[:, None]
    ct, st = np.cos(ang), np.sin(ang)
    ex = 2.0 / sq
    cx_ = np.sign(ct) * np.abs(ct) ** ex
    sy = np.sign(st) * np.abs(st) ** ex
    f = 1.0 if mod is None else mod(np.linspace(0, 1, n)[:, None], ang)
    ring = C[:, None, :] + (w[:, None] * cx_ * f)[..., None] * B[:, None, :] + (h[:, None] * sy * f)[..., None] * A[:, None, :]
    V = ring.reshape(-1, 3)
    i = np.arange(n - 1)[:, None]
    j = np.arange(sides)[None, :]
    Q = np.stack([i * sides + j, (i + 1) * sides + j, (i + 1) * sides + (j + 1) % sides, i * sides + (j + 1) % sides], -1).reshape(-1, 4)
    Tr = []
    extra = []
    for end, flag in ((0, caps[0]), (n - 1, caps[1])):
        if flag:
            ci = len(V) + len(extra)
            extra.append(C[end])
            for jj in range(sides):
                Tr.append([end * sides + jj, end * sides + (jj + 1) % sides, ci])
    if extra:
        V = np.vstack([V, np.array(extra)])
    return V, Q, np.array(Tr, np.int64).reshape(-1, 3)


def lap(V, Q, T, iters=2, lam=0.4, mask=None):
    E = []
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        if len(Q):
            E.append(np.stack([Q[:, a], Q[:, b]], 1))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        if len(T):
            E.append(np.stack([T[:, a], T[:, b]], 1))
    E = np.concatenate(E)
    E = np.concatenate([E, E[:, ::-1]])
    deg = np.bincount(E[:, 0], minlength=len(V)).astype(float)[:, None] + 1e-9
    for _ in range(iters):
        S = np.zeros_like(V)
        np.add.at(S, E[:, 0], V[E[:, 1]])
        newV = V + lam * (S / deg - V)
        V = newV if mask is None else V + (newV - V) * mask[:, None]
    return V


def hfield(O, U, Vv, N, us, vs, H):
    O, U, Vv, N = (np.asarray(a, float) for a in (O, U, Vv, N))
    nu, nv = len(us), len(vs)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    V = O + uu[..., None] * U + vv[..., None] * Vv + H[..., None] * N
    idx = np.arange(nu * nv).reshape(nu, nv)
    Q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    if np.dot(np.cross(U, Vv), N) < 0:
        Q = Q[:, ::-1]
    return V.reshape(-1, 3), Q, None


def superell(c, half, e1=0.3, e2=0.3, n=(14, 24), rot=None):
    a, b, cz = half
    eta = np.linspace(-np.pi / 2, np.pi / 2, n[0])
    om = np.linspace(-np.pi, np.pi, n[1], endpoint=False)

    def C(t, m):
        return np.sign(np.cos(t)) * np.abs(np.cos(t)) ** m

    def S(t, m):
        return np.sign(np.sin(t)) * np.abs(np.sin(t)) ** m
    E, O = np.meshgrid(eta, om, indexing="ij")
    P = np.stack([a * C(E, e1) * C(O, e2), b * C(E, e1) * S(O, e2), cz * S(E, e1)], -1).reshape(-1, 3)
    i = np.arange(n[0] - 1)[:, None]
    j = np.arange(n[1])[None, :]
    Q = np.stack([i * n[1] + j, (i + 1) * n[1] + j, (i + 1) * n[1] + (j + 1) % n[1], i * n[1] + (j + 1) % n[1]], -1).reshape(-1, 4)
    if rot is not None:
        P = P @ np.asarray(rot, float).T
    return P + np.asarray(c, float), Q, None


def xf(part, fn, flip=False):
    V, Q, T = part
    if flip:
        Q = None if Q is None else np.asarray(Q)[:, ::-1]
        T = None if T is None else np.asarray(T)[:, ::-1]
    return fn(np.asarray(V, float)), Q, T


# ----------------------------------------------------------------------------------------------------------- materials
def _mat(name):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m, False
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, True


def _set(b, k, v):
    try:
        b.inputs[k].default_value = v
    except Exception:
        pass


def _ramp(nt, stops, src=None):
    r = nt.nodes.new("ShaderNodeValToRGB")
    el = r.color_ramp.elements
    while len(el) < len(stops):
        el.new(0.5)
    for e, (p, c) in zip(el, stops):
        e.position = p
        e.color = (*c, 1.0)
    if src is not None:
        nt.links.new(src, r.inputs["Fac"])
    return r


def _noise(nt, scale, detail=6.0, rough=0.55, vec=None, w=0.0):
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    if vec is not None:
        nt.links.new(vec, n.inputs["Vector"])
    return n


def _objcoord(nt):
    return nt.nodes.new("ShaderNodeTexCoord").outputs["Object"]


def _bump(nt, height, strength, dist=0.01):
    b = nt.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = strength
    b.inputs["Distance"].default_value = dist
    nt.links.new(height, b.inputs["Height"])
    return b.outputs["Normal"]


def _mix(nt, fac, a, b):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    n.blend_type = "MIX"
    if isinstance(fac, (int, float)):
        n.inputs[0].default_value = fac
    else:
        nt.links.new(fac, n.inputs[0])
    for idx, v in ((6, a), (7, b)):
        if isinstance(v, tuple):
            n.inputs[idx].default_value = (*v, 1.0)
        else:
            nt.links.new(v, n.inputs[idx])
    return n.outputs[2]


def _attr_node(nt, name):
    a = nt.nodes.new("ShaderNodeAttribute")
    a.attribute_name = name
    return a


def _sep(nt, src):
    s = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(src, s.inputs[0])
    return s


def _math(nt, op, a, b=None, clamp=False):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    for k, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[k].default_value = v
        else:
            nt.links.new(v, n.inputs[k])
    return n.outputs[0]


def mat_lead():
    m, new = _mat(MP + "lead")
    if new:
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        oc = _objcoord(nt)
        n1 = _noise(nt, 22, 8, 0.6, oc)
        n2 = _noise(nt, 3.0, 5, 0.5, oc)
        bl = _ramp(nt, [(0.56, (0.0, 0.0, 0.0)), (0.8, (0.75, 0.75, 0.75))], n2.outputs["Fac"])
        base = _ramp(nt, [(0.3, (0.035, 0.037, 0.042)), (0.7, (0.11, 0.11, 0.12))], n1.outputs["Fac"])
        col = _mix(nt, bl.outputs["Color"], base.outputs["Color"], (0.3, 0.31, 0.27))
        nt.links.new(col, b.inputs["Base Color"])
        inv = _ramp(nt, [(0.0, (0.85, 0.85, 0.85)), (1.0, (0.1, 0.1, 0.1))], bl.outputs["Color"])
        nt.links.new(inv.outputs["Color"], b.inputs["Metallic"])
        rr = _ramp(nt, [(0.0, (0.38, 0.38, 0.38)), (1.0, (0.85, 0.85, 0.85))], bl.outputs["Color"])
        nt.links.new(rr.outputs["Color"], b.inputs["Roughness"])
        nt.links.new(_bump(nt, n1.outputs["Fac"], 0.35, 0.004), b.inputs["Normal"])
    return m


def mat_bone():
    return mat_skeleton()


def mat_rag():
    """Thin rotted linen, dusty brown-grey, mottled with damp stains, with a faint weave and a soft sheen."""
    m, new = _mat(MP + "rag")
    if new:
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        oc = _objcoord(nt)
        n1 = _noise(nt, 150, 3, 0.7, oc)
        n2 = _noise(nt, 16, 5, 0.55, oc)
        n3 = _noise(nt, 3.2, 6, 0.6, oc)
        chk = nt.nodes.new("ShaderNodeTexChecker")
        chk.inputs["Scale"].default_value = 560.0
        nt.links.new(oc, chk.inputs["Vector"])
        base = _ramp(nt, [(0.25, (0.011, 0.009, 0.0065)), (0.55, (0.028, 0.023, 0.017)), (0.85, (0.06, 0.05, 0.036))], n2.outputs["Fac"])
        c = _mix(nt, _ramp(nt, [(0.42, (0, 0, 0)), (0.72, (1, 1, 1))], n3.outputs["Fac"]).outputs["Color"], base.outputs["Color"], (0.009, 0.0075, 0.0055))
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sepn = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geo.outputs["Normal"], sepn.inputs[0])
        dust = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", sepn.outputs[2], 0.4, True), 0.8, True)
        c = _mix(nt, _math(nt, "MULTIPLY", dust, 0.3), c, (0.09, 0.077, 0.058))
        wv = _math(nt, "ADD", 0.86, _math(nt, "MULTIPLY", chk.outputs["Fac"], 0.14))
        cw = nt.nodes.new("ShaderNodeMix")
        cw.data_type, cw.blend_type = "RGBA", "MULTIPLY"
        cw.inputs[0].default_value = 1.0
        nt.links.new(c, cw.inputs[6])
        wv_rgb = nt.nodes.new("ShaderNodeCombineColor")
        for k in range(3):
            nt.links.new(wv, wv_rgb.inputs[k])
        nt.links.new(wv_rgb.outputs[0], cw.inputs[7])
        nt.links.new(cw.outputs[2], b.inputs["Base Color"])
        _set(b, "Roughness", 0.93)
        _set(b, "Sheen Weight", 0.45)
        _set(b, "Sheen Roughness", 0.5)
        _set(b, "Sheen Tint", (0.4, 0.34, 0.25, 1.0))
        _set(b, "Specular IOR Level", 0.2)
        bp = _bump(nt, _math(nt, "ADD", _math(nt, "MULTIPLY", chk.outputs["Fac"], 0.5), _math(nt, "MULTIPLY", n1.outputs["Fac"], 0.5)), 0.35, 0.0006)
        nt.links.new(bp, b.inputs["Normal"])
    return m



def mat_web():
    m, new = _mat(MP + "web")
    if new:
        b = m.node_tree.nodes["Principled BSDF"]
        _set(b, "Base Color", (0.5, 0.5, 0.48, 1))
        _set(b, "Roughness", 0.5)
        _set(b, "Alpha", 0.28)
        try:
            m.surface_render_method = "DITHERED"
        except Exception:
            pass
    return m


def mat_marble(drain):
    m, new = _mat(MP + "marble")
    if new:
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        oc = _objcoord(nt)
        wv = nt.nodes.new("ShaderNodeTexWave")
        wv.wave_type, wv.bands_direction, wv.wave_profile = "BANDS", "DIAGONAL", "SAW"
        wv.inputs["Scale"].default_value = 2.1
        wv.inputs["Distortion"].default_value = 7.0
        wv.inputs["Detail"].default_value = 4.0
        wv.inputs["Detail Scale"].default_value = 1.6
        nt.links.new(oc, wv.inputs["Vector"])
        wv2 = nt.nodes.new("ShaderNodeTexWave")
        wv2.wave_type, wv2.bands_direction, wv2.wave_profile = "BANDS", "DIAGONAL", "SAW"
        wv2.inputs["Scale"].default_value = 6.3
        wv2.inputs["Distortion"].default_value = 9.0
        wv2.inputs["Detail"].default_value = 3.0
        nt.links.new(oc, wv2.inputs["Vector"])
        v1 = _ramp(nt, [(0.0, (0.0, 0.0, 0.0)), (0.03, (1.0, 1.0, 1.0)), (0.985, (1.0, 1.0, 1.0)), (1.0, (0.0, 0.0, 0.0))], wv.outputs["Color"])
        v2 = _ramp(nt, [(0.0, (0.0, 0.0, 0.0)), (0.015, (1.0, 1.0, 1.0)), (0.99, (1.0, 1.0, 1.0)), (1.0, (0.0, 0.0, 0.0))], wv2.outputs["Color"])
        cl = _noise(nt, 2.5, 5, 0.5, oc)
        cc = _ramp(nt, [(0.3, (0.03, 0.032, 0.036)), (0.7, (0.06, 0.059, 0.055))], cl.outputs["Fac"])
        c1 = _mix(nt, v1.outputs["Color"], (0.01, 0.01, 0.012), cc.outputs["Color"])
        c1 = _mix(nt, v2.outputs["Color"], (0.02, 0.02, 0.022), c1)
        sp = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(oc, sp.inputs["Vector"])
        dist = nt.nodes.new("ShaderNodeVectorMath")
        dist.operation = "DISTANCE"
        nt.links.new(oc, dist.inputs[0])
        dist.inputs[1].default_value = drain
        nA = _noise(nt, 3.0, 5, 0.6, oc)
        nB = _noise(nt, 9.0, 5, 0.6, oc)
        nC = _noise(nt, 1.6, 4, 0.5, oc)
        near = _ramp(nt, [(0.0, (1, 1, 1)), (0.85, (0, 0, 0))], dist.outputs["Value"])
        pat = _ramp(nt, [(0.45, (0, 0, 0)), (0.62, (1, 1, 1))], nA.outputs["Fac"])
        gm = nt.nodes.new("ShaderNodeNewGeometry")
        cav = _ramp(nt, [(0.38, (1, 1, 1)), (0.5, (0, 0, 0))], gm.outputs["Pointiness"])
        bl1 = nt.nodes.new("ShaderNodeMath")
        bl1.operation = "MULTIPLY"
        nt.links.new(near.outputs["Color"], bl1.inputs[0])
        nt.links.new(pat.outputs["Color"], bl1.inputs[1])
        bl2 = nt.nodes.new("ShaderNodeMath")
        bl2.operation = "MAXIMUM"
        nt.links.new(bl1.outputs["Value"], bl2.inputs[0])
        nt.links.new(cav.outputs["Color"], bl2.inputs[1])
        blood = nt.nodes.new("ShaderNodeMath")
        blood.operation = "MULTIPLY"
        nt.links.new(bl2.outputs["Value"], blood.inputs[0])
        blood.inputs[1].default_value = 0.7
        lime = _ramp(nt, [(0.6, (0, 0, 0)), (0.72, (0.9, 0.9, 0.9))], nB.outputs["Fac"])
        limeR = _ramp(nt, [(0.0, (1, 1, 1)), (0.35, (0, 0, 0))], dist.outputs["Value"])
        lm = nt.nodes.new("ShaderNodeMath")
        lm.operation = "MAXIMUM"
        nt.links.new(lime.outputs["Color"], lm.inputs[0])
        nt.links.new(limeR.outputs["Color"], lm.inputs[1])
        side = _ramp(nt, [(0.888, (1, 1, 1)), (0.915, (0, 0, 0))], sp.outputs["Z"])
        gr = _ramp(nt, [(0.35, (0, 0, 0)), (0.7, (1, 1, 1))], nC.outputs["Fac"])
        grm = nt.nodes.new("ShaderNodeMath")
        grm.operation = "MAXIMUM"
        nt.links.new(side.outputs["Color"], grm.inputs[0])
        nt.links.new(gr.outputs["Color"], grm.inputs[1])
        c2 = _mix(nt, lm.outputs["Value"], c1, (0.2, 0.19, 0.15))
        c2 = _mix(nt, grm.outputs["Value"], c2, (0.018, 0.016, 0.011))
        c2 = _mix(nt, blood.outputs["Value"], c2, (0.022, 0.006, 0.004))
        nt.links.new(c2, b.inputs["Base Color"])
        rg = _ramp(nt, [(0.0, (0.55, 0.55, 0.55)), (1.0, (0.3, 0.3, 0.3))], blood.outputs["Value"])
        nt.links.new(rg.outputs["Color"], b.inputs["Roughness"])
        _set(b, "Specular IOR Level", 0.25)
        n1 = _noise(nt, 60, 6, 0.6, oc)
        nt.links.new(_bump(nt, n1.outputs["Fac"], 0.05, 0.002), b.inputs["Normal"])
    return m


def mat_paper(img):
    """Old rag paper: the drawing and its stains from the image, cockled and fibrous, a little light coming through."""
    m, new = _mat(MP + "paper_" + img.name)
    if new:
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        it = nt.nodes.new("ShaderNodeTexImage")
        it.image = img
        nt.links.new(it.outputs["Color"], b.inputs["Base Color"])
        _set(b, "Roughness", 0.88)
        _set(b, "Specular IOR Level", 0.25)
        oc = _objcoord(nt)
        n1 = _noise(nt, 520, 4, 0.7, oc).outputs["Fac"]
        n2 = _noise(nt, 38, 5, 0.55, oc).outputs["Fac"]
        nt.links.new(_bump(nt, _math(nt, "ADD", _math(nt, "MULTIPLY", n1, 0.10), n2), 0.45, 0.0022), b.inputs["Normal"])
    return m


def mat_oakrot():
    """Very old dry oak. Needs the board attributes: uv map h2uv (metres along and across the grain) and the point colour "cof"
    (R tone of the board, G rot and end grain, B iron stain, A depth of the weathering)."""
    m, new = _mat(MP + "rotted_oak")
    if new:
        nt = m.node_tree
        L = nt.links.new
        b = nt.nodes["Principled BSDF"]
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = "h2uv"
        at = _attr_node(nt, "cof")
        s = _sep(nt, at.outputs["Color"])
        tone, rot_, iron, cav = s.outputs[0], s.outputs[1], s.outputs[2], at.outputs["Alpha"]

        def stretched(su, sv, detail, rough, dist=0.0):
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (su, sv, 1.0)
            L(uv.outputs[0], mp.inputs["Vector"])
            n = _noise(nt, 1.0, detail, rough, mp.outputs[0])
            n.inputs["Distortion"].default_value = dist
            return n.outputs["Fac"]
        fine = stretched(9.0, 620.0, 5, 0.65)
        grain = stretched(3.2, 170.0, 6, 0.62, 0.25)
        band = stretched(1.1, 26.0, 4, 0.55, 0.6)
        oc = _objcoord(nt)
        blot = _noise(nt, 7.0, 6, 0.6, oc).outputs["Fac"]
        pore = _ramp(nt, [(0.56, (0, 0, 0)), (0.66, (1, 1, 1))], stretched(60.0, 1150.0, 2, 0.5)).outputs["Color"]
        speck = _noise(nt, 420.0, 3, 0.7, oc).outputs["Fac"]
        c = _ramp(nt, [(0.32, (0.013, 0.0085, 0.0052)), (0.47, (0.042, 0.027, 0.0155)), (0.60, (0.082, 0.056, 0.033)), (0.74, (0.135, 0.099, 0.063))], grain).outputs["Color"]
        c = _mix(nt, _math(nt, "MULTIPLY", _ramp(nt, [(0.38, (0, 0, 0)), (0.66, (1, 1, 1))], band).outputs["Color"], 0.55), c, (0.030, 0.0195, 0.0115))
        # silvered where the air reached it
        c = _mix(nt, _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", tone, _ramp(nt, [(0.4, (0, 0, 0)), (0.68, (1, 1, 1))], blot).outputs["Color"]), 0.45), c, (0.112, 0.095, 0.071))
        c = _mix(nt, _math(nt, "MULTIPLY", pore, 0.6), c, (0.011, 0.0075, 0.005))
        # hair cracks along the grain
        hair = _ramp(nt, [(0.30, (1, 1, 1)), (0.37, (0, 0, 0))], fine).outputs["Color"]
        c = _mix(nt, _math(nt, "MULTIPLY", hair, 0.75), c, (0.010, 0.007, 0.005))
        c = _mix(nt, _math(nt, "MULTIPLY", cav, 0.85, True), c, (0.012, 0.0085, 0.006))
        c = _mix(nt, _math(nt, "MULTIPLY", rot_, 0.72, True), c, (0.030, 0.0195, 0.012))
        c = _mix(nt, _math(nt, "MULTIPLY", iron, 0.85, True), c, (0.016, 0.012, 0.011))
        # worm holes: clusters of round 1 to 2 mm bores
        vo = nt.nodes.new("ShaderNodeTexVoronoi")
        vo.inputs["Scale"].default_value = 170.0
        L(uv.outputs[0], vo.inputs["Vector"])
        vs_ = _sep(nt, vo.outputs["Color"])
        patch = _noise(nt, 6.5, 2, 0.5, uv.outputs[0]).outputs["Fac"]
        gate = _math(nt, "GREATER_THAN", _math(nt, "ADD", _math(nt, "MULTIPLY", vs_.outputs[0], 0.30), patch), 0.80)
        rad = _math(nt, "ADD", 0.10, _math(nt, "MULTIPLY", vs_.outputs[1], 0.11))
        bore = _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", rad, vo.outputs["Distance"]), 40.0, True), gate)
        c = _mix(nt, bore, c, (0.004, 0.003, 0.002))
        # grave dust on whatever faces up, thinner on the crests of the grain
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sn = nt.nodes.new("ShaderNodeSeparateXYZ")
        L(geo.outputs["Normal"], sn.inputs[0])
        up = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", sn.outputs[2], 0.45), 2.2, True)
        dn = _ramp(nt, [(0.40, (0.06, 0.06, 0.06)), (0.64, (0.9, 0.9, 0.9))], _noise(nt, 11.0, 7, 0.68, oc).outputs["Fac"]).outputs["Color"]
        dust = _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", up, dn), _math(nt, "SUBTRACT", 1.0, _math(nt, "MULTIPLY", hair, 0.6)))
        dust = _math(nt, "MULTIPLY", dust, _math(nt, "SUBTRACT", 1.0, bore))
        dust = _math(nt, "MULTIPLY", dust, _ramp(nt, [(0.36, (1, 1, 1)), (0.62, (0.38, 0.38, 0.38))], grain).outputs["Color"])     # it lies in the furrows
        c = _mix(nt, _math(nt, "MULTIPLY", dust, 0.50), c, (0.118, 0.102, 0.080))
        L(c, b.inputs["Base Color"])
        _set(b, "Specular IOR Level", 0.25)
        rg = _ramp(nt, [(0.3, (0.95, 0.95, 0.95)), (0.7, (0.74, 0.74, 0.74))], grain)
        L(rg.outputs["Color"], b.inputs["Roughness"])
        h = _math(nt, "ADD", _math(nt, "MULTIPLY", grain, 0.62), _math(nt, "MULTIPLY", fine, 0.30))
        h = _math(nt, "ADD", h, _math(nt, "MULTIPLY", speck, 0.10))
        h = _math(nt, "SUBTRACT", h, _math(nt, "MULTIPLY", bore, 1.5))
        h = _math(nt, "SUBTRACT", h, _math(nt, "MULTIPLY", _math(nt, "ADD", hair, pore), 0.35))
        L(_bump(nt, h, 0.75, 0.0016), b.inputs["Normal"])
    return m


def mat_coffin_iron():
    """Iron rusted right through: flaking brown and orange over black."""
    m, new = _mat(MP + "coffin_iron")
    if new:
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        oc = _objcoord(nt)
        n1 = _noise(nt, 160, 7, 0.65, oc).outputs["Fac"]
        n2 = _noise(nt, 34, 5, 0.6, oc).outputs["Fac"]
        c = _ramp(nt, [(0.30, (0.012, 0.009, 0.008)), (0.50, (0.028, 0.014, 0.0085)), (0.64, (0.070, 0.029, 0.0125)), (0.80, (0.135, 0.060, 0.024))], n1).outputs["Color"]
        c = _mix(nt, _ramp(nt, [(0.45, (0, 0, 0)), (0.7, (0.7, 0.7, 0.7))], n2).outputs["Color"], c, (0.028, 0.019, 0.015))
        nt.links.new(c, b.inputs["Base Color"])
        _set(b, "Metallic", 0.15)
        _set(b, "Roughness", 0.86)
        nt.links.new(_bump(nt, _math(nt, "ADD", n1, _math(nt, "MULTIPLY", n2, 0.8)), 0.8, 0.0012), b.inputs["Normal"])
    return m


def mat_coffin_plate():
    """A thin lead-tin plate, dulled black and blooming white and green with corrosion."""
    m, new = _mat(MP + "coffin_plate")
    if new:
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        oc = _objcoord(nt)
        n1 = _noise(nt, 95, 7, 0.65, oc).outputs["Fac"]
        n2 = _noise(nt, 24, 6, 0.6, oc).outputs["Fac"]
        c = _ramp(nt, [(0.32, (0.030, 0.029, 0.028)), (0.55, (0.060, 0.058, 0.054)), (0.75, (0.11, 0.106, 0.096))], n1).outputs["Color"]
        bl = _ramp(nt, [(0.50, (0, 0, 0)), (0.66, (0.85, 0.85, 0.85))], n2).outputs["Color"]
        c = _mix(nt, bl, c, (0.125, 0.130, 0.106))
        at = _attr_node(nt, "cof")
        c = _mix(nt, _math(nt, "MULTIPLY", _sep(nt, at.outputs["Color"]).outputs[0], 0.9, True), c, (0.010, 0.009, 0.008))
        nt.links.new(c, b.inputs["Base Color"])
        nt.links.new(_math(nt, "SUBTRACT", 0.7, _math(nt, "MULTIPLY", bl, 0.7), True), b.inputs["Metallic"])
        nt.links.new(_math(nt, "ADD", 0.5, _math(nt, "MULTIPLY", bl, 0.4), True), b.inputs["Roughness"])
        nt.links.new(_bump(nt, _math(nt, "ADD", n1, n2), 0.5, 0.0009), b.inputs["Normal"])
    return m


def mat_coffin_dust(kind="dust"):
    """kind "dust": the crumbled brown-grey earth inside the coffin. kind "crumbs": crumbled rotten oak.
    kind "shroud": thin grave linen, stained and dull."""
    m, new = _mat(MP + "coffin_" + kind)
    if new:
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        oc = _objcoord(nt)
        n1 = _noise(nt, 190 if kind == "dust" else 60, 6, 0.7, oc).outputs["Fac"]
        n2 = _noise(nt, 13, 6, 0.62, oc).outputs["Fac"]
        if kind != "shroud":
            c = _ramp(nt, [(0.3, (0.012, 0.0085, 0.006)), (0.55, (0.036, 0.027, 0.019)), (0.78, (0.072, 0.058, 0.043))], n1).outputs["Color"]
            c = _mix(nt, _ramp(nt, [(0.42, (0, 0, 0)), (0.7, (0.5, 0.5, 0.5))], n2).outputs["Color"], c, (0.052, 0.044, 0.034))
            if kind == "crumbs":
                c = _mix(nt, 0.72, c, (0.030, 0.0195, 0.0115))
            h = n1
        else:
            chk = nt.nodes.new("ShaderNodeTexChecker")
            chk.inputs["Scale"].default_value = 900.0
            nt.links.new(oc, chk.inputs["Vector"])
            c = _ramp(nt, [(0.30, (0.014, 0.0095, 0.006)), (0.47, (0.040, 0.030, 0.0195)), (0.70, (0.088, 0.073, 0.052))], n2).outputs["Color"]
            c = _mix(nt, _math(nt, "MULTIPLY", chk.outputs["Fac"], 0.25), c, (0.020, 0.016, 0.011))
            h = _math(nt, "ADD", _math(nt, "MULTIPLY", chk.outputs["Fac"], 0.5), n1)
        nt.links.new(c, b.inputs["Base Color"])
        _set(b, "Roughness", 0.95)
        _set(b, "Specular IOR Level", 0.2)
        nt.links.new(_bump(nt, h, 0.6 if kind == "dust" else 0.35, 0.002 if kind == "dust" else 0.0005), b.inputs["Normal"])
    return m


def mat_effigy(kind):
    nm = MP + "effigy_" + kind
    m, new = _mat(nm)
    if new:
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        oc = _objcoord(nt)
        n1 = _noise(nt, 160, 4, 0.6, oc)
        n2 = _noise(nt, 6, 5, 0.5, oc)
        lo, hi = ((0.03, 0.027, 0.022), (0.07, 0.063, 0.05)) if kind == "knight" else ((0.05, 0.045, 0.036), (0.095, 0.085, 0.07))
        c = _ramp(nt, [(0.3, lo), (0.7, hi)], n2.outputs["Fac"])
        gn = nt.nodes.new("ShaderNodeNewGeometry")
        sx = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(gn.outputs["Normal"], sx.inputs["Vector"])
        n3 = _noise(nt, 2.2, 4, 0.5, oc)
        soot = _ramp(nt, [(0.45, (0, 0, 0)), (0.8, (0.7, 0.7, 0.7))], n3.outputs["Fac"])
        c = _mix(nt, soot.outputs["Color"], c.outputs["Color"], (0.03, 0.026, 0.02))
        n4 = _noise(nt, 11, 5, 0.55, oc)
        dust = _ramp(nt, [(0.5, (0, 0, 0)), (0.75, (0.6, 0.6, 0.6))], n4.outputs["Fac"])
        c = _mix(nt, dust.outputs["Color"], c, (0.06, 0.07, 0.05))
        nt.links.new(c, b.inputs["Base Color"])
        _set(b, "Roughness", 0.75)
        _set(b, "Specular IOR Level", 0.25)
        nt.links.new(_bump(nt, n1.outputs["Fac"], 0.22, 0.0012), b.inputs["Normal"])
    return m


# ----------------------------------------------------------------------------------------------------------- glyphs
_G = {
    "A": " ### |#   #|#   #|#####|#   #|#   #|#   #", "B": "#### |#   #|#   #|#### |#   #|#   #|#### ",
    "C": " ### |#   #|#    |#    |#    |#   #| ### ", "D": "#### |#   #|#   #|#   #|#   #|#   #|#### ",
    "E": "#####|#    |#    |#### |#    |#    |#####", "F": "#####|#    |#    |#### |#    |#    |#    ",
    "G": " ### |#   #|#    |# ###|#   #|#   #| ####", "H": "#   #|#   #|#   #|#####|#   #|#   #|#   #",
    "I": "#####|  #  |  #  |  #  |  #  |  #  |#####", "J": "  ###|   # |   # |   # |   # |#  # | ##  ",
    "K": "#   #|#  # |# #  |##   |# #  |#  # |#   #", "L": "#    |#    |#    |#    |#    |#    |#####",
    "M": "#   #|## ##|# # #|# # #|#   #|#   #|#   #", "N": "#   #|##  #|# # #|#  ##|#   #|#   #|#   #",
    "O": " ### |#   #|#   #|#   #|#   #|#   #| ### ", "P": "#### |#   #|#   #|#### |#    |#    |#    ",
    "R": "#### |#   #|#   #|#### |# #  |#  # |#   #", "S": " ####|#    |#    | ### |    #|    #|#### ",
    "T": "#####|  #  |  #  |  #  |  #  |  #  |  #  ", "U": "#   #|#   #|#   #|#   #|#   #|#   #| ### ",
    "V": "#   #|#   #|#   #|#   #|#   #| # # |  #  ", "X": "#   #|#   #| # # |  #  | # # |#   #|#   #",
    "Y": "#   #|#   #| # # |  #  |  #  |  #  |  #  ", "Z": "#####|    #|   # |  #  | #   |#    |#####",
    "W": "#   #|#   #|#   #|# # #|# # #|## ##|#   #",
    "1": "  #  | ##  |  #  |  #  |  #  |  #  | ### ", "2": " ### |#   #|    #|   # |  #  | #   |#####",
    "3": " ### |#   #|    #|  ## |    #|#   #| ### ", "4": "   # |  ## | # # |#  # |#####|   # |   # ",
    "5": "#####|#    |#### |    #|    #|#   #| ### ", "6": "  ## | #   |#    |#### |#   #|#   #| ### ",
    "7": "#####|    #|   # |  #  | #   | #   | #   ", "8": " ### |#   #|#   #| ### |#   #|#   #| ### ",
    "9": " ### |#   #|#   #| ####|    #|   # | ##  ", "0": " ### |#  ##|# # #|## # |#   #|#   #| ### ",
    " ": "     |     |     |     |     |     |     ", ".": "     |     |     |     |     |     |  #  ",
}


# ----------------------------------------------------------------------------------------------------------- Roman capitals (distance fields)
# Letters are built from analytic shapes in glyph units (cap height 1, baseline 0): tapered strokes, convex serif brackets, elliptic arcs with
# a thick and a thin stroke.  Every shape returns a signed distance (negative inside); a letter is the union (minimum) of its shapes.
_WS, _WH = 0.135, 0.05                                   # thick stem and hairline widths


def _sd_seg(x, y, p0, p1, h0, h1):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    t = np.clip(((x - p0[0]) * dx + (y - p0[1]) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    return np.hypot(x - p0[0] - t * dx, y - p0[1] - t * dy) - (h0 + (h1 - h0) * t)


def _sd_box(x, y, x0, x1, y0, y1):
    qx, qy = np.abs(x - (x0 + x1) / 2) - (x1 - x0) / 2, np.abs(y - (y0 + y1) / 2) - (y1 - y0) / 2
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)


def _sd_poly(x, y, pts):
    P = np.asarray(pts, float)
    A = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    sg = 1.0 if A > 0 else -1.0
    d = None
    for a, b in zip(P, np.roll(P, -1, 0)):
        e = b - a
        nx, ny = sg * e[1], -sg * e[0]
        l = math.hypot(nx, ny)
        v = ((x - a[0]) * nx + (y - a[1]) * ny) / l
        d = v if d is None else np.maximum(d, v)
    return d


def _sd_ring(x, y, cx, cy, rx, ry, tmin, tmax, a0, a1, axis=0.0, one=False):
    u, v = (x - cx) / rx, (y - cy) / ry
    rho, th = np.hypot(u, v), np.arctan2(v, u)
    reff = np.hypot(rx * np.cos(th), ry * np.sin(th))
    c = np.cos(th - axis)
    t = tmin + (tmax - tmin) * ((np.maximum(c, 0.0) ** 1.5) if one else c * c)
    sd = np.abs(rho - 1.0) * reff - t / 2
    if a1 - a0 < 359.0:
        am, hf = math.radians((a0 + a1) / 2), math.radians((a1 - a0) / 2)
        dth = np.abs((th - am + math.pi) % (2 * math.pi) - math.pi) - hf
        sd = np.maximum(sd, dth * reff)
    return sd


def _cr(pts, hw, n=8):
    P = np.asarray(pts, float)
    Q = np.vstack([P[0] * 2 - P[1], P, P[-1] * 2 - P[-2]])
    out, w = [], []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
            w.append(hw[i - 1] + (hw[i] - hw[i - 1]) * t)
    out.append(P[-1])
    w.append(hw[-1])
    return np.array(out), np.array(w)


def _sd_path(x, y, pts, hw):
    P, w = _cr(pts, hw)
    d = None
    for i in range(len(P) - 1):
        s = _sd_seg(x, y, P[i], P[i + 1], w[i], w[i + 1])
        d = s if d is None else np.minimum(d, s)
    return d


def _serif(x, y, xc, top=False, w=_WS, L=0.13):
    yy = 1.0 - y if top else y
    return _sd_poly(x, yy, [(xc - L, 0), (xc + L, 0), (xc + L - 0.012, 0.034), (xc + w / 2 + 0.014, 0.1), (xc - w / 2 - 0.014, 0.1), (xc - L + 0.012, 0.034)])


def _stem(x, y, xc, w=_WS):
    return _sd_box(x, y, xc - w / 2, xc + w / 2, 0.0, 1.0)


def _clipy(d, y, lo=0.0, hi=1.0):
    return np.maximum(d, np.maximum(lo - y, y - hi))


def _g_I(x, y):
    return np.minimum.reduce([_stem(x, y, 0.2), _serif(x, y, 0.2), _serif(x, y, 0.2, True)])


def _g_H(x, y):
    return np.minimum.reduce([_stem(x, y, 0.17), _stem(x, y, 0.63), _sd_box(x, y, 0.17, 0.63, 0.475, 0.525)] + [_serif(x, y, xc, t) for xc in (0.17, 0.63) for t in (False, True)])


def _g_A(x, y):
    d = np.minimum.reduce([_sd_seg(x, y, (0.44, 1.0), (0.07, 0.0), 0.027, 0.03), _sd_seg(x, y, (0.47, 1.0), (0.86, 0.0), 0.058, 0.068),
                           _sd_box(x, y, 0.2, 0.73, 0.27, 0.315)])
    d = _clipy(d, y)
    return np.minimum.reduce([d, _serif(x, y, 0.07, False, 0.06, 0.12), _serif(x, y, 0.86, False, 0.14, 0.12)])


def _g_C(x, y):
    d = _sd_ring(x, y, 0.5, 0.5, 0.47, 0.51, 0.05, 0.135, 38, 322, math.pi, True)
    return np.minimum.reduce([d, _sd_box(x, y, 0.815, 0.87, 0.6, 0.81), _sd_box(x, y, 0.835, 0.875, 0.19, 0.33)])


def _g_E(x, y):
    return np.minimum.reduce([_stem(x, y, 0.12), _sd_box(x, y, 0.12, 0.66, 0.95, 1.0), _sd_box(x, y, 0.12, 0.55, 0.475, 0.525), _sd_box(x, y, 0.12, 0.68, 0.0, 0.055),
                              _sd_box(x, y, 0.615, 0.67, 0.78, 1.0), _sd_box(x, y, 0.515, 0.565, 0.4, 0.6), _sd_box(x, y, 0.63, 0.685, 0.0, 0.22),
                              _serif(x, y, 0.12, False, _WS, 0.11), _serif(x, y, 0.12, True, _WS, 0.11)])


def _g_F(x, y):
    return np.minimum.reduce([_stem(x, y, 0.12), _sd_box(x, y, 0.12, 0.62, 0.95, 1.0), _sd_box(x, y, 0.12, 0.5, 0.475, 0.525),
                              _sd_box(x, y, 0.575, 0.63, 0.78, 1.0), _sd_box(x, y, 0.465, 0.515, 0.41, 0.59),
                              _serif(x, y, 0.12, False, _WS, 0.11), _serif(x, y, 0.12, True, _WS, 0.11)])


def _g_L(x, y):
    return np.minimum.reduce([_stem(x, y, 0.12), _sd_box(x, y, 0.12, 0.64, 0.0, 0.055), _sd_box(x, y, 0.59, 0.645, 0.0, 0.22),
                              _serif(x, y, 0.12, False, _WS, 0.11), _serif(x, y, 0.12, True, _WS, 0.11)])


def _g_T(x, y):
    return np.minimum.reduce([_sd_box(x, y, 0.03, 0.83, 0.945, 1.0), _sd_box(x, y, 0.03, 0.085, 0.78, 1.0), _sd_box(x, y, 0.775, 0.83, 0.78, 1.0),
                              _stem(x, y, 0.43), _serif(x, y, 0.43)])


def _g_V(x, y):
    d = _clipy(np.minimum(_sd_seg(x, y, (0.08, 1.0), (0.47, 0.0), 0.068, 0.05), _sd_seg(x, y, (0.9, 1.0), (0.5, 0.0), 0.026, 0.03)), y, -0.012)
    return np.minimum.reduce([d, _serif(x, y, 0.08, True, 0.14, 0.12), _serif(x, y, 0.9, True, 0.06, 0.12)])


def _g_X(x, y):
    d = _clipy(np.minimum(_sd_seg(x, y, (0.07, 1.0), (0.84, 0.0), 0.062, 0.062), _sd_seg(x, y, (0.85, 1.0), (0.06, 0.0), 0.026, 0.026)), y)
    return np.minimum.reduce([d, _serif(x, y, 0.07, True, 0.14, 0.12), _serif(x, y, 0.85, True, 0.06, 0.12), _serif(x, y, 0.06, False, 0.06, 0.12), _serif(x, y, 0.84, False, 0.14, 0.12)])


def _g_N(x, y):
    d = np.minimum.reduce([_sd_box(x, y, 0.115, 0.165, 0, 1), _sd_box(x, y, 0.775, 0.825, 0, 1), _clipy(_sd_seg(x, y, (0.13, 1.0), (0.83, 0.0), 0.068, 0.068), y)])
    return np.minimum.reduce([d] + [_serif(x, y, xc, t, 0.05, 0.12) for xc in (0.14, 0.8) for t in (False, True)])


def _g_K(x, y):
    d = np.minimum.reduce([_stem(x, y, 0.15), _clipy(_sd_seg(x, y, (0.17, 0.38), (0.8, 1.0), 0.025, 0.03), y), _clipy(_sd_seg(x, y, (0.33, 0.56), (0.8, 0.0), 0.04, 0.068), y)])
    return np.minimum.reduce([d, _serif(x, y, 0.15, False), _serif(x, y, 0.15, True), _serif(x, y, 0.8, True, 0.06, 0.11), _serif(x, y, 0.8, False, 0.14, 0.12)])


def _g_M(x, y):
    d = np.minimum.reduce([_sd_box(x, y, 0.115, 0.165, 0, 1), _sd_box(x, y, 0.965, 1.095, 0, 1), _clipy(_sd_seg(x, y, (0.13, 1.0), (0.58, 0.0), 0.066, 0.05), y),
                           _clipy(_sd_seg(x, y, (0.58, 0.0), (1.0, 1.0), 0.026, 0.026), y)])
    return np.minimum.reduce([d, _serif(x, y, 0.14, False, 0.05, 0.12), _serif(x, y, 0.14, True, 0.05, 0.12), _serif(x, y, 1.03, False, _WS, 0.13), _serif(x, y, 1.03, True, _WS, 0.13)])


def _g_O(x, y):
    return _sd_ring(x, y, 0.5, 0.5, 0.5, 0.515, 0.05, 0.14, 0, 360)


def _g_D(x, y):
    return np.minimum.reduce([_stem(x, y, 0.17), _sd_box(x, y, 0.17, 0.5, 0.95, 1.0), _sd_box(x, y, 0.17, 0.5, 0.0, 0.05), _sd_ring(x, y, 0.5, 0.5, 0.42, 0.5, 0.05, 0.135, -90, 90),
                              _serif(x, y, 0.17, False, _WS, 0.13), _serif(x, y, 0.17, True, _WS, 0.13)])


def _g_B(x, y):
    return np.minimum.reduce([_stem(x, y, 0.17), _sd_ring(x, y, 0.46, 0.76, 0.31, 0.24, 0.05, 0.125, -90, 90), _sd_ring(x, y, 0.48, 0.26, 0.34, 0.26, 0.05, 0.13, -90, 90),
                              _sd_box(x, y, 0.17, 0.46, 0.95, 1.0), _sd_box(x, y, 0.17, 0.47, 0.47, 0.53), _sd_box(x, y, 0.17, 0.48, 0.0, 0.05),
                              _serif(x, y, 0.17, False, _WS, 0.13), _serif(x, y, 0.17, True, _WS, 0.13)])


def _g_R(x, y):
    return np.minimum.reduce([_stem(x, y, 0.17), _sd_ring(x, y, 0.5, 0.735, 0.33, 0.265, 0.05, 0.125, -90, 90), _sd_box(x, y, 0.17, 0.5, 0.95, 1.0), _sd_box(x, y, 0.17, 0.5, 0.455, 0.505),
                              _clipy(_sd_seg(x, y, (0.43, 0.5), (0.84, 0.0), 0.04, 0.068), y), _serif(x, y, 0.17, False, _WS, 0.13), _serif(x, y, 0.17, True, _WS, 0.13),
                              _serif(x, y, 0.84, False, 0.14, 0.12)])


def _g_S(x, y):
    d = _sd_path(x, y, [(0.54, 0.86), (0.47, 0.965), (0.33, 1.0), (0.17, 0.95), (0.1, 0.8), (0.19, 0.64), (0.36, 0.53), (0.5, 0.41), (0.56, 0.25), (0.48, 0.075), (0.32, 0.0), (0.16, 0.04), (0.06, 0.15)],
                 [0.022, 0.03, 0.03, 0.04, 0.058, 0.06, 0.065, 0.068, 0.06, 0.04, 0.028, 0.026, 0.024])
    return np.minimum.reduce([d, _sd_box(x, y, 0.52, 0.575, 0.74, 0.9), _sd_box(x, y, 0.03, 0.085, 0.0, 0.2)])


def _g_1(x, y):
    return np.minimum.reduce([_sd_box(x, y, 0.25, 0.35, 0, 1), _sd_seg(x, y, (0.14, 0.84), (0.3, 1.0), 0.03, 0.03), _sd_box(x, y, 0.12, 0.48, 0.0, 0.05)])


def _g_7(x, y):
    return np.minimum.reduce([_sd_box(x, y, 0.05, 0.55, 0.945, 1.0), _sd_box(x, y, 0.05, 0.1, 0.82, 1.0), _clipy(_sd_seg(x, y, (0.53, 1.0), (0.2, 0.0), 0.045, 0.05), y)])


def _g_4(x, y):
    return np.minimum.reduce([_clipy(_sd_seg(x, y, (0.46, 1.0), (0.04, 0.3), 0.035, 0.035), y), _sd_box(x, y, 0.04, 0.6, 0.27, 0.32), _sd_box(x, y, 0.38, 0.49, 0, 1), _sd_box(x, y, 0.28, 0.59, 0.0, 0.05)])


def _g_2(x, y):
    d = _sd_path(x, y, [(0.07, 0.78), (0.15, 0.95), (0.3, 1.0), (0.45, 0.95), (0.5, 0.8), (0.42, 0.62), (0.07, 0.03)], [0.03, 0.04, 0.045, 0.045, 0.04, 0.035, 0.025])
    return np.minimum(d, _sd_box(x, y, 0.07, 0.58, 0.0, 0.055))


_GL = {"I": (0.40, _g_I), "H": (0.80, _g_H), "A": (0.92, _g_A), "C": (0.90, _g_C), "E": (0.72, _g_E), "F": (0.68, _g_F), "L": (0.70, _g_L), "T": (0.86, _g_T),
       "V": (0.96, _g_V), "X": (0.92, _g_X), "N": (0.94, _g_N), "K": (0.86, _g_K), "M": (1.20, _g_M), "O": (1.0, _g_O), "D": (0.92, _g_D), "B": (0.86, _g_B),
       "R": (0.88, _g_R), "S": (0.66, _g_S), "1": (0.60, _g_1), "7": (0.60, _g_7), "4": (0.66, _g_4), "2": (0.62, _g_2), " ": (0.42, None)}


def text_sdf(lines, cell, width, height, res=0.0005, gap=1.5, seed=0, uneven=1.0):
    """Signed distance (metres, negative inside the letters) of centred lines of Roman capitals on a width x height area, row 0 at the top.
    Each letter is cut a little differently (turn, height, size, stroke weight), as a mason's would be."""
    rng = np.random.RandomState(seed + 7)
    nx, ny = int(round(width / res)), int(round(height / res))
    img = np.full((ny, nx), 0.02, np.float32)
    tr = 0.1
    plan, tot = [], 0.0
    for li, line in enumerate(lines):
        sc = line[1] if isinstance(line, tuple) else 1.0
        txt = line[0] if isinstance(line, tuple) else line
        Hc = 7 * cell * sc
        un = sum(_GL.get(ch, _GL[" "])[0] for ch in txt) + tr * (len(txt) - 1)
        if un * Hc > width * 0.95:
            Hc = width * 0.95 / un
        plan.append((txt, Hc, un))
        tot += Hc + (gap * cell * 1.2 if li else 0.0)
    yb = (height - tot) / 2
    for li, (txt, Hc, un) in enumerate(plan):
        yb += Hc + (gap * cell * 1.2 if li else 0.0)                 # baseline, measured down from the top
        ox = (width - un * Hc) / 2
        for ch in txt:
            wd, fn = _GL.get(ch, _GL[" "])
            if fn is not None:
                h = Hc * (1 + uneven * np.clip(rng.normal(0, 0.025), -0.05, 0.05))
                rot = uneven * np.clip(rng.normal(0, 0.012), -0.03, 0.03)
                dy = uneven * rng.normal(0, 0.012) * h
                dw = 0.010 + uneven * rng.normal(0, 0.006)
                bx = ox
                pad = 0.012
                j0, j1 = max(int((bx - pad) / res), 0), min(int((bx + wd * h + pad) / res) + 1, nx)
                i0, i1 = max(int((yb - h - pad - abs(dy)) / res), 0), min(int((yb + pad + abs(dy)) / res) + 1, ny)
                if j1 > j0 and i1 > i0:
                    jj, ii = np.meshgrid((np.arange(j0, j1) + 0.5) * res, (np.arange(i0, i1) + 0.5) * res)
                    gx, gy = (jj - bx) / h, (yb + dy - ii) / h
                    cx, cy = wd / 2, 0.5
                    c, s = math.cos(rot), math.sin(rot)
                    ux, uy = gx - cx, gy - cy
                    gx, gy = cx + c * ux + s * uy, cy - s * ux + c * uy
                    sd = ((fn(gx, gy) - dw) * h).astype(np.float32)
                    img[i0:i1, j0:j1] = np.minimum(img[i0:i1, j0:j1], sd)
            ox += (wd + tr) * Hc
    return img


def text_field(lines, cell, width, height, blur=1, gap=1.5):
    """A (ny, nx) float coverage mask (0..1) of centred lines of Roman capitals, soft over about a millimetre; row 0 is the top."""
    sd = text_sdf(lines, cell, width, height, gap=gap)
    return ss((0.001 - sd) / 0.002).astype(np.float32)


def sample_field(img, width, height, x, y):
    """Bilinear lookup; x in 0..width left to right, y in 0..height top to bottom; any array shape."""
    ny, nx = img.shape
    fx = np.clip(np.asarray(x) / width * nx - 0.5, 0, nx - 1.001)
    fy = np.clip(np.asarray(y) / height * ny - 0.5, 0, ny - 1.001)
    ix, iy = fx.astype(int), fy.astype(int)
    ax, ay = fx - ix, fy - iy
    return (img[iy, ix] * (1 - ax) * (1 - ay) + img[iy, ix + 1] * ax * (1 - ay) + img[iy + 1, ix] * (1 - ax) * ay + img[iy + 1, ix + 1] * ax * ay)


# ----------------------------------------------------------------------------------------------------------- plates (marble slab, inscribed slabs, plaques)
def rr_sd(x, y, hx, hy, rc):
    qx, qy = np.abs(x) - (hx - rc), np.abs(y) - (hy - rc)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rc


def rr_outline(hx, hy, rc, seg=10):
    pts = []
    for cx, cy, a0 in ((hx - rc, hy - rc, 0), (-hx + rc, hy - rc, 90), (-hx + rc, -hy + rc, 180), (hx - rc, -hy + rc, 270)):
        for a in np.linspace(a0, a0 + 90, seg):
            pts.append((cx + rc * math.cos(math.radians(a)), cy + rc * math.sin(math.radians(a))))
    return np.array(pts)


def plate(hx, hy, z0, prof, field=None, rc=0.05, step=0.006, inset=0.004, body_top=None):
    """A flat plate in local coordinates (x, y, z up): body from z0 to body_top (the profile at the edge) and a relief overlay
    z = prof(d) + field(x, y, d) where d is the depth in from the edge.  Returns (overlay Acc parts, body Acc parts)."""
    nx, ny = int(2 * hx / step) + 1, int(2 * hy / step) + 1
    xs, ys = np.linspace(-hx, hx, nx), np.linspace(-hy, hy, ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    cx_, cy_ = np.sign(X) * (hx - rc), np.sign(Y) * (hy - rc)
    dx, dy = X - cx_, Y - cy_
    r = np.hypot(dx, dy)
    corner = (np.abs(X) > hx - rc) & (np.abs(Y) > hy - rc) & (r > rc)
    X = np.where(corner, cx_ + dx / np.maximum(r, 1e-9) * rc, X)
    Y = np.where(corner, cy_ + dy / np.maximum(r, 1e-9) * rc, Y)
    d = -rr_sd(X, Y, hx, hy, rc)
    d = np.maximum(d, 0.0)
    Z = prof(d)
    if field is not None:
        Z = Z + field(X, Y, d)
    idx = np.arange(nx * ny).reshape(nx, ny)
    Q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    top = (np.stack([X, Y, Z], -1).reshape(-1, 3), Q, None)
    zt = float(prof(np.array([0.0]))[0]) if body_top is None else body_top
    ol = rr_outline(hx - inset, hy - inset, rc, 14)
    n = len(ol)
    Vb = np.concatenate([np.column_stack([ol, np.full(n, zt)]), np.column_stack([ol, np.full(n, z0)])])
    j = np.arange(n)
    Qb = np.stack([n + j, n + (j + 1) % n, (j + 1) % n, j], -1)
    cap = np.column_stack([ol, np.full(n, z0)])
    Vb = np.vstack([Vb, cap, [[0, 0, z0]]])
    Tb = np.stack([2 * n + (j + 1) % n, 2 * n + j, np.full(n, 3 * n)], -1)
    return top, (Vb, Qb, Tb)


# ----------------------------------------------------------------------------------------------------------- bones, skulls, rags, webs
# ------------------------------------------------------------------------------------------------ cloth (position-based dynamics, after millers2/bed.py)
class _Cloth:
    """A rectangular cloth of nu x nv particles `h` apart, dropped onto colliders."""
    def __init__(self, nu, nv, h, P0):
        self.nu, self.nv, self.h = nu, nv, h
        self.P = np.array(P0, float).reshape(nu, nv, 3)
        self.Pold = self.P.copy()
        self.contact = np.zeros((nu, nv), bool)
        self.k_bend = 0.22

    def _pairs(self, P, ax, d, s, rest, k):
        n = P.shape[ax]
        if s + d >= n:
            return
        if ax == 0:
            A, B = P[s:n - d:2 * d], P[s + d:n:2 * d]
        else:
            A, B = P[:, s:n - d:2 * d], P[:, s + d:n:2 * d]
        m = min(A.shape[ax], B.shape[ax])
        A = A[:m] if ax == 0 else A[:, :m]
        B = B[:m] if ax == 0 else B[:, :m]
        dv = B - A
        L = np.sqrt((dv * dv).sum(-1, keepdims=True)) + 1e-12
        c = (0.5 * k * (L - rest) / L) * dv
        A += c
        B -= c

    def _diag(self, P, a, b, anti, rest, k):
        ni, nj = P.shape[:2]
        if anti:
            A, B = P[a:ni - 1:2, b + 1:nj:2], P[a + 1:ni:2, b:nj - 1:2]
        else:
            A, B = P[a:ni - 1:2, b:nj - 1:2], P[a + 1:ni:2, b + 1:nj:2]
        m0, m1 = min(A.shape[0], B.shape[0]), min(A.shape[1], B.shape[1])
        A, B = A[:m0, :m1], B[:m0, :m1]
        dv = B - A
        L = np.sqrt((dv * dv).sum(-1, keepdims=True)) + 1e-12
        c = (0.5 * k * (L - rest) / L) * dv
        A += c
        B -= c

    def relax(self, P, k_stretch=1.0, k_shear=0.45, k_bend=0.22, bend_on=True):
        h = self.h
        for ax in (0, 1):
            for s in (0, 1):
                self._pairs(P, ax, 1, s, h, k_stretch)
        for a in (0, 1):
            for b in (0, 1):
                self._diag(P, a, b, False, h * 1.41421356, k_shear)
                self._diag(P, a, b, True, h * 1.41421356, k_shear)
        if bend_on:
            for ax in (0, 1):
                for s in range(4):
                    self._pairs(P, ax, 2, s, 2 * h, k_bend)

    def step(self, dt, colliders, iters=8, extra=10, damp=0.97, grav=9.81, mu=0.9, vmax=0.0022):
        P, Po = self.P, self.Pold
        V = (P - Po) * damp
        V[..., 2] -= grav * dt * dt
        sp = np.linalg.norm(V, axis=-1, keepdims=True)
        V *= np.minimum(1.0, vmax / np.maximum(sp, 1e-12))
        self.Pold = P.copy()
        self.P = P + V
        for it in range(iters):
            self.relax(self.P, k_bend=self.k_bend)
            if it == iters - 1:
                self.collide(colliders, mu)
        for it in range(extra):
            for ax in (0, 1):
                for s in (0, 1):
                    self._pairs(self.P, ax, 1, s, self.h, 1.0)
        self.collide(colliders, mu)

    def collide(self, colliders, mu):
        flat = self.P.reshape(-1, 3)
        old = self.Pold.reshape(-1, 3)
        contact = np.zeros(len(flat), bool)
        for col in colliders:
            moved = col(flat, self)
            if moved is None:
                continue
            idx, newp, nrm = moved
            if len(idx) == 0:
                continue
            flat[idx] = newp
            disp = flat[idx] - old[idx]
            dt_ = disp - (disp * nrm).sum(-1, keepdims=True) * nrm
            m = np.where(nrm[:, 2:3] > 0.5, mu, 0.35 * mu)
            flat[idx] -= m * dt_
            contact[idx] = True
        self.contact = contact.reshape(self.nu, self.nv)


def _grid_normals(P):
    du = np.gradient(P, axis=0)
    dv = np.gradient(P, axis=1)
    return unit(np.cross(du, dv))


def _upsample(P, f=2):
    """Smoothly refine a grid by factor f (Catmull-Rom along each axis)."""
    def cr(A, axis):
        A = np.moveaxis(A, axis, 0)
        n = A.shape[0]
        Ap = np.concatenate([2 * A[:1] - A[1:2], A, 2 * A[-1:] - A[-2:-1]], 0)
        out = []
        for i in range(n - 1):
            p0, p1, p2, p3 = Ap[i], Ap[i + 1], Ap[i + 2], Ap[i + 3]
            for t in [k / f for k in range(f)]:
                out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
        out.append(A[-1])
        return np.moveaxis(np.array(out), 0, axis)
    return cr(cr(P, 0), 1)


_WORLD = {"trees": [], "key": None}


def _world_trees(near):
    """BVH trees (with boxes) of the room's ledges and of the bone, coffin and slab objects standing near `near` = (lo, hi) boxes; cached."""
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    out = []
    lo, hi = near
    for o in bpy.data.objects:
        if o.type != "MESH" or "Rags" in o.name or "Webs" in o.name or "Cobweb" in o.name:
            continue
        ok = ("Ledge" in o.name and PRE not in o.name) or (o.name.startswith(PRE) and any(k in o.name for k in ("_BonesC_", "_BonesD_", "LeadCoffin", "OakCoffin", "FallenSlab", "SlabChips")))
        if not ok:
            continue
        bb = np.array([o.matrix_world @ __import__("mathutils").Vector(c) for c in o.bound_box])
        bl, bh = bb.min(0), bb.max(0)
        if (bh < lo).any() or (bl > hi).any():
            continue
        out.append((BVHTree.FromObject(o, dg), np.maximum(bl, lo - 0.05), np.minimum(bh, hi + 0.05), o.name))
    return out


def _bvh_collider(tree, lo, hi, margin):
    import mathutils

    def col(Pf, cloth):
        m = np.nonzero(((Pf > lo - 3 * margin) & (Pf < hi + 3 * margin)).all(1))[0]
        idx, newp, nrm = [], [], []
        for i in m:
            loc, nor, _, dist = tree.find_nearest(mathutils.Vector((float(Pf[i, 0]), float(Pf[i, 1]), float(Pf[i, 2]))), 0.02)
            if loc is None:
                continue
            n = np.array((nor.x, nor.y, nor.z))
            q = np.array((loc.x, loc.y, loc.z))
            if float((Pf[i] - q) @ n) < margin:
                idx.append(i)
                newp.append(q + n * margin)
                nrm.append(n)
        if not idx:
            return None
        return np.array(idx), np.array(newp), np.array(nrm)
    return col


def rag(acc, centre, size, seed, heap=None, ang=0.0, nstep=0.012, lift=0.0, jag=0.22):
    """A rotted linen cloth lying where it fell: dropped (cloth solver) onto the ledge edge, the bones and whatever else stands there, so it clings,
    rises over the bones and hangs over the ledge edge. Under 1 mm thick (the caller solidifies it), soft wrinkles, a ragged outline with tears and
    holes, loose threads at the edge. size (sx, sy)."""
    rng = random.Random(seed)
    sx, sy = size
    h = 0.0075
    nu, nv = int(sx / h) + 1, int(sy / h) + 1
    cx, cy = centre[0], centre[1]
    c, s_ = math.cos(ang), math.sin(ang)
    us = (np.arange(nu) - (nu - 1) / 2) * h
    vs = (np.arange(nv) - (nv - 1) / 2) * h
    UU, VV = np.meshgrid(us, vs, indexing="ij")
    X = cx + UU * c - VV * s_
    Y = cy + UU * s_ + VV * c
    lo = np.array([X.min(), Y.min(), 0.3]) - 0.03
    hi = np.array([X.max(), Y.max(), 1.6]) + 0.03
    trees = _world_trees((lo, hi))
    tops = np.full(X.shape, LTOP)
    import mathutils
    for tr, bl, bh, nm in trees:
        for i in range(0, nu, 2):
            for j in range(0, nv, 2):
                hit = tr.ray_cast(mathutils.Vector((float(X[i, j]), float(Y[i, j]), 1.5)), mathutils.Vector((0, 0, -1)), 2.0)
                if hit[0] is not None:
                    tops[i:i + 2, j:j + 2] = np.maximum(tops[i:i + 2, j:j + 2], hit[0].z)
    A1, A2 = rng.uniform(0.010, 0.016), rng.uniform(0.005, 0.009)
    l1, l2 = rng.uniform(0.07, 0.11), rng.uniform(0.05, 0.08)
    ph1, ph2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)

    def arcpos(n, lam, amp, ph):
        xs_ = np.linspace(0, (n - 1) * h * 1.2, 4000)
        zs_ = amp * np.sin(2 * np.pi * xs_ / lam + ph)
        cum = np.r_[0, np.cumsum(np.hypot(np.diff(xs_), np.diff(zs_)))]
        xo = np.interp(np.arange(n) * h, cum, xs_)
        return xo - xo.mean(), amp * np.sin(2 * np.pi * xo / lam + ph)
    xu, zu = arcpos(nu, l1, A1, ph1)
    xv, zv = arcpos(nv, l2, A2, ph2)
    XU, XV = np.meshgrid(xu, xv, indexing="ij")
    ZU, ZV = np.meshgrid(zu, zv, indexing="ij")
    X = cx + XU * c - XV * s_
    Y = cy + XU * s_ + XV * c
    z0 = float(tops.max()) + 0.012 + A1 + A2
    P0 = np.stack([X, Y, z0 + ZU + ZV], -1)
    cl = _Cloth(nu, nv, h, P0)
    margin = 0.0016
    cols = [_bvh_collider(tr, bl, bh, margin) for tr, bl, bh, nm in trees]
    # fold it up a little first: pleats across the cloth, so the drop does not give a flat sheet
    for _ in range(110):
        cl.step(1 / 40, cols, iters=7, extra=8)
    for _ in range(25):
        cl.relax(cl.P, 1.0, 0.3, 0.0, bend_on=False)
    cl.collide(cols, 0.0)
    Pg = cl.P
    eu = np.linalg.norm(Pg[1:] - Pg[:-1], axis=-1) / h
    print(f"RAG {seed}: {len(trees)} colliders, stretch max {eu.max():.2f}, z {Pg[..., 2].min():.3f}..{Pg[..., 2].max():.3f}")
    # the mesh
    f = 3
    U = _upsample(Pg, f)
    mu_, mv_ = U.shape[:2]
    hu = h / f
    uu, vv = np.meshgrid((np.arange(mu_) - (mu_ - 1) / 2) * hu, (np.arange(mv_) - (mv_ - 1) / 2) * hu, indexing="ij")
    Nn = _grid_normals(U)
    wr = (np.abs(np.tanh(1.2 * (fbm(U.reshape(-1, 3), 38.0, seed + 3, 2) - 0.5) * 4)) * 0.0007 + 0.0005 * (fbm(U.reshape(-1, 3), 95.0, seed + 4, 2) - 0.5)).reshape(mu_, mv_)
    U = U + Nn * wr[..., None]
    x, y = uu.ravel(), vv.ravel()
    Pn = np.stack([x + seed * 3.7, y, np.zeros(x.size)], 1)
    rect = np.maximum(np.abs(x) / (sx / 2), np.abs(y) / (sy / 2))
    ell = np.hypot(x / (sx / 2), y / (sy / 2)) / math.sqrt(2)
    r = 0.3 * rect + 0.7 * ell * 1.12
    r = r + 0.34 * (fbm(Pn, 4.5, seed + 5, 3) - 0.5) + 0.10 * (fbm(Pn, 24.0, seed + 11, 2) - 0.5) + 0.05 * (fbm(Pn, 110.0, seed + 12, 2) - 0.5) + 0.025 * (fbm(Pn, 320.0, seed + 13, 1) - 0.5)
    for _k in range(rng.randint(3, 6)):                                   # bites and tears running in from the edge
        a = rng.uniform(0, 6.28)
        q = np.array([math.cos(a) * sx / 2, math.sin(a) * sy / 2]) * 0.9
        wdt = rng.uniform(0.012, 0.032)
        r = r + 0.55 * np.exp(-(((x - q[0]) ** 2 + (y - q[1]) ** 2) / wdt ** 2))
    hole = np.zeros(x.size)
    for _k in range(rng.randint(3, 6)):                                   # holes: rot and moth
        q = np.array([rng.uniform(-0.38, 0.38) * sx, rng.uniform(-0.38, 0.38) * sy])
        rx, ry = rng.uniform(0.008, 0.022), rng.uniform(0.006, 0.015)
        ang_ = rng.uniform(0, 3.14)
        xr = (x - q[0]) * math.cos(ang_) + (y - q[1]) * math.sin(ang_)
        yr = -(x - q[0]) * math.sin(ang_) + (y - q[1]) * math.cos(ang_)
        hole = np.maximum(hole, 1 - (xr / rx) ** 2 - (yr / ry) ** 2 + 0.9 * (fbm(Pn, 70.0, seed + _k, 2) - 0.5) + 0.35 * (fbm(Pn, 260.0, seed + _k + 9, 1) - 0.5))
    d = np.minimum(1.0 - r, -hole)
    idx = np.arange(mu_ * mv_).reshape(mu_, mv_)
    Q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    Vv = U.reshape(-1, 3)
    Ft = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    nq = np.cross(Vv[Ft[:, 1]] - Vv[Ft[:, 0]], Vv[Ft[:, 2]] - Vv[Ft[:, 0]])
    if nq[:, 2].mean() < 0:
        Ft = Ft[:, ::-1]
    Vv, Ft = _clipd(Vv, Ft, d)
    acc.add(Vv, None, Ft)
    # loose threads along the torn edges, lying on the cloth or hanging a little
    loops = _border_loops(Ft)
    bd = np.unique(np.concatenate([np.array(L) for L in loops])) if loops else np.array([], int)
    ctr = Vv[:, :2].mean(0)
    if len(bd):
        for _t in range(min(26, len(bd) // 8)):
            i0 = bd[rng.randrange(len(bd))]
            p = Vv[i0].copy()
            d = np.array([Vv[i0, 0] - ctr[0], Vv[i0, 1] - ctr[1], 0.0])
            d = unit(d) if np.linalg.norm(d) > 1e-6 else np.array([1.0, 0, 0])
            L = rng.uniform(0.012, 0.05)
            pts = [p]
            a0 = rng.uniform(-0.6, 0.6)
            dirv = np.array([d[0] * math.cos(a0) - d[1] * math.sin(a0), d[0] * math.sin(a0) + d[1] * math.cos(a0), 0.0])
            for k in range(1, 6):
                q = pts[-1] + dirv * L / 5 + np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), 0.0]) * 0.0012
                zz = max(float(_thread_z(trees, q)), 0.0) + 0.0009
                q[2] = zz if zz > 0.3 else q[2] - 0.0008
                pts.append(q)
            pts = np.array(pts)
            side = np.array([-dirv[1], dirv[0], 0.0])
            wd = 0.00035
            Vq = np.concatenate([pts - side * wd, pts + side * wd])
            n = len(pts)
            j = np.arange(n - 1)
            acc.add(Vq, np.stack([j, j + 1, n + j + 1, n + j], -1))


def _thread_z(trees, q):
    import mathutils
    best = -1.0
    for tr, bl, bh, nm in trees:
        hit = tr.ray_cast(mathutils.Vector((float(q[0]), float(q[1]), 1.5)), mathutils.Vector((0, 0, -1)), 2.0)
        if hit[0] is not None:
            best = max(best, hit[0].z)
    return best



def ribbon(acc, p0, p1, w, rng, sag=0.0, seg=3):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = np.linspace(0, 1, seg + 1)
    P = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
    P[:, 2] -= sag * 4 * t * (1 - t)
    d = unit(p1 - p0)
    s = unit(np.cross(d, (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))))
    V = np.concatenate([P - s * w, P + s * w])
    n = seg + 1
    j = np.arange(seg)
    acc.add(V, np.stack([j, j + 1, n + j + 1, n + j], -1))


def web(acc, hub, anchors, seed, turns=6, w=0.00028):
    rng = random.Random(seed)
    hub = np.asarray(hub, float)
    A = [np.asarray(a, float) for a in anchors]
    for a in A:
        ribbon(acc, hub, a, w * 1.3, rng, sag=0.01 * np.linalg.norm(a - hub))
    for k in range(1, turns + 1):
        f = k / (turns + 0.6)
        pts = [hub + (a - hub) * (f * rng.uniform(0.92, 1.08)) for a in A]
        for p, q in zip(pts[:-1], pts[1:]):
            ribbon(acc, p, q, w, rng, sag=0.02 * np.linalg.norm(q - p), seg=3)
    for a in A:
        for _ in range(2):
            p = a + (hub - a) * rng.uniform(0.0, 0.2)
            ribbon(acc, p, p + np.array([rng.uniform(-.03, .03), rng.uniform(-.03, .03), -rng.uniform(0.08, 0.3)]), w * 0.8, rng, sag=0.01)


# ----------------------------------------------------------------------------------------------------------- chest tomb
def sd_arch(UU, VV, uc, v0, spring, rise, hw):
    R = (rise * rise + hw * hw) / (2 * hw)
    cl, cr = uc - hw + R, uc + hw - R
    above = np.maximum(np.hypot(UU - cl, VV - spring) - R, np.hypot(UU - cr, VV - spring) - R)
    below = np.maximum(np.abs(UU - uc) - hw, v0 - VV)
    return np.where(VV >= spring, above, below)


def shield_sd(UU, VV, uc, vc, w, h):
    x, y = (UU - uc), (VV - vc)
    hw = np.where(y >= 0, w / 2, w / 2 * np.clip(1 - (-y) / (h / 2), 0, 1) ** 0.62)
    return np.maximum(np.abs(x) - hw, np.maximum(np.abs(y) - h / 2, -1.0))


def panel_field(kind, us, vs, n, seed, depth=0.03):
    rng = random.Random(seed)
    Lp, Hp = us[-1] - us[0], vs[-1]
    UU, VV = np.meshgrid(us, vs, indexing="ij")
    H = np.zeros_like(UU)
    # rails: bottom roll and top moulding with returns
    rb = 0.05
    H += 0.014 * np.sqrt(np.clip(1 - ((VV - rb / 2) / (rb / 2)) ** 2, 0, 1)) * (VV < rb)
    tt = np.clip((VV - (Hp - 0.075)) / 0.075, 0, 1)
    H += (0.012 * np.sin(np.pi * np.clip(tt * 1.6, 0, 1)) ** 0.7 * (tt < 0.62) + 0.017 * np.sin(np.pi * np.clip((tt - 0.55) / 0.45, 0, 1)) ** 0.6 * (tt >= 0.55)) * (tt > 0)
    p = Lp / n
    for i in range(n):
        uc = us[0] + p * (i + 0.5)
        if kind == "arcade":
            hw = p / 2 - 0.028
            sd = sd_arch(UU, VV, uc, 0.075, 0.27, 0.15 + rng.uniform(-0.01, 0.01), hw)
            m = ss(-sd / 0.007 + 0.5)
            H -= depth * m
            ssd = shield_sd(UU, VV, uc, 0.205, 0.15 + rng.uniform(-.01, .01), 0.18)
            sm = ss(-ssd / 0.004 + 0.5) * m
            H += 0.017 * sm
            charge = [np.abs((UU - uc) - (VV - 0.205) * 0.9) < 0.016, np.abs(UU - uc) < 0.016,
                      np.hypot(UU - uc, VV - 0.205) < 0.035][i % 3]
            H += 0.006 * sm * charge
            bos = gau(UU, VV, uc - p / 2, Hp - 0.105, 0.016) + gau(UU, VV, uc + p / 2, Hp - 0.105, 0.016)
            H += 0.011 * bos * (UU > us[0] + 0.01) * (UU < us[-1] - 0.01)
        else:
            fw = p / 2 - 0.035
            sd = np.maximum(np.abs(UU - uc) - fw, np.maximum(0.07 - VV, VV - (Hp - 0.085)))
            H -= 0.02 * ss(-sd / 0.006 + 0.5)
            vc = 0.5 * (0.07 + Hp - 0.085)
            r = 0.062
            q = np.minimum.reduce([np.hypot(UU - uc - dx, VV - vc - dy) - r for dx, dy in ((0.058, 0), (-0.058, 0), (0, 0.058), (0, -0.058))])
            H -= 0.022 * ss(-q / 0.005 + 0.5) * ss(-sd / 0.006 + 0.5)
            rr = np.hypot(UU - uc, VV - vc)
            th = np.arctan2(VV - vc, UU - uc)
            rosette = rr < 0.04 * (1 + 0.16 * np.cos(6 * th + rng.random()))
            H += 0.032 * ss((0.04 * (1 + 0.16 * np.cos(6 * th)) - rr) / 0.005) * ss(-q / 0.005 + 0.5)
            H += 0.004 * rosette * np.cos(rr * 150)
    H += 0.0014 * (fbm(np.stack([UU.ravel() * 1.0, VV.ravel(), np.full(UU.size, seed * 0.37)], 1), 30.0, seed, 3).reshape(UU.shape) - 0.5)
    return H


def end_field(kind, us, vs, seed):
    UU, VV = np.meshgrid(us, vs, indexing="ij")
    Hp = vs[-1]
    H = np.zeros_like(UU)
    H += 0.014 * np.sqrt(np.clip(1 - ((VV - 0.025) / 0.025) ** 2, 0, 1)) * (VV < 0.05)
    tt = np.clip((VV - (Hp - 0.075)) / 0.075, 0, 1)
    H += (0.012 * np.sin(np.pi * np.clip(tt * 1.6, 0, 1)) ** 0.7 * (tt < 0.62) + 0.017 * np.sin(np.pi * np.clip((tt - 0.55) / 0.45, 0, 1)) ** 0.6 * (tt >= 0.55)) * (tt > 0)
    if kind == "arcade":
        sd = sd_arch(UU, VV, 0.0, 0.075, 0.25, 0.14, 0.17)
        m = ss(-sd / 0.007 + 0.5)
        H -= 0.03 * m
        ssd = shield_sd(UU, VV, 0.0, 0.195, 0.16, 0.2)
        H += 0.017 * ss(-ssd / 0.004 + 0.5) * m + 0.006 * (np.abs(UU) < 0.02) * ss(-ssd / 0.004 + 0.5) * m
    else:
        vc = 0.28
        q = np.minimum.reduce([np.hypot(UU - dx, VV - vc - dy) - 0.075 for dx, dy in ((0.07, 0), (-0.07, 0), (0, 0.07), (0, -0.07))])
        H -= 0.03 * ss(-q / 0.005 + 0.5)
        H += 0.02 * ss((0.052 - np.hypot(UU, VV - vc)) / 0.005) * ss(-q / 0.005 + 0.5)
    H += 0.0014 * (fbm(np.stack([UU.ravel(), VV.ravel(), np.full(UU.size, seed * 0.37)], 1), 30.0, seed, 3).reshape(UU.shape) - 0.5)
    return H


def chest(col, cx, cy, seed, kind):
    st = stainfn()
    O = (cx, cy, FL)
    nm = f"{PRE}Tomb{seed}_"
    stone.blocks(col, nm + "Plinth", [(-1.15, 1.15, -0.475, 0.475, 0, 0.10), (-1.10, 1.10, -0.445, 0.445, 0.10, 0.16)], origin=O, seed=seed, stain=st, r=0.017)
    stone.ashlar(col, nm + "Core", (-1.034, 1.034, -0.369, 0.369, 0.16, 0.77), origin=O, course=0.2, length=0.55, seed=seed + 1, stain=st)
    sh = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            sh.append((sx * 1.07 - 0.043, sx * 1.07 + 0.043, sy * 0.405 - 0.043, sy * 0.405 + 0.043, 0.16, 0.77))
    stone.blocks(col, nm + "Shafts", sh, origin=O, seed=seed + 2, stain=st, r=0.014, chip=0.6)
    stone.blocks(col, nm + "Lid", [(-1.12, 1.12, -0.455, 0.455, 0.77, 0.83), (-1.16, 1.16, -0.475, 0.475, 0.83, 0.885), (-1.12, 1.12, -0.45, 0.45, 0.885, 0.93)],
                 origin=O, seed=seed + 3, stain=st, r=0.016, chip=1.3)
    n = 5 if kind == "arcade" else 4
    acc = Acc()
    us = np.linspace(-1.04, 1.04, int(2.08 / 0.007) + 1)
    vs = np.linspace(0, 0.61, int(0.61 / 0.007) + 1)
    for side in (1, -1):
        H = panel_field(kind, us, vs, n, seed * 10 + side)
        acc.add(*hfield((cx, cy + side * 0.405, FL + 0.16), (1, 0, 0), (0, 0, 1), (0, side, 0), us, vs, H))
    us2 = np.linspace(-0.375, 0.375, int(0.75 / 0.007) + 1)
    for side in (1, -1):
        H = end_field(kind, us2, vs, seed * 10 + 5 + side)
        acc.add(*hfield((cx + side * 1.07, cy, FL + 0.16), (0, 1, 0), (0, 0, 1), (side, 0, 0), us2, vs, H))
    make(col, nm + "CarvedPanels", acc, mats.aged_stone(), attr=stone_attr(seed, 0.5, 0.2), recalc=False)


# ----------------------------------------------------------------------------------------------------------- effigies
def head(acc, c, sc, kind, seed, broken_nose=False):
    """Head lying face up, chin toward +x(local u). Local frame: x toward chin, y lateral, z up (face). c in effigy coords."""
    A, Bw, Cz = 0.118 * sc, 0.082 * sc, 0.098 * sc
    V0, T = ico(6)
    P = V0 * np.array([A, Bw, Cz])
    p, q, z = P[:, 0] / sc, P[:, 1] / sc, P[:, 2] / sc
    fm = ss(z / 0.03)
    g = lambda a0, b0, sa, sb=None: gau(p, q, a0, b0, sa, sb)
    d = np.zeros(len(P))
    d += 0.007 * g(-0.046, 0.0, 0.012, 0.052)                                   # brow
    for s in (-1, 1):
        d += -0.0095 * g(-0.027, 0.032 * s, 0.0125, 0.013)                      # eye socket
        d += 0.0045 * g(-0.027, 0.032 * s, 0.007, 0.008)                        # eyeball
        d += 0.004 * g(-0.036, 0.032 * s, 0.01, 0.018)                          # upper lid
        d += 0.006 * g(0.012, 0.046 * s, 0.022, 0.019)                          # cheek bone
        d += -0.003 * g(0.045, 0.052 * s, 0.014, 0.01)                          # hollow of cheek
    d += -0.0034 * g(0.052, 0.0, 0.0038, 0.022)                                  # mouth
    d += 0.003 * g(0.046, 0.0, 0.007, 0.019) + 0.0036 * g(0.059, 0.0, 0.0085, 0.017)
    d += 0.008 * g(0.085, 0.0, 0.016, 0.02)                                      # chin
    d += -0.003 * g(-0.002, 0.0, 0.012, 0.012)
    rr = np.sqrt(((p - 0.008) / 0.083) ** 2 + (q / 0.066) ** 2)
    ring = 0.0055 * np.exp(-((rr - 1.0) / 0.13) ** 2)
    out = 0.003 * ss((rr - 1.0) / 0.3)
    d = d * fm * (rr < 1.15) + ring * fm + out * fm
    if kind == "lady":
        d += 0.011 * ss((p - 0.055) / 0.03) * fm                                 # wimple under the chin
        d += 0.006 * np.exp(-((rr - 1.28) / 0.1) ** 2) * fm
    else:
        d += 0.0012 * np.sin(p * 330 + q * 120) * ss((rr - 1.05) / 0.2) * fm      # coif mail rings (soft)
    d += 0.0012 * (fbm(P, 90, seed, 2) - 0.5)
    d *= 2.3
    N = unit(V0)
    W = P + N * (d * sc)[:, None]
    W = lap(W, np.zeros((0, 4), np.int64), T, 1, 0.35, mask=1.0 - 0.8 * fm)
    acc.add(W + np.asarray(c, float), None, T)
    # nose
    zs = lambda pp: Cz / sc * np.sqrt(np.clip(1 - (pp / (A / sc)) ** 2, 0, 1))
    pp = np.array([-0.04, -0.015, 0.003, 0.02, 0.031])
    path = np.stack([pp * sc, np.zeros(5), (zs(pp) + np.array([0.0, 0.012, 0.02, 0.025, 0.017]) - 0.004) * sc], 1)
    if broken_nose:
        path = path[:3]
        rw, rh = np.array([0.008, 0.0105, 0.0105]) * sc, np.array([0.007, 0.009, 0.0085]) * sc
    else:
        rw, rh = np.array([0.008, 0.0095, 0.0115, 0.0135, 0.012]) * sc, np.array([0.007, 0.0085, 0.0095, 0.0085, 0.0045]) * sc
    V, Q, Tt = loft(path, rw, rh, sides=10, up=(0, 0, 1), step=0.004)
    if broken_nose:
        rng = np.random.RandomState(seed)
        m = (np.arange(len(V)) >= len(V) - 11)
        V[m] += rng.normal(0, 0.0016 * sc, (m.sum(), 3))
    acc.add(V + np.asarray(c, float), Q, Tt)
    if not broken_nose:
        for s in (-1, 1):
            e = ellipsoid((np.array([0.024 * sc, 0.0125 * s * sc, (zs(0.024) - 0.001) * sc]) + np.asarray(c, float)), (0.0065 * sc, 0.0065 * sc, 0.005 * sc), 2)
            acc.add(e[0], None, e[2])


def hound_head(acc, c, seed):
    """A hound's head, muzzle toward +x, lying with the jaw down; c = centre of the skull."""
    V0, T = ico(5)
    P = V0 * np.array([0.062, 0.04, 0.042])
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    m = ss((x + 0.01) / 0.05)
    P = P.copy()
    P[:, 0] = x + 0.075 * m * ss((x + 0.01) / 0.06)
    taper = 1 - 0.5 * ss((x + 0.01) / 0.09)
    P[:, 1] = y * taper
    P[:, 2] = z * (1 - 0.42 * ss((x + 0.01) / 0.09)) - 0.004 * m
    d = np.zeros(len(P))
    for sy in (-1, 1):
        d -= 0.007 * gau(P[:, 0], P[:, 1], 0.025, 0.03 * sy, 0.009, 0.009) * (P[:, 2] > 0.0)
        d += 0.004 * gau(P[:, 0], P[:, 1], 0.025, 0.03 * sy, 0.006, 0.006) * (P[:, 2] > 0.0)
        d += 0.006 * gau(P[:, 0], P[:, 1], 0.012, 0.028 * sy, 0.02, 0.012) * (P[:, 2] > 0.0)
    d += 0.005 * gau(P[:, 0], P[:, 2], 0.0, 0.05, 0.03, 0.01)
    d -= 0.003 * gau(P[:, 0], P[:, 2], 0.06, -0.005, 0.03, 0.004) * (np.abs(P[:, 1]) < 0.02)
    N = unit(V0)
    W = P + N * d[:, None]
    acc.add(W + np.asarray(c, float), None, T)
    acc.add(*ellipsoid(np.asarray(c, float) + np.array([0.145, 0.0, 0.0]), (0.014, 0.02, 0.011), 3))


def hands(acc, wrist, tip, seed, scale=1.0, stump=False):
    """Two hands joined in prayer: palms, four fingers each, thumbs on top.  Fingers run wrist -> tip, fingers stack upward."""
    rng = random.Random(seed)
    wrist, tip = np.asarray(wrist, float), np.asarray(tip, float)
    f = unit(tip - wrist)
    cax = unit(np.array([0, 0, 1.0]) - f * f[2])
    bax = unit(np.cross(f, cax))
    sc = scale
    flen = [0.074, 0.082, 0.076, 0.062]
    for h in (-1, 1):
        if stump and h == 1:
            # the far hand and wrist are broken off: a rough fracture a little beyond the cuff
            P = [wrist - f * 0.02, wrist + f * 0.012]
            V, Q, T = loft(P, [0.0105 * sc, 0.0105 * sc], [0.034 * sc, 0.034 * sc], sides=18, step=0.004, sq=2.6)
            V = np.asarray(V)
            V[-19:] += np.random.RandomState(seed).normal(0, 0.0025, (19, 3))
            acc.add(V + bax * 0.0105 * h * sc, Q, T)
            continue
        off = bax * (0.0107 * h * sc)
        P = [wrist - f * 0.03, wrist + f * 0.015, wrist + f * 0.06, wrist + f * 0.082]
        acc.add(*loft([p + off for p in P], [0.0096 * sc] * 4, [0.027 * sc, 0.035 * sc, 0.038 * sc, 0.037 * sc], sides=14, step=0.004, sq=2.6))
        for k in range(4):
            c0 = (k - 1.5) * 0.0192 * sc
            L = flen[k] * sc * rng.uniform(0.96, 1.04)
            lift = 0.006 * k * 0.0
            pts = [wrist + f * 0.078 + cax * c0, wrist + f * (0.078 + L * 0.33) + cax * c0, wrist + f * (0.078 + L * 0.66) + cax * c0 + cax * 0.0015,
                   wrist + f * (0.078 + L) + cax * c0 + cax * 0.0035]
            acc.add(*loft([p + off for p in pts], [0.0092 * sc, 0.0088 * sc, 0.0078 * sc, 0.0045 * sc], [0.0092 * sc, 0.0085 * sc, 0.0075 * sc, 0.0048 * sc], sides=9, step=0.003))
        thumb = [wrist + f * 0.02 + cax * 0.034 * sc, wrist + f * 0.045 + cax * 0.045 * sc, wrist + f * 0.072 + cax * 0.047 * sc]
        acc.add(*loft([p + off for p in thumb], [0.0095 * sc, 0.0088 * sc, 0.0055 * sc], [0.01 * sc, 0.0085 * sc, 0.0055 * sc], sides=9, step=0.003))
    # the sleeve cuffs round the wrists
    cuff = [wrist - f * 0.075, wrist - f * 0.02, wrist + f * 0.012]
    if not stump:
        acc.add(*loft(cuff, [0.027 * sc, 0.029 * sc, 0.0275 * sc], [0.04 * sc, 0.043 * sc, 0.04 * sc], sides=22, step=0.004, sq=2.4))


def pillow(acc, c, ax, rot_z, seed, tassel=True, e=(0.38, 0.55)):
    R = rotm((0, 0, 1), rot_z)
    V, Q, _ = superell((0, 0, 0), ax, e[0], e[1], (22, 52))
    V = V.copy()
    V[:, 2] *= 1.0 - 0.2 * np.exp(-((V[:, 0] / ax[0]) ** 2 + (V[:, 1] / ax[1]) ** 2) * 2.2) * (V[:, 2] > 0)
    V[:, 2] += 0.007 * (fbm(V, 11, seed, 3) - 0.5) * (V[:, 2] > 0) + 0.0035 * np.sin(V[:, 0] * 90 + V[:, 1] * 40) * (V[:, 2] > 0.5 * ax[2])
    V = V @ R.T + c
    acc.add(V, Q, None)
    if tassel:
        for sx in (-1, 1):
            for sy in (-1, 1):
                cc = (np.array([sx * ax[0] * 0.97, sy * ax[1] * 0.93, 0.0]) @ R.T) + c
                acc.add(*ellipsoid(cc, (0.02, 0.02, 0.026), 3))
                acc.add(*loft([cc + (0, 0, -0.01), cc + np.array([sx * 0.012, sy * 0.012, -0.045])], [0.016, 0.01], [0.016, 0.008], sides=10, step=0.006))
                for k in range(5):
                    a = k * 1.256 + seed
                    acc.add(*loft([cc + (0, 0, -0.03), cc + np.array([sx * 0.016 + 0.012 * math.cos(a), sy * 0.016 + 0.012 * math.sin(a), -0.07])], [0.004, 0.003], [0.004, 0.003], sides=6, step=0.01))


def effigy_knight(col, cx, cy, ztop):
    A = Acc()

    def S(*a, **k):
        k.setdefault("step", 0.008)
        A.add(*loft(*a, **k))
    pillow(A, (0.22, 0, 0.045), (0.31, 0.22, 0.05), 0.08, 11)
    AH = Acc()
    head(AH, (0.255, 0.0, 0.19), 1.0, "knight", 21, broken_nose=True)
    S([(0.34, 0, 0.13), (0.4, 0, 0.12), (0.45, 0, 0.12)], [0.085, 0.1, 0.12], [0.06, 0.07, 0.07], sides=18)
    # gorget and the hood of mail over the shoulders
    S([(0.355, 0, 0.125), (0.4, 0, 0.125), (0.44, 0, 0.12)], [0.1, 0.135, 0.17], [0.07, 0.085, 0.09], sides=24, mod=lambda t, a: 1 + 0.03 * np.sin(24 * a))
    S([(0.34, 0, 0.1), (0.42, 0, 0.105), (0.55, 0, 0.12), (0.72, 0, 0.115), (0.9, 0, 0.105), (1.0, 0, 0.1)],
      [0.09, 0.225, 0.235, 0.205, 0.175, 0.2], [0.05, 0.085, 0.095, 0.088, 0.078, 0.075], sides=30, sq=2.6)
    S([(0.45, 0, 0.215), (0.6, 0, 0.222), (0.82, 0, 0.2)], [0.012, 0.02, 0.012], [0.01, 0.014, 0.01], sides=8)
    for k, uu in enumerate((0.52, 0.62, 0.72)):                                        # plate lames across the chest
        pts = [(uu, v, 0.105 + 0.092 * math.sqrt(max(0.0, 1 - (v / 0.215) ** 2))) for v in np.linspace(-0.17, 0.17, 9)]
        S(pts, 0.007, 0.004, sides=8)
    bw = [(0.93, v, 0.095 + 0.075 * math.sqrt(max(0.0, 1 - (v / 0.2) ** 2))) for v in np.linspace(-0.19, 0.19, 11)]
    S(bw, 0.028, 0.013, sides=12)
    A.add(*superell((0.93, 0.0, 0.176), (0.023, 0.032, 0.011), 0.3, 0.3, (10, 16)))
    bald = [(0.46, 0.2, 0.18), (0.58, 0.1, 0.205), (0.72, -0.02, 0.2), (0.86, -0.14, 0.16), (0.93, -0.19, 0.12)]
    S(bald, 0.017, 0.006, sides=10)
    sfold = lambda t, a: 1 + 0.13 * (1 - 2 * np.abs(np.sin(3.5 * a + 3 * t))) * ss((t - 0.03) / 0.5) * 0.7 + 0.04 * np.sin(11 * a)
    S([(0.96, 0, 0.1), (1.12, 0, 0.098), (1.3, 0, 0.09), (1.4, 0, 0.082)], [0.215, 0.235, 0.255, 0.265], [0.065, 0.062, 0.058, 0.05], sides=44, mod=sfold, sq=2.4)
    S([(1.38, 0, 0.07), (1.46, 0, 0.066), (1.5, 0, 0.062)], [0.26, 0.262, 0.255], [0.036, 0.03, 0.024], sides=44, mod=lambda t, a: 1 + 0.03 * np.sin(24 * a))   # mail hem
    for s in (-1, 1):
        S([(1.0, s * 0.09, 0.08), (1.2, s * 0.095, 0.075), (1.34, s * 0.09, 0.07)], [0.07, 0.075, 0.066], [0.06, 0.062, 0.058], sides=16)
        A.add(*ellipsoid((1.37, s * 0.09, 0.075), (0.064, 0.064, 0.058), 4))
        S([(1.35, s * 0.09, 0.07), (1.5, s * 0.088, 0.075), (1.62, s * 0.086, 0.088)], [0.052, 0.045, 0.036], [0.05, 0.04, 0.034], sides=16)
        S([(1.58, s * 0.086, 0.086), (1.66, s * 0.086, 0.11), (1.77, s * 0.086, 0.135), (1.86, s * 0.086, 0.152), (1.915, s * 0.086, 0.149)],
          [0.036, 0.038, 0.034, 0.025, 0.011], [0.036, 0.037, 0.03, 0.02, 0.009], sides=16, sq=2.4)
        S([(1.6, s * 0.086, 0.058), (1.585, s * 0.086, 0.07)], [0.01, 0.004], [0.012, 0.004], sides=8)               # spur
        # pauldron and arm
        A.add(*ellipsoid((0.445, s * 0.228, 0.135), (0.072, 0.062, 0.05), 4))
        S([(0.45, s * 0.225, 0.14), (0.58, s * 0.255, 0.115), (0.7, s * 0.266, 0.103), (0.765, s * 0.272, 0.1), (0.77, s * 0.24, 0.112), (0.73, s * 0.15, 0.162), (0.69, s * 0.09, 0.2), (0.66, s * 0.045, 0.222)],
          [0.055, 0.052, 0.047, 0.046, 0.044, 0.04, 0.035, 0.033], [0.052, 0.05, 0.046, 0.046, 0.044, 0.04, 0.035, 0.033], sides=20)
        A.add(*ellipsoid((0.78, s * 0.268, 0.1), (0.032, 0.03, 0.03), 4))
    hands(A, (0.665, 0.0, 0.224), (0.505, 0.0, 0.262), 31)
    # sword on the left, belted
    S([(0.88, -0.345, 0.04), (1.2, -0.347, 0.04), (1.66, -0.35, 0.036)], [0.022, 0.02, 0.012], [0.018, 0.017, 0.012], sides=12)
    S([(1.62, -0.35, 0.036), (1.7, -0.352, 0.036)], [0.014, 0.018], [0.014, 0.018], sides=10)
    S([(0.74, -0.345, 0.045), (0.82, -0.345, 0.045)], 0.012, 0.012, sides=12)
    A.add(*ellipsoid((0.71, -0.345, 0.045), (0.022, 0.022, 0.022), 4))
    S([(0.84, -0.41, 0.045), (0.84, -0.345, 0.047), (0.84, -0.28, 0.045)], 0.011, 0.012, sides=12)
    S([(0.93, -0.2, 0.15), (0.9, -0.3, 0.07), (0.86, -0.345, 0.055)], 0.011, 0.007, sides=8)
    # hound, couchant at the feet, head raised
    S([(1.6, 0, 0.05), (1.7, 0, 0.056), (1.84, 0, 0.062), (1.96, 0, 0.066), (2.02, 0, 0.07)], [0.055, 0.085, 0.092, 0.088, 0.07], [0.045, 0.058, 0.062, 0.062, 0.06], sides=24,
      mod=lambda t, a: 1 + 0.03 * np.sin(18 * t + 3 * a))
    for s in (-1, 1):
        A.add(*ellipsoid((1.72, s * 0.082, 0.05), (0.09, 0.05, 0.05), 4))                                        # haunch
        S([(1.72, s * 0.11, 0.03), (1.67, s * 0.115, 0.02), (1.64, s * 0.112, 0.016)], [0.03, 0.026, 0.02], [0.034, 0.026, 0.014], sides=14)
        S([(1.95, s * 0.058, 0.05), (2.03, s * 0.06, 0.033), (2.1, s * 0.06, 0.024)], [0.03, 0.026, 0.024], [0.034, 0.026, 0.02], sides=14)
        A.add(*ellipsoid((2.13, s * 0.06, 0.02), (0.035, 0.026, 0.018), 4))
        S([(2.07, s * 0.034, 0.158), (2.02, s * 0.05, 0.145), (1.98, s * 0.058, 0.115)], [0.02, 0.022, 0.016], [0.008, 0.007, 0.006], sides=10, up=(1, 0, 0))   # ears
    S([(1.99, 0, 0.09), (2.03, 0, 0.115), (2.07, 0, 0.14)], [0.05, 0.045, 0.04], [0.055, 0.05, 0.042], sides=18)
    hound_head(A, (2.1, 0, 0.148), 5)
    S([(2.11, 0, 0.12), (2.04, 0, 0.1)], [0.034, 0.045], [0.012, 0.02], sides=12)                                       # collar
    S([(1.6, 0, 0.06), (1.54, 0, 0.05), (1.52, 0.07, 0.035), (1.55, 0.13, 0.03)], [0.014, 0.012, 0.01, 0.007], [0.014, 0.012, 0.01, 0.007], sides=8)
    V, Q, T = A.arrays()
    V = np.column_stack([cx + 1.08 - V[:, 0], cy + V[:, 1], ztop + V[:, 2]])
    make(col, PRE + "KnightEffigy", (V, Q, T), mat_effigy("knight"), attr=stone_attr(41, 0.6, 0.55), disp=(0.004, 0.0015, 0.0025, 41))
    VH, QH, TH = AH.arrays()
    VH = np.column_stack([cx + 1.08 - VH[:, 0], cy + VH[:, 1], ztop + VH[:, 2]])
    make(col, PRE + "KnightHead", (VH, QH, TH), mat_effigy("knight"), attr=stone_attr(43, 0.6, 0.55), disp=(0.0012, 0.0005, 0.0, 43))


def effigy_lady(col, cx, cy, ztop):
    A = Acc()

    def S(*a, **k):
        k.setdefault("step", 0.008)
        A.add(*loft(*a, **k))
    pillow(A, (0.2, 0.0, 0.04), (0.3, 0.23, 0.042), -0.1, 12)
    pillow(A, (0.23, 0.0, 0.1), (0.25, 0.19, 0.04), 0.14, 13)
    AH = Acc()
    head(AH, (0.255, 0.0, 0.205), 0.95, "lady", 22)
    for s in (-1, 1):
        S([(0.17, s * 0.1, 0.15), (0.3, s * 0.115, 0.12), (0.46, s * 0.2, 0.108)], [0.04, 0.05, 0.05], [0.02, 0.026, 0.02], sides=14,
          mod=lambda t, a: 1 + 0.12 * np.sin(5 * a + 7 * t))
        S([(0.13, s * 0.08, 0.2), (0.2, s * 0.108, 0.17), (0.34, s * 0.115, 0.13)], [0.014, 0.022, 0.03], [0.02, 0.02, 0.014], sides=10)       # barbette and veil edge
    S([(0.36, 0, 0.16), (0.47, 0, 0.14)], [0.06, 0.09], [0.05, 0.055], sides=18)
    gfold = lambda t, a: 1 + 0.12 * (1 - 2 * np.abs(np.sin(3.0 * a + 2.0 * t + 0.4))) * ss((t - 0.2) / 0.4) * 0.8 + 0.06 * np.sin(9 * a - 4 * t) * ss((t - 0.5) / 0.4)
    S([(0.38, 0, 0.09), (0.5, 0, 0.115), (0.7, 0, 0.11), (0.9, 0, 0.09), (1.15, 0, 0.085), (1.5, 0, 0.08), (1.85, 0, 0.075), (2.0, 0, 0.065), (2.06, 0, 0.05)],
      [0.1, 0.19, 0.2, 0.15, 0.21, 0.245, 0.27, 0.28, 0.21], [0.06, 0.085, 0.075, 0.062, 0.07, 0.07, 0.065, 0.055, 0.035], sides=48, mod=gfold, sq=2.3)
    # mantle falling from the shoulders to either side, in folds
    for s in (-1, 1):
        S([(0.44, s * 0.2, 0.125), (0.6, s * 0.275, 0.08), (0.9, s * 0.315, 0.05), (1.3, s * 0.335, 0.035), (1.6, s * 0.33, 0.03)], [0.06, 0.08, 0.075, 0.07, 0.065], [0.03, 0.028, 0.022, 0.018, 0.014], sides=26,
          mod=lambda t, a: 1 + 0.18 * (1 - 2 * np.abs(np.sin(2.5 * a + 5 * t))) * ss(t / 0.4) * 0.8)
    S([(0.9, -0.16, 0.12), (0.9, 0.0, 0.158), (0.9, 0.16, 0.12)], 0.022, 0.013, sides=12)
    S([(0.9, 0, 0.165), (1.1, 0.01, 0.13), (1.36, -0.01, 0.12)], [0.014, 0.012, 0.01], [0.009, 0.008, 0.007], sides=8)
    A.add(*ellipsoid((1.39, -0.01, 0.12), (0.022, 0.016, 0.028), 4))
    for s in (-1, 1):
        S([(0.46, s * 0.205, 0.125), (0.6, s * 0.225, 0.108), (0.78, s * 0.238, 0.095)], [0.044, 0.04, 0.036], [0.041, 0.038, 0.034], sides=16)
        S([(0.78, s * 0.24, 0.093), (0.74, s * 0.14, 0.15), (0.69, s * 0.05, 0.205)], [0.036, 0.033, 0.026], [0.034, 0.032, 0.026], sides=16)
        S([(0.8, s * 0.245, 0.094), (1.0, s * 0.255, 0.075), (1.25, s * 0.262, 0.06)], [0.04, 0.052, 0.06], [0.03, 0.022, 0.016], sides=16, mod=lambda t, a: 1 + 0.12 * np.sin(5 * a + 6 * t))
        S([(1.86, s * 0.055, 0.075), (1.95, s * 0.055, 0.11), (2.03, s * 0.055, 0.145)], [0.03, 0.026, 0.016], [0.028, 0.026, 0.016], sides=12)
    hands(A, (0.672, 0.0, 0.222), (0.512, 0.0, 0.252), 32, scale=0.94, stump=True)
    V, Q, T = A.arrays()
    V = np.column_stack([cx + 1.08 - V[:, 0], cy + V[:, 1], ztop + V[:, 2]])
    make(col, PRE + "LadyEffigy", (V, Q, T), mat_effigy("lady"), attr=stone_attr(42, 0.72, 0.5), disp=(0.0035, 0.0013, 0.0025, 42))
    VH, QH, TH = AH.arrays()
    VH = np.column_stack([cx + 1.08 - VH[:, 0], cy + VH[:, 1], ztop + VH[:, 2]])
    make(col, PRE + "LadyHead", (VH, QH, TH), mat_effigy("lady"), attr=stone_attr(44, 0.72, 0.5), disp=(0.0012, 0.0005, 0.0, 44))


def _ring_tube(P, r, sides=8, nrm=(0.0, 1.0, 0.0)):
    """A closed tube of radius r swept round the closed path P (n, 3) whose plane has normal nrm: a ring (handle, eye). Returns (V, quads, None)."""
    P = np.asarray(P, float)
    n = len(P)
    T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))
    B = unit(np.cross(T, np.asarray(nrm, float)))
    A = np.cross(B, T)
    th = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = P[:, None, :] + r * (np.cos(th)[None, :, None] * B[:, None, :] + np.sin(th)[None, :, None] * A[:, None, :])
    i = np.arange(n)[:, None]
    j = np.arange(sides)[None, :]
    Q = np.stack([i * sides + j, ((i + 1) % n) * sides + j, ((i + 1) % n) * sides + (j + 1) % sides, i * sides + (j + 1) % sides], -1).reshape(-1, 4)
    return ring.reshape(-1, 3), Q, None


def lead_coffin(col, name, x0, x1, yc, seed, wmax, hh, handles=2, plaque=None, dent=0.006):
    rng = random.Random(seed)
    L = x1 - x0
    ks = np.array([0.0, 0.05, 0.3, 0.62, 0.92, 1.0])
    ws = np.array([0.55, 0.62, 1.0, 0.82, 0.55, 0.5]) * wmax
    xs = x0 + ks * L
    zc = LTOP + hh
    P = [(x, yc, zc) for x in xs]
    V, Q, T = loft(P, ws, np.full(6, hh), sides=28, sq=4.2, step=0.014)
    nz = fbm(V, 11.0, seed, 3) - 0.5
    sag = -0.014 * np.clip(1 - ((V[:, 0] - (x0 + x1) / 2) / (L / 2)) ** 2, 0, 1) * (V[:, 2] > zc)
    V[:, 2] += sag + dent * 2 * nz * (V[:, 2] > LTOP + 0.02)
    V[:, 1] += dent * 1.4 * (fbm(V * 1.3, 8.0, seed + 4, 2) - 0.5)
    acc = Acc()
    acc.add(V, Q, T)

    def top_z(x, v):
        w = np.interp(x, xs, ws)
        return zc + hh * np.clip(1 - np.abs(v / w) ** 4.2, 0, 1) ** (1 / 4.2) - 0.014 * np.clip(1 - ((x - (x0 + x1) / 2) / (L / 2)) ** 2, 0, 1)

    def surf(x, v):
        return np.array([x, yc + v, top_z(x, v) + 0.0025])
    seam_acc = Acc()
    for fv in (-0.62, 0.62):
        pts = []
        for x in np.linspace(x0 + 0.12, x1 - 0.12, 24):
            pts.append(surf(x, fv * np.interp(x, xs, ws)))
        seam_acc.add(*loft(pts, 0.011, 0.0055, sides=8, step=0.012, sq=2.6))
    for k in range(5):
        x = x0 + L * (0.14 + 0.18 * k + rng.uniform(-0.01, 0.01))
        w = np.interp(x, xs, ws)
        pts = [surf(x, v) for v in np.linspace(-w * 0.75, w * 0.75, 11)]
        seam_acc.add(*loft(pts, 0.012, 0.0055, sides=8, step=0.012, sq=2.6))
    for k in range(60):
        x = rng.uniform(x0 + 0.14, x1 - 0.14)
        for fv in (-0.62, 0.62):
            pass
    for fv in (-0.62, 0.62):
        for x in np.arange(x0 + 0.13, x1 - 0.13, 0.065):
            p = surf(x + rng.uniform(-0.008, 0.008), fv * np.interp(x, xs, ws))
            e = ellipsoid(p, (0.007, 0.007, 0.0045), 1)
            seam_acc.add(e[0], None, e[2])
    make(col, f"{PRE}{name}Body", acc, mat_lead(), recalc=True)
    make(col, f"{PRE}{name}Seams", seam_acc, mat_lead(), recalc=True)
    # handles: each is ONE closed ring hooked through two eyes riveted to the side of the coffin; it hangs from its eyes under its own weight, its
    # top bar lying in the bottom of both eyes (so nothing floats and nothing is broken)
    ia = Acc()
    for sd in (-1, 1):
        for k in range(handles):
            x = x0 + L * (0.3 + (0.45 / max(handles - 1, 1)) * k if handles > 1 else 0.5) + rng.uniform(-0.01, 0.01)
            w = np.interp(x, xs, ws)
            zz = LTOP + hh * 1.35                                          # height of the eyes
            ys = yc + sd * w * (max(1 - abs((zz - zc) / hh) ** 4.2, 1e-6)) ** (1 / 4.2)      # the coffin's side at that height
            re_, rw_, rh_ = 0.0078, 0.0028, 0.0033                          # eye ring radius, eye wire, handle wire
            ye = ys + sd * (0.0042 + re_ - 0.0004)                          # eyes' centre line, just off the side
            for dx in (-0.034, 0.034):
                pl = superell((x + dx, ys + sd * 0.0006, zz), (0.0125, 0.0036, 0.0165), 0.45, 0.45, (8, 14))
                ia.add(*pl)
                th = np.linspace(0, 2 * math.pi, 22, endpoint=False)
                eye = np.array([(x + dx, ye + math.cos(t) * re_, zz + math.sin(t) * re_) for t in th])
                ia.add(*_ring_tube(eye, rw_, 8, (1.0, 0.0, 0.0)))
            a_, b_ = 0.060, 0.036                                           # the handle: a rounded ring, 12 cm by 7 cm, its top bar in the eyes
            ztop = zz - (re_ - rw_ - rh_)
            th = np.linspace(0, 2 * math.pi, 56, endpoint=False)
            cx_, sy_ = np.cos(th), np.sin(th)
            ring = np.array([(x + a_ * np.sign(c) * abs(c) ** (2 / 3.4), ye, ztop - b_ + b_ * np.sign(s_) * abs(s_) ** (2 / 3.4)) for c, s_ in zip(cx_, sy_)])
            ring[:, 2] -= 0.0
            ia.add(*_ring_tube(ring, rh_, 8, (0.0, 1.0, 0.0)))
    make(col, f"{PRE}{name}Handles", ia, mats.wrought_iron(), recalc=True)
    if plaque:
        pw, ph = 0.34, 0.15
        txt = text_field(plaque, 0.0085, pw, ph, 1)
        step = 0.0015

        def prof(d):
            return 0.0035 + 0.0 * d

        def field(X, Y, d):
            tx = sample_field(txt, pw, ph, X + pw / 2, ph / 2 - Y)
            return 0.0025 * tx * ss(d / 0.01)
        top, body = plate(pw / 2, ph / 2, 0.0, prof, field, rc=0.012, step=step, inset=0.002)
        pc = np.array([(x0 + x1) / 2 + 0.05, yc, top_z((x0 + x1) / 2, 0.0) - 0.0012])
        pa = Acc()
        pa.add(*xf(top, lambda V: V + pc))
        pa.add(*xf(body, lambda V: V + pc))
        pm = mat_lead()
        make(col, f"{PRE}{name}Plaque", pa, pm, recalc=False)


# ------------------------------------------------------------------------------------------------ the oak coffin: old boards, laid by gravity
def _ended(v, seed, amp, kind):
    """How much of each grain line (at v) an end of a board has lost. kind "sawn": a cut end gone soft; "snapped": broken across, long splinters."""
    P = np.stack([v * 1.0, np.full(v.shape, seed * 1.31), np.zeros(v.shape)], -1)
    if kind == "sawn":
        a = ss((fbm(P, 16.0, seed, 3) - 0.40) * 3.2)
        return amp * (0.75 * a ** 1.5 + 0.35 * fbm(P, 130.0, seed + 1, 2))
    rng = random.Random(seed * 13 + 5)
    out = np.zeros(v.shape)
    x, hi = float(v.min()), float(v.max()) + 1e-6
    body = amp * 1.9 * np.clip(fbm(P, 7.0, seed + 2, 3) - 0.22, 0, 1)
    while x < hi:                                                             # splinters: pointed slivers of very uneven length
        w = 0.003 + 0.034 * rng.random() ** 1.7
        ln = amp * (0.10 + 1.1 * rng.random() ** 2.4) * min(1.0, 0.45 + w / 0.02)
        c = x + w * rng.uniform(0.25, 0.75)
        k = np.where(v < c, (c - v) / max(c - x, 1e-4), (v - c) / max(x + w - c, 1e-4))
        m = (v >= x) & (v < x + w)
        out[m] = (ln * (np.clip(k, 0, 1) ** 1.2) - 0.5 * ln)[m]
        x += w
    return np.maximum(body + out, 0.0)


def coffin_board(u0, u1, lo, hi, t, seed, ends=("sawn", "sawn"), amp=(0.012, 0.012), edge=(0.005, 0.005), bites=2, cup=0.0025, checks=4, bow=0.0,
                 nails=(), tone=0.5, du=0.0070, dv=0.0025):
    """One board: grain along u (u0..u1), v from lo(u) to hi(u), faces w = 0 and w = t. A closed mesh with furrowed grain, drying checks that run
    in from the ends, soft arrises, rotted or snapped ends and eaten edges. Returns a dict (V local, Q, uv per corner, cof colours)."""
    rng = random.Random(seed)
    lof = lo if callable(lo) else (lambda u, a=lo: np.full(np.shape(u), float(a)))
    hif = hi if callable(hi) else (lambda u, a=hi: np.full(np.shape(u), float(a)))
    uu = np.linspace(u0, u1, 50)
    wmax = float(np.max(hif(uu) - lof(uu)))
    # rows across the board: close together at the arrises and at each drying check
    qs = list(np.linspace(0.0, 1.0, max(8, int(wmax / dv))))
    for e in (0.0006, 0.0016, 0.003):
        qs += [e / wmax, 1 - e / wmax]
    chk = []
    for k in range(checks):
        q = rng.uniform(0.08, 0.92)
        if any(abs(q - c[0]) * wmax < 0.012 for c in chk):
            continue
        hw = rng.uniform(0.0007, 0.0017)
        chk.append((q, rng.randrange(2), rng.uniform(0.04, 0.2) * min(1.0, (u1 - u0) / 0.8), hw / wmax))
        qs = [x for x in qs if abs(x - q) > 1.5 * hw / wmax] + [q - hw / wmax, q, q + hw / wmax]
    q = np.array(sorted(set(qs)))
    nq = len(q)
    us = np.linspace(u0, u1, max(6, int((u1 - u0) / du)) + 1)
    ns = len(us)
    um = np.array([(u0 + u1) / 2])
    vmid = float(lof(um)[0]) + q * float((hif(um) - lof(um))[0])
    mg = min(0.32, 0.48 * (u1 - u0))

    def ends_at(side):                                                        # the two faces break at slightly different lines
        a = []
        for e in (0, 1):
            c = _ended(vmid, seed * 7 + 11 * e, amp[e], ends[e])
            j = 0.35 * amp[e] * (fbm(np.stack([vmid, np.full(nq, 3.1 * side), np.full(nq, seed * 0.9)], -1), 60.0, seed + 40 + side, 2) - 0.3)
            a.append(np.maximum(c + j, 0))
        for (qk, e, ln, hw) in chk:
            a[e][int(np.argmin(np.abs(q - qk)))] += ln
        a0, a1 = (np.minimum(x, mg * 0.9) for x in a)
        return us[:, None] + a0[None, :] * np.clip(1 - (us - u0) / mg, 0, 1)[:, None] - a1[None, :] * np.clip(1 - (u1 - us) / mg, 0, 1)[:, None]
    eb = [(rng.randrange(2), rng.uniform(u0 + 0.05, u1 - 0.05), rng.uniform(0.018, 0.06), rng.uniform(0.006, 0.02)) for _ in range(bites)]

    def side_loss(U, e):
        P = np.stack([U, np.full(U.shape, seed * 0.77 + e * 3.3), np.zeros(U.shape)], -1).reshape(-1, 3)
        fl = fbm(P, 26.0, seed + 66 + e, 2)                                    # flakes split off along the edge, with short steep ends
        d = edge[e] * (1.5 * np.clip(fbm(P, 7.0, seed + 60 + e, 3) - 0.42, 0, 1) + 0.25 * fbm(P, 80.0, seed + 62 + e, 2) + 0.8 * ss((fl - 0.57) * 14) * ss((fbm(P, 4.0, seed + 68 + e, 2) - 0.44) * 7)).reshape(U.shape)
        for (s_, uc, wd, dp) in eb:
            if s_ == e:
                d = d + (dp * edge[e] / 0.009) * np.exp(-((U - uc) / wd) ** 2) * (0.6 + 0.8 * fbm(P, 45.0, seed + 64, 2)).reshape(U.shape)
        return d
    S, G, C = [], [], []
    for side in (0, 1):                                                       # 0: face w = 0, 1: face w = t
        U = ends_at(side)
        a_, b_ = lof(U), hif(U)                                                # what the edges have lost moves only the rows next to them: the grain stays straight
        V0 = a_ + (b_ - a_) * q[None, :]
        sl, sh_ = side_loss(U, 0), side_loss(U, 1)
        bw = np.minimum(0.045, 0.45 * (b_ - a_))
        V = V0 + np.minimum(sl, 0.8 * bw) * np.clip(1 - (V0 - a_) / bw, 0, 1) - np.minimum(sh_, 0.8 * bw) * np.clip(1 - (b_ - V0) / bw, 0, 1)
        L_, H_ = V[:, :1], V[:, -1:]

        def nz(fu, fv, sd, oc):
            P = np.stack([U * fu, V * fv, np.full(U.shape, seed * 2.7 + side * 9.1)], -1).reshape(-1, 3)
            return fbm(P, 1.0, seed + sd + side, oc).reshape(U.shape)
        r1, r2, r3 = nz(0.9, 135.0, 70, 3), nz(3.0, 260.0, 72, 2), nz(9.0, 11.0, 74, 3)      # furrows between the raised latewood, fine grain, soft patches
        fur = np.clip(0.56 - r1, 0, 1)
        crk = np.exp(-((nz(0.8, 30.0, 78, 2) - 0.5) / 0.010) ** 2) * ss((nz(3.0, 6.0, 84, 2) - 0.42) * 6)
        loss = 0.0050 * fur + 0.0009 * (1 - r2) + 0.0010 * ss((r3 - 0.5) * 4) + 0.0040 * crk
        e_end = np.minimum(U - U[:1], U[-1:] - U)
        thin = np.exp(-e_end / 0.028) * (0.10 + 0.42 * nz(4.0, 30.0, 80, 2))
        ed = np.minimum(V - L_, H_ - V)
        rr = 0.0014 + 0.0030 * nz(20.0, 0.0, 82, 2)
        arris = rr * (1 - np.sqrt(np.clip(1 - (np.clip(rr - ed, 0, None) / rr) ** 2, 0, 1)))
        st = np.zeros(U.shape)
        for (nu_, nv_) in nails:                                               # each nail sits in a little hollow, with a black streak along the grain
            r_ = np.exp(-((U - nu_) ** 2 + (V - nv_) ** 2) / 0.011 ** 2)
            loss = loss + 0.0016 * r_
            st = np.maximum(st, np.maximum(r_, 0.9 * np.exp(-(((U - nu_) / 0.05) ** 2 + ((V - nv_) / 0.013) ** 2))))
        loss = np.minimum(loss + thin * t + arris, 0.46 * t)
        base = cup * ((2 * q[None, :] - 1) ** 2 - 0.35) + bow * (1 - ((2 * U - u0 - u1) / (u1 - u0)) ** 2) + 0.0016 * np.sin(U * 4.1 + seed) * (2 * q[None, :] - 1)
        S.append(np.stack([U, V, base + (loss if side == 0 else t - loss)], -1))
        G.append(np.clip(np.exp(-e_end / 0.03) * 0.8 + 0.8 * np.exp(-ed / 0.006) * r3, 0, 1))
        C.append((st, np.clip(fur * 3.2 + crk * 0.9 - 0.1, 0, 1)))
    ring = np.concatenate([S[1], S[0][:, ::-1]], 1)                            # across the upper face, back under the lower one
    nr = 2 * nq
    V = ring.reshape(-1, 3)
    i, j = np.arange(ns - 1)[:, None], np.arange(nr)[None, :]
    Q = [np.stack([i * nr + j, (i + 1) * nr + j, (i + 1) * nr + (j + 1) % nr, i * nr + (j + 1) % nr], -1).reshape(-1, 4)]
    vv = V[Q[0], 1].reshape(ns - 1, nr, 4).copy()                              # across the grain: the true width, the two faces and the two edges each their own
    vv[:, nq:nr - 1] += 5.0
    vv[:, nq - 1, 2:] += t
    vv[:, nr - 1, :2] -= t
    LV = [vv.reshape(-1, 4)]
    LU = [V[Q[0], 0]]
    col = np.zeros((len(V), 4))
    col[:, 0] = tone
    col[:, 1] = np.concatenate([G[1], G[0][:, ::-1]], 1).ravel()
    col[:, 2] = np.concatenate([C[1][0], C[0][0][:, ::-1]], 1).ravel()
    col[:, 3] = np.concatenate([C[1][1], C[0][1][:, ::-1]], 1).ravel()
    VV, CC, n = [V], [col], len(V)
    kt = 5
    for e, row in ((0, 0), (1, ns - 1)):                                       # the end grain: layers that gave way at different lengths
        T_, B_ = S[1][row], S[0][row]
        idx = np.zeros((kt + 1, nq), np.int64)
        idx[0] = row * nr + np.arange(nq)
        idx[kt] = row * nr + nr - 1 - np.arange(nq)
        for k in range(1, kt):
            f = k / kt
            X = T_ * (1 - f) + B_ * f
            z = fbm(np.stack([X[:, 1] * 55.0, np.full(nq, f * 4.0), np.full(nq, seed + e * 5.0)], -1), 1.0, seed + 90 + e, 2) - 0.55
            X[:, 0] += (1.0 if e else -1.0) * z * (0.010 if ends[e] == "sawn" else 0.03)
            idx[k] = n + np.arange(nq)
            VV.append(X)
            cc = np.zeros((nq, 4))
            cc[:, 0], cc[:, 1], cc[:, 3] = tone, 0.9, 0.35
            CC.append(cc)
            n += nq
        qq = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
        Q.append(qq if e else qq[:, ::-1])                                     # same winding as the sides
        allV = np.concatenate(VV)
        LU.append(allV[Q[-1], 2] + allV[Q[-1], 0])
        LV.append(allV[Q[-1], 1])
    V, Q = np.concatenate(VV), np.concatenate(Q)
    LU, LV = np.concatenate(LU), np.concatenate(LV)
    a, b, c, d = (V[Q[:, k]] for k in range(4))
    if (np.einsum("ij,ij->i", a, np.cross(b, c)) + np.einsum("ij,ij->i", a, np.cross(c, d))).sum() < 0:
        Q, LU, LV = Q[:, ::-1], LU[:, ::-1], LV[:, ::-1]
    return {"V": V, "Q": Q, "uv": np.stack([LU + seed * 0.731, LV + seed * 0.377], -1), "cof": np.concatenate(CC)}


def _posed(B, O, U, Vv, W):
    """A board in the world: local (u, v, w) -> O + u U + v Vv + w W."""
    M = np.stack([unit(U), unit(Vv), unit(W)], 0)
    R = dict(B)
    R["V"] = B["V"] @ M + np.asarray(O, float)
    if np.linalg.det(M) < 0:
        R["Q"], R["uv"] = B["Q"][:, ::-1], B["uv"][:, ::-1]
    return R


class _Ground:
    """What a falling board can land on: a fine height map of everything laid so far, with the exact meshes behind it."""
    CELL = 0.0022

    def __init__(s, x0, x1, y0, y1):
        s.x0, s.y0 = x0, y0
        s.nx, s.ny = int((x1 - x0) / s.CELL) + 2, int((y1 - y0) / s.CELL) + 2
        s.H = np.full((s.nx, s.ny), -9.0)
        s.solids = []

    def add(s, name, tree, lo, hi):
        i0, i1 = max(0, int((lo[0] - s.x0) / s.CELL)), min(s.nx, int((hi[0] - s.x0) / s.CELL) + 2)
        j0, j1 = max(0, int((lo[1] - s.y0) / s.CELL)), min(s.ny, int((hi[1] - s.y0) / s.CELL) + 2)
        dn = (0.0, 0.0, -1.0)
        for i in range(i0, i1):
            x = s.x0 + i * s.CELL
            for j in range(j0, j1):
                h = tree.ray_cast((x, s.y0 + j * s.CELL, 1.7), dn, 2.0)[0]
                if h is not None and h.z > s.H[i, j]:
                    s.H[i, j] = h.z
        s.solids.append((name, tree, np.asarray(lo, float), np.asarray(hi, float)))

    def add_mesh(s, name, V, F):
        from mathutils.bvhtree import BVHTree
        s.add(name, BVHTree.FromPolygons(V.tolist(), F.tolist()), V.min(0), V.max(0))

    def height(s, P):
        fi = np.clip((P[:, 0] - s.x0) / s.CELL, 0, s.nx - 2)
        fj = np.clip((P[:, 1] - s.y0) / s.CELL, 0, s.ny - 2)
        i, j = fi.astype(int), fj.astype(int)
        return np.maximum(np.maximum(s.H[i, j], s.H[i + 1, j]), np.maximum(s.H[i, j + 1], s.H[i + 1, j + 1]))

    def below(s, p):
        """(name, height) of the highest surface straight below the point p, looked for from 30 mm above it so a touching one is found."""
        best = ("nothing", -9.0)
        for nm, tr, lo, hi in s.solids:
            if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1]:
                h = tr.ray_cast((float(p[0]), float(p[1]), float(p[2]) + 0.03), (0.0, 0.0, -1.0), 1.5)[0]
                if h is not None and h.z > best[1]:
                    best = (nm, h.z)
        return best


def _rest_plane(X, g):
    """The plane a + b x + c y that is lowest at the origin (the centre of mass) and not below g at any point X: where a rigid board comes to rest on
    its supports. Returns (a, b, c) and the three touching points; an index below 0 means it would tip off."""
    A = np.vstack([X, [[-30.0, -30.0], [30.0, -30.0], [0.0, 40.0]]])
    gg = np.r_[g, [-500.0] * 3]
    n = len(X)
    tri = [n, n + 1, n + 2]
    p = np.zeros(3)
    for _ in range(400):
        M = np.column_stack([np.ones(3), A[tri]])
        p = np.linalg.solve(M, gg[tri])
        r = gg - (p[0] + A @ p[1:])
        k = int(np.argmax(r))
        if r[k] < 1e-7:
            break
        lam = np.linalg.solve(M.T, np.array([1.0, 0.0, 0.0]))
        mu = np.linalg.solve(M.T, np.array([1.0, A[k, 0], A[k, 1]]))
        rt = np.where(mu > 1e-12, lam / np.where(mu > 1e-12, mu, 1), np.inf)
        new = list(tri)
        new[int(np.argmin(rt))] = k
        if abs(np.linalg.det(np.column_stack([np.ones(3), A[new]]))) < 1e-12:
            gg[k] -= 1e-5
            continue
        tri = new
    return p, [t if t < n else -1 for t in tri]


def _lay_down(name, parts, gr, log, mass=None, sink=0.0004):
    """Let a rigid group of parts (dicts with V) come to rest on the ground `gr` without sliding. `mass`: the parts that bear (default all)."""
    bear = parts if mass is None else [parts[i] for i in mass]
    tri = [-1]
    for it in range(16):
        P = np.concatenate([p["V"] for p in bear])
        c = P.mean(0)
        H = gr.height(P)
        ok = H > -5
        pl, tri = _rest_plane(P[ok, :2] - c[:2], (H - P[:, 2])[ok])
        mg = math.hypot(pl[1], pl[2])
        f = min(1.0, 0.25 / max(mg, 1e-9))
        R = rotm((pl[2], -pl[1], 0.0), math.atan(mg * f)) if mg > 1e-7 else np.eye(3)
        for p in parts:
            p["V"] = (p["V"] - c) @ R.T + c + np.array([0, 0, pl[0] if f == 1.0 else 0.0])
        if mg < 2e-5 and abs(pl[0]) < 2e-5:
            break
    P = np.concatenate([p["V"] for p in bear])
    near = np.nonzero(P[:, 2] - gr.height(P) < 0.006)[0]
    if min(tri) < 0 or not len(near):                                          # its centre of mass is off the tomb
        log.append((name, "TIPS OFF"))
        for p in parts:
            p["V"] = p["V"] - np.array([0, 0, 99.0])
        return parts
    ex = [gr.below(P[i]) for i in near]
    g = np.array([P[i, 2] - e[1] for i, e in zip(near, ex)])
    dz = g.min() + sink
    for p in parts:
        p["V"] = p["V"] - np.array([0, 0, dz])
    by = {}
    for i, e, v in zip(near, ex, g - dz):
        if e[0] not in by or v < by[e[0]][0]:
            by[e[0]] = (v, P[i, 0], P[i, 1])
    log.append((name, "; ".join(f"{k} {v[0] * 1000:+.1f} mm" for k, v in sorted(by.items(), key=lambda z: z[1][0]) if v[0] < 0.004)))
    return parts


def _drop(P, gr, sink=0.0004):
    """Height to add so that the lowest clearance of the points P above the ground is -sink (no turning)."""
    g = P[:, 2] - gr.height(P)
    return -min(P[k, 2] - gr.below(P[k])[1] for k in np.argsort(g)[:400]) - sink


def _push(P, d, trees, reach=0.2, sink=0.0004):
    """How far the points P can slide along d before they touch one of the trees (then `sink` further)."""
    best = None
    d = unit(d)
    for p in P:
        for t in trees:
            h = t.ray_cast(tuple(float(a) for a in p - d * 0.05), tuple(d), reach + 0.05)
            if h[0] is not None and (best is None or h[3] - 0.05 < best):
                best = h[3] - 0.05
    return 0.0 if best is None else best + sink


def _nail(out, p, n, seed, up=0.0, r=0.0062, tip=0.0, bend=0.0):
    """A hand-made nail with a faceted rose head at p on a face with normal n, standing `up` proud; or, with tip > 0, only its rusted point coming
    through the face. Appends (V, Q, T) to out."""
    rng = random.Random(seed)
    n = unit(n)
    a = unit(np.cross(n, (0.31, 0.52, 0.79)))
    b = np.cross(n, a)
    p = np.asarray(p, float)
    h0 = rng.uniform(0, 6.28)
    side = a * math.cos(h0) + b * math.sin(h0)
    if tip > 0:
        pts = [p - n * 0.004, p + n * tip * 0.5 + side * bend * 0.2, p + n * tip * 0.85 + side * bend * 0.75, p + n * tip + side * bend * 1.3]
        out.append(loft(pts, [0.0021, 0.0019, 0.0013, 0.0004], [0.0019, 0.0017, 0.0012, 0.0004], sides=7, step=0.003, up=tuple(a)))
        return
    hp = p + n * up + side * bend
    if up > 0.002:
        out.append(loft([p - n * 0.004, p + n * up * 0.5 + side * bend * 0.35, hp], [0.0021] * 3, [0.002] * 3, sides=7, step=0.003, up=tuple(a)))
    tl = unit(n + side * (bend / max(up, 0.01)) * 0.8 + a * rng.uniform(-0.12, 0.12) + b * rng.uniform(-0.12, 0.12))
    a = unit(np.cross(tl, b))
    b = np.cross(tl, a)
    m = 12
    ph = np.linspace(0, 2 * np.pi, m, endpoint=False) + rng.uniform(0, 1)
    irr = np.array([rng.uniform(0.82, 1.1) for _ in range(m)])
    fac = 1 + 0.05 * np.cos(4 * ph)
    V, rings = [], [(0.72, -0.0016), (0.98, -0.0007), (1.0, 0.0004), (0.80, 0.0017), (0.42, 0.0029)]
    for (k, z) in rings:
        rr = r * k * (1 + (irr - 1) * min(1, k * 1.2)) * fac
        V.append(hp + np.outer(np.cos(ph) * rr, a) + np.outer(np.sin(ph) * rr, b) + tl * z)
    V = np.vstack(V + [[hp + tl * 0.0034], [hp - tl * 0.0016]])
    j = np.arange(m)
    Q = np.concatenate([np.stack([k * m + j, k * m + (j + 1) % m, (k + 1) * m + (j + 1) % m, (k + 1) * m + j], -1) for k in range(len(rings) - 1)])
    e = len(rings) - 1
    T = np.concatenate([np.stack([e * m + j, e * m + (j + 1) % m, np.full(m, len(V) - 2)], -1), np.stack([(j + 1) % m, j, np.full(m, len(V) - 1)], -1)])
    out.append((V, Q, T))


def _strap(out, path, nrm, w, t, seed, step=0.004):
    """A flat iron strap along `path` with face normals `nrm` (one per point), w wide and t thick, its edges eaten by rust and its ends rounded."""
    K = np.column_stack([np.asarray(path, float), np.asarray(nrm, float)])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K[:, :3], axis=0), axis=1))]
    s = np.linspace(0, d[-1], max(8, int(d[-1] / step)))
    C = np.stack([np.interp(s, d, K[:, k]) for k in range(6)], 1)
    for _ in range(3):
        C[1:-1] = 0.25 * C[:-2] + 0.5 * C[1:-1] + 0.25 * C[2:]
    P, N = C[:, :3], unit(C[:, 3:])
    T = unit(np.gradient(P, axis=0))
    B = unit(np.cross(N, T))
    N = np.cross(T, B)
    e = np.minimum(s, d[-1] - s)
    hw = w / 2 * np.sqrt(np.clip(1 - (1 - np.clip(e / (w * 0.55), 0, 1)) ** 2, 0.02, 1))
    m = 9
    f = np.linspace(-1, 1, m)
    q = np.stack([s * 60, s * 0, s * 0 + seed], -1)
    L_, R_ = (hw * (1 - 0.60 * np.clip(fbm(q, 1.0, seed + k, 3) - 0.42, 0, 1)) for k in (1, 2))
    Y = np.where(f[None, :] < 0, f[None, :] * L_[:, None], f[None, :] * R_[:, None])
    bot = P[:, None, :] + Y[..., None] * B[:, None, :]
    nz = (fbm(bot.reshape(-1, 3), 120.0, seed + 5, 3) - 0.5).reshape(Y.shape)
    top = bot + (t * (1 - 0.55 * np.abs(f[None, :]) ** 6) + 0.0016 * nz)[..., None] * N[:, None, :]
    ring = np.concatenate([top, bot[:, ::-1]], 1)
    n, nr = len(s), 2 * m
    i, j = np.arange(n - 1)[:, None], np.arange(nr)[None, :]
    Q = np.stack([i * nr + j, (i + 1) * nr + j, (i + 1) * nr + (j + 1) % nr, i * nr + (j + 1) % nr], -1).reshape(-1, 4)
    caps = [np.stack([r * nr + np.arange(m - 1), r * nr + np.arange(1, m), r * nr + nr - 1 - np.arange(1, m), r * nr + nr - 1 - np.arange(m - 1)], -1) for r in (0, n - 1)]
    out.append((ring.reshape(-1, 3), np.concatenate([Q] + caps), None))


def _oak_object(col, name, parts, mat):
    """Join boards into one object, with their grain uv and colours, and crisp arrises."""
    A = Acc()
    for p in parts:
        A.add(p["V"], p["Q"])
    ob = make(col, name, A, mat, recalc=False)
    me = ob.data
    uv = np.concatenate([p["uv"] for p in parts]).reshape(-1, 2).astype(np.float32)
    if len(me.loops) == len(uv):
        me.uv_layers.new(name="h2uv").data.foreach_set("uv", uv.ravel())
    else:
        print(f"PART STATS Error: {name} lost faces, no grain uv ({len(me.loops)} / {len(uv)})")
    me.color_attributes.new("cof", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.concatenate([p["cof"] for p in parts]).astype(np.float32).ravel())
    me.set_sharp_from_angle(angle=math.radians(48))
    return ob


def oak_coffin(col, x0, x1, yc, seed):
    """A shouldered oak coffin, centuries old, half collapsed. The two floor boards lie on the tomb and the wall side still stands nailed to them;
    the front side has gone over outwards, its foot caught on the floor, its top edge down on the stone. Both ends have sprung. The lid has slid down
    the slope from the standing side to the fallen one and split; its foot half broke off and fell in. Nothing is placed by eye: each loose board is let
    down on what lies below it until it rests on three points round its centre of mass (_lay_down), and the clearances are printed."""
    from mathutils.bvhtree import BVHTree
    rng = random.Random(seed)
    log, iron = [], []
    L = x1 - x0
    O = np.array([x0, yc, 0.0])
    SH, T0, HS = 0.46, 0.026, 0.305                                            # shoulder from the head end, board thickness, height of the sides
    ks, hw = np.array([0.0, SH, L]), np.array([0.170, 0.272, 0.130])

    def half(u):
        return np.interp(u, ks, hw)

    gr = _Ground(x0 - 0.15, x1 + 0.15, yc - 0.62, yc + 0.42)
    _ledge_z(np.array([[x0, yc]]))                                             # fills the cache of the room's ledge meshes
    for tr in _LG["trees"]:
        if tr.ray_cast((x0 + L / 2, yc, 1.6), (0.0, 0.0, -1.0), 2.0)[0] is not None:
            gr.add("tomb", tr, (x0 - 0.15, yc - 0.62, 0.0), (x1 + 0.15, yc + 0.42, 1.0))
    if not gr.solids:
        gr.add_mesh("tomb", np.array([(x0 - 0.2, yc - 0.5, LTOP), (x1 + 0.2, yc - 0.5, LTOP), (x1 + 0.2, yc + 0.4, LTOP), (x0 - 0.2, yc + 0.4, LTOP)]), np.array([[0, 1, 2, 3]]))
    bare = _Ground(x0 - 0.15, x1 + 0.15, yc - 0.62, yc + 0.42)                  # the tomb alone
    bare.H, bare.solids = gr.H.copy(), list(gr.solids)
    up, ex, ey = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])

    def solid(name, parts):
        for p in parts:
            gr.add_mesh(name, p["V"], p["Q"])

    def tree_of(p):
        return BVHTree.FromPolygons(p["V"].tolist(), p["Q"].tolist())

    # ---- the floor: two boards side by side, flat on the tomb
    fl = []
    for k, sg in enumerate((1, -1)):
        lo, hi = ((lambda u: 0.002 + 0 * u), half) if sg > 0 else ((lambda u: -half(u)), (lambda u: -0.002 + 0 * u))
        B = coffin_board(0.0, L, lo, hi, T0, seed + 1 + k, amp=(0.02, 0.025), edge=(0.003, 0.003), bites=1, cup=0.0015, checks=3, tone=0.2)
        B = _posed(B, O + up * 0.7, ex, ey, up)
        _lay_down(f"floor board {k + 1}", [B], gr, log)
        fl.append(B)
    solid("floor", fl)
    ftree = [tree_of(p) for p in fl]
    ztop = float(np.median([gr.below((x0 + u, yc + 0.1, 0.75))[1] for u in np.linspace(0.2, L - 0.2, 9)]))

    # ---- the standing side (against the wall): a short board from head to shoulder and a long one to the foot, nailed to the floor's edge
    side = []
    for k, (ua, ub) in enumerate(((0.0, SH), (SH, L))):
        pa, pb = np.array([ua, half(ua), 0.0]), np.array([ub, half(ub), 0.0])
        ln = float(np.linalg.norm(pb - pa))
        e = (pb - pa) / ln
        n = np.array([-e[1], e[0], 0.0])
        lean = math.radians((2.2, 1.4)[k])
        vv, ww = up * math.cos(lean) + n * math.sin(lean), n * math.cos(lean) - up * math.sin(lean)
        nl = [(u, 0.013) for u in np.arange(0.07, ln - 0.03, 0.2)]
        B = coffin_board(-0.004 if k == 0 else 0.002, ln + (0.0 if k == 0 else 0.012), 0.0, HS, T0 - 0.001, seed + 5 + k, amp=(0.010, 0.013), edge=(0.002, 0.010), bites=4,
                         cup=-0.002, checks=5, nails=nl, tone=0.45)
        B = _posed(B, O + pa + n * 0.02 + up * 0.7, e, vv, ww)
        B["V"] += up * _drop(B["V"], bare)
        for sink in (0.0004, 0.0):                                             # press it against the edge of the floor, then measure
            low = B["V"][B["V"][:, 2] < ztop - 0.004]
            g2 = _push(low, -n, ftree, sink=sink)
            if sink:
                B["V"] -= n * g2
                B["V"] += up * _drop(B["V"], bare)
        bot = [p[2] - bare.below(p)[1] for p in B["V"][np.argsort(B["V"][:, 2])[:60]]]
        log.append((f"standing side, {('head', 'foot')[k]} board", f"tomb {min(bot) * 1000:+.1f} mm; nailed to the floor's edge {g2 * 1000:+.1f} mm"))
        B["frame"] = (O + pa, e, n, ln)
        side.append(B)
    stree = [tree_of(p) for p in side]

    # ---- the ends: both sprung outwards, still held by a nail and the irons at the wall corner
    ends = []
    for k, (u, sx, deg) in enumerate(((0.016, -1, 8.0), (L - 0.016, 1, 7.0))):
        h = float(half(u))
        lean, yaw = math.radians(deg), math.radians((-2.5, 3.0)[k])
        uu = ey * math.cos(yaw) + ex * math.sin(yaw)
        out_ = unit(np.cross(uu, up)) * sx
        vv, ww = up * math.cos(lean) + out_ * math.sin(lean), out_ * math.cos(lean) - up * math.sin(lean)
        B = coffin_board(-h + 0.004, h - 0.003, 0.0, HS - T0, T0 - 0.002, seed + 9 + k, amp=(0.022, 0.006), edge=(0.002, 0.012), bites=2, cup=0.003, checks=5,
                         nails=[(h - 0.05, 0.05), (h - 0.05, 0.2)], tone=0.5)
        B = _posed(B, O + ex * (u - sx * 0.014) + up * 0.75, uu, vv, ww)
        for sink in (0.0004, 0.0):
            B["V"] += up * _drop(B["V"], gr)
            g2 = _push(B["V"][B["V"][:, 1] > yc + h - 0.03], ey, stree, sink=sink)
            if sink:
                B["V"] += ey * g2
        bot = min((p[2] - gr.below(p)[1], gr.below(p)[0]) for p in B["V"][np.argsort(B["V"][:, 2])[:60]])
        log.append((f"{('head', 'foot')[k]} end", f"{bot[1]} {bot[0] * 1000:+.1f} mm; nailed to the standing side {g2 * 1000:+.1f} mm"))
        ends.append(B)
    etree = [tree_of(p) for p in ends]
    solid("standing side", side)
    solid("head end", ends[:1])
    solid("foot end", ends[1:])

    # ---- the fallen side: the long board went over outwards (inner face up, its foot still on the floor), then the short one across its end
    def fallen(name, ua, ub, inward, along, yaw, sd, **kw):
        pa, pb = np.array([ua, -half(ua), 0.0]), np.array([ub, -half(ub), 0.0])
        ln = float(np.linalg.norm(pb - pa))
        e = rotm((0, 0, 1), math.radians(yaw)) @ ((pb - pa) / ln)
        n = np.array([e[1], -e[0], 0.0])
        nl = [(u, 0.013) for u in np.arange(0.08, ln - 0.03, 0.2)]
        B = coffin_board(0.0, ln, 0.0, HS, T0 - 0.001, sd, nails=nl, tone=0.6, **kw)
        o_ = O + pa - n * inward + e * along + up * 0.85
        B = _posed(B, o_, e, n, -up)
        pins = {"V": np.array([o_ + e * u + n * v for u, v in nl])}
        _lay_down(name, [B, pins], gr, log, mass=[0])
        tr = tree_of(B)
        for i, p in enumerate(pins["V"]):                                      # the nails that held it to the floor stick up through it
            hit = tr.ray_cast((p[0], p[1], 1.2), (0, 0, -1.0), 2.0)[0]
            if hit is not None and i % 4 != 2:
                _nail(iron, hit, (0.1, 0.05, 1.0), sd * 10 + i, tip=rng.uniform(0.010, 0.024), bend=rng.uniform(0.0, 0.010))
        solid(name, [B])
        return B
    longb = fallen("fallen side, long board", SH, L, 0.062, 0.02, 1.2, seed + 13, amp=(0.02, 0.03), edge=(0.006, 0.009), bites=4, cup=0.004, checks=6)
    shortb = fallen("fallen side, short board", 0.0, SH, 0.085, 0.035, 9.0, seed + 14, amp=(0.02, 0.016), edge=(0.006, 0.010), bites=3, cup=0.004, checks=5)

    # ---- grave dust: a low crumbled heap on the floor inside
    us, vs = np.arange(0.05, L - 0.05, 0.0045), np.arange(-0.25, 0.262, 0.0045)
    UU, VV = np.meshgrid(us, vs, indexing="ij")
    Pn = np.stack([UU.ravel(), VV.ravel(), np.full(UU.size, 4.4)], -1)

    def nz(f, sd, oc):
        return fbm(Pn, f, seed + sd, oc).reshape(UU.shape)
    inn = np.minimum(half(UU) - 0.004 - np.abs(VV), np.minimum(UU - 0.04, L - 0.05 - UU))
    hh = 0.034 * (nz(4.2, 30, 3) - 0.40) + 0.012 * np.exp(-((VV - 0.2) / 0.06) ** 2) + 0.005 * np.exp(-((UU - 1.0) / 0.5) ** 2)
    hh = np.minimum(hh, 0.0035 + 0.10 * np.clip(inn, 0, 1) + 0.010 * (VV > 0))
    for v0, sl, h_, ua, ub, w_ in ((-0.045, 0.10, 0.030, 0.78, 1.34, 0.017), (0.060, -0.07, 0.034, 0.86, 1.46, 0.019), (0.015, 0.9, 0.024, 0.98, 1.16, 0.014)):      # long low humps: what the shroud still covers
        along = ss((UU - ua) / 0.06) * ss((ub - UU) / 0.08) * (0.55 + 0.9 * (nz(9.0, 36, 2) - 0.2))
        hh = np.maximum(hh, 0.004 + h_ * along * np.exp(-((VV - v0 - sl * (UU - 1.05) - 0.03 * (nz(5.0, 37, 2) - 0.5)) / w_) ** 2) - 0.004 * (along < 0.02))
    hh = hh + (hh > 0.0004) * (0.016 * np.clip(nz(48.0, 31, 3) - 0.46, 0, 1) + 0.010 * np.clip(nz(120.0, 33, 2) - 0.5, 0, 1))
    X = np.stack([x0 + UU.ravel(), yc + VV.ravel(), ztop - 0.0015 + hh.ravel()], -1)
    idx = np.arange(UU.size).reshape(UU.shape)
    Qd = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    dustV, dustF = _clipd(X, np.concatenate([Qd[:, [0, 1, 2]], Qd[:, [0, 2, 3]]]), np.minimum(hh, inn * 0.5).ravel())
    gr.add_mesh("dust", dustV, dustF)

    # ---- scraps of the shroud: the same cloth solver as the rags, dropped into the open coffin before the lid is laid
    tmp = [_oak_object(col, PRE + "OakCoffinTmp", fl, mat_oakrot()),
           make(col, PRE + "OakCoffinTmpD", (dustV, np.zeros((0, 4), np.int64), dustF), mat_coffin_dust(), recalc=False)]
    bpy.context.view_layer.update()
    sh = Acc()
    rag(sh, (x0 + 1.07, yc + 0.03, ztop), (0.46, 0.27), seed + 41, ang=0.22)
    for o in tmp:
        me = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.meshes.remove(me)
    sV, _, sT = sh.arrays()                                                    # (without its loose threads), torn back to a ragged scrap
    sV[:, 2] += 0.0012
    su, sv = ((sV[:, 0] - x0 - 1.07) * 0.976 + (sV[:, 1] - yc - 0.03) * 0.218) / 0.225, ((sV[:, 1] - yc - 0.03) * 0.976 - (sV[:, 0] - x0 - 1.07) * 0.218) / 0.135
    sP = np.column_stack([sV[:, 0], sV[:, 1], np.zeros(len(sV))])
    sV, sT = _clipd(sV, sT, 1.0 - np.hypot(su, sv) - 1.1 * (fbm(sP, 11.0, seed + 43, 3) - 0.5) - 0.30 * (fbm(sP, 60.0, seed + 44, 2) - 0.5) - 0.12 * (fbm(sP, 190.0, seed + 45, 1) - 0.5))
    cg = np.array([p[2] - gr.below(p)[1] for p in sV[::37]])
    gr.add_mesh("shroud", sV, sT)
    log.append(("shroud", f"{np.median(cg) * 1000:+.1f} mm (median) over the dust, {np.percentile(cg, 5) * 1000:+.1f} to {np.percentile(cg, 95) * 1000:+.1f} mm in its folds"))

    # ---- the lid. Local frame: u from the head, v across (+ towards the wall), w up; its underside is w = 0
    def lidh(u):
        return np.interp(u, ks, hw + 0.036)

    def split(u):
        return 0.004 + 0.007 * np.sin(u * 7.0) + 0.004 * np.sin(u * 19.0 + 1)

    def group(parts, pins, u0_, y0_, yaw, tilt, pitch=0.0):
        """Pose lid parts together: tilt lowers the front edge, pitch lowers the head."""
        R = rotm((0, 0, 1), math.radians(yaw)) @ rotm((1, 0, 0), math.radians(tilt)) @ rotm((0, 1, 0), math.radians(-pitch))
        of = np.array([x0 + u0_, yc + y0_, 1.25])
        return [_posed(p, of, R[:, 0], R[:, 1], R[:, 2]) for p in parts], {"V": np.asarray(pins, float).reshape(-1, 3) @ R.T + of}

    def lid_nails(sg, ua, ub, inset=0.047):
        return [(u, sg * (float(lidh(u)) - inset)) for u in np.arange(ua, ub, 0.19)]

    def lift(B, pts):
        """Height of a board's upper face (still in its own frame) at points (u, v)."""
        tr = tree_of(B)
        hs = [tr.ray_cast((float(u), float(v), 0.2), (0, 0, -1.0), 0.5)[0] for u, v in pts]
        return [T0 if h is None else h.z for h in hs]
    # the foot half of the front lid board: its broken end dropped into the coffin, its foot still up on the end board
    nlF = lid_nails(-1, 1.12, L, 0.04)
    BF = coffin_board(0.98, L + 0.03, lambda u: -lidh(u), lambda u: split(u) - 0.006, T0 - 0.002, seed + 21, ends=("snapped", "sawn"), amp=(0.15, 0.014), edge=(0.007, 0.004), bites=2,
                      cup=0.002, checks=5, nails=nlF, tone=0.75)
    zz = lift(BF, nlF)
    (BF,), pF = group([BF], [(u, v, z) for (u, v), z in zip(nlF, zz)] + [(u, v, z + 0.1) for (u, v), z in zip(nlF, zz)], 0.07, 0.072, -1.5, 0.0, 14.5)
    _lay_down("lid, foot half, front board (fallen in)", [BF, pF], gr, log, mass=[0])
    solid("fallen-in lid board", [BF])
    # the head part: two boards held by two battens, split along the joint, slid down from the standing side to the fallen one
    batt = [(0.27, 0.20), (0.69, 0.17)]
    nA = lid_nails(1, 0.16, 1.0) + [(u, v) for u, _ in batt for v in (0.05, 0.15)]
    nB = lid_nails(-1, 0.13, 0.75) + [(u, -v) for u, _ in batt for v in (0.05, 0.16)]
    BA = coffin_board(-0.03, 1.13, lambda u: split(u) + 0.0015, lidh, T0, seed + 22, ends=("sawn", "snapped"), amp=(0.016, 0.17), edge=(0.004, 0.008), bites=2, cup=0.0025, checks=6, nails=nA, tone=0.85)
    BB = coffin_board(-0.03, 0.86, lambda u: -lidh(u), lambda u: split(u) - 0.0015, T0, seed + 23, ends=("sawn", "snapped"), amp=(0.022, 0.15), edge=(0.010, 0.004), bites=3, cup=0.003, checks=6,
                      nails=nB, tone=0.7)
    zA, zB = lift(BA, nA), lift(BB, nB)
    turn, shiftB = rotm((0, 0, 1), math.radians(1.3)), np.array([0.012, -0.003, -0.002])      # the split stands open towards the break
    BB["V"] = BB["V"] @ turn.T + shiftB
    parts = [BA, BB]
    for k, (u, h) in enumerate(batt):
        C = coffin_board(-h, h - 0.01, -0.034, 0.034, 0.019, seed + 25 + k, amp=(0.006, 0.008), edge=(0.002, 0.002), bites=1, cup=0.0, checks=2, tone=0.3)
        parts.append(_posed(C, (u, 0.0, -0.0196), ey, -ex, up))
    heads = [(u, v, z) for (u, v), z in zip(nA, zA)] + [tuple(np.array([u, v, z]) @ turn.T + shiftB) for (u, v), z in zip(nB, zB)]
    tAB = [tree_of(BA), tree_of(BB)]

    def top_at(u, v):
        hs = [tr.ray_cast((float(u), float(v), 0.2), (0, 0, -1.0), 0.5)[0] for tr in tAB]
        hs = [h.z for h in hs if h is not None and h.z > T0 * 0.6]
        return max(hs) if hs else float("nan")
    # two iron straps across the lid, still bridging the split, their ends turned down where they once went round the sides
    li = []
    for k, u in enumerate((0.155, 0.605)):
        vv_ = np.arange(-float(lidh(u)) + 0.004, float(lidh(u)) - 0.004, 0.006)
        us_ = u + 0.004 * np.sin(vv_ * 9)
        z_ = np.array([top_at(a, v) for a, v in zip(us_, vv_)])
        ok = ~np.isnan(z_)
        z_ = np.interp(vv_, vv_[ok], z_[ok])
        z_ = np.array([z_[max(0, i - 2):i + 3].max() for i in range(len(z_))]) + 0.0002
        pth = list(zip(us_, vv_, z_))
        a, v, z = pth[-1]
        pth += [(a, v + 0.008, z - 0.002), (a, v + 0.0115, z - 0.011), (a, v + 0.012, z - 0.040)]
        _strap(li, pth, [(0, 0, 1.0)] * len(vv_) + [(0, 0.5, 0.9), (0, 1.0, 0.2), (0, 1.0, 0.0)], 0.026, 0.0026, seed + 50 + k)
        for v in (-0.17, -0.07, 0.07, 0.19):
            if abs(v) < float(lidh(u)) - 0.02:
                i = int(np.argmin(np.abs(vv_ - v)))
                _nail(li, (us_[i], v, z_[i] + 0.0026), (0, 0, 1.0), seed * 3 + k * 10 + i, r=0.0056)
    for i, p in enumerate(heads):
        _nail(li, p, (0, 0, 1.0), seed * 5 + i, up=(0.011 if i in (2, 13) else 0.0), bend=(0.004 if i in (2, 13) else 0.0))
    # the name plate, nailed to the wall-side board, one corner sprung
    pw, ph = 0.205, 0.125
    txt = text_field([("ANNA LISBET", 0.86), ("OBIIT", 0.62), ("1712", 0.9)], 0.0026, pw, ph, 1)

    def engraved(X_, Y_, d):
        return -0.0013 * sample_field(txt, pw, ph, X_ + pw / 2, ph / 2 - Y_) + 0.0009 * np.exp(-((d - 0.006) / 0.0016) ** 2)
    tp, bd = plate(pw / 2, ph / 2, 0.0, lambda d: 0.0020 + 0 * d, engraved, rc=0.016, step=0.0007, inset=0.0006)
    n1 = len(tp[0])
    mark = np.r_[sample_field(txt, pw, ph, tp[0][:, 0] + pw / 2, ph / 2 - tp[0][:, 1]), np.zeros(len(bd[0]))]
    Vp = np.vstack([tp[0], bd[0]])
    Vp[:n1, 2] += 0.0011 * (fbm(tp[0], 55.0, seed + 60, 3) - 0.5) - 0.0005 * ss((fbm(tp[0], 210.0, seed + 61, 2) - 0.66) * 8)
    cr = np.clip((Vp[:, 0] / (pw / 2) - Vp[:, 1] / (ph / 2)) - 1.05, 0, 1)
    Vp[:, 2] += 0.014 * cr ** 1.6
    pc = np.array([0.415, 0.118])
    zp = np.nanmax([top_at(pc[0] + a, pc[1] + b) for a in np.linspace(-0.1, 0.1, 21) for b in np.linspace(-0.06, 0.06, 13)])
    Rp = rotm((0, 0, 1), 0.035)
    to_lid = np.array([pc[0], pc[1], zp - 0.0004])
    Vp = Vp @ Rp.T + to_lid
    for k, (a, b) in enumerate(((-0.088, 0.050), (0.088, 0.050), (-0.088, -0.050))):
        _nail(li, np.array([a, b, 0.0026]) @ Rp.T + to_lid, (0, 0, 1.0), seed * 9 + k, r=0.0042)
    cnt = [len(v) for v, _, _ in li]
    parts, pin = group(parts, np.vstack([v for v, _, _ in li] + [Vp]), 0.105, 0.030, 1.6, 25.0)
    _lay_down("lid, head part (two boards on two battens)", parts + [pin], gr, log, mass=[0, 1, 2, 3])
    off = 0
    for (v, q_, t_), n_ in zip(li, cnt):
        iron.append((pin["V"][off:off + n_], q_, t_))
        off += n_
    pV, pQ, pT = pin["V"][off:], np.vstack([tp[1], bd[1] + n1]), bd[2] + n1
    solid("lid head part", parts)
    # the foot half of the wall-side lid board: short, still about where it was, on the standing side and the foot end
    nlC = lid_nails(1, 1.62, L, 0.04) + [(L - 0.01, 0.03)]
    BC = coffin_board(1.40, L + 0.035, lambda u: split(u) + 0.004, lidh, T0 - 0.001, seed + 28, ends=("snapped", "sawn"), amp=(0.13, 0.016), edge=(0.005, 0.005), bites=1, cup=0.002, checks=4,
                      nails=nlC, tone=0.8)
    zC = lift(BC, nlC)
    (BC,), pC = group([BC], [(u, v, z) for (u, v), z in zip(nlC, zC)] + [(u, v, z + 0.1) for (u, v), z in zip(nlC, zC)], -0.012, 0.098, -3.2, 0.0)
    _lay_down("lid, foot half, wall-side board", [BC, pC], gr, log, mass=[0])
    solid("lid foot board", [BC])
    for P_, sd in ((pF["V"], 300), (pC["V"], 400)):
        n_ = len(P_) // 2
        for i in range(n_):
            _nail(iron, P_[i], P_[n_ + i] - P_[i], seed * 7 + sd + i, up=(0.012 if i == 1 else 0.0), bend=(0.005 if i == 1 else 0.0))

    # ---- nails along the top of the standing side, where the lid tore off them, and the irons at the two wall corners
    for k, B in enumerate(side):
        o_, e, n, ln = B["frame"]
        for i, u in enumerate(np.arange(0.10, ln - 0.04, 0.19)):
            p = o_ + e * u + n * 0.016
            h = stree[k].ray_cast((p[0], p[1], 1.2), (0, 0, -1.0), 1.0)[0]
            if h is not None and gr.below((h.x, h.y, 1.3))[1] < h.z + 0.002:
                _nail(iron, h, (0.08, -0.1, 1.0), seed * 11 + k * 20 + i, tip=rng.uniform(0.008, 0.02), bend=rng.uniform(0.001, 0.009))
    for k in (0, 1):
        sx, ue = (-1, 0.0) if k == 0 else (1, L)
        o_, e, n, ln = side[k]["frame"]
        for lv, z in enumerate((ztop + 0.07, ztop + 0.215)):
            pth, nr_, m_ = [], [], 0
            for y in np.arange(yc - 0.03, yc + float(half(ue)) - 0.006, 0.008):
                h = etree[k].ray_cast((x0 + ue + sx * 0.3, y, z), (-sx, 0, 0), 0.6)[0]
                if h is not None:
                    pth.append(np.array(h) + np.array([sx * 0.0006, 0, 0]))
                    nr_.append((sx, 0, 0.0))
            m_ = len(pth)
            for a in np.arange(0.012, 0.17, 0.008):
                p = o_ + e * (a if k == 0 else ln - a) + n * 0.2
                h = stree[k].ray_cast((p[0], p[1], z), tuple(-n), 0.4)[0]
                if h is not None:
                    if len(pth) == m_ and m_:
                        pth.append(np.array([pth[-1][0] * 0.65 + h.x * 0.35 + sx * 0.006, h.y - 0.004, z]))
                        nr_.append(unit((sx, 1.0, 0)))
                    pth.append(np.array(h) + n * 0.0006)
                    nr_.append(n)
            if m_ > 6:
                _strap(iron, pth, nr_, 0.024, 0.0026, seed + 70 + k * 3 + lv)
                for i in (2, 9, 15):
                    if i < m_:
                        _nail(iron, pth[i] + np.array([sx * 0.0026, 0, 0]), (sx, 0, 0.1), seed * 17 + k * 30 + lv * 7 + i, r=0.0056)
    lo_ = []                                                                   # a corner iron that dropped off the front, lying on the stone
    _strap(lo_, [(a, 0, 0.004 * math.sin(a * 22)) for a in np.linspace(0, 0.13, 12)] + [(0.139, 0.0, 0.006), (0.143, 0.004, 0.016), (0.146, 0.006, 0.05)],
           [(0, 0, 1.0)] * 12 + [(-0.5, 0, 0.8), (-1, 0, 0.1), (-1, 0, 0)], 0.024, 0.0026, seed + 80)
    ip = {"V": lo_[0][0] @ rotm((0, 0, 1), 2.98).T + np.array([x0 + 1.95, yc - 0.462, 0.75])}
    _lay_down("loose corner iron", [ip], gr, log)
    iron.append((ip["V"], lo_[0][1], None))

    # ---- splinters and crumbs of rotten wood round the breaks
    chips = []
    spots = ((0.84, -0.12, 0.10, 0.10), (1.02, -0.24, 0.14, 0.09), (0.62, -0.43, 0.10, 0.04), (1.05, 0.02, 0.10, 0.08), (0.95, 0.10, 0.12, 0.07))
    for i in range(46):                                                        # slivers split off the snapped boards
        su, sv, du_, dv_ = spots[rng.randrange(len(spots))]
        u, v, a = rng.gauss(su, du_), rng.gauss(sv, dv_), rng.gauss(0.05, 0.45)
        ln = 0.014 + 0.075 * rng.random() ** 2
        wd, th = ln * rng.uniform(0.035, 0.10) + 0.0012, rng.uniform(0.0011, 0.0026)
        if not (0.0 < u < L and -0.49 < v < 0.2):
            continue
        C = coffin_board(0.0, ln, 0.0, wd, th, seed + 500 + i, ends=("snapped", "snapped"), amp=(ln * 0.32, ln * 0.32), edge=(wd * 0.25, wd * 0.25), bites=0, cup=th * 0.3, checks=0,
                         tone=rng.uniform(0.0, 0.8), du=ln / 14, dv=wd / 7)
        C = _posed(C, (x0 + u, yc + v, 1.3), (math.cos(a), math.sin(a), 0), (-math.sin(a), math.cos(a), 0), up)
        _lay_down("sliver", [C], gr, [])
        if C["V"][:, 2].min() > LTOP - 0.01:
            chips.append(C)
    bits = Acc()
    Vi, Ti = ico(1)
    for i in range(700):                                                       # worm dust and crumbs, thick under the breaks and thinning out
        su, sv, du_, dv_ = spots[rng.randrange(len(spots))]
        u, v, r = rng.gauss(su, du_ * 0.7), rng.gauss(sv, dv_ * 0.7), 0.0004 + 0.0017 * rng.random() ** 3
        a, f1, f2 = rng.uniform(0, 3.14), rng.uniform(0.9, 1.7), rng.uniform(0.4, 0.8)
        if not (0.0 < u < L and -0.49 < v < 0.2):
            continue
        Vb = Vi * (0.35 + 1.3 * fbm(Vi + i * 3.1, 2.6, seed + 7, 2))[:, None] * r * np.array([f1, 1.0, f2])
        Vb = Vb @ rotm((0, 0, 1), a).T
        h = gr.below((x0 + u, yc + v, 1.25))[1]
        if h > LTOP - 0.01:
            bits.add(Vb + np.array([x0 + u, yc + v, h - Vb[:, 2].min() * 0.8]), None, Ti)

    _oak_object(col, PRE + "OakCoffin", fl + side + ends + [longb, shortb, BF] + parts + [BC], mat_oakrot())
    A = Acc()
    for v, q_, t_ in iron:
        A.add(v, q_, t_)
    make(col, PRE + "OakCoffinIron", A, mat_coffin_iron(), recalc=True)
    ob = make(col, PRE + "OakCoffinPlate", (pV, pQ, pT), mat_coffin_plate(), recalc=False)
    ob.data.color_attributes.new("cof", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.column_stack([mark, mark, mark, np.ones(len(mark))]).astype(np.float32).ravel())
    ob.data.set_sharp_from_angle(angle=math.radians(50))
    make(col, PRE + "OakCoffinDust", (dustV, np.zeros((0, 4), np.int64), dustF), mat_coffin_dust(), recalc=False)
    make(col, PRE + "OakCoffinShroud", (sV, np.zeros((0, 4), np.int64), sT), mat_coffin_dust("shroud"), recalc=False, solid=0.0006)
    _oak_object(col, PRE + "OakCoffinSplinters", chips, mat_oakrot())
    make(col, PRE + "OakCoffinCrumbs", bits, mat_coffin_dust("crumbs"), recalc=False, smooth=False)
    for nm, tx in log:
        print(f"PART STATS coffin: {nm}: {tx}")


# ----------------------------------------------------------------------------------------------------------- skeleton model cutting
import json
import struct


def sk_parse(path):
    f = open(path, "rb").read()
    o, js, bn = 12, None, None
    while o < len(f):
        cl, ct = struct.unpack("<II", f[o:o + 8])
        d = f[o + 8:o + 8 + cl]
        o += 8 + cl
        if ct == 0x4E4F534A:
            js = json.loads(d)
        elif ct == 0x004E4942:
            bn = d

    def acc(i):
        a = js["accessors"][i]
        bv = js["bufferViews"][a["bufferView"]]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(bn, dt, a["count"] * nc, off).reshape(-1, nc)
    p = js["meshes"][0]["primitives"][0]
    G = acc(p["attributes"]["POSITION"]).astype(float)
    UV = acc(p["attributes"]["TEXCOORD_0"]).astype(float)
    T = acc(p["indices"]).reshape(-1, 3).astype(np.int64)
    imgs = []
    for im in js["images"]:
        bv = js["bufferViews"][im["bufferView"]]
        off = bv.get("byteOffset", 0)
        imgs.append((im.get("mimeType", "image/png"), bytes(bn[off:off + bv["byteLength"]])))
    return G, UV, T, imgs


class Skel:
    def __init__(s, G, UV, T):
        s.G, s.UV, s.T = G, UV, T
        key = np.round(G * 1e5).astype(np.int64)
        u, inv = np.unique(key, axis=0, return_inverse=True)
        s.W = inv.ravel()[T]
        s.nw = len(u)
        s.C = G[T].mean(1)

    def box(s, x0, x1, y0, y1, z0=-9.0, z1=9.0):
        c = s.C
        return (c[:, 0] >= x0) & (c[:, 0] <= x1) & (c[:, 1] >= y0) & (c[:, 1] <= y1) & (c[:, 2] >= z0) & (c[:, 2] <= z1)

    def labels(s, mask):
        idx = np.where(mask)[0]
        T = s.W[idx]
        lab = np.arange(s.nw)
        e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        while True:
            m = np.minimum(lab[e[:, 0]], lab[e[:, 1]])
            new = lab.copy()
            np.minimum.at(new, e[:, 0], m)
            np.minimum.at(new, e[:, 1], m)
            new = new[new]
            if (new == lab).all():
                break
            lab = new
        return idx, lab[T[:, 0]]

    def largest(s, mask):
        idx, tl = s.labels(mask)
        k = np.bincount(tl).argmax()
        out = np.zeros(len(s.T), bool)
        out[idx[tl == k]] = True
        return out

    def near(s, mask, pt):
        """The connected piece of `mask` that holds the triangle nearest to pt."""
        idx, tl = s.labels(mask)
        k = tl[np.argmin(((s.C[idx] - np.asarray(pt)) ** 2).sum(1))]
        out = np.zeros(len(s.T), bool)
        out[idx[tl == k]] = True
        return out

    def sizes(s, mask):
        idx, tl = s.labels(mask)
        c = np.bincount(tl)
        return sorted([int(v) for v in c if v], reverse=True)


def _clip(V, UV, F, p0, n):
    d = (V - p0) @ n
    d[d == 0] = 1e-12
    dd = d[F]
    ins = dd >= 0
    nin = ins.sum(1)
    keep3 = F[nin == 3]
    nv = len(V)
    # collect the edges to cut
    sel1 = np.where(nin == 1)[0]
    sel2 = np.where(nin == 2)[0]
    t1, t2 = F[sel1], F[sel2]
    k1 = np.argmax(ins[sel1], axis=1)
    r1 = (k1[:, None] + np.arange(3)) % 3
    t1 = t1[np.arange(len(t1))[:, None], r1]               # (a inside, b, c outside)
    k2 = np.argmin(ins[sel2], axis=1)
    r2 = (k2[:, None] + 1 + np.arange(3)) % 3
    t2 = t2[np.arange(len(t2))[:, None], r2]               # (a, b inside, c outside)
    I_ = np.concatenate([t1[:, 0], t1[:, 0], t2[:, 1], t2[:, 0]])
    O_ = np.concatenate([t1[:, 1], t1[:, 2], t2[:, 2], t2[:, 2]])
    key = np.minimum(I_, O_) * (len(V) + 1) + np.maximum(I_, O_)
    ukey, first, inv = np.unique(key, return_index=True, return_inverse=True)
    Ii, Oo = I_[first], O_[first]
    tt = d[Ii] / (d[Ii] - d[Oo])
    NV = V[Ii] + tt[:, None] * (V[Oo] - V[Ii])
    NUV = UV[Ii] + tt[:, None] * (UV[Oo] - UV[Ii])
    nid = nv + np.arange(len(ukey))
    n1, n2 = len(t1), len(t2)
    ab, ac = nid[inv[:n1]], nid[inv[n1:2 * n1]]
    bc, ca = nid[inv[2 * n1:2 * n1 + n2]], nid[inv[2 * n1 + n2:]]
    tri1 = np.stack([t1[:, 0], ab, ac], 1)
    a2, b2 = t2[:, 0], t2[:, 1]
    tri2a = np.stack([a2, b2, bc], 1)
    tri2b = np.stack([a2, bc, ca], 1)
    F2 = np.concatenate([keep3, tri1, tri2a, tri2b])
    V2 = np.concatenate([V, NV])
    UV2 = np.concatenate([UV, NUV])
    segs = np.concatenate([np.stack([ab, ac], 1), np.stack([bc, ca], 1)])      # directed cut edges along the kept winding
    return V2, UV2, F2, segs


def sk_cut(G, UV, T, mask, planes, seed=0, rough=0.003, dish=0.004, capuv=(0.55, 0.08)):
    """Triangles of `mask`, cut by planes [(point, inward normal)] and each cut capped with a dished fan."""
    rng = np.random.RandomState(seed)
    # compact
    used = np.unique(T[mask])
    remap = -np.ones(len(G), np.int64)
    remap[used] = np.arange(len(used))
    V, U, F = G[used].copy(), UV[used].copy(), remap[T[mask]]
    for p0, n in planes:
        p0 = np.asarray(p0, float)
        n = np.asarray(n, float)
        n = n / np.linalg.norm(n)
        V, U, F, segs = _clip(V, U, F, p0, n)
        if not len(segs):
            continue
        # chain the cut edges into loops (welded by position)
        key = np.round(V[segs.ravel()] * 1e5).astype(np.int64).reshape(-1, 2, 3)
        ids = {}
        def vid(k):
            k = tuple(k)
            if k not in ids:
                ids[k] = len(ids)
            return ids[k]
        a = [vid(k[0]) for k in key]
        b = [vid(k[1]) for k in key]
        nxt = {}
        rep = {}
        for (sa, sb), x, y in zip(segs, a, b):
            nxt.setdefault(x, []).append(y)
            rep[x] = sa
            rep[y] = sb
        edges = list(zip(a, b))
        bystart = {}
        for k, (x, y) in enumerate(edges):
            bystart.setdefault(x, []).append(k)
        usedk = set()
        loops = []
        for k0 in range(len(edges)):
            if k0 in usedk:
                continue
            loop = [edges[k0][0]]
            usedk.add(k0)
            cur = edges[k0][1]
            while cur != loop[0]:
                loop.append(cur)
                nk = [k for k in bystart.get(cur, []) if k not in usedk]
                if not nk:
                    break
                usedk.add(nk[0])
                cur = edges[nk[0]][1]
            if len(loop) >= 3:
                loops.append(loop)
        # rim noise: every vertex of the cut loops moves along the cut normal, then the cap is a dished fan
        capF = []
        for loop in loops:
            vs = [rep[x] for x in loop]
            P = V[vs]
            ph = rng.uniform(0, 6.28, 3)
            t = np.linspace(0, 1, len(vs), endpoint=False)
            dz = rough * (0.5 + 0.5 * np.sin(t * 6.28 * 3 + ph[0]) * 0.6 + 0.4 * np.sin(t * 6.28 * 7 + ph[1]))
            V[vs] = P + n[None, :] * dz[:, None]
            c = V[vs].mean(0) + n * dish
            V = np.vstack([V, c])
            cu = np.array(capuv)
            U = np.vstack([U, cu])
            ci = len(V) - 1
            for i in range(len(vs)):
                u, v = vs[i], vs[(i + 1) % len(vs)]
                capF.append((ci, v, u))
        if capF:
            F = np.concatenate([F, np.array(capF, np.int64)])
            # cap rim vertices keep their uv, cap triangles use their own copies with the cap uv
            cf = F[-len(capF):].copy()
            rimv = np.unique(cf[:, 1:].ravel())
            cp = {int(r): len(V) + i for i, r in enumerate(rimv)}
            V = np.vstack([V, V[rimv]])
            U = np.vstack([U, np.tile(np.array(capuv), (len(rimv), 1))])
            cf[:, 1] = [cp[int(x)] for x in cf[:, 1]]
            cf[:, 2] = [cp[int(x)] for x in cf[:, 2]]
            F[-len(capF):] = cf
    return V, U, F


# ----------------------------------------------------------------------------------------------------------- ledge contact, shards
_LG = {}


def _ledge_z(xy):
    """Height of the coffin ledges under each (x, y) of an (n, 2) array (the room's own ledge meshes, ray cast); LTOP where none is hit."""
    from mathutils.bvhtree import BVHTree
    obs = [o for o in bpy.data.objects if o.type == "MESH" and "Ledge" in o.name and PRE not in o.name]
    key = tuple(o.as_pointer() for o in obs)
    if _LG.get("key") != key:
        dg = bpy.context.evaluated_depsgraph_get()
        _LG["key"], _LG["trees"] = key, [BVHTree.FromObject(o, dg) for o in obs]
    out = np.full(len(xy), LTOP)
    for i, (x, y) in enumerate(np.asarray(xy, float)):
        for t in _LG["trees"]:
            hit = t.ray_cast((float(x), float(y), 1.6), (0.0, 0.0, -1.0), 2.0)
            if hit[0] is not None and abs(hit[0].z - LTOP) < 0.05:
                out[i] = hit[0].z
    return out


def _lowest_gap(V, n=24):
    """Smallest height of the points of V above the ledge under them (checked on the n lowest points)."""
    low = np.argsort(V[:, 2])[:n]
    return float((V[low, 2] - _ledge_z(V[low, :2])).min())


def _rot_to(a, b):
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.9999:
        return rotm(unit(np.cross(a, (1, 0, 0)) if abs(a[0]) < 0.9 else np.cross(a, (0, 1, 0))), math.pi)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def _support(B, tol=0.008):
    """(points on the lowest plane, whether the centre of mass lies over their spread) of a lying piece."""
    low = B[:, 2] < B[:, 2].min() + tol
    L = B[low]
    com = B.mean(0)
    ok = (L[:, 0].min() - 0.003 <= com[0] <= L[:, 0].max() + 0.003) and (L[:, 1].min() - 0.003 <= com[1] <= L[:, 1].max() + 0.003)
    return int(low.sum()), ok


def _lie(B, kind):
    """Rotation matrix that lays piece B (blender axes, any orientation) down the way it would rest: long bones along x on their flattest
    side, flat bones on their broad face, the skull upright and tipped back until it is stable."""
    c = B - B.mean(0)
    w, v = np.linalg.eigh(np.cov(c.T))
    best, bs = np.eye(3), -1
    if kind == "skull":
        for ang in (0, 8, -8, 16, -16, 24, -24, 32, -32, 40):
            R = rotm((1, 0, 0), math.radians(ang))
            n, ok = _support(c @ R.T)
            if ok and n >= 4:
                return R
        return np.eye(3)
    if kind == "long":
        R0 = _rot_to(v[:, 2], (1, 0, 0))
        cands = [rotm((1, 0, 0), math.radians(a)) @ R0 for a in range(0, 360, 12)]
    elif kind == "lump":
        cands = []
        for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            for sg in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                M = v[:, list(perm)].copy()
                M[:, 0] *= sg[0]
                M[:, 1] *= sg[1]
                if np.linalg.det(M) < 0:
                    M[:, 2] *= -1
                cands.append(M.T)
        cands = [np.asarray(M) for M in cands]
    else:
        R0 = _rot_to(v[:, 0], (0, 0, 1))
        cands = [rotm((0, 0, 1), math.radians(a)) @ R0 for a in (0,)] + [R0 @ rotm((1, 0, 0), math.pi)]
    for R in cands:
        n, ok = _support(c @ R.T)
        s = n * (1.0 if ok else 0.2)
        if s > bs:
            best, bs = R, s
    return best


_SK = {}


def _sk_data():
    if "S" not in _SK:
        import kit
        G, UV, T, imgs = sk_parse(str(kit.PROPS / "skeleton_stand.glb"))
        _SK.update(S=Skel(G, UV, T), imgs=imgs)
    return _SK["S"], _SK["imgs"]


# ----------------------------------------------------------------------------------------------------------- bone meshes: smoothing, refinement, breaks
def _tri_edges(F):
    return np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])


def _loop_subdiv(V, F):
    """One round of Loop subdivision (open meshes keep their border). Returns V2, F2."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    nv, m = len(V), len(F)
    E = _tri_edges(F)
    key = np.minimum(E[:, 0], E[:, 1]) * nv + np.maximum(E[:, 0], E[:, 1])
    uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
    inv = inv.ravel()
    ea, eb = E[first, 0], E[first, 1]
    opp = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    cnt = np.bincount(inv, minlength=len(uk))
    So = np.zeros((len(uk), 3))
    np.add.at(So, inv, V[opp])
    mid = np.where((cnt == 2)[:, None], 0.375 * (V[ea] + V[eb]) + 0.125 * So, 0.5 * (V[ea] + V[eb]))
    nbr = np.zeros((nv, 3))
    val = np.zeros(nv)
    np.add.at(nbr, ea, V[eb])
    np.add.at(nbr, eb, V[ea])
    np.add.at(val, ea, 1)
    np.add.at(val, eb, 1)
    bd = cnt == 1
    bnb = np.zeros((nv, 3))
    bval = np.zeros(nv)
    np.add.at(bnb, ea[bd], V[eb[bd]])
    np.add.at(bnb, eb[bd], V[ea[bd]])
    np.add.at(bval, ea[bd], 1)
    np.add.at(bval, eb[bd], 1)
    beta = np.where(val == 3, 3.0 / 16.0, 3.0 / (8.0 * np.maximum(val, 1)))
    newV = (1 - val * beta)[:, None] * V + beta[:, None] * nbr
    isb = bval > 0
    newV[isb] = 0.75 * V[isb] + 0.125 * bnb[isb]
    ids = nv + inv.reshape(3, m)
    m01, m12, m20 = ids[0], ids[1], ids[2]
    a, b, c = F[:, 0], F[:, 1], F[:, 2]
    F2 = np.concatenate([np.stack([a, m01, m20], 1), np.stack([b, m12, m01], 1), np.stack([c, m20, m12], 1), np.stack([m01, m12, m20], 1)])
    return np.vstack([newV, mid]), F2


def _refine(V, F, band, maxlen, rounds=7):
    """Split every edge longer than maxlen whose midpoint lies in band(points)->bool (geometry unchanged)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    for _ in range(rounds):
        nv, m = len(V), len(F)
        E = _tri_edges(F)
        key = np.minimum(E[:, 0], E[:, 1]) * nv + np.maximum(E[:, 0], E[:, 1])
        uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
        inv = inv.ravel()
        ea, eb = E[first, 0], E[first, 1]
        mid = 0.5 * (V[ea] + V[eb])
        mark = (np.linalg.norm(V[ea] - V[eb], axis=1) > maxlen) & band(mid)
        if not mark.any():
            break
        nid = np.where(mark, nv + np.cumsum(mark) - 1, -1)
        V = np.vstack([V, mid[mark]])
        M = nid[inv].reshape(3, m)
        B = (M >= 0)
        cnt = B.sum(0)
        out = [F[cnt == 0]]
        s3 = np.where(cnt == 3)[0]
        if len(s3):
            a, b, c = F[s3, 0], F[s3, 1], F[s3, 2]
            p, q, r = M[0, s3], M[1, s3], M[2, s3]
            out += [np.stack([a, p, r], 1), np.stack([p, b, q], 1), np.stack([r, q, c], 1), np.stack([p, q, r], 1)]
        s1 = np.where(cnt == 1)[0]
        if len(s1):
            e = np.argmax(B[:, s1], axis=0)
            a, b, c = F[s1, e], F[s1, (e + 1) % 3], F[s1, (e + 2) % 3]
            mm = M[e, s1]
            out += [np.stack([a, mm, c], 1), np.stack([mm, b, c], 1)]
        s2 = np.where(cnt == 2)[0]
        if len(s2):
            u = np.argmin(B[:, s2], axis=0)
            a, b, c = F[s2, (u + 1) % 3], F[s2, (u + 2) % 3], F[s2, u]
            p, q = M[(u + 1) % 3, s2], M[(u + 2) % 3, s2]
            out += [np.stack([p, b, q], 1), np.stack([a, p, c], 1), np.stack([p, q, c], 1)]
        F = np.concatenate(out)
    return V, F


def _clipd(V, F, d):
    """Keep the part of the mesh where d >= 0 (d per vertex, linear along edges). Returns V2, F2."""
    V = np.asarray(V, float)
    d = np.asarray(d, float).copy()
    d[d == 0] = 1e-12
    dd = d[F]
    ins = dd >= 0
    nin = ins.sum(1)
    keep3 = F[nin == 3]
    nv = len(V)
    sel1, sel2 = np.where(nin == 1)[0], np.where(nin == 2)[0]
    t1, t2 = F[sel1], F[sel2]
    k1 = np.argmax(ins[sel1], axis=1)
    t1 = t1[np.arange(len(t1))[:, None], (k1[:, None] + np.arange(3)) % 3]
    k2 = np.argmin(ins[sel2], axis=1)
    t2 = t2[np.arange(len(t2))[:, None], (k2[:, None] + 1 + np.arange(3)) % 3]
    I_ = np.concatenate([t1[:, 0], t1[:, 0], t2[:, 1], t2[:, 0]])
    O_ = np.concatenate([t1[:, 1], t1[:, 2], t2[:, 2], t2[:, 2]])
    key = np.minimum(I_, O_) * (nv + 1) + np.maximum(I_, O_)
    ukey, first, inv = np.unique(key, return_index=True, return_inverse=True)
    inv = inv.ravel()
    Ii, Oo = I_[first], O_[first]
    tt = d[Ii] / (d[Ii] - d[Oo])
    NV = V[Ii] + tt[:, None] * (V[Oo] - V[Ii])
    nid = nv + np.arange(len(ukey))
    n1, n2 = len(t1), len(t2)
    ab, ac = nid[inv[:n1]], nid[inv[n1:2 * n1]]
    bc, ca = nid[inv[2 * n1:2 * n1 + n2]], nid[inv[2 * n1 + n2:]]
    F2 = np.concatenate([keep3, np.stack([t1[:, 0], ab, ac], 1), np.stack([t2[:, 0], t2[:, 1], bc], 1), np.stack([t2[:, 0], bc, ca], 1)])
    V2 = np.concatenate([V, NV])
    used = np.unique(F2)
    rm = -np.ones(len(V2), np.int64)
    rm[used] = np.arange(len(used))
    return V2[used], rm[F2]


def _border_loops(F):
    """Closed loops (vertex lists, in the winding that keeps the faces on their left) of the border of a triangle mesh."""
    E = _tri_edges(F)
    nv = int(F.max()) + 1
    fw = set(map(tuple, E.tolist()))
    bd = [(a, b) for a, b in fw if (b, a) not in fw]
    nxt = {}
    for a, b in bd:
        nxt.setdefault(a, []).append(b)
    loops, seen = [], set()
    for a, b in bd:
        if (a, b) in seen:
            continue
        loop, cur, nx = [a], a, b
        seen.add((a, b))
        while nx != loop[0]:
            loop.append(nx)
            cands = [c for c in nxt.get(nx, []) if (nx, c) not in seen]
            if not cands:
                break
            seen.add((nx, cands[0]))
            nx = cands[0]
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def _vnormals(V, F):
    N = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return unit(N)


class BMesh:
    """Parts of one bone as (vertices, triangles, flags) blocks: flags per vertex = (soil, fresh break, spongy, hollow, tooth, groove)."""
    def __init__(s):
        s.V, s.F, s.A, s.n = [], [], [], 0

    def add(s, V, F, soil=0.0, fresh=0.0, spongy=0.0, hollow=0.0, tooth=0.0, groove=0.0):
        V = np.asarray(V, float)
        A = np.zeros((len(V), 6))
        for k, v in enumerate((soil, fresh, spongy, hollow, tooth, groove)):
            A[:, k] = v
        s.V.append(V)
        s.F.append(np.asarray(F, np.int64) + s.n)
        s.A.append(A)
        s.n += len(V)
        return s.n - len(V)

    def arrays(s):
        return np.concatenate(s.V), np.concatenate(s.F), np.concatenate(s.A)


def _frame(n):
    n = unit(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = unit(np.cross(n, a))
    return u, np.cross(n, u)


def _splinters(rng, big=1.0):
    """[(angle, half-width, length)] of the teeth a break leaves standing."""
    out = []
    for _ in range(rng.randint(3, 6)):
        out.append((rng.uniform(0, 6.283), rng.uniform(0.1, 0.4), big * rng.choice([rng.uniform(0.004, 0.012), rng.uniform(0.012, 0.03)])))
    return out


def _break_d(P, p0, n, rng, seed, spl, slope=0.0, noise=0.002):
    """Signed distance of points P from a ragged break through p0 (positive = bone that stays). Planar tilt, teeth along the break, fine chips."""
    u, w = _frame(n)
    r = P - p0
    s = r @ n
    a = r @ u
    b = r @ w
    th = np.arctan2(b, a)
    d = s + slope * (a * math.cos(1.0 + seed) + b * math.sin(1.0 + seed))
    for ang, hw, ln in spl:
        dd = np.abs((th - ang + math.pi) % (2 * math.pi) - math.pi)
        d += ln * np.clip(1 - dd / hw, 0, 1) ** 1.4
    d += noise * (fbm(P, 180.0, seed, 2) - 0.5) * 2 + 0.0035 * (fbm(P, 60.0, seed + 5, 2) - 0.5) * 2
    return d


def _cap_fan(V, loop, n, dish, rng_noise=0.0, seed=0, flip=False):
    P = V[loop]
    c = P.mean(0) + n * dish
    nl = len(loop)
    Vc = np.vstack([P, c])
    ci = nl
    F = np.array([[i, (i + 1) % nl, ci] for i in range(nl)], np.int64)
    if flip:
        F = F[:, ::-1]
    return Vc, F


def _end_cut(V, F, bm_out, p0, n, kind, seed, wall=0.0065, depth=0.022, slope=0.25, big=1.0, maxlen=0.0032):
    """Cut the bone at a ragged break through p0 (n points into the bone that stays); returns the clipped outer shell and adds the break
    (wall ring, marrow cavity or spongy fill) to bm_out."""
    rng = random.Random(seed)
    spl = _splinters(rng, big)
    p0 = np.asarray(p0, float)
    n = unit(n)
    V, F = _refine(V, F, lambda M: np.abs((M - p0) @ n) < 0.06, maxlen)
    d = _break_d(V, p0, n, rng, seed, spl, slope * rng.choice([-1, 1]))
    V, F = _clipd(V, F, d)
    return V, F, dict(p0=p0, n=n, kind=kind, seed=seed, wall=wall, depth=depth)


def _rim_strip(Vo, Vr, n):
    """Triangles of the ring between the outer rim loop Vo and the inner rim loop Vr (same length), facing away from the bone (-n)."""
    nl = len(Vo)
    Vw = np.vstack([Vo, Vr])
    Fw = []
    for i in range(nl):
        j = (i + 1) % nl
        Fw += [[i, j, nl + j], [i, nl + j, nl + i]]
    Fw = np.array(Fw, np.int64)
    nrm = np.cross(Vw[Fw[:, 1]] - Vw[Fw[:, 0]], Vw[Fw[:, 2]] - Vw[Fw[:, 0]])
    if (nrm @ n).mean() > 0:
        Fw = Fw[:, ::-1]
    return Vw, Fw


def _finish_cuts(V, F, cuts, bm):
    """Given the shell clipped by its ragged breaks, build what shows at each break: a thick wall ring with a marrow cavity behind it (shafts),
    a thinner cortex with a pitted spongy fill (near the joints), or a rough solid face (flat bones)."""
    N = _vnormals(V, F)
    loops = _border_loops(F)
    for cut in cuts:
        p0, n, kind, seed = cut["p0"], cut["n"], cut["kind"], cut["seed"]
        # loops that belong to this cut: those whose mean lies close to its plane
        mine = [L for L in loops if abs(((V[L].mean(0) - p0) @ n)) < 0.05 and np.linalg.norm(V[L].mean(0) - p0) < 0.1]
        for L in mine:
            Lv = np.array(L)
            nl = len(Lv)
            if kind == "solid":
                Vc, Fc = _cap_fan(V, L, n, -0.0012)
                bm.add(Vc, Fc[:, ::-1], soil=0.0, fresh=0.85, spongy=0.55)
                continue
            if kind == "spongy":
                t0 = 0.0036
                rr = np.linalg.norm((V[Lv] - p0) - np.outer((V[Lv] - p0) @ n, n), axis=1)
                tt = np.minimum(t0 * (0.8 + 0.5 * fbm(V[Lv], 70.0, seed, 2)), 0.5 * np.maximum(rr, 1e-4))
                dz = 0.0016 + 0.0035 * fbm(V[Lv], 45.0, seed + 7, 2)
                Pin = V[Lv] - N[Lv] * tt[:, None] + np.outer(dz, n)
                Vw, Fw = _rim_strip(V[Lv], Pin, n)
                bm.add(Vw, Fw, soil=0.12, fresh=1.0)
                Vc, Fc = _cap_fan(Pin, list(range(nl)), n, 0.0055)
                Vc, Fc = _refine(Vc, Fc, lambda M: np.ones(len(M), bool), 0.0024, 4)
                bowl = (Vc - Pin.mean(0)) - np.outer((Vc - Pin.mean(0)) @ n, n)
                rad = np.linalg.norm(bowl, axis=1)
                Vc = Vc + n * (0.0028 * (fbm(Vc, 260.0, seed + 3, 3) - 0.5) * 2 + 0.0016 * (fbm(Vc, 700.0, seed + 4, 1) - 0.5))[:, None]
                bm.add(Vc, Fc[:, ::-1], soil=0.25, fresh=0.0, spongy=1.0, hollow=0.35)
                continue
            # a shaft: the wall is 5 to 8 mm thick, and behind it the marrow cavity runs a little way in
            t0 = cut["wall"]
            s_all = (V - p0) @ n
            sel = np.where((s_all[F] < cut["depth"]).all(1))[0]
            Fs = F[sel]
            rr = np.linalg.norm((V - p0) - np.outer((V - p0) @ n, n), axis=1)
            tt = np.minimum(t0 * (0.78 + 0.5 * fbm(V, 60.0, seed, 2)), 0.62 * np.maximum(rr, 1e-4))
            Vi = V - N * tt[:, None]
            used = np.unique(Fs)
            rm = -np.ones(len(V), np.int64)
            rm[used] = np.arange(len(used))
            Vin = Vi[used].copy()
            Fin = rm[Fs][:, ::-1]
            loop_in = rm[Lv]
            ok = loop_in >= 0
            # the rim of the cavity is set back along the axis by a different amount all the way round, so the broken face is uneven
            dz = 0.011 * (fbm(V[Lv], 38.0, seed + 7, 2) - 0.42) + 0.002 * (fbm(V[Lv], 160.0, seed + 8, 1) - 0.5)
            if ok.all():
                Vin[loop_in] += np.outer(dz, n)
            bm.add(Vin, Fin, soil=0.6, hollow=1.0)
            for B in _border_loops(Fin):                                           # the bottom of the cavity: packed soil
                if (ok.all() and set(B) == set(loop_in.tolist())) or len(B) < 4:
                    continue
                Vb, Fb = _cap_fan(Vin, B, n, 0.0035)
                bm.add(Vb, Fb[:, ::-1], soil=0.8, hollow=1.0)
            if ok.all():
                Vw, Fw = _rim_strip(V[Lv], Vin[loop_in], n)
                bm.add(Vw, Fw, soil=0.15, fresh=1.0)
    return


_SKW = {}


def _sk_weld(S):
    if "Gw" not in _SKW:
        Gw = np.zeros((S.nw, 3))
        Gw[S.W.ravel()] = S.G[S.T.ravel()]
        _SKW["Gw"] = Gw
    return _SKW["Gw"]


def _wpiece(S, mask):
    """Vertices (welded) and triangles of the masked part of the skeleton model."""
    Gw = _sk_weld(S)
    Wt = S.W[mask]
    used = np.unique(Wt)
    rm = -np.ones(S.nw, np.int64)
    rm[used] = np.arange(len(used))
    return Gw[used], rm[Wt]


def _smooth_piece(V, F, loops=2):
    for _ in range(loops):
        V, F = _loop_subdiv(V, F)
    return V, F


def _split_two(V, y0, y1):
    """(unit normal, offset) of the vertical plane that parts the two bones lying side by side between model heights y0 and y1."""
    m = (V[:, 1] >= y0) & (V[:, 1] <= y1)
    P = V[m][:, [0, 2]]
    c = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    d = v[:, 1]
    pr = np.sort((P - c) @ d)
    g = np.argmax(np.diff(pr))
    off = (pr[g] + pr[g + 1]) / 2 + c @ d
    return np.array([d[0], 0.0, d[1]]), off


def _align_axis(V, y0, y1):
    """Rotate the piece so the line through its slice centres between heights y0 and y1 runs along the model y axis."""
    ys = np.linspace(y0, y1, 9)
    C = []
    for a, b in zip(ys[:-1], ys[1:]):
        m = (V[:, 1] >= a) & (V[:, 1] < b)
        if m.sum() > 5:
            C.append(V[m].mean(0))
    C = np.array(C)
    c0 = C.mean(0)
    w, v = np.linalg.eigh(np.cov((C - c0).T))
    a = v[:, 2] if v[1, 2] > 0 else -v[:, 2]
    R = _rot_to(a, (0.0, 1.0, 0.0))
    return (V - c0) @ R.T + c0


def _y_center(V, y):
    m = np.abs(V[:, 1] - y) < 0.005
    return V[m].mean(0)


_LB = {
    "femur": dict(box=(0.04, 0.17, -0.34, 0.10), cuts=((-0.245, 1, "spongy"), (0.012, -1, "hollow"))),
    "tibia": dict(box=(-0.17, -0.03, -0.77, -0.28), split=(-0.60, -0.45, "big"), cuts=((-0.665, 1, "hollow"), (-0.405, -1, "hollow"))),
    "fibula": dict(box=(-0.17, -0.03, -0.77, -0.28), split=(-0.60, -0.45, "small"), cuts=((-0.625, 1, "hollow"), (-0.46, -1, "hollow"))),
    "humerus": dict(box=(-0.32, -0.15, 0.26, 0.60), cuts=((0.33, 1, "hollow"), (0.525, -1, "hollow"))),
    "ulna": dict(box=(-0.32, -0.15, -0.02, 0.30), split=(0.08, 0.22, "big"), cuts=((0.055, 1, "hollow"), (0.255, -1, "spongy"))),
    "radius": dict(box=(-0.32, -0.15, -0.02, 0.30), split=(0.08, 0.22, "small"), cuts=((0.06, 1, "hollow"), (0.215, -1, "hollow"))),
}


def long_bone_mesh(S, name, seed):
    """One broken long bone cut from the skeleton model, in model coordinates: smoothed outside, ragged breaks with thick walls, marrow cavity
    or spongy fill. Returns (V, F, A)."""
    sp = _LB[name]
    V, F = _wpiece(S, S.largest(S.box(*sp["box"])))
    V, F = _smooth_piece(V, F, 2)
    ys_ = [c[0] for c in sp["cuts"]]
    V = _align_axis(V, min(ys_) - 0.01, max(ys_) + 0.01)
    if "split" in sp:
        nrm, off = _split_two(V, sp["split"][0], sp["split"][1])
        s_ = V @ nrm - off
        m = (s_[V[:, 1] > sp["split"][0]] if False else s_)
        # the larger of the two bones (by vertices between the heights) is the big one
        sl = (V[:, 1] > sp["split"][0]) & (V[:, 1] < sp["split"][1])
        pos = (s_[sl] > 0).sum()
        big_side = 1.0 if pos >= (s_[sl] <= 0).sum() else -1.0
        sg = big_side if sp["split"][2] == "big" else -big_side
        V, F = _refine(V, F, lambda M: np.abs(M @ nrm - off) < 0.03, 0.004)
        V, F = _clipd(V, F, sg * (V @ nrm - off))
    V, F = _refine(V, F, lambda M: np.ones(len(M), bool), 0.0042)
    V = _disp(V, F, 0.0022, 55.0, seed + 2, 3)
    V = _disp(V, F, 0.0009, 180.0, seed + 4, 2)
    bm = BMesh()
    cuts = []
    Y = np.array([0, 1.0, 0])
    for k, (y0, sgn, kind) in enumerate(sp["cuts"]):
        c = _y_center(V, y0)
        V, F, cut = _end_cut(V, F, bm, c, sgn * Y, kind, seed + 31 * k + 5, wall=0.0065 if kind == "hollow" else 0.0046,
                             depth=0.024 if kind == "hollow" else 0.013)
        cuts.append(cut)
    _finish_cuts(V, F, cuts, bm)
    conc = _concavity(V, F)
    base = bm.add(V, F, hollow=conc)
    return bm.arrays()


def _concavity(V, F, iters=10):
    """0..1 per vertex: how far the vertex sits below its smoothed surface (pits, hollows, creases darken)."""
    nv = len(V)
    E = _tri_edges(F)
    key = np.minimum(E[:, 0], E[:, 1]) * nv + np.maximum(E[:, 0], E[:, 1])
    uk, first = np.unique(key, return_index=True)
    a, b = E[first, 0], E[first, 1]
    val = np.bincount(a, minlength=nv) + np.bincount(b, minlength=nv) + 1e-9
    Vs = V.copy()
    for _ in range(iters):
        S = np.zeros_like(Vs)
        np.add.at(S, a, Vs[b])
        np.add.at(S, b, Vs[a])
        Vs = Vs + 0.6 * (S / val[:, None] - Vs)
    N = _vnormals(V, F)
    return np.clip(((Vs - V) * N).sum(1) / 0.0035, 0, 1)


def _tris(Q, T):
    """Quads and triangles (either may be None or empty) as one triangle array."""
    out = []
    if Q is not None and len(Q):
        Q = np.asarray(Q, np.int64)
        out += [Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]
    if T is not None and len(T):
        out.append(np.asarray(T, np.int64))
    return np.concatenate(out) if out else np.zeros((0, 3), np.int64)


def _lofted(P, rw, rh, sides=10, up=(0, 0, 1), step=0.002, sq=2.0, twist=0.0, mod=None, caps=(True, True)):
    V, Q, T = loft(P, rw, rh, sides=sides, up=up, step=step, sq=sq, twist=twist, mod=mod, caps=caps)
    return np.asarray(V, float), _tris(Q, T)


def _disp(V, F, amp, f, seed, oct=2, bias=0.0):
    """Push vertices along their normals by an fbm field (organic surface)."""
    N = _vnormals(V, F)
    return V + N * (amp * (fbm(V, f, seed, oct) - 0.5 + bias))[:, None]


def rib_mesh(seed, R=0.15, arc=2.2, size=1.0, brk=True):
    """A rib lying in the xy plane (flat side up): head knob at the start, curved flat shaft, sternal end broken short with a ragged solid break
    (or whole). Returns (V, F, A)."""
    rng = random.Random(seed)
    ext = 0.3 if brk else 0.0
    a = np.linspace(0, arc + ext, 12)
    ry = R * rng.uniform(0.8, 0.95)
    P = np.stack([R * np.sin(a) * 0.95, ry * (1 - np.cos(a)), 0.012 * np.sin(a * 0.9) + 0.016 * a], 1) * size
    t = np.linspace(0, 1, 12)
    rw = (0.0027 + 0.0022 * np.exp(-((t - 0.05) / 0.06) ** 2) + 0.0014 * np.exp(-((t - 0.97) / 0.06) ** 2) + 0.0005 * np.sin(t * 3)) * size
    rh = (0.0072 + 0.0012 * np.exp(-((t - 0.06) / 0.05) ** 2) + 0.0030 * ss((t - 0.55) / 0.4) + 0.0008 * np.sin(t * 5)) * size
    V, F = _lofted(P, rw, rh, sides=12, up=(0, 0, 1), step=0.0022, sq=3.3, twist=np.linspace(0.0, rng.uniform(0.5, 1.0), 12))
    hc = P[0] + np.array([-0.002, -0.004, 0.0]) * size
    hv, _, ht = ellipsoid(hc, (0.0052 * size, 0.0058 * size, 0.0052 * size), 2)
    F = np.concatenate([F, ht + len(V)])
    V = np.vstack([V, hv])
    V = _disp(V, F, 0.0012, 120.0, seed)
    bm = BMesh()
    if brk:
        pe = P[-1] - (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2]) * 0.032 * size
        tg = unit(P[-1] - P[-2])
        V, F, cut = _end_cut(V, F, bm, pe, -tg, "solid", seed + 3, wall=0.0, depth=0.0, slope=0.35, big=0.5, maxlen=0.0022)
        _finish_cuts(V, F, [cut], bm)
    conc = _concavity(V, F)
    bm.add(V, F, hollow=conc, spongy=0.12)
    return bm.arrays()


def vertebra_mesh(seed, size=1.0, kind="lumbar"):
    """A vertebra in its own frame: x lateral, y forward (body at the front), z up."""
    rng = random.Random(seed)
    k = size * (1.18 if kind == "lumbar" else 1.0)
    parts = []
    bv, bq, _ = superell((0, 0, 0), (0.0165 * k, 0.0140 * k, 0.0105 * k), 0.5, 0.7, (18, 32))
    bt = _tris(bq, None)
    nrm = _vnormals(bv, bt)
    wasting = 1 - 0.1 * np.exp(-((np.abs(bv[:, 2]) - 0.006 * k) / 0.0025) ** 2) * 0.0
    parts.append((bv, bt, np.clip((np.abs(nrm[:, 2]) - 0.8) / 0.18, 0, 1) * 0.35))
    arch = np.array([(-0.011, -0.010, 0.004), (-0.0145, -0.021, 0.006), (-0.007, -0.0295, 0.007), (0.007, -0.0295, 0.007), (0.0145, -0.021, 0.006), (0.011, -0.010, 0.004)]) * k
    v, f = _lofted(arch, np.full(6, 0.0042 * k), np.full(6, 0.0062 * k), sides=8, up=(0, 0, 1), step=0.0022, sq=2.4)
    parts.append((v, f, 0.0))
    spin = np.array([(0, -0.028, 0.006), (0, -0.045, 0.004), (0, -0.064, -0.002 if kind == "thoracic" else 0.004)]) * k
    v, f = _lofted(spin, [0.0034 * k, 0.003 * k, 0.0026 * k], [0.0075 * k, 0.006 * k, 0.0045 * k], sides=8, up=(1, 0, 0), step=0.003, sq=2.4)
    parts.append((v, f, 0.0))
    for sd in (-1, 1):
        tp = np.array([(sd * 0.012, -0.021, 0.006), (sd * 0.03, -0.026, 0.007), (sd * (0.040 if kind == "lumbar" else 0.034), -0.027, 0.006)]) * k
        v, f = _lofted(tp, [0.0052 * k, 0.0042 * k, 0.0030 * k], [0.0058 * k, 0.0046 * k, 0.0034 * k], sides=8, up=(0, 0, 1), step=0.003, sq=2.2)
        parts.append((v, f, 0.0))
        e = ellipsoid((sd * 0.0125 * k, -0.0255 * k, 0.0125 * k), (0.0045 * k, 0.005 * k, 0.0045 * k), 2)
        parts.append((e[0], e[2], 0.0))
    bm = BMesh()
    for v, f, sp_ in parts:
        v = _disp(v, f, 0.0014, 110.0, seed + len(bm.V))
        conc = _concavity(v, f, 6)
        bm.add(v, f, hollow=np.maximum(conc, 0.0) * 0.8, spongy=sp_)
    return bm.arrays()


def phalanx_mesh(seed, L=0.04, r=0.0045, kind="prox"):
    """A hand bone: slender waisted shaft with flared base and head, along +x from the origin."""
    rng = random.Random(seed)
    t = np.array([0.0, 0.05, 0.16, 0.5, 0.84, 0.95, 1.0])
    P = np.stack([t * L, np.zeros(7), np.zeros(7)], 1)
    rw = r * np.array([0.85, 1.45, 1.12, 0.9, 1.12, 1.35, 0.9])
    rh = r * np.array([0.7, 1.2, 0.95, 0.72, 0.95, 1.1, 0.72])
    V, F = _lofted(P, rw, rh, sides=10, up=(0, 0, 1), step=0.0018, sq=2.0)
    V = _disp(V, F, 0.0008, 150.0, seed)
    bm = BMesh()
    bm.add(V, F, hollow=_concavity(V, F, 5), spongy=0.3)
    return bm.arrays()


# ------------------------------------------------------------------------------------------------ teeth
_TOOTH = {                       # width, thickness (buccolingual), crown height, root length, root taper
    "I1": (0.0085, 0.0072, 0.0105, 0.0125), "I2": (0.0066, 0.0066, 0.0095, 0.0125), "C": (0.0076, 0.0086, 0.0108, 0.0165),
    "P1": (0.0071, 0.0094, 0.0082, 0.0125), "P2": (0.0069, 0.0092, 0.0078, 0.0130), "M1": (0.0105, 0.0112, 0.0072, 0.0125),
    "M2": (0.0098, 0.0108, 0.0068, 0.0120), "M3": (0.0090, 0.0100, 0.0064, 0.0100),
}


def tooth_mesh(kind, seed, wear=0.3, scale=1.0, lower=False, broken=False):
    """A tooth standing along +y with the crown tip at the origin (worn flat), crown and root, x = width, z = buccal. Returns (V, F)."""
    rng = random.Random(seed)
    w, th, hc, lr = (v * scale for v in _TOOTH[kind])
    hc = hc * (1 - 0.35 * wear)
    wid = w / 2
    thk = th / 2
    tip_w = {"I1": 0.52, "I2": 0.5, "C": 0.34, "P1": 0.62, "P2": 0.62, "M1": 0.78, "M2": 0.78, "M3": 0.74}[kind]
    tip_t = {"I1": 0.32, "I2": 0.34, "C": 0.38, "P1": 0.62, "P2": 0.62, "M1": 0.78, "M2": 0.78, "M3": 0.74}[kind]
    ys = np.array([0.0, 0.1 * hc, 0.45 * hc, 0.85 * hc, hc, hc + 0.12 * lr, hc + 0.5 * lr, hc + lr])
    rw = wid * np.array([tip_w, tip_w + 0.18, 1.0, 0.9, 0.78, 0.62, 0.36, 0.06])
    rh = thk * np.array([tip_t, tip_t + 0.18, 1.0, 0.92, 0.8, 0.66, 0.4, 0.06])
    if broken:
        keep = ys >= hc * 0.9
        ys, rw, rh = ys[keep], rw[keep], rh[keep]
        ys[0] = hc * 0.9
    P = np.stack([np.zeros(len(ys)), ys, np.zeros(len(ys))], 1)
    V, F = _lofted(P, rw, rh, sides=14, up=(0, 0, 1), step=0.0009, sq=2.3, caps=(True, True))
    V = np.asarray(V, float)
    if kind[0] == "M" or kind[0] == "P":                   # cusps: the worn occlusal face is dished with raised rims
        low = V[:, 1] < hc * 0.2
        ang = np.arctan2(V[:, 2] / max(thk, 1e-6), V[:, 0] / max(wid, 1e-6))
        V[low, 1] += 0.0010 * np.cos(2 * ang[low] + 0.7) * (0.5 + 0.5 * (kind[0] == "M")) - 0.0006
    V = _disp(V, F, 0.0004 * (1 + wear), 700.0, seed, 2)
    if lower:
        V = V * np.array([1.0, 1.0, 1.0])
    return V, F


def _place_tooth(V, pos, tang, outw, tilt=0.0, up=(0, -1.0, 0), hang=True):
    """Tooth-local (x width, y toward root, z buccal) -> arch frame: x along `tang`, z along `outw`, root toward `up`."""
    t = unit(tang)
    o = unit(outw)
    u = unit(np.cross(o, t))
    if np.dot(u, np.asarray(up, float)) < 0:
        u = -u
    M = np.stack([t, u, o], 1)
    c, s = math.cos(tilt), math.sin(tilt)
    Rt = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return (V @ Rt.T) @ M.T + pos


def _ear_clip(P):
    """Triangles (index triples into P) filling the simple polygon P (n, 2)."""
    n = len(P)
    idx = list(range(n))
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    if area < 0:
        idx.reverse()
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 20 * n:
        guard += 1
        m = len(idx)
        arr = np.array(idx)
        found = False
        for i in range(m):
            a, b, c = idx[i - 1], idx[i], idx[(i + 1) % m]
            pa, pb, pc = P[a], P[b], P[c]
            cr = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
            if cr <= 1e-14:
                continue
            others = arr[(arr != a) & (arr != b) & (arr != c)]
            Q = P[others]
            d1 = (pb[0] - pa[0]) * (Q[:, 1] - pa[1]) - (pb[1] - pa[1]) * (Q[:, 0] - pa[0])
            d2 = (pc[0] - pb[0]) * (Q[:, 1] - pb[1]) - (pc[1] - pb[1]) * (Q[:, 0] - pb[0])
            d3 = (pa[0] - pc[0]) * (Q[:, 1] - pc[1]) - (pa[1] - pc[1]) * (Q[:, 0] - pc[0])
            if ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)).any():
                continue
            tris.append((a, b, c))
            idx.pop(i)
            found = True
            break
        if not found:
            idx.pop(0)
    if len(idx) == 3:
        tris.append(tuple(idx))
    return np.array(tris, np.int64)


def _cap_polygon(V, loop, n, seed, maxlen=0.0026, noise=0.0006):
    """A rough flat cap over a border loop: ear-clipped, refined, the inside of it pitted. Returns (V, F) with the first len(loop) vertices on the border."""
    P = V[loop]
    u, w = _frame(n)
    P2 = np.stack([P @ u, P @ w], 1)
    T = _ear_clip(P2)
    if not len(T):
        return P, np.zeros((0, 3), np.int64)
    Vc, Fc = _refine(P.copy(), T, lambda M: np.ones(len(M), bool), maxlen, 9)
    nb = len(P)
    # distance to the border (nearest border vertex) keeps the rim fixed
    d = np.full(len(Vc), 1.0)
    for k in range(0, len(Vc), 400):
        D = np.linalg.norm(Vc[k:k + 400, None, :] - P[None, :, :], axis=2).min(1)
        d[k:k + 400] = D
    Vc = Vc + n * (noise * (fbm(Vc, 260.0, seed, 2) - 0.5) * 2 * ss(d / 0.002))[:, None]
    return Vc, Fc


_ARCH_W = {"I1": 8.5, "I2": 6.6, "C": 7.6, "P1": 7.1, "P2": 6.9, "M1": 10.5, "M2": 9.8, "M3": 9.0}


def _arch_from_loop(V, loop, yc, off=0.0058, ext=0.02):
    """Centre line of the upper dental arch (xz curve, s = arc length from the midline, s < 0 on -x) from the outer edge of the cut loop."""
    P = V[loop]
    cz = 0.045
    phi = np.arctan2(P[:, 0], P[:, 2] - cz)
    r = np.hypot(P[:, 0], P[:, 2] - cz)
    ok = np.abs(phi) < 1.02
    bins = np.linspace(-1.0, 1.0, 71)
    rr = np.full(70, np.nan)
    for k in range(70):
        m = ok & (phi >= bins[k]) & (phi < bins[k + 1])
        if m.any():
            rr[k] = r[m].max()
    ph = 0.5 * (bins[:-1] + bins[1:])
    good = ~np.isnan(rr)
    rr = np.interp(ph, ph[good], rr[good])
    rr = np.convolve(np.r_[rr[:2][::-1], rr, rr[-2:][::-1]], np.ones(5) / 5, "valid")
    C = np.stack([rr * np.sin(ph), cz + rr * np.cos(ph)], 1)
    t = np.gradient(C, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nout = np.stack([-t[:, 1], t[:, 0]], 1)
    Cc = C - nout * off
    # extend straight along the end tangents
    e0 = Cc[0] - t[0] * np.arange(1, 9)[:, None] * ext / 8
    e1 = Cc[-1] + t[-1] * np.arange(1, 9)[:, None] * ext / 8
    Cc = np.vstack([e0[::-1], Cc, e1])
    seg = np.linalg.norm(np.diff(Cc, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    imid = np.argmin(np.abs(Cc[:, 0]))
    s = s - s[imid]
    return Cc, s


def _arch_at(Cc, s, sv):
    x = np.interp(sv, s, Cc[:, 0])
    z = np.interp(sv, s, Cc[:, 1])
    e = 0.0015
    x2, z2 = np.interp(sv + e, s, Cc[:, 0]), np.interp(sv + e, s, Cc[:, 1])
    x1, z1 = np.interp(sv - e, s, Cc[:, 0]), np.interp(sv - e, s, Cc[:, 1])
    t = unit(np.array([x2 - x1, 0.0, z2 - z1]))
    o = np.array([-t[2], 0.0, t[0]])
    return np.array([x, 0.0, z]), t, o


_WEAR = {"I1": 0.55, "I2": 0.5, "C": 0.45, "P1": 0.7, "P2": 0.7, "M1": 0.9, "M2": 0.85, "M3": 0.6}


def _dental_arch(bm, Cc, s, ytop, seed, missing=(), broken=(), upper=True, scale=0.88):
    """Alveolar ridge with sockets, and the teeth seated in it. ytop = height of the ridge's upper edge (inside the bone); crowns hang below
    (or stand above, when upper=False). Returns the list of (kind, side, position) of the teeth that were placed."""
    rng = random.Random(seed)
    kinds = ["I1", "I2", "C", "P1", "P2", "M1", "M2", "M3"]
    cent = {}
    for sd in (-1, 1):
        acc = 0.0
        for k in kinds:
            w = _ARCH_W[k] * 1e-3 * scale
            cent[(k, sd)] = sd * (acc + w / 2)
            acc += w
    s_lo, s_hi = s[0] + 0.004, s[-1] - 0.004
    sl = max(min(cent[("M3", -1)] - 0.008, -0.01), s_lo)
    sr = min(max(cent[("M3", 1)] + 0.008, 0.01), s_hi)
    sg = np.linspace(sl, sr, 52)
    sgn = -1.0 if upper else 1.0                          # crowns hang down for the upper arch
    pts, rwid = [], 0.0064
    sock = []
    for key, sv in cent.items():
        sock.append((key, sv))
    path = []
    for sv in sg:
        p, t, o = _arch_at(Cc, s, sv)
        path.append(p + np.array([0, ytop - 0.0042 * -sgn * 0 - 0.0040, 0]))
    path = np.array(path)
    V, F = _lofted(path, np.full(len(path), rwid), np.full(len(path), 0.0044), sides=14, up=(0, 1, 0), step=0.0016, sq=3.0)
    # sockets: pits in the lower face around each tooth, deeper and darker where the tooth is gone
    hol = np.zeros(len(V))
    for (k, sd), sv in sock:
        p, t, o = _arch_at(Cc, s, sv)
        c0 = p + np.array([0, ytop - 0.0084, 0])
        w, th = _TOOTH[k][0] * scale, _TOOTH[k][1] * scale
        d = V - c0
        a = (d @ t) / (w * 0.62)
        b = (d @ o) / (th * 0.62)
        g = np.exp(-(a * a + b * b) ** 1.2)
        lost = (k, sd) in missing
        dep = 0.0075 if lost else 0.0026
        low = ss((c0[1] + 0.0045 - V[:, 1]) / 0.003 + 0.2)
        V[:, 1] += dep * g * low * 1.0
        hol = np.maximum(hol, g * low * (1.0 if lost else 0.8))
    V = _disp(V, F, 0.0007, 210.0, seed)
    bm.add(V, F, soil=hol * 0.0, hollow=hol, fresh=0.0, spongy=0.0)
    placed = []
    for (k, sd), sv in sock:
        if (k, sd) in missing:
            continue
        p, t, o = _arch_at(Cc, s, sv)
        wr = _WEAR[k] + rng.uniform(-0.2, 0.15)
        Vt, Ft = tooth_mesh(k, seed + int(sv * 1e4) % 977, wear=float(np.clip(wr, 0.05, 1.0)), scale=scale, broken=((k, sd) in broken))
        hc = _TOOTH[k][2] * scale * (1 - 0.35 * wr)
        tip_y = ytop - 0.0084 - hc + 0.0006
        # local +y (root) must point up for crowns hanging down: root toward +y
        T = unit(t)
        Wp = np.empty_like(Vt)
        x_, y_, z_ = Vt[:, 0], Vt[:, 1], Vt[:, 2]
        tilt = rng.uniform(-0.05, 0.05) + (0.12 if k in ("I1", "I2") else 0.0)
        cc, ss_ = math.cos(tilt), math.sin(tilt)
        z2 = z_ * cc - y_ * ss_
        y2 = z_ * ss_ + y_ * cc
        Wp = p + T * x_[:, None] + o * z2[:, None] + np.array([0, 1.0, 0]) * y2[:, None] + np.array([0, tip_y, 0])
        Wp = Wp + o * (0.0004 + 0.0004 * rng.random()) * 0.0
        stain = 0.35 + 0.5 * rng.random()
        Ft = np.asarray(Ft)
        nrm = _vnormals(Wp, Ft)
        cen = Wp.mean(0)
        if ((Wp[Ft[:, 0]] - cen) * nrm[Ft[:, 0]]).sum() < 0:           # outward
            Ft = Ft[:, ::-1]
        bm.add(Wp, Ft, soil=stain * 0.4, fresh=0.0, spongy=0.0, hollow=0.0, tooth=1.0)
        placed.append((k, sd, Wp))
    return placed


# ------------------------------------------------------------------------------------------------ the skull
def _poly_dist(P, Q):
    """Distance from points P (n,3) to the polyline Q (m,3)."""
    best = np.full(len(P), 1e9)
    for a, b in zip(Q[:-1], Q[1:]):
        ab = b - a
        t = np.clip(((P - a) @ ab) / (ab @ ab + 1e-12), 0, 1)
        d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
        best = np.minimum(best, d)
    return best


def _skull_ycut(x):
    """Height of the cut that takes the jaw away: level under the tooth row, rising toward the cheek bones."""
    return 0.778 + 0.9 * np.maximum(0.0, np.abs(x) - 0.040)


def _skull_grooves(P, seed):
    """Distance (m) of points to the cranial sutures and a fracture line; arrays (d_suture, d_crack). The sutures are wavy lines on the vault."""
    w1 = 0.0045 * (fbm(P, 24.0, seed + 1, 2) - 0.5) * 2 + 0.0016 * np.sin(P[:, 2] * 410.0 + P[:, 1] * 190.0) + 0.0012 * (fbm(P, 120.0, seed + 6, 1) - 0.5) * 2
    w2 = 0.0045 * (fbm(P, 24.0, seed + 2, 2) - 0.5) * 2 + 0.0016 * np.sin(P[:, 0] * 380.0 + P[:, 1] * 210.0) + 0.0012 * (fbm(P, 120.0, seed + 7, 1) - 0.5) * 2
    r = P - np.array([0.0, 0.86, 0.0])
    sag = np.abs(P[:, 0] + w1) + 4.0 * np.maximum(0, 0.915 - P[:, 1]) + 3.0 * np.maximum(0, np.abs(P[:, 2] - 0.0) - 0.062)
    zc = 0.048 - 0.55 * np.maximum(0, 0.945 - P[:, 1]) * (1.0)
    cor = np.abs(P[:, 2] - zc + w2) + 3.0 * np.maximum(0, 0.865 - P[:, 1]) + 2.0 * np.maximum(0, 0.04 - P[:, 1] + 0.88)
    zl = -0.062 + 0.5 * np.maximum(0, 0.935 - P[:, 1]) * 0.0 - 0.45 * np.maximum(0, 0.93 - P[:, 1])
    lam = np.abs(P[:, 2] - zl + w1) + 4.0 * np.maximum(0, 0.86 - P[:, 1])
    ds = np.minimum(np.minimum(sag, cor), lam)
    # the crack: from the vault down across the temple toward the orbit, with a short branch
    K = np.array([(0.052, 0.926, 0.012), (0.061, 0.905, 0.022), (0.058, 0.884, 0.034), (0.064, 0.866, 0.052), (0.056, 0.852, 0.068), (0.047, 0.846, 0.083), (0.040, 0.848, 0.098)])
    Q = spline(K, 0.002)
    k_ = np.arange(len(Q))
    Q = Q + np.stack([0.003 * np.sin(k_ * 0.55) + 0.0012 * np.sin(k_ * 2.1), 0.002 * np.sin(k_ * 0.8 + 1) + 0.001 * np.sin(k_ * 2.7), 0.003 * np.sin(k_ * 0.45 + 2) + 0.0012 * np.sin(k_ * 2.3)], 1)
    K2 = np.array([(0.058, 0.884, 0.034), (0.071, 0.877, 0.036), (0.077, 0.865, 0.03)])
    dc = np.minimum(_poly_dist(P, Q), _poly_dist(P, spline(K2, 0.002)))
    return ds, dc


def skull_mesh(S, seed, lost=(("I2", -1), ("M1", 1), ("M3", -1), ("P2", 1)), broken=(("C", 1),)):
    """The skull cut from the skeleton model (model axes: up y, face +z), without its lower jaw: resting surface, sutures, a crack, deeper orbits
    and nasal opening, and the upper dental arch with its teeth. Returns (V, F, A)."""
    rng = random.Random(seed)
    V, F = _wpiece(S, S.largest(S.box(-0.1, 0.1, 0.7, 0.97)))
    V, F = _smooth_piece(V, F, 2)
    ycut = 0.778
    ds, dc = _skull_grooves(V, seed)
    # finer mesh along the sutures, the crack and the cut so they can be cut into the bone
    def band(M):
        a, b = _skull_grooves(M, seed)
        return (a < 0.004) | (b < 0.004) | (np.abs(M[:, 1] - ycut) < 0.014)
    V, F = _refine(V, F, band, 0.0017, 5)
    V, F = _refine(V, F, lambda M: np.ones(len(M), bool), 0.0042, 3)
    ds, dc = _skull_grooves(V, seed)
    N = _vnormals(V, F)
    gs = np.exp(-(ds / 0.0010) ** 2)
    gc = np.exp(-(dc / 0.0008) ** 2)
    # deeper eye sockets and nasal opening: the middle of each is pushed back (-z)
    dep = np.zeros(len(V))
    for sx in (-1, 1):
        r2 = ((V[:, 0] - sx * 0.031) / 0.017) ** 2 + ((V[:, 1] - 0.842) / 0.0155) ** 2
        dep += 0.013 * np.clip(1 - r2, 0, 1) ** 0.8 * (V[:, 2] < 0.108) * (V[:, 2] > 0.02)
    r2 = ((V[:, 0]) / 0.0085) ** 2 + ((V[:, 1] - 0.815) / 0.0125) ** 2
    dep += 0.009 * np.clip(1 - r2, 0, 1) ** 0.8 * (V[:, 2] < 0.118) * (V[:, 2] > 0.05)
    V = V + np.array([0, 0, -1.0]) * dep[:, None]
    V = V - N * (0.0006 * gs + 0.0010 * gc)[:, None]
    # cut the jaw away
    V, F = _clipd(V, F, V[:, 1] - _skull_ycut(V[:, 0]))
    ds, dc = _skull_grooves(V, seed)
    gs = np.exp(-(ds / 0.0012) ** 2)
    gc = np.exp(-(dc / 0.0009) ** 2)
    conc = _concavity(V, F, 12)
    orb = np.zeros(len(V))
    for sx in (-1, 1):
        r2 = ((V[:, 0] - sx * 0.031) / 0.021) ** 2 + ((V[:, 1] - 0.842) / 0.019) ** 2
        orb = np.maximum(orb, np.clip(1 - r2, 0, 1) * (V[:, 2] < 0.112))
    r2 = ((V[:, 0]) / 0.011) ** 2 + ((V[:, 1] - 0.815) / 0.016) ** 2
    orb = np.maximum(orb, np.clip(1 - r2, 0, 1) * (V[:, 2] < 0.12))
    bm = BMesh()
    bm.add(V, F, hollow=np.clip(np.maximum(conc, 1.1 * ss(orb * 1.5)), 0, 1), groove=np.clip(np.maximum(gs * 0.9, gc), 0, 1))
    loops = _border_loops(F)
    main = max(loops, key=len)
    for L in loops:
        Vc, Fc = _cap_polygon(V, L, np.array([0.0, 1.0, 0.0]), seed + len(L), maxlen=0.0028)
        if not len(Fc):
            continue
        nb_ = len(L)
        Vc[nb_:, 1] = _skull_ycut(Vc[nb_:, 0]) + (Vc[nb_:, 1] - 0.778)
        nrm = _vnormals(Vc, Fc)
        if nrm[:, 1].mean() > 0:
            Fc = Fc[:, ::-1]
        bm.add(Vc, Fc, soil=0.3, hollow=0.5, fresh=0.5, spongy=0.4)
    Cc, s = _arch_from_loop(V, main, ycut)
    placed = _dental_arch(bm, Cc, s, ycut, seed + 7, missing=lost, broken=broken)
    return bm.arrays(), placed


# ------------------------------------------------------------------------------------------------ resting poses
class _Support:
    """Height of whatever a piece can rest on, on a grid: the ledge top (as ray cast in the room) and the pieces already laid down."""
    def __init__(s, x0, x1, y0, y1, step=0.004, ledge=True):
        s.x0, s.y0, s.step = x0, y0, step
        s.nx, s.ny = int((x1 - x0) / step) + 2, int((y1 - y0) / step) + 2
        s.L = np.full((s.nx, s.ny), LTOP)
        if ledge:
            XY = np.array([(x0 + i * step, y0 + j * step) for i in range(s.nx) for j in range(s.ny)])
            s.L = _ledge_z(XY).reshape(s.nx, s.ny)
        s.T = np.full((s.nx, s.ny), -9.0)
        s._fill = np.full((s.nx, s.ny), -9.0)

    def _ij(s, x, y):
        return (x - s.x0) / s.step, (y - s.y0) / s.step

    def height(s, x, y, which="all"):
        fx, fy = s._ij(np.asarray(x, float), np.asarray(y, float))
        i0 = np.clip(np.floor(fx).astype(int), 0, s.nx - 2)
        j0 = np.clip(np.floor(fy).astype(int), 0, s.ny - 2)
        ax = np.clip(fx - i0, 0, 1)
        ay = np.clip(fy - j0, 0, 1)
        H = np.maximum(s.L, s._fill) if which == "all" else s.L

        def g(a):
            return a[i0, j0] * (1 - ax) * (1 - ay) + a[i0 + 1, j0] * ax * (1 - ay) + a[i0, j0 + 1] * (1 - ax) * ay + a[i0 + 1, j0 + 1] * ax * ay
        return g(H)

    def add(s, W):
        i = np.clip(np.round((W[:, 0] - s.x0) / s.step).astype(int), 0, s.nx - 1)
        j = np.clip(np.round((W[:, 1] - s.y0) / s.step).astype(int), 0, s.ny - 1)
        np.maximum.at(s.T, (i, j), W[:, 2])
        T = s.T
        f = T.copy()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                f = np.maximum(f, np.roll(np.roll(T, di, 0), dj, 1) - 0.0006 * (abs(di) + abs(dj)))
        s._fill = np.where(f > -8, f, -9.0)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _settle(V, sup, xy, yaw, cands, rng, name="", nsamp=3000):
    """Lay the piece V (n,3) down on `sup`: among the candidate orientations (3x3 matrices applied before the yaw) take the one in which its centre
    of mass ends lowest, then rock it by a few degrees to settle. Returns the world vertices."""
    c = V.mean(0)
    idx = np.unique(np.linspace(0, len(V) - 1, min(nsamp, len(V))).astype(int))
    Vs = V[idx] - c
    Rz = _rz(yaw)
    xy = np.asarray(xy, float)

    def rest(R):
        Q = Vs @ R.T
        Q[:, 0] += xy[0]
        Q[:, 1] += xy[1]
        H = sup.height(Q[:, 0], Q[:, 1])
        return float((H - Q[:, 2]).max()) + 0.0002

    best, bh = None, 9.0
    for Rc in cands:
        R = Rz @ Rc
        h = rest(R)
        if h < bh:
            best, bh = R, h
    for step in (4.0, 2.0, 1.0):
        improved = True
        while improved:
            improved = False
            for ax in ((1, 0, 0), (0, 1, 0)):
                for sg in (-1, 1):
                    R = rotm(ax, math.radians(step * sg)) @ best
                    h = rest(R)
                    if h < bh - 1e-6:
                        best, bh, improved = R, h, True
    Wd = (V - c) @ best.T
    Wd[:, 0] += xy[0]
    Wd[:, 1] += xy[1]
    Wd[:, 2] += bh
    gap = float((Wd[:, 2] - sup.height(Wd[:, 0], Wd[:, 1])).min())
    sup.add(Wd)
    return Wd, gap


def _long_cands(V):
    """Orientations of a long piece: its long axis along x, rolled through a full turn."""
    c = V - V.mean(0)
    w, v = np.linalg.eigh(np.cov(c.T))
    R0 = _rot_to(v[:, 2], (1.0, 0.0, 0.0))
    return [rotm((1, 0, 0), math.radians(a)) @ R0 for a in range(0, 360, 10)]


def _any_cands(seed, n=40):
    rng = random.Random(seed)
    out = [np.eye(3)]
    for ax in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        for a in (90, 180, 270):
            out.append(rotm(ax, math.radians(a)))
    for _ in range(n):
        out.append(rotm((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)), rng.uniform(0, 6.283)))
    return out


def _skull_cands():
    Rm = np.array([[0, 0, 1.0], [1, 0, 0], [0, 1, 0]])                 # model (x, y up, z face) -> room (face +x, up +z)
    return [rotm((0, 1, 0), math.radians(a)) @ Rm for a in range(-44, 45, 4)]


def mat_skeleton():
    """Old crypt bone: grey-brown to dull ivory, matte and chalky on the high spots, dark soil staining in hollows, cracks and sockets, dust on the
    upward faces, teeth stained darker. Reads the per-vertex flags 'bn' (soil, fresh break, spongy, hollow) and 'bn2' (tooth, groove)."""
    m, new = _mat(MP + "skeleton")
    if new:
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        oc = _objcoord(nt)
        bn = _attr_node(nt, "bn")
        bn2 = _attr_node(nt, "bn2")
        s1 = _sep(nt, bn.outputs["Color"])
        s2 = _sep(nt, bn2.outputs["Color"])
        soil, fresh, spongy = s1.outputs[0], s1.outputs[1], s1.outputs[2]
        hollow = bn.outputs["Alpha"]
        tooth, groove = s2.outputs[0], s2.outputs[1]
        n_big = _noise(nt, 9.0, 5, 0.6, oc)
        n_mid = _noise(nt, 38.0, 6, 0.65, oc)
        n_fine = _noise(nt, 210.0, 4, 0.6, oc)
        n_pit = _noise(nt, 320.0, 3, 0.5, oc)
        # base bone tone, mottled grey-brown to ivory
        tone = _ramp(nt, [(0.3, (0.04, 0.032, 0.022)), (0.55, (0.085, 0.07, 0.05)), (0.8, (0.15, 0.13, 0.095))], n_big.outputs["Fac"])
        col = _mix(nt, _ramp(nt, [(0.4, (0, 0, 0)), (0.7, (1, 1, 1))], n_mid.outputs["Fac"]).outputs["Color"], tone.outputs["Color"], (0.07, 0.06, 0.044))
        # chalky worn high spots: where the surface is not hollow and the fine noise is high
        chalk_f = _math(nt, "MULTIPLY", _ramp(nt, [(0.55, (0, 0, 0)), (0.8, (1, 1, 1))], n_fine.outputs["Fac"]).outputs["Color"], _math(nt, "SUBTRACT", 1.0, hollow, True), True)
        col = _mix(nt, _math(nt, "MULTIPLY", chalk_f, 0.5), col, (0.25, 0.235, 0.2))
        # dust lying on the upward facing surfaces
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sepn = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geo.outputs["Normal"], sepn.inputs[0])
        up = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", sepn.outputs[2], 0.25, True), 1.25, True)
        dust = _math(nt, "MULTIPLY", up, _ramp(nt, [(0.35, (0.2, 0.2, 0.2)), (0.7, (1, 1, 1))], n_mid.outputs["Fac"]).outputs["Color"], True)
        col = _mix(nt, _math(nt, "MULTIPLY", dust, 0.5), col, (0.22, 0.2, 0.165))
        # soil staining: patches, hollows, cracks, the marrow cavity, the sockets
        patch = _ramp(nt, [(0.38, (0, 0, 0)), (0.62, (1, 1, 1))], _noise(nt, 5.0, 4, 0.5, oc).outputs["Fac"])
        stain = _math(nt, "MAXIMUM", _math(nt, "MAXIMUM", _math(nt, "MULTIPLY", patch.outputs["Color"], 0.75), _math(nt, "MULTIPLY", hollow, 0.95)), _math(nt, "MAXIMUM", soil, _math(nt, "MULTIPLY", groove, 0.95)), False)
        stain_col = _ramp(nt, [(0.2, (0.024, 0.018, 0.012)), (0.7, (0.056, 0.043, 0.03))], n_fine.outputs["Fac"])
        col = _mix(nt, _math(nt, "MINIMUM", stain, 1.0), col, stain_col.outputs["Color"])
        # the broken faces: a little cleaner and paler, with trabecular pits in the spongy bone
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.feature = "DISTANCE_TO_EDGE"
        vor.inputs["Scale"].default_value = 520.0
        nt.links.new(oc, vor.inputs["Vector"])
        trab = _ramp(nt, [(0.0, (1, 1, 1)), (0.0035, (0, 0, 0))], vor.outputs["Distance"])
        spg = _mix(nt, trab.outputs["Color"], (0.035, 0.026, 0.017), (0.17, 0.145, 0.105))
        col = _mix(nt, _math(nt, "MULTIPLY", fresh, 0.8), col, (0.17, 0.15, 0.11))
        col = _mix(nt, _math(nt, "MULTIPLY", spongy, 0.9), col, spg)
        # teeth: dentin ivory to brown with dark stained fissures
        tcol = _ramp(nt, [(0.25, (0.045, 0.031, 0.018)), (0.6, (0.13, 0.1, 0.06)), (0.85, (0.2, 0.165, 0.105))], _noise(nt, 85.0, 5, 0.6, oc).outputs["Fac"])
        col = _mix(nt, tooth, col, tcol.outputs["Color"])
        nt.links.new(col, b.inputs["Base Color"])
        rough = _math(nt, "SUBTRACT", 0.86, _math(nt, "MULTIPLY", tooth, 0.28))
        nt.links.new(rough, b.inputs["Roughness"])
        _set(b, "Specular IOR Level", 0.28)
        _set(b, "Metallic", 0.0)
        h1 = _math(nt, "ADD", _math(nt, "MULTIPLY", n_fine.outputs["Fac"], 0.6), _math(nt, "MULTIPLY", n_pit.outputs["Fac"], 0.4))
        bp = _bump(nt, h1, 0.55, 0.0016)
        bp2 = nt.nodes.new("ShaderNodeBump")
        bp2.inputs["Distance"].default_value = 0.0006
        nt.links.new(spongy, bp2.inputs["Strength"])
        nt.links.new(vor.outputs["Distance"], bp2.inputs["Height"])
        nt.links.new(bp, bp2.inputs["Normal"])
        nt.links.new(bp2.outputs["Normal"], b.inputs["Normal"])
    return m




def _bone_object(col, name, V, F, A, mat):
    A = np.asarray(A, np.float32)
    A1 = np.concatenate([A[:, :3], A[:, 3:4]], 1)
    A2 = np.concatenate([A[:, 4:6], np.zeros((len(A), 2), np.float32)], 1)
    F = np.asarray(F, np.int64)
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return make(col, name, (np.asarray(V, float), np.zeros((0, 4), np.int64), F[ok]), mat, attr=lambda P, N: {"bn": A1, "bn2": A2}, recalc=True, smooth=True)


# ------------------------------------------------------------------------------------------------ the lower jaw and the loose pieces
def mandible_mesh(seed, lost=(("I2", 1), ("M1", -1), ("P1", 1), ("M3", 1), ("M2", -1))):
    """A mandible without its skull: model axes as the skull (up y, front +z), the body's U along the floor of the mouth, ramus and condyle on each
    side, lower teeth seated in the body, some lost. Returns (V, F, A)."""
    rng = random.Random(seed)
    bm = BMesh()
    tt = np.linspace(-1, 1, 15)
    body = np.stack([0.0455 * tt * np.abs(tt) ** 0.15, np.zeros(15), 0.056 - 0.066 * tt * tt], 1)
    rh = 0.0125 - 0.0018 * np.abs(tt)
    V, F = _lofted(body, 0.0062 + 0.0008 * np.abs(tt), rh, sides=14, up=(0, 1, 0), step=0.0016, sq=2.8)
    parts = [(V, F)]
    for sd in (-1, 1):
        ram = np.array([(sd * 0.0446, -0.010, -0.010), (sd * 0.0485, 0.012, -0.016), (sd * 0.0508, 0.036, -0.021), (sd * 0.0520, 0.050, -0.025)])
        v, f = _lofted(ram, [0.0046, 0.0040, 0.0036, 0.0038], [0.0150, 0.0145, 0.0120, 0.0075], sides=10, up=(0, 0, 1), step=0.0018, sq=2.7)
        parts.append((v, f))
        cor = np.array([(sd * 0.0500, 0.034, -0.006), (sd * 0.0506, 0.050, 0.0), (sd * 0.0510, 0.0625, 0.0065)])
        v, f = _lofted(cor, [0.0034, 0.0030, 0.0018], [0.0085, 0.0058, 0.0024], sides=8, up=(0, 0, 1), step=0.002, sq=2.4)
        parts.append((v, f))
        e = ellipsoid((sd * 0.0522, 0.0605, -0.0285), (0.0046, 0.0044, 0.0070), 2)
        parts.append((e[0], e[2]))
    e = ellipsoid((0, -0.0108, 0.0555), (0.0105, 0.0058, 0.008), 2)
    parts.append((e[0], e[2]))
    for i, (v, f) in enumerate(parts):
        v = _disp(v, f, 0.0012, 90.0, seed + i, 2)
        bm.add(v, f, hollow=_concavity(v, f, 8) * 0.7)
    # lower teeth: standing on the body, roots in it
    seg = np.linalg.norm(np.diff(body[:, [0, 2]], axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    s -= s[7]
    cx = np.interp(np.linspace(s[0], s[-1], 200), s, body[:, 0])
    cz = np.interp(np.linspace(s[0], s[-1], 200), s, body[:, 2])
    ss_ = np.linspace(s[0], s[-1], 200)
    kinds = ["I1", "I2", "C", "P1", "P2", "M1", "M2", "M3"]
    wdt = {"I1": 5.4, "I2": 6.0, "C": 6.9, "P1": 7.0, "P2": 7.2, "M1": 11.0, "M2": 10.4, "M3": 10.0}
    for sd in (-1, 1):
        acc = 0.0
        for k in kinds:
            w = wdt[k] * 1e-3 * 0.9
            sv = sd * (acc + w / 2)
            acc += w
            if (k, sd) in lost:
                continue
            x = np.interp(sv, ss_, cx)
            z = np.interp(sv, ss_, cz)
            x2, z2 = np.interp(sv + 0.0015, ss_, cx), np.interp(sv + 0.0015, ss_, cz)
            x1, z1 = np.interp(sv - 0.0015, ss_, cx), np.interp(sv - 0.0015, ss_, cz)
            t = unit(np.array([x2 - x1, 0.0, z2 - z1]))
            o = np.array([-t[2], 0.0, t[0]])
            wr = float(np.clip(_WEAR[k] * 0.9 + rng.uniform(-0.15, 0.15), 0.05, 1.0))
            Vt, Ft = tooth_mesh(k, seed + int(abs(sv) * 1e4) % 811 + sd * 3, wear=wr, scale=0.88 if k[0] != "I" else 0.78, lower=True)
            Ft = np.asarray(Ft)[:, ::-1]
            top = 0.0125 - 0.0012
            W = np.array([x, 0.0, z]) + t * Vt[:, 0:1] + o * Vt[:, 2:3] + np.array([0, 1.0, 0]) * (-Vt[:, 1:2]) + np.array([0, top + _TOOTH[k][2] * (1 - 0.35 * wr) * (0.78 if k[0] == "I" else 0.88) - 0.0006, 0])
            bm.add(W, Ft, soil=0.2 + 0.3 * rng.random(), tooth=1.0)
    return bm.arrays()


def loose_tooth_mesh(kind, seed):
    Vt, Ft = tooth_mesh(kind, seed, wear=0.5 + 0.1 * (seed % 3))
    bm = BMesh()
    bm.add(Vt, Ft, soil=0.3, tooth=1.0)
    return bm.arrays()


_LB["femur2"] = dict(box=(-0.17, -0.04, -0.34, 0.10), cuts=((-0.255, 1, "hollow"), (0.0, -1, "spongy")))
_REG = {"BonesC": (37.55, 39.75, -3.2, -2.62), "BonesD": (41.1, 42.35, -3.6, -2.62)}
# piece, x, y, yaw (degrees); laid down in this order, each resting on the ledge and on what is already there
_LAY = {
    "BonesC": [("femur2", 38.60, -3.00, 8), ("rib:0", 38.52, -2.94, 64), ("rib:1", 38.66, -2.86, 12), ("rib:2", 38.44, -3.06, -48), ("jaw", 38.80, -2.77, 28),
               ("skull", 39.02, -2.90, 118), ("vert:0", 39.34, -2.80, 30), ("vert:1", 38.58, -2.74, 130), ("vert:2", 38.30, -2.86, 75),
               ("rib:3", 38.82, -3.04, -22), ("fing:0", 39.22, -2.72, 20), ("fing:1", 38.72, -2.92, 95), ("fing:2", 38.40, -2.72, 140), ("fing:3", 39.10, -3.06, 60),
               ("fing:5", 38.62, -2.97, 20), ("tooth:C", 38.92, -2.72, 40), ("tooth:M1", 38.97, -2.68, 130), ("tooth:I2", 39.18, -2.99, 10)],
    "BonesD": [("femur", 41.55, -3.30, 6), ("tibia", 41.96, -3.27, -20), ("fibula", 42.12, -3.47, 72), ("rib:0", 41.42, -3.04, 62), ("rib:1", 41.64, -3.20, 28),
               ("humerus", 41.72, -3.04, 172), ("rib:2", 42.06, -3.04, -35), ("ulna", 41.86, -2.88, 22), ("radius", 41.46, -2.80, -30), ("rib:3", 41.88, -3.00, 100),
               ("rib:4", 42.18, -3.32, -70), ("vert:3", 41.32, -2.96, 60), ("vert:4", 41.98, -2.80, 20), ("vert:5", 41.80, -3.50, 100),
               ("fing:4", 41.52, -2.72, 20), ("fing:5", 41.70, -3.12, 120), ("fing:6", 42.22, -3.02, 50), ("fing:7", 41.28, -3.30, 80), ("fing:8", 41.96, -3.38, 10),
               ("fing:9", 41.76, -2.78, 70)],
}


def _make_piece(S, key, seed):
    """(V, F, A, cands-kind) of one loose bone in its own frame."""
    k, _, n = key.partition(":")
    n = int(n) if n.isdigit() else 0
    if key == "skull":
        (V, F, A), _placed = skull_mesh(S, seed)
        return V, F, A, "skull"
    if key == "jaw":
        V, F, A = mandible_mesh(seed)
        return V, F, A, "any"
    if key in _LB:
        V, F, A = long_bone_mesh(S, key, seed)
        return V, F, A, "long"
    if k == "rib":
        R = (0.118, 0.131, 0.146, 0.157, 0.164)[n % 5]
        V, F, A = rib_mesh(seed + 5 * n, R=R, arc=(2.05, 1.95, 2.3, 2.15, 2.0)[n % 5], size=1.0, brk=(n % 5) != 2)
        return V, F, A, "flat"
    if k == "vert":
        V, F, A = vertebra_mesh(seed + n, kind="lumbar" if n % 2 else "thoracic")
        return V, F, A, "any"
    if k == "fing":
        L, r, kind = ((0.058, 0.0052, "meta"), (0.042, 0.0046, "prox"), (0.027, 0.0041, "mid"), (0.019, 0.0036, "dist"))[n % 4]
        V, F, A = phalanx_mesh(seed + n, L=L, r=r, kind=kind)
        return V, F, A, "long"
    if k == "tooth":
        V, F, A = loose_tooth_mesh(key.split(":")[1], seed)
        return V, F, A, "any"
    raise KeyError(key)


def pile_bones(col, name, region, seed, n_long=3, with_skull=True, ribs=3, ledge_z=LTOP, side=1):
    """Human remains as they lay after the body rotted away and was disturbed: a broken skull without its lower jaw (jaw, loose teeth nearby), long
    bones broken short with thick walls, ribs and vertebrae, hand bones, overlapping, each resting on the ledge or on whatever is below it (the
    pose is found by letting its centre of mass sink as low as the supports allow). Bones are cut from props/skeleton_stand.glb or modelled."""
    S, _ = _sk_data()
    mat = mat_skeleton()
    sup = _Support(*_REG[name])
    rng = random.Random(seed)
    placed = []
    for n_, (piece, px, py, yaw) in enumerate(_LAY.get(name, [])):
        V, F, A, kind = _make_piece(S, piece, seed * 7 + n_ * 13)
        if kind == "long":
            cands = _long_cands(V)
        elif kind == "skull":
            cands = _skull_cands()
        elif kind == "flat":
            cands = [np.eye(3), rotm((1, 0, 0), math.pi)] + [rotm((1, 0, 0), math.radians(a)) for a in (-20, 20, 160, 200)]
        else:
            cands = _any_cands(seed + n_)
        Wd, gap = _settle(V, sup, (px, py), math.radians(yaw), cands, rng, piece)
        ob = _bone_object(col, f"{PRE}{name}_{piece.replace(':', '')}", Wd, F, A, mat)
        gl = _lowest_gap(Wd, 80)
        ext = np.ptp(Wd, axis=0)
        print(f"CONTACT {name}_{piece}: gap under it {gap * 1000:+.2f} mm (ledge/bones below), ledge ray {gl * 1000:+.1f} mm; extent {ext[0]:.2f} x {ext[1]:.2f} x {ext[2]:.2f} m")
        placed.append((piece, Wd))
    for i in range(len(placed)):                                     # nothing may pass through another piece
        for j in range(i + 1, len(placed)):
            a, b = placed[i][1][::25], placed[j][1][::25]
            if (a[:, 0].max() < b[:, 0].min() - 0.01 or b[:, 0].max() < a[:, 0].min() - 0.01 or a[:, 1].max() < b[:, 1].min() - 0.01 or b[:, 1].max() < a[:, 1].min() - 0.01):
                continue
            d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min()
            if d < 0.0015:
                print(f"WARNING {name}: {placed[i][0]} and {placed[j][0]} come within {d * 1000:.1f} mm")




def _shard(rng, h, cuts, flake=False):
    """An angular limestone fragment: a box of half-sizes h cut by `cuts` random planes, flat fracture faces, capped."""
    sx, sy, sz = h
    G = np.array([(x, y, z) for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    T = np.array([t for q in quads for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))], np.int64)
    pl = []
    for _ in range(cuts):
        n = unit(np.array([rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1) * (0.25 if flake else 1.0)]))
        sup = float(np.abs(n) @ np.array(h))
        pl.append((n * sup * rng.uniform(0.35, 0.8), -n))
    V, U, F = sk_cut(G, np.zeros((8, 2)), T, np.ones(len(T), bool), pl, seed=rng.randint(0, 99), rough=0.0, dish=0.0)
    ref = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[ref] = np.arange(len(ref))
    return V[ref], remap[F]


def _chips(col, name, seed, cx, xr, yr, ymin, ymax):
    """Fragments broken from the slab, heaped below its broken corner: a few angular lumps, thinner flakes, crumbs and a dusting of grains, each
    resting on the ledge (lowest point 1 to 2 mm into it)."""
    rng = random.Random(seed)
    spec = [(0.016, 0.03, 3, False), (0.009, 0.017, 8, False), (0.0045, 0.009, 22, False), (0.008, 0.02, 14, True), (0.0022, 0.005, 46, False), (0.0007, 0.0016, 150, False)]
    cy = (ymin + ymax) / 2
    acc = Acc()
    depth = []
    for lo, hi, cnt, flake in spec:
        for _i in range(cnt):
            s = rng.uniform(lo, hi)
            h = (s * rng.uniform(0.7, 1.3), s * rng.uniform(0.5, 1.2), s * rng.uniform(0.35, 0.8))
            if flake:
                h = (s * rng.uniform(0.8, 1.4), s * rng.uniform(0.6, 1.1), rng.uniform(0.0006, 0.0017))
            V, F = _shard(rng, h, rng.randint(1, 3) if flake else rng.randint(3, 5), flake)
            best, bn = None, -1
            for _t in range(10):
                R = rotm((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)), rng.uniform(0, 6.28))
                W = (V - V.mean(0)) @ R.T
                nlow, ok = _support(W, 0.0012)
                if ok * 10 + nlow > bn:
                    best, bn = W, ok * 10 + nlow
            wide = 1.0 if hi > 0.01 else 1.8
            r = abs(rng.gauss(0, 1)) ** 1.2 * wide
            a = rng.uniform(0, 6.28)
            px = float(np.clip(cx + r * xr * math.cos(a), cx - 0.16, cx + 0.22))
            py = float(np.clip(cy + r * yr * math.sin(a), ymin, ymax))
            W = best + np.array([px, py, 0.0])
            emb = rng.uniform(0.001, 0.002) if hi > 0.002 else rng.uniform(0.0003, 0.0007)
            g = _lowest_gap(W, 12)
            W[:, 2] += -g - emb
            depth.append(-_lowest_gap(W, 12) * 1000)
            acc.add(W, None, F)
    d = np.array(depth)
    print(f"CONTACT {name}: {len(d)} fragments, lowest point {d.min():.2f} to {d.max():.2f} mm into the ledge (none floats)")
    return acc


def leaning_slab(col, seed):
    wall_y = -3.58
    W, Hh, T = 0.78, 0.86, 0.085
    txt_lines = [("HIC IACET", 1.0), ("VICTOR", 1.0), ("BARO DE FRANKENSTEIN", 0.62), ("ANNO MDCLXXXIX", 0.62)]
    cell = 0.0125
    TW, TH = W - 0.12, Hh - 0.2
    sdt = text_sdf(txt_lines, cell, TW, TH, 0.0005, gap=1.2, seed=seed)         # Roman capitals as a signed distance field, 0.5 mm pixels
    R2 = 0.02
    carved = {}

    def prof(d):
        d = np.asarray(d, float)
        return np.where(d < R2, -R2 + np.sqrt(np.clip(R2 ** 2 - (R2 - d) ** 2, 0, None)), 0.0)

    def field(X, Y, d):
        P3 = np.stack([X.ravel(), Y.ravel(), np.full(X.size, seed * 1.0)], 1)

        def nz(f, s, o=3):
            return fbm(P3, f, seed + s, o).reshape(X.shape) - 0.5
        s = sample_field(sdt, TW, TH, X + TW / 2, TH / 2 - Y)
        s = s + 0.0012 * nz(170.0, 21, 2) + 0.0005 * nz(520.0, 22, 1)                 # the chisel never ran quite straight
        din = -s
        e = 0.0004
        hc = 0.95 * 0.5 * (din + np.sqrt(din * din + e * e))                           # V cut: depth grows with the way in from the edge
        hc = 0.0058 * np.tanh(hc / 0.0058)
        wear = (1 - 0.7 * ss((nz(7.0, 4) + 0.5 - 0.66) * 7)) * (1 - 0.3 * ss((nz(23.0, 6, 2) + 0.5 - 0.66) * 6))
        h = hc * wear * ss(d / 0.03)
        carved["h"] = h
        bd = np.abs(np.maximum(np.abs(X) - (W / 2 - 0.045), np.abs(Y) - (Hh / 2 - 0.045)))
        groove = 0.004 * np.clip(1 - bd / 0.0045, 0, 1) * ss(d / 0.02)
        rough = 0.0025 * nz(24.0, 0)
        chip = -0.014 * ss((0.04 - np.hypot(X - W / 2, Y - Hh / 2)) / 0.025) - 0.009 * ss((0.05 - np.hypot(X + W / 2 - 0.02, Y + Hh / 2 - 0.03)) / 0.02)
        pit = -0.003 * ss((nz(30.0, 8, 2) + 0.5 - 0.66) * 8)
        return -h - groove + rough + chip + pit
    top, body = plate(W / 2, Hh / 2, -T, prof, field, rc=0.03, step=0.0012, inset=0.003)
    tilt = math.radians(13.5)
    Rl = rotm((1, 0, 0), tilt)                       # the head leans BACK, toward the wall at y = -3.6
    base = np.array([40.75, 0.0, 0.0])

    def place(V):
        W3 = np.column_stack([-V[:, 0], V[:, 2], V[:, 1] + Hh / 2])
        return W3 @ Rl.T + base
    allv = np.concatenate([place(np.asarray(top[0], float)), place(np.asarray(body[0], float))])
    base += (0.0, -3.596 - allv[:, 1].min(), LTOP - 0.003 - allv[:, 2].min())      # top edge on the wall, foot on the ledge
    foot = allv[allv[:, 2] < allv[:, 2].min() + 0.05, 1].max() + base[1]
    print(f"CONTACT slab: back edge y {allv[:, 1].min() + base[1]:.3f} (wall -3.600), foot z {allv[:, 2].min() + base[2]:.3f} (ledge {LTOP}), foot reaches y {foot:.3f} (ledge edge -2.700)")
    acc = Acc()
    acc.add(*xf(top, place, flip=True))
    acc.add(*xf(body, place, flip=True))
    ntop = len(np.asarray(top[0]))
    sattr = stone_attr(seed, 0.5, 0.5)

    def attr(P, N):
        A = sattr(P, N)["h2m"]
        h = carved["h"].ravel()
        k = ss(h / 0.0007) * (0.7 + 0.3 * fbm(P[:ntop].astype(float), 300.0, seed + 31, 2))          # dirt packed into the cuts
        A[:ntop, 1] = np.maximum(A[:ntop, 1], 0.92 * k)
        A[:ntop, 3] = np.maximum(A[:ntop, 3], 0.7 * k)
        return {"h2m": A}
    make(col, PRE + "FallenSlab", acc, mats.aged_stone(), attr=attr, recalc=False)
    # the fragments that came off the corner lie on the ledge below it, in front of the foot
    ch = _chips(col, "SlabChips", seed, base[0] - W / 2 + 0.03, 0.085, 0.07, foot + 0.015, -2.76)

    def fresh(P, N):
        A = stone_attr(seed + 3, 0.78, 0.12)(P, N)["h2m"]
        A[:, 1] *= 0.35
        return {"h2m": A}
    make(col, PRE + "SlabChips", ch, mats.aged_stone(), attr=fresh, recalc=True, smooth=False)


def webs(col):
    rng = random.Random(77)
    A = Acc()
    for (x0, side) in LEDGES:
        wy = side * 3.57
        for k, xe in enumerate((x0 + 0.06, x0 + 2.04)):
            sx = 1 if k == 0 else -1
            hub = (xe + sx * 0.12, wy - side * 0.05, LTOP + 0.4)
            anch = [(xe, wy, LTOP + 0.85), (xe + sx * 0.5, wy, LTOP + 0.72), (xe + sx * 0.58, wy, LTOP + 0.0), (xe + sx * 0.3, side * 3.2, LTOP + 0.02), (xe, side * 3.25, LTOP + 0.05),
                    (xe - sx * 0.05, wy, LTOP + 0.1)]
            web(A, hub, anch, int(x0 * 7 + k * 13 + side))
        hub = (x0 + 1.0, side * 3.45, 2.5)
        anch = [(x0 + 0.5, side * 3.57, 2.12), (x0 + 1.5, side * 3.57, 2.15), (x0 + 1.0, side * 3.3 * 0.985, 2.9), (x0 + 0.4, side * 3.33, 2.8), (x0 + 1.6, side * 3.3, 2.85)]
        web(A, hub, anch, int(x0 * 5 + side * 3), turns=7)
    # between the effigies and the vault, and over the effigy feet
    web(A, (42.7, 1.55, 1.6), [(42.62, 1.2, 1.12), (42.9, 1.75, 1.12), (42.5, 1.85, 1.35), (43.0, 1.4, 1.3)], 5, turns=5)
    web(A, (40.2, -1.45, 1.45), [(40.1, -1.1, 1.12), (40.35, -1.8, 1.1), (39.9, -1.75, 1.35), (40.5, -1.4, 1.3)], 6, turns=5)
    web(A, (18.1, 0.6, 0.55), [(18.2, 0.5, 0.78), (17.95, 0.7, 0.2), (18.4, 0.8, 0.3)], 8, turns=4)
    make(col, PRE + "Cobwebs", A, mat_web(), recalc=False, smooth=False)


# ----------------------------------------------------------------------------------------------------------- slab and bucket
def slab(col):
    rng = random.Random(5)
    hx, hy, rc = SLABL / 2, SLABW / 2, 0.07
    zb, ztop = 0.78, SLABTOP
    zedge = 0.885
    rolled = 0.05

    def prof(d):
        d = np.asarray(d, float)
        roll = zedge + np.sqrt(np.clip(rolled ** 2 - (rolled - np.minimum(d, rolled)) ** 2, 0, None))
        shoulder = 0.935 + (ztop - 0.935) * ss((d - rolled) / 0.04)
        return np.where(d < rolled, roll, shoulder)

    dr = np.array([-hx + 0.14, 0.31])                                            # drain hole (foot end, -x)

    def groove_mask(X, Y):
        g1 = np.exp(-(np.abs(-rr_sd(X, Y, hx - 0.135, hy - 0.135, rc * 0.4)) / 0.011) ** 2)
        sl = (X + hx) / (2 * hx)
        c1 = np.exp(-(((Y - (0.31 * np.clip(1 - sl, 0, 1) ** 1.6)) / 0.009) ** 2)) * (X > dr[0]) * (X < hx - 0.35)
        c2 = np.exp(-(((Y - (0.24 + 0.07 * (1 - sl))) / 0.008) ** 2)) * (X > dr[0]) * (X < hx - 0.5) * 0.8
        c3 = np.exp(-(((Y + 0.24) / 0.008) ** 2)) * (X > dr[0] + 0.1) * (X < hx - 0.5) * 0.8
        return np.clip(g1 + c1 + c2 + c3, 0, 1)

    def field(X, Y, d):
        sh = X.shape
        sl = (X + hx) / (2 * hx)
        tilt = -0.0025 * np.clip(1 - sl, 0, 1) * ss(d / 0.1)
        hole = np.hypot(X - dr[0], Y - dr[1])
        hl = ss((0.034 - hole) / 0.004)
        Z = -0.0105 * groove_mask(X, Y) * ss(d / 0.06) + tilt
        Z = Z * (1 - hl) + (-0.06) * hl
        Z += 0.0012 * (fbm(np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1), 40.0, 3, 3).reshape(sh) - 0.5) * ss(d / 0.05)
        return Z
    top, body = plate(hx, hy, zb, prof, field, rc=rc, step=0.0065, inset=0.004, body_top=zedge)
    Vt, Qt, _ = top
    X, Y = Vt[:, 0], Vt[:, 1]
    Pw = np.stack([X + SLABX, Y, Vt[:, 2]], 1)

    acc = Acc()
    acc.add(*xf(top, lambda V: V + (SLABX, SLABY, 0)))
    acc.add(*xf(body, lambda V: V + (SLABX, SLABY, 0)))
    make(col, PRE + "MarbleSlab", acc, mat_marble((SLABX + dr[0], dr[1], 0.9)), recalc=False)
    # supports, coursed stone
    st = stone.stains(soot=0.15, damp=0.9, damp_floor=0.8, seed=9)
    for k, dx in enumerate((-0.8, 0.8)):
        stone.ashlar(col, f"{PRE}SlabSupport{k}", (-0.27, 0.27, -0.42, 0.42, 0.0, 0.782), origin=(SLABX + dx, SLABY, FL), course=0.2, length=0.5, seed=31 + k, stain=st)
    stone.blocks(col, PRE + "SlabPlinths", [(-0.33, 0.33, -0.47, 0.47, 0.0, 0.05)], origin=(SLABX - 0.8, SLABY, FL), seed=33, stain=st, r=0.02)
    stone.blocks(col, PRE + "SlabPlinths2", [(-0.33, 0.33, -0.47, 0.47, 0.0, 0.05)], origin=(SLABX + 0.8, SLABY, FL), seed=34, stain=st, r=0.02)
    # drain grate and lead spout
    dx0, dy0 = SLABX + dr[0], dr[1]
    runs = [((dx0 - 0.03, dy0 + o, 0.897), (dx0 + 0.03, dy0 + o, 0.897), (0.006, 0.004)) for o in (-0.016, 0.0, 0.016)]
    runs += [((dx0 + o, dy0 - 0.03, 0.9), (dx0 + o, dy0 + 0.03, 0.9), (0.005, 0.005)) for o in (-0.018, 0.0, 0.018)]
    metal.bars(col, PRE + "DrainGrate", runs, round_=False)
    metal.bar(col, PRE + "DrainSpout", [(dx0, dy0, 0.79), (dx0 - 0.01, dy0 + 0.0, 0.7), (dx0 - 0.045, dy0 + 0.03, 0.55), (dx0 - 0.1, dy0 + 0.05, 0.43), (dx0 - 0.1, dy0 + 0.05, 0.36)], (0.036, 0.036), round_=True, sides=14)
    # headrest block at the head (+x) end: oak with a saddle for the neck
    hr = Acc()
    hxr = SLABX + hx - 0.30
    pr = lambda d: np.where(d < 0.018, 0.0 + 0.07 * np.sqrt(np.clip(1 - ((0.018 - d) / 0.018) ** 2, 0, 1)) , 0.07)
    fl = lambda X, Y, d: -0.03 * np.exp(-(Y / 0.11) ** 2) * ss(d / 0.03) * (1 + 0.0 * X) - 0.006 * (fbm(np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1), 25.0, 4, 3).reshape(X.shape) - 0.5)
    top, body = plate(0.12, 0.23, 0.0, pr, fl, rc=0.03, step=0.006, inset=0.003, body_top=0.0)
    mv = lambda V: V + (hxr, 0.0, SLABTOP - 0.001)
    hr.add(*xf(top, mv))
    hr.add(*xf(body, mv))
    make(col, PRE + "HeadBlock", hr, mats.dark_oak("table"), recalc=False, uv_axis=(0, 1, 0))
    # bucket under the drain
    bucket(col, (SLABX - 1.32, 0.36))


def bucket(col, c):
    rng = random.Random(14)
    A = Acc()
    n = 16
    rb, rt, h = 0.125, 0.168, 0.3
    for i in range(n):
        a = 2 * math.pi * i / n + rng.uniform(-0.02, 0.02)
        ca, sa = math.cos(a), math.sin(a)
        hh = h + rng.uniform(-0.006, 0.006)
        pts = [(c[0] + rb * ca, c[1] + rb * sa, 0.008 + FL * 0), (c[0] + (rb + rt) / 2 * ca, c[1] + (rb + rt) / 2 * sa, 0.008 + hh / 2), (c[0] + rt * ca, c[1] + rt * sa, 0.008 + hh)]
        V, Q, T = loft(pts, 0.0245 * (1 + rng.uniform(-0.04, 0.04)), 0.0085, sides=10, up=(ca, sa, 0), sq=5.0, step=0.02)
        A.add(V, Q, T)
    disc = loft([(c[0], c[1], 0.012), (c[0], c[1], 0.034)], [rb * 1.02, rb * 1.0], [rb * 1.02, rb * 1.0], sides=32, step=0.02)
    A.add(*disc)
    make(col, PRE + "BucketStaves", A, mats.dark_oak("oak"), recalc=True, uv_axis=(0, 0, 1))
    for k, z in enumerate((0.05, 0.16, 0.27)):
        r = rb + (rt - rb) * (z / h) + 0.009
        pts = [(c[0] + r * math.cos(t), c[1] + r * math.sin(t), z + 0.008) for t in np.linspace(0, 2 * math.pi + 0.35, 40)]
        metal.bar(col, f"{PRE}BucketHoop{k}", pts, (0.014, 0.0045), smooth=2)
    pts = [(c[0] + 0.17 * math.cos(t), c[1] + 0.17 * math.sin(t) * 0.0 + 0.17 * 0.0, 0.0) for t in (0,)]
    arc = [(c[0] - 0.168 * math.cos(t), c[1] + 0.0, 0.31 + 0.19 * math.sin(t)) for t in np.linspace(0.0, math.pi, 14)]
    metal.bar(col, PRE + "BucketBail", arc, (0.0045, 0.0045), round_=True, sides=8, smooth=2)
    liq = loft([(c[0], c[1], 0.19), (c[0], c[1], 0.1905)], [0.14, 0.14], [0.14, 0.14], sides=32, step=0.02)
    lm = mats.plain(MP + "bucket_liquid", (0.03, 0.012, 0.01), 0.08)
    make(col, PRE + "BucketLiquid", liq, lm, recalc=True)


# ----------------------------------------------------------------------------------------------------------- charts
_SC = [3.0]


def _line(img, x0, y0, x1, y1, w=1.3, ink=0.0, soft=0.9):
    k = _SC[0]
    x0, y0, x1, y1, w = x0 * k, y0 * k, x1 * k, y1 * k, w * k * 0.75
    H, W = img.shape[:2]
    xa, xb = int(max(min(x0, x1) - w - 2, 0)), int(min(max(x0, x1) + w + 2, W - 1))
    ya, yb = int(max(min(y0, y1) - w - 2, 0)), int(min(max(y0, y1) + w + 2, H - 1))
    if xb <= xa or yb <= ya:
        return
    X, Y = np.meshgrid(np.arange(xa, xb + 1), np.arange(ya, yb + 1))
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy + 1e-9
    t = np.clip(((X - x0) * dx + (Y - y0) * dy) / L2, 0, 1)
    dd = np.hypot(X - (x0 + t * dx), Y - (y0 + t * dy))
    a = np.clip((w - dd) / (soft * k) + 0.5, 0, 1)
    img[ya:yb + 1, xa:xb + 1] = img[ya:yb + 1, xa:xb + 1] * (1 - a[..., None] * (1 - ink))


def _poly(img, pts, closed=False, w=1.3):
    for a, b in zip(pts[:-1], pts[1:]):
        _line(img, a[0], a[1], b[0], b[1], w)
    if closed:
        _line(img, pts[-1][0], pts[-1][1], pts[0][0], pts[0][1], w)


def _ell(img, cx, cy, rx, ry, w=1.3, a0=0.0, a1=2 * math.pi, n=48):
    _poly(img, [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in np.linspace(a0, a1, n)], False, w)


def _hatch(img, cx, cy, rx, ry, rng, n=30, w=0.8, ang=0.8):
    for _ in range(n):
        a, b = rng.uniform(-1, 1), rng.uniform(-1, 1)
        if a * a + b * b < 1:
            _line(img, cx + a * rx, cy + b * ry, cx + a * rx + 7 * math.cos(ang), cy + b * ry + 7 * math.sin(ang), w)


def _g_P(x, y):
    return np.minimum.reduce([_stem(x, y, 0.17), _sd_ring(x, y, 0.46, 0.72, 0.33, 0.28, 0.05, 0.125, -90, 90), _sd_box(x, y, 0.17, 0.46, 0.95, 1.0), _sd_box(x, y, 0.17, 0.46, 0.43, 0.48),
                              _serif(x, y, 0.17, False, _WS, 0.13), _serif(x, y, 0.17, True, _WS, 0.13)])


def _g_G(x, y):
    return np.minimum.reduce([_g_C(x, y), _sd_box(x, y, 0.78, 0.90, 0.06, 0.44), _sd_box(x, y, 0.68, 0.98, 0.41, 0.45)])


def _g_Y(x, y):
    d = np.minimum.reduce([_clipy(_sd_seg(x, y, (0.08, 1.0), (0.45, 0.45), 0.062, 0.055), y), _clipy(_sd_seg(x, y, (0.84, 1.0), (0.47, 0.45), 0.026, 0.03), y), _sd_box(x, y, 0.395, 0.525, 0.0, 0.48)])
    return np.minimum.reduce([d, _serif(x, y, 0.46), _serif(x, y, 0.08, True, 0.14, 0.12), _serif(x, y, 0.84, True, 0.06, 0.12)])


_GLC = {**_GL, "P": (0.80, _g_P), "G": (0.98, _g_G), "Y": (0.92, _g_Y)}        # the chart lettering needs three more capitals


def _label(img, x, y, s, scale=1.4):
    """Engraved Roman capitals, (x, y) the top left corner, 7 * scale high."""
    k = _SC[0]
    hc = 7 * scale * k
    ox, oy = x * k, y * k
    for ch in s:
        wd, fn = _GLC.get(ch.upper(), _GLC[" "])
        if fn is not None:
            j0, j1 = max(int(ox - 0.1 * hc), 0), min(int(ox + (wd + 0.1) * hc) + 1, img.shape[1])
            i0, i1 = max(int(oy - 0.1 * hc), 0), min(int(oy + 1.1 * hc) + 1, img.shape[0])
            if j1 > j0 and i1 > i0:
                jj, ii = np.meshgrid(np.arange(j0, j1) + 0.5, np.arange(i0, i1) + 0.5)
                a = np.clip(0.5 - (fn((jj - ox) / hc, 1 - (ii - oy) / hc) - 0.012) * hc / 1.2, 0, 1)
                img[i0:i1, j0:j1] *= (1 - 0.92 * a)[..., None].astype(np.float32)
        ox += (wd + 0.14) * hc


def _up(a, H, W):
    h, w = a.shape
    yi, xi = np.linspace(0, h - 1, H), np.linspace(0, w - 1, W)
    r = np.stack([np.interp(xi, np.arange(w), a[i]) for i in range(h)])
    return np.stack([np.interp(yi, np.arange(h), r[:, j]) for j in range(W)], 1)


def _chart_dir():
    """Where the engraving plates live: tex/charts (the master copies), or tex/tombs (what the box test uploads)."""
    import pathlib
    here = pathlib.Path(__file__).resolve().parent / "tex"
    for sub in ("charts", "tombs"):
        if (here / sub / "osteologia.json").exists():
            return here / sub
    return here / "charts"


def _png_alpha(path):
    """The ink of an engraving plate (the alpha of its PNG) as float32 (h, w), top row first."""
    try:
        im = bpy.data.images.load(str(path), check_existing=False)
        w, h = im.size
        px = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(px)
        bpy.data.images.remove(im)
        return px.reshape(h, w, 4)[::-1, :, 3].copy()
    except Exception:
        import cv2
        return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[..., 3].astype(np.float32) / 255


def _area_matrix(nt, ns):
    e = np.linspace(0, ns, nt + 1)
    j = np.arange(ns)
    ov = np.clip(np.minimum(e[1:, None], j + 1) - np.maximum(e[:-1, None], j), 0, None)
    return (ov / ov.sum(1, keepdims=True)).astype(np.float32)


def _resample(a, ht, wt):
    """Box-filtered resize (every source pixel counts by the area it covers): the hatching keeps its lines instead of aliasing."""
    return _area_matrix(ht, a.shape[0]) @ a @ _area_matrix(wt, a.shape[1]).T


def _tw(s, scale):
    """Width in sheet units of a line of the chart lettering."""
    hc = 7 * scale
    return (sum(_GLC.get(c.upper(), _GLC[" "])[0] + 0.14 for c in s) - 0.14) * hc


def _seg_box(x0, y0, x1, y1, b):
    """Does the segment (x0, y0)-(x1, y1) cross the box b = (xa, ya, xb, yb)?"""
    t0, t1 = 0.0, 1.0
    for p, q, lo, hi in ((x1 - x0, x0, b[0], b[2]), (y1 - y0, y0, b[1], b[3])):
        if abs(p) < 1e-9:
            if q < lo or q > hi:
                return False
        else:
            ta, tb = (lo - q) / p, (hi - q) / p
            t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
    return t0 <= t1


def _seg_seg(a, b):
    def o(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    p1, p2, p3, p4 = a[:2], a[2:], b[:2], b[2:]
    return o(p1, p2, p3) * o(p1, p2, p4) < 0 and o(p3, p4, p1) * o(p3, p4, p2) < 0


def _chart_art(layer, kind, W, Hh):
    """Lays the engraved plates (tex/charts) onto the sheet and sets down the lettering with its leaders: every leader ends on the bone its word names
    (the end points were found in the plates' own id pass), every word once, no word over a line or a leader.  Returns the ink coverage of the plates."""
    plan = {"skel": [("osteologia", 256, 84, 578)], "musc": [("osteologia_ii", 256, 84, 578)],
            "head": [("thorax", 256, 92, 560)]}[kind]
    scale = 1.3
    k = W / 512.0
    d = _chart_dir()
    cov = np.zeros((Hh, W), np.float32)
    anc = {}
    for nm, cx, top, hh in plan:
        info = json.load(open(d / f"{nm}.json"))
        u = hh / info["h"]
        wu = info["w"] * u
        th, tw = int(round(hh * k)), int(round(wu * k))
        r = _resample(_png_alpha(d / f"{nm}.png"), th, tw)
        px0, py0 = int(round((cx - wu / 2) * k)), int(round(top * k))
        y1, x1 = min(py0 + th, Hh), min(px0 + tw, W)
        cov[py0:y1, px0:x1] = np.maximum(cov[py0:y1, px0:x1], r[:y1 - py0, :x1 - px0])
        for lab, v in info.get("anchors", {}).items():
            anc[lab] = (cx - wu / 2 + v["xy"][0] * u, top + v["xy"][1] * u, v["side"])
    # summed-area table of where the plates have ink, to find clear places for words
    sat = np.pad(np.cumsum(np.cumsum((cov > 0.06).astype(np.int32), 0), 1), ((1, 0), (1, 0)))

    def ink_in(b):
        x0, y0, x1, y1 = [int(round(v * k)) for v in b]
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, Hh)
        return sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0] if (x1 > x0 and y1 > y0) else 0
    hgt = 7 * scale
    boxes, segs, put = [], [], {}
    for lab in sorted(anc, key=lambda s_: anc[s_][1]):
        ax, ay, side = anc[lab]
        w = _tw(lab, scale)
        x0 = 30.0 if side == "L" else 478.0 - w
        ok = None
        for dy in sorted(range(-90, 91, 3), key=abs):
            cy = min(max(ay + dy, 92 + hgt / 2), 660 - hgt / 2)
            bx = (x0 - 3, cy - hgt / 2 - 3, x0 + w + 3, cy + hgt / 2 + 3)
            xs = x0 + w + 5 if side == "L" else x0 - 5
            seg = (xs, cy, ax, ay)
            if ink_in(bx) or any(not (bx[2] < b[0] or bx[0] > b[2] or bx[3] < b[1] or bx[1] > b[3]) for b in boxes):
                continue
            if any(_seg_box(*seg, b) for b in boxes) or _seg_box(*seg, (bx[0], bx[1], bx[2] - 0.3, bx[3])) or any(_seg_seg(seg, t) for t in segs):
                continue
            if any(_seg_box(*t, bx) for t in segs):
                continue
            ok = (bx, seg, x0, cy)
            break
        if ok is None:
            print(f"PART STATS chart label {lab}: no clear place found")
            continue
        bx, seg, x0, cy = ok
        boxes.append(bx)
        segs.append(seg)
        put[lab] = (x0, cy)
    for lab, (x0, cy) in put.items():
        _label(layer, x0, cy - hgt / 2, lab, scale)
    for sg in segs:
        _line(layer, sg[0], sg[1], sg[2], sg[3], 0.5)
        _line(layer, sg[2], sg[3], sg[2] + 0.05, sg[3] + 0.02, 1.7)
    return cov


def chart_image(kind, seed, edge_d, W=2048, Hh=2868):
    rng = random.Random(seed)
    sc0 = _SC[0]
    _SC[0] = W / 512.0
    layer = np.ones((Hh, W, 1), np.float32)
    names = {"skel": "OSTEOLOGIA", "musc": "OSTEOLOGIA TAB II", "head": "THORAX ET VERTEBRAE"}
    _label(layer, 60 if kind != "head" else 40, 24, names[kind], 3.2 if kind == "skel" else 2.6)
    _poly(layer, [(30, 70), (482, 70)], w=1.8)
    _poly(layer, [(30, 676), (482, 676)], w=1.4)
    _poly(layer, [(22, 16), (490, 16), (490, 700), (22, 700)], True, 1.0)
    eng = _chart_art(layer, kind, W, Hh)                                       # the copperplates and their lettering
    _SC[0] = sc0

    # paper: grey-buff rag, browned at the edge, water stained with hard tide lines, foxed; the ink faded to brown and washed thin where it was wet
    k = 3
    gy, gx = np.mgrid[0:Hh // k + 1, 0:W // k + 1].astype(float)
    U, V = (gx * k / W - 0.5) * 1.0, (1 - gy * k / Hh) * 1.4                   # metres on the sheet
    P = np.stack([U.ravel(), V.ravel(), np.full(U.size, seed * 0.7)], 1)

    def nz(f, sd, oc):
        return fbm(P, f, seed + sd, oc).reshape(U.shape)
    d = edge_d(U, V)
    lo_, mid, hi = nz(2.6, 0, 4), nz(14.0, 5, 4), nz(120.0, 9, 2)
    tone = 0.80 + 0.30 * (lo_ - 0.5) + 0.22 * (mid - 0.5) + 0.10 * (hi - 0.5)
    tone = tone * (0.50 + 0.50 * ss(d / 0.075)) * (1 - 0.30 * np.exp(-np.clip(d, 0, 1) / 0.006))
    warm = np.clip(0.55 * (1 - ss(d / 0.10)) + 0.9 * (mid - 0.5), 0, 1)
    wet = np.zeros(U.shape)
    tide = np.zeros(U.shape)
    for q in range(4):                                                         # damp that crept in from the foot and the sides and dried to a line
        a0, off = (-math.pi / 2, rng.uniform(-0.62, -0.36)) if q == 0 else (rng.uniform(-math.pi, 0.4), rng.uniform(-0.52, -0.30))
        f = U * math.cos(a0) + (V - 0.7) * math.sin(a0) + off + 0.34 * (nz(3.2, 20 + q, 4) - 0.5) + 0.05 * (nz(22.0, 30 + q, 2) - 0.5)
        wet = np.maximum(wet, ss(f / 0.012) * (0.45 + 0.55 * np.exp(-np.clip(f, 0, 1) / 0.10)))
        tide = np.maximum(tide, np.exp(-((f - 0.004) / 0.0042) ** 2) * (0.35 + 0.65 * ss((nz(9.0, 40 + q, 2) - 0.35) * 4)) + 0.45 * np.exp(-((f - 0.022) / 0.006) ** 2) * (nz(6.0, 44 + q, 2) > 0.5))
    fox = np.zeros(U.shape)
    for _ in range(330):                                                       # foxing: rusty specks in colonies
        cu, cv = rng.gauss(0.22 if _ % 3 else -0.25, 0.17), rng.gauss(0.95 if _ % 3 else 0.4, 0.28)
        r = 0.0011 + 0.0048 * rng.random() ** 3
        ci, cj, w_ = int((1 - cv / 1.4) * Hh / k), int((cu + 0.5) * W / k), int(r * 3.2 * W / k) + 2
        if not (w_ < ci < U.shape[0] - w_ and w_ < cj < U.shape[1] - w_):
            continue
        sl = (slice(ci - w_, ci + w_ + 1), slice(cj - w_, cj + w_ + 1))
        dd = np.hypot(U[sl] - cu, V[sl] - cv) * (1 + 0.9 * (hi[sl] - 0.5))
        fox[sl] = np.maximum(fox[sl], (0.35 + 0.6 * rng.random()) * np.exp(-(dd / r) ** 2) + 0.16 * np.exp(-(dd / (2.2 * r)) ** 2))
    base = np.array([0.60, 0.52, 0.385]) * tone[..., None]

    def toward(a, c, f):
        return a * (1 - f[..., None]) + np.asarray(c) * f[..., None]
    base = toward(base, (0.235, 0.155, 0.078), 0.62 * warm)
    base = base * (1 - wet[..., None] * np.array([0.16, 0.21, 0.30]))
    base0 = base.copy()
    base = toward(base, (0.135, 0.082, 0.038), np.clip(0.62 * tide, 0, 1))
    base = toward(base, (0.175, 0.082, 0.030), np.clip(fox, 0, 0.9))
    mould = ss((nz(5.0, 60, 4) - 0.60) * 9) * ss((hi - 0.36) * 2.6) * ss((0.5 - V) * 3)
    base = toward(base, (0.060, 0.062, 0.048), 0.34 * mould)
    crease = np.zeros(U.shape)
    for q in (-0.005, 0.47, 0.93):                                             # it was kept folded: two worn creases across and one down
        c_ = (V - q if q > 0 else U - q) + 0.003 * (mid - 0.5)
        crease = np.maximum(crease, np.exp(-(c_ / 0.0045) ** 2))
        base = base * (1 - 0.16 * np.exp(-((c_ - 0.0022) / 0.0020) ** 2) + 0.12 * np.exp(-((c_ + 0.0018) / 0.0016) ** 2))[..., None]
    rim = np.exp(-(np.clip(d, 0, 1) / 0.0016) ** 2) * (nz(30.0, 70, 2) > 0.47)  # pale fibres where it tore last
    base = toward(base, (0.50, 0.45, 0.35), 0.6 * rim)
    if seed % 100 == 2:                                                        # the sheet by the torch: scorched towards the flame
        sc = np.clip(1 - (d / 0.050), 0, 1) * ss((U - 0.10) / 0.12) * ss((V - 0.35) / 0.2)
        base = base * (1 - 0.88 * ss(sc * 1.10))[..., None]
    fade = np.clip(0.80 + 0.5 * (mid - 0.5) - 0.38 * wet + 0.15 * (hi - 0.5), 0.2, 1)
    stain = np.clip(base / np.maximum(base0, 1e-3), 0.05, 1.8)               # what the damp, the foxing, the folds, the torn rim and the burn did to the sheet: it lies over the print too
    rub = (1 - 0.55 * ss((nz(3.3, 80, 3) - 0.60) * 5) - 0.5 * crease * ss((mid - 0.30) * 4) - 0.45 * (1 - ss(d / 0.05)) - 0.25 * ss((nz(9.0, 82, 2) - 0.62) * 5))
    rub_u = np.clip(_up(np.clip(rub, 0.12, 1), Hh, W), 0.12, 1)             # rubbed and worn places: along the creases, the margins, in patches
    pits = np.random.default_rng(seed).random((Hh, W), dtype=np.float32)    # the tooth of the paper breaks the finest lines
    ce = np.clip(eng * 1.3, 0, 1) * rub_u.astype(np.float32) * (1 - 0.30 * (pits < 0.045) - 0.12 * (pits > 0.93))
    cov = 1 - (1 - (1 - layer[..., 0])) * (1 - ce)
    f_ = cov * _up(fade, Hh, W)
    ink = np.array([0.050, 0.030, 0.017])
    b0 = np.stack([_up(base0[..., c], Hh, W) for c in range(3)], -1)
    st = np.stack([_up(stain[..., c], Hh, W) for c in range(3)], -1)
    return np.clip((b0 * (1 - f_[..., None]) + ink * f_[..., None]) * st, 0, 1).astype(np.float32)


def _wall_relief(X, Z, y_face, y_default):
    """How far the dissecting room's north wall stands out of its nominal face (towards the room) at each (x, z): the real stones, ray cast."""
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    x0, x1 = float(X.min()) - 0.05, float(X.max()) + 0.05
    trees = []
    for o in bpy.data.objects:
        if o.type != "MESH" or "Dissect_WallN" not in o.name:
            continue
        xs = [(o.matrix_world @ __import__("mathutils").Vector(c)).x for c in o.bound_box]
        if min(xs) < x1 and max(xs) > x0:
            trees.append(BVHTree.FromObject(o, dg))
    h = np.full(X.size, y_face - y_default)
    for i, (x, z) in enumerate(zip(X.ravel(), Z.ravel())):
        ys = [t.ray_cast((float(x), y_face - 0.5, float(z)), (0.0, 1.0, 0.0), 1.0)[0] for t in trees]
        ys = [p.y for p in ys if p is not None]
        if ys:
            h[i] = y_face - min(ys)
    return h.reshape(X.shape)


def _cling(h, step, pins, lift, sag=9.0, iters=1600):
    """A limp damp sheet pressed on a relief h: it lies on the high stones and hangs softly across the joints and hollows (never behind the stone).
    sag: how strongly it is drawn into the hollows (curvature, 1/m). pins: (i, j) grid points nailed home. lift: cockles that stand off the wall."""
    ob = h + 0.0007
    s = np.full(h.shape, float(ob.max()))
    k = sag * step * step / 4
    P = None
    for it in range(iters):
        e = np.pad(s, 1, mode="edge")
        s = 0.25 * (e[:-2, 1:-1] + e[2:, 1:-1] + e[1:-1, :-2] + e[1:-1, 2:]) - k
        s = np.maximum(s, ob + lift)
        if it > iters // 2:
            if P is None:
                P = [(i, j, max(float(ob[i, j]), float(s[i, j]) - 0.007)) for i, j in pins]
            for i, j, z in P:
                s[i, j] = z
    return s


def charts(col, spec):
    """Three anatomical sheets nailed to the wall: each lies on the real stones (ray cast), bridges the joints, and has torn, stained edges; only the
    corners that have lost their nail curl away."""
    xs = spec.CHARTS
    kinds = ("skel", "musc", "head")
    W, Hs, Z0, YF = 1.0, 1.4, 1.1, spec.HALF
    st = 0.005
    # per sheet: loose corners (side, top?, how far in, curl radius), corners torn right off (side, top?, size), slits from the edge (edge, where, length, way)
    LOOSE = (((1, 0, 0.17, 0.060), (-1, 0, 0.10, 0.075)), ((-1, 0, 0.19, 0.055),), ((1, 0, 0.13, 0.070), (-1, 1, 0.12, 0.060)))
    OFF = (((1, 1, 0.085),), ((1, 1, 0.12), (1, 0, 0.07)), ((1, 1, 0.19),))
    SLIT = ((("r", 0.46, 0.13, 0.3), ("b", -0.12, 0.10, 0.2)), (("b", 0.10, 0.16, -0.25), ("l", 0.95, 0.09, -0.2)), (("l", 0.40, 0.12, 0.35), ("b", 0.16, 0.08, 0.1)))
    for i, (xc, kind) in enumerate(zip(xs, kinds)):
        rng = random.Random(100 + i)
        us, vs = np.linspace(-W / 2, W / 2, int(W / st) + 1), np.linspace(0, Hs, int(Hs / st) + 1)
        UU, VV = np.meshgrid(us, vs, indexing="ij")
        P = np.stack([UU.ravel() + 3.0 * i, VV.ravel(), np.zeros(UU.size)], 1)

        def nz(f, sd, oc=2, P=P, shape=UU.shape):
            return fbm(P, f, 30 + i * 7 + sd, oc).reshape(shape)

        # ---- the torn outline: metres inside the paper
        def outline(U, V, n1, n2, n3):
            d = np.minimum(np.minimum(W / 2 - np.abs(U), V), Hs - V) - 0.004 - 0.030 * np.clip(n1 - 0.40, 0, 1) - 0.010 * np.clip(n2 - 0.38, 0, 1) - 0.0028 * n3
            for (sx, top, r) in OFF[i]:
                q = (sx * U - W / 2) + ((V - Hs) if top else -V) + r
                d = np.minimum(d, -q / 1.4142 + 0.055 * (n1 - 0.5) + 0.020 * (n2 - 0.5) + 0.004 * (n3 - 0.5))
            for (ed, at, ln, sl) in SLIT[i]:
                if ed == "b":
                    along, across = V, U - at - sl * V
                else:
                    along = (U + W / 2) if ed == "l" else (W / 2 - U)
                    across = V - at - sl * along
                wd = 0.0065 * np.clip(1 - along / ln, -1, 1)
                d = np.minimum(d, np.hypot(across + 0.012 * (n2 - 0.5), np.clip(along - ln, 0, None)) - wd)      # a tear ends where it ends
            if i == 2:                                                        # the torch beside this sheet has burnt its edge back
                tu, tv = 23.8 - xc, 1.98 - Z0
                d = np.minimum(d, np.hypot((U - tu) / 1.0, (V - tv) / 2.1) - 0.17 - 0.10 * (n1 - 0.5) - 0.03 * (n2 - 0.5))
            return d

        def edge_d(U, V):
            q = np.stack([U.ravel() + 3.0 * i, V.ravel(), np.zeros(U.size)], 1)
            return outline(U, V, *(nz(f, sd, oc, q, U.shape) for f, sd, oc in ((7.0, 0, 3), (34.0, 1, 2), (95.0, 2, 2))))
        d = edge_d(UU, VV)
        one = np.zeros(d.shape, bool)                                         # one sheet: scraps the tears cut right off are gone
        one[d.shape[0] // 2, d.shape[1] // 2] = True
        for _ in range(900):
            g = one.copy()
            g[1:] |= one[:-1]
            g[:-1] |= one[1:]
            g[:, 1:] |= one[:, :-1]
            g[:, :-1] |= one[:, 1:]
            g &= d > 0
            if (g == one).all():
                break
            one = g
        near = one.copy()
        near[1:] |= one[:-1]
        near[:-1] |= one[1:]
        near[:, 1:] |= near[:, :-1].copy()
        near[:, :-1] |= near[:, 1:].copy()
        d = np.where(near, d, -np.abs(d) - 1e-4)

        # ---- lying on the wall
        uf, vf = np.linspace(us[0], us[-1], 2 * len(us) - 1), np.linspace(vs[0], vs[-1], 2 * len(vs) - 1)
        hf = _wall_relief(xc + uf[:, None] + 0 * vf[None, :], Z0 + vf[None, :] + 0 * uf[:, None], YF, YF)
        h = hf[::2, ::2]
        pk = np.pad(hf, 2, mode="edge")                                       # the highest stone within a grid step, so no crest pricks through between the points
        peak = np.max([pk[2 + a:pk.shape[0] - 2 + a, 2 + b:pk.shape[1] - 2 + b] for a in range(-2, 3) for b in range(-2, 3)], axis=0)[::2, ::2]
        hb = h.copy()
        for _ in range(3):
            e = np.pad(hb, 1, mode="edge")
            hb = (e[:-2, 1:-1] + e[2:, 1:-1] + e[1:-1, :-2] + e[1:-1, 2:] + e[1:-1, 1:-1]) / 5
        loose = {(sx, top) for sx, top, _, _ in LOOSE[i]}
        pins = []
        for (pu, pv, key) in ((-0.43, Hs - 0.06, (-1, 1)), (0.43, Hs - 0.06, (1, 1)), (0.0, Hs - 0.05, None), (-0.43, 0.07, (-1, 0)), (0.43, 0.07, (1, 0)), (-0.45, 0.72, None), (0.45, 0.66, None)):
            if key in loose:
                continue
            m = (np.hypot(UU - pu, VV - pv) < 0.31) & (d > 0.016) & (d < 0.13)  # the nearest place along the edge with a mortar joint behind it
            if not m.any():
                continue
            cost = np.where(m, hb * 200 + np.hypot(UU - pu, VV - pv) * 1.5, 1e9)
            a, b = np.unravel_index(int(np.argmin(cost)), cost.shape)
            pins.append((int(a), int(b)))
        cock = 0.0035 * np.clip(nz(5.0, 3, 2) - 0.52, 0, 1) * 2 + 0.0012 * np.clip(np.sin(UU * 23 + 4 * nz(3.0, 4) + i), 0, 1) * np.exp(-np.clip(d, 0, 1) / 0.12)
        for (a, b) in pins:
            cock = cock * (1 - np.exp(-np.hypot(UU - UU[a, b], VV - VV[a, b]) ** 2 / 0.05 ** 2))
        s = _cling(peak, st, pins, cock)
        gap = (s - h)[d > 0]
        print(f"PART STATS chart {i}: paper to stone: median {np.median(gap) * 1000:.1f} mm, 90% under {np.percentile(gap, 90) * 1000:.1f} mm, most (over a joint) {gap.max() * 1000:.1f} mm, "
              f"touching (under 1 mm) {100 * (gap < 0.001).mean():.0f}% of the sheet; {len(pins)} nails, stone behind them {', '.join(f'{-(h[a, b] - np.median(h)) * 1000:.0f}' for a, b in pins)} mm deep")
        # ---- curls, rolled about a line across each loose corner
        U2, V2 = UU.copy(), VV.copy()
        for (sx, top, r, R) in LOOSE[i]:
            c = np.array([sx * W / 2, Hs if top else 0.0])
            n = unit(np.array([sx * 1.0, (1.0 if top else -1.0) * rng.uniform(0.7, 1.2)]))
            t = (UU - c[0]) * n[0] + (VV - c[1]) * n[1] + r
            tt = np.clip(t, 0, None)
            rr = R * (1 + 0.35 * np.exp(-tt / 0.05))
            ph_ = np.minimum(tt / rr, 2.3)
            s = s + rr * (1 - np.cos(ph_)) + 0.004 * ss(tt / 0.05) * (nz(9.0, 6) - 0.4)
            U2 += n[0] * (rr * np.sin(ph_) - tt)
            V2 += n[1] * (rr * np.sin(ph_) - tt)
        for (ed, at, ln, sl) in SLIT[i]:                                      # one lip of each tear stands a little proud
            along = VV if ed == "b" else ((UU + W / 2) if ed == "l" else (W / 2 - UU))
            across = (UU if ed == "b" else VV) - at - sl * along
            s = s + 0.016 * ss(1 - along / ln) ** 1.5 * np.exp(-np.clip(across, 0, None) / 0.035) * (across > 0)

        X = np.stack([xc + U2, YF - s, Z0 + V2], -1).reshape(-1, 3)
        idx = np.arange(UU.size).reshape(UU.shape)
        Q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        F = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])                 # faces the room
        dd = d.ravel()
        Vm, Fm = _clipd(X, F, dd)
        Vf, Ff = _clipd(np.stack([UU.ravel(), VV.ravel(), np.zeros(UU.size)], 1), F, dd)      # the same cut on the flat sheet, for its uv
        arr = chart_image(kind, 100 + i, edge_d)
        Hh_, W_ = arr.shape[:2]
        img = bpy.data.images.new(f"CELLAR2_Tombs_chart{i}", W_, Hh_)
        img.pixels.foreach_set(np.concatenate([arr[::-1], np.ones((Hh_, W_, 1), np.float32)], -1).astype(np.float32).ravel())
        img.pack()
        ob = make(col, f"{PRE}Chart{i}", (Vm, np.zeros((0, 4), np.int64), Fm), mat_paper(img), recalc=False, solid=0.0005)
        ix = np.zeros(len(ob.data.loops), np.int32)
        ob.data.loops.foreach_get("vertex_index", ix)
        ob.data.uv_layers.new(name="UVMap").data.foreach_set("uv", np.stack([Vf[ix, 0] / W + 0.5, Vf[ix, 1] / Hs], 1).astype(np.float32).ravel())
        nails = []
        for k, (a, b) in enumerate(pins):
            _nail(nails, (xc + UU[a, b], YF - s[a, b] - 0.0008, Z0 + VV[a, b]), (rng.uniform(-0.15, 0.15), -1.0, rng.uniform(0.0, 0.25)), 500 + i * 10 + k, up=rng.uniform(0.0022, 0.006), r=0.0058)
            nails.append(loft([(xc + UU[a, b], YF - s[a, b], Z0 + VV[a, b]), (xc + UU[a, b], YF - s[a, b] + 0.03, Z0 + VV[a, b] - 0.002)], 0.0021, 0.002, sides=7, step=0.01))
        A = Acc()
        for v, q_, t_ in nails:
            A.add(v, q_, t_)
        make(col, f"{PRE}ChartPins{i}", A, mat_coffin_iron(), recalc=True)


# ----------------------------------------------------------------------------------------------------------- build
def build(col, spec):
    zl = FL + 0.93
    tombs = spec.TOMBS
    chest(col, tombs[1][0], tombs[1][1], 3, "arcade")
    chest(col, tombs[2][0], tombs[2][1], 4, "quatrefoil")
    # The figures made in code read as mannequins, so a sculpted model is used when there is one; otherwise the lid stays plain.
    # (effigy_knight / effigy_lady are kept above for reference and are not called.)
    import kit
    for i, f in ((1, "effigy_knight.glb"), (2, "effigy_lady.glb")):
        if (kit.PROPS / f).exists():
            kit.prop(f, PRE + "Effigy_" + f[7:-4], (tombs[i][0], tombs[i][1], zl - 0.012), 0.0, 2.0, col)
    # ledges
    lead_coffin(col, "LeadCoffinA", 37.75, 39.55, 3.17, 61, 0.255, 0.165, handles=3, plaque=[("FRANKENSTEIN", 1.0), ("1742", 1.0)])
    oak_coffin(col, 40.27, 42.22, 3.205, 71)
    lead_coffin(col, "LeadCoffinC", 37.8, 39.4, -3.3, 62, 0.19, 0.14, handles=2, plaque=None, dent=0.009)
    pile_bones(col, "BonesC", (37.7, 39.6, -3.05, -2.75), 81, n_long=2, ribs=2)
    pile_bones(col, "BonesD", (41.3, 42.25, -3.4, -2.75), 82, n_long=3, with_skull=False, ribs=3)
    leaning_slab(col, 91)
    ra = Acc()
    rag(ra, (41.84, -2.86, LTOP + 0.001), (0.46, 0.34), 5, ang=0.3)
    rag(ra, (38.0, 2.85, LTOP + 0.001), (0.42, 0.32), 6, ang=1.0)
    rag(ra, (41.9, 2.98, LTOP + 0.005), (0.36, 0.28), 7, ang=-0.5)
    rag(ra, (38.58, -2.84, LTOP + 0.001), (0.38, 0.28), 8, ang=0.15)
    make(col, PRE + "Rags", ra, mat_rag(), recalc=False, solid=0.0007)
    webs(col)
    slab(col)
    charts(col, spec)
