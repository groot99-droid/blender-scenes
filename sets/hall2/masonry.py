"""hall2 masonry: the four walls of the great hall as individual stones, gables, piers, string course, great door.

Everything is generated with numpy as clean quad grids:
  * every wall stone is its own little grid (rounded arrises, chipped edges, own face plane and tilt), cut to the
    window relieving arches, the door surround and the gable slope, joined per bay into one mesh;
  * moulded work (string course, pier drums, plinths, capitals, door surround) is swept profile, one closed piece per stone;
  * a plain closed core (mortar colour) sits 24 mm behind the stone faces, 1 m thick, with the rough openings cut through.
Vertex colour "h2m" carries: R per-stone tone, G soot, B damp, A cavity (arris / chip dirt).
"""
import math
import random

import bpy
import numpy as np

SEED = 1818
JOINT = 0.009          # nominal mortar joint
MORTAR = 0.016         # mortar face sits this far behind the nominal stone face
SIDE = 0.06            # how far a stone's sides run back into the wall
CELL = 0.05            # face grid of a stone
RAISE = 0.30           # gables run this far above the roof line so the roof can bed on them
RING_W = 0.31          # radial depth of the relieving arch over each window
PIER_W, PIER_P, PIER_C = 0.56, 0.15, 0.045     # pier width, projection, chamfer
STR_Z0, STR_Z1 = 2.03, 2.15                    # string course
STR_OUT = 0.073
PIER_TOP = 4.14           # abacus top: the roof corbel sits on it
DOOR_SPRING, DOOR_APEX, DOOR_RING, DOOR_SET = 1.80, 3.22, 0.30, 0.295   # door arch springing, surround width, leaf face behind wall face
Z = np.array((0.0, 0.0, 1.0))

TEST_VIEWS = [
    ((7.5, -4.2, 1.7), (-9.0, 6.5, 4.6), 16),          # wide: north wall, piers, west gable
    ((-6.0, 1.4, 2.5), (-7.4, 7.0, 4.5), 24),          # medium: window bay, relieving arch, two piers
    ((-5.55, 6.22, 3.0), (-5.0, 7.0, 3.12), 28),       # close-up: 0.75 m from the north wall beside a pier
    ((-9.4, 0.9, 1.65), (-14.0, -0.1, 1.9), 22),       # the great door and its surround
    ((-5.35, 5.95, 3.82), (-4.67, 6.9, 3.9), 35),      # pier capital, close
    ((-12.55, 0.8, 1.3), (-13.75, 0.28, 1.15), 28),    # door ironwork, close
    ((-6.6, -3.0, 1.7), (-7.6, -7.0, 2.6), 18),        # south wall behind the stair: bracket at x = -9.33, string course return at x = -5.5
]

# ------------------------------------------------------------------ noise
_T = np.random.RandomState(4391).rand(64, 64, 64)


def vnoise(x, y, z):
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    xi, yi, zi = np.floor(x), np.floor(y), np.floor(z)
    fx, fy, fz = x - xi, y - yi, z - zi
    fx, fy, fz = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy), fz * fz * (3 - 2 * fz)
    x0, y0, z0 = xi.astype(np.int64) & 63, yi.astype(np.int64) & 63, zi.astype(np.int64) & 63
    x1, y1, z1 = (x0 + 1) & 63, (y0 + 1) & 63, (z0 + 1) & 63
    a = _T[x0, y0, z0] * (1 - fx) + _T[x1, y0, z0] * fx
    b = _T[x0, y1, z0] * (1 - fx) + _T[x1, y1, z0] * fx
    c = _T[x0, y0, z1] * (1 - fx) + _T[x1, y0, z1] * fx
    d = _T[x0, y1, z1] * (1 - fx) + _T[x1, y1, z1] * fx
    return (a * (1 - fy) + b * fy) * (1 - fz) + (c * (1 - fy) + d * fy) * fz


def fbm(x, y, z, octaves=3):
    tot, amp, norm, f = 0.0, 1.0, 0.0, 1.0
    for o in range(octaves):
        tot = tot + amp * vnoise(x * f + 17.3 * o, y * f + 5.1 * o, z * f + 9.7 * o)
        norm += amp
        amp *= 0.5
        f *= 2.03
    return tot / norm


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ mesh collector
class MB:
    def __init__(self):
        self.v, self.c, self.q, self.ng, self.n = [], [], [], [], 0

    @staticmethod
    def _col(shape, col, cav):
        C = np.empty(shape + (4,), np.float32)
        C[..., 0], C[..., 1], C[..., 2] = col
        C[..., 3] = cav
        return C

    def grid(self, V, col=(0.5, 1.0, 1.0), cav=0.0, flip=None, ref=None, wrap_i=False, wrap_j=False):
        n, m = V.shape[:2]
        if flip is None:
            a, b, d, c = V[:-1, :-1], V[1:, :-1], V[:-1, 1:], V[1:, 1:]
            r = np.asarray(ref, float)
            if r.ndim == 2:
                r = r[:-1, None, :]
            flip = float(np.sum(np.cross(b - a, d - a) * ((a + c) * 0.5 - r))) < 0
        idx = np.arange(n * m).reshape(n, m) + self.n
        i0, i1 = (idx, np.roll(idx, -1, 0)) if wrap_i else (idx[:-1], idx[1:])
        if wrap_j:
            q = np.stack([i0, i1, np.roll(i1, -1, 1), np.roll(i0, -1, 1)], -1)
        else:
            q = np.stack([i0[:, :-1], i1[:, :-1], i1[:, 1:], i0[:, 1:]], -1)
        q = q.reshape(-1, 4)
        self.q.append(q[:, ::-1] if flip else q)
        self.v.append(V.reshape(-1, 3))
        self.c.append(self._col((n, m), col, cav).reshape(-1, 4))
        self.n += n * m

    def quads(self, P, col=(0.5, 1.0, 1.0)):
        P = np.asarray(P, float).reshape(-1, 4, 3)
        k = len(P)
        self.q.append(np.arange(k * 4).reshape(k, 4) + self.n)
        self.v.append(P.reshape(-1, 3))
        self.c.append(self._col((k * 4,), col, 0.0))
        self.n += k * 4

    def ngon(self, pts, col=(0.5, 1.0, 1.0), cav=0.0, out=None):
        pts = np.asarray(pts, float)
        k = len(pts)
        idx = np.arange(k) + self.n
        if out is not None and float(np.dot(np.cross(pts, np.roll(pts, -1, 0)).sum(0), out)) < 0:
            idx = idx[::-1]
        self.ng.append(idx)
        self.v.append(pts)
        self.c.append(self._col((k,), col, cav))
        self.n += k

    def finish(self, name, mat, col, stain=None):
        if not self.v:
            return None
        V = np.concatenate(self.v).astype(np.float32)
        C = np.concatenate(self.c)
        if stain is not None:
            s, d = stain(V.astype(np.float64))
            C[:, 1] = np.clip(C[:, 1] * s, 0, 1)
            C[:, 2] *= d
        Q = np.concatenate(self.q) if self.q else np.zeros((0, 4), np.int64)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", V.ravel())
        li = np.concatenate([Q.ravel()] + self.ng).astype(np.int32)
        me.loops.add(len(li))
        me.loops.foreach_set("vertex_index", li)
        ngs = np.cumsum([0] + [len(g) for g in self.ng])[:-1] + Q.size
        starts = np.concatenate([np.arange(len(Q)) * 4, ngs]).astype(np.int32)
        me.polygons.add(len(starts))
        me.polygons.foreach_set("loop_start", starts)
        me.update(calc_edges=True)
        ca = me.color_attributes.new("h2m", "FLOAT_COLOR", "POINT")
        ca.data.foreach_set("color", C.ravel())
        me.shade_smooth()
        me.materials.append(mat)
        ob = bpy.data.objects.new(name, me)
        col.objects.link(ob)
        return ob


# ------------------------------------------------------------------ materials
class _G:
    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.nt = self.m.node_tree
        self.nt.nodes.clear()
        out = self.nt.nodes.new("ShaderNodeOutputMaterial")
        self.bsdf = self.nt.nodes.new("ShaderNodeBsdfPrincipled")
        self.nt.links.new(self.bsdf.outputs[0], out.inputs["Surface"])
        self.pos = self.nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
        att = self.nt.nodes.new("ShaderNodeAttribute")
        att.attribute_name = "h2m"
        sep = self.nt.nodes.new("ShaderNodeSeparateColor")
        self.nt.links.new(att.outputs[0], sep.inputs[0])
        self.R, self.G, self.B, self.A = sep.outputs[0], sep.outputs[1], sep.outputs[2], att.outputs[3]

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, sock)
        else:
            sock.default_value = v

    def noise(self, scale, detail=4.0, rough=0.6, vec=None):
        n = self.nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        self.nt.links.new(vec if vec is not None else self.pos, n.inputs["Vector"])
        return n.outputs[0]

    def math(self, op, a, b=0.0, clamp=False):
        n = self.nt.nodes.new("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        self.put(n.inputs[0], a)
        self.put(n.inputs[1], b)
        return n.outputs[0]

    def ramp(self, fac, stops):
        r = self.nt.nodes.new("ShaderNodeValToRGB")
        el = r.color_ramp.elements
        el[0].position, el[0].color = stops[0][0], (*stops[0][1], 1)
        el[1].position, el[1].color = stops[-1][0], (*stops[-1][1], 1)
        for p, c in stops[1:-1]:
            el.new(p).color = (*c, 1)
        self.nt.links.new(fac, r.inputs[0])
        return r.outputs[0]

    def mix(self, fac, a, b, mode="MIX"):
        n = self.nt.nodes.new("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", mode
        self.put(n.inputs[0], fac)
        self.put(n.inputs[6], a if isinstance(a, bpy.types.NodeSocket) else (*a, 1))
        self.put(n.inputs[7], b if isinstance(b, bpy.types.NodeSocket) else (*b, 1))
        return n.outputs[2]

    def bump(self, height, strength, distance):
        b = self.nt.nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = strength, distance
        self.nt.links.new(height, b.inputs["Height"])
        self.nt.links.new(b.outputs["Normal"], self.bsdf.inputs["Normal"])


def _existing(name):
    return bpy.data.materials.get(name)


def mat_stone():
    name = "MAT_h2_masonry_stone"
    if _existing(name):
        return _existing(name)
    g = _G(name)
    n_big, n_med, n_fine = g.noise(1.3, 3.0, 0.5), g.noise(6.0, 5.0, 0.62), g.noise(70.0, 4.0, 0.7)
    n_pit = g.noise(240.0, 2.0, 0.5)
    n_mid = g.noise(26.0, 4.0, 0.65)
    tone = g.math("ADD", g.math("ADD", g.math("MULTIPLY", g.R, 0.26), g.math("MULTIPLY", n_med, 0.55)), 0.2)
    col = g.ramp(tone, [(0.22, (0.026, 0.024, 0.022)), (0.55, (0.055, 0.051, 0.045)), (0.9, (0.092, 0.084, 0.071))])
    col = g.mix(g.ramp(n_big, [(0.52, (0, 0, 0)), (0.72, (0.5, 0.5, 0.5))]), col, (0.062, 0.045, 0.029))       # ochre iron staining
    col = g.mix(1.0, col, g.ramp(n_fine, [(0.3, (0.74, 0.74, 0.74)), (0.72, (1.12, 1.12, 1.12))]), "MULTIPLY")
    soot = g.math("MULTIPLY", g.math("MULTIPLY", g.G, g.math("ADD", g.math("MULTIPLY", g.A, 0.9), 0.9)), g.math("ADD", g.math("MULTIPLY", n_med, 0.8), 0.7), clamp=True)
    col = g.mix(soot, col, (0.005, 0.0045, 0.004))
    damp = g.math("MULTIPLY", g.B, g.math("ADD", g.math("MULTIPLY", n_big, 1.3), 0.3), clamp=True)
    col = g.mix(damp, col, g.mix(1.0, col, (0.30, 0.37, 0.27), "MULTIPLY"))
    col = g.mix(g.A, col, g.mix(1.0, col, (0.5, 0.48, 0.45), "MULTIPLY"))
    g.put(g.bsdf.inputs["Base Color"], col)
    g.put(g.bsdf.inputs["Roughness"], g.math("SUBTRACT", 0.92, g.math("MULTIPLY", damp, 0.3)))
    h = g.math("ADD", g.math("ADD", g.math("MULTIPLY", n_fine, 0.5), g.math("MULTIPLY", n_mid, 0.7)), g.math("MULTIPLY", n_pit, 0.3))
    g.bump(h, 0.9, 0.009)
    return g.m


def mat_mortar():
    name = "MAT_h2_masonry_mortar"
    if _existing(name):
        return _existing(name)
    g = _G(name)
    n = g.noise(45.0, 4.0, 0.7)
    col = g.ramp(n, [(0.3, (0.030, 0.028, 0.025)), (0.75, (0.075, 0.07, 0.06))])
    sz = g.nt.nodes.new("ShaderNodeSeparateXYZ")
    g.nt.links.new(g.pos, sz.inputs[0])
    high = g.math("MULTIPLY", g.math("SUBTRACT", sz.outputs[2], 2.0), 0.085, clamp=True)
    g.put(g.bsdf.inputs["Base Color"], g.mix(high, col, (0.012, 0.011, 0.01)))
    g.bsdf.inputs["Roughness"].default_value = 0.97
    g.bump(g.noise(160.0, 3.0, 0.7), 0.9, 0.004)
    return g.m


def mat_oak(name, scale):
    if _existing(name):
        return _existing(name)
    g = _G(name)
    off = g.nt.nodes.new("ShaderNodeCombineXYZ")
    for i, k in enumerate((17.0, 31.0, 5.0)):
        g.put(off.inputs[i], g.math("MULTIPLY", g.R, k))
    add = g.nt.nodes.new("ShaderNodeVectorMath")
    g.nt.links.new(g.pos, add.inputs[0])
    g.nt.links.new(off.outputs[0], add.inputs[1])
    mp = g.nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale
    g.nt.links.new(add.outputs[0], mp.inputs["Vector"])
    grain = g.noise(1.0, 9.0, 0.68, mp.outputs[0])
    fine = g.noise(4.0, 6.0, 0.7, mp.outputs[0])
    col = g.ramp(grain, [(0.28, (0.014, 0.009, 0.005)), (0.55, (0.050, 0.031, 0.017)), (0.8, (0.105, 0.068, 0.038))])
    col = g.mix(1.0, col, g.ramp(g.R, [(0.0, (0.6, 0.6, 0.62)), (1.0, (1.25, 1.2, 1.1))]), "MULTIPLY")
    col = g.mix(g.math("MULTIPLY", g.G, 0.8, clamp=True), col, (0.008, 0.007, 0.006))
    col = g.mix(g.A, col, g.mix(1.0, col, (0.3, 0.28, 0.26), "MULTIPLY"))
    g.put(g.bsdf.inputs["Base Color"], col)
    g.put(g.bsdf.inputs["Roughness"], g.math("ADD", g.math("MULTIPLY", grain, 0.3), 0.45))
    g.bump(g.math("ADD", grain, g.math("MULTIPLY", fine, 0.5)), 0.7, 0.004)
    return g.m


def mat_iron():
    name = "MAT_h2_masonry_iron"
    if _existing(name):
        return _existing(name)
    g = _G(name)
    rust = g.ramp(g.noise(22.0, 5.0, 0.7), [(0.46, (0, 0, 0)), (0.68, (1, 1, 1))])
    g.put(g.bsdf.inputs["Base Color"], g.mix(rust, (0.020, 0.019, 0.018), g.ramp(g.noise(60.0, 3.0, 0.6), [(0.3, (0.035, 0.014, 0.007)), (0.7, (0.095, 0.04, 0.016))])))
    g.put(g.bsdf.inputs["Metallic"], g.math("SUBTRACT", 1.0, g.math("MULTIPLY", rust, 0.8)))
    g.put(g.bsdf.inputs["Roughness"], g.math("ADD", g.math("MULTIPLY", rust, 0.4), 0.42))
    g.bump(g.math("ADD", g.noise(140.0, 3.0, 0.6), g.math("MULTIPLY", g.noise(18.0, 2.0, 0.5), 1.5)), 0.35, 0.003)
    return g.m


# ------------------------------------------------------------------ one stone
def _steps(a0, a1, res):
    """Grid lines across a stone face: fine beside the arrises (where the chips are), coarse in the middle."""
    L = a1 - a0
    if res >= 0.5 or L < 0.03:
        return np.array([a0, a1])
    xs, h = [0.0], res * 0.42
    while xs[-1] < L / 2:
        xs.append(xs[-1] + h)
        h = min(h * 1.3, res * 1.7)
    half = np.array(xs) / xs[-1] * (L / 2)
    return a0 + np.concatenate([half, L - half[-2::-1]])


def _axis(L, b0, b1, res, side):
    L = max(L, 0.012)
    b0, b1 = min(b0, L * 0.2), min(b1, L * 0.2)
    a0, a1 = 1.7 * b0, L - 1.7 * b1
    inner = _steps(a0, a1, res)
    n = len(inner) - 1
    x = np.concatenate(([0.0, 0.0, 0.29 * b0, b0], inner, [L - b1, L - 0.29 * b1, L, L]))
    d = np.concatenate(([-side, -b0, -0.29 * b0, 0.0], np.zeros(n + 1), [0.0, -0.29 * b1, -b1, -side]))
    w = np.concatenate(([1.0, 1.0, 0.7, 0.3], np.zeros(n + 1), [-0.3, -0.7, -1.0, -1.0]))
    return x / L, d, np.minimum(x, L - x), w


def make_stone(P, Ls, Lt, rnd, bev, res=CELL, face=0.0, tilt=(0.0, 0.0), chip=1.0, side=SIDE, corner_p=0.1, und=0.0015, chip_size=0.016, spall=0.0):
    """P(S, T) -> (u, z) maps the unit square onto the stone's outline. Returns (n, m, 3) of (u, z, depth) and a cavity map."""
    s, ds, es, ws = _axis(Ls, bev[0], bev[1], res, side)
    t, dt, et, wt = _axis(Lt, bev[2], bev[3], res, side)
    h = np.array(0.5)
    u0, z0 = P(h, h)
    u1, z1 = P(h + 0.02, h)
    u2, z2 = P(h, h + 0.02)
    if (u1 - u0) * (z2 - z0) - (z1 - z0) * (u2 - u0) < 0:
        P_ = P
        P = lambda S, T: P_(1.0 - S, T)                                # noqa: E731
    S, T = np.meshgrid(s, t, indexing="ij")
    prof = np.minimum(ds[:, None], dt[None, :])
    e = np.minimum(es[:, None], et[None, :])
    u, z = P(S, T)
    ox, oy, oz = rnd.uniform(0, 40), rnd.uniform(0, 40), rnd.uniform(0, 40)
    ch = np.zeros_like(u)
    if chip > 0:
        n = fbm(u * 19 + ox, z * 19 + oy, oz, 3)
        ch = np.clip((n - 0.51) / 0.09, 0, 1) * np.exp(-e / 0.017) * chip * chip_size
        if spall:
            ch = ch + np.clip((fbm(u * 6 + oz, z * 6 + ox, oy, 3) - 0.56) / 0.05, 0, 1) * spall
        for cs in (0.0, 1.0):
            for ct in (0.0, 1.0):
                if rnd.random() < corner_p * chip:
                    rc = rnd.uniform(0.04, 0.11)
                    dist = np.hypot((S - cs) * Ls, (T - ct) * Lt)
                    ch = ch + np.clip(1 - dist / rc, 0, 1) ** 1.3 * rnd.uniform(0.012, 0.03) * (0.6 + 0.8 * n)
        ch = np.minimum(ch, 0.045)
        ins = np.minimum(ch * 0.9, 0.1 * min(Ls, Lt))
        u, z = P(S + ins / Ls * ws[:, None], T + ins / Lt * wt[None, :])
    n2 = fbm(u * 3.5 + oy, z * 3.5 + oz, ox, 2) - 0.5
    d = prof - ch + face + tilt[0] * (S - 0.5) + tilt[1] * (T - 0.5) + 2 * und * n2
    d = np.where(prof <= -side + 1e-9, -side, d)
    cav = np.clip(np.maximum(-prof / 0.008, ch / 0.005), 0, 1)
    return np.stack([u, z, d], -1), cav


def stone_style(rnd):
    r = rnd.random()
    if r < 0.028:        # a later repair: paler, sharper, cleaner
        b = rnd.uniform(0.003, 0.005)
        return dict(tone=rnd.uniform(0.75, 0.95), soot=0.4, damp=0.3, chip=0.25, bev=(b, b, b, b), face=rnd.uniform(-0.002, 0.003),
                    tilt=(rnd.gauss(0, 0.001), rnd.gauss(0, 0.001)))
    if r < 0.13:         # badly weathered
        return dict(tone=rnd.uniform(0.08, 0.5), soot=1.0, damp=1.0, chip=rnd.uniform(1.6, 2.5), bev=tuple(rnd.uniform(0.009, 0.015) for _ in range(4)),
                    face=rnd.uniform(-0.013, -0.004), tilt=(rnd.gauss(0, 0.004), rnd.gauss(0, 0.003)))
    return dict(tone=min(1.0, max(0.0, rnd.gauss(0.5, 0.17))), soot=rnd.uniform(0.6, 1.3), damp=1.0, chip=rnd.uniform(0.5, 1.3),
                bev=tuple(rnd.uniform(0.004, 0.009) for _ in range(4)), face=rnd.uniform(-0.007, 0.002), tilt=(rnd.gauss(0, 0.003), rnd.gauss(0, 0.002)))


class Wall:
    def __init__(self, name, O, U, N):
        self.name, self.O, self.U, self.N = name, np.array(O, float), np.array(U, float), np.array(N, float)
        self.flip = float(np.dot(np.cross(self.U, Z), self.N)) < 0

    def to3(self, u, z, d):
        u, z, d = np.broadcast_arrays(np.asarray(u, float), np.asarray(z, float), np.asarray(d, float))
        return self.O + u[..., None] * self.U + z[..., None] * Z + d[..., None] * self.N


def add_stone(wall, mb, rnd, za, zb, Lf, gl, Rf, gr, lowres=False, style=None, bev=None):
    zz = np.linspace(za, zb, 5)
    Ls = float(np.mean(Rf(zz) - Lf(zz))) - gl - gr
    if Ls < 0.04 or zb - za < 0.01:
        return
    st = style or stone_style(rnd)

    def P(S, T):
        z = za + T * (zb - za)
        a = Lf(z) + gl
        b = np.maximum(Rf(z) - gr, a + 0.004)
        return a + S * (b - a), z
    V, cav = make_stone(P, Ls, zb - za, rnd, bev or st["bev"], res=(1.0 if lowres else CELL), face=st["face"], tilt=st["tilt"],
                        chip=(0.0 if lowres else st["chip"]), spall=(rnd.uniform(0.003, 0.008) if rnd.random() < 0.12 else 0.0))
    mb.grid(wall.to3(V[..., 0], V[..., 1], V[..., 2]), (st["tone"], st["soot"], st["damp"]), cav, flip=wall.flip)


# ------------------------------------------------------------------ openings and coursing
class Opening:
    """A pointed (two-centred) opening centred at u = c, with a ring of surround / relieving stones `ring` deep."""

    def __init__(self, c, hw, sill, spring, apex, ring, jamb_ring=False):
        self.c, self.hw, self.sill, self.spring, self.apex, self.ring, self.jamb_ring = c, hw, sill, spring, apex, ring, jamb_ring
        h = apex - spring
        self.R = (hw * hw + h * h) / (2 * hw)
        self.cx = hw - self.R                      # arc centre (right-hand arc) relative to c, on the spring line
        r = self.R + ring + JOINT / 2
        self.top_ext = spring + math.sqrt(r * r - self.cx ** 2)
        self.a_ap = math.acos(-self.cx / self.R)

    def ext(self, z, z1):
        """Half width kept clear of coursed stones at height z (opening plus ring plus half a joint)."""
        z = np.asarray(z, float)
        r = self.R + self.ring + JOINT / 2
        zc = np.minimum(z, z1 - 0.02) if z1 > self.top_ext - 0.02 else z
        dz = np.maximum(zc - self.spring, 0.0)
        arc = np.maximum(self.cx + np.sqrt(np.maximum(r * r - dz * dz, 0.0)), 0.003)
        below = self.hw + ((self.ring + JOINT / 2) if self.jamb_ring else 0.0)
        return np.where(z < self.spring, below, arc)

    def top(self, u, shrink=0.0):
        a = np.abs(np.asarray(u, float) - self.c)
        return self.spring + np.sqrt(np.maximum((self.R - shrink) ** 2 - (a - self.cx) ** 2, 0.0))


def courses(rnd, bounds, mean=0.35):
    out = []
    for za, zb in zip(bounds[:-1], bounds[1:]):
        n = max(1, int(round((zb - za) / mean)))
        hs = np.array([rnd.uniform(0.74, 1.32) for _ in range(n)])
        zs = za + np.concatenate(([0.0], np.cumsum(hs))) * (zb - za) / hs.sum()
        out += [(float(a), float(b)) for a, b in zip(zs[:-1], zs[1:])]
    return out


def _const(c):
    return lambda z: c + 0.0 * np.asarray(z, float)


def lay_wall(wall, rnd, crs, obstacles, limL, limR, pick_mb, lowres=lambda uc, z1: False):
    prev = []
    for z0, z1 in crs:
        gb = rnd.uniform(0.007, 0.011) / 2
        za, zb = z0 + gb, z1 - gb
        zz = np.linspace(za, zb, 7)
        blocks = sorted((o for o in obstacles if o.sill < z1 - 1e-4 and o.top_ext > z0 + 1e-4), key=lambda o: o.c)
        segs, left = [], (limL, 0.004)
        for o in blocks:
            gv = 0.003 if (z1 <= o.spring + 1e-6 and not o.jamb_ring) else 0.0
            segs.append((left, ((lambda z, o=o: o.c - o.ext(z, z1)), gv)))
            left = ((lambda z, o=o: o.c + o.ext(z, z1)), gv)
        segs.append((left, (limR, 0.004)))
        now = []
        for (Lf, gl), (Rf, gr) in segs:
            lo, hi = float(np.max(Lf(zz))), float(np.min(Rf(zz)))
            if float(np.mean(Rf(zz) - Lf(zz))) < 0.07:
                continue
            cuts = []
            if hi - lo >= 0.5:
                x = lo + rnd.uniform(0.28, 0.9)
                while x < hi - 0.28:
                    if any(abs(x - p) < 0.08 for p in prev):
                        x += 0.13
                        continue
                    cuts.append(x)
                    x += rnd.triangular(0.42, 1.35, 0.7)
            now += cuts
            edges = [(Lf, gl, True)] + [(_const(c), rnd.uniform(0.006, 0.012) / 2, False) for c in cuts] + [(Rf, gr, True)]
            for (f0, g0, e0), (f1, g1, e1) in zip(edges[:-1], edges[1:]):
                uc = 0.5 * float(np.mean(f0(zz)) + np.mean(f1(zz)))
                low = lowres(uc, z1)
                mb = pick_mb(uc)
                gl_ = g0 if e0 else g0
                gr_ = g1 if e1 else g1
                width = float(np.mean(f1(zz) - f0(zz)))
                if not low and not e0 and not e1 and width > 0.55 and rnd.random() < 0.04:
                    # a cracked stone: two halves on a hairline, one settled a little
                    st = stone_style(rnd)
                    um, k, zm = uc + rnd.uniform(-0.12, 0.12) * width, rnd.uniform(-0.4, 0.4), 0.5 * (za + zb)
                    fc = lambda z, um=um, k=k, zm=zm: um + k * (np.asarray(z, float) - zm)        # noqa: E731
                    b = st["bev"]
                    add_stone(wall, mb, rnd, za, zb, f0, gl_, fc, 0.0012, style=st, bev=(b[0], 0.002, b[2], b[3]))
                    st2 = dict(st, face=st["face"] - rnd.uniform(0.002, 0.005), tilt=(st["tilt"][0] + 0.004, st["tilt"][1]))
                    add_stone(wall, mb, rnd, za, zb, fc, 0.0012, f1, gr_, style=st2, bev=(0.002, b[1], b[2], b[3]))
                else:
                    add_stone(wall, mb, rnd, za, zb, f0, gl_, f1, gr_, lowres=low)
        prev = now


def arch_ring(wall, mb, rnd, o, proud=0.008):
    """The relieving arch: a ring of voussoirs RING_W deep round the head of a rough opening."""
    g = JOINT
    R0, R1 = o.R + 0.003, o.R + o.ring - g / 2
    n = max(4, int(round((o.R + o.ring / 2) * o.a_ap / 0.25)))
    for side in (1.0, -1.0):
        cuts = np.linspace(0.0, o.a_ap, n + 1)
        cuts[1:-1] += np.array([rnd.uniform(-0.12, 0.12) for _ in range(n - 1)]) * (o.a_ap / n)
        for k in range(n):
            a_lo, a_hi, last = cuts[k], cuts[k + 1], k == n - 1

            def P(S, T, a_lo=a_lo, a_hi=a_hi, last=last):
                r = R0 + T * (R1 - R0)
                ga = (g / 2) / r
                hi = np.arccos(np.clip((g / 2 - o.cx) / r, -1, 1)) if last else a_hi - ga
                a = a_lo + ga + S * (hi - a_lo - ga)
                return o.c + side * (o.cx + r * np.cos(a)), o.spring + r * np.sin(a)
            st = stone_style(rnd)
            V, cav = make_stone(P, (o.R + o.ring / 2) * (a_hi - a_lo), R1 - R0, rnd, st["bev"], face=st["face"] + proud, tilt=st["tilt"], chip=st["chip"])
            mb.grid(wall.to3(V[..., 0], V[..., 1], V[..., 2]), (st["tone"], st["soot"], st["damp"]), cav, flip=wall.flip)


def build_core(mb, wall, u0, u1, topf, holes, T, gable=False):
    us = {u0, u1}
    for o in holes:
        for a in np.linspace(-1, 1, 29):
            us.add(o.c + o.hw * math.sin(a * math.pi / 2))
    if gable:
        us.add(0.0)
    us = sorted(us)
    cols = [(u0 - T, u0 - 0.03, False), (u0 - 0.03, u0, True)] + [(a, b, True) for a, b in zip(us[:-1], us[1:])] + [(u1, u1 + 0.03, True), (u1 + 0.03, u1 + T, False)]
    Q = []
    for ua, ub, inner in cols:
        m = 0.5 * (ua + ub)
        h = next((o for o in holes if abs(m - o.c) < o.hw), None)
        ta, tb = float(topf(ua)), float(topf(ub))
        parts = [((ua, 0.0), (ub, 0.0), (ub, tb), (ua, ta))]
        if h is not None:
            parts = [((ua, float(h.top(ua))), (ub, float(h.top(ub))), (ub, tb), (ua, ta))]
            if h.sill > 0:
                parts.append(((ua, 0.0), (ub, 0.0), (ub, h.sill), (ua, h.sill)))
        for d in ([-MORTAR, -T] if inner else [-T]):
            for p in parts:
                Q.append([wall.to3(u, z, d) for u, z in p])
        Q.append([wall.to3(ua, ta, -MORTAR), wall.to3(ub, tb, -MORTAR), wall.to3(ub, tb, -T), wall.to3(ua, ta, -T)])       # wall top
    for o in holes:                                                                  # reveal through the wall
        ring = [(o.c - o.hw, o.sill)] + [(u, float(o.top(u))) for u in us if abs(u - o.c) <= o.hw + 1e-9] + [(o.c + o.hw, o.sill)]
        for (ua, za), (ub, zb) in zip(ring, ring[1:] + ring[:1]):
            Q.append([wall.to3(ua, za, -MORTAR), wall.to3(ub, zb, -MORTAR), wall.to3(ub, zb, -T), wall.to3(ua, za, -T)])
    mb.quads(np.array(Q))


# ------------------------------------------------------------------ swept, moulded stones
def fillet(pts, r=0.003, ang=0.35):
    pts = [np.asarray(p, float) for p in pts]
    out = [pts[0]]
    for a, b, c in zip(pts[:-2], pts[1:-1], pts[2:]):
        d0, d1 = b - a, c - b
        l0, l1 = np.linalg.norm(d0), np.linalg.norm(d1)
        turn = abs(math.atan2(d0[0] * d1[1] - d0[1] * d1[0], float(np.dot(d0, d1))))
        if turn > ang and l0 > 2.5 * r and l1 > 2.5 * r:
            out += [b - d0 / l0 * r, b + d1 / l1 * r]
        else:
            out.append(b)
    out.append(pts[-1])
    return np.array(out)


def densify(pts, maxseg):
    pts = np.asarray(pts, float)
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, int(math.ceil(np.linalg.norm(b - a) / maxseg)))
        out += [a + (b - a) * j / k for j in range(k)]
    out.append(pts[-1])
    return np.array(out)


def arc(cx, cy, rx, ry, a0, a1, n):
    a = np.radians(np.linspace(a0, a1, n))
    return [(cx + rx * math.cos(t), cy + ry * math.sin(t)) for t in a]


def poly_frames(pts, maxseg=0.032):
    """Resample a polyline (keeping its corners); normals are the left-hand normals, mitred at corners."""
    pts = np.asarray(pts, float)
    segn = []
    for a, b in zip(pts[:-1], pts[1:]):
        t = (b - a) / np.linalg.norm(b - a)
        segn.append(np.array([-t[1], t[0]]))
    out, nr = [], []
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        k = max(1, int(math.ceil(np.linalg.norm(b - a) / maxseg)))
        for j in range(k):
            out.append(a + (b - a) * j / k)
            if j == 0 and i > 0:
                m = segn[i - 1] + segn[i]
                m /= np.linalg.norm(m)
                nr.append(m / max(float(np.dot(m, segn[i])), 0.35))
            else:
                nr.append(segn[i])
    out.append(pts[-1])
    nr.append(segn[-1])
    return np.array(out), np.array(nr)


def with_ends(pts, nrm, g0, g1, e=0.004, s0=True, s1=True):
    """Pull a piece's ends back by half a joint and add a slightly shrunk end ring, so each piece has eased ends."""
    shrink = np.zeros(len(pts))
    if s0:
        t = (pts[1] - pts[0]) / np.linalg.norm(pts[1] - pts[0])
        p0 = pts[0] + t * g0
        pts = np.concatenate([[p0, p0 + t * e], pts[1:]])
        nrm = np.concatenate([[nrm[0], nrm[0]], nrm[1:]])
        shrink = np.concatenate([[e, 0.0], shrink[1:]])
    if s1:
        t = (pts[-2] - pts[-1]) / np.linalg.norm(pts[-2] - pts[-1])
        p1 = pts[-1] + t * g1
        pts = np.concatenate([pts[:-1], [p1 + t * e, p1]])
        nrm = np.concatenate([nrm[:-1], [nrm[-1], nrm[-1]]])
        shrink = np.concatenate([shrink[:-1], [0.0, e]])
    return pts, nrm, shrink


def sweep(mb, fr, pts, nrm, prof, rnd, col, pin, shrink=None, caps=(False, False), wrap=False, wear=(0.0012, 0.007), freq=20.0, cav0=0.0):
    """Sweep profile `prof` (p along the path normal, q along axis C) along path `pts` lying in the plane (A, B)."""
    O, A, B, C = fr
    prof, pin = np.asarray(prof, float), np.asarray(pin, float)
    K = len(pts)
    dp = np.gradient(prof, axis=0)
    pn = np.stack([-dp[:, 1], dp[:, 0]], 1)
    pn /= np.linalg.norm(pn, axis=1, keepdims=True) + 1e-12
    sg = np.sign(np.sum(pn * (pin - prof), 1))
    sg[sg == 0] = 1
    pn *= sg[:, None]                                    # now points into the stone
    P = np.repeat(prof[None], K, 0)
    if shrink is not None:
        P = P + shrink[:, None, None] * pn[None]
    c3 = O + pts[:, 0:1] * A + pts[:, 1:2] * B
    n3 = nrm[:, 0:1] * A + nrm[:, 1:2] * B
    V = c3[:, None, :] + P[:, :, 0:1] * n3[:, None, :] + P[:, :, 1:2] * C
    ref = c3 + pin[0] * n3 + pin[1] * C
    nq = np.cross(np.gradient(V, axis=0), np.gradient(V, axis=1))
    nq /= np.linalg.norm(nq, axis=2, keepdims=True) + 1e-12
    if float(np.sum(nq * (V - ref[:, None, :]))) < 0:
        nq = -nq
    seg = np.diff(prof, axis=0)
    turn = np.zeros(len(prof))
    if len(prof) > 2:
        turn[1:-1] = np.abs(np.arctan2(seg[:-1, 0] * seg[1:, 1] - seg[:-1, 1] * seg[1:, 0], np.sum(seg[:-1] * seg[1:], 1)))
    wj = np.clip(turn / 0.4, 0, 1)
    wj = 0.25 + np.maximum(wj, 0.6 * np.maximum(np.roll(wj, 1), np.roll(wj, -1)))
    o = [rnd.uniform(0, 40) for _ in range(3)]
    lo = fbm(V[..., 0] * 5 + o[0], V[..., 1] * 5 + o[1], V[..., 2] * 5 + o[2], 2) - 0.5
    freq = freq * 0.5
    hi = np.clip((fbm(V[..., 0] * freq + o[1], V[..., 1] * freq + o[2], V[..., 2] * freq + o[0], 3) - 0.6) / 0.06, 0, 1) * wj[None, :]
    V = V - nq * (2 * wear[0] * lo + wear[1] * hi)[..., None]
    mb.grid(V, col, np.clip(cav0 + wear[1] * hi / 0.004, 0, 1), ref=ref, wrap_j=wrap)
    for flag, ring, out in ((caps[0], V[0], c3[0] - c3[1]), (caps[1], V[-1], c3[-1] - c3[-2])):
        if flag:
            mb.ngon(ring, col, 0.7, out=out)


def lathe(mb, O, X, Y, Ax, prof, nseg, col, rot=0.0, cav=0.0):
    prof = np.asarray(prof, float)
    a = rot + np.arange(nseg) * 2 * math.pi / nseg
    V = O + prof[:, 1, None, None] * Ax + prof[:, 0, None, None] * (np.cos(a)[None, :, None] * X + np.sin(a)[None, :, None] * Y)
    mb.grid(V, col, cav, ref=O + float(prof[:, 1].mean()) * Ax, wrap_j=True)


def tube(mb, cen, m3, b3, rad, nseg, col, cav=0.0, wrap_i=False):
    a = np.arange(nseg) * 2 * math.pi / nseg
    V = cen[:, None, :] + rad[:, None, None] * (np.cos(a)[None, :, None] * m3[:, None, :] + np.sin(a)[None, :, None] * b3[:, None, :])
    mb.grid(V, col, cav, ref=cen, wrap_i=wrap_i, wrap_j=True)


def string_profile():
    z1 = STR_Z1
    p = [(-0.02, z1), (0.006, z1), (0.055, z1 - 0.021)]
    p += arc(0.055, z1 - 0.039, 0.018, 0.018, 90, -65, 7)[1:]
    x0, zq = p[-1]
    p += [(x0 - 0.0286 * math.sin(t), (z1 - 0.082) + (zq - (z1 - 0.082)) * math.cos(t)) for t in np.radians(np.linspace(0, 90, 6))][1:]
    p += [(0.034, z1 - 0.086)] + arc(0.022, z1 - 0.086, 0.012, 0.012, 0, -90, 5)[1:]
    p += [(0.022, z1 - 0.104), (0.008, STR_Z0 + 0.004), (0.0, STR_Z0), (-0.02, STR_Z0)]
    return fillet(p, 0.002)


def pier_plan(hollow=0.008):
    w, P, c = PIER_W / 2, PIER_P, PIER_C
    k = hollow * 0.7071
    return fillet([(-w, -0.03), (-w, P - c), (-w + c / 2 + k, P - c / 2 - k), (-w + c, P), (w - c, P), (w - c / 2 - k, P - c / 2 - k), (w, P - c), (w, -0.03)], 0.004, 0.2)


def string_course(mb, wall, runs, piers, rnd):
    fr = (wall.O, wall.U, wall.N, Z)
    prof = string_profile()
    w, P, c = PIER_W / 2, PIER_P, PIER_C
    for ua, ub, e0, e1 in runs:
        pieces, x = [], ua
        for xb in sorted(p for p in piers if ua < p < ub) + [None]:
            end = ub if xb is None else xb - w - 0.22
            L = end - x
            n = max(1, int(round(L / rnd.uniform(0.95, 1.5))))
            cuts = np.linspace(x, end, n + 1)
            cuts[1:-1] += np.array([rnd.uniform(-0.14, 0.14) for _ in range(n - 1)])
            pieces += [np.array([(a, 0.0), (b, 0.0)]) for a, b in zip(cuts[:-1], cuts[1:])]
            if xb is not None:
                pieces.append(np.array([(xb - w - 0.22, 0), (xb - w, 0), (xb - w, P - c), (xb - w + c, P), (xb + w - c, P), (xb + w, P - c), (xb + w, 0), (xb + w + 0.22, 0)], float))
                x = xb + w + 0.22
        for i, pl in enumerate(pieces):
            first, last = i == 0, i == len(pieces) - 1
            r0, r1 = first and e0 == "return", last and e1 == "return"
            if r0:                                                       # the moulding turns back into the wall
                pl = np.concatenate([[(pl[0][0], -0.03)], pl])
            if r1:
                pl = np.concatenate([pl, [(pl[-1][0], -0.03)]])
            pts, nrm = poly_frames(pl)
            k0, k1 = first and e0 == "corner", last and e1 == "corner"
            c0, c1 = k0 or r0, k1 or r1
            pts, nrm, shrink = with_ends(pts, nrm, 0.004, 0.004, s0=not c0, s1=not c1)
            if k0:
                nrm[0] = (1.0, 1.0)
            if k1:
                nrm[-1] = (-1.0, 1.0)
            tone = min(1.0, max(0.0, rnd.gauss(0.5, 0.15)))
            sweep(mb, fr, pts, nrm, prof, rnd, (tone, 1.0, 1.0), (0.012, 0.5 * (STR_Z0 + STR_Z1)), shrink, caps=(not c0, not c1), wear=(0.0012, 0.008), freq=24.0)


def crocket(mb, O, A, B, a0, d0, na, nd, rnd, bell, q0, q1, scale=1.0, broken=False):
    """A stiff-leaf crocket: a ribbed leaf rising up the bell and curling over into a knob under the abacus."""
    qs = np.linspace(q0, q1, 11)
    stem = np.stack([bell(qs) + 0.002, qs], 1)
    rc = 0.03 * scale * rnd.uniform(0.9, 1.12)
    th = np.linspace(math.pi, -math.pi * (0.2 if broken else rnd.uniform(0.6, 0.8)), 20)[1:]
    rr = rc * np.linspace(1.0, 0.5, 20)[1:]
    spiral = np.stack([stem[-1, 0] + rc + rr * np.cos(th), q1 + rr * np.sin(th)], 1)
    path = np.concatenate([stem, spiral])
    n1, n2 = len(stem), len(spiral)
    wid = np.concatenate([0.03 + 0.032 * np.linspace(0, 1, n1) ** 1.2, 0.062 - 0.036 * np.linspace(0, 1, n2) ** 1.6]) * scale * rnd.uniform(0.92, 1.08)
    thk = np.concatenate([np.linspace(0.005, 0.013, n1), np.linspace(0.013, 0.011, n2)]) * scale
    wid[-1], thk[-1] = 0.002, 0.002
    t = np.gradient(path, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    out3 = na * A + nd * B
    cen = O + a0 * A + d0 * B + path[:, 0:1] * out3 + path[:, 1:2] * Z
    m3 = t[:, 1:2] * out3 - t[:, 0:1] * Z                      # the leaf's face side
    b3 = -nd * A + na * B
    ph = np.arange(12) * 2 * math.pi / 12
    face = thk[:, None] * np.cos(ph)[None, :] + (0.45 * thk[:, None]) * np.exp(-(np.sin(ph)[None, :] / 0.4) ** 2) * (np.cos(ph)[None, :] > 0)
    V = cen[:, None, :] + (wid[:, None] * np.sin(ph)[None, :])[..., None] * b3 + face[..., None] * m3[:, None, :]
    col = (rnd.uniform(0.35, 0.6), 1.0, 1.0)
    mb.grid(V, col, 0.2, ref=cen, wrap_j=True)
    if not broken:
        rb = 0.021 * scale * rnd.uniform(0.92, 1.1)
        lathe(mb, cen[-1], m3[-1], np.cross(b3, m3[-1]), b3, [(rb * math.sin(a), -rb * 0.9 * math.cos(a)) for a in np.linspace(0.02, math.pi - 0.02, 8)], 10, col, cav=0.15)


def build_pier(mb, mbm, wall, xb, rnd, bracket=False):
    O = wall.O + xb * wall.U
    fr = (O, wall.U, wall.N, Z)
    w, P, c = PIER_W / 2, PIER_P, PIER_C
    plan, pn = poly_frames(pier_plan(), 0.035)

    def tone():
        return (min(1.0, max(0.0, rnd.gauss(0.5, 0.16))), 1.0, 1.0)
    dz = PIER_TOP - 4.553
    if bracket:
        # no pier below (the stair runs here): a moulded bracket stone under the abacus, dying back into the wall
        t = 4.413 + dz
        bp = [(-0.03, t), (0.05, t), (0.05, t - 0.03)] + arc(0.05, t - 0.055, 0.016, 0.022, 80, -80, 6) + [(0.05, t - 0.085)]
        bp += [(0.05 - 0.215 * s ** 1.6, t - 0.09 - 0.42 * s) for s in np.linspace(0.04, 1.0, 12)] + [(-0.19, t - 0.52)]
        rect, rn = poly_frames(fillet([(-w, -0.03), (-w, P), (w, P), (w, -0.03)], 0.006), 0.04)
        sweep(mb, fr, rect, rn, densify(fillet(bp, 0.003, 0.6), 0.05), rnd, tone(), (-0.1, t - 0.1), wear=(0.0012, 0.007), freq=20.0)
        ab = [(-0.03, 4.418), (0.088, 4.418), (0.098, 4.426), (0.105, 4.44)] + arc(0.105, 4.462, 0.022, 0.022, -70, 90, 7) + [(0.118, 4.49), (0.118, 4.535), (0.10, 4.553), (-0.03, 4.553)]
        tn = tone()
        sweep(mb, fr, plan, pn, fillet(ab, 0.0025) + np.array([0.0, dz]), rnd, tn, (0.0, 4.49 + dz), wear=(0.001, 0.006), freq=26.0)
        lid = plan + pn * 0.10
        mb.ngon(O + lid[:, 0:1] * wall.U + lid[:, 1:2] * wall.N + (PIER_TOP - 0.0015) * Z, tn, 0.3, out=Z)
        return
    # mortar core just behind the faces
    sweep(mbm, fr, plan, pn, np.array([(-0.012, 0.0), (-0.012, PIER_TOP - 0.01)]), rnd, (0.5, 1, 1), (-0.1, 2.0), wear=(0, 0))
    # plinth
    pl = densify(fillet([(-0.03, 0.0), (0.055, 0.0), (0.055, 0.33), (0.047, 0.36), (0.0, 0.44), (0.0, 0.462), (-0.011, 0.472), (-0.03, 0.472)], 0.003), 0.05)[1:]
    sweep(mb, fr, plan, pn, pl, rnd, tone(), (-0.02, 0.25), wear=(0.0015, 0.01))
    # drums
    for za, zb in ((0.478, STR_Z0), (STR_Z1, 4.03 + PIER_TOP - 4.553)):
        n = max(1, int(round((zb - za) / rnd.uniform(0.36, 0.46))))
        hs = np.array([rnd.uniform(0.8, 1.25) for _ in range(n)])
        zs = za + np.concatenate(([0.0], np.cumsum(hs))) * (zb - za) / hs.sum()
        for z0, z1 in zip(zs[:-1], zs[1:]):
            b = rnd.uniform(0.006, 0.012)
            q0, q1 = z0 + 0.005, z1 - 0.005
            pr = [(-0.03, q0), (-b, q0), (-0.29 * b, q0 + 0.29 * b)] + [(0.0, q) for q in np.linspace(q0 + b, q1 - b, max(2, int((q1 - q0) / 0.05)))] + [(-0.29 * b, q1 - 0.29 * b), (-b, q1), (-0.03, q1)]
            off = rnd.uniform(-0.004, 0.002)
            pr = np.array(pr) + np.array([off, 0.0])
            cav = np.clip(-(np.array(pr)[:, 0] - off) / 0.008, 0, 1)
            sweep(mb, fr, plan, pn, pr, rnd, tone(), (-0.03, 0.5 * (z0 + z1)), wear=(0.0012, 0.008), freq=22.0, cav0=cav[None, :])
    # capital: astragal and bell in one stone, then the abacus the roof corbel sits on
    dz = PIER_TOP - 4.553
    bq0, bq1 = 4.10 + dz, 4.40 + dz
    bell = lambda q: 0.002 + 0.088 * np.clip((np.asarray(q, float) - bq0) / (bq1 - bq0), 0, 1) ** 2.2        # noqa: E731
    cp = [(-0.03, 4.036), (-0.008, 4.036), (0.0, 4.044)] + arc(0.0, 4.07, 0.024, 0.024, -80, 80, 7) + [(float(bell(q + dz)), float(q)) for q in np.linspace(4.10, 4.40, 11)]
    cp += [(0.092, 4.406), (0.07, 4.413), (-0.03, 4.413)]
    sweep(mb, fr, plan, pn, fillet(cp, 0.002, 0.6) + np.array([0.0, dz]), rnd, tone(), (-0.02, 4.25 + dz), wear=(0.001, 0.006))
    ab = [(-0.03, 4.418), (0.088, 4.418), (0.098, 4.426), (0.105, 4.44)] + arc(0.105, 4.462, 0.022, 0.022, -70, 90, 7) + [(0.118, 4.49), (0.118, 4.535), (0.10, 4.553), (-0.03, 4.553)]
    tn = tone()
    sweep(mb, fr, plan, pn, fillet(ab, 0.0025) + np.array([0.0, dz]), rnd, tn, (0.0, 4.49 + dz), wear=(0.001, 0.006), freq=26.0)
    lid = plan + pn * 0.10
    mb.ngon(O + lid[:, 0:1] * wall.U + lid[:, 1:2] * wall.N + (PIER_TOP - 0.0015) * Z, tn, 0.3, out=Z)
    # carving: crockets on the bell
    k = 0.7071
    spots = [(0.0, P, 0.0, 1.0, 1.1), (-w + c / 2, P - c / 2, -k, k, 1.0), (w - c / 2, P - c / 2, k, k, 1.0), (-w, P * 0.42, -1.0, 0.0, 0.85), (w, P * 0.42, 1.0, 0.0, 0.85),
             (-w * 0.52, P, 0.0, 1.0, 0.8), (w * 0.52, P, 0.0, 1.0, 0.8)]
    for a0, d0, na, nd, sc in spots:
        crocket(mb, O, wall.U, wall.N, a0, d0, na, nd, rnd, bell, bq0 + 0.008, 4.292 + dz + 0.012 * sc, sc, broken=rnd.random() < 0.08)


# ------------------------------------------------------------------ the great door
def door_profile():
    p = [(0.30, -0.04), (0.30, 0.040), (0.288, 0.052), (0.240, 0.052)]
    p += arc(0.21, 0.052, 0.03, 0.03, 0, -90, 5)[1:]
    p += [(0.13, 0.022)] + arc(0.095, 0.022, 0.035, 0.035, 0, 180, 9)[1:] + [(0.06, 0.0)]
    p += [(0.06 * math.cos(t), -0.11 * math.sin(t)) for t in np.radians(np.linspace(0, 90, 8))][1:]
    p += [(0.0, -0.36), (-0.05, -0.36), (-0.05, -0.50)]
    return densify(fillet(p, 0.0025, 0.5), 0.06)


def door_surround(mb, wall, o, jamb_z, rnd):
    fr = (wall.O, wall.U, Z, wall.N)
    prof = door_profile()
    pin = (0.16, -0.12)
    g, e = 0.008, 0.004

    def tone():
        return (min(1.0, max(0.0, rnd.gauss(0.52, 0.15))), 1.0, 1.0)
    for side in (1.0, -1.0):
        cuts = [0.0] + [z for z in jamb_z if 0.25 < z < o.spring - 0.2] + [o.spring]
        for za, zb in zip(cuts[:-1], cuts[1:]):
            a, b = (za + g / 2 if za > 0 else za), zb - g / 2
            zs = np.concatenate(([a, a + e], np.linspace(a + e, b - e, max(2, int((b - a) / 0.05)))[1:-1], [b - e, b]))
            pts = np.stack([np.full(len(zs), o.c + side * o.hw), zs], 1)
            nrm = np.repeat(np.array([[side, 0.0]]), len(zs), 0)
            sh = np.zeros(len(zs))
            sh[0], sh[-1] = e, e
            sweep(mb, fr, pts, nrm, prof, rnd, tone(), pin, sh, caps=(True, True), wear=(0.0012, 0.009), freq=22.0)
        n = max(3, int(round(o.R * o.a_ap / 0.27)))
        ac = np.linspace(0.0, o.a_ap, n + 1)
        ac[1:-1] += np.array([rnd.uniform(-0.1, 0.1) for _ in range(n - 1)]) * (o.a_ap / n)
        ga, ea = (g / 2) / o.R, e / o.R
        for k in range(n):
            last = k == n - 1
            a = ac[k] + ga
            if last:
                a_e1, a_e0 = math.acos((g / 2 + e - o.cx) / o.R), math.acos((g / 2 - o.cx) / o.R)
                an = np.concatenate(([a, a + ea], np.linspace(a + ea, a_e1 - 0.012, max(2, int((a_e1 - a) * o.R / 0.035)))[1:], [a_e1, a_e0]))
            else:
                b = ac[k + 1] - ga
                an = np.concatenate(([a, a + ea], np.linspace(a + ea, b - ea, max(2, int((b - a) * o.R / 0.035)))[1:-1], [b - ea, b]))
            pts = np.stack([o.c + side * (o.cx + o.R * np.cos(an)), o.spring + o.R * np.sin(an)], 1)
            nrm = np.stack([side * np.cos(an), np.sin(an)], 1)
            sh = np.zeros(len(an))
            sh[0] = e
            if last:
                nrm[-2:] = np.stack([np.zeros(2), 1.0 / np.sin(an[-2:])], 1)
                sh[-1] = e * 0.7
            else:
                sh[-1] = e
            sweep(mb, fr, pts, nrm, prof, rnd, tone(), pin, sh, caps=(True, True), wear=(0.0012, 0.009), freq=22.0)


def _smooth_table(cx, cw, k=17):
    x = np.linspace(0, 1, 400)
    w = np.interp(x, cx, cw)
    w = np.convolve(np.pad(w, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    return x, w


def build_door(col, wall, o, rnd, stain):
    oak, iron = MB(), MB()
    dwall = Wall("door", wall.O - DOOR_SET * wall.N, wall.U, wall.N)
    hw = o.hw
    # planks, each leaf
    for side in (1.0, -1.0):
        a, b = 0.004, hw - 0.008
        n = 5
        ws = np.array([rnd.uniform(0.8, 1.25) for _ in range(n)])
        xs = a + np.concatenate(([0.0], np.cumsum(ws))) * (b - a) / ws.sum()
        for xa, xb in zip(xs[:-1], xs[1:]):
            ua, ub = sorted((side * xa, side * xb))

            def P(S, T, ua=ua, ub=ub):
                u = ua + 0.0015 + S * (ub - ua - 0.003)
                zt = o.top(u, 0.012)
                return u, 0.018 + T * (zt - 0.018)
            hgt = float(o.top(0.5 * (ua + ub), 0.012))
            V, cav = make_stone(P, ub - ua - 0.003, hgt, rnd, (0.004, 0.004, 0.006, 0.004), res=0.05, face=rnd.uniform(-0.004, 0.003),
                                tilt=(rnd.gauss(0, 0.003), rnd.gauss(0, 0.002)), chip=rnd.uniform(0.5, 1.0), side=0.058, corner_p=0.2, und=0.0025, chip_size=0.007)
            oak.grid(dwall.to3(V[..., 0], V[..., 1], V[..., 2]), (rnd.uniform(0.15, 0.95), 0.35, 1.0), cav, flip=dwall.flip)
    oak.finish("HALL2_Masonry_DoorPlanks", mat_oak("MAT_h2_masonry_oak", (38.0, 38.0, 1.4)), col, stain)

    # strap hinges with spear ends, knuckles, studs
    tx, tw = _smooth_table([0, 0.66, 0.74, 0.79, 0.84, 0.885, 0.93, 0.97, 1.0], [0.036, 0.025, 0.045, 0.058, 0.03, 0.017, 0.04, 0.022, 0.004])
    stud = np.array([(0.0155, 0.0), (0.0150, 0.004), (0.0115, 0.009), (0.006, 0.0125), (0.0, 0.0135)])
    X, Y, Nn = wall.U, Z, wall.N
    icol = (0.5, 0.0, 0.0)

    def studs(u, z, d, size=1.0):
        lathe(iron, dwall.to3(u + rnd.uniform(-0.004, 0.004), z + rnd.uniform(-0.004, 0.004), d), X, Y, Nn,
              stud * np.array([size * rnd.uniform(0.85, 1.15), size * rnd.uniform(0.8, 1.2)]), 8, icol, rot=rnd.uniform(0, 1))
    for side in (1.0, -1.0):
        for zc in (0.34, 1.0, 1.64):
            L = rnd.uniform(1.0, 1.2)
            zc += rnd.uniform(-0.015, 0.015)
            slope = rnd.uniform(-0.012, 0.012)

            def P(S, T, L=L, zc=zc, slope=slope):
                x = S * L
                w = np.interp(S, tx, tw)
                return side * (hw - 0.03 - x), zc + slope * x + (2 * T - 1) * w
            V, cav = make_stone(P, L, 0.07, rnd, (0.002, 0.002, 0.002, 0.002), res=0.018, chip=0.0, side=0.012, und=0.0008)
            iron.grid(dwall.to3(V[..., 0], V[..., 1], V[..., 2] + 0.011), icol, cav * 0.5, flip=dwall.flip)
            for x in np.arange(0.07, L * 0.64, 0.115):
                studs(side * (hw - 0.03 - x), zc + slope * x, 0.011, 0.9)
            studs(side * (hw - 0.03 - 0.79 * L), zc + slope * 0.79 * L, 0.011, 1.0)
            studs(side * (hw - 0.03 - 0.935 * L), zc + slope * 0.935 * L, 0.011, 0.8)
            kn = [(0.0, -0.07), (0.016, -0.068), (0.021, -0.06), (0.021, 0.06), (0.016, 0.068), (0.0, 0.07)]
            lathe(iron, dwall.to3(side * (hw - 0.016), zc, 0.026), X, Nn, Z, kn, 10, icol)
        for zr in (0.68, 1.42 + 0.62):                                   # rows of clench-nail heads through the ledges outside
            for x in np.arange(0.12, hw - 0.1, 0.14):
                if zr < float(o.top(side * x, 0.012)) - 0.08:
                    studs(side * x, zr, 0.004, 1.1)
    # ring handle on the north leaf
    hu, hz = 0.24, 1.08
    lathe(iron, dwall.to3(hu, hz, 0.002), X, Y, Nn, [(0.066, 0.0), (0.066, 0.004), (0.058, 0.0075), (0.032, 0.0075), (0.025, 0.014), (0.013, 0.024), (0.0, 0.026)], 20, icol)
    a = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    rad3 = np.cos(a)[:, None] * X + np.sin(a)[:, None] * (0.985 * Z + 0.17 * Nn)
    cen = dwall.to3(hu, hz - 0.07, 0.03) + 0.074 * rad3
    tube(iron, cen, rad3, np.repeat(np.cross(X, 0.985 * Z + 0.17 * Nn)[None], 40, 0), np.full(40, 0.0095), 8, icol, wrap_i=True)
    # draw-bar staples
    zb = 1.42
    sp = fillet([(-0.006, -0.03), (0.0, -0.03), (0.0, 0.03), (0.009, 0.03), (0.009, -0.03), (0.003, -0.03)], 0.002)[1:-1]
    for su in (-0.72, 0.66, -0.12):
        pts, nrm = poly_frames(fillet([(zb - 0.088, 0.0), (zb - 0.088, 0.128), (zb + 0.088, 0.128), (zb + 0.088, 0.0)], 0.012, 0.3), 0.03)
        fr = (dwall.to3(su, 0.0, 0.0), Z, Nn, X)
        sweep(iron, fr, pts, nrm, sp, rnd, icol, (0.0045, 0.0), wrap=True, wear=(0.0006, 0.0))
    iron.finish("HALL2_Masonry_DoorIron", mat_iron(), col)

    # the draw bar itself: an oak beam across both leaves, its ends housed in the jambs
    bar = MB()
    rp = fillet([(-0.072, -0.052), (0.072, -0.052), (0.072, 0.052), (-0.072, 0.052), (-0.072, -0.052)], 0.009)
    rp = densify(np.concatenate([rp[1:-1], rp[1:2]]), 0.03)[:-1]
    pts = np.stack([np.linspace(-hw - 0.13, hw + 0.13, 70), np.zeros(70)], 1)
    fr = (dwall.to3(0.0, zb, 0.069), wall.U, Z, Nn)
    sweep(bar, fr, pts, np.repeat(np.array([[0.0, 1.0]]), 70, 0), rp, rnd, (0.45, 0.3, 1.0), (0.0, 0.0), wrap=True, caps=(True, True), wear=(0.003, 0.012), freq=14.0)
    bar.finish("HALL2_Masonry_DoorBar", mat_oak("MAT_h2_masonry_oak_bar", (1.4, 38.0, 38.0)), col, stain)


# ------------------------------------------------------------------ build
def build(col, spec):
    rnd = random.Random(SEED)
    X0, X1, Y0, Y1, EAVE, RIDGE, W, T = spec.X0, spec.X1, spec.Y0, spec.Y1, spec.EAVE, spec.RIDGE, spec.W, spec.WALL_T
    stone, mortar = mat_stone(), mat_mortar()

    def stain(Pw):
        x, y, z = Pw[:, 0], Pw[:, 1], Pw[:, 2]
        n1 = fbm(x * 0.7 + 3, y * 0.7 + 9, z * 0.7 + 1, 3)
        h = np.clip((z - 2.2) / (RIDGE - 2.2), 0, 1)
        soot = 0.05 + 0.55 * h ** 1.3
        longw = np.clip((np.abs(y) - (W / 2 - 0.5)) / 0.2, 0, 1)
        xr = (x - X0) % spec.BAY
        dx = np.minimum(xr, spec.BAY - xr)
        up = z - spec.TORCH_Z - 0.15
        wid = 0.05 + 0.085 * np.clip(up, 0, 3)                                   # narrow at the flame, widening upward
        lick = fbm(x * 11 + 2, y * 11 + 7, z * 0.9, 3)                              # vertical tongues of smoke
        wob = (fbm(x * 0.0 + np.floor((x - X0) / spec.BAY + 0.5) * 3.7, y * 0.3, z * 1.3, 2) - 0.5) * 0.14 * np.clip(up, 0, 2)
        plume = np.exp(-((dx + wob) / wid) ** 2) * smooth(0.0, 0.25, up) * (1 - smooth(0.7, 1.75, up)) * np.clip((lick - 0.3) / 0.3, 0.4, 1.3)
        soot = soot + 2.6 * plume * longw
        soot = soot + 0.4 * np.clip((fbm(x * 1.7 + 5, y * 1.7 + 1, z * 1.1 + 8, 3) - 0.47) / 0.18, 0, 1)             # general grime in patches
        soot = soot + 0.4 * np.exp(-(x / 4.2) ** 2) * np.clip((y - (Y1 - 0.6)) / 0.3, 0, 1) * smooth(2.5, 5.0, z)     # smoke that escaped the hood
        soot = np.clip(soot * (0.5 + 1.0 * n1), 0, 1)
        streak = fbm(x * 2.3 + 11, y * 2.3 + 4, z * 0.22, 3)
        damp = np.clip((streak - 0.51) / 0.14, 0, 1) * (0.2 + 0.7 * h) + np.clip(1 - z / 1.1, 0, 1) * (0.25 + 0.9 * n1)
        return soot, np.clip(damp, 0, 1)

    core = MB()
    carve_piers = []
    win = spec.WINDOW
    rough = dict(hw=win["half_w"] + spec.ROUGH, sill=win["sill"] - spec.ROUGH, spring=win["spring"], apex=win["apex"] + spec.ROUGH)
    top_long = lambda u: EAVE                                                                       # noqa: E731
    half = lambda z: (W / 2) * np.clip(1 - (np.asarray(z, float) - EAVE - RAISE) / (RIDGE - EAVE), 0, 1)          # noqa: E731
    top_gable = lambda u: EAVE + RAISE + (RIDGE - EAVE) * (1 - min(abs(u), W / 2) / (W / 2))        # noqa: E731

    # ---- long walls
    for side, tag in ((1, "N"), (-1, "S")):
        wall = Wall(tag, (0.0, Y1 if side > 0 else Y0, 0.0), (1.0, 0.0, 0.0), (0.0, -float(side), 0.0))
        r = random.Random(SEED + 11 * side)
        obs = [Opening(spec.bay_centre(b), rough["hw"], rough["sill"], rough["spring"], rough["apex"], RING_W) for b in spec.WINDOW_BAYS[side]]
        crs = courses(r, [0.0, STR_Z0]) + courses(r, [STR_Z1, rough["spring"], EAVE])
        mbs = [MB() for _ in range(spec.BAYS)]
        pick = lambda uc: mbs[int(min(spec.BAYS - 1, max(0, (uc - X0) // spec.BAY)))]                 # noqa: E731
        stair = spec.STAIR
        low = (lambda uc, z1, side=side: z1 <= STR_Z0 + 1e-6 and not (side < 0 and stair["x_top"] - 0.6 < uc < stair["x_foot"] + 0.6)
               and not (side > 0 and spec.HEARTH["x0"] - 0.3 < uc < spec.HEARTH["x1"] + 0.3))
        lay_wall(wall, r, crs, obs, _const(X0), _const(X1), pick, low)
        if side < 0:                     # plain stones where the string course is left out behind the stair
            lay_wall(wall, r, [(STR_Z0, STR_Z1)], [], _const(stair["x_top"] - 0.14), _const(stair["x_foot"] + 0.14), pick)
        for o in obs:
            arch_ring(wall, pick(o.c), r, o)
        for b, mb in enumerate(mbs):
            mb.finish(f"HALL2_Masonry_{tag}_Bay{b}", stone, col, stain)
        build_core(core, wall, X0, X1, top_long, obs, T)
        piers = [X0 + b * spec.BAY for b in range(1, spec.BAYS) if not (side > 0 and spec.HEARTH["x0"] < X0 + b * spec.BAY < spec.HEARTH["x1"])]
        sc = MB()
        stair_x = X0 + spec.BAY if side < 0 else None                    # the stair climbs past this pier: bracket only
        if side > 0:
            runs = [(X0, spec.HEARTH["x0"], "corner", "butt"), (spec.HEARTH["x1"], X1, "butt", "corner")]
        else:
            runs = [(X0, stair["x_top"] - 0.1, "corner", "return"), (stair["x_foot"] + 0.1, X1, "return", "corner")]
        string_course(sc, wall, runs, [p for p in piers if stair_x is None or abs(p - stair_x) > 1e-6], r)
        sc.finish(f"HALL2_Masonry_{tag}_String", stone, col, stain)
        for i, xb in enumerate(piers):
            pm = MB()
            build_pier(pm, core, wall, xb, random.Random(SEED + 100 * side + i), bracket=(stair_x is not None and abs(xb - stair_x) < 1e-6))
            pm.finish(f"HALL2_Masonry_{tag}_Pier{i}", stone, col, stain)

    # ---- gables
    d = spec.DOOR
    door = Opening(0.5 * (d["y0"] + d["y1"]), 0.5 * (d["y1"] - d["y0"]), 0.0, DOOR_SPRING, DOOR_APEX, DOOR_RING, jamb_ring=True)
    for tag, x, nx in (("W", X0, 1.0), ("E", X1, -1.0)):
        wall = Wall(tag, (x, 0.0, 0.0), (0.0, 1.0, 0.0), (nx, 0.0, 0.0))
        r = random.Random(SEED + (3 if tag == "W" else 7))
        obs = [door] if tag == "W" else []
        upper = [STR_Z1] + ([door.top_ext] if tag == "W" else []) + [EAVE + RAISE]
        crs = courses(r, [0.0, STR_Z0]) + courses(r, upper) + [c for c in courses(r, [EAVE + RAISE, RIDGE + RAISE]) if float(half(c[0])) > 0.2]
        mbs = [MB(), MB(), MB()]
        pick = lambda uc: mbs[0 if uc < -W / 6 else 1 if uc < W / 6 else 2]                          # noqa: E731
        lay_wall(wall, r, crs, obs, lambda z: -half(z), lambda z: half(z), pick)
        for i, mb in enumerate(mbs):
            mb.finish(f"HALL2_Masonry_{tag}_Gable{i}", stone, col, stain)
        hole = [Opening(door.c, door.hw + 0.05, 0.0, DOOR_SPRING, DOOR_APEX + 0.05, 0.0)] if tag == "W" else []
        build_core(core, wall, Y0, Y1, top_gable, hole, T, gable=True)
        sc = MB()
        if tag == "W":
            se = float(door.ext(0.5 * (STR_Z0 + STR_Z1), 99.0)) - JOINT / 2 - 0.004
            runs = [(Y0, door.c - se, "corner", "butt"), (door.c + se, Y1, "butt", "corner")]
        else:
            runs = [(Y0, Y1, "corner", "corner")]
        string_course(sc, wall, runs, [], r)
        if tag == "W":
            door_surround(sc, wall, door, [c[1] for c in crs if c[1] < DOOR_SPRING], r)
            us = np.linspace(-door.hw - 0.08, door.hw + 0.08, 41)
            plug = [(us[0], 0.0)] + [(u, float(door.top(u * door.hw / (door.hw + 0.08))) + 0.08) for u in us] + [(us[-1], 0.0)]
            core.ngon([wall.to3(u, z, -0.44) for u, z in plug])
            build_door(col, wall, door, r, stain)
        sc.finish(f"HALL2_Masonry_{tag}_Mouldings", stone, col, stain)
    core.finish("HALL2_Masonry_Core", mortar, col)
