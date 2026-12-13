"""setkit.landscape: crags, ground, tracks, plants, trees, mist and night skies for exterior sets.

Everything scattered is instanced (scatter_at: one hidden carrier quad per copy), so a forest costs a few hundred
thousand real triangles. Materials are MAT_sk_land_*; set_wet(k) turns all of them (and setkit.castle's) from dry to
rain-wet. Builds are deterministic and never touch the scene or the render settings.
"""
import math

import bpy
import numpy as np

from . import core

UP = np.array((0.0, 0.0, 1.0))


def _M():
    return core.src("masonry")


def fbm(x, y, z=0.0, octaves=3):
    """Value noise 0..1 (mean 0.5) on arrays."""
    return _M().fbm(x, y, z, octaves)


def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def rand(i, j=0.0, k=0.0):
    """A repeatable 0..1 number for integer cells (arrays welcome)."""
    v = np.sin(np.asarray(i, float) * 127.1 + np.asarray(j, float) * 311.7 + np.asarray(k, float) * 74.7 + 1.3) * 43758.5453
    return v - np.floor(v)


def unit_rows(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def mesh(col, name, V, F, mat, smooth_shade=True, attr=None, link=True):
    """An object from vertices (n, 3) and a face array or a list of face arrays (quads, tris). attr = (name, (n, 4))."""
    F = [f for f in (F if isinstance(F, (list, tuple)) else [F]) if len(f)]
    me = bpy.data.meshes.new(name)
    V = np.asarray(V, np.float32).reshape(-1, 3)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    loops = np.concatenate([np.asarray(f, np.int32).ravel() for f in F])
    sizes = np.concatenate([np.full(len(f), np.shape(f)[1], np.int32) for f in F])
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops)
    me.polygons.add(len(sizes))
    me.polygons.foreach_set("loop_start", np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int32))
    me.update(calc_edges=True)
    if smooth_shade:
        me.shade_smooth()
    else:
        me.shade_flat()                                                      # a new mesh is smooth unless told otherwise
    if attr is not None:
        me.color_attributes.new(attr[0], "FLOAT_COLOR", "POINT").data.foreach_set("color", np.asarray(attr[1], np.float32).ravel())
    me.materials.append(mat)
    return core.link(col, name, me) if link else me


def scatter_at(col, name, me, P, up=None, angle=None, scale=None, seed=1):
    """Draws mesh `me` (unit scale, z up, about its origin) at points P, its z along `up` (n, 3), turned and scaled."""
    P = np.asarray(P, float).reshape(-1, 3)
    n = len(P)
    if not n:
        return []
    rs = np.random.default_rng(seed)
    up = np.tile(UP, (n, 1)) if up is None else unit_rows(np.broadcast_to(np.asarray(up, float), (n, 3)))
    ang = rs.uniform(0, 2 * np.pi, n) if angle is None else np.broadcast_to(np.asarray(angle, float), (n,))
    s = np.broadcast_to(np.asarray(1.0 if scale is None else scale, float), (n,))
    ref = np.where(np.abs(up[:, 2:3]) < 0.95, UP, np.array((1.0, 0.0, 0.0)))
    a = np.where(np.abs(up[:, 2:3]) < 0.95, np.cross(ref, up), np.cross(np.cross(up, ref), up) * 1.0)
    a = unit_rows(a)
    b = np.cross(up, a)
    e1 = a * np.cos(ang)[:, None] + b * np.sin(ang)[:, None]
    e2 = np.cross(up, e1)
    h = (s / 2)[:, None]
    Q = np.stack([P - h * e1 - h * e2, P + h * e1 - h * e2, P + h * e1 + h * e2, P - h * e1 + h * e2], 1).reshape(-1, 3)
    par = mesh(col, name, Q, np.arange(4 * n).reshape(n, 4), me.materials[0], False)
    par.instance_type, par.use_instance_faces_scale, par.instance_faces_scale = "FACES", True, 1.0
    par.show_instancer_for_render = par.show_instancer_for_viewport = False
    ch = core.link(col, name + "_piece", me)
    ch.parent = par
    return [par, ch]


# ------------------------------------------------------------------------------------------------ materials
def _mat(key, make):
    name = "MAT_sk_land_" + key
    m = bpy.data.materials.get(name)
    if m is None:
        g = _M()._G(name)
        make(g)
        m = g.m
    return m


def wet_node(g, start=0.8):
    """A value node named WET in a material (driven by set_wet); returns its socket."""
    v = g.nt.nodes.new("ShaderNodeValue")
    v.name = v.label = "WET"
    v.outputs[0].default_value = start
    return v.outputs[0]


def set_wet(k):
    """Rain wetness 0..1 of every landscape and castle material in the file."""
    for m in bpy.data.materials:
        if m.use_nodes and "WET" in m.node_tree.nodes:
            m.node_tree.nodes["WET"].outputs[0].default_value = k


def wet_finish(g, col, rough, wet, puddle=None, gloss=0.3, spec=0.5):
    """Darkens and glosses a colour by the wet value, unevenly; gloss: roughness when soaked. Links base colour and roughness."""
    g.bsdf.inputs["Specular IOR Level"].default_value = spec
    n = g.math("MULTIPLY", wet, g.ramp(g.noise(0.9, 4.0, 0.6), [(0.3, (0.55,) * 3), (0.6, (1.0,) * 3)]))
    g.put(g.bsdf.inputs["Base Color"], g.mix(n, col, g.mix(1.0, col, (0.55, 0.56, 0.58), "MULTIPLY")))
    r = g.math("SUBTRACT", rough, g.math("MULTIPLY", n, rough - gloss))
    g.put(g.bsdf.inputs["Roughness"], r if puddle is None else g.math("SUBTRACT", r, g.math("MULTIPLY", puddle, 0.25), True))


def _up(g):
    s = g.nt.nodes.new("ShaderNodeSeparateXYZ")
    g.nt.links.new(g.nt.nodes.new("ShaderNodeNewGeometry").outputs["Normal"], s.inputs[0])
    return s.outputs[2]


def rock():
    """Banded grey-brown crag rock with lichen, and moss or turf where it lies flat."""
    def make(g):
        mp = g.nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value, mp.inputs["Rotation"].default_value = (0.25, 0.25, 3.2), (0.07, 0.11, 0)
        g.nt.links.new(g.pos, mp.inputs["Vector"])
        band, med, fine = g.noise(1.0, 6.0, 0.65, mp.outputs[0]), g.noise(1.1, 8.0, 0.68), g.noise(14.0, 6.0, 0.7)
        col = g.ramp(band, [(0.3, (0.05, 0.047, 0.045)), (0.48, (0.115, 0.107, 0.097)), (0.6, (0.075, 0.07, 0.068)), (0.75, (0.17, 0.155, 0.135))])
        col = g.mix(1.0, col, g.ramp(med, [(0.3, (0.6, 0.6, 0.62)), (0.7, (1.25, 1.22, 1.15))]), "MULTIPLY")
        col = g.mix(g.ramp(g.noise(3.1, 7.0, 0.75), [(0.6, (0,) * 3), (0.68, (0.6,) * 3)]), col, (0.19, 0.195, 0.165))
        flat = g.math("MULTIPLY", g.ramp(_up(g), [(0.62, (0,) * 3), (0.86, (1,) * 3)]), g.ramp(med, [(0.36, (0,) * 3), (0.5, (1,) * 3)]))
        col = g.mix(flat, col, g.ramp(fine, [(0.3, (0.02, 0.024, 0.01)), (0.7, (0.07, 0.066, 0.03))]))
        wet_finish(g, col, 0.88, wet_node(g), None, 0.4, 0.4)
        g.bump(g.math("ADD", g.math("MULTIPLY", med, 1.6), g.math("ADD", g.math("MULTIPLY", band, 0.8), g.math("MULTIPLY", fine, 0.35))), 1.0, 0.2)
    return _mat("rock", make)


def soil():
    """Ground: dead turf, mud (attribute "h2m" red), bare rock (green), standing damp (blue)."""
    def make(g):
        big, med, fine = g.noise(0.35, 5.0, 0.6), g.noise(3.0, 7.0, 0.7), g.noise(38.0, 5.0, 0.7)
        turf = g.ramp(med, [(0.3, (0.018, 0.02, 0.009)), (0.55, (0.05, 0.048, 0.022)), (0.75, (0.095, 0.08, 0.042))])
        turf = g.mix(g.ramp(big, [(0.42, (0,) * 3), (0.62, (0.7,) * 3)]), turf, (0.055, 0.036, 0.02))
        mud = g.ramp(g.math("ADD", g.math("MULTIPLY", med, 0.6), g.math("MULTIPLY", fine, 0.4)), [(0.3, (0.0062, 0.0054, 0.0046)), (0.7, (0.0185, 0.0155, 0.0128))])
        edge = g.math("ADD", g.R, g.math("MULTIPLY", g.math("SUBTRACT", fine, 0.5), 0.7))
        col = g.mix(g.ramp(edge, [(0.3, (0,) * 3), (0.62, (1,) * 3)]), turf, mud)
        col = g.mix(g.G, col, g.ramp(med, [(0.3, (0.06, 0.057, 0.053)), (0.7, (0.14, 0.13, 0.115))]))
        wet_finish(g, col, 0.93, g.math("MULTIPLY", wet_node(g), g.math("ADD", 0.25, g.math("MULTIPLY", g.R, 0.75))), g.B, 0.4, 0.4)
        g.bump(g.math("ADD", g.math("MULTIPLY", med, 0.8), g.math("ADD", g.math("MULTIPLY", fine, 0.5), g.math("MULTIPLY", g.noise(11.0, 6.0, 0.75), 0.8))), 1.0, 0.045)
    return _mat("soil", make)


def moor():
    """Far hills and the valley floor."""
    def make(g):
        big, med = g.noise(0.012, 6.0, 0.6), g.noise(0.12, 8.0, 0.7)
        col = g.mix(g.ramp(big, [(0.4, (0,) * 3), (0.6, (1,) * 3)]), g.ramp(med, [(0.3, (0.02, 0.022, 0.011)), (0.7, (0.06, 0.052, 0.027))]),
                    g.ramp(med, [(0.3, (0.026, 0.02, 0.017)), (0.7, (0.075, 0.055, 0.045))]))
        col = g.mix(g.ramp(_up(g), [(0.6, (1,) * 3), (0.85, (0,) * 3)]), col, (0.1, 0.095, 0.088))
        wet_finish(g, col, 0.95, g.math("MULTIPLY", wet_node(g), 0.4), None, 0.85, 0.12)
        g.bump(med, 1.0, 1.5)
    return _mat("moor", make)


def plant(key, dark, light, rough=0.6, through=0.25, wetness=0.6):
    """Leaf, needle or stalk colour, different on every instance, letting some light through."""
    def make(g):
        oi = g.nt.nodes.new("ShaderNodeObjectInfo")
        r = g.math("ADD", g.math("MULTIPLY", oi.outputs["Random"], 0.6), g.math("MULTIPLY", g.noise(2.5, 3.0), 0.4))
        wet_finish(g, g.ramp(r, [(0.2, dark), (0.8, light)]), rough, g.math("MULTIPLY", wet_node(g), wetness))
        g.bsdf.inputs["Subsurface Weight"].default_value = 0.0
        if through:
            tr = g.nt.nodes.new("ShaderNodeBsdfTranslucent")
            tr.inputs["Color"].default_value = (*(2.2 * np.array(light)), 1)
            mx = g.nt.nodes.new("ShaderNodeMixShader")
            mx.inputs[0].default_value = through
            g.nt.links.new(g.bsdf.outputs[0], mx.inputs[1])
            g.nt.links.new(tr.outputs[0], mx.inputs[2])
            g.nt.links.new(mx.outputs[0], g.nt.nodes["Material Output"].inputs["Surface"])
    return _mat(key, make)


def bark():
    def make(g):
        mp = g.nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (9.0, 9.0, 1.6)
        g.nt.links.new(g.pos, mp.inputs["Vector"])
        n, f = g.noise(1.0, 8.0, 0.7, mp.outputs[0]), g.noise(22.0, 5.0, 0.7)
        col = g.mix(g.ramp(g.noise(1.6, 5.0, 0.7), [(0.5, (0,) * 3), (0.66, (0.7,) * 3)]), g.ramp(n, [(0.3, (0.018, 0.014, 0.011)), (0.7, (0.085, 0.072, 0.058))]), (0.1, 0.11, 0.085))
        wet_finish(g, col, 0.9, wet_node(g))
        g.bump(g.math("ADD", n, g.math("MULTIPLY", f, 0.3)), 1.0, 0.03)
    return _mat("bark", make)


def water():
    def make(g):
        g.bsdf.inputs["Base Color"].default_value = (0.012, 0.011, 0.009, 1)
        g.bsdf.inputs["Roughness"].default_value = 0.03
        g.bsdf.inputs["IOR"].default_value = 1.33
        g.bump(g.noise(7.0, 3.0, 0.5), 0.12, 0.01)
    return _mat("water", make)


# ------------------------------------------------------------------------------------------------ land
class Land:
    """What crag(), ground() and hills() return: .objects, and .points() to stand things on it."""

    def __init__(self, objects, V, F):
        self.objects = objects
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        d = V[F[:, 3]]
        n = np.cross(c - a, d - b)
        self.area = 0.5 * np.linalg.norm(n, axis=1)
        self.N = unit_rows(n)
        self.N *= np.where(self.N[:, 2:3] < -0.2, -1, 1)
        self.Q = np.stack([a, b, c, d], 1)

    def points(self, density, up=(0.0, 1.0), where=None, seed=1):
        """Random points, about `density` per square metre, where the surface's upward lean is within `up`, thinned by
        where(x, y, z) -> 0..1. Returns (points, normals)."""
        rs = np.random.default_rng(seed)
        ok = (self.N[:, 2] >= up[0]) & (self.N[:, 2] <= up[1])
        k = rs.poisson(self.area * density * ok)
        i = np.repeat(np.arange(len(k)), k)
        s, t = rs.random((2, len(i), 1))
        q = self.Q[i]
        P = (q[:, 0] * (1 - s) + q[:, 1] * s) * (1 - t) + (q[:, 3] * (1 - s) + q[:, 2] * s) * t
        N = self.N[i]
        if where is not None and len(P):
            keep = rs.random(len(P)) < where(P[:, 0], P[:, 1], P[:, 2])
            P, N = P[keep], N[keep]
        return P, N


def _resample(poly, du, soften):
    P = np.asarray(poly, float)
    P = np.vstack([P, P[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = int(s[-1] / du)
    t = np.arange(n) * s[-1] / n
    Q = np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)

    def blur(a, w):
        k = np.minimum(np.arange(n), n - np.arange(n)) * s[-1] / n
        g = np.exp(-0.5 * (k / w) ** 2)
        g /= g.sum()
        return np.fft.irfft(np.fft.rfft(a, axis=0) * np.fft.rfft(g)[:, None], n, axis=0)
    Q = blur(Q, soften)
    T = np.roll(Q, -1, 0) - np.roll(Q, 1, 0)
    return Q, unit_rows(blur(np.stack([T[:, 1], -T[:, 0]], 1), soften * 1.6)), t


def crag(col, name, outline, top, bottom, step=0.35, slope=0.32, rough=5.0, strata=(0.5, 2.6), dip=(0.10, 0.05), talus=0.35, soften=1.5, seed=1):
    """The cliffs round a plateau: bedded rock with ledges, undercuts, vertical joints, gullies and a talus foot.
    outline: the plateau edge, anticlockwise [(x, y), ..]. top, bottom: heights, numbers or functions (x, y). slope: how
    much wider the crag gets per metre down; rough: size of its buttresses and gullies; strata: bed thickness range;
    dip: tilt of the beds (per metre of x, y); talus: the lower share that is a scree slope. Returns a Land."""
    top = top if callable(top) else (lambda x, y, v=top: np.full(np.shape(x), float(v)))
    bottom = bottom if callable(bottom) else (lambda x, y, v=bottom: np.full(np.shape(x), float(v)))
    Q, N, t = _resample(outline, step, soften)
    zt = top(Q[:, 0], Q[:, 1])
    zb = bottom(Q[:, 0] + N[:, 0] * 14, Q[:, 1] + N[:, 1] * 14)
    H = np.maximum(zt - zb, 1.0)
    nv = max(8, int(H.max() / step))
    f = np.linspace(0, 1, nv + 1)[None, :]
    dep = f * H[:, None]                                                     # metres below the edge
    x, y = np.broadcast_to(Q[:, :1], dep.shape), np.broadcast_to(Q[:, 1:], dep.shape)
    z = zt[:, None] - dep
    o = 31.7 * seed
    s = z + dip[0] * x + dip[1] * y + 1.6 * (fbm(x * 0.06 + o, y * 0.06, z * 0.03, 3) - 0.5)
    rs = np.random.default_rng(seed)
    beds = s.min() - 3 + np.cumsum(rs.uniform(*strata, int((np.ptp(s) + 8) / strata[0]) + 4) * rs.choice([0.5, 1.0, 1.3], int((np.ptp(s) + 8) / strata[0]) + 4))
    i = np.clip(np.searchsorted(beds, s), 1, len(beds) - 1)
    lo, hi = beds[i - 1], beds[i]
    below_top, above_foot = hi - s, s - lo
    dq = np.clip(dep - below_top + 0.0, 0, None)                              # depth of this bed's top: gives flat ledges and plumb faces
    inner = smooth(0, 5, dep)
    tal = smooth(1 - talus - 0.1, 1 - talus + 0.15, f) if talus else np.zeros_like(f)
    off = slope * (0.35 * dep + 0.65 * dq) * (1 - 0.4 * tal)
    off = off + np.maximum(f - (1 - talus), 0) ** 1.5 * H[:, None] * 1.3
    ang_x, ang_y = x + N[:, :1] * off, y + N[:, 1:] * off
    off = off + rough * 2.2 * (fbm(ang_x * 0.045 + o, ang_y * 0.045, z * 0.018, 4) - 0.5) * inner
    off = off + 1.5 * (rand(i, 3 * seed) - 0.5) * inner * (1 - tal)           # hard and soft beds
    w = 0.9 + 2.6 * rand(i, 7, seed)
    ph = (t[:, None] + 0.12 * dep * (rand(i, 9) - 0.5) + 40 * rand(i, 11) + 0.5 * fbm(x * 0.5, y * 0.5, z * 0.4, 2)) / w
    c = np.floor(ph)
    p = ph - c
    edge = np.minimum(p, 1 - p) * w
    blk = 1.15 * (rand(c, i, seed) - 0.5) + (p - 0.5) * 0.8 * (rand(c, i, seed + 5) - 0.5) * w - 0.3 * np.exp(-(edge / 0.13) ** 2)
    blk = blk - 0.28 * np.exp(-below_top / 0.2) - 0.38 * np.exp(-above_foot / 0.22)
    blk = blk - 0.9 * (rand(c, i, seed + 9) < 0.08)                            # a block has fallen out
    off = off + blk * (1 - 0.85 * tal) * smooth(0.0, 1.0, dep)
    off = off + 0.5 * (fbm(x * 0.9, y * 0.9, z * 0.9 + o, 4) - 0.5) + tal * 2.4 * (fbm(ang_x * 0.3, ang_y * 0.3, z * 0.3, 4) - 0.5)
    X, Y = x + N[:, :1] * off, y + N[:, 1:] * off
    lip = np.array([-3.0, -2.1, -1.4, -0.8, -0.35])[None, :]                   # the bare rim, rising a little out of the turf
    lx, ly = Q[:, :1] + N[:, :1] * lip, Q[:, 1:] + N[:, 1:] * lip
    lz = top(lx, ly) + np.array([-0.9, -0.35, -0.05, 0.12, 0.06])[None, :] + (1.0 * (fbm(lx * 0.5, ly * 0.5, o, 3) - 0.55)) * np.array([1, 1, 1, 0.8, 0.4])[None, :]
    X, Y, Zz = np.hstack([lx, X]), np.hstack([ly, Y]), np.hstack([lz, z])
    nu, m = X.shape
    V = np.stack([X, Y, Zz], -1).reshape(-1, 3)
    a = np.arange(nu)[:, None] * m + np.arange(m - 1)[None, :]
    b = np.roll(np.arange(nu), -1)[:, None] * m + np.arange(m - 1)[None, :]
    F = np.stack([a, a + 1, b + 1, b], -1).reshape(-1, 4)
    ob = mesh(col, name, V, F, rock())
    ob.data.set_sharp_from_angle(angle=math.radians(26))                      # broken edges stay crisp
    return Land([ob], V, F)


class Track:
    """A muddy cart track along a plan path: pass it to ground(tracks=[..]). ruts: half the wheel gauge (0 = footpath)."""

    def __init__(self, path, width=2.6, ruts=0.72, depth=0.12, puddles=6, seed=1, strength=1.0):
        P = np.asarray(path, float)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        t = np.linspace(0, s[-1], max(8, int(s[-1] / 0.5)))
        k = 1.5
        W = np.exp(-0.5 * ((t[:, None] - t[None, :]) / k) ** 2)
        W /= W.sum(1, keepdims=True)
        raw = np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)
        self.P, self.t = W @ raw, t
        self.width, self.ruts, self.depth, self.k, self.seed = width, ruts, depth, strength, seed
        rs = np.random.default_rng(seed)
        self.pools = []
        for q in rs.uniform(0.04, 0.96, puddles):
            j = int(q * (len(t) - 2))
            T = core.unit(self.P[j + 1] - self.P[j])
            o = (rs.choice([-1, 1]) * ruts if ruts else 0) + rs.normal(0, 0.12)
            self.pools.append((*(self.P[j] + o * np.array((-T[1], T[0]))), rs.uniform(0.35, 0.85), math.atan2(T[1], T[0]), rs.uniform(1.4, 2.6)))

    def local(self, x, y):
        """(distance along, signed offset) of points."""
        sh = np.shape(x)
        x, y = np.ravel(x), np.ravel(y)
        s, d, best = np.zeros(len(x)), np.full(len(x), 1e9), np.full(len(x), 1e18)
        for k in range(len(self.P) - 1):
            a, b = self.P[k], self.P[k + 1]
            e = b - a
            L = float(np.hypot(*e))
            near = (np.abs(x - a[0]) < self.width * 2 + 1.5) & (np.abs(y - a[1]) < self.width * 2 + 1.5)
            if not near.any():
                continue
            q = np.clip(((x[near] - a[0]) * e[0] + (y[near] - a[1]) * e[1]) / L ** 2, 0, 1)
            dx, dy = x[near] - a[0] - q * e[0], y[near] - a[1] - q * e[1]
            r = dx * dx + dy * dy
            w = np.flatnonzero(near)
            m = r < best[w]
            best[w[m]], s[w[m]] = r[m], self.t[k] + q[m] * L
            d[w[m]] = np.sign(e[0] * dy[m] - e[1] * dx[m]) * np.sqrt(r[m])
        return s.reshape(sh), d.reshape(sh)

    def cut(self, x, y):
        """(height change, mud 0..1, damp 0..1) of the track at points."""
        s, d = self.local(x, y)
        wob = 0.35 * (fbm(s * 0.35, 3.0 + self.seed, 0, 3) - 0.5)
        half = self.width / 2 * (0.8 + 0.5 * fbm(s * 0.4, 9.0 + self.seed, 0, 2))
        mud = (1 - smooth(half * 0.75, half * 1.35, np.abs(d))) * self.k
        dz = -0.05 * mud
        if self.ruts:
            for g in (-self.ruts, self.ruts):
                for j, amp in ((0.0, 1.0), (0.17, 0.5)):
                    q = np.abs(d - g - wob - j * np.sin(s * 0.21 + g))
                    dep = self.depth * amp * (0.45 + 1.1 * fbm(s * 0.5, g * 3, self.seed + j, 3))
                    dz = dz - dep * np.exp(-(q / 0.10) ** 2.6) + 0.35 * dep * np.exp(-((q - 0.2) / 0.08) ** 2)
        dz = dz + mud * (0.07 * (fbm(x * 2.2, y * 2.2, 5, 3) - 0.5) + 0.05 * (fbm(x * 7, y * 7, 8, 2) - 0.5))
        damp = mud * np.clip(fbm(s * 0.3, d * 0.8, 4, 3) * 1.6 - 0.5, 0, 1)
        for px, py, r, a, long in self.pools:
            u, v = (x - px) * math.cos(a) + (y - py) * math.sin(a), -(x - px) * math.sin(a) + (y - py) * math.cos(a)
            q = (u / (r * long)) ** 2 + (v / r) ** 2
            dz, damp = dz - 0.12 * np.exp(-q * 1.2), np.maximum(damp, np.exp(-q))
        return dz, mud, damp

    def water(self, col, name, height):
        """The standing water: flat sheets that fill the hollows cut(..) left. height: the final ground function."""
        out = []
        for i, (px, py, r, a, long) in enumerate(self.pools):
            q = np.linspace(0, 2 * np.pi, 40, endpoint=False)
            t = np.linspace(0, 1.6, 33)[:, None]

            def ring(k):
                u, v = k * r * long * np.cos(q), k * r * np.sin(q)
                return height(px + u * math.cos(a) - v * math.sin(a), py + u * math.sin(a) + v * math.cos(a))
            Z = ring(t)
            low = float(Z[:4].min())
            z = min(low + 0.07, float(Z.max(0).min()) - 0.004)                     # it cannot stand higher than the lowest place on its rim
            if z < low + 0.012:
                continue
            dry = Z > z
            k = t[np.where(dry.any(0), dry.argmax(0), 32), 0] + 0.04
            u, v = k * r * long * np.cos(q), k * r * np.sin(q)
            V = np.stack([px + u * math.cos(a) - v * math.sin(a), py + u * math.sin(a) + v * math.cos(a), np.full(40, z)], 1)
            out.append(mesh(col, f"{name}_{i}", V, np.arange(40).reshape(1, 40), water(), False))
        return out


def ground(col, name, outline, height, step=0.12, tracks=(), mud=None, bare=None, margin=0.5):
    """A piece of ground over a plan outline. height(x, y): its broad shape; fine lumps and the tracks are added.
    margin: how far the sheet runs past the
    outline (negative = stops short of it, under the rim of a crag). mud, bare: optional functions (x, y) -> 0..1 for muddy and rocky places. Returns a Land with .height(x, y) and .mud(x, y)."""
    P = np.asarray(outline, float)

    def full(x, y):
        z = height(x, y) + 0.10 * (fbm(x * 0.9, y * 0.9, 1, 3) - 0.5) + 0.05 * (fbm(x * 4, y * 4, 2, 2) - 0.5)
        m = np.clip(mud(x, y), 0, 1) if mud else np.zeros(np.shape(x))
        b = np.zeros(np.shape(x))
        for t in tracks:
            dz, tm, td = t.cut(x, y)
            z, m, b = z + dz, np.maximum(m, tm), np.maximum(b, td)
        return z, m, b
    x0, y0 = P.min(0) - abs(margin)
    x1, y1 = P.max(0) + abs(margin)
    gx, gy = np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    keep = (core.inside(P, X, Y) | (core.edge_dist(P, X, Y) < margin)) if margin >= 0 else (core.inside(P, X, Y) & (core.edge_dist(P, X, Y) > -margin))
    n = len(gy)
    a = (np.arange(len(gx) - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()
    F = np.stack([a, a + n, a + n + 1, a + 1], 1)
    F = F[keep.ravel()[F].all(1)]
    used = np.unique(F)
    new = np.zeros(X.size, np.int64)
    new[used] = np.arange(len(used))
    x, y = X.ravel()[used], Y.ravel()[used]
    z, m, b = full(x, y)
    V = np.stack([x, y, z], 1)
    F = new[F]
    A = np.stack([m, bare(x, y) if bare else np.zeros(len(x)), b, np.zeros(len(x))], 1)
    land = Land([mesh(col, name, V, F, soil(), attr=("h2m", A))], V, F)
    land.height = lambda x, y: full(np.asarray(x, float), np.asarray(y, float))[0]
    land.mud = lambda x, y: full(np.asarray(x, float), np.asarray(y, float))[1]
    for i, t in enumerate(tracks):
        land.objects += t.water(col, f"{name}_Water{i}", land.height)
    return land


def hills(col, name, height, centre=(0, 0), r0=40.0, r1=2600.0, around=720, rings=190):
    """Everything from the foot of the crag to the skyline: a ring of land whose grid coarsens with distance.
    height(x, y) -> z. Returns a Land with .height."""
    a = np.linspace(0, 2 * np.pi, around, endpoint=False)
    r = r0 * (r1 / r0) ** np.linspace(0, 1, rings)
    R, A = np.meshgrid(r, a, indexing="ij")
    X, Y = centre[0] + R * np.cos(A), centre[1] + R * np.sin(A)
    V = np.stack([X, Y, height(X, Y)], -1).reshape(-1, 3)
    i = np.arange(rings - 1)[:, None] * around + np.arange(around)[None, :]
    j = np.arange(rings - 1)[:, None] * around + np.roll(np.arange(around), -1)[None, :]
    F = np.stack([i, i + around, j + around, j], -1).reshape(-1, 4)
    land = Land([mesh(col, name, V, F, moor())], V, F)
    land.height = height
    return land


# ------------------------------------------------------------------------------------------------ plants and stones
def tubes(P, R, sides):
    """Vertices and quads of many tubes at once: P (n, s, 3) centre lines, R (n, s) radii."""
    n, s, _ = P.shape
    T = unit_rows(np.gradient(P, axis=1))
    mean = unit_rows(T.mean(1))
    ref = np.where(np.abs(mean[:, 2:3]) < 0.8, UP, np.array((1.0, 0, 0)))
    e1 = unit_rows(np.cross(T, ref[:, None, :]))
    e2 = np.cross(T, e1)
    q = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    V = P[:, :, None, :] + R[:, :, None, None] * (e1[:, :, None, :] * np.cos(q)[None, None, :, None] + e2[:, :, None, :] * np.sin(q)[None, None, :, None])
    i = (np.arange(n)[:, None, None] * s + np.arange(s - 1)[None, :, None]) * sides
    k, k1 = np.arange(sides)[None, None, :], np.roll(np.arange(sides), -1)[None, None, :]
    F = np.stack([i + k, i + k1, i + sides + k1, i + sides + k], -1).reshape(-1, 4)
    return V.reshape(-1, 3), F


def _join(parts):
    V, F, o = [], [], 0
    for v, f in parts:
        V.append(v)
        F.append(np.asarray(f) + o)
        o += len(v)
    return np.concatenate(V), F


def boulder_mesh(name, seed=1, flat=0.7, sub=4, worn=0.0):
    """An angular broken rock about 1 m across (unit scale); worn 1 = a rounded cobble."""
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
    D = np.array([v.co for v in bm.verts])
    F = np.array([[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    rs = np.random.default_rng(seed)
    n = unit_rows(rs.normal(size=(15, 3)))
    d = rs.uniform(0.55 + 0.35 * worn, 1.0, 15)
    r = np.min(np.where(D @ n.T > 0.05, d / np.maximum(D @ n.T, 0.05), 9), 1)
    r = r * (1 + 0.16 * (fbm(D[:, 0] * 3 + seed, D[:, 1] * 3, D[:, 2] * 3, 4) - 0.5))
    V = D * np.minimum(r, 1.25)[:, None] * np.array((0.5, 0.5 * rs.uniform(0.6, 0.95), 0.5 * flat))
    return mesh(None, name, V, F, rock(), True, link=False)


def boulders(col, name, P, size=(0.15, 0.9), up=None, seed=1, kinds=5, sink=0.2, sub=3):
    """Angular stones at points P, many small and a few large, sunk a little. Returns the objects."""
    rs = np.random.default_rng(seed)
    P = np.asarray(P, float).reshape(-1, 3)
    s = size[0] * (size[1] / size[0]) ** (rs.random(len(P)) ** 2.2)
    up = unit_rows((np.tile(UP, (len(P), 1)) if up is None else np.asarray(up)) + rs.normal(0, 0.25, (len(P), 3)))
    P = P + np.array((0, 0, 1.0)) * (s * (0.28 - sink))[:, None]
    out, k = [], rs.integers(0, kinds, len(P))
    for i in range(kinds):
        out += scatter_at(col, f"{name}_{i}", boulder_mesh(f"{name}_mesh{i}", seed * 10 + i, rs.uniform(0.5, 0.9), sub), P[k == i], up[k == i], scale=s[k == i], seed=seed + i)
    return out


def dyke(col, name, path, height, tall=0.95, thick=0.5, gaps=0.45, size=(0.28, 0.6), seed=1):
    """A tumbledown dry-stone wall along a plan path: stacked flat rocks, sunk and gapped, with fallen ones beside it."""
    rs = np.random.default_rng(seed)
    P = np.asarray(path, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    pts = []
    rows = int(tall / 0.17)
    for j in range(rows):
        t = np.arange(0, s[-1], 0.36) + rs.uniform(0, 0.36)
        keep = tall * np.clip(1.35 - gaps * 3.2 * np.clip(fbm(t * 0.28 + seed * 5, 3, 0, 3) - 0.36, 0, 1) * 2, 0, 1) > (j + 0.5) * 0.17
        for side in (-1, 1):
            q = t[keep] + rs.normal(0, 0.05, keep.sum())
            x, y = np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])
            d = side * thick / 2 * (1 - 0.3 * j / rows) + rs.normal(0, 0.03, len(q))
            e = 0.2
            tx, ty = np.interp(q + e, s, P[:, 0]) - x, np.interp(q + e, s, P[:, 1]) - y
            ln = np.maximum(np.hypot(tx, ty), 1e-6)
            x, y = x - ty / ln * d, y + tx / ln * d
            pts.append(np.stack([x, y, height(x, y) + j * 0.17 + 0.02], 1))
    n = int(s[-1] * 1.6)
    q, d = rs.uniform(0, s[-1], n), rs.normal(0, 0.9, n)
    x, y = np.interp(q, s, P[:, 0]) + d * 0.3, np.interp(q, s, P[:, 1]) + d
    pts.append(np.stack([x, y, height(x, y)], 1))
    pts = np.concatenate(pts)
    out, k = [], rs.integers(0, 5, len(pts))
    for i in range(5):
        m = k == i
        out += scatter_at(col, f"{name}_{i}", boulder_mesh(f"{name}_mesh{i}", seed * 10 + i, 0.5, 4, 0.25), pts[m], unit_rows(UP + rs.normal(0, 0.12, (m.sum(), 3))), scale=rs.uniform(*size, m.sum()), seed=seed + i)
    return out


def _blades(rs, n, spread, length, width, lean, wind, segs=3):
    """Curved tapering blades from a tuft base. Returns V, F."""
    a, r = rs.uniform(0, 2 * np.pi, n), spread * np.sqrt(rs.random(n))
    base = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], 1)
    b = a + rs.normal(0, 0.7, n)
    out = np.stack([np.cos(b), np.sin(b), np.zeros(n)], 1) * rs.uniform(0.2, 1.0, n)[:, None] * lean + np.asarray(wind)
    L, side = rs.uniform(*length, n), np.stack([-np.sin(b), np.cos(b), np.zeros(n)], 1)
    t = np.linspace(0, 1, segs + 1)
    C = base[:, None] + L[:, None, None] * (out[:, None] * (t ** 1.8)[None, :, None] + UP * (t - 0.35 * t ** 2.5 * np.linalg.norm(out, axis=1)[:, None])[:, :, None])
    w = width * (1 - t ** 1.5)[None, :, None] + 0.0006
    V = np.stack([C - side[:, None] * w, C + side[:, None] * w], 2).reshape(-1, 3)
    i = (np.arange(n)[:, None] * (segs + 1) + np.arange(segs)[None, :]) * 2
    return V, np.stack([i, i + 1, i + 3, i + 2], -1).reshape(-1, 4)


def grass_mesh(name, seed=1, tall=0.32, n=55, wind=(0.35, 0.1, 0)):
    """A tuft of rank, wind-laid dead grass."""
    rs = np.random.default_rng(seed)
    V, F = _blades(rs, n, 0.10, (tall * 0.4, tall), 0.0032, 0.7, wind)
    return mesh(None, name, V, F, plant("grass", (0.045, 0.045, 0.016), (0.16, 0.125, 0.055), 0.65, 0.3), False, link=False)


def bracken_mesh(name, seed=1, size=0.7, fronds=7):
    """Dead bracken: collapsed rust-brown fronds with separate pinnae."""
    rs = np.random.default_rng(seed)
    V, F, o = [], [], 0
    for k in range(fronds):
        a, L = 2 * np.pi * k / fronds + rs.uniform(-0.4, 0.4), size * rs.uniform(0.6, 1.1)
        t = np.linspace(0, 1, 18)
        d, sd = np.array((math.cos(a), math.sin(a), 0)), np.array((-math.sin(a), math.cos(a), 0))
        C = L * (d * (t ** 1.2)[:, None] * 0.85 + UP * (0.95 * t - 1.05 * t ** 2.1)[:, None] * rs.uniform(0.6, 1.0))
        for s in (-1, 1):
            for j in range(3, 18):
                ln = L * 0.30 * (1.05 - t[j]) * rs.uniform(0.6, 1.1)
                tip = C[j] + s * sd * ln + d * ln * 0.45 - UP * ln * rs.uniform(0.1, 0.6)
                mid = (C[j] + tip) / 2 + UP * 0.02
                w = d * ln * 0.16
                V += [C[j], mid - w, tip, mid + w]
                F.append((o, o + 1, o + 2, o + 3))
                o += 4
        for j in range(17):
            V += [C[j] - sd * 0.004, C[j] + sd * 0.004, C[j + 1] + sd * 0.003, C[j + 1] - sd * 0.003]
            F.append((o, o + 1, o + 2, o + 3))
            o += 4
    return mesh(None, name, np.array(V), np.array(F), plant("bracken", (0.05, 0.024, 0.01), (0.15, 0.075, 0.03), 0.75, 0.25), False, link=False)


def heather_mesh(name, seed=1, size=0.35, n=90):
    """A cushion of woody heather."""
    rs = np.random.default_rng(seed)
    V, F = _blades(rs, n, size * 0.35, (size * 0.5, size), 0.007, 0.9, (0.12, 0.04, 0), 4)
    V = V + 0.02 * (np.stack([fbm(V[:, 0] * 40 + 9 * i, V[:, 1] * 40, V[:, 2] * 40, 2) for i in range(3)], 1) - 0.5)
    return mesh(None, name, V, F, plant("heather", (0.03, 0.02, 0.016), (0.085, 0.05, 0.045), 0.85, 0.1), False, link=False)


def undergrowth(col, name, land, grass=8.0, bracken=0.35, heather=0.5, where=None, up=(0.6, 1.0), seed=1, size=1.0):
    """Grass tufts, dead bracken and heather over a Land (per square metre), in drifts; where(x, y, z) -> 0..1 thins them."""
    out = []
    kinds = (("Grass", grass, 4, lambda n, s: grass_mesh(n, s), (0.6, 1.5), 1.1, 0.0),
             ("Bracken", bracken, 3, lambda n, s: bracken_mesh(n, s), (0.7, 1.5), 0.25, 30.0),
             ("Heather", heather, 3, lambda n, s: heather_mesh(n, s), (0.7, 1.7), 0.22, 60.0))
    for tag, dens, k, make, sc, freq, o in kinds:
        if dens <= 0:
            continue
        P, N = land.points(dens * 2.2, up, lambda x, y, z: np.clip((fbm(x * freq + o, y * freq, 3, 3) - 0.38) * 4, 0.05 if tag == "Grass" else 0, 1) * (where(x, y, z) if where else 1), seed + int(o))
        rs = np.random.default_rng(seed + 5)
        j = rs.integers(0, k, len(P))
        for i in range(k):
            m = j == i
            out += scatter_at(col, f"{name}_{tag}{i}", make(f"{name}_{tag}_mesh{i}", seed * 10 + i), P[m] - UP * 0.015, unit_rows(UP + 0.4 * N[m]),
                              rs.normal(0, 0.9, m.sum()), size * rs.uniform(*sc, m.sum()), seed + i)
    return out


def bare_tree_mesh(name, height=9.0, seed=1, wind=(0.55, 0.2), gnarl=1.0):
    """A leafless storm-bent tree with five orders of branches. wind: the way it has been blown."""
    rs = np.random.default_rng(seed)
    W = np.array((*wind, 0.0))
    P0, D, L, R = np.zeros((1, 3)), np.array([(0.12, 0.05, 1.0)]), np.array([height * 0.62]), np.array([height * 0.036])
    parts = []
    for lev, (segs, sides, kids) in enumerate(((14, 14, 11), (11, 9, 9), (9, 6, 7), (7, 4, 5), (5, 3, 0))):
        n = len(P0)
        P, d = np.zeros((n, segs + 1, 3)), unit_rows(D)
        P[:, 0] = P0
        Ds = [d]
        for s in range(segs):
            t = s / segs
            d = unit_rows(d + gnarl * rs.normal(0, 0.15 + 0.03 * lev, (n, 3)) + W * (0.05 + 0.09 * t) + UP * (0.04 if lev < 2 else -0.02 + 0.05 * rs.random((n, 1))))
            P[:, s + 1] = P[:, s] + d * (L / segs)[:, None]
            Ds.append(d)
        t = np.linspace(0, 1, segs + 1)
        rad = R[:, None] * (1 - t * (0.62 if lev == 0 else 0.8))[None, :]
        if lev == 0:
            rad = rad * (1 + 1.1 * np.exp(-t * 16))[None, :]
        parts.append(tubes(P, np.maximum(rad, 0.0022), sides))
        if not kids:
            break
        q = np.sort((np.arange(kids) + rs.random((n, kids))) / kids, 1) * (0.68 if lev == 0 else 0.84) + (0.32 if lev == 0 else 0.16)
        q[:, -1] = 1.0
        i = np.minimum((q * segs).astype(int), segs - 1)
        fr = q * segs - i
        rows = np.arange(n)[:, None]
        base = P[rows, i] * (1 - fr)[..., None] + P[rows, i + 1] * fr[..., None]
        par = np.stack(Ds, 1)[rows, i]
        side = unit_rows(np.cross(par, rs.normal(size=par.shape)))
        ang = rs.uniform(0.55, 1.15, q.shape)[..., None]
        ang[:, -1] *= 0.35
        D = (par * np.cos(ang) + side * np.sin(ang)).reshape(-1, 3)
        P0 = base.reshape(-1, 3)
        L = (L[:, None] * rs.uniform(0.32, 0.66, q.shape) * (1.15 - 0.45 * q)).ravel()
        R = (R[:, None] * (1 - q * (0.62 if lev == 0 else 0.8)) * rs.uniform(0.45, 0.72, q.shape)).ravel()
        keep = rs.random(len(L)) > (0.08 if lev < 2 else 0.2)
        P0, D, L, R = P0[keep], D[keep], L[keep], R[keep]
    V, F = _join(parts)
    return mesh(None, name, V, F, bark(), True, link=False)


def pine_mesh(name, height=15.0, seed=1, density=1.0):
    """A dark mountain pine: whorls of drooping boughs with side twigs and needles, gaps and dead lower branches."""
    rs = np.random.default_rng(seed)
    t = np.linspace(0, 1, 16)
    bend = np.cumsum(rs.normal(0, 0.05, (16, 2)), 0) * t[:, None]
    trunk = np.stack([bend[:, 0] + 0.25 * t ** 2, bend[:, 1], t * height], 1)
    parts = [tubes(trunk[None], (height * 0.016 * (1 - 0.93 * t) + 0.01)[None], 9)]
    zs, z = [], height * 0.12
    while z < height * 0.985:
        zs += [z] * int(rs.integers(5, 8))
        z += height * rs.uniform(0.022, 0.038) * (1.25 - 0.7 * z / height)
    zs = np.array(zs) + rs.normal(0, 0.08, len(zs))
    q = np.clip(zs / height, 0, 1)
    n = len(zs)
    L = height * (0.21 * (1 - q) ** 0.75 + 0.012) * rs.uniform(0.55, 1.2, n)
    dead = (q < 0.28) & (rs.random(n) < 0.75 - q)
    a = rs.uniform(0, 2 * np.pi, n)
    d, sd = np.stack([np.cos(a), np.sin(a), 0 * a], 1), np.stack([-np.sin(a), np.cos(a), 0 * a], 1)
    s = np.linspace(0, 1, 9)
    droop = (0.62 * (1 - q) ** 0.8 + 0.02 + rs.normal(0, 0.07, n))[:, None]
    C0 = np.stack([np.interp(zs, trunk[:, 2], trunk[:, k]) for k in range(3)], 1)

    def axis(s):
        return C0[:, None] + L[:, None, None] * (d[:, None] * s[None, :, None] + UP * ((0.28 * q[:, None] + 0.10) * s - droop * (1.5 * s ** 1.6 - 0.75 * s ** 3))[:, :, None])
    C = axis(s)
    parts.append(tubes(C, (0.012 + 0.012 * L)[:, None] * (1 - 0.85 * s)[None], 4))
    P0, D, Lt = [], [], []                                                    # side twigs, both sides of every bough
    for i in range(n):
        if dead[i]:
            continue
        m = max(3, int(L[i] / 0.125 * density))
        u = (np.arange(m) + rs.random(m)) / m * 0.86 + 0.12
        for sg in (-1, 1):
            c = np.stack([np.interp(u, s, C[i][:, k]) for k in range(3)], 1)
            P0.append(c)
            D.append(d[i] * 0.75 + sg * sd[i] * rs.uniform(0.6, 1.0, m)[:, None] - UP * rs.uniform(0.15, 0.55, m)[:, None])
            Lt.append((0.16 + 0.34 * L[i] * (1.02 - u) * np.minimum(u * 3, 1)) * rs.uniform(0.6, 1.1, m))
    P0, D, Lt = np.concatenate(P0), unit_rows(np.concatenate(D)), np.concatenate(Lt)
    k = np.linspace(0, 1, 4)
    T = P0[:, None] + Lt[:, None, None] * (D[:, None] * k[None, :, None] - UP * 0.25 * (k ** 2)[None, :, None])
    parts.append(tubes(T, np.full((len(P0), 4), 0.006), 3))
    m = 26                                                                     # needles: thin blades all round each twig
    u = np.tile((np.arange(m) + 0.5) / m, (len(P0), 1)) + rs.uniform(-0.02, 0.02, (len(P0), m))
    base = P0[:, None] + Lt[:, None, None] * (D[:, None] * u[..., None] - UP * 0.25 * (u ** 2)[..., None])
    out = unit_rows(rs.normal(size=base.shape) * np.array((1, 1, 0.6)) + D[:, None] * 0.9)
    ln = rs.uniform(0.10, 0.20, u.shape)[..., None]
    wd = unit_rows(np.cross(out, rs.normal(size=base.shape))) * 0.015
    NV = np.stack([base - wd, base + wd, base + out * ln], 2).reshape(-1, 3)
    V, F = _join(parts + [(NV, np.arange(len(NV)).reshape(-1, 3))])
    me = mesh(None, name, V, F, plant("needles", (0.006, 0.014, 0.008), (0.022, 0.042, 0.02), 0.6, 0.12), False, link=False)
    me.materials.append(bark())
    nb = sum(len(f) for f in F[:2])
    idx = np.zeros(len(me.polygons), np.int32)
    idx[:nb] = 1
    me.polygons.foreach_set("material_index", idx)
    return me


def ivy(col, name, surf, u0, u1, height, density=170.0, stems=9, base=0.0, size=(0.06, 0.13), holes=(), seed=1):
    """Ivy climbing a wall surface (setkit.stone or setkit.castle) from height `base` between u0 and u1: woody stems and
    glossy five-pointed leaves standing off the stone, thin at the edges. holes: stone.opening objects to keep clear."""
    rs = np.random.default_rng(seed)
    lines = []
    for k in range(stems):
        u, z, a, n = rs.uniform(u0, u1), base - 0.1, rs.normal(0, 0.25), int(height * rs.uniform(0.5, 1.0) / 0.16)
        ln = [(u, z)]
        for _ in range(n):
            a = 0.92 * a + rs.normal(0, 0.2)
            u, z = u + 0.16 * math.sin(a), z + 0.16 * math.cos(a)
            ln.append((u, z))
            if rs.random() < 0.09:
                lines.append([(u + j * 0.12 * math.sin(a + 0.9), z + j * 0.12 * math.cos(a + 0.9)) for j in range(int(rs.integers(6, 22)))])
        lines.append(ln)
    out, parts, pts = [], [], []
    for ln in lines:
        L = np.array(ln)
        if len(L) < 4:
            continue
        P = surf.to3(L[:, 0], L[:, 1], np.full(len(L), 0.02))
        parts.append(tubes(P[None], (0.016 * (1 - 0.8 * np.linspace(0, 1, len(L))) + 0.002)[None], 5))
        m = int(len(L) * 0.16 * density * 0.28)
        i = rs.integers(0, len(L), m)
        pts.append(L[i] + rs.normal(0, 0.16, (m, 2)) * (1.2 - 0.7 * i / len(L))[:, None])
    V, F = _join(parts)
    out.append(mesh(col, name + "_Stems", V, F, bark()))
    U = np.concatenate(pts)
    ok = U[:, 1] > base
    for o in holes:
        ok &= ~((np.abs(U[:, 0] - o.c) < o.hw + 0.05) & (U[:, 1] > o.sill) & (U[:, 1] < o.apex))
    U = U[ok]
    P = surf.to3(U[:, 0], U[:, 1], rs.uniform(0.04, 0.17, len(U)))
    e = 0.05
    N = unit_rows(surf.to3(U[:, 0], U[:, 1], np.full(len(U), e)) - surf.to3(U[:, 0], U[:, 1], np.zeros(len(U))))
    q = np.linspace(0, 2 * np.pi, 11)[:-1]
    r = np.array([0.5, 0.27, 0.42, 0.2, 0.3, 0.12, 0.3, 0.2, 0.42, 0.27])
    LV = np.vstack([[(0, 0, 0.03)], np.stack([r * np.sin(q), -r * np.cos(q), -0.12 * np.abs(np.sin(q)) * r * 2], 1)])
    LF = np.array([(0, i + 1, (i + 1) % 10 + 1) for i in range(10)])
    leaf = mesh(None, name + "_leaf", LV, LF, plant("ivy", (0.01, 0.02, 0.007), (0.035, 0.055, 0.018), 0.5, 0.12, 0.5), False, link=False)
    along = np.arctan2(1.0, 0.0) + rs.normal(0, 0.6, len(P))                  # leaves hang point down
    return out + scatter_at(col, name + "_Leaves", leaf, P, unit_rows(N + UP * 0.35 + rs.normal(0, 0.3, N.shape)), along - np.pi / 2, rs.uniform(*size, len(P)) * 1.3, seed)


# ------------------------------------------------------------------------------------------------ air and sky
def mist(col, name, centre, size, density=0.012, floor=0.0, depth=4.0, scale=0.06, seed=1, colour=(0.8, 0.85, 0.92)):
    """A layer of drifting ground mist: thickest at height `floor`, gone `depth` metres above it, torn by noise."""
    m = bpy.data.materials.new(f"MAT_sk_land_mist_{name}")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out, vol, geo, sep = N("ShaderNodeOutputMaterial"), N("ShaderNodeVolumePrincipled"), N("ShaderNodeNewGeometry"), N("ShaderNodeSeparateXYZ")
    noi, mp, rng, mul, th = N("ShaderNodeTexNoise"), N("ShaderNodeMapping"), N("ShaderNodeMapRange"), N("ShaderNodeMath"), N("ShaderNodeMapRange")
    vol.inputs["Color"].default_value, vol.inputs["Anisotropy"].default_value = (*colour, 1), 0.35
    L(geo.outputs["Position"], sep.inputs[0])
    L(geo.outputs["Position"], mp.inputs["Vector"])
    mp.inputs["Scale"].default_value, mp.inputs["Location"].default_value = (scale, scale * 1.6, scale * 4), (seed * 3.1, 0, 0)
    L(mp.outputs[0], noi.inputs["Vector"])
    noi.inputs["Detail"].default_value = 3.0
    th.inputs[1].default_value, th.inputs[2].default_value = 0.38, 0.68
    L(noi.outputs[0], th.inputs[0])
    rng.inputs[1].default_value, rng.inputs[2].default_value = floor, floor + depth
    rng.inputs[3].default_value, rng.inputs[4].default_value = 1.0, 0.0
    rng.interpolation_type = "SMOOTHSTEP"
    L(sep.outputs[2], rng.inputs[0])
    mul.operation = "MULTIPLY"
    L(th.outputs[0], mul.inputs[0])
    L(rng.outputs[0], mul.inputs[1])
    dens = N("ShaderNodeMath")
    dens.operation, dens.name, dens.inputs[1].default_value = "MULTIPLY", "DENSITY", density
    L(mul.outputs[0], dens.inputs[0])
    L(dens.outputs[0], vol.inputs["Density"])
    L(vol.outputs[0], out.inputs["Volume"])
    return [_box(col, name, centre, size, m)]


def haze(col, name, centre, size, density=0.0006, colour=(0.7, 0.8, 0.95)):
    """An even veil of damp air over the whole set: gives distance."""
    m = bpy.data.materials.new(f"MAT_sk_land_haze_{name}")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out, vol = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value, vol.inputs["Anisotropy"].default_value, vol.inputs["Density"].default_value = (*colour, 1), 0.1, density
    nt.links.new(vol.outputs[0], out.inputs["Volume"])
    return [_box(col, name, centre, size, m)]


def _box(col, name, c, s, m):
    V = np.array([(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], float) * np.asarray(s) / 2 + np.asarray(c)
    ob = mesh(col, name, V, np.array([(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]), m, False)
    ob.visible_shadow = False
    ob.display_type = "WIRE"
    return ob


def sky(name, moon=(0, 1, 0.4), moon_size=0.0, glow=1.0, glow_tight=14.0, glow_colour=(0.6, 0.75, 1.0), zenith=(0.004, 0.007, 0.016), horizon=(0.02, 0.028, 0.045),
        cloud_dark=(0.004, 0.005, 0.009), cloud_light=(0.05, 0.065, 0.1), cover=0.5, scale=1.0, band=None, strength=1.0, seed=1, stretch=(1.0, 1.6), moon_strength=6.0):
    """A night or dawn sky world: torn cloud layers lit from behind by a moon or a lightning flash at direction `moon`.
    moon_size: the disc's angular radius in degrees (0 = no disc, only the glow). cover: 0 clear .. 1 overcast.
    band: (colour, height) a lighter strip along the horizon. Returns the world (assign it to scene.world)."""
    w = bpy.data.worlds.new(name)
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new

    def put(s, v):
        if isinstance(v, bpy.types.NodeSocket):
            L(v, s)
        else:
            s.default_value = v

    def m(op, a, b=0.0, c=None, clamp=False):
        n = N("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        put(n.inputs[0], a)
        put(n.inputs[1], b)
        if c is not None:
            put(n.inputs[2], c)
        return n.outputs[0]

    def ease(a, b, x):
        n = N("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        n.inputs[1].default_value, n.inputs[2].default_value = a, b
        put(n.inputs[0], x)
        return n.outputs[0]

    def mix(f, a, b, mode="MIX"):
        n = N("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", mode
        put(n.inputs[0], f)
        put(n.inputs[6], a if isinstance(a, bpy.types.NodeSocket) else (*a, 1))
        put(n.inputs[7], b if isinstance(b, bpy.types.NodeSocket) else (*b, 1))
        return n.outputs[2]
    tc, sp = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ")
    D = tc.outputs["Generated"]
    L(D, sp.inputs[0])
    z = sp.outputs[2]
    den = m("ADD", m("MAXIMUM", z, 0.0), 0.2)

    def layer(freq, detail, dist, o, warp):
        cb, no = N("ShaderNodeCombineXYZ"), N("ShaderNodeTexNoise")
        put(cb.inputs[0], m("MULTIPLY", m("DIVIDE", sp.outputs[0], den), freq * stretch[0]))
        put(cb.inputs[1], m("MULTIPLY", m("DIVIDE", sp.outputs[1], den), freq * stretch[1]))
        cb.inputs[2].default_value = seed * 7.7 + o
        L(cb.outputs[0], no.inputs["Vector"])
        no.inputs["Scale"].default_value, no.inputs["Detail"].default_value, no.inputs["Roughness"].default_value, no.inputs["Distortion"].default_value = 1.0, detail, dist, warp
        return no.outputs[0]
    big, small = layer(0.6 * scale, 10.0, 0.6, 0.0, 0.2), layer(2.0 * scale, 10.0, 0.64, 5.0, 0.35)
    d = m("ADD", m("MULTIPLY", big, 0.72), m("MULTIPLY", small, 0.28))
    c0 = 0.62 - 0.3 * cover
    dens = ease(c0, c0 + 0.16, d)
    thick = ease(c0 + 0.05, c0 + 0.27, d)
    dot = N("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    L(D, dot.inputs[0])
    dot.inputs[1].default_value = tuple(core.unit(moon))
    ca = m("MAXIMUM", dot.outputs["Value"], 0.0)
    halo = m("ADD", m("MULTIPLY", m("POWER", ca, glow_tight * 14), 1.0), m("MULTIPLY", m("POWER", ca, glow_tight), 0.28))
    base = mix(ease(-0.02, 0.45, z), horizon, zenith)
    if band:
        base = mix(m("MULTIPLY", m("SUBTRACT", 1.0, ease(0.0, band[1], z)), 0.9), base, band[0])
    lit = mix(ease(c0 - 0.02, c0 + 0.3, small), cloud_light, cloud_dark)
    cloud = mix(thick, lit, cloud_dark)
    col = mix(m("MULTIPLY", dens, 0.94), base, cloud)
    thin = m("ADD", m("POWER", m("SUBTRACT", 1.0, thick), 1.6), 0.05)                    # the glow comes through the torn edges
    col = mix(1.0, col, mix(m("MULTIPLY", m("MULTIPLY", halo, thin), glow, None, False), (0, 0, 0), glow_colour), "ADD")
    if moon_size:
        disc = ease(math.cos(math.radians(moon_size * 1.04)), math.cos(math.radians(moon_size * 0.97)), dot.outputs["Value"])
        face = mix(ease(0.35, 0.65, layer(9.0, 5.0, 0.6, 2.0, 0.0)), (0.55, 0.56, 0.55), (1.0, 0.98, 0.92))
        k = m("MULTIPLY", disc, m("SUBTRACT", 1.0, m("MULTIPLY", dens, 0.8)))
        col = mix(1.0, col, mix(1.0, face, mix(k, (0, 0, 0), (moon_strength,) * 3), "MULTIPLY"), "ADD")
    for n in nt.nodes:
        if n.bl_idname == "ShaderNodeMix":
            n.clamp_factor = False if n.blend_type == "MIX" and not n.inputs[0].is_linked else n.clamp_factor
    bg, out = N("ShaderNodeBackground"), N("ShaderNodeOutputWorld")
    L(col, bg.inputs[0])
    bg.inputs[1].default_value = strength
    L(bg.outputs[0], out.inputs["Surface"])
    return w
