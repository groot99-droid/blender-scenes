"""millers2 part "linen": the washstand and its things, the clothes over the second chair and on the nails, the rag and the pasted
newspaper in the broken panes, the coat hung as a curtain. The clothes are sewing patterns solved as cloth (setkit.cloth, solved
shapes cached in setkit/cloth_cache); the rest is bevelled joinery and lathe-turned crockery with procedural materials of its own.
Objects start MILLERS2_Linen_, materials MAT_millers2_linen_.
"""
import math

import bpy
import numpy as np

from setkit import cloth as cl, core, mats

PRE, MP = "MILLERS2_Linen_", "MAT_millers2_linen_"
PI = math.pi
Z = np.array([0.0, 0.0, 1.0])


# ======================================================================================================== numerics
def sm(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def herm(x, xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    m = np.gradient(ys, xs)
    x = np.clip(np.asarray(x, float), xs[0], xs[-1])
    i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    h = xs[i + 1] - xs[i]
    t = (x - xs[i]) / h
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * ys[i] + (t ** 3 - 2 * t ** 2 + t) * h * m[i]
            + (-2 * t ** 3 + 3 * t ** 2) * ys[i + 1] + (t ** 3 - t ** 2) * h * m[i + 1])


def vn(p, seed=0):
    """Smooth 3D value noise 0..1; p (..., 3)."""
    p = np.asarray(p, float)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3 - 2 * f)

    def h(dx, dy, dz):
        x, y, z = i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz
        n = (x * 73856093) ^ (y * 19349663) ^ (z * 83492791) ^ (seed * 2654435 + 12345)
        n = (n ^ (n >> 13)) * 1274126177
        n = n ^ (n >> 16)
        return (n & 0xFFFF) / 65535.0
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    c00 = h(0, 0, 0) * (1 - fx) + h(1, 0, 0) * fx
    c10 = h(0, 1, 0) * (1 - fx) + h(1, 1, 0) * fx
    c01 = h(0, 0, 1) * (1 - fx) + h(1, 0, 1) * fx
    c11 = h(0, 1, 1) * (1 - fx) + h(1, 1, 1) * fx
    return (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz


def fbm(p, seed=0, octs=4, gain=0.5):
    tot, amp, norm = 0.0, 1.0, 0.0
    p = np.asarray(p, float)
    for o in range(octs):
        tot = tot + amp * vn(p * (2.0 ** o), seed + 17 * o)
        norm += amp
        amp *= gain
    return tot / norm


# ======================================================================================================== meshes
def uvg(T):
    T = np.asarray(T, float)
    nu, nv = T.shape[:2]
    a = np.linalg.norm(np.diff(T, axis=0), axis=2).mean(axis=1)
    b = np.linalg.norm(np.diff(T, axis=1), axis=2).mean(axis=0)
    u = np.concatenate([[0.0], np.cumsum(a)])
    v = np.concatenate([[0.0], np.cumsum(b)])
    return np.stack([np.repeat(u[:, None], nv, 1), np.repeat(v[None, :], nu, 0)], -1)


class Acc:
    def __init__(self):
        self.v, self.uv, self.f, self.n = [], [], [], 0

    def add(self, V, F, UV=None):
        V = np.asarray(V, float).reshape(-1, 3)
        k, off = len(V), self.n
        self.v.append(V)
        self.uv.append(np.zeros((k, 2)) if UV is None else np.asarray(UV, float).reshape(-1, 2))
        if isinstance(F, np.ndarray):
            self.f.extend((F + off).tolist())
        else:
            self.f.extend([[i + off for i in f] for f in F])
        self.n += k
        return off

    def build(self, col, name, mat, smooth=True, bevel=0.0, seg=2):
        if not self.n or not self.f:
            return None
        V, UV = np.concatenate(self.v), np.concatenate(self.uv)
        me = bpy.data.meshes.new(name)
        me.from_pydata(V.tolist(), [], self.f)
        me.validate()
        me.update()
        if len(me.polygons):
            try:
                me.polygons.foreach_set("use_smooth", np.full(len(me.polygons), bool(smooth)))
            except Exception:
                pass
        uvl = me.uv_layers.new(name="UVMap")
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        uvl.data.foreach_set("uv", UV[lv].ravel())
        me.materials.append(mat)
        ob = core.link(col, name, me)
        if bevel > 0:
            md = ob.modifiers.new("Bevel", "BEVEL")
            md.width, md.segments, md.limit_method = bevel, seg, "ANGLE"
            md.angle_limit = math.radians(40)
        return ob


def _normals(T, closed):
    if closed:
        U = T[:-1]
        du = np.concatenate([(np.roll(U, -1, 0) - np.roll(U, 1, 0)) * 0.5] * 1, 0)
        du = np.concatenate([du, du[:1]], 0)
    else:
        du = np.gradient(T, axis=0)
    dv = np.gradient(T, axis=1)
    return unit(np.cross(du, dv)), du, dv


def _orient(T, uv, closed, toward, away):
    n, du, dv = _normals(T, closed)
    if toward is not None:
        s = (n * np.asarray(toward, float)).sum(-1).mean()
    elif away is not None:
        s = (n * (T - np.asarray(away, float))).sum(-1).mean()
    else:
        s = 1.0
    if s < 0:
        T, uv = T[::-1], uv[::-1]
        n, du, dv = _normals(T, closed)
    return T, uv, n, du, dv


def _quads(nu, nv):
    ii, jj = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
    a = ii * nv + jj
    b = (ii + 1) * nv + jj
    return np.stack([a, b, b + 1, a + 1], -1).reshape(-1, 4)


def surf(acc, T, uv=None, toward=None, away=None, closed=False):
    """One-layer surface from a grid; the winding is made to face `toward` / away from `away` when given."""
    T = np.asarray(T, float)
    uv = uvg(T) if uv is None else np.asarray(uv, float)
    T, uv, n, du, dv = _orient(T, uv, closed, toward, away) if (toward is not None or away is not None) else (T, uv, None, None, None)
    return acc.add(T.reshape(-1, 3), _quads(*T.shape[:2]), uv.reshape(-1, 2))


def shell(acc, T, thick=0.005, uv=None, toward=None, away=None, closed=False, rim=0.4):
    """A two-layer cloth: the top layer is the grid (facing `toward` / away from `away`), the bottom layer is `thick` below it,
    the open edges are closed by a rounded roll. closed=True: the first grid axis is a ring whose last row repeats the first."""
    T = np.asarray(T, float)
    uv = uvg(T) if uv is None else np.asarray(uv, float)
    T, uv, n, du, dv = _orient(T, uv, closed, toward, away)
    nu, nv = T.shape[:2]
    th = np.broadcast_to(np.asarray(thick, float), (nu, nv))
    B = T - n * th[..., None]
    N = nu * nv
    Tf, Bf, UVf, thf = T.reshape(-1, 3), B.reshape(-1, 3), uv.reshape(-1, 2), th.reshape(-1)
    Vs, UVs = [Tf, Bf], [UVf, UVf]
    Ft = _quads(nu, nv)
    F = [Ft, Ft[:, ::-1] + N]
    cnt = [2 * N]
    uo, vo = unit(du), unit(dv)

    def strip(idx, out, rev):
        K = len(idx)
        mid = (Tf[idx] + Bf[idx]) / 2 + out * (rim * thf[idx])[:, None]
        mi = cnt[0] + np.arange(K)
        cnt[0] += K
        Vs.append(mid)
        UVs.append(UVf[idx])
        t0, t1, b0, b1, m0, m1 = idx[:-1], idx[1:], idx[:-1] + N, idx[1:] + N, mi[:-1], mi[1:]
        if rev:
            F.append(np.stack([t0, t1, m1, m0], -1))
            F.append(np.stack([m0, m1, b1, b0], -1))
        else:
            F.append(np.stack([t0, m0, m1, t1], -1))
            F.append(np.stack([m0, b0, b1, m1], -1))
    if not closed:
        strip(np.arange(nv), -uo[0], True)
        strip((nu - 1) * nv + np.arange(nv), uo[-1], False)
    strip(np.arange(nu) * nv, -vo[:, 0], False)
    strip(np.arange(nu) * nv + nv - 1, vo[:, -1], True)
    return acc.add(np.concatenate(Vs), np.concatenate(F), np.concatenate(UVs))


def frame_of(axis):
    e3 = unit(axis)
    e1 = unit(np.cross(e3, Z)) if abs(e3[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    e2 = np.cross(e3, e1)
    return e1, e2, e3


def lathe(acc, prof, origin=(0, 0, 0), axis=(0, 0, 1), sides=40, rot=0.0, disp=None):
    """Surface of revolution from [(radius, height)..] (outer wall bottom to top, over the rim, inner wall down)."""
    prof = np.asarray(prof, float)
    th = np.linspace(0, 2 * PI, sides + 1) + rot
    r, z = prof[:, 0][None, :], prof[:, 1][None, :]
    P = np.stack([r * np.cos(th)[:, None], r * np.sin(th)[:, None], z + 0 * r * th[:, None]], -1)
    if disp is not None:
        P = disp(P)
    e1, e2, e3 = frame_of(axis)
    W = np.asarray(origin, float) + P[..., 0:1] * e1 + P[..., 1:2] * e2 + P[..., 2:3] * e3
    sl = np.cumsum(np.r_[0, np.hypot(np.diff(prof[:, 0]), np.diff(prof[:, 1]))])
    uv = np.stack([np.outer(th, np.maximum(prof[:, 0], 0.01)), np.repeat(sl[None, :], len(th), 0)], -1)
    return surf(acc, W, uv)


def tube(acc, path, radii, sides=8, ref=None, flat=None, caps=True, close_away=True):
    """A round (or flattened) rod along a 3D path; radii scalar or per point; flat=(a, b) scales the two section axes."""
    path = np.asarray(path, float)
    T = np.gradient(path, axis=0)
    T = unit(T)
    r = np.broadcast_to(np.asarray(radii, float), (len(path),))
    rf = ref if ref is not None else (Z if abs(T[len(T) // 2][2]) < 0.9 else np.array([1.0, 0, 0]))
    th = np.linspace(0, 2 * PI, sides + 1)
    rings = []
    for k in range(len(path)):
        a = unit(np.cross(T[k], rf))
        b = np.cross(T[k], a)
        sa, sb = (flat if flat else (1.0, 1.0))
        rings.append(path[k] + r[k] * (np.cos(th)[:, None] * a * sa + np.sin(th)[:, None] * b * sb))
    G = np.stack(rings, 1)               # (sides+1, n, 3)
    surf(acc, G, away=path[None, :, :])
    if caps:
        for k, sgn in ((0, -1.0), (len(path) - 1, 1.0)):
            ring = G[:-1, k]
            c = ring.mean(0)
            nrm = np.cross(ring[1] - ring[0], ring[2] - ring[1])
            ok = np.dot(nrm, T[k] * sgn) > 0
            idx = list(range(len(ring))) if ok else list(range(len(ring)))[::-1]
            acc.add(ring, [idx])


def box(acc, x0, x1, y0, y1, z0, z1):
    V = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    acc.add(V, F)


def obox(acc, c, half, ax, ay, az):
    """Oriented box: centre c, half sizes, axes."""
    c = np.asarray(c, float)
    V = []
    for sz in (-1, 1):
        for (sx, sy) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            V.append(c + sx * half[0] * np.asarray(ax) + sy * half[1] * np.asarray(ay) + sz * half[2] * np.asarray(az))
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    acc.add(V, F)


def prism(acc, pts2, to3, d3, thick):
    """Extrude a 2D outline (CCW in its own plane) by thick along d3; to3(a, b) -> 3D base point."""
    base = np.array([to3(a, b) for a, b in pts2], float)
    d3 = unit(d3) * thick
    top = base + d3
    n = len(base)
    nrm = np.zeros(3)
    for i in range(n):
        p, q = base[i], base[(i + 1) % n]
        nrm += np.array([(p[1] - q[1]) * (p[2] + q[2]), (p[2] - q[2]) * (p[0] + q[0]), (p[0] - q[0]) * (p[1] + q[1])])
    up = np.dot(nrm, d3) > 0                       # outline faces along d3
    F = [list(range(n))[::-1] if up else list(range(n))]            # the base faces away from d3
    F.append([n + i for i in range(n)] if up else [n + i for i in range(n)][::-1])
    for i in range(n):
        j = (i + 1) % n
        F.append([i, j, n + j, n + i] if up else [i, n + i, n + j, j])
    acc.add(np.concatenate([base, top]), F)


def holed_slab(acc, x0, x1, y0, y1, z0, z1, cx, cy, r, n=72, notch=None):
    """A board with a round hole, tops and edges real."""
    ang = np.sort(np.concatenate([np.linspace(0, 2 * PI, n, endpoint=False), [math.atan2(y - cy, x - cx) % (2 * PI) for x in (x0, x1) for y in (y0, y1)]]))
    ang = np.unique(np.round(ang, 9))
    dx, dy = np.cos(ang), np.sin(ang)
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(dx > 1e-9, (x1 - cx) / dx, np.where(dx < -1e-9, (x0 - cx) / dx, np.inf))
        ty = np.where(dy > 1e-9, (y1 - cy) / dy, np.where(dy < -1e-9, (y0 - cy) / dy, np.inf))
    t = np.minimum(tx, ty)
    out = np.stack([cx + t * dx, cy + t * dy], -1)
    inn = np.stack([cx + r * dx, cy + r * dy], -1)
    k = len(ang)
    V = []
    for z in (z0, z1):
        V += [(p[0], p[1], z) for p in out] + [(p[0], p[1], z) for p in inn]
    # indices: bottom out 0..k-1, bottom in k..2k-1, top out 2k.., top in 3k..
    F = []
    for i in range(k):
        j = (i + 1) % k
        bo, bi, to, ti = i, k + i, 2 * k + i, 3 * k + i
        bo1, bi1, to1, ti1 = j, k + j, 2 * k + j, 3 * k + j
        F.append([to, to1, ti1, ti])         # top
        F.append([bo, bi, bi1, bo1])         # bottom
        F.append([bo, bo1, to1, to])         # outer wall
        F.append([bi, ti, ti1, bi1])         # hole wall
    acc.add(V, F)


def fillet(pts, r, n=8):
    pts = np.asarray(pts, float)
    out = [pts[0]]
    for k in range(1, len(pts) - 1):
        p0, p1, p2 = pts[k - 1], pts[k], pts[k + 1]
        d1, d2 = unit(p1 - p0), unit(p2 - p1)
        rr = min(r, 0.45 * np.linalg.norm(p1 - p0), 0.45 * np.linalg.norm(p2 - p1))
        A, B = p1 - d1 * rr, p1 + d2 * rr
        for t in np.linspace(0, 1, n):
            out.append((1 - t) ** 2 * A + 2 * t * (1 - t) * p1 + t ** 2 * B)
    out.append(pts[-1])
    return np.array(out)


def resample(path, ns):
    path = np.asarray(path, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    t = np.linspace(0, s[-1], ns)
    return np.stack([np.interp(t, s, path[:, k]) for k in range(path.shape[1])], 1), t


class Folds:
    """Ridged gathers across a sheet (several scales, warped and modulated so they are not regular) plus fine crinkle; values >= 0
    so the cloth only lifts off its support."""

    def __init__(self, rng, n=5, lo=2.0, hi=7.0):
        self.f = rng.uniform(lo, hi, n)
        self.ph = rng.uniform(0, 2 * PI, n)
        self.c = rng.uniform(-3.0, 3.0, n)
        self.a = rng.uniform(0.5, 1.0, n) * np.linspace(1.0, 0.45, n)
        self.seed = int(rng.integers(1, 9999))

    def __call__(self, U, S, wid, amp, minor=0.0, stretch=1.0):
        U, S = np.broadcast_arrays(np.asarray(U, float), np.asarray(S, float))
        z0 = np.full(U.shape, 0.37)
        Uw = U + 0.22 * (vn(np.stack([U * 1.6, S * 2.5, z0], -1), self.seed) - 0.5)
        tot = np.zeros(U.shape)
        for k, (f, ph, c, a) in enumerate(zip(self.f, self.ph, self.c, self.a)):
            w = 0.5 + 0.5 * np.sin(2 * PI * f * Uw * 0.5 + ph + c * S * 2.0 + 0.8 * np.sin(S * 3.3 + k))
            mod = 0.25 + 1.5 * vn(np.stack([U * 1.3 + 3.1 * k, S * 3.0, z0 + k], -1), self.seed + 5 * k)
            tot = tot + a * w ** 1.7 * mod
        out = amp * tot / self.a.sum() * 1.5
        if np.any(minor):
            out = out + minor * fbm(np.stack([U * wid * 30, S * 30 * stretch, z0], -1), self.seed, 3)
        return out


# ======================================================================================================== materials
class G:
    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.nt = self.m.node_tree
        self.b = self.nt.nodes["Principled BSDF"]

    def n(self, kind, **kw):
        nd = self.nt.nodes.new(kind)
        for k, v in kw.items():
            setattr(nd, k, v)
        return nd

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, sock)
        elif isinstance(v, (tuple, list)):
            v = tuple(v)
            if sock.type == "RGBA" and len(v) == 3:
                v = v + (1.0,)
            sock.default_value = v
        else:
            sock.default_value = v

    def mix(self, fac, a, b, blend="MIX"):
        nd = self.n("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        self.put(nd.inputs[0], fac)
        self.put(nd.inputs[6], a)
        self.put(nd.inputs[7], b)
        return nd.outputs[2]

    def mixf(self, fac, a, b):
        nd = self.n("ShaderNodeMix", data_type="FLOAT")
        self.put(nd.inputs[0], fac)
        self.put(nd.inputs[2], a)
        self.put(nd.inputs[3], b)
        return nd.outputs[0]

    def math(self, op, a, b=None, clamp=False):
        nd = self.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.put(nd.inputs[0], a)
        if b is not None:
            self.put(nd.inputs[1], b)
        return nd.outputs[0]

    def rng(self, v, a, b, c=0.0, d=1.0, smooth=True):
        nd = self.n("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR", clamp=True)
        self.put(nd.inputs["Value"], v)
        self.put(nd.inputs["From Min"], a)
        self.put(nd.inputs["From Max"], b)
        self.put(nd.inputs["To Min"], c)
        self.put(nd.inputs["To Max"], d)
        return nd.outputs[0]

    def ramp(self, fac, stops, interp="LINEAR"):
        nd = self.n("ShaderNodeValToRGB")
        r = nd.color_ramp
        r.interpolation = interp
        els = [r.elements[0], r.elements[1]] if len(stops) > 1 else [r.elements[0]]
        els[0].position = stops[0][0]
        if len(stops) > 1:
            els[1].position = stops[-1][0]
        for p, c in stops[1:-1]:
            els.insert(-1, r.elements.new(p))
        order = [els[0]] + els[1:-1] + ([els[-1]] if len(stops) > 1 else [])
        for e, (p, c) in zip(order, [stops[0]] + stops[1:-1] + ([stops[-1]] if len(stops) > 1 else [])):
            e.position = p
            e.color = tuple(c) + ((1.0,) if len(c) == 3 else ())
        self.put(nd.inputs[0], fac)
        return nd.outputs[0]

    def noise(self, vec, scale, detail=3.0, rough=0.55, dist=0.0):
        nd = self.n("ShaderNodeTexNoise")
        self.put(nd.inputs["Vector"], vec)
        nd.inputs["Scale"].default_value = scale
        nd.inputs["Detail"].default_value = detail
        nd.inputs["Roughness"].default_value = rough
        if dist:
            nd.inputs["Distortion"].default_value = dist
        return nd.outputs["Fac"]

    def wave(self, vec, scale, direction="X", profile="SIN", dist=0.0, detail=0.0, kind="BANDS"):
        nd = self.n("ShaderNodeTexWave", wave_type=kind, bands_direction=direction, wave_profile=profile)
        self.put(nd.inputs["Vector"], vec)
        nd.inputs["Scale"].default_value = scale
        nd.inputs["Distortion"].default_value = dist
        nd.inputs["Detail"].default_value = detail
        return nd.outputs["Fac"]

    def sep(self, vec):
        nd = self.n("ShaderNodeSeparateXYZ")
        self.put(nd.inputs[0], vec)
        return nd.outputs[0], nd.outputs[1], nd.outputs[2]

    def bump(self, height, strength, dist):
        nd = self.n("ShaderNodeBump")
        nd.inputs["Strength"].default_value = strength
        nd.inputs["Distance"].default_value = dist
        self.put(nd.inputs["Height"], height)
        return nd.outputs[0]

    def edge(self, radius=0.003):
        """0 on flats, up to ~1 on rounded edges (needs real bevels or thick rims)."""
        bv = self.n("ShaderNodeBevel")
        bv.inputs["Radius"].default_value = radius
        bv.samples = 6
        geo = self.n("ShaderNodeNewGeometry")
        dt = self.n("ShaderNodeVectorMath", operation="DOT_PRODUCT")
        self.nt.links.new(bv.outputs[0], dt.inputs[0])
        self.nt.links.new(geo.outputs["Normal"], dt.inputs[1])
        return self.rng(self.math("SUBTRACT", 1.0, dt.outputs["Value"]), 0.01, 0.25)

    def ao(self, dist=0.05):
        nd = self.n("ShaderNodeAmbientOcclusion")
        nd.inputs["Distance"].default_value = dist
        nd.samples = 6
        return nd.outputs["Color"]

    def finish(self, col, rough, normal=None, **inp):
        self.put(self.b.inputs["Base Color"], col)
        self.put(self.b.inputs["Roughness"], rough)
        for k, v in inp.items():
            self.put(self.b.inputs[k.replace("_", " ")], v)
        if normal is not None:
            self.nt.links.new(normal, self.b.inputs["Normal"])
        return self.m


def _once(key, make):
    m = bpy.data.materials.get(MP + key)
    return m if m is not None else make()


def cloth_mat(key, col, col2=None, pitch=0.003, bump=0.7, rough=0.9, sheen=0.5, stripes=(), trims=(), mott=0.55, crease=0.55, edge=0.0,
              edge_col=None, grime=0.35, fuzz=0.5, sheen_tint=(0.5, 0.5, 0.5)):
    """Woven or knitted cloth by UV (metres): plain-weave bump, fibre fuzz, mottling, stripes along u/v, trims by v, creases darkened."""
    def make():
        g = G(MP + key)
        tc = g.n("ShaderNodeTexCoord")
        uv, ob = tc.outputs["UV"], tc.outputs["Object"]
        S = 0.628 / (pitch * 1.4)
        bmp = bump * 0.75
        wx = g.wave(uv, S, "X", "SIN", 1.2, 1.0)
        wy = g.wave(uv, S, "Y", "SIN", 1.2, 1.0)
        weave = g.math("MULTIPLY", wx, wy)
        fib = g.noise(uv, 0.7 / pitch * 6.0, 2.0, 0.6)
        big = g.noise(ob, 4.0, 5.0, 0.6)
        h = g.math("ADD", g.math("MULTIPLY", weave, 0.75), g.math("MULTIPLY", fib, 0.5 * fuzz + 0.1))
        h = g.math("ADD", h, g.math("MULTIPLY", big, 0.35))
        nrm = g.bump(h, bmp, 0.0015)
        c2 = col2 if col2 is not None else tuple(min(1.0, c * 1.35 + 0.004) for c in col)
        c = g.mix(g.rng(big, 0.3, 0.75), col, c2)
        for (axis, colr, period, duty) in stripes:
            S2 = 0.628 / period
            w = g.wave(uv, S2, "X" if axis == "u" else "Y", "SIN", 0.15, 0.0)
            t = 0.5 + 0.5 * math.cos(PI * duty)
            c = g.mix(g.rng(w, t - 0.03, t + 0.03), c, colr)
        if trims:
            u, v, _ = g.sep(uv)
            for (v0, v1, colr) in trims:
                m = g.math("MULTIPLY", g.rng(v, v0 - 0.002, v0 + 0.002), g.rng(v, v1 + 0.002, v1 - 0.002))
                c = g.mix(m, c, colr)
        gr = g.noise(ob, 2.6, 5.0, 0.62)
        c = g.mix(g.rng(gr, 0.35, 0.8, 0.0, grime), c, g.mix(0.0, (0.05, 0.04, 0.03), (0.05, 0.04, 0.03)), "MULTIPLY")
        c = g.mix(crease, c, g.ao(0.05), "MULTIPLY")
        if edge > 0:
            lighter = edge_col if edge_col is not None else tuple(min(1.0, x * 1.9 + 0.02) for x in col)
            c = g.mix(g.math("MULTIPLY", g.edge(0.003), edge), c, lighter)
        return g.finish(c, rough, nrm, Sheen_Weight=sheen, Sheen_Roughness=0.5, Sheen_Tint=sheen_tint, Specular_IOR_Level=0.15)
    return _once(key, make)


def paint_mat(key, paint, axis=0, wear=0.0, wood=(0.36, 0.25, 0.14), dirt=0.45, rough=0.55):
    """Distempered or painted deal worn through to bare wood at the edges, in patches and where hands go (object coordinates)."""
    def make():
        g = G(MP + key)
        tc = g.n("ShaderNodeTexCoord")
        ob = tc.outputs["Object"]
        sc = [70.0, 70.0, 70.0]
        sc[axis] = 3.0
        mp = g.n("ShaderNodeMapping")
        g.put(mp.inputs["Vector"], ob)
        mp.inputs["Scale"].default_value = tuple(sc)
        grain = g.noise(mp.outputs[0], 1.0, 4.0, 0.62)
        grain2 = g.noise(mp.outputs[0], 6.0, 2.0, 0.5)
        woodc = g.mix(g.rng(grain, 0.3, 0.7), tuple(x * 0.7 for x in wood), tuple(min(1, x * 1.18) for x in wood))
        woodc = g.mix(g.rng(grain2, 0.45, 0.62, 0.0, 0.5), woodc, (0.1, 0.07, 0.04), "MULTIPLY")
        pn = g.noise(ob, 6.0, 6.0, 0.6)
        ed = g.edge(0.003)
        worn = g.rng(g.math("ADD", g.math("ADD", pn, g.math("MULTIPLY", ed, 0.55)), wear), 0.56, 0.74)
        v = g.noise(ob, 28.0, 3.0)
        pc = g.mix(g.rng(v, 0.3, 0.7), tuple(x * 0.82 for x in paint), tuple(min(1, x * 1.06) for x in paint))
        gr = g.noise(ob, 3.0, 5.0)
        pc = g.mix(g.rng(gr, 0.3, 0.8, 0.0, dirt), pc, (0.1, 0.075, 0.05), "MULTIPLY")
        c = g.mix(worn, pc, woodc)
        c = g.mix(0.5, c, g.ao(0.04), "MULTIPLY")
        h = g.math("ADD", g.math("MULTIPLY", grain, 0.4), g.math("MULTIPLY", worn, 0.6))
        return g.finish(c, g.mixf(worn, rough, 0.7), g.bump(h, 0.6, 0.002), Specular_IOR_Level=0.3)
    return _once(key, make)


def ironstone_mat(key, bands=(), chips=(), body=(0.74, 0.72, 0.62), blue=(0.04, 0.09, 0.3), stain=0.5):
    """Glazed ironstone: cream glaze, hairline crazing, blue lines at world heights, chips showing the grey body."""
    def make():
        g = G(MP + key)
        tc = g.n("ShaderNodeTexCoord")
        ob = tc.outputs["Object"]
        x, y, z = g.sep(ob)
        n1 = g.noise(ob, 4.0, 4.0)
        c = g.mix(g.rng(n1, 0.35, 0.7), tuple(v * 0.9 for v in body), tuple(min(1, v * 1.04) for v in body))
        vor = g.n("ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE")
        g.put(vor.inputs["Vector"], ob)
        vor.inputs["Scale"].default_value = 70.0
        craze = g.rng(vor.outputs["Distance"], 0.0, 0.035, 1.0, 0.0)
        c = g.mix(g.math("MULTIPLY", craze, 0.4), c, (0.42, 0.33, 0.2))
        if bands:
            zz = g.math("ADD", z, g.math("MULTIPLY", g.noise(ob, 120.0, 1.0), 0.0007))
            stops = [(0.0, (0, 0, 0))]
            for (z0, z1) in sorted(bands):
                stops += [(z0 - 0.0008, (0, 0, 0)), (z0, (1, 1, 1)), (z1, (1, 1, 1)), (z1 + 0.0008, (0, 0, 0))]
            ln = g.ramp(zz, stops)
            c = g.mix(g.math("MULTIPLY", ln, 0.85), c, blue)
        st = g.rng(g.noise(ob, 9.0, 4.0), 0.55, 0.85, 0.0, 0.55 * stain)
        c = g.mix(st, c, (0.46, 0.38, 0.24))
        rough = 0.16
        for (cx, cy, cz, cr) in chips:
            d = g.n("ShaderNodeVectorMath", operation="DISTANCE")
            g.put(d.inputs[0], ob)
            d.inputs[1].default_value = (cx, cy, cz)
            m = g.rng(d.outputs["Value"], cr, cr * 0.55)
            c = g.mix(m, c, (0.2, 0.17, 0.13))
        c = g.mix(0.45, c, g.ao(0.03), "MULTIPLY")
        return g.finish(c, rough, g.bump(g.noise(ob, 200.0, 1.0), 0.05, 0.0005), Specular_IOR_Level=0.55, Coat_Weight=0.35, Coat_Roughness=0.04)
    return _once(key, make)


def simple_mat(key, col, rough=0.5, metal=0.0, noise=0.0, **inp):
    def make():
        g = G(MP + key)
        tc = g.n("ShaderNodeTexCoord")
        ob = tc.outputs["Object"]
        c = col
        nrm = None
        if noise:
            n = g.noise(ob, 60.0, 4.0)
            c = g.mix(g.rng(n, 0.3, 0.7), tuple(v * 0.7 for v in col), tuple(min(1, v * 1.2) for v in col))
            nrm = g.bump(n, noise, 0.0008)
        c = g.mix(0.4, c, g.ao(0.03), "MULTIPLY")
        g.b.inputs["Metallic"].default_value = metal
        return g.finish(c, rough, nrm, **inp)
    return _once(key, make)


def mirror_mat():
    def make():
        g = G(MP + "mirror")
        tc = g.n("ShaderNodeTexCoord")
        ob = tc.outputs["Object"]
        sp = g.rng(g.noise(ob, 85.0, 3.0, 0.65), 0.64, 0.72)
        haze = g.noise(ob, 14.0, 4.0)
        blot = g.rng(g.noise(ob, 18.0, 5.0), 0.66, 0.80)
        spot = g.math("MAXIMUM", sp, g.math("MULTIPLY", blot, 0.8), clamp=True)
        c = g.mix(spot, g.mix(g.rng(haze, 0.3, 0.7), (0.62, 0.64, 0.64), (0.44, 0.45, 0.43)), (0.07, 0.05, 0.035))
        g.b.inputs["Metallic"].default_value = 0.0
        g.nt.links.new(g.math("SUBTRACT", 1.0, spot), g.b.inputs["Metallic"])
        return g.finish(c, g.mixf(spot, g.math("ADD", 0.04, g.math("MULTIPLY", haze, 0.18)), 0.55))
    return _once("mirror", make)


def straw_mat():
    def make():
        g = G(MP + "straw")
        tc = g.n("ShaderNodeTexCoord")
        uv, ob = tc.outputs["UV"], tc.outputs["Object"]
        pl = g.wave(uv, 0.628 / 0.0075, "DIAGONAL", "SAW", 0.4, 1.0)
        pl2 = g.wave(uv, 0.628 / 0.0075, "Y", "SAW", 0.3, 1.0)
        fib = g.noise(uv, 900.0, 2.0)
        t = g.math("ADD", g.math("MULTIPLY", pl, 0.6), g.math("MULTIPLY", pl2, 0.4))
        c = g.mix(g.rng(t, 0.2, 0.9), (0.40, 0.28, 0.12), (0.66, 0.50, 0.26))
        c = g.mix(g.rng(g.noise(ob, 7.0, 5.0), 0.35, 0.8, 0.0, 0.55), c, (0.12, 0.09, 0.05), "MULTIPLY")
        h = g.math("ADD", t, g.math("MULTIPLY", fib, 0.4))
        return g.finish(c, 0.55, g.bump(h, 0.9, 0.0012), Specular_IOR_Level=0.4)
    return _once("straw", make)


# ======================================================================================================== chair probe
class ChairCtx:
    def __init__(self, spec):
        (cx, cy), yaw = spec.CHAIRS[1]
        self.c = np.array([cx, cy, 0.0])
        self.ex = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        self.ey = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        self.xs = np.linspace(-0.27, 0.27, 28)
        self.zs = np.arange(0.50, 1.0, 0.03)
        self.seat, self.yf, self.probed = 0.452, 0.205, False
        lean, bow = 0.155, 0.03
        self.front = np.zeros((len(self.xs), len(self.zs)))
        for i, x in enumerate(self.xs):
            e = max(0.0, 1 - (x / 0.215) ** 2) if abs(x) < 0.215 else 0.0
            self.front[i] = -0.168 - (self.zs - 0.45) * lean - bow * e * sm(self.zs, 0.5, 0.86) + 0.0095
        self.top = np.full(len(self.xs), 0.955)
        self.rear = np.array([-0.168 - 0.5 * lean - bow * (max(0.0, 1 - (x / 0.215) ** 2) if abs(x) < 0.215 else 0.0) - 0.0095 for x in self.xs])
        try:
            self._probe()
        except Exception as ex:                                   # the room is not built: keep the nominal chair
            print("LINEN chair probe failed:", ex)

    def W(self, lx, ly, lz):
        lx, ly, lz = np.broadcast_arrays(np.asarray(lx, float), np.asarray(ly, float), np.asarray(lz, float))
        return self.c + lx[..., None] * self.ex + ly[..., None] * self.ey + lz[..., None] * Z

    def V(self, lx, ly, lz):
        """A direction in chair coordinates to world."""
        lx, ly, lz = np.broadcast_arrays(np.asarray(lx, float), np.asarray(ly, float), np.asarray(lz, float))
        return lx[..., None] * self.ex + ly[..., None] * self.ey + lz[..., None] * Z

    def _probe(self):
        pts = []
        for o in bpy.data.objects:
            if o.type == "MESH" and "Chair1" in o.name:
                a = np.empty(len(o.data.vertices) * 3)
                o.data.vertices.foreach_get("co", a)
                M = np.array(o.matrix_world)
                pts.append(a.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
        if not pts:
            return
        P = np.concatenate(pts)
        d = P - self.c
        lx, ly, lz = d @ self.ex, d @ self.ey, P[:, 2]
        m = (lz > 0.42) & (lz < 0.47) & (abs(lx) < 0.2) & (abs(ly) < 0.15)
        if m.sum() > 20:
            self.seat = float(np.percentile(lz[m], 97))
        mf = (lz > 0.40) & (lz < 0.47) & (abs(lx) < 0.17) & (ly > 0.12)
        if mf.sum() > 20:
            self.yf = float(np.percentile(ly[mf], 97))
        mb = (lz > 0.5) & (lz < 1.03) & (ly < 0.0) & (abs(lx) < 0.36)
        X, Y, Zc = lx[mb], ly[mb], lz[mb]
        if len(X) < 50:
            return
        front = np.full_like(self.front, np.nan)
        for i, xc in enumerate(self.xs):
            sel = abs(X - xc) < 0.07
            if sel.sum() < 5:
                continue
            self.top[i] = Zc[sel].max()
            self.rear[i] = Y[sel].min()
            for j, zc in enumerate(self.zs):
                s2 = sel & (abs(Zc - zc) < 0.035)
                if s2.any():
                    front[i, j] = Y[s2].max()
        for i in range(len(self.xs)):
            ok = ~np.isnan(front[i])
            if ok.sum() >= 2:
                front[i] = np.interp(self.zs, self.zs[ok], front[i][ok])
            else:
                front[i] = self.front[i]
        self.front = front
        # the comb is the highest thing: smooth the column tops, never below the real ones
        self.top = np.maximum(self.top, np.convolve(np.pad(self.top, 2, mode="edge"), np.ones(5) / 5, "valid"))
        self.probed = True

    def front_at(self, x, z):
        i = int(np.clip(round((x - self.xs[0]) / (self.xs[1] - self.xs[0])), 0, len(self.xs) - 1))
        return float(np.interp(z, self.zs, self.front[i]))

    def top_at(self, x):
        return float(np.interp(x, self.xs, self.top))

    def rear_at(self, x):
        return float(np.interp(x, self.xs, self.rear))


# ======================================================================================================== washstand
WX0, WX1, WYB, WYF, WTOP = -0.71, 0.01, -1.81, -1.39, 0.76
BASIN = (-0.47, -1.585)
FLOORZ = -0.003


def build_washstand(col, spec):
    px, py, pz, pl = Acc(), Acc(), Acc(), Acc()                  # painted deal: grain along x, y, z; lathe legs
    t0, t1 = WTOP - 0.026, WTOP
    holed_slab(px, WX0, WX1, WYB, WYF, t0, t1, BASIN[0], BASIN[1], 0.153, 72)
    # legs: square blocks under the top, turned below
    lp = [(0.0140, 0.0), (0.0185, 0.006), (0.0195, 0.020), (0.0150, 0.032), (0.0172, 0.060), (0.0165, 0.12), (0.0140, 0.16), (0.0215, 0.172), (0.0130, 0.19),
          (0.0160, 0.30), (0.0185, 0.36), (0.0225, 0.40), (0.0145, 0.425), (0.0230, 0.45), (0.0245, 0.52), (0.0210, 0.58), (0.0235, 0.61), (0.0235, 0.622)]
    legs = [(WX0 + 0.036, WYF - 0.036), (WX1 - 0.036, WYF - 0.036), (WX0 + 0.036, WYB + 0.036), (WX1 - 0.036, WYB + 0.036)]
    for k, (lx, ly) in enumerate(legs):
        prof = [(r, FLOORZ + z) for r, z in lp]
        lathe(pl, prof, (lx, ly, 0), sides=28, rot=0.4 * k)
        box(pz, lx - 0.022, lx + 0.022, ly - 0.022, ly + 0.022, FLOORZ + 0.62, t0 + 0.002)
    # frame rails under the top
    zr0, zr1 = 0.652, t0
    ya, yb = WYF - 0.034, WYF - 0.014
    dl0, dr1 = -0.31, -0.02
    box(px, WX0 + 0.036, dl0, ya, yb, zr0, zr1)                                  # front rail, left of the drawer
    box(px, dr1, WX1 - 0.036, ya, yb, zr0, zr1)
    box(px, dl0 - 0.001, dr1 + 0.001, ya, yb, 0.718, zr1)                        # above the drawer
    box(px, dl0 - 0.001, dr1 + 0.001, ya, yb, zr0, 0.672)                        # below it
    box(px, WX0 + 0.036, WX1 - 0.036, WYB + 0.014, WYB + 0.034, zr0, zr1)        # back rail
    box(py, WX0 + 0.014, WX0 + 0.034, WYB + 0.036, WYF - 0.036, zr0, zr1)        # side rails
    box(py, WX1 - 0.034, WX1 - 0.014, WYB + 0.036, WYF - 0.036, zr0, zr1)
    # drawer: front, box behind it (seen through the gap), knob
    box(px, dl0 + 0.004, dr1 - 0.004, WYF - 0.0345, WYF - 0.0125, 0.675, 0.715)
    box(px, dl0 + 0.012, dr1 - 0.012, WYF - 0.20, WYF - 0.0345, 0.678, 0.700)
    # stretchers and the lower shelf
    zs0, zs1 = 0.150, 0.170
    box(px, WX0 + 0.036, WX1 - 0.036, WYF - 0.046, WYF - 0.026, zs0, zs1)
    box(px, WX0 + 0.036, WX1 - 0.036, WYB + 0.026, WYB + 0.046, zs0, zs1)
    box(py, WX0 + 0.026, WX0 + 0.046, WYB + 0.036, WYF - 0.036, zs0, zs1)
    box(py, WX1 - 0.046, WX1 - 0.026, WYB + 0.036, WYF - 0.036, zs0, zs1)
    xa, xb, ya_, yb_, n = WX0 + 0.010, WX1 - 0.010, WYB + 0.010, WYF - 0.010, 0.062
    sh = [(xa + n, ya_), (xb - n, ya_), (xb - n, ya_ + n), (xb, ya_ + n), (xb, yb_ - n), (xb - n, yb_ - n), (xb - n, yb_), (xa + n, yb_),
          (xa + n, yb_ - n), (xa, yb_ - n), (xa, ya_ + n), (xa + n, ya_ + n)]
    prism(px, sh, lambda a, b: (a, b, zs1), (0, 0, 1), 0.016)
    # splash-back with a shaped crest, and two small returns
    xm = (WX0 + WX1) / 2 + 0.03
    xsamp = np.linspace(WX0, WX1, 70)
    zt = 0.925 + 0.075 * np.clip(1 - ((xsamp - xm) / 0.22) ** 2, 0, 1) ** 1.6 - 0.03 * sm(np.abs(xsamp - xm), 0.30, 0.37)
    zt = zt + 0.006 * np.sin(xsamp * 55) * sm(np.abs(xsamp - xm), 0.05, 0.2) * 0.0
    outline = [(WX0, t1), (WX1, t1)] + [(x, z) for x, z in zip(xsamp[::-1], zt[::-1])]
    prism(px, outline, lambda a, b: (a, WYB, b), (0, 1, 0), 0.018)
    for xe, sg in ((WX0, 1), (WX1 - 0.016, 1)):
        ret = [(WYB + 0.018, t1), (WYB + 0.140, t1), (WYB + 0.140, t1 + 0.030), (WYB + 0.120, t1 + 0.052), (WYB + 0.090, t1 + 0.082),
               (WYB + 0.055, t1 + 0.126), (WYB + 0.018, t1 + 0.158)]
        prism(py, ret, lambda a, b, xe=xe: (xe, a, b), (1, 0, 0), 0.016)
    # towel-rail brackets on the west side
    xr, zr = WX0 - 0.036, 0.700
    for yy in (-1.77, -1.43):
        box(px, xr - 0.014, WX0 + 0.014, yy - 0.009, yy + 0.009, zr - 0.017, zr + 0.017)
    paint = (0.46, 0.50, 0.42)
    mx = paint_mat("paint_x", paint, 0, 0.0)
    my = paint_mat("paint_y", paint, 1, 0.03)
    mz = paint_mat("paint_z", paint, 2, 0.06)
    for acc, nm, m in ((px, "PaintX", mx), (py, "PaintY", my), (pz, "PaintZ", mz)):
        acc.build(col, PRE + "Washstand_" + nm, m, smooth=False, bevel=0.0025, seg=2)
    pl.build(col, PRE + "Washstand_Legs", mz, smooth=True)
    # knob, rail, soap dish, basin, jug
    wood_m = simple_mat("bone", (0.62, 0.55, 0.40), 0.35, noise=0.2)
    kn = Acc()
    lathe(kn, [(0.002, 0.0), (0.006, 0.0), (0.0075, 0.012), (0.0145, 0.019), (0.0165, 0.026), (0.0140, 0.032), (0.0040, 0.0345), (0.0005, 0.0345)],
          (-0.165, WYF - 0.0125, 0.695), axis=(0, 1, 0), sides=20)
    kn.build(col, PRE + "Washstand_Knob", wood_m)
    rod = Acc()
    lathe(rod, [(0.0, -0.205), (0.0150, -0.205), (0.0165, -0.19), (0.0095, -0.18), (0.0110, -0.17), (0.0110, 0.17), (0.0095, 0.18), (0.0165, 0.19), (0.015, 0.205), (0.0, 0.205)],
          (xr, -1.60, zr), axis=(0, 1, 0), sides=18)
    rod.build(col, PRE + "Washstand_Rail", paint_mat("rail", (0.30, 0.22, 0.14), 1, 0.25, rough=0.5), smooth=True)
    # the basin
    cx, cy = BASIN
    chip_a = math.radians(70)
    cp = (cx + 0.162 * math.cos(chip_a), cy + 0.162 * math.sin(chip_a), WTOP + 0.027)

    def chip(P):
        x, y, zq = P[..., 0], P[..., 1], P[..., 2]
        a = np.arctan2(y, x)
        dA = np.abs(((a - chip_a) + PI) % (2 * PI) - PI)
        w = np.exp(-(dA / 0.09) ** 2) * sm(zq, WTOP + 0.016, WTOP + 0.03) * (np.hypot(x, y) > 0.13)
        P = P.copy()
        P[..., 2] = zq - 0.0035 * w
        P[..., 0] = x * (1 - 0.05 * w)
        P[..., 1] = y * (1 - 0.05 * w)
        return P
    bp = [(0.0, 0.625), (0.055, 0.626), (0.09, 0.640), (0.125, 0.670), (0.142, 0.700), (0.1485, 0.745), (0.1515, 0.7585), (0.1535, 0.7610), (0.1685, 0.7620), (0.1725, 0.7685), (0.1735, 0.7775),
          (0.169, 0.7862), (0.1605, 0.7898), (0.1515, 0.7860), (0.1465, 0.7745), (0.1405, 0.740), (0.130, 0.700), (0.105, 0.665), (0.075, 0.640), (0.040, 0.632), (0.0, 0.630)]
    bs = Acc()
    lathe(bs, bp, (cx, cy, 0), sides=96, rot=0.0, disp=lambda P: chip(P))
    bs.build(col, PRE + "Washstand_Basin", ironstone_mat("basin", bands=[(0.7735, 0.7790), (0.7635, 0.7650)], chips=[(cp[0], cp[1], cp[2], 0.018)], stain=0.8))
    # the jug on the lower shelf
    jx, jy, jz = -0.24, -1.62, zs1 + 0.016
    spout = math.radians(90)

    def lip(P):
        x, y, zq = P[..., 0], P[..., 1], P[..., 2]
        a = np.arctan2(y, x)
        dA = np.abs(((a - spout) + PI) % (2 * PI) - PI)
        w = np.exp(-(dA / 0.38) ** 2) * sm(zq, jz + 0.25, jz + 0.275)
        P = P.copy()
        r = np.hypot(x, y)
        k = 1 + 0.38 * w
        P[..., 0], P[..., 1] = x * k, y * k
        P[..., 2] = zq - 0.012 * w
        return P
    h0 = jz
    jp = [(0.0, h0), (0.058, h0 + 0.001), (0.074, h0 + 0.006), (0.0905, h0 + 0.030), (0.0945, h0 + 0.075), (0.0890, h0 + 0.120), (0.0720, h0 + 0.165), (0.0600, h0 + 0.200),
          (0.0575, h0 + 0.235), (0.0600, h0 + 0.262), (0.0675, h0 + 0.274), (0.0650, h0 + 0.2815), (0.0575, h0 + 0.2765), (0.0545, h0 + 0.255), (0.0525, h0 + 0.20),
          (0.0640, h0 + 0.150), (0.0820, h0 + 0.090), (0.0700, h0 + 0.030), (0.0, h0 + 0.014)]
    jg = Acc()
    lathe(jg, jp, (jx, jy, 0), sides=64, disp=lip)
    hp = np.array([(jx + 0.062, jy, jz + 0.235), (jx + 0.118, jy, jz + 0.250), (jx + 0.140, jy, jz + 0.190), (jx + 0.128, jy, jz + 0.120), (jx + 0.092, jy, jz + 0.082)])
    tt = np.linspace(0, 1, 40)
    cs = np.stack([np.interp(tt, np.linspace(0, 1, len(hp)), hp[:, k]) for k in range(3)], 1)
    # smooth the polyline into a handle
    for _ in range(14):
        cs[1:-1] = (cs[:-2] + 2 * cs[1:-1] + cs[2:]) / 4
    tube(jg, cs, 0.0085 * (1 - 0.18 * np.sin(np.linspace(0, PI, 40))), 12, flat=(1.0, 1.25), ref=(0, 1, 0))
    jg.build(col, PRE + "Washstand_Jug", ironstone_mat("jug", bands=[(jz + 0.2005, jz + 0.2055), (jz + 0.0575, jz + 0.0615), (jz + 0.2655, jz + 0.2705)],
                                                      body=(0.76, 0.73, 0.60), blue=(0.05, 0.10, 0.28), stain=0.6))
    # soap dish and a worn, cracked sliver of soap
    sx, sy = -0.165, -1.545
    dp = [(0.0, t1 + 0.004), (0.040, t1 + 0.0042), (0.056, t1 + 0.008), (0.060, t1 + 0.016), (0.0575, t1 + 0.0175), (0.050, t1 + 0.0125), (0.040, t1 + 0.009), (0.0, t1 + 0.0085)]
    dd = Acc()
    lathe(dd, dp, (sx, sy, 0), sides=40)
    dd.build(col, PRE + "Washstand_Dish", ironstone_mat("dish", bands=[(t1 + 0.0128, t1 + 0.0148)]))
    sp = Acc()
    ns_, nt_ = 28, 18
    th = np.linspace(0, 2 * PI, ns_ + 1)
    ph = np.linspace(0, PI, nt_)
    ex_, ey_, ez_ = 0.034, 0.0185, 0.0075
    P = np.zeros((ns_ + 1, nt_, 3))
    for i, a in enumerate(th):
        for j, b in enumerate(ph):
            e = 0.24
            cx_ = np.sign(np.cos(a)) * abs(np.cos(a)) ** e
            sy_ = np.sign(np.sin(a)) * abs(np.sin(a)) ** e
            P[i, j] = (ex_ * cx_ * math.sin(b) ** 0.5, ey_ * sy_ * math.sin(b) ** 0.5, -ez_ * math.cos(b))
    # worn hollow on top and a crack across it
    xk = P[..., 0]
    P[..., 2] = np.where(P[..., 2] > 0, P[..., 2] * (1 - 0.35 * np.exp(-(xk / 0.02) ** 2)) - 0.0012, P[..., 2])
    ck = np.exp(-((xk - 0.006 - 0.15 * P[..., 1]) / 0.0011) ** 2)
    P[..., 2] = P[..., 2] - 0.0035 * ck * (P[..., 2] > 0)
    W = P + np.array([sx + 0.002, sy - 0.001, t1 + 0.0170])
    surf(sp, W, away=np.array([sx + 0.002, sy - 0.001, t1 + 0.0170]))
    sp.build(col, PRE + "Washstand_Soap", simple_mat("soap", (0.55, 0.48, 0.30), 0.35, noise=0.25, Subsurface_Weight=0.25, Subsurface_Radius=(0.5, 0.35, 0.2)))
    # comb of horn
    cb = Acc()
    ang = 0.42
    ca, sa = math.cos(ang), math.sin(ang)
    bx, by = -0.050, -1.440
    ax_, ay_ = np.array([ca, sa, 0.0]), np.array([-sa, ca, 0.0])
    obox(cb, (bx, by, t1 + 0.0035), (0.058, 0.0095, 0.0032), ax_, ay_, Z)
    rng = np.random.default_rng(31)
    for k in range(36):
        u = -0.054 + k * 0.003
        L = 0.021 - (0.0035 if k in (7, 22) else 0.0) - rng.uniform(0, 0.0012)
        obox(cb, np.array([bx, by, t1 + 0.0023]) + ax_ * u - ay_ * (0.0095 + L / 2), (0.00068, L / 2, 0.0021), ax_, ay_, Z)
    cb.build(col, PRE + "Washstand_Comb", simple_mat("horn", (0.20, 0.13, 0.06), 0.35, noise=0.3), smooth=False, bevel=0.0006, seg=1)
    # the small mirror leaning on the splash-back
    mr = Acc()
    lean = math.radians(11)
    bxm, bym = -0.200, WYB + 0.018 + 0.0585
    ux = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, -math.sin(lean), math.cos(lean)])        # leans back towards the wall
    fw = np.array([0.0, math.cos(lean), math.sin(lean)])         # out of the mirror face
    base = np.array([bxm, bym, t1 + 0.002])
    Wd, Hd, Fd = 0.083, 0.115, 0.014
    # frame as four rails
    fr = 0.018
    for (cu, cv, hu, hv) in ((0, -Hd - fr / 2, Wd + fr, fr / 2), (0, Hd + fr / 2, Wd + fr, fr / 2), (-Wd - fr / 2, 0, fr / 2, Hd), (Wd + fr / 2, 0, fr / 2, Hd)):
        obox(mr, base + up * (Hd + fr) + ux * cu + up * cv, (hu, 0.0065, hv), ux, fw, up)
    glass = Acc()
    obox(glass, base + up * (Hd + fr) - fw * 0.0015, (Wd, 0.0025, Hd), ux, fw, up)
    mr.build(col, PRE + "Washstand_MirrorFrame", paint_mat("mirror_frame", (0.10, 0.058, 0.032), 1, -0.25, wood=(0.12, 0.07, 0.04), rough=0.4, dirt=0.6), smooth=False, bevel=0.0018, seg=2)
    glass.build(col, PRE + "Washstand_MirrorGlass", mirror_mat(), smooth=False)
    # the towel over the rail
    towel_on_rail(col, xr, zr)


def towel_on_rail(col, xr, zr):
    rng = np.random.default_rng(41)
    ys = np.linspace(-1.745, -1.455, 40)
    nv = 90
    rr = 0.0115 + 0.0035
    inner_x, outer_x = xr + rr, xr - rr
    zin, zout = zr - 0.215, zr - 0.285
    cols = []
    fo = Folds(rng, 3, 1.5, 3.5)
    Ts, Ns = [], []
    for i, y in enumerate(ys):
        U = (y + 1.60) / 0.145
        zi = zin + 0.0015 * math.sin(i * 0.31)                       # an even hem: the ends are cut on the thread
        zo = zout + 0.0015 * math.sin(i * 0.27 + 1)
        pts = [(inner_x, zi), (inner_x, zr + 0.01), (xr, zr + rr), (outer_x, zr + 0.01), (outer_x, zo)]
        path, s = resample(fillet(pts, 0.014, 10), nv)
        t = np.gradient(path, axis=0)
        t = unit(t)
        nrm = np.stack([t[:, 1], -t[:, 0]], 1)                    # right of travel: outward when travelling up the inner side? check below
        # inner side is travelled upwards: outward is -x ... choose by position relative to the rail centre
        c = np.array([xr, zr])
        sgn = np.sign(((path - c) * nrm).sum(1).mean())
        nrm = nrm * (1 if sgn >= 0 else -1)
        near = np.exp(-(((path[:, 1] - zr) / 0.04) ** 2))
        env = 1 - near
        fold = fo(np.full(nv, U), s, 0.29, 0.009 * env * sm(zr - path[:, 1], 0.0, 0.12), 0.0012 * env)
        # the inner layer may bulge only 0.012 towards the stand
        inner = path[:, 0] > xr
        fold = np.where(inner, np.minimum(fold, 0.006), fold)
        pos = path + nrm * fold[:, None]
        Ts.append(np.stack([pos[:, 0], np.full(nv, y), pos[:, 1]], 1))
        Ns.append(np.stack([nrm[:, 0], np.zeros(nv), nrm[:, 1]], 1))
    T, Nn = np.array(Ts), np.array(Ns)
    uvv = uvg(T)
    acc = Acc()
    shell(acc, T, 0.0042, uvv, toward=Nn, rim=0.45)
    huck = cloth_mat("huckaback", (0.52, 0.49, 0.40), pitch=0.0034, bump=1.0, rough=0.92, sheen=0.25, mott=0.4, crease=0.4,
                     trims=((0.005, 0.014, (0.42, 0.06, 0.05)), (0.022, 0.026, (0.42, 0.06, 0.05))), fuzz=0.8)
    acc.build(col, PRE + "Washstand_Towel", huck)


# ======================================================================================================== the clothes
def threads(key="thread", colour=(0.02, 0.018, 0.016)):
    return cl.plain(MP + key, colour, 0.9, 0.1)


def box_collider(x0, x1, y0, y1, z0, z1):
    V = np.array([np.where([k & 1, k >> 1 & 1, k >> 2 & 1], (x1, y1, z1), (x0, y0, z0)) for k in range(8)], float)
    F = [t for a, b, c, d in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)) for t in ((a, b, c), (a, c, d))]
    return dict(V=V, F=np.array(F), thick=0.002, friction=8.0, push=True, sink=cl.MARGIN)


def build_chair_clothes(col, spec):
    """A dark stuff skirt thrown over the chair back, a striped petticoat let fall on the seat, a fringed shawl dropped on that, one
    stocking over the side: each is solved lying on the ones before it."""
    ch = ChairCtx(spec)
    c, yaw = ch.c, spec.CHAIRS[1][1]
    near = ((c[0] - 0.6, c[1] - 0.6, 0.0), (c[0] + 0.6, c[1] + 0.6, 1.3))
    b = spec.BOX
    hard = [cl.collider("Chair1", near), cl.slab((c[0], c[1], FLOORZ), (0, 0, 1)), cl.slab((-1.838, c[1], 1.0), (1, 0, 0)), cl.slab((c[0], -1.826, 1.0), (0, 1, 0)),
            box_collider(b["x"] - b["w"] / 2, b["x"] + b["w"] / 2, b["y"] - b["d"] / 2, b["y"] + b["d"] / 2, 0.0, b["h"] + 0.02)]
    # the slatted back goes to the solver as one solid panel (cloth threads itself between thin laths), the rest of the chair as it is
    q = hard[0]["V"] - c
    lx, ly, lz = q @ ch.ex, q @ ch.ey, hard[0]["V"][:, 2]
    f = hard[0]["F"]
    slats = ((lz[f] > ch.seat + 0.02) & (lz[f] < 0.91) & (np.abs(lx[f]) < 0.24) & (ly[f] < -0.1)).any(1)
    xb, zb = np.linspace(-0.212, 0.212, 17), np.linspace(ch.seat - 0.01, 0.925, 18)
    face, back = np.zeros((17, 18, 3)), np.zeros((17, 18, 3))
    pool = (lz > 0.5) & (lz < 0.95) & (ly < -0.1)
    for a, x in enumerate(xb):
        for d, z in enumerate(zb):
            m = pool & (np.abs(lx - x) < 0.045) & (np.abs(lz - max(z, 0.52)) < 0.07)
            y1, y0 = (ly[m].max(), ly[m].min()) if m.any() else (-0.2, -0.225)
            face[a, d], back[a, d] = ch.W(x, y1, z), ch.W(x, min(y0, y1 - 0.02), z)
    chair = hard[0]
    hard[0] = {**hard[0], "F": f[~slats]}
    hard.append(cl.panel(face, back - face))
    top = ch.top_at(0.0)
    yb = 0.5 * (ch.front_at(0.0, 0.94) + ch.rear_at(0.0))
    stuff = cl.fabric(MP + "skirt", "serge", (0.034, 0.028, 0.031), (0.060, 0.049, 0.048), stripes=[((0.018, 0.015, 0.019), 0.05, 0.22)], grime=0.5, wear_to=(0.11, 0.09, 0.08))
    sk = cl.over_edge("millers2_skirt", cl.skirt(0.013, length=0.80, waist=0.37, top=0.58, hem=0.80), ch.W(-0.2, yb, top), ch.W(0.2, yb, top), "serge", hard, shift=0.10, skew=0.10, seed=11, crumple=0.5, spread=(17.0, 8.0),
                      crest=lambda v: ch.top_at(float(np.clip(v, -0.2, 0.2))))
    low = [(c[0] - 0.2, c[1] - 0.2, 0.42, 0.16, 0.7)]
    sk.finish(col, PRE + "Chair_Skirt", stuff, inner="hem", hem=0.022, dirt=low, clear=[chair])
    sk.stitches(col, PRE + "Chair_SkirtStitch", [("front.hem", 0.020), ("back.hem", 0.020), ("frontBand.top", 0.004), ("backBand.top", 0.004)], threads())

    def below(*drapes):                                                     # the chair and what lies on it already, as one solid relief
        return [cl.relief([cl.collider("Chair1", near), hard[1]] + [d.as_collider() for d in drapes], (c[0] - 0.48, c[1] - 0.48), (c[0] + 0.48, c[1] + 0.48))] + hard[1:5]

    pet = cl.fabric(MP + "petticoat", "cotton", (0.30, 0.27, 0.215), (0.37, 0.335, 0.27), stripes=[((0.085, 0.095, 0.135), 0.034, 0.30), ((0.20, 0.085, 0.07), 0.034, 0.05, 0.010)], grime=0.6, creases=0.7)
    pt = cl.heap("millers2_petticoat", cl.skirt(0.013, length=0.74, waist=0.34, top=0.50, hem=0.70), ch.W(0.02, 0.02, ch.seat), "cotton", below(sk), yaw=yaw + 0.15, seed=12)
    pt.finish(col, PRE + "Chair_Petticoat", pet, inner="hem", hem=0.016, dirt=[(*ch.W(0.0, 0.2, 0.25), 0.16, 0.6)], clear=[chair, sk.surface()])
    pt.stitches(col, PRE + "Chair_PetticoatStitch", [("front.hem", 0.014), ("back.hem", 0.014)], threads("thread_white", (0.42, 0.38, 0.31)))

    red = cl.fabric(MP + "shawl", "knitted", (0.098, 0.025, 0.021), (0.135, 0.042, 0.030), stripes=[((0.055, 0.018, 0.018), 0.16, 0.14)], checks=[((0.055, 0.018, 0.018), 0.16, 0.14)], grime=0.45)
    sh = cl.heap("millers2_shawl", cl.rect(0.80, 0.80, 0.0135), ch.W(-0.04, 0.09, ch.seat + 0.06), "knitted", below(sk, pt), catch=0.08, hold=("cloth", (0.16, 0.12), 0.04), yaw=yaw + 0.8, seed=13)
    sh.finish(col, PRE + "Chair_Shawl", red, inner="hem", hem=0.0, clear=[chair, pt.surface()])
    sh.fray(col, PRE + "Chair_Fringe", ["cloth.bottom", "cloth.right", "cloth.top", "cloth.left"], red, 0.055, 0.0115, 0.00052, knots=True, seed=13, floor=FLOORZ)

    wool = cl.fabric(MP + "stocking", "knitted", (0.25, 0.23, 0.185), (0.33, 0.30, 0.24), grime=0.9, scale=0.8)
    lying = np.concatenate([pt.P, sh.P])

    def crest(v):                                                          # it lies on whatever is under it at the side of the seat
        d = np.linalg.norm(lying[:, :2] - ch.W(0.15, 0.04 + v, 0.0)[:2], axis=1)
        return max(ch.seat, lying[d < 0.03, 2].max() + 0.004 if (d < 0.03).any() else 0.0)
    st = cl.over_edge("millers2_stocking", cl.stocking(0.009), ch.W(0.15, -0.02, ch.seat), ch.W(0.15, 0.10, ch.seat), "knitted", below(sk, pt, sh),
                      shift=0.16, lift=0.05, seed=14, flipped=True, crest=crest, spread=(60.0, 35.0))
    st.finish(col, PRE + "Chair_Stocking", wool, hem=0.02, dirt=[(*ch.W(0.25, 0.05, 0.03), 0.14, 0.8)], clear=[chair, pt.surface(), sh.surface()])


def tape(col, name, pts, mat, half=0.0045, thick=0.0012):
    """A flat tape along a path, lying on edge where it turns over a nail."""
    path, _ = resample(fillet(pts, 0.010, 8), 40)
    tp = Acc()
    tube(tp, path, half, 8, flat=(1.0, thick / half), ref=(0, 1, 0), caps=True)
    return tp.build(col, name, mat)


def build_coat(col, spec):
    """The man's pilot coat pegged by the nape and both shoulders to a string across the window, to keep the light out."""
    cx, y, zs = -0.69, 1.772, 1.985
    nails = [(-1.62, 1.85, 2.02), (-0.40, 1.85, 2.02)]
    hang = [(-1.62, 2.02), (cx - 0.165, zs + 0.004), (cx, zs - 0.004), (cx + 0.165, zs + 0.004), (-0.40, 2.02)]
    wall = cl.slab((cx, 1.815, 1.4), (0, -1, 0))                            # the face of the window's trim, taken as one flat plane
    pat = cl.coat(0.0155, 0.94)
    sh = lambda s: [("back", (s * 0.165, -0.030), 0.016), ("frontP" if s > 0 else "frontM", (s * 0.165, -0.030), 0.016)]
    pegs = [([("back", (0.0, -0.018), 0.018)], (cx, y, zs - 0.012)), (sh(1), (cx - 0.160, y, zs - 0.006)), (sh(-1), (cx + 0.160, y, zs - 0.006))]
    d = cl.pegged("millers2_coat", pat, pegs, (cx, y - 0.05, zs), (0, -1), "coat", [wall], seed=21)
    wool = cl.fabric(MP + "pilotcoat", "coat", (0.0105, 0.0105, 0.0125), (0.021, 0.020, 0.021), grime=0.55, wear_to=(0.062, 0.057, 0.050), creases=0.3)
    lapel = lambda q: q[:, 1] > -0.40
    d.finish(col, PRE + "Coat_Wool", wool, inner="hem", lined={"frontP": lapel, "frontM": lapel}, hem=0.030, hem_thick=1.35, wear=0.75, damp=[(cx, 1.80, 1.02, 0.17, 0.55), (cx + 0.2, 1.80, 1.10, 0.12, 0.5)], dirt=[(cx - 0.1, 1.76, 1.04, 0.15, 0.6)])
    d.patch(col, PRE + "Coat_Trim", [("frontP", (0.095, 0.255, -0.63, -0.565)), ("frontM", (-0.255, -0.095, -0.63, -0.565)), ("frontM", (-0.20, -0.09, -0.335, -0.31))], wool, 0.0036, 0.007, sag=0.005)
    black = threads()
    d.stitches(col, PRE + "Coat_Stitch", [("frontP.hem", 0.028), ("frontM.hem", 0.028), ("back.hem", 0.028), ("frontP.edge", 0.008), ("frontM.edge", 0.008), ("sleeveFP.cuff", 0.026), ("sleeveFM.cuff", 0.026)], black, 0.007, 0.0045)
    horn = simple_mat("horn_black", (0.020, 0.014, 0.010), 0.30, noise=0.15)
    rows = (-0.40, -0.525, -0.65)
    d.buttons(col, PRE + "Coat_Buttons", [("frontM", (0.055, v)) for v in rows] + [("frontM", (-0.085, v)) for v in rows[:2]], horn, 0.0145, black, seed=3)
    nl = Acc()
    for (x, yn, z) in nails:
        lathe(nl, [(0.0006, 0.0), (0.0022, 0.002), (0.0026, 0.074), (0.0066, 0.0745), (0.0070, 0.0760), (0.0058, 0.0780), (0.0008, 0.0790)], (x, yn, z), axis=(0, -1, 0), sides=10)
    nl.build(col, PRE + "Coat_Nails", mats.wrought_iron())
    xs = np.linspace(-1.62, -0.40, 110)
    z = np.interp(xs, [h[0] for h in hang], [h[1] for h in hang])
    st = Acc()
    tube(st, np.stack([xs, np.full_like(xs, y + 0.001), z], 1), 0.0015, 7, caps=True)
    st.build(col, PRE + "Coat_String", simple_mat("string", (0.20, 0.15, 0.09), 0.9, noise=0.6))
    # three split dolly pegs astride the string, the cloth pinched between their legs
    pg, rng = Acc(), np.random.default_rng(6)
    for px, pz in ((cx - 0.165, zs + 0.004), (cx + 0.004, zs - 0.004), (cx + 0.165, zs + 0.004)):
        lean = rng.uniform(-0.12, 0.12)
        ax = unit(np.array([math.sin(lean), 0.0, math.cos(lean)]))
        o = np.array([px, y, pz])
        for s in (-1, 1):
            legs = [o + ax * v + np.array([0, s * w, 0]) for v, w in ((0.030, 0.0035), (0.008, 0.0065), (-0.020, 0.0085), (-0.046, 0.0095), (-0.060, 0.0120))]
            tube(pg, resample(np.array(legs), 14)[0], np.r_[np.full(11, 0.0046), 0.0042, 0.0036, 0.0026], 10, ref=(1, 0, 0), flat=(1.0, 1.15))
        lathe(pg, [(0.0005, 0.026), (0.0068, 0.027), (0.0074, 0.034), (0.0050, 0.041), (0.0052, 0.044), (0.0076, 0.049), (0.0070, 0.056), (0.0035, 0.0595), (0.0004, 0.060)], o, axis=ax, sides=14)
    pg.build(col, PRE + "Coat_Pegs", simple_mat("pegwood", (0.33, 0.24, 0.14), 0.7, noise=0.4))


def build_jacket(col, spec):
    nx, ny, nz = 0.12, -1.818, 1.72
    near = ((nx - 0.35, -1.9, 0.75), (nx + 0.35, -1.75, 1.85))
    paper = cl.collider("Room_SouthPaper", near)                          # its torn edges stand off the wall
    pat = cl.jacket(0.0115)
    d = cl.on_nail("millers2_jacket", pat, (nx, ny + 0.004, nz), (0, 1), "serge", wall=(nx, -1.838, nz), colliders=[paper], loop=0.034, seed=22, crumple=0.45,
                   over=dict(bend=1.1e-4))                               # a bodice is lined and boned: it hangs limp but keeps some body
    wool = cl.fabric(MP + "jacket", "serge", (0.082, 0.058, 0.038), (0.135, 0.100, 0.066), grime=0.6, wear_to=(0.24, 0.19, 0.13))
    velvet = cl.fabric(MP + "velvet", "velvet", (0.020, 0.0045, 0.0085), (0.034, 0.0085, 0.015), grime=0.4, wear_to=(0.105, 0.065, 0.060), creases=0.2)
    Ls = pat.info["sleeve"]
    trim = {k: velvet for k in ("collarB", "collarP", "collarM")}
    trim.update({f"sleeve{f}{k}": (velvet, lambda q: np.abs(q[:, 0]) > Ls - 0.055) for k in "PM" for f in "FB"})
    d.finish(col, PRE + "Jacket_Wool", wool, inner="hem", hem=0.012, wear=0.8, mat_by=trim, dirt=[(nx, -1.79, 1.22, 0.10, 0.5)])
    d.patch(col, PRE + "Jacket_Trim", [("frontP", (-0.0105, 0.0145, -0.488, -0.075))], velvet, 0.0022, 0.0055, round_=0.002)
    d.buttons(col, PRE + "Jacket_Buttons", [("frontP", (0.028, -v)) for v in np.linspace(0.095, 0.455, 9)], simple_mat("jetbutton", (0.02, 0.018, 0.02), 0.2), 0.0062, None, seed=4)
    d.stitches(col, PRE + "Jacket_Stitch", [("frontP.hem", 0.010), ("frontM.hem", 0.010), ("back.hem", 0.010)], threads("thread_brown", (0.05, 0.035, 0.022)), 0.005, 0.003)
    nlb = Acc()
    for x in (nx, 0.50):
        lathe(nlb, [(0.0006, 0.0), (0.0021, 0.002), (0.0024, 0.034), (0.0066, 0.0345), (0.0070, 0.0360), (0.0058, 0.0378), (0.0008, 0.0388)],
              (x, -1.838, nz), axis=(0, 1, 0), sides=10)
    nlb.build(col, PRE + "Jacket_Nails", mats.wrought_iron())
    a, b = d.at("back", [(-0.014, -0.022)], -1.0)[0][0], d.at("back", [(0.014, -0.022)], -1.0)[0][0]
    tape(col, PRE + "Jacket_Loop", [a, (a[0] * 0.5 + nx * 0.5, ny, nz - 0.012), (nx, ny, nz + 0.0040), (b[0] * 0.5 + nx * 0.5, ny, nz - 0.012), b], wool)
    build_bonnet(col, 0.50, ny, nz)


def build_bonnet(col, nx, ny, nz):
    rng = np.random.default_rng(23)
    hy = ny + 0.10
    hz = nz - 0.155
    nu, nv = 120, 60
    th = np.linspace(0, 2 * PI, nu)
    prof = np.array([(0.0, 0.086), (0.030, 0.0845), (0.060, 0.078), (0.083, 0.062), (0.094, 0.040), (0.098, 0.016), (0.100, 0.0), (0.114, -0.010), (0.138, -0.024), (0.160, -0.040),
                     (0.172, -0.052)])
    tt = np.linspace(0, 1, nv)
    rho = np.interp(tt, np.linspace(0, 1, len(prof)), prof[:, 0])
    zz = np.interp(tt, np.linspace(0, 1, len(prof)), prof[:, 1])
    brim = sm(rho, 0.098, 0.172)
    front = np.exp(-(((th[:, None] - PI / 2 + PI) % (2 * PI) - PI) / 0.95) ** 2)
    k = 1.0 + (0.20 * front - 0.12 * (1 - front)) * brim[None, :] * 1.0
    R = (rho[None, :] * k) * (1 + 0.012 * np.sin(5 * th[:, None] + 1) + 0.018 * np.sin(2 * th[:, None])) * (1 + 0.02 * np.sin(3 * th[:, None] * 2 + rho[None, :] * 40))
    Z_ = zz[None, :] * np.ones((nu, 1)) - 0.045 * brim[None, :] * front * 0.8 + 0.012 * brim[None, :] * (1 - front)
    P = np.stack([R * np.cos(th)[:, None] * 1.0, R * np.sin(th)[:, None] * 1.05, Z_], -1)
    tilt = math.radians(-12)
    c, s = math.cos(tilt), math.sin(tilt)
    Q = np.stack([P[..., 0], P[..., 1] * c - P[..., 2] * s, P[..., 1] * s + P[..., 2] * c], -1)
    Wd = Q + np.array([nx, hy, hz])
    acc = Acc()
    T = Wd
    uv = np.stack([np.repeat((th * 0.11)[:, None], nv, 1), np.repeat((tt * 0.30)[None, :], nu, 0)], -1)
    shell(acc, T, 0.0045, uv, away=np.array([nx, hy, hz - 0.02]), closed=True, rim=0.5)
    acc.build(col, PRE + "Bonnet_Straw", straw_mat())
    # ribbon: a band round the crown with a bow, strings up over the nail
    rb = Acc()
    ang = np.linspace(0, 2 * PI, 100)
    zr_ = np.linspace(0.003, 0.031, 6)
    rcr = np.interp(zr_, prof[:6][::-1, 1], prof[:6][::-1, 0]) + 0.0032
    band = np.stack([rcr[None, :] * np.cos(ang)[:, None], 1.05 * rcr[None, :] * np.sin(ang)[:, None], np.repeat(zr_[None, :], len(ang), 0)], -1)
    band = np.stack([band[..., 0], band[..., 1] * c - band[..., 2] * s, band[..., 1] * s + band[..., 2] * c], -1) + np.array([nx, hy, hz])
    ribc = cloth_mat("ribbon", (0.030, 0.034, 0.060), (0.06, 0.065, 0.10), pitch=0.0012, bump=0.4, rough=0.55, sheen=0.9, crease=0.5, grime=0.5, fuzz=0.3,
                     sheen_tint=(0.4, 0.45, 0.8))
    shell(rb, band, 0.0016, None, away=np.array([nx, hy, hz]), closed=True, rim=0.5)
    # side strings from the band up to the nail
    pts_l = [(nx - 0.100, hy - 0.002, hz + 0.004), (nx - 0.075, ny + 0.060, nz - 0.07), (nx - 0.012, ny, nz - 0.012), (nx, ny, nz + 0.0045),
             (nx + 0.012, ny, nz - 0.012), (nx + 0.075, ny + 0.060, nz - 0.07), (nx + 0.100, hy - 0.002, hz + 0.004)]
    path, s_ = resample(fillet(pts_l, 0.03, 10), 90)
    tg = unit(np.gradient(path, axis=0))
    dn = np.linalg.norm(path - np.array([nx, ny, nz]), axis=1)
    wy = np.exp(-(dn / 0.035) ** 2)[:, None]
    lat = wy * np.array([0.0, 1.0, 0.0]) + (1 - wy) * np.array([1.0, 0.0, 0.0])
    Wv = unit(lat - tg * (tg * lat).sum(1, keepdims=True))
    half = 0.0085
    Tr = np.stack([path - Wv * half, path + Wv * half], 0)
    shell(rb, Tr, 0.0014, None, toward=np.array([0.3, 1.0, 0.2]), rim=0.5)
    # a bow tied at the right-hand side of the band: two loops and two tails
    bc = np.array([nx + 0.1035, hy + 0.012, hz + 0.018])
    for sg in (1, -1):
        loop = [bc + (0.004, 0.0, 0.0), bc + (0.012, sg * 0.022, 0.012), bc + (0.016, sg * 0.046, 0.006), bc + (0.012, sg * 0.030, -0.014), bc + (0.004, 0.0, 0.0)]
        pth, _ = resample(fillet(loop, 0.012, 7), 36)
        tg2 = unit(np.gradient(pth, axis=0))
        W2 = unit(np.array([1.0, 0, 0]) * 0 + np.array([0.3, 0.0, 1.0]) - tg2 * (tg2 @ np.array([0.3, 0.0, 1.0]))[:, None])
        shell(rb, np.stack([pth - W2 * 0.0085, pth + W2 * 0.0085], 0), 0.0013, None, toward=np.array([1.0, 0, 0]), rim=0.5)
    for sg, dx in ((1, 0.022), (-1, 0.014)):
        tail = [bc + (0.004, 0.0, 0.0), bc + (0.010 + dx * 0.3, sg * 0.018, -0.05), bc + (0.012 + dx, sg * 0.030, -0.12), bc + (0.010 + dx * 0.6, sg * 0.030, -0.19)]
        pth, _ = resample(np.array(tail), 30)
        tg2 = unit(np.gradient(pth, axis=0))
        W2 = unit(np.array([0.0, 1.0, 0.0]) - tg2 * (tg2 @ np.array([0.0, 1.0, 0.0]))[:, None])
        shell(rb, np.stack([pth - W2 * 0.011, pth + W2 * 0.011], 0), 0.0013, None, toward=np.array([1.0, 0.0, 0.0]), rim=0.5)
    rb.build(col, PRE + "Bonnet_Ribbon", ribc)


# ======================================================================================================== the broken panes, stopped against the cold
def build_rags(col, spec):
    """Large window: an old rag pushed into the hole. Small window: newspaper pasted over."""
    c = np.array(spec.BROKEN_AT["large"][0])
    hole = [(x - c[0] + 0.016 * float(sm(x, -1.345, -1.315)), z - c[2]) for x, z in spec.HOLES["large"]]      # a little over the jagged side, so that it plugs it
    near = ((c[0] - 0.4, 1.7, c[2] - 0.45), (c[0] + 0.4, 2.05, c[2] + 0.3))
    glass = [cl.collider("BrokenPane_large", near, thick=0.001, push=False), cl.collider("Window_large", near, push=False)]
    rag = cl.fabric(MP + "rag_cloth", "linen", (0.105, 0.082, 0.060), (0.15, 0.12, 0.088), checks=[((0.052, 0.036, 0.030), 0.046, 0.16)], stripes=[((0.052, 0.036, 0.030), 0.046, 0.16)], grime=0.8, damp=0.45)
    w = cl.wad("millers2_rag", hole, c, (1, 0, 0), (0, -1, 0), "linen", size=(0.52, 0.48), inside=0.026, outside=0.046, tight=1.14, colliders=glass, seed=5)
    w.finish(col, PRE + "Rag_Large_Layers", rag, thick=0.0020, hem=0.0, clear=[{**glass[1], "push": True}], damp=[(c[0] + 0.02, 1.96, c[2] - 0.06, 0.09, 0.9)])
    build_paper(col, spec)


def paper_mat():
    def make():
        g = G(MP + "newsprint")
        tc = g.n("ShaderNodeTexCoord")
        uv, ob = tc.outputs["UV"], tc.outputs["Object"]
        img = g.n("ShaderNodeTexImage", extension="REPEAT")
        img.image = bpy.data.images.load(str(core.SETS / "art" / "print" / "newspaper_02_aldgate_mercury.png"), check_existing=True)
        g.put(img.inputs["Vector"], uv)
        c = g.mix(img.outputs["Alpha"], (0.50, 0.47, 0.40), img.outputs["Color"])
        c = g.mix(1.0, c, (0.66, 0.70, 0.74), "MULTIPLY")                    # the print file is yellow: pull it to a sooty grey-brown
        st = g.noise(ob, 16.0, 5.0, 0.62)
        tide = g.math("MULTIPLY", g.rng(st, 0.50, 0.535), g.rng(st, 0.60, 0.54))
        c = g.mix(g.rng(st, 0.50, 0.62, 0.0, 0.55), c, (0.60, 0.54, 0.45), "MULTIPLY")
        c = g.mix(g.math("MULTIPLY", tide, 0.55), c, (0.11, 0.08, 0.05))
        c = g.mix(0.4, c, g.ao(0.02), "MULTIPLY")
        m = g.finish(c, 0.78, g.bump(g.math("ADD", g.noise(ob, 70.0, 3.0), g.math("MULTIPLY", g.noise(ob, 420.0, 2.0), 0.3)), 0.35, 0.0015), Specular_IOR_Level=0.22)
        tr = g.n("ShaderNodeBsdfTranslucent")
        g.put(tr.inputs["Color"], g.mix(1.0, c, (1.0, 0.95, 0.87), "MULTIPLY"))
        mx = g.n("ShaderNodeMixShader")
        mx.inputs[0].default_value = 0.42
        g.nt.links.new(g.b.outputs[0], mx.inputs[1])
        g.nt.links.new(tr.outputs[0], mx.inputs[2])
        g.nt.links.new(mx.outputs[0], g.nt.nodes["Material Output"].inputs[0])
        return m
    return _once("newsprint", make)


def build_paper(col, spec):
    """A torn piece of newspaper pasted over the hole from inside: it lies on the glass and up over the glazing bar, is sucked in a
    little where there is no glass, has cockled as the paste dried, and has let go at its top corner, which curls."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    (cx, cy, cz), w, h = spec.BROKEN_AT["small"]
    x0, x1, z0, z1 = cx - w / 2 - 0.030, cx + w / 2 + 0.050, cz - h / 2 - 0.026, cz + h / 2 + 0.056
    near = ((x0 - 0.05, 1.8, z0 - 0.05), (x1 + 0.05, 2.0, z1 + 0.05))
    parts = [cl.collider(k, near) for k in ("Window_small", "BrokenPane_small")]
    off = np.cumsum([0] + [len(p["V"]) for p in parts])
    bv = BVHTree.FromPolygons(np.concatenate([p["V"] for p in parts]).tolist(), np.concatenate([p["F"] + o for p, o in zip(parts, off)]).tolist())
    nu, nv = 84, 90
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    tear = lambda a, k: 0.0050 * (fbm(np.stack([a * 5, 0 * a + k, 0 * a], -1), 31 + k, 4) - 0.5) + 0.0016 * (vn(np.stack([a * 46, 0 * a + k, 0 * a], -1), 40 + k) - 0.5)
    xl, xr, zb, zt = x0 + tear(v, 1) + 0.006 * v, x1 + tear(v, 2) - 0.010 * (1 - v), z0 + tear(u, 3), z1 + 1.6 * tear(u, 4) - 0.012 * u
    X, Z_ = xl + u * (xr - xl), zb + v * (zt - zb)
    Y = np.full(X.shape, np.nan)
    for i in range(nu):
        for j in range(nv):
            hit = bv.ray_cast(Vector((X[i, j], 1.80, Z_[i, j])), Vector((0, 1, 0)), 0.16)
            Y[i, j] = hit[0].y if hit[0] is not None else 1.9435
    lim = Y - 0.0007
    Y = np.minimum(Y, 1.9435)
    for _ in range(26):                                                           # stiff paper bridges the step up to the bar
        P_ = np.pad(Y, 1, mode="edge")
        Y = np.minimum(lim, 0.25 * (P_[2:, 1:-1] + P_[:-2, 1:-1] + P_[1:-1, 2:] + P_[1:-1, :-2]))
    q = np.stack([X * 1.0, Z_, 0 * X], -1)
    ck = np.abs(fbm(q * np.array([26, 15, 1.0]), 51, 3) - 0.5) * 2
    Y = Y - 0.0021 * sm(ck, 0.28, 0.0) * sm(np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v)), 0.0, 0.10) - 0.0011 * fbm(q * 60, 52, 2)
    # the loose corner: beyond a slanting line the sheet rolls into the room
    ax = unit(np.array([0.72, 0.69]))
    d = (X - x1) * ax[0] + (Z_ - z1) * ax[1] + 0.082 + 0.004 * np.sin(u * 5)
    R = 0.027
    t = np.maximum(d, 0) / R
    t = np.where(t > 1.9, 1.9 + (t - 1.9) * 0.35, t)
    along = np.where(d > 0, R * np.sin(t) - d, 0.0)
    X, Z_, Y = X + along * ax[0], Z_ + along * ax[1], Y - np.where(d > 0, R * (1 - np.cos(t)), 0.0)
    # the side edge has let go too, a few millimetres
    Y = Y - 0.0045 * sm(u, 0.90, 1.0) * sm(v, 0.15, 0.45)
    T = np.stack([X, Y, Z_], -1)
    uv = np.stack([0.345 + u * (x1 - x0) / 0.40, 0.11 + v * (z1 - z0) / 0.56], -1)
    pa = Acc()
    shell(pa, T, 0.00032, uv, toward=(0, -1, 0), rim=0.3)
    pa.build(col, PRE + "Rag_Small_Paper", paper_mat())


# ======================================================================================================== entry
def build(col, spec):
    import os
    only = os.environ.get("ML_ONLY")                                           # solve one group on its own, to fill the cloth cache in parallel
    for fn in (build_washstand, build_chair_clothes, build_jacket, build_rags, build_coat):
        if not only or only in fn.__name__:
            fn(col, spec)


TEST_VIEWS = [
    ((1.35, 1.6, 1.6), (-1.45, -1.35, 0.9), 16),                       # 0 Door
    ((0.9, -0.2, 1.4), (-1.85, 0.1, 0.9), 22),                         # 1 Fireplace
    ((-1.0, 2.75, 1.45), (0.85, -1.05, 0.7), 20),                      # 2 Window
    ((-0.28, -0.75, 1.30), (-0.30, -1.6, 0.76), 32),                   # 3 washstand top
    ((0.55, -0.80, 1.25), (-0.30, -1.6, 0.55), 24),                    # 4 washstand wide
    ((-0.45, -0.40, 1.05), (-1.12, -1.1, 0.55), 30),                   # 5 chair from the front
    ((-1.55, -0.55, 1.10), (-1.34, -1.26, 0.75), 30),                  # 6 chair back
    ((0.30, -0.75, 1.50), (0.30, -1.8, 1.40), 30),                     # 7 jacket and bonnet
    ((0.28, 1.15, 1.30), (0.329, 1.942, 1.224), 30),                   # 8 small pane, the pasted paper, inside
    ((0.33, 2.55, 1.30), (0.329, 1.942, 1.224), 30),                   # 9 small pane, outside
    ((-1.20, 1.15, 1.30), (-1.229, 1.942, 1.199), 30),                 # 10 large pane rag, inside
    ((-1.23, 2.55, 1.30), (-1.229, 1.942, 1.199), 30),                 # 11 large pane rag, outside
    ((-0.70, 0.85, 1.50), (-0.69, 1.77, 1.45), 30),                    # 12 coat
    ((-0.72, 2.40, 1.50), (-0.69, 1.77, 1.45), 30),                    # 13 coat from the court
    ((-0.70, 0.25, 1.50), (-0.69, 1.77, 1.30), 22),                    # 14 coat, wide
    ((-0.12, 0.85, 1.30), (-0.80, 1.77, 1.15), 28),                    # 15 coat hem from the side
    ((-1.30, 0.95, 1.50), (-1.229, 1.942, 1.199), 30),                 # 16 large pane rag at an angle
    ((-0.95, -0.60, 1.40), (-1.25, -1.20, 0.85), 38),                  # 17 seat and chair back from above, front
    ((-1.75, -0.75, 1.15), (-1.30, -1.30, 0.80), 34),                  # 18 chair back from behind
    ((-1.05, -1.20, 0.95), (-0.76, -1.60, 0.52), 32),                  # 19 towel on its rail
    ((-0.15, -0.95, 0.75), (-0.30, -1.45, 0.45), 34),                  # 20 drawer, legs, jug
    ((-0.69, 1.10, 1.95), (-0.69, 1.77, 1.86), 34),                    # 21 coat collar, pegs and string
    ((0.20, -1.35, 1.66), (0.12, -1.80, 1.55), 35),                    # 22 jacket collar and tape, close
    ((0.16, -1.20, 1.15), (0.12, -1.79, 1.10), 35),                    # 23 jacket cuffs and hem, close
    ((-0.75, -0.62, 0.95), (-1.10, -1.05, 0.48), 35),                  # 24 the heap on the seat, close
]
