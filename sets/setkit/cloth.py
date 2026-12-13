"""setkit.cloth: real cloth. Flat sewing patterns solved by Blender's cloth solver, applied as plain meshes.

A `Pattern` is a set of flat panels in metres with named edges that are sewn together. `drape` runs the solver in a scene of
its own (the caller's scene is never touched), keeps the solved vertices in setkit/cloth_cache/<name>_<key>.npz and returns a
`Drape`; `Drape.finish` welds the seams, smooths, gives thickness and hems and makes the object. Everything put on afterwards
(buttons, stitches, flaps, frays) is placed by PATTERN coordinates, so it sits on the cloth and follows it.
Ready poses: on_nail, pegged, over_edge, heap, wad, pegged_line. Ready patterns: rect, coat, jacket, shirt, skirt, stocking, cape.
Units are real: fabric weight in kg/m2, bending rigidity in N m, so any mesh size gives the same cloth.
"""
import hashlib
import json
import math
import os
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt

from . import core

VERSION = 8
CACHE = Path(os.environ.get("CLOTH_CACHE", Path(__file__).resolve().parent / "cloth_cache"))
PI = math.pi
MARGIN = 0.0045                                  # collision distance. Cloth must not travel further than this in one substep or it tunnels: speed / 25 / quality
MASS = 0.2                                       # the solver's own mass per vertex; all forces are scaled to it, so the motion is that of the real cloth

# rho kg/m2, bend N m, stretch and shear as spring / mass (over about 300 the solver stops converging and the cloth seems to hang
# in treacle; 200 gives under 1 % stretch), thick m as seen, weave and look for `fabric`
FABRICS = {
    "linen":    dict(rho=0.17, bend=1.6e-5, stretch=200, shear=8, thick=0.0014, weave="plain", pitch=0.0012, slub=0.9, rough=0.85, sheen=0.1),
    "cotton":   dict(rho=0.14, bend=0.9e-5, stretch=190, shear=6, thick=0.0012, weave="plain", pitch=0.0009, slub=0.5, rough=0.88, sheen=0.1),
    "serge":    dict(rho=0.30, bend=2.6e-5, stretch=200, shear=6, thick=0.0022, weave="twill", pitch=0.0016, slub=0.35, rough=0.92, sheen=0.22),
    "coat":     dict(rho=0.62, bend=9.0e-5, stretch=200, shear=10, thick=0.0042, weave="felt", pitch=0.0016, slub=0.5, rough=0.95, sheen=0.10),
    "velvet":   dict(rho=0.33, bend=2.6e-5, stretch=200, shear=8, thick=0.0026, weave="pile", pitch=0.0012, slub=0.2, rough=0.80, sheen=0.75),
    "sacking":  dict(rho=0.36, bend=6.0e-5, stretch=200, shear=10, thick=0.0024, weave="plain", pitch=0.0030, slub=1.3, rough=0.96, sheen=0.05),
    "canvas":   dict(rho=0.42, bend=14e-5, stretch=220, shear=22, thick=0.0020, weave="plain", pitch=0.0015, slub=0.6, rough=0.90, sheen=0.05),
    "knitted":  dict(rho=0.26, bend=1.0e-5, stretch=80, shear=4, thick=0.0026, weave="knit", pitch=0.0028, slub=0.4, rough=0.95, sheen=0.3),
}


# ================================================================================================================ numbers
def _unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _ss(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _hash3(i, seed):
    n = (i[..., 0] * 73856093) ^ (i[..., 1] * 19349663) ^ (i[..., 2] * 83492791) ^ (seed * 2654435 + 12345)
    n = (n ^ (n >> 13)) * 1274126177
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def noise(p, seed=0):
    """Smooth value noise 0..1 at points (..., 3)."""
    p = np.asarray(p, float)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3 - 2 * f)
    out = 0.0
    for c in range(8):
        d = np.array([c & 1, (c >> 1) & 1, (c >> 2) & 1])
        out = out + np.prod(np.where(d, f, 1 - f), -1) * _hash3(i + d, seed)
    return out


def _resample(pts, n):
    """n + 1 points evenly along a polyline."""
    pts = np.asarray(pts, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(t, s, pts[:, k]) for k in range(pts.shape[1])], 1)


def curve(*pts, n=14):
    """A smooth polyline through the points (Catmull-Rom), for necklines, armholes and sleeve caps."""
    P = np.asarray(pts, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for k in range(1, len(Q) - 2):
        a, b, c, d = Q[k - 1], Q[k], Q[k + 1], Q[k + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return [tuple(p) for p in out] + [tuple(P[-1])]


def flat(y=0.0, z=0.0, x=0.0):
    """Pattern (x, y) laid in the upright xz plane at depth y."""
    return lambda q: np.stack([q[:, 0] + x, np.full(len(q), float(y)), q[:, 1] + z], 1)


def pleated(width, depth=0.007, every=0.036, y=0.0, z=0.0, x=0.0):
    """Upright like `flat`, but gathered in soft pleats across `width` without stretching a thread: cloth coming out of a fist or a ring."""
    t = np.linspace(-width, width, 4001)
    f = depth * np.sin(2 * PI * t / every)
    s = np.r_[0, np.cumsum(np.hypot(np.diff(t), np.diff(f)))]
    s -= s[2000]
    return lambda q: np.stack([x + np.interp(q[:, 0], s, t), y + np.interp(q[:, 0], s, f), q[:, 1] + z], 1)


def folded(line_a, line_b, y=0.0, lift=0.012, side=1.0):
    """Upright like `flat`, but the cloth on the far side of the line a-b is turned over towards +y (lapels, turned corners)."""
    a, b = np.asarray(line_a, float), np.asarray(line_b, float)
    t = _unit(b - a)
    nrm = np.array([-t[1], t[0]]) * side

    def f(q):
        d = (q - a) @ nrm
        r = lift / 2
        arc = np.clip(d / r, 0, PI)
        back = np.maximum(d - PI * r, 0)
        dd = np.where(d > 0, r * np.sin(arc) - back, d)
        up = np.where(d > 0, r * (1 - np.cos(arc)), 0)
        p = q + (dd - d)[:, None] * nrm
        return np.stack([p[:, 0], y + up, p[:, 1]], 1)
    return f


# ================================================================================================================ patterns
class Pattern:
    """Flat panels, named edges, seams. Local frame of the ready garments: x to the viewer's LEFT (the wearer's right), +y out of the front, z up."""

    def __init__(self, h=0.012):
        self.h, self.panels, self.seams, self.tacks, self.info, self.M = h, {}, [], [], {}, None

    def panel(self, name, edges, place, flip=False, rest=None):
        """edges: [(edge name, [(x, y), ...]), ...] anticlockwise, each starting where the last one ended. place: (n, 2) -> (n, 3),
        the starting pose. rest: None = the flat pattern; "place" = the starting pose is pressed in (folds stay)."""
        self.panels[name] = dict(edges=[(e, np.asarray(p, float)) for e, p in edges], place=place, flip=flip, rest=rest)
        return self

    def sew(self, a, b):
        """Sew edge "panel.edge" to another (they may differ in length: the longer one gathers)."""
        self.seams.append((a, b))
        return self

    def tack(self, a, pa, b, pb):
        """Hold two points together without welding them: a button through its hole, a stitch."""
        self.tacks.append((a, pa, b, pb))
        return self

    def move(self, matrix):
        self.M = np.array(matrix, float) if self.M is None else np.array(matrix, float) @ self.M
        self._built = None
        return self

    def outline(self, panel):
        return np.concatenate([p[:-1] for _, p in self.panels[panel]["edges"]])

    def edge(self, ref):
        pn, en = ref.split(".")
        return next(p for e, p in self.panels[pn]["edges"] if e == en)

    def build(self):
        if getattr(self, "_built", None):
            return self._built
        h, par = self.h, {}

        def find(k):
            while par.setdefault(k, k) != k:
                k = par[k]
            return k
        for a, b in self.seams:
            par[find(a)] = find(b)
        cnt = {}
        for pn, p in self.panels.items():
            for en, pts in p["edges"]:
                L = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
                k = find(f"{pn}.{en}")
                cnt[k] = max(cnt.get(k, 1), int(round(L / h)))
        UV, PID, F, E, off = [], [], [], {}, 0
        for pid, (pn, p) in enumerate(self.panels.items()):
            B, idx = [], {}
            for en, pts in p["edges"]:
                n = cnt[find(f"{pn}.{en}")]
                idx[en] = np.arange(len(B), len(B) + n + 1)
                B.extend(_resample(pts, n)[:-1])
            B = np.array(B)
            nb = len(B)
            for en in idx:
                E[f"{pn}.{en}"] = idx[en] % nb + off
            x0, y0, x1, y1 = B[:, 0].min(), B[:, 1].min(), B[:, 0].max(), B[:, 1].max()
            nx, ny = max(2, int(round((x1 - x0) / h))), max(2, int(round((y1 - y0) / h)))
            gx, gy = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
            X, Y = np.meshgrid(gx, gy, indexing="ij")
            ok = core.inside(B, X, Y) & (core.edge_dist(B, X, Y) > 0.6 * h)
            gi = np.full(X.shape, -1)
            gi[ok] = np.arange(ok.sum()) + nb
            Q = np.vstack([B, np.stack([X[ok], Y[ok]], 1)])
            cell = np.stack([gi[:-1, :-1], gi[1:, :-1], gi[1:, 1:], gi[:-1, 1:]], -1).reshape(-1, 4)
            cell = cell[(cell >= 0).all(1)]
            owner = {}
            for c, q in enumerate(cell):
                for v in q:
                    owner.setdefault(int(v), set()).add(c)
            ve, _, fc, ov, _, _ = delaunay_2d_cdt([Vector(q) for q in Q], [(i, (i + 1) % nb) for i in range(nb)], [], 1, 1e-7)
            back = [o[0] for o in ov]
            faces = [tuple(int(v) for v in q) for q in cell]
            for t in fc:
                t = [back[v] for v in t]
                own = [owner.get(v, set()) for v in t]
                if set.intersection(*own):
                    continue
                a, b, c = Q[t[0]], Q[t[1]], Q[t[2]]
                if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
                    t = t[::-1]
                faces.append(tuple(t))
            if p["flip"]:
                faces = [f[::-1] for f in faces]
            F += [tuple(v + off for v in f) for f in faces]
            UV.append(Q)
            PID.append(np.full(len(Q), pid))
            off += len(Q)
        UV, PID = np.concatenate(UV), np.concatenate(PID)
        P, R = np.zeros((off, 3)), np.zeros((off, 3))
        for pid, (pn, p) in enumerate(self.panels.items()):
            m = PID == pid
            P[m] = p["place"](UV[m])
            R[m] = P[m] if p["rest"] == "place" else np.c_[UV[m], np.zeros(m.sum())]
        st = []
        for a, b in self.seams:
            ia, ib = E[a], E[b]
            if np.linalg.norm(P[ia] - P[ib], axis=1).sum() > np.linalg.norm(P[ia] - P[ib[::-1]], axis=1).sum():
                ib = ib[::-1]
            st += list(zip(ia.tolist(), ib.tolist()))
        names = list(self.panels)
        near = lambda pn, q: int(np.flatnonzero(PID == names.index(pn))[np.argmin(np.linalg.norm(UV[PID == names.index(pn)] - np.asarray(q, float), axis=1))])
        tk = [(near(a, pa), near(b, pb)) for a, pa, b, pb in self.tacks]
        if self.M is not None:
            P = P @ self.M[:3, :3].T + self.M[:3, 3]
        sewn = {x for s in self.seams for x in s}
        free = {k: v for k, v in E.items() if k not in sewn}
        self._built = dict(P=P, R=R, UV=UV, pid=PID, F=F, E=E, free=free, sew=np.array(sorted(set(st)), int).reshape(-1, 2), tack=np.array(tk, int).reshape(-1, 2), names=names, near=near)
        return self._built

    def pick(self, sel):
        """Vertex indices: "panel.edge", ("panel", (x, y), radius), ("panel", function of (n, 2) -> bool), or a list of these."""
        b = self.build()
        if isinstance(sel, str):
            return b["E"][sel]
        if isinstance(sel, list):
            return np.unique(np.concatenate([self.pick(s) for s in sel]))
        if isinstance(sel, np.ndarray):
            return sel
        m = b["pid"] == b["names"].index(sel[0])
        if callable(sel[1]):
            return np.flatnonzero(m & sel[1](b["UV"]))
        d = np.where(m, np.linalg.norm(b["UV"] - np.asarray(sel[1], float), axis=1), 9.0)
        hit = np.flatnonzero(d <= sel[2])
        return hit if len(hit) else np.array([int(np.argmin(d))])


# ================================================================================================================ colliders
def _vnormals(V, F):
    n, fn = np.zeros_like(V), np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return _unit(n)


def _sink(V, F):
    """How far each point may be sunk: MARGIN, but never more than a fifth of the thickness there (a chair's laths are 10 mm)."""
    N, bv, out = _vnormals(V, F), BVHTree.FromPolygons(V.tolist(), F.tolist()), np.full(len(V), MARGIN)
    for i in range(len(V)):
        hit = bv.ray_cast(Vector(V[i] - 2e-4 * N[i]), Vector(-N[i]), 5 * MARGIN)
        if hit[0] is not None:
            out[i] = 0.2 * hit[3]
    return out


def collider(objs, box=None, thick=0.002, friction=8.0, push=True):
    """Objects (a list, or a name fragment) as something for cloth to lie on. box ((x0, y0, z0), (x1, y1, z1)) keeps only the
    faces near the cloth: always give it for a room."""
    if isinstance(objs, str):
        objs = [o for o in bpy.data.objects if o.type == "MESH" and objs in o.name]
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    Vs, Fs, off = [], [], 0
    for o in objs:
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        n = len(me.vertices)
        if n:
            co = np.empty(n * 3, np.float32)
            me.vertices.foreach_get("co", co)
            M = np.array(o.matrix_world)
            V = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            me.calc_loop_triangles()
            T = np.empty(len(me.loop_triangles) * 3, np.int32)
            me.loop_triangles.foreach_get("vertices", T)
            T = T.reshape(-1, 3)
            if box is not None:
                lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
                q = V[T]
                T = T[((q.max(1) >= lo) & (q.min(1) <= hi)).all(1)]
            if len(T):
                use, inv = np.unique(T, return_inverse=True)
                Vs.append(V[use])
                Fs.append(inv.reshape(-1, 3) + off)
                off += len(use)
        ev.to_mesh_clear()
    if not Vs:
        raise ValueError("cloth.collider: nothing found " + str(objs)[:80])
    V, F = np.concatenate(Vs), np.concatenate(Fs)
    return dict(V=V, F=F, thick=thick, friction=friction, push=push, sink=_sink(V.astype(float), F) if push else 0.0)


def panel(front, depth, thick=0.002, friction=8.0):
    """A solid panel as a collider, never seen: front = (nu, nv, 3) points of its face, depth = the vector (or the same
    grid of vectors) to its back. Put one through
    anything slatted (a chair back, a fender, banisters): cloth threads itself between thin bars."""
    A = np.asarray(front, float)
    nu, nv = A.shape[:2]
    i = np.arange(nu * nv).reshape(nu, nv)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    f = np.cross(A[1, 0] - A[0, 0], A[0, 1] - A[0, 0]) @ np.broadcast_to(np.asarray(depth, float), A.shape)[0, 0] < 0
    q = q if f else q[:, ::-1]
    loop = np.concatenate([i[:-1, 0], i[-1, :-1], i[:0:-1, -1], i[0, :0:-1]])
    loop = loop if f else loop[::-1]
    nx, N = np.roll(loop, -1), nu * nv
    Q = np.concatenate([q, q[:, ::-1] + N, np.stack([loop, loop + N, nx + N, nx], 1)])
    V, F = np.vstack([A.reshape(-1, 3), (A + np.asarray(depth, float)).reshape(-1, 3)]), np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    return dict(V=V, F=F, thick=thick, friction=friction, push=True, sink=_sink(V, F))


def relief(under, lo, hi, step=0.012, friction=8.0):
    """What is under the rectangle lo (x, y) .. hi (x, y), seen from above, as one solid collider: for a lid with straps, a made bed, a
    cluttered table. under: a collider (or a list)."""
    cs = under if isinstance(under, list) else [under]
    off = np.cumsum([0] + [len(c["V"]) for c in cs])
    V = np.concatenate([c["V"] for c in cs])
    bv = BVHTree.FromPolygons(V.tolist(), np.concatenate([np.asarray(c["F"]) + o for c, o in zip(cs, off)]).tolist())
    X, Y = np.meshgrid(np.arange(lo[0], hi[0] + step / 2, step), np.arange(lo[1], hi[1] + step / 2, step), indexing="ij")
    Z, top = np.full(X.shape, np.nan), float(V[:, 2].max()) + 0.1
    for i in np.ndindex(X.shape):
        h = bv.ray_cast(Vector((X[i], Y[i], top)), Vector((0, 0, -1)))[0]
        Z[i] = h.z if h is not None else np.nan
    Z = np.where(np.isfinite(Z), Z, np.nanmin(Z) - 0.1)
    T = np.stack([X, Y, Z], -1)
    return panel(T, np.stack([0 * Z, 0 * Z, Z.min() - 0.06 - Z], -1), friction=friction)     # down to one flat base: steep sides stay thick


def slab(point, normal, size=3.0, thick=0.002, friction=8.0):
    """A flat wall, floor or table top as a collider: a point on its face and the way it faces."""
    n = _unit((*normal, 0.0)[:3])
    a = _unit(np.cross(n, (0, 0, 1) if abs(n[2]) < 0.9 else (1, 0, 0)))
    b = np.cross(n, a)
    p = np.asarray(point, float)
    f = [p + size / 2 * (s * a + t * b) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    V = np.array(f + [q - 0.05 * n for q in f])
    F = np.array([(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)] + [t for i in range(4) for t in ((i, i + 4, (i + 1) % 4), ((i + 1) % 4, i + 4, (i + 1) % 4 + 4))])
    return dict(V=V, F=F, thick=thick, friction=friction, push=True, sink=MARGIN)


# ================================================================================================================ solver
def _step(P, R, F, loose, fab, cols, st, rho_v, h, selfd):
    """One run of the solver from rest. Returns the last positions and how fast the cloth was still moving (m/s)."""
    n = len(P)
    # Pins are extra points sewn to the cloth: the cloth's own input mesh turns into the flat pattern on frame 2, because the solver
    # takes its rest lengths from there (use_dynamic_mesh; "rest_shape_key" does nothing in Blender 5.2).
    pins = np.asarray(st["pins"] if st.get("pins") is not None else [], int)
    P0, R0 = np.vstack([P, P[pins]]), np.vstack([R, P[pins]])
    loose = np.vstack([np.asarray(loose, int).reshape(-1, 2), np.stack([pins, n + np.arange(len(pins))], 1)])
    sc = bpy.data.scenes.new("cloth_tmp")
    made = []
    try:
        frames = int(st.get("frames", 60))
        sc.render.fps, sc.frame_start, sc.frame_end = 25, 1, frames
        sc.gravity = (0, 0, -9.81 * st.get("gravity", 1.0))
        me = bpy.data.meshes.new("cloth_tmp")
        me.from_pydata(P0.tolist(), loose.tolist(), F)
        ob = bpy.data.objects.new("cloth_tmp", me)
        sc.collection.objects.link(ob)
        made.append(ob)
        ob.shape_key_add(name="Basis")
        rk = ob.shape_key_add(name="Rest")
        rk.data.foreach_set("co", R0.astype(np.float32).ravel())
        for f, v in ((1, 0.0), (2, 1.0)):                                # (a new key starts at 1, so it must be set)
            rk.value = v
            rk.keyframe_insert("value", frame=f)
        md = ob.modifiers.new("Cloth", "CLOTH")
        s, c = md.settings, md.collision_settings
        gain = MASS / rho_v
        s.quality, s.mass, s.bending_model = int(st.get("quality", 8)), MASS, "ANGULAR"
        s.tension_stiffness = fab["stretch"] * MASS
        s.compression_stiffness = 0.6 * fab["stretch"] * MASS
        s.shear_stiffness = fab["shear"] * MASS
        s.bending_stiffness = 0.01 * fab["bend"] * st.get("bend", 1.0) / h * gain      # its forces count in thousandths
        s.tension_damping = s.compression_damping = s.shear_damping = 5.0
        s.bending_damping = 0.5
        s.air_damping = min(10.0, 43.6 * MASS / st.get("fall", 1.1))
        if st.get("pressure"):                                       # pascals of stuffing inside a closed bag
            s.use_pressure, s.uniform_pressure_force = True, st["pressure"] * gain * 1e-3
        s.use_dynamic_mesh = True
        if len(loose):
            s.use_sewing_springs, s.sewing_force_max = True, 0.0
        if len(pins):
            vg = ob.vertex_groups.new(name="pin")
            vg.add(list(range(n, len(P0))), 1.0, "REPLACE")
            s.vertex_group_mass = "pin"
            to = st.get("to")
            if to is not None:
                mk = ob.shape_key_add(name="Move")
                Q = P0.copy()
                Q[n:] = to(P[pins]) if callable(to) else np.asarray(to, float)
                mk.data.foreach_set("co", Q.astype(np.float32).ravel())
                for f, v in ((1, 0.0), (int(st.get("by", frames * 0.7)), 1.0)):
                    mk.value = v
                    mk.keyframe_insert("value", frame=f)
        c.use_collision, c.collision_quality, c.distance_min = True, int(st.get("cquality", 2)), MARGIN
        c.use_self_collision, c.self_distance_min = bool(st.get("selfc", True)), selfd
        c.self_friction, c.friction, c.damping = st.get("grip", fab.get("grip", 6.0)), st.get("cfric", 6.0), 0.6
        md.point_cache.frame_start, md.point_cache.frame_end = 1, frames
        for i, co in enumerate(cols):
            cm = bpy.data.meshes.new(f"cloth_col{i}")
            V0, Fc = np.asarray(co["V"], float), np.asarray(co["F"], int)
            if np.any(co.get("sink", 0.0)):                           # the solver holds cloth MARGIN off: sink the surface so that it lies on the real one
                V0 = V0 - _vnormals(V0, Fc) * np.reshape(co["sink"], (-1, 1))
            cm.from_pydata(V0.tolist(), [], Fc.tolist())
            o = bpy.data.objects.new(f"cloth_col{i}", cm)
            sc.collection.objects.link(o)
            made.append(o)
            if "V1" in co:
                o.shape_key_add(name="Basis")
                kk = o.shape_key_add(name="To")
                kk.data.foreach_set("co", np.asarray(co["V1"], np.float32).ravel())
                for f, v in ((1, 0.0), (int(co.get("by", frames * 0.8)), 1.0)):
                    kk.value = v
                    kk.keyframe_insert("value", frame=f)
            o.modifiers.new("Collision", "COLLISION")
            o.collision.thickness_outer = co["thick"]
            o.collision.thickness_inner = co.get("inner", 0.01)
            o.collision.cloth_friction = co["friction"]
            o.collision.use_culling = co.get("cull", True)
        a = np.empty(len(P0) * 3, np.float32)
        prev = P0.astype(np.float32)
        for f in range(1, frames + 1):
            sc.frame_set(f)
            if f >= frames - 1:
                prev = a.reshape(-1, 3).copy() if f == frames else prev
                ob.evaluated_get(sc.view_layers[0].depsgraph).data.vertices.foreach_get("co", a)
        out, prev = a.reshape(-1, 3)[:n].astype(float), prev[:n]
        if not np.isfinite(out).all() or np.abs(out - P).max() > 20:
            raise RuntimeError("cloth: the solver blew up")
        return out, float(np.percentile(np.linalg.norm(out - prev, axis=1), 95) * 25)
    finally:
        acts = [o.data.shape_keys.animation_data.action for o in made if o.data.shape_keys and o.data.shape_keys.animation_data and o.data.shape_keys.animation_data.action]
        for o in made:
            d = o.data
            bpy.data.objects.remove(o)
            bpy.data.meshes.remove(d)
        for ac in acts:
            bpy.data.actions.remove(ac)
        bpy.data.scenes.remove(sc)


def _digest(*things):
    hs = hashlib.sha1()

    def eat(x):
        if isinstance(x, dict):
            for k in sorted(x):
                hs.update(str(k).encode())
                eat(x[k])
        elif isinstance(x, np.ndarray):
            hs.update(str(x.shape).encode())
            hs.update((np.round(x.astype(float), 3) + 0.0).astype(np.float32).tobytes() if x.dtype.kind == "f" else x.astype(np.int64).tobytes())
        elif isinstance(x, (list, tuple)):
            for y in x:
                eat(y)
        else:
            hs.update(json.dumps(x, default=str).encode())
    for t in things:
        eat(t)
    return hs.hexdigest()[:12]


def drape(pattern, name, fabric="linen", colliders=(), stages=None, seed=1, crumple=0.0, gap=None, over=None):
    """Solve a pattern. stages: dicts run one after the other, each from rest:
        frames, gravity (1), pins (a `pick` selector: held still), to (function (k, 3) -> (k, 3): where the pins are carried by the
        frame `by`), colliders (instead of the common ones), quality (8), fall (terminal speed m/s), bend (x stiffness), selfc.
    crumple: 0..1 old creases pressed into the cloth. gap: self-collision distance. over: changes to the fabric's numbers.
    The result is cached by everything above; the colliders are compared with the cached ones to 3 mm."""
    fab = dict(FABRICS[fabric] if isinstance(fabric, str) else fabric, **(over or {}))
    b = pattern.build()
    P, R, F, h = b["P"].copy(), b["R"].copy(), b["F"], pattern.h
    stages = stages or [dict(frames=100)]
    loose = np.concatenate([b["sew"], b["tack"]])
    area = 0.0
    for f in F:
        q = R[list(f)]
        for i in range(1, len(f) - 1):
            area += 0.5 * np.linalg.norm(np.cross(q[i] - q[0], q[i + 1] - q[0]))
    q3 = np.c_[b["UV"] + 7.3 * b["pid"][:, None], np.zeros(len(P))]
    P += 0.0012 * (np.stack([noise(q3 / (3 * h) + 31 * k, seed + k) for k in range(3)], 1) - 0.5) * np.array([0.6, 1.0, 0.6])
    if crumple:
        w = crumple * (0.010 * np.abs(noise(q3 * 9, seed + 7) - 0.5) + 0.006 * np.abs(noise(q3 * 21, seed + 8) - 0.5))
        R = R + (w * 2)[:, None] * np.array([0, 0, 1.0])
    gap = gap or min(max(fab["thick"] * 1.25, 0.0032), 0.55 * h)
    todo = []
    for st in stages:
        st = dict(st)
        if st.get("pins") is not None:
            st["pins"] = pattern.pick(st["pins"])
        todo.append(st)
    cols = [c for st in todo for c in st.get("colliders", colliders)]
    sig = np.array([[*np.min(c["V"], 0), *np.max(c["V"], 0), *np.mean(c["V"], 0)] for c in cols] or [[0.0] * 9])
    plain = [{k: (v if not callable(v) else np.asarray(v(P[st["pins"]]))) for k, v in st.items() if k != "colliders"} for st in todo]
    key = _digest(VERSION, {k: fab[k] for k in ("rho", "bend", "stretch", "shear")}, P, R, loose, plain, seed, gap, h)
    path = CACHE / f"{name}_{key}.npz"
    t0, how, speed = time.time(), "solved", 0.0
    if path.exists():
        z = np.load(path)
        if z["sig"].shape == sig.shape and np.abs(z["sig"] - sig).max() < 0.003:
            P, how, speed = z["P"].astype(float), "cached", float(z["speed"])
    if how == "solved":
        for st in todo:
            P, speed = _step(P, R, F, loose, fab, st.get("colliders", colliders), st, fab["rho"] * area / len(P), h, gap)
        CACHE.mkdir(exist_ok=True)
        np.savez_compressed(path, P=P.astype(np.float32), sig=sig, speed=speed)
        P = P.astype(np.float32).astype(float)
    e = np.concatenate([np.array([(f[i], f[(i + 1) % len(f)]) for i in range(len(f))]) for f in F])
    L0, L1 = np.linalg.norm(R[e[:, 0]] - R[e[:, 1]], axis=1), np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)
    gaps = np.linalg.norm(P[b["sew"][:, 0]] - P[b["sew"][:, 1]], axis=1) * 1000 if len(b["sew"]) else np.zeros(1)
    seam = gaps.max()
    worst = "/".join(b["names"][b["pid"][v]] for v in b["sew"][gaps.argmax()]) if seam > 4 else ""
    print(f"CLOTH {name}: {how} {len(P)} verts in {time.time() - t0:.1f}s, stretch p95 {100 * (np.percentile(L1 / L0, 95) - 1):.1f}%, widest seam {seam:.1f} mm {worst}, still moving {1000 * speed:.0f} mm/s  {path.name}", flush=True)
    return Drape(pattern, name, P, fab, stages[-1].get("colliders", colliders))


# ================================================================================================================ the finished cloth
class Drape:
    """Solved cloth. `finish` makes the mesh; then place things on it by pattern coordinates with at / buttons / stitches / patch / fray."""

    def __init__(self, pattern, name, P, fab, colliders):
        self.pat, self.name, self.P, self.fab, self.cols = pattern, name, P, fab, colliders
        self.b = pattern.build()

    def as_collider(self, friction=8.0, thick=None):
        """The solved cloth as something for the next garment to lie on."""
        F = np.array([t for f in self.b["F"] for t in ((f[0], f[1], f[2]),) + (((f[0], f[2], f[3]),) if len(f) == 4 else ())])
        return dict(V=self.P, F=F, thick=thick or self.fab["thick"] * 0.5 + 0.001, friction=friction, push=False, inner=0.003, cull=False)

    def surface(self):
        """The finished cloth, thickness and all, as a collider: give it to the next garment's finish(clear=[...])."""
        n = len(self.V)
        return dict(V=np.vstack([self.V + self.N * self.up[:, None], self.V - self.N * self.dn[:, None]]), F=np.vstack([self.tri, self.tri[:, ::-1] + n]), push=True)

    def finish(self, col, obname, mat, thick=None, level=1, hem=0.012, hem_thick=1.6, inner="full", smooth=2, damp=(), dirt=(), wear=0.6, mat_by=None, push=0.0, lined=None, clear=()):
        """The object: welded, subdivided `level` times, `thick` thick, with doubled hems `hem` wide on the open edges.
        inner: "full" lining side, or "hem" = only a turned-in band (halves the triangles of a big coat); then lined = {panel: function
        (n, 2) -> bool} names the parts whose inside is seen and must be whole (turned lapels). clear: more
        colliders the finished cloth must stand clear of (the real chair behind a relief, `surface()` of the garment below).
        damp, dirt: [(x, y, z, radius, strength), ...]. mat_by: {panel: material} for panels of another cloth, or {panel: (material,
        function (n, 2) -> bool)} for a part of one: cuffs, a yoke, a border."""
        b, t = self.b, thick or self.fab["thick"]
        self.t = t
        # ---- weld the seams
        par = np.arange(len(self.P))

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i
        for i, j in b["sew"]:
            a, c = find(i), find(j)
            par[max(a, c)] = min(a, c)
        root = np.array([find(i) for i in range(len(par))])
        use, inv = np.unique(root, return_inverse=True)
        V = np.zeros((len(use), 3))
        np.add.at(V, inv, self.P)
        V /= np.bincount(inv)[:, None]
        Fw, Fuv, Fp = [], [], []
        for f in b["F"]:
            g = [int(inv[i]) for i in f]
            keep = [k for k in range(len(g)) if g[k] != g[k - 1]]
            if len(set(g[k] for k in keep)) < 3 or len(set(g[k] for k in keep)) < len(keep):
                continue
            Fw.append([g[k] for k in keep])
            Fuv += [b["UV"][f[k]] for k in keep]
            Fp.append(int(b["pid"][f[0]]))
        # ---- take the solver's tremble out
        ed = np.unique(np.sort(np.concatenate([np.array([(f[i], f[(i + 1) % len(f)]) for i in range(len(f))]) for f in Fw]), axis=1), axis=0, return_counts=True)
        E, cnt = ed
        rim = np.zeros(len(V), bool)
        rim[E[cnt == 1].ravel()] = True
        for it in range(smooth):
            for lam in (0.5, -0.52):
                S, N = np.zeros_like(V), np.zeros(len(V))
                for a, c in ((0, 1), (1, 0)):
                    ok = ~rim[E[:, a]] | (cnt == 1)
                    np.add.at(S, E[ok, a], V[E[ok, c]])
                    np.add.at(N, E[ok, a], 1)
                V = V + lam * (S / np.maximum(N, 1)[:, None] - V) * (N > 0)[:, None]
        me = bpy.data.meshes.new("cloth_w")
        me.from_pydata(V.tolist(), [], Fw)
        uv = me.uv_layers.new(name="UVMap")
        uv.data.foreach_set("uv", np.array(Fuv, np.float32).ravel())
        for _ in b["names"]:
            me.materials.append(None)
        me.polygons.foreach_set("material_index", np.array(Fp, np.int32))
        if level:
            ob = bpy.data.objects.new("cloth_w", me)
            sc = bpy.data.scenes.new("cloth_w")
            sc.collection.objects.link(ob)
            sd = ob.modifiers.new("S", "SUBSURF")
            sd.levels = sd.render_levels = level
            sd.uv_smooth, sd.boundary_smooth = "NONE", "PRESERVE_CORNERS"
            dg = sc.view_layers[0].depsgraph or None
            sc.view_layers[0].update()
            dg = sc.view_layers[0].depsgraph
            m2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
            bpy.data.objects.remove(ob)
            bpy.data.scenes.remove(sc)
            bpy.data.meshes.remove(me)
            me = m2
        n, nl, nf = len(me.vertices), len(me.loops), len(me.polygons)
        V, lv, luv, ls, lt, fp = np.empty(n * 3), np.empty(nl, np.int32), np.empty(nl * 2), np.empty(nf, np.int32), np.empty(nf, np.int32), np.empty(nf, np.int32)
        me.vertices.foreach_get("co", V)
        me.loops.foreach_get("vertex_index", lv)
        me.uv_layers[0].data.foreach_get("uv", luv)
        me.polygons.foreach_get("loop_start", ls)
        me.polygons.foreach_get("loop_total", lt)
        me.polygons.foreach_get("material_index", fp)
        bpy.data.meshes.remove(me)
        V, luv = V.reshape(-1, 3), luv.reshape(-1, 2)
        faces = [lv[s:s + k] for s, k in zip(ls, lt)]
        lpan = np.repeat(fp, lt)
        # ---- how far each vertex is from an open edge, in the pattern
        dfree = np.full(nl, 9.0)
        for pid, pn in enumerate(b["names"]):
            m = lpan == pid
            segs = [b["UV"][ix] for k, ix in b["free"].items() if k.split(".")[0] == pn]
            if not segs or not m.any():
                continue
            S0, S1 = np.concatenate([q[:-1] for q in segs]), np.concatenate([q[1:] for q in segs])
            Q = luv[m]
            best = np.full(len(Q), 9.0)
            d = S1 - S0
            dd = np.maximum((d * d).sum(1), 1e-12)
            for a0 in range(0, len(Q), 4000):
                q = Q[a0:a0 + 4000, None]
                w = np.clip(((q - S0) * d).sum(-1) / dd, 0, 1)
                best[a0:a0 + 4000] = np.sqrt((((S0 + w[..., None] * d) - q) ** 2).sum(-1)).min(1)
            dfree[m] = best
        edge = np.full(n, 9.0)
        np.minimum.at(edge, lv, dfree)
        tri = np.concatenate([np.stack([lv[ls], lv[ls + i], lv[ls + i + 1]], 1)[lt > i + 1] for i in range(1, int(lt.max()) - 1)])
        tri_f = np.concatenate([np.flatnonzero(lt > i + 1) for i in range(1, int(lt.max()) - 1)])
        tri_l = np.concatenate([np.stack([ls, ls + i, ls + i + 1], 1)[lt > i + 1] for i in range(1, int(lt.max()) - 1)])

        def normals(V):
            fn = np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]])
            N = np.zeros_like(V)
            for k in range(3):
                np.add.at(N, tri[:, k], fn)
            return _unit(N)
        # ---- keep clear of what it lies on
        Vc = [c for c in self.cols if c.get("push")] + list(clear)
        N = normals(V)
        if Vc:
            off = np.cumsum([0] + [len(c["V"]) for c in Vc])
            cb = BVHTree.FromPolygons(np.concatenate([c["V"] for c in Vc]).tolist(), np.concatenate([np.asarray(c["F"]) + o for c, o in zip(Vc, off)]).tolist())
            need = t * (0.5 + 0.35 * (edge < hem)) + 0.0006 + push
            moved = 0
            for i in range(n):
                q, nn, _, d = cb.find_nearest(Vector(V[i]), 0.02)
                if q is None:
                    continue
                sd = (Vector(V[i]) - q).dot(nn)
                if sd < need[i] and (sd > -0.012):
                    V[i] = np.array(q + nn * need[i]) if d < need[i] * 1.5 or sd < 0 else V[i]
                    moved += 1
            N = normals(V)
        # ---- thickness, never more than the room between two layers
        bv = BVHTree.FromPolygons(V.tolist(), tri.tolist())
        tv = 0.5 * t * (1 + (hem_thick - 1) * _ss(edge, hem + 0.0012, hem - 0.0012)) if hem else np.full(n, 0.5 * t)
        up, dn = tv.copy(), tv.copy()
        for i in range(n):
            p, nn = Vector(V[i]), Vector(N[i])
            for arr, s in ((up, 1.0), (dn, -1.0)):
                r = bv.ray_cast(p + nn * (2e-4 * s), nn * s, 2.4 * arr[i])
                if r[0] is not None:
                    arr[i] = max(1.5e-4, min(arr[i], 0.42 * (r[3] + 2e-4)))
        for it in range(6):                                                # where two folds still cut each other, thin them there
            SV, ST = np.vstack([V + N * up[:, None], V - N * dn[:, None]]), np.vstack([tri, tri[:, ::-1] + n])
            sb = BVHTree.FromPolygons(SV.tolist(), ST.tolist())
            pr = np.array(sb.overlap(sb), int).reshape(-1, 2)
            pr = pr[pr[:, 0] < pr[:, 1]]
            a, c = ST[pr[:, 0]] % n, ST[pr[:, 1]] % n
            pr = pr[~(a[:, :, None] == c[:, None, :]).any((1, 2))]
            if not len(pr):
                break
            hit = np.unique(ST[pr.ravel()])
            if it < 3:
                for arr, ix in ((up, hit[hit < n]), (dn, hit[hit >= n] - n)):
                    arr[ix] = np.maximum(1.5e-4, 0.45 * arr[ix])
            else:                                                          # or ease the two sheets apart
                cen = SV[ST].mean(1)
                mv, w = np.zeros((n, 3)), np.zeros(n)
                for i, j in pr:
                    g = N[ST[i] % n].mean(0)
                    g = g * (1 if (cen[j] - cen[i]) @ g < 0 else -1)
                    for k in ST[i] % n:
                        mv[k] += g
                        w[k] += 1
                    for k in ST[j] % n:
                        mv[k] -= g
                        w[k] += 1
                V = V + _unit(mv) * (w > 0)[:, None] * 0.0007
                N = normals(V)
        self.crossing = len(pr)
        where = {}
        for i, j in pr:
            k = "/".join(sorted(b["names"][fp[tri_f[v % len(tri)]]] for v in (i, j)))
            where[k] = where.get(k, 0) + 1
        print(f"CLOTH {obname}: {len(tri)} faces, {self.crossing} crossings left {sorted(where.items(), key=lambda v: -v[1])[:4] if where else ''}", flush=True)
        self.V, self.N, self.up, self.dn, self.edge = V, N, up, dn, edge
        self.tri, self.tri_uv, self.tri_pan = tri, luv[tri_l], fp[tri_f]
        self._bv = {}
        # ---- two sides and a rounded rim
        fe = {}
        for f in faces:
            for a, c in zip(f, np.roll(f, -1)):
                fe[(int(a), int(c))] = 1
        open_e = [(a, c) for (a, c) in fe if (c, a) not in fe]
        keep_in = np.ones(nf, bool)
        if inner == "hem":
            band = 0.035
            fmax = np.array([edge[f].min() for f in faces])
            keep_in = fmax < band
            whole = np.zeros(nf, bool)
            mid = np.array([luv[a:a + k].mean(0) for a, k in zip(ls, lt)])
            for pn, fn in (lined or {}).items():
                whole |= (fp == b["names"].index(pn)) & fn(mid)
            keep_in |= whole
            thick_v = np.zeros(n, bool)
            for f in np.flatnonzero(whole):
                thick_v[faces[f]] = True
            dn = np.where((edge > band - 0.012) & ~thick_v, np.minimum(dn, 4e-4), dn)
        O, I = V + N * up[:, None], V - N * dn[:, None]
        out_dir = np.zeros((n, 3))
        for a, c in open_e:
            d = np.cross(_unit(V[c] - V[a]), N[a] + N[c])
            out_dir[a] += d
            out_dir[c] += d
        ov = np.array(sorted({v for e in open_e for v in e}), int)
        rimi = {int(v): 2 * n + k for k, v in enumerate(ov)}
        R_ = (O[ov] + I[ov]) / 2 + _unit(out_dir[ov]) * (0.45 * (up[ov] + dn[ov]))[:, None]
        VV = np.vstack([O, I, R_])
        FF, FUV, FM = [], [], []
        for k, f in enumerate(faces):
            q = luv[ls[k]:ls[k] + lt[k]]
            FF.append([int(v) for v in f])
            FUV.append(q)
            FM.append(fp[k])
            if keep_in[k]:
                FF.append([int(v) + n for v in f[::-1]])
                FUV.append(q[::-1])
                FM.append(fp[k])
        uv_of = {}
        for k, f in enumerate(faces):
            for j, v in enumerate(f):
                uv_of[(int(v), int(f[(j + 1) % len(f)]))] = (luv[ls[k] + j], luv[ls[k] + (j + 1) % lt[k]], fp[k])
        for a, c in open_e:
            ua, uc, p = uv_of[(a, c)]
            FF.append([a, rimi[a], rimi[c], c])
            FUV.append(np.array([ua, ua, uc, uc]))
            FF.append([rimi[a], a + n, c + n, rimi[c]])
            FUV.append(np.array([ua, ua, uc, uc]))
            FM += [p, p]
        me = bpy.data.meshes.new(obname)
        me.from_pydata(VV.tolist(), [], FF)
        me.polygons.foreach_set("use_smooth", np.ones(len(FF), bool))
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.concatenate(FUV).astype(np.float32).ravel())
        mats, FM = [mat], np.array(FM)
        mi, mid = np.zeros(len(FM), np.int32), np.array([q.mean(0) for q in FUV])
        for pn, m in (mat_by or {}).items():
            m, part = m if isinstance(m, tuple) else (m, lambda q: np.ones(len(q), bool))
            if m not in mats:
                mats.append(m)
            mi[(FM == b["names"].index(pn)) & part(mid)] = mats.index(m)
        for m in mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", mi)
        # ---- what the material reads: R worn nap, G damp, B dirt
        lap = np.zeros_like(V)
        c_ = np.zeros(n)
        for a, c in ((0, 1), (1, 2), (2, 0)):
            for i, j in ((a, c), (c, a)):
                np.add.at(lap, tri[:, i], V[tri[:, j]])
                np.add.at(c_, tri[:, i], 1)
        size = np.sqrt(0.5 * np.linalg.norm(np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]), axis=1).mean())
        ridge = -((lap / np.maximum(c_, 1)[:, None] - V) * N).sum(1) / size
        nz = noise(V * 38, 5) * 0.6 + noise(V * 90, 6) * 0.4
        w = np.clip(wear * (_ss(edge, 0.010, 0.0) * 0.9 + _ss(ridge, 0.06, 0.28) * 0.8) * (0.35 + 1.1 * nz), 0, 1)

        def blots(bl, seed):
            o = np.zeros(n)
            for x, y, z, r, s in bl:
                d = np.linalg.norm(V - np.array([x, y, z]), axis=1) / r + 0.9 * (noise(V * 14, seed) - 0.5) + 0.35 * (noise(V * 45, seed + 1) - 0.5)
                o = np.maximum(o, s * _ss(d, 1.05, 0.80))
            return o
        C = np.stack([w, blots(damp, 11), blots(dirt, 13), np.ones(n)], 1)
        ca = me.color_attributes.new("cl", "FLOAT_COLOR", "POINT")
        ca.data.foreach_set("color", np.vstack([C, C, C[ov]]).astype(np.float32).ravel())
        me.update()
        self.ob = core.link(col, obname, me)
        return self

    # -------------------------------------------------------------------------------------------- things on the cloth
    def at(self, panel, q, side=1.0, lift=0.0):
        """Pattern points (k, 2) of a panel -> places on the finished cloth, normals and the directions of pattern x and y."""
        q = np.atleast_2d(np.asarray(q, float))
        pid = self.b["names"].index(panel)
        if pid not in self._bv:
            ix = np.flatnonzero(self.tri_pan == pid)
            u = self.tri_uv[ix]
            self._bv[pid] = (ix, BVHTree.FromPolygons(np.c_[u.reshape(-1, 2), np.zeros(len(ix) * 3)].tolist(), np.arange(len(ix) * 3).reshape(-1, 3).tolist()))
        ix, bv = self._bv[pid]
        out = [np.zeros((len(q), 3)) for _ in range(4)]
        room = np.zeros(len(q))
        for i, p in enumerate(q):
            hit = bv.find_nearest(Vector((p[0], p[1], 0)))
            t = ix[hit[2]]
            a, b, c = self.tri_uv[t]
            T = np.array([b - a, c - a]).T
            try:
                Ti = np.linalg.inv(T)
            except np.linalg.LinAlgError:
                Ti = np.zeros((2, 2))
            w = Ti @ (np.asarray(hit[0])[:2] - a)
            w = np.clip(np.array([1 - w.sum(), w[0], w[1]]), 0, 1)
            w /= w.sum()
            v = self.tri[t]
            nn = _unit(w @ self.N[v])
            D = np.stack([self.V[v[1]] - self.V[v[0]], self.V[v[2]] - self.V[v[0]]], 1) @ Ti
            h = w @ (self.up[v] if side > 0 else self.dn[v])
            room[i] = h
            out[0][i], out[1][i] = w @ self.V[v] + nn * side * (h + lift), nn * side
            out[2][i], out[3][i] = _unit(D[:, 0]), _unit(D[:, 1])
        self.room = room
        return tuple(out)

    def inset(self, ref, d, n=None):
        """Pattern points along an edge "panel.edge", d metres in from it."""
        pn, _ = ref.split(".")
        E = self.pat.edge(ref)
        L = np.linalg.norm(np.diff(E, axis=0), axis=1).sum()
        q = _resample(E, n or max(2, int(L / 0.004)))
        t = _unit(np.gradient(q, axis=0))
        return pn, q + np.stack([-t[:, 1], t[:, 0]], 1) * d

    def stitches(self, col, obname, lines, mat, pitch=0.0055, length=0.0034, r=0.00032, side=1.0, seed=1):
        """Running stitches sunk a little into the cloth. lines: "panel.edge" (a hem, 9 mm in), ("panel.edge", d) or (panel, [(x, y)..])."""
        rng, out = np.random.default_rng(seed), _Soup()
        for ln in lines:
            if isinstance(ln, str):
                ln = (ln, 0.009)
            pn, q = self.inset(ln[0], ln[1]) if "." in ln[0] else ln
            q = np.asarray(q, float)
            L = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
            k = max(1, int(L / pitch))
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            mid = (np.arange(k) + 0.5) * L / k + rng.normal(0, 0.0003, k)
            pts = np.concatenate([mid + f * length / 2 for f in (-1, 0, 1)])
            Q = np.stack([np.interp(pts, s, q[:, j]) for j in range(2)], 1)
            p, nn, _, _ = self.at(pn, Q, side)
            for i in range(k):
                a, m, c = p[i] - nn[i] * r, p[i + k] + nn[i + k] * r * 1.3, p[i + 2 * k] - nn[i + 2 * k] * r
                if np.linalg.norm(a - c) < 2.5 * length:
                    out.tube([a, m, c], r, 4)
        return out.build(col, obname, mat)

    def buttons(self, col, obname, places, mat, r=0.011, thread=None, holes=4, seed=1):
        """Sewn buttons with a rim and a dished middle, at [(panel, (x, y)), ...], each tipped a little on its thread."""
        rng, out, th = np.random.default_rng(seed), _Soup(), _Soup()
        prof = np.array([(0.0, 0.20), (0.45, 0.19), (0.62, 0.24), (0.80, 0.32), (0.93, 0.28), (1.0, 0.17), (0.96, 0.05), (0.80, 0.0), (0.0, 0.0)]) * np.array([1, 0.85])
        for pn, q in places:
            p, nn, tx, ty = (a[0] for a in self.at(pn, [q]))
            nn = _unit(nn + 0.10 * rng.normal(size=3) - np.array([0, 0, 0.06]))
            a = _unit(tx - nn * (tx @ nn))
            b, g = np.cross(nn, a), rng.uniform(0, 3)
            c = p + nn * 0.0008
            out.lathe(prof * r, c, a, b, nn, 20)
            for s in range(holes // 2):
                d = (a * math.cos(g) + b * math.sin(g)) * 0.17 * r
                e = (a * -math.sin(g) + b * math.cos(g)) * 0.15 * r * (1 if s else -1)
                z = nn * 0.20 * r * 0.85
                th.tube([c + e - d + z * 0.8, c + e - d * 0.6 + z * 1.25, c + e + d * 0.6 + z * 1.25, c + e + d + z * 0.8], 0.00045, 5)
        obs = out.build(col, obname, mat)
        return obs + (th.build(col, obname + "_Thread", thread) if thread else [])

    def patch(self, col, obname, pieces, mat, thick=0.003, step=0.006, lift=0.0005, round_=0.006, sag=0.0):
        """Flaps, welts, plackets, cuffs, patches: pieces of cloth sewn on. pieces: [(panel, (x0, x1, y0, y1)), ...] in pattern metres
        or (panel, rect, side). sag: how far the lower edge stands off (an unfastened pocket flap)."""
        out = _Soup()
        for pc in pieces:
            pn, (x0, x1, y0, y1), side = pc[0], pc[1], (pc[2] if len(pc) > 2 else 1.0)
            nx, ny = max(3, int(round((x1 - x0) / step))), max(3, int(round((y1 - y0) / step)))
            X, Y = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1), indexing="ij")
            rx, ry = min(0.45, round_ / (x1 - x0)), min(0.45, round_ / (y1 - y0))
            cx, cy = np.clip(rx - np.minimum(X, 1 - X), 0, rx) / rx, np.clip(ry - np.minimum(Y, 1 - Y), 0, ry) / ry
            X = X + np.sign(0.5 - X) * rx * (1 - np.sqrt(1 - np.minimum(cy, 0.999) ** 2)) * (cx > 0)
            Q = np.stack([x0 + X * (x1 - x0), y0 + Y * (y1 - y0)], -1)
            p, nn, _, _ = self.at(pn, Q.reshape(-1, 2), side)
            p, nn = p.reshape(nx + 1, ny + 1, 3), nn.reshape(nx + 1, ny + 1, 3)
            for _ in range(2):
                p[1:-1, 1:-1] = 0.5 * p[1:-1, 1:-1] + 0.125 * (p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2])
            rim = np.minimum(np.minimum(X, 1 - X) * (x1 - x0), np.minimum(Y, 1 - Y) * (y1 - y0))
            body = lift + thick * (0.45 + 0.55 * _ss(rim, 0.0, 0.004))
            st = sag * (1 - Y) ** 1.5 * (0.6 + 0.4 * np.sin(X * 3.1))
            out.sheet(p + nn * (body + st)[..., None], p + nn * (st - 0.0012 * (sag == 0))[..., None], Q)
        return out.build(col, obname, mat)

    def fray(self, col, obname, edges, mat, length=0.02, every=0.003, r=0.00035, droop=0.6, wild=0.35, seed=1, knots=False, floor=None):
        """Loose threads from open edges ["panel.edge", ...]; knots=True ties them into the tassels of a fringe. They droop, and
        stay on this side of the colliders."""
        rng, out = np.random.default_rng(seed), _Soup()
        cb = None
        if self.cols:
            off = np.cumsum([0] + [len(c["V"]) for c in self.cols])
            cb = BVHTree.FromPolygons(np.concatenate([c["V"] for c in self.cols]).tolist(), np.concatenate([np.asarray(c["F"]) + o for c, o in zip(self.cols, off)]).tolist())
        for ref in edges:
            pn, q = self.inset(ref, 0.0005)
            _, qi = self.inset(ref, 0.006)
            L = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
            k = max(2, int(L / every))
            f = np.clip((np.arange(k) + rng.uniform(0.2, 0.8, k)) / k, 0, 1) * (len(q) - 1)
            i0 = np.minimum(f.astype(int), len(q) - 2)
            A = q[i0] + (q[i0 + 1] - q[i0]) * (f - i0)[:, None]
            B = qi[i0] + (qi[i0 + 1] - qi[i0]) * (f - i0)[:, None]
            pa, pb = self.at(pn, A, lift=-self.t * 0.5)[0], self.at(pn, B, lift=-self.t * 0.5)[0]
            for i in range(k):
                ln = length * (rng.uniform(0.75, 1.1) if knots else rng.uniform(0.2, 1.0) ** 1.6 * 1.4)
                d = _unit(pa[i] - pb[i])
                wob = rng.normal(0, wild, 3)
                pts, p = [pa[i] - d * 0.002], pa[i].copy()
                m = 6
                for s in range(m):
                    d = _unit(d + np.array([0, 0, -droop * 2.2 / m * (1 + s * 0.6)]) + wob / m + rng.normal(0, 0.35 * wild, 3))
                    p = p + d * ln / m
                    if cb is not None:
                        hq, hn, _, hd = cb.find_nearest(Vector(p), 0.03)
                        if hq is not None and (hd < r + 0.0006 or (hd < 0.012 and (Vector(p) - hq).normalized().dot(hn) < -0.7)):
                            p = np.array(hq + hn * (r + 0.0008))
                    if floor is not None:
                        p[2] = max(p[2], floor + r)
                    pts.append(p.copy())
                strands = 2 if knots else 1
                for s in range(strands):
                    j = rng.normal(0, 0.0007, (len(pts), 3)) * (np.arange(len(pts)) > 1)[:, None] if knots else 0.0
                    out.tube(np.array(pts) + j, r * (1.4 if knots else rng.uniform(0.7, 1.2)), 3, taper=not knots)
                if knots:
                    out.lathe(np.array([(0.0, -2.4), (1.6, -1.6), (2.2, 0.0), (1.6, 1.6), (0.0, 2.4)])[::-1] * r * 1.3, pts[2], *_frame(_unit(pts[3] - pts[1])), 6)
        return out.build(col, obname, mat)


def _frame(n):
    a = _unit(np.cross(n, (0, 0, 1) if abs(n[2]) < 0.9 else (1, 0, 0)))
    return a, np.cross(n, a), n


class _Soup:
    def __init__(self):
        self.V, self.F, self.U, self.n = [], [], [], 0

    def add(self, V, F, U=None):
        V = np.asarray(V, float)
        self.V.append(V)
        self.U.append(np.zeros((len(V), 2)) if U is None else np.asarray(U, float))
        self.F += [[int(i) + self.n for i in f] for f in F]
        self.n += len(V)

    def tube(self, path, r, sides=4, taper=False):
        path = np.asarray(path, float)
        m = len(path)
        t = _unit(np.gradient(path, axis=0))
        a = _unit(np.cross(t, (0.31, 0.17, 0.93)))
        b = np.cross(t, a)
        th = 2 * PI * np.arange(sides) / sides
        rr = np.full(m, r) * (np.linspace(1, 0.55, m) if taper else 1)
        V = (path[:, None] + rr[:, None, None] * (np.cos(th)[None, :, None] * a[:, None] + np.sin(th)[None, :, None] * b[:, None])).reshape(-1, 3)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        F = [(i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j) for i in range(m - 1) for j in range(sides)]
        F += [tuple(range(sides))[::-1], tuple((m - 1) * sides + j for j in range(sides))]
        self.add(V, F, np.stack([np.repeat(s, sides), np.tile(th * r, m)], 1))

    def lathe(self, prof, c, a, b, n, sides=16):
        th = 2 * PI * np.arange(sides) / sides
        V, rows = [], []
        for r, z in prof:
            rows.append([len(V)] if r < 1e-7 else list(range(len(V), len(V) + sides)))
            V += [c + n * z] if r < 1e-7 else list(c + n * z + r * (np.cos(th)[:, None] * a + np.sin(th)[:, None] * b))
        F = []
        for p, q in zip(rows, rows[1:]):
            for j in range(sides):
                k = (j + 1) % sides
                f = [p[j % len(p)], q[j % len(q)], q[k % len(q)], p[k % len(p)]]
                F.append([v for i, v in enumerate(f) if v != f[i - 1]])
        self.add(V, F)

    def sheet(self, top, bot, uv):
        nx, ny = top.shape[:2]
        i = np.arange(nx * ny).reshape(nx, ny)
        q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
        c = np.cross(top[1, 0] - top[0, 0], top[0, 1] - top[0, 0]) @ (top[0, 0] - bot[0, 0])
        q = q if c > 0 else q[:, ::-1]
        loop = np.concatenate([i[:-1, 0], i[-1, :-1], i[:0:-1, -1], i[0, :0:-1]])
        N = nx * ny
        w = [(a, a + N, b + N, b) if c > 0 else (b, b + N, a + N, a) for a, b in zip(loop, np.roll(loop, -1))]
        U = np.asarray(uv, float).reshape(-1, 2)
        self.add(np.vstack([top.reshape(-1, 3), bot.reshape(-1, 3)]), [tuple(f) for f in q] + [tuple(f[::-1] + N) for f in q] + w, np.vstack([U, U]))

    def build(self, col, name, mat):
        if not self.n:
            return []
        me = bpy.data.meshes.new(name)
        me.from_pydata(np.concatenate(self.V).tolist(), [], self.F)
        U, lv = np.concatenate(self.U), np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", U[lv].astype(np.float32).ravel())
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        me.materials.append(mat)
        me.update()
        return [core.link(col, name, me)]


# ================================================================================================================ ready patterns
def rect(w, l, h=0.012, place=None, name="cloth"):
    """A plain piece of cloth w across (weft) and l long; open edges cloth.bottom, right, top, left. Flat at z = 0 unless placed."""
    a, b = w / 2, l / 2
    p = Pattern(h)
    return p.panel(name, [("bottom", [(-a, -b), (a, -b)]), ("right", [(a, -b), (a, b)]), ("top", [(a, b), (-a, b)]), ("left", [(-a, b), (-a, -b)])],
                   place or (lambda q: np.c_[q, np.zeros(len(q))]))


def _mirror(edges, names):
    """A panel's edges for the other side of the body: x -> -x, still anticlockwise."""
    return [(names.get(e, e), [(-x, y) for x, y in reversed([tuple(q) for q in p])]) for e, p in reversed(edges)]


def bodice(h=0.012, length=0.50, neck=0.085, shoulder=0.215, slope=0.045, armhole=0.25, chest=0.255, waist=0.215, waist_at=0.40, hem=0.25, drop=0.09, overlap=0.02,
           sleeve=0.58, sleeve_w=0.185, cuff_w=0.115, cap=0.11, lapel=0.0, lapel_to=0.30, collar=None, collar_h=0.05, reach=(0.75, 0.45), lap="P"):
    """The pattern every upper garment is cut from (coat, jacket, shirt are presets of it): a back, two fronts, two-piece sleeves,
    a collar ("band" standing, "turn" turned down, None). Half widths, metres; y = 0 at the nape. Panels back, frontP and frontM (P = +x),
    sleeveF/B + P/M, collarB/P/M. lap: the front that lies on top ("P" buttons like a woman's bodice, "M" like a man's coat)."""
    S, N, A, C, L, ov = shoulder, neck, armhole + slope, chest, length, overlap
    p = Pattern(h)
    side = curve((hem, -L), ((hem + 2 * waist) / 3 if L - waist_at > 0.2 else waist, -(waist_at + (L - waist_at) * 0.25) if L - waist_at > 0.2 else -min(waist_at, L - 0.04)), (waist, -waist_at + 0.06), (C, -A))
    arm = curve((C, -A), (S - 0.012, -(slope + 0.60 * armhole)), (S - 0.014, -(slope + 0.25 * armhole)), (S, -slope))
    nb = 0.018
    right = [("sideP", side), ("armP", arm), ("shoulderP", [(S, -slope), (N, 0.0)])]
    back = [("hem", [(-hem, -L), (hem, -L)])] + right + [("neck", curve((N, 0.0), (N * 0.55, -nb), (0.0, -nb - 0.002), (-N * 0.55, -nb), (-N, 0.0)))]
    back += [(e.replace("P", "M"), q) for e, q in _mirror(right, {})]
    p.panel("back", back, flat(0.0))
    tip = (-ov - lapel, -0.045) if lapel else (-ov, -drop)
    nk = curve((N, 0.0), (N * 0.80, -drop * 0.45), (tip[0] * 0.25 + N * 0.25, -drop * 0.8 if lapel else -drop * 0.95), tip) if not lapel else [(N, 0.0), (N * 0.62, -0.055), tip]
    fe = [tip, (-ov, -lapel_to), (-ov, -L)] if lapel else [tip, (-ov, -L)]
    front = [("hem", [(-ov, -L), (hem, -L)])] + right + [("neck", nk), ("edge", fe)]
    a, b = (N - 0.012, -0.012), (-ov, -lapel_to)
    g = 0.010
    for s, pn, y in ((1, "frontP", (2.6 if lap == "P" else 1.6) * g), (-1, "frontM", (1.6 if lap == "P" else 2.6) * g)):
        ed = front if s > 0 else _mirror(front, {})
        pl = folded((s * a[0], a[1]), (s * b[0], b[1]), y, 0.010, side=-s) if lapel else flat(y)
        p.panel(pn, [(e.replace("P", ""), q) for e, q in ed], pl, flip=True, rest="place" if lapel else None)
        k = "P" if s > 0 else "M"
        p.sew(f"{pn}.side", f"back.side{k}").sew(f"{pn}.shoulder", f"back.shoulder{k}")
        if sleeve:
            W, Ls = sleeve_w, sleeve
            capc = curve((cap, -W), (cap * 0.62, -W * 0.80), (cap * 0.10, -W * 0.42), (-0.012, -W * 0.18), (0.0, 0.0))
            el = 0.03
            under, top = curve((cap, -W), ((cap + Ls) / 2, -W * 0.93 - el * 0.4), (Ls, -cuff_w - el)), curve((Ls, -el), (Ls * 0.5, 0.006), (0.0, 0.0))
            sl = [("under", under), ("cuff", [(Ls, -cuff_w - el), (Ls, -el)]), ("top", top), ("cap", capc[::-1])]
            ang = math.atan2(-(A - slope), C - S) - math.atan2(-W, cap)
            ca, sa = math.cos(ang), math.sin(ang)

            def put(q, y, s=s, ca=ca, sa=sa, fw=reach[0 if s > 0 else 1]):
                x = q[:, 0] * s                                          # the sleeve starts held out, reaching `fw` radians forward
                return np.stack([s * (S + 0.004 + x * math.cos(fw) * ca - q[:, 1] * sa), y + x * math.sin(fw), -slope + x * math.cos(fw) * sa + q[:, 1] * ca], 1)
            se = sl if s > 0 else _mirror(sl, {})
            p.panel("sleeveF" + k, se, lambda q, y=2.0 * g, put=put: put(q, y), flip=True)
            p.panel("sleeveB" + k, se, lambda q, put=put: put(q, 0.0))
            p.sew(f"sleeveF{k}.under", f"sleeveB{k}.under").sew(f"sleeveF{k}.top", f"sleeveB{k}.top")
            p.sew(f"sleeveF{k}.cap", f"{pn}.arm").sew(f"sleeveB{k}.cap", f"back.arm{k}")
    if collar:
        nl = lambda ref: np.linalg.norm(np.diff(p.edge(ref), axis=0), axis=1).sum()
        Lb, Lf = nl("back.neck"), nl("frontP.neck") * (0.62 if lapel else 1.0)
        H = collar_h
        up = collar == "band"
        pts = {"back": [(-N, 0.0), (-N * 0.55, -nb), (0.0, -nb), (N * 0.55, -nb), (N, 0.0)]}
        base = _resample(curve(*pts["back"]), 24)

        def cb(q):
            f = np.clip(q[:, 0] / Lb + 0.5, 0, 1) * 24
            i = np.minimum(f.astype(int), 23)
            c = base[i] + (base[i + 1] - base[i]) * (f - i)[:, None]
            return np.stack([c[:, 0] * (1 + (0 if up else 0.9) * q[:, 1]), np.full(len(q), -0.002 if up else -0.010), c[:, 1] + (q[:, 1] if up else -q[:, 1] * 0.96) + 0.003], 1)
        p.panel("collarB", [("neck", [(-Lb / 2, 0), (Lb / 2, 0)]), ("endP", [(Lb / 2, 0), (Lb / 2, H)]), ("top", [(Lb / 2, H), (-Lb / 2, H)]), ("endM", [(-Lb / 2, H), (-Lb / 2, 0)])], cb, flip=not up)
        p.sew("collarB.neck", "back.neck")
        for s, k, pn in ((1, "P", "frontP"), (-1, "M", "frontM")):
            E = p.edge(f"{pn}.neck")
            E = E if s > 0 else E[::-1]
            line = _resample(E, 60)[: (38 if lapel else 61)]
            m = len(line) - 1

            def cf(q, s=s, line=line, m=m, y=(0.046 if lapel else 0.034)):
                f = np.clip(q[:, 0] * s / Lf, 0, 1) * m
                i = np.minimum(f.astype(int), m - 1)
                c = line[i] + (line[i + 1] - line[i]) * (f - i)[:, None]
                t = _unit(line[i + 1] - line[i])
                o = np.stack([-t[:, 1], t[:, 0]], 1) * s
                o = o if (up is False) else -o
                out = c + o * q[:, 1:2] * 0.96
                return np.stack([out[:, 0], np.full(len(q), y), out[:, 1]], 1)
            pt = 0.30 * H if lapel else 0.0
            ed = [("neck", [(0, 0), (Lf, 0)]), ("front", [(Lf, 0), (Lf + pt, H)]), ("top", [(Lf + pt, H), (0, H)]), ("end", [(0, H), (0, 0)])]
            p.panel("collar" + k, ed if s > 0 else _mirror(ed, {}), cf, flip=(not up))
            p.sew(f"collar{k}.end", f"collarB.end{k}")
            if not lapel:
                p.sew(f"collar{k}.neck", f"{pn}.neck")
            else:
                n_ = max(4, int(Lf / h))
                for i in range(n_ + 1):
                    u = i / n_
                    p.tack("collar" + k, (s * u * Lf, 0.0), pn, line[int(round(u * m))])
    p.info = dict(kind="bodice", hang=("back", (0.0, -nb), 0.022), length=L, overlap=ov, chest=C, hem=hem, shoulder=S, neck=N, slope=slope, sleeve=sleeve, cuff=cuff_w, drop=drop, lapel_to=lapel_to)
    return p


def coat(h=0.014, length=0.98, **kw):
    """A man's heavy double-breasted coat, unbuttoned: wide lapels, turned-down collar."""
    return bodice(**{**dict(h=h, length=length, neck=0.085, shoulder=0.235, slope=0.05, armhole=0.26, chest=0.29, waist=0.275, waist_at=0.46, hem=0.335, drop=0.10, overlap=0.085, sleeve=0.63,
                            sleeve_w=0.205, cuff_w=0.15, cap=0.12, lapel=0.075, lapel_to=0.33, collar="turn", collar_h=0.085, lap="M"), **kw})


def jacket(h=0.010, length=0.50, **kw):
    """A woman's fitted day bodice with a standing collar and narrow sleeves."""
    return bodice(**{**dict(h=h, length=length, neck=0.065, shoulder=0.185, slope=0.045, armhole=0.21, chest=0.225, waist=0.175, waist_at=0.38, hem=0.225, drop=0.06, overlap=0.012, sleeve=0.55,
                            sleeve_w=0.165, cuff_w=0.095, cap=0.11, collar="band", collar_h=0.034), **kw})


def shirt(h=0.011, length=0.82, **kw):
    """A working man's shirt: full body, dropped shoulders, wide sleeves, band collar."""
    return bodice(**{**dict(h=h, length=length, neck=0.07, shoulder=0.255, slope=0.04, armhole=0.24, chest=0.31, waist=0.31, waist_at=0.45, hem=0.32, drop=0.075, overlap=0.015, sleeve=0.55,
                            sleeve_w=0.21, cuff_w=0.125, cap=0.05, collar="band", collar_h=0.032, lap="M"), **kw})


def skirt(h=0.013, length=0.88, waist=0.36, top=0.62, hem=0.95, band=0.035, gape=0.016, place=None):
    """A gathered skirt or petticoat: front and back (widths measured flat across), pulled into a waistband. place(q, y) may lay it out."""
    p = Pattern(h)
    flat_ = place or (lambda q, y: np.stack([q[:, 0], np.full(len(q), y), q[:, 1]], 1))

    def put(q, y):
        """Starts gathered already, in ripples: a seam that has to snap shut throws the cloth about."""
        g = 1 - _ss(-q[:, 1], 0.0, 0.9 * min(0.35, length))
        P = flat_(np.stack([q[:, 0] * (1 - g * (1 - waist / top) * (q[:, 1] <= 0)), q[:, 1]], 1), y)
        P[:, 1] += 0.32 * gape * np.sin(2 * PI * q[:, 0] / max(0.045, 4 * h)) * g * (q[:, 1] < -0.5 * h)
        return P
    for nm, y, fl in (("front", gape, True), ("back", 0.0, False)):
        p.panel(nm, [("hem", curve((-hem / 2, -length + 0.02), (0, -length), (hem / 2, -length + 0.02))), ("sideP", [(hem / 2, -length + 0.02), (top / 2, 0)]), ("top", [(top / 2, 0), (-top / 2, 0)]),
                     ("sideM", [(-top / 2, 0), (-hem / 2, -length + 0.02)])], lambda q, y=y: put(q, y), flip=fl)
        p.panel(nm + "Band", [("low", [(-waist / 2, 0), (waist / 2, 0)]), ("endP", [(waist / 2, 0), (waist / 2, band)]), ("top", [(waist / 2, band), (-waist / 2, band)]), ("endM", [(-waist / 2, band), (-waist / 2, 0)])],
                lambda q, y=y: flat_(q + np.array([0, 0.006]), y), flip=fl)
        p.sew(nm + ".top", nm + "Band.low")
    p.sew("front.sideP", "back.sideP").sew("front.sideM", "back.sideM").sew("frontBand.endP", "backBand.endP")
    p.info = dict(kind="skirt", length=length, hang=("backBand", (0.0, band), 0.02))
    return p


def stocking(h=0.008, length=0.62, top=0.10, ankle=0.055, foot=0.20, place=None):
    """A long knitted stocking, flat, foot and all; open at the top."""
    p = Pattern(h)
    put = place or (lambda q, y: np.stack([q[:, 0], np.full(len(q), y), q[:, 1]], 1))
    L, a, t = length, ankle / 2, top / 2
    heel, toe = -L, -L - 0.005
    sole = curve((-a - 0.006, heel + 0.05), (-a + 0.004, heel + 0.008), (a, heel), (foot * 0.6, toe + 0.002), (foot, toe + 0.018), (foot + 0.008, toe + 0.045), (foot - 0.02, toe + 0.066), (foot * 0.5, toe + 0.075), (a + 0.012, heel + 0.098), (a, heel + 0.14))
    ed = [("sole", sole), ("front", curve((a, heel + 0.14), (t * 0.95, -L * 0.45), (t, 0))), ("top", [(t, 0), (-t, 0)]), ("calf", curve((-t, 0), (-t * 1.02, -L * 0.42), (-a - 0.006, heel + 0.05)))]
    p.panel("near", ed, lambda q: put(q, 0.008), flip=True).panel("far", ed, lambda q: put(q, 0.0))
    for e in ("sole", "front", "calf"):
        p.sew("near." + e, "far." + e)
    p.info = dict(kind="stocking", hang=("far", (0.0, 0.0), 0.02))
    return p


def cape(h=0.013, length=0.62, neck=0.075, spread=150.0, collar_h=0.06):
    """A shoulder cape cut as a sector of a ring, folded in two about its back, with a turned-down collar."""
    p = Pattern(h)
    half = math.radians(spread) / 2
    r0 = neck * PI / (2 * half) * 1.25
    r1 = r0 + length
    arc = lambda r, a, b, n=40: [(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(a, b, n)]
    for s, nm in ((1, "P"), (-1, "M")):
        a, b = (0.0, half) if s > 0 else (-half, 0.0)
        ed = [("hem", arc(r1, a, b)), ("edge" if s > 0 else "back", [arc(r1, a, b)[-1], arc(r0, a, b)[-1]]), ("neck", arc(r0, b, a)), ("back" if s > 0 else "edge", [arc(r0, a, b)[0], arc(r1, a, b)[0]])]

        def put(q, s=s):
            r, t = np.hypot(q[:, 0], q[:, 1]), np.arctan2(q[:, 0], -q[:, 1]) * s
            fold = half * 0.5
            f = t > fold
            t2 = np.where(f, 2 * fold - t, t)
            yy = 0.004 + 0.030 * _ss(t, fold - 0.10, fold + 0.10)
            return np.stack([s * (r * np.sin(t2) + 0.004), yy, -r * np.cos(t2) + r0], 1)
        p.panel(nm, ed, put)
        L = r0 * half
        ce = [("neck", [(0, 0), (L, 0)]), ("front", [(L, 0), (L + 0.015, collar_h)]), ("top", [(L + 0.015, collar_h), (0, collar_h)]), ("end", [(0, collar_h), (0, 0)])]

        def cput(q, s=s, put=put):
            t = np.clip(q[:, 0] * s / r0, 0, half * 1.05)
            rr = r0 + q[:, 1] * 0.96
            w = put(np.stack([s * rr * np.sin(t), -rr * np.cos(t)], 1))
            w[:, 1] += np.where(t > half * 0.5, 0.012, -0.012)
            return w
        p.panel("collar" + nm, ce if s > 0 else _mirror(ce, {}), cput)
        p.sew(f"collar{nm}.neck", f"{nm}.neck")
    p.sew("P.back", "M.back").sew("collarP.end", "collarM.end")
    p.info = dict(kind="cape", hang=("P", (0.0, -r0), 0.03))
    return p


# ================================================================================================================ ready poses
def _stand(facing):
    f = _unit(np.array([facing[0], facing[1], 0.0]))
    return np.stack([np.cross(f, (0, 0, 1)), f, np.array([0, 0, 1.0])], 1)


def _upright(pat, at, hang_q, facing):
    """Move a pattern from its own frame so that the point hang_q (its own xyz) is at `at` and its front looks along `facing`."""
    R = _stand(facing)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = np.asarray(at, float) - R @ np.asarray(hang_q, float)
    return pat.move(M)


def on_nail(name, pat, nail, facing, fabric="serge", wall=None, colliders=(), loop=0.03, settle=80, seed=1, crumple=0.3, swing=0.0, **kw):
    """A garment hung up by the loop at its nape (or waistband) and left to collapse under its own weight. nail: the point on the
    nail the loop hangs from; facing: out of the wall; wall: a point on the wall face. Returns a Drape: call .finish(...)."""
    hang = pat.info["hang"]
    ix = pat.pick(hang)
    q = pat.build()["P"][ix].mean(0)
    _reset(pat)
    _upright(pat, np.asarray(nail, float) - np.array([0, 0, loop]), q, facing)
    cols = list(colliders) + ([slab(wall, facing)] if wall is not None else [])
    st = [dict(frames=30, gravity=0.15, pins=hang, fall=0.6), dict(frames=settle, pins=hang), dict(frames=30, pins=hang, fall=0.5)]
    return drape(pat, name, fabric, cols, st, seed=seed, crumple=crumple, **kw)


def pegged(name, pat, pegs, at, facing, fabric="linen", colliders=(), wall=None, settle=80, seed=1, crumple=0.25, gather=1.0, **kw):
    """A garment or sheet held at several points: pegs = [(pick selector, (x, y, z)), ...] (pegs on a string, two nails, hands).
    `at`: where the pattern's own origin starts. The points are carried to their places while gravity takes the rest. gather < 1 bunches what each peg holds."""
    _reset(pat)
    _upright(pat, at, (0, 0, 0), facing)
    P = pat.build()["P"]
    ix, to = [], []
    for sel, p in pegs:
        i = pat.pick(sel)
        ix.append(i)
        to.append((P[i] - P[i].mean(0)) * gather + np.asarray(p, float))
    ix, to = np.concatenate(ix), np.concatenate(to)
    ix, fi = np.unique(ix, return_index=True)
    to = to[fi]
    cols = list(colliders) + ([slab(wall, facing)] if wall is not None else [])
    st = [dict(frames=40, gravity=0.3, pins=ix, to=lambda _: to, fall=0.8), dict(frames=settle, pins=ix), dict(frames=30, pins=ix, fall=0.5)]
    return drape(pat, name, fabric, cols, st, seed=seed, crumple=crumple, **kw)


def pegged_line(name, a, b, items, fabric="linen", sag=0.06, colliders=(), seed=1, wind=0.0, slack=0.94, **kw):
    """Washing on a line from a to b: items = [(pattern, where 0..1 along the line, [pick selectors to peg])]. Returns [(Drape, pegs)].
    slack: how near the pegs stand to each other against the flat cloth (0.8 = a sheet that falls in folds)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = _unit(b - a)
    f = np.array([t[1], -t[0], 0.0])
    out = []
    for k, (pat, u, sels) in enumerate(items):
        P = pat.build()["P"]
        mids = np.array([P[pat.pick(s)].mean(0) for s in sels])
        cx = mids[:, 0].mean()
        pegs, pts = [], []
        for s, m in zip(sels, mids):
            v = u + (m[0] - cx) * slack / np.linalg.norm(b - a) * (1 if (np.cross(f, (0, 0, 1)) @ t) > 0 else -1)
            p = a + (b - a) * v - np.array([0, 0, sag * 4 * v * (1 - v)])
            pegs.append((s, p - np.array([0, 0, 0.004])))
            pts.append(p)
        at = np.mean(pts, 0) - np.array([0, 0, mids[:, 2].mean()]) - _stand(f) @ np.array([cx, 0, 0])
        out.append((pegged(f"{name}_{k}", pat, pegs, at, f, fabric, colliders, seed=seed + k, **kw), pts))
    return out


def over_edge(name, pat, a, b, fabric="linen", colliders=(), shift=0.0, skew=0.0, lift=0.03, settle=80, seed=1, crumple=0.3, gather=1.0, flipped=False, crest=None, hold=0.055, spread=(12.0, 9.0), **kw):
    """Cloth thrown over a rail, a chair back or a line from a to b: it starts as an open tent on the edge (its two sides `spread`
    degrees off the vertical: the side of larger pattern y first) and falls in.
    Pattern x runs along the edge; the pattern line y = middle + shift lies on it. gather < 1 bunches it along the edge. crest: height of
    the edge as a function of the distance from its middle (a shaped chair back). hold: every so many metres the cloth is caught on
    the edge so that it cannot slide off (0 = left to friction)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = _unit((b - a) * np.array([1, 1, 0]))
    f = np.array([-t[1], t[0], 0.0]) * (-1 if flipped else 1)
    bb = pat.build()
    UV = bb["UV"]
    y0 = 0.5 * (UV[:, 1].min() + UV[:, 1].max()) + shift
    depth = bb["P"][:, 1] - bb["P"][:, 1].min()
    half = np.linalg.norm(b - a) / 2
    mid, zt = (a + b) / 2, (max(a[2], b[2]) if crest is None else max(float(crest(v)) for v in np.linspace(-half, half, 9))) + lift
    c, s = math.cos(skew), math.sin(skew)
    x = np.median(UV[:, 0]) * 0 + UV[:, 0] * 1.0
    if pat.info.get("kind"):
        x = bb["P"][:, 0]
    y = (bb["P"][:, 2] if pat.info.get("kind") else UV[:, 1]) - y0
    X, Y = (x * c - y * s), (x * s + y * c)
    amp = math.sqrt(max(0.0, 1 / max(gather, 0.2) ** 2 - 1)) * 0.10
    wave = amp / PI * np.sin(2 * PI * X / 0.10 + 1.3 * noise(np.stack([X * 4, Y * 3, 0 * X], 1), seed) * 6) if gather < 1 else 0.0
    ripple = wave + (amp / PI if gather < 1 else 0)
    phi = np.where(Y > 0, math.radians(90 - spread[0]), math.radians(90 - spread[1]))
    sy, arc, rr = np.sign(Y), np.abs(Y), 0.03 + depth                        # every layer keeps its own length round the bend: cloth that starts
    th = np.minimum(arc / rr, phi)                                         # stretched snaps back like elastic and flings itself about
    run = np.maximum(arc - rr * phi, 0)
    out, down = rr * np.sin(th) + run * np.cos(phi) + ripple * np.sin(th), rr * np.cos(th) - 0.03 - run * np.sin(phi) + ripple * np.cos(th)
    P = mid * np.array([1, 1, 0]) + np.outer(X * gather, t) + np.outer(sy * out, f)
    P[:, 2] = zt + down
    bb["P"] = P
    ridge = np.flatnonzero(np.abs(Y) < 1.1 * pat.h)
    ze = np.full(len(ridge), float(max(a[2], b[2]))) if crest is None else np.array([crest(v) for v in X[ridge] * gather])
    to = np.c_[P[ridge, :2], ze + 0.004 + (P[ridge, 2] - P[ridge, 2].min()) * 0.6]
    st = [dict(frames=44, pins=ridge, to=lambda q: to, by=40, gravity=0.8, fall=0.45, quality=10)]     # slowly: the two sides must not swing through each other
    if hold:
        u = X[ridge] * gather
        want = np.arange(u.min() + 0.4 * hold, u.max(), hold)
        k = np.unique([int(np.argmin(np.abs(u - w) + 3 * np.abs(Y[ridge]) + 9 * depth[ridge])) for w in want if abs(w) <= half + 0.01])         # only the layer that touches the edge is caught
        rest = lambda q: np.c_[q[:, :2], ze[k] + 0.003]
        st += [dict(frames=settle, pins=ridge[k], to=rest, by=20, fall=0.6, quality=10), dict(frames=30, pins=ridge[k], to=rest, by=2, fall=0.5)]
    else:
        st += [dict(frames=settle, fall=0.6, quality=10), dict(frames=30, fall=0.5)]
    return drape(pat, name, fabric, colliders, st, seed=seed, crumple=crumple, **kw)


def heap(name, pat, at, fabric="cotton", colliders=(), hold=None, height=0.30, yaw=0.0, carry=(0.0, 0.0), settle=110, seed=1, crumple=0.8, catch=0.06, **kw):
    """A garment let fall in a careless heap at `at` (a point on the seat or floor): held up by one or two handfuls (`hold`, pick
    selectors), hung until limp, lowered and let go. carry: how far sideways the hand drags it while lowering. catch: cloth that has come
    to lie within this distance of `at` stays there, so that a heap on a small seat does not pour off it (0 = free)."""
    _reset(pat)
    b = pat.build()
    hold = hold or [pat.info.get("hang", (b["names"][0], (0.0, 0.0), 0.03))]
    ix = pat.pick(hold if isinstance(hold, list) else [hold])
    q = b["P"][ix].mean(0)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    at = np.asarray(at, float)
    size = np.ptp(b["P"][:, 2]) + np.ptp(b["P"][:, 1]) * 0.5
    top = at + np.array([0, 0, size + 0.10])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, top - R @ q
    pat.move(M)
    P = pat.build()["P"]
    if np.ptp(P[:, 2]) < 0.05:                                           # a flat cloth: pick it up by the handful
        d = np.linalg.norm(P[:, :2] - P[ix].mean(0)[:2], axis=1)
        P[:, 2] -= np.maximum(0, d - 0.02) * 0.8
        k = (0.02 + np.maximum(0, d - 0.02) * 0.6) / np.maximum(d, 0.02)
        P[:, :2] = P[ix].mean(0)[:2] + (P[:, :2] - P[ix].mean(0)[:2]) * k[:, None]
    down = np.array([carry[0], carry[1], -(size + 0.10 - height * 0.35)])
    low = dict(pins=ix, to=lambda p: p.mean(0) + (p - p.mean(0)) * 0.7 + down, by=66)
    if not catch:
        st = [dict(frames=45, pins=ix, fall=1.0), dict(frames=70, cfric=30.0, **low), dict(frames=settle, cfric=30.0), dict(frames=40, fall=0.5, cfric=30.0)]
        return drape(pat, name, fabric, colliders, st, seed=seed, crumple=crumple, **kw)
    # lower it until the first folds lie on the seat, then hold those while the rest comes down on them
    first = drape(pat, name + "_down", fabric, colliders, [dict(frames=45, pins=ix, fall=1.0), dict(frames=44, pins=ix, to=lambda p: p + down * 0.62, by=42, cfric=30.0)], seed=seed, crumple=crumple, **kw)
    b = pat.build()
    b["P"] = first.P
    d = np.linalg.norm(first.P[:, :2] - at[:2], axis=1)
    lying = np.flatnonzero((d < catch) & (first.P[:, 2] < at[2] + 0.05) & (first.P[:, 2] > at[2] - 0.01))
    lying = lying[np.argsort(d[lying])][:40]
    both = np.unique(np.concatenate([ix, lying]))
    hand = np.isin(both, ix)[:, None]
    goal = first.P[both] + np.where(hand, down * 0.38, 0.0)
    st = [dict(frames=40, pins=both, to=lambda p: goal, by=38, cfric=30.0), dict(frames=settle, pins=lying, cfric=30.0), dict(frames=40, pins=lying, fall=0.5, cfric=30.0)]
    print(f"CLOTH {name}: {len(lying)} points caught on the seat", flush=True)
    return drape(pat, name, fabric, colliders, st, seed=seed, crumple=crumple, **kw)


def _hull(hole, centre, u, n, prof, scale, nth=56):
    """A closed skin whose section is the hole's outline times scale(v) at depth v along n, v running over prof."""
    H = np.asarray(hole, float)
    th = np.linspace(0, 2 * PI, nth, endpoint=False)
    c = H.mean(0)
    seg = list(zip(H, np.roll(H, -1, 0)))
    R = []
    for t in th:
        d, best = np.array([math.cos(t), math.sin(t)]), 1e-3
        for p, q in seg:
            e = q - p
            det = -d[0] * e[1] + d[1] * e[0]
            if abs(det) > 1e-12:
                w = p - c
                r, s = (-w[0] * e[1] + w[1] * e[0]) / det, (d[0] * w[1] - d[1] * w[0]) / det
                if -1e-9 <= s <= 1 + 1e-9 and r > best:
                    best = r
        R.append(best)
    R = np.array(R)
    z = np.array([0, 0, 1.0])
    V = []
    for v in prof:
        k, rnd = scale(v)
        rr = (1 - rnd) * R * k + rnd * R.mean() * k
        V.append(centre + np.outer(c[0] + rr * np.cos(th), u) + np.outer(c[1] + rr * np.sin(th), z) + n * v)
    m = len(prof)
    V = np.vstack(V + [[V[0].mean(0)], [V[-1].mean(0)]])
    F = [t for i in range(m - 1) for j in range(nth) for t in ((i * nth + j, (i + 1) * nth + j, i * nth + (j + 1) % nth), (i * nth + (j + 1) % nth, (i + 1) * nth + j, (i + 1) * nth + (j + 1) % nth))]
    F += [(m * nth, j, (j + 1) % nth) for j in range(nth)] + [(m * nth + 1, (m - 1) * nth + (j + 1) % nth, (m - 1) * nth + j) for j in range(nth)]
    F = np.array(F)
    q = V[F[0]]
    out = np.cross(q[1] - q[0], q[2] - q[0]) @ (q.mean(0) - V.mean(0))
    return V, (F if out < 0 else F[:, ::-1])                               # faces look inwards: the cloth is inside


def wad(name, hole, centre, along, normal, fabric="sacking", size=(0.42, 0.40), inside=0.035, outside=0.045, bulge=1.22, colliders=(), h=0.011, seed=1, tight=1.07, crumple=1.0, **kw):
    """A rag stuffed in a hole: the whole cloth is crushed by a closing skin whose waist is the hole itself, then let go so that it
    swells on both sides and sags. hole: outline [(u, z), ...] about `centre` in the plane of the pane; `normal` points to the
    side that gets `inside`. colliders: the glass and frame, for the letting go."""
    u, n, c = _unit(along), _unit(normal), np.asarray(centre, float)
    H = np.asarray(hole, float)
    pat = rect(size[0], size[1], h, name="rag")
    b = pat.build()
    UV = b["UV"]
    R0 = 0.56 * math.hypot(*size) + 0.02
    cc = c + u * H.mean(0)[0] + np.array([0, 0, H.mean(0)[1]])
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, PI)
    e1, e2 = u * math.cos(a) + np.array([0, 0, math.sin(a)]), -u * math.sin(a) + np.array([0, 0, math.cos(a)])
    q3 = np.c_[UV * 7, np.zeros(len(UV))]
    b["P"] = cc + np.outer(UV[:, 0], e1) + np.outer(UV[:, 1], e2) + np.outer(0.16 * (noise(q3, seed) - 0.5) + 0.05 * (noise(q3 * 2.3, seed + 3) - 0.5), n)
    prof = np.linspace(-1, 1, 25)
    rm = np.sqrt(abs(0.5 * sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(H, np.roll(H, -1, 0)))) / PI)

    def shape(v):                                                           # v in metres along n: outside is negative
        w = v / inside if v > 0 else -v / outside
        w = min(w, 0.9999)
        cap_ = math.sqrt(1 - w ** 2.6)
        return (tight + (bulge - tight) * math.sin(min(1.0, w * 1.7) * PI / 2)) * cap_ + 1e-3, min(0.85, w * 1.2)
    depth = np.where(prof > 0, prof * inside, prof * outside)
    V1, F = _hull(H, c, u, n, depth, shape)
    d = _unit(V1 - cc - n * 0.0)
    big = cc + d * R0
    hull = dict(V=big, V1=V1, F=F, thick=0.0035, friction=0.0, push=False, inner=0.03, by=120)
    waist = lambda P: np.abs((P - c) @ n) < 0.014
    st = [dict(frames=135, gravity=0.0, colliders=[hull], quality=10, cquality=3, grip=1.0, cfric=0.0)]
    first = drape(pat, name + "_crush", fabric, (), st, seed=seed, crumple=crumple, **kw)
    b["P"] = first.P
    hold = np.flatnonzero(waist(first.P))
    st = [dict(frames=50, pins=hold, colliders=list(colliders), fall=0.8)]
    return drape(pat, name, fabric, colliders, st, seed=seed, crumple=crumple, **kw)


def stuffed(name, w, l, at, yaw=0.0, fabric="cotton", colliders=(), pressure=22.0, limp=9.0, dent=None, h=0.013, seed=1, crumple=0.5, **kw):
    """A pillow or cushion: two pieces w x l sewn all round, blown up by its stuffing (`pressure`, pascals) over `at`, dropped on what
    is below and gone limp. dent: (x, y, radius, depth) a head pressed in from above and taken away again."""
    p = Pattern(h)
    a, b = w / 2, l / 2
    ed = [("bottom", [(-a, -b), (a, -b)]), ("right", [(a, -b), (a, b)]), ("top", [(a, b), (-a, b)]), ("left", [(-a, b), (-a, -b)])]
    c, s = math.cos(yaw), math.sin(yaw)
    put = lambda q, z: np.stack([at[0] + c * q[:, 0] - s * q[:, 1], at[1] + s * q[:, 0] + c * q[:, 1], np.full(len(q), at[2] + z)], 1)
    p.panel("over", ed, lambda q: put(q, 0.012)).panel("under", ed, lambda q: put(q, 0.0), flip=True)
    for e in ("bottom", "right", "top", "left"):
        p.sew("over." + e, "under." + e)
    heavy = dict(kw.pop("over", {}), rho=0.40)                               # the feathers hang on the cloth
    cols, st = list(colliders), [dict(frames=50, pressure=pressure), dict(frames=50, pressure=limp * 1.4)]
    if dent:
        th, ph = np.meshgrid(np.linspace(0, 2 * PI, 28, endpoint=False), np.linspace(0, PI, 15), indexing="ij")
        S = np.stack([np.sin(ph) * np.cos(th) * 1.0, np.sin(ph) * np.sin(th) * 0.82, np.cos(ph)], -1).reshape(-1, 3) * dent[2]
        i = np.arange(28 * 15).reshape(28, 15)
        j = np.roll(i, -1, 0)
        F = np.concatenate([np.stack([i[:, :-1], i[:, 1:], j[:, 1:]], -1).reshape(-1, 3), np.stack([i[:, :-1], j[:, 1:], j[:, :-1]], -1).reshape(-1, 3)])
        lo = np.array([dent[0], dent[1], at[2] + dent[2] + 0.10 - dent[3]])
        st += [dict(frames=45, pressure=limp, colliders=cols + [dict(V=S + lo + np.array([0, 0, 0.16]), V1=S + lo, F=F, thick=0.003, friction=4.0, push=False, by=36)]), dict(frames=16, pressure=limp * 0.6, fall=0.5)]
    return drape(p, name, fabric, cols, st, seed=seed, crumple=crumple, over=heavy, **kw)


def folded_pile(name, w, l, folds, at, yaw=0.0, fabric="serge", colliders=(), h=0.013, seed=1, crumple=0.4, loose=0.010, **kw):
    """A cloth w wide and l long folded in `folds` + 1 layers and laid down at `at`: a shawl on a trunk, a sheet on a shelf."""
    n = folds + 1
    seg, g = l / n, max(loose, 0.0085)
    R = g / 2
    rng = np.random.default_rng(seed)
    slip = rng.normal(0, 0.006, n + 1)
    c, s = math.cos(yaw), math.sin(yaw)

    def put(q):
        t = np.clip(q[:, 1] + l / 2, 0, l)
        k = np.minimum((t / seg).astype(int), folds)
        v = t - k * seg
        d, half = np.where(k % 2 == 0, 1.0, -1.0), (seg - PI * R) / 2
        e = np.where(k < folds, np.maximum(v - 2 * half, 0), 0)            # the turn at the end of each layer, no thread stretched
        y = d * np.where(e > 0, half + R * np.sin(e / R), v - half)
        z = k * g + R * (1 - np.cos(e / R))
        x = q[:, 0] + slip[k] * _ss(np.minimum(v, seg - v), 0, 0.05)
        return np.stack([at[0] + c * x - s * y, at[1] + s * x + c * y, at[2] + 0.012 + z], 1)
    over = {"grip": 30.0, **kw.pop("over", {})}                             # its layers cling to each other
    return drape(rect(w, l, h, put), name, fabric, colliders, [dict(frames=70, fall=0.25, quality=10, cfric=30.0), dict(frames=30, fall=0.25, quality=10, cfric=30.0)],
                 seed=seed, crumple=crumple, over=over, gap=0.0048, **kw)


def _reset(pat):
    """Back to the pattern's own frame (a pattern may be posed again)."""
    pat.M, pat._built = None, None
    return pat


# ================================================================================================================ the material
def fabric(name, kind="linen", colour=(0.4, 0.36, 0.28), colour2=None, stripes=(), checks=(), wear_to=None, grime=0.35, damp=0.0, creases=0.4, thread=None, seed=0, scale=1.0):
    """A woven material (named `name`) that follows the pattern's threads: yarns by UV in metres, uneven threads, faded patches, worn
    nap where `finish` marks it (attribute cl.R), damp (cl.G, dark and slightly shiny) and dirt (cl.B). stripes: [(colour, period,
    width 0..1, offset)] along the length; checks: the same, across. damp: 0..1 all over."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    fab = FABRICS[kind]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    bs = N["Principled BSDF"]
    S = bpy.types.NodeSocket

    def put(sock, v):
        if isinstance(v, S):
            L.new(v, sock)
        elif isinstance(v, (tuple, list)):
            sock.default_value = tuple(v) + ((1.0,) if sock.type == "RGBA" and len(v) == 3 else ())
        else:
            sock.default_value = v

    def ma(op, a, b=None, c=None, clamp=False):
        x = N.new("ShaderNodeMath")
        x.operation, x.use_clamp = op, clamp
        for s, v in zip(x.inputs, (a, b, c)):
            if v is not None:
                put(s, v)
        return x.outputs[0]

    def step(v, a, b, c=0.0, d=1.0):
        x = N.new("ShaderNodeMapRange")
        x.interpolation_type = "SMOOTHSTEP"
        for k, w in (("Value", v), ("From Min", a), ("From Max", b), ("To Min", c), ("To Max", d)):
            put(x.inputs[k], w)
        return x.outputs[0]

    def mix(f, a, b, blend="MIX"):
        x = N.new("ShaderNodeMix")
        x.data_type, x.blend_type = "RGBA", blend
        put(x.inputs[0], f)
        put(x.inputs[6], a)
        put(x.inputs[7], b)
        return x.outputs[2]

    def tex(vec, scale, detail=3.0, rough=0.55, sc=(1, 1, 1)):
        mp = N.new("ShaderNodeMapping")
        L.new(vec, mp.inputs[0])
        mp.inputs["Scale"].default_value = sc
        mp.inputs["Location"].default_value = (3.1 * seed, 1.7 * seed, 0)
        x = N.new("ShaderNodeTexNoise")
        L.new(mp.outputs[0], x.inputs["Vector"])
        x.inputs["Scale"].default_value, x.inputs["Detail"].default_value, x.inputs["Roughness"].default_value = scale, detail, rough
        return x.outputs["Fac"]
    tc = N.new("ShaderNodeTexCoord")
    uv, ob = tc.outputs["UV"], tc.outputs["Object"]
    sp = N.new("ShaderNodeSeparateXYZ")
    L.new(uv, sp.inputs[0])
    u, v = sp.outputs[0], sp.outputs[1]
    at = N.new("ShaderNodeAttribute")
    at.attribute_name = "cl"
    ac = N.new("ShaderNodeSeparateColor")
    L.new(at.outputs["Color"], ac.inputs[0])
    worn, wet, dirt = ac.outputs[0], ac.outputs[1], ac.outputs[2]
    p = fab["pitch"] * scale
    tu = tex(uv, 1.0, 2.0, 0.6, (1 / (p * 1.3), 1 / (p * 26), 1))              # each warp thread keeps its own tone along its length
    tv = tex(uv, 1.0, 2.0, 0.6, (1 / (p * 26), 1 / (p * 1.3), 1))
    w0 = 2 * PI / p
    su, sv = ma("SINE", ma("MULTIPLY", u, w0)), ma("SINE", ma("MULTIPLY", v, w0))
    kindw = fab["weave"]
    if kindw == "twill":
        weave = ma("MULTIPLY_ADD", ma("SINE", ma("MULTIPLY", ma("ADD", u, ma("MULTIPLY", v, 1.0)), w0 * 0.72)), 0.5, 0.5)
    elif kindw == "knit":
        rib = ma("ABSOLUTE", su)
        weave = ma("MULTIPLY_ADD", ma("SINE", ma("ADD", ma("MULTIPLY", v, w0 * 1.1), ma("MULTIPLY", rib, 1.8))), 0.3, ma("MULTIPLY", rib, 0.6))
    elif kindw in ("felt", "pile"):
        weave = tex(uv, 1.0 / p, 3.0, 0.7)
    else:
        weave = ma("MULTIPLY_ADD", ma("MULTIPLY", su, sv), 0.5, 0.5)
    fibre = tex(uv, 2.4 / p, 2.0, 0.7)
    slub = ma("ADD", ma("MULTIPLY", tu, 0.5), ma("MULTIPLY", tv, 0.5))
    c2 = colour2 or tuple(min(1.0, c * 1.4 + 0.003) for c in colour)
    big = tex(ob, 5.0, 5.0, 0.62)
    col = mix(step(big, 0.3, 0.72), colour, c2)
    for axis, items in ((u, stripes), (v, checks)):
        for it in items:
            cc, per, wd, of = (tuple(it) + (0.0,))[:4] if len(it) < 4 else it
            fr = ma("FRACT", ma("DIVIDE", ma("ADD", axis, 50 * per + of), per))
            edge_ = min(0.12, 0.35 * p / per)
            col = mix(ma("MULTIPLY", step(ma("ABSOLUTE", ma("SUBTRACT", fr, 0.5)), wd / 2 + edge_, wd / 2 - edge_), 0.92), col, cc)
    tone = ma("MULTIPLY_ADD", ma("SUBTRACT", slub, 0.5), 1.5 * fab["slub"], 1.0)
    grey = N.new("ShaderNodeCombineColor")
    for s in grey.inputs[:3]:
        put(s, ma("MULTIPLY", tone, ma("MULTIPLY_ADD", weave, {"twill": 0.20, "felt": 0.55}.get(kindw, 0.34), {"twill": 0.88, "felt": 0.70}.get(kindw, 0.80))))
    col = mix(1.0, col, grey.outputs[0], "MULTIPLY")
    lum = sum(colour) / 3
    wt = wear_to or tuple(min(1.0, c * 1.7 + 0.35 * lum + 0.014) for c in colour)
    col = mix(ma("MULTIPLY", worn, 0.8), col, wt)
    gr = step(tex(ob, 3.2, 6.0, 0.66), 0.42, 0.80, 0.0, grime)
    col = mix(ma("MAXIMUM", gr, ma("MULTIPLY", dirt, 0.85)), col, mix(1.0, col, (0.30, 0.235, 0.16), "MULTIPLY"))
    wetn = ma("MAXIMUM", wet, ma("MULTIPLY", damp, step(tex(ob, 4.0, 4.0, 0.6), 0.25, 0.75, 0.55, 1.0)), clamp=True)
    tide = ma("MULTIPLY", step(wet, 0.02, 0.22), step(wet, 0.60, 0.30))          # the brown line a drying stain leaves
    col = mix(ma("MULTIPLY", tide, 0.35), col, mix(1.0, col, (0.50, 0.38, 0.24), "MULTIPLY"))
    col = mix(wetn, col, mix(1.0, col, (0.42, 0.40, 0.38), "MULTIPLY"))
    aon = N.new("ShaderNodeAmbientOcclusion")
    aon.inputs["Distance"].default_value, aon.samples = 0.035, 5
    col = mix(0.45, col, aon.outputs["Color"], "MULTIPLY")
    put(bs.inputs["Base Color"], col)
    put(bs.inputs["Roughness"], ma("MULTIPLY_ADD", wetn, -0.25, fab["rough"]))
    put(bs.inputs["Specular IOR Level"], ma("MULTIPLY_ADD", wetn, 0.12, 0.14))
    put(bs.inputs["Sheen Weight"], ma("MULTIPLY", fab["sheen"], ma("SUBTRACT", 1.0, ma("MAXIMUM", wetn, ma("MULTIPLY", worn, 0.7)))))
    bs.inputs["Sheen Roughness"].default_value = 0.35 if kindw == "pile" else 0.5
    put(bs.inputs["Sheen Tint"], tuple(min(1.0, 0.25 + 2.2 * c) for c in colour))
    # relief: yarns, uneven threads, and the small crumples finer than the solved mesh
    hgt = ma("ADD", ma("MULTIPLY", weave, {"twill": 0.26, "felt": 0.9}.get(kindw, 0.55)), ma("ADD", ma("MULTIPLY", slub, 0.7 * fab["slub"]), ma("MULTIPLY", fibre, 0.35)))
    b1 = N.new("ShaderNodeBump")
    b1.inputs["Strength"].default_value, b1.inputs["Distance"].default_value = 0.65, 0.45 * p
    L.new(hgt, b1.inputs["Height"])
    if creases:
        r1 = ma("ABSOLUTE", ma("SUBTRACT", tex(uv, 26.0, 3.0, 0.5), 0.5))
        r2 = ma("ABSOLUTE", ma("SUBTRACT", tex(uv, 60.0, 2.0, 0.5, (1.0, 0.6, 1)), 0.5))
        b2 = N.new("ShaderNodeBump")
        b2.inputs["Strength"].default_value, b2.inputs["Distance"].default_value = creases, 0.006
        L.new(ma("ADD", ma("MINIMUM", r1, 0.12), ma("MULTIPLY", ma("MINIMUM", r2, 0.10), 0.45)), b2.inputs["Height"])
        L.new(b2.outputs[0], b1.inputs["Normal"])
    L.new(b1.outputs[0], bs.inputs["Normal"])
    return m


def plain(name, colour, rough=0.5, spec=0.3, bump=0.0):
    """A simple material for threads, buttons, string and pegs."""
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    nz = nt.nodes.new("ShaderNodeTexNoise")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = 160.0, 3.0
    mx = nt.nodes.new("ShaderNodeMix")
    mx.data_type = "RGBA"
    nt.links.new(nz.outputs["Fac"], mx.inputs[0])
    mx.inputs[6].default_value = tuple(c * 0.6 for c in colour) + (1,)
    mx.inputs[7].default_value = tuple(min(1, c * 1.3) for c in colour) + (1,)
    nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value, b.inputs["Specular IOR Level"].default_value = rough, spec
    if bump:
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = bump, 0.0006
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs[0], b.inputs["Normal"])
    return m
