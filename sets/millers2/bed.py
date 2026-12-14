"""millers2 bed: the bedstead, its rumpled bedding, what lies under it, and the tin trunk with a folded shawl.

Contract: build(col, spec), TEST_VIEWS. Deterministic; touches nothing it did not make (no scene reset, no render settings, the frame
is never moved). Everything that is soft is made here in numpy: the mattress is a lumpy straw tick (a rounded box pushed about by
fbm, sag, a pressed hollow and button dimples); the sheet, the two blankets and the crochet cover are real cloth, dropped on the
mattress, the pillows and each other in a small position-based cloth solver that runs inside build() (gravity, friction, stretch,
shear and bend constraints, the real colliders of the bed, and nearest-point collision against the layer below), then thickened,
hemmed, creased by finer wrinkles and written out as plain meshes. Their UV coordinates are the flat cloth, so weave and stripes
stay with the cloth however it is bunched.
"""
import math
import random

import bmesh  # noqa: F401  (kept for the wood helpers below)
import bpy
import numpy as np

PI, TAU = math.pi, 2 * math.pi
PRE, MPRE = "MILLERS2_Bed_", "MAT_millers2_bed_"

# ------------------------------------------------------------------------------------------------ layout
FLOOR = -0.003
MX0, MX1, MY0, MY1, MZ0, MZ1 = 0.872, 1.784, -1.725, 0.05, 0.31, 0.52      # the mattress box (its top edge height is the spec 0.52)
MR = 0.065                                                                  # its rounded edge
MCX, MCY = 0.5 * (MX0 + MX1), 0.5 * (MY0 + MY1)
POSTS_X = (0.88, 1.77)
HEAD_Y, FOOT_Y = -1.76, 0.09
WALL_X = 1.812                                                              # the partition face the bed leans on
BUTTONS = [(x, y) for j, y in enumerate((-1.50, -1.17, -0.84, -0.51, -0.18)) for x in ((0.99, 1.30, 1.61) if j % 2 == 0 else (1.145, 1.455))]


# ------------------------------------------------------------------------------------------------ small maths
class Noise:
    """Smooth value noise from random plane waves (deterministic from the seed); call with (N, 3) points."""

    def __init__(self, seed, octaves=5, m=7):
        r = np.random.RandomState(seed)
        k = r.normal(size=(octaves, m, 3))
        self.k = k / np.linalg.norm(k, axis=2, keepdims=True)
        self.ph = r.uniform(0, TAU, size=(octaves, m))
        self.fr = r.uniform(0.7, 1.4, size=(octaves, m))
        self.m = m

    def __call__(self, P, f0=1.0, octs=4, gain=0.5, ridged=False):
        P = np.asarray(P, float).reshape(-1, 3)
        out, amp, f = np.zeros(len(P)), 1.0, f0
        for o in range(min(octs, len(self.k))):
            w = np.sin(TAU * f * self.fr[o] * (P @ self.k[o].T) + self.ph[o])
            v = w.sum(axis=1) / math.sqrt(self.m)
            out += amp * (1.0 - 2.0 * np.abs(np.tanh(v * 0.9)) if ridged else v)
            amp *= gain
            f *= 2.03
        return out


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def gauss(d2, s):
    return np.exp(-d2 / (2 * s * s))


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def bilerp(Hgrid, x0, y0, step, x, y):
    """Bilinear sample of a heightfield grid [ix, iy] with origin (x0, y0)."""
    fx, fy = (np.asarray(x) - x0) / step, (np.asarray(y) - y0) / step
    nx, ny = Hgrid.shape
    ix, iy = np.clip(np.floor(fx).astype(int), 0, nx - 2), np.clip(np.floor(fy).astype(int), 0, ny - 2)
    tx, ty = np.clip(fx - ix, 0, 1), np.clip(fy - iy, 0, 1)
    return (Hgrid[ix, iy] * (1 - tx) * (1 - ty) + Hgrid[ix + 1, iy] * tx * (1 - ty) + Hgrid[ix, iy + 1] * (1 - tx) * ty + Hgrid[ix + 1, iy + 1] * tx * ty)


# ------------------------------------------------------------------------------------------------ the mattress as a function
_MN = Noise(11)


def mat_dent(x, y):
    """Everything that changes the mattress top from a plain rounded box: the sag where it is slept on, the pressed hollow of a
    body, the pillow's dent, the buttons, the lumps of the straw."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = -0.030 * gauss(((x - 1.30) / 0.40) ** 2 + ((y + 0.80) / 0.60) ** 2, 1.0)                       # general sag
    u, v = x - 1.24, y + 0.88                                                                          # the hollow of a body, a little aslant
    ca, sa = math.cos(0.22), math.sin(0.22)
    uu, vv = ca * u + sa * v, -sa * u + ca * v
    d += -0.034 * gauss((uu / 0.25) ** 2 + (vv / 0.50) ** 2, 1.0) * smoothstep(-1.2, -0.4, y)
    d += -0.014 * gauss(((x - 1.31) / 0.30) ** 2 + ((y + 1.40) / 0.22) ** 2, 1.0)                      # under the pillow
    d += -0.012 * smoothstep(1.62, 1.784, x) * 0.0                                                     # (east edge is the partition's)
    bt = np.zeros_like(x)
    for bx, by in BUTTONS:
        r2 = (x - bx) ** 2 + (y - by) ** 2
        bt += -0.017 * gauss(r2, 0.014) + 0.0045 * gauss(r2, 0.05)                                     # dimple, puffed ring round it
    P = np.stack([x, y, np.zeros_like(x)], -1)
    n1 = _MN(P, 3.5, 3, 0.55) * 0.0055                                                                 # straw lumps, several scales
    n2 = _MN(P + 5.0, 11.0, 2, 0.5) * 0.0016
    return d + bt + (n1 + n2).reshape(x.shape) * 1.0


def rbox_top(x, y):
    """Top of the plain rounded box (z of the surface over (x, y); MZ1 - MR beyond its edge)."""
    dx = np.maximum(np.maximum(MX0 + MR - x, x - (MX1 - MR)), 0.0)
    dy = np.maximum(np.maximum(MY0 + MR - y, y - (MY1 - MR)), 0.0)
    d = np.hypot(dx, dy)
    return np.where(d < MR, MZ1 - MR + np.sqrt(np.maximum(MR * MR - d * d, 0.0)), MZ1 - MR - 0.5 * (d - MR))


def mat_top(x, y):
    return rbox_top(x, y) + mat_dent(x, y) * smoothstep(0.0, 1.0, np.clip(1.4 - 0.0 * x, 0, 1))


def sdf_rbox(P, lo, hi, r):
    """Signed distance (negative inside) to the box lo..hi with its edges rounded by r."""
    c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
    q = np.abs(P - c) - (h - r)
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0) - r


def sdf_box(P, lo, hi, r=0.0):
    return sdf_rbox(P, np.asarray(lo, float), np.asarray(hi, float), r)


_DENT = {}


def mat_dent_fast(x, y):
    """mat_dent from a 6 mm grid (the solver asks for it a hundred thousand times)."""
    if "g" not in _DENT:
        gx = np.arange(0.84, 1.82, 0.006)
        gy = np.arange(-1.76, 0.09, 0.006)
        X, Y = np.meshgrid(gx, gy, indexing="ij")
        _DENT["g"] = mat_dent(X, Y)
        _DENT["o"] = (gx[0], gy[0])
    return bilerp(_DENT["g"], _DENT["o"][0], _DENT["o"][1], 0.006, x, y)


def sdf_mattress(P):
    z = P[:, 2] - mat_dent_fast(P[:, 0], P[:, 1]) * smoothstep(MZ0 + 0.03, MZ1, P[:, 2])
    Q = np.stack([P[:, 0], P[:, 1], z], -1)
    return sdf_rbox(Q, np.array([MX0, MY0, MZ0]), np.array([MX1, MY1, MZ1]), MR)


# ------------------------------------------------------------------------------------------------ the cloth solver
class Cloth:
    """A rectangular cloth of nu x nv particles `h` apart (rest state), position-based dynamics in numpy."""

    def __init__(self, nu, nv, h, P0, thick, name="cloth"):
        self.nu, self.nv, self.h, self.thick, self.name = nu, nv, h, thick, name
        self.P = np.array(P0, float).reshape(nu, nv, 3)
        self.Pold = self.P.copy()
        self.pin = np.zeros((nu, nv), bool)
        self.contact = np.zeros((nu, nv), bool)
        self.cn = np.zeros((nu, nv, 3))
        self.k_bend = 0.22
        self.side = np.zeros(nu * nv)                     # which face of the layer below each particle first met

    # ---- constraints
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

    # ---- the step
    def step(self, dt, colliders, iters=10, extra=24, damp=0.985, grav=9.81, mu=0.75, vmax=0.0065):
        P, Po = self.P, self.Pold
        V = (P - Po) * damp
        V[..., 2] -= grav * dt * dt
        sp = np.linalg.norm(V, axis=-1, keepdims=True)
        V *= np.minimum(1.0, vmax / np.maximum(sp, 1e-12))               # never faster than a margin a step, so nothing tunnels
        new = P + V
        new[self.pin] = P[self.pin]
        self.Pold = P.copy()
        self.P = new
        for it in range(iters):
            self.relax(self.P, k_bend=self.k_bend)
            if it % 4 == 3 or it == iters - 1:
                self.collide(colliders, mu)
            self.P[self.pin] = self.Pold[self.pin]
        for it in range(extra):                          # stretch only: a cloth does not give under its own hang
            for ax in (0, 1):
                for s in (0, 1):
                    self._pairs(self.P, ax, 1, s, self.h, 1.0)
            if it % 6 == 5:
                self.collide(colliders, mu)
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
            m = np.where(nrm[:, 2:3] > 0.5, mu, 0.35 * mu)                     # sticks on what it lies on, slides down a side
            flat[idx] -= m * dt_
            contact[idx] = True
        self.contact = contact.reshape(self.nu, self.nv)

    def strain(self):
        P = self.P
        eu = np.linalg.norm(P[1:] - P[:-1], axis=-1) / self.h
        ev = np.linalg.norm(P[:, 1:] - P[:, :-1], axis=-1) / self.h
        return eu, ev


def sdf_collider(sdf, margin, band=0.12):
    """A collider from a signed distance: points closer than `margin` are pushed out along its gradient."""
    def col(Pf, cloth):
        d = sdf(Pf)
        idx = np.nonzero(d < margin)[0]
        if len(idx) == 0:
            return None
        Q = Pf[idx]
        e = 0.004
        g = np.stack([sdf(Q + np.array([e, 0, 0])) - sdf(Q - np.array([e, 0, 0])), sdf(Q + np.array([0, e, 0])) - sdf(Q - np.array([0, e, 0])),
                      sdf(Q + np.array([0, 0, e])) - sdf(Q - np.array([0, 0, e]))], -1)
        n = unit(g)
        dd = d[idx][:, None]
        return idx, Q + n * (margin - dd), n
    return col


def height_collider(Hfun, margin):
    """A collider from a top surface Hfun(x, y) (nan = none): a particle below it is lifted to it."""
    def col(Pf, cloth):
        H = Hfun(Pf[:, 0], Pf[:, 1])
        idx = np.nonzero(np.isfinite(H) & (Pf[:, 2] < H + margin) & (Pf[:, 2] > H - 0.09))[0]
        if len(idx) == 0:
            return None
        Q = Pf[idx].copy()
        Q[:, 2] = H[idx] + margin
        n = np.zeros_like(Q)
        n[:, 2] = 1.0
        return idx, Q, n
    return col


def cloud_collider(S, N, margin, tree=None):
    """Nearest-point collision against another cloth's surface points S with normals N."""
    try:
        from mathutils.kdtree import KDTree
        kd = KDTree(len(S))
        for i, p in enumerate(S):
            kd.insert((float(p[0]), float(p[1]), float(p[2])), i)
        kd.balance()

        def nearest(Q):
            out = np.empty(len(Q), int)
            dist = np.empty(len(Q))
            for i, q in enumerate(Q):
                _, j, dd = kd.find((float(q[0]), float(q[1]), float(q[2])))
                out[i], dist[i] = j, dd
            return dist, out
    except ImportError:
        from scipy.spatial import cKDTree
        ck = cKDTree(S)

        def nearest(Q):
            return ck.query(Q)

    def col(Pf, cloth):
        dist, j = nearest(Pf)
        idx = np.nonzero(dist < margin * 1.5)[0]
        if len(idx) == 0:
            return None
        q, n = S[j[idx]], N[j[idx]]
        s_now = np.sign(((Pf[idx] - q) * n).sum(-1))
        s_now[s_now == 0] = 1.0
        known = cloth.side[idx]
        cloth.side[idx] = np.where(known == 0, s_now, known)
        nn = n * cloth.side[idx][:, None]
        gap = ((Pf[idx] - q) * nn).sum(-1, keepdims=True)
        return idx, Pf[idx] + nn * np.maximum(margin - gap, 0.0), nn
    return col


def grid_normals(P):
    """Vertex normals of a (nu, nv, 3) grid, pointing the way u x v does."""
    du = np.gradient(P, axis=0)
    dv = np.gradient(P, axis=1)
    return unit(np.cross(du, dv))


def upsample(P, f=2):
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


# ------------------------------------------------------------------------------------------------ the bed's hard colliders
def frame_boxes():
    """(lo, hi) boxes of the bedstead that bedding can touch."""
    return [((0.885, -1.73, 0.20), (0.912, 0.06, 0.31)), ((1.738, -1.73, 0.20), (1.765, 0.06, 0.31)),
            ((0.85, -1.795, 0.52), (1.80, -1.735, 1.02)),                                        # head: boards and shaped board
            ((0.85, 0.062, 0.54), (1.80, 0.108, 0.80)),                                            # foot rails
            ((0.85, -1.795, 0.0), (0.91, -1.73, 1.10)), ((1.74, -1.795, 0.0), (1.80, -1.73, 1.10)),
            ((0.85, 0.06, 0.0), (0.91, 0.12, 0.82)), ((1.74, 0.06, 0.0), (1.80, 0.12, 0.82)),
            ((0.27, -1.78, 0.0), (0.73, -1.32, 0.70))]                                           # the bedside table


def static_colliders(margin):
    cols = [sdf_collider(sdf_mattress, margin + 0.0065)]               # the tick's straw lumps stand a few mm proud of the smooth shape
    for lo, hi in frame_boxes():
        lo_, hi_ = np.array(lo), np.array(hi)
        cols.append(sdf_collider(lambda P, lo_=lo_, hi_=hi_: sdf_box(P, lo_, hi_, 0.01), margin))
    cols.append(height_collider(lambda x, y: np.full(np.shape(x), 0.0), margin + 0.002))             # the floor

    def walls(Pf, cloth):
        idx = np.nonzero((Pf[:, 0] > WALL_X - margin) | (Pf[:, 1] < -1.835 + margin))[0]
        if len(idx) == 0:
            return None
        Q = Pf[idx].copy()
        n = np.zeros_like(Q)
        e = Q[:, 0] > WALL_X - margin
        Q[e, 0] = WALL_X - margin
        n[e, 0] = -1.0
        s = Q[:, 1] < -1.835 + margin
        Q[s, 1] = -1.835 + margin
        n[s, 1] = 1.0
        return idx, Q, n
    cols.append(walls)
    return cols


def start_grid(nu, nv, h, x0, y0, z0, yaw=0.0, squeeze=None, amp=0.0, lam=0.12, seed=0, warp=0.03, lift=None):
    """A flat cloth over the bed, optionally compressed along y into pleats: squeeze(v01) is the share of the length kept
    (1 = flat), amp the pleat height, lam their wavelength."""
    r = np.random.RandomState(seed)
    nz = Noise(seed + 100)
    uu, vv = np.meshgrid(np.arange(nu) * h, np.arange(nv) * h, indexing="ij")
    L = (nv - 1) * h
    if squeeze is None:
        ys = vv
    else:
        t = np.linspace(0, 1, 400)
        k = squeeze(t)
        cum = np.concatenate([[0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(t))]) * L
        ys = np.interp(vv / L, t, cum)
    z = np.full_like(uu, z0)
    if amp > 0:
        pts = np.stack([uu, ys, np.zeros_like(uu)], -1).reshape(-1, 3)
        ph = (ys + warp * nz(pts, 1.6, 2).reshape(uu.shape) * 6 + 0.35 * uu * np.sin(0.7 * ys * 6)) / lam
        a = amp * (1 - 0.35 * (ys / max(ys.max(), 1e-6)))                                  # taller towards the foot end (large y)
        a = amp * np.ones_like(ys) if squeeze is None else amp * (1.0 - squeeze(vv / L)) * 2.2
        z = z0 + a * np.sin(TAU * ph) + 0.012 * nz(pts, 6.0, 2).reshape(uu.shape)
    if lift is not None:
        z = z + lift(uu, vv)
    P = np.stack([uu - uu.mean(), ys - ys.mean(), z], -1)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    xy = P[..., :2] @ R.T
    P[..., 0], P[..., 1] = xy[..., 0] + x0, xy[..., 1] + y0
    return P


def drop(cloth, colliders, steps=140, dt=1 / 40, iters=10, extra=24, damp=0.97, mu=0.97, report=False):
    for i in range(steps):
        cloth.step(dt, colliders, iters=iters, extra=extra, damp=damp, mu=mu)
    # a last stretch pass keeps the hang from sagging longer than the cloth is
    for _ in range(30):
        cloth.relax(cloth.P, 1.0, 0.3, 0.0, bend_on=False)
    cloth.collide(colliders, 0.0)
    cloth.Pold = cloth.P.copy()
    eu, ev = cloth.strain()
    if report:
        print(f"  {cloth.name}: stretch u mean {eu.mean():.3f} max {eu.max():.3f}; v mean {ev.mean():.3f} max {ev.max():.3f}; "
              f"min z {cloth.P[..., 2].min():.3f}")
    return cloth


def surface_cloud(cloth, f=2):
    U = upsample(cloth.P, f)
    return U.reshape(-1, 3), grid_normals(U).reshape(-1, 3), U


# ------------------------------------------------------------------------------------------------ cloth -> a thick, hemmed, wrinkled mesh
def cloth_mesh(P, h, thick, f=3, wrinkle=0.0015, hem=0.02, hem_k=0.9, seed=0, fold_up=True):
    """The solver's grid P (nu, nv, 3) as a closed solid mesh. Returns V (n, 3), F (m, 4) quads, UV (n, 2) in metres of flat cloth,
    plus dict(top=index grid, N=normals, hemmask=...). Finer wrinkles (ridged noise, only ever outwards) are added on the way."""
    U = upsample(P, f)
    nu, nv = U.shape[:2]
    hh = h / f
    ii, jj = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    edge = np.minimum(np.minimum(ii, nu - 1 - ii), np.minimum(jj, nv - 1 - jj)) * hh
    N = grid_normals(U)
    if wrinkle > 0:
        nz = Noise(seed + 7, 4, 6)
        pts = U.reshape(-1, 3)
        mask = smoothstep(-0.35, 0.6, nz(pts + 3.0, 1.8, 2)).reshape(nu, nv)
        w = np.abs(np.tanh(0.9 * nz(pts, 9.0, 3, 0.5))) * 0.62 + np.abs(np.tanh(0.9 * nz(pts + 9.0, 24.0, 2, 0.5))) * 0.38
        w = w.reshape(nu, nv) * (0.35 + 0.65 * mask)
        U = U + N * (wrinkle * w * smoothstep(0.0, 0.012, edge))[..., None]
        N = grid_normals(U)
    hm = 1.0 - smoothstep(0.55 * hem, hem, edge)
    t = thick * (1.0 + hem_k * hm)
    top = U + N * (0.5 * t)[..., None]
    bot = U - N * (0.5 * t)[..., None]
    # the rim ring: boundary vertices walked anticlockwise seen from +N (u to the right, v up)
    bi = [(i, 0) for i in range(nu - 1)] + [(nu - 1, j) for j in range(nv - 1)] + [(i, nv - 1) for i in range(nu - 1, 0, -1)] + [(0, j) for j in range(nv - 1, 0, -1)]
    bi = np.array(bi)
    nb = len(bi)
    inner = np.clip(bi + np.array([[1 if i == 0 else (-1 if i == nu - 1 else 0), 1 if j == 0 else (-1 if j == nv - 1 else 0)] for i, j in bi]), 0, [nu - 1, nv - 1])
    out_dir = unit(U[bi[:, 0], bi[:, 1]] - U[inner[:, 0], inner[:, 1]])
    mid = U[bi[:, 0], bi[:, 1]] + out_dir * (0.30 * t[bi[:, 0], bi[:, 1]])[:, None]
    n2 = nu * nv
    V = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3), mid])
    UVg = np.stack([ii * hh, jj * hh], -1).reshape(-1, 2)
    UV = np.concatenate([UVg, UVg, UVg[bi[:, 0] * nv + bi[:, 1]]])
    idx = np.arange(n2).reshape(nu, nv)
    quad = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    Ft, Fb = quad, (quad[:, ::-1] + n2)
    bt, bb = idx[bi[:, 0], bi[:, 1]], idx[bi[:, 0], bi[:, 1]] + n2
    mm = 2 * n2 + np.arange(nb)
    nxt = np.roll(np.arange(nb), -1)
    # outward from the top edge: top_k, mid_k, mid_k+1, top_k+1 and mid_k, bot_k, bot_k+1, mid_k+1 (checked in the tests)
    Fr1 = np.stack([bt, mm, mm[nxt], bt[nxt]], -1)
    Fr2 = np.stack([mm, bb, bb[nxt], mm[nxt]], -1)
    F = np.concatenate([Ft, Fb, Fr1, Fr2])
    return V, F, UV, dict(U=U, N=N, n2=n2, nu=nu, nv=nv, top=idx)


# ------------------------------------------------------------------------------------------------ meshes: lattices, the mattress
def lattice_axis(a, b, r, fine, coarse):
    """Coordinates a..b, finer within r of each end (for the rounded edges), coarse between."""
    n0 = max(3, int(round(r / fine)))
    m = max(2, int(round((b - a - 2 * r) / coarse)))
    return np.unique(np.round(np.concatenate([np.linspace(a, a + r, n0 + 1), np.linspace(a + r, b - r, m + 1), np.linspace(b - r, b, n0 + 1)]), 6))


def box_surface(xs, ys, zs):
    """Vertices and outward quads of the surface of the lattice xs x ys x zs: returns V (n, 3), F (m, 4)."""
    nx, ny, nz = len(xs), len(ys), len(zs)
    vid = -np.ones((nx, ny, nz), int)
    I, J, K = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    onsurf = (I == 0) | (I == nx - 1) | (J == 0) | (J == ny - 1) | (K == 0) | (K == nz - 1)
    vid[onsurf] = np.arange(onsurf.sum())
    V = np.stack([xs[I[onsurf]], ys[J[onsurf]], zs[K[onsurf]]], -1)
    F = []

    def face(sl, order):
        q = vid[sl]
        quad = np.stack([q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]], -1).reshape(-1, 4)
        F.append(quad if order else quad[:, ::-1])
    face((slice(None), slice(None), nz - 1), True)       # +z (u = x, v = y: counter-clockwise from above)
    face((slice(None), slice(None), 0), False)
    face((slice(None), ny - 1, slice(None)), False)      # +y: (x, z) -> reversed so the normal is +y
    face((slice(None), 0, slice(None)), True)
    face((nx - 1, slice(None), slice(None)), True)       # +x: (y, z)
    face((0, slice(None), slice(None)), False)
    return V, np.concatenate(F)


def round_box(V, lo, hi, r):
    """Project box-surface points onto the rounded box lo..hi (radius r). Returns the points, the normals, and the offset d from
    the inner core box (zero on flat faces)."""
    q = np.clip(V, lo + r, hi - r)
    d = V - q
    L = np.linalg.norm(d, axis=1, keepdims=True)
    nrm = np.where(L > 1e-9, d / np.maximum(L, 1e-12), 0.0)
    # on a flat face d is already r along the face normal; on an edge strip the point is re-aimed onto the arc
    on_flat = np.abs(L - r) < 1e-7
    P = np.where(L > 1e-9, q + nrm * r, V)
    return P, nrm, d, on_flat


def mattress_mesh(seed=3):
    """The tick: V (n, 3), F (m, 4), per-corner UV (m, 4, 2) so the ticking stripes run along the length on every panel."""
    xs = lattice_axis(MX0, MX1, MR, 0.010, 0.016)
    ys = lattice_axis(MY0, MY1, MR, 0.010, 0.016)
    zs = lattice_axis(MZ0, MZ1, MR, 0.010, 0.02)
    V0, F = box_surface(xs, ys, zs)
    P, nrm, d, _ = round_box(V0, np.array([MX0, MY0, MZ0]), np.array([MX1, MY1, MZ1]), MR)
    z = P[:, 2]
    top = smoothstep(MZ0 + 0.03, MZ1, z)
    P[:, 2] += top * mat_dent(P[:, 0], P[:, 1])
    low = 1.0 - smoothstep(MZ0, MZ0 + 0.045, z)                                       # the bottom sags too, into the slats
    sag = mat_dent_sag(P[:, 0], P[:, 1])
    P[:, 2] += low * np.maximum(0.85 * sag, -0.04)
    # lumps along the normal in three dimensions, a welt where the top panel meets the side
    nz_ = Noise(seed, 4, 6)
    lump = nz_(P, 4.0, 3, 0.55) * 0.0036 + nz_(P + 7.0, 13.0, 2, 0.5) * 0.0010
    ang = np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]) + 1e-9)
    welt = 0.0052 * np.exp(-((ang - 0.6) / 0.17) ** 2) * (np.hypot(d[:, 0], d[:, 1]) > 1e-6) * (d[:, 2] > 1e-6)
    P += nrm * (lump + welt)[:, None]
    return P, F, nrm


def mat_dent_sag(x, y):
    """Just the broad sag of the straw (negative), which also lowers the underside."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = -0.030 * gauss(((x - 1.30) / 0.40) ** 2 + ((y + 0.80) / 0.60) ** 2, 1.0)
    u, v = x - 1.24, y + 0.88
    ca, sa = math.cos(0.22), math.sin(0.22)
    d += -0.034 * gauss(((ca * u + sa * v) / 0.25) ** 2 + ((-sa * u + ca * v) / 0.50) ** 2, 1.0) * smoothstep(-1.2, -0.4, y)
    return d


def tick_uv(V, F):
    """Per-corner UVs: stripes (UV.x, metres) run along the mattress length on every panel; sides use height as the stripe axis."""
    c = V[F]
    n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    a = np.abs(n)
    dom = np.argmax(a, axis=1)
    uv = np.zeros((len(F), 4, 2))
    X, Y, Z = c[..., 0], c[..., 1], c[..., 2]
    zd, yd, xd = dom == 2, dom == 1, dom == 0
    uv[zd, :, 0], uv[zd, :, 1] = X[zd], Y[zd]
    uv[yd, :, 0], uv[yd, :, 1] = X[yd], Z[yd]
    uv[xd, :, 0], uv[xd, :, 1] = Z[xd] + 0.431, Y[xd]
    return uv


def pusher(state):
    """A wall that sweeps along +y (state["y"] is where it stands now) and shoves a cloth ahead of it, which bunches it up."""
    def col(Pf, cloth):
        y = state["y"]
        idx = np.nonzero(Pf[:, 1] < y)[0]
        if len(idx) == 0:
            return None
        Q = Pf[idx].copy()
        Q[:, 1] = y
        n = np.zeros_like(Q)
        n[:, 1] = 1.0
        return idx, Q, n
    return col


def ruck(cloth, colliders, push, settle=40, steps=60, dt=1 / 40, iters=6, extra=10, damp=0.97, mu=0.97, report=False):
    """Lay the cloth, push it `push` metres along y by a wall that begins at its head edge, then let it settle."""
    st = {"y": float(cloth.P[..., 1].min()) - 0.02}
    cols = colliders + [pusher(st)]
    y0, y1 = st["y"], st["y"] + push
    for i in range(settle):                                  # first it falls and lies
        cloth.step(dt, colliders, iters=iters, extra=extra, damp=damp, mu=mu)
    for i in range(steps):
        st["y"] = y0 + (y1 - y0) * smoothstep(0.0, 1.0, (i + 1) / steps)
        cloth.step(dt, cols, iters=iters, extra=extra, damp=damp, mu=mu)
    for i in range(14):
        cloth.step(dt, colliders, iters=iters, extra=extra, damp=damp, mu=mu)
    for _ in range(30):
        cloth.relax(cloth.P, 1.0, 0.3, 0.0, bend_on=False)
    cloth.collide(colliders, 0.0)
    cloth.Pold = cloth.P.copy()
    if report:
        eu, ev = cloth.strain()
        print(f"  {cloth.name}: stretch u mean {eu.mean():.3f} max {eu.max():.3f}; v mean {ev.mean():.3f} max {ev.max():.3f}; min z {cloth.P[..., 2].min():.3f}")
    return cloth


# ------------------------------------------------------------------------------------------------ materials (procedural, all on UV or object space)
class NT:
    def __init__(self, nt):
        self.nt, self.N, self.L = nt, nt.nodes.new, nt.links.new

    def _in(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.L(v, sock)
        elif isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == "RGBA":
            sock.default_value = (*v, 1.0)
        else:
            sock.default_value = v

    def math(self, op, a, b=None, clamp=False):
        n = self.N("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        self._in(n.inputs[0], a)
        if b is not None:
            self._in(n.inputs[1], b)
        return n.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        n = self.N("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", blend
        n.clamp_factor = True
        ins = {i.identifier: i for i in n.inputs}
        self._in(ins["Factor_Float"], fac)
        self._in(ins["A_Color"], a)
        self._in(ins["B_Color"], b)
        return next(o for o in n.outputs if o.identifier == "Result_Color")

    def noise(self, vec, scale, detail=4.0, rough=0.55, dist=0.0):
        n = self.N("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = scale, detail
        n.inputs["Roughness"].default_value, n.inputs["Distortion"].default_value = rough, dist
        self.L(vec, n.inputs["Vector"])
        return n.outputs[0]

    def ramp(self, fac, stops):
        r = self.N("ShaderNodeValToRGB")
        el = r.color_ramp.elements
        el[0].position, el[0].color = stops[0][0], (*stops[0][1], 1)
        el[1].position, el[1].color = stops[-1][0], (*stops[-1][1], 1)
        for pos, c in stops[1:-1]:
            e = el.new(pos)
            e.color = (*c, 1)
        self.L(fac, r.inputs[0])
        return r.outputs[0]

    def mapping(self, vec, scale, rot=(0, 0, 0), loc=(0, 0, 0)):
        n = self.N("ShaderNodeMapping")
        n.inputs["Scale"].default_value, n.inputs["Rotation"].default_value, n.inputs["Location"].default_value = scale, rot, loc
        self.L(vec, n.inputs["Vector"])
        return n.outputs[0]

    def step(self, x, e0, e1, lo=0.0, hi=1.0):
        n = self.N("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        self._in(n.inputs[0], x)
        for i, v in zip((1, 2, 3, 4), (e0, e1, lo, hi)):
            n.inputs[i].default_value = v
        return n.outputs[0]

    def checker(self, vec, scale):
        n = self.N("ShaderNodeTexChecker")
        n.inputs["Scale"].default_value = scale
        self.L(vec, n.inputs["Vector"])
        return n.outputs["Fac"]

    def wave(self, vec, scale, direction="X", kind="BANDS", profile="SIN", distortion=0.0, detail=0.0):
        n = self.N("ShaderNodeTexWave")
        n.wave_type, n.bands_direction, n.wave_profile = kind, direction, profile
        n.inputs["Scale"].default_value, n.inputs["Distortion"].default_value, n.inputs["Detail"].default_value = scale, distortion, detail
        self.L(vec, n.inputs["Vector"])
        return n.outputs["Fac"]

    def sep(self, vec):
        n = self.N("ShaderNodeSeparateXYZ")
        self.L(vec, n.inputs[0])
        return n.outputs["X"], n.outputs["Y"], n.outputs["Z"]

    def comb(self, x, y, z=0.0):
        n = self.N("ShaderNodeCombineXYZ")
        for s, v in zip(n.inputs, (x, y, z)):
            self._in(s, v)
        return n.outputs[0]


def _new_mat(name):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m, None
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, NT(m.node_tree)


def _bsdf(q, m, col, rough, height=None, bump=0.6, dist=0.002, sheen=0.0, sheen_tint=None, spec=0.25, metal=0.0, coat=0.0):
    out = q.N("ShaderNodeOutputMaterial")
    b = q.N("ShaderNodeBsdfPrincipled")
    q.L(b.outputs[0], out.inputs["Surface"])
    q._in(b.inputs["Base Color"], col)
    q._in(b.inputs["Roughness"], rough)
    for k, v in (("Specular IOR Level", spec), ("Sheen Weight", sheen), ("Sheen Roughness", 0.6), ("Metallic", metal), ("Coat Weight", coat)):
        if k in b.inputs:
            b.inputs[k].default_value = v
    if sheen_tint is not None and "Sheen Tint" in b.inputs:
        b.inputs["Sheen Tint"].default_value = (*sheen_tint, 1.0)
    if height is not None:
        bp = q.N("ShaderNodeBump")
        bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = bump, dist
        q.L(height, bp.inputs["Height"])
        q.L(bp.outputs["Normal"], b.inputs["Normal"])
    return b


def _uv(q):
    tc = q.N("ShaderNodeTexCoord")
    return tc.outputs["UV"], tc.outputs["Object"]


def _grime(q, obj, col, amount=1.0, tone=(0.55, 0.5, 0.42), seed=0.0):
    """Dirt without stains: a broad darkening, hand-dust on the high places, a faint tide where a damp room has dried (all neutral)."""
    big = q.noise(q.mapping(obj, (1, 1, 1), loc=(seed, seed * 0.7, 0)), 2.4, 4.0, 0.6)
    col = q.mix(q.math("MULTIPLY", q.step(big, 0.35, 0.8), 0.30 * amount), col, q.mix(0.12, col, tone), "MIX")
    st = q.noise(q.mapping(obj, (1, 1, 1), loc=(seed + 3.3, 1.1, seed)), 1.7, 3.0, 0.6, 0.6)
    edge = q.math("MULTIPLY", q.step(st, 0.52, 0.535), q.math("SUBTRACT", 1.0, q.step(st, 0.535, 0.56)))
    col = q.mix(q.math("MULTIPLY", edge, 0.22 * amount), col, tuple(0.55 * t for t in tone))
    return col


def _edge_dist(q, ux, uy, size):
    W, L = size
    return q.math("MINIMUM", q.math("MINIMUM", ux, q.math("SUBTRACT", W, ux)), q.math("MINIMUM", uy, q.math("SUBTRACT", L, uy)))


def _window(q, x, lo0, lo1, hi0, hi1):
    """1 between lo and hi, with soft shoulders."""
    return q.math("MULTIPLY", q.step(x, lo0, lo1), q.math("SUBTRACT", 1.0, q.step(x, hi0, hi1)))


def mat_ticking():
    m, q = _new_mat(MPRE + "ticking")
    if q is None:
        return m
    uv, obj = _uv(q)
    ux, uy, _ = q.sep(uv)
    warp = q.math("MULTIPLY", q.noise(q.mapping(uv, (60, 60, 1)), 1.0, 2.0, 0.5), 0.0035)
    s = q.math("FRACT", q.math("MULTIPLY", q.math("ADD", ux, warp), 1 / 0.027))
    blue = q.math("MULTIPLY", q.step(s, 0.04, 0.09), q.math("SUBTRACT", 1.0, q.step(s, 0.50, 0.56)))
    pin = q.math("MULTIPLY", q.step(s, 0.70, 0.73), q.math("SUBTRACT", 1.0, q.step(s, 0.77, 0.80)))
    col = q.mix(blue, (0.33, 0.30, 0.235), (0.045, 0.062, 0.105))
    col = q.mix(pin, col, (0.04, 0.052, 0.085))
    thread = q.noise(q.mapping(uv, (850, 850, 1)), 1.0, 1.0, 0.5)
    col = q.mix(0.55, col, q.mix(q.step(thread, 0.35, 0.65), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), "MULTIPLY")
    col = _grime(q, obj, col, 1.0, (0.6, 0.52, 0.4), 1.0)
    geo = q.N("ShaderNodeNewGeometry")
    rub = q.step(geo.outputs["Pointiness"], 0.52, 0.62)                       # the welt and corners rubbed pale
    col = q.mix(q.math("MULTIPLY", rub, 0.35), col, (0.3, 0.27, 0.2))
    burst = q.N("ShaderNodeAttribute")
    burst.attribute_name = "burst"
    bf = q.step(burst.outputs["Fac"], 0.45, 0.7)
    col = q.mix(bf, col, q.mix(q.step(thread, 0.4, 0.8), (0.012, 0.008, 0.004), (0.09, 0.062, 0.03)))     # the dark, straw-filled split
    weave = q.math("ADD", q.math("MULTIPLY", q.checker(q.mapping(uv, (1, 1, 1)), 330.0), 0.5), q.math("MULTIPLY", thread, 0.6))
    h = q.math("ADD", weave, q.math("MULTIPLY", q.noise(obj, 22.0, 3.0, 0.55), 1.2))
    _bsdf(q, m, col, 0.92, h, 0.55, 0.0022, sheen=0.25)
    return m


def mat_linen(name, tone, grime=1.0, stripe=None, seed=0.0, slub=1.0, size=None, seam=None):
    m, q = _new_mat(MPRE + name)
    if q is None:
        return m
    uv, obj = _uv(q)
    ux, uy, _ = q.sep(uv)
    warp_t = q.noise(q.mapping(uv, (1, 90, 1)), 6.0, 2.0, 0.5)                               # slubs along the thread
    weft_t = q.noise(q.mapping(uv, (90, 1, 1)), 6.0, 2.0, 0.5)
    col = q.mix(q.math("MULTIPLY", q.step(q.math("ADD", warp_t, weft_t), 0.8, 1.2), 0.22 * slub), tone, tuple(c * 0.78 for c in tone))
    thread = q.noise(q.mapping(uv, (700, 700, 1)), 1.0, 1.0, 0.5)
    col = q.mix(0.45, col, q.mix(q.step(thread, 0.35, 0.65), (0.82, 0.82, 0.82), (1.12, 1.12, 1.12)), "MULTIPLY")
    if stripe is not None:                                                                    # a woven-in pair of lines
        s = q.math("FRACT", q.math("MULTIPLY", ux, 1 / stripe[0]))
        ln = q.math("MULTIPLY", q.step(s, 0.0, 0.03), q.math("SUBTRACT", 1.0, q.step(s, 0.07, 0.1)))
        col = q.mix(q.math("MULTIPLY", ln, 0.55), col, stripe[1])
    col = _grime(q, obj, col, grime, (0.5, 0.47, 0.4), seed)
    chk = q.checker(q.mapping(uv, (1, 1, 1)), 300.0)
    h = q.math("ADD", q.math("MULTIPLY", chk, 0.5), q.math("MULTIPLY", q.math("ADD", warp_t, weft_t), 0.7))
    h = q.math("ADD", h, q.math("MULTIPLY", q.noise(obj, 30.0, 3.0, 0.5), 0.8))
    lines = None
    if size is not None:                                                     # the stitched line of a hem all round
        d = _edge_dist(q, ux, uy, size)
        stitch = q.math("MULTIPLY", _window(q, d, 0.0152, 0.0158, 0.0176, 0.0182), q.step(q.math("FRACT", q.math("MULTIPLY", q.math("ADD", ux, uy), 330.0)), 0.15, 0.25))
        lines = stitch
    if seam is not None:                                                     # a flat-felled seam down the middle of a sheet
        sm = _window(q, q.math("ABSOLUTE", q.math("SUBTRACT", ux, seam)), -1.0, -0.99, 0.0016, 0.0022)
        sm2 = _window(q, q.math("ABSOLUTE", q.math("SUBTRACT", ux, seam)), -1.0, -0.99, 0.009, 0.0098)
        lines = sm if lines is None else q.math("MAXIMUM", lines, sm)
        col = q.mix(q.math("MULTIPLY", sm2, 0.10), col, tuple(c * 0.75 for c in tone))
        h = q.math("ADD", h, q.math("MULTIPLY", sm2, 2.2))
    if lines is not None:
        col = q.mix(q.math("MULTIPLY", lines, 0.45), col, tuple(c * 0.55 for c in tone))
        h = q.math("SUBTRACT", h, q.math("MULTIPLY", lines, 1.5))
    _bsdf(q, m, col, 0.82, h, 0.5, 0.0018, sheen=0.15)
    return m


def mat_wool(name, base, dark, stripes=(), twill=True, nap=1.0, seed=0.0, grime=1.0, weave=210.0, size=None, bind=None):
    """Wool blanket: twill (or plain) weave bump, mottled two-tone yarn, nap fuzz, stripes across the cloth's length
    (stripes: [(v0, v1, colour), ...] in metres from the head end and (from the far end as negative)), grime."""
    m, q = _new_mat(MPRE + name)
    if q is None:
        return m
    uv, obj = _uv(q)
    ux, uy, _ = q.sep(uv)
    yarn = q.noise(q.mapping(uv, (140, 140, 1), loc=(seed, 0, 0)), 1.0, 3.0, 0.6)
    mott = q.noise(q.mapping(uv, (9, 9, 1), loc=(0, seed, 0)), 1.0, 3.0, 0.55)
    col = q.mix(q.step(yarn, 0.3, 0.75), base, tuple(c * 0.8 for c in base))
    col = q.mix(q.math("MULTIPLY", q.step(mott, 0.35, 0.7), 0.3), col, dark)
    for (v0, v1, c) in stripes:
        a = q.step(uy, v0 - 0.003, v0 + 0.003) if v0 >= 0 else None
        if a is None:
            continue
        b = q.math("SUBTRACT", 1.0, q.step(uy, v1 - 0.003, v1 + 0.003))
        band = q.math("MULTIPLY", a, b)
        col = q.mix(band, col, c)
    col = _grime(q, obj, col, grime, (0.45, 0.43, 0.4), seed)
    bind_m = None
    if size is not None and bind is not None:                                 # the bound edge: a band of tape in a darker yarn, stitched
        d = _edge_dist(q, ux, uy, size)
        bind_m = q.math("SUBTRACT", 1.0, q.step(d, 0.012, 0.0145))
        col = q.mix(q.math("MULTIPLY", bind_m, 0.92), col, bind)
        stitch = q.math("MULTIPLY", _window(q, d, 0.0104, 0.0110, 0.0122, 0.0128), q.step(q.math("FRACT", q.math("MULTIPLY", q.math("ADD", ux, uy), 260.0)), 0.2, 0.3))
        col = q.mix(q.math("MULTIPLY", stitch, 0.6), col, tuple(c * 0.5 for c in base))
    fuzz = q.noise(q.mapping(uv, (420, 420, 1)), 1.0, 2.0, 0.6)
    col = q.mix(0.4, col, q.mix(q.step(fuzz, 0.3, 0.7), (0.7, 0.7, 0.7), (1.2, 1.2, 1.2)), "MULTIPLY")
    if twill:
        tw = q.wave(q.mapping(uv, (1, 1, 1), (0, 0, 0.7854)), weave, "X", "BANDS", "SAW", 0.0, 0.0)
        wv = q.math("ADD", q.math("MULTIPLY", tw, 0.9), q.math("MULTIPLY", q.wave(q.mapping(uv, (1, 1, 1), (0, 0, -0.7854)), weave * 0.5, "X", "BANDS", "SIN"), 0.25))
    else:
        wv = q.math("MULTIPLY", q.checker(q.mapping(uv, (1, 1, 1)), weave), 0.8)
    h = q.math("ADD", wv, q.math("MULTIPLY", fuzz, 0.9 * nap))
    h = q.math("ADD", h, q.math("MULTIPLY", q.noise(obj, 26.0, 3.0, 0.5), 0.7))
    if bind_m is not None:
        h = q.math("ADD", h, q.math("MULTIPLY", bind_m, 0.8))
    _bsdf(q, m, col, 0.95, h, 0.8, 0.0024, sheen=0.55 * nap, sheen_tint=(0.5, 0.45, 0.4))
    return m


def mat_darn():
    """A darn: rows of coarse mending wool laid close one beside another, crossed by a looser weft."""
    m, q = _new_mat(MPRE + "darn")
    if q is None:
        return m
    uv, obj = _uv(q)
    ux, uy, _ = q.sep(uv)
    rows = q.wave(q.mapping(uv, (1, 1, 1)), 200.0, "Y", "BANDS", "SIN", 0.6, 1.0)
    cross = q.wave(q.mapping(uv, (1, 1, 1)), 150.0, "X", "BANDS", "SIN", 0.5, 1.0)
    thread = q.noise(q.mapping(uv, (300, 40, 1)), 1.0, 2.0, 0.6)
    col = q.mix(q.step(thread, 0.3, 0.7), (0.20, 0.145, 0.085), (0.12, 0.085, 0.05))
    col = q.mix(q.math("MULTIPLY", rows, 0.45), col, (0.07, 0.05, 0.03))
    col = _grime(q, obj, col, 0.8, (0.5, 0.45, 0.38), 3.0)
    h = q.math("ADD", q.math("MULTIPLY", rows, 1.2), q.math("MULTIPLY", cross, 0.3))
    _bsdf(q, m, col, 0.95, h, 1.0, 0.0028, sheen=0.5, sheen_tint=(0.5, 0.45, 0.4))
    return m


def mat_crochet():
    """Granny-square patchwork: 0.11 m squares of rings in faded colours, stitched together with dark joins, a stitch bump."""
    m, q = _new_mat(MPRE + "crochet")
    if q is None:
        return m
    uv, obj = _uv(q)
    ux, uy, _ = q.sep(uv)
    S = 1 / 0.11
    cx, cy = q.math("MULTIPLY", ux, S), q.math("MULTIPLY", uy, S)
    fx, fy = q.math("FRACT", cx), q.math("FRACT", cy)
    ix, iy = q.math("FLOOR", cx), q.math("FLOOR", cy)
    cell = q.comb(ix, iy, 0.0)
    pal = [(0.30, 0.055, 0.045), (0.36, 0.25, 0.07), (0.07, 0.09, 0.17), (0.34, 0.31, 0.22), (0.12, 0.15, 0.06), (0.2, 0.11, 0.07)]
    r1 = q.noise(q.mapping(cell, (1, 1, 1), loc=(3.1, 0, 0)), 5.3, 0.0, 0.5)
    r2 = q.noise(q.mapping(cell, (1, 1, 1), loc=(0, 7.7, 0)), 4.1, 0.0, 0.5)
    r3 = q.noise(q.mapping(cell, (1, 1, 1), loc=(5.5, 2.2, 0)), 6.7, 0.0, 0.5)
    ca = q.ramp(r1, [(0.35 + 0.05 * i, c) for i, c in enumerate(pal)][:6])
    cb = q.ramp(r2, [(0.35 + 0.05 * i, c) for i, c in enumerate(pal[::-1])][:6])
    cc = q.ramp(r3, [(0.35 + 0.05 * i, tuple(0.8 * v for v in c)) for i, c in enumerate(pal[1:] + pal[:1])][:6])
    dx, dy = q.math("ABSOLUTE", q.math("SUBTRACT", fx, 0.5)), q.math("ABSOLUTE", q.math("SUBTRACT", fy, 0.5))
    ring = q.math("MAXIMUM", dx, dy)                                                           # 0 at the middle .. 0.5 at the edge
    rings = q.math("FRACT", q.math("MULTIPLY", ring, 5.2))
    col = q.mix(q.step(ring, 0.12, 0.14), cc, ca)
    col = q.mix(q.step(ring, 0.26, 0.28), col, cb)
    col = q.mix(q.step(ring, 0.38, 0.40), col, ca)
    join = q.step(ring, 0.470, 0.49)
    col = q.mix(q.math("MULTIPLY", join, 0.9), col, (0.03, 0.025, 0.02))
    st = q.checker(q.mapping(uv, (1, 1, 1)), 130.0)
    yarn = q.noise(q.mapping(uv, (260, 60, 1)), 1.0, 2.0, 0.6)
    col = q.mix(0.35, col, q.mix(q.step(yarn, 0.3, 0.7), (0.65, 0.65, 0.65), (1.25, 1.25, 1.25)), "MULTIPLY")
    col = _grime(q, obj, col, 1.0, (0.6, 0.52, 0.4), 4.0)
    stitch = q.wave(q.mapping(uv, (1, 1, 1)), 95.0, "Y", "BANDS", "SIN", 2.5, 1.0)
    h = q.math("ADD", q.math("MULTIPLY", stitch, 1.0), q.math("MULTIPLY", st, 0.35))
    h = q.math("ADD", h, q.math("MULTIPLY", q.step(ring, 0.46, 0.49), -1.2))
    h = q.math("ADD", h, q.math("MULTIPLY", rings, 0.35))
    _bsdf(q, m, col, 0.97, h, 1.0, 0.003, sheen=0.4, sheen_tint=(0.5, 0.45, 0.4))
    return m


def mat_enamel():
    m, q = _new_mat(MPRE + "enamel")
    if q is None:
        return m
    uv, obj = _uv(q)
    ox, oy, oz = q.sep(obj)
    col = q.mix(0.5, (0.50, 0.50, 0.46), (0.36, 0.36, 0.33))
    craze = q.step(q.noise(obj, 160.0, 1.0, 0.5), 0.58, 0.66)
    col = q.mix(q.math("MULTIPLY", craze, 0.25), col, (0.28, 0.27, 0.22))
    big = q.noise(obj, 9.0, 4.0, 0.6)
    chip = q.step(big, 0.69, 0.71)                                                              # chips to the black iron
    col = q.mix(chip, col, (0.015, 0.012, 0.01))
    rust = q.math("MULTIPLY", q.step(big, 0.66, 0.69), q.math("SUBTRACT", 1.0, chip))
    col = q.mix(q.math("MULTIPLY", rust, 0.8), col, (0.14, 0.055, 0.02))
    line = q.math("MULTIPLY", q.step(oz, 0.115, 0.118), q.math("SUBTRACT", 1.0, q.step(oz, 0.125, 0.128)))
    col = q.mix(line, col, (0.02, 0.05, 0.13))                                                  # the blue line below the rim
    col = _grime(q, obj, col, 0.8, (0.62, 0.54, 0.4), 7.0)
    h = q.math("MULTIPLY", q.noise(obj, 70.0, 2.0, 0.5), 0.3)
    _bsdf(q, m, col, 0.28, h, 0.15, 0.0008, spec=0.5, coat=0.0)
    return m


def mat_tin():
    """Japanned tin: dull dark-green paint scuffed to grey metal, rust at the corners and seams, scratches."""
    m, q = _new_mat(MPRE + "tin")
    if q is None:
        return m
    uv, obj = _uv(q)
    geo = q.N("ShaderNodeNewGeometry")
    paint = q.mix(q.step(q.noise(obj, 6.0, 3.0, 0.6), 0.3, 0.7), (0.025, 0.045, 0.032), (0.012, 0.022, 0.016))
    wear = q.math("MAXIMUM", q.step(geo.outputs["Pointiness"], 0.53, 0.62), q.step(q.noise(obj, 14.0, 4.0, 0.62), 0.64, 0.7))
    scr = q.step(q.noise(q.mapping(obj, (1, 40, 1)), 3.0, 1.0, 0.5), 0.74, 0.76)
    wear = q.math("MAXIMUM", wear, q.math("MULTIPLY", scr, 0.8))
    rustm = q.step(q.noise(obj, 11.0, 4.0, 0.6, 0.4), 0.5, 0.6)
    rust = q.mix(rustm, (0.13, 0.05, 0.02), (0.07, 0.03, 0.014))
    metal = q.mix(0.5, (0.18, 0.17, 0.16), rust)
    col = q.mix(wear, paint, metal)
    col = _grime(q, obj, col, 0.45, (0.5, 0.45, 0.38), 2.0)
    rough = q.math("ADD", 0.5, q.math("MULTIPLY", wear, 0.3))
    h = q.math("ADD", q.math("MULTIPLY", q.noise(obj, 60.0, 3.0, 0.6), 0.5), q.math("MULTIPLY", wear, -0.25))
    b = _bsdf(q, m, col, rough, h, 0.5, 0.0015, spec=0.4)
    return m


def mat_leather(name="leather", tone=(0.025, 0.017, 0.012)):
    m, q = _new_mat(MPRE + name)
    if q is None:
        return m
    uv, obj = _uv(q)
    geo = q.N("ShaderNodeNewGeometry")
    col = q.mix(q.step(q.noise(obj, 9.0, 3.0, 0.6), 0.3, 0.7), tone, tuple(c * 2.3 for c in tone))
    rub = q.step(geo.outputs["Pointiness"], 0.52, 0.64)
    col = q.mix(q.math("MULTIPLY", rub, 0.35), col, tuple(c * 2.6 for c in tone))
    crack = q.step(q.noise(q.mapping(obj, (1, 1, 1)), 70.0, 1.0, 0.5), 0.56, 0.6)
    col = q.mix(q.math("MULTIPLY", crack, 0.5), col, tuple(c * 0.4 for c in tone))
    col = _grime(q, obj, col, 0.4, (0.45, 0.4, 0.34), 5.0)
    grain = q.noise(obj, 220.0, 2.0, 0.6)
    h = q.math("ADD", q.math("MULTIPLY", grain, 0.5), q.math("MULTIPLY", crack, -0.5))
    _bsdf(q, m, col, 0.6, h, 0.4, 0.0012, spec=0.35)
    return m


def mat_crepe():
    m, q = _new_mat(MPRE + "crepe")
    if q is None:
        return m
    uv, obj = _uv(q)
    col = q.mix(q.step(q.noise(obj, 8.0, 3.0, 0.6), 0.3, 0.7), (0.006, 0.006, 0.007), (0.02, 0.019, 0.02))
    h = q.math("ADD", q.noise(q.mapping(uv, (300, 300, 1)), 1.0, 2.0, 0.6), q.math("MULTIPLY", q.noise(obj, 60.0, 2.0), 0.5))
    _bsdf(q, m, col, 0.8, h, 0.7, 0.001, sheen=0.7, sheen_tint=(0.4, 0.4, 0.45))
    return m


def mat_paper():
    """Old newsprint, folded: lines of tiny type as grey stripes."""
    m, q = _new_mat(MPRE + "paper")
    if q is None:
        return m
    uv, obj = _uv(q)
    ux, uy, _ = q.sep(obj)
    oz = q.sep(obj)[2]
    lines = q.math("FRACT", q.math("MULTIPLY", q.sep(obj)[1], 1 / 0.0032))
    txt = q.math("MULTIPLY", q.step(lines, 0.2, 0.3), q.math("SUBTRACT", 1.0, q.step(lines, 0.62, 0.7)))
    words = q.step(q.noise(q.mapping(obj, (1, 1, 1)), 380.0, 0.0), 0.4, 0.6)
    col = q.mix(0.5, (0.42, 0.36, 0.25), (0.3, 0.26, 0.18))
    col = q.mix(q.math("MULTIPLY", q.math("MULTIPLY", txt, words), 0.55), col, (0.03, 0.028, 0.025))
    col = _grime(q, obj, col, 1.4, (0.6, 0.5, 0.35), 9.0)
    _bsdf(q, m, col, 0.85, q.math("MULTIPLY", q.noise(obj, 400.0, 2.0), 0.5), 0.3, 0.0005, spec=0.2)
    return m




# ------------------------------------------------------------------------------------------------ mesh helpers
def make_obj(col, name, V, F, uv=None, mat=None, smooth=True, attrs=None, uv_name="UVMap"):
    """A mesh object of quads from numpy: uv is (n, 2) per vertex or (m, 4, 2) per face corner."""
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], F.tolist())
    me.update()
    if uv is not None:
        uv = np.asarray(uv, float)
        flat = uv.reshape(-1, 2) if uv.ndim == 3 else uv[F.reshape(-1)]
        layer = me.uv_layers.new(name=uv_name)
        layer.data.foreach_set("uv", flat.ravel().astype(np.float32))
    if attrs:
        for k, v in attrs.items():
            a = me.attributes.new(name=k, type="FLOAT", domain="POINT")
            a.data.foreach_set("value", np.asarray(v, np.float32))
    if mat is not None:
        me.materials.append(mat)
    if smooth:
        try:
            me.shade_smooth()
        except AttributeError:
            me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    return ob


def merge(parts):
    """Join (V, F[, UV per corner]) parts that are all quads. Returns V, F, UV (or None if a part has none)."""
    Vs, Fs, Us, off = [], [], [], 0
    have = all(len(p) > 2 and p[2] is not None for p in parts)
    for p in parts:
        Vs.append(p[0])
        Fs.append(np.asarray(p[1]) + off)
        if have:
            Us.append(p[2])
        off += len(p[0])
    return np.concatenate(Vs), np.concatenate(Fs), (np.concatenate(Us) if have else None)


def corner_uv(V, F, scale=1.0, flip_v=False):
    """Per-corner UV by dominant axis of the face normal (box projection), metres * scale."""
    c = V[F]
    n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    dom = np.argmax(np.abs(n), axis=1)
    uv = np.zeros((len(F), 4, 2))
    for ax, (a, b) in enumerate(((1, 2), (0, 2), (0, 1))):
        m = dom == ax
        uv[m, :, 0], uv[m, :, 1] = c[m][..., a] * scale, c[m][..., b] * scale
    return uv


def transform(V, loc=(0, 0, 0), rot_z=0.0, scale=1.0, matrix=None):
    V = np.asarray(V, float) * scale
    if matrix is not None:
        return V @ np.asarray(matrix, float)[:3, :3].T + np.asarray(matrix, float)[:3, 3]
    c, s = math.cos(rot_z), math.sin(rot_z)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return V @ R.T + np.asarray(loc, float)


def frame_from(z_axis, x_hint=(1.0, 0.0, 0.0)):
    z = unit(z_axis)
    x = np.asarray(x_hint, float) - z * np.dot(x_hint, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, 1.0, 0.0]) - z * z[1]
    x = unit(x)
    return np.stack([x, np.cross(z, x), z], 1)                       # columns x, y, z


def lathe(profile, sides=32, wob=0.0, seed=0, close=True):
    """A surface of revolution about the z axis from [(r, z), ...] (bottom to top). Returns V, F. wob: radial wobble (m)."""
    prof = np.asarray(profile, float)
    nz = Noise(seed, 3, 5)
    ang = np.linspace(0, TAU, sides, endpoint=False)
    V = []
    for r, z in prof:
        rr = max(r, 1e-4)
        pts = np.stack([rr * np.cos(ang), rr * np.sin(ang), np.full(sides, z)], 1)
        if wob and r > 1e-3:
            w = nz(pts * 3.0, 2.0, 2) * wob
            pts[:, 0] += np.cos(ang) * w
            pts[:, 1] += np.sin(ang) * w
        V.append(pts)
    V = np.concatenate(V)
    F = []
    for i in range(len(prof) - 1):
        a = np.arange(sides)
        b = (a + 1) % sides
        F.append(np.stack([i * sides + a, i * sides + b, (i + 1) * sides + b, (i + 1) * sides + a], 1))
    return V, np.concatenate(F)


def tube(path, radius, sides=8, cap=True):
    """A tube along a polyline of 3D points (parallel-transport frames); radius scalar or per point or (r_a, r_b) ellipse per point."""
    path = np.asarray(path, float)
    n = len(path)
    rad = np.broadcast_to(np.asarray(radius, float), (n,)) if np.ndim(radius) <= 1 else np.asarray(radius, float)
    T = unit(np.gradient(path, axis=0))
    N0 = frame_from(T[0])[:, 0]
    V = []
    ang = np.linspace(0, TAU, sides, endpoint=False)
    N_ = N0
    for i in range(n):
        t = T[i]
        N_ = unit(N_ - t * np.dot(N_, t))
        B = np.cross(t, N_)
        ra = rad[i] if np.ndim(rad[i]) == 0 else rad[i][0]
        rb = rad[i] if np.ndim(rad[i]) == 0 else rad[i][1]
        V.append(path[i] + np.cos(ang)[:, None] * N_ * ra + np.sin(ang)[:, None] * B * rb)
    V = np.concatenate(V)
    F = []
    for i in range(n - 1):
        a = np.arange(sides)
        b = (a + 1) % sides
        F.append(np.stack([i * sides + a, i * sides + b, (i + 1) * sides + b, (i + 1) * sides + a], 1))
    F = np.concatenate(F)
    if cap:
        c0, c1 = len(V), len(V) + 1
        V = np.concatenate([V, path[:1], path[-1:]])
        a = np.arange(sides)
        b = (a + 1) % sides
        capf0 = np.stack([c0 * np.ones(sides, int), b, a, c0 * np.ones(sides, int)], 1)
        capf1 = np.stack([c1 * np.ones(sides, int), (n - 1) * sides + a, (n - 1) * sides + b, c1 * np.ones(sides, int)], 1)
        F = np.concatenate([F, capf0, capf1])
    return V, F


def rbox_mesh(lo, hi, r, fine=0.006, coarse=0.02, noise=0.0, seed=0, round_=True):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    xs, ys, zs = (lattice_axis(lo[i], hi[i], r, fine, coarse) for i in range(3))
    V, F = box_surface(xs, ys, zs)
    P, nrm, d, _ = round_box(V, lo, hi, r)
    if noise:
        nz = Noise(seed, 3, 6)
        P = P + nrm * (nz(P, 9.0, 2, 0.5) * noise)[:, None]
    return P, F


def double_surface(top, bot, hh, edge_round=0.3):
    """Two grids of points (nu, nv, 3) over the same cells -> a closed pad: V, F, UV (per vertex, metres of the cell grid)."""
    nu, nv = top.shape[:2]
    ii, jj = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    bi = np.array([(i, 0) for i in range(nu - 1)] + [(nu - 1, j) for j in range(nv - 1)] + [(i, nv - 1) for i in range(nu - 1, 0, -1)] + [(0, j) for j in range(nv - 1, 0, -1)])
    nb = len(bi)
    mid = 0.5 * (top[bi[:, 0], bi[:, 1]] + bot[bi[:, 0], bi[:, 1]])
    inner = np.clip(bi + np.array([[1 if i == 0 else (-1 if i == nu - 1 else 0), 1 if j == 0 else (-1 if j == nv - 1 else 0)] for i, j in bi]), 0, [nu - 1, nv - 1])
    mid = mid + unit(mid - 0.5 * (top[inner[:, 0], inner[:, 1]] + bot[inner[:, 0], inner[:, 1]])) * 0.0035
    n2 = nu * nv
    V = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3), mid])
    UVg = np.stack([ii * hh, jj * hh], -1).reshape(-1, 2)
    UV = np.concatenate([UVg, UVg, UVg[bi[:, 0] * nv + bi[:, 1]]])
    idx = np.arange(n2).reshape(nu, nv)
    quad = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    bt, bb = idx[bi[:, 0], bi[:, 1]], idx[bi[:, 0], bi[:, 1]] + n2
    mm = 2 * n2 + np.arange(nb)
    nxt = np.roll(np.arange(nb), -1)
    F = np.concatenate([quad, quad[:, ::-1] + n2, np.stack([bt, mm, mm[nxt], bt[nxt]], -1), np.stack([mm, bb, bb[nxt], mm[nxt]], -1)])
    return V, F, UV


# ------------------------------------------------------------------------------------------------ stuffed things: pillow, bolster
def raster_top(clouds, x0, y0, step, nx, ny, base=None):
    """The highest surface of point clouds on a grid [ix, iy] (nan where none)."""
    H = np.full((nx, ny), -np.inf)
    for S in clouds:
        ix = np.floor((S[:, 0] - x0) / step).astype(int)
        iy = np.floor((S[:, 1] - y0) / step).astype(int)
        m = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        np.maximum.at(H, (ix[m], iy[m]), S[m, 2])
    for _ in range(2):                                              # close the pin-holes between samples
        Hp = np.pad(H, 1, constant_values=-np.inf)
        stack = [Hp[1 + a:1 + a + nx, 1 + b:1 + b + ny] for a in (-1, 0, 1) for b in (-1, 0, 1)]
        H = np.where(np.isfinite(H), H, np.max(stack, axis=0) - 0.001)
    return H


class BedField:
    """The bed's top surfaces as heightfields over x 0.7..1.85, y -1.85..0.35 on a 6 mm grid."""
    x0, y0, step, nx, ny = 0.70, -1.85, 0.006, 192, 368

    def __init__(self):
        X, Y = np.meshgrid(self.x0 + np.arange(self.nx) * self.step, self.y0 + np.arange(self.ny) * self.step, indexing="ij")
        self.X, self.Y = X, Y
        self.mat = rbox_top(X, Y) + mat_dent_fast(X, Y)
        self.top = self.mat.copy()
        self.prop = np.full(X.shape, np.nan)

    def sample(self, H, x, y):
        return bilerp(H, self.x0, self.y0, self.step, x, y)

    def add_cloth(self, cloth, half_t):
        S = upsample(cloth.P, 2).reshape(-1, 3)
        H = raster_top([S], self.x0, self.y0, self.step, self.nx, self.ny)
        self.top = np.where(np.isfinite(H), np.maximum(self.top, H + half_t), self.top)

    def add_prop(self, Hp):
        self.prop = np.where(np.isfinite(Hp), np.fmax(self.prop, Hp), self.prop)
        self.top = np.where(np.isfinite(Hp), np.maximum(self.top, np.nan_to_num(Hp, nan=-9)), self.top)


def superdisc(n, p, hx, hy, rot, centre, seed=0, jitter=0.0):
    """A square grid (n, n) mapped to a superellipse of half extents (hx, hy): returns world xy (n, n, 2) and rho (n, n) in 0..1."""
    t = np.linspace(-1, 1, n)
    u, v = np.meshgrid(t, t, indexing="ij")
    ux, uy = u * np.sqrt(1 - v * v / 2), v * np.sqrt(1 - u * u / 2)
    rho = np.hypot(ux, uy)
    th = np.arctan2(uy, ux)
    Rb = (np.abs(np.cos(th)) ** p + np.abs(np.sin(th)) ** p) ** (-1.0 / p)
    if jitter:
        Rb = Rb * (1 + jitter * Noise(seed + 3, 2, 5)(np.stack([np.cos(th), np.sin(th), 0 * th], -1).reshape(-1, 3), 1.2, 2).reshape(th.shape))
    lx, ly = rho * Rb * np.cos(th) * hx, rho * Rb * np.sin(th) * hy
    c, s = math.cos(rot), math.sin(rot)
    return np.stack([centre[0] + c * lx - s * ly, centre[1] + s * lx + c * ly], -1), rho, lx, ly


def pillow(field, seed=1):
    """A feather pillow: two pieces of cotton sewn all round, filled, gone limp, with the dent where a head lay (setkit.cloth, solved on
    the bed as it is by now). Returns the solved cloth and its top as a heightfield."""
    from setkit import cloth as cl
    k = 2
    gx, gy = field.X[16:184:k, 8:150:k], field.Y[16:184:k, 8:150:k]
    gz = field.top[16:184:k, 8:150:k]
    nx, ny = gx.shape
    i = np.arange(nx * ny).reshape(nx, ny)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    ground = dict(V=np.stack([gx, gy, gz], -1).reshape(-1, 3), F=np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]), thick=0.002, friction=12.0, push=True, sink=cl.MARGIN)
    at = (1.30, -1.355, float(np.nanmax(field.sample(field.top, np.array([1.1, 1.3, 1.5]), np.array([-1.36, -1.36, -1.36])))) + 0.05)
    dr = cl.stuffed("millers2_pillow", 0.60, 0.40, at, 0.13, "linen", [ground], pressure=26.0, limp=8.0, dent=(1.285, -1.345, 0.105, 0.085), seed=seed)
    V = dr.P
    Hp = raster_top([np.concatenate([V[list(f)].mean(0)[None] for f in dr.b["F"]]), V], field.x0, field.y0, field.step, field.nx, field.ny)
    Hp = raster_top([np.stack([field.X[np.isfinite(Hp)], field.Y[np.isfinite(Hp)], Hp[np.isfinite(Hp)]], -1) + np.array([1e-4, 1e-4, 0])], field.x0, field.y0, field.step, field.nx, field.ny)
    return dr, np.where(np.isfinite(Hp), Hp + 0.001, np.nan)


def bolster(field, seed=2):
    """The long flat bolster against the head: V, F, UV, heightfield."""
    nx, ny = 96, 22
    hx, hy, cx, cy = 0.425, 0.108, 1.33, -1.605
    s = np.linspace(-1, 1, nx)
    t = np.linspace(-1, 1, ny)
    S, Tt = np.meshgrid(s, t, indexing="ij")
    x, y = cx + S * hx, cy + Tt * hy
    nz = Noise(seed, 3, 6)
    pts = np.stack([x, y, 0 * x], -1).reshape(-1, 3)
    base = field.sample(field.top, x, y) + 0.0015
    T = 0.072 * np.sqrt(np.maximum(1 - Tt ** 2, 0)) ** 0.9 * (1 - 0.92 * smoothstep(0.80, 1.0, np.abs(S))) * (1 + 0.14 * nz(pts, 4.0, 2).reshape(S.shape))
    T = np.maximum(T, 0.005)
    T[:, 0], T[:, -1], T[0, :], T[-1, :] = 0.005, 0.005, 0.005, 0.005
    top = np.stack([x, y, base + T], -1)
    bot = np.stack([x, y, base], -1)
    V, F, UV = double_surface(top, bot, 0.012)
    Hp = np.full(field.X.shape, np.nan)
    ix, iy = np.floor((x - field.x0) / field.step).astype(int), np.floor((y - field.y0) / field.step).astype(int)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            np.fmax.at(Hp, (np.clip(ix + dx, 0, field.nx - 1).ravel(), np.clip(iy + dy, 0, field.ny - 1).ravel()), (base + T).ravel())
    return V, F, UV, Hp


# ------------------------------------------------------------------------------------------------ buttons, straw, paper
def buttons(field_top_fn):
    """Cloth-covered buttons with a cross of thread, sunk in each dimple of the tick. Returns V, F."""
    parts = []
    prof = [(0.0, 0.0045), (0.0045, 0.0048), (0.0085, 0.0032), (0.0098, 0.0012), (0.0092, -0.0006), (0.0, -0.0006)]
    for k, (bx, by) in enumerate(BUTTONS):
        z = float(mat_top(np.array([bx]), np.array([by]))[0])
        e = 0.004
        gx = (float(mat_top(np.array([bx + e]), np.array([by]))[0]) - float(mat_top(np.array([bx - e]), np.array([by]))[0])) / (2 * e)
        gy = (float(mat_top(np.array([bx]), np.array([by + e]))[0]) - float(mat_top(np.array([bx]), np.array([by - e]))[0])) / (2 * e)
        nrm = unit(np.array([-gx, -gy, 1.0]))
        Rm = frame_from(nrm, (math.cos(k), math.sin(k), 0.0))
        V, F = lathe(prof, 12, wob=0.0008, seed=k)
        V = V @ Rm.T + np.array([bx, by, z - 0.0035])
        parts.append((V, F))
        for a in (0.0, PI / 2):                                                              # the thread cross
            c, s = math.cos(a + 0.2 * k), math.sin(a + 0.2 * k)
            path = np.array([[-0.011 * c, -0.011 * s, 0.0008], [-0.005 * c, -0.005 * s, 0.0053], [0.005 * c, 0.005 * s, 0.0053], [0.011 * c, 0.011 * s, 0.0008]])
            Tv, Tf = tube(path @ Rm.T + np.array([bx, by, z - 0.0035]), 0.0009, 4)
            parts.append((Tv, Tf))
    V, F, _ = merge([(p[0], p[1]) for p in parts])
    return V, F


def straw_burst(field, seed=5):
    """What has worked out of the split: a few broken, bent stalks along its length, some that have dropped on the bed and the floor.
    Returns V, F, UV (per vertex)."""
    r = np.random.RandomState(seed)
    parts, uvs = [], []

    def stalk(path, rad):
        path = np.asarray(path, float)
        fine = np.concatenate([np.linspace(p, q, 4)[:-1] for p, q in zip(path, path[1:])] + [path[-1:]])
        for _ in range(1):
            fine[1:-1] = 0.15 * fine[:-2] + 0.7 * fine[1:-1] + 0.15 * fine[2:]
        V, F = tube(fine, rad, 5)
        parts.append((V, F))
        uvs.append(np.stack([np.full(len(V), len(parts) * 0.1), np.arange(len(V)) * 0.01], 1))
    for i in range(13):                                                  # poking out along the split, each snapped once
        y = -1.38 + (i / 12 - 0.5) * 0.118 + r.normal(0, 0.004)
        o = np.array([0.902, y, 0.486 + r.normal(0, 0.006)])
        d = unit(np.array([-1.0, r.normal(0, 0.9), r.normal(0.25, 0.5)]))
        L1, L2 = r.uniform(0.014, 0.034), r.uniform(0.008, 0.034)
        k = unit(d * 0.5 + np.array([r.normal(-0.2, 0.5), r.normal(0, 0.8), r.normal(-0.9, 0.5)]))
        p1 = o + d * (0.012 + L1)
        stalk([o, p1, p1 + k * L2], r.uniform(0.0007, 0.0014))
    for i in range(6):                                                   # fallen on the tick and the sheet
        x, y, a, L = r.uniform(0.915, 1.02), -1.40 + r.uniform(-0.13, 0.13), r.uniform(0, PI), r.uniform(0.02, 0.055)
        b = a + r.normal(0, 0.5)
        q = np.array([[x, y], [x + math.cos(a) * L * 0.6, y + math.sin(a) * L * 0.6], [x + math.cos(a) * L * 0.6 + math.cos(b) * L * 0.4, y + math.sin(a) * L * 0.6 + math.sin(b) * L * 0.4]])
        q = np.concatenate([np.linspace(u, v, 4)[:-1] for u, v in zip(q, q[1:])] + [q[-1:]])
        z = field.sample(field.top, q[:, 0], q[:, 1]) + 0.0022
        z = np.linspace(z[0], z[-1], len(z)) + np.max(z - np.linspace(z[0], z[-1], len(z)))
        stalk(np.column_stack([q, z])[::3], r.uniform(0.0007, 0.0013))
    for i in range(11):                                                  # and on the boards under it
        x, y, a, L = r.uniform(0.70, 0.90), -1.36 + r.normal(0, 0.11), r.uniform(0, PI), r.uniform(0.018, 0.06)
        b = a + r.normal(0, 0.6)
        rad = r.uniform(0.0007, 0.0014)
        p = np.array([x, y, FLOOR + rad + 0.0003])
        m = p + np.array([math.cos(a), math.sin(a), 0.0]) * L * 0.6 + np.array([0, 0, r.uniform(0, 0.003)])
        stalk([p, m, np.array([m[0] + math.cos(b) * L * 0.4, m[1] + math.sin(b) * L * 0.4, p[2]])], rad)
    V, F, _ = merge([(p[0], p[1]) for p in parts])
    return V, F, np.concatenate(uvs)


def paper_wad(seed=4):
    """A newspaper folded small and folded again, thick as a thumb: the wad the leg stands on. V, F."""
    parts = []
    r = np.random.RandomState(seed)
    for k in range(5):
        lo = np.array([-0.036 + r.uniform(-0.004, 0.004), -0.030 + r.uniform(-0.004, 0.004), k * 0.0027])
        hi = np.array([0.036 + r.uniform(-0.004, 0.004), 0.030 + r.uniform(-0.004, 0.004), k * 0.0027 + 0.0031])
        V, F = rbox_mesh(lo, hi, 0.0011, 0.0013, 0.006, noise=0.0006, seed=seed + k)
        V = transform(V, rot_z=r.uniform(-0.12, 0.12))
        parts.append((V, F))
    V, F, _ = merge([(p[0], p[1]) for p in parts])
    return V, F


# ------------------------------------------------------------------------------------------------ darns, pot, boots, trunk, bonnet
def darn_patch(P, h, centre_uv, size, off, f=3, seed=0):
    """A darned patch laid on a cloth: samples the cloth's surface over a rounded rectangle of rest-coordinates and pads it by `off`."""
    U = upsample(P, f)
    hh = h / f
    N = grid_normals(U)
    nu, nv = U.shape[:2]
    a, b = size
    gu = np.linspace(-0.5, 0.5, max(6, int(a / 0.006)))
    gv = np.linspace(-0.5, 0.5, max(6, int(b / 0.006)))
    GU, GV = np.meshgrid(gu, gv, indexing="ij")
    r = np.random.RandomState(seed)
    ph = r.uniform(0, 6, 4)
    su = centre_uv[0] + GU * a * (1 + 0.07 * np.sin(5 * GV + ph[0]) + 0.04 * np.sin(11 * GV + ph[1]))
    sv = centre_uv[1] + GV * b * (1 + 0.07 * np.sin(5 * GU + ph[2]) + 0.04 * np.sin(9 * GU + ph[3]))
    rr = np.maximum(np.abs(GU), np.abs(GV)) * 2.0
    fi, fj = su / hh, sv / hh
    i0, j0 = np.clip(np.floor(fi).astype(int), 0, nu - 2), np.clip(np.floor(fj).astype(int), 0, nv - 2)
    tx, ty = (fi - i0)[..., None], (fj - j0)[..., None]
    pos = U[i0, j0] * (1 - tx) * (1 - ty) + U[i0 + 1, j0] * tx * (1 - ty) + U[i0, j0 + 1] * (1 - tx) * ty + U[i0 + 1, j0 + 1] * tx * ty
    nor = unit(N[i0, j0] * (1 - tx) * (1 - ty) + N[i0 + 1, j0] * tx * (1 - ty) + N[i0, j0 + 1] * (1 - tx) * ty + N[i0 + 1, j0 + 1] * tx * ty)
    edge = np.clip(1 - rr, 0, 1)
    lift = off * (0.3 + 0.7 * smoothstep(0.0, 0.18, edge))
    top = pos + nor * lift[..., None]
    bot = pos + nor * (0.3 * off)
    V, F, UV = double_surface(top, bot, 0.006)
    UV = UV * 1.0 + np.array(centre_uv)
    return V, F, UV


def chamber_pot(seed=5):
    out = [(0.0, 0.0), (0.060, 0.0), (0.078, 0.002), (0.082, 0.007), (0.090, 0.022), (0.108, 0.050), (0.122, 0.083), (0.123, 0.108), (0.117, 0.127),
           (0.116, 0.136), (0.121, 0.141), (0.1265, 0.1465), (0.1245, 0.1515), (0.118, 0.1525), (0.1115, 0.1485), (0.1105, 0.1425),
           (0.1085, 0.128), (0.1105, 0.105), (0.1075, 0.08), (0.092, 0.05), (0.074, 0.026), (0.058, 0.014), (0.0, 0.012)]
    V, F = lathe(out, 44, wob=0.0016, seed=seed)
    pth = np.array([(0.121, 0.0, 0.123), (0.142, 0.0, 0.133), (0.162, 0.0, 0.122), (0.168, 0.0, 0.098), (0.156, 0.0, 0.066), (0.133, 0.0, 0.046), (0.114, 0.0, 0.044)])
    Hv, Hf = tube(pth, [0.0085, 0.0095, 0.0105, 0.0105, 0.0095, 0.0085, 0.0085], 10)
    return V, F, Hv, Hf


def boot(seed=6, worn=1.0):
    """A worn side-sprung boot standing on its sole, toe along +x. Returns list of (name, V, F, material key)."""
    r = np.random.RandomState(seed)
    spine = np.array([(0.140, 0, 0.026), (0.118, 0, 0.030), (0.075, 0, 0.037), (0.025, 0, 0.054), (-0.020, 0, 0.085), (-0.048, 0, 0.120),
                      (-0.060, 0, 0.150), (-0.062, 0, 0.172)])
    rad = [(0.012, 0.012), (0.030, 0.022), (0.042, 0.026), (0.040, 0.032), (0.037, 0.036), (0.036, 0.036), (0.0375, 0.038), (0.0385, 0.039)]
    ts = np.linspace(0, len(spine) - 1, 28)
    path = np.array([np.interp(ts, np.arange(len(spine)), spine[:, k]) for k in range(3)]).T
    radv = np.array([[np.interp(t, np.arange(len(rad)), [q[k] for q in rad]) for k in range(2)] for t in ts])
    V, F = tube(path, radv, 18)
    nz = Noise(seed, 3, 6)
    k = np.repeat(np.arange(len(path)), 18)
    nrm = unit(V[:len(path) * 18] - path[k])
    V[:len(path) * 18] += nrm * (nz(V[:len(path) * 18] * 5.0, 2.5, 3) * 0.0022 * worn)[:, None]
    parts = [("upper", V, F, "leather")]
    sole, sf = rbox_mesh((-0.088, -0.048, 0.0), (0.148, 0.048, 0.012), 0.004, 0.004, 0.02, noise=0.0008, seed=seed)
    heel, hf = rbox_mesh((-0.094, -0.040, 0.0), (-0.040, 0.040, 0.030), 0.004, 0.004, 0.02, noise=0.0008, seed=seed + 1)
    parts.append(("sole", *merge([(sole, sf), (heel, hf)])[:2], "leather_dark"))
    for sgn in (-1, 1):                                                                    # the elastic gussets
        pv, pf = rbox_mesh((-0.045, sgn * 0.0345 - 0.003, 0.07), (0.0, sgn * 0.0345 + 0.003, 0.135), 0.002, 0.004, 0.01, noise=0.0008, seed=seed + sgn)
        parts.append(("gusset", pv + np.array([0.0, sgn * 0.0, 0.0]), pf, "crepe"))
    tab = tube(np.array([(-0.066, -0.012, 0.166), (-0.078, -0.012, 0.182), (-0.082, 0.0, 0.190), (-0.078, 0.012, 0.182), (-0.066, 0.012, 0.166)]), 0.0035, 6)
    parts.append(("tab", tab[0], tab[1], "leather"))
    return parts


def lid_arch(y, yc, R, y_half, z_edge):
    return z_edge + (np.sqrt(np.maximum(R * R - (y - yc) ** 2, 0)) - math.sqrt(R * R - y_half ** 2))


def ribbon(path, width, thick, side_axis=None, up=None):
    """A flat strap along a 3D polyline: width across (along `up`-ish side axis), thickness along the surface normal."""
    path = np.asarray(path, float)
    T = unit(np.gradient(path, axis=0))
    side = np.broadcast_to(unit(side_axis), T.shape) if side_axis is not None else unit(np.cross(T, up if up is not None else np.array([0, 0, 1.0])))
    nrm = unit(np.cross(side, T))
    nv = max(3, int(width / 0.008))
    ss = np.linspace(-0.5, 0.5, nv)
    top = path[:, None, :] + side[:, None, :] * (ss * width)[None, :, None] + nrm[:, None, :] * thick * 0.5
    bot = path[:, None, :] + side[:, None, :] * (ss * width)[None, :, None] - nrm[:, None, :] * thick * 0.5
    return double_surface(top, bot, 0.008)


def trunk(spec):
    """The tin trunk: parts [(name, V, F, matkey)]. Footprint spec.BOX (x, y centre, w along x, d along y, h overall)."""
    b = spec.BOX
    x0, x1 = b["x"] - b["w"] / 2, b["x"] + b["w"] / 2
    y0, y1 = b["y"] - b["d"] / 2, b["y"] + b["d"] / 2
    yc = 0.5 * (y0 + y1)
    zb, zr = 0.014, 0.195                                           # body bottom, body top (where the lid begins)
    parts = []
    Vb, Fb = rbox_mesh((x0, y0, zb), (x1, y1, zr), 0.011, 0.006, 0.02, noise=0.0011, seed=3)
    parts.append(("body", Vb, Fb, "tin"))
    for i, (fx, fy) in enumerate(((x0 + 0.03, y0 + 0.03), (x1 - 0.03, y0 + 0.03), (x0 + 0.03, y1 - 0.03), (x1 - 0.03, y1 - 0.03))):   # stubby feet
        fv, ff = rbox_mesh((fx - 0.022, fy - 0.022, 0.0), (fx + 0.022, fy + 0.022, zb + 0.004), 0.004, 0.005, 0.02, seed=i)
        parts.append((f"foot{i}", fv, ff, "wood"))
    yh, sag = 0.5 * b["d"], b["h"] - 0.005 - (zr + 0.02)
    R = (yh * yh + sag * sag) / (2 * sag)
    Vl, Fl = rbox_mesh((x0 - 0.004, y0 - 0.004, zr - 0.012), (x1 + 0.004, y1 + 0.004, b["h"] - 0.005), 0.010, 0.007, 0.018, noise=0.0011, seed=5)
    Vl[:, 2] = (zr - 0.012) + (Vl[:, 2] - (zr - 0.012)) / ((b["h"] - 0.005) - (zr - 0.012)) * (lid_arch(Vl[:, 1], yc, R, yh, zr + 0.02) - (zr - 0.012))
    parts.append(("lid", Vl, Fl, "tin"))
    bead, bf = rbox_mesh((x0 - 0.003, y0 - 0.003, zr - 0.016), (x1 + 0.003, y1 + 0.003, zr - 0.002), 0.004, 0.005, 0.02, seed=7)
    parts.append(("bead", bead, bf, "tin"))
    for i, sx in enumerate((x0 + 0.13, x1 - 0.13)):                                    # two straps over the lid and down both sides
        path = [(sx, y1 + 0.0045, 0.045), (sx, y1 + 0.0045, zr + 0.02)]
        for yy in np.linspace(y1, y0, 22)[1:-1]:
            path.append((sx, yy, float(lid_arch(yy, yc, R, yh, zr + 0.02)) + 0.0045))
        path += [(sx, y0 - 0.0045, zr + 0.02), (sx, y0 - 0.0045, 0.045)]
        rv, rf, ru = ribbon(np.array(path), 0.036, 0.0045, side_axis=np.array([1.0, 0, 0]))
        parts.append((f"strap{i}", rv, rf, "leather"))
        for k, yy in enumerate((y1 + 0.0066, y0 - 0.0066)):                                # buckle plate at the foot of each strap
            pv, pf = rbox_mesh((sx - 0.019, yy - 0.0012, 0.032), (sx + 0.019, yy + 0.0012, 0.06), 0.0008, 0.002, 0.01, seed=i * 2 + k)
            parts.append((f"buckle{i}{k}", pv, pf, "iron"))
    # hasp and lock plate on the front (north) face
    hx = 0.5 * (x0 + x1)
    pv, pf = rbox_mesh((hx - 0.027, y1 + 0.0035, zr - 0.075), (hx + 0.027, y1 + 0.0068, zr + 0.018), 0.0016, 0.003, 0.01, noise=0.0004, seed=2)
    parts.append(("hasp", pv, pf, "iron"))
    ring, rf2 = tube(np.array([(hx + 0.0, y1 + 0.0068, zr - 0.080), (hx + 0.012, y1 + 0.016, zr - 0.088), (hx + 0.0, y1 + 0.022, zr - 0.098),
                               (hx - 0.012, y1 + 0.016, zr - 0.088), (hx + 0.0, y1 + 0.0068, zr - 0.080)]), 0.0022, 6)
    parts.append(("staple", ring, rf2, "iron"))
    for i, (cx, cy, ex, ey) in enumerate(((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1))):                         # corner plates
        za, zb2 = zb + 0.012, zr - 0.02
        for k, (p_, q_) in enumerate((((cx, cy - ey * 0.0035, za), (cx + ex * 0.055, cy, zb2)), ((cx - ex * 0.0035, cy, za), (cx, cy + ey * 0.055, zb2)))):
            lo_, hi_ = np.minimum(p_, q_), np.maximum(p_, q_)
            pv, pf = rbox_mesh(lo_, hi_, 0.0012, 0.004, 0.02, seed=i * 3 + k)
            parts.append((f"corner{i}{k}", pv, pf, "iron"))
    hv, hf3 = tube(np.array([(x0 - 0.004, yc - 0.05, zr - 0.03), (x0 - 0.026, yc - 0.045, zr - 0.012), (x0 - 0.030, yc, zr - 0.006), (x0 - 0.026, yc + 0.045, zr - 0.012), (x0 - 0.004, yc + 0.05, zr - 0.03)]), 0.0042, 8)
    parts.append(("handle", hv, hf3, "iron"))
    return parts


def post_profile(H, seed):
    r = random.Random(seed)
    j = lambda: r.uniform(-0.0008, 0.0008)
    h38 = H * 0.38
    return [(0.027 + j(), 0.0), (0.031 + j(), 0.010), (0.030, 0.035), (0.024, 0.050), (0.0285 + j(), 0.068), (0.0285, h38), (0.0245, h38 + 0.006),
            (0.0305 + j(), h38 + 0.020), (0.0285, h38 + 0.034), (0.0285 + j(), H - 0.11), (0.0235, H - 0.10), (0.031, H - 0.088), (0.0245, H - 0.072),
            (0.0185, H - 0.062), (0.0105, H - 0.054), (0.019 + j(), H - 0.044), (0.0265, H - 0.028), (0.0245, H - 0.012), (0.012, H - 0.003), (0.0, H)]


def head_board():
    """The shaped head board: V, F, UV (grain along x) -- a panel under a swept crest."""
    x0, x1, yb = 0.906, 1.744, HEAD_Y
    xc, hw = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
    z0, z1 = 0.62, 0.96
    V, F = rbox_mesh((x0, yb - 0.011, z0), (x1, yb + 0.011, z1), 0.004, 0.006, 0.016, noise=0.0004, seed=2)
    t = (V[:, 2] - z0) / (z1 - z0)
    top = 0.9675 + 0.022 + 0.072 * np.sqrt(np.maximum(1 - ((V[:, 0] - xc) / hw) ** 2, 0)) ** 1.4
    V[:, 2] = z0 + t * (top - z0)
    uv = corner_uv(V, F)
    return V, F, uv


def wood_uv_obj(col, name, V, F, kind="oak"):
    from setkit import mats
    return make_obj(col, name, V, F, corner_uv(V, F), mats.dark_oak(kind), True, uv_name="h2uv")


def build_frame(col, spec):
    from setkit import timber, mats
    objs = []
    for (nm, x, y, H, seed) in (("PostHW", POSTS_X[0], HEAD_Y, 1.12, 1), ("PostHE", POSTS_X[1], HEAD_Y, 1.12, 2), ("PostFW", POSTS_X[0], FOOT_Y, 0.82, 3), ("PostFE", POSTS_X[1], FOOT_Y, 0.82, 4)):
        z0 = FLOOR + (0.0135 if nm == "PostFW" else 0.0)                                  # the foot post that stands on the wad of paper
        objs += timber.turned(col, PRE + nm, (x, y, z0), post_profile(H - z0, seed), seed=seed, sides=20)
    J = []
    J.append(dict(p0=(0.8975, -1.73, 0.255), p1=(0.8975, 0.06, 0.255), a=0.027, b=0.110, wear=0.7, chamfer=0.004))        # west side rail
    J.append(dict(p0=(1.7515, -1.73, 0.255), p1=(1.7515, 0.06, 0.255), a=0.027, b=0.110, wear=0.5, chamfer=0.004))        # east side rail
    J.append(dict(p0=(0.912, -1.74, 0.232), p1=(0.912, 0.055, 0.232), a=0.026, b=0.026, chamfer=0.003))                    # cleats under the slats
    J.append(dict(p0=(1.738, -1.74, 0.232), p1=(1.738, 0.055, 0.232), a=0.026, b=0.026, chamfer=0.003))
    objs += timber.joinery(col, PRE + "Rails", J, seed=5)
    H = []
    H.append(dict(p0=(0.91, HEAD_Y, 0.60), p1=(1.74, HEAD_Y, 0.60), a=0.032, b=0.075, wear=0.6))                           # head rails
    H.append(dict(p0=(0.91, HEAD_Y, 0.925), p1=(1.74, HEAD_Y, 0.925), a=0.032, b=0.075, wear=0.8))
    H.append(dict(p0=(0.91, FOOT_Y, 0.60), p1=(1.74, FOOT_Y, 0.60), a=0.030, b=0.070, wear=0.8))                          # foot rails
    H.append(dict(p0=(0.91, FOOT_Y, 0.745), p1=(1.74, FOOT_Y, 0.745), a=0.030, b=0.075, wear=1.0))
    objs += timber.joinery(col, PRE + "BoardRails", H, seed=6)
    sl = []
    r = random.Random(7)
    for i in range(9):
        yy = -1.64 + 0.2 * i + r.uniform(-0.012, 0.012)
        if i == 4:
            sl.append(dict(p0=(0.915, yy, 0.252), p1=(1.34, yy + 0.01, 0.250), a=0.078, b=0.014, wear=0.9, chamfer=0.002))      # a broken slat: one half dropped
            sl.append(dict(p0=(1.34, yy + 0.01, 0.250), p1=(1.735, yy - 0.01, 0.232), a=0.078, b=0.014, wear=0.9, chamfer=0.002))
        elif i == 6:
            continue                                                                    # one is missing
        else:
            sl.append(dict(p0=(0.915, yy, 0.2555), p1=(1.735, yy + r.uniform(-0.01, 0.01), 0.2555 + r.uniform(-0.004, 0.003)), a=0.078 + r.uniform(-0.006, 0.006), b=0.014, wear=0.6, chamfer=0.002))
    objs += timber.joinery(col, PRE + "Slats", sl, seed=8, kind="floor")
    for k, x in enumerate(np.linspace(0.99, 1.66, 7)):                                   # foot spindles
        r2 = random.Random(20 + k)
        prof = [(0.009, 0.0), (0.0125, 0.008), (0.0095, 0.02), (0.0125 + r2.uniform(-0.001, 0.001), 0.045), (0.009, 0.07), (0.0, 0.075)]
        objs += timber.turned(col, PRE + f"Spindle{k}", (x, FOOT_Y, 0.635), prof, seed=30 + k, sides=12)
    V, F, uv = head_board()
    objs.append(make_obj(col, PRE + "HeadBoard", V, F, uv, mats.dark_oak("oak"), True, uv_name="h2uv"))
    return objs


# ------------------------------------------------------------------------------------------------ the bedding: layers laid one on another
def layer_collider(clouds, margin):
    S = np.concatenate([c[0] for c in clouds])
    N = np.concatenate([c[1] for c in clouds])
    return cloud_collider(S, N, margin)


def lay(name, W, L, h, centre, z0, yaw, thick, colliders, steps, seed, squeeze=None, amp=0.0, lam=0.15, k_bend=0.3, iters=6, extra=10):
    nu, nv = int(round(W / h)) + 1, int(round(L / h)) + 1
    P0 = start_grid(nu, nv, h, centre[0], centre[1], z0, yaw=yaw, squeeze=squeeze, amp=amp, lam=lam, seed=seed)
    c = Cloth(nu, nv, h, P0, thick, name)
    c.k_bend = k_bend
    drop(c, colliders, steps=steps, iters=iters, extra=extra)
    return c


def bedding(log=print):
    """Runs the whole cloth simulation: sheet, bolster, pillow, grey blanket, brown blanket, crochet cover. Returns a dict."""
    import time
    t = time.time()
    field = BedField()
    base = static_colliders(0.0045)
    out = {"field": field}
    sheet = lay("sheet", 1.10, 1.62, 0.025, (1.41, -0.78), 0.57, 0.34, 0.003, base, 54, 3, squeeze=lambda s: 1.0 - 0.12 * smoothstep(0.2, 1.0, s), amp=0.014, lam=0.24, k_bend=0.25)
    out["sheet"] = sheet
    field.add_cloth(sheet, 0.0016)
    log(f"  sheet {time.time() - t:.1f}s")
    out["bolster"] = bolster(field)
    field.add_prop(out["bolster"][3])
    out["pillow"] = pillow(field)
    field.add_prop(out["pillow"][1])
    prop = height_collider(lambda x, y: field.sample(field.prop, x, y), 0.0048)
    clouds = [surface_cloud(sheet)[:2]]
    B = lay("blanketB", 1.20, 1.45, 0.03, (1.19, -0.58), 0.72, 0.07, 0.006, base + [prop, layer_collider(clouds, 0.0095)], 90, 11,
            squeeze=lambda s: 0.80 - 0.30 * smoothstep(0.0, 1.0, s), amp=0.040, lam=0.15, k_bend=0.5)
    out["B"] = B
    log(f"  blanket B {time.time() - t:.1f}s")
    clouds.append(surface_cloud(B)[:2])
    A = lay("blanketA", 1.11, 1.20, 0.03, (1.25, -0.30), 0.78, -0.08, 0.007, base + [prop, layer_collider(clouds, 0.0105)], 90, 5,
            squeeze=lambda s: 0.74 - 0.28 * smoothstep(0.0, 1.0, s), amp=0.05, lam=0.15, k_bend=0.6)
    out["A"] = A
    log(f"  blanket A {time.time() - t:.1f}s")
    clouds.append(surface_cloud(A)[:2])
    C = lay("crochet", 0.78, 0.63, 0.03, (1.32, 0.00), 0.86, 0.08, 0.011, base + [prop, layer_collider(clouds, 0.0135)], 80, 13, k_bend=0.35)
    out["C"] = C
    log(f"  crochet {time.time() - t:.1f}s")
    return out


def pick_darns(B, later, n=5, seed=3):
    """Spots on the grey blanket that show: facing up or west, not under another layer."""
    r = np.random.RandomState(seed)
    U = upsample(B.P, 2)
    N = grid_normals(U)
    hh = B.h / 2
    S = np.concatenate([c[0] for c in later])
    try:
        from mathutils.kdtree import KDTree
        kd = KDTree(len(S))
        for i, p in enumerate(S):
            kd.insert(tuple(map(float, p)), i)
        kd.balance()
        near = lambda p: kd.find(tuple(map(float, p)))[2]
    except ImportError:
        from scipy.spatial import cKDTree
        ck = cKDTree(S)
        near = lambda p: ck.query(p)[0]
    cand = []
    for _ in range(400):
        i, j = r.randint(8, U.shape[0] - 8), r.randint(8, U.shape[1] - 8)
        p, nrm = U[i, j], N[i, j]
        if p[2] < 0.2 or not (nrm[2] > 0.75 or nrm[0] < -0.8):
            continue
        if near(p) < 0.05:
            continue
        cand.append((i * hh, j * hh, p))
    picked = []
    for (u, v, p) in cand:
        if all(np.linalg.norm(p - q[2]) > 0.22 for q in picked):
            picked.append((u, v, p))
        if len(picked) >= n:
            break
    return [(u, v) for u, v, _ in picked]


# ------------------------------------------------------------------------------------------------ assembling
def rot_matrix(rz=0.0, rx=0.0, ry=0.0):
    cz, sz, cx, sx, cy, sy = math.cos(rz), math.sin(rz), math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]])
    Rx = np.array([[1.0, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1.0, 0], [-sy, 0, cy]])
    return Rz @ Ry @ Rx


def place_v(V, loc, rz=0.0, rx=0.0, ry=0.0, sit=None):
    """Rotate then move V (n, 3); sit = z that the lowest point must rest on."""
    W = np.asarray(V, float) @ rot_matrix(rz, rx, ry).T + np.asarray(loc, float)
    if sit is not None:
        W[:, 2] += sit - W[:, 2].min()
    return W


def build(col, spec):
    import time
    from setkit import mats
    t0 = time.time()
    objs = []
    iron, wood = mats.wrought_iron(), mats.dark_oak("bench")
    M = {"tin": mat_tin(), "leather": mat_leather(), "leather_dark": mat_leather("leather_dark", (0.012, 0.009, 0.007)), "iron": iron, "wood": wood,
         "crepe": mat_crepe(), "enamel": mat_enamel()}
    objs += build_frame(col, spec)

    # the stuffed tick, its buttons, the burst seam
    Pm, Fm, nm = mattress_mesh()
    burst = np.exp(-(((Pm[:, 0] - 0.886) / 0.030) ** 2 + ((Pm[:, 2] - 0.495) / 0.034) ** 2)) * np.exp(-(((Pm[:, 1] + 1.38) / 0.062) ** 4))
    core = smoothstep(0.5, 0.8, burst)
    lip = smoothstep(0.12, 0.35, burst) - smoothstep(0.35, 0.6, burst)
    Pm += nm * (0.0065 * lip - 0.013 * core)[:, None]
    objs.append(make_obj(col, PRE + "Mattress", Pm, Fm, tick_uv(Pm, Fm), mat_ticking(), True, attrs={"burst": burst}))
    bv, bf = buttons(None)
    objs.append(make_obj(col, PRE + "Buttons", bv, bf, corner_uv(bv, bf, 20.0), mats.plain(MPRE + "button", (0.03, 0.034, 0.05), 0.85), True))
    wv, wf = paper_wad()
    objs.append(make_obj(col, PRE + "PaperWad", transform(wv, (POSTS_X[0] + 0.002, FOOT_Y + 0.003, FLOOR + 0.001), 0.7), wf, corner_uv(wv, wf, 1.0), mat_paper(), True))

    # the bedding
    sim = bedding(print)
    print(f"  bedding simulated in {time.time() - t0:.1f}s")
    sv, sf, su = straw_burst(sim["field"])
    objs.append(make_obj(col, PRE + "StrawBurst", sv, sf, su, mats.plain(MPRE + "straw", (0.27, 0.195, 0.085), 0.55), True))
    sheet_m = mat_linen("sheet", (0.31, 0.295, 0.245), 1.0, None, 1.0, 1.0, (1.10, 1.62), 0.55)
    case_m = mat_linen("pillowcase", (0.33, 0.32, 0.27), 0.9, None, 4.0, 0.7)
    grey_m = mat_wool("grey_wool", (0.115, 0.125, 0.135), (0.055, 0.06, 0.066), (), True, 1.0, 2.0, 1.0, 170.0, (1.20, 1.45), (0.022, 0.024, 0.027))
    LA = 1.20
    brown_m = mat_wool("army_wool", (0.135, 0.082, 0.044), (0.055, 0.034, 0.019), [(0.10, 0.155, (0.018, 0.014, 0.01)), (0.17, 0.185, (0.15, 0.035, 0.02)),
                                                                                   (LA - 0.185, LA - 0.17, (0.15, 0.035, 0.02)), (LA - 0.155, LA - 0.10, (0.018, 0.014, 0.01))],
                       True, 1.0, 6.0, 1.0, 190.0, (1.11, LA), (0.010, 0.007, 0.005))
    darn_m = mat_darn()
    croc_m = mat_crochet()
    for key, nm_, h, th, f, wr, hem, hk, m_, sd in (("sheet", "Sheet", 0.025, 0.003, 2, 0.0012, 0.018, 1.0, sheet_m, 1), ("B", "BlanketGrey", 0.03, 0.006, 3, 0.0022, 0.025, 0.7, grey_m, 2),
                                                      ("A", "BlanketBrown", 0.03, 0.007, 3, 0.0024, 0.025, 0.7, brown_m, 3), ("C", "Crochet", 0.03, 0.011, 3, 0.0016, 0.03, 0.5, croc_m, 4)):
        V, F, UV, info = cloth_mesh(sim[key].P, h, th, f=f, wrinkle=wr, hem=hem, hem_k=hk, seed=sd)
        objs.append(make_obj(col, PRE + nm_, V, F, UV, m_, True))
    V, F, UV = sim["bolster"][:3]
    objs.append(make_obj(col, PRE + "Bolster", V, F, UV, case_m, True))
    from setkit import cloth as cl
    slip = cl.fabric(MPRE + "pillow", "linen", (0.31, 0.285, 0.215), (0.36, 0.335, 0.265), grime=0.45, creases=0.5)
    pl = sim["pillow"][0].finish(col, PRE + "Pillow", slip, thick=0.0018, hem=0.0, wear=0.2,
                                 dirt=[(1.29, -1.35, 0.60, 0.085, 0.42), (1.40, -1.43, 0.60, 0.06, 0.34), (1.12, -1.28, 0.60, 0.05, 0.30)])
    white = cl.plain(MPRE + "pillow_thread", (0.20, 0.17, 0.12), 0.9, 0.1)
    pl.stitches(col, PRE + "PillowSeam", [("over." + e, 0.0065) for e in ("bottom", "right", "top", "left")] + [("over", [(0.262, y) for y in np.linspace(-0.19, 0.19, 60)])], white, 0.005, 0.0032, 0.0004)
    later = [surface_cloud(sim["A"])[:2], surface_cloud(sim["C"])[:2]]
    for i, (u, v) in enumerate(pick_darns(sim["B"], later, 5)):
        V, F, UV = darn_patch(sim["B"].P, 0.03, (u, v), (0.115 + 0.02 * (i % 2), 0.09 + 0.015 * (i % 3)), 0.0034 + 0.0002 * i, 3, i)
        objs.append(make_obj(col, PRE + f"Darn{i}", V, F, UV, darn_m, True))

    # under the bed
    pv, pf, hv, hf = chamber_pot(5)
    pv, hv = place_v(pv, (1.12, -0.93, FLOOR), rz=0.2), place_v(hv, (1.12, -0.93, FLOOR), rz=0.2)
    objs.append(make_obj(col, PRE + "ChamberPot", pv, pf, corner_uv(pv, pf), M["enamel"], True))
    objs.append(make_obj(col, PRE + "ChamberPotHandle", hv, hf, corner_uv(hv, hf), M["enamel"], True))
    for k, (loc, rz, rx) in enumerate((((1.42, -0.46, 0.0), PI + 0.3, 0.0), ((1.17, -0.30, 0.0), -0.7, PI / 2 + 0.05))):
        parts = [(nm_, place_v(V, loc, rz, rx), F, key) for (nm_, V, F, key) in boot(6 + k, 1.0 + 0.4 * k)]
        dz = FLOOR - min(p[1][:, 2].min() for p in parts)
        for (nm_, W, F, key) in parts:
            W[:, 2] += dz
            objs.append(make_obj(col, PRE + f"Boot{k}_{nm_}", W, F, corner_uv(W, F), M[key], True))

    # the trunk and the bonnet
    for (nm_, V, F, key) in trunk(spec):
        objs.append(make_obj(col, PRE + "Trunk_" + nm_, V, F, corner_uv(V, F), M[key], True))
    b = spec.BOX
    lid = cl.collider(PRE + "Trunk", ((b["x"] - 0.35, b["y"] - 0.25, 0.12), (b["x"] + 0.35, b["y"] + 0.25, 0.6)), push=False)
    lid = cl.relief(lid, (b["x"] - 0.30, b["y"] - 0.175), (b["x"] + 0.30, b["y"] + 0.175))
    plaid = cl.fabric(MPRE + "trunk_shawl", "serge", (0.040, 0.047, 0.040), (0.060, 0.068, 0.058), stripes=[((0.10, 0.030, 0.022), 0.085, 0.10), ((0.013, 0.014, 0.015), 0.085, 0.34, 0.042)],
                      checks=[((0.10, 0.030, 0.022), 0.085, 0.10), ((0.013, 0.014, 0.015), 0.085, 0.34, 0.042)], grime=0.4, wear_to=(0.13, 0.12, 0.10))
    fs = cl.folded_pile("millers2_trunk_shawl", 0.26, 1.16, 3, (b["x"] + 0.035, b["y"] + 0.005, float(lid["V"][:, 2].max()) + 0.002), 0.10, "serge", [lid], seed=8)
    fs.finish(col, PRE + "TrunkShawl", plaid, thick=0.0034, hem=0.0)
    fs.fray(col, PRE + "TrunkShawlFringe", ["cloth.bottom", "cloth.top"], plaid, 0.045, 0.009, 0.0006, knots=True, seed=8)
    print(f"MILLERS2 bed built in {time.time() - t0:.1f}s")
    return None


TEST_VIEWS = [
    ((-1.35, 0.95, 1.5), (1.35, -0.95, 0.6), 18),        # 0 the spec Bed camera
    ((1.35, 1.6, 1.6), (-1.45, -1.35, 0.9), 16),         # 1 the Door camera
    ((-0.15, 0.85, 1.3), (1.3, -0.8, 0.45), 26),         # 2 the whole bed
    ((0.62, -0.92, 0.98), (1.3, -1.42, 0.58), 28),       # 3 pillow end, 0.9 m
    ((0.42, -0.1, 0.78), (0.95, -0.3, 0.38), 28),        # 4 the blanket folds hanging over the west side, 0.6 m
    ((-0.78, -1.45, 0.72), (-1.45, -1.62, 0.22), 28),     # 5 the trunk and the folded shawl, 0.7 m
    ((1.38, 1.25, 0.26), (1.2, -0.6, 0.14), 24),         # 6 under the bed from the foot
    ((1.35, 0.95, 0.95), (1.3, 0.1, 0.6), 26),           # 7 the foot end and the crochet cover
    ((0.52, -0.35, 0.72), (0.89, -0.5, 0.47), 34),       # 8 blanket folds and darns on the west side
    ((0.62, -0.95, 0.80), (0.89, -1.38, 0.47), 34),      # 9 the burst seam and the bare corner of the tick, 0.6 m
    ((-1.62, -0.92, 0.72), (-1.42, -1.50, 0.2), 30),     # 10 the trunk front: hasp and straps
]
