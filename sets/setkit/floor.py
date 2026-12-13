"""setkit.floor: flagstone floors. Built on hall2/floor.py: every slab is its own stone with a worn rounded arris, chips,
dish, tilt and the odd crack; joints are real gaps with packed dirt lying below; the trodden paths are lower and cleaner.
"""
import math
import random

import numpy as np

from . import core, mats


class Floor:
    """What flagstones() returns: .objects, .outline, .z, .height(x, y) (top of the stone under each point, arrays),
    .wear(x, y) (0..1, how trodden), .bbox."""

    def __init__(self, outline, z, paths):
        self.objects, self.outline, self.z, self.paths = [], list(outline), z, list(paths)
        xs, ys = [p[0] for p in outline], [p[1] for p in outline]
        self.bbox = (min(xs), min(ys), max(xs), max(ys))

    def wear(self, x, y):
        F = core.src("floor")
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        w = np.zeros(np.broadcast(x, y).shape)
        for pts, width, s in self.paths:
            for a, b in zip(pts[:-1], pts[1:]):
                w = np.maximum(w, s * np.exp(-(F._seg_dist(x, y, a, b) / width) ** 2))
        return np.clip(w * (0.6 + 0.8 * F.fbm(x * 1.3, y * 1.3, 11, 3)), 0, 1)

    def _ground(self, x, y):
        F = core.src("floor")
        return -0.004 * self.wear(x, y) - 0.004 * F.fbm(x / 3.5, y / 3.5, 23, 3) + F.Z_SHIFT

    def _raster(self, params, res=0.02):
        x0, y0, x1, y1 = self.bbox
        self._res, self._ox, self._oy = res, x0 - 0.3, y0 - 0.3
        nx, ny = int((x1 - x0 + 0.6) / res) + 2, int((y1 - y0 + 0.6) / res) + 2
        self._ids = np.full((nx, ny), -1, np.int32)
        for i, p in enumerate(params):
            c = p["cell"]
            i0, i1 = int(round((c[0] - self._ox) / res)), int(round((c[1] - self._ox) / res))
            j0, j1 = int(round((c[2] - self._oy) / res)), int(round((c[3] - self._oy) / res))
            self._ids[max(i0, 0):max(i1, 0), max(j0, 0):max(j1, 0)] = i
        f = lambda k: np.array([p[k] for p in params] + [0.0])                      # noqa: E731  (the last entry stands for "no slab")
        cell = np.array([p["cell"] for p in params] + [(0, 1, 0, 1)], float)
        self._a = dict(z0=f("z0"), ax=f("ax"), ay=f("ay"), dish=f("dish"), cx=(cell[:, 0] + cell[:, 1]) / 2, cy=(cell[:, 2] + cell[:, 3]) / 2,
                       hx=(cell[:, 1] - cell[:, 0]) / 2, hy=(cell[:, 3] - cell[:, 2]) / 2)
        self._a["z0"][-1] = -0.02

    def _plane(self, x, y):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        i = np.clip(((x - self._ox) / self._res).astype(np.int64), 0, self._ids.shape[0] - 1)
        j = np.clip(((y - self._oy) / self._res).astype(np.int64), 0, self._ids.shape[1] - 1)
        k = self._ids[i, j]
        a = self._a
        u, v = (x - a["cx"][k]) / a["hx"][k], (y - a["cy"][k]) / a["hy"][k]
        return self.z + a["z0"][k] + np.where(k >= 0, a["ax"][k] * u + a["ay"][k] * v, 0.0) + self._ground(x, y), k, u, v

    def height(self, x, y):
        z, k, u, v = self._plane(x, y)
        return z - self._a["dish"][k] * np.clip(1 - u * u, 0, 1) * np.clip(1 - v * v, 0, 1)


def flagstones(col, name, outline, seed=1, z=0.0, paths=(), sizes=(0.45, 1.25), wide=1.0, across=False, soot=None, damp=1.0, quality=0):
    """A flagstone floor over the plan outline [(x, y), ...] (core.rect / core.circle make outlines). Stones that cross the
    outline run on under the walls. paths: [([(x, y), ...], width, strength 0..1), ...] where feet go: those stones are
    dished, lower and cleaner. sizes: shortest and longest stone; wide scales the course widths; across=True turns the
    courses to run along x. soot: optional function (x, y) -> 0..1 (before a fire). damp: strength of damp at the walls.
    quality 1 = better stone with fewer faults. Slab tops lie 0 to 12 mm BELOW z: sink props about 1 cm.
    Returns a Floor (.objects, .height(x, y), .wear(x, y))."""
    F = core.src("floor")
    rng = random.Random(seed)
    fl = Floor(outline, z, paths)
    x0, y0, x1, y1 = fl.bbox
    poly = fl.outline

    def damp_at(x, y, dais=False):
        d = np.exp(-core.edge_dist(poly, x, y) / 0.9)
        return np.clip(damp * d * (0.55 + 0.9 * F.fbm(x * 0.8, y * 0.8, 41, 3)), 0, 1)
    F.wear_at = fl.wear                                   # the private copy of the hall's floor reads these three
    F.damp_at = damp_at
    F.soot_at = soot if soot else (lambda x, y: np.zeros(np.broadcast(x, y).shape))
    cells = F.layout(rng, x0 - 0.05, x1 + 0.05, y0 - 0.05, y1 + 0.05, sizes[0], sizes[1], wide, swap=across)
    keep = []
    for c in cells:
        sx, sy = np.meshgrid(np.linspace(c[0], c[1], 4), np.linspace(c[2], c[3], 4))
        if core.inside(poly, sx, sy).any():
            keep.append(c)
    params = F.slab_params(keep, rng, z, quality)
    before = core.names(col)
    nb = max(1, int(math.ceil((x1 - x0) / 7.0)))
    F.build_flags(name, params, col, mats.flagstone(), False, np.linspace(x0 - 0.06, x1 + 0.06, nb + 1))
    fl._raster(params)
    # the packed dirt in the joints: one sheet a little below the lower of the neighbouring slabs
    res = 0.05
    xs = np.linspace(x0 - 0.1, x1 + 0.1, int(round((x1 - x0 + 0.2) / res)) + 1)
    ys = np.linspace(y0 - 0.1, y1 + 0.1, int(round((y1 - y0 + 0.2) / res)) + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    zz = fl._plane(gx, gy)[0]
    pad = np.pad(zz, 1, mode="edge")
    zmin = zz.copy()
    for di in (0, 1, 2):
        for dj in (0, 1, 2):
            zmin = np.minimum(zmin, pad[di:di + zz.shape[0], dj:dj + zz.shape[1]])
    holes = np.clip((F.fbm(gx * 2.3, gy * 2.3, 73, 2) - 0.68) / 0.1, 0, 1)
    zz = zmin - 0.0045 - 0.004 * (F.fbm(gx * 9.0, gy * 9.0, 71, 3) - 0.5) - 0.012 * holes
    nxv, nyv = zz.shape
    xyz = np.stack([gx.ravel(), gy.ravel(), zz.ravel()], 1)
    i, j = np.meshgrid(np.arange(nxv - 1), np.arange(nyv - 1), indexing="ij")
    a = (i * nyv + j).ravel()
    faces = np.stack([a, a + nyv, a + nyv + 1, a + 1], 1)
    cx, cy = xyz[faces, 0].mean(1), xyz[faces, 1].mean(1)
    faces = faces[core.inside(poly, cx, cy) | (core.edge_dist(poly, cx, cy) < 0.2)]
    x, y = xyz[:, 0], xyz[:, 1]
    dmp, sot = damp_at(x, y), F.soot_at(x, y)
    wet = np.clip((F.fbm(x / 1.6, y / 1.6, 61, 3) - (0.6 - 0.22 * dmp)) / 0.05, 0, 1) * (1 - sot)
    me = F.make_mesh(name + "_JointDirt", xyz, faces, mats.floor_dirt(), {"h2_b": np.stack([wet, dmp, sot], 1)})
    F.link(name + "_JointDirt", me, col)
    fl.objects = core.new_objects(col, before)
    return fl
