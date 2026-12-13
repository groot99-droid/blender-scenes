"""setkit.scatter: strewn straw, grit and litter as face instances on hidden carrier meshes (cheap: millions of render
faces from a few small meshes). Do not join, apply or unparent a carrier and its child.
"""
import random

import numpy as np

from . import core, mats


def _points(fl, dens, dmax, rs):
    x0, y0, x1, y1 = fl.bbox
    n = int((x1 - x0) * (y1 - y0) * dmax)
    x, y = rs.uniform(x0, x1, n), rs.uniform(y0, y1, n)
    d = dens(x, y)
    keep = (rs.uniform(0, dmax, n) < d) & core.inside(fl.outline, x, y) & (core.edge_dist(fl.outline, x, y) > 0.03)
    return x[keep], y[keep], d[keep]


def straw(col, name, fl, density=120.0, seed=1, edges=3.0, where=None):
    """Strewn straw and rushes on a Floor from floor.flagstones(): single straws, long rushes, loose handfuls, chaff, bent and
    trodden pieces. density: pieces per square metre in the open; edges: how much thicker it lies along the walls; it thins
    to almost nothing on the trodden paths. where: optional function (x, y) -> multiplier (0 keeps an area clear).
    Returns the carrier and piece objects."""
    F = core.src("floor")
    rng, rs = random.Random(seed), np.random.default_rng(seed)
    meshes = F.strand_meshes(rng, mats.straw())
    for i, me in enumerate(meshes):
        me.name = f"{name}_Mesh_{i:02d}"

    def dens(x, y):
        d = density * (1 + edges * np.exp(-core.edge_dist(fl.outline, x, y) / 0.5)) * (0.45 + 1.1 * F.fbm(x * 0.9, y * 0.9, 83, 3))
        d = d * (1 - 0.93 * fl.wear(x, y))
        return d * where(x, y) if where else d
    x, y, d = _points(fl, dens, density * (1 + edges) * 1.6, rs)
    n = len(x)
    z = fl.height(x, y)
    u = rs.random(n)
    lie = np.clip(d / (density * 2.5), 0, 1)
    pc, pr = lie * 0.25, 0.12 + 0.25 * lie
    var = np.where(u < pc, 12 + rs.integers(0, 4, n), np.where(u < pc + pr, 8 + rs.integers(0, 4, n),
                   np.where(u < pc + pr + 0.2, 16 + rs.integers(0, 3, n), np.where(u < pc + pr + 0.36, 19 + rs.integers(0, 5, n),
                            np.where(u < pc + pr + 0.46 + 0.3 * fl.wear(x, y), 24 + rs.integers(0, 5, n), rs.integers(0, 8, n))))))
    ang, scl = rs.uniform(0, 2 * np.pi, n), rs.uniform(0.75, 1.3, n)
    pts = np.stack([x, y, z + 0.0006], 1)
    before = core.names(col)
    for vi, me in enumerate(meshes[:29]):
        m = var == vi
        if m.any():
            F.instancer(f"{name}_{vi:02d}", me, pts[m], ang[m], scl[m], 0.02 if vi < 12 else 0.004 if vi >= 24 else 0.01, rs, col)
    return core.new_objects(col, before)


def lumps(col, name, fl, density=40.0, size=(0.003, 0.012), colours=((0.02, 0.018, 0.015), (0.09, 0.08, 0.065)), seed=1, where=None, rough=0.9):
    """Grit, crumbs, cinders, plaster dust or small rubble scattered on a Floor: irregular lumps `size` metres across in two
    variants, in a dark and a light colour. where: optional function (x, y) -> multiplier. Returns the objects."""
    F = core.src("floor")
    rs = np.random.default_rng(seed)
    mat = F.plain_material(f"MAT_{name}", colours[0], colours[1], rough, 150.0)

    def dens(x, y):
        d = density * (0.4 + 1.2 * F.fbm(x * 1.3, y * 1.3, 97, 3))
        return d * where(x, y) if where else d
    x, y, _ = _points(fl, dens, density * 1.7, rs)
    z = fl.height(x, y)
    before = core.names(col)
    for i in range(2):
        m = (np.arange(len(x)) % 2) == i
        if m.any():
            me = F.lump_mesh(f"{name}_Mesh_{i}", seed * 7 + i, mat, 0.5, 0.6, 2)
            scl = rs.uniform(size[0], size[1], m.sum()) * (1 + 2.0 * (rs.random(m.sum()) < 0.06))
            F.instancer(f"{name}_{i}", me, np.stack([x[m], y[m], z[m]], 1), rs.uniform(0, 6.28, m.sum()), scl, 0.06, rs, col)
    return core.new_objects(col, before)


def instances(col, name, mesh, points, angles=None, scales=None, tilt=0.02, seed=1):
    """Draws `mesh` (modelled at unit scale about its own origin, z up) at every point [(x, y, z), ...], turned by angles
    (radians about z) and scaled by scales. For anything repeated many times: bottles' shards, bones, nails, leaves.
    Returns [carrier, piece]."""
    F = core.src("floor")
    rs = np.random.default_rng(seed)
    pts = np.asarray(points, float).reshape(-1, 3)
    n = len(pts)
    ang = np.asarray(angles, float) if angles is not None else rs.uniform(0, 6.28, n)
    scl = np.asarray(scales, float) if scales is not None else np.ones(n)
    before = core.names(col)
    F.instancer(name, mesh, pts, ang, scl, tilt, rs, col)
    return core.new_objects(col, before)
