"""setkit.core: loads private copies of the hall2 / pub2 part files the library is built on, and small shared helpers.

The copies are separate module objects (named setkit_src_*), so changing a constant on one never touches the part
the hall or the pub assembler imports.
"""
import importlib.util
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

SETS = Path(__file__).resolve().parent.parent
_SRC = {}


def src(name, folder="hall2"):
    """A private copy of sets/<folder>/<name>.py, loaded once."""
    key = f"{folder}.{name}"
    if key not in _SRC:
        sp = importlib.util.spec_from_file_location(f"setkit_src_{folder}_{name}", SETS / folder / f"{name}.py")
        mod = importlib.util.module_from_spec(sp)
        held = sys.modules.get("spec", "absent")
        sys.modules["spec"] = None                    # a part file must not pick up some other room's spec.py
        try:
            sp.loader.exec_module(mod)
        finally:
            if held == "absent":
                sys.modules.pop("spec", None)
            else:
                sys.modules["spec"] = held
        sys.modules[sp.name] = mod
        _SRC[key] = mod
    return _SRC[key]


def unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def new_objects(col, before):
    """Objects in `col` (and its children) that were not in the set `before`."""
    return [o for o in col.all_objects if o.name not in before]


def names(col):
    return {o.name for o in col.all_objects}


def rename(objs, old_prefix, new_prefix):
    """Swap a source part's name prefix for the caller's, on objects and their meshes."""
    for o in objs:
        if o.name.startswith(old_prefix):
            o.name = new_prefix + o.name[len(old_prefix):]
        elif not o.name.startswith(new_prefix):
            o.name = new_prefix + o.name
        if o.data is not None and o.data.users == 1:
            o.data.name = o.name
    return objs


def place(objs, loc=(0, 0, 0), rot_z=0.0, matrix=None):
    """Move objects built about the origin to their place (applied on top of whatever transform they have)."""
    Mx = matrix if matrix is not None else Matrix.Translation(Vector(loc)) @ Matrix.Rotation(rot_z, 4, "Z")
    for o in objs:
        if o.parent is None:
            o.matrix_world = Mx @ o.matrix_world
    return objs


def frame_matrix(origin, x_axis, z_axis=(0, 0, 1)):
    """A 4x4 whose local +x is x_axis (made square to z_axis) and local +z is z_axis, at origin."""
    z = Vector(z_axis).normalized()
    x = Vector(x_axis)
    x = (x - z * x.dot(z)).normalized()
    y = z.cross(x)
    Mx = Matrix.Identity(4)
    for i in range(3):
        Mx[i][0], Mx[i][1], Mx[i][2], Mx[i][3] = x[i], y[i], z[i], origin[i]
    return Mx


def link(col, name, data):
    ob = bpy.data.objects.new(name, data)
    col.objects.link(ob)
    return ob


def inside(poly, x, y):
    """Vectorised point-in-polygon for an outline [(x, y), ...]."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    hit = np.zeros(np.broadcast(x, y).shape, bool)
    P = list(poly)
    for (x0, y0), (x1, y1) in zip(P, P[1:] + P[:1]):
        if y0 == y1:
            continue
        cross = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
        hit ^= cross
    return hit


def edge_dist(poly, x, y):
    """Distance from points to the nearest edge of an outline."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = np.full(np.broadcast(x, y).shape, 1e9)
    P = list(poly)
    for (ax, ay), (bx, by) in zip(P, P[1:] + P[:1]):
        abx, aby = bx - ax, by - ay
        t = np.clip(((x - ax) * abx + (y - ay) * aby) / max(abx * abx + aby * aby, 1e-12), 0, 1)
        d = np.minimum(d, np.hypot(x - (ax + t * abx), y - (ay + t * aby)))
    return d


def circle(cx, cy, r, n=48):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def tri_count(objs):
    dg = bpy.context.evaluated_depsgraph_get()
    n = 0
    for ob in objs:
        if ob.type == "MESH":
            me = ob.evaluated_get(dg).to_mesh()
            n += sum(len(p.vertices) - 2 for p in me.polygons)
            ob.evaluated_get(dg).to_mesh_clear()
    return n
