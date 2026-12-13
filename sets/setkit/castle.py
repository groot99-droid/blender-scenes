"""setkit.castle: outdoor castle masonry: curtain walls, round towers, battlements, slate roofs, buttresses, lit windows,
gate furniture.

Two levels of stone. detail="near" lays setkit.stone.wall stones (rounded, chipped: for about 35 m round a camera).
detail="far" lays one chamfered, individually set block per stone (about 30 triangles each): real joints, real broken
tops and a real silhouette at a hundredth of the cost. Walls are laid on SURFACES (u along, z up, d out of the face) that
face OUTWARD: face() for straight walls, drum() for round ones. All stone here is one material, MAT_sk_castle_stone.
"""
import math

import bpy
import numpy as np

from . import core, mats, metal, stone, timber
from .landscape import UP, _join, fbm, mesh, tubes, unit_rows, wet_finish, wet_node


# ------------------------------------------------------------------------------------------------ materials
def _mat(name, make):
    m = bpy.data.materials.get(name)
    if m is None:
        g = core.src("masonry")._G(name)
        make(g)
        m = g.m
    return m


def castle_stone():
    """Weathered grey limestone outdoors: streaked, mossed on ledges, wet with rain (landscape.set_wet)."""
    def make(g):
        big, med, fine = g.noise(0.22, 5.0, 0.6), g.noise(4.5, 7.0, 0.68), g.noise(45.0, 5.0, 0.7)
        mp = g.nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1.5, 1.5, 0.09)
        g.nt.links.new(g.pos, mp.inputs["Vector"])
        streak = g.noise(1.0, 6.0, 0.65, mp.outputs[0])
        tone = g.math("ADD", g.math("ADD", g.math("MULTIPLY", g.R, 0.5), g.math("MULTIPLY", med, 0.4)), 0.06)
        col = g.ramp(tone, [(0.2, (0.06, 0.056, 0.051)), (0.5, (0.135, 0.126, 0.112)), (0.85, (0.235, 0.215, 0.18))])
        col = g.mix(g.ramp(big, [(0.45, (0,) * 3), (0.7, (0.55,) * 3)]), col, (0.105, 0.085, 0.062))
        col = g.mix(g.ramp(streak, [(0.46, (0,) * 3), (0.66, (0.8,) * 3)]), col, g.mix(1.0, col, (0.28, 0.29, 0.28), "MULTIPLY"))
        col = g.mix(g.math("MULTIPLY", g.G, 0.8, True), col, (0.018, 0.017, 0.016))
        up = g.nt.nodes.new("ShaderNodeSeparateXYZ")
        g.nt.links.new(g.nt.nodes.new("ShaderNodeNewGeometry").outputs["Normal"], up.inputs[0])
        moss = g.math("MULTIPLY", g.math("ADD", g.B, g.ramp(up.outputs[2], [(0.35, (0,) * 3), (0.8, (0.9,) * 3)]), True), g.ramp(med, [(0.4, (0,) * 3), (0.56, (1,) * 3)]))
        col = g.mix(moss, col, g.ramp(fine, [(0.3, (0.018, 0.026, 0.008)), (0.7, (0.06, 0.068, 0.026))]))
        col = g.mix(g.A, col, g.mix(1.0, col, (0.45, 0.44, 0.42), "MULTIPLY"))
        wet_finish(g, col, 0.9, wet_node(g), None, 0.42, 0.4)
        g.bump(g.math("ADD", g.math("MULTIPLY", fine, 0.5), med), 0.9, 0.022)
    return _mat("MAT_sk_castle_stone", make)


def joint():
    """Deep dark joints and rubble wall-core behind the facing stones."""
    def make(g):
        n = g.noise(5.0, 7.0, 0.75)
        wet_finish(g, g.ramp(n, [(0.3, (0.016, 0.015, 0.013)), (0.7, (0.06, 0.055, 0.047))]), 0.95, wet_node(g))
        g.bump(n, 1.0, 0.12)
    return _mat("MAT_sk_castle_joint", make)


def slate():
    """Blue-black roof slates, each its own tone (attribute h2m red), lichened."""
    def make(g):
        med, fine = g.noise(2.2, 6.0, 0.7), g.noise(30.0, 5.0, 0.7)
        col = g.ramp(g.math("ADD", g.math("MULTIPLY", g.R, 0.75), g.math("MULTIPLY", fine, 0.25)), [(0.1, (0.022, 0.024, 0.03)), (0.6, (0.05, 0.054, 0.064)), (0.95, (0.1, 0.1, 0.105))])
        col = g.mix(g.ramp(med, [(0.55, (0,) * 3), (0.68, (0.75,) * 3)]), col, (0.075, 0.08, 0.05))
        wet_finish(g, col, 0.7, wet_node(g), None, 0.44, 0.3)
        g.bump(fine, 0.5, 0.008)
    return _mat("MAT_sk_castle_slate", make)


def glow(name, colour=(1.0, 0.5, 0.17), power=6.0):
    """A lit room seen through a window: uneven, with dark patches. Its value node POWER sets the brightness."""
    def make(g):
        n = g.ramp(g.noise(1.1, 4.0, 0.6), [(0.34, (0.06,) * 3), (0.5, (0.45,) * 3), (0.68, (1.0,) * 3)])
        v = g.nt.nodes.new("ShaderNodeValue")
        v.name, v.outputs[0].default_value = "POWER", power
        g.bsdf.inputs["Base Color"].default_value = (0.02, 0.02, 0.02, 1)
        g.bsdf.inputs["Emission Color"].default_value = (*colour, 1)
        g.put(g.bsdf.inputs["Emission Strength"], g.math("MULTIPLY", n, v.outputs[0]))
    return _mat(name, make)


def dress(objs):
    """Swap the indoor stone and mortar of setkit.stone objects for the outdoor castle ones. Returns them."""
    for o in objs:
        me = o.data
        for i, m in enumerate(me.materials):
            if m and m.name.startswith("MAT_h2_masonry_stone"):
                me.materials[i] = castle_stone()
            elif m and m.name.startswith("MAT_h2_masonry_mortar"):
                me.materials[i] = joint()
    return objs


def weather(base=0.0, seed=0):
    """Stain function for outdoor stone: damp and moss near the ground `base`, soot only in patches."""
    def f(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        n = fbm(x * 0.5 + seed, y * 0.5, z * 0.5, 3)
        return np.clip((n - 0.62) * 2.0, 0, 0.5), np.clip((1 - (z - base) / 2.6) * (0.2 + n), 0, 1) * 0.8
    return f


# ------------------------------------------------------------------------------------------------ surfaces
class _Drum(stone._Surface):
    curved_u = True

    def __init__(self, centre, r0, r1, height, lean):
        self.C = np.array((*centre[:2], 0.0), float)
        self.z0 = float(centre[2]) if len(centre) > 2 else 0.0
        self.r0, self.r1, self.h, self.lean = float(r0), float(r1), float(height), lean
        self.length = 2 * math.pi * r0
        self._set_flip(1.0, self.z0 + 1.0)

    def u_at(self, deg):
        return (math.radians(deg) % (2 * math.pi)) * self.r0

    def radius(self, z):
        return self.r0 + (self.r1 - self.r0) * (np.asarray(z, float) - self.z0) / self.h

    def axis(self, z):
        return self.C[0] + self.lean[0] * (z - self.z0), self.C[1] + self.lean[1] * (z - self.z0)

    def to3(self, u, z, d):
        u, z, d = np.broadcast_arrays(np.asarray(u, float), np.asarray(z, float), np.asarray(d, float))
        a, r = u / self.r0, self.radius(z) + d
        cx, cy = self.axis(z)
        return np.stack([cx + r * np.cos(a), cy + r * np.sin(a), z], -1)


def drum(centre, radius, height=10.0, top_radius=None, lean=(0.0, 0.0)):
    """The OUTSIDE of a round tower standing at centre (x, y, z): battered (top_radius) and leaning (metres per metre up).
    z on it is world height. .u_at(degrees), .length, .axis(z) (its centre at a height), .radius(z)."""
    return _Drum(centre, radius, radius if top_radius is None else top_radius, height, lean)


def face(a, b, batter=0.0, out=0.0):
    """The outer face of a straight wall from plan point a to b, facing RIGHT of the way you walk (outward when the castle is
    walked anticlockwise). u runs 0..length from a; z is world height. batter: metres it leans back per metre up."""
    a, b = np.array(a[:2], float), np.array(b[:2], float)
    t = core.unit(b - a)
    s = stone.plane((a[0], a[1], 0.0), (t[0], t[1], 0.0), (t[1], -t[0], 0.0))
    s.length = float(np.linalg.norm(b - a))
    if batter or out:
        flat = s.to3
        s.to3 = lambda u, z, d: flat(u, z, np.asarray(d, float) + out - batter * np.asarray(z, float))
    return s


# ------------------------------------------------------------------------------------------------ block laying
_T = None


def _template():
    """A unit chamfered box: 24 vertices (corner signs, and the axis whose face each lies on), its faces and their normals."""
    global _T
    if _T is None:
        corners = [[1 if c >> k & 1 else -1 for k in range(3)] for c in range(8)]
        S = np.array([s for s in corners for _ in range(3)])
        A = np.array([k for _ in corners for k in range(3)])

        def idx(s, k):
            return sum(1 << i for i in range(3) if s[i] > 0) * 3 + k
        quads, tris, qn, tn = [], [], [], []
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            for sg in (-1, 1):                                               # the six faces
                ring = []
                for si, sj in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    s = [0, 0, 0]
                    s[k], s[i], s[j] = sg, si, sj
                    ring.append(idx(s, k))
                quads.append(ring if sg > 0 else ring[::-1])
                n = [0, 0, 0]
                n[k] = sg
                qn.append(n)
            for si in (-1, 1):                                               # the four chamfers along this axis
                for sj in (-1, 1):
                    s0, s1 = [0, 0, 0], [0, 0, 0]
                    s0[k], s1[k] = -1, 1
                    s0[i] = s1[i] = si
                    s0[j] = s1[j] = sj
                    ring = [idx(s0, i), idx(s0, j), idx(s1, j), idx(s1, i)]
                    quads.append(ring if si * sj > 0 else ring[::-1])
                    n = [0, 0, 0]
                    n[i], n[j] = si, sj
                    qn.append(n)
        for s in corners:
            r = [idx(s, 0), idx(s, 1), idx(s, 2)]
            tris.append(r if s[0] * s[1] * s[2] > 0 else r[::-1])
            tn.append(s)
        _T = S, A, np.array(quads), np.array(tris), np.array(qn), np.array(tn)
    return _T


def prisms(col, name, surf, quads, d0, d1, bevel=0.03, seed=1, stain=None, back=True, jitter=0.012, mat=None, tone=(0.5, 0.17)):
    """One bevelled block per quad of surface coordinates [(u, z) x4], from depth d0 out to d1 (numbers or one per block):
    voussoirs, merlons, corbels, copings, anything made of dressed stones. back=False leaves out the hidden inner face.
    jitter: how unevenly they are set. Returns [object]."""
    Q = np.array(quads, float).reshape(-1, 4, 2)
    n = len(Q)
    if not n:
        return []
    e0, e1 = Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 1]
    back_to_front = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0] < 0
    Q[back_to_front] = Q[back_to_front][:, ::-1]
    rs = np.random.default_rng(seed)
    S, A, FQ, FT, QN, TN = _template()
    d0, d1 = np.broadcast_to(np.asarray(d0, float), (n,)), np.broadcast_to(np.asarray(d1, float), (n,))
    lu = 0.5 * (np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1) + np.linalg.norm(Q[:, 2] - Q[:, 3], axis=1))
    lz = 0.5 * (np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1) + np.linalg.norm(Q[:, 2] - Q[:, 1], axis=1))
    sc = np.maximum(np.stack([lu, lz, np.abs(d1 - d0)], 1), 1e-3)
    b = np.minimum(bevel * rs.uniform(0.6, 1.5, n), 0.25 * sc.min(1))[:, None] * rs.uniform(0.6, 1.5, (n, 24))
    p = np.zeros((n, 24, 3))
    for k in range(3):
        ins = np.where(A == k, 0.0, 1.0)[None] * b / sc[:, k:k + 1]
        p[:, :, k] = np.where(S[None, :, k] > 0, 1 - ins, ins)
    s, t, w = p[..., 0], p[..., 1], p[..., 2]
    J = rs.normal(0, jitter, (n, 4)) * 0.6 + rs.normal(0, jitter, (n, 1))      # each corner stands a little in or out
    W4 = np.stack([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t], -1)
    uv = np.einsum("nvk,nkc->nvc", W4, Q)
    d = d0[:, None] + w * (d1 - d0)[:, None] + w * np.einsum("nvk,nk->nv", W4, J)
    V = surf.to3(uv[..., 0], uv[..., 1], d).reshape(-1, 3)
    fq, ft = (FQ, FT) if back else (FQ[QN[:, 2] >= 0], FT[TN[:, 2] > 0])
    if surf.flip:
        fq, ft = fq[:, ::-1], ft[:, ::-1]
    o = np.arange(n)[:, None, None] * 24
    so, da = (stain or weather())(V)
    tn = np.clip(rs.normal(*tone, n), 0, 1)
    At = np.stack([np.repeat(tn, 24), so, da, np.tile(np.where(S[:, 2] < 0, 0.8, 0.0), n)], 1)
    return [mesh(col, name, V, [(fq[None] + o).reshape(-1, 4), (ft[None] + o).reshape(-1, 3)], mat or castle_stone(), False, ("h2m", At))]


def box_quads(u0, u1, z0, z1):
    """Surface rectangles as quads for prisms() (arrays welcome)."""
    u0, u1, z0, z1 = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (u0, u1, z0, z1)))
    return np.stack([np.stack([u0, z0], -1), np.stack([u1, z0], -1), np.stack([u1, z1], -1), np.stack([u0, z1], -1)], -2)


def lathe(col, name, base, profile, mat, sides=16, axis=(0, 0, 1), smooth=True):
    """A turned shape from [(radius, height), ..] along axis."""
    ax = core.unit(axis)
    e1 = core.unit(np.cross(ax, (1.0, 0, 0) if abs(ax[0]) < 0.8 else (0, 1.0, 0)))
    e2 = np.cross(ax, e1)
    q = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = e1[None] * np.cos(q)[:, None] + e2[None] * np.sin(q)[:, None]
    V = np.concatenate([np.asarray(base, float) + ring * r + ax * h for r, h in profile])
    i = np.arange(len(profile) - 1)[:, None] * sides + np.arange(sides)[None, :]
    j = np.arange(len(profile) - 1)[:, None] * sides + np.roll(np.arange(sides), -1)[None, :]
    return mesh(col, name, V, np.stack([i, j, j + sides, i + sides], -1).reshape(-1, 4), mat, smooth)


def _half_at(o, z):
    """Half width of an arched opening at height z (0 outside it)."""
    z = np.asarray(z, float)
    a = np.linspace(0, o.hw, 40)
    up = np.interp(-z, -o.top(o.c + a), a, left=0.0)
    return np.where((z < o.sill) | (z > o.apex), 0.0, np.where(z <= o.spring, o.hw, up))


def ragged(height, amount=2.0, scale=0.35, seed=1, notch=(), steps=0.4):
    """A broken wall-top function of u for wall(top=..): height less up to `amount`; notch: [(u, half width, depth), ..]."""
    def f(u):
        u = np.asarray(u, float)
        z = height - amount * np.clip(1.7 * fbm(u * scale + seed * 9.1, seed, 0, 3) - 0.45, 0, 1)
        for c, w, d in notch:
            z = z - d * np.clip(1.25 - np.abs(u - c) / w, 0, 1) ** 0.7
        return np.round(z / steps) * steps
    return f


def gable(length, eaves, ridge, parapet=0.35):
    """Wall-top function for the gable end of a pitched roof: wall(.., z1=ridge + parapet, top=gable(wall length, ..))."""
    def f(u):
        return eaves + parapet + (ridge - eaves) * (1 - np.abs(np.asarray(u, float) - length / 2) / (length / 2))

    def inset(z):
        return np.clip((np.asarray(z, float) - eaves - parapet) / (ridge - eaves), 0, 1) * length / 2
    f.limits = (inset, lambda z: length - inset(z))                           # lets near stones follow the slopes
    return f


def wall(col, name, surf, u0, u1, z0, z1, openings=(), detail="far", top=None, course=0.42, length=0.85, thick=0.9, seed=1, stain=None, dressings=True, reveal=0.45, quoins=(False, False)):
    """A coursed stone face on an outward surface. detail "near" or "far" (see the module note). top: function of u for a
    broken or gabled top (see ragged, gable; a ragged wall is always "far"). openings: stone.opening(.., ring=0.24) holes, framed
    with jamb stones and voussoirs `reveal` deep. thick: depth of rubble core shown at a broken top. quoins: dressed corner
    stones at the u0 / u1 end. Returns the objects."""
    stain = stain or weather(z0, seed)
    topf = top or (lambda u: np.full(np.shape(u), float(z1)))
    out = []
    rs = np.random.default_rng(seed)
    lim = getattr(top, "limits", None)
    if detail == "near" and (top is None or lim):
        out += dress(stone.wall(col, name, surf, u0, u1, z0, z1, openings, seed=seed, stain=stain, course=course * 0.9, core_thick=min(thick, reveal + 0.2), rings=not dressings,
                                **(dict(left=lim[0], right=lim[1], top=lambda u: float(topf(u))) if lim else {})))
    else:
        n = max(1, int(round((z1 - z0) / course)))
        h = rs.uniform(0.75, 1.3, n)
        zs = z0 + np.concatenate([[0], np.cumsum(h)]) * (z1 - z0) / h.sum()
        Q = []
        for za, zb in zip(zs[:-1], zs[1:]):
            cut = u0 + np.cumsum(rs.triangular(0.5, 0.85, 1.5, int((u1 - u0) / (length * 0.5)) + 4)) * length - rs.uniform(0, length)
            cut = np.concatenate([[u0], cut[(cut > u0 + 0.25) & (cut < u1 - 0.25)], [u1]])
            a, b = cut[:-1], cut[1:]
            for o in openings:
                w = float(_half_at(o, 0.5 * (za + zb)))
                if w <= 0:
                    continue
                lo, hi = o.c - w, o.c + w                                    # a stone that crosses the hole keeps what is left of it on each side
                ka, kb = a < lo, b > hi
                a, b = np.concatenate([a[ka], np.maximum(a[kb], hi)]), np.concatenate([np.minimum(b[ka], lo), b[kb]])
            ok = b - a > 0.06
            a, b = a[ok], b[ok]
            ok = (zb <= topf(0.5 * (a + b)) + 0.6 * (zb - za)) & (rs.random(len(a)) > 0.006)
            Q.append(box_quads(a[ok] + 0.006, b[ok] - 0.006, za + 0.005, zb - 0.005))
        Q = np.concatenate(Q)
        out += prisms(col, name, surf, Q, -0.16, rs.normal(0.0, 0.012, len(Q)) - 0.05 * (rs.random(len(Q)) < 0.05), 0.017, seed, stain, False, 0.009, tone=(0.5, 0.21))
        out += _core(col, name + "_Core", surf, u0, u1, z0, z1, topf, openings, thick if top is not None else 0.0, seed)
    if dressings:
        for k, o in enumerate(openings):
            out += dressing(col, f"{name}_Dress{k}", surf, o, reveal, seed + k, stain)
    for k, (on, u, s) in enumerate(((quoins[0], u0, 1), (quoins[1], u1, -1))):
        if on:
            m = int((z1 - z0) / 0.45)
            z = z0 + np.arange(m) * (z1 - z0) / m
            w = np.where(np.arange(m) % 2, 0.85, 0.5) * rs.uniform(0.85, 1.15, m)
            ok = z + 0.4 < topf(np.full(m, u))
            a, b = (np.full(m, u - 0.03), u + w) if s > 0 else (u - w, np.full(m, u + 0.03))
            out += prisms(col, f"{name}_Quoin{k}", surf, box_quads(a, b, z + 0.005, z + (z1 - z0) / m - 0.005)[ok], -0.3, 0.035, 0.025, seed + 9, stain)
    return out


def _core(col, name, surf, u0, u1, z0, z1, topf, openings, thick, seed):
    """The dark backing behind far stones, and the rubble heart along a broken top."""
    du = 0.22 if openings else 0.5
    us, zs = np.linspace(u0, u1, max(2, int((u1 - u0) / du) + 1)), np.linspace(z0, z1, max(2, int((z1 - z0) / du) + 1))
    U, Zz = np.meshgrid(us, zs, indexing="ij")
    V = surf.to3(U, np.minimum(Zz, np.maximum(topf(us)[:, None], z0)), np.full(U.shape, -0.09))
    m = len(zs)
    i = np.arange(len(us) - 1)[:, None] * m + np.arange(m - 1)[None, :]
    F = np.stack([i, i + m, i + m + 1, i + 1], -1)
    uc, zc = 0.5 * (us[1:] + us[:-1])[:, None], 0.5 * (zs[1:] + zs[:-1])[None, :]
    keep = np.broadcast_to(zs[None, :-1] < topf(us)[:-1, None] + 0.01, F.shape[:2]).copy()
    for o in openings:
        keep &= ~(np.abs(uc - o.c) < _half_at(o, zc) + 0.02)
    parts = [(V.reshape(-1, 3), F[keep])]
    if thick:
        k = max(3, int(thick / 0.22))
        uf = np.linspace(u0, u1, max(2, int((u1 - u0) / 0.22) + 1))
        D = -0.09 - (thick - 0.09) * np.linspace(0, 1, k + 1)
        Ug, Dg = np.meshgrid(uf, D, indexing="ij")
        zt = topf(uf)[:, None] + 0.5 * (fbm(Ug * 2.4, Dg * 2.4, seed, 3) - 0.55)
        G = np.concatenate([surf.to3(Ug, zt, Dg), surf.to3(uf[:, None], np.full((len(uf), 1), z0), np.full((len(uf), 1), -thick))], 1)
        j = np.arange(len(uf) - 1)[:, None] * (k + 2) + np.arange(k + 1)[None, :]
        parts.append((G.reshape(-1, 3), np.stack([j, j + k + 2, j + k + 3, j + 1], -1).reshape(-1, 4)))
    V, F = _join(parts)
    F = np.concatenate(F)
    return [mesh(col, name, V, F[:, ::-1] if surf.flip else F, joint(), False)] if len(F) else []


def dressing(col, name, surf, o, reveal=0.45, seed=1, stain=None, width=0.24, proud=0.03, sill=True):
    """The dressed stones round one opening: long-and-short jambs, voussoirs, a sill, all `reveal` deep."""
    Q = []
    w = min(width, max(0.12, 0.6 * o.hw + 0.08))
    n = max(1, int(round((o.spring - o.sill) / 0.4)))
    z = np.linspace(o.sill, o.spring, n + 1)
    for s in (-1, 1):
        ww = w * np.where((np.arange(n) + (s > 0)) % 2, 1.0, 1.45)
        Q.append(box_quads(o.c + s * o.hw, o.c + s * (o.hw + ww), z[:-1] + 0.005, z[1:] - 0.005))
    m = max(2, int(round((o.R + w / 2) * o.a_ap / 0.3)))
    a = np.linspace(0, o.a_ap, m + 1)
    for s in (-1, 1):
        for a0, a1 in zip(a[:-1] + 0.004, a[1:] - 0.004):
            Q.append(np.array([[(o.c + s * max(o.cx + r * math.cos(q), 0.004), o.spring + r * math.sin(q)) for r, q in ((o.R, a0), (o.R + w, a0), (o.R + w, a1), (o.R, a1))]]))
    out = prisms(col, name, surf, np.concatenate(Q), -reveal, proud, 0.018, seed, stain, True, 0.006, tone=(0.62, 0.12))
    if sill and o.hw > 0.2:
        out += prisms(col, name + "_Sill", surf, box_quads(o.c - o.hw - w, o.c + o.hw + w, o.sill - 0.2, o.sill - 0.01), -reveal, 0.1, 0.025, seed, stain, tone=(0.62, 0.1))
    return out


def battlements(col, name, surf, u0, u1, z, merlon=1.15, gap=0.75, parapet=0.95, height=0.95, thick=0.42, out=0.3, broken=0.15, closed=False, loops=True, seed=1, stain=None):
    """Corbel table, parapet, merlons and copings along the top of a wall face at height z. out: how far it oversails.
    broken: share of merlons lost or half lost. closed=True for a full ring (a drum). Wall-walk level = z + 0.1."""
    rs = np.random.default_rng(seed)
    L = u1 - u0
    Q, D0, D1 = [], [], []

    def put(a, b, za, zb, d0, d1):
        q = box_quads(a, b, za, zb)
        Q.append(q)
        D0.append(np.full(len(q), d0))
        D1.append(np.full(len(q), d1))

    def course(a, b, za, zb, d0, d1, ln):
        k = max(1, int(round((b - a) / ln)))
        e = np.linspace(a, b, k + 1)
        e[1:-1] += rs.uniform(-0.12, 0.12, k - 1) * ln
        put(e[:-1] + 0.005, e[1:] - 0.005, za + 0.004, zb - 0.004, d0, d1)
    nc = max(2, int(L / 0.62))
    c = (u0 + (np.arange(nc) + 0.5) * L / nc)[rs.random(nc) > 0.04]
    put(c - 0.13, c + 0.13, z - 0.62, z - 0.34, -0.2, out * 0.55)
    put(c - 0.13, c + 0.13, z - 0.33, z - 0.02, -0.2, out * 0.98)
    course(u0, u1, z, z + 0.2, -thick + out - 0.15, out + 0.07, 0.95)          # string and walk slabs
    k = max(1, int(round(parapet / 0.36)))
    for j in range(k):
        course(u0, u1, z + 0.2 + j * parapet / k, z + 0.2 + (j + 1) * parapet / k, out - thick, out, 0.8)
    n = max(1, int(round((L + (0 if closed else gap)) / (merlon + gap))))
    pitch = (L + (0 if closed else gap)) / n
    w, zb = pitch - gap, z + 0.2 + parapet
    for j in range(n):
        a = u0 + j * pitch
        lv = 3 if rs.random() > broken else int(rs.integers(0, 3))
        for q in range(lv):
            za, zc = zb + q * height / 3, zb + (q + 1) * height / 3
            m = a + w * rs.uniform(0.35, 0.65)
            g = 0.005
            if loops and lv == 3 and q == 1 and w > 0.8 and j % 2:           # an arrow slit through every other merlon
                m, g = a + w / 2, 0.05
            put([a, m + g], [m - g, a + w], za + 0.004, zc - 0.004, out - thick, out)
        if lv == 3:
            put(a - 0.05, a + w + 0.05, zb + height + 0.004, zb + height + 0.15, out - thick - 0.06, out + 0.07)
    return prisms(col, name, surf, np.concatenate(Q), np.concatenate(D0), np.concatenate(D1), 0.026, seed, stain or weather(z - 9), True, 0.01)


# ------------------------------------------------------------------------------------------------ windows
def lit_window(col, name, surf, o, depth=0.34, power=6.0, colour=(1.0, 0.5, 0.17), lights=2, key=None, seed=1, tracery=True, lit=True):
    """Fills an opening seen from outside: stone mullions and tracery, saddle bars, diamond leads, and the lit room behind
    (dark glass if lit=False). Pass the same stone.opening(..) the wall was given. key: name of a shared glow material."""
    us = np.linspace(-o.hw, o.hw, 15)
    tops = o.top(o.c + us * 0.999)
    out = []
    g = 0.06
    V = np.concatenate([surf.to3(o.c + us * (1 + g), np.full(15, o.sill - g), np.full(15, -depth - 0.1)), surf.to3(o.c + us * (1 + g), tops + g, np.full(15, -depth - 0.1))])
    i = np.arange(14)
    pane = glow(key or "MAT_sk_castle_glow_warm", colour, power) if lit else mats.plain("MAT_sk_castle_pane_dark", (0.01, 0.012, 0.016), 0.12)
    out.append(mesh(col, name + "_Glow", V, np.stack([i, i + 1, i + 16, i + 15], 1), pane, False))

    def lines(L, d, r, sides, mat, nm, attr=False):
        R = np.array(L)
        V, F = tubes(surf.to3(o.c + R[:, :, 0], R[:, :, 1], np.full(R.shape[:2], d)), np.full(R.shape[:2], r), sides)
        out.append(mesh(col, nm, V, F, mat, attr, ("h2m", np.tile((0.6, 0, 0.1, 0), (len(V), 1))) if attr else None))
    h = o.apex - o.sill
    p = 0.17 if h > 1.5 else 0.12
    runs = []
    for k in range(-int(2 * o.hw * 1.45 / p) - 2, int((h + 3 * o.hw) / p) + 2):      # diamond leads, clipped to the opening
        for sg in (-1, 1):
            t = np.linspace(-o.hw, o.hw, 25)
            z = o.sill + k * p + (t + o.hw) * 1.45 * sg
            ok = np.flatnonzero((z > o.sill) & (z < np.interp(t, us, tops)))
            if len(ok) > 1:
                runs.append(((t[ok[0]], z[ok[0]]), (t[ok[-1]], z[ok[-1]])))
    if runs:
        lines(runs, -depth, 0.007, 4, mats.wrought_iron(), name + "_Leads")
    bars = [((-o.hw, z), (o.hw, z)) for z in np.arange(o.sill + 0.5, o.spring + 0.2, 0.62)]
    if bars:
        lines(bars, -depth + 0.03, 0.014, 6, mats.wrought_iron(), name + "_Bars")
    if tracery and o.hw > 0.4:
        R, q = [], np.linspace(0, 1, 9)
        w = 2 * o.hw / lights
        head = o.spring - 0.12 * h * (o.hw > 0.6)
        for k in range(1, lights):
            R.append(np.stack([np.full(9, -o.hw + k * w), o.sill + q * (head + 0.1 - o.sill)], 1))
        for k in range(lights):                                              # a pointed head on each light
            c0 = -o.hw + (k + 0.5) * w
            for sg in (-1, 1):
                R.append(np.stack([c0 + sg * w / 2 * (1 - q ** 2.0), head + w * 0.95 * np.sin(q * math.pi / 2)], 1))
        r = min(0.42 * o.hw, 0.36 * (o.apex - head))
        zc = head + w * 0.95 + r * 0.72
        for k in range(4):                                                   # a quatrefoil eye
            a0 = k * math.pi / 2 + math.pi / 4
            a = a0 + np.linspace(-2.1, 2.1, 9)
            R.append(np.stack([0.5 * r * math.cos(a0) + 0.52 * r * np.cos(a), zc + 0.5 * r * math.sin(a0) + 0.52 * r * np.sin(a)], 1))
        R = np.array(R)
        R[:, :, 1] = np.minimum(R[:, :, 1], np.interp(R[:, :, 0], us, tops))
        lines(R, -depth + 0.07, 0.055 if o.hw > 0.6 else 0.04, 8, castle_stone(), name + "_Tracery", True)
    return out


def loop(c, z, height=1.3, width=0.12):
    """An arrow loop as an opening for wall(): a tall slit whose foot is at height z."""
    return stone.opening(c, width / 2, z, z + height, z + height + width / 2 + 0.03, 0.05)


# ------------------------------------------------------------------------------------------------ roofs
def _slates(col, name, P, N, missing, seed, thick=0.026):
    """Slates from corner arrays P (n, 4, 3) (bottom left, bottom right, top right, top left) lying on normals N."""
    rs = np.random.default_rng(seed)
    keep = rs.random(len(P)) > missing
    P, N = P[keep].copy(), N[keep]
    n = len(P)
    dn = unit_rows(P[:, 0] + P[:, 1] - P[:, 2] - P[:, 3])
    slip = (rs.random(n) < 0.02) * rs.uniform(0.04, 0.2, n)
    lift = thick * 1.6 + np.abs(rs.normal(0, 0.006, n)) + 0.05 * (rs.random(n) < 0.015)
    P += (dn * slip[:, None])[:, None] + rs.normal(0, 0.009, (n, 1, 3))
    P[:, :2] += (dn * rs.normal(0, 0.012, n)[:, None] + N * lift[:, None])[:, None] + N[:, None] * rs.normal(0, 0.009, (n, 2, 1))
    V = np.concatenate([P + N[:, None] * thick, P[:, :2]], 1).reshape(-1, 3)      # four top corners, and the lower edge's underside
    o = np.arange(n)[:, None, None] * 6
    A = np.zeros((len(V), 4))
    A[:, 0] = np.repeat(np.clip(rs.normal(0.45, 0.2, n), 0, 1), 6)
    return mesh(col, name, V, [(np.array([(0, 1, 2, 3), (4, 5, 1, 0)])[None] + o).reshape(-1, 4), (np.array([(4, 0, 3), (5, 2, 1)])[None] + o).reshape(-1, 3)], slate(), False, ("h2m", A))


def cone_roof(col, name, centre, radius, height, lean=(0.0, 0.0), flare=0.16, gauge=0.24, width=0.3, missing=0.012, finial=1.4, seed=1):
    """A tall conical roof of separate slates with a bell-cast foot, its tip carried `lean` metres aside, with an iron finial.
    centre: (x, y, z) of the eaves. Returns the objects."""
    C, Lm = np.array(centre, float), np.array((lean[0], lean[1], 0.0))

    def at(t, a, k=1.0):                                                      # t 0 eaves .. 1 tip
        r = radius * (1 - t) * (1 - flare * np.sin(np.clip(t * 1.6, 0, 1) * math.pi) * 0.9) + flare * radius * 0.35 * np.exp(-t * 14)
        return C + Lm * (t ** 1.4)[..., None] + np.stack([k * r * np.cos(a), k * r * np.sin(a), height * t], -1)
    rows = int(math.hypot(radius, height) / gauge)
    t = np.linspace(0, 0.975, rows + 1)
    P, N = [], []
    for i in range(rows):
        k = max(6, int(2 * math.pi * radius * (1 - t[i]) / width))
        a, e = (np.arange(k) + 0.5 * (i % 2)) * 2 * math.pi / k, 2 * math.pi / k * 0.48
        ta, tb = np.full(k, t[i]), np.full(k, min(0.985, t[i] + 1.7 / rows))
        p = np.stack([at(ta, a - e), at(ta, a + e), at(tb, a + e), at(tb, a - e)], 1)
        P.append(p)
        N.append(unit_rows(np.cross(p[:, 1] - p[:, 0], p[:, 3] - p[:, 0])))
    out = [_slates(col, name, np.concatenate(P), np.concatenate(N), missing, seed)]
    T, Ag = np.meshgrid(np.linspace(0, 1, 14), np.linspace(0, 2 * np.pi, 40, endpoint=False), indexing="ij")
    V = at(T.ravel(), Ag.ravel(), 0.97) - np.array((0, 0, 0.03))
    i = np.arange(13)[:, None] * 40 + np.arange(40)[None, :]
    j = np.arange(13)[:, None] * 40 + np.roll(np.arange(40), -1)[None, :]
    out.append(mesh(col, name + "_Boards", V, [np.stack([i, j, j + 40, i + 40], -1).reshape(-1, 4), np.arange(40)[None, ::-1]], mats.plank_oak(), False))
    if finial:
        f = finial
        out.append(lathe(col, name + "_Finial", C + Lm * 0.97 + UP * height * 0.97, [(0.04 * radius + 0.05, -0.1), (0.07, 0.03 * height), (0.05, 0.03 * height + 0.1), (0.13, 0.03 * height + 0.18),
                         (0.13, 0.03 * height + 0.26), (0.035, 0.03 * height + 0.34), (0.022, f * 0.8), (0.07, f * 0.84), (0.07, f * 0.9), (0.02, f * 0.95), (0.003, f * 1.25)],
                         mats.wrought_iron(), 12, Lm * 1.4 + UP * height))
    return out


def pitched_roof(col, name, a, b, half, eaves, ridge, over=0.35, sag=0.25, gauge=0.26, width=0.34, missing=0.012, holes=(), seed=1):
    """Two slated slopes over a rectangular building whose centre line runs from plan point a to b, half width `half`, from
    height `eaves` to `ridge`, with a sagging ridge, ridge stones and oak boarding below. holes: [(side +1 right / -1 left,
    along 0..1, up 0..1, radius)] where slates and boards have fallen in. End walls: wall(.., top=gable(..)). Returns the objects."""
    a, b = np.array(a[:2], float), np.array(b[:2], float)
    L = float(np.linalg.norm(b - a))
    t = (b - a) / L
    n2 = np.array((t[1], -t[0]))
    H = ridge - eaves
    sl = math.hypot(half, H)
    o_ = over / sl

    def at(s, v, side):                                                       # s along (m), v 0 eaves .. 1 ridge
        dip = sag * (np.sin(np.clip(s / L, 0, 1) * math.pi) * (0.35 + 0.65 * v) + 0.35 * (fbm(s * 0.35, v * 1.5, seed + side, 2) - 0.5))
        return np.concatenate([a + t * s[..., None] + n2 * (side * half * (1 - v))[..., None], (eaves + H * v - dip)[..., None]], -1)

    def holed(s, v, side):
        h = np.zeros(np.shape(s), bool)
        for sd, u, w, r in holes:
            if sd == side:
                h |= np.hypot(s - u * L, (v - w) * sl) < r * (0.7 + 0.7 * fbm(s * 1.3, v * sl * 1.3, 3, 2))
        return h
    P, N, parts = [], [], []
    rows, k = int((sl + over) / gauge), int((L + 2 * over) / width)
    v = np.linspace(-o_, 0.99, rows + 1)
    e = (L + 2 * over) / k * 0.485
    for side in (1, -1):
        for i in range(rows):
            s = -over + (np.arange(k) + 0.5 + 0.5 * (i % 2)) * (L + 2 * over) / k
            va, vb = np.full(k, v[i]), np.full(k, min(1.0, v[i] + 1.7 * (v[1] - v[0])))
            p = np.stack([at(s - e, va, side), at(s + e, va, side), at(s + e, vb, side), at(s - e, vb, side)], 1)
            p = (p if side > 0 else p[:, [1, 0, 3, 2]])[~holed(s, v[i], side)]
            P.append(p)
            N.append(unit_rows(np.cross(p[:, 1] - p[:, 0], p[:, 3] - p[:, 0])))
        S, Vv = np.meshgrid(np.linspace(-over * 0.8, L + over * 0.8, int(L / 0.22) + 2), np.linspace(-o_ * 0.8, 1.0, int(sl / 0.22) + 2), indexing="ij")
        m = S.shape[1]
        i = np.arange(S.shape[0] - 1)[:, None] * m + np.arange(m - 1)[None, :]
        F = np.stack([i, i + m, i + m + 1, i + 1], -1)[~holed(S, Vv + 0.02, side)[:-1, :-1]]
        parts.append(((at(S, Vv, side) - np.array((0, 0, 0.05))).reshape(-1, 3), F))
    out = [_slates(col, name, np.concatenate(P), np.concatenate(N), missing, seed)]
    V, F = _join(parts)
    out.append(mesh(col, name + "_Boards", V, np.concatenate(F), mats.plank_oak(), False))
    k = int((L + 2 * over) / 0.55)                                            # ridge stones
    r = at(np.linspace(-over, L + over, k + 1), np.ones(k + 1), 1)
    V, F = [], []
    for i in range(k):
        g = (r[i + 1] - r[i]) * 0.02
        p, q, up = r[i] + g, r[i + 1] - g, np.array((0, 0, 0.09))
        for sd in (1, -1):
            dn, o = np.array((*(n2 * sd * 0.2), -0.2 * H / half)), len(V)
            V += [p + up, q + up, q + up * 0.7 + dn, p + up * 0.7 + dn, p + dn, q + dn]
            F += [(o, o + 1, o + 2, o + 3), (o + 3, o + 2, o + 5, o + 4)]
    out.append(mesh(col, name + "_Ridge", np.array(V), np.array(F), castle_stone(), False, ("h2m", np.tile((0.3, 0, 0.3, 0), (len(V), 1)))))
    return out


def _corners(c, size, yaw):
    w, d = size
    return [np.array((c[0] + x * math.cos(yaw) - y * math.sin(yaw), c[1] + x * math.sin(yaw) + y * math.cos(yaw))) for x, y in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2))]


def block_pier(col, name, centre, size, z0, z1, yaw=0.0, seed=1, detail="far", cap=None):
    """A rectangular pier, stack or turret stump of coursed stone: size (along, across). cap: height of a pyramid coping."""
    P, (w, d), out = _corners(centre, size, yaw), size, []
    if detail == "near":                                                      # solid rounded blocks: no seam at the corners
        out += dress(stone.ashlar(col, name, (-w / 2, w / 2, -d / 2, d / 2, z0, z1), (centre[0], centre[1], 0.0), (math.cos(yaw), math.sin(yaw), 0.0), 0.36, 0.6, seed, weather(z0, seed)))
    for i in range(4 if detail != "near" else 0):
        f = face(P[i], P[(i + 1) % 4])
        out += wall(col, f"{name}_{i}", f, 0, f.length, z0, z1, (), detail, None, 0.38, 0.6, 0.3, seed + i)
    if cap:
        f, q = face(P[0], P[1]), np.linspace(0, 1, 6)
        m = np.maximum(0.05, 1 - q[:-1])
        out += prisms(col, name + "_Cap", f, box_quads(w / 2 - (w / 2 + 0.08) * m, w / 2 + (w / 2 + 0.08) * m, z1 + q[:-1] * cap, z1 + q[1:] * cap - 0.01), -d / 2 - (d / 2 + 0.08) * m, -d / 2 + (d / 2 + 0.08) * m, 0.04, seed)
    return out


def chimney(col, name, base, size=(1.5, 1.0), height=5.0, pots=2, yaw=0.0, seed=1):
    """A tall stone stack with a moulded cap and clay pots, standing at base (x, y, z)."""
    w, d = size
    z1 = base[2] + height
    out = block_pier(col, name, base, size, base[2], z1, yaw, seed)
    P = _corners(base, size, yaw)
    f = face(P[0], P[1])
    e = np.array((0.1, 0.2, 0.06))
    out += prisms(col, name + "_Cap", f, box_quads(-e, w + e, z1 + np.array((-0.55, 0.0, 0.2)), z1 + np.array((-0.38, 0.2, 0.34))), -d - e, e, 0.03, seed)
    for k in range(pots):
        out.append(lathe(col, f"{name}_Pot{k}", f.to3((k + 0.5) * w / pots, z1 + 0.3, -d / 2), [(0.17, 0.0), (0.17, 0.1), (0.13, 0.5), (0.13, 0.62), (0.16, 0.64), (0.16, 0.74), (0.11, 0.74), (0.1, 0.3)],
                         mats.plain("MAT_sk_castle_pot", (0.13, 0.06, 0.035), 0.8)))
    return out


def flying_buttress(col, name, foot, normal, span=5.0, base=-6.0, pier_top=5.0, spring=3.0, crown=7.0, width=0.9, pier=(1.7, 1.2), pinnacle=3.2, seed=1, detail="far"):
    """A flying buttress: a stepped pier `span` metres out from the wall point `foot` (x, y) along `normal`, a pinnacle on it, and
    a half arch of voussoirs under a raking coping that leans on the wall at height `crown`. Returns the objects."""
    n = core.unit((normal[0], normal[1], 0.0))
    al = np.array((-n[1], n[0], 0.0))
    yaw = math.atan2(n[1], n[0])
    ft = np.array((foot[0], foot[1], 0.0))
    c = ft + n * (span + pier[0] / 2)
    z1 = base + (pier_top - base) * 0.55
    big = (pier[0] * 1.35, pier[1] * 1.15)
    out = block_pier(col, name + "_PierA", c, big, base, z1, yaw, seed, detail)
    out += block_pier(col, name + "_PierB", c, pier, z1, pier_top, yaw, seed + 7, detail)
    P = _corners(c, big, yaw)
    out += prisms(col, name + "_Offset", face(P[0], P[1]), box_quads(-0.05, big[0] + 0.05, z1 - 0.02, z1 + 0.2), -big[1] - 0.05, 0.05, 0.06, seed)
    if pinnacle:
        out += block_pier(col, name + "_Pin", c, (pier[1] * 0.75, pier[1] * 0.75), pier_top, pier_top + pinnacle * 0.35, yaw, seed + 20, "far", pinnacle * 0.65)
    f = stone.plane(tuple(ft + al * width / 2), tuple(n), tuple(al))            # u out from the wall, d across
    k, ring = 15, 0.42
    q = np.linspace(0, 1, k + 1) * math.pi / 2                                # the flyer: a quarter arch from the pier up to the wall
    ui, zi = span * np.cos(q), spring + (crown - spring - 0.45) * np.sin(q)
    ue, ze = ui + ring * np.cos(q) * 0.9, zi + ring * np.sin(q) + 0.05
    i = np.arange(k)
    ring_q = np.stack([np.stack(p, -1) for p in ((ui[i], zi[i]), (ue[i], ze[i]), (ue[i + 1], ze[i + 1]), (ui[i + 1], zi[i + 1]))], 1)
    out += prisms(col, name + "_Ring", f, ring_q, -width, 0.0, 0.02, seed + 3, tone=(0.6, 0.14))
    m = 9
    us = np.linspace(span + 0.15, 0.0, m + 1)

    def cop(u):
        return crown + 0.35 - (crown - pier_top + 0.2) * (np.asarray(u) / span) ** 1.05
    Q = []
    for j in range(m):                                                        # spandrel courses between ring and coping
        um = 0.5 * (us[j] + us[j + 1])
        lo = float(np.interp(um, ue[::-1], ze[::-1]))
        z = np.linspace(lo, cop(um), max(2, int((cop(um) - lo) / 0.36) + 1))
        Q.append(box_quads(us[j + 1] + 0.005, us[j] - 0.005, z[:-1] + 0.004, z[1:] - 0.004))
    out += prisms(col, name + "_Spandrel", f, np.concatenate(Q), -width + 0.08, -0.08, 0.02, seed + 4)
    j = np.arange(m)
    cq = np.stack([np.stack(p, -1) for p in ((us[j + 1], cop(us[j + 1])), (us[j], cop(us[j])), (us[j], cop(us[j]) + 0.22), (us[j + 1], cop(us[j + 1]) + 0.22))], 1)
    return out + prisms(col, name + "_Coping", f, cq, -width - 0.06, 0.06, 0.035, seed + 5)


# ------------------------------------------------------------------------------------------------ whole pieces
def round_tower(col, name, centre, radius, height, z0=0.0, lean=(0.0, 0.0), taper=0.93, roof=8.0, roof_lean=(0.0, 0.0), openings=(), detail="far", crown=True, broken=0.15, top=None, plinth=True, near=None, seed=1):
    """A round wall tower from z0 up: battered drum, plinth, battlements (crown) or plain eaves, and a slate cone `roof` metres tall
    (0 = none). top: ragged(..) for a ruin. near: (degrees0, degrees1, height) an arc laid in full near stones.
    openings sit at u = drum(..).u_at(degrees), world heights. Returns (objects, surface)."""
    s = drum((centre[0], centre[1], z0), radius, height, radius * taper, lean)
    z1, out = z0 + height, []
    if near:
        a0, zn = s.u_at(near[0]), z0 + near[2]
        a1 = a0 + math.radians((near[1] - near[0]) % 360 or 360) * s.r0
        ops = [stone.opening(o.c + (s.length if o.c < a0 - 1e-6 else 0), o.hw, o.sill, o.spring, o.apex, o.ring) for o in openings]
        low, high = [o for o in ops if o.sill < zn], [o for o in ops if o.sill >= zn]
        out += wall(col, name + "_Near", s, a0, a1, z0, zn, [o for o in low if o.c < a1], "near", seed=seed)
        if a1 < a0 + s.length - 0.1:
            out += wall(col, name + "_Side", s, a1, a0 + s.length, z0, zn, [o for o in low if o.c >= a1], "far", seed=seed + 1)
        if zn < z1 - 0.1:
            out += wall(col, name + "_Upper", s, a0, a0 + s.length, zn, z1, high, "far", top, seed=seed + 2)
    else:
        out += wall(col, name, s, 0, s.length, z0, z1, openings, detail, top, seed=seed)

    def ring(tag, rows, pitch, bevel, d0=-0.2):
        n = int(s.length / pitch)
        u = np.linspace(0, s.length, n + 1)
        return prisms(col, name + tag, s, np.concatenate([box_quads(u[:-1] + 0.005, u[1:] - 0.005, za, zb) for za, zb, _ in rows]), d0, np.concatenate([np.full(n, d) for _, _, d in rows]), bevel, seed + 3)
    if plinth:
        out += ring("_Plinth", ((z0, z0 + 0.4, 0.3), (z0 + 0.41, z0 + 0.8, 0.16)), 0.8, 0.05)
    cx, cy = s.axis(z1)
    if crown:
        out += battlements(col, name + "_Crown", s, 0, s.length, z1, closed=True, broken=broken, seed=seed + 4)
    elif top is None:
        out += ring("_Eaves", ((z1 - 0.42, z1 - 0.2, 0.14), (z1 - 0.2, z1 + 0.05, 0.3)), 0.7, 0.03)
    if roof:
        out += cone_roof(col, name + "_Roof", (cx, cy, z1 + (0.9 if crown else 0.02)), float(s.radius(z1)) + (-0.25 if crown else 0.62), roof, roof_lean, seed=seed + 6)
    elif crown:
        r, q = float(s.radius(z1)) + 0.1, np.linspace(0, 2 * np.pi, 40, endpoint=False)
        out.append(mesh(col, name + "_Deck", np.stack([cx + r * np.cos(q), cy + r * np.sin(q), np.full(40, z1 + 0.1)], 1), np.arange(40)[None], joint(), False))
    return out, s


def curtain(col, name, a, b, z0, z1, thick=2.0, inner=0.0, detail=("far", "far"), loops=(), broken=0.15, top=None, seed=1, crown=True):
    """A length of curtain wall whose OUTER face runs from plan point a to b (castle on your left). z0: ground outside, inner: ground
    inside. detail: (outer, inner). loops: distances along of arrow loops. top: ragged(..) for a breach. Returns (objects, outer face, inner face)."""
    f = face(a, b, 0.03)
    n = np.array((f.N[0], f.N[1]))
    g = face(np.array(b[:2]) - n * thick, np.array(a[:2]) - n * thick)
    L = f.length
    out = wall(col, name + "_Out", f, 0, L, z0, z1, [loop(u, z1 - 3.2) for u in loops], detail[0], top, thick=thick, seed=seed)
    out += wall(col, name + "_In", g, 0, L, inner, z1, (), detail[1], (lambda u: top(L - np.asarray(u, float))) if top else None, thick=0.3, seed=seed + 1)
    if crown and top is None:
        f2 = face(a, b, 0.0, -0.03 * z1)
        out += battlements(col, name + "_Crown", f2, 0, L, z1, broken=broken, seed=seed + 2)
        k = int(L / 0.9)
        u = np.linspace(0, L, k + 1)                                           # the wall walk
        walk = box_quads(u[:-1] + 0.01, u[1:] - 0.01, z1 - 0.12, z1 + 0.06)
        out += prisms(col, name + "_Walk", f2, np.concatenate([walk, walk]), np.repeat((-thick - 0.1, -thick / 2), k), np.repeat((-thick / 2 - 0.01, 0.0), k), 0.02, seed + 3)
    return out, f, g


def portcullis(col, name, centre, along, half, bottom, top, pitch=0.34, seed=1):
    """An oak grid shod with iron spikes, its lower edge at height `bottom`, in a gateway centred on plan point centre."""
    al = core.unit((along[0], along[1], 0.0))
    c = np.array((centre[0], centre[1], 0.0))
    us = np.linspace(-half + 0.1, half - 0.1, int(2 * half / pitch) + 1)
    items = [(tuple(c + al * u + UP * bottom), tuple(c + al * u + UP * top), 0.1, 0.09) for u in us]
    nr = np.cross(UP, al) * 0.08
    items += [(tuple(c - al * half + nr + UP * z), tuple(c + al * half + nr + UP * z), 0.11, 0.07) for z in np.arange(bottom + 0.3, top, pitch * 1.15)]
    out = timber.joinery(col, name, items, seed=seed)
    V, F = tubes(np.array([[c + al * u + UP * (bottom + h) for h in (0.16, 0.0, -0.22)] for u in us]), np.tile((0.075, 0.07, 0.004), (len(us), 1)), 4)
    return out + [mesh(col, name + "_Spikes", V, F, mats.wrought_iron(), False)]


def drawbridge(col, name, hinge, outward, width=3.4, length=6.5, z=0.0, chains=None, seed=1):
    """A lowered plank drawbridge from plan point hinge running `outward`, on three bearers with iron straps. chains: height on the
    gate wall that its two chains run up to. Deck top = z."""
    o = core.unit((outward[0], outward[1], 0.0))
    s = np.cross(UP, o)
    h = np.array((hinge[0], hinge[1], z))
    rs = np.random.default_rng(seed)
    items, k = [], int(length / 0.27)
    for i in range(k):
        p, e = h + o * (i + 0.5) * length / k + UP * (-0.05 + rs.normal(0, 0.006)), rs.uniform(-0.04, 0.04)
        items.append(dict(p0=tuple(p - s * (width / 2 + e)), p1=tuple(p + s * (width / 2 + e)), a=length / k - 0.014, b=0.09, wear=0.5))
    out = timber.joinery(col, name, items, seed=seed, kind="floor", bevel=0.006)
    out += timber.members(col, name + "_Bearers", [(tuple(h + s * q - UP * 0.24), tuple(h + s * q + o * length - UP * 0.24), 0.24, 0.28) for q in (-width * 0.4, 0, width * 0.4)], seed=seed)
    out += metal.bars(col, name + "_Straps", [(tuple(h + s * q + o * 0.2 + UP * 0.008), tuple(h + s * q + o * (length - 0.1) + UP * 0.008), (0.09, 0.016)) for q in (-width * 0.36, width * 0.36)], round_=False)
    if chains:
        for i, q in enumerate((-1, 1)):
            out += metal.chain(col, f"{name}_Chain{i}", tuple(h + s * q * width * 0.47 + o * (length - 0.4) + UP * 0.05), tuple(h + s * q * width * 0.47 + o * 0.15 + UP * (chains - z)), link=0.17, wire=0.02, sag=0.15, seed=seed + i)
    return out
