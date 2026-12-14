"""street2 part `church`: Christ Church, Spitalfields (Hawksmoor), in coursed Portland stone, black with soot and streaked white by rain.

West front at x = 77 (portico, tall pedestals, four Tuscan columns, barrel-vaulted central bay, coffered soffits, doors and round window),
the tower with concave-sided buttresses, round-headed recesses, clock, louvred belfry, then the broached octagonal spire with ribs and lucarnes
to 65 m; the nave and its east end to x = 111 (ashlar, round-headed windows over round ones, parapet, slate roof).
Everything is real stone blocks (separate pieces with chamfered arrises) from setkit.street.Geo; soot is a field written per block / per vertex.
"""
import math

import bpy
import numpy as np

from setkit import street as st

X0, YC, ZG = 77.0, 84.0, 0.12                       # portico front, centre line, pavement
ST = np.array(st.PORTLAND) * 1.55
IRON, GILT, BLACK = (0.018, 0.02, 0.02), (0.42, 0.3, 0.09), (0.012, 0.012, 0.014)
P = "WC2_Church_"
ZP = ZG + 8 * 0.2                                    # portico floor (top of the steps)
ZE = 12.72                                           # underside of the entablature = springing of the arch
RA = 2.23                                            # half span of the central arch
XT, YT, HT = 88.1, 84.0, 6.1                         # tower centre and half width
XN, XE, HN = 82.0, 111.0, 10.4                       # west wall plane, east end, half width of the nave
ZB = 43.6                                            # foot of the spire (on the attic above the tower)
SR, SH = 3.6, 18.6                                   # spire inradius, height

TEST_ZONES = ("ground", "near", "far", "church")
LIGHTS = [("Lamp_Clock_W", (XN - 0.7, YT, 29.2), 15.0, (1.0, 0.72, 0.42), 0.25),
          ("Lamp_Clock_S", (XT, YT - HT - 0.7, 29.2), 15.0, (1.0, 0.72, 0.42), 0.25)]
LIGHTS0 = list(LIGHTS)
TEST_VIEWS = [
    ((28.2, 80.0, 1.6), (70.0, 83.4, 7.4), 30),             # 0 DorsetEast (the hero)
    ((63.6, 55.0, 1.65), (70.5, 86.0, 9.0), 22),            # 1 Commercial
    ((75.0, 82.7, 2.5), (79.5, 84.0, 13.0), 22),            # 2 from the steps looking up
    ((69.5, 79.2, 10.0), (80.0, 84.0, 18.0), 26),           # 3 Aerial height, looking at the church
    ((40.0, 80.3, 1.7), (90.0, 84.0, 38.0), 24),            # 4 wide: tower and spire
    ((62.0, 92.0, 3.0), (88.0, 84.0, 52.0), 35),            # 5 spire
    ((96.0, 61.0, 2.0), (99.0, 73.6, 8.5), 24),             # 6 nave south wide
    ((95.0, 67.5, 1.7), (97.0, 73.6, 8.0), 30),             # 7 nave medium
    ((76.0, 78.7, 3.3), (77.3, 80.6, 3.2), 28),            # 8 close: pedestal and column base
    ((97.5, 72.7, 5.6), (97.5, 73.6, 6.8), 28),             # 9 close: a nave window
    ((76.0, 84.0, 22.0), (82.0, 84.0, 29.2), 40),           # 10 clock and buttresses
    ((126.0, 80.0, 2.0), (111.0, 84.0, 9.0), 26),           # 11 east end
    ((68.0, 66.0, 14.0), (80.0, 78.0, 8.0), 28),            # 12 debug
    ((80.0, 66.0, 5.0), (80.0, 77.5, 7.0), 28),             # 13 debug
]

FW0 = st.Face((X0, YC, 0.0), (-1, 0, 0))


# ---------------------------------------------------------------------------------------------------- weathering
def soot(a, z, seed=0, ledges=(), k=1.0, shel=None):
    """Soot 0..1 at wall points (a along, z up): grime low down, black streaks under ledges, white where the rain runs."""
    a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
    low = np.exp(-np.clip(z - ZG, 0, None) / 7.0)
    patch = st.vn(a * 0.5 + seed * 7.3, z * 0.25 + seed * 3.1, seed)
    cn = st.vn(a * 2.1 + seed * 5.1, z * 0.04 + seed, seed + 1)
    wash = np.clip((cn - 0.55) * 3.5, 0, 1)
    dark = np.clip((0.42 - cn) * 3.5, 0, 1)
    s = 0.08 + 0.2 * low + 0.2 * patch + 0.45 * dark
    s = s * (1 - 0.85 * wash)
    for zl in ledges:
        dd = zl - z
        drip = np.where((dd > 0) & (dd < 7), np.exp(-np.clip(dd, 0, None) / 2.4), 0.0) * (0.25 + 0.75 * st.vn(a * 3.3 + zl, a * 0 + 0.5, seed + 2))
        s = s + 0.6 * drip * (1 - 0.5 * wash)
        s = np.where((dd < 0) & (dd > -0.8), s * 0.45, s)
    if shel is not None:
        s = s + shel(a, z)
    return np.clip(s * k, 0, 1)


def tones(rng, n, base=None, s=0.07):
    base = ST if base is None else np.asarray(base)
    return base[None] * np.exp(rng.normal(0, s, n))[:, None] * np.array([1.0, 0.99, 0.965])[None]


def blocks2(g, f, Q, d0, d1, base, rng, sootfn, r=0.016, tone=0.085, pit=0.016, tint=None):
    """Dressed stones with worn, pillowed faces: Q (n, 4, 2) corners (a, z) round the block, depth d0..d1 (d1 per block).
    Each face is a 4 x 3 grid with its own dishing and pitting, a rolled arris, and soot / tone written per vertex."""
    Q = np.asarray(Q, float).reshape(-1, 4, 2)
    n = len(Q)
    e1, e2 = np.roll(Q, -1, 1) - Q, np.roll(Q, 1, 1) - Q
    e1 /= np.maximum(np.linalg.norm(e1, axis=2, keepdims=True), 1e-9)
    e2 /= np.maximum(np.linalg.norm(e2, axis=2, keepdims=True), 1e-9)
    Qi = Q + r * (e1 + e2)
    S, T = np.array([0, 1 / 3, 2 / 3, 1.0]), np.array([0, 0.5, 1.0])

    def bil(Qx):
        s_, t_ = S[None, :, None, None], T[None, None, :, None]
        return Qx[:, 0, None, None] * (1 - s_) * (1 - t_) + Qx[:, 1, None, None] * s_ * (1 - t_) + Qx[:, 2, None, None] * s_ * t_ + Qx[:, 3, None, None] * (1 - s_) * t_
    Fp, Op = bil(Qi), bil(Q)                                                       # (n, 4, 3, 2)
    ring = [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (2, 2), (1, 2), (0, 2), (0, 1)]
    d1 = np.broadcast_to(np.asarray(d1, float), (n,))
    nz = st.vn(Fp[..., 0] * 6.0 + 3.7, Fp[..., 1] * 6.0 + 1.3, 5) - 0.5
    dish = -0.5 * pit * np.exp(-(((np.arange(4) - 1.5) / 1.5) ** 2)[None, :, None] - (((np.arange(3) - 1) / 1.0) ** 2)[None, None, :] * 0.8)
    Fd = d1[:, None, None] + pit * nz + dish * 0.6
    for (i, j) in ring:
        Fd[:, i, j] = d1 - 0.004 - 0.003 * (st.vn(Fp[:, i, j, 0] * 9, Fp[:, i, j, 1] * 9, 6))
    d_o = d1 - r * 0.9
    V_F = f.P(Fp[..., 0].reshape(n, 12), Fp[..., 1].reshape(n, 12), Fd.reshape(n, 12))
    ro = np.array([Op[:, i, j] for i, j in ring]).transpose(1, 0, 2)                  # (n, 10, 2)
    V_O = f.P(ro[..., 0], ro[..., 1], np.broadcast_to(d_o[:, None], (n, 10)))
    V_B = f.P(ro[..., 0], ro[..., 1], np.broadcast_to(np.broadcast_to(np.asarray(d0, float), (n,))[:, None], (n, 10)))
    V = np.concatenate([V_F, V_O, V_B], 1)                                           # (n, 32, 3)
    A = np.concatenate([Fp[..., 0].reshape(n, 12), ro[..., 0], ro[..., 0]], 1)
    Z = np.concatenate([Fp[..., 1].reshape(n, 12), ro[..., 1], ro[..., 1]], 1)
    sv = sootfn(A, Z)
    col = np.broadcast_to(tones(rng, n, base, tone)[:, None], (n, 32, 3)) * (1.0 if tint is None else 1.0)
    ix = lambda i, j: i * 3 + j
    Fq = [(ix(i, j), ix(i + 1, j), ix(i + 1, j + 1), ix(i, j + 1)) for i in range(3) for j in range(2)]
    rF = [ix(i, j) for i, j in ring]
    Fq += [(rF[k], rF[(k + 1) % 10], 12 + (k + 1) % 10, 12 + k) for k in range(10)]
    Fq += [(12 + k, 12 + (k + 1) % 10, 22 + (k + 1) % 10, 22 + k) for k in range(10)]
    Fq = np.array(Fq)
    F = (np.arange(n)[:, None, None] * 32 + Fq[None]).reshape(-1, 4)
    g.add(V.reshape(-1, 3), F, "stone", col.reshape(-1, 3), sv.reshape(-1))


def rects2(g, f, R, d0, d1, seed, base=None, ledges=(), k=1.0, shel=None, r=0.014, zw=None):
    R = np.asarray(R, float).reshape(-1, 4)
    Q = np.stack([R[:, [0, 2]], R[:, [1, 2]], R[:, [1, 3]], R[:, [0, 3]]], 1)
    rng = np.random.default_rng(seed + 5)
    blocks2(g, f, Q, d0, d1, base, rng, lambda a, z: soot(a, z, seed, ledges, k, shel), r)


def pslab(g, B, seed, base=None, ledges=(), k=1.0, shel=None, r=0.022, tone=0.06):
    """Portico terms [(a0, a1, z0, z1, e0, e1)..]: the west face is a worn, pillowed stone (rolled arrises, dished, pitted), the body runs back to e1."""
    B = np.asarray(B, float).reshape(-1, 6)
    Q = np.stack([B[:, [0, 2]], B[:, [1, 2]], B[:, [1, 3]], B[:, [0, 3]]], 1)
    rng = np.random.default_rng(seed + 9)
    blocks2(g, FW0, Q, -B[:, 5], -B[:, 4], base, rng, lambda a, z: soot(a, z, seed, ledges, k, shel), r, tone)


def wbox(g, B, col, soot_=0.0, r=0.02, m="stone"):
    """World aligned boxes [(x0, x1, y0, y1, z0, z1)..]."""
    B = np.asarray(B, float).reshape(-1, 6)
    g.box(FW0, np.stack([YC - B[:, 3], YC - B[:, 2], B[:, 4], B[:, 5], X0 - B[:, 1], X0 - B[:, 0]], 1), m, col, r, soot_)


def pbox(g, B, col, soot_=0.0, r=0.02, m="stone"):
    """Boxes in portico terms [(a0, a1, z0, z1, e0, e1)..]: a to the south, e east of the front."""
    B = np.asarray(B, float).reshape(-1, 6)
    g.box(FW0, np.stack([B[:, 0], B[:, 1], B[:, 2], B[:, 3], -B[:, 5], -B[:, 4]], 1), m, col, r, soot_)


# ---------------------------------------------------------------------------------------------------- masonry
def hspan(h, q0, q1):
    """Widest extent a hole takes in the row q0..q1, as (lo, hi), or None."""
    if h[0] == "arch":
        _, c, w, zb, sp = h
        if q1 <= zb or q0 >= sp + w:
            return None
        hw = w if q0 < sp else math.sqrt(max(w * w - (q0 - sp) ** 2, 0.0))
        return c - hw, c + hw
    if h[0] == "circ":
        _, c, zc, r = h
        if q1 <= zc - r or q0 >= zc + r:
            return None
        dz = 0.0 if q0 <= zc <= q1 else min(abs(q0 - zc), abs(q1 - zc))
        w = math.sqrt(max(r * r - dz * dz, 0.0))
        return c - w, c + w
    _, a0, a1, z0, z1 = h                                                       # rect
    return (a0, a1) if (q1 > z0 and q0 < z1) else None


def _sub(segs, sp):
    out = []
    for s0, s1 in segs:
        if sp[1] <= s0 or sp[0] >= s1:
            out.append((s0, s1))
            continue
        if sp[0] > s0:
            out.append((s0, sp[0]))
        if sp[1] < s1:
            out.append((sp[1], s1))
    return out


def masonry(g, f, a0, a1, z0, z1, holes=(), seed=1, course=0.5, blen=(0.8, 1.55), d0=-0.55, d1=0.03, r=0.016, ledges=(), k=1.0, shel=None, only=None,
            lo=None, hi=None, tone=0.07, base=None, jit=0.004, zw=None, depth_var=0.004):
    """Coursed ashlar on face f: courses of unequal height, blocks of unequal length, joints chamfered, each block its own tone, soot and depth."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round((z1 - z0) / course)))
    hts = rng.uniform(0.88, 1.12, n)
    e = z0 + np.concatenate([[0], np.cumsum(hts)]) / hts.sum() * (z1 - z0)
    lo = lo or (lambda q: a0)
    hi = hi or (lambda q: a1)
    Q, cen = [], []
    gap = 0.006
    for i in range(n):
        q0, q1 = e[i], e[i + 1]
        L, R = max(lo(q0), lo(q1)), min(hi(q0), hi(q1))
        if R - L < 0.1:
            continue
        segs = [(L, R)]
        if only is not None:
            sp = hspan(only, q0, q1)
            segs = [(max(L, sp[0]), min(R, sp[1]))] if sp else []
        for h in holes:
            sp = hspan(h, q0, q1)
            if sp:
                segs = _sub(segs, sp)
        for s0, s1 in segs:
            if s1 - s0 < 0.12:
                continue
            x, first = s0, True
            while x < s1 - 1e-6:
                w = rng.uniform(*blen) * (rng.uniform(0.35, 1.0) if (first and i % 2) else 1.0)
                if s1 - (x + w) < 0.45:
                    w = s1 - x
                b0, b1 = x, x + w
                first = False
                x = b1
                lb, lt = (lo(q0), lo(q1)) if (abs(b0 - L) < 1e-9 and abs(s0 - L) < 1e-9) else (b0, b0)
                rb, rt = (hi(q0), hi(q1)) if (abs(b1 - R) < 1e-9 and abs(s1 - R) < 1e-9) else (b1, b1)
                Q.append([[lb + gap, q0 + gap], [rb - gap, q0 + gap], [rt - gap, q1 - gap], [lt + gap, q1 - gap]])
                cen.append(((b0 + b1) / 2, (q0 + q1) / 2))
    if not Q:
        return
    Q, cen = np.array(Q), np.array(cen)
    dd = d1 + rng.normal(0, depth_var, len(Q))
    zf = (lambda z: z) if zw is None else zw
    blocks2(g, f, Q, d0, dd, base, rng, lambda a, z: soot(a, zf(z), seed, ledges, k, shel), r, tone)


def vouss(g, f, c, zc, r0, r1, t0, t1, n, seed, d0=-0.5, d1=0.12, key=False, k=1.0, ledges=(), shel=None):
    """A ring (or half ring) of separate voussoirs; every other one stands a little proud, the keystone more."""
    rng = np.random.default_rng(seed)
    tt = np.linspace(t0, t1, n + 1)
    Q, D1, cen = [], [], []
    for i in range(n):
        p, q = tt[i] + 0.004, tt[i + 1] - 0.004
        ro = r1 + (0.2 if (key and i == n // 2) else 0.0) + rng.normal(0, 0.012)
        Q.append([[c + r0 * math.cos(p), zc + r0 * math.sin(p)], [c + ro * math.cos(p), zc + ro * math.sin(p)],
                  [c + ro * math.cos(q), zc + ro * math.sin(q)], [c + r0 * math.cos(q), zc + r0 * math.sin(q)]])
        D1.append(d1 + (0.05 if (key and i == n // 2) else (0.0 if i % 2 else -0.03)) + rng.normal(0, 0.004))
        m = (p + q) / 2
        cen.append((c + (r0 + r1) / 2 * math.cos(m), zc + (r0 + r1) / 2 * math.sin(m)))
    Q = np.array(Q)
    blocks2(g, f, Q, d0, np.array(D1), None, rng, lambda a, z: soot(a, z, seed, ledges, k, shel), 0.014)


BARS = (0.235, 0.225, 0.195)                                        # white lead gone grey with soot, so the bars read against the dark glass


def reveal(g, f, path, back, d1, seed, glass=True, plug=True):
    """Reveal (the sides of a hole through the wall) along the 2D path, a dark plug behind it, and glass."""
    path = np.asarray(path, float)
    Pm = f.P(path[:, 0:1], path[:, 1:2], np.array([[back, d1]]))
    g.grid(Pm, "stone", np.array(ST) * 0.5, 0.7)
    lo, hi = path.min(0), path.max(0)
    if plug:
        g.box(f, [(lo[0] - 0.12, hi[0] + 0.12, lo[1] - 0.12, hi[1] + 0.12, back - 0.3, back)], "stone", np.array(ST) * 0.07, 0.01, 1.0)
    if glass:
        g.add(f.P(path[:, 0], path[:, 1], back + 0.16), [list(range(len(path)))], "glass", (0.2, 0.2, 0.2), 0.0)


def arch_path(c, w, zb, sp, n=18):
    t = np.linspace(0, math.pi, n)
    return np.concatenate([[(c - w, zb)], np.stack([c - w * np.cos(t), sp + w * np.sin(t)], 1), [(c + w, zb)]])


def arch_frame(g, f, c, w, zb, sp, seed, band=0.42, k=1.0, detail=2, ledges=(), shel=None, d0=-0.5, d1=0.12, back=-0.55, glaze=True, sill=True):
    """An arched window opening: voussoir ring, jamb stones, impost, sill, reveal, glass, glazing bars."""
    rng = np.random.default_rng(seed + 100)
    vouss(g, f, c, sp, w - 0.015, w + band, 0.0, math.pi, 11 if detail > 1 else 7, seed, d0, d1, key=detail > 1, k=k, ledges=ledges, shel=shel)
    R = []
    z = zb
    i = 0
    while z < sp - 0.05:
        h = min(rng.uniform(0.42, 0.62), sp - z)
        ex = band + (0.17 if i % 2 else 0.0)
        R += [(c - w - ex, c - w + 0.015, z + 0.006, z + h - 0.006), (c + w - 0.015, c + w + ex, z + 0.006, z + h - 0.006)]
        z += h
        i += 1
    rects2(g, f, np.array(R), d0, d1 - 0.02, seed, None, ledges, k, shel)
    if sill:
        g.box(f, [(c - w - band - 0.1, c + w + band + 0.1, zb - 0.26, zb + 0.02, d0, 0.22)], "stone", ST * 1.02, 0.025, float(soot(c, zb, seed, ledges, k, shel)))
    g.box(f, [(c + w - 0.02, c + w + band + 0.1, sp - 0.08, sp + 0.1, d0, d1 + 0.05), (c - w - band - 0.1, c - w + 0.02, sp - 0.08, sp + 0.1, d0, d1 + 0.05)], "stone", ST, 0.015, 0.4)
    path = arch_path(c, w, zb, sp)
    reveal(g, f, path, back, d1 - 0.1, seed)
    if glaze and detail > 1:
        bars = []
        for x in (c - w / 2, c, c + w / 2):
            top = sp + math.sqrt(max(w * w - (x - c) ** 2, 0.0)) - 0.05
            bars.append((x - 0.017, x + 0.017, zb + 0.05, top, back + 0.2, back + 0.27))
        nrow = 6
        for j in range(1, nrow):
            q = zb + (sp + w - zb) * j / nrow
            sp_ = hspan(("arch", c, w, zb, sp), q, q + 0.01)
            if sp_:
                bars.append((sp_[0] + 0.03, sp_[1] - 0.03, q - 0.018, q + 0.018, back + 0.2, back + 0.27))
        g.box(f, bars, "paint", BARS, 0.004)


def circ_frame(g, f, c, zc, r, seed, band=0.6, k=1.0, detail=2, ledges=(), shel=None, d0=-0.5, d1=0.13, back=-0.55, n=16):
    vouss(g, f, c, zc, r - 0.015, r + band, 0.0, 2 * math.pi, n, seed, d0, d1, k=k, ledges=ledges, shel=shel)
    t = np.linspace(0, 2 * math.pi, 28)
    path = np.stack([c + r * np.cos(t[:-1]), zc + r * np.sin(t[:-1])], 1)
    reveal(g, f, path, back, d1 - 0.1, seed)
    if detail > 1:
        for q in range(8):
            ang = q * math.pi / 4
            g.tube([f.P(c, zc, back + 0.24), f.P(c + (r - 0.03) * math.cos(ang), zc + (r - 0.03) * math.sin(ang), back + 0.24)], 0.019, "paint", BARS, 6)
        g.tube([f.P(c + r * 0.55 * math.cos(a), zc + r * 0.55 * math.sin(a), back + 0.24) for a in np.linspace(0, 2 * math.pi, 25)], 0.017, "paint", BARS, 6)


def mould(g, f, a0, a1, prof, seed, seg=(1.0, 1.7), ledges=(), k=1.0, shel=None, m="stone", zref=None):
    """A moulded course (profile [(d, z)..] extruded along a) in separate lengths, each with its own tone and soot."""
    rng = np.random.default_rng(seed + 31)
    zm = float(np.mean([p[1] for p in prof])) if zref is None else zref
    x = a0
    while x < a1 - 1e-6:
        w = rng.uniform(*seg)
        if a1 - (x + w) < 0.5:
            w = a1 - x
        g.extrude(f, prof, x + 0.004, x + w - 0.004, m, tones(rng, 1, None, 0.06)[0], float(soot((x + w / 2), zm, seed, ledges, k, shel)))
        x += w


def cornice_prof(z0, back=0.0, out=1.0):
    s = out
    return [(back - 0.5, z0), (back + 0.05 * s, z0), (back + 0.05 * s, z0 + 0.06), (back + 0.12 * s, z0 + 0.1), (back + 0.12 * s, z0 + 0.14), (back + 0.5 * s, z0 + 0.16), (back + 0.5 * s, z0 + 0.3),
            (back + 0.44 * s, z0 + 0.34), (back + 0.44 * s, z0 + 0.4), (back + 0.2 * s, z0 + 0.53), (back - 0.5, z0 + 0.53)]


# ---------------------------------------------------------------------------------------------------- small shapes
def lathe(g, cx, cy, rows, seg, seed, k=1.0, ledges=(), tint=None, shel=None):
    """A turned stone piece about the vertical axis at world (cx, cy): rows [(radius, z)..]; soot and tone per vertex."""
    rows = np.asarray(rows, float)
    th = np.linspace(0, 2 * math.pi, seg + 1)
    X = cx + rows[:, 0:1] * np.cos(th)[None]
    Y = cy + rows[:, 0:1] * np.sin(th)[None]
    Z = rows[:, 1:2] + 0 * th[None]
    Pm = np.stack([X, Y, Z], -1)
    a = th[None] * 1.1 + cx * 0.37 + cy * 0.19 + 0 * Z
    s = soot(a, Z, seed, ledges, k, shel)
    tn = np.exp(0.07 * (st.vn(a * 1.3, Z * 0.7, seed + 9) - 0.5) * 2)
    col = ST[None, None] * tn[..., None] * (1.0 if tint is None else tint[:, None, None])
    g.grid(Pm, "stone", col, s)


def bar2d(g, f, p0, p1, w0, w1, d0, d1, m, col, soot_=0.0):
    """A tapered flat bar between two points (a, z) on face f, from depth d0 to d1: clock hands, numerals."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    u = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
    pr = np.array([-u[1], u[0]])
    c = np.array([p0 + pr * w0 / 2, p0 - pr * w0 / 2, p1 - pr * w1 / 2, p1 + pr * w1 / 2])
    V = np.concatenate([f.P(c[:, 0], c[:, 1], d0), f.P(c[:, 0], c[:, 1], d1)])
    g.add(V, [(0, 1, 2, 3), (7, 6, 5, 4), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], m, col, soot_)


def coffer_cyl(g, x0, e0, e1, nE, nT, R, ZS, seed, ye=YC):
    """Barrel soffit of coffers along e (east of x0) with half-span R springing at ZS: ribs at radius R, recessed panels, black with soot."""
    rng = np.random.default_rng(seed)
    ee = np.linspace(e0, e1, nE + 1)
    tt = np.linspace(0, math.pi, nT + 1)

    def patch(ea, eb, ta, tb, rad, ne, nt):
        E, T = np.meshgrid(np.linspace(ea, eb, ne + 1), np.linspace(ta, tb, nt + 1), indexing="ij")
        return np.stack([x0 + E, ye - rad * np.cos(T), ZS + rad * np.sin(T)], -1)
    me, mt, dep = 0.12, 0.075, 0.2
    g.grid(patch(e0, e1, 0.0, math.pi, R + dep + 0.06, 2, 24), "stone", ST * 0.2, 1.0)
    for i in range(nE):
        for j in range(nT):
            ea, eb, ta, tb = ee[i], ee[i + 1], tt[j], tt[j + 1]
            c = ST * 0.5 * rng.uniform(0.85, 1.15)
            sv = 0.55 + 0.3 * rng.random()
            g.grid(patch(ea + me, eb - me, ta + mt, tb - mt, R + dep, 1, 3), "stone", c, sv)
            for (p, q, u, v) in ((ea + me, eb - me, ta + mt, ta + mt), (ea + me, eb - me, tb - mt, tb - mt)):
                A = patch(p, q, u, v, R, 1, 1)[:, 0]
                B = patch(p, q, u, v, R + dep, 1, 1)[:, 0]
                g.grid(np.stack([A, B], 1), "stone", c, sv)
            for (p, q, u, v) in ((ea + me, ea + me, ta + mt, tb - mt), (eb - me, eb - me, ta + mt, tb - mt)):
                A = patch(p, q, u, v, R, 1, 2)[0]
                B = patch(p, q, u, v, R + dep, 1, 2)[0]
                g.grid(np.stack([A, B], 0), "stone", c, sv)
            for (p, q, u, v) in ((ea, ea + me, ta, tb), (eb - me, eb, ta, tb)):
                g.grid(patch(p, q, u, v, R, 1, 2), "stone", c, sv * 0.9)
            for (p, q, u, v) in ((ea + me, eb - me, ta, ta + mt), (ea + me, eb - me, tb - mt, tb)):
                g.grid(patch(p, q, u, v, R, 1, 1), "stone", c, sv * 0.9)


def coffer_flat(g, x0, x1, y0, y1, z, nx, ny, seed):
    """A flat coffered ceiling: ribs hanging 0.2 from a recessed black field."""
    rng = np.random.default_rng(seed)
    wbox(g, [(x0, x1, y0, y1, z + 0.17, z + 0.2)], ST * 0.3, 0.9, 0.01)
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    B = [(xs[i] - 0.09 if i else xs[i], xs[i] + 0.09 if i < nx else xs[i], y0, y1, z, z + 0.2) for i in range(nx + 1)]
    B += [(x0, x1, ys[j] - 0.09 if j else ys[j], ys[j] + 0.09 if j < ny else ys[j], z, z + 0.2) for j in range(ny + 1)]
    wbox(g, B, tones(rng, len(B), ST * 0.55, 0.1), 0.6 + 0.2 * rng.random(len(B)), 0.02)


# ---------------------------------------------------------------------------------------------------- portico
def steps_and_podium(g, gs):
    rng = np.random.default_rng(3)
    n, going = 8, 2.5 / 8
    for kk in range(n):
        xk = 74.5 + kk * going
        top = ZG + (kk + 1) * 0.2
        parts = np.cumsum(rng.uniform(0.8, 1.2, 3))
        edges = np.concatenate([[0], parts / parts[-1]]) * 6.9 - 3.45
        Q = np.array([[[edges[i] + 0.004, ZG - 0.1], [edges[i + 1] - 0.004, ZG - 0.1], [edges[i + 1] - 0.004, top], [edges[i] + 0.004, top]] for i in range(3)])
        dd = np.full(3, 0.0)
        blocks2(gs, FW0, Q, -0.15, np.full(3, 77.0 - xk), ST * 1.05, rng, lambda a_, z_: soot(a_, z_, 20 + kk, (), 1.0) * 0.8, 0.03, 0.08)
        FT = st.Face((X0, YC, 0.0), (0, 0, 1), (-1, 0, 0))                          # a = y - 84 (north), z = distance west of x = 77, d = height
        QT = np.array([[[-(edges[i + 1]) + 0.004, 0.0], [-(edges[i]) - 0.004, 0.0], [-(edges[i]) - 0.004, 77.0 - xk], [-(edges[i + 1]) + 0.004, 77.0 - xk]] for i in range(3)])
        blocks2(gs, FT, QT, top - 0.3, np.full(3, top + 0.008), ST * 1.08, rng, lambda a_, z_: 0.1 + 0.38 * np.clip(np.abs(a_) / 3.4, 0, 1) ** 2 + 0.2 * st.vn(a_ * 0.9 + kk, z_ * 1.3, 4) + 0.2 * np.clip((z_ - 0.15) / 0.3, 0, 1) * 0, 0.03, 0.08, pit=0.01)
    # cheek walls, sloping with the flight, coped
    for sgn in (1, -1):
        for (da, db) in ((1.7, 2.55), (0.85, 1.7), (-0.1, 0.85)):
            def zt(d):
                return 1.13 + (2.55 - d) / 2.65 * (2.70 - 1.13)
            prof = [(db, ZG - 0.1), (da, ZG - 0.1), (da, zt(da)), (db, zt(db))]
            a0, a1 = (3.45, 4.15) if sgn > 0 else (-4.15, -3.45)
            gs.extrude(FW0, prof, a0, a1, "stone", tones(rng, 1, ST, 0.06)[0], float(soot(sgn * 3.8 + da, 1.5, 30 + int(da * 5))))
            cp = [(db + 0.05, zt(db)), (da - 0.05, zt(da)), (da - 0.05, zt(da) + 0.12), (db + 0.05, zt(db) + 0.12)]
            gs.extrude(FW0, cp, a0 - 0.1, a1 + 0.1, "stone", ST * 1.08, 0.12)
    # podium: front, sides, plinth, coping, floor
    masonry(gs, FW0, -6.9, 6.9, -0.3, ZP - 0.15, seed=41, course=0.46, d0=-0.5, ledges=(ZP,), k=1.0)
    for a in np.arange(-6.9, 6.9, 1.4):
        pass
    mould(gs, FW0, -7.05, 7.05, [(-0.5, -0.3), (0.16, -0.3), (0.16, 0.3), (0.1, 0.36), (-0.5, 0.36)], 5)
    mould(gs, FW0, -7.0, 7.0, [(-0.5, ZP - 0.15), (0.12, ZP - 0.15), (0.12, ZP - 0.05), (0.06, ZP), (-0.5, ZP)], 6, ledges=())
    fs = st.Face((X0, YC - 6.9, 0.0), (0, -1, 0))
    fn = st.Face((X0 + 5.0, YC + 6.9, 0.0), (0, 1, 0))
    masonry(gs, fs, 0, 5.0, -0.3, ZP - 0.15, seed=42, course=0.46, d0=-0.5, ledges=(ZP,))
    masonry(gs, fn, 0, 5.0, -0.3, ZP - 0.15, seed=43, course=0.46, d0=-0.5, ledges=(ZP,))
    mould(gs, fs, 0, 5.0, [(-0.5, ZP - 0.15), (0.12, ZP - 0.15), (0.12, ZP - 0.05), (0.06, ZP), (-0.5, ZP)], 7)
    mould(gs, fn, 0, 5.0, [(-0.5, ZP - 0.15), (0.12, ZP - 0.15), (0.12, ZP - 0.05), (0.06, ZP), (-0.5, ZP)], 8)
    # flagged floor
    fl = []
    for ia, (a0, a1) in enumerate(zip(np.linspace(-6.5, 6.5, 9)[:-1], np.linspace(-6.5, 6.5, 9)[1:])):
        for e0, e1 in ((0.0, 1.7), (1.7, 3.4), (3.4, 5.0)):
            fl.append((a0 + 0.006, a1 - 0.006, ZP - 0.3, ZP + rng.normal(0, 0.002), e0 + 0.006 + 0.3 * (ia % 2) * (e0 > 0), e1 - 0.006))
    pbox(gs, fl, tones(rng, len(fl), ST * 0.85, 0.1), 0.45, 0.012)


def columns_and_entablature(g):
    rng = np.random.default_rng(11)
    for ci, ac in enumerate((-5.25, -2.95, 2.95, 5.25)):
        e = 1.25
        cx, cy = X0 + e, YC - ac
        sv = lambda z, o=0: float(soot(ac * 3 + o, z, 50 + ci))
        ld = (ZP + 1.88, ZP + 2.08, 12.7)
        pslab(g, [(ac - 1.2, ac + 1.2, ZP, ZP + 0.28, 0.05, 2.45), (ac - 1.1, ac + 1.1, ZP + 0.28, ZP + 0.48, 0.15, 2.35), (ac - 0.98, ac + 0.98, ZP + 0.48, ZP + 1.88, 0.27, 2.23),
                  (ac - 1.1, ac + 1.1, ZP + 1.88, ZP + 2.08, 0.15, 2.35), (ac - 1.2, ac + 1.2, ZP + 2.08, ZP + 2.35, 0.05, 2.45), (ac - 0.98, ac + 0.98, ZP + 2.35, ZP + 2.57, 0.27, 2.23)],
              50 + ci, ST * rng.uniform(0.97, 1.03), ld)
        pslab(g, [(ac - 0.66, ac + 0.66, ZP + 0.78, ZP + 1.55, 0.2, 0.27)], 55 + ci, ST * 0.98, ld, r=0.03)
        z0 = ZP + 2.35
        base = [(0.93, 0.22), (0.96, 0.26), (0.96, 0.31), (0.92, 0.35), (0.86, 0.36), (0.82, 0.38), (0.84, 0.42), (0.84, 0.45), (0.8, 0.48), (0.76, 0.5)]
        rows = [(r, z0 + z) for r, z in base]
        zs, ze = z0 + 0.5, z0 + 8.0
        nd = 8
        dz = (ze - zs) / nd

        def rr(z):
            t = (z - zs) / (ze - zs)
            return 0.74 * (1 - 0.12 * t) + 0.012 * math.sin(math.pi * t)
        fac = rng.uniform(0.92, 1.06, nd + 1)
        rows.append((rr(zs), zs))
        tint = [1.0] * len(rows)
        for j in range(nd):
            za, zb = zs + j * dz, zs + (j + 1) * dz
            for zz in (za + dz * 0.33, za + dz * 0.66):
                rows.append((rr(zz), zz))
                tint.append(fac[j])
            if j < nd - 1:
                for zz, dr in ((zb - 0.012, 0.0), (zb, -0.016), (zb + 0.012, 0.0)):
                    rows.append((rr(zz) + dr, zz))
                    tint.append(fac[j] if zz < zb else fac[j + 1])
        rows.append((rr(ze), ze))
        tint.append(fac[nd])
        cap = [(0.67, 0.0), (0.69, 0.03), (0.7, 0.06), (0.66, 0.09), (0.64, 0.11), (0.66, 0.15), (0.74, 0.2), (0.86, 0.27), (0.95, 0.34), (0.98, 0.4)]
        rows += [(r, ze + z) for r, z in cap]
        tint += [1.0] * len(cap)
        tint = np.array(tint[:len(rows)])
        tint = np.concatenate([tint, np.ones(len(rows) - len(tint))])
        lathe(g, cx, cy, rows, 56, 60 + ci, k=1.45, ledges=(ze + 0.4,), tint=tint)
        pslab(g, [(ac - 1.0, ac + 1.0, ze + 0.4, ze + 0.65, e - 1.0, e + 1.0)], 58 + ci, ST * 1.04, (12.7,), 1.0, lambda a, z: 0.1)
    # entablature: architrave and frieze beams, triglyphs, mutules, cornice (front plane e = 0.25; frieze face at e = 0.3)
    shf = lambda a, z: 0.0
    for sgn in (1, -1):
        a0, a1 = (2.65, 6.55) if sgn > 0 else (-6.55, -2.65)
        sd = 60 + sgn
        n = 5
        ed = np.linspace(a0, a1, n + 1)
        for i in range(n):
            pslab(g, [(ed[i] + 0.004, ed[i + 1] - 0.004, ZE, ZE + 0.3, 0.25, 1.4), (ed[i] + 0.004, ed[i + 1] - 0.004, ZE + 0.3, ZE + 0.65, 0.1, 1.4)], sd + i, ST * 1.02, (ZE + 0.65, ZE + 1.5), 1.0, lambda a, z: 0.12)
        # frieze plate and triglyphs
        for i in range(n):
            pslab(g, [(ed[i] + 0.004, ed[i + 1] - 0.004, ZE + 0.65, ZE + 1.5, 0.3, 1.6)], sd + 20 + i, ST * 0.98, (ZE + 1.5,), 1.0, lambda a, z: 0.1)
        trig = [sgn * v for v in (3.05, 4.1, 5.25, 6.3)]
        for tc in trig:
            B = [(tc + o - 0.065, tc + o + 0.065, ZE + 0.72, ZE + 1.43, 0.23, 0.3) for o in (-0.15, 0.0, 0.15)]
            pbox(g, B, ST * 1.02, float(soot(tc * 4, ZE + 1.0, 70)) * 0.8, 0.008)
        for mc in [sgn * v for v in (3.6, 4.7, 5.8)]:
            pbox(g, [(mc - 0.22, mc + 0.22, ZE + 0.84, ZE + 1.3, 0.28, 0.32)], ST * 0.9, 0.45, 0.01)
        mu = np.arange(a0 + 0.2, a1, 0.52)
        pbox(g, [(m - 0.11, m + 0.11, ZE + 1.5, ZE + 1.56, 0.1, 0.9) for m in mu], ST * 0.85, 0.7, 0.01)
    # the cornice (front plane of the frieze is d = -0.3)
    cp = cornice_prof(ZE + 1.5, -0.3, 1.0)
    mould(g, FW0, -7.0, -2.65, cp, 80, ledges=(), shel=lambda a, z: 0.15)
    mould(g, FW0, 2.65, 7.0, cp, 81, shel=lambda a, z: 0.15)
    # returns along the side walls (their face is the frieze plane of the front)
    for nm, fc, sd in (("S", st.Face((X0, YC - 6.5, 0.0), (0, -1, 0)), 82), ("N", st.Face((X0 + 5.0, YC + 6.5, 0.0), (0, 1, 0)), 83)):
        mould(g, fc, -0.55 if nm == "S" else 0.0, 5.0 if nm == "S" else 5.55, cornice_prof(ZE + 1.5, 0.0, 1.0), sd)
    # the great arch rising through the middle bay, with its keystone
    vouss(g, FW0, 0.0, ZE, RA - 0.01, RA + 0.5, 0.0, math.pi, 13, 90, -0.5, 0.15, key=True, shel=lambda a, z: 0.12)
    # impost blocks and arch piers above the capitals
    pbox(g, [(RA + 0.0, RA + 0.6, ZE, ZE + 0.35, 0.05, 1.4), (-RA - 0.6, -RA, ZE, ZE + 0.35, 0.05, 1.4)], ST * 1.02, 0.3, 0.02)


def portico_interior(g):
    """Soffits, side walls and the back wall of the portico: vault, coffers, doors, round window."""
    rng = np.random.default_rng(21)
    coffer_cyl(g, X0, 0.35, 5.0, 9, 6, RA, ZE, 22)
    coffer_flat(g, X0 + 0.3, X0 + 5.0, YC - 6.0, YC - RA, ZE - 0.0, 9, 3, 23)
    coffer_flat(g, X0 + 0.3, X0 + 5.0, YC + RA, YC + 6.0, ZE - 0.0, 9, 3, 24)
    # side walls of the portico
    shel = lambda a, z: 0.0
    for nm, fc, sd in (("S", st.Face((X0, YC - 6.5, 0.0), (0, -1, 0)), 25), ("N", st.Face((X0 + 5.0, YC + 6.5, 0.0), (0, 1, 0)), 26)):
        wh = ("arch", 2.5, 1.0, 5.4, 10.2)
        masonry(g, fc, 0.0, 5.0, ZP - 0.2, ZE + 1.5, [wh], sd, d0=-0.5, ledges=(ZE + 1.5, 5.2), k=1.0)
        arch_frame(g, fc, 2.5, 1.0, 5.4, 10.2, sd + 5, ledges=(5.2, ZE + 1.5), band=0.4, back=-0.2, d0=-0.45)
    # inner faces of the side walls (seen from the central bay): black
    for nm, fc, sd in (("S", st.Face((X0 + 5.0, YC - 6.0, 0.0), (0, 1, 0)), 27), ("N", st.Face((X0, YC + 6.0, 0.0), (0, -1, 0)), 28)):
        masonry(g, fc, 0.0, 5.0, ZP, ZE, [], sd, d0=-0.1, d1=0.0, k=1.0, shel=lambda a, z: 0.55)
    # back wall (the west face of the tower base), the doors and the round window
    fb = st.Face((XN, YC, 0.0), (-1, 0, 0))
    holes = [("rect", -1.35, 1.35, ZP, 7.0), ("circ", 0.0, 10.1, 1.25)]
    sh = lambda a, z: np.where((np.abs(a) < 6.2) & (z < 14.8), 0.42, 0.0)
    masonry(g, fb, -6.5, 6.5, ZP - 0.2, 16.4, holes, 29, d0=-0.55, shel=sh, ledges=(ZE + 1.5,))
    circ_frame(g, fb, 0.0, 10.1, 1.25, 30, band=0.65, shel=lambda a, z: 0.4)
    # door surround
    rg = np.random.default_rng(5)
    jam = []
    z = ZP
    i = 0
    while z < 7.0:
        h = min(rg.uniform(0.5, 0.75), 7.0 - z)
        ex = 0.45 + (0.2 if i % 2 else 0.0)
        jam += [(-1.35 - ex, -1.35, z + 0.006, z + h - 0.006), (1.35, 1.35 + ex, z + 0.006, z + h - 0.006)]
        z += h
        i += 1
    rects2(g, fb, np.array(jam), -0.5, 0.1, 31, ST * 0.95, (), 1.0, sh)
    g.box(fb, [(-1.35 - 0.7, 1.35 + 0.7, 7.0, 7.38, -0.5, 0.12), (-1.35 - 0.8, 1.35 + 0.8, 7.38, 7.9, -0.5, 0.2), (-1.35 - 0.95, 1.35 + 0.95, 7.9, 8.16, -0.5, 0.38)], "stone", ST * 0.95, 0.02, 0.5)
    # reveal of the door and the doors themselves: two leaves, panelled, studded, with a fanlight above
    g.box(fb, [(-1.35, -1.31, ZP, 7.0, -0.55, 0.03), (1.31, 1.35, ZP, 7.0, -0.55, 0.03), (-1.35, 1.35, 6.97, 7.0, -0.55, 0.03)], "stone", ST * 0.35, 0.004, 0.8)
    for lf, (a0, a1) in enumerate(((-1.33, -0.015), (0.015, 1.33))):
        zt = 5.9
        g.box(fb, [(a0, a1, ZP + 0.02, zt, -0.42, -0.34)], "timber", (0.03, 0.035, 0.03), 0.01, 0.35)
        rails = [(a0, a0 + 0.17), (a1 - 0.17, a1)]
        B = [(x0_, x1_, ZP + 0.02, zt, -0.34, -0.3) for x0_, x1_ in rails]
        for zr in (ZP + 0.02, ZP + 1.75, ZP + 3.2, zt - 0.2):
            B.append((a0, a1, zr, zr + 0.2, -0.34, -0.3))
        for (p0, p1, q0, q1) in ((a0 + 0.2, a1 - 0.2, ZP + 0.3, ZP + 1.7), (a0 + 0.2, a1 - 0.2, ZP + 1.98, ZP + 3.15), (a0 + 0.2, a1 - 0.2, ZP + 3.43, zt - 0.22)):
            B.append((p0, p1, q0, q1, -0.34, -0.31))
        g.box(fb, B, "timber", (0.035, 0.04, 0.034), 0.008, 0.4)
        hx = a1 - 0.2 if lf == 0 else a0 + 0.2
        g.box(fb, [(hx - 0.04, hx + 0.04, ZP + 2.5, ZP + 2.9, -0.3, -0.24)], "iron", IRON, 0.01)
        studs = [(a0 + 0.1 + 0.2 * i, a0 + 0.14 + 0.2 * i, ZP + 0.1 + 0.4 * j, ZP + 0.14 + 0.4 * j, -0.3, -0.27) for i in range(int((a1 - a0 - 0.1) / 0.2)) for j in (0, 1)]
        g.box(fb, studs, "iron", IRON, 0.006)
    # fanlight over the doors
    g.add(fb.P([-1.33, 1.33, 1.33, -1.33], [5.9, 5.9, 6.97, 6.97], -0.4), [(0, 1, 2, 3)], "glass", (0.2, 0.2, 0.2), 0.0)
    g.add(fb.P([-1.33, 1.33, 1.33, -1.33], [5.9, 5.9, 6.97, 6.97], -0.5), [(0, 1, 2, 3)], "stone", ST * 0.05, 1.0)
    g.box(fb, [(-1.33, 1.33, 5.9, 6.0, -0.42, -0.34)] + [(x - 0.015, x + 0.015, 6.0, 6.97, -0.38, -0.33) for x in np.linspace(-1.0, 1.0, 5)], "iron", IRON, 0.004)


# ---------------------------------------------------------------------------------------------------- the walls
def front_wall(g):
    fb = st.Face((XN, YC, 0.0), (-1, 0, 0))
    wh = [("arch", s * 8.45, 1.05, 6.0, 10.6) for s in (-1, 1)]
    for sg in (-1, 1):
        a0, a1 = (6.5, HN) if sg > 0 else (-HN, -6.5)
        masonry(g, fb, a0, a1, -0.3, 14.3, [h for h in wh if (h[1] > 0) == (sg > 0)], 120 + sg, d0=-0.55, ledges=(5.6, 14.3), k=1.0)
    for s in (-1, 1):
        arch_frame(g, fb, s * 8.45, 1.05, 6.0, 10.6, 125 + s, ledges=(5.6, 12.8), k=1.0, band=0.4)
    masonry(g, fb, -6.5, 6.5, 14.3, 16.4, [], 130, d0=-0.55, ledges=(14.3,), k=1.0)
    for sg in (-1, 1):
        a0, a1 = (HT, HN) if sg > 0 else (-HN, -HT)
        masonry(g, fb, a0, a1, 14.3, 16.3, [], 133 + sg, d0=-0.55, ledges=(14.3,))
        mould(g, fb, a0, a1, [(-0.5, 16.3), (0.12, 16.3), (0.12, 16.4), (-0.5, 16.4)], 135 + sg)
    mould(g, fb, -HN - 0.1, -6.5, cornice_prof(14.3 - 0.0, 0.0, 1.0), 137)
    mould(g, fb, 6.5, HN + 0.1, cornice_prof(14.3, 0.0, 1.0), 138)
    mould(g, fb, -HN - 0.1, HN + 0.1, [(-0.5, 5.45), (0.1, 5.45), (0.14, 5.55), (0.1, 5.65), (-0.5, 5.65)], 139, ledges=())
    mould(g, fb, -HN - 0.1, -6.5, [(-0.5, 1.3), (0.12, 1.3), (0.12, 1.4), (0.06, 1.48), (-0.5, 1.48)], 140)
    mould(g, fb, 6.5, HN + 0.1, [(-0.5, 1.3), (0.12, 1.3), (0.12, 1.4), (0.06, 1.48), (-0.5, 1.48)], 141)


def nave_side(g, f, L, seed, far_detail):
    bays = [3.4 + 4.5 * i for i in range(6)]
    holes = []
    for c in bays:
        holes += [("arch", c, 1.1, 6.4, 11.3), ("circ", c, 3.5, 0.62)]
    led = (1.45, 5.65, 12.8, 14.3, 15.4)
    masonry(g, f, 0.0, L, -0.3, 14.3, holes, seed, d0=-0.55, ledges=led, course=0.52)
    for i, c in enumerate(bays):
        dt = 2 if i < 3 else 1
        arch_frame(g, f, c, 1.1, 6.4, 11.3, seed + 10 + i, ledges=led, detail=dt)
        circ_frame(g, f, c, 3.5, 0.62, seed + 30 + i, ledges=led, detail=dt, n=16 if dt > 1 else 10)
    mould(g, f, -0.1, L + 0.1, [(-0.5, 5.45), (0.1, 5.45), (0.14, 5.55), (0.1, 5.65), (-0.5, 5.65)], seed + 50)
    mould(g, f, -0.1, L + 0.1, [(-0.5, 1.3), (0.12, 1.3), (0.12, 1.4), (0.06, 1.48), (-0.5, 1.48)], seed + 51)
    mould(g, f, -0.1, L + 0.1, cornice_prof(14.3, 0.0, 1.0), seed + 52, ledges=())
    masonry(g, f, 0.0, L, 15.3, 16.3, [], seed + 53, d0=-0.55, course=0.5, ledges=(15.3,))
    mould(g, f, -0.1, L + 0.1, [(-0.6, 16.3), (0.1, 16.3), (0.14, 16.36), (0.1, 16.45), (-0.6, 16.45)], seed + 54)
    for x in np.arange(2.0, L, 4.5):                                                  # pilaster strips between the bays
        pass


def east_end(g):
    f = st.Face((XE, YC, 0.0), (1, 0, 0))
    ws = [("arch", -5.8, 1.1, 6.4, 11.3), ("arch", 0.0, 1.6, 5.8, 11.6), ("arch", 5.8, 1.1, 6.4, 11.3), ("circ", -2.9, 3.5, 0.62), ("circ", 2.9, 3.5, 0.62), ("circ", -5.8, 3.5, 0.62), ("circ", 5.8, 3.5, 0.62)]
    led = (1.45, 5.65, 12.8, 14.3, 15.4)
    masonry(g, f, -HN, HN, -0.3, 14.3, ws, 200, d0=-0.55, ledges=led)
    for i, h in enumerate(ws):
        if h[0] == "arch":
            arch_frame(g, f, h[1], h[2], h[3], h[4], 210 + i, ledges=led, detail=2 if i == 1 else 1, band=0.5 if i == 1 else 0.42)
        else:
            circ_frame(g, f, h[1], h[2], h[3], 220 + i, ledges=led, detail=1, n=12)
    mould(g, f, -HN - 0.1, HN + 0.1, [(-0.5, 5.45), (0.1, 5.45), (0.14, 5.55), (0.1, 5.65), (-0.5, 5.65)], 230)
    mould(g, f, -HN - 0.1, HN + 0.1, [(-0.5, 1.3), (0.12, 1.3), (0.12, 1.4), (0.06, 1.48), (-0.5, 1.48)], 231)
    mould(g, f, -HN - 0.1, HN + 0.1, cornice_prof(14.3, 0.0, 1.0), 232)
    masonry(g, f, -HN, HN, 15.3, 16.3, [], 233, d0=-0.55, ledges=(15.3,))
    mould(g, f, -HN - 0.1, HN + 0.1, [(-0.6, 16.3), (0.1, 16.3), (0.14, 16.36), (0.1, 16.45), (-0.6, 16.45)], 234)


def roof(g):
    """Slate roof inside the parapets: two slopes and a hip at the east end."""
    al = math.radians(22.0)
    c, s = math.cos(al), math.sin(al)
    run = HN - 0.7
    ln = run / c
    ze = 16.1
    x0, x1 = XN, XE - 0.7
    fS = st.Face((x0, YC - run, ze), (0, -s, c), (0, c, s))
    fN = st.Face((x1, YC + run, ze), (0, s, c), (0, -c, s))
    fE = st.Face((x1, YC - run, ze), (s, 0, c), (-c, 0, s))
    kw = dict(soot=0.5, gauge=0.4, width=0.62)
    st.slates(g, fS, 0.0, x1 - x0, ln, seed=301, hip=(0, run), **kw)
    st.slates(g, fN, 0.0, x1 - x0, ln, seed=302, hip=(run, 0), **kw)
    st.slates(g, fE, 0.0, 2 * run, ln, seed=303, hip=(run, run), **kw)
    rid = [(x0, YC, ze + run * math.tan(al)), (x1 - run, YC, ze + run * math.tan(al))]
    g.tube(rid, 0.12, "slate", (0.05, 0.05, 0.055), 8, 0.5)
    for (pa, pb) in (((x1 - run, YC, ze + run * math.tan(al)), (x1, YC - run, ze)), ((x1 - run, YC, ze + run * math.tan(al)), (x1, YC + run, ze))):
        g.tube([pa, pb], 0.1, "slate", (0.05, 0.05, 0.055), 8, 0.5)


# ---------------------------------------------------------------------------------------------------- the tower
def pier_plan(ef, ain, aout, rho, sgn):
    """Plan of a front corner buttress: flat front, a concave quarter-round scoop on the inner flank (e east of the wall, a towards the corner)."""
    pts = [(0.45, ain - rho), (ef + rho, ain - rho)]
    for ph in np.linspace(0, math.pi / 2, 8)[1:]:
        pts.append((ef + rho - rho * math.cos(ph), ain - rho + rho * math.sin(ph)))
    pts += [(ef, aout), (0.45, aout)]
    return [(XN + e, YT - sgn * a) for e, a in pts]


def pier(g, plan, z0, z1, seed, ledges=()):
    rng = np.random.default_rng(seed)
    plan = np.array(plan + [plan[0]], float)
    cen = plan[:-1].mean(0)
    nc = max(2, int(round((z1 - z0) / 0.55)))
    zs = np.linspace(z0, z1, nc + 1)
    v = cen - plan
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    rows, zr = [], []
    for j, z in enumerate(zs):
        for dz, ins in (((0.0, 0.0),) if j in (0, len(zs) - 1) else ((-0.012, 0.0), (0.0, 0.016), (0.012, 0.0))):
            rows.append(plan + v * ins)
            zr.append(z + dz)
    Pm = np.stack([np.concatenate([r, np.full((len(r), 1), zz)], 1) for r, zz in zip(rows, zr)])
    per = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(plan, axis=0), axis=1))])
    a = np.broadcast_to(per[None], Pm.shape[:2])
    zz = np.broadcast_to(np.array(zr)[:, None], Pm.shape[:2])
    course = np.floor((zz - z0) / ((z1 - z0) / nc + 1e-9)) * 0.37
    col = ST[None, None] * np.exp(0.07 * (st.vn(a * 0.9 + course, zz * 0.9, seed) - 0.5) * 2)[..., None]
    g.grid(Pm, "stone", col, soot(a + 3.0 * seed, zz, seed, ledges, 1.0))


def tower(g):
    rng = np.random.default_rng(400)
    # four faces, a runs along the face centred on the tower
    faces = {"W": st.Face((XN, YT, 0.0), (-1, 0, 0)), "S": st.Face((XT, YT - HT, 0.0), (0, -1, 0)), "N": st.Face((XT, YT + HT, 0.0), (0, 1, 0)), "E": st.Face((XT + HT, YT, 0.0), (1, 0, 0))}
    led = (22.5, 27.4, 31.0, 39.4)
    for nm, f in faces.items():
        sd = 410 + ord(nm)
        zlow = 16.4 if nm == "W" else 14.0
        recess = ("arch", 0.0, 2.7, 17.2, 24.0)
        win = ("arch", 0.0, 1.2, 19.5, 23.6)
        belf = ("arch", 0.0, 2.0, 32.8, 36.6)
        if nm == "W":
            masonry(g, f, -HT, HT, zlow, 27.4, [recess], sd, d0=-0.55, ledges=led, course=0.55)
            masonry(g, f.sub(0, 0, -0.4), -HT, HT, 17.2, 27.0, [win], sd + 1, d0=-0.3, d1=0.0, only=recess, ledges=(24.0,), k=1.0, shel=lambda a, z: 0.15)
            vouss(g, f, 0.0, 24.0, 2.7 - 0.01, 3.2, 0.0, math.pi, 13, sd + 2, -0.5, 0.1, key=True, ledges=led)
            ff = f.sub(0, 0, -0.4)
            arch_frame(g, ff, 0.0, 1.2, 19.5, 23.6, sd + 3, ledges=(24.0,), d0=-0.3, d1=0.08, back=-0.45)
            jam = []
            z = 17.2
            while z < 24.0:
                h = min(rng.uniform(0.5, 0.7), 24.0 - z)
                jam += [(-2.7 - 0.5, -2.7 + 0.01, z + 0.006, z + h - 0.006), (2.7 - 0.01, 2.7 + 0.5, z + 0.006, z + h - 0.006)]
                z += h
            rects2(g, f, np.array(jam), -0.5, 0.1, sd, None, led)
            reveal(g, f, arch_path(0.0, 2.7, 17.2, 24.0), -0.4, 0.0, sd, glass=False, plug=False)
        else:
            masonry(g, f, -HT, HT, zlow, 27.4, [win], sd, d0=-0.55, ledges=led, course=0.55)
            arch_frame(g, f, 0.0, 1.2, 19.5, 23.6, sd + 3, ledges=led, band=0.45)
        # clock stage
        masonry(g, f, -HT, HT, 27.4, 31.0, [], sd + 4, d0=-0.55, ledges=(27.4, 31.0), course=0.5, k=1.3)
        # belfry stage with its great louvred arch between pilasters
        masonry(g, f, -HT, HT, 31.0, 39.4, [belf], sd + 5, d0=-0.55, ledges=(31.0, 39.4), course=0.55)
        arch_frame(g, f, 0.0, 2.0, 32.8, 36.6, sd + 6, band=0.5, ledges=(31.0, 39.4), glaze=False, back=-0.7)
        back = -0.7
        sl = []
        q = 33.0
        while q < 38.2:
            hw = hspan(belf, q, q + 0.01)
            if hw:
                sl.append((hw[0] + 0.05, hw[1] - 0.05, q))
            q += 0.3
        for a0, a1, q in sl:
            g.extrude(f, [(back + 0.05, q), (back + 0.34, q + 0.1), (back + 0.34, q + 0.16), (back + 0.05, q + 0.06)], a0, a1, "timber", (0.04, 0.036, 0.03), 0.6)
        pil = []
        for sx in (-1, 1):
            pil.append((sx * 3.8 - 0.35, sx * 3.8 + 0.35, 31.4, 39.0, -0.1, 0.16))
        g.box(f, pil, "stone", ST, 0.02, 0.45)
        g.box(f, [(sx * 3.8 - 0.5, sx * 3.8 + 0.5, 38.8, 39.1, -0.1, 0.24) for sx in (-1, 1)] + [(sx * 3.8 - 0.5, sx * 3.8 + 0.5, 31.1, 31.5, -0.1, 0.24) for sx in (-1, 1)], "stone", ST * 1.03, 0.02, 0.4)
        # string courses and the main cornice
        mould(g, f, -HT - 0.9, HT + 0.9, [(-0.5, 27.4), (0.16, 27.4), (0.2, 27.5), (0.16, 27.6), (-0.5, 27.6)], sd + 7, ledges=())
        mould(g, f, -HT - 0.9, HT + 0.9, [(-0.5, 31.0), (0.14, 31.0), (0.14, 31.12), (-0.5, 31.12)], sd + 8)
        mould(g, f, -HT - 1.0, HT + 1.0, cornice_prof(39.4, 0.0, 1.9), sd + 9)
    # concave-sided buttresses at the two front corners, in two stages
    for sgn in (1, -1):
        ya, yb = sorted((YT - sgn * 6.5, YT - sgn * 3.7))
        pier(g, pier_plan(-0.55, 3.9, 6.35, 0.5, sgn), 16.3, 22.5, 450 + sgn)
        wbox(g, [(XN - 0.7, XN + 0.5, ya, yb, 22.5, 22.78)], ST * 1.05, 0.2, 0.025)
        pier(g, pier_plan(-0.25, 4.7, 6.35, 0.4, sgn), 22.78, 27.0, 460 + sgn)
        ya, yb = sorted((YT - sgn * 6.5, YT - sgn * 4.5))
        wbox(g, [(XN - 0.5, XN + 0.5, ya, yb, 27.0, 27.3)], ST * 1.05, 0.15, 0.025)
        lathe(g, XN + 0.0, YT - sgn * 5.55, [(0.0, 27.3), (0.3, 27.35), (0.36, 27.5), (0.4, 27.72), (0.36, 27.95), (0.3, 28.1), (0.0, 28.15)], 24, 470 + sgn)
    # top platform and the plain attic under the spire
    wbox(g, [(XN - 1.0, XT + HT + 1.0, YT - HT - 1.0, YT + HT + 1.0, 40.8 - 0.1, 40.8 + 0.0)], ST * 0.9, 0.3, 0.02)
    h = SR + 0.5
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = XT + sx * 5.8, YT + sy * 5.8
            wbox(g, [(cx - 0.55, cx + 0.55, cy - 0.55, cy + 0.55, 40.8, 41.45)], ST * 1.02, 0.35, 0.03)
            lathe(g, cx, cy, [(0.48, 41.45), (0.42, 41.5), (0.36, 41.9), (0.31, 42.8), (0.36, 43.0), (0.31, 43.12), (0.44, 43.3), (0.48, 43.55), (0.42, 43.85), (0.22, 44.1), (0.0, 44.2)], 16, 520 + sx * 3 + sy)
    for kk in range(4):
        ang = kk * math.pi / 2
        nh = (math.cos(ang), math.sin(ang), 0.0)
        fa = st.Face((XT + nh[0] * h, YT + nh[1] * h, 0.0), nh)
        masonry(g, fa, -h, h, 40.8, 43.1, [], 480 + kk, d0=-0.5, ledges=(40.8, 43.1), course=0.5)
        mould(g, fa, -h - 0.35, h + 0.35, [(-0.5, 43.05), (0.2, 43.05), (0.24, 43.2), (0.36, 43.25), (0.36, 43.5), (0.2, 43.6), (-0.5, 43.6)], 490 + kk)
    wbox(g, [(XT - h, XT + h, YT - h, YT + h, 43.0, 43.58)], ST * 0.8, 0.5, 0.02)
    # clock dials (west and south), lit from behind
    dial(g, faces["W"], 0.0, 29.2)
    dial(g, faces["S"], 0.0, 29.2)


def dial(g, f, a, z, R=1.4):
    n = 56
    t = np.linspace(0, 2 * math.pi, n + 1)
    ring = lambda r, d: f.P(a + r * np.cos(t), z + r * np.sin(t), d)
    g.grid(np.stack([ring(R + 0.28, 0.0), ring(R + 0.28, 0.17), ring(R + 0.12, 0.2), ring(R, 0.17), ring(R, 0.06)], 0), "paint", GILT, 0.3)
    g.add(ring(R, 0.06)[:-1], [list(range(n))], "glow", (1.0, 0.72, 0.4), 0.0)
    for h in range(12):
        ang = h * math.pi / 6
        r0, r1 = (R - 0.34, R - 0.08) if h % 3 == 0 else (R - 0.22, R - 0.08)
        bar2d(g, f, (a + r0 * math.sin(ang), z + r0 * math.cos(ang)), (a + r1 * math.sin(ang), z + r1 * math.cos(ang)), 0.1 if h % 3 == 0 else 0.055, 0.1 if h % 3 == 0 else 0.055, 0.06, 0.11, "paint", BLACK)
    for ang, ln, wd in ((math.radians(-58), 0.8, 0.15), (math.radians(125), 1.15, 0.1)):
        bar2d(g, f, (a, z), (a + ln * math.sin(ang), z + ln * math.cos(ang)), wd, wd * 0.4, 0.11, 0.16, "paint", BLACK)
    lathe_hub = [f.P(a + 0.1 * math.cos(u), z + 0.1 * math.sin(u), 0.16) for u in t[:-1]]
    g.add(np.array(lathe_hub), [list(range(n))], "paint", BLACK, 0.0)


# ---------------------------------------------------------------------------------------------------- the spire
def tri_masonry(g, P0, P1, P2, axis, seed, course=0.55, d0=-0.4, top=0.5, ledges=(), k=1.0, r=0.016):
    """Coursed stone on the triangle P0 P1 (horizontal base) P2 (apex), facing away from `axis`."""
    P0, P1, P2, axis = (np.array(v, float) for v in (P0, P1, P2, axis))
    A = (P1 - P0) / np.linalg.norm(P1 - P0)
    U = (P2 - P0) - ((P2 - P0) @ A) * A
    U /= np.linalg.norm(U)
    Nn = np.cross(A, U)
    mid = (P0 + P1 + P2) / 3
    if Nn @ (mid - axis) < 0:
        Nn = -Nn
    f = st.Face(P0, Nn, U)
    loc = lambda p: ((p - P0) @ f.A, (p - P0) @ f.U)
    (a0, _), (a1, _), (aD, zD) = loc(P0), loc(P1), loc(P2)

    def edge(q):
        t = np.clip(q / zD, 0, 1)
        return a0 + (aD - a0) * t, a1 + (aD - a1) * t
    lo = lambda q: min(edge(q))
    hi = lambda q: max(edge(q))
    z0w = P0[2]
    zw = lambda q: z0w + U[2] * np.asarray(q)
    masonry(g, f, min(a0, a1), max(a0, a1), 0.0, zD - top, seed=seed, course=course, d0=d0, lo=lo, hi=hi, ledges=ledges, k=k, zw=zw, blen=(0.7, 1.3), r=r, jit=0.003)


def spire(g):
    rng = np.random.default_rng(600)
    ax = np.array([XT, YT, 0.0])
    R = SR / math.cos(math.pi / 8)
    apex = np.array([XT, YT, ZB + SH])
    V = [np.array([XT + R * math.cos(math.pi / 8 + i * math.pi / 4), YT + R * math.sin(math.pi / 8 + i * math.pi / 4), ZB]) for i in range(8)]
    for kf in range(8):
        tri_masonry(g, V[kf], V[(kf + 1) % 8], apex - np.array([0, 0, 1.0]) * 0.0, ax, 700 + kf, ledges=(ZB + 8, ZB + 14))
    # broaches at the four corners of the square the octagon stands on
    hb = 5.0
    for kf in range(0, 8, 2):
        ang = (kf + 1) * math.pi / 4
        nh = np.array([math.cos(ang), math.sin(ang), 0.0])
        C = np.array([XT, YT, ZB]) + nh * SR * math.sqrt(2)
        D = np.array([XT, YT, ZB + hb]) + nh * SR * (1 - hb / SH)
        for vv in (V[kf], V[(kf + 1) % 8]):
            tri_masonry(g, C, vv, D, ax, 720 + kf, course=0.5, top=0.2, d0=-0.5)
        g.tube([C, D], 0.13, "stone", ST * 1.02, 8, 0.4)
        wbox(g, [(C[0] - 0.4, C[0] + 0.4, C[1] - 0.4, C[1] + 0.4, ZB, ZB + 0.3)], ST, 0.3, 0.03)
    # hip ribs along the eight edges
    for i in range(8):
        pts = [V[i] + (apex - V[i]) * t for t in np.linspace(0, 0.985, 9)]
        g.tube(pts, np.linspace(0.15, 0.07, 9), "stone", ST * 1.04, 8, 0.3)
    # a platform ring and string courses on the spire
    for h in (0.0, 0.34, 0.66):
        rr = SR * (1 - h) * 1.0 / math.cos(math.pi / 8)
        pts = [np.array([XT + rr * math.cos(math.pi / 8 + i * math.pi / 4 + math.pi / 8 * 0), YT + rr * math.sin(math.pi / 8 + i * math.pi / 4), ZB + h * SH + 0.12]) for i in range(9)]
        g.tube(pts, 0.1 if h else 0.16, "stone", ST * 1.06, 8, 0.35)
    # lucarnes on the four cardinal faces, two heights
    for kf in (1, 3, 5, 7):
        ang = (kf + 1) * math.pi / 4
        nh = np.array([math.cos(ang), math.sin(ang), 0.0])
        for hfrac, sc in ((0.3, 1.0), (0.6, 0.8)):
            zz = ZB + hfrac * SH
            O = np.array([XT, YT, zz]) + nh * SR * (1 - hfrac)
            fv = st.Face(O, nh, (0, 0, 1))
            w = 0.42 * sc
            g.box(fv, [(-w - 0.12, w + 0.12, 0.0, 1.5 * sc, -0.9, 0.3 * sc + 0.2), (-w - 0.2, w + 0.2, -0.1, 0.1, -0.9, 0.38)], "stone", ST * 1.04, 0.025, 0.3)
            g.box(fv, [(-w + 0.04, w - 0.04, 0.2, 1.3 * sc, 0.3 * sc + 0.19, 0.3 * sc + 0.23)], "stone", ST * 0.06, 0.005, 1.0)
            g.box(fv, [(-w + 0.04, w - 0.04, 0.3 + 0.22 * j * sc, 0.3 + 0.22 * j * sc + 0.07, 0.3 * sc + 0.2, 0.3 * sc + 0.28) for j in range(4)], "timber", (0.04, 0.036, 0.03), 0.008, 0.7)
            ztop = 1.5 * sc
            Vp = fv.P([-w - 0.16, w + 0.16, 0.0, -w - 0.16, w + 0.16, 0.0], [ztop, ztop, ztop + 0.7 * sc, ztop, ztop, ztop + 0.7 * sc], [0.3 * sc + 0.2, 0.3 * sc + 0.2, 0.3 * sc + 0.2, -0.9, -0.9, -0.9])
            g.add(Vp, [(0, 1, 2)], "stone", ST * 1.05, 0.35)
            g.add(Vp, [(0, 2, 5, 3), (1, 4, 5, 2)], "slate", st.SLATE, 0.4)
    # finial: ball, shaft, weathervane
    top = ZB + SH - 0.4
    lathe(g, XT, YT, [(0.0, top), (0.3, top + 0.02), (0.36, top + 0.2), (0.42, top + 0.55), (0.36, top + 0.9), (0.3, top + 1.1), (0.0, top + 1.15)], 20, 777)
    g.tube([(XT, YT, top + 1.1), (XT, YT, top + 2.9)], 0.045, "iron", IRON, 8)
    g.tube([(XT - 0.0, YT - 0.9, top + 2.3), (XT, YT + 0.9, top + 2.3)], 0.03, "iron", IRON, 6)
    g.tube([(XT - 0.9, YT, top + 2.45), (XT + 0.9, YT, top + 2.45)], 0.03, "iron", IRON, 6)
    g.tube([(XT - 0.8, YT + 0.0, top + 2.9), (XT + 0.55, YT + 0.0, top + 2.9), (XT + 0.8, YT, top + 3.05)], 0.02, "iron", IRON, 6)


# ---------------------------------------------------------------------------------------------------- haze round the spire
def haze(col):
    """The spire stands above the street's fog box (top at 46 m): a thicker haze box over the church so the stone fades into it going up."""
    m = bpy.data.materials.get("MAT_wc2_church_fog")
    if m is None:
        m = bpy.data.materials.new("MAT_wc2_church_fog")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out, vol, tc, sep, mr, mu = (nt.nodes.new(k) for k in ("ShaderNodeOutputMaterial", "ShaderNodeVolumeScatter", "ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeMapRange", "ShaderNodeMath"))
        vol.inputs["Color"].default_value, vol.inputs["Anisotropy"].default_value = (0.82, 0.86, 0.9, 1), 0.45
        mr.inputs[3].default_value, mr.inputs[4].default_value = 0.25, 2.6
        mu.operation = "MULTIPLY"
        mu.inputs[1].default_value = 0.0105
        nt.links.new(tc.outputs["Generated"], sep.inputs[0])
        nt.links.new(sep.outputs["Z"], mr.inputs[0])
        nt.links.new(mr.outputs[0], mu.inputs[0])
        nt.links.new(mu.outputs[0], vol.inputs["Density"])
        nt.links.new(vol.outputs[0], out.inputs["Volume"])
    me = bpy.data.meshes.new(P + "FogCap")
    a, b, c, d, e0, e1 = 60.0, 116.0, 54.0, 114.0, 44.0, 90.0
    me.from_pydata([(a, c, e0), (b, c, e0), (b, d, e0), (a, d, e0), (a, c, e1), (b, c, e1), (b, d, e1), (a, d, e1)], [], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    me.materials.append(m)
    ob = bpy.data.objects.new(P + "FogCap", me)
    ob.display_type = "WIRE"
    col.objects.link(ob)


# ---------------------------------------------------------------------------------------------------- build
def build(col, spec):
    names = {}

    def mk(name, seed):
        g = st.Geo(seed)
        names[name] = g
        return g
    gs = mk("Steps", 1)
    steps_and_podium(gs, gs)
    gp = mk("Portico", 2)
    columns_and_entablature(gp)
    gi = mk("PorticoInside", 3)
    portico_interior(gi)
    gw = mk("FrontWall", 4)
    front_wall(gw)
    gt = mk("Tower", 5)
    tower(gt)
    gn = mk("NaveSouth", 6)
    nave_side(gn, st.Face((XN, YC - HN, 0.0), (0, -1, 0)), XE - XN, 300, True)
    gm = mk("NaveNorth", 7)
    nave_side(gm, st.Face((XE, YC + HN, 0.0), (0, 1, 0)), XE - XN, 350, True)
    ge = mk("EastEnd", 8)
    east_end(ge)
    gr = mk("Roof", 9)
    roof(gr)
    gsp = mk("Spire", 10)
    spire(gsp)
    haze(col)
    LIGHTS[:] = LIGHTS0
    for i, sg in enumerate((1, -1)):
        o, li = st.gas_lamp(col, P + f"StepLamp{i}", 76.4, YC - sg * 3.8, 2.39, 0.0, 2.6, True, 150.0)
        LIGHTS.extend(li)
        names[f"Lamp{i}"] = None
    from setkit import mats
    glass = mats.plain("MAT_wc2_church_glass", (0.020, 0.027, 0.031), 0.13, 0.0)
    nt = glass.node_tree
    if "pane_tilt" not in nt.nodes:                                 # crown glass: no two panes lie quite flat, so each takes a different piece of the sky
        geo, vor, bump = (nt.nodes.new("ShaderNode" + k) for k in ("NewGeometry", "TexVoronoi", "Bump"))
        vor.name, vor.feature = "pane_tilt", "SMOOTH_F1"
        vor.inputs["Scale"].default_value = 2.4
        bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 0.55, 0.05
        nt.links.new(geo.outputs["Position"], vor.inputs["Vector"])
        nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
    stone = bpy.data.materials.get("MAT_wc2_church_stone")
    if stone is None:                                               # the street's stone with its noise stretched up the wall: rain streaks, not clouds
        stone = st.mat("stone").copy()
        stone.name = "MAT_wc2_church_stone"
        for nd in stone.node_tree.nodes:
            if nd.type == "MAPPING":
                nd.inputs["Scale"].default_value = (1.0, 1.0, 0.22)
    for name, g in names.items():
        if g is None:
            continue
        ob = g.obj(col, P + name)
        for slot in ob.material_slots:
            if slot.material and slot.material.name == "MAT_st_glass":
                slot.material = glass
            elif slot.material and slot.material.name == "MAT_st_stone":
                slot.material = stone
