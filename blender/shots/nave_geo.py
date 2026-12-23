from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
import math
from typing import Final, final

from common import bl
from common.kinds import F64, Ints, Row

import bpy
import numpy as np

type Faces = Ints | Sequence[Sequence[int]]
# (height, radius) of a turned piece, (across, out) of a moulding
type Profile = Sequence[tuple[float, float]]
# a plane: a point of it and its normal
type Cut = tuple[Row, Row]

TAU: Final[float] = 2 * math.pi

# ---------------------------------------------------------------- noise for the chisel (numpy, values 0..1)
def _h(i: Ints, j: Ints, k: Ints, s: int) -> F64:
    n = (i * 73856093 ^ j * 19349663 ^ k * 83492791 ^ (s * 2654435761 & 0x7FFFFFFF)) & 0x7FFFFFFF
    n = (n ^ (n >> 13)) * 1274126177 & 0x7FFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0

def vnoise(p: F64, s: int = 0) -> F64:
    ps = np.asarray(p, float)
    i_all = np.floor(ps).astype(np.int64)
    f = ps - i_all
    f = f * f * (3 - 2 * f)
    i, j, k = i_all[..., 0], i_all[..., 1], i_all[..., 2]
    r: F64 = np.zeros(i.shape)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                r = r + _h(i + a, j + b, k + c, s) * (f[..., 0] if a else 1 - f[..., 0]) * (
                    f[..., 1] if b else 1 - f[..., 1]
                ) * (f[..., 2] if c else 1 - f[..., 2])
    return r

def fnoise(p: F64, s: int = 0, o: int = 3, g: float = 0.5) -> F64:
    ps = np.asarray(p, float)
    r: F64 = np.zeros(ps.shape[:-1])
    a = 1.0
    t = 0.0
    for q in range(o):
        r = r + a * vnoise(ps * 2**q + q * 17.3, s + q)
        t += a
        a *= g
    return r / t

def sm(a: float, b: float, x: F64) -> F64:
    u: F64 = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)

# ---------------------------------------------------------------- mesh with memory
@final
class Mesh:
    def __init__(self, seed: int = 0) -> None:
        self.verts: list[F64] = []
        self.faces: list[Ints | list[Ints]] = []
        self.mats: list[Ints] = []
        self.uvs: list[F64] = []
        self.marks_a: list[F64] = []
        self.marks_b: list[F64] = []
        self.stones: list[F64] = []
        self.grains: list[F64] = []
        self.n: int = 0
        self.r: np.random.Generator = np.random.default_rng(seed)

    def add(
        self,
        v: F64 | Sequence[Row],
        fs: Faces,
        m: int | Ints = 0,
        uv: str | F64 | Sequence[tuple[float, float]] = "box",
        jd: float | F64 = 9.0,
        cv: float | F64 = 0.0,
        ed: float | F64 = 0.0,
        dl: float | F64 = 9.0,
        ch: float | F64 = 0.0,
        bid: float | F64 | None = None,
        g: float | F64 = 0.0,
        h0: float = 0.0,
    ) -> Mesh:
        """v (n,3), fs list of faces or (m,4) array; m number or one per face. uv: 'box', 'cyl' or (n,2) per vertex;
        h0: height over the sea of the origin"""
        vs = np.asarray(v, float).reshape(-1, 3)
        n = len(vs)

        def f(x: float | F64) -> F64:
            return np.broadcast_to(np.asarray(x, float), (n,))

        self.verts.append(vs)
        self.marks_a.append(np.stack([f(jd), f(cv), f(ed)], 1))
        self.marks_b.append(np.stack([f(dl), f(vs[:, 2] + h0), f(ch)], 1))
        self.grains.append(f(g))
        nf = len(fs)
        self.mats.append(np.broadcast_to(np.asarray(m, np.int32), (nf,)).copy())
        b = self.r.random() if bid is None else bid
        self.stones.append(np.broadcast_to(np.asarray(b, float), (nf,)).copy())
        self.faces.append(fs + self.n if isinstance(fs, np.ndarray) else [np.asarray(x) + self.n for x in fs])
        self.uvs.append(corner_uv(vs, fs, uv))
        self.n += n
        return self

    def mesh(
        self,
        name: str,
        mats: Sequence[bpy.types.Material],
        angle: int = 34,
        g: str | None = None,
        lines: str | None = None,
    ) -> bpy.types.Mesh:
        vs = np.concatenate(self.verts)
        corners: list[Ints] = []
        sizes: list[Ints] = []
        for f in self.faces:
            if isinstance(f, np.ndarray):
                corners.append(f.ravel())
                sizes.append(np.full(len(f), f.shape[1]))
            else:
                corners += f
                sizes.append(np.array([len(x) for x in f]))
        ls = np.concatenate(corners).astype(np.int32)
        ss = np.concatenate(sizes).astype(np.int32)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(vs))
        bl.fill(me.vertices, "co", vs.astype("f4").ravel())
        me.loops.add(len(ls))
        bl.fill(me.loops, "vertex_index", ls)
        me.polygons.add(len(ss))
        bl.fill(me.polygons, "loop_start", np.r_[0, np.cumsum(ss)[:-1]].astype(np.int32))
        for m in mats:
            me.materials.append(m)
        bl.fill(me.polygons, "material_index", np.concatenate(self.mats).astype(np.int32))
        bl.fill(me.polygons, "use_smooth", np.ones(len(ss), bool))
        bl.fill(bl.uv(me, "UV"), "uv", np.concatenate(self.uvs).astype("f4").ravel())
        for k, a in (("A", self.marks_a), ("B", self.marks_b)):
            bl.fill(bl.layer(me, k, "FLOAT_VECTOR", "POINT").data, "vector", np.concatenate(a).astype("f4").ravel())
        bl.fill(bl.layer(me, "bid", "FLOAT", "FACE").data, "value", np.concatenate(self.stones).astype("f4"))
        if g:
            bl.fill(bl.layer(me, g, "FLOAT", "POINT").data, "value", np.concatenate(self.grains).astype("f4"))
        me.update(calc_edges=True)
        _ = me.validate()
        me.set_sharp_from_angle(angle=math.radians(angle))
        if lines:
            me["lines"] = lines
        return me

def corner_uv(vs: F64, fs: Faces, uv: str | F64 | Sequence[tuple[float, float]] = "box") -> F64:
    """per corner, metres"""
    if not isinstance(fs, np.ndarray):
        if isinstance(uv, str):
            return np.concatenate([corner_uv(vs, np.asarray(f)[None], uv) for f in fs]) if len(fs) else np.zeros((0, 2))
        return np.concatenate([np.asarray(uv, float)[np.asarray(f)] for f in fs])
    if not isinstance(uv, str):
        return np.asarray(uv, float)[fs].reshape(-1, 2)
    p: F64 = vs[fs]  # (faces, corners, 3)
    if uv == "cyl":
        a: F64 = np.arctan2(p[..., 1], p[..., 0])
        a = a[:, :1] + (a - a[:, :1] + math.pi) % TAU - math.pi
        r = np.hypot(p[..., 0], p[..., 1]).max(1, keepdims=True)
        d = np.abs(p[..., 2].max(1) - p[..., 2].min(1)) < 0.25 * (
            np.hypot(p[..., 0], p[..., 1]).max(1) - np.hypot(p[..., 0], p[..., 1]).min(1)
        )
        u = np.stack([a * np.maximum(r, 0.2), p[..., 2]], -1)
        return np.where(d[:, None, None], p[..., :2], u).reshape(-1, 2)
    n = (
        np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        if p.shape[1] == 3
        else np.cross(p[:, 2] - p[:, 0], p[:, 3 if p.shape[1] > 3 else 1] - p[:, 1])
    )
    k = np.abs(n).argmax(1)
    return np.where(
        (k == 0)[:, None, None], p[..., [1, 2]], np.where((k == 1)[:, None, None], p[..., [0, 2]], p[..., [0, 1]])
    ).reshape(-1, 2)

def quads(nr: int, n: int, closed: bool = True) -> Ints:
    """faces between nr rings of n points"""
    i = np.arange(nr - 1)[:, None]
    k = np.arange(n if closed else n - 1)[None]
    q = (k + 1) % n
    return np.stack([i * n + k, i * n + q, (i + 1) * n + q, (i + 1) * n + k], -1).reshape(-1, 4)

# ---------------------------------------------------------------- the pieces
# one flute: fillet, arris, hollow, arris
FL: Final[F64] = np.array(
    [
        0,
        0.055,
        0.105,
        0.128,
        0.145,
        0.165,
        0.20,
        0.26,
        0.34,
        0.42,
        0.5,
        0.58,
        0.66,
        0.74,
        0.80,
        0.835,
        0.855,
        0.872,
        0.895,
        0.945,
    ]
)

def flute(s: F64) -> F64:
    x = np.clip((s - 0.5) / 0.36, -1, 1)
    return np.where((s > 0.138) & (s < 0.862), np.sqrt(np.maximum(0, 1 - x * x)), 0.0)

def courses(r: np.random.Generator, z0: float, z1: float, h: float = 2.05) -> F64:
    n = max(1, round((z1 - z0) / h))
    w = r.uniform(0.84, 1.16, n)
    return z0 + np.r_[0, np.cumsum(w / w.sum())] * (z1 - z0)

def shaft(
    m: Mesh,
    z0: float,
    z1: float,
    r0: float,
    r1: float,
    n: int = 16,
    depth: float = 0.105,
    end: float = 0.55,
    h: float = 2.05,
    seed: int = 0,
    seg: int = 4,
    mat: int = 0,
    chip: float = 1.0,
    sink: float = 0.017,
    step: float = 0.36,
) -> F64:
    """fluted shaft of drums. every drum is seg stones; the upright joints lie in the hollows, never behind a stroke
    of gold. returns the heights of the joints"""
    r = np.random.default_rng(seed)
    j_all = courses(r, z0, z1, h)
    th = ((np.arange(n)[:, None] + FL[None] - 0.5) * TAU / n).ravel()
    s_ = np.tile(FL, n)
    fl = np.repeat(np.arange(n), len(FL))
    d = flute(s_)
    ed0 = np.exp(-(((np.minimum(s_, 1 - s_) - 0.137) / 0.030) ** 2))
    na = len(th)
    for c in range(len(j_all) - 1):
        a, b = j_all[c], j_all[c + 1]
        ls = float(b - a)
        e_ = np.array([0, 0.006, 0.016, 0.028, 0.055, 0.11, 0.20])
        e_ = e_[e_ < ls * 0.4]
        last = float(e_[-1])
        mid = np.linspace(last, ls - last, max(2, int((ls - 2 * last) / step) + 1))[1:-1]
        zz: F64 = np.r_[e_, mid, (ls - e_)[::-1]]
        g = np.array(
            [
                sink * (1 - min(1, min(q, ls - q) / 0.020)) ** 1.0 + 0.004 * (1 - min(1, min(q, ls - q) / 0.05)) ** 2
                for q in zz
            ]
        )
        zs = np.repeat((a + zz)[:, None], na, 1)
        q = np.minimum(zz, ls - zz)[:, None]
        rs = r0 + (r1 - r0) * (zs - z0) / (z1 - z0)
        ee = np.minimum(1, np.minimum(zs - z0, z1 - zs) / end)
        ee = np.sqrt(np.maximum(0, 1 - (1 - ee) ** 2))
        rot = r.normal(0, 0.0032)
        dx, dy = r.normal(0, 0.0045, 2)
        rho = r.normal(0, 0.005)
        t = th + rot
        ps = np.stack([np.cos(t) * np.ones_like(zs) * rs, np.sin(t) * np.ones_like(zs) * rs, zs], -1)
        n1 = fnoise(ps * [3.1, 3.1, 2.2], seed + 3, 3)
        n2 = fnoise(ps * [9.0, 9.0, 6.0], seed + 7, 2)
        big = fnoise(ps * [1.15, 1.15, 0.8], seed + 11, 2)
        ar = ed0[None] * np.ones_like(zs)
        nose = np.exp(-((q / 0.075) ** 2))
        c1 = ar * sm(0.56, 0.80, 0.7 * n1 + 0.3 * n2) * 0.050
        c2 = nose * sm(0.52, 0.78, 0.55 * n1 + 0.45 * n2) * 0.060 * (1 - 0.75 * d[None])
        c3 = np.exp(-((q / 0.34) ** 2)) * sm(0.70, 0.84, big) * 0.055 * (0.5 + 0.9 * n2) * (1 - 0.8 * d[None])
        ch = np.maximum(np.maximum(c1, c2), c3) * chip * np.minimum(1, ee * 2 + 0.2)
        r_ = rs * (1 - depth * d[None] * ee) + rho - g[:, None] - ch + (n2 - 0.5) * 0.004
        of = 2 if c % 2 else 1
        js = [(of + 4 * k) % n for k in range(4)] if seg == 4 else []
        jt: F64 = np.full(na, 9.0)
        for j in js:
            dt: F64 = np.abs((th - (j * TAU / n) + math.pi) % TAU - math.pi) * r0
            jt = np.minimum(jt, dt)
        vj = np.exp(-((jt / 0.013) ** 2)) * (0.012 if js else 0)
        r_ = r_ - vj[None]
        vs = np.stack([np.cos(t) * r_ + dx, np.sin(t) * r_ + dy, zs], -1)
        si = (np.searchsorted(np.sort(js), fl + (s_ >= 0.5), side="right") % 4) + 0 if js else np.zeros(na, int)
        bids = r.random(4)
        f = quads(len(zz), na)
        fi = np.tile(si, len(zz) - 1)
        u = th * r0
        us = np.stack([np.repeat(u[None], len(zz), 0), zs], -1).reshape(-1, 2)
        uvc = us[f]
        du = uvc[:, 1, 0] - uvc[:, 0, 0]
        bad = du < 0
        uvc[bad, 1, 0] += TAU * r0
        uvc[bad, 2, 0] += TAU * r0
        _ = m.add(
            v=vs.reshape(-1, 3),
            fs=f,
            m=mat,
            uv="box",
            jd=np.minimum(q * np.ones(na), jt[None]).ravel(),
            cv=(d[None] * ee).ravel(),
            ed=(ar * (1 - 0.0 * ee)).ravel(),
            dl=(z1 - zs).ravel(),
            ch=np.clip(ch / 0.02, 0, 1).ravel(),
            bid=bids[fi],
        )
        m.uvs[-1] = uvc.reshape(-1, 2)
    return j_all

def turned(
    ms: Mesh,
    p: Profile,
    m: int = 0,
    n: int = 96,
    seed: int = 0,
    seg: int = 0,
    chip: float = 1.0,
    dl: float = 0.0,
    rough: float = 0.004,
    h0: float = 0.0,
) -> Mesh:
    """turned moulding, profile [(z,r)..] from below; seg stones round about; the noses are chipped. dl: 0 = nothing
    drips here"""
    ps = np.asarray(p, float)
    d: F64 = np.r_[0, np.cumsum(np.hypot(*np.diff(ps, axis=0).T))]
    k = max(len(ps), int(d[-1] / 0.045))
    knots: F64 = np.r_[np.linspace(0, float(d[-1]), k), d]
    u = np.unique(knots)
    z = np.interp(u, d, ps[:, 0])
    r0 = np.interp(u, d, ps[:, 1])
    a = np.arange(n) * TAU / n
    rm = r0.max()
    zs = np.repeat(z[:, None], n, 1)
    rs = np.repeat(r0[:, None], n, 1)
    qs = np.stack([np.cos(a) * rs, np.sin(a) * rs, zs], -1)
    n1 = fnoise(qs * 3.4, seed + 1, 3)
    n2 = fnoise(qs * 10, seed + 5, 2)
    ex = sm(rm - 0.10, rm - 0.01, rs)
    jt: F64 = np.full(n, 9.0)
    for j in range(seg):
        t0 = (j + 0.5) * TAU / seg
        jt = np.minimum(jt, np.abs((a - t0 + math.pi) % TAU - math.pi) * rm)
    c = (
        ex * sm(0.60, 0.80, 0.65 * n1 + 0.35 * n2) * 0.045
        + np.exp(-((jt / 0.07) ** 2))[None] * sm(0.5, 0.75, 0.5 * n1 + 0.5 * n2) * 0.045
    ) * chip
    r2 = rs - c - np.exp(-((jt / 0.012) ** 2))[None] * (0.012 if seg else 0) + (n2 - 0.5) * rough
    vs = np.stack([np.cos(a) * r2, np.sin(a) * r2, zs], -1)
    f = quads(len(z), n)
    b = ms.r.random(max(1, seg))
    fi = np.tile(
        (np.floor((np.arange(n) + 0.5) / n * seg - 0.5).astype(int) % seg) if seg else np.zeros(n, int), len(z) - 1
    )
    lo = sm(rm - 0.02, rm - 0.16, rs) * sm(0, 0.05, np.interp(u, d, d))[:, None]
    _ = ms.add(
        v=vs.reshape(-1, 3),
        fs=f,
        m=m,
        uv="cyl",
        jd=np.repeat(jt[None], len(z), 0).ravel(),
        cv=(lo * 0.8).ravel(),
        ed=(ex * 0.6).ravel(),
        dl=dl if dl else (ps[:, 0].max() - zs).ravel() + 0.0,
        ch=np.clip(c / 0.02, 0, 1).ravel(),
        bid=b[fi],
        h0=h0,
    )
    return ms

def torus(z0: float, z1: float, r: float, b: float, n: int = 9) -> list[tuple[float, float]]:
    return [
        (z0 + (z1 - z0) * (0.5 - 0.5 * math.cos(math.pi * i / n)), r + b * math.sin(math.pi * i / n))
        for i in range(n + 1)
    ]

def block(
    ms: Mesh,
    z0: float,
    z1: float,
    hx: float,
    hy: float | None = None,
    b: float = 0.05,
    m: int = 0,
    seed: int = 0,
    seg: int = 0,
    chip: float = 1.0,
    cell: float = 0.085,
    cap: bool = True,
    h0: float = 0.0,
    cx: float = 0.0,
    cy: float = 0.0,
    ed: float = 1.0,
) -> Mesh:
    """hewn block: chamfered, corners and edges broken off here and there. seg: number of stones along each side (0:
    one stone)"""
    hy = hy or hx
    bb = min(b * 1.2, hx * 0.3, hy * 0.3)
    plan: list[tuple[float, float]] = []  # rounded rectangle, points every `cell` metres
    for (x0, y0), (x1, y1) in (
        ((hx, -hy + bb), (hx, hy - bb)),
        ((hx - bb, hy), (-hx + bb, hy)),
        ((-hx, hy - bb), (-hx, -hy + bb)),
        ((-hx + bb, -hy), (hx - bb, -hy)),
    ):
        k = max(2, int(math.hypot(x1 - x0, y1 - y0) / cell) + 1)
        plan += [(x0 + (x1 - x0) * q, y0 + (y1 - y0) * q) for q in np.linspace(0, 1, k)]
    ts = np.array(plan)
    n = len(ts)
    ls = z1 - z0
    e = min(b, ls * 0.25)
    between: list[float] = np.linspace(e, ls - e, max(2, int((ls - 2 * e) / 0.12) + 1))[1:-1].tolist()
    zr = [0, e * 0.3, e, *between, ls - e, ls - e * 0.3, ls]
    ins = [e, e * 0.3, 0] + [0] * (len(zr) - 6) + [0, e * 0.3, e]
    corner = np.where(
        np.abs(np.abs(ts[:, 0]) - hx) < 1e-6,
        hy - np.abs(ts[:, 1]),
        np.where(np.abs(np.abs(ts[:, 1]) - hy) < 1e-6, hx - np.abs(ts[:, 0]), 0),
    )
    cs = np.minimum(corner, 9)

    def ring(z: float, i: float) -> F64:
        s = np.array([1 - i / hx, 1 - i / hy])
        return np.c_[ts * s, np.full(n, z)]

    zz = np.array(zr)
    vs = np.stack([ring(z0 + z, i) for z, i in zip(zr, ins)])
    q = np.minimum(zz, ls - zz)[:, None] * np.ones(n)
    near = np.minimum(q, cs[None])
    n1 = fnoise((vs + np.array([cx, cy, 0])) * 3.2, seed + 2, 3)
    n2 = fnoise((vs + np.array([cx, cy, 0])) * 11.0, seed + 4, 2)
    c = np.exp(-((near / 0.05) ** 2)) * sm(0.56, 0.78, 0.6 * n1 + 0.4 * n2) * 0.055 * chip
    c = np.minimum(c, ls * 0.3)
    dirn = np.stack([ts[:, 0] / hx**1, ts[:, 1] / hy**1], 1)
    dirn = np.where(np.abs(dirn) > 0.985, np.sign(dirn), 0.0)
    dirn /= np.maximum(np.linalg.norm(dirn, axis=1, keepdims=True), 1e-6)
    vs[..., :2] -= dirn[None] * c[..., None]
    vs[..., 2] += np.where((zz[:, None] > ls * 0.5) & (q < e * 1.5), -c * 0.7, 0)
    jd = np.full((len(zr), n), 9.0)
    b_ = ms.r.random()
    if seg:
        for k in range(1, seg):
            for ax, h in ((0, hx), (1, hy)):
                p = -h + 2 * h * k / seg + (0.11 if ax else -0.08) * h / seg
                onf = np.abs(np.abs(ts[:, 1 - ax]) - (hy if ax == 0 else hx)) < 1e-3
                jd = np.minimum(jd, np.where(onf, np.abs(ts[:, ax] - p), 9.0)[None])
                vs[..., 1 - ax] -= np.where(
                    onf, np.sign(ts[:, 1 - ax]) * 0.010 * np.exp(-(((ts[:, ax] - p) / 0.013) ** 2)), 0
                )[None]
    vs[..., 0] += cx
    vs[..., 1] += cy
    f = quads(len(zr), n)
    _ = ms.add(
        v=vs.reshape(-1, 3),
        fs=f,
        m=m,
        jd=jd.ravel(),
        ed=(np.exp(-((near / 0.045) ** 2)) * ed).ravel(),
        ch=np.clip(c / 0.018, 0, 1).ravel(),
        dl=(ls - zz[:, None] + 0 * q).ravel(),
        bid=b_,
        h0=h0,
    )
    if cap:
        for z, s in ((z1, 1), (z0, -1)):
            if s < 0 and z0 + h0 < 0:
                continue
            i_all = [vs[-1 if s > 0 else 0]]
            ctr = np.array([cx, cy, 0.0])
            for i in (0.03, 0.10, 0.30):
                if i < min(hx, hy) * 0.6:
                    qs = i_all[0].copy()
                    qs[:, :2] = (qs[:, :2] - ctr[:2]) * (1 - i / np.array([hx, hy])) + ctr[:2]
                    qs[:, 2] = z
                    i_all.append(qs)
            ws = np.concatenate(i_all)
            k = len(i_all)
            f = quads(k, n)
            f = f if s > 0 else f[:, ::-1]
            _ = ms.add(
                v=ws,
                fs=f,
                m=m,
                ed=np.concatenate([np.full(n, x) for x in (0.8, 0.25, 0.0, 0.0)[:k]]) * ed,
                bid=b_,
                h0=h0,
                dl=0.0,
            )
            _ = ms.add(i_all[-1], [list(range(n))[:: 1 if s > 0 else -1]], m, bid=b_, h0=h0, dl=0.0)
    return ms

def bead(
    ms: Mesh,
    z0: float,
    z1: float,
    r: float,
    x: Callable[[F64], F64],
    ang: float,
    m: int = 2,
    seed: int = 0,
    n: int = 9,
    joints: Sequence[float] | F64 = (),
) -> None:
    """a gilt reed that lies in the hollow of a flute: half round, set in lengths, a small bud at either end. x =
    distance of its back from the axis (function of z)"""
    rr = np.random.default_rng(seed)
    cuts = [z0, *(j for j in joints if z0 + 0.3 < j < z1 - 0.3), z1]
    c, s = math.cos(ang), math.sin(ang)
    al = np.linspace(-0.62 * math.pi, 0.62 * math.pi, n)
    for a, b in pairwise(cuts):
        zz: F64 = np.r_[
            a + 0.008, a + 0.020, np.linspace(a + 0.05, b - 0.05, max(2, int((b - a) / 0.30))), b - 0.020, b - 0.008
        ]
        k = np.array([0.70, 1.0] + [1.0] * (len(zz) - 4) + [1.0, 0.70])
        off = rr.normal(0, 0.003, 2)
        lx = x(zz)[:, None] + off[0] + (np.cos(al) * 0.92 + 0.10) * r * k[:, None]
        ly = np.sin(al) * r * k[:, None] + off[1]
        vs = np.stack([lx * c - ly * s, lx * s + ly * c, np.repeat(zz[:, None], n, 1)], -1)
        f = quads(len(zz), n, False)
        us = np.stack([np.repeat((al * r)[None], len(zz), 0), np.repeat(zz[:, None], n, 1)], -1).reshape(-1, 2)
        _ = ms.add(
            v=vs.reshape(-1, 3),
            fs=f,
            m=m,
            uv=us,
            jd=(np.minimum(zz - a, b - zz)[:, None] * np.ones(n)).ravel(),
            ed=(np.repeat(np.cos(al * 0.8)[None] ** 4, len(zz), 0) * 0.8).ravel(),
            cv=(np.repeat((np.abs(al) / al.max())[None] ** 5, len(zz), 0)).ravel(),
            dl=(z1 - np.repeat(zz[:, None], n, 1)).ravel(),
        )
    for z, sg in ((z0, -1), (z1, 1)):  # the bud
        pr = np.array([(0, 0.8), (0.05, 1.45), (0.12, 1.55), (0.20, 1.15), (0.30, 0.45), (0.36, 0.05)])
        bud: list[F64] = []
        for h, w in pr:
            lx = float(x(np.array([z]))[0]) + np.cos(al) * r * w * 0.9 + 0.004
            ly = np.sin(al) * r * w
            bud.append(np.stack([lx * c - ly * s, lx * s + ly * c, np.full(n, z + sg * h)], 1))
        f = quads(len(pr), n, False)
        _ = ms.add(np.concatenate(bud), f if sg > 0 else f[:, ::-1], m, ed=0.4)

def petals(
    ms: Mesh,
    p: Profile,
    fill: Sequence[float],
    n: int = 24,
    off: float = 0.0,
    nu: int = 11,
    edge: float = 0.20,
    alt: float = 0.80,
    m: tuple[int, int] = (0, 2),
    seed: int = 0,
    h0: float = 0.0,
) -> None:
    """crown of n pointed petals, long and short in turn, a gilt hem on each; tips are chipped, roots are dark"""
    ps = np.asarray(p, float)
    u = np.linspace(0, 1, len(ps))
    us = np.linspace(0, 1, nu)
    line = [(np.interp(us * q, u, ps[:, 0]), np.interp(us * q, u, ps[:, 1])) for q in (1.0, alt)]
    sh = [(r, z, np.interp(us, u, fill) * math.pi * r / n) for r, z in line]
    s_ = np.array([-1, -1 + edge * 0.5, -1 + edge, -0.45, -0.05, 0.05, 0.45, 1 - edge, 1 - edge * 0.5, 1])
    cup = 0.22
    k = len(s_)
    rr = np.random.default_rng(seed)
    for i in range(n):
        a = TAU * (i + off) / n + rr.normal(0, 0.004)
        c, q = math.cos(a), math.sin(a)
        r, z, w = sh[i % 2]
        sc = 1 + rr.normal(0, 0.012)
        rs = (
            r[:, None] * sc
            + cup * w[:, None] * s_**2
            - 0.10 * w[:, None] * (np.abs(s_) < 0.1)
            + 0.010 * (np.abs(np.abs(s_) - 1 + edge * 0.5) < 0.02)
        )
        y = w[:, None] * s_
        zs = np.repeat(z[:, None], k, 1)
        nz = fnoise(np.stack([rs * 3, y * 9, zs * 3 + i], -1), seed + i, 2)
        rs = rs - (nz - 0.5) * 0.012
        vs = np.stack([rs * c - y * q, rs * q + y * c, zs], -1).reshape(-1, 3)
        f = quads(nu, k, False)
        j = np.tile(np.arange(k - 1), nu - 1)
        mm = np.where((j < 2) | (j > k - 4), m[1], m[0])
        uv = np.stack(
            [np.repeat(w[:, None], k, 1) * s_, np.repeat((us * np.hypot(*np.diff(ps, axis=0).T).sum())[:, None], k, 1)],
            -1,
        ).reshape(-1, 2)
        _ = ms.add(
            v=vs,
            fs=f,
            m=mm,
            uv=uv,
            cv=np.repeat((np.clip(1 - us * 1.6, 0, 1) * 0.9)[:, None], k, 1).ravel(),
            ed=np.tile(np.where(np.abs(s_) > 0.9, 0.8, 0.0), nu),
            dl=np.repeat(((1 - us) * 2.0)[:, None], k, 1).ravel(),
            h0=h0,
        )

def _unit(d: F64) -> F64:
    return d / max(1e-9, float(np.linalg.norm(d)))

def swept(
    ms: Mesh,
    p: F64,
    ns: F64,
    prof: Profile,
    mats: Sequence[int],
    side: Row = (0, 1, 0),
    cut: Cut | None = None,
    vl: float = 0.82,
    seed: int = 0,
    g: F64 | None = None,
    groove: float = 0.010,
    h0: float = 0.0,
    cvp: Sequence[float] | None = None,
    cap: bool = True,
    dense: bool = True,
) -> Mesh:
    """moulding along a path, set stone by stone (length vl). prof [(across, out)], mats per edge of the profile. The
    path is re-sampled so that every joint gets its groove"""
    ps = np.asarray(p, float)
    s_all = np.broadcast_to(np.asarray(side, float), ps.shape)
    d: F64 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ps, axis=0), axis=1))]
    ls = d[-1]
    r = np.random.default_rng(seed)
    k = max(1, round(ls / vl))
    w = r.uniform(0.88, 1.12, k)
    j: F64 = np.r_[0, np.cumsum(w / w.sum())] * ls
    stations: list[float] = []
    for a, b in pairwise(j):
        between = np.linspace(float(a + 0.05), float(b - 0.05), 3 if dense else 2)[1:-1]
        stations += [a, a + 0.018, a + 0.05, *between, b - 0.05, b - 0.018]
    marks: F64 = np.r_[stations, ls]
    t = np.unique(marks)

    def f(arr: F64) -> F64:
        return np.stack([np.interp(t, d, arr[:, c]) for c in range(3)], 1)

    cs = f(ps)
    nn = f(np.asarray(ns, float))
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    ss = f(s_all)
    jd: F64 = np.min(np.abs(t[:, None] - j[None]), 1)
    jd[0] = min(jd[0], 0)
    pr = np.asarray(prof, float)
    m = len(pr)
    cen = pr.mean(0)
    gr = groove * (1 - np.clip(jd / 0.018, 0, 1))
    q: F64 = (
        pr[None]
        + (cen - pr)[None] / np.maximum(np.linalg.norm(cen - pr, axis=1), 1e-6)[None, :, None] * gr[:, None, None]
    )
    ci = np.clip(np.searchsorted(j, t + 1e-6) - 1, 0, k - 1)
    sh = r.normal(0, 0.0035, (k, 2))
    q = q + sh[ci][:, None]
    v: F64 = cs[:, None] + q[..., :1] * ss[:, None] + q[..., 1:] * nn[:, None]
    if cut is not None:
        ts: F64 = cs[-1] - cs[-2]
        ts /= np.linalg.norm(ts)
        c0, n0 = np.asarray(cut[0], float), np.asarray(cut[1], float)
        v[-1] = np.array([x + ts * ((c0 - x).dot(n0) / ts.dot(n0)) for x in v[-1]])
    n1 = fnoise(v * 3.3, seed + 1, 3)
    n2 = fnoise(v * 10, seed + 2, 2)
    ang = np.array([1 - abs(np.dot(_unit(pr[i] - pr[i - 1]), _unit(pr[(i + 1) % m] - pr[i]))) for i in range(m)])
    conv = np.linalg.norm(pr - cen, axis=1)
    conv = (conv - conv.min()) / max(1e-9, np.ptp(conv))
    ed = np.clip(ang * 1.2, 0, 1) * (0.35 + 0.65 * conv)
    size = np.ptp(pr, axis=0).max()
    c = (
        ed[None] * sm(0.58, 0.80, 0.65 * n1 + 0.35 * n2)
        + np.exp(-((jd / 0.05) ** 2))[:, None] * sm(0.55, 0.8, 0.5 * n1 + 0.5 * n2)
    ) * min(0.04, size * 0.05)
    inn = (cen - pr) / np.maximum(np.linalg.norm(cen - pr, axis=1, keepdims=True), 1e-6)
    v = v + (inn[None, :, :1] * ss[:, None] + inn[None, :, 1:] * nn[:, None]) * c[..., None]
    per: F64 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.concatenate([pr, pr[:1]]), axis=0), axis=1))]
    fs = quads(len(t), m)
    jj = np.tile(np.arange(m), len(t) - 1)
    u = np.stack([np.repeat(per[:-1][None], len(t), 0), np.repeat(t[:, None], m, 1)], -1).reshape(-1, 2)[fs]
    wrap = jj == m - 1
    u[wrap, 1, 0] = per[-1]
    u[wrap, 2, 0] = per[-1]
    bids = r.random(k)
    fc = np.repeat(ci[:-1], m)
    mt = np.asarray(mats)[jj]
    _ = ms.add(
        v=v.reshape(-1, 3),
        fs=fs,
        m=mt,
        jd=np.repeat(jd[:, None], m, 1).ravel(),
        ed=np.repeat(ed[None], len(t), 0).ravel(),
        cv=np.repeat((np.zeros(m) if cvp is None else np.asarray(cvp, float))[None], len(t), 0).ravel(),
        ch=np.clip(c / 0.02, 0, 1).ravel(),
        bid=bids[fc],
        dl=2.5,
        h0=h0,
        g=0.0 if g is None else np.repeat(np.interp(t, d, np.asarray(g, float))[:, None], m, 1).ravel(),
    )
    ms.uvs[-1] = u.reshape(-1, 2)
    if cap:
        b0 = ms.r.random()
        _ = ms.add(v[0], [list(range(m))[::-1]], 0, h0=h0, bid=b0, g=0.0 if g is None else float(np.asarray(g)[0]))
        _ = ms.add(v[-1], [list(range(m))], 0, h0=h0, bid=b0, g=0.0 if g is None else float(np.asarray(g)[-1]))
    return ms
