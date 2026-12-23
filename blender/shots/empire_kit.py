from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
import math
from typing import Final, NamedTuple, final

from common.kinds import F32, F64, Bools, Floats, Ints, Point, Row

import numpy as np
from numpy.typing import NDArray

# what a face is made of: the place of its material in MATS
W: Final[int] = 0
TR: Final[int] = 1
RF: Final[int] = 2
GO: Final[int] = 3
GL: Final[int] = 4
DK: Final[int] = 5
GR: Final[int] = 6
CO: Final[int] = 7
CI: Final[int] = 8
PV: Final[int] = 9
LT: Final[int] = 10
BZ: Final[int] = 11
WD: Final[int] = 12
SK: Final[int] = 13
CB: Final[int] = 14
CU: Final[int] = 16
PA: Final[int] = 17
PO: Final[int] = 18
AP: Final[int] = 19
SL: Final[int] = 20
PL: Final[int] = 21
SH: Final[int] = 22
AW: Final[int] = 23
LN: Final[int] = 24
FK: Final[int] = 25
SA: Final[int] = 26
IR: Final[int] = 27
QY: Final[int] = 28
BL: Final[int] = 29
MR: Final[int] = 30
ST: Final[int] = 31
SQ: Final[int] = 32
DM: Final[int] = 33
MATS: Final[list[str]] = [
    "wall",
    "trim",
    "roof",
    "gold",
    "glass",
    "dark",
    "green",
    "cloth_o",
    "cloth_i",
    "pave",
    "light",
    "bronze",
    "wood",
    "skin",
    "cloth_b",
    "foam",
    "cursor",
    "paper",
    "paper_o",
    "apricot",
    "slate",
    "plaster",
    "shutter",
    "awning",
    "linen",
    "folk",
    "sail",
    "iron",
    "quay",
    "blossom",
    "marble",
    "street",
    "square",
    "dome",
]
GOLDEN: Final[float] = 0.6180339887
TP: Final[float] = 0.30  # TP: distance between two columns of roof tiles (empire_mats.py uses the same number)

# the corners of an outline seen from above, counter-clockwise
type Outline = F64 | Sequence[Row]
type Four = tuple[float, float, float, float]
# four corners, or four values at the corners, for every loose quad
type Quads = F64 | Sequence[Sequence[Row] | F64]

class Place(NamedTuple):
    """where an instance of a small model stands"""

    model: str
    x: float
    y: float
    z: float
    turn: float
    size: float

@final
@dataclass(slots=True)
class Tpl:
    """frozen batch"""

    verts: Floats
    loops: Ints
    counts: Ints
    mats: Ints
    smooth: Bools
    tint: Floats
    rnd: Floats
    panel: F32 | None = None

    @property
    def faces(self) -> int:
        return len(self.counts)

def _joined[T: np.generic](parts: Sequence[NDArray[np.generic]], kind: type[T]) -> NDArray[T]:
    return np.concatenate(parts).astype(kind) if parts else np.zeros(0, kind)

@final
class At:
    def __init__(self, b: MB, arr: F64) -> None:
        self.batch: MB = b
        self.matrix: F64 = arr

    def __enter__(self) -> MB:
        self.batch.st.append(self.batch.st[-1] @ self.matrix)
        return self.batch

    def __exit__(self, *_error: object) -> None:
        _ = self.batch.st.pop()

def mat4(loc: Row = (0, 0, 0), rz: float = 0.0, sc: float = 1.0, rx: float = 0.0, ry: float = 0.0) -> F64:
    c, q = math.cos(rz), math.sin(rz)
    a_all = np.array([[c, -q, 0], [q, c, 0], [0, 0, 1.0]])
    if ry:
        c, q = math.cos(ry), math.sin(ry)
        a_all = a_all @ np.array([[c, 0, q], [0, 1, 0], [-q, 0, c]])
    if rx:
        c, q = math.cos(rx), math.sin(rx)
        a_all = a_all @ np.array([[1, 0, 0], [0, c, -q], [0, q, c]])
    ms = np.eye(4)
    ms[:3, :3] = a_all * np.array([sc, sc, sc])
    ms[:3, 3] = loc
    return ms

@final
class MB:
    def __init__(self, seed: int = 0) -> None:
        self.verts: list[F64] = []
        self.loops: list[Ints] = []
        self.counts: list[Ints] = []
        self.mats: list[Ints] = []
        self.smooth: list[Bools] = []
        self.tints: list[Floats] = []
        self.rnds: list[Floats] = []
        self.panels: list[F32] = []
        self.nv: int = 0
        self.st: list[F64] = [np.eye(4)]
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.tint: float = 0.5
        self.places: list[Place] = []

    def at(self, loc: Row = (0, 0, 0), rz: float = 0.0, sc: float = 1.0, rx: float = 0.0, ry: float = 0.0) -> At:
        return At(self, mat4(loc, rz, sc, rx, ry))

    def _put(
        self,
        vs: F64,
        ls: Ints,
        ns: Ints,
        mat: int | Sequence[int],
        smooth: bool,
        rnd: float | F64 | None,
        q: Outline | Quads | None,
    ) -> None:
        n = len(ns)
        m = len(vs)
        self.verts.append(vs)
        self.loops.append(ls + self.nv)
        self.counts.append(ns)
        self.mats.append(np.asarray(mat) if isinstance(mat, Sequence) else np.full(n, mat))
        self.smooth.append(np.full(n, smooth))
        self.tints.append(np.full(m, self.tint))
        self.rnds.append(
            np.asarray(rnd, float)
            if isinstance(rnd, np.ndarray)
            else np.full(m, self.rng.random() if rnd is None else rnd)
        )
        self.panels.append(np.zeros((m, 4), np.float32) if q is None else np.asarray(q, np.float32).reshape(-1, 4))
        self.nv += m

    def add(
        self,
        vs: Outline,
        fs: Sequence[Sequence[int]],
        mat: int | Sequence[int],
        smooth: bool = False,
        rnd: float | None = None,
        q: Outline | None = None,
    ) -> None:
        a = self.st[-1]
        v = np.asarray(vs, float).reshape(-1, 3) @ a[:3, :3].T + a[:3, 3]
        flip = np.linalg.det(a[:3, :3]) < 0
        ls: list[int] = []
        ns: list[int] = []
        for f in fs:
            ls.extend(f[::-1] if flip else f)
            ns.append(len(f))
        self._put(v, np.array(ls, np.int64), np.array(ns, np.int64), mat, smooth, rnd, q)

    def quads(
        self, p: Quads, mat: int, q: Quads | None = None, rnd: float | F64 | None = None, smooth: bool = False
    ) -> None:
        """p (n,4,3): loose quads, each with its own corners; q (n,4,4); rnd None = one value per quad"""
        ps = np.asarray(p, float).reshape(-1, 4, 3)
        n = len(ps)
        if not n:
            return
        a = self.st[-1]
        v = ps.reshape(-1, 3) @ a[:3, :3].T + a[:3, 3]
        ls = np.arange(4 * n).reshape(-1, 4)
        if np.linalg.det(a[:3, :3]) < 0:
            ls = ls[:, ::-1]
        if rnd is None:
            rnd = np.repeat(self.rng.random(n), 4)
        elif isinstance(rnd, np.ndarray) and len(rnd) == n:
            rnd = np.repeat(rnd, 4)
        self._put(
            vs=v,
            ls=ls.ravel().astype(np.int64),
            ns=np.full(n, 4, np.int64),
            mat=mat,
            smooth=smooth,
            rnd=rnd,
            q=q,
        )

    def freeze(self) -> Tpl:
        return Tpl(
            verts=np.concatenate(self.verts) if self.verts else np.zeros((0, 3)),
            loops=_joined(self.loops, np.int64),
            counts=_joined(self.counts, np.int64),
            mats=_joined(self.mats, np.int16),
            smooth=_joined(self.smooth, np.bool),
            tint=_joined(self.tints, np.float32),
            rnd=_joined(self.rnds, np.float32),
            panel=np.concatenate(self.panels).astype(np.float32) if self.panels else np.zeros((0, 4), np.float32),
        )

    def stamp(
        self, t: Tpl, loc: Outline, rz: float | F64 = 0.0, sc: float | Row = 1.0, tint: float | F64 | None = None
    ) -> None:
        """merge n copies of template t. loc (n,3); rz (n,), sc scalar | (n,) | (n,3); tint None keeps template tint,
        else per copy"""
        spots = np.asarray(loc, float).reshape(-1, 3)
        n = len(spots)
        if n == 0 or len(t.verts) == 0:
            return
        turn = np.broadcast_to(np.asarray(rz, float), (n,))
        size = np.asarray(sc, float)
        if size.ndim == 1:
            size = size[:, None] if len(size) == n and n != 3 else size[None]
        size = np.broadcast_to(size, (n, 3))
        c, q = np.cos(turn), np.sin(turn)
        p = t.verts[None] * size[:, None]
        x = p[..., 0] * c[:, None] - p[..., 1] * q[:, None] + spots[:, 0:1]
        y = p[..., 0] * q[:, None] + p[..., 1] * c[:, None] + spots[:, 1:2]
        z = p[..., 2] + spots[:, 2:3]
        vs = np.stack([x, y, z], -1).reshape(-1, 3)
        a = self.st[-1]
        vs = vs @ a[:3, :3].T + a[:3, 3]
        m = len(t.verts)
        self.verts.append(vs)
        self.loops.append((t.loops[None] + (np.arange(n) * m)[:, None]).ravel() + self.nv)
        self.counts.append(np.tile(t.counts, n))
        self.mats.append(np.tile(t.mats, n))
        self.smooth.append(np.tile(t.smooth, n))
        self.panels.append(np.zeros((n * m, 4), np.float32) if t.panel is None else np.tile(t.panel, (n, 1)))
        self.tints.append(
            np.tile(t.tint, n) if tint is None else np.repeat(np.broadcast_to(np.asarray(tint, float), (n,)), m)
        )
        self.rnds.append(np.mod(np.tile(t.rnd, n) + np.repeat((np.arange(n) + (self.nv % 997)) * GOLDEN, m), 1.0))
        self.nv += n * m

# ---------------------------------------------------------------- primitives
def rect(cx: float, cy: float, w: float, d: float) -> list[tuple[float, float]]:
    return [(cx - w / 2, cy - d / 2), (cx + w / 2, cy - d / 2), (cx + w / 2, cy + d / 2), (cx - w / 2, cy + d / 2)]

def crect(cx: float, cy: float, w: float, d: float, c: float = 0.06) -> list[tuple[float, float]]:
    """rectangle with cut corners: the worn arris of a stone pier catches the sun"""
    a, b = w / 2, d / 2
    return [
        (cx - a + c, cy - b),
        (cx + a - c, cy - b),
        (cx + a, cy - b + c),
        (cx + a, cy + b - c),
        (cx + a - c, cy + b),
        (cx - a + c, cy + b),
        (cx - a, cy + b - c),
        (cx - a, cy - b + c),
    ]

def ngon(n: int, r: float, rot: float = 0.0, cx: float = 0, cy: float = 0) -> list[tuple[float, float]]:
    return [
        (cx + r * math.cos(rot + 2 * math.pi * k / n), cy + r * math.sin(rot + 2 * math.pi * k / n)) for k in range(n)
    ]

def offset(poly: Outline, o: float) -> F64:
    ps = np.asarray(poly, float)
    if abs(o) < 1e-9:
        return ps
    a = np.roll(ps, 1, 0)
    b = np.roll(ps, -1, 0)
    u = ps - a
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    v = b - ps
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    n1 = np.stack([u[:, 1], -u[:, 0]], 1)
    n2 = np.stack([v[:, 1], -v[:, 0]], 1)
    m = n1 + n2
    k = np.maximum((m * n1).sum(1), 0.35)
    return ps + m / k[:, None] * o

def prism(
    bs: MB,
    poly: Outline,
    z0: float,
    z1: float,
    mat: int,
    top: int | None = None,
    bot: bool = False,
    taper: float = 1.0,
    smooth: bool = False,
    ztop: float | None = None,
    lite: bool = False,
    zq: float = 0.0,
) -> None:
    """upright body over a polygon. lite: shared corners and no panel numbers (small things). ztop: height of the
    ledge that keeps the rain off; zq: what to add to z for the height above the ground"""
    ps = np.asarray(poly, float)
    n = len(ps)
    c = ps.mean(0)
    q = c + (ps - c) * taper
    v: F64 = np.r_[np.c_[ps, np.full(n, z0)], np.c_[q, np.full(n, z1)]]
    if lite or smooth:
        bs.add(v, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], mat, smooth)
    else:
        j = np.roll(np.arange(n), -1)
        a, b, d, e = v[:n], v[:n][j], v[n:][j], v[n:]
        w: F64 = np.linalg.norm(b - a, axis=1)
        o = np.zeros(n)
        run = n > 8
        if run:
            o = np.r_[0, np.cumsum(w)[:-1]]
        w_ = np.full(n, w.sum()) if run else w

        def f(u: F64, z: float) -> F64:
            return np.stack([u, np.full(n, z + zq), w_, np.full(n, (z1 if ztop is None else ztop) + zq)], 1)

        bs.quads(
            p=np.stack([a, b, d, e], 1),
            mat=mat,
            q=np.stack([f(o, z0), f(o + w, z0), f(o + w, z1), f(o, z1)], 1),
            rnd=bs.rng.random(),
        )
    if top is not False:
        bs.add(v[n:], [tuple(range(n))], mat if top is None else top)
    if bot:
        bs.add(v[:n], [tuple(range(n))[::-1]], mat)

def box(
    b: MB,
    cx: float,
    cy: float,
    z0: float,
    w: float,
    d: float,
    h: float,
    mat: int,
    top: int | None = None,
    bot: bool = False,
    lite: bool | None = None,
) -> None:
    prism(b, rect(cx, cy, w, d), z0, z0 + h, mat, top, bot, lite=(w < 0.5 and h < 3.2) if lite is None else lite)

def pier(
    b: MB, cx: float, cy: float, z0: float, w: float, d: float, h: float, mat: int = TR, c: float | None = None
) -> None:
    """box with worn corners"""
    prism(b, crect(cx, cy, w, d, c or min(w, d) * 0.11), z0, z0 + h, mat)

def bar(bs: MB, p: Row, q: Row, w: float, mat: int, d: float | None = None) -> None:
    """square bar between two points"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    t = q - p
    t /= np.linalg.norm(t) + 1e-12
    s = np.cross(t, (0, 0, 1.0))
    s = s / np.linalg.norm(s) if np.linalg.norm(s) > 1e-3 else np.array([1.0, 0, 0])
    u = np.cross(s, t)
    d = d or w
    o = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    v = [p + s * a * w / 2 + u * b * d / 2 for a, b in o] + [q + s * a * w / 2 + u * b * d / 2 for a, b in o]
    bs.add(v, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (3, 2, 1, 0), (4, 5, 6, 7)], mat)

def rings(
    b: MB,
    rs: Sequence[Outline],
    mat: int,
    smooth: bool = False,
    cap0: bool = False,
    cap1: bool = False,
    closed: bool = True,
    q: F64 | None = None,
) -> None:
    rows = [np.asarray(r, float) for r in rs]
    n = len(rows[0])
    m = n if closed else n - 1
    vs = np.concatenate(rows)
    fs = [
        (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
        for j in range(len(rows) - 1)
        for i in range(m)
    ]
    b.add(vs, fs, mat, smooth, q=q)
    if cap0:
        b.add(rows[0], [tuple(range(n))[::-1]], mat)
    if cap1:
        b.add(rows[-1], [tuple(range(n))], mat)

def moulding(b: MB, poly: Outline, prof: Sequence[tuple[float, float]], mat: int) -> None:
    """sweep a profile [(out,z)...] round a closed CCW polygon"""
    rings(b, [np.c_[offset(poly, o), np.full(len(poly), z)] for o, z in prof], mat)

CORNICE: Final[list[tuple[float, float]]] = [
    (0, 0),
    (0.10, 0.06),
    (0.14, 0.28),
    (0.34, 0.42),
    (0.40, 0.70),
    (0.52, 0.76),
    (0.52, 1.0),
    (0, 1.0),
]

def cornice(b: MB, poly: Outline, z: float, h: float = 0.8, out: float = 0.6, mat: int = TR) -> None:
    moulding(b, poly, [(o * out / 0.52, z + t * h) for o, t in CORNICE], mat)

def band(b: MB, poly: Outline, z: float, h: float = 0.35, out: float = 0.16, mat: int = TR) -> None:
    moulding(b, poly, [(0, z), (out, z + h * 0.12), (out, z + h * 0.88), (0, z + h)], mat)

def lathe(
    bs: MB,
    prof: Sequence[tuple[float, float]],
    n: int,
    mat: int,
    rot: float = 0.0,
    smooth: bool = True,
    cx: float = 0,
    cy: float = 0,
) -> None:
    """turned body. Slender turned stone (balusters) gets a rounder section than asked for. Stone and tiles know the
    way round (panel numbers), so the pattern does not swirl"""
    prof = [(max(r, 1e-3), z) for r, z in prof]
    rs = max(r for r, _z in prof)
    if mat == TR and n <= 6 and rs < 0.2:  # baluster: finer profile through the same points, ten sides
        z = np.array([p[1] for p in prof])
        r = np.array([p[0] for p in prof])
        k: F64 = np.r_[0, np.cumsum(np.hypot(np.diff(z), np.diff(r)))]
        e = np.linspace(0, float(k[-1]), len(prof) * 2 + 1)
        prof = list(zip(np.interp(e, k, r), np.interp(e, k, z)))
        n = 10
    if mat in (RF, DM, W, PL, TR, MR) and rs > 0.5:
        a = rot + 2 * np.pi * np.arange(n + 1) / n
        ls = np.r_[0, np.cumsum([math.hypot(b[0] - c[0], b[1] - c[1]) for c, b in pairwise(prof)])]
        zs = [p[1] for p in prof]
        cs = 2 * math.pi * rs
        rows = [np.c_[cx + r * np.cos(a), cy + r * np.sin(a), np.full(n + 1, z)] for r, z in prof]
        q = np.concatenate(
            [
                np.c_[
                    np.linspace(0, cs, n + 1),
                    np.full(n + 1, item if mat in (RF, DM) else z),
                    np.full(n + 1, cs if mat in (RF, DM) else -10 - cs),
                    np.full(n + 1, ls[-1] if mat in (RF, DM) else zs[-1]),
                ]
                for item, z in zip(ls, zs)
            ]
        )
        rings(bs, rows, mat, smooth, closed=False, q=q)
        if prof[-1][0] > 0.02:
            bs.add(rows[-1][:-1], [tuple(range(n))], mat)
        return
    rings(
        b=bs,
        rs=[np.c_[np.array(ngon(n, r, rot, cx, cy)), np.full(n, z)] for r, z in prof],
        mat=mat,
        smooth=smooth,
        cap1=prof[-1][0] > 0.02,
    )

# ---------------------------------------------------------------- roofs
def slopes(bs: MB, rows: Sequence[F64], mat: int = RF, u0: float = 0.0, s0: float = 0.0) -> None:
    """one plane or bell-cast roof side: rows = polylines from the eave to the ridge, all with the same number of
    points, left to right seen from outside. Every strip gets exact roof coordinates"""
    rows = [np.asarray(r, float) for r in rows]
    e: F64 = rows[0][-1] - rows[0][0]
    e /= np.linalg.norm(e) + 1e-12
    o = rows[0][0]
    mid = [r.mean(0) for r in rows]

    def perp(v: F64) -> float:
        return float(np.linalg.norm(v - e * (v @ e)))

    s: F64 = np.r_[0, np.cumsum([perp(b - a) for a, b in pairwise(mid)])] + s0
    way = s[-1]
    along: F64 = rows[0] @ e
    wide = along.max() - along.min()
    ps: list[F64] = []
    qs: list[F64] = []
    for j, (a, b) in enumerate(pairwise(rows)):
        ps.append(np.stack([a[:-1], a[1:], b[1:], b[:-1]], 1))

        def f(r: F64, k: int) -> F64:
            return np.c_[(r - o) @ e + u0, np.full(len(r), s[k]), np.full(len(r), wide), np.full(len(r), way)]

        a_all, c = f(a, j), f(b, j + 1)
        qs.append(np.stack([a_all[:-1], a_all[1:], c[1:], c[:-1]], 1))
    bs.quads(np.concatenate(ps), mat, np.concatenate(qs), rnd=bs.rng.random())

def ridge_tiles(bs: MB, p: Outline, r: float = 0.19, mat: int = RF, step: float = 0.47) -> None:
    """half-round tiles laid over each other along a ridge or a hip (polyline p, from the lower to the higher end),
    bedded in mortar"""
    ps = np.asarray(p, float)
    d: F64 = np.linalg.norm(np.diff(ps, axis=0), axis=1)
    k: F64 = np.r_[0, np.cumsum(d)]
    n = max(2, int(k[-1] / step))

    def at(x: F64) -> F64:
        return np.stack([np.interp(x, k, ps[:, i]) for i in range(3)], -1)

    a = at(np.arange(n) * k[-1] / n)
    b = at((np.arange(n) + 1.12) * k[-1] / n)
    t = b - a
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    s = np.cross(t, (0, 0, 1.0))
    s /= np.linalg.norm(s, axis=1, keepdims=True) + 1e-9
    u = np.cross(s, t)
    g = bs.rng.normal(size=(n, 1)) * 0.014
    sec = [(-1.0, -0.25), (-0.62, 0.62), (0.62, 0.62), (1.0, -0.25)]
    a_all = np.stack([a + s * x * r * 1.08 + u * (z * r * 1.08 + g) for x, z in sec], 1)
    cs = np.stack([b + s * x * r * 0.90 + u * (z * r * 0.90 + g) for x, z in sec], 1)
    fs: list[F64] = []
    qs: list[F64] = []
    ux = np.array([0, 0.34, 0.66, 1.0]) * TP * 0.98
    for i in range(3):
        fs.append(np.stack([a_all[:, i], a_all[:, i + 1], cs[:, i + 1], cs[:, i]], 1))
        q = np.zeros((n, 4, 4))
        q[:, :, 0] = (np.arange(n) * TP)[:, None] + np.array([ux[i], ux[i + 1], ux[i + 1], ux[i]])
        q[:, :, 1] = np.array([0.02, 0.02, 0.40, 0.40])
        q[:, :, 2] = -1
        q[:, :, 3] = 1
        qs.append(q)
    bs.quads(np.concatenate(fs), mat, np.concatenate(qs), rnd=bs.rng.random())

def spire(
    b: MB,
    poly: Outline,
    z: float,
    h: float,
    mat: int = RF,
    ov: float = 0.5,
    flare: float = 0.2,
    fin: bool = True,
    fh: float | None = None,
) -> None:
    ps = np.asarray(poly, float)
    n = len(ps)
    c = ps.mean(0)
    rs = np.abs(ps - c).max()
    o = offset(ps, ov)
    ks = [(1, 0), (1 - flare * 1.05, flare * 0.55), (0.44, 0.52), (0.015, 1.0)]

    def rg(k: float, t: float) -> F64:
        return np.c_[c + (o - c) * k, np.full(len(ps), z + h * t)]

    b.add(
        vs=np.r_[rg(1, -0.02), rg(1, 0)],
        fs=[(i, (i + 1) % len(ps), len(ps) + (i + 1) % len(ps), len(ps) + i) for i in range(len(ps))],
        mat=TR if mat != RF else WD,
    )
    b.add(rg(1, -0.02), [tuple(range(len(ps)))[::-1]], TR if mat != RF else WD)
    if mat == RF:
        gs = [rg(k, t) for k, t in ks]
        for i in range(n):
            slopes(b, [np.array([g[i], g[(i + 1) % n]]) for g in gs], mat)
        if rs > 1.0 and n <= 8:
            for i in range(n):
                ridge_tiles(b, [g[i] for g in gs], max(0.13, min(0.26, rs * 0.05)), mat, step=0.55 if h < 14 else 0.9)
    else:
        rings(b, [rg(k, t) for k, t in ks], mat, cap1=True)
    if fin:
        finial(b, c[0], c[1], z + h * 0.985, fh or max(1.2, h * 0.16))

def finial(b: MB, x: float, y: float, z: float, h: float) -> None:
    """the city's signature: every roof ends in one slender golden stroke"""
    s = h * 0.055
    lathe(
        bs=b,
        prof=[(s * 1.2, z - h * 0.05), (s * 2.6, z + h * 0.10), (s * 2.8, z + h * 0.16), (s * 1.1, z + h * 0.24)],
        n=6,
        mat=GO,
        cx=x,
        cy=y,
    )
    box(b, x, y, z + h * 0.2, s * 1.5, s * 1.5, h * 0.8, GO)

def gable_roof(
    bs: MB,
    w: float,
    d: float,
    h: float,
    ov: float = 0.55,
    og: float = 0.45,
    th: float = 0.28,
    mat: int = RF,
    flare: bool = True,
    ridge: bool = True,
    cx: float = 0,
    cy: float = 0,
    z: float = 0,
    wall: int = W,
    sag: float = 0.055,
) -> None:
    """ridge along x. Bell-cast slopes with real thickness that sag a little between the rafters, gable walls
    included, ridge tiles, gold strokes on both ends"""
    th = th * 0.55 if mat == RF else th
    hd = d / 2
    k = h / hd
    pr = [(hd + ov, -ov * k * 0.42), (hd * 0.80, h * 0.155), (0, h)] if flare else [(hd + ov, -ov * k), (0, h)]
    x0, x1 = cx - w / 2 - og, cx + w / 2 + og
    nx = max(1, round((x1 - x0) / 3.0)) if sag and w > 4 else 1
    x_all = np.linspace(x0, x1, nx + 1)

    def g(a: float) -> F64:
        return np.r_[0, bs.rng.normal(size=max(0, nx - 1)) * a - a * 0.7, 0][: nx + 1] if nx > 1 else np.zeros(nx + 1)

    top = g(sag)
    l_ = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in pairwise(pr))
    for sd in (-1, 1):
        rows: list[F64] = []
        for j, (y, t) in enumerate(pr):
            dz = top if j == len(pr) - 1 else (g(sag * 0.8) if j else g(sag * 0.25))
            xs = x_all if sd < 0 else x_all[::-1]
            dz = dz if sd < 0 else dz[::-1]
            rows.append(np.c_[xs, np.full(nx + 1, cy + sd * y), z + t + th + dz])
        slopes(bs, rows, mat)
        lo = rows[0] - np.array([0, 0, th])
        m = len(lo)

        def f(r: F64, s: float) -> F64:
            return np.c_[np.abs(r[:, 0] - rows[0][0, 0]), np.full(m, s), np.full(m, x1 - x0), np.full(m, l_)]

        a_all, c = f(lo, -th), f(rows[0], -1e-3)
        # the open ends of the tiles
        bs.quads(
            p=np.stack([lo[:-1], lo[1:], rows[0][1:], rows[0][:-1]], 1),
            mat=mat,
            q=np.stack([a_all[:-1], a_all[1:], c[1:], c[:-1]], 1),
            rnd=0.5,
        )
        under = [
            np.array([[x1 if sd < 0 else x0, cy + sd * y, z + t], [x0 if sd < 0 else x1, cy + sd * y, z + t]])
            for y, t in pr
        ]
        bs.quads([np.stack([a[0], a[1], b[1], b[0]]) for a, b in pairwise(under)], WD)  # rafters and boards
        for x, e in ((x0, -1), (x1, 1)):  # verge
            a = [np.array((x, cy + sd * y, z + t)) for y, t in pr]
            up = np.array((0, 0, th))
            s = 0
            for p, r in pairwise(a):
                ls = np.linalg.norm(r - p)
                qd = [p, r, r + up, p + up]
                bs.quads(
                    p=[qd if (e > 0) == (sd < 0) else qd[::-1]],
                    mat=mat,
                    q=[
                        [(0.1, s, -1, 1), (0.1, s + ls, -1, 1), (0.2, s + ls, -1, 1), (0.2, s, -1, 1)]
                        if (e > 0) == (sd < 0)
                        else [(0.2, s, -1, 1), (0.2, s + ls, -1, 1), (0.1, s + ls, -1, 1), (0.1, s, -1, 1)]
                    ],
                    rnd=0.5,
                )
                s += ls
    for x, sg in ((cx - w / 2, -1), (cx + w / 2, 1)):
        g_ = (
            [(cy - hd, z)]
            + [(cy - y, z + t) for y, t in pr[1:]]
            + [(cy + y, z + t) for y, t in pr[-2:0:-1]]
            + [(cy + hd, z)]
        )
        ps = [(x, y, t) for y, t in g_]
        q = [(y - cy + hd, t, d, z + h) for y, t in g_]
        bs.add(ps, [tuple(range(len(ps)))[::-1] if sg > 0 else tuple(range(len(ps)))], wall, q=q)
    if ridge:
        ridge_tiles(bs, np.c_[x_all, np.full(nx + 1, cy), z + h + th * 1.05 + top], 0.20 if w > 4 else 0.13)
        for x in (x0 + 0.12, x1 - 0.12):
            finial(bs, x, cy, z + h + th, max(1.1, h * 0.26))

def hip_roof(
    b: MB,
    w: float,
    d: float,
    h: float,
    ov: float = 0.55,
    mat: int = RF,
    cx: float = 0,
    cy: float = 0,
    z: float = 0,
    fin: bool = True,
) -> None:
    rid = max(0.3, w - d * 0.94)
    rs: list[F64] = []
    for ww, dd, t in (
        (w + 2 * ov, d + 2 * ov, -0.12),
        (w + 2 * ov, d + 2 * ov, 0.14),
        (w - d * 0.24, d * 0.76, h * 0.20),
        (rid, 0.3, h),
    ):
        rs.append(np.c_[np.array(rect(cx, cy, ww, dd)), np.full(4, z + t)])
    rings(b, rs[:2], TR, cap0=True)
    for i in range(4):
        slopes(b, [np.array([r[i], r[(i + 1) % 4]]) for r in rs[1:]], mat)
        ridge_tiles(b, [r[i] for r in rs[1:]], 0.20, mat)
    if rid > 1:
        ridge_tiles(
            bs=b,
            p=[
                (rs[-1][0] + rs[-1][3]) * 0.5 + np.array([0, 0, 0.02]),
                (rs[-1][1] + rs[-1][2]) * 0.5 + np.array([0, 0, 0.02]),
            ],
            r=0.22,
            mat=mat,
        )
    if fin:
        for sx in (-1, 1) if rid > 2 else (0,):
            finial(b, cx + sx * (rid / 2 - 0.1), cy, z + h, max(1.2, h * 0.28))

def chimney(bs: MB, x: float, y: float, z0: float, z1: float, w: float = 0.92, d: float = 0.74, mat: int = PL) -> None:
    """stack with a lead apron, a stone lip and one of four heads: slab on little piers, tiled cap, pots, open box"""
    r = bs.rng
    kind = int(r.integers(4))
    prism(bs, rect(x, y, w, d), z0, z1, mat, ztop=z1 + 0.1)
    box(bs, x, y, z1, w * 1.22, d * 1.25, 0.16, TR, lite=True)
    z = z1 + 0.16
    if kind == 0:
        for a in (-1, 1):
            for b in (-1, 1):
                box(bs, x + a * w * 0.36, y + b * d * 0.36, z, 0.13, 0.13, 0.34, mat, top=False, lite=True)
        box(bs, x, y, z + 0.02, w * 0.55, d * 0.5, 0.05, DK, lite=True)
        box(bs, x, y, z + 0.34, w * 1.12, d * 1.15, 0.12, TR, lite=True)
    elif kind == 1:
        for a in (-1, 1):
            box(bs, x + a * w * 0.38, y, z, 0.14, d * 0.9, 0.42, mat, top=False, lite=True)
        box(bs, x, y, z, w * 0.5, d * 0.7, 0.05, DK, lite=True)
        ps = [
            (x - w * 0.66, y - d * 0.66, z + 0.40),
            (x + w * 0.66, y - d * 0.66, z + 0.40),
            (x + w * 0.66, y, z + 0.72),
            (x - w * 0.66, y, z + 0.72),
            (x + w * 0.66, y + d * 0.66, z + 0.40),
            (x - w * 0.66, y + d * 0.66, z + 0.40),
        ]
        slopes(bs, [np.array([ps[0], ps[1]]), np.array([ps[3], ps[2]])])
        slopes(bs, [np.array([ps[4], ps[5]]), np.array([ps[2], ps[3]])])
        bs.add(ps, [(1, 4, 2), (5, 0, 3), (0, 5, 4, 1)], mat)
    elif kind == 2:
        for a in (-0.24, 0.24) if w > 0.8 else (0,):
            lathe(
                bs=bs,
                prof=[(0.15, z), (0.13, z + 0.10), (0.115, z + 0.42), (0.15, z + 0.46), (0.14, z + 0.54)],
                n=7,
                mat=TR,
                cx=x + a * w,
                cy=y,
            )
            bs.add(
                vs=[
                    (x + a * w + 0.10 * math.cos(t), y + 0.10 * math.sin(t), z + 0.545)
                    for t in np.arange(6) * math.pi / 3
                ],
                fs=[tuple(range(6))],
                mat=DK,
            )
    else:
        box(bs, x, y, z, w * 0.98, d * 0.98, 0.26, mat, top=DK, lite=True)

# ---------------------------------------------------------------- openings
def arch_pts(w: float, h: float, n: int = 3, rise: float | None = None) -> list[tuple[float, float]]:
    """pointed opening, (x,z) from bottom left over the apex to bottom right"""
    rise = min(rise or w * 0.92, h * 0.8)
    hs = h - rise
    r = (w * w / 4 + rise * rise) / w
    a = math.asin(min(1, rise / r))
    ls = [(-w / 2 + r - r * math.cos(a * i / n), hs + r * math.sin(a * i / n)) for i in range(n + 1)]
    ls[-1] = (0, h)
    return [(-w / 2, 0)] + ls + [(-x, z) for x, z in ls[-2::-1]] + [(w / 2, 0)]

def ledge(
    bs: MB,
    x: float,
    z: float,
    w: float,
    y: float = 0.0,
    t: float = 0.30,
    frame: int = TR,
    wall: int | None = None,
    run: float = 2.3,
) -> None:
    """window sill and the streak that the rain draws below it (a patch of the same wall, one and a half centimetres
    in front of it)"""
    box(bs, x, y - t * 0.5 + 0.02, z - 0.20, w, t, 0.20, frame, bot=True, lite=True)
    if wall is not None:
        a, b = x - w * 0.52, x + w * 0.52
        zt = z - 0.20
        zb = zt - run
        bs.quads(
            p=[[(a, y - 0.015, zb), (b, y - 0.015, zb), (b, y - 0.015, zt), (a, y - 0.015, zt)]],
            mat=wall,
            q=[[(0, zb, -1, zt), (0, zb, -2, zt), (0, zt, -2, zt), (0, zt, -1, zt)]],
        )

def window(
    bs: MB,
    x: float,
    z: float,
    w: float,
    h: float,
    y: float = 0.0,
    f: float = 0.16,
    t: float = 0.20,
    n: int = 2,
    mull: bool = True,
    pane: int = GL,
    frame: int = TR,
    sill: bool = True,
    wall: int | None = W,
) -> None:
    """pointed window whose frame stands proud of the wall and throws a real shadow into it"""
    rnd = bs.rng.random()
    i_all = arch_pts(w, h, n)
    o = arch_pts(w + 2 * f, h + f, n)
    c = arch_pts(w + f * 0.9, h + f * 0.45, n)
    m = len(i_all)
    g = 0.34 * f
    # pane edge, reveal, splay, face, side
    v = (
        [(x + a, y - 0.02, z + b) for a, b in i_all]
        + [(x + a, y - t + g, z + b) for a, b in i_all]
        + [(x + a, y - t, z + b) for a, b in c]
        + [(x + a, y - t, z + b) for a, b in o]
        + [(x + a, y, z + b) for a, b in o]
    )
    bs.add(
        vs=v,
        fs=[(j * m + i + 1, j * m + i, (j + 1) * m + i, (j + 1) * m + i + 1) for j in range(4) for i in range(m - 1)],
        mat=frame,
        rnd=rnd,
    )
    bs.add(v[:m], [tuple(range(m))[::-1]], pane, rnd=rnd, q=[(a, b, w, h) for a, b in i_all])
    if mull and w > 0.7:
        box(bs, x, y - t * 0.35, z, max(0.07, w * 0.07), t * 0.6, h * 0.93, frame, top=False, lite=True)
    if sill:
        ledge(bs, x, z, w + 4 * f, y, t * 1.7, frame, wall, run=min(2.6, max(0.8, w * 1.6)))

def rose(b: MB, x: float, z: float, r: float, y: float = 0.0, t: float = 0.35, n: int = 24) -> None:
    """round window, twenty-four thin mullions, long and short in turn (never 16: FILM_BIBLE)"""
    a = [2 * math.pi * k / 32 for k in range(32)]
    i_all = [(x + r * math.cos(q), y - t, z + r * math.sin(q)) for q in a]
    os = [(x + r * 1.16 * math.cos(q), y - t, z + r * 1.16 * math.sin(q)) for q in a]
    o2 = [(p[0], y, p[2]) for p in os]
    i2 = [(p[0], y - 0.03, p[2]) for p in i_all]
    m = 32
    v = i_all + os + o2 + i2
    b.add(
        vs=v,
        fs=[((i + 1) % m, i, m + i, m + (i + 1) % m) for i in range(m)]
        + [(m + (i + 1) % m, m + i, 2 * m + i, 2 * m + (i + 1) % m) for i in range(m)]
        + [(i, (i + 1) % m, 3 * m + (i + 1) % m, 3 * m + i) for i in range(m)],
        mat=TR,
    )
    b.add(i2, [tuple(range(m))[::-1]], GL, q=[(p[0] - x, p[2] - z + r, 2 * r, 2 * r) for p in i2])
    for k in range(n):
        q = 2 * math.pi * k / n
        c, s = math.cos(q), math.sin(q)
        wd = r * (0.026 if k % 2 else 0.032)
        r0 = r * (0.46 if k % 2 else 0.22)
        ps = [
            (x + c * r0 - s * wd, y - t * 0.6, z + s * r0 + c * wd),
            (x + c * r0 + s * wd, y - t * 0.6, z + s * r0 - c * wd),
            (x + c * r + s * wd, y - t * 0.6, z + s * r - c * wd),
            (x + c * r - s * wd, y - t * 0.6, z + s * r + c * wd),
        ]
        b.add(ps, [(0, 1, 2, 3)], GO if r > 2.5 else TR)
    b.add(
        vs=[(x + r * 0.24 * math.cos(q), y - t * 0.8, z + r * 0.24 * math.sin(q)) for q in a[::2]],
        fs=[tuple(range(16))[::-1]],
        mat=GO,
    )

@final
@dataclass(frozen=True, slots=True)
class Op:
    """one opening of a facade: place of its foot, width, height, points of the arch, depth of the reveal, width and
    thickness of the surround"""

    x: float
    z: float
    w: float
    h: float
    n: int = 2
    depth: float = 0.36
    f: float = 0.14
    t: float = 0.09
    pane: int = GL
    frame: int = TR
    sill: bool = True
    rect: bool = False
    shut: int = 0
    rev: int | None = None

def facade(
    bs: MB,
    w: float,
    z0: float,
    z1: float,
    ops: Sequence[Op] = (),
    mat: int = W,
    ztop: float | None = None,
    y: float = 0.0,
    zq: float = 0.0,
) -> None:
    """wall w wide in the plane y (front to -y) with real openings: reveals `depth` deep, panes, stone surrounds,
    sills with streaks, shutters. Panel numbers run over the whole wall"""
    zt = z1 if ztop is None else ztop
    holes = [o for o in ops if o.z >= z0 - 1e-6 and o.z + o.h <= z1 + 1e-6 and abs(o.x) + o.w / 2 <= w / 2 + 1e-6]
    xs = sorted({-w / 2, w / 2, *[round(o.x + s * o.w / 2, 5) for o in holes for s in (-1, 1)]})
    zs = sorted({z0, z1, *[round(v, 5) for o in holes for v in (o.z, o.z + o.h)]})
    ps: list[Four] = []
    for a, b in pairwise(zs):
        if b - a < 1e-4:
            continue
        m = (a + b) / 2
        hol = [o for o in holes if o.z < m < o.z + o.h]
        run: tuple[float, float] | None = None
        for c, d in pairwise(xs):
            mid = (c + d) / 2
            free = not any(abs(mid - o.x) < o.w / 2 for o in hol)
            if free:
                run = (run[0], d) if run else (c, d)
            if (not free or d == xs[-1]) and run:
                ps.append((run[0], run[1], a, b))
                run = None

    def q(x: float, z: float) -> Four:
        return (x + w / 2, z + zq, w, zt + zq)

    if ps:
        bs.quads(
            p=[[(a, y, c), (b, y, c), (b, y, d), (a, y, d)] for a, b, c, d in ps],
            mat=mat,
            q=[[q(a, c), q(b, c), q(b, d), q(a, d)] for a, b, c, d in ps],
            rnd=bs.rng.random(),
        )
    for o in holes:
        i_all = [(-o.w / 2, 0), (-o.w / 2, o.h), (o.w / 2, o.h), (o.w / 2, 0)] if o.rect else arch_pts(o.w, o.h, o.n)
        m = len(i_all)
        r = bs.rng.random()
        if not o.rect:
            h_ = (m - 1) // 2
            ls = i_all[1 : h_ + 1]
            pl = [(-o.w / 2, o.h), *ls]
            pr = [(o.w / 2, o.h), *[(-a, b) for a, b in ls]]
            for pp, rv in ((pl, True), (pr, False)):
                vs = [(o.x + a, y, o.z + b) for a, b in pp]
                k = tuple(range(len(vs)))
                bs.add(vs, [k if rv else k[::-1]], mat, q=[q(p[0], p[2]) for p in vs])
        f = o.f
        os = (
            [(-o.w / 2 - f, 0), (-o.w / 2 - f, o.h + f), (o.w / 2 + f, o.h + f), (o.w / 2 + f, 0)]
            if o.rect
            else arch_pts(o.w + 2 * f, o.h + f * 1.1, o.n)
        )
        t = o.t
        if f > 0:
            vs = (
                [(o.x + a, y - t, o.z + b) for a, b in i_all]
                + [(o.x + a, y - t, o.z + b) for a, b in os]
                + [(o.x + a, y, o.z + b) for a, b in os]
            )
            bs.add(
                vs=vs,
                fs=[(i + 1, i, m + i, m + i + 1) for i in range(m - 1)]
                + [(m + i + 1, m + i, 2 * m + i, 2 * m + i + 1) for i in range(m - 1)],
                mat=o.frame,
                rnd=r,
            )
        vs = [(o.x + a, y - t * (f > 0), o.z + b) for a, b in i_all] + [
            (o.x + a, y + o.depth, o.z + b) for a, b in i_all
        ]
        # reveal
        bs.add(
            vs=vs,
            fs=[(i, i + 1, m + i + 1, m + i) for i in range(m - 1)],
            mat=o.rev if o.rev is not None else (o.frame if o.depth < 0.8 else mat),
            rnd=r,
        )
        bs.add(
            vs=[(o.x + a, y + o.depth, o.z + b) for a, b in i_all],
            fs=[tuple(range(m))[::-1]],
            mat=o.pane,
            rnd=r,
            q=[(a, b, o.w, o.h) for a, b in i_all],
        )
        bs.quads(
            p=[
                [
                    (o.x - o.w / 2, y - t, o.z),
                    (o.x + o.w / 2, y - t, o.z),
                    (o.x + o.w / 2, y + o.depth, o.z),
                    (o.x - o.w / 2, y + o.depth, o.z),
                ]
            ],
            mat=o.frame,
        )
        if o.sill:
            ledge(bs, o.x, o.z, o.w + 2 * f + 0.16, y, t + 0.16, o.frame, mat, run=min(2.5, max(0.9, o.w * 1.7)))
        if o.shut:
            shutters(bs, o, y, r)

def shutters(b: MB, o: Op, y: float, r: float) -> None:
    """two leaves of painted boards: folded back against the wall, ajar, or closed"""
    k = o.shut
    a = o.w / 2
    h = o.h if o.rect else o.h - o.w * 0.42
    q = [(0, 0, a, h), (a, 0, a, h), (a, h, a, h), (0, h, a, h)]
    for s in (-1, 1):
        e = o.x + s * (a + (o.f * 0.55 if k != 3 else 0))
        an = {1: 0.0, 2: 0.45 + 0.5 * ((r * 7 + (s > 0) * 0.37) % 1), 3: 0.0}[k]
        dx, dy = (s * math.cos(an) * a, -math.sin(an) * a) if k != 3 else (-s * a, 0)
        y0 = y - o.t - 0.03 if k != 3 else y + 0.05
        ps = np.array(
            [(e, y0, o.z + 0.03), (e + dx, y0 + dy, o.z + 0.03), (e + dx, y0 + dy, o.z + h), (e, y0, o.z + h)]
        )
        ps = ps if (dx > 0) else ps[[1, 0, 3, 2]]
        b.quads([ps], SH, [q], rnd=r)
        if k == 2:
            b.quads([ps[[1, 0, 3, 2]]], SH, [q], rnd=r)
        elif k == 1:
            n = np.array((0, 0.045, 0))
            b.quads(
                p=[
                    [ps[0] + n, ps[0], ps[3], ps[3] + n],
                    [ps[1], ps[1] + n, ps[2] + n, ps[2]],
                    [ps[3], ps[2], ps[2] + n, ps[3] + n],
                ],
                mat=SH,
                rnd=r,
            )

def arch_wall(
    bs: MB,
    w: float,
    h: float,
    aw: float,
    ah: float,
    mat: int = W,
    depth: float = 0.0,
    back: int | None = None,
    n: int = 6,
    rise: float | None = None,
    y: float = 0.0,
    x: float = 0.0,
    z: float = 0.0,
    trim: float = 0.0,
) -> None:
    """wall panel w x h pierced by a pointed arch; depth gives the reveal; back closes it with a dark plane"""
    ps = arch_pts(aw, ah, n, rise)

    def q(a: float, b: float) -> tuple[float, float, float]:
        return (x + a, y, z + b)

    def k(a: float, b: float) -> Four:
        return (a + w / 2, z + b, w, z + h)

    c = [(-w / 2, 0), (-aw / 2, 0), (-aw / 2, h), (-w / 2, h), (aw / 2, 0), (w / 2, 0), (w / 2, h), (aw / 2, h)]
    bs.add([q(*p) for p in c], [(0, 1, 2, 3), (4, 5, 6, 7)], mat, q=[k(*p) for p in c])
    a_all = ps[1:-1]
    v = [q(a, b) for a, b in a_all] + [q(a, h) for a, _b in a_all]
    m = len(a_all)
    bs.add(
        vs=v,
        fs=[(i, i + 1, m + i + 1, m + i) for i in range(m - 1)],
        mat=mat,
        q=[k(a, b) for a, b in a_all] + [k(a, h) for a, _b in a_all],
    )
    if depth:
        v = [(x + a, y, z + b) for a, b in ps] + [(x + a, y + depth, z + b) for a, b in ps]
        m = len(ps)
        bs.add(v, [(i + 1, i, m + i, m + i + 1) for i in range(m - 1)], TR)
    if back is not None:
        bs.add(
            vs=[(x + a, y + depth - 0.02, z + b) for a, b in ps],
            fs=[tuple(range(len(ps)))[::-1]],
            mat=back,
            q=[(a, b, aw, ah) for a, b in ps],
        )
    if trim:
        o = arch_pts(aw + 2 * trim, ah + trim * 1.3, n, (rise or aw * 0.92) + trim)
        t = trim * 0.45
        m = len(ps)
        v = (
            [(x + a, y - t, z + b) for a, b in ps]
            + [(x + a, y - t, z + b) for a, b in o]
            + [(x + a, y, z + b) for a, b in o]
            + [(x + a, y, z + b) for a, b in ps]
        )
        bs.add(
            vs=v,
            fs=[(i + 1, i, m + i, m + i + 1) for i in range(m - 1)]
            + [(m + i + 1, m + i, 2 * m + i, 2 * m + i + 1) for i in range(m - 1)]
            + [(i, i + 1, 3 * m + i + 1, 3 * m + i) for i in range(m - 1)],
            mat=TR,
        )

def arch_slab(
    b: MB,
    w: float,
    h: float,
    aw: float,
    ah: float,
    th: float,
    mat: int = W,
    n: int = 8,
    rise: float | None = None,
    trim: float = 0.0,
) -> None:
    """free-standing pierced wall of thickness th centred on y=0"""
    arch_wall(b, w, h, aw, ah, mat, th, None, n, rise, -th / 2, trim=trim)
    with b.at(rz=math.pi):
        arch_wall(b, w, h, aw, ah, mat, 0, None, n, rise, -th / 2, trim=trim)
    b.add(
        vs=[
            (-w / 2, -th / 2, 0),
            (-w / 2, -th / 2, h),
            (-w / 2, th / 2, h),
            (-w / 2, th / 2, 0),
            (w / 2, -th / 2, 0),
            (w / 2, -th / 2, h),
            (w / 2, th / 2, h),
            (w / 2, th / 2, 0),
        ],
        fs=[(0, 1, 2, 3), (4, 7, 6, 5), (1, 5, 6, 2)],
        mat=mat,
    )

def stroke(
    b: MB,
    x: float,
    y: float,
    z0: float,
    z1: float,
    w: float = 0.42,
    d: float = 0.32,
    mat: int = TR,
    cap: bool = True,
    up: float = 1.2,
) -> None:
    """pilaster strip that runs through the eaves and ends as a small upright stroke"""
    pier(b, x, y, z0, w, d, z1 - z0 + up, mat)
    if cap:
        box(b, x, y, z1 + up, w * 0.62, d * 0.62, up * 0.55, GO)

def buttress(
    b: MB, x: float, y: float, h: float, w: float = 1.4, d: float = 3.0, steps: int = 3, mat: int = W, pin: bool = True
) -> None:
    """stepped buttress leaning on the wall behind it (towards +y)"""
    for k in range(steps):
        dd = d * (1 - k / steps * 0.8)
        z0 = h * k / steps
        z1 = h * (k + 1) / steps
        prism(b, rect(x, y + d / 2 - dd / 2, w, dd), z0, z1, mat)
        nd = d * (1 - (k + 1) / steps * 0.8)
        if k < steps - 1:
            vs = [
                (x - w / 2, y + d / 2 - dd, z1),
                (x + w / 2, y + d / 2 - dd, z1),
                (x + w / 2, y + d / 2 - nd, z1 + (dd - nd) * 1.3),
                (x - w / 2, y + d / 2 - nd, z1 + (dd - nd) * 1.3),
            ]
            b.add(
                vs=[*vs, (x - w / 2, y + d / 2 - nd, z1), (x + w / 2, y + d / 2 - nd, z1)],
                fs=[(0, 1, 2, 3), (0, 3, 4), (1, 5, 2)],
                mat=TR,
            )
    if pin:
        pinnacle(b, x, y + d / 2 - d * (1 - (steps - 1) / steps * 0.8) / 2, h, w * 0.9, w * 4.2)

def pinnacle(b: MB, x: float, y: float, z: float, w: float, h: float) -> None:
    box(b, x, y, z, w, w, h * 0.34, W)
    p = rect(x, y, w, w)
    band(b, p, z + h * 0.30, h * 0.06, w * 0.12)
    spire(b, p, z + h * 0.36, h * 0.52, TR, ov=w * 0.05, fin=False)
    box(b, x, y, z + h * 0.84, w * 0.16, w * 0.16, h * 0.22, GO)

def balustrade(
    bs: MB,
    pts: Sequence[Row],
    h: float = 1.05,
    sp: float = 1.1,
    mat: int = TR,
    closed: bool = False,
    post: float = 0.24,
) -> None:
    ps = [np.asarray(p, float) for p in pts]
    ps = [*ps, ps[0]] if closed else ps
    for a, b in pairwise(ps):
        n = max(1, round(float(np.linalg.norm(b - a)) / sp))
        bar(bs, a + np.array([0, 0, h - 0.12]), b + np.array([0, 0, h - 0.12]), 0.34, mat, 0.2)
        bar(bs, a + np.array([0, 0, 0.12]), b + np.array([0, 0, 0.12]), 0.30, mat, 0.2)
        for k in range(n):
            p = a + (b - a) * (k + 0.5) / n
            box(bs, p[0], p[1], p[2] + 0.1, post, post, h - 0.25, mat, top=False, lite=True)

def stairs(b: MB, w: float, n: int, rise: float = 0.17, run: float = 0.32, mat: int = PV, cheek: bool = True) -> None:
    """goes down towards -y from (0,0,0)"""
    k = np.arange(n, dtype=float)[:, None]
    y0, y1, z0, z1 = -k * run, -(k + 1) * run, -k * rise, -(k + 1) * rise
    o = np.ones_like(y0) * w / 2

    def c(x: F64, y: F64, z: F64) -> F64:
        return np.concatenate([x, y, z], 1)

    b.quads(np.stack([c(-o, y1, z0), c(o, y1, z0), c(o, y0, z0), c(-o, y0, z0)], 1), mat)
    b.quads(np.stack([c(-o, y1, z1), c(o, y1, z1), c(o, y1, z0), c(-o, y1, z0)], 1), mat)
    if cheek:
        for sx in (-1, 1):
            x = sx * (w / 2 + 0.35)
            vs = [
                (x - 0.35, 0, 0.55),
                (x + 0.35, 0, 0.55),
                (x + 0.35, -n * run, -n * rise + 0.55),
                (x - 0.35, -n * run, -n * rise + 0.55),
                (x - 0.35, 0, -n * rise - 2),
                (x + 0.35, 0, -n * rise - 2),
                (x + 0.35, -n * run, -n * rise - 2),
                (x - 0.35, -n * run, -n * rise - 2),
            ]
            b.add(vs, [(3, 2, 1, 0), (0, 4, 7, 3), (2, 6, 5, 1), (3, 7, 6, 2)], TR)
            pier(b, x, -n * run - 0.4, -n * rise - 2, 1.0, 1.0, 3.4, TR)
            box(b, x, -n * run - 0.4, -n * rise + 1.4, 0.3, 0.3, 1.6, GO)

# ---------------------------------------------------------------- cloth
def flag(b: MB, w: float, h: float, ph: float = 0.0, mat: int = CO, amp: float = 0.18) -> None:
    """streaming to +x from a pole at the origin"""
    n = 7
    vs: list[Point] = []
    for i in range(n + 1):
        u = i / n
        y = amp * w * u * math.sin(ph + u * 5.2)
        vs += [
            (u * w, y, -h * 0.02 * u * 3 + 0.05 * w * u * math.sin(ph * 1.7 + u * 3)),
            (u * w, y, -h + h * 0.28 * u + 0.05 * w * u * math.sin(ph * 1.7 + u * 3)),
        ]
    b.add(vs, [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(n)], mat, True)

def mast(
    b: MB,
    x: float,
    y: float,
    z: float,
    h: float,
    fw: float = 4.0,
    fh: float = 2.2,
    ph: float = 0.0,
    mat: int = CO,
    rz: float = 0.35,
) -> None:
    box(b, x, y, z, 0.16, 0.16, h, GO)
    with b.at((x, y, z + h - 0.2), rz):
        flag(b, fw, fh, ph, mat)

def banner(
    b: MB, x: float, z: float, w: float, h: float, y: float = 0.0, mat: int = CO, tail: float = 0.14, bow: float = 0.25
) -> None:
    """hanging swallow-tail with gold hems, slightly bellied"""
    n = 6
    vs: list[Point] = []
    for j in range(n + 1):
        v = j / n
        yy = y - 0.12 - bow * math.sin(v * 2.6) * w * 0.12
        for a in (-0.5, -0.42, 0, 0.42, 0.5):
            vs.append(
                (
                    x + a * w,
                    yy - (0.06 * w if a == 0 else 0),
                    z - v * h * (1 - tail) - (tail * h * abs(a) * 2 if j == n else 0),
                )
            )
    fs = [(j * 5 + i + 5, j * 5 + i + 6, j * 5 + i + 1, j * 5 + i) for j in range(n) for i in range(4)]
    b.add(vs, fs, [GO if i in (0, 3) else mat for _j in range(n) for i in range(4)], False)
    box(b, x, y - 0.15, z - 0.05, w * 1.15, 0.16, 0.18, GO)

def awning(bs: MB, x: float, z: float, w: float, out: float = 1.7, drop: float = 0.75, y: float = 0.0) -> None:
    """striped cloth over a shop front: three sagging strips and a scalloped valance on two iron stays"""
    r = bs.rng.random()
    n = 3
    xs = np.linspace(-w / 2, w / 2, n * 2 + 1)
    ps: list[list[Point]] = []
    qs: list[list[Four]] = []

    def sag(a: float) -> float:
        return -0.05 * (1 - (a / (w / 2)) ** 2)

    for a, b in pairwise(xs):
        ps.append(
            [
                (x + a, y - out, z - drop + sag(a)),
                (x + b, y - out, z - drop + sag(b)),
                (x + b, y - 0.03, z),
                (x + a, y - 0.03, z),
            ]
        )
        qs.append([(a, 0, w, 1), (b, 0, w, 1), (b, out, w, 1), (a, out, w, 1)])
        ps.append(
            [
                (x + a, y - out - 0.01, z - drop - 0.26 + sag(a)),
                (x + b, y - out - 0.01, z - drop - 0.26 + sag(b)),
                (x + b, y - out - 0.01, z - drop + sag(b)),
                (x + a, y - out - 0.01, z - drop + sag(a)),
            ]
        )
        qs.append([(a, -0.26, w, 1), (b, -0.26, w, 1), (b, 0, w, 1), (a, 0, w, 1)])
    bs.quads(ps, AW, qs, rnd=r)
    for s in (-1, 1):
        bar(bs, (x + s * w * 0.48, y - out, z - drop - 0.02), (x + s * w * 0.48, y - 0.02, z - drop - 0.45), 0.035, IR)

def laundry(bs: MB, p: Row, q: Row, sag: float = 0.25) -> None:
    """a line between two points with washing on it"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    ls = np.linalg.norm(q - p)

    def at(t: float) -> F64:
        return p + (q - p) * t - np.array((0, 0, 4 * sag * t * (1 - t)))

    for a, b in ((0, 0.33), (0.33, 0.67), (0.67, 1)):
        bar(bs, at(a), at(b), 0.018, WD)
    t = 0.06
    r = bs.rng
    while t < 0.9:
        w = r.uniform(0.35, 1.15) / ls
        h = r.uniform(0.55, 1.25) * (1 if w * ls > 0.5 else 0.8)
        a, b = at(t), at(min(t + w, 0.95))
        d = np.array((0, 0, 1.0))
        s = np.cross((b - a) / np.linalg.norm(b - a), d) * r.uniform(-0.12, 0.12)
        w_ = w * ls
        bs.quads(
            p=[
                [a - d * h * 0.5 + s * 0.5, b - d * h * 0.5 + s * 0.6, b, a],
                [a - d * h + s * 1.6, b - d * h + s * 1.3, b - d * h * 0.5 + s * 0.6, a - d * h * 0.5 + s * 0.5],
            ],
            mat=LN,
            q=[
                [(-w_ / 2, h / 2, w_, h), (w_ / 2, h / 2, w_, h), (w_ / 2, h, w_, h), (-w_ / 2, h, w_, h)],
                [(-w_ / 2, 0, w_, h), (w_ / 2, 0, w_, h), (w_ / 2, h / 2, w_, h), (-w_ / 2, h / 2, w_, h)],
            ],
            rnd=r.random(),
        )
        t += w + r.uniform(0.03, 0.12) / ls * 4

# ---------------------------------------------------------------- green
def _tufts(bs: MB, cs: F64, ns: F64, s: F64, mat: int = GR, up: float = 0.35) -> None:
    """loose leaves: small bent lozenges at points cs with normals ns, size s (n,)"""
    n = len(cs)
    r = bs.rng
    t = np.cross(ns, r.normal(size=(n, 3)))
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    b = np.cross(ns, t) + np.array((0, 0, up))
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
    s = np.asarray(s)[:, None]
    o = cs + ns * s * 0.12
    bs.quads(
        p=np.stack(
            [
                o - b * s * 0.62,
                o + t * s * 0.46 - b * s * 0.06 + ns * s * 0.22,
                o + b * s * 0.86 + ns * s * 0.10,
                o - t * s * 0.46 + b * s * 0.05 + ns * s * 0.05,
            ],
            1,
        ),
        mat=mat,
        rnd=r.random(n),
    )

def cypress(b: MB, x: float, y: float, z: float, h: float, fine: bool = False) -> None:
    """flame of dark scales: a ragged body and tongues that stand off it. fine: the model that is instanced, fifteen
    hundred sprays"""
    r = h * 0.098 * (0.88 if fine else 1)
    k = b.rng
    n = 9
    ts = np.array([0, 0.03, 0.10, 0.20, 0.32, 0.45, 0.58, 0.70, 0.82, 0.92, 1.0])
    pr = np.array([0.30, 0.62, 0.92, 1.04, 1.02, 0.95, 0.83, 0.66, 0.44, 0.22, 0.02])
    a0 = k.random() * 6
    ph = k.uniform(0, 6, 3)
    rs: list[F64] = []
    for t, p in zip(ts, pr):
        a = a0 + 2 * np.pi * np.arange(n) / n + t * 1.1
        q = (
            r
            * p
            * (
                1
                + 0.17 * np.sin(a * 3 + ph[0] + t * 7)
                + 0.10 * np.sin(a * 5 + ph[1] - t * 11)
                + k.normal(size=n) * 0.055
            )
        )
        rs.append(
            np.c_[
                x + np.cos(a) * q,
                y + np.sin(a) * q,
                np.full(n, z + h * (0.03 + 0.97 * t)) + k.normal(size=n) * h * 0.008,
            ]
        )
    rings(b, rs, GR, True)
    m = 1500 if fine else 46
    t = k.beta(1.1, 1.5, m) * 0.93 + 0.03
    a = k.uniform(0, 6.283, m)
    q = r * np.interp(t, ts, pr)
    ns: F64 = np.c_[np.cos(a), np.sin(a), np.full(m, 0.25)]
    ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    c = np.c_[x + np.cos(a) * q * 0.96, y + np.sin(a) * q * 0.96, z + h * (0.03 + 0.97 * t)]
    _tufts(
        bs=b,
        cs=c + ns * (k.random(m) * r * 0.16)[:, None] if fine else c,
        ns=ns,
        s=(k.uniform(0.17, 0.36, m) if fine else h * k.uniform(0.045, 0.085, m)) * (1.15 - 0.6 * t),
        up=2.2,
    )

def _crown(
    b: MB, c: Row, r: float, flat: float = 1.0, m: int = 40, n: int = 8, mat: int = GR, fine: bool = False
) -> None:
    k = b.rng
    r0 = r
    r = r * (0.80 if fine else 1)
    a = k.random() * 6
    ls: list[F64] = []
    ph = k.uniform(0, 6, 4)
    for e in np.linspace(-1.25, 1.45, 6):
        t = a + 2 * np.pi * np.arange(n) / n
        q = 1 + 0.13 * np.sin(3 * t + ph[0] + e * 4) + 0.09 * np.sin(5 * t + ph[1] - e * 3) + k.normal(size=n) * 0.05
        ls.append(
            np.c_[
                c[0] + np.cos(t) * math.cos(e) * r * q,
                c[1] + np.sin(t) * math.cos(e) * r * q,
                c[2] + math.sin(e) * r * flat * q,
            ]
        )
    rings(b, ls, mat, True, cap1=True)
    ns = k.normal(size=(m, 3))
    ns[:, 2] = np.abs(ns[:, 2]) * 0.9 - 0.15
    ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    _tufts(
        bs=b,
        cs=np.asarray(c)
        + ns
        * np.array((1, 1, flat))
        * ((r * 0.96 + (r0 - r) * 1.3 * k.random(m) ** 1.4)[:, None] if fine else r * 0.98),
        ns=ns,
        s=k.uniform(0.17, 0.34, m) if fine else r * k.uniform(0.22, 0.42, m),
        mat=mat,
    )

def tree(b: MB, x: float, y: float, z: float, h: float, fine: bool = False) -> None:
    """round street tree: leaning trunk, four or five clumps of leaves"""
    k = b.rng
    lf = (300, 0.80) if fine else (26, 1.0)
    e = np.array((x, y, z)) + np.array((k.normal() * 0.05, k.normal() * 0.05, 0.55)) * h
    bar(b, (x, y, z), e, h * 0.055, WD)
    m = int(k.integers(4, 6))
    for i in range(m):
        r = h * k.uniform(0.17, 0.25) * (1.15 if i == 0 else 1)
        a = k.random() * 6.28
        q = 0 if i == 0 else h * k.uniform(0.14, 0.22)
        c = e + np.array((math.cos(a) * q, math.sin(a) * q, h * (0.12 + 0.20 * (i == 0) + k.uniform(0, 0.12))))
        _crown(b, c, r, 0.86, lf[0], 7, fine=fine)
        if i:
            bar(b, e - (0, 0, h * 0.12), c, h * 0.025, WD)

def pine(b: MB, x: float, y: float, z: float, h: float, fine: bool = False) -> None:
    """umbrella pine: bare leaning trunk, flat dark crown"""
    k = b.rng
    lf = 330 if fine else 24
    e = np.array((x + k.normal() * h * 0.06, y + k.normal() * h * 0.06, z + h * 0.74))
    m = (np.array((x, y, z)) + e) / 2 + k.normal(size=3) * h * 0.02
    bar(b, (x, y, z), m, h * 0.05, WD)
    bar(b, m, e, h * 0.042, WD)
    for i in range(5):
        a = i * 2 * math.pi / 5 + k.random()
        q = h * 0.19
        c = e + np.array((math.cos(a) * q, math.sin(a) * q, h * 0.10 + k.normal() * h * 0.015))
        _crown(b, c, h * 0.17, 0.42, lf, 7, fine=fine)
        bar(b, e - (0, 0, h * 0.10), c, h * 0.02, WD)
    _crown(b, e + np.array((0, 0, h * 0.15)), h * 0.19, 0.42, lf, 7, fine=fine)

def ivy(b: MB, x: float, w: float, h: float, y: float = 0.0, n: int = 120, flower: bool = False) -> None:
    """climber on a wall in the plane y: denser at the foot and along three stems"""
    k = b.rng
    st = k.uniform(-0.42, 0.42, 3) * w
    i = k.integers(0, 3, n)
    n = n * 3
    i = k.integers(0, 3, n)
    t = k.beta(1.0, 1.5, n)
    xs = x + st[i] + k.normal(size=n) * w * (0.05 + 0.13 * t) + np.sin(t * 5 + i) * w * 0.08
    xs = np.clip(xs, x - w / 2, x + w / 2)
    c = np.c_[xs, np.full(n, y - 0.05) - k.random(n) * 0.10, t * h * (0.75 + 0.25 * np.cos((xs - x) / w * 3)) + 0.1]
    ns: F64 = np.c_[k.normal(size=n) * 0.4, -np.ones(n), k.random(n) * 0.5]
    ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    _tufts(b, c, ns, k.uniform(0.15, 0.30, n))
    if flower:
        j = k.random(n) < 0.22
        _tufts(b, c[j] + np.array([0, -0.07, 0]), ns[j], k.uniform(0.14, 0.24, j.sum()), BL)

def flowerbox(b: MB, x: float, z: float, w: float, y: float = 0.0) -> None:
    k = b.rng
    box(b, x, y - 0.18, z, w, 0.24, 0.20, WD, lite=True)
    n = int(w * 11)
    c = np.c_[x + k.uniform(-0.48, 0.48, n) * w, y - 0.18 + k.normal(size=n) * 0.08, z + 0.22 + k.random(n) * 0.14]
    ns = k.normal(size=(n, 3)) * [1, 1, 0.4] + np.array([0, -0.5, 0.8])
    ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    j = k.random(n) < 0.5
    _tufts(b, c[j], ns[j], k.uniform(0.16, 0.26, j.sum()))
    _tufts(b, c[~j] + np.array([0, 0, 0.05]), ns[~j], k.uniform(0.10, 0.17, (~j).sum()), BL)

# ---------------------------------------------------------------- people and their things
def person(bs: MB, x: float, y: float, z: float, h: float = 1.72, rz: float = 0.0) -> None:
    """citizen, about seventy faces: gown or trousers, coat, arms, head, sometimes a hat, a basket or a cloak. Clothes
    take their colour from `rnd`"""
    k = bs.rng
    s = h / 1.72
    el = (1.0, 0.72)
    gown = k.random() < 0.55
    a = k.random()
    b = (a + k.uniform(0.15, 0.8)) % 1
    st = k.uniform(-0.13, 0.13)

    def tube(
        pr: Sequence[tuple[float, float]], m: int, rnd: float, n: int = 7, o: tuple[float, float] = (0, 0)
    ) -> None:
        a_ = np.arange(n) * 2 * math.pi / n
        m_ = len(pr)
        bs.add(
            vs=np.concatenate(
                [np.c_[o[0] + np.cos(a_) * r * el[0], o[1] + np.sin(a_) * r * el[1], np.full(n, q_)] for r, q_ in pr]
            ),
            fs=[
                (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
                for j in range(m_ - 1)
                for i in range(n)
            ]
            + [tuple(range((m_ - 1) * n, m_ * n))],
            mat=m,
            smooth=True,
            rnd=rnd,
        )

    with bs.at((x, y, z), rz, s):
        if gown:
            tube([(0.27, 0.02), (0.22, 0.45), (0.15, 0.98)], FK, a)
        else:
            for sx in (-1, 1):
                bar(bs, (sx * 0.09, sx * st, 0), (sx * 0.075, 0, 0.92), 0.135, FK, 0.15)
        tube([(0.175, 0.88 if gown else 0.78), (0.145, 1.05), (0.185, 1.32), (0.17, 1.42), (0.06, 1.49)], FK, b)
        for sx in (-1, 1):
            bar(
                bs=bs,
                p=(sx * 0.20, 0, 1.40),
                q=(sx * (0.25 + k.random() * 0.05), -0.05 - 0.22 * k.random(), 0.98 + 0.12 * k.random()),
                w=0.082,
                mat=FK,
            )
        tube([(0.045, 1.46), (0.095, 1.53), (0.105, 1.62), (0.05, 1.72)], SK, b, 6)
        tube([(0.112, 1.60), (0.118, 1.67), (0.06, 1.745)], WD if k.random() < 0.7 else DK, b, 6, (0, 0.012))
        e = k.random()
        if e < 0.22:
            tube([(0.23, 1.665), (0.225, 1.68), (0.11, 1.70), (0.10, 1.80)], LN, a, 8)
        elif e < 0.36:
            tube([(0.17, 0.62), (0.20, 0.80)], WD, 0.5, 7, (0.30, -0.12))
        elif e < 0.5:
            tube([(0.30, 0.18), (0.24, 0.8), (0.215, 1.3), (0.10, 1.48)], FK, (b + 0.4) % 1, 7, (0, 0.05))

def lamp(b: MB, x: float, y: float, z: float, h: float = 4.2) -> None:
    """lantern: stone foot, iron post, four gold bars round a slender upright light"""
    pier(b, x, y, z, 0.46, 0.46, 0.5, TR, 0.06)
    box(b, x, y, z + 0.5, 0.13, 0.13, h - 1.45, IR)
    lantern(b, x, y, z + h - 0.95, 1.0, 0.30)

def lantern(bs: MB, x: float, y: float, z: float, h: float, w: float) -> None:
    """gold cage with the upright stroke of light in it"""
    box(bs, x, y, z, w * 1.15, w * 1.15, h * 0.07, GO, lite=True)
    box(bs, x, y, z + h * 0.07, w * 0.34, w * 0.34, h * 0.72, LT, lite=True)
    for a in (-1, 1):
        for b in (-1, 1):
            box(
                b=bs,
                cx=x + a * w * 0.44,
                cy=y + b * w * 0.44,
                z0=z + h * 0.05,
                w=w * 0.10,
                d=w * 0.10,
                h=h * 0.80,
                mat=GO,
                top=False,
                lite=True,
            )
    box(bs, x, y, z + h * 0.84, w * 1.3, w * 1.3, h * 0.05, GO, lite=True)
    v = [(x + a * w * 0.6, y + b * w * 0.6, z + h * 0.89) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))] + [
        (x, y, z + h * 1.12)
    ]
    bs.add(v, [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], GO)
    box(bs, x, y, z + h * 1.08, w * 0.12, w * 0.12, h * 0.22, GO, lite=True)

def crate(b: MB, x: float, y: float, z: float, s: float, rz: float = 0.0, fill: int | None = None) -> None:
    with b.at((x, y, z), rz):
        box(b, 0, 0, 0, s, s * 0.72, s * 0.52, WD, top=False if fill is not None else None, lite=True)
        if fill is not None:
            k = b.rng
            n = 9
            _tufts(
                bs=b,
                cs=np.c_[k.uniform(-0.38, 0.38, n) * s, k.uniform(-0.27, 0.27, n) * s, np.full(n, s * 0.5)],
                ns=np.tile([0, 0, 1.0], (n, 1)) + k.normal(size=(n, 3)) * 0.25,
                s=np.full(n, s * 0.30),
                mat=fill,
                up=0,
            )

def barrel(b: MB, x: float, y: float, z: float, s: float = 1.0) -> None:
    lathe(
        bs=b,
        prof=[(0.27 * s, z), (0.34 * s, z + 0.28 * s), (0.34 * s, z + 0.55 * s), (0.27 * s, z + 0.85 * s)],
        n=9,
        mat=WD,
        cx=x,
        cy=y,
    )
    lathe(b, [(0.352 * s, z + 0.30 * s), (0.352 * s, z + 0.36 * s)], 9, IR, cx=x, cy=y, smooth=False)

def stall(seed: int) -> Tpl:
    """market stall: four poles, pitched striped cloth, a counter with crates, sacks and the seller"""
    bs = MB(seed)
    k = bs.rng
    w, d, h = k.uniform(2.6, 3.6), 1.9, 2.35
    r = k.random()
    for a in (-1, 1):
        for b in (-1, 1):
            bar(bs, (a * w * 0.48, b * d * 0.5, 0), (a * w * 0.48, b * d * 0.5, h if b < 0 else h + 0.25), 0.07, WD)
    xs = np.linspace(-w / 2 - 0.12, w / 2 + 0.12, 7)
    ps: list[list[Point]] = []
    qs: list[list[Four]] = []
    for a, b in pairwise(xs.tolist()):
        for y0, y1, z0, z1 in (
            (-d * 0.5 - 0.45, 0.05, h - 0.22, h + 0.62),
            (d * 0.5 + 0.30, 0.05, h + 0.02, h + 0.62),
        ):
            e = [(a, y0, z0), (b, y0, z0), (b, y1, z1), (a, y1, z1)]
            ps.append(e if y0 < 0 else e[::-1])
            g: list[Four] = [(a, 0, w, 1), (b, 0, w, 1), (b, 1.5, w, 1), (a, 1.5, w, 1)]
            qs.append(g if y0 < 0 else g[::-1])
        ps.append(
            [
                (a, -d * 0.5 - 0.45, h - 0.46),
                (b, -d * 0.5 - 0.45, h - 0.46),
                (b, -d * 0.5 - 0.45, h - 0.22),
                (a, -d * 0.5 - 0.45, h - 0.22),
            ]
        )
        qs.append([(a, -0.24, w, 1), (b, -0.24, w, 1), (b, 0, w, 1), (a, 0, w, 1)])
    bs.quads(ps, AW, qs, rnd=r)
    box(bs, 0, -d * 0.28, 0, w * 0.94, 0.72, 0.86, WD, lite=True)
    bs.quads(
        p=[
            [
                (-w * 0.47, -d * 0.28 - 0.37, 0.15),
                (w * 0.47, -d * 0.28 - 0.37, 0.15),
                (w * 0.47, -d * 0.28 - 0.37, 0.88),
                (-w * 0.47, -d * 0.28 - 0.37, 0.88),
            ]
        ],
        mat=LN,
        q=[[(-w / 2, 0, w, 0.8), (w / 2, 0, w, 0.8), (w / 2, 0.8, w, 0.8), (-w / 2, 0.8, w, 0.8)]],
    )
    for x in np.arange(-w * 0.40, w * 0.41, 0.62):
        crate(bs, x, -d * 0.28, 0.86, 0.56, k.normal() * 0.06, [GR, BL, AP, BL, GR][int(k.integers(5))])
    for _j in range(int(k.integers(2, 5))):
        crate(
            b=bs,
            x=k.uniform(-0.7, 0.7) * w,
            y=k.choice([-1, 1]) * d * k.uniform(0.62, 0.85),
            z=0,
            s=k.uniform(0.5, 0.75),
            rz=k.random() * 3,
        )
    person(bs, k.uniform(-0.25, 0.25) * w, 0.25, 0, k.uniform(1.6, 1.8), 0.0)
    person(bs, k.uniform(-0.4, 0.4) * w, -d * 0.5 - 0.8, 0, k.uniform(1.6, 1.8), math.pi + k.normal() * 0.4)
    return bs.freeze()

def cafe(seed: int) -> Tpl:
    """parasol, round table, chairs, two guests"""
    b = MB(seed)
    k = b.rng
    n = 8
    rs = 1.55
    z = 2.25
    r = k.random()
    a = np.arange(n + 1) * 2 * math.pi / n
    box(b, 0, 0, 0, 0.05, 0.05, 2.85, WD, lite=True)
    ps = [
        [
            (rs * math.cos(p), rs * math.sin(p), z),
            (rs * math.cos(q), rs * math.sin(q), z),
            (0, 0, z + 0.62),
            (0, 0, z + 0.62),
        ]
        for p, q in pairwise(a)
    ]
    b.quads(
        p=ps,
        mat=AW,
        q=[
            [(i * 0.6, 0, 9, 1), (i * 0.6 + 0.6, 0, 9, 1), (i * 0.6 + 0.3, 1.6, 9, 1), (i * 0.6 + 0.3, 1.6, 9, 1)]
            for i in range(n)
        ],
        rnd=r,
    )
    lathe(b, [(0.42, 0.70), (0.44, 0.74), (0.42, 0.76)], 9, LN)
    box(b, 0, 0, 0, 0.08, 0.08, 0.72, IR, lite=True)
    for i in range(3):
        q = i * 2.1 + k.random()
        x, y = 0.85 * math.cos(q), 0.85 * math.sin(q)
        box(b, x, y, 0.42, 0.40, 0.40, 0.05, WD, lite=True)
        for s in (-1, 1):
            for t in (-1, 1):
                bar(b, (x + s * 0.17, y + t * 0.17, 0), (x + s * 0.17, y + t * 0.17, 0.42), 0.04, WD)
        if i < 2:
            person(b, x, y, -0.32, 1.66, q + math.pi / 2)
    return b.freeze()

def pigeons(seed: int, n: int = 26, rs: float = 3.0) -> Tpl:
    """a handful of pigeons on the pavement, six faces each"""
    b = MB(seed)
    k = b.rng
    vs = np.array(
        [
            (-0.16, 0, 0.10),
            (0, 0.055, 0.10),
            (0.10, 0, 0.12),
            (0, -0.055, 0.10),
            (0, 0, 0.17),
            (0.13, 0, 0.21),
            (-0.02, 0, 0.03),
        ]
    )
    fs = [(0, 4, 1), (0, 3, 4), (1, 4, 2), (4, 3, 2), (2, 4, 5), (0, 1, 6), (0, 6, 3), (1, 2, 6), (6, 2, 3)]
    for _i in range(n):
        r = rs * abs(k.normal()) * 0.6
        q = k.uniform(0, 6.28)
        b.st.append(b.st[-1] @ mat4((r * math.cos(q), r * math.sin(q), 0), k.uniform(0, 6.28), k.uniform(0.9, 1.25)))
        b.add(vs, fs, IR if k.random() < 0.7 else LN, True)
        _ = b.st.pop()
    return b.freeze()

def planter(seed: int, w: float = 1.5) -> Tpl:
    b = MB(seed)
    k = b.rng
    prism(b, crect(0, 0, w, 0.8, 0.07), 0, 0.55, TR)
    n = int(110 * w)
    c = np.c_[k.uniform(-0.46, 0.46, n) * w, k.normal(size=n) * 0.17, 0.56 + k.random(n) ** 1.4 * 0.55]
    ns = k.normal(size=(n, 3)) + np.array([0, 0, 1.2])
    ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    j = k.random(n) < 0.72
    _tufts(b, c[j], ns[j], k.uniform(0.12, 0.24, j.sum()))
    _tufts(b, c[~j] + np.array([0, 0, 0.10]), ns[~j], k.uniform(0.08, 0.15, (~j).sum()), BL)
    return b.freeze()

def well(seed: int) -> Tpl:
    """octagonal well with an iron arch"""
    b = MB(seed)
    prism(b, ngon(8, 2.0), 0, 0.18, TR)
    prism(b, ngon(8, 1.6), 0.18, 0.36, TR)
    lathe(b, [(0.95, 0.36), (0.92, 0.5), (0.78, 0.7), (0.80, 1.05), (0.98, 1.18), (0.98, 1.30)], 12, TR)
    b.add([(0.8 * math.cos(a), 0.8 * math.sin(a), 1.305) for a in np.arange(12) * math.pi / 6], [tuple(range(12))], DK)
    a_all = [(1.0 * math.cos(t), 0, 1.3 + 1.25 * math.sin(t)) for t in np.linspace(0, math.pi, 9)]
    for p, q in pairwise(a_all):
        bar(b, p, q, 0.05, IR)
    box(b, 0, 0, 2.55, 0.09, 0.09, 0.7, GO, lite=True)
    return b.freeze()

def column(seed: int, h: float = 11.0) -> Tpl:
    """votive column with a gold stroke on top"""
    b = MB(seed)
    for k in range(3):
        prism(b, ngon(8, 2.3 - 0.45 * k), 0.3 * k, 0.3 * k + 0.3, TR)
    pier(b, 0, 0, 0.9, 1.35, 1.35, 1.4, TR, 0.12)
    lathe(
        bs=b,
        prof=[
            (0.62, 2.3),
            (0.66, 2.45),
            (0.50, 2.65),
            (0.47, h * 0.55),
            (0.42, h - 1.0),
            (0.56, h - 0.75),
            (0.72, h - 0.35),
            (0.72, h - 0.1),
        ],
        n=14,
        mat=TR,
    )
    box(b, 0, 0, h - 0.1, 1.3, 1.3, 0.28, TR)
    box(b, 0, 0, h + 0.18, 0.34, 0.34, 2.6, GO)
    return b.freeze()

def bollard(b: MB, x: float, y: float, z: float) -> None:
    lathe(
        bs=b,
        prof=[
            (0.19, z),
            (0.17, z + 0.08),
            (0.125, z + 0.42),
            (0.13, z + 0.55),
            (0.20, z + 0.62),
            (0.17, z + 0.72),
            (0.05, z + 0.76),
        ],
        n=8,
        mat=IR,
        cx=x,
        cy=y,
    )

def pole(b: MB, x: float, y: float, z: float, h: float = 5.2) -> None:
    """mooring pole, worn and leaning, with a painted head"""
    k = b.rng
    e = (x + k.normal() * 0.16, y + k.normal() * 0.16, z + h)
    m = [(p + (q - p) * 0.72) for p, q in zip((x, y, z), e)]
    bar(b, (x, y, z), m, 0.24, WD)
    bar(b, m, e, 0.25, AW)
    lathe(b, [(0.17, e[2]), (0.13, e[2] + 0.16), (0.02, e[2] + 0.24)], 7, GO, cx=e[0], cy=e[1])

# ---------------------------------------------------------------- building types
def kerb(b: MB, x0: float, x1: float, y: float, out: float = 0.55, z: float = 0.035) -> None:
    """drain and threshold stones along the foot of a front"""
    b.quads(
        p=[
            [(x0, y - out, z), (x1, y - out, z), (x1, y + 0.02, z), (x0, y + 0.02, z)],
            [(x0, y - out, 0), (x1, y - out, 0), (x1, y - out, z), (x0, y - out, z)],
        ],
        mat=ST,
        q=[
            [(x0, 0, 2, 0), (x1, 0, 2, 0), (x1, out, 2, 0), (x0, out, 2, 0)],
            [(x0, 0, 2, 0), (x1, 0, 2, 0), (x1, 0.03, 2, 0), (x0, 0.03, 2, 0)],
        ],
    )

def house(
    seed: int, w: float = 9.5, d: float = 10.0, h: float = 12.5, style: str = "eaves", ground: str = "arcade"
) -> Tpl:
    """1. row house: arcaded ground floor, strokes, string courses, bell-cast tile roof, dormers, chimneys; plaster
    (two thirds with shutters) or stone, and the things people hang out of their windows"""
    bs = MB(seed)
    r = bs.rng
    p = rect(0, d / 2, w, d)
    ms = W if r.random() < 0.25 else PL
    nb = max(2, int(w / 3.1))
    bw = w / nb
    nf = max(1, int((h - 4.4) / 3.25))
    fh = (h - 4.4) / nf
    nw = max(2, int(w / 2.7))
    ww = w / nw
    big = r.random() < 0.35
    painted = ms == PL and r.random() < 0.78
    gs: list[Op] = []
    us: list[Op] = []
    for k in range(nb):
        x = -w / 2 + bw * (k + 0.5)
        if ground == "arcade":
            gs.append(Op(x, 0.05, bw * 0.64, 3.35, n=3, depth=1.25, f=0.17, t=0.11, pane=DK, sill=False, rev=ms))
        elif k == nb // 2:
            gs.append(Op(x, 0.05, 1.45, 3.05, depth=0.45, f=0.20, t=0.12, pane=SH, sill=False))
        elif ground == "shop":
            gs.append(Op(x, 0.62, bw * 0.62, 2.25, depth=0.40, f=0.14, pane=GL, rect=True))
        else:
            gs.append(Op(x, 1.2, 1.15, 1.85, shut=0 if not painted else int(r.choice([1, 1, 2, 3]))))
    facade(bs, w, -6, 4.0, gs, ms)
    for f in range(nf):
        z = 4.4 + f * fh + 0.75
        hh = fh - 1.35 if f < nf - 1 or nf == 1 else fh - 1.6
        for k in range(nw):
            wd = 1.15 if not big or f else 1.35
            us.append(
                Op(
                    x=-w / 2 + ww * (k + 0.5),
                    z=z,
                    w=wd,
                    h=hh,
                    depth=0.34,
                    f=0.13,
                    t=0.08,
                    shut=(int(r.choice([1, 1, 1, 1, 2, 3])) if painted and ww > wd * 2 + 0.3 else 0),
                )
            )
    facade(bs, w, 4.2, h, us, ms, ztop=h - 0.5)
    if r.random() < 0.55:
        z = 4.4 + 0.75
        e = ww * 0.5 * (nw - 1) + 0.9
        box(bs, 0, -0.62, z - 0.55, 2 * e, 1.25, 0.20, TR, bot=True)
        qs = [(-e, -0.05, z - 0.35), (-e, -1.2, z - 0.35), (e, -1.2, z - 0.35), (e, -0.05, z - 0.35)]
        for s in (-1, 1):
            box(bs, s * e * 0.8, -0.35, z - 0.95, 0.22, 0.7, 0.42, TR, lite=True)
        if r.random() < 0.5:
            balustrade(bs, qs, 0.95, 0.7, post=0.14)
        else:
            for a, b in pairwise(qs):
                a, b = np.array(a), np.array(b)
                bar(bs, a + np.array([0, 0, 0.95]), b + np.array([0, 0, 0.95]), 0.05, IR)
                bar(bs, a + np.array([0, 0, 0.10]), b + np.array([0, 0, 0.10]), 0.035, IR)
                m = max(2, int(np.linalg.norm(b - a) / 0.24))
                for i in range(m + 1):
                    bar(bs, a + (b - a) * i / m, a + (b - a) * i / m + np.array([0, 0, 0.95]), 0.022, IR)
    elif r.random() < 0.45:
        for o in us:
            if r.random() < 0.55:
                flowerbox(bs, o.x, o.z + 0.02, o.w + 0.15, -o.t)
    for rz, item, loc in (
        (math.pi, w, (0, d, 0)),
        (math.pi / 2, d, (w / 2, d / 2, 0)),
        (-math.pi / 2, d, (-w / 2, d / 2, 0)),
    ):
        m = max(2, int(item / 3.3))
        skew = r.uniform(-0.25, 0.25)
        os = [
            Op(
                x=-item / 2 + item / m * (k + 0.5) + skew * (k - (m - 1) / 2) * 0.5,
                z=4.4 + f * fh + 0.75,
                w=(1.0 if (k + f) % 5 else 0.72),
                h=(fh - 1.6 if (k + f) % 5 else 1.0),
                depth=0.30,
                f=0.12,
                t=0.06,
                shut=(int(r.choice([0, 1, 1, 1, 2, 3])) if painted else 0),
            )
            for f in range(nf)
            for k in range(m)
            if r.random() < (0.88 if rz > 3 else 0.74)
        ]
        dx = r.uniform(-0.25, 0.25) * item
        os.append(Op(dx, 0.05, 1.2, 2.5, depth=0.35, pane=SH, sill=False))
        os += [
            Op(x_, 1.35, 0.8, 1.25, depth=0.30, f=0.11, t=0.06, shut=(1 if painted and r.random() < 0.5 else 0))
            for x_ in (-item * 0.36, item * 0.36)
            if abs(x_ - dx) > 1.7 and r.random() < 0.7
        ]
        with bs.at(loc, rz):
            facade(bs, item, -6, h, os, ms, ztop=h - 0.5)
            e_ = r.random()
            kerb(bs, -item / 2, item / 2, 0, 0.45)
            if e_ < 0.22:
                laundry(
                    bs=bs,
                    p=(-item * 0.36, -0.75, 4.4 + (nf - 1) * fh + 0.7),
                    q=(item * 0.36, -0.75, 4.4 + (nf - 1) * fh + 0.9),
                )
            elif e_ < 0.36:
                ivy(
                    b=bs,
                    x=r.choice([-1, 1]) * item * 0.30,
                    w=item * 0.42,
                    h=h * r.uniform(0.5, 0.95),
                    y=0,
                    n=170,
                    flower=r.random() < 0.4,
                )
            elif e_ < 0.60:
                x_ = r.choice([-1, 1]) * (item / 2 - 0.5)
                bar(bs, (x_, -0.09, 0.1), (x_, -0.09, h - 0.45), 0.10, IR)
            elif e_ < 0.70:
                awning(bs, dx, 3.2, 2.2, 1.2, 0.45)
            if r.random() < 0.35:
                for o in os:
                    if o.z > 4 and r.random() < 0.5:
                        flowerbox(bs, o.x, o.z + 0.02, o.w + 0.12, -o.t)
            if r.random() < 0.40:
                x_ = r.uniform(-0.3, 0.3) * item
                box(bs, x_, -0.20, 2.7, 0.10, 0.40, 0.08, IR, lite=True)
                lantern(bs, x_, -0.42, 2.25, 0.62, 0.22)
    band(bs, p, 4.0, 0.38, 0.18)
    for x in (-w / 2 + 0.22, w / 2 - 0.22):
        stroke(bs, x, -0.10, 0, h, 0.44, 0.34, cap=True)
    kerb(bs, -w / 2, w / 2, 0)
    e = r.random()
    if w > 10.5:
        stroke(bs, 0, -0.10, 4.4, h, 0.36, 0.30)
    if ground == "shop":
        if e < 0.6:
            awning(bs, 0, 3.62, w * 0.84, r.uniform(1.5, 2.1))
        else:
            for g in gs:
                awning(bs, g.x, 3.55, g.w + 0.5, 1.35)
        z = 3.1
        x = -w / 2 + 0.5
        bar(bs, (x, -0.05, z + 0.75), (x, -1.0, z + 0.75), 0.05, IR)
        box(bs, x, -0.62, z, 0.07, 0.62, 0.62, WD, lite=True)
        box(bs, x, -0.62, z + 0.12, 0.10, 0.38, 0.38, GO, lite=True)
        for _ in range(int(r.integers(1, 4))):
            crate(
                b=bs,
                x=r.uniform(-0.42, 0.42) * w,
                y=-r.uniform(0.6, 1.1),
                z=0.03,
                s=r.uniform(0.5, 0.7),
                rz=r.random() * 3,
                fill=[GR, BL, AP][int(r.integers(3))],
            )
    elif e < 0.18:
        ivy(bs, r.choice([-1, 1]) * w * 0.32, w * 0.36, h * r.uniform(0.45, 0.85), 0, 150, r.random() < 0.5)
    elif e < 0.5:
        for s in (-1, 1):
            box(bs, s * 1.35 + 0 * x, -0.32, 0.035, 0.55, 0.42, 0.5, TR, lite=True)
        for s in (-1, 1):
            _crown(bs, (s * 1.35, -0.32, 0.95), 0.42, 0.9, 12, 6)
    if r.random() < 0.5:
        x = w / 2 - 0.62
        bar(bs, (x, -0.09, 0.1), (x, -0.09, h - 0.45), 0.10, IR)
    if ground == "door" and nf > 1 and r.random() < 0.4:
        laundry(bs, (-w * 0.40, -0.8, 4.4 + fh + 0.55), (w * 0.40, -0.8, 4.4 + fh + 0.7))
    cornice(bs, p, h - 0.55, 0.62, 0.42)
    rh = d * 0.5 * r.uniform(1.25, 1.6) if style == "eaves" else w * 0.5 * r.uniform(1.5, 2.0)
    if style == "eaves":
        gable_roof(bs, w, d, rh, cy=d / 2, z=h, og=0.15, wall=ms)
        for sx in (-1, 1):  # attic lights in the gables, a round one or a pair
            with bs.at((sx * w / 2, d / 2, 0), sx * math.pi / 2):
                e_ = r.random()
                if e_ < 0.45:
                    window(bs, 0, h + rh * 0.20, 0.80, 1.45, t=0.12, f=0.11, mull=False, wall=ms)
                elif e_ < 0.75:
                    for x_ in (-0.85, 0.85):
                        window(bs, x_, h + rh * 0.12, 0.62, 1.15, t=0.12, f=0.10, mull=False, wall=None)
                if r.random() < 0.3:
                    window(bs, 0, h + rh * 0.56, 0.42, 0.72, t=0.10, f=0.09, mull=False, wall=None, sill=False)
        nd = max(1, int(w / 4.4))
        kd = r.random()
        bare = kd < 0.3  # a third of the roofs have no dormers
        for k in range(nd if not bare else 0):
            x = -w / 2 + w / nd * (k + 0.5)
            with bs.at((x, d * 0.13, h + rh * 0.10)):
                prism(bs, rect(0, 0.9, 1.7, 1.8), 0, 2.0, ms, top=False)
                window(bs, 0, 0.35, 0.8, 1.5, y=0, t=0.12, f=0.12, mull=False, wall=None)
            with bs.at((x, d * 0.13 + 0.8, h + rh * 0.10 + 2.0), math.pi / 2):
                gable_roof(
                    bs=bs,
                    w=2.2,
                    d=2.0,
                    h=1.5,
                    ov=0.2,
                    og=0.12,
                    th=0.14,
                    ridge=True if k % 2 else False,
                    flare=False,
                    wall=ms,
                    sag=0,
                )
        _ = rh / (d / 2)
        if bare and r.random() < 0.6:  # skylight, or a wooden terrace over the ridge
            x = r.uniform(-0.25, 0.25) * w
            y0, y1 = d * 0.20, d * 0.32

            def tiles(y: float) -> float:
                return h + rh * y / (d / 2) + 0.26

            bs.quads(
                p=[
                    [
                        (x - 0.5, y0, tiles(y0)),
                        (x + 0.5, y0, tiles(y0)),
                        (x + 0.5, y1, tiles(y1)),
                        (x - 0.5, y1, tiles(y1)),
                    ]
                ],
                mat=GL,
                q=[[(-0.5, 0, 1, 1.4), (0.5, 0, 1, 1.4), (0.5, 1.4, 1, 1.4), (-0.5, 1.4, 1, 1.4)]],
            )
            for s in (-1, 1):
                bar(bs, (x + s * 0.55, y0, tiles(y0)), (x + s * 0.55, y1, tiles(y1)), 0.10, IR)
        elif bare:
            zt = h + rh + 0.55
            a, b = 1.7, 1.35
            cy = d / 2
            box(bs, 0, cy, zt, 2 * a, 2 * b, 0.12, WD, bot=True, lite=True)
            for s in (-1, 1):
                for t in (-1, 1):
                    bar(
                        bs=bs,
                        p=(s * a * 0.94, cy + t * b * 0.94, zt - rh * 0.45),
                        q=(s * a * 0.94, cy + t * b * 0.94, zt + 1.0),
                        w=0.10,
                        mat=WD,
                    )
            cs = [(-a, cy - b, zt + 1.0), (a, cy - b, zt + 1.0), (a, cy + b, zt + 1.0), (-a, cy + b, zt + 1.0)]
            for i in range(4):
                bar(bs, cs[i], cs[(i + 1) % 4], 0.08, WD)
            for i in range(4):
                low = np.array([0, 0, 0.45])
                bar(bs, np.array(cs[i]) - low, np.array(cs[(i + 1) % 4]) - low, 0.05, WD)
            if r.random() < 0.6:
                laundry(bs, np.array(cs[0]) + np.array([0.1, 0.4, 0.9]), np.array(cs[2]) + np.array([-0.1, -0.4, 0.9]))
            _crown(bs, (a * 0.6, cy + b * 0.5, zt + 0.5), 0.40, 0.9, 10, 6)
    else:
        with bs.at((0, d / 2, h), math.pi / 2):
            gable_roof(bs, d, w, rh, og=0.3, wall=ms)
        with bs.at((0, 0, h)):
            window(bs, 0, 0.7, 1.3, min(3.4, rh * 0.42), t=0.16, wall=ms)
        if rh > 8:
            window(bs, 0, h + rh * 0.55, 0.55, rh * 0.22, mull=False, wall=None)
        for x, k in ((-w * 0.24, 0.52), (w * 0.24, 0.52)):
            box(bs, x, -0.12, h + rh * k * 0.9, 0.3, 0.3, rh * 0.32, TR)
            box(bs, x, -0.12, h + rh * (k * 0.9 + 0.32), 0.18, 0.18, 0.7, GO)  # crow of strokes on the gable
    for k in range(1 + int(r.random() < 0.65) + int(r.random() < 0.25)):
        x = r.uniform(-0.38, 0.38) * w
        y = d * r.uniform(0.58, 0.80) if style == "eaves" else d * r.uniform(0.25, 0.85)
        x = x if style == "eaves" else (0.22 + 0.16 * r.random()) * w * r.choice([-1, 1])
        u = 1 - abs(y - d / 2) / (d / 2) if style == "eaves" else 1 - abs(x) / (w / 2)
        chimney(
            bs=bs,
            x=x,
            y=y,
            z0=h + rh * max(0, u - 0.25) * 0.9,
            z1=h + rh * min(1.05, u + 0.28) + 0.5,
            w=r.uniform(0.75, 1.1),
            d=r.uniform(0.62, 0.82),
            mat=PL if r.random() < 0.75 else W,
        )
    return bs.freeze()

def turret_house(seed: int, w: float = 10.5, d: float = 11.0, h: float = 13.0) -> Tpl:
    """2. corner house with a round stair turret and conical roof"""
    t = house(seed, w, d, h, "eaves", "door")
    b = MB(seed + 900)
    b.stamp(t, [(0, 0, 0)])
    x, y, r = -w / 2 + 0.6, 0.8, 2.3
    hs = h + 5.5
    m = PL if seed % 2 else W
    lathe(b, [(r * 1.08, -6), (r * 1.08, 1.0), (r, 1.3), (r, hs)], 16, m, rot=math.pi / 4, cx=x, cy=y)
    p = ngon(12, r, cx=x, cy=y)
    band(b, p, h - 0.4, 0.4, 0.2)
    band(b, p, 1.0, 0.3, 0.22)
    cornice(b, p, hs - 0.7, 0.8, 0.5)
    spire(b, ngon(12, r, cx=x, cy=y), hs + 0.1, 9.0, ov=0.55)
    for f in range(int(hs // 3.4)):
        for k in range(-2, 3):
            a = -math.pi / 2 + k * 0.72 + f * 0.36
            with b.at((x + math.cos(a) * r, y + math.sin(a) * r, 1.6 + f * 3.4), a + math.pi / 2):
                window(b, 0, 0, 0.62, 1.7, t=0.14, f=0.12, mull=False, wall=None)
    return b.freeze()

def palazzo(seed: int, w: float = 27.0, d: float = 20.0, h: float = 20.0) -> Tpl:
    """3. palace: deep arcade, tall piano nobile, attic, balustrade, hip roof with a lantern"""
    bs = MB(seed)
    r = bs.rng
    p = rect(0, d / 2, w, d)
    m = PL if seed % 2 else W
    prism(bs, p, h - 0.02, h, m, top=TR)
    prism(bs, rect(0, d / 2 + 1.4, w - 0.2, d - 2.8), -6, 5.6, W, top=False)
    zt = 14.35
    ht = min(2.7, h - 1.25 - zt)
    for rz, item, loc in (
        (0, w, (0, 0, 0)),
        (math.pi, w, (0, d, 0)),
        (math.pi / 2, d, (w / 2, d / 2, 0)),
        (-math.pi / 2, d, (-w / 2, d / 2, 0)),
    ):
        n = int(item / 3.9)
        b = item / n
        xs = [-item / 2 + b * (k + 0.5) for k in range(n)]
        with bs.at(loc, rz):
            for k, x in enumerate(xs):
                arch_wall(bs, b, 5.6, b * 0.72, 4.7, W, 1.5, DK, 4, x=x, trim=0.18)
                if k % 2 == 0 and rz == 0:
                    box(bs, x, -0.55, 6.9, 2.6, 1.1, 0.25, TR, bot=True)
                    balustrade(
                        bs=bs,
                        pts=[
                            (x - 1.25, -0.05, 7.1),
                            (x - 1.25, -1.0, 7.1),
                            (x + 1.25, -1.0, 7.1),
                            (x + 1.25, -0.05, 7.1),
                        ],
                        h=0.95,
                        sp=0.6,
                        post=0.12,
                    )
            facade(
                bs=bs,
                w=item,
                z0=5.6,
                z1=13.8,
                ops=[Op(x, 7.4, 1.7, 5.2, n=3, depth=0.45, f=0.24, t=0.16) for x in xs],
                mat=m,
                ztop=13.6,
            )
            facade(
                bs=bs,
                w=item,
                z0=13.8,
                z1=h,
                ops=[Op(x, zt, 1.25, ht, depth=0.36, f=0.16, t=0.10) for x in xs] if ht > 1.2 else [],
                mat=m,
                ztop=h - 0.9,
            )
            for k in range(n + 1):
                stroke(bs, -item / 2 + b * k, -0.12, 0, h, 0.5, 0.4, cap=False, up=1.5)
            kerb(bs, -item / 2, item / 2, 0, 0.8)
    band(bs, p, 5.6, 0.5, 0.35)
    band(bs, p, 13.6, 0.4, 0.25)
    cornice(bs, p, h - 0.9, 1.1, 0.8)
    q = offset(p, -0.15)
    balustrade(bs, [(x, y, h + 0.2) for x, y in q], 1.1, 1.0, closed=True)
    hip_roof(bs, w - 3.4, d - 3.4, 8.5, 0.2, cy=d / 2, z=h + 0.3)
    item = rect(0, d / 2, 4.2, 4.2)
    prism(bs, item, h + 6, h + 12.5, W)
    cornice(bs, item, h + 12, 0.7, 0.5)
    spire(bs, item, h + 12.7, 8, ov=0.4)
    with bs.at((0, d / 2 - 2.1, h + 8.6)):
        window(bs, 0, 0, 1.6, 3.0, wall=None)
    for sx, sy in ((-1, 1), (1, 1), (1, -1)):
        chimney(bs, sx * w * 0.30, d / 2 + sy * d * 0.22, h + 3.0, h + 7.6, 1.2, 0.95)
    for sx in (-1, 1):
        banner(bs, sx * w * 0.32, 13.2, 1.9, 6.6, -0.35, CO if r.random() < 0.6 else CB)
    return bs.freeze()

def belfry_tower(seed: int, s: float = 9.5, h: float = 62.0, bell: bool = True, roof: float = 26.0) -> Tpl:
    """4. campanile: tall shaft of upright strokes, open belfry with bells, steep spire"""
    b = MB(seed)
    p = rect(0, 0, s, s)
    prism(b, offset(p, 0.9), -8, 7, W, top=TR)
    prism(b, p, h - 0.02, h, W, top=TR)
    cornice(b, offset(p, 0.9), 6.4, 0.7, 0.4)
    bh = s * 1.35
    o = [
        Op(0, 9, 1.6, 5, n=3, depth=0.6, f=0.3, t=0.2),
        Op(0, h - 9.5, 2.2, 5.8, n=3, depth=0.7, f=0.3, t=0.2, pane=DK),
    ] + [
        Op((k - 1) * s * 0.27, z, 0.62, s * 0.62, depth=0.45, f=0.12, t=0.10, sill=False)
        for k in range(3)
        for z in np.arange(19, h - 12, s * 1.18)
    ]
    for q in range(4):
        with b.at((0, 0, 0), q * math.pi / 2):
            with b.at((0, -s / 2, 0)):
                facade(b, s, 7, h, o, W, ztop=h - 1.2)
                if q == 0:
                    window(
                        bs=b, x=0, z=-0.0 + 0.05, w=1.7, h=4.2, y=-0.9, pane=SH, f=0.3, t=0.25, mull=False, sill=False
                    )
                for k in range(4):
                    pier(b, (k - 1.5) * s * 0.27, -0.16, 7, 0.42, 0.5, h - 10, TR)
                for k in (-1, 1):
                    pier(b, k * (s / 2 - 0.28), -0.12, 7, 0.56, 0.44, h - 8.2, TR)
                n = 2
                a = s / n
                with b.at((0, 0, h)):
                    for k in range(n):
                        arch_wall(b, a, bh, a * 0.66, bh * 0.80, W, 0.9, None, 5, x=(k - 0.5) * a, trim=0.2)
                    with b.at((0, 0.9, 0)):
                        box(b, 0, 0, 0, s - 1.8, 0.05, 0.02, DK)
                banner(b, 0, h - 1.5, 2.6, 17, -0.5, CO)
    band(b, p, 7 + 0.2, 0.5, 0.3)
    band(b, p, h * 0.52, 0.6, 0.35)
    cornice(b, p, h - 1.2, 1.3, 1.1)
    balustrade(b, [(x, y, h + 0.1) for x, y in offset(p, 0.9)], 1.1, 1.0, closed=True)
    qs = p
    box(b, 0, 0, h + bh - 0.1, s, s, 0.3, TR)
    cornice(b, qs, h + bh - 0.4, 1.2, 0.9)
    for x, y in p:
        pinnacle(b, x * 0.93, y * 0.93, h + bh + 0.8, 1.25, 6.5)
    spire(b, ngon(8, s * 0.52, math.pi / 8), h + bh + 1.0, roof, ov=0.3, fh=roof * 0.22)
    if bell:
        with b.at((0, 0, h + bh * 0.60)):
            _ = bell_mesh(b, s * 0.235)
        box(b, 0, 0, h + bh * 0.80, s * 0.9, 0.4, 0.45, WD)
    return b.freeze()

def bell_mesh(b: MB, r: float, mat: int = BZ, hang: bool = False) -> None:
    """hang=True: origin at the beam it swings from"""
    if hang:
        with b.at((0, 0, -r * 1.05)):
            return bell_mesh(b, r, mat)
    n = 40
    lathe(
        bs=b,
        prof=[
            (r * 1.02, -r * 1.15),
            (r * 1.0, -r * 1.05),
            (r * 0.90, -r * 0.90),
            (r * 0.80, -r * 0.70),
            (r * 0.70, -r * 0.40),
            (r * 0.62, -r * 0.1),
            (r * 0.585, r * 0.2),
            (r * 0.56, r * 0.42),
            (r * 0.50, r * 0.60),
            (r * 0.42, r * 0.72),
            (r * 0.28, r * 0.82),
            (r * 0.14, r * 0.86),
            (r * 0.12, r * 1.05),
        ],
        n=n,
        mat=mat,
    )
    for z, o in ((-r * 1.0, 0.02), (-r * 0.82, 0.016), (-r * 0.12, 0.014), (r * 0.36, 0.014)):
        k = float(
            np.interp(
                z,
                [-r * 1.05, -r * 0.90, -r * 0.70, -r * 0.40, -r * 0.1, r * 0.2, r * 0.42],
                [r * 1.0, r * 0.90, r * 0.80, r * 0.70, r * 0.62, r * 0.585, r * 0.56],
            )
        )
        lathe(
            bs=b,
            prof=[(k, z - r * 0.030), (k + r * o, z - r * 0.018), (k + r * o, z + r * 0.018), (k, z + r * 0.030)],
            n=n,
            mat=GO,
        )
    lathe(
        bs=b,
        prof=[
            (r * 0.30, r * 0.60),
            (r * 0.44, r * 0.42),
            (r * 0.52, r * 0.10),
            (r * 0.60, -r * 0.2),
            (r * 0.74, -r * 0.70),
            (r * 0.94, -r * 1.05),
            (r * 1.0, -r * 1.15),
        ][::-1],
        n=n,
        mat=mat,
    )
    lathe(b, [(r * 0.02, r * 0.59), (r * 0.31, r * 0.60)], n, DK)
    lathe(
        bs=b,
        prof=[
            (0.02 * r, -r * 1.45),
            (r * 0.17, -r * 1.35),
            (r * 0.17, -r * 1.15),
            (0.05 * r, -r * 1.0),
            (0.04 * r, r * 0.5),
        ],
        n=14,
        mat=GO,
    )

def needle(seed: int, w: float = 8.0, d: float = 4.6, h: float = 150.0, base: bool = True) -> Tpl:
    """5. the signature: an upright stroke. A flat slender slab of ribs and glass, no spire, a bar of light instead of
    a tip"""
    bs = MB(seed)
    p = rect(0, 0, w, d)
    hs = h
    z00 = 26 if base else 0
    if base:
        for k, (o, z) in enumerate(((3.2, 7), (1.7, 18), (0.7, 34))):
            qs = offset(p, o)
            prism(bs, qs, -8 if k == 0 else (5, 16)[k - 1], z, W, top=TR, ztop=z - 0.9)
            cornice(bs, qs, z - 0.9, 1.0, 0.5)
        for q, (item, ds) in enumerate(((w, d), (d, w), (w, d), (d, w))):
            with bs.at((0, 0, 0), q * math.pi / 2):
                with bs.at((0, -ds / 2 - 3.2, 0)):
                    window(bs, 0, 0.1, min(3.4, item * 0.5), 5.2, pane=DK, mull=False, f=0.35, t=0.5, n=3, sill=False)
                    kerb(bs, -item / 2 - 3.2, item / 2 + 3.2, 0, 0.9)
                with bs.at((0, -ds / 2 - 1.7, 0)):
                    window(bs, 0, 8.4, 1.4, 7.2, t=0.4, f=0.25)
                with bs.at((0, -ds / 2 - 0.7, 0)):
                    window(bs, 0, 19.5, 1.4, 11.5, t=0.4, f=0.25)
    m_ = max(1, int((hs - 52) / 27))
    hh = (hs - 50) / m_
    zs = 38 + hh * np.arange(m_ + 1)
    prism(bs, p, hs - 0.02, hs, W, top=TR)
    n = 3
    g = w / n
    ztops = np.r_[z00, zs - 0.4, hs] if base else np.r_[0, zs - 0.4, hs]
    for sy in (0, 1):
        with bs.at((0, 0, 0), math.pi * sy):
            with bs.at((0, -d / 2, 0)):
                os = [
                    Op(
                        x=-w / 2 + g * (k + 0.5),
                        z=39.5 + hh * q + (1.5 if k == 1 else 0),
                        w=g * 0.40,
                        h=hh - (4.5 if k != 1 else 9.0),
                        n=4,
                        depth=0.42,
                        f=0.15,
                        t=0.14,
                        sill=False,
                    )
                    for k in range(n)
                    for q in range(m_)
                ]
                for a, b in pairwise(ztops):
                    if b - a > 0.5:
                        facade(bs, w, a, b, [o for o in os if a <= o.z and o.z + o.h <= b], W)
                for k in range(n + 1):
                    pier(
                        b=bs,
                        cx=-w / 2 + g * k,
                        cy=-0.45,
                        z0=30,
                        w=0.62 if k in (0, n) else 0.42,
                        d=1.0,
                        h=hs - 30 + (3.5 if k in (0, n) else 1.5),
                        mat=TR,
                        c=0.07,
                    )
                for z in zs:
                    box(bs, 0, -0.25, z - 0.4, w, 0.6, 0.7, TR, bot=True)
                box(bs, 0, -0.55, hs - 5.5, w + 0.6, 0.7, 0.7, GO)
                box(bs, 0, -0.55, 34.4, w + 0.5, 0.7, 0.5, GO)
    for sx in (-1, 1):
        for z in zs:
            box(bs, sx * w / 2, 0, z - 0.4, 0.6, d * 0.9, 0.7, TR, bot=True)
        with bs.at((sx * w / 2, 0, 0), sx * math.pi / 2):
            os = [Op(0, z + 2, 0.9, hh - 6, n=3, depth=0.40, f=0.14, t=0.12, sill=False) for z in zs[:-1]]
            for a, b in pairwise(ztops):
                if b - a > 0.5:
                    facade(bs, d, a, b, [o for o in os if a <= o.z and o.z + o.h <= b], W)
            for x in (-d * 0.32, d * 0.32):
                pier(bs, x, -0.10, 30, 0.36, 0.30, hs - 30, TR, 0.05)
    prism(bs, rect(0, 0, w * 0.62, d * 0.62), hs, hs + 7, W, top=TR)
    band(bs, rect(0, 0, w * 0.62, d * 0.62), hs + 5.8, 0.6, 0.3, GO)
    box(bs, 0, 0, hs + 7, w * 0.20, d * 0.24, h * 0.11, LT)
    for x, y in rect(0, 0, w * 0.42, d * 0.5):
        box(bs, x, y, hs + 7, 0.22, 0.22, h * 0.05, GO)
    return bs.freeze()

def rotunda(seed: int, r: float = 14.0, h: float = 17.0, gold: bool = True, n: int = 24) -> Tpl:
    """6. domed rotunda with a ring of twenty-four columns and as many ribs"""
    e = min(1.0, 2 * math.pi * r / n / 4.3)
    ww = min(2.0, 2 * math.pi * r * 0.80 / n * 0.62)
    b = MB(seed)
    prism(b, ngon(32, r * 1.16), -6, 1.6, TR, top=PV)
    prism(b, ngon(32, r * 1.10), 1.6, 2.4, TR, top=PV)
    prism(b, ngon(n, r * 0.80, math.pi / n), 2.4, h + 6, W, top=False)
    for k in range(n):
        a = 2 * math.pi * k / n
        x, y = math.cos(a) * r, math.sin(a) * r
        lathe(
            bs=b,
            prof=[
                (0.95 * e, 2.4),
                (0.95 * e, 2.9),
                (0.66 * e, 3.2),
                (0.62 * e, h * 0.55),
                (0.56 * e, h - 1.3),
                (0.9 * e, h - 0.6),
                (1.0 * e, h),
            ],
            n=10,
            mat=TR,
            cx=x,
            cy=y,
        )
        a2 = a + math.pi / n
        q = r * 0.80 * math.cos(math.pi / n)
        with b.at((math.cos(a2) * q, math.sin(a2) * q, 0), a2 + math.pi / 2):
            window(b, 0, 4.2, ww, h - 7.5, t=0.32, f=0.18)
            window(b, 0, h + 2.0, ww * 0.75, 3.0, t=0.25, f=0.15)
    rs = ngon(32, r * 1.09)
    prism(b, rs, h, h + 1.3, TR, top=PV, bot=True)
    cornice(b, rs, h + 0.6, 1.0, 0.7)
    balustrade(b, [(x, y, h + 1.6) for x, y in ngon(32, r * 1.05)], 1.1, 1.4, closed=True)
    dr = r * 0.80
    qs = ngon(32, dr)
    cornice(b, qs, h + 5.6, 1.1, 0.8)
    m = GO if gold else DM
    ds = [(dr * 1.02 * math.cos(t) ** 0.92, h + 6.7 + dr * 1.12 * math.sin(t)) for t in np.linspace(0, 1.42, 10)]
    lathe(b, ds, 32, m)
    for k in range(n):
        a = 2 * math.pi * k / n
        c, s = math.cos(a), math.sin(a)
        vs: list[Point] = []
        for q, z in ds:
            vs += [
                (c * q * 1.0 - s * 0.25, s * q * 1.0 + c * 0.25, z),
                (c * (q + 0.38) - s * 0.25, s * (q + 0.38) + c * 0.25, z + 0.2),
                (c * (q + 0.38) + s * 0.25, s * (q + 0.38) - c * 0.25, z + 0.2),
                (c * q + s * 0.25, s * q - c * 0.25, z),
            ]
        b.add(
            vs=vs,
            fs=[(4 * j + i + 1, 4 * j + i, 4 * j + i + 4, 4 * j + i + 5) for j in range(len(ds) - 1) for i in range(3)],
            mat=TR,
        )
    zt = ds[-1][1]
    ls = ngon(8, dr * 0.20)
    prism(b, ls, zt - 0.6, zt + 4.2, W)
    cornice(b, ls, zt + 3.6, 0.6, 0.4)
    spire(b, ls, zt + 4.4, dr * 0.5, GO if gold else RF, ov=0.2, fh=dr * 0.38)
    return b.freeze()

def basilica(seed: int, length: float = 58.0, w: float = 13.0, h: float = 30.0, tw: float = 62.0) -> Tpl:
    """7. basilica: nave, aisles, flying buttresses, pinnacles, twin west towers, rose window, apse. Front to -Y"""
    bs = MB(seed)
    aw = 7.0
    ah = 13.5
    b = 6.4
    n = int((length - 10) / b)
    y0 = 9.0
    lb = n * b
    prism(bs, rect(0, y0 + lb / 2, w, lb), -6, h, W, top=False, ztop=h - 0.8)
    with bs.at((0, y0 + lb / 2, h), math.pi / 2):
        gable_roof(bs, lb, w, w * 0.82, ov=0.5, og=0.2, flare=False)
    cornice(bs, rect(0, y0 + lb / 2, w, lb), h - 0.8, 0.9, 0.4)
    for sx in (-1, 1):
        x = sx * (w / 2 + aw / 2)
        prism(bs, rect(x, y0 + lb / 2, aw, lb), -6, ah, W, top=False, ztop=ah - 0.9)
        xo = sx * (w / 2 + aw + 0.5)
        vs = [
            (xo, y0 - 0.3, ah - 0.2),
            (xo, y0 + lb + 0.3, ah - 0.2),
            (sx * w / 2, y0 + lb + 0.3, ah + 4.6),
            (sx * w / 2, y0 - 0.3, ah + 4.6),
        ]
        slopes(
            bs=bs,
            rows=[np.array([vs[0], vs[1]]), np.array([vs[3], vs[2]])]
            if sx > 0
            else [np.array([vs[1], vs[0]]), np.array([vs[2], vs[3]])],
        )
        bs.add([vs[0], vs[3], (sx * w / 2, y0 - 0.3, ah - 0.2)], [(0, 2, 1) if sx > 0 else (0, 1, 2)], W)
        cornice(bs, rect(x, y0 + lb / 2, aw, lb), ah - 0.9, 0.8, 0.4)
        for k in range(n):
            y = y0 + b * (k + 0.5)
            with bs.at((sx * (w / 2 + aw), y, 0), sx * math.pi / 2):
                window(bs, 0, 2.6, 2.3, 8.0, t=0.45, f=0.3, n=3)
            with bs.at((sx * w / 2, y, 0), sx * math.pi / 2):
                window(bs, 0, ah + 6.0, 2.5, h - ah - 8.4, t=0.45, f=0.3, n=3)
        for k in range(n + 1):
            y = y0 + b * k
            xs = sx * (w / 2 + aw + 1.7)
            with bs.at((xs, y, 0), sx * math.pi / 2):
                buttress(bs, 0, 0, ah + 6.5, 1.35, 3.4, 3)
            # flying arch
            a_all = [
                (sx * (w / 2 + aw + 1.2), ah + 4.2),
                (sx * (w / 2 + aw * 0.62), ah + 8.4),
                (sx * (w / 2 + aw * 0.25), ah + 10.4),
                (sx * w / 2, ah + 11.0),
            ]
            for p, q in pairwise(a_all):
                bar(bs, (p[0], y, p[1]), (q[0], y, q[1]), 0.75, TR, 1.1)
            stroke(bs, sx * (w / 2 + 0.12), y, ah + 4, h, 0.6, 0.5, up=1.8)
    # apse
    ya = y0 + lb
    a_all = [(w / 2 * math.cos(t), ya + w / 2 * math.sin(t)) for t in np.linspace(0, math.pi, 9)]
    prism(bs, [(-w / 2, ya - 0.1), (w / 2, ya - 0.1), *a_all[1:-1]], -6, h - 6, W, top=TR)
    rs = [
        np.array([[x, y, h - 6] for x, y in a_all]),
        np.array([[x * 0.05, ya + (y - ya) * 0.05, h + w * 0.55] for x, y in a_all]),
    ]
    for i in range(8):
        slopes(bs, [r_[i : i + 2] for r_ in rs])
    for k in range(8):
        t = (k + 0.5) * math.pi / 8
        with bs.at(
            loc=(w / 2 * math.cos(math.pi / 16) * math.cos(t), ya + w / 2 * math.cos(math.pi / 16) * math.sin(t), 0),
            rz=t + math.pi / 2,
        ):
            window(bs, 0, 3, 1.5, h - 13, t=0.4, f=0.25)
    # west front
    f = w + 2
    prism(bs, rect(0, y0 - 3.5, f, 7.5), -6, h + 2, W, top=TR)
    with bs.at((0, y0 - 7.25, 0)):
        arch_wall(bs, 7.2, 11, 4.6, 9.4, TR, 1.6, WD, 6, y=-1.6, trim=0.35)
        box(bs, 0, -0.8, 11, 7.6, 1.8, 0.7, TR)
        rose(bs, 0, h * 0.62, 4.3, t=0.6)
        for k in range(7):
            window(bs, -5.4 + 1.8 * k, h - 4.4, 0.95, 3.8, t=0.32, f=0.16, mull=False, pane=DK)
        for sx in (-1, 1):
            banner(bs, sx * (w * 0.5 - 1.2), h - 6, 1.9, 14, -0.3, CO)
        with bs.at((0, 1.2, h + 2)):
            with bs.at((0, 0, 0), math.pi / 2):
                gable_roof(bs, 2.4, f * 0.72, w * 0.72, ov=0.2, og=0.1)
    for i in range(12):
        zz = -0.17 * i
        box(bs, 0, y0 - 9.5 - 0.35 * i - 0.17, -6, 12 + 0.8 * i, 0.36, 6 + zz, PV, lite=True)
    for sx in (-1, 1):
        with bs.at((sx * (f / 2 + 4.0), y0 - 3.2, 0)):
            s = 8.2
            ps = rect(0, 0, s, s)
            prism(bs, ps, tw - 0.02, tw, W, top=TR)
            os = [
                Op(0, z, 2.0, hh, n=3, depth=0.6, f=0.3, t=0.22)
                for z, hh in ((3, 9), (16, 10), (30, 10))
                if z + hh < tw - 17
            ] + [Op(x, tw - 15, 1.15, 11.5, n=3, depth=0.6, f=0.2, t=0.18, pane=DK) for x in (-1.9, 0, 1.9)]
            zs = [-6, 13.5, 28, tw - 17, tw]
            for q in range(4):
                with bs.at((0, 0, 0), q * math.pi / 2):
                    with bs.at((0, -s / 2, 0)):
                        for a, b_ in pairwise(zs):
                            facade(bs, s, a, b_, [o for o in os if a <= o.z and o.z + o.h <= b_], W)
                        for x in (-s / 2 + 0.4, s / 2 - 0.4):
                            stroke(bs, x, -0.3, 0, tw, 0.9, 0.9, up=3)
            for z in (13.5, 28, tw - 17):
                band(bs, ps, z, 0.6, 0.3)
            cornice(bs, ps, tw - 1, 1.2, 0.8)
            balustrade(bs, [(x, y, tw + 0.2) for x, y in ps], 1.1, 1.0, closed=True)
            for x, y in ps:
                pinnacle(bs, x * 0.9, y * 0.9, tw, 1.1, 8)
            spire(bs, ngon(8, s * 0.46, math.pi / 8), tw + 0.2, tw * 0.50, ov=0.2, fh=7)
    # crossing fleche: a stroke
    box(bs, 0, y0 + lb * 0.62, h + w * 0.7, 2.2, 2.2, 9, W)
    box(bs, 0, y0 + lb * 0.62, h + w * 0.7 + 9, 1.0, 1.0, 13, TR)
    box(bs, 0, y0 + lb * 0.62, h + w * 0.7 + 22, 0.45, 0.45, 7, GO)
    return bs.freeze()

def boat(seed: int, length: float = 11.0, sail: int = SA) -> Tpl:
    """9. small felucca with a tall upright sail: planked hull with a painted strake, thwarts, tiller, stays, a sail
    of six cloths"""
    bs = MB(seed)
    k = bs.rng
    sec = [
        (-0.5, 0.05, 0.62),
        (-0.42, 0.20, 0.42),
        (-0.25, 0.38, 0.22),
        (0, 0.46, 0.10),
        (0.25, 0.38, 0.20),
        (0.42, 0.18, 0.50),
        (0.5, 0.03, 0.80),
    ]
    rs: list[F64] = []
    for x, wd, z in sec:
        b = wd * length * 0.26
        rs.append(
            np.array(
                [
                    (x * length, -b, 1.0 + z * 0.6),
                    (x * length, -b * 1.02, 0.80 + z * 0.55),
                    (x * length, -b * 0.62, -0.35),
                    (x * length, b * 0.62, -0.35),
                    (x * length, b * 1.02, 0.80 + z * 0.55),
                    (x * length, b, 1.0 + z * 0.6),
                ]
            )
        )
    m = len(rs)
    vs = np.concatenate(rs)

    def f(i: int) -> list[tuple[int, int, int, int]]:
        return [(j * 6 + i, j * 6 + i + 1, (j + 1) * 6 + i + 1, (j + 1) * 6 + i) for j in range(m - 1)]

    c = k.random()
    bs.add(vs, f(0) + f(4), AW, rnd=c)
    bs.add(vs, f(1) + f(2) + f(3), WD, True)
    ds = [r * [1, 0.9, 1] + np.array([0, 0, -0.42]) for r in rs]
    bs.add([r[0] for r in ds] + [r[5] for r in ds], [(i, i + 1, m + i + 1, m + i) for i in range(m - 1)], WD)
    for x in (-0.28, -0.05, 0.22):
        box(bs, x * length, 0, 0.92, 0.24, length * 0.20, 0.06, WD, lite=True)
    h = length * 1.25
    box(bs, 0.05 * length, 0, 0.4, 0.16, 0.16, h, WD)
    ts = (0.05 * length, 0, h + 0.3)
    for p in (
        (0.49 * length, 0, 1.55),
        (-0.46 * length, 0, 1.4),
        (0.05 * length, 0.11 * length, 1.1),
        (0.05 * length, -0.11 * length, 1.1),
    ):
        bar(bs, ts, p, 0.03, WD)
    bar(bs, (0.04 * length, 0, 1.75), (-0.45 * length, 0.86, 2.05), 0.09, WD)
    n = 5
    ps: list[list[F64]] = []
    qs: list[list[Four]] = []
    for i in range(n):
        a, b = i / n, (i + 1) / n

        def pt(u: float, v: float) -> F64:
            return np.array(
                (
                    0.045 * length - (0.49 * length * (1 - v) ** 0.82) * u,
                    0.05
                    + 0.95
                    * math.sin(math.pi * min(1, u * 0.9 + 0.05))
                    * (1 - v) ** 0.6
                    * (0.55 + 0.9 * v * (1 - v) * 2),
                    1.9 + (h - 2.1) * v + 0.15 * u,
                )
            )

        for v0, v1 in ((0, 0.3), (0.3, 0.62), (0.62, 1.0)):
            ps.append([pt(a, v0), pt(b, v0), pt(b, v1), pt(a, v1)])
            qs.append([(u, v * h, 1, h) for u, v in ((a, v0), (b, v0), (b, v1), (a, v1))])
    bs.quads(ps, sail, qs, rnd=c)
    bs.add(
        vs=[(0.08 * length, 0, h - 0.8), (0.48 * length, 0, 1.7), (0.10 * length, 0.7, 2.0)],
        fs=[(0, 2, 1)],
        mat=sail,
        rnd=c,
        q=[(0, h, 1, h), (1, 0, 1, h), (0, 0, 1, h)],
    )
    for j in range(2):
        person(bs, (-0.32 + 0.34 * j) * length, 0.1, 0.45, 1.7, k.random() * 6)
    barrel(bs, 0.30 * length, 0.1, 0.42, 0.7)
    crate(bs, 0.12 * length, -0.25, 0.45, 0.6, 0.3, GR)
    return bs.freeze()
