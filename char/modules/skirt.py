from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
import hashlib
import math
import os
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, final, overload

from char.lib import bow, flower, stitch
from char.modules import top_shape
from char.modules.top_geo import dark, lengths, resample
from char.tex.skirt import skirt_boot, skirt_paint
from char.tex.skirt.skirt_paint import Scale
from common import bl
from common.bl import driver, skeleton
from common.kinds import F32, F64, Ints, Row
from common.paths import ROOT
from common.say import say

import numpy as np
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from char.lib.rig import Ctx, Faces, Weights

    import bpy

# what belongs to a height z of the skirt, and the ways to write it down: a number, [(z, value), ...], a function
type Shape = Callable[[F64], F64]
type Course = Sequence[tuple[float, float]]
type Spec = float | Course | Shape

# one blend of bones for a whole piece
type Blend = list[tuple[str, float]]
# weights for places 0..1 along a ribbon
type Hold = Callable[[F64], Weights]

TEX: Final[str] = ROOT + "/char/tex/skirt"

@overload
def rad(a: float) -> float: ...
@overload
def rad(a: F64) -> F64: ...
def rad(a: float | F64) -> float | F64:
    return np.radians(a)

@overload
def ss(a: float, b: float, x: float) -> float: ...
@overload
def ss(a: float, b: float, x: F64) -> F64: ...
def ss(a: float, b: float, x: float | F64) -> float | F64:
    x = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)

@overload
def lerp(a: float, b: float, t: float) -> float: ...
@overload
def lerp(a: F64, b: float | F64, t: float | F64) -> F64: ...
@overload
def lerp(a: float, b: F64, t: float | F64) -> F64: ...
@overload
def lerp(a: float, b: float, t: F64) -> F64: ...
def lerp(a: float | F64, b: float | F64, t: float | F64) -> float | F64:
    return a + (b - a) * t

def look(x: float, xs: F64, ys: F64) -> float:
    """one value from the table xs -> ys"""
    return float(np.interp(x, xs, ys))

# ================================================================ body coordinates
ZT: Final[float] = 1.15  # top of cloth and ribs, hidden inside the corset (see top_shape.waist)
_K: Final[F64] = np.array(
    [
        (1.20, 0.0600, -0.0880, 0.0290, 0.006),
        (1.167, 0.0630, -0.0915, 0.0310, 0.006),
        (1.14, 0.0835, -0.1005, 0.0410, 0.009),
        (1.10, 0.1035, -0.1120, 0.0515, 0.015),
        (1.05, 0.1225, -0.1225, 0.0640, 0.026),
        (0.98, 0.1500, -0.1285, 0.0840, 0.036),
        (0.91, 0.1790, -0.1380, 0.1100, 0.042),
        (0.84, 0.2090, -0.1490, 0.1400, 0.045),
        (0.77, 0.2460, -0.1610, 0.1680, 0.047),
        (0.70, 0.2830, -0.1730, 0.1950, 0.048),
        (0.63, 0.3210, -0.1860, 0.2230, 0.048),
        (0.56, 0.3560, -0.1990, 0.2480, 0.048),
        (0.49, 0.3860, -0.2120, 0.2710, 0.048),
        (0.42, 0.4070, -0.2220, 0.2930, 0.048),
        (0.35, 0.4260, -0.2310, 0.3110, 0.048),
        (0.28, 0.4430, -0.2400, 0.3270, 0.048),
        (0.21, 0.4580, -0.2500, 0.3420, 0.048),
        (0.10, 0.4760, -0.2630, 0.3600, 0.048),
    ]
)[::-1]
_ZS: Final[F64] = np.linspace(0.10, 1.20, 1101)

def _tab(c: int) -> F64:
    y = np.interp(_ZS, _K[:, 0], _K[:, c])
    g: F64 = np.exp(-0.5 * (np.arange(-60, 61) / 20.0) ** 2)
    g /= g.sum()
    e: F64 = np.concatenate([2 * y[0] - y[60:0:-1], y, 2 * y[-1] - y[-2:-62:-1]])
    return np.convolve(e, g, "valid")

_A0: Final[F64] = _tab(1)
_F0: Final[F64] = _tab(2)
_B0: Final[F64] = _tab(3)
_T0: Final[F64] = _tab(4)

def prof(z: float | F64) -> tuple[F64, F64, F64]:
    z = np.asarray(z, float)
    return np.interp(z, _ZS, _A0), np.interp(z, _ZS, _F0), np.interp(z, _ZS, _B0)

def mth(z: float | F64) -> F64:
    z = np.asarray(z, float)
    return np.interp(z, _ZS, _T0) / 0.048  # layers get thinner towards the waist

def body(phi: float | F64, z: float | F64, d: float | F64 = 0.0, e: float | F64 = 0.0) -> tuple[F64, F64]:
    """(phi rad, z, d metres at hem scale, e metres on top of that) -> xyz, horizontal outward normal"""
    phi, z, d, e = np.broadcast_arrays(
        np.asarray(phi, float), np.asarray(z, float), np.asarray(d, float), np.asarray(e, float)
    )
    a, f, b = prof(z)
    c = (f + b) / 2
    r = (b - f) / 2
    s, k = np.sin(phi), np.cos(phi)
    nx, ny = r * s, -a * k
    ls = np.hypot(nx, ny)
    nx, ny = nx / ls, ny / ls
    q = d * mth(z) + e
    return np.stack([a * s + nx * q, c - r * k + ny * q, z], -1), np.stack([nx, ny, 0 * z], -1)

@overload
def zhem(phi: float) -> float: ...
@overload
def zhem(phi: F64) -> F64: ...
def zhem(phi: float | F64) -> float | F64:
    return 0.165 + 0.047 * np.sin(phi) ** 2  # lowest hem: a little higher at the sides

@overload
def rib_s(phi: float, z: float) -> float: ...
@overload
def rib_s(phi: F64, z: F64) -> F64: ...
def rib_s(phi: float | F64, z: float | F64) -> float | F64:
    return (ZT - z) / (ZT - zhem(phi))

def over_waist(x: float, z: float, o: float, d: float) -> float:
    """extra height e that puts a layer d exactly o metres above the shared waist surface, at front position x, height
    z"""
    a = np.linspace(0, math.pi / 2, 400)
    p = top_shape.waist_xyz(a, np.full(400, z), o)
    y = float(np.interp(x, p[:, 0], p[:, 1]))
    half = float(prof(z)[0]) + d * float(mth(z))
    lo, hi = -0.01, 0.04
    e = 0.0
    for _ in range(30):
        e = (lo + hi) / 2
        q, _n = body(math.asin(min(0.999, x / (half + e))), z, d, e)
        lo, hi = (e, hi) if q[1] > y else (lo, e)
    return e

# ================================================================ ribs and skinning
NR: Final[int] = 32  # ribs
NK: Final[int] = 10  # nodes of each
RIB: Final[list[str]] = [f"skirt#{i:02d}" for i in range(NR)]

def ribs(ctx: Ctx) -> None:
    for i, n in enumerate(RIB):  # ribs run just under the outer cloth, so that sash and tails rest on it
        p = 2 * math.pi * i / NR
        z = ZT - (ZT - zhem(p)) * np.linspace(0, 1, NK)
        a = abs((math.degrees(p) + 180) % 360 - 180)
        ps, _ = body(np.full(NK, p), z, lerp(0.007, 0.030, ss(24, 46, a)))
        _ = ctx.chain(n, "hips", ps, stiff=0.14, damp=0.055, grav=1.0, wind=0.52, radius=0.022, group="skirt")

def rib_weights(phi: Row, z: Row, prune: float = 0.012) -> F32:
    """smooth skinning: cubic B-spline over four neighbouring ribs x two bones along each rib"""
    ph: F64 = np.asarray(phi, float).ravel()
    zs: F64 = np.asarray(z, float).ravel()
    n = len(ph)
    k = NK - 1
    ws = np.zeros((n, NR * k), np.float32)
    idx = np.arange(n)
    x = np.clip(rib_s(ph, zs), 0, 1) * k - 0.5
    i = np.clip(np.floor(x).astype(int), 0, k - 1)
    j = np.clip(i + 1, 0, k - 1)
    f = np.clip(x - i, 0, 1)
    f = f * f * (3 - 2 * f)
    q = (ph / (2 * math.pi) * NR) % NR
    r = np.floor(q).astype(int)
    t = q - r
    for o, w in (
        (-1, (1 - t) ** 3 / 6),
        (0, (3 * t**3 - 6 * t * t + 4) / 6),
        (1, (-3 * t**3 + 3 * t * t + 3 * t + 1) / 6),
        (2, t**3 / 6),
    ):
        rs = (r + o) % NR
        np.add.at(ws, (idx, rs * k + i), w * (1 - f))
        np.add.at(ws, (idx, rs * k + j), w * f)
    ws[ws < prune] = 0
    ws /= ws.sum(1, keepdims=True)
    return ws

def _bone(b: int) -> str:
    """name of the bone that column b of rib_weights stands for"""
    k = NK - 1
    return f"{RIB[b // k]}.{b % k:02d}"

def rib_list(ws: F32) -> Weights:
    out: Weights = []
    for b in np.nonzero(ws.any(0))[0]:
        m = np.nonzero(ws[:, b])[0]
        out.append((_bone(int(b)), m, ws[m, b].astype(float)))
    return out

def rib_bone(phi: float, z: float) -> str:
    """name of the rib bone nearest to a point (parent for things that hang on the skirt)"""
    k = NK - 1
    return f"{RIB[round(phi / (2 * math.pi) * NR) % NR]}.{int(np.clip(rib_s(phi, z) * k, 0, k - 1)):02d}"

# ================================================================ cloth sheets
def spec(v: Spec, z: F64) -> F64:
    if isinstance(v, (float, int)):
        return np.full(np.shape(z), float(v))
    if callable(v):
        return v(z)
    a = np.array(sorted(v), float)
    return np.interp(z, a[:, 0], a[:, 1])

def basis(t: F64, sub: Sequence[int], mode: str) -> tuple[F64, F64]:
    """interpolation matrix (columns x keys): 'cr' = smooth through the keys, 'lin' = straight between them"""
    n = len(t)
    q = np.concatenate([*(np.arange(sub[i]) / sub[i] for i in range(n - 1)), [1.0]])
    k = np.concatenate([*(np.full(sub[i], i) for i in range(n - 1)), [n - 2]])
    ws = np.zeros((len(q), n))
    i_all = np.arange(len(q))
    if mode == "lin":
        ws[i_all, k] = 1 - q
        ws[i_all, k + 1] = q
        return ws, k + q
    ts = np.zeros((n, n))  # tangents as linear functions of the keys
    for i in range(n):
        if i == 0:
            ts[0, 0], ts[0, 1] = -1 / (t[1] - t[0]), 1 / (t[1] - t[0])
        elif i == n - 1:
            ts[i, i - 1], ts[i, i] = -1 / (t[i] - t[i - 1]), 1 / (t[i] - t[i - 1])
        else:
            a, b = t[i] - t[i - 1], t[i + 1] - t[i]
            ts[i, i + 1] += a / b / (a + b)
            ts[i, i] += (b / a - a / b) / (a + b)
            ts[i, i - 1] -= b / a / (a + b)
    h = t[k + 1] - t[k]
    h00 = 2 * q**3 - 3 * q**2 + 1
    h10 = q**3 - 2 * q**2 + q
    h01 = -2 * q**3 + 3 * q**2
    h11 = q**3 - q**2
    ws[i_all, k] += h00
    ws[i_all, k + 1] += h01
    ws += (h10 * h)[:, None] * ts[k] + (h11 * h)[:, None] * ts[k + 1]
    return ws, k + q

class Closed(NamedTuple):
    """A sheet with closed borders: material of every face (0 cloth, 1 inside), column and row of every point."""

    v: F64
    f: Faces
    mat: list[int]
    col: Ints
    row: Ints

def close_grid(ps: F64, ns: F64, th: float = 0.0022, hem: int | Ints = 2, left: int = 1, right: int = 1) -> Closed:
    """(columns x rows x 3) sheet -> closed borders: outer sheet, rim, narrow turned-in strip inside (hem/left/right =
    its width in quads,
    hem>=rows gives a full back side; hem may be an array, one value per column). columns run towards +phi, rows run
    down."""
    nc, nr = len(ps), len(ps[0])
    out = np.arange(nc * nr).reshape(nc, nr)
    inn = out + nc * nr
    a_all = np.concatenate([ps.reshape(-1, 3), (ps - ns * th).reshape(-1, 3)])
    fs: Faces = []
    ms: list[int] = []
    hc = np.broadcast_to(hem, (nc,))
    for i in range(nc - 1):
        for j in range(nr - 1):
            fs.append((out[i, j], out[i, j + 1], out[i + 1, j + 1], out[i + 1, j]))
            ms.append(0)
            if j >= nr - 1 - max(hc[i], hc[i + 1]) or i < left or i >= nc - 1 - right:
                fs.append((inn[i, j], inn[i + 1, j], inn[i + 1, j + 1], inn[i, j + 1]))
                ms.append(1)
        if hc.max():
            fs.append((out[i, -1], inn[i, -1], inn[i + 1, -1], out[i + 1, -1]))
            ms.append(0)
    for j in range(nr - 1):
        if right:
            fs.append((out[-1, j], out[-1, j + 1], inn[-1, j + 1], inn[-1, j]))
            ms.append(0)
        if left:
            fs.append((inn[0, j], inn[0, j + 1], out[0, j + 1], out[0, j]))
            ms.append(0)
    quads = np.array(fs)
    use = np.unique(quads)
    mp = np.full(len(a_all), -1)
    mp[use] = np.arange(len(use))
    i_all = use % (nc * nr)
    return Closed(a_all[use], [tuple(f) for f in mp[quads].tolist()], ms, i_all // nr, i_all % nr)

def grid_normals(ps: F64) -> F64:
    ns = np.cross(np.gradient(ps, axis=1), np.gradient(ps, axis=0))
    return ns / (np.linalg.norm(ns, axis=2, keepdims=True) + 1e-12)

@dataclass(slots=True)
class Key:
    """A column of a sheet: phi in degrees, d and e (see body), height of the hem, height of the top if it is not that
    of the sheet."""

    phi: Spec
    d: Spec
    hem: float
    e: Spec = 0.0
    top: float | None = None

@dataclass(frozen=True, slots=True)
class Fold:
    """Where a fold is: numbers of the keys at its edge and at its inner turn, which layer lies on top (see
    Keys.fold), the heights it grows between, the angle of the edge."""

    edge: int
    inner: int
    up: bool
    z0: float
    z1: float
    pe: float = 0.0

class Shell(NamedTuple):
    """The mesh of a sheet: uv in metres, material of every face, angle, height, column and row of every point."""

    v: F64
    f: Faces
    uv: F64
    mat: list[int]
    phi: F64
    z: F64
    col: Ints
    row: Ints

@final
class Cloth:
    """A sheet of cloth. The order of the keys is the order of the cloth, so phi may run back and forth: that is a
    fold. sub = quads between neighbouring keys."""

    def __init__(
        self,
        keys: Keys,
        sub: int | Sequence[int] = 4,
        rows: int = 34,
        top: float = ZT,
        mode: str = "cr",
        pack: float = 1.25,
        zmin: float = 0.15,
    ) -> None:
        self.keys: Keys = keys
        cols = keys.columns
        n = len(cols)
        zz = np.linspace(zmin, ZT, 200)
        self.zz: F64 = zz
        self.turns: F64 = np.array([spec(k.phi, zz) for k in cols])
        self.depths: F64 = np.array([spec(k.d, zz) for k in cols])
        self.edges: F64 = np.array([spec(k.e, zz) for k in cols])
        zh = np.array([k.hem for k in cols], float)

        def at(ts: F64) -> F64:
            return np.array([look(h, zz, p) for h, p in zip(zh, ts)])

        x, _ = body(rad(at(self.turns)), zh, at(self.depths), at(self.edges))
        ch = np.linalg.norm(np.diff(x[:, :2], axis=0), axis=1)
        t: F64 = np.r_[0, np.cumsum(np.sqrt(ch + 1e-5))]
        ws, q = basis(t, [sub] * (n - 1) if isinstance(sub, int) else sub, mode)
        self.weights: F64 = ws
        self.q: F64 = q
        self.nk: int = n
        h = ws @ zh
        self.zh: F64 = h
        tt = np.linspace(0, 1, rows) ** (1 / pack)
        tp = np.interp(q, np.arange(n), [top if k.top is None else k.top for k in cols])
        self.z: F64 = tp[:, None] + (h - tp)[:, None] * tt[None]
        phi, d, e = self.at(self.z)
        self.phi: F64 = phi
        self.d: F64 = d
        self.e: F64 = e
        p, _ = body(phi, self.z, d, e)
        self.grid: F64 = p
        self.normals: F64 = grid_normals(p)
        self.hem_arc: F64 = lengths(p[:, -1])  # hem arc length of every column
        self.drops: F64 = _drop(p)

    def at(self, z: F64, w_all: F64 | None = None) -> tuple[F64, F64, F64]:
        """phi (rad), d, e for z (columns x rows)"""
        ws = self.weights if w_all is None else w_all
        x = np.clip((z - self.zz[0]) / (self.zz[1] - self.zz[0]), 0, len(self.zz) - 1.001)
        i = x.astype(int)
        f = x - i
        p = np.zeros(z.shape)
        d = np.zeros(z.shape)
        e = np.zeros(z.shape)
        for k in range(self.nk):
            w = ws[:, k, None]
            if np.abs(w).max() < 1e-9:
                continue
            for o, t in ((p, self.turns), (d, self.depths), (e, self.edges)):
                o += w * (t[k][i] * (1 - f) + t[k][i + 1] * f)
        return rad(p), d, e

    def arc_at(self, q: float) -> float:
        return float(np.interp(q, self.q, self.hem_arc))  # hem arc length at key number q

    def _between(self, q: F64) -> F64:
        """rows of the interpolation matrix for key coordinates q"""
        return np.stack([np.interp(q, self.q, self.weights[:, k]) for k in range(self.nk)], 1)

    def surf(self, q: F64, z: F64) -> tuple[F64, F64, F64]:
        """points and normals of the cloth at key coordinate q and height z (arrays of equal length)"""
        ws = self._between(q)

        def f(ws: F64, z: F64) -> F64:
            phi, d, e = self.at(z[:, None], ws)
            return body(phi, z[:, None], d, e)[0][:, 0]

        p = f(ws, z)
        a = f(self._between(q + 0.04), z) - p
        b = f(ws, z - 0.004) - p
        ns = np.cross(b, a)
        ns /= np.linalg.norm(ns, axis=1, keepdims=True) + 1e-12
        return p, ns, self.at(z[:, None], ws)[0][:, 0]

    def inv(self, phi: F64, z: F64, q0: int, q1: int) -> F64:
        """key coordinate of the layer between keys q0..q1 at angle phi (deg), height z"""
        qq = np.linspace(q0, q1, 240)
        ws = self._between(qq)
        out: list[float] = []
        for p, h in zip(phi, z):
            f = np.degrees(self.at(np.full((len(qq), 1), h), ws)[0][:, 0])
            o = np.argsort(f)
            out.append(look(p, f[o], qq[o]))
        return np.array(out)

    def slope(self, q0: int, q1: int) -> float:
        """mean rise of the hem (radians) between two keys"""
        i, j = (int(np.argmin(abs(self.q - q))) for q in (q0, q1))
        x, y, z = (float(q) for q in self.grid[j, -1] - self.grid[i, -1])
        return math.atan2(z, np.hypot(x, y))

    def lining(self, rows: int = 14, base: int = 2) -> Ints:
        """rows of real lining per column: tall where a fold shows its inside, so that the ink line runs round it"""
        h = np.full(len(self.q), base)
        for f in self.keys.folds:
            a, b = sorted((f.edge, f.inner))
            h[(self.q >= a - 0.6) & (self.q <= b + 1.2)] = rows
        return h

    def ink(self) -> F64:
        """line weight per vertex: fold edges fade in where the fold begins, everything gets finer towards the waist"""
        lw = self.keys.lw
        t = np.linspace(0, 1, len(self.z[0]))[None]
        w = np.zeros(self.z.shape)
        a = np.clip(self.weights, 0, 1)
        a = a / a.sum(1, keepdims=True)
        for k in range(self.nk):
            w += a[:, k, None] * (np.clip(lw[k](self.z), 0, 1) ** 0.7 if k in lw else 1.0)
        return np.clip(w * (0.22 + 0.78 * ss(0, 0.75, t)), 0, 1)

    def mesh(self, th: float = 0.0022, hem: int | Ints = 2, left: int = 1, right: int = 1) -> Shell:
        nr = len(self.grid[0])
        v, f, m, c, r = close_grid(self.grid, self.normals, th, hem, left, right)
        i = c * nr + r
        uv = np.stack([np.repeat(self.hem_arc, nr), self.drops.ravel()], 1)[i]
        return Shell(v, f, uv, m, self.phi.ravel()[i], self.z.ravel()[i], c, r)

def _drop(ps: F64) -> F64:
    """way down to the lower edge from every point of a sheet"""
    seg = np.linalg.norm(np.diff(ps, axis=1), axis=2)
    return np.concatenate([np.cumsum(seg[:, ::-1], 1)[:, ::-1], np.zeros((len(ps), 1))], 1)

# ================================================================ folds as key columns
@final
@dataclass(slots=True)
class Keys:
    """key columns that remember where the folds are (for the painter); lw: how much of its line a column has at a
    height"""

    columns: list[Key] = field(default_factory=list)
    folds: list[Fold] = field(default_factory=list)
    lw: dict[int, Shape] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.columns)

    def add(self, *k: tuple[Spec, Spec, float]) -> None:
        """columns as (phi, d, hem)"""
        self.columns += [Key(*q) for q in k]

    def fold(
        self,
        pe: float,
        ov: float,
        dt: float,
        dl: float,
        ze: float,
        zr: float,
        z0: float,
        z1: float,
        up: bool = False,
        soft: float = 3.0,
    ) -> None:
        """S-fold. The upper layer ends at pe (folded edge), the cloth runs back underneath by ov degrees and turns
        again.
        dt/dl = height of upper and lower layer, ze/zr = hem at the edge / at the inner turn, z0..z1 = where the fold
        grows from nothing to full.
        up=True mirrors it: the layer that comes NEXT lies on top. The hem keeps falling while the cloth turns, that
        makes the round S of a drawn swag."""

        def g(z: F64) -> F64:
            return 1 - ss(z1, z0, z)

        sg = -1 if up else 1
        dm = (dt + dl) / 2
        ds = zr - ze
        hs = dt - dl

        def turn(p: float, q: float) -> Shape:
            return lambda z: pe + sg * lerp(q, p, g(z))

        def rise(d: float) -> Shape:
            return lambda z: lerp(dm, d, g(z))

        ks = [
            Key(turn(p, q), rise(d), ze + ds * h)
            for p, q, d, h in (
                (-soft, -3.6, dt, -0.16),
                (-0.32, -2.2, dt - 0.045 * hs, 0.02),
                (0, -1.1, dt - 0.26 * hs, 0.24),
                (-0.20 * ov, 0, dl + 0.55 * hs, 0.46),
                (-0.80 * ov, 1.1, dl + 0.40 * hs, 0.70),
                (-ov, 2.2, dl + 0.17 * hs, 0.86),
                (-ov + min(soft, ov * 0.42), 3.6, dl, 1.03),
            )
        ]
        i = len(self)
        self.columns += ks[::-1] if up else ks
        self.lw.update({i + n: g for n in range(7)})
        self.folds.append(Fold(edge=i + (4 if up else 2), inner=i + (1 if up else 5), up=up, z0=z0, z1=z1, pe=pe))

    def relax(self) -> None:
        """above the start of a fold the cloth lies flat: give the keys between two folds an even spacing there, so
        nothing runs backwards"""
        for n, a in enumerate(self.folds):
            b = self.folds[n + 1] if n + 1 < len(self.folds) else None
            i0 = max(a.edge, a.inner) + (3 if a.up else 2)
            i1 = len(self) if b is None else min(b.edge, b.inner) - (1 if b.up else 2)
            if i1 <= i0:
                continue
            hi = b.pe - 4.4 if b else float(spec(self.columns[-1].phi, np.array([0.3]))[0]) + 2.0
            for i in range(i0, i1):
                u = (i - i0 + 0.5) / (i1 - i0)
                k = self.columns[i]
                k.phi = _relaxed(k.phi, lerp(a.pe + 4.4, hi, u), a, b or a, ss(0.35, 1, u))

def _relaxed(phi: Spec, flat: float, a: Fold, b: Fold, t: float) -> Shape:
    """phi where the folds a and b are, `flat` where both have ended; t: how near b is"""

    def g(z: F64) -> F64:
        return lerp(1 - ss(a.z1, a.z0, z), 1 - ss(b.z1, b.z0, z), t)

    return lambda z: lerp(flat, spec(phi, z), g(z))

def _minus(phi: Spec) -> Shape:
    return lambda z: -spec(phi, z)

def mirror(ks: Keys) -> Keys:
    n = len(ks) - 1
    return Keys(
        columns=[replace(k, phi=_minus(k.phi)) for k in ks.columns[::-1]],
        folds=[replace(f, edge=n - f.edge, inner=n - f.inner, up=not f.up, pe=-f.pe) for f in ks.folds[::-1]],
        lw={n - i: g for i, g in ks.lw.items()},
    )

def over_side(sd: int = 1, j: float = 0.0) -> Keys:
    """white overskirt from the front edge round the hip: small fall at the ornament, big swag, second swag, end under
    the back panel"""
    e = [(1.15, 22), (1.10, 26), (1.07, 35), (1.045, 40.5), (0.94, 39.5), (0.80, 34.5), (0.72, 31.5), (0.60, 30.5)]

    def sh(o: float, m: float = 0.0) -> list[tuple[float, float]]:
        return [(z, min(p + o, 41.8 - m)) for z, p in e]

    ks = Keys()
    ks.add(
        (sh(0, 1.5), [(1.15, 0.013), (1.05, 0.0165), (0.92, 0.0215), (0.80, 0.029)], 0.655),
        (sh(1.4, 1.0), [(1.15, 0.017), (1.05, 0.0210), (0.92, 0.0265), (0.80, 0.0335)], 0.654),
        (sh(4.4, 0.5), [(1.15, 0.022), (1.05, 0.0285), (0.92, 0.0345), (0.80, 0.0365)], 0.648),
        (
            [(1.15, 37), (1.10, 38.5), (1.05, 42), (0.94, 42), (0.80, 39.5), (0.6, 38.5)],
            [(1.15, 0.030), (1.05, 0.0345), (0.92, 0.0375), (0.80, 0.0385)],
            0.640,
        ),
    )
    ks.fold(47, 7.5, 0.0465, 0.0300, 0.622, 0.584, 0.80, 0.655, soft=2.6)
    ks.add(
        (49.5 + j, 0.0345, 0.572),
        (56.5, 0.0300, 0.561),
        (65.5 - j, 0.0415, 0.550),
        (75, 0.0320, 0.541),
        (86 + j, 0.0430, 0.529),
        (97, 0.0410, 0.513),
    )
    ks.fold(115.5 - j, 14, 0.0555, 0.0290, 0.490, 0.416, 1.10, 0.72)
    ks.add(
        (110.5, 0.0300, 0.413),
        (116.5, 0.0385, 0.410),
        (123 + j, 0.0315, 0.405),
        (129.5, 0.0420, 0.400),
        (136, 0.0430, 0.395),
    )
    ks.fold(145.5 + j, 12, 0.0500, 0.0275, 0.387, 0.320, 0.92, 0.50)
    ks.add(
        (141.5, 0.0290, 0.316), (147, 0.0345, 0.310), (153, 0.0290, 0.302), (159, 0.0260, 0.296), (166, 0.0240, 0.291)
    )
    ks.relax()

    # the swags stand off at the hips
    def puff(phi: Spec) -> Shape:
        def f(z: F64) -> F64:
            a = spec(phi, z)
            return 0.0155 * np.exp(-(((z - 0.505) / 0.070) ** 2)) * ss(60, 92, a) * (1 - ss(126, 150, a))

        return f

    for k in ks.columns:
        k.e = puff(k.phi)
    return ks if sd > 0 else mirror(ks)

def over_back() -> Keys:
    k = Keys()
    k.add(
        (160, 0.0275, 0.284),
        (155, 0.0280, 0.280),
        (151.2, 0.0305, 0.274),
        (150.4, 0.0350, 0.269),
        (152.4, 0.0385, 0.2655),
        (159.5, 0.0345, 0.260),
        (166.5, 0.0405, 0.256),
        (172.5, 0.0340, 0.253),
    )
    k.fold(178.6, 6.5, 0.0425, 0.0275, 0.2490, 0.2525, 1.0, 0.60, up=True)
    k.add(
        (188.5, 0.0355, 0.252),
        (195, 0.0415, 0.256),
        (201, 0.0345, 0.260),
        (207.2, 0.0385, 0.2655),
        (209.6, 0.0350, 0.269),
        (208.8, 0.0305, 0.274),
        (205, 0.0280, 0.280),
        (200, 0.0275, 0.284),
    )
    return k

class Pleat(NamedTuple):
    """The visible part of a pleat: its first and its last key; whether it lies on top of its neighbours there."""

    first: int
    last: int
    over_start: bool
    over_end: bool

def pleats(
    bounds: Sequence[float],
    types: str,
    hi: float,
    lo: float,
    zh: Callable[[float], float],
    ov: float = 3.6,
    bulge: float = 0.003,
    arc: float = 0.004,
    step: float = 0.0025,
    n: int = 5,
) -> tuple[Keys, list[int], list[Pleat]]:
    """knife pleats with crisp edges. bounds in degrees; types[k]='L' the pleat after the boundary lies on top, 'R'
    the pleat before it does. -> keys, quads between them, pleats"""
    ks = Keys()
    sub: list[int] = []
    faces: list[Pleat] = []

    def add(p: float, d: float, z: float, m: int) -> None:
        ks.add((p, d, z))
        sub.append(m)

    ns = len(bounds) - 1
    for k in range(ns):
        a, b = bounds[k], bounds[k + 1]
        hs = types[k] == "L"
        he = types[k + 1] == "R"
        w = b - a
        if hs and k > 0:  # inner turn of the previous pleat, return, top edge
            add(a + ov, lo, zh(a) + step, 1)
            add(a + ov + 0.25, lo + 0.0016, zh(a) + step, 1)
            add(a + ov - 0.4, lo + 0.0032, zh(a) + step * 0.7, 2)
            add(a + 0.35, hi * 0.62, zh(a) + 0.001, 1)
            add(a, hi * 0.80, zh(a) + 0.0005, 1)
            add(a + 0.3, hi * 0.96, zh(a), 1)
        u = np.linspace(0, 1, n + 1)
        u = u if k == 0 else u[1:] if hs else u
        i0 = len(ks) - (1 if hs and k > 0 else 0)
        for t in u:
            h = lerp(
                a=hi if hs else lo + 0.0012,
                b=hi if he else lo + 0.0012,
                t=t ** (1.5 if he and not hs else 1) if not hs else 1 - (1 - t) ** 1.5 if not he else t,
            ) + bulge * 4 * t * (1 - t)
            add(
                p=a + w * t * (1 if not he else 0.985),
                d=h,
                z=zh(a + w * t) - arc * 4 * t * (1 - t) + (step if (not he and t > 0.9) or (not hs and t < 0.1) else 0),
                m=1,
            )
        faces.append(Pleat(i0, len(ks) - 1, hs, he))
        if he and k < ns - 1:
            add(b, hi * 0.80, zh(b) + 0.0005, 1)
            add(b - 0.35, hi * 0.62, zh(b) + 0.001, 1)
            add(b - ov + 0.4, lo + 0.0032, zh(b) + step * 0.7, 2)
            add(b - ov - 0.25, lo + 0.0016, zh(b) + step, 1)
            add(b - ov, lo, zh(b) + step, 1)
    return ks, sub[:-1], faces

def front_sheet() -> tuple[Cloth, list[Pleat]]:
    def lift(z: F64) -> F64:
        return 0.0065 * ss(0.44, 0.27, z)

    def zh(p: float) -> float:
        return 0.236 + 0.030 * np.sin(rad(p)) ** 2 + 0.045 * (ss(33.0, 36.0, -p) + ss(41.0, 43.0, p))

    ks, sub, faces = pleats(
        bounds=(-50, -41, -32.5, -21.6, -12.6, -0.9, 10.6, 20.0, 27.6, 37, 47),
        types="LLLLLLRRRRR",
        hi=0.0140,
        lo=0.0010,
        zh=zh,
    )
    for k in ks.columns:  # at the sides, under the black and the orange cloth, the pleats lie flat
        p, d = k.phi, k.d
        if isinstance(p, (float, int)) and isinstance(d, (float, int)) and abs(p) >= 33:
            k.d = lerp(d, 0.0022 + 0.16 * d, min(1, (abs(p) - 33) / 3))
        k.e = lift
    return Cloth(ks, sub, rows=30, mode="lin", pack=1.1), faces

def black_sheet(sd: int) -> Cloth:
    def zh(p: float) -> float:
        return 0.247 + 0.032 * np.sin(rad(p)) ** 2

    ks = Keys()

    def k(p: float, d: float) -> tuple[float, float, float]:
        return (p, d, zh(p))

    if sd > 0:
        a, b = (39, 0.0125), ((43.5, 0.0150), (51, 0.0140), (57, 0.0200), (63, 0.0245))
        f1, f2 = 70, 108
        fe = [(0.97, 46), (0.80, 42), (0.60, 39), (0.24, 39)]
    else:
        a, b = (32.4, 0.0160), ((36, 0.0180), (42, 0.0150), (47, 0.0190), (52.5, 0.0245))
        f1, f2 = 60, 100
        fe = [(1.10, 41.5), (0.97, 41.0), (0.86, 37.5), (0.77, 35), (0.68, 33.4), (0.24, 32.4)]
    ks.add((fe, a[1], zh(a[0])))
    for i, (p, d) in enumerate(b):
        ks.add(([(0.97, max(p, 48.5 + i * 1.2)), (0.80, max(p, 44 + i * 1.3)), (0.60, p)], d, zh(p)))
    ks.fold(f1, 6.5, 0.0260, 0.0110, zh(f1), zh(f1) + 0.004, 0.78, 0.42, soft=2.2)
    m = (f1 + f2) / 2
    ks.add(k(f1 + 5, 0.0135), k(m - 5, 0.0185), k(m + 4, 0.0150), k(f2 - 12, 0.0215), k(f2 - 7, 0.0250))
    ks.fold(f2, 6.5, 0.0260, 0.0110, zh(f2), zh(f2) + 0.004, 0.78, 0.42, soft=2.2)
    ks.add(k(f2 + 5, 0.0130), k(f2 + 13, 0.0185), k(f2 + 22, 0.0140), k(137, 0.0180), k(143, 0.0145))

    def lift(z: F64) -> F64:
        return 0.0045 * ss(0.46, 0.31, z)

    for q in ks.columns:
        q.e = lift
    return Cloth(ks if sd > 0 else mirror(ks), 4, rows=28, top=1.09, pack=1.1)

def orange_sheet() -> Cloth:
    fe = [(1.10, 41.0), (0.97, 41.0), (0.86, 36.5), (0.77, 32), (0.70, 29.4), (0.60, 27.6), (0.24, 26.2)]

    def e(o: float) -> list[tuple[float, float]]:
        return [(z, min(p + o, 43)) for z, p in fe]

    ks = Keys()
    ks.add(
        (e(0), 0.0205, 0.232),
        (e(1.2), 0.0225, 0.238),
        (e(5), 0.0235, 0.256),
        (e(9.2), 0.0220, 0.277),
        (e(13.5), 0.0285, 0.300),
    )
    ks.fold(45.9, 5, 0.0325, 0.0225, 0.330, 0.300, 0.555, 0.350, soft=2.2)
    del ks.columns[-1]

    def flat(d: Spec) -> Shape:
        """flat where the overskirt covers it"""

        def f(z: F64) -> F64:
            v = spec(d, z)
            return lerp(np.minimum(v, 0.0225), v, 1 - ss(0.45, 0.565, z))

        return f

    def lift(z: F64) -> F64:
        return 0.0080 * ss(0.46, 0.28, z)

    for k in ks.columns:
        k.d = flat(k.d)
        k.e = lift
    return Cloth(ks, 4, rows=28, top=1.09, pack=1.1)

@dataclass(frozen=True, slots=True)
class End:
    """A hanging end: x of its folded and of its free edge, extra height e over the cloth below, its top and how far
    down it hangs."""

    fold: Course
    free: Course
    e: Course
    top: float
    foot: float

def tail_keys(
    end: End,
    h_e: float,
    h_f: float,
    h_u: float,
    g_u: float,
    d: float,
    wave: tuple[float, float, float, float, float],
    back: bool = False,
    top_u: float = 0.97,
) -> Keys:
    """hanging end with one diagonal fold. Seen from outside: front part between the folded edge and the free edge,
    its hem runs
    from h_e to h_f; the cloth turns under at the fold and comes back below, down to h_u at the fraction g_u of the
    width."""

    def mix(g: float) -> Shape:
        return lambda z: lerp(xphi(spec(end.fold, z), z, d, back), xphi(spec(end.free, z), z, d, back), g)

    def es(o: float) -> Shape:
        return lambda z: spec(end.e, z) + o

    def height_at(g: float) -> float:
        return lerp(h_e - 0.004, h_u, g / g_u)

    return Keys(
        columns=[
            *(Key(mix(g), d - 0.006, height_at(g), es(-0.0012), top_u) for g in (g_u, g_u * 0.66, g_u * 0.33)),
            Key(mix(0.045), d - 0.0050, height_at(0.045), es(-0.0010)),
            Key(mix(0.0), d - 0.0025, h_e, es(0)),
            Key(mix(0.035), d - 0.0003, lerp(h_e, h_f, 0.045), es(0)),
            *(Key(mix(g), d + w, lerp(h_e, h_f, g), es(0)) for g, w in zip((0.25, 0.45, 0.66, 0.86, 1.0), wave)),
        ],
        folds=[Fold(edge=4, inner=3, up=True, z0=1.1, z1=0.6)],
    )

SASH: Final[End] = End(
    fold=[
        (1.15, 0.0375),
        (1.133, 0.0370),
        (1.10, 0.0375),
        (1.05, 0.0395),
        (0.98, 0.0385),
        (0.91, 0.0367),
        (0.84, 0.0297),
        (0.77, 0.0245),
        (0.71, 0.0190),
        (0.60, 0.012),
    ],
    free=[
        (1.15, 0.0540),
        (1.133, 0.0590),
        (1.10, 0.0710),
        (1.05, 0.0860),
        (0.98, 0.099),
        (0.91, 0.114),
        (0.84, 0.133),
        (0.60, 0.165),
    ],
    e=[
        *(
            (z, over_waist(0.047, z, o, 0.0245))
            for z, o in (
                (1.15, 0.0078),
                (1.132, 0.0080),
                (1.112, 0.0094),
                (1.09, 0.0100),
                (1.075, 0.0100),
                (1.045, 0.0088),
            )
        ),
        (0.985, 0.0040),
        (0.60, 0.0035),
    ],
    top=1.146,
    foot=0.655,
)
TAIL: Final[End] = End(
    fold=[
        (1.16, 0.017),
        (1.146, 0.0225),
        (1.05, 0.061),
        (0.96, 0.0875),
        (0.875, 0.108),
        (0.787, 0.131),
        (0.70, 0.157),
        (0.63, 0.184),
        (0.577, 0.198),
        (0.516, 0.211),
        (0.45, 0.22),
    ],
    free=[
        (1.16, 0.006),
        (1.146, 0.0115),
        (1.05, 0.033),
        (0.96, 0.049),
        (0.875, 0.063),
        (0.787, 0.079),
        (0.70, 0.093),
        (0.63, 0.106),
        (0.577, 0.111),
        (0.45, 0.120),
    ],
    e=[(1.17, 0.0110), (1.12, 0.0105), (1.06, 0.0090), (0.45, 0.0085)],
    top=1.165,
    foot=0.470,
)
# the orange tail: top, and how far down it hangs
OTAIL: Final[tuple[float, float]] = (1.160, 0.690)
END_SUB: Final[tuple[int, ...]] = (3, 3, 3, 2, 2, 3, 3, 3, 3, 3)

def sash_sheet() -> Cloth:
    keys = tail_keys(
        end=SASH,
        h_e=0.711,
        h_f=0.835,
        h_u=0.651,
        g_u=0.86,
        d=0.0245,
        wave=(0.0022, -0.0008, 0.0026, 0.0, 0.0012),
    )
    return Cloth(keys, END_SUB, rows=26, top=SASH.top, pack=1.15)

def tail_sheet(sd: int) -> Cloth:
    k = tail_keys(
        end=TAIL,
        h_e=0.516,
        h_f=0.577,
        h_u=0.466,
        g_u=0.56,
        d=0.0490,
        wave=(0.0018, -0.0006, 0.0020, 0.0002, 0.0),
        back=True,
        top_u=0.80,
    )
    if sd < 0:
        return Cloth(mirror(k), END_SUB[::-1], rows=30, top=TAIL.top, pack=1.1)
    return Cloth(k, END_SUB, rows=30, top=TAIL.top, pack=1.1)

def otail_sheet(sd: int) -> Cloth:
    e = [(1.17, 0.0080), (1.10, 0.0068), (1.05, 0.0048), (0.6, 0.0046)]

    def across(x: float) -> Shape:
        t = [
            (1.16, 0.010 + x * 0.10),
            (1.05, 0.0114 + (x - 0.0114) * 0.62),
            (0.90, 0.0100 + (x - 0.010) * 0.86),
            (0.80, x),
            (0.60, x),
        ]
        return lambda z: xphi(spec(t, z), z, 0.047, True)

    def es(o: float) -> Shape:
        return lambda z: spec(e, z) + o

    k = Keys(
        columns=[
            Key(across(x), d, h, es(o), t)
            for x, h, d, o, t in (
                (0.094, 0.696, 0.0425, -0.0022, 0.92),
                (0.076, 0.709, 0.0428, -0.0022, 0.92),
                (0.058, 0.7235, 0.0430, -0.0022, 0.92),
                (0.0455, 0.7345, 0.0436, -0.0018, 0.95),
                (0.0425, 0.7385, 0.0450, -0.0012, 1.0),
                (0.0475, 0.7440, 0.0458, -0.0008, 1.05),
                (0.062, 0.7555, 0.0460, -0.0006, 1.12),
                (0.0705, 0.7630, 0.0465, -0.0004, 1.16),
                (0.0725, 0.7665, 0.0480, 0, 1.16),
                (0.0695, 0.7705, 0.0498, 0, 1.16),
                (0.054, 0.7795, 0.0512, 0, 1.16),
                (0.034, 0.7910, 0.0498, 0, 1.16),
                (0.012, 0.8050, 0.0506, 0, 1.16),
            )
        ],
        folds=[Fold(edge=8, inner=4, up=True, z0=1.0, z1=0.8)],
    )
    return Cloth(k if sd > 0 else mirror(k), 3, rows=22, top=OTAIL[0], pack=1.1)

# ================================================================ what the painter needs to know about a sheet
def _scale(c: Cloth, i: int, j: int, along: int) -> Scale:
    """width of the cloth between columns i and j at a height (measured on the column `along`), per metre of its hem"""
    across: F64 = c.grid[j] - c.grid[i]
    r = np.linalg.norm(across, axis=1) / abs(c.hem_arc[j] - c.hem_arc[i])
    v: F64 = c.drops[along]
    return lambda t: look(t, v[::-1], r[::-1])

def mid_scale(c: Cloth, q0: int, q1: int) -> Scale:
    """the same between two keys"""
    i, j = (int(np.argmin(abs(c.q - q))) for q in (q0, q1))
    return _scale(c, i, j, (i + j) // 2)

def drape(c: Cloth) -> skirt_paint.Drape:
    um = float(c.hem_arc[-1])
    folds = c.keys.folds
    ph = np.degrees(c.phi[:, -1])
    fs: list[skirt_paint.Fold] = []
    for f in folds:
        pe = ph[np.argmin(abs(c.q - f.edge))]
        i = int(np.argmin(abs(c.q - f.inner)))
        sg = -1 if f.up else 1
        j = i
        while 0 < j < len(ph) - 1 and (ph[j] - pe) * sg < 0:
            j += sg
        fs.append(skirt_paint.Fold(c.arc_at(f.edge), float(c.hem_arc[j]), min(0.95, (f.z0 - c.zh[i]) * 1.12)))
    fk = {q for f in folds for q in range(min(f.edge, f.inner) - 2, max(f.edge, f.inner) + 3)}
    dh = np.array([look(k.hem, c.zz, d) for k, d in zip(c.keys.columns, c.depths)])
    val: list[skirt_paint.Swell] = []
    rid: list[skirt_paint.Swell] = []
    for i in range(1, c.nk - 1):
        if i in fk and i - 1 in fk and i + 1 in fk:
            continue
        w = (c.arc_at(i + 1) - c.arc_at(i - 1)) * 0.5
        if dh[i] < dh[i - 1] and dh[i] < dh[i + 1]:
            val.append(skirt_paint.Swell(c.arc_at(i), w, 0.52 + 0.12 * math.sin(i * 2.3)))
        if dh[i] > dh[i - 1] and dh[i] > dh[i + 1]:
            rid.append(skirt_paint.Swell(c.arc_at(i), w, 0.52 + 0.12 * math.cos(i * 1.9)))
    sp: list[tuple[float, float]] = []
    a = 0.0
    for f, q in zip(folds, fs):
        sp.append((a, q.low if f.up else q.edge))
        a = q.edge if f.up else q.low
    sp.append((a, um))
    edges = (skirt_paint.Edge(0.0, 1, _scale(c, 0, 2, 0)), skirt_paint.Edge(um, -1, _scale(c, -1, -3, -1)))
    return skirt_paint.Drape(um, fs, val, rid, sp, edges)

def u_at(c: Cloth, phi: float) -> float:
    """hem position of the top layer at angle phi (deg)"""
    p = np.degrees(c.phi[:, -1])
    d: F64 = c.d[:, -1]
    found: list[tuple[float, float]] = []
    for i in range(len(p) - 1):
        if (p[i] - phi) * (p[i + 1] - phi) <= 0 and p[i] != p[i + 1]:
            t = (phi - p[i]) / (p[i + 1] - p[i])
            found.append(
                (float(d[i] + (d[i + 1] - d[i]) * t), float(c.hem_arc[i] + (c.hem_arc[i + 1] - c.hem_arc[i]) * t))
            )
    return max(found, key=lambda q: q[0])[1]

def u_col(c: Cloth, phi: float, z: float) -> tuple[float, float]:
    """(hem coordinate, distance from the hem) of the outermost cloth column at angle phi (deg), height z"""
    p, d, _ = c.at(np.full((len(c.q), 1), z))
    near = np.argsort(abs(np.degrees(p[:, 0]) - phi))[:6]
    i = near[np.argmax(d[near, 0])]
    return float(c.hem_arc[i]), look(-z, -c.z[i], c.drops[i])

def rl(
    m: bpy.types.Material,
    img: str,
    metal: bool = True,
    gain: float | None = None,
    into: float | None = None,
    size: float | None = None,
) -> bpy.types.Material:
    """the relief picture that belongs to a painted cloth goes to the shader (costume_fx)"""
    from char.lib import costume_fx

    return costume_fx.relief(m, img[:-4] + "_h.png", metal=metal, gain=gain, into=into, size=size)

type Info = (
    skirt_paint.FrontInfo
    | skirt_paint.OverInfo
    | skirt_paint.BlackInfo
    | skirt_paint.OrangeInfo
    | skirt_paint.SashInfo
    | skirt_paint.TailInfo
    | skirt_paint.BandInfo
    | skirt_boot.BootInfo
)
type Told = Info | skirt_paint.Drape | skirt_paint.EndInfo | float | str | Scale | Sequence[Told] | None

def told(x: Told) -> str:
    """everything a painter is told, as text that does not depend on the last digits of a number"""
    if x is None or isinstance(x, (str, int)):
        return repr(x)
    if isinstance(x, float):
        return repr(round(float(x), 4))
    if is_dataclass(x):
        return "(" + ", ".join(told(getattr(x, f.name)) for f in fields(x)) + ")"
    if callable(x):
        return told([x(t) for t in (0.0, 0.2, 0.5, 0.8)])
    return "[" + ", ".join(told(v) for v in x) + "]"

def tex(name: str, paint: Callable[[str], None], known: str = "", source: str = skirt_paint.__file__) -> str:
    """draw a texture once; redraw when the painter (its file is `source`) or what it knows of the panel changes"""
    sig = hashlib.md5((stitch.sources(source, stitch.__file__) + known).encode()).hexdigest()[:10]
    p = f"{TEX}/{name}_{sig}.png"  # the name carries the version: a model that is already in use keeps its own pictures
    if not os.path.exists(p):
        os.makedirs(TEX, exist_ok=True)
        paint(p)
    return p

@final
@dataclass(frozen=True, slots=True)
class Dress[T: Info]:
    """A sheet of cloth, its painter and what that is told."""

    cloth: Cloth
    info: T
    paint: Callable[[T, str], None]

    def picture(self, name: str) -> str:
        return tex(name, lambda p: self.paint(self.info, p), told(self.info))

type Big = (
    Dress[skirt_paint.FrontInfo]
    | Dress[skirt_paint.OverInfo]
    | Dress[skirt_paint.BlackInfo]
    | Dress[skirt_paint.OrangeInfo]
)
type Small = Dress[skirt_paint.SashInfo] | Dress[skirt_paint.TailInfo]

def sheets() -> dict[str, Big]:
    """all big sheets with what their painters have to know"""
    s_all: dict[str, Big] = {}
    c, faces = front_sheet()
    s_all["front"] = Dress(
        cloth=c,
        info=skirt_paint.FrontInfo(
            umax=float(c.hem_arc[-1]),
            faces=[skirt_paint.Face(c.arc_at(a), c.arc_at(b), hs, he) for a, b, hs, he in faces],
        ),
        paint=skirt_paint.tex_front,
    )
    for sd, n, seed in ((1, "L", 1), (-1, "R", 2)):
        c = Cloth(over_side(sd, 0.0 if sd > 0 else 1.2), 4, rows=36)
        d = drape(c)
        last = len(d.spans) - 1 if sd > 0 else 0
        s_all["over" + n] = Dress(
            cloth=c,
            info=skirt_paint.OverInfo(
                drape=d,
                spans=[skirt_paint.Span(a, b, "mid" if i == last else "vine") for i, (a, b) in enumerate(d.spans)],
                seed=seed,
                edges=[d.edges[0 if sd > 0 else 1]],
                gather=(u_col(c, sd * 46.5, 0.80), sd),
            ),
            paint=skirt_paint.tex_over,
        )
        c = black_sheet(sd)
        s_all["black" + n] = Dress(
            cloth=c,
            info=skirt_paint.BlackInfo(
                drape=drape(c),
                front=0 if sd > 0 else 1,
                flowers=[
                    skirt_paint.Flower(u_at(c, sd * q), 0.082, r)
                    for q, r in (
                        ((87, 0.028), (125, 0.025), (57, 0.0245))
                        if sd > 0
                        else ((47, 0.029), (82, 0.0265), (122, 0.0255))
                    )
                ],
                seed=seed,
            ),
            paint=skirt_paint.tex_black,
        )
    c = Cloth(over_back(), 4, rows=36)
    d = drape(c)
    s_all["overB"] = Dress(
        cloth=c,
        info=skirt_paint.OverInfo(
            drape=d,
            spans=[
                skirt_paint.Span(a + (0.05 if i == 0 else 0), b - (0.05 if i == 1 else 0), "tall")
                for i, (a, b) in enumerate(d.spans)
            ],
            seed=3,
        ),
        paint=skirt_paint.tex_over,
    )
    c = orange_sheet()
    s_all["orange"] = Dress(
        cloth=c,
        info=skirt_paint.OrangeInfo(drape(c), slope=c.slope(0, 4), flower=(0.047, 0.060)),
        paint=skirt_paint.tex_orange,
    )
    return s_all

def small_sheets() -> dict[str, Small]:
    def end(c: Cloth, height: float) -> skirt_paint.EndInfo:
        f = c.keys.folds[0]
        return skirt_paint.EndInfo(
            umax=float(c.hem_arc[-1]),
            height=height,
            edge=c.arc_at(f.edge),
            scale=mid_scale(c, f.edge, f.edge + (4 if f.up else -4)),
            slope=c.slope(f.edge + 1, f.edge + 5),
            slope_low=c.slope(0, f.inner - 1),
        )

    s_all: dict[str, Small] = {}
    c = sash_sheet()
    s_all["sash"] = Dress(
        cloth=c,
        info=skirt_paint.SashInfo(
            end=end(c, 0.56),
            streaks=[
                skirt_paint.Streak(0.20, 0.10, 0.42),
                skirt_paint.Streak(0.55, 0.14, 0.30),
                skirt_paint.Streak(0.80, 0.09, 0.45),
                skirt_paint.Streak(0.38, 0.05, 0.55),
                skirt_paint.Streak(0.93, 0.07, 0.2),
            ],
            twigs=3,
            seed=1,
        ),
        paint=skirt_paint.tex_sash,
    )
    c = tail_sheet(1)
    e = end(c, 0.76)
    s_all["tail"] = Dress(
        cloth=c,
        info=skirt_paint.TailInfo(e, skirt_paint.Flower(lerp(e.edge, e.umax, 0.50), 0.066, 0.0225), seed=1),
        paint=skirt_paint.tex_tail,
    )
    c = otail_sheet(1)
    e = end(c, 0.50)
    s_all["otail"] = Dress(
        cloth=c,
        info=skirt_paint.SashInfo(
            end=e,
            streaks=[skirt_paint.Streak(0.25, 0.12, 0.2), skirt_paint.Streak(0.62, 0.16, 0.1)],
            twigs=2,
            seed=2,
            sides=[e.umax],
            size=0.9,
        ),
        paint=skirt_paint.tex_sash,
    )
    return s_all

# ================================================================ underskirt with gathered flounce
def meander(om: float, tau: F64) -> tuple[F64, F64]:
    """one period of a hanging gather: x (0..1, may overhang), y (0..1); om = steepest angle in degrees"""
    t = np.linspace(0, 1, 241)
    a = rad(om) * np.sin(2 * np.pi * t)
    x: F64 = np.r_[0, np.cumsum(0.5 * (np.cos(a[1:]) + np.cos(a[:-1])))]
    y: F64 = np.r_[0, np.cumsum(0.5 * (np.sin(a[1:]) + np.sin(a[:-1])))]
    x /= x[-1]
    y = (y - y.min()) / (y.max() - y.min())
    return np.interp(tau, t, x), np.interp(tau, t, y)

SEAM: Final[float] = 0.092

def cover(cl: Sequence[Cloth], clear: float = 0.0066, flare: float = 0.95) -> Callable[[F64, F64], F64]:
    """how high a layer may stand at (phi, z) without coming through the cloth that lies over it: `clear` metres (its
    thickness, ink and the give of a step) under the lowest place that shows there; below the hem of that cloth it may
    open at the slope `flare`.
    cl: Cloth sheets. -> function(phi rad, z) -> metres above the base surface"""
    ph = np.arange(-180, 180, 0.5)
    zz = np.arange(0.46, 0.14, -0.003)
    qs = np.full((len(ph), len(zz)), -1.0)
    for c in cl:
        q = c.d * mth(c.z) + c.e
        a = (np.degrees(c.phi) + 180) % 360 - 180
        for i in range(len(a) - 1):
            for t in np.linspace(0, 1, 7):
                z: F64 = c.z[i] + (c.z[i + 1] - c.z[i]) * t
                p: F64 = a[i] + ((a[i + 1] - a[i] + 180) % 360 - 180) * t
                w: F64 = q[i] + (q[i + 1] - q[i]) * t
                o = np.argsort(z)
                j = np.where((zz >= z.min()) & (zz <= z.max()))[0]
                k = np.round((np.interp(zz[j], z[o], p[o]) + 180) / 0.5).astype(int) % len(ph)
                np.maximum.at(qs, (k, j), np.interp(zz[j], z[o], w[o]))
    a_all = np.where(qs < 0, 9.0, qs - clear)
    # two degrees to both sides: the lower side of a pleat counts
    a_all = np.min([np.roll(a_all, i, 0) for i in range(-4, 5)], 0)
    for j in range(1, len(zz)):
        a_all[:, j] = np.minimum(a_all[:, j], a_all[:, j - 1] + flare * (zz[j - 1] - zz[j]))
    a_all = np.mean([np.roll(a_all, i, 0) for i in range(-3, 4)], 0)

    def f(phi: F64, z: F64) -> F64:
        x = ((np.degrees(phi) + 180) % 360) / 0.5
        i = np.floor(x).astype(int)
        u = x - i
        y = np.clip((zz[0] - z) / 0.003, 0, len(zz) - 1.001)
        j = y.astype(int)
        v = y - j

        def g(i_: Ints, j_: Ints) -> F64:
            return a_all[i_ % len(ph), j_]

        return lerp(lerp(g(i, j), g(i + 1, j), u), lerp(g(i, j + 1), g(i + 1, j + 1), u), v)

    return f

def under(d: F64, cap: F64, s: float = 0.0012) -> F64:
    """d, softly limited to cap"""
    m = np.minimum(d, cap)
    return m - s * np.log(np.exp(-(d - m) / s) + np.exp(-(cap - m) / s))

class Ruffle(NamedTuple):
    """Gathers (columns x rows): points, normals, angle and height of every point; u per column, v per row."""

    p: F64
    n: F64
    phi: F64
    z: F64
    u: F64
    v: F64

def flounce(
    n: int = 54,
    m: int = 17,
    rows: int = 13,
    seed: int = 5,
    om0: float = 58,
    om: tuple[float, float] = (80, 107),
    hemk: float = 0.012,
    sk: float = 0.26,
    top: float = SEAM,
    low: float = 0.0,
    base: tuple[float, float] = (0.0015, 0.004),
    high: float = 0.0205,
    cap: Callable[[F64, F64], F64] | None = None,
) -> Ruffle:
    """every fold has its own steepest angle at the hem: 70..88 degrees = a soft wave without a line, 90..107 = it
    lies over its neighbour. The angle is reached evenly, so the lines start at different heights and fan out; the hem
    rises and falls by `hemk`"""
    r = np.random.default_rng(seed)
    w = 1 + 0.40 * (r.random(n) * 2 - 1)
    b: F64 = np.r_[0, np.cumsum(w)] / w.sum() * 2 * math.pi
    amp = high * (1 + 0.36 * (r.random(n) * 2 - 1))
    skew = sk * (r.random(n) * 2 - 1)
    drop = 0.0045 * (r.random(n) * 2 - 1)
    oh = om[0] + (om[1] - om[0]) * r.permutation((np.arange(n) + 0.5) / n)
    tau: F64 = np.r_[np.tile(np.arange(m) / m, n), 0.0]
    k: Ints = np.r_[np.repeat(np.arange(n), m), n]
    kk = k % n

    def per_fold(a: F64) -> F64:
        ring: F64 = np.r_[a[-1], a, a[0]]
        return np.interp((k + tau - 0.5) % n, np.arange(-1, n + 1), ring)

    high_at = per_fold(amp)
    ds = per_fold(drop)
    v = np.linspace(0, 1, rows)
    ps: list[F64] = []
    phs: list[F64] = []
    zs: list[F64] = []
    for q in v:
        x = np.zeros(len(tau))
        y = np.zeros(len(tau))
        for i in range(n):
            c = kk == i
            x[c], y[c] = meander(om0 + (oh[i] - om0) * q**0.85, tau[c])
        ph: F64 = b[k] + (np.r_[b, b[1] + 2 * math.pi][k + 1] - b[k]) * (x + skew[kk] * (y - 0.5) * q * (y > 0))
        hem = zhem(ph)
        z = lerp(hem + top, hem + low - hemk * y + hemk * 0.55 + ds, q)
        d: F64 = lerp(*base, q) + high_at * (0.25 + 0.75 * q**1.1) * y
        d = d if cap is None else under(d, cap(ph, z))
        ps.append(body(ph, z, d)[0])
        phs.append(ph)
        zs.append(z)
    grid = np.stack(ps, 1)
    ns = grid_normals(grid)
    seam: F64 = ns[0] + ns[-1]
    ns[0] = ns[-1] = seam / np.linalg.norm(seam, axis=1, keepdims=True)
    return Ruffle(grid, ns, np.stack(phs, 1), np.stack(zs, 1), (k + tau) / 8.0, v)

def merged(parts: Iterable[tuple[str, Ints, F64]]) -> Weights:
    """weights with one entry for every bone"""
    ws: dict[str, tuple[list[Ints], list[F64]]] = {}
    for b, i, w in parts:
        idx, share = ws.setdefault(b, ([], []))
        idx.append(i)
        share.append(w)
    return [(b, np.concatenate(i), np.concatenate(w)) for b, (i, w) in ws.items()]

def _normal(vs: F64, f: Sequence[int]) -> F64:
    """direction a face looks to, by its first, second and fourth corner"""
    a: F64 = vs[f[0]]
    b: F64 = vs[f[1]]
    d: F64 = vs[f[3]]
    return np.cross(b - a, d - a)

def _turned(fs: Faces) -> Faces:
    return [f[::-1] for f in fs]

def shifted(fs: Faces, n: int) -> Faces:
    return [tuple(i + n for i in f) for f in fs]

def petticoat(ctx: Ctx, um: bpy.types.Material, v0: F64, f0: Faces, u0: F64, ph0: F64, zz0: F64) -> None:
    """the underskirt and, inside it, what one sees when the hem flies up: a gathered tier of muslin with an edge of
    openwork, closed above the knees by a ceiling of the same cloth"""
    from char.lib import toon

    im = tex("petti", skirt_paint.tex_petti)
    pm = toon.toon("sk_under_petti", "ivory", image=im, mult=(0.60, 0.475, 0.445), rim_depth=0.55, tones=toon.CLOTH)
    p, ns, ph, zz, u, v = flounce(
        n=32,
        m=10,
        rows=11,
        seed=8,
        om0=46,
        om=(60, 86),
        hemk=0.008,
        sk=0.22,
        top=0.435,
        low=0.052,
        base=(-0.012, -0.034),
        high=0.0165,
    )
    v1, f1, _m1, c, r = close_grid(p, ns, 0.0014, hem=11, left=0, right=0)
    u1 = np.stack([u[c], 1 - v[r]], 1)
    m = len(p)
    x0, y0, z0 = p[:, 0, 0], p[:, 0, 1], p[:, 0, 2]
    ym, zm = float(y0.mean()), float(z0.mean()) - 0.045
    q = np.array([1.0, 0.72, 0.44, 0.18, 0.02])
    v2 = np.concatenate([np.stack([lerp(0.0, x0, a), lerp(ym, y0, a), lerp(zm, z0, a**1.6)], 1) for a in q])
    f2: Faces = [
        (j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i)
        for j in range(len(q) - 1)
        for i in range(m - 1)
    ]
    u2 = np.stack([np.tile(u, len(q)), np.repeat(1 - 0.45 * (1 - q), m) * 0.90], 1)
    g = np.repeat(ss(1.0, 0.50, q), m)  # it hangs from the ribs and is carried by the thighs
    if _normal(v2, f2[5])[2] >= 0:
        f2 = _turned(f2)
    n0, n1 = len(v0), len(v1)
    wr = rib_list(rib_weights(np.tile(ph[:, 0], len(q)), np.tile(zz[:, 0], len(q))))
    i2 = np.arange(len(v2)) + n0 + n1
    wl = ss(-0.05, 0.05, v2[:, 0])
    ws = merged(
        [
            *rib_list(rib_weights(np.r_[ph0, ph[c, r]], np.r_[zz0, zz[c, r]])),
            *((b, i + n0 + n1, w * (1 - g[i])) for b, i, w in wr),
            ("thigh.L", i2, g * wl),
            ("thigh.R", i2, g * (1 - wl)),
        ]
    )
    us = np.concatenate([u0, np.concatenate([u1[list(f)] for f in f1]), np.concatenate([u2[list(f)] for f in f2])])
    _ = ctx.mesh(
        name="sk_under",
        v=np.concatenate([v0, v1, v2]),
        fs=[*f0, *shifted(f1, n0), *shifted(f2, n0 + n1)],
        mats=[um, rl(pm, im)],
        weights=ws,
        uv=us,
        outline=0,
        normals="keep",
        mat_idx=[0] * len(f0) + [1] * (len(f1) + len(f2)),
    )

def _rings(rows: int, k: int, first: int = 0) -> Faces:
    """quads between rings of k points that follow each other; first: number of the first point"""
    return [
        (first + i * k + j, first + i * k + (j + 1) % k, first + (i + 1) * k + (j + 1) % k, first + (i + 1) * k + j)
        for i in range(rows - 1)
        for j in range(k)
    ]

def drawers(ctx: Ctx, um: bpy.types.Material, n: str, sd: int) -> None:
    """long drawers of the same muslin, gathered into a stitched band under the knee; a small ruffle falls over the
    calf"""
    z = np.array([0.80, 0.74, 0.68, 0.62, 0.565, 0.52, 0.48, 0.45, 0.430, 0.418, 0.4135, 0.4030, 0.3985])
    lg = np.interp(z, [0.39, 0.46, 0.52, 0.60, 0.75, 0.95], [0.0500, 0.0500, 0.0475, 0.054, 0.070, 0.084])
    # close to the thigh: on her knees they would come through the front sheet that is drawn tight over them (S17)
    ea = np.interp(
        z,
        [0.3985, 0.4030, 0.4135, 0.418, 0.430, 0.45, 0.52, 0.60, 0.68, 0.80],
        [0.0034, 0.0040, 0.0040, 0.0034, 0.0085, 0.0100, 0.0095, 0.0040, 0.0010, 0.0010],
    )
    cx = np.interp(z, [0.095, 0.34, 0.52, 0.95], [0.0455, 0.0460, 0.056, 0.064])
    cy = np.interp(z, [0.30, 0.34, 0.42, 0.52, 0.95], [0.0445, 0.0430, 0.0290, 0.0070, 0.004])
    k = 48
    a = np.arange(k) * 2 * np.pi / k
    fo = np.interp(z, [0.4135, 0.430, 0.47, 0.60, 0.80], [0.0, 0.0022, 0.0030, 0.0016, 0.0])
    leg: list[F64] = []
    for h, r, e, f, x, y in zip(z, lg, ea, fo, cx, cy):
        q = r + e + f * np.sin(11 * a + 3 * h * 20) + f * 0.6 * np.sin(7 * a + 1.0 + h * 9)
        leg.append(np.stack([x + q * np.cos(a), y + q * np.sin(a), np.full(k, h)], 1))
    fs = _rings(len(z), k)
    us = np.stack(
        [np.tile(np.arange(k) / k * 2.6, len(z)), np.repeat(np.interp(z, [0.3985, 0.80], [0.55, 0.98]), k)], 1
    )
    # ruffle: twelve gathers
    f = 12
    m = f * 9
    t = np.linspace(0, 1, 7)
    b = np.arange(m) * 2 * np.pi / m
    w = 0.5 + 0.5 * np.cos(b * f + 0.6 * np.sin(b * 3))
    n0 = len(z) * k
    rs: list[F64] = []
    for q in t:
        h: float = 0.4010 - 0.036 * q
        r = 0.0535 + 0.0025 * np.sin(q * np.pi) + (0.0045 + 0.0095 * q) * q**0.6 + 0.0085 * q**0.8 * (w - 0.35)
        x = np.interp(h, [0.095, 0.34, 0.52], [0.0455, 0.0460, 0.056]) + r * np.cos(b)
        y = np.interp(h, [0.34, 0.42], [0.0430, 0.0290]) + r * np.sin(b)
        rs.append(np.stack([x, y, h - 0.004 * w * q], 1))
    frs = _rings(len(t), m, n0)
    ur = np.stack([np.tile(np.arange(m) / m * 3.0, len(t)), np.repeat(1 - t, m)], 1)
    vs = np.concatenate([*leg, *rs])
    loop: list[F64] = []
    for faces, uv, first, per in ((fs, us, 0, 2.6), (frs, ur, n0, 3.0)):
        for face in faces:
            u: F64 = uv[np.array(face) - first].copy()
            u[:, 0] += np.where(u[:, 0] < u[:, 0].max() - per / 2, per, 0.0)
            loop.append(u)  # the last quad closes the ring
    import bpy

    fr = bl.find(bpy.data.materials, "top_frill") or um
    i_ = np.arange(len(vs))
    zv = vs[:, 2]
    th = ss(0.44, 0.60, zv)
    h_ = ss(0.86, 0.97, zv)
    fa = [*fs, *frs]
    f0 = fa[2 * k]
    inwards = _normal(vs, f0) @ (vs[f0[0]] - np.array([cx[2], cy[2], vs[f0[0]][2]])) < 0
    if bool(inwards) != (sd < 0):  # mirrored it turns once more
        fa = _turned(fa)
        loop = [q[::-1] for q in loop]
    _ = ctx.mesh(
        name="sk_drawers" + n,
        v=vs * np.array([sd, 1, 1]),
        fs=fa,
        mats=[um, fr],
        weights=[("shin." + n, i_, 1 - th), ("thigh." + n, i_, th * (1 - h_)), ("hips", i_, th * h_)],
        uv=np.concatenate(loop),
        outline=0.0016,
        line="#5A3630",
        normals="keep",
        mat_idx=[0] * len(fs) + [1] * len(frs),
    )

# ================================================================ small parts
def _lids(rows: int, k: int) -> Faces:
    """the two ends of a tube of `rows` rings"""
    return [tuple(range(k))[::-1], tuple((rows - 1) * k + i for i in range(k))]

def _walls(columns: int, rows: int) -> Faces:
    """what closes the sides of a ribbon: its right side (columns x rows) is followed by its wrong side"""

    def at(i: int, j: int, k: int) -> int:
        return k * columns * rows + i * rows + j

    fs: Faces = []
    m = columns - 1
    for j in range(rows - 1):
        fs.append((at(0, j, 1), at(0, j + 1, 1), at(0, j + 1, 0), at(0, j, 0)))
        fs.append((at(m, j, 0), at(m, j + 1, 0), at(m, j + 1, 1), at(m, j, 1)))
    return fs

@final
class Parts:
    """collects small closed pieces into one mesh"""

    def __init__(self) -> None:
        self.verts: list[F64] = []
        self.faces: Faces = []
        self.uvs: list[F64] = []
        self.mats: list[int] = []
        self.weights: Weights = []
        self.taper: list[F64] = []
        self.shade: list[F64] = []
        self.n: int = 0

    def add(
        self,
        vs: F64,
        fs: Faces,
        w: str | Blend | Weights,
        uv: F64 | None = None,
        mat: int | list[int] = 0,
        line: float = 1.0,
        dk: float | F64 = 0.0,
    ) -> None:
        """w: the bone, the blend or the weights per point that carry the piece; mat: one for all or one per face"""
        n = len(vs)
        self.shade.append(np.broadcast_to(np.asarray(dk, float), (n,)))
        self.verts.append(vs)
        self.faces += [tuple(int(i) + self.n for i in f) for f in fs]
        self.uvs.append(np.zeros((n, 2)) if uv is None else uv)
        self.mats += [mat] * len(fs) if isinstance(mat, int) else mat
        self.taper.append(np.full(n, line))
        for b in [(w, 1.0)] if isinstance(w, str) else w:
            if len(b) == 2:
                self.weights.append((b[0], np.arange(n) + self.n, np.full(n, b[1])))
            else:
                self.weights.append((b[0], b[1] + self.n, b[2]))
        self.n += n

    def out(
        self,
        ctx: Ctx,
        name: str,
        mats: bpy.types.Material | list[bpy.types.Material],
        outline: float = 0.0018,
        line: str = "line",
        sharp: int | None = None,
    ) -> None:
        o = ctx.mesh(
            name=name,
            v=np.concatenate(self.verts),
            fs=self.faces,
            mats=mats,
            weights=merged(self.weights),
            uv=np.concatenate(self.uvs),
            mat_idx=self.mats,
            outline=outline,
            normals="keep",
            thick_w=np.concatenate(self.taper) if min(t.min() for t in self.taper) < 1 else None,
            line=line,
            sharp=sharp,
        )
        dark(o, np.concatenate(self.shade))

@final
@dataclass(frozen=True, slots=True)
class Wares:
    """The small parts of the skirt, by what they are made of: metal, silk of the tassels, black ribbon, orange cloth
    under the hip bows, orange ends."""

    gold: Parts = field(default_factory=Parts)
    silk: Parts = field(default_factory=Parts)
    bows: Parts = field(default_factory=Parts)
    cloth: Parts = field(default_factory=Parts)
    ends: Parts = field(default_factory=Parts)

def rigid(phi: float, z: float, n: int = 6) -> Blend:
    """one weight blend for a stiff thing sitting on the skirt at (phi,z)"""
    ws: F32 = rib_weights([phi], [z])[0]
    o = np.argsort(-ws)[:n]
    o = o[ws[o] > 0.01]
    w = ws[o] / ws[o].sum()
    return [(_bone(int(b)), float(x)) for b, x in zip(o, w)]

def unit(v: Row) -> F64:
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

def ball(c: F64, r: tuple[float, float, float], ax: F64, nu: int = 12, nv: int = 8) -> tuple[F64, Faces]:
    """ellipsoid; ax = 3x3 rows (directions of r)"""
    vs: list[F64] = [c + ax[2] * r[2]]
    fs: Faces = []
    for j in range(1, nv):
        t = math.pi * j / nv
        for i in range(nu):
            a = 2 * math.pi * i / nu
            vs.append(
                c
                + ax[0] * r[0] * math.sin(t) * math.cos(a)
                + ax[1] * r[1] * math.sin(t) * math.sin(a)
                + ax[2] * r[2] * math.cos(t)
            )
    vs.append(c - ax[2] * r[2])

    def q(j: int, i: int) -> int:
        return 1 + (j - 1) * nu + i % nu

    e = len(vs) - 1
    for i in range(nu):
        fs.append((0, q(1, i), q(1, i + 1)))
        fs.append((e, q(nv - 1, i + 1), q(nv - 1, i)))
        for j in range(1, nv - 1):
            fs.append((q(j, i), q(j + 1, i), q(j + 1, i + 1), q(j, i + 1)))
    return np.array(vs), fs if np.linalg.det(ax) > 0 else _turned(fs)

def tube(
    ps: F64, r: float, n: int = 8, up: tuple[float, float, float] = (0, -1, 0), flat: float = 1.0, phase: float = 0.0
) -> tuple[F64, Faces]:
    """round (or flattened) rope along ps, closed ends, outward winding"""
    m = len(ps)
    t = unit(np.gradient(ps, axis=0))
    side: list[F64] = [unit(np.asarray(up, float) - t[0] * t[0].dot(up))]
    for i in range(1, m):
        q = side[-1] - t[i] * side[-1].dot(t[i])
        side.append(unit(q))
    ns = np.array(side)
    s_all = np.cross(t, ns)
    a = 2 * np.pi * (np.arange(n) + phase) / n
    v = (
        ps[:, None]
        + s_all[:, None] * (np.cos(a)[None, :, None] * r)
        + ns[:, None] * (np.sin(a)[None, :, None] * r * flat)
    ).reshape(-1, 3)
    return v, [*_rings(m, n), *_lids(m, n)]

def links(
    ps: F64, pitch: float, wd: float, r: float, up: F64, seg: int = 10, sec: int = 5
) -> list[tuple[F64, Faces, float]]:
    """gold chain: flat oval links along the path, every second one turned by 90 degrees. ->
    list of (vertices, faces, t)"""
    ls = lengths(ps)
    n = max(2, round(ls[-1] / pitch))
    c = (np.arange(n) + 0.5) / n * ls[-1]

    def at(q: float) -> F64:
        return np.stack([np.interp(q, ls, ps[:, k]) for k in range(3)], -1)

    out: list[tuple[F64, Faces, float]] = []
    a = 2 * np.pi * np.arange(seg) / seg
    b = 2 * np.pi * np.arange(sec) / sec
    for i, q in enumerate(c):
        t = unit(at(q + pitch * 0.4) - at(q - pitch * 0.4))
        u = unit(up[min(len(up) - 1, int(q / ls[-1] * len(up)))])
        u = unit(u - t * u.dot(t))
        s_ = np.cross(t, u)
        wide = s_ if i % 2 == 0 else u * 0.9 + s_ * 0.42
        wide = unit(wide - t * wide.dot(t))
        bs = np.cross(t, wide)
        hl = pitch * 0.80
        x = np.cos(a)
        y = np.sin(a)
        ce = at(q) + t * (x * hl * (1 - 0.10 * y * y))[:, None] + wide * (y * wd / 2)[:, None]
        rd = unit(t * (x / hl)[:, None] + wide * (y / (wd / 2))[:, None])
        v = (
            ce[:, None] + rd[:, None] * (np.cos(b) * r)[None, :, None] + bs[None, None] * (np.sin(b) * r)[None, :, None]
        ).reshape(-1, 3)
        out.append((v, _ring_faces(seg, sec), float(q / ls[-1])))
    return out

def _ring_faces(seg: int, sec: int) -> Faces:
    """a closed ring of `seg` sections with `sec` points"""
    return [
        (j * sec + k, ((j + 1) % seg) * sec + k, ((j + 1) % seg) * sec + (k + 1) % sec, j * sec + (k + 1) % sec)
        for j in range(seg)
        for k in range(sec)
    ]

def link_dk(seg: int = 10, sec: int = 5) -> F64:
    # a link is dark where the next one passes through it
    return np.repeat(0.62 * ss(0.45, 0.95, np.abs(np.cos(2 * np.pi * np.arange(seg) / seg))), sec)

# height over the path for y and t; where a column ends
type Ripple = Callable[[F64, F64], F64]
type Cut = Callable[[float], float]

def strip(cs: F64, n: F64, w: F64, y: F64, end: Cut | None, ripple: Ripple | None, rows: int) -> tuple[F64, F64, F64]:
    """ribbon along path cs (n,3) with normals n, half widths w; y = columns across (-1..1); end(y) = where a column
    stops (0..1);
    ripple(y,t) = height above the path. -> grids of points and normals (columns x rows), t grid"""
    ls = lengths(cs)
    ls /= ls[-1]
    ts = unit(np.gradient(cs, axis=0))
    ns = unit(n - ts * np.sum(n * ts, 1, keepdims=True))
    s_all = np.cross(ns, ts)
    e = np.ones(len(y)) if end is None else np.array([end(q) for q in y])
    t = np.linspace(0, 1, rows)[None] * e[:, None]

    def f(arr: F64) -> F64:
        return np.stack([np.interp(t, ls, arr[:, k]) for k in range(3)], -1)

    ws = np.interp(t, ls, w)
    h = np.zeros(t.shape) if ripple is None else np.broadcast_to(ripple(y[:, None], t), t.shape)
    p = f(cs) + f(s_all) * (ws * y[:, None])[..., None] + f(ns) * h[..., None]
    return p, grid_normals(p), t

def xphi(x: float | F64, z: float | F64, d: float = 0.02, back: bool = False) -> F64:
    """angle (deg) at which the skirt surface d has the given x at height z"""
    a, _, _ = prof(z)
    p: F64 = np.degrees(np.arcsin(np.clip(np.asarray(x, float) / (a + d * mth(z)), -0.999, 0.999)))
    return 180 - p if back else p

# ================================================================ build
IV: Final[tuple[float, float, float]] = (0.644, 0.533, 0.521)
BK: Final[tuple[float, float, float]] = (0.40, 0.34, 0.35)
OR: Final[tuple[float, float, float]] = (0.46, 0.33, 0.36)  # lit -> shade factors of ivory, black and orange cloth

@dataclass(frozen=True, slots=True)
class Stuffs:
    """Materials of the small parts."""

    black: bpy.types.Material
    pipe: bpy.types.Material
    gold: bpy.types.Material
    orange: bpy.types.Material
    silk: bpy.types.Material

def materials() -> Stuffs:
    from char.lib import toon

    return Stuffs(
        black=bow.black("sk_satin", 0.45),
        pipe=toon.gold("sk_piping", wrap=(0.0017, 0.15)),
        gold=toon.gold("sk_gold"),
        orange=toon.toon("sk_cloth_or", "orange"),
        silk=toon.toon("sk_silk", "#ECC5A2", image=tex("tassel", skirt_paint.tex_tassel), mult=(0.60, 0.44, 0.36)),
    )

@final
class Rope:
    """polyline with arc length: at(x) the point, dir(x) the direction there"""

    def __init__(self, ps: F64) -> None:
        self.line: F64 = ps
        self.way: F64 = lengths(ps)
        self.len: float = float(self.way[-1])

    def at(self, x: float | F64) -> F64:
        return np.stack([np.interp(np.asarray(x, float), self.way, self.line[:, k]) for k in range(3)], -1)

    def dir(self, x: float | F64) -> F64:
        return unit(
            self.at(np.minimum(np.asarray(x) + 0.004, self.len)) - self.at(np.maximum(np.asarray(x) - 0.004, 0))
        )

# half profile of the cap of a tassel: radius, height
CAP: Final[tuple[tuple[float, float], ...]] = (
    (0.02, -1.30),
    (0.26, -1.28),
    (0.40, -1.14),
    (0.30, -0.98),
    (0.46, -0.84),
    (0.52, -0.74),
    (0.70, -0.62),
    (0.94, -0.28),
    (1.04, 0.10),
    (0.98, 0.40),
    (0.90, 0.50),
    (1.05, 0.58),
    (1.10, 0.68),
    (1.04, 0.78),
    (0.94, 0.82),
    (1.03, 0.90),
    (1.03, 1.0),
    (0.88, 1.04),
    (0.02, 0.90),
)

def cap_mesh(c: F64, rr: float, ax: F64, nu: int = 48) -> tuple[F64, Faces, F64]:
    """turned gold cap of a tassel: neck, twelve gadroons, two rings. ax rows: side, front, down"""
    a = np.arange(nu) * 2 * np.pi / nu
    fl = np.abs(np.sin(6 * a)) ** 0.7
    rings: list[F64] = []
    ks: list[F64] = []
    for j, (r, z) in enumerate(CAP):
        g = 1.0 - 0.13 * (1 - fl) * (5 < j < 10)
        rings.append(c + rr * (np.outer(r * g * np.cos(a), ax[0]) + np.outer(r * g * np.sin(a), ax[1]) + z * ax[2]))
        ks.append(0.85 * (1 - fl) * (5 < j < 10) + (0.75 if j in (3, 10, 14) else 0.0))
    fs = [*_rings(len(CAP), nu), *_lids(len(CAP), nu)]
    vs = np.concatenate(rings)
    f = fs[7 * nu]
    outwards = _normal(vs, f) @ (vs[f[0]] - c) > 0
    return vs, fs if outwards else _turned(fs), np.concatenate(ks)

def tassel(
    ctx: Ctx,
    wares: Wares,
    chain: str,
    ps: F64,
    beads: Sequence[tuple[float, float, float]],
    s0: float,
    rs: float,
    seed: int,
    out: F64,
    cap: float,
) -> None:
    """gold beads on a cord, cap and silk skirt along the chain nodes ps. beads = [(distance, radius, stretch)], s0 =
    where the silk starts"""

    r = np.random.default_rng(seed)
    ks = Rope(ps)

    def w(x: F64) -> Weights:
        return ctx.chain_w(chain, np.clip(x / ks.len, 0, 1))

    def axes(d: float) -> F64:
        """side, front, down at a place of the cord"""
        ts = ks.dir(d)
        u = unit(out - ts * np.dot(ts, out))
        return np.array([np.cross(u, ts), u, ts])

    x = np.linspace(0, s0 - 0.002, 8)
    v, f = tube(ks.at(x), 0.0009, 6)
    wares.gold.add(v, f, w(np.repeat(x, 6)))
    d = s0 - cap * 0.62
    ax = axes(d)
    v, f, dk = cap_mesh(ks.at(d), cap, ax)
    wares.gold.add(v, f, w(np.clip(d + (v - ks.at(d)) @ ax[2], 0, ks.len)), dk=dk)
    for d, rr, st in beads:
        ax = axes(d)
        v, f = ball(ks.at(d), (rr, rr, rr * st), ax, 12, 8)
        wares.gold.add(v, f, w(d + (v - ks.at(d)) @ ax[2]))
    m = 48
    n = 9
    t = np.linspace(0, 1, n)
    wide = np.interp(t, [0, 0.10, 0.30, 0.62, 0.86, 1], [0.36, 0.50, 0.62, 0.80, 0.94, 1.0]) * rs
    ls = ks.len - s0
    ph = np.arange(m) * 2 * np.pi / m
    flute = 1 + 0.070 * np.sin(ph * 12) + 0.045 * np.sin(ph * 5 + 1.0)
    ends = 1 + 0.022 * np.sin(ph * 3 + r.random() * 6) - 0.030 * np.abs(np.sin(ph * 6))
    vs: list[F64] = []
    xs: list[F64] = []
    uv: list[F64] = []
    fronts: list[F64] = []
    sides: list[F64] = []
    for j in range(n):
        x: F64 = s0 - 0.001 + ls * t[j] * np.where(t[j] > 0.5, 1 + (ends - 1) * (t[j] - 0.5) * 2, 1.0)
        ts = ks.dir(np.full(m, s0 + ls * t[j]))
        u = unit(out - ts * (ts @ out)[:, None])
        sd = np.cross(u, ts)
        rr = wide[j] * lerp(1.0, flute, min(1, 0.25 + t[j]))
        fronts.append(u[0])
        sides.append(sd[0])
        vs.append(
            ks.at(np.minimum(x, ks.len + 0 * x))
            + ts * np.maximum(x - ks.len, 0)[:, None]
            + sd * (np.cos(ph) * rr)[:, None]
            + u * (np.sin(ph) * rr)[:, None]
        )
        xs.append(np.minimum(x, ks.len))
        uv.append(np.stack([ph / 2 / np.pi, np.full(m, 1 - t[j])], 1))
    us = np.stack(fronts)
    ds = np.stack(sides)
    g3 = np.stack(vs)
    x3 = np.stack(xs)
    cen = np.stack([ks.at(s0 - 0.001 + ls * q) for q in t])
    g4 = cen[:, None] + (g3 - cen[:, None]) * 1.06
    r2 = np.random.default_rng(seed + 90)  # the threads: every column of the core carries one, each with its own end
    vt: list[F64] = []
    ft: Faces = []
    xt: list[F64] = []
    ut: list[F64] = []
    o_ = 0
    for k in range(m):
        e = 1 + r2.uniform(-0.05, 0.05)
        pk: F64 = g4[:, k].copy()
        pk[1:] = pk[:1] + (pk[1:] - pk[:1]) * np.linspace(1, e, n - 1)[:, None]
        v, f, _uv = flower.wire(
            ps=pk,
            r=np.interp(t, [0, 0.06, 0.9, 1], [0.7, 1, 1.05, 0.55]) * rs * 0.052 * r2.uniform(0.85, 1.3),
            nm=pk[n // 2] - cen[n // 2],
            q=5,
        )
        vt.append(v)
        ft += shifted(f, o_)
        xt.append(np.repeat(x3[:, k], 5))
        ut.append(np.full((len(v), 2), ((k * 0.618) % 1, 0.5)))
        o_ += len(v)
    for k in range(38):  # the inner ones, only their ends show
        a = k * 2.39996
        rr = 0.93 * math.sqrt((k + 0.5) / 38)
        e = 1 + r2.uniform(-0.075, 0.035)
        js = np.arange(4, n)
        pk = cen[js] + (ds[js] * math.cos(a) + us[js] * math.sin(a)) * (wide[js] * rr)[:, None]
        pk = np.concatenate([pk[:1], pk[:1] + (pk[1:] - pk[:1]) * np.linspace(1, e, len(js) - 1)[:, None]])
        v, f, _uv = flower.wire(
            ps=pk,
            r=np.interp(np.linspace(0, 1, len(js)), [0, 0.9, 1], [1, 1.05, 0.6]) * rs * 0.056 * r2.uniform(0.85, 1.3),
            nm=(math.cos(a + 1.0), math.sin(a + 1.0), 0.1),
            q=5,
        )
        vt.append(v)
        ft += shifted(f, o_)
        xt.append(np.repeat(x3[js].mean(1), 5))
        ut.append(np.full((len(v), 2), ((k * 0.618 + 0.3) % 1, 0.5)))
        o_ += len(v)
    wares.silk.add(np.concatenate(vt), ft, w(np.concatenate(xt)), uv=np.concatenate(ut), mat=2)
    vs[-1] = cen[-3] + (vs[-1] - cen[-1]) * 0.62
    vs[-2] = cen[-3] + (vs[-2] - cen[-2]) * 0.90
    xs[-1] = np.minimum(xs[-1], xs[-3])
    xs[-2] = np.minimum(xs[-2], xs[-3])  # the core is hollow underneath
    v = np.concatenate([*vs, vs[-1], cen[-4:-3]])
    fs: Faces = [
        (j * m + k, (j + 1) * m + k, (j + 1) * m + (k + 1) % m, j * m + (k + 1) % m)
        for j in range(n - 1)
        for k in range(m)
    ]
    fs += [(n * m + (k + 1) % m, n * m + k, n * m + m) for k in range(m)]
    if _normal(v, fs[0]) @ (v[fs[0][0]] - ks.at(s0)) <= 0:
        fs = _turned(fs)
    wares.silk.add(
        vs=v,
        fs=fs,
        w=w(np.concatenate([*xs, xs[-1], [ks.len]])),
        uv=np.concatenate([*uv, np.zeros((m + 1, 2))]),
        mat=[0] * ((n - 1) * m) + [1] * m,
    )

def ribbon(
    q: Parts,
    cs: F64,
    ns: F64,
    w: F64,
    wfn: Hold,
    end: Cut,
    ripple: Ripple,
    rows: int = 14,
    sewn: str | None = None,
) -> None:
    """closed thin ribbon; wfn(t) -> weights. sewn: 'tail' or 'plain' = cut from the cloth of the hair bow (bow.py),
    gathered into the same five folds"""
    y = bow.X if sewn else np.linspace(-1, 1, 7)

    def gathered(y_: F64, t: F64) -> F64:
        return ripple(y_, t) + 0.11 * float(np.max(w)) * (bow.pleat(y_) - 0.45) * np.exp(-t / 0.42)

    p, nn, t = strip(cs, ns, w, y, end, gathered if sewn else ripple, rows)
    v, fs, _mat, c, r = close_grid(p, nn, 0.0014, hem=rows, left=0, right=0)
    tt = t[c, r]
    q.add(
        vs=v,
        fs=[*fs, *_walls(len(y), rows)],
        w=wfn(tt),
        uv=bow.place(y[c], tt, sewn) if sewn else np.stack([y[c] * 0.5 + 0.5, 1 - tt], 1),
        dk=0.65 * (1 - ss(0, 0.20, tt)) if sewn else 0.0,
    )

def loop(
    q: Parts,
    arr: F64,
    ax: F64,
    n: Row,
    w0: float,
    w1: float,
    wfn: Hold,
    h0: float,
    h1: float,
    crease: float = 0.0045,
    conc: float = 0.006,
    seed: int = 0,
    rows: int = 22,
) -> None:
    """bow loop: a ribbon that leaves the knot at arr along ax (as long as that is), turns round at the tip and comes
    back behind. n = outward normal. Cut from the cloth of the hair bow (bow.py)"""
    ln = float(np.linalg.norm(ax))
    ax = unit(ax)
    n = np.asarray(n, float)
    n = unit(n - ax * np.dot(n, ax))
    s0 = np.cross(n, ax)
    a = np.linspace(0, 1, rows) * 2 * np.pi * 0.985
    f = (1 - np.cos(a)) / 2
    x = ln * f**0.80
    h = h0 + (h1 - h0) * 0.55 + np.sin(a) * (h1 - h0) * 0.62 * (0.30 + 0.70 * f)
    cs = arr + ax * x[:, None] + n * h[:, None]
    ns = np.cross(unit(np.gradient(cs, axis=0)), s0)
    w = lerp(w0, w1, ss(-0.05, 0.95, x / ln))
    y = bow.X
    p = np.random.default_rng(seed).uniform(-0.6, 0.6)

    def way(t: F64) -> F64:
        """distance from the knot"""
        return np.interp(t, np.linspace(0, 1, rows), x)

    def rip(y_: F64, t: F64) -> F64:
        return (
            crease * 1.7 * np.exp(-((way(t) / ln / 0.50) ** 2)) * (bow.pleat(y_) - 0.45)
            + 0.0022 * np.sin(y_ * 3.4 + p * 2) * way(t) / ln
        )

    ps, _nn, t = strip(cs, ns, w, y, None, rip, rows)
    ps = ps + ax * (conc * (y[:, None] ** 2) * (way(t) / ln) ** 3)[..., None]
    v, fs, _mat, c, r = close_grid(ps, grid_normals(ps), 0.0014, hem=rows, left=0, right=0)
    tt = t[c, r]
    q.add(
        vs=v,
        fs=[*fs, *_walls(len(y), rows)],
        w=wfn(way(tt) / ln),
        uv=bow.place(y[c], tt, "loop"),
        dk=0.75 * (1 - ss(0, 0.32, way(tt) / ln)),
    )

# ---------------------------------------------------------------- pieces
def bands(ctx: Ctx, pipe: bpy.types.Material, left: Cloth, right: Cloth) -> None:
    """black diagonal bands sewn on the overskirt: they follow the cloth and vanish in the big fold at the hip"""
    from char.lib import toon

    zs = np.array([1.125, 1.10, 1.05, 0.99, 0.93, 0.88, 0.845, 0.815, 0.792])
    angles = np.array([39.0, 41.5, 51, 62, 71, 81, 91, 101, 110.0])
    ws = np.array([0.0230, 0.0205, 0.0162, 0.0128, 0.0120, 0.0117, 0.0114, 0.0110, 0.0106])
    n = 46
    z = np.linspace(1.125, 0.792, n)
    g: F64 = np.exp(-0.5 * (np.arange(-5, 6) / 2.4) ** 2)
    g /= g.sum()
    # up to the waist it runs on the band of the corset
    x = top_shape.waist_xyz(top_shape.band_angle(z), z, 0.0040)[:, 0]
    pt: F64 = np.degrees(np.arcsin(np.clip(x / (prof(z)[0] + 0.040 * mth(z) + 0.0026), 0, 0.999)))
    ph = lerp(np.interp(z, zs[::-1], angles[::-1]), pt, ss(0.975, 1.02, z))
    ph = np.convolve(np.pad(ph, 5, "reflect", reflect_type="odd"), g, "valid")
    w = np.interp(z, zs[::-1], ws[::-1])
    # columns across; beyond 1: this far inside the edge, in metres
    inside = {2: np.interp(z, [0.90, 1.04], [0.0014, 0.0033]), 3: np.interp(z, [0.90, 1.04], [0.0032, 0.0051])}
    known: skirt_paint.BandInfo | None = None
    for sd, nm, c in ((1, "L", left), (-1, "R", right)):
        e = next(f.edge for f in c.keys.folds if 100 < abs(f.pe) < 130)
        q0, q1 = (0, e) if sd > 0 else (e, c.nk - 1)
        cs, nn = body(rad(ph) * sd, z, 0.040)
        s_all = np.cross(nn, unit(np.gradient(cs, axis=0)))
        r = np.linalg.norm(body(rad(ph + 1) * sd, z, 0.040)[0] - cs, axis=1) * 57.3
        ep = np.stack([-nn[:, 1], nn[:, 0], 0 * z], 1) * 1.0
        us: list[F64] = []
        qz: list[tuple[F64, F64]] = []
        for yy in (-1, -2, -3, -0.3, 0.3, 3, 2, 1.0):
            yv = np.full(n, float(yy)) if abs(yy) <= 1 else np.sign(yy) * (1 - inside[abs(int(yy))] / w)
            d = s_all * (yv * w)[:, None]
            zz = z + d[:, 2]
            q = c.inv(ph * sd + np.degrees(np.sum(d * ep, 1) / (r)), zz, q0, q1)
            q = np.r_[q, lerp(float(q[-1]), e, np.linspace(0.12, 1, 8)), e + sd * np.linspace(0.25, 3.7, 12)]
            qz.append((q, np.r_[zz, zz[-1] - np.linspace(0.001, 0.014, 20)]))
            us.append(np.r_[yv, np.full(20, yv[-1])] * 0.5 + 0.5)
        mq, mz = (qz[3][0] + qz[4][0]) / 2, (qz[3][1] + qz[4][1]) / 2
        # behind the fold it ends in a pointed tongue, not in a cut
        tp: F64 = np.r_[np.ones(n + 9), 1 - np.linspace(0, 1, 11) ** 1.35 * 0.97]
        columns: list[F64] = []
        phi: list[F64] = []
        zv: list[F64] = []
        for q, zz in qz:
            q, zz = lerp(mq, q, tp), lerp(mz, zz, tp)
            ps, ns, p = c.surf(np.clip(q, 0, c.nk - 1), zz)
            columns.append(ps + ns * 0.0026)
            phi.append(p)
            zv.append(zz)
        vs = np.stack(columns)
        m, nr = len(vs), len(vs[0])
        th = np.concatenate([vs, vs - grid_normals(vs) * 0.0024]).reshape(-1, 3)
        fc: Faces = [
            (i * nr + j, i * nr + j + 1, (i + 1) * nr + j + 1, (i + 1) * nr + j)
            for i in range(m - 1)
            for j in range(nr - 1)
        ]
        fc += _walls(m, nr)
        if _normal(th, fc[3]) @ nn[0] <= 0:
            fc = _turned(fc)
        lv = lengths(vs[3]) / 0.45
        k3 = np.linspace(0, nr - 1, 16).astype(int)
        known = known or skirt_paint.BandInfo(
            t=(lv * 0.45)[k3].tolist(),
            u=(((us[1] + us[2]) / 2)[k3].tolist(), ((us[5] + us[6]) / 2)[k3].tolist()),
        )
        ib = _band_picture(known)
        black = toon.toon("sk_black_band", "#2A2426", image=ib, mult=BK, rim=0.45, tones=toon.Tones(contact=0.4))
        _ = ctx.mesh(
            name="sk_band" + nm,
            v=th,
            fs=fc,
            mats=[rl(black, ib), pipe],
            weights=rib_list(rib_weights(np.tile(np.concatenate(phi), 2), np.tile(np.concatenate(zv), 2))),
            uv=np.stack([np.tile(np.concatenate(us), 2), np.tile(lv, 2 * len(us))], 1),
            outline=0,
            normals="keep",
            mat_idx=[0] * len(fc),
        )

def _band_picture(info: skirt_paint.BandInfo) -> str:
    return tex("band", lambda p: skirt_paint.tex_band(info, p), told(info))

ORN: Final[tuple[float, float]] = (44.0, 0.815)  # hip ornaments: angle, height

class _Tail(NamedTuple):
    """A tail of a hip bow at four places of its length: outwards, down, height, half width; and its slanting cut."""

    name: str
    a: Sequence[float]
    b: Sequence[float]
    h: Sequence[float]
    w: Sequence[float]
    cut: tuple[float, float]

def ornament(ctx: Ctx, sd: int, wares: Wares) -> F64:
    """sun flower on a black bow with orange cloth and gold tassel, carried by the skirt; loose ends have their own
    chains. -> the way of the thin chain that lies on the overskirt"""

    n = "L" if sd > 0 else "R"
    p0, z0 = rad(ORN[0]), ORN[1]
    cb = 0.915
    rw = rigid(p0 * sd, z0)
    par = rib_bone(p0 * sd, z0)

    def at(a: float | F64, b: float | F64, h: float | F64) -> tuple[F64, F64]:
        """a outwards along the hip, b down the cloth, h above it"""
        a, b, h = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float), np.asarray(h, float))
        z: F64 = z0 - b * cb
        p1, _ = body(p0 + 0.02, z)
        p0s, _ = body(p0, z)
        rs = np.linalg.norm(p1 - p0s, axis=-1) / 0.02
        ph = (p0 + a / rs) * sd
        d = np.interp(z, [0.60, 0.68, 0.80], [0.049, 0.0475, 0.0395])
        ps, nn = body(ph, z, d, h + 0.0015)
        return ps, unit(nn + np.array([0, 0, 0.40]))

    def cw(name: str) -> Hold:
        return lambda t: ctx.chain_w(name, t)

    # orange cloth behind, small cascade at its hem
    b = np.linspace(0.012, 0.150, 6)
    cs, _ = at(np.interp(b, [0.012, 0.150], [0.002, -0.006]), b, 0.0040)
    _ = ctx.chain(f"hip{n}_cloth", par, cs, stiff=0.34, damp=0.09, wind=0.40, grav=0.6, radius=0.004)

    def rip(y: F64, t: F64) -> F64:
        return 0.0050 * np.sin(y * 3.6 + 0.5) * np.clip(t * 1.4, 0, 1)

    b2 = np.linspace(0.012, 0.172, 14)
    c2, n2 = at(np.interp(b2, [0.012, 0.172], [0.002, -0.007]), b2, 0.0036)
    ribbon_uv(
        q=wares.cloth,
        cs=c2,
        ns=n2,
        w=np.interp(b2, [0.012, 0.05, 0.172], [0.010, 0.022, 0.036]),
        y=np.linspace(-1, 1, 13) * sd,
        wfn=cw(f"hip{n}_cloth"),
        end=lambda y: 1.0 - 0.16 * (0.5 + 0.5 * y * sd),
        ripple=rip,
        rows=16,
    )
    # long outer tail, short inner tail
    for q in (
        _Tail(
            name="tail",
            a=(0.004, 0.022, 0.044, 0.062),
            b=(0.028, 0.074, 0.120, 0.158),
            h=(0.010, 0.0130, 0.0105, 0.0090),
            w=(0.009, 0.021, 0.0315, 0.0365),
            cut=(0.87, 0.13),
        ),
        _Tail(
            name="tail2",
            a=(-0.004, -0.014, -0.026, -0.034),
            b=(0.028, 0.058, 0.086, 0.112),
            h=(0.009, 0.0105, 0.0090, 0.0080),
            w=(0.008, 0.0150, 0.0205, 0.0200),
            cut=(0.82, 0.18),
        ),
    ):
        t = np.linspace(0, 1, 12)

        def f(v: Sequence[float], t: F64 = t) -> F64:
            return np.interp(t, [0, 0.34, 0.68, 1], v)

        def slanted(y: float, cut: tuple[float, float] = q.cut) -> float:
            return cut[0] + cut[1] * -(y * sd)

        cs, ns = at(f(q.a), f(q.b), f(q.h))
        ks = np.linspace(0, 1, 5)
        c5 = np.stack([np.interp(ks, t, cs[:, k]) for k in range(3)], 1)
        name = f"hip{n}_{q.name}"
        _ = ctx.chain(name, par, c5, stiff=0.36, damp=0.09, wind=0.42, grav=0.6, radius=0.005)
        ribbon(
            q=wares.bows,
            cs=cs,
            ns=ns,
            w=f(q.w),
            wfn=cw(name),
            end=slanted,
            ripple=lambda y, t: 0.0042 * np.sin(y * 4.4 * sd + 0.8) * np.clip(t * 1.5, 0, 1) * (1 - 0.3 * t),
            sewn="tail",
        )

    # loops and flower: stiff
    def stiff(t: F64) -> Weights:
        return [(b_, np.arange(t.size), np.full(t.size, w_)) for b_, w_ in rw]

    for a0, b0, a1, b1, w1, seed in (
        (0.006, 0.022, 0.058, 0.046, 0.0265, 1),
        (-0.006, 0.024, -0.046, 0.062, 0.0250, 2),
    ):
        root, nn = at(a0, b0, 0.0105)
        tip, _ = at(a1, b1, 0.0085)
        loop(
            q=wares.bows,
            arr=root,
            ax=tip - root,
            n=nn,
            w0=0.0085,
            w1=w1,
            wfn=stiff,
            h0=0.0015,
            h1=0.0165,
            seed=seed + (4 if sd < 0 else 0),
        )
    c, nn = at(0, 0, 0.0175)
    flower.sunflower(
        ctx=ctx,
        name="sk_flower" + n,
        center=c,
        normal=unit(nn + np.array([0, -0.10, 0.05])),
        radius=0.0405,
        weights=rw,
        seg=9,
        seed=3 if sd > 0 else 8,
        spin=0.1 * sd,
    )
    six = np.linspace(0, 1, 6)
    cs, ns = at(
        a=np.interp(six, [0, 1], [0.003, -0.014]),
        b=np.interp(six, [0, 1], [0.036, 0.160]),
        h=np.interp(six, [0, 0.3, 1], [0.026, 0.024, 0.0225]),
    )
    name = f"hip{n}_tassel"
    _ = ctx.chain(name, par, cs, stiff=0.09, damp=0.05, wind=0.30, grav=1.0, radius=0.010)
    tassel(ctx, wares, name, cs, [(0.024, 0.0056, 1.0)], 0.051, 0.0150, seed=3 + sd, out=ns[2], cap=0.0062)
    # thin chain from the band to the flower
    zc = np.linspace(1.020, 0.846, 44)
    pc = np.interp(zc, [0.846, 0.92, 1.02], [45.2, 47.2, 52.2])
    p, nn = body(rad(pc) * sd, zc, 0.0385, np.interp(zc, [0.99, 1.005, 1.02], [0.0042, 0.0022, -0.0035]))
    for vs, fs, t in links(p, pitch=0.0088, wd=0.0056, r=0.00105, up=nn):
        z_ = float(np.interp(t, np.linspace(0, 1, 44), zc))
        angle = rad(float(np.interp(z_, [0.846, 0.92, 1.02], [45.2, 47.2, 52.2])))
        wares.gold.add(vs, fs, rigid(angle * sd, z_, 4), line=0.6, dk=link_dk())
    return p

def ribbon_uv(q: Parts, cs: F64, ns: F64, w: F64, y: F64, wfn: Hold, end: Cut, ripple: Ripple, rows: int) -> None:
    """textured little cloth: uv across / up from its own hem in metres (see tex_orncloth)"""
    p, _nn, t = strip(cs, ns, w, y, end, ripple, rows)
    if y[0] > y[-1]:
        p, t, y = p[::-1], t[::-1], y[::-1]
    v, f, _m, c, r = close_grid(p, grid_normals(p), 0.0016, hem=rows, left=1, right=1)
    q.add(v, f, wfn(t[c, r]), uv=np.stack([(y[c] + 1) / 2, _drop(p)[c, r] / 0.18], 1))

def sash(ctx: Ctx, wares: Wares, im: str) -> None:
    from char.lib import toon

    c = sash_sheet()
    z0, z1 = SASH.top, SASH.foot

    def middle(z: float) -> float:
        """angle of the middle of the sash"""
        at = np.array([z])
        return float(lerp(xphi(spec(SASH.fold, at), at, 0.0245), xphi(spec(SASH.free, at), at, 0.0245), 0.5)[0])

    def e(z: float) -> float:
        return float(spec(SASH.e, np.array([z]))[0])

    ps = np.stack([body(rad(middle(z)), z, 0.0245, e(z))[0] for z in np.linspace(z0, z1, 10)])
    _ = ctx.chain("sash", "hips", ps, stiff=0.24, damp=0.08, wind=0.42, grav=1.0, radius=0.008)
    shell = c.mesh(hem=len(c.grid[0]))
    m = rl(toon.toon("sk_sash", "orange", image=im, mult=OR), im)
    _ = ctx.mesh(
        name="sk_sash",
        v=shell.v,
        fs=shell.f,
        mats=[m, m],
        weights=ctx.chain_w("sash", (z0 - shell.z) / (z0 - z1)),
        uv=np.stack([shell.uv[:, 0] / c.hem_arc[-1], shell.uv[:, 1] / 0.56], 1),
        outline=0.0026,
        normals="keep",
        mat_idx=shell.mat,
    )

    def pt(x: float, z: float, o: float) -> tuple[F64, F64]:
        return body(rad(float(xphi(x, z, 0.0245))), z, 0.0275, e(z) + o)

    def path(tab: Course, o: float, n: int) -> tuple[F64, F64]:
        q = np.array(tab, float)
        at = np.linspace(0, 1, len(q))
        rs = [pt(look(v, at, q[:, 0]), look(v, at, q[:, 1]), o) for v in np.linspace(0, 1, n)]
        return np.stack([a for a, _ in rs]), unit(np.stack([b for _, b in rs]) + np.array([0, 0, 0.2]))

    # short tail and black ribbon
    rt = [(0.0480, 1.138), (0.0600, 1.088), (0.0635, 1.040), (0.0745, 0.985), (0.0700, 0.938), (0.0775, 0.896)]

    # the black ribbon lies on the sash: it goes where the sash goes (over a thigh, into the wind) and plays only a
    # little by itself. As a free chain it falls through the sash when she kneels (S17)
    def lying(t: F64) -> Weights:
        on = 0.78 * ss(0.10, 0.48, t)
        z = np.interp(t, np.linspace(0, 1, len(rt)), [q[1] for q in rt])
        return [(b, i, w * (1 - on[i])) for b, i, w in ctx.chain_w("sash_ribbon", t)] + [
            (b, i, w * on[i]) for b, i, w in ctx.chain_w("sash", (z0 - z) / (z0 - z1))
        ]

    short = [(0.0425, 1.140), (0.0385, 1.090), (0.0350, 1.044)]
    _ = ctx.chain("sash_short", "hips", path(short, 0.0013, 5)[0], 0.34, 0.09, wind=0.40, grav=0.8, radius=0.005)
    cs, ns = path(short, 0.0013, 10)
    ribbon(
        q=wares.ends,
        cs=cs,
        ns=ns,
        w=np.interp(np.linspace(0, 1, 10), [0, 0.3, 1], [0.006, 0.0095, 0.0145]),
        wfn=lambda t: ctx.chain_w("sash_short", t),
        end=lambda y: 1 - 0.07 * (y + 1) / 2,
        ripple=lambda y, t: 0.0035 * np.sin(y * 4 + 0.4) * ss(0.15, 0.7, t),
        rows=9,
    )
    _ = ctx.chain("sash_ribbon", "hips", path(rt, 0.0021, 7)[0], 0.24, 0.08, wind=0.42, grav=1.0, radius=0.005)
    cs, ns = path(rt, 0.0021, 16)
    ribbon(
        q=wares.bows,
        cs=cs,
        ns=ns,
        w=np.interp(
            np.linspace(0, 1, 16), [0, 0.25, 0.45, 0.62, 0.80, 1], [0.0035, 0.0075, 0.0118, 0.0112, 0.0140, 0.0172]
        ),
        wfn=lying,
        end=lambda y: 1 - 0.115 * (1 - y) / 2,
        ripple=lambda y, t: (
            (
                0.0030 * (1 + np.sin(y * 4.7 + 0.6 + 2.4 * t))
                + 0.0044 * (1 + np.sin(9.5 * t - 0.6) * (1 + 0.12 * y))
                + 0.0060 * ss(0.80, 1.02, t)
            )
            * ss(0.14, 0.60, t)
        ),
        rows=24,
        sewn="plain",
    )
    # big tassel from the knot, small tassel in the fold
    cs, ns = path([(0.0480, 1.136), (0.0550, 1.075), (0.0620, 0.990)], 0.0155, 8)
    _ = ctx.chain("sash_tassel", "hips", cs, stiff=0.09, damp=0.05, wind=0.28, grav=1.0, radius=0.010)
    tassel(
        ctx=ctx,
        wares=wares,
        chain="sash_tassel",
        ps=cs,
        beads=[
            (0.010, 0.0040, 1.5),
            (0.0200, 0.0030, 1.2),
            (0.0275, 0.0030, 1.2),
            (0.0350, 0.0030, 1.2),
            (0.0425, 0.0030, 1.2),
            (0.0500, 0.0030, 1.2),
            (0.0575, 0.0030, 1.2),
            (0.0650, 0.0030, 1.2),
            (0.0720, 0.0034, 1.2),
        ],
        s0=Rope(cs).len - 0.058,
        rs=0.0165,
        seed=11,
        out=ns[3],
        cap=0.0066,
    )
    cs, ns = path([(0.0890, 0.790), (0.0920, 0.735), (0.0945, 0.674)], 0.0110, 7)
    _ = ctx.chain("sash_tassel2", "sash.06", cs, stiff=0.09, damp=0.05, wind=0.28, grav=1.0, radius=0.008)
    tassel(
        ctx=ctx,
        wares=wares,
        chain="sash_tassel2",
        ps=cs,
        beads=[
            (0.012, 0.0026, 1.3),
            (0.0185, 0.0026, 1.3),
            (0.0250, 0.0026, 1.3),
            (0.0315, 0.0026, 1.3),
            (0.0380, 0.0026, 1.3),
            (0.0450, 0.0030, 1.2),
        ],
        s0=Rope(cs).len - 0.050,
        rs=0.0125,
        seed=12,
        out=ns[3],
        cap=0.0052,
    )

def back(ctx: Ctx, wares: Wares, tail_im: str, otail_im: str) -> None:
    """long tails over the skirt back, bow with gold knot on the corset"""
    from char.lib import toon

    for sd, n in ((1, "L"), (-1, "R")):
        c = tail_sheet(sd)
        zn = np.linspace(TAIL.top, TAIL.foot, 10)
        middle = lerp(xphi(spec(TAIL.fold, zn), zn, 0.049, True), xphi(spec(TAIL.free, zn), zn, 0.049, True), 0.5) * sd
        ps = body(rad(middle), zn, 0.049, spec(TAIL.e, zn))[0]
        _ = ctx.chain("tail" + n, "hips", ps, stiff=0.12, damp=0.06, wind=0.62, grav=1.0, radius=0.008)
        black = toon.toon("sk_tail", "black", image=tail_im, mult=BK, rim=0.45)
        _hanging(ctx, "sk_tail" + n, "tail" + n, c, sd, (TAIL.top, TAIL.foot), rl(black, tail_im), 0.76, 0.0030)
        c = otail_sheet(sd)
        zn = np.linspace(*OTAIL, 8)
        ps = body(
            phi=rad(xphi(np.interp(zn, [0.69, 0.80, 1.16], [0.05, 0.043, 0.014]), zn, 0.047, True)) * sd,
            z=zn,
            d=0.047,
            e=0.004,
        )[0]
        _ = ctx.chain("otail" + n, "hips", ps, stiff=0.15, damp=0.065, wind=0.55, grav=1.0, radius=0.005)
        orange = toon.toon("sk_otail", "orange", image=otail_im, mult=OR)
        _hanging(ctx, "sk_otail" + n, "otail" + n, c, sd, OTAIL, rl(orange, otail_im), 0.50, 0.0024)
        # short ends of the bow
        for name, xs, zs, o, w, parts, sewn in (
            (
                "bow_end",
                (0.009, 0.026, 0.041),
                (1.170, 1.128, 1.090),
                0.0150,
                (0.006, 0.012, 0.0160),
                wares.bows,
                "tail",
            ),
            (
                "bow_oend",
                (0.011, 0.036, 0.059),
                (1.168, 1.122, 1.077),
                0.0105,
                (0.006, 0.011, 0.0140),
                wares.ends,
                None,
            ),
        ):
            chain = f"{name}{n}"
            _ = ctx.chain(chain, "hips", _bow_end(5, xs, zs, sd, o)[0], 0.32, 0.09, wind=0.45, grav=0.8, radius=0.005)
            cs, ns = _bow_end(10, xs, zs, sd, o)
            ribbon(
                q=parts,
                cs=cs,
                ns=ns,
                w=np.interp(np.linspace(0, 1, 10), [0, 0.5, 1], w),
                wfn=_held(ctx, chain),
                end=lambda y: 1 - 0.16 * (1 + y * sd) / 2,
                ripple=lambda y, t: 0.003 * np.sin(y * 4) * np.clip(t * 1.5, 0, 1),
                rows=9,
                sewn=sewn,
            )
        # loops
        root = np.array([sd * 0.009, 0.0555, 1.186])
        tip = np.array([sd * 0.069, 0.0455, 1.178])
        q = np.linspace(0, 1, 4)[:, None]
        nodes = root * (1 - q) + tip * q
        _ = ctx.chain("bow" + n, "spine", nodes, stiff=0.70, damp=0.12, wind=0.40, grav=0.4, radius=0.008)
        loop(
            q=wares.bows,
            arr=root,
            ax=tip - root,
            n=(0, 1, 0.12),
            w0=0.0150,
            w1=0.0275,
            wfn=_held(ctx, "bow" + n),
            h0=0.001,
            h1=0.022,
            seed=21 + sd,
            crease=0.0055,
            conc=0.007,
            rows=26,
        )
    # knot: gathered barrel between two gold cords
    ws = [("hips", 0.35), ("spine", 0.65)]
    a_ = np.linspace(0, 2 * np.pi, 25)[:-1]
    barrel: list[F64] = []
    for x in np.linspace(-1, 1, 13):
        r = (1 - np.abs(x) ** 5 * 0.55) * (1 - 0.13 * np.exp(-((x / 0.45) ** 2)))
        y = 0.0575 + r * (0.0128 + 0.0007 * np.sin(a_ * 7 + x * 2)) * np.cos(a_)
        z = 1.186 + r * (0.0205 + 0.0009 * np.sin(a_ * 7 + x * 2)) * np.sin(a_)
        barrel.append(np.stack([np.full(24, x * 0.0135), y, z], 1))
    vs = np.concatenate(barrel)
    fs = [*_rings(13, 24), *_lids(13, 24)]
    if _normal(vs, fs[0]) @ (vs[fs[0][0]] - np.array([0, 0.0575, 1.186])) <= 0:
        fs = _turned(fs)
    wares.bows.add(vs, fs, ws, uv=np.full((len(vs), 2), (0.21, 0.5)))
    for x in (-0.0104, 0.0104):
        ps = np.stack([np.full(24, x), 0.0575 + 0.0122 * np.cos(a_), 1.186 + 0.0192 * np.sin(a_)], 1)
        ps = np.concatenate([ps, ps[:1]])
        vs, fs = tube(ps, 0.0019, 6, up=(1, 0, 0))
        wares.gold.add(vs, fs, ws)

def _held(ctx: Ctx, chain: str) -> Hold:
    return lambda t: ctx.chain_w(chain, t)

def _hanging(
    ctx: Ctx,
    name: str,
    chain: str,
    c: Cloth,
    sd: int,
    reach: tuple[float, float],
    m: bpy.types.Material,
    height: float,
    outline: float,
) -> None:
    """one of the tails: it hangs on its chain from reach[0] to reach[1]; height of its picture in metres"""
    shell = c.mesh(hem=len(c.grid[0]))
    u = shell.uv[:, 0] / c.hem_arc[-1]
    _ = ctx.mesh(
        name=name,
        v=shell.v,
        fs=shell.f,
        mats=[m, m],
        weights=ctx.chain_w(chain, (reach[0] - shell.z) / (reach[0] - reach[1])),
        uv=np.stack([u if sd > 0 else 1 - u, shell.uv[:, 1] / height], 1),
        outline=outline,
        normals="keep",
        mat_idx=shell.mat,
    )

def _bow_end(k: int, xs: Sequence[float], zs: Sequence[float], sd: int, o: float) -> tuple[F64, F64]:
    """path and normals of a short end of the bow, k points"""
    ps: list[F64] = []
    ns: list[F64] = []
    for t in np.linspace(0, 1, k):
        z = float(np.interp(t, [0, 0.5, 1], zs))
        p, n = body(rad(float(xphi(float(np.interp(t, [0, 0.5, 1], xs)), z, 0.05, True))) * sd, z, 0.046, o)
        ps.append(p)
        ns.append(n)
    return np.stack(ps), unit(np.stack(ns) + np.array([0, 0, 0.3]))

# ================================================================ boots and legs (left side, mirrored for the right)
# instep line (y,z)
BF: Final[F64] = np.array(
    [
        (-0.1068, 0.0240),
        (-0.1035, 0.0345),
        (-0.0945, 0.0450),
        (-0.0800, 0.0530),
        (-0.0635, 0.0585),
        (-0.0490, 0.0635),
        (-0.0395, 0.0715),
        (-0.0310, 0.0835),
        (-0.0230, 0.0965),
        (-0.0160, 0.1095),
        (-0.0100, 0.1230),
        (-0.0050, 0.1380),
        (-0.0010, 0.1540),
        (0.0015, 0.1720),
        (0.0025, 0.1980),
        (0.0010, 0.2380),
        (-0.0020, 0.2880),
        (-0.0040, 0.3250),
    ]
)
# sole / heel / back line
BG: Final[F64] = np.array(
    [
        (-0.1068, 0.0165),
        (-0.1030, 0.0118),
        (-0.0920, 0.0108),
        (-0.0760, 0.0108),
        (-0.0550, 0.0108),
        (-0.0300, 0.0115),
        (-0.0060, 0.0160),
        (0.0170, 0.0300),
        (0.0410, 0.0500),
        (0.0680, 0.0650),
        (0.0915, 0.0770),
        (0.1030, 0.0980),
        (0.1010, 0.1240),
        (0.0940, 0.1480),
        (0.0895, 0.1830),
        (0.0900, 0.2350),
        (0.0920, 0.2850),
        (0.0930, 0.3250),
    ]
)
BW: Final[F64] = (
    np.array(
        [
            0.0045,
            0.0170,
            0.0292,
            0.0375,
            0.0403,
            0.0398,
            0.0375,
            0.0350,
            0.0338,
            0.0334,
            0.0332,
            0.0326,
            0.0318,
            0.0310,
            0.0312,
            0.0345,
            0.0380,
            0.0400,
        ]
    )
    * 0.955
)
BX: Final[float] = 0.0440

def boot_pt(k: float | F64, a: float | F64, h: float | F64 = 0.0) -> F64:
    """surface of the left boot: k = section number 0..17 (toe .. shaft top), a = angle (90 instep, -90 sole / back, 0
    outer side), h = height above it"""
    k, a, h = np.broadcast_arrays(np.asarray(k, float), np.asarray(a, float), np.asarray(h, float))
    i_all = np.arange(18.0)

    def from_(ts: F64) -> F64:
        return np.stack([_cr(i_all, ts[:, j], k) for j in range(ts.shape[1])], -1)

    f = from_(BF)
    g = from_(BG)
    w = _cr(i_all, BW, k)
    c = (f + g) / 2
    d = f - g
    hl = np.linalg.norm(d, axis=-1) / 2
    d = d / (2 * hl)[..., None]
    ca, sa = np.cos(rad(a)), np.sin(rad(a))
    low = np.clip((8 - k) / 3, 0, 1) * (sa < 0)
    p = lerp(1.0, 0.55, low)
    x = w * np.sign(ca) * np.abs(ca) ** p
    y = hl * np.sign(sa) * np.abs(sa) ** lerp(1.0, 0.80, low)
    nx = np.sign(ca) * np.abs(ca) * hl
    ny = sa * w
    ls = np.hypot(nx, ny) + 1e-9
    x = x + h * nx / ls
    y = y + h * ny / ls
    return np.stack([BX + x, c[..., 0] + d[..., 0] * y, c[..., 1] + d[..., 1] * y], -1)

def _cr(x: F64, y: F64, q: F64) -> F64:
    i = np.clip(np.floor(q).astype(int), 0, len(x) - 2)
    f = np.clip(q - i, 0, 1)

    def g(j: Ints) -> F64:
        return y[np.clip(j, 0, len(y) - 1)]

    b, c = g(i), g(i + 1)
    a: F64 = np.where(i > 0, g(i - 1), 2 * b - c)
    d: F64 = np.where(i + 2 <= len(y) - 1, g(i + 2), 2 * c - b)
    return 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f**3)

def heel_top() -> F64:
    a_ = np.linspace(0, 2 * np.pi, 33)[:-1]
    ca, sa = np.cos(a_), np.sin(a_)
    y1, y2, hx = 0.0440, 0.1030, 0.0250
    yy = (y1 + y2) / 2 + (y2 - y1) / 2 * np.sign(sa) * np.abs(sa) ** np.where(sa < 0, 0.34, 0.82)
    xx = hx * np.sign(ca) * np.abs(ca) ** np.where(sa < 0, 0.34, 0.72)
    return np.stack([BX + xx, yy, _seat(yy)], 1)

def _seat(y: F64) -> F64:
    """height of the line on which the heel meets the sole"""
    return np.interp(y, [0.044, 0.068, 0.0915, 0.103], [0.0520, 0.0655, 0.0790, 0.0935]) + 0.0010

def heel_line() -> list[tuple[float, float]]:
    """heel top outline as (angle, section) on the leather, outer half"""
    h = heel_top()
    h = h[h[:, 0] >= BX - 1e-6]
    h = h[np.argsort(h[:, 1])]
    k, a = np.meshgrid(np.linspace(6.5, 12.5, 121), np.linspace(-90, 40, 131), indexing="ij")
    p = boot_pt(k, a)
    out: list[tuple[float, float]] = []
    for q in h:
        i = np.argmin(((p - q) ** 2).sum(-1))
        out.append((round(float(a.ravel()[i]), 2), round(float(k.ravel()[i]), 3)))
    return out

def boot_info() -> tuple[F64, F64, skirt_boot.BootInfo]:
    """numbers of the sections the leather is painted for, the way along the boot at each of them, both for the
    painter"""
    ka: F64 = np.r_[np.linspace(0, 2, 6)[:-1], np.linspace(2, 13, 34)[:-1], np.linspace(13, 17, 8)]
    ls = lengths((_cr2(ka, BF) + _cr2(ka, BG)) / 2)
    turn = np.linspace(-90, 270, 120)
    girth = [np.linalg.norm(np.diff(boot_pt(np.full(120, q), turn), axis=0), axis=1).sum() for q in ka]
    return (
        ka,
        ls,
        skirt_boot.BootInfo(
            ka=[round(float(q), 4) for q in ka],
            way=[round(float(q), 5) for q in ls],
            girth=[round(float(q), 5) for q in girth],
            heel=heel_line(),
        ),
    )

class _BootPictures(NamedTuple):
    leather: str
    heel: str
    sole: str
    lace: str

def boot_tex(info: skirt_boot.BootInfo) -> _BootPictures:
    """leather, heel, edge of the sole, braided lace: painted by skirt_boot.py"""
    by = skirt_boot.__file__
    return _BootPictures(
        leather=tex("boot", lambda p: skirt_boot.tex_boot(info, p), told(info), by),
        heel=tex("heel", skirt_boot.tex_heel, source=by),
        sole=tex("sole", skirt_boot.tex_sole, source=by),
        lace=tex("lace", skirt_boot.tex_lace, source=by),
    )

def outw(vs: F64, fs: Faces) -> Faces:
    """winding that points outwards (signed volume)"""
    c = vs.mean(0)
    vol = 0.0
    for f in fs:
        for k in range(1, len(f) - 1):
            a: F64 = vs[f[k]] - c
            b: F64 = vs[f[k + 1]] - c
            vol += (vs[f[0]] - c) @ np.cross(a, b)
    return fs if vol > 0 else _turned(fs)

def ringlet(c: F64, n: F64, rs: float, r: float, seg: int = 14, sec: int = 6) -> tuple[F64, Faces]:
    """small metal ring at c that lies on the surface with normal n"""
    n = unit(n)
    a = unit(np.cross(n, np.array([0, 0, 1.0])))
    b = np.cross(n, a)
    q = np.arange(seg) * 2 * np.pi / seg
    p = c + rs * (np.cos(q)[:, None] * a + np.sin(q)[:, None] * b)
    e = unit(p - c)
    s = np.arange(sec) * 2 * np.pi / sec
    v = (p[:, None] + e[:, None] * (np.cos(s) * r)[None, :, None] + n * (np.sin(s) * r)[None, :, None]).reshape(-1, 3)
    return v, outw(v, _ring_faces(seg, sec))

# y and z of the joint at the ball of the foot: from here back the sole lifts off the floor. The boot bends here
# (bones toe.L/R, turned by anim.py)
TOE: Final[tuple[float, float]] = (-0.052, 0.012)

def toe_share(vs: F64) -> F64:
    """how much of a point of the boot belongs to the front of the foot. Under the sole the change is short and lies
    behind the joint, so nothing is pressed into the floor; over the instep it is spread as far as the leather is that
    folds there"""
    u = ss(TOE[1], 0.058, vs[:, 2])
    a = lerp(TOE[0] - 0.0015, -0.079, u)
    b = lerp(TOE[0] + 0.0310, -0.030, u)
    return 1 - ss(0, 1, (vs[:, 1] - a) / (b - a))

def vamp_folds(kk: F64, aa: F64) -> F64:
    """height of the folds that the leather throws over the joint when the boot is bent (shape key BEND): three
    valleys across the vamp, wide apart on top, running together at the sides towards the place where the sole bends;
    sharp at the bottom, round between them, the middle one deepest, none like the other"""
    y = _cr(np.arange(18.0), BF[:, 0], kk)
    yb = _cr(np.arange(18.0), BG[:, 0], kk)
    u = np.clip((1 - np.sin(rad(aa))) / 1.75, 0, 1)
    s = lerp(y, yb, u * 0.55)
    h = 0 * s
    for c, w, d, e, sk in (
        (-0.0672, 0.0044, 0.0021, 0.62, 0.0010),
        (-0.0560, 0.0050, 0.0032, 0.80, -0.0008),
        (-0.0440, 0.0047, 0.0025, 0.70, 0.0012),
    ):
        m = lerp(c, -0.0455, u**1.25) + sk * np.sin(rad(aa) * 2 + c * 900)
        f = np.clip(1 - (u / e) ** 2.2, 0, 1)
        g = (s - m) / (w * (1 - 0.35 * u))
        # a ridge on both sides of every valley
        h = h - d * f * np.exp(-(np.abs(g) ** 1.3)) + 0.55 * d * f * np.exp(-(((np.abs(g) - 1.75) / 0.75) ** 2))
    return h * ss(0.98, 0.72, u)

def bend_drive(rig: bpy.types.Object, key: bpy.types.ShapeKey, n: str) -> None:
    """BEND follows the angle of the toe bone: 1 at 33 degrees"""
    u = skeleton(rig).bones["toe." + n].matrix_local.to_3x3()
    d = driver(key, "value")
    turns: tuple[tuple[str, Literal["ROT_X", "ROT_Z"]], ...] = (("p", "ROT_X"), ("q", "ROT_Z"))
    for v_, ch in turns:
        v = d.variables.new()
        v.name = v_
        v.type = "TRANSFORMS"
        g = v.targets[0]
        g.id = rig
        g.bone_target = "toe." + n
        g.transform_type = ch
        g.transform_space = "LOCAL_SPACE"
        g.rotation_mode = "SWING_TWIST_Y"
    d.expression = f"min(1,max(0,-({u[0][0]:.4f}*p+{u[0][2]:.4f}*q)/.576))"

def _lace_width(k: float) -> float:
    """half width of the lacing in degrees"""
    return float(np.interp(k, [6, 9, 14, 16], [19.0, 22.0, 25.0, 25.0])) + 1.5

@final
@dataclass(frozen=True, slots=True)
class _Side:
    """The left leg as it is, the right one mirrored."""

    n: str
    sd: int

    def fl(self, vs: F64) -> F64:
        return vs * np.array([self.sd, 1, 1])

    def order(self, f: Faces) -> Faces:
        return f if self.sd > 0 else _turned(f)

    def boot(self, vs: F64) -> Weights:
        """weights of points of the boot (left side)"""
        i = np.arange(len(vs))
        t = ss(0.092, 0.158, vs[:, 2])
        b = toe_share(vs)
        return [("foot." + self.n, i, (1 - t) * (1 - b)), ("toe." + self.n, i, (1 - t) * b), ("shin." + self.n, i, t)]

def boots(ctx: Ctx, gold: bpy.types.Material) -> None:
    from char.lib import toon

    k0_, l0, info = boot_info()
    tx = boot_tex(info)
    na = 40
    ka = np.unique(np.r_[k0_[(k0_ < 3.0) | (k0_ > 6.3)], np.linspace(3.0, 6.3, 30)])
    # more rows where it bends; the leather is painted for the rows k0_, the coordinate along it stays the same
    along = np.interp(ka, k0_, l0)
    kks, aas = np.meshgrid(ka, np.linspace(-90, 270, na + 1), indexing="ij")
    crease = (
        0.0011 * np.exp(-(((kks - 11.2) / 0.35) ** 2)) * np.clip(np.cos(rad(aas - 200)), 0, 1)
        + 0.0013 * np.exp(-(((kks - 12.6) / 0.4) ** 2)) * np.clip(np.cos(rad(aas - 185)), 0, 1)
        + 0.0010 * np.exp(-(((kks - 8.6) / 0.35) ** 2)) * np.clip(np.cos(rad(aas - 20)), 0, 1)
    )
    height = -crease + 0.0016 * np.exp(-(((kks - 16.6) / 0.35) ** 2))
    p = boot_pt(kks, aas, height).reshape(-1, 3)
    bent = boot_pt(kks, aas, height + vamp_folds(kks, aas)).reshape(-1, 3)
    # .006: the texture filter must not reach round to the other end
    uv = np.stack([(aas.ravel() + 90) / 360, 0.006 + 0.988 * np.repeat(along / along[-1], na + 1)], 1)
    fs: Faces = [
        (i * (na + 1) + j, i * (na + 1) + j + 1, (i + 1) * (na + 1) + j + 1, (i + 1) * (na + 1) + j)
        for i in range(len(ka) - 1)
        for j in range(na)
    ]
    fs.append(tuple(range(na))[::-1])
    if _normal(p, fs[600]) @ (p[fs[600][0]] - boot_pt(ka[600 // na], np.array([0.0, 180.0])).mean(0)) <= 0:
        fs = _turned(fs)
    le = (0.73, 0.63, 0.60)
    bm = rl(
        m=toon.toon(
            name="sk_boot",
            base="boot",
            image=tx.leather,
            mult=le,
            spec=0.75,
            spec_col="#FFFBF6",
            spec_size=0.972,
            back="boot_s",
            cast=0.55,
            rim_depth=0.15,
            tones=toon.Tones(half=(0.20, 0.55), contact=0.6),
        ),
        img=tx.leather,
        metal=False,
        gain=1.15,
        into=0.55,
    )
    so = rl(toon.toon("sk_sole", "#8E5641", image=tx.sole, mult=(0.62, 0.50, 0.48), cast=0.7), tx.sole, metal=False)
    he = rl(
        m=toon.toon(
            name="sk_heel",
            base="#F5E9E4",
            image=tx.heel,
            mult=le,
            cast=0.55,
            rim_depth=0.10,
            tones=toon.Tones(half=(0.20, 0.55)),
        ),
        img=tx.heel,
        metal=False,
        into=0.55,
    )
    la = rl(
        m=toon.toon("sk_lace", "#A35A35", image=tx.lace, mult=(0.56, 0.46, 0.44), rim_depth=0.02),
        img=tx.lace,
        metal=False,
        size=0.0013,
    )
    lg = toon.toon("sk_leg", "#F6EAE6", "#CDB4AF", rim_depth=0.18)
    keys: list[tuple[bpy.types.ShapeKey, str]] = []
    for side in (_Side("L", 1), _Side("R", -1)):
        n = side.n
        _ = ctx.bone("toe." + n, "foot." + n, (side.sd * BX, TOE[0], TOE[1]), (side.sd * BX, -0.107, TOE[1]))
        o = ctx.mesh(
            name="sk_boot" + n,
            v=side.fl(p),
            fs=side.order(fs),
            mats=bm,
            weights=side.boot(p),
            uv=uv,
            outline=0.0030,
            normals="keep",
        )
        _ = o.shape_key_add(name="Basis", from_mix=False)
        key = o.shape_key_add(name="BEND", from_mix=False)
        bl.fill(key.data, "co", side.fl(bent).astype(np.float32).ravel())
        key.value = 0.0
        keys.append((key, n))
        _sole(ctx, side, [so, he])
        _lacing(ctx, side, la, gold)
        _stocking(ctx, side, lg)

    def bend(rig: bpy.types.Object) -> None:
        for key, n in keys:
            bend_drive(rig, key, n)

    ctx.after.append(bend)

def _sole(ctx: Ctx, side: _Side, mats: list[bpy.types.Material]) -> None:
    """a welt that stands out under the leather, a groove, the outsole; the block heel"""
    qs = Parts()
    kk = np.unique(np.r_[np.linspace(0, 2, 9)[:-1], np.linspace(2, 8.3, 24), np.linspace(3.7, 5.4, 18)])
    g = _cr2(kk, BG)
    w = _cr(np.arange(18.0), BW, kk) + np.interp(
        kk, [0, 1, 3, 6.8, 7.45, 8.3], [0.0026, 0.0026, 0.0020, 0.0008, -0.0060, -0.0200]
    )
    top: F64 = np.where(
        kk < 3,
        0.0116 + 0.0003 * np.cos(kk),
        g[:, 1] + np.interp(kk, [0, 3, 6, 8.75], [0.0014, 0.0014, 0.0020, 0.0012]),
    )
    y0 = g[:, 0] - np.interp(kk, [0, 0.6, 2.5], [0.0026, 0.0016, 0])
    t = np.interp(kk, [0, 4.2, 5.6, 7, 8.75], [0.0, 0.0, 0.0045, 0.0052, 0.0030])
    foot: F64 = np.where(kk < 4.2, 0.0, np.maximum(0.0, g[:, 1] - t))
    foot = np.where(
        (kk >= 4.2) & (kk < 5.6), np.minimum(foot, ss(4.2, 5.6, kk) * (look(5.6, kk, g[:, 1]) - 0.0045)), foot
    )
    w = np.r_[w[0] * 0.22, w[0] * 0.68, w]
    y0 = np.r_[y0[0] - 0.0017, y0[0] - 0.0011, y0]
    top = np.r_[top[:1], top[:1], top]
    foot = np.r_[foot[:1], foot[:1], foot]
    m = len(w)
    sec: list[tuple[float, float, float]] = []
    uv: list[tuple[float, float]] = []
    ls: F64 = np.r_[0, np.cumsum(np.hypot(np.diff(y0), np.diff(w)))]
    vv = [1.0, 0.90, 0.80, 0.73, 0.68, 0.12, 0.0]
    for i in range(m):
        x = max(w[i], 0.0012)
        f = min(1.0, (top[i] - foot[i]) / 0.0080)
        pr = [
            (x * 0.88, top[i] + 0.0006),
            (x + 0.0012 * f, top[i] - 0.0002),
            (x + 0.0014 * f, top[i] - 0.0018 * f),
            (x - 0.0002, top[i] - 0.0026 * f),
            (x + 0.0004 * f, top[i] - 0.0034 * f),
            (x + 0.0004 * f, foot[i] + 0.0016 * f),
            (x - 0.0012 * f, foot[i]),
        ]
        sec += [(BX - a, y0[i], z) for a, z in pr] + [(BX + a, y0[i], z) for a, z in pr[::-1]]
        uv += [(ls[i] / 0.30, v) for v in vv] + [(ls[i] / 0.30 + 0.37, v) for v in vv[::-1]]
    vs = np.array(sec)
    fs: Faces = [
        (i * 14 + k, (i + 1) * 14 + k, (i + 1) * 14 + (k + 1) % 14, i * 14 + (k + 1) % 14)
        for i in range(m - 1)
        for k in range(14)
    ]
    fs += _turned(_lids(m, 14))
    share = toe_share(vs)
    every = np.arange(len(vs))
    qs.add(
        vs=side.fl(vs),
        fs=side.order(outw(vs, fs)),
        w=[("foot." + side.n, every, 1 - share), ("toe." + side.n, every, share)],
        uv=np.array(uv),
    )
    # block heel: straight front, round back, top cut along the sole line; it stands on two lifts of leather
    a_ = np.linspace(0, 2 * np.pi, 33)[:-1] - np.pi / 2
    ca, sa = np.cos(a_), np.sin(a_)
    ca[np.abs(ca) < 1e-9] = 0.0
    tt = [0, 0.012, 0.075, 0.0752, 0.10, 0.30, 0.55, 0.80, 1.0]
    rings: list[F64] = []
    turns: list[F64] = []
    for t_ in tt:
        y1 = np.interp(t_, [0, 0.55, 1], [0.0490, 0.0475, 0.0440])
        y2 = np.interp(t_, [0, 0.4, 1], [0.0945, 0.0975, 0.1030])
        hx = np.interp(t_, [0, 0.5, 1], [0.0192, 0.0203, 0.0250]) + (0.0006 if 0.005 < t_ <= 0.075 else 0.0)
        h_ = (y2 - y1) / 2 + (0.0006 if 0.005 < t_ <= 0.075 else 0.0)
        yy = (y1 + y2) / 2 + h_ * np.sign(sa) * np.abs(sa) ** np.where(sa < 0, 0.34, 0.82)
        xx = hx * np.sign(ca) * np.abs(ca) ** np.where(sa < 0, 0.34, 0.72)
        rings.append(np.stack([BX + xx, yy, t_ * _seat(yy)], 1))
        turns.append(np.stack([np.arange(32) / 32.0, np.full(32, t_ if t_ > 0.075 else t_ / 0.075 * 0.62)], 1))
    vs = np.concatenate(rings)
    fh = [*_rings(len(tt), 32), tuple(range(32))[::-1]]
    f0 = fh[6 * 32 + 3]
    if _normal(vs, f0) @ (vs[f0[0]] - np.array([BX, 0.073, vs[f0[0]][2]])) <= 0:
        fh = _turned(fh)
    qs.add(
        vs=side.fl(vs),
        fs=side.order(fh),
        w="foot." + side.n,
        mat=[0 if i < 3 else 1 for i in range(len(tt) - 1) for _ in range(32)] + [0],
        uv=np.concatenate(turns),
    )
    qs.out(ctx, "sk_sole" + side.n, mats, outline=0.0026, sharp=50)

def _lacing(ctx: Ctx, side: _Side, lace: bpy.types.Material, gold: bpy.types.Material) -> None:
    """a braided cord goes from eyelet to eyelet and dives into every one of them"""
    cords = Parts()
    eyes = Parts()
    rows = np.linspace(6.35, 15.6, 11).tolist()

    def cord(p0: tuple[float, float], p1: tuple[float, float], h: float) -> None:
        t: F64 = np.r_[0, 0.025, 0.06, np.linspace(0.12, 0.88, 11), 0.94, 0.975, 1.0]
        k = lerp(p0[0], p1[0], t)
        a = lerp(p0[1], p1[1], t)
        cs = boot_pt(k, a, -0.0022 + 0.0036 * ss(0, 0.09, np.minimum(t, 1 - t)) + h * np.sin(np.pi * t) ** 0.55)
        v, f = tube(cs, 0.00155, 6, up=(0, -0.6, 0.8), flat=0.80, phase=-1.0)
        cords.add(
            vs=side.fl(v),
            fs=side.order(f),
            w=side.boot(v),
            line=0.8,
            uv=np.stack([np.tile(np.arange(6) / 6.0, len(t)), np.repeat(lengths(cs) / 0.0066, 6)], 1),
            dk=np.repeat(0.9 * (1 - ss(0.0, 0.11, np.minimum(t, 1 - t))), 6),
        )

    for i in range(len(rows) - 1):
        for sg in (1, -1):
            cord(
                p0=(rows[i], 90 + sg * _lace_width(rows[i])),
                p1=(rows[i + 1], 90 - sg * _lace_width(rows[i + 1])),
                h=0.0040 if (sg > 0) == (i % 2 == 0) else 0.0022,
            )
    cord((rows[0], 90 - _lace_width(rows[0])), (rows[0], 90 + _lace_width(rows[0])), 0.0020)
    for k in rows:
        for sg in (1, -1):
            a = 90 + sg * _lace_width(k)
            c = boot_pt(k, a, 0.0004)
            v, f = ringlet(c, boot_pt(k, a, 0.004) - c, 0.00245, 0.00085)
            eyes.add(side.fl(v), side.order(f), side.boot(v))
    cords.out(ctx, "sk_laces" + side.n, lace, outline=0.0010)
    eyes.out(ctx, "sk_eyelets" + side.n, gold, outline=0.0008)

def _stocking(ctx: Ctx, side: _Side, mat: bpy.types.Material) -> None:
    """leg up to the hip, only seen when the skirt flies"""
    z = np.linspace(0.30, 0.95, 20)
    r_ = np.interp(
        z,
        [0.30, 0.33, 0.39, 0.46, 0.52, 0.60, 0.75, 0.95],
        [0.0350, 0.0385, 0.0500, 0.0500, 0.0475, 0.054, 0.070, 0.084],
    )
    cx = np.interp(z, [0.095, 0.34, 0.52, 0.95], [0.0455, 0.0460, 0.056, 0.064])
    cy = np.interp(z, [0.30, 0.34, 0.42, 0.52, 0.95], [0.0445, 0.0430, 0.0290, 0.0070, 0.004])
    a_ = np.linspace(0, 2 * np.pi, 25)[:-1]
    vs = np.concatenate(
        [np.stack([x + q * np.cos(a_), y + q * np.sin(a_), np.full(24, h)], 1) for h, q, x, y in zip(z, r_, cx, cy)]
    )
    zv = vs[:, 2]
    t = ss(0.44, 0.60, zv)
    i_ = np.arange(len(vs))
    h = ss(0.86, 0.97, zv)
    _ = ctx.mesh(
        name="sk_leg" + side.n,
        v=side.fl(vs),
        fs=side.order(_rings(20, 24)),
        mats=mat,
        weights=[("shin." + side.n, i_, 1 - t), ("thigh." + side.n, i_, t * (1 - h)), ("hips", i_, t * h)],
        outline=0.0028,
        normals="keep",
    )

def _cr2(k: F64, ts: F64) -> F64:
    return np.stack([_cr(np.arange(18.0), ts[:, j], k) for j in range(len(ts[0]))], -1)

# ================================================================ all together
def _dressed(ctx: Ctx, n: str, s: Big, mats: list[bpy.types.Material]) -> bpy.types.Object:
    """the mesh of a big sheet"""
    c = s.cloth
    over = n.startswith("over")
    shell = c.mesh(hem=c.lining() if over else 2)
    return ctx.mesh(
        name="sk_" + n,
        v=shell.v,
        fs=shell.f,
        mats=mats,
        weights=rib_list(rib_weights(shell.phi, shell.z)),
        uv=np.stack([shell.uv[:, 0] / c.hem_arc[-1], skirt_paint.gv(shell.uv[:, 1])], 1),
        outline=0.0024 if n == "front" else 0.0030,
        normals="keep",
        mat_idx=shell.mat,
        thick_w=c.ink()[shell.col, shell.row],
        line="#6E4A44" if n == "front" else "#4A2A25" if over else "line",
    )

def _underskirt(ctx: Ctx, cap: Callable[[F64, F64], F64], inside: bpy.types.Material) -> bpy.types.Material:
    """underskirt, flounce, seam cord; cap: how high they may stand. -> material of the underskirt"""
    from char.lib import toon

    nu, nv = 72, 19
    zs: F64 = np.r_[np.linspace(0, 0.90, 13), 0.930, 0.950, 0.965, 0.978, 0.990, 1.0]
    ph = np.repeat(np.linspace(0, 2 * np.pi, nu, endpoint=False), nv)
    zt = np.tile(zs, nu)
    zz = lerp(ZT, zhem(ph) + SEAM - 0.004, zt)
    vs, _ = body(
        phi=ph,
        z=zz,
        d=0.0015
        + 0.0012 * np.sin(ph * 18) * (1 - ss(0.93, 0.975, zt))
        - 0.0030 * ss(0.965, 0.995, zt)
        - 0.0022 * (1 - ss(0.46, 0.54, zz)),
    )
    fs: Faces = [
        (i * nv + j, i * nv + j + 1, ((i + 1) % nu) * nv + j + 1, ((i + 1) % nu) * nv + j)
        for i in range(nu)
        for j in range(nv - 1)
    ]
    hv = np.clip((zz - zhem(ph) - SEAM) / 0.100, 0.002, 0.995).reshape(nu, nv)
    us = np.array(
        [
            (x / nu * 19, hv[x % nu, q])
            for i in range(nu)
            for j in range(nv - 1)
            for x, q in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))
        ]
    )
    dim, dim_shade = "#BDA29C", "#937872"
    im = tex("under", skirt_paint.tex_under)
    m = toon.toon(
        name="sk_under",
        base="ivory",
        image=im,
        mult=IV,
        back=dim,
        back_shade=dim_shade,
        rim_depth=0.55,
        tones=toon.CLOTH,
    )
    um = rl(m, im)
    petticoat(ctx, um, vs, fs, us, ph, zz)  # three pin tucks show above the flounce when she walks
    p, ns, ph, zz, u, v = flounce(cap=cap)
    vs, fs, mt, c, r = close_grid(p, ns, 0.0018, hem=2, left=0, right=0)
    im = tex("flounce", skirt_paint.tex_flounce)
    m = toon.toon(
        name="sk_flounce",
        base="ivory",
        image=im,
        mult=IV,
        back=dim,
        back_shade=dim_shade,
        rim_depth=0.55,
        tones=toon.CLOTH,
    )
    _ = ctx.mesh(
        name="sk_flounce",
        v=vs,
        fs=fs,
        mats=[rl(m, im), inside],
        weights=rib_list(rib_weights(ph[c, r], zz[c, r])),
        uv=np.stack([u[c], 1 - v[r]], 1),
        outline=0.0024,
        line="#5A3630",
        normals="keep",
        mat_idx=mt,
        thick_w=np.clip(0.30 + 0.70 * ss(0.1, 0.7, v[r]), 0, 1),
    )
    k = np.linspace(0, len(p) - 1, 325).astype(int)
    tv, tf = tube(p[k, 0] + ns[k, 0] * 0.0009 + np.array([0, 0, 0.0004]), 0.00135, 6, up=(0, 0, 1))
    # corded seam: the gathers are set into it
    _ = ctx.mesh(
        name="sk_seamcord",
        v=tv,
        fs=tf,
        mats=um,
        weights=rib_list(rib_weights(np.repeat(ph[k, 0], 6), np.repeat(zz[k, 0], 6))),
        uv=np.full((len(tv), 2), (0.5, 0.8)),
        outline=0.0009,
        line="#5A3630",
        normals="keep",
    )
    return um

def build(ctx: Ctx) -> None:
    from char.lib import costume_fx, toon

    costume_fx.hook(ctx)
    s = sheets()
    small = small_sheets()
    ribs(ctx)
    ms = materials()
    lin = toon.toon("sk_lining", "orange")
    blk = toon.toon("sk_black_in", "black", rim=0.3)
    ivs = toon.toon("sk_ivory_in", "ivory", "ivory_s")
    # the inside of the front sheet has the tone of the flounce: where a pleat dips below the gathers nothing flashes
    ivf = toon.toon("sk_ivory_in_front", "#BDA29C", "#937872")
    white = toon.CLOTH
    satin = toon.Tones(contact=0.4)
    ob: dict[str, bpy.types.Object] = {}
    for n, sheet in s.items():
        img = sheet.picture(n)
        nm = "sk_" + n
        if n == "front":
            m = toon.toon(nm, "ivory", image=img, mult=IV, back="#CBB1AB", back_shade="#A78B85", tones=white)
            inside = ivf
        elif n.startswith("over"):
            m = toon.toon(nm, "ivory", image=img, mult=IV, back="orange", tones=white)
            inside = lin
        elif n.startswith("black"):
            m = toon.toon(nm, "black", image=img, mult=BK, back="black", rim=0.45, tones=satin)
            inside = blk
        else:
            m = toon.toon(nm, "orange", image=img, mult=OR, back="orange")
            inside = lin
        ob[n] = _dressed(ctx, n, sheet, [rl(m, img), inside])
    um = _underskirt(ctx, cover([d.cloth for d in s.values()]), ivs)
    bands(ctx, ms.pipe, s["overL"].cloth, s["overR"].cloth)
    boots(ctx, ms.gold)
    for sd, n in ((1, "L"), (-1, "R")):
        drawers(ctx, um, n, sd)
    wares = Wares()
    ims = {n: d.picture(n) for n, d in small.items()}
    for p in [ornament(ctx, sd, wares) for sd in (1, -1)]:  # the chains leave a soft shade on the overskirt
        o = ob["overL" if p[:, 0].mean() > 0 else "overR"]
        vs = np.array([v.co[:] for v in bl.mesh(o).vertices])
        d, _ = cKDTree(resample(p, 120)).query(vs)
        dark(o, 0.60 * np.exp(-((np.maximum(d - 0.0035, 0) / 0.0065) ** 2)))
    sash(ctx, wares, ims["sash"])
    back(ctx, wares, ims["tail"], ims["otail"])
    wares.gold.out(ctx, "sk_goldware", ms.gold, outline=0.0012)
    wares.silk.out(
        ctx=ctx,
        name="sk_tassels",
        mats=[ms.silk, toon.toon("sk_silk_in", "#A2664A", "#6E3F2C"), flower.silk_mat()],
        outline=0.0008,
        line="#5A3214",
    )
    wares.bows.out(ctx, "sk_bows", [ms.black, ms.pipe], outline=0.0022)
    wares.ends.out(ctx, "sk_orange_ends", ms.orange, outline=0.0020)
    oc = tex("orncloth", skirt_paint.tex_orncloth)
    wares.cloth.out(ctx, "sk_orn_cloth", rl(toon.toon("sk_orn_cloth", "orange", image=oc, mult=OR), oc), outline=0.0020)

if __name__ == "__main__":
    for n, d in {**sheets(), **small_sheets()}.items():
        say(n, round(d.info.umax, 3), d.picture(n))
    say(
        tex("flounce", skirt_paint.tex_flounce),
        tex("tassel", skirt_paint.tex_tassel),
        tex("orncloth", skirt_paint.tex_orncloth),
    )
