from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import os
from typing import Final, NamedTuple, overload

from common.kinds import F32, F64, Floats, Ints, Row

from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter

# three colours of a thread: dark, body, light
type Thread = tuple[str, str, str]
# (tone, colour) from the lit cloth to its deepest shade
type Ramp = Sequence[tuple[float, str]]
type Way = F64 | Sequence[Row]
type Area = tuple[slice | Ints, slice | Ints]

TAU: Final[float] = 2 * math.pi
F: Final[type[np.float32]] = np.float32

class Patch(NamedTuple):
    """Pixels round some points: their place in the picture, local coordinates, size of a pixel."""

    idx: Area
    x: F32
    y: F32
    px: F32

class Strip(NamedTuple):
    """Pixels beside a path: s signed distance (+ = right of a path that runs down the picture), t 0..1 along it, its
    length, the direction of +s, size of a pixel."""

    idx: Area
    s: Floats
    t: Floats
    length: float
    right: tuple[Floats, Floats]
    px: F32

class Relief(NamedTuple):
    """What a thread does to the pixels: cover, colour, height."""

    cover: Floats
    colour: Floats
    height: Floats

def hexc(h: str) -> F32:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)], F)

@overload
def ss(a: float | Floats, b: float | Floats, x: F64) -> F64: ...
@overload
def ss(a: float | Floats, b: float | Floats, x: Floats) -> Floats: ...
def ss(a: float | Floats, b: float | Floats, x: Floats) -> Floats:
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)

def rnd(i: int | Floats | Ints, k: float = 0.0) -> F32:
    """a fixed random number 0..1 for every whole number i (array)"""
    q = np.sin(np.asarray(i, np.float64) * 12.9898 + k * 78.233 + 3.7) * 43758.5453
    return (q - np.floor(q)).astype(F)

def wave(x: Floats, per: float, k: float = 0.0) -> F32:
    """calm wandering line -1..1 with a period of about `per`"""
    p = [float(rnd(j, k)) * TAU for j in range(4)]
    w = np.asarray(x) * TAU / per
    return (
        0.50 * np.sin(w + p[0])
        + 0.32 * np.sin(w * 1.71 + p[1])
        + 0.22 * np.sin(w * 2.63 + p[2])
        + 0.12 * np.sin(w * 4.37 + p[3])
    ).astype(F)

def smooth(ps: Way, n: int = 12) -> F64:
    """Catmull-Rom through the points"""
    p: F64 = np.asarray(ps, float)
    m = len(p)
    if m < 3:
        return p[0] + (p[-1] - p[0]) * np.linspace(0, 1, max(2, n // 2))[:, None]
    qs: list[F64] = []
    for i in range(m - 1):
        a, b, c, d = p[max(i - 1, 0)], p[i], p[i + 1], p[min(i + 2, m - 1)]
        u = np.linspace(0, 1, n, endpoint=False)[:, None]
        qs.append(0.5 * ((2 * b) + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u**3))
    return np.concatenate([*qs, p[-1:]])

# threads: (dark, body, light). gold is warm brown in its grooves and pale champagne on its ridge
GOLD: Final[Thread] = ("#5E3222", "#C4855A", "#FADCB6")
GOLDW: Final[Thread] = ("#855440", "#CE9268", "#FADFC4")
SILK: Final[Thread] = ("#A23F23", "#DA663E", "#F3A380")
SILKD: Final[Thread] = ("#94351D", "#C45230", "#E98C66")
CREAM: Final[Thread] = ("#DEA070", "#FFE4CC", "#FFF9F0")
BEAD: Final[Thread] = ("#8C5438", "#DEA276", "#FFEFDC")
WHITE: Final[Thread] = ("#B59C95", "#E9DAD4", "#FFFBF7")

class Sheet:
    """a piece of cloth. width, height in pixels; x0 metres at its left border, dx metres per pixel; ys height in metres
    (falling) of every row; wrap: the left and the right border meet"""

    def __init__(
        self, width: int, height: int, x0: float, dx: float, ys: Floats, wrap: bool = False, seed: int = 1
    ) -> None:
        def z() -> F32:
            return np.zeros((height, width), F)

        self.width: int = width
        self.h: int = height
        self.x0: float = x0
        self.dx: float = float(dx)
        self.ys: F32 = np.asarray(ys, F)
        self.wrap: bool = wrap
        self.dy: F32 = np.abs(np.gradient(self.ys)).astype(F)
        # shade, light on crests, drawn creases, relief of the cloth
        self.tone: F32 = z()
        self.light: F32 = z()
        self.ink: F32 = z()
        self.hc: F32 = z()
        # what is sewn on: colour, cover, relief, metal
        self.rgb: F32 = np.zeros((height, width, 3), F)
        self.a: F32 = z()
        self.hs: F32 = z()
        self.me: F32 = z()
        self.origin: F64 = np.zeros(2)
        self.axes: F64 = np.eye(2)
        self.inverse: F64 = np.eye(2)
        self.cl: F32 | None = None
        self.pf: F32 | None = None  # the longer side of the pixels of the last patch
        self.rng: np.random.Generator = np.random.default_rng(seed)

    # ------------------------------------------------------------ frames, patches
    def frame(self, c: Row = (0.0, 0.0), m: Way | None = None) -> None:
        """draw in a local frame: canvas = c + m @ local"""
        self.origin = np.asarray(c, float)
        self.axes = np.eye(2) if m is None else np.asarray(m, float)
        self.inverse = np.linalg.inv(self.axes)

    def clip(self, ps: Way | None = None) -> None:
        """limit what is sewn on to a polygon (canvas metres); None = everywhere"""
        if ps is None:
            self.cl = None
            return
        p: F64 = np.asarray(ps, float)
        x = (p[:, 0] - self.x0) / self.dx
        y = np.interp(-p[:, 1], -self.ys, np.arange(self.h) + 0.5)
        self.cl = _filled(x, y, self.width, self.h)

    def patch(self, ps: Way, pad: float) -> Patch | None:
        """pixels round the local points ps"""
        p: F64 = np.atleast_2d(np.asarray(ps, float))
        q = self.origin + p @ self.axes.T

        r = pad * max(1.0, np.abs(self.axes).sum(1).max())
        lo: list[float] = (q.min(0) - r).tolist()
        hi: list[float] = (q.max(0) + r).tolist()
        i0, i1 = math.floor((lo[0] - self.x0) / self.dx), math.ceil((hi[0] - self.x0) / self.dx) + 1
        j0, j1 = int(np.searchsorted(-self.ys, -hi[1])), int(np.searchsorted(-self.ys, -lo[1]))
        if not self.wrap:
            i0, i1 = max(i0, 0), min(i1, self.width)
        else:
            i1 = min(i1, i0 + self.width)
        if i1 <= i0 or j1 <= j0:
            return None
        ix = np.arange(i0, i1)
        x = (self.x0 + (ix + 0.5) * self.dx)[None, :] - self.origin[0]
        y = self.ys[j0:j1, None] - self.origin[1]
        idx: Area = (slice(j0, j1), slice(i0, i1))
        if i0 < 0 or i1 > self.width:
            idx = np.ix_(np.arange(j0, j1), ix % self.width)
        a, b, c, d = self.inverse.ravel()
        xl = (a * x + b * y).astype(F)
        yl = (c * x + d * y).astype(F)
        xl, yl = np.broadcast_arrays(xl, yl)
        self.pf = np.maximum(self.dx, self.dy[j0:j1, None]).astype(F)
        return Patch(idx, xl, yl, np.sqrt(self.dx * self.dy[j0:j1, None]).astype(F))

    def strip(self, ps: Way, reach: float, n: int = 8, closed: bool = False) -> Strip | None:
        """pixels beside a path (local points)"""
        p: F64 = smooth(ps, n) if n else np.asarray(ps, float)
        if (q := self.patch(p, reach)) is None:
            return None
        idx, x, y, px = q
        es = np.diff(p, axis=0)
        fl = np.allclose(self.axes, np.diag(np.diag(self.axes)))
        # a path that never turns back along one axis: read s and t straight off its graph
        for ax in () if closed else ((1, 0) if abs(es[:, 1]).sum() > abs(es[:, 0]).sum() else (0, 1)):
            e = es[:, ax] * np.sign(es[:, ax].sum())
            o = 1 - ax
            if not fl or (e <= 1e-9).any() or np.abs(es[:, o] / es[:, ax]).max() > 0.9:
                continue
            way: F64 = np.r_[0, np.cumsum(np.linalg.norm(es, axis=1))]
            k = p[:, ax]
            z = (y[:, 0] if ax else x[0]).astype(float)
            sg = 1.0 if k[-1] > k[0] else -1.0
            zz, kk = z * sg, k * sg
            g = np.gradient(p[:, o], k)
            po = np.interp(zz, kk, p[:, o])
            go = np.interp(zz, kk, g)
            ta = np.interp(zz, kk, way)
            lo, hi = zz < kk[0], zz > kk[-1]
            po = po + np.where(lo, (zz - kk[0]) * sg * g[0], 0) + np.where(hi, (zz - kk[-1]) * sg * g[-1], 0)
            ta = ta + np.where(lo, zz - kk[0], 0) + np.where(hi, zz - kk[-1], 0)
            h = 1 / np.sqrt(1 + go * go)

            def sh(a: F64, ax: int = ax) -> F32:
                return a.astype(F)[:, None] if ax else a.astype(F)[None, :]

            tx, ty = (go * h * sg, h * sg) if ax else (h * sg, go * h * sg)
            d = (x - sh(po)) * sh(h) if ax else (y - sh(po)) * sh(h)
            s_all = d * (-sg if ax else sg)
            ts = np.broadcast_to(sh(ta / way[-1]), x.shape)
            to_right = (np.broadcast_to(sh(-ty), x.shape), np.broadcast_to(sh(tx), x.shape))
            return Strip(idx, s_all, ts, float(way[-1]), to_right, px)
        ds = np.full(x.shape, 1e9, F)
        s_all = np.zeros(x.shape, F)
        ts = np.zeros(x.shape, F)
        rx = np.zeros(x.shape, F)
        ry = np.zeros(x.shape, F)
        ls = np.linalg.norm(es, axis=1) + 1e-12
        c = np.r_[0, np.cumsum(ls)]
        m = len(es)
        x_ = x[0]
        y_ = y[:, 0]
        for i in range(m):
            a, b = p[i], p[i + 1]
            e = es[i] / ls[i]
            w = (slice(None), slice(None))
            if fl:
                left: float = min(a[0], b[0]) - reach
                right: float = max(a[0], b[0]) + reach
                top: float = -(max(a[1], b[1]) + reach)
                foot: float = -(min(a[1], b[1]) - reach)
                w = (
                    slice(np.searchsorted(-y_, top), np.searchsorted(-y_, foot)),
                    slice(np.searchsorted(x_, left), np.searchsorted(x_, right)),
                )
            wx, wy = x[w] - F(a[0]), y[w] - F(a[1])
            t = wx * F(e[0]) + wy * F(e[1])
            tc = np.clip(t, 0 if i or closed else -1e9, ls[i] if i < m - 1 or closed else 1e9)
            dx, dy = wx - tc * F(e[0]), wy - tc * F(e[1])
            d = dx * dx + dy * dy
            u = d < ds[w]
            ds[w] = np.where(u, d, ds[w])
            s_all[w] = np.where(u, F(e[0]) * wy - F(e[1]) * wx, s_all[w])
            ts[w] = np.where(u, (c[i] + tc) / c[-1], ts[w])
            rx[w] = np.where(u, -e[1], rx[w])
            ry[w] = np.where(u, e[0], ry[w])
        s_all = np.where(ds >= 1e8, F(1e3), np.sign(s_all) * np.sqrt(ds))
        return Strip(idx, s_all, ts, float(c[-1]), (rx, ry), px)

    def _pf(self, px: F32) -> F32:
        return self.pf if self.pf is not None and self.pf.shape == px.shape else px

    def put(self, idx: Area, cov: Floats, col: Floats, h: float | Floats, me: float = 0.0) -> None:
        """lay something sewn over the cloth"""
        if self.cl is not None:
            cov = cov * self.cl[idx]
        k = 1 - cov
        self.rgb[idx] = self.rgb[idx] * k[..., None] + col * cov[..., None]
        self.a[idx] = 1 - (1 - self.a[idx]) * k
        self.hs[idx] = self.hs[idx] * k + (h + 0.30 * self.hs[idx]) * cov
        self.me[idx] = self.me[idx] * k + me * cov

    # ------------------------------------------------------------ cloth: folds
    def fold(
        self,
        p: Way,
        w: float,
        side: int = 1,
        amp: float = 1.0,
        grow: float = 0.45,
        die: float = 1.15,
        crease: float = 0.75,
        lift: float = 0.6,
        roll: float = 0.0009,
        start: float = 0.03,
        lost: float = 0.55,
        n: int = 10,
        core: float = 0.45,
    ) -> None:
        """one fold. p runs from the place where the cloth is held to the place where the fold is lost. On `side` (+1
        = right in the picture) the shade fades over about w metres, on the other side it stops at the crease and the
        edge of the upper cloth takes the light.
        amp depth of shade 0..1.3; grow width at the start relative to the end; die how fast it weakens; crease 0..1
        weight of the drawn line; lost: from here on the sharp side opens up too; start: from .04 up the fold also
        begins softly (it floats in the cloth), below it is cut off by the seam that holds it"""
        if (q := self.strip(p, w * 3.1 + 0.002, n)) is None:
            return
        idx, s, t, ls, _, px = q
        s = s * side
        k = float(self.rng.random()) * 9
        inn = np.clip((t * ls + 0.5 * px) / px, 0, 1) * np.clip(((1 - t) * ls + 0.5 * px) / px, 0, 1)
        a = (
            amp
            * np.clip(1 - np.clip(t, 0, 1), 0, 1) ** die
            * ss(1.0, 0.72, t)
            * (ss(0.0, 2 * start, t) if start >= 0.04 else ss(-start, start, t))
            * (1 + 0.16 * wave(t, 0.55, k))
        )
        ws = w * (grow + (1 - grow) * ss(0, 0.8, t)) * (1 + 0.14 * wave(t, 0.8, k + 1))
        e = 0.00022 + px * 0.6 + ws * 0.50 * ss(lost, 1.0, t)  # the edge: a crease above, a soft turn below
        r = s / np.maximum(ws, 1e-6)
        sh: Floats = (
            np.where(
                s > 0, core * np.exp(-(np.abs(r / 0.42) ** 1.5)) + (1 - core) * np.exp(-(np.abs(r / 1.05) ** 1.8)), 1.0
            )
            * ss(-e, e * 0.4, s)
            * inn
        )
        self.tone[idx] = (
            1 - (1 - self.tone[idx]) * (1 - np.clip(sh * a, 0, 0.985))
            if amp <= 1.02
            else np.maximum(self.tone[idx], sh * a)
        )
        up = np.exp(-(((s + ws * 0.34) / (ws * 0.24)) ** 2)) * (s < 0) * inn
        self.light[idx] = np.maximum(self.light[idx], up * np.clip(a * lift, 0, 1))
        self.hc[idx] += (
            np.where(s < 0, np.exp(-(((s + ws * 0.42) / (ws * 0.42)) ** 2)), -0.75 * np.exp(-(np.abs(r / 0.50) ** 1.6)))
            * ss(-e * 1.5, e * 1.5, np.abs(s))
            * a
            * roll
            * inn
        )
        if crease > 0:
            lw = np.maximum(0.00062 * np.clip(1 - t * 1.25, 0, 1) ** 0.7, 0) + px * 0.15
            c = (
                np.clip((lw * 0.5 - np.abs(s - lw * 0.2)) / px + 0.5, 0, 1)
                * np.clip(a, 0, 1) ** 0.6
                * crease
                * ss(1.02, 0.72, t)
                * np.clip(0.86 + 0.30 * wave(t, 0.22, k + 2), 0, 1)
                * inn
            )
            self.ink[idx] = np.maximum(self.ink[idx], c)

    def shade(self, ps: Way, val: float, blur: float) -> None:
        """soft-edged area of shade (closed polygon, local metres). blur: sigma in metres"""
        if (q := self.patch(ps, blur * 3 + 0.001)) is None:
            return
        idx, xs, ys, px = q
        x = xs[0]
        y = ys[:, 0]
        h, w = len(y), len(x)
        p: F64 = np.asarray(ps, float)
        a: F64 = (
            np.interp(p[:, 0], x, np.arange(w) + 0.5, left=None, right=None)
            + np.where(p[:, 0] < x[0], (p[:, 0] - x[0]) / self.dx, 0)
            + np.where(p[:, 0] > x[-1], (p[:, 0] - x[-1]) / self.dx, 0)
        )
        b = np.interp(-p[:, 1], -y, np.arange(h) + 0.5)
        m = _filled(a, b, w, h)
        if blur > 0:
            m = gaussian_filter(m, (blur / float(px.mean()), blur / self.dx), mode="nearest")
        self.tone[idx] = np.maximum(self.tone[idx], m * val)

    # ------------------------------------------------------------ threads
    def twist(
        self,
        ss: Floats,
        arr: Floats,
        w: float,
        pal: Thread,
        pitch: float,
        lx: float | Floats,
        px: F32,
        seed: float = 0.0,
        lean: float = 1.0,
        ply: float = 0.40,
    ) -> Relief:
        """a twisted cord seen from above: ss across, arr along (metres), lx how far +ss looks to the light"""
        q = np.clip(ss / (w * 0.5), -1, 1)
        rd = np.sqrt(np.maximum(1 - q * q, 0))
        cov = np.clip((w * 0.5 - np.abs(ss)) / px + 0.5, 0, 1)
        p = (arr + lean * ss) / pitch + seed
        i = np.floor(p)
        f = p - i
        g = 1 - (2 * f - 1) ** 2
        fine = np.clip(pitch / (2.0 * self._pf(px)) - 0.35, 0, 1)
        n = 0.60 * rd + 0.62 * q * lx
        u = np.clip(
            0.16 + 0.74 * n + ply * (g - 0.62) * fine + 0.18 * (rnd(i, seed) - 0.5) + 0.10 * wave(arr, 0.043, seed),
            0,
            1,
        )
        d, m, ls = (hexc(c) for c in pal)
        col = np.where((u < 0.5)[..., None], d + (m - d) * (u * 2)[..., None], m + (ls - m) * (u * 2 - 1)[..., None])
        return Relief(cov, col, w * 0.42 * rd * (0.72 + 0.28 * g * fine))

    def cord(
        self,
        ps: Way,
        w: float,
        pal: Thread = GOLD,
        pitch: float | None = None,
        n: int = 10,
        metal: float = 1.0,
        lean: float = 1.0,
        taper: float = 0.0,
    ) -> None:
        """a couched cord or stem along ps (local metres). taper: how much thinner it is at its end"""
        p: F64 = np.asarray(ps, float)
        gap: F64 = p[0] - p[-1]
        ring = len(p) > 8 and bool(np.linalg.norm(gap) < 1e-6)
        if (q := self.strip(p, w * 0.6 + 0.0012, n, ring)) is None:
            return
        idx, s, t, ls, (rx, ry), px = q
        ws = w * (1 - taper * np.clip(t, 0, 1))
        lx = rx * F(-0.60) + ry * F(0.80)
        p_ = pitch or w * 1.15
        p_ = ls / max(1, round(ls / p_)) if ring else p_
        cov, col, h = self.twist(
            ss=s * (w / np.maximum(ws, 1e-6)),
            arr=t * ls,
            w=w,
            pal=pal,
            pitch=p_,
            lx=lx,
            px=px,
            seed=float(self.rng.random()) * 7,
            lean=lean,
        )
        cov = cov if ring else cov * np.clip((t * ls) / px + 0.5, 0, 1) * np.clip(((1 - t) * ls) / px + 0.5, 0, 1)
        self.put(idx, cov, col, h, metal)

    def satin(
        self,
        x: float,
        y: float,
        ang: float,
        length: float,
        w: float,
        pal: Thread = SILK,
        bend: float = 0.0,
        phi: float = 40.0,
        pitch: float = 0.00095,
        lift: float = 0.00095,
        rim: tuple[float, Thread] | None = None,
        vein: bool = True,
        up: tuple[float, float, float] = (0.78, 0.85, 0.54),
        lo: tuple[float, float, float] = (0.86, 0.95, 0.46),
        metal: float = 0.0,
    ) -> None:
        """embroidered leaf: root (x,y), direction ang (90 = up), length, width w. The threads run slantwise from
        the vein to the edge (phi = their angle to it), each a little different; light lies as a band across them.
        rim=(width,colours): cord round the edge; vein=False: the threads cross the whole petal"""
        a_all = math.radians(ang)
        d = np.array([math.cos(a_all), math.sin(a_all)])
        nv = np.array([-d[1], d[0]])
        mid = np.array([[x, y], [x + d[0] * length, y + d[1] * length]]) + 0.0
        round_it = np.concatenate(
            [mid, mid + nv * w * 0.6 + nv * bend * length, mid - nv * w * 0.6 + nv * min(0, bend * length)]
        )
        if (q := self.patch(round_it, 0.0016)) is None:
            return
        idx, xx, yy, px = q
        ex, ey = xx - F(x), yy - F(y)
        xs = ex * F(d[0]) + ey * F(d[1])
        t = xs / length
        tc = np.clip(t, 0, 1)
        ys = ex * F(nv[0]) + ey * F(nv[1]) - F(bend * length) * tc * tc
        hu = np.maximum(np.sin(np.pi * tc ** up[0]), 0) ** up[1] * w * up[2]
        hl = np.maximum(np.sin(np.pi * tc ** lo[0]), 0) ** lo[1] * w * lo[2]
        hw = np.where(ys > 0, hu, hl)
        hw = np.maximum(hw, 1e-6)
        sd = np.abs(ys) - hw
        sd = np.maximum(sd, np.maximum(-xs, xs - length))
        cov = np.clip(-sd / px + 0.5, 0, 1)
        r = np.clip(np.abs(ys) / hw, 0, 1)
        sg = np.sign(ys)
        k = float(self.rng.random()) * 50
        co = 1 / math.tan(math.radians(phi))
        p = ((xs - np.abs(ys) * co) if vein else (xs - ys * co)) / pitch + k
        i = np.floor(p) + np.where(vein, sg * 200.0, 0.0)
        f = p - np.floor(p)
        g = 1 - (2 * f - 1) ** 2
        th = rnd(i, k)
        fine = np.clip(pitch / (2.0 * self._pf(px)) - 0.35, 0, 1)
        a = r if vein else (ys / hw + 1) * 0.5
        b = (a - (0.50 + 0.20 * (th - 0.5))) / 0.30
        sheen = np.exp(-b * b)
        dive = ss(0.74, 1.0, r) * 0.9 + (ss(0.16, 0.0, r) * 0.55 if vein else 0.0)
        l_ = nv @ np.array([-0.60, 0.80])
        sn, cs = math.sin(math.radians(phi)), math.cos(math.radians(phi))
        ani = [((cs * d + h_ * sn * nv) @ np.array([0.80, 0.60])) ** 2 - 0.5 for h_ in (1.0, -1.0)]
        # silk is bright where its threads lie across the light
        lay = np.where(sg > 0, ani[0], ani[1] if vein else ani[0]).astype(F)
        u = (
            0.41
            + (0.32 + 0.22 * lay) * sheen
            - 0.33 * dive
            + 0.13 * (th - 0.5)
            + 0.24 * (g - 0.62) * fine
            + sg * l_ * 0.10 * r
            + (tc - 0.45) * 0.22
            + 0.30 * lay
        )
        ds, m_, hs = (hexc(c) for c in pal)
        u = np.clip(u, 0, 1)
        col = np.where(
            (u < 0.42)[..., None],
            ds + (m_ - ds) * (u / 0.42)[..., None],
            m_ + (hs - m_) * ((u - 0.42) / 0.58)[..., None],
        )
        rd = np.sqrt(np.maximum(1 - r * r, 0))
        h = lift * (0.30 + 0.70 * rd) * (0.80 + 0.20 * g * fine)
        self.put(idx, cov, col, h, metal)
        if rim:
            rw, rp = rim
            c2, co2, h2 = self.twist(
                ss=sd - rw * 0.10,
                arr=np.clip(xs, 0, length) + np.where(ys > 0, 0, length * 0.37),
                w=rw,
                pal=rp,
                pitch=rw * 1.5,
                lx=np.where(ys > 0, l_, -l_),
                px=px,
                seed=k,
            )
            self.put(idx, c2, co2, h2 + lift * 0.35, 1.0 if rp in (GOLD, GOLDW) else 0.0)

    def braid(
        self,
        a_all: Callable[[float], tuple[float, float]],
        bs: Callable[[float], tuple[float, float]],
        length: float,
        pal: Thread = GOLD,
        seed: int = 0,
        edge: float = 0.17,
        pitch: float = 0.00175,
        n: int | None = None,
    ) -> None:
        """gold lace between two edge curves a_all(t), bs(t), t = 0..length metres: a cord along each edge, a
        herringbone of thread between them. The light travels slowly along it, there are no blocks"""
        m = n or max(6, int(length / 0.012))
        tt = np.linspace(-0.004, length + 0.004, m)
        a, b = np.array([a_all(t) for t in tt]), np.array([bs(t) for t in tt])
        c = (a + b) / 2
        hw = np.linalg.norm(a - b, axis=1) / 2
        if (q := self.strip(c, float(hw.max()) + 0.0012, 0)) is None:
            return
        idx, s, ts, lc, (rx, ry), px = q
        ws = np.interp(ts, np.linspace(0, 1, m), hw).astype(F)
        x = ts * lc
        r = s / np.maximum(ws, 1e-6)
        w = F(np.median(hw) * 2)
        lx = rx * F(-0.60) + ry * F(0.80)
        cov = np.clip((ws - np.abs(s)) / px + 0.5, 0, 1)
        ew = 1 - 2 * edge
        ar = np.abs(r)
        rib = ar < ew
        cs = r / ew
        p = (x + np.abs(cs) * w * ew * 0.5) / pitch + seed * 1.7
        i = np.floor(p)
        f = p - i
        g = 1 - (2 * f - 1) ** 2
        fine = np.clip(pitch / (2.0 * self._pf(px)) - 0.35, 0, 1)
        bow = np.sqrt(np.maximum(1 - (cs * 0.92) ** 2, 0))
        go = 0.22 * wave(x, 0.16, seed + 0.3)
        n1 = 0.52 * bow + 0.55 * (cs + go) * lx
        u1 = (
            0.24
            + 0.50 * n1
            + 0.38 * (g - 0.60) * fine
            + 0.22 * (rnd(i, seed) - 0.5)
            - 0.45 * ss(0.90, 1.0, np.abs(cs)) * (1 - 0.3 * fine)
            - 0.16 * np.exp(-((cs / 0.10) ** 2)) * fine
        )
        q2 = (ar - ew) / (1 - ew) * 2 - 1
        rd = np.sqrt(np.maximum(1 - q2 * q2, 0))
        p2 = (x * 1.0 + s * 1.1) / (w * edge * 1.5) + 3.1
        f2 = p2 - np.floor(p2)
        g2 = 1 - (2 * f2 - 1) ** 2
        f2n = np.clip(w * edge * 1.5 / (2.0 * self._pf(px)) - 0.35, 0, 1)
        u2 = 0.22 + 0.62 * (0.58 * rd + 0.60 * q2 * np.sign(r) * lx) + 0.36 * (g2 - 0.62) * f2n
        u = np.where(rib, u1, u2) + 0.13 * wave(x, 0.047, seed + 2.2) + 0.07 * wave(x, 0.31, seed + 4.1)
        pl = rib & (rnd(i + 500 * (cs > 0), seed + 3.3) < 0.040)
        # a few strands are flat metal: they flash
        u = np.clip(np.where(pl, u * 0.45 + 0.42 + 0.18 * g * bow, (u - 0.5) * 1.18 + 0.47), 0, 1)
        d, m_, hs = (hexc(k) for k in pal)
        col = np.where((u < 0.5)[..., None], d + (m_ - d) * (u * 2)[..., None], m_ + (hs - m_) * (u * 2 - 1)[..., None])
        h = np.where(
            rib,
            w * 0.10 * (0.55 + 0.45 * bow) * (0.80 + 0.20 * g * fine),
            w * edge * 0.62 * (0.35 + 0.65 * rd) * (0.8 + 0.2 * g2 * f2n),
        )
        self.put(idx, cov, col, h, 1.0)

    @staticmethod
    def _sewpx(
        ss: Floats, arr: Floats, px: F32, on: float, off: float, w: float, k: float = 0.0
    ) -> tuple[Floats, Floats, Floats, Floats, Floats]:
        """top-stitching: ss across the row, arr along. -> cover, tone of the thread, relief, holes, pull"""
        per = on + off
        i = np.floor(arr / per + k)
        f = (arr / per + k - i) * per
        j = (rnd(i, k + 5) - 0.5) * 0.10 * per
        a = np.abs(f + j - on * 0.5) - on * 0.5 + w * 0.5
        d = np.hypot(np.maximum(a, 0), ss)
        cov = np.clip((w * 0.5 - d) / px + 0.5, 0, 1)
        q = np.clip(d / (w * 0.5), 0, 1)
        hole = np.exp(-(((np.abs(f - on * 0.5) - on * 0.5 - off * 0.30) / 0.00040) ** 2) - (ss / 0.00045) ** 2)
        pull = np.exp(-((ss / 0.0011) ** 2))
        return (
            cov,
            (0.55 + 0.45 * np.sqrt(np.maximum(1 - q * q, 0))) * (0.93 + 0.14 * rnd(i, k)),
            w * 0.34 * np.sqrt(np.maximum(1 - q * q, 0)),
            hole,
            pull,
        )

    def sew(
        self,
        p: Way,
        col: str = "#DCC8C0",
        on: float = 0.0023,
        off: float = 0.0010,
        w: float = 0.00052,
        n: int = 10,
        pull: float = 0.05,
        cross: float = 0.07,
    ) -> None:
        """a row of stitches along p"""
        if q := self.strip(p, 0.0065, n):
            self.stitches(q.idx, q.s, q.t * q.length, q.px, col, on, off, w, pull, cross)

    def stitches(
        self,
        idx: Area,
        ss: Floats,
        arr: Floats,
        px: F32,
        col: str,
        on: float,
        off: float,
        w: float,
        pull: float,
        cross: float,
        inn: float | Floats = 1.0,
    ) -> None:
        """a row of stitches on pixels whose distance ss from the row and place arr along it are known; inn: where it is
        worked"""
        k = float(self.rng.random())
        cov, t, h, hole, pl = self._sewpx(ss, arr, px, on, off, w, k)
        fine = np.clip(w / (1.1 * px), 0, 1)
        self.hc[idx] -= 0.00022 * pl * inn
        pk = np.clip(wave(arr, 0.0125, k * 9) * 0.8 + 0.25, 0, 1) * np.exp(-(np.abs(ss / 0.0026) ** 1.5))
        self.tone[idx] = np.clip(self.tone[idx] + (pull * pl + cross * pk + 0.20 * hole * fine) * inn, 0, 1.35)
        self.hc[idx] -= 0.00030 * pk * inn
        self.put(idx, cov * inn, hexc(col) * t[..., None], h)

    def knot(self, x: float, y: float, r: float, pal: Thread = BEAD, metal: float = 1.0) -> None:
        """a bead or french knot"""
        if (found := self.patch([(x, y)], r * 1.4 + 0.0006)) is None:
            return
        idx, xs, ys, px = found
        xs = xs - F(x)
        ys = ys - F(y)
        d = np.hypot(xs, ys)
        q = np.clip(d / r, 0, 1)
        z = np.sqrt(np.maximum(1 - q * q, 0))
        u = np.clip(
            0.10
            + 0.62 * z * 0.75
            + 0.50 * (-0.55 * xs + 0.75 * ys) / r
            + 0.55 * np.exp(-(((xs / r + 0.32) ** 2 + (ys / r - 0.36) ** 2) / 0.05)),
            0,
            1,
        )
        ds, m_, h = (hexc(k) for k in pal)
        col = np.where(
            (u < 0.5)[..., None], ds + (m_ - ds) * (u * 2)[..., None], m_ + (h - m_) * (u * 2 - 1)[..., None]
        )
        self.put(idx, np.clip((r - d) / px + 0.5, 0, 1), col, r * 0.8 * z, metal)

    # ------------------------------------------------------------ out
    def paint(
        self,
        ramp: Ramp,
        light: str,
        ink: str,
        shade: tuple[float, float, float] | None = None,
        ao: float = 0.52,
        cast: float = 0.40,
        sewn: float = 0.75,
    ) -> Floats:
        """-> (H,W,3) picture. ramp [(tone,hex)...] from the lit cloth to its deepest shade; light, ink: colour of a
        crest and of a drawn crease; shade: factor on everything sewn on (the picture for the dark side)"""
        t = np.array([a for a, _ in ramp])
        ks = np.array([hexc(c) for _, c in ramp])
        rgb = [np.interp(self.tone.ravel(), t, ks[:, i]).reshape(self.h, self.width) for i in range(3)]
        cs: Floats = np.stack(rgb, -1).astype(F)
        f = (cs / ks[0]) ** sewn
        cs += (hexc(light) - cs) * self.light[..., None]
        cs += (hexc(ink) - cs) * np.clip(self.ink, 0, 1)[..., None]
        p = float(np.median(self.dy))

        def g(x: Floats, r: float) -> Floats:
            return gaussian_filter(x, (r / p, r / self.dx), mode=("nearest", "wrap" if self.wrap else "nearest"))

        if self.a.any():
            hb = np.minimum(self.hs, 0.0014)
            near = np.clip(g(hb, 0.00085) / 0.00042, 0, 1) * (1 - self.a)
            jx, jy = round(0.00055 / self.dx), round(0.00075 / p)
            hr = np.roll(hb, (jy, jx), (0, 1))
            hr[:jy] = 0
            hr[:, :jx] = hr[:, :jx] if self.wrap else 0
            sh = np.clip(g(hr, 0.00034) / 0.00040, 0, 1) * (1 - self.a)
            cs *= (1 - ao * 0.62 * near - cast * 0.80 * sh)[..., None] ** np.array([0.80, 1.06, 1.10], F)
            e = self.rgb * f * (1.0 if shade is None else np.asarray(shade, F))
            under = np.clip((g(self.hs, 0.0011) - self.hs) / 0.0006, 0, 1)  # what lies lower than the threads beside it
            e = e * (1 - 0.34 * under)[..., None]
            cs = cs * (1 - self.a[..., None]) + e * self.a[..., None]
        return np.clip(cs, 0, 1)

    def height(self, span: float = 0.0045) -> Floats:
        """relief 0..1 for a 16 bit picture: 0.5 = the plain cloth, 1 = +span/2 metres"""
        return np.clip((self.hc * (1 - 0.5 * self.a) + self.hs) / span + 0.5, 0, 1)

def braided(p: str, dark: str, light: str, n: int = 256) -> None:
    """round braided cord, one repeat (u round it, v along .0066 m): eight strands of waxed cotton cross in a
    herring-bone. Writes picture and relief"""
    u = ((np.arange(n) + 0.5) / n)[None, :]
    v = ((np.arange(n) + 0.5) / n)[:, None]
    a = (u * 4 + v * 2) % 1.0
    b = (u * 4 - v * 2) % 1.0
    k = (np.floor(u * 4 + v * 2) + np.floor(u * 4 - v * 2)) % 2

    def f(q: F64) -> F64:
        return np.sqrt(np.maximum(1 - (2 * q - 1) ** 2, 0))

    h = np.where(k < 1, f(a) * (0.55 + 0.45 * np.sin(np.pi * b)), f(b) * (0.55 + 0.45 * np.sin(np.pi * a)))
    c = np.clip(0.30 + 0.78 * h + 0.10 * np.sin(np.where(k < 1, b, a) * TAU * 5) * h, 0, 1.15)[..., None]
    w = np.clip(c, 0, 1)
    save_rgb(p, hexc(dark) * (1 - w) + hexc(light) * w + np.maximum(c - 0.92, 0) * np.array([0.9, 0.75, 0.6]))
    save_h(p[:-4] + "_h.png", 0.5 + h * 0.00055 / 0.0045)

def sources(*files: str) -> str:
    """text of painters: the names of their pictures carry its hash"""
    out = ""
    for f in files:
        with open(f, encoding="utf8") as h:
            out += h.read()
    return out

def _filled(x: F64, y: F64, w: int, h: int) -> F32:
    """mask of a closed polygon, pixel coordinates"""
    from common.drawing import skia

    q = skia.Path()
    _ = q.moveTo(float(x[0]), float(y[0]))
    for a, b in zip(x[1:], y[1:]):
        _ = q.lineTo(float(a), float(b))
    _ = q.close()
    sf = skia.Surface(w, h)
    cv = sf.getCanvas()
    cv.clear(skia.ColorBLACK)
    cv.drawPath(q, skia.Paint(AntiAlias=True, Color=skia.ColorWHITE))
    return (np.asarray(sf.makeImageSnapshot().toarray())[..., 0] / 255.0).astype(F)

def save_rgb(p: str, cs: Floats, alpha: Floats | None = None) -> None:
    """write a picture at once (several builds may run at the same time). alpha: a mask that travels in the alpha
    channel (1 = plain, 0 = metal thread)"""

    x = (np.clip(cs, 0, 1) * 255 + 0.5).astype(np.uint8)
    x = x if alpha is None else np.dstack([x, (np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8)])
    _put(Image.fromarray(x), p, 5)

def save_h(p: str, h: Floats) -> None:
    # 14 bits are enough (0.3 um), the rest would only be noise in the file
    x = ((np.clip(h, 0, 1) * 16383 + 0.5).astype(np.uint16) * 4).astype(np.uint16)
    _put(Image.fromarray(x), p, 6)

def _put(im: Image.Image, p: str, level: int) -> None:
    t = f"{p}.{os.getpid()}.tmp.png"
    im.save(t, compress_level=level)
    try:
        os.replace(t, p)
    except OSError:
        if os.path.exists(t):
            os.remove(t)

IVORY: Final[Ramp] = [
    (0, "#F9EEEA"),
    (0.30, "#EDDAD4"),
    (0.60, "#DCC4BD"),
    (0.90, "#C6ABA4"),
    (1.35, "#A5877F"),
]
# lit side, shaded side
IVORY_S: Final[Ramp] = [
    (0, "#CDB4AF"),
    (0.30, "#C3A8A2"),
    (0.60, "#B49791"),
    (0.90, "#A38580"),
    (1.35, "#84655F"),
]
