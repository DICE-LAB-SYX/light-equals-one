from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
import math
from typing import Final, NamedTuple, final

from char.lib import stitch
from char.modules.top_geo import TAU, gnorm, lengths, ss, unit
from char.modules.top_tex import Fold, Paint
from common.kinds import F64, Ints

import numpy as np


# ------------------------------------------------------------------ what the painter draws
def beside(line: F64, x: F64, y: F64) -> tuple[F64, F64]:
    """points against a path (local metres): signed distance (+ = right of a path that runs down the picture) and place
    0..1 along it, as stitch.Sheet.strip has them"""
    way = np.diff(line, axis=0)
    ls: F64 = np.linalg.norm(way, axis=1) + 1e-12
    e = way / ls[:, None]
    c = np.concatenate([np.zeros(1), np.cumsum(ls)])
    wx, wy = x[:, None] - line[None, :-1, 0], y[:, None] - line[None, :-1, 1]
    t = wx * e[:, 0] + wy * e[:, 1]
    lo, hi = np.zeros(len(ls)), ls.copy()
    lo[0], hi[-1] = -1e9, 1e9
    tc = np.clip(t, lo, hi)
    d = (wx - tc * e[:, 0]) ** 2 + (wy - tc * e[:, 1]) ** 2
    k = d.argmin(1)
    j = np.arange(len(x))
    return np.sign(e[k, 0] * wy[j, k] - e[k, 1] * wx[j, k]) * np.sqrt(d[j, k]), (c[k] + tc[j, k]) / c[-1]

def drape(
    p: Paint,
    u: F64,
    v: F64,
    gain: float = 0.30,
    tall: float = 0.0030,
    narrow: float = 0.0,
    su: float | F64 = 1.0,
    pick: Callable[[Fold], bool] | None = None,
    least: float = 0.0,
) -> F64:
    """height of the painted folds of canvas p at the uv places (u, v): a soft crest on the lit side of the stroke, a
    groove on its shaded side. gain height per width of the fold, tall its limit in metres, narrow leaves out folds
    thinner than that (the net could not carry them), su metres of cloth per metre of canvas across the fold,
    pick tells which folds count, least the width of the narrowest fold"""
    u, v = np.broadcast_arrays(u, v)
    stretch = np.broadcast_to(np.asarray(su, float), u.shape).ravel()
    x, y = u.ravel() * p.ux * p.mx, -(1 - v.ravel()) * p.uy * p.my
    hs = np.zeros(x.shape)
    per = p.ux * p.mx
    for o in p.ops:
        if not isinstance(o, Fold) or o.w < narrow or (pick is not None and not pick(o)):
            continue
        w = max(o.w, least)
        line = stitch.smooth(p.metres(o.path), 8)
        reach = 2.6 * w
        for sh in (-per, 0.0, per) if p.wrap else (0.0,):
            i = np.nonzero(
                (x + sh > line[:, 0].min() - reach)
                & (x + sh < line[:, 0].max() + reach)
                & (y > line[:, 1].min() - reach)
                & (y < line[:, 1].max() + reach)
            )[0]
            if not len(i):
                continue
            s, t = beside(line, x[i] + sh, y[i])
            st = max(o.start, 0.02)
            wide = w * (o.grow + (1 - o.grow) * ss(0, 0.8, t))
            a = o.amp * np.clip(1 - t, 0, 1) ** o.die * ss(1.0, 0.72, t) * ss(-st, 2 * st, t)
            r = s * o.side / wide
            q = np.exp(-(((r + 0.62) / 0.56) ** 2)) - 0.80 * np.exp(-(((r - 0.34) / 0.46) ** 2))
            hs[i] += q * a * np.minimum(gain * wide * stretch[i], tall)
    return hs.reshape(u.shape)

# ------------------------------------------------------------------ trims
class Couched(NamedTuple):
    """a couched cord: its place (distance from an edge), width and height"""

    at: float
    width: float
    height: float

def cord(q: F64, w: float, h: float) -> F64:
    """a round cord of width w and height h on the cloth: height at the distance q from its middle, with a narrow foot
    so that the net has no step to cut"""
    x = np.abs(q) / (w / 2)
    return h * np.sqrt(np.clip(1 - np.clip(x, 0, 1) ** 2.4, 0, 1))

def lip(d: F64, w: float, h: float, soft: float = 0.0008) -> F64:
    """cloth turned over at an edge: height h up to the distance w, then a soft step down"""
    return h * (1 - ss(w - soft, w + soft, d))

# rows across a couched cord: distance from its middle in half widths
ACROSS: Final[tuple[float, ...]] = (-1.25, -0.98, -0.72, -0.36, 0, 0.36, 0.72, 0.98, 1.25)

def bands(q: F64, lines: Sequence[Couched]) -> F64:
    """several couched cords: height at the distance q"""
    h = np.zeros(q.shape)
    for c in lines:
        h = h + cord(q - c.at, c.width, c.height)
    return h

def across(lines: Sequence[Couched]) -> list[float]:
    """the rows that the net needs for these cords"""
    return [c.at + a * c.width / 2 for c in lines for a in ACROSS]

# the double gold line of cape, collar and bib (top_paint.TRIM), seen from the hem
LINES: Final[tuple[Couched, ...]] = (Couched(0.0063, 0.0019, 0.00095), Couched(0.0101, 0.0014, 0.00075))
HEM: Final[float] = 0.0124  # as far as here the hem is turned up
# distances from the hem where the net needs a row
TRIM_ROWS: Final[F64] = np.unique(
    np.round(
        np.array([0, 0.0005, 0.0011, 0.0020, 0.0034, *across(LINES), HEM - 0.0008, HEM, HEM + 0.0008]),
        6,
    )
)

def trimmed(d: F64, on: float | F64 = 1.0) -> F64:
    """relief of a hem with the double gold line at the distance d; on: 0..1 where the line is worked"""
    h = lip(d, HEM, 0.00045) + 0.00035 * np.exp(-(((d - 0.0008) / 0.0009) ** 2))
    return (h + bands(d, LINES)) * on

def isorows(ds: F64, r: F64, at: F64, room: float = 0.80) -> tuple[F64, F64]:
    """per column of a distance grid ds (rows r, falls to 0 at the last row) the row coordinates of the distances at;
    where the cloth is too short for all of them they are drawn together. Returns (len(at), columns) and the factor"""
    k: F64 = np.minimum(1, room * ds[0] / at.max())
    cols: list[F64] = [np.interp(at * k[i], ds[::-1, i], r[::-1]) for i in range(ds.shape[1])]
    return np.stack(cols, 1), k

def columns(ds: F64, u0: F64, u: F64) -> F64:
    """distance grid ds with columns at u0, read at the columns u (straight between two columns, like the painter)"""
    i = np.clip(np.searchsorted(u0, u) - 1, 0, len(u0) - 2)
    f = (u - u0[i]) / (u0[i + 1] - u0[i])
    return ds[:, i] * (1 - f) + ds[:, i + 1] * f

# ------------------------------------------------------------------ sheets
def _border(q: Ints) -> Ints:
    """the values round the edge of a grid"""
    return np.concatenate([q[0, :-1], q[:-1, -1], q[-1, :0:-1], q[:0:-1, 0]])

@final
class Sheet:
    """Closed sheet of cloth round its OUTER face (rows, columns, 3): the border is a half round, the face below may
    have fewer rows and columns because nobody sees it.
    th thickness (number or grid), out +1 when du x dv points outwards, rows / cols: the rows that the lower face keeps
    / every how many columns, r points of the half round, fat how far it bulges (1 = round), top: r for the upper border
    of a closed ring, ns: normals of the outer face.
    Afterwards: verts, faces, uvs (per loop), mats (0 outer and border, 1 below), own the outer point every vertex
    belongs to"""

    def __init__(
        self,
        ps: F64,
        th: float | F64,
        out: int = 1,
        closed: bool = False,
        uv: F64 | None = None,
        rows: Sequence[int] | Ints | None = None,
        cols: int = 1,
        r: int = 3,
        fat: float = 1.0,
        top: int | None = None,
        ns: F64 | None = None,
    ) -> None:
        nv: int = ps.shape[0]
        nu: int = ps.shape[1]
        n = gnorm(ps, closed) * out if ns is None else ns
        thick = np.broadcast_to(np.asarray(th, float), (nv, nu))
        below = ps - n * thick[..., None]
        if uv is None:
            uv = np.stack(np.meshgrid(np.linspace(0, 1, nu + closed), np.linspace(0, 1, nv)), -1)
        rk = np.arange(nv) if rows is None else np.unique(np.clip(rows, 0, nv - 1))
        ck = np.arange(0, nu, cols) if closed else np.unique(np.append(np.arange(0, nu, cols), nu - 1))
        self._uv: F64 = uv
        self._nu: int = nu
        self._n: int = nv * nu
        self._verts: list[F64] = [ps.reshape(-1, 3)]
        self._own: list[Ints] = [np.arange(nv * nu)]
        self._uvs: list[F64] = []
        self._mats: list[int] = []
        self.faces: list[list[int]] = []
        idx = np.arange(nv * nu).reshape(nv, nu)
        self._grid(idx, np.arange(nv), np.arange(nu), closed, out < 0, 0)
        keep = np.ix_(rk, ck)
        sub = self._new(below[keep].reshape(-1, 3), idx[keep].ravel()).reshape(len(rk), len(ck))
        self._grid(sub, rk, ck, closed, out > 0, 1)
        lower = np.full((nv, nu), -1)
        lower[keep] = sub
        jj, ii = np.meshgrid(np.arange(nv), np.arange(nu), indexing="ij")
        # rows and columns of every border, on which side of it the cloth lies (0: all round), points of its half round
        rings: list[tuple[Ints, Ints, int, int]]
        if closed:
            rings = [(jj[-1], ii[-1], 1, r), (jj[0], ii[0], -1, r if top is None else top)]
        else:
            rings = [(_border(jj), _border(ii), 0, r)]
        for j, i, side, k in rings:
            t = unit(np.roll(ps[j, i], -1, 0) - np.roll(ps[j, i], 1, 0))
            e = unit(np.cross(t, n[j, i]))
            # away from the cloth: against the direction to its middle
            q = ps[j - side, i] if side else ps[np.clip(j, 1, nv - 2), np.clip(i, 1, nu - 2)]
            e *= np.sign(((ps[j, i] - q) * e).sum())
            self._round(idx[j, i], lower[j, i], ps[j, i], n[j, i], e, thick[j, i] / 2, k, fat)
        self.verts: F64 = np.concatenate(self._verts)
        self.own: Ints = np.concatenate(self._own)
        self.uvs: F64 = np.concatenate(self._uvs)
        self.mats: Ints = np.array(self._mats)

    def _new(self, vs: F64, own: Ints) -> Ints:
        self._verts.append(vs)
        self._own.append(own)
        self._n += len(vs)
        return np.arange(self._n - len(vs), self._n)

    def _grid(self, idx: Ints, rk: Ints, ck: Ints, closed: bool, flip: bool, mat: int) -> None:
        n = len(ck)
        j, i = np.meshgrid(np.arange(len(rk) - 1), np.arange(n if closed else n - 1), indexing="ij")
        j, i = j.ravel(), i.ravel()
        k = (i + 1) % n
        fs = np.stack([idx[j, i], idx[j, k], idx[j + 1, k], idx[j + 1, i]], 1)
        c0, c1 = ck[i], np.append(ck, self._nu)[i + 1]
        q = np.stack([self._uv[rk[a], b] for a, b in ((j, c0), (j, c1), (j + 1, c1), (j + 1, c0))], 1)
        self.faces += (fs[:, ::-1] if flip else fs).tolist()
        self._uvs.append((q[:, ::-1] if flip else q).reshape(-1, 2))
        self._mats += [mat] * len(fs)

    def _round(self, edge: Ints, low: Ints, ps: F64, ns: F64, e: F64, h: F64, r: int, fat: float) -> None:
        """half round of r points from the outer face over the edge to the points low of the lower face (-1 where it
        has none); e: away from the cloth, h half the thickness"""
        loops = [edge]
        for k in range(1, r + 1):
            f = math.pi * k / (r + 1)
            loops.append(
                self._new(ps + ns * (h * (math.cos(f) - 1))[:, None] + e * (h * fat * math.sin(f))[:, None], edge)
            )
        m = len(edge)
        i = np.arange(m)
        k = (i + 1) % m
        o = np.concatenate(self._verts)
        own = np.concatenate(self._own)
        fs: list[list[int]] = []
        for p, q in pairwise(loops):
            fs += np.stack([p[i], p[k], q[k], q[i]], 1).tolist()
        # the last round goes over to the coarser face below
        g = np.nonzero(low >= 0)[0]
        z = loops[-1]
        for x, y in zip(g.tolist(), [*g[1:].tolist(), int(g[0]) + m]):
            fs.append([*(int(z[q % m]) for q in range(x, y + 1)), int(low[y % m]), int(low[x])])
        c = np.array([o[f[:3]] for f in fs])
        w = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        where = {int(q): j for j, q in enumerate(edge)}
        away = np.array([e[where[int(own[f[0]])]] for f in fs])
        if (w * away).sum() < 0:
            fs = [f[::-1] for f in fs]
        self.faces += fs
        col = own % self._nu
        for f in fs:
            cc = col[f]
            if self._uv.shape[1] > self._nu and cc.max() - cc.min() > self._nu // 2:  # the face that closes the ring
                cc = np.where(cc < self._nu // 2, cc + self._nu, cc)
                cc = np.where(cc > self._nu, cc - self._nu, cc) if cc.max() > self._nu else cc
            self._uvs.append(self._uv[own[f] // self._nu, cc])
        self._mats += [0] * len(fs)

    def rep(self, x: F64) -> F64:
        """a (rows, columns) grid lifted to all vertices"""
        return x.reshape((-1, *x.shape[2:]))[self.own]

    def carried(self, ws: dict[str, F64]) -> dict[str, F64]:
        """weights of the outer points handed on to all vertices"""
        return {b: w[self.own] for b, w in ws.items()}

# ------------------------------------------------------------------ ruffles
def _summed(b: F64) -> F64:
    return np.concatenate([np.zeros(1), np.cumsum(0.5 * (b[1:] + b[:-1]))])

def elastic(om: float, tau: F64, lay: float = 0.0) -> tuple[F64, F64]:
    """one fold of a gathered strip seen from below, drawn like a bent spring: across x 0..1, height y 0 valley .. 1
    crest .. 0 valley at the shares tau of its length; om steepest angle in degrees (over 90 the crest is wider than its
    foot), lay -1..1 lets the crest lean over to one side"""
    t = np.linspace(0, 1, 361)
    a = np.radians(om) * np.sin(TAU * t)
    x, y = _summed(np.cos(a)), _summed(np.sin(a))
    x, y = x / x[-1:], (y - y.min()) / (y.max() - y.min())
    return np.interp(tau, t, x + lay * y**1.5), np.interp(tau, t, y)

def stiffest(rel: float, squash: float = 0.50) -> float:
    """steepest angle of a fold whose height is rel of its width: a shallow one is a gentle wave, it does not turn
    over"""
    om = np.linspace(20, 125, 60)
    t = np.linspace(0, 0.5, 200)
    a = np.radians(om)[:, None] * np.sin(TAU * t)
    n = np.sin(a).mean(1) / (2 * np.cos(a).mean(1))
    return float(np.interp(rel / squash, n, om))

TURNED: Final[float] = 0.1225  # share of a ruffle's length that is turned up (the painted row of stitches)
HEMROWS: Final[F64] = TURNED * np.array((1.6, 1.18, 0.98, 0.80, 0.45, 0.20, 0.07, 0.0))

class Flounce(NamedTuple):
    """a gathered strip: the grid (rows, columns, 3), the phase per column (crests at whole numbers) and the place 0..1
    of every row between the seam and the hem"""

    grid: F64
    phase: F64
    rows: F64

def flounce(
    seam: F64,
    down: F64,
    outward: F64,
    length: F64,
    lam: float,
    seed: int,
    floor: Callable[[F64, F64], tuple[F64, F64]] | None = None,
    off: tuple[float | F64, float | F64] = (0.0, 0.0),
    om: tuple[float, float] = (94, 112),
    om0: float = 48,
    depth: float | F64 = 0.0095,
    drop: float = 0.22,
    nq: int = 10,
    spw: int = 30,
    jit: float = 0.30,
    vary: float = 0.26,
    lvar: float = 0.10,
    lay: float = 0.16,
    sway: float = 0.10,
    puff: float = 0.15,
    base: float = 0.0009,
    rise: tuple[float, float] = (0.12, 1.0),
    ends: float = 1.0,
    closed: bool = False,
) -> Flounce:
    """Gathered strip that hangs from the polyline seam (down, outward: directions, length: per point of it), lam mean
    width of a fold. The cloth stands close at the seam and opens into round pipes, wider and deeper towards the hem;
    every pipe has its own width, depth, length and lean, the hem runs through them as one soft curve.
    floor(x, z) -> points and normals of the cloth it lies on: the strip then follows that instead of hanging straight,
    off metres above it at the seam and at the hem (numbers or arrays along the seam); om, om0 steepest angle of the
    folds at the hem (range) and at the seam; depth height of a crest at the hem (number or array along the seam),
    rise = (share of it at the seam, power of its growth); drop how much lower a crest hangs than a valley (share of the
    length); lay lean of the crests, sway how far they wander sideways; puff swelling below the seam (share of depth);
    base distance of the valleys from the cloth below; ends height of the first and last pipe."""
    m = len(seam)
    ls = lengths(seam)
    whole: float = ls[-1]
    r = np.random.default_rng(seed)
    k = max(3, round(whole / lam))
    if not closed:
        k += 1 - k % 2
    w = 1 + jit * r.uniform(-1, 1, k)
    if not closed:  # a crest sits exactly in the middle
        h = k // 2
        w[h] = 1.12
        for part in (slice(0, h), slice(h + 1, k)):
            w[part] *= (k / 2 - w[h] / 2) / w[part].sum()
    bs = np.concatenate([np.zeros(1), np.cumsum(w)]) / w.sum() * whole
    oh = om[0] + (om[1] - om[0]) * r.permutation((np.arange(k) + 0.5) / k)
    own_depth = (1 + vary * r.uniform(-1, 1, k)) * np.minimum(1, (w * whole / w.sum() / lam) ** 0.5)
    if not closed:
        own_depth[[0, -1]] *= ends
        oh[[0, -1]] *= 0.5 + 0.5 * ends  # and gentler, so that they lie down on the cloth
    own_length = 1 + lvar * r.uniform(-1, 1, k)
    lean = lay * r.choice([-1, 1], k) * r.uniform(0.35, 1, k)
    own_sway = sway * r.uniform(-1, 1, k)
    i = np.repeat(np.arange(k), spw)
    tau: F64 = np.tile(np.arange(spw) / spw, k)
    if not closed:
        lean[[0, -1]] = own_sway[[0, -1]] = 0
        i, tau = np.append(i, k - 1), np.append(tau, 1.0)

    def blend(a: F64) -> F64:
        """between two crests all of this changes softly"""
        if closed:
            return np.interp(i + tau, np.arange(-1, k + 1) + 0.5, np.concatenate([a[-1:], a, a[:1]]))
        return np.interp(i + tau, np.arange(k) + 0.5, a)

    dp, ll, sw = blend(own_depth), blend(own_length), blend(own_sway)
    d_, o_ = unit(down), unit(outward)
    deep = np.broadcast_to(np.asarray(depth, float), (m,))

    def f1(x: F64, s: F64) -> F64:
        return np.interp(s, ls, x)

    def f3(x: F64, s: F64) -> F64:
        return np.stack([f1(x[:, j], s) for j in range(3)], -1)

    qs = np.concatenate([np.linspace(0, 1 - float(HEMROWS[0]), nq)[:-1], 1 - HEMROWS])
    grid: list[F64] = []
    lw = np.diff(bs)[i]
    for q in qs:
        x, y = np.zeros(len(tau)), np.zeros(len(tau))
        share = rise[0] + (1 - rise[0]) * q ** rise[1]
        dm = f1(deep, (bs[1:] + bs[:-1]) / 2) * own_depth / np.diff(bs) * share
        for j in range(k):
            c = i == j
            x[c], y[c] = elastic(min(om0 + (oh[j] - om0) * q**0.7, stiffest(dm[j])), tau[c], lean[j] * q)
        s = bs[i] + lw * x + sw * lw * q**1.5 * ss(0, 1, y)
        s = (s % whole) if closed else np.clip(s, 0, whole)
        go = share * f1(deep, s)
        p = f3(seam, s) + unit(f3(d_, s)) * (f1(length, s) * ll * q * (1 + drop * (y - 0.45) * q))[:, None]
        n = unit(f3(o_, s))
        up = base + dp * go * y + puff * f1(deep, s) * math.sin(math.pi * min(1, q * 1.25)) * (0.4 + 0.6 * y)
        if floor:
            p, n = floor(p[:, 0], p[:, 2])
            a, b = (f1(np.broadcast_to(np.asarray(o, float), (m,)), s) for o in off)
            up = up + a + (b - a) * q
        grid.append(p + n * up[:, None])
    return Flounce(np.stack(grid), i + tau + 0.5, qs)

def hemmed(f: Flounce, out: int, closed: bool = False, h: float = 0.00055) -> tuple[F64, F64]:
    """turned-up hem of a ruffle: from the painted stitches on the cloth is double, with a soft step, and its edge
    is a small roll. Returns the grid and the normals it had before"""
    n = gnorm(f.grid, closed) * out
    q = 1 - f.rows
    k = h * (1 - ss(0.84, 1.14, q / TURNED)) + 0.5 * h * np.exp(-(((q / TURNED - 0.16) / 0.16) ** 2))
    return f.grid + n * k[:, None, None], n
