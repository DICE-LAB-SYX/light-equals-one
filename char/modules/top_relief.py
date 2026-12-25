from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
import math
from typing import Final, NamedTuple, final

from char.lib import raise_psd, stitch
from char.modules.top_geo import TAU, gnorm, lengths, sheet_faces, ss, unit
from char.modules.top_tex import Flower, Fold, Paint
from common.kinds import F64, Ints

import numpy as np
from scipy.interpolate import RectBivariateSpline


# ------------------------------------------------------------------ painted folds
@dataclass(slots=True, frozen=True)
class Crease:
    """a fold that is not painted: it is worked in the net alone, with the numbers of a painted one (see top_tex.Fold)"""

    path: Sequence[tuple[float, float]]
    w: float
    side: int
    amp: float
    grow: float
    die: float
    start: float

def along(path: F64, x: F64, y: F64, reach: float) -> tuple[Ints, F64, F64]:
    """points beside a path that runs down the picture (y down): index of the points nearer than reach, signed distance
    (+ = right), place 0..1 along the path (below 0 and above 1 beyond its ends)"""
    i = np.nonzero(
        (x > path[:, 0].min() - reach)
        & (x < path[:, 0].max() + reach)
        & (y > path[:, 1].min() - reach)
        & (y < path[:, 1].max() + reach)
    )[0]
    if not len(i):
        return i, np.zeros(0), np.zeros(0)
    e = np.diff(path, axis=0)
    ls: F64 = np.linalg.norm(e, axis=1) + 1e-12
    e = e / ls[:, None]
    c = np.concatenate([np.zeros(1), np.cumsum(ls)])
    dx, dy = x[i, None] - path[None, :-1, 0], y[i, None] - path[None, :-1, 1]
    t = dx * e[:, 0] + dy * e[:, 1]
    lo, hi = np.zeros(len(ls)), ls.copy()
    lo[0], hi[-1] = -1e9, 1e9
    tc = np.clip(t, lo, hi)
    ex, ey = dx - tc * e[:, 0], dy - tc * e[:, 1]
    d = np.hypot(ex, ey)
    k = d.argmin(1)
    r = np.arange(len(i))
    s = np.sign(e[k, 1] * dx[r, k] - e[k, 0] * dy[r, k]) * d[r, k]
    m = d[r, k] < reach
    return i[m], s[m], ((c[k] + tc[r, k]) / c[-1])[m]

def crease(p: Paint, fold: Fold | Crease, x: F64, y: F64, per: float | None = None, wmin: float = 0.0) -> F64:
    """relief of one fold of the painting p at the points x, y (metres of the picture, y down): a rounded ridge on the
    lit side of the line falls into a valley on the shaded side, about +.5 .. -.8. per: width of a picture whose left
    and right edges meet, wmin width of the narrowest fold"""
    w, start = fold.w, fold.start
    path = stitch.smooth(np.asarray(fold.path, float) * np.array([p.mx, p.my]), 10)
    hs = np.zeros(len(x))
    for o in (0.0,) if per is None else (-per, 0.0, per):
        i, s, t = along(path + np.array([o, 0]), x, y, 2.3 * max(w, w * fold.grow, wmin))
        if not len(i):
            continue
        a = np.clip(1 - np.clip(t, 0, 1), 0, 1) ** fold.die * ss(1.0, 0.72, t)
        a = a * (ss(0, 2 * start, t) if start >= 0.04 else ss(-max(start, 0.06), 0.0, t))
        g = fold.grow + (1 - fold.grow) * ss(0, 0.8, t)
        r = s * fold.side / np.maximum(w * g, wmin)
        h = 0.50 * np.exp(-(((r + 0.62) / 0.50) ** 2)) - 0.80 * np.exp(-(((r - 0.26) / 0.44) ** 2))
        hs[i] += a * np.sqrt(g) * h
    return hs * min(fold.amp, 1.0)

def relief(
    p: Paint, x: F64, y: F64, depth: Callable[[int, Fold], float], per: float | None = None, wmin: float = 0.0
) -> F64:
    """relief in metres of all folds drawn on p. depth(n, fold) -> metres for the n-th fold (0 leaves it out)"""
    xs, ys = np.ravel(x), np.ravel(y)
    hs = np.zeros(len(xs))
    for n, fold in enumerate(o for o in p.ops if isinstance(o, Fold)):
        if d := depth(n, fold):
            hs += d * crease(p, fold, xs, ys, per, wmin)
    return hs.reshape(x.shape)

def ridge(d: F64, d0: float, w: float) -> F64:
    """a soft bead of width w at distance d0 from an edge, 0..1"""
    return np.cos(np.clip((d - d0) / w, -0.5, 0.5) * math.pi) ** 1.2

# ------------------------------------------------------------------ nets
def outward(vs: F64, fs: Sequence[tuple[int, ...]], us: F64) -> tuple[F64, list[tuple[int, ...]], F64]:
    """tube(), ringlet() of top_geo wind their faces inwards: the same piece with its faces turned round"""
    o = np.cumsum([0, *(len(f) for f in fs)]).tolist()
    return vs, [f[::-1] for f in fs], np.concatenate([us[a:b][::-1] for a, b in pairwise(o)])

@final
class Net:
    """a finished net as a surface: at(u, v, o) = the point that lies o metres over the net where its texture
    coordinates are (u, v). u: per column, v: rows x columns, falling from row to row"""

    def __init__(self, points: F64, normals: F64, u: F64, v: F64) -> None:
        self.points: F64 = points
        self.normals: F64 = normals
        self.u: F64 = u
        self.v: F64 = v

    def grid(self, u: F64, v: F64) -> tuple[F64, F64]:
        """row and column (with fractions) of texture coordinates"""
        us, vs = (np.ravel(a) for a in np.broadcast_arrays(u, v))
        c: F64 = np.interp(us, self.u, np.arange(len(self.u)))
        i = np.clip(c.astype(int), 0, len(self.u) - 2)
        f = c - i
        r = np.empty(len(c))
        n = np.arange(len(self.v))
        for k in range(len(c)):
            r[k] = np.interp(-vs[k], -(self.v[:, i[k]] * (1 - f[k]) + self.v[:, i[k] + 1] * f[k]), n)
        return r, c

    def lift(self, a: F64, r: F64, c: F64) -> F64:
        """a field over the net (rows, columns, ...) read at rows and columns with fractions"""
        i, j = np.clip(r.astype(int), 0, a.shape[0] - 2), np.clip(c.astype(int), 0, a.shape[1] - 2)
        rest = [1] * (a.ndim - 2)
        f, g = (r - i).reshape(-1, *rest), (c - j).reshape(-1, *rest)
        return (a[i, j] * (1 - g) + a[i, j + 1] * g) * (1 - f) + (a[i + 1, j] * (1 - g) + a[i + 1, j + 1] * g) * f

    def at(self, u: F64, v: F64, o: float | F64 = 0.0) -> tuple[F64, F64]:
        """-> points, normals"""
        r, c = self.grid(u, v)
        n = unit(self.lift(self.normals, r, c))
        return self.lift(self.points, r, c) + n * np.broadcast_to(np.asarray(o, float), (len(r),))[:, None], n

def loop(nv: int, nu: int, cu: bool) -> list[Ints]:
    """closed rows of (row, column) round the edge of a net, in the sense of its faces; closed nets have two"""
    if cu:
        c = np.arange(nu + 1)
        return [np.stack([np.full(nu + 1, 0), c], 1), np.stack([np.full(nu + 1, nv - 1), c[::-1]], 1)]
    r, c = np.arange(nv), np.arange(nu)
    return [
        np.concatenate(
            [
                np.stack([np.full(nu, 0), c], 1)[:-1],
                np.stack([r, np.full(nv, nu - 1)], 1)[:-1],
                np.stack([np.full(nu, nv - 1), c[::-1]], 1)[:-1],
                np.stack([r[::-1], np.full(nv, 0)], 1),
            ]
        )
    ]

class Cloth(NamedTuple):
    """vertices, faces, uv per loop, face material (0 outer, 1 lining, 2 edge) and rep(x), which lifts a (rows, columns)
    field to the vertices"""

    v: F64
    f: list[list[int]]
    u: F64
    m: Ints
    rep: Callable[[F64], F64]

    @property
    def lining(self) -> Ints:
        """material per face: 1 inside, 0 outside and on the edge"""
        return (self.m == 1) * 1

def _edge_way(ps: F64, j: Ints, i: Ints, cu: bool) -> F64:
    """direction away from the cloth at the points (j, i) of its edge"""
    nv, nu = len(ps), ps.shape[1]
    e = np.zeros((len(j), 3))
    for m, a, b in ((j == 0, 0, 1), (j == nv - 1, nv - 1, nv - 2)):
        e[m] += unit(ps[a, i[m]] - ps[b, i[m]])
    if not cu:
        for m, a, b in ((i == 0, 0, 1), (i == nu - 1, nu - 1, nu - 2)):
            e[m] += unit(ps[j[m], a] - ps[j[m], b])
    return e

def cloth(
    ps: F64,
    th: float | F64,
    out: int = 1,
    cu: bool = False,
    uv: F64 | None = None,
    ns: F64 | None = None,
    up: float | F64 = 0.0,
    c: int = 2,
    ring: Sequence[float] = (40, 90, 140),
) -> Cloth:
    """Closed piece of cloth with rounded edges. ps (rows, columns, 3) outer face, ns its normals, th thickness, up:
    relief added to the outer face alone, c: the lining has only every c-th row and column (rows-1 and columns must
    divide), ring: angles of the rows round the edge, uv (rows, columns, 2), one column more when cu"""
    nv: int = ps.shape[0]
    nu: int = ps.shape[1]
    n = gnorm(ps, cu) * out if ns is None else ns
    outer = ps + n * np.broadcast_to(np.asarray(up, float), (nv, nu))[..., None]
    inner = ps - n * np.broadcast_to(np.asarray(th, float), (nv, nu))[..., None]
    if uv is None:
        a, b = np.meshgrid(np.linspace(0, 1, nu + cu), np.linspace(0, 1, nv))
        uv = np.stack([a, b], -1)
    assert (nv - 1) % c == 0, (nv, c)
    assert (nu if cu else nu - 1) % c == 0, (nu, c)
    idx = np.arange(nv * nu).reshape(nv, nu)
    low = np.full((nv, nu), -1)
    low[::c, ::c] = nv * nu + np.arange(low[::c, ::c].size).reshape(low[::c, ::c].shape)
    vs = [outer.reshape(-1, 3), inner[::c, ::c].reshape(-1, 3)]
    src = [idx.ravel(), idx[::c, ::c].ravel()]
    count = sum(map(len, vs))
    fo, io = sheet_faces(nv, nu, cu, out < 0)
    fi, ii = sheet_faces((nv - 1) // c + 1, nu // c if cu else (nu - 1) // c + 1, cu, out > 0)
    fs: list[list[int]] = [*fo.tolist(), *(fi + nv * nu).tolist()]
    us = [uv[io[..., 0], io[..., 1]].reshape(-1, 2), uv[ii[..., 0] * c, ii[..., 1] * c].reshape(-1, 2)]
    ms: list[Ints] = [np.zeros(len(fo), int), np.ones(len(fi), int)]
    turn = 1 if out > 0 else -1
    for es in loop(nv, nu, cu):
        k = len(es) - 1  # the last point is the first one again
        j, i = es[:-1, 0], es[:-1, 1] % nu
        a, b = outer[j, i], inner[j, i]
        e = _edge_way(ps, j, i, cu)
        e = unit(e - unit(a - b) * (e * unit(a - b)).sum(1)[:, None])
        q, h = (a + b) / 2, (a - b) / 2
        r = np.linalg.norm(h, axis=1)[:, None]
        rounds = [idx[j, i]]
        for g in ring:
            vs.append(q + h * math.cos(math.radians(g)) + e * r * math.sin(math.radians(g)))
            src.append(idx[j, i])
            rounds.append(count + np.arange(k))
            count += k
        d = np.arange(k)
        d2 = (d + 1) % k
        u0, u1 = uv[es[:-1, 0], es[:-1, 1]], uv[es[1:, 0], es[1:, 1]]
        for x, y in pairwise(rounds):
            fs += np.stack([x[d2], x[d], y[d], y[d2]], 1)[:, ::turn].tolist()
            us.append(np.stack([u1, u0, u0, u1], 1)[:, ::turn].reshape(-1, 2))
            ms.append(np.full(k, 2))
        last: list[int] = rounds[-1].tolist()
        below: list[int] = low[j, i].tolist()
        for s in range(0, k, c):
            at = [(s + g) % k for g in range(c + 1)]
            f = [*(last[g] for g in at[::-1]), below[at[0]], below[at[-1]]]
            t = [uv[es[s + g, 0], es[s + g, 1]] for g in range(c + 1)][::-1]
            t = [*t, t[-1], t[0]]
            fs.append(f[::turn])
            us.append(np.array(t[::turn]))
        ms.append(np.full(k // c, 2))
    own = np.concatenate(src)

    def rep(x: F64) -> F64:
        return x.reshape(nv * nu, -1)[own].squeeze()

    return Cloth(np.concatenate(vs), fs, np.concatenate(us), np.concatenate(ms), rep)

# ------------------------------------------------------------------ trims
class EdgeCord(NamedTuple):
    """a couched cord: distance of its middle from the edge, width"""

    at: float
    width: float

def cord(c: EdgeCord) -> F64:
    """rows for a couched cord, from the far side to the edge. It is worked in the net itself: a cord of its own would
    have its own ink hull inside the cloth, where the shadow ray of toon.py jumps over the cloth together with the
    hull"""
    return c.at + c.width * np.array([0.60, 0.46, 0.20, -0.20, -0.46, -0.60])

def beads(d: F64, cords: Sequence[EdgeCord]) -> F64:
    """height in metres of these cords at the distance d from the edge; each presses a groove into the cloth on both
    sides"""
    h = np.zeros(d.shape)
    for c in cords:
        x = np.abs(d - c.at) / c.width
        h = h + 0.48 * c.width * np.where(x < 0.5, np.sqrt(np.maximum(1 - 4 * x * x, 0)), -0.16 * (x < 0.64))
    return h

def ink(d: F64, cords: Sequence[EdgeCord]) -> F64:
    """share of the ink line on a cloth with couched cords: none on them, or each gets a brown shadow of its own"""
    on = np.zeros(d.shape)
    for c in cords:
        on = on + ss(2.2, 0.9, np.abs(d - c.at) / c.width)
    return 1 - on.clip(0, 1)

# ------------------------------------------------------------------ embroidery
class Pad(NamedTuple):
    """a padded piece of embroidery: vertices, faces, uv per loop and the texture place of every vertex"""

    points: F64
    faces: list[list[int]]
    uvs: F64
    u: F64
    v: F64

def _cells(a: F64) -> F64:
    """mean of the four corners of every cell"""
    return (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:]) / 4

def _petal(net: Net, u: F64, v: F64, h: F64, sink: float) -> Pad:
    """one petal: u, v texture places of its grid (rows, columns), h its height over the cloth, 0 at the rim"""
    n: int = h.shape[0]
    m: int = h.shape[1]
    o = np.where(h <= 0, -sink, h)
    for _ in range(4):  # no fold of the cloth may come up between the points of the pad
        ps, _n = net.at(u, v, o.ravel())
        qs, ns = net.at(_cells(u), _cells(v))
        g = ((_cells(ps.reshape(n, m, 3)).reshape(-1, 3) - qs) * ns).sum(1).reshape(n - 1, m - 1)
        g = np.maximum(np.where(_cells(np.where(h > 0, 1.0, 0.0)) > 0.99, 0.00030, -0.00012) - g, 0)
        up = np.zeros_like(o)
        for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
            part = up[a : a + n - 1, b : b + m - 1]
            _ = np.maximum(part, g, out=part)
        o = o + np.where(h > 0, up, 0)
    ps, _n = net.at(u, v, o.ravel())
    faces, i = sheet_faces(n, m, flip=True)
    # the underside follows the cloth too: along the middle it lies a little deeper
    c = m // 2
    ps = np.concatenate([ps, net.at(u[:, c], v[:, c], -sink - 0.0002)[0]])
    idx = np.concatenate([np.arange(n * m).reshape(n, m), n * m + np.arange(n)[:, None]], 1)
    uv = np.concatenate([np.stack([u, v], -1), np.stack([u[:, c], v[:, c]], -1)[:, None]], 1)
    fs: list[list[int]] = faces.tolist()
    us = [uv[i[..., 0], i[..., 1]].reshape(-1, 2)]
    # rows and columns of the faces below: both tips, then two along every row
    under = [([0] * (m + 1), [*range(m), m]), ([n - 1] * (m + 1), [*reversed(range(m)), m])]
    for k in range(n - 1):
        under += [([k, k, k + 1, k + 1], [0, m, m, 0]), ([k, k, k + 1, k + 1], [m, m - 1, m - 1, m])]
    for a, b in under:
        fs.append(idx[a, b].tolist())
        us.append(uv[a, b])
    return Pad(
        points=ps,
        faces=fs,
        uvs=np.concatenate(us),
        u=np.concatenate([u.ravel(), u[:, c]]),
        v=np.concatenate([v.ravel(), v[:, c]]),
    )

# the corded eye of the sun, from the outside to the middle: radius (share of the sun) and height (share of the lift)
EYE_R: Final[F64] = np.array([0.285, 0.268, 0.235, 0.202, 0.187, 0.165, 0.143, 0.130, 0.100, 0.072, 0.050, 0.026])
EYE_H: Final[F64] = np.array([-0.33, 0.60, 1.10, 0.60, 0.35, 0.85, 0.35, 0.35, 0.85, 0.40, 1.00, 1.35])

def sunburst(net: Net, p: Paint, sun: Flower, lift: float = 0.00075, sink: float = 0.00025, seg: int = 26) -> list[Pad]:
    """the embroidered sun that is drawn on p, padded: its petals and a corded eye that lie on the net"""
    r, petals = sun.r, sun.petals
    rng = np.random.default_rng(sun.seed)
    (a, b), (d, e) = sun.mat
    mx = np.array([[p.mx * a, -p.mx * b], [-p.my * d, p.my * e]])
    middle = np.array([sun.c[0] * p.mx, -sun.c[1] * p.my])

    def tex(x: F64, y: F64) -> tuple[F64, F64]:
        q = middle + np.stack([x, y], -1) @ mx.T
        return q[..., 0] / (p.mx * p.ux), 1 + q[..., 1] / (p.my * p.uy)

    out: list[Pad] = []
    s = np.array([-1, -0.80, -0.42, 0, 0.42, 0.80, 1])
    hs = np.array([0, 0.80, 1.0, 0.86, 1.0, 0.80, 0])
    t = np.array([0.004, 0.022, 0.065, *np.linspace(0.145, 0.87, 6), 0.935, 0.975, 0.995])  # round tips
    for k in range(petals):
        a = math.pi / 2 - TAU * k / petals - sun.rot
        ls = r * 0.655 * (1 + 0.045 * rng.normal())
        _ = rng.integers(3)  # the painter takes the thread of the petal here
        b = 0.05 * rng.normal()
        way, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        hw = np.sin(np.pi * t**1.30) ** 0.72 * r * 0.250 * 0.5
        x = way * (r * 0.345 + t * ls)[:, None, None] + n * ((b * ls * t * t)[:, None] + hw[:, None] * s)[..., None]
        h = np.minimum(1, np.minimum(t, 1 - t) / 0.14)[:, None] ** 0.6 * hs * lift
        h[[0, -1]] = 0
        out.append(_petal(net, *tex(x[..., 0], x[..., 1]), h, sink))
    h = EYE_H * lift
    a = np.arange(seg) * TAU / seg
    u, v = tex(EYE_R[:, None] * r * np.cos(a), EYE_R[:, None] * r * np.sin(a))
    u0, v0 = tex(np.zeros(1), np.zeros(1))
    ps = np.concatenate([net.at(u, v, np.repeat(h, seg))[0], net.at(u0, v0, 1.5 * lift)[0], net.at(u0, v0, -sink)[0]])
    m = len(EYE_R)
    faces, i = sheet_faces(m, seg, True)
    uv = np.concatenate([np.stack([u, v], -1)] * 2, 1)
    us = [uv[i[..., 0], i[..., 1]].reshape(-1, 2)]
    fs: list[list[int]] = faces.tolist()
    pole = np.array([u0[0], v0[0]])
    for k in range(seg):
        fs += [[(m - 1) * seg + k, (m - 1) * seg + (k + 1) % seg, m * seg], [(k + 1) % seg, k, m * seg + 1]]
        us += [np.array([uv[-1, k], uv[-1, k + 1], pole]), np.array([uv[0, k + 1], uv[0, k], pole])]
    out.append(
        Pad(
            points=ps,
            faces=fs,
            uvs=np.concatenate(us),
            u=np.concatenate([u.ravel(), u0, u0]),
            v=np.concatenate([v.ravel(), v0, v0]),
        )
    )
    return out

# ------------------------------------------------------------------ ruffles
# place 0..1 on a strip -> (down, out) in lengths of the strip
type Profile = Callable[[F64], tuple[F64, F64]]

def straight(q: F64) -> tuple[F64, F64]:
    return q, 0 * q

def gathers(
    seam: F64,
    down: F64,
    out: F64,
    length: float | F64,
    n: int,
    seed: int,
    depth: float | F64,
    v: F64,
    prof: Profile = straight,
    om: tuple[float, float] = (62, 102),
    om0: float = 35,
    spw: int = 24,
    closed: bool = False,
    jit: float = 0.36,
    vary: float = 0.35,
    lvar: float = 0.06,
    drop: float = 0.10,
    skew: float = 0.14,
    sway: float = 0.12,
    nip: float = 0.0005,
    nips: int = 3,
    seat: float = 0.12,
    bow: float = 1.0,
) -> tuple[F64, F64]:
    """Gathered ruffle on the polyline seam (down, out: directions, length: per point or one): n folds of different
    width, depth and roundness; from the small tucks at the seam they open into S-curves (om: steepest angle of the hem
    line, over 90 the fold leans over its neighbour). v: place 0..1 of every row.
    prof: section of the strip. seat: share of the depth that is there at the seam, sway: how far the folds run aside.
    Returns the grid and the phase per column (crests at integers)"""
    m = len(seam)
    ls = lengths(seam)
    whole: float = ls[-1]
    r = np.random.default_rng(seed)
    w: F64 = np.exp(jit * r.uniform(-1.25, 1, n))
    bs = np.concatenate([np.zeros(1), np.cumsum(w)]) / w.sum() * whole
    oh = om[0] + (om[1] - om[0]) * r.permutation((np.arange(n) + 0.5) / n)
    own_depth = depth * (w / w.mean()) ** 0.6 * (1 + vary * r.uniform(-1, 0.8, n))
    own_length = 1 + lvar * r.uniform(-1, 1, n)
    sk = skew * r.uniform(-1, 1, n)
    own_nip = r.uniform(0.35, 1.2, n)
    sb = sway * r.uniform(-1, 1, n + 1) * whole / n
    i = np.repeat(np.arange(n), spw)
    tau: F64 = np.tile(np.arange(spw) / spw, n)
    if closed:
        sb[-1] = sb[0]
    else:
        sb[[0, -1]] = 0
        i, tau = np.append(i, n - 1), np.append(tau, 1.0)

    def blend(a: F64) -> F64:
        ends = [a[-1:], a, a[:1]] if closed else [a[:1], a, a[-1:]]
        return np.interp(i + tau - 0.5, np.arange(-1, n + 1), np.concatenate(ends))

    dp, ll, na = blend(own_depth), blend(own_length), blend(own_nip)
    long = np.broadcast_to(np.asarray(length, float), (m,))
    d_, o_ = unit(down), unit(out)

    def f3(x: F64, s: F64) -> F64:
        return np.stack([np.interp(s, ls, x[:, j]) for j in range(3)], -1)

    grid: list[F64] = []
    t = np.linspace(0, 1, 241)
    for q in v:
        xs, ys = np.zeros(len(tau)), np.zeros(len(tau))
        for j in range(n):
            a = math.radians(om0 + (oh[j] - om0) * q**0.8) * np.sin(TAU * t)
            x = np.concatenate([np.zeros(1), np.cumsum(0.5 * (np.cos(a[1:]) + np.cos(a[:-1])))])
            y = np.concatenate([np.zeros(1), np.cumsum(0.5 * (np.sin(a[1:]) + np.sin(a[:-1])))])
            c = i == j
            xs[c], ys[c] = np.interp(tau[c], t, x / x[-1]), np.interp(tau[c], t, (y - y.min()) / np.ptp(y))
        b = bs + sb * q
        s: F64 = b[i] + (b[i + 1] - b[i]) * (xs + sk[i] * (ys - 0.5) * q * np.sin(np.pi * xs.clip(0, 1)))
        s = s % whole if closed else s.clip(0, whole)
        e = 1e-3
        (a0, r0), (a1, r1) = prof(np.array(max(q - e, 0.0))), prof(np.array(min(q + e, 1.0)))
        k = math.hypot(a1 - a0, r1 - r0)
        ca, sa = (a1 - a0) / k, (r1 - r0) / k
        dn, on = unit(f3(d_, s)), unit(f3(o_, s))
        a, o = prof(np.array(q))
        ln = np.interp(s, ls, long)
        y = dp * (seat + (1 - seat) * q**bow) * ys
        y = y + nip * na * np.cos(TAU * nips * tau) * (ss(0.03, 0.18, q) - ss(0.18, 0.50, q))
        z = drop * (ys - 0.45) * q * q
        grid.append(
            f3(seam, s)
            + dn * (ln * ll * (a + z * ca) - y * sa)[:, None]
            + on * (ln * ll * (o + z * sa) + y * ca)[:, None]
        )
    return np.stack(grid), i + tau + 0.5

class HemRows(NamedTuple):
    """rows of a ruffle with a turned hem: their places 0..1, relief 0..1 of the hem and of its line of stitches"""

    v: F64
    hem: F64
    line: F64

def hem_rows(length: float, edge: float, line: float, n: int, scale: float = 1.0) -> HemRows:
    """rows of a ruffle whose turned hem (edge) and row of stitches (line, both metres from the hem as they are painted)
    stand up. An odd number of rows"""
    e, s = edge * scale / length, line * scale / length
    q = min(0.0009, line * scale * 0.16) / length
    v = np.array(
        [
            *(np.linspace(0, 1, n) ** 1.15 * (1 - s - 2.2 * q)),
            1 - s - q,
            1 - s,
            1 - s + q,
            1 - (s + e) / 2,
            1 - e - 0.5 * q,
            1 - e + 0.7 * q,
            1 - e * 0.5,
            1.0,
        ]
    )
    k = len(v)
    h, b = np.zeros(k), np.zeros(k)
    h[-3:] = (1.0, 1.0, 0.55)
    b[n : n + 3] = (0.55, 1.0, 0.55)
    if k % 2 == 0:
        v, h, b = (np.insert(a, 1, (a[0] + a[1]) / 2) for a in (v, h, b))
    return HemRows(v, h, b)

# ------------------------------------------------------------------ shapes of the raised arm
@final
class Before:
    """the net a part had when the shapes of the raised arm were fitted to it (rows a x columns b, outer layer first):
    carries fields from it to the new points that lie at (u, v) = (column, row) in the same parameters"""

    def __init__(self, part: str, a: F64, b: F64, u: F64, v: F64, cu: bool = False) -> None:
        self.old: F64 = np.load(raise_psd.REST)[part] * 1e-5
        self.a: F64 = a
        self.b: F64 = b
        self.u: F64 = u
        self.v: F64 = v
        self.cu: bool = cu

    def __call__(self, shape: F64, /) -> F64:
        b = self.b
        g = shape[: len(self.a) * len(b)].reshape(len(self.a), len(b), 3)
        if self.cu:
            g = np.concatenate([g[:, -4:], g, g[:, :4]], 1)
            b = np.concatenate([b[-4:] - TAU, b, b[:4] + TAU])
        return np.stack(
            [RectBivariateSpline(self.a, b, g[..., k], kx=3, ky=3, s=0).ev(self.v, self.u) for k in range(3)], -1
        )
