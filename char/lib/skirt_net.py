from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
import math
from typing import Final, Literal, NamedTuple, Protocol, final, override

from char.lib import stitch
from char.lib.stitch import GOLD, SILK, Thread, Way, ss
from char.tex.skirt import skirt_paint
from common.kinds import F64, Bools, Ints

import numpy as np

# a value for every place (u, v) of a sheet: u metres along its hem, v metres up from it
type Field = Callable[[F64, F64], F64]

RIM: Final[float] = 0.0011  # half the thickness of a turned hem: the outermost row lies that far above the cloth's end

class Drapery(Protocol):
    """What a net asks of its cloth (skirt.Cloth): number of keys, key coordinate and place u of the columns, length
    from the hem to the top at u, points with angle and height at (u, v)."""

    nk: int
    q: F64
    hem_arc: F64

    def height(self, u: float) -> float: ...
    def place(self, u: F64, v: F64) -> tuple[F64, F64, F64]: ...

def lerp(a: float | F64, b: float | F64, t: F64) -> F64:
    return a + (b - a) * t

def unit(v: F64) -> F64:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

def normals(ps: F64, ring: bool = False) -> F64:
    a: F64 = (np.roll(ps, -1, 0) - np.roll(ps, 1, 0)) if ring else np.gradient(ps, axis=0)
    return unit(np.cross(np.gradient(ps, axis=1), a))

# ---------------------------------------------------------------- profiles of what is sewn on
def cord(x: F64, x0: float, w: float, h: float) -> F64:
    """couched cord of width w on the line x0"""
    return h * (1 - ss(0.22, 0.66, np.abs(x - x0) / w))

def tape(x: F64, a: float, b: float, h: float, s: float = 0.0004) -> F64:
    """band between a and b, a little fuller in its middle"""
    m = np.clip((x - (a + b) / 2) / ((b - a) / 2), -1, 1)
    return h * ss(a - s, a + s, x) * (1 - ss(b - s, b + s, x)) * (1 + 0.22 * (1 - m * m))

def cord_rows(x0: float, w: float) -> list[float]:
    return [x0 - 0.66 * w, x0 - 0.30 * w, x0 + 0.30 * w, x0 + 0.66 * w]

def tape_rows(a: float, b: float, s: float = 0.0004, by: float = 0.0009) -> list[float]:
    """rows for a band; beside each of its two steps runs one more row at the distance `by`: it keeps the step crisp"""
    k = [a - s - by, a - s, a + s, a + s + by] if a > 0.001 else [(a + b) / 2]
    return [*k, b - s - by, b - s, b + s, b + s + by]

# ---------------------------------------------------------------- where the net runs
class Border(NamedTuple):
    """An edge of a sheet with the columns that keep their true distance from it: its place u, the direction into the
    cloth, width of the cloth at a height per metre of hem, distances of the columns."""

    at: float
    into: int
    scale: Callable[[F64], F64]
    off: Sequence[float]

def columns(
    c: Drapery, h0: float = 0.010, a0: float = 16.0, vs: Sequence[float] = (0.02, 0.16, 0.36), seg: int = 24
) -> F64:
    """places u of the columns: close together where the cloth bends (a0 = degrees between two columns), h0 metres apart
    where it lies calm; the change between the two is gradual"""
    q = np.concatenate([*(np.linspace(i, i + 1, seg, endpoint=False) for i in range(c.nk - 1)), [c.nk - 1]])
    u = np.interp(q, c.q, c.hem_arc)
    u = np.unique(np.round(u, 7))
    m = np.zeros(len(u) - 1)
    for v in vs:
        d = np.diff(c.place(u, np.full(len(u), v))[0], axis=0)
        t = unit(d)
        a = np.degrees(np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1)))
        a = np.concatenate([a[:1], (a[1:] + a[:-1]) / 2, a[-1:]])
        m = np.maximum(m, np.hypot(np.linalg.norm(d, axis=1) / h0, a / a0))
    step = np.diff(u)
    r = m / step
    mid = u[:-1] + step / 2
    g = np.exp(-0.5 * (mid[:, None] - mid[None]) ** 2 / 0.004**2) * step
    r = (g * r[None]).sum(1) / g.sum(1)
    count = np.concatenate([np.zeros(1), np.cumsum(r * step)])
    n = math.ceil(count[-1])
    return np.interp(np.linspace(0, float(count[-1]), n + 1), count, u)

def layout(
    c: Drapery, us: F64, low: Sequence[float], up: int, edges: Sequence[Border], pack: float = 1.0, reach: float = 0.085
) -> tuple[F64, F64]:
    """-> u, v (columns x rows, rows run down). low: distances of the lowest rows from the hem (rising), up: number of
    rows above them. edges: at most one at the left and one at the right"""
    left: Border | None = None
    right: Border | None = None
    for e in edges:
        x = (us - e.at) * e.into
        us = us[(x > e.off[-1] + 0.35 * (e.off[-1] - e.off[-2]) + 0.002)]
        if e.into > 0:
            left = e
        else:
            right = e
    cols: list[tuple[Border | None, float]] = [(left, o) for o in left.off] if left else []
    cols += [(None, float(u)) for u in us]
    cols += [(right, o) for o in right.off[::-1]] if right else []
    s = np.linspace(0, 1, up + 1)[1:] ** pack
    nc, nr = len(cols), len(low) + up
    u_all, v_all = np.zeros((nc, nr)), np.zeros((nc, nr))
    for i, (follows, o) in enumerate(cols):
        u0 = o if follows is None else follows.at + follows.into * o
        v: F64 = np.concatenate([low, lerp(low[-1], c.height(u0), s)])[::-1]

        def wide(e: Border, v: F64 = v) -> F64:
            """width of the trims in the coordinate u; where the sheet is gathered tightly (hidden) it is limited"""
            return np.minimum(1 / e.scale(v), 0.9 * reach / e.off[-1])

        u = np.full(nr, u0)
        if follows:
            u = follows.at + follows.into * o * wide(follows)
        else:  # the free columns beside an edge give way to those that follow it
            for e in (left, right):
                if e and (x := (u0 - e.at) * e.into) < reach:
                    om = e.off[-1]
                    w = om * wide(e)
                    u = e.at + e.into * (w + (x - om) * (reach - w) / (reach - om))
        u_all[i], v_all[i] = np.clip(u, 0, c.hem_arc[-1]), v
    return u_all, v_all

def strips(
    c: Drapery, us: F64, low: Sequence[float], up: int, lines: Sequence[Border], pack: float = 1.0
) -> tuple[F64, F64]:
    """the same for a narrow hanging end: lines from left to right, side edges or a folded edge with the columns that
    follow it on one side; the free columns share what lies between them at every height"""
    s = np.linspace(0, 1, up + 1)[1:] ** pack
    top = min(c.height(float(u)) for u in (us[0], us.mean(), us[-1]))
    v: F64 = np.concatenate([low, lerp(low[-1], top, s)])[::-1]
    bundles: list[F64] = []  # every line with its columns, in rising order
    for e in lines:
        w = np.minimum(1 / e.scale(v), 2.2)
        k = e.at + e.into * np.asarray(e.off, float)[:, None] * w[None]
        bundles.append(k if e.into > 0 else k[::-1])
    cols = [bundles[0]]
    for a, b in pairwise(bundles):
        f = us[(us > a[-1, -1] + 0.0015) & (us < b[0, -1] - 0.0015)]
        g: F64 = (f - a[-1, -1]) / (b[0, -1] - a[-1, -1])
        cols += [a[-1][None] + g[:, None] * (b[0] - a[-1])[None], b]
    u_all = np.clip(np.concatenate(cols), 0, c.hem_arc[-1])
    v_all = np.tile(v, (len(u_all), 1))
    # the length differs from column to column: the upper rows share it
    h = np.array([c.height(float(u)) for u in u_all[:, -1]])
    v_all[:, :up] = low[-1] + (v_all[:, :up] - low[-1]) * ((h - low[-1]) / (v[0] - low[-1]))[:, None]
    return u_all, v_all

# ---------------------------------------------------------------- closing the borders
@final
@dataclass(slots=True)
class Net:
    """A sheet with a round turned border: points, quads, material of every quad (0 cloth, 1 lining); for every point
    its place on the cloth and the column and row it belongs to."""

    points: F64
    faces: Ints
    mat: Ints
    u: F64
    v: F64
    col: Ints
    row: Ints

def _lined(v: F64, face: float | F64, left: int, right: int, hem: bool, ring: bool) -> Bools:
    """which cells (columns x rows) have a lining, see close()"""
    nc, nr = len(v), len(v[0])
    n1 = nc if ring else nc - 1
    out = np.zeros((n1, nr - 1), bool)
    height = np.broadcast_to(np.asarray(face, float), (nc,))
    for i in range(n1):
        j = (i + 1) % nc
        k = max(height[i], height[j])
        out[i] = np.maximum(v[i], v[j])[:-1] <= k
        if hem and k > 0:
            out[i, -1] = True
        if not ring and (i < left or i >= n1 - right):
            out[i] = True
    return out

def _walks(
    nc: int, nr: int, left: int, right: int, hem: bool, ring: bool, ends: bool
) -> list[tuple[list[tuple[int, int]], bool]]:
    """the border as walks over (column, row) and whether they close: down the left side, along the hem, up the right
    side"""
    foot = [(i, nr - 1) for i in range(nc)]
    if ring:
        top = [(i, 0) for i in range(nc)][::-1]
        return [(foot, True), (top, True)] if ends else [(foot, True)]
    side = nr - (1 if hem else 0)
    w = [(0, j) for j in range(side)] if left else []
    w += foot if hem else []
    w += [(nc - 1, j) for j in range(side)][::-1] if right else []
    if ends:
        w += [(i, 0) for i in range(1, nc - 1)][::-1]
    return [(w, ends)]

def close(
    ps: F64,
    base: F64,
    ns: F64,
    u: F64,
    v: F64,
    th: float | F64,
    face: float | F64,
    left: int = 1,
    right: int = 1,
    hem: bool = True,
    ring: bool = False,
    ends: bool = False,
) -> Net:
    """sheet with a round turned border. ps outer surface (columns x rows), base the cloth under what is raised on it,
    ns its normals; th = thickness; face = how many metres up from the hem the inner side is lined, per column;
    left/right: lined that many columns deep (0 = open edge). The lining runs out on the back of the cloth. ring: the
    last column joins the first; ends: the top is closed as well"""
    nc, nr = len(ps), len(ps[0])
    n1 = nc if ring else nc - 1
    out = np.arange(nc * nr).reshape(nc, nr)
    lined = _lined(v, face, left, right, hem, ring)
    use = np.zeros((nc, nr), bool)
    free = np.zeros((nc, nr), bool)  # touches a place without lining
    for i in range(n1):
        for a in (i, (i + 1) % nc):
            for b in (0, 1):
                use[a, b : nr - 1 + b] |= lined[i]
                free[a, b : nr - 1 + b] |= ~lined[i]
    border = np.zeros((nc, nr), bool)
    if hem:
        border[:, -1] = True
    if not ring and left:
        border[0] = True
    if not ring and right:
        border[-1] = True
    if ends:
        border[:, 0] = True
    thick = np.broadcast_to(np.asarray(th, float), (nc, nr)).copy()
    thick[free & ~border] = 0.0003
    inside: F64 = base - ns * thick[..., None]
    inn = np.full((nc, nr), -1)
    inn[use] = nc * nr + np.arange(use.sum())
    cc, rr = np.meshgrid(np.arange(nc), np.arange(nr), indexing="ij")
    points: list[F64] = [ps.reshape(-1, 3), inside[use]]
    col: list[Ints] = [cc.ravel(), cc[use]]
    row: list[Ints] = [rr.ravel(), rr[use]]
    us: list[F64] = [u.ravel(), u[use]]
    vs: list[F64] = [v.ravel(), v[use]]
    faces: list[tuple[int, int, int, int]] = []
    mat: list[int] = []
    for i in range(n1):
        a, b = i, (i + 1) % nc
        for j in range(nr - 1):
            faces.append((out[a, j], out[a, j + 1], out[b, j + 1], out[b, j]))
            mat.append(0)
            if lined[i, j]:
                faces.append((inn[a, j], inn[b, j], inn[b, j + 1], inn[a, j + 1]))
                mat.append(1)
    n = nc * nr + int(use.sum())
    for walk, loop in _walks(nc, nr, left, right, hem, ring, ends):
        way = np.array(walk)
        a, b = way[:, 0], way[:, 1]
        m = len(way)
        po: F64 = ps[a, b]
        pi: F64 = inside[a, b]
        ce, r = (po + pi) / 2, np.linalg.norm(po - pi, axis=1, keepdims=True) / 2
        nn = unit(po - pi)
        d = np.zeros((m, 3))  # out of the cloth
        du, dv = np.zeros(m), np.zeros(m)
        if hem or ring:
            k = b == nr - 1
            d[k] += unit(ps[a[k], nr - 1] - ps[a[k], nr - 2])
            dv[k] = -1
        if ends:
            k = b == 0
            d[k] += unit(ps[a[k], 0] - ps[a[k], 1])
            dv[k] = 1
        if not ring and left:
            k = a == 0
            d[k] += unit(ps[0, b[k]] - ps[1, b[k]])
            du[k] = -1
        if not ring and right:
            k = a == nc - 1
            d[k] += unit(ps[-1, b[k]] - ps[-2, b[k]])
            du[k] = 1
        d = unit(d - nn * (d * nn).sum(1, keepdims=True))
        rows: list[Ints] = [out[a, b]]
        for degrees in (45, 90, 135):
            g = math.radians(degrees)
            points.append(ce + (nn * math.cos(g) + d * math.sin(g)) * r)
            rows.append(n + np.arange(m))
            n += m
            col.append(a)
            row.append(b)
            q = 0.8 * RIM * math.sin(g)
            us.append(np.clip(u[a, b] + du * q, 0, None))
            vs.append(np.maximum(v[a, b] + dv * q, 0))
        rows.append(inn[a, b])
        for i in range(m if loop else m - 1):
            j = (i + 1) % m
            for x, y in pairwise(rows):
                faces.append((x[i], y[i], y[j], x[j]))
                mat.append(0)
    return Net(
        points=np.concatenate(points),
        faces=np.array(faces),
        mat=np.array(mat),
        u=np.concatenate(us),
        v=np.concatenate(vs),
        col=np.concatenate(col),
        row=np.concatenate(row),
    )

# ---------------------------------------------------------------- embroidery
# what a stitch belongs to; None: to no motif
type Motif = Literal["sun", "damask", "sprig"] | None

class Leaf(NamedTuple):
    """A leaf in satin stitch, in the local frame (origin, axes) of its motif: root, direction in degrees, length,
    width, bend."""

    motif: Motif
    origin: F64
    axes: F64
    x: float
    y: float
    ang: float
    length: float
    width: float
    bend: float

    def at(self, t: float) -> F64:
        """place on the cloth, t metres from the root"""
        a = math.radians(self.ang)
        return self.origin + self.axes @ np.array([self.x + t * math.cos(a), self.y + t * math.sin(a)])

class Stem(NamedTuple):
    """A cord or a stem, its line on the cloth. tied: both of its ends lie under something else."""

    motif: Motif
    line: F64
    width: float
    taper: float
    tied: bool = False

class Bead(NamedTuple):
    motif: Motif
    at: F64
    radius: float
    axes: F64

class Disc(NamedTuple):
    """The ringed middle of a sun."""

    origin: F64
    axes: F64
    x: float
    y: float
    radius: float

type Stitch = Leaf | Stem | Bead | Disc
# paints a sheet that it is told about into a file, on a panel of the given class
type Painter[T] = Callable[[T, str, type[skirt_paint.Panel]], None]

def embroidery[T](paint: Painter[T], info: T) -> list[Stitch]:
    """what the painter sews on a sheet, in cloth coordinates: found by letting it paint a very small picture and
    writing down where it puts the leaves and cords"""
    log: list[Stitch] = []

    @final
    class Small(skirt_paint.Panel):
        def __init__(
            self,
            umax: float,
            width: int = 4096,
            height: int = 2048,
            seed: int = 1,
            vmax: float | None = None,
            cloth: str = "ivory",
            wrap: bool = False,
        ) -> None:
            super().__init__(umax, min(width, 320), min(height, 320), seed, vmax, cloth, wrap)
            self.motif: Motif = None

        def on_cloth(self, ps: Way) -> F64:
            return self.origin + np.asarray(ps, float) @ self.axes.T

        @override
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
            log.append(Leaf(self.motif, self.origin.copy(), self.axes.copy(), x, y, ang, length, w, bend))
            super().satin(x, y, ang, length, w, pal, bend, phi, pitch, lift, rim, vein, up, lo, metal)

        @override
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
            course = stitch.smooth(ps, n) if n and len(ps) > 2 else ps
            log.append(Stem(self.motif, self.on_cloth(course), w, taper))
            super().cord(ps, w, pal, pitch, n, metal, lean, taper)

        @override
        def knot(self, x: float, y: float, r: float, pal: Thread = stitch.BEAD, metal: float = 1.0) -> None:
            log.append(Bead(self.motif, self.on_cloth([(x, y)])[0], r, self.axes.copy()))
            super().knot(x, y, r, pal, metal)

        @override
        def sunflower(
            self, x: float, y: float, rs: float, pal: Thread | None = None, seed: int = 0, tend: bool = True
        ) -> None:
            log.append(Disc(self.origin.copy(), self.axes.copy(), x, y, rs))
            self.motif = "sun"
            super().sunflower(x, y, rs, pal, seed, tend)
            self.motif = None

        @override
        def damask(
            self, x: float, y: float, height: float, width: float, flip: int = 1, top: float = 0.0, kind: int = 0
        ) -> None:
            self.motif = "damask"
            super().damask(x, y, height, width, flip, top, kind)
            self.motif = None

        @override
        def sprig(
            self,
            x: float,
            y: float,
            ang: float,
            s: float,
            pairs: int = 3,
            pal: Thread | None = None,
            stem: float = 0.66,
            lean: float = 0.0,
            spal: Thread | None = None,
        ) -> None:
            before, self.motif = self.motif, self.motif or "sprig"
            super().sprig(x, y, ang, s, pairs, pal, stem, lean, spal)
            self.motif = before

        @override
        def save(self, p: str) -> None:
            """nobody looks at the small picture"""

    paint(info, "", Small)
    return log

class Applique(NamedTuple):
    """What is sewn on a net: points, quads, places on the cloth; the four points of the net that carry every point and
    their shares."""

    points: F64
    faces: Ints
    u: F64
    v: F64
    idx: Ints
    shares: F64

@final
class Patch:
    """the finished net as a surface: points, normals and the four net points (with their shares) at any (u, v), so that
    what is sewn on lies exactly on the polygons and moves with them"""

    def __init__(self, ps: F64, ns: F64, u: F64, v: F64) -> None:
        self.points: F64 = ps
        self.normals: F64 = ns
        self.u: F64 = u
        self.v: F64 = v

    def at(self, u: F64, v: F64) -> tuple[F64, F64, Ints, F64]:
        nc, nr = len(self.u), len(self.u[0])
        idx, shares = np.zeros((len(u), 4), int), np.zeros((len(u), 4))
        for k, (x, y) in enumerate(zip(u, v)):
            i, j = 0, nr - 2
            for _ in range(3):
                i = int(np.clip(np.searchsorted(self.u[:, j], float(x)) - 1, 0, nc - 2))
                j = int(np.clip(nr - 1 - np.searchsorted(self.v[i, ::-1], float(y)), 0, nr - 2))
            f = np.clip((x - self.u[i, j]) / max(self.u[i + 1, j] - self.u[i, j], 1e-9), 0, 1)
            g = np.clip((self.v[i, j] - y) / max(self.v[i, j] - self.v[i, j + 1], 1e-9), 0, 1)
            idx[k] = i * nr + j, (i + 1) * nr + j, i * nr + j + 1, (i + 1) * nr + j + 1
            shares[k] = (1 - f) * (1 - g), f * (1 - g), (1 - f) * g, f * g

        def mean(of: F64) -> F64:
            return (of.reshape(-1, 3)[idx] * shares[..., None]).sum(1)

        return mean(self.points), unit(mean(self.normals)), idx, shares

def leaf_points(leaf: Leaf, nt: int, na: int = 5) -> tuple[F64, F64]:
    """padded leaf: outline as the painter's satin stitch, two bellies beside a vein. -> (nt x na) places on the cloth
    and heights as share of the padding"""
    a = math.radians(leaf.ang)
    d, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    t = np.concatenate([[0.0, 0.08], np.linspace(0.24, 0.80, nt - 4), [0.94, 1.0]])
    hw: F64 = np.sin(np.pi * np.clip(t, 0.018, 0.984) ** 0.86) ** 0.8 * leaf.width * 0.56
    q = np.array([-1.0, -0.56, 0.0, 0.56, 1.0])
    k = q if na == 5 else np.linspace(-1, 1, na)
    ys = hw[:, None] * k[None] + (leaf.bend * leaf.length * t * t)[:, None]
    xs = np.repeat((t * leaf.length)[:, None], na, 1)
    h = np.interp(k, q, [-0.25, 0.88, 0.64, 0.88, -0.25])[None] * np.ones((nt, 1))
    h[0], h[-1] = -0.25, -0.25
    at = np.stack([leaf.x + xs * d[0] + ys * n[0], leaf.y + xs * d[1] + ys * n[1]], -1)
    return leaf.origin + at @ leaf.axes.T, h

def open_cloth(c: Drapery, at: float | None = None) -> Field:
    """function (u, v): metres to the next edge where the cloth c turns back (a pleat, a rolled or folded edge), below 0
    where it runs back behind that edge. A soft wave has no edge. at = a place u that lies open; without it that is the
    direction in which most of the cloth runs"""
    vs = np.arange(0.012, 0.290, 0.016)
    u = np.arange(0, c.hem_arc[-1], 0.0005)
    way = np.zeros((len(vs), len(u)))
    for k, v in enumerate(vs):
        p = np.unwrap(c.place(u, np.full(len(u), v))[1])
        d: F64 = np.gradient(np.convolve(np.pad(p, 2, "edge"), np.ones(5) / 5, "valid"))
        s = np.sign(d.sum()) if at is None else np.sign(np.interp(at, u, d))
        f = d * s > 0
        e = u[1:][f[1:] != f[:-1]]
        x = np.abs(u[:, None] - e[None]).min(1) if len(e) else np.full(len(u), 1.0)
        way[k] = np.where(f, x, -x)

    def g(x: F64, y: F64) -> F64:
        i = np.clip(np.interp(x, u, np.arange(len(u))), 0, len(u) - 1.001)
        j = np.interp(y, vs, np.arange(len(vs)))
        a, b = i.astype(int), np.clip(j.astype(int), 0, len(vs) - 2)
        i, j = i - a, j - b
        return lerp(lerp(way[b, a], way[b, a + 1], i), lerp(way[b + 1, a], way[b + 1, a + 1], i), j)

    return g

def _dots(line: F64) -> list[F64]:
    """points close together on a line, twelve on every piece"""
    out: list[F64] = []
    for i in range(len(line) - 1):
        a: F64 = line[i]
        b: F64 = line[i + 1]
        out.append(np.linspace(a, b, 12))
    return out

def joined(log: Sequence[Stitch]) -> Sequence[Stitch]:
    """the running vines of a hem (cords that belong to no motif) made fast: each begins in the bead at the foot of its
    twig and ends on the stem of the next one; the painter leaves up to 4 mm between them"""
    knots = [e.at for e in log if isinstance(e, Bead) and e.radius > 0.0012]
    stems = [e.line for e in log if isinstance(e, Stem) and e.motif == "sprig"]
    if not knots or not stems:
        return log
    beads = np.array(knots)
    dots = np.concatenate([d for s in stems for d in _dots(s)])
    out: list[Stitch] = []
    for e in log:
        if isinstance(e, Stem) and e.motif is None and e.width > 0.0012 and np.ptp(e.line[:, 0]) < 0.12:
            line = e.line.copy()
            first: F64 = e.line[0]
            last: F64 = e.line[-1]
            a, b = np.linalg.norm(beads - first, axis=1), np.linalg.norm(dots - last, axis=1)
            x = np.linspace(0, 1, len(line))[:, None]
            if a.min() < 0.007:
                line += (beads[a.argmin()] - line[0]) * ss(0.35, 0, x)
            if b.min() < 0.007:
                line += (dots[b.argmin()] - line[-1]) * ss(0.65, 1, x)
            out.append(e._replace(line=line, tied=bool(a.min() < 0.007 and b.min() < 0.007)))
        else:
            out.append(e)
    return out

@dataclass(frozen=True, slots=True)
class Sewing:
    """What of the embroidery stands up from the cloth: which stitches; the distance to the next edge (see open_cloth):
    over the last 2 mm before an edge the padding sinks into the cloth, so that the edge stays clean, and of what lies
    behind it no scraps are left; height of the padding."""

    log: Sequence[Stitch]
    take: Callable[[Stitch], bool]
    edge: Field
    high: float = 0.0010

@final
class _Needle:
    """collects the pieces of an embroidery: places on the cloth, heights over it, quads"""

    def __init__(self, edge: Field) -> None:
        self.edge: Field = edge
        self.places: list[F64] = []
        self.heights: list[F64] = []
        self.faces: list[Ints] = []
        self.n: int = 0

    def shown(self, ps: F64) -> F64:
        """0 where a place lies behind an edge, 1 where it lies open"""
        return ss(0.0008, 0.0028, self.edge(ps[..., 0].ravel(), ps[..., 1].ravel()).reshape(ps.shape[:-1]))

    def grid(self, ps: F64, h: F64, k: F64, wrap: bool = False) -> None:
        a, b = len(ps), len(ps[0])
        self.places.append(ps.reshape(-1, 2))
        self.heights.append(lerp(-0.0005, h, k).ravel())
        i, j = np.meshgrid(np.arange(a - 1), np.arange(b if wrap else b - 1), indexing="ij")

        def q(i: Ints, j: Ints) -> Ints:
            return self.n + i * b + j % b

        self.faces.append(np.stack([q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)], -1).reshape(-1, 4))
        self.n += a * b

    def leaf(self, e: Leaf, high: float) -> None:
        ps, h = leaf_points(e, 6 if e.length < 0.0085 else 7 if e.length < 0.016 else 8)
        k = self.shown(ps)
        if k[1:-1, 2].mean() <= 0.40:
            return
        if k.min() < 1:  # it runs out at an edge: a finer net, so that it ends smoothly beside it
            ps, h = leaf_points(e, max(10, int(e.length / 0.0011)), 13)
            k = self.shown(ps)
        self.grid(ps, h * min(high, 0.17 * e.width + 0.0002), k)

    def disc(self, e: Disc, high: float) -> None:
        r = np.array([0.015, 0.075, 0.125, 0.170, 0.205, 0.243, 0.285, 0.335]) * e.radius
        h = np.array([1.35, 1.20, 0.75, 0.90, 0.95, 0.55, 1.15, -0.30]) * high
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ps: F64 = e.origin + np.stack([e.x + r[:, None] * np.cos(a), e.y + r[:, None] * np.sin(a)], -1) @ e.axes.T
        self.grid(ps, np.repeat(h[:, None], 24, 1), self.shown(ps), wrap=True)

    def bead(self, e: Bead) -> None:
        if e.radius <= 0.0006:
            return
        r = e.radius * np.array([0.10, 0.55, 0.95, 1.12])
        h = np.array([1.0, 0.85, 0.35, -0.25]) * e.radius
        a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        ps: F64 = e.at + np.stack([r[:, None] * np.cos(a), r[:, None] * np.sin(a)], -1) @ e.axes.T
        k = self.shown(ps)
        if k.min() > 0.5:
            self.grid(ps, np.repeat(h[:, None], 8, 1), k, wrap=True)

    def stem(self, e: Stem) -> None:
        w = e.width
        way: F64 = np.concatenate([np.zeros(1), np.cumsum(np.linalg.norm(np.diff(e.line, axis=0), axis=1))])
        end = float(way[-1])
        m = max(4, math.ceil(end / (0.0045 if w > 0.0010 else 0.0022)) + 1)
        f = np.linspace(0, end, 6 * m)
        fine = np.stack([np.interp(f, way, e.line[:, k]) for k in (0, 1)], 1)
        k = self.shown(fine)
        # the parts in the open: a part of less than 6 mm that belongs to something behind an edge is a scrap
        z = np.flatnonzero(np.diff(np.concatenate([[0], (k > 0.05).astype(int), [0]])))
        for a, b in zip(z[::2], z[1::2]):
            size = float(f[b - 1] - f[a])
            if b - a < 3 or (size < 0.006 and size < 0.8 * end):
                continue
            c = max(4, math.ceil(size / end * m))
            first, last = float(f[a]), float(f[b - 1])
            x: F64 = np.concatenate([[first, first + 0.0006], np.linspace(first, last, c)[1:-1], [last - 0.0006, last]])
            ps = np.stack([np.interp(x, f, fine[:, i]) for i in (0, 1)], 1)
            t, on = unit(np.gradient(ps, axis=0)), np.interp(x, f, k)
            s = w * 0.62 * (1 - e.taper * x / end) * (0.35 + 0.65 * on)
            # it grows out of its bead or stem and runs out into a point, also where it comes to an edge
            if a:
                s = s * lerp(0.25, 1, ss(0, 0.0035, x - float(x[0])))
            if not e.tied or b < len(k):
                s = s * lerp(0.25, 1, ss(0, 0.0035, float(x[-1]) - x))
            h = np.array([-0.0003, 0.55 * w, 0.55 * w, -0.0003])[None] * np.ones((len(x), 1))
            h[0] = h[-1] = -0.0003
            s = s[:, None] * np.array([-1, -0.45, 0.45, 1.0])[None]
            self.grid(np.stack([ps[:, :1] - t[:, 1:] * s, ps[:, 1:] + t[:, :1] * s], -1), h, on[:, None])

def sewn(patch: Patch, sewing: Sewing) -> Applique | None:
    """geometry of the embroidery, everything that is painted: padded leaves, wrapped stems (half round) that run out
    into a point, beads where stems meet and the ringed discs of the suns"""
    needle = _Needle(sewing.edge)
    for e in joined(sewing.log):
        if not sewing.take(e):
            continue
        match e:
            case Leaf():
                needle.leaf(e, sewing.high)
            case Disc():
                needle.disc(e, sewing.high)
            case Bead():
                needle.bead(e)
            case Stem() if np.linalg.norm(e.line[0] - e.line[-1]) > 1e-6:
                needle.stem(e)
            case Stem():
                pass
    if not needle.places:
        return None
    at, h = np.concatenate(needle.places), np.concatenate(needle.heights)
    ps, ns, idx, shares = patch.at(at[:, 0], at[:, 1])
    faces = np.concatenate(needle.faces)
    ps = ps + ns * h[:, None]
    q = np.cross(ps[faces[:, 1]] - ps[faces[:, 0]], ps[faces[:, 3]] - ps[faces[:, 0]])
    inwards = (q * ns[faces[:, 0]]).sum(1) < 0
    faces[inwards] = faces[inwards][:, ::-1]
    return Applique(ps, faces, at[:, 0], at[:, 1], idx, shares)
