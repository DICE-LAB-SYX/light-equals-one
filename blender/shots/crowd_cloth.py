from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Final, NamedTuple, final

from blender.shots.crowd_body import Cone, Pose
from common.gpu import wp
from common.kinds import F32, F64, Floats, Ints, Point, Row

from matplotlib.path import Path
import numpy as np
from scipy.spatial import Delaunay, cKDTree

wp.config.quiet = True

# where cloth that is fastened to the body lies in a pose
type Hold = Callable[[Pose], F64]

# ================================================================= patterns
@dataclass(frozen=True, slots=True)
class Panel:
    """flat piece of cloth. p: vertices (metres on the cloth), tri, h: edge length, tag[name] = boundary vertices in
    order"""

    p: F64
    tri: Ints
    h: float
    tag: dict[str, Ints] = field(default_factory=dict)

def cut(segs: Sequence[tuple[str, F64]], h: float, n: Mapping[str, int] | None = None) -> Panel:
    """segs: [(name, dense polyline (n,2))...] closed outline, counter-clockwise; h: edge length; n: how many edges a
    part of the outline gets, where that is not free"""
    outline: list[F64] = []
    ring: dict[str, Ints] = {}
    tot = 0
    for nm, ps in segs:
        d: F64 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ps, axis=0), axis=1))]
        long = float(d[-1])
        m = (n or {}).get(nm) or max(1, round(long / h))
        u = np.linspace(0, long, m + 1)
        q = np.stack([np.interp(u, d, ps[:, i]) for i in (0, 1)], 1)
        ring[nm] = np.arange(tot, tot + m + 1)
        outline.append(q[:-1])
        tot += m
    tag = {nm: at % tot for nm, at in ring.items()}
    bs = np.concatenate(outline)
    lo, hi = bs.min(0) - h, bs.max(0) + h
    x, y = np.meshgrid(np.arange(lo[0], hi[0], h), np.arange(lo[1], hi[1], h * math.sqrt(3) / 2))
    x[1::2] += h / 2
    inner = np.stack([x.ravel(), y.ravel()], 1)
    pa = Path(np.concatenate([bs, bs[:1]]))
    inner = inner[pa.contains_points(inner)]
    dn, _ = cKDTree(bs).query(inner)
    inner = inner[dn > 0.62 * h]
    ps = np.concatenate([bs, inner])
    nb = len(bs)

    def triangles() -> Ints:
        t: Ints = Delaunay(ps).simplices
        return t[pa.contains_points(ps[t].mean(1))]

    t = triangles()
    for _ in range(3):  # even out the triangles near the outline
        total = np.zeros_like(ps)
        cs = np.zeros(len(ps))
        for a, b in ((0, 1), (1, 2), (2, 0)):
            np.add.at(total, t[:, a], ps[t[:, b]])
            np.add.at(total, t[:, b], ps[t[:, a]])
            np.add.at(cs, t[:, a], 1)
            np.add.at(cs, t[:, b], 1)
        q = total / np.maximum(cs, 1)[:, None]
        ps[nb:] = ps[nb:] * 0.4 + q[nb:] * 0.6
        t = triangles()
    e = ps[t]
    u, v = e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]
    ar = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    t = t[np.abs(ar) > 1e-3 * h * h]
    ar = ar[np.abs(ar) > 1e-3 * h * h]
    t[ar < 0] = t[ar < 0][:, ::-1]
    return Panel(ps, t, h, tag)

def arc(r: float, a0: float, a1: float, n: int = 400) -> F64:
    t = np.linspace(a0, a1, n)
    return np.stack([r * np.sin(t), -r * np.cos(t)], 1)

def line(a: Row, b: Row, n: int = 2) -> F64:
    t = np.linspace(0, 1, n)[:, None]
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t

def sector(r0: float, r1: float, ang: float, h: float) -> Panel:
    """part of a ring: the cut of cloaks, capes, skirts, sleeves. ang in radians. Vertex (x,y): theta=atan2(x,-y),
    radius=|p|"""
    a = ang / 2
    hs = arc(r1, -a, a, 900)
    n_ = arc(r0, a, -a)
    return cut([("hem", hs), ("right", line(hs[-1], n_[0])), ("neck", n_), ("left", line(n_[-1], hs[0]))], h)

def rect(w: float, long: float, h: float) -> Panel:
    return cut(
        segs=[
            ("bottom", line((-w / 2, 0), (w / 2, 0))),
            ("right", line((w / 2, 0), (w / 2, long))),
            ("top", line((w / 2, long), (-w / 2, long))),
            ("left", line((-w / 2, long), (-w / 2, 0))),
        ],
        h=h,
    )

# ================================================================= a suit = several panels in one particle system
@dataclass(slots=True)
class Piece:
    """One panel as it is worn. map: vertex of the panel -> particle, face: the rim round the face, only of a hood"""

    name: str
    id: int
    panel: Panel
    map: Ints
    layer: int
    face: Ints | None = None

class Pin(NamedTuple):
    """Particles held by the body: they follow the points `pick` of what `hold` returns."""

    particles: Ints
    pick: Ints
    hold: Hold

@dataclass(frozen=True, slots=True)
class Sewn:
    """All pieces of a suit in one system of particles."""

    points: F64
    uv: F64
    piece: Ints  # of every particle
    tri: Ints
    flat: F64  # the triangles on the pattern (m,3,2)
    cloth: F64  # of every triangle: mass, bend, stiff
    weld: Ints  # vertex of a panel -> particle, all panels one after the other
    info: list[Piece]
    pins: list[Pin]

@final
class Suit:
    """add(panel, position function, ...) places a piece round the body; weld joins seams; fasten holds cloth on the
    body"""

    def __init__(self) -> None:
        self._points: list[F64] = []
        self._uv: list[F64] = []
        self._tri: list[Ints] = []
        self._flat: list[F64] = []
        self._piece: list[Ints] = []
        self._weld: list[Ints] = []
        self._cloth: list[F64] = []
        self._off: int = 0
        self._info: list[Piece] = []
        self._pins: list[Pin] = []

    def add(
        self,
        name: str,
        panel: Panel,
        place: Callable[[F64], F64],
        weld: Iterable[tuple[Ints, Ints]] = (),
        mass: float = 0.52,
        bend: float = 1.0,
        layer: int = 0,
        stiff: float = 1.0,
    ) -> Piece:
        """place: (n,2) pattern -> (n,3). weld: [(ids a, ids b)] pairs of boundary vertices of this panel that are
        sewn together"""
        p = panel.p
        xs = place(p)
        n = len(p)
        m = np.arange(n)
        for a, b in weld:
            for i, j in zip(a, b):
                ra, rb = m[i], m[j]
                while m[ra] != ra:
                    ra = m[ra]
                while m[rb] != rb:
                    rb = m[rb]
                m[max(ra, rb)] = min(ra, rb)
        for i in range(n):
            while m[m[i]] != m[i]:
                m[i] = m[m[i]]
        u, inv = np.unique(m, return_inverse=True)
        c = np.zeros(len(u))
        qs = np.zeros((len(u), 3))
        np.add.at(qs, inv, xs)
        np.add.at(c, inv, 1)
        qs /= c[:, None]
        piece = Piece(name=name, id=len(self._info), panel=panel, map=inv + self._off, layer=layer)
        self._info.append(piece)
        self._points.append(qs)
        self._weld.append(piece.map)
        self._uv.append(p[np.array([np.nonzero(inv == k)[0][0] for k in range(len(u))])] if len(u) < n else p.copy())
        self._piece.append(np.full(len(u), piece.id))
        self._tri.append(inv[panel.tri] + self._off)
        self._flat.append(p[panel.tri])
        self._cloth.append(np.tile([[mass, bend, stiff]], (len(panel.tri), 1)))
        self._off += len(u)
        return piece

    def fasten(self, piece: Piece, ids: Ints, hold: Hold) -> None:
        """ids: panel vertices; hold(o) -> positions (n,3) for a pose o"""
        q, i = np.unique(piece.map[ids], return_index=True)
        self._pins.append(Pin(q, i, hold))

    def done(self) -> Sewn:
        return Sewn(
            points=np.concatenate(self._points),
            uv=np.concatenate(self._uv),
            piece=np.concatenate(self._piece),
            tri=np.concatenate(self._tri),
            flat=np.concatenate(self._flat),
            cloth=np.concatenate(self._cloth),
            weld=np.concatenate(self._weld),
            info=self._info,
            pins=self._pins,
        )

def colour(es: Ints, n: int) -> Ints:
    """greedy colouring of constraints es (m,k) that share vertices -> colour of each"""
    used = [0] * n
    c = np.zeros(len(es), int)
    rows: list[list[int]] = es.tolist()
    for q, row in enumerate(rows):
        b = 0
        for v in row:
            b |= used[v]
        k = 0
        while b >> k & 1:
            k += 1
        c[q] = k
        for v in row:
            used[v] |= 1 << k
    return c

# ================================================================= solver
@wp.kernel
def k_tri(
    x: wp.array[wp.vec3f],
    w: wp.array[float],
    ts: wp.array[wp.vec3i],
    ds: wp.array[wp.mat22f],
    arr: wp.array[float],
    cm: wp.array[wp.vec3f],
    dt: float,
    off: int,
):
    q = off + wp.tid()
    t = ts[q]
    i, j, k = t[0], t[1], t[2]
    x0 = x[i]
    x1 = x[j]
    x2 = x[k]
    m = ds[q]
    wi, wj, wk = w[i], w[j], w[k]
    a = arr[q]
    c = cm[q]
    if wi + wj + wk == 0.0:
        return
    for r in range(3):
        fu = (x1 - x0) * m[0, 0] + (x2 - x0) * m[1, 0]
        fv = (x1 - x0) * m[0, 1] + (x2 - x0) * m[1, 1]
        g1 = wp.vec3f(0.0)
        g2 = wp.vec3f(0.0)
        gap = 0.0
        al = 0.0
        if r < 2:
            f = fu
            if r == 1:
                f = fv
            ls = wp.length(f)
            gap = ls - 1.0
            n = f / wp.max(ls, 1e-6)
            g1 = n * m[0, r]
            g2 = n * m[1, r]
            al = c[r]
        else:
            lu = wp.max(wp.length(fu), 1e-6)
            lv = wp.max(wp.length(fv), 1e-6)
            nu = fu / lu
            nv = fv / lv
            gap = wp.dot(nu, nv)
            pu = (nv - nu * gap) / lu
            pv = (nu - nv * gap) / lv
            g1 = pu * m[0, 0] + pv * m[0, 1]
            g2 = pu * m[1, 0] + pv * m[1, 1]
            al = c[2]
        g0 = -(g1 + g2)
        s = wi * wp.dot(g0, g0) + wj * wp.dot(g1, g1) + wk * wp.dot(g2, g2)
        if s < 1e-12:
            continue
        step = -gap / (s + al / (a * dt * dt))
        x0 = x0 + g0 * (wi * step)
        x1 = x1 + g1 * (wj * step)
        x2 = x2 + g2 * (wk * step)
    x[i] = x0
    x[j] = x1
    x[k] = x2

@wp.kernel
def k_bend(
    x: wp.array[wp.vec3f],
    hs: wp.array[wp.vec4i],
    ks: wp.array[wp.vec4f],
    kb: wp.array[float],
    fs: wp.array[wp.vec3f],
):
    q = wp.tid()
    h = hs[q]
    k = ks[q]
    s = (x[h[0]] * k[0] + x[h[1]] * k[1] + x[h[2]] * k[2] + x[h[3]] * k[3]) * kb[q]
    _ = wp.atomic_sub(fs, h[0], s * k[0])
    _ = wp.atomic_sub(fs, h[1], s * k[1])
    _ = wp.atomic_sub(fs, h[2], s * k[2])
    _ = wp.atomic_sub(fs, h[3], s * k[3])

@wp.kernel
def k_air(
    x: wp.array[wp.vec3f],
    v: wp.array[wp.vec3f],
    ts: wp.array[wp.vec3i],
    wind: wp.vec3f,
    gust: float,
    t: float,
    fs: wp.array[wp.vec3f],
):
    q = ts[wp.tid()]
    a, b, c = x[q[0]], x[q[1]], x[q[2]]
    n = wp.cross(b - a, c - a) * 0.5
    size = wp.length(n)
    if size < 1e-9:
        return
    n = n / size
    p = (a + b + c) / 3.0
    u = (
        wind * (1.0 + gust * wp.noise(wp.uint32(5), wp.vec4f(p[0] * 1.3, p[1] * 1.3, p[2] * 1.1, t * 1.7)))
        + wp.vec3f(
            wp.noise(wp.uint32(6), wp.vec4f(p[0] * 2.0, p[1] * 2.0, p[2] * 2.0, t * 2.3)),
            wp.noise(wp.uint32(7), wp.vec4f(p[0] * 2.0, p[1] * 2.0, p[2] * 2.0, t * 2.1)),
            0.0,
        )
        * gust
        * 0.8
    )
    r = u - (v[q[0]] + v[q[1]] + v[q[2]]) / 3.0
    f = n * (wp.dot(r, n) * wp.length(r) * size * 0.75) / 3.0
    _ = wp.atomic_add(fs, q[0], f)
    _ = wp.atomic_add(fs, q[1], f)
    _ = wp.atomic_add(fs, q[2], f)

@wp.kernel
def k_move(
    x: wp.array[wp.vec3f],
    xp: wp.array[wp.vec3f],
    v: wp.array[wp.vec3f],
    w: wp.array[float],
    fs: wp.array[wp.vec3f],
    dt: float,
    damp: float,
    vmax: float,
):
    i = wp.tid()
    xp[i] = x[i]
    if w[i] == 0.0:
        return
    u = (v[i] + (wp.vec3f(0.0, 0.0, -9.81) + fs[i] * w[i]) * dt) * damp
    ls = wp.length(u)
    if ls > vmax:
        u = u * (vmax / ls)
    x[i] = x[i] + u * dt

@wp.kernel
def k_vel(x: wp.array[wp.vec3f], xp: wp.array[wp.vec3f], v: wp.array[wp.vec3f], dt: float):
    i = wp.tid()
    v[i] = (x[i] - xp[i]) / dt

@wp.kernel
def k_visc0(v: wp.array[wp.vec3f], es: wp.array[wp.vec2i], ss: wp.array[wp.vec3f]):
    e = es[wp.tid()]
    d = v[e[1]] - v[e[0]]
    _ = wp.atomic_add(ss, e[0], d)
    _ = wp.atomic_sub(ss, e[1], d)

@wp.kernel
def k_visc1(v: wp.array[wp.vec3f], w: wp.array[float], ss: wp.array[wp.vec3f], dg: wp.array[float], c: float):
    i = wp.tid()
    if w[i] > 0.0:
        v[i] = v[i] + ss[i] * (c / dg[i])

@wp.kernel
def k_body(
    x: wp.array[wp.vec3f],
    xp: wp.array[wp.vec3f],
    w: wp.array[float],
    a0: wp.array[wp.vec3f],
    b0: wp.array[wp.vec3f],
    a1: wp.array[wp.vec3f],
    b1: wp.array[wp.vec3f],
    r0: wp.array[wp.vec2f],
    r1: wp.array[wp.vec2f],
    n: int,
    u0: float,
    u1: float,
    th: float,
    mu: float,
    floor: float,
):
    i = wp.tid()
    if w[i] == 0.0:
        return
    p = x[i]
    q0 = xp[i]
    for k in range(n):
        a = wp.lerp(a0[k], a1[k], u1)
        b = wp.lerp(b0[k], b1[k], u1)
        r = wp.lerp(r0[k], r1[k], u1)
        d = b - a
        t = wp.clamp(wp.dot(p - a, d) / wp.max(wp.dot(d, d), 1e-9), 0.0, 1.0)
        c = a + d * t
        rr = r[0] + (r[1] - r[0]) * t + th
        e = p - c
        ls = wp.length(e)
        if ls < rr:
            nn = e / wp.max(ls, 1e-6)
            dep = rr - ls
            p = p + nn * dep
            c0 = wp.lerp(wp.lerp(a0[k], a1[k], u0), wp.lerp(b0[k], b1[k], u0), t)
            rel = (p - q0) - (c - c0)
            tg = rel - nn * wp.dot(rel, nn)
            tl = wp.length(tg)
            if tl > 1e-9:
                p = p - tg * wp.min(1.0, mu * dep / tl)
    if p[2] < floor:
        dep = floor - p[2]
        p = wp.vec3f(p[0], p[1], floor)
        g = wp.vec3f(p[0] - q0[0], p[1] - q0[1], 0.0)
        tl = wp.length(g)
        if tl > 1e-9:
            p = p - g * wp.min(1.0, 0.4 * dep / tl)
    x[i] = p

@wp.kernel
def k_self(
    gr: wp.uint64,
    x: wp.array[wp.vec3f],
    xp: wp.array[wp.vec3f],
    w: wp.array[float],
    uv: wp.array[wp.vec3f],
    d: float,
    nearr: float,
    mu: float,
    out: wp.array[wp.vec3f],
):
    i = wp.hash_grid_point_id(gr, wp.tid())
    p = x[i]
    s = wp.vec3f(0.0)
    n = wp.float32(0.0)
    wi = w[i]
    if wi == 0.0:
        return
    for j in wp.hash_grid_query(gr, p, d):
        if j == i:
            continue
        e = p - x[j]
        ls = wp.length(e)
        if ls >= d or ls < 1e-7:
            continue
        r = uv[i] - uv[j]
        if wp.abs(r[2]) < 0.5 and wp.length(r) < nearr:
            continue
        wj = w[j]
        f = wi / (wi + wj)
        nn = e / ls
        dep = d - ls
        s = s + nn * (dep * f)
        rel = (p - xp[i]) - (x[j] - xp[j])
        tg = rel - nn * wp.dot(rel, nn)
        tl = wp.length(tg)
        if tl > 1e-9:
            s = s - tg * (wp.min(1.0, mu * dep / tl) * f)
        n += 1.0
    if n > 0.0:
        out[i] = s / wp.max(1.0, n * 0.55)

@wp.kernel
def k_out(
    x: wp.array[wp.vec3f],
    a1: wp.array[wp.vec3f],
    b1: wp.array[wp.vec3f],
    r1: wp.array[wp.vec2f],
    n: int,
    nb: wp.array[wp.vec3f],
):
    i = wp.tid()
    p = x[i]
    best = wp.float32(1e9)
    e = wp.vec3f(0.0, 0.0, 1.0)
    for k in range(n):
        a = a1[k]
        b = b1[k]
        r = r1[k]
        d = b - a
        t = wp.clamp(wp.dot(p - a, d) / wp.max(wp.dot(d, d), 1e-9), 0.0, 1.0)
        q = p - (a + d * t)
        ls = wp.length(q)
        s = ls - (r[0] + (r[1] - r[0]) * t)
        if s < best:
            best = s
            e = q / wp.max(ls, 1e-6)
    nb[i] = e

@wp.kernel
def k_layer(
    gr: wp.uint64,
    x: wp.array[wp.vec3f],
    w: wp.array[float],
    lv: wp.array[float],
    nb: wp.array[wp.vec3f],
    d: float,
    rad: float,
    out: wp.array[wp.vec3f],
):
    """clothes worn on top stay on top: along the direction away from the body the upper piece has to be d farther out
    than the lower one"""
    i = wp.hash_grid_point_id(gr, wp.tid())
    p = x[i]
    wi = w[i]
    s = wp.vec3f(0.0)
    n = wp.float32(0.0)
    if wi == 0.0:
        return
    for j in wp.hash_grid_query(gr, p, rad):
        dl = lv[i] - lv[j]
        if wp.abs(dl) < 0.5:
            continue
        e = p - x[j]
        if wp.length(e) >= rad:
            continue
        o = nb[j]
        if dl < 0.0:
            o = nb[i]
        if wp.dot(nb[i], nb[j]) < 0.6:
            continue
        g = wp.dot(e, o)
        c = g * wp.sign(dl) - d * 0.55
        if c >= 0.0 or wp.length(e - o * g) > d * 0.95:
            continue
        s = s - o * (wp.sign(dl) * wp.max(c, -d * 1.2) * wi / (wi + w[j]))
        n += 1.0
    if n > 0.0:
        out[i] = out[i] + s * (0.22 / n)

@wp.kernel
def k_press(
    x: wp.array[wp.vec3f],
    w: wp.array[float],
    c: wp.vec3f,
    r: wp.mat33f,
    b: wp.vec3f,
    y0: float,
):
    """a load on the back: inside its outline the cloth cannot stand off farther than y0 (frame of the chest)"""
    i = wp.tid()
    if w[i] == 0.0:
        return
    q = wp.transpose(r) * (x[i] - c)
    if wp.abs(q[0]) < b[0] and q[2] > b[1] and q[2] < b[2] and q[1] > y0 and q[1] < y0 + 0.5:
        x[i] = c + r * wp.vec3f(q[0], y0, q[2])

@wp.kernel
def k_add(x: wp.array[wp.vec3f], d: wp.array[wp.vec3f]):
    i = wp.tid()
    x[i] = x[i] + d[i]
    d[i] = wp.vec3f(0.0)

@wp.kernel
def k_pin(x: wp.array[wp.vec3f], ids: wp.array[int], p0: wp.array[wp.vec3f], p1: wp.array[wp.vec3f], u: float):
    k = wp.tid()
    x[ids[k]] = wp.lerp(p0[k], p1[k], u)

DEVICE: Final[str] = "cuda:0"

class Press(NamedTuple):
    """A load on the back: in the frame of the chest the cloth inside the box (half width, lower end, upper end)
    cannot stand off farther than y0."""

    at: F64
    turn: F64
    box: Point
    y0: float

type Shaped = Callable[[Pose, float], list[Cone]]
type Pressed = Callable[[Pose, float], Press]

@dataclass(frozen=True, slots=True)
class Placed:
    """The body and what is fastened to it in one pose, on the card."""

    a: wp.array[wp.vec3f]
    b: wp.array[wp.vec3f]
    r: wp.array[wp.vec2f]
    pins: wp.array[wp.vec3f]
    cones: int
    press: Press | None

def _loaded[T](x: Floats | Ints, kind: type[T]) -> wp.array[T]:
    return wp.array(np.ascontiguousarray(x), dtype=kind, device=DEVICE)

@final
class Solver:
    """suit: finished Suit. thick: distance of layers"""

    def __init__(
        self,
        suit: Sewn,
        h: float,
        thick: float | None = None,
        sub: int = 40,
        bend: float = 1.2e-4,
        ku: float = 700.0,
        kv: float = 700.0,
        ks: float = 45.0,
        mu: float = 0.42,
        mus: float = 0.35,
        press: Pressed | None = None,
    ) -> None:
        s = suit
        n = len(s.points)
        ts = s.tri
        self.n: int = n
        self.h: float = h
        self.sub: int = sub
        self.d: float = thick or 0.76 * h
        self.mu: float = mu
        self.mus: float = mus
        e1 = s.flat[:, 1] - s.flat[:, 0]
        e2 = s.flat[:, 2] - s.flat[:, 0]
        ms = np.stack([e1, e2], -1)
        ar: F64 = 0.5 * np.linalg.det(ms)
        ok = np.abs(ar) > 1e-9
        ts = ts[ok]
        ms = ms[ok]
        ar = np.abs(ar[ok])
        mt = s.cloth[ok]
        di: F64 = np.linalg.inv(ms)
        m = np.zeros(n)
        for k in range(3):
            np.add.at(m, ts[:, k], ar * mt[:, 0] / 3)
        w: F64 = 1 / np.maximum(m, 1e-7)
        self.pins: list[Pin] = s.pins
        held = np.concatenate([p.particles for p in s.pins]) if s.pins else np.zeros(0, int)
        w[held] = 0
        c = colour(ts, n)
        o = np.argsort(c, kind="stable")
        ts, di, ar, mt = ts[o], di[o], ar[o], mt[o]
        self.nc: list[int] = [int((c == k).sum()) for k in range(c.max() + 1)]
        self.corners: Ints = ts
        # hinges: every inner edge with its two triangles
        ed = np.concatenate(
            [
                np.stack(
                    [
                        ts[:, i],
                        ts[:, j],
                        ts[:, k],
                        np.arange(len(ts)),
                        np.full(len(ts), i),
                        np.full(len(ts), j),
                        np.full(len(ts), k),
                    ],
                    1,
                )
                for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
            ]
        )
        lo = np.minimum(ed[:, 0], ed[:, 1])
        hi = np.maximum(ed[:, 0], ed[:, 1])
        ky = lo.astype(np.int64) * n + hi
        od = np.argsort(ky, kind="stable")
        ky = ky[od]
        ed = ed[od]
        fl = ed[:, 0] > ed[:, 1]
        ed[fl] = ed[fl][:, [1, 0, 2, 3, 5, 4, 6]]
        first = np.r_[True, ky[1:] != ky[:-1]]
        st_ = np.nonzero(first)[0]
        cn = np.diff(np.r_[st_, len(ky)])
        edges = ed[st_][:, :2]
        i2 = st_[cn >= 2]
        e0, e1s = ed[i2], ed[i2 + 1]
        mi = np.linalg.inv(di)
        us = np.stack([np.zeros((len(ts), 2)), mi[:, :, 0], mi[:, :, 1]], 1)

        # rest lengths of the flap of two triangles, from the pattern
        def ln(es: Ints, i: int, j: int) -> F64:
            return np.linalg.norm(us[es[:, 3], es[:, 4 + i]] - us[es[:, 3], es[:, 4 + j]], axis=1)

        def cot(a: F64, b: F64, c_: F64) -> F64:
            # cotangent of the angle opposite to c_
            return (a * a + b * b - c_ * c_) / np.sqrt(
                np.maximum(1e-18, (a + b + c_) * (-a + b + c_) * (a - b + c_) * (a + b - c_))
            )

        e = 0.5 * (ln(e0, 0, 1) + ln(e1s, 0, 1))
        a0, b0, a1, b1 = ln(e0, 0, 2), ln(e0, 1, 2), ln(e1s, 0, 2), ln(e1s, 1, 2)
        c03, c04, c01, c02 = cot(e, a0, b0), cot(e, a1, b1), cot(e, b0, a0), cot(e, b1, a1)
        kk = np.stack([c01 + c02, c03 + c04, -(c01 + c03), -(c02 + c04)], 1).astype(np.float32)
        ls = np.stack([e0[:, 0], e0[:, 1], e0[:, 2], e1s[:, 2]], 1)
        q0, q1 = e0[:, 3], e1s[:, 3]
        kb = (3 * bend * 0.5 * (mt[q0, 1] + mt[q1, 1]) / (ar[q0] + ar[q1])).astype(np.float32)
        km = 1 / (np.maximum(m, 1e-7))
        self.dt: float = 1 / 24 / sub
        lim = 0.35 / self.dt**2
        kb = np.minimum(kb, lim / np.maximum((kk**2 * km[ls]).sum(1), 1e-9)).astype(np.float32)
        a = _loaded
        self.x: wp.array[wp.vec3f] = a(s.points.astype("f4"), wp.vec3f)
        self.xp: wp.array[wp.vec3f] = a(s.points.astype("f4"), wp.vec3f)
        self.v: wp.array[wp.vec3f] = wp.zeros(n, dtype=wp.vec3f, device=DEVICE)
        self.w: wp.array[float] = a(w.astype("f4"), float)
        self.force: wp.array[wp.vec3f] = wp.zeros(n, dtype=wp.vec3f, device=DEVICE)
        self.dx: wp.array[wp.vec3f] = wp.zeros(n, dtype=wp.vec3f, device=DEVICE)
        self.tri: wp.array[wp.vec3i] = a(ts.astype("i4"), wp.vec3i)
        self.rest: wp.array[wp.mat22f] = a(di.astype("f4"), wp.mat22f)
        self.area: wp.array[float] = a(ar.astype("f4"), float)
        st = mt[:, 2]
        self.cm: wp.array[wp.vec3f] = a(
            np.stack([1 / (ku * st), 1 / (kv * st), 1 / (ks * st)], 1).astype("f4"), wp.vec3f
        )
        self.hinges: wp.array[wp.vec4i] = a(ls[:, :4].astype("i4"), wp.vec4i)
        self.flap: wp.array[wp.vec4f] = a(kk, wp.vec4f)
        self.kb: wp.array[float] = a(kb, float)
        self.edges: wp.array[wp.vec2i] = a(edges.astype("i4"), wp.vec2i)
        dg = np.bincount(edges.ravel(), minlength=n).astype("f4")
        self.dg: wp.array[float] = a(np.maximum(dg, 1), float)
        self.uv: wp.array[wp.vec3f] = a(np.c_[s.uv, s.piece * 10.0].astype("f4"), wp.vec3f)
        self.grid: wp.HashGrid = wp.HashGrid(128, 128, 128, device=DEVICE)
        self.held: wp.array[int] = a(held.astype("i4"), int)
        self.time: float = 0.0
        self.pose: Placed | None = None
        self.press: Pressed | None = press
        lv = np.array([q.layer for q in s.info], "f4")[s.piece]
        self.lv: wp.array[float] = a(lv, float)
        self.nb: wp.array[wp.vec3f] = wp.zeros(n, dtype=wp.vec3f, device=DEVICE)
        self.multi: bool = len(np.unique(lv)) > 1

    def put(self, body: Shaped, o: Pose, fat: float) -> Placed:
        ls = body(o, fat)
        p = np.concatenate([q.hold(o)[q.pick] for q in self.pins]).astype("f4") if self.pins else np.zeros((0, 3), "f4")
        return Placed(
            a=_loaded(np.array([q.a for q in ls], "f4"), wp.vec3f),
            b=_loaded(np.array([q.b for q in ls], "f4"), wp.vec3f),
            r=_loaded(np.array([(q.ra, q.rb) for q in ls], "f4"), wp.vec2f),
            pins=_loaded(p, wp.vec3f),
            cones=len(ls),
            press=self.press(o, fat) if self.press else None,
        )

    def frame(
        self,
        body: Shaped,
        poses: Sequence[tuple[Pose, float]],
        wind: Point = (0, 0, 0),
        gust: float = 0.3,
        damp: float = 1.2,
        visc: float = 0.10,
        floor: float = 0.006,
    ) -> F32:
        """advance one film frame; poses: list of (pose, fat) at equal steps inside the frame, the first one continues
        the last frame"""
        dv = DEVICE
        k = self.sub // len(poses)
        ps = self.pose or self.put(body, *poses[0])
        f_ = math.exp(-damp * self.dt)
        wd = wp.vec3f(*map(float, wind))
        vm = 0.45 * self.d / self.dt
        for p in poses:
            q = self.put(body, *p)
            for i in range(k):
                u0, u1 = i / k, (i + 1) / k
                self.force.zero_()
                wp.launch(k_bend, len(self.hinges), [self.x, self.hinges, self.flap, self.kb, self.force], device=dv)
                wp.launch(k_air, len(self.tri), [self.x, self.v, self.tri, wd, gust, self.time, self.force], device=dv)
                wp.launch(k_move, self.n, [self.x, self.xp, self.v, self.w, self.force, self.dt, f_, vm], device=dv)
                if len(self.held):
                    wp.launch(k_pin, len(self.held), [self.x, self.held, ps.pins, q.pins, u1], device=dv)
                off = 0
                for c in self.nc:
                    wp.launch(
                        k_tri,
                        c,
                        [self.x, self.w, self.tri, self.rest, self.area, self.cm, self.dt, off],
                        device=dv,
                    )
                    off += c
                if i % 2 == 0:
                    self.grid.build(self.x, self.d * 2.0)
                if self.multi and i % 2 == 0:
                    wp.launch(k_out, self.n, [self.x, q.a, q.b, q.r, q.cones, self.nb], device=dv)
                wp.launch(
                    k_self,
                    self.n,
                    [self.grid.id, self.x, self.xp, self.w, self.uv, self.d, self.h * 2.3, self.mus, self.dx],
                    device=dv,
                )
                if self.multi:
                    wp.launch(
                        k_layer,
                        self.n,
                        [self.grid.id, self.x, self.w, self.lv, self.nb, self.d, self.d * 1.9, self.dx],
                        device=dv,
                    )
                wp.launch(k_add, self.n, [self.x, self.dx], device=dv)
                wp.launch(
                    k_body,
                    self.n,
                    [
                        self.x,
                        self.xp,
                        self.w,
                        ps.a,
                        ps.b,
                        q.a,
                        q.b,
                        ps.r,
                        q.r,
                        q.cones,
                        u0,
                        u1,
                        0.004,
                        self.mu,
                        floor,
                    ],
                    device=dv,
                )
                if q.press:
                    wp.launch(
                        k_press,
                        self.n,
                        [
                            self.x,
                            self.w,
                            wp.vec3f(*map(float, q.press.at)),
                            wp.mat33f(*map(float, q.press.turn.ravel())),
                            wp.vec3f(*q.press.box),
                            q.press.y0,
                        ],
                        device=dv,
                    )
                wp.launch(k_vel, self.n, [self.x, self.xp, self.v, self.dt], device=dv)
                if visc:
                    self.dx.zero_()
                    wp.launch(k_visc0, len(self.edges), [self.v, self.edges, self.dx], device=dv)
                    wp.launch(k_visc1, self.n, [self.v, self.w, self.dx, self.dg, visc], device=dv)
                    self.dx.zero_()
                self.time += self.dt
            ps = self.pose = q
        return self.x.numpy()

    def stretch(self) -> Floats:
        """how long both threads of every triangle are against their rest length"""
        x = self.x.numpy()
        t = self.corners
        e = np.stack([x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]], -1)
        return np.linalg.norm(e @ self.rest.numpy(), axis=1)

# ================================================================= quick look
