from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
from typing import Final, NamedTuple, final

from char.lib import hairlook
from char.lib.rig import SUB, Ctx, Faces, Weights, smooth_nodes, subdivided
from common.bl import layer, mesh, uv
from common.kinds import F64, Ints

import bpy
from mathutils.bvhtree import BVHTree
import numpy as np
from scipy.interpolate import CubicSpline

type Points = F64 | Sequence[Sequence[float] | F64]
type Span = tuple[float, float]
# (place, value) in rising places; a Profile may also be one value for the whole length
type Table = Sequence[tuple[float, float]]
type Profile = float | Table
# points -> the direction in which the face of a lock looks there
type Facing = Callable[[F64], F64]
# one chain, or several with their shares
type Chains = str | Sequence[tuple[str, float]] | None
# bone and how much it holds each ring of a lock
type Held = list[tuple[str, F64]]

def unit(v: F64) -> F64:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

def ss(a: float | F64, b: float | F64, x: F64) -> F64:
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def ss1(a: float, b: float, x: float) -> float:
    return float(ss(a, b, np.asarray(x, float)))

def added(steps: F64) -> F64:
    """0 and how far one has come after every step"""
    return np.r_[0, np.cumsum(steps)]

def way(ps: F64) -> F64:
    """metres from the first point of a path to each of its points"""
    return added(np.linalg.norm(np.diff(ps, axis=0), axis=1))

def read(q: F64, t: F64, ps: F64) -> F64:
    """the points p, known at the places t, read at the places q"""
    return np.stack([np.interp(q, t, ps[:, j]) for j in range(3)], 1)

def along(t: F64, rows: Table) -> F64:
    return np.interp(t, [a for a, _ in rows], [b for _, b in rows])

def soft(v: F64, kernel: F64) -> F64:
    """v blurred with a kernel of odd length; beyond its ends it goes on as it ended"""
    return np.convolve(np.pad(v, len(kernel) // 2, "edge"), kernel, "valid")

def strike(tree: BVHTree, start: F64, d: F64, far: float) -> float | None:
    """how far a ray from `start` along d runs until it hits, None if it hits nothing within `far` metres"""
    return tree.ray_cast(start.tolist(), d.tolist(), far)[3]

def joined(ws: dict[str, list[tuple[Ints, F64]]]) -> Weights:
    """what every bone holds, gathered over all pieces"""
    return [(bn, np.concatenate([i for i, _ in q]), np.concatenate([w for _, w in q])) for bn, q in ws.items()]

# ------------------------------------------------------------------ outer hull of the hair on the skull (from the
# three silhouettes)
C0: Final[F64] = np.array([0, 0.012, 1.594])
HA: Final[float] = 0.0975
HBF: Final[float] = 0.1075
HBB: Final[float] = 0.1185
HC: Final[float] = 0.1160
HL: Final[float] = 0.110  # her left side under the flower, wider than the right one

def _g(ps: F64) -> F64:
    d = np.asarray(ps, float) - C0
    h = np.hypot(d[..., 0], d[..., 1]) + 1e-9
    sy = d[..., 1] / h
    sx = d[..., 0] / h
    b = np.where(sy > 0, HBB, HBF)
    a = HA + (HL - HA) * ss(0.55, 0.90, sx) * ss(0.100, 0.060, d[..., 2])
    r = 1 / np.sqrt((sx / a) ** 2 + (sy / b) ** 2)
    p = 2 + 0.3 * np.clip(sy, 0, 1) ** 2
    return ((h / r) ** p + (np.abs(d[..., 2]) / HC) ** p) ** (1 / p)

def slope(f: Callable[[F64], F64], ps: F64, e: float) -> F64:
    """direction in which f rises, by differences over e metres to both sides"""
    return unit(np.stack([f(ps + e * np.eye(3)[k]) - f(ps - e * np.eye(3)[k]) for k in range(3)], -1))

def hull_n(ps: F64) -> F64:
    return slope(_g, np.asarray(ps, float), 1e-4)

def on_hull(p: F64, off: float = 0.0) -> F64:
    """radial projection to the hull, then `off` metres outwards"""
    ps = np.asarray(p, float)
    q = C0 + (ps - C0) / _g(ps)[..., None]
    return q + hull_n(q) * off

def aim(ps: F64) -> tuple[F64, F64, F64]:
    """distance from C0, azimuth and height angle in degrees"""
    d = np.asarray(ps, float) - C0
    h = np.hypot(d[..., 0], d[..., 1])
    return (
        np.sqrt(h * h + d[..., 2] ** 2) + 1e-9,
        np.degrees(np.arctan2(d[..., 0], -d[..., 1])),
        np.degrees(np.arctan2(d[..., 2], h)),
    )

def bed(a: F64, h: F64) -> F64:
    """how far the hair sinks under the front petals of the flower (metres; azimuth and height angle in degrees): they
    lie on it and do not go through it"""
    return -0.0095 * np.exp(-(((a - 96.0) / np.where(a < 96, 15.0, 10.0)) ** 2) - ((h - 34.0) / 9.0) ** 2)

INK: Final[str] = "#54200F"  # the line where hair ends against something else

# ------------------------------------------------------------------ lofted locks
@final
class Section(NamedTuple):
    """what one sees where a lock is cut across: first its upper side, then its underside"""

    x: F64
    y: F64
    round: F64  # way round the section, -1..1 upper side, 1..3 underside
    upper: int  # so many points belong to the upper side

def _sec(
    nt: int, nb: int, r: float = -0.12, p: float = 2.5, q: float = 0.62, bot: float = 0.42, rg: float = 0.20
) -> Section:
    x = np.sin(np.linspace(-1, 1, nt) * math.pi / 2)
    y = (1 - np.abs(x) ** p) ** q * (1 - rg * np.abs(x - r))
    y /= y.max()
    xb = np.linspace(1, -1, nb + 2)[1:-1]
    yb = -bot * (1 - np.abs(xb) ** 2.2) ** 0.6
    return Section(np.concatenate([x, xb]), np.concatenate([y, yb]), np.concatenate([x, 2 - xb, [3.0]]), nt)

SEC: Final[dict[str, Section]] = {
    "wide": _sec(9, 3, -0.12, 3.2, 0.70, 0.36),
    "mid": _sec(7, 3, 0.1, 2.9, 0.68, 0.40),
    "thin": _sec(4, 2, 0, 2.2, 0.6, 0.8),
    "both": _sec(7, 4, -0.1, 2.4, 0.62, 0.85),
    "hair": _sec(3, 0, 0, 2.0, 1.0),
    # a thin band without a step at the border
    "leaf": _sec(9, 3, 0.0, 2.2, 0.75, 0.45, 0.08),
    # her front hair
    "blade": _sec(13, 3, 0.0, 2.2, 0.70, 0.30, 0.0),
    "hairline": _sec(5, 2, 0.0, 2.2, 0.65, 0.7, 0.0),
}

@final
@dataclass(slots=True)
class Bag:
    """collects locks that share material and ink width; becomes one mesh. One array per lock in every list"""

    points: list[F64] = field(default_factory=list)
    faces: Faces = field(default_factory=list)
    size: int = 0  # points of all locks
    weights: dict[str, list[tuple[Ints, F64]]] = field(default_factory=dict)
    # per corner: place on the strand maps, (across, along) on the lock, tone
    strands: list[F64] = field(default_factory=list)
    place: list[F64] = field(default_factory=list)
    tone: list[F64] = field(default_factory=list)
    # per point: width of the ink line, (share of the hair, number of the lock, metres to the tip), thinness, turn of
    # the surface, how far it dissolves into single hairs, metres from the root, 1 = throws no shadow
    ink: list[F64] = field(default_factory=list)
    hair: list[F64] = field(default_factory=list)
    thin: list[F64] = field(default_factory=list)
    turn: list[F64] = field(default_factory=list)
    melt: list[F64] = field(default_factory=list)
    start: list[F64] = field(default_factory=list)
    light: list[F64] = field(default_factory=list)

    def owners(self) -> Ints:
        """for every face the number of the lock it belongs to"""
        return np.searchsorted(np.cumsum([len(v) for v in self.points]), [f[0] for f in self.faces], "right")

    def flush(self, ctx: Ctx, name: str, mat: bpy.types.Material, outline: float) -> None:
        if not self.size:
            return
        vs = np.concatenate(self.points)
        ws = joined(self.weights)
        tot = np.zeros(len(vs))
        for _, i, w in ws:
            np.add.at(tot, i, w)
        assert tot.min() > 0.98, (name, tot.min(), tot.max())
        assert tot.max() < 1.02, (name, tot.min(), tot.max())
        o = ctx.mesh(
            name=name,
            v=vs,
            fs=self.faces,
            mats=mat,
            weights=ws,
            uv=np.concatenate(self.strands),
            outline=outline,
            line=INK,
            thick_w=np.concatenate(self.ink),
            normals="keep",
        )
        me = mesh(o)
        uv(me, "HL").foreach_set("uv", np.concatenate(self.place).astype(np.float32).ravel())
        layer(me, "tone", "FLOAT", "CORNER").data.foreach_set("value", np.concatenate(self.tone).astype(np.float32))
        me.uv_layers.active_index = 0
        for k, q in (("ha", np.concatenate(self.hair)), ("mn", hull_n(vs))):
            layer(me, k, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", q.astype(np.float32).ravel())
        for k, q in (
            ("wd", np.concatenate(self.thin)),
            ("ph", np.concatenate(self.turn)),
            ("mt", np.concatenate(self.melt)),
            ("rd", np.concatenate(self.start)),
            ("mw", 0.75 * ss(1.40, 1.50, vs[:, 2])),
            ("ishair", np.ones(len(vs))),
        ):
            layer(me, k, "FLOAT", "POINT").data.foreach_set("value", q.astype(np.float32))
        th = np.concatenate(self.light)
        g = o.vertex_groups.new(name="_shell")  # hair-thin strands throw no shadow at all, slim ones none on the face
        for v_ in (1.0, 0.3):
            i = np.where(np.abs(th - v_) < 0.01)[0]
            if len(i):
                g.add([int(k) for k in i], v_, "REPLACE")

@final
@dataclass(frozen=True, slots=True)
class Style:
    """how a lock looks and what holds it, apart from its path and its widths"""

    chains: Chains = None  # None: rigid with the head
    rigid: Span | None = None  # (z0,z1): fully head above z1 falling to 0 at z0
    tone: Profile = 0.0
    under: float = 0.6  # so much darker is the underside
    line: float = 1.0
    facing: Facing | None = None
    hold: float = 1.0  # how strongly the normal keeps to `facing`
    twist: Profile = 0.0
    k: Profile = 0.0  # lateral curvature 1/m
    tw_root: float = 0.06
    tw_tip: float = 0.16
    root: float = 0.35
    bend: float = 0.14
    # which part of the whole hair this lock covers, 0 parting .. 1 tip (None: found from where its root sits)
    span: Span | None = None
    melt: Span | None = None  # metres over which (root, tip) dissolve into single hairs; None: only the tips of long hair
    wob: float = 0.0  # how unevenly wide the lock is
    steady: bool = False  # hangs on its chain as evenly as the big bodies do, see Build.steady_u()

PLAIN: Final[Style] = Style()
# the bags of the hair that hangs below her shoulders: flat locks that keep clear of the skirt and end in single hairs.
# What hangs in front of her lies on her chest and needs no room there
HANGING: Final[frozenset[str]] = frozenset({"back", "mid", "inner", "front", "wisp", "fly_f"})
BEHIND: Final[frozenset[str]] = HANGING - {"front"}

@final
@dataclass(slots=True)
class Lock:
    """a finished lock: its place in its bag, and per ring of points its middle, side and measures"""

    bag: str
    index: int
    sec: Section
    rings: int  # the last one is the tip, a single point
    line: F64
    share: F64  # of the length
    side: F64
    width: F64
    height: F64
    length: float

    def rows(self) -> tuple[int, int]:
        """rings before the tip, points in each"""
        return self.rings - 1, len(self.sec.x)

@final
@dataclass(slots=True)
class Strand:
    """middle line of a big lock, from which smaller ones branch off"""

    line: F64
    length: float
    facing: Facing
    rigid: Span | None = None
    axes: tuple[F64, F64, F64] | None = None  # tangent, side, normal of every 4th point, once somebody asks

@final
@dataclass(frozen=True, slots=True)
class Swing:
    """how a chain moves, see Ctx.chain"""

    stiff: float
    damp: float
    grav: float
    wind: float
    radius: float

@final
@dataclass(frozen=True, slots=True)
class Rim:
    """border of a front lock that lies on the skin and gets a drawn line"""

    lock: str
    column: int  # the points of the lock that lie on this border, one in every ring
    drawn: F64  # all points of the lock as it was drawn
    line: F64
    share: F64  # place on the lock of every point of the line
    normal: F64
    along: F64
    z0: float
    top: float  # height of the point where the borders of two locks meet
    swell: float  # how much the line grows there
    chain: str
    rigid: Span | None

def dense(p: Points, n: int = 600, al: float = 0.62) -> F64:
    """C2 spline through the control points, uniform arc length"""
    ps = np.asarray(p, float)
    t = added(np.linalg.norm(np.diff(ps, axis=0), axis=1) ** al)
    qs = CubicSpline(t, ps, bc_type="natural")(np.linspace(0, float(t[-1]), n * 3)) if len(ps) > 2 else ps
    d = way(qs)
    return read(np.linspace(0, float(d[-1]), n), d, qs)

def off_skirt(rs: F64, m: F64) -> F64:
    """push points of the lower locks out of the skirt (measured half axes by height), m = clearance in metres per
    point"""
    z = rs[:, 2]
    a = np.interp(z, [0.70, 0.80, 0.90, 1.0, 1.10], [0.345, 0.300, 0.245, 0.180, 0.130]) + m
    b = np.interp(z, [0.70, 0.80, 0.90, 1.0, 1.10], [0.247, 0.203, 0.153, 0.107, 0.066]) + m
    r = np.sqrt((rs[:, 0] / a) ** 2 + (np.maximum(rs[:, 1], 0) / b) ** 2)
    k = np.where((z < 1.08) & (rs[:, 1] > -0.02), np.maximum(1 / np.maximum(r, 0.3), 1), 1.0)
    k = soft(k, np.ones(5) / 5)
    q = rs.copy()
    q[:, :2] *= k[:, None]
    return q

def plen(p: Points) -> float:
    return float(np.linalg.norm(np.diff(dense(p), axis=0), axis=1).sum())

def curved(ds: F64, d: F64, blur: int) -> F64:
    """how tightly a path bends (1/m); d: the way to each of its points"""
    t_ = unit(np.gradient(ds, axis=0))
    k = np.linalg.norm(np.gradient(t_, axis=0), axis=1) / (np.gradient(d) + 1e-12)
    return soft(k, np.ones(blur) / blur)

def resample(p: Points, n: int, bend: float = 0.14, tip: float = 2.4) -> tuple[F64, F64, float]:
    """n points along the path, denser in tight curves and at the tip"""
    ds = dense(p)
    d = way(ds)
    k = curved(ds, d, 25)
    ls = float(d[-1])
    t = d / ls
    rho = (1 + bend * np.minimum(k, 40) + tip * np.clip((t - 0.85) / 0.12, 0, 1)) * (1 + 2.3 * ss(1.47, 1.56, ds[:, 2]))
    c = added((rho[1:] + rho[:-1]) / 2 * np.diff(d))
    q = np.interp(np.linspace(0, 1, n), c / float(c[-1]), t)
    return read(q, t, ds), q, ls

def body_n(ps: F64, ax: float = 1.0) -> F64:
    """outward direction away from the body axis, blended into the hull normal on the head; ax: how much more it turns
    to the side"""
    o = unit(np.stack([ps[:, 0] * ax, ps[:, 1], np.zeros(len(ps))], 1))
    f = ss(1.46, 1.58, ps[:, 2])[:, None]
    return unit(o * (1 - f) + hull_n(ps) * f)

def frame(ps: F64, field: F64, hold: float = 1.0, twist: F64 | None = None) -> tuple[F64, F64, F64]:
    """tangent, side, normal. The normal follows `field` where that is well defined and is transported smoothly round
    curls"""
    tn = unit(np.gradient(ps, axis=0))
    fp = field - tn * (field * tn).sum(1, keepdims=True)
    m = np.linalg.norm(fp, axis=1)
    ns = np.zeros_like(ps)
    ns[0] = unit(fp[0])
    for i in range(1, len(ps)):
        n: F64 = ns[i - 1] - tn[i] * ns[i - 1].dot(tn[i])
        n = unit(n)
        f = unit(fp[i])
        c = hold * 0.35 * m[i] ** 4 * (1 if f.dot(n) > -0.2 else 0)
        ns[i] = unit(n * (1 - c) + f * c)
        ns[i] = unit(ns[i] - tn[i] * ns[i].dot(tn[i]))
    sd = np.cross(tn, ns)
    if twist is not None and np.any(twist):
        c, s = np.cos(twist)[:, None], np.sin(twist)[:, None]
        sd, ns = sd * c + ns * s, ns * c - sd * s
    return tn, sd, ns

@final
class Build:
    def __init__(self, ctx: Ctx) -> None:
        self.ctx: Ctx = ctx
        self.rng: np.random.Generator = np.random.default_rng(56)
        self.bags: dict[str, Bag] = {}
        self.paths: dict[str, Strand] = {}
        self.named: dict[str, Lock] = {}
        self.firm: set[tuple[str, int]] = set()  # (bag, number) of locks that puff() leaves where they are
        self.rims: list[Rim] = []

    def bag(self, k: str) -> Bag:
        return self.bags.setdefault(k, Bag())

    def points(self, e: Lock) -> F64:
        """the points of a finished lock as they lie in its bag, to be moved in place"""
        return self.bags[e.bag].points[e.index]

    def chain(
        self, name: str, p: Points, nodes: int, swing: Swing, group: str, t0: float = 0.0, dens: float = 0.09
    ) -> None:
        """dynamic chain along path p from fraction t0 to the tip; links get shorter inside the curls, so that a curl
        opens smoothly in the wind"""
        ds = dense(p)
        d = way(ds)
        rho = 1 + dens * np.minimum(curved(ds, d, 41), 30)
        c = added((rho[1:] + rho[:-1]) / 2 * np.diff(d))
        c0 = float(np.interp(t0 * float(d[-1]), d, c))
        q = np.interp(np.linspace(c0, float(c[-1]), nodes), c, d)
        _ = self.ctx.chain(
            name=name,
            parent="head",
            pts=read(q, d, ds),
            stiff=swing.stiff,
            damp=swing.damp,
            grav=swing.grav,
            wind=swing.wind,
            radius=swing.radius,
            group=group,
        )

    def chain_u(self, name: str, qs: F64) -> F64:
        """parameter on the chain for the points qs of a lock. The nearest point alone jumps inside a curl (and tears
        the skin there), so the whole lock is matched at once:
        smallest distance, with u rising as steadily as the arc length (dynamic programming over 160 places)"""
        p = self.nodes(name)
        p = smooth_nodes(p) if subdivided(name) and len(p) > 3 else p
        ks = len(p) - 1
        n = len(qs)
        m = 160
        u = np.linspace(0, 1, m)
        q = u * ks
        k = np.minimum(q.astype(int), ks - 1)
        c = p[k] + (q - k)[:, None] * (p[k + 1] - p[k])
        s_u = np.interp(q, np.arange(ks + 1), way(p))
        d = ((qs[:, None] - c[None]) ** 2).sum(-1) / 0.006**2
        ds = np.linalg.norm(np.diff(qs, axis=0), axis=1)
        up = s_u[None, :] - s_u[:, None]  # up[a,b]: chain length from place a to place b
        js: F64 = d[0].copy()
        back = np.zeros((n, m), int)
        for i in range(1, n):
            h = max(ds[i - 1], 1e-4)
            ts = ((up - h) / (h + 0.003)) ** 2 * (h / 0.012) * 5
            ts = np.where(up < -1e-9, 1e9, ts + np.maximum(0, up - 1.7 * h - 0.0025) * 4e4)
            x = js[:, None] + ts
            back[i] = x.argmin(0)
            js = x.min(0) + d[i] * min(1.0, h / 0.012)
        j = int(js.argmin())
        out = np.zeros(n)
        for i in range(n - 1, -1, -1):
            out[i] = u[j]
            j = back[i, j]
        if n > 4:
            g = np.array([0.25, 0.5, 0.25])
            out = np.maximum.accumulate(soft(out, g))
            out = soft(out, g)
        return out

    def nodes(self, name: str) -> F64:
        return self.ctx.chains[name].pts

    def skin(self, name: str, u: F64) -> Weights:
        """cubic B-spline weights over four links (Ctx.chain_w blends only two): curls unroll as one smooth arc
        instead of a saw-tooth. Short stiff chains keep chain_w"""
        ks = len(self.nodes(name)) - 1
        sub = subdivided(name) and ks > 2
        if not sub and ks < 6:
            return self.ctx.chain_w(name, u)
        if sub:
            ks *= SUB
        x = np.clip(u, 0, 1) * ks
        ws = np.zeros((ks, len(x)))
        for i in range(-2, ks + 2):
            d = np.abs(x - (i + 0.5))
            ws[min(max(i, 0), ks - 1)] += np.where(
                d < 1, 2 / 3 - d * d + d**3 / 2, np.where(d < 2, (2 - d) ** 3 / 6, 0)
            )
        ws /= ws.sum(0)
        return [
            (f"{name}.{k // SUB:02d}~{k % SUB}" if sub else f"{name}.{k:02d}", np.where(w > 1e-3)[0], w[w > 1e-3])
            for k, w in enumerate(ws)
            if (w > 1e-3).any()
        ]

    def steady_u(self, name: str, qs: F64, start: float | None = None) -> F64:
        """chain_u(), but the place on the chain never runs ahead of the hair: along the hair it moves on by no more
        than 1.25 times its length, and the slower the further beside the chain it hangs. Where a curl bends another
        way than its chain the nearest place skips ahead, and a curl of the chain that opens in the wind turns what
        hangs beside it on a wide circle: both would pull the rings apart. start: the place where its parent forked"""
        u = self.chain_u(name, qs)
        p = self.nodes(name)
        p = smooth_nodes(p) if subdivided(name) and len(p) > 3 else p
        g = np.linspace(0, 1, len(p))
        arc = way(p)
        a = np.interp(u, g, arc)
        d = np.linalg.norm(qs - read(a, arc, p), axis=1)
        h = 1.25 * np.linalg.norm(np.diff(qs, axis=0), axis=1) / (1 + 14.0 * d[1:])
        if start is not None:
            a[0] = np.interp(start, g, arc)
        for i in range(1, len(a)):
            a[i] = np.clip(a[i], a[i - 1], a[i - 1] + h[i - 1])
        return np.interp(a, arc, g)

    def held(self, name: str, qs: F64, start: float | None = None) -> tuple[F64, Held]:
        """the steady place on the chain of every point qs, and how much each of its bones holds them"""
        u = self.steady_u(name, qs, start)
        rows: Held = []
        for bn, ix, w in self.skin(name, u):
            full = np.zeros(len(qs))
            full[ix] = w
            rows.append((bn, full))
        return u, rows

    def lock(
        self,
        bag: str,
        p: Points,
        w: Profile,
        h: Profile = 0.3,
        sec: str = "mid",
        n: int = 36,
        style: Style = PLAIN,
    ) -> Lock:
        """p control points (root..tip); w half width: scalar or [(t,w),...]; h thickness/width ratio (scalar or
        table)"""
        bs = self.bag(bag)
        r, t, ls = resample(p, n, style.bend)

        def tab(q: Profile) -> F64:
            return np.full(n, float(q)) if isinstance(q, (int, float)) else along(t, q)

        fld = style.facing(r) if style.facing else body_n(r)
        _tns, s, ns = frame(r, fld, style.hold, tab(style.twist) if style.twist else None)
        ws = tab(w)
        if isinstance(w, (int, float)):
            # locks that leave another one begin and end as a point
            ws = ws * (
                np.interp(t, [0, 0.10, 0.35, 0.70, 0.88, 1], [style.root, 0.75, 1, 0.80, 0.42, 0])
                if style.root > 0.1
                else np.interp(
                    t, [0, 0.08, 0.20, 0.36, 0.54, 0.70, 0.83, 0.93, 1], [0, 0.18, 0.55, 1, 0.97, 0.82, 0.55, 0.26, 0]
                )
            )
        if wob := style.wob:
            f1, f2 = self.rng.random(2) * 6.28
            ws = ws * (1 + wob * (np.sin(f1 + t * ls * 17) + 0.6 * np.sin(f2 + t * ls * 39)) * ss(0.02, 0.25, t))
            r = r + s * (ws * wob * 1.3 * np.sin(f2 + t * ls * 13) * ss(0.05, 0.35, t) * (1 - ss(0.8, 1.0, t)))[:, None]
        if bag in BEHIND:
            r = off_skirt(r, 0.016 + 0.7 * ws)
        hs = ws * tab(h) * (0.62 if bag in HANGING else 0.85)
        kk = tab(style.k)
        x, y, u, nt = SEC[sec]
        m = len(x)
        a = x[None] * ws[:, None]
        kk = np.maximum(np.abs(kk), 1e-4) * np.where(kk < 0, -1, 1)
        ang = a * kk[:, None]
        lat = np.sin(ang) / kk[:, None]
        dn = -(1 - np.cos(ang)) / kk[:, None]
        yy = y[None] * hs[:, None]
        vs = (
            r[:, None]
            + s[:, None] * (lat + yy * np.sin(ang))[..., None]
            + ns[:, None] * (dn + yy * np.cos(ang))[..., None]
        )[:-1].reshape(-1, 3)
        vs = np.concatenate([vs, r[-1:]])
        nr = n - 1
        tip = nr * m
        base = bs.size
        i, j = np.meshgrid(np.arange(nr - 1), np.arange(m), indexing="ij")
        i, j = i.ravel(), j.ravel()
        j1 = (j + 1) % m
        q = np.stack([i * m + j, i * m + j1, (i + 1) * m + j1, (i + 1) * m + j], 1)
        # strand maps at true scale: x across in metres round the section, v = metres from the root. Towards the ends
        # the hairs draw together only half as much as the lock does, the others stop at its edge
        q0, v0 = self.rng.random(2)
        wt = 0.55 * ws.max() + 0.45 * ws
        us = q0 + u[None] * wt[:, None] / (hairlook.WMM / 1000)
        vv = v0 + t * ls / (hairlook.HMM / 1000)
        x01 = np.concatenate([(x[:nt] + 1) / 2, 1 + (1 - x[nt:]) / 2, [2.0]])
        uvq = np.stack(
            [
                np.stack([us[i, j], vv[i]], 1),
                np.stack([us[i, j + 1], vv[i]], 1),
                np.stack([us[i + 1, j + 1], vv[i + 1]], 1),
                np.stack([us[i + 1, j], vv[i + 1]], 1),
            ],
            1,
        )
        bot = j >= nt - 1
        hlq = np.stack(
            [
                np.stack([x01[j], t[i]], 1),
                np.stack([x01[j + 1], t[i]], 1),
                np.stack([x01[j + 1], t[i + 1]], 1),
                np.stack([x01[j], t[i + 1]], 1),
            ],
            1,
        )
        tn = tab(style.tone)
        under = style.under
        tq = np.stack([tn[i], tn[i], tn[i + 1], tn[i + 1]], 1)
        tq = np.where(bot[:, None], np.clip(tq + under, min(under, 0), 1), tq)
        kj = np.arange(m)
        r0 = (nr - 1) * m
        tri = np.stack([r0 + kj, r0 + (kj + 1) % m, np.full(m, tip)], 1)
        uvt = np.stack(
            [
                np.stack([us[-2, kj], np.full(m, vv[-2])], 1),
                np.stack([us[-2, kj + 1], np.full(m, vv[-2])], 1),
                np.stack([(us[-1, kj] + us[-1, kj + 1]) / 2, np.full(m, vv[-1])], 1),
            ],
            1,
        )
        hlt = np.stack(
            [
                np.stack([x01[kj], np.full(m, t[-2])], 1),
                np.stack([x01[kj + 1], np.full(m, t[-2])], 1),
                np.stack([(x01[kj] + x01[kj + 1]) / 2, np.ones(m)], 1),
            ],
            1,
        )
        bt = kj >= nt - 1
        last = float(tn[-1])
        tt = np.where(bt[:, None], np.clip(last + under, min(under, 0), 1), last) * np.ones((m, 3))
        bs.faces += [tuple(f) for f in (q + base).tolist()]
        bs.faces += [tuple(f) for f in (tri + base).tolist()]
        bs.faces.append(tuple(c + base for c in reversed(range(m))))
        bs.strands += [uvq.reshape(-1, 2), uvt.reshape(-1, 2), np.stack([us[0, :m][::-1], np.full(m, vv[0])], 1)]
        bs.place += [hlq.reshape(-1, 2), hlt.reshape(-1, 2), np.full((m, 2), (1.5, 0.0))]
        bs.tone += [tq.ravel(), tt.ravel(), np.full(m, float(np.clip(tn[0] + under, min(under, 0), 1)))]
        lw = (
            style.line
            * np.clip(ss(-0.001, style.tw_root, t), 0.0, 1) ** (1 if style.tw_root < 0.2 else 1.6)
            * np.clip((1 - t) / style.tw_tip, 0, 1) ** 0.75
        )
        lw = lw * np.clip(ws / 0.0045, 0.25, 1) ** 0.5
        bs.ink.append(np.r_[np.repeat(lw[:-1], m), 0.0])
        z0 = float(r[0, 2])
        a0, b0 = style.span if style.span is not None else ((0.0, 1.0) if z0 > 1.668 else (0.26, 1.0))
        rt = a0 + (b0 - a0) * t

        def per(q: F64) -> F64:
            return np.r_[np.repeat(q[:-1], m), q[-1]]

        end = np.minimum(ls * (1 - t), 0.3)
        melt = style.melt or (0.0, 0.055 if bag in HANGING else 0.0)
        mt = per(
            np.maximum(
                1 - ss(0, melt[0] + 1e-6, t * ls) if melt[0] else 0 * t,
                1 - ss(0, melt[1] + 1e-6, ls * (1 - t)) if melt[1] else 0 * t,
            )
        )
        bs.melt.append(mt)
        bs.start.append(per(np.minimum(t * ls, 0.1) if z0 > 1.668 and a0 < 0.01 else np.full(n, 0.1)))
        bs.hair.append(np.stack([per(rt), np.full(len(vs), self.rng.random()), per(end)], 1))
        bs.thin.append(per(1 - ss(0.0012, 0.0075, ws)))
        dx = np.roll(lat + yy * np.sin(ang), -1, 1) - np.roll(lat + yy * np.sin(ang), 1, 1)
        dy = np.roll(dn + yy * np.cos(ang), -1, 1) - np.roll(dn + yy * np.cos(ang), 1, 1)
        ph = np.arctan2(-dy, dx)
        ph = np.where(np.arange(m)[None] >= nt, np.arctan2(dy, -dx), ph)
        bs.turn.append(np.r_[np.clip(ph, -1.4, 1.4)[:-1].ravel(), 0.0])
        bs.light.append(np.full(len(vs), 1.0 if ws.max() < 0.0033 else 0.3 if ws.max() < 0.0044 else 0.0))
        # skin
        ring = np.r_[np.repeat(np.arange(nr), m), n - 1]
        chains, rigid = style.chains, style.rigid
        hw = np.zeros(n) if chains else np.ones(n)
        if chains and rigid is not None:
            hw = ss(rigid[0], rigid[1], r[:, 2])
            hw = np.maximum.accumulate(hw[::-1])[::-1]

        def put(bn: str, wr: F64) -> None:
            w_: F64 = wr[ring]
            q_ = w_ > 1e-4
            if q_.any():
                bs.weights.setdefault(bn, []).append((base + np.where(q_)[0], w_[q_]))

        if hw.max() > 1e-4:
            put("head", np.where(hw > 1e-4, hw, 0.0))
        hw = np.where(hw > 1e-4, hw, 0.0)
        if isinstance(chains, str) and style.steady:
            for bn, w_ in self.held(chains, r)[1]:
                put(bn, w_ * (1 - hw))
        elif chains:
            for nm, cw in [(chains, 1.0)] if isinstance(chains, str) else chains:
                for bn, ix, ww in self.skin(nm, self.chain_u(nm, r)):
                    full = np.zeros(n)
                    full[ix] = ww
                    put(bn, full * cw * (1 - hw))
        bs.points.append(vs)
        bs.size += len(vs)
        return Lock(
            bag=bag,
            index=len(bs.points) - 1,
            sec=SEC[sec],
            rings=n,
            line=r,
            share=t,
            side=s,
            width=ws,
            height=hs,
            length=ls,
        )

    def renorm(self) -> None:
        """tiny weights were dropped: renormalise every bag"""
        for bs in self.bags.values():
            tot = np.zeros(bs.size)
            for q in bs.weights.values():
                for i, w in q:
                    np.add.at(tot, i, w)
            bs.weights = {b: [(i, w / tot[i]) for i, w in q] for b, q in bs.weights.items()}

    def at(self, name: str, q: F64) -> tuple[F64, F64, F64, F64]:
        """points, tangent, side, normal on a main lock at fractions q (extrapolated straight beyond the tip)"""
        d = self.paths[name]
        ds = d.line[::4]
        tt = np.linspace(0, 1, len(ds))
        if d.axes is None:
            d.axes = frame(ds, d.facing(ds))
        tn, sd, nn = (read(np.minimum(q, 1), tt, v) for v in d.axes)
        c = read(np.minimum(q, 1), tt, ds) + np.maximum(q - 1, 0)[:, None] * d.length * tn
        return c, tn, sd, nn
