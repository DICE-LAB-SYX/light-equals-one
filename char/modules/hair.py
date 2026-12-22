from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
import itertools
import math
import os
from typing import Final, NamedTuple, final

from char.lib import facedraw, flower, hairlook, toon
from char.lib.rig import ROUND, SUB, Ctx, Faces, Weights, smooth_nodes, subdivided, sweep
from common.bl import layer, mesh, uv
from common.kinds import F64, U8, Ints, Point
from common.paths import ROOT
from common.say import say

import bpy
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, RectBivariateSpline
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, minimum_filter

R_: Final[str] = ROOT
TEX: Final[str] = R_ + "/char/tex/hair"

type Points = F64 | Sequence[Sequence[float] | F64]
type Span = tuple[float, float]
# (place, value) in rising places; a Profile may also be one value for the whole length
type Table = Sequence[tuple[float, float]]
type Profile = float | Table
# points -> the direction in which the face of a lock looks there
type Facing = Callable[[F64], F64]
# (share of the length, place across -1..1) -> extra lift in metres
type Edge = Callable[[F64, F64], F64]
# one chain, or several with their shares
type Chains = str | Sequence[tuple[str, float]] | None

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

def solid(o: bpy.types.Object) -> BVHTree:
    """the surface of a finished part, for rays"""
    me = mesh(o)
    return BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons])

def joined(ws: dict[str, list[tuple[Ints, F64]]]) -> Weights:
    """what every bone holds, gathered over all pieces"""
    return [(bn, np.concatenate([i for i, _ in q]), np.concatenate([w for _, w in q])) for bn, q in ws.items()]

def part_of(ctx: Ctx, name: str) -> bpy.types.Object | None:
    return next((o for o in ctx.objs if o.name == name), None)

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

def az(deg: float, z: float = C0[2], off: float = 0.0) -> F64:
    """point at azimuth deg (0 = back, 90 = her left, -90 = her right, 180 = front) on the hull at height z"""
    t = math.radians(deg)
    s, c = math.sin(t), math.cos(t)
    b = HBB if c > 0 else HBF
    r = 1 / math.sqrt((s / HA) ** 2 + (c / b) ** 2)
    ps = np.array([r * s, C0[1] + r * c, z])
    if z > C0[2]:
        k = math.sqrt(max(0, 1 - ((z - C0[2]) / HC) ** 2))
        ps = on_hull(np.array([C0 + np.array([s * k * HA, c * b * k, z - C0[2]])]))[0]
    return ps + hull_n(ps) * off

def skullpath(root: F64, target: F64, n: int = 5) -> F64:
    """great-circle-like path over the skull from root to target (both near the hull)"""
    da, db = unit(root - C0), unit(target - C0)
    w = math.acos(float(np.clip(da.dot(db), -1, 1)))
    out = [
        C0 + (da * math.sin((1 - t) * w) + db * math.sin(t * w)) / max(math.sin(w), 1e-6) * 0.1
        for t in np.linspace(0, 1, n, endpoint=False).tolist()
    ]
    out.append(C0 + db * 0.1)
    return on_hull(np.array(out))

# ------------------------------------------------------------------ cached pictures (ribbons; the strand maps of the
# hair are made in hairlook.py)
VER: Final[str] = "w3"

def _put(p: str, arr: U8) -> str:
    from PIL import Image

    os.makedirs(TEX, exist_ok=True)
    t = f"{p}.{os.getpid()}.tmp.png"
    Image.fromarray(arr).save(t)
    try:
        os.replace(t, p)
    except OSError:
        os.remove(t)
    return p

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
    # thin bands without a step at the border
    "flat": _sec(15, 3, 0.0, 2.0, 0.80, 0.30, 0.0),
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
    offm: Table | None = None  # extra lift along the normal by the way from the root, both in metres
    # which part of the whole hair this lock covers, 0 parting .. 1 tip (None: found from where its root sits)
    span: Span | None = None
    melt: Span | None = None  # metres over which (root, tip) dissolve into single hairs
    wob: float = 0.0  # how unevenly wide the lock is
    # surface of the hair below: where the lock goes under it, its strands end one by one and not along a hard line
    sink: BVHTree | None = None

PLAIN: Final[Style] = Style()

@final
@dataclass(slots=True)
class Lock:
    """a finished lock: its place in its bag, and per ring of points its middle, side, normal and measures"""

    bag: str
    index: int
    sec: str
    rings: int  # the last one is the tip, a single point
    line: F64
    share: F64  # of the length
    side: F64
    normal: F64
    width: F64
    height: F64
    tone: F64
    length: float
    span: Span
    style: Style

    def rows(self) -> tuple[int, int]:
        """rings before the tip, points in each"""
        return self.rings - 1, len(SEC[self.sec].x)

@final
@dataclass(slots=True)
class Strand:
    """middle line of a big lock, from which smaller ones branch off"""

    line: F64
    length: float
    facing: Facing
    rigid: Span | None = None
    width: float = 0.0
    tone: Profile = 0.0
    bag: str = "back"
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

    line: F64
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

def swirl(ps: F64, t0: float, deg: float, n: int = 240) -> F64:
    """turn the end of a path (beyond fraction t0) round the vertical axis, so that curls open in different
    directions"""
    ds = dense(ps, n)
    k = int(t0 * (n - 1))
    t = np.clip((np.arange(n) / (n - 1) - t0) / (1 - t0), 0, 1)
    a = np.radians(deg) * t * t * (3 - 2 * t)
    d = ds - ds[k]
    c, q = np.cos(a), np.sin(a)
    rs = np.stack([d[:, 0] * c - d[:, 1] * q, d[:, 0] * q + d[:, 1] * c, d[:, 2]], 1)
    ds = np.where((np.arange(n) > k)[:, None], ds[k] + rs, ds)
    return ds[np.r_[0 : n - 1 : 6, n - 1]]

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

def body_n(ps: F64) -> F64:
    """outward direction away from the body axis, blended into the hull normal on the head"""
    o = unit(np.stack([ps[:, 0], ps[:, 1], np.zeros(len(ps))], 1))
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

LONG: Final[tuple[str, ...]] = ("back", "mid", "inner", "front", "wisp", "stray", "fly")

def dive(vs: F64, ns: F64, m: int, tree: BVHTree) -> F64:
    """1 for the points of a lock that lie on or under the surface `tree`, 0 from .8 mm above it (or where there is
    nothing); it rises over the last four rings before such a place, so the strands taper out"""
    o = np.zeros(len(vs))
    for i in range(len(vs)):
        n: F64 = ns[min(i // m, len(ns) - 1)]
        if (h := strike(tree, vs[i] + n * 0.030, -n, 0.055)) is not None:
            o[i] = 1 - ss1(0.0001, 0.0008, h - 0.030)
    rows = o[: len(vs) // m * m].reshape(-1, m)
    r = rows.copy()
    for k in range(1, 5):
        # not where it comes out again: there the lock above covers its beginning
        r[:-k] = np.maximum(r[:-k], rows[k:] * (1 - k / 5))
    o[: r.size] = r.ravel()
    return o

@final
class Build:
    def __init__(self, ctx: Ctx) -> None:
        self.ctx: Ctx = ctx
        self.rng: np.random.Generator = np.random.default_rng(56)
        self.bags: dict[str, Bag] = {}
        self.paths: dict[str, Strand] = {}
        self.log: list[Lock] = []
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
        long = bag.replace("_f", "") in LONG
        melt = ((0.0, 0.055) if long else (0.0, 0.0)) if style.melt is None else style.melt
        bs = self.bag(bag)
        r, t, ls = resample(p, n, style.bend)

        def tab(q: Profile) -> F64:
            return np.full(n, float(q)) if isinstance(q, (int, float)) else along(t, q)

        fld = style.facing(r) if style.facing else body_n(r)
        _tns, s, ns = frame(r, fld, style.hold, tab(style.twist) if style.twist else None)
        if offm := style.offm:
            lift = PchipInterpolator([a for a, _ in offm], [b for _, b in offm])
            r = r + ns * lift(np.minimum(t * ls, offm[-1][0]))[:, None]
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
        if long and bag != "front":
            r = off_skirt(r, 0.016 + 0.7 * ws)
        hs = ws * tab(h) * (0.62 if long else 0.85)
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
        mt = per(
            np.maximum(
                1 - ss(0, melt[0] + 1e-6, t * ls) if melt[0] else 0 * t,
                1 - ss(0, melt[1] + 1e-6, ls * (1 - t)) if melt[1] else 0 * t,
            )
        )
        bs.melt.append(mt if style.sink is None else np.maximum(mt, dive(vs, ns, m, style.sink)))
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
        if chains:
            for nm, cw in [(chains, 1.0)] if isinstance(chains, str) else chains:
                for bn, ix, ww in self.skin(nm, self.chain_u(nm, r)):
                    full = np.zeros(n)
                    full[ix] = ww
                    put(bn, full * cw * (1 - hw))
        bs.points.append(vs)
        bs.size += len(vs)
        made = Lock(
            bag=bag,
            index=len(bs.points) - 1,
            sec=sec,
            rings=n,
            line=r,
            share=t,
            side=s,
            normal=ns,
            width=ws,
            height=hs,
            tone=tn,
            length=ls,
            span=(a0, b0),
            style=style,
        )
        self.log.append(made)
        return made

    def strand(
        self,
        e: Lock,
        x0: float,
        x1: float,
        a: float,
        b: float,
        w: float,
        spread: float = 0.0,
        lift0: float = 0.0,
        lift1: float = 0.0,
        curl: float = 0.0,
        seed: int = 0,
        line: float = 0.55,
        h: float = 0.55,
        sec: str = "thin",
        n: int | None = None,
        wave: float = 0.0012,
        sink: float = 0.18,
        bag: str | None = None,
    ) -> Lock:
        """a fine strand lying on lock `e` (an entry of the log) between fractions a..b: x = place across the lock
        (-1..1); spread and lift are metres reached at its end"""
        rng = np.random.default_rng(9000 + seed)
        m = 16
        q = np.linspace(a, b, m)
        g = np.linspace(0, 1, m)
        qc = np.minimum(q, 1)
        r, sd, nn = (read(qc, e.share, v) for v in (e.line, e.side, e.normal))
        te = unit(e.line[-1] - e.line[-3])
        ws = np.interp(qc, e.share, e.width)
        hh = np.interp(qc, e.share, e.height)
        x = x0 + (x1 - x0) * g
        top = np.clip(1 - np.abs(np.clip(x, -1, 1)) ** 2.5, 0, 1) ** 0.62
        ph = rng.random(2) * 6.28
        run = ss(0, 0.25, g)
        p = (
            r
            + te * (np.maximum(q - 1, 0) * e.length)[:, None]
            + sd
            * (x * ws + spread * g**1.7 + curl * np.clip(g - 0.5, 0, 1) ** 2 + wave * run * np.sin(ph[0] + g * 8))[
                :, None
            ]
            + nn
            * (
                top * hh
                - sink * w
                + (lift0 + (lift1 - lift0) * g**1.4) * run
                - 0.0032 * (1 - run)
                + wave * 0.4 * run * np.sin(ph[1] + g * 6)
            )[:, None]
        )
        t0 = float(np.interp((a + b) / 2, e.share, e.tone))
        p0, p1 = e.span
        return self.lock(
            bag=bag or e.bag,
            p=p,
            w=[(0, 0), (0.10, w * 0.7), (0.35, w), (0.72, w * 0.8), (0.90, w * 0.42), (1, 0)],
            h=h,
            sec=sec,
            n=n or int(16 + 30 * (b - a)),
            style=Style(
                chains=e.style.chains,
                rigid=e.style.rigid,
                tone=min(1.0, t0 + rng.uniform(-0.04, 0.10)),
                line=line,
                twist=[(0, 0), (1, rng.normal(0, 0.5))],
                under=min(e.style.under, 0.45),
                tw_root=0.30,
                tw_tip=0.30,
                span=(p0 + (p1 - p0) * a, p0 + (p1 - p0) * min(b, 1.0)),
            ),
        )

    def renorm(self) -> None:
        """tiny weights were dropped: renormalise every bag"""
        for bs in self.bags.values():
            tot = np.zeros(bs.size)
            for q in bs.weights.values():
                for i, w in q:
                    np.add.at(tot, i, w)
            bs.weights = {b: [(i, w / tot[i]) for i, w in q] for b, q in bs.weights.items()}

    def main(
        self,
        name: str,
        p: Points,
        hw: Table,
        swing: Swing,
        nodes: int = 11,
        bag: str = "back",
        group: str = "hair_back",
        t0z: float = 1.575,
        rigid: Span = (1.49, 1.590),
        n: int = 64,
        sec: str = "wide",
        h: Profile = 0.34,
        sw: Span | None = None,
        cut: float = 1.0,
        facing: Facing | None = None,
        tone: Profile = 0.0,
        twist: Profile = 0.0,
        k: Profile = 0.0,
        under: float = 0.6,
        tw_tip: float = 0.16,
        offm: Table | None = None,
        melt: Span | None = None,
        wob: float = 0.055,
    ) -> Lock:
        """a big readable lock that owns a chain; cut: fraction of the path after which its parts go on alone (see
        part)"""
        ps = np.asarray(p, float)
        if sw is not None:
            ps = swirl(ps, *sw)
        d = dense(ps)
        t0 = float(np.argmin(np.abs(d[:, 2] - t0z))) / (len(d) - 1) if d[0, 2] > t0z else 0.0
        self.chain(name, ps, nodes, swing, group, t0)
        qs = ps if cut >= 1 else d[np.r_[0 : int(cut * (len(d) - 1)) : 6, int(cut * (len(d) - 1))]]

        def tb(q: Profile) -> Profile:
            if cut >= 1 or isinstance(q, (int, float)):
                return q
            end = float(np.interp(cut, [a for a, _ in q], [b for _, b in q]))
            return [*((a / cut, b) for a, b in q if a < cut), (1.0, end)]

        hc = (
            hw
            if cut >= 1
            else [*((a / cut, b * (1 - ss1(cut - 0.24, cut, a))) for a, b in hw if a < cut - 0.03), (1.0, 0.0)]
        )
        r = self.lock(
            bag=bag,
            p=qs,
            w=hc,
            h=tb(h),
            sec=sec,
            n=int(n * (0.25 + 0.75 * cut)),
            style=Style(
                chains=name,
                rigid=rigid,
                tone=tb(tone),
                under=under,
                facing=facing,
                twist=tb(twist),
                k=tb(k),
                tw_tip=tw_tip,
                offm=offm,
                span=None if cut >= 1 else (0.0, cut) if ps[0, 2] > 1.668 else (0.26, 0.26 + 0.74 * cut),
                melt=melt,
                wob=wob,
            ),
        )
        self.named[name] = r
        self.paths[name] = Strand(
            line=d,
            length=plen(ps),
            facing=facing or body_n,
            rigid=rigid,
            width=max(q for _, q in hw),
            tone=tone,
            bag=bag,
        )
        return r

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

    def peel(
        self,
        name: str,
        x0: float,
        x1: float,
        d0: float,
        d1: float,
        a: float,
        b: float,
        w: float,
        seed: int = 0,
        bag: str = "back",
        wave: float = 0.0035,
        pw: float = 1.6,
        curl: float = 0.0,
        h: Profile = 0.45,
        tone: Profile = 0.0,
        n: int | None = None,
        line: float = 1.0,
        sec: str | None = None,
        sw: Span | None = None,
        close: float = 0.0,
        under: float = 0.6,
        melt: Span = (0.055, 0.055),
        wob: float = 0.10,
    ) -> Lock:
        """a smaller lock that leaves main lock `name` between fractions a..b: lateral offsets x0->x1, normal offsets
        d0->d1 (metres); curl bends the end in its own plane; close: how much of the offset is taken back towards the
        end"""
        rng = np.random.default_rng(3000 + seed)
        q = np.linspace(a, b, 14)
        f = np.linspace(0, 1, 14) ** pw
        c, _tn, sd, nn = self.at(name, q)
        ph = rng.random(2) * 6.28
        g = np.linspace(0, 1, 14)
        cl = 1 - close * ss(0.45, 1.0, g)
        p = (
            c
            + sd
            * ((x0 + (x1 - x0) * f) * cl + wave * np.sin(ph[0] + g * 7) * f + curl * np.clip(g - 0.55, 0, 1) ** 2)[
                :, None
            ]
            + nn * ((d0 + (d1 - d0) * f) * cl + wave * 0.8 * np.sin(ph[1] + g * 6) * f)[:, None]
        )
        r = self.paths[name].rigid
        if sw:
            p = swirl(p, *sw)
        return self.lock(
            bag=bag,
            p=p,
            w=w,
            h=h,
            sec=sec or ("mid" if w > 0.0065 else "thin"),
            n=n or int(28 + 48 * (b - a)),
            style=Style(
                chains=name,
                rigid=r if r and p[0, 2] > r[0] else None,
                tone=tone,
                under=under,
                line=line,
                twist=[(0, 0), (1, rng.normal(0, 0.6))],
                tw_root=0.36,
                root=0.06,
                span=(max(a, 0.0), min(b, 1.0)),
                melt=melt,
                wob=wob,
            ),
        )

    def between(
        self,
        a_: str,
        b_: str,
        be0: float,
        be1: float,
        a: float,
        b: float,
        w: float,
        seed: int = 0,
        bag: str = "back",
        lift: float = 0.0,
        lift1: float | None = None,
        wave: float = 0.0040,
        h: float = 0.42,
        tone: Profile = 0.0,
        line: float = 1.0,
        sw: Span | None = None,
        under: float = 0.6,
        root: float = 0.06,
    ) -> Lock:
        """a lock that runs between two main locks and is skinned to both, so the body stays closed when the hair
        streams"""
        rng = np.random.default_rng(5000 + seed)
        q = np.linspace(a, b, 15)
        g = np.linspace(0, 1, 15)
        be = be0 + (be1 - be0) * g**1.3
        x, _t1, s1, n1 = self.at(a_, q)
        y, _t2, _s2, n2 = self.at(b_, q)
        ph = rng.random(2) * 6.28
        nn = unit(n1 * (1 - be[:, None]) + n2 * be[:, None])
        l1 = lift if lift1 is None else lift1
        p = (
            x * (1 - be[:, None])
            + y * be[:, None]
            + nn * (lift + (l1 - lift) * g + wave * np.sin(ph[0] + g * 6) * g)[:, None]
            + s1 * (wave * np.sin(ph[1] + g * 7) * g)[:, None]
        )
        bm = float(be.mean())
        r = self.paths[a_].rigid
        if sw:
            p = swirl(p, *sw)
        return self.lock(
            bag=bag,
            p=p,
            w=w,
            h=h,
            sec="mid" if w > 0.0065 else "thin",
            n=int(30 + 50 * (b - a)),
            style=Style(
                chains=[(a_, 1 - bm), (b_, bm)],
                rigid=r if r and p[0, 2] > r[0] else None,
                tone=tone,
                under=under,
                line=line,
                twist=[(0, 0), (1, rng.normal(0, 0.5))],
                tw_root=0.36,
                root=root,
                span=(max(a, 0.0), min(b, 1.0)),
                melt=(0.055, 0.055),
                wob=0.10,
            ),
        )

    def part(
        self,
        name: str,
        seed: int,
        n: int = 3,
        a: Span = (0.20, 0.42),
        e: Span = (0.77, 1.08),
        spread: float = 1.3,
        w: Span = (0.30, 0.58),
        turn: float = 42,
        under: float = 0.4,
    ) -> None:
        """the lower half of a big lock comes apart into n pointed locks of different width and length; they start
        inside it, cross each other and end apart"""
        r = np.random.default_rng(7000 + seed)
        d = self.paths[name]
        ws = d.width
        xs = np.linspace(-0.60, 0.60, n) + r.uniform(-0.12, 0.12, n)
        lay = r.permutation(n) - (n - 1) / 2
        tn = (
            float(d.tone)
            if isinstance(d.tone, (int, float))
            else float(np.interp(0.7, [q for q, _ in d.tone], [v for _, v in d.tone]))
        )
        ends = np.linspace(*e, n)[r.permutation(n)]
        for i in range(n):
            x1 = xs[i] * spread + r.normal(0, 0.16)
            x1 = -x1 * 0.7 if r.random() < 0.25 else x1
            a0 = r.uniform(*a)
            wi = ws * r.uniform(*w)
            # drawn one after the other, in this order
            d1 = lay[i] * 0.0065 + r.uniform(-0.003, 0.007)
            close = float(r.choice([0.90, 0.80, 0.68, 0.35]))
            deg = r.uniform(-turn, turn)
            tone = tn + 0.10 * ((n - 1) / 2 - lay[i]) / max(n - 1, 1) * 2 + r.uniform(-0.03, 0.05)
            _ = self.peel(
                name=name,
                x0=xs[i] * ws * 0.7,
                x1=x1 * ws,
                d0=-0.003,
                d1=d1,
                a=a0,
                b=float(ends[i]),
                w=wi,
                seed=seed * 10 + i,
                bag=d.bag,
                wave=0.0045,
                pw=1.35,
                h=[(0, 0.20), (0.6, 0.26), (1, 0.45)],
                tone=min(1.0, max(0.0, tone)),
                n=int(24 + 44 * (ends[i] - a0)),
                line=0.8,
                sw=(0.55, deg),
                close=close,
                under=under,
            )

# main lock | offset across at the root and at the tip (metres) | length as a share of the main lock | half width |
# how far the tip stands off
LAYERS: Final[list[tuple[str, float, float, float, float, float]]] = [
    ("R1", -0.002, -0.013, 0.300, 0.0105, 0.0020),
    ("L1", 0.002, 0.015, 0.235, 0.0095, 0.0022),
    ("R2", 0.000, 0.008, 0.255, 0.0090, 0.0020),
    ("L2", -0.002, -0.010, 0.345, 0.0105, 0.0020),
    ("R3", -0.002, -0.006, 0.215, 0.0095, 0.0004),
    ("L3", -0.001, -0.010, 0.285, 0.0090, 0.0016),
    ("R5", 0.002, 0.008, 0.330, 0.0085, 0.0014),
    ("L5", -0.002, 0.002, 0.250, 0.0080, 0.0014),
    ("R2", 0.006, 0.015, 0.400, 0.0070, 0.0020),
    ("L1", -0.005, -0.012, 0.420, 0.0075, 0.0022),
    ("R1", 0.003, -0.006, 0.205, 0.0030, 0.012),
    ("L1", 0.000, 0.005, 0.180, 0.0026, 0.011),
    ("R1", 0.001, 0.012, 0.270, 0.0034, 0.014),
    ("L2", 0.004, -0.004, 0.300, 0.0032, 0.013),
    ("R2", -0.002, 0.004, 0.185, 0.0024, 0.004),
    ("L1", 0.004, -0.008, 0.330, 0.0030, 0.014),
]

def layers(b: Build) -> None:
    """shorter locks on the long hair behind. Like the big ones they spring from the parting, so nobody sees where
    they begin; they lie on what is below them with their whole width and end in points at different heights that
    stand a little away from it. So from behind one sees strands, one over the other, and in profile and against the
    light the outline comes apart into a few of them instead of running down like a helmet. Each rides on the chain of
    the big lock it lies on, not of the one it was drawn along; from the front they are hidden"""
    ts = [surface(b, ("back",))]
    own = b.bags["back"].owners()
    rides = {
        e.index: e.style.chains
        for e in b.log
        if e.bag == "back" and isinstance(e.style.chains, str) and e.style.chains.startswith("hair_b")
    }
    for i, (k, x0, x1, e, w, out) in enumerate(LAYERS):
        nm = "hair_b" + k
        ls = b.paths[nm].length
        a = 0.0110 / ls
        fine = w < 0.005
        g = np.linspace(0, 1, 20)
        cs, _, sd, nn = b.at(nm, a + (e - a) * g)
        p = cs + sd * (x0 + (x1 - x0) * g**1.5 + 0.0030 * np.sin(1.3 + g * 4.2 + i) * ss(0.12, 0.5, g))[:, None]
        met = [ts[0].ray_cast((q + k_ * 0.05).tolist(), (-k_).tolist(), 0.09)[2] for q, k_ in zip(p[8:], nn[8:])]
        on = [c for f in met if f is not None and (c := rides.get(int(own[f])))]
        nm = max(set(on), key=on.count) if on else nm
        say("HAIR layer", i, k, "rides on", nm)
        o = b.lock(
            bag="back",
            p=p,
            w=[
                (0, w * 0.35),
                (0.12, w * 0.62),
                (0.28, w * 0.94),
                (0.42, w),
                (0.60, w * 0.90),
                (0.79, w * 0.55),
                (0.92, w * 0.19),
                (1, 0),
            ],
            h=[(0, 0.05), (0.2, 0.07), (0.45, 0.13), (1, 0.34)] if not fine else [(0, 0.20), (0.3, 0.30), (0.6, 0.42)],
            sec="thin" if fine else "leaf",
            n=30 if fine else 46,
            style=Style(
                chains=nm,
                rigid=b.paths[nm].rigid,
                k=[(0, 8), (0.4, 5), (1, 2)],
                tone=[(0, 0.04), (0.3, 0), (1, 0.03)],
                under=0.4,
                line=0.5 if fine else 0.75,
                tw_root=0.16,
                tw_tip=0.12,
                melt=(0.0, 0.0),
                span=(a, min(1.0, e * 1.2)),
                wob=0.05,
                bend=0.10,
            ),
        )
        vs = b.points(o)
        x, y = SEC[o.sec][:2]
        n, m = o.rows()
        qs = vs[: n * m].reshape(n, m, 3)
        tip = vs[n * m] - qs[-1].mean(0)
        ns = o.normal[:n]
        fs = np.zeros((n, m))
        s_ = o.share[:n] * o.length
        up = np.interp(s_, [0, 0.006, 0.018], [-0.0030, -0.0006, 0.0001]) + out * ss(0.30, 1.12, o.share[:n]) ** 1.3
        # on the crown its borders go down into what lies below: no step in the outline of the head
        rim = 0.00035 * np.abs(np.clip(x, -1, 1))[None] ** 5 * ss(0.170, 0.110, s_)[:, None]

        for u in range(n):
            for v in range(m):
                h = [q for t in ts if (q := strike(t, qs[u, v] + ns[u] * 0.05, -ns[u], 0.09)) is not None]
                fs[u, v] = 0.05 - min(h) if h else np.nan
        fs = np.where(np.isfinite(fs), fs, np.nanmedian(fs))
        fs = gaussian_filter(fs, (1.4, 0.7), mode=("nearest", "wrap"))
        qs = qs + ns[:, None] * (fs + up[:, None] - rim + y[None] * o.height[:n, None])[..., None]
        vs[: n * m] = qs.reshape(-1, 3)
        vs[n * m] = qs[-1].mean(0) + tip
        b.named[("Z" if fine else "Y") + str(i)] = o
        ts.append(surface(b, ("back",), keep={("back", o.index)}))

def flyaways(b: Build) -> None:
    """a few single hairs that stand away from the outline of the long hair: none on the crown, no two alike. They
    leave the big locks near the ears and hang on their chains"""
    for i, (k, x0, x1, d0, d1, a, e, w, cu) in enumerate(
        [
            ("R6", -0.010, -0.024, 0.001, 0.013, 0.31, 0.56, 0.00080, 0.03),
            ("R3", -0.004, 0.010, 0.002, 0.017, 0.17, 0.50, 0.00072, -0.03),
            ("R5", 0.012, 0.004, 0.001, 0.010, 0.20, 0.41, 0.00055, 0.02),
            ("L2", 0.010, -0.002, 0.001, 0.014, 0.18, 0.49, 0.00070, 0.03),
            ("L3", -0.012, -0.020, 0.002, 0.009, 0.23, 0.45, 0.00055, -0.02),
            ("L1", 0.004, 0.016, 0.001, 0.010, 0.26, 0.52, 0.00060, -0.03),
        ]
    ):
        _ = b.peel(
            name="hair_b" + k,
            x0=x0,
            x1=x1,
            d0=d0,
            d1=d1,
            a=a,
            b=e,
            w=w,
            seed=8100 + i,
            bag="fly_f",
            sec="hair",
            n=30,
            h=1.0,
            wave=0.004,
            pw=1.5,
            curl=cu,
            close=0.35,
            melt=(0.0, 0.0),
            line=0.0,
            wob=0.0,
            under=0.1,
            tone=[(0, 0.3), (0.25, 0), (1, 0)],
        )

# ------------------------------------------------------------------ the hairdo
SOFT: Final[Swing] = Swing(stiff=0.055, damp=0.05, grav=0.55, wind=1.15, radius=0.018)
MID: Final[Swing] = Swing(stiff=0.06, damp=0.05, grav=0.6, wind=1.0, radius=0.018)
INN: Final[Swing] = Swing(stiff=0.08, damp=0.06, grav=0.7, wind=0.75, radius=0.02)
FAN: Final[Swing] = Swing(stiff=0.05, damp=0.045, grav=0.5, wind=1.3, radius=0.014)
SIDE: Final[Swing] = Swing(stiff=0.075, damp=0.06, grav=0.7, wind=0.95, radius=0.013)
FRI: Final[Swing] = Swing(stiff=0.50, damp=0.14, grav=0.15, wind=0.40, radius=0.008)
FRA: Final[Swing] = Swing(stiff=0.30, damp=0.10, grav=0.3, wind=0.6, radius=0.010)
# lower parts of the big locks on her left, metres: x from the sheet's back/front view, y from its side view
B1: Final[list[Point]] = [
    (0.019, 0.146, 1.50),
    (0.023, 0.161, 1.43),
    (0.032, 0.188, 1.35),
    (0.049, 0.222, 1.27),
    (0.076, 0.262, 1.19),
    (0.107, 0.302, 1.10),
    (0.131, 0.335, 1.02),
    (0.138, 0.345, 0.968),
    (0.128, 0.335, 0.936),
    (0.106, 0.306, 0.924),
    (0.082, 0.276, 0.936),
]
B2: Final[list[Point]] = [
    (0.056, 0.134, 1.50),
    (0.063, 0.151, 1.42),
    (0.079, 0.178, 1.33),
    (0.102, 0.212, 1.23),
    (0.133, 0.250, 1.14),
    (0.160, 0.285, 1.05),
    (0.173, 0.315, 0.97),
    (0.168, 0.324, 0.915),
    (0.148, 0.304, 0.877),
    (0.116, 0.270, 0.865),
    (0.082, 0.238, 0.881),
]
B3: Final[list[Point]] = [
    (0.083, 0.112, 1.50),
    (0.092, 0.132, 1.42),
    (0.106, 0.158, 1.33),
    (0.125, 0.190, 1.23),
    (0.150, 0.225, 1.13),
    (0.172, 0.252, 1.04),
    (0.184, 0.266, 0.96),
    (0.178, 0.262, 0.898),
    (0.156, 0.236, 0.852),
    (0.124, 0.200, 0.832),
    (0.094, 0.170, 0.846),
]
B4: Final[list[Point]] = [
    (0.086, 0.088, 1.56),
    (0.095, 0.098, 1.50),
    (0.106, 0.118, 1.42),
    (0.121, 0.145, 1.33),
    (0.143, 0.180, 1.22),
    (0.170, 0.220, 1.11),
    (0.192, 0.262, 1.01),
    (0.198, 0.296, 0.93),
    (0.192, 0.308, 0.87),
    (0.176, 0.292, 0.812),
    (0.150, 0.262, 0.782),
    (0.118, 0.230, 0.788),
]
B5: Final[list[Point]] = [
    (0.103, 0.074, 1.50),
    (0.113, 0.098, 1.42),
    (0.130, 0.130, 1.33),
    (0.154, 0.172, 1.22),
    (0.183, 0.222, 1.11),
    (0.206, 0.272, 1.01),
    (0.218, 0.314, 0.92),
    (0.215, 0.334, 0.85),
    (0.200, 0.322, 0.785),
    (0.172, 0.290, 0.748),
    (0.138, 0.254, 0.753),
]
F3: Final[list[Point]] = [
    (0.106, 0.062, 1.50),
    (0.118, 0.086, 1.43),
    (0.140, 0.114, 1.35),
    (0.178, 0.140, 1.265),
    (0.230, 0.162, 1.175),
    (0.284, 0.180, 1.09),
    (0.334, 0.196, 1.02),
    (0.371, 0.210, 0.95),
    (0.387, 0.215, 0.88),
    (0.379, 0.204, 0.815),
    (0.352, 0.176, 0.770),
    (0.314, 0.138, 0.756),
    (0.280, 0.110, 0.772),
]
F2: Final[list[Point]] = [
    (0.090, 0.068, 1.56),
    (0.100, 0.074, 1.50),
    (0.114, 0.094, 1.44),
    (0.150, 0.124, 1.365),
    (0.195, 0.143, 1.285),
    (0.240, 0.154, 1.21),
    (0.290, 0.164, 1.15),
    (0.340, 0.174, 1.105),
    (0.386, 0.186, 1.06),
    (0.420, 0.196, 1.01),
    (0.429, 0.196, 0.965),
    (0.414, 0.182, 0.938),
    (0.388, 0.160, 0.942),
]
M1: Final[list[Point]] = [
    (0.048, 0.125, 1.53),
    (0.050, 0.140, 1.42),
    (0.060, 0.162, 1.32),
    (0.078, 0.190, 1.21),
    (0.098, 0.222, 1.10),
    (0.114, 0.250, 1.00),
    (0.120, 0.268, 0.92),
    (0.112, 0.264, 0.862),
    (0.092, 0.246, 0.834),
    (0.070, 0.228, 0.842),
]
M2: Final[list[Point]] = [
    (0.078, 0.098, 1.53),
    (0.090, 0.120, 1.42),
    (0.104, 0.142, 1.32),
    (0.124, 0.166, 1.21),
    (0.148, 0.190, 1.10),
    (0.166, 0.210, 1.00),
    (0.178, 0.224, 0.92),
    (0.178, 0.226, 0.855),
    (0.162, 0.208, 0.812),
    (0.138, 0.184, 0.812),
]
M3: Final[list[Point]] = [
    (0.094, 0.068, 1.53),
    (0.104, 0.098, 1.42),
    (0.124, 0.126, 1.32),
    (0.154, 0.146, 1.21),
    (0.186, 0.162, 1.10),
    (0.214, 0.178, 1.00),
    (0.236, 0.192, 0.92),
    (0.246, 0.200, 0.85),
    (0.240, 0.194, 0.797),
    (0.220, 0.178, 0.776),
]
I1: Final[list[Point]] = [
    (0.046, 0.086, 1.50),
    (0.054, 0.106, 1.40),
    (0.070, 0.130, 1.30),
    (0.094, 0.146, 1.20),
    (0.120, 0.152, 1.10),
    (0.146, 0.162, 1.02),
    (0.160, 0.172, 0.955),
    (0.152, 0.170, 0.915),
]
I2: Final[list[Point]] = [
    (0.080, 0.052, 1.50),
    (0.096, 0.088, 1.41),
    (0.120, 0.118, 1.32),
    (0.144, 0.134, 1.22),
    (0.166, 0.142, 1.12),
    (0.188, 0.152, 1.02),
    (0.208, 0.166, 0.93),
    (0.224, 0.180, 0.86),
    (0.227, 0.184, 0.805),
    (0.214, 0.178, 0.780),
]
F5: Final[list[Point]] = [
    (0.110, 0.096, 1.43),
    (0.142, 0.126, 1.34),
    (0.192, 0.152, 1.23),
    (0.252, 0.176, 1.125),
    (0.314, 0.198, 1.04),
    (0.370, 0.216, 0.970),
    (0.411, 0.228, 0.905),
    (0.427, 0.228, 0.848),
    (0.417, 0.214, 0.803),
    (0.392, 0.188, 0.784),
    (0.362, 0.162, 0.795),
]
S1: Final[list[Point]] = [
    (0.050, 0.152, 1.45),
    (0.062, 0.190, 1.35),
    (0.078, 0.236, 1.25),
    (0.092, 0.272, 1.16),
    (0.100, 0.296, 1.08),
    (0.098, 0.300, 1.03),
    (0.088, 0.290, 1.005),
]
S2: Final[list[Point]] = [
    (0.066, 0.158, 1.42),
    (0.090, 0.205, 1.31),
    (0.118, 0.262, 1.215),
    (0.146, 0.318, 1.13),
    (0.166, 0.358, 1.045),
    (0.172, 0.376, 0.970),
    (0.164, 0.368, 0.917),
    (0.146, 0.345, 0.900),
    (0.130, 0.326, 0.912),
]
# ---- the ball: the one round form that all hair of the head lies on, like the solid shape a sculptor starts from. Its
# outline in any view is one curve without a corner (radius 75 to 180 mm nearly everywhere).
# azimuth (0 = her front, + = her left) | half width | height of the widest place over C0 | top over C0 | exponent (2
# = ellipse); degrees and millimetres. It is where the OUTSIDE of the hair shall be
BALL: Final[F64] = np.array(
    [
        (-180, 124.0, 0, 121.0, 2.22),
        (-150, 119.0, 0, 121.0, 2.18),
        (-135, 112.5, 0, 121.0, 2.14),
        (-120, 107.0, 0, 121.0, 2.08),
        (-105, 102.0, 0, 121.0, 2.04),
        (-90, 98.0, 0, 121.0, 2.02),
        (-75, 96.0, 0, 121.0, 2.02),
        (-60, 95.0, 0, 121.0, 2.03),
        (-45, 95.0, 4, 121.0, 2.04),
        (-25, 100.0, 12, 121.0, 2.07),
        (0, 103.5, 15, 121.0, 2.08),
        (25, 100.0, 12, 121.0, 2.07),
        (45, 94.0, 3, 121.0, 2.04),
        (60, 94.0, 0, 121.0, 2.0),
        (75, 97.0, 0, 121.0, 1.98),
        (90, 103.0, 0, 121.0, 1.98),
        (105, 109.0, 0, 121.0, 2.00),
        (120, 112.5, 0, 121.0, 2.05),
        (135, 114.5, 0, 121.0, 2.12),
        (150, 118.0, 0, 121.0, 2.18),
        (180, 124.0, 0, 121.0, 2.22),
    ],
    float,
)

# distance from C0 (metres) over height angle and azimuth (degrees)
type Round = RectBivariateSpline

def _ball() -> Round:
    """height angle: rows, -20..90, azimuth: columns, -200..200"""
    e = np.arange(-20.0, 90.1, 1.0)
    a = np.arange(-200.0, 200.1, 2.0)
    around, es = np.meshgrid(np.radians(a), np.radians(e))
    outline = CubicSpline(np.radians(BALL[:, 0]), BALL[:, 1:], bc_type="periodic")
    w, z0, t, p = np.moveaxis(outline(around), -1, 0)
    lo, hi = np.full(around.shape, 40.0), np.full(around.shape, 190.0)
    for _ in range(32):
        m = (lo + hi) / 2
        i = (m * np.cos(es) / w) ** p + (np.maximum(m * np.sin(es) - z0, 0) / (t - z0)) ** p < 1
        lo, hi = np.where(i, m, lo), np.where(i, hi, m)
    return RectBivariateSpline(e, a, (lo + hi) / 2000)

BR: Final[Round] = _ball()

def reach(h: F64, a: F64) -> F64:
    """how far the ball reaches from C0 at height angle h and azimuth a (degrees)"""
    return BR.ev(np.clip(h, -20, 90), a)

def aim(ps: F64) -> tuple[F64, F64, F64]:
    """distance from C0, azimuth and height angle in degrees"""
    d = np.asarray(ps, float) - C0
    h = np.hypot(d[..., 0], d[..., 1])
    return (
        np.sqrt(h * h + d[..., 2] ** 2) + 1e-9,
        np.degrees(np.arctan2(d[..., 0], -d[..., 1])),
        np.degrees(np.arctan2(d[..., 2], h)),
    )

# the panels are drawn on a form so much further in, their own thickness and lift bring their outside to the ball
UNDER: Final[float] = 0.0040

def _gd(ps: F64) -> F64:
    r, a, e = aim(ps)
    return r / (reach(e, a) - UNDER)

def _gb(ps: F64) -> F64:
    r, a, e = aim(ps)
    return r / reach(e, a)

def dome_n(ps: F64) -> F64:
    return slope(_gd, ps, 4e-4)

def dome(ps: F64, off: float = 0.0) -> F64:
    """radial projection to that form, then `off` metres outwards"""
    q = ps
    for _ in range(7):
        q = C0 + (q - C0) / _gd(q)[..., None]
    return q + dome_n(q) * off

def ball(ps: F64, off: F64) -> F64:
    """radial projection to the ball itself, then `off` metres outwards"""
    r, a, e = aim(ps)
    d = (ps - C0) / r[..., None]
    qs = C0 + d * reach(e, a)[..., None]
    return qs + slope(_gb, qs, 1e-3) * off[..., None]

def top_pt(x: float, y: float, off: float = 0.0) -> F64:
    """point of the crown seen at (x,y) from above; x<0 is her right"""
    a, b = 1.60, 1.76
    for _ in range(40):
        m = (a + b) / 2
        a, b = (m, b) if _gd(np.array([x, y, m])) < 1 else (a, m)
    ps = np.array([x, y, a])
    return ps + dome_n(ps) * off

@final
class Curtain:
    """the long hair behind her as one smooth body: down to the ears the dome of the head, below it a curtain through
    the middle lines of the big locks. All of them lie on it like shingles, so their borders stay clean lines"""

    def __init__(self, paths: list[F64], y0: float = 0.020) -> None:
        self.y0: float = y0
        self.z: F64 = np.arange(1.250, 1.6501, 0.005)
        self.f: F64 = np.radians(np.arange(-90, 90.1, 3.0))
        lines = [dense(p, 400) for p in paths]
        gs: list[F64] = []
        for z in self.z.tolist():
            met: list[F64] = []
            for d in lines:
                i = np.where((d[:-1, 2] >= z) & (d[1:, 2] < z))[0]
                if len(i):
                    k = (d[i[0], 2] - z) / (d[i[0], 2] - d[i[0] + 1, 2])
                    met.append(d[i[0]] * (1 - k) + d[i[0] + 1] * k)
            q = np.array(met)
            f = np.arctan2(q[:, 0], q[:, 1] - y0)
            r = np.hypot(q[:, 0], q[:, 1] - y0)
            m = np.linalg.lstsq(
                np.concatenate([self._waves(f), np.diag([0, 0.02, 0.02, 0.05, 0.05])]),
                np.concatenate([r, np.zeros(5)]),
                rcond=None,
            )[0]
            gs.append(self._waves(np.clip(self.f, f.min() - 0.10, f.max() + 0.10)) @ m)
        self.g: F64 = gaussian_filter(np.array(gs), (2.0, 1.0), mode="nearest")

    @staticmethod
    def _waves(f: F64) -> F64:
        return np.stack([1 + 0 * f, np.cos(f), np.sin(f), np.cos(2 * f), np.sin(2 * f)], 1)

    def r(self, f: F64, z: F64) -> F64:
        at = [(z - self.z[0]) / 0.005, (f - self.f[0]) / (self.f[1] - self.f[0])]
        return map_coordinates(self.g, at, order=1, mode="nearest")

    def under(self, p: F64, d: float, z0: float = 1.30, z1: float = 1.40) -> F64:
        """path points that would come closer than d under the curtain are moved in (fully above z1, not below z0)"""
        ps = np.array(p, float)
        f = np.arctan2(ps[:, 0], ps[:, 1] - self.y0)
        r = np.hypot(ps[:, 0], ps[:, 1] - self.y0)
        q = np.minimum(r, self.r(f, ps[:, 2]) - d)
        k = 1 + (q / np.maximum(r, 1e-6) - 1) * ss(z0, z1, ps[:, 2]) * ss(1.63, 1.60, ps[:, 2])
        ps[:, 0] *= k
        ps[:, 1] = self.y0 + (ps[:, 1] - self.y0) * k
        return ps

    def __call__(self, ps: F64) -> tuple[F64, F64]:
        """point on the form and outward normal"""
        w = ss(1.556, 1.612, ps[:, 2])[:, None]
        f = np.arctan2(ps[:, 0], ps[:, 1] - self.y0)
        z: F64 = ps[:, 2]
        r = self.r(f, z)
        u = np.stack([np.sin(f), np.cos(f), 0 * f], 1)
        v = np.stack([np.cos(f), -np.sin(f), 0 * f], 1)
        n = unit(
            u
            - v * ((self.r(f + 0.03, z) - self.r(f - 0.03, z)) / 0.06 / r)[:, None]
            - np.array([0, 0, 1.0]) * ((self.r(f, z + 0.006) - self.r(f, z - 0.006)) / 0.012)[:, None]
        )
        q = u * r[:, None]
        q[:, 1] += self.y0
        q[:, 2] = z
        if w.max() > 0:
            a = dome(ps)
            q = a * w + q * (1 - w)
            n = unit(dome_n(a) * w + n * (1 - w))
        return q, n

def _on_dome(ps: F64) -> tuple[F64, F64]:
    q = dome(ps)
    return q, dome_n(q)

def wrap(
    b: Build,
    e: Lock,
    z0: float,
    z1: float,
    lift: Callable[[F64], F64] | None = None,
    edge: Edge | None = None,
    form: Curtain | None = None,
    deep: float = 0.0006,
) -> None:
    """a lock follows the round of the head with its whole width instead of lying on it like a board: fully above z1,
    not at all below z0. form: the surface (None: dome); lift(t): height of its middle over that (None: as high as its
    path was drawn over the dome); edge(t,x): extra lift in metres, x -1..1 across; deep: how much further in the
    underside lies on the crown, where locks are thin"""
    v = b.points(e)
    x, y, _, nt = SEC[e.sec]
    n, m = e.rows()
    rs, s, ws, hs, t = e.line[:n], e.side[:n], e.width[:n], e.height[:n], e.share[:n]
    f = ss(z0, z1, rs[:, 2])
    lay_on = form or _on_dome
    if f.max() <= 0:
        return
    if lift is None:
        qs = dome(rs)
        d = ((rs - qs) * dome_n(qs)).sum(1)
    else:
        d = lift(t)
    h = (
        y[None] * hs[:, None]
        + d[:, None]
        + (edge(t[:, None], np.clip(x, -1, 1)[None]) if edge else 0.0)
        - deep * (np.arange(m) >= nt)[None] * ss(1.60, 1.66, rs[:, 2])[:, None]
    )
    q, ns = lay_on((rs[:, None] + s[:, None] * (x[None] * ws[:, None])[..., None]).reshape(-1, 3))
    q = (q + ns * h.reshape(-1, 1)).reshape(n, m, 3)
    w = f[:, None, None]
    v[: n * m] = (v[: n * m].reshape(n, m, 3) * (1 - w) + q * w).reshape(-1, 3)
    r, ns = lay_on(rs)
    e.line[:n] = rs * (1 - f[:, None]) + (r + ns * d[:, None]) * f[:, None]

def crown(
    root_y: float,
    azd: float,
    s: int,
    via: Point | None = None,
    over: float = 0.010,
    n: int = 5,
    sweep: float = 0.013,
) -> F64:
    """path over the skull for a panel: starts `over` metres beyond the parting (tucked under the other side) and
    `sweep` metres further in front, slants backwards from the line, then turns and passes azimuth azd at the widest
    height"""

    def at(x: float, y: float, z: float) -> F64:
        return on_hull(np.array([[x, y, z]]))[0]

    a = [at(-s * over, root_y - sweep, 1.72), at(s * 0.017, root_y - 0.10 * sweep, 1.715)]
    if via is not None:
        a.append(at(via[0] * s, via[1], via[2]))
    a.append(az(azd) * np.array([s, 1, 1]))
    qs = np.concatenate(
        [
            skullpath(p, q, 2 if i < len(a) - 2 else n)[: None if i == len(a) - 2 else -1]
            for i, (p, q) in enumerate(itertools.pairwise(a))
        ]
    )
    return qs[np.r_[0 : len(qs) - 2, len(qs) - 1]]

def surface(
    b: Build,
    bags: set[str] | tuple[str, ...],
    skip: set[int] | None = None,
    only: str | None = None,
    keep: set[tuple[str, int]] | None = None,
) -> BVHTree:
    """what already lies on her head, for rays (without the locks `skip` of these bags, or of the bag `only`; or
    nothing but the locks `keep`)"""
    vs: list[list[float]] = []
    fs: Faces = []
    n = 0
    for k in bags:
        if k in b.bags:
            bs = b.bags[k]
            v = np.concatenate(bs.points)
            vs += v.tolist()
            fs += [
                tuple(i + n for i in f)
                for f, o in zip(bs.faces, bs.owners().tolist())
                if (not skip or o not in skip or (only and k != only)) and (keep is None or (k, o) in keep)
            ]
            n += len(v)
    return BVHTree.FromPolygons(vs, fs)

def hairline(b: Build) -> None:
    """hair on the skin where the scalp is only painted: combed strips above the ears, on her left with the clean
    lower border that is open to the eye, and the dark ground under the arched loops"""
    if (o := part_of(b.ctx, "head")) is None:
        return
    t = solid(o)

    def skin(s: int, ls: Sequence[Span], lift: float | list[float]) -> F64:
        ps: list[Point] = []
        for (y, z), h in zip(ls, np.broadcast_to(lift, len(ls))):
            q = t.ray_cast((s * 0.13, y, z), (-s, 0, 0), 0.13)[0]
            ps.append((q.x + s * h if q is not None else s * 0.074, y, z))
        return np.array(ps)

    for s in (1, -1):
        for dz, w, tn in ((0.0195, 0.0066, 0.34), (0.0100, 0.0062, 0.26), (0.0015, 0.0050, 0.16)):
            if s > 0 and dz < 0.005:
                continue
            _ = b.lock(
                bag="tight",
                p=skin(
                    s=s,
                    ls=[
                        (-0.034, 1.6085 + dz),
                        (-0.014, 1.6010 + dz),
                        (0.006, 1.5960 + dz),
                        (0.026, 1.5935 + dz),
                        (0.046, 1.5925 + dz),
                        (0.062, 1.5920 + dz),
                    ],
                    lift=0.0012 + dz * 0.05,
                ),
                w=[(0, w * 0.7), (0.3, w), (0.8, w * 0.85), (1, w * 0.2)],
                h=0.26,
                n=18,
                style=Style(facing=hull_n, k=8.0, tone=tn, under=0.5, wob=0.06),
            )
    # strands that follow the arched front panels underneath their border, between them and the wings of the fringe
    # (three on each side, darker the deeper they lie); they lie on the ball, each a little lower than the one before
    c0 = np.array([0, 0.015, 1.600])
    for num, (sd, tn, rows) in enumerate(
        (
            (
                "L",
                0.3,
                [
                    (-0.0010, -0.0420, 1.6936, 0.0040),
                    (0.011, -0.0444, 1.6922, 0.0043),
                    (0.0194, -0.0462, 1.6899, 0.0057),
                    (0.027, -0.0482, 1.6855, 0.006),
                    (0.0333, -0.0497, 1.6797, 0.0059),
                    (0.0391, -0.0508, 1.6724, 0.0057),
                    (0.0438, -0.0509, 1.6653, 0.0054),
                    (0.048, -0.0503, 1.6574, 0.0053),
                    (0.0603, -0.0456, 1.6288, 0.0015),
                ],
            ),
            (
                "L",
                0.42,
                [
                    (0.0000, -0.0452, 1.6910, 0.0044),
                    (0.0104, -0.0472, 1.688, 0.0043),
                    (0.0178, -0.0492, 1.6851, 0.0057),
                    (0.0245, -0.051, 1.6807, 0.006),
                    (0.0302, -0.0525, 1.6752, 0.0059),
                    (0.0356, -0.0534, 1.6685, 0.0057),
                    (0.04, -0.0536, 1.6621, 0.0054),
                    (0.0441, -0.053, 1.6549, 0.0053),
                    (0.057, -0.0481, 1.6266, 0.0015),
                ],
            ),
            (
                "L",
                0.54,
                [
                    (0.0008, -0.0482, 1.6885, 0.0044),
                    (0.0099, -0.05, 1.6838, 0.0043),
                    (0.0161, -0.052, 1.6803, 0.0057),
                    (0.022, -0.0539, 1.6758, 0.006),
                    (0.0271, -0.0552, 1.6708, 0.0059),
                    (0.0321, -0.0561, 1.6648, 0.0057),
                    (0.0363, -0.0562, 1.6589, 0.0054),
                    (0.0401, -0.0556, 1.6525, 0.0053),
                    (0.0538, -0.0505, 1.6246, 0.0015),
                ],
            ),
            (
                "R",
                0.3,
                [
                    (0.0006, -0.0424, 1.6938, 0.0040),
                    (-0.0121, -0.0453, 1.6915, 0.0038),
                    (-0.0218, -0.0464, 1.6886, 0.0045),
                    (-0.0311, -0.0461, 1.6838, 0.0045),
                    (-0.039, -0.0447, 1.6776, 0.0045),
                    (-0.0456, -0.043, 1.6703, 0.0043),
                    (-0.0512, -0.0414, 1.6623, 0.0041),
                    (-0.0554, -0.0403, 1.6537, 0.0038),
                    (-0.0664, -0.0345, 1.6248, 0.0015),
                ],
            ),
            (
                "R",
                0.42,
                [
                    (-0.0012, -0.0450, 1.6908, 0.0042),
                    (-0.0129, -0.0468, 1.6872, 0.0038),
                    (-0.0216, -0.0476, 1.684, 0.0045),
                    (-0.03, -0.0475, 1.6793, 0.0045),
                    (-0.0372, -0.0465, 1.6736, 0.0045),
                    (-0.0434, -0.0452, 1.667, 0.0043),
                    (-0.0488, -0.0438, 1.6597, 0.0041),
                    (-0.053, -0.0427, 1.6519, 0.0038),
                    (-0.0648, -0.0365, 1.6235, 0.0015),
                ],
            ),
            (
                "R",
                0.54,
                [
                    (-0.0028, -0.0474, 1.6880, 0.0042),
                    (-0.0137, -0.0482, 1.6829, 0.0038),
                    (-0.0214, -0.0488, 1.6794, 0.0045),
                    (-0.0289, -0.0488, 1.6749, 0.0045),
                    (-0.0355, -0.0482, 1.6696, 0.0045),
                    (-0.0412, -0.0473, 1.6637, 0.0043),
                    (-0.0464, -0.0462, 1.6571, 0.0041),
                    (-0.0505, -0.0451, 1.65, 0.0038),
                    (-0.0634, -0.0384, 1.6222, 0.0015),
                ],
            ),
        )
    ):
        qs = np.array(rows)
        g = way(qs[:, :3])
        g /= g[-1]
        b.named[f"H{sd}{num % 3}"] = b.lock(
            bag="fringe",
            p=qs[:, :3],
            w=list(zip(g, qs[:, 3])),
            h=0.16,
            sec="leaf",
            n=34,
            style=Style(
                facing=lambda r: unit(r - c0),
                k=9.0,
                tone=[(0, min(1.0, tn + 0.30)), (0.12, tn + 0.05), (0.5, tn), (1, 0.9)],
                under=0.4,
                line=0.9,
                tw_root=0.03,
                tw_tip=0.08,
                melt=(0.0, 0.0),
                chains="hair_c" + sd,
                rigid=(1.600, 1.640),
                span=(0.02, 0.30),
            ),
        )
    # the lowest strip on her left is the hairline: closed, clear of the skin, its lower border 2-3 mm below the
    # painted scalp (facedraw.HAIRLINE), from the framing panel to behind the top of the ear
    ls = [
        (-0.034, 1.6165),
        (-0.025, 1.6085),
        (-0.0145, 1.5990),
        (-0.0015, 1.5950),
        (0.013, 1.5930),
        (0.026, 1.5920),
        (0.040, 1.5920),
        (0.054, 1.5932),
        (0.066, 1.5960),
    ]
    _ = b.lock(
        bag="tight",
        p=skin(1, ls, [0.0014, 0.0016, 0.0017, 0.0017, 0.0017, 0.0018, 0.0020, 0.0020, 0.0020]),
        w=[(0, 0.0050), (0.12, 0.0080), (0.35, 0.0086), (0.7, 0.0084), (0.9, 0.0062), (1, 0.0035)],
        h=0.17,
        sec="leaf",
        n=34,
        style=Style(facing=hull_n, k=6.0, tone=[(0, 0.10), (0.5, 0.14), (1, 0.40)], under=0.5),
    )
    # one pointed lock along it, so that the border is no ruled line
    _ = b.lock(
        bag="tight",
        p=skin(
            s=1,
            ls=[
                (-0.034, 1.6095),
                (-0.024, 1.6010),
                (-0.0125, 1.5940),
                (0.000, 1.5898),
                (0.012, 1.5868),
                (0.0245, 1.5832),
            ],
            lift=[0.0030, 0.0036, 0.0036, 0.0035, 0.0032, 0.0024],
        ),
        w=[(0, 0.0030), (0.2, 0.0046), (0.45, 0.0048), (0.7, 0.0034), (0.88, 0.0014), (1, 0)],
        h=0.20,
        sec="leaf",
        n=30,
        style=Style(
            facing=hull_n,
            k=6.0,
            tone=[(0, 0.12), (0.5, 0.05), (1, 0.02)],
            under=0.4,
            line=0.7,
            span=(0.1, 0.6),
        ),
    )

def beam(a: float, h: float) -> F64:
    """direction from the middle of the head at azimuth a and height angle h (degrees)"""
    a, h = math.radians(a), math.radians(h)
    return np.array([math.sin(a) * math.cos(h), -math.cos(a) * math.cos(h), math.sin(h)])

def line_up(o: bpy.types.Object) -> tuple[F64, F64, BVHTree]:
    """where the painted hairline of the face (facedraw.HAIRLINE) runs over the head: azimuth in degrees -> height in
    metres"""
    me = mesh(o)
    painted = me.uv_layers[0].data
    t = solid(o)
    x0, y0, x1, y1 = facedraw.FULL
    hx, hy = np.array(facedraw.HAIRLINE, float).T
    turns = np.arange(-84.0, 84.1, 3.0)
    zs: list[float] = []
    for a in turns.tolist():
        last = 58.0
        for h in np.arange(58.0, -8.0, -0.5).tolist():
            d = beam(a, h)
            p, _, f, _ = t.ray_cast((C0 + d * 0.2).tolist(), (-d).tolist(), 0.2)
            if p is None or f is None:
                continue
            ps = me.polygons[f]
            w = poly_3d_calc([me.vertices[i].co[:] for i in ps.vertices], p[:])
            at = [painted[i].uv[:] for i in range(ps.loop_start, ps.loop_start + ps.loop_total)]
            u = sum(k * q[0] for k, q in zip(w, at))
            v = sum(k * q[1] for k, q in zip(w, at))
            x, y = x0 + u * (x1 - x0), y0 + v * (y1 - y0)
            if y < np.interp(abs(x), hx, hy):
                break
            last = h
        zs.append(last)
    return turns, np.array(zs), t

def hairroots(b: Build) -> None:
    """the hair that grows at the hairline: what one sees when the fringe is blown open. Short pointed locks side by
    side, combed from the parting to the painted hairline over scalp and shell; they run out as fine points on the
    skin, each at its own height. Colour and strands are those of the fringe's roots"""
    h, c = part_of(b.ctx, "head"), part_of(b.ctx, "hair_cap")
    if h is None or c is None:
        return
    turns, hs, t = line_up(h)
    u = solid(c)
    r = np.random.default_rng(44)
    top = unit(np.array([0, -0.050, 0.108]))
    n = 0

    def out(d: F64) -> float:
        hits = [strike(x, C0 + d * 0.17, -d, 0.17) for x in (t, u)]
        return 0.17 - min(0.17 if q is None else q for q in hits)

    # a closed layer that begins a little above the line, the locks one sees, single fine hairs before them
    for row, (step, over, long, wide, tn) in enumerate(
        (
            (2.9, (-1.2, 1.4), (0.82, 0.93), (0.0036, 0.0048), 0.20),
            (4.6, (0.5, 5.0), (0.60, 0.90), (0.0024, 0.0040), 0.14),
            (5.0, (2.0, 8.0), (0.22, 0.45), (0.0006, 0.0010), 0.10),
        )
    ):
        a = -68.0 + r.uniform(0, step)
        while a < 68:
            d1 = beam(a + r.normal(0, 1.2), float(np.interp(a, turns, hs)) - r.uniform(*over))
            w = r.uniform(*wide)
            full = math.acos(float(np.clip(d1 @ top, -1, 1)))
            ls = full * r.uniform(*long)
            up = unit(top - d1 * (top @ d1))
            side = np.cross(d1, up)
            bend = r.normal(0, 0.03)
            qs: list[F64] = []
            for k in np.linspace(1, 0, 9).tolist():
                d = unit(d1 * math.cos(ls * k) + up * math.sin(ls * k) + side * bend * math.sin(math.pi * k))
                # from the root (high up) to the point at the hairline
                qs.append(C0 + d * (out(d) + 0.0002 + 0.00045 * row + 0.0005 * min(1.0, k * 4.0)))
            _ = b.lock(
                bag="fringe",
                p=np.array(qs),
                w=[(0, w * 0.40), (0.25, w * 0.80), (0.55, w), (0.90, w * 0.96), (0.96, w * 0.62), (1, 0)]
                if row < 1
                else [(0, w * 0.40), (0.25, w * 0.80), (0.55, w), (0.76, w * 0.72), (0.90, w * 0.30), (1, 0)],
                h=0.13 if row < 2 else 0.6,
                sec="thin" if row < 2 else "hair",
                n=14 if row < 2 else 9,
                style=Style(
                    facing=lambda r: unit(r - C0),
                    k=9.0,
                    tone=[(0, 0.7), (0.35, tn + 0.15), (0.75, tn), (1, tn * 0.4)],
                    under=0.3,
                    line=0.35 if row < 2 else 0.0,
                    tw_root=0.2,
                    tw_tip=0.30,
                    melt=(0.0, 0.0),
                    span=(0.02, 0.16),
                    wob=0.05,
                ),
            )
            n += 1
            a += step * r.uniform(0.8, 1.2)
    say("HAIR roots at the hairline", n)

def shell(b: Build) -> None:
    """the solid head of hair under the locks: a closed dark-orange form 2 to 3 mm below whatever lies outside, made
    last, from the finished locks. Between two locks one sees this and never the other side of the room; its lower
    border runs out on the skin above the hairline"""
    vs: list[list[float]] = []
    fs: Faces = []
    n = 0
    thin = {e.index for q, e in b.named.items() if q in ("S", "T1", "RT", "L1e")}
    for k in ("back", "tight", "fringe"):
        bs = b.bags[k]
        fs += [
            tuple(i + n for i in f)
            for f, own in zip(bs.faces, bs.owners().tolist())
            if k != "fringe" or own not in thin
        ]
        vs += np.concatenate(bs.points).tolist()
        n += bs.size
    t = BVHTree.FromPolygons(vs, fs)
    if (o := part_of(b.ctx, "head")) is None:
        raise ValueError("the hair needs her head first")
    turns = np.arange(-180, 180, 3.0)
    es = np.arange(90, -16, -2.5)
    na, ne = len(turns), len(es)
    a, e = np.meshgrid(np.radians(np.arange(-180, 180, 1.0)), np.radians(np.arange(90, -15.1, -1.25)))
    ds = np.stack([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)], -1)

    def outside(tree: BVHTree) -> F64:
        """how far out it reaches in every direction"""
        return np.array([[0.17 - (strike(tree, C0 + d * 0.17, -d, 0.17) or 0.17) for d in q] for q in ds])

    rs = outside(t)
    skin = outside(solid(o))
    rs = np.where(rs < skin, skin, rs)
    rs[:3] = rs[:3].min()
    rs = minimum_filter(np.concatenate([rs[:, -12:], rs, rs[:, :12]], 1), (5, 7), mode="nearest")
    rs = (
        np.minimum(gaussian_filter(rs, (1.6, 2.2), mode="nearest"), rs + 0.0005)[::2, 12:-12:3]
        - 0.0020
        - 0.0016 * np.exp(-((0.115 * np.sin(a) * np.cos(e) / 0.012) ** 2))[::2, ::3]
    )
    q = np.degrees(a), np.degrees(e)
    rs = rs - (0.0060 * ss(38, 50, q[0]) * ss(118, 104, q[0]) * ss(6, 14, q[1]) * ss(62, 50, q[1]))[::2, ::3]
    skin = skin[::2, ::3]
    ds = ds[::2, ::3]
    e = e[::2, ::3]
    low = np.interp(
        turns,
        [-180, -120, -105, -75, -60, -45, -20, 0, 20, 45, 60, 80, 100, 120, 140, 180],
        [-10, -8, 4, 12, 20, 24, 27, 28, 27, 24, 20, 18, 26, 26, 0, -10],
    )
    if mesh(o).uv_layers:
        # where it ends, degrees over the middle of the head: over the forehead well above the painted hairline,
        # there hairroots() goes on
        ha_, hl_, _ = line_up(o)
        low = np.maximum(low, (np.interp(turns, ha_, hl_) + 3.0) * (np.abs(turns) < 60) + low * (np.abs(turns) >= 60))
    k = ss(0, 9, np.degrees(e) - low[None])
    qs = C0 + ds * (skin + 0.0004 + (rs - skin - 0.0004) * k)[..., None]
    qs[0] = qs[0].mean(0)

    def at(i: int, j: int) -> int:
        return 1 + (i - 1) * na + j % na

    ps = np.concatenate([qs[:1, 0], qs[1:].reshape(-1, 3)])
    keep = np.degrees(e) > low[None] - 3.0
    fs = [(0, at(1, j), at(1, j + 1)) for j in range(na)]
    fs += [
        (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1))
        for i in range(1, ne - 1)
        for j in range(na)
        if keep[i + 1, j] or keep[i + 1, (j + 1) % na]
    ]
    used = np.unique(np.concatenate([np.array(f) for f in fs]))
    mp = np.full(len(ps), -1)
    mp[used] = np.arange(len(used))
    cap = b.ctx.mesh(
        name="hair_cap",
        v=ps[used],
        fs=[tuple(int(mp[i]) for i in f) for f in fs],
        mats=toon.toon("HAIR_CAP", "#A14F31", "#743422", threshold=0.1, rim=0.0),
        weights="head",
        outline=0,
    )
    me = mesh(cap)
    layer(me, "ishair", "FLOAT", "POINT").data.foreach_set("value", np.ones(len(me.vertices), np.float32))

def puff_d(ps: F64) -> F64:
    """more body on her right side between temple and ear: there the outline would fall in, seen from the front left.
    How far a point of that place moves outwards (up to 8 mm at 1.594 m); nothing at the border of the face, at the
    crown and behind the ear"""
    a = np.degrees(np.arctan2(0.006 - ps[..., 1], -ps[..., 0]))
    return (
        _puff()(np.clip(ps[..., 2], 1.41, 1.79)) * ss(-48.0, 2.0, a) * (1 - ss(27.0, 49.0, a)) * (ps[..., 0] < -0.02)
    )[..., None] * np.array([-0.945, -0.327, 0.0])

@cache
def _puff() -> PchipInterpolator[tuple[()]]:
    return PchipInterpolator(
        x=[1.40, 1.500, 1.525, 1.5525, 1.5726, 1.594, 1.612, 1.628, 1.648, 1.80],
        y=[0, 0, 0.0012, 0.0036, 0.0060, 0.0082, 0.0068, 0.0034, 0, 0],
    )

def puff(b: Build) -> None:
    """all hair of that place moves together, so locks, lines and layers stay as they are (the swept sheets have it in
    their rows)"""
    for k, bs in b.bags.items():
        for i, v in enumerate(bs.points):
            if (k, i) not in b.firm:
                v += puff_d(v)

def settle(b: Build) -> None:
    """the front hair joins the ball: its big panels spring from under the other side of the parting like the panels
    of the crown and lie on it, the roots of the fringe come up to them"""
    out = [
        (0, -0.0100),
        (0.010, -0.0046),
        (0.018, -0.0022),
        (0.028, -0.0009),
        (0.045, -0.0008),
        (0.080, -0.0010),
        (1, -0.0010),
    ]
    low = [(p, v - (0.0007 if p > 0.012 else 0)) for p, v in out]
    deep = [(p, v - 0.0020 * float(np.interp(p, [0.010, 0.020, 0.080, 0.100], [0, 1, 1, 0.6]))) for p, v in low]

    # the front border bends down to the fringe
    def dip(s: int, a: float) -> Edge:
        return lambda t, x: (
            -a * (0.5 * (1 + s * x)) ** 2 * np.interp(t, [0, 0.03, 0.09, 0.25, 0.40], [0, 0.4, 1.0, 1.0, 0])
        )

    onto(b, "R1d", deep, 1.600, 1.640)
    onto(b, "L1d", [(p, v - 0.0012) for p, v in low], 1.612, 1.655)
    onto(b, "L1c", low, 1.612, 1.655)
    onto(b, "R1c", out, 1.600, 1.640, dip(1, 0.0016))
    onto(b, "L1a", out, 1.612, 1.655, dip(-1, 0.0016))
    for sd in "LR":
        for k, h in enumerate((-0.0024, -0.0031, -0.0038)):
            onto(b, f"H{sd}{k}", [(0, -0.0062), (0.005, h - 0.0010), (0.011, h), (1, h)], 1.640, 1.662)
    fringe_up(
        b=b,
        names=("FR", "FL", "A1", "A2", "B1", "C2", "C1", "B2", "S", "R2", "L2"),
        rise=[(26, 0), (30, 0.4), (36, 1.7), (42, 3.2), (48, 4.2), (56, 4.5), (64, 4.1), (75, 3.4)],
    )
    fringe_up(b, ("R1a",), [(0, 0), (10, 1.0), (20, 2.4), (35, 3.4), (48, 3.9), (75, 3.0)], 0.0)

def swell(b: Build) -> None:
    """from the front quarter (45 to 65 degrees) the outline would fall in between temple and brow, with a corner
    above it: with this it runs over the locks beside the two windows of the forehead. They are shifted along y only,
    the line of sight of the front view, so that in the front view nothing moves. SWELL and BROW give the broad form,
    EVEN_R and EVEN_L the rest: it makes the curvature along the outline even from every front quarter"""

    def even(rows: list[list[int]], a: F64, h: F64) -> F64:
        at = [(a - 8) / 8 + 2, (h + 24) / 8 + 2]
        return map_coordinates(np.pad(np.array(rows) * 0.1, 2), at, order=3, prefilter=False)

    for v in b.bags["fringe"].points:
        r, a, h = aim(v)
        e = even(EVEN_R, -a, h) + even(EVEN_L, a, h)
        a = np.abs(a)
        v[:, 1] -= (
            0.001
            * (
                e
                + along(h, SWELL) * ss(24.0, 35.0, a) * ss(56.0, 45.0, a)
                + along(h, BROW) * ss(4.0, 14.0, a) * ss(50.0, 38.0, a)
            )
            * ss(0.062, 0.074, r)
        )

# tenths of a millimetre by azimuth (rows: 8, 16 .. 80 degrees from the middle of the face, R = her right side) and
# height angle (-24, -16 .. 72): values of a cubic B-spline
EVEN_R: Final[list[list[int]]] = [
    [0, 1, 10, 1, 1, 3, -5, 3, -12, -1, 7, 2, -4],
    [0, 1, 9, 8, -2, -6, -6, 2, -15, 10, -15, -20, -8],
    [0, 1, 3, 4, -5, -13, -5, -8, 6, 30, -15, -4, -7],
    [0, 0, 0, 3, 3, -20, 2, -7, 5, 15, -11, 5, -1],
    [0, 0, -2, -5, 24, 7, 15, 16, 10, 28, 11, 14, 3],
    [0, 0, -3, -20, 2, 7, -8, 2, 17, 37, 20, 23, 3],
    [0, -1, -8, -20, 20, 27, -7, -6, 7, 9, 6, 15, -1],
    [0, -1, -5, -7, 17, 17, -18, -12, -5, -16, -5, -1, -2],
    [0, 0, -1, 1, 4, -5, -20, -13, -16, -20, -10, -12, -1],
    [0, 0, 1, 1, -1, -7, -11, -9, -12, -12, -10, -9, 0],
]
EVEN_L: Final[list[list[int]]] = [
    [0, 0, 5, 2, -15, 2, -2, -2, 14, -3, -10, 3, 0],
    [0, 0, 1, -4, -14, -5, 2, 8, -6, 1, -2, -9, -3],
    [0, 0, -1, -5, -6, 4, 12, -4, -14, 2, -8, -4, -1],
    [0, 0, 2, 1, -4, 9, 20, -11, 5, 32, -6, -4, 0],
    [0, 1, 9, 22, -2, -3, -15, -9, 32, 35, 1, -5, 0],
    [0, 1, 10, 31, 16, 13, -15, -11, 24, 22, 6, -1, 0],
    [0, 1, 0, -14, -15, 33, 24, 11, 11, 8, 3, 1, 0],
    [0, 0, -3, -15, -15, 35, 35, 21, 9, 2, 1, 0, 0],
    [0, 0, -2, -6, -1, 20, 26, 19, 8, 2, -1, -1, 0],
    [0, 0, -1, -1, 3, 8, 12, 10, 5, 1, -1, -1, 0],
]
# millimetres by the height angle over the middle of the head
SWELL: Final[list[tuple[int, float]]] = [
    (-14, 0),
    (-8, 0.8),
    (0, 2.8),
    (6, 4.4),
    (12, 5.4),
    (18, 5.4),
    (24, 4.6),
    (30, 3.2),
    (36, 1.6),
    (42, 0.5),
    (48, 0),
]
# and between the windows and the front panels the turn from the crown into the fringe is spread over a longer way
BROW: Final[list[tuple[int, float]]] = [
    (26, 0),
    (32, -0.5),
    (36, -1.2),
    (40, -1.8),
    (44, -1.9),
    (48, -1.4),
    (53, -0.6),
    (60, 0),
]

def onto(b: Build, name: str, lift: Table, z0: float, z1: float, edge: Edge | None = None) -> None:
    """the upper part of a lock of the front lies on the ball with its whole width: fully above z1, not at all below
    z0. lift: metres over the ball by the way from its root (table); edge(t,x): extra lift, x -1..1 across"""
    e = b.named[name]
    v = b.points(e)
    x, y, _, nt = SEC[e.sec]
    n, m = e.rows()
    q = v[: n * m].reshape(n, m, 3)
    f = ss(z0, z1, q[:, m // 4, 2])[:, None, None]
    t = e.share[:n]
    d = along(t * e.length, lift)
    h = (
        y[None] * e.height[:n, None] * (1 - 0.55 * f[:, :, 0])
        + d[:, None]
        + (edge(t[:, None], np.clip(x, -1, 1)[None]) if edge else 0.0)
        - 0.0009 * (np.arange(m) >= nt)[None]
    )
    v[: n * m] = (q * (1 - f) + ball(q.reshape(-1, 3), h.ravel()).reshape(n, m, 3) * f).reshape(-1, 3)
    # no ink where the panels of both sides cross in the furrow
    b.bags[e.bag].ink[e.index][: n * m] *= np.repeat(ss(0.014, 0.030, t * e.length), m)

def valley(x: F64, y: F64) -> F64:
    """how far the hair sinks beside the parting (metres, outwards positive): a soft furrow that runs out behind the
    crown"""
    return -0.0030 * np.exp(-np.sqrt(x * x + 0.002**2) / 0.0070) * ss(0.066, 0.040, y)

def bed(a: F64, h: F64) -> F64:
    """how far the hair sinks under the front petals of the flower (metres; azimuth and height angle in degrees): they
    lie on it and do not go through it"""
    return -0.0095 * np.exp(-(((a - 96.0) / np.where(a < 96, 15.0, 10.0)) ** 2) - ((h - 34.0) / 9.0) ** 2)

def level(b: Build, step: float = 1.25, m: int = 80) -> None:
    """the outside of the hair is brought to the ball: looked at from all sides, every broad hollow and every bump of
    the common surface is taken out, all locks of a place move together. The steps between the locks (narrower than 5
    mm) stay.
    Two groups: the big panels lie on the ball itself (beside the parting in its furrow), the roots of the fringe a
    little below, under the border of the front panels. The last passes only fill pits in the furrow"""
    big = {
        (e.bag, e.index)
        for k, e in b.named.items()
        if k[0] == "W"
        or k in ("R1c", "R1d", "L1a", "L1c", "L1d", "tT0", "tT1")
        or (k[:6] == "hair_b" and k[7:] in "12356")
    }
    low = {
        (e.bag, e.index)
        for k, e in b.named.items()
        if k in ("FR", "FL", "A1", "A2", "B1", "C2", "C1", "B2", "R2", "L2", "R1a", "S") or k[0] == "H"
    }
    g = np.arange(-m, m + 1) * step
    gx, gy = np.meshgrid(g, g, indexing="ij")
    th = np.hypot(gx, gy)
    az_ = np.arctan2(gx, -gy)
    t_ = np.radians(th)
    ds = np.stack([np.sin(t_) * np.sin(az_), -np.sin(t_) * np.cos(az_), np.cos(t_)], -1)
    a = np.degrees(az_)
    h = 90 - th
    rs = reach(h, a)
    qs = C0 + ds * rs[..., None]
    turns = [-180, -120, -90, -75, -60, -42, -30, 30, 45, 75, 90, 110, 180]
    zone = ss(
        a=np.interp(a, turns, [4, 4, 5, 5, 4, 8, 48, 48, 44, 44, 26, 4, 4]),
        b=np.interp(a, turns, [22, 24, 38, 42, 26, 30, 56, 56, 54, 54, 44, 22, 22]),
        x=h,
    ) * (th < m * step)
    front = ss(27, 50, h) * ss(54, 38, np.abs(a))
    pit = np.exp(-((qs[..., 0] / 0.013) ** 2)) * ss(-0.056, -0.048, qs[..., 1]) * ss(0.066, 0.050, qs[..., 1]) * zone
    panels = valley(qs[..., 0], qs[..., 1]) + bed(a, h)
    fringe = -0.0005 - 0.0009 * ss(43, 55, h)
    for blur in (2.2, 2.2, 2.2, 1.1, 1.1, 1.1):
        broad = blur > 2
        vs: list[list[float]] = []
        fs: Faces = []
        own: list[int] = []
        k0 = 0
        for k in ("back", "tight", "fringe", "braid"):
            bs = b.bags[k]
            vs += np.concatenate(bs.points).tolist()
            fs += [tuple(i + k0 for i in f) for f in bs.faces]
            own += [1 if (k, i) in big else 2 if (k, i) in low else 0 for i in bs.owners().tolist()]
            k0 += bs.size
        t = BVHTree.FromPolygons(vs, fs)
        hs = np.zeros(th.shape)
        gs = np.zeros(th.shape, int)
        for i, j in zip(*np.where((zone > 0) | (front > 0) if broad else pit > 0.02)):
            _, _, f, r = t.ray_cast((C0 + ds[i, j] * 0.20).tolist(), (-ds[i, j]).tolist(), 0.20)
            if f is not None and r is not None:
                hs[i, j] = rs[i, j] - 0.20 + r
                gs[i, j] = own[f]
        groups = [(1, big, zone if broad else pit, panels)]
        if broad:
            groups.append((2, low, front, fringe))
        for n, locks, z, goal in groups:
            ms = (gs == n) * 1.0
            d = np.clip(hs + goal, -0.006, 0.006)
            d = gaussian_filter(d * ms, blur) / np.maximum(gaussian_filter(ms, blur), 0.12) * z
            for k, i in locks:
                p = b.bags[k].points[i]
                r, az, e = aim(p)
                u = (90 - e) * np.sin(np.radians(az)) / step + m
                v = -(90 - e) * np.cos(np.radians(az)) / step + m
                p += (p - C0) / r[:, None] * map_coordinates(d, [u, v], order=1, mode="nearest")[:, None]

def sew(
    b: Build,
    name: str,
    side: int,
    z0: float,
    z1: float,
    gap: float = 0.0008,
    most: float = 0.0045,
    on: tuple[str, ...] = (),
) -> None:
    """a border of a panel bends down until it touches the hair below, so that nobody looks through between the two
    (side: -1 its border towards her left, 1 the one towards her right; between the heights z0 and z1; gap: what stays
    free; most: how far it may bend). on: only these locks count, and where they stand higher than the border it is
    raised to them"""
    e = b.named[name]
    v = b.points(e)
    x = SEC[e.sec].x
    n, m = e.rows()
    q = v[: n * m].reshape(n, m, 3)
    t = surface(
        b=b,
        bags=("fringe", "tight"),
        skip={e.index},
        only=e.bag,
        keep={(b.named[o].bag, b.named[o].index) for o in on} if on else None,
    )
    up = 0.02 if on else -0.0002
    w = ss(0.05, 1.0, side * np.clip(x, -1, 1))
    k = int(np.argmax(side * x))
    g = np.zeros(n)
    for i in range(n):
        p: F64 = q[i, k]
        u = unit(p - C0)
        h = strike(t, p + u * up, -u, 0.02 + up)
        g[i] = 0.0 if h is None else min(max(h - up - gap, -most) if on else max(h - gap, 0), most)
    f = ss(z0, z0 + 0.012, q[:, k, 2]) * ss(z1, z1 - 0.012, q[:, k, 2])
    g = soft(g * f, np.array([1, 2, 3, 4, 3, 2, 1]) / 16)
    v[: n * m] -= (unit(q - C0) * (g[:, None] * w[None])[..., None]).reshape(-1, 3)

def atop(b: Build, name: str, lift: float, z0: float, z1: float) -> None:
    """a strand that lies on the back hair: where it would dive into it, it is lifted over it"""
    e = b.named[name]
    v = b.points(e)
    n, m = e.rows()
    q = v[: n * m].reshape(n, m, 3)
    c: F64 = q[:, m // 4]
    t = surface(b, ("back",))
    d = np.zeros(n)
    for i in range(n):
        u = unit(c[i] - C0)
        h = strike(t, c[i] + u * 0.03, -u, 0.04)
        d[i] = 0.0 if h is None else max(0.0, 0.03 - h + lift)
    d = np.maximum(d, soft(d, np.array([1, 2, 3, 4, 5, 4, 3, 2, 1]) / 25))
    d = soft(d, np.array([1, 2, 3, 2, 1]) / 9) * ss(z0, z0 + 0.015, c[:, 2]) * ss(z1, z1 - 0.015, c[:, 2])
    v[: n * m] += (unit(c - C0) * d[:, None])[:, None].repeat(m, 1).reshape(-1, 3)

def hug(b: Build, names: tuple[str, ...], lift: float, z0: float, z1: float, past: tuple[str, ...] = ()) -> None:
    """hair-thin strands lie on the hair below them (lift: metres between it and their middle), so that no light shows
    between them and the mass from the side; seen from the front they keep their place. Fully above z1, not below z0;
    past: locks that do not count as ground"""
    t = surface(b, ("back", "tight", "fringe"), {b.named[k].index for k in (*names, *past)}, only="fringe")
    for k in names:
        e = b.named[k]
        v = b.points(e)
        n, m = e.rows()
        c = v[: n * m].reshape(n, m, 3).mean(1)
        g = ss(1.640, 1.670, c[:, 2])[:, None]
        o = unit(c - C0) if k != "S" else unit(np.array([[0, -1.0, 0]]) * (1 - g) + unit(c - C0) * g)
        d = np.zeros(n)
        for i in range(n):
            h = strike(t, c[i] + o[i] * 0.05, -o[i], 0.09)
            d[i] = 0.05 - h + lift if h is not None else np.nan
        ok = np.isfinite(d)
        d = np.interp(np.arange(n), np.where(ok)[0], d[ok]) if ok.any() else 0 * d
        d = soft(d, np.array([1, 2, 3, 2, 1]) / 9)
        v[: n * m] += np.repeat(o * (d * ss(z0, z1, c[:, 2]))[:, None], m, 0)

def tuck(
    b: Build, names: Sequence[str], over: tuple[str, ...], gap: float = 0.0009, low: int = 8, high: int = 120
) -> None:
    """these locks never come through the ones that lie over them: they pass `gap` metres under the outside of `over`
    (between `low` and `high` degrees over the middle of the head), bent softly and not point by point. So the order
    of two locks does not change on the way from the root to the tip"""
    t = surface(b, {b.named[k].bag for k in over}, keep={(b.named[k].bag, b.named[k].index) for k in over})
    for k in names:
        e = b.named[k]
        v = b.points(e)
        n, m = e.rows()
        r, _, h = aim(v)
        ds = (v - C0) / r[:, None]
        d = np.zeros(len(v))
        for i in np.where(h > low)[0]:
            if (q := strike(t, C0 + ds[i] * 0.20, -ds[i], 0.20)) is not None:
                d[i] = max(0.0, r[i] - (0.20 - q - gap))
        g = maximum_filter(d[: n * m].reshape(n, m), (3, 3), mode=("nearest", "wrap"))
        g = (
            np.maximum(gaussian_filter(g, (1.6, 1.0), mode=("nearest", "wrap")), 0)
            * ss(low - 4, low + 6, h[: n * m].reshape(n, m))
            * ss(high + 6, high - 6, h[: n * m].reshape(n, m))
        )
        v[: n * m] -= ds[: n * m] * g.reshape(-1, 1)

def fringe_up(b: Build, names: tuple[str, ...], rise: Table, side: float = 1.0) -> None:
    """the roots of the fringe come up to the ball: rise = millimetres by the height angle over the middle of the
    head. Below 26 degrees, where its points hang over the forehead, nothing moves"""
    for k in names:
        vs = b.points(b.named[k])
        r, a, h = aim(vs)
        d = along(h, rise) * (1 - side * ss(38.0, 62.0, np.abs(a)) * ss(56.0, 44.0, h))
        vs += (vs - C0) / r[:, None] * d[:, None] * 0.001

# width of the ink line round the locks of a bag; the bags that are missing here have none
INKED: Final[dict[str, float]] = {
    "back": 0.0019,
    "mid": 0.0015,
    "inner": 0.0013,
    "front": 0.0019,
    "fringe": 0.0021,
    "wisp": 0.0014,
    "tight": 0.0013,
    "braid": 0.0012,
}

def build(ctx: Ctx) -> None:
    b = Build(ctx)
    mat = hairlook.material("HAIR")
    _ = hairlook.ink(INK)
    back(b)
    front(b)
    fringe_strands(b)
    swept(b)
    flyaways(b)
    ornament(b)
    hairline(b)  # the groups, each lock as it is drawn
    # then everything comes together on one round head: first the common surface, then which lock lies over which,
    # last the shell under all of it and the parting
    puff(b)
    settle(b)
    level(b)
    swell(b)
    onto(b, "W0", [(0, -0.0115), (0.012, -0.0040), (0.022, -0.0010), (0.036, -0.0002), (1, 0.0001)], 1.625, 1.650)
    atop(b, "W0", 0.0010, 1.592, 1.700)
    for sd in "LR":
        # on the crown the front panel lies over the one behind it from the parting down
        for p, q in ("65", "53", "32", "21"):
            tuck(b, (f"hair_b{sd}{q}",), (f"hair_b{sd}{p}",), 0.0003, 18)
    tuck(b, ("tT0",), ("hair_bL6",), 0.0002, 32)
    sew(b, "W11", -1, 1.590, 1.660, -0.0004, 0.003, ("R1d",))
    tuck(b, ("R1d",), ("W11",), 0.0004, 8, 50)
    tuck(b, ("R2",), ("R1a",), 0.0004, 30)
    under = ("R2", "L2", "R1a", "A1", "A2", "B1", "B2", "C1", "C2", "FR", "FL")
    tuck(b, [*(k for k in b.named if k[0] == "H"), *under], ("R1c", "L1a", "L1c", "R1d", "L1d"))
    tuck(b, ("B1",), ("B2", "C2"), 0.0006, 25)
    tuck(b, ("C1", "A2"), ("C2",), 0.0006, 25)
    # thin strands lie on what is below them, the borders of the front panels touch it: first the rear ones, then the
    # front ones
    hug(b, ("S",), 0.0002, 1.590, 1.600)
    hug(b, ("W12",), -0.0004, 1.575, 1.590, ("W11", "W13"))
    hug(b, ("W13",), -0.0001, 1.575, 1.590, ("W11", "W12"))
    hug(b, ("W3", "W4"), -0.0002, 1.530, 1.545)
    sew(b, "R1c", 1, 1.572, 1.690, 0.0002)
    sew(b, "L1a", -1, 1.572, 1.690, 0.0002)
    sew(b, "L1c", -1, 1.652, 1.686, most=0.0014)
    for k, x, z in (("R1d", -1, 1.655), ("L1d", 1, 1.655), ("L1c", 1, 1.655), ("R1c", -1, 1.604), ("L1a", 1, 1.604)):
        sew(b, k, x, z, 1.730, 0.0004, 0.0025)
    # before the flower: no dark gap between the crown and the strand that runs under the petals
    sew(b, "hair_bL6", 1, 1.652, 1.704, 0.0005, 0.0045)
    layers(b)
    shell(b)
    hairroots(b)
    parting(b)
    b.renorm()
    # strands thinner than the rim light is wide must not glow like wires
    fine = hairlook.material("HAIR_F", rim=0.45, fine=True)
    for k, bs in b.bags.items():
        bs.flush(ctx, "hair_" + k, fine if k == "fly_f" else mat, INKED.get(k, 0.0))

def hwt(
    length: float, r: float, w: float, low: float = 1.0, k: tuple[float, float, float, float] = (0.84, 0.58, 0.31, 0.11)
) -> Table:
    """half width table of a crown-to-hip lock: r at the parting, full width w from 9 cm on, `low` scales the lower
    half; keeps its body until the curl"""
    return [
        (0, r),
        (0.03 / length, r + (w - r) * 0.45),
        (0.09 / length, w * 0.97),
        (0.15 / length, w),
        (0.42, w * (1 + low) / 2),
        (0.55, w * low * k[0]),
        (0.68, w * low * k[1]),
        (0.80, w * low * k[2]),
        (0.91, w * low * k[3]),
        (1, 0),
    ]

def parting(b: Build) -> None:
    """a drawn line in the valley where the panels of both sides meet, from the arched loops to the back of the crown"""
    vs: list[list[float]] = []
    fs: Faces = []
    n = 0
    for k in ("back", "tight", "front", "fringe"):
        if k in b.bags:
            bs = b.bags[k]
            v = np.concatenate(bs.points)
            vs += v.tolist()
            fs += [tuple(i + n for i in f) for f in bs.faces if v[f[0], 2] > 1.67]
            n += len(v)
    t = BVHTree.FromPolygons(vs, fs)

    def top(x: float, y: float) -> float | None:
        q = t.ray_cast((x, y, 1.76), (0, 0, -1))[0]
        return None if q is None else q.z

    xs: list[float] = np.linspace(-0.0045, 0.0045, 13).tolist()
    lowest: list[Point] = []
    for y in np.linspace(-0.043, 0.078, 60).tolist():
        if h := [(z + abs(x) * 0.12, x, z) for x in xs if (z := top(x, y)) is not None]:
            _, x, z = min(h)
            lowest.append((x, y, z))
    ps = np.array(lowest)
    g = np.exp(-0.5 * (np.arange(-15, 16) / 5.5) ** 2)
    g /= g.sum()
    qs = np.stack([soft(np.clip(ps[:, 0], -0.0022, 0.0022), g), ps[:, 1], ps[:, 2]], 1)
    t_ = unit(np.gradient(qs, axis=0))
    up = np.array([0, 0, 1.0]) - t_ * t_[:, 2:3]
    up = unit(up)
    sd = np.cross(t_, up)
    w = (
        0.00062
        * np.interp(np.linspace(0, 1, len(qs)), [0, 0.08, 0.45, 0.80, 1], [0.2, 1, 0.9, 0.4, 0])
        * (1 + 0.20 * np.sin(np.arange(len(qs)) * 0.31 + 1))
    )
    hs = [z if (h := top(x, y)) is None else h for x, y, z in qs.tolist()]
    qs[:, 2] = np.array(hs) + 0.0001
    line = np.concatenate([qs - sd * w[:, None] - up * 0.0003, qs + up * 0.0003, qs + sd * w[:, None] - up * 0.0003])
    m = len(qs)
    fs = [(i, i + m, i + 1 + m, i + 1) for i in range(m - 1)]
    fs += [(i + m, i + 2 * m, i + 1 + 2 * m, i + 1 + m) for i in range(m - 1)]
    a, b_, _, d_ = (line[i] for i in fs[0])
    if np.cross(b_ - a, d_ - a)[2] <= 0:
        fs = [f[::-1] for f in fs]
    _ = b.ctx.mesh(
        name="hair_parting",
        v=line,
        fs=fs,
        mats=toon.toon("HAIR_INK", "#6E2A18", "#4E1A16", cast=0.0, rim=0.0),
        weights="head",
        outline=0,
        normals="keep",
    )

def fringe_strands(b: Build) -> None:
    """the hair-thin ones: the long strand that crosses the fringe, the small tip at the bridge of the nose, the
    strand that falls over the corner of the right eye, a loose one beside the left ear"""
    blade(b, "S", "hair_fC", sec="hairline", tw_root=0.10, fine=0.0010, pale=0.024)
    blade(b, "T1", "hair_fC", sec="hairline", tw_root=0.10)
    blade(
        b=b,
        name="RT",
        chain="hair_fR",
        sec="hairline",
        tw_root=0.10,
        edges=[Border(-1, 1.584, 1.632, 1.6225)],
        meet=(-1, 1.6225, 0.0016),
    )
    blade(b, "L1e", "hair_cL", sec="hairline", tw_root=0.10, rigid=(1.625, 1.665))
    rims(b)

def ear(ps: F64) -> F64:
    """her left side: the locks behind the ear stay close to the neck above the shoulder so that ear, ribbons and
    tassel are free"""
    f = (ss(1.36, 1.48, ps[:, 2]) * ss(0.062, 0.098, np.abs(ps[:, 0])))[:, None]
    return f * np.array([-0.012, 0.014, 0])

@final
@dataclass(frozen=True, slots=True)
class Panel:
    """a big lock that runs from the parting over the crown to the hip"""

    path: F64
    lift: float  # height over the form
    root: float  # half width at the parting
    width: float
    tilt: float  # how strongly it is tilted: its rear border lies on the panel behind it
    dip: float

@final
@dataclass(frozen=True, slots=True)
class Bend:
    """bends a lower path for its side: the right side is a relaxed variation of the left one, never a mirror copy"""

    s: int  # 1 her left, -1 her right
    rng: np.random.Generator

    def __call__(self, path: Sequence[Point], a: float = 1.0, tuck: float = 0.145) -> F64:
        ps = np.array(path, float)
        g = np.linspace(0, 1, len(ps))[:, None] ** 1.4
        if self.s < 0:
            ps = ps + g * self.rng.normal(0, 1, (1, 3)) * np.array([0.013, 0.010, 0.020]) * a
            ps[:, 1:] += (np.sin(np.linspace(0, 1, len(ps)) * 5 + self.rng.random() * 6) * 0.006 * g[:, 0])[:, None]
            f = ss(1.34, 1.50, ps[:, 2])
            ps[:, 0] *= 1 - tuck * f * ss(0.160, 0.08, ps[:, 1])
            # behind her right ear and at the nape the hair stays closer to the neck (silhouettes of `prof` and
            # `cover`)
            ps[:, 1] -= 0.008 * f * ss(0.07, 0.12, ps[:, 1])
        ps[:, 0] *= self.s
        return ps

def outer() -> tuple[dict[str, Panel], dict[str, Bend]]:
    """the big locks of both sides by their names, and per side (L, R) what bends its lower paths"""
    panels: dict[str, Panel] = {}
    bends: dict[str, Bend] = {}
    for s, sd in ((1, "L"), (-1, "R")):
        r = s < 0
        var = bends[sd] = Bend(s, np.random.default_rng(7 if r else 3))
        # name, root on the parting, azimuth, via, start before the root, height over the form, half width at the root
        # and of the panel, tilt, dip, lower path. No two of the same width
        rows = (
            [
                ("1", 0.056, 7, None, 0.022, 0.0010, 0.009, 0.0300, 1.0, 0.0024, B1),
                ("2", 0.050, 25, None, 0.024, 0.0010, 0.011, 0.0250, 1.0, 0.0012, B2),
                ("3", 0.034, 42, None, 0.022, 0.0012, 0.012, 0.0330, 1.0, 0.0018, B3),
                ("5", 0.016, 57, None, 0.018, 0.0014, 0.011, 0.0240, 1.0, 0.0030, B5),
                ("6", 0.002, 69, None, 0.010, 0.0016, 0.010, 0.0270, 1.0, 0.0074, F3),
            ]
            if r
            else [
                ("1", 0.056, 9, None, 0.022, -0.0014, 0.009, 0.0285, 0.2, 0.0, B1),
                ("2", 0.052, 24, None, 0.026, 0.0006, 0.011, 0.0330, 1.0, 0.0010, B2),
                ("3", 0.034, 38, (0.040, 0.068, 1.70), 0.026, 0.0010, 0.0125, 0.0230, 1.0, 0.0016, B3),
                ("5", 0.010, 49.5, (0.060, 0.052, 1.690), 0.024, 0.0018, 0.0150, 0.0270, 1.0, 0.0026, B5),
                ("6", -0.016, 62, (0.067, 0.030, 1.684), 0.015, 0.0012, 0.0155, 0.0205, 1.0, 0.0036, F3),
            ]
        )
        for k, ry, a, via, sw, lift, rw, w, tilt, dip, lower in rows:
            low = var(lower, tuck=0.080 if k == "6" else 0.120 if k == "5" else 0.145)
            low = low if r or k not in "56" else low + ear(low) * 0.75
            h_ = crown(ry, a, s, via, sweep=sw)
            panels[sd + k] = Panel(
                path=np.concatenate([np.where((h_[:, 2] < 1.70)[:, None], dome(h_), h_), low]),
                lift=lift,
                root=rw,
                width=w,
                tilt=tilt,
                dip=dip,
            )
    return panels, bends

def back(b: Build) -> None:
    panels, bends = outer()
    form = Curtain([q.path for q in panels.values()])
    for s, sd in ((1, "L"), (-1, "R")):
        r = s < 0
        var = bends[sd]
        # where the end of a lock begins to turn, and by how many degrees
        sw: dict[str, Span] = (
            {
                "1": (0.68, 28),
                "2": (0.70, -22),
                "3": (0.64, 34),
                "4": (0.62, -22),
                "5": (0.66, 24),
                "6": (0.68, -12),
                "7": (0.6, 4),
            }
            if r
            else {
                "1": (0.70, -14),
                "2": (0.68, 26),
                "3": (0.66, -30),
                "4": (0.62, 24),
                "5": (0.64, -22),
                "6": (0.68, 8),
                "7": (0.6, 0),
            }
        )
        # crown panels that run on as the big outer locks: thin bands that lie on the form of the head, the front one
        # always over the one behind it. Down from the shoulders they gain body and come apart
        for k, low, t0z in (
            ("1", 1.0, 1.580),
            ("2", 1.02, 1.566),
            ("3", 0.96, 1.588),
            ("5", 1.06, 1.560),
            ("6", 0.95, 1.574),
        ):
            crown_panel(b, form, panels[sd + k], s, k, low, t0z, sw[k])
        for k, low, ph in (("4", B4, SOFT), ("7", F2, FAN)):
            ps = var(low)
            ps = ps if r else ps + ear(ps) * 0.8
            # they hang between the big locks and the middle layer until they come out below the shoulders
            ps = form.under(ps, 0.006 if k == "4" else 0.007)
            w = (1, 1) if k == "4" else (0.60, 0.55)
            _ = b.main(
                name=f"hair_b{sd}{k}",
                p=ps,
                hw=[
                    (0, 0.008),
                    (0.12, 0.018 * w[0]),
                    (0.36, 0.0230 * w[0]),
                    (0.52, 0.0195 * w[1]),
                    (0.66, 0.0130 * w[1]),
                    (0.80, 0.0068 * w[1]),
                    (0.91, 0.0024 * w[1]),
                    (1, 0),
                ],
                swing=ph,
                nodes=11,
                h=[(0, 0.25), (0.4, 0.30), (1, 0.5)],
                n=60,
                k=[(0, 8), (0.4, 4), (0.7, 0), (1, 0)],
                twist=[(0, 0), (1, s * 0.5)],
                under=0.5 if k == "4" else 0.08,
                rigid=(1.49, 1.56),
                t0z=1.555,
                tw_tip=0.10,
                sw=sw[k],
                cut=0.84,
                tone=[(0, 0.35), (0.5, 0.22), (1, 0.08)]
                if k == "4"
                else [(0, 0.62), (0.24, 0.50), (0.38, 0.12), (1, 0)],
            )
            b.part(
                name=f"hair_b{sd}{k}",
                seed=int(k) + (20 if r else 0),
                n=3 if k == "4" else 2,
                under=0.4 if k == "4" else 0.1,
            )
        q0 = np.random.default_rng(21 if r else 8)
        clumps(b, s, var, q0)
        middle_layer(b, form, s, var, q0)
        inner_layer(b, form, s, var)
    # closes the nape
    _ = b.between(
        a_="hair_iL1",
        b_="hair_iR1",
        be0=0.5,
        be1=0.5,
        a=0.0,
        b=0.80,
        w=0.030,
        seed=260,
        bag="inner",
        lift=-0.002,
        h=0.16,
        tone=[(0, 0.92), (0.3, 0.80), (1, 0.68)],
        under=0.05,
        root=0.8,
    )

def crown_panel(b: Build, form: Curtain, q: Panel, s: int, k: str, low: float, t0z: float, sw: Span) -> None:
    """low: share of its width that is left in the lower half; t0z: height at which its chain begins"""
    r = s < 0
    name = f"hair_b{'R' if r else 'L'}{k}"
    lift, tilt = q.lift, q.tilt
    ls = plen(q.path)
    fan = k == "6"
    # it rises a little beside the parting
    off = [
        (0, -0.010),
        (0.010, -0.0032),
        (0.020, lift * 0.5 + 0.0008),
        (0.036, lift + 0.0021),
        (0.070, lift + 0.0019),
        (0.150, lift - 0.0007 * (not fan)),
        (0.30, lift - 0.0002 * (not fan)),
        (0.5, lift * 0.8),
        (0.8, 0),
    ]
    made = b.main(
        name=name,
        p=q.path,
        hw=hwt(ls, q.root, q.width, low),
        swing=FAN if fan else SOFT,
        nodes=12,
        sec="flat",
        h=[(0, 0.045), (0.16, 0.045), (0.36, 0.11), (0.50, 0.26), (0.7, 0.42), (1, 0.5)],
        n=138,
        k=[(0, 9), (0.2, 8.5), (0.4, 5), (0.7, 0), (1, 0)],
        t0z=t0z,
        offm=off,
        twist=[
            (0, 0),
            (0.12, 0),
            (0.26, -s * 0.08 * tilt),
            (0.45, -s * 0.14 * tilt),
            (1, s * (0.45 if k in "25" else -0.35)),
        ],
        under=0.10 if fan else 0.5,
        tw_tip=0.10,
        sw=sw,
        cut=0.84,
        tone=[(0, 0), (1, 0)] if k in "125" else [(0, 0), (0.3, 0.0), (0.45, 0.10), (1, 0.05)],
    )

    def edge(t: F64, x: F64) -> F64:
        behind = [0, 0.0002, 0.0004, 0.0005, 0.0007, 0.0028, 0.0044]
        return tilt * 0.5 * (1 - s * x) * np.interp(t, [0, 0.02, 0.05, 0.09, 0.14, 0.24, 0.34], behind) - q.dip * (
            0.5 * (1 + s * x)
        ) ** np.interp(t, [0.13, 0.26], [4.0, 1.3]) * np.interp(
            t, [0, 0.03, 0.08, 0.25, 0.35], [0, 0.3, 1.0, 1.0, 0.30 if fan else 1.0]
        )

    wrap(
        b=b,
        e=made,
        z0=1.270,
        z1=1.345,
        lift=lambda t: along(t * 0.84 * ls, off) + (0.0028 if r else 0.0016) * fan * ss(0.22, 0.33, t),
        edge=edge,
        form=form,
        deep=0.0020,
    )
    b.part(name, int(k) + (20 if r else 0), n=4 if k in "125" else 3, a=(0.36, 0.50), under=0.1 if fan else 0.4)

def clumps(b: Build, s: int, var: Bend, q0: np.random.Generator) -> None:
    """what joins the big locks behind and what leaves them"""
    r = s < 0
    big = f"hair_b{'R' if r else 'L'}"
    more = 50 if r else 0
    # locks between the big ones: inside a clump they reach the tips, between two clumps they end early (gaps open
    # below the waist)
    for i, (a_, b_, e0, e1, a, e, w, l0, l1, tn) in enumerate(
        [
            ("1", "2", 0.48, 0.40, 0.40, 0.96, 0.0150, -0.003, -0.004, 0.10),
            ("1", "2", 0.25, 0.10, 0.52, 1.02, 0.0090, -0.004, 0.020, 0.0),
            ("2", "3", 0.50, 0.45, 0.38, 0.80, 0.0165, -0.005, -0.002, 0.34),
            ("3", "4", 0.40, 0.55, 0.40, 1.01, 0.0135, -0.004, 0.014, 0.05),
            ("4", "5", 0.40, 0.35, 0.36, 0.80, 0.0165, -0.005, 0.000, 0.38),
            ("5", "6", 0.35, 0.42, 0.34, 0.66, 0.0140, -0.005, -0.002, 0.36),
            ("5", "6", 0.86, 0.90, 0.46, 0.99, 0.0110, -0.002, 0.004, 0.12),
            ("6", "7", 0.35, 0.30, 0.40, 0.90, 0.0085, -0.004, 0.006, 0.05),
        ]
    ):
        _ = b.between(
            a_=big + a_,
            b_=big + b_,
            be0=e0,
            be1=e1,
            a=a,
            b=e,
            w=w,
            seed=i + more,
            lift=l0,
            lift1=l1,
            tone=tn,
            under=0.4 if b_ in "345" else 0.1,
            sw=(0.45, q0.uniform(-38, 38)),
        )
    for i, (k, x0, x1, d0, d1, a, e, w, cu) in enumerate(
        [
            ("1", -0.012, -0.036, -0.004, 0.014, 0.46, 0.93, 0.0095, 0),
            ("2", 0.012, 0.034, -0.004, 0.016, 0.50, 1.03, 0.0110, 0),
            ("3", -0.012, -0.026, -0.004, 0.016, 0.52, 1.0, 0.0085, 0),
            ("5", 0.012, 0.038, -0.004, 0.010, 0.50, 1.05, 0.0115, 0),
            ("5", -0.010, -0.024, -0.004, -0.014, 0.54, 0.97, 0.0080, 0),
            ("6", 0.008, 0.036, -0.003, 0.004, 0.46, 1.02, 0.0085, 0.03),
            ("6", -0.008, -0.036, -0.003, -0.010, 0.48, 0.96, 0.0110, -0.02),
            ("7", 0.003, 0.020, -0.002, 0.004, 0.36, 0.86, 0.0042, 0.05),
            ("4", 0.008, 0.028, -0.004, 0.012, 0.54, 1.05, 0.0075, 0),
        ]
    ):
        _ = b.peel(
            name=big + k,
            x0=x0 * s,
            x1=x1 * s,
            d0=d0,
            d1=d1,
            a=a,
            b=e,
            w=w,
            seed=i + more,
            curl=cu * s,
            under=0.1 if k in "67" else 0.4,
            sw=(0.5, q0.uniform(-40, 40)),
        )
    # free loops that open the silhouette: one far out at the side, one behind the back (skinned to the big locks
    # next to them)
    for ps, w, ch in (
        (F5, (0.0062, 0.0080, 0.0062, 0.0034), big + "6"),
        (S1 if r else S2, (0.0046, 0.0058, 0.0046, 0.0026), big + "2"),
    ):
        _ = b.lock(
            bag="wisp",
            p=var(ps),
            w=[(0, 0.002), (0.2, w[0]), (0.55, w[1]), (0.80, w[2]), (0.93, w[3]), (1, 0)],
            h=0.52,
            sec="both",
            n=60,
            style=Style(chains=ch, tw_root=0.2, twist=[(0, 0), (1, s * 0.8)], under=0.0, wob=0.08),
        )
    # hair-thin strands that swing free of the mass
    for i, (k, x1, d1, a, e, w, cu) in enumerate(
        [
            ("1", -0.016, 0.030, 0.42, 0.86, 0.0026, -0.03),
            ("3", 0.022, 0.036, 0.40, 0.92, 0.0030, 0.03),
            ("5", 0.034, 0.028, 0.36, 0.94, 0.0030, 0.02),
            ("6", 0.040, 0.008, 0.44, 0.96, 0.0026, -0.04),
            ("2", -0.022, 0.026, 0.50, 0.98, 0.0024, 0.03),
        ]
    ):
        _ = b.peel(
            name=big + k,
            x0=0.004 * s,
            x1=x1 * s,
            d0=0.003,
            d1=d1,
            a=a,
            b=e,
            w=w,
            seed=20 + i + more,
            bag="stray",
            curl=cu * s,
            pw=1.0,
            under=0.1,
            h=0.6,
            sw=(0.4, q0.uniform(-30, 30)),
            wave=0.006,
        )

def middle_layer(b: Build, form: Curtain, s: int, var: Bend, q0: np.random.Generator) -> None:
    """darker, hangs straighter and fills between the outer locks"""
    r = s < 0
    mid = f"hair_m{'R' if r else 'L'}"

    def start(a: float, z: float, o: float) -> F64:
        return dome(az(a, z) * [s, 1, 1], o) if r else az(a, z, o) * [s, 1, 1]

    for i, (low, a) in enumerate(((M1, 21), (M2, 42), (M3, 66)) if r else ((M1, 18), (M2, 34), (M3, 47))):
        ps = var(low, 0.8)
        ps = ps if r else ps + ear(ps)
        ps = np.concatenate([[start(a, 1.64, -0.013), start(a, 1.585, -0.012)], ps])
        _ = b.main(
            name=f"{mid}{i + 1}",
            p=form.under(ps, 0.0145),
            hw=[
                (0, 0.012),
                (0.1, 0.022),
                (0.38, 0.0260),
                (0.54, 0.0215),
                (0.68, 0.0150),
                (0.81, 0.0080),
                (0.92, 0.0028),
                (1, 0),
            ],
            swing=MID,
            nodes=10,
            bag="mid",
            group="hair_mid",
            h=[(0, 0.22), (0.4, 0.28), (1, 0.5)],
            n=48,
            k=[(0, 8), (0.4, 5), (0.7, 0), (1, 0)],
            tone=[(0, 0.62), (0.3, 0.55), (0.6, 0.44), (1, 0.28)],
            t0z=1.57,
            rigid=(1.50, 1.58),
            twist=[(0, 0), (1, s * 0.4)],
            under=0.4,
            cut=0.84,
            sw=(0.62, q0.uniform(-40, 40)),
        )
        b.part(f"{mid}{i + 1}", 40 + i + (20 if r else 0))
    for i, (a_, b_, e0, e1, a, e, w) in enumerate(
        [
            ("1", "2", 0.4, 0.5, 0.30, 0.90, 0.0150),
            ("2", "3", 0.35, 0.45, 0.30, 0.86, 0.0150),
            ("2", "3", 0.7, 0.78, 0.45, 1.0, 0.0095),
        ]
    ):
        _ = b.between(
            a_=mid + a_,
            b_=mid + b_,
            be0=e0,
            be1=e1,
            a=a,
            b=e,
            w=w,
            seed=100 + i + (50 if r else 0),
            bag="mid",
            lift=-0.004,
            lift1=-0.010 if i % 2 else 0.006,
            tone=0.58,
            under=0.4,
            sw=(0.5, q0.uniform(-45, 45)),
        )

def inner_layer(b: Build, form: Curtain, s: int, var: Bend) -> None:
    """dark, seen beside the neck and between arms and skirt"""
    r = s < 0
    inner = f"hair_i{'R' if r else 'L'}"
    more = 50 if r else 0
    m = np.array([s, 1, 1])
    starts: tuple[list[Point | F64], list[Point | F64]] = (
        (
            [dome(az(28, 1.60) * m, -0.020)],
            [dome(az(50, 1.605) * m, -0.020), (-0.0590, 0.0860, 1.565), (-0.0655, 0.0745, 1.532)],
        )
        if r
        else ([az(26, 1.60, -0.024)], [az(48, 1.60, -0.022), (0.0700, 0.0820, 1.555), (0.0745, 0.0690, 1.525)])
    )
    for i, (low, start) in enumerate(zip((I1, I2), starts)):
        ps = var(low, 0.6)
        ps = np.concatenate([np.array(start), ps if r else ps + ear(ps)])
        _ = b.main(
            name=f"{inner}{i + 1}",
            p=form.under(ps, 0.022 if r or not i else 0.016),  # behind her right ear, not through it
            hw=[
                (0, 0.022 if r else 0.018),
                (0.05, 0.026 if r else 0.020),
                (0.12, 0.032 if r else 0.024),
                (0.45, 0.033),
                (0.75, 0.027),
                (0.9, 0.014),
                (1, 0),
            ],
            swing=INN,
            nodes=9,
            bag="inner",
            group="hair_inner",
            h=0.22,
            n=60,
            k=[(0, 7), (0.5, 3), (1, 0)],
            tone=[(0, 0.90), (0.12, 0.80), (0.4, 0.70), (1, 0.62)],
            t0z=1.56,
            rigid=(1.50, 1.57),
            under=0.08,
        )
    _ = b.between(
        a_=inner + "1",
        b_=inner + "2",
        be0=0.5,
        be1=0.5,
        a=0.0,
        b=0.98,
        w=0.026,
        seed=200 + more,
        bag="inner",
        lift=-0.004,
        h=0.25,
        tone=[(0, 0.90), (0.3, 0.78), (1, 0.66)],
        under=0.05,
        root=0.8,
    )
    for k, x0, x1, d1, seed, tn, under in (
        ("2", 0.012, 0.034, -0.010, 210, 0.85, 0.1),
        ("1", 0.010, 0.03, -0.008, 211, 0.9, 0.05),
    ):
        _ = b.peel(
            name=inner + k,
            x0=s * x0,
            x1=s * x1,
            d0=-0.002,
            d1=d1,
            a=0.35,
            b=1.0,
            w=0.012,
            seed=seed + more,
            bag="inner",
            tone=tn,
            under=under,
        )

def lay(tree: BVHTree, p: Points, lift: float = 0.0013, free: float = 0.45, over: float = 0.010) -> F64:
    """a small piece lies on the hair that is already there: the upper part of its path is put on that surface (`lift`
    metres above it, the root is a point); further down it goes its own way, but passes over what lies up to `over`
    metres above it instead of diving into it"""
    ds = dense(p, 17)
    n = hull_n(ds)
    q = on_hull(ds)
    g = np.linspace(0, 1, 17)
    d0 = ((ds - q) * n).sum(1)
    d = d0.copy()
    for i in range(17):
        h = tree.ray_cast((q[i] + n[i] * 0.040).tolist(), (-n[i]).tolist(), 0.070)[0]
        if h is None:
            continue
        t = float((np.array(h[:]) - q[i]).dot(n[i])) + lift * min(1.0, 0.2 + g[i] / 0.3)
        w = 1 - ss1(free, free + 0.3, g[i])
        d[i] = t * w + (max(d0[i], t) if t - d0[i] < over else d0[i]) * (1 - w)
    for _ in range(2):
        d = soft(d, np.array([0.25, 0.5, 0.25]))
    return ds + n * (d - d0)[:, None]

# ---- her front hair: every lock is written down as rows (millimetres: x y z half width | turn in degrees | roundness
# 1/m) from the root to the tip, solved from its two drawn edges in six views at once
type Rows = list[tuple[float, float, float, float, float, float]]

@final
@dataclass(frozen=True, slots=True)
class Drawn:
    rows: Rows
    root: Rows = field(default_factory=list)  # goes before them; hidden under the other hair
    th: float = 1.6  # greatest thickness in millimetres
    # the lobes of one clump pale together, by height over this (millimetres) and not each from its own tip
    tz: float | None = None

@final
class Border(NamedTuple):
    """a border that lies on the skin gets a drawn line of its own (rims): there the skin swallows the ink hull"""

    side: int
    z0: float  # heights in metres between which the hull gives way to it
    z1: float
    top: float  # height of the point where the borders of two locks meet
    swell: float = 0.0005  # how much the line swells there

def blade_field(ps: F64) -> F64:
    """outward direction from which the turn of a lock is counted (millimetres)"""
    n = unit((ps - np.array([0, 12.0, 1600.0])) / np.array([106.0, 115.0, 120.5]) ** 2)
    z = (0.25 + 0.75 * ss(1590, 1640, ps[:, 2]))[:, None]
    return unit(n * np.concatenate([np.ones((len(ps), 2)), z], 1))

def course(rows: Rows, m: int = 160) -> tuple[F64, F64, F64, F64, F64, F64, F64]:
    """rows -> smooth path R, tangent, side, normal (metres), half width, roundness, share of the length"""
    q_ = np.asarray(rows, float)
    p = q_[:, :3]
    t = added(np.linalg.norm(np.diff(p, axis=0), axis=1) ** 0.62)
    t /= t[-1]
    q = np.linspace(0, 1, m)
    r = CubicSpline(t, p, bc_type="natural")(q)
    tn = unit(np.gradient(r, axis=0))
    f = blade_field(r)
    n = unit(f - tn * (f * tn).sum(1, keepdims=True))
    sd = np.cross(tn, n)
    a = np.radians(CubicSpline(t, q_[:, 4], bc_type="natural")(q))[:, None]
    sd, n = sd * np.cos(a) + n * np.sin(a), n * np.cos(a) - sd * np.sin(a)
    d = way(r)
    return (
        r / 1000,
        tn,
        sd,
        n,
        np.maximum(PchipInterpolator(t, q_[:, 3])(q), 0) / 1000,
        np.interp(q, t, q_[:, 5]),
        d / d[-1],
    )

# their rings lie closer together
FINE: Final[tuple[str, ...]] = ("A2", "C1", "C2", "B1", "B2", "L1a", "L1b", "L1c", "L2")

def blade(
    b: Build,
    name: str,
    chain: str,
    sec: str = "blade",
    rigid: Span | None = None,
    lk: float = 0.47,
    edges: Sequence[Border] = (),
    meet: tuple[int, float, float] | None = None,
    fine: float | None = None,
    pale: float = 0.0,
    tone: Profile = 0.0,
    under: float = 0.45,
    line: float = 1.0,
    tw_root: float = 0.05,
) -> None:
    """one lock of the front from its rows in FRONT; thin like cut paper. meet: above the point of a forehead window
    the two borders come together (which side, height of the point, metres); fine: where the lock is narrower than
    this (half width, metres) its ink line grows thin with it; pale: the shader pales the last 38 mm before a tip, by
    so much later here (metres)"""
    e = FRONT[name]
    rs, tn, s, ns, w, k, t = course(e.root + e.rows)
    if meet:
        # below the point nothing moves
        sg, za, am = meet
        g = am * ss(za - 0.001, za + 0.009, rs[:, 2]) * (1 - ss(za + 0.013, za + 0.028, rs[:, 2]))
        c = 1.0 if sec == "hairline" else 0.5
        rs = rs + s * (sg * c * g)[:, None]
        w = w + (1 - c) * g
    i = np.r_[0 : len(rs) - 1 : 4, len(rs) - 1]
    h = np.minimum(e.th / 1000 / (0.85 * np.maximum(w, 1e-4)), 0.5 if sec == "blade" else 0.8)

    def facing(ps: F64) -> F64:
        return ns[((ps[:, None] - rs[None]) ** 2).sum(-1).argmin(1)]

    r = b.lock(
        bag="fringe",
        p=rs[i],
        w=[(float(t[j]), float(w[j])) for j in i],
        h=[(float(t[j]), float(h[j])) for j in i],
        sec=sec,
        n=int(np.clip(plen(rs[::8]) / (0.0018 if name in FINE else 0.0026), 24, 110)),
        style=Style(
            chains=chain,
            rigid=rigid,
            tone=tone,
            under=under,
            line=line,
            facing=facing,
            hold=2.857,
            k=[(float(t[j]), float(k[j])) for j in i],
            tw_root=tw_root,
            tw_tip=0.05,
            melt=(0.0, 0.0),
            bend=0.06,
        ),
    )
    b.named[name] = r
    bs = b.bags["fringe"]
    vs, hair = bs.points[-1], bs.hair[-1]
    hair[:, 1] = lk + 0.004 * len(bs.hair) % 0.06
    bs.melt[-1] -= 0.35
    if fine:
        q = r.width[:-1]
        bs.ink[-1] *= np.r_[np.repeat(np.clip(q / fine, 0.15, 1), (len(bs.ink[-1]) - 1) // len(q)), 0.0]
    hair[:, 2] += pale
    if e.tz is not None:
        hair[:, 2] = np.clip((vs[:, 2] - e.tz / 1000) / 0.92, 0.0, 0.3)
    for sg, z0, z1, za, am in edges:
        bs.ink[-1] = bs.ink[-1] * (
            1 - ss(z0 - 0.006, z0 + 0.004, vs[:, 2]) * (1 - ss(z1 - 0.004, z1 + 0.004, vs[:, 2]))
        )
        q = np.maximum(k, 1e-4)
        a = w * q
        b.rims.append(
            Rim(
                line=rs + s * (sg * np.sin(a) / q)[:, None] - ns * ((1 - np.cos(a)) / q)[:, None],
                normal=ns * np.cos(a)[:, None] + s * (sg * np.sin(a))[:, None],
                along=tn * sg,
                z0=z0,
                top=za,
                swell=am,
                chain=chain,
                rigid=rigid,
            )
        )

def rims(b: Build, r0: float = 0.00034) -> None:
    """the lines where the front hair ends against the forehead: a thread along the border of a lock, pointed at both
    ends; towards the point of a window it swells away from the lock, so that the two lines run together in a dark
    wedge as they are drawn"""
    vs: list[F64] = []
    fs: Faces = []
    ws: dict[str, list[tuple[Ints, F64]]] = {}
    n = 0
    c = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    for e in b.rims:
        za, high = e.top, e.line[:, 2]
        i = np.where((high > e.z0 - 0.007) & (high < za + 0.017))[0]
        i = i[np.r_[0 : len(i) - 1 : 2, len(i) - 1]]
        k = len(i)
        g = np.linspace(0, 1, k)
        z: F64 = high[i]
        m: F64 = e.normal[i]
        sw = e.swell * ss(za - 0.0040, za + 0.0005, z) * (1 - ss(za + 0.002, za + 0.008, z))
        r = (r0 + sw) * np.minimum(np.minimum(g, 1 - g) / 0.16, 1) ** 0.8 + 1e-6
        out = np.cross(e.along[i], m)
        p = e.line[i] + m * 0.0002 + out * (sw - 0.00015)[:, None]
        v = (
            p[:, None]
            + out[:, None] * (np.cos(c)[None] * r[:, None])[..., None]
            + m[:, None] * (np.sin(c)[None] * np.minimum(r, r0)[:, None])[..., None]
        ).reshape(-1, 3)
        f: Faces = [
            (a * 6 + q, a * 6 + (q + 1) % 6, (a + 1) * 6 + (q + 1) % 6, (a + 1) * 6 + q)
            for a in range(k - 1)
            for q in range(6)
        ]
        f += [(5, 4, 3, 2, 1, 0), tuple((k - 1) * 6 + q for q in range(6))]
        a, b_, c_ = (v[f[len(f) // 2][q]] for q in (0, 1, 2))
        mid = v.reshape(k, 6, 3).mean(1)[len(f) // 2 // 6]
        f = f if np.cross(b_ - a, c_ - a).dot(a - mid) > 0 else [q[::-1] for q in f]
        # held by head and chain in the same shares as its lock
        hw = ss(e.rigid[0], e.rigid[1], p[:, 2]) if e.rigid else np.zeros(k)
        held = [(bn, ix, ww * (1 - hw[ix])) for bn, ix, ww in b.skin(e.chain, b.chain_u(e.chain, p))]
        if e.rigid:
            held.append(("head", np.arange(k), hw))
        for bn, ix, ww in held:
            ws.setdefault(bn, []).append(((ix[:, None] * 6 + np.arange(6)[None]).ravel() + n, np.repeat(ww, 6)))
        vs.append(v)
        fs += [tuple(q + n for q in s) for s in f]
        n += len(v)
    if not n:
        return
    tot = np.zeros(n)
    for q in ws.values():
        for i, w in q:
            np.add.at(tot, i, w)
    o = b.ctx.mesh(
        name="hair_rim",
        v=np.concatenate(vs),
        fs=fs,
        mats=toon.toon("HAIR_INK", "#6E2A18", "#4E1A16", cast=0.0, rim=0.0),
        weights=[(bn, i, w / tot[i]) for bn, i, w in joined(ws)],
        outline=0,
        normals="keep",
    )
    o.vertex_groups.new(name="_shell").add(list(range(n)), 1.0, "REPLACE")

FRONT: Final[dict[str, Drawn]] = {
    "FR": Drawn(
        root=[(-5, -42, 1686, 2.0, 0, 14)],
        th=0.6,
        rows=[
            (-13, -47.2, 1676, 2.6, 0, 14),
            (-19.5, -57, 1665, 3.6, 0, 14),
            (-25.8, -63.1, 1652, 3.4, 0, 14),
            (-29.2, -64.7, 1640.5, 2.6, 0, 14),
            (-30.7, -65.5, 1632, 1.4, 0, 14),
            (-31.2, -66.3, 1624.5, 0, 0, 14),
        ],
    ),
    "FL": Drawn(
        root=[(4, -42, 1686, 2.0, 0, 14)],
        th=0.6,
        rows=[
            (9, -48.3, 1676, 2.6, 0, 14),
            (14.5, -58.5, 1665, 3.4, 0, 14),
            (19.4, -65.3, 1652.5, 3.2, 0, 14),
            (22.3, -67.7, 1642, 2.4, 0, 14),
            (24.2, -67.8, 1634.5, 1.2, 0, 14),
            (25.1, -68.5, 1628.5, 0, 0, 14),
        ],
    ),
    "A1": Drawn(
        root=[(-2, -42, 1690, 1.6, -5.2, 20)],
        tz=1563.5,
        rows=[
            (-1, -53.8, 1687, 2, -5.2, 20),
            (-12.7, -66.4, 1670.5, 4.8, -11.4, 21.4),
            (-19.8, -71.8, 1655.8, 6.1, -12.6, 22.4),
            (-23.9, -72.7, 1641.8, 6.7, -13.7, 23.2),
            (-24.6, -72, 1628.3, 6.9, -17.4, 24),
            (-24.1, -71.4, 1615.5, 5.4, -19.3, 23.2),
            (-24.7, -69.1, 1603.6, 4.1, -19.6, 22.6),
            (-24.4, -67.2, 1592.2, 2.1, -20, 21.9),
            (-22, -66.6, 1581.1, 1.2, -23.2, 21.2),
            (-18.7, -66.6, 1570.9, 0.3, -32.5, 20.6),
            (-11.3, -63.6, 1564.2, 0, -44.1, 20),
        ],
    ),
    "A2": Drawn(
        root=[(2, -42, 1690, 1.0, 7.2, 20)],
        tz=1563.5,
        rows=[
            (2, -53.7, 1687, 1, 7.2, 20),
            (10.1, -64.5, 1674.1, 3.8, 24.9, 21.9),
            (14.8, -69.5, 1664.2, 5.5, 35.6, 22.8),
            (17.7, -72.2, 1654.5, 6.6, 44.1, 23.5),
            (19, -73.8, 1645.1, 7.4, 51, 23.9),
            (20, -75.2, 1636.4, 7.5, 52.1, 23.4),
            (20.9, -75.9, 1628, 7.3, 48.3, 22.9),
            (21.3, -75.5, 1620, 6.9, 41.8, 22.5),
            (21, -73.5, 1612.6, 5.9, 33.1, 22.1),
            (20.6, -70.4, 1606, 4.6, 21.6, 21.7),
            (20.3, -68.6, 1599.2, 4, 31.2, 21.3),
            (19.4, -69.6, 1592.5, 3.9, 49.9, 21),
            (17.9, -70.4, 1586, 2.7, 57.9, 20.6),
            (15.9, -70.6, 1579.9, 0.8, 55.3, 20.3),
            (13.2, -70.4, 1574, 0, 55.2, 20),
        ],
    ),
    "B1": Drawn(
        root=[(-1, -42, 1690, 1.8, 12.1, 14)],
        tz=1563.5,
        rows=[
            (0, -53, 1687, 2.1, 12.1, 14),
            (-9.8, -67.2, 1670.3, 5.2, -7.1, 14.7),
            (-15.1, -73.8, 1654.8, 6.8, -15.1, 15.2),
            (-17.2, -76.2, 1640.1, 7.9, -17.7, 15.6),
            (-17.9, -76.6, 1626.2, 8.4, -19.4, 16),
            (-18.4, -75.8, 1613.1, 8.1, -23.3, 15.6),
            (-19, -74.1, 1600.9, 7.2, -30.5, 15.3),
            (-18.1, -71.9, 1589.6, 5.4, -41, 14.9),
            (-14.4, -70.1, 1579.3, 3.1, -45.9, 14.6),
            (-8.9, -68.8, 1570.1, 1.2, -45.6, 14.3),
            (-1.2, -66.5, 1564.1, 0, -47.9, 14),
        ],
    ),
    "C2": Drawn(
        root=[(0, -42, 1690, 2.6, -6.1, 20)],
        tz=1563.5,
        rows=[
            (0, -52.5, 1687.1, 3, -6.1, 20),
            (-1.2, -67.8, 1670.2, 13.6, -3.2, 24.6),
            (-2.7, -79.3, 1655.7, 19.8, -7.6, 27.8),
            (-2.9, -86, 1640.7, 21.3, -10.7, 30.5),
            (-1.8, -88.2, 1625.5, 19.8, -13, 30.8),
            (-0.5, -87.6, 1611.2, 16.4, -14.4, 28),
            (0.1, -84.2, 1598.7, 12.3, -13.6, 25.3),
            (0.1, -78.5, 1588.3, 8.2, -0.7, 22.8),
            (2.6, -71.9, 1579.8, 5.6, 20.6, 20.4),
            (1.6, -68.3, 1571.2, 0, 38.9, 18),
        ],
    ),
    "C1": Drawn(
        root=[(1.5, -42, 1690, 1.4, 5.6, 20)],
        tz=1563.5,
        rows=[
            (1.5, -53.8, 1687, 1.5, 5.6, 20),
            (9.7, -66.2, 1673, 4.2, 25.8, 21.9),
            (13.6, -72.8, 1662.1, 5.4, 34.2, 22.8),
            (15.7, -77.3, 1651.6, 6.3, 38, 23.4),
            (16.6, -80.5, 1641.7, 7.1, 40, 23.9),
            (16.7, -82.7, 1632.1, 7.5, 41.1, 23.1),
            (16.3, -83.7, 1622.8, 7.8, 41.8, 22.4),
            (15.5, -83.2, 1614, 8.1, 42.3, 21.8),
            (14.5, -81, 1605.8, 8.2, 41.3, 21.1),
            (13.4, -77.4, 1598.6, 7.2, 41.7, 20.6),
            (10.8, -74.1, 1591.9, 7.4, 36.7, 20),
            (8.7, -70.9, 1585.5, 6.7, 28.7, 19.5),
            (6.2, -68.9, 1578.9, 5.5, 25.1, 19),
            (4.1, -69.1, 1572.3, 3.4, 18.6, 18.5),
            (5, -71.2, 1566.6, 0, 23.7, 18),
        ],
    ),
    "B2": Drawn(
        root=[(-1, -42, 1690, 2.4, -9.8, 12)],
        tz=1563.5,
        rows=[
            (0, -54.1, 1687, 3.1, -9.8, 12),
            (-11.7, -64.5, 1673.4, 3.4, -18.6, 12.9),
            (-16.8, -70.5, 1662.5, 3.9, -25.5, 13.3),
            (-18.8, -74.7, 1651.9, 4.5, -31.4, 13.7),
            (-19, -78, 1641.9, 5.1, -35.6, 13.9),
            (-18, -80.2, 1632.4, 5.6, -37.8, 14),
            (-16.6, -81.5, 1623.3, 6, -37.7, 14),
            (-15.2, -81.8, 1614.5, 6.2, -35.4, 14),
            (-14.2, -81.2, 1606.1, 6.3, -31.4, 14),
            (-13.5, -80.1, 1598, 6.4, -27.1, 14),
            (-11.9, -78.3, 1590.4, 6.4, -19, 14),
            (-8.7, -76, 1583.8, 6.6, -13.3, 14),
            (-4.1, -74.1, 1578.4, 6.4, -8.6, 14),
            (-0.8, -73.1, 1572.3, 4.2, -2.4, 14),
            (3.3, -72.2, 1567, 1.9, -1.9, 14),
            (8.6, -70, 1563.4, 0, -4.4, 14),
        ],
    ),
    "S": Drawn(
        th=0.8,
        rows=[
            (-4, -55.2, 1687, 0.6, 0, 10),
            (-9.7, -63.5, 1680.5, 0.8, -1.3, 10),
            (-13.2, -70.7, 1671.4, 0.8, -2.6, 10),
            (-14.8, -76.3, 1661.1, 0.8, -3.9, 10),
            (-15.8, -80.4, 1650.5, 0.8, -5.3, 10),
            (-16.2, -83.3, 1639.9, 0.8, -6.6, 10),
            (-13.8, -86, 1629.8, 0.8, -7.7, 10),
            (-9.7, -87.8, 1620, 0.8, -8.4, 10),
            (-6.8, -87.5, 1609.5, 0.8, -8.6, 10),
            (-4.3, -85.6, 1599.5, 0.7, -8.2, 10),
            (-1.7, -83.4, 1593, 0.6, -7.8, 10),
            (1.1, -81.1, 1587, 0.4, -7.3, 10),
            (4.5, -78.9, 1581.6, 0.2, -6.6, 10),
            (7.8, -77, 1577, 0.1, -5.6, 10),
            (10.6, -75.6, 1573.2, 0, -4.5, 10),
        ],
    ),
    "T1": Drawn(
        th=0.45,
        rows=[
            (-4.5, -73.5, 1577.5, 0.2, 0, 10),
            (-6, -74.2, 1574, 0.4, 0, 10),
            (-7.6, -74.2, 1571.3, 0.5, 0, 10),
            (-8.9, -73.8, 1569, 0.4, 0, 10),
            (-11, -72.4, 1566.4, 0.3, 0, 10),
            (-13, -70.6, 1564.5, 0, 0, 10),
        ],
    ),
    "R2": Drawn(
        root=[(-2.5, -42, 1690, 2.4, -51.2, 6)],
        rows=[
            (-4.5, -52.5, 1686.5, 2.6, -51.2, 6),
            (-21.2, -59, 1673.5, 8, -8.3, 10),
            (-30.8, -60.5, 1663.2, 12.5, 1.9, 11.8),
            (-38.3, -59.8, 1653, 15.8, 1.1, 13.2),
            (-43.3, -58.3, 1642.5, 18.6, -1.3, 13.7),
            (-47.1, -56.1, 1632.8, 20.4, 0, 13.6),
            (-50.2, -54.1, 1623.4, 19.9, 2.1, 13.4),
            (-52.8, -52.3, 1614.1, 18.1, 3.5, 13.1),
            (-54.9, -49.6, 1605.3, 16.3, 6.4, 12.9),
            (-56.2, -46.6, 1597.1, 14, 10.2, 12.7),
            (-56.9, -43.6, 1589.2, 11.2, 14.5, 12.5),
            (-57.2, -41.6, 1581.5, 8.4, 18, 12.3),
            (-58.4, -39.4, 1574.4, 4.7, 22, 12.2),
            (-59.5, -37.2, 1568.2, 0, 23, 12),
        ],
    ),
    "R1b": Drawn(
        rows=[
            (-60.3, -39.6, 1624, 3.7, 13.8, 14),
            (-64.3, -36.9, 1602.9, 5.3, 14.2, 17.9),
            (-64.6, -35.4, 1587.7, 5.9, 16.2, 20.5),
            (-64.4, -35.9, 1574.9, 5.8, 17.1, 22.8),
            (-62.1, -36.6, 1563.4, 5.2, 18.4, 23.5),
            (-58.2, -37.5, 1553.1, 3.9, 19.4, 22.3),
            (-54.2, -39.3, 1543.5, 1.9, 20.8, 21.1),
            (-50.1, -42.5, 1534.8, 1.1, 22.3, 20.1),
            (-44, -46.1, 1528.2, 0.2, 23, 19),
            (-36.8, -51.2, 1525.2, 0, 23.4, 18),
        ],
    ),
    "R1a": Drawn(
        root=[(-3, -42, 1690, 3.0, -27.3, 8)],
        rows=[
            (-8, -51.5, 1685, 3.6, -27.3, 8),
            (-33.6, -53.2, 1669.2, 9.2, -2.9, 12),
            (-48.1, -51.3, 1653.3, 12.7, 2.8, 14.7),
            (-56.3, -48.3, 1636.9, 14.4, 0.8, 17.1),
            (-61.4, -45.4, 1620.9, 15.2, -0.2, 19.2),
            (-64.5, -42, 1605.6, 13, 3, 19.8),
            (-65.3, -39, 1590.9, 11, 11.4, 19.5),
            (-64.3, -38.6, 1576.7, 8.7, 20.6, 19.1),
            (-60.8, -39.7, 1563.5, 5.1, 30.2, 18.9),
            (-55.8, -40.1, 1551.1, 3.2, 29.8, 18.6),
            (-48.7, -43.6, 1541.4, 0.9, 25.1, 18.3),
            (-39.8, -52.5, 1538.9, 0, 20.9, 18),
        ],
    ),
    "R1d": Drawn(
        root=[(7, -34.5, 1692, 4.4, -31.6, 10)],
        rows=[
            (-4, -36, 1693, 4.6, -31.6, 10),
            (-39.4, -32.6, 1685.6, 4.4, -7.3, 10.9),
            (-57.3, -29.2, 1667.5, 6.3, 4, 11.6),
            (-65.3, -26.4, 1645.7, 8.6, 5.7, 12.5),
            (-69.3, -24.4, 1624.3, 9.4, 1.2, 14.5),
            (-71.6, -23.3, 1604.1, 9.7, -5.7, 16.4),
            (-72.1, -22.7, 1584.9, 10.5, -13.2, 18.3),
            (-70.4, -22.4, 1566.5, 11.6, -20.7, 20),
            (-67.8, -21.8, 1549, 12.3, -23.1, 19.1),
            (-64.3, -21.5, 1532.6, 8.7, -19.1, 18.3),
            (-58.9, -21.5, 1517.8, 2.8, -8.3, 17.5),
            (-50.5, -24.1, 1504.8, 0.4, 2, 16.8),
            (-39.1, -31.1, 1496.8, 0, 10.4, 16),
        ],
    ),
    "R1c": Drawn(
        root=[(8.5, -40.8, 1690, 5.6, -9, 10)],
        rows=[
            (-1.4, -42.5, 1696.8, 6.9, -9, 10),
            (-31.7, -47.2, 1688.6, 8.7, 5, 14.4),
            (-49.2, -43.4, 1672.2, 8.8, 6.6, 17.4),
            (-59.4, -40.8, 1653.3, 7.7, -3.7, 20),
            (-64, -40.4, 1633.6, 7.9, -8.4, 20),
            (-68.8, -38.6, 1615.3, 9.8, -16.3, 20),
            (-71.7, -36.1, 1597.8, 11.7, -16.4, 20),
            (-72.3, -33.3, 1580.8, 12.6, -12.3, 20),
            (-71.1, -30.4, 1564.5, 12.2, -7.2, 19.7),
            (-67.7, -30.8, 1548.8, 10.7, 4.5, 18.9),
            (-64.1, -31.4, 1533.9, 8.9, 16.8, 18.1),
            (-57.1, -32.4, 1521.5, 6.6, 5.8, 17.4),
            (-47.7, -37.3, 1512.4, 2.3, -9.7, 16.7),
            (-36.2, -44.5, 1508.5, 0, -23.9, 16),
        ],
    ),
    "RT": Drawn(
        th=0.6,
        rows=[
            (-27.6, -70.2, 1643, 0.2, 0, 8),
            (-32, -68.9, 1630.2, 0.3, 6.8, 8),
            (-35.7, -65.5, 1617.4, 0.7, 10.6, 8),
            (-41.5, -61.2, 1605.5, 1, 9.6, 8),
            (-45.3, -54.9, 1593.4, 1.4, 3.5, 8),
            (-46.5, -47.5, 1581.2, 0.8, -6.1, 8),
            (-50.7, -43.5, 1569.7, 0.7, -15.6, 8),
            (-61.4, -42.1, 1561.9, 0, -25.1, 8),
        ],
    ),
    "L2": Drawn(
        root=[(2.5, -42, 1690, 3.0, 30, 6)],
        rows=[
            (4.5, -53.5, 1686.5, 3.8, 26, 6),
            (21.6, -60.7, 1671.8, 7.8, 1, 8.8),
            (31.7, -62.5, 1660.3, 15.8, -9.9, 10.8),
            (39, -61.6, 1649, 21.2, -9.6, 12.5),
            (44, -59, 1637.5, 22.9, -4.5, 14),
            (48.7, -56, 1625.9, 21.1, -5.3, 13.6),
            (53, -52.5, 1614.9, 19, -5.5, 13.3),
            (56.3, -48.5, 1604.7, 16, -8.9, 12.9),
            (58.4, -44.6, 1594.9, 12.4, -13.1, 12.6),
            (58.5, -42.3, 1585.7, 7.1, -19.6, 12.3),
            (57.5, -42.1, 1577.7, 0, -25.1, 12),
        ],
    ),
    "L1d": Drawn(
        root=[(-10, -33, 1692, 4.4, 29.1, 8)],
        rows=[
            (-2, -34, 1691, 4.8, 29.1, 8),
            (27.8, -35, 1692.4, 4.4, 12.6, 9.8),
            (45.1, -32.3, 1681.1, 5.5, 5.5, 10.9),
            (55.1, -28.5, 1665.2, 6.5, 4.3, 12),
            (62, -25.8, 1649.1, 7.3, 5.6, 12.5),
            (66.9, -24.3, 1633.4, 8, 8, 12.9),
            (70.2, -23.8, 1618.1, 8.8, 9.8, 13.4),
            (72.2, -23.2, 1603.2, 10.3, 10.1, 13.8),
            (72.8, -22.4, 1588.9, 12.2, 10.4, 14.2),
            (71.3, -22, 1575, 12.8, 14.1, 14.6),
            (68.2, -23.1, 1561.9, 11.1, 19, 14.9),
            (64, -25, 1549.8, 7.9, 23.6, 15.3),
            (59.4, -26.8, 1538.5, 3.9, 27.5, 15.7),
            (54.5, -28.5, 1527.5, 0, 31.5, 16),
        ],
    ),
    "L1b": Drawn(
        rows=[
            (61.3, -39.8, 1624, 3.5, -16, 14),
            (65, -38.6, 1604, 4.5, -13.7, 17.9),
            (66.2, -38.1, 1590, 4.8, -15.8, 20.5),
            (65.8, -38.5, 1578, 4.5, -19, 22.8),
            (63.5, -39.7, 1567.4, 3.3, -22.5, 23.5),
            (58.9, -41.8, 1558.6, 1.5, -25.5, 22.3),
            (53.1, -44.9, 1551.3, 0.9, -27.2, 21.1),
            (48.4, -49.1, 1544.3, 1.1, -28.1, 20.1),
            (42.7, -53.2, 1538.8, 0.2, -26.6, 19),
            (34.6, -55.7, 1537, 0, -23.6, 18),
        ],
    ),
    "L1c": Drawn(
        root=[(-8.5, -36.5, 1692, 4.4, 16, 10)],
        rows=[
            (0.9, -38.5, 1696.6, 5.7, 16, 10),
            (33.3, -40.6, 1692.7, 8.3, 2.9, 15.6),
            (51.1, -37.4, 1676.7, 10.8, 1.6, 19.4),
            (60.5, -32.6, 1656.8, 12.3, 4.1, 22.2),
            (66.2, -29, 1637, 13.4, 7.1, 23.3),
            (70.3, -27.4, 1618.1, 13.8, 8.3, 24.2),
            (72.9, -28.3, 1600, 13.4, 6.6, 25.1),
            (72.7, -32.1, 1583.2, 11.8, -0.3, 26),
            (69, -38.4, 1568.4, 8.6, -13.5, 24.3),
            (62.9, -43.6, 1554.3, 5.6, -25.7, 22.7),
            (56, -45.7, 1540.2, 5.2, -26.8, 21.1),
            (46.5, -48.3, 1529.1, 1, -17.2, 19.5),
            (34.6, -54.6, 1526.4, 0, -4.3, 18),
        ],
    ),
    "L1a": Drawn(
        root=[(-8.5, -41, 1690, 4.8, 12.4, 10)],
        rows=[
            (1.4, -43, 1695.9, 6.2, 12.4, 10),
            (28.4, -48.5, 1690.4, 7.8, 1.6, 13.7),
            (42.2, -51.5, 1675.5, 10.9, 0.3, 16.3),
            (51.6, -51, 1659.5, 12.5, 3, 18.2),
            (57.2, -48.6, 1643.4, 11.8, -0.6, 19.3),
            (60.9, -47.2, 1627.8, 10.9, -2.4, 20.2),
            (63.3, -46.2, 1612.6, 10, -6.2, 21.1),
            (64, -44.7, 1598, 8.9, -12.9, 22),
            (63, -43.8, 1584.1, 7.3, -19.4, 21.1),
            (59.7, -44.2, 1571, 4.7, -23.6, 20.3),
            (55.4, -46.4, 1558.7, 2.2, -30.1, 19.5),
            (49.8, -49.4, 1547.7, 1.2, -39.4, 18.8),
            (38.9, -52.1, 1543.5, 0, -48.5, 18),
        ],
    ),
    "L1e": Drawn(
        th=0.8,
        rows=[
            (66, -24, 1640, 1, 0, 10),
            (78.8, -32.2, 1613.3, 1.3, 0.4, 10),
            (78.2, -36.4, 1589.1, 1.4, 0.6, 10),
            (73.1, -38.7, 1567.5, 1.3, 0.6, 10),
            (69.8, -39.9, 1547.4, 0.9, 0.6, 10),
            (62.8, -36.8, 1523.7, 0, 0.4, 10),
        ],
    ),
    "TL1": Drawn(
        th=1.2,
        rows=[
            (73.4, -10.6, 1607, 8.7, 1.6, 9),
            (73.5, -10.9, 1596.8, 9.1, -0.5, 9),
            (72.5, -11.3, 1588.1, 9.3, -0.4, 9),
            (70.3, -11.7, 1580, 9.3, 1.5, 9),
            (67.8, -12.3, 1572.4, 9.1, 2.7, 9),
            (65.5, -13.4, 1565, 8.5, 4.3, 9),
            (63, -15.2, 1558, 7.1, 7.3, 9),
            (60.3, -17.6, 1551.7, 5.1, 9.5, 9),
            (57.7, -20.8, 1546, 2.7, 11.1, 9),
            (55, -24.8, 1541, 0, 12.7, 9),
        ],
    ),
    "TL2": Drawn(
        th=1.2,
        rows=[
            (75.1, 0.2, 1607, 8.3, 1.5, 9),
            (75.5, 0.3, 1596.3, 8.3, 1.6, 9),
            (74.4, 0.1, 1587, 8.3, 1.6, 9),
            (71.8, -0.2, 1578.7, 8.5, 1.5, 9),
            (69.1, -0.9, 1570.6, 8.6, 1.4, 9),
            (66.7, -2, 1562.8, 8.6, 3.2, 9),
            (63.9, -3.6, 1555.3, 7.8, 6.6, 9),
            (61, -5.7, 1548.5, 5.9, 9.3, 9),
            (58.5, -7.7, 1541.9, 3, 12.1, 9),
            (55.9, -9.8, 1535.5, 0, 13.9, 9),
        ],
    ),
    "TL3": Drawn(
        th=1.2,
        rows=[
            (75.1, 8.8, 1603.5, 6.3, 5.7, 9),
            (75.4, 9.1, 1594.2, 6.4, 3.9, 9),
            (74.3, 9, 1586.1, 6.4, 1.4, 9),
            (72, 8.7, 1578.8, 6.3, -1.5, 9),
            (69.8, 8.4, 1571.7, 6.1, -3, 9),
            (67.8, 8.3, 1564.8, 5.5, -2.8, 9),
            (65.4, 8.4, 1558.2, 4.4, -1.8, 9),
            (63, 8.2, 1552, 2.3, 1.2, 9),
            (60.7, 7.2, 1546, 0, 3.1, 9),
        ],
    ),
    "TR1": Drawn(
        th=1.2,
        rows=[
            (-71.7, -9.8, 1590, 6.4, -1.9, 9),
            (-69.8, -9.9, 1579.5, 6.4, -1.4, 9),
            (-67.9, -9.8, 1570.4, 6.4, -1.8, 9),
            (-65.7, -9.4, 1561.9, 6.3, -3, 9),
            (-63.1, -8.4, 1553.9, 5.6, -3.3, 9),
            (-60.5, -6.8, 1546.5, 3.8, -4.7, 9),
            (-57.8, -5.8, 1539.2, 1.9, -8, 9),
            (-54.8, -5.8, 1532, 0, -9.6, 9),
        ],
    ),
    "TR2": Drawn(
        th=1.2,
        rows=[
            (-72.8, 1, 1590, 8.1, 0.1, 9),
            (-71.1, 0.9, 1579.8, 8.1, 0.1, 9),
            (-69.3, 0.9, 1571.1, 8.1, -0.2, 9),
            (-67.1, 1, 1563, 7.9, -1.2, 9),
            (-64.3, 1, 1555.3, 7.4, -3.6, 9),
            (-61.4, 0.7, 1548, 6.4, -5.8, 9),
            (-58.7, 0.1, 1541, 4.8, -7.3, 9),
            (-55.9, -0.4, 1534.3, 2.5, -10.7, 9),
            (-52.6, -1.2, 1528, 0, -13.3, 9),
        ],
    ),
    "TR3": Drawn(
        th=1.2,
        rows=[
            (-73.1, 8.9, 1590, 5.9, 4, 9),
            (-71.5, 8.8, 1580.9, 6, 3.5, 9),
            (-69.9, 8.8, 1573.1, 6, 3.1, 9),
            (-68, 8.9, 1565.8, 5.7, 2.4, 9),
            (-65.7, 9, 1558.9, 4.8, 1.3, 9),
            (-63.2, 9, 1552.3, 3.4, 1, 9),
            (-60.7, 8.6, 1546.1, 1.6, -0.8, 9),
            (-58.2, 7.4, 1540, 0, -2.2, 9),
        ],
    ),
}

def front(b: Build) -> None:
    def path(n: str) -> F64:
        return np.asarray(FRONT[n].rows, float)[:, :3] / 1000

    for nm, middle in (("hair_fC", "B2"), ("hair_fR", "R2"), ("hair_fL", "L2")):
        b.chain(nm, path(middle), 4, FRI, "hair_fringe")
    held = (1.625, 1.665)
    for nm, big in (("hair_cL", "L1c"), ("hair_cR", "R1c")):
        qs = path(big)
        b.chain(nm, qs, 5, FRA, "hair_fringe", 0.30)
        b.paths[nm] = Strand(line=dense(qs), length=plen(qs), facing=hull_n, rigid=held)
    for nm in ("FR", "FL"):
        # hair behind the seams of the two forehead windows, so that nobody looks through at the scalp
        blade(b, nm, "hair_fC", tone=0.30, under=0.0, line=0.0)
    dark = [(0, 1.0), (0.06, 0.7), (0.16, 0.15), (0.26, 0)]
    blade(
        b=b,
        name="A1",
        chain="hair_fC",
        tone=dark,
        edges=[Border(1, 1.604, 1.628, 1.6225)],
        meet=(1, 1.6225, 0.0014),
    )
    blade(
        b=b,
        name="A2",
        chain="hair_fC",
        tone=dark,
        edges=[Border(-1, 1.600, 1.632, 1.6275)],
        meet=(-1, 1.6275, 0.0011),
        fine=0.0016,
        line=0.75,
    )
    for nm in ("B1", "C2", "C1", "B2"):
        blade(b, nm, "hair_fC", tone=dark)
    blade(
        b=b,
        name="R2",
        chain="hair_fR",
        tone=dark,
        under=-0.5,
        edges=[Border(-1, 1.630, 1.632, 1.6225)],
        meet=(-1, 1.6225, 0.0007),
    )
    blade(
        b=b,
        name="L2",
        chain="hair_fL",
        tone=dark,
        under=-0.5,
        edges=[Border(1, 1.580, 1.634, 1.6275)],
        meet=(1, 1.6275, 0.0009),
    )
    for nm in ("R1b", "R1a", "R1d", "R1c", "L1d", "L1b", "L1c", "L1a"):
        blade(b, nm, "hair_c" + nm[0], tone=[(0, 0.6), (0.12, 0.1), (0.2, 0)], under=-0.5, rigid=held)
    # the temples: from under the braid / the swept sheets to the front of the ear, one mass that ends in points; calm
    # above, drawn lines only where the points part
    for nm, edges in (
        ("TL3", [Border(1, 1.551, 1.6, 1.5555), Border(-1, 1.551, 1.6, 1.5735, 0.0)]),
        ("TL2", [Border(1, 1.5405, 1.6, 1.552), Border(-1, 1.5405, 1.6, 1.5555)]),
        ("TL1", [Border(-1, 1.5515, 1.6, 1.5525)]),
        ("TR3", [Border(-1, 1.545, 1.6, 1.548), Border(1, 1.545, 1.6, 1.559, 0.0)]),
        ("TR2", [Border(-1, 1.533, 1.6, 1.538), Border(1, 1.533, 1.6, 1.548)]),
        ("TR1", [Border(-1, 1.537, 1.6, 1.5435)]),
    ):
        tone = [(0, 0.7), (0.25, 0.2), (0.45, 0)]
        blade(b, nm, "hair_c" + nm[1], edges=edges, tone=tone, rigid=(1.520, 1.600), line=0.0)
    side(b)

# outer surface of the hair that is swept over her right ear: x (to her right) over y (rows) and z (columns), solved
# from `prof` and `cover` and moved out over our ear, whose rim reaches x .083 at y .043
EY: Final[F64] = np.array([-0.045, -0.030, -0.010, 0.010, 0.030, 0.045, 0.060, 0.080])
EZ: Final[F64] = np.array([1.470, 1.500, 1.525, 1.550, 1.575, 1.600, 1.630])
EX: Final[F64] = np.array(
    [
        (0.055, 0.055, 0.057, 0.060, 0.063, 0.064, 0.063),
        (0.060, 0.060, 0.063, 0.066, 0.068, 0.069, 0.0675),
        (0.066, 0.067, 0.069, 0.071, 0.0725, 0.0735, 0.0725),
        (0.080, 0.080, 0.0805, 0.0812, 0.0808, 0.0793, 0.0785),
        (0.0920, 0.0918, 0.0918, 0.0913, 0.0898, 0.0868, 0.0850),
        (0.0978, 0.0972, 0.0965, 0.0950, 0.0930, 0.0900, 0.0872),
        (0.1010, 0.1000, 0.0988, 0.0972, 0.0948, 0.0905, 0.0862),
        (0.1010, 0.0998, 0.0985, 0.0958, 0.0922, 0.0875, 0.0808),
    ]
)

@cache
def _swept_form() -> F64:
    y = np.arange(-0.080, 0.1201, 0.002)
    z = np.arange(1.440, 1.7401, 0.002)
    xs = np.stack([PchipInterpolator(EZ, r)(np.clip(z, EZ[0], EZ[-1])) for r in EX])
    xs = np.stack([PchipInterpolator(EY, xs[:, j])(np.clip(y, EY[0], EY[-1])) for j in range(len(z))], 1)
    ys, zs = np.meshgrid(y, z, indexing="ij")
    a, b = np.zeros(ys.shape), np.full(ys.shape, 0.14)
    for _ in range(30):
        m = (a + b) / 2
        i = _gd(np.stack([-m, ys, zs], -1)) < 1
        a, b = np.where(i, m, a), np.where(i, b, m)
    k = ss(1.585, 1.672, zs)
    return (xs - puff_d(np.stack([-xs, ys, zs], -1))[..., 0]) * (1 - k) + (a + 0.0024) * k

@final
class Station(NamedTuple):
    """one row of a swept lock: outwards to her right, back, up in metres and half width in millimetres; turn: where
    its face looks below the head form, degrees: 0 straight to her right, + to the back, - to the front, nan: like
    the hair around it"""

    x: float
    y: float
    z: float
    w: float
    turn: float = math.nan

def ear_pt(y: float, z: float, off: float = 0.0, w: float = 0.0) -> Station:
    """a row on that surface, `off` mm above it"""

    def f(y_: float, z_: float) -> float:
        at = [[(y_ + 0.080) / 0.002], [(z_ - 1.440) / 0.002]]
        return float(map_coordinates(_swept_form(), at, order=1, mode="nearest")[0])

    e = 0.003
    n = unit(np.array([1.0, -(f(y + e, z) - f(y - e, z)) / 2 / e, -(f(y, z + e) - f(y, z - e)) / 2 / e]))
    p = np.array([f(y, z), y, z]) + n * off * 0.001
    return Station(p[0], p[1], p[2], w)

def moved(x: float, y: float, z: float, w: float, turn: float) -> Station:
    """a row that is written down as it was measured, moved outwards like the hair around it"""
    ps = np.array([-x, y, z])
    ps = ps + puff_d(ps)
    return Station(-ps[0], ps[1], ps[2], w, turn)

def crown_pt(x: float, y: float, off: float = 0.0, w: float = 0.0) -> Station:
    p = top_pt(-x, y, off * 0.001)
    return Station(-p[0], p[1], p[2], w)

def right_n(ps: F64) -> F64:
    """outward direction there: on the crown that of the dome, beside the ear away from her cheek"""
    k = ss(1.600, 1.640, ps[:, 2])[:, None]
    return unit(
        dome_n(ps) * k
        + unit(np.stack([-np.ones(len(ps)), -0.42 * ss(0.045, 0.012, ps[:, 1]), np.full(len(ps), 0.05)], 1)) * (1 - k)
    )

def band(
    b: Build,
    bag: str,
    qs: list[Station],
    h: Profile,
    style: Style,
    sec: str = "leaf",
    n: int = 44,
    side: int = -1,
    z0: float = 1.605,
    edge: Edge | None = None,
    quiet: Span | None = None,
) -> None:
    """a lock from a table of rows, root .. tip; h: thickness in millimetres, a number or [(share of the length, mm)];
    quiet=(z0,z1): the front border has no drawn line above z1 (it still belongs to the mass there), the whole line
    from z0 down"""
    rows = np.asarray(qs, float)
    ps = rows[:, :3] * [side, 1, 1]
    ds = dense(ps)
    d = way(ds)
    t = np.maximum.accumulate([d[int(((ds - p) ** 2).sum(1).argmin())] / d[-1] for p in ps])
    t[-1] = 1.0
    tt = np.linspace(0, 1, 25)
    w = np.interp(tt, t, rows[:, 3]) * 0.001
    hs = (np.full(25, float(h)) if isinstance(h, (int, float)) else along(tt, h)) * 0.001
    c = 0.62 if bag.replace("_f", "") in LONG else 0.85
    i = np.where(np.isfinite(rows[:, 4]))[0]
    if len(i):
        turned: F64 = t[i]
        turns: F64 = rows[i, 4]
        t0 = float(turned[0])

        def look(rs: F64) -> F64:
            q: F64 = d[((rs[:, None] - ds[None, ::4]) ** 2).sum(-1).argmin(1) * 4] / d[-1]
            a = np.radians(np.interp(q, turned, turns))
            return unit(
                right_n(rs) * (1 - ss(t0 - 0.08, t0, q))[:, None]
                + np.stack([side * np.cos(a), np.sin(a), 0 * a], 1) * ss(t0 - 0.08, t0, q)[:, None]
            )

        style = replace(style, facing=look, hold=2.8)
    r = b.lock(
        bag=bag,
        p=ps,
        w=list(zip(tt, w)),
        h=list(zip(tt, np.minimum(hs / (c * np.maximum(w, 0.0006)), 1.0))),
        sec=sec,
        n=n,
        style=replace(style, facing=style.facing or right_n, k=3.0),
    )
    wrap(b, r, z0, z0 + 0.035, edge=edge)
    ink = b.bags[bag].ink[-1]
    if bag == "fringe":
        b.firm.add((bag, r.index))
        n, m = r.rows()
        ink[:-1] *= np.repeat(ss(0.012, 0.028, r.share[:n] * r.length) if r.line[0, 2] > 1.67 else np.ones(n), m)
        b.named[f"W{len([k for k in b.named if k[0] == 'W'])}"] = r
    if quiet:
        x = SEC[sec].x
        f = 1 - (np.clip(x, -1, 1) < -0.2)[None] * ss(*quiet, r.line[:-1, 2])[:, None]
        ink[:-1] = (ink[:-1].reshape(-1, len(x)) * f).ravel()

# the strand that stands away behind her right ear as an open loop. It is thin in every view (3 mm from the front, 6
# mm in profile), so its face looks to the side and a little to the back; its end turns forward again and slips under
# the long strand
LOOP: Final[list[tuple[float, float, float, float, float]]] = [
    (0.0905, 0.0272, 1.6185, 3.6, 4),
    (0.0941, 0.0345, 1.6040, 3.2, 12),
    (0.0975, 0.0415, 1.5905, 3.0, 19),
    (0.1015, 0.0485, 1.5780, 2.9, 22),
    (0.1045, 0.0548, 1.5655, 3.0, 24),
    (0.1058, 0.0578, 1.5535, 3.1, 24),
    (0.1044, 0.0566, 1.5430, 3.0, 20),
    (0.1008, 0.0520, 1.5345, 2.3, 12),
    (0.0965, 0.0462, 1.5290, 0.0, 5),
]

def loop_start() -> Station:
    """where it leaves the mass"""
    return ear_pt(0.0180, 1.6360, 2.2, 4.4)

def swept(b: Build) -> None:
    """her right side behind the framing panel, one mass from the parting over the top of the ear that divides into a
    long thin strand and a broad leaf with one point,
    a small leaf between them and one beside the ear, a sheet that ends in a point on top, and one thin open loop
    behind a narrow dark wedge. They pass high over the ear, so that lobe and earring stay free.
    Names in the order they are made: W0 loop, W1 W2 W3 the depth, W4 light strip in the wedge, W5 leaf beside the
    back of the ear, W6 broad leaf, W7 the small one between, W8 long strand, W9 sheet on top, W10 wisp, W11 slim
    strand, W12 dark opening, W13 single hair"""
    c, e = crown_pt, ear_pt
    behind = Style(chains="hair_bR6", rigid=(1.490, 1.580))
    drawn = replace(behind, tw_root=0.05, tw_tip=0.05)
    dark = replace(behind, tone=0.86, line=0.0, under=0.1, span=(0.2, 0.4))

    # rear border over the next sheet
    def tilt(t: F64, x: F64) -> F64:
        return 0.0008 * (1 + x) * ss(0.04, 0.12, t) * (1 - ss(0.45, 0.70, t)) * np.interp(t, [0.16, 0.36], [0.35, 1.0])

    def outwards(ps: F64) -> F64:
        return np.broadcast_to(unit(np.array([-1.0, -0.16, 0.05])), ps.shape)

    band(
        b=b,
        bag="fringe",
        qs=[
            c(-0.008, -0.015, -10, 4.0),
            c(0.014, -0.013, -0.2, 7.0),
            c(0.043, -0.005, 1.0, 7.0),
            e(0.0090, 1.6560, 1.3, 5.6),
            loop_start(),
            *(moved(*q) for q in LOOP),
        ],
        h=[(0, 0.9), (0.35, 1.1), (0.55, 1.2), (0.85, 1.2), (1, 0.8)],
        n=60,
        edge=lambda t, x: 0.0010 * ss(-0.4, 1, x) * ss(0.04, 0.14, t) * (1 - ss(0.40, 0.54, t)),
        style=Style(
            chains="hair_x1",
            rigid=(1.580, 1.630),
            tone=[(0, 0), (0.70, 0), (0.88, 0.30), (1, 0.50)],
            under=0.55,
            span=(0.0, 0.5),
            tw_root=0.05,
            tw_tip=0.05,
        ),
    )
    # what lies in the depth: a layer over the top of the ear and one on the skin in front of it, the narrow wedge
    # between loop and mass, a light strip in it
    band(
        b=b,
        bag="fringe",
        qs=[
            e(0.0070, 1.6340, -5.0, 2.0),
            e(0.0165, 1.6140, -5.0, 7.0),
            e(0.0250, 1.5970, -5.0, 8.2),
            e(0.0330, 1.5810, -5.0, 8.0),
            e(0.0395, 1.5660, -4.8, 5.0),
            e(0.0440, 1.5550, -4.8, 0.0),
        ],
        h=1.0,
        n=18,
        style=dark,
    )
    # and the skin in front of the ear, which one would see from behind
    band(
        b=b,
        bag="fringe",
        qs=[
            e(-0.0020, 1.6160, -5.6, 3.0),
            e(0.0050, 1.6030, -6.2, 8.5),
            e(0.0105, 1.5900, -6.4, 10.5),
            e(0.0160, 1.5760, -6.2, 8.5),
            e(0.0215, 1.5650, -6.0, 0.0),
        ],
        h=1.0,
        n=14,
        style=replace(dark, facing=outwards),
    )
    band(
        b=b,
        bag="fringe",
        qs=[
            e(0.0150, 1.6350, -1.4, 0.1),
            e(0.0200, 1.6225, -1.0, 1.5),
            e(0.0245, 1.6105, -0.8, 2.5),
            e(0.0282, 1.5985, -0.5, 3.3),
            e(0.0315, 1.5865, -0.5, 3.1),
            e(0.0345, 1.5745, -0.5, 2.4),
            e(0.0372, 1.5630, -0.6, 1.3),
            e(0.0392, 1.5540, -0.7, 0.0),
        ],
        h=1.0,
        n=26,
        style=replace(dark, tone=1.0),
    )
    band(
        b=b,
        bag="fringe",
        qs=[
            e(0.0290, 1.6080, 0.0, 0.1),
            e(0.0318, 1.5990, 0.4, 1.1),
            e(0.0344, 1.5890, 0.6, 1.5),
            e(0.0367, 1.5780, 0.6, 1.3),
            e(0.0387, 1.5670, 0.3, 0.7),
            e(0.0402, 1.5580, -0.2, 0.0),
        ],
        h=1.1,
        sec="thin",
        n=24,
        style=replace(behind, span=(0.2, 0.4), line=0.7),
    )
    # beside the back of the ear a small leaf, then the broad one, a small one between it and the long strand, the
    # long strand
    band(
        b=b,
        bag="fringe",
        qs=[
            moved(0.0880, 0.0330, 1.5680, 1.0, -15),
            moved(0.0893, 0.0388, 1.5575, 3.2, -35),
            moved(0.0902, 0.0432, 1.5470, 3.0, -48),
            moved(0.0903, 0.0460, 1.5370, 1.7, -55),
            moved(0.0896, 0.0474, 1.5285, 0.0, -58),
        ],
        h=[(0, 1.0), (0.5, 1.6), (1, 0.8)],
        n=26,
        style=replace(drawn, span=(0.25, 0.6)),
    )
    band(
        b=b,
        bag="fringe",
        qs=[
            c(-0.0005, -0.032, -9, 5.0),
            c(0.012, -0.031, -1, 11.0),
            c(0.042, -0.026, 0.4, 14.0),
            e(-0.0110, 1.6560, 0.2, 14.0),
            e(-0.0075, 1.6370, 0.4, 14.0),
            e(-0.0030, 1.6190, 0.4, 13.5),
            e(0.0030, 1.6020, 0.4, 12.5),
            e(0.0105, 1.5868, 0.5, 10.8),
            moved(0.0862, 0.0187, 1.5748, 9.2, -24),
            moved(0.0895, 0.0268, 1.5642, 7.9, -27),
            moved(0.0926, 0.0342, 1.5535, 6.7, -31),
            moved(0.0952, 0.0402, 1.5420, 5.5, -37),
            moved(0.0970, 0.0447, 1.5300, 4.0, -43),
            moved(0.0978, 0.0476, 1.5185, 2.2, -47),
            moved(0.0974, 0.0490, 1.5080, 0.0, -48),
        ],
        h=[(0, 0.8), (0.40, 1.0), (0.62, 2.0), (0.85, 1.8), (1, 0.9)],
        n=64,
        edge=tilt,
        style=replace(drawn, span=(0.0, 0.55)),
    )
    band(
        b=b,
        bag="fringe",
        qs=[
            moved(0.0915, 0.0290, 1.5760, 1.0, -15),
            moved(0.0948, 0.0353, 1.5630, 3.4, -22),
            moved(0.0982, 0.0413, 1.5500, 3.8, -32),
            moved(0.1012, 0.0463, 1.5375, 3.4, -40),
            moved(0.1036, 0.0502, 1.5255, 2.4, -44),
            moved(0.1050, 0.0525, 1.5145, 1.2, -45),
            moved(0.1053, 0.0532, 1.5050, 0.0, -45),
        ],
        h=[(0, 1.0), (0.5, 1.7), (1, 0.8)],
        n=34,
        style=replace(drawn, span=(0.2, 0.62)),
    )
    band(
        b=b,
        bag="fringe",
        qs=[
            c(-0.0005, -0.023, -9, 5.0),
            c(0.013, -0.022, -0.7, 9.0),
            c(0.044, -0.015, 0.6, 11.5),
            e(-0.0005, 1.6560, 0.9, 11.0),
            e(0.0065, 1.6380, 1.6, 9.8),
            e(0.0118, 1.6200, 2.4, 8.8),
            moved(0.0866, 0.0165, 1.6040, 7.9, -10),
            moved(0.0893, 0.0222, 1.5890, 7.0, -12),
            moved(0.0926, 0.0283, 1.5740, 5.9, -16),
            moved(0.0966, 0.0345, 1.5600, 4.8, -22),
            moved(0.1005, 0.0405, 1.5460, 3.9, -29),
            moved(0.1042, 0.0463, 1.5320, 3.3, -36),
            moved(0.1075, 0.0513, 1.5190, 2.8, -40),
            moved(0.1100, 0.0548, 1.5065, 2.4, -40),
            moved(0.1115, 0.0565, 1.4945, 1.9, -38),
            moved(0.1120, 0.0556, 1.4835, 1.1, -33),
            moved(0.1112, 0.0530, 1.4745, 0.0, -28),
        ],
        h=[(0, 0.8), (0.35, 1.0), (0.52, 2.2), (0.80, 1.9), (1, 0.9)],
        n=76,
        edge=tilt,
        quiet=(1.548, 1.566),
        style=replace(drawn, span=(0.0, 0.66)),
    )
    # the sheet on top of them ends in a point above the ear
    band(
        b=b,
        bag="fringe",
        qs=[
            c(0.0000, -0.040, -9, 4.0),
            c(0.012, -0.038, -0.4, 9.0),
            c(0.041, -0.033, 1.0, 11.5),
            e(-0.0180, 1.6560, 1.5, 11.5),
            e(-0.0105, 1.6370, 2.4, 10.4),
            e(-0.0045, 1.6200, 3.0, 8.4),
            e(0.0012, 1.6050, 3.4, 6.0),
            e(0.0060, 1.5930, 3.6, 3.9),
            e(0.0098, 1.5830, 3.6, 1.9),
            e(0.0126, 1.5750, 3.4, 0.0),
        ],
        h=[(0, 0.8), (0.45, 0.9), (0.75, 1.7), (1, 1.0)],
        edge=tilt,
        quiet=(1.590, 1.612),
        style=replace(drawn, span=(0.0, 0.35), line=0.6),
    )
    # a wisp between the ear and the slim strand in front of it, then that strand
    band(
        b=b,
        bag="fringe",
        qs=[
            e(-0.0060, 1.6000, -2.6, 1.0),
            e(-0.0015, 1.5860, -2.0, 3.6),
            e(0.0022, 1.5735, -1.4, 4.2),
            e(0.0042, 1.5615, -0.7, 3.2),
            e(0.0040, 1.5510, -0.3, 1.7),
            e(0.0016, 1.5405, -0.2, 0.0),
        ],
        h=[(0, 1.0), (0.5, 1.5), (1, 0.7)],
        n=26,
        style=Style(chains="hair_cR", rigid=(1.540, 1.620), span=(0.12, 0.5)),
    )
    band(
        b=b,
        bag="fringe",
        qs=[
            c(0.0005, -0.042, -9, 4.0),
            c(0.014, -0.041, -1, 10.0),
            c(0.040, -0.038, 0.3, 12.5),
            e(-0.0270, 1.6530, 0.2, 13.0),
            e(-0.0185, 1.6300, 0.5, 12.0),
            e(-0.0115, 1.6080, 0.9, 10.8),
            e(-0.0070, 1.5860, 1.1, 9.4),
            e(-0.0050, 1.5660, 1.0, 7.0),
            e(-0.0050, 1.5480, 0.8, 3.9),
            e(-0.0055, 1.5320, 0.6, 1.6),
            e(-0.0095, 1.5170, 0.4, 0.0),
        ],
        h=[(0, 0.8), (0.45, 0.9), (0.75, 1.9), (1, 1.1)],
        edge=tilt,
        style=Style(chains="hair_cR", rigid=(1.560, 1.640), span=(0.0, 0.5)),
    )
    # the narrow dark opening between that strand and the framing panel, and the single hair along it (both frames
    # show them)
    front_ = Style(chains="hair_cR", rigid=(1.560, 1.640), span=(0.1, 0.4))
    band(
        b=b,
        bag="fringe",
        qs=[
            e(-0.0325, 1.6320, 1.6, 0.1),
            e(-0.0290, 1.6212, 2.0, 0.9),
            e(-0.0250, 1.6120, 2.2, 1.5),
            e(-0.0222, 1.6035, 2.2, 1.6),
            e(-0.0200, 1.5945, 2.0, 1.2),
            e(-0.0182, 1.5860, 1.8, 0.6),
            e(-0.0172, 1.5790, 1.6, 0.0),
        ],
        h=0.8,
        n=20,
        style=replace(front_, tone=0.95, under=0.0, line=0.0),
    )
    band(
        b=b,
        bag="fringe",
        qs=[
            e(-0.0345, 1.6350, 1.8, 0.2),
            e(-0.0276, 1.6190, 2.8, 0.5),
            e(-0.0229, 1.6060, 3.0, 0.6),
            e(-0.0191, 1.5930, 2.8, 0.6),
            e(-0.0167, 1.5800, 2.6, 0.6),
            e(-0.0153, 1.5680, 2.2, 0.5),
            e(-0.0140, 1.5560, 1.8, 0.0),
        ],
        h=0.9,
        sec="thin",
        n=22,
        style=replace(front_, line=0.6),
    )

def side(b: Build) -> None:
    """long locks in front of the shoulders, tight hair towards the flower, strays"""
    for s, sd in ((1, "L"), (-1, "R")):
        shoulder(b, s, sd)
    tight(b)
    # the open loop behind her right ear, see swept()
    path = np.array([loop_start()[:3], *(q[:3] for q in LOOP)]) * [-1, 1, 1]
    b.chain("hair_x1", dense(path, 7), 7, replace(FRA, stiff=0.12, radius=0.006), "hair_stray")

# locks in front of the shoulders, read off the design sheet: from behind the ear past the collar, then in a wide bow
# outwards over cape and sleeve and back to the waist. Broad at the chest, the ends part into several points.
# Three strands: a main one, a second one on its outer side that parts from it below the chest, and a thin one that
# leaves the outer border at the neck, swings clear and slips under the main one again (4th number: half width in
# millimetres); smaller ones peel off below
FALLS: Final[dict[str, list[Point]]] = {
    "R1": [
        (0.0655, 0.049, 1.574),
        (0.0640, 0.040, 1.550),
        (0.0590, 0.019, 1.522),
        (0.0572, 0.003, 1.496),
        (0.0592, -0.012, 1.470),
        (0.0640, -0.0300, 1.444),
        (0.0710, -0.0420, 1.418),
        (0.0800, -0.0520, 1.393),
        (0.0905, -0.0610, 1.366),
        (0.1005, -0.0665, 1.339),
        (0.1080, -0.0700, 1.310),
        (0.1120, -0.0715, 1.280),
        (0.1118, -0.0725, 1.250),
        (0.1070, -0.0740, 1.220),
        (0.0985, -0.0760, 1.192),
        (0.0880, -0.0790, 1.166),
        (0.0785, -0.0820, 1.148),
    ],
    "R2": [
        (0.0668, 0.052, 1.572),
        (0.0650, 0.043, 1.548),
        (0.0608, 0.0225, 1.518),
        (0.0602, 0.0050, 1.490),
        (0.0635, -0.0100, 1.464),
        (0.0700, -0.0265, 1.438),
        (0.0790, -0.0385, 1.411),
        (0.0900, -0.0485, 1.383),
        (0.1015, -0.0565, 1.353),
        (0.1120, -0.0615, 1.322),
        (0.1195, -0.0640, 1.290),
        (0.1232, -0.0650, 1.257),
        (0.1222, -0.0660, 1.226),
        (0.1165, -0.0680, 1.197),
        (0.1070, -0.0705, 1.172),
        (0.0960, -0.0730, 1.153),
    ],
    "L1": [
        (0.078, 0.055, 1.58),
        (0.0735, 0.049, 1.549),
        (0.0662, 0.0315, 1.516),
        (0.0640, 0.0110, 1.486),
        (0.0655, -0.0130, 1.460),
        (0.0695, -0.0310, 1.436),
        (0.0765, -0.0430, 1.411),
        (0.0855, -0.0535, 1.386),
        (0.0955, -0.0615, 1.361),
        (0.1050, -0.0670, 1.334),
        (0.1120, -0.0700, 1.306),
        (0.1155, -0.0715, 1.277),
        (0.1150, -0.0725, 1.248),
        (0.1098, -0.0740, 1.219),
        (0.1010, -0.0760, 1.192),
        (0.0898, -0.0790, 1.169),
        (0.0800, -0.0815, 1.153),
    ],
    "L2": [
        (0.080, 0.0565, 1.582),
        (0.0758, 0.0505, 1.548),
        (0.0692, 0.0330, 1.514),
        (0.0680, 0.0130, 1.483),
        (0.0705, -0.0085, 1.458),
        (0.0765, -0.0255, 1.434),
        (0.0855, -0.0375, 1.408),
        (0.0960, -0.0485, 1.381),
        (0.1072, -0.0565, 1.352),
        (0.1178, -0.0615, 1.322),
        (0.1252, -0.0640, 1.290),
        (0.1285, -0.0650, 1.258),
        (0.1270, -0.0660, 1.228),
        (0.1205, -0.0680, 1.200),
        (0.1100, -0.0705, 1.178),
        (0.0985, -0.0730, 1.160),
    ],
}
SLIPS: Final[dict[str, list[tuple[float, float, float, float]]]] = {
    "R3": [
        (0.0580, 0.012, 1.505, 0.3),
        (0.0632, 0.001, 1.482, 1.1),
        (0.0705, -0.0120, 1.459, 1.2),
        (0.0775, -0.0235, 1.434, 1.2),
        (0.0850, -0.0375, 1.408, 1.1),
        (0.0915, -0.0505, 1.382, 0.8),
        (0.0950, -0.0590, 1.362, 0),
    ],
    "L3": [
        (0.0650, 0.016, 1.497, 0.3),
        (0.0712, 0.003, 1.476, 1.1),
        (0.0785, -0.0095, 1.454, 1.2),
        (0.0855, -0.0215, 1.430, 1.2),
        (0.0925, -0.0375, 1.405, 1.1),
        (0.0978, -0.0500, 1.380, 0.8),
        (0.1010, -0.0580, 1.360, 0),
    ],
}
W1: Final[Table] = [
    (0, 0.0040),
    (0.05, 0.0085),
    (0.11, 0.0108),
    (0.19, 0.0110),
    (0.28, 0.0112),
    (0.38, 0.0116),
    (0.50, 0.0114),
    (0.62, 0.0100),
    (0.74, 0.0076),
    (0.86, 0.0044),
    (0.95, 0.0017),
    (1, 0),
]
W2: Final[Table] = [
    (0, 0.0030),
    (0.10, 0.0066),
    (0.22, 0.0080),
    (0.36, 0.0092),
    (0.50, 0.0094),
    (0.64, 0.0082),
    (0.78, 0.0058),
    (0.90, 0.0028),
    (1, 0),
]

def shoulder(b: Build, s: int, sd: str) -> None:
    """the locks FALLS and SLIPS of one side and the smaller ones that leave them"""

    def look(ps: F64) -> F64:
        a = np.radians(np.interp(ps[:, 2], [1.40, 1.44, 1.47, 1.50, 1.54], [72, 62, 48, 34, 12]))
        return np.stack([s * np.cos(a), -np.sin(a), 0 * a], 1)

    main = f"hair_s{sd}"
    second: Profile = [(0, 0.40), (0.3, 0.12), (1, 0.05)]
    for k, hw, h, n, tone in (
        ("2", W2, [(0, 0.24), (0.3, 0.30), (1, 0.45)], 84, second),
        ("1", W1, [(0, 0.20), (0.2, 0.22), (0.5, 0.32), (1, 0.45)], 92, 0.0),
    ):
        _ = b.main(
            name=main + k,
            p=np.array(FALLS[sd + k]) * np.array([s, 1, 1]),
            hw=hw,
            swing=SIDE,
            nodes=9,
            bag="front",
            group="hair_side",
            t0z=1.57,
            rigid=(1.52, 1.565),
            n=n,
            sec="leaf",
            h=h,
            facing=look,
            tone=tone,
            under=0.45,
            tw_tip=0.07,
            melt=(0.0, 0.02),
            wob=0.02,
        )
    band(
        b=b,
        bag="front",
        qs=[Station(*q) for q in SLIPS[sd + "3"]],
        h=1.6,
        sec="thin",
        n=34,
        side=s,
        z0=9.0,
        style=Style(
            facing=look,
            chains=[(main + "1", 0.5), (main + "2", 0.5)],
            rigid=(1.52, 1.565),
            span=(0.35, 0.6),
            line=0.8,
            melt=(0.0, 0.0),
            tone=[(0, 0.4), (0.2, 0), (0.8, 0), (1, 0.4)],
            under=0.4,
        ),
    )
    # below the chest the locks come apart: two smaller locks and hair-thin strands, bowed like the big ones, every
    # tip at its own height and turned to the waist (o > 0: outwards)
    for i, (k, o0, o1, d1, a_, e_, w, cu, bg, tn) in enumerate(
        [
            ("2", 0.0030, 0.0150, 0.0030, 0.40, 0.95, 0.0050, 0.070, "front", 0.06),
            ("1", -0.0030, -0.0125, 0.0030, 0.42, 0.90, 0.0054, 0.015, "front", 0.16),
            ("1", 0.0020, 0.0040, 0.0050, 0.50, 0.96, 0.0044, -0.020, "front", 0.0),
            ("2", 0.0060, 0.0270, 0.0020, 0.33, 0.98, 0.0021, 0.120, "stray", 0.0),
            ("1", -0.0060, -0.0220, 0.0030, 0.38, 0.84, 0.0020, 0.030, "stray", 0.0),
            ("2", 0.0040, 0.0200, 0.0070, 0.46, 0.95, 0.0018, 0.050, "stray", 0.0),
        ]
    ):
        _ = b.peel(
            name=main + k,
            x0=-s * o0,
            x1=-s * o1,
            d0=0.0010,
            d1=d1,
            a=a_,
            b=e_,
            w=w,
            seed=700 + i + (50 if s < 0 else 0),
            bag=bg,
            curl=s * cu,
            tone=tn,
            under=0.3,
            wave=0.0022,
            pw=1.4,
        )

def tight(b: Build) -> None:
    """hair that is swept from the temple under the flower (her left), and the small braid"""

    def on_head(rows: list[tuple[float, float, float, float]]) -> F64:
        """x y z and metres off the hull"""
        q = np.array(rows)
        ps = on_hull(q[:, :3])
        return ps + hull_n(ps) * q[:, 3:]

    tg = on_head(
        [
            (-0.008, -0.034, 1.71, -0.010),
            (0.004, -0.030, 1.71, -0.001),
            (0.032, -0.021, 1.70, 0.001),
            (0.060, -0.004, 1.685, -0.004),
            (0.076, 0.020, 1.664, -0.0135),
            (0.084, 0.046, 1.645, -0.019),
        ]
    )
    b.paths["tight"] = Strand(line=dense(tg), length=plen(tg), facing=hull_n, width=0.0175)
    b.named["tT0"] = b.lock(
        bag="tight",
        p=tg,
        w=[(0, 0.012), (0.2, 0.0165), (0.6, 0.0186), (1, 0.0135)],
        h=[(0, 0.07), (0.35, 0.08), (0.65, 0.20), (1, 0.22)],
        sec="wide",
        n=30,
        style=Style(facing=hull_n, k=9.0, tone=0.05, under=0.5),
    )
    # closes the hollow between the tight hair and the first big panel
    b.named["tT1"] = b.lock(
        bag="tight",
        p=on_head(
            [
                (0.024, -0.012, 1.70, -0.006),
                (0.050, 0.004, 1.69, -0.0065),
                (0.070, 0.026, 1.674, -0.0115),
                (0.080, 0.050, 1.655, -0.0165),
                (0.082, 0.066, 1.640, -0.0200),
            ]
        ),
        w=[(0, 0.006), (0.2, 0.0150), (0.7, 0.0170), (1, 0.010)],
        h=[(0, 0.06), (0.35, 0.08), (0.7, 0.15), (1, 0.16)],
        sec="mid",
        n=24,
        style=Style(facing=hull_n, k=9.0, tone=[(0, 0.55), (0.4, 0.38), (1, 0.50)], under=0.5),
    )
    rows: list[tuple[list[Point], float, float]] = [
        (
            [
                (0.0400, -0.0365, 1.6772),
                (0.0505, -0.0250, 1.6732),
                (0.0622, -0.0110, 1.6675),
                (0.0765, 0.0140, 1.6550),
                (0.0800, 0.0440, 1.6430),
                (0.0790, 0.0620, 1.6350),
                (0.0745, 0.0780, 1.6280),
            ],
            0.0105,
            0.16,
        ),
        (
            [
                (0.0400, -0.0470, 1.6560),
                (0.0490, -0.0305, 1.6540),
                (0.0672, -0.0090, 1.6465),
                (0.0780, 0.0140, 1.6380),
                (0.0800, 0.0440, 1.6310),
                (0.0790, 0.0610, 1.6235),
                (0.0745, 0.0770, 1.6165),
            ],
            0.0098,
            0.26,
        ),
        (
            [
                (0.0460, -0.0450, 1.6370),
                (0.0530, -0.0275, 1.6350),
                (0.0708, -0.0060, 1.6290),
                (0.0800, 0.0140, 1.6220),
                (0.0805, 0.0440, 1.6170),
                (0.0790, 0.0600, 1.6110),
                (0.0745, 0.0760, 1.6050),
            ],
            0.0092,
            0.34,
        ),
    ]
    for l_, w, tn in rows:
        _ = b.lock(
            bag="tight",
            p=l_,
            w=[
                (0, w * 0.6),
                (0.11, w * 1.25),
                (0.27, w * 1.32),
                (0.46, w * 1.12),
                (0.62, w * 0.98),
                (0.78, w * 0.95),
                (0.92, w * 0.75),
                (1, w * 0.4),
            ],
            h=[(0, 0.08), (0.19, 0.13), (0.4, 0.25), (1, 0.30)],
            sec="mid",
            n=30,
            style=Style(facing=hull_n, k=8.0, tone=tn, under=0.5),
        )
    # the small braid: three strands from the temple, over the ear, to the bow
    d = dense(
        p=[
            (0.0570, -0.027, 1.6190),
            (0.0738, -0.006, 1.6125),
            (0.0852, 0.015, 1.6050),
            (0.0870, 0.034, 1.5985),
            (0.0855, 0.054, 1.5925),
        ],
        n=160,
    )
    _tns, sds, nn = frame(d, hull_n(d))
    th = np.linspace(0, 2 * np.pi * 2.15, 160)
    tp = np.interp(np.linspace(0, 1, 160), [0, 0.14, 0.8, 1], [0.25, 1, 1, 0.6])
    for i, tn in enumerate((0.12, 0.24, 0.18)):
        f = th + i * 2 * np.pi / 3 + 1.1
        qs = d + sds * (np.sin(f) * 0.0066 * tp)[:, None] + nn * (np.sin(2 * f) * 0.0032 * tp)[:, None]
        _ = b.lock(
            bag="braid",
            p=qs[::5],
            w=[(0, 0.0010), (0.07, 0.0036), (0.16, 0.0052), (0.5, 0.0056), (1, 0.0036)],
            h=0.72,
            sec="mid",
            n=46,
            style=Style(facing=hull_n, tone=tn, under=0.5, bend=0.02, tw_root=0.01, tw_tip=0.01, hold=1.4),
        )

# ------------------------------------------------------------------ ornament on her left
def _hex(h: str) -> F64:
    return np.array([int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)])

def _over(cs: F64, c: str, m: F64) -> F64:
    """colour c laid over the picture where m is 1"""
    return cs * (1 - m[..., None]) + _hex(c) * m[..., None]

def ribbon_tex(kind: str) -> str:
    """black ribbon with a fine gold line along each edge, or plain ivory ribbon. u 0...5 outer side, .5..1 inner side
    (darker, no light), v along: 1 = the free end"""
    p = f"{TEX}/ribbon_{kind}_{VER}.png"
    if os.path.exists(p):
        return p
    ws, hs = 1024, 1024
    rng = np.random.default_rng(5 if kind == "black" else 6)
    v, u_ = np.meshgrid(1 - (np.arange(hs) + 0.5) / hs, (np.arange(ws) + 0.5) / ws, indexing="ij")
    inn = u_ > 0.5
    u = np.where(inn, u_ - 0.5, u_) * 2
    x = np.abs(2 * u - 1)

    def fold(cs: F64, x0: float, wd: float, a: float, long: float, c: str, k: float) -> F64:
        b = a + long
        t = np.clip((v - a) / (b - a), 0, 1)
        w = wd * np.sin(np.pi * t**0.8) ** 0.8
        d = np.abs(u - x0 - 0.02 * np.sin(v * 5 + x0 * 9))
        return _over(cs, c, (1 - ss(w * 0.8, w * 1.02 + 0.003, d)) * (v > a) * (v < b) * k)

    if kind == "black":
        cs = np.broadcast_to(_hex("#2A2322"), (hs, ws, 3)).copy()
        for j in range(4):
            cs = fold(
                cs=cs,
                x0=rng.uniform(0.25, 0.75),
                wd=rng.uniform(0.03, 0.06),
                a=rng.uniform(-0.05, 0.3),
                long=rng.uniform(0.3, 0.6),
                c="#3B3330" if j % 2 else "#1E1817",
                k=0.8,
            )
        for w, c in ((0.056, "#7E4C30"), (0.040, "#F3BE8E")):
            # one fine gold line along each edge, as on the design sheet
            cs = _over(cs, c, 1 - ss(w, w + 0.012, np.abs(x - 0.80)))
        cs = np.where(
            (np.abs(x - 0.80) < 0.052)[..., None],
            np.clip(cs * (0.94 + 0.10 * np.sin(v * 11 + u * 3.0))[..., None], 0, 1),
            cs,
        )
        cs = np.where(inn[..., None], cs * 0.80, cs)
    else:
        cs = np.broadcast_to(_hex("#F9EEEA"), (hs, ws, 3)).copy()
        for j in range(8):
            cs = fold(
                cs=cs,
                x0=rng.uniform(0.08, 0.92),
                wd=rng.uniform(0.02, 0.055),
                a=rng.uniform(-0.1, 0.2),
                long=rng.uniform(0.5, 0.9),
                c=("#E8D4D0", "#D8BFB9", "#FFFCF9")[j % 3],
                k=0.9,
            )
        cs = _over(cs, "#CDB4AF", 1 - ss(0.0, 0.16, v))
        cs = np.where(inn[..., None], cs * np.array([0.90, 0.86, 0.85]), cs)
    return _put(p, (np.clip(cs, 0, 1) * 255 + 0.5).astype(np.uint8))

def cloth_strip(
    cs: F64,
    s: F64,
    ns: F64,
    hw: F64,
    th: float = 0.0010,
    nu: int = 7,
    wave: Callable[[F64, F64], F64] | None = None,
    skew: float = 0.0,
    zig: float = 0.0,
) -> tuple[F64, Faces, F64, Ints]:
    """closed thin ribbon round centre points cs (n,3) with side s and normal ns per point; wave(u,t) metres along ns.
    returns vertices, faces, uv per loop, ring index"""
    n = len(cs)
    u = np.linspace(-1, 1, nu)
    t = np.linspace(0, 1, n)
    tn = unit(np.gradient(cs, axis=0))
    w = np.zeros((n, nu)) if wave is None else wave(u[None], t[:, None]) * np.ones((n, nu))
    ex = (skew * u + zig * (1 - np.abs(u)))[None] * ss(0.55, 1, t)[:, None]
    ms = (
        cs[:, None]
        + s[:, None] * (u[None] * hw[:, None])[..., None]
        + ns[:, None] * w[..., None]
        + tn[:, None] * ex[..., None]
    )
    both = np.concatenate([ms + ns[:, None] * th / 2, (ms - ns[:, None] * th / 2)[:, ::-1]], 1)
    m = 2 * nu
    fs: Faces = []
    uv: list[tuple[float, float]] = []
    ua = np.r_[(u + 1) / 4 * 0.996 + 0.001, 0.501 + ((u + 1) / 4 * 0.996)[::-1]]
    for i in range(n - 1):
        for k in range(m):
            k1 = (k + 1) % m
            fs.append((i * m + k, i * m + k1, (i + 1) * m + k1, (i + 1) * m + k))
            uv += [(ua[k], t[i]), (ua[k1], t[i]), (ua[k1], t[i + 1]), (ua[k], t[i + 1])]
    for i, rv in ((0, True), (n - 1, False)):
        for k in range(nu - 1):
            f = (i * m + k, i * m + k + 1, i * m + m - 2 - k, i * m + m - 1 - k)
            q = [(ua[k], t[i]), (ua[k + 1], t[i]), (ua[k + 1], t[i]), (ua[k], t[i])]
            fs.append(f[::-1] if rv else f)
            uv += q[::-1] if rv else q
    v, fs, uvs = flower.outward(both.reshape(-1, 3), fs, np.array(uv))
    return v, fs, uvs, np.repeat(np.arange(n), m)

INK2: Final[str] = "#1A1011"

def ornament(b: Build) -> None:
    ctx = b.ctx
    mid = np.array([0.0975, 0.0455, 1.652])
    ahead = np.array([0.55, 0.835, 0.0])
    high = np.array([0, 0, 1.0])
    away = np.array([0.835, -0.55, 0.0])

    def at(a: float, h: float, c: float) -> F64:
        return mid + ahead * a + high * h + away * c

    flower.sunflower(
        ctx=ctx,
        name="orn_flower",
        center=mid + np.array([0.0035, -0.0010, 0]),
        normal=(0.87, -0.46, 0.18),
        radius=0.0405,
        weights="head",
        seed=2,
        back=(5, 6),
    )
    blk = toon.satin(
        m=toon.toon(
            name="orn_ribbon",
            base="#2E2625",
            image=ribbon_tex("black"),
            mult=(0.52, 0.47, 0.48),
            threshold=0.05,
            rim=0.6,
        ),
        amount=0.85,
    )
    ivo = toon.toon(
        name="orn_ivory",
        base="#F9EEEA",
        image=ribbon_tex("ivory"),
        mult=(0.644, 0.533, 0.521),
        threshold=0.06,
        rim=0.4,
        tones=toon.CLOTH,
    )
    gold = flower.gold_mat()
    tasm = flower.tassel_mat()
    pearl = toon.toon(
        name="orn_pearl",
        base="#F8E6DF",
        shade="#CDA79B",
        threshold=0.0,
        spec=1.0,
        spec_col="#FFFFFF",
        spec_size=0.90,
        tones=toon.Tones(half=(0.3, 0.6)),
    )

    def chw(nm: str, ring_pts: F64, ring: Ints) -> Weights:
        """weights of a tube or band whose points lie on the rings `ring` of a path"""
        return [
            (bn, np.where(np.isin(ring, ix))[0], np.interp(ring[np.isin(ring, ix)], ix, w))
            for bn, ix, w in ctx.chain_w(nm, b.chain_u(nm, ring_pts))
        ]

    # chains: two ribbon pairs and the tassel
    c_l = [
        at(0.004, -0.030, 0.004),
        at(0.006, -0.060, 0.0085),
        at(0.009, -0.090, 0.0110),
        at(0.011, -0.120, 0.0120),
        at(0.012, -0.155, 0.0120),
    ]
    c_r = [
        at(0.016, -0.030, 0.004),
        at(0.026, -0.058, 0.0095),
        at(0.035, -0.086, 0.0125),
        at(0.041, -0.115, 0.0135),
        at(0.044, -0.147, 0.0135),
    ]
    tk = at(0.0135, -0.029, 0.0045)
    c_t = [
        tk,
        at(0.0180, -0.043, 0.0125),
        at(0.026, -0.064, 0.0190),
        at(0.036, -0.094, 0.0205),
        at(0.0405, -0.1255, 0.0205),
        at(0.0410, -0.142, 0.0205),
        at(0.0410, -0.186, 0.0205),
    ]
    for nm, path, stiff, grav, wind, radius in (
        ("orn_ribL", c_l, 0.10, 1.0, 1.1, 0.008),
        ("orn_ribR", c_r, 0.10, 1.0, 1.1, 0.008),
        ("orn_tas", c_t, 0.05, 1.4, 0.6, 0.007),
    ):
        _ = ctx.chain(
            name=nm,
            parent="head",
            pts=dense(path, 6),
            stiff=stiff,
            damp=0.05,
            grav=grav,
            wind=wind,
            radius=radius,
            group="ornament",
        )

    def strip(
        name: str,
        ps: list[F64],
        hw: Table,
        mat: bpy.types.Material,
        chain: str,
        nu: int,
        wave: Callable[[F64, F64], F64],
        skew: float,
        zig: float,
        line: str = INK2,
    ) -> None:
        n = 30
        path = dense(ps, n)
        tn = unit(np.gradient(path, axis=0))
        sd = unit(np.cross(tn, away))
        nn = np.cross(sd, tn)
        nn = nn * np.sign((nn * away).sum(1))[:, None]
        v, fs, uv, r = cloth_strip(
            cs=path,
            s=sd,
            ns=nn,
            hw=along(np.linspace(0, 1, n), hw),
            nu=nu,
            wave=wave,
            skew=skew,
            zig=zig,
        )
        _ = ctx.mesh(
            name=name,
            v=v,
            fs=fs,
            mats=mat,
            weights=chw(chain, path, r),
            uv=uv,
            outline=0.0013,
            line=line,
            normals="keep",
        )

    # ivory tails below, black tails above. Order from the hair outwards, everywhere with air between: ivory, black
    # tails, back layer of the loops, front layer, cord. All of them grow out of the knot behind the petals
    strip(
        name="orn_ivoryL",
        ps=[
            at(0.0108, -0.026, -0.0022),
            at(0.0070, -0.046, -0.0020),
            at(0.0092, -0.078, 0.0026),
            at(0.0125, -0.110, 0.0050),
            at(0.0135, -0.153, 0.0070),
        ],
        hw=[(0, 0.0042), (0.157, 0.0062), (0.41, 0.0125), (1, 0.0170)],
        mat=ivo,
        chain="orn_ribL",
        nu=25,
        wave=lambda u, t: 0.0030 * np.sin(u * 7.5 + 0.6) * ss(0.12, 0.50, t) + 0.0010 * np.sin(u * 13) * t,
        skew=-0.006,
        zig=0.010,
        line="#6E4A44",
    )
    strip(
        name="orn_ivoryR",
        ps=[
            at(0.0142, -0.026, -0.0022),
            at(0.0205, -0.046, -0.0020),
            at(0.0300, -0.077, 0.0026),
            at(0.038, -0.110, 0.0048),
            at(0.0425, -0.146, 0.0065),
        ],
        hw=[(0, 0.0042), (0.165, 0.0060), (0.42, 0.0105), (1, 0.0150)],
        mat=ivo,
        chain="orn_ribR",
        nu=25,
        wave=lambda u, t: 0.0028 * np.sin(u * 7.0 + 2.1) * ss(0.12, 0.50, t) + 0.0010 * np.sin(u * 12) * t,
        skew=0.007,
        zig=0.009,
        line="#6E4A44",
    )
    strip(
        name="orn_blackL",
        ps=[
            at(0.0115, -0.027, 0.0012),
            at(0.0108, -0.046, 0.0052),
            at(0.0112, -0.064, 0.0080),
            at(0.0130, -0.086, 0.0102),
            at(0.0145, -0.113, 0.0128),
        ],
        hw=[(0, 0.0045), (0.10, 0.0055), (0.42, 0.0106), (1, 0.0165)],
        mat=blk,
        chain="orn_ribL",
        nu=21,
        wave=lambda u, t: (
            0.0024 * np.cos(u * 7.4 + 0.5) * ss(0.05, 0.40, t) * (1 - 0.35 * t) + 0.0010 * np.sin(u * 3.0 + 1.0) * t
        ),
        skew=-0.0060,
        zig=0.0060,
    )
    strip(
        name="orn_blackR",
        ps=[
            at(0.0140, -0.027, 0.0012),
            at(0.0200, -0.0445, 0.0056),
            at(0.0280, -0.060, 0.0085),
            at(0.0375, -0.080, 0.0115),
            at(0.0490, -0.1025, 0.0138),
        ],
        hw=[(0, 0.0045), (0.10, 0.0055), (0.42, 0.0110), (1, 0.0172)],
        mat=blk,
        chain="orn_ribR",
        nu=21,
        wave=lambda u, t: (
            0.0024 * np.cos(u * 7.0 + 1.8) * ss(0.05, 0.40, t) * (1 - 0.35 * t) + 0.0010 * np.sin(u * 3.2 + 2.0) * t
        ),
        skew=0.0070,
        zig=0.0055,
    )

    # bow: two open loops that spring from the knot, flat under the petals at first, full beyond them. One can look
    # into them: only the front layer is turned, the back layer lies flat over the tails; five pleats fan out from the
    # knot and die away before the bend
    def loop(
        name: str,
        k: F64,
        to: Span,
        length: float,
        w0: float,
        w1: float,
        dep: float,
        c0: float,
        rot: float,
        seed: int,
        sag: float = 0.10,
    ) -> None:
        """k knot, `to` direction in the plane of the ornament, length, w0/w1 half width at knot and bend, dep half
        depth of the loop, c0 height of its middle over the knot beyond the petals, rot turns the band so that its
        opening shows"""
        d = unit(ahead * to[0] + high * to[1])
        n = 54
        q = np.linspace(0.012, 0.988, n)
        o = np.sin(np.pi * q) ** 0.80
        r_ = rot * (1 - 0.92 * ss(0.46, 0.72, q))
        e = np.cross(d, away)
        e = unit(e * np.cos(r_)[:, None] + away * np.sin(r_)[:, None])
        nn = np.cross(e, d)
        nn *= np.sign(nn @ away)[:, None]
        c = (
            k
            + d * (length * o)[:, None]
            + nn
            * (
                dep * np.sin(2 * np.pi * q) * np.where(q < 0.5, 1.0, 0.55) * (0.30 + 0.70 * o)
                + 0.0040
                + (c0 - 0.0040) * ss(0.05, 0.45, o)
            )[:, None]
            + high * (-sag * length * o**1.6)[:, None]
        )
        tn = unit(np.gradient(c, axis=0))
        nns = np.cross(e, tn)
        ph = 0.6 * seed

        def pleats(u: F64, t: F64) -> F64:
            full = np.interp(t, q, o)
            return (
                0.0019 * np.cos(5 * np.pi * u * 0.92 + ph) * (1 - full) ** 0.8
                + 0.0009 * np.sin(3 * u + 5 * t + ph) * full
            ) * np.sign(0.5 - t + 1e-9)

        v, fs, uv, _r = cloth_strip(c, e, nns, w0 + (w1 - w0) * o**0.85, nu=25, wave=pleats)
        _ = ctx.mesh(name, v, fs, blk, "head", uv, outline=0.0013, line=INK2, normals="keep")

    kn = at(0.0125, -0.0290, -0.0030)
    loop("orn_loopL", kn, (-0.30, -1.0), 0.0500, 0.0062, 0.0185, 0.0068, 0.0195, 0.34, seed=1)
    loop(
        name="orn_loopR",
        k=at(0.0150, -0.0290, -0.0035),
        to=(0.96, -0.42),
        length=0.0520,
        w0=0.0062,
        w1=0.0190,
        dep=0.0070,
        c0=0.0200,
        rot=-0.36,
        seed=3,
    )
    # knot: a short gathered band, 15 x 20 mm, all the way round the root of the ribbons; behind the petals, on the hair
    g0, g1 = 32, 13
    a_ = np.arange(g0) * 2 * np.pi / g0
    vv = np.linspace(-1, 1, g1)
    ax = unit(ahead * 0.72 + high * 0.45)
    ay = unit(np.cross(away, ax))  # ax: across the knot, between the two loops
    gs = np.array(
        [
            [
                kn
                + ax * (math.sin(t_) * 0.0074 * (1 + 0.07 * math.cos(8 * y + 0.6)))
                + away * (math.cos(t_) * 0.0064 * (1 + 0.05 * math.cos(9 * y + 1.0)) + 0.0016)
                + ay * ((y * 0.0116 - 0.0020) * (1 - 0.06 * math.cos(t_)))
                for y in vv
            ]
            for t_ in a_
        ]
    )
    nk = unit(np.cross(np.roll(gs, -1, 0) - np.roll(gs, 1, 0), np.gradient(gs, axis=1)))
    nk *= np.sign((nk[0, 6] * away).sum())

    def index_of(i: int, j: int, k: int) -> int:
        return k * g0 * g1 + (i % g0) * g1 + j

    vs = np.concatenate([gs.reshape(-1, 3), (gs - nk * 0.0010).reshape(-1, 3)])
    fs: Faces = []
    uvs: list[Span] = []

    def u0(j: int) -> float:
        return 0.12 + 0.26 * j / (g1 - 1)

    def v0(i: int) -> float:
        return 0.30 + 0.02 * abs(g0 / 2 - i)

    for i in range(g0):
        for j in range(g1 - 1):
            fs.append((index_of(i, j, 0), index_of(i + 1, j, 0), index_of(i + 1, j + 1, 0), index_of(i, j + 1, 0)))
            uvs += [(u0(j), v0(i)), (u0(j), v0(i + 1)), (u0(j + 1), v0(i + 1)), (u0(j + 1), v0(i))]
            fs.append((index_of(i, j, 1), index_of(i, j + 1, 1), index_of(i + 1, j + 1, 1), index_of(i + 1, j, 1)))
            uvs += [(0.75, 0.5)] * 4
        for j, fl in ((0, 0), (g1 - 1, 1)):
            f = (index_of(i, j, 0), index_of(i, j, 1), index_of(i + 1, j, 1), index_of(i + 1, j, 0))
            fs.append(f[::-1] if fl else f)
            uvs += [(0.20, 0.4)] * 4
    vs, fs, uv = flower.outward(vs, fs, np.array(uvs))
    _ = ctx.mesh("orn_knot", vs, fs, blk, "head", uv, outline=0.0012, line=INK2, normals="keep")
    # tassel: twisted cord, two beads, cap, threads
    ds = dense(c_t, 300)
    d = way(ds)

    def pt(q: float) -> F64:
        return read(np.array([q]), d, ds)[0]

    def piece(name: str, vs: F64, f: Faces, uv: F64, q: float, mat: bpy.types.Material, o: float) -> None:
        u = b.chain_u("orn_tas", np.array([pt(q)]))[0]
        _ = ctx.mesh(
            name=name,
            v=vs,
            fs=f,
            mats=mat,
            weights=[
                (bn, np.arange(len(vs)), np.full(len(vs), w[0])) for bn, _ix, w in ctx.chain_w("orn_tas", np.array([u]))
            ],
            uv=uv,
            outline=o,
            normals="keep",
        )

    def zq(z: float) -> float:
        return float(np.interp(-z, -ds[:, 2], d))

    zc = mid[2]
    for i in range(2):
        q = np.linspace(0, zq(zc - 0.1215), 46)
        cs = read(q, d, ds)
        f = q / 0.0062 * 2 * np.pi + i * np.pi
        cs = cs + ahead * (np.cos(f) * 0.0010)[:, None] + away * (np.sin(f) * 0.0010)[:, None]
        vs, fs, uv, _u = sweep(cs, ROUND[::2], 0.00125, up=tuple(away))
        r = np.repeat(np.arange(46), 5)
        _ = ctx.mesh(f"orn_cord{i}", vs, fs, gold, chw("orn_tas", cs, r), uv, outline=0.0007)
    for nm, z, rr, sq in (("a", -0.1262, 0.0052, 0.95), ("b", -0.1365, 0.0042, 0.92)):
        vs, fs, uv = flower.bead(rr, sq)
        piece("orn_bead" + nm, flower.place(vs, pt(zq(zc + z)), (0, 0, -1), ahead), fs, uv, zq(zc + z), gold, 0.0011)
    vs, fs, uv = flower.lathe(
        prof=[
            (0.0002, 0.0022),
            (0.0030, 0.0020),
            (0.0040, 0.0010),
            (0.0036, 0.0002),
            (0.0049, -0.0010),
            (0.0053, -0.0034),
            (0.0048, -0.0046),
            (0.0055, -0.0052),
            (0.0054, -0.0062),
            (0.0002, -0.0064),
        ],
        nu=42,
    )
    a_ = np.arctan2(vs[:, 1], vs[:, 0])
    vs[:, :2] *= (1 - 0.07 * (0.5 - 0.5 * np.cos(14 * a_)) * ((vs[:, 2] < -0.0005) & (vs[:, 2] > -0.0048)))[:, None]
    piece("orn_tcap", flower.place(vs, pt(zq(zc - 0.1405)), (0, 0, -1), ahead), fs, uv, zq(zc - 0.1430), gold, 0.0008)
    vs, fs, uv = flower.skirted(0.0050, 0.0122, 0.0410)
    piece("orn_threads", flower.place(vs, pt(zq(zc - 0.1440)), (0, 0, -1), ahead), fs, uv, zq(zc - 0.1600), tasm, 0)
    vs, fs, uv = flower.threads(0.0050, 0.0122, 0.0425, n=48, seed=2)
    piece(
        name="orn_silk",
        vs=flower.place(vs, pt(zq(zc - 0.1440)), (0, 0, -1), ahead),
        f=fs,
        uv=uv,
        q=zq(zc - 0.1600),
        mat=flower.silk_mat(),
        o=0.0006,
    )
    # drop earrings on both ears
    for s, sd in ((1, "L"), (-1, "R")):
        o = np.array([s * 0.0712, 0.0215, 1.5462])
        ps = [o, o - [0, 0, 0.012], o - [0, 0, 0.024], o - [0, 0, 0.044]]
        nm = "orn_ear" + sd
        _ = ctx.chain(
            name=nm,
            parent="head",
            pts=ps,
            stiff=0.04,
            damp=0.05,
            grav=1.4,
            wind=0.35,
            radius=0.003,
            group="ornament",
            collide=False,
        )

        def put(k: str, vs: F64, f: Faces, uv: F64, z: float, mat: bpy.types.Material, ol: float) -> None:
            u = np.array([z / 0.044])
            _ = ctx.mesh(
                name=f"{nm}_{k}",
                v=flower.place(vs, o - [0, 0, z], (0, 0, -1), (1, 0, 0)),
                fs=f,
                mats=mat,
                weights=[(bn, np.arange(len(vs)), np.full(len(vs), w[0])) for bn, _ix, w in ctx.chain_w(nm, u)],
                uv=uv,
                outline=ol,
                normals="keep",
            )

        a = np.linspace(0, 2 * np.pi, 13)[:-1]
        ringp = np.stack([0 * a, 0.0030 * np.cos(a), 0.0034 * np.sin(a)], 1)
        vs, fs, uv, _ = sweep(np.concatenate([ringp, ringp[:1]]), ROUND[::2], 0.00075, up=(1, 0, 0))
        _ = ctx.mesh(nm + "_hook", vs + o - [0, 0, 0.0005], fs, gold, "head", uv, outline=0.0006)
        for k, z, r in (("b1", 0.0068, 0.0021), ("b2", 0.0112, 0.0026), ("b3", 0.0158, 0.0020)):
            put(k, *flower.bead(r, 0.95, 12, 6), z, gold, 0.0008)
        put(
            "drop",
            *flower.lathe(
                prof=[
                    (0.0002, 0.0062),
                    (0.0016, 0.0056),
                    (0.0036, 0.0028),
                    (0.0046, -0.0008),
                    (0.0040, -0.0042),
                    (0.0020, -0.0064),
                    (0.0002, -0.0072),
                ],
                nu=14,
            ),
            0.0238,
            pearl,
            0.0010,
        )
        put(
            "cap",
            *flower.lathe([(0.0002, 0.0010), (0.0019, 0.0006), (0.0024, -0.0012), (0.0002, -0.0018)], 10),
            0.0180,
            gold,
            0.0007,
        )
        for j in range(4):
            (vs, fs, uv), _edge = flower.petal(0.0, 0.0105, 0.0019, 0.0012, (0, 0.0008, 0), n=6)
            f = j * np.pi / 2 + 0.4
            vs = np.stack(
                [
                    vs[:, 1] * np.cos(f) - (vs[:, 2] + 0.0012 + vs[:, 0] * 0.18) * np.sin(f),
                    vs[:, 1] * np.sin(f) + (vs[:, 2] + 0.0012 + vs[:, 0] * 0.18) * np.cos(f),
                    -vs[:, 0],
                ],
                1,
            )
            vs, fs, uv = flower.outward(vs, fs, uv)
            put(f"leaf{j}", vs, fs, uv, 0.0305, gold if j % 2 else pearl, 0.0007)
