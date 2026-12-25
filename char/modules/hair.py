from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import cache, partial
import itertools
import math
import os
from typing import Final, NamedTuple, final

from char.lib import facedraw, flower, hairlook, hairskin, toon
from char.lib.hairlock import (
    C0,
    HA,
    HBB,
    HBF,
    HC,
    INK,
    SEC,
    Build,
    Facing,
    Lock,
    Profile,
    Rim,
    Span,
    Strand,
    Style,
    Swing,
    Table,
    added,
    aim,
    along,
    bed,
    body_n,
    dense,
    frame,
    hull_n,
    joined,
    on_hull,
    plen,
    read,
    slope,
    soft,
    ss,
    strike,
    unit,
    way,
)
from char.lib.hairsheet import Branch, Fork, Ridge, Sheet, relief, sheet, tab, uncross
from char.lib.rig import ROUND, Ctx, Faces, Weights, sweep
from common.bl import layer, mesh
from common.kinds import F64, U8, Ints, Point
from common.paths import ROOT
from common.say import say

import bpy
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, RectBivariateSpline
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
    maximum_filter,
    maximum_filter1d,
    minimum_filter,
)
from scipy.sparse import coo_matrix

R_: Final[str] = ROOT
TEX: Final[str] = R_ + "/char/tex/hair"

# (place along, place across -1..1) -> extra lift in metres
type Edge = Callable[[F64, F64], F64]

def solid(o: bpy.types.Object) -> BVHTree:
    """the surface of a finished part, for rays"""
    me = mesh(o)
    return BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons])

def part_of(ctx: Ctx, name: str) -> bpy.types.Object | None:
    return next((o for o in ctx.objs if o.name == name), None)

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

def even_nape(b: Build, crown: dict[str, Sheet]) -> None:
    """level() ends a little over the widest place of the head and left a ledge there, all round the back: the one
    straight bar of light. Here the outside of the back runs from the crown to the nape as one curve: seen from the
    axis, its distance by height is laid through a smooth line for every direction, and all bodies of a place move by
    the difference. The steps between them stay"""
    tree = surface(b, ("back",))
    turns = np.arange(-104.0, 104.1, 4.0)  # 0 = straight behind her, + = her left
    zs = np.arange(1.450, 1.6951, 0.0035)
    a, z = np.meshgrid(np.radians(turns), zs, indexing="ij")
    o = np.stack([np.sin(a), np.cos(a), 0 * a], -1)
    ps = np.stack([0 * a, 0 * a + C0[1], z], -1)
    rs = np.array(
        [[0.25 - (strike(tree, p + u * 0.25, -u, 0.25) or math.nan) for p, u in zip(p_, u_)] for p_, u_ in zip(ps, o)]
    )
    ok = np.isfinite(rs)
    rs = np.where(ok, rs, 0)
    rs = gaussian_filter(rs, (1.6, 0.8)) / np.maximum(gaussian_filter(ok * 1.0, (1.6, 0.8)), 1e-6)
    t = np.linspace(-1, 1, len(zs))
    w = 0.25 + ss(1.0, 0.75, np.abs(t))

    def smoothed(r: F64) -> F64:
        curve: F64 = np.polyfit(t, r, 6, w=w)
        return np.asarray(np.polyval(curve, t), float)

    d = np.array([smoothed(r) - r for r in rs])
    d = np.clip(d, -0.0035, 0.0035) * ss(1.475, 1.520, zs) * ss(1.690, 1.665, zs) * ss(88, 60, np.abs(turns))[:, None]
    say("HAIR nape evened by", np.round([1000 * d.min(), 1000 * d.max()], 1), "mm")
    for e in crown.values():
        v = b.points(e.lock)
        out = v[:, :2] - C0[:2]
        f = np.degrees(np.arctan2(out[:, 0], out[:, 1]))
        at = [(f - turns[0]) / 4.0, (v[:, 2] - zs[0]) / 0.0035]
        q = map_coordinates(d, at, order=1, mode="constant")
        v[:, :2] += out / np.linalg.norm(out, axis=1)[:, None] * q[:, None]

def layers(b: Build, crown: dict[str, Sheet]) -> None:
    """the relief of the bodies behind, on the crown: level() has just taken every broad wave out of the common surface
    there, so their crests are raised and the furrows between them pressed in now, about a millimetre each way"""
    even_nape(b, crown)
    for name, e in crown.items():
        v = b.points(e.lock)
        n, m = e.lock.rows()
        qs = v[: n * m].reshape(n, m, 3)
        _, _, h = aim(qs)
        t: F64 = e.lock.share[:n]
        q = relief(e.ridges, t[:, None], e.lock.sec.x[None])
        q = np.clip(q - 0.6 * q[:, : e.lock.sec.upper].max(1, keepdims=True) + 0.0003, -0.0012, 0.0016)
        q = np.minimum(q, 0) if name[-1] == "6" else q  # flower and ribbons lie on this one
        q = q * ss(6, 22, h) * (0.35 + 0.65 * ss(0.030, 0.075, t * e.lock.length))[:, None]
        v[: n * m] += dome_n(qs.reshape(-1, 3)) * q.reshape(-1, 1)
    # from the parting down to the nape, where press() takes over, the order of the panels stays the same now that their
    # relief is made: no border jumps aside
    for sd in "LR":
        for p, q in ("65", "53", "32", "21"):
            tuck(b, (f"hair_b{sd}{q}",), (f"hair_b{sd}{p}",), 0.0004, -46, 120)

def flyaways(b: Build) -> None:
    """a few single hairs that stand away from the outline of the long hair: none on the crown, no two alike. They
    leave the big locks near the ears and hang on their chains"""
    # main lock | offset sideways at the root and at the tip | outwards at the root and at the tip (metres) | where it
    # leaves the main lock and ends | half width | how much its end bends
    for i, (k, x0, x1, d0, d1, a, e, w, curl) in enumerate(
        [
            ("R6", -0.010, -0.024, 0.001, 0.013, 0.31, 0.56, 0.00080, 0.03),
            ("R3", -0.004, 0.010, 0.002, 0.017, 0.17, 0.50, 0.00072, -0.03),
            ("R5", 0.012, 0.004, 0.001, 0.010, 0.20, 0.41, 0.00055, 0.02),
            ("L2", 0.010, -0.002, 0.001, 0.014, 0.18, 0.49, 0.00070, 0.03),
            ("L3", -0.012, -0.020, 0.002, 0.009, 0.23, 0.45, 0.00055, -0.02),
            ("L1", 0.004, 0.016, 0.001, 0.010, 0.26, 0.52, 0.00060, -0.03),
        ]
    ):
        name = "hair_b" + k
        rng = np.random.default_rng(11100 + i)
        c, _tn, sd, nn = b.at(name, np.linspace(a, e, 14))
        g = np.linspace(0, 1, 14)
        f = g**1.5
        ph = rng.random(2) * 6.28
        near = 1 - 0.35 * ss(0.45, 1.0, g)  # towards its end it comes back a little
        aside = (x0 + (x1 - x0) * f) * near + 0.004 * np.sin(ph[0] + g * 7) * f + curl * np.clip(g - 0.55, 0, 1) ** 2
        off = (d0 + (d1 - d0) * f) * near + 0.004 * 0.8 * np.sin(ph[1] + g * 6) * f
        p = c + sd * aside[:, None] + nn * off[:, None]
        rigid = b.paths[name].rigid
        _ = b.lock(
            bag="fly_f",
            p=p,
            w=w,
            h=1.0,
            sec="hair",
            n=30,
            style=Style(
                chains=name,
                rigid=rigid if rigid and p[0, 2] > rigid[0] else None,
                tone=[(0, 0.3), (0.25, 0), (1, 0)],
                under=0.1,
                line=0.0,
                twist=[(0, 0), (1, rng.normal(0, 0.6))],
                tw_root=0.36,
                root=0.06,
                span=(a, e),
            ),
        )

# ------------------------------------------------------------------ the hairdo
SOFT: Final[Swing] = Swing(stiff=0.055, damp=0.05, grav=0.55, wind=1.15, radius=0.018)
MID: Final[Swing] = Swing(stiff=0.06, damp=0.05, grav=0.6, wind=1.0, radius=0.018)
INN: Final[Swing] = Swing(stiff=0.08, damp=0.06, grav=0.7, wind=0.75, radius=0.02)
FAN: Final[Swing] = Swing(stiff=0.05, damp=0.045, grav=0.5, wind=1.3, radius=0.014)
SIDE: Final[Swing] = Swing(stiff=0.075, damp=0.06, grav=0.7, wind=0.95, radius=0.013)
FRI: Final[Swing] = Swing(stiff=0.50, damp=0.14, grav=0.15, wind=0.40, radius=0.008)
FRA: Final[Swing] = Swing(stiff=0.30, damp=0.10, grav=0.3, wind=0.6, radius=0.010)
# ---- the long hair behind, drawn as bodies. A place is (x, z, d): metres outwards from the middle of her back, height,
# and how far it lies over (+) or under (-) the common back of the hair, so who passes over whom can be read from the
# tables. The two sides are drawn separately, they are no mirror copies
# height | farthest point behind the axis | half width of that form | exponent (2 = ellipse, near 1 = roof)
OVAL: Final[F64] = np.array(
    [
        (1.60, 0.136, 0.108, 2.0),
        (1.50, 0.148, 0.118, 2.0),
        (1.40, 0.174, 0.155, 2.0),
        (1.30, 0.214, 0.210, 1.8),
        (1.20, 0.268, 0.360, 1.4),
        (1.10, 0.322, 0.560, 1.25),
        (1.00, 0.352, 0.650, 1.25),
        (0.90, 0.366, 0.720, 1.25),
        (0.80, 0.362, 0.700, 1.25),
        (0.70, 0.355, 0.690, 1.25),
    ]
)
# upper ends of the big locks on her left, metres: x from the sheet's back/front view, y from its side view
B1: Final[list[Point]] = [(0.019, 0.146, 1.50), (0.023, 0.161, 1.43), (0.032, 0.188, 1.35)]
B2: Final[list[Point]] = [(0.056, 0.134, 1.50), (0.063, 0.151, 1.42), (0.079, 0.178, 1.33)]
B3: Final[list[Point]] = [(0.083, 0.112, 1.50), (0.092, 0.132, 1.42), (0.106, 0.158, 1.33)]
B4: Final[list[Point]] = [(0.086, 0.088, 1.56), (0.095, 0.098, 1.50), (0.106, 0.118, 1.42), (0.121, 0.145, 1.33)]
B5: Final[list[Point]] = [(0.103, 0.074, 1.50), (0.113, 0.098, 1.42), (0.130, 0.130, 1.33)]
F3: Final[list[Point]] = [(0.106, 0.062, 1.50), (0.118, 0.086, 1.43), (0.140, 0.114, 1.35), (0.178, 0.140, 1.265)]
F2: Final[list[Point]] = [
    (0.090, 0.068, 1.56),
    (0.100, 0.074, 1.50),
    (0.114, 0.094, 1.44),
    (0.150, 0.124, 1.365),
    (0.195, 0.143, 1.285),
]
M1: Final[list[Point]] = [(0.048, 0.125, 1.53), (0.050, 0.140, 1.42), (0.060, 0.162, 1.32)]
M2: Final[list[Point]] = [(0.078, 0.098, 1.53), (0.090, 0.120, 1.42), (0.104, 0.142, 1.32)]
M3: Final[list[Point]] = [(0.094, 0.068, 1.53), (0.104, 0.098, 1.42), (0.124, 0.126, 1.32)]
I1: Final[list[Point]] = [(0.046, 0.086, 1.50), (0.054, 0.106, 1.40), (0.070, 0.130, 1.30)]
I2: Final[list[Point]] = [(0.080, 0.052, 1.50), (0.096, 0.088, 1.41), (0.120, 0.118, 1.32)]

@final
class Curl(NamedTuple):
    """A C-curl: the hair hangs straight down, then bends to the direction `a` (degrees: 0 = along the back of the hair
    to its middle, below 0 rising from it, 90 = forwards into it, 180 = outwards; it turns on the way from the first to
    the second) with the radius `r` (it closes or opens) until its direction has turned by `turn` degrees"""

    a: Span
    r: Span
    turn: float

@final
class Tip(NamedTuple):
    """an end of a body"""

    share: float  # of the width
    at: Point  # where it hangs straight down
    curl: Curl
    long: bool = False  # drawn out, see LONG

@final
class Group(NamedTuple):
    """ends that stay together a little longer"""

    share: float
    z: float  # height where it forks
    ends: tuple[Tip | Group, ...]
    lead: int  # the end that its line follows

@final
class Crest(NamedTuple):
    """the ridge of a body that leads to one of its ends"""

    x: tuple[float, float, float, float]  # its place across (-1 = border to the middle, 1 = outer one) at the heights
    low: float  # how high it stands below the shoulders
    high: float  # and on the head, as a share of that
    lean: float  # which side falls off steeply (1 = the outer one)

# the heights of Crest.x
CREST: Final[tuple[float, float, float, float]] = (1.67, 1.55, 1.42, 1.30)

@final
@dataclass(frozen=True, slots=True)
class Body:
    low: list[Point]  # its middle line below the shoulders
    w: Table  # half width by height, from above
    z: float  # where it comes apart
    lead: int  # the end that its chain runs in
    ends: tuple[Tip | Group, ...]  # from the middle of the back outwards
    crests: tuple[Crest, ...]  # one for each of them
    fy: float = 1.0  # depth

TRESS: Final[dict[str, Body]] = {
    "L1": Body(
        low=[(0.052, 1.27, 0.002), (0.079, 1.19, 0.002)],
        w=[(1.27, 0.035), (1.18, 0.041), (1.0, 0.032)],
        z=1.19,
        lead=1,
        ends=(
            Tip(0.18, (0.100, 1.050, 0.008), Curl((-10, 10), (0.044, 0.028), 142)),
            Group(
                share=0.82,
                z=1.070,
                ends=(
                    Tip(0.58, (0.138, 0.950, 0.008), Curl((6, 34), (0.082, 0.052), 112), long=True),
                    Tip(0.42, (0.186, 0.890, -0.010), Curl((10, 40), (0.110, 0.090), 42), long=True),
                ),
                lead=0,
            ),
        ),
        crests=(
            Crest((-0.35, -0.50, -0.80, -0.74), 0.6, 0.2, 0.4),
            Crest((0.10, 0.30, -0.06, 0.12), 1.0, 1.0, -0.5),
        ),
    ),
    "L2": Body(
        low=[(0.103, 1.25, 0.003), (0.129, 1.17, 0.005)],
        w=[(1.27, 0.036), (1.14, 0.044), (1.0, 0.034)],
        z=1.15,
        lead=1,
        ends=(
            Tip(0.30, (0.153, 0.865, 0.014), Curl((2, 28), (0.074, 0.046), 106), long=True),
            Group(
                share=0.70,
                z=1.000,
                ends=(
                    Tip(0.62, (0.200, 0.805, 0.002), Curl((15, 45), (0.080, 0.054), 108)),
                    Tip(0.38, (0.228, 0.870, -0.016), Curl((10, 45), (0.100, 0.078), 54), long=True),
                ),
                lead=0,
            ),
        ),
        crests=(
            Crest((-0.52, -0.40, -0.72, -0.60), 0.9, 0.3, 0.5),
            Crest((0.35, 0.10, 0.36, 0.18), 1.0, 1.0, -0.4),
        ),
    ),
    "L3": Body(
        low=[(0.120, 1.25, 0.005), (0.134, 1.17, 0.012)],
        w=[(1.27, 0.026), (1.12, 0.030), (1.0, 0.022)],
        z=1.09,
        lead=0,
        ends=(
            Tip(0.66, (0.166, 0.905, 0.022), Curl((-4, 18), (0.096, 0.070), 64), long=True),
            Tip(0.34, (0.197, 0.945, 0.012), Curl((0, 30), (0.110, 0.085), 44), long=True),
        ),
        crests=(
            Crest((-0.10, 0.10, -0.40, -0.15), 1.0, 0.8, 0.6),
            Crest((0.70, 0.78, 0.50, 0.66), 0.7, 0.1, 0.3),
        ),
    ),
    "L5": Body(
        low=[(0.160, 1.22, -0.004), (0.190, 1.13, -0.008)],
        w=[(1.27, 0.030), (1.12, 0.042), (1.0, 0.034)],
        z=1.13,
        lead=0,
        ends=(
            Group(
                share=0.74,
                z=1.000,
                ends=(
                    Tip(0.44, (0.224, 0.905, 0.008), Curl((0, 30), (0.104, 0.080), 52), long=True),
                    Tip(0.56, (0.246, 0.850, -0.006), Curl((105, 125), (0.084, 0.058), 112)),
                ),
                lead=1,
            ),
            Tip(0.26, (0.250, 0.920, -0.014), Curl((10, 45), (0.100, 0.080), 48), long=True),
        ),
        crests=(
            Crest((-0.20, 0.10, -0.40, -0.12), 0.9, 0.9, 0.5),
            Crest((0.70, 0.80, 0.52, 0.74), 0.8, 0.2, -0.4),
        ),
    ),
    "L6": Body(
        low=[(0.228, 1.175, 0.0), (0.281, 1.09, 0.0)],
        w=[(1.27, 0.023), (1.15, 0.038), (1.05, 0.045), (1.0, 0.040)],
        z=1.165,
        lead=1,
        ends=(
            Tip(0.26, (0.250, 0.880, -0.012), Curl((10, 40), (0.090, 0.066), 62), long=True),
            Group(
                share=0.74,
                z=1.075,
                ends=(
                    Group(
                        share=0.72,
                        z=0.985,
                        ends=(
                            Tip(0.58, (0.364, 0.828, -0.002), Curl((22, 50), (0.080, 0.054), 112)),
                            Tip(0.42, (0.388, 0.905, 0.010), Curl((-8, 10), (0.060, 0.040), 96)),
                        ),
                        lead=0,
                    ),
                    Tip(0.28, (0.374, 1.000, 0.004), Curl((0, 25), (0.050, 0.036), 112)),
                ),
                lead=0,
            ),
        ),
        crests=(
            Crest((-0.76, -0.72, -0.74, -0.72), 0.8, 0.1, 0.4),
            Crest((-0.24, 0.05, -0.20, 0.10), 1.0, 0.9, 0.5),
        ),
    ),
    "L4": Body(
        low=[(0.150, 1.22, -0.022), (0.176, 1.11, -0.026)],
        w=[(1.56, 0.008), (1.48, 0.018), (1.30, 0.026), (1.12, 0.036), (1.0, 0.032)],
        z=1.00,
        lead=1,
        ends=(
            Tip(0.42, (0.180, 0.830, -0.018), Curl((20, 60), (0.100, 0.080), 58)),
            Tip(0.58, (0.222, 0.790, -0.016), Curl((35, 80), (0.074, 0.054), 96)),
        ),
        crests=(
            Crest((-0.45, -0.45, -0.30, -0.55), 0.9, 1.0, 0.3),
            Crest((0.50, 0.50, 0.60, 0.40), 1.0, 1.0, -0.4),
        ),
        fy=0.96,
    ),
    "L7": Body(
        low=[(0.246, 1.205, -0.008), (0.312, 1.130, -0.002)],
        w=[(1.56, 0.005), (1.48, 0.011), (1.30, 0.014), (1.15, 0.023), (1.06, 0.027), (1.0, 0.024)],
        z=1.10,
        lead=0,
        ends=(
            Tip(0.62, (0.414, 0.915, -0.004), Curl((-4, 20), (0.064, 0.044), 106), long=True),
            Tip(0.38, (0.438, 0.975, 0.006), Curl((0, 15), (0.074, 0.042), 114)),
        ),
        crests=(
            Crest((-0.45, -0.45, -0.30, -0.45), 1.0, 1.0, 0.4),
            Crest((0.50, 0.50, 0.60, 0.55), 0.8, 1.0, -0.3),
        ),
    ),
    "R1": Body(
        low=[(0.057, 1.27, 0.001), (0.090, 1.19, -0.002)],
        w=[(1.27, 0.034), (1.16, 0.044), (1.0, 0.034)],
        z=1.17,
        lead=1,
        ends=(
            Tip(0.22, (0.114, 0.885, 0.004), Curl((0, 25), (0.064, 0.042), 100), long=True),
            Group(
                share=0.78,
                z=1.040,
                ends=(
                    Tip(0.56, (0.167, 0.825, -0.004), Curl((10, 40), (0.084, 0.058), 104)),
                    Tip(0.44, (0.198, 0.930, -0.010), Curl((15, 45), (0.100, 0.080), 50), long=True),
                ),
                lead=0,
            ),
        ),
        crests=(
            Crest((-0.52, -0.70, -0.40, -0.68), 0.8, 0.3, -0.5),
            Crest((0.20, -0.08, 0.36, 0.05), 1.0, 1.0, 0.5),
        ),
    ),
    "R2": Body(
        low=[(0.083, 1.25, 0.004), (0.095, 1.17, 0.009)],
        w=[(1.27, 0.028), (1.12, 0.036), (1.0, 0.026)],
        z=1.11,
        lead=0,
        ends=(
            Tip(0.64, (0.123, 0.985, 0.018), Curl((6, 34), (0.078, 0.050), 112), long=True),
            Tip(0.36, (0.158, 0.935, 0.012), Curl((-2, 25), (0.100, 0.076), 56), long=True),
        ),
        crests=(
            Crest((-0.05, -0.36, 0.05, -0.28), 1.0, 0.9, -0.5),
            Crest((0.74, 0.60, 0.80, 0.66), 0.8, 0.2, 0.4),
        ),
    ),
    "R3": Body(
        low=[(0.128, 1.24, 0.003), (0.156, 1.15, 0.002)],
        w=[(1.27, 0.036), (1.14, 0.047), (1.0, 0.036)],
        z=1.14,
        lead=1,
        ends=(
            Tip(0.20, (0.170, 0.880, 0.008), Curl((0, 25), (0.080, 0.056), 74), long=True),
            Group(
                share=0.80,
                z=1.030,
                ends=(
                    Tip(0.44, (0.202, 0.835, 0.002), Curl((15, 45), (0.078, 0.054), 100)),
                    Group(
                        share=0.56,
                        z=0.955,
                        ends=(
                            Tip(0.58, (0.232, 0.890, -0.006), Curl((10, 40), (0.094, 0.070), 66), long=True),
                            Tip(0.42, (0.254, 0.835, -0.010), Curl((100, 120), (0.066, 0.048), 98)),
                        ),
                        lead=0,
                    ),
                ),
                lead=0,
            ),
        ),
        crests=(
            Crest((-0.66, -0.46, -0.76, -0.68), 0.7, 0.2, 0.4),
            Crest((0.0, 0.30, -0.12, 0.16), 1.0, 1.0, 0.5),
        ),
    ),
    "R5": Body(
        low=[(0.150, 1.24, 0.000), (0.170, 1.15, 0.002)],
        w=[(1.27, 0.026), (1.12, 0.036), (1.0, 0.026)],
        z=1.075,
        lead=1,
        ends=(
            Tip(0.40, (0.193, 0.915, 0.014), Curl((0, 25), (0.110, 0.084), 50), long=True),
            Tip(0.60, (0.228, 0.865, 0.000), Curl((105, 125), (0.080, 0.056), 112)),
        ),
        crests=(
            Crest((-0.30, -0.46, -0.10, -0.50), 0.9, 0.9, 0.4),
            Crest((0.50, 0.38, 0.60, 0.34), 1.0, 0.3, -0.5),
        ),
    ),
    "R6": Body(
        low=[(0.226, 1.18, 0.0), (0.272, 1.10, 0.0)],
        w=[(1.27, 0.027), (1.14, 0.040), (1.05, 0.046), (1.0, 0.042)],
        z=1.115,
        lead=1,
        ends=(
            Tip(0.26, (0.254, 0.900, -0.012), Curl((10, 40), (0.092, 0.068), 58), long=True),
            Group(
                share=0.74,
                z=0.985,
                ends=(
                    Tip(0.46, (0.368, 0.812, 0.0), Curl((18, 45), (0.084, 0.056), 112)),
                    Tip(0.32, (0.382, 0.905, 0.010), Curl((-10, 10), (0.052, 0.036), 88)),
                    Tip(0.22, (0.404, 0.848, -0.006), Curl((5, 30), (0.068, 0.048), 98)),
                ),
                lead=0,
            ),
        ),
        crests=(
            Crest((-0.60, -0.45, -0.72, -0.66), 0.9, 0.3, 0.4),
            Crest((0.15, 0.35, 0.0, 0.10), 1.0, 1.0, 0.4),
        ),
    ),
    "R4": Body(
        low=[(0.146, 1.22, -0.022), (0.172, 1.11, -0.026)],
        w=[(1.56, 0.008), (1.48, 0.018), (1.30, 0.026), (1.12, 0.036), (1.0, 0.032)],
        z=1.03,
        lead=0,
        ends=(
            Tip(0.60, (0.184, 0.800, -0.018), Curl((10, 50), (0.092, 0.070), 72)),
            Tip(0.40, (0.230, 0.865, -0.022), Curl((10, 40), (0.096, 0.074), 56), long=True),
        ),
        crests=(
            Crest((-0.40, -0.40, -0.55, -0.30), 1.0, 1.0, -0.4),
            Crest((0.55, 0.55, 0.42, 0.62), 0.8, 1.0, 0.3),
        ),
        fy=0.96,
    ),
    "R7": Body(
        low=[(0.242, 1.205, -0.008), (0.304, 1.135, -0.002)],
        w=[(1.56, 0.005), (1.48, 0.011), (1.30, 0.014), (1.15, 0.023), (1.06, 0.028), (1.0, 0.024)],
        z=1.075,
        lead=0,
        ends=(
            Tip(0.44, (0.412, 0.970, 0.000), Curl((-4, 20), (0.060, 0.038), 122)),
            Tip(0.56, (0.440, 0.900, 0.006), Curl((0, 20), (0.086, 0.052), 118)),
        ),
        crests=(
            Crest((-0.50, -0.50, -0.65, -0.55), 0.8, 1.0, -0.3),
            Crest((0.45, 0.45, 0.35, 0.45), 1.0, 1.0, 0.4),
        ),
    ),
    "mL1": Body(
        low=[(0.080, 1.21, -0.018), (0.104, 1.10, -0.020)],
        w=[(1.62, 0.012), (1.52, 0.022), (1.32, 0.026), (1.1, 0.032), (1.0, 0.028)],
        z=1.04,
        lead=1,
        ends=(
            Tip(0.42, (0.130, 0.900, -0.018), Curl((0, 40), (0.110, 0.090), 34), long=True),
            Tip(0.58, (0.160, 0.845, -0.018), Curl((0, 40), (0.110, 0.090), 40), long=True),
        ),
        crests=(
            Crest((-0.45, -0.45, -0.40, -0.50), 0.9, 1, 0.3),
            Crest((0.50, 0.50, 0.45, 0.45), 1.0, 1, -0.3),
        ),
    ),
    "mL2": Body(
        low=[(0.126, 1.21, -0.034), (0.156, 1.10, -0.040)],
        w=[(1.62, 0.012), (1.52, 0.022), (1.32, 0.026), (1.1, 0.036), (1.0, 0.032)],
        z=0.99,
        lead=1,
        ends=(
            Tip(0.42, (0.176, 0.880, -0.036), Curl((0, 60), (0.110, 0.090), 36)),
            Tip(0.58, (0.210, 0.850, -0.034), Curl((10, 45), (0.100, 0.080), 48), long=True),
        ),
        crests=(
            Crest((-0.50, -0.45, -0.45, -0.55), 0.9, 1, 0.3),
            Crest((0.45, 0.50, 0.40, 0.40), 1.0, 1, -0.4),
        ),
        fy=0.88,
    ),
    "mL3": Body(
        low=[(0.164, 1.21, -0.030), (0.214, 1.10, -0.030)],
        w=[(1.62, 0.012), (1.52, 0.020), (1.32, 0.024), (1.1, 0.040), (1.0, 0.038)],
        z=1.06,
        lead=1,
        ends=(
            Tip(0.34, (0.226, 0.915, -0.032), Curl((20, 60), (0.100, 0.080), 50), long=True),
            Group(
                share=0.66,
                z=0.960,
                ends=(
                    Tip(0.55, (0.244, 0.850, -0.028), Curl((20, 50), (0.092, 0.070), 62), long=True),
                    Tip(0.45, (0.262, 0.815, -0.020), Curl((10, 40), (0.080, 0.058), 84)),
                ),
                lead=0,
            ),
        ),
        crests=(
            Crest((-0.55, -0.55, -0.50, -0.62), 0.8, 1, 0.3),
            Crest((0.35, 0.35, 0.30, 0.35), 1.0, 1, 0.3),
        ),
        fy=0.9,
    ),
    "mR1": Body(
        low=[(0.078, 1.21, -0.018), (0.100, 1.10, -0.020)],
        w=[(1.62, 0.012), (1.52, 0.022), (1.32, 0.026), (1.1, 0.032), (1.0, 0.028)],
        z=1.02,
        lead=0,
        ends=(
            Tip(0.60, (0.140, 0.875, -0.018), Curl((0, 40), (0.110, 0.090), 38), long=True),
            Tip(0.40, (0.166, 0.900, -0.020), Curl((10, 60), (0.110, 0.090), 34), long=True),
        ),
        crests=(
            Crest((-0.40, -0.40, -0.35, -0.40), 1.0, 1, -0.3),
            Crest((0.55, 0.55, 0.50, 0.55), 0.8, 1, 0.3),
        ),
    ),
    "mR2": Body(
        low=[(0.124, 1.21, -0.034), (0.150, 1.10, -0.040)],
        w=[(1.62, 0.012), (1.52, 0.022), (1.32, 0.026), (1.1, 0.036), (1.0, 0.032)],
        z=1.01,
        lead=0,
        ends=(
            Tip(0.55, (0.186, 0.835, -0.032), Curl((0, 50), (0.110, 0.090), 44)),
            Tip(0.45, (0.214, 0.900, -0.034), Curl((10, 45), (0.100, 0.080), 48), long=True),
        ),
        crests=(
            Crest((-0.45, -0.50, -0.40, -0.50), 1.0, 1, 0.4),
            Crest((0.50, 0.45, 0.50, 0.45), 0.9, 1, -0.3),
        ),
        fy=0.88,
    ),
    "mR3": Body(
        low=[(0.162, 1.21, -0.030), (0.210, 1.10, -0.030)],
        w=[(1.62, 0.012), (1.52, 0.020), (1.32, 0.024), (1.1, 0.040), (1.0, 0.038)],
        z=1.03,
        lead=0,
        ends=(
            Group(
                share=0.70,
                z=0.955,
                ends=(
                    Tip(0.42, (0.230, 0.885, -0.030), Curl((20, 60), (0.100, 0.080), 52), long=True),
                    Tip(0.58, (0.246, 0.850, -0.028), Curl((20, 50), (0.092, 0.070), 62), long=True),
                ),
                lead=1,
            ),
            Tip(0.30, (0.276, 0.806, 0.004), Curl((14, 22), (0.078, 0.056), 86)),
        ),
        crests=(
            Crest((-0.30, -0.30, -0.25, -0.35), 1.0, 1, 0.3),
            Crest((0.70, 0.70, 0.65, 0.74), 0.8, 1, 0.3),
        ),
        fy=0.9,
    ),
    "iL1": Body(
        low=[(0.094, 1.20, 0.0), (0.120, 1.10, 0.0)],
        w=[(1.60, 0.018), (1.50, 0.021), (1.38, 0.025), (1.1, 0.033), (0.95, 0.030)],
        z=1.03,
        lead=1,
        ends=(
            Tip(0.45, (0.130, 0.945, 0.0), Curl((0, 40), (0.090, 0.070), 48)),
            Tip(0.55, (0.166, 0.900, 0.0), Curl((20, 60), (0.080, 0.060), 66)),
        ),
        crests=(
            Crest((-0.45, -0.45, -0.40, -0.50), 0.9, 1, 0.3),
            Crest((0.50, 0.50, 0.45, 0.45), 1.0, 1, -0.3),
        ),
        fy=0.55,
    ),
    "iL2": Body(
        low=[(0.118, 1.255, 0.041), (0.134, 1.20, 0.022), (0.172, 1.09, 0.004)],
        w=[(1.60, 0.018), (1.50, 0.021), (1.38, 0.025), (1.1, 0.036), (0.95, 0.032)],
        z=1.00,
        lead=1,
        ends=(
            Tip(0.40, (0.196, 0.900, 0.0), Curl((90, 110), (0.090, 0.070), 60)),
            Tip(0.60, (0.230, 0.850, 0.0), Curl((100, 125), (0.084, 0.062), 96)),
        ),
        crests=(
            Crest((-0.50, -0.45, -0.45, -0.55), 0.9, 1, 0.3),
            Crest((0.45, 0.50, 0.40, 0.40), 1.0, 1, -0.4),
        ),
        fy=0.58,
    ),
    "iR1": Body(
        low=[(0.094, 1.20, 0.0), (0.120, 1.10, 0.0)],
        w=[(1.60, 0.022), (1.50, 0.028), (1.38, 0.032), (1.1, 0.033), (0.95, 0.030)],
        z=1.01,
        lead=0,
        ends=(
            Tip(0.58, (0.134, 0.915, 0.024), Curl((0, 40), (0.084, 0.064), 62)),
            Tip(0.42, (0.170, 0.940, 0.0), Curl((20, 60), (0.090, 0.070), 46)),
        ),
        crests=(
            Crest((-0.40, -0.40, -0.35, -0.40), 1.0, 1, -0.3),
            Crest((0.55, 0.55, 0.50, 0.55), 0.8, 1, 0.3),
        ),
        fy=0.55,
    ),
    "iR2": Body(
        low=[(0.118, 1.255, 0.041), (0.134, 1.20, 0.022), (0.170, 1.09, 0.004)],
        w=[(1.60, 0.022), (1.50, 0.028), (1.38, 0.032), (1.1, 0.036), (0.95, 0.032)],
        z=1.02,
        lead=0,
        ends=(
            Tip(0.56, (0.202, 0.840, 0.0), Curl((95, 115), (0.088, 0.066), 88)),
            Tip(0.44, (0.236, 0.890, 0.0), Curl((100, 125), (0.086, 0.064), 78)),
        ),
        crests=(
            Crest((-0.45, -0.50, -0.40, -0.50), 1.0, 1, 0.4),
            Crest((0.50, 0.45, 0.50, 0.45), 0.9, 1, -0.3),
        ),
        fy=0.58,
    ),
}

@final
@dataclass(frozen=True, slots=True)
class Loose:
    """a free strand"""

    chain: str  # of the body that it hangs on
    way: list[Point]
    at: Point  # where it hangs straight down
    curl: Curl
    w: float  # half width

FREE: Final[list[Loose]] = [
    Loose(
        chain="hair_bL7",
        way=[(0.150, 1.33, -0.006), (0.205, 1.235, 0.004), (0.275, 1.155, 0.016), (0.360, 1.085, 0.022)],
        at=(0.458, 0.950, 0.018),
        curl=Curl((5, 35), (0.084, 0.046), 130),
        w=0.0056,
    ),
    Loose(
        chain="hair_bL3",
        way=[(0.104, 1.36, -0.008), (0.112, 1.26, 0.012), (0.122, 1.12, 0.026)],
        at=(0.128, 1.010, 0.032),
        curl=Curl((0, 25), (0.058, 0.038), 100),
        w=0.0046,
    ),
    Loose(
        chain="hair_bL2",
        way=[(0.040, 1.38, -0.008), (0.068, 1.27, 0.012), (0.122, 1.14, 0.028), (0.180, 1.03, 0.034)],
        at=(0.212, 0.950, 0.036),
        curl=Curl((-24, -6), (0.090, 0.070), 50),
        w=0.0040,
    ),
    Loose(
        chain="hair_bL2",
        way=[(0.060, 1.37, -0.006), (0.078, 1.29, 0.014), (0.104, 1.18, 0.042)],
        at=(0.148, 0.915, 0.050),
        curl=Curl((-10, 15), (0.066, 0.046), 84),
        w=0.0048,
    ),
    Loose(
        chain="hair_bR7",
        way=[(0.150, 1.33, -0.006), (0.212, 1.225, 0.004), (0.290, 1.150, 0.018), (0.392, 1.090, 0.024)],
        at=(0.466, 0.985, 0.020),
        curl=Curl((0, 25), (0.074, 0.038), 134),
        w=0.0052,
    ),
    Loose(
        chain="hair_bR2",
        way=[(0.024, 1.37, -0.008), (0.050, 1.26, 0.012), (0.112, 1.11, 0.030)],
        at=(0.164, 0.965, 0.032),
        curl=Curl((-10, 10), (0.090, 0.058), 82),
        w=0.0046,
    ),
    Loose(
        chain="hair_bR1",
        way=[(0.022, 1.36, -0.008), (0.036, 1.25, 0.002), (0.066, 1.13, 0.010)],
        at=(0.082, 1.010, 0.010),
        curl=Curl((-5, 15), (0.030, 0.020), 124),
        w=0.0034,
    ),
    Loose(
        chain="hair_bR2",
        way=[(0.070, 1.36, -0.006), (0.088, 1.27, 0.016), (0.110, 1.17, 0.040)],
        at=(0.128, 1.045, 0.050),
        curl=Curl((-12, 10), (0.044, 0.028), 118),
        w=0.0044,
    ),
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
    x, y, _, nt = e.sec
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
        for k, h in enumerate((-0.0019, -0.0025, -0.0031)):
            onto(b, f"H{sd}{k}", [(0, -0.0045), (0.005, h - 0.0005), (0.011, h), (1, h)], 1.640, 1.662)
    fringe_up(
        b=b,
        names=("FR", "FL", "A1", "A2", "B1", "C2", "C1", "B2", "S", "R2", "L2"),
        rise=[(26, 0), (30, 0.4), (36, 1.7), (42, 3.2), (48, 4.2), (56, 4.5), (64, 4.1), (75, 3.4)],
    )
    fringe_up(b, ("R1a",), [(0, 0), (10, 1.0), (20, 2.4), (35, 3.4), (48, 3.9), (75, 3.0)], 0.0)

# the calm form of the front hair: tenths of a millimetre over the ball on the plane of height angles seen from the top
# (rows from the face, -137.5 degrees, to the back, columns from her right, -125 degrees, to her left, step 12.5)
FORM: Final[list[list[int]]] = [
    [341, 261, 176, 85, -7, -92, -161, -211, -240, -254, -257, -253, -239, -208, -158, -94, -24, 44, 104, 152, 191],
    [300, 224, 143, 56, -34, -114, -177, -220, -242, -248, -247, -247, -240, -215, -168, -106, -35, 31, 86, 129, 163],
    [253, 183, 107, 23, -65, -138, -191, -226, -239, -233, -226, -234, -238, -220, -178, -118, -48, 18, 67, 101, 126],
    [199, 133, 61, -25, -104, -158, -195, -200, -187, -156, -137, -157, -187, -196, -183, -134, -68, 1, 42, 63, 78],
    [141, 80, 8, -76, -135, -149, -132, -130, -124, -87, -60, -87, -123, -129, -128, -133, -101, -28, 3, 11, 16],
    [87, 36, -28, -97, -117, -91, -74, -76, -77, -47, -19, -45, -76, -76, -75, -89, -103, -64, -49, -51, -53],
    [33, -6, -49, -68, -49, -32, -27, -34, -40, -22, -2, -21, -39, -35, -35, -50, -67, -82, -101, -110, -120],
    [-28, -66, -86, -41, -13, 0, 6, -1, -12, -10, -2, -9, -12, -4, -7, -32, -60, -88, -149, -167, -184],
    [-58, -115, -114, -58, -22, 1, 10, 11, 2, -5, -3, -6, 1, 7, -6, -35, -75, -116, -182, -223, -246],
    [-59, -119, -114, -74, -35, -7, 3, 6, 6, -3, -3, -4, 5, 1, -15, -44, -90, -143, -206, -271, -299],
    [-68, -114, -94, -65, -34, -9, -1, 0, 0, 2, -2, 1, 2, -2, -19, -49, -96, -152, -219, -304, -339],
    [-53, -87, -55, -35, -18, -4, 1, 1, 0, 0, 1, 0, -1, -1, -20, -55, -102, -156, -226, -322, -363],
    [1, -36, -8, 5, 9, 10, 5, 0, -1, -1, 1, 0, 0, -2, -21, -57, -103, -157, -230, -329, -375],
    [110, 57, 59, 67, 55, 41, 23, 6, -1, -1, 0, -1, 1, -2, -19, -53, -98, -152, -235, -327, -376],
    [292, 209, 161, 155, 125, 93, 60, 29, 6, -1, -1, 0, 3, 5, -9, -40, -85, -144, -244, -318, -369],
    [515, 395, 287, 253, 211, 161, 112, 65, 31, 14, 9, 10, 16, 19, 9, -21, -68, -143, -250, -303, -355],
    [670, 537, 408, 325, 279, 219, 157, 102, 62, 39, 30, 29, 33, 34, 24, -6, -59, -153, -234, -288, -341],
]

def _smooth() -> Round:
    g = np.arange(-137.5, 126, 12.5)
    return RectBivariateSpline(g[: len(FORM)], g[1 : 1 + len(FORM[0])], np.array(FORM) * 0.1)

SMOOTH: Final[Round] = _smooth()

def over_form(ps: F64) -> F64:
    """millimetres over that form, measured from the middle of the head"""
    r, turns, h = aim(ps)
    t, a = 90 - h, np.radians(turns)
    f = SMOOTH.ev(np.clip(-t * np.cos(a), -137, 62), np.clip(t * np.sin(a), -124, 124))
    return (r - reach(h, np.degrees(a))) * 1000 - f

# the borders of the two windows bend towards the forehead, or one looks through under the fringe in profile
ROLL: Final[Table] = [(0, 0.5), (0.42, 0.6), (0.72, 3.8), (1, 2.5)]
# the front borders of the framing locks bend towards the temple, or they cover the eyes in profile
EYE: Final[Table] = [(0, 0.6), (0.50, 0.7), (0.77, 6.2), (0.88, 5.0), (1, 0)]

@final
class Along(NamedTuple):
    """a ridge that runs straight from the root to the tip"""

    root: float  # its place across, -1..1
    tip: float
    h: float  # millimetres
    reach: float

@final
@dataclass(frozen=True, slots=True)
class Combed:
    """how a lock of the front lies, in millimetres and by the share of its length"""

    name: str
    level: Profile  # height of its middle over the form
    # how much its border towards her left and the other one lie lower
    left: Profile
    right: Profile
    thick: float
    # between these heights (degrees over the middle of the head) it goes over into the rows as they are drawn
    fade: Span | None = None
    ridges: tuple[Along, ...] = ()

# the locks of the front from the lowest to the uppermost; a name alone: all locks of this bag as they lie
COMB: Final[list[Combed | str]] = [
    Combed("FR", [(0, 1.0), (0.3, -1.2), (0.6, -2.6)], 0.2, 0.2, 0.4),
    Combed("FL", [(0, 1.0), (0.3, -1.2), (0.6, -2.6)], 0.2, 0.2, 0.4),
    Combed("A2", [(0, -0.9), (0.42, -0.9), (0.72, -4.0), (1, -4.6)], ROLL, 0.5, 0.7),
    Combed("C1", [(0, -0.4), (0.60, -0.5), (0.85, -3.0), (1, -3.4)], 0.5, 0.5, 0.7),
    Combed("B1", [(0, -0.2), (0.42, -0.4), (0.72, -3.4), (1, -4.0)], 0.5, 0.5, 0.7),
    Combed("C2", 0.2, 0.7, 0.7, 0.8, ridges=(Along(-0.30, 0.10, 0.7, 0.9), Along(0.50, 0.25, 0.4, 0.6))),
    Combed("R1b", [(0, -3.0), (0.3, -6.5), (1, -8.0)], 0.4, 0.4, 0.7, fade=(-6, -26)),
    Combed("L1b", [(0, -3.0), (0.3, -6.5), (1, -8.0)], 0.4, 0.4, 0.7, fade=(-6, -26)),
    Combed(
        "L2", [(0, -0.4), (0.50, -0.7), (0.85, -4.4), (1, -6.5)], 0.6, ROLL, 0.8, ridges=(Along(0.25, -0.20, 0.7, 0.9),)
    ),
    Combed(
        "R2", [(0, -0.4), (0.50, -0.7), (0.82, -4.4), (1, -7.0)], ROLL, 0.6, 0.8, ridges=(Along(-0.25, 0.20, 0.7, 0.9),)
    ),
    Combed("A1", [(0, 0.4), (0.42, 0.2), (0.72, -2.8), (1, -3.4)], 0.5, ROLL, 0.7),
    Combed("B2", 0.9, 0.5, 0.5, 0.7),
    Combed("R1d", -0.9, 0.4, 0.4, 0.7, fade=(6, -14)),
    Combed("W11", -0.5, 0.4, 0.4, 0.7, fade=(12, -8)),
    Combed("W6", -0.9, 0.4, 0.4, 0.7, fade=(34, 12)),
    "back",
    Combed("W8", -0.1, 0.4, 0.4, 0.7, fade=(34, 12)),
    Combed("W0", 0.1, 0.4, 0.4, 0.7, fade=(34, 16)),
    Combed("W9", 0.3, 0.4, 0.4, 0.7, fade=(16, -6)),
    Combed("L1d", -0.3, 0.5, 0.5, 0.7, fade=(12, -8)),
    Combed("L1c", 0.3, 0.6, 0.6, 0.8, fade=(12, -8)),
    Combed("R1a", 0.4, EYE, 0.6, 0.8, fade=(-10, -28)),
    Combed("R1c", 1.0, 0.6, 0.6, 2.4, fade=(-6, -26)),
    Combed("L1a", 0.9, 0.6, EYE, 2.0, fade=(-6, -26)),
    Combed("T1", 1.2, 0.2, 0.2, 0.4),
    Combed("RT", 0.3, 0.2, 0.2, 0.5, fade=(20, -10)),
    Combed("S", 1.2, 0.3, 0.3, 0.6),
    Combed("L1e", 1.0, 0.3, 0.3, 0.8, fade=(30, 14)),
]
# millimetres under that by the way from the root: from the middle of the whorl, from the other side of the parting,
# from the parting itself
WHORL: Final[list[tuple[float, float]]] = [(0, -4.6), (0.006, -3.2), (0.014, -1.5), (0.024, -0.5), (0.036, 0)]
CROSS: Final[list[tuple[float, float]]] = [
    (0, -12.0),
    (0.005, -7.5),
    (0.010, -3.2),
    (0.017, -1.2),
    (0.025, -0.4),
    (0.038, 0),
]
LINE: Final[list[tuple[float, float]]] = [(0, -5.0), (0.004, -2.9), (0.010, -1.3), (0.020, -0.35), (0.032, 0)]
WHIRL: Final[tuple[str, ...]] = ("FR", "FL", "A1", "A2", "B1", "B2", "C1", "C2", "R1a", "R2", "L2", "S")

@final
class Ground:
    """what already lies on the head while the front is combed"""

    def __init__(self) -> None:
        self.points: list[F64] = []
        self.faces: Faces = []
        self.size: int = 0

    def add(self, ps: F64, faces: Faces) -> None:
        self.faces += [tuple(i + self.size for i in f) for f in faces]
        self.points.append(ps)
        self.size += len(ps)

    def tree(self) -> BVHTree:
        return BVHTree.FromPolygons(np.concatenate(self.points).tolist(), self.faces)

def comb(b: Build) -> None:
    """the front hair, combed: every lock lies as a thin sheet on one calm form, each at its own height over it, so
    that no lock cuts through another and no border stands off. Seen from the front nothing moves: where a sheet looks
    to the front, its points are shifted along the line of sight only; elsewhere along the outward direction"""
    combed = [b.named[q.name] for q in COMB if isinstance(q, Combed)]
    own = {(e.bag, e.index) for e in combed}
    skip = {e.index for k, e in b.named.items() if k[0] == "H" or k in ("W10", "W12", "W13")}
    ground = Ground()
    faces: dict[tuple[str, int], Faces] = {}
    for k in ("back", "tight", "fringe", "braid"):
        bs = b.bags[k]
        off = np.cumsum([0, *(len(v) for v in bs.points)])
        for f, i in zip(bs.faces, bs.owners().tolist()):
            faces.setdefault((k, i), []).append(tuple(int(q - off[i]) for q in f))
    for k, bs in b.bags.items():
        for i, v in enumerate(bs.points):
            if k in ("tight", "fringe", "braid") and (k, i) not in own and not (k == "fringe" and i in skip):
                ground.add(v, faces[k, i])
    lifted: dict[str, float] = {}
    for q in COMB:
        if isinstance(q, Combed):
            e = b.named[q.name]
            lifted[q.name] = comb_lock(b, q, e, ground.tree())
            ground.add(b.points(e), faces[e.bag, e.index])
        else:
            for i, v in enumerate(b.bags[q].points):
                ground.add(v, faces[q, i])
    say("HAIR combed, still lifted at the last look (mm):", {k: v for k, v in lifted.items() if v > 0.3})

def comb_lock(b: Build, c: Combed, e: Lock, ground: BVHTree) -> float:
    """-> millimetres by which it had to be lifted at last to lie over the ground"""
    single = c.name in ("L1e", "RT", "S")
    vs = b.points(e)
    nt = e.sec.upper
    n, m = e.rows()
    x = np.clip(e.sec.x, -1, 1)
    t: F64 = e.share[:n]
    down = t * e.length
    ps = vs[: n * m].reshape(n, m, 3).copy()
    end = ps[-1].mean(0)
    ns = hull_n(ps)
    w = ss(0.28, 0.55, -ns[..., 1])[..., None]
    d = unit(ns * (1 - w) + np.array([0, -1.0, 0]) * w)
    # how it comes out from under the others at its root, and from which place on it is lifted over them
    root, free = (
        (LINE, 0.004)
        if c.name[0] == "W"
        else (0.0, -0.03)
        if e.line[0, 2] < 1.68
        else (WHORL, 0.022)
        if c.name in WHIRL
        else (CROSS, 0.022)
    )
    hs = (tab(c.level)(t) + tab(root)(down))[:, None]
    rolled = np.zeros((n, nt))
    slim = np.clip(e.width[:n] / 0.004, 0, 1)  # a tip is slim from the side too
    for side, lower in ((-1, c.left), (1, c.right)):
        q = tab(lower)(t)
        rolled = np.maximum(rolled, ss(2.0, 4.5, q)[:, None] * (side * x[:nt] > 0.45)[None])
        power = 3.0 if isinstance(lower, (int, float)) else 2.0
        hs = hs - (q * slim * ss(0.0, 0.03, down))[:, None] * np.maximum(side * x, 0)[None] ** power
    ridges = [Ridge([(0, q.root), (1, q.tip)], q.h, (q.reach, q.reach)) for q in c.ridges]
    hs = hs + relief(ridges, t[:, None], x[None]) * (ss(0.02, 0.06, down) * ss(1.0, 0.75, t))[:, None]

    def place(hs: F64) -> F64:
        """the points moved along d until they stand at the height hs over the form"""
        qs = ps.copy()
        for _ in range(6):
            q = over_form(qs)
            g = (over_form(qs + d * 2e-4) - q) / 0.2
            qs += d * np.clip((hs - q) / np.maximum(g, 0.3), -4, 4)[..., None] * 0.001
        return qs

    g, up = np.zeros((n, nt)), np.zeros(n)
    for _ in range(4):  # it lies over all that is below it, lifted as one piece
        qs = place(hs)
        u = unit(qs - C0)
        g = np.full((n, nt), np.nan)
        for i in range(n):
            for j in range(nt):
                if (q := strike(ground, C0 + u[i, j] * 0.20, -u[i, j], 0.20)) is not None:
                    g[i, j] = (np.linalg.norm(qs[i, j] - C0) - 0.20 + q) * 1000  # over what lies below
        lift = np.where(np.isfinite(g), np.maximum(0.25 - g, 0), 0) * ss(free, free + 0.018, down)[:, None]
        # a border that is rolled in on purpose does not lift the sheet
        up = (np.minimum(lift, 1.5) * (1 - rolled)).max(1)
        up = gaussian_filter1d(maximum_filter1d(up, 9, mode="nearest"), 4.0, mode="nearest")
        met = np.where(np.isfinite(g[:, nt // 2]))[0]
        if single and len(met):  # a single hair follows the sheets up and down
            clear: F64 = g[met, nt // 2]
            up = np.clip(np.interp(np.arange(n), met, 0.35 - clear), -3, 3)
            up = gaussian_filter1d(up, 2.0, mode="nearest")
        hs = hs + up[:, None]
    # the borders go down to what lies below, softly
    for j, side in ((0, -1), (nt - 1, 1)):
        q = np.where(np.isfinite(g[:, j]), g[:, j] + up - 0.25, 0)
        q = np.clip(np.where(q < 5.0, q, 0), 0, 3.0)
        q = gaussian_filter1d(q, 3.5, mode="nearest")
        hs = hs - q[:, None] * np.maximum(side * x, 0)[None] ** 2
    low = np.arange(m) >= nt
    thick = np.full(n, c.thick) if single else c.thick * slim
    hs = hs - thick[:, None] * ((1 - np.abs(x) ** 3) ** 0.6 * low)[None]
    f = (np.ones((n, m)) if c.fade is None else ss(c.fade[1], c.fade[0], aim(ps)[2]))[..., None]
    qs = ps * (1 - f) + place(hs) * f
    if single:
        # a single hair on its way from the sheet into the air never dips into the sheet
        o = qs.mean(1)
        u = unit(o - C0)
        hits = [strike(ground, p + v * 0.03, -v, 0.033) for p, v in zip(o, u)]
        q = np.array([0.0 if h is None else max(0.0, 0.0304 - h) for h in hits])
        q = gaussian_filter1d(maximum_filter1d(q, 5, mode="nearest"), 1.5, mode="nearest")
        qs = qs + d * (q / np.maximum((u * d.mean(1)).sum(1), 0.4))[:, None, None]
    vs[: n * m] = qs.reshape(-1, 3)
    vs[n * m] += vs[n * m - m : n * m].mean(0) - end
    return round(float(up.max()), 1)

def onto(b: Build, name: str, lift: Table, z0: float, z1: float, edge: Edge | None = None) -> None:
    """the upper part of a lock of the front lies on the ball with its whole width: fully above z1, not at all below
    z0. lift: metres over the ball by the way from its root (table); edge(t,x): extra lift, x -1..1 across"""
    e = b.named[name]
    v = b.points(e)
    x, y, _, nt = e.sec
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

def sew(b: Build, name: str, side: int, z0: float, z1: float, gap: float, most: float) -> None:
    """a border of a panel bends down until it touches the hair below, so that nobody looks through between the two
    (side: -1 its border towards her left, 1 the one towards her right; between the heights z0 and z1; gap: what stays
    free; most: how far it may bend)"""
    e = b.named[name]
    v = b.points(e)
    x = e.sec.x
    n, m = e.rows()
    q = v[: n * m].reshape(n, m, 3)
    t = surface(b, ("fringe", "tight"), skip={e.index}, only=e.bag)
    w = ss(0.05, 1.0, side * np.clip(x, -1, 1))
    k = int(np.argmax(side * x))
    g = np.zeros(n)
    start = -0.0002
    for i in range(n):
        p: F64 = q[i, k]
        u = unit(p - C0)
        h = strike(t, p + u * start, -u, 0.02 + start)
        g[i] = 0.0 if h is None else min(max(h - gap, 0), most)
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
        o = unit(c - C0)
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
    crown = back(b)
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
    onto(b, "W0", [(0, -0.0115), (0.012, -0.0040), (0.022, -0.0010), (0.036, -0.0002), (1, 0.0001)], 1.625, 1.650)
    atop(b, "W0", 0.0010, 1.592, 1.700)
    for sd in "LR":
        # on the crown the front panel lies over the one behind it from the parting down
        for p, q in ("65", "53", "32", "21"):
            tuck(b, (f"hair_b{sd}{q}",), (f"hair_b{sd}{p}",), 0.0003, 18)
    tuck(b, ("tT0",), ("hair_bL6",), 0.0002, 32)
    comb(b)
    tuck(b, [k for k in b.named if k[0] == "H"], ("R1c", "L1a", "L1c", "R1a", "R2", "L2"))
    # thin strands lie on what is below them
    hug(b, ("W12",), -0.0004, 1.575, 1.590, ("W11", "W13"))
    hug(b, ("W13",), -0.0001, 1.575, 1.590, ("W11", "W12"))
    hug(b, ("W3", "W4"), -0.0002, 1.530, 1.545)
    # before the flower: no dark gap between the crown and the strand that runs under the petals
    sew(b, "hair_bL6", 1, 1.652, 1.704, 0.0005, 0.0045)
    layers(b, crown)
    rims(b, hairskin.one(b))
    shell(b)
    hairroots(b)
    parting(b)
    b.renorm()
    # strands thinner than the rim light is wide must not glow like wires
    fine = hairlook.material("HAIR_F", rim=0.45, fine=True)
    for k, bs in b.bags.items():
        bs.flush(ctx, "hair_" + k, fine if k == "fly_f" else mat, INKED.get(k, 0.0))
        if k == "back":  # behind her left shoulder the outer sheet bends sharply
            uncross(mesh(ctx.objs[-1]), (0.160, 0.095, 1.250), (0.205, 0.130, 1.305))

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
    blade(b, "S", "hair_fC", sec="hairline", tw_root=0.30, fine=0.0010, pale=0.024)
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

def ear(ps: F64) -> F64:
    """her left side: the locks behind the ear stay close to the neck above the shoulder so that ear, ribbons and
    tassel are free"""
    f = (ss(1.36, 1.48, ps[:, 2]) * ss(0.062, 0.098, np.abs(ps[:, 0])))[:, None]
    return f * np.array([-0.012, 0.014, 0])

def spot(q: Point | Sequence[Point], s: int) -> F64:
    """places (x, z, d) of the tables in space, on her left (s = 1) or right (s = -1) side"""
    x, z, d = np.moveaxis(np.asarray(q, float), -1, 0)
    down: F64 = -z
    y0, x0, p = (np.interp(down, -OVAL[:, 0], OVAL[:, i]) for i in (1, 2, 3))
    y = y0 * np.clip(1 - np.clip(x / x0, 0, 1) ** p, 0.04, 1) ** (1 / p)
    r = np.hypot(x, y)
    return np.stack([s * x * (1 + d / r), y * (1 + d / r), z], -1)

def hook(at: Point, s: int, curl: Curl, fy: float = 1.0) -> F64:
    """a curl from the place `at` on"""
    g = np.linspace(0, 1, 200)
    th = np.radians(curl.turn * g)
    a, r = (np.interp(g, [0, 1], q) for q in (curl.a, curl.r))
    x, z, d = at
    t = (spot((x - 0.01, z, d), 1) - spot((x + 0.01, z, d), 1)) * [1, fy, 1]
    a = np.radians(a) - math.atan2(t[1], -t[0])
    t_ = np.stack([-s * np.cos(a), -np.sin(a), 0 * a], 1) * np.sin(th)[:, None]
    t_ = t_ - np.array([0, 0, 1.0]) * np.cos(th)[:, None]
    steps = (t_ * (r * np.radians(curl.turn) / 199)[:, None])[1:]
    qs = spot(at, s) * [1, fy, 1] + np.concatenate([np.zeros((1, 3)), np.cumsum(steps, 0)])
    return qs[np.linspace(0, 199, 8).astype(int)]

def lead(q: Tip | Group, s: int, fy: float = 1.0) -> F64:
    """the control points of an end below its fork, or of the leading end of a group of them"""
    return hook(q.at, s, q.curl, fy) if isinstance(q, Tip) else lead(q.ends[q.lead], s, fy)

def shares(ends: Sequence[Tip | Group]) -> tuple[F64, list[Span]]:
    """borders of the ends across, -1 (to the middle of the back) .. 1, and the middle and half width of each"""
    e = np.cumsum([q.share for q in ends])
    e = np.r_[-1, e / e[-1] * 2 - 1]
    return e, [((a + c) / 2, (c - a) / 2) for a, c in itertools.pairwise(e)]

# how the width of an end runs from the fork to its point: full until the bottom of the curl
FAT: Final[Table] = [(0, 1), (0.25, 1.04), (0.55, 1.0), (0.72, 0.80), (0.85, 0.50), (0.94, 0.23), (1, 0)]
# and the ends beside the waist, seen from behind: drawn out over half their length, like a brush stroke
LONG: Final[Table] = [(0, 1), (0.25, 1.0), (0.45, 0.84), (0.62, 0.60), (0.77, 0.36), (0.90, 0.15), (1, 0)]

def branches(ends: Sequence[Tip | Group], s: int, v: float, leans: Sequence[float], fy: float) -> Fork:
    """the ends of a body, with the columns from her right to her left. v: half width; leans: see Crest"""
    e, places = shares(ends)
    to: list[Branch] = []
    for q, (_, r), lean in zip(ends, places, leans):
        w = v * r
        path = lead(q, s, fy)
        if isinstance(q, Group):
            to.append(
                Branch(
                    path=path,
                    w=[(0, 1), (1, 1)],
                    bow=0.10,
                    ridges=[
                        Ridge(
                            x=s * m_,
                            h=[(0, 0.10 * w * r_), (0.35, 0.34 * w * r_), (1, 0.34 * w * r_)],
                            r=(1.05 * r_, 1.05 * r_),
                        )
                        for m_, r_ in shares(q.ends)[1]
                    ],
                    fork=replace(branches(q.ends, s, w, (0.4, -0.4, 0.3, -0.3), fy), z=q.z),
                )
            )
            continue
        forwards = sum(q.curl.a) / 2 > 80
        to.append(
            Branch(
                path=path,
                w=LONG if q.long else FAT,
                bow=0.24,
                # the crest of an end wanders over to the inner side of its curl, so it is a blade and no pipe
                ridges=[
                    Ridge(
                        x=[(0, 0.3 * lean * s), (0.6, 0.35 * s), (1, 0)],
                        h=[(0, 0.06 * w), (0.4, 0.16 * w), (1, 0.10 * w)],
                        r=(1.0 + 0.4 * s, 1.0 - 0.4 * s),
                    )
                ],
                # one that curls forwards turns its broad side to the side
                facing=partial(body_n, ax=2.6) if forwards else None,
                hold=0.8 if forwards else 0.6,
            )
        )
    at: list[float] = e[1:-1].tolist()
    return Fork(at, to) if s > 0 else Fork([-x for x in reversed(at)], to[::-1])

@final
@dataclass(frozen=True, slots=True)
class Crown:
    """how a body lies on the head"""

    form: Curtain
    lift: Table  # height of its middle over the form by the way from the root, both in metres
    swell: float  # so much more behind the ear
    edge: Edge  # its first argument here: metres from the root

    def laid(self, b: Build, ridges: Sequence[Ridge], length: float) -> Callable[[Lock], None]:
        """what lays a sheet of this length on the head"""

        def edge(t: F64, x: F64) -> F64:
            # the crests stand up no further than the furrows go in: the outline stays where it is
            peak = relief(ridges, t, np.linspace(-1, 1, 41)[None]).max(1, keepdims=True)
            return relief(ridges, t, x) - 0.6 * peak + self.edge(t * length, x)

        def lift(t: F64) -> F64:
            return along(t * length, self.lift) + self.swell * ss(0.18, 0.27, t * length)

        return lambda e: wrap(
            b=b,
            e=e,
            z0=1.270,
            z1=1.345,
            lift=lift,
            edge=edge,
            form=self.form,
            deep=0.0020,
        )

def rising(rows: Table) -> list[Span]:
    """a table without the places that do not come after the one before them"""
    return [rows[0], *(c for a, c in itertools.pairwise(rows) if c[0] > a[0] + 1e-3)]

def tress(
    b: Build,
    name: str,
    q: Body,
    top: F64,
    s: int,
    swing: Swing,
    nodes: int,
    bag: str,
    group: str,
    t0z: float,
    rigid: Span,
    tone: Table,
    under: float,
    nt: int,
    n: int,
    facing: Facing | None = None,
    root: Table = (),
    twist: Table = (),
    crown: Crown | None = None,
) -> Sheet:
    """one body of the long hair with its chain. top: the points above it; root: its half width on the head by the
    metres from the root; tone and twist go by the height, t0z: height at which its chain begins"""
    ps = np.concatenate([top, spot(q.low, s) * [1, q.fy, 1], lead(q.ends[q.lead], s, q.fy)])
    d = dense(ps)
    ls = plen(ps)
    k0 = int(np.argmax(d[:, 2]))
    down = np.minimum.accumulate(d[k0:, 2])

    def to(z: float) -> float:
        """the way to the height z, as a share of the length"""
        return float((k0 + np.searchsorted(-down, -z)) / (len(d) - 1))

    b.chain(name, ps, nodes, swing, group, to(t0z))
    cut = to(q.z)
    w: Table = [*((a / ls, c) for a, c in root), *((to(z), c) for z, c in q.w)]
    w = rising([*([(0.0, w[0][1])] if w[0][0] > 0 else []), *w, (1.0, 0.004)])
    v = float(np.interp(cut, [a for a, _ in w], [c for _, c in w]))
    ridges: list[Ridge] = []
    for (m, r), c in zip(shares(q.ends)[1], q.crests):
        # a crest leans to one side: there it falls off steeply, like a strand that lies over the next one
        high, lean = c.low * c.high, s * c.lean
        x = [(to(z), s * x_) for z, x_ in zip(CREST, c.x)]
        h = [
            (1.70, 0.0),
            (1.66, 0.0011 * high),
            (1.55, 0.0015 * high),
            (1.42, 0.0024 * (c.low + high) / 2),
            (1.30, 0.0036 * c.low),
        ]
        ridges.append(
            Ridge(
                x=rising([*(p for p in x if p[0] < cut - 0.03), (cut, s * m + 0.3 * lean * r)]),
                h=rising([*((to(z), h_) for z, h_ in h if to(z) < cut - 0.03), (cut, 0.30 * v * r)]),
                r=(1.05 * r * (1 + 0.45 * lean), 1.05 * r * (1 - 0.45 * lean)),
            )
        )

    b.paths[name] = Strand(line=d, length=ls, facing=body_n, rigid=rigid)
    return sheet(
        b=b,
        bag=bag,
        name=name,
        p=ps,
        w=w,
        fork=replace(branches(q.ends, s, v, [c.lean for c in q.crests], q.fy), t=cut),
        ridges=ridges,
        rigid=rigid,
        nt=nt,
        n=n,
        bow=[(0, 0), (to(1.35), 0.0010), (cut, 0.0035), (1, 0.0035)],
        k=[(0, 9), (to(1.45), 8.5), (to(1.32), 5.5), (cut, 3.0), (1, 3.0)],
        h=0.028,
        twist=[(to(z), a) for z, a in twist] if twist else 0.0,
        tone=[(to(z), v_) for z, v_ in tone] if tone else 0.0,
        under=under,
        valley=0.15,
        facing=facing,
        offm=crown.lift if crown else None,
        shape=crown.laid(b, ridges, ls) if crown else None,
    )

def press(b: Build, bodies: Sequence[Sheet]) -> None:
    """the bodies in the order from the uppermost to the lowest: each one is pressed in wherever it would come through
    those over it (1.2 mm below their underside), softly and with both its sides. So every border that one sees is the
    border of a body and never the line where two of them cut each other. Nothing moves above 1.46 m; what lies deep
    inside is left alone"""
    vs: list[F64] = []
    over: Faces = []
    n0 = 0
    gap = 0.0012
    for e in bodies:
        v = b.points(e.lock)
        fs = [tuple(i - e.base for i in f) for f in b.bags[e.lock.bag].faces[slice(*e.faces)]]
        if vs:
            tree = BVHTree.FromPolygons(np.concatenate(vs).tolist(), over)
            o = unit(np.stack([0.7 * v[:, 0], np.maximum(v[:, 1], 0.02), 0 * v[:, 2]], 1))
            q = np.zeros(len(v))
            deep = 0.015 + 0.025 * ss(1.10, 1.19, v[:, 2])  # up there the curls of the others are far away
            for i in np.where((e.pair == np.arange(len(v))) & (v[:, 2] < 1.46))[0]:
                a = float(deep[i])
                if (h := strike(tree, v[i] - o[i] * a, o[i], a + gap)) is not None:
                    q[i] = a + gap - h
            v -= o * (_spread(q, fs, e.pair) * ss(1.46, 1.40, v[:, 2]))[:, None]
        vs.append(v)
        over += [tuple(i + n0 for i in f) for f in fs]
        n0 += len(v)

def _spread(q: F64, fs: Faces, pair: Ints) -> F64:
    """a number per point, taken along to its neighbours again and again so that it runs out softly; both sides of a
    sheet get the same"""
    es: Ints = pair[np.array([(f[i], f[i - 1]) for f in fs if len(f) < 5 for i in range(len(f))])]
    es = es[es[:, 0] != es[:, 1]]
    ends = np.r_[es[:, 0], es[:, 1]], np.r_[es[:, 1], es[:, 0]]
    beside = coo_matrix((np.ones(2 * len(es)), ends), shape=(len(q), len(q))).tocsr()
    beside.data[:] = 1.0
    c = np.maximum(np.asarray(beside.sum(1)).ravel(), 1)
    d = q.copy()
    for _ in range(36):
        d = np.maximum(q, 0.5 * d + 0.5 * (beside @ d) / c)
    return d[pair]

def bent(path: Sequence[Point], s: int, close: float = 0.145) -> F64:
    """an upper path on its side of her: behind her right ear and at the nape the hair stays closer to the neck"""
    ps = np.array(path, float)
    if s < 0:
        f = ss(1.34, 1.50, ps[:, 2])
        ps[:, 0] *= 1 - close * f * ss(0.160, 0.08, ps[:, 1])
        ps[:, 1] -= 0.008 * f * ss(0.07, 0.12, ps[:, 1])
    ps[:, 0] *= s
    return ps

@final
@dataclass(frozen=True, slots=True)
class Panel:
    """the upper part of a big lock that runs from the parting over the crown to the hip"""

    top: F64  # its path down to the shoulders
    lift: float  # height over the form
    root: float  # half width at the parting
    width: float
    tilt: float  # how strongly it is tilted: its rear border lies on the panel behind it
    dip: float

def outer(s: int) -> dict[str, Panel]:
    """the big locks of one side by their numbers"""
    r = s < 0
    # name, root on the parting, azimuth, via, start before the root, height over the form, half width at the root
    # and of the panel, tilt, dip, upper path. No two of the same width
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
    panels: dict[str, Panel] = {}
    for k, ry, a, via, sw, lift, rw, w, tilt, dip, lower in rows:
        low = bent(lower, s, 0.080 if k == "6" else 0.120 if k == "5" else 0.145)
        low = low if r or k not in "56" else low + ear(low) * 0.75
        h_ = crown(ry, a, s, via, sweep=sw)
        panels[k] = Panel(
            top=np.concatenate([np.where((h_[:, 2] < 1.70)[:, None], dome(h_), h_), low]),
            lift=lift,
            root=rw,
            width=w,
            tilt=tilt,
            dip=dip,
        )
    return panels

def fan_n(ps: F64) -> F64:
    """the fan beside the arms turns until it shows its broad side to front and back"""
    n = body_n(ps)
    return unit(n - np.array([1.0, 0, 0]) * (n[:, :1] * 0.62 * ss(1.33, 1.02, ps[:, 2])[:, None]))

# in this order they lie over each other on each side
ORDER: Final[tuple[str, ...]] = ("b6", "b5", "b3", "b2", "b1", "b7", "b4", "m3", "m1", "m2", "i2", "i1")

def back(b: Build) -> dict[str, Sheet]:
    """the long hair behind her -> the bodies that begin on the crown"""
    sides = {"L": 1, "R": -1}
    panels = {sd: outer(s) for sd, s in sides.items()}
    form = Curtain(
        [
            np.concatenate([p.top, spot(TRESS[sd + k].low, s), lead(TRESS[sd + k].ends[TRESS[sd + k].lead], s)])
            for sd, s in sides.items()
            for k, p in panels[sd].items()
        ]
    )
    bodies: dict[str, Sheet] = {}
    for sd, s in sides.items():
        # crown panels that run on as the big outer locks: thin bands that lie on the form of the head, the front one
        # always over the one behind it. Down from the shoulders they gain body, pass over each other and come apart
        for k, p in panels[sd].items():
            bodies[f"hair_b{sd}{k}"] = crown_panel(b, form, p, s, k)
        for k, upper, swing in (("4", B4, SOFT), ("7", F2, FAN)):
            ps = bent(upper, s)
            ps = ps if s < 0 else ps + ear(ps) * 0.8
            bodies[f"hair_b{sd}{k}"] = tress(
                b=b,
                name=f"hair_b{sd}{k}",
                q=TRESS[sd + k],
                # they hang between the big locks and the middle layer until they come out below the shoulders
                top=form.under(ps, 0.006 if k == "4" else 0.007),
                s=s,
                swing=swing,
                nodes=11,
                bag="back",
                group="hair_back",
                t0z=1.555,
                rigid=(1.49, 1.56),
                tone=[(1.56, 0.35), (1.3, 0.22), (1.1, 0.10)]
                if k == "4"
                else [(1.56, 0.62), (1.42, 0.50), (1.28, 0.12), (1.1, 0.0)],
                under=0.5 if k == "4" else 0.08,
                nt=17,
                n=80,
                facing=fan_n if k == "7" else None,
            )
        bodies |= middle_layer(b, form, s)
        bodies |= inner_layer(b, form, s)
        between(
            b=b,
            one=f"hair_i{sd}1",
            two=f"hair_i{sd}2",
            end=0.98,
            w=0.026,
            seed=200 + (50 if s < 0 else 0),
            lift=-0.004,
            h=0.25,
            tone=[(0, 0.90), (0.3, 0.78), (1, 0.66)],
        )
    # a few slim free strands: some run across the bodies, some swing out in loops beside and behind them. They come out
    # from under a body and hang on its chain
    for q in FREE:
        s = 1 if q.chain[6] == "L" else -1
        w = q.w
        _ = b.lock(
            bag="wisp",
            p=np.concatenate([spot(q.way, s), hook(q.at, s, q.curl)]),
            w=[(0, w * 0.2), (0.12, w * 0.6), (0.35, w), (0.62, w), (0.80, w * 0.72), (0.92, w * 0.32), (1, 0)],
            h=0.50,
            sec="both",
            n=64,
            style=Style(chains=q.chain, steady=True, tw_root=0.10, under=0.1, wob=0.05),
        )
    between(
        b=b,
        one="hair_iL1",
        two="hair_iR1",
        end=0.34,
        w=0.030,
        seed=260,
        lift=-0.002,
        h=0.16,
        tone=[(0, 0.92), (0.3, 0.80), (1, 0.68)],
    )
    for sd in sides:
        press(b, [bodies[f"hair_{k[0]}{sd}{k[1]}"] for k in ORDER])
    return {f"hair_b{sd}{k}": bodies[f"hair_b{sd}{k}"] for sd in sides for k in panels[sd]}

def between(b: Build, one: str, two: str, end: float, w: float, seed: int, lift: float, h: float, tone: Table) -> None:
    """a dark lock in the middle between two bodies of the inner layer, skinned to both, so that the hair stays closed
    when it streams. end: how far it reaches, as a share of their length"""
    rng = np.random.default_rng(5000 + seed)
    q = np.linspace(0.0, end, 15)
    g = np.linspace(0, 1, 15)
    x, _t1, s1, n1 = b.at(one, q)
    y, _t2, _s2, n2 = b.at(two, q)
    ph = rng.random(2) * 6.28
    p = (
        x * 0.5
        + y * 0.5
        + unit(n1 * 0.5 + n2 * 0.5) * (lift + 0.0040 * np.sin(ph[0] + g * 6) * g)[:, None]
        + s1 * (0.0040 * np.sin(ph[1] + g * 7) * g)[:, None]
    )
    rigid = b.paths[one].rigid
    _ = b.lock(
        bag="inner",
        p=p,
        w=w,
        h=h,
        sec="mid",
        n=int(30 + 50 * end),
        style=Style(
            chains=[(one, 0.5), (two, 0.5)],
            rigid=rigid if rigid and p[0, 2] > rigid[0] else None,
            tone=tone,
            under=0.05,
            twist=[(0, 0), (1, rng.normal(0, 0.5))],
            tw_root=0.36,
            root=0.8,
            span=(0.0, end),
            melt=(0.055, 0.055),
            wob=0.10,
        ),
    )

def crown_panel(b: Build, form: Curtain, q: Panel, s: int, k: str) -> Sheet:
    sd = "R" if s < 0 else "L"
    fan = k == "6"
    lift, w = q.lift, q.width

    def edge(m: F64, x: F64) -> F64:
        behind = [0, 0.0002, 0.0004, 0.0005, 0.0007, 0.0028, 0.0044]
        return q.tilt * 0.5 * (1 - s * x) * np.interp(m, [0, 0.016, 0.04, 0.072, 0.112, 0.19, 0.27], behind) - q.dip * (
            0.5 * (1 + s * x)
        ) ** np.interp(m, [0.104, 0.208], [4.0, 1.3]) * np.interp(
            m, [0, 0.024, 0.064, 0.20, 0.28], [0, 0.3, 1.0, 1.0, 0.30 if fan else 1.0]
        )

    return tress(
        b=b,
        name=f"hair_b{sd}{k}",
        q=TRESS[sd + k],
        top=q.top,
        s=s,
        swing=FAN if fan else SOFT,
        nodes=12,
        bag="back",
        group="hair_back",
        t0z={"1": 1.580, "2": 1.566, "3": 1.588, "5": 1.560, "6": 1.574}[k],
        rigid=(1.49, 1.590),
        tone=(),
        under=0.10 if fan else 0.5,
        nt=29 if k in "36" and s < 0 else 25,
        n=112,
        facing=fan_n if fan else partial(body_n, ax=1.5) if k == "5" else None,
        root=[(0, q.root), (0.03, q.root + (w - q.root) * 0.45), (0.09, w * 0.97), (0.15, w)],
        twist=[
            (1.70, 0),
            (1.55, 0),
            (1.42, -s * 0.08 * q.tilt),
            (1.30, -s * 0.14 * q.tilt),
            (1.12, -s * 0.10 * q.tilt),
        ],
        crown=Crown(
            form=form,
            # it rises a little beside the parting
            lift=[
                (0, -0.010),
                (0.010, -0.0032),
                (0.020, lift * 0.5 + 0.0008),
                (0.036, lift + 0.0021),
                (0.070, lift + 0.0019),
                (0.120, lift - 0.0007 * (not fan)),
                (0.24, lift - 0.0002 * (not fan)),
                (0.40, lift * 0.8),
                (0.64, 0),
            ],
            swell=(0.0028 if s < 0 else 0.0016) * fan,
            edge=edge,
        ),
    )

def middle_layer(b: Build, form: Curtain, s: int) -> dict[str, Sheet]:
    """darker, hangs straighter and fills between the outer locks"""
    r = s < 0
    sd = "R" if r else "L"

    def start(a: float, z: float, o: float) -> F64:
        return dome(az(a, z) * [s, 1, 1], o) if r else az(a, z, o) * [s, 1, 1]

    made: dict[str, Sheet] = {}
    for i, (upper, a) in enumerate(((M1, 21), (M2, 42), (M3, 66)) if r else ((M1, 18), (M2, 34), (M3, 47))):
        ps = bent(upper, s)
        ps = ps if r else ps + ear(ps)
        name = f"hair_m{sd}{i + 1}"
        made[name] = tress(
            b=b,
            name=name,
            q=TRESS[f"m{sd}{i + 1}"],
            top=form.under(np.concatenate([[start(a, 1.64, -0.013), start(a, 1.585, -0.012)], ps]), 0.0145),
            s=s,
            swing=MID,
            nodes=10,
            bag="mid",
            group="hair_mid",
            t0z=1.57,
            rigid=(1.50, 1.58),
            tone=[(1.62, 0.62), (1.35, 0.55), (1.15, 0.44), (1.0, 0.36)],
            under=0.4,
            nt=19,
            n=70,
            facing=fan_n if i == 2 else None,
        )
    return made

def inner_layer(b: Build, form: Curtain, s: int) -> dict[str, Sheet]:
    """dark, seen beside the neck and between arms and skirt"""
    r = s < 0
    sd = "R" if r else "L"
    m = np.array([s, 1, 1])
    starts: tuple[list[Point | F64], list[Point | F64]] = (
        (
            [dome(az(28, 1.60) * m, -0.020)],
            [dome(az(50, 1.605) * m, -0.020), (-0.0590, 0.0860, 1.565), (-0.0655, 0.0745, 1.532)],
        )
        if r
        else ([az(26, 1.60, -0.024)], [az(48, 1.60, -0.022), (0.0700, 0.0820, 1.555), (0.0745, 0.0690, 1.525)])
    )
    made: dict[str, Sheet] = {}
    for i, (upper, start) in enumerate(zip((I1, I2), starts)):
        ps = bent(upper, s)
        ps = np.concatenate([np.array(start), ps if r else ps + ear(ps)])
        name = f"hair_i{sd}{i + 1}"
        made[name] = tress(
            b=b,
            name=name,
            q=TRESS[f"i{sd}{i + 1}"],
            top=form.under(ps, 0.022 if r or not i else 0.016),  # behind her right ear, not through it
            s=s,
            swing=INN,
            nodes=9,
            bag="inner",
            group="hair_inner",
            t0z=1.56,
            rigid=(1.50, 1.57),
            tone=[(1.60, 0.90), (1.45, 0.80), (1.2, 0.70), (1.0, 0.60)],
            under=0.08,
            nt=19,
            n=60,
        )
    return made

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
                lock=name,
                column=int(np.argmax(sg * r.sec.x[: r.sec.upper])),
                drawn=vs.copy(),
                line=rs + s * (sg * np.sin(a) / q)[:, None] - ns * ((1 - np.cos(a)) / q)[:, None],
                share=t,
                normal=ns * np.cos(a)[:, None] + s * (sg * np.sin(a))[:, None],
                along=tn * sg,
                z0=z0,
                top=za,
                swell=am,
                chain=chain,
                rigid=rigid,
            )
        )

def rims(b: Build, moved: dict[str, F64], r0: float = 0.00034) -> None:
    """the lines where the front hair ends against the forehead: a thread along the border of a lock, pointed at both
    ends; towards the point of a window it swells away from the lock, so that the two lines run together in a dark
    wedge as they are drawn. moved: the points of the locks as they lie now"""
    vs: list[F64] = []
    fs: Faces = []
    ws: dict[str, list[tuple[Ints, F64]]] = {}
    n = 0
    c = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    for e in b.rims:
        # the border has moved with its lock since the line was drawn
        lock = b.named[e.lock]
        rings, m = lock.rows()
        d: F64 = (moved[e.lock] - e.drawn)[np.arange(rings) * m + e.column]
        line = e.line + read(e.share, lock.share[:-1], d)
        za, high = e.top, line[:, 2]
        # beside the windows of the forehead it begins where the locks leave the skin
        above = -0.0012 if e.lock in ("A1", "A2", "R2", "L2") else 0.017
        i = np.where((high > e.z0 - 0.007) & (high < za + above))[0]
        if len(i) < 6:
            continue
        i = i[np.r_[0 : len(i) - 1 : 2, len(i) - 1]]
        k = len(i)
        g = np.linspace(0, 1, k)
        z: F64 = high[i]
        up: F64 = e.normal[i]
        sw = e.swell * ss(za - 0.0040, za + 0.0005, z) * (1 - ss(za + 0.002, za + 0.008, z))
        r = (r0 + sw) * np.minimum(np.minimum(g, 1 - g) / 0.16, 1) ** 0.8 + 1e-6
        out = np.cross(e.along[i], up)
        p = line[i] + up * 0.0002 + out * (sw - 0.00015)[:, None]
        v = (
            p[:, None]
            + out[:, None] * (np.cos(c)[None] * r[:, None])[..., None]
            + up[:, None] * (np.sin(c)[None] * np.minimum(r, r0)[:, None])[..., None]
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
        root=[(-3, -44, 1689, 2.0, 0, 14)],
        th=0.6,
        rows=[
            (-9.5, -52.0, 1679, 4.2, 0, 14),
            (-17.5, -59, 1666, 4.6, 0, 14),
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
            (6.6, -66.2, 1673, 2.4, 25.8, 21.9),
            (10.2, -72.8, 1662.1, 3.2, 34.2, 22.8),
            (13.6, -77.3, 1651.6, 5.2, 38, 23.4),
            (15.8, -80.5, 1641.7, 6.8, 40, 23.9),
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
        root=[(-1, -42, 1690, 0.6, -9.8, 12)],
        tz=1563.5,
        rows=[
            (0, -54.1, 1687, 1.2, -9.8, 12),
            (-11.7, -64.5, 1673.4, 2.2, -18.6, 12.9),
            (-16.8, -70.5, 1662.5, 3.4, -25.5, 13.3),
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
            (-49.2, -43.4, 1672.2, 8.2, 6.6, 17.4),
            (-59.4, -40.8, 1653.3, 7.3, -3.7, 20),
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
            (45.1, -28.8, 1682.1, 6.5, 5.5, 10.9),
            (56.1, -22.4, 1666.2, 8.2, 4.3, 12),
            (63.0, -19.2, 1649.6, 8.7, 5.6, 12.5),
            (67.5, -20.4, 1633.4, 8.8, 8, 12.9),
            (70.2, -23.2, 1618.1, 9.0, 9.8, 13.4),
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
            (41.5, -51.9, 1675.5, 10.0, 0.3, 16.3),
            (50.8, -51.6, 1659.5, 11.5, 3, 18.2),
            (56.7, -49.0, 1643.4, 11.2, -0.6, 19.3),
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
            (69.3, -29.8, 1633.5, 0.1, 0, 10),
            (75.4, -31.6, 1620.5, 0.9, 0.2, 10),
            (78.6, -33.2, 1609.3, 1.3, 0.4, 10),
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
        h=list(zip(tt, np.minimum(hs / (0.85 * np.maximum(w, 0.0006)), 1.0))),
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
    (0.1064, 0.0578, 1.5535, 2.8, 24),
    (0.1066, 0.0564, 1.5420, 2.2, 20),
    (0.1058, 0.0528, 1.5315, 1.3, 14),
    (0.1040, 0.0470, 1.5225, 0.0, 8),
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

# The long locks in front of the shoulders: on each side a wide thin sheet and a slimmer one that lies half under its
# outer border. FALL, rows root .. tip: outwards, back, up in metres, half width in millimetres, where the face looks:
# degrees from straight ahead to her side, degrees upwards (on the slope of the shoulder it lies on the cape)
FALL: Final[dict[str, list[tuple[float, float, float, float, float, float]]]] = {
    "L": [
        (0.0750, 0.0530, 1.585, 4.0, 88, 0),
        (0.0685, 0.0490, 1.556, 8.0, 74, 0),
        (0.0640, 0.0410, 1.530, 10.8, 62, 0),
        (0.0622, 0.0310, 1.505, 12.5, 54, 3),
        (0.0630, 0.0185, 1.482, 13.3, 49, 7),
        (0.0657, 0.0043, 1.463, 14.0, 45, 14),
        (0.0703, -0.0130, 1.443, 14.8, 41, 23),
        (0.0752, -0.0318, 1.420, 15.6, 38, 26),
        (0.0829, -0.0512, 1.395, 16.8, 37, 24),
        (0.0903, -0.0618, 1.367, 18.3, 38, 16),
        (0.0990, -0.0693, 1.339, 20.2, 43, 9),
        (0.1077, -0.0737, 1.310, 22.0, 50, 4),
        (0.1103, -0.0748, 1.280, 22.0, 53, 0),
        (0.1090, -0.0765, 1.250, 21.5, 47, -4),
        (0.1035, -0.0775, 1.220, 20.0, 38, -6),
        (0.0945, -0.0770, 1.192, 18.0, 21, -6),
        (0.0860, -0.0805, 1.167, 15.0, 13, -4),
        (0.0800, -0.0880, 1.146, 12.0, 10, 0),
    ],
    "R": [
        (0.0740, 0.0525, 1.584, 4.0, 88, 0),
        (0.0675, 0.0485, 1.554, 8.0, 73, 0),
        (0.0632, 0.0405, 1.527, 10.8, 60, 0),
        (0.0620, 0.0295, 1.502, 12.4, 52, 3),
        (0.0635, 0.0160, 1.478, 13.3, 47, 8),
        (0.0673, 0.0019, 1.459, 14.0, 43, 16),
        (0.0723, -0.0161, 1.438, 14.9, 39, 24),
        (0.0771, -0.0360, 1.414, 15.8, 36, 26),
        (0.0853, -0.0546, 1.388, 17.2, 36, 23),
        (0.0937, -0.0647, 1.359, 18.9, 39, 14),
        (0.1035, -0.0721, 1.329, 21.0, 45, 7),
        (0.1128, -0.0768, 1.300, 22.5, 52, 2),
        (0.1140, -0.0771, 1.268, 22.5, 54, 0),
        (0.1112, -0.0775, 1.237, 21.5, 47, -4),
        (0.1050, -0.0780, 1.207, 20.0, 37, -6),
        (0.0955, -0.0780, 1.180, 18.0, 21, -6),
        (0.0865, -0.0825, 1.157, 15.0, 12, -4),
        (0.0785, -0.0905, 1.138, 12.0, 9, 0),
    ],
}

@final
class Beside(NamedTuple):
    """a row of a lock that is drawn beside another one"""

    t: float  # share of the length of the other one
    aside: float  # outwards from its middle, millimetres
    off: float  # off its surface
    w: float  # half width

BESIDE: Final[dict[str, list[Beside]]] = {
    "L": [
        Beside(0.0, 2.0, -2.0, 3.0),
        Beside(0.1, 4.0, -3.0, 4.5),
        Beside(0.2, 7.5, -3.2, 6.0),
        Beside(0.3, 9.5, -3.4, 7.0),
        Beside(0.4, 11.0, -3.6, 8.0),
        Beside(0.5, 13.8, -4.3, 9.3),
        Beside(0.589, 17.8, -4.0, 10.3),
        Beside(0.679, 21.5, -2.6, 11.0),
        Beside(0.769, 24.0, -6.0, 10.5),
        Beside(0.849, 25.0, -6.0, 9.0),
        Beside(0.92, 23.5, -5.0, 6.5),
        Beside(0.98, 20.0, -4.0, 4.0),
    ],
    "R": [
        Beside(0.0, 2.0, -2.0, 3.0),
        Beside(0.1, 4.0, -3.0, 4.5),
        Beside(0.2, 7.5, -3.2, 6.0),
        Beside(0.3, 9.8, -3.4, 7.0),
        Beside(0.4, 11.5, -3.6, 8.0),
        Beside(0.5, 14.2, -4.2, 9.3),
        Beside(0.579, 17.2, -4.4, 10.3),
        Beside(0.659, 20.5, -2.6, 11.0),
        Beside(0.739, 23.0, -6.0, 10.5),
        Beside(0.82, 24.5, -6.0, 9.0),
        Beside(0.9, 23.5, -5.0, 6.5),
        Beside(0.96, 21.0, -4.0, 4.0),
    ],
}
# slim strands of their own beside them: they leave a border, swing clear and come back
LOOSE: Final[dict[str, list[list[Beside]]]] = {
    "L": [
        [
            Beside(0.398, 12.0, -3.0, 0.4),
            Beside(0.478, 18.5, -2.0, 1.5),
            Beside(0.558, 26.5, 2.0, 2.1),
            Beside(0.649, 31.0, 6.0, 2.4),
            Beside(0.739, 33.5, 8.5, 2.4),
            Beside(0.819, 33.0, 9.0, 2.0),
            Beside(0.89, 28.0, 7.0, 1.4),
            Beside(0.945, 19.0, 5.0, 0.7),
            Beside(0.98, 9.0, 4.0, 0.0),
        ],
        [
            Beside(0.498, -13.0, -1.0, 0.4),
            Beside(0.579, -18.5, 0.5, 1.4),
            Beside(0.669, -23.0, 3.0, 2.0),
            Beside(0.759, -23.0, 5.0, 2.0),
            Beside(0.839, -19.0, 5.0, 1.5),
            Beside(0.91, -20.0, 4.0, 0.8),
            Beside(0.955, -26.0, 4.0, 0.0),
        ],
    ],
    "R": [
        [
            Beside(0.459, 12.0, -3.0, 0.4),
            Beside(0.539, 20.0, -2.0, 1.6),
            Beside(0.619, 29.0, 0.0, 2.3),
            Beside(0.709, 36.0, 1.5, 2.6),
            Beside(0.799, 39.0, 1.0, 2.5),
            Beside(0.88, 35.0, 0.0, 2.0),
            Beside(0.94, 26.0, -1.0, 1.3),
            Beside(0.975, 16.0, 0.0, 0.6),
            Beside(1.0, 6.0, 1.0, 0.0),
        ],
    ],
}
# What follows is written outwards: + is away from her middle, and the inner one of the branches comes first, see
# mirrored(). The crests of each sheet
CRESTS: Final[dict[str, list[Ridge]]] = {
    "L1": [
        Ridge(
            x=[(0, -0.1), (0.3, 0.35), (0.55, 0.1), (0.8, -0.4)],
            h=[(0, 0), (0.12, 0.001), (0.3, 0.0030), (0.6, 0.0058), (1, 0.004)],
            r=(0.75, 0.6),
        ),
        Ridge(
            x=[(0, 0.5), (0.35, -0.55), (0.6, -0.65), (0.85, 0.3)],
            h=[(0.25, 0), (0.45, 0.0034), (0.8, 0.0040)],
            r=(0.4, 0.5),
        ),
    ],
    "L2": [
        Ridge(
            x=[(0, 0), (0.5, 0.3), (1, -0.2)],
            h=[(0, 0), (0.2, 0.0006), (0.45, 0.0010), (0.7, 0.0024), (1, 0.001)],
            r=(0.8, 0.7),
        ),
    ],
    "R1": [
        Ridge(
            x=[(0, 0.2), (0.28, -0.25), (0.5, -0.45), (0.8, 0.1)],
            h=[(0, 0), (0.12, 0.001), (0.3, 0.0030), (0.6, 0.0058), (1, 0.004)],
            r=(0.6, 0.8),
        ),
        Ridge(
            x=[(0.2, 0.7), (0.45, 0.35), (0.7, 0.6)],
            h=[(0.22, 0), (0.42, 0.0032), (0.8, 0.0038)],
            r=(0.5, 0.35),
        ),
    ],
    "R2": [
        Ridge(
            x=[(0, 0.2), (0.5, -0.2), (1, 0.2)],
            h=[(0, 0), (0.2, 0.0006), (0.45, 0.0010), (0.7, 0.0024), (1, 0.001)],
            r=(0.8, 0.7),
        ),
    ],
}
# half width of an end that keeps it longer
FULL: Final[Table] = [(0, 1), (0.25, 1.10), (0.55, 0.98), (0.78, 0.62), (0.92, 0.25), (1, 0)]
PARTS: Final[dict[str, Fork]] = {
    # her left: the outer third leaves first and swings clear, the rest parts at the waist
    "L1": Fork(
        at=[0.32],
        to=[
            Branch(
                length=1.02,
                fork=Fork(
                    at=[-0.30],
                    to=[
                        Branch(
                            length=0.64,
                            z=[(0, 0), (1, 0.006)],
                            bow=0.46,
                            yaw=[(0, 0), (0.4, 6), (0.75, -25), (1, -85)],
                            twist=[(0, 0), (1, 20)],
                        ),
                        Branch(
                            length=1.0,
                            bow=0.46,
                            yaw=[(0, 0), (0.45, 12), (0.75, -8), (1, -62)],
                            pitch=[(0, 0), (0.5, 4), (1, -10)],
                            twist=[(0, 0), (1, -25)],
                        ),
                    ],
                    t=0.34,
                ),
            ),
            Branch(
                length=0.84,
                x=[(0, 0), (0.6, 0.006), (1, 0.004)],
                z=[(0, 0), (0.4, 0.002), (1, -0.012)],
                bow=0.46,
                yaw=[(0, 0), (0.35, 14), (0.7, 0), (1, -40)],
                pitch=[(0, 0), (0.4, 4), (0.75, -26), (1, -70)],
                twist=[(0, 0), (1, 25)],
            ),
        ],
        t=0.6187,
    ),
    "L2": Fork(
        at=[0.1],
        to=[
            Branch(
                length=0.72,
                z=[(0, 0), (1, -0.014)],
                w=FULL,
                bow=0.46,
                yaw=[(0, 0), (1, -12)],
                pitch=[(0, 0), (0.4, 0), (1, -60)],
            ),
            Branch(
                length=1.0,
                x=[(0, 0), (0.5, 0.004), (1, 0.002)],
                z=[(0, 0), (0.4, 0), (1, -0.010)],
                w=FULL,
                bow=0.46,
                yaw=[(0, 0), (0.4, 14), (0.7, 0), (1, -70)],
                pitch=[(0, 0), (0.5, 0), (1, -40)],
                twist=[(0, 0), (1, 25)],
            ),
        ],
        t=0.6763,
    ),
    # her right: a slim one leaves on the inside, the broad rest parts low down
    "R1": Fork(
        at=[-0.38],
        to=[
            Branch(
                length=0.68,
                x=[(0, 0), (0.6, -0.003), (1, -0.002)],
                z=[(0, 0), (0.6, 0.006), (1, 0.008)],
                bow=0.46,
                yaw=[(0, 0), (0.4, 8), (0.75, -20), (1, -80)],
                twist=[(0, 0), (1, 20)],
            ),
            Branch(
                length=1.04,
                fork=Fork(
                    at=[0.25],
                    to=[
                        Branch(
                            length=1.0,
                            z=[(0, 0), (1, 0.003)],
                            bow=0.46,
                            yaw=[(0, 0), (0.4, 10), (0.7, -8), (1, -68)],
                            twist=[(0, 0), (1, 20)],
                        ),
                        Branch(
                            length=0.76,
                            x=[(0, 0), (0.6, 0.005), (1, 0.004)],
                            bow=0.46,
                            yaw=[(0, 0), (0.4, 16), (1, -25)],
                            z=[(0, 0), (0.4, 0), (1, -0.012)],
                            pitch=[(0, 0), (0.4, 0), (1, -68)],
                        ),
                    ],
                    t=0.42,
                ),
            ),
        ],
        t=0.599,
    ),
    "R2": Fork(
        at=[-0.15],
        to=[
            Branch(
                length=1.0,
                z=[(0, 0), (0.4, 0), (1, -0.016)],
                w=FULL,
                bow=0.46,
                yaw=[(0, 0), (0.5, 10), (1, -35)],
                pitch=[(0, 0), (0.5, -4), (1, -55)],
                twist=[(0, 0), (1, 20)],
            ),
            Branch(
                length=0.76,
                x=[(0, 0), (0.6, 0.004), (1, 0.002)],
                w=FULL,
                bow=0.46,
                yaw=[(0, 0), (0.4, 13), (0.7, -4), (1, -75)],
                pitch=[(0, 0), (0.5, 10), (1, 0)],
            ),
        ],
        t=0.6363,
    ),
}

def _negated(q: Profile) -> Profile:
    return 0.0 - q if isinstance(q, (int, float)) else [(t, -x) for t, x in q]

def mirrored(q: Ridge) -> Ridge:
    return replace(q, x=_negated(q.x), r=(q.r[1], q.r[0]))

def mirrored_fork(q: Fork) -> Fork:
    """a table that is written outwards in the coordinates of hairsheet, whose sideways direction is + towards her right
    on both sides of her: on her left everything changes sides"""
    return replace(
        q,
        at=[-x for x in reversed(q.at)],
        to=[
            replace(
                k,
                x=_negated(k.x),
                yaw=_negated(k.yaw),
                twist=_negated(k.twist),
                ridges=[mirrored(r) for r in k.ridges],
                fork=mirrored_fork(k.fork) if k.fork else None,
            )
            for k in reversed(q.to)
        ],
    )

def shoulder(b: Build, s: int, sd: str) -> None:
    """the locks in front of one shoulder, read off the design sheet: from behind the ear past neck and collar on to the
    cape, in a wide bow outwards over the sleeve and back to the waist, where they part into points"""
    rows = np.array(FALL[sd], float)
    course = rows[:, :3] * [s, 1, 1]
    a, e = np.radians(rows[:, 4]), np.radians(rows[:, 5])
    fs = np.stack([s * np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)], 1)
    one, two = f"hair_s{sd}1", f"hair_s{sd}2"

    def look(rs: F64) -> F64:
        return unit(read(-rs[:, 2], -course[:, 2], fs))

    def beside(rows: Sequence[Beside]) -> tuple[F64, F64, F64]:
        """shares of the length of the first lock, points, half widths in metres"""
        t, aside, off, w = np.array(rows, float).T
        c, _tn, sides, n = b.at(one, t)
        return t, c - s * sides * (aside * 0.001)[:, None] + n * (off * 0.001)[:, None], w * 0.001

    def path(name: str, p: F64) -> None:
        b.paths[name] = Strand(line=dense(p), length=plen(p), facing=look, rigid=(1.52, 1.565))

    path(one, course)
    _, beyond, w2 = beside(BESIDE[sd])
    path(two, beyond)
    fall(
        b=b,
        name=two,
        s=s,
        p=beyond,
        w=w2,
        nt=13,
        n=96,
        bow=[(0, 0), (0.45, 0), (0.7, 0.0012), (1, 0.0012)],
        k=[(0, 14), (0.35, 12), (0.6, 8), (1, 5)],
        tone=[(0, 0.40), (0.3, 0.12), (1, 0.05)],
    )
    fall(
        b=b,
        name=one,
        s=s,
        p=course,
        w=rows[:, 3] * 0.001,
        nt=21,
        n=120,
        bow=[(0, 0), (0.3, 0.0020), (1, 0.0020)],
        k=[(0, 14), (0.35, 12), (0.6, 7), (1, 5)],
        tone=0.0,
    )
    for q in LOOSE[sd]:
        t, p, w = beside(q)
        _ = b.lock(
            bag="front",
            p=p,
            w=list(zip((t - t[0]) / (t[-1] - t[0]), w)),
            h=0.60,
            sec="thin",
            n=44,
            style=Style(
                chains=two if q[2].aside > 0 else one,
                facing=look,
                twist=[(0, 0), (1, s * 0.5)],
                span=(float(t[0]), 1.0),
                line=0.7,
                under=0.3,
                tw_root=0.2,
            ),
        )

def fall(b: Build, name: str, s: int, p: F64, w: F64, nt: int, n: int, bow: Table, k: Table, tone: Profile) -> None:
    """a lock in front of the shoulder along the path that is registered as `name`; it owns the chain of that name. w:
    half width at each point of p"""
    q = b.paths[name]
    d = q.line
    top = float(np.argmin(np.abs(d[:, 2] - 1.57))) / (len(d) - 1)
    b.chain(name, p, 9, SIDE, "hair_side", top)
    t = np.array([int(((d - x) ** 2).sum(1).argmin()) for x in p]) / (len(d) - 1)
    which = name[-2:]
    _ = sheet(
        b=b,
        bag="front",
        name=name,
        p=p,
        w=list(zip(t, w)),
        fork=mirrored_fork(PARTS[which]) if s > 0 else PARTS[which],
        ridges=[mirrored(r) for r in CRESTS[which]] if s > 0 else CRESTS[which],
        rigid=(1.52, 1.565),
        nt=nt,
        n=n,
        bow=bow,
        k=k,
        tone=tone,
        under=0.45,
        valley=0.2,
        facing=q.facing,
        melt=0.0,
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
