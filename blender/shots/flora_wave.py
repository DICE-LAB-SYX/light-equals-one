from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
import math
from typing import Final, final

from common.kinds import F64, Ints, Point
from common.paths import ROOT
from fx import plan11, wave_shape

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

# film frame, place of the lens relative to her feet, where her feet stand in the picture, focal length, roll
type Stand = tuple[float, Point, tuple[float, float], float, float]
# frame -> the same without the frame and the roll
type Early = Callable[[int], tuple[F64, F64, float]]

R: Final[str] = ROOT
HER: Final[F64] = np.array([0.0, 0.62])
# the wave lies flat until F0; F1 is the first frame of S11
F0: Final[int] = 911
F1: Final[int] = 924

def ss(a: float | F64, b: float | F64, x: F64) -> F64:
    u = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)

_KEYED: Final[dict[str, PchipInterpolator]] = {}

def keyed(name: str, ks: list[tuple[int, float]], f: float) -> float:
    """monotone curve through (frame, value) keys"""
    if name not in _KEYED:
        _KEYED[name] = PchipInterpolator([k[0] for k in ks], [k[1] for k in ks], extrapolate=True)
    return float(_KEYED[name](f))

# ---------------------------------------------------------------- how it grows
# height (share of the full wave), stage of breaking (share), how far away its line still is (m)
HIGH: Final[list[tuple[int, float]]] = [
    (910, 0.0),
    (911, 0.008),
    (912, 0.030),
    (913, 0.074),
    (914, 0.138),
    (915, 0.218),
    (916, 0.310),
    (917, 0.410),
    (918, 0.515),
    (919, 0.620),
    (920, 0.725),
    (921, 0.825),
    (922, 0.918),
    (923, 1.0),
    (924, 1.07),
    (925, 1.13),
    (926, 1.18),
]
STAGE: Final[list[tuple[int, float]]] = [
    (910, 0.0),
    (913, 0.05),
    (916, 0.22),
    (919, 0.50),
    (921, 0.75),
    (923, 1.0),
    (924, 1.12),
    (926, 1.3),
]
AWAY: Final[list[tuple[int, float]]] = [
    (910, 88.0),
    (912, 76.0),
    (914, 61.0),
    (916, 46.0),
    (918, 31.0),
    (920, 17.0),
    (922, 5.0),
    (923, 0.0),
    (924, -4.0),
    (926, -10.0),
]
TALL: Final[float] = 1.06
LAT: Final[tuple[float, float, float, float]] = (0.50, 0.52, -170, 85)
SLANT: Final[float] = -0.12
# against the water of S11: lower on the left, higher on the right, where its line also comes a little nearer (the
# line climbs from the lower left to the upper right); and it has broken a little further, so that one sees the lip
BREAK: Final[float] = 1.62

def state(xs: F64, f: float) -> tuple[F64, F64, F64]:
    """crest line at the places xs (relative to her): y, height, stage"""
    g = 924.0
    far = ss(170, 420, np.abs(xs))
    hs = plan11.hs_a(xs, g) * (1 - 0.35 * far) * (LAT[0] + LAT[1] * ss(LAT[2], LAT[3], xs))
    sg = np.clip(plan11.sig_a(xs, g), 0, 0.62) * (1 - 0.6 * far) * BREAK
    return (
        plan11.yc_a(np.clip(xs, -330, 330), g) + SLANT * np.clip(xs, -120, 200) + keyed("away", AWAY, f),
        plan11.HA * hs * TALL * keyed("high", HIGH, f),
        np.clip(sg * keyed("stage", STAGE, f), 0, 0.80),
    )

# ----------------------------------------------- the section, by arc length from a point well ahead of the foot
NS: Final[int] = 128
UU: Final[F64] = np.linspace(0, 17.6, 1400)

@final
@dataclass(slots=True, frozen=True)
class Sections:
    """the sections of all stages, in wave heights: arc length from the front, for every stage the places x ahead of
    the crest and z along it and the parameter u of the drawn curve, its length, x at its front and at its back"""

    g: F64
    x: F64
    z: F64
    u: F64
    length: F64
    front: F64
    back: F64

@cache
def table() -> Sections:
    """The arc runs from the front (u=17.6) to the back (u=0). The trough in front of the wave is left out: she stands
    there, on z=0"""
    s_all = np.linspace(0, 1, NS)
    ts: list[tuple[F64, F64, F64, F64]] = []
    for s in s_all:
        q = wave_shape.curve(wave_shape.at_stage(s), UU)[::-1]
        u = UU[::-1]
        z = (
            0.5
            * (q[:, 1] + np.sqrt(q[:, 1] ** 2 + 0.0001))
            * (1 - ss(1.5, 2.6, q[:, 0]))
            * np.where(u < 5, ss(-4.6, -3.6, q[:, 0]), 1.0)
        )
        ls = np.r_[0, np.cumsum(np.hypot(np.diff(q[:, 0]), np.diff(z)))]
        ts.append((ls, q[:, 0], z, u))
    n = 900
    lm = max(float(t[0][-1]) for t in ts)
    g = np.linspace(0, lm, n)
    return Sections(
        g=g,
        x=np.stack([np.interp(g, t[0], t[1]) for t in ts]),
        z=np.stack([np.interp(g, t[0], t[2]) for t in ts]),
        u=np.stack([np.interp(g, t[0], t[3]) for t in ts]),
        length=np.array([t[0][-1] for t in ts]),
        front=np.array([t[1][0] for t in ts]),
        back=np.array([t[1][-1] for t in ts]),
    )

def section(st: F64, d: F64) -> tuple[F64, F64, F64, F64, F64]:
    """st: stage 0..1, d: arc length from the front end (wave heights) -> x ahead of the crest, z, u, slope vector
    (dx,dz per arc)"""
    q = table()
    g = q.g
    a = np.clip(st, 0, 1) * (NS - 1)
    i = np.minimum(a.astype(int), NS - 2)
    t = a - i
    b = np.clip(d, 0, g[-1] * 0.99999) / g[-1] * (len(g) - 1)
    j = np.minimum(b.astype(int), len(g) - 2)
    s = b - j

    def f(ts: F64) -> F64:
        return (ts[i, j] * (1 - s) + ts[i, j + 1] * s) * (1 - t) + (ts[i + 1, j] * (1 - s) + ts[i + 1, j + 1] * s) * t

    h: float = g[1]

    def k(ts: F64) -> F64:
        return ((ts[i, j + 1] - ts[i, j]) * (1 - t) + (ts[i + 1, j + 1] - ts[i + 1, j]) * t) / h

    return f(q.x), f(q.z), f(q.u), k(q.x), k(q.z)

def ends(st: F64) -> tuple[F64, F64, F64]:
    q = table()
    s = np.linspace(0, 1, NS)
    return np.interp(st, s, q.front), np.interp(st, s, q.back), np.interp(st, s, q.length)

def lift(ps: F64, f: int) -> tuple[F64, F64, F64, F64]:
    """ps (n,2 or 3): flat places -> places (n,3), normals (n,3), u, share of the full height at this place"""
    xs = ps[:, 0] - HER[0]
    ys = ps[:, 1] - HER[1]
    yc, hs, st = state(xs, f)
    hs = np.maximum(hs, 1e-3)
    a, b, e = ends(st)
    y0 = yc - a * hs
    d = (ys - y0) / hs
    on = d > 0
    q = np.minimum(d, e)
    x, z, u, dx, dz = section(st, np.maximum(q, 0))
    y = np.where(d > e, yc - b * hs + (d - e) * hs, yc - x * hs)
    z = np.where(d > e, 0.0, z * hs)
    n = np.hypot(dx, dz) + 1e-9
    ny, nz = dz / n, -dx / n  # along the arc x falls and z climbs; the outward normal points ahead and up: (-y, +z)
    os = np.stack([ps[:, 0], np.where(on, y + HER[1], ps[:, 1]), np.where(on, z, 0.0)], 1)
    ns = np.stack([0 * ny, np.where(on & (d <= e), -ny, 0.0), np.where(on & (d <= e), nz, 1.0)], 1)
    return os, ns, np.where(on, np.where(d > e, -1.0, u), 19.0), np.where(on, hs, 0.0)

def sheet(
    f: int, nx: int = 700, nu: int = 260, x: tuple[float, float] = (-330.0, 330.0), under: float = 0.0
) -> tuple[F64, F64]:
    """grid of the ground: points (nx,nu,3), u. under: so many metres below the roots of the flowers"""
    xs = np.linspace(*x, nx)
    yc, hs, st = state(xs, f)
    hs = np.maximum(hs, 1e-3)
    _a, _b, e = ends(st)
    d = np.linspace(0, 1, nu)[None] * e[:, None]
    s2 = np.repeat(st[:, None], nu, 1)
    x_, z, u, dx, dz = section(s2.ravel(), d.ravel())

    def r(q: F64) -> F64:
        return q.reshape(nx, nu)

    n = np.hypot(dx, dz) + 1e-9
    k = under * np.clip(hs / 12.0, 0, 1)[:, None]
    return np.stack(
        [
            np.repeat(xs[:, None], nu, 1) + HER[0],
            yc[:, None] - r(x_) * hs[:, None] + HER[1] + k * r(dz / n),
            r(z) * hs[:, None] + k * r(dx / n) - 0.05,
        ],
        -1,
    ), r(u)

# ---------------------------------------------------------------- the lens
# Up to 904 the path of flora_field.early; then it stays farther back and higher than the first camera of S11, so that
# the drawing of the field can be read right up into the wave and she is small in front of it
# only for the quick look; Blender hands over the real path of the crane
EARLY: Final[list[Stand]] = [
    (901, (1.65, -9.25, 20.25), (0.486, 0.508), 20.0, 0.0),
    (905, (2.45, -12.1, 16.95), (0.469, 0.560), 20.0, 0.0),
]
LENS: Final[list[Stand]] = [
    (908, (3.02, -14.6, 13.4), (0.445, 0.622), 20.0, 0.0),
    (911, (3.45, -16.9, 10.3), (0.412, 0.690), 20.0, 0.0),
    (914, (3.75, -18.8, 7.9), (0.378, 0.750), 19.5, 0.10),
    (917, (3.90, -20.1, 6.2), (0.347, 0.795), 18.7, 0.60),
    (920, (4.0, -20.9, 5.0), (0.322, 0.832), 17.7, 1.35),
    (923, (4.05, -21.3, 4.2), (0.303, 0.862), 17.0, 2.10),
    (925, (4.05, -21.4, 3.9), (0.296, 0.874), 16.8, 2.5),
]

@cache
def _path(early: Early | None) -> tuple[CubicSpline, CubicSpline, CubicSpline, CubicSpline]:
    ks = [(q, *early(q), 0.0) for q in range(884, 905)] + LENS if early else EARLY + LENS
    ts = [k[0] for k in ks]
    return (
        CubicSpline(ts, np.array([k[1] for k in ks]), bc_type="natural"),
        CubicSpline(ts, np.array([k[2] for k in ks]), bc_type="natural"),
        CubicSpline(ts, [k[3] for k in ks], bc_type="natural"),
        CubicSpline(ts, [k[4] for k in ks], bc_type="natural"),
    )

def lens(f: int, early: Early | None = None) -> tuple[F64, float]:
    """early: function f -> (position relative to her, (sx,sy), lens) of the path up to 904, so that this one leaves
    it without a kink"""
    place, foot, focal, roll = _path(early)
    s = foot(f)
    ls = float(focal(f))
    m = plan11.aim(place(f), (0, 0, 0), ls, 2 * s[0] - 1, 1 - 2 * s[1], roll=float(roll(f)) if f > 912 else 0.0)
    m[:3, 3] += (*HER, 0)
    return m, ls

def screen(ms: F64, focal: float, ps: F64) -> tuple[F64, F64, F64]:
    q = ps - ms[:3, 3]
    z = q @ -ms[:3, 2]
    return 0.5 + q @ ms[:3, 0] / z * focal / 36, 0.5 - q @ ms[:3, 1] / z * focal / 36 * plan11.ASP, z

# ---------------------------------------------------------------- light
# The sun of S11 stands behind the wave at the upper left: the thin edge of the lip lets it through and burns, tongues
# of light run down the face, the hollow under the lip and the foot lie in shade
SUN: Final[F64] = np.array(plan11.SUN_A, float) / np.linalg.norm(plan11.SUN_A)

@cache
def _lumps(seed: int, n: int = 256) -> F64:
    return np.random.default_rng(seed).uniform(-1, 1, (n, n))

def _noise(x: F64, y: F64, seed: int) -> F64:
    """smooth noise, one cell per unit, -1..1"""
    t = _lumps(seed)
    n = len(t)
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x - i, y - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)

    def g(a: Ints, b: Ints) -> F64:
        return t[a % n, b % n]

    return (g(i, j) * (1 - u) + g(i + 1, j) * u) * (1 - v) + (g(i, j + 1) * (1 - u) + g(i + 1, j + 1) * u) * v

def light(ps: F64, at: F64, u: F64, hs: F64, f: int) -> tuple[F64, F64, F64]:
    """-> brightness (1 = a flower on the flat field), paleness 0..1 (orange .. ivory), share of the wave 0..1. ps flat
    places, at, u and hs from lift()"""
    x = ps[:, 0] - HER[0]
    y = ps[:, 1]
    on = np.clip(hs / 24.0, 0, 1) * (u < 16.9) * (u >= 0)
    # threads that run up the face, they travel with the flowers
    run = (
        _noise(x * 0.115, y * 0.016, 5) * 0.6
        + _noise(x * 0.31, y * 0.035, 6) * 0.45
        + _noise(x * 0.8, y * 0.07, 7) * 0.25
    )
    # how far the burning edge reaches down the face
    tongue = 9.6 + 1.5 * run + 1.0 * _noise(x * 0.055 + 3, y * 0 + f * 0.05, 8)
    crest = ss(tongue + 2.6, tongue - 0.6, u) * ss(1.0, 4.2, u)
    edge = np.exp(-(((u - 8.6) / 1.15) ** 2))
    hang = ss(9.6, 10.6, u) * ss(13.6, 11.6, u) * ss(0.38, 0.62, state(x, f)[2])  # the hollow under the lip
    face = ss(16.6, 12.0, u)
    foot = np.exp(-(((u - 16.4) / 0.8) ** 2))
    d = at - np.array([4.0, -21.0, 4.0])
    az = np.arctan2(d[:, 0], d[:, 1]) - math.atan2(SUN[0], SUN[1])
    near = np.exp(-((az / 0.34) ** 2))
    body = 0.80 + 0.95 * face * np.clip(at[:, 2] / 42.0, 0, 1.2) ** 1.2 + 1.05 * face * np.clip(run, -0.72, 1.2)
    body = body * (1 - 0.55 * hang) * (1 - 0.40 * foot)
    burn = (crest * 2.2 + edge * 2.4) * (1 + 0.9 * near)
    lum = body + burn
    w = on
    return (
        1 + (np.maximum(lum, 0.10) - 1) * w,
        np.clip((crest * 0.75 + edge * 0.45 + 0.18 * face * np.clip(run, 0, 1)) * (1 + 0.2 * near), 0, 1) * w,
        w,
    )
