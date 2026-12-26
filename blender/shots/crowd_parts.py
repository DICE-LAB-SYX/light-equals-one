from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Final, Literal, NamedTuple, Protocol, cast

from blender.shots.crowd_body import Stuff, frame_to
from common.kinds import F32, F64, Floats, Ints, Point, Row
from common.untyped import module

import numpy as np

type Kind = Literal["man", "woman", "old", "child"]
type Hair = Literal["short", "cap", "bun", "long", "wisps"]
type Beard = Literal["full", "long", "stub"]
# distance of points (..., 3) to a surface, negative inside
type Field = Callable[[F64], F64]

class Skin(NamedTuple):
    """A surface: points (n,3) and triangles (m,3)."""

    points: F64
    faces: Ints

class Solid(NamedTuple):
    points: F64
    faces: Ints
    stuff: Stuff

class Shape(NamedTuple):
    """A distance field, the box it lies in and what it is made of."""

    field: Field
    lo: Point
    hi: Point
    stuff: Stuff

def row(*v: float) -> F64:
    return np.array(v, float)

def ln(ps: F64) -> F64:
    return np.sqrt((ps * ps).sum(-1) + 1e-12)

def smin(a: F64, b: F64, k: float) -> F64:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)

def smax(a: F64, b: F64, k: float) -> F64:
    return -smin(-a, -b, k)

def ball(ps: F64, c: Point, r: float) -> F64:
    return ln(ps - row(*c)) - r

def ell(ps: F64, c: Point, r: Point) -> F64:
    q = ps - row(*c)
    rs = row(*r)
    a = ln(q / rs)
    b = ln(q / (rs * rs))
    return a * (a - 1) / b

def cap(ps: F64, a: Point, b: Point, ra: float, rb: float | None = None) -> F64:
    start = row(*a)
    rb = ra if rb is None else rb
    d = row(*b) - start
    t: F64 = np.clip(((ps - start) @ d) / max(d @ d, 1e-9), 0, 1)
    return ln(ps - start - t[..., None] * d) - (ra + (rb - ra) * t)

def chain(ps: F64, pts: Sequence[Point], r: float | Sequence[float], k: float = 0.004) -> F64:
    rs = [r] * len(pts) if isinstance(r, (int, float)) else r
    q = cap(ps, pts[0], pts[1], rs[0], rs[1])
    for i in range(1, len(pts) - 1):
        q = smin(q, cap(ps, pts[i], pts[i + 1], rs[i], rs[i + 1]), k)
    return q

def wob(ps: F64, f: float, seed: int = 0) -> F64:
    """cheap band-limited noise about -1..1"""
    r = np.random.default_rng(seed)
    o: F64 = np.zeros(ps.shape[:-1])
    for _ in range(9):
        k = r.normal(size=3)
        k = k / np.linalg.norm(k) * f * r.uniform(0.6, 1.5)
        o = o + np.sin(ps @ k + r.uniform(0, 6.28))
    return o / 4.2

class _Measure(Protocol):
    def marching_cubes(self, volume: F32, level: float) -> tuple[F32, Ints, F32, F32]: ...

def mesh(fn: Field, lo: Point, hi: Point, res: float, fix: int = 2) -> Skin:
    """surface of a distance field, its triangles look outwards"""
    low = row(*lo)
    n = np.maximum(4, np.ceil((row(*hi) - low) / res).astype(int) + 1)
    ax: list[F64] = [low[i] + res * np.arange(n[i]) for i in range(3)]
    gs: F64 = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    ds = fn(gs)
    ds = np.pad(ds, 1, constant_values=res)
    v0, f, _normals, _values = cast(_Measure, module("skimage.measure")).marching_cubes(ds.astype(np.float32), 0.0)
    v: F64 = low + (v0 - 1) * res
    for _ in range(fix):
        e = res * 0.25
        g = np.stack(
            [
                fn(v + row(e, 0, 0)) - fn(v - row(e, 0, 0)),
                fn(v + row(0, e, 0)) - fn(v - row(0, e, 0)),
                fn(v + row(0, 0, e)) - fn(v - row(0, 0, e)),
            ],
            -1,
        ) / (2 * e)
        d = fn(v)
        v = v - g * (np.clip(d, -res * 0.5, res * 0.5) / np.maximum((g * g).sum(-1), 0.25))[:, None]
    a = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    c = v[f].mean(1)
    o = fn(c + a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12) * res * 0.3) - fn(c)
    if (o * np.linalg.norm(a, axis=1)).sum() < 0:
        f = f[:, ::-1]
    ok = np.linalg.norm(a, axis=1) > 1e-3 * res * res
    f = f[ok]
    u, i = np.unique(f, return_inverse=True)
    return Skin(v[u], i.reshape(-1, 3))

# ---------------------------------------------------------------- heads
@dataclass(frozen=True, slots=True)
class Features:
    jaw: float
    lips: float
    nose: float
    brow: float
    cheek: float
    eyes: float  # how much higher the eyes sit, metres

FEATURES: Final[dict[Kind, Features]] = {
    "man": Features(jaw=1.0, lips=1.0, nose=1.0, brow=1.0, cheek=1.0, eyes=0),
    "woman": Features(jaw=0.84, lips=1.0, nose=0.82, brow=0.55, cheek=1.0, eyes=0.001),
    "old": Features(jaw=0.95, lips=0.8, nose=1.12, brow=1.1, cheek=0.85, eyes=-0.001),
    "child": Features(jaw=0.66, lips=0.70, nose=0.62, brow=0.30, cheek=1.25, eyes=-0.004),
}

def head_field(kind: Kind) -> tuple[Field, Field]:
    """the skin of a head, and what is painted on its points: brows 1, lips .6, red cheeks and nose below"""
    q = FEATURES[kind]
    j, lp, nz, br, ck, ey = q.jaw, q.lips, q.nose, q.brow, q.cheek, q.eyes

    def skin(ps: F64) -> F64:
        x = ps.copy()
        x[..., 0] = np.abs(x[..., 0])
        d = ell(ps, (0, 0.018, 0.032), (0.0735, 0.090, 0.084))
        d = smin(d, ell(ps, (0, -0.022, -0.030), (0.056 * (0.5 + 0.5 * j), 0.064, 0.080)), 0.030)
        d = smin(d, cap(x, (0.047 * j, 0.008, -0.048), (0.0, -0.064, -0.099), 0.019, 0.019 * j), 0.022)
        d = smin(d, ball(ps, (0, -0.077, -0.095), 0.018 * (0.55 + 0.45 * j)), 0.016)
        d = smin(d, ball(x, (0.0405, -0.0535, -0.014), 0.0205 * ck), 0.024)
        d = smin(d, cap(x, (0.0, -0.080, 0.027 + ey), (0.043, -0.068, 0.027 + ey), 0.0125 * (0.7 + 0.3 * br)), 0.016)
        d = smax(d, -ball(x, (0.0315, -0.101, 0.006 + ey), 0.0235), 0.014)
        d = smin(
            a=d,
            b=smax(
                a=ball(x, (0.0305, -0.0715, 0.0055 + ey), 0.0142),
                b=-(x[..., 2] - (0.0066 + ey) - 0.10 * (x[..., 1] + 0.08)),
                k=0.003,
            ),
            k=0.004,
        )
        if kind == "old":
            d = smin(
                a=d,
                b=smax(ball(x, (0.0305, -0.0700, 0.003 + ey), 0.0145), x[..., 2] - (0.0 - 0.004 + ey), 0.003),
                k=0.006,
            )
        else:
            d = smin(d, smax(ball(x, (0.0305, -0.0708, 0.0045 + ey), 0.0138), x[..., 2] - (-0.0034 + ey), 0.003), 0.006)
        d = smin(
            a=d,
            b=cap(
                ps=ps,
                a=(0, -0.082, 0.020),
                b=(0, -0.0915 - 0.0165 * nz, -0.020 - 0.003 * nz),
                ra=0.0068,
                rb=0.0095 * (0.6 + 0.4 * nz),
            ),
            k=0.010,
        )
        d = smin(d, ball(x, (0.0095 * (0.7 + 0.3 * nz), -0.0905, -0.0245), 0.0082 * (0.6 + 0.4 * nz)), 0.006)
        d = smax(d, -cap(x, (0.0055, -0.101, -0.034), (0.008, -0.090, -0.024), 0.0022), 0.003)
        d = smin(
            a=d,
            b=chain(
                ps=x,
                pts=[(0, -0.0898, -0.0512), (0.009, -0.0880, -0.0520), (0.019, -0.0800, -0.0548)],
                r=[0.0044 * lp, 0.0038 * lp, 0.0022 * lp],
            ),
            k=0.006,
        )
        d = smin(
            a=d,
            b=chain(
                ps=x,
                pts=[(0, -0.0872, -0.0600), (0.010, -0.0850, -0.0592), (0.018, -0.0792, -0.0565)],
                r=[0.0052 * lp, 0.0043 * lp, 0.0022 * lp],
            ),
            k=0.006,
        )
        d = smax(
            a=d,
            b=-chain(
                ps=x,
                pts=[(0, -0.0975, -0.0560), (0.012, -0.0940, -0.0562), (0.023, -0.0840, -0.0565)],
                r=[0.0016, 0.0014, 0.0010],
            ),
            k=0.0025,
        )
        d = smin(
            a=d,
            b=smax(
                a=ell(x, (0.0735, 0.012, -0.004), (0.0085, 0.018, 0.027)),
                b=-ell(x, (0.0815, 0.006, -0.002), (0.007, 0.010, 0.016)),
                k=0.005,
            ),
            k=0.006,
        )
        if kind == "old":
            d = smax(
                a=d,
                b=-chain(x, [(0.017, -0.088, -0.027), (0.031, -0.075, -0.047), (0.032, -0.066, -0.066)], 0.0034),
                k=0.008,
            )
            d = smax(d, -ell(x, (0.055, -0.052, -0.048), (0.014, 0.020, 0.020)), 0.014)
            d = d + 0.0008 * np.sin(ps[..., 2] * 620) * np.exp(-(((ps[..., 2] - 0.062) / 0.018) ** 2)) * (
                ps[..., 1] < -0.03
            )
        d = smin(
            a=d,
            b=cap(
                ps=ps,
                a=(0, 0.020, -0.060),
                b=(0, 0.032, -0.215),
                ra=0.050 if kind in ("man", "old") else 0.043,
                rb=0.056 if kind in ("man", "old") else 0.048,
            ),
            k=0.020,
        )
        if kind in ("man", "old"):
            d = smin(d, cap(x, (0.030, 0.02, -0.09), (0.015, -0.002, -0.168), 0.012), 0.014)
        return d

    def paint(vs: F64) -> F64:
        x = np.abs(vs[:, 0])
        y, z = vs[:, 1], vs[:, 2]
        f = y < -0.045
        lips = np.exp(-(((z + 0.056) / 0.0085) ** 2) * 1.0 - (x / 0.019) ** 4) * (y < -0.074)
        brow = (
            np.exp(-(((z - (0.0315 + ey + 0.10 * (x - 0.020) - 3.2 * (x - 0.020) ** 2)) / 0.0040) ** 2))
            * (x > 0.010)
            * (x < 0.052)
            * f
        )
        cheek = np.exp(-((x - 0.040) ** 2 + (z + 0.022) ** 2) / 0.018**2) * f
        nose = np.exp(-(x * x + (z + 0.022) ** 2) / 0.012**2) * (y < -0.095)
        return np.clip(0.33 * np.clip(cheek + 0.8 * nose, 0, 1) + np.where(lips > 0.35, 0.62, 0), 0, 0.66) * (
            brow < 0.45
        ) + 1.0 * (brow >= 0.45)

    return skin, paint

def strands(ps: F64, axis: Literal["top", "front"], f: float, seed: int, amp: float) -> F64:
    """locks: waves across the flow direction, little change along it"""
    u = np.arctan2(ps[..., 0], -(ps[..., 1] - 0.02) if axis != "front" else -(ps[..., 1] - 0.05))
    return (
        amp
        * (
            np.sin(u * f + 2.2 * np.sin(ps[..., 2] * 21 + seed))
            + 0.55 * np.sin(u * f * 2.3 + ps[..., 2] * 33 + 1.7 * seed)
            + 0.35 * np.sin(u * f * 4.1 - ps[..., 2] * 52)
        )
        / 1.6
    )

# how thick the hair lies on the head, how high its line runs over the forehead
HAIR: Final[dict[Hair, tuple[float, float]]] = {
    "short": (0.007, 0.058),
    "cap": (0.0065, 0.054),
    "bun": (0.007, 0.062),
    "long": (0.009, 0.060),
    "wisps": (0.006, 0.072),
}

def hair_field(style: Hair) -> Field:
    g, high = HAIR[style]

    def f(ps: F64) -> F64:
        x = ps.copy()
        x[..., 0] = np.abs(x[..., 0])
        d = ell(ps, (0, 0.020, 0.034), (0.0735 + g, 0.092 + g, 0.086 + g)) - strands(ps, "top", 19, 3, 0.0022)
        line = high + 0.0045 * np.sin(ps[..., 0] * 150 + 1.0) + 0.0035 * np.sin(ps[..., 0] * 340)
        # forehead and face stay free
        front = smin(
            a=line - 0.9 * np.maximum(x[..., 0] - 0.040, 0) - ps[..., 2],
            b=-(ps[..., 1] + 0.014 + 0.35 * np.maximum(x[..., 0] - 0.060, 0)),
            k=0.010,
        )
        d = smax(d, front, 0.006)
        low = -0.052 if style in ("short", "cap", "wisps") else -0.075
        d = smax(d, low - ps[..., 2] - 0.25 * ps[..., 1], 0.008)
        if style == "bun":
            d = smin(
                a=d,
                b=ell(ps, (0, 0.108, 0.040), (0.042, 0.036, 0.040))
                - 0.0024 * np.sin(np.arctan2(ps[..., 0], ps[..., 2] - 0.04) * 7 + ps[..., 1] * 90),
                k=0.008,
            )
            ring = ln(np.stack([ps[..., 0], ps[..., 2] - 0.040], -1)) - 0.030
            d = smin(
                a=d,
                b=ln(np.stack([ring, ps[..., 1] - 0.086], -1)) - 0.007,
                k=0.004,
            )
        if style == "long":
            d = smin(
                a=d,
                b=smax(
                    a=ell(ps, (0, 0.045, -0.070), (0.080, 0.062, 0.130)) - strands(ps, "top", 17, 5, 0.0032),
                    b=-(ps[..., 1] - 0.0),
                    k=0.012,
                ),
                k=0.018,
            )
        return d

    return f

# how long a beard is, how deep its locks are
BEARD: Final[dict[Beard, tuple[float, float]]] = {
    "full": (0.045, 0.0034),
    "long": (0.095, 0.0046),
    "stub": (0.012, 0.0022),
}

def beard_field(style: Beard) -> Field:
    ls, lock = BEARD[style]

    def f(ps: F64) -> F64:
        x = ps.copy()
        x[..., 0] = np.abs(x[..., 0])
        d = (
            ell(ps, (0, -0.050, -0.084), (0.050, 0.040, 0.040))
            if style != "stub"
            else ell(ps, (0, -0.048, -0.084 - ls * 0.35), (0.050, 0.040, 0.040 + ls * 0.55))
        )
        d = smin(d, cap(x, (0.056, -0.004, -0.020), (0.036, -0.056, -0.080), 0.013, 0.022), 0.018)
        d = smin(d, ball(ps, (0, -0.077, -0.090), 0.0235), 0.012)
        d = (
            smin(d, cap(ps, (0, -0.070, -0.108), (0, -0.078, -0.112 - ls), 0.024, 0.008), 0.022)
            if style != "long"
            else smin(
                a=d,
                b=chain(
                    ps=ps,
                    pts=[
                        (0, -0.070, -0.104),
                        (0.002, -0.082, -0.140),
                        (-0.003, -0.084, -0.180),
                        (0.004, -0.074, -0.222),
                    ],
                    r=[0.0350, 0.0280, 0.0180, 0.0050],
                    k=0.010,
                ),
                k=0.022,
            )
        )
        if style != "stub":
            # side locks, a little shorter than the middle
            d = smin(
                a=d,
                b=chain(
                    ps=x,
                    pts=[
                        (0.022, -0.066, -0.104),
                        (0.026, -0.070, -0.128 - ls * 0.35),
                        (0.016, -0.066, -0.140 - ls * 0.62),
                    ],
                    r=[0.0200, 0.0140, 0.0045],
                    k=0.008,
                ),
                k=0.010,
            )
        d = smin(
            a=d,
            b=chain(
                ps=x,
                pts=[(0.002, -0.097, -0.0445), (0.018, -0.090, -0.0475), (0.030, -0.074, -0.064)],
                r=[0.0052, 0.0060, 0.0065],
            ),
            k=0.006,
        )
        d = smax(d, -ell(ps, (0, -0.100, -0.0565), (0.0205, 0.020, 0.0062)), 0.003)
        return d - (strands(ps, "front", 13, 5, lock) * 0.75 + strands(ps, "front", 29, 9, lock * 0.45)) * np.clip(
            (-0.03 - ps[..., 2]) / 0.03, 0, 1
        )

    return f

# ---------------------------------------------------------------- hands
# the staff runs along z through the origin (radius .0145), the wrist lies towards +y
def grip_field(side: int = 1, r: float = 0.0145) -> Field:
    """closed hand; side +1: the back of the hand looks to +x"""

    def f(ps: F64) -> F64:
        x = ps.copy()
        x[..., 0] *= side
        d = ell(x, (0.024, 0.030, 0.000), (0.0165, 0.036, 0.043))
        d = smin(d, cap(x, (0.020, 0.050, -0.004), (0.012, 0.088, -0.020), 0.0255, 0.0245), 0.020)
        for j in range(4):
            z = 0.0315 - 0.0205 * j
            r_ = r + 0.0085 - 0.0004 * j
            a = (
                np.array([1.05, 0.35, -0.55, -1.45, -2.35, -3.15])
                if j < 3
                else np.array([1.0, 0.35, -0.5, -1.3, -2.1, -2.8])
            )
            c = [
                (
                    math.cos(t + 0.35) * (r_ + (0.004 if i == 1 else 0)),
                    math.sin(t + 0.35) * (r_ + (0.003 if i == 1 else 0)),
                    z - 0.0015 * i,
                )
                for i, t in enumerate(a)
            ]
            d = smin(d, chain(x, c, [0.0105, 0.0108, 0.0100, 0.0094, 0.0086, 0.0074]), 0.0035)
        d = smin(
            a=d,
            b=chain(
                ps=x,
                pts=[(0.026, 0.034, 0.020), (0.014, 0.014, 0.046), (-0.006, -0.010, 0.046), (-0.018, -0.018, 0.040)],
                r=[0.0135, 0.0120, 0.0105, 0.0085],
            ),
            k=0.006,
        )
        return d

    return f

def rest_field(side: int = 1) -> Field:
    """a hand that hangs or holds cloth: +z runs from the finger tips to the wrist, palm towards -x*side"""

    def f(ps: F64) -> F64:
        x = ps.copy()
        x[..., 0] *= side
        d = smin(
            a=ell(x, (0, 0.002, -0.045), (0.0145, 0.040, 0.046)),
            b=cap(x, (0, 0.0, -0.010), (0, 0, 0.045), 0.024, 0.0245),
            k=0.022,
        )
        for j, y in enumerate((-0.030, -0.010, 0.010, 0.029)):
            ls = (0.070, 0.080, 0.076, 0.060)[j]
            d = smin(
                a=d,
                b=chain(
                    ps=x,
                    pts=[
                        (0.002, y, -0.078),
                        (-0.004, y * 1.04, -0.078 - ls * 0.48),
                        (-0.020, y * 1.02, -0.078 - ls * 0.80),
                        (-0.033, y, -0.078 - ls * 0.93),
                    ],
                    r=[0.0100, 0.0092, 0.0084, 0.0072],
                ),
                k=0.004,
            )
        d = smin(
            a=d,
            b=chain(
                ps=x,
                pts=[(-0.002, -0.030, -0.020), (-0.012, -0.050, -0.050), (-0.020, -0.052, -0.078)],
                r=[0.0145, 0.0115, 0.0085],
            ),
            k=0.010,
        )
        return d

    return f

# ---------------------------------------------------------------- boots, legs
def boot_field() -> Field:
    def f(ps: F64) -> F64:
        x = ps
        d = smin(
            a=ell(x, (0, -0.075, -0.040), (0.040, 0.095, 0.034)),
            b=ell(x, (0, 0.022, -0.036), (0.034, 0.046, 0.040)),
            k=0.030,
        )
        d = smin(d, cap(x, (0, 0.006, -0.02), (0, 0.012, 0.13), 0.041, 0.049), 0.028)
        d = smin(d, ell(x, (0, -0.120, -0.046), (0.037, 0.048, 0.026)), 0.015)
        d = smax(d, -(x[..., 2] + 0.068), 0.004)
        so = smax(ell(x, (0, -0.055, -0.066), (0.045, 0.128, 0.060)), np.abs(x[..., 2] + 0.071) - 0.009, 0.003)
        d = smin(d, so, 0.002)
        d = (
            d
            - 0.0016 * np.sin(x[..., 2] * 190 + 3 * np.sin(x[..., 1] * 30)) * np.clip((x[..., 2] - 0.0) / 0.04, 0, 1)
            - 0.0011 * wob(x, 95, 3)
        )
        cuff = np.abs(ln(x[..., :2] - row(0, 0.012)) - 0.051 - 0.003) - 0.0045
        return smin(d, smax(cuff, np.abs(x[..., 2] - 0.125) - 0.012, 0.004), 0.003)

    return f

def shin_field(length: float) -> Field:
    """leg wrapped in linen bands, from the knee (0,0,0) down to -length"""

    def f(ps: F64) -> F64:
        t = np.clip(-ps[..., 2] / length, 0, 1)
        r = 0.056 - 0.012 * t + 0.010 * np.sin(math.pi * np.clip(t * 1.6, 0, 1))
        a = np.arctan2(ps[..., 1], ps[..., 0])
        band = 0.0020 * np.abs(np.sin((ps[..., 2] * 17 + a / (2 * math.pi)) * math.pi)) ** 0.5
        return smax(
            a=(ln(ps[..., :2]) - r - band) * 0.8,
            b=np.abs(ps[..., 2] + length / 2) - length / 2,
            k=0.004,
        )

    return f

# ---------------------------------------------------------------- things people carry
def pack_parts() -> list[Shape]:
    """a sack and a rolled blanket on the back; frame of the chest, back is +y"""

    def sack(ps: F64) -> F64:
        return (
            smax(
                a=np.linalg.norm(np.abs((ps - row(0, 0.105, -0.070)) / row(0.150, 0.098, 0.185)) ** 2.6 + 1e-9, axis=-1)
                ** (1 / 1.3)
                * 0.10
                - 0.10,
                b=np.full(ps.shape[:-1], -1.0),
                k=0.001,
            )
            * 0.9
            + 0.0035 * wob(ps, 26, 7)
            - 0.004
            * np.abs(np.sin(ps[..., 0] * 38 + 1.5 * np.sin(ps[..., 2] * 13)))
            * np.clip((ps[..., 2] - 0.0) / 0.1, 0, 1)
        )

    def roll(ps: F64) -> F64:
        q = ps - row(0, 0.120, 0.155)
        r = ln(q[..., 1:])
        a = np.arctan2(q[..., 2], q[..., 1])
        return smax(
            a=r
            - 0.066
            - 0.0030 * np.sin(a * 2 + q[..., 0] * 20)
            + 0.012 * np.exp(-(((np.abs(q[..., 0]) - 0.105) / 0.010) ** 2)),
            b=np.abs(q[..., 0]) - 0.215,
            k=0.012,
        )

    def rope(ps: F64) -> F64:
        d = 1e9 * np.ones(ps.shape[:-1])
        for x in (-0.105, 0.105):
            q = ps - row(0, 0.120, 0.155)
            d = np.minimum(d, ln(np.stack([ln(q[..., 1:]) - 0.060, q[..., 0] - x], -1)) - 0.0068)
        return d

    return [
        Shape(sack, (-0.19, -0.01, -0.29), (0.19, 0.23, 0.14), Stuff.SACK),
        Shape(roll, (-0.24, 0.03, 0.07), (0.24, 0.21, 0.24), Stuff.SACK),
        Shape(rope, (-0.13, 0.03, 0.07), (0.13, 0.21, 0.24), Stuff.ROPE),
    ]

def basket_parts() -> list[Shape]:
    def f(ps: F64) -> F64:
        r = ln(ps[..., :2] * row(1.0, 1.25))
        w = 0.0035 * np.sin(np.arctan2(ps[..., 1], ps[..., 0]) * 20) * np.sign(np.sin(ps[..., 2] * 210))
        return smax(np.abs(r - (0.118 + 0.18 * ps[..., 2]) - w) - 0.006, np.abs(ps[..., 2]) - 0.070, 0.004)

    def h(ps: F64) -> F64:
        ring = ln(np.stack([ln(np.stack([ps[..., 0], ps[..., 2] - 0.05], -1)) - 0.118, ps[..., 1]], -1)) - 0.0085
        return np.maximum(ring, 0.04 - ps[..., 2])

    def bread(ps: F64) -> F64:
        return smin(
            a=ell(ps, (-0.03, 0, 0.055), (0.060, 0.050, 0.036)),
            b=ell(ps, (0.050, 0.018, 0.050), (0.052, 0.046, 0.036)),
            k=0.006,
        ) + 0.002 * wob(ps, 60, 2)

    return [
        Shape(f, (-0.16, -0.14, -0.08), (0.16, 0.14, 0.08), Stuff.STRAW),
        Shape(h, (-0.14, -0.02, 0.03), (0.14, 0.02, 0.19), Stuff.STRAW),
        Shape(bread, (-0.12, -0.08, 0.0), (0.12, 0.08, 0.11), Stuff.SACK),
    ]

def hat_mesh(lod: int) -> Solid:
    """a wide hat of split bamboo, shallow and round-shouldered"""
    n = (72, 30, 14, 9)[lod]
    r = (
        np.array([0.0, 0.02, 0.06, 0.11, 0.16, 0.205, 0.238, 0.247])[:: (1, 1, 2, 3)[lod]]
        if lod
        else np.linspace(0, 0.247, 26)
    )
    r = np.r_[r[:-1], 0.247]
    z = 0.118 * (1 - (r / 0.247) ** 1.18) - 0.012
    up = [(max(a, 1e-4), b) for a, b in zip(r, z)]
    pr = (
        up
        + [(0.250, -0.017), (0.244, -0.021)]
        + [(max(a - 0.002, 1e-4), b - 0.009) for a, b in zip(r[::-1][1:], z[::-1][1:])]
    )
    v, f = lathe(pr, n)
    if lod < 2:
        a = np.arctan2(v[:, 1], v[:, 0])
        q = np.hypot(v[:, 0], v[:, 1])
        v[:, 2] += 0.0024 * np.sin(a * (n / 2.4 if lod else 24)) * np.clip(q / 0.08, 0, 1) + (
            0.0011 * np.sin(q * 245) if lod == 0 else 0
        )
    return Solid(v, f[:, ::-1], Stuff.STRAW)

def cane_parts(length: float) -> list[Shape]:
    def f(ps: F64) -> F64:
        t = ps[..., 2]
        q = ps - np.stack([0.008 * np.sin(t * 7 + 1), 0.006 * np.sin(t * 11), 0 * t], -1)
        d = cap(q, (0, 0, 0.0), (0, 0, length), 0.0105, 0.0140)
        return smin(d, ell(q, (0, -0.006, length), (0.019, 0.030, 0.020)), 0.012) + 0.0012 * wob(ps, 120, 5)

    return [Shape(f, (-0.05, -0.06, -0.02), (0.05, 0.05, length + 0.05), Stuff.WOOD)]

# ---------------------------------------------------------------- the lamp
# a tall lantern of oiled paper / thin alabaster on a staff
def lathe(prof: Sequence[tuple[float, float]], n: int) -> Skin:
    """prof [(r,z)...] turned round z"""
    a = 2 * np.pi * np.arange(n) / n
    vs = np.concatenate([np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z_)], 1) for r, z_ in prof])
    i = np.arange(len(prof) - 1)[:, None] * n + np.arange(n)[None]
    j = np.arange(len(prof) - 1)[:, None] * n + (np.arange(n)[None] + 1) % n
    fs = np.concatenate([np.stack([i, j, j + n], -1).reshape(-1, 3), np.stack([i, j + n, i + n], -1).reshape(-1, 3)])
    return Skin(vs, fs)

def lamp(z0: float, z1: float, lod: int = 0, w: float = 0.0275) -> list[Solid]:
    """z0 z1: lower and upper end of the light above the foot of the staff. The light is a slim
    tube, a little fuller in the middle, held by a wooden cup and a copper cap with a ring"""
    n = (20, 12, 6, 4)[lod]
    ls = z1 - z0
    o: list[Solid] = []
    k = (17, 7, 3, 2)[lod]
    t = np.linspace(0, 1, k)
    light = lathe([(w * (0.90 + 0.13 * math.sin(math.pi * q) ** 0.7), z0 + ls * q) for q in t], n)
    o.append(Solid(*light, Stuff.PAPER))
    if lod == 0:
        for q in (0.0, 0.333, 0.667, 1.0):
            r = w * (0.90 + 0.13 * math.sin(math.pi * q) ** 0.7) + 0.0010
            o.append(
                Solid(
                    *lathe(
                        prof=[
                            (r - 0.001, z0 + ls * q - 0.0042),
                            (r + 0.0018, z0 + ls * q - 0.0030),
                            (r + 0.0018, z0 + ls * q + 0.0030),
                            (r - 0.001, z0 + ls * q + 0.0042),
                        ],
                        n=n,
                    ),
                    Stuff.WOOD,
                )
            )
        for q in range(4):
            a = math.pi / 4 + q * math.pi / 2
            ps = [
                (w * (0.90 + 0.13 * math.sin(math.pi * u) ** 0.7) + 0.0012, z0 + ls * u) for u in np.linspace(0, 1, 9)
            ]
            vs = np.concatenate(
                [
                    [(r * math.cos(a) - s * math.sin(a), r * math.sin(a) + s * math.cos(a), z)]
                    for r, z in ps
                    for s in (-0.0016, 0.0016)
                ]
            )
            fs = np.concatenate([[(2 * i, 2 * i + 1, 2 * i + 3), (2 * i, 2 * i + 3, 2 * i + 2)] for i in range(8)])
            o.append(Solid(vs, fs, Stuff.WOOD))
        o.append(
            Solid(
                *lathe(
                    prof=[
                        (0.0, z1 + 0.030),
                        (0.0060, z1 + 0.028),
                        (0.0115, z1 + 0.016),
                        (0.0200, z1 + 0.010),
                        (w * 1.10, z1 + 0.006),
                        (w * 1.14, z1 + 0.000),
                        (w * 1.10, z1 - 0.007),
                        (w * 0.95, z1 - 0.008),
                    ],
                    n=n,
                ),
                Stuff.METAL,
            )
        )
        a = np.linspace(0, 2 * np.pi, 15)
        ring = np.stack([0.0125 * np.cos(a), 0 * a, z1 + 0.0395 + 0.0125 * np.sin(a)], 1)
        o.append(tube(ring, 0.0026, 6, Stuff.METAL))
        o.append(
            Solid(
                *lathe(
                    prof=[
                        (w * 0.95, z0 + 0.010),
                        (w * 1.13, z0 + 0.009),
                        (w * 1.16, z0 - 0.002),
                        (w * 1.06, z0 - 0.014),
                        (0.0200, z0 - 0.030),
                        (0.0172, z0 - 0.055),
                        (0.0195, z0 - 0.060),
                        (0.0195, z0 - 0.072),
                        (0.0168, z0 - 0.078),
                    ],
                    n=n,
                ),
                Stuff.METAL,
            )
        )
        cord = lathe([(0.0168 + 0.0018 * (i % 2), z0 - 0.080 - 0.0052 * i) for i in range(12)], 10)
        o.append(Solid(*cord, Stuff.ROPE))
    elif lod == 1:
        o.append(Solid(*lathe([(0.0, z1 + 0.022), (w * 1.12, z1 + 0.006), (w * 1.12, z1 - 0.006)], n), Stuff.METAL))
        o.append(
            Solid(
                *lathe([(w * 1.14, z0 + 0.008), (w * 1.12, z0 - 0.010), (0.0195, z0 - 0.034), (0.0195, z0 - 0.075)], n),
                Stuff.METAL,
            )
        )
    elif lod == 2:
        o.append(Solid(*lathe([(0.0, z1 + 0.022), (w * 1.10, z1 + 0.004)], n), Stuff.METAL))
        o.append(Solid(*lathe([(w * 1.10, z0 + 0.004), (0.017, z0 - 0.050)], n), Stuff.METAL))
    return o

def tube(ps: F64, r: float | Floats, w: int = 8, stuff: Stuff = Stuff.WOOD) -> Solid:
    ts: F64 = np.gradient(ps, axis=0)
    rr = np.full(len(ps), r) if isinstance(r, (int, float)) else r
    a = 2 * np.pi * np.arange(w) / w
    vs: list[F64] = []
    h: Row = (0, 1, 0.3)
    for p, t, q in zip(ps, ts, rr):
        f_ = frame_to(t, h)
        h = f_[:, 1]
        vs.append(p + (np.stack([np.cos(a) * q, np.sin(a) * q, 0 * a], 1)) @ f_.T)
    n = len(ps)
    i = np.arange(n - 1)[:, None] * w + np.arange(w)[None]
    j = np.arange(n - 1)[:, None] * w + (np.arange(w)[None] + 1) % w
    fs = np.concatenate([np.stack([i, j, j + w], -1).reshape(-1, 3), np.stack([i, j + w, i + w], -1).reshape(-1, 3)])
    return Solid(np.concatenate(vs), fs, stuff)
