from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import Final

from common.kinds import F64, Floats, Ints, Row

import numpy as np

CUTS: Final[dict[str, tuple[int, int]]] = {"A": (924, 957), "B": (958, 979), "D": (980, 1013)}
ASP: Final[float] = 1920 / 804.0
SW: Final[float] = 36.0

def ss(a: float | F64, b: float | F64, x: float | Floats) -> F64:
    u = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)

def sss(a: float, b: float, x: float | Floats) -> F64:
    u = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)

def surge(f: float | F64, hits: Sequence[float], tau: float = 4.2, w: Sequence[float] | None = None) -> F64:
    """0..1 in steps: every hit pushes, then the push dies away"""
    out = np.zeros(np.shape(f))
    for a, h in zip(w or [1.0 / len(hits)] * len(hits), hits, strict=True):
        out = out + a * (1 - np.exp(-np.maximum(0.0, np.asarray(f, float) - h + 1.0) / tau))
    return out

def aim(pos: Row, anchor: Row, lens: float, nx: float, ny: float, roll: float = 0.0, asp: float = ASP) -> F64:
    """world matrix (4x4, camera looks along -Z) that shows `anchor` at the picture position nx,ny (-1..1), horizon
    level before roll (degrees); asp: width of the picture in heights"""
    d = np.array(anchor, float) - np.array(pos, float)
    az = math.atan2(d[1], d[0])
    el = math.atan2(d[2], math.hypot(d[0], d[1]))
    tx = nx * SW / 2 / lens
    ty = ny * SW / 2 / asp / lens
    n = math.sqrt(1 + tx * tx + ty * ty)
    p = math.asin(max(-1, min(1, math.sin(el) * n / math.hypot(1, ty)))) - math.atan2(ty, 1)
    w = az + math.atan2(tx, math.cos(p) - ty * math.sin(p))
    cw, sw, cp, sp = math.cos(w), math.sin(w), math.cos(p), math.sin(p)
    fwd = np.array([cw * cp, sw * cp, sp])
    right = np.array([sw, -cw, 0.0])
    up = np.cross(right, fwd)
    r = math.radians(roll)
    rs, u = right * math.cos(r) + up * math.sin(r), up * math.cos(r) - right * math.sin(r)
    ms = np.eye(4)
    ms[:3, 0], ms[:3, 1], ms[:3, 2], ms[:3, 3] = rs, u, -fwd, pos
    return ms

# Gerstner waves of the sea she stands on: amplitude, length, direction, phase
COMPS: Final[list[tuple[float, float, float, float]]] = [
    (0.62, 38, -94, 0.3),
    (0.40, 24, -72, 1.9),
    (0.26, 15, -116, 4.0),
    (0.15, 8.6, -80, 2.2),
    (0.09, 5.1, -128, 5.0),
    (0.055, 3.0, -62, 0.7),
    (0.035, 1.9, -104, 3.3),
]

def swell(x: float, y: float, f: float | Floats | Ints) -> F64:
    return sum(
        (
            a
            * np.cos(
                2 * np.pi / length * (math.cos(math.radians(d)) * x + math.sin(math.radians(d)) * y)
                - math.sqrt(9.81 * 2 * np.pi / length) * np.asarray(f, float) / 24.0
                + p
            )
            for a, length, d, p in COMPS
        ),
        np.zeros(()),
    )

def ride(x: float, y: float, z: float, f: float) -> float:
    # the lens never dips under
    return max(z, float(np.mean(swell(x, y, f + np.arange(-6, 7))) + 0.35 * float(swell(x, y, f))) * 0.75 + 0.62)

# ---------------------------------------------------------------- A
HA: Final[float] = 66.0
SUN_A: Final[tuple[float, float, float]] = (-0.30, 0.88, 0.40)
SLOPE: Final[float] = 0.40

def grow_a(f: float | F64) -> F64:
    return 0.45 * ss(916, 962, f) + 0.55 * surge(f, (924, 935.25, 946.5), 5.0, (0.40, 0.30, 0.30))

def sig_a(xs: F64, f: float | F64) -> F64:
    return (
        0.36
        + 0.36 * grow_a(f)
        + (0.10 + 0.10 * grow_a(f)) * np.exp(-(((xs - 62) / 70) ** 2))
        - 0.20 * np.exp(-(((xs + 170) / 130) ** 2))
        + 0.03 * np.sin(xs / 31 + 0.8)
    )

def hs_a(xs: F64, f: float | F64) -> F64:
    return (
        (0.70 + 0.32 * grow_a(f))
        * (1 + 0.08 * np.sin(xs / 52 + 1.1) + 0.045 * np.sin(xs / 23 + f * 0.02) + 0.03 * np.sin(xs / 11.3 - f * 0.03))
        * (1 - 0.30 * ss(60, 260, -xs - 20))
    )

def yc_a(xs: F64, f: float | F64) -> F64:
    # far on the left, over our heads on the right
    return (
        112
        - 26 * grow_a(f)
        - 6 * (f - 924) / 33.0
        - SLOPE * xs
        + 26 * ss(60, 230, xs)
        + 5.0 * np.sin(xs / 57.0 + 0.4)
        + 2.2 * np.sin(xs / 19.0)
    )

def cam_a(f: float) -> tuple[F64, float]:
    u = (f - 924) / 33.0
    e = u * u * (1.6 - 0.6 * u)
    d = 8.2 + 15.5 * e
    lens = 15.5 + 1.2 * e
    x = 2.4 + 4.2 * e
    z = 0.50 + 0.95 * e
    hit = sum(math.exp(-(f - h) / 3.0) * (f >= h) for h in (924, 935.25, 946.5))
    z = ride(x, -d, z, f)
    m = aim(
        pos=(x, -d, z),
        anchor=(0, 0, 0),
        lens=lens,
        nx=-0.44 + 0.02 * u,
        ny=-0.70 - 0.17 * u + 0.010 * hit * math.sin(f * 1.25),
        roll=2.6 - 3.2 * u + 0.22 * hit * math.sin(f * 1.05),
    )
    return m, lens

# ---------------------------------------------------------------- B
# she comes towards us (-X), the crest runs along X, the lip falls on the right
HB: Final[float] = 40.0
SUN_B: Final[tuple[float, float, float]] = (0.93, 0.26, 0.245)
YB: Final[float] = 0.60 * HB

def sig_b(xs: F64, f: float | F64) -> F64:
    t = (np.asarray(f, float) - 958) / 21.0
    return (
        0.905
        + 0.095 * np.where(t > 0, np.abs(t) ** 1.1, 0.5 * t)
        - (0.33 - 0.11 * t) * ss(50, 190, xs - 30 * t)
        + 0.012 * np.sin(xs / 9.0 + 0.5)
        + 0.010 * np.sin(xs / 4.1)
    )

def hs_b(xs: F64, f: float | F64) -> F64:
    return (1 + 0.035 * np.sin(xs / 24.0 + f * 0.05) + 0.02 * np.sin(xs / 9.7)) * (1 - 0.10 * ss(60, 220, xs))

def yc_b(xs: F64, _f: float | F64) -> F64:
    return YB + 1.6 * np.sin(xs / 33.0 + 0.3) + 10 * ss(70, 240, xs)

def her_b(f: float) -> F64:
    return np.array([-0.66 / 11.25 * (f - 958) - 0.05, 0.0, 0.0])  # .66 m on every beat, like all her walks

def cam_b(f: float) -> tuple[F64, float]:
    u = (f - 958) / 21.0
    e = u * (1.25 - 0.25 * u)
    x = -5.0 - 4.0 * e
    m = aim(
        pos=(x, -0.8 - 0.5 * e, 0.60 + 0.32 * e),
        anchor=(her_b(f)[0], 0, 1.05),
        lens=15.0 - 0.6 * u,
        nx=0.02,
        ny=-0.34 - 0.05 * u,
        roll=-2.2 + 3.4 * u,
    )
    return m, 15.0 - 0.6 * u

# ---------------------------------------------------------------- C

# ---------------------------------------------------------------- D: the stroke and the way through
HD: Final[float] = 64.0
SUN_D: Final[tuple[float, float, float]] = (0.0, 0.945, 0.30)

# The two halves are no mirror images: the left one tears first, stands taller and leans over the gap; the right one
# hangs together a fifth of a beat longer, is lower and falls back
def gap_l(f: float) -> F64:
    return 27.0 * (1 - np.exp(-np.maximum(np.asarray(f, float) - 992.0, 0) / 5.4)) + 0.42 * np.maximum(
        np.asarray(f, float) - 1002.0, 0
    )

def gap_r(f: float) -> F64:
    return 21.0 * (1 - np.exp(-np.maximum(np.asarray(f, float) - 994.3, 0) / 7.6)) + 0.30 * np.maximum(
        np.asarray(f, float) - 1004.0, 0
    )

def gap(f: float, xs: Floats | None = None) -> F64:
    return np.where(np.asarray(xs, float) < 0, gap_l(f), gap_r(f)) if xs is not None else 0.5 * (gap_l(f) + gap_r(f))

def apart(f: float | F64) -> F64:
    return ss(991.5, 1001.0, f)  # how far the two cliffs have become two: before the stroke it is one wall

def sig_d(xs: F64, f: float | F64) -> F64:
    return (
        0.70
        + 0.0016 * (f - 991)
        + 0.004 * np.minimum(np.asarray(f, float) - 991, 0)
        + 0.05 * np.sin(xs / 37.0 + 1.0)
        + 0.03 * np.sin(xs / 15.0)
        + apart(f) * (0.13 * np.exp(-(((xs + 38) / 46.0) ** 2)) - 0.15 * np.exp(-(((xs - 34) / 52.0) ** 2)))
    )

def hs_d(xs: F64, f: float | F64) -> F64:
    return (
        0.97
        + 0.05 * np.sin(xs / 44.0 + 0.6)
        + 0.03 * np.sin(xs / 17.0)
        - 0.16 * ss(80, 240, np.abs(xs))
        + apart(f)
        * (0.13 * ss(4, 46, -xs) * (1 - ss(120, 200, -xs)) - 0.20 * ss(3, 50, xs) * (1 - 0.5 * ss(90, 200, xs)))
    )

def yc_d(xs: F64, f: float | F64) -> F64:
    return (
        58.0
        - 0.10 * (f - 991)
        - 0.75 * np.minimum(np.asarray(f, float) - 991, 0)
        - 16 * (np.abs(xs) / 170.0) ** 2 * 0
        + 22 * ss(60, 230, np.abs(xs)) * -1
        + 2.0 * np.sin(xs / 21.0)
        + apart(f) * (-9.0 * ss(6, 70, -xs) + 15.0 * ss(4, 80, xs))
    )

def cam_d(f: float) -> tuple[F64, float]:
    """holds its breath before the stroke (a slow push towards her back), is thrown back by it, then stands still"""
    pre = min(max((f - 980) / 11.0, 0.0), 1.0)
    u = min(max((f - 991.5) / 15.0, 0.0), 1.0)
    e = 1 - (1 - u) ** 3
    hit = math.exp(-max(0, f - 992) / 3.2) * (f >= 992)
    d = 7.4 - 1.3 * float(ss(0, 1, pre)) + 3.6 * e
    z = 0.60 + 0.45 * e
    ln = 17.5 - 1.0 * e
    return aim(
        pos=(0.16, -d, z),
        anchor=(0.16, 0, 1.0),
        lens=ln,
        nx=0.0,
        ny=-0.50 - 0.03 * u + 0.016 * hit * math.sin(f * 1.4),
        roll=0.5 * hit * math.sin(f * 1.1),
    ), ln

# ---------------------------------------------------------------- for the particle engine
def cut_of(f: int) -> str:
    return next(k for k, (a, b) in CUTS.items() if a <= f <= b)

CAMS: Final[dict[str, Callable[[float], tuple[F64, float]]]] = {"A": cam_a, "B": cam_b, "D": cam_d}

def cam(f: int) -> tuple[F64, float]:
    return CAMS[cut_of(f)](f)
