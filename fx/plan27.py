from __future__ import annotations

from collections.abc import Callable
import math
from typing import Final

from common.kinds import F64, Row
from fx import plan11
from fx.plan11 import ss

import numpy as np

CUTS: Final[dict[str, tuple[int, int]]] = {"T": (2465, 2475), "W": (2476, 2487), "K": (2488, 2498)}
ASP: Final[float] = 16 / 9.0
SW: Final[float] = 36.0

def cut_of(f: int) -> str:
    return next(k for k, (a, b) in CUTS.items() if a <= f <= b)

def aim(pos: Row, anchor: Row, lens: float, nx: float, ny: float, roll: float = 0.0) -> F64:
    return plan11.aim(pos, anchor, lens, nx, ny, roll, ASP)

# ---------------------------------------------------------------- T
def stage_t(f: float | F64) -> F64:
    return 961.5 + np.maximum(np.asarray(f, float) - 2465, -5) * 1.45  # the clock of S11 B, half as fast again

HT: Final[float] = 40.0
SUN_T: Final[tuple[float, float, float]] = plan11.SUN_B

def sig_t(xs: F64, f: float | F64) -> F64:
    return plan11.sig_b(xs, stage_t(f)) - 0.035

def hs_t(xs: F64, f: float | F64) -> F64:
    return plan11.hs_b(xs, stage_t(f))

def yc_t(xs: F64, f: float | F64) -> F64:
    return plan11.yc_b(xs, stage_t(f))

def cam_t(f: float) -> tuple[F64, float]:
    u = (f - 2465) / 10.0
    e = 0.55 * u + 0.45 * u * u
    x = -16.0 + 47.0 * e
    y = 3.2 - 2.6 * u + 1.2 * math.sin(u * 3.0)
    z = 3.4 + 4.2 * math.sin(u * 2.2)
    return aim(
        pos=(x, y, z),
        anchor=(x + 20.0, y - 1.5 + 3.0 * u, z + 3.2 - 1.5 * u),
        lens=13.5,
        nx=0.0,
        ny=0.02,
        roll=-24.0 + 38.0 * u,
    ), 13.5

# ---------------------------------------------------------------- W
HW: Final[float] = 66.0
SUN_W: Final[tuple[float, float, float]] = plan11.SUN_A

def stage_w(f: float | F64) -> F64:
    # before the cut the wave already stands almost as it does then: the spray needs two seconds to fill the air
    return 950.0 + np.maximum(np.asarray(f, float) - 2476, -6) * 1.0

def sig_w(xs: F64, f: float | F64) -> F64:
    return plan11.sig_a(xs, stage_w(f)) + 0.05

def hs_w(xs: F64, f: float | F64) -> F64:
    return plan11.hs_a(xs, stage_w(f))

def yc_w(xs: F64, f: float | F64) -> F64:
    return plan11.yc_a(xs, stage_w(f)) + 4.0

def cam_w(f: float) -> tuple[F64, float]:
    u = (f - 2476) / 11.0
    return aim(
        pos=(1.25 - 0.15 * u, -5.1 - 0.9 * u, 0.62 + 0.10 * u),
        anchor=(0, 0, 1.0),
        lens=16.2 + 0.3 * u,
        nx=0.34,
        ny=-0.47,
        roll=2.4 - 1.2 * u,
    ), 16.2 + 0.3 * u

# ---------------------------------------------------------------- K
HK: Final[float] = 70.0
SUN_K: Final[tuple[float, float, float]] = (-0.40, 0.82, 0.42)

def share_k(f: float | F64) -> F64:
    return np.maximum((np.asarray(f, float) - 2488) / 10.0, -0.35)

def sig_k(xs: F64, f: float | F64) -> F64:
    u = share_k(f)
    return (
        0.56
        + 0.24 * u
        + 0.10 * np.exp(-(((xs + 30) / 60) ** 2))
        + 0.03 * np.sin(xs / 29.0 + 0.4)
        - 0.14 * ss(70, 190, xs)
    )

def hs_k(xs: F64, f: float | F64) -> F64:
    u = share_k(f)
    return (
        (0.86 + 0.13 * u)
        * (1 + 0.05 * np.sin(xs / 47.0 + 2.0) + 0.03 * np.sin(xs / 19.0))
        * (1 - 0.18 * ss(40, 200, xs))
    )

def yc_k(xs: F64, f: float | F64) -> F64:
    u = share_k(f)
    return 121.0 - 13.0 * u + 0.34 * xs + 4.0 * np.sin(xs / 52.0) + 2.0 * np.sin(xs / 21.0)

def cam_k(f: float) -> tuple[F64, float]:
    u = (f - 2488) / 10.0
    return aim(
        pos=(-0.34 + 0.06 * u, -1.10 + 0.10 * u, 1.31 + 0.02 * u),
        anchor=(0.0, -0.02, 1.50),
        lens=25.5,
        nx=0.13,
        ny=0.04,
        roll=-4.0 + 3.0 * u,
    ), 25.5

CAMS: Final[dict[str, Callable[[float], tuple[F64, float]]]] = {"T": cam_t, "W": cam_w, "K": cam_k}
SUNS: Final[dict[str, tuple[float, float, float]]] = {"T": SUN_T, "W": SUN_W, "K": SUN_K}

def cam(f: int) -> tuple[F64, float]:
    return CAMS[cut_of(f)](f)
