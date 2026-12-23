from __future__ import annotations

from typing import Final

from common.kinds import F64, Ints
from common.paths import ROOT

import numpy as np

SIG: Final[F64] = np.array([0.0, 0.40, 0.60, 0.80, 1.0])
BACK: Final[list[list[tuple[float, float]]]] = [
    [(-4.6, 0), (-3.0, 0.05), (-1.95, 0.25), (-1.15, 0.57), (-0.48, 0.905)],
    [(-4.6, 0), (-2.8, 0.06), (-1.70, 0.27), (-0.95, 0.60), (-0.36, 0.915)],
    [(-4.6, 0), (-2.7, 0.06), (-1.62, 0.27), (-0.88, 0.60), (-0.32, 0.92)],
    [(-4.6, 0), (-2.7, 0.06), (-1.60, 0.265), (-0.86, 0.585), (-0.31, 0.90)],
    [(-4.6, 0), (-2.7, 0.06), (-1.60, 0.255), (-0.86, 0.56), (-0.32, 0.86)],
]
FRONT: Final[list[list[tuple[float, float]]]] = [
    [
        (0, 1.0),
        (0.14, 0.985),
        (0.28, 0.945),
        (0.41, 0.885),
        (0.53, 0.81),
        (0.64, 0.725),
        (0.745, 0.635),
        (0.85, 0.54),
        (0.96, 0.44),
        (1.09, 0.335),
        (1.27, 0.222),
        (1.58, 0.105),
        (2.2, 0.02),
        (3.3, -0.02),
        (5.4, 0),
    ],
    [
        (0, 1.0),
        (0.080, 0.985),
        (0.145, 0.945),
        (0.190, 0.89),
        (0.220, 0.82),
        (0.238, 0.745),
        (0.252, 0.665),
        (0.272, 0.575),
        (0.303, 0.48),
        (0.36, 0.37),
        (0.47, 0.245),
        (0.72, 0.11),
        (1.30, 0),
        (2.7, -0.04),
        (5.4, 0),
    ],
    [
        (0, 1.0),
        (0.095, 1.002),
        (0.185, 0.985),
        (0.258, 0.945),
        (0.302, 0.885),
        (0.262, 0.862),
        (0.215, 0.822),
        (0.176, 0.75),
        (0.156, 0.62),
        (0.178, 0.455),
        (0.275, 0.275),
        (0.52, 0.105),
        (1.10, -0.015),
        (2.6, -0.05),
        (5.4, 0),
    ],
    [
        (0, 0.985),
        (0.18, 1.0),
        (0.37, 0.962),
        (0.545, 0.865),
        (0.66, 0.715),
        (0.575, 0.772),
        (0.43, 0.842),
        (0.255, 0.846),
        (0.115, 0.715),
        (0.062, 0.50),
        (0.135, 0.275),
        (0.39, 0.085),
        (1.00, -0.025),
        (2.5, -0.055),
        (5.4, 0),
    ],
    [
        (0, 0.94),
        (0.28, 0.965),
        (0.60, 0.865),
        (0.87, 0.60),
        (1.03, 0.06),
        (0.955, 0.34),
        (0.785, 0.62),
        (0.515, 0.79),
        (0.205, 0.755),
        (0.030, 0.52),
        (0.045, 0.235),
        (0.30, 0.04),
        (0.78, -0.03),
        (2.4, -0.04),
        (5.4, 0),
    ],
]
CP: Final[F64] = np.array([b + f for b, f in zip(BACK, FRONT)], float)  # stages x 20 x 2

def at_stage(s: float) -> F64:
    """control points at a stage between 0 and 1.0 (monotone in time, smooth)"""
    from scipy.interpolate import PchipInterpolator

    return PchipInterpolator(SIG, CP, axis=0)(np.clip(s, 0, 1.0))

def curve(ps: F64, u: F64) -> F64:
    """Catmull-Rom through the points, u in 0..19"""
    i = np.clip(np.floor(u).astype(int), 0, 18)
    t = (u - i)[..., None]

    def g(k: Ints) -> F64:
        return ps[np.clip(k, 0, 19)]

    a, b, c, d = g(i - 1), g(i), g(i + 1), g(i + 2)
    return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - 3 * c + d - a) * t**3)

def picture() -> None:
    """the section at nine stages, to look at"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(18, 6.5))
    u = np.linspace(0, 19, 1200)
    for k, s in enumerate(np.linspace(0, 1, 9)):
        p = at_stage(float(s))
        q = curve(p, u)
        colour = plt.cm.viridis(k / 8)
        _ = ax.plot(q[:, 0], q[:, 1], color=colour, lw=2, label=f"{s:.2f}")
        _ = ax.plot(p[:, 0], p[:, 1], ".", color=colour, ms=5)
    _ = ax.set_xlim(-2, 2.6)
    _ = ax.set_ylim(-0.1, 1.1)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    _ = ax.legend()
    fig.tight_layout()
    fig.savefig(f"{ROOT}/cache/look/wave_shape.png", dpi=65)

if __name__ == "__main__":
    picture()
