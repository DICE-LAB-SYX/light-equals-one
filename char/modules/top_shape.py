from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Final, NamedTuple

from common.kinds import F64

import numpy as np

_Z: Final[F64] = np.array([0.99, 1.015, 1.05, 1.085, 1.10, 1.12, 1.137, 1.155, 1.167, 1.185, 1.24])
# half width in the front view
_A: Final[F64] = np.array([0.172, 0.161, 0.145, 0.1275, 0.1165, 0.105, 0.095, 0.0835, 0.0705, 0.0695, 0.072])
# front line in the side view
_F: Final[F64] = np.array(
    [-0.160, -0.150, -0.1365, -0.1235, -0.118, -0.1115, -0.106, -0.0995, -0.0950, -0.0945, -0.0940]
)
# back line in the side view
_B: Final[F64] = np.array([0.112, 0.102, 0.088, 0.072, 0.065, 0.0575, 0.0510, 0.0440, 0.0375, 0.0365, 0.0420])

def waist(z: float | F64) -> tuple[F64, F64, F64]:
    z = np.asarray(z, float)
    return np.interp(z, _Z, _A), np.interp(z, _Z, _F), np.interp(z, _Z, _B)

def waist_xyz(th: float | F64, z: float | F64, o: float | F64 = 0.0) -> F64:
    th, z = np.broadcast_arrays(np.asarray(th, float), np.asarray(z, float))
    a, f, b = waist(z)
    c = (f + b) / 2
    d = (b - f) / 2
    s, k = np.sin(th), np.cos(th)
    n = 2.15
    r = (np.abs(s) ** n + np.abs(k) ** n) ** (-1 / n)
    return np.stack([(a + o) * s * r, c - (d + o) * k * r, z], -1)

# diagonal bands: centre angle (deg from the front) and half width against z, sheet front view
_BZ: Final[F64] = np.array([0.99, 1.015, 1.05, 1.085, 1.10, 1.13])
_BT: Final[F64] = np.array([62, 58, 51, 43.5, 41.5, 38.0])
_BW: Final[F64] = np.array([0.0125, 0.0135, 0.0160, 0.0190, 0.0205, 0.0240])

def band_angle(z: F64) -> F64:
    """angle of the centre line of the band, radians from the front"""
    return np.radians(np.interp(z, _BZ, _BT))

def band_path(side: int = 1, n: int = 24, z0: float = 1.13, z1: float = 1.00, o: float = 0.0) -> tuple[F64, F64]:
    z = np.linspace(z0, z1, n)
    th = band_angle(z) * side
    return waist_xyz(th, z, o), np.interp(z, _BZ, _BW)

class Joint(NamedTuple):
    """The calm surface of a panel at the hip, where a black band of the skirt begins: place 0..1 of its rows and
    columns, points (rows, columns, 3); how much every bone carries of points beside it; the chains round the waist, which
    leave a soft shade on what lies under them."""

    rows: F64
    share: F64
    points: F64
    weights: Callable[[F64], Mapping[str, F64]]
    chains: Sequence[F64]

# the panels at her right (-1) and left hip (1): laid out by the top, the black bands of the skirt go on from them. Empty
# as long as the top is not built
JOINT: Final[dict[int, Joint]] = {}
