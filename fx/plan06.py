from __future__ import annotations

from collections.abc import Callable
from typing import Final, overload

from common.kinds import F64, Floats
from common.say import say

import numpy as np
from scipy.interpolate import PchipInterpolator as _P

type Curve = Callable[[float], float]

F0: Final[int] = 384
F1: Final[int] = 473
HIT: Final[float] = 406.5
H: Final[float] = 96.0
SUN: Final[tuple[float, float, float]] = (0.0, 0.985, 0.165)
CUT: Final[int] = 409  # CUT: under the white the camera changes to its place for the title

@overload
def ss(a: float, b: float, x: float) -> float: ...
@overload
def ss(a: float, b: float, x: Floats) -> F64: ...
def ss(a: float, b: float, x: float | Floats) -> float | F64:
    u = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)

def _k(*p: tuple[float, float]) -> Curve:
    a = np.array(p, float)
    q = _P(a[:, 0], a[:, 1])
    return lambda f: float(q(min(max(f, a[0, 0]), a[-1, 0])))

# ---------------------------------------------------------------- the wave
# y of its crest on the axis
crest: Final[Curve] = _k(
    (384, 899),
    (385, 882),
    (388, 742),
    (391, 588),
    (394, 447),
    (396, 368),
    (398, 300),
    (400, 241),
    (402, 189),
    (404, 139),
    (405, 114),
    (406, 88),
    (406.5, 74),
    (408, 34),
    (410, -20),
)
# half width of the ring: in two frames past the edges of the picture
wide: Final[Curve] = _k(
    (384, 20), (385, 150), (386, 430), (387, 800), (388, 1200), (390, 1700), (394, 2300), (398, 2900), (410, 3600)
)
tall: Final[Curve] = _k(
    (384, 0.10), (386, 0.26), (389, 0.44), (392, 0.62), (395, 0.80), (398, 0.93), (401, 1.01), (406, 1.06), (410, 1.06)
)
stage: Final[Curve] = _k(
    (384, 0.20),
    (392, 0.26),
    (396, 0.42),
    (398, 0.55),
    (400, 0.68),
    (401, 0.745),
    (402, 0.805),
    (403, 0.862),
    (404, 0.914),
    (405, 0.960),
    (406, 1.0),
    (410, 1.0),
)
# later the two wings run ahead and close round her: metres at |x| = 200
bend: Final[Curve] = _k((384, 0), (394, 0), (398, 10), (402, 24), (406, 34), (410, 36))

def front(f: float) -> float:
    return 900.0 - crest(f)

def yc(xs: Floats, f: float) -> F64:
    r, w = front(f), wide(f)
    q = np.clip(np.abs(xs) / w, 0, 0.985)
    return (
        900.0
        - r * np.sqrt(1 - q * q)
        - bend(f) * (np.abs(xs) / 200.0) ** 1.7 / (1 + (np.abs(xs) / 420.0) ** 2)
        + 4.0 * np.sin(xs / 57.0 + 0.6) * ss(396, 402, f)
    )

def sig(xs: Floats, f: float) -> F64:
    a = stage(f)
    return np.clip(
        a
        + 0.05 * ss(40, 220, np.abs(xs)) * ss(396, 402, f) * (1 - ss(405, 406.5, f))
        + (0.030 * np.sin(xs / 61.0 + 0.7) + 0.022 * np.sin(xs / 23.0 + 2.0) + 0.012 * np.sin(xs / 9.3))
        * (1 - ss(404, 406.5, f)),
        0,
        1,
    )

def hs(xs: Floats, f: float) -> F64:
    return (
        tall(f)
        * (
            1
            + 0.055 * np.sin(xs / 83.0 + 1.0)
            + 0.045 * np.sin(xs / 37.0 + 2.2)
            + 0.025 * np.sin(xs / 14.0)
            + 0.10 * ss(60, 300, np.abs(xs)) * ss(396, 403, f)
        )
        * (1 - 0.98 * ss(0.15, 0.97, np.abs(xs) / wide(f)) * (1 - 0.8 * ss(388, 392, f)))
    )

def view(f: float) -> float:
    """half of what the picture shows of the wave, with a margin"""
    return 0.86 * (crest(f) + 40.0) + 60.0

# ---------------------------------------------------------------- the camera
# (y, z, horizon as a fraction of the picture height from below, lens)
_cy: Final[Curve] = _k((384, -17), (386, -21), (390, -25), (396, -26.5), (406, -28), (410, -28.5))
_cz: Final[Curve] = _k((384, 1.05), (396, 0.92), (410, 0.85))
_ho: Final[Curve] = _k((384, 0.315), (392, 0.30), (396, 0.255), (400, 0.17), (404, 0.105), (406, 0.09), (410, 0.09))

def cy_b(f: float) -> float:
    u = max(0.0, min(1.0, (f - 400) / 92))
    return -62 + 19 * (u * u * (3 - 2 * u)) ** 1.15  # the slow push towards the title, as before

def cam(f: float) -> tuple[float, float, float, float]:
    return (_cy(f), _cz(f), _ho(f), 24.0) if f < CUT else (cy_b(f), 1.5, 0.315, 30.0)

def cy(f: float) -> float:
    return cam(f)[0]

LAND: Final[float] = -13.0  # y of the line where the lip comes down, between her and the lens

# ---------------------------------------------------------------- the sun
def opening(f: float) -> float:
    return 0.0 if f < F0 else min(1.0, 0.12 + 0.88 * ss(-0.5, 1.0, (f - F0) / 10.5)) if f < 395 else 1.0

def rate(f: float) -> float:
    # how fast time runs in the falling drops
    return float(np.interp(f, [405, 408, 414, 425, 433, 474], [1.0, 1.0, 0.55, 0.22, 0.13, 0.10]))

def report() -> None:
    """what the numbers above give in the picture, frame by frame"""
    from fx import wave_shape

    for f in (386, 388, 390, 392, 394, 395.25, 396, 398, 400, 402, 403, 404, 405, 405.5, 406, 406.5):
        y, z, ho, ln = cam(f)
        fpx = 1920 * ln / 36
        p = wave_shape.at_stage(stage(f))
        h = H * tall(f)
        d = crest(f) - y
        tip = p[9]
        lip = (crest(f) - tip[0] * h, tip[1] * h)
        dl = lip[0] - y
        top = fpx * (h * p[5:9, 1].max() - z) / d
        pt = fpx * (lip[1] - z) / max(dl, 0.5)
        sun = [fpx * (q - z) / (900 - y) for q in (0, 150, 300)]
        room = (1 - ho) * 804
        xe = min(wide(f) * 0.985, 1e9)
        q = np.linspace(0, xe, 4000)
        inside = np.abs(q) / (yc(q, f) - y) * fpx < 960
        say(
            f"{f:6.1f} cam {y:6.1f} crest {crest(f):5.0f} d {d:4.0f}  wall top {top:5.0f}px  room above horizon {room:4.0f}  sun {sun[1]:4.0f}/{sun[2]:4.0f}px  lip tip y {lip[0]:6.1f} z {lip[1]:5.1f} -> {pt:5.0f}px   wave as far as {q[inside].max():5.0f} of {xe:5.0f} m   she {1.7 * fpx / (-y):3.0f}px"
        )

if __name__ == "__main__":
    report()
