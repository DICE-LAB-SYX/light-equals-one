from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import TYPE_CHECKING, Final

from common.kinds import F64
from common.say import say

import numpy as np

if TYPE_CHECKING:
    from mathutils import Vector

# frame, value and, where it matters, the slope there
type Key = tuple[float, float] | tuple[float, float, float]
type Track = Callable[[float], float]

F0: Final[int] = 2769
F1: Final[int] = 3038
BEAT: Final[float] = 11.25
LENS: Final[float] = 28.0

def ss(a: float, b: float, x: float) -> float:
    x = min(1.0, max(0.0, (x - a) / (b - a)))
    return x * x * (3 - 2 * x)

def pchip(ks: Sequence[Key]) -> Track:
    """monotone cubic through (frame,value[,slope]) keys"""
    xs = np.array([k[0] for k in ks], float)
    ys = np.array([k[1] for k in ks], float)
    h = np.diff(xs)
    d = np.diff(ys) / h
    m = np.zeros(len(xs))
    for i in range(1, len(xs) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    m[0], m[-1] = d[0], d[-1]
    for i, k in enumerate(ks):
        if len(k) == 3:
            m[i] = k[2]

    def f(x: float) -> float:
        x = min(max(x, xs[0]), xs[-1])
        i = min(int(np.searchsorted(xs, x, "right")) - 1, len(h) - 1)
        t = (x - xs[i]) / h[i]
        return float(
            ys[i] * (2 * t**3 - 3 * t * t + 1)
            + m[i] * h[i] * (t**3 - 2 * t * t + t)
            + ys[i + 1] * (3 * t * t - 2 * t**3)
            + m[i + 1] * h[i] * (t**3 - t * t)
        )

    return f

# ------------------------------------------------------------------ log10 of the width; about two decades a bar
# (after 2890 the camera takes a little more time past the small clouds and over the eye of the storm, which change
# the picture fastest, and makes up for it over the wide shield)
# (it lingers twice: while she looks up at us, 2797-2808, and lets go on the bar line 2814; and when the whole city
# lies on the sea as one flower, 2866-2880)
_L: Final[Track] = pchip(
    [
        (2769, math.log10(0.104), 0.0),
        (2776, -0.945),
        (2786, -0.47),
        (2795, 0.13),
        (2799, 0.275),
        (2808, 0.535),
        (2814, 0.94),
        (2836, 2.02),
        (2856, 3.06),
        (2866, 3.52),
        (2879, 3.77, 0.02507708),
        (2890, 4.15265824, 0.04159680),
        (2904, 4.615),
        (2914, 4.985),
        (2926, 5.64),
        (2938, 6.37),
        (2949, 7.05),
        (2971, 8.09),
        (2994, 9.05),
        (3039, 10.9),
    ]
)
# the width on the sheet: one even pull of .042 decades a frame from 2976 to 3027
_Z: Final[Track] = pchip(
    [
        (2700, math.log10(0.95), 0),
        (2958, math.log10(0.95), 0),
        (2976, math.log10(1.75)),
        (2994, math.log10(10.0)),
        (3005, math.log10(29.0)),
        (3016, math.log10(84.0)),
        (3027, math.log10(243.0)),
        (3038.6, math.log10(418), 0),
        (3300, math.log10(418), 0),
    ]
)
TAU: Final[float] = 0.30

def _pulse(f: float) -> float:
    """zero-mean push on every beat, stronger on the bar lines: -> (offset in beats)"""
    b = (f - 24) / BEAT
    k = math.floor(b + 1e-6)
    u = b - k
    amp = 0.62 if k % 4 == 0 else 0.26

    def e(q: float) -> float:
        return TAU * (1 - math.exp(-q / TAU))

    return amp * (e(u) - u * e(1.0))

def _with(g: Track, f: float, k: float = 1.0) -> float:
    d = g(f + 0.5 * BEAT) - g(f - 0.5 * BEAT)
    return g(f) + d * _pulse(f) * k

def log_width(f: float) -> float:
    # over clouds and storm the beats push half as hard: at full strength the bar line of 2904 tore through the eye
    return _with(_L, f, 1 - 0.5 * ss(2887, 2896, f) * (1 - ss(2936, 2948, f))) if f > F0 else _L(F0)

def frame_width(f: float) -> float:
    return 10 ** log_width(f)

def _soft(f: float) -> float:
    # smaller beats while the thin lines of the plan pass by
    return 1 - 0.55 * ss(2996, 3002, f) * (1 - ss(3018, 3024, f))

def log_page_width(f: float) -> float:
    return _with(_Z, f, _soft(f)) if f < 3028 else _Z(f) + (_with(_Z, f, _soft(f)) - _Z(f)) * (1 - ss(3028, 3034, f))

def page_width(f: float) -> float:
    return 10 ** log_page_width(f)

_N: Final[Track] = pchip(
    [
        (2700, math.log(85), 0),
        (2771, math.log(85), 0),
        (2800, math.log(50)),
        (2816, math.log(31)),
        (2826, math.log(28), 0),
        (3100, math.log(28), 0),
    ]
)

def lens(f: float) -> float:
    return math.exp(_N(f))  # the macro opens into a wide angle while we leave

def dist(f: float) -> float:
    return (frame_width(f) if f > F0 else width_s29(f)) * lens(f) / 36  # camera distance from the subject in metres

def width_s29(f: float) -> float:
    return 0.104 + 0.050 * (1 - ss(2716, 2769, f)) ** 1.0  # S29: a slow breath in, then S30 lets go

def axis(f: float) -> Vector:
    """unit vector from the subject to the camera (world levels)"""
    from mathutils import Vector

    t = math.radians(tilt(f))
    return Vector((0, -math.sin(t), math.cos(t)))

_T: Final[Track] = pchip(
    [
        (2700, 20, 0),
        (2770, 20, 0),
        (2784, 31),
        (2797, 40, 0),
        (2814, 36),
        (2836, 23),
        (2859, 7),
        (2873, 0, 0),
        (3100, 0, 0),
    ]
)

def tilt(f: float) -> float:
    return _T(f)  # degrees off the vertical, camera on her side (south)

# degrees, as far as TURN
_R: Final[Track] = pchip([(2769, -4.0, 0), (2800, -2.5), (2836, 9), (2859, 22), (2904, 48), (2949, 76)])
TURN: Final[int] = 2885
# SPIRAL: slope of the arms, phi + 1.12 ln r = const, the same in the clouds (cosmos_clouds.py) and in the stars
# (page_draw.arm_angle)
SPIRAL: Final[float] = 1.12
# From TURN on the camera swings round and turns the other way. On a logarithmic spiral a zoom is a rotation: every
# decade turns the 24 arms by 148 degrees. With a slow roll alone they would move half an arm (7.5 degrees) from frame
# to
# frame, light and dark would change places every time and the picture would strobe. So the camera turns WITH them:
# what is left is a tenth of an arm a frame, the arms stand almost still and the stars run along them into the middle.
# Over the storm it turns the way the air of a northern storm does, but slowly, less than a degree a frame (at two and
# a half the clouds look like a record on its plate).
# degrees a frame where nothing has to be followed
_O: Final[Track] = pchip(
    [
        (2885, 0.60, 0),
        (2892, 0.30),
        (2900, -0.15),
        (2910, -0.55),
        (2926, -0.80),
        (2940, -0.90),
        (2952, -0.95),
        (2962, -0.95),
        (2970, -0.9),
        (3000, -0.9),
        (3006, -0.75),
        (3012, -0.70),
        (3020, -0.48),
        (3030, -0.18),
        (3039, 0, 0),
        (3400, 0, 0),
    ]
)

DRIFT: Final[float] = 1.5  # degrees a frame that the arms are allowed to move

def _rate(f: float) -> float:
    z = math.degrees(SPIRAL * math.log(10) * (log_page_width(f + 0.05) - log_page_width(f - 0.05)) / 0.1)
    k = ss(2960, 2971, f)
    r = _O(f) * (1 - k) + (DRIFT - z) * k
    k = ss(2995, 3003, f)
    r = r * (1 - k) - 0.10 * z * k
    k = ss(3003, 3010, f)
    # once the straight avenues come into the picture it hardly turns: they would sweep like spokes
    return r * (1 - k) + _O(f) * k

_X: Final[F64] = np.arange(TURN, 3040.51, 0.05)
_RATES: Final[F64] = np.array([_rate(x) for x in _X])
_TURNED: Final[F64] = np.r_[0, np.cumsum((_RATES[1:] + _RATES[:-1]) / 2 * 0.05)]

def turned(f: float) -> float:
    return _R(f) if f <= TURN else _R(TURN) + float(np.interp(f, _X, _TURNED))

def roll(f: float) -> float:
    return math.radians(turned(f))  # world levels: she stands upright at the start; radians, about the view axis

def page_roll(f: float) -> float:
    return math.radians(turned(f) - turned(3039))  # paper level: the sheet is upright at the end

_S: Final[Track] = pchip(
    [
        (2700, 0.40, 0),
        (TURN, 0.40, 0),
        (2893, 0.50, 0),
        (2905, 0.50, 0),
        (2913, 0.36, 0),
        (2930, 0.36, 0),
        (2942, 0.55),
        (2958, 1.15, 0),
        (2990, 1.15, 0),
        (3000, 0.80, 0),
        (3008, 0.80, 0),
        (3018, 0.50, 0),
        (3300, 0.50, 0),
    ]
)

def shutter(f: float) -> float:
    """frames for which the shutter is open. Short over clouds and storm, so that a cloud stays a cloud; there it
    opens and closes softly (bell()), so that no edge shows where the light began. Long among the stars, whose tails
    then join
    from frame to frame; the drawing at the end is crisp again"""
    return _S(f)

def over(f: float) -> float:
    """overscan: comp zooms the picture by this factor, so that the blur of the move (cosmos_stars.smear) never
    samples outside of it; the cameras are that much wider"""
    if f < 2956 or f > 3038:
        return 1.0
    z = math.log(10) * (log_page_width(f + 0.5) - log_page_width(f - 0.5))
    t = abs(page_roll(f + 0.5) - page_roll(f - 0.5))
    return 1 + 0.5 * shutter(f) * (z + 0.9 * t) + 0.002

# zoom blur in comp/looks.py: none, cosmos_stars.smear blurs along the real way of the camera
RADIAL: Final[float] = 0.0

def kick(f: float, tau: float = 3.6) -> float:
    """1 on the drawn frame of every beat, dying away"""
    b = (f - 24) / BEAT
    k = math.floor(b + 0.0672)
    return math.exp(-max(0.0, f - math.floor(24 + BEAT * k + 1e-6)) / tau) * (1.0 if k % 4 == 0 else 0.62)

_E: Final[Track] = pchip(
    [
        (2769, 25, 0),
        (2893, 24, 0),
        (2915, 20),
        (2938, 11),
        (2949, 5),
        (2960, -13),
        (2971, -40),
        (2982, -70),
        (2991, -89, 0),
        (3100, -89, 0),
    ]
)

def sun(f: float) -> float:
    return _E(f)  # height of the sun over the empire: the farther we go, the later it gets

# level A up to A_END, cross-fade A->B B_IN..B_FULL (inside the clouds), C behind B from C_IN: from here on the lamp
# over the sheet is lit, before that there is only starlight (cosmos_stars.py)
A_END: Final[int] = 2893
B_IN: Final[int] = 2887
B_FULL: Final[int] = 2893
B_OUT: Final[int] = 2992
C_IN: Final[int] = 2988

def fade_ab(f: float) -> float:
    return ss(B_IN - 1, B_FULL, f)

def shown(f: float) -> float:
    """number for the caption, metres"""
    if f >= 3027:
        return 0.297
    a = 2972
    e = log_width(f)
    if f > a:
        u = min(1, max(0, (log_page_width(f) - log_page_width(a)) / (log_page_width(3010) - log_page_width(a))))
        s = ss(a, a + 10, f)
        # among the stars the number follows the pull over the sheet: twice as fast on the screen, twice as many
        # powers of ten
        e = max(e, log_width(a) + (21.0 - log_width(a)) * (u * s + (1 - s) * min(u, (f - a) / 38)))
    return 10 ** min(e, 21.0)

def main() -> None:
    """The whole way in numbers, every fifth frame."""
    for f in range(2769, 3040, 5):
        moved = f"W {frame_width(f):10.3g}  d {log_width(f + 1) - log_width(f):.3f}  WP {page_width(f):8.3f} d {log_page_width(f + 1) - log_page_width(f):.3f}"
        turn = f"tilt {tilt(f):5.1f} roll {math.degrees(roll(f)):6.1f} sun {sun(f):5.1f} shown {shown(f):.3g}"
        say(f, f"{(f - 24) / 45 + 1:6.2f}", moved, turn)

if __name__ == "__main__":
    main()
