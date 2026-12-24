from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Final, final

from common.kinds import F64

import numpy as np

F31: Final[int] = 3039
F32: Final[int] = 3084

def cl(x: float, a: float = 0.0, b: float = 1.0) -> float:
    return a if x < a else b if x > b else x

def ss(a: float, b: float, x: float) -> float:
    x = cl((x - a) / (b - a))
    return x * x * (3 - 2 * x)

def out(u: float, p: int = 3) -> float:
    return 1 - (1 - cl(u)) ** p

# ------------------------------------------------------------------ the resting camera of the last 180 frames
@final
@dataclass(slots=True, frozen=True)
class Rest:
    """where the camera looks at the sheet (mm), how much of it the picture is wide (mm), degrees off the vertical,
    lens"""

    cx: float
    cy: float
    width: float
    tilt: float
    lens: float

END: Final[Rest] = Rest(cx=0.0, cy=1.5, width=418.0, tilt=9.5, lens=50.0)

def homography(w: int, h: int) -> F64:
    """3x3 matrix sheet mm -> pixel of a w x h picture (h may be the 16:9 or the 2.39 height; the width is always the
    full width). Same formula as page.Page.look"""
    tilt = math.radians(END.tilt)
    t = 18 / END.lens
    d = END.width / (2 * t)
    up = np.array([0, math.cos(tilt), math.sin(tilt)])
    n = np.array([0, -math.sin(tilt), math.cos(tilt)])
    r = np.array([1.0, 0, 0])
    cs = np.array([END.cx, END.cy, 0]) + n * d
    f = (w / 2) / t
    a_all = np.stack([r, up, n])
    xs = np.stack([a_all[:, 0], a_all[:, 1], -a_all @ cs], 1)
    ks = np.array([[f, 0, -w / 2], [0, -f, -h / 2], [0, 0, -1.0]])
    hs = ks @ xs
    return hs / hs[2, 2]

# ------------------------------------------------------------------ title: 作品第 5.6 号
TY: Final[float] = 43.0  # base line of the title (mm)
CN: Final[float] = 26.0  # em of the Chinese characters
DG: Final[float] = 46.0  # em of the figures
SIG: Final[tuple[float, float, float]] = (0.0, 25.2, 8.6)  # signature line: centre x, base line, em
SEAL: Final[tuple[float, float, float]] = (66.0, 28.0, 8.6)  # the seal: centre, side
GLYPH_T: Final[list[tuple[str, int, int]]] = [
    ("作", 3046, 3054),
    ("品", 3053, 3062),
    ("第", 3061, 3069),
    ("5", 3068, 3074),
    (".", 3073, 3075),
    ("6", 3074, 3080),
    ("号", 3077, 3083),
]
CUR_Y: Final[float] = 54.0

def title_layout() -> tuple[list[tuple[str, float, float, float]], float]:
    """-> list of (char, x of the origin in mm, em, base line)   widths are those of the fonts in comp/fonts"""
    tr = 0.17 * CN
    w5, wd, w6 = 0.500 * DG, 0.1995 * DG + 1.2, 0.5595 * DG
    g = 6.0
    tot = 3 * CN + 2 * tr + g + w5 + wd + w6 + g + CN
    x = -tot / 2
    o: list[tuple[str, float, float, float]] = []
    for ch in "作品第":
        o.append((ch, x, CN, TY))
        x += CN + tr
    x += g - tr
    o.append(("5", x, DG, TY - 1.6))
    x += w5
    o.append((".", x, DG, TY - 1.6))
    x += wd
    o.append(("6", x, DG, TY - 1.6))
    x += w6 + g
    o.append(("号", x, CN, TY))
    return o, tot

def cursor(f: int) -> tuple[float, float, float, float]:
    """-> x, y, brightness 0..1.6, height factor of the cursor on the sheet at film frame f"""
    ls, tot = title_layout()
    w = {"作": CN, "品": CN, "第": CN, "号": CN, "5": 0.500 * DG, ".": 0.1995 * DG + 1.2, "6": 0.5595 * DG}
    x0 = -tot / 2 - 6.0
    ends = [x + w[c] + (5.2 if c == "号" else 2.4) for c, x, _, _ in ls]
    stops = [(3039, x0)] + [(t1 - 1, e) for (_c, _t0, t1), e in zip(GLYPH_T, ends, strict=True)]
    x = stops[0][1]
    for (_fa, xa), (fb, xb) in itertools.pairwise(stops):
        if f >= fb:
            x = xb
        elif f > fb - 4.5:
            x = xa + (xb - xa) * ss(fb - 4.5, fb, f)
            break
    on = 1.0
    if f < 3046:
        on = 0.0 if 3041 <= f <= 3044 else 1.0  # one blink in the silence, then it begins to write
    if f >= F32:
        on = 1.0 + 0.6 * math.exp(-(f - F32) / 3.2)
    if F32 + 14 <= f < LAST0:
        on *= 1.0 if ((f - F32 - 14) % 22) < 13 else 0.0
    y, h = CUR_Y, 1.0
    if f >= LAST0 - 2:  # the lamp is going out: back to the beginning of the title line, the next title goes there
        x = LAST_X - 3.0 + (last_width() + 5.0) * cl((f - LAST0) / (LAST1 - LAST0))
        y, h = LAST_Y + 5.6, 0.64
        on = 0.0 if any(p <= f <= q for p, q in OFF) else 0.9
    return x, y, on, h

# ------------------------------------------------------------------ the end: the lamp goes out, the last line is
# written in the dark in the very place of the title
DARK: Final[int] = 3150  # a hand on the switch
LAST_CN: Final[str] = "下一部作品，由你开始。"
LAST_EN: Final[str] = "Your opus begins here."
LAST0: Final[int] = 3154
LAST1: Final[int] = 3164
LAST_S: Final[float] = 15.0
LAST_Y: Final[float] = 47.0
# written 3154-3164, both languages complete from FULL on
EN_Y: Final[float] = 28.6
EN_S: Final[float] = 9.6
FULL: Final[int] = 3166
GONE: Final[int] = 3216  # line and cursor stand together until 3215 (50 frames, 2.1 s), then the last blink: black
OFF: Final[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = (
    (3173, 3180),
    (3192, 3199),
    (GONE, 9999),
)  # the cursor's pauses

def last_width() -> float:
    return len(LAST_CN) * LAST_S * 1.07

LAST_X: Final[float] = -last_width() / 2

def lamp(f: int) -> float:
    """1 = lamp on; it goes out quickly, with a short afterglow"""
    return 1.0 if f < DARK else max(0.0, math.exp(-(f - DARK) / 1.8) * (1 - ss(DARK, DARK + 9, f)))

def night(f: int) -> float:
    return 1.0 - ss(DARK - 2, DARK + 9, f)

def pen(f: int) -> float:
    return 1.0 - ss(DARK + 1, DARK + 11, f)

def spill(f: int) -> float:
    """light the cursor throws on the sheet: when the line stands the page is gone, only cursor and words are left"""
    return 1.0 - ss(LAST0 + 6, FULL + 8, f)
