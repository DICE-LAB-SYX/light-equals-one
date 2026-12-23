from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final

from common.kinds import F64

import numpy as np

C0: Final[tuple[float, float]] = (0.0, 2200.0)
TZ: Final[float] = 400.0
STOP: Final[int] = 2319
SH: Final[float] = 0.35  # SH: open shutter of S25 in frames, it opens on the frame

def tau(f: float) -> F64:
    g = np.asarray(f, float)
    u = np.clip(g - STOP, 0, None)
    return np.where(g <= STOP, g, STOP + 1.25 * (1 - np.exp(-u / 1.25)) + 0.018 * u)

def ss(a: float, b: float, x: float | F64) -> F64:
    u = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)

def s5(a: float, b: float, x: float | F64) -> F64:
    u = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)

@dataclass(slots=True, frozen=True)
class Cut:
    """a set-up: first and last frame, azimuth of the view (from the city centre, degrees), crest table with rows of
    degrees to the right, radius, height, stage 0..1 and (one set-up) lean of the head in metres"""

    first: int
    last: int
    az: float
    crest: list[tuple[float, ...]]

@dataclass(slots=True, frozen=True)
class Crest:
    """the crest line at a moment: s (degrees to the right), radius, height, stage 0..1, a: how far it has stood up,
    drop of the sea before the foot (m), how white (0..1), lean of the head (m)"""

    s: F64
    radius: F64
    height: F64
    stage: F64
    a: F64
    drop: F64
    white: F64
    lean: F64

CUTS: Final[dict[str, Cut]] = {
    "A": Cut(
        first=2184,
        last=2205,
        az=-65.0,
        crest=[
            (-66, 1290, 520, 0.44, 0),
            (-54, 1340, 575, 0.50, 0),
            (-43, 1420, 645, 0.56, 60),
            (-34, 1520, 725, 0.62, 150),
            (-26, 1620, 810, 0.67, 250),
            (-18, 1730, 850, 0.67, 330),
            (-11, 1830, 785, 0.60, 170),
            (-5, 1920, 710, 0.50, 20),
            (3, 2010, 650, 0.42, 0),
            (11, 2080, 665, 0.44, -30),
            (19, 2140, 740, 0.53, -110),
            (27, 2210, 810, 0.63, -190),
            (34, 2290, 810, 0.62, -120),
            (42, 2390, 720, 0.52, -20),
            (54, 2580, 670, 0.45, 0),
            (66, 2700, 660, 0.45, 0),
        ],
    ),
    "B": Cut(
        first=2206,
        last=2216,
        az=22.0,
        crest=[
            (-42, 2420, 670, 0.50),
            (-32, 2364, 735, 0.62),
            (-24, 2287, 765, 0.70),
            (-15, 2190, 725, 0.60),
            (-6, 2100, 665, 0.50),
            (1, 2035, 685, 0.56),
            (9, 1965, 790, 0.78),
            (17, 1880, 880, 0.88),
            (25, 1790, 860, 0.84),
            (33, 1720, 770, 0.70),
            (42, 1660, 720, 0.62),
        ],
    ),
    "C": Cut(
        first=2217,
        last=2228,
        az=107.0,
        crest=[
            (-60, 1560, 740, 0.76),
            (-48, 1690, 690, 0.66),
            (-35, 1810, 730, 0.70),
            (-24, 1850, 790, 0.80),
            (-14, 1900, 720, 0.62),
            (-4, 2030, 650, 0.50),
            (6, 2180, 630, 0.50),
            (16, 2255, 720, 0.68),
            (26, 2285, 745, 0.72),
            (36, 2370, 620, 0.50),
            (48, 2520, 590, 0.45),
            (60, 2620, 600, 0.45),
        ],
    ),
    "D": Cut(
        first=2229,
        last=2239,
        az=82.0,
        crest=[
            (-42, 3000, 650, 0.55),
            (-32, 2960, 690, 0.68),
            (-24, 2920, 735, 0.80),
            (-16, 2860, 745, 0.80),
            (-8, 2790, 700, 0.62),
            (0, 2700, 660, 0.55),
            (8, 2590, 690, 0.68),
            (15, 2480, 745, 0.84),
            (23, 2380, 760, 0.86),
            (31, 2290, 720, 0.74),
            (42, 2200, 670, 0.62),
        ],
    ),
    "F": Cut(
        first=2240,
        last=2250,
        az=104.0,
        crest=[
            (-66, 1480, 900, 0.88),
            (-54, 1600, 860, 0.84),
            (-43, 1750, 800, 0.72),
            (-32, 1820, 840, 0.78),
            (-22, 1830, 930, 0.86),
            (-12, 1900, 830, 0.70),
            (-2, 2080, 730, 0.56),
            (8, 2225, 755, 0.62),
            (18, 2250, 810, 0.74),
            (28, 2270, 810, 0.68),
            (39, 2415, 700, 0.52),
            (50, 2570, 660, 0.48),
            (64, 2620, 700, 0.52),
        ],
    ),
    "E": Cut(
        first=2251,
        last=2273,
        az=90.0,
        crest=[
            (-54, 1700, 745, 0.74),
            (-42, 1850, 715, 0.68),
            (-31, 1890, 775, 0.80),
            (-21, 2000, 785, 0.80),
            (-11, 2180, 690, 0.58),
            (0, 2250, 625, 0.48),
            (11, 2120, 700, 0.60),
            (21, 1985, 785, 0.82),
            (31, 1935, 765, 0.76),
            (42, 1885, 715, 0.66),
            (54, 1680, 730, 0.72),
        ],
    ),
    "G": Cut(
        first=2274,
        last=2284,
        az=-75.0,
        crest=[
            (-46, 2470, 850, 0.70),
            (-36, 2468, 785, 0.58),
            (-27, 2395, 785, 0.58),
            (-18, 2245, 850, 0.72),
            (-9, 2100, 950, 0.88),
            (0, 2055, 960, 0.90),
            (8, 2050, 900, 0.78),
            (16, 2010, 850, 0.68),
            (24, 1885, 870, 0.76),
            (33, 1730, 960, 0.88),
            (46, 1600, 990, 0.90),
        ],
    ),
    "H": Cut(first=2285, last=2295, az=90.0, crest=[(-45, 1900, 800, 0.7), (0, 2170, 800, 0.6), (45, 1850, 800, 0.7)]),
    "I": Cut(
        first=2296,
        last=2306,
        az=109.0,
        crest=[
            (-40, 1810, 770, 0.72),
            (-30, 1850, 800, 0.80),
            (-20, 1890, 820, 0.84),
            (-11, 1955, 745, 0.68),
            (-3, 2067, 690, 0.54),
            (5, 2190, 665, 0.52),
            (13, 2268, 745, 0.68),
            (21, 2303, 750, 0.70),
            (30, 2335, 730, 0.60),
            (40, 2350, 720, 0.55),
        ],
    ),
    "J": Cut(
        first=2307,
        last=2363,
        az=87.0,
        crest=[
            (-88, 1300, 740, 0.76),
            (-78, 1320, 800, 0.84),
            (-69, 1390, 825, 0.84),
            (-60, 1570, 735, 0.70),
            (-50, 1770, 665, 0.56),
            (-40, 1845, 705, 0.66),
            (-30, 1890, 730, 0.74),
            (-20, 2040, 715, 0.66),
            (-10, 2215, 630, 0.52),
            (0, 2230, 600, 0.48),
            (10, 2090, 695, 0.62),
            (20, 1985, 740, 0.74),
            (30, 1965, 690, 0.62),
            (40, 1890, 665, 0.58),
            (50, 1670, 720, 0.72),
            (60, 1445, 790, 0.84),
            (70, 1380, 820, 0.86),
            (80, 1420, 735, 0.72),
            (88, 1460, 700, 0.66),
        ],
    ),
}
# how much white water: on the crest, at the foot. Everything in the great picture, little behind her: there the wall
# is deep blue below and green above, with a white edge
WHITE: Final[dict[str, tuple[float, float]]] = {
    "A": (1.0, 1.0),
    "B": (0.34, 0.3),
    "C": (0.40, 0.3),
    "D": (0.30, 0.3),
    "F": (0.42, 0.35),
    "E": (0.42, 0.35),
    "G": (0.62, 0.4),
    "H": (0.3, 0.3),
    "I": (0.28, 0.3),
    "J": (0.32, 0.3),
}
# where she stands before the crest in a close picture the sky behind her face stays clean: degrees to the right of
# the view, half width, share of the spray that is kept away
CLEAN: Final[dict[str, tuple[float, float, float]]] = {"I": (4.0, 19.0, 0.94)}

def clean(name: str) -> tuple[float, float, float]:
    """the same for the painter: azimuth round the city in radians (as atan2(y-2200,x)), half width in radians, share"""
    if name not in CLEAN:
        return 0.0, 0.01, 0.0
    d, w, s = CLEAN[name]
    return math.radians(CUTS[name].az - d), math.radians(w), s

def behind(name: str, ps: F64) -> F64:
    """1 far from her face, 1-share right behind it; ps (n,3) places on the crest"""
    a, w, s = clean(name)
    d = np.arctan2(ps[:, 1] - 2200.0, ps[:, 0]) - a
    d = np.abs((d + np.pi) % (2 * np.pi) - np.pi)
    return 1 - s * (1 - ss(0.55 * w, w, d))

STARTS: Final[list[int]] = [v.first for v in CUTS.values()]

def cut(f: int) -> str:
    return next(n for n, c in CUTS.items() if c.first <= f <= c.last)

def swell(name: str, t: float, s: F64) -> F64:
    """0..1: how far the wave has stood up at world time t, s degrees to the right of the view. It comes from the far
    side of the picture (right) towards the near one"""
    if name == "A":
        q = t + 0.030 * (s + 12)
        u = np.clip((q - 2184.2) / 20.8, 0, 1.3)
        return s5(0, 1, np.clip(u, 0, 1) ** 1.04) + 0.018 * np.exp(-(((q - 2205.5) / 2.2) ** 2))
    if name == "G":
        q = t + 0.020 * s
        # it already stands (since 2204), she takes hold of it half way up and heaves it over her
        return 0.745 + 0.255 * s5(2272.6, 2284.2, q) + 0.010 * np.sin((q - 2284) * 0.4) * (q > 2284)
    if name == "D":
        return 0.955 + 0.055 * s5(2228.6, 2233.5, t) - 0.010 * ss(2233, 2240, t)
    now = np.asarray(t, float)
    if name == "B":
        d = now - CUTS[name].first
        return 1.0 + 0.012 * np.exp(-d / 9.0) * np.cos(d / 6.0)
    return 1.0 + 0.008 * np.sin((now - 2206) * 0.055)

def bore(name: str, t: float) -> float:
    """0..1: the thin white line with which the wave announces itself on the far sea, as a tidal bore does; it is
    drawn up into the wall when that stands up"""
    return float(1 - ss(2188.5, 2195.0, t)) if name == "A" else 0.0

def clock(name: str, t: float) -> F64:
    """wave time in seconds; the full rate while she moves the sea, slow motion while she holds it"""
    a = CUTS[name].first
    g = np.linspace(a - 60, CUTS[name].last + 3, 1200)
    r = 0.20 + 0 * g
    if name == "A":
        r = 1.0 - 0.62 * ss(2202.5, 2207.0, g)
    if name == "B":
        r = 0.20 + 0.22 * np.exp(-np.clip(g - 2206, 0, None) / 3.0)
    if name == "D":
        r = 0.20 + 0.55 * ss(2228, 2230, g) * (1 - ss(2232, 2237, g))
    if name == "G":
        r = 0.25 + 0.75 * ss(2273, 2275.5, g) * (1 - 0.70 * ss(2281.5, 2286, g))
    c: F64 = np.r_[0, np.cumsum((r[1:] + r[:-1]) / 2 * np.diff(g))] / 24.0
    return np.interp(np.asarray(t, float), g, c)

def wob(s: F64, seed: int, cells: tuple[tuple[float, float], ...]) -> F64:
    """smooth noise over the crest line, about -1..1; cells: [(degrees, weight)]"""
    from scipy.interpolate import CubicSpline

    r = np.random.default_rng(seed)
    o = 0 * np.asarray(s, float)
    for d, w in cells:
        k = np.arange(-130, 131, d)
        v = r.normal(size=len(k))
        o = o + w * CubicSpline(k, v)(s)
    return o

def state(name: str, t: float, n: int = 2048) -> Crest:
    """the crest line at world time t"""
    from scipy.interpolate import PchipInterpolator

    ts = np.array(CUTS[name].crest, float)
    s = np.linspace(float(ts[0, 0]), float(ts[-1, 0]), n)
    r, h, g = (PchipInterpolator(ts[:, 0], ts[:, k])(s) for k in (1, 2, 3))
    ln = PchipInterpolator(ts[:, 0], ts[:, 4])(s) if ts.shape[1] > 4 else 0 * s
    sd = sum(map(ord, name))
    g = g if name == "A" else 0.37 + (g - 0.46) * (0.62 if name == "G" else 0.48)
    r = r + 26 * wob(s, sd + 1, ((7, 1.0), (2.6, 0.35)))
    h = h * (1 + 0.022 * wob(s, sd + 2, ((5.0, 1.0), (2.2, 0.55), (0.9, 0.22))))
    g = np.clip(g + 0.035 * wob(s, sd + 3, ((6.0, 1.0), (2.1, 0.6))), 0, 0.96)
    a = swell(name, t, s)
    if name == "A":
        far = 1 - s5(2184, 2203.5, t + 0.030 * (s + 12))
        r = r + 760 * far
        g = 0.10 + (g - 0.10) * ss(0.34, 1.0, a)
        h = h * (0.105 + 0.895 * a)
        drop = 62 * s5(2183.4, 2193, t) * (1 - 0.35 * ss(2198, 2206, t))
        white = ss(0.32, 0.84, a)
    elif name == "G":
        g = 0.30 + (g - 0.30) * ss(0.66, 1.0, a)
        h = h * a
        drop = 30 + 0 * s
        white = 0.72 + 0.28 * ss(0.75, 0.95, a)
    else:
        h = h * a
        drop = 26 + 0 * s
        white = 1.0 + 0 * s
    if name == "D":
        g = np.clip(g + 0.05 * ss(2229, 2234, t), 0, 0.96)
    return Crest(
        s=s,
        radius=r,
        height=h,
        stage=g,
        a=a + 0 * s,
        drop=drop + 0 * s,
        white=white + 0 * s,
        lean=ln * ss(0.35, 1.0, a),
    )
