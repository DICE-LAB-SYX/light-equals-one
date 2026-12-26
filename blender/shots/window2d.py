from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
import math
import os
from typing import TYPE_CHECKING, Final, NamedTuple, overload

from common.kinds import F64, U8, Bools, Ints
from common.paths import ROOT
from common.say import say

import numpy as np

if TYPE_CHECKING:
    from common.drawing import skia

N: Final[int] = 24
RINGS: Final[int] = 5
ALPHA: Final[float] = math.pi / N
HERO: Final[str] = "let_there_be_light"
HERO_I: Final[int] = 127
PETALS: Final[int] = N * RINGS
CACHE: Final[str] = ROOT + "/shots/_win"
os.makedirs(CACHE, exist_ok=True)
# ------------------------------------------------------------------ petals
RH: Final[float] = 0.245
R0: Final[float] = 0.288  # glass of the heart, root of the petals (between them the hub ring)
MUL: Final[float] = 0.0072  # half width of the upright stroke between two petals

@dataclass(slots=True, frozen=True)
class Petal:
    """Shape of a petal: where the straight sides end, tip, half angle of the tip, the two handles of the curve between
    them, height of the four cross leads and how far they climb from the axis to the edge."""

    ys: float
    tip: float
    phi: float
    k0: float
    k1: float
    cuts: list[float]
    lift: float

KIND: Final[dict[str, Petal]] = {
    "L": Petal(ys=0.605, tip=1.0, phi=17.0, k0=0.36, k1=0.42, cuts=[0.402, 0.530, 0.668, 0.812], lift=0.020),
    "S": Petal(ys=0.490, tip=0.800, phi=17.0, k0=0.34, k1=0.42, cuts=[0.374, 0.464, 0.560, 0.662], lift=0.018),
}

def kind(p: int) -> str:
    return "L" if p % 2 == 0 else "S"

def _bez(p0: F64, p1: F64, p2: F64, p3: F64, n: int) -> F64:
    u: F64 = np.linspace(0, 1, n)[:, None]
    return (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u * u * p2 + u**3 * p3

_E: Final[dict[str, F64]] = {}

def petal_edge(k: str) -> F64:
    """right edge of a long ('L') or short ('S') petal from the root to the tip, (n,2)"""
    if k not in _E:
        q = KIND[k]

        def w(y: float) -> float:
            return y * math.tan(ALPHA) - MUL / math.cos(ALPHA)

        a = np.array([[w(y), y] for y in np.linspace(R0, q.ys, 36)])
        d = np.array([math.sin(ALPHA), math.cos(ALPHA)])
        p0 = a[-1]
        p3 = np.array([0, q.tip])
        f = math.radians(q.phi)
        t = np.array([-math.sin(f), math.cos(f)])
        h = q.tip - q.ys
        _E[k] = np.concatenate([a, _bez(p0, p0 + d * h * q.k0, p3 - t * h * q.k1, p3, 52)[1:]])
    return _E[k]

@overload
def half(k: str, y: float) -> float: ...
@overload
def half(k: str, y: F64) -> F64: ...
def half(k: str, y: float | F64) -> float | F64:
    e = petal_edge(k)
    return np.interp(y, e[:, 1], e[:, 0])

@overload
def cross(k: str, j: int, x: float) -> float: ...
@overload
def cross(k: str, j: int, x: F64) -> F64: ...
def cross(k: str, j: int, x: float | F64) -> float | F64:
    """height of cross lead j at |x|: a shallow chevron that climbs from the axis to the edge"""
    q = KIND[k]
    top = q.cuts[j] + q.lift
    return q.cuts[j] + q.lift * (np.clip(np.abs(x) / np.maximum(half(k, top), 1e-6), 0, 1.2)) ** 1.4

def meet(k: str, j: int) -> tuple[float, float]:
    """point where cross lead j reaches the edge"""
    y = KIND[k].cuts[j] + KIND[k].lift
    for _ in range(20):
        y = float(cross(k, j, half(k, y)))
    return float(half(k, y)), y

def cross_line(k: str, j: int, n: int = 41) -> F64:
    m = meet(k, j)[0]
    x = np.linspace(-m, m, n)
    return np.stack([x, cross(k, j, x)], 1)

def petal_path(k: str) -> F64:
    """closed outline of a petal, counter-clockwise, root arc first"""
    e = petal_edge(k)
    a = float(e[0, 0])
    lo = np.array([[x, math.sqrt(R0**2 + a**2 - x * x)] for x in np.linspace(-a, a, 9)])
    return np.concatenate([lo, e[1:], (e * [-1, 1])[::-1][1:-1]])

# ------------------------------------------------------------------ the heart
# an upright lancet on a foot, three panes on either side
# half width, foot, springing, apex
HA: Final[float] = 0.047
HB0: Final[float] = 0.150
HB1: Final[float] = 0.118
HB2: Final[float] = 0.222
# where the side leads leave the lancet | their angles on the rim
HY: Final[tuple[float, float]] = (0.050, -0.060)
HT: Final[tuple[float, float, float]] = (15.0, -20.0, -65.0)

def _circ(a0: float, a1: float, n: int = 18) -> F64:
    t = np.radians(np.linspace(a0, a1, n))
    return np.stack([np.cos(t), np.sin(t)], 1) * RH

def lancet_side(n: int = 20) -> F64:
    """right side of the lancet from the springing to the apex"""
    return _bez(np.array([HA, HB1]), np.array([HA, HB1 + 0.050]), np.array([0.012, HB2 - 0.030]), np.array([0, HB2]), n)

def heart_poly(k: int) -> F64:
    s = lancet_side()
    if k == 7:
        return np.concatenate([[[-HA, -HB0], [HA, -HB0], [HA, HB1]], s[1:], (s * [-1, 1])[::-1][1:]])
    if k == 3:
        return np.concatenate([[[HA, -HB0], [-HA, -HB0]], _circ(-180 - HT[2], -180 - HT[2] + 2 * (90 + HT[2]), 14)])
    top = np.concatenate([[[HA, HY[0]]], _circ(HT[0], 90, 26), s[::-1]])
    mid = np.concatenate([[[HA, HY[1]]], _circ(HT[1], HT[0]), [[HA, HY[0]]]])
    low = np.concatenate([[[HA, -HB0]], _circ(HT[2], HT[1]), [[HA, HY[1]]]])
    q = (top, mid, low)[k if k < 3 else 6 - k]
    return q if k < 3 else (q * [-1, 1])[::-1]

def heart_leads() -> list[tuple[F64, bool]]:
    """[(path, closed)] of the lead net of the heart"""

    def p(a: float) -> F64:
        return np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]) * RH

    ls: list[tuple[F64, bool]] = [(heart_poly(7), True), (np.array([[0, HB2], [0, RH]]), False)]
    for sx in (1, -1):
        ls += [(np.array([[HA, y], p(a)]) * [sx, 1], False) for y, a in ((HY[0], HT[0]), (HY[1], HT[1]), (-HB0, HT[2]))]
    return ls

# ------------------------------------------------------------------ one description for all 128
def key(i: int) -> tuple[str, int]:
    return ("H", i - PETALS) if i >= PETALS else (kind(i // RINGS), i % RINGS)

def angle(i: int) -> float:
    return 0.0 if i >= PETALS else 2 * math.pi * (i // RINGS) / N  # clockwise from the top

def reading(i: int) -> tuple[tuple[float, float], tuple[float, float]]:
    """(direction of the letters, up of the letters) in the space of the pane: petals carry their names along the
    axis, never upside down"""
    if i >= PETALS:
        return (1.0, 0.0), (0.0, 1.0)
    return ((0.0, 1.0), (-1.0, 0.0)) if i // RINGS < N // 2 else ((0.0, -1.0), (1.0, 0.0))

_P: Final[dict[tuple[str, int], F64]] = {}

def pane_poly(q: tuple[str, int], n: int = 20) -> F64:
    """closed outline (counter-clockwise) of pane shape q=('L'|'S', ring) or ('H', k) on the centre lines of the
    leads"""
    if q in _P:
        return _P[q]
    k, r = q
    if k == "H":
        ps = heart_poly(r)
    else:
        e = petal_edge(k)
        ms = [meet(k, j) for j in range(4)]

        def side(y0: float, y1: float) -> F64:
            y = np.linspace(y0, y1, n)
            return np.stack([half(k, y), y], 1)

        if r == 0:
            a = float(e[0, 0])
            lo = np.array([[x, math.sqrt(R0**2 + a**2 - x * x)] for x in np.linspace(-a, a, 9)])
            rt = side(R0, ms[0][1])
            ps = np.concatenate([lo, rt[1:], cross_line(k, 0)[::-1][1:-1], (rt * [-1, 1])[::-1][:-1]])
        elif r == 4:
            rt = np.concatenate([[ms[3]], e[e[:, 1] > ms[3][1]]])
            ps = np.concatenate([cross_line(k, 3), rt[1:], (rt * [-1, 1])[::-1][1:-1]])
        else:
            rt = side(ms[r - 1][1], ms[r][1])
            ps = np.concatenate([cross_line(k, r - 1), rt[1:], cross_line(k, r)[::-1][1:], (rt * [-1, 1])[::-1][1:-1]])
    _P[q] = ps
    return ps

def place(i: int, qs: F64) -> F64:
    """points of the space of pane i -> window plane (x right, y up)"""
    a = angle(i)
    x, y = qs[..., 0], qs[..., 1]
    return np.stack([x * math.cos(a) + y * math.sin(a), -x * math.sin(a) + y * math.cos(a)], -1)

def resample(ps: F64, step: float) -> F64:
    qs = np.concatenate([ps, ps[:1]])
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(qs, axis=0).T))]
    whole = float(d[-1])
    n = max(24, round(whole / step))
    s = np.linspace(0, whole, n, endpoint=False)
    return np.stack([np.interp(s, d, qs[:, 0]), np.interp(s, d, qs[:, 1])], 1)

def soften(ps: F64, step: float, sig: float) -> F64:
    """round the corners: gaussian along the arc"""
    from scipy.ndimage import gaussian_filter1d

    q = resample(ps, step)
    return np.stack([gaussian_filter1d(q[:, k], sig / step, mode="wrap") for k in (0, 1)], 1)

def segdist(qs: F64, ps: F64) -> F64:
    """distance of every point of qs to the closed outline ps"""
    a_all = ps
    bs = np.roll(ps, -1, 0)
    ab = bs - a_all
    t = np.clip(((qs[:, None] - a_all[None]) * ab[None]).sum(2) / ((ab**2).sum(1)[None] + 1e-18), 0, 1)
    return np.sqrt(((qs[:, None] - a_all[None] - t[..., None] * ab[None]) ** 2).sum(2)).min(1)

def inset(ps: F64, d: float) -> F64:
    """offset inwards, outline counter-clockwise, same number of points; folds at sharp corners collapse into the
    corner"""
    if d == 0:
        return ps.copy()
    t = np.roll(ps, -1, 0) - np.roll(ps, 1, 0)
    t /= np.hypot(*t.T)[:, None] + 1e-12
    q = ps + np.stack([-t[:, 1], t[:, 0]], 1) * d
    ok = segdist(q, ps) >= abs(d) * 0.985
    n = len(ps)
    if ok.all() or not ok.any():
        return q
    i = np.where(ok)[0]
    x = np.r_[i[-1] - n, i, i[0] + n]
    ys = np.concatenate([q[i[-1:]], q[i], q[i[:1]]])
    k = np.arange(n)
    return np.stack([np.interp(k, x, ys[:, c]) for c in (0, 1)], 1)

def inradius(ps: F64) -> float:
    lo: list[float] = ps.min(0).tolist()
    hi: list[float] = ps.max(0).tolist()
    x, y = np.meshgrid(np.linspace(lo[0], hi[0], 41), np.linspace(lo[1], hi[1], 41))
    qs = np.stack([x.ravel(), y.ravel()], 1)
    a_all, bs = ps, np.roll(ps, -1, 0)
    c = ((a_all[:, 1][None] > qs[:, 1:]) != (bs[:, 1][None] > qs[:, 1:])) & (
        qs[:, :1]
        < (bs[:, 0] - a_all[:, 0])[None] * (qs[:, 1:] - a_all[:, 1][None]) / ((bs[:, 1] - a_all[:, 1])[None] + 1e-15)
        + a_all[:, 0][None]
    )
    inn = c.sum(1) % 2 == 1
    return float(segdist(qs[inn], ps).max())

# ------------------------------------------------------------------ names
def names() -> list[str]:
    """the 128 names of tests/names.txt, read at build time; line n is pane n-1"""
    with open(ROOT + "/tests/names.txt", encoding="utf-8") as f:
        ls = [x.strip() for x in f if x.strip() and not x.startswith("#")]
    if len(ls) != 128 or HERO not in ls[-1]:
        raise ValueError("tests/names.txt: 128 names, let_there_be_light last")
    return ls

# ------------------------------------------------------------------ colours: transmission of 1 unit of glass, linear
def linear_rgb(h: str) -> F64:
    h = h.lstrip("#")
    c = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    return np.array([x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c])

GLASS: Final[dict[str, str]] = {
    "ivory": "#FFF0D2",
    "straw": "#FFDf9E",
    "honey": "#FFC566",
    "gold": "#FDAE3E",
    "amber": "#F8921F",
    "deep": "#F07A16",
    "orange": "#E8630F",
    "ember": "#DB4F0C",
}
RED: Final[str] = "#A8070F"

def tints(seed: int = 56, warmth: float = 1.0) -> F64:
    """(128,3) amber colour of every pane: ivory and straw at the heart, honey, amber, deep at the tips, with a few
    surprises"""
    r = np.random.default_rng(seed)
    ts = np.zeros((128, 3))
    k = ["ivory", "straw", "honey", "gold", "amber", "deep", "orange", "ember"]
    pos = [1.1, 2.0, 2.8, 3.5, 4.3]
    for i in range(128):
        if i >= PETALS:
            v = 0.75 + r.normal(0, 0.30)
        else:
            v = pos[i % RINGS] + (-0.40 if (i // RINGS) % 2 == 0 else 0.45) + r.normal(0, 0.42)
            u = r.random()
            v += 1.7 if u < 0.06 else -1.7 if u < 0.14 else 0
        v = float(np.clip(v * warmth, 0, 6.4 * min(1.0, warmth) ** 2))
        a = int(v)
        f = v - a
        ts[i] = linear_rgb(GLASS[k[a]]) * (1 - f) + linear_rgb(GLASS[k[min(a + 1, 7)]]) * f
    ts[HERO_I] = linear_rgb(GLASS["honey"]) * 0.45 + linear_rgb(GLASS["ivory"]) * 0.55
    return ts

# ------------------------------------------------------------------ text
# one signed distance field per pane, 128 cells in one atlas
CELL: Final[int] = 1024
COLS: Final[int] = 16
ROWS: Final[int] = 8
SPREAD: Final[float] = 14.0
FONT: Final[str] = ROOT + "/comp/fonts/Corm-600.ttf"

def text_box(i: int) -> tuple[tuple[float, float], float, float]:
    """field for the name: centre (pane space), length along the letters, height across them"""
    k, r = key(i)
    p = pane_poly((k, r))
    if k == "H":
        if r == 7:
            return (0.0, -0.018), 0.070, 0.235
        c = {0: (0.108, 0.128), 1: (0.143, -0.004), 2: (0.118, -0.118), 3: (0, -0.196)}[r if r < 4 else 6 - r]
        w, h = {0: (0.105, 0.085), 1: (0.150, 0.078), 2: (0.100, 0.075), 3: (0.130, 0.040)}[r if r < 4 else 6 - r]
        return ((c[0] if r < 4 else -c[0]), c[1]), w, h
    a, b = p[:, 1].min(), p[:, 1].max()
    lift = KIND[k].lift
    lo, hi = (a + (lift * 0.9 if r else 0.008), b - (lift * 1.1 if r < 4 else (b - a) * 0.34))
    y = (lo + hi) / 2
    w = 2 * min(half(k, lo), half(k, hi), half(k, y))
    return (0.0, y), (hi - lo) * 0.86, w * 0.74

def frame_of(i: int) -> tuple[float, float, float]:
    """square that the atlas cell covers in pane space: (cx,cy,side)"""
    p = pane_poly(key(i))
    a, b = p.min(0), p.max(0)
    return float((a[0] + b[0]) / 2), float((a[1] + b[1]) / 2), float(max(b - a) * 1.02)

def split(name: str, k: int) -> list[str]:
    """best break of a_name_with_parts into k lines of similar length; the underscore stays at the end of a line only
    between words"""
    w = name.split("_")
    n = len(w)

    def uneven(ls: list[str]) -> tuple[int, int]:
        m = max(map(len, ls))
        return m, sum((m - len(x)) ** 2 for x in ls)

    breaks = [(0, *c, n) for c in itertools.combinations(range(1, n), min(k, n) - 1)]
    return min(
        (["_".join(w[a:b]) + ("_" if b < n else "") for a, b in itertools.pairwise(c)] for c in breaks), key=uneven
    )

def _inside(qs: F64, ps: F64) -> Bools:
    """which points of qs lie inside the closed outline ps"""
    a_all, b = ps, np.roll(ps, -1, 0)
    c = ((a_all[:, 1][None] > qs[:, 1:]) != (b[:, 1][None] > qs[:, 1:])) & (
        qs[:, :1]
        < (b[:, 0] - a_all[:, 0])[None] * (qs[:, 1:] - a_all[:, 1][None]) / ((b[:, 1] - a_all[:, 1])[None] + 1e-15)
        + a_all[:, 0][None]
    )
    return c.sum(1) % 2 == 1

# per ring: what the lead, its shadow and the bevel take from the rim of a pane when it is seen from the side
CLEAR: Final[tuple[float, float, float, float, float]] = (0.0150, 0.0150, 0.0150, 0.0150, 0.0108)

class Block(NamedTuple):
    """How a name stands on its pane: height of the letters, its lines, the middle of them in pane space."""

    size: float
    lines: list[str]
    centre: tuple[float, float]

def _fit_heart(name: str, i: int, f: skia.Font, top: float) -> Block:
    """The panes of the heart are nearly boxes: as many lines as make the letters clearly bigger."""
    at, bw, bh = text_box(i)
    blocks: list[Block] = []
    for nl in (7,) if i == HERO_I else range(1, 6):
        ls = split(name, nl)
        w = max(f.measureText(x) for x in ls)
        z = min(bw / w * 100, bh / (len(ls) * 1.04 + 0.05), top)
        if not blocks or z > blocks[-1].size * 1.10:
            blocks.append(Block(z, ls, at))
    return blocks[-1]

def fit(name: str, i: int, tf: skia.Typeface) -> Block:
    """biggest letters whose every line lies wholly on the clear part of the pane. The pane is a wedge: the block may
    slide along it, and short lines may go where it is narrow"""
    from common.drawing import skia

    k, r = key(i)
    f = skia.Font(tf, 100)
    f.setSubpixel(True)
    top = 0.0322 if i == HERO_I else 0.0205
    if k == "H":
        return _fit_heart(name, i, f, top)
    (bx, by), _, _ = text_box(i)
    d, u = (np.array(q) for q in reading(i))
    p = inset(soften(pane_poly((k, r)), 0.0036, 0.0044), CLEAR[r])
    span = float(np.ptp(p[:, 1]))
    best = Block(0.0, [], (bx, by))
    score = -math.inf
    for nl in range(1, 6):
        ls = split(name, nl)
        w = [f.measureText(x) / 100 for x in ls]
        n = len(ls)
        y0 = 1.04 * (n - 1) / 2 - 0.24 - 1.04 * np.arange(n)  # base lines, in letter heights above the centre
        rs = np.concatenate(
            [
                np.stack([np.linspace(-a / 2, a / 2, 9), np.full(9, b + h)], 1)
                for a, b in zip(w, y0)
                for h in (-0.21, 0.68)
            ]
        )
        block = rs[:, :1] * d + rs[:, 1:] * u

        def ok(z: float, s: float, block: F64 = block) -> bool:
            return bool(_inside(np.array([bx, by + s]) + z * block, p).all())

        for s in (np.linspace(-0.24, 0.24, 25) * span).tolist():
            if not ok(max(1e-4, best.size * 1.0005), s):
                continue
            a, b = 0.0, top
            if ok(b, s):
                a = b
            else:
                for _ in range(16):
                    m = (a + b) / 2
                    a, b = (m, b) if ok(m, s) else (a, m)
            v = a * (1 - 0.35 * abs(s) / span) / (1.10 ** (nl - 1) if nl > 2 else 1.0)
            if v > score:
                best, score = Block(a, ls, (bx, by + s)), v
    return best

def typeface(path: str) -> skia.Typeface:
    from common.drawing import skia

    if (tf := skia.Typeface.MakeFromFile(path)) is None:
        raise FileNotFoundError(path)
    return tf

def draw_cell(name: str, i: int, px: int = 2048) -> tuple[U8, list[str], float]:
    """white letters on black, supersampled; they run along the petal (or upright in the heart)"""
    from common.drawing import skia

    cx, cy, sd = frame_of(i)
    k = px / sd
    sf = skia.Surface(px, px)
    c = sf.getCanvas()
    c.clear(skia.ColorBLACK)
    tf = typeface(FONT)
    z, ls, (bx, by) = fit(name, i, tf)
    z *= k
    f = skia.Font(tf, z)
    f.setSubpixel(True)
    f.setHinting(skia.FontHinting.kNone)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    p = skia.Paint(AntiAlias=True, Color=skia.ColorWHITE)
    lh = z * 1.04
    d, _u = reading(i)
    c.translate(px / 2 + (bx - cx) * k, px / 2 - (by - cy) * k)
    c.rotate(-math.degrees(math.atan2(d[1], d[0])))
    y0 = -lh * (len(ls) - 1) / 2 + z * 0.24
    for j, x in enumerate(ls):
        c.drawString(x, -f.measureText(x) / 2, y0 + j * lh, f, p)
    return np.asarray(sf.makeImageSnapshot().toarray())[..., 0].copy(), ls, z / k

def _mark(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()

def _shapes() -> list[tuple[str, dict[str, float | list[float]]]]:
    """The petals in the form in which they go into the names of the pictures: these must not change."""
    return sorted((k, asdict(q)) for k, q in KIND.items())

# what else of the drawing the names of the pictures depend on
_FRAME: Final[tuple[float | tuple[float, ...], ...]] = (RH, R0, MUL, HA, HB0, HB1, HB2, HY, HT)

def drawing_mark() -> str:
    """Return a name for the present drawing of the window, for pictures that are made from it."""
    return _mark(repr((_shapes(), *_FRAME)))[:6]

def atlas(force: bool = False) -> str:
    """-> path of the 8 bit distance atlas (.5 = edge, white inside). Cell of pane i: column i%16, row i//16 from the
    bottom"""
    ls = names()
    mark = _mark(json.dumps(ls) + repr((_shapes(), *_FRAME, CELL, SPREAD, CLEAR, "v8")))[:10]
    p = f"{CACHE}/engrave_{mark}.png"
    if os.path.exists(p) and not force:
        return p
    from scipy.ndimage import distance_transform_edt as edt

    a_all = np.zeros((ROWS * CELL, COLS * CELL), np.uint8)

    def one(i: int) -> tuple[int, F64]:
        g, _, _ = draw_cell(ls[i], i, CELL * 2)
        m = g > 127
        d = (edt(m) - edt(~m)) / 2
        d = d.reshape(CELL, 2, CELL, 2).mean((1, 3))
        return i, np.clip(d / SPREAD * 0.5 + 0.5, 0, 1) * 255 + 0.5

    with ThreadPoolExecutor(12) as ex:
        for i, d in ex.map(one, range(128)):
            r = ROWS - 1 - i // 16
            c = i % 16
            a_all[r * CELL : (r + 1) * CELL, c * CELL : (c + 1) * CELL] = d.astype(np.uint8)
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    Image.fromarray(a_all).save(p + ".tmp.png", compress_level=1)
    os.replace(p + ".tmp.png", p)
    return p

# ------------------------------------------------------------------ pattern of light
# which pane is hit at (x,z), as pictures
def pane_map(px: int = 2048, ext: float = 1.08, lead: float = 0.0042) -> Ints:
    """index picture: -1 nothing, else the pane number. (px,px) rows from the top; ext = half width in R"""
    from common.drawing import skia

    sf = skia.Surface(px, px)
    c = sf.getCanvas()
    c.clear(skia.ColorBLACK)
    k = px / 2 / ext
    c.translate(px / 2, px / 2)
    c.scale(k, -k)
    for i in range(128):
        p = place(i, inset(soften(pane_poly(key(i)), 0.0035, 0.004), lead))
        a = skia.Path()
        _ = a.addPoly([skia.Point(float(x), float(y)) for x, y in p], True)
        v = i + 1
        c.drawPath(a, skia.Paint(AntiAlias=False, Color=skia.Color(v, v, v)))
    return np.asarray(sf.makeImageSnapshot().toarray())[..., 0].astype(int) - 1

def caustics(px: int, ext: float, seed: int = 5) -> F64:
    """what uneven glass does to the light behind it: it gathers in threads and leaves thin places. mean 1, threads
    run roughly along the petals"""
    from scipy.ndimage import gaussian_filter, map_coordinates

    r = np.random.default_rng(seed)
    n = 512
    x, y = np.meshgrid(np.linspace(-ext, ext, px), np.linspace(ext, -ext, px))
    th = (np.arctan2(x, y) / (2 * np.pi)) % 1
    rr = np.hypot(x, y)

    def field(sx: float, sy: float) -> F64:
        g = gaussian_filter(r.standard_normal((n, n)), (sy, sx), mode="wrap")
        return g / g.std()

    a = map_coordinates(field(1.5, 26.0), [rr / ext * n * 0.5, th * n], order=1, mode="wrap")
    b = map_coordinates(field(9.0, 9.0), [(y / ext * 0.5 + 0.5) * n, (x / ext * 0.5 + 0.5) * n], order=1, mode="wrap")
    f = map_coordinates(field(3.2, 14.0), [rr / ext * n * 0.8, (th * 2 + 0.13 * b) * n], order=1, mode="wrap")
    k = np.exp(0.42 * a + 0.38 * b + 0.34 * f)
    return k / k.mean()

def slide(levels: F64, name: str, px: int = 1536, sat: float = 1.0, warmth: float = 1.0, caustic: float = 0.0) -> str:
    """The window as a slide for a projector. levels: (128,3) = amber, red, brightness per pane. Colours are linear,
    saved as sRGB png.
    -> path. caustic 0..1: the light is gathered in threads by the uneven glass (stored at 0.6 of its brightness so
    that the threads are not cut off: give the lamp 1.65 times the power)."""
    lv = np.asarray(levels, float)[None]
    out = f"{CACHE}/slide_{name}_{_slide_mark(lv, px, sat, warmth, caustic)}.png"
    _paint(lv, [out], px, sat, warmth, caustic)
    return out

def slides(
    levels: F64, name: str, px: int = 1536, sat: float = 1.0, warmth: float = 1.0, caustic: float = 0.0
) -> list[str]:
    """slide() for a sequence: levels (F,128,3) -> list of paths"""
    lv = np.asarray(levels, float)
    mark = _slide_mark(lv, px, sat, warmth, caustic)
    out = [f"{CACHE}/slide_{name}_{mark}_{k:04d}.png" for k in range(len(lv))]
    _paint(lv, out, px, sat, warmth, caustic)
    return out

# half width of a slide in R, softness of its lines in R, seed of its colours, half width of the dark lines between the
# panes
EXT: Final[float] = 1.08
_BLUR: Final[float] = 0.0035
_SEED: Final[int] = 56
_LEAD: Final[float] = 0.0042

def _slide_mark(lv: F64, px: int, sat: float, warmth: float, caustic: float) -> str:
    look = (px, EXT, _BLUR, _SEED, sat, warmth, _shapes(), RH, R0, MUL, HA, RED, sorted(GLASS.items()), _LEAD)
    text = repr((*look, drawing_mark(), "v8", *((caustic, "c3") if caustic else ())))
    return hashlib.md5(lv.astype("f4").tobytes() + text.encode()).hexdigest()[:10]

def _paint(lv: F64, out: list[str], px: int, sat: float, warmth: float, caustic: float) -> None:
    """Paint one slide for every moment of lv, unless they are there already."""
    if all(os.path.exists(p) for p in out):
        return
    from PIL import Image
    from scipy.ndimage import gaussian_filter

    t = tints(_SEED, warmth)
    red = linear_rgb(RED)
    m = pane_map(px, EXT, _LEAD)
    b = _BLUR * px / 2 / EXT
    r = np.hypot(*np.meshgrid(np.linspace(-EXT, EXT, px), np.linspace(-EXT, EXT, px)))
    hb = np.clip(1.30 - 0.45 * r, 0.7, 1.4)
    hb = (hb if not caustic else hb * (1 - caustic + caustic * caustics(px, EXT)) * 0.6)[..., None]
    for k, p in enumerate(out):
        cs = np.zeros((129, 3))
        a, rd, g = lv[k].T
        cs[1:] = (t * a[:, None] + red * rd[:, None] * (1 - a[:, None])) * g[:, None]
        lum: F64 = cs @ np.array([0.2126, 0.7152, 0.0722])
        cs = lum[:, None] + (cs - lum[:, None]) * sat
        light: F64 = np.clip(cs, 0, None)[m + 1] * hb
        light = np.stack([gaussian_filter(light[..., c], b) for c in range(3)], -1)
        light = np.clip(light, 0, 1)
        es = np.where(light <= 0.0031308, light * 12.92, 1.055 * np.maximum(light, 1e-9) ** (1 / 2.4) - 0.055)
        Image.fromarray((es * 255 + 0.5).astype("u1")).save(p, compress_level=1)

def pane(col: tuple[float, float, float] = (1.0, 0.885, 0.70)) -> str:
    """slide of one single even pane, for a face: the bars that cross it belong to sweep_her(bars=)"""
    out = f"{CACHE}/pane_" + "_".join(str(int(c * 1000)) for c in col) + ".png"
    return out if os.path.exists(out) else _save(np.ones((8, 8, 3)) * np.asarray(col), out)

def _save(picture: F64, out: str) -> str:
    from PIL import Image

    light = np.clip(picture, 0, 1)
    es = np.where(light <= 0.0031308, light * 12.92, 1.055 * np.maximum(light, 1e-9) ** (1 / 2.4) - 0.055)
    Image.fromarray((es * 255 + 0.5).astype("u1")).save(out)
    return out

def beams(
    name: str = "shafts",
    px: int = 2048,
    ext: float = 1.08,
    seed: int = 7,
    heart: float = 1.0,
    veil: float = 0.045,
    size: float = 1.0,
    force: bool = False,
) -> str:
    """slide for the haze only, to be used with light from high up and far away: twenty-four thin round shafts that
    pass BETWEEN the petals, no two alike, one strong upright shaft through the lancet
    in the middle, and a breath of the glass colours. Parallel light makes slender bars of it that end on the floor -
    never a wheel of wedges."""
    from scipy.ndimage import gaussian_filter

    out = f"{CACHE}/{name}_{px}_{seed}_{int(heart * 100)}_{int(veil * 1000)}_{int(size * 100)}_{drawing_mark()}.png"
    if os.path.exists(out) and not force:
        return out
    r_ = np.random.default_rng(seed)
    x, y = np.meshgrid(np.linspace(-ext, ext, px), np.linspace(ext, -ext, px))
    i_all: F64 = np.zeros((px, px, 3))
    iv = np.array([1.0, 0.90, 0.72])
    am = np.array([1.0, 0.62, 0.26])
    for k in range(N):
        a = 2 * math.pi * (k + 0.5) / N + r_.normal(0, 0.012)
        r = r_.uniform(0.62, 0.95)
        s_ = size * r_.uniform(0.0070, 0.0165)
        m = r_.uniform(0.35, 1.0) ** 1.2
        d = np.hypot(x - math.sin(a) * r, y - math.cos(a) * r)
        w = r_.uniform(0, 0.55)
        i_all += (np.clip((s_ - d) / (s_ * 0.55) + 0.5, 0, 1) * m)[..., None] * (iv * (1 - w) + am * w)
    ms = pane_map(px, ext)
    i_all += (ms == HERO_I)[..., None] * iv * heart * 0.80
    ts = np.concatenate([np.zeros((1, 3)), tints(seed=56)])
    i_all += ts[ms + 1] * veil
    return _save(np.stack([gaussian_filter(i_all[..., c], 1.6) for c in range(3)], -1), out)

def rays(pane: int = HERO_I, px: int = 1536, ext: float = 1.08, n: int = 90, seed: int = 3, force: bool = False) -> str:
    """slide of one single pane, broken into fine rays that leave its middle: the light that bursts through when it
    closes"""
    from scipy.ndimage import gaussian_filter

    out = f"{CACHE}/rays_{pane}_{px}_{n}_{seed}_{drawing_mark()}.png"
    if os.path.exists(out) and not force:
        return out
    r_ = np.random.default_rng(seed)
    x, y = np.meshgrid(np.linspace(-ext, ext, px), np.linspace(ext, -ext, px))
    m = (pane_map(px, ext) == pane).astype(float)
    c0 = place(pane, np.array([frame_of(pane)[:2]]))[0]
    th: F64 = (np.arctan2(x - c0[0], y - c0[1]) / (2 * np.pi) * n) % n
    k = r_.random(n) ** 3.2
    k = np.append(k, k[0])
    f = 0.02 + 1.35 * np.interp(th, np.arange(n + 1), k)
    return _save(
        picture=(gaussian_filter(m, 1.0) * f)[..., None] * (tints()[pane] * 0.45 + np.array([1.0, 0.88, 0.62]) * 0.55),
        out=out,
    )

PLAN_EXT: Final[float] = 1.6
# the sun moves 15 degrees from one to the next; 0 = spring equinox
TERMS: Final[tuple[str, ...]] = tuple(
    "春分 清明 谷雨 立夏 小满 芒种 夏至 小暑 大暑 立秋 处暑 白露 秋分 寒露 霜降 立冬 小雪 大雪 冬至 小寒 大寒 立春 雨水 惊蛰".split()
)

def plan(px: int = 8192, force: bool = False) -> str:
    """the construction drawing under the window (pencil on ivory): the twenty-four directions with the solar terms,
    outlines of all panes, and in every empty field the number of its test. white = line"""
    from common.drawing import skia

    from PIL import Image
    from scipy.ndimage import maximum_filter

    k_ = _mark(repr((names(), _shapes(), *_FRAME, px, PLAN_EXT, "v7")))[:10]
    out = f"{CACHE}/plan_{k_}.png"
    if os.path.exists(out) and not force:
        return out
    sf = skia.Surface(px, px)
    c = sf.getCanvas()
    c.clear(skia.ColorBLACK)
    k = px / 2 / PLAN_EXT
    c.translate(px / 2, px / 2)
    r = np.random.default_rng(5)

    def pen(w: float, a: float, dash: tuple[int, ...] | None = None) -> skia.Paint:
        p = skia.Paint(
            AntiAlias=True,
            Color=skia.Color(255, 255, 255, int(a * 255)),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=w,
            StrokeCap=skia.Paint.kRound_Cap,
        )
        if dash:
            p.setPathEffect(skia.DashPathEffect.Make(list(dash), 0))
        return p

    for q, w, a, d in (
        (RH, 2.2, 0.8, None),
        (R0, 1.6, 0.6, None),
        (0.80, 1.3, 0.5, (34, 9, 5, 9)),
        (1.0, 1.6, 0.65, (34, 9, 5, 9)),
        (1.008, 2.2, 0.8, None),
        (1.092, 2.6, 0.9, None),
        (1.27, 1.3, 0.5, (40, 12)),
        (1.47, 1.2, 0.45, None),
    ):
        c.drawCircle(0, 0, q * k, pen(w, a, d))
    for j in range(2 * N):
        x, y = math.sin(math.pi * j / N), -math.cos(math.pi * j / N)
        whole = j % 2 == 0
        b = 1.55 if whole else 1.10
        line = pen(1.4, 0.55) if whole else pen(1.1, 0.42, (30, 8, 4, 8))
        c.drawLine(x * R0 * k, y * R0 * k, x * b * k, y * b * k, line)
    it = typeface(ROOT + "/comp/fonts/Corm-It500.ttf")
    so = typeface(ROOT + "/comp/fonts/Song-500.ttf")

    def font(t: skia.Typeface, z: float) -> skia.Font:
        f = skia.Font(t, z * k)
        f.setSubpixel(True)
        return f

    f1, f2, f3, fc = font(it, 0.050), font(it, 0.034), font(it, 0.036), font(so, 0.042)

    def ink(a: float) -> skia.Paint:
        return skia.Paint(AntiAlias=True, Color=skia.Color(255, 255, 255, int(a * 255)))

    for i in range(128):
        _ = c.save()
        c.rotate(math.degrees(angle(i)))
        a = skia.Path()
        _ = a.addPoly([skia.Point(float(x * k), float(-y * k)) for x, y in pane_poly(key(i))], True)
        c.drawPath(a, pen(1.9, 0.8))
        (bx, by), _, _ = text_box(i)
        d, _ = reading(i)
        c.translate(bx * k, -by * k)
        c.rotate(-math.degrees(math.atan2(d[1], d[0])))
        f = f2 if (i < PETALS and i % RINGS == 0) or i in (123,) else f1
        t = str(i + 1)
        c.drawString(t, -f.measureText(t) / 2, f.getSize() * 0.30, f, ink(0.72))
        c.restore()
    for p in range(N):
        _ = c.save()
        c.rotate(360 * p / N)
        t = TERMS[p]
        c.drawString(t, -fc.measureText(t) / 2, -1.345 * k, fc, ink(0.80))
        t = f"{15 * p}°"
        c.drawString(t, 0.012 * k, -1.19 * k, f3, ink(0.7))
        c.restore()
    for t, x, y in (
        ("24 × 5 + 8 = 128", 0.80, -1.46),
        ("R = 13.00 m", -1.16, -1.46),
        ("one name in every pane", -1.30, 1.50),
    ):
        c.drawString(t, x * k, y * k, f1, ink(0.8))
    for _ in range(40):
        x, y = r.uniform(-1.5, 1.5, 2) * k
        a = r.uniform(0, 6.28)
        ls = r.uniform(0.01, 0.05) * k
        c.drawLine(x, y, x + math.cos(a) * ls, y + math.sin(a) * ls, pen(1.2, 0.25))
    a_all = np.asarray(sf.makeImageSnapshot().toarray())[..., 0]
    Image.fromarray(a_all).save(out, compress_level=1)
    bs = maximum_filter(a_all, 7)
    bs = bs.reshape(px // 4, 4, px // 4, 4).mean((1, 3))
    Image.fromarray(np.clip(bs * 1.25, 0, 255).astype("u1")).save(out.replace(".png", "_far.png"))
    return out

def look() -> None:
    """Draw the layout of the panes and a few engraved cells, to judge them by eye."""
    from common.drawing import skia

    from PIL import Image

    px = 1500
    sf = skia.Surface(px, px)
    c = sf.getCanvas()
    c.clear(skia.Color(18, 14, 13))
    k = px / 2 / 1.12
    c.translate(px / 2, px / 2)
    c.scale(k, -k)
    ts = tints()

    def enc(x: float) -> int:
        return int(255 * min(1, max(0, (12.92 * x if x < 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055))))

    for i in range(128):
        p = place(i, inset(soften(pane_poly(key(i)), 0.0025, 0.003), 0.0032))
        a = skia.Path()
        _ = a.addPoly([skia.Point(float(x), float(y)) for x, y in p], True)
        r, g, b = (enc(float(x)) for x in ts[i])
        c.drawPath(a, skia.Paint(AntiAlias=True, Color=skia.Color(r, g, b)))
    Image.fromarray(np.asarray(sf.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType))[..., :3]).save(
        CACHE + "/layout.png"
    )
    ls = names()
    cells = Image.new("L", (2048, 1536))
    for j, i in enumerate((0, 1, 2, 3, 4, 5, 60, 63, 120, 121, 122, 127)):
        cells.paste(Image.fromarray(draw_cell(ls[i], i, 512)[0]), ((j % 4) * 512, (j // 4) * 512))
    cells.save(CACHE + "/cells.png")
    say(atlas(), plan(), beams(), rays())

if __name__ == "__main__":
    look()
