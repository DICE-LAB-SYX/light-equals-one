from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
import math
import os
import sys
from typing import ClassVar, Final, Literal, final

from common.drawing import skia
from common.kinds import F32, F64, U8, Ints, f32
from common.paths import ROOT
from common.say import say

import numpy as np

R: Final[str] = ROOT

SHEET: Final[tuple[float, float]] = (297.0, 210.0)
EMB: Final[tuple[float, float, float]] = (
    0.0,
    -24.0,
    36.0,
)  # the engraved plan: centre, radius of the long districts (1000 m in the city: 1 mm = 27.8 m)
FONTS: Final[str] = R + "/comp/fonts/"
NP: Final[int] = 24  # districts: twelve long, twelve short. 24, never 16 (FILM_BIBLE, "The number 24")
NA: Final[float] = 2 * math.pi / NP
# ------------------------------------------------------------------ layout of the page (mm)
STAFF: Final[float] = 1.75  # distance of two staff lines
# outline of the figure four of the time signature, in distances of two staff lines
FOUR: Final[tuple[tuple[float, float], ...]] = (
    (0.18, 1.94),
    (0.62, 1.94),
    (-0.52, 0.70),
    (0.12, 0.70),
    (0.12, 1.10),
    (0.60, 1.42),
    (0.60, 0.70),
    (0.92, 0.70),
    (0.92, 0.46),
    (0.60, 0.46),
    (0.60, 0.20),
    (0.86, 0.06),
    (-0.14, 0.06),
    (0.12, 0.20),
    (0.12, 0.46),
    (-0.92, 0.46),
    (-0.92, 0.66),
)
STAVES: Final[list[float]] = [3.0, -15.0, -33.0, -51.0, -69.0, -87.0]  # middle line of every staff
MARG: Final[float] = 139.0  # staves run to +-MARG
GAP: Final[float] = 43.5  # the staves stop at this distance from the axis of the flower

def ss(a: float, b: float, x: F64) -> F64:
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)

@cache
def face(n: str) -> skia.Typeface:
    if (made := skia.Typeface.MakeFromFile(FONTS + n)) is None:
        raise FileNotFoundError(FONTS + n)
    return made

# ------------------------------------------------------------------ the stars: a self-similar field
# 24 logarithmic arms of blank paper, between them 24 strokes of ink that run out into the avenues
# quay of the citadel island; feet of the districts beyond the ring canal (km, as in empire_city.py: RC, R0)
CIT: Final[float] = 0.212
FOOT: Final[float] = 0.262
R1: Final[float] = 0.182  # here the strokes have straightened
NIGHT: Final[float] = 0.104  # the ink is closed up to here
OPEN: Final[float] = 0.050  # then the strokes thin out over this distance

def axis(k: int | Ints) -> F64:
    # direction of district k: counted from the grand canal in the south, like in the city
    return -math.pi / 2 + (np.asarray(k) + 0.5) * NA

def arm_angle(r: F64, c: float = 1.12, w: float = 0.11) -> F64:
    """angle offset of an arm at radius r: logarithmic spiral inside, radial outside"""
    q = np.log(R1 / np.maximum(r, 1e-9))
    return c * (q + np.sqrt(q * q + w * w)) / 2

def share(r: F64) -> F64:
    """half width of an ink stroke in parts of the 15 degree sector: .5 = closed night"""
    return 0.5 * np.exp(-((np.maximum(np.asarray(r, float) - NIGHT, 0) / OPEN) ** 1.25))

def stars(seed: int = 56) -> F64:
    """-> x,y,rad (district radii), kind 0 dust, 1 star, 2 bright star, 3 gold core. Every size grows with the radius,
    so that every scale looks alike."""
    g = np.random.default_rng(seed)
    out: list[F64] = []

    def add(r: F64, th: F64, s: F64, kind: int) -> None:
        out.append(np.stack([r * np.cos(th), r * np.sin(th), s, np.full(len(r), float(kind))], 1))

    def field(n: int, lo: float, hi: float, k0: float, k1: float, arm: float, kind: int, wide: float = 0.16) -> None:
        """equal numbers per octave of radius; the share `arm` of them gathers in the arms (none close to the centre:
        there it is just a sky)"""
        r = np.exp(g.uniform(math.log(lo), math.log(hi), n))
        th = g.uniform(0, 2 * math.pi, n)
        a = g.integers(0, NP, n)
        f = g.normal(0, 1, n) * wide * (1 + 0.35 * np.sin(5 * np.log(r) + a * 2.4))
        keep = g.random(n) < ss(-6.4, -3.6, np.log(r)) * arm
        th = np.where(keep, a * NA + arm_angle(r) + f * NA, th)
        add(r, th, r * k0 * (k1 / k0) ** (g.random(n) ** 2.2), kind)

    field(13300, 0.00002, 0.205, 0.0011, 0.0030, 0.80, 0)
    field(6650, 0.00002, 0.20, 0.0022, 0.0050, 0.92, 1)
    field(770, 0.00004, 0.165, 0.0046, 0.0086, 0.60, 2)
    # the body of the arms: fine stipple, densest on the crest
    n = 56000
    r = 0.022 * (0.205 / 0.022) ** (g.random(n) ** 0.80)
    a = g.integers(0, NP, n)
    w = 0.125 * (1 + 0.30 * np.sin(6 * np.log(r) + a * 2.1))
    th = a * NA + arm_angle(r) + g.normal(0, 1, n) * w * NA
    add(r, th, r * (0.0016 + 0.0036 * g.random(n) ** 2.6), 0)
    # the core: a sunflower head, r = c sqrt(n), theta = n 137.508 degrees
    n = np.arange(3, 5200)
    r = 0.00112 * np.sqrt(n)
    add(
        r=r + g.normal(0, 0.00016, len(n)),
        th=n * math.radians(137.50776) + g.normal(0, 0.00016, len(n)) / r,
        s=0.00050 * (1 - ss(0.050, 0.082, r) * 0.75) * (0.45 + 0.85 * g.random(len(n)) ** 1.6),
        kind=3,
    )
    return np.concatenate(out)

def soot(seed: int = 24) -> F64:
    """ink dots on the open paper beside the strokes: the engraver's way from black to white. -> x,y,rad"""
    g = np.random.default_rng(seed)
    n = 26000
    r = 0.114 + 0.088 * g.random(n) ** 1.15
    a = g.integers(0, NP, n)
    d = np.abs(g.normal(0, 1, n)) * 0.150
    sg = np.where(g.random(n) < 0.5, -1, 1)
    th = axis(a) + arm_angle(r) + sg * (share(r) + d) * NA
    k = d * 2 + share(r) < 0.62
    r, th, d = r[k], th[k], d[k]
    return np.stack(
        [r * np.cos(th), r * np.sin(th), r * (0.0016 + 0.0034 * g.random(len(r)) ** 1.8) * (1.25 - 1.6 * d)], 1
    )

@cache
def star_table() -> F64:
    return stars()

@cache
def soot_table() -> F64:
    return soot()

# ------------------------------------------------------------------ the districts
@final
@dataclass(slots=True, frozen=True)
class District:
    """radii of foot, greatest width and tip, place and radius of the square, and the outline: distance from the
    tower and half the width there"""

    r0: float
    rm: float
    r1: float
    sq: float
    rs: float
    way: F64
    flank: F64

def _district(rm: float, r1: float, sw: float, sq: float, rs: float) -> District:
    """the same outline as empire_city._table: a sector less half a canal, then two flanks that meet in a point"""
    r = np.linspace(FOOT, r1, 1200)

    def canal(q: F64 | float) -> F64:
        return np.asarray(np.interp(q, [0.262, 0.420, 0.690, 0.820, 1.0], [0.015, 0.023, 0.035, 0.033, 0.033]))

    h = math.pi / NP
    w: F64 = (r * math.sin(h) - canal(r)) / math.cos(h)
    m = float(rm * math.sin(h) - canal(rm)) / math.cos(h)
    t = np.clip((r - rm + 0.06) / (r1 - rm + 0.06), 0, 1)
    c = m * sw * (1 - t**1.9)
    q = np.clip(0.018 - np.abs(w - c), 0, None) / 0.018
    w = np.maximum(np.minimum(w, c) - q * q * 0.0045, 0)
    x: F64 = np.arange(-80, 81) * (r[1] - r[0])
    k: F64 = np.exp(-0.5 * (x / 0.017) ** 2)
    k /= k.sum()
    w = np.convolve(np.pad(w, 80, "reflect", reflect_type="odd"), k, "valid")
    w[-1] = 0
    return District(r0=FOOT, rm=rm, r1=r1, sq=sq, rs=rs, way=r, flank=np.maximum(w, 0))

# tip, greatest width, swelling: empire_city.SHAPES
LONG: Final[District] = _district(rm=0.742, r1=1.000, sw=1.05, sq=0.712, rs=0.0200)
SHORT: Final[District] = _district(rm=0.620, r1=0.822, sw=1.02, sq=0.594, rs=0.0155)

def dist(k: int) -> District:
    return LONG if k % 2 else SHORT

def half(d: District, r: F64 | float, inset: float = 0.0) -> F64:
    """half width of a district at distance r from the tower"""
    return np.maximum(np.interp(np.asarray(r, float), d.way, d.flank) - inset, 0)

def petal(k: int, inset: float = 0.0, n: int = 72) -> F64:
    """outline of district k, open at the foot, pointed at the tip"""
    d = dist(k)
    r = np.concatenate(
        [
            np.linspace(d.r0 + inset, d.rm, n // 2, endpoint=False),
            d.rm + (d.r1 - d.rm) * np.linspace(0, 1, n) ** 0.80,
        ]
    )
    w = half(d, r, inset)
    e = np.flatnonzero(w <= 0)
    e = e[0] + 1 if len(e) else len(r)
    r, w = r[:e], w[:e]
    ps = np.stack([r, w], 1)
    ps = np.concatenate([ps, (ps * [1, -1])[::-1][1:]])
    return turn(ps, k)

def turn(ps: F64 | Sequence[tuple[float, float]], k: int) -> F64:
    a = float(axis(k))
    c, s = math.cos(a), math.sin(a)
    return np.asarray(ps, float) @ np.array([[c, s], [-s, c]])

def poly(ps: F64 | Sequence[tuple[float, float]], close: bool = True) -> skia.Path:
    p = skia.Path()
    _ = p.moveTo(float(ps[0][0]), float(ps[0][1]))
    for x, y in ps[1:]:
        _ = p.lineTo(float(x), float(y))
    if close:
        _ = p.close()
    return p

# breadth of the quay and of half an avenue, distance of two lines of the hatching
QUAY: Final[float] = 0.0105
AVENUE: Final[float] = 0.0062
HATCH: Final[float] = 0.0045

type Line = tuple[float, float, float, float]

@final
@dataclass(slots=True, frozen=True)
class Block:
    """straight lines, a row of x0,y0,x1,y1 for each; the hatching in three depths, every second line on its own"""

    even: tuple[F64, F64, F64]
    odd: tuple[F64, F64, F64]
    street: F64
    avenue: F64
    axis: F64

@cache
def _block(k: int) -> Block:
    """streets and houses of district k as line lists, made once"""
    d = dist(k)
    g = np.random.default_rng(100 + k)
    q, av, e, st, slope = QUAY, AVENUE, HATCH, 0.0335, 0.62
    tip = d.r1 - 0.062

    def turned_line(qs: list[Line]) -> F64:
        if not qs:
            return np.zeros((0, 4))
        return np.concatenate([turn(np.asarray(qs, float)[:, :2], k), turn(np.asarray(qs, float)[:, 2:4], k)], 1)

    ax = float(axis(k))
    hs: list[Line] = []
    even: tuple[list[Line], list[Line], list[Line]] = ([], [], [])
    odd: tuple[list[Line], list[Line], list[Line]] = ([], [], [])

    def ray(x: float) -> float:
        """a side street runs from the avenue forwards to the quay: where does it end?"""
        y = np.linspace(av, 0.09, 60)
        m = np.flatnonzero(y >= half(d, x + (y - av) * slope, q))
        return float(y[m[0]]) if len(m) else 0.09

    for sg in (1, -1):
        tone = float(np.clip(0.62 - 0.55 * math.cos(ax + sg * math.pi / 2 - math.radians(128)), 0.10, 1.0))
        i_ = 0 if tone < 0.45 else 1 if tone < 0.75 else 2
        u0 = d.r0 + 0.012 + (0 if sg > 0 else st * 0.5)  # the lamp stands at the upper left
        for i in range(int((tip - d.r0 - 0.01) / st) + 1):
            x0 = u0 + i * st
            if x0 >= tip:
                break
            y1 = ray(x0)
            hs.append((x0, sg * av, x0 + (y1 - av) * slope, sg * y1))
            if g.random() < 0.10:
                continue  # a garden: left open
            for m in range(int(st * 0.80 / e)):
                x = x0 + 0.0048 + m * e
                if x >= tip:
                    break
                y1 = ray(x)
                y0 = av + 0.0022
                if y1 - y0 < 0.004:
                    continue
                # a lane between two rows of houses
                cut = y0 + (y1 - y0) * (0.52 + 0.10 * g.normal()) if (i + k) % 3 else None
                for a_, b_ in (
                    ((y0, y1 - 0.0022),) if cut is None else ((y0, cut - 0.0016), (cut + 0.0016, y1 - 0.0022))
                ):
                    if b_ > a_:
                        (odd if m % 2 else even)[i_].append(
                            (x + (a_ - av) * slope, sg * a_, x + (b_ - av) * slope, sg * b_)
                        )
    return Block(
        even=(turned_line(even[0]), turned_line(even[1]), turned_line(even[2])),
        odd=(turned_line(odd[0]), turned_line(odd[1]), turned_line(odd[2])),
        street=turned_line(hs),
        avenue=turned_line([(d.r0 - 0.004, y, tip, y) for y in (-av, av)]),
        axis=turned_line([(d.r0 - 0.004, 0, tip, 0)]),
    )

def _sheet(w: int, h: int) -> skia.Surface:
    if (made := skia.Surface.MakeRasterN32Premul(w, h)) is None:
        raise MemoryError(f"no canvas of {w} x {h}")
    return made

@final
class Draw:
    """ink on paper: alpha canvas (A8 would do, N32 keeps the text path simple). White = ink."""

    def __init__(self, w: int, h: int, ms: F64) -> None:
        self.w: int = w
        self.h: int = h
        self.matrix: F64 = np.asarray(ms, float)
        self.sf: skia.Surface = _sheet(w, h)
        self.c: skia.Canvas = self.sf.getCanvas()
        self.c.clear(0)
        m = skia.Matrix()
        _ = m.setAll(*[float(v) for v in self.matrix.ravel()])
        self.c.concat(m)
        j: F64 = self.matrix[:2, :2] - np.outer(self.pt(EMB[0], EMB[1]), self.matrix[2, :2])
        j = j / (self.matrix[2] @ np.array([EMB[0], EMB[1], 1]))
        self.scale: float = math.sqrt(abs(np.linalg.det(j)))  # px per mm at the emblem

    def pt(self, x: float, y: float) -> F64:
        q: F64 = self.matrix @ np.array([x, y, 1.0])
        return q[:2] / q[2]

    def pen(
        self, a: float = 1.0, stroke: float = 0, erase: bool = False, blur: int = 0, cap: bool = False
    ) -> skia.Paint:
        p = skia.Paint(AntiAlias=True, Color4f=skia.Color4f(1, 1, 1, float(max(0, min(1, a)))))
        if stroke:
            p.setStyle(skia.Paint.kStroke_Style)
            p.setStrokeWidth(float(stroke))
            p.setStrokeJoin(skia.Paint.kRound_Join)
        if cap:
            p.setStrokeCap(skia.Paint.kRound_Cap)
        if erase:
            p.setBlendMode(skia.BlendMode.kDstOut)
        if blur:
            p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
        return p

    def arr(self) -> U8:
        im = self.sf.makeImageSnapshot()
        info = skia.ImageInfo.Make(self.w, self.h, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType)
        buf = np.empty((self.h, self.w, 4), np.uint8)
        _ = im.readPixels(info, buf, self.w * 4, 0, 0)
        return buf

    def mask(self) -> F32:
        return self.arr()[..., 3].astype(np.float32) / np.float32(255)

    # -------------------------------------------------------------- the plan of the city
    def lines(self, qs: F64 | list[F64], w: float, a: float = 1.0, erase: bool = False) -> None:
        """many short straight lines with one pen; qs = [(x0,y0,x1,y1), ...]"""
        if len(qs):
            self.c.drawPoints(
                skia.Canvas.kLines_PointMode,
                [skia.Point(float(x), float(y)) for q in qs for x, y in (q[:2], q[2:])],
                self.pen(a, stroke=w, erase=erase),
            )

    def emblem(self, ink: float = 1.0, star: bool = True, rings: bool = True) -> None:
        c = self.c
        cx, cy, rr = EMB
        _ = c.save()
        c.translate(cx, cy)
        c.scale(rr, rr)
        px = 1 / (self.scale * rr)
        far = self.window()
        big = max(abs(v) for v in far)  # what can be seen at all, in district radii
        if big > 0.19:
            u = skia.Path()
            for k in range(NP):
                _ = u.addPath(poly(petal(k)))
            # the sea: lines that follow the shore, ever lighter, as on old charts
            for d, t, a in ((0.0600, 0.0022, 0.42), (0.0385, 0.0028, 0.58), (0.0195, 0.0036, 0.78)):
                c.drawPath(u, self.pen(ink * a, stroke=2 * d + t))
                c.drawPath(u, self.pen(1, stroke=2 * d - t, erase=True))
            c.drawPath(u, self.pen(1, erase=True))
            for k in range(NP):
                self.district(k, ink, px)
            c.drawPath(u, self.pen(ink, stroke=max(0.0078, 0.9 * px)))
            # the citadel island in its ring canal, 24 bridges
            c.drawCircle(0, 0, FOOT - 0.0045, self.pen(1, erase=True))
            c.drawCircle(0, 0, CIT, self.pen(ink, stroke=max(0.0058, 0.8 * px)))
            c.drawCircle(0, 0, CIT + 0.0130, self.pen(ink * 0.75, stroke=0.0020))
            c.drawCircle(0, 0, CIT + 0.0290, self.pen(ink * 0.55, stroke=0.0016))
            self.lines([turn([(CIT - 0.002, 0), (FOOT + 0.004, 0)], k).ravel() for k in range(NP)], 0.0135, 1, True)
            rails = [(CIT - 0.002, FOOT + 0.006, y) for y in (-0.0062, 0.0062)]
            self.lines([turn([(a, y), (b, y)], k).ravel() for k in range(NP) for a, b, y in rails], 0.0030, ink)
            # the four gates on the grand canal (empire_city.GATE_R)
            for r, o in ((0.690, 0.0230), (0.561, 0.0190), (0.432, 0.0145), (0.303, 0.0102)):
                c.drawLine(-o, -r, o, -r, self.pen(ink, stroke=0.0050))
                for x in (-o, o):
                    c.drawRect(skia.Rect.MakeLTRB(x - 0.0052, -r - 0.0068, x + 0.0052, -r + 0.0068), self.pen(ink))
        # the night: closed ink in the middle, 24 strokes that thin out until they meet the bridges
        c.drawCircle(0, 0, NIGHT + 0.002, self.pen(ink))
        r = NIGHT + (CIT - 0.004 - NIGHT) * np.linspace(0, 1, 90)
        h = (share(r) * NA + 0.0010 / r) * (1 - ss(CIT - 0.026, CIT, r) ** 2)
        m = arm_angle(r)
        g = np.random.default_rng(4)
        for k in range(NP):
            j = 1 + 0.10 * np.interp(np.arange(90), np.linspace(0, 89, 16), g.normal(0, 1, 16)) * ss(
                a=NIGHT + 0.008, b=NIGHT + 0.035, x=r
            )
            a, b = axis(k) + m - h * j, axis(k) + m + h * (2 - j)
            flanks = [np.stack([r * np.cos(a), r * np.sin(a)], 1), np.stack([r * np.cos(b), r * np.sin(b)], 1)[::-1]]
            c.drawPath(poly(np.concatenate(flanks)), self.pen(ink))
        if big > 0.108:
            self.dots(soot_table(), ink, px, erase=False, cap=3.0)
        if star:
            self.stars(1.0)
        if rings and big > 0.5:
            self.rings(ink)
        c.restore()

    def district(self, k: int, ink: float, px: float) -> None:
        """one district: quay, avenue with its square, side streets that leave it like the veins of a petal, blocks
        shaded on the side away from the lamp"""
        c = self.c
        d, g = dist(k), _block(k)
        odd = float(np.clip((HATCH / px - 2.3) / 1.2, 0, 1))
        c.drawPath(poly(petal(k, QUAY)), self.pen(ink * 0.9, stroke=0.0022))
        self.lines(g.axis, 2 * AVENUE - 0.001, 1, True)
        self.lines(g.avenue, 0.0026, ink)
        self.lines(g.street, 0.0019, ink * 0.85)
        # hatching in three depths; seen from afar every second line goes and the others take over its ink, so the
        # tone stays and nothing beats against the pixels
        for i, (w, a) in enumerate(((0.00105, 0.75), (0.00165, 1.0), (0.00240, 1.0))):
            self.lines(g.even[i], w * (2 - odd) * 0.86, ink * a)
            if odd > 0:
                self.lines(g.odd[i], w * 0.86, ink * a * odd)
        x, y = map(float, turn([(d.sq, 0.0)], k)[0])
        r_ = d.rs
        c.drawCircle(x, y, r_, self.pen(1, erase=True))
        c.drawCircle(x, y, r_, self.pen(ink, stroke=0.0026))
        c.drawCircle(x, y, r_ * 0.62, self.pen(ink * 0.8, stroke=0.0014))
        c.drawCircle(x, y, r_ * 0.30, self.pen(ink))  # the square with its great church

    def dots(
        self,
        t: F64,
        a: float,
        px: float,
        erase: bool,
        cap: float = 6.0,
        lim: tuple[float, float, float, float] | None = None,
    ) -> None:
        """round dots, sizes and strengths grouped so that skia draws them in a few calls"""
        c = self.c
        v = self.window()
        ts: F64 = t[(t[:, 0] > v[0]) & (t[:, 0] < v[2]) & (t[:, 1] > v[1]) & (t[:, 1] < v[3]) & (t[:, 2] > 0.045 * px)]
        if not len(ts):
            return
        r: F64 = ts[:, 2] / px
        z = self.w / 2560
        ls: F64 = (np.ones(len(ts)) if lim is None else np.array(lim)[ts[:, 3].astype(int)]) * cap * z
        r = ls * (1 - np.exp(-r / ls))
        al = np.clip((r / (0.55 * z)) ** 2, 0, 1)
        r = np.maximum(r, 0.55 * z)
        qs = np.round(r * 6) / 6
        qa = np.ceil(al * 10) / 10
        key = np.round(qs * 600) * 100 + np.round(qa * 10)
        for u in np.unique(key):
            w = key == u
            c.drawPoints(
                skia.Canvas.kPoints_PointMode,
                [skia.Point(float(x), float(y)) for x, y in ts[w, :2]],
                self.pen(a * float(qa[w][0]), stroke=2 * float(qs[w][0]) * px, erase=erase, cap=True),
            )

    def stars(self, a: float = 1.0, kinds: tuple[int, ...] | None = None, erase: bool = True, cap: float = 6.0) -> None:
        """punch the stars out of the ink (canvas already in district radii). On the sensor no star grows beyond `cap`
        pixels (at 2560): seen from inside they are stars, not discs"""
        ts = star_table()
        ts = ts if kinds is None else ts[np.isin(ts[:, 3], kinds)]
        self.dots(ts, a, 1 / (self.scale * EMB[2]), erase, cap, (0.55, 0.80, 1.25, 0.62))

    def gold(self, a: float = 1.0) -> None:
        """second plate: only the core, printed in gold"""
        c = self.c
        _ = c.save()
        c.translate(EMB[0], EMB[1])
        c.scale(EMB[2], EMB[2])
        self.stars(a, (3,), False)
        c.restore()

    def window(self) -> tuple[float, float, float, float]:
        """visible rectangle in petal radii around the flower"""
        i_all = np.linalg.inv(self.matrix)
        qs: list[F64] = [i_all @ np.array([x, y, 1.0]) for x in (0, self.w) for y in (0, self.h)]
        xs = [(q[0] / q[2] - EMB[0]) / EMB[2] for q in qs]
        ys = [(q[1] / q[2] - EMB[1]) / EMB[2] for q in qs]
        return (
            min(xs) - 0.02 * (max(xs) - min(xs)),
            min(ys) - 0.02 * (max(ys) - min(ys)),
            max(xs) + 0.02 * (max(xs) - min(xs)),
            max(ys) + 0.02 * (max(ys) - min(ys)),
        )

    def rings(self, ink: float = 1.0) -> None:
        """how the plan was made: the draughtsman's hairlines. No closed frame round it: it is a drawing, not an
        emblem"""
        c = self.c

        def dash(t: float, on: float, off: float, a: float) -> skia.Paint:
            p = self.pen(ink * a, stroke=t)
            p.setPathEffect(skia.DashPathEffect.Make([on, off], 0))
            return p

        def pen(r: float, a: float) -> tuple[float, float]:
            return (r * math.cos(a), r * math.sin(a))

        for r in (1.0, 0.822):
            c.drawCircle(0, 0, r, dash(0.0021, 0.020, 0.012, 0.62))  # the two circles on which the tips lie
        # degree scale: only a quarter of it, laid on where it was needed
        a0, a1 = math.radians(-112), math.radians(-23)
        q = skia.Path()
        _ = q.addArc(skia.Rect.MakeLTRB(-1.075, -1.075, 1.075, 1.075), math.degrees(a0), math.degrees(a1 - a0))
        c.drawPath(q, self.pen(ink * 0.9, stroke=0.0026))
        for i in range(math.ceil(math.degrees(a0)), int(math.degrees(a1)) + 1):
            ls = 0.036 if i % 15 == 0 else 0.022 if i % 5 == 0 else 0.012
            c.drawLine(
                *pen(1.075, math.radians(i)),
                *pen(1.075 - ls, math.radians(i)),
                self.pen(ink * 0.9, stroke=0.0030 if i % 15 == 0 else 0.0017),
            )
        # the two axes, dash and dot
        for a, item in ((0, 1.150), (math.pi / 2, 1.115), (math.pi, 1.150), (-math.pi / 2, 1.150)):
            p = self.pen(ink * 0.7, stroke=0.0021)
            p.setPathEffect(skia.DashPathEffect.Make([0.050, 0.010, 0.008, 0.010], 0))
            c.drawLine(*pen(0.985, a), *pen(item, a), p)
        for k in range(NP):  # the flanks were struck with a compass: the arcs run on a little past the point
            d = dist(k)
            x = d.r1
            m = float(half(d, d.r1 - 0.012)) / 0.012
            z = turn([(x, 0), (x + 0.040, -m * 0.040), (x, 0), (x + 0.040, m * 0.040)], k)
            for i in (0, 2):
                x0, y0, x1, y1 = map(float, z[i : i + 2].ravel())
                c.drawLine(x0, y0, x1, y1, self.pen(ink * 0.55, stroke=0.0017))

    def scale_bar(self, x: float = 0.0, y: float = -69.5, ink: float = 1.0) -> None:
        """500 m of the city are 18 mm; and where north is"""
        c = self.c
        u = EMB[2] * 0.1
        for i in range(5):
            field = skia.Rect.MakeLTRB(x - 2.5 * u + i * u, y, x - 1.5 * u + i * u, y + 0.62)
            c.drawRect(field, self.pen(ink) if i % 2 == 0 else self.pen(ink, stroke=0.10))
        c.drawRect(skia.Rect.MakeLTRB(x - 2.5 * u, y, x + 2.5 * u, y + 0.62), self.pen(ink, stroke=0.12))
        for t, q in (("0", -2.5), ("500 m", 2.5)):
            _ = self.text(t, x + q * u, y + 1.55, 2.5, "Bodoni-It400.ttf", "c", ink, track=0.02, bold=0.05)
        # north: an upright stroke
        x, y = EMB[0] - 0.985 * EMB[2], EMB[1] + 0.80 * EMB[2]
        c.drawLine(x, y, x, y + 9.6, self.pen(ink * 0.9, stroke=0.13))
        c.drawPath(poly([(x, y + 10.9), (x - 0.50, y + 8.1), (x, y + 8.7), (x + 0.50, y + 8.1)]), self.pen(ink))
        c.drawLine(x - 0.95, y + 2.3, x + 0.95, y + 2.3, self.pen(ink * 0.9, stroke=0.09))
        _ = self.text("N", x, y - 2.3, 2.3, "Bodoni-It400.ttf", "c", ink, bold=0.07)

    # -------------------------------------------------------------- music
    def staff_segments(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return ((-MARG, -GAP), (GAP, MARG))

    def staves(self, a: float = 0.62) -> None:
        for y in STAVES:
            for x0, x1 in self.staff_segments():
                for k in range(-2, 3):
                    self.c.drawLine(x0, y + k * STAFF, x1, y + k * STAFF, self.pen(a, 0.115))
                for x in (x0,) if x0 < 0 else (x1,):
                    self.c.drawLine(x, y - 2 * STAFF, x, y + 2 * STAFF, self.pen(a, 0.16))

    def clef(self, x: float, y: float) -> None:
        """bass clef, drawn: head dot, swelling curve, two dots around the F line"""
        c = self.c
        u = STAFF
        f = y + u
        c.drawCircle(x, f, 0.50 * u, self.pen())
        o_all = [
            (-0.10, 0.02),
            (-0.22, 0.92),
            (0.75, 1.20),
            (1.18, 1.18),
            (2.05, 1.12),
            (2.36, 0.42),
            (2.32, -0.22),
            (2.20, -1.55),
            (0.95, -2.45),
            (-0.62, -3.12),
        ]
        i_all = [
            (-0.62, -3.12),
            (0.62, -2.35),
            (1.60, -1.45),
            (1.62, -0.10),
            (1.62, 0.62),
            (1.42, 1.00),
            (0.98, 1.02),
            (0.42, 1.02),
            (0.10, 0.72),
            (0.16, 0.30),
        ]
        p = skia.Path()

        def g(q: tuple[float, float]) -> tuple[float, float]:
            return (x + q[0] * u, f + q[1] * u)

        _ = p.moveTo(*g(o_all[0]))
        _ = p.cubicTo(*g(o_all[1]), *g(o_all[2]), *g(o_all[3]))
        _ = p.cubicTo(*g(o_all[4]), *g(o_all[5]), *g(o_all[6]))
        _ = p.cubicTo(*g(o_all[7]), *g(o_all[8]), *g(o_all[9]))
        _ = p.cubicTo(*g(i_all[1]), *g(i_all[2]), *g(i_all[3]))
        _ = p.cubicTo(*g(i_all[4]), *g(i_all[5]), *g(i_all[6]))
        _ = p.cubicTo(*g(i_all[7]), *g(i_all[8]), *g(i_all[9]))
        _ = p.close()
        c.drawPath(p, self.pen())
        for d in (0.5, -0.5):
            c.drawCircle(x + 3.05 * u, f + d * u, 0.21 * u, self.pen())

    def flat(self, x: float, y: float, z: float = 1.0) -> None:
        u = STAFF * z
        c = self.c
        c.drawLine(x, y - 0.55 * u, x, y + 2.05 * u, self.pen(1, 0.13 * u))
        p = skia.Path()
        _ = p.moveTo(x, y + 0.42 * u)
        _ = p.cubicTo(x + 0.45 * u, y + 0.95 * u, x + 1.02 * u, y + 0.55 * u, x + 0.86 * u, y + 0.08 * u)
        _ = p.cubicTo(x + 0.74 * u, y - 0.24 * u, x + 0.30 * u, y - 0.42 * u, x, y - 0.66 * u)
        _ = p.lineTo(x, y - 0.40 * u)
        _ = p.cubicTo(x + 0.26 * u, y - 0.18 * u, x + 0.48 * u, y + 0.06 * u, x + 0.50 * u, y + 0.26 * u)
        _ = p.cubicTo(x + 0.50 * u, y + 0.56 * u, x + 0.22 * u, y + 0.52 * u, x, y + 0.18 * u)
        _ = p.close()
        c.drawPath(p, self.pen())

    def head(self, x: float, y: float, a: float = 1.0) -> None:
        c = self.c
        u = STAFF
        _ = c.save()
        c.translate(x, y)
        c.rotate(21)
        c.drawOval(skia.Rect.MakeLTRB(-0.66 * u, -0.46 * u, 0.66 * u, 0.46 * u), self.pen(a))
        c.restore()

    def text(
        self,
        t: str,
        x: float,
        y: float,
        size: float,
        font: str,
        align: Literal["l", "c", "r"] = "l",
        a: float = 1.0,
        track: float = 0.0,
        erase: bool = False,
        bold: float = 0,
    ) -> float:
        c = self.c
        f = skia.Font(face(font), size)
        f.setSubpixel(True)
        f.setHinting(skia.FontHinting.kNone)
        f.setEdging(skia.Font.Edging.kAntiAlias)
        ws = sum(f.measureText(ch) for ch in t) + track * size * (len(t) - 1)
        xs = x - (ws if align == "r" else ws / 2 if align == "c" else 0)
        _ = c.save()
        c.translate(xs, y)
        c.scale(1, -1)
        q = 0
        for ch in t:
            c.drawString(ch, q, 0, f, self.pen(a, erase=erase))
            if bold:
                c.drawString(ch, q, 0, f, self.pen(a, stroke=bold))
            q += f.measureText(ch) + track * size
        c.restore()
        return ws

    # steps above the middle line of the bass staff (d)
    PIT: ClassVar[dict[str, int]] = {"C": -1, "D": 0, "E": 1, "F": 2, "G": 3, "A": 4, "B": 5}
    # bars 1-4 of the piece, transcribed from the stem; beats 1, 1.75, 2.5, 3, 4, 4.5
    RIFF: ClassVar[tuple[str, str, str, str]] = ("DDFDDE", "DDCDDD", "DDFDDE", "BBGAGA")

    def bar_of_riff(self, x: float, w: float, y: float, notes: str) -> None:
        """dotted eighth, sixteenth tied to an eighth, eighth, quarter, two eighths"""
        u = STAFF
        pos = [0, 0.17, 0.29, 0.41, 0.55, 0.74, 0.87]
        pit = [notes[0], notes[1], notes[1], notes[2], notes[3], notes[4], notes[5]]
        xs = [x + w * p for p in pos]
        ys = [y + self.PIT[p] * u / 2 for p in pit]
        c = self.c
        dn = -3.35 * u
        for px, py in zip(xs, ys, strict=True):
            self.head(px, py)
        c.drawCircle(xs[0] + 1.15 * u, ys[0] + (0.5 * u if self.PIT[pit[0]] % 2 == 0 else 0), 0.19 * u, self.pen())

        def beam(i: int, j: int, two: int | None = None) -> None:
            sx = [xs[k] - 0.60 * u for k in range(i, j + 1)]
            yb = min(ys[i : j + 1]) + dn
            for q, y_ in zip(sx, ys[i : j + 1], strict=True):
                c.drawLine(q, y_, q, yb, self.pen(1, 0.12 * u))
            c.drawRect(
                skia.Rect.MakeLTRB(sx[0] - 0.06 * u, yb - 0.02 * u, sx[-1] + 0.06 * u, yb + 0.48 * u), self.pen()
            )
            if two is not None:
                k = two - i
                c.drawRect(
                    skia.Rect.MakeLTRB(sx[k] - 1.15 * u, yb + 0.72 * u, sx[k] + 0.06 * u, yb + 1.18 * u), self.pen()
                )

        beam(0, 1, 1)
        beam(2, 3)
        beam(5, 6)
        c.drawLine(xs[4] - 0.60 * u, ys[4], xs[4] - 0.60 * u, ys[4] + dn, self.pen(1, 0.12 * u))
        q = skia.Path()
        x0, x1, yy = xs[1] + 0.2 * u, xs[2] - 0.2 * u, ys[1] + 0.75 * u
        _ = q.moveTo(x0, yy)
        _ = q.quadTo((x0 + x1) / 2, yy + 0.95 * u, x1, yy)
        _ = q.quadTo((x0 + x1) / 2, yy + 0.62 * u, x0, yy)
        c.drawPath(q, self.pen())  # tie

    def riff(self, row: int = 0, bars: int = 2) -> None:
        y = STAVES[row]
        u = STAFF
        x = -MARG + 3.0
        self.clef(x + 0.6, y)
        self.flat(x + 9.2, y - 1.12 * u)
        self.flat(x + 11.4, y + 0.38 * u)
        for yy in (y, y - 2 * u):  # the time signature, cut like a type of its own
            xs = x + 15.9
            q = skia.Path()
            _ = q.moveTo(xs + FOUR[0][0] * u, yy + FOUR[0][1] * u)
            for a_, b_ in FOUR[1:]:
                _ = q.lineTo(xs + a_ * u, yy + b_ * u)
            _ = q.close()
            self.c.drawPath(q, self.pen())
        x0 = x + 20.5
        w = (-GAP - x0) / bars
        for b in range(bars):
            self.bar_of_riff(x0 + b * w, w * 0.965, y, self.RIFF[b])
            xs = x0 + (b + 1) * w - 1.4
            self.c.drawLine(xs, y - 2 * u, xs, y + 2 * u, self.pen(0.8, 0.17))
        self.head(x + 1.0, y + 3.72 * u)
        self.c.drawLine(x + 1.0 + 0.60 * u, y + 3.80 * u, x + 1.0 + 0.60 * u, y + 6.1 * u, self.pen(1, 0.12 * u))
        _ = self.text("= 128", x + 4.2, y + 3.42 * u, 4.1, "BodoniText-500.ttf")

    def heading(self, a: float = 1.0) -> None:
        _ = self.text("Op. 5.6", MARG, 69.5, 7.6, "Bodoni-It400.ttf", "r", a, track=0.02, bold=0.16)

# ------------------------------------------------------------------ the paper itself
PXMM: Final[int] = 20

def paper(force: bool = False) -> tuple[str, str]:
    """laid paper, two maps at 20 px/mm over the whole sheet: colour (sRGB) and height (16 bit). -> paths"""
    ds = R + "/blender/shots/_cache"
    os.makedirs(ds, exist_ok=True)
    pc, ph = ds + "/page_col.png", ds + "/page_h.png"
    if os.path.exists(pc) and os.path.exists(ph) and not force:
        return pc, ph
    try:
        import cv2
    except ImportError:  # Blender has no cv2: let the project's python draw it once
        import subprocess

        _ = subprocess.run(
            [
                R + "/.venv/Scripts/python.exe",
                "-c",
                "from blender.shots import page_draw; page_draw.paper(True)",
            ],
            check=True,
        )
        return pc, ph

    def put(q: str, a: Ints) -> None:
        t = f"{q[:-4]}.{os.getpid()}.png"
        _ = cv2.imwrite(t, a)
        os.replace(t, q)

    ws, hs = int(SHEET[0] * PXMM), int(SHEET[1] * PXMM)
    g = np.random.default_rng(7)

    def cloud(mm: float, seed: int, aspect: float = 1.0) -> F32:
        q = np.random.default_rng(seed)
        n = q.normal(0, 1, (max(4, int(SHEET[1] / mm) + 3), max(4, int(SHEET[0] / mm / aspect) + 3))).astype("f4")
        return f32(cv2.resize(n, (ws, hs), interpolation=cv2.INTER_CUBIC))

    y, x = np.mgrid[0:hs, 0:ws].astype("f4")
    x /= PXMM
    y /= PXMM
    wob = cloud(38, 1) * 0.16 + cloud(9, 2) * 0.035
    pitch = 1.06
    ph1 = (y + wob) / pitch
    laid = 0.5 + 0.5 * np.cos(2 * np.pi * ph1)
    laid = laid**1.6 * (0.72 + 0.28 * np.clip(cloud(3.2, 3, 3) * 0.5 + 0.5, 0, 1))
    row = np.floor(ph1 + 0.5).astype(int)
    amp = np.random.default_rng(3).normal(1, 0.16, 400).astype("f4")[row % 400]
    laid *= amp
    xx = x + cloud(60, 4) * 0.25
    d = np.abs((xx + 13) % 27.2 - 13.6)
    chain = np.exp(-((d / 0.42) ** 2))
    shade = np.exp(-((d / 2.4) ** 2))
    form = cloud(11, 5) * 0.5 + cloud(5, 6) * 0.35 + cloud(2.2, 7) * 0.25
    sf = _sheet(ws, hs)
    c = sf.getCanvas()
    c.clear(skia.Color4f(0.5, 0.5, 0.5, 1))  # fibres: thin curved hairs, light and dark
    for _i in range(26000):
        px, py = g.uniform(0, ws), g.uniform(0, hs)
        ls = g.gamma(2.2, 9) + 6
        a = g.uniform(0, 2 * math.pi)
        b = g.normal(0, 0.8)
        p = skia.Path()
        _ = p.moveTo(px, py)
        _ = p.quadTo(
            px + math.cos(a) * ls * 0.5,
            py + math.sin(a) * ls * 0.5,
            px + math.cos(a + b) * ls,
            py + math.sin(a + b) * ls,
        )
        v = 1.0 if g.random() < 0.6 else 0.0
        c.drawPath(
            p,
            skia.Paint(
                AntiAlias=True,
                Color4f=skia.Color4f(v, v, v, float(g.uniform(0.05, 0.26))),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=float(g.uniform(0.8, 2.0)),
            ),
        )
    info = skia.ImageInfo.Make(ws, hs, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType)
    buf = np.empty((hs, ws, 4), np.uint8)
    _ = sf.makeImageSnapshot().readPixels(info, buf, ws * 4, 0, 0)
    fib = buf[..., 0].astype("f4") / 255 - 0.5
    grain = (
        cv2.GaussianBlur(g.normal(0, 1, (hs, ws)).astype("f4"), (0, 0), 1.1) * 0.9
        + cv2.GaussianBlur(g.normal(0, 1, (hs, ws)).astype("f4"), (0, 0), 3.2) * 1.6
    )
    h = 0.40 * laid + 0.55 * chain * (0.6 + 0.4 * laid) + 0.16 * form + 1.0 * fib + 0.13 * grain
    h = (h - h.min()) / (h.max() - h.min())
    put(ph, (h * 65535).astype("u2"))
    e = np.minimum(np.minimum(x, SHEET[0] - x), np.minimum(y, SHEET[1] - y))
    edge = np.exp(-e / 9) * 0.5 + np.exp(-e / 2.2) * 0.5  # a little age at the edges
    t = 0.018 * form + 0.020 * (laid - 0.5) - 0.018 * shade - 0.030 * chain + 0.10 * fib + 0.006 * grain
    col = np.array([0.955, 0.915, 0.838], "f4") * (1 + t[..., None]) - edge[..., None] * np.array(
        [0.014, 0.026, 0.044], "f4"
    ) * (1 + 0.5 * cloud(14, 8)[..., None])
    for _i in range(240):  # specks in the pulp
        px, py = int(g.uniform(0, ws)), int(g.uniform(0, hs))
        q = np.exp(
            -(
                (x[max(py - 6, 0) : py + 7, max(px - 6, 0) : px + 7] * PXMM - px) ** 2
                + (y[max(py - 6, 0) : py + 7, max(px - 6, 0) : px + 7] * PXMM - py) ** 2
            )
            / g.uniform(1.5, 7)
        )[..., None] * g.uniform(0.25, 0.7)
        u = col[max(py - 6, 0) : py + 7, max(px - 6, 0) : px + 7]
        u[:] = u * (1 - q) + np.array([0.62, 0.50, 0.36], "f4") * q
    put(pc, (np.clip(col[..., ::-1], 0, 1) * 255 + 0.5).astype("u1"))
    say("paper", ws, hs)
    return pc, ph

def view_matrix(w: int, h: int, cx: float, cy: float, width: float, roll: float = 0.0) -> F64:
    """plan view: `width` mm across the picture, centred on (cx,cy), picture turned by roll radians"""
    k = w / width
    c, s = math.cos(roll), math.sin(roll)
    return np.array(
        [[k * c, k * s, w / 2 - k * (c * cx + s * cy)], [k * s, -k * c, h / 2 - k * (s * cx - c * cy)], [0, 0, 1.0]]
    )

def main(names: Sequence[str]) -> None:
    """Draw the page from far and near into pictures; without names all of them."""
    import time

    from PIL import Image

    out = R + "/shots/_prev/END/work"
    os.makedirs(out, exist_ok=True)
    views: tuple[tuple[str, float, float, float, tuple[int, int]], ...] = (
        ("sheet", 0, 0, 310, (2480, 1760)),
        ("emb", EMB[0], EMB[1], 92, (1800, 1800)),
        ("emb1", EMB[0], EMB[1] + 14, 46, (1920, 1080)),
        ("emb2", EMB[0], EMB[1], 30, (1920, 1080)),
        ("emb3", EMB[0], EMB[1], 6, (1920, 1080)),
        ("emb4", EMB[0], EMB[1], 1.0, (1920, 1080)),
        ("riff", -92, 4, 100, (1920, 760)),
    )
    for name, cx, cy, width, (w, h) in views:
        if names and name not in names:
            continue
        t = time.time()
        d = Draw(w, h, view_matrix(w, h, cx, cy, width))
        d.staves()
        d.riff()
        d.heading()
        d.emblem()
        d.scale_bar()
        m = d.mask()[..., None]
        im = np.array([244, 236, 222.0]) * (1 - m) + np.array([26, 18, 15.0]) * m
        Image.fromarray(im.astype("u1")).save(f"{out}/{name}.png")
        say(name, round(time.time() - t, 2), "s")

if __name__ == "__main__":
    main(sys.argv[1:])
