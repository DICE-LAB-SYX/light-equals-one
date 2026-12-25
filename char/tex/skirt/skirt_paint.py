from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Final, Literal, NamedTuple

from char.lib import stitch
from char.lib.stitch import CREAM, GOLD, GOLDW, SILK, SILKD, TAU, Ramp, Thread, rnd, ss, wave
from common.kinds import F32, F64, Floats

import numpy as np

# width of the cloth at a height, per metre of its hem
type Scale = Callable[[float], float]
# an edge of a braid: place on the cloth for a way along it
type Line = Callable[[float], tuple[float, float]]
# distance from the edge, width, colours, metal
type Cord = tuple[float, float, Thread, float]
# u and v at the start, u and v at the end, width, side, depth
type Crease = tuple[float, float, float, float, float, int, float]
type Spot = tuple[float, float]

VLOW: Final[float] = 0.20
FLOW: Final[float] = 0.55
VMAX: Final[float] = 1.02

# ---------------------------------------------------------------- what skirt.py tells about the real sheets
class Edge(NamedTuple):
    """The side edge of a panel: its place at the hem, the direction into the cloth."""

    at: float
    into: int
    scale: Scale

class Face(NamedTuple):
    """The visible part of a pleat; `over`: its start, its end lies on top of the neighbour."""

    start: float
    end: float
    over_start: bool
    over_end: bool

class Fold(NamedTuple):
    """A folded edge: its place, the place up to which it covers the cloth below, how high the fold goes."""

    edge: float
    low: float
    high: float

class Swell(NamedTuple):
    """A valley or a ridge of a hanging panel."""

    at: float
    width: float
    high: float

class Span(NamedTuple):
    """A visible part of the hem and the embroidery it gets."""

    start: float
    end: float
    kind: Literal["vine", "mid", "tall"]

class Streak(NamedTuple):
    """A long crease of a hanging end: place and width as parts of the breadth, v from and to."""

    at: float
    width: float
    start: float

class Flower(NamedTuple):
    u: float
    v: float
    radius: float

@dataclass(frozen=True, slots=True)
class Drape:
    """How a big sheet hangs."""

    umax: float
    folds: Sequence[Fold]
    valleys: Sequence[Swell]
    ridges: Sequence[Swell]
    spans: Sequence[tuple[float, float]]
    edges: tuple[Edge, Edge]

@dataclass(frozen=True, slots=True)
class FrontInfo:
    umax: float
    faces: Sequence[Face]

@dataclass(frozen=True, slots=True)
class OverInfo:
    """gather: place and side of the hip ornament the folds fan out from."""

    drape: Drape
    spans: Sequence[Span]
    seed: int
    edges: Sequence[Edge] = ()
    gather: tuple[Spot, int] | None = None

    @property
    def umax(self) -> float:
        return self.drape.umax

@dataclass(frozen=True, slots=True)
class BlackInfo:
    """front: the edge (0 or 1) that lies in front."""

    drape: Drape
    front: int
    flowers: Sequence[Flower]
    seed: int

    @property
    def umax(self) -> float:
        return self.drape.umax

@dataclass(frozen=True, slots=True)
class OrangeInfo:
    drape: Drape
    slope: float
    flower: Spot

    @property
    def umax(self) -> float:
        return self.drape.umax

@dataclass(frozen=True, slots=True)
class BandInfo:
    """places along the band, and where its two gold cords run across there (0..1)"""

    t: Sequence[float]
    u: tuple[Sequence[float], Sequence[float]]

@dataclass(frozen=True, slots=True)
class EndInfo:
    """A hanging end that is folded once: edge = the fold, height in metres, slope of the hem in front of the fold and
    behind it (radians)."""

    umax: float
    height: float
    edge: float
    scale: Scale
    slope: float
    slope_low: float

@dataclass(frozen=True, slots=True)
class SashInfo:
    """sides: free edges that get a cord; size: scale of the embroidery."""

    end: EndInfo
    streaks: Sequence[Streak]
    twigs: int
    seed: int
    sides: Sequence[float] = ()
    size: float = 1.0

    @property
    def umax(self) -> float:
        return self.end.umax

@dataclass(frozen=True, slots=True)
class TailInfo:
    end: EndInfo
    flower: Flower
    seed: int

    @property
    def umax(self) -> float:
        return self.end.umax

class Cloth(NamedTuple):
    """The colours of a cloth and how dark the shade of the threads on it is."""

    ramp: Ramp
    light: str
    ink: str
    ao: float = 0.52
    cast: float = 0.40

def gv(v: F64) -> F64:
    return np.where(v < VLOW, FLOW * v / VLOW, FLOW + (1 - FLOW) * (v - VLOW) / (VMAX - VLOW))

def gv_inv(f: F64) -> F64:
    return np.where(f < FLOW, f / FLOW * VLOW, VLOW + (f - FLOW) / (1 - FLOW) * (VMAX - VLOW))

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

SILK2: Final[Thread] = ("#AB4729", "#E1744E", "#F7B392")
# three dye lots of the same orange: no two leaves are quite equal
SILK3: Final[Thread] = ("#9C3A20", "#D05F3C", "#ED9670")
IVORY: Final[Ramp] = [
    (0, "#F9EEEA"),
    (0.30, "#EEDCD6"),
    (0.60, "#DDC6BF"),
    (0.90, "#C7ADA6"),
    (1.35, "#A68A82"),
]
BLACK: Final[Ramp] = [(0, "#2A2426"), (0.35, "#231D1F"), (0.70, "#1A1516"), (1.35, "#0F0B0C")]
ORANGE: Final[Ramp] = [
    (0, "#E56A3C"),
    (0.28, "#D95E34"),
    (0.60, "#BE4B28"),
    (0.95, "#91371E"),
    (1.35, "#672415"),
]

CLOTHS: Final[dict[str, Cloth]] = {
    "ivory": Cloth(IVORY, "#FFFCF9", "#9A7B72"),
    "black": Cloth(BLACK, "#6B6168", "#0B0708", ao=0.75, cast=0.6),
    "orange": Cloth(ORANGE, "#F6A27C", "#5E2012"),
}

class Panel(stitch.Sheet):
    """one panel of the skirt: umax metres of hem, colours of its cloth"""

    def __init__(
        self,
        umax: float,
        width: int = 4096,
        height: int = 2048,
        seed: int = 1,
        vmax: float | None = None,
        cloth: str = "ivory",
        wrap: bool = False,
    ) -> None:
        f = 1 - (np.arange(height) + 0.5) / height
        super().__init__(width, height, 0.0, umax / width, f * vmax if vmax else gv_inv(f), wrap, seed)
        self.um: float = float(umax)
        self.cloth: Cloth = CLOTHS[cloth]
        self.ys_mm: F32 = self.ys[:, None]
        self.xs_mm: F32 = ((np.arange(width) + 0.5) * self.dx).astype(stitch.F)[None, :]

    def local(self, u0: float, v0: float, slope: float) -> None:
        """draw a motif upright and undistorted at (u0,v0) although the hem runs diagonally (slope in radians)"""
        ca, ta = math.cos(slope), math.tan(slope)
        self.frame((u0, v0), [[1 / ca, 0], [-ta, 1]])

    def save(self, p: str) -> None:
        c = self.cloth
        stitch.save_rgb(p, self.paint(c.ramp, c.light, c.ink, ao=c.ao, cast=c.cast), 1 - self.me * self.a)
        stitch.save_h(p[:-4] + "_h.png", self.height())

    # ---------------------------------------------------------------- motifs
    def leaf(
        self,
        x: float,
        y: float,
        ang: float,
        length: float,
        w: float,
        bend: float = 0.0,
        pal: Thread | None = None,
        rim: tuple[float, Thread] | None = None,
        bare: bool = False,
        pitch: float = 0.00100,
        phi: float = 40.0,
        up: tuple[float, float, float] = (0.78, 0.85, 0.54),
        lo: tuple[float, float, float] = (0.86, 0.95, 0.46),
    ) -> None:
        """see satin(); a big leaf gets a gold cord round it unless it is bare"""
        if rim is None and length > 0.0112 and pal is not CREAM:
            rim = (0.00085, GOLD)
        pal = pal or (SILK, SILK2, SILK3, SILK)[int(self.rng.integers(4))]
        self.satin(
            x=x,
            y=y,
            ang=ang,
            length=length,
            w=w,
            pal=pal,
            bend=bend,
            pitch=min(pitch, length * 0.085),
            lift=min(0.0011, w * 0.14),
            rim=None if bare else rim,
            phi=phi,
            up=up,
            lo=lo,
        )

    def sprig(
        self,
        x: float,
        y: float,
        ang: float,
        s: float,
        pairs: int = 3,
        pal: Thread | None = None,
        stem: float = 0.66,
        lean: float = 0.0,
        spal: Thread | None = None,
    ) -> None:
        """upright twig: curved stem, leaf pairs that open downwards, tip leaf. s = height in metres"""
        a = math.radians(ang)
        d = np.array([math.cos(a), math.sin(a)])
        n = np.array([-d[1], d[0]])

        def f(t: float) -> F64:
            return np.array([x, y]) + d * s * t + n * lean * s * t * t

        def at(t: float) -> Spot:
            return float(f(t)[0]), float(f(t)[1])

        self.cord(
            ps=[f(0), f(0.3), f(0.6), f(0.80)],
            w=0.0016 if s > 0.05 else 0.0012,
            pal=spal or SILKD,
            metal=0.0,
            taper=0.45,
            n=6,
        )
        e = f(1) - f(0.74)
        tip = math.degrees(math.atan2(e[1], e[0]))
        self.leaf(*at(0.74), tip, s * 0.26, s * 0.090, pal=pal)
        for k in range(pairs):
            t = stem - k * (0.40 / max(1, pairs - 1) if pairs > 2 else 0.24)
            z = 0.185 + 0.045 * k
            g = 36 + 9 * k
            self.leaf(*at(t), tip + g, s * z, s * z * 0.40, -0.12, pal)
            self.leaf(*at(t - 0.035), tip - g, s * z * 0.94, s * z * 0.40, 0.12, pal)

    def damask(
        self, x: float, y: float, height: float, width: float, flip: int = 1, top: float = 0.0, kind: int = 0
    ) -> None:
        """symmetrical vine scroll, the big embroidery motif of the hems. height, width in metres. Stems are
        wrapped cord, leaves satin stitch with a gold edge, gold beads sit where the stems meet"""

        k = height / 134.0
        h = width / 78.0

        def p(a: float, b: float) -> Spot:
            return (x + a * h * flip, y + b * k)

        leaves: list[tuple[Spot, float, float, float, float]] = []
        beads: list[tuple[Spot, float]] = []

        def st(ps: Sequence[Spot], w0: float, w1: float, pal: Thread = SILKD) -> None:
            self.cord([p(*q) for q in ps], w0 * 0.86e-3, pal, metal=0.0, taper=1 - w1 / w0, n=7)

        def lf(a: float, b: float, ang: float, length: float, w: float, bend: float = 0.0) -> None:
            if flip < 0:
                ang = 180 - ang
                bend = -bend
            leaves.append((p(a, b), ang, length * k, w * k, bend))

        def bead(a: float, b: float, r: float) -> None:
            beads.append((p(a, b), r * 1e-3))

        for g in (1, -1):

            def m(ps: Sequence[Spot]) -> list[Spot]:
                return [(a * g, b) for a, b in ps]

            def mirrored(q: float) -> float:
                return q if g > 0 else 180 - q

            def bd(q: float) -> float:
                return q * g

            st(m([(0, 21), (9, 28.5), (20, 29.5), (30, 35), (36.5, 46), (37, 55)]), 1.9, 0.8)  # low arc
            st(m([(0, 21), (8.5, 30), (9.5, 41), (3, 50), (-1.0, 54)]), 1.8, 1.2)  # ogee
            st(m([(0, 51), (8, 57), (17, 64), (21.5, 74), (20.5, 84)]), 1.6, 0.8)  # upper branch
            st(m([(20, 29.5), (26, 24), (31, 18)]), 1.2, 0.7)
            # little gold tendrils
            st(m([(30, 35), (34.5, 37), (38.5, 33.5), (37.5, 29.5), (34.4, 30.4)]), 0.95, 0.55, GOLD)
            st(m([(17, 64), (22.5, 62.5), (25.5, 58.6), (23.2, 55.4), (20.6, 57.4)]), 0.95, 0.55, GOLD)
            lf(2.0 * g, 19.5, mirrored(-12), 21, 7.4, bd(-0.42))
            lf(1.2 * g, 18.0, mirrored(-58), 11, 5.0, bd(-0.30))
            lf(27 * g, 22.5, mirrored(-44), 15, 7.4, bd(-0.18))  # foot leaves
            lf(37 * g, 53, mirrored(104), 13, 7, bd(0.12))
            lf(35.5 * g, 42, mirrored(38), 11, 6)
            lf(30 * g, 35, mirrored(118), 12, 6.4, bd(-0.14))  # end of the low arc
            if kind == 0:
                lf(20.5 * g, 82, mirrored(100), 15, 7.6, bd(0.10))
                lf(21 * g, 75, mirrored(40), 14, 7, bd(-0.12))
                lf(19.5 * g, 69, mirrored(146), 13, 6.4, bd(0.12))  # end of the upper branch: leaves | a bud | a curl
            elif kind == 1:
                for q, l_ in ((-34, 9), (34, 9), (0, 11.5)):
                    lf(20.5 * g, 83, mirrored(92 + q), l_, 5.4)
                lf(20.8 * g, 76, mirrored(24), 12, 6, bd(-0.12))
                lf(19.0 * g, 68, mirrored(150), 11, 5.6, bd(0.12))
                bead(20.5 * g, 83.4, 1.1)
            else:
                st(m([(20.5, 84), (23.5, 91), (29.5, 92.5), (32, 87), (28.5, 83.5), (26.2, 86)]), 1.1, 0.5)
                lf(21 * g, 79, mirrored(150), 14, 6.8, bd(0.14))
                lf(21 * g, 73, mirrored(18), 12, 6, bd(-0.12))
                bead(26.6 * g, 86.4, 1.1)
            lf(9.2 * g, 40, mirrored(62), 12, 7, bd(-0.2))
            lf(5 * g, 56, mirrored(-28), 10, 6)
            lf(0, 75, mirrored(50), 19, 8.6, bd(-0.12))
            lf(3.6 * g, 99, mirrored(20), 7, 4.6)  # V leaves of the stem
            for q in ((37.6, 30.6), (22.6, 58.4)):
                bead(q[0] * g, q[1], 0.95)
        st([(0, 51), (0, 74), (0 + top * 0.4, 100), (top, 118)], 1.7, 0.9)
        a0 = 90 - top * 1.6
        for yy, ln, w, g in (
            ((106, 14.5, 7, 50), (115, 12.5, 6.2, 44), (123, 9.5, 4.8, 36))
            if kind != 1
            else ((104, 11, 5.4, 60), (110, 11.5, 5.4, 52), (116, 11, 5.2, 46), (122, 9.5, 4.6, 40))
        ):
            q = top * (yy - 100) / 24.0
            lf(q, yy, a0 - g, ln, w, 0.10)
            lf(q, yy, a0 + g, ln * 0.96, w, -0.10)
        lf(top, 122, a0, 14.5, 6.2)
        for b, size in ((21, 1.7), (51.5, 1.7), (75.5, 1.35), (28.5, 0.95), (33, 0.80), (36.8, 0.65)):
            bead(0, b, size)
        for at, ang, ln, w, bend in leaves:
            self.leaf(*at, ang, ln, w, bend)
        for at, size in beads:
            self.knot(*at, size)

    def sunflower(
        self, x: float, y: float, rs: float, pal: Thread | None = None, seed: int = 0, tend: bool = True
    ) -> None:
        """embroidered sun flower: 13 slender petals (as on the capelet), a corded ring with a knot, small twig on top
        and tendrils below"""
        r = np.random.default_rng(seed + 7)

        t = np.linspace(0, TAU, 56)
        cr = pal is CREAM
        if tend:
            for g in (1, -1):
                self.cord(
                    ps=[
                        (x + g * rs * 0.12, y - rs * 1.02),
                        (x + g * rs * 0.55, y - rs * 1.22),
                        (x + g * rs * 1.05, y - rs * 1.10),
                        (x + g * rs * 1.55, y - rs * 1.30),
                    ],
                    w=0.0013,
                    pal=CREAM if cr else SILKD,
                    metal=0.0,
                    taper=0.5,
                    n=7,
                )
        for i in range(13):
            a = i * 360 / 13 + r.normal(0, 1.6)
            ls = rs * (0.60 + 0.04 * r.random()) * (1.0 if i % 2 else 0.93)
            a_all = math.radians(a)
            self.leaf(
                x=x + rs * 0.39 * math.cos(a_all),
                y=y + rs * 0.39 * math.sin(a_all),
                ang=a,
                length=ls,
                w=rs * 0.200,
                bend=r.normal(0, 0.04),
                pal=pal,
                rim=(0.00070, GOLD),
                bare=cr,
                phi=48.0,
                up=(1.16, 0.80, 0.50),
                lo=(1.16, 0.80, 0.50),
            )

        def o(q: float) -> F64:
            return np.stack([x + q * rs * np.cos(t), y + q * rs * np.sin(t)], 1)

        self.cord(o(0.285), rs * 0.080, GOLD, n=0, metal=1.0)
        self.cord(o(0.200), rs * 0.075, CREAM if cr else SILK, n=0, metal=0.0)
        self.cord(o(0.125), rs * 0.060, GOLD, n=0, metal=1.0)
        self.knot(x, y, rs * 0.085)
        self.sprig(x + rs * 0.10, y + rs * 0.86, 86, rs * 1.05, 2, pal, 0.55, spal=CREAM if cr else None)
        if tend:
            for g in (1, -1):
                self.leaf(x + g * rs * 1.52, y - rs * 1.29, -28 if g > 0 else 208, rs * 0.34, rs * 0.15, pal=pal)
                self.leaf(x + g * rs * 0.60, y - rs * 1.20, 60 if g > 0 else 120, rs * 0.36, rs * 0.15, pal=pal)
                self.leaf(x + g * rs * 0.95, y - rs * 1.12, -75 if g > 0 else 255, rs * 0.28, rs * 0.13, pal=pal)
                self.knot(x + g * rs * 0.33, y - rs * 1.15, 0.00095)
            self.leaf(x, y - rs * 0.98, -90, rs * 0.36, rs * 0.16, pal=pal)

    def corner(self, x: float, y: float, s: float, gu: int = 1) -> None:
        """little corner ornament of cream and gold, grows from (x,y) upwards and towards +gu"""

        def f(a: float) -> float:
            return a if gu > 0 else 180 - a

        for a, ln, w in ((12, 0.72, 0.20), (78, 0.72, 0.20), (45, 1.0, 0.24)):
            self.satin(x + gu * s * 0.18, y + s * 0.18, f(a), s * ln, s * w, CREAM, metal=1.0, lift=0.0007)
        self.satin(x + gu * s * 0.95, y + s * 0.14, f(14), s * 0.42, s * 0.15, CREAM, metal=1.0, lift=0.0006)
        self.satin(x + gu * s * 0.14, y + s * 0.95, f(76), s * 0.42, s * 0.15, CREAM, metal=1.0, lift=0.0006)
        self.knot(x + gu * s * 0.12, y + s * 0.12, s * 0.075)

    # ---------------------------------------------------------------- edges
    def hline(self, v: float, w: float, pal: Thread, metal: float, u0: float = 0, u1: float | None = None) -> None:
        self.cord([(u0, v), (self.um if u1 is None else u1, v)], w, pal, metal=metal)

    def rolled(self, v1: float = 0.0018) -> None:
        """the rolled hem: a narrow roll of cloth that takes the light, a soft shade above it"""
        v = self.ys_mm
        self.light[:] = np.maximum(self.light, 0.75 * np.exp(-(((v - 0.0007) / 0.0006) ** 2)))
        self.tone[:] = np.maximum(self.tone, 0.34 * np.exp(-(((v - v1) / 0.0007) ** 2)))
        self.hc[:] += 0.0007 * np.exp(-(((v - 0.0007) / 0.0007) ** 2))

    def bands(self, e: float, sg: int, sc: Scale, rows: Sequence[Cord]) -> None:
        """parallel cords along a side edge at hem position e"""
        for o, w, pal, me in rows:
            t = np.linspace(-0.002, 1.0, 60)
            self.cord(
                ps=np.stack([e + sg * o / np.array([sc(q) for q in t]), t], 1),
                w=w / sc(0.2),
                pal=pal,
                pitch=w * 1.15,
                metal=me,
                n=0,
            )

# ================================================================ panels
def front_hem(s: Panel) -> None:
    """hem of the white front: rolled edge, two rows of stitches, two silk cords with gold between them"""
    s.rolled()
    s.sew([(0, 0.0058), (s.um, 0.0058)], "#EDE1DB")
    s.sew([(0, 0.0084), (s.um, 0.0084)], "#EDE1DB")
    s.tone[:] = np.clip(s.tone + 0.10 * np.exp(-(((s.ys_mm - 0.0106) / 0.0008) ** 2)), 0, 1.35)
    s.hline(0.0122, 0.00085, GOLD, 1.0)
    s.hline(0.0150, 0.0020, SILK, 0.0)
    s.hline(0.0205, 0.0020, SILK, 0.0)
    u = 0.004
    while u < s.um:
        s.knot(u, 0.01775, 0.00100)
        u += 0.0092

def scallops(s: Panel, u0: float, u1: float, y: float, h: float = 0.0036, step: float = 0.0118) -> None:
    """a row of small gold arches with a bead at every foot: the border the big motifs stand on"""
    n = max(1, round((u1 - u0) / step))
    d = (u1 - u0) / n
    q = np.linspace(0, 1, 13)
    for i in range(n):
        s.cord(np.stack([u0 + d * (i + q), y + h * np.sin(np.pi * q) ** 0.8], 1), 0.00095, GOLD, n=0)
    for i in range(n + 1):
        s.knot(u0 + d * i, y + 0.0001, 0.00115)

def tex_front(info: FrontInfo, p: str, sheet: type[Panel] = Panel) -> None:
    s = sheet(info.umax, width=8192, seed=3)
    r = s.rng
    v = s.ys_mm
    ins = np.zeros((1, s.width), bool)
    for k, (a, b, hs, he) in enumerate(info.faces):
        w = b - a
        lo, hi = (b, a) if hs and not he else (a, b)
        sg = 1 if hi > lo else -1
        both = hs and he
        i0, i1 = int(a / s.dx), int(b / s.dx) + 1
        ix = slice(max(i0, 0), min(i1, s.width))
        u = s.xs_mm[:, ix]
        ins[0, ix] = True
        d = np.abs(u - lo)
        e = np.abs(u - hi)
        y = v[:, 0]

        def wv(per: float, j: int) -> F32:
            return wave(y, per, k * 7.3 + j)[:, None]

        # shade under the neighbour: closed by its edge, fading out over the pleat; its width breathes along the height
        if not both:
            wd = w * (0.115 + 0.028 * wv(0.95, 1) + 0.11 * ss(0.34, 0, v) + 0.07 * ss(0.55, 0.95, v))
            t = (0.82 + 0.08 * wv(0.80, 2)) * np.exp(-((d / wd) ** 1.25)) + (0.26 + 0.08 * wv(1.2, 3)) * np.exp(
                -((d / (w * 0.40)) ** 2)
            )
            s.hc[:, ix] += -0.0016 * np.exp(-((d / (w * 0.10)) ** 1.5))
        else:
            t = 0 * d
        t = t + 0.10 * (1 + wv(0.7, 4)) * np.exp(-(((e - w * 0.20) / (w * 0.09)) ** 2))
        s.tone[:, ix] = np.clip(t, 0, 1.0)
        s.light[:, ix] = np.clip(
            0.80 * (0.78 + 0.22 * wv(0.27, 5)) * np.exp(-((e / 0.0012) ** 2))
            + 0.30 * np.exp(-(((e - 0.0045) / 0.0052) ** 2)) * (0.6 + 0.4 * wv(0.4, 6)),
            0,
            1,
        )
        s.hc[:, ix] += 0.0012 * np.exp(-((e / 0.006) ** 2))

        # folds that start in the gathers of the waist, folds that open at the hem; each with its own length, lean and
        # side
        def f(q: float) -> float:
            return lo + sg * w * q

        n = 2 if w > 0.06 else 1
        for j in range(n):
            q = (0.34 if j == 0 else 0.66) + 0.10 * r.normal()
            q = min(0.86, max(0.20, q))
            v1 = r.uniform(0.22, 0.62) if j == k % 2 else r.uniform(0.50, 0.72)
            ln = r.normal(0, 0.05)
            s.fold(
                p=[
                    (f(q), 1.0),
                    (f(q + ln * 0.3), lerp(1.0, v1, 0.38)),
                    (f(q + ln * 0.8), lerp(1.0, v1, 0.72)),
                    (f(q + ln), v1),
                ],
                w=w * r.uniform(0.12, 0.21),
                side=sg * (1 if r.random() < 0.72 else -1),
                amp=r.uniform(0.50, 0.86),
                grow=0.30,
                die=r.uniform(0.7, 1.2),
                crease=0.55,
                start=0.001,
            )
        for j in range(1 if k % 3 else 2):
            q = r.uniform(0.30, 0.55) if j == 0 else r.uniform(0.62, 0.80)
            v1 = r.uniform(0.17, 0.46)
            ln = r.normal(0, 0.05)
            s.fold(
                p=[(f(q), -0.003), (f(q + ln * 0.4), v1 * 0.35), (f(q + ln * 0.9), v1 * 0.72), (f(q + ln), v1)],
                w=w * r.uniform(0.035, 0.060),
                side=-sg * (1 if r.random() < 0.7 else -1),
                amp=r.uniform(0.38, 0.66),
                grow=r.uniform(2.2, 3.4),
                die=r.uniform(0.8, 1.3),
                crease=0.45,
                start=0.001,
            )
        for j in range(3):
            q = 0.18 + 0.30 * j + 0.08 * r.normal()
            v1 = r.uniform(0.80, 0.90)
            s.fold(
                p=[(f(q), 1.02), (f(q + 0.02 * r.normal()), 0.94), (f(q + 0.03 * r.normal()), v1)],
                w=w * 0.09,
                side=1 if r.random() < 0.5 else -1,
                amp=0.75,
                grow=0.35,
                crease=0.6,
                start=0.001,
            )
    s.tone[:] = np.where(ins, s.tone, 0.95)
    front_hem(s)
    for k, (a, b, hs, he) in enumerate(info.faces):
        w = b - a
        if w < 0.03:
            continue
        h = [0.150, 0.138, 0.148, 0.156, 0.150, 0.140, 0.136][k % 7] * min(1.0, 0.62 + w * 4.6)
        s.clip([(a, 0), (b, 0), (b, 0.3), (a, 0.3)])
        scallops(s, a - 0.002, b + 0.002, 0.0226)
        s.damask(
            x=(a + b) / 2 + r.normal(0, 0.0018),
            y=0.0290,
            height=h * 0.97 * r.uniform(0.96, 1.04),
            width=min(w * 0.90, 0.080),
            flip=-1 if k % 2 else 1,
            top=[2, -3, 0, 3, -2][k % 5],
            kind=k % 3,
        )
        s.clip()
    s.save(p)

def swag(s: Panel, d: Drape, amp: float = 1.0) -> None:
    """folds of a hanging panel: deep shade behind every folded edge, valleys and crests between them"""
    r = s.rng
    for k, f in enumerate(d.folds):
        sg = 1 if f.low > f.edge else -1
        u1, v1 = f.low, f.high
        a, b = sorted((f.edge, u1))
        i0, i1 = int(a / s.dx), int(b / s.dx) + 1
        ix = slice(max(0, i0), min(s.width, i1))

        s.tone[:, ix] = np.maximum(s.tone[:, ix], 0.92 * ss(v1, v1 * 0.55, s.ys_mm))  # what turns under
        s.fold(
            p=[(u1, -0.002), (u1 + sg * 0.002, v1 * 0.35), (u1 + sg * 0.001, v1 * 0.7), (u1 - sg * 0.002, v1)],
            w=0.0065,
            side=sg,
            amp=amp,
            grow=3.6,
            die=0.55,
            crease=0.0,
            start=0.0005,
            lift=0.0,
        )
        s.fold(
            p=[(u1 + sg * 0.030, -0.002), (u1 + sg * 0.026, v1 * 0.30), (u1 + sg * 0.014, v1 * 0.62)],
            w=0.0040,
            side=sg,
            amp=0.50 * amp,
            grow=3.4,
            die=1.1,
            crease=0.45,
            start=0.0005,
        )
        e = np.abs(s.xs_mm - f.edge)
        s.light[:] = np.maximum(
            s.light,
            (0.85 * np.exp(-((e / 0.0013) ** 2)) + 0.28 * np.exp(-(((e - 0.005) / 0.006) ** 2)))
            * ss(v1, v1 * 0.7, s.ys_mm)
            * (0.75 + 0.25 * wave(s.ys_mm[:, 0], 0.3, k)[:, None]),
        )
    for u, w, v1 in d.valleys:
        sd = 1 if r.random() < 0.5 else -1
        w = min(w, 0.075)
        ln = r.normal(0, 0.006)
        s.fold(
            p=[(u, -0.002), (u + ln * 0.4, v1 * 0.32), (u + ln, v1 * 0.68), (u + ln * 1.2, v1)],
            w=w * 0.105,
            side=sd,
            amp=r.uniform(0.55, 0.80) * amp,
            grow=r.uniform(2.2, 3.0),
            die=r.uniform(0.7, 1.1),
            crease=0.55,
            start=0.0005,
        )
        s.fold(
            p=[
                (u - sd * w * 0.30, -0.002),
                (u - sd * w * 0.27 + ln, v1 * 0.30),
                (u - sd * w * 0.20, v1 * r.uniform(0.5, 0.8)),
            ],
            w=w * 0.07,
            side=-sd,
            amp=r.uniform(0.28, 0.48) * amp,
            grow=2.4,
            die=1.1,
            crease=0.30,
            start=0.0005,
        )
        u2 = u - w * 0.25 + 0.01 * r.normal()
        s.fold(
            p=[(u2, 1.02), (u2 + 0.004 * r.normal(), 0.78), (u2 + 0.010 * r.normal(), r.uniform(0.40, 0.58))],
            w=w * 0.17,
            side=sd,
            amp=r.uniform(0.45, 0.70) * amp,
            grow=0.35,
            die=1.0,
            crease=0.50,
            start=0.001,
        )
    for k, (u, w, _high) in enumerate(d.ridges):
        u2 = u + w * 0.12 * r.normal()
        s.fold(
            p=[(u2, 1.02), (u2 + 0.004 * r.normal(), 0.80), (u2 + 0.012 * r.normal(), r.uniform(0.46, 0.66))],
            w=min(w, 0.07) * 0.14,
            side=1 if k % 2 else -1,
            amp=r.uniform(0.35, 0.6) * amp,
            grow=0.35,
            die=1.1,
            crease=0.4,
            start=0.001,
        )

def hem_trim(s: Panel, seed: int, gold: float = 0.0082) -> None:
    """edge of the white overskirt: gold lace, a silk band between two fine lines"""
    um = s.um
    s.braid(lambda t: (t, -0.0010), lambda t: (t, gold), um, seed=seed)
    s.sew([(0, gold + 0.0022), (um, gold + 0.0022)], "#EDE1DB")
    s.hline(0.0148, 0.0013, SILKD, 0.0)
    s.hline(0.0184, 0.0032, SILK2, 0.0)
    s.hline(0.0217, 0.00095, GOLD, 1.0)

def vine(
    s: Panel,
    u0: float,
    u1: float,
    hmin: float = 0.043,
    hmax: float = 0.076,
    step: float = 0.060,
    base: float = 0.0285,
) -> None:
    """running vine with twigs of changing height"""
    r = s.rng
    u = u0 + 0.018
    n = 0
    pts: list[tuple[float, float, bool]] = []
    while u < u1 - 0.015:
        h = lerp(hmin, hmax, r.random())
        big = n % 3 == 1
        if big:
            h = max(h, hmax * 0.92)
        pts.append((u, h, big))
        u += step * (0.82 + 0.42 * r.random())
        n += 1
    for i, (u, h, big) in enumerate(pts):
        y = base + 0.006 * r.random()
        an = 90 + r.normal(0, 9) - 8 * (-1) ** i
        if i + 1 < len(pts):
            q = pts[i + 1][0]
            s.cord(
                ps=[
                    (u, y + 0.004),
                    (u + (q - u) * 0.28, base - 0.001),
                    (u + (q - u) * 0.66, base + 0.0015),
                    (q - 0.002, base + 0.012),
                ],
                w=0.0016,
                pal=SILKD,
                metal=0.0,
                taper=0.25,
                n=7,
            )
            m = u + (q - u) * 0.46
            s.leaf(m, base, 62 + r.normal(0, 10), 0.015, 0.0075, 0.1)
            s.cord(
                ps=[
                    (m + 0.004, base),
                    (m + 0.010, base + 0.006),
                    (m + 0.008, base + 0.012),
                    (m + 0.0045, base + 0.0105),
                ],
                w=0.0008,
                pal=GOLD,
                taper=0.4,
                n=6,
            )
            s.knot(m + 0.0042, base + 0.0100, 0.00095)
            if r.random() < 0.75:
                s.leaf(m + (q - u) * 0.2, base + 0.002, 118 + r.normal(0, 10), 0.012, 0.006, -0.1)
        s.sprig(u, y, an, h, 3 if big else 2, lean=0.14 * (-1) ** i)
        s.knot(u, y + 0.001, 0.0013)
        if big:
            s.leaf(u + 0.004, y + h * 0.10, 18, 0.018, 0.008, -0.15)
            s.leaf(u - 0.004, y + h * 0.10, 162, 0.018, 0.008, 0.15)

# folds that fan out from the hip ornament and pull the swag up: distance at the end, height there, width, depth, side
GATHERS: Final[tuple[tuple[float, float, float, float, int], ...]] = (
    (0.030, 0.02, 0.012, 0.80, 1),
    (0.060, 0.045, 0.016, 0.95, -1),
    (0.098, 0.07, 0.017, 0.85, 1),
    (0.140, 0.12, 0.018, 0.80, -1),
    (0.190, 0.19, 0.016, 0.65, 1),
    (0.020, 0.10, 0.007, 0.75, -1),
    (0.080, 0.17, 0.009, 0.60, 1),
    (0.010, 0.38, 0.010, 0.70, 1),
    (0.034, 0.50, 0.012, 0.60, -1),
    (-0.012, 0.12, 0.008, 0.55, 1),
    (0.058, 0.56, 0.010, 0.45, 1),
)

def tex_over(info: OverInfo, p: str, sheet: type[Panel] = Panel) -> None:
    seed = info.seed
    big = info.umax > 1.0
    s = sheet(info.umax, width=5120 if big else 4096, height=2560 if big else 2048, seed=20 + seed)
    r = s.rng
    swag(s, info.drape)
    if info.gather:
        (u0, v0), sg = info.gather
        for du, v1, w, am, sd in GATHERS:

            def x(t: float, du: float = du, v1: float = v1) -> float:
                return u0 + sg * (0.004 + du * t ** (1.15 if v1 < v0 else 0.8))

            def y(t: float, v1: float = v1) -> float:
                return lerp(v0 - 0.010 if v1 < v0 else v0 + 0.010, v1, t)

            s.fold(
                p=[(x(t), y(t)) for t in (0, 0.18, 0.42, 0.70, 1.0)],
                w=w,
                side=sd * sg,
                amp=am,
                grow=0.16,
                die=r.uniform(0.8, 1.25),
                crease=0.75,
                start=0.012,
            )
    hem_trim(s, seed)
    for k, (a, b, kind) in enumerate(info.spans):  # visible parts of the hem between the folds
        if kind == "vine":
            vine(s, a, b)
        else:
            n = max(1, round((b - a) / 0.082))
            w = (b - a) / n
            scallops(s, a, b, 0.0236)
            for i in range(n):
                s.damask(
                    x=a + w * (i + 0.5),
                    y=0.0300,
                    height=(0.142 if (i + k) % 2 else 0.126) * (1.0 if kind == "tall" else 0.82),
                    width=min(w * 0.92, 0.082),
                    flip=1 if i % 2 else -1,
                    top=r.normal(0, 2.5),
                    kind=(i + k) % 3,
                )
    for u, sg, sc in info.edges:  # turned front edge: thin orange lining and gold cord

        def f(o: float) -> Line:
            return lambda t: (u + sg * o / sc(t), t)

        xs = np.interp(s.ys, np.linspace(0, 1.02, 60), [sg * 0.0052 / sc(q) for q in np.linspace(0, 1.02, 60)])[:, None]
        cov = np.clip((xs * sg - (s.xs_mm - u) * sg) / s.dx + 0.5, 0, 1) * ((s.xs_mm - u) * sg > -0.002)
        i = int(0.03 / s.dx)
        ix = slice(0, i) if u < 0.5 * s.um else slice(s.width - i, s.width)
        s.put(
            idx=(slice(None), ix),
            cov=cov[:, ix].astype(stitch.F),
            col=stitch.hexc("#DE6238") * np.ones((*cov[:, ix].shape, 1), stitch.F),
            h=0.0003,
        )
        s.braid(f(0.0046), f(0.0082), 1.0, seed=seed + 5, n=60)
    s.save(p)

def diaper(s: Panel, amp: float = 0.17, cell: float = 0.0150) -> F32:
    """woven figure in the black cloth: a net of lozenges with a small sun of 24 rays in every one. Only a breath
    lighter than the ground"""
    x = s.xs_mm / cell
    y = s.ys_mm / (cell * 1.18)
    c1, c2 = x + y, x - y

    def f(q: Floats) -> Floats:
        return np.abs(q - np.round(q))

    net = np.maximum(np.exp(-((f(c1) / 0.030) ** 2)), np.exp(-((f(c2) / 0.030) ** 2)))
    i = np.round(c1 - 0.5)
    j = np.round(c2 - 0.5)
    cx, cy = (i + j + 1) / 2, (i - j) / 2
    dx, dy = (x - cx), (y - cy) * 1.18
    d = np.hypot(dx, dy)
    a = np.arctan2(dy, dx)
    fi = np.clip(cell * 0.205 * TAU / 24 / (2.4 * np.maximum(s.dx, s.dy)) - 0.5, 0, 1)[:, None]
    ray = np.exp(-(((d - 0.205) / 0.075) ** 2)) * (0.675 + (0.65 * (np.cos(a * 24) > 0) - 0.325) * fi)
    dot = np.exp(-((d / 0.055) ** 2))
    ring = np.exp(-(((d - 0.10) / 0.020) ** 2))
    return (np.clip(net * 0.75 + ray + dot + ring * 0.8, 0, 1) * amp).astype(stitch.F)

def twill(s: Panel, amp: float = 0.03, pitch: float = 0.0014) -> F32:
    """diagonal rib of the weave; it fades where the picture is too coarse to hold it"""
    return (
        amp
        * np.clip(pitch / (3.2 * np.maximum(s.dx, s.dy)) - 0.7, 0, 1)[:, None]
        * np.sin((s.xs_mm + s.ys_mm) * TAU / pitch)
    ).astype(stitch.F)

def tex_black(info: BlackInfo, p: str, sheet: type[Panel] = Panel) -> None:
    seed = info.seed
    s = sheet(info.umax, width=3072, height=3072, seed=40 + seed, cloth="black")
    um = s.um
    swag(s, info.drape, 0.9)
    s.light *= 0.75
    for k, (u, w, v1) in enumerate(info.drape.ridges):
        s_ = 1 if k % 2 else -1
        q = np.abs(s.xs_mm - u) / (w * 0.40)
        s.light[:] = np.maximum(
            s.light,
            0.42
            * np.exp(-(q**2))
            * ss(v1 * 1.1, 0, s.ys_mm)
            * (0.7 + 0.3 * wave(s.ys_mm[:, 0], 0.4, k)[:, None])
            * np.where((s.xs_mm - u) * s_ > 0, 1, np.exp(-((q * 1.6) ** 2))),
        )
    s.light[:] = np.clip(s.light + (diaper(s) + twill(s, 0.018)) * (1 - 0.6 * np.clip(s.tone, 0, 1)), 0, 1)
    for f in info.drape.folds:
        sg = 1 if f.low > f.edge else -1
        # thin warm piping on the folded edge
        s.cord([(f.edge - sg * 0.0012, 0), (f.edge - sg * 0.0012, 0.62)], 0.0013, SILKD, metal=0.0, taper=0.7)
    e0, e1 = info.drape.edges
    ew = 0.0086
    front, behind = (e0, e1) if info.front == 0 else (e1, e0)
    s.bands(*behind, [(0.0012, 0.0022, GOLDW, 1.0)])
    # hem: gold - black - gold - black - fine line; the middle band turns the corner as the fine inner line of the
    # front edge
    f0, d, sc = front

    def edge_at(o: float) -> Line:
        return lambda t: (f0 + d * o / sc(t), t)

    def ins(o: float) -> float:
        return f0 + d * o

    far = behind.at

    def hb(v0: float, v1: float, o: float, sd: int, cut: float = 1.0) -> None:
        s.clip(
            [
                (ins(o), v0 - 0.003),
                (far + d * 0.05, v0 - 0.003),
                (far + d * 0.05, v1 + 0.003),
                (ins(o + (v1 - v0) * cut), v1 + 0.003),
                (ins(o), v0),
            ]
        )
        s.braid(lambda t: (t, v0), lambda t: (t, v1), um, seed=sd)
        s.clip()

    hb(-0.0010, 0.0082, -0.001, seed)
    hb(0.0163, 0.0230, 0.0163, seed + 1, 0.0)
    s.hline(0.0302, 0.0015, GOLDW, 1.0, min(ins(0.031), far), max(ins(0.031), far))
    s.sew([(min(ins(0.012), far), 0.0118), (max(ins(0.012), far), 0.0118)], "#4A4246")
    s.sew([(min(ins(0.030), far), 0.0262), (max(ins(0.030), far), 0.0262)], "#4A4246")
    s.clip(
        [
            (ins(-0.01), -0.003),
            (ins(-0.0010), -0.003),
            (ins(ew + 0.0008), ew),
            (ins(ew + 0.004), 1.02),
            (ins(-0.01), 1.02),
        ]
    )
    s.braid(edge_at(-0.0014), edge_at(ew), 1.0, seed=seed + 2, n=60)
    s.clip()
    s.bands(f0, d, sc, [(0.0176, 0.0024, GOLDW, 1.0)])
    t = np.linspace(0.012, 1.0, 50)
    s.sew(np.stack([f0 + d * 0.0122 / np.array([sc(q) for q in t]), t], 1), "#4A4246", n=0)
    s.corner(ins(0.0335), 0.0345, 0.0135, gu=1 if d > 0 else -1)
    for k, (u, y, rs) in enumerate(info.flowers):
        s.sunflower(u, y, rs, seed=k + seed)
    s.save(p)

def tex_band(info: BandInfo, p: str) -> None:
    """black diagonal band on the overskirt: the same figured silk as the hip panels it grows out of. u across (.034
    m), v along (.45 m)"""
    s = Panel(0.034, width=512, height=5120, seed=45, vmax=0.45, cloth="black")
    s.light[:] = (
        0.34
        * np.exp(-(((s.xs_mm - 0.017 - 0.004 * wave(s.ys_mm[:, 0], 0.16)[:, None]) / 0.0060) ** 2))
        * (0.6 + 0.4 * wave(s.ys_mm[:, 0], 0.11, 3)[:, None])
    ).astype(stitch.F)
    s.light[:] = np.clip(s.light + diaper(s, 0.17, 0.0098) + twill(s, 0.02, 0.0012), 0, 1)
    s.tone[:] = (0.45 * np.exp(-((np.minimum(s.xs_mm, 0.034 - s.xs_mm) / 0.0030) ** 2))).astype(stitch.F)
    t = np.linspace(0, info.t[-1], 60)[::-1]
    for q, ln in zip(info.u, (1.0, -1.0)):
        # one couched cord near each edge; the picture is wider than the band below, so the cord is drawn thicker there
        s.cord(np.stack([np.interp(t, info.t, q) * 0.034, t], 1), 0.0038, GOLDW, n=0, taper=0.52, lean=ln)
    s.save(p)

def satinfolds(s: Panel, creases: Sequence[Crease]) -> None:
    """folds of silk: the crest beside every crease takes a long light"""
    for u0, v0, u1, v1, w, sd, am in creases:
        s.fold(
            p=[(u0, v0), (lerp(u0, u1, 0.22), lerp(v0, v1, 0.33)), (lerp(u0, u1, 0.62), lerp(v0, v1, 0.68)), (u1, v1)],
            w=w,
            side=sd,
            amp=am,
            grow=0.5,
            die=0.85,
            crease=0.7,
            lift=1.0,
            start=0.004,
        )

def tex_orange(info: OrangeInfo, p: str, sheet: type[Panel] = Panel) -> None:
    s = sheet(info.umax, width=2048, height=3584, seed=60, cloth="orange")
    um = s.um
    swag(s, info.drape, 1.05)
    satinfolds(
        s=s,
        creases=[
            (um * 0.30, 1.0, um * 0.34, 0.42, 0.010, 1, 0.8),
            (um * 0.47, 1.0, um * 0.52, 0.30, 0.013, -1, 0.9),
            (um * 0.62, -0.002, um * 0.57, 0.40, 0.009, 1, 0.7),
            (um * 0.22, -0.002, um * 0.20, 0.34, 0.008, -1, 0.6),
            (um * 0.72, 1.0, um * 0.70, 0.5, 0.009, 1, 0.7),
        ],
    )
    s.light[:] = np.clip(s.light + twill(s, 0.025, 0.0011), 0, 1)
    e = info.drape.edges[0]

    def edge_at(o: float) -> Line:
        return lambda t: (e.at + e.into * o / e.scale(t), t)

    ew = 0.0088
    s.clip([(0, -0.003), (um, -0.003), (um, 0.0110), (0.0096, 0.0110)])
    s.braid(lambda t: (t, -0.0010), lambda t: (t, 0.0096), um, seed=61)
    s.clip()
    s.clip([(-0.01, -0.003), (-0.0010, -0.003), (0.0104, 0.0104), (0.02, 1.0), (-0.01, 1.0)])
    s.braid(edge_at(-0.0014), edge_at(ew), 1.0, seed=62, n=60)
    s.clip()
    s.hline(0.0170, 0.0014, CREAM, 1.0, 0.0165, um)
    s.bands(*e, [(0.0160, 0.0014, CREAM, 1.0)])
    x, y = info.flower
    s.local(x, y, info.slope)
    s.sunflower(0, 0, 0.0205, CREAM, tend=False, seed=5)
    for a, b, q, ln in (
        (0.030, -0.004, 8, 0.014),
        (0.034, 0.010, 50, 0.012),
        (0.050, 0.004, 12, 0.012),
        (0.056, 0.020, 62, 0.013),
        (0.074, 0.018, 34, 0.011),
        (-0.006, -0.034, -60, 0.010),
        (0.020, -0.026, -28, 0.011),
        (0.092, 0.036, 70, 0.012),
    ):
        s.leaf(a, b, q, ln, ln * 0.44, pal=CREAM)
        s.knot(a - 0.0022 * math.cos(math.radians(q)), b - 0.0022 * math.sin(math.radians(q)), 0.0010)
    s.local(0.0215, 0.0215, info.slope)
    s.corner(0, 0, 0.019)
    s.frame()
    s.save(p)

# ---------------------------------------------------------------- small cloths
def tex_flounce(p: str) -> None:
    """eight different gathers side by side; u = 0..8 (crest at k+.5), v = 0 hem .. 1 seam. Pressed by the seam above,
    every gather runs down from there and opens towards the hem: shade hangs in the valleys, closed by a crease on one
    side; the hem is a thin rolled edge the light comes through"""
    ux, vy = 0.074, 0.100
    s = Panel(8 * ux, width=6144, height=1024, seed=9, vmax=vy, wrap=True)
    v = s.ys_mm / vy
    u = s.xs_mm / ux
    s.tone[:] = (0.30 * ss(0.30, 1.0, v) + 0.34 * ss(0.72, 1.02, v) + 0.10).astype(stitch.F)
    c = (u % 1.0) - 0.5
    s.tone += (
        0.52 * np.exp(-(((np.abs(c) - 0.5) / 0.17) ** 2)) * ss(1.05, 0.0, np.ones_like(v)) * (0.75 + 0.25 * v)
    ).astype(stitch.F)
    s.light[:] = (0.34 * np.exp(-(((c + 0.05) / 0.13) ** 2)) * ss(0.75, 0.05, v)).astype(stitch.F)
    for k in range(8):
        q = np.random.default_rng(100 + k)

        def x(a: float) -> float:
            return (k + a) * ux

        def y(b: float) -> float:
            return b * vy

        def n() -> float:
            return q.normal()

        for a, ln, v1, w, sd, am in (
            (0.06 + 0.03 * n(), 0.02, 0.02, 0.115, 1, 0.95),
            (0.93 + 0.03 * n(), -0.02, 0.06, 0.105, -1, 0.85),
            (0.33 + 0.05 * n(), 0.03, 0.46 + 0.12 * n(), 0.070, 1, 0.62),
            (0.66 + 0.05 * n(), -0.03, 0.38 + 0.12 * n(), 0.075, -1, 0.66),
            (0.48 + 0.05 * n(), 0.01, 0.66 + 0.06 * n(), 0.050, 1 if k % 2 else -1, 0.60),
            (0.20 + 0.03 * n(), 0.015, 0.70, 0.035, -1, 0.55),
            (0.80 + 0.03 * n(), -0.01, 0.72, 0.035, 1, 0.55),
        ):
            s.fold(
                p=[
                    (x(a), y(1.02)),
                    (x(a + ln * 0.4), y(lerp(1.0, v1, 0.35))),
                    (x(a + ln), y(lerp(1.0, v1, 0.70))),
                    (x(a + ln * 1.4 + 0.01 * n()), y(v1)),
                ],
                w=w * ux,
                side=sd,
                amp=am,
                grow=0.30,
                die=0.85,
                crease=0.7,
                start=0.001,
            )
        a = 0.42 + 0.16 * q.random()
        s.fold(
            p=[(x(a), -0.001), (x(a + 0.02), y(0.18)), (x(a + 0.03 * n()), y(0.34 + 0.12 * q.random()))],
            w=0.022 * ux,
            side=1 if q.random() < 0.5 else -1,
            amp=0.42,
            grow=3.0,
            die=1.2,
            crease=0.35,
            start=0.001,
        )
    s.rolled(0.0021)
    for a, b in ((-0.05, 4.02), (3.98, 8.05)):
        s.sew([(a * ux, 0.0050), (b * ux, 0.0050)], "#EDE1DB", 0.0020, 0.0009, 0.00048)
    s.light[:] = np.maximum(s.light, (0.30 * np.exp(-((s.ys_mm / 0.0042) ** 2))).astype(stitch.F))
    s.save(p)

def tex_under(p: str) -> None:
    """petticoat just above the flounce: small gathers pressed into the seam, three pin tucks, each with its row of
    stitches. One repeat of .12 m, v = height above the seam, 0 .. .10 m"""
    s = Panel(0.120, width=1024, height=1024, seed=13, vmax=0.100, wrap=True)
    r = s.rng
    s.tone[:] = (0.60 * np.exp(-s.ys_mm / 0.0040)).astype(stitch.F)
    a = s.xs_mm * TAU / 0.120
    for k in range(11):
        x = (k + 0.5 + 0.5 * r.uniform(-0.5, 0.5)) * 0.120 / 11
        ls = r.uniform(0.006, 0.011)
        s.fold(
            p=[(x, -0.001), (x + 0.0004 * r.normal(), ls * 0.5), (x + 0.0010 * r.normal(), ls)],
            w=0.0034,
            side=1 if k % 2 else -1,
            amp=r.uniform(0.45, 0.75),
            grow=0.6,
            die=0.9,
            crease=0.6,
            start=0.002,
        )
    # a tuck is a narrow fold that lies downwards: a light edge, shade below it, stitches above it
    for j, y in enumerate((0.0135, 0.0225, 0.0315)):
        q = s.ys_mm - y + 0.00022 * np.sin(2 * a + j * 2.0) + 0.00012 * np.sin(5 * a + j)
        s.tone[:] = np.clip(s.tone + 0.60 * np.exp(np.minimum(q, 0) / 0.0017) * (q < 0), 0, 1.3)
        s.light[:] = np.maximum(s.light, 0.55 * np.exp(-(((q - 0.0008) / 0.0006) ** 2)))
        s.ink[:] = np.maximum(s.ink, 0.42 * np.exp(-((q / 0.00016) ** 2)))
        s.hc += (0.0006 * ss(-0.0001, 0.0001, q) * (1 - ss(0.0026, 0.0036, q))).astype(stitch.F)
        s.sew([(-0.004, y + 0.0031), (0.124, y + 0.0031)], "#EDE1DB", 0.0019, 0.0009, 0.00046, n=0)
    s.save(p)

# cotton of the openwork
WHITE_: Final[Thread] = ("#CDB9B2", "#F3E9E4", "#FFFDFA")

def tex_petti(p: str) -> None:
    """muslin of the inner petticoat: eight soft gathers side by side (u = 0..8, valley at k), v = 0 hem .. 1 where it
    is sewn on (.40 m). The hem is openwork: scallops in satin stitch, a big eyelet in every one with three small ones
    above it, a row of holes under a cord"""
    ux, vy = 0.074, 0.40
    s = Panel(8 * ux, width=4096, height=1536, seed=19, vmax=vy, wrap=True)
    v = s.ys_mm / vy
    c = ((s.xs_mm / ux) % 1.0) - 0.5
    s.tone[:] = (
        0.16 + 0.42 * ss(0.45, 1.0, v) + 0.40 * np.exp(-(((np.abs(c) - 0.5) / 0.15) ** 2)) * (0.55 + 0.45 * v)
    ).astype(stitch.F)
    s.light[:] = (0.36 * np.exp(-(((c + 0.04) / 0.13) ** 2)) * ss(0.95, 0.10, v)).astype(stitch.F)
    for k in range(8):
        q = np.random.default_rng(300 + k)

        def n() -> float:
            return q.normal()

        def y(b: float) -> float:
            return b * vy

        for a, v1, w, sd, am in (
            (0.04 + 0.02 * n(), 0.10, 0.10, 1, 0.90),
            (0.95 + 0.02 * n(), 0.14, 0.09, -1, 0.80),
            (0.30 + 0.04 * n(), 0.52 + 0.08 * n(), 0.06, 1, 0.60),
            (0.68 + 0.04 * n(), 0.46 + 0.08 * n(), 0.06, -1, 0.62),
            (0.50 + 0.03 * n(), 0.74, 0.045, 1 if k % 2 else -1, 0.52),
        ):
            s.fold(
                p=[
                    ((k + a) * ux, y(1.01)),
                    ((k + a + 0.01 * n()) * ux, y(lerp(1.0, v1, 0.5))),
                    ((k + a + 0.02 * n()) * ux, y(v1)),
                ],
                w=w * ux,
                side=sd,
                amp=am,
                grow=0.35,
                die=0.85,
                crease=0.6,
                start=0.001,
            )
    m = 56
    w = 8 * ux / m

    def hole(x: float, y: float, a: float, b: float) -> None:
        t = np.linspace(0, TAU, 24)
        s.shade(np.stack([x + a * np.cos(t), y + b * np.sin(t)], 1), 1.25, 0.00018)

    for k in range(m):
        x = (k + 0.5) * w
        hole(x, 0.0066, 0.0019, 0.0026)
        s.cord(
            ps=[(x + 0.0027 * math.cos(t), 0.0066 + 0.0034 * math.sin(t)) for t in np.linspace(0, TAU, 25)],
            w=0.0010,
            pal=WHITE_,
            n=0,
            metal=0.0,
        )
        for g in (-1, 0, 1):
            hole(x + g * 0.0030, 0.0128 + 0.0011 * (g == 0), 0.0009, 0.0011)
        s.cord(
            ps=[(x + w * 0.5 * math.cos(t), 0.0021 - 0.0016 * math.sin(t)) for t in np.linspace(0, math.pi, 13)],
            w=0.0013,
            pal=WHITE_,
            n=0,
            metal=0.0,
        )
    for k in range(m * 2):
        hole((k + 0.5) * w / 2, 0.0186, 0.0008, 0.0012)
    for v1 in (0.0162, 0.0210):
        s.hline(v1, 0.0011, WHITE_, 0.0)
    s.sew([(-0.004, 0.0262), (8 * ux + 0.004, 0.0262)], "#EDE1DB", 0.0020, 0.0009, 0.00048, n=0)
    s.save(p)

def twigs(s: Panel, u0: float, u1: float, sl: float, n: int, h: float, k: float) -> None:
    """small vine: runs beside the cream line, twigs stand at right angles to the hem"""
    ls = u1 - u0
    ax = 90 + math.degrees(sl)
    for i in range(n):
        u = u0 + ls * (i + 0.5) / n
        big = i % 2 == 0
        s.local(u, 0.0170, sl)
        s.sprig(0, 0, ax + (9 if i % 2 else -7), h * (1.0 if big else 0.62), 2 if big else 1, CREAM, 0.60, spal=CREAM)
        for g in (1, -1):
            s.leaf(g * 0.0035 * k, 0.0012, ax - g * 62, 0.0105 * k, 0.0044 * k, -0.1 * g, CREAM)
        s.leaf(
            x=ls / n * 0.5 * math.cos(sl),
            y=ls / n * 0.5 * math.sin(sl) + 0.0015,
            ang=ax - 70,
            length=0.0085 * k,
            w=0.0036 * k,
            bend=0.0,
            pal=CREAM,
        )
        s.knot(0, 0.0010, 0.0012 * k)
        s.knot(ls / n * 0.30 * math.cos(sl), ls / n * 0.30 * math.sin(sl) + 0.0012, 0.0009 * k)
        s.frame()

def tex_sash(info: SashInfo, p: str, sheet: type[Panel] = Panel) -> None:
    um, vm, ue = info.umax, info.end.height, info.end.edge
    sc = info.end.scale
    s = sheet(um, width=2048, height=2560, seed=80 + info.seed, vmax=vm, cloth="orange")
    k = info.size
    r = s.rng
    w = um - ue
    s.tone[:] = np.where(s.xs_mm < ue, 0.50 + 0.10 * wave(s.ys_mm[:, 0], 0.2)[:, None], 0)
    for j, (x, wd, v0) in enumerate(info.streaks):
        a = lerp(ue, um, x)
        b = a + w * 0.05 * r.normal()
        v1 = vm * max(0.05, v0 * r.uniform(0.5, 1.0))
        satinfolds(s, [(a, vm * 1.02, b, v1, max(0.006, wd * w * 1.1), 1 if j % 2 else -1, 0.72 + 0.2 * r.random())])
    satinfolds(
        s=s,
        creases=[
            (lerp(ue, um, 0.30), -0.002, lerp(ue, um, 0.33), vm * 0.42, 0.007, 1, 0.6),
            (lerp(ue, um, 0.70), -0.002, lerp(ue, um, 0.66), vm * 0.55, 0.008, -1, 0.65),
            (ue * 0.45, -0.002, ue * 0.5, vm * 0.5, 0.007, 1, 0.6),
        ],
    )
    e = s.xs_mm - ue
    s.light[:] = np.maximum(
        s.light,
        (0.9 * np.exp(-(((e - 0.0010) / 0.0011) ** 2)) + 0.42 * np.exp(-(((e - 0.006) / 0.006) ** 2)))
        * (0.75 + 0.25 * wave(s.ys_mm[:, 0], 0.17, 3)[:, None]),
    )
    s.light[:] = np.clip(s.light + twill(s, 0.025, 0.0011), 0, 1)
    g = 0.0088
    s.braid(lambda t: (t, -0.0010), lambda t: (t, g), um, seed=info.seed)
    s.hline(0.0136, 0.0014, CREAM, 1.0)
    twigs(s, ue + w * 0.04, um, info.end.slope, info.twigs, 0.027 * k, k)
    s.hline(0.0190, 0.0010, CREAM, 1.0, 0, ue * 0.9)
    twigs(s, ue * 0.10, ue * 0.92, info.end.slope_low, max(1, info.twigs - 1), 0.017 * k, k)
    for u in info.sides:
        sg = 1 if u < um / 2 else -1
        t = np.linspace(0.010, vm, 40)
        s.cord(
            ps=np.stack([u + sg * 0.0029 / np.array([sc(q) for q in t]), t], 1),
            w=0.0015 / sc(0.1),
            pal=CREAM,
            pitch=0.0016,
            n=0,
        )
    s.save(p)

def tex_tail(info: TailInfo, p: str, sheet: type[Panel] = Panel) -> None:
    um, vm, ue = info.umax, info.end.height, info.end.edge
    sc = info.end.scale
    s = sheet(um, width=1536, height=4096, seed=90 + info.seed, vmax=vm, cloth="black")
    ls = um - ue
    r = s.rng
    s.tone[:] = np.where(s.xs_mm < ue, 0.55, 0)
    for x, w, v0, v1, sd, am in (
        (0.22, 0.10, vm, 0.10, 1, 0.8),
        (0.46, 0.12, vm * 0.98, 0.22, -1, 0.8),
        (0.72, 0.11, vm, 0.06, 1, 0.7),
        (0.88, 0.08, vm * 0.9, 0.3, -1, 0.6),
    ):
        s.fold(
            p=[(ue + ls * x, v0), (ue + ls * (x + 0.02), lerp(v0, v1, 0.4)), (ue + ls * (x + 0.03 * r.normal()), v1)],
            w=ls * w,
            side=sd,
            amp=am,
            grow=0.5,
            die=0.8,
            crease=0.6,
            lift=1.0,
            start=0.004,
        )
    for x, w, a in ((0.34, 0.09, 0.50), (0.60, 0.12, 0.38), (0.80, 0.05, 0.45)):
        q = (s.xs_mm - ue - ls * x - ls * 0.02 * wave(s.ys_mm[:, 0], 0.5, x)[:, None]) / (ls * w)
        s.light[:] = np.maximum(s.light, a * np.exp(-q * q) * (0.55 + 0.45 * wave(s.ys_mm[:, 0], 0.42, x * 9)[:, None]))
    s.light[:] = np.clip(s.light + (diaper(s) + twill(s, 0.018)) * (1 - 0.6 * np.clip(s.tone, 0, 1)), 0, 1)
    s.braid(lambda t: (t, -0.0010), lambda t: (t, 0.0082), um, seed=info.seed + 1)
    s.hline(0.0165, 0.0030, GOLDW, 1.0)
    s.sew([(0, 0.0122), (um, 0.0122)], "#4A4246")
    for u, sg in ((ue, 1), (um, -1), (0, 1)):
        s.bands(u, sg, sc, [(0.0049, 0.0038, GOLDW, 1.0), (0.0010, 0.0011, ("#0B0808", "#2A2325", "#5A5157"), 0.0)])
        t = np.linspace(0.02, vm, 40)
        s.sew(np.stack([u + sg * 0.0092 / np.array([sc(q) for q in t]), t], 1), "#4A4246", n=0)
    x, y, rs = info.flower
    s.local(x, y, info.end.slope)
    s.sunflower(0, 0, rs, seed=info.seed, tend=False)
    for g in (1, -1):
        s.cord(
            ps=[(g * rs * 0.75, -rs * 0.95), (g * rs * 1.05, -rs * 0.92), (g * rs * 1.30, -rs * 0.70)],
            w=0.0012,
            pal=SILKD,
            metal=0.0,
            taper=0.4,
            n=6,
        )
        s.leaf(g * rs * 1.28, -rs * 0.74, 90 - g * 42, rs * 0.30, rs * 0.13)
        s.leaf(g * rs * 1.0, -rs * 0.93, 90 + g * 20, rs * 0.24, rs * 0.11)
        s.knot(g * rs * 0.72, -rs * 0.96, 0.0011)
    s.local(ue + 0.0118, 0.0215, info.end.slope)
    s.corner(0, 0, 0.015)
    s.frame()
    s.save(p)

def tex_tassel(p: str) -> None:
    """silk strands: u around 0..1, v 0 tips .. 1 cap"""
    w, h = 1024, 512

    u = ((np.arange(w) + 0.5) / w)[None, :]
    v = (1 - (np.arange(h) + 0.5) / h)[:, None]
    n = 52
    x = u * n + 0.35 * np.sin(v * 2.6 + u * TAU * 3) * (1 - v)
    i = np.floor(x)
    f = x - i
    ts = np.array([stitch.hexc(c) for c in ("#F9E2CC", "#F1CDAA", "#E3B28E", "#CD9470", "#F5D6B8", "#DBA27C")])
    cs = (
        ts[(rnd(i % n, 2.0) * 6).astype(int) % 6]
        * (0.62 + 0.38 * np.sqrt(np.maximum(1 - (2 * f - 1) ** 2, 0)))[..., None]
    )
    cs = cs * (1 - 0.38 * ss(0.80, 1.02, v) - 0.16 * ss(0.18, 0, v) * (rnd(i % n, 5.0) > 0.5))[..., None]
    stitch.save_rgb(p, cs)

def tex_orncloth(p: str) -> None:
    """orange cloth under the hip bows: u across 0..1 (about .07 m), v up from its hem, 1 = .18 m"""
    s = Panel(0.072, width=1024, height=2048, seed=71, vmax=0.18, cloth="orange")
    u = 0.072
    satinfolds(
        s=s,
        creases=[
            (u * 0.22, 0.182, u * 0.16, 0.02, 0.007, 1, 0.9),
            (u * 0.45, 0.182, u * 0.50, 0.04, 0.009, -1, 0.85),
            (u * 0.74, 0.182, u * 0.80, 0.02, 0.008, 1, 0.9),
            (u * 0.60, -0.002, u * 0.62, 0.09, 0.005, -1, 0.6),
        ],
    )
    s.light[:] = np.clip(s.light + twill(s, 0.025, 0.0011), 0, 1)
    s.braid(lambda t: (t, -0.0010), lambda t: (t, 0.0082), 0.072, seed=5)
    s.hline(0.0130, 0.0013, CREAM, 1.0)
    s.hline(0.0168, 0.0010, CREAM, 1.0)
    for i, x in enumerate((0.012, 0.030, 0.052)):
        s.sprig(x, 0.0195, 90 + (-1) ** i * 12, 0.014, 1, CREAM, spal=CREAM)
        s.knot(x, 0.0195, 0.0011)
    s.save(p)
