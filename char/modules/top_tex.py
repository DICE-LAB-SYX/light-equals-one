from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
import os
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, Protocol, final

from char.lib import stitch
from char.lib.stitch import GOLD, GOLDW, SILK, SILKD, TAU, WHITE, Ramp, Thread, Way, ss, wave
from common.kinds import F32, F64, Floats
from common.paths import ROOT

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates

if TYPE_CHECKING:
    from char.lib import toon

    import bpy

TEX: Final[str] = ROOT + "/char/tex/top"
BLACK: Final[Thread] = ("#0B0808", "#2A2325", "#5E555B")
SILK2: Final[Thread] = ("#AB4729", "#E1744E", "#F7B392")
# the three oranges of an embroidered petal
PETALS: Final[tuple[Thread, Thread, Thread]] = (SILK, SILK2, ("#9C3A20", "#D05F3C", "#ED9670"))

class Tones(NamedTuple):
    """a cloth in one light: its colour from the open cloth to the deepest shade, a crest, a drawn crease"""

    ramp: Ramp
    crest: str
    crease: str

@dataclass(slots=True, frozen=True)
class Cloth:
    """plain: colour without a picture, lit and shaded; seam: thread of its top-stitching along an edge"""

    plain: tuple[str, str]
    lit: Tones
    shaded: Tones
    seam: str
    # how the picture of the lit and of the shaded side is painted, see stitch.Sheet.paint
    ao: float
    cast: float
    dark: tuple[float, float, float]

IVORY: Final[Cloth] = Cloth(
    plain=("#F9EEEA", "#CDB4AF"),
    lit=Tones(stitch.IVORY, "#FFFDFB", "#94746B"),
    shaded=Tones(stitch.IVORY_S, "#DCC7C2", "#6A4C46"),
    seam="#EFE3DD",
    ao=0.52,
    cast=0.40,
    dark=(0.66, 0.54, 0.52),
)
JET: Final[Cloth] = Cloth(
    plain=("#2A2426", "#161213"),
    lit=Tones([(0, "#2A2426"), (0.35, "#231D1F"), (0.70, "#1A1516"), (1.35, "#0F0B0C")], "#6F656C", "#0A0607"),
    shaded=Tones([(0, "#161213"), (0.35, "#120E0F"), (0.70, "#0E0A0B"), (1.35, "#080506")], "#373136", "#050304"),
    seam="#4C4449",
    ao=0.75,
    cast=0.6,
    dark=(0.62, 0.50, 0.48),
)

@dataclass(slots=True, frozen=True)
class Look:
    """how the toon material treats the cloth, see toon.toon"""

    threshold: float = 0.12
    spec: float = 0.0
    spec_col: str = "#FFFFFF"
    spec_size: float = 0.95
    tones: toon.Tones | None = None
    rim_depth: float = 0.060

def smooth(ps: Way, n: int = 40) -> F64:
    p: F64 = np.asarray(ps, float)
    if len(p) <= 2:
        return p[0] + (p[-1] - p[0]) * np.linspace(0, 1, n)[:, None]
    d = np.concatenate([np.zeros(1), np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return CubicSpline(d, p, bc_type="natural")(np.linspace(0, float(d[-1]), n))

def _rounded(p: Way) -> list[list[float]]:
    return np.round(np.asarray(p, float), 6).tolist()

class Trim(NamedTuple):
    """one line that runs beside an edge: kind, distance from the edge, width, thread, share of metal"""

    kind: Literal["roll", "sew", "cord", "step"]
    at: float
    width: float
    thread: Thread = WHITE
    metal: float = 0.0

class Gleam(NamedTuple):
    """soft light down the cloth, metres: centre u, half width w, strength, from v0 to v1, how far it wanders"""

    u: float
    w: float
    strength: float
    v0: float
    v1: float
    wander: float

# ---------------------------------------------------------------- what a painting is made of, in the order of the work
class Work(Protocol):
    def work(self, p: Paint, s: stitch.Sheet, /) -> None: ...

@dataclass(slots=True, frozen=True)
class Fold:
    path: list[list[float]]
    w: float
    side: int
    amp: float
    grow: float
    die: float
    crease: float
    lift: float
    roll: float
    start: float
    lost: float

    def work(self, p: Paint, s: stitch.Sheet) -> None:
        s.fold(
            p=p.metres(self.path),
            w=self.w,
            side=self.side,
            amp=self.amp,
            grow=self.grow,
            die=self.die,
            crease=self.crease,
            lift=self.lift,
            roll=self.roll,
            start=self.start,
            lost=self.lost,
        )

@dataclass(slots=True, frozen=True)
class Shade:
    path: list[list[float]]
    val: float
    blur: float

    def work(self, p: Paint, s: stitch.Sheet) -> None:
        s.shade(p.metres(self.path), self.val, self.blur)

@dataclass(slots=True, frozen=True)
class Cord:
    path: list[list[float]]
    w: float
    thread: Thread
    metal: float

    def work(self, p: Paint, s: stitch.Sheet) -> None:
        for q in p.spans(self.path):
            s.cord(p.metres(q), self.w, self.thread, metal=self.metal)

@dataclass(slots=True, frozen=True)
class Seam:
    path: list[list[float]]
    col: str
    on: float
    off: float
    w: float
    pull: float
    cross: float

    def work(self, p: Paint, s: stitch.Sheet) -> None:
        for q in p.spans(self.path):
            s.sew(p=p.metres(q), col=self.col, on=self.on, off=self.off, w=self.w, pull=self.pull, cross=self.cross)

@dataclass(slots=True, frozen=True)
class Knot:
    x: float
    y: float
    r: float

    def work(self, p: Paint, s: stitch.Sheet) -> None:
        x, y = p.metres([(self.x, self.y)])[0]
        s.knot(x, y, self.r)

def _down(s: stitch.Sheet) -> F32:
    """metres below the top edge, per row"""
    return (-s.ys)[:, None]

def _across(s: stitch.Sheet) -> F32:
    """metres from the left edge, per column"""
    return ((np.arange(s.width) + 0.5) * s.dx).astype(stitch.F)[None, :]

@dataclass(slots=True, frozen=True)
class Hang:
    """shade that hangs from the top edge or, foot, stands on the lower one: strength, reach in metres"""

    depth: float
    reach: float
    foot: bool

    def work(self, _p: Paint, s: stitch.Sheet) -> None:
        v = _down(s)
        way = v.max() - v if self.foot else v
        s.tone[:] = np.maximum(s.tone, self.depth * np.exp(-np.maximum(way, 0) / self.reach))

@dataclass(slots=True, frozen=True)
class Gleams:
    bands: list[Gleam]

    def work(self, _p: Paint, s: stitch.Sheet) -> None:
        us, v = _across(s), _down(s)
        for b in self.bands:
            q = (us - b.u - b.wander * wave(v[:, 0], 0.09, b.u * 77)[:, None]) / b.w
            s.light[:] = np.maximum(
                s.light,
                b.strength
                * np.exp(-(np.abs(q) ** 1.7))
                * ss(b.v0 - 0.012, b.v0 + 0.012, v)
                * (1 - ss(b.v1 - 0.016, b.v1 + 0.016, v))
                * (0.72 + 0.28 * wave(v[:, 0], 0.055, b.u * 31)[:, None]),
            )

def _off(q: Floats) -> Floats:
    """distance to the nearest whole number"""
    return np.abs(q - np.round(q))

@dataclass(slots=True, frozen=True)
class Diaper:
    """woven figure: lozenges with a small sun of 24 rays; it lies in the light only"""

    strength: float
    cell: float

    def work(self, _p: Paint, s: stitch.Sheet) -> None:
        x = _across(s) / self.cell
        ys = _down(s) / (self.cell * 1.18)
        c1, c2 = x + ys, x - ys
        net = np.maximum(np.exp(-((_off(c1) / 0.032) ** 2)), np.exp(-((_off(c2) / 0.032) ** 2)))
        i, j = np.round(c1 - 0.5), np.round(c2 - 0.5)
        dx, dy = x - (i + j + 1) / 2, (ys - (i - j) / 2) * 1.18
        d = np.hypot(dx, dy)
        an = np.arctan2(dy, dx)
        g = np.clip(
            net * 0.75
            + np.exp(-(((d - 0.205) / 0.075) ** 2)) * (0.35 + 0.65 * (np.cos(an * 24) > 0))
            + np.exp(-((d / 0.055) ** 2))
            + 0.8 * np.exp(-(((d - 0.10) / 0.020) ** 2)),
            0,
            1,
        )
        s.light[:] = np.clip(s.light + self.strength * g * (1 - 0.6 * np.clip(s.tone, 0, 1)), 0, 1)
        s.hc += (0.00010 * g).astype(stitch.F)

@dataclass(slots=True, frozen=True)
class Hem:
    """rolled hem at the lower edge of a frill: a bright thin roll, shade above it at the distance `at`, a row of small
    stitches"""

    at: float

    def work(self, _p: Paint, s: stitch.Sheet) -> None:
        q = (-s.ys).max() - _down(s) + 0.5 * float(s.dy[-1])
        s.tone[:] = np.clip(
            s.tone * (1 - 0.55 * np.exp(-((q / 0.0045) ** 2))) + 0.36 * np.exp(-(((q - self.at) / 0.0006) ** 2)),
            0,
            1.35,
        )
        s.light[:] = np.maximum(
            s.light, 0.52 * np.exp(-(((q - 0.0008) / 0.0008) ** 2)) + 0.34 * np.exp(-((q / 0.0050) ** 2))
        )
        s.hc += (0.0003 * np.exp(-(((q - 0.0008) / 0.0009) ** 2))).astype(stitch.F)
        ls = s.width * s.dx + 0.004
        y = -float((-s.ys).max()) + self.at * 1.9
        s.sew(
            p=np.array([(-0.004, y), (ls, y)]),
            col="#EDE1DB",
            on=0.0020,
            off=0.0009,
            w=0.00046,
            n=0,
            pull=0.05,
            cross=0.05,
        )

@dataclass(slots=True, frozen=True)
class Twill:
    strength: float
    pitch: float

    def work(self, _p: Paint, s: stitch.Sheet) -> None:
        s.light[:] = np.clip(s.light + self.strength * np.sin((_across(s) + _down(s)) * TAU / self.pitch), 0, 1)

@dataclass(slots=True, frozen=True)
class Flower:
    c: list[float]
    r: float
    petals: int
    rot: float
    seed: int
    mat: list[list[float]]

    def _ring(self, q: float) -> F64:
        t = np.linspace(0, TAU, 60)
        return np.stack([q * self.r * np.cos(t), q * self.r * np.sin(t)], 1)

    def work(self, p: Paint, s: stitch.Sheet) -> None:
        r, petals = self.r, self.petals
        rng = np.random.default_rng(self.seed)
        p.frame(s, self.c, self.mat)
        for k in range(petals):
            a = math.pi / 2 - TAU * k / petals - self.rot
            ls = r * 0.655 * (1 + 0.045 * rng.normal())
            s.satin(
                x=r * 0.345 * math.cos(a),
                y=r * 0.345 * math.sin(a),
                ang=math.degrees(a),
                length=ls,
                w=r * 0.250,
                pal=PETALS[int(rng.integers(3))],
                bend=0.05 * rng.normal(),
                phi=50.0,
                pitch=0.00105,
                lift=0.0011,
                rim=(0.00080, GOLD),
                up=(1.30, 0.72, 0.50),
                lo=(1.30, 0.72, 0.50),
            )
        s.cord(self._ring(0.235), r * 0.085, SILK, n=0, metal=0.0)
        s.cord(self._ring(0.165), r * 0.050, GOLD, n=0)
        s.cord(self._ring(0.100), r * 0.055, SILK2, n=0, metal=0.0)
        s.knot(0, 0, r * 0.052)
        for q in np.arange(petals) * TAU / petals + math.pi / 2 - self.rot + math.pi / petals:
            s.knot(r * 0.300 * math.cos(q), r * 0.300 * math.sin(q), r * 0.020)
        s.frame()

@dataclass(slots=True, frozen=True)
class Sprig:
    c: list[float]
    h: float
    thread: Thread
    rot: float
    leaves: int
    mat: list[list[float]]

    def _at(self, x: float, y: float) -> tuple[float, float]:
        ca, sa = math.cos(self.rot), math.sin(self.rot)
        return (x * ca + y * sa, -x * sa + y * ca)

    def work(self, p: Paint, s: stitch.Sheet) -> None:
        h, leaves = self.h, self.leaves
        p.frame(s, self.c, self.mat)
        stem = [(0, 0), (0.03 * h, 0.35 * h), (-0.02 * h, 0.7 * h), (0.02 * h, h * 0.93)]
        s.cord(np.array([self._at(x, y) for x, y in stem]), h * 0.040, SILKD, metal=0.0, taper=0.5, n=7)
        base = math.degrees(-self.rot)
        for j in range(leaves):
            x, y = self._at(0, h * (0.14 + 0.74 * j / (leaves - 1)))
            ls = 0.36 * h * (1 - 0.45 * j / (leaves - 1))
            for sd in (-1, 1):
                s.satin(
                    x=x,
                    y=y,
                    ang=90 + base - sd * 40,
                    length=ls,
                    w=ls * 0.36,
                    pal=self.thread,
                    bend=0.08 * sd,
                    pitch=0.0008,
                    lift=0.0008,
                    rim=(0.00055, GOLD) if ls > 0.006 else None,
                )
        x, y = self._at(0.02 * h, h * 0.90)
        s.satin(
            x=x,
            y=y,
            ang=90 + base,
            length=h * 0.24,
            w=h * 0.085,
            pal=self.thread,
            pitch=0.0008,
            lift=0.0008,
            rim=(0.00055, GOLD),
        )
        x, y = self._at(0, 0)
        s.knot(x, y, h * 0.045)
        s.frame()

@dataclass(slots=True, frozen=True)
class Field:
    uu: list[float]
    w: list[float]
    dist: list[list[float]]
    al: list[float]
    jobs: list[Trim]
    worked: list[tuple[float, float]]

    def work(self, p: Paint, s: stitch.Sheet) -> None:
        w = np.asarray(self.w)
        dist = np.asarray(self.dist)
        u = (np.arange(p.w) + 0.5) / p.w * p.ux
        v = (np.arange(p.h) + 0.5) / p.h * p.uy
        ci = np.interp(u, self.uu, np.arange(len(self.uu)))
        ri = np.interp(v, w, np.arange(len(w)))
        reach = max(j.at for j in self.jobs) + 0.012
        j0 = int(np.argmax(np.interp(v, w, dist.min(1)) < reach))
        r_, c_ = np.meshgrid(ri[j0:], ci, indexing="ij")
        d: F32 = map_coordinates(dist, [r_, c_], order=1, mode="nearest").astype(stitch.F)
        along = np.broadcast_to(np.interp(u, self.uu, self.al).astype(stitch.F)[None, :], d.shape)
        idx = (slice(j0, p.h), slice(0, p.w))
        px = np.abs(np.gradient(d, axis=0)) + 1e-6
        px = np.minimum(px, 4 * float(np.median(px))).astype(stitch.F)
        inn = np.ones(d.shape, stitch.F)
        if self.worked:
            m = np.zeros(p.w)
            for a, b in self.worked:
                m += ((u >= a) & (u <= b)) * 1.0
            inn = inn * np.clip(m, 0, 1)[None, :].astype(stitch.F)
        for job in self.jobs:
            q = d - stitch.F(job.at)
            if job.kind == "cord":
                c, col, h = s.twist(
                    ss=q,
                    arr=along,
                    w=job.width,
                    pal=job.thread,
                    pitch=job.width * 1.15,
                    lx=0.75,
                    px=px,
                    seed=job.at * 900,
                )
                s.put(idx, c * inn, col, h, job.metal)
            elif job.kind == "sew":
                s.stitches(
                    idx=idx,
                    ss=q,
                    arr=along,
                    px=px,
                    col=p.base.seam,
                    on=0.0023,
                    off=0.0010,
                    w=job.width,
                    pull=0.05,
                    cross=0.07,
                    inn=inn,
                )
            elif job.kind == "roll":
                s.light[idx] = np.maximum(s.light[idx], 0.80 * np.exp(-(((d - 0.0006) / 0.00055) ** 2)) * inn)
                s.tone[idx] = np.maximum(s.tone[idx], 0.32 * np.exp(-(((d - 0.0018) / 0.0008) ** 2)) * inn)
                s.hc[idx] += 0.0008 * np.exp(-(((d - 0.0007) / 0.0007) ** 2)) * inn  # rolled edge
            else:
                s.tone[idx] = np.clip(
                    s.tone[idx] + 0.16 * np.exp(-np.maximum(q, 0) / job.width) * (q > 0) * inn, 0, 1.35
                )
                s.light[idx] = np.maximum(s.light[idx], 0.35 * np.exp(-(((q + 0.0006) / 0.0006) ** 2)) * inn)
                # the hem is turned up as far as here: twice the cloth
                s.hc[idx] += 0.0004 * (1 - ss(-0.0003, 0.0003, q)) * inn

@final
class Paint:
    """a painting: it collects what has to be done, in canvas units, and works it on a stitch.Sheet when the picture is
    not on the disk yet"""

    def __init__(
        self,
        name: str,
        w: int,
        h: int,
        ux: float,
        uy: float,
        wrap: bool = False,
        base: Cloth = IVORY,
        mx: float = 1.0,
        my: float = 1.0,
        seed: int = 1,
    ) -> None:
        """w,h pixels; ux,uy canvas size in units; wrap: the left and right edges meet; mx,my metres per unit"""
        self.name: str = name
        self.w: int = w
        self.h: int = h
        self.ux: float = ux
        self.uy: float = uy
        self.wrap: bool = wrap
        self.base: Cloth = base
        self.mx: float = mx
        self.my: float = my
        self.seed: int = seed
        self.ops: list[Work] = []

    # p is always a path in canvas units
    def fold(
        self,
        p: Way,
        w: float,
        side: int = 1,
        amp: float = 1.0,
        grow: float = 0.45,
        die: float = 1.15,
        crease: float = 0.75,
        lift: float = 0.6,
        roll: float = 0.0009,
        start: float = 0.03,
        lost: float = 0.55,
    ) -> None:
        """drawn fold from the held end to the free end; w = reach of the shade in metres, side: +1 the shade falls to
        the right in the picture. See stitch.Sheet.fold"""
        self.ops.append(Fold(_rounded(p), w, side, amp, grow, die, crease, lift, roll, start, lost))

    def shade(self, p: Way, val: float, blur: float) -> None:
        self.ops.append(Shade(_rounded(p), val, blur))

    def cord(self, p: Way, w: float, thread: Thread = GOLDW, metal: float = 1.0) -> None:
        self.ops.append(Cord(_rounded(p), w, thread, metal))

    def sew(
        self,
        p: Way,
        col: str = "#DCC8C0",
        on: float = 0.0023,
        off: float = 0.0010,
        w: float = 0.00052,
        pull: float = 0.05,
        cross: float = 0.07,
    ) -> None:
        self.ops.append(Seam(_rounded(p), col, on, off, w, pull, cross))

    def knot(self, x: float, y: float, r: float) -> None:
        self.ops.append(Knot(x, y, r))

    def down(self, depth: float, reach: float) -> None:
        """shade that hangs from the top edge, reach in metres"""
        self.ops.append(Hang(depth, reach, foot=False))

    def foot(self, depth: float, reach: float) -> None:
        """the same from the lower edge"""
        self.ops.append(Hang(depth, reach, foot=True))

    def gleam(self, bands: Sequence[Gleam]) -> None:
        self.ops.append(Gleams([Gleam(*b) for b in _rounded(bands)]))

    def diaper(self, strength: float, cell: float) -> None:
        self.ops.append(Diaper(strength, cell))

    def hem(self, at: float) -> None:
        self.ops.append(Hem(at))

    def twill(self, strength: float, pitch: float) -> None:
        self.ops.append(Twill(strength, pitch))

    def field(
        self, uu: F64, w: F64, ds: F64, al: F64, jobs: Sequence[Trim], rng: Sequence[tuple[float, float]] = ()
    ) -> None:
        """trims that run along an edge at a true distance from it: ds distance grid (rows w x columns uu), al arc
        length of the edge per column; rng = [(u0,u1)..] where they are worked, everywhere when empty"""
        self.ops.append(
            Field(
                uu=np.round(uu, 6).tolist(),
                w=np.round(w, 6).tolist(),
                dist=_rounded(ds),
                al=np.round(al, 6).tolist(),
                jobs=list(jobs),
                worked=[(float(a), float(b)) for a, b in rng],
            )
        )

    def flower(self, c: tuple[float, float], r: float, petals: int, rot: float, seed: int, mat: F64) -> None:
        """embroidered sunburst: slim drop petals in satin stitch round a corded ring; mat: circle on the cloth ->
        canvas"""
        self.ops.append(Flower(np.round(np.array(c, float), 6).tolist(), r, petals, rot, seed, _rounded(mat)))

    def sprig(self, c: tuple[float, float], h: float, thread: Thread, rot: float, leaves: int, mat: F64) -> None:
        self.ops.append(Sprig(np.round(np.array(c, float), 6).tolist(), h, thread, rot, leaves, _rounded(mat)))

    # ---------------------------------------------------------------- work
    def metres(self, p: Way) -> F64:
        """canvas units -> metres on the sheet, y upwards"""
        return np.asarray(p, float) * np.array([self.mx, -self.my])

    def spans(self, ps: list[list[float]]) -> list[list[list[float]]]:
        """a straight line right round a closed piece is worked in two halves"""
        if not self.wrap or len(ps) != 2 or abs(ps[1][0] - ps[0][0]) < self.ux * 0.98:
            return [ps]
        (a, b), (c, d) = ps
        m, e = (a + c) / 2, self.ux * 0.004
        return [[[a, b], [m + e, (b + d) / 2]], [[m - e, (b + d) / 2], [c, d]]]

    def frame(self, s: stitch.Sheet, c: list[float], mat: list[list[float]]) -> None:
        (a, b), (d, e) = mat
        s.frame(self.metres([c])[0], np.array([[self.mx * a, -self.mx * b], [-self.my * d, self.my * e]]))

    def work(self) -> stitch.Sheet:
        s = stitch.Sheet(
            width=self.w,
            height=self.h,
            x0=0.0,
            dx=self.ux * self.mx / self.w,
            ys=-(np.arange(self.h) + 0.5) / self.h * self.uy * self.my,
            wrap=self.wrap,
            seed=self.seed,
        )
        for op in self.ops:
            op.work(self, s)
        return s

    def save(self) -> tuple[str, str, str]:
        """-> (lit picture, shaded picture, relief)"""
        os.makedirs(TEX, exist_ok=True)
        key = repr((self.w, self.h, self.ux, self.uy, self.wrap, self.base, self.mx, self.my, self.seed, self.ops))
        for f in (__file__, stitch.__file__):
            with open(f, encoding="utf8") as g:
                key += g.read()
        h = hashlib.md5(key.encode()).hexdigest()[:10]
        lit, shaded, relief = (f"{TEX}/{self.name}_{h}_{n}.png" for n in "lsh")
        if not all(os.path.exists(p) for p in (lit, shaded, relief)):
            s = self.work()
            c = self.base
            stitch.save_rgb(lit, s.paint(*c.lit, ao=c.ao, cast=c.cast), 1 - s.me * s.a)
            stitch.save_rgb(shaded, s.paint(*c.shaded, shade=c.dark, ao=0.5, cast=0.2))
            stitch.save_h(relief, s.height())
        return lit, shaded, relief

def mat(name: str, paint: Paint, look: Look) -> bpy.types.Material:
    """toon material from a painting, with its relief"""
    from char.lib import costume_fx, toon

    lit, shaded, relief = paint.save()
    m = toon.toon(
        name=name,
        base=paint.base.plain[0],
        shade=paint.base.plain[1],
        threshold=look.threshold,
        spec=look.spec,
        spec_col=look.spec_col,
        spec_size=look.spec_size,
        image=lit,
        shade_image=shaded,
        tones=look.tones,
        rim_depth=look.rim_depth,
    )
    return costume_fx.relief(m, relief, metal=True, base=lit)
