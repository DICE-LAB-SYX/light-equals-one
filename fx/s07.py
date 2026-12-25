from __future__ import annotations

from collections.abc import Collection, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
import json
import math
import os
import sys
import time
from typing import Final, Literal, NamedTuple, final

from blender.lib import gpuslot
from common.kinds import F32, F64, Floats, Records
from common.opts import opt
from common.paths import ROOT
from common.say import say
from common.size import WIDTH, ZOOM
from comp import film
from comp.engine import read_exr
from fx import gate, splash
from fx.splash import Cam, Foam, Fog, Lamps, Rgb, Sheet, Splash

import OpenEXR
import numpy as np

R: Final[str] = ROOT
type Kind = Literal["col", "aisle", "pylon", "ring"]

class Hit(NamedTuple):
    """a stone that comes up through the sea: film frame, place"""

    f0: float
    x: float
    y: float

@final
@dataclass(frozen=True, slots=True)
class Events:
    """what happens in the scene of S07.py: the stones, and the arches that lock (film frame, place)"""

    sun: tuple[float, float, float]
    hits: dict[Kind, list[Hit]]
    locks: list[tuple[float, float, float, float]]

    @classmethod
    def read(cls, path: str) -> Events:
        with open(path) as h:
            ev = json.load(h)
        kinds: tuple[Kind, ...] = ("col", "aisle", "pylon", "ring")
        return cls(
            sun=tuple(ev["sun"]),
            hits={k: [Hit(*q) for q in ev[k]] for k in kinds},
            locks=[tuple(q) for q in ev["lock"]],
        )

EV: Final[Events] = Events.read(f"{R}/shots/S07/events.json")
SUN: Final[F64] = np.array(EV.sun, float) / np.linalg.norm(EV.sun)
W: Final[int] = WIDTH
H: Final[int] = round(804 * ZOOM)
LEAD: Final[float] = 2.2  # frames between the top of a column breaking the water and its kick

@final
@dataclass(frozen=True, slots=True)
class Spray:
    """drops of a sheet: how many, their sizes (smallest, how steeply the large ones get rare, largest), speed with which
    they come free, age at which they do"""

    n: int
    r: tuple[float, float, float]
    kick: float
    pinch: tuple[float, float]

@final
@dataclass(frozen=True, slots=True)
class Threads:
    """strands of a sheet: how many, radius, number of beads, share of the way of the sheet that they are long"""

    n: int
    r: tuple[float, float]
    beads: tuple[int, int]
    span: tuple[float, float]

@final
@dataclass(frozen=True, slots=True)
class Stage:
    """one of the sheets that a stone throws up. start: frames after the kick"""

    start: float
    sheet: Sheet
    drops: Spray
    threads: Threads | None = None

def ss(a: float, b: float, x: float) -> float:
    u = min(max((x - a) / (b - a), 0.0), 1.0)
    return u * u * (3 - 2 * u)

def rise(t: float) -> float:
    """how far a column has come out, t frames after its kick (cathedral.rise)"""
    t = (t + 2.6) / 24
    w = 2 * math.pi / 0.55
    z = 0.70
    wd = w * math.sqrt(1 - z * z)
    return 0.0 if t <= 0 else 1 - math.exp(-z * w * t) * (math.cos(wd * t) + z * w / wd * math.sin(wd * t))

# ---------------------------------------------------------------- what one column does to the sea (lengths in metres)
COL: Final[list[Stage]] = [
    # what the shaft tears up with it: a few tall tongues
    Stage(
        start=-LEAD,
        sheet=Sheet(
            r0=1.9,
            height=23.0,
            low=0.12,
            out=3.6,
            te=0.36,
            fingers=9,
            brake=0.23,
            way=0.95,
            white=0.44,
            end=1.24,
            ribs=0.50,
            torn=1.0,
            waves=0.9,
            sway=1.8,
            hole=(1.15, 0.40),
            holds=0.17,
            opens=0.38,
            g=13.0,
            n=(1024, 224),
        ),
        drops=Spray(n=3200, r=(0.0056, 2.35, 0.050), kick=1.5, pinch=(0.14, 0.78)),
        threads=Threads(n=34, r=(0.026, 0.066), beads=(4, 11), span=(0.10, 0.26)),
    ),
    # the crown of the first hit
    Stage(
        start=-LEAD,
        sheet=Sheet(
            r0=2.3,
            height=14.0,
            low=0.30,
            out=5.4,
            te=0.40,
            fingers=13,
            brake=0.20,
            way=0.72,
            white=0.50,
            end=1.24,
            ribs=0.42,
            torn=1.05,
            waves=1.0,
            sway=1.3,
            hole=(1.05, 0.40),
            holds=0.21,
            opens=0.42,
            g=13.0,
            n=(1536, 192),
        ),
        drops=Spray(n=4400, r=(0.0056, 2.35, 0.050), kick=1.7, pinch=(0.12, 0.75)),
        threads=Threads(n=38, r=(0.024, 0.060), beads=(3, 9), span=(0.08, 0.22)),
    ),
    # the plinth follows: wider and lower
    Stage(
        start=2.6,
        sheet=Sheet(
            r0=2.75,
            square=0.8,
            height=8.4,
            low=0.34,
            out=6.8,
            te=0.44,
            fingers=17,
            brake=0.18,
            way=0.66,
            white=0.55,
            end=1.15,
            ribs=0.42,
            torn=1.0,
            waves=1.0,
            sway=1.0,
            hole=(0.95, 0.42),
            holds=0.18,
            opens=0.40,
            g=13.0,
            n=(1536, 192),
        ),
        drops=Spray(n=3400, r=(0.0055, 2.35, 0.046), kick=1.6, pinch=(0.12, 0.7)),
        threads=Threads(n=26, r=(0.020, 0.052), beads=(3, 8), span=(0.08, 0.20)),
    ),
    # drops thrown low over the sea, no sheet: the foot itself is foam
    Stage(
        start=2.4,
        sheet=Sheet(
            r0=2.9,
            square=0.8,
            height=2.6,
            low=0.35,
            out=7.5,
            te=0.26,
            fingers=23,
            brake=0.14,
            way=0.45,
            torn=0.8,
            waves=0.0,
            sway=0.9,
            end=1e-3,
            g=12.0,
            n=(16, 16),
        ),
        drops=Spray(n=1700, r=(0.0055, 2.2, 0.028), kick=2.4, pinch=(0.02, 0.30)),
    ),
]
# water that falls from the capital and out of the vaults
VEIL: Final[dict[str, Stage]] = {
    "cap": Stage(
        start=3.6,
        sheet=Sheet(
            kind=1,
            z=42.4,
            col=44.0,
            r0=3.05,
            height=1.0,
            out=0.8,
            jump=7.0,
            te=0.95,
            fingers=17,
            ribs=0.45,
            torn=0.75,
            hole=(0.85, 0.42),
            holds=0.17,
            opens=0.50,
            thick=0.09,
            white=0.46,
            end=1.75,
            g=10.5,
            since=3.6,
        ),
        drops=Spray(n=2300, r=(0.0052, 2.3, 0.036), kick=0.8, pinch=(0.20, 1.05)),
        threads=Threads(n=230, r=(0.015, 0.040), beads=(3, 9), span=(0.10, 0.32)),
    ),
    "mid": Stage(
        start=3.0,
        sheet=Sheet(
            kind=1,
            z=25.9,
            col=44.0,
            r0=2.15,
            height=1.0,
            out=0.6,
            jump=4.5,
            te=0.80,
            fingers=15,
            ribs=0.40,
            torn=0.65,
            hole=(0.75, 0.42),
            holds=0.16,
            opens=0.46,
            thick=0.08,
            white=0.46,
            end=1.55,
            g=10.5,
            since=3.0,
        ),
        drops=Spray(n=1300, r=(0.0050, 2.3, 0.032), kick=0.7, pinch=(0.18, 0.95)),
        threads=Threads(n=130, r=(0.014, 0.034), beads=(3, 8), span=(0.10, 0.30)),
    ),
    "ais": Stage(
        start=3.4,
        sheet=Sheet(
            kind=1,
            z=25.6,
            col=44.0,
            r0=1.90,
            height=1.0,
            out=0.6,
            jump=4.5,
            te=0.80,
            fingers=15,
            ribs=0.40,
            torn=0.65,
            hole=(0.75, 0.42),
            holds=0.16,
            opens=0.46,
            thick=0.08,
            white=0.46,
            end=1.55,
            g=10.5,
            since=3.4,
        ),
        drops=Spray(n=1300, r=(0.0050, 2.3, 0.032), kick=0.7, pinch=(0.18, 0.95)),
        threads=Threads(n=130, r=(0.014, 0.034), beads=(3, 8), span=(0.10, 0.30)),
    ),
}

def seeds(q: Spray, seed: int, te: float, sc: float, tip: float = 2.6) -> F32:
    """drops of one sheet -> rows for struct Dr of splash.py (the first number is filled in later). They come in
    clusters of very different size: a piece of the sheet bursts, and its drops fly on nearly the same way but not on a
    line. A few big clumps, many small ones"""
    r = np.random.default_rng(seed)
    n = q.n
    c = np.maximum((r.pareto(1.15, n) * 2.5).astype(int) + 1, 1).clip(1, 60)
    g = np.repeat(np.arange(n), c)[:n]
    m = g.max() + 1
    u = r.random(m) ** tip
    w = (0.012 + 0.10 * r.random(m) ** 2)[g]
    a, al, mx = q.r
    ph = (r.random(m) * 2 * np.pi)[g] + r.normal(0, 1, n) * w
    t0 = np.abs(u[g] + r.normal(0, 1, n) * w * 0.9) * te * 0.8
    pin = (q.pinch[0] + (q.pinch[1] - q.pinch[0]) * r.random(m) ** 1.4)[g] + 0.10 * r.random(n)
    big = np.minimum(a * (1 - r.random(n) * 0.997) ** (-1 / al), mx) * np.exp(r.normal(0, 0.35, n))
    return np.stack(
        [
            np.zeros(n),
            ph,
            np.minimum(t0, te * 0.98),
            pin,
            big * sc,
            q.kick * sc**0.5 * (0.35 + 1.3 * r.random(n) ** 1.5),
            (r.random(m) ** 1.7 * 0.85)[g],
            g + seed % 977,
        ],
        1,
    ).astype("f4")

def strings(q: Threads, seed: int, te: float, sc: float, kind: int = 0) -> F32:
    """strands of one sheet -> rows for struct Sr of splash.py"""
    r = np.random.default_rng(seed + 5)
    n = q.n
    a = (r.random(n) ** 1.6 * 0.26 if kind == 0 else r.random(n) * 0.80) * te
    ls = (q.span[0] + (q.span[1] - q.span[0]) * r.random(n) ** 1.5) * te
    rs = np.exp(r.uniform(np.log(q.r[0]), np.log(q.r[1]), n))
    return np.stack(
        [
            np.zeros(n),
            r.random(n) * 2 * np.pi,
            a,
            np.minimum(a + ls, te * 0.98),
            rs * sc,
            r.uniform(*q.beads, n),
            r.random(n) ** 1.25 * 0.9,
            np.arange(n) * 1.37 + seed % 613,
        ],
        1,
    ).astype("f4")

@final
@dataclass(frozen=True, slots=True)
class Close:
    """what a column behind her face changes in one of its sheets"""

    height: float = 1.0
    low: float | None = None
    fingers: int | None = None
    white: float = 1.0
    end: float | None = None

# columns behind her face: fewer, with dark between them, not a wall
CLOSE: Final[dict[int, Close]] = {
    0: Close(height=0.95, low=0.02, fingers=5, white=0.60, end=0.50),
    1: Close(height=0.62, low=0.03, fingers=6, white=0.60, end=0.44),
    2: Close(height=0.36, low=0.06, fingers=7, white=0.60, end=0.42),
    3: Close(height=0.6),
}
SIZE: Final[dict[Kind, float]] = {"col": 1.0, "aisle": 0.66, "pylon": 0.62, "ring": 0.8}
FALLS: Final[dict[Kind, tuple[str, ...]]] = {"col": ("cap", "mid"), "aisle": ("ais",), "pylon": (), "ring": ()}

@final
class Burst:
    """all the water of one column: which sheets are in the air at frame f, their strands and drops, their foam and
    mist"""

    def __init__(self, kind: Kind, hit: Hit, cam: Cam) -> None:
        self.kind: Kind = kind
        f0, x, y = hit
        self.f0: float = f0
        self.x: float = x
        self.y: float = y
        self.k: float = SIZE[kind]
        d = math.hypot(x - cam.pos(f0 + 6)[0], y - cam.pos(f0 + 6)[1])
        self.lod: float = min(max(1.0, d / 25.0), 4.2)
        self.sd: float = ((x * 0.371 + y * 0.1137 + f0 * 0.0173) % 1.0) * 0.94 + 0.03
        self.side: float = -1.0 if x > 0 else 1.0
        # few: once the lens is close to her, and later when the church closes, there is less of it: the dark between
        # the columns stays open
        self.few: float = 1.0 if f0 < 560 else 0.42 if f0 < 590 else 0.26
        # number of the sheet (from 10 on: those that fall from above) and the sheet
        self.stages: list[tuple[int, Stage]] = []
        for i, st in enumerate(COL if kind != "ring" else COL[1:]):
            self.stages.append((i, replace(st, sheet=self.scale(st.sheet, i))))
        for i, v in enumerate(FALLS[kind]):
            q = replace(VEIL[v].sheet)
            q.hole = (q.hole[0] * self.lod**0.55, q.hole[1])
            q.scale = self.lod**0.45 * 0.70
            q.seed = self.sd + 5.1 + i * 1.7
            q.n = (int(1024 / self.lod**0.7), int(256 / self.lod**0.4))
            q.drift = (0.12 * self.side, -0.7)
            q.end *= 1.0 if f0 < 560 else 0.75
            q.te *= 1.0 if f0 < 560 else 0.7
            self.stages.append((10 + i, replace(VEIL[v], sheet=q)))
        self._rows: dict[int, tuple[F32, F32 | None]] = {}

    def scale(self, sheet: Sheet, i: int) -> Sheet:
        q = replace(sheet)
        k = self.k
        hidden = q.end < 0.01  # only its drops are ever seen
        q.seed = self.sd + 1.3 * i
        q.r0 = q.r0 * (0.62 if self.kind != "col" else 1.0)
        q.height *= k
        q.out *= k**0.8
        q.hole = (q.hole[0] * self.lod**0.75, q.hole[1])
        q.scale = self.lod**0.75
        q.n = (max(int(q.n[0] / self.lod**0.7), 16), max(int(q.n[1] / self.lod**0.5), 16))
        q.drift = (0.30 * self.side, -0.55)
        q.petals = 1.2 * k
        q.since = 0.0 if self.side > 0 else math.pi
        q.sway = q.sway * k
        q.torn = q.torn * k**0.5  # tall tongues lean a little towards the nave
        if self.f0 >= 560:
            a = CLOSE[i]
            q.hole = (q.hole[0] * 1.7, 0.85)
            q.waves = q.waves * 0.45
            q.torn *= 0.55
            q.height *= a.height
            q.low = q.low if a.low is None else a.low
            q.fingers = a.fingers or q.fingers
            q.white = q.white * a.white
            q.holds = 0.26
            q.opens = 0.50
            # she fills the picture, the water is far out of focus: whole sheets that rise, stand and are gone, no net
            q.end = a.end or q.end
        if self.kind != "col":
            q.te *= 0.86
            q.brake *= 0.86
            q.way *= 0.86
            q.end *= 0.86
            if self.f0 >= 560 or not hidden:
                q.holds *= 0.86
                q.opens *= 0.86
        return q

    def rows(self, i: int, st: Stage) -> tuple[F32, F32 | None]:
        """drops and strands of a sheet, made when it is first seen"""
        if i not in self._rows:
            m = self.few * (1.0 if self.kind == "col" else 0.55)
            seed = int(self.sd * 1e6) + i * 7919
            te = st.sheet.te
            drops = seeds(
                q=replace(st.drops, n=int(st.drops.n * m / self.lod**0.6)),
                seed=seed,
                te=te,
                sc=self.lod**0.80,
                tip=2.6 if i < 10 else 1.0,
            )
            th = st.threads
            self._rows[i] = (
                drops,
                strings(
                    q=replace(th, n=max(int(th.n * m**0.8 / self.lod**0.45), 2)),
                    seed=seed,
                    te=te,
                    sc=self.lod**0.75,
                    kind=0 if i < 10 else 1,
                )
                if th and self.f0 < 560
                else None,
            )
        return self._rows[i]

    def at(self, f: int) -> tuple[list[Records], list[tuple[int, F32]], list[tuple[int, F32]]]:
        """-> sheets, [(number of the sheet, drops)], [(number of the sheet, strands)]"""
        s_all: list[Records] = []
        ds: list[tuple[int, F32]] = []
        ts: list[tuple[int, F32]] = []
        for i, st in self.stages:
            t = (f - self.f0 - st.start) / 24.0
            if t <= 0.004 or t > 4.2:
                continue
            s_all.append(st.sheet.record(self.x, self.y, t))
            drops, strands = self.rows(i, st)
            ds.append((len(s_all) - 1, drops))
            if strands is not None and t < st.sheet.end * 1.45 + st.sheet.te:
                ts.append((len(s_all) - 1, strands))
        return s_all, ds, ts

    def mist(self, f: int) -> list[Fog]:
        t = (f - self.f0 + 1.5) / 24.0
        if not 0 < t < 3.4:
            return []
        k = self.k
        near = self.f0 < 560
        ls = [
            Fog(
                x=self.x,
                y=self.y,
                dens=0.240
                * k
                / self.lod**0.35
                * (1.0 if near else 0.28)
                * (1 - math.exp(-t / 0.10))
                * math.exp(-max(t - 0.30, 0) / 0.75),
                age=t,
                radius=(2.8 + 5.6 * (1 - math.exp(-t / 0.40)) + 0.9 * t) * k**0.7,
                height=(1.0 + 2.6 * (1 - math.exp(-t / 0.40))) * k**0.6 * (1.0 if near else 0.7),
                free=0.0,
                size=1.5 + 0.5 * self.lod**0.5,
            )
        ]
        if t < 1.6 and near:
            # the finest spray stands round the tongues for a moment
            ls.append(
                Fog(
                    x=self.x,
                    y=self.y,
                    dens=0.085 * k / self.lod**0.35 * (1 - math.exp(-t / 0.08)) * math.exp(-max(t - 0.25, 0) / 0.42),
                    age=t * 1.7,
                    radius=(2.6 + 3.6 * (1 - math.exp(-t / 0.35))) * k**0.7,
                    height=(2.0 + 5.5 * (1 - math.exp(-t / 0.22))) * k,
                    free=0.0,
                    size=1.1 + 0.4 * self.lod**0.5,
                )
            )
        return ls

    def foam(self, f: int) -> Foam | None:
        t = (f - self.f0 + 1.6) / 24.0
        if not 0 < t < 2.3:
            return None
        k = self.k**0.8 * (1.0 if self.f0 < 560 else 0.7)
        return Foam(
            x=self.x,
            y=self.y,
            age=t,
            scale=k * self.lod**0.25,
            radius=k * (2.7 + 3.3 * (1 - math.exp(-t / 0.42)) + 0.65 * t) - (1.0 - self.k) * 1.2,
            width=k * (0.75 + 1.05 * (1 - math.exp(-t / 0.22)) + 0.30 * t),
            height=k
            * (1.9 * (1 - math.exp(-t / 0.07)) * math.exp(-max(t - 0.20, 0) / 0.42) + 0.17 * (1 - math.exp(-t / 0.10))),
            thick=1.0 - ss(0.55, 2.2, t),
        )

# ---------------------------------------------------------------- light
def look(f: int) -> Lamps:
    b = ss(540, 566, f)  # b: the lens has turned away from the sun
    kd = np.array([-0.62, 0.74, 0.26])
    kd /= np.linalg.norm(kd)
    # the lamp of S07.py that rakes over the stone
    e = float(np.interp(f, [545, 562, 640, 690, 712], [0, 1, 1, 0.32, 0]))
    g = max(0.0, 1 - abs(f - 655.5) / 10) ** 1.5  # the sun in the floor lights the water from below
    return Lamps(
        down=(1.5 * g, 0.86 * g, 0.30 * g),
        key_dir=(float(kd[0]), float(kd[1]), float(kd[2])),
        key=(1.50 * e, 1.12 * e, 0.70 * e),
        glint=(96.0 * b, 68.0 * b, 41.0 * b),
        milk=1.0 - 0.45 * b,
        sun=(float(SUN[0]), float(SUN[1]), float(SUN[2])),
        sun_col=(0.30, 0.212, 0.126),
        sky=(0.62, 0.32, 0.135),
        low=(0.055, 0.033, 0.026),
        fill=(0.146 + 0.010 * b, 0.118 - 0.012 * b, 0.106 - 0.030 * b),
        glow=(1.5, 0.95, 0.48),
        core=(15.0, 11.0, 6.6),
        env=(3.0 - 1.6 * b, 260.0, 0.02, 0.9),
    )

def columns(f: int) -> F32:
    """what shades the water and stands in the sea: (x,y,radius,top)"""
    stones: tuple[tuple[Kind, float, float], ...] = (("col", 1.45, 44.0), ("aisle", 0.95, 26.4), ("pylon", 0.85, 62.0))
    ls = [(x, y, r, h * min(rise(f - f0), 1.0)) for k, r, h in stones for f0, x, y in EV.hits[k] if f > f0 - 2.6]
    return np.array(ls, "f4").reshape(-1, 4)

def feet(f: int) -> F32:
    """the stones that stand in the sea: (x,y,half width)"""
    stones: tuple[tuple[Kind, float], ...] = (("col", 2.45), ("aisle", 1.65), ("pylon", 1.6))
    ls = [(x, y, h) for k, h in stones for f0, x, y in EV.hits[k] if f > f0 - 2.6]
    return np.array(ls, "f4").reshape(-1, 3)

def bursts(cam: Cam) -> list[Burst]:
    return [Burst(k, hit, cam) for k, hits in EV.hits.items() for hit in hits]

def tint(k: float, c: Rgb) -> Rgb:
    return k * c[0], k * c[1], k * c[2]

def in_view(cam: Cam, f: int, x: float, y: float, r: float = 12.0) -> bool:
    e = cam.view(f) @ np.array([x, y, 3.0, 1.0])
    z = -e[2]
    return z > -r and abs(e[0]) < (max(z, 0.0) * W * 0.5 / cam.fpx(f) + r * 1.4)

# the beat on which her boot lights the sun in the floor: twenty-four strings of water beads open round her like a
# chandelier and fall. Beads only: a clear film over the golden drawing looks like broken glass
FLOWER: Final[Hit] = Hit(f0=654.0, x=0.0, y=123.5)
# end: its film is never drawn
FILM: Final[Sheet] = Sheet(
    r0=0.98,
    square=0.0,
    fingers=124,
    height=1.05,
    low=0.05,
    out=1.75,
    te=0.16,
    brake=0.16,
    way=0.40,
    ribs=0.0,
    torn=0.02,
    end=1e-3,
    scale=0.2,
    drift=(0.0, -0.10),
    g=8.5,
    n=(16, 16),
    seed=0.5,
    petals=0.0,
)

@cache
def beads() -> F32:
    """the drops of the flower, rows for struct Dr of splash.py"""
    r = np.random.default_rng(24)
    ls: list[Floats] = []
    for i in range(24):
        n = 17 if i % 2 == 0 else 12
        u = (np.arange(n) + 0.5) / n
        a = (i + 0.5) / 24 * 2 * np.pi
        rs = (0.027 - 0.018 * u**0.45) * (1.0 if i % 2 == 0 else 0.78) * np.exp(r.normal(0, 0.14, n))
        ls.append(
            np.stack(
                [
                    np.zeros(n),
                    np.full(n, a) + r.normal(0, 0.004, n),
                    u * 0.125,
                    np.full(n, 0.02),
                    rs,
                    np.full(n, 0.035),
                    np.zeros(n),
                    np.full(n, i * 13.0),
                ],
                1,
            )
        )
        m = 26
        ls.append(
            np.stack(
                [
                    np.zeros(m),
                    a + r.normal(0, 0.035, m),
                    r.random(m) * 0.11,
                    0.03 + 0.22 * r.random(m),
                    np.minimum(0.0030 * (1 - r.random(m) * 0.98) ** (-1 / 2.4), 0.008),
                    np.full(m, 0.30),
                    np.zeros(m),
                    i * 13.0 + r.integers(0, 6, m),
                ],
                1,
            )
        )
    return np.concatenate(ls).astype("f4")

def flower(f: int) -> Records | None:
    t = (f - FLOWER.f0 + 0.6) / 24.0
    return FILM.record(FLOWER.x, FLOWER.y, t) if 0 < t < 1.1 else None

# ---------------------------------------------------------------- gold
def sparks(f: int) -> F32:
    """what the stones strike out of each other when an arch locks"""
    ls: list[F64] = []
    for f0, x, y, z in EV.locks:
        if not -1 < f - f0 < 42:
            continue
        r = np.random.default_rng(int(f0 * 17 + x * 5 + y) & 0xFFFF)
        n = 520 if x == 0 else 260
        v = r.normal(0, 1, (n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        v *= 2.0 + 17.0 * r.random((n, 1)) ** 1.8
        v[:, 2] = v[:, 2] * 0.75 + 1.4
        ls.append(
            np.concatenate(
                [
                    np.array([x, y, z]) + r.normal(0, 0.14, (n, 3)),
                    (f0 / 24.0 + 0.035 * r.random(n) ** 2)[:, None],
                    v,
                    (0.40 + 1.25 * r.random(n) ** 1.4)[:, None],
                ],
                1,
            )
        )
    return np.concatenate(ls).astype("f4") if ls else np.zeros((0, 8), "f4")

# ---------------------------------------------------------------- one frame
PARTS: Final[tuple[str, ...]] = ("sheets", "strands", "drops", "mist", "foam", "sea", "sparks", "front")

def joined(ls: list[tuple[int, F32]]) -> F32 | None:
    """the rows of all sheets, their first number is that of the sheet"""
    return np.concatenate([np.concatenate([np.full((len(q), 1), i, "f4"), q[:, 1:]], 1) for i, q in ls]) if ls else None

def nearer(a: F32, b: F32) -> F32:
    """of two distances, 0 where there is nothing"""
    return np.where((a <= 0) | ((b > 0) & (b < a)), b, a)

class Drawn(NamedTuple):
    behind: F32  # water behind her and before her, premultiplied RGBA
    front: F32
    sheets: int
    drops: int
    strands: int

def draw(
    g: Splash, bs: list[Burst], f: int, plate: F32, z: F32, her: float = 0.0, parts: Collection[str] = PARTS
) -> Drawn:
    """her: her distance from the lens"""
    cam = g.cam
    far_ = look(f)
    # the flower stands right over the sun in the floor, the columns far from it
    near_ = replace(far_, down=tint(3.6, far_.down))
    g.scene(f, plate, z, far_, columns(f))
    s_all: list[Records] = []
    ds: list[tuple[int, F32]] = []
    ts: list[tuple[int, F32]] = []
    ms: list[Fog] = []
    fos: list[Foam] = []
    new = min(
        [
            f - b.f0
            for b in bs
            if b.kind == "col" and 0 <= f - b.f0 + LEAD and math.hypot(b.x - cam.pos(f)[0], b.y - cam.pos(f)[1]) < 45
        ]
        or [99]
    )
    ks = g.moments * 2 if new < 7 else g.moments  # more moments per picture while the water shoots up close by
    for b in bs:
        if not -LEAD < f - b.f0 < 110 or not in_view(cam, f, b.x, b.y):
            continue
        s, dr, th = b.at(f)
        ds += [(i + len(s_all), q) for i, q in dr]
        ts += [(i + len(s_all), q) for i, q in th]
        s_all += s
        ms += b.mist(f)
        if m := b.foam(f):
            fos.append(m)
    fl = flower(f)
    d = joined(ds) if "drops" in parts else None
    h = joined(ts) if "strands" in parts else None
    no = np.zeros((H, W, 4), "f4"), np.zeros((H, W), "f4")
    coc, fo = cam.blur(f, 2.2)
    g.slab = (float(her), 1e9)
    on = [q for q in s_all if q["g"][2] > 0.01]
    x, dist = g.water(on, None, moments=ks) if "sheets" in parts else no
    far = float(np.average(dist[dist > 0], weights=x[..., 3][dist > 0] + 1e-6)) if (dist > 0).any() else 15.0
    soft = coc * abs(1 / far - 1 / fo)
    x = splash.lens(x, soft)
    if d is not None or h is not None:
        qs, dq = g.water(s_all, d, strands=h, spark=1.6, fstop=2.2, only="drops", moments=ks, own=0.75)
        x = splash.over(qs, x)
        dist = nearer(dist, dq)
    if fl is not None and "drops" in parts:
        g.look = near_
        qs, dq = g.water([fl], beads(), spark=1.6, fstop=2.2, only="drops", moments=ks, own=1.0)
        g.look = far_
        x = splash.over(qs, x)
        dist = nearer(dist, dq)
    o = x
    if "foam" in parts and fos:
        a, b_ = g.foam(fos, dist)
        o = splash.over(splash.lens(a, soft), splash.over(o, splash.lens(b_, soft)))
    if "mist" in parts:
        a, b_ = g.fog(ms, dist)
        o = splash.over(a, splash.over(o, b_))
    if "sea" in parts and (s_all or fl is not None):  # the sea calms down until it is a floor
        g.slab = (0.0, 1e9)
        y = g.water(on, None, mirror=True, moments=8)[0] if on and "sheets" in parts else no[0]
        if d is not None or h is not None:
            y = splash.over(g.water(s_all, d, strands=h, mirror=True, moments=8, spark=1.6, only="drops")[0], y)
        if fl is not None:
            g.look = near_
            y = splash.over(g.water([fl], beads(), mirror=True, moments=8, spark=1.6, only="drops")[0], y)
            g.look = far_
        o = splash.over(o, g.mirror(y, feet(f), rough=1.0 - 0.8 * ss(612, 648, f)))
    g.slab = (float(her), 1e9)
    k = sparks(f)
    if "sparks" in parts and len(k):
        o = o + g.sparks(k, gain=230.0)
    fs = np.zeros((H, W, 4), "f4")
    if "front" in parts and fl is not None and her > 0:
        q = beads()
        e = cam.pos(FLOWER.f0 + 4)
        an = math.atan2(e[1] - FLOWER.y, e[0] - FLOWER.x)
        q = q[np.abs((q[:, 1] - an + np.pi) % (2 * np.pi) - np.pi) > 0.46]  # no string right before her
        g.slab = (0.0, float(her))
        g.look = near_
        fs = g.water([fl], q, moments=ks, spark=1.2, only="drops", own=1.0)[0]
        g.look = far_
    g.slab = (0.0, 1e9)
    return Drawn(o, fs, len(s_all), 0 if d is None else len(d), 0 if h is None else len(h))

def load(f: int, cam: Cam) -> tuple[F32, F32, float]:
    """picture, matte and depth of a Blender frame -> what the water needs: the picture without her, the depth without
    her, her distance"""
    fr = read_exr(gate.frame("S07", f))
    if fr.matte is None or fr.z is None:
        raise RuntimeError(f"frame {f} of S07 has no matte or no depth")
    k = film.whole(fr.matte, fr.z, max(1.0, ZOOM))
    z = np.asarray(fr.z, "f4")
    a = (k > 0.95) & (np.nan_to_num(z, nan=1e10, posinf=1e10) < 1e9)
    r = cam.raw(f)
    soft = (r[16] * 1e-3) ** 2 / 2.2 / (r[17] * 1e-3) * W * 0.5 / max(r[21], 0.1)
    return (
        splash.clean(fr.rgb, k),
        splash.scene_depth(z, np.asarray(fr.matte), soft=soft),
        float(np.median(z[a])) if a.sum() > 30 else 0.0,
    )

def save(path: str, xs: F32) -> None:
    _ = gate.target(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    x = np.nan_to_num(xs, posinf=1e3, neginf=0)
    x[..., :3] = np.clip(x[..., :3], 0, 1e3)
    x[..., 3] = np.clip(x[..., 3], 0, 1)
    x[np.abs(x) < 2e-5] = 0
    with OpenEXR.File(
        {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage},
        {"RGBA": np.ascontiguousarray(x.astype(np.float16))},
    ) as o:
        o.write(path + ".part")
    os.replace(path + ".part", path)

def waiting(js: list[Future[None]]) -> list[Future[None]]:
    """the pictures that are still being written; an error of one that is done is raised here"""
    left: list[Future[None]] = []
    for j in js:
        if j.done():
            j.result()
        else:
            left.append(j)
    return left

def main(args: Sequence[str]) -> None:
    """args: as on the command line, also from blender/lib/layers.py"""
    f0, f1 = map(int, opt(args, "--frames", "474-743").split("-"))
    fs = [int(x) for x in opt(args, "--only", "").split(",")] if "--only" in args else list(range(f0, f1 + 1))
    out = opt(args, "--out", f"{R}/shots/S07")
    parts = tuple(opt(args, "--parts", ",".join(PARTS)).split(","))
    cam = Cam(f"{R}/shots/S07/cam.json", W, H, shutter=0.42)
    ex = ThreadPoolExecutor(5)
    wr = ThreadPoolExecutor(5)
    ahead = {f: ex.submit(load, f, cam) for f in fs[:10]}
    gpuslot.take(need=3000)
    gs = Splash(cam, opt(args, "--moments", 48))
    bs = bursts(cam)
    t = time.time()
    js: list[Future[None]] = []
    for i, f in enumerate(fs):
        for g in fs[i + 1 : i + 10]:
            if g not in ahead:
                ahead[g] = ex.submit(load, g, cam)
        pl, z, her = ahead.pop(f).result()
        q = draw(gs, bs, f, pl, z, her, parts)
        js += [
            wr.submit(save, f"{out}/fxb/{f:04d}.exr", q.behind),
            wr.submit(save, f"{out}/fx/{f:04d}.exr", q.front),
        ]
        js = waiting(js)
        say(
            "WATER",
            f,
            "sheets",
            q.sheets,
            "drops",
            (q.drops, q.strands),
            "cover",
            round(float(q.behind[..., 3].mean()), 3),
            "before her",
            round(float(q.front[..., 3].mean()), 4),
            f"{time.time() - t:.0f}s",
        )
        while len([j for j in js if not j.done()]) > 12:
            time.sleep(0.02)
    for j in js:
        j.result()
    say("DONE", len(fs), "frames", f"{time.time() - t:.0f}s")

if __name__ == "__main__":
    main(sys.argv[1:])
