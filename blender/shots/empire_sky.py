from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import hashlib
import math
import os
import sys
import time
from typing import TYPE_CHECKING, Final, NamedTuple, final

from blender.shots.cloud_kit import Detail, Heads, Veil
from common.kinds import F32, F64, Floats, Point, Row, xyz
from common.opts import opt
from common.paths import ROOT
from common.say import say

import numpy as np

if TYPE_CHECKING:
    from blender.shots.empire_cloudlight import Cloud, World

R: Final[str] = ROOT
EL0: Final[float] = -4.0
CACHE: Final[str] = R + "/blender/shots/_cache"
VER: Final[str] = os.environ.get("SKY_VER", "v2f")
LIGHT: Final[str] = "v2b"
# change VER whenever the picture changes: every shot asks for this very file and stops if it is missing. LIGHT:
# version of the traced light, change it when the clouds themselves change
FILE: Final[str] = f"{CACHE}/sky_day_{VER}.exr"

def sun(az: float = -118.0, el: float = 26.0) -> Point:
    a, e = math.radians(az), math.radians(el)
    return (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))

# The clouds on the right of the opening picture stand almost with the sun behind the camera and would be lit flat. As
# a painter would, the light that falls on the clouds (never the sun of the city) is turned
# towards the side for them: azimuth of the cloud -> degrees clockwise. The way back lies between 80 and 115 degrees,
# where no camera looks.
TURN: Final[tuple[tuple[int, int], ...]] = (
    (-180, 0),
    (-12, 0),
    (12, 24),
    (27, 48),
    (41, 58),
    (60, 66),
    (80, 66),
    (115, 0),
    (180, 0),
)

def turn(az: float | Floats) -> F64:
    a = np.asarray(az, float)
    x, y = zip(*TURN, strict=True)
    return np.radians(np.interp((a + 180) % 360 - 180, x, y))

def sun_for(az: float) -> Point:
    """direction of the light on a cloud that stands at azimuth az"""
    t = float(turn(az))
    x, y, z = sun()
    return (x * math.cos(t) + y * math.sin(t), y * math.cos(t) - x * math.sin(t), z)

# x, y, z, radius (km)
type Ball = tuple[float, float, float, float]

class Heap(NamedTuple):
    """A cloud before it grows. az, dist: where it stands, balls: (n,5) x, y, z, radius, number of the ball below it"""

    name: str
    az: float
    dist: float
    balls: F64

# ---------------- 1. cloud massing: every cloud is a heap of balls (km). az clockwise from +Y ----------------
def tower(
    rng: np.random.Generator,
    az: float,
    dist: float,
    width: float,
    height: float,
    base: float = 0.9,
    lean: float = 0.0,
    skew: float = 0.0,
    crown: float = 1.0,
) -> list[Ball]:
    """A cumulus tower: columns of balls that shrink upwards, then balls on balls (cauliflower)."""
    a = math.radians(az)
    c = np.array([math.sin(a) * dist, math.cos(a) * dist, 0])
    r_ = np.array([math.cos(a), -math.sin(a), 0])
    f_ = np.array([math.sin(a), math.cos(a), 0])
    bs: list[Ball] = []
    ncol = max(3, int(width / 1.6))
    cols: list[tuple[float, float, float]] = []
    for k in range(ncol):
        x = (k / (ncol - 1) - 0.5) * 2
        x += rng.normal() * 0.10
        hh = height * max(0.16, (1 - abs(x - skew) ** 1.35 * 0.92)) * rng.uniform(0.80, 1.06)
        cols.append((x * width * 0.5, rng.normal() * width * 0.16, hh))
    for x, y, hh in cols:
        z = base
        r = width * 0.115 * rng.uniform(0.9, 1.35) * (1 + 0.35 * hh / height)
        while z < base + hh:
            u = (z - base) / hh
            rr = r * (1.0 - 0.42 * u) * (1 + 0.28 * math.sin(u * 9 + x)) * rng.uniform(0.88, 1.12)
            if u > 0.72:
                rr *= crown * 1.12
            p = (
                c
                + r_ * (x * (1 - 0.18 * u) + lean * (z - base) + rng.normal() * rr * 0.33)
                + f_ * (y + rng.normal() * rr * 0.33)
            )
            bs.append((p[0], p[1], z, rr))
            z += rr * 0.62
    return bs

def bank(
    rng: np.random.Generator,
    az0: float,
    az1: float,
    d0: float,
    d1: float,
    n: int,
    h0: float,
    h1: float,
    base: float = 0.9,
) -> list[Ball]:
    bs: list[Ball] = []
    for _k in range(n):
        az = rng.uniform(az0, az1)
        d = rng.uniform(d0, d1)
        w = rng.uniform(1.2, 4.2) * d / 26
        h = rng.uniform(h0, h1) * d / 26
        bs += tower(rng, az, d, w, h, base * rng.uniform(0.85, 1.1))
    return bs

def puff(rng: np.random.Generator, az: float, dist: float, w: float, h: float, base: float = 1.55) -> list[Ball]:
    a = math.radians(az)
    c = np.array([math.sin(a) * dist, math.cos(a) * dist, 0])
    r_ = np.array([math.cos(a), -math.sin(a), 0])
    f_ = np.array([math.sin(a), math.cos(a), 0])
    bs: list[Ball] = []
    m = int(8 + w * 6)
    for _k in range(m):
        x = rng.normal() * 0.38
        e = max(0.12, 1 - abs(x) ** 1.5)
        rr = h * rng.uniform(0.28, 0.62) * e + 0.06
        p = c + r_ * (x * w) + f_ * (rng.normal() * 0.3 * w)
        bs.append((p[0], p[1], base + rr * 0.35 + rng.uniform(0, 1) ** 2 * h * 0.75 * e, rr))
    return bs

def massing() -> list[Heap]:
    """cloud by cloud"""
    rng = np.random.default_rng(56)
    # name, azimuth, distance, first and last ball
    gs: list[tuple[str, float, float, int, int]] = []
    bs: list[Ball] = []

    def add(name: str, az: float, dist: float, balls: list[Ball]) -> None:
        gs.append((name, az, dist, len(bs), len(bs) + len(balls)))
        bs.extend(balls)

    def one(name: str, az: float, dist: float, w: float, h: float, skew: float = 0.0, lean: float = 0.0) -> None:
        add(name, az, dist, tower(rng, az, dist, w, h, skew=skew, lean=lean))

    def many(name: str, a0: float, a1: float, n: int, h0: float, h1: float) -> None:
        add(name, (a0 + a1) / 2, 41.0, bank(rng, a0, a1, 36, 46, n, h0, h1))

    # --- the +Y picture (S24 opening, tower at azimuth 0 stands in the clear blue gap)
    one("N1", 27, 27, 14, 10.6, skew=0.05, lean=-0.05)
    one("N2", 41, 25, 11, 6.6, skew=-0.3)
    one("N3", 15.5, 34, 8, 4.2)
    one("N4", -27, 34, 12, 7.4, skew=-0.25, lean=0.04)
    one("N5", -40, 27, 10, 5.0)
    one("N6", -13.5, 40, 9, 3.4)
    many("BN", -60, 60, 34, 1.0, 2.6)
    # --- the -Y picture (seen from the terrace)
    one("S1", 153, 28, 19, 8.8, skew=-0.05)
    one("S2", 164, 30, 11, 6.2)
    one("S3", 140, 31, 12, 5.6)
    one("S4", 206, 32, 13, 8.0, skew=0.2)
    one("S5", 221, 26, 9, 4.6)
    one("S6", 172, 42, 9, 3.2)
    many("BS", 120, 240, 34, 1.0, 2.6)
    # --- the sides
    one("E1", 72, 30, 13, 8.0)
    one("E2", 96, 34, 14, 6.4, skew=0.3)
    one("E3", 116, 29, 9, 4.4)
    one("W1", -74, 36, 12, 5.6)
    one("W2", -97, 30, 9, 3.6)
    one("W3", -124, 33, 13, 7.2, skew=-0.2)
    many("BE", 60, 120, 18, 1.0, 2.4)
    many("BW", -120, -60, 18, 0.9, 2.0)
    # --- small fair-weather clouds in rows, flat bases, smaller towards the horizon
    for k in range(34):
        az = rng.uniform(-180, 180)
        d = rng.uniform(15, 30)
        if abs(az) < 8 or abs(az - 18) < 6:
            continue
        add(f"P{k:02d}", az, d, puff(rng, az, d, rng.uniform(1.6, 4.2), rng.uniform(0.35, 0.8)))
    # second generation: balls on balls
    out = [(*b, i) for i, b in enumerate(bs)]
    for i, (x, y, z, r) in enumerate(bs):
        for _k in range(9 if r > 0.5 else 5):
            v = rng.normal(size=3)
            v[2] = abs(v[2]) * 0.9 - 0.15
            v /= np.linalg.norm(v)
            s = r * rng.uniform(0.30, 0.55)
            q = np.array([x, y, z]) + v * r * rng.uniform(0.80, 1.0)
            out.append((q[0], q[1], max(q[2], 0.6), s, i))
    # --- a last row of small clouds beyond the others, 57 to 74 km away: between the bases and the horizon the air must
    # not be empty. Own random numbers, so nothing above moves
    r2 = np.random.default_rng(6524)
    far: list[Heap] = []
    for q in range(4):
        ls: list[Ball] = []
        a0 = -180 + 90 * q
        for c in r2.uniform(a0 + 4, a0 + 86, 7):  # in groups with clear air between them
            for _k in range(5):
                ls += tower(
                    rng=r2,
                    az=c + r2.normal() * 4.5,
                    dist=r2.uniform(57, 74),
                    width=r2.uniform(2.0, 7.0),
                    height=r2.uniform(0.4, 1.9) * (1 if r2.random() < 0.8 else 1.7),
                    base=0.62,
                )
        far.append(Heap(f"F{q}", a0 + 45.0, 65.5, np.c_[np.array(ls), np.arange(len(ls))]))
    a_all = np.array(out, float)

    def of(a: int, b: int) -> F64:
        """the balls a..b with all that sit on them; fifth column: the first-generation ball it belongs to"""
        own = a_all[(a_all[:, 4] >= a) & (a_all[:, 4] < b)]
        return np.c_[own[:, :4], own[:, 4] - a]

    return [*(Heap(n, az, d, of(a, b)) for n, az, d, a, b in gs), *far]

# ---------------- 2. shapes ----------------
WIND: Final[tuple[float, float]] = (1.0, 0.18)  # the wind blows with the sunlight: windward sides are the lit ones

@final
@dataclass(slots=True, frozen=True)
class Kind:
    """How one sort of clouds is grown. first, second: coarse and fine generation; hold: how firmly the masses are kept
    in their place; zs, shrink: how flat and how small the balls become before they grow; sink: how much is left of a
    ball in the shade; fine: what is added to the grown cloud"""

    first: Heads
    second: Heads
    hold: float
    rh: float
    shear: float
    zs: float
    shrink: float
    sink: float
    fine: Detail

KINDS: Final[dict[str, Kind]] = {
    "tower": Kind(
        first=Heads(dx=0.09, seconds=300.0, warm=5.0, knob=(1.6, 0.22), headroom=2.5),
        second=Heads(dx=0.040, seconds=112.0, warm=7.0, knob=(0.33, 1.05), lee=0.15),
        hold=1.5,
        rh=0.70,
        shear=7.0,
        zs=0.93,
        shrink=0.96,
        sink=0.45,
        fine=Detail(amp=0.26, len=0.36, wisp=0.65, thin=0.55, torn=0.030, rain=0.0110),
    ),
    "bank": Kind(
        first=Heads(dx=0.12, seconds=240.0, warm=5.0, knob=(1.2, 0.25), headroom=2.5),
        second=Heads(dx=0.07, seconds=110.0, warm=6.0, knob=(0.45, 0.80), lee=0.3),
        hold=1.4,
        rh=0.70,
        shear=5.0,
        zs=0.92,
        shrink=0.96,
        sink=0.5,
        fine=Detail(amp=0.22, len=0.45, wisp=0.6, thin=0.5, torn=0.022, rain=0.0060),
    ),
    "far": Kind(
        first=Heads(dx=0.16, seconds=160.0, warm=4.5, knob=(1.2, 0.3), headroom=2.5),
        second=Heads(dx=0.12, seconds=90.0, warm=5.0, knob=(0.7, 0.6), lee=0.3),
        hold=1.2,
        rh=0.70,
        shear=4.0,
        zs=0.95,
        shrink=1.0,
        sink=0.6,
        fine=Detail(amp=0.18, len=0.5, wisp=0.5, thin=0.5),
    ),
    "puff": Kind(
        first=Heads(dx=0.05, seconds=150.0, warm=2.4, knob=(0.45, 0.3), headroom=0.6),
        second=Heads(dx=0.03, seconds=80.0, warm=3.0, knob=(0.20, 0.8), lee=0.1),
        hold=1.0,
        rh=0.74,
        shear=4.0,
        zs=1.0,
        shrink=1.0,
        sink=0.6,
        fine=Detail(amp=0.07, len=0.18, wisp=1.0, thin=0.35, torn=0.010),
    ),
}
# height of the flat bottoms (km): not all on one line
BASE: Final[dict[str, float]] = {
    "N1": 0.95,
    "N2": 0.82,
    "N3": 1.02,
    "N4": 1.25,
    "N5": 0.95,
    "N6": 1.15,
    "BN": 0.98,
    "S1": 0.95,
    "S2": 1.1,
    "S3": 1.0,
    "S4": 1.2,
    "S5": 0.95,
    "S6": 1.15,
    "BS": 0.98,
    "E1": 0.95,
    "E2": 1.15,
    "E3": 0.95,
    "W1": 1.2,
    "W2": 0.95,
    "W3": 1.1,
    "BE": 0.98,
    "BW": 0.98,
    "F0": 0.62,
    "F1": 0.62,
    "F2": 0.62,
    "F3": 0.62,
}

def kind(n: str) -> str:
    return {"P": "puff", "B": "bank", "F": "far"}.get(n[0], "tower")

def _stored(n: str, k: Kind) -> str:
    """the file of a grown cloud: its name holds everything that decides its shape"""
    settings = [
        *(("T", k.second.seconds), ("T1", k.first.seconds), ("dx", k.second.dx), ("dx1", k.first.dx)),
        *(("hold", k.hold), ("knob", k.second.knob), ("knob1", k.first.knob), ("lee", k.second.lee), ("rh", k.rh)),
        *(("shear", k.shear), ("shrink", k.shrink), ("sink", k.sink)),
        *(("warm", k.second.warm), ("warm1", k.first.warm), ("zs", k.zs)),
    ]
    key = hashlib.md5(repr((n, settings, WIND, BASE.get(n), "e4", TURN)).encode()).hexdigest()[:8]
    return f"{CACHE}/cumulus/{n}_{key}.npz"

def shape(g: Heap) -> Cloud:
    """grows one group, or takes it from the cache"""
    from blender.shots.empire_cloudlight import Cloud

    n, az, dist, bs = g
    sort = kind(n)
    q = KINDS[sort]
    p = _stored(n, q)
    a = math.radians(az)
    arc = dist if sort in ("bank", "far") else 0.0
    base = BASE.get(n, 1.42)
    seed = float(sum(map(ord, n)) % 97)

    def cloud(fs: Floats, ss: Floats, org: Point, dx: float) -> Cloud:
        fine = replace(q.fine, base=base, sun=sun_for(az), seed=seed)
        return Cloud(f=fs, solid=ss, org=org, dx=dx, az=az, dist=dist, arc=arc, fine=fine)

    if os.path.exists(p):
        z = np.load(p)
        return cloud(
            fs=z["F"].astype("f4") / 255,
            ss=z["S"].astype("f4") / 127 * float(z["band"]),
            org=xyz(z["org"]),
            dx=float(z["dx"]),
        )
    from blender.shots import empire_cumulus

    ls = bs.copy()
    if arc:
        r = np.hypot(bs[:, 0], bs[:, 1])
        t = np.arctan2(bs[:, 0], bs[:, 1]) - a
        t = (t + math.pi) % (2 * math.pi) - math.pi
        ls[:, 0], ls[:, 1] = t * arc, r - arc
    else:
        e = bs[:, :2] - np.array([math.sin(a), math.cos(a)]) * dist
        ls[:, 0], ls[:, 1] = e @ np.array([math.cos(a), -math.sin(a)]), e @ np.array([math.sin(a), math.cos(a)])
    # the balls of the second generation stay full only where the light falls; on the waist and on the shaded side
    # they sink into the mass, so that the cloud reads in two or three broad planes
    pa = ls[:, 4].astype(int)
    ls = ls[:, :4]
    sw = np.array(sun_for(az))
    sl = np.array([sw[0] * math.cos(a) - sw[1] * math.sin(a), sw[0] * math.sin(a) + sw[1] * math.cos(a), sw[2]])
    v = ls[:, :3] - ls[pa, :3]
    ln = np.linalg.norm(v, axis=1)
    child = ln > 1e-6
    li = np.where(child, (v @ sl) / np.maximum(ln, 1e-6), 1.0)
    t = np.clip((li + 0.1) / 0.75, 0, 1)
    t = t * t * (3 - 2 * t)
    f_ = q.sink + (1 - q.sink) * t
    ls[child, 3] *= f_[child]
    ls[child, :3] = ls[pa[child], :3] + v[child] * (0.80 + 0.20 * t[child])[:, None]
    ls[:, 3] *= q.shrink
    ls[:, 2] = base + (ls[:, 2] - base) * q.zs
    w = np.array(WIND) / math.hypot(*WIND)
    w = np.array([w[0] * math.cos(a) - w[1] * math.sin(a), w[0] * math.sin(a) + w[1] * math.cos(a)])
    small = sort == "puff"
    m = (1.0, 0.8, 1.2) if small else (2.2, 1.8, 2.6)
    s = ls[:, :2] @ w
    s = (s - (s.min() + s.max()) / 2) / (np.ptp(s) / 2 + 1e-6)
    lee = (
        np.clip((s - 0.05) / 0.8, 0, 1)
        if sort in ("tower", "puff")
        else np.random.default_rng(3).uniform(0, 1, len(ls)) ** 2
    )
    ws = np.c_[ls, 1.15 - lee * (1.15 - q.second.lee)]
    box = (
        ls[:, 0].min() - m[0],
        ls[:, 0].max() + m[0],
        ls[:, 1].min() - m[1],
        ls[:, 1].max() + m[1],
        (ls[:, 2] + ls[:, 3]).max() + m[2],
    )
    say(n, "...")
    climate = empire_cumulus.Climate(
        shear=(float(w[0] * q.shear), float(w[1] * q.shear)),
        still=1.8 if small else 3.0,
        hold=q.hold,
        eddy=0.5 if small else 1.4,
        seed=seed,
        rh=q.rh,
        base=base,
        sunl=xyz(sl),
        eye=(0.0, -dist, 0.18),
        verbose=False,
    )
    dx = q.second.dx
    f, org = empire_cumulus.grow2(ws, box, q.first, q.second, climate)
    s_all = empire_cumulus.distance(f, dx)
    band = float(np.abs(s_all).max())
    os.makedirs(f"{CACHE}/cumulus", exist_ok=True)
    np.savez_compressed(
        p,
        F=(np.clip(f, 0, 1) * 255 + 0.5).astype("u1"),
        S=np.round(s_all.astype("f4") / band * 127).astype("i1"),
        band=band,
        org=np.array(org),
        dx=dx,
    )
    return cloud(f, s_all, org, dx)

# thin sheets that the high wind draws out of the clouds
VEILS: Final[list[Veil]] = [
    Veil(az=20.5, dist=24.0, z=4.9, size=(13.0, 1.5, 0.10), peak=0.010, lift=0.02, seed=1.0),
    Veil(az=33.0, dist=26.0, z=8.6, size=(15.0, 2.2, 0.16), peak=0.012, lift=0.05, seed=2.0),
    Veil(az=-24.0, dist=31.0, z=6.3, size=(13.0, 1.8, 0.13), peak=0.012, lift=0.05, seed=3.0),
    Veil(az=-39.0, dist=22.0, z=3.2, size=(11.0, 1.3, 0.09), peak=0.010, lift=0.01, seed=4.0),
    Veil(az=-12.0, dist=36.0, z=3.4, size=(9.0, 1.4, 0.10), peak=0.010, lift=0.03, seed=5.0),
    Veil(az=160.0, dist=25.0, z=5.2, size=(14.0, 1.6, 0.11), peak=0.010, lift=0.02, seed=6.0),
    Veil(az=150.0, dist=27.0, z=8.0, size=(15.0, 2.2, 0.16), peak=0.012, lift=0.05, seed=7.0),
    Veil(az=203.0, dist=30.0, z=6.6, size=(13.0, 1.8, 0.13), peak=0.012, lift=0.04, seed=8.0),
    Veil(az=74.0, dist=28.0, z=6.4, size=(12.0, 1.8, 0.13), peak=0.011, lift=0.04, seed=9.0),
    Veil(az=-120.0, dist=30.0, z=5.6, size=(12.0, 1.6, 0.12), peak=0.010, lift=0.03, seed=10.0),
]

# ---------------- 3. + 4. bricks and light ----------------
def world(only: Sequence[str] = (), vx: float = 0.025) -> World:
    """only: names of clouds, N* takes all that begin with N; without names the whole sky"""
    from blender.shots import empire_cloudlight

    gs = [
        g
        for g in massing()
        if not only or any(g.name == o or (o.endswith("*") and g.name.startswith(o[:-1])) for o in only)
    ]
    return empire_cloudlight.World([shape(g) for g in gs], vx=vx, ext=80.0, wind=(*WIND, 0.0), veils=VEILS)

SIGMA: Final[float] = 110.0
PHASE: Final[Point] = (0.85, -0.30, 0.12)
EYE: Final[Point] = (0, 0, 0.18)

def light(ws: World, w: int = 16384, el0: float = -1.0, el1: float = 30.0, spp: int = 128) -> tuple[F32, F32]:
    from blender.shots import empire_cloudlight

    belt = empire_cloudlight.View(rect=(0.0, el0, 1.0, el1), eye=EYE, g=PHASE, turn=turn(np.arange(-180.0, 181.0)))
    return empire_cloudlight.quiet(ws.vol(SIGMA), w, round(w * (el1 - el0) / 360), sun(), belt, spp=spp)

# ---------------- 5. colours ----------------
def ss(a: float, b: float, x: Floats) -> Floats:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def mix(a: Row, b: Row, t: Floats) -> Floats:
    return np.asarray(a, "f4") + (np.asarray(b, "f4") - np.asarray(a, "f4")) * np.asarray(t, "f4")[..., None]

SUN_: Final[F64] = np.array(sun())

def skyc(d: F32) -> Floats:
    """clear sky without the disc of the sun"""
    z = d[..., 2]
    e = np.clip(z, 0, 1)
    h = np.hypot(d[..., 0], d[..., 1]) + 1e-6
    a = (d[..., 0] * SUN_[0] + d[..., 1] * SUN_[1]) / h / math.hypot(SUN_[0], SUN_[1])
    g = np.maximum(d @ SUN_.astype("f4"), 0)
    c = mix((0.040, 0.185, 0.560), (0.014, 0.070, 0.300), ss(0.25, 0.95, e))
    c = mix((0.190, 0.460, 0.800), c, ss(0.02, 0.40, e))
    c = mix((0.72, 0.80, 0.80), c, ss(-0.03, 0.15, e))
    c = mix(c, (1.10, 0.86, 0.58), (0.16 + 0.55 * ss(-0.4, 1.0, a)) * np.exp(-np.maximum(z, 0) * 9.0))
    return c + np.array([1.0, 0.72, 0.42], "f4") * (0.30 * g**7 + 0.55 * g**60)[..., None]

# measured against a real congestus and the anvils of Weathering With You: light to shade 3 : 1, the shade 3 to 5
# times as blue as red
@final
@dataclass(slots=True, frozen=True)
class Tone:
    """How the channels of the light become colours. sun, edge: strength of the sunlight and of the rims it lights, low,
    top: its colour on low and on high clouds, sky, sea: colour of the light that comes from there, blue: colour of thin
    air, air: how far one sees through it (km), damp, damp_h: density and height of the damp air over the sea, mass,
    fine, crisp: contrast of the large shapes, of the small ones, and of the small ones along the lit outline, key:
    brightness round which that contrast turns, band: width of the outline (degrees), soft: how much the shade shows its
    small shapes, hold: how far HOLD counts, shaft: strength of the showers, mist, mist_h: the pale layer on the sea"""

    sun: float = 4.2
    edge: float = 0.14
    low: Point = (1.16, 0.84, 0.50)
    top: Point = (1.18, 0.93, 0.55)
    sky: Point = (0.80, 1.05, 1.42)
    sky_k: float = 1.50
    sea: Point = (0.250, 0.240, 0.265)
    blue: Point = (0.100, 0.340, 0.800)
    air: float = 108.0
    damp: float = 0.044
    damp_h: float = 0.90
    mass: float = 1.70
    fine: float = 0.74
    key: float = 0.10
    crisp: float = 1.4
    band: float = 0.8
    soft: float = 0.4
    hold: float = 1.0
    shaft: float = 1.15
    mist: float = 0.78
    mist_h: float = 1.40

TONE: Final[Tone] = Tone()
# azimuth, share of the sun: the clouds straight opposite the sun would burn out white; held back they keep their
# forms, and she stays the brightest thing in front of them
HOLD: Final[tuple[tuple[float, float], ...]] = (
    (-180, 1.0),
    (-2, 1.0),
    (8, 0.82),
    (36, 0.82),
    (55, 0.80),
    (66, 0.62),
    (82, 0.60),
    (98, 0.47),
    (112, 0.62),
    (130, 1.0),
    (180, 1.0),
)

def planes(x: F32, cov: F32, t: Floats, ppd: float, q: Tone) -> Floats:
    """light in broad planes first: the large shapes get more contrast, the relief of the single heads less, except
    along the lit outline (what a painter does with a cloud)"""
    import cv2

    h, w = x.shape
    s = max(1, round(ppd / 5.6))
    hs, ws = max(1, h // s), max(1, w // s)

    def small(a: Floats) -> F32:
        return cv2.resize(a.astype("f4"), (ws, hs), interpolation=cv2.INTER_AREA)

    m = small(cov)
    v = np.log2(small(x) / np.maximum(m, 1e-3) + 0.004)
    z = small(t * cov) / np.maximum(m, 1e-3)
    pd = w / s / (w / ppd)
    r = round(2.2 * pd)
    ns = np.zeros_like(v)
    s_all = np.zeros_like(v)

    def framed(a: Floats) -> Floats:
        return cv2.copyMakeBorder(a, r, r, r, r, cv2.BORDER_REPLICATE)

    pv, pm, pz = framed(v), framed(m), framed(z)
    for j in range(-r, r + 1):
        for i in range(-r, r + 1):
            g = math.exp(-(i * i + j * j) / (2 * (r * 0.5) ** 2))
            if g < 0.02:
                continue
            sl = (slice(r + j, r + j + hs), slice(r + i, r + i + ws))
            k = g * pm[sl] * np.exp(-(((pz[sl] - z) / 2.6) ** 2))
            ns += k * pv[sl]
            s_all += k
    b = cv2.resize(ns / np.maximum(s_all, 1e-6), (w, h), interpolation=cv2.INTER_CUBIC)
    near = cv2.resize(cv2.GaussianBlur(m, (0, 0), pd * q.band), (w, h), interpolation=cv2.INTER_LINEAR)
    ls = np.log2(x / np.maximum(cov, 1e-3) + 0.004)
    e = 1 - ss(0.72, 0.99, near)
    lit = ss(math.log2(q.key) - 1.2, math.log2(q.key) + 0.8, b)
    kd = q.fine * (0.65 + 0.35 * lit) + (q.crisp - q.fine) * e * lit
    return cov * np.maximum(np.exp2((b - math.log2(q.key)) * q.mass + math.log2(q.key) + (ls - b) * kd) - 0.004, 0)

# azimuth, half width, strength of the showers under the heavy clouds
SHAFTS: Final[tuple[Point, ...]] = (
    (-28, 4.5, 0.60),
    (-11, 2.6, 0.40),
    (20, 6.0, 0.70),
    (33, 3.5, 0.55),
    (66, 5.0, 0.45),
    (99, 7.0, 0.5),
    (146, 8.0, 0.6),
    (168, 4.0, 0.4),
    (-150, 6.0, 0.45),
    (-118, 4.0, 0.3),
    (-88, 6.0, 0.5),
    (-58, 5.0, 0.45),
)

def rain(az: Floats, el: Floats) -> Floats:
    """curtains of rain from the dark bases down to the sea, dragged sideways by the wind; they break the straight
    line of the bases"""
    v = az - 1.1 * (el - 3.0)
    r = np.random.default_rng(12).random(4096).astype("f4")

    def n1(x: Floats) -> Floats:
        i, t = np.floor(x).astype(int), x - np.floor(x)
        return r[i % 4096] * (1 - t * t * (3 - 2 * t)) + r[(i + 1) % 4096] * t * t * (3 - 2 * t)

    k = np.zeros_like(el)
    for a, w, s in SHAFTS:
        u = ((v - a + 180) % 360 - 180) / w
        k = np.maximum(k, s * np.exp(-1.3 * u * u))
    # gone before the horizon: there the sea of the shots begins, and its haze knows nothing of rain
    return (
        k
        * (0.45 + 0.35 * n1(v * 1.3) + 0.22 * n1(v * 4.1 + 7.0) + 0.16 * n1(v * 11.0 + 3.0))
        * ss(6.2, 3.0, el)
        * ss(0.5, 3.0, el)
    )

def paint(d: F32, arr: F32, bs: F32, ice: F32, ppd: float, q: Tone = TONE) -> Floats:
    """d: directions (...,3), arr,bs: channels of the light, ice: cover of the high cirrus -> linear colour. ppd: pixels
    per degree"""
    cov = arr[..., 3]
    t = bs[..., 3] / np.maximum(cov, 1e-4)
    z = EYE[2] + t * d[..., 2]
    sunc = mix(q.low, q.top, ss(0.8, 6.5, z))
    g = planes(np.maximum(arr[..., 1], 0), cov, t, ppd, q) if q.mass != 1 or q.fine != 1 else arr[..., 1]
    at, share = zip(*HOLD, strict=True)
    k = 1 - q.hold * (1 - np.interp(np.degrees(np.arctan2(d[..., 0], d[..., 1])), at, share).astype("f4"))
    sk = bs[..., :3]
    if q.soft < 1 and q.mass != 1:
        y = np.maximum(bs[..., 1], 0)
        # the shade is one broad quiet plane, not a heap of equal balls
        sk = (
            sk
            * np.where(
                cov > 1e-3,
                planes(y, cov, t, ppd, replace(q, mass=1.0, fine=q.soft, key=0.004)) / np.maximum(y, 1e-5),
                1.0,
            )[..., None]
        )
    c = (
        sunc * ((g * q.sun + arr[..., 0] * q.edge) * k)[..., None]
        + sk * (np.array(q.sky, "f4") * q.sky_k)
        + arr[..., 2:3] * np.array(q.sea, "f4")
    )
    # air between us and the cloud: thin blue air everywhere, damp air low over the sea. Dark things turn blue first,
    # far things take the colour of the horizon (as empire_base.air does for the city)
    h = q.damp_h
    dz = np.maximum(z - EYE[2], 1e-3)
    damp = q.damp * t * h / dz * (math.exp(-EYE[2] / h) - np.exp(-(EYE[2] + dz) / h))
    f = 1 - np.exp(-t / q.air - damp)
    hd = np.stack([d[..., 0], d[..., 1], np.maximum(d[..., 2], 0.02) * 0.6], -1)
    hd /= np.linalg.norm(hd, axis=-1, keepdims=True)
    air = mix(np.broadcast_to(np.array(q.blue, "f4"), d.shape), skyc(hd.astype("f4")), ss(0.22, 0.80, f))
    c = c * (1 - f)[..., None] + air * (f * cov)[..., None]
    bg = mix(
        a=skyc(d),
        b=np.array([0.98, 0.95, 0.92], "f4") * (0.93 + 0.25 * np.maximum(d @ SUN_.astype("f4"), 0) ** 3)[..., None],
        t=ice,
    )
    c = c + bg * (1 - cov)[..., None]
    pk = c.max(-1, keepdims=True)
    # rims against the sun may glow, not burn
    c = c * np.where(pk > 1.25, (1.25 + 0.75 * (1 - np.exp(-(pk - 1.25) / 0.75))) / np.maximum(pk, 1e-6), 1.0)
    # mist on the sea: a pale layer, thicker in places, that takes the foot of the clouds and the line of the horizon
    # into itself
    el = np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
    az = np.arctan2(d[..., 0], d[..., 1])
    w = (
        0.5
        + 0.24 * np.sin(az * 5.0 + 1.3 + 0.8 * np.sin(az * 2.0))
        + 0.17 * np.sin(az * 13.0 + 2.0 * np.sin(az * 3.0) + el * 1.3)
        + 0.11 * np.sin(az * 31.0 + el * 2.9)
        + 0.06 * np.sin(az * 71.0 + el * 4.0)
    )
    lo = np.stack([d[..., 0], d[..., 1], np.full(d.shape[:2], 0.012, "f4")], -1)
    lo /= np.linalg.norm(lo, axis=-1, keepdims=True)
    m = q.mist * np.exp(-np.maximum(el, 0) / (q.mist_h * (0.55 + 0.9 * w))) * (0.70 + 0.45 * w)
    far = skyc(lo.astype("f4"))
    c = mix(c, far * np.array([1.02, 1.0, 1.0], "f4"), np.clip(m, 0, 0.9))
    return mix(c, far * np.array([0.40, 0.50, 0.67], "f4"), q.shaft * rain(np.degrees(az), el)) if q.shaft else c

def tonemap(x: Floats, a: float = 0.72) -> Floats:
    m = x.max(-1, keepdims=True)

    def sh(v: Floats) -> Floats:
        return np.where(v < a, v, a + (1 - a) * (1 - np.exp(-(v - a) / (1 - a))))

    r = x * sh(m) / np.maximum(m, 1e-6)
    x = 0.45 * r + 0.55 * sh(x)
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - 0.055)

def dirs(w: int, h: int, el0: float, el1: float, rows: slice | None = None) -> F32:
    az = ((np.arange(w) + 0.5) / w - 0.5) * 2 * math.pi
    el = np.radians(el1 - (np.arange(h) + 0.5) / h * (el1 - el0))
    el = el if rows is None else el[rows]
    return np.stack(
        [
            np.sin(az)[None] * np.cos(el)[:, None],
            np.cos(az)[None] * np.cos(el)[:, None],
            np.broadcast_to(np.sin(el)[:, None], (len(el), w)),
        ],
        -1,
    ).astype("f4")

def write(path: str, im: Floats) -> None:
    import OpenEXR

    tmp = path + f".{os.getpid()}.tmp"
    OpenEXR.File(
        {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage},
        {"RGB": np.ascontiguousarray(im.astype("f2"))},
    ).write(tmp)
    os.replace(tmp, path)

def panorama(arr: F32, bs: F32, el0: float, el1: float) -> Floats:
    """the traced belt and the clear sky above and below it, joined to the full picture"""
    from blender.shots import empire_cloudlight

    h, w = arr.shape[:2]
    hs = round(h * (90 - EL0) / (el1 - el0))
    y0 = round((90 - el1) / (90 - EL0) * hs)
    out = np.zeros((hs, w, 3), "f2")
    d = dirs(w, h, el0, el1)
    out[y0 : y0 + h] = paint(d, arr, bs, empire_cloudlight.cirrus(d), w / 360.0)[: hs - y0]
    clear = replace(TONE, mass=1.0, fine=1.0)
    rows = [(k, min(k + 256, y0)) for k in range(0, y0, 256)]
    if y0 + h < hs:
        rows.append((y0 + h, hs))
    for a, b in rows:
        d = dirs(w, hs, EL0, 90.0, slice(a, b))
        z = np.zeros((*d.shape[:2], 4), "f4")
        out[a:b] = paint(d, z, z, empire_cloudlight.cirrus(d), w / 360.0, clear)
    return out

def main(args: Sequence[str]) -> None:
    from blender.lib import gpuslot

    gpuslot.take(need=2000 if "--paint" in args else 4000)
    from PIL import Image
    import warp as wp

    wp.init()
    t0 = time.time()
    w = opt(args, "--w", 12288)
    el0, el1 = -1.0, 30.0
    lf = f"{CACHE}/sky_light_{LIGHT}_{w}.npz"
    if "--paint" not in args or not os.path.exists(lf):
        clouds = world(opt(args, "--only", "").split(",") if "--only" in args else ())
        a, b = light(clouds, w, el0, el1, spp=opt(args, "--spp", 96))
        np.savez(lf, a=a.astype("f2"), b=b.astype("f2"))
        say("light", round(time.time() - t0), "s")
    z = np.load(lf)
    im = panorama(z["a"].astype("f4"), z["b"].astype("f4"), el0, el1)
    p = opt(args, "--out", FILE)
    write(p, im)
    s = 4 if w > 8000 else 2
    q = im[::s, ::s].astype("f4")
    Image.fromarray((tonemap(q) * 255).astype("u1")).save(p[:-4] + "_prev.jpg", quality=92)
    say("wrote", p, im.shape, float(im.min()), float(im.max()), round(time.time() - t0), "s")

if __name__ == "__main__":
    main(sys.argv[1:])
