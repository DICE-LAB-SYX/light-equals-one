from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
import functools
import json
import os
from typing import Final, final

from blender.shots import pull
from common.paths import ROOT
from comp.options import Drawing, Finish, Pair, Quad, Rgb

E: Final[float] = 2.718281828

@dataclass(slots=True, kw_only=True)
class Film(Finish):
    """what every shot starts from"""

    paint: float = 0.0
    roll: float = 0.62
    sat_hi: float = 0.90
    sat_sh: float = 0.95
    dens: float = 0.10
    acu: float = 0.33
    clar: float = 0.10
    trace: float = 0.32
    wrap: float = 0.55
    amb: float = 0.12
    contact: float = 0.42
    env_o: float = 0.22
    her_o: float = 0.02
    hold: float = 0.60
    grain: float = 0.031
    ca: float = 0.9
    bloom_sp: float = 0.55

def _mix(a: float, b: float, w: float) -> float:
    return a + (b - a) * w

def _blend(a: Finish, b: Finish, w: float) -> Finish:
    """the look between a (w 0) and b (w 1), number by number; a way of drawing is that of a"""
    out = replace(a)
    for q in fields(a):
        x: float | tuple[float, ...] | str | Drawing | None = getattr(a, q.name)
        y: float | tuple[float, ...] | str | Drawing | None = getattr(b, q.name)
        if isinstance(x, tuple) and isinstance(y, tuple):
            setattr(out, q.name, tuple(_mix(s, t, w) for s, t in zip(x, y, strict=True)))
        elif isinstance(x, int | float) and isinstance(y, int | float):
            setattr(out, q.name, _mix(x, y, w))
    return out

def _ss(a: float, b: float, x: float) -> float:
    """smooth step, also downwards (a>b)"""
    u = max(0.0, min(1.0, (x - a) / (b - a)))
    return u * u * (3 - 2 * u)

@functools.cache
def _camera(sid: str) -> dict[int, list[float]]:
    """the camera table of a shot (blender/lib/camtab.py), empty if there is none"""
    p = ROOT + f"/shots/{sid}/cam.json"
    if not os.path.exists(p):
        return {}
    with open(p) as file:
        return {int(k): v for k, v in json.load(file).items()}

@final
@dataclass(frozen=True, slots=True)
class Light:
    """a light that stands at a point of the world, as the camera of a shot sees it"""

    sid: str
    at: Rgb
    still: Quad  # the answer if the shot has no camera table

    def seen(self, f: int) -> Quad:
        """(right, up, back, half width of the picture at distance 1) in film frame f"""
        if not (t := _camera(self.sid)):
            return self.still
        q = t[min(t, key=lambda k: abs(k - f))]
        d = [a - q[4 * i + 3] for i, a in enumerate(self.at)]
        right, up, back = (sum(d[i] * q[4 * i + j] for i in range(3)) for j in range(3))
        return right, up, back, q[17] / 2 / q[16]

    def lean(self, f: int, a: float, far: float = 0.72, r: float = 1.15) -> Quad:
        """light that leans into the picture from the side where the sun stands, also when it is outside or behind the
        camera; a<0: the shade on the other side"""
        x, y, z, _ = self.seen(f)
        n = (x * x + y * y + z * z) ** 0.5
        x, y = x / n, y / n
        k = 1 if a > 0 else -1
        return abs(a) * min(1.0, 1.25 * (x * x + y * y) ** 0.5), 0.5 + k * far * x, 0.5 + k * far * y * 1.2, r

    def edge(self, f: int, a: float, w: float = 2.6) -> Quad:
        """edge light on her contour, on the side of the sun: full when it stands behind her, none when it stands
        behind the camera"""
        x, y, z, _ = self.seen(f)
        n = (x * x + y * y + z * z) ** 0.5
        ls = max((x * x + y * y) ** 0.5, 1e-6)
        return x / ls, y / ls, a * min(1.0, 1.3 * ls / n) * _ss(0.75, -0.25, z / n), w

def _at(x: float, y: float, t: float = 0.36, a: float = 2.39) -> Quad:
    """what Light.seen says of a light that stands at x, y (from below) of the picture"""
    return 2 * t * (x - 0.5), 2 * t / a * (y - 0.5), -1.0, t

# ---------------------------------------------------------------- 1  the black sea
@dataclass(slots=True, kw_only=True)
class Sea(Film):
    sat: float = 0.96
    con: float = 1.06
    roll: float = 0.35
    sh_ab: Pair = (-0.0050, -0.0105)
    hi_ab: Pair = (0.000, 0.003)
    bloom: float = 0.125
    bloom_thr: float = 0.95
    bloom_c: Rgb = (1, 0.90, 0.76)
    bloom_sp: float = 0.62
    hal: float = 0.075
    streak: float = 0.045
    streak_thr: float = 1.35
    streak_l: float = 0.955
    streak_c: Rgb = (1, 0.84, 0.66)
    burn: float = 0.10
    veil: float = 0.010
    vig: float = 0.20
    paint: float = 0.22
    paint_r: float = 3.5
    clar: float = 0.16
    grain: float = 0.032
    env_o: float = 0.1

# the side away from the light: a third of the light, a little colder (measured on a finished anime cut)
SHADE: Final[Rgb] = (0.40, 0.42, 0.52)
S01: Final[Finish] = Sea(con=1.12, sat=0.88, vig=0.16, bloom=0.085, veil=0.004, streak=0.03)
S02: Final[Finish] = Sea(
    sat=1.0,
    bloom=0.17,
    hal=0.10,
    vig=0.30,
    con=1.05,
    streak=0.0,
    clar=0.0,
    burn=0.0,
    wrap=0.0,
    contact=0.0,
    trace=0.2,
    amb=0.0,
    sh_ab=(0.004, -0.008),
)
S03: Final[Finish] = Sea(para=(0.45, -0.05, 0.25, 1.0), para_c=SHADE)
S05: Final[Finish] = Sea(
    con=1.03,
    bloom=0.12,
    streak=0.02,
    wrap=0.8,
    burn=0.04,
    df=0.10,
    rim=(1, 0.1, 0.8, 2.4),
    rim_c=(1, 0.92, 0.80),
    para=(0.55, -0.02, 0.25, 0.95),
    para_c=SHADE,
)

def _s06(f: int) -> Finish:
    return Sea(
        sh_ab=(0.001, -0.005),
        hi_ab=(0.001, 0.010),
        con=1.05,
        sat=1.08,
        bloom=0.22,
        bloom_sp=0.95,
        bloom_c=(1, 0.68, 0.32),
        hal=0.13,
        veil=0.02,
        env_o=0.0,
        ry=0.625,
        radial=0.13 * E ** (-(f - 384) / 1.6) if 384 <= f < 392 else 0.0,
        expo=1 + 1.5 * E ** (-(f - 384) / 1.1) if f >= 384 else 1.0,
        ca=0.9 + 2.2 * E ** (-abs(f - 384) / 2.2) + 2.4 * E ** (-abs(f - 406.5) / 2.0),
        fade=1.0 if f >= 468 else 0.0,
    )

# ---------------------------------------------------------------- 2  the amber cathedral
@dataclass(slots=True, kw_only=True)
class Amber(Film):
    wb: Rgb = (1.02, 1.0, 0.97)
    con: float = 1.05
    sat: float = 1.07
    sat_hi: float = 1.02
    dens: float = 0.07
    desat_hi: float = 0.46
    sh_ab: Pair = (0.0056, -0.0098)
    hi_ab: Pair = (-0.001, 0.012)
    bloom: float = 0.17
    bloom_thr: float = 0.88
    bloom_c: Rgb = (1, 0.80, 0.50)
    bloom_sp: float = 0.78
    hal: float = 0.10
    env_o: float = 0.18
    burn: float = 0.10
    veil: float = 0.018
    vig: float = 0.18
    paint: float = 0.40
    paint_n: float = 0.10
    paint_z: Pair = (18.0, 90.0)
    air: float = 0.08
    air_z: Pair = (16.0, 90.0)
    air_sky: float = 0.0
    clar: float = 0.16
    streak: float = 0.03
    streak_c: Rgb = (1, 0.74, 0.42)
    dust: float = 0.35

@dataclass(slots=True, kw_only=True)
class Nave(Amber):
    """the long take, without what changes on its way"""

    bloom: float = 0.10
    hal: float = 0.06
    shoulder: float = 0.72
    burn: float = 0.05
    rim_c: Rgb = (1, 0.70, 0.40)
    flare_c: Rgb = (1, 0.64, 0.30)
    para_c: Rgb = (0.40, 0.34, 0.46)

def _hit07(f: int, hits: tuple[int, ...], tau: float) -> float:
    """the long take: tremor of the lens on the great hits, less glow when the rose must read"""
    return max((E ** (-(f - h) / tau) for h in hits if 0 <= f - h < 14), default=0.0)

SUN_S07: Final[Light] = Light("S07", (0, 900, 150), _at(0.5, 0.5))

def _s07(f: int) -> Finish:
    w = _ss(505, 560, f) * (1 - _ss(690, 725, f))
    u = max(0, min(1, (f - 705) / 22))
    return Nave(
        df=0.05 + 0.17 * w,
        rim=SUN_S07.edge(f, 1.5 * _ss(500, 540, f) * (1 - _ss(690, 725, f))),
        flare=SUN_S07.lean(f, 0.050 * w + 1e-6, 0.86, 1.05),
        para=SUN_S07.lean(f, -0.55 * w - 1e-6),
        bloom=0.15 - 0.05 * u,
        hal=0.085 - 0.02 * u,
        ca=0.9 + 1.9 * _hit07(f, (474, 519, 564, 609, 654, 699, 733), 2.2),
        radial=0.05 * _hit07(f, (474,), 1.4) + 0.025 * _hit07(f, (564, 654, 699), 1.3),
    )

def _s08(f: int) -> Finish:
    return Amber(ca=0.9 + 1.6 * _hit07(f, (744, 752, 761, 766, 783), 1.6))

@dataclass(slots=True, kw_only=True)
class Night(Amber):
    wb: Rgb = (1.01, 1.0, 0.99)
    sat: float = 0.98
    sat_hi: float = 0.95
    sh_ab: Pair = (0.0066, -0.0105)
    hi_ab: Pair = (0.004, 0.003)
    con: float = 1.08
    burn: float = 0.10
    air: float = 0.08
    env_o: float = 0.05

# ---------------------------------------------------------------- 4  ash and paper
@dataclass(slots=True, kw_only=True)
class Paper(Film):
    """drawing-and-paper shots: lines stay untouched, ivory stays ivory"""

    paint: float = 0
    shoulder: float = 0.985
    roll: float = 0.0
    bloom: float = 0.05
    bloom_thr: float = 1.15
    hal: float = 0.05
    ca: float = 0.6
    vig: float = 0.07
    grain: float = 0.026
    desat_hi: float = 0.2
    wrap: float = 0.18
    amb: float = 0.05
    contact: float = 0.30
    trace: float = 0.22
    clar: float = 0.0
    acu: float = 0.25
    env_o: float = 0.0
    dens: float = 0.06
    sat_hi: float = 1.0
    flare: Quad = (0.030, 0.12, 0.95, 1.3)
    flare_c: Rgb = (1, 0.93, 0.80)
    para: Quad = (0.46, 1.02, -0.05, 1.15)
    para_c: Rgb = (0.80, 0.79, 0.82)

# (first frame, frame after the last, style): 789 wire, 797 clay, 828 cel come from the render itself
S09_STYLE: Final[tuple[tuple[int, int, str], ...]] = (
    (806, 811, "ink"),
    (811, 817, "print"),
    (817, 823, "pixel"),
    (823, 828, "water"),
)

def _s09(f: int) -> Finish:
    return Paper(
        tex=0.009,
        style=next((n for a, b, n in S09_STYLE if a <= f < b), None),
        style_opt=Drawing(k0=400.0, k1=1.0 if 823 <= f < 828 else 0.0),
    )

@dataclass(slots=True, kw_only=True)
class EndPage(Film):
    """S31/S32: the sheet under the lamp"""

    paint: float = 0
    bloom: float = 0.11
    bloom_thr: float = 1.0
    hal: float = 0.07
    ca: float = 0.5
    vig: float = 0.10
    grain: float = 0.028
    shoulder: float = 0.86
    desat_hi: float = 0.35
    con: float = 1.03
    roll: float = 0.3
    env_o: float = 0.0
    sat_hi: float = 1.0

def _s31(f: int) -> Finish:
    u = max(0, min(1, (f - 3039) / 20))
    return EndPage(scope=1.7778 + (2.39 - 1.7778) * u * u * (3 - 2 * u))

@dataclass(slots=True, kw_only=True)
class Ash(Film):
    sat: float = 0.92
    con: float = 1.06
    sh_ab: Pair = (-0.0045, -0.0085)
    hi_ab: Pair = (0.002, 0.008)
    bloom: float = 0.08
    bloom_c: Rgb = (1, 0.86, 0.66)
    hal: float = 0.055
    vig: float = 0.22
    paint: float = 0.45
    paint_n: float = 0.10
    paint_z: Pair = (20.0, 110.0)
    burn: float = 0.14
    air: float = 0.10
    air_z: Pair = (24.0, 120.0)
    air_c: Rgb = (0.96, 1.0, 1.05)
    clar: float = 0.18
    acu: float = 0.26
    env_o: float = 0.05
    amb: float = 0.30
    wrap: float = 0.6

@dataclass(slots=True, kw_only=True)
class Rose(Ash):
    """the window of S15 is a lamp: a wide warm glow, nothing burnt out (that is for S22)"""

    bloom: float = 0.36
    bloom_thr: float = 0.82
    bloom_sp: float = 1.0
    bloom_c: Rgb = (1, 0.70, 0.40)
    hal: float = 0.06

# drained adagio: grey ivory, the glass is the only warmth
S15: Final[Rose] = Rose(vig=0.30, flare=(0.022, 0.5, 0.66, 0.62), flare_c=(1, 0.66, 0.36))

def _s16(f: int) -> Finish:
    """leaves the look of S15 behind the wave"""
    ash = Ash(
        vig=0.24,
        df=0.12,
        burn=0.08,
        flare=(0.045, 0.36, 0.60, 0.75),
        flare_c=(1, 0.70, 0.42),
        para=(0.55, 1.08, 0.10, 1.05),
        para_c=SHADE,
        rim=(-1, 0.15, 0.8, 2.4),
        rim_c=(1, 0.80, 0.56),
    )
    wave = 0.0 if f < 1332 else 1.0 if f > 1358 else ((f - 1332) / 26) ** 2 * (3 - 2 * (f - 1332) / 26)
    p = _blend(ash, Paper(), wave)
    p.paint = 0.45 * max(0.0, 1 - max(0, f - 1330) / 5)  # no brush once there are ink lines
    if f >= 1323:
        # the wide view of 1323 shows the window of S15 again: same glow, until the paper has reached it
        w = _ss(1331, 1341, f)
        glow = _blend(S15, p, w)
        p.bloom, p.bloom_thr, p.bloom_sp, p.bloom_c, p.hal = (
            glow.bloom,
            glow.bloom_thr,
            glow.bloom_sp,
            glow.bloom_c,
            glow.hal,
        )
    return p

# S20: paper first, then the night hall
S20_PAPER: Final[Finish] = Film(
    paint=0.0,
    expo=1.07,
    dens=0.03,
    shoulder=0.90,
    bloom=0.07,
    hal=0.05,
    vig=0.07,
    desat_hi=0.25,
    con=1.02,
    grain=0.026,
    roll=0.0,
    env_o=0.0,
    burn=0.0,
    sat_hi=1.0,
    clar=0.06,
)
S20_HALL: Final[Finish] = Film(
    paint=0.4,
    expo=1.06,
    dens=0.02,
    shoulder=0.72,
    bloom=0.13,
    hal=0.09,
    vig=0.20,
    desat_hi=0.5,
    con=1.06,
    grain=0.034,
    roll=0.62,
    env_o=0.03,
    sh_ab=(0.0066, -0.0105),
    hi_ab=(0.004, 0.003),
    burn=0.10,
    sat_hi=0.85,
    clar=0.14,
)

def _s20(f: int) -> Finish:
    return replace(S20_PAPER if f < 1787 else S20_HALL)

def _s21(f: int) -> Finish:
    lit = f >= 1863
    return Night(
        bloom=0.14,
        hal=0.10,
        vig=0.22,
        df=0.16 if lit else 0.04,
        flare=(0.030 if lit else 0.0, 0.25, 0.35, 0.8),
        flare_c=(1, 0.60, 0.30),
        para=(0.50 if lit else 0.0, 1.05, 0.15, 1.0),
        para_c=SHADE,
    )

S22: Final[Finish] = Night(
    con=1.13,
    expo=1.04,
    bloom=0.17,
    hal=0.10,
    vig=0.16,
    desat_hi=0.56,
    sat=1.0,
    wb=(1.02, 1.0, 0.97),
    hi_ab=(0.004, 0.004),
    veil=0.010,
    streak=0.05,
)
S23: Final[Finish] = Night(
    bloom=0.13,
    hal=0.09,
    vig=0.12,
    df=0.22,
    flare=(0.035, 0.05, 1.0, 1.1),
    flare_c=(1, 0.70, 0.36),
    para=(0.50, 1.05, -0.05, 1.05),
    para_c=SHADE,
)

@dataclass(slots=True, kw_only=True)
class Lances(Ash):
    con: float = 1.08
    burn: float = 0.07
    para: Quad = (0.45, 0.5, 1.05, 0.9)
    para_c: Rgb = (0.50, 0.54, 0.66)
    bloom: float = 0.11
    bloom_thr: float = 0.88
    hal: float = 0.10
    shoulder: float = 0.74
    vig: float = 0.22
    grain: float = 0.032
    air: float = 0.20
    air_z: Pair = (14.0, 45.0)

def _s19(f: int) -> Finish:
    """from above (1667 on) the lamps gild the air round the stroke"""
    if f < 1667:
        return Lances()
    return Lances(
        sat=1.18,
        bloom=0.16,
        bloom_c=(1, 0.58, 0.23),
        bloom_sp=0.75,
        hal=0.14,
        hi_ab=(-0.005, 0.026),
        desat_hi=0.45,
        env_o=0.0,
    )

# ---------------------------------------------------------------- 5  golden day and the end
@dataclass(slots=True, kw_only=True)
class Day(Film):
    con: float = 1.06
    sat: float = 1.07
    expo: float = 1.05
    wb: Rgb = (1.03, 1.0, 0.955)
    paint: float = 0.65
    paint_r: float = 6.2
    paint_n: float = 0.0
    paint_z: Pair = (240.0, 1000.0)
    bloom: float = 0.10
    bloom_thr: float = 0.95
    bloom_c: Rgb = (1, 0.90, 0.74)
    hal: float = 0.05
    shoulder: float = 0.75
    desat_hi: float = 0.45
    hi_ab: Pair = (0.002, 0.011)
    sh_ab: Pair = (0.003, -0.016)
    vig: float = 0.12
    grain: float = 0.026
    ca: float = 1.0
    env_o: float = 0.14
    air: float = 0.18
    air_z: Pair = (380.0, 950.0)
    air_c: Rgb = (1.0, 1.0, 1.03)
    clar: float = 0.24
    burn: float = 0.06
    acu: float = 0.34
    df: float = 0.08

@dataclass(slots=True, kw_only=True)
class Empire(Day):
    """the day over the empire: its sun leans in from one side, the other side is in cool shade"""

    flare_c: Rgb = (1, 0.80, 0.52)
    para_c: Rgb = (0.52, 0.58, 0.80)
    rim_c: Rgb = (1, 0.72, 0.38)

@dataclass(slots=True, kw_only=True)
class Terrace(Empire):
    """close to her the stroke of light behind her is a lamp: it glows, white in the middle, and it creeps round her
    hair"""

    con: float = 1.04
    dens: float = 0.06
    air: float = 0.14
    air_z: Pair = (350.0, 1500.0)
    bloom: float = 0.14
    bloom_thr: float = 0.86
    bloom_c: Rgb = (1, 0.88, 0.68)
    wrap: float = 0.9
    df: float = 0.12
    env_o: float = 0.18
    grain: float = 0.025
    vig: float = 0.14
    hi_ab: Pair = (0.001, 0.003)
    sat_hi: float = 0.78
    desat_hi: float = 0.62

# the sun of the empire (blender/shots/empire_base.py)
SUNDAY: Final[Rgb] = (1e6 * -0.7936, 1e6 * -0.4220, 1e6 * 0.4384)

def _day(sid: str) -> Light:
    return Light(sid, SUNDAY, _at(-0.6, 0.8, 0.36, 1.78))

def _door(sid: str, f: int) -> Quad:
    """the door of light behind her on the terrace (blender/shots/empire_door.py) draws a line of gold along her
    contour. It is 122 m high and most of its light comes down on her: aim 18 m above her head, a little to the side
    where it stands in the picture"""
    still = _at(0.5, 0.5, 0.36, 1.78)
    x, y, a, w = Light(sid, (0.0, 2215.2, 420.0), still).edge(f, 1.0, 3.6)
    p, q, z, _ = Light(sid, (0.0, 2215.2, 401.6), still).seen(f)
    # none when the door is behind the camera
    return x, y, min(1.8, 3.0 * a) * _ss(0.5, -0.3, z / (p * p + q * q + z * z) ** 0.5), w

def _s24(f: int) -> Finish:
    flare = _day("S24").lean(f, 0.045, 0.75, 1.25)
    para = _day("S24").lean(f, -0.32, 0.75, 1.1)
    p = _blend(Empire(flare=flare, para=para), Terrace(flare=flare, para=para), _ss(2128, 2158, f))
    # softer in the fast flight: the picture swings from dark to bright by itself
    x, y, a, w = _door("S24", f)
    p.rim = (x, y, a * _ss(2160, 2170, f), w)
    p.con = 1.06 - 0.035 * _ss(2084, 2100, f)
    p.dens = 0.10 - 0.065 * _ss(2084, 2100, f)
    return p

def _s25(f: int) -> Finish:
    calm = 2240 <= f < 2274 or 2285 <= f < 2296
    return Terrace(
        flare=_day("S25").lean(f, 0.055, 0.75, 1.25),
        para=_day("S25").lean(f, -0.36, 0.75, 1.1),
        rim=_door("S25", f),
        bloom=0.10 if calm else 0.14,
        df=0.05 if calm else 0.12,
    )

def _s26(f: int) -> Finish:
    return Terrace(
        flare=_day("S26").lean(f, 0.05, 0.75, 1.25),
        para=_day("S26").lean(f, -0.32, 0.75, 1.1),
        rim=_door("S26", f),
        shoulder=0.72,
        vig=0.10,
        ca=0.6,
        df=0.20,
        bloom=0.13,
        clar=0.12,
        acu=0.30,
    )

@dataclass(slots=True, kw_only=True)
class GoldEnd(Film):
    """S28/S29: last golden light"""

    wb: Rgb = (1.02, 1.0, 0.97)
    con: float = 1.05
    sat: float = 1.0
    sat_hi: float = 1.0
    her_o: float = 0.0
    dens: float = 0.05
    roll: float = 0.45
    bloom: float = 0.18
    bloom_thr: float = 0.80
    bloom_c: Rgb = (1, 0.86, 0.62)
    bloom_sp: float = 0.7
    hal: float = 0.09
    shoulder: float = 0.76
    desat_hi: float = 0.4
    hi_ab: Pair = (0.005, 0.005)
    sh_ab: Pair = (0.006, -0.008)
    vig: float = 0.15
    grain: float = 0.028
    df: float = 0.34
    wrap: float = 0.85
    env_o: float = 0.05
    burn: float = 0.06
    para: Quad = (0.42, 1.08, -0.08, 1.1)
    para_c: Rgb = (0.58, 0.50, 0.56)

# clear air before the smile: the haze of GoldEnd would hide it
S28: Final[Finish] = GoldEnd(wrap=0.12, df=0.04, bloom=0.05, con=1.16, roll=0.25, burn=0.11, acu=0.62, clar=0.20)
S29: Final[Finish] = GoldEnd(
    bloom=0.10,
    con=1.02,
    vig=0.12,
    paint=0.0,
    wrap=0.0,
    amb=0.0,
    contact=0.0,
    df=0.20,
    para=(0.0, 1.08, -0.08, 1.1),
)
S30_DAY: Final[Finish] = Day(
    con=1.04,
    clar=0.08,
    acu=0.28,
    burn=0.0,
    bloom=0.10,
    bloom_thr=0.92,
    hal=0.06,
    shoulder=0.76,
    vig=0.14,
    grain=0.028,
    paint=0.5,
)
S30_NIGHT: Final[Finish] = Film(
    wb=(1.0, 1.0, 1.0),
    con=1.05,
    sat=1.03,
    bloom=0.14,
    bloom_thr=0.95,
    hal=0.07,
    shoulder=0.78,
    desat_hi=0.45,
    sh_ab=(0.002, -0.012),
    vig=0.12,
    grain=0.03,
    paint=0.0,
    ca=0.8,
    env_o=0.0,
)

def _s30(f: int) -> Finish:
    """starts with the look of S29, golden daylight with the brush over the city, night, then the sheet under the lamp
    (the values of EndPage at the end)"""
    p = _blend(S29, S30_DAY, _ss(2774, 2806, f))
    p = _blend(p, S30_NIGHT, _ss(2932, 2956, f))
    p = _blend(p, EndPage(), _ss(2996, 3024, f))
    return Film(
        wb=p.wb,
        # among the clouds the lens is stopped down: their light side keeps its drawing, the sea is deeper
        expo=p.expo * (1 - 0.14 * (_ss(2886, 2895, f) - _ss(2934, 2946, f))),
        con=p.con,
        sat=p.sat,
        bloom=p.bloom,
        bloom_thr=p.bloom_thr,
        bloom_c=p.bloom_c,
        hal=p.hal,
        shoulder=p.shoulder,
        roll=p.roll,
        desat_hi=p.desat_hi,
        hi_ab=p.hi_ab,
        sh_ab=p.sh_ab,
        # the small clouds race past fastest at the rim: a darker rim there keeps the flicker down
        vig=p.vig + 0.33 * (_ss(2884, 2892, f) - _ss(2908, 2919, f)),
        grain=p.grain,
        paint=p.paint,
        paint_r=p.paint_r,
        ca=p.ca,
        env_o=p.env_o,
        clar=p.clar,
        acu=p.acu,
        df=p.df,
        burn=p.burn,
        sat_hi=p.sat_hi,
        radial=pull.RADIAL,
        zoom=pull.over(f),
    )

# ---------------------------------------------------------------- 3  four works
# accents = a small zoom punch on downbeats and hits, tiny on every kick
def _hit(f: int, hits: Sequence[tuple[float, float]], tau: float = 2.6) -> float:
    return sum(a * E ** (-(f - h) / tau) for h, a in hits if f >= h)

def _kicks(a: float, b: int, k: float) -> list[tuple[float, float]]:
    return [(a + 11.25 * i, k) for i in range(int((b - a) / 11.25) + 1)]

@dataclass(slots=True, kw_only=True)
class Flowers(Film):
    wb: Rgb = (1.02, 1.0, 0.98)
    flare_c: Rgb = (1, 0.46, 0.14)
    expo: float = 1.05
    sat: float = 1.10
    sat_hi: float = 1.0
    her_o: float = -0.04
    dens: float = 0.03
    hold: float = 0.15
    desat_hi: float = 0.40
    sh_ab: Pair = (0.009, -0.013)
    hi_ab: Pair = (0, 0.008)
    env_o: float = 0.0
    paint_r: float = 3
    bloom_thr: float = 0.95
    bloom_c: Rgb = (1, 0.80, 0.56)
    hal: float = 0.08
    shoulder: float = 0.74
    vig: float = 0.18
    burn: float = 0.14

def _s10(f: int) -> Finish:
    w = _ss(842, 855, f) * (1 - _ss(866, 884, f))  # while the camera is with her
    face = _ss(852, 857, f) * (1 - _ss(872, 878, f))  # seven tenths of a second: clear glass, no glow over the eyes
    return Flowers(
        df=0.04 + 0.12 * w,
        flare=(0.045 * w, 0.5, -0.15, 0.95),
        paint=0.35 * _ss(884, 908, f),
        zoom=1 + _hit(f, [(834, 0.035), (842, 0.012), (879, 0.020), *_kicks(890.25, 913, 0.007)]),
        ca=0.9 + _hit(f, [(834, 3.0), (879, 1.5)]),
        bloom=0.14 - 0.09 * face,
        veil=0.012 * (1 - face),
        con=1.05 + 0.08 * face,
        acu=0.33 + 0.30 * face,
        clar=0.14 + 0.06 * face,
        wrap=0.55 - 0.35 * face,
    )

@dataclass(slots=True, kw_only=True)
class Breaker(Film):
    con: float = 1.07
    sat: float = 1.02
    sh_ab: Pair = (-0.006, -0.010)
    hi_ab: Pair = (0.002, 0.007)
    paint: float = 0.30
    paint_r: float = 3
    bloom: float = 0.06
    bloom_thr: float = 1.05
    hal: float = 0.03
    vig: float = 0.14
    shoulder: float = 0.86
    roll: float = 0.4
    desat_hi: float = 0.3
    grain: float = 0.03
    burn: float = 0.10
    clar: float = 0.20
    air: float = 0.30
    air_z: Pair = (40.0, 260.0)

def _s11(f: int) -> Finish:
    return Breaker(
        zoom=1 + _hit(f, [(924, 0.040), (969, 0.030), (991, 0.026), *_kicks(935.25, 1010, 0.005)]),
        ca=0.8 + _hit(f, [(924, 3.0), (969, 2.0), (991, 2.0)]),
    )

def _s12(f: int) -> Finish:
    hits = [(1014, 0.034), (1036, 0.010), (1048, 0.010), (1053, 0.010), (1059, 0.030), (1081, 0.016)]
    return Paper(con=1.03, vig=0.09, zoom=1 + _hit(f, hits))

@dataclass(slots=True, kw_only=True)
class Galaxy(Film):
    con: float = 1.05
    sat: float = 1.05
    sh_ab: Pair = (-0.001, -0.0190)
    hi_ab: Pair = (0, 0.006)
    env_o: float = 0.05
    sat_hi: float = 1.0
    paint: float = 0
    bloom: float = 0.16
    bloom_thr: float = 0.90
    bloom_c: Rgb = (1, 0.80, 0.52)
    bloom_sp: float = 0.75
    hal: float = 0.09
    vig: float = 0.16
    grain: float = 0.03
    burn: float = 0.06

def _s13(f: int) -> Finish:
    hits = [(1104, 0.034), (1126, 0.016), *_kicks(1115.25, 1116, 0.006), *_kicks(1137.75, 1138, 0.006)]
    return Galaxy(zoom=1 + _hit(f, hits), ca=0.8 + _hit(f, [(1104, 3.0)]))

def _s14(f: int) -> Finish:
    return Film(
        con=1.05,
        sat=1.0,
        df=0.14,
        flare=(0.012 * _ss(1160, 1175, f), 0.36, 0.60, 0.55),
        flare_c=(1, 0.72, 0.50),
        sh_ab=(0.002, -0.014),
        paint=0,
        bloom=0.13,
        bloom_thr=1.0,
        hal=0.09,
        ca=0.8 + _hit(f, [(1171, 2.5)]),
        vig=0.18,
        grain=0.032,
        zoom=1 + _hit(f, [(1149, 0.030), (1171, 0.018)]),
    )

# ---------------------------------------------------------------- montage S27
# 28 pictures, each with the light of the world it comes from
@dataclass(slots=True, kw_only=True)
class Poster(Film):
    """a pool of light on coloured card (its own pigment and fibre), never a flat colour"""

    paint: float = 0.0
    shoulder: float = 0.74
    con: float = 1.05
    bloom: float = 0.12
    hal: float = 0.07
    vig: float = 0.24
    tex: float = 0.012
    flare_her: float = 0.04
    clar: float = 0.30
    burn: float = 0.0
    wrap: float = 0.7
    env_o: float = 0.12
    grain: float = 0.03

@dataclass(slots=True, kw_only=True)
class Drawn(Film):
    paint: float = 0.0
    bloom: float = 0.02
    hal: float = 0.0
    shoulder: float = 0.97
    con: float = 1.04
    roll: float = 0.0
    wrap: float = 0.0
    amb: float = 0.0
    contact: float = 0.0
    trace: float = 0.0
    acu: float = 0.0
    clar: float = 0.0
    sat_hi: float = 1.0
    dens: float = 0.0
    env_o: float = 0.0
    her_o: float = 0.0

def _pool(gain: float) -> Quad:
    return gain, 0.44, 0.56, 0.80

RED: Final[Finish] = Poster(pool=_pool(0.85), vig=0.20, sat=0.93, clar=0.45)
BLACK: Final[Finish] = Poster(
    flare=(0.018, 0.44, 0.56, 0.78), flare_c=(1, 0.46, 0.24), tex=0.0, sh_ab=(0.004, -0.012), env_o=0.0, df=0.16
)
# (first frame, look)
MONTAGE: Final[tuple[tuple[int, Finish], ...]] = (
    (2364, RED),
    (2375, Nave(air=0.0, burn=0.08, flare=(0, 0.5, 0.5, 1), para=(0, 0.5, 0.5, 1))),
    (2386, Night(vig=0.20, expo=1.10)),
    (2398, Night(sh_ab=(-0.007, -0.010), burn=0.06)),
    (2409, BLACK),
    (2420, Flowers(bloom=0.12)),
    (2431, Drawn(style="print")),
    (2443, Flowers()),
    (2454, Poster(pool=_pool(0.70), env_o=0.0, sh_ab=(0, -0.004))),
    (2465, Breaker(bloom=0.09)),
    (2476, Drawn(style="ink", style_opt=Drawing(k1=1.0))),
    (2488, Breaker(bloom=0.11, bloom_thr=0.95, df=0.12, wrap=0.8)),
    (2499, Paper(tex=0.009, wrap=0.5)),
    (2510, Paper()),
    (2521, Drawn(style="water")),
    (2533, Drawn(style="pixel", style_opt=Drawing(k0=360.0))),
    (2544, Poster(pool=_pool(0.34), env_o=0.10)),
    (2555, Galaxy()),
    (2566, Lances()),
    (2578, Night(vig=0.18)),
    (2589, BLACK),
    (2600, Day(air=0.2, flare=(0.05, 0.05, 0.9, 1.2), flare_c=(1, 0.82, 0.55))),
    (2611, Poster(pool=_pool(0.38))),
    (2623, Day(expo=1.0, flare=(0.035, 0.05, 0.9, 1.2), flare_c=(1, 0.82, 0.55), df=0.12)),
    (2634, RED),
    (2645, Night(env_o=0.0, burn=0.05, flare=(0.02, 0.5, 0.5, 0.9), flare_c=(1, 0.5, 0.26))),
    (2656, RED),
    (
        2668,
        Paper(
            expo=0.95,
            shoulder=0.93,
            wb=(1.0, 0.992, 0.975),
            wrap=0.0,
            amb=0.0,
            trace=0.0,
            contact=0.0,
            acu=0.0,
            hal=0.0,
            bloom=0.03,
            bloom_thr=0.80,
            df=0.03,
            flare=(0, 0.5, 1, 1),
            para=(0.22, 0.5, -0.1, 1.3),
            para_c=(0.80, 0.80, 0.84),
        ),
    ),
)

def _s27(f: int) -> Finish:
    return replace(next(look for a, look in reversed(MONTAGE) if f >= a))

LOOK: Final[dict[str, Finish | Callable[[int], Finish]]] = {
    "S01": S01,
    "S02": S02,
    "S03": S03,
    "S04": Sea(),
    "S05": S05,
    "S06": _s06,
    "S07": _s07,
    "S08": _s08,
    "S09": _s09,
    "S10": _s10,
    "S11": _s11,
    "S12": _s12,
    "S13": _s13,
    "S14": _s14,
    "S15": S15,
    "S16": _s16,
    "S17": Paper(tex=0.009),
    "S18": Paper(),
    "S19": _s19,
    "S20": _s20,
    "S21": _s21,
    "S22": S22,
    "S23": S23,
    "S24": _s24,
    "S25": _s25,
    "S26": _s26,
    "S27": _s27,
    "S28": S28,
    "S29": S29,
    "S30": _s30,
    "S31": _s31,
    "S32": EndPage(scope=2.39),
}

def params(shot: str, f: int) -> Finish:
    """the look of a shot in film frame f, a new one every time: the caller may change it"""
    look = LOOK.get(shot, Film())
    p = replace(look) if isinstance(look, Finish) else look(f)
    if 2004 <= f < 3039:
        p.scope = 1.0
    return p
