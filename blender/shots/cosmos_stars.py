from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
import math
import os
import sys
import time
from typing import TYPE_CHECKING, Final, NamedTuple, final

from blender.shots import page_draw, pull
from common.kinds import F32, F64, Bools, Floats
from common.say import say

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from OpenEXR import Channel

# frames with starlight
C0: Final[int] = 2934
C1: Final[int] = 3012

class Level(NamedTuple):
    """One picture out of Blender: colour, cover, depth and her matte."""

    rgb: F32
    a: F32
    z: F32 | None
    m: F32 | None

def read(p: str) -> Level:
    import OpenEXR

    ch: dict[str, Channel] = {}
    for q in OpenEXR.File(p, separate_channels=True).parts:
        ch.update(q.channels)

    def first(fits: Callable[[str], bool]) -> F32 | None:
        return next((np.asarray(ch[k].pixels, np.float32) for k in ch if fits(k)), None)

    def colour(k: str) -> F32:
        if (made := first(lambda n: n.endswith("Combined." + k))) is None:
            raise ValueError(f"{p} has no channel {k}")
        return made

    rgb = np.stack([colour("R"), colour("G"), colour("B")], -1)
    a = first(lambda n: n.endswith("Combined.A"))
    z = first(lambda n: n.endswith("Depth.Z"))
    return Level(
        rgb=rgb,
        a=np.ones(rgb.shape[:2], np.float32) if a is None else np.clip(a, 0, 1),
        z=first(lambda n: n.endswith("Depth.V")) if z is None else z,
        m=first(lambda n: ".char" in n),
    )

def ss(a: float, b: float, x: float | Floats) -> F64:
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def scale(f: float, w: int, o: float | None = None) -> float:
    # pixels for one radius of the drawing. o: overscan of the frame; it belongs to the frame, not to the moment
    return w / (pull.page_width(f) * (o or pull.over(f)) / page_draw.EMB[2])

@cache
def _cells(seed: int, nu: int, nv: int) -> F32:
    return np.pad(np.random.default_rng(seed).normal(0, 1, (nv, nu)).astype("f4"), ((2, 2), (2, 2)), "wrap")

def noise(u: F64, v: F64, seed: int, nu: int = 512, nv: int = 512) -> F32:
    """smooth noise on a torus, one cell per unit"""
    import cv2  # not in Blender's python

    return cv2.remap(
        _cells(seed, nu, nv), (u % nu + 2).astype("f4"), (v % nv + 2).astype("f4"), interpolation=cv2.INTER_CUBIC
    )

@cache
def strength() -> tuple[F64, F64]:
    """-> brightness and width of the 24 arms. They are not alike: twelve strong ones and twelve weak ones in turn,
    like the districts"""
    g = np.random.default_rng(12)
    a: F64 = np.where(np.arange(24) % 2, 1.0, 0.55) * (1 + 0.35 * g.uniform(-1, 1, 24))
    return a, 0.17 * (1 + 0.30 * g.uniform(-1, 1, 24))

def haze(f: int, w: int, h: int) -> F32:
    x = np.arange(w) + 0.5 - w / 2
    y = -(np.arange(h) + 0.5 - h / 2)
    xs, ys = np.meshgrid(x, y)
    r = np.maximum(np.hypot(xs, ys) / scale(f, w), 1e-6)
    lr = np.log(r)
    p = (np.arctan2(ys, xs) + pull.page_roll(f) - page_draw.arm_angle(r)) / page_draw.NA
    a = np.floor(p + 0.5)
    q = p - a
    ai = (a % 24).astype(int)
    p = (q + ai) % 24
    a_all, ws = strength()
    way = lr * pull.SPIRAL / page_draw.NA  # way along the arm; one unit = until it has crossed its neighbour
    n1 = noise(way * 2.2 + ai * 37.0, ai * 11.0 + q * 2.0, 1)
    n2 = noise(way * 6.0 + ai * 23.0, p * 5.0, 2, nv=120)
    n3 = noise(way * 2.6, p * 13.0, 3, nv=312)
    n4 = noise(way * 1.1, p * 31.0, 5, nv=744)
    amp = np.clip(a_all[ai] * (1 + 0.42 * n1 + 0.22 * n2), 0.05, 3)
    wid = ws[ai] * (1 + 0.25 * n1)
    d = q + 0.05 * noise(way * 3.1 + ai * 9.0, ai * 5.0, 4)
    prof = np.where(d < 0, np.exp(-((d / (wid * 0.60)) ** 2)), np.exp(-((np.abs(d) / (wid * 1.5)) ** 1.6))) * (
        1 - ss(0.34, 0.50, np.abs(q))
    )
    lane = np.exp(-(((d + wid * 1.25) / (wid * 0.45)) ** 2))
    on = ss(-6.6, -3.7, lr) * (1 - ss(math.log(0.085), math.log(0.125), lr))
    ls = amp * prof * np.clip(1 + 0.50 * n3 + 0.28 * n4, 0.12, 2.4) * on
    hue = ss(-6.4, -2.7, lr)[..., None]
    col = np.array([1.12, 0.60, 0.20]) * (1 - hue) + np.array([0.44, 0.66, 1.18]) * hue
    knot = np.clip(n1 * n2 - 0.8, 0, 2) * prof * on
    mist = ss(-7.4, -4.0, lr) * (1 - ss(math.log(0.07), math.log(0.12), lr)) * (1 + 0.35 * n1)
    return (
        (
            ls[..., None] * col * 0.135
            + knot[..., None] * np.array([1.0, 0.36, 0.34]) * 0.11
            + mist[..., None]
            * (np.array([0.034, 0.020, 0.010]) * (1 - hue) + np.array([0.011, 0.014, 0.030]) * hue)
            * 0.55
        )
        * (1 - 0.60 * lane * on)[..., None]
    ).astype("f4")

# colours of the stars
WARM: Final[F64] = np.array([1.0, 0.66, 0.29])
WHITE: Final[F64] = np.array([1.0, 0.92, 0.80])
COLD: Final[F64] = np.array([0.52, 0.74, 1.16])

@final
@dataclass(slots=True, frozen=True)
class Stars:
    """The blank dots of the drawing as stars: place round the heart, size and kind there; lum: how bright, tint 0..1:
    from warm to cold, body: the fine stipple of the arms"""

    r: F64
    th: F64
    size: F64
    kind: F64
    lum: F64
    tint: F64
    body: Bools

@cache
def _stars() -> Stars:
    t = page_draw.star_table()
    n = len(t)
    g = np.random.default_rng(56)
    lum, tint = np.exp(g.normal(0, 0.85, n)), g.random(n)
    body = np.zeros(n, bool)
    body[13300 + 6650 + 770 : 13300 + 6650 + 770 + 56000] = True
    return Stars(
        r=np.hypot(t[:, 0], t[:, 1]),
        th=np.arctan2(t[:, 1], t[:, 0]),
        size=t[:, 2],
        kind=t[:, 3],
        lum=lum,
        tint=tint,
        body=body,
    )

def star_light(f: int, w: int, h: int) -> F32:
    from blender.shots.cosmos_trails import trails  # numba is not in Blender's python

    all_ = _stars()
    z = w / 1920.0
    e = pull.shutter(f)
    ts = np.linspace(-e / 2, e / 2, 9)
    ks = [(scale(f + t, w, pull.over(f)), pull.page_roll(f + t)) for t in ts]
    k0 = ks[4][0]
    ok: Bools = (all_.r < 0.80 * w / k0) & (all_.r * k0 > 1.2 * z)
    r: F64 = all_.r[ok]
    th: F64 = all_.th[ok]
    s: F64 = all_.size[ok]
    kd = all_.kind[ok].astype(int)
    lum: F64 = all_.lum[ok]
    tint: F64 = all_.tint[ok]
    xs = np.stack([w / 2 + r * k * np.cos(th - o) for k, o in ks], 1)
    ys = np.stack([h / 2 - r * k * np.sin(th - o) for k, o in ks], 1)
    ls: F64 = np.hypot(np.diff(xs, axis=1), np.diff(ys, axis=1)).sum(1) / z
    lr = np.log(r)
    a, _ = strength()
    arm = np.floor((th - page_draw.arm_angle(r)) / page_draw.NA + 0.5).astype(int) % 24
    base = (
        np.array([0.50, 1.3, 4.4, 0.75])[kd]
        * lum
        * np.where(all_.body[ok], 0.25 * a[arm], 1.0)
        * (1 - 0.45 * ss(-3.6, -2.4, lr))
    )
    i = base * np.minimum(s * k0 / (0.9 * z), 1.6) ** 1.1 * (1 + ls / 3.0) ** 0.52 * z * z * 3.2
    rad = np.maximum(np.array([0.62, 0.74, 1.04, 0.66])[kd] * z * (1 + 0.12 * np.clip(np.log(lum), -1, 2)), 0.52)
    hue: F64 = ss(-7.0, -2.8, lr)[:, None]
    c: F64 = np.where((tint < 0.30)[:, None], WARM, np.where((tint > 0.72)[:, None], COLD, WHITE))
    c = c * (1 - (1 - hue) * 0.55) + WARM * (1 - hue) * 0.55
    c = np.where((kd == 3)[:, None], np.array([1.0, 0.66, 0.28]), c)
    im = np.zeros((h, w, 3))
    trails(im, xs, ys, i, rad, c, tail())
    return im.astype("f4")

def tail(n: int = 64) -> F64:
    u = np.linspace(0, 1, n)
    q: F64 = np.exp((u - 1) / 0.42) * ss(1.0, 0.93, u) * ss(0, 0.10, u)
    return q / q.mean()  # bright where the star is now, fading towards where it came from

@cache
def _far() -> tuple[F64, F64, F64, F64]:
    """-> distance from the middle of the picture (in widths), angle, brightness, tint"""
    g = np.random.default_rng(88)
    n = 5200
    return (
        np.sqrt(g.random(n)) * 0.62,
        g.uniform(0, 2 * math.pi, n),
        np.exp(g.normal(-1.15, 1.05, n)),
        g.random(n),
    )

def deep(f: int, w: int, h: int) -> F32:
    """the sky behind the globe, before the pull over the sheet begins: far stars that only turn, evenly strewn, most
    of them faint"""
    from blender.shots.cosmos_trails import trails

    k = 1 - float(ss(2955, 2971, f))
    if k <= 0:
        return np.zeros((h, w, 3), np.float32)
    r, th, ls, t = _far()
    r = r / pull.over(f)
    z = w / 1920.0
    e = pull.shutter(f)
    ro = [pull.page_roll(f + q) for q in np.linspace(-e / 2, e / 2, 5)]
    xs = np.stack([w / 2 + r * w * np.cos(th - o) for o in ro], 1)
    ys = np.stack([h / 2 - r * w * np.sin(th - o) for o in ro], 1)
    c = np.where((t < 0.25)[:, None], WARM, np.where((t > 0.6)[:, None], COLD, WHITE))
    rad = np.maximum(0.58 * z * (1 + 0.25 * np.clip(np.log(ls), -1, 2)), 0.5)
    im = np.zeros((h, w, 3))
    trails(im, xs, ys, ls * z * z * 2.0 * k, rad, c, tail())
    return im.astype("f4")

def shine(f: float) -> float:
    return float(1 - ss(2992, 3008, f))  # the stars go out while the lamp comes on

def lamp(f: float) -> float:
    return float(ss(2989, 3015, f) ** 1.1)

def heart(f: int, w: int, h: int) -> F32:
    """the light of the empire: from far away one golden point, later the heart of the spiral"""
    e = float(ss(2928, 2950, f) * (1 - ss(2995, 3009, f)))
    if e <= 0:
        return np.zeros((h, w, 3), np.float32)
    y, x = np.mgrid[0:h, 0:w].astype("f4")
    r: Floats = np.hypot(x - w / 2 + 0.5, y - h / 2 + 0.5) / (w / 2560)
    a = ss(2966, 2984, f)
    g: Floats = (
        1.9 * np.exp(-((r / 2.3) ** 2))
        + 0.22 * np.exp(-((r / 9) ** 2))
        + 0.020 * np.exp(-r / 34)
        + a * (0.10 * np.exp(-((r / 16) ** 2)) + 0.050 * np.exp(-r / 52) + 0.0085 * np.exp(-r / 230))
    )
    return (g[..., None] * np.array([1.0, 0.66, 0.31], "f4") * e * 3.0 * (1 + 0.25 * pull.kick(f) * a)).astype("f4")

def light(f: int, w: int, h: int) -> Floats:
    st = shine(f)
    if st <= 0 and f > 3009:
        return np.zeros((h, w, 3), np.float32)
    k = pull.kick(f) * float(ss(2955, 2985, f))
    return (
        haze(f, w, h) * (st**0.8 * (0.92 + 0.32 * k) * (0.20 + 0.80 * float(ss(2952, 2978, f))))
        + star_light(f, w, h) * (st * (0.92 + 0.42 * k))
        + deep(f, w, h)
        + np.array([0.0010, 0.0013, 0.0034], "f4") * st
    )

def smear(im: Floats, lz: float, ro: float) -> F32:
    """blur of a move over the whole picture: while the shutter is open it grows smaller by lz (natural log) and the
    camera turns by ro (radians) round the middle. A constant move can be halved again and again: ten looks make 32
    steps, so nothing shows in stages"""
    import cv2  # not in Blender's python

    h, w = im.shape[:2]
    way = math.hypot(lz, ro) * 0.57 * w
    out: F32 = np.ascontiguousarray(im.astype("f4"))
    if way < 0.6:
        return out

    def moved(q: F32, s: float) -> F32:
        z = math.exp(lz * s)
        c, n = math.cos(ro * s) * z, math.sin(ro * s) * z
        ms = np.array([[c, n, w / 2 * (1 - c) - h / 2 * n], [-n, c, h / 2 * (1 - c) + w / 2 * n]], "f4")
        return cv2.warpAffine(
            q, ms, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
        )

    for i in range(int(min(7, max(2, math.ceil(math.log2(way / 1.5)))))):
        q = 0.5 ** (i + 2)
        out = 0.5 * (moved(out, q) + moved(out, -q))
    return out

def bell(im: Floats, lz: float, ro: float) -> F32:
    """the same with a shutter that opens and closes slowly: three short even exposures one after the other make a
    bell, as wide in the middle as the plain one. A cloud ends softly, not in slabs"""
    a, b = lz * 0.577, ro * 0.577
    return smear(smear(smear(im, a, b), a, b), a, b)

RIDGE: Final[float] = 0.26

def across(im: Floats, lz: float, ro: float, k: float = RIDGE) -> F32:
    """a softer lens across the way of the move, k of its length: a move alone combs every cloud into fine parallel
    ridges"""
    return bell(im, -ro * k, lz * k)

def on_sheet(f: float) -> tuple[float, float]:
    e = pull.shutter(f)
    return (pull.log_page_width(f + 0.5) - pull.log_page_width(f - 0.5)) * math.log(10) * e, (
        pull.page_roll(f + 0.5) - pull.page_roll(f - 0.5)
    ) * e

def in_air(f: float, z: float = 0.0) -> tuple[float, float]:
    """the same for a place z km above the sea, seen from the camera that climbs"""
    e = pull.shutter(f) / 2

    def d(t: float) -> float:
        return pull.dist(t) * 0.001 * pull.over(t) + 0.4 - z

    return math.log(max(d(f + e), 0.05) / max(d(f - e), 0.05)), pull.roll(f + e) - pull.roll(f - e)

def need(f: int) -> list[str]:
    """the levels a frame is made of: A the city, B the globe, C the sheet"""
    ways = (("A", pull.F0, pull.A_END), ("B", pull.B_IN, pull.B_OUT), ("C", pull.C_IN, pull.F1))
    return [n for n, a, b in ways if a <= f <= b]

def _over(f: int, globe: Level, behind: Floats | None) -> Floats:
    """the globe in front of the stars; it goes out in the dark behind her"""
    b: Floats = globe.rgb
    a: Floats = globe.a
    q = pull.ss(2886, 2892, f) * (1 - pull.ss(2944, 2956, f))
    if q > 0:
        o = across(np.dstack([b, a]), *in_air(f, 1.5), RIDGE * q)
        b, a = o[..., :3], o[..., 3]
    q = 1 - pull.ss(2982, 2991, f)
    b = b * q
    a = a * q
    a = 1 - (1 - a) * (1 - 0.94 * ss(0.012, 0.16, b @ np.array([0.2126, 0.7152, 0.0722], "f4"))).astype("f4")
    return b if behind is None else b + behind * (1 - a[..., None])

def compose(f: int, d: str, out: str) -> None:
    """the levels of one frame -> one picture with depth and her matte, as every other shot has"""
    import OpenEXR

    levels = {n: read(f"{d}/_{n}/{f:04d}.exr") for n in need(f)}
    city, globe, paper = (levels.get(n) for n in "ABC")
    base: Floats | None = None
    z: Floats | None = None
    m: Floats | None = None
    if paper:
        h, w = paper.rgb.shape[:2]
        base = smear(paper.rgb, *on_sheet(f)) if lamp(f) > 0 else paper.rgb * 0
        base = base + light(f, w, h) if f <= C1 else base
        z, m = paper.z, paper.m
    elif globe and f >= C0:
        h, w = globe.rgb.shape[:2]
        base = light(f, w, h)
    if globe:
        base, z, m = _over(f, globe, base), globe.z, None
        if city:
            k = pull.fade_ab(f)
            base = city.rgb * (1 - k) + base * k
            z, m = city.z, None if city.m is None else city.m * (1 - k)
    elif city:
        base, z, m = city.rgb, city.z, city.m
    if base is None:
        raise ValueError(f"S30 has no level for frame {f}")
    h, w = base.shape[:2]
    base = base + heart(f, w, h)
    one = np.ones((h, w), "f4")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    def cc(q: Floats) -> NDArray[np.float16]:
        return np.ascontiguousarray(q.astype(np.float16))

    tmp = out + f".{os.getpid()}.tmp"
    OpenEXR.File(
        {"compression": OpenEXR.DWAA_COMPRESSION, "type": OpenEXR.scanlineimage},
        {
            "ViewLayer.Combined.R": cc(base[..., 0]),
            "ViewLayer.Combined.G": cc(base[..., 1]),
            "ViewLayer.Combined.B": cc(base[..., 2]),
            "ViewLayer.Combined.A": cc(one),
            "ViewLayer.Depth.Z": np.ascontiguousarray((one if z is None else z).astype(np.float32)),
            "ViewLayer.char.X": cc(np.zeros((h, w), "f4") if m is None else m),
        },
    ).write(tmp)
    os.replace(tmp, out)

def run(d: str, o: str, fs: Sequence[int], n: int = 4) -> None:
    """d: folder of the levels, o: where the finished pictures go"""
    outs = [f"{o}/{f:04d}.exr" for f in fs]
    t = time.time()
    if len(fs) < 3:
        for f, out in zip(fs, outs, strict=True):
            compose(f, d, out)
    else:
        with ProcessPoolExecutor(min(n, len(fs))) as ex:
            _ = list(ex.map(compose, fs, [d] * len(fs), outs))
    say(f"COMPOSE {len(fs)} frames, {(time.time() - t) / max(1, len(fs)):.2f}s per frame")

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], [int(q) for q in sys.argv[3].split(",")])
