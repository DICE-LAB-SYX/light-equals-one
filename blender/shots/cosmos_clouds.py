from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cache
import hashlib
import math
import os
import sys
import time
from typing import TYPE_CHECKING, Final

from blender.lib import gpuslot
from blender.shots import cosmos_stars, empire_sky, pull
from blender.shots.cloud_kit import Detail, Heads, Veil
from common.kinds import F32, F64, U8, Floats, Point, xyz
from common.opts import opt
from common.paths import ROOT
from common.say import say
from common.size import WIDTH

import numpy as np

if TYPE_CHECKING:
    from blender.shots.cosmos_weather import Weather
    from blender.shots.empire_cloudlight import Cloud, Sky, World

R: Final[str] = ROOT
CACHE: Final[str] = R + "/blender/shots/_cache"
VER: Final[str] = "v4a"
# the rings of the map: the nearest and the farthest (km)
RHO0: Final[float] = 1.2
RHO1: Final[float] = 9800.0

def weather_file(k: str) -> str:
    return f"{CACHE}/weather_{VER}_{k}.png"

AZ: Final[float] = -101.0  # the azimuth of the sun over the globe (cosmos.sun_at)

# ------------------------------------------------------------------ the first clouds
# near enough to be seen as bodies: grown and lit like those of the day sky
HEAPS: Final[dict[str, str]] = {"ringnear": "v2a", "ringfar": "v4a"}  # version of the grown heaps
RING: Final[float] = 24.0
NEAR: Final[float] = 7.6
# pictures of the way through the clouds: first, last; they give way to the map between FA and FB
F0: Final[int] = 2862
F1: Final[int] = 2904
FA: Final[int] = 2896
FB: Final[int] = 2903

def heaps(near: bool) -> F64:
    """small cumulus in curved rows round the empire. None over the city, the high ones not on the side of the sun, so
    that their shadows do not fall on it. near: those that pass close to the lens"""
    r = np.random.default_rng(3010 if near else 3011)
    bs: list[tuple[float, float, float, float]] = []
    n = 0
    ns = 30 if near else 118
    r0, r1 = (2.6, NEAR - 0.9) if near else (NEAR - 0.5, RING - 0.8)
    while n < ns:
        rho = math.sqrt(r.uniform(r0**2, r1**2))
        ph = r.uniform(-math.pi, math.pi)
        kr = 3.2 if near else 1.7
        psi = ph - kr * math.log(rho)
        row = 0.5 + 0.5 * math.cos(4 * psi + 1.1 * math.sin(2 * psi) + 0.6 * math.log(rho))
        if r.random() > (
            0.10 + 0.95 * row**1.6 if near else 0.02 + 1.0 * row**3.2 + 0.35 * max(0.0, (rho - 17.0) / 6.0)
        ):
            continue  # farther out fewer and larger ones, gathered in curved bands with open sea between them
        sunward = math.cos(ph - math.radians(AZ))
        w = (
            min(3.6, 0.75 * math.exp(0.62 * abs(r.normal())) * 1.15)
            if near
            else min(4.8, 0.95 * math.exp(0.62 * abs(r.normal())))
        )
        h = min(3.0, 0.55 * w * r.uniform(0.7, 1.35))
        if rho < 6.5 and sunward > -0.1:
            h = min(h, 0.45 + 0.09 * rho)
            w = min(w, 1.5)
        if rho - w * 0.55 < 1.9:
            continue
        x0, y0 = rho * math.sin(ph), rho * math.cos(ph)
        t = ph + math.atan(kr) + r.normal() * 0.35
        ax = np.array([math.sin(t), math.cos(t)])
        ay = np.array([ax[1], -ax[0]])  # stretched along its row
        for _k in range(int(8 + 6 * w)):
            u = math.sqrt(r.random()) * 0.92
            a = r.uniform(0, 2 * math.pi)
            q = min(0.62, w * r.uniform(0.17, 0.36)) * (1.15 - 0.55 * u)
            p = np.array([x0, y0]) + ax * (math.cos(a) * u * w * 0.72) + ay * (math.sin(a) * u * w * 0.42)
            z = 0.62 + q * 0.35 + max(0.0, h - q) * r.random() ** 1.4 * (1 - u * u * 0.9)
            bs.append((p[0], p[1], z, q))
        n += 1
    return np.array(bs)

def sun_dir(el: float) -> Point:
    a, e = math.radians(AZ), math.radians(el)
    return math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)

def grown(name: str, bs: F64, e: float, first: Heads, second: Heads, seed: float, fine: Detail) -> Cloud:
    from blender.shots import empire_cumulus
    from blender.shots.empire_cloudlight import Cloud

    p = f"{CACHE}/cumulus/{name}_{HEAPS[name]}c.npz"
    if os.path.exists(p):
        z = np.load(p)
        return Cloud(
            f=z["F"].astype("f4") / 255,
            solid=z["S"].astype("f4") / 127 * float(z["band"]),
            org=xyz(z["org"]),
            dx=float(z["dx"]),
            fine=fine,
        )
    w = np.c_[bs, np.random.default_rng(5).uniform(0.35, 1.25, len(bs))]
    dx = second.dx
    climate = empire_cumulus.Climate(
        shear=(3.0, 1.0),
        still=1.2,
        hold=1.1,
        eddy=0.9,
        seed=seed,
        rh=0.84,
        base=0.62,
        sunl=sun_dir(24.0),
        eye=(0.0, 0.0, 60.0),
        verbose=False,
    )
    f, org = empire_cumulus.grow2(w, (-e, e, -e, e, 4.6), first, second, climate)
    s = empire_cumulus.distance(f, dx, 16)
    band = float(np.abs(s).max())
    os.makedirs(CACHE + "/cumulus", exist_ok=True)
    np.savez_compressed(
        p,
        F=(np.clip(f, 0, 1) * 255 + 0.5).astype("u1"),
        S=np.round(s.astype("f4") / band * 127).astype("i1"),
        band=band,
        org=np.array(org),
        dx=dx,
    )
    return Cloud(f=f, solid=s, org=org, dx=dx, fine=fine)

def ring(veiled: bool = True) -> World:
    """-> World of the first clouds (cached): a fine grid for those that pass close to the lens, a coarser one for the
    rest. veiled: with the thin sheets that the wind has torn off; from higher up their threads look like ruled lines
    on the sea, so they fade out (plates)"""
    from blender.shots import empire_cloudlight

    a = grown(
        name="ringnear",
        bs=heaps(True),
        e=NEAR + 1.2,
        first=Heads(dx=0.06, seconds=70.0, warm=3.2, knob=(0.45, 0.4), headroom=0.5),
        second=Heads(dx=0.030, seconds=62.0, warm=5.0, knob=(0.16, 1.0), lee=0.45),
        seed=9.0,
        fine=Detail(amp=0.085, len=0.15, wisp=0.7, base=0.62, thin=0.40, sun=sun_dir(24.0), seed=3.0),
    )
    b = grown(
        name="ringfar",
        bs=heaps(False),
        e=RING + 1.4,
        first=Heads(dx=0.11, seconds=80.0, warm=3.4, knob=(0.7, 0.3), headroom=0.6),
        second=Heads(dx=0.062, seconds=70.0, warm=5.0, knob=(0.28, 0.9), lee=0.5),
        seed=4.0,
        fine=Detail(amp=0.14, len=0.26, wisp=0.7, base=0.62, thin=0.40, sun=sun_dir(24.0), seed=5.0),
    )
    wd = np.array([0.9, 0.35]) / math.hypot(0.9, 0.35)
    veil: list[Veil] = []
    for i, (u, v, z, le, hw, pk) in enumerate(
        (
            (-2.6, 1.40, 2.75, 4.2, 0.42, 0.050),
            (-0.7, -1.65, 3.15, 4.4, 0.52, 0.055),
            (-4.2, 2.55, 3.6, 5.6, 0.80, 0.048),
            (-1.2, -2.75, 4.3, 5.6, 0.85, 0.042),
            (-3.4, 3.7, 5.2, 6.6, 1.15, 0.034),
            (-6.5, -4.8, 6.4, 8.4, 1.6, 0.030),
        )
    ):
        x, y = wd * u + np.array([-wd[1], wd[0]]) * v
        # root: km along the wind and across it. None crosses the line from the lens to the city, the flower stays clear
        veil.append(
            Veil(
                az=math.degrees(math.atan2(x, y)),
                dist=math.hypot(x, y),
                z=z,
                size=(le, hw, 0.10),
                peak=pk,
                lift=0.0,
                seed=float(i),
            )
        )
    return empire_cloudlight.World(
        clouds=[a, b],
        vx=0.015,
        zt=7.68,
        box=(-26.4, 26.4, -26.4, 26.4),
        wind=(0.9, 0.35, 0.0),
        veils=veil if veiled else (),
    )

def colour(arr: F32, bs: F32, ppd: float) -> tuple[Floats, Floats]:
    """premultiplied colour of the clouds from the channels of the light, the same mixture as the map has in
    cosmos.weather(): what the sun gives and what the sky gives"""
    q = replace(empire_sky.TONE, mass=1.20, fine=0.95, crisp=1.05, band=0.55)
    cov = arr[..., 3]
    t = bs[..., 3] / np.maximum(cov, 1e-4)
    g = empire_sky.planes(np.maximum(arr[..., 1], 0), cov, t, ppd, q)
    return g * 2.45 + arr[..., 0] * 0.17, bs[..., 2] * 1.55 + arr[..., 2] * 0.10

def cam_at(f: int) -> tuple[F64, F64, float]:
    """the camera of S30 in kilometres above the sea, origin under the empire: right, forward, up; position; lens"""
    t = math.radians(pull.tilt(f))
    r = pull.roll(f)
    x = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]]) @ np.array(
        [[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]]
    )
    d = pull.dist(f) * 0.001 * pull.over(f)
    return np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1), x[:, 2] * d + np.array([0, 0, 0.4]), pull.lens(f)

SUNC: Final[F32] = np.array([1.16, 1.0, 0.80], "f4")
# colour of the light on the tops and in the shade, shared with cosmos.weather()
SKYC: Final[F32] = np.array([0.105, 0.170, 0.340], "f4")

def plate_dir() -> str:
    """folder of the pictures, named after everything that decides them: version and camera path"""
    k = hashlib.md5(
        repr(
            [
                [round(float(v), 5) for v in np.r_[cam_at(f)[0].ravel(), cam_at(f)[1], cam_at(f)[2]]]
                for f in range(F0, F1 + 1, 6)
            ]
        ).encode()
    ).hexdigest()[:8]
    return f"{CACHE}/weather_{VER}_way_{k}" + (f"_{WIDTH}" if WIDTH != 1920 else "")

def write(p: str, im: Floats) -> None:
    import OpenEXR

    ch = "RGBA" if im.shape[2] == 4 else "RGB"
    tmp = p + f".{os.getpid()}.tmp"
    OpenEXR.File(
        {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage},
        {ch: np.ascontiguousarray(im.astype(np.float16))},
    ).write(tmp)
    os.replace(tmp, p)

# the pictures are traced a little wider than the frame, so that the blur of the move has something to take from
# beyond the edge
WIDE: Final[float] = 1.16

def sharp(v: Sky, f: int, w2: int, h2: int, spp: int) -> tuple[Floats, Floats]:
    """the clouds of one frame without any blur, a little wider than the frame: premultiplied colour and cover, share
    of the sunlight they take from the sea"""
    from blender.shots import empire_cloudlight

    import cv2

    s = sun_dir(24.0)
    m, e, le = cam_at(f)
    fo = 18 / le * WIDE
    look = empire_cloudlight.View(mode=1, cam=m, fov=fo, eye=xyz(e), g=empire_sky.PHASE)
    n = max(1, spp // 2)
    a0, b0 = empire_cloudlight.trace(v, w2, h2, s, look, spp=n, seed=1 + f * 7, verbose=False)
    a1, b1 = empire_cloudlight.trace(v, w2, h2, s, look, spp=n, seed=51 + f * 7, verbose=False)
    a, b = empire_cloudlight.denoise(a0, b0, a1, b1)
    sh = empire_cloudlight.shadow(v, w2, h2, s, m, fo, e, 16)
    sh = cv2.GaussianBlur(sh, (0, 0), 1.6 * w2 / WIDE / 1920)
    lit, amb = colour(a, b, w2 / math.degrees(36 / le * WIDE))
    thin = np.clip(a[..., 3:], 0, 1) ** 2
    c = (SUNC * thin + np.array([0.74, 0.90, 1.14], "f4") * (1 - thin)) * lit[..., None] * (
        1 + 1.3 * (1 - thin)
    ) + SKYC * amb[..., None] * 2.6
    x = ((np.arange(w2) + 0.5) / w2 * 2 - 1) * fo
    y = (1 - (np.arange(h2) + 0.5) / h2 * 2) * fo * h2 / w2
    xs, ys = np.meshgrid(x, y)
    q: F64 = np.stack([xs, np.ones_like(xs), ys], -1) @ m.T
    g: F64 = e - q * (e[2] / np.minimum(q[..., 2:], -1e-3))
    rho = np.hypot(g[..., 0], g[..., 1])
    keep = np.clip((rho - 1.35) / 1.1, 0, 1)
    return np.dstack([c, 1 - np.clip(1 - a[..., 3], 0, 1) ** 0.38]), sh * keep * keep * (3 - 2 * keep)

def plates(
    ws: Callable[[bool], World],
    frames: Sequence[int] | None = None,
    w: int = WIDTH,
    spp: int = 48,
    force: bool = False,
) -> None:
    """the clouds of the way up, one picture per frame, and their shadow on the sea; premultiplied. They are traced
    sharp and kept (folder .../sharp); then clouds and shadow are blurred along the real way of the camera, each at
    its own height
    (cosmos_stars.smear), for as long as pull.shutter says. Another exposure costs a second, not a new trace. ws: a
    function that makes the World when it is needed.
    (Six traced moments added up are not enough: with the fast pull they show as six edges.)"""
    import OpenEXR

    d = plate_dir()
    os.makedirs(d + "/sharp", exist_ok=True)
    w2 = round(w * WIDE / 16) * 16
    h2 = w2 * 9 // 16
    h = w * 9 // 16

    @cache
    def sky(veiled: bool) -> tuple[World, Sky]:
        made = ws(veiled)
        return made, made.vol(empire_sky.SIGMA)

    x0, y0 = (w2 - w) // 2, (h2 - h) // 2
    for f in frames or range(F0, F1 + 1):
        p = f"{d}/{f:04d}.exr"
        q = [f"{d}/sharp/{f:04d}_{k}.exr" for k in "cs"]
        t = time.time()
        if os.path.exists(p) and not (force or os.path.exists(q[1])):
            continue  # a finished picture without its sharp ones beside it stays as it is
        if not os.path.exists(q[1]) or force:
            cs: Floats = np.zeros((h2, w2, 4), np.float32)
            s_: Floats = np.zeros((h2, w2), np.float32)
            u = min(1.0, max(0.0, (f - 2885) / 9))
            u = u * u * (3 - 2 * u)
            for v, k in ((True, 1 - u), (False, u)):
                if k <= 0:
                    continue
                a, b = sharp(sky(v)[1], f, w2, h2, spp)
                cs = cs + a * k
                s_ = s_ + b * k
            write(q[0], cs)
            write(q[1], np.dstack([s_] * 3))
            say(f"way {f} traced {time.time() - t:.1f} s")
        cs, s_ = (
            OpenEXR.File(q[0]).channels()["RGBA"].pixels.astype("f4"),
            OpenEXR.File(q[1]).channels()["RGB"].pixels[..., :1].astype("f4") * 0.52,
        )
        cs = cosmos_stars.bell(cs, *cosmos_stars.in_air(f, 1.5))[y0 : y0 + h, x0 : x0 + w]
        sa = cosmos_stars.bell(s_, *cosmos_stars.in_air(f, 0.0)).reshape(h2, w2)[y0 : y0 + h, x0 : x0 + w]
        al = 1 - (1 - cs[..., 3]) * (1 - sa)
        write(p, np.dstack([cs[..., :3] + (sa * (1 - cs[..., 3]))[..., None] * np.array([0.0025, 0.0065, 0.021]), al]))

def inner(w: World, ms: Weather, spp: int = 64) -> None:
    """the same clouds seen from far above, laid into the low layer of the map, so that pictures and map show one sky"""
    from blender.shots import empire_cloudlight

    import cv2

    lo, sh = ms.low, ms.shade
    n: int = lo.shape[1]
    dl = 2 * math.pi / n
    ns = 3072
    h = 70.0
    half = RING + 2.6
    cs = np.stack([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]], 1)
    a_all, bs = empire_cloudlight.quiet(
        v=w.vol(empire_sky.SIGMA),
        width=ns,
        height=ns,
        sun=sun_dir(22.0),
        view=empire_cloudlight.View(mode=1, cam=cs, fov=half / h, eye=(0, 0, h), g=empire_sky.PHASE),
        spp=spp,
    )
    s2 = empire_cloudlight.shadow(w.vol(empire_sky.SIGMA), ns, ns, sun_dir(22.0), cs, half / h, (0, 0, h), 24)
    lit, amb = colour(a_all, bs, ns / (2 * half) * 0.9)
    cov = 1 - np.clip(1 - a_all[..., 3], 0, 1) ** 0.38
    ts = np.dstack(
        [lit / np.maximum(cov, 0.02), lit / np.maximum(cov, 0.02) * 0.62, amb * 2.6 / np.maximum(cov, 0.02) * 0.80, cov]
    )
    m = int(min(lo.shape[0], math.ceil((math.log(RING) - math.log(RHO0)) / dl)))
    rho = np.exp(math.log(RHO0) + (np.arange(m) + 0.5) * dl)
    ph = (np.arange(n) + 0.5) * dl - math.pi
    x = (rho[:, None] * np.sin(ph)[None] / half * 0.5 + 0.5) * ns - 0.5
    y = (0.5 - rho[:, None] * np.cos(ph)[None] / half * 0.5) * ns - 0.5

    def g(a: Floats) -> F32:
        return cv2.remap(a.astype("f4"), x.astype("f4"), y.astype("f4"), cv2.INTER_LINEAR)

    k = np.clip((RING - rho) / 3.0, 0, 1)[:, None]
    ts = g(ts)
    ts[..., 0] *= 0.22 + 0.78 * sh[:m, :, 0]
    ts[..., 1] *= 0.22 + 0.78 * sh[:m, :, 1]
    ts[..., 3] *= np.clip((rho - 1.4) / 0.9, 0, 1)[:, None] * k  # the wall throws its shadow over sea and heaps alike
    a = ts[..., 3:]
    b = lo[:m, :, 3:] * (1 - a)
    al = a + b
    lo[:m] = np.concatenate([(ts[..., :3] * a + lo[:m, :, :3] * b) / np.maximum(al, 1e-4), al], -1)
    s_ = g(s2)
    keep = np.clip((rho - 1.35) / 1.1, 0, 1)[:, None]
    for c, q in ((0, 0.62), (1, 0.66)):
        sh[:m, :, c] *= 1 - k + np.minimum(1 - q * s_ * keep, 1) * k

def save(m: Weather) -> None:
    """three sizes of every layer, so that the middle of the picture never flickers; 8 bit are enough. Row 0 of the
    array = nearest ring = bottom of the picture"""
    import cv2

    for k, a in (("high", m.high), ("low", m.low), ("shade", np.dstack([m.shade, m.shade[..., :1] * 0]))):
        for lv in range(3):
            q = (
                a
                if lv == 0
                else cv2.resize(a, (a.shape[1] >> (2 * lv), a.shape[0] >> (2 * lv)), interpolation=cv2.INTER_AREA)
            )
            if k != "shade":
                q = np.dstack([q[..., :3] / 1.6, q[..., 3]])  # light above 1 is kept
            b = (np.clip(q, 0, 1) * 255 + 0.5).astype("u1")[::-1]
            b = cv2.cvtColor(b, cv2.COLOR_RGBA2BGRA) if b.shape[2] == 4 else b[..., ::-1]
            _ = cv2.imwrite(weather_file(f"{k}{lv}"), b, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    np.save(f"{CACHE}/weather_{VER}_top.npy", m.top.astype("f4"))
    np.save(f"{CACHE}/weather_{VER}.npy", np.array([m.high.shape[0], m.high.shape[1]]))

def lookup(arr: F32, ws: float, w: int = 960, h: int = 540) -> F32:
    """the picture of a camera straight above, ws km wide"""
    import cv2

    n = arr.shape[1]
    dl = 2 * math.pi / n
    x = ((np.arange(w) + 0.5) / w - 0.5) * ws
    y = -((np.arange(h) + 0.5) / h - 0.5) * ws * h / w
    xs, ys = np.meshgrid(x, y)
    rho = np.maximum(np.hypot(xs, ys), RHO0 * 1.001)
    u = (np.arctan2(xs, ys) + math.pi) / dl - 0.5
    v = (np.log(rho) - math.log(RHO0)) / dl - 0.5
    ps = np.concatenate([arr, arr[:, :4]], 1)
    return cv2.remap(ps, (u % n).astype("f4"), np.clip(v, 0, arr.shape[0] - 1).astype("f4"), cv2.INTER_LINEAR)

def view(m: Weather, ws: float, el: float = 22.0, w: int = 960) -> Floats:
    """the map as a picture from straight above, ws km wide, with the sun at the height el"""
    hi, lo, sh = (lookup(q, ws, w, w * 9 // 16) for q in (m.high, m.low, m.shade))
    k = np.clip((el - 6) / 16, 0, 1)
    s_ = (sh[..., 1] * (1 - k) + sh[..., 0] * k)[..., None]
    im: Floats = np.array([0.0145, 0.050, 0.150], "f4") * (0.40 + 0.85 * s_)
    for a in (lo, hi):
        im = (
            im * (1 - a[..., 3:])
            + (SUNC * (a[..., 1] * (1 - k) + a[..., 0] * k)[..., None] + SKYC * a[..., 2:3]) * a[..., 3:]
        )
    return im

def _tone(x: Floats) -> U8:
    """light -> 8 bit, softly up to white"""
    soft = np.where(x < 0.75, x, 0.75 + 0.25 * (1 - np.exp(-(x - 0.75) / 0.25)))
    y = np.where(x < 0.0031308, 12.92 * x, 1.055 * np.maximum(soft, 1e-6) ** (1 / 2.4) - 0.055)
    return (np.clip(y, 0, 1) * 255).astype(np.uint8)

def main(args: Sequence[str]) -> None:
    gpuslot.take(need=4000)
    from blender.shots import cosmos_weather

    from PIL import Image

    plain = ring(False) if "--map" not in args and "--plates" not in args else None
    if "--plates" not in args:
        m = cosmos_weather.bake(opt(args, "--n", 6144), RHO0, RHO1, (sun_dir(22.0), sun_dir(6.0)))
        if plain:
            inner(plain, m)
        if "--nosave" not in args:
            save(m)
        if "--view" in args:
            views = [view(m, float(q), w=opt(args, "--vw", 960)) for q in opt(args, "--view", "60").split(",")]
            c = opt(args, "--cols", 2)
            views += [np.zeros_like(views[0])] * ((-len(views)) % c)
            rows = [np.concatenate(views[i : i + c], 1) for i in range(0, len(views), c)]
            Image.fromarray(_tone(np.concatenate(rows, 0))).save(opt(args, "--png", CACHE + "/weather_view.png"))
        del m
    if "--map" not in args:
        plates(
            ws=lambda v: plain if plain and not v else ring(v),
            frames=[int(q) for q in opt(args, "--frames", "").split(",")] if "--frames" in args else None,
            w=opt(args, "--w", WIDTH),
            spp=opt(args, "--spp", 48),
            force="--force" in args,
        )

if __name__ == "__main__":
    main(sys.argv[1:])
