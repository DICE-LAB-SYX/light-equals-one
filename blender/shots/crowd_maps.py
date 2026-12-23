from __future__ import annotations

from collections.abc import Sequence
import hashlib
import math
import os
import subprocess
import sys
from typing import Final, NamedTuple

from blender.lib import gpuslot
from common.kinds import F32, F64
from common.paths import ROOT

import numpy as np

HERE: Final[str] = ROOT + "/blender/shots"
PY: Final[str] = ROOT + "/.venv/Scripts/python.exe"
CACHE: Final[str] = HERE + "/_cache"
# window of the sky picture: degrees to both sides of +Y, elevation; its size in pixels
AZ: Final[float] = 52.0
E0: Final[float] = -3.0
E1: Final[float] = 42.0
SKW: Final[int] = 4160
SKH: Final[int] = 1800
# the sand: metres per pixel, pixels
RES: Final[float] = 0.01
SIZE: Final[int] = 4096

class Track(NamedTuple):
    """The footprints of one walker: a place on the way, its direction, the size of the feet, how far from the place
    the first print lies, how many there are, how deep, how far apart, and which foot comes first (+1 or -1)."""

    x: float
    y: float
    dx: float
    dy: float
    size: float
    first: float
    prints: int
    depth: float
    step: float
    foot: float

def version() -> str:
    return hashlib.md5(open(__file__, "rb").read()).hexdigest()[:8]

def _write(path: str, channels: dict[str, F32]) -> None:
    import OpenEXR

    OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, channels).write(
        path + ".tmp.exr"
    )
    os.replace(path + ".tmp.exr", path)

# ================================================================= sand (numpy)
def spectrum(n: int, res: float, seed: int, lo: float, hi: float, slope: float = 2.2, ani: float = 1.0) -> F32:
    """periodic noise with waves between lo and hi metres, mean 0, deviation 1; ani>1: longer along x"""
    r = np.random.default_rng(seed)
    f = np.fft.fftfreq(n, res)
    fx, fy = np.meshgrid(np.fft.rfftfreq(n, res), f)
    k = np.hypot(fx * ani, fy) + 1e-9
    a = k ** (-slope / 2) * ((k > 1 / hi) & (k < 1 / lo))
    z = np.fft.irfft2(a * np.exp(2j * np.pi * r.random(k.shape)), (n, n))
    return ((z - z.mean()) / z.std()).astype(np.float32)

def flat(x0: float, y0: float, seed: int, ws: F32, out: str) -> None:
    """height of the sand in metres above the water, ws: one row for each Track. Prints lie where the feet were"""
    n = SIZE
    u = spectrum(n, RES, seed, 2.2, 14.0, 2.9, 1.7)
    v = spectrum(n, RES, seed + 1, 0.35, 2.2, 2.2, 1.4)
    w = spectrum(n, RES, seed + 2, 0.028, 0.30, 1.6)
    m = spectrum(n, RES, seed + 3, 1.4, 7.0, 2.4, 1.4)
    big = 0.0125 * u + 0.0052 * v
    y, x = np.meshgrid(np.arange(n, dtype=np.float32) * RES, np.arange(n, dtype=np.float32) * RES, indexing="ij")
    ph = (y * 1.0 + 0.26 * x) * 2 * np.pi / 0.0854 + 2.6 * v + 1.5 * u
    s = np.sin(ph)
    rip = (s * 0.72 + 0.28 * np.sin(2 * ph + 0.9)) * np.clip(0.45 + 0.8 * m, 0, 1.25)
    base = big + 0.0044 * rip + 0.0014 * w  # ripple marks run across, bend and die out
    h = base - np.quantile(big, 0.76)
    # cart tracks: two wheels each, a pressed groove between two low shoulders
    xs = x + x0
    ys = y + y0
    for a, b, c, g, d in ((-3.6, 0.10, 0.9, 1.34, 0.013), (4.4, 0.055, 1.7, 1.28, 0.011)):
        cx = a + b * (ys + 20) + 0.55 * np.sin(ys * 0.16 + c)
        for q in (-g / 2, g / 2):
            t = np.abs(xs - cx - q)
            # washed out again in places
            h += (
                d
                * (-1.0 * np.exp(-((t / 0.034) ** 4)) + 0.52 * np.exp(-(((t - 0.066) / 0.030) ** 2)))
                * (0.75 + 0.25 * np.sin(ys * 31 + q * 9))
                * np.clip(0.45 + 0.9 * m, 0, 1)
            )

    def stamp(px: float, py: float, a: float, k: float, dep: float) -> None:
        i, j = int((py - y0) / RES), int((px - x0) / RES)
        r = 26
        if i < r or j < r or i >= n - r or j >= n - r:
            return
        yy, xx = np.mgrid[i - r : i + r + 1, j - r : j + r + 1]
        dx = xx * RES + x0 - px
        dy = yy * RES + y0 - py
        c, s_ = math.cos(a), math.sin(a)
        f = (dx * c + dy * s_) / k
        ls = (-dx * s_ + dy * c) / k  # f along the walk
        d = np.minimum(np.hypot((f - 0.055) / 0.095, ls / 0.047), np.hypot((f + 0.085) / 0.050, ls / 0.036))
        d = np.minimum(d, np.hypot(f / 0.10, ls / 0.030))
        inn = 1 / (1 + np.exp((d - 1) * 11))
        rim = np.exp(-(((d - 1.32) / 0.20) ** 2))
        heel = 1 + 0.35 * np.exp(-(((f + 0.09) / 0.04) ** 2) - (ls / 0.04) ** 2)
        h[i - r : i + r + 1, j - r : j + r + 1] += dep * (-inn * heel + 0.42 * rim * (1 - inn))

    rg = np.random.default_rng(seed + 9)
    for px, py, dx, dy, sc, s0, cnt, dep, st, sd0 in ws:
        a = math.atan2(-dy, -dx)
        l_ = math.hypot(dx, dy)
        ux, uy = dx / l_, dy / l_
        for q in range(int(cnt)):
            d = s0 + q * st
            sd = math.copysign(1, sd0) * (-1 if q % 2 else 1)
            stamp(
                px + ux * d - uy * sd * 0.085 * sc + rg.normal() * 0.008,
                py + uy * d + ux * sd * 0.085 * sc + rg.normal() * 0.008,
                a + rg.normal() * 0.09 + sd * -0.08,
                sc,
                dep * (1 - 0.35 * q / max(cnt, 1)),
            )
    _write(out, {"Y": h[::-1].astype("f4")})
    np.save(out[:-4] + ".npy", h.astype(np.float32))

def flat_file(x0: float, y0: float, seed: int, tracks: Sequence[Track]) -> str:
    ws = np.asarray(tracks, np.float32)
    h = hashlib.md5(ws.tobytes() + f"{x0},{y0},{seed}".encode()).hexdigest()[:8]
    p = f"{CACHE}/crowd_flat_{version()}_{h}.exr"
    if not os.path.exists(p) or not os.path.exists(p[:-4] + ".npy"):
        q = p[:-4] + f"_{os.getpid()}.npz"
        np.savez(q, W=ws)
        _ = subprocess.run(
            [PY, "-m", "blender.shots.crowd_maps", "--flat", str(x0), str(y0), str(seed), q, p], check=True
        )
        os.remove(q)
    return p

# ================================================================= sky (Warp)
def sky(out: str) -> None:
    gpuslot.take(need=1200)
    import cv2
    import warp as wp

    wp.config.quiet = True

    @wp.func
    def fbm(p: wp.vec3f, o: int):
        a = wp.float32(0.5)
        s = wp.float32(0.0)
        q = p
        t = wp.float32(0.0)
        for i in range(o):
            s += a * wp.noise(wp.uint32(17 + i), q)
            t += a
            q = wp.vec3f(q[0] * 2.03 + 11.7, q[1] * 2.03 - 3.1, q[2] * 2.03 + 5.3)
            a *= 0.53
        return s / t

    @wp.func
    def dens(p: wp.vec3f, cov: float):
        """bars of low cloud, drawn out across the view; p in km"""
        h = (p[2] - 0.95) / 0.62
        if h < 0.0 or h > 1.0:
            return 0.0
        w = fbm(wp.vec3f(p[0] * 0.10, p[1] * 0.16, 3.1), 3)
        b = fbm(wp.vec3f(p[0] * 0.26 + w * 1.2, p[1] * 1.05 + w * 1.6, p[2] * 0.9), 4)
        d = fbm(wp.vec3f(p[0] * 2.1 + b * 1.5, p[1] * 3.9, p[2] * 4.6), 6)
        sh = wp.smoothstep(0.0, 0.22, h) * wp.smoothstep(1.0, 0.42, h)
        return wp.max(
            0.0,
            (b * 1.25 + w * 0.62 + d * 1.15 + wp.abs(fbm(wp.vec3f(p[0] * 5.2, p[1] * 8.5, p[2] * 9.0), 4)) * 0.42 + cov)
            * sh
            - 0.10 * (1.0 - sh),
        )

    @wp.kernel
    def k(o: wp.array[wp.vec3f], width: int, height: int, az: float, e0: float, e1: float):
        t = wp.tid()
        i = t % width
        j = t // width
        a = ((float(i) + 0.5) / float(width) * 2.0 - 1.0) * az
        e = wp.max(e0 + (float(j) + 0.5) / float(height) * (e1 - e0), 0.02)
        deg = 0.01745329
        d = wp.vec3f(wp.sin(a * deg) * wp.cos(e * deg), wp.cos(a * deg) * wp.cos(e * deg), wp.sin(e * deg))
        # clear sky: rose above the mist, then slate; the last light stands a little left of the middle
        g = wp.exp(-(((a + 7.0) / 34.0) ** 2.0))
        c0 = wp.vec3f(0.185, 0.118, 0.082) * (0.62 + 0.62 * g)
        c1 = wp.vec3f(0.330, 0.192, 0.128) * (0.52 + 0.80 * g)
        c2 = wp.vec3f(0.150, 0.108, 0.112) * (0.72 + 0.45 * g)
        c3 = wp.vec3f(0.056, 0.066, 0.096)
        c4 = wp.vec3f(0.022, 0.032, 0.058)
        c = wp.lerp(c0, c1, wp.smoothstep(0.0, 2.6, e))
        c = wp.lerp(c, c2, wp.smoothstep(2.6, 6.4, e))
        c = wp.lerp(c, c3, wp.smoothstep(5.2, 12.5, e))
        c = wp.lerp(c, c4, wp.smoothstep(12.0, 36.0, e))
        # high veil that still holds the light
        p = wp.vec3f(d[0] / d[2] * 7.5, d[1] / d[2] * 7.5, 0.0)
        v = fbm(wp.vec3f(p[0] * 0.045 + fbm(wp.vec3f(p[0] * 0.02, p[1] * 0.03, 1.0), 3) * 1.5, p[1] * 0.16, 7.0), 6)
        v = wp.smoothstep(0.02, 0.52, v) * wp.smoothstep(2.5, 8.0, e)
        c = wp.lerp(
            c,
            wp.lerp(
                wp.vec3f(0.225, 0.150, 0.128) * (0.55 + 0.75 * g),
                wp.vec3f(0.105, 0.105, 0.125),
                wp.smoothstep(8.0, 26.0, e),
            ),
            v * 0.55,
        )
        # low bars of cloud, marched; lit along their lower edges by the light that comes over the horizon
        through = wp.float32(1.0)
        glow = wp.vec3f(0.0, 0.0, 0.0)
        n = 170
        cv = -0.115 - 0.050 * wp.smoothstep(10.0, 26.0, e)
        s0 = 0.95 / d[2]
        s1 = 1.57 / d[2]
        sun = wp.normalize(wp.vec3f(-0.12, 1.0, 0.055))
        ds = (s1 - s0) / float(n)
        r = wp.rand_init(5, t)
        s = s0 + ds * wp.randf(r)
        lim = wp.min(1.0, ds / 0.06)
        for _q in range(n):
            p = d * s
            m = dens(p, cv)
            if m > 0.004:
                thick = wp.float32(0.0)
                for z in range(6):
                    thick += dens(p + sun * (0.05 + 0.11 * float(z) * float(z) * 0.35), cv) * (0.05 + 0.077 * float(z))
                b = wp.exp(-thick * 5.5) * 0.85 + 0.15 * wp.exp(-thick * 1.2)
                far = wp.exp(-s / 26.0)
                low = wp.smoothstep(1.57, 0.95, p[2])
                amb = wp.lerp(wp.vec3f(0.030, 0.035, 0.050), wp.vec3f(0.060, 0.052, 0.056), low)
                lit = wp.lerp(
                    wp.lerp(wp.vec3f(0.460, 0.248, 0.150), wp.vec3f(0.215, 0.150, 0.150), wp.smoothstep(4.0, 12.0, e)),
                    wp.vec3f(0.120, 0.112, 0.135),
                    wp.smoothstep(12.0, 27.0, e),
                ) * (b * (0.42 + 0.95 * g))
                col = amb + lit * (0.30 + 0.70 * low)
                col = wp.lerp(c0 * 1.05, col, far * 0.75 + 0.25)
                x = 1.0 - wp.exp(-m * ds * 46.0 / wp.max(lim, 0.12) * lim)
                glow = glow + col * (through * x)
                through *= 1.0 - x
                if through < 0.015:
                    break
            s += ds
        fade = wp.smoothstep(1.0, 4.2, e)
        through = 1.0 - (1.0 - through) * fade
        glow = glow * fade
        c = c * through + glow
        o[t] = c

    n = SKW * SKH
    o: wp.array[wp.vec3f] = wp.zeros(n, dtype=wp.vec3f, device="cuda:0")
    wp.launch(k, n, [o, SKW, SKH, AZ, E0, E1], device="cuda:0")
    im = cv2.GaussianBlur(o.numpy().reshape(SKH, SKW, 3), (0, 0), 0.8)
    _write(out, {"RGB": np.ascontiguousarray(im[::-1]).astype("f2")})

def sky_file() -> str:
    p = f"{CACHE}/crowd_sky_{version()}.exr"
    if not os.path.exists(p):
        _ = subprocess.run([PY, "-m", "blender.shots.crowd_maps", "--sky", p], check=True)
    return p

def glow_map(ps: F64, h: float = 2.18, ext: float = 256.0, n: int = 512) -> str:
    """light of all lamps that are not real light sources on the ground: irradiance / intensity on a grid of 1 m, for
    an array of positions -> file"""
    k = hashlib.md5(np.asarray(ps, np.float32).tobytes() + f"{ext}".encode()).hexdigest()[:8]
    p = f"{CACHE}/crowd_glow_{version()}_{k}.exr"
    if not os.path.exists(p):
        q = p[:-4] + f"_{os.getpid()}.npy"
        np.save(q, np.asarray(ps, np.float32))
        _ = subprocess.run([PY, "-m", "blender.shots.crowd_maps", "--glow", q, str(ext), str(n), str(h), p], check=True)
        os.remove(q)
    return p

def _glow(points: str, ext: float, n: int, h: float, out: str) -> None:
    ps: F32 = np.load(points)
    g = np.zeros((n, n), np.float64)
    f = n / (2 * ext)
    x = (ps[:, 0] + ext) * f - 0.5
    y = (ps[:, 1] + ext) * f - 0.5
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x - i, y - j
    for a, b, w in ((0, 0, (1 - u) * (1 - v)), (1, 0, u * (1 - v)), (0, 1, (1 - u) * v), (1, 1, u * v)):
        ok = (i + a >= 0) & (i + a < n) & (j + b >= 0) & (j + b < n)
        np.add.at(g, ((j + b)[ok], (i + a)[ok]), w[ok])
    r = np.minimum(np.arange(n), n - np.arange(n)) / f
    xs, ys = np.meshgrid(r, r)
    k = h / (xs * xs + ys * ys + h * h) ** 1.5
    es = np.fft.irfft2(np.fft.rfft2(g) * np.fft.rfft2(k), (n, n))
    _write(out, {"Y": np.maximum(es, 0)[::-1].astype("f4")})

def _main(what: str, *rest: str) -> None:
    if what == "--sky":
        sky(rest[0] if rest else CACHE + "/crowd_sky_test.exr")
    if what == "--flat":
        x0, y0, seed, tracks, out = rest
        flat(float(x0), float(y0), int(seed), np.load(tracks)["W"], out)
    if what == "--glow":
        points, ext, n, h, out = rest
        _glow(points, float(ext), int(n), float(h), out)

if __name__ == "__main__":
    _main(*sys.argv[1:])
