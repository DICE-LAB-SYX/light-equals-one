from __future__ import annotations

from collections.abc import Sequence
import hashlib
import math
import os
from pathlib import Path
import sys
import time
from typing import Final, NamedTuple, final

from common.kinds import F32, F64, Complexes, Floats
from common.paths import ROOT
from common.say import say

import numpy as np

R: Final[str] = ROOT
G: Final[float] = 9.81
NF: Final[int] = 240
FPS: Final[float] = 24.0
# ================ foam and wake: the text between these two marks makes the wave tiles
TILE_A: Final[float] = 300.0
NA: Final[int] = 1024
TILE_B: Final[float] = 31.0
NB: Final[int] = 768
TILE_L: Final[float] = 14.0
NL: Final[int] = 2048
WAKE_L: Final[float] = 150.0
WAKE_W: Final[float] = 75.0
# the flags of the city blow the same way
WIND: Final[tuple[float, float]] = (math.cos(math.radians(24)), math.sin(math.radians(24)))
SUN: Final[tuple[float, float, float]] = (-0.794, -0.422, 0.438)

def _src() -> list[str]:
    # the file knows itself: a change of the code makes new tiles
    return Path(__file__).read_text(encoding="utf-8").split("# ================ foam and wake")

def folder() -> str:
    return f"{R}/cache/ocean_{hashlib.md5(''.join(_src()[1:-1]).encode()).hexdigest()[:8]}"

def extra(name: str) -> str:
    return f"{folder()}/{name}_{hashlib.md5(_src()[-1].encode()).hexdigest()[:6]}.exr"

def exr(path: str, a: Floats) -> None:
    import OpenEXR

    t = path + f".{os.getpid()}.tmp.exr"
    OpenEXR.File(
        {"compression": OpenEXR.ZIPS_COMPRESSION, "type": OpenEXR.scanlineimage},
        {"RGBA": np.ascontiguousarray(a[::-1].astype(np.float16))},
    ).write(t)
    os.replace(t, path)  # row 0 of `a` is y=0: Blender counts rows from the bottom

def grid(n: int, length: float) -> tuple[F64, F64, F64]:
    k = 2 * np.pi / length * np.fft.fftfreq(n) * n
    kx, ky = np.meshgrid(k, k)
    ks = np.hypot(kx, ky)
    ks[0, 0] = 1
    return kx, ky, ks

def spectrum(
    kx: F64,
    ky: F64,
    ks: F64,
    u: float,
    f: float,
    w: tuple[float, float],
    gam: float = 3.3,
    smin: float = 1.0,
    spread: float = 1.0,
) -> F64:
    """JONSWAP in wave-number space, wind u m/s along w, fetch f m"""
    from scipy.special import gammaln

    om = np.sqrt(G * ks)
    op: float = 22 * (G * G / (u * f)) ** (1 / 3)
    al: float = 0.076 * (u * u / (f * G)) ** 0.22
    s = np.where(om <= op, 0.07, 0.09)
    s_all = (
        al
        * G
        * G
        * om**-5.0
        * np.exp(-1.25 * (op / om) ** 4)
        * gam ** np.exp(-((om - op) ** 2) / (2 * s * s * op * op))
    )
    th = np.arctan2(ky, kx) - math.atan2(w[1], w[0])
    cp = G / op
    steep: float = -2.33 - 1.45 * (u / cp - 1.17)
    sp = np.clip(np.where(om < op, 6.97 * (om / op) ** 4.06, 9.77 * (om / op) ** steep) * spread, smin, 40)
    c = np.abs(np.cos(th / 2)) ** (2 * sp)
    nrm = np.exp(gammaln(sp + 1) - gammaln(sp + 0.5)) / (2 * math.sqrt(math.pi))
    return s_all * (G / (2 * om)) / ks * c * nrm

def ss(a: float, b: float, x: float | Floats) -> F64:
    u = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)

class Swell(NamedTuple):
    """waves that come from far away, across those of the wind here; share: of their strength"""

    wind: float
    fetch: float
    way: tuple[float, float]
    share: float

@final
class Tile:
    def __init__(
        self,
        length: float,
        n: int,
        lo: float,
        hi: float,
        u: float,
        f: float,
        seed: int,
        chop: float,
        swell: Swell | None = None,
        gain: float = 1.0,
    ) -> None:
        """lo, hi: shortest and longest wave (m) of this tile, each with a soft edge"""
        self.size: float = length
        self.cells: int = n
        self.chop: float = chop
        kx, ky, k = grid(n, length)
        self.waves_x: F64 = kx
        self.waves_y: F64 = ky
        self.waves: F64 = k
        lam = 2 * np.pi / k
        dk = (2 * np.pi / length) ** 2
        p = spectrum(kx, ky, k, u, f, WIND) * dk / 2
        if swell:
            far = spectrum(kx, ky, k, swell.wind, swell.fetch, swell.way, gam=6.0, smin=12.0, spread=3.0)
            p = p + far * dk / 2 * swell.share
        p *= (
            ss(math.log(lo * 0.82), math.log(lo * 1.22), np.log(lam))
            * (1 - ss(math.log(hi * 0.82), math.log(hi * 1.22), np.log(lam)))
            * gain
        )
        p[0, 0] = 0
        r = np.random.default_rng(seed)
        self.h0: Complexes = (r.normal(size=(n, n)) + 1j * r.normal(size=(n, n))) / math.sqrt(2) * np.sqrt(p)
        self.hm: Complexes = np.conj(np.roll(self.h0[::-1, ::-1], (1, 1), (0, 1)))
        d = 2 * np.pi / (NF / FPS)
        self.om: F64 = np.maximum(np.round(np.sqrt(G * k) / d), 1) * d

    def two(self, a: Complexes, b: Complexes) -> tuple[F64, F64]:
        """two real fields out of one transform"""
        from scipy import fft

        z = fft.ifft2(a + 1j * b, workers=8) * self.cells * self.cells
        return z.real, z.imag

    def at(self, f: int) -> tuple[F64, F64, F64, F64]:
        """height, shift in x and y, and how far the surface is folded up (below 0: over itself)"""
        t = f / FPS
        e = np.exp(-1j * self.om * t)
        h = self.h0 * e + self.hm * np.conj(e)
        dx = 1j * self.waves_x / self.waves * h * self.chop
        dy = 1j * self.waves_y / self.waves * h * self.chop
        z, x = self.two(h, dx)
        y, jx = self.two(dy, 1j * self.waves_x * dx)
        jy, jq = self.two(1j * self.waves_y * dy, 1j * self.waves_x * dy)
        return z, x, y, (1 + jx) * (1 + jy) - jq * jq

    def euler(self, xs: F64, ys: F64, fields: Sequence[F64], n: int = 5) -> list[F32]:
        """the same water seen from fixed places: a + D(a) = x solved by iteration"""
        from cv2 import INTER_CUBIC, INTER_LINEAR, remap

        g = np.arange(self.cells, dtype="f4")
        gx, gy = np.meshgrid(g, g)
        k = self.cells / self.size
        p = 8

        def pad(a: F64) -> F32:
            return np.pad(a.astype("f4"), p, "wrap")

        xp, yp = pad(xs * k), pad(ys * k)
        ax, ay = gx.copy(), gy.copy()

        def w(a: F32) -> F32:
            return (np.mod(a, self.cells) + p).astype("f4")

        for _i in range(n):
            ax, ay = (
                gx - remap(xp, w(ax), w(ay), INTER_LINEAR),
                gy - remap(yp, w(ax), w(ay), INTER_LINEAR),
            )
        return [remap(pad(q), w(ax), w(ay), INTER_CUBIC) for q in fields]

    def slope(self, z: Floats, cut: float = 0.0) -> tuple[F64, F64]:
        from scipy import fft

        h = fft.fft2(z, workers=8)
        h = h * np.exp(-((self.waves * cut) ** 2)) if cut else h
        return self.two(1j * self.waves_x * h / self.cells**2, 1j * self.waves_y * h / self.cells**2)

def tile_a(d: str) -> None:
    from scipy.ndimage import gaussian_filter

    ts = Tile(
        length=TILE_A,
        n=NA,
        lo=5.0,
        hi=400.0,
        u=8.2,
        f=45e3,
        seed=3,
        chop=1.25,
        swell=Swell(9.0, 60e3, (math.cos(math.radians(112)), math.sin(math.radians(112))), 0.16),
    )
    js = np.concatenate([ts.at(f)[3][::4, ::4].ravel() for f in range(0, NF, 17)])
    j0, j1 = np.percentile(js, [1.1, 0.02])
    say("A: J0", round(float(j0), 3), "min", round(float(j1), 3))
    fo = np.zeros((NA, NA))
    dec = math.exp(-1 / FPS / 2.6)
    t = time.time()
    for i in range(-110, NF):  # the first 110 frames only fill the memory of the foam, so that the loop closes
        z, x, y, j = ts.at(i % NF)
        src = np.clip((j0 - j) / (j0 - j1), 0, 1) ** 0.6
        fo = np.minimum(gaussian_filter(fo, 0.55, mode="wrap") * dec + src * 0.42, 1.0)
        if i < 0:
            continue
        ze, fe = ts.euler(x, y, (z, fo))
        sx, sy = ts.slope(ze, 0.10)
        exr(f"{d}/a_{i:03d}.exr", np.stack([sx, sy, ze, np.clip(fe, 0, 1)], -1))
        if i % 60 == 0:
            say(
                "A",
                i,
                "Hs",
                round(4 * ze.std(), 2),
                "slope rms",
                round(float(np.hypot(sx, sy).std()), 3),
                "foam",
                round(float((fe > 0.3).mean()), 4),
                round(time.time() - t, 1),
                "s",
            )

def tile_b(d: str) -> None:
    import cv2
    from scipy.ndimage import gaussian_filter

    ts = Tile(TILE_B, NB, 0.15, 5.0, 6.6, 9e3, 7, 0.95, gain=1.25)
    s = np.array(SUN) / np.linalg.norm(SUN)
    t = time.time()
    m = NB * 2
    k = m / TILE_B

    def up(a: F64) -> F32:
        big = cv2.resize(np.pad(a.astype("f4"), 1, "wrap"), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        return big[2:-2, 2:-2]

    for i in range(NF):
        z, x, y, _j = ts.at(i)
        (ze,) = ts.euler(x, y, (z,))
        sx, sy = ts.slope(ze, 0.012)
        lx, ly = ts.slope(ze, 0.075)
        # caustics: sun rays bent at the surface, counted on a floor 2.6 m below
        ax, ay = up(lx), up(ly)
        n = np.stack([-ax, -ay, np.ones_like(ax)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        c = np.maximum((n * s).sum(-1), 0.02)
        e = 1 / 1.333
        c2 = np.sqrt(1 - e * e * (1 - c * c))
        r = -e * s + (e * c - c2)[..., None] * n
        dep = 2.6
        g = np.arange(m)
        gx, gy = np.meshgrid(g, g)
        px = gx + r[..., 0] / -r[..., 2] * dep * k
        py = gy + r[..., 1] / -r[..., 2] * dep * k
        x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
        u, v = px - x0, py - y0
        cs = np.zeros(m * m)
        for a, b, w in ((0, 0, (1 - u) * (1 - v)), (1, 0, u * (1 - v)), (0, 1, (1 - u) * v), (1, 1, u * v)):
            cs += np.bincount((((y0 + b) % m) * m + (x0 + a) % m).ravel(), (w * c).ravel(), m * m)
        cs = gaussian_filter(cs.reshape(m, m), 1.0, mode="wrap")
        cs = cs.reshape(NB, 2, NB, 2).mean((1, 3))
        cs /= cs.mean()
        exr(f"{d}/b_{i:03d}.exr", np.stack([sx, sy, ze, np.clip(cs, 0, 8) / 4], -1))
        if i % 60 == 0:
            say(
                "B",
                i,
                "Hs",
                round(4 * ze.std(), 3),
                "slope rms",
                round(float(np.hypot(sx, sy).std()), 3),
                "caustic max",
                round(float(cs.max()), 1),
                round(time.time() - t, 1),
                "s",
            )

# ================ foam and wake
def pnoise(n: int, cells: int, seed: int, octaves: int = 3) -> F64:
    """periodic smooth noise, about -1..1"""
    r = np.random.default_rng(seed)
    k = np.fft.fftfreq(n) * n
    kx, ky = np.meshgrid(k, k)
    ks = np.hypot(kx, ky)
    a = np.zeros((n, n))
    for o in range(octaves):
        c = cells * 2**o
        a += np.exp(-(((ks - c) / (c * 0.45)) ** 2)) * 0.55**o / c
    z = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * a).real
    return z / np.abs(z).std() / 2.2

def net(n: int, cells: int, seed: int, warp: float = 0.0, wc: int = 3) -> F64:
    """distance to the border of the nearest cell (0 on the thread), cells per tile side, bent by noise, periodic"""
    from scipy.spatial import cKDTree

    r = np.random.default_rng(seed)
    g = (
        np.stack(np.meshgrid(np.arange(cells), np.arange(cells)), -1).reshape(-1, 2) + r.random((cells * cells, 2))
    ) / cells
    x = (np.arange(n) + 0.5) / n
    xs = np.stack(np.meshgrid(x, x), -1)
    xs = xs + np.stack([pnoise(n, wc, seed + 1), pnoise(n, wc, seed + 2)], -1) * warp / cells
    d, _ = cKDTree(np.mod(g, 1), boxsize=1).query(np.mod(xs, 1).reshape(-1, 2), k=2, workers=8)
    return ((d[:, 1] - d[:, 0]) * cells).reshape(n, n)

def equal(a: F64) -> F64:
    """the same pattern with every grey equally often"""
    o = np.argsort(a.ravel(), kind="stable")
    q = np.empty(a.size)
    q[o] = np.linspace(0, 1, a.size)
    return q.reshape(a.shape)

def lace() -> None:
    c = equal(
        net(NL, 10, 11, 0.42, 4) * 0.60
        + net(NL, 27, 21, 0.40, 11) * 0.30
        + net(NL, 80, 31, 0.35, 30) * 0.13
        + pnoise(NL, 6, 41) * 0.09
    )
    f = equal(net(NL, 44, 51, 0.42, 16) * 0.60 + net(NL, 120, 61, 0.40, 40) * 0.32 + pnoise(NL, 20, 71) * 0.08)
    exr(extra("lace"), np.stack([c, f, equal(pnoise(NL, 6, 81, 5)), np.ones_like(c)], -1))
    say("lace")

def wake(u: float = 4.6, length: float = 9.0, bs: float = 2.6) -> None:
    import cv2

    n1, n2 = 4096, 2048
    ds = 0.125
    kx = 2 * np.pi * np.fft.fftfreq(n1, ds)
    ky = 2 * np.pi * np.fft.fftfreq(n2, ds)
    kxs, kys = np.meshgrid(kx, ky)
    ks = np.hypot(kxs, kys)
    ks[0, 0] = 1
    x = (np.arange(n1) - n1 // 2) * ds
    y = (np.arange(n2) - n2 // 2) * ds
    xs, ys = np.meshgrid(x, y)

    def g(x0: float, a: float, b: float) -> F64:
        return np.exp(-(((xs - x0) / a) ** 2) - (ys / b) ** 2)

    p = (
        g(length * 0.42, 1.3, 0.55 * bs)
        - 0.75 * g(-length * 0.40, 1.5, 0.6 * bs)
        + 0.12 * g(0, length * 0.45, 0.5 * bs)
    )
    pk = np.fft.fft2(np.fft.ifftshift(p))
    a = kxs * u
    hs = -ks * pk / (G * ks - a * a - 1j * 0.16 * a)  # the boat runs towards +x; the damping puts the waves behind it
    sx = np.fft.fftshift(np.fft.ifft2(1j * kxs * hs).real)
    sy = np.fft.fftshift(np.fft.ifft2(1j * kys * hs).real)
    h = np.fft.fftshift(np.fft.ifft2(hs).real)
    k = 0.30 / np.percentile(np.abs(np.hypot(sx, sy)[:, n1 // 2 - 600 : n1 // 2]), 99.5)
    sx, sy, h = sx * k, sy * k, h * k
    i1 = n1 // 2 + int(12 / ds)
    i0 = i1 - int(WAKE_L / ds)
    j0 = n2 // 2 - int(WAKE_W / 2 / ds)

    part = np.s_[j0 : j0 + int(WAKE_W / ds), i0:i1]
    xs, ys, sx, sy, h = xs[part], ys[part], sx[part], sy[part], h[part]
    s = np.maximum(-xs - length * 0.42, 0)
    w = 0.9 + 0.34 * np.sqrt(s * 1.6) + 0.012 * s
    wob = 0.35 * np.sin(s * 0.21 + 1) + 0.2 * np.sin(s * 0.47)
    foam = (
        np.exp(-(((ys + wob * ss(4, 30, s)) / w) ** 4))
        * np.exp(-s / 34.0)
        * ss(0, 0.8, -xs - length * 0.40)
        * (0.95 - 0.35 * np.exp(-((ys / (w * 0.45)) ** 2)) * ss(3, 20, s))
    )
    arm = (
        np.clip((h / np.percentile(np.abs(h), 99.7) - 0.35) * 1.3, 0, 1)
        * np.exp(-np.maximum(length * 0.5 - xs, 0) / 26.0)
        * ss(-1, 1, length * 0.55 - xs)
    )
    foam = np.maximum(
        foam,
        0.95
        * np.exp(
            -(((np.abs(ys) - bs * 0.42 * np.sqrt(np.clip(1 - (xs / (length * 0.52)) ** 2, 0, 1)) - 0.15) / 0.32) ** 2)
        )
        * (np.abs(xs) < length * 0.52)
        * ss(-length * 0.6, length * 0.4, xs),
    )
    e = ss(0, 8, xs - xs.min()) * ss(0, 9, WAKE_W / 2 - np.abs(ys))
    o = np.stack([sx * e, sy * e, foam * e, arm * e], -1)
    exr(extra("wake"), cv2.resize(o.astype("f4"), (1536, 768), interpolation=cv2.INTER_AREA))
    say("wake")

def main(force: bool = False) -> str:
    d = folder()
    done = extra("lace")[:-4] + ".done"
    if os.path.exists(done) and not force:
        return d
    os.makedirs(d, exist_ok=True)
    t = time.time()
    lace()
    wake()
    if not os.path.exists(d + "/tiles") or force:
        tile_b(d)
        tile_a(d)
        _ = Path(d, "tiles").write_text("ok")
    _ = Path(done).write_text(f"{time.time() - t:.0f} s")
    say("OCEAN", d, round(time.time() - t), "s")
    return d

if __name__ == "__main__":
    _ = main("--force" in sys.argv)
