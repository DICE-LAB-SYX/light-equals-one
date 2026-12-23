from __future__ import annotations

import hashlib
import importlib.util
import inspect
import math
import os
import struct
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Final

from blender.shots.once import once
from common.kinds import F32, F64
from common.paths import ROOT
from common.say import say

import numpy as np

if TYPE_CHECKING:
    from PIL import Image

D: Final[str] = ROOT + "/blender/shots/_cache/cathedral"
BW: Final[float] = 4.6
BL: Final[float] = 20.0
# threads of the coarse cloth, across and down
NX: Final[int] = 13
NZ: Final[int] = 50

def _length(d: F64) -> F64:
    return np.sqrt((d * d).sum(-1, keepdims=True)) + 1e-9

def _slopes(x: F64) -> tuple[F64, F64]:
    """how the cloth runs across and down at every point"""
    return np.gradient(x, axis=1), np.gradient(x, axis=0)

def simulate(seed: int = 0, frames: int = 420, drop: int = 15) -> F32:
    nx, nz = NX, NZ
    rng = np.random.default_rng(seed)
    sub = 12
    dt = 1 / 24 / sub
    dz = BL / (nz - 1)
    dx = BW / (nx - 1)
    xs = np.zeros((nz, nx, 3))
    xs[..., 0] = np.linspace(-BW / 2, BW / 2, nx)
    j = np.arange(nz)[:, None]
    xs[..., 1] = np.where(j % 2, 0.16, -0.16) * (j > 0)
    xs[..., 2] = -0.015 * j
    vs = np.zeros_like(xs)
    w = np.ones((nz, nx, 1))
    w[0] = 0
    w[-1] *= 0.30
    w[-2] *= 0.7
    pin = xs[0].copy()
    g0 = 2 * BL / ((drop / 24.0) ** 2) * 1.13
    ph = rng.random(8) * 6.28
    out = np.zeros((frames, nz * nx, 3), np.float32)
    u = np.linspace(-1, 1, nx)[None, :]
    z = np.linspace(0, 1, nz)[:, None]

    def solve(a: F64, b: F64, rest: float, wa: F64, wb: F64, k: float = 1.0, only_long: bool = False) -> None:
        d = b - a
        ls = _length(d)
        c = (ls - rest) / ls
        if only_long:
            c = np.maximum(c, 0)
        c = c * k / (wa + wb + 1e-9)
        a += d * c * wa
        b -= d * c * wb

    for f in range(frames):
        out[f] = xs.reshape(-1, 3)
        for q in range(sub):
            ts = f + q / sub
            t = ts / 24.0
            hang = ts >= drop
            h = min(1, max(0, (ts - drop) / 10))
            g = g0 if not hang else 24.0 + (g0 - 24.0) * math.exp(-(ts - drop) / 2.5)
            du, dv = _slopes(xs)
            n = np.cross(du, dv)
            n /= _length(n)
            gust = 2.5 + 1.2 * math.sin(t * 1.5 + ph[0]) + 0.9 * math.sin(t * 2.9 + ph[1])
            wave = (
                3.4 * np.sin(z * 6.8 - t * 5.2 + u * 0.8 + ph[2]) * (0.3 + z)
                + 2.2 * np.sin(z * 12.5 - t * 8.6 - u * 1.5 + ph[3])
                + 1.6 * np.sin(u * 2.4 + t * 3.3 + z * 4 + ph[4])
            )
            a = (
                np.stack(
                    [
                        0.9 * np.sin(t * 1.3 + z * 3 + ph[5]) + 0 * u,
                        -(gust + wave) * (0.12 + 0.88 * h),
                        0 * u + 0 * z,
                    ],
                    -1,
                )
                - vs
            )
            an = (a * n).sum(-1, keepdims=True)
            vs += dt * (
                np.array([0, 0, -g])
                + n * np.clip(an * (3.0 if hang else 0.6), -60, 60) * 0.62
                + a * (0.25 if hang else 0.05)
            )
            vs[0] = 0
            if f == drop and q == 0:
                vs[..., 1] += (-13.0 * np.sin(np.pi * z * 1.6) * z) * (1 + 0.25 * u)  # the whip runs up the cloth
            p = xs.copy()
            xs = xs + vs * dt
            xs[0] = pin
            for _it in range(4):
                for o in (0, 1):
                    solve(xs[o:-1:2], xs[o + 1 :: 2], dz, w[o:-1:2], w[o + 1 :: 2], only_long=not hang)
                for o in (0, 1):
                    solve(xs[:, o:-1:2], xs[:, o + 1 :: 2], dx, w[:, o:-1:2], w[:, o + 1 :: 2])
                dg = math.hypot(dx, dz)
                solve(xs[:-1, :-1], xs[1:, 1:], dg, w[:-1, :-1], w[1:, 1:], 0.12, only_long=not hang)
                solve(xs[:-1, 1:], xs[1:, :-1], dg, w[:-1, 1:], w[1:, :-1], 0.12, only_long=not hang)
                if hang:
                    for o in range(4):  # bending: only pushes apart, four colours so that no point is moved twice
                        for ax, rest, k in ((0, 2 * dz, 0.03), (1, 2 * dx, 0.16)):
                            y_: F64 = xs if ax == 0 else xs.swapaxes(0, 1)
                            w_: F64 = w if ax == 0 else w.swapaxes(0, 1)
                            n_ = len(y_)
                            a_ = np.arange(o, n_ - 2, 4)
                            above: F64 = y_[a_]
                            below: F64 = y_[a_ + 2]
                            wa: F64 = w_[a_]
                            wb: F64 = w_[a_ + 2]
                            d = below - above
                            ls = _length(d)
                            c = np.minimum(0, (ls - rest) / ls) * k / (wa + wb + 1e-9)
                            y_[a_] = above + d * c * wa
                            y_[a_ + 2] = below - d * c * wb
            for i in range(1, nz):
                d: F64 = xs[i] - xs[i - 1]
                ls = _length(d)
                xs[i] = xs[i - 1] + d * np.minimum(1, dz * 1.003 / ls)
            vs = (xs - p) / dt * (0.9975 if hang else 1.0)
            m = np.sqrt((vs * vs).sum(-1, keepdims=True))
            vs *= np.minimum(1, (26.0 if ts > drop + 5 else 120.0) / (m + 1e-9))
    return out

# ----------------------------------------------------------------
# folds: the fall and the flight stay those of simulate(); a cloth of nine times as many points hangs loosely on it and
# has to put its extra width somewhere
NXB: Final[int] = 37
NZB: Final[int] = 141

def simulate_fine(seed: int = 0, frames: int = 420, drop: int = 15) -> F32:
    """wrinkle mesh (after Mueller and Chentanez): every point stays near the coarse cloth, threads keep their length,
    bending is resisted. The cloth is a tenth wider than the coarse one and gathered on the rod, so real folds run
    down from it. numba, venv only"""
    import numba as nb
    from scipy.interpolate import CubicSpline

    nx, nz, slack = NXB, NZB, 1.10
    cs = simulate(seed, frames, drop).reshape(frames, NZ, NX, 3).astype(float)
    rng = np.random.default_rng(seed + 50)
    ph = rng.random(8) * 6.28
    u = np.linspace(-1, 1, nx)
    v = np.linspace(0, 1, nz)
    dz = BL / (nz - 1)
    dx = BW / (nx - 1) * slack
    pl = 6.4 + rng.random() * 1.2
    a = 0.13 * (1 + 0.4 * np.sin(u * 3.1 + ph[0]))
    y0 = a * np.sin(np.pi * pl * u + 0.7 * np.sin(u * 2.3 + ph[1]) + ph[2])
    reach = np.interp(v, [0, 0.06, 0.35, 0.8, 1.0], [0.135, 0.19, 0.21, 0.24, 0.26])
    out = np.zeros((frames, nz * nx, 3), np.float32)

    @nb.njit(fastmath=True)
    def relax(x: F64, g: F64, reach: F64, dx: float, dz: float, it: int, free: bool) -> None:
        nz, nx = x.shape[0], x.shape[1]
        dg = math.hypot(dx, dz)

        def pull(j: int, i: int, q: int, p: int, rest: float, k: float, mode: int) -> None:
            wa = 0.0 if j == 0 else 1.0
            wb = 0.0 if q == 0 else 1.0
            if wa + wb == 0:
                return
            d0 = x[q, p, 0] - x[j, i, 0]
            d1 = x[q, p, 1] - x[j, i, 1]
            d2 = x[q, p, 2] - x[j, i, 2]
            ls = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2) + 1e-9
            c = (ls - rest) / ls
            if mode == 1 and c < 0:
                return
            if mode == 2 and c > 0:
                return
            c = c * k / (wa + wb)
            x[j, i, 0] += d0 * c * wa
            x[j, i, 1] += d1 * c * wa
            x[j, i, 2] += d2 * c * wa
            x[q, p, 0] -= d0 * c * wb
            x[q, p, 1] -= d1 * c * wb
            x[q, p, 2] -= d2 * c * wb

        for _ in range(it):
            for j in range(nz):
                for i in range(nx):
                    if j + 1 < nz:
                        pull(j, i, j + 1, i, dz, 0.9, 1 if not free else 0)
                    if i + 1 < nx:
                        pull(j, i, j, i + 1, dx, 0.9, 0)
                    if j + 1 < nz and i + 1 < nx:
                        pull(j, i, j + 1, i + 1, dg, 0.12, 1)
                        pull(j, i + 1, j + 1, i, dg, 0.12, 1)
                    if i + 2 < nx:
                        pull(j, i, j, i + 2, 2 * dx, 0.14, 2)
                    if i + 3 < nx:
                        pull(j, i, j, i + 3, 3 * dx, 0.05, 2)
                    if j + 2 < nz:
                        pull(j, i, j + 2, i, 2 * dz, 0.35, 2)
                    if j + 5 < nz:
                        pull(j, i, j + 5, i, 5 * dz, 0.20, 2)
            for j in range(1, nz):
                for i in range(nx):
                    d0 = x[j, i, 0] - g[j, i, 0]
                    d1 = x[j, i, 1] - g[j, i, 1]
                    d2 = x[j, i, 2] - g[j, i, 2]
                    ls = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
                    if ls > reach[j]:
                        c = reach[j] / ls
                        x[j, i, 0] = g[j, i, 0] + d0 * c
                        x[j, i, 1] = g[j, i, 1] + d1 * c
                        x[j, i, 2] = g[j, i, 2] + d2 * c

    def frame_of(g: F64) -> tuple[F64, F64, F64]:
        du, dv = _slopes(g)
        n = np.cross(du, dv)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        t = du / (np.linalg.norm(du, axis=-1, keepdims=True) + 1e-9)
        return t, n, np.cross(n, t)

    cu, cv = np.linspace(-1, 1, NX), np.linspace(0, 1, NZ)
    off = np.zeros((nz, nx, 3))
    off[..., 1] = y0[None] * np.exp(-v * 2.2)[:, None]
    for f in range(frames):
        g: F64 = CubicSpline(cu, CubicSpline(cv, cs[f], axis=0)(v), axis=1)(u)
        t, n, b = frame_of(g)
        hang = f >= drop - 1
        k = min(1.0, max(0.25, (f - drop + 9) / 8.0))
        x = g + t * off[..., :1] + n * off[..., 1:2] + b * off[..., 2:]
        x[0] = g[0]
        x[0, :, 1] += y0
        relax(x, g, reach * k, dx, dz, 34 if f else 80, hang)
        d = x - g
        o = np.stack([(d * q).sum(-1) for q in (t, n, b)], -1)
        off = o if f == 0 else off * 0.35 + o * 0.65
        x = g + t * off[..., :1] + n * off[..., 1:2] + b * off[..., 2:]
        x[0] = g[0]
        x[0, :, 1] += y0
        out[f] = x.reshape(-1, 3)
    return out

def _write(p: str, points: F32) -> None:
    """a point cache for Blender: every point of every frame"""
    with open(p + ".tmp", "wb") as f:
        _ = f.write(b"POINTCACHE2\0" + struct.pack("<iiffi", 1, points.shape[1], 0.0, 1.0, len(points)))
        _ = f.write(points.astype("<f4").tobytes())
    os.replace(p + ".tmp", p)

def banner_cache(seed: int = 0, frames: int = 420, drop: int = 15) -> str:
    source = inspect.getsource(simulate) + inspect.getsource(simulate_fine)
    h = hashlib.md5(source.encode()).hexdigest()[:6]
    os.makedirs(D, exist_ok=True)
    p = f"{D}/banner_f{h}_{seed}_{frames}.pc2"
    if not os.path.exists(p) and importlib.util.find_spec("numba") is None:
        # Blender has no numba: the venv does it (and holds the lock itself)
        python = ROOT + "/.venv/Scripts/python.exe"
        asked = [str(seed), str(frames), str(drop)]
        _ = subprocess.run([python, "-m", "blender.shots.banner_cloth", "--sim", *asked], check=True)
        return p
    with once(p):
        if not os.path.exists(p):
            _write(p, simulate_fine(seed, frames, drop))
    return p

# sample at which the thrown cloth is taut, its points across and down, its length
SNAP: Final[float] = 6.0
NXS: Final[int] = 41
NZS: Final[int] = 57
BLS: Final[float] = 6.4

def snap(punch: float = 1.0) -> F32:
    """a finer piece of banner thrown open, drawn as waves on a cloth that cannot stretch (heights and widths follow
    from the arc length). taut at sample SNAP: before it deep folds fall open, faster and faster;
    after it one shock runs up through the emblem, cross ripples answer, a slow breath stays"""
    frames, nx, nz = 44, NXS, NZS
    u = np.linspace(-1, 1, nx)[None, :]
    zs = np.linspace(0, 1, nz)[:, None]
    dz = BLS / (nz - 1)
    dx = BW / (nx - 1)
    out = np.zeros((frames, nz * nx, 3), np.float32)
    for f in range(frames):
        t = f - SNAP
        o = min(1.0, max(0.0, (t + 6) / 6.0)) ** 3.0
        pin = np.minimum(1, zs * 7)
        if t < 0:
            y = (1 - o) * (
                0.62 * np.sin(2 * np.pi * (2.55 * zs + 0.10 * u) + 0.6)
                + 0.16 * np.sin(2 * np.pi * (1.1 * u - 1.7 * zs))
            ) * pin + o * 0.20 * np.sin(2 * np.pi * 2.55 * zs + 0.6) * pin
        else:
            front = 1.15 - t * 0.135
            sh = np.exp(-(((zs + 0.05 * u - front) / 0.13) ** 2))
            wake = np.exp(-np.maximum(0, (zs - front)) / 0.35) * (zs > front)
            q = math.exp(-t / 7.0)
            y = (
                punch
                * (
                    -0.80 * q * sh
                    + 0.34 * q * wake * np.sin(2 * np.pi * (3.1 * (zs - front)))
                    + 0.20
                    * math.exp(-t / 9.0)
                    * np.sin(2 * np.pi * (1.25 * u + 0.9 * zs) - t * 0.95)
                    * (0.3 + 0.7 * zs)
                    + 0.10 * np.sin(2 * np.pi * (0.6 * u - 1.2 * zs) + t * 0.33 + 1.0)
                    + (1 - min(1, t / 2.0)) * 0.20 * np.sin(2 * np.pi * 2.55 * zs + 0.6)
                )
                * pin
            )
        dy = np.diff(y, axis=0)
        z = np.zeros((nz, nx))
        z[1:] = -np.cumsum(np.sqrt(np.maximum(dz * dz - dy * dy, (0.10 * dz) ** 2)), 0)
        dw = np.diff(y, axis=1)
        w = np.sqrt(np.maximum(dx * dx - dw * dw, (0.3 * dx) ** 2))
        x = np.concatenate([np.zeros((nz, 1)), np.cumsum(w, 1)], 1)
        x -= x[:, -1:] / 2
        k = np.array([1, 4, 6, 4, 1.0]) / 16
        z = np.stack([np.convolve(np.pad(row, 2, mode="edge"), k, "valid") for row in z])
        out[f] = np.stack([x, y, z], -1).reshape(-1, 3)
    return out

def snap_cache(punch: float = 1.0) -> str:
    h = hashlib.md5(f"{punch} {inspect.getsource(snap)}".encode()).hexdigest()[:8]
    p = f"{D}/snap_{h}.pc2"
    with once(p):
        if not os.path.exists(p):
            _write(p, snap(punch))
    return p

def drawn(q: F32, f: int) -> Image.Image:
    """one moment of the coarse cloth, seen from the side"""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (170, 420), (18, 16, 20))
    d = ImageDraw.Draw(im)
    x = q[f].reshape(NZ, NX, 3)
    a = math.radians(35)

    def pr(j: int, i: int) -> tuple[float, float]:
        p = x[j, i]
        return 60 + (p[0] * math.cos(a) - p[1] * math.sin(a)) * 14, 30 - p[2] * 17

    for j in range(NZ - 1):
        for i in range(NX - 1):
            right: F32 = x[j, i + 1] - x[j, i]
            down: F32 = x[j + 1, i] - x[j, i]
            n = np.cross(right, down)
            n /= np.linalg.norm(n) + 1e-9
            s = int(60 + 180 * abs(n[1] * 0.7 + n[0] * 0.6))
            d.polygon([pr(j, i), pr(j, i + 1), pr(j + 1, i + 1), pr(j + 1, i)], fill=(s, int(s * 0.5), int(s * 0.25)))
    d.text((4, 4), f"{f} z{x[-1, :, 2].mean():.1f} y{x[-1, :, 1].mean():.1f}", fill=(255, 255, 255))
    return im

def preview() -> None:
    from PIL import Image

    t = time.time()
    o = [simulate(s, 260) for s in (0, 1)]
    say("sim", round(time.time() - t, 1), "s for 2")
    moments = (0, 5, 9, 12, 15, 17, 20, 26, 40, 80, 120, 160, 200, 255)
    sheet = Image.new("RGB", (170 * 14, 840))
    for j, q in enumerate(o):
        for i, f in enumerate(moments):
            sheet.paste(drawn(q, f), (i * 170, j * 420))
    sheet.save(ROOT + "/shots/_prev/S07/wip/cloth.png")

def main() -> None:
    if "--sim" not in sys.argv:
        preview()
        return
    seed, frames, drop = map(int, sys.argv[sys.argv.index("--sim") + 1 :][:3])
    t = time.time()
    say("CLOTH", banner_cache(seed, frames, drop), round(time.time() - t, 1), "s")

if __name__ == "__main__":
    main()
