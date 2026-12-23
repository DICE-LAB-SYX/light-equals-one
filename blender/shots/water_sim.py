from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Final, final

from common.kinds import F32, F64, U8
from common.say import say

from numba import njit, prange
import numpy as np

X0: Final[float] = -56.0
X1: Final[float] = 56.0
Y0: Final[float] = 18.0
Y1: Final[float] = 232.0
DX: Final[float] = 0.16
NX: Final[int] = round((X1 - X0) / DX)
NY: Final[int] = round((Y1 - Y0) / DX)

@final
@dataclass(slots=True, frozen=True)
class Plan:
    """What is to be simulated, as water_fx.simulate writes it down: first and last frame that are kept, what hits the
    water (frame, x, y, radius, strength), what stands in it from a frame on (x, y, half width, frame), the lane that
    stays calm (its middle, its width)."""

    f0: int
    f1: int
    ev: list[list[float]]
    solid: list[list[float]]
    calm: tuple[float, float] = (0.0, 3.4)

@njit(parallel=True, fastmath=True, cache=True)
def step(h: F32, v: F32, sol: U8, damp: F32, dt: float, c2: float) -> None:
    ny, nx = h.shape
    for j in prange(1, ny - 1):
        for i in range(1, nx - 1):
            if sol[j, i]:
                continue
            q = h[j, i]
            a = h[j, i - 1] if not sol[j, i - 1] else q
            b = h[j, i + 1] if not sol[j, i + 1] else q
            c = h[j - 1, i] if not sol[j - 1, i] else q
            d = h[j + 1, i] if not sol[j + 1, i] else q
            v[j, i] += dt * (c2 * (a + b + c + d - 4 * q) - damp[j, i] * v[j, i])
    for j in prange(1, ny - 1):
        for i in range(1, nx - 1):
            if not sol[j, i]:
                h[j, i] += dt * v[j, i]

@njit(parallel=True, fastmath=True, cache=True)
def push(v: F32, ex: F64, ey: F64, er: F64, amp: F64, dx: float, x0: float, y0: float) -> None:
    ny, nx = v.shape
    for j in prange(ny):
        y = y0 + (j + 0.5) * dx
        for k in range(len(ex)):
            if abs(y - ey[k]) > er[k] + 5:
                continue
            for i in range(max(0, int((ex[k] - er[k] - 5 - x0) / dx)), min(nx, int((ex[k] + er[k] + 5 - x0) / dx))):
                x = x0 + (i + 0.5) * dx
                r = math.sqrt((x - ex[k]) ** 2 + (y - ey[k]) ** 2) - er[k] - 0.5
                v[j, i] += amp[k] * math.exp(-((r / 0.75) ** 2))

@njit(parallel=True, fastmath=True, cache=True)
def foam(fs: F32, ex: F64, ey: F64, er: F64, age: F64, st: F64, seed: F64, dx: float, x0: float, y0: float) -> None:
    ny, nx = fs.shape
    for j in prange(ny):
        y = y0 + (j + 0.5) * dx
        for i in range(nx):
            x = x0 + (i + 0.5) * dx
            s = 0.0
            for k in range(len(ex)):
                dxk = x - ex[k]
                dyk = y - ey[k]
                r = math.sqrt(dxk * dxk + dyk * dyk)
                if r > 30:
                    continue
                a = math.atan2(dyk, dxk)
                t = age[k]
                wob = (
                    0.55 * math.sin(a * 3 + seed[k])
                    + 0.35 * math.sin(a * 7 + seed[k] * 2.3)
                    + 0.22 * math.sin(a * 13 - seed[k] * 1.7)
                )
                rs = er[k] + 0.6 + (9.5 + 1.8 * wob) * st[k] * (1 - math.exp(-t / 11.0))
                w = 0.45 + t * 0.030
                g = math.exp(-(((r - rs) / w) ** 2)) * math.exp(-t / 26.0)
                lace = (
                    0.85
                    * math.exp(-t / 19.0)
                    * (1 / (1 + math.exp((r - rs) / 0.5)))
                    * (1 / (1 + math.exp((er[k] - r) / 0.2)))
                )
                q = min(1.0, max(g, lace * 0.62) * min(1.0, t / 1.5 + 0.3) * min(1.0, st[k] + 0.25))
                s = max(s, q) + 0.22 * min(s, q)  # rings stay rings where they cross
            fs[j, i] = min(1.6, s)

@njit(parallel=True, fastmath=True, cache=True)
def advect(
    ms: F32,
    ns: F32,
    ex: F64,
    ey: F64,
    er: F64,
    age: F64,
    st: F64,
    dx: float,
    x0: float,
    y0: float,
    dt: float,
    base: F32,
) -> None:
    ny, nx = ms.shape
    for j in prange(ny):
        y = y0 + (j + 0.5) * dx
        for i in range(nx):
            x = x0 + (i + 0.5) * dx
            ux = 0.0
            uy = -1.3
            src = 0.0
            for k in range(len(ex)):
                a = x - ex[k]
                b = y - ey[k]
                r = math.sqrt(a * a + b * b) + 1e-3
                t = age[k]
                if r > 40 or t < 0:
                    continue
                front = er[k] + 17 * st[k] * (1 - math.exp(-t / 9.0))
                u = (
                    st[k]
                    * 30.0
                    * math.exp(-t / 7.0)
                    * math.exp(-(((r - front) / 6.0) ** 2) if r > front else 0.0)
                    * min(1.0, r / 3.0)
                )
                ux += a / r * u
                uy += b / r * u
                if t < 9:
                    src += st[k] * 5.5 * math.exp(-(((r - er[k] - 1.5) / 1.8) ** 2)) * math.exp(-t / 3.0)
            px = (x - ux * dt - x0) / dx - 0.5
            py = (y - uy * dt - y0) / dx - 0.5
            i0 = math.floor(px)
            j0 = math.floor(py)
            fx = px - i0
            fy = py - j0
            i0 = min(max(i0, 0), nx - 2)
            j0 = min(max(j0, 0), ny - 2)
            q = (ms[j0, i0] * (1 - fx) + ms[j0, i0 + 1] * fx) * (1 - fy) + (
                ms[j0 + 1, i0] * (1 - fx) + ms[j0 + 1, i0 + 1] * fx
            ) * fy
            ns[j, i] = q + dt * 24 * src * 0.16 + (base[j, i] - q) * 0.012

def main(plan: Plan, out: str) -> None:
    import OpenEXR
    import cv2

    os.makedirs(out, exist_ok=True)
    es: F64 = np.array(sorted(plan.ev), float)
    f0, f1 = plan.f0, plan.f1
    h = np.zeros((NY, NX), np.float32)
    v = np.zeros_like(h)
    sol = np.zeros((NY, NX), np.uint8)
    f_all = np.zeros_like(h)
    xs = X0 + (np.arange(NX) + 0.5) * DX
    ys = Y0 + (np.arange(NY) + 0.5) * DX
    xx, yy = np.meshgrid(xs, ys)
    cx, cw = plan.calm
    calm = np.exp(-((np.abs(xx - cx) / cw) ** 4)).astype(np.float32)
    edge = np.minimum(np.minimum(xx - X0, X1 - xx), np.minimum(yy - Y0, Y1 - yy))
    damp = (0.55 + 6.0 * calm + 9.0 * np.clip(1 - edge / 9, 0, 1) ** 2).astype(np.float32)
    fade = np.clip(edge / 7, 0, 1).astype(np.float32)
    keep = (1 - 0.93 * calm) * fade
    d2 = 1.28
    mx, my = int((X1 - X0) / d2), int((Y1 - Y0) / d2)
    rng = np.random.default_rng(5)
    xm = np.linspace(0, 1, mx)[None] * (X1 - X0)
    ym = np.linspace(0, 1, my)[:, None] * (Y1 - Y0)
    base = np.ones((my, mx))
    for _k in range(26):
        q = rng.normal(size=2)
        q = q / np.linalg.norm(q) * 2 * math.pi / (9 + 40 * rng.random())
        base += 0.105 * np.sin(xm * q[0] + ym * q[1] + rng.random() * 6.28)
    base = np.clip(base, 0.35, 1.8).astype(np.float32)
    m = base.copy()
    ns = np.zeros_like(m)
    sub = 5
    dt = 1 / 24 / sub
    c2 = (11.5 / DX) ** 2
    tq: F64 = np.arange(-2.5, 20, 1 / sub)
    wq: F64 = np.where(
        tq < 0,
        1.6 * np.exp(-((tq / 1.3) ** 2)),
        np.exp(-tq / 5.5)
        * (
            1.25 * np.cos(tq * 2 * math.pi / 8.6)
            + 0.55 * np.cos(tq * 2 * math.pi / 4.7 + 0.6)
            + 0.5 * np.exp(-(((tq - 9.5) / 1.2) ** 2)) * 2
        ),
    )
    wq -= wq.sum() * np.exp(-(((tq - 6) / 6.0) ** 2)) / np.exp(-(((tq - 6) / 6.0) ** 2)).sum()
    seeds = rng.random(len(es)) * 6.28
    t0 = time.time()
    for f in range(min(f0, int(es[0, 0]) - 4), f1 + 1):
        for x, y, r, fs in plan.solid:
            if fs - 1 <= f < fs + 1.01:
                sol[(np.abs(xx - x) < r) & (np.abs(yy - y) < r)] = 1
                h[sol == 1] = 0
                v[sol == 1] = 0
        for q in range(sub):
            t = f + q / sub - es[:, 0]
            on = (t > -2.5) & (t < 19.7)
            late: F64 = t[on]
            a = es[on, 4] * np.interp(late, tq, wq) * dt * 900
            if on.any():
                push(v, es[on, 1], es[on, 2], es[on, 3], a, DX, X0, Y0)
            step(h, v, sol, damp, dt, c2)
        t = f + 0.0 - es[:, 0]
        on = (t > -1) & (t < 95)
        if on.any():
            foam(
                fs=f_all,
                ex=es[on, 1],
                ey=es[on, 2],
                er=es[on, 3],
                age=np.maximum(t[on] + 1, 0),
                st=es[on, 4],
                seed=seeds[on],
                dx=DX,
                x0=X0,
                y0=Y0,
            )
        else:
            f_all.fill(0)
        on = (t > -1) & (t < 40)
        advect(m, ns, es[on, 1], es[on, 2], es[on, 3], t[on] + 1, es[on, 4], d2, X0, Y0, 1 / 24.0, base)
        m, ns = ns, m
        if f >= f0:
            b = cv2.resize(m, (NX, NY), interpolation=cv2.INTER_LINEAR)
            img = np.stack([h * keep, f_all * (1 - 0.95 * calm) * fade, b], -1)[::-1].astype(np.float16)
            OpenEXR.File(
                {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, {"RGB": img.copy()}
            ).write(f"{out}/{f:04d}.exr")
    say(
        f"water {f0}-{f1} {NX}x{NY} {time.time() - t0:.1f}s ",
        f"height max {np.abs(h).max():.2f}  mist {m.min():.2f}..{m.max():.2f}",
    )

if __name__ == "__main__":
    main(Plan(**json.loads(Path(sys.argv[1]).read_text())), sys.argv[2])
