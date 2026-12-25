from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Final, final

from common.kinds import F32, F64, U8, Bools, Floats
from common.opts import opt
from common.paths import PYTHON
from common.say import say
from common.size import HEIGHT, WIDTH
from fx import gate, plan11, plan27
from fx.plan11 import ss

# all of this runs on the processor: the graphics card stays free for other jobs, so wave.py gets a core without the
# queue
os.environ["FX_DEVICE"] = "cpu"
from fx.core import DEV, R, mat44, vec3, vec4, write_exr
from fx.wave import Breaker, Skin, Water, stand

import cv2
import numpy as np
from numpy.typing import NDArray
import warp as wp

# the size the lines are measured in, and how many dots of the drawing lie on one of its pixels
W: Final[int] = 1920
H: Final[int] = 1080
SS: Final[int] = int(os.environ.get("PRINT_SS", "3" if WIDTH <= 1920 else "5"))

def progress(f: float | F64) -> F64:
    return (np.asarray(f, float) - 2476) / 11.0

# ---------------------------------------------------------------- the wave
# whole in the picture, its head to the right of her, the lip just coming over
HP: Final[float] = 66.0

def sig(xs: F64, f: float | F64) -> F64:
    u = progress(f)
    return (
        0.53
        + 0.09 * u
        + (0.34 + 0.05 * u) * np.exp(-(((xs - 26.0) / 56.0) ** 2))
        - 0.18 * ss(70, 170, xs)
        - 0.15 * ss(55, 165, -xs)
        + 0.018 * np.sin(xs / 9.0)
    )

def hs(xs: F64, f: float | F64) -> F64:
    u = progress(f)
    return (
        (0.84 + 0.13 * u)
        * (0.36 + 0.66 * np.exp(-(((xs - 16.0) / 70.0) ** 2)))
        * (1 + 0.025 * np.sin(xs / 17.0) + 0.02 * np.sin(xs / 31.0 + 1.0))
    )

def yc(xs: F64, f: float | F64) -> F64:
    u = progress(f)
    return 101.0 - 8.0 * u - 0.28 * xs + 30 * ss(34, 160, xs) + 3.0 * np.sin(xs / 41.0)

@wp.kernel
def _meet(
    m1: wp.uint64,
    m2: wp.uint64,
    i1: wp.array[int],
    i2: wp.array[int],
    a1: wp.array[wp.vec4f],
    a2: wp.array[wp.vec4f],
    m: wp.mat44f,
    f: float,
    w: int,
    h: int,
    t: float,
    out: wp.array2d[wp.vec4f],
    ks: wp.array2d[wp.vec4f],
):
    """out: X across, u, S along, height ; ks: distance, what (0 sky, 1 wave, 2 sea), bent X, 0. The lip ends in claws:
    where the noise says so the ray goes through"""
    y, x = wp.tid()
    a = (float(x) + 0.5 - 0.5 * float(w)) / f
    b = (0.5 * float(h) - float(y) - 0.5) / f
    d4 = m * vec4(a, b, -1.0, 0.0)
    d = wp.normalize(vec3(d4[0], d4[1], d4[2]))
    o = vec3(m[0, 3], m[1, 3], m[2, 3])
    best = wp.float32(1e9)
    out[y, x] = vec4(0.0, 0.0, 0.0, 0.0)
    ks[y, x] = vec4(1e9, 0.0, 0.0, 0.0)
    off = wp.float32(0.0)
    p = o
    st = wp.uint32(5)
    for _k in range(5):
        q = wp.mesh_query_ray(m1, p, d, 2500.0)
        if not q.result:
            break
        i = q.face * 3
        e = 1.0 - q.u - q.v
        at = a1[i1[i]] * q.u + a1[i1[i + 1]] * q.v + a1[i1[i + 2]] * e
        u = at[1]
        g = wp.abs(u - 9.0)
        n = (
            wp.noise(st, vec3(at[0] / 3.6, t * 0.5, 3.0)) * 1.1
            + wp.noise(st, vec3(at[0] / 1.35, t * 0.8, 9.0)) * 0.55
            + 0.18
        )
        hole = g < 1.9 and g < 1.10 - 1.7 * n and u > 5.4
        if hole:
            off += q.t + 0.02
            p = o + d * off
            continue
        best = off + q.t
        out[y, x] = at
        ks[y, x] = vec4(
            best,
            1.0,
            at[0]
            + wp.noise(st, vec3(at[0] / 16.0, at[2] / 46.0, 1.0)) * 2.6
            + wp.noise(st, vec3(at[0] / 5.0, at[2] / 17.0, 2.0)) * 0.75,
            0.0,
        )
        break
    q2 = wp.mesh_query_ray(m2, o, d, 2500.0)
    if q2.result and q2.t < best:
        i = q2.face * 3
        e = 1.0 - q2.u - q2.v
        at = a2[i2[i]] * q2.u + a2[i2[i + 1]] * q2.v + a2[i2[i + 2]] * e
        out[y, x] = at
        ks[y, x] = vec4(
            q2.t,
            2.0,
            at[0]
            + wp.noise(st, vec3(at[0] / 9.0, at[2] / 21.0, 4.0)) * 1.5
            + wp.noise(st, vec3(at[0] / 2.6, at[2] / 5.0, 6.0)) * 0.42,
            0.0,
        )

def tri_index(nx: int, nu: int) -> NDArray[np.int32]:
    i = np.arange((nx - 1) * nu).reshape(nx - 1, nu)[:, :-1].ravel()
    return np.stack([i, i + nu, i + nu + 1, i, i + nu + 1, i + 1], 1).astype("i4").ravel()

def grad(a: Floats, ok: Bools) -> F32:
    """how fast a runs across the picture, per pixel of the print; across an outline the smaller step counts"""

    def step(ax: int) -> Floats:
        d = np.abs(np.diff(a, axis=ax, prepend=np.take(a, [0], ax)))
        d = np.where(ok & np.roll(ok, 1, ax), d, 1e3)
        return np.minimum(d, np.roll(d, -1, ax))

    g = np.hypot(step(0), step(1)) * SS
    return cv2.blur(np.minimum(g, 60.0).astype("f4"), (5, 5))

def lines(ph: Floats, g: Floats, gap: float, wide: float | F64, l0: float = 1.0) -> Bools:
    """a line on every l0*2^k of the phase ph; k follows the scale g (phase per pixel) so that lines stand `gap`
    pixels apart; every second one thins out before the next step. wide: thickness in pixels"""
    ls = np.log2(np.maximum(gap * g / l0, 1e-6))
    k = np.floor(ls)
    fr = ls - k
    lam = l0 * 2.0**k
    n = np.round(ph / lam)
    d = np.abs(ph - n * lam) / np.maximum(g, 1e-6)
    w = wide * np.where(np.mod(n, 2) > 0.5, 1 - ss(0.30, 0.95, fr), 1.0) * 2.0 ** (-fr * 0.5)
    return (d < w * 0.5) & (w > 0.35)

def contour(edge: Bools, wide: float) -> Bools:
    return cv2.distanceTransform((~edge).astype("u1"), cv2.DIST_L2, 3) < wide * SS * 0.5

def edge(a: Bools, b: Bools) -> Bools:
    """the pixels of a that touch b"""
    n = np.zeros_like(a)
    for x in (0, 1):
        for q in (1, -1):
            n |= a & np.roll(b, q, x)
    return bare(n)

def bare(n: Bools) -> Bools:
    """nothing on the border of the picture: np.roll looks round to the other side there"""
    n[0] = n[-1] = False
    n[:, 0] = n[:, -1] = False
    return n

@dataclass(slots=True, frozen=True)
class Spray:
    """drops that fly on from the splash: angle and distance from its middle, size, how fast they turn away"""

    th: F64
    r: F64
    s: F64
    tw: F64

@final
class Print:
    def __init__(self) -> None:
        self.breaker: Breaker = Breaker(
            h=HP,
            sig=sig,
            hs=hs,
            yc=yc,
            x=(-215.0, 235.0),
            nx=2700,
            nu=760,
            flow=30.0,
            amp=0.75,
            fing=3.8,
            warp=1.4,
            seed=3,
        )
        self.water: Water = Water(
            comps=plan11.COMPS,
            calm=(0, 0, 2.4, 0.10),
            chop=0.10,
            pull=5.0,
            r=(0.3, 150.0),
            nr=800,
            na=1300,
            fan=(-89, 60),
            seed=5,
        )
        r = np.random.default_rng(12)
        n = 96
        # the blades of the splash: angle, length, width; three numbers for the needle beside each
        self.th: F64 = np.sort(np.radians(np.linspace(-87, 87, n) + r.normal(0, 0.55, n)))
        self.ln: F64 = 0.42 + 0.58 * r.random(n) ** 1.5
        self.ln[::3] *= 0.72
        self.ln *= 1 - 0.42 * ss(68, 88, np.degrees(np.abs(self.th)))
        self.wd: F64 = np.radians(1.0 + 1.1 * r.random(n))
        self.nd: F64 = r.random((n, 3))
        m = 34
        self.d: Spray = Spray(
            th=np.radians(r.uniform(-74, 74, m)),
            r=0.84 + 0.52 * r.random(m) ** 1.3,
            s=r.random(m),
            tw=r.normal(0, 0.10, m),
        )
        self.foam: F64 = r.random((2600, 6))
        self.str: F64 = r.random((400, 4))

    def frame(self, f: int) -> Floats:
        t = float(progress(f))
        m, lens = plan27.cam_w(f)
        fs = lens / 36.0 * W * SS
        w, h = W * SS, H * SS
        e_ = m[:3, 3]
        vs = np.linalg.inv(m)

        def pr(p: Floats | Sequence[float]) -> F64:
            """place in the print (pixels) and distance"""
            q = np.asarray(p, float) @ vs[:3, :3].T + vs[:3, 3]
            return np.stack([w / 2 + q[..., 0] / -q[..., 2] * fs, h / 2 - q[..., 1] / -q[..., 2] * fs, -q[..., 2]], -1)

        p1, a1 = self.breaker.sheet(f)
        p2, a2 = self.water.sheet(f, e_)
        yy = p2[..., 1]
        ycx = np.interp(p2[..., 0], self.breaker.along, yc(self.breaker.along, f))
        hh = HP * np.interp(p2[..., 0], self.breaker.along, hs(self.breaker.along, f))
        p2[..., 2] -= 1.2 * np.clip((yy - (ycx - 0.98 * hh)) / (0.10 * hh), 0, 1)
        p2 = stand(p2, 0.0, 0.0)
        u_ = self.breaker.arc[None, :]
        p1[..., 2] -= 0.55 * np.clip((u_ - 16.5) / 0.9, 0, 1)

        def mesh(ps: F32) -> wp.Mesh:
            return wp.Mesh(
                points=wp.array(np.ascontiguousarray(ps.reshape(-1, 3).astype("f4")), dtype=vec3, device=DEV),
                indices=wp.array(tri_index(ps.shape[0], ps.shape[1]), dtype=int, device=DEV),
            )

        def at(ps: F32, a: Skin) -> wp.array[wp.vec4f]:
            rows = np.stack([a.x, a.u, a.s, ps[..., 2]], -1).reshape(-1, 4)
            return wp.array(np.ascontiguousarray(rows.astype("f4")), dtype=vec4, device=DEV)

        m1, m2 = mesh(p1), mesh(p2)
        what: wp.array2d[wp.vec4f] = wp.zeros((h, w), dtype=vec4, device=DEV)
        where: wp.array2d[wp.vec4f] = wp.zeros((h, w), dtype=vec4, device=DEV)
        _ = wp.launch(
            _meet,
            dim=(h, w),
            inputs=[
                m1.id,
                m2.id,
                m1.indices,
                m2.indices,
                at(p1, a1),
                at(p2, a2),
                mat44(*m.astype("f4").ravel().tolist()),
                float(fs),
                w,
                h,
                float(t * 11 / 24.0),
                what,
                where,
            ],
            device=DEV,
        )
        o_all, ks = what.numpy(), where.numpy()
        d, ids, xws = ks[..., 0], ks[..., 1], ks[..., 2]
        xs, u, s, z = o_all[..., 0], o_all[..., 1], o_all[..., 2], o_all[..., 3]
        wave, sea = ids == 1, ids == 2
        grid: F32 = np.mgrid[0:h, 0:w].astype("f4")
        yp: F32 = grid[0]
        xp: F32 = grid[1]
        xn, yn = xp / w, yp / h
        ink = np.zeros((h, w), bool)
        # ---- sky: straight lines, thick in the upper left, none towards the light behind the crest
        ph = (xp - yp) / SS / 1.4142
        li = np.round(ph / 6.4)
        al = (xp + yp) / w
        rag = np.sin(li * 12.9898) * 43758.5453
        rag = rag - np.floor(rag)
        st_ = 0.55 + 0.45 * np.sin(ph / 118.0 + 0.9 * np.sin(al * 2.6 + 1.0))
        dark = (
            np.clip(0.60 - 1.15 * xn - 0.52 * yn - 0.20 * (1 - st_) + 0.10 * (rag - 0.5), 0, 0.44)
            * (0.72 + 0.28 * st_)
            * ss(0.80, 0.46, yn + 0.10 * (rag - 0.5))
        )
        k = np.abs((ph / 6.4 + 0.035 * np.sin(xp / SS / 61.0) + 0.03 * np.sin(yp / SS / 47.0)) % 1 - 0.5) * 2
        ink |= (~wave & ~sea) & (1 - k < dark) & (dark > 0.045)
        # ---- the wall: lines that climb with the water; dark under the lip, paper where foam streams down from it
        gx = grad(xws, ids > 0)
        top = wave & (u < 9.0)
        face = wave & (u >= 9.0) & (u < 16.6)
        flat = wave & (u >= 16.6)
        i = np.floor(xs / 3.4).astype(int)
        q = self.str[np.mod(i, 400)]
        xc = (i + 0.25 + 0.5 * q[..., 0]) * 3.4
        lg = 1.2 + 5.2 * q[..., 1] ** 1.7 * (q[..., 3] > 0.30)
        wd = 0.22 + 0.62 * q[..., 2]
        v = np.clip((u - 9.2) / lg, 0, 1)
        drip = (
            face
            & (np.abs(xs - xc + 0.35 * np.sin(s / 5.0 + q[..., 0] * 9)) < wd * (1 - v) ** 0.75)
            & (v < 1)
            & (u > 9.0)
        )
        dk = 0.80 * ss(9.0, 10.4, u) * (1 - 0.62 * ss(12.0, 15.6, u)) + 0.10
        dk = np.where(u < 9.6, 0.90, dk)
        ink |= face & ~drip & lines(xws, gx, 8.6, 8.6 * np.clip(dk * 0.86, 0, 0.68))
        # ---- the lip: paper, a few thin lines that show how it bends over
        ink |= top & lines(xws, gx, 21.0, 2.1 * ss(4.6, 6.4, u) * ss(9.0, 7.6, u) + 1.0 * ss(6.0, 3.0, u)) & (u > 2.0)
        # ---- the sea: the same lines run towards the wave; light falls on it from the splash
        c = pr((0.0, 0.0, 0.0))
        rr = np.hypot((xp - c[0]) / fs * c[2], (yp - c[1]) / fs * c[2] * 3.2)
        sl = np.clip(
            0.5 + 1.5 * np.gradient(cv2.GaussianBlur(np.where(sea, z, 0), (0, 0), 2.0 * SS), axis=1) * SS * 6, 0, 1
        )
        tone = np.clip(
            0.33 + 0.30 * sl - 0.13 * np.exp(-((rr / 5.0) ** 2)) + 0.26 * np.exp(-((rr / 0.75) ** 2)), 0.22, 0.70
        )
        gy = grad(s, ids > 0)
        w_ = s + 0.9 * np.sin(xs / 3.1 + s / 7.0) + 0.35 * np.sin(xs / 1.1 + s / 2.3)
        ink |= sea & lines(w_, gy, 9.4, 9.4 * tone, 1.0)
        ink |= flat & lines(xws, gx, 9.2, 9.2 * 0.42)
        gl = (
            np.sin(xs / 0.95 + 1.7 * np.sin(s / 0.9) + s / 0.31) + 0.6 * np.sin(xs / 0.41 - s / 0.27 + 1.7) > 1.33
        ) & (d < 26.0)
        ink &= ~(sea & gl)  # glints: the lines break off, paper is left

        # ---- contours: crest against the sky, lip against the wall, sea against everything behind it
        jump = np.zeros((h, w), bool)
        for x in (0, 1):
            for q in (1, -1):
                jump |= wave & (np.roll(d, q, x) > d * 1.05 + 1.5)
        jump = bare(jump)
        ink |= (
            contour(edge(wave, ~wave & ~sea), 3.4)
            | contour(jump & (np.abs(u - 9) < 3.0), 3.0)
            | contour(edge(sea, wave), 2.2)
        )
        # ---- foam: scallops, far ones first, each one paper with a contour
        a_all: U8 = ink.astype("u1")
        g = self.foam
        ju = int(np.clip(np.searchsorted(self.breaker.arc, 16.0), 0, self.breaker.nu - 1))
        n = 2600
        ix = np.linspace(0, self.breaker.nx - 1, n).astype(int)
        p = p1[:, ju][ix].copy()
        xw = p[:, 0].copy()
        p[:, 0] += g[:n, 0] * 1.4
        p[:, 1] -= 7.0 * g[:n, 1]
        hump = 0.35 + 0.65 * np.abs(np.sin(xw / 23.0 + 0.6) * np.cos(xw / 57.0))
        p[:, 2] = np.maximum(p[:, 2] * 0.15, 0) + (0.4 + 4.6 * g[:n, 2] ** 1.4 * hump * (0.7 + 0.5 * t))
        rad = (0.55 + 1.35 * g[:n, 3] ** 1.8) * (0.6 + 0.6 * hump)
        q = pr(p)
        r_ = rad / q[:, 2] * fs
        lay = np.floor(g[:n, 1] * 3.999)
        for item in range(4):
            for grow, c_ in ((1.5 * SS, 1), (0.0, 0)):
                for j in np.nonzero((lay == item) & (q[:, 2] > 3) & (r_ > 0.8 * SS))[0]:
                    if -r_[j] < q[j, 0] < w + r_[j] and -r_[j] < q[j, 1] < h + r_[j]:
                        _ = cv2.circle(a_all, (int(q[j, 0]), int(q[j, 1])), int(r_[j] + grow), c_, -1)
            # a stroke or two inside: which way the foam turns
            for j in np.nonzero((lay == item) & (q[:, 2] > 3) & (r_ > 3.5 * SS) & (g[:n, 4] > 0.55))[0]:
                if -r_[j] < q[j, 0] < w + r_[j] and -r_[j] < q[j, 1] < h + r_[j]:
                    _ = cv2.ellipse(
                        a_all,
                        (int(q[j, 0]), int(q[j, 1])),
                        (int(r_[j] * 0.72),) * 2,
                        0,
                        195 + 50 * g[j, 5],
                        270 + 70 * g[j, 5],
                        1,
                        max(int(1.1 * SS), 1),
                    )
        ink = np.where(sea, ink, a_all.astype(bool))
        # ---- the splash behind her: blades of paper, needles of ink between them, drops that fly on
        cx, cy, cz = pr((-e_[0] * (20.0 / -e_[1]), 20.0, 0.4))
        gr = 1 - (1 - np.clip(t * 1.12 + 0.10, 0, 1)) ** 2.2
        rs = 13.2 / cz * fs * (0.42 + 0.62 * gr)
        dx: F64 = xp - cx
        dy: F64 = cy - yp
        r = np.hypot(dx, dy) / rs
        th = np.arctan2(dx, dy)
        j = np.clip(np.searchsorted(self.th, th.ravel()).reshape(th.shape), 1, len(self.th) - 1)
        white = r < 0.40 + 0.10 * ss(70.0, 86.0, np.degrees(np.abs(th)))
        up1 = dy > -0.02 * rs
        for o in (0, 1, -1, -2):
            q = np.clip(j + o - 1, 0, len(self.th) - 1)
            a = np.abs(th - self.th[q])
            ln = self.ln[q] * 1.12
            white |= (
                a
                < self.wd[q]
                * np.clip((ln - r) / np.maximum(ln - 0.30, 0.05), 0, 1) ** 0.85
                * (1.25 if o in (0, 1) else 1.0)
            ) & (r < ln)
        q = np.clip(j, 1, len(self.th) - 1)
        mid = 0.5 * (self.th[q] + self.th[q - 1])
        nr = self.nd[q]
        a = np.abs(th - mid)
        r0 = 0.33 + 0.20 * nr[..., 0]
        r1 = 0.62 + 0.42 * nr[..., 1]
        v = (r - r0) / (r1 - r0)
        need = (
            (v > 0)
            & (v < 1)
            & (a < np.radians(0.60) * np.minimum(v * 1.6, (1 - v) * 2.4).clip(0, 1))
            & (nr[..., 2] > 0.42)
        )
        burst = (white | need) & up1 & ~sea
        ink = np.where(burst, need & ~(r < 0.33), ink)
        ink |= contour(edge(white & up1 & ~sea, ~white), 1.3) & ~sea
        a_all = ink.astype("u1")
        for k in range(len(self.d.th)):
            a = self.d.th[k] + self.d.tw[k] * t
            rr_ = rs * (self.d.r[k] * (0.62 + 0.62 * gr))
            x = cx + math.sin(a) * rr_
            y = cy - math.cos(a) * rr_ + 0.10 * rs * gr * gr
            b = (1.8 + 5.0 * self.d.s[k] ** 3) * SS
            item = b * (1.35 + 1.2 * self.d.s[k])
            if y < cy - 0.10 * rs:
                ax = (int(item), int(b * 0.78))
                an = math.degrees(math.atan2(-math.cos(a) * 1.0 + 0.35 * gr, math.sin(a)))
                o = (int(x), int(y))
                _ = cv2.ellipse(a_all, o, (ax[0] + int(1.5 * SS), ax[1] + int(1.5 * SS)), an, 0, 360, 1, -1)
                _ = cv2.ellipse(a_all, o, ax, an, 0, 360, 0, -1)
        ink = a_all.astype(bool) | (contour(edge(sea, ~sea), 2.4) & (np.abs(dy) < 0.5 * rs) & (yn > 0.5))
        return 1.0 - cv2.resize(ink.astype("f4"), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)

def matte(path: str) -> F32:
    import OpenEXR

    parts = OpenEXR.File(path, separate_channels=True).parts
    a = next(np.asarray(c.pixels, "f4") for p in parts for n, c in p.channels.items() if ".char" in n)
    return np.clip(np.nan_to_num(a), 0, 1)

def signature() -> str:
    """the print hangs on nothing but the code it is drawn by"""
    d = Path(__file__).resolve().parent
    names = ("engrave", "wave", "wave_shape", "ocean", "plan27", "plan11")
    return hashlib.md5(b"".join((d / f"{n}.py").read_bytes() for n in names) + f"{SS} {WIDTH}".encode()).hexdigest()[:10]

def drawn(f: int) -> str:
    return f"{R}/cache/s27/print_{signature()}_{f:04d}.npy"

def sheet_of(f: int) -> Floats:
    """the engraving of frame f without her: drawn once (20 s of one core), then taken from cache/s27"""
    p = drawn(f)
    if os.path.exists(p):
        return np.load(p)
    v = Print().frame(f)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.save(p + ".part.npy", v)
    os.replace(p + ".part.npy", p)
    return v

def one(a: tuple[int, str]) -> tuple[int, float, float]:
    f, out = a
    t = time.time()
    v = sheet_of(f)
    k = 1 - matte(gate.frame("S27", f))
    write_exr(f"{out}/{f:04d}.exr", np.dstack([v * k * 0.985] * 3 + [k]))
    return f, round(time.time() - t, 1), round(float(1 - v.mean()), 3)

def asked(argv: list[str]) -> tuple[list[int], str]:
    """the frames of a command line and the folder for them"""
    a, b = plan27.CUTS["W"]
    fr = [int(x) for x in opt(argv, "--only", "").split(",")] if "--only" in argv else list(range(a, b + 1))
    return fr, opt(argv, "--out", R + "/shots/S27/fx")

def main(argv: list[str]) -> None:
    """inside Blender (blender/lib/layers.py): the engravings are drawn already, only her matte is cut out"""
    fr, out = asked(argv)
    if not all(os.path.exists(drawn(f)) for f in fr):
        _ = subprocess.run([PYTHON, "-m", "fx.engrave", "--draw"], check=True)
    for f in fr:
        say("PRINT", *one((f, out)))

def run(argv: list[str]) -> None:
    fr, out = asked(argv)
    if "--draw" in argv:  # only the engravings, no frame is needed
        with ProcessPoolExecutor(min(6 if WIDTH <= 1920 else 3, len(fr))) as ex:
            _ = list(ex.map(sheet_of, fr))
        say("DRAWN", len(fr))
        return
    with ProcessPoolExecutor(min(4, len(fr))) as ex:
        for q in ex.map(one, [(f, out) for f in fr]):
            say("PRINT", *q)

if __name__ == "__main__":
    run(sys.argv[1:])
