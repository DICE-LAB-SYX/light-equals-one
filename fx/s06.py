from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
import os
import sys
import time
from typing import Final, Self, final

from common.gpu import wp
from common.kinds import F32, F64, Bools, Floats, f32
from common.opts import opt
from common.say import say
from common.size import PERCENT
from fx import gate, plan06, s24
from fx.core import DEV, Cam, Canvas, Drops, Light, R, Shine, read_zc, vec3, vec4, write_exr
from fx.veil import outlook
from fx.wave import Breaker, vec2

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

C: Final[str] = os.environ.get("S06_CACHE", R + "/cache/s06")

def ss_(a: float, b: float, x: float) -> float:
    return float(plan06.ss(a, b, x)) if a < b else 1.0 - float(plan06.ss(b, a, x))

def breaker(f: float, nx: int = 2600, nu: int = 700) -> Breaker:
    w = min(plan06.wide(f) * 0.985, plan06.view(f))
    return Breaker(
        h=plan06.H,
        sig=plan06.sig,
        hs=plan06.hs,
        yc=plan06.yc,
        x=(-w, w),
        nx=nx,
        nu=nu,
        flow=46.0,
        amp=1.25,
        fing=8.0,
        warp=1.7,
        seed=13,
    )

def sheet(f: int, h: float = 0.2) -> None:
    """surface of film frame f with the way its points go within one frame"""
    b = breaker(f)
    p, at = b.sheet(f)
    vs = (b.gpu(f + h)[0].numpy() - b.gpu(f - h)[0].numpy()) / (2 * h)
    os.makedirs(C, exist_ok=True)
    np.savez(
        f"{C}/ring_{f:04d}.npz",
        co=p.reshape(-1, 3).astype("f4"),
        vel=vs.reshape(-1, 3).astype("f4"),
        shape=np.array(p.shape[:2]),
        X=at.x.reshape(-1).astype("f4"),
        S=at.s.reshape(-1).astype("f4"),
        u=at.u.reshape(-1).astype("f2"),
        up=at.up.reshape(-1).astype("f2"),
        ridge=at.ridge.reshape(-1).astype("f2"),
        lip=at.lip.reshape(-1).astype("f2"),
        thick=at.thick.reshape(-1).astype("f2"),
    )

def nrm(r: np.random.Generator, n: int, *sd: float) -> F64:
    return np.stack([r.normal(0, q, n) for q in sd], 1)

def plumes(r: np.random.Generator, n: int, lo: float, hi: float, scale: float, sharp: float) -> F64:
    """places along the crest that gather in plumes of every size, never in a rhythm"""
    q = np.random.default_rng(int(scale * 10))
    g = np.linspace(lo, hi, 6000)
    a = np.zeros(len(g))
    for k, w in ((1.0, 1.0), (2.7, 0.75), (7.3, 0.5), (19.0, 0.32)):
        m = max(int((hi - lo) / scale * k) + 4, 6)
        a = a + w * np.interp(g, np.sort(np.r_[lo - 1, hi + 1, q.uniform(lo, hi, m - 2)]), q.normal(size=m))
    d = np.exp(sharp * np.clip((a - a.mean()) / a.std(), -1.6, 1.8) * 0.55) + 0.06
    c: F64 = np.append(0, np.cumsum((d[1:] + d[:-1]) / 2))
    return np.interp(r.random(n), c / c[-1], g)

def pick(ps: F32, breaker: Breaker, xs: F64, u: F64) -> F32:
    """points of the surface ps at the places xs along the crest and u on the section"""
    return ps[
        np.clip(((xs - breaker.x[0]) / (breaker.x[1] - breaker.x[0]) * (breaker.nx - 1)), 0, breaker.nx - 1).astype(
            int
        ),
        np.clip(np.searchsorted(breaker.arc, u), 0, breaker.nu - 1),
    ]

GOLD: Final[F64] = np.array([1.0, 0.93, 0.80, 0.0])

@final
@dataclass(slots=True)
class Cloud:
    """drops of one picture: places, metres per second, radii, opacities"""

    p: F64
    v: F64
    s: F64
    o: F64

    def head(self, n: int) -> Self:
        return replace(self, p=self.p[:n], v=self.v[:n], s=self.s[:n], o=self.o[:n])

    @classmethod
    def join(cls, parts: Sequence[Self]) -> Self:
        return cls(
            p=np.concatenate([q.p for q in parts]),
            v=np.concatenate([q.v for q in parts]),
            s=np.concatenate([q.s for q in parts]),
            o=np.concatenate([q.o for q in parts]),
        )

@final
class Pool:
    """many drops, written anew for every frame"""

    def __init__(self, n: float, seed: int) -> None:
        self.n: int = int(n)
        self.drops: Drops = Drops(self.n, seed)
        self.drops.born.zero_()
        self.drops.life.fill_(1e6)
        self.drops.color.assign(np.tile(GOLD, (self.n, 1)).astype("f4"))

    def set(self, c: Cloud) -> Drops:
        self.drops.own.zero_()
        _ = self.drops.put(0, c.p.astype("f4"), c.v.astype("f4"), np.asarray(c.s, "f4"))
        wp.copy(self.drops.own, wp.array(np.asarray(c.o, "f4"), dtype=float, device=DEV), count=len(c.p))
        return self.drops

def with_the_wave(f: int, r: np.random.Generator, ns: float) -> tuple[Cloud, Cloud | None]:
    """spindrift, lip veil and foot smoke at film frame f, seen in the system of the wave: born up to half a second
    ago, falling and drifting since. -> what flies over the wall, and the strands that its falling edge trails"""
    bs = breaker(f)
    lo, hi = bs.x
    far = max(plan06.crest(f) - plan06.cy(f), 20.0)
    sz = max(0.020, far * 0.00030)
    st = plan06.stage(f)
    ls: list[Cloud] = []
    lip: list[Cloud] = []
    p0 = bs.gpu(f)[0].numpy()
    # crest: fine water torn off and blown up and back, in plumes
    n = int(6.0e6 * ns)
    x = plumes(r, n, lo * 0.98, hi * 0.98, 130.0, 1.7)
    age = r.random(n) ** 1.35 * 0.62
    u = r.normal(6.1, 0.85, n)
    ks = nrm(r, n, 5.0, 6.0, 4.0) + np.stack([0 * x, 6.0 + 16.0 * r.random(n), 7.0 + 9.0 * r.gamma(1.8, 1.0, n)], 1) * (
        0.45 + 0.55 * plan06.tall(f)
    )
    x_all = pick(p0, bs, x, u) + ks * age[:, None]
    x_all[:, 2] -= 4.9 * age**2
    ls.append(
        Cloud(
            p=x_all,
            v=ks - np.array([0, 0, 9.8]) * age[:, None],
            s=np.exp(r.normal(math.log(sz), 0.7, n)).clip(sz * 0.2, sz * 8),
            o=0.024 / ns * np.clip(1 - age / 0.62, 0, 1) ** 1.2 * np.clip(age * 14, 0.15, 1),
        )
    )
    # foot: churned water
    n = int(3.0e6 * ns)
    x = plumes(r, n, lo * 0.98, hi * 0.98, 70.0, 1.25)
    age = r.random(n) * 0.5
    u = r.normal(15.9, 0.55, n)
    ks = nrm(r, n, 6.0, 7.0, 2.0) + np.stack([0 * x, -14.0 * r.gamma(1.3, 0.7, n), 4.0 * r.gamma(1.6, 1.0, n)], 1)
    x_all = pick(p0, bs, x, u) + ks * age[:, None]
    x_all[:, 2] -= 4.9 * age**2
    ls.append(
        Cloud(
            p=x_all,
            v=ks - np.array([0, 0, 9.8]) * age[:, None],
            s=np.exp(r.normal(math.log(sz), 0.7, n)).clip(sz * 0.2, sz * 7),
            o=0.0085 / ns * np.clip(1 - age / 0.5, 0, 1) * (x_all[:, 2] > 0),
        )
    )
    # lip: the falling edge trails strands of drops: born at the tip 0..k frames ago, they fall slower than the sheet
    if st > 0.60:
        g = 7
        n = int(7.0e6 * ns / g)
        for i in range(g):
            a = (i + 0.5) * 0.42
            b = f - a
            bb = breaker(b)
            pb = bb.gpu(b)[0].numpy()
            pc = bb.gpu(b + 0.25)[0].numpy()
            sh = plan06.crest(b) - plan06.crest(f)
            s2 = plan06.crest(b + 0.25) - plan06.crest(f)
            k = r.integers(0, 2600, n)
            xs = np.random.default_rng(77).uniform(lo, hi, 2600)[k] + r.normal(0, 0.10 + 0.05 * i, n)
            w = np.random.default_rng(78).random(2600)[k]
            u = r.normal(9.0, 0.16, n)
            p1 = pick(pb, bb, xs, u)
            p2 = pick(pc, bb, xs, u)
            p1[:, 1] -= sh
            p2[:, 1] -= s2
            v = (p2 - p1) / 0.25  # metres per frame, in the system of the wave
            v = v * (0.42 + 0.30 * r.random(n))[:, None] + nrm(r, n, 0.12, 0.35, 0.35) * (1 + 0.25 * i)
            x_all = p1 + v * (a + r.uniform(-0.21, 0.21, n))[:, None]
            x_all[:, 2] -= 0.10 * a * a
            x_all[:, 0] += 0.5 * np.sin(xs * 1.7 + a * 1.3) * a * 0.35
            lip.append(
                Cloud(
                    p=x_all,
                    v=v * 24.0 * 0.7,
                    s=np.exp(r.normal(math.log(max(sz * 0.9, 0.028)), 0.65, n)).clip(sz * 0.2, 0.30),
                    o=np.clip((st - 0.60) * 4, 0, 1)
                    * 0.42
                    * g
                    / ns
                    / 7
                    * (0.25 + 1.2 * w)
                    * np.exp(-a / 1.5)
                    * (x_all[:, 2] > 0),
                )
            )
    return Cloud.join(ls), Cloud.join(lip) if lip else None

@final
class Smoke:
    """the finest water, too fine to be drops: soft clouds that boil up at the foot of the wall and stream off the
    crest, carried along by the wave"""

    def __init__(self, n: int = 64000) -> None:
        self.p: Pool = Pool(n, 12)
        self.n: int = n
        self.p.drops.color.assign(np.tile(np.array([1.0, 0.90, 0.74, 0.0]), (n, 1)).astype("f4"))

    def at(self, f: int) -> Drops:
        r = np.random.default_rng(21)
        n = self.n
        b = breaker(f)
        lo, hi = b.x
        p0 = b.gpu(f)[0].numpy()
        top = r.random(n) < 0.36
        x = np.where(top, plumes(r, n, lo * 0.98, hi * 0.98, 150.0, 1.5), plumes(r, n, lo * 0.98, hi * 0.98, 85.0, 1.2))
        ls = 0.42 + 0.55 * r.random(n)
        ph = r.random(n)
        age = np.mod(f / 24.0 + ph * ls, ls)
        u = np.where(top, r.normal(6.2, 0.8, n), r.normal(15.7, 0.75, n))
        k = plan06.tall(f)
        ks = np.where(
            top[:, None],
            np.stack([r.normal(0, 4, n), 8.0 + 16.0 * r.random(n), 9.0 + 17.0 * r.random(n)], 1),
            np.stack([r.normal(0, 5, n), -13.0 * r.gamma(1.4, 0.7, n), 2.0 + 7.5 * r.gamma(1.4, 0.7, n)], 1),
        ) * (0.35 + 0.65 * k)
        xs = pick(p0, b, x, u) + ks * (1 - np.exp(-1.6 * age))[:, None] / 1.6
        q = age / ls
        s = (
            np.where(top, 1.2 + 3.4 * r.random(n) ** 2, 1.5 + 5.2 * r.random(n) ** 1.7)
            * (0.45 + 0.65 * k)
            * (0.55 + 1.5 * q)
        )
        o = (
            np.where(top, 0.019, 0.0100 * np.interp(f, [388, 396, 402, 405], [1.6, 1.15, 0.75, 0.60]))
            * (0.12 + 1.9 * r.random(n) ** 3)
            * np.clip(q * 5, 0, 1)
            * np.clip((1 - q) * 1.6, 0, 1)
        )
        return self.p.set(Cloud(p=xs, v=ks * np.exp(-1.6 * age)[:, None], s=s, o=o * (xs[:, 2] > -0.5)))

@final
class Fall:
    """water that is still in the air after the hit: strands and single drops, falling through the light; time in them
    slows down until they almost stand, and there are fewer and fewer"""

    def __init__(self, n: int, seed: int = 2) -> None:
        r = np.random.default_rng(seed)
        self.n: int = n
        self.p: Pool = Pool(n, seed)
        u = r.random((n, 6))
        m = 1300
        k = r.integers(0, m, n)
        y = 2.6 + 120 * u[:, 1] ** 1.6
        bound = u[:, 4] < 0.45
        self.bound: Bools = bound
        sx = (np.random.default_rng(6).random(m) * 2 - 1)[k]
        x = np.where(bound, sx + r.normal(0, 0.0030, n), u[:, 0] * 2 - 1) * (3.0 + 0.86 * y)
        self.pos: F64 = np.stack([x, y, -4 + 58 * u[:, 2]], 1)
        self.v: F64 = np.stack(
            [
                r.normal(0, 0.4, n),
                r.normal(0, 0.5, n),
                -7 - 9 * np.where(bound, np.random.default_rng(8).random(m)[k], u[:, 3]),
            ],
            1,
        )
        self.size: F64 = np.exp(r.normal(np.log(0.0034), 0.55, n)).clip(0.0010, 0.016)
        self.rank: F64 = r.random(n)

    def at(self, f: int, cam: Cam) -> Drops:
        t = sum(plan06.rate(x + 0.5) for x in range(405, f)) / 24.0
        k = plan06.rate(f)
        p = self.pos + self.v * t
        p[:, 2] = np.mod(p[:, 2] + 4, 62) - 4
        p[:, 1] += cam.pos(f)[1]
        share = np.interp(
            f,
            [409, 413, 417, 421, 425, 429, 440, 456, 473],
            [0.0, 0.012, 0.026, 0.034, 0.027, 0.017, 0.0075, 0.0050, 0.0040],
        )
        far_ = np.clip((self.pos[:, 1] - 2.0) / 9.0, 0.0, 1.0)
        keep = (
            np.clip((share - self.rank) / (share * 0.25) + 0.0, 0, 1)
            * np.where(self.bound, np.interp(f, [412, 418, 424], [1.0, 0.5, 0.0]), 1.0)
            * (0.25 + 0.75 * far_ * (3 - 2 * far_) * far_ if f > 424 else 1.0)
        )
        return self.p.set(Cloud(p=p, v=self.v * k, s=self.size, o=keep * (p[:, 2] > 0.01)))

# ---------------------------------------------------------------- water on the lens
# One height map h(u,v,time) from 402.6 to 420.4: the tongues of the lip come down and nearer (larger, out of focus),
# hit the glass (406.5), rush outwards from the light, run down, tear from above, slide off. The picture behind it
# (render and drops) is seen THROUGH it: bent by its slope, gathered
# where it bulges, deeper gold where it is thick. Every pattern is carried along by the water, so each picture grows
# out of the one before. u: -1..1 across, v: down, both in half picture widths
@wp.func
def fb(sd: wp.uint32, p: wp.vec3f, n: int):
    s = wp.float32(0.0)
    a = wp.float32(0.5)
    q = p
    for _i in range(n):
        s += a * wp.noise(sd, q)
        q = q * 2.07 + vec3(13.1, 7.7, 5.3)
        a *= 0.52
    return s

@wp.func
def ridge(x: float, k: float):
    return wp.exp(-(x * k) * (x * k) * 1.6)  # round on top: a sharp crest would gather the light into a thin drawn line

@wp.func
def smax(a: float, b: float, k: float):
    d = wp.max(k - wp.abs(a - b), 0.0) / k
    return wp.max(a, b) + d * d * k * 0.25

@wp.struct
class Gl:
    width: float = 0.0
    height: float = 0.0
    tau: float = 0.0
    s: float = 0.0
    y0: float = 0.0
    af: float = 0.0
    rw: float = 0.0
    on_a: float = 0.0
    cu: float = 0.0
    cv: float = 0.0
    st: float = 0.0
    fill: float = 0.0
    w_b: float = 0.0
    w_c: float = 0.0
    slide: float = 0.0
    hf: float = 0.0
    yd: float = 0.0
    tear: float = 0.0
    nd: int = 0
    nh: int = 0
    nt: int = 0

@wp.func
def reach(g: Gl, u: float):
    """how far down the water reaches at u, in lengths of a tongue: few long ones, many short"""
    x = u / g.s
    q = g.tau * 0.05
    a = wp.noise(wp.uint32(3), vec3(x * 7.7 + 4.3, q, 1.0))
    b = wp.noise(wp.uint32(5), vec3(x * 16.0 + 2.0, q * 1.5, 5.0))
    c = wp.noise(wp.uint32(7), vec3(x * 37.0, q * 2.0, 9.0))
    return (
        wp.pow(wp.clamp(0.50 + a * 1.65, 0.0, 1.0), 2.0)
        + 0.42 * wp.pow(wp.clamp(0.5 + b * 1.45, 0.0, 1.0), 2.0)
        + 0.12 * wp.pow(wp.clamp(0.5 + c * 1.2, 0.0, 1.0), 1.6)
    )

@wp.func
def bead(phi: float, w: float):
    """profile of a rounded edge of radius w: 0 at the edge, 1 behind it"""
    t = wp.clamp(phi / w, 0.0, 1.0)
    return wp.sqrt(t * (2.0 - t))

@wp.kernel
def _height(
    hs: wp.array2d[float],
    ps: wp.array2d[float],
    g: Gl,
    ds: wp.array[wp.vec3f],
    holes: wp.array[wp.vec4f],
    ts: wp.array[wp.vec4f],
):
    """hs: thickness of the water, ps: distance to its edge (positive: wet)"""
    j, i = wp.tid()
    u = (float(i) + 0.5) / g.width * 2.0 - 1.0
    v = (float(j) + 0.5 - g.height * 0.5) / g.width * 2.0
    h = wp.float32(0.0)
    ph = wp.float32(-1.0)
    if g.on_a > 0.0:  # the tongues of the lip
        e = 0.004 * g.s
        sw = wp.noise(wp.uint32(9), vec3(u / g.s * 3.0, v / g.s * 2.2, g.tau * 0.06)) * 0.05 * g.s
        y = g.y0 + g.af * reach(g, u + sw)
        dy = (g.y0 + g.af * reach(g, u + sw + e) - y) / e
        p = (y - v) / wp.sqrt(1.0 + dy * dy)
        q = vec3((u + sw) / g.s * 11.0, (v - g.y0) / g.s * 3.4, g.tau * 0.03)
        fl = 0.62 * fb(wp.uint32(17), q, 3) + 0.62 * fb(
            sd=wp.uint32(19), p=vec3((u + sw) * 4.6, v * 1.25 - g.tau * 1.25, 2.0), n=3
        )
        rg = ridge(fb(wp.uint32(21), vec3(q[0] * 2.0, q[1] * 1.2, 3.0), 2), 3.0)
        hole = wp.noise(wp.uint32(23), vec3((u + sw) / g.s * 9.0, (v - g.y0) / g.s * 6.0, 7.0))
        # near its edge the sheet has holes
        p = -smax(-p, -(g.rw * 2.2 + p * 0.8 + (0.30 - hole) * 0.085 * g.s), g.rw * 2.0)
        m = wp.smoothstep(g.rw * 0.7, g.rw * 4.5, p)
        h = 1.9 * wp.lerp(
            g.rw * bead(p, g.rw), g.rw * (0.35 + 1.75 * wp.clamp(0.5 + fl * 1.5, 0.0, 1.4) + 0.35 * rg), m
        )
        ph = p
        for k in range(g.nd):  # what it throws ahead
            d = ds[k]
            a = wp.sqrt((u - d[0]) * (u - d[0]) + (v - d[1]) * (v - d[1]))
            q2 = d[2] - a
            if q2 > -d[2] * 0.5:
                h = wp.max(h, d[2] * 0.8 * bead(q2, d[2]))
                ph = smax(ph, q2, g.rw * 0.5)
    if g.fill > 0.0:  # on the glass
        x = u - g.cu
        y2 = v - g.cv
        r = wp.sqrt(x * x + y2 * y2) + 1e-4
        wx = fb(wp.uint32(31), vec3(u * 1.7, v * 1.7, 1.0), 2)
        wy = fb(wp.uint32(37), vec3(u * 1.7, v * 1.7, 4.0), 2)
        h_b = wp.float32(0.0)
        h_c = wp.float32(0.0)
        # it rushes outwards: one picture that grows, drawn out along its way (the power of r stretches it, no copies
        # that would show as lines)
        if g.w_b > 0.0:
            e = wp.pow(x * x + y2 * y2 + 0.012, -0.27) / g.st
            k1 = fb(wp.uint32(41), vec3(x * e * 1.75 + wx * 1.2, y2 * e * 1.75 + wy * 1.2, g.tau * 0.05), 3)
            k2 = ridge(
                x=wp.noise(wp.uint32(43), vec3(x * e * 3.7 + wx * 2.2, y2 * e * 3.7 + wy * 2.2, 3.0 + g.tau * 0.05)),
                k=2.4,
            )
            k3 = wp.noise(wp.uint32(47), vec3(x * e * 7.6 + wx * 4.0, y2 * e * 7.6 + wy * 4.0, 6.0 + g.tau * 0.08))
            h_b = 0.50 + 1.35 * k1 + 0.42 * k2 + 0.42 * k3
        vs = v - g.slide
        ws = wp.noise(wp.uint32(53), vec3(u * 2.1, vs * 1.3, 2.0)) * 0.10
        n1 = fb(wp.uint32(59), vec3((u + ws) * 2.7, vs * 1.05, g.tau * 0.010), 2)
        n2 = fb(wp.uint32(61), vec3((u + ws) * 6.2, (v - g.slide * 1.25) * 1.5, 3.0 + g.tau * 0.012), 2)
        n3 = wp.noise(wp.uint32(67), vec3((u + ws) * 13.0, (v - g.slide * 1.5) * 3.4, 6.0))
        h_c = 0.55 + 1.15 * n1 + 0.55 * n2 + 0.12 * n3
        hg = wp.max(h_b * g.w_b + h_c * g.w_c, 0.10) * g.hf
        p = (g.fill - r) * 0.7
        if g.tear > 0.0:  # it tears from above, round holes open, threads stay behind and bead
            ln = (
                g.yd
                + 0.17 * wp.noise(wp.uint32(71), vec3(u * 2.1, g.tau * 0.05, 1.0))
                + 0.055 * wp.noise(wp.uint32(73), vec3(u * 6.1, g.tau * 0.08, 5.0))
            )
            w0 = v - ln
            wt = wp.float32(-1.0)
            for k in range(g.nt):  # a thread: place, upper end, width, number
                t = ts[k]
                uu = (
                    t[0]
                    + 0.040 * wp.noise(wp.uint32(79), vec3((v - g.slide) * 4.0, t[3], 1.0))
                    + 0.010 * wp.noise(wp.uint32(79), vec3((v - g.slide) * 13.0, t[3], 4.0))
                )
                a = (v - (ln - t[1])) / wp.max(t[1], 0.015)
                if a > -0.02 and a < 1.6:
                    wv = t[2] * (
                        wp.smoothstep(-0.02, 0.10, a) * (0.30 + 0.70 * wp.min(a, 1.0))
                        + 0.95
                        * wp.noise(wp.uint32(83), vec3((v - g.slide * 0.9) * 17.0, t[3], 8.0))
                        * (1.15 - wp.min(a, 1.0))
                    )
                    wt = wp.max(wt, wv - wp.abs(u - uu))
            p = smax(wp.min(p, w0 * 0.8), wt, 0.030)
            for k in range(g.nh):  # a hole: place, radius, number
                o = holes[k]
                if o[2] > 0.0:
                    du = u - o[0]
                    dv = (v - o[1]) * 0.74
                    a = wp.sqrt(du * du + dv * dv)
                    ro = o[2] * (
                        1.0 + 0.55 * wp.noise(wp.uint32(89), vec3(du / (a + 1e-3) * 1.1, dv / (a + 1e-3) * 1.1, o[3]))
                    )
                    p = -smax(-p, ro - a, 0.055)
        rim = 0.0120
        m = wp.smoothstep(rim * 0.8, rim * 3.4, p)
        hg = wp.lerp(rim * bead(p, rim), wp.min(hg, g.hf * 2.2), wp.lerp(1.0, m, g.tear))
        h = wp.max(h, hg * wp.smoothstep(-0.02, 0.02, p + (1.0 - g.tear) * 0.02))
        ph = wp.max(ph, p)
    hs[j, i] = h
    ps[j, i] = ph

@wp.func
def gold(length: float):
    """the only colours of this light: near black, deep amber, gold, the white of the star"""
    c = wp.lerp(vec3(1.0, 0.32, 0.045), vec3(1.0, 0.42, 0.080), wp.smoothstep(0.02, 0.25, length))
    c = wp.lerp(c, vec3(1.0, 0.575, 0.180), wp.smoothstep(0.25, 0.95, length))
    return wp.lerp(c, vec3(1.0, 0.86, 0.56), wp.smoothstep(0.95, 3.2, length)) * length

@wp.func
def tex(arr: wp.array2d[wp.vec3f], x: float, y: float):
    n = arr.shape[1]
    m = arr.shape[0]
    fx = wp.clamp(x, 0.0, float(n) - 1.001)
    fy = wp.clamp(y, 0.0, float(m) - 1.001)
    i = int(fx)
    j = int(fy)
    a = fx - float(i)
    b = fy - float(j)
    return (arr[j, i] * (1.0 - a) + arr[j, i + 1] * a) * (1.0 - b) + (
        arr[j + 1, i] * (1.0 - a) + arr[j + 1, i + 1] * a
    ) * b

@wp.kernel
def _through(
    xs: wp.array2d[wp.vec4f],
    hs: wp.array2d[float],
    ps: wp.array2d[float],
    arr: wp.array2d[wp.vec3f],
    bs: wp.array2d[wp.vec3f],
    g: Gl,
    su: float,
    sv: float,
    lum: float,
    mist: float,
    bend: float,
    edge: float,
    shine: float,
    gather: float,
    wide: float,
    w: float,
):
    """light through the water. arr, bs: what stands behind it, sharp and soft ; su, sv: the star ; mist 1: so much air
    in the water that only the glow of the star comes through"""
    j, i = wp.tid()
    cov = wp.smoothstep(-0.0010, 0.0012, ps[j, i])
    if cov <= 0.0:
        return
    n = hs.shape[1]
    m = hs.shape[0]
    d = 2
    il = wp.max(i - d, 0)
    ir = wp.min(i + d, n - 1)
    ju = wp.max(j - d, 0)
    jd = wp.min(j + d, m - 1)
    px = 2.0 / g.width
    h = hs[j, i]
    e = float(2 * d) * px
    gx = (hs[j, ir] - hs[j, il]) / e
    gy = (hs[jd, i] - hs[ju, i]) / e
    lap = (hs[j, ir] + hs[j, il] + hs[jd, i] + hs[ju, i] - 4.0 * h) / ((float(d) * px) * (float(d) * px))
    u = (float(i) + 0.5) * px - 1.0
    v = (float(j) + 0.5 - g.height * 0.5) * px
    sl = wp.sqrt(gx * gx + gy * gy)
    x = (u + bend * gx / (1.0 + 0.35 * sl) + 1.0) / px - 0.5
    y = (v + bend * gy / (1.0 + 0.35 * sl)) / px + g.height * 0.5 - 0.5
    so = wp.smoothstep(0.12, 0.9, sl)
    back = tex(arr, x, y) * (1.0 - so) + tex(bs, x, y) * so
    du = u + bend * 1.6 * gx - su
    dv = v + bend * 1.6 * gy - sv
    r = wp.sqrt(du * du + dv * dv)
    gl = 1.50 * wp.exp(-r * r * 11.0) + (0.55 + 0.42 * wide) * wp.exp(-r * (3.9 - 1.5 * wide)) + 0.022 + 0.012 * wide
    foc = wp.clamp(1.0 - lap * gather, 0.16, 3.4)
    th = h / 0.035
    tr = vec3(wp.exp(-0.20 * th), wp.exp(-0.46 * th), wp.exp(-0.95 * th))
    glow = gold(gl * lum * foc * (0.16 + 1.25 * wp.exp(-1.05 * th)))
    c = wp.cw_mul(back, tr) * (foc * 1.06)
    mk = mist * (1.0 - wp.exp(-3.2 * th))
    c = c * (1.0 - mk) + glow * mk
    # the edge of water against the light: a dark line, a bright round one, a dark one again (edge: its radius)
    q = vec2(su - u, sv - v)
    ql = wp.length(q) + 1e-3
    fall = 0.085 + 1.30 * wp.exp(-ql * 2.7)
    wd = 0.5 + wp.clamp(0.5 + 1.3 * wp.noise(wp.uint32(97), vec3(u * 6.5, (v - g.slide) * 6.5, g.tau * 0.07)), 0.0, 1.3)
    x1 = ps[j, i] / (edge * wd)
    fall *= 0.16 + 1.25 * wp.pow(
        wp.clamp(
            0.5 + 1.35 * wp.noise(wp.uint32(101), vec3(u * 4.1, (v - g.slide) * 4.1, 3.0 + g.tau * 0.05)), 0.0, 1.0
        ),
        1.7,
    )
    br = wp.exp(-(x1 - 0.62) * (x1 - 0.62) * 22.0)
    dk = wp.exp(-(x1 - 0.16) * (x1 - 0.16) * 70.0) * 0.80 + wp.exp(-(x1 - 1.25) * (x1 - 1.25) * 16.0) * 0.50
    lit = 0.35 + 0.65 * wp.clamp(0.5 + 0.5 * (gx * q[0] + gy * q[1]) / ((sl + 0.05) * ql), 0.0, 1.0)
    c = c * (1.0 - wp.min(dk, 0.9)) + gold(br * fall * lum * shine * lit)
    ns = wp.normalize(vec3(-gx, -gy, 0.85))
    ls = wp.normalize(vec3(q[0] / ql, q[1] / ql, 0.55))
    hl = wp.normalize(ls + vec3(0.0, 0.0, 1.0))
    sp = wp.pow(wp.max(wp.dot(ns, hl), 0.0), 40.0) * wp.smoothstep(0.22, 0.8, sl)
    c = c + gold(sp * fall * lum * 0.8)
    xs[j, i] = xs[j, i] + vec4(c[0], c[1], c[2], 1.0) * (cov * w)

@final
@dataclass(frozen=True, slots=True)
class Splats:
    """drops that the tongues throw ahead: place across, birth (frame), way they gain, radius"""

    u: F64
    t: F64
    a: F64
    r: F64

@final
@dataclass(frozen=True, slots=True)
class Holes:
    """holes that tear open: place across, birth, radius"""

    u: F64
    t: F64
    r: F64

@final
@dataclass(frozen=True, slots=True)
class Threads:
    """threads that stay behind: place across, birth, length, width"""

    u: F64
    t: F64
    v: F64
    w: F64

@final
@dataclass(frozen=True, slots=True)
class Flung:
    """streaks past the lens: angle, distance from the star, birth, radius, light"""

    a: F64
    r: F64
    t: F64
    s: F64
    lum: F64

ND: Final[int] = 110
NH: Final[int] = 13
NT: Final[int] = 13
NF: Final[int] = 90
_rg: Final[np.random.Generator] = np.random.default_rng(606)  # the order of the calls below decides the picture
_D: Final[Splats] = Splats(
    u=_rg.uniform(-1, 1, ND),
    t=402.8 + 3.3 * _rg.random(ND) ** 0.8,
    a=0.03 + 0.30 * _rg.random(ND) ** 1.6,
    r=np.exp(_rg.normal(np.log(0.0030), 0.60, ND)).clip(0.0011, 0.011),
)
_O: Final[Holes] = Holes(
    u=np.linspace(-0.93, 0.95, NH) + _rg.uniform(-0.07, 0.07, NH),
    t=np.array([413.3, 414.9, 413.9, 415.7, 414.4, 416.4, 415.2, 413.6, 416.0, 414.1, 415.4, 414.7, 416.7])[
        _rg.permutation(13)
    ],
    r=0.045 + 0.13 * _rg.random(NH) ** 1.5,
)
_T: Final[Threads] = Threads(
    u=np.sort(_rg.uniform(-1.0, 1.0, NT)),
    t=413.4 + 2.6 * _rg.random(NT),
    v=0.020 + 0.034 * _rg.random(NT),
    w=0.0055 + 0.0070 * _rg.random(NT) ** 1.4,
)
_F: Final[Flung] = Flung(
    a=_rg.uniform(0, 2 * np.pi, NF),
    r=0.05 + 0.30 * _rg.random(NF) ** 0.7,
    t=406.25 + 1.5 * _rg.random(NF) ** 1.3,
    s=np.exp(_rg.normal(np.log(0.0085), 0.55, NF)).clip(0.003, 0.034),
    lum=0.10 + 0.85 * _rg.random(NF) ** 2.2,
)

def through(*p: tuple[float, float]) -> Callable[[float | F64], F64]:
    """smooth curve through points (frame, value)"""
    q = PchipInterpolator([a for a, _ in p], [b for _, b in p])
    return lambda t: np.asarray(q(t), float)

def smooth(t: float, *p: tuple[float, float]) -> float:
    """the same at one place; before the first and after the last point it stands still"""
    return float(through(*p)(min(max(t, p[0][0]), p[-1][0])))

# how far the water on the glass has slid down, and the line down to which it is torn
_SL: Final[Callable[[float | F64], F64]] = through(
    (405.0, -0.1), (408.0, 0.0), (410.0, 0.11), (413.0, 0.25), (417.0, 0.39), (421.0, 0.52)
)
_YD: Final[Callable[[float | F64], F64]] = through(
    (411.8, -0.62),
    (413.0, -0.47),
    (414.0, -0.31),
    (415.0, -0.14),
    (416.0, 0.03),
    (417.0, 0.19),
    (418.0, 0.33),
    (419.0, 0.46),
    (420.4, 0.62),
)

@wp.kernel
def _fling(
    xs: wp.array2d[wp.vec4f], arr: wp.array[wp.vec4f], bs: wp.array[wp.vec2f], n: int, width: float, height: float
):
    """what is thrown past the lens by the hit: soft streaks of light, away from the star. arr: from, to (u,v) ; bs:
    radius, light"""
    j, i = wp.tid()
    u = (float(i) + 0.5) / width * 2.0 - 1.0
    v = (float(j) + 0.5 - height * 0.5) / width * 2.0
    lum = wp.float32(0.0)
    for k in range(n):
        a = arr[k]
        dx = a[2] - a[0]
        dy = a[3] - a[1]
        t = wp.clamp(((u - a[0]) * dx + (v - a[1]) * dy) / (dx * dx + dy * dy + 1e-9), 0.0, 1.0)
        ex = u - a[0] - dx * t
        ey = v - a[1] - dy * t
        r = wp.sqrt(ex * ex + ey * ey) / bs[k][0]
        if r < 1.0:
            lum += bs[k][1] * wp.pow(1.0 - r * r, 1.7)
    c = gold(lum)
    x = xs[j, i]
    xs[j, i] = vec4(x[0] + c[0], x[1] + c[1], x[2] + c[2], x[3])

def between(a: tuple[float, float], b: tuple[float, float], m: float) -> tuple[float, float]:
    return a[0] * m + b[0] * (1 - m), a[1] * m + b[1] * (1 - m)

def glass(width: int, height: int, cam: Cam, f: int, back: F32) -> F32 | None:
    """back (H,W,3): what stands behind the water at film frame f -> premultiplied RGBA of the water on the lens, or
    None"""
    if not 402 <= f <= 420:
        return None

    def star(k: int) -> tuple[float, float]:
        e = cam.view(k) @ np.array([0, 900, 150.0, 1.0])
        fpx = cam.fpx(k)
        c = cam.centre(k)
        return (c[0] + e[0] / -e[2] * fpx) / width * 2 - 1, (c[1] - e[1] / -e[2] * fpx - height / 2) / width * 2

    a, b = star(408), star(410)
    x = wp.zeros((height, width), dtype=vec4, device=DEV)
    hm = wp.zeros((height, width), dtype=float, device=DEV)
    pm = wp.zeros((height, width), dtype=float, device=DEV)

    def up(q: F32) -> wp.array2d[wp.vec3f]:
        return wp.array2d(np.ascontiguousarray(q.astype("f4")), dtype=vec3, device=DEV)

    a_, b_ = up(back), up(f32(cv2.GaussianBlur(back.astype("f4"), (0, 0), 7 * width / 1920)))
    # the glass is close: it is given a shorter shutter than the world, so its edges stay round lines
    ks, sh = (36, 0.34) if f <= 406 else (24, 0.24) if f <= 409 else (20, 0.15)
    for k in range(ks):
        t = f + ((k + 0.5) / ks - 0.5) * sh
        g = Gl()
        g.width, g.height, g.tau = float(width), float(height), float(t)
        near = smooth(
            t, (400.5, 0.72), (402.6, 1.0), (403.6, 1.35), (404.6, 2.05), (405.5, 3.6), (406.2, 6.4), (407.0, 13.0)
        )
        g.s = near
        g.y0 = smooth(
            t,
            (401.4, -0.60),
            (402.6, -0.49),
            (403.6, -0.41),
            (404.6, -0.29),
            (405.35, -0.05),
            (405.9, 0.44),
            (406.7, 1.6),
        )
        g.af = 0.200 * near**0.60
        g.rw = 0.0062 * near**0.78
        g.on_a = 1.0 if t < 407.0 else 0.0
        m = ss_(409.0, 407.3, t)
        g.cu, g.cv = between(a, b, m)
        g.st = 0.50 + 1.55 * (1 - math.exp(-max(t - 406.2, 0) / 1.7))
        g.fill = smooth(t, (406.15, 0.0), (406.5, 0.55), (406.9, 1.9), (421.0, 3.0))
        g.w_c = ss_(408.6, 411.2, t)
        g.w_b = 1 - g.w_c
        g.slide = float(_SL(t))
        g.hf = smooth(t, (406.0, 0.050), (408.0, 0.046), (410.0, 0.036), (413.0, 0.021), (416.0, 0.013), (420.0, 0.009))
        g.tear = ss_(411.8, 413.2, t)
        g.yd = float(_YD(min(max(t, 411.8), 420.4)))
        al = t - _D.t
        own = near * np.clip(al, 0, None)
        y = np.full(ND, g.y0 + g.af * 0.8) + _D.a * own * 0.55
        ds = np.stack(
            [
                _D.u * np.minimum(near / 2.05, 2.2) ** 0.55,
                y,
                np.where((al > 0) & (t < 407.3), _D.r * near**0.92 * np.clip(al * 3, 0, 1), 0),
            ],
            1,
        )
        ds = ds[(ds[:, 2] > 0) & (ds[:, 1] < 0.6) & (np.abs(ds[:, 0]) < 1.2)]
        ag = t - _O.t
        o_all = np.stack(
            [
                _O.u,
                _YD(_O.t) + 0.115 + (g.slide - _SL(_O.t)),
                np.where(ag > 0, _O.r * (1 - np.exp(-np.clip(ag, 0, None) / 0.75)) + 0.02 * np.clip(ag, 0, None), 0),
                np.arange(NH) * 3.7,
            ],
            1,
        )
        at = np.clip(t - _T.t, 0, None)
        ts = np.stack(
            [
                _T.u,
                np.maximum((_T.v * 7.5) * np.clip(at / 1.6, 0, 1) * np.clip(1 - (at - 2.2) / 3.4, 0, 1), 0.004),
                _T.w * np.interp(t, [412, 415, 418, 420.4], [1.15, 1.0, 0.72, 0.0]),
                np.arange(NT) * 5.3,
            ],
            1,
        )

        def ar[T](q: Floats, t: type[T], wide: int) -> wp.array[T]:
            return wp.array(q.astype("f4") if len(q) else np.zeros((1, wide), "f4"), dtype=t, device=DEV)

        g.nd, g.nh, g.nt = len(ds), NH, NT
        _ = wp.launch(
            _height,
            dim=(height, width),
            inputs=[hm, pm, g, ar(ds, vec3, 3), ar(o_all, vec4, 4), ar(ts, vec4, 4)],
            device=DEV,
        )
        lum = smooth(
            t,
            (401.0, 1.1),
            (403.6, 1.5),
            (405.0, 3.1),
            (406.0, 4.0),
            (407.1, 3.6),
            (408.0, 2.6),
            (409.0, 1.9),
            (410.0, 1.4),
            (412.0, 1.05),
            (415.0, 0.95),
            (421.0, 0.9),
        )
        mist = smooth(
            t,
            (401.0, 0.30),
            (404.0, 0.42),
            (405.6, 0.55),
            (406.6, 0.92),
            (408.0, 1.0),
            (409.4, 1.0),
            (410.4, 0.74),
            (412.0, 0.36),
            (414.0, 0.20),
            (421.0, 0.12),
        )
        edge = float(g.rw * 1.5 if t < 406.3 else np.interp(t, [406.3, 408, 411, 421], [0.05, 0.030, 0.0165, 0.0145]))
        shine = smooth(
            t,
            (401.0, 1.3),
            (403.6, 0.85),
            (405.0, 0.34),
            (406.0, 0.25),
            (407.0, 0.45),
            (410.0, 0.6),
            (412.0, 2.3),
            (421.0, 2.3),
        )
        _ = wp.launch(
            kernel=_through,
            dim=(height, width),
            inputs=[
                x,
                hm,
                pm,
                a_,
                b_,
                g,
                float(g.cu),
                float(g.cv),
                lum,
                mist,
                smooth(t, (401.0, 0.16), (405.0, 0.22), (406.0, 0.20), (409.0, 0.15), (413.0, 0.10), (421.0, 0.08)),
                edge,
                shine,
                smooth(
                    t,
                    (401.0, 0.0004),
                    (405.5, 0.0006),
                    (406.3, 0.0022),
                    (407.0, 0.0058),
                    (409.0, 0.0052),
                    (411.0, 0.0030),
                    (421.0, 0.0026),
                ),
                smooth(t, (403.4, 0.0), (405.0, 0.85), (406.0, 1.15), (406.8, 1.0), (408.5, 0.9), (411.0, 0.0)),
                1.0 / ks,
            ],
            device=DEV,
        )
    if 406 <= f <= 410:

        def go(t: float) -> F64:
            return _F.r * np.exp(1.05 * np.clip(t - _F.t, 0, None))

        r0, r1 = go(f - 0.05), go(f + 0.05)
        on = (f - 0.05 > _F.t) & (r0 < 1.6)
        m = ss_(409.0, 407.3, f)
        cu, cv = between(a, b, m)
        ca, sa = np.cos(_F.a), np.sin(_F.a)
        a4 = np.stack([cu + ca * r0, cv + sa * r0, cu + ca * r1, cv + sa * r1], 1)[on].astype("f4")
        b2 = np.stack(
            [
                _F.s * (0.6 + 4.2 * r1),
                _F.lum * smooth(f, (406.0, 0.75), (407.0, 0.80), (408.0, 0.46), (409.0, 0.24), (410.0, 0.08)),
            ],
            1,
        )[on].astype("f4")
        if len(a4):
            _ = wp.launch(
                kernel=_fling,
                dim=(height, width),
                inputs=[
                    x,
                    wp.array(a4, dtype=vec4, device=DEV),
                    wp.array(b2, dtype=vec2, device=DEV),
                    len(a4),
                    float(width),
                    float(height),
                ],
                device=DEV,
            )
    r_ = x.numpy()
    q = (
        smooth(
            f,
            (402, 0.4),
            (403, 0.6),
            (404, 1.2),
            (405, 2.8),
            (406, 5.5),
            (407, 3.2),
            (408, 1.4),
            (409, 0.8),
            (410, 0.6),
            (421, 0.5),
        )
        * width
        / 1920
    )
    return f32(cv2.GaussianBlur(r_, (0, 0), q)) if q > 0.3 else r_

# ---------------------------------------------------------------- a frame
@wp.kernel
def _thin(
    ps: wp.array[wp.vec3f],
    vs: wp.array[wp.vec3f],
    ss: wp.array[float],
    op: wp.array[float],
    vm: wp.array[wp.mat44f],
    q: s24.Q,
    limit: float,
    coc: float,
    focus: float,
    ns: wp.array[float],
):
    """long thin streaks go to the line drawer, round soft drops stay with the shared engine"""
    i = wp.tid()
    o = op[i]
    ns[i] = 0.0
    if o <= 0.0:
        return
    e = wp.transform_point(vm[vm.shape[0] // 2], ps[i])
    z = wp.max(-e[2], q.z0)
    r = ss[i] * q.focal / z
    b = coc * wp.abs(1.0 / z - 1.0 / focus)
    if s24.streak(vm, q, ps[i], vs[i]) > wp.max(limit, 14.0 * wp.sqrt(r * r + b * b)):
        ns[i] = o
        op[i] = 0.0

def on_the_lens(xs: F32, f: int, width: int, height: int, cam: Cam, zp: str) -> F32:
    """the drops of this frame stand behind the water on the lens and are bent with the picture"""
    from comp.engine import read_exr  # brings half of the compositing with it, and most frames have no water here

    pl = np.asarray(read_exr(zp)[0], "f4")
    pl = pl if pl.shape[:2] == (height, width) else cv2.resize(pl, (width, height), interpolation=cv2.INTER_AREA)
    k = glass(width, height, cam, f, np.maximum(pl * (1 - xs[..., 3:]) + xs[..., :3], 0))
    return (
        xs
        if k is None
        else np.concatenate([xs[..., :3] * (1 - k[..., 3:]) + k[..., :3], 1 - (1 - xs[..., 3:]) * (1 - k[..., 3:])], -1)
    )

LK: Final[Shine] = Shine(
    sun_col=(0.47, 0.265, 0.098),
    sky_col=(0.058, 0.029, 0.010),
    back_col=(0.026, 0.013, 0.0045),
    g=0.76,
    mixg=0.76,
    amb=1.0,
)

def draw(c: Canvas, drops: Drops, light: Light, sun: F64, shine: Shine, pct: int) -> None:
    """a pool of drops: what flies fast as lines, the rest as round soft ones"""
    q = outlook(c, light, sun, shine)
    if not c.ready:
        c.hide(drops, thick=shine.thick)
    coc, fo = s24.blur(c, shine)
    _ = wp.launch(
        kernel=_thin,
        dim=drops.n,
        inputs=[drops.pos, drops.vel, drops.size, drops.own, c.views, q, 60.0 * pct / 100, coc, fo, drops.far],
        device=DEV,
    )
    c.draw(drops, light, sun, shine)
    s24.streaks(c, drops, light, q, shine)

def spray(args: Sequence[str]) -> None:
    pct = opt(args, "--pct", PERCENT)
    n = opt(args, "--n", 1.0)
    ws, h = round(1920 * pct / 100), round(804 * pct / 100)
    cam = Cam.read(f"{R}/shots/S06/cam.json", ws, h, shutter=0.5)
    a, b = map(int, opt(args, "--frames", f"{plan06.F0}-{plan06.F1}").split("-"))
    fr = sorted({int(x) for x in opt(args, "--only", "").split(",")}) if "--only" in args else range(a, b + 1)
    out = opt(args, "--out", f"{R}/shots/S06/fx")
    prev = opt(args, "--prev", "")
    t0 = time.time()
    wave: Pool | None = None
    smoke: Smoke | None = None
    rain: Fall | None = None
    curtain: Pool | None = None
    sun = np.array(plan06.SUN)
    for f in fr:
        t = time.time()
        z = None
        zp = gate.frame("S06", f)
        zp = zp if os.path.exists(zp) and not prev else f"{prev or R + '/shots/_prev/S06'}/exr/{f:04d}.exr"
        r = np.random.default_rng(3)
        if os.path.exists(zp) and not 408 <= f <= 430:
            z = read_zc(zp, ws, h)  # while water runs over the lens the depth picture knows only that water
        c = Canvas(cam, f, z, near=0.45, far=1500.0, slices=120, dv=2, moments=48, cut=[plan06.CUT])
        if 385 <= f <= 406:
            wave = wave or Pool(9.2e6 * n, 1)
            base, lip = with_the_wave(f, r, n)
            d = wave.set(base if f < 406 else base.head(8))
            w = min(breaker(f).x[1], 420.0)
            y = plan06.crest(f)
            lt = Light((-w, min(y - 110, -20), -2), (w, y + 90, 165), max(w / 150.0, 1.2))
            smoke = smoke or Smoke()
            m_ = smoke.at(f)
            lt.add(d, f)
            lt.add(m_, f, thick=0.8)
            lt.solve(sun)
            c.hide(m_)
            c.draw(m_, lt, sun, replace(LK, g=0.70, soft=1, rmax=230.0 * pct / 100, ztol=3.0, moments=6))
            draw(c, d, lt, sun, replace(LK, glint=0.7), pct)
            if lip:  # the falling edge is the nearest thing in the picture: it asks no depth buffer
                if f >= 401:
                    lip.o = lip.o * float(
                        np.interp(f, [400, 401, 402, 403, 404, 405, 406], [1.0, 0.92, 0.78, 0.52, 0.30, 0.18, 0.10])
                    )
                curtain = curtain or Pool(7.1e6 * n, 3)
                d = curtain.set(lip)
                y = float(np.median(lip.p[:, 1]))
                lt = Light((-150, min(y - 40, -45), -1), (150, y + 45, 120), 1.4)
                lt.add(d, f)
                lt.solve(sun)
                keep = c.coarse
                c.coarse = wp.full(keep.shape, 1e9, dtype=float, device=DEV)
                dim = replace(
                    LK,
                    sun_col=(0.185, 0.103, 0.037),
                    sky_col=(0.030, 0.0150, 0.0052),
                    back_col=(0.012, 0.006, 0.002),
                    glint=0.5,
                )
                draw(c, d, lt, sun, dim, pct)
                c.coarse = keep
        if f >= 409:
            rain = rain or Fall(int(4.2e6 * n))
            d = rain.at(f, cam)
            y = float(cam.pos(f)[1])
            lt = Light((-70, y - 3, -1), (70, y + 130, 60), 1.6)
            lt.add(d, f)
            lt.solve(sun)
            near = replace(
                LK, sun_col=(0.70, 0.44, 0.20), g=0.74, glint=1.6, fstop=2.0, focus=48.0, rmax=26.0 * pct / 100
            )
            draw(c, d, lt, sun, near, pct)
            c.draw(d, lt, sun, replace(LK, mirror=0.34))
        xs = c.rgba()
        if 402 <= f <= 420:
            xs = on_the_lens(xs, f, ws, h, cam, zp)
        write_exr(f"{out}/{f:04d}.exr", xs)
        say("SPRAY", f, round(time.time() - t, 2), "cover", round(float(xs[..., 3].mean()), 3))
    say("TOTAL", round(time.time() - t0, 1), "s  most memory used", wp.get_mempool_used_mem_high(DEV) // 2**20, "MB")

def main(args: Sequence[str]) -> None:
    """args: as on the command line, also from blender/lib/layers.py"""
    if args[0] != "sheets":
        spray(args)
        return
    t = time.time()
    for f in range(385, plan06.CUT + 1):
        sheet(f)
    say("SHEETS", 385, plan06.CUT, round(time.time() - t, 1), "s")

if __name__ == "__main__":
    main(sys.argv[1:])
