from __future__ import annotations

from collections.abc import Callable, Collection
import hashlib
import math
import os
import sys
from typing import TYPE_CHECKING, Final, NamedTuple, final, overload

from blender.lib import gpuslot
from common.kinds import F32, F64, Bools, Ints, Point
from common.paths import ROOT
from common.say import say

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    import warp as wp

N: Final[int] = 10240
D: Final[float] = 0.93
RATIO: Final[float] = 8.0  # on average one person on every hexagon .93 m wide
W: Final[float] = math.sqrt(N * D * D * math.sqrt(3) / 2 / RATIO)
H: Final[float] = W * RATIO  # the full stroke, 31 x 248 m
START: Final[int] = 1667  # the cut to the view from above
FULL: Final[int] = 1689  # the downbeat on which the stroke stands
OFF: Final[int] = 1711  # all out together
ON: Final[int] = 1722  # on again
LAST: Final[int] = 1733  # the last frame
K: Final[float] = 0.573
# the land they come from
FX: Final[float] = 1010.0 * K
FY: Final[float] = 470.0 * K
CYC: Final[int] = 45  # drawings of the walk
# height of the camera at the cut, on the downbeat, at the end
D0: Final[float] = 143.0
D1: Final[float] = 352.0
D2: Final[float] = 445.5

@overload
def ss(a: float, b: float, x: float) -> float: ...
@overload
def ss(a: float, b: float, x: F64) -> F64: ...
@overload
def ss(a: F64, b: F64, x: float) -> F64: ...
def ss(a: float | F64, b: float | F64, x: float | F64) -> float | F64:
    t: float | F64 = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

class View(NamedTuple):
    """The camera of the second picture: distance to the ground in the middle, tilt and turn (radians), how far north
    it looks, lens."""

    distance: float
    tilt: float
    turn: float
    north: float
    lens: float

def above(f: int) -> View:
    """the camera of the second picture, one single rise: from a slant over the villages up to the zenith, where the
    stroke all but fills the height of the picture on the downbeat; then it goes on rising, slowly"""
    u = np.clip((f - START) / (FULL - 1 - START), 0, 1)
    e = 1 - (1 - u) ** 2.4
    t = max(0.0, f - FULL)
    n = LAST - FULL
    v = (D2 - D1) / n / 0.88
    d = D0 + (D1 - D0 - v * (FULL - START)) * e + v * (min(f, FULL) - START) + v * t * (1 - 0.12 * t / n)
    return View(d, math.radians(64 * (1 - e)), math.radians(-24 * (1 - e)), 18 * K * (1 - e), 26.0)

def pitch(f: int) -> float:
    # pixels per metre at the height of the lamps, in a picture 1920 wide
    return above(f).lens / 36 * 1920 / (above(f).distance - 2.3)

# how many times closer they stand on the axis of the stroke than at its edge
DENSE: Final[float] = 4.2
# how wide that heart is, share of the width
CORE: Final[float] = 0.27

def core(x: F64) -> F64:
    return np.exp(-((np.asarray(x, float) / (CORE * W)) ** 2))

def room(x: F64) -> F64:
    """how much room a person takes at the distance x from the axis: least in the middle, twice as much at the edge.
    On average D"""
    q = np.linspace(-W / 2, W / 2, 400)

    def rho(t: F64) -> F64:
        return 1 + (DENSE - 1) * core(t)

    return D * np.sqrt(rho(q).mean() / rho(x))

def stand(r: np.random.Generator, w: float, h: float, rounds: int = 16) -> F64:
    """points as people stand in a crowd that presses towards its middle: spread at random, then everybody makes the
    little room that belongs to the place. Nobody touches, there are no rows"""
    q = np.linspace(-w / 2, w / 2, 800)
    den = 1 / (room(q) ** 2 * 0.8660)
    c = np.r_[0, np.cumsum((den[1:] + den[:-1]) / 2)]
    n = int(den.mean() * w * h)
    xs = np.stack([np.interp(r.random(n), c / c[-1], q), (r.random(n) - 0.5) * h], 1)
    for _ in range(rounds):
        s = room(xs[:, 0])
        p = cKDTree(xs).query_pairs(1.16 * s.max(), output_type="ndarray")
        d = xs[p[:, 0]] - xs[p[:, 1]]
        ls = np.linalg.norm(d, axis=1) + 1e-6
        rs = 0.58 * (s[p[:, 0]] + s[p[:, 1]])
        i = ls < rs
        p, d, ls, rs = p[i], d[i], ls[i], rs[i]
        q_ = (d / ls[:, None]) * ((rs - ls) * 0.30)[:, None]
        np.add.at(xs, p[:, 0], q_)
        np.add.at(xs, p[:, 1], -q_)
    return xs + r.normal(size=xs.shape) * 0.060 * room(xs[:, 0])[:, None]

def wave1(r: np.random.Generator, n: int, lo: float, hi: float) -> Callable[[F64], F64]:
    """a smooth random function of one number, about -1..1"""
    k = 2 * np.pi / np.exp(r.uniform(np.log(lo), np.log(hi), n))
    p = r.uniform(0, 2 * np.pi, n)
    return lambda x: np.sin(np.asarray(x)[..., None] * k + p).sum(-1) / math.sqrt(n / 2) * 0.6

def waves(r: np.random.Generator, n: int, lo: float, hi: float) -> Callable[[F64, float], F64]:
    """a smooth random potential: gradient at points X"""
    lam = np.exp(r.uniform(np.log(lo), np.log(hi), n))
    a = r.uniform(0, 2 * np.pi, n)
    k_ = np.stack([np.cos(a), np.sin(a)], 1) * (2 * np.pi / lam)[:, None]
    ph = r.uniform(0, 2 * np.pi, n)
    return lambda x, amp: (
        -(np.sin(x @ k_.T + ph)[..., None] * k_[None] * (lam / (2 * np.pi))[None, :, None]).sum(1)
        * amp
        / math.sqrt(n / 2)
    )

def places(r: np.random.Generator) -> tuple[F64, F64, F64]:
    """where the lamps stand at the end: exactly N places, and how far out each one lies, sideways and lengthwise (1 =
    the edge). The outline is only where the crowd ends: it wavers by half a step, nobody has cut it.
    She has a little room in the middle"""
    xs = stand(r, W + 14, H + 22)
    g = waves(r, 22, 14, 44)
    xs = xs + g(xs, 0.17)
    xs = xs[np.hypot(*xs.T) > 1.05]
    a, b = [wave1(r, 9, 5, 26) for _ in "12"]
    c, d = [wave1(r, 6, 4, 14) for _ in "12"]
    n = len(xs)
    x, y = xs.T  # here a little closer, there a little looser
    ex = np.where(x > 0, a(y), b(y)) * 0.78 + r.normal(size=n) * 0.42
    ey = np.where(y > 0, c(x), d(x)) * 1.0 + r.normal(size=n) * 0.6
    u, v = (np.abs(x) + ex) / (W / 2), (np.abs(y) + ey) / (H / 2)
    i = np.argsort(np.maximum(u, v))[:N]
    return xs[i], u[i], v[i]

# who has arrived when: from the downbeat on the stroke grows as fast as the camera rises, so in the picture it keeps
# its size (735 pixels high, 685 at the end) while more and more people find their place in it.
# Six in ten stand on the downbeat, nearly nine at the cut; the others are still on the way
COME: Final[F64] = np.array(
    [(0.620 + 0.0079 * t - 0.000052 * t * t, FULL + t) for t in range(0, 45, 4)]
    + [(0.915, 1751), (0.937, 1769), (0.965, 1802), (0.99, 1842), (1.0, 1882)],
    float,
)

def _walk(t: F64) -> F64:
    """steps that are left, t frames before somebody stands: a steady pace, and five frames to stop"""
    t = np.maximum(t, 0)
    return np.where(t < 5, t * t / 10, t - 2.5)

@final
class Flow:
    def __init__(self, seed: int = 5) -> None:
        r = np.random.default_rng(seed)
        for _ in "12":
            _ = r.normal(size=N)
        _ = r.random(N)
        w = np.random.default_rng(seed + 51)
        self.stroke, su, sv = places(w)
        k = 1 / K  # r draws the land and the streams, w the stroke and its people
        nx = int(math.sqrt(N * FX / FY))
        ny = math.ceil(N / nx)
        i, j = np.meshgrid(np.arange(nx), np.arange(ny))
        q = np.stack([((i.ravel() + 0.5) / nx - 0.5) * FX * k, ((j.ravel() + 0.5) / ny - 0.5) * FY * k], 1)[:N]
        q = q + r.normal(size=q.shape) * 2.6
        g1, g2, g3 = waves(r, 26, 95, 210), waves(r, 30, 34, 70), waves(r, 40, 12, 24)
        q = q + g1(q, 17.0)
        q = q + g2(q, 8.5)
        q = q + g3(q, 1.8)
        q = q + r.normal(size=q.shape) * 0.55
        self.home: F64 = q * K  # lights drift into lanes and squares
        # who goes where: keep the order of heights, the left goes to the left. Columns of the land -> columns of the
        # stroke
        ox = np.argsort(q[:, 0] + r.normal(size=N) * 14)
        sx = np.argsort(self.stroke[:, 0])
        nb = 8
        m = N // nb
        to = np.zeros(N, int)
        for b in range(nb):
            a = ox[b * m : (b + 1) * m]
            c = sx[b * m : (b + 1) * m]
            to[a[np.argsort(q[a, 1] + r.normal(size=m) * 10)]] = c[np.argsort(self.stroke[c, 1])]
        self.goal: F64 = self.stroke[to]
        su, sv = su[to], sv[to]
        v = self.goal - self.home
        d = np.linalg.norm(v, axis=1)
        u = r.random(N)
        far = np.clip(d / (480 * K), 0, 1)
        # whole villages set out earlier or later: a ragged front, no frame
        lag = waves(r, 18, 120, 330)(q, 1.0)[:, 0] * 2.1 + r.normal(size=N) * 1.1
        t1 = np.clip(
            FULL - 3.4 - (1 - far) ** 1.3 * 8.5 * u**0.7 + lag - 3.4 * np.clip(1 - su, 0, 1) ** 1.3,
            FULL - 15,
            FULL - 0.8,
        )
        self.t0: F64 = np.clip(t1 - (15 + 8 * far + 3 * r.random(N)) + lag * 0.8, START - 14, FULL - 9)
        # who comes late runs with the stream as well, but not up to the stroke: from out there they walk in, straight
        # at its edge or its end, at a steady pace, and stop when they stand in their place
        o_ = np.argsort(np.argsort(np.maximum(su, sv))) / N
        late = o_ > COME[0, 0]
        self.tf: F64 = t1 + np.where(late, w.uniform(0, 3, N), 0)
        self.t1: F64 = np.where(
            late, np.maximum(np.interp(o_, COME[:, 0], COME[:, 1]) + w.normal(size=N) * 1.3, FULL + 0.4), t1
        )
        self.ts: F64 = self.tf - 6
        end = sv > su
        to_q = -v / d[:, None]
        self.pace: F64 = np.exp(w.normal(size=N) * 0.40) * np.where(end, 1.5, 1.05)
        self.pace = np.where(late, np.minimum(self.pace, 0.72 * d / _walk(self.t1 - self.ts)), 0)
        run = np.clip(self.pace * _walk(self.t1 - FULL) / 28, 0, 1)[:, None]
        o = np.where(
            end[:, None],
            np.stack([0.75 * w.normal(size=N), np.sign(self.goal[:, 1])], 1),
            np.stack([np.sign(self.goal[:, 0]), 0.35 * w.normal(size=N)], 1),
        )
        o = o / np.linalg.norm(o, axis=1, keepdims=True) + to_q * run * 1.3
        self.o: F64 = o / np.linalg.norm(o, axis=1, keepdims=True)
        self.late: Bools = late
        self.trip: F64 = v + self.o * (self.pace * _walk(self.t1 - self.ts))[:, None]
        self.bend: F64 = (
            np.sin(q[:, 1] / 47 + 1.3) * 0.5 + np.sin(q[:, 0] / 83 + q[:, 1] / 61) * 0.6 + r.normal(size=N) * 0.10
        ) * 0.22
        self.drift: F64 = np.stack([np.sin(q[:, 1] / 60), np.cos(q[:, 0] / 70)], 1) * 0.10 * K
        self.w: F64 = w.uniform(0, 2 * np.pi, (N, 2))
        self.sw: F64 = w.uniform(2 * np.pi / 70, 2 * np.pi / 44, N)
        # every lamp is its own: most are amber, some burn low and red, a few are nearly white. On the axis they are
        # more alike, and burn brighter once they stand there (light())
        g = waves(w, 14, 7, 30)(self.goal, 1.0)[:, 0]
        self.co: F64 = core(self.goal[:, 0])
        self.amp: F64 = np.clip(np.exp((w.normal(size=N) * 0.50 + 0.13 * g) * (1 - 0.62 * self.co) - 0.06), 0.26, 2.9)
        u = w.random(N)
        self.hue: F64 = np.where(
            u < 0.13, w.uniform(-1, -0.55, N), np.where(u < 0.23, w.uniform(0.6, 1, N), w.normal(size=N) * 0.17)
        )
        self.beat: F64 = w.normal(size=N)
        # and every bearer: kind of person, size, light in the right hand or in the left, how far they turn round when
        # they have arrived
        self.kind: Ints = w.integers(0, 5, N)
        self.size: F64 = np.where(
            w.random(N) < 0.07, w.uniform(0.62, 0.76, N), np.clip(w.normal(0.985, 0.055, N), 0.84, 1.1)
        )
        self.flip: F64 = np.where(w.random(N) < 0.42, -1.0, 1.0)
        self.turn: F64 = np.clip(w.normal(size=N) * 0.75, -1.7, 1.7)
        self.step: Ints = w.integers(0, CYC, N)
        self.tone: F64 = w.random(N)

    def at(self, f: float) -> F64:
        """positions of the lamps (N,2) at film frame f"""
        x = np.clip((f - self.t0) / (self.tf - self.t0), 0, 1)
        g = (x**2.1 / (x**2.1 + (1 - x) ** 1.75 + 1e-12))[:, None]
        n = np.stack([-self.trip[:, 1], self.trip[:, 0]], 1)
        sway = np.sin(self.w + (f - START) * self.sw[:, None]) * 0.045 * g**6
        gone = (self.pace * (_walk(self.t1 - self.ts) - _walk(self.t1 - np.maximum(f, self.ts))))[:, None]
        return (
            self.home
            + self.trip * g
            - self.o * gone
            + n * (self.bend[:, None] * np.sin(np.pi * g) * (1 - g * 0.35))
            + self.drift * (f - START) * (1 - g)
            + sway
        )

    def light(self, f: int) -> F64:
        """how bright every lamp is: they glow on the way, hold back while the stroke closes, flare on the downbeat
        and stay bright, one breath runs up the stroke from the feet to the head, all go out together, and the light
        comes back from below in four frames"""
        y = (self.at(f)[:, 1] * pitch(f) + 368) / 736
        j = self.beat
        in_ = ss(self.t1 - 2.5, self.t1 + 0.3, f)
        level = (
            (1 - 0.50 * ss(1682, FULL, f)) * (1 - in_)
            + (1 + 0.65 * ss(1675, 1682, f))
            * (0.50 if f < FULL - 1 else 0.74 if f < FULL else 1 + 0.95 * math.exp(-(f - FULL) / 3.6))
            * in_
            + np.where(self.late, 0.5 * np.exp(-np.maximum(0, f - self.t1) / 3.0) * (f >= self.t1), 0)
        )
        v = 0.82 + 0.18 * ss(START, FULL, f)
        if FULL <= f < OFF + 1:
            q = -0.12 + 1.26 * (f - FULL) / (OFF - 1 - FULL) + 0.020 * j - y
            v = v * (1 - 0.17 * ss(FULL, FULL + 4, f)) + 1.40 * np.where(
                q < 0, np.exp(-((q / 0.045) ** 2)), np.exp(-((q / 0.125) ** 2))
            )
        v = v * level
        if f >= OFF:
            v = (
                0.020
                + (0.13 if f < OFF + 1 else 0) * np.exp(0.5 * j)
                + 0.10 * math.exp(-(f - OFF) / 1.6) * np.exp(0.6 * j)
            )
        if f >= ON - 1:
            a = f - (ON - 0.55 + 3.1 * np.clip(y, -0.1, 1.1) + 0.32 * j)
            v = np.where(a > 0, ss(0, 0.8, a) * (1.0 + 0.85 * np.exp(-np.maximum(0, a - 0.8) / 3.4)) * level, v)
        return v * self.amp * (1 + (0.88 * self.co - 0.12) * in_)

    def turns(self, ps: F64, f0: int) -> F64:
        """which way everybody looks, frame by frame: along their way; who has arrived looks round. -> cos and sin of
        the turn (0 = looks at -y), number of the drawing (the legs stop with their owner)"""
        n = len(ps)
        v: F64 = np.gradient(ps, axis=0)
        u = self.trip / np.linalg.norm(self.trip, axis=1, keepdims=True)
        cs = np.zeros((n, N, 3))
        for k in range(n):
            to: F64 = v[k]
            ls = np.linalg.norm(to, axis=1, keepdims=True)
            w = np.clip(ls / 0.25, 0, 1) * 0.5
            u = u * (1 - w) + to / (ls + 1e-6) * w
            u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
            y = np.arctan2(u[:, 0], -u[:, 1]) + self.turn * ss(self.t1, self.t1 + 14, f0 + k)
            cs[k] = np.stack(
                [np.cos(y), np.sin(y), np.floor(np.minimum(f0 + k, self.t1 + 1)) - f0 + 4 * CYC + self.step], 1
            )
        return cs

# the glow of the lights on the land: metres, pixels
MW: Final[float] = 1200.0 * K
MH: Final[float] = 520.0 * K
MX: Final[int] = 1200
MY: Final[int] = 520

def mist(m: F64) -> F64:
    """the damp air above the lamps: m = lamps in every cell of the land picture -> (heart, body, halo), what the air
    gives back of their light. The heart grows faster than the number of lamps: a single one leaves nothing, a
    thousand blaze"""
    a, b, c, d = [gaussian_filter(m, q, truncate=5) for q in (1.5, 3.2, 9.0, 26.0)]
    return np.stack([(a * 0.45 + b * 0.55) ** 1.55, b * 0.5 + c * 0.5, c * 0.35 + d * 0.65], -1)

class Haze(NamedTuple):
    tint: Point
    strength: float

# colour and strength of heart, body and halo
MIST: Final[tuple[Haze, Haze, Haze]] = (
    Haze((1.0, 0.82, 0.54), 0.15),
    Haze((1.0, 0.58, 0.22), 0.17),
    Haze((1.0, 0.42, 0.12), 0.24),
)

# the ground of the stroke itself: metres, metres per pixel
GW: Final[float] = 96.0
GH: Final[float] = 264.0
GC: Final[float] = 0.125
# where the bearer stands, seen from the lamp (looks at -y, lamp in the right hand)
BODY: Final[tuple[float, float]] = (0.415, 0.150)

def _ground() -> wp.Kernel[...]:
    """the light of the lamps on the sand among the people, worked out on the graphics card. A lamp hangs 2.25 m high,
    a person is 1.7 m tall: whoever stands nearer than three quarters of the way to a lamp hides it"""
    import warp as wp

    wp.config.quiet = True
    wp.init()
    s_ = 96
    vecs = wp.types.vector(length=s_, dtype=float)

    @wp.kernel
    def shine(
        lg: wp.uint64,
        bg: wp.uint64,
        ls: wp.array[wp.vec3f],
        shades: wp.array[wp.vec3f],
        bs: wp.array[wp.vec3f],
        zs: wp.array[float],
        x0: float,
        y0: float,
        c: float,
        r0: float,
        out: wp.array2d[wp.vec3f],
        head: wp.array2d[float],
    ):
        j, i = wp.tid()
        p = wp.vec3f(x0 + (float(i) + 0.5) * c, y0 - (float(j) + 0.5) * c, 0.0)
        hor = vecs()
        w = float(s_) / 6.2831853
        for q in wp.hash_grid_query(bg, p, r0 * 0.75):
            d = bs[q] - p
            s = wp.length(d)
            z = zs[q]
            if s > r0 * 0.75 or s < 1e-4:
                continue
            a = wp.atan2(d[1], d[0]) * w + float(s_)
            for part in range(2):
                r = wp.where(part == 0, 0.31, 0.15) * z
                t = wp.where(part == 0, 1.44, 1.70) * z / s
                h = wp.asin(wp.min(1.0, r / s)) * w
                k0 = int(wp.floor(a - h + 0.5))
                k1 = int(wp.floor(a + h + 0.5))
                for k in range(k0, k1):
                    m = k % s_
                    if hor[m] < t:
                        hor[m] = t
        e = wp.vec3f(0.0, 0.0, 0.0)
        g = wp.float32(0.0)
        for q in wp.hash_grid_query(lg, p, r0):
            d = ls[q] - p
            s = wp.length(d)
            if s > r0:
                continue
            z = 2.25
            f = (1.0 - wp.smoothstep(r0 * 0.72, r0, s)) * z / wp.pow(z * z + s * s, 1.5)
            m = int(wp.floor((wp.atan2(d[1], d[0])) * w + float(s_))) % s_
            t = z / wp.max(s, 1e-3)
            e += shades[q] * (f * wp.smoothstep(hor[m] * 0.90, hor[m] * 1.10 + 1e-4, t))
            g += shades[q][1] * (1.0 - wp.smoothstep(r0 * 0.72, r0, s)) * 0.75 / wp.pow(0.5625 + s * s, 1.5)
        out[j, i] = e
        head[j, i] = g

    return shine

def tint(h: F64) -> F64:
    """colour of a lamp from its number -1..1"""
    return np.stack(
        [np.ones_like(h), np.interp(h, [-1, 0, 1], [0.34, 0.57, 0.85]), np.interp(h, [-1, 0, 1], [0.075, 0.20, 0.57])],
        -1,
    )

def folder(out: str = ROOT + "/blender/shots/_cache/s19_flow") -> str:
    """where the pictures of this version of the streams lie"""
    return f"{out}_{hashlib.md5(open(__file__, 'rb').read()).hexdigest()[:10]}"

def build(d: str, f0: int = START - 2, f1: int = 1736, frames: Collection[int] | None = None) -> str:
    """everything the second picture reads: where every lamp is and how bright, who looks where (points.pc2 is made
    from it by S19.py), and pictures of light, one of each per frame: land (coarse, all of it), m = mist over it, and
    ground (fine, with shadows; g = on the sand, h = at the height of the heads)"""
    import OpenEXR
    import warp as wp

    if os.path.exists(d + "/ok"):
        return d
    os.makedirs(d, exist_ok=True)
    fs = Flow()
    fr = range(f0, f1 + 1)
    ps = np.stack([fs.at(f) for f in fr])
    a_all = np.stack([fs.light(f) for f in fr])
    cs = fs.turns(ps, f0)
    xs = np.concatenate([np.concatenate([ps, a_all[..., None]], -1), cs], 1).astype(np.float32)
    np.savez(d + "/flow.npz", X=xs, f0=f0, kind=fs.kind, size=fs.size, flip=fs.flip, tone=fs.tone, hue=fs.hue)
    gpuslot.take(need=5000)
    shine = _ground()
    dev = "cuda:0"

    def v3(a: F64) -> wp.array[wp.vec3f]:
        points: F32 = (np.c_[a, np.zeros(len(a))] if a.shape[1] == 2 else a).astype("f4")
        return wp.array(points, dtype=wp.vec3f, device=dev)

    nx, ny = int(GW / GC), int(GH / GC)
    r0 = 13.0
    lg, bg = [wp.HashGrid(128, 320, 1, device=dev) for _ in "12"]

    def exr(p: str, a: F64) -> None:
        OpenEXR.File(
            {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, {"RGB": a.astype("f2")}
        ).write(p)

    col = tint(fs.hue) / tint(np.zeros(1))
    grid: F64 = np.mgrid[-240:241, -240:241] * K
    rr: F64 = np.hypot(grid[1], grid[0])
    far = 2.25 / (2.25**2 + rr**2) ** 1.5 * ss(r0 * 0.72, r0, rr) * (1 - ss(90, 137, rr)) * 0.55
    n0 = 2 * np.pi / (D * D * 0.8660)  # lamps further off: a smooth rest, half of it hidden by people
    for k, f in enumerate(fr):
        if frames is not None and f not in frames:
            continue
        m = np.zeros((MY, MX))
        sub = (0,) if f > FULL else (-0.16, -0.08, 0, 0.08, 0.16)
        a = a_all[k] / len(sub)
        es = np.zeros((ny, nx, 3))
        gs = np.zeros((ny, nx))
        for t in sub:
            q = fs.at(f + t)
            x = ((q[:, 0] / MW + 0.5) * MX).astype(int)
            y = ((0.5 - q[:, 1] / MH) * MY).astype(int)
            ok = (x >= 0) & (x < MX) & (y >= 0) & (y < MY)
            np.add.at(m, (y[ok], x[ok]), a[ok])
            ok = (np.abs(q[:, 0]) < GW / 2 + r0) & (np.abs(q[:, 1]) < GH / 2 + r0)
            if not ok.any():
                continue
            c, s_ = cs[k][:, 0], cs[k][:, 1]
            bx, by = BODY[0] * fs.flip * fs.size, BODY[1] * fs.size
            b = q + np.stack([bx * c - by * s_, bx * s_ + by * c], 1)
            l_ = v3(q[ok])
            b_ = v3(b[ok])
            lg.build(l_, 3.0)
            bg.build(b_, 3.0)
            eo: wp.array2d[wp.vec3f] = wp.zeros((ny, nx), dtype=wp.vec3f, device=dev)
            ho: wp.array2d[float] = wp.zeros((ny, nx), dtype=float, device=dev)
            wp.launch(
                shine,
                dim=(ny, nx),
                inputs=[
                    lg.id,
                    bg.id,
                    l_,
                    v3((col * a[:, None])[ok]),
                    b_,
                    wp.array(fs.size[ok].astype("f4"), dtype=float, device=dev),
                    -GW / 2,
                    GH / 2,
                    GC,
                    r0,
                    eo,
                    ho,
                ],
                device=dev,
            )
            es += eo.numpy()
            gs += ho.numpy()
        q = 1 - 0.80 * ss(1680, 1689, f)
        g = (
            gaussian_filter(m, 1.3) * 0.55
            + gaussian_filter(m, 4.0, truncate=6) * 0.75
            + gaussian_filter(m, 13.0, truncate=8) * 0.45 * q
        )
        z: F64 = fftconvolve(m, far, mode="same")
        exr(f"{d}/{f:04d}.exr", np.stack([g, np.maximum(0, z) / n0, 0 * g], -1))
        exr(f"{d}/m{f:04d}.exr", mist(m))
        exr(f"{d}/g{f:04d}.exr", es / n0)
        exr(f"{d}/h{f:04d}.exr", np.repeat((gs / n0)[..., None], 3, 2))
    if frames is None:
        _ = open(d + "/ok", "w").write("1")
    say("flow", d)
    return d

if __name__ == "__main__" and "--build" in sys.argv:
    say(build(folder()))
