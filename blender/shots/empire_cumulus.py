from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import time
from typing import Final, NamedTuple, final

from blender.shots.cloud_kit import Cells, Heads
from common.gpu import wp
from common.kinds import F64, Floats, Point, Row
from common.say import say

import numpy as np

wp.config.quiet = True

type Field = wp.array3d[float]
type Column = wp.array[float]
# x0, x1, y0, y1, z1 (km) of the room a cloud grows in; its floor is the sea
type Box = tuple[float, float, float, float, float]

@final
@dataclass(slots=True, frozen=True)
class Climate:
    """The air a cloud stands in. shear: how much the wind grows over eight kilometres of height (m/s), still: height at
    which it stands still (km), hold: how firmly the masses are kept in their place, eddy: size of the motion that is
    left to them (km), base: height of the flat bottom (km), rh: dampness of the air, wet: how much water a cloud
    carries, sunl, eye: direction of the light and place of the lens as the cloud sees them"""

    shear: tuple[float, float] = (5.0, 0.0)
    still: float = 4.0
    hold: float = 0.0
    eddy: float = 1.4
    seed: float = 1.0
    rh: float = 0.62
    base: float = 0.9
    wet: float = 2.0
    cfl: float = 2.2
    k0: float = 0.35
    amp: float = 1.5
    sunl: Point = (-0.6, -0.6, 0.44)
    eye: Point = (0.0, -27.0, 0.18)
    verbose: bool = True

class Grown(NamedTuple):
    """A grown cloud as the start of another one: distance to its skin (km), corner of its box, size of its cells."""

    skin: Floats
    org: Point
    dx: float

class Levels(NamedTuple):
    """The air level by level: potential temperature, water, Exner function, pressure, water in a cloud, lack of it."""

    the: Column
    qe: Column
    ex: Column
    p: Column
    qc: Column
    ee: Column

# ------------------------------------------------------------------ the air: hydrostatic profile, saturation
CP: Final[float] = 1004.0
RD: Final[float] = 287.0
G0: Final[float] = 9.81

def air(
    nz: int, dz: float, base: float = 900.0, lapse: float = 3.6e-3, theta0: float = 300.0
) -> tuple[F64, F64, F64, F64, F64]:
    """environment on the levels of the grid: height, potential temperature, Exner function, pressure, saturation. base:
    height of the cloud base; lapse: rise of potential temperature per metre above it"""
    z = (np.arange(nz, dtype=float) + 0.5) * dz
    th = theta0 + np.maximum(z - base * 0.8, 0) * lapse
    p = np.zeros(nz)
    q = 101325.0
    pi_ = (q / 1e5) ** (RD / CP)
    last = 0.0
    for k in range(nz):
        pi_ -= G0 / (CP * th[k]) * (z[k] - last)
        last = z[k]
        p[k] = 1e5 * pi_ ** (CP / RD)
    ex = (p / 1e5) ** (RD / CP)
    t = th * ex

    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    return z, th, ex, p, 0.622 * es / (p - 0.378 * es)

@wp.func
def qsat(t: float, p: float) -> float:
    es = 611.2 * wp.exp(17.67 * (t - 273.15) / (t - 29.65))
    return 0.622 * es / (p - 0.378 * es)

@wp.func
def liquid(thl: float, qt: float, ex: float, p: float) -> float:
    """signed excess over saturation (kg/kg); positive = cloud water"""
    t = thl * ex
    q = qsat(t, p)
    g = 1.0 + 2.5e6 * 2.5e6 * q / (1004.0 * 461.5 * t * t)
    e = (qt - q) / g
    if e > 0.0:
        t2 = t + 2490.0 * e
        q2 = qsat(t2, p)
        r = (qt - e) - q2
        g2 = 1.0 + 2.5e6 * 2.5e6 * q2 / (1004.0 * 461.5 * t2 * t2)
        e = e + r / g2
    return e

# ------------------------------------------------------------------ transport
@wp.func
def at(a: wp.array3d[float], i: int, j: int, k: int) -> float:
    return a[wp.clamp(i, 0, a.shape[0] - 1), wp.clamp(j, 0, a.shape[1] - 1), wp.clamp(k, 0, a.shape[2] - 1)]

@wp.func
def tri(a: wp.array3d[float], x: float, y: float, z: float) -> float:
    i = int(wp.floor(x))
    j = int(wp.floor(y))
    k = int(wp.floor(z))
    u = x - float(i)
    v = y - float(j)
    w = z - float(k)
    c0 = wp.lerp(
        wp.lerp(at(a, i, j, k), at(a, i + 1, j, k), u), wp.lerp(at(a, i, j + 1, k), at(a, i + 1, j + 1, k), u), v
    )
    c1 = wp.lerp(
        wp.lerp(at(a, i, j, k + 1), at(a, i + 1, j, k + 1), u),
        wp.lerp(at(a, i, j + 1, k + 1), at(a, i + 1, j + 1, k + 1), u),
        v,
    )
    return wp.lerp(c0, c1, w)

@wp.func
def lohi(a: wp.array3d[float], x: float, y: float, z: float) -> wp.vec2f:
    i = int(wp.floor(x))
    j = int(wp.floor(y))
    k = int(wp.floor(z))
    lo = 1e30
    hi = -1e30
    for n in range(8):
        q = at(a, i + (n & 1), j + ((n >> 1) & 1), k + ((n >> 2) & 1))
        lo = wp.min(lo, q)
        hi = wp.max(hi, q)
    return wp.vec2(lo, hi)

@wp.func
def vel(u: wp.array3d[float], v: wp.array3d[float], w: wp.array3d[float], x: float, y: float, z: float) -> wp.vec3f:
    """velocity at a point given in cells, cell centres at whole numbers"""
    return wp.vec3(tri(u, x + 0.5, y, z), tri(v, x, y + 0.5, z), tri(w, x, y, z + 0.5))

@wp.kernel
def back(
    u: wp.array3d[float],
    v: wp.array3d[float],
    w: wp.array3d[float],
    a: wp.array3d[float],
    off: wp.vec3f,
    dt: float,
    out: wp.array3d[float],
):
    i, j, k = wp.tid()
    x = wp.vec3(float(i), float(j), float(k)) - off
    h = vel(u, v, w, x[0], x[1], x[2])
    m = x - h * (dt * 0.5)
    h = vel(u, v, w, m[0], m[1], m[2])
    s = x - h * dt + off
    out[i, j, k] = tri(a, s[0], s[1], s[2])

@wp.kernel
def fix(
    u: wp.array3d[float],
    v: wp.array3d[float],
    w: wp.array3d[float],
    a: wp.array3d[float],
    fw: wp.array3d[float],
    bk: wp.array3d[float],
    off: wp.vec3f,
    dt: float,
    out: wp.array3d[float],
):
    i, j, k = wp.tid()
    x = wp.vec3(float(i), float(j), float(k)) - off
    h = vel(u, v, w, x[0], x[1], x[2])
    m = x - h * (dt * 0.5)
    h = vel(u, v, w, m[0], m[1], m[2])
    s = x - h * dt + off
    r = lohi(a, s[0], s[1], s[2])
    c = fw[i, j, k] + 0.5 * (a[i, j, k] - bk[i, j, k])
    out[i, j, k] = wp.clamp(c, r[0], r[1])

# ------------------------------------------------------------------ forces, projection
@wp.kernel
def lift(
    w: wp.array3d[float],
    th: wp.array3d[float],
    qt: wp.array3d[float],
    the: wp.array[float],
    qe: wp.array[float],
    ex: wp.array[float],
    p: wp.array[float],
    dt: float,
):
    i, j, k = wp.tid()
    if k == 0:
        return
    b = 0.0
    for d in range(2):
        q = k - d
        if q >= th.shape[2]:
            continue
        e = liquid(th[i, j, q], qt[i, j, q], ex[q], p[q])
        ql = wp.max(e, 0.0)
        t = th[i, j, q] + 2490.0 / ex[q] * ql
        b += 0.5 * 9.81 * ((t - the[q]) / the[q] + 0.61 * (qt[i, j, q] - ql - qe[q]) - ql)
    w[i, j, k] = w[i, j, k] + dt * b

@wp.kernel
def walls(w: wp.array3d[float]):
    i, j, k = wp.tid()
    n = w.shape[2] - 1
    if k == 0 or k == n:
        w[i, j, k] = 0.0

@wp.kernel
def div(u: wp.array3d[float], v: wp.array3d[float], w: wp.array3d[float], out: wp.array3d[float]):
    i, j, k = wp.tid()
    out[i, j, k] = -(u[i + 1, j, k] - u[i, j, k] + v[i, j + 1, k] - v[i, j, k] + w[i, j, k + 1] - w[i, j, k])

@wp.func
def nb(p: wp.array3d[float], i: int, j: int, k: int) -> float:
    """neighbour: open sides (pressure 0 half a cell outside), closed floor and lid"""
    if k < 0 or k >= p.shape[2]:
        return p[i, j, wp.clamp(k, 0, p.shape[2] - 1)]
    if i < 0 or j < 0 or i >= p.shape[0] or j >= p.shape[1]:
        return -p[wp.clamp(i, 0, p.shape[0] - 1), wp.clamp(j, 0, p.shape[1] - 1), k]
    return p[i, j, k]

@wp.kernel
def gs(p: wp.array3d[float], r: wp.array3d[float], h2: float, om: float, col: int):
    i, j, k = wp.tid()
    k = 2 * k + ((i + j + col) & 1)
    if k >= p.shape[2]:
        return
    s = (
        nb(p, i - 1, j, k)
        + nb(p, i + 1, j, k)
        + nb(p, i, j - 1, k)
        + nb(p, i, j + 1, k)
        + nb(p, i, j, k - 1)
        + nb(p, i, j, k + 1)
    )
    p[i, j, k] = p[i, j, k] + om * ((s + h2 * r[i, j, k]) / 6.0 - p[i, j, k])

@wp.kernel
def resid(p: wp.array3d[float], r: wp.array3d[float], ih2: float, out: wp.array3d[float]):
    ci, cj, ck = wp.tid()
    s = 0.0
    for n in range(8):
        i = 2 * ci + (n & 1)
        j = 2 * cj + ((n >> 1) & 1)
        k = 2 * ck + ((n >> 2) & 1)
        q = (
            nb(p, i - 1, j, k)
            + nb(p, i + 1, j, k)
            + nb(p, i, j - 1, k)
            + nb(p, i, j + 1, k)
            + nb(p, i, j, k - 1)
            + nb(p, i, j, k + 1)
        )
        s += r[i, j, k] - (6.0 * p[i, j, k] - q) * ih2
    out[ci, cj, ck] = s * 0.125

@wp.kernel
def prolong(c: wp.array3d[float], p: wp.array3d[float]):
    i, j, k = wp.tid()
    p[i, j, k] = p[i, j, k] + tri(c, (float(i) - 0.5) * 0.5, (float(j) - 0.5) * 0.5, (float(k) - 0.5) * 0.5)

@wp.kernel
def grad(p: wp.array3d[float], a: wp.array3d[float], ax: int):
    i, j, k = wp.tid()
    if ax == 0:
        a[i, j, k] = (
            a[i, j, k] - (nb(p, i, j, k) - nb(p, i - 1, j, k))
            if i < p.shape[0]
            else a[i, j, k] - (nb(p, i, j, k) - p[i - 1, j, k])
        )
    elif ax == 1:
        a[i, j, k] = (
            a[i, j, k] - (nb(p, i, j, k) - nb(p, i, j - 1, k))
            if j < p.shape[1]
            else a[i, j, k] - (nb(p, i, j, k) - p[i, j - 1, k])
        )
    elif k > 0 and k < p.shape[2]:
        a[i, j, k] = a[i, j, k] - (p[i, j, k] - p[i, j, k - 1])

@final
class Poisson:
    """The pressure that keeps the air from being squeezed, on grids of half the size each (pressure, source)."""

    def __init__(self, n: Cells) -> None:
        self.levels: list[tuple[Field, Field]] = []
        while True:
            self.levels.append((wp.zeros(n, dtype=float), wp.zeros(n, dtype=float)))
            if min(n) <= 8 or any(q % 2 for q in n):
                break
            n = (n[0] // 2, n[1] // 2, n[2] // 2)

    def smooth(self, level: int, it: int, om: float = 1.15) -> None:
        p, r = self.levels[level]
        h2 = float(4**level)
        d = (p.shape[0], p.shape[1], (p.shape[2] + 1) // 2)
        for _ in range(it):
            wp.launch(gs, d, [p, r, h2, om, 0])
            wp.launch(gs, d, [p, r, h2, om, 1])

    def cycle(self, level: int = 0) -> None:
        if level == len(self.levels) - 1:
            self.smooth(level, 30, 1.6)
            return
        self.smooth(level, 2)
        p, r = self.levels[level]
        c, rc = self.levels[level + 1]
        wp.launch(resid, rc.shape, [p, r, 1.0 / float(4**level), rc])
        c.zero_()
        self.cycle(level + 1)
        wp.launch(prolong, p.shape, [c, p])
        self.smooth(level, 2)

# ------------------------------------------------------------------ first state
@wp.func
def hsh(i: int, j: int, k: int) -> float:
    a = (
        wp.uint32(i) * wp.uint32(1973)
        + wp.uint32(j) * wp.uint32(9277)
        + wp.uint32(k) * wp.uint32(26699)
        + wp.uint32(1013904223)
    )
    a = (a ^ (a >> wp.uint32(15))) * wp.uint32(2246822519)
    a = (a ^ (a >> wp.uint32(13))) * wp.uint32(3266489917)
    a = a ^ (a >> wp.uint32(16))
    return float(a & wp.uint32(16777215)) / 16777216.0

@wp.func
def vn(x: float, y: float, z: float) -> float:
    i = int(wp.floor(x))
    j = int(wp.floor(y))
    k = int(wp.floor(z))
    u = x - float(i)
    v = y - float(j)
    w = z - float(k)
    u = u * u * (3.0 - 2.0 * u)
    v = v * v * (3.0 - 2.0 * v)
    w = w * w * (3.0 - 2.0 * w)
    a = wp.lerp(wp.lerp(hsh(i, j, k), hsh(i + 1, j, k), u), wp.lerp(hsh(i, j + 1, k), hsh(i + 1, j + 1, k), u), v)
    b = wp.lerp(
        wp.lerp(hsh(i, j, k + 1), hsh(i + 1, j, k + 1), u),
        wp.lerp(hsh(i, j + 1, k + 1), hsh(i + 1, j + 1, k + 1), u),
        v,
    )
    return wp.lerp(a, b, w)

@wp.func
def fb(p: wp.vec3f, n: int) -> float:
    s = wp.float32(0.0)
    a = wp.float32(0.5)
    q = wp.vec3(p[0], p[1], p[2])
    for _i in range(n):
        s += a * (vn(q[0], q[1], q[2]) * 2.0 - 1.0)
        q = q * 2.03 + wp.vec3(7.1, 3.7, 5.3)
        a *= 0.5
    return s

@wp.func
def knobs(p: wp.vec3f, s: int) -> float:
    """round heads of unequal size, 0..1"""
    i = int(wp.floor(p[0]))
    j = int(wp.floor(p[1]))
    k = int(wp.floor(p[2]))
    a = wp.float32(0.0)
    for x in range(-1, 2):
        for y in range(-1, 2):
            for z in range(-1, 2):
                u, v, w = i + x, j + y, k + z
                c = wp.vec3(
                    float(u) + hsh(u + s, v, w), float(v) + hsh(u, v + s, w + 7), float(w) + hsh(u + 3, v, w + s)
                )
                r = 0.42 + 0.60 * hsh(u + s, v + 5, w + 11)
                e = wp.length(c - p) / r
                a = wp.max(a, wp.max(0.0, 1.0 - e * e) * r)
    return wp.min(a, 1.0)

@wp.kernel
def start(
    bs: wp.array2d[float],
    nb_: int,
    org: wp.vec3f,
    dx: float,
    seed: float,
    base: float,
    the: wp.array[float],
    qe: wp.array[float],
    ex: wp.array[float],
    p: wp.array[float],
    qc: wp.array[float],
    warm: float,
    knob: wp.vec2f,
    th: wp.array3d[float],
    qt: wp.array3d[float],
):
    """bs: x,y,z,r in km, wetness, warmth. The bubbles of a cloud, blended; below the base a column of damp air that
    only condenses above it"""
    i, j, k = wp.tid()
    x = org + wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5) * dx
    s = wp.float32(0.0)
    hot = wp.float32(0.0)
    ws = wp.float32(0.0)
    z = wp.max(x[2], base + 0.05)
    wob = fb(x * 1.1 + wp.vec3(seed, seed * 0.7, seed * 1.3), 4)
    d = wp.float32(0.0)
    for b in range(nb_):
        c = wp.vec3(bs[b, 0], bs[b, 1], bs[b, 2])
        r = bs[b, 3]
        q = wp.vec3(x[0] - c[0], x[1] - c[1], z - c[2])
        if q[2] < 0.0:
            q = wp.vec3(q[0], q[1], q[2] * 1.25)
        gap = wp.length(q) / r - 1.0 - 0.30 * wob
        w_ = wp.exp(-gap * 7.0)
        s += w_
        hot += w_ * bs[b, 4]
        ws += w_
        d += w_ * r
    hot = hot / wp.max(ws, 1e-9)
    rm = d / wp.max(ws, 1e-9)
    k1 = 0.0
    k2 = 0.0
    out = -wp.log(wp.max(s, 1e-12)) / 7.0
    if out < 1.2 and out > -1.2:
        y = (
            x
            + wp.vec3(fb(x * 1.7, 3), fb(x * 1.7 + wp.vec3(9.0, 2.0, 4.0), 3), fb(x * 1.7 + wp.vec3(2.0, 8.0, 5.0), 3))
            * 0.18
        )
        k1 = knobs(y / knob[0], 17) - 0.45
        k2 = knobs(y / (knob[0] * 0.47) + wp.vec3(0.3, 0.7, 0.2), 29) - 0.45
        out = out - knob[1] * knob[0] * (k1 + 0.5 * k2) / wp.max(rm, 0.2)
    m = wp.smoothstep(0.06 / wp.max(rm, 0.2), -0.06 / wp.max(rm, 0.2), out)
    core = wp.smoothstep(0.0, -0.55, out)
    hot = hot * (1.0 + 0.9 * k1 + 0.9 * k2)
    n2 = fb(x * 3.1 + wp.vec3(seed + 5.0, 1.0, 2.0), 4)
    t = warm * hot * (0.45 + 0.55 * core) * (1.0 + 0.7 * n2)
    th[i, j, k] = the[k] + 0.10 * n2 * m
    q0 = qe[k] * (1.0 + 0.05 * n2)
    # inside: saturated air plus cloud water; its warmth is stored so that the liquid potential temperature carries
    # the wanted buoyancy
    ts = (the[k] + t) * ex[k]
    ql = qc[k] * (0.55 + 0.45 * core)
    qv = qsat(ts, p[k])
    if x[2] < base:
        ql = 0.0
        qv = wp.min(qv, qe[k] * 0.0 + qc[0])
    th[i, j, k] = wp.lerp(the[k] + 0.10 * n2, the[k] + t - 2490.0 / ex[k] * ql, m)
    qt[i, j, k] = wp.lerp(q0, qv + ql, m)

@wp.kernel
def again(
    ss: wp.array3d[float],
    so: wp.vec3f,
    sdx: float,
    org: wp.vec3f,
    dx: float,
    seed: float,
    base: float,
    wd: wp.vec2f,
    lee: wp.vec3f,
    sun: wp.vec3f,
    eye: wp.vec3f,
    the: wp.array[float],
    qe: wp.array[float],
    ex: wp.array[float],
    p: wp.array[float],
    qc: wp.array[float],
    warm: float,
    knob: wp.vec2f,
    th: wp.array3d[float],
    qt: wp.array3d[float],
):
    """a new first state from a grown cloud: its skin made sharp again and set with smaller warm heads. lee: centre
    and half width along the wind, warmth left on the far side"""
    i, j, k = wp.tid()
    x = org + wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5) * dx
    u = (wp.vec3(x[0], x[1], wp.max(x[2], base + 0.12)) - so) / sdx
    d = tri(ss, u[0] - 0.5, u[1] - 0.5, u[2] - 0.5)
    k1 = 0.0
    k2 = 0.0
    n2 = fb(x * 3.1 + wp.vec3(seed + 5.0, 1.0, 2.0), 4)
    sw = x[0] * wd[0] + x[1] * wd[1]
    q = wp.smoothstep(0.0, 0.85, (sw - lee[0]) / lee[1] + 0.35 * fb(x * 0.55 + wp.vec3(seed, 2.0, 6.0), 3))
    q = wp.max(
        q, 0.9 * wp.smoothstep(0.10, 0.34, fb(x * wp.vec3(0.30, 0.30, 0.42)[0] + wp.vec3(seed * 1.7, 7.0, seed), 3))
    )
    hot = wp.lerp(1.0, lee[2], q)
    patch = wp.clamp(0.70 + 1.5 * fb(x * 0.75 + wp.vec3(1.0, seed, 3.0), 3), 0.05, 1.35) * (1.0 - 0.85 * q)
    g = wp.vec3(
        tri(ss, u[0] + 1.0, u[1] - 0.5, u[2] - 0.5) - tri(ss, u[0] - 2.0, u[1] - 0.5, u[2] - 0.5),
        tri(ss, u[0] - 0.5, u[1] + 1.0, u[2] - 0.5) - tri(ss, u[0] - 0.5, u[1] - 2.0, u[2] - 0.5),
        tri(ss, u[0] - 0.5, u[1] - 0.5, u[2] + 1.0) - tri(ss, u[0] - 0.5, u[1] - 0.5, u[2] - 2.0),
    )
    gl = wp.length(g)
    lit = 1.0
    if gl > 1e-5:
        g = g / gl
        v = wp.normalize(x - eye)
        lit = wp.smoothstep(-0.15, 0.60, wp.dot(g, sun)) * (0.38 + 0.75 * wp.pow(1.0 - wp.abs(wp.dot(g, v)), 1.0))
        # heads crowd along the outline that faces the sun; the waist and the shaded side stay broad and quiet
        patch = patch * (0.06 + 0.94 * lit)
    if wp.abs(d) < knob[0] * 1.5:
        y = (
            x
            + wp.vec3(fb(x * 2.7, 3), fb(x * 2.7 + wp.vec3(9.0, 2.0, 4.0), 3), fb(x * 2.7 + wp.vec3(2.0, 8.0, 5.0), 3))
            * knob[0]
            * 0.30
        )
        k1 = knobs(y / knob[0], 17) - 0.45
        k2 = knobs(y / (knob[0] * 0.47) + wp.vec3(0.3, 0.7, 0.2), 29) - 0.45
        d = d - knob[1] * knob[0] * (k1 + 0.5 * k2) * patch
    sw = x[0] * wd[0] + x[1] * wd[1]
    z = wp.vec3(x[0] - wd[0] * sw * 0.7, x[1] - wd[1] * sw * 0.7, x[2] * 1.7)
    d = d + q * knob[0] * (1.1 * fb(z * (1.1 / knob[0]) + wp.vec3(seed, 4.0, 1.0), 5) + 0.10)
    wid = wp.lerp(0.045, knob[0] * 0.55, q)  # to leeward the rim is wide, thin and torn into threads
    m = wp.smoothstep(wid, -wid, d)
    core = wp.smoothstep(0.0, -0.9, d) * (1.0 - 0.6 * q)
    hot = hot * (1.0 + (1.1 * k1 + 1.1 * k2) * patch)
    t = warm * hot * (0.55 + 0.45 * core) * (1.0 + 0.6 * n2)
    q0 = qe[k] * (1.0 + 0.05 * n2)
    ts = (the[k] + t) * ex[k]
    ql = qc[k] * (0.55 + 0.45 * core)
    qv = qsat(ts, p[k])
    if x[2] < base:
        ql = 0.0
        qv = wp.min(qv, qc[0])
    th[i, j, k] = wp.lerp(the[k] + 0.10 * n2, the[k] + t - 2490.0 / ex[k] * ql, m)
    qt[i, j, k] = wp.lerp(q0, qv + ql, m)

@wp.kernel
def wind(
    u: wp.array3d[float], v: wp.array3d[float], dx: float, still: float, sh: wp.vec2f, seed: float, amp: float, ax: int
):
    i, j, k = wp.tid()
    z = (float(k) + 0.5) * dx
    s = (z - still) / 8.0
    x = wp.vec3(float(i), float(j), float(k)) * dx
    if ax == 0:
        u[i, j, k] = sh[0] * s + amp * fb(x * 1.3 + wp.vec3(seed, 9.0, 2.0), 4)
    else:
        v[i, j, k] = sh[1] * s + amp * fb(x * 1.3 + wp.vec3(3.0, seed, 8.0), 4)

@wp.kernel
def profile(
    th: wp.array3d[float],
    qt: wp.array3d[float],
    ex: wp.array[float],
    p: wp.array[float],
    qc: wp.array[float],
    ee: wp.array[float],
    k0: float,
    out: wp.array3d[float],
):
    i, j, k = wp.tid()
    e = liquid(th[i, j, k], qt[i, j, k], ex[k], p[k])
    if e > 0.0:
        out[i, j, k] = 0.5 + 0.5 * wp.min(e / (k0 * wp.max(qc[k], 2e-4)), 1.0)
    else:
        out[i, j, k] = 0.5 + 0.5 * wp.max(e / wp.max(ee[k], 1e-5), -1.0)

@wp.kernel
def half(a: wp.array3d[float], out: wp.array3d[float]):
    ci, cj, ck = wp.tid()
    s = 0.0
    for n in range(8):
        s += at(a, 2 * ci + (n & 1), 2 * cj + ((n >> 1) & 1), 2 * ck + ((n >> 2) & 1))
    out[ci, cj, ck] = s * 0.125

@wp.kernel
def calm(a: wp.array3d[float], c: wp.array3d[float], q: float, still: float, dx: float, sh: float, amt: float):
    """takes away the part of the motion that is larger than a few hundred metres, except the wind"""
    i, j, k = wp.tid()
    u = sh * ((float(k) + 0.5) * dx - still) / 8.0
    m = tri(c, (float(i) + 0.5) / q - 0.5, (float(j) + 0.5) / q - 0.5, (float(k) + 0.5) / q - 0.5)
    a[i, j, k] = a[i, j, k] - amt * (m - u)

@wp.kernel
def speed(u: wp.array3d[float], v: wp.array3d[float], w: wp.array3d[float], out: wp.array[float]):
    i, j, k = wp.tid()
    i = i * 3
    j = j * 3
    k = k * 3
    if i < v.shape[0] and j < u.shape[1] and k < u.shape[2]:
        _ = wp.atomic_max(out, 0, wp.max(wp.abs(u[i, j, k]), wp.max(wp.abs(v[i, j, k]), wp.abs(w[i, j, k]))))

def _column(a: Row) -> Column:
    return wp.array(np.asarray(a, "f4"), dtype=float)

def vec2(v: Row) -> wp.vec2f:
    return wp.vec2(float(v[0]), float(v[1]))

def vec3(v: Row) -> wp.vec3f:
    return wp.vec3(float(v[0]), float(v[1]), float(v[2]))

def grow(
    b_all: Floats,
    box: Box,
    how: Heads,
    climate: Climate,
    old: Grown | None = None,
    lee: Point = (0.0, 5.0, 1.0),
    snaps: Sequence[float] = (),
) -> tuple[Floats, Point, dict[int, Floats]]:
    """b_all: balls (x,y,z,r[,warmth]) in km, x to the right, y away, z up. Returns the profile field (nx,ny,nz) float16
    and its origin; snaps: further times (s) at which to keep a copy. old: the cloud it grows out of, instead of the
    balls; lee: centre and half width of it along the wind, warmth left on the far side"""
    t0 = time.time()
    dx, base, shear, still = how.dx, climate.base, climate.shear, climate.still
    bs = np.asarray(b_all, "f4")
    bs = np.c_[bs[:, :4], bs[:, 4] if bs.shape[1] > 4 else np.ones(len(bs))].astype("f4")

    def cells(a: float, b: float) -> int:
        m = 32
        return max(m, math.ceil((b - a) / dx / m) * m)

    nx, ny, nz = n = cells(box[0], box[1]), cells(box[2], box[3]), cells(0, box[4] + how.headroom)
    org = ((box[0] + box[1]) / 2 - nx * dx / 2, (box[2] + box[3]) / 2 - ny * dx / 2, 0.0)
    h = dx * 1000.0
    z, the, ex, p, qs = air(nz, h, base * 1000.0)
    q_cb = float(np.interp(base * 1000.0, z, qs))
    rh = climate.rh
    rhz = np.interp(z, [0, base * 1000.0, 2500, 9000, 14000], [0.80, 0.86, rh, rh * 0.9, rh * 0.7])
    qe = np.minimum(qs * rhz, q_cb * 0.93)
    qc = np.where(
        z > base * 1000.0,
        np.minimum(climate.wet * 1e-3 * (np.maximum(z - base * 1000.0, 0.0) / 1000.0) ** 0.8, 3.2e-3),
        0.0,
    )
    qc[0] = q_cb
    ps = Levels(the=_column(the), qe=_column(qe), ex=_column(ex), p=_column(p), qc=_column(qc), ee=_column(qs - qe))

    def empty(cells: Cells) -> Field:
        return wp.zeros(cells, dtype=float)

    u, v, w = empty((nx + 1, ny, nz)), empty((nx, ny + 1, nz)), empty((nx, ny, nz + 1))
    th, qt = empty(n), empty(n)
    seed, warm, knob = float(climate.seed), how.warm, vec2(how.knob)
    if old is None:
        wp.launch(
            start,
            dim=n,
            inputs=[
                *(wp.array(bs, dtype=float), len(bs), vec3(org), dx, seed, base),
                *(ps.the, ps.qe, ps.ex, ps.p, ps.qc, warm, knob, th, qt),
            ],
        )
    else:
        wp.launch(
            again,
            dim=n,
            inputs=[
                *(wp.array(np.asarray(old.skin, "f4"), dtype=float), vec3(old.org), float(old.dx)),
                *(vec3(org), dx, seed, base, vec2(np.array(shear) / max(1e-6, math.hypot(*shear)))),
                *(vec3(lee), vec3(climate.sunl), vec3(climate.eye)),
                *(ps.the, ps.qe, ps.ex, ps.p, ps.qc, warm, knob, th, qt),
            ],
        )
    wp.launch(wind, u.shape, [u, v, dx, still, vec2(shear), seed, climate.amp, 0])
    wp.launch(wind, v.shape, [u, v, dx, still, vec2(shear), seed, climate.amp, 1])
    lev = max(1, round(math.log2(climate.eddy / dx)))
    ss = Poisson(n)
    kept: dict[int, Floats] = {}
    t = 0.0
    it = 0
    mx = wp.zeros(1, dtype=float)

    def prof() -> Floats:
        o = empty(n)
        wp.launch(profile, n, [th, qt, ps.ex, ps.p, ps.qc, ps.ee, climate.k0, o])
        return o.numpy().astype("f2")

    def press(rounds: int) -> None:
        wp.launch(walls, w.shape, [w])
        wp.launch(div, n, [u, v, w, ss.levels[0][1]])
        for _ in range(rounds):
            ss.cycle()
        for ax, a in enumerate((u, v, w)):
            wp.launch(grad, a.shape, [ss.levels[0][0], a, ax])

    def steady(dt: float) -> None:
        if climate.hold <= 0:
            return
        for a, sh in ((u, shear[0]), (v, shear[1]), (w, 0.0)):
            c = a
            q = 1
            for _ in range(lev):
                i, j, k = c.shape
                c2 = wp.empty((max(1, (i + 1) // 2), max(1, (j + 1) // 2), max(1, (k + 1) // 2)), dtype=float)
                wp.launch(half, c2.shape, [c, c2])
                c = c2
                q *= 2
            wp.launch(calm, a.shape, [a, c, float(q), still, dx, float(sh), 1 - math.exp(-climate.hold * dt / 20.0)])

    press(6)
    end = how.seconds
    todo = sorted({*snaps, end})
    mid = wp.vec3(0, 0, 0)
    while t < end - 1e-3:
        mx.zero_()
        wp.launch(speed, (nx // 3, ny // 3, nz // 3), [u, v, w, mx])
        vm = float(mx.numpy()[0])
        dt = min(climate.cfl * h / max(vm, 2.0), 6.0, end - t)
        dt = min(dt, next((q for q in todo if q > t + 1e-3), end) - t)
        c = dt / h
        new: list[Field] = []
        for a, o in ((u, wp.vec3(0.5, 0, 0)), (v, wp.vec3(0, 0.5, 0)), (w, wp.vec3(0, 0, 0.5)), (th, mid), (qt, mid)):
            fw, bk, ou = (wp.empty(a.shape, dtype=float) for _ in range(3))
            wp.launch(back, a.shape, [u, v, w, a, o, c, fw])
            wp.launch(back, a.shape, [u, v, w, fw, o, -c, bk])
            wp.launch(fix, a.shape, [u, v, w, a, fw, bk, o, c, ou])
            new.append(ou)
            del fw, bk
        u, v, w, th, qt = new
        del new
        wp.launch(lift, w.shape, [w, th, qt, ps.the, ps.qe, ps.ex, ps.p, dt])
        steady(dt)
        press(2)
        t += dt
        it += 1
        if climate.verbose and it % 25 == 0:
            say(f"  t {t:5.0f} s  step {it}  dt {dt:.2f}  max speed {vm:.1f} m/s")
        if any(abs(t - q) < 1e-2 for q in snaps):
            kept[round(t)] = prof()
    fs = prof()
    say(f"grow {n} {nx * ny * nz / 1e6:.0f}M cells, {it} steps, {time.time() - t0:.1f} s")
    return fs, org, kept

def grow2(bs: Floats, box: Box, first: Heads, second: Heads, climate: Climate) -> tuple[Floats, Point]:
    """two generations: the heaps boil on a coarse grid until they have lost their round origin, then their skin is
    seeded with smaller heads on the fine grid. -> profile, origin"""
    fs, o, _ = grow(bs, box, first, climate)
    ss = distance(fs, first.dx)
    wd = np.array(climate.shear) / max(1e-6, math.hypot(*climate.shear))
    s = np.asarray(bs)[:, :2] @ wd
    del fs
    f, org, _ = grow(
        b_all=bs,
        box=box,
        how=second,
        climate=climate,
        old=Grown(ss, o, first.dx),
        lee=((s.min() + s.max()) / 2, np.ptp(s) / 2 + 1e-6, second.lee),
    )
    return f, org

# ------------------------------------------------------------------ distance to the skin of the cloud
# (for the finer heads that empire_cloudlight adds)
@wp.kernel
def skin(ps: wp.array3d[float], dx: float, out: wp.array3d[float]):
    i, j, k = wp.tid()
    c = ps[i, j, k] - 0.5
    near = 0
    g = (
        wp.vec3(
            at(ps, i + 1, j, k) - at(ps, i - 1, j, k),
            at(ps, i, j + 1, k) - at(ps, i, j - 1, k),
            at(ps, i, j, k + 1) - at(ps, i, j, k - 1),
        )
        * 0.5
    )
    for n in range(6):
        q = at(ps, i + int(n == 0) - int(n == 1), j + int(n == 2) - int(n == 3), k + int(n == 4) - int(n == 5)) - 0.5
        if (q > 0.0) != (c > 0.0):
            near = 1
    if near == 1:
        out[i, j, k] = wp.clamp(-c / wp.max(wp.length(g), 0.02), -1.0, 1.0) * dx
    elif c > 0.0:
        out[i, j, k] = -99.0
    else:
        out[i, j, k] = 99.0

@wp.func
def mn(a: float, b: float) -> float:
    return wp.min(wp.abs(a), wp.abs(b))

@wp.kernel
def sweep(a: wp.array3d[float], dx: float, out: wp.array3d[float]):
    i, j, k = wp.tid()
    c = a[i, j, k]
    u = wp.abs(c)
    if u <= dx * 1.001 and u < 50.0:
        out[i, j, k] = c
        return
    x = mn(at(a, i - 1, j, k), at(a, i + 1, j, k))
    y = mn(at(a, i, j - 1, k), at(a, i, j + 1, k))
    z = mn(at(a, i, j, k - 1), at(a, i, j, k + 1))
    lo = wp.min(x, wp.min(y, z))
    hi = wp.max(x, wp.max(y, z))
    md = x + y + z - lo - hi
    t = lo + dx
    if t > md:
        q = 2.0 * dx * dx - (lo - md) * (lo - md)
        t = 0.5 * (lo + md + wp.sqrt(wp.max(q, 0.0)))
        if t > hi:
            s = lo + md + hi
            q = s * s - 3.0 * (lo * lo + md * md + hi * hi - dx * dx)
            t = (s + wp.sqrt(wp.max(q, 0.0))) / 3.0
    out[i, j, k] = wp.sign(c) * wp.min(u, t)

def distance(fs: Floats, dx: float, band: int = 24) -> Floats:
    """signed distance (km) to the surface fs=.5, negative inside, clamped at band cells"""
    p: Field = wp.array3d(np.asarray(fs, "f4"), dtype=float)
    a = wp.empty(p.shape, dtype=float)
    b = wp.empty(p.shape, dtype=float)
    wp.launch(skin, p.shape, [p, dx, a])
    for _ in range(band):
        wp.launch(sweep, p.shape, [a, dx, b])
        a, b = b, a
    return np.clip(a.numpy(), -band * dx, band * dx).astype("f2")
