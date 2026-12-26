from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
import time
from typing import Final, NamedTuple, final

from blender.shots.cloud_kit import Cells, Detail, Four, Veil
from blender.shots.empire_cumulus import vec2, vec3
from common.gpu import wp
from common.kinds import F32, F64, U8, Bools, Floats, Ints, Point, Row
from common.say import say

import numpy as np

wp.config.quiet = True
# voxels along the edge of a brick, and with the border that the card reads between two bricks
BR: Final[int] = 32
AP: Final[int] = BR + 2

@wp.struct
class Vol:
    """Where the bricks lie. idx: number of the brick in the atlas, -1 where the sky is empty; mx: densest voxel of
    every 8; s0: extinction of the densest cloud (1/km)"""

    idx: wp.array3d[wp.int32] = wp.array3d()
    mx: wp.array3d[wp.uint8] = wp.array3d()
    org: wp.vec3f = wp.vec3f()
    vx: float = 0.0
    dim: wp.vec3i = wp.vec3i()
    na: wp.vec3i = wp.vec3i()
    s0: float = 0.0

class Sky(NamedTuple):
    """What a trace needs of a World: where the bricks lie, and the bricks."""

    vol: Vol
    atlas: wp.Texture3D

@final
@dataclass(slots=True, frozen=True)
class View:
    """What is traced. mode 0: a panorama, rect = u0, el0, u1, el1 (u = azimuth/360+.5); mode 1: the picture of a lens,
    cam = right, forward, up, fov = half width at distance 1. g: how the drops scatter: forward, backward, share of the
    second. win: (x0,y0,w,h) only this part of the picture. turn: 361 angles (rad), by how much the sun is turned
    clockwise for the clouds seen at azimuth -180..180"""

    mode: int = 0
    rect: Four = (0.0, -4.0, 1.0, 90.0)
    cam: F64 | None = None
    fov: float = 1.0
    eye: Point = (0, 0, 0.18)
    g: Point = (0.80, -0.25, 0.18)
    nmax: int = 160
    chunk: int = 400000
    win: tuple[int, int, int, int] | None = None
    turn: F64 | None = None

# ------------------------------------------------------------------ random numbers, directions
@wp.func
def hg(g: float, c: float) -> float:
    d = 1.0 + g * g - 2.0 * g * c
    return (1.0 - g * g) / (12.5663706 * d * wp.sqrt(wp.max(d, 1e-6)))

@wp.func
def around(d: wp.vec3f, c: float, ph: float) -> wp.vec3f:
    s = wp.sqrt(wp.max(0.0, 1.0 - c * c))
    sg = 1.0
    if d[2] < 0.0:
        sg = -1.0
    a = -1.0 / (sg + d[2])
    b = d[0] * d[1] * a
    t = wp.vec3(1.0 + sg * d[0] * d[0] * a, sg * b, -sg * d[0])
    q = wp.vec3(b, sg + d[1] * d[1] * a, -d[1])
    return wp.normalize(t * (s * wp.cos(ph)) + q * (s * wp.sin(ph)) + d * c)

# ------------------------------------------------------------------ density
@wp.func
def prof(v: Vol, atlas: wp.Texture3D, x: wp.vec3f) -> float:
    q = (x - v.org) / v.vx
    i = int(wp.floor(q[0] / 32.0))
    j = int(wp.floor(q[1] / 32.0))
    k = int(wp.floor(q[2] / 32.0))
    if i < 0 or j < 0 or k < 0 or i >= v.dim[0] or j >= v.dim[1] or k >= v.dim[2]:
        return 0.0
    s = v.idx[i, j, k]
    if s < 0:
        return 0.0
    a = s % v.na[0]
    b = (s // v.na[0]) % v.na[1]
    c = s // (v.na[0] * v.na[1])
    e = q - wp.vec3(float(i), float(j), float(k)) * 32.0
    return wp.texture_sample(
        atlas,
        wp.vec3(
            (float(a) * 34.0 + 1.0 + e[0]) / (float(v.na[0]) * 34.0),
            (float(b) * 34.0 + 1.0 + e[1]) / (float(v.na[1]) * 34.0),
            (float(c) * 34.0 + 1.0 + e[2]) / (float(v.na[2]) * 34.0),
        ),
        dtype=float,
    )

@wp.func
def sigma(v: Vol, atlas: wp.Texture3D, x: wp.vec3f) -> float:
    """extinction (1/km); the bricks hold the square root of the density"""
    r = prof(v, atlas, x)
    return v.s0 * r * r

@wp.func
def clip(vs: Vol, p: wp.vec3f, d: wp.vec3f) -> wp.vec2f:
    a = 0.0
    b = 1e9
    hi = vs.org + wp.vec3(float(vs.dim[0]), float(vs.dim[1]), float(vs.dim[2])) * (32.0 * vs.vx)
    for k in range(3):
        if wp.abs(d[k]) < 1e-9:
            if p[k] < vs.org[k] or p[k] > hi[k]:
                return wp.vec2(1.0, -1.0)
        else:
            u = (vs.org[k] - p[k]) / d[k]
            v = (hi[k] - p[k]) / d[k]
            a = wp.max(a, wp.min(u, v))
            b = wp.min(b, wp.max(u, v))
    return wp.vec2(a, b)

@wp.func
def leave(c: wp.vec3f, ci: wp.vec3f, d: wp.vec3f, size: float) -> float:
    """way to the border of the cell ci (c, ci in cells)"""
    e = 1e9
    for k in range(3):
        if d[k] > 1e-9:
            e = wp.min(e, (ci[k] + 1.0 - c[k]) * size / d[k])
        elif d[k] < -1e-9:
            e = wp.min(e, (ci[k] - c[k]) * size / d[k])
    return wp.max(e, 0.0) + 1e-5

@wp.func
def cell(v: Vol, x: wp.vec3f) -> wp.vec2f:
    """(majorant, 1 when the whole brick is empty)"""
    q = (x - v.org) / (v.vx * 8.0)
    i = int(wp.floor(q[0]))
    j = int(wp.floor(q[1]))
    k = int(wp.floor(q[2]))
    if i < 0 or j < 0 or k < 0 or i >= v.mx.shape[0] or j >= v.mx.shape[1] or k >= v.mx.shape[2]:
        return wp.vec2(0.0, 1.0)
    if v.idx[i >> 2, j >> 2, k >> 2] < 0:
        return wp.vec2(0.0, 1.0)
    m = float(v.mx[i, j, k]) / 255.0
    return wp.vec2(v.s0 * m * m * 1.0001, 0.0)

@wp.func
def track(v: Vol, atlas: wp.Texture3D, p: wp.vec3f, d: wp.vec3f, far: float, k0: float, rs: wp.uint32) -> wp.vec2f:
    """free flight: distance of the next collision or -1; k0 scales the extinction. rs is a copy here: every call
    needs a stream of its own: rand_init(randi(rs), number of the call), because the state of this generator is its
    own last output"""
    r = clip(v, p, d)
    t = float(r[0])
    end = wp.min(r[1], far)
    sm = v.vx * 8.0
    for _it in range(6000):
        if t >= end:
            return wp.vec2(-1.0, 0.0)
        x = p + d * t
        c = cell(v, x)
        if c[1] > 0.0:
            q = (x - v.org) / (sm * 4.0)
            t += leave(q, wp.vec3(wp.floor(q[0]), wp.floor(q[1]), wp.floor(q[2])), d, sm * 4.0)
            continue
        q = (x - v.org) / sm
        e = leave(q, wp.vec3(wp.floor(q[0]), wp.floor(q[1]), wp.floor(q[2])), d, sm)
        if c[0] <= 0.0:
            t += e
            continue
        m = c[0] * k0
        s = -wp.log(1.0 - wp.randf(rs) * 0.9999999) / m
        if s >= e:
            t += e
            continue
        t += s
        if t >= end:
            return wp.vec2(-1.0, 0.0)
        if wp.randf(rs) * m < sigma(v, atlas, p + d * t) * k0:
            return wp.vec2(t, 1.0)
    return wp.vec2(-1.0, 0.0)

@wp.func
def trans(v: Vol, atlas: wp.Texture3D, p: wp.vec3f, d: wp.vec3f, far: float, k0: float, rs: wp.uint32) -> float:
    """transmittance by ratio tracking"""
    r = clip(v, p, d)
    t = float(r[0])
    end = wp.min(r[1], far)
    sm = v.vx * 8.0
    left = wp.float32(1.0)
    for _it in range(6000):
        if t >= end:
            return left
        x = p + d * t
        c = cell(v, x)
        if c[1] > 0.0:
            q = (x - v.org) / (sm * 4.0)
            t += leave(q, wp.vec3(wp.floor(q[0]), wp.floor(q[1]), wp.floor(q[2])), d, sm * 4.0)
            continue
        q = (x - v.org) / sm
        e = leave(q, wp.vec3(wp.floor(q[0]), wp.floor(q[1]), wp.floor(q[2])), d, sm)
        if c[0] <= 0.0:
            t += e
            continue
        m = c[0] * k0
        s = -wp.log(1.0 - wp.randf(rs) * 0.9999999) / m
        if s >= e:
            t += e
            continue
        t += s
        if t >= end:
            return left
        left *= 1.0 - sigma(v, atlas, p + d * t) * k0 / m
        if left < 0.05:
            if wp.randf(rs) > 0.25:
                return 0.0
            left *= 4.0
    return left

@wp.func
def dome(d: wp.vec3f, ss: wp.vec3f) -> wp.vec3f:
    """what the cloud sees of the clear sky (linear radiance, sun left out); the same colours as sky() in
    empire_sky.py"""
    e = wp.clamp(d[2], 0.0, 1.0)
    h = wp.normalize(wp.vec3(d[0] + 1e-6, d[1], 0.0))
    s = wp.normalize(wp.vec3(ss[0], ss[1], 0.0))
    a = wp.dot(h, s)
    c = wp.lerp(wp.vec3(0.040, 0.185, 0.560), wp.vec3(0.014, 0.070, 0.300), wp.smoothstep(0.25, 0.95, e))
    c = wp.lerp(wp.vec3(0.190, 0.460, 0.800), c, wp.smoothstep(0.02, 0.40, e))
    c = wp.lerp(wp.vec3(0.72, 0.80, 0.80), c, wp.smoothstep(-0.03, 0.15, e))
    return wp.lerp(
        c, wp.vec3(1.10, 0.86, 0.58), (0.16 + 0.55 * wp.smoothstep(-0.4, 1.0, a)) * wp.exp(-wp.max(d[2], 0.0) * 9.0)
    )

@wp.kernel
def paths(
    v: Vol,
    atlas: wp.Texture3D,
    rect: wp.vec4f,
    w: int,
    x0: int,
    y0: int,
    tw: int,
    mode: int,
    cam: wp.mat33,
    fov: wp.vec2f,
    eye: wp.vec3f,
    s0: wp.vec3f,
    turn: wp.array[float],
    seed: int,
    g1: float,
    g2: float,
    w2: float,
    nmax: int,
    arr: wp.array[wp.vec4f],
    bs: wp.array[wp.vec4f],
):
    """arr: does the first drop see the sun (0..1), sunlight after all bounces, sunlit sea, coverage; bs: sky rgb,
    distance of the first bounce times coverage"""
    n = wp.tid()
    px = x0 + n % tw
    py = y0 + n // tw
    rs = wp.rand_init(seed, py * w + px)
    u = wp.lerp(rect[0], rect[2], (float(px) + wp.randf(rs)) / float(w))
    _ = wp.randf(rs)  # left out: every number after it keeps its place in the stream
    hs = fov[1]
    vv = (float(py) + wp.randf(rs)) / hs
    if mode == 0:
        az = (u - 0.5) * 6.2831853
        el = wp.lerp(rect[1], rect[3], vv)
        d = wp.vec3(wp.sin(az) * wp.cos(el), wp.cos(az) * wp.cos(el), wp.sin(el))
    else:
        d = wp.normalize(cam @ wp.vec3((u * 2.0 - 1.0) * fov[0], 1.0, (1.0 - 2.0 * vv) * fov[0] * hs / float(w)))
    aa = (wp.atan2(d[0], d[1]) / 6.2831853 + 0.5) * 360.0
    ia = wp.clamp(int(aa), 0, 359)
    tu = wp.lerp(turn[ia], turn[ia + 1], aa - float(ia))
    s = wp.vec3(s0[0] * wp.cos(tu) + s0[1] * wp.sin(tu), s0[1] * wp.cos(tu) - s0[0] * wp.sin(tu), s0[2])
    p = wp.vec3(eye[0], eye[1], eye[2])
    far = 1e9
    if d[2] < 0.0:
        far = -p[2] / d[2]
    h = track(v, atlas, p, d, far, 1.0, wp.rand_init(wp.randi(rs), 11))
    if h[1] <= 0.0:
        return
    p = p + d * h[0]
    t1 = h[0]
    sky = wp.vec3(0.0, 0.0, 0.0)
    lo = wp.float32(0.0)
    hi = wp.float32(0.0)
    sea = wp.float32(0.0)
    dd = wp.vec3(d[0], d[1], d[2])
    k0 = wp.float32(1.0)
    a1 = float(g1)
    a2 = float(g2)
    b2 = float(w2)
    for o in range(nmax):
        if o == 6:
            k0 = 1.0 - (g1 * (1.0 - w2) + g2 * w2)
            a1 = 0.0
            a2 = 0.0
            # after a few bounces the direction is forgotten: same light with fewer, isotropic collisions (similarity)
            b2 = 0.0
        c = wp.dot(dd, s)
        ph = hg(a1, c) * (1.0 - b2) + hg(a2, c) * b2
        t = trans(v, atlas, p, s, 1e9, k0, wp.rand_init(wp.randi(rs), 101 + o))
        if o == 0:
            lo = t
        hi += ph * t
        g = a1
        if wp.randf(rs) < b2:
            g = a2
        r = wp.randf(rs)
        if wp.abs(g) < 1e-3:
            c = 1.0 - 2.0 * r
        else:
            q = (1.0 - g * g) / (1.0 - g + 2.0 * g * r)
            c = (1.0 + g * g - q * q) / (2.0 * g)
        dd = around(dd, wp.clamp(c, -1.0, 1.0), 6.2831853 * wp.randf(rs))
        far = 1e9
        if dd[2] < 0.0:
            far = -p[2] / dd[2]
        h = track(v, atlas, p, dd, far, k0, wp.rand_init(wp.randi(rs), 5003 + o))
        if h[1] <= 0.0:
            if dd[2] < -0.002:
                y = p + dd * far
                y = wp.vec3(y[0], y[1], 0.001)
                sea += trans(v, atlas, y, s, 1e9, 1.0, wp.rand_init(wp.randi(rs), 77777))
            else:
                sky = dome(dd, s)
            break
        p = p + dd * h[0]
    arr[n] = arr[n] + wp.vec4(lo, hi, sea, 1.0)
    bs[n] = bs[n] + wp.vec4(sky[0], sky[1], sky[2], t1)

# ------------------------------------------------------------------ finer heads and threads, baked into the bricks
@wp.func
def h3(i: int, j: int, k: int, s: int) -> wp.vec4f:
    st = wp.rand_init(s, (i * 7919 + j) * 6101 + k)
    return wp.vec4(wp.randf(st), wp.randf(st), wp.randf(st), wp.randf(st))

@wp.func
def heads(p: wp.vec3f, s: int) -> float:
    """round heads of very different size with sharp creases between them, 0..1"""
    i = int(wp.floor(p[0]))
    j = int(wp.floor(p[1]))
    k = int(wp.floor(p[2]))
    a = wp.float32(0.0)
    b = wp.float32(0.0)
    for x in range(-1, 2):
        for y in range(-1, 2):
            for z in range(-1, 2):
                q = h3(i + x, j + y, k + z, s)
                r = 0.45 + 0.62 * q[3] * q[3]
                e = wp.length(wp.vec3(float(i + x) + q[0], float(j + y) + q[1], float(k + z) + q[2]) - p) / r
                m = wp.max(0.0, 1.0 - e * e)
                m = wp.sqrt(m) * r
                if m > a:
                    b = a
                    a = m
                elif m > b:
                    b = m
    return wp.min(a + 0.0 * b, 1.0)

@wp.func
def vn(p: wp.vec3f, s: int) -> float:
    i = int(wp.floor(p[0]))
    j = int(wp.floor(p[1]))
    k = int(wp.floor(p[2]))
    u = p - wp.vec3(float(i), float(j), float(k))
    u = wp.vec3(u[0] * u[0] * (3.0 - 2.0 * u[0]), u[1] * u[1] * (3.0 - 2.0 * u[1]), u[2] * u[2] * (3.0 - 2.0 * u[2]))
    r = wp.float32(0.0)
    for x in range(2):
        for y in range(2):
            for z in range(2):
                w = (
                    (u[0] if x == 1 else 1.0 - u[0])
                    * (u[1] if y == 1 else 1.0 - u[1])
                    * (u[2] if z == 1 else 1.0 - u[2])
                )
                r += w * h3(i + x, j + y, k + z, s)[0]
    return r * 2.0 - 1.0

@wp.func
def fbm(p: wp.vec3f, n: int, s: int) -> float:
    r = wp.float32(0.0)
    a = wp.float32(0.5)
    q = wp.vec3(p[0], p[1], p[2])
    for o in range(n):
        r += a * vn(q, s + o)
        q = q * 2.03 + wp.vec3(5.1, 1.7, 3.3)
        a *= 0.52
    return r

@wp.struct
class Fine:
    """Detail as the card sees it, with the direction of the wind"""

    amp: float = 0.0
    len: float = 0.0
    wisp: float = 0.0
    base: float = 0.0
    wind: wp.vec3f = wp.vec3f()
    thin: float = 0.0
    sun: wp.vec3f = wp.vec3f()
    rain: float = 0.0
    torn: float = 0.0
    seed: float = 0.0

@wp.kernel
def fill(
    f: wp.Texture3D,
    s: wp.Texture3D,
    band: float,
    n: wp.vec3f,
    org: wp.vec3f,
    dx: float,
    wo: wp.vec3f,
    vx: float,
    cen: wp.vec3f,
    ri: wp.vec3f,
    fw: wp.vec3f,
    arc: float,
    sc: wp.vec3f,
    xs: Fine,
    ids: wp.array[wp.vec3i],
    out: wp.array4d[wp.uint8],
):
    b, i, j, k = wp.tid()
    q = ids[b]
    x = wo + wp.vec3(float(q[0] * 32 + i) - 0.5, float(q[1] * 32 + j) - 0.5, float(q[2] * 32 + k) - 0.5) * vx
    out[b, i, j, k] = wp.uint8(0)
    if arc > 0.0:
        r = wp.sqrt(x[0] * x[0] + x[1] * x[1])
        az = wp.atan2(x[0], x[1]) - cen[0]
        az = az - 6.2831853 * wp.floor(az / 6.2831853 + 0.5)
        own = wp.vec3(az * arc, r - arc, x[2])
    else:
        e = x - cen
        own = wp.vec3(wp.dot(e, ri), wp.dot(e, fw), x[2])
    own = wp.vec3(own[0] * sc[0], own[1] * sc[1], own[2] * sc[2])
    u = (own - org) / dx
    if u[0] < 1.0 or u[1] < 1.0 or u[2] < 0.0 or u[0] > n[0] - 1.0 or u[1] > n[1] - 1.0 or u[2] > n[2] - 1.0:
        return
    un = wp.vec3(1.0 / n[0], 1.0 / n[1], 1.0 / n[2])
    t = wp.cw_mul(u, un)
    d = (wp.texture_sample(s, t, dtype=float) * 2.0 - 1.0) * band
    p = wp.texture_sample(f, t, dtype=float)
    rn = 0.0
    # rain that dries up on its way down: slanted threads under the thick parts, only here and there
    if xs.rain > 0.0 and x[2] < xs.base + 0.45:
        e = x + xs.wind * ((xs.base - x[2]) * -0.55)
        a2 = wp.vec3(wp.dot(e - cen, ri) * sc[0], wp.dot(e - cen, fw) * sc[1], (xs.base + 0.75) * sc[2])
        u2 = (a2 - org) / dx
        ab = wp.texture_sample(s, wp.cw_mul(u2, un), dtype=float) * 2.0 - 1.0
        rn = (
            xs.rain
            * wp.smoothstep(0.0, 0.36, fbm(wp.vec3(e[0] * 0.16, e[1] * 0.16, 1.0 + xs.seed), 4, 811) + 0.10)
            * wp.smoothstep(0.25, -0.55, ab)
            * wp.smoothstep(-0.35, 0.55, fbm(wp.vec3(e[0] * 1.5, e[1] * 1.5, x[2] * 0.10), 4, 821))
            * (0.25 + 0.75 * wp.smoothstep(0.0, xs.base, x[2]))
        )
    # torn places: about a third of the outline is drawn out into long thin threads that reach far beyond the body
    if xs.torn > 0.0 and d > -0.25 and d < band * 0.985 and x[2] > xs.base + 0.25:
        tq = wp.smoothstep(
            0.02, 0.26, fbm(wp.vec3(x[0] * 0.30 + xs.seed * 1.7, x[1] * 0.30 + 7.0, x[2] * 0.42 + xs.seed), 3, 857)
        )
        s2 = wp.dot(x, xs.wind)
        ww = wp.vec3(fbm(x * 0.42, 4, 863), fbm(x * 0.42, 4, 877), fbm(x * 0.42, 4, 881))
        z2 = wp.vec3(x[0] - xs.wind[0] * s2 * 0.90, x[1] - xs.wind[1] * s2 * 0.90, x[2] * 1.7) + ww * 0.85
        t2 = fbm(z2 * 1.05, 7, 887) * 1.15 + 0.25 * fbm(z2 * 7.0, 4, 907)
        rc = wp.min(0.10 + 0.98 * tq, band * 0.94)
        en = 1.0 - wp.max(d, 0.0) / rc
        if en > 0.0:
            rn = wp.max(
                rn,
                xs.torn
                * tq
                * wp.smoothstep(0.0, 0.60, t2 * 1.15 + en * 0.95 - 0.55)
                * wp.smoothstep(0.0, 0.35, en)
                * wp.smoothstep(0.1, 1.1, wp.min(wp.min(u[0], n[0] - u[0]), wp.min(u[1], n[1] - u[1])) * dx),
            )
    if d > xs.amp * 1.6 + 0.02:
        if rn > 1e-5:
            out[b, i, j, k] = wp.uint8(wp.sqrt(rn) * 255.0 + 0.5)
        return
    if d > -xs.amp * 1.6 - 0.25:
        g = wp.vec3(
            wp.texture_sample(f, wp.vec3(t[0] + 1.5 * un[0], t[1], t[2]), dtype=float)
            - wp.texture_sample(f, wp.vec3(t[0] - 1.5 * un[0], t[1], t[2]), dtype=float),
            wp.texture_sample(f, wp.vec3(t[0], t[1] + 1.5 * un[1], t[2]), dtype=float)
            - wp.texture_sample(f, wp.vec3(t[0], t[1] - 1.5 * un[1], t[2]), dtype=float),
            wp.texture_sample(f, wp.vec3(t[0], t[1], t[2] + 1.5 * un[2]), dtype=float)
            - wp.texture_sample(f, wp.vec3(t[0], t[1], t[2] - 1.5 * un[2]), dtype=float),
        )
        gl = wp.length(g)
        act = wp.smoothstep(0.22, 0.62, gl)  # a steep rim is a growing one
        up = 1.0
        if gl > 1e-4:
            m_ = wp.normalize(ri * g[0] + fw * g[1] + wp.vec3(0.0, 0.0, g[2])) * -1.0
            up = (
                wp.smoothstep(-0.10, 0.60, wp.dot(m_, xs.sun))
                * (0.30 + 0.80 * (1.0 - wp.abs(wp.dot(m_, wp.normalize(x)))))
                + 0.05
            )
        w = wp.vec3(fbm(x * 2.3, 3, 31), fbm(x * 2.3, 3, 47), fbm(x * 2.3, 3, 59))
        y = x + w * xs.len * 0.55
        big = wp.clamp(0.62 + 1.1 * fbm(x * 0.9 + wp.vec3(3.0, 1.0, 7.0), 3, 83), 0.12, 1.25)
        f1 = 1.0 / xs.len
        c1 = heads(y * f1, 101)
        c2 = heads(y * (f1 * 2.17) + wp.vec3(0.3, 0.6, 0.1), 211)
        c3 = heads(y * (f1 * 4.6) + wp.vec3(0.7, 0.2, 0.4), 307)
        hd = (c1 - 0.42) * 1.0 + (c2 - 0.42) * 0.50 + (c3 - 0.42) * 0.25
        d1 = d - xs.amp * hd * big * up
        # threads: the soft parts are pulled along the wind and frayed
        s1 = wp.dot(x, xs.wind)
        z = wp.vec3(x[0] - xs.wind[0] * s1 * 0.72, x[1] - xs.wind[1] * s1 * 0.72, x[2] * 1.6) + w * 0.10
        th = fbm(z * 5.0, 5, 401)
        sharp = wp.smoothstep(0.012, -0.030, d1)
        soft = wp.smoothstep(0.0, 0.30, (p - 0.5) * 1.0 + xs.wisp * 0.34 * th)
        v = wp.lerp(soft * xs.thin, sharp, wp.max(act, 1.0 - xs.wisp))
    else:
        v = 1.0
    zb = x[2] + 0.42 * fbm(wp.vec3(x[0] * 0.38, x[1] * 0.38, 3.0), 6, 503)
    v = v * wp.exp(-9.0 * wp.max(xs.base + 0.62 - zb, 0.0))
    eb = wp.min(wp.min(u[0], n[0] - u[0]), wp.min(u[1], n[1] - u[1])) * dx
    # the foot dissolves over some hundred metres; nothing is cut off by the walls of the simulated box
    v = wp.max(v * wp.smoothstep(0.05, 0.70, eb + 0.35 * fbm(x * 1.1, 4, 509)), rn)
    out[b, i, j, k] = wp.uint8(wp.sqrt(wp.clamp(v, 0.0, 1.0)) * 255.0 + 0.5)

@wp.kernel
def veil(
    wo: wp.vec3f,
    vx: float,
    cen: wp.vec3f,
    siz: wp.vec3f,
    wind: wp.vec3f,
    peak: float,
    lift: float,
    seed: float,
    ids: wp.array[wp.vec3i],
    out: wp.array4d[wp.uint8],
):
    """a thin sheet torn off by the wind: long threads, dense at the root (upwind end), nothing at the far end. siz:
    length along the wind, half width, half thickness (km); lift: how much it climbs on its way"""
    b, i, j, k = wp.tid()
    q = ids[b]
    x = wo + wp.vec3(float(q[0] * 32 + i) - 0.5, float(q[1] * 32 + j) - 0.5, float(q[2] * 32 + k) - 0.5) * vx
    out[b, i, j, k] = wp.uint8(0)
    e = x - cen
    s = wp.dot(e, wind) / siz[0]
    c = (e[1] * wind[0] - e[0] * wind[1]) / siz[1]
    if s < -0.32 or s > 1.05 or wp.abs(c) > 1.9:
        return
    w = wp.vec3(
        fbm(x * 0.45 + wp.vec3(seed, 1.0, 0.0), 3, 611),
        fbm(x * 0.45 + wp.vec3(2.0, seed, 0.0), 3, 617),
        fbm(x * 0.45 + wp.vec3(4.0, 2.0, seed), 3, 619),
    )
    h = (e[2] - lift * s * wp.abs(s) * siz[0] - w[2] * siz[2] * 2.2) / siz[2]
    c = c + w[0] * 0.55
    en = (
        wp.smoothstep(-0.12, 0.10, s + w[1] * 0.10)
        * wp.pow(wp.max(1.0 - s, 0.0), 1.4)
        * wp.exp(-c * c * 2.2)
        * wp.exp(-h * h * 1.6)
    )
    y = wp.vec3(s * siz[0] * 0.16 + w[0] * 0.35 + seed, c * siz[1] * 2.4 + w[1] * 0.5, e[2] * 2.6)
    t = fbm(y, 5, 701) * 1.0 + fbm(wp.vec3(y[0] * 2.2, y[1] * 4.1, y[2] * 2.0), 4, 709) * 0.55
    en = en * wp.smoothstep(-0.12, 0.62, t)
    out[b, i, j, k] = wp.uint8(wp.sqrt(wp.clamp(en * peak, 0.0, 1.0)) * 255.0 + 0.5)

# ------------------------------------------------------------------ high ice clouds, painted on a plane far above
@wp.func
def h1(p: wp.vec3f) -> float:
    q = wp.vec3(p[0] * 0.1031, p[1] * 0.1031, p[2] * 0.1031)
    q = wp.vec3(q[0] - wp.floor(q[0]), q[1] - wp.floor(q[1]), q[2] - wp.floor(q[2]))
    d = q[0] * (q[2] + 31.32) + q[1] * (q[1] + 31.32) + q[2] * (q[0] + 31.32)
    q = q + wp.vec3(d, d, d)
    r = (q[0] + q[1]) * q[2]
    return r - wp.floor(r)

@wp.func
def vo(p: wp.vec3f) -> float:
    i = wp.vec3(wp.floor(p[0]), wp.floor(p[1]), wp.floor(p[2]))
    u = p - i
    u = wp.vec3(u[0] * u[0] * (3.0 - 2.0 * u[0]), u[1] * u[1] * (3.0 - 2.0 * u[1]), u[2] * u[2] * (3.0 - 2.0 * u[2]))
    a = wp.lerp(
        wp.lerp(h1(i), h1(i + wp.vec3(1.0, 0.0, 0.0)), u[0]),
        wp.lerp(h1(i + wp.vec3(0.0, 1.0, 0.0)), h1(i + wp.vec3(1.0, 1.0, 0.0)), u[0]),
        u[1],
    )
    b = wp.lerp(
        wp.lerp(h1(i + wp.vec3(0.0, 0.0, 1.0)), h1(i + wp.vec3(1.0, 0.0, 1.0)), u[0]),
        wp.lerp(h1(i + wp.vec3(0.0, 1.0, 1.0)), h1(i + wp.vec3(1.0, 1.0, 1.0)), u[0]),
        u[1],
    )
    return wp.lerp(a, b, u[2])

@wp.func
def fo(p: wp.vec3f) -> float:
    a = 0.5
    s = 0.0
    q = p
    for _i in range(5):
        s += a * vo(q)
        q = q * 2.03 + wp.vec3(7.1, 7.1, 7.1)
        a = a * 0.5
    return s

@wp.kernel
def ice(ds: wp.array[wp.vec3f], out: wp.array[float]):
    """patches of high ice made of threads: combed by the wind, crossed by finer ones, frayed at the ends"""
    n = wp.tid()
    d = ds[n]
    if d[2] < 0.05:
        out[n] = 0.0
        return
    q = wp.vec2(d[0] / d[2] * 0.9, d[1] / d[2] * 0.9)
    c = wp.cos(0.6)
    s = wp.sin(0.6)
    w = wp.vec2(c * q[0] - s * q[1], s * q[0] + c * q[1])
    k = fo(wp.vec3(w[0] * 0.5, w[1] * 0.5, 1.0)) * 1.6
    a = fo(wp.vec3(w[0] * 0.22 + k, w[1] * 1.5 + k, 3.0 + k))
    g = fo(wp.vec3(q[0] * 0.35, q[1] * 0.35, 7.0))
    e = wp.smoothstep(0.44, 0.80, a) * wp.smoothstep(0.38, 0.62, g) * wp.smoothstep(0.07, 0.30, d[2])
    if e <= 0.0:
        out[n] = 0.0
        return
    r = wp.length(q)
    fade = wp.smoothstep(9.0, 3.5, r)
    v = w[1] + 0.30 * fbm(wp.vec3(w[0] * 0.38, w[1] * 0.55, 2.0), 3, 41)
    u = w[0] + 0.5 * fbm(wp.vec3(w[0] * 0.3, w[1] * 0.9, 8.0), 3, 61)
    t1 = fbm(wp.vec3(u * 0.34, v * 4.2, 1.0), 6, 43)
    t2 = fbm(wp.vec3(u * 0.75 + v * 0.5, v * 12.0, 2.0), 4, 47) * fade
    t3 = fbm(wp.vec3(u * 1.9, v * 34.0, 3.0), 3, 53) * fade * fade
    soft = fbm(wp.vec3(u * 0.9, v * 1.8, 5.0), 5, 59)
    th = 0.48 + 0.62 * t1 + 0.34 * t2 + 0.20 * t3 + 0.42 * soft
    out[n] = wp.pow(e, 0.85) * wp.smoothstep(0.20, 1.08, th + 0.30 * e) * 0.52

def cirrus(d: F32) -> F32:
    x: wp.array[wp.vec3f] = wp.array(np.ascontiguousarray(d.reshape(-1, 3).astype("f4")), dtype=wp.vec3)
    o = wp.zeros(len(x), dtype=float)
    wp.launch(ice, len(x), [x, o])
    return o.numpy().reshape(d.shape[:-1])

# ------------------------------------------------------------------ bricks
@final
@dataclass(slots=True, frozen=True)
class Cloud:
    """f: profile (nx,ny,nz), solid: signed distance to its skin (km), org: corner and dx: size of a cell (km), az,
    dist: where it stands (degrees, km), or az and arc: a ring segment of this radius laid out straight, scale: along
    its axes"""

    f: Floats
    solid: Floats
    org: Point
    dx: float
    az: float = 0.0
    dist: float = 0.0
    arc: float = 0.0
    scale: Point = (1, 1, 1)
    fine: Detail = field(default_factory=Detail)

def _texture(q: Floats) -> wp.Texture3D:
    return wp.Texture3D(
        np.ascontiguousarray((np.clip(q.transpose(2, 1, 0), 0, 1) * 65535).astype("u2")),
        filter_mode=wp.TextureFilterMode.LINEAR,
        address_mode=wp.TextureAddressMode.CLAMP,
    )

@final
class World:
    """All clouds of a sky, packed into bricks. box: x0, x1, y0, y1 (km), else ext to every side; zt: its height"""

    def __init__(
        self,
        clouds: Sequence[Cloud],
        vx: float = 0.02,
        ext: float = 48.0,
        zt: float = 12.8,
        box: Four | None = None,
        wind: Point = (1.0, 0.0, 0.0),
        veils: Sequence[Veil] = (),
    ) -> None:
        t = time.time()
        size = BR * vx
        box = box or (-ext, ext, -ext, ext)

        def bricks(way: float) -> int:
            return math.ceil(way / size - 1e-6)

        self.org: Point = (box[0] - 0.0137, box[2] - 0.0173, 0.0)
        self.dim: Cells = (bricks(box[1] - box[0]), bricks(box[3] - box[2]), bricks(zt))
        self.vx: float = vx
        self.wind: Point = wind
        # the bricks that hold something, and those that are cloud through and through
        self.held: dict[Cells, U8] = {}
        self.solid: set[Cells] = set()
        g = np.stack(np.meshgrid(*[np.arange(q) for q in self.dim], indexing="ij"), -1).reshape(-1, 3)
        ce = np.array(self.org) + (g + 0.5) * size
        for c in clouds:
            self._add(c, g, ce)
        for veil_ in veils:
            self._hang(veil_, g, ce)
        na, atlas, idx, mx = self._packed()
        self.na: Cells = na
        self.atlas: wp.Texture3D = wp.Texture3D(
            atlas, filter_mode=wp.TextureFilterMode.LINEAR, address_mode=wp.TextureAddressMode.CLAMP
        )
        self.idx: wp.array3d[int] = wp.array3d(idx, dtype=wp.int32)
        self.mx: wp.array3d[wp.uint8] = wp.array3d(mx, dtype=wp.uint8)
        say(
            f"world: {len(clouds)} clouds, {len(self.held) + len(self.solid)} bricks ({len(self.solid)} solid) of "
            + f"{math.prod(self.dim)}, {(atlas.nbytes + idx.nbytes + mx.nbytes) / 1e6:.0f} MB, {time.time() - t:.1f} s"
        )

    def _lay(self, ids: Ints, made: U8) -> None:
        """Lay baked bricks over those that are there already: the denser voxel counts."""
        most = made.reshape(len(ids), -1).max(1)
        least = made.reshape(len(ids), -1).min(1)
        for i, q in enumerate(ids):
            k = (int(q[0]), int(q[1]), int(q[2]))
            if most[i] < 3 or k in self.solid:
                continue
            if least[i] == 255:
                self.solid.add(k)
                _ = self.held.pop(k, None)
            else:
                self.held[k] = np.maximum(self.held[k], made[i]) if k in self.held else made[i].copy()

    def _add(self, c: Cloud, g: Ints, ce: Floats) -> None:
        """Refine a cloud in all bricks that it reaches. g, ce: numbers and centres of the bricks"""
        size = BR * self.vx
        fs = np.asarray(c.f, "f4")
        n = fs.shape
        dist = np.asarray(c.solid, "f4")
        band = float(np.abs(dist).max())
        tx, ts = _texture(fs), _texture(dist / band * 0.5 + 0.5)
        a = math.radians(c.az)
        sc = np.array(c.scale, float)
        arc = c.arc
        fi = c.fine
        x = Fine()
        x.amp, x.len, x.wisp, x.base, x.thin = fi.amp, fi.len, fi.wisp, fi.base, fi.thin
        x.wind = wp.normalize(vec3(self.wind))
        x.rain, x.torn, x.seed = fi.rain, fi.torn, fi.seed
        x.sun = vec3(fi.sun)
        x0, y0, _ = c.org
        x1, y1, z1 = np.array(c.org) + np.array(n) * c.dx
        ri = (math.cos(a), -math.sin(a), 0.0)
        fw = (math.sin(a), math.cos(a), 0.0)
        cen = (a, 0.0, 0.0) if arc else (fw[0] * c.dist, fw[1] * c.dist, fw[2] * c.dist)
        h = size * 0.88
        hx: float | F64
        if arc:
            r = np.hypot(ce[:, 0], ce[:, 1])
            z = np.arctan2(ce[:, 0], ce[:, 1]) - a
            z = (z + math.pi) % (2 * math.pi) - math.pi
            lx, ly = z * arc, r - arc
            hx = h * arc / np.maximum(r, 1.0)
        else:
            e = ce - np.array(cen)
            lx, ly = e @ np.array(ri), e @ np.array(fw)
            hx = h
        ok: Bools = (
            (lx * sc[0] > x0 - hx * sc[0])
            & (lx * sc[0] < x1 + hx * sc[0])
            & (ly * sc[1] > y0 - h * sc[1])
            & (ly * sc[1] < y1 + h * sc[1])
            & (ce[:, 2] * sc[2] < z1 + h * sc[2])
        )
        g = g[ok]
        for q in range(0, len(g), 256):
            ids = g[q : q + 256]
            o = wp.empty((len(ids), AP, AP, AP), dtype=wp.uint8)
            wp.launch(
                fill,
                dim=o.shape,
                inputs=[
                    *(tx, ts, band, vec3(n), vec3(c.org), c.dx, vec3(self.org), self.vx),
                    *(vec3(cen), vec3(ri), vec3(fw), arc, vec3(sc), x),
                    *(wp.array(ids.astype("i4"), dtype=wp.vec3i), o),
                ],
            )
            self._lay(ids, o.numpy())

    def _hang(self, v: Veil, g: Ints, ce: Floats) -> None:
        size = BR * self.vx
        wd = np.array(self.wind, float) / np.linalg.norm(self.wind)
        a = math.radians(v.az)
        c = np.array([math.sin(a) * v.dist, math.cos(a) * v.dist, v.z])
        e = ce - c
        u = e @ wd / v.size[0]
        w = np.abs(e[:, 1] * wd[0] - e[:, 0] * wd[1]) / v.size[1]
        zz = np.abs(e[:, 2] - v.lift * u * np.abs(u) * v.size[0])
        gs = g[(u > -0.35) & (u < 1.25) & (w < 1.8 + size / v.size[1]) & (zz < v.size[2] * 4 + size)]
        for q in range(0, len(gs), 256):
            ids = gs[q : q + 256]
            o = wp.empty((len(ids), AP, AP, AP), dtype=wp.uint8)
            wp.launch(
                veil,
                dim=o.shape,
                inputs=[
                    *(vec3(self.org), self.vx, vec3(c), vec3(v.size), vec3(wd), v.peak, v.lift, float(v.seed)),
                    *(wp.array(ids.astype("i4"), dtype=wp.vec3i), o),
                ],
            )
            self._lay(ids, o.numpy())

    def _packed(self) -> tuple[Cells, U8, Ints, U8]:
        """-> size of the atlas in bricks, the atlas, which brick of it stands where, densest voxel of every 8. The
        first brick of the atlas is solid, all solid places show it"""
        m = len(self.held) + 1
        nx = min(24, max(1, math.ceil(m ** (1 / 3))))
        na = (nx, nx, math.ceil(m / nx / nx))
        atlas = np.zeros((na[2] * AP, na[1] * AP, na[0] * AP), "u1")
        atlas[:AP, :AP, :AP] = 255
        idx = np.full(self.dim, -1, "i4")
        ms = np.zeros((self.dim[0] * 4, self.dim[1] * 4, self.dim[2] * 4), "u1")
        for i, (k, b) in enumerate(self.held.items(), 1):
            a, c, e = i % nx, (i // nx) % nx, i // (nx * nx)
            atlas[e * AP : (e + 1) * AP, c * AP : (c + 1) * AP, a * AP : (a + 1) * AP] = b.transpose(2, 1, 0)
            idx[k] = i
            q = b
            for ax in range(3):
                q = np.moveaxis(q, ax, 0)
                q = np.maximum(np.maximum(q[:32], q[1:33]), q[2:34]).reshape(4, 8, *q.shape[1:]).max(1)
                q = np.moveaxis(q, 0, ax)
            ms[k[0] * 4 : k[0] * 4 + 4, k[1] * 4 : k[1] * 4 + 4, k[2] * 4 : k[2] * 4 + 4] = q
        for k in self.solid:
            idx[k] = 0
            ms[k[0] * 4 : k[0] * 4 + 4, k[1] * 4 : k[1] * 4 + 4, k[2] * 4 : k[2] * 4 + 4] = 255
        return na, atlas, idx, ms

    def vol(self, sigma: float = 30.0) -> Sky:
        v = Vol()
        v.idx = self.idx
        v.mx = self.mx
        v.org = wp.vec3(*self.org)
        v.vx = self.vx
        v.dim = wp.vec3i(*self.dim)
        v.na = wp.vec3i(*self.na)
        v.s0 = sigma
        return Sky(v, self.atlas)

@wp.kernel
def nlm(
    g0: wp.array2d[wp.vec4f],
    g1: wp.array2d[wp.vec4f],
    a1: wp.array2d[wp.vec4f],
    b1: wp.array2d[wp.vec4f],
    k: float,
    r: int,
    oa: wp.array2d[wp.vec4f],
    ob: wp.array2d[wp.vec4f],
):
    """non-local means with two independent halves: likeness is judged in one half (g0, noise from |g0-g1|), the other
    half is averaged"""
    y, x = wp.tid()
    h = g0.shape[0]
    ws = g0.shape[1]
    sa = wp.vec4(0.0, 0.0, 0.0, 0.0)
    sb = wp.vec4(0.0, 0.0, 0.0, 0.0)
    sw = wp.float32(0.0)
    va = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for j in range(-2, 3):
        for i in range(-2, 3):
            yy = wp.clamp(y + j, 0, h - 1)
            xx = wp.clamp(x + i, 0, ws - 1)
            d = g0[yy, xx] - g1[yy, xx]
            va += wp.cw_mul(d, d) * (0.5 / 25.0)
    for j in range(-r, r + 1):
        for i in range(-r, r + 1):
            unlike = wp.float32(0.0)
            for q in range(-1, 2):
                for p in range(-1, 2):
                    a = g0[wp.clamp(y + q, 0, h - 1), wp.clamp(x + p, 0, ws - 1)]
                    b = g0[wp.clamp(y + j + q, 0, h - 1), wp.clamp(x + i + p, 0, ws - 1)]
                    e = a - b
                    for c in range(4):
                        unlike += wp.max(e[c] * e[c] - 2.0 * va[c], -va[c]) / (k * k * (2.0 * va[c] + 1e-5))
            w = wp.exp(-wp.max(unlike / 36.0, 0.0) * 4.0) * wp.exp(-float(i * i + j * j) / float(r * r) * 1.2)
            yy = wp.clamp(y + j, 0, h - 1)
            xx = wp.clamp(x + i, 0, ws - 1)
            sa += a1[yy, xx] * w
            sb += b1[yy, xx] * w
            sw += w
    oa[y, x] = sa / sw
    ob[y, x] = sb / sw

@wp.kernel
def ground(
    vs: Vol,
    atlas: wp.Texture3D,
    w: int,
    x0: int,
    y0: int,
    tw: int,
    cam: wp.mat33,
    fov: wp.vec2f,
    eye: wp.vec3f,
    s: wp.vec3f,
    seed: int,
    out: wp.array[float],
):
    """share of the sunlight that the clouds take from the sea (z=0) seen in each pixel"""
    n = wp.tid()
    px = x0 + n % tw
    py = y0 + n // tw
    rs = wp.rand_init(seed, py * w + px)
    h = fov[1]
    u = (float(px) + wp.randf(rs)) / float(w)
    v = (float(py) + wp.randf(rs)) / h
    d = wp.normalize(cam @ wp.vec3((u * 2.0 - 1.0) * fov[0], 1.0, (1.0 - 2.0 * v) * fov[0] * h / float(w)))
    if d[2] >= -1e-4:
        return
    y = eye - d * (eye[2] / d[2])
    out[n] = out[n] + 1.0 - trans(vs, atlas, wp.vec3(y[0], y[1], 0.001), s, 1e9, 1.0, wp.rand_init(wp.randi(rs), 33331))

def shadow(
    v: Sky, width: int, height: int, sun: Point, cam: F64, fov: float, eye: Row, spp: int = 16, seed: int = 1
) -> Floats:
    o = wp.zeros(width * height, dtype=float)
    c = _matrix(cam)
    for k in range(spp):
        wp.launch(
            ground,
            dim=width * height,
            inputs=[
                v.vol,
                v.atlas,
                width,
                0,
                0,
                width,
                c,
                vec2((fov, height)),
                vec3(eye),
                vec3(sun),
                seed * 7919 + k,
                o,
            ],
        )
    return o.numpy().reshape(height, width) / spp

def _matrix(m: F64) -> wp.mat33f:
    return wp.mat33(*np.asarray(m, float).ravel().tolist())

def denoise(a0: F32, b0: F32, a1: F32, b1: F32, k: float = 0.75, r: int = 5, rows: int = 512) -> tuple[F32, F32]:
    """two traces of the same picture with different seeds -> one quiet picture"""
    h, w = a0.shape[:2]
    oas, obs = np.zeros_like(a0), np.zeros_like(b0)

    def guide(arr: F32, bs: F32) -> F32:
        return np.stack([arr[..., 0] * 0.35, arr[..., 1] * 3.0, bs[..., 2] * 1.2, arr[..., 3]], -1).astype("f4")

    def strip(q: F32, a: int, b: int) -> wp.array2d[wp.vec4f]:
        return wp.array2d(np.ascontiguousarray(q[a:b]), dtype=wp.vec4)

    t = time.time()
    for y in range(0, h, rows):
        a, b = max(0, y - r - 2), min(h, y + rows + r + 2)
        g0, g1 = strip(guide(a0, b0), a, b), strip(guide(a1, b1), a, b)
        m = b - a
        for p, q, aq, bq in ((g0, g1, a1, b1), (g1, g0, a0, b0)):
            oa = wp.zeros((m, w), dtype=wp.vec4)
            ob = wp.zeros((m, w), dtype=wp.vec4)
            wp.launch(nlm, (m, w), [p, q, strip(aq, a, b), strip(bq, a, b), k, r, oa, ob])
            e = min(h, y + rows)
            oas[y:e] += 0.5 * oa.numpy()[y - a : e - a]
            obs[y:e] += 0.5 * ob.numpy()[y - a : e - a]
    say(f"denoise {w}x{h} {time.time() - t:.1f} s")
    return oas, obs

def quiet(v: Sky, width: int, height: int, sun: Point, view: View, spp: int = 64, seed: int = 1) -> tuple[F32, F32]:
    h = max(1, spp // 2)
    a0, b0 = trace(v, width, height, sun, view, spp=h, seed=seed)
    a1, b1 = trace(v, width, height, sun, view, spp=h, seed=seed + 50)
    return denoise(a0, b0, a1, b1)

def trace(
    v: Sky, width: int, height: int, sun: Point, view: View, spp: int = 32, seed: int = 1, verbose: bool = True
) -> tuple[F32, F32]:
    """-> the two channels of paths(), (H,W,4) each, averages over the samples (top row first)"""
    t = time.time()
    x0, y0, w, h = view.win or (0, 0, width, height)
    oa, ob = np.zeros((h, w, 4), "f4"), np.zeros((h, w, 4), "f4")
    rows = max(1, view.chunk // w)
    rect = view.rect
    r = wp.vec4(rect[0], math.radians(rect[3]), rect[2], math.radians(rect[1]))
    c = _matrix(np.eye(3) if view.cam is None else view.cam)
    tn = wp.array(np.zeros(361, "f4") if view.turn is None else np.asarray(view.turn, "f4"), dtype=float)
    g = view.g
    for y in range(0, h, rows):
        k_ = min(rows, h - y)
        a = wp.zeros(k_ * w, dtype=wp.vec4)
        b = wp.zeros(k_ * w, dtype=wp.vec4)
        for k in range(spp):
            wp.launch(
                paths,
                dim=k_ * w,
                inputs=[
                    *(v.vol, v.atlas, r, width, x0, y0 + y, w, view.mode, c, vec2((view.fov, height)), vec3(view.eye)),
                    *(vec3(sun), tn, seed * 100003 + k, g[0], g[1], g[2], view.nmax, a, b),
                ],
            )
            if k % 4 == 3:
                wp.synchronize()
        oa[y : y + k_] = a.numpy().reshape(k_, w, 4) / spp
        ob[y : y + k_] = b.numpy().reshape(k_, w, 4) / spp
    if verbose:
        say(f"trace {w}x{h} {spp} spp {time.time() - t:.1f} s")
    return oa, ob
