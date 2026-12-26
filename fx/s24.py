from __future__ import annotations

from dataclasses import replace
import math
import os
import sys
import time
from typing import Final, NamedTuple

from common.gpu import wp
from common.kinds import F32, F64
from common.opts import opt
from common.say import say
from common.size import PERCENT
from fx import gate
from fx.core import (
    DEV,
    Cam,
    Canvas,
    Drops,
    Light,
    R,
    Shine,
    accum,
    hg,
    mat44,
    read_zc,
    tri,
    vec3,
    vec4,
    vis,
    write_exr,
)

import numpy as np

vec2 = wp.vec2f
# how fast the two wings part behind the point of the gust (per second): it splits the water like a bow, in a V
BOW_: Final[float] = wp.constant(wp.float32(9.0))
# ---------------------------------------------------------------- score
Y0: Final[float] = 1510.0
F_0: Final[float] = 2082.75
BEAT: Final[float] = 11.25
# the gust stands in gate 0 (y=1510) on beat 8 of the shot and needs one beat to the next gate
V0: Final[float] = 129.0 / BEAT
# y, clear width, depth of the four gates (empire_city.GATES)
GATES: Final[tuple[tuple[float, float, float], ...]] = (
    (1510.0, 46.0, 10.0),
    (1639.0, 38.0, 8.0),
    (1768.0, 29.0, 7.0),
    (1897.0, 20.5, 6.0),
)
END: Final[float] = 1948.0
FOOT: Final[float] = 1957.0  # where the gust meets the stairs
LF: Final[float] = 2.4  # how dark the walls are inside
# strength of the throw between the beats, on top of it in the gates, of the bursts at the stones, of the two fans at
# the stairs, of the drops past the lens. So low that the wings stay below the eye (the lens flies 4 m above the
# water) and the city stands free above them
BASE: Final[float] = 0.33
BEATS: Final[float] = 0.17
HITK: Final[float] = 0.50
FANK: Final[float] = 0.80
LENSK: Final[float] = 0.22
# y, half width of the canal between the quays (empire_city.land)
QUAY: Final[F64] = np.array(
    [
        (1460, 36.0),
        (1500, 33.0),
        (1590, 31.5),
        (1620, 30.1),
        (1650, 28.8),
        (1680, 27.5),
        (1710, 26.1),
        (1740, 24.8),
        (1770, 23.4),
        (1800, 22.0),
        (1830, 20.5),
        (1860, 19.0),
        (1890, 17.5),
        (1920, 15.9),
        (1960, 14.2),
    ]
)
# metres before the lens within which the wings dissolve: nearer than that they would only be white fur
FADE: Final[tuple[float, float]] = (4.5, 15.0)
# light for the spray: the azimuth side of the real sun, but from the front, so that the water is lit through
_FRONT: Final[F64] = np.array((-0.66, 0.55, 0.51))
SUN: Final[F64] = _FRONT / np.linalg.norm(_FRONT)
LOOK: Final[Shine] = Shine(
    sun_col=(0.52, 0.44, 0.34), sky_col=(0.095, 0.165, 0.235), back_col=(0.02, 0.06, 0.075), g=0.60, mixg=0.62, amb=1.0
)
LIGHT: Final[tuple[float, float]] = (3.0, 1.6)  # beads, mist: how much of the light they take from each other
DENS: Final[tuple[float, float, float, float]] = (1.0, 1.0, 1.0, 1.0)  # beads, mist, puffs, hits

def front(f: float) -> float:
    return Y0 + V0 * (f - F_0)

def lead_time(y: float) -> float:
    return F_0 + (y - Y0) / V0

YS: Final[F64] = np.arange(1460.0, 2040.0, 0.5)  # the canal, one entry per half metre

def profile(cam: Cam) -> F32:
    """(centre line, strength of the throw, free half width, age gate) along the canal"""
    ts = sorted(cam.poses)
    ps = np.array([cam.pos(f) for f in ts if 2070 <= f <= 2131])
    o = np.argsort(ps[:, 1])
    along: F64 = ps[o, 1]
    across: F64 = ps[o, 0]
    xc = np.interp(YS, along, across)
    k = np.hanning(61)
    k /= k.sum()
    xc = np.convolve(np.pad(xc, 30, "edge"), k, "valid")
    xc = np.where(YS > 1940, xc[np.searchsorted(YS, 1940)], xc)
    a = np.full(len(YS), BASE)
    for y, _w, _d in GATES:
        # beats, and a lighter breath on the off-beat
        a += BEATS * np.exp(-(((YS - y - 4) / 11.0) ** 2)) + 0.05 * np.exp(-(((YS - y - 66) / 8.0) ** 2))
    a *= np.clip((YS - 1509.0) / 5.0, 0, 1) * np.clip((END + 6 - YS) / 8.0, 0, 1)
    free = np.minimum(16.0, np.interp(YS, QUAY[:, 0], QUAY[:, 1]) - 1.4)  # the water ends at the stones of the quay
    for y, w, d in GATES:
        free = np.minimum(
            free,
            np.where(np.abs(YS - y) < d / 2 + 5, w / 2 - 1.2, 99) + np.clip(np.abs(YS - y) - d / 2 - 5, 0, 99) * 0.8,
        )
    return np.stack([xc, a, free, YS * 0], 1).astype("f4")

# ---------------------------------------------------------------- noise
@wp.func
def n2(sd: int, x: float, y: float):
    return wp.noise(wp.uint32(sd), vec2(x, y))

@wp.func
def cells(p: wp.vec2f, sd: int):
    """distance to the nearest and second nearest point, number of the cell"""
    ix = int(wp.floor(p[0]))
    iy = int(wp.floor(p[1]))
    a = wp.float32(9.0)
    b = wp.float32(9.0)
    q = wp.float32(0.0)
    for i in range(-1, 2):
        for j in range(-1, 2):
            s = wp.rand_init(sd, (ix + i) * 7919 + (iy + j) * 104729)
            dx = float(ix + i) + wp.randf(s) - p[0]
            dy = float(iy + j) + wp.randf(s) - p[1]
            d = dx * dx + dy * dy
            if d < a:
                b = a
                a = d
                q = wp.randf(s)
            elif d < b:
                b = d
    return vec3(wp.sqrt(a), wp.sqrt(b), q)

@wp.struct
class Q:
    f: float = 0.0
    y0: float = 0.0
    f0: float = 0.0
    v: float = 0.0
    ylo: float = 0.0
    yhi: float = 0.0
    near: float = 0.0
    n: int = 0
    seed: int = 0
    width: int = 0
    height: int = 0
    focal: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    sh: float = 0.0
    eye: wp.vec3f = wp.vec3f()
    sun: wp.vec3f = wp.vec3f()
    sun_col: wp.vec3f = wp.vec3f()
    sky_col: wp.vec3f = wp.vec3f()
    zen: wp.vec3f = wp.vec3f()
    hor: wp.vec3f = wp.vec3f()
    lo: wp.vec3f = wp.vec3f()
    cell: float = 0.0
    z0: float = 0.0
    lz: float = 0.0
    dv: int = 0
    gain: float = 0.0
    mir: float = 0.0
    zmax: float = 0.0
    x0: float = 0.0
    fa: float = 0.0
    fb: float = 0.0

@wp.func
def prof(pr: wp.array[wp.vec4f], y: float):
    u = wp.clamp((y - 1460.0) * 2.0, 0.0, float(pr.shape[0]) - 1.01)
    i = int(u)
    t = u - float(i)
    return pr[i] * (1.0 - t) + pr[i + 1] * t

@wp.func
def jets(y: float, sd: int):
    """0..1: where the water leaves in strong jets, and the thin film between them"""
    a = wp.max(1.0 - wp.abs(n2(101 + sd, y / 1.7, 0.3)) * 2.6, 0.0)
    b = wp.max(1.0 - wp.abs(n2(102 + sd, y / 0.66, 1.3)) * 2.4, 0.0)
    return wp.min(0.70 * a * a + 0.45 * b * b, 1.0)

@wp.func
def throw(pr: wp.vec4f, y: float, low: float, h: float, sd: int):
    """launch velocity (out, along, up) of the water that leaves at y; low 0 = the wall, 1 = the low surge outside it"""
    big = n2(91 + sd, y / 13.0, 0.5)
    mid = n2(92 + sd, y / 3.6, 1.5)
    j = jets(y, sd)
    a = pr[1] * (1.0 + 0.40 * big)
    hh = h * (0.62 + 0.62 * j + 0.25 * mid)
    return vec3(
        (3.2 + wp.lerp(5.2, 12.5, low) * hh + 1.0 * mid * h) * (0.7 + 0.3 * a),
        5.0 + 22.0 * hh * hh + 4.0 * big,
        a * (1.0 + wp.lerp(17.0, 6.5, low) * wp.pow(wp.max(hh, 0.0), 0.9)),
    )

@wp.func
def film(prs: wp.array[wp.vec4f], q: Q, y: float, s: float, sheet: int, h: float, dt: float):
    """one point of the sheets. y: place on the canal, s: side, sheet: which sheet, h: 0 foot .. 1 crest, dt: seconds
    added (shutter)"""
    a = (q.f - (q.f0 + (y - q.y0) / q.v)) / 24.0 + dt
    pr = prof(prs, y)
    sd = sheet * 17 + (11 if s > 0.0 else 3)
    lay = float(sheet)
    vo = throw(pr, y, lay, h, sd)
    t = wp.max(a - 0.060 * (1.0 - h) - 0.03 * lay, 0.0)
    k = 0.75
    e = (1.0 - wp.exp(-k * t)) / k
    ax = (q.x0 + 0.7 * lay) * (1.0 - wp.exp(-wp.max(a, 0.0) * BOW_)) + vo[0] * e
    ax = wp.min(ax, pr[2] + 0.06 * (ax - wp.min(ax, pr[2])))
    z = vo[2] * e - 9.81 * (t - e) / k
    w = wp.min(t * t * 6.0, 1.3)
    x1 = n2(95 + sd, y / 2.6 + z * 0.21, z / 1.9 + t * 1.4) * w
    y1 = n2(96 + sd, y / 2.6, z / 1.9 + t * 1.4 + 9.0) * w * 1.5
    x2 = n2(97 + sd, y / 0.7, z / 0.6 + t * 3.0) * w * 0.26
    return vec3(pr[0] + s * (ax + x1 + x2), y + vo[1] * e + y1, z + 0.35 * x1 * h)

@wp.func
def skyref(q: Q, r: wp.vec3f):
    return wp.lerp(q.hor, q.zen, wp.smoothstep(0.02, 0.55, r[2]))

@wp.func
def streak(vm: wp.array[wp.mat44f], q: Q, p: wp.vec3f, v: wp.vec3f):
    """length in pixels of the way across the picture while the shutter is open"""
    d = q.sh / 48.0
    a = wp.transform_point(vm[0], p - v * d)
    b = wp.transform_point(vm[vm.shape[0] - 1], p + v * d)
    za = wp.max(-a[2], q.z0)
    zb = wp.max(-b[2], q.z0)
    return wp.length(vec2(a[0] / za - b[0] / zb, a[1] / za - b[1] / zb)) * q.focal

@wp.func
def seg(
    arr: wp.array2d[wp.vec4f],
    zs: wp.array3d[float],
    gs: wp.array3d[float],
    q: Q,
    xa: float,
    ya: float,
    za: float,
    xb: float,
    yb: float,
    zb: float,
    r: float,
    w: float,
    col: wp.vec3f,
    sa: float,
    sb: float,
):
    """a straight piece of a streak: `w` pixels of cover spread between two points of the picture. A line and not a
    row of dabs, so that nothing looks woven. sa, sb: moments of the shutter (0..1), which opens and closes softly"""
    dx = xb - xa
    dy = yb - ya
    ln = wp.sqrt(dx * dx + dy * dy)
    steep = wp.abs(dy) > wp.abs(dx)
    ua = wp.where(steep, ya, xa)
    ub = wp.where(steep, yb, xb)
    va = wp.where(steep, xa, ya)
    vb = wp.where(steep, xb, yb)
    nu = wp.where(steep, q.height, q.width)
    nv = wp.where(steep, q.width, q.height)
    up = ub >= ua
    u0 = wp.where(up, ua, ub)
    u1 = wp.where(up, ub, ua)
    v0 = wp.where(up, va, vb)
    v1 = wp.where(up, vb, va)
    z0 = wp.where(up, za, zb)
    z1 = wp.where(up, zb, za)
    short = (u1 - u0) < 0.5
    um = 0.5 * (u0 + u1)
    u0 = wp.where(short, um - 0.25, u0)
    u1 = wp.where(short, um + 0.25, u1)
    du = u1 - u0
    rv = wp.max(wp.where(short, r, r * ln / du), 1.0)
    rr = int(wp.ceil(rv))
    for u in range(wp.max(int(wp.floor(u0 + 0.5)), 0), wp.min(int(wp.floor(u1 + 0.5)), nu - 1) + 1):
        lo = wp.max(float(u) - 0.5, u0)
        hi = wp.min(float(u) + 0.5, u1)
        c = hi - lo
        if c <= 0.0:
            continue
        t = (0.5 * (lo + hi) - u0) / du
        v = v0 + (v1 - v0) * t
        z = z0 + (z1 - z0) * t
        vi = int(wp.floor(v))
        vc = wp.clamp(vi, 0, nv - 1)
        if vi < -rr or vi > nv + rr or z < q.z0:
            continue
        x = wp.where(steep, vc, u)
        y = wp.where(steep, u, vc)
        see = vis(zs, y, x, z - 0.12)
        if see <= 0.0:
            continue
        sh = sa + (sb - sa) * wp.where(up, t, 1.0 - t)
        see = see * wp.smoothstep(0.0, 0.3, sh) * wp.smoothstep(1.0, 0.7, sh) * 1.4286
        kz = int(wp.clamp(wp.log(z / q.z0) * q.lz, 0.0, float(gs.shape[2] - 1)))
        m = w * c / du * see * gs[wp.clamp(y // q.dv, 0, gs.shape[0] - 1), wp.clamp(x // q.dv, 0, gs.shape[1] - 1), kz]
        tot = wp.float32(0.0)
        for j in range(-rr, rr + 2):
            tot += wp.max(1.0 - wp.abs(float(vi + j) - v) / rv, 0.0)
        for j in range(-rr, rr + 2):
            f_ = wp.max(1.0 - wp.abs(float(vi + j) - v) / rv, 0.0)
            k = vi + j
            if f_ <= 0.0 or k < 0 or k >= nv:
                continue
            ww = m * f_ / tot
            _ = wp.atomic_add(
                arr, wp.where(steep, u, k), wp.where(steep, k, u), vec4(col[0] * ww, col[1] * ww, col[2] * ww, ww)
            )

@wp.func
def at(vm: wp.array[wp.mat44f], q: Q, p: wp.vec3f, v: wp.vec3f, s: float):
    """where a moving point stands in front of the lens at the moment s (0..1) of the open shutter"""
    n = vm.shape[0]
    vi = s * float(n) - 0.5
    a = wp.clamp(int(wp.floor(vi)), 0, n - 2)
    u = vi - float(a)
    pw = p + v * ((s - 0.5) * q.sh / 24.0)
    return wp.transform_point(vm[a], pw) * (1.0 - u) + wp.transform_point(vm[a + 1], pw) * u

@wp.kernel
def split(
    ps: wp.array[wp.vec3f],
    vs: wp.array[wp.vec3f],
    op: wp.array[float],
    vm: wp.array[wp.mat44f],
    q: Q,
    limit: float,
    ns: wp.array[float],
):
    """drops with long streaks leave the pool of the shared engine and go to lines"""
    i = wp.tid()
    o = op[i]
    ns[i] = 0.0
    if o > 0.0 and streak(vm, q, ps[i], vs[i]) > limit:
        ns[i] = o
        op[i] = 0.0

@wp.kernel
def lines(
    ps: wp.array[wp.vec3f],
    vs: wp.array[wp.vec3f],
    ss: wp.array[float],
    op: wp.array[float],
    cs: wp.array[wp.vec4f],
    vm: wp.array[wp.mat44f],
    tss: wp.array3d[float],
    tus: wp.array3d[float],
    gs: wp.array3d[float],
    zs: wp.array3d[float],
    arr: wp.array2d[wp.vec4f],
    q: Q,
    back: wp.vec3f,
    g1: float,
    mixg: float,
    coc: float,
    focus: float,
    thick: float,
    glint: float,
):
    """the same drops and the same light as core._draw, drawn as lines"""
    i = wp.tid()
    al = op[i]
    if al <= 0.0:
        return
    p = ps[i]
    v = vs[i]
    w = (p - q.lo) * (1.0 / q.cell)
    ts = tri(tss, w)
    tu = tri(tus, w)
    c = wp.dot(wp.normalize(p - q.eye), q.sun)
    ph0 = mixg * hg(c, g1) + (1.0 - mixg) * hg(c, 0.10)
    ph1 = mixg * hg(c, g1 * 0.5) + (1.0 - mixg)
    s0 = wp.exp(-ts) * ph0 + 0.55 * wp.exp(-ts * 0.38) * ph1 + 0.32 * wp.exp(-ts * 0.14)
    k = cs[i]
    col = wp.cw_mul(
        q.sun_col * s0 + q.sky_col * (0.25 + 0.75 * wp.exp(-tu * 0.55)) + back * (0.35 * wp.exp(-tu * 0.2)),
        vec3(k[0], k[1], k[2]),
    )
    st = wp.rand_init(1, i)
    _ = wp.randf(st)
    tw = wp.randf(st)
    col = col * (1.0 + glint * wp.pow(0.5 + 0.5 * wp.sin(tw * 6.28 + q.f * (1.5 + 3.0 * wp.randf(st))), 24.0))
    n = wp.clamp(int(streak(vm, q, p, v) / 24.0) + 1, 2, 64)
    for m in range(n):
        a = at(vm, q, p, v, float(m) / float(n))
        b = at(vm, q, p, v, float(m + 1) / float(n))
        za = -a[2]
        zb = -b[2]
        if za < q.z0 or zb < q.z0:
            continue
        z = 0.5 * (za + zb)
        r = ss[i] * q.focal / z
        bl = coc * wp.abs(1.0 / z - 1.0 / focus)
        seg(
            arr=arr,
            zs=zs,
            gs=gs,
            q=q,
            xa=q.cx + a[0] / za * q.focal - 0.5,
            ya=q.cy - a[1] / za * q.focal - 0.5,
            za=za,
            xb=q.cx + b[0] / zb * q.focal - 0.5,
            yb=q.cy - b[1] / zb * q.focal - 0.5,
            zb=zb,
            r=wp.clamp(wp.sqrt(r * r + bl * bl), 0.75, 40.0 * wp.max(float(q.width) / 1920.0, 1.0)),
            w=3.14159 * r * r * al * thick / float(n),
            col=col,
            sa=float(m) / float(n),
            sb=float(m + 1) / float(n),
        )

@wp.kernel
def _film(
    prs: wp.array[wp.vec4f],
    vm: wp.array[wp.mat44f],
    tss: wp.array3d[float],
    tus: wp.array3d[float],
    gs: wp.array3d[float],
    zs: wp.array3d[float],
    arr: wp.array2d[wp.vec4f],
    q: Q,
    mode: int,
):
    """mode 0: adds to the voxels of the light (gs = that box), 1: to the depth slices of the lens, 2: draws"""
    i = wp.tid()
    st = wp.rand_init(q.seed, i)
    u = (float(i) + wp.randf(st)) / float(q.n)
    s = 1.0 if (i & 1) == 1 else -1.0
    r_ = wp.randf(st)
    sheet = 0 if r_ < 0.66 else 1
    ds = q.yhi - q.ylo
    g = wp.pow((ds + q.near) / q.near, u)
    y = q.ylo + q.near * (g - 1.0)
    # dy that this point stands for
    wy = q.near * g * wp.log((ds + q.near) / q.near) / float(q.n) * 2.0 / (0.66 if sheet == 0 else 0.34)
    h = wp.randf(st)
    h = 1.0 - (1.0 - h) * (1.0 - 0.35 * h)
    p = film(prs, q, y, s, sheet, h, 0.0)
    if p[2] < 0.02 or p[2] > q.zmax:
        return
    ey = 0.10
    eh = 0.02
    py = film(prs, q, y + ey, s, sheet, h, 0.0)
    phs = film(prs, q, y, s, sheet, h + eh, 0.0)
    pt = film(prs, q, y, s, sheet, h, 0.01)
    ty = (py - p) * (1.0 / ey)
    th = (phs - p) * (1.0 / eh)
    out = wp.cross(ty, th)
    area = wp.length(out) * wy
    vel = (pt - p) * 100.0
    if area <= 0.0:
        return
    ns = wp.normalize(out)
    a = (q.f - (q.f0 + (y - q.y0) / q.v)) / 24.0
    pr = prof(prs, y)
    sd = sheet * 31 + (7 if s > 0.0 else 0)
    hh = h * (5.2 if sheet == 0 else 3.4)
    # the film: glassy at the foot; between the jets it thins first and opens cell by cell, the rims become threads,
    # the threads break into beads
    jt_ = jets(y, sheet * 17 + (11 if s > 0.0 else 3))
    wx = n2(61 + sd, y / 1.3, hh / 1.6)
    wz = n2(62 + sd, y / 1.3 + 7.0, hh / 1.6)
    c1 = cells(vec2(y / 0.80 + wx * 0.8, hh / 1.9 + wz * 0.7), 41 + sd)
    c2 = cells(vec2(y / 0.27 + wx * 2.0, hh / 0.75 + wz * 1.5), 53 + sd)
    e1 = c1[1] - c1[0]
    e2 = c2[1] - c2[0]
    late = 0.22 * jt_
    o1 = wp.smoothstep(0.0, 0.15, a - 0.05 - 0.22 * c1[2] * (1.25 - 0.6 * h) - late)
    o2 = wp.smoothstep(0.0, 0.12, a - 0.10 - 0.24 * c2[2] * (1.2 - 0.6 * h) - late)
    w1 = wp.lerp(1.3, 0.13, o1)
    w2 = wp.lerp(1.3, 0.17, o2)
    rim1 = 1.0 - wp.smoothstep(w1 * 0.72, w1, e1)
    rim2 = 1.0 - wp.smoothstep(w2 * 0.68, w2, e2)
    fine = wp.smoothstep(12.0, 34.0, wp.abs(y - q.eye[1]))
    keep = wp.max(rim1, rim2 * (0.30 + 0.45 * fine))
    br = n2(63 + sd, y / 0.14, hh / 0.40) * 0.5 + 0.5
    cut = wp.smoothstep(0.16, 0.60, a + 0.12 * h - 0.05 - 0.10 * jt_)
    keep = keep * wp.smoothstep(cut - 0.10, cut + 0.06, br + 0.30 * (1.0 - cut))
    keep = keep * wp.smoothstep(1.0, 0.86, h + 0.10 * n2(64 + sd, y / 0.5, 3.0))
    if keep <= 0.004:
        return
    thin = wp.smoothstep(0.04, 0.32, a) * (0.35 + 0.65 * h)
    white = wp.clamp(
        -0.06
        + 0.62 * thin
        + 0.42 * jt_ * wp.smoothstep(0.02, 0.14, a)
        + 0.40 * n2(65 + sd, y / 0.9, hh / 1.3)
        + 0.18 * wp.smoothstep(0.10, 0.0, h),
        0.0,
        1.0,
    )
    al = (
        keep
        * wp.lerp(0.62, 0.97, white)
        * wp.smoothstep(0.0, 0.04, a)
        * wp.clamp(pr[1] * 2.0, 0.0, 1.0)
        * (0.95 if sheet == 0 else 0.70)
        * wp.smoothstep(0.95, 0.45, a)
        * wp.smoothstep(q.fa, q.fb, wp.length(p - q.eye))
    )
    if mode == 0:  # extinction in the box of the light
        b = (p - q.lo) * (1.0 / q.cell)
        bx = int(b[0])
        by = int(b[1])
        bz = int(b[2])
        if bx < 0 or by < 0 or bz < 0 or bx >= gs.shape[0] or by >= gs.shape[1] or bz >= gs.shape[2]:
            return
        _ = wp.atomic_add(gs, bx, by, bz, area * al * LF / (q.cell * q.cell * q.cell))
        return
    v = wp.normalize(q.eye - p)
    nv = wp.dot(ns, v)
    nn = ns if nv > 0.0 else -ns
    nv = wp.abs(nv)
    if mode == 1:
        mm = wp.clamp(int(streak(vm, q, p, vel) / (float(q.dv) * 3.0)) + 1, 1, 24)
        for k in range(mm):
            sj = (float(k) + wp.randf(st)) / float(mm)
            e = wp.transform_point(
                vm[wp.min(int(sj * float(vm.shape[0])), vm.shape[0] - 1)], p + vel * ((sj - 0.5) * q.sh / 24.0)
            )
            z = -e[2]
            if z < q.z0:
                continue
            gx = int((q.cx + e[0] / z * q.focal) / float(q.dv))
            gy = int((q.cy - e[1] / z * q.focal) / float(q.dv))
            gz = int(wp.log(z / q.z0) * q.lz)
            if gx < 0 or gy < 0 or gz < 0 or gx >= gs.shape[1] or gy >= gs.shape[0] or gz >= gs.shape[2]:
                continue
            px = area * nv * q.focal * q.focal / (z * z)
            _ = wp.atomic_add(gs, gy, gx, gz, wp.min(al * px / float(q.dv * q.dv), 2.0) / float(mm))
        return
    # light: what goes through the film, what its skin mirrors, what the bubbles and beads in it scatter
    w = (p - q.lo) * (1.0 / q.cell)
    ts = tri(tss, w)
    tu = tri(tus, w)
    c = -wp.dot(v, q.sun)
    wr = 0.55 * wp.smoothstep(0.02, 0.2, a) + 0.12
    n3 = (
        vec3(n2(71, p[1] / 0.31, p[2] / 0.23), n2(72, p[1] / 0.31, p[2] / 0.23), n2(73, p[1] / 0.31 + 5.0, p[2] / 0.23))
        * wr
    )
    nb = wp.normalize(nn + n3)
    r = wp.normalize(nb * (2.0 * wp.dot(nb, v)) - v)
    fr = 0.03 + 0.97 * wp.pow(1.0 - wp.clamp(wp.abs(wp.dot(nb, v)), 0.0, 1.0), 5.0)
    ph = 0.55 * hg(c, 0.60) + 0.45
    lit = wp.exp(-ts) * ph + 0.34 * wp.exp(-ts * 0.36) * (0.55 * hg(c, 0.30) + 0.45) + 0.12 * wp.exp(-ts * 0.12)
    dn = 0.25 + 0.85 * wp.abs(wp.dot(nb, q.sun))
    sun = q.sun_col * (lit * dn)
    sky = q.sky_col * (0.30 + 0.70 * wp.exp(-tu * 0.6))
    ivory = wp.cw_mul(sun + sky, vec3(1.0, 0.985, 0.955))
    root = wp.smoothstep(0.40, 0.0, h)
    glass = wp.cw_mul(sun * 0.85 + sky * 1.0, wp.lerp(vec3(0.26, 0.80, 0.82), vec3(0.05, 0.52, 0.56), root))
    spec = wp.pow(wp.max(wp.dot(r, q.sun), 0.0), 60.0) * 7.0 * wp.exp(-ts * 0.7)
    mirror = wp.cw_mul(skyref(q, r), vec3(1.0, 1.0, 1.0)) * wp.min(fr * 1.6 + 0.05, 1.0)
    col = (wp.lerp(glass + mirror, ivory, white) + q.sun_col * spec) * q.gain
    if q.mir > 0.0:
        p = vec3(p[0], p[1], -p[2])
        vel = vec3(vel[0], vel[1], -vel[2])
        al = al * q.mir
    nvm = vm.shape[0]
    dts = q.sh / 24.0
    ea = wp.transform_point(vm[0], p - vel * (0.5 * dts))
    eb = wp.transform_point(vm[nvm - 1], p + vel * (0.5 * dts))
    za = wp.max(-ea[2], q.z0)
    zb = wp.max(-eb[2], q.z0)
    zm = 0.5 * (za + zb)
    if ea[2] > 0.0 and eb[2] > 0.0:
        return
    trav = wp.length(vec2(ea[0] / za - eb[0] / zb, ea[1] / za - eb[1] / zb)) * q.focal
    zoom = wp.max(float(q.width) / 1920.0, 1.0)
    if trav > 12.0 * zoom:
        few = wp.min(80.0 * zoom / trav, 1.0)
        if wp.randf(st) > few:
            return
        n = wp.clamp(int(trav / (24.0 * zoom)) + 1, 1, 64)
        fa = wp.max(nv, 0.10) * area * q.focal * q.focal
        for k in range(n):
            a_ = at(vm, q, p, vel, float(k) / float(n))
            b_ = at(vm, q, p, vel, float(k + 1) / float(n))
            ya = -a_[2]
            yb = -b_[2]
            if ya < q.z0 or yb < q.z0:
                continue
            zz = 0.5 * (ya + yb)
            pz = fa / (zz * zz)
            seg(
                arr=arr,
                zs=zs,
                gs=gs,
                q=q,
                xa=q.cx + a_[0] / ya * q.focal - 0.5,
                ya=q.cy - a_[1] / ya * q.focal - 0.5,
                za=ya,
                xb=q.cx + b_[0] / yb * q.focal - 0.5,
                yb=q.cy - b_[1] / yb * q.focal - 0.5,
                zb=yb,
                r=wp.clamp(wp.sqrt(pz) * 0.55, 0.75, 3.2 * zoom),
                w=al * wp.min(pz, 60.0 * zoom * zoom) / (float(n) * few),
                col=col,
                sa=float(k) / float(n),
                sb=float(k + 1) / float(n),
            )
        return
    px = area * wp.max(nv, 0.10) * q.focal * q.focal / (zm * zm)
    sz = wp.clamp(wp.sqrt(px) * 0.55, 0.75, 3.2 * zoom)
    m = wp.clamp(int(trav / (sz * 2.0)) + 1, 1, 12)
    inv = 1.0 / float(m)
    jt = wp.randf(st)
    for k in range(m):
        s_ = (float(k) + jt) * inv
        vi = s_ * float(nvm) - 0.5
        v0 = wp.clamp(int(wp.floor(vi)), 0, nvm - 2)
        v1 = v0 + 1
        pw = p + vel * ((s_ - 0.5) * dts)
        e = wp.transform_point(vm[v0], pw) * (1.0 - (vi - float(v0))) + wp.transform_point(vm[v1], pw) * (
            vi - float(v0)
        )
        z = -e[2]
        if z < q.z0:
            continue
        x = q.cx + e[0] / z * q.focal - 0.5
        yy = q.cy - e[1] / z * q.focal - 0.5
        pz = area * wp.max(nv, 0.10) * q.focal * q.focal / (z * z)
        if x < -8.0 or yy < -8.0 or x > float(q.width) + 8.0 or yy > float(q.height) + 8.0:
            continue
        kz = wp.clamp(wp.log(z / q.z0) * q.lz, 0.0, float(gs.shape[2] - 1))
        tc = gs[wp.clamp(int(yy) // q.dv, 0, gs.shape[0] - 1), wp.clamp(int(x) // q.dv, 0, gs.shape[1] - 1), int(kz)]
        rs = wp.clamp(wp.sqrt(pz) * 0.55, 0.75, 3.2 * zoom)
        rr = int(wp.ceil(rs))
        nrm = 1.0 / (rs * rs * 1.0472)
        hw = al * wp.min(pz, 60.0 * zoom * zoom) * nrm * tc * inv
        for ys in range(int(wp.floor(yy)) - rr + 1, int(wp.floor(yy)) + rr + 1):
            if ys < 0 or ys >= q.height:
                continue
            for xs in range(int(wp.floor(x)) - rr + 1, int(wp.floor(x)) + rr + 1):
                if xs < 0 or xs >= q.width:
                    continue
                d = wp.sqrt((float(xs) - x) * (float(xs) - x) + (float(ys) - yy) * (float(ys) - yy))
                f_ = wp.max(1.0 - d / rs, 0.0)
                if f_ <= 0.0:
                    continue
                ww = hw * f_ * vis(zs, ys, xs, z - 0.12)
                _v = wp.atomic_add(arr, ys, xs, vec4(col[0] * ww, col[1] * ww, col[2] * ww, ww))

# ---------------------------------------------------------------- beads and mist
# born from the crest and the torn net of the same sheets
@wp.kernel
def _drops(
    prs: wp.array[wp.vec4f],
    q: Q,
    i0: int,
    per: float,
    kind: int,
    ps: wp.array[wp.vec3f],
    vs: wp.array[wp.vec3f],
    ss: wp.array[float],
    op: wp.array[float],
    cs: wp.array[wp.vec4f],
):
    """kind 0 beads, 1 mist, 2 soft puffs. Drop number i0+i has a fixed place on the canal: y = number / per"""
    t_ = wp.tid()
    i = i0 + t_
    op[t_] = 0.0
    st = wp.rand_init(q.seed + kind * 77, i)
    y = 1460.0 + (float(i) + wp.randf(st)) / per
    s = 1.0 if wp.randf(st) < 0.5 else -1.0
    a = (q.f - (q.f0 + (y - q.y0) / q.v)) / 24.0
    pr = prof(prs, y)
    if a <= 0.0 or pr[1] <= 0.02:
        return
    h = (0.42 + 0.76 * wp.pow(wp.randf(st), 0.80)) if kind == 0 else (0.45 + 0.75 * wp.randf(st))
    low = 0.0 if wp.randf(st) < 0.68 else 1.0
    sd = int(low) * 17 + (11 if s > 0.0 else 3)
    jt = jets(y, sd)
    _ = n2(92 + sd, y / 3.6, 1.5)
    if kind == 0 and wp.randf(st) > 0.20 + 0.95 * jt:
        return  # beads come from the jets
    sc = wp.rand_init(501 + kind, int(y / 0.12) * 2 + (1 if s > 0.0 else 0) + int(h * 6.0) * 400009)
    g1 = wp.randn(sc)
    g2 = wp.randn(sc)
    g3 = wp.randn(sc)  # neighbours share most of their kick: strands, not dust
    vo = throw(pr, y, low, h, sd)
    own = 1.0 if kind == 0 else 1.6
    ks = vec3(
        s * (vo[0] + g1 * 1.3 * own + wp.randn(st) * 0.35),
        vo[1] + g2 * 2.6 * own + wp.randn(st) * 0.8,
        vo[2] * (1.0 + 0.10 * g3) + g3 * 1.3 * own + wp.randn(st) * 0.5,
    )
    r = 0.0
    k = 0.0
    o = 0.0
    life = 0.0
    dl = 0.060 * (1.0 - wp.min(h, 1.0)) + 0.03 * low + 0.10 * wp.randf(st) * wp.randf(st)
    if kind == 0:
        r = wp.min(0.0046 * wp.pow(1.0 - wp.randf(st) * 0.985, -0.58), 0.050)
        k = 0.55 + 0.0065 / r
        life = 0.55 + 0.9 * wp.randf(st)
        o = 0.62
    if kind == 1:
        r = 0.0030 + 0.0035 * wp.randf(st)
        k = 3.2 + 2.5 * wp.randf(st)
        life = 0.7 + 1.2 * wp.randf(st)
        o = 0.55
    if kind == 2:
        r = 0.25 + 0.9 * wp.randf(st) * wp.randf(st)
        k = 2.6
        life = 0.8 + 1.1 * wp.randf(st)
        o = (0.0025 + 0.0065 * wp.randf(st)) * wp.smoothstep(-0.25, 0.45, n2(33, y / 6.0, s * 4.0))
    b = a - dl
    if b <= 0.0 or b > life:
        return
    x0 = (q.x0 + 0.7 * low) * (1.0 - wp.exp(-(dl + 0.6 * b) * BOW_))
    e = wp.exp(-k * b)
    e1 = (1.0 - e) / k
    air = vec3(s * (1.6 if kind == 0 else 3.4), 13.0 if kind == 0 else 22.0, 0.0 if kind == 0 else 2.2) * wp.exp(
        -b * 1.3
    )
    vt = air + vec3(0.0, 0.0, -9.81 / k if kind == 0 else -0.9)
    p = vec3(pr[0] + s * x0, y, 0.05) + vt * b + (ks - vt) * e1
    v = vt + (ks - vt) * e
    tb = wp.min(b * b * (3.0 if kind == 0 else 9.0), 0.7 if kind == 0 else 2.2)
    sc2 = 1.0 / (1.9 if kind == 0 else 2.6)
    w = vec4(p[0] * sc2, p[1] * sc2, p[2] * sc2, b * 0.8)
    p = p + wp.curlnoise(wp.uint32(777), w) * tb
    lim = pr[2] + 0.6
    dx = (p[0] - pr[0]) * s
    if dx > lim:
        p = vec3(pr[0] + s * (lim + 0.05 * (dx - lim)), p[1], p[2])
    if p[2] < 0.0:
        return
    if kind == 2:
        r = r * (1.0 + 1.6 * b)
    tn = wp.lerp(vec3(0.40, 0.80, 0.84), vec3(1.0, 0.985, 0.95), wp.smoothstep(0.42, 0.95, h + 0.55 * b))
    ps[t_] = p
    vs[t_] = v
    ss[t_] = r
    cs[t_] = vec4(tn[0], tn[1], tn[2], 0.0)
    op[t_] = (
        o
        * wp.smoothstep(0.0, 0.05, b)
        * (1.0 - wp.smoothstep(life * 0.55, life, b))
        * wp.smoothstep(0.0, 0.25, p[2] + 0.05)
        * wp.smoothstep(q.fa, q.fb, wp.length(p - q.eye))
    )

# ---------------------------------------------------------------- where the gust hits stone
class Hit(NamedTuple):
    """a burst; side 0: across the whole canal; plinth: distance of the stone from the axis"""

    frame: float
    side: int
    y: float
    plinth: float
    strength: float

# the last: two fans that shoot up beside the stairs on the beat 2127.75, while the lens pulls up between them
HITS: Final[list[Hit]] = [
    Hit(F_0 + 0.2, -1, 1510.0, 21.0, 0.80),
    Hit(F_0 + 0.2, 1, 1510.0, 21.0, 0.80),
    *(
        Hit(lead_time(y - d / 2 - 3), s, y - d / 2 - 2.6, w / 2 - 2.2, k)
        for (y, w, d), k in zip(GATES[1:], (1.05, 1.10, 1.0), strict=True)
        for s in (-1, 1)
    ),
    *[Hit(lead_time(END), 0, FOOT - 2.0, 0.0, 1.45)] * 2,
    *[Hit(lead_time(END) - 1.9, s, FOOT - 9.0, 10.4, 3.6) for s in (-1, 1)] * 3,
]
HITK_: Final[float] = wp.constant(wp.float32(HITK))
FANK_: Final[float] = wp.constant(wp.float32(FANK))

@wp.kernel
def _hits(
    ht: wp.array[wp.vec4f],
    hs: wp.array[wp.vec4f],
    q: Q,
    nh: int,
    ps: wp.array[wp.vec3f],
    vs: wp.array[wp.vec3f],
    ss: wp.array[float],
    op: wp.array[float],
    cs: wp.array[wp.vec4f],
):
    i = wp.tid()
    k = i % nh
    op[i] = 0.0
    a0 = (q.f - ht[k][0]) / 24.0
    x0 = ht[k][1]
    y0 = ht[k][2]
    sd = ht[k][3]
    gn = hs[k][0]
    st = wp.rand_init(q.seed + 901, i)
    m = int(wp.randf(st) * wp.float32(420))
    sc = wp.rand_init(q.seed + 902 + k * 13, m)
    if a0 <= 0.0 or a0 > 1.6:
        return
    w = wp.pow(wp.randf(sc), 0.8)
    az = wp.randf(sc) * 2.0 - 1.0
    tw = wp.randf(sc)
    dy = wp.randf(sc)
    j1 = wp.randn(sc)
    j2 = wp.randn(sc)
    dj = 0.05 + 0.16 * wp.randf(sc)
    u = wp.randf(st)
    st_ = (1.0 - 0.35 * u) * (1.0 + 0.07 * wp.randn(st))
    up = 0.0
    ou = 0.0
    fw = 0.0
    x = 0.0
    y = 0.0  # one jet: sc, its drops: st; the jet weakens while it runs
    if sd == 0.0:
        x = az * 11.5
        y = y0 + dy * 1.8
        up = gn * (5.0 + 17.0 * w * (1.0 - 0.35 * az * az)) * HITK_
        ou = az * 5.0 + j1 * 2.2
        fw = gn * (2.0 + 13.0 * tw) + j2 * 2.4  # the whole canal runs up the stairs
    else:  # the foot of a gate: a fan, highest at the corner that the gust meets, low and thin to both sides
        cr = wp.clamp(wp.randn(sc), -2.0, 2.4)
        cl = 0.75 + 0.5 * n2(907 + k, cr * 1.7, 0.5) + 0.35 * n2(908 + k, cr * 4.5, 1.5)
        x = x0 - sd * tw * 0.6
        y = y0 + 1.4 + 2.3 * cr
        up = gn * (1.5 + 17.5 * w * wp.exp(-0.50 * cr * cr) * wp.max(cl, 0.15)) * HITK_
        ou = -sd * (0.4 + 4.4 * tw) + j1 * 1.2
        fw = 1.5 + 3.8 * cr + j2 * 2.2
        dy = wp.clamp(0.35 + 0.25 * wp.abs(cr), 0.0, 1.0)
        dj = 0.12 + 0.34 * wp.randf(sc)
    if gn > 2.0:
        x = x0 + sd * tw * 4.5
        y = y0 + dy * 9.0
        up = (8.0 + 70.0 * wp.pow(w, 1.35) * (1.0 - 0.30 * tw)) * FANK_
        ou = sd * (0.5 + 8.5 * tw) + j1 * 1.4
        fw = 3.0 + 17.0 * dy + j2 * 2.0  # the fans
    b = a0 - dj * u - 0.03 * wp.randf(sc) - (0.045 * dy if sd != 0.0 else 0.0)
    fine = 1.0 if wp.randf(st) < 0.35 else 0.0
    r = wp.min(0.0055 * wp.pow(1.0 - wp.randf(st) * 0.985, -0.60), 0.065)
    dr = 0.5 + 0.0065 / r
    o = 0.80
    if fine > 0.5:
        r = 0.0035
        dr = 4.2
        o = 0.6
    life = 0.6 + 0.9 * wp.randf(st)
    if b <= 0.0 or b > life:
        return
    ks = vec3(ou * st_ + wp.randn(st) * 0.35, fw * st_ + wp.randn(st) * 0.35, up * st_ + wp.randn(st) * 0.35)
    e = wp.exp(-dr * b)
    vt = vec3(0.0, 8.0 * wp.exp(-b), -9.81 / dr if fine < 0.5 else 1.4)
    p = vec3(x, y, 0.05) + vt * b + (ks - vt) * ((1.0 - e) / dr)
    v = vt + (ks - vt) * e
    p = p + wp.curlnoise(wp.uint32(778), vec4(p[0] * 0.5, p[1] * 0.5, p[2] * 0.5, b)) * wp.min(
        b * b * (3.0 + 7.0 * fine), 1.6
    )
    if sd == 0.0:  # over the steps
        fl = wp.max((p[1] - 1957.0) * 0.758 - 1.5, 0.0)
        if p[2] < fl:
            return
    if p[2] < 0.0:
        return
    ps[i] = p
    vs[i] = v
    ss[i] = r
    cs[i] = vec4(1.0, 1.0, 1.0, 0.0)
    op[i] = o * wp.smoothstep(0.0, 0.04, b) * (1.0 - wp.smoothstep(life * 0.55, life, b))

@wp.kernel
def _hide(
    ps: wp.array[wp.vec3f],
    vs: wp.array[wp.vec3f],
    ss: wp.array[float],
    op: wp.array[float],
    vm: wp.array[wp.mat44f],
    q: Q,
    gs: wp.array3d[float],
    thick: float,
    lo: int,
    hi: int,
):
    """what every drop hides, spread over the open shutter like the drop itself (core.Canvas.hide takes one moment
    only: at this speed that would punch dark holes into the streaks)"""
    i = wp.tid()
    o = op[i]
    if o <= 0.0:
        return
    st = wp.rand_init(q.seed + 333, i)
    nv = vm.shape[0]
    # one sample every two cells: fewer would leave dark dots
    n = wp.clamp(int(streak(vm, q, ps[i], vs[i]) / (float(q.dv) * 2.0)) + 1, lo, hi)
    for k in range(n):
        s = (float(k) + wp.randf(st)) / float(n)
        e = wp.transform_point(vm[wp.min(int(s * float(nv)), nv - 1)], ps[i] + vs[i] * ((s - 0.5) * q.sh / 24.0))
        z = -e[2]
        if z < q.z0:
            continue
        r = ss[i] * q.focal / z
        an = wp.randf(st) * 6.2832
        rj = r * wp.sqrt(wp.randf(st))
        x = (q.cx + e[0] / z * q.focal + rj * wp.cos(an)) / float(q.dv) - 0.5
        y = (q.cy - e[1] / z * q.focal + rj * wp.sin(an)) / float(q.dv) - 0.5
        m = wp.min(3.14159 * r * r * o * thick / float(q.dv * q.dv), 3.0) / float(n)
        c = int(wp.log(z / q.z0) * q.lz)
        a = int(wp.floor(x))
        b = int(wp.floor(y))
        u = x - float(a)
        v = y - float(b)
        if c < 0 or c >= gs.shape[2] or a < 0 or b < 0 or a >= gs.shape[1] - 1 or b >= gs.shape[0] - 1:
            continue
        _ = wp.atomic_add(gs, b, a, c, m * (1.0 - u) * (1.0 - v))
        _ = wp.atomic_add(gs, b, a + 1, c, m * u * (1.0 - v))
        _ = wp.atomic_add(gs, b + 1, a, c, m * (1.0 - u) * v)
        _ = wp.atomic_add(gs, b + 1, a + 1, c, m * u * v)

@wp.kernel
def _soft(gs: wp.array3d[float], out: wp.array3d[float]):
    """3x3 blur of the depth slices: no blocks in the shade of the drops"""
    j, i, k = wp.tid()
    h = gs.shape[0]
    w = gs.shape[1]
    s = wp.float32(0.0)
    for a in range(-1, 2):
        for b in range(-1, 2):
            s += (
                gs[wp.clamp(j + a, 0, h - 1), wp.clamp(i + b, 0, w - 1), k]
                * (2.0 - wp.abs(float(a)))
                * (2.0 - wp.abs(float(b)))
            )
    out[j, i, k] = s * 0.0625

# ---------------------------------------------------------------- past the lens
def gate_pass(f: int) -> float:
    """how much water flies past the glass: most when the camera breaks through what the gates have thrown up"""
    return LENSK * float(
        np.clip((f - 2091) / 2.5, 0, 1)
        * np.clip((2130.0 - f) / 3.0, 0, 1)
        * (0.30 + 1.0 * sum(math.exp(-(((f - c) / 1.1) ** 2)) for c in (2093.6, 2104.6, 2115.3, 2124.4, 2127.8)))
    )

def lens(drops: Drops, f: int, cam: Cam, r: F64) -> None:
    """drops in an endless box that rides with the camera; the air of the flight carries them, so they cross the
    picture in several frames"""
    p, q = cam.pos(f), cam.pos(f + 1)
    v = (q - p) * 24
    m = cam.raw(f)[:16].reshape(4, 4)
    b = np.array((4.4, 4.4, 7.0))
    rel = np.stack([(r[:, 3] - 0.5) * 9, (r[:, 4] - 0.5) * 9 - 1.5, 26 + 44 * r[:, 5]], 1)
    x = np.mod(r[:, :3] * b + rel * (f - 2080) / 24.0, b) - b * np.array((0.5, 0.5, 1.0))
    w = x @ m[:3, :3].T + p
    u = rel @ m[:3, :3].T + v
    o = np.clip((-x[:, 2] - 0.25) / 0.5, 0, 1) * np.clip((7 + x[:, 2]) / 1.5, 0, 1) * (w[:, 2] > 0.05)
    _ = drops.put(0, w.astype("f4"), u.astype("f4"), o=(o * gate_pass(f)).astype("f4"))

# ---------------------------------------------------------------- a frame
def setup(cam: Cam, f: int, c: Canvas, lt: Light, n: float, seed: int = 5) -> Q:
    q = Q()
    p = cam.pos(f)
    q.f = float(f)
    q.y0 = Y0
    q.f0 = F_0
    q.v = V0
    q.ylo = float(max(p[1] - 5.0, 1508.0))
    q.yhi = float(max(min(front(f), END + 6), q.ylo + 1.0))
    q.near = 9.0
    q.n = int(n)
    q.seed = seed
    q.width, q.height = cam.width, cam.height
    q.focal = c.focal
    q.cx, q.cy = c.cx, c.cy
    q.sh = cam.sh
    q.eye = vec3(*map(float, p))
    q.sun = vec3(*map(float, SUN))
    q.sun_col = vec3(*LOOK.sun_col)
    q.sky_col = vec3(*LOOK.sky_col)
    q.zen = vec3(0.045, 0.17, 0.51)
    q.hor = vec3(0.62, 0.60, 0.56)
    q.lo = vec3(*map(float, lt.lo))
    q.cell = lt.cell
    q.z0 = c.near
    q.lz = c.lz
    q.dv = c.dv
    q.gain = 1.0
    q.mir = 0.0
    q.zmax = 40.0
    q.x0 = 5.3
    q.fa, q.fb = FADE
    return q

def stream(c: Canvas, light: Light, pr: wp.array[wp.vec4f], q: Q, mode: int, gs: wp.array3d[float], n: int) -> None:
    """the sheets of water, see _film"""
    q.n = n
    _ = wp.launch(
        kernel=_film,
        dim=n,
        inputs=[pr, c.views, light.ts, light.tu, gs, c.coarse if q.mir == 0 else c.mirror_depth(), c.light, q, mode],
        device=DEV,
    )

def blur(c: Canvas, shine: Shine) -> tuple[float, float]:
    """circle of confusion (pixels, for a point at the distance of 1 m) and focus distance"""
    r = c.cam.raw(c.f)
    stop = shine.fstop or r[20]
    focus = shine.focus or max(r[21], 0.1)
    return float((r[16] * 1e-3) ** 2 / stop / (r[17] * 1e-3) * c.width * 0.5) if stop else 0.0, float(focus)

def streaks(c: Canvas, drops: Drops, light: Light, q: Q, shine: Shine) -> None:
    """the drops that split() has set aside in drops.far"""
    coc, focus = blur(c, shine)
    _ = wp.launch(
        kernel=lines,
        dim=drops.n,
        inputs=[
            drops.pos,
            drops.vel,
            drops.size,
            drops.far,
            drops.color,
            c.views,
            light.ts,
            light.tu,
            c.grid,
            c.coarse,
            c.light,
            q,
            vec3(*shine.back_col),
            shine.g,
            shine.mixg,
            coc,
            focus,
            float(shine.thick),
            float(shine.glint),
        ],
        device=DEV,
    )

def flying(c: Canvas, drops: Drops, light: Light, q: Q, limit: float, shine: Shine) -> None:
    """short streaks (up to `limit` pixels) as dabs, longer ones as lines"""
    _ = wp.launch(
        split, dim=drops.n, inputs=[drops.pos, drops.vel, drops.own, c.views, q, limit, drops.far], device=DEV
    )
    c.draw(drops, light, SUN, shine)
    streaks(c, drops, light, q, shine)

def stats(light: Light) -> None:
    """how dense the water is, to set LF and LIGHT by"""
    a, t, u = light.grid.numpy(), light.ts.numpy(), light.tu.numpy()
    on = a > 0.02
    mid = 26 * 2

    def spread(v: F32) -> F32:
        return np.round(np.percentile(v, [10, 50, 90]), 2)

    say(
        "  extinction /m",
        spread(a[on]),
        "to the sun",
        spread(t[on]),
        "up",
        spread(u[on]),
        "left",
        spread(t[: mid - 8][on[: mid - 8]]),
        "right",
        spread(t[mid + 8 :][on[mid + 8 :]]),
    )

def main(argv: list[str]) -> None:
    pct = opt(argv, "--pct", PERCENT)
    ns = opt(argv, "--n", 1.0)
    w, h = round(1920 * pct / 100), round(1080 * pct / 100)
    cam = Cam.read(f"{R}/shots/S24/cam.json", w, h, shutter=0.30)
    a, b = map(int, opt(argv, "--frames", "2083-2136").split("-"))
    fr = sorted({int(x) for x in opt(argv, "--only", "").split(",")}) if "--only" in argv else range(a, b + 1)
    out = opt(argv, "--out", f"{R}/shots/S24/fx")
    prev = opt(argv, "--prev", "")
    on = opt(argv, "--parts", "film,beads,mist,puffs,hits,lens").split(",")
    t0 = time.time()
    pr: wp.array[wp.vec4f] = wp.array(profile(cam), dtype=vec4, device=DEV)
    per = (44000.0 * ns, 30000.0 * ns, 150.0)  # beads, mist, puffs on a metre of the canal
    span = 132.0
    pool = [Drops(int(v * span) + 4, k + 1) for k, v in enumerate(per)]
    beads, mist, puffs = pool
    ht = np.array([(e.frame, e.side * e.plinth if e.side else 0.0, e.y, float(e.side)) for e in HITS], "f4")
    hts: wp.array[wp.vec4f] = wp.array(ht, dtype=vec4, device=DEV)
    hs: wp.array[wp.vec4f] = wp.array(np.array([(e.strength, 0, 0, 0) for e in HITS], "f4"), dtype=vec4, device=DEV)
    hits = Drops(int(8.5e6 * ns), 9)
    rl = np.random.default_rng(4).random((950, 6))
    past = Drops(len(rl), 11)
    _ = past.put(
        at=0,
        ss=np.exp(np.random.default_rng(6).normal(math.log(0.0052), 0.50, len(rl))).clip(0.0015, 0.016),
        bs=0.0,
        ls=1e6,
        ks=0.0,
        cs=np.tile([1.0, 1.0, 1.0, 0.0], (len(rl), 1)),
        o=np.zeros(len(rl)),
    )
    for ds in (*pool, hits):
        ds.born.zero_()
        ds.life.fill_(1e6)
    for f in fr:
        zp = gate.frame("S24", f)
        zp = zp if os.path.exists(zp) and not prev else f"{prev or R + '/shots/_prev/S24'}/exr/{f:04d}.exr"
        z = read_zc(zp, w, h) if os.path.exists(zp) else None
        t = time.time()
        p = cam.pos(f)
        c = Canvas(cam, f, z, near=0.45, far=900.0, slices=120, dv=2, moments=64)
        y1 = float(min(front(f) + 4, 1996.0))
        y0 = float(max(min(p[1] - 4, y1 - 20), 1496.0))
        lt = Light((float(p[0]) - 26, y0, -0.4), (float(p[0]) + 26, max(y1, y0 + 24), 24.0), 0.5)
        q = setup(cam, f, c, lt, 11e6 * ns * (pct / 100) ** 1.2)
        i0 = max(q.ylo - 9.0, 1460.0)
        ln = min(q.yhi - i0, span)
        for k, ds in enumerate(pool):
            m = min(int(ln * per[k]), ds.n)
            ds.own.zero_()
            _ = wp.launch(
                kernel=_drops,
                dim=max(m, 1),
                inputs=[
                    pr,
                    q,
                    int((i0 - 1460.0) * per[k]),
                    float(per[k]),
                    k,
                    ds.pos,
                    ds.vel,
                    ds.size,
                    ds.own,
                    ds.color,
                ],
                device=DEV,
            )
        _ = wp.launch(
            _hits,
            dim=hits.n,
            inputs=[hts, hs, q, len(HITS), hits.pos, hits.vel, hits.size, hits.own, hits.color],
            device=DEV,
        )
        lens(past, f, cam, rl)
        film_on = front(f) > q.ylo + 1.5
        full = q.n
        if film_on:
            stream(c, lt, pr, q, 0, lt.grid, full // 4)
        lt.add(beads, f, thick=1.0 / ns * LIGHT[0])
        lt.add(mist, f, thick=1.0 / ns * LIGHT[1])
        lt.add(puffs, f, thick=0.6)
        lt.add(hits, f, thick=0.8 / ns)
        lt.solve(SUN, steps=22)
        if "--stats" in argv:
            stats(lt)
        if film_on:
            stream(c, lt, pr, q, 1, c.grid, full // 3)
        for d, thick, lo, hi in (
            (beads, 1.0 / ns * DENS[0], 2, 96),
            (mist, 1.0 / ns * DENS[1], 1, 24),
            (puffs, DENS[2], 40, 40),
            (hits, DENS[3] / ns, 2, 96),
        ):
            _ = wp.launch(
                _hide, dim=d.n, inputs=[d.pos, d.vel, d.size, d.own, c.views, q, c.grid, thick, lo, hi], device=DEV
            )
        g2 = wp.zeros_like(c.grid)
        _ = wp.launch(_soft, dim=c.grid.shape, inputs=[c.grid, g2], device=DEV)
        _ = wp.launch(_soft, dim=c.grid.shape, inputs=[g2, c.grid], device=DEV)
        _ = wp.launch(accum, dim=c.grid.shape[:2], inputs=[c.grid], device=DEV)
        c.ready = True
        q.mir = 0.0
        limit = 60.0 * pct / 100
        if "puffs" in on:
            c.draw(puffs, lt, SUN, replace(LOOK, soft=1, rmax=150.0 * pct / 100, ztol=0.5, moments=4))
        if "film" in on and film_on:
            q.mir = 0.22
            stream(c, lt, pr, q, 2, c.grid, full // 5)
            q.mir = 0.0
            stream(c, lt, pr, q, 2, c.grid, full)
        if "mist" in on:
            flying(c, mist, lt, q, limit, replace(LOOK, thick=1.0 / ns * DENS[1], glint=0.0))
        if "beads" in on:
            flying(c, beads, lt, q, limit, replace(LOOK, thick=1.0 / ns * DENS[0], glint=0.8))
        if "hits" in on:
            flying(c, hits, lt, q, limit, replace(LOOK, thick=DENS[3] / ns, glint=0.8))
        if "lens" in on and gate_pass(f) > 0.01:  # straight streaks: for these the lens moves evenly during the shutter
            ms = cam.raw(f)[:16].reshape(4, 4)
            v = cam.pos(f + 1) - cam.pos(f)
            vm: list[F64] = []
            for k in range(64):
                mk = ms.copy()
                mk[:3, 3] += v * (((k + 0.5) / 64 - 0.5) * cam.sh)
                vm.append(np.linalg.inv(mk))
            keep = c.views
            c.views = wp.array(np.array(vm, "f4"), dtype=mat44, device=DEV)
            # eight times an eighth: one pass would show the single discs of a streak
            glass = replace(LOOK, fstop=0.75, focus=40.0, rmax=110.0 * pct / 100, thick=0.8 / 8, g=0.45)
            for j in range(8):
                c.draw(past, lt, SUN, replace(glass, seed=1 + 31 * j))
            c.views = keep
        xs = c.light.numpy()
        raw = float(xs[..., 3].max())
        xs = xs / np.maximum(xs[..., 3:], 1.0)
        write_exr(f"{out}/{f:04d}.exr", xs)
        say(
            "SPRAY",
            f,
            "t",
            round(time.time() - t, 2),
            "cover",
            round(float(xs[..., 3].mean()), 3),
            "alpha before clipping",
            round(raw, 1),
        )
    say("TOTAL", round(time.time() - t0, 1), "s  most memory used", wp.get_mempool_used_mem_high(DEV) // 2**20, "MB")

if __name__ == "__main__":
    main(sys.argv[1:])
