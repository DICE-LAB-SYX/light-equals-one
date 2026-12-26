from __future__ import annotations

import math
import time
from typing import NamedTuple

from common.gpu import wp
from common.kinds import F32, Point
from common.say import say

import numpy as np

wp.config.quiet = True

type Map = wp.array2d[float]

class Weather(NamedTuple):
    """The weather of the globe on rings round the empire, the nearest first: the high and the low layer (h,n,4: light
    of a high and of a low sun, light of the sky, cover), the light that is left on the sea (h,n,2) and the height of
    the high clouds in km, every fourth point"""

    high: F32
    low: F32
    shade: F32
    top: F32

@wp.func
def hh(i: int, j: int, k: int, s: int) -> wp.vec4f:
    st = wp.rand_init(s, (i * 7919 + j) * 6101 + k)
    return wp.vec4(wp.randf(st), wp.randf(st), wp.randf(st), wp.randf(st))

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
                r += (
                    (u[0] if x == 1 else 1.0 - u[0])
                    * (u[1] if y == 1 else 1.0 - u[1])
                    * (u[2] if z == 1 else 1.0 - u[2])
                    * hh(i + x, j + y, k + z, s)[0]
                )
    return r * 2.0 - 1.0

@wp.func
def discs(p: wp.vec3f, s: int) -> float:
    """heaps: union of round tops of very different size, 0..1"""
    i = int(wp.floor(p[0]))
    j = int(wp.floor(p[1]))
    k = int(wp.floor(p[2]))
    a = wp.float32(0.0)
    for x in range(-1, 2):
        for y in range(-1, 2):
            for z in range(-1, 2):
                q = hh(i + x, j + y, k + z, s)
                r = 0.30 + 0.80 * q[3] * q[3]
                e = wp.length(wp.vec3(float(i + x) + q[0], float(j + y) + q[1], float(k + z) + q[2]) - p) / r
                a = wp.max(a, wp.sqrt(wp.max(0.0, 1.0 - e * e)) * r)
    return wp.min(a, 1.0)

@wp.func
def kp(ln: float) -> float:
    # slope of the spiral: 1.5 near the eye, 1.12 beyond 1000 km. (With 3.2 the arms lie almost along circles, and
    # the storm looks like a record)
    return 1.12 + 0.40 * wp.smoothstep(6.9, 4.2, ln)

@wp.func
def kl(ln: float) -> float:
    """its integral from ln=6.9"""
    t = wp.clamp((6.9 - ln) / 2.7, 0.0, 1.0)
    return 1.12 * (ln - 6.9) - 0.40 * 2.7 * (t * t * t - 0.5 * t * t * t * t) - 0.40 * wp.max(4.2 - ln, 0.0)

@wp.func
def cyl(ph: float, ln: float, f: float, s: int) -> wp.vec3f:
    return wp.vec3(wp.cos(ph) * f, wp.sin(ph) * f, ln * f + float(s) * 3.7)

@wp.func
def along(ph: float, ln: float, f: float, ss: float, n: int, s: int, k: float) -> float:
    """noise combed along the lines d(phi)=k d(ln rho): mean over n steps of a way ss (in cells)"""
    c = 1.0 / wp.sqrt(1.0 + k * k)
    r = wp.float32(0.0)
    for i in range(n):
        t = ((float(i) + 0.5) / float(n) - 0.5) * ss / f
        r += vn(cyl(ph + k * c * t, ln + c * t, f, s), s)
    return r / wp.sqrt(float(n))

@wp.func
def curl(ph: float, ln: float, k: float, f: float, g: float, s: int) -> float:
    """noise that is drawn out along the lines ph - k ln(rho) = const, which run into the eye: f cells for one
    radian across them, g for one unit of ln(rho) along them"""
    a = ph - k * ln
    return vn(wp.vec3(wp.cos(a) * f, wp.sin(a) * f, ln * g + float(s) * 3.7), s)

@wp.func
def win(x: float, a: float, b: float, c: float, d: float) -> float:
    return wp.smoothstep(a, b, x) * wp.smoothstep(d, c, x)

@wp.func
def grains(ph: float, ln: float, rho: float, a: float, b: float, ss: float, n: int, s: int, kind: int) -> float:
    """noise whose grain keeps its true size between a and b km at any distance: octaves of the log-polar plane
    fade in and out as the scale goes by"""
    r = wp.float32(0.0)
    w_ = wp.float32(0.0)
    k0 = int(wp.floor(wp.log2(rho / b)))
    for i in range(8):
        k = k0 + i
        f = wp.pow(2.0, float(k))
        la = rho / f
        if la < a * 0.5:
            break
        w = win(wp.log2(la), wp.log2(a) - 1.0, wp.log2(a), wp.log2(b) - 0.5, wp.log2(b) + 0.5) * wp.pow(la / b, 0.35)
        if w <= 0.0 or f < 1.0:
            continue
        q = 0.0
        if kind == 0:
            q = along(ph, ln, f, ss, n, s + k * 13, kp(ln))
        elif kind == 2:
            q = along(ph, ln, f, ss, n, s + k * 13, 0.55)
        else:
            q = discs(cyl(ph, ln, f, s + k * 13), s + k * 13) * 2.0 - 1.0
        r += w * q
        w_ += w
    return r / wp.max(w_, 1e-6)

@wp.func
def turnabout(p: wp.vec2f, c: wp.vec2f, r: float, a: float) -> wp.vec2f:
    d = p - c
    m = wp.length(d) / r
    t = a * wp.exp(-m * m)
    return c + wp.vec2(wp.cos(t) * d[0] - wp.sin(t) * d[1], wp.sin(t) * d[0] + wp.cos(t) * d[1])

@wp.func
def f2(p: wp.vec2f, s: int, n: int) -> float:
    r = wp.float32(0.0)
    a = wp.float32(0.5)
    q = wp.vec3(p[0], p[1], float(s) * 1.7)
    for i in range(n):
        r += a * vn(q, s + i)
        q = wp.vec3(q[0] * 1.6 - q[1] * 1.2 + 5.1, q[0] * 1.2 + q[1] * 1.6 + 1.7, q[2] + 3.3)
        a *= 0.54
    return r

@wp.kernel
def weather(
    l0: float,
    dl: float,
    tau: wp.array2d[float],
    top: wp.array2d[float],
    ice: wp.array2d[float],
    low: wp.array2d[float],
    lowh: wp.array2d[float],
):
    """high layer: optical depth of the solid clouds, height of their tops (km), optical depth of the veils; low
    layer: optical depth and height of the cumulus (inside 24 km cosmos_clouds.inner() puts the clouds of
    ring() instead)"""
    j, i = wp.tid()
    ph = (float(i) + 0.5) * dl - 3.14159265
    ln = l0 + (float(j) + 0.5) * dl
    rho = wp.exp(ln)
    x = rho * wp.sin(ph)
    y = rho * wp.cos(ph)
    n1 = f2(wp.vec2(wp.cos(ph) * 1.6 + ln * 0.9, wp.sin(ph) * 1.6 - ln * 0.7), 7, 5)
    slow = f2(wp.vec2(wp.cos(ph) * 1.6 - ln * 0.8 + 4.0, wp.sin(ph) * 1.6 + ln * 0.9), 17, 5)
    psi = ph - kl(ln) + 0.55 * n1
    wob = f2(wp.vec2(wp.cos(psi) * 2.6, wp.sin(psi) * 2.6 + ln * 0.9), 27, 4)
    # (noise of a fixed size in km is read in x and y. cyl(ph,ln,rho/km) varies six times faster outwards than
    # round the eye: it draws the storm full of rings)
    # ---- low cumulus in rows along the wind, more in some places than in others
    patch = grains(ph, ln, rho, 24.0, 260.0, 2.2, 4, 101, 0)
    row = grains(ph, ln, rho, 4.0, 14.0, 4.5, 6, 131, 0)
    hp = grains(ph, ln, rho, 0.45, 3.0, 1.0, 1, 151, 1)
    fr = grains(ph, ln, rho, 0.12, 0.9, 2.0, 3, 171, 0)
    clear = wp.smoothstep(2.0, 4.6, rho)
    calm_ = wp.smoothstep(900.0, 2200.0, rho)
    melt = wp.smoothstep(240.0, 1000.0, rho)
    cov = (
        0.02
        + 0.62 * patch
        + 0.46 * row * (1.0 - 0.62 * melt)
        + 0.10 * wob
        - 0.16 * melt
        - calm_ * (0.18 - 0.9 * f2(wp.vec2(x, y) * (1.0 / 800.0), 109, 4))
    )
    ec = hp * 0.62 + fr * 0.26 + cov * 0.70 - 0.18
    lowt = wp.smoothstep(0.0, 0.40, ec) * wp.smoothstep(-0.40, 0.20, cov) * clear
    t1 = lowt * lowt * 15.0
    h1 = (0.6 + 2.2 * wp.sqrt(wp.max(ec, 0.0))) * lowt
    # ---- the wall of the eye and the shield. The edge of the eye is no ring: the clouds of the wall are drawn inwards
    # in tongues along spirals of 27 degrees, uneven in size, which taper, fray and break up into shreds over the open
    # sea.
    # Above them the wall rises like a funnel, with folds along the same spirals and round heads of cloud on it
    # (Isabel from the space station, ISS007-E-14742 and 14883)
    lr = ln - 2.944
    e1 = curl(ph, ln, 2.0, 1.05, 0.75, 701)
    e2 = curl(ph, ln, 2.0, 2.2, 1.5, 703)
    e3 = curl(ph, ln, 1.9, 4.6, 3.6, 705)
    e4 = curl(ph, ln, 1.8, 9.7, 9.0, 707)
    fr3 = grains(ph, ln, rho, 0.25, 1.6, 1.0, 2, 613, 0)
    fr2 = grains(ph, ln, rho, 0.9, 4.5, 1.3, 2, 615, 0)
    edge = 0.34 * e1 + 0.24 * e2 + 0.18 * e3 + 0.10 * e4
    xw = 19.0 * (lr - edge) + 1.0 * fr2 + 0.6 * fr3
    wall = wp.smoothstep(-0.2, 2.6, xw)
    rq = 0.55 * slow + 0.55 * wob + 0.25 * wp.cos(ph + 0.9)
    reach = 205.0 * (1.0 + wp.max(rq, 0.0) - wp.max(-rq, 0.0) / (1.0 + 1.1 * wp.max(-rq, 0.0)))
    cir = grains(ph, ln, rho, 14.0, 60.0, 5.0, 9, 503, 2) * 0.65 + vn(wp.vec3(x / 60.0, y / 60.0, 1.3), 509) * 0.7
    cir2 = grains(ph, ln, rho, 5.0, 18.0, 6.0, 10, 521, 2) * 0.75
    hair = wp.smoothstep(720.0, 220.0, rho)
    shield = wall * wp.smoothstep(1.35, 0.55, rho / reach + 0.22 * cir + 0.12 * cir2)
    fine = grains(ph, ln, rho, 0.9, 6.0, 2.0, 4, 233, 0)
    lump = grains(ph, ln, rho, 2.0, 22.0, 1.0, 2, 223, 0)
    rip = (
        vn(wp.vec3(x / 4.6, y / 4.6, 2.1), 211)
        * wp.smoothstep(50.0, 130.0, rho)
        * wp.smoothstep(-0.1, 0.4, slow + 0.6 * wob)
    )
    moat = wp.smoothstep(0.42, 0.95, 0.5 + 0.5 * wp.cos(2.0 * psi + 1.6 * wob + 0.6) + 0.35 * slow) * win(
        x=rho, a=40.0, b=85.0, c=140.0, d=250.0
    )
    bur = wp.smoothstep(0.10, 0.95, grains(ph, ln, rho, 14.0, 70.0, 1.8, 3, 241, 0) + 0.25 * slow) * wp.smoothstep(
        27.0, 40.0, rho
    )
    ww = grains(ph, ln, rho, 1.5, 6.0, 1.0, 1, 245, 0)
    wv = grains(ph, ln, rho, 1.5, 6.0, 1.0, 1, 246, 0)
    bub = 0.45 * grains(ph + 0.055 * ww, ln + 0.055 * wv, rho, 1.0, 6.0, 1.0, 1, 247, 1) + 0.80 * grains(
        ph=ph + 0.03 * wv, ln=ln + 0.03 * ww, rho=rho, a=0.8, b=4.5, ss=1.0, n=1, s=249, kind=0
    )
    up = wp.max(19.0 * (lr - 0.27 * e1 - 0.19 * e2 - 0.05 * e3), 0.0)
    # few and broad: narrow folds change places with their shadows from frame to frame
    fold = 0.80 * curl(ph, ln, 2.0, 1.7, 1.0, 721) + 0.42 * curl(ph, ln, 1.9, 3.8, 2.4, 723)
    st_ = wp.smoothstep(75.0, 27.0, rho)
    climb = 1.0 - wp.exp(-up / (10.0 + 3.0 * slow))
    t2 = (
        shield
        * (5.0 * wp.smoothstep(0.0, 1.6, xw) + 21.0 * wp.smoothstep(1.0, 7.0, xw) + 26.0 * bur)
        * (1.0 - 0.80 * moat)
    )
    qu = 0.13 + 0.87 * wp.smoothstep(34.0, 120.0, rho)
    # long folds of the shield, along the same inward spiral
    arms = (
        (
            0.80 * curl(ph, ln, 1.6, 6.0, 1.4, 745)
            + 0.55 * curl(ph, ln, 1.55, 13.0, 3.2, 747)
            + 0.28 * curl(ph, ln, 1.5, 27.0, 7.0, 749)
        )
        * wp.smoothstep(34.0, 75.0, rho)
        * wp.smoothstep(460.0, 240.0, rho)
    )
    h2 = (
        0.55
        + 12.4 * climb
        + 1.35 * arms
        + (1.45 * fold + 0.55 * grains(ph, ln, rho, 1.6, 7.0, 1.2, 2, 657, 0) + 0.42 * bub)
        * st_
        * wp.smoothstep(0.0, 5.0, xw)
        + (0.62 * fine + 1.25 * lump) * qu
        + 1.5 * f2(wp.vec2(x, y) * (1.0 / 34.0), 681, 3) * wp.smoothstep(38.0, 90.0, rho)
        + 0.20 * rip
        + (1.0 * bur + 0.75 * (bub + 0.35) * bur)
        - 3.3 * moat
    )
    # low stratocumulus on the floor of the eye: loose fields and streamers that the wind draws in from the foot
    # of the wall, none over the city
    sc = grains(ph, ln, rho, 0.35, 2.4, 1.1, 2, 671, 0)
    sd = (
        0.80 * curl(ph, ln, 1.55, 1.7, 1.3, 731)
        + 0.62 * curl(ph, ln, 1.55, 3.9, 3.4, 733)
        + 0.32 * curl(ph, ln, 1.5, 8.6, 8.0, 735)
        + 0.10 * sc
        + 0.60 * wp.smoothstep(7.0, 18.0, rho)
        - 0.34
    )
    strato = wp.smoothstep(0.0, 0.70, sd) * win(rho, 4.5, 10.0, 40.0, 60.0) * wp.smoothstep(3.5, -1.5, xw)
    # ---- rain bands: arms of unequal strength and length. The inner edge is firm, the outer one frays; far out an arm
    # breaks into heaps and dies away
    bd = wp.float32(0.0)
    vl = wp.float32(0.0)
    for a in range(6):
        q = hh(a, 3, 5, 77)
        pa = float(a) * 1.0472 + 0.75 * (q[0] - 0.5)
        st = 0.55 + 0.60 * q[1]
        r1 = 520.0 + 800.0 * q[2] * q[2] + 160.0 * float(a % 2)
        w_ = (0.17 + 0.13 * q[3]) * wp.pow(260.0 / wp.max(rho, 60.0), 0.42)
        d = psi - pa + 0.16 * wob
        d = d - 6.2831853 * wp.floor(d / 6.2831853 + 0.5)
        e = d / w_
        pr = wp.exp(-e * e * wp.lerp(2.6, 0.75, wp.step(-e))) * st * wp.smoothstep(r1 * 1.35, r1 * 0.35, rho)
        bd = wp.max(bd, pr)
        vl = wp.max(vl, st * wp.exp(-(e + 1.1) * (e + 1.1) * 0.30) * wp.smoothstep(r1 * 1.6, r1 * 0.4, rho))
    cell = grains(ph, ln, rho, 6.0, 46.0, 1.8, 3, 307, 0) * 0.62 + grains(
        ph=ph, ln=ln, rho=rho, a=2.0, b=16.0, ss=1.0, n=1, s=317, kind=1
    ) * 0.38 * wp.smoothstep(900.0, 300.0, rho)
    tex = grains(ph, ln, rho, 0.8, 5.0, 2.0, 3, 331, 0)
    eb = bd * 1.10 + 0.58 * cell + 0.15 * tex - 0.62 - 0.28 * wp.smoothstep(350.0, 1200.0, rho)
    band = wp.smoothstep(0.0, 0.50, eb) * wp.smoothstep(70.0, 170.0, rho)
    t3 = band * band * 36.0
    h3 = 2.6 + 9.2 * wp.smoothstep(0.0, 0.62, eb) + 0.7 * tex + 0.5 * bub
    # ---- the weather of the globe: fronts, whirls, a belt of storms in the south, fields of small cells
    whirl = wp.vec2(x, y)
    whirl = turnabout(whirl, wp.vec2(-3900.0, 2500.0), 1500.0, 3.2)
    whirl = turnabout(whirl, wp.vec2(3300.0, -3700.0), 1300.0, -2.9)
    whirl = turnabout(whirl, wp.vec2(4700.0, 2900.0), 1700.0, 2.8)
    whirl = turnabout(whirl, wp.vec2(-2300.0, -5200.0), 1500.0, -3.0)
    whirl = turnabout(whirl, wp.vec2(700.0, 6100.0), 1600.0, 2.6)
    whirl = turnabout(whirl, wp.vec2(-6400.0, -900.0), 1700.0, -2.7)
    whirl = turnabout(whirl, wp.vec2(0.0, 0.0), 1600.0, 2.6)
    wx = f2(whirl * (1.0 / 2100.0) + wp.vec2(3.0, 1.0), 401, 5)
    wy = f2(whirl * (1.0 / 2100.0) + wp.vec2(8.0, 5.0), 411, 5)
    drawn = whirl + wp.vec2(wx, wy) * 900.0
    band_ = wp.vec2(drawn[0] * 0.45 + drawn[1] * 0.12, drawn[1] * 1.25 - drawn[0] * 0.10)
    big = f2(drawn * (1.0 / 3000.0) + wp.vec2(2.0, 7.0), 421, 3)
    sheet = f2(band_ * (1.0 / 1300.0), 431, 6)
    mid_ = f2(band_ * (1.0 / 360.0), 441, 6)
    fro = 1.0 - wp.abs(f2(band_ * (1.0 / 2300.0) + wp.vec2(1.0, 9.0), 435, 5) + 0.06 * mid_) * 5.2
    sm = grains(ph, ln, rho, 6.0, 70.0, 1.5, 3, 451, 0)
    cel = grains(ph, ln, rho, 14.0, 60.0, 1.0, 1, 461, 0)
    brk = f2(wp.vec2(x, y) * (1.0 / 420.0) + wp.vec2(wx, wy) * 0.8, 481, 6)
    itcz = wp.exp(-wp.pow((y + 3300.0 + 900.0 * wx) / 380.0, 2.0))
    cellf = wp.smoothstep(0.02, 0.30, f2(drawn * (1.0 / 1500.0) + wp.vec2(6.0, 3.0), 471, 3))
    far = wp.smoothstep(480.0, 1500.0, rho * (1.0 + 0.45 * slow))
    eg = (
        0.62 * wp.max(fro, 0.0) * wp.smoothstep(-0.32, 0.22, big)
        + 0.62 * itcz * (0.4 + 1.8 * mid_)
        + 1.00 * sheet
        + 0.70 * mid_
        + 0.42 * sm
        + 0.85 * brk
        + 0.50 * big
        - 0.26
    )
    g = wp.smoothstep(0.0, 0.85, eg) * far
    g2 = cellf * wp.smoothstep(0.02, 0.85, cel * 1.1 + 0.8 * mid_ + 0.35 * sm) * (1.0 - g) * far
    t4 = g * g * (2.5 + 25.0 * wp.smoothstep(-0.32, 0.42, mid_ + 0.5 * sm + 0.35 * brk)) + g2 * g2 * 5.0
    h4 = 1.8 + 8.0 * wp.smoothstep(0.1, 0.95, eg) + 0.6 * sm
    ew = 1.15 * sheet + 0.55 * wp.max(fro, 0.0) + 0.60 * mid_ + 0.75 * brk + 0.55 * big + 0.07 * cir + 0.02
    # ---- together: depths add, the highest solid cloud is seen
    t1 = t1 * (1.0 - 0.93 * melt) + melt * 0.80 * wp.pow(wp.smoothstep(-0.32, 0.55, cov), 1.6)
    t1 = t1 * wp.smoothstep(22.0, 30.0, rho)
    low[j, i] = t1 * (1.0 - 0.7 * shield) * (1.0 - 0.5 * calm_) + strato * strato * 8.0
    lowh[j, i] = h1 * wp.smoothstep(0.0, 1.0, t1) * (1.0 - melt) + strato * (0.80 + 0.30 * sc)
    high = wp.max(0.0, h2 * wp.smoothstep(0.0, 4.0, t2))
    high = wp.max(high, h3 * wp.smoothstep(0.0, 4.0, t3))
    high = wp.max(high, h4 * wp.smoothstep(0.0, 4.0, t4))
    tau[j, i] = t2 + t3 + t4
    top[j, i] = high
    # ---- veils of ice: feathers blown outwards from the shield and from the outer edge of the arms
    th3 = grains(ph, ln, rho, 1.0, 6.0, 8.0, 9, 541, 2)
    broad = f2(wp.vec2(wp.cos(psi) * 1.5 + ln * 1.4, wp.sin(psi) * 1.5 - ln * 0.8), 547, 5)
    th = 0.5 + (0.40 * cir + 0.30 * cir2 + 0.20 * th3) * (0.18 + 0.82 * hair) + 0.55 * broad * (1.0 - 0.6 * hair)
    v1 = (
        wall
        * wp.smoothstep(2.0, 16.0, xw)
        * wp.smoothstep(2.3, 0.7, rho / reach)
        * wp.smoothstep(0.30, 1.0, th + 0.28 * wp.smoothstep(1.8, 0.8, rho / reach))
        * 2.4
    )
    v2 = (
        wp.smoothstep(0.34, 1.10, th * 0.70 + 0.62 * vl - 0.10 + 0.25 * slow)
        * wp.smoothstep(110.0, 260.0, rho)
        * wp.smoothstep(1500.0, 620.0, rho * (1.0 + 0.4 * slow))
        * 2.0
    )
    v3 = far * wp.smoothstep(0.12, 1.05, ew) * (1.0 + 0.16 * cir + 0.35 * mid_) * 1.7
    ice[j, i] = v1 + v2 + v3

@wp.func
def smp(a: wp.array2d[float], u: float, v: float) -> float:
    n = a.shape[1]
    m = a.shape[0]
    x = u - 0.5
    y = wp.clamp(v - 0.5, 0.0, float(m) - 1.001)
    i = int(wp.floor(x))
    j = int(wp.floor(y))
    s = x - float(i)
    t = y - float(j)
    i0 = ((i % n) + n) % n
    i1 = (i0 + 1) % n
    return wp.lerp(wp.lerp(a[j, i0], a[j, i1], s), wp.lerp(a[j + 1, i0], a[j + 1, i1], s), t)

@wp.func
def uv(x: float, y: float, l0: float, dl: float) -> wp.vec2f:
    r = wp.max(wp.length(wp.vec2(x, y)), 0.01)
    return wp.vec2((wp.atan2(x, y) + 3.14159265) / dl, (wp.log(r) - l0) / dl)

@wp.kernel
def shine(
    ice: wp.array2d[float],
    hid: wp.array2d[float],
    soft: wp.array2d[float],
    cta: wp.array2d[float],
    cto: wp.array2d[float],
    l0: float,
    dl: float,
    ss: wp.vec3f,
    lit: wp.array2d[float],
    sea: wp.array2d[float],
):
    """sunlight on the tops (relief, cast shadows) and on the sea under them"""
    j, i = wp.tid()
    ph = (float(i) + 0.5) * dl - 3.14159265
    rho = wp.exp(l0 + (float(j) + 0.5) * dl)
    x = rho * wp.sin(ph)
    y = rho * wp.cos(ph)
    w = rho * dl
    here = hid[j, i]
    h = wp.normalize(wp.vec3(ss[0], ss[1], 0.0))
    tn = ss[2] / wp.sqrt(1.0 - ss[2] * ss[2])
    o1 = wp.float32(0.0)
    o0 = wp.float32(0.0)
    s = float(w * 0.8)
    st = float(w * 0.9)
    for _n in range(120):
        q = uv(x + h[0] * s, y + h[1] * s, l0, dl)
        hq = smp(cto, q[0], q[1])
        tq = smp(cta, q[0], q[1])
        a = 1.0 - wp.exp(-tq * 0.45)
        o1 = wp.max(o1, a * wp.smoothstep(-0.10, 0.55, (hq - here - s * tn) / (0.35 + 0.10 * s * tn)))
        o0 = wp.max(o0, a * wp.smoothstep(-0.05, 0.45, (hq - s * tn) / (0.30 + 0.10 * s * tn)))
        s += st
        st *= 1.034
        if s * tn > 16.0:
            break
    e = w * 1.3
    dx = wp.vec2(h[0], h[1])
    ua = uv(x + dx[0] * e, y + dx[1] * e, l0, dl)
    ub = uv(x - dx[0] * e, y - dx[1] * e, l0, dl)
    g1 = (smp(hid, ua[0], ua[1]) - smp(hid, ub[0], ub[1])) / (2.0 * e)
    g2 = (smp(soft, ua[0], ua[1]) - smp(soft, ub[0], ub[1])) / (2.0 * e)
    gr = g1 * 0.42 + g2 * 0.58
    nl = (ss[2] - gr * wp.sqrt(1.0 - ss[2] * ss[2])) / wp.sqrt(1.0 + gr * gr)
    dif = wp.max(nl, 0.0)
    wrap = wp.max(nl + 0.18, 0.0) / 1.18
    level = 0.52 * dif + 0.48 * wrap
    level = level / (0.25 + 0.75 * level)
    lit[j, i] = level * (1.0 - 0.86 * o1)
    sea[j, i] = (1.0 - 0.80 * o0) * wp.exp(-ice[j, i] * 0.16)

@wp.kernel
def blur(a: wp.array2d[float], r: int, ax: int, o: wp.array2d[float]):
    j, i = wp.tid()
    s = wp.float32(0.0)
    w = wp.float32(0.0)
    n = a.shape[1]
    m = a.shape[0]
    for k in range(-r, r + 1):
        g = wp.exp(-2.5 * float(k * k) / float(r * r + 1))
        if ax == 0:
            s += g * a[j, ((i + k) % n + n) % n]
        else:
            s += g * a[wp.clamp(j + k, 0, m - 1), i]
        w += g
    o[j, i] = s / w

@wp.kernel
def both(
    a: wp.array2d[float],
    ah: wp.array2d[float],
    b: wp.array2d[float],
    bh: wp.array2d[float],
    t: wp.array2d[float],
    h: wp.array2d[float],
):
    j, i = wp.tid()
    t[j, i] = a[j, i] + b[j, i]
    h[j, i] = wp.max(ah[j, i], bh[j, i])

@wp.kernel
def pack(
    tau: wp.array2d[float],
    ice: wp.array2d[float],
    top: wp.array2d[float],
    soft: wp.array2d[float],
    l1: wp.array2d[float],
    l2: wp.array2d[float],
    s1: wp.array2d[float],
    arr: wp.array2d[wp.vec4f],
):
    j, i = wp.tid()
    t = tau[j, i]
    c = ice[j, i]
    a = 1.0 - wp.exp(-0.42 * t)
    b = 1.0 - wp.exp(-0.40 * c)
    al = 1.0 - (1.0 - a) * (1.0 - b)
    w = a * (1.0 - b) / wp.max(al, 1e-4)  # share of the solid cloud in what is seen
    white = t * 0.16 / (1.0 + t * 0.16)
    dens = 0.40 + 0.60 * wp.min(white / 0.82, 1.0)
    steep = l1[j, i] * dens * w + 0.52 * wp.lerp(1.0, s1[j, i], 0.35) * (1.0 - w)
    flat = l2[j, i] * dens * w + 0.45 * (1.0 - w)
    # thin ice is whiter and bluer than the tops: it has the light of the whole sky
    amb = (
        0.62 + 0.30 * wp.clamp((top[j, i] - soft[j, i]) * 0.55 + 0.5, 0.0, 1.0) + 0.10 * wp.min(top[j, i] / 12.0, 1.0)
    ) * (0.55 + 0.45 * dens) * w + 1.45 * (1.0 - w)
    arr[j, i] = wp.vec4(steep, flat, amb, al)

def bake(n: int, near: float, far: float, suns: tuple[Point, Point]) -> Weather:
    """n: points on a ring; near, far: radius of the first and of the last ring (km); suns: the high and the low one"""
    t = time.time()
    dl = 2 * math.pi / n
    l0 = math.log(near)
    m = int(math.ceil((math.log(far) - l0) / dl / 16) * 16)
    dim = (m, n)

    def new() -> Map:
        return wp.zeros(dim, dtype=float)

    def soften(a: Map, r: int) -> Map:
        half, out = new(), new()
        wp.launch(blur, dim, [a, r, 0, half])
        wp.launch(blur, dim, [half, r, 1, out])
        return out

    def light(tau: Map, high: Map, veil: Map) -> tuple[F32, tuple[Map, Map]]:
        """-> the layer as it is stored, and what each sun leaves on the sea"""
        soft = soften(high, max(3, n // 700))
        lit = (new(), new())
        sea = (new(), new())
        for sun, q, s in zip(suns, lit, sea, strict=True):
            wp.launch(shine, dim, [ice, high, soft, ct, ch, l0, dl, wp.vec3(*sun), q, s])
        packed = wp.zeros(dim, dtype=wp.vec4)
        wp.launch(pack, dim, [tau, veil, high, soft, lit[0], lit[1], sea[0], packed])
        return packed.numpy(), sea

    tau, top, ice, low, lowh, ct, ch = (new() for _ in range(7))
    wp.launch(weather, dim, [l0, dl, tau, top, ice, low, lowh])
    wp.launch(both, dim, [tau, top, low, lowh, ct, ch])
    above, sea = light(tau, top, ice)
    # the edge of a shadow that falls 30 km is soft; sharp, every head on the wall drew a tooth of a comb on the sea
    shade = np.stack([soften(q, max(4, n // 260)).numpy() for q in sea], -1)
    del sea
    below, _ = light(low, lowh, new())
    tops = soften(top, 2).numpy()[::4, ::4].copy()
    say("weather map", above.shape, round(time.time() - t, 1), "s")
    return Weather(above, below, shade, tops)
