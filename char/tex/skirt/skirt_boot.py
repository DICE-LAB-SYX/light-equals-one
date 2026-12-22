from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Final

from char.lib import stitch
from char.lib.stitch import Ramp, ss, wave
from common.kinds import F64

import numpy as np
from scipy.ndimage import gaussian_filter

UM: Final[float] = 0.215
LEATHER: Final[Ramp] = [
    (0, "#F5EAE2"),
    (0.30, "#E7D5CA"),
    (0.60, "#D2B9AC"),
    (0.95, "#B3968A"),
    (1.35, "#8B6C62"),
]

# angle round the boot in degrees (90 = instep), number of the section
type Spot = tuple[float, float]

@dataclass(frozen=True, slots=True)
class BootInfo:
    """The shape of the boot, for its painter: numbers of the sections, way along the boot and girth at each of them,
    the line where the heel begins."""

    ka: Sequence[float]
    way: Sequence[float]
    girth: Sequence[float]
    heel: Sequence[Spot]

def tex_boot(info: BootInfo, p: str) -> None:
    ka = np.array(info.ka)
    ls = np.array(info.way)
    ci = np.array(info.girth)
    ws, hs = 2048, 3072
    s = stitch.Sheet(ws, hs, 0.0, UM / ws, (1 - (np.arange(hs) + 0.5) / hs) * ls[-1], seed=17)
    r = s.rng
    s.wrap = True

    def v_at(k: float) -> float:
        return float(np.interp(k, ka, ls))

    def u_at(a: float) -> float:
        return (a + 90) / 360 * UM

    def sc(k: float) -> float:
        return float(np.interp(k, ka, ci)) / UM

    def pt(ps: Sequence[Spot]) -> F64:
        return np.array([(u_at(a), v_at(k)) for a, k in ps])

    def mir(ps: Sequence[Spot], g: int) -> list[Spot]:
        return [(90 + g * (a - 90), k) for a, k in ps]

    a_all = ((np.arange(ws) + 0.5) / ws * 360 - 90)[None, :]
    kk = np.interp(s.ys, ls, ka)[:, None]
    side = np.abs(((a_all - 90 + 180) % 360) - 180)  # side: degrees away from the instep, 0 front .. 180 sole / back
    # form: light on the instep and the toe, shade towards the sole and behind the heel
    s.tone[:] = (
        0.30 * ss(105, 172, side) * ss(-1, 3, kk)
        + 0.16 * ss(60, 130, side) * ss(6.5, 3.0, kk)
        + 0.10 * np.exp(-(((kk - 8.8) / 1.6) ** 2)) * ss(40, 100, side)
    ).astype(stitch.F)
    s.light[:] = (
        0.55 * np.exp(-(((side - 26) / 26) ** 2) - ((kk - 2.3) / 0.95) ** 2)
        + 0.22 * np.exp(-(((side - 62) / 22) ** 2) - ((kk - 13.8) / 2.6) ** 2)
    ).astype(stitch.F)

    def off(ps: Sequence[Spot], d: float) -> F64:
        qs = stitch.smooth(pt(ps), 10)
        ts: F64 = np.gradient(qs, axis=0)
        ts /= np.linalg.norm(ts, axis=1, keepdims=True) + 1e-12
        return qs + np.stack([-ts[:, 1], ts[:, 0]], 1) * d  # d > 0: to the left of the path

    def edge(ps: Sequence[Spot], sd: int, amp: float, w: float, rows: Sequence[float], dr: int) -> None:
        s.fold(
            p=pt(ps),
            w=w,
            side=sd,
            amp=amp,
            grow=1.0,
            die=0.02,
            crease=0.95,
            lift=0.95,
            roll=0.00075,
            lost=2.0,
            n=10,
            core=0.7,
        )
        for d in rows:
            s.sew(off(ps, dr * d), "#C9A78F", 0.0016, 0.0008, 0.00056, n=0, pull=0.10, cross=0.05)

    # breaks in the leather
    for g in (1, -1):

        def j() -> float:
            return r.normal(0, 1)

        for ps, w, am, sd in (
            ([(43, 9.15), (22, 8.95), (-8, 9.5), (-36, 10.6)], 0.0062, 0.95, 1),
            ([(45, 10.55), (20, 10.2), (-10, 10.8), (-44, 11.8)], 0.0068, 0.90, -1),
            ([(-90, 12.2), (-62, 11.95), (-32, 12.3), (2, 12.95)], 0.0060, 0.85, 1),
            ([(47, 12.35), (24, 12.1), (-6, 12.55)], 0.0046, 0.62, 1),
            ([(-90, 13.6), (-58, 13.25), (-30, 13.65)], 0.0048, 0.60, -1),
            ([(28, 8.1), (4, 7.95), (-24, 8.45)], 0.0040, 0.55, -1),
            ([(49, 14.2), (26, 13.95), (0, 14.3)], 0.0038, 0.42, 1),
            ([(-88, 10.6), (-66, 10.4), (-46, 10.7)], 0.0036, 0.50, 1),
            ([(-20, 11.3), (6, 11.0), (30, 11.15)], 0.0034, 0.45, 1),
        ):
            s.fold(
                p=pt(mir([(a + 2.5 * j(), k + 0.06 * j()) for a, k in ps], g)),
                w=w,
                side=sd * g,
                amp=am,
                grow=0.55,
                die=0.75,
                crease=0.85,
                lift=1.0,
                roll=0.0016,
                lost=0.45,
                start=0.05,
            )
        for k in range(16):
            a, q = r.uniform(-70, 40), r.uniform(8.6, 13.4)
            items = r.uniform(8, 22)
            s.fold(
                p=pt(mir([(a, q), (a - items * 0.5, q + 0.04 * j()), (a - items, q + 0.10 * j())], g)),
                w=0.0016,
                side=1 if r.random() < 0.5 else -1,
                amp=r.uniform(0.16, 0.36),
                grow=0.6,
                die=0.8,
                crease=0.5,
                roll=0.0005,
                start=0.1,
            )
    for k, (q, w, am) in enumerate(((4.62, 0.0040, 0.50), (5.12, 0.0046, 0.56), (5.62, 0.0034, 0.36))):
        s.fold(
            p=pt([(48 + 3 * k, q + 0.32), (70, q + 0.06), (90, q), (110, q + 0.06), (132 - 3 * k, q + 0.32)]),
            w=w,
            side=-1,
            amp=am,
            grow=1.0,
            die=0.01,
            crease=0.60,
            lift=0.9,
            roll=0.0010,
            lost=2.0,
            start=0.40,
        )
    # tongue between the lace panels
    kt = np.linspace(6.0, 17, 40)
    h = np.interp(kt, [6, 6.35, 7, 9, 14, 17], [2, 12, 15.5, 17.5, 20, 20])
    tg = np.interp(kk, kt, h, left=0, right=20)
    on = side < tg
    s.tone[:] = np.where(on, np.clip(s.tone + 0.30 + 0.42 * np.exp(-(((tg - side) / 3.2) ** 2)), 0, 1.35), s.tone)
    s.hc -= np.where(on, 0.0010, 0).astype(stitch.F)
    for q in np.linspace(6.8, 15.2, 9):
        s.fold(
            p=pt([(77, q + 0.10), (90, q - 0.05), (103, q + 0.10)]),
            w=0.0030,
            side=-1,
            amp=0.30,
            grow=1.0,
            die=0.01,
            crease=0.25,
            lost=2.0,
            start=0.3,
        )
    for g in (1, -1):
        es = [(90 - x, k) for x, k in zip(h, kt)]
        edge(mir([*es[::3], es[-1]], g), g, 0.95, 0.0032, (0.0021,), g)  # edge of the lace panel over the tongue
        # front of the lace panel on the vamp
        edge(mir([(88, 6.0), (70, 5.55), (48, 5.75), (30, 6.6)], g), -g, 0.8, 0.0034, (), 1)
        # its outer seam
        edge(mir([(30, 6.6), (36, 8.0), (43, 10.0), (47, 12.5), (49, 17)], g), -g, 0.80, 0.0032, (0.0021, 0.0043), -g)
        # vamp seam
        edge(mir([(30, 6.6), (8, 6.9), (-20, 7.2), (-44, 7.0), (-70, 6.4)], g), g, 0.75, 0.0032, (0.0021, 0.0043), -g)
        # heel counter
        edge(
            ps=mir([(-60, 9.6), (-42, 10.8), (-44, 12.4), (-62, 13.6), (-90, 14.0)], g),
            sd=g,
            amp=0.75,
            w=0.0032,
            rows=(0.0021, 0.0043),
            dr=-g,
        )
        # holes under the eyelets, darkened round about by the hand that laces them
        for k in np.linspace(6.35, 15.6, 11):
            a = 90 - np.interp(k, [6, 9, 14, 16], [19.0, 22.0, 25.0, 25.0])
            x, y = pt(mir([(a - 1.5, k)], g))[0]
            if found := s.patch([(x, y)], 0.0075):
                idx, xs, ys, _px = found
                d = np.hypot((xs - x) * sc(k), ys - y)
                s.tone[idx] = np.clip(
                    np.maximum(s.tone[idx] + 0.34 * np.exp(-((d / 0.0040) ** 2)), 1.30 * ss(0.00185, 0.00150, d)),
                    0,
                    1.35,
                )
        e = pt([((a if g > 0 else 180 - a), k) for a, k in info.heel])
        s.fold(e, 0.0050, -1 if g > 0 else 1, 0.75, grow=1.0, die=0.02, crease=0.95, lift=0.0, lost=2.0, n=4)

    def cap(dk: float) -> list[Spot]:
        return [
            (
                a,
                3.55
                - 1.0 * (abs(math.sin(math.radians(a - 90))) if abs(a - 90) < 90 else 1.0) ** 2.2
                + dk
                - 0.12 * max(0, abs(a - 90) - 90) / 60,
            )
            for a in np.linspace(-62, 242, 33)
        ]

    edge(cap(0), 1, 0.90, 0.0036, (-0.0021, -0.0043), 1)
    s.tone += (0.12 * np.exp(-(((side - 105) / 26) ** 2)) * ss(3.6, 1.2, kk)).astype(stitch.F)  # toe cap
    for a in (-90, 270):
        s.fold(pt([(a, 9), (a, 13.9)]), 0.0026, 1, 0.7, grow=1.0, die=0.02, crease=0.95, lift=0.8, lost=2.0)
    s.fold(
        p=pt([(-90, 16.32), (90, 16.32), (270, 16.32)]),
        w=0.0030,
        side=1,
        amp=0.7,
        grow=1.0,
        die=0.02,
        crease=0.9,
        lift=0.9,
        lost=2.0,
    )
    for q in (16.50, 16.78):
        s.sew(pt([(-91, q), (271, q)]), "#C9A78F", 0.0016, 0.0008, 0.00056)
    # grain of the skin: fine cells, flatter on the polished toe
    z = (
        gaussian_filter(r.normal(size=(hs, ws)).astype(stitch.F), 2.0, mode="wrap")
        - gaussian_filter(r.normal(size=(hs, ws)).astype(stitch.F), 4.5, mode="wrap") * 2.0
    )
    z = np.clip(z / z.std(), -2.2, 2.2) * ss(1.6, 4.2, kk).astype(stitch.F)
    s.hc += (0.0000095 * z).astype(stitch.F)
    s.tone += (0.010 * np.maximum(-z, 0)).astype(stitch.F)
    c = s.paint(LEATHER, "#FFFBF5", "#6B4A3E", ao=0.5, cast=0.35)
    c[-max(4, int(0.012 * hs)) :] = c[-max(5, int(0.013 * hs)) - 1]
    stitch.save_rgb(p, c)
    stitch.save_h(p[:-4] + "_h.png", s.height())

def tex_heel(p: str) -> None:
    """leather over the block heel: u round it (0 = middle of the front, .5 = middle of the back), v up. One seam with
    two rows of stitches at the back, worn bright on the corners, dark under the counter"""
    w, h = 1024, 1024
    s = stitch.Sheet(w, h, 0.0, 0.150 / w, (1 - (np.arange(h) + 0.5) / h) * 0.085, seed=19)
    s.wrap = True
    u = ((np.arange(w) + 0.5) / w)[None, :]
    v = (1 - (np.arange(h) + 0.5) / h)[:, None]

    def x(q: float) -> float:
        return q * 0.150

    def y(q: float) -> float:
        return q * 0.085

    s.tone[:] = (
        0.55 * ss(0.80, 1.0, v)
        + 0.22 * np.exp(-(((np.abs(u - 0.5) - 0.36) / 0.05) ** 2))
        + 0.24 * ss(0.16, 0.07, v)
        + 0.10
    ).astype(stitch.F)
    s.light[:] = (
        0.55
        * np.exp(-(((np.abs(u - 0.5) - 0.17) / 0.035) ** 2))
        * ss(0.08, 0.3, v)
        * (1 - ss(0.62, 0.92, v))
        * (0.8 + 0.2 * wave(v[:, 0] * 0.085, 0.04)[:, None])
        + 0.40 * np.exp(-(((np.abs(u - 0.5) - 0.415) / 0.014) ** 2))
    ).astype(stitch.F)
    s.fold([(x(0.5), y(1.0)), (x(0.5), 0)], 0.0026, 1, 0.8, grow=1.0, die=0.02, crease=0.95, lift=0.9, lost=2.0)
    for o in (-0.0021, 0.0024):
        s.sew([(x(0.5) + o, y(1.0)), (x(0.5) + o, 0)], "#C9A78F", 0.0016, 0.0008, 0.00056)
    for q in (0.93, 0.88):
        s.fold(
            p=[(x(-0.02), y(q)), (x(0.5), y(q - 0.05)), (x(1.02), y(q))],
            w=0.0030,
            side=-1,
            amp=0.30,
            grow=1.0,
            die=0.01,
            crease=0.30,
            lost=2.0,
        )
    s.fold(
        p=[(x(-0.02), y(0.085)), (x(1.02), y(0.085))],
        w=0.0022,
        side=-1,
        amp=0.7,
        grow=1.0,
        die=0.01,
        crease=0.8,
        lift=0.8,
        lost=2.0,
    )
    c = s.paint(LEATHER, "#FFFBF5", "#6B4A3E", ao=0.5, cast=0.35)
    stitch.save_rgb(p, c)
    stitch.save_h(p[:-4] + "_h.png", s.height())

def tex_sole(p: str) -> None:
    """edge of the sole, v = 0 ground .. 1 upper: two layers of oak-tanned leather burnished with hot wax, a groove,
    the welt with its stitches. u repeats every .30 m"""
    ws, h = 3072, 256
    s = stitch.Sheet(ws, h, 0.0, 0.30 / ws, (1 - (np.arange(h) + 0.5) / h) * 0.0125, seed=23, wrap=True)
    v = (1 - (np.arange(h) + 0.5) / h)[:, None]
    u = ((np.arange(ws) + 0.5) * s.dx)[None, :]

    def line_at(q: float, w: float) -> F64:
        return np.exp(-(((v - q) / w) ** 2))

    s.tone[:] = (
        0.30 * ss(0.30, 0.0, v)
        + 0.95 * line_at(0.735, 0.022)
        + 0.55 * line_at(0.36, 0.012)
        + 0.40 * line_at(0.52, 0.008)
        + 0.30 * line_at(0.20, 0.008)
        + 0.10 * wave(u[0], 0.045, 1)[None, :]
        + 0.10 * wave(u[0], 0.013, 2)[None, :] * ss(0.7, 0.2, v)
    ).astype(stitch.F)
    s.tone[:] = np.clip(s.tone, 0, 1.35)
    s.light[:] = np.clip(
        0.62 * line_at(0.60, 0.05) * (0.65 + 0.35 * wave(u[0], 0.07, 3)[None, :])
        + 0.85 * line_at(0.905, 0.030)
        + 0.35 * line_at(0.44, 0.03),
        0,
        1,
    ).astype(stitch.F)
    s.hc += (-0.0007 * line_at(0.735, 0.030) - 0.00025 * line_at(0.36, 0.012) - 0.0002 * line_at(0.52, 0.010)).astype(
        stitch.F
    )
    y = 0.945 * 0.0125
    s.sew([(-0.004, y), (0.304, y)], "#EBD3AE", 0.0030, 0.0012, 0.00042, n=0)
    c = s.paint(
        ramp=[(0, "#9C6047"), (0.35, "#85493A"), (0.75, "#5F3227"), (1.35, "#33180F")],
        light="#E0A47C",
        ink="#2A130C",
        ao=0.6,
        cast=0.4,
    )
    w = ss(0.76, 0.80, v)[..., None]
    c = c * (1 - w) + np.clip(c * np.array([1.32, 1.42, 1.40]), 0, 1) * w
    stitch.save_rgb(p, c)
    stitch.save_h(p[:-4] + "_h.png", s.height())

def tex_lace(p: str) -> None:
    stitch.braided(p, "#5C2A17", "#B0633C")
