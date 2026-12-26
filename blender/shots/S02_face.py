from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import functools
import math
from pathlib import Path
import random
import sys
from typing import Final, final

from char.lib import face, facedraw
from char.lib.facedraw import (
    SCR,
    Lids,
    Place,
    State,
    ell,
    ink,
    iris_picture,
    iris_size,
    lin,
    load_rgba,
    mix,
    rad,
    sample,
    shape,
    taper,
    xy,
)
from common.drawing import skia
from common.kinds import F32, F64, U8, Floats
from common.paths import ROOT

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

OUT: Final[str] = ROOT + "/shots/S02/face"
FIRST: Final[int] = 112
LAST: Final[int] = 160

def ss(a: float, b: float, x: float | Floats) -> F32:
    t = np.clip((np.asarray(x, np.float32) - a) / (b - a), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32, copy=False)

def _light(col: tuple[float, float, float], a: float, blur: float = 0) -> skia.Paint:
    p = skia.Paint(AntiAlias=True, Color4f=skia.Color4f(*col, a))
    if blur:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    return p

def cursor_reflection(t: float = 0.0, n: int = 1400) -> U8:
    """the tower of light and its broken reflection on the sea, as the cornea sees it. The sea is alive: at the time t
    (frames) every glint has drifted, stretched and dimmed a little, each at its own pace"""
    if (sf := skia.Surface.MakeRasterN32Premul(n, n)) is None:
        raise MemoryError("skia gives no picture to paint on")
    c = sf.getCanvas()
    c.clear(skia.Color4f(0, 0, 0, 0))

    w = n * 0.034
    cx = n * 0.5
    top, hor = n * 0.10, n * 0.60
    rng = random.Random(5)
    for b, a, k, col in (
        (n * 0.13, 0.22, 3.6, (1, 0.46, 0.08)),
        (n * 0.055, 0.30, 2.3, (1, 0.58, 0.16)),
        (n * 0.020, 0.50, 1.6, (1, 0.74, 0.38)),
        (n * 0.006, 0.8, 1.16, (1, 0.90, 0.70)),
    ):
        c.drawRect(skia.Rect.MakeLTRB(cx - w * k, top, cx + w * k, hor), _light(col, a, b))
    c.drawRect(
        skia.Rect.MakeLTRB(n * 0.02, hor - n * 0.0014, n * 0.98, hor + n * 0.0014),
        _light((1, 0.82, 0.58), 0.34, n * 0.004),
    )
    c.drawRect(skia.Rect.MakeLTRB(cx - w, top, cx + w, hor), _light((1, 0.985, 0.95), 1))
    # the path on the water: close and level under the tower, wider and looser towards us, every glint a flat lens of
    # its own length
    y = hor + n * 0.006
    while y < n * 0.90:
        u = (y - hor) / (n * 0.30)
        h = n * (0.0026 + 0.0088 * u)
        a = (1 - u) ** 1.15
        for k in range(1 if u < 0.12 else 2 if u < 0.5 else 3):
            q = [rng.random() for _ in range(6)]

            def sw(i: int, lo: float, hi: float, q: Sequence[float] = q) -> float:
                return math.sin(2 * math.pi * (t / (lo + (hi - lo) * q[i]) + q[i + 1]))

            ww = (
                w
                * (0.95 + 1.25 * u)
                * (0.22 + 0.78 * rng.random() ** 0.8)
                * (1.0 if k == 0 else 0.55)
                * (1 + 0.30 * sw(0, 15, 27))
            )
            dx = w * (
                (rng.random() - 0.5) * (2.2 * u + 0.25) * (1.0 if k == 0 else 2.1) + (0.10 + 0.55 * u) * sw(2, 18, 34)
            )
            yy = y + h * (rng.random() - 0.5) * 1.2
            al = 0.80 + 0.20 * sw(4, 12, 22)
            c.drawOval(
                skia.Rect.MakeLTRB(cx + dx - ww, yy, cx + dx + ww, yy + h * (0.55 + 0.6 * rng.random())),
                _light(
                    col=(1, 0.95, 0.84) if k == 0 else (1, 0.86, 0.60),
                    a=a * al * (0.95 if k == 0 else 0.60),
                    blur=n * (0.0010 + 0.0016 * u),
                ),
            )
        y += h * (1.25 + 0.75 * rng.random())
    c.drawOval(
        skia.Rect.MakeLTRB(cx - w * 2.4, hor - n * 0.01, cx + w * 2.4, hor + n * 0.20),
        _light((1, 0.56, 0.16), 0.24, n * 0.028),
    )
    buf = np.empty((n, n, 4), np.uint8)
    _ = sf.makeImageSnapshot().readPixels(
        skia.ImageInfo.Make(n, n, skia.kRGBA_8888_ColorType, skia.kUnpremul_AlphaType), buf, n * 4, 0, 0
    )
    return buf

# ------------------------------------------------------------------ the iris: a picture of light levels,
# coloured by one wash from burnt umber to pale gold
WASH: Final[list[tuple[float, str]]] = [
    (0, "#160502"),
    (0.10, "#2F0E04"),
    (0.22, "#5C2106"),
    (0.34, "#8E3B08"),
    (0.46, "#BE5A0C"),
    (0.57, "#E07C14"),
    (0.67, "#F39A22"),
    (0.77, "#FDB63A"),
    (0.86, "#FFCF62"),
    (0.94, "#FFE596"),
    (1, "#FFF6D4"),
]
_N: Final[int] = 1500

@final
@dataclass(slots=True, frozen=True)
class Fibres:
    """everything in the iris that does not depend on the width of the pupil. x, y, distance and angle of every point;
    fine, mid, broad: threads, strands and ribs; crypt, lip: slender openings between them, dark inside, and their lit
    lower lips; frill: how the ring round the pupil wavers"""

    x: F32
    y: F32
    r: F32
    a: F32
    fine: F32
    mid: F32
    broad: F32
    crypt: F32
    lip: F32
    frill: F32

def _polar(rng: np.random.Generator, na: int, nr: int, sa: float, sr: float) -> F32:
    """noise that runs like fibres: fine round the circle, long along the radius. zero mean, unit variance"""
    n = gaussian_filter(rng.standard_normal((nr, na)), (sr, sa), mode=("nearest", "wrap"))
    return ((n - n.mean()) / n.std()).astype("f4")

@functools.cache
def _fibres(side: int) -> Fibres:
    rng = np.random.default_rng(56 if side > 0 else 24)
    yy, xx = np.mgrid[1 : -1 : _N * 1j, -1 : 1 : _N * 1j].astype("f4")
    r: F32 = np.hypot(xx, yy)
    a: F32 = np.arctan2(yy, xx)
    wob = gaussian_filter(rng.standard_normal((_N // 4, _N // 4)), 18)
    wob = wob / wob.std()
    wob = map_coordinates(wob, [(1 - yy) * (_N // 8 - 0.5), (xx + 1) * (_N // 8 - 0.5)], order=1, mode="nearest")
    aw = a + wob * 0.020 * r

    def pol(n: F32) -> F32:
        h, w = n.shape
        return map_coordinates(
            n, [np.clip(r, 0, 1) * (h - 1), (aw / (2 * np.pi) % 1) * w], order=1, mode="grid-wrap"
        ).astype("f4")

    fine = pol(_polar(rng, 3600, 90, 2.2, 11))
    mid = pol(_polar(rng, 1500, 70, 3.4, 12))
    broad = pol(_polar(rng, 720, 50, 6.0, 13))
    c = np.zeros_like(r)
    e = np.zeros_like(r)
    for j in range(34):
        aj = 2 * np.pi * (j + 0.75 * rng.random()) / 34
        rj = 0.50 + 0.18 * rng.random()
        da = 0.014 + 0.030 * rng.random() ** 1.5
        dr = 0.075 + 0.095 * rng.random()
        u = ((a - aj + np.pi) % (2 * np.pi) - np.pi) / da
        v = (r - rj) / dr
        q = u * u * (1 + 0.55 * np.clip(v, -1.2, 1.2)) + v * v
        k = ss(1.15, 0.55, q) * (0.55 + 0.45 * rng.random())
        c = np.maximum(c, k)
        e = np.maximum(e, np.exp(-(((q - 1.05) / 0.30) ** 2)) * ss(-0.1, 0.8, v) * (0.5 + 0.5 * rng.random()))
    jag = _polar(rng, 720, 1, 5.0, 0.01)[0]
    frill = np.interp((aw / (2 * np.pi) % 1) * 720, np.arange(721), np.append(jag, jag[0])).astype("f4")
    return Fibres(x=xx, y=yy, r=r, a=a, fine=fine, mid=mid, broad=broad, crypt=c, lip=e, frill=frill)

def amber(cv: skia.Canvas, side: int, g: float, pupil: float, detail: float, tall: float = 1.0) -> None:
    b = _fibres(side)
    xx, yy, r, a = b.x, b.y, b.r, b.a
    px, py, pw, ph = 0.0, -0.03, 0.226 * pupil, 0.340 * pupil * tall
    low = ss(0.55, -0.80, yy)
    hs = sample(
        line=[(-1.2, -0.44), (-0.80, -0.14), (-0.42, 0.05), (0, 0.115), (0.42, 0.05), (0.80, -0.14), (1.2, -0.44)],
        n=400,
    )
    hill = np.interp(xx.ravel(), hs[:, 0], hs[:, 1]).reshape(r.shape).astype("f4")
    below = ss(0.012, -0.012, yy - hill)  # the hill of the drawing: deep dome above, honey below
    ls = 0.275 + 0.125 * ss(0.9, 0.15, yy) + below * (0.190 + 0.090 * ss(0.1, -0.75, yy))
    # a breath of light on the dome right above the hill
    ls = ls + 0.085 * ss(0.16, 0, np.abs(yy - hill - 0.10)) * (1 - below) * ss(0.85, 0.35, np.abs(xx))
    pool = np.exp(-((xx / 0.58) ** 2 + ((yy + 0.56) / 0.27) ** 2))
    ls = ls + 0.17 * pool * below
    # five panes of light on the floor of the iris: what the lens gathers there
    ang = np.degrees(a)
    for a0, wd, r0, r1, k in (
        (-90, 19, 0.42, 0.86, 0.140),
        (-120, 12, 0.46, 0.84, 0.100),
        (-60, 12, 0.46, 0.84, 0.100),
        (-145, 10, 0.54, 0.82, 0.070),
        (-35, 10, 0.54, 0.82, 0.070),
    ):
        ls = ls + k * below * ss(wd, wd * 0.80, np.abs(ang - a0) * (1 + 0.16 * (r - 0.7))) * ss(
            a=r0 - 0.03, b=r0 + 0.10, x=r
        ) * ss(r1 + 0.014, r1 - 0.014, r)
    # fibres: broad ribs, long strands, hair-fine threads. More of them where there is light
    k = 0.50 + 0.75 * low
    ls = ls + b.broad * 0.018 * k + b.mid * 0.024 * k * ss(0.22, 0.40, r) + b.fine * 0.020 * k * ss(0.25, 0.45, r)
    rays = np.cos(a * 24 + 0.9 * np.sin(a * 5 + 1.0)) * 0.5 + 0.5
    rays = rays**2.4 * ss(0.24, 0.34, r) * ss(0.95, 0.42, r) * (0.62 + 0.38 * np.cos(a * 7 + 2.0))
    ls = ls + rays * (0.05 + 0.26 * g) * (0.80 + 0.20 * low)  # spokes, as many as the hours of a day
    ls = ls - b.crypt * (0.060 + 0.02 * low) + b.lip * 0.045 * low
    # the frill round the pupil: a wavering ring where the short fibres end, a deeper zone inside it
    e = np.hypot(xx / (pw + 0.135), (yy - py) / (ph + 0.115))
    rc = e - (1 + 0.045 * b.frill)
    ls = (
        ls
        + 0.055 * np.exp(-((rc / 0.085) ** 2)) * (0.45 + 0.55 * low) * (1 + 0.55 * np.clip(b.fine, -1.4, 1.4))
        - 0.060 * ss(0.04, -0.06, rc) * ss(1, 1.25, np.hypot(xx / pw, (yy - py) / ph))
    )
    ls = ls + g * 0.16 * np.exp(-(((r - 0.25) / 0.26) ** 2))
    # the rim: soft and wide inside, dark and narrow outside, frayed by the fibres; at the bottom the light runs along
    # inside it
    ro = np.hypot(xx, yy + 0.02) + b.mid * 0.010
    rim = ss(0.72, 0.97, ro + 0.09 * ss(-0.2, 0.6, yy))
    ls = ls * (1 - 0.60 * rim) - 0.10 * ss(0.90, 0.985, ro)
    arc = np.exp(-(((np.hypot(xx / 0.905, (yy - 0.0) / 0.905) - 1) / 0.0085) ** 2)) * ss(-0.32, -0.62, yy)
    ls = ls + 0.30 * arc * ss(0.93, 0.70, np.abs(xx))
    # pupil: a tall almond, never quite black: warm light comes up through it from below
    d = np.hypot(xx / pw, (yy - py) / ph)
    in_ = ss(1.03, 0.97, d)
    pl = (
        0.045
        + 0.200 * ss(0.45, -1.0, (yy - py) / ph)
        + 0.085 * np.exp(-((xx / pw / 0.62) ** 2 + (((yy - py) / ph + 0.45) / 0.42) ** 2))
    )
    ls = ls * (1 - ss(1.22, 1.0, d) * 0.34)
    ls = ls * (1 - in_) + pl * in_
    ls = np.clip(ls, 0, 1)
    ps = np.array([[int(h[i : i + 2], 16) for i in (1, 3, 5)] for _, h in WASH], "f4")
    t = [q for q, _ in WASH]
    cs = np.stack([np.interp(ls, t, ps[:, i]) for i in range(3)] + [np.full_like(ls, 255)], -1)
    cs[..., :3] *= 1 - 0.06 * ss(0.3, 0.9, yy)[..., None] * np.array([0.0, 0.4, 0.0], "f4")
    im = skia.Image.fromarray(
        np.ascontiguousarray(np.clip(cs + 0.5, 0, 255).astype("u1")), colorType=skia.kRGBA_8888_ColorType
    )
    _ = cv.save()
    cv.clipPath(ell(0, 0, 1, 1), skia.ClipOp.kIntersect, True)
    cv.scale(1, -1)
    cv.drawImageRect(
        im,
        skia.Rect.MakeLTRB(-1, -1, 1, 1),
        skia.SamplingOptions(skia.CubicResampler.Mitchell()),
        skia.Paint(AntiAlias=True),
    )
    cv.restore()
    cv.drawPath(ell(px, py, pw, ph), ink("#120301", 0.80, stroke=0.016, blur=0.004))
    cv.drawPath(
        taper(
            line=[
                (px - pw * 0.86, py - ph * 0.52),
                (px - pw * 0.42, py - ph * 0.915),
                (px, py - ph * 1.02),
                (px + pw * 0.42, py - ph * 0.915),
                (px + pw * 0.86, py - ph * 0.52),
            ],
            w=[(0, 0), (0.5, 0.013), (1, 0)],
            n=24,
        ),
        ink("#FFC873", 0.70, blur=0.003),
    )
    # motes of light in the clear body, no two alike
    for x, y, q, al in (
        (0.43, -0.40, 0.036, 0.55),
        (0.36, -0.52, 0.018, 0.80),
        (-0.27, -0.79, 0.020, 0.85),
        (-0.60, -0.44, 0.016, 0.70),
        (0.60, -0.27, 0.014, 0.70),
        (0.56, -0.52, 0.052, 0.20),
        (-0.46, -0.58, 0.044, 0.18),
        (-0.38, -0.36, 0.011, 0.75),
        (0.20, -0.72, 0.012, 0.80),
        (-0.70, -0.22, 0.010, 0.55),
    ):
        cv.drawPath(ell(x * side, y, q, q), ink("#FFF1C6", al * detail, blur=0.004 + q * 0.10))

# ------------------------------------------------------------------ what lies on the iris
def look(cv: skia.Canvas, cx: float, cy: float, s: State, side: int, margin: F64, detail: float) -> None:
    a, b = iris_size(s)
    disc = ell(cx, cy, a, b)
    g = max(0.0, min(1.0, s.eye_glow))
    cub = skia.SamplingOptions(skia.CubicResampler.Mitchell())
    _ = cv.save()
    cv.clipPath(disc, skia.ClipOp.kIntersect, True)
    _ = cv.save()
    cv.translate(cx, cy)
    cv.scale(a, b)
    cv.drawPicture(iris_picture(side, g, s.pupil, detail, 1 + 0.20 * s.wide))
    cv.restore()
    o = max(0.22, min(1.0, (margin[5][1] - (-10.5)) / 13.5))
    # the lid and the lashes shade the ball: one crisp step, one soft, both warm like the glass they fall on
    sh = 1 - 0.55 * g
    cv.drawPath(taper(margin, [(0, 1.7 * o), (0.5, 2.4 * o), (1, 2.2 * o)], 30, bias=-0.5), ink("#1D0602", 0.50 * sh))
    cv.drawPath(
        taper(margin, [(0, 3.2 * o), (0.5, 4.8 * o), (1, 4.2 * o)], 30, bias=-0.5), ink("#3A1003", 0.34 * sh, blur=0.9)
    )
    cv.drawPath(ell(cx, cy, a - 0.42, b - 0.42), ink("#260A03", 0.42, stroke=0.95, blur=0.34))
    cv.drawPath(ell(cx, cy, a - 0.15, b - 0.15), ink("#170502", 0.94, stroke=0.42, blur=0.03))
    im = s.iris_reflection
    al = max(0.0, min(1.0, s.reflection))
    if im is not None and al > 0:
        im = load_rgba(im)
        q = a * 0.84 * s.reflection_size
        rc = skia.Rect.MakeLTRB(-q, -q, q, q)
        _ = cv.save()
        cv.translate(cx, cy + s.reflection_y * b)
        cv.scale(side, -1)
        for md, k in ((skia.BlendMode.kSrcOver, 0.92), (SCR, 0.30)):
            p = skia.Paint(AntiAlias=True, Alphaf=k * al)
            p.setBlendMode(md)
            cv.drawImageRect(im, rc, cub, p)
        cv.restore()

    # the lens is wet and round: a long pale sickle follows its lower left edge, a short one the upper right
    def at(r: float, d: float) -> Place:
        return (cx + a * r * math.cos(math.radians(d)) * side, cy + b * r * math.sin(math.radians(d)))

    cv.drawPath(
        taper([at(0.865, a_) for a_ in (-172, -160, -146, -132, -119)], [(0, 0), (0.45, 0.22), (1, 0)], 26),
        ink("#FFE9BE", 0.56 * al, blur=0.05),
    )
    cv.drawPath(
        taper([at(0.80, a_) for a_ in (-160, -150, -139)], [(0, 0), (0.5, 0.10), (1, 0)], 16),
        ink("#FFE9BE", 0.34 * al, blur=0.04),
    )
    cv.drawPath(
        taper([at(0.875, a_) for a_ in (28, 16, 4, -8)], [(0, 0), (0.5, 0.24), (1, 0)], 20),
        ink("#FFD9A0", 0.34 * al, blur=0.06),
    )
    cv.restore()

# ------------------------------------------------------------------ lids and lashes: the outlines of
# facedraw.draw_lids, hair by hair
def lids(cv: skia.Canvas, e: Lids, detail: float) -> skia.Path:
    c, ms, t, ws, cr = e.closure, e.margin, e.top, e.wedge, e.crease
    op = 1 - max(0.0, min(1.0, (c - 0.72) / 0.28))
    tip = t[-1]
    ki = skia.ClipOp.kIntersect
    lc = (cr[3] + t[5]) / 2
    lh = abs(cr[3][1] - t[5][1]) * 0.5 + 2.0
    _ = cv.save()
    cv.clipPath(
        shape(cr, [cr[-1], (t[-4] + cr[-1]) / 2, t[-4]], t[::-1][3:], [t[0], (t[0] + cr[0]) / 2, cr[0]]), ki, True
    )
    cv.drawPaint(
        ink(
            color="#000000",
            a=0.50,
            shader=rad(
                c=(lc[0] - 1.0, lc[1] - 0.4),
                r=21,
                stops=[(0, "#EFB79E", 0.95), (0.45, "#F1C4AE", 0.62), (0.8, "#F4D5C6", 0.18), (1, "#F6DCD0", 0)],
                sx=1.0,
                sy=max(0.22, lh / 21),
            ),
        )
    )
    cv.restore()
    cv.drawPath(
        taper([ws[1] + xy(0.6, -0.9), ws[2] + xy(2.2, -1.4), ws[3] + xy(4.6, -2.0)], [(0, 0), (0.5, 2.6), (1, 0)], 20),
        ink("#EFB79E", 0.30, blur=1.2),
    )
    cq = sample(cr, 40)
    cv.drawPath(
        taper(cr + xy(0, 0.34), [(0, 0), (0.12, 0.30), (0.40, 0.80), (0.70, 0.50), (1, 0)], 34),
        ink("#D79E88", 0.60, blur=0.08),
    )
    cv.drawPath(taper(cq[1:37], [(0, 0), (0.22, 0.38), (0.55, 0.44), (0.85, 0.24), (1, 0)], 36), ink("#7A3B2A", 0.90))
    cv.drawPath(
        taper(
            line=cq[2:25] + np.stack([np.zeros(23), np.interp(np.linspace(0, 1, 23), [0, 1], [1.5, 0.85])], 1),
            w=[(0, 0), (0.45, 0.26), (1, 0)],
            n=24,
        ),
        ink("#A8604A", 0.62),
    )
    k = 0.30 + 0.70 * op
    q = sample(e.lower, 60)
    low = taper(q[13:38], [(0, 0), (0.20, 0.26), (0.50, 0.34), (0.80, 0.24), (1, 0)], 26)
    e.low = low
    cv.drawPath(low, ink("#74403A", 0.80 * op))
    cv.drawPath(
        taper(q[4:46] - xy(0, 0.75), [(0, 0), (0.30, 0.34), (0.72, 0), (1, 0)], 30), ink("#DDA08A", 0.45 * k, blur=0.12)
    )
    if op > 0.02:  # the lower lid is wet: a thin line of light on its edge, broken where the iris stands on it
        _ = cv.save()
        cv.clipPath(e.gap, ki, True)
        for a_, b_, w, al in ((6, 16, 0.20, 0.80), (17, 24, 0.13, 0.55), (27, 41, 0.17, 0.60), (43, 50, 0.12, 0.40)):
            cv.drawPath(
                taper(q[a_:b_] + xy(0, 0.26), [(0, 0), (0.4, w), (1, 0)], 20), ink("#FFF8EC", al * op, blur=0.05)
            )
        cv.restore()
        r = np.random.default_rng(12)
        # the same five small lashes: rooted in the lid, bent like hairs, each with a thinner one beside it
        for j, dx, dy, w in (
            (4, 1.55, -0.95, 0.34),
            (9, 1.25, -1.40, 0.42),
            (15, 0.85, -1.65, 0.44),
            (21, 0.30, -1.55, 0.40),
            (28, -0.25, -1.25, 0.32),
        ):
            p = q[j] + xy(0.05, -0.02)
            b = np.array([dy, -dx]) * 0.13 * (1 if dx > 0 else -1)
            ps = [
                p + xy(0, 0.10),
                p + xy(dx * 0.24, dy * 0.30) - b * 0.6,
                p + xy(dx * 0.62, dy * 0.70) - b * 0.7,
                p + xy(dx, dy),
            ]
            cv.drawPath(
                taper(ps, [(0, w * 0.62), (0.22, w * 0.72), (0.62, w * 0.42), (1, 0)], 16), ink("#5A2A20", 0.95 * op)
            )
            o = q[j] + xy(-0.62 * (1 if dx > 0 else -1), -0.05)
            h = 0.50 + 0.14 * r.random()
            cv.drawPath(
                taper(
                    line=[
                        o + xy(0, 0.06),
                        o + xy(dx * 0.34 * h, dy * 0.38 * h) - b * 0.4,
                        o + xy(dx * 1.05 * h, dy * h),
                    ],
                    w=[(0, w * 0.30), (0.4, w * 0.30), (1, 0)],
                    n=12,
                ),
                ink("#7A4234", 0.80 * op),
            )
    bd, fl = facedraw.band(ms, t, ws, c)
    allp = skia.Path(bd)
    for f in fl:
        allp = skia.Op(allp, f, skia.PathOp.kUnion_PathOp) or allp
    x0, x1 = ms[0][0] - 1, tip[0]
    cv.drawPath(
        allp,
        ink(
            color="#000000",
            shader=lin(
                p0=(x0, 0),
                p1=(x1, 0),
                stops=[
                    (0, "#A5532F"),
                    (0.06, "#7E3A22"),
                    (0.16, "#481F15"),
                    (0.30, "#22110E"),
                    (0.46, "#170C0B"),
                    (0.70, "#190D0D"),
                    (0.84, "#2A1410"),
                    (0.94, "#4C241A"),
                    (1, "#5E2E20"),
                ],
            ),
        ),
    )
    _ = cv.save()
    cv.clipPath(allp, ki, True)
    mc = ms[-1]
    cv.drawPath(
        shape(
            [mc + xy(-0.2, 0.6), ws[0] + xy(0.40, 0), ws[1]],
            [ws[1], ws[2], ws[3], ws[4]],
            [
                ws[4],
                ws[4] * 0.55 + mc * 0.45 + xy(0.1, 1.0),
                ws[4] * 0.25 + mc * 0.75 + xy(0.1, 0.8),
                mc + xy(-0.2, 0.6),
            ],
        ),
        ink(
            color="#000000",
            a=0.94 * op,
            blur=0.10,
            shader=lin(
                p0=tuple(mc + xy(3.6, 2.6)),
                p1=tuple(ws[1]),
                stops=[(0, "#1E100F"), (0.30, "#45231B"), (0.62, "#74402F"), (1, "#A46A4F")],
            ),
        ),
    )
    if detail > 0:
        r = np.random.default_rng(3)
        m = sample(ms, 200)
        tp = sample(t, 200)

        def at(u: float, v: float) -> F64:
            j = int(np.clip(u, 0, 1) * 199)
            return m[j] * (1 - v) + tp[j] * v

        def hair(u: float, v0: float, v1: float, run: float, w: float, col: str, al: float, blur: float = 0.0) -> None:
            """one hair from the height v0 of the band to v1, running with the flow, which parts in the first third of
            the lid"""
            fw = 1 if u > 0.36 else -1
            way = [
                at(u + fw * run * t_, v0 + (v1 - v0) * t_**0.85) + xy(0, 0.16 * math.sin(math.pi * t_))
                for t_ in (0, 0.33, 0.66, 1)
            ]
            cv.drawPath(taper(way, [(0, w * 0.3), (0.30, w), (1, 0)], 14), ink(col, al * detail, blur=blur))

        for i in range(120):  # the mass: long dark strands over dark strands, nearly along the band
            u = 0.02 + 0.96 * (i + 0.9 * r.random()) / 120
            v0 = -0.03 + 0.80 * r.random()
            hair(
                u=u,
                v0=v0,
                v1=min(1.02, v0 + 0.08 + 0.20 * r.random()),
                run=0.10 + 0.13 * r.random(),
                w=0.10 + 0.24 * r.random(),
                col=("#060202", "#0E0605", "#2A1511", "#3E2018")[int(r.integers(0, 4))],
                al=0.46 + 0.30 * r.random(),
            )
        sheen = [at(u, 0.50 + 0.10 * math.sin((u - 0.2) * 5.2)) for u in np.linspace(0.20, 0.80, 9)]
        cv.drawPath(taper(sheen, [(0, 0), (0.45, 1.25), (1, 0)], 40), ink("#7C4A37", 0.42, blur=0.42))
        # the light of the tower lies across the crown of the curve ..
        cv.drawPath(taper(sheen[2:7], [(0, 0), (0.5, 0.55), (1, 0)], 30), ink("#A8705A", 0.30, blur=0.26))
        for i in range(46):  # .. on long fine strands; a dozen of them are struck full
            u = float(np.clip(r.normal(0.45, 0.19), 0.05, 0.86))
            v0 = 0.30 + 0.34 * r.random()
            b = math.exp(-(((u - 0.47) / 0.21) ** 2))
            hot = i % 4 == 0
            hair(
                u=u,
                v0=v0,
                v1=v0 + 0.05 + 0.10 * r.random(),
                run=0.11 + 0.13 * r.random(),
                w=(0.045 if hot else 0.07) + 0.07 * r.random(),
                col=mix("#5A2C1E", "#F0AE7E" if hot else "#A4664A", min(1.0, b)),
                al=(0.28 + 0.56 * b) if hot else (0.22 + 0.30 * b),
                blur=0.02,
            )
        for i in range(30):
            u = 0.05 + 0.90 * r.random()
            v0 = 0.78 + 0.12 * r.random()
            # the ends turn brown where the lid shines through
            hair(u, v0, 1.02, 0.08 + 0.08 * r.random(), 0.07 + 0.09 * r.random(), "#74402C", 0.34, 0.02)
    tq = sample(t[:10], 60)
    # the warm skin shines through the thin upper edge
    cv.drawPath(
        taper(tq[4:58], [(0, 0), (0.2, 0.20), (0.7, 0.24), (1, 0)], 50, bias=-0.5), ink("#B5643F", 0.55 * op, blur=0.10)
    )
    cv.drawPath(taper(ms, [(0, 0.1), (0.2, 0.50), (0.8, 0.50), (1, 0.2)], 40, bias=0.5), ink("#0C0505", 0.90))
    cv.restore()
    return allp

def farm(jobs: list[face.Job], n: int, outdir: str, name: str) -> None:
    """face.bake_face paints in parallel through this file, so that every painter knows the finer drawing"""
    if face.farm(jobs, n, outdir, name, painter="blender.shots.S02_face"):
        raise RuntimeError("a painter has failed")

facedraw.PAINTER.iris = amber
facedraw.PAINTER.eye = look
facedraw.PAINTER.lids = lids
face.FARM.run = farm

# closed and still up to 133, on 134 open enough to see the light, settled by 146
def track() -> face.Track:
    return {
        "blink": [(110, 1), (133, 1), (134, 0.60), (135, 0.34), (137, 0.12), (140, 0.02), (146, 0), (160, 0)],
        "gaze_y": [(110, -0.25), (133, -0.25), (139, 0.06), (160, 0.04)],
        "pupil": [(110, 1.35), (134, 1.35), (142, 0.86), (160, 0.90)],
        "eye_glow": [(110, 0), (133, 0), (137, 0.52), (145, 0.38), (160, 0.46)],
        "iris_reflection": [(0, cursor_reflection(134)), *((f, cursor_reflection(f)) for f in range(135, LAST + 1))],
        "reflection": [(110, 0), (133, 0), (134, 0.75), (136, 1), (160, 1)],
        "reflection_size": [(0, 1.15)],
        "highlight": [(0, 0.0)],
        "mouth": [(0, "neutral")],
        "blush": [(0, 0.2)],
    }

def trial(frames: str, picture: str, px: int, colour: bool) -> None:
    """a few frames of the eye under one another, colour and light"""
    rows: list[U8 | Floats] = []
    for f in map(int, frames.split(",")):
        c, g = facedraw.draw_face(face.state_at(track(), f), px, "eye_l", True)
        rows.append(c[..., 2::-1])
        if not colour:
            rows.append(np.clip(c[..., 2::-1] * 0.0 + g[..., ::-1], 0, 255))
    _ = cv2.imwrite(picture, np.vstack(rows))

def main(args: list[str]) -> None:
    if "--jobs" in args:
        face.paint_jobs(args[args.index("--jobs") + 1])
        return
    if "--try" in args:
        frames, picture, *px = args[args.index("--try") + 1 :]
        trial(frames, picture, int(px[0]) if px and px[0].isdigit() else 1920, "--colour" in args)
        return
    which = args[0] if args else "all"
    tr = track()
    if which in ("all", "face"):
        _ = face.bake_face(tr, FIRST, LAST, OUT, px=2048, workers=8)
    if which in ("all", "eye"):
        _ = face.bake_face(tr, FIRST, LAST, OUT, px=4096, region="eye_l", workers=10)
    _ = Path(OUT + "/done").write_text("1")

if __name__ == "__main__":
    main(sys.argv[1:])
