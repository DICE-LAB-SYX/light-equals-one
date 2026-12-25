from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
import os
from typing import TYPE_CHECKING, Final, NamedTuple

from char.lib import flower, stitch
from char.lib.flower import Part
from char.lib.stitch import ss
from char.modules.top_geo import Fr, dark, lengths
from common import bl
from common.bl import mesh
from common.kinds import F64, Floats, Ints, Row
from common.paths import ROOT
from common.say import say

import numpy as np
from scipy.interpolate import CubicSpline

if TYPE_CHECKING:
    from char.lib.rig import Ctx, Faces, Weights

    import bpy

type Spot = tuple[float, float]
# ramp of the cloth, light on a crest, drawn crease
type Tones = tuple[stitch.Ramp, str, str]

TEX: Final[str] = ROOT + "/char/tex/top"

def unit(v: Row) -> F64:
    return np.asarray(v, float) / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

# the frame of the ornament in hair.py: backwards along the head, up, outwards
ORIGIN: Final[F64] = np.array([0.0975, 0.0455, 1.652])
BACK: Final[F64] = unit([0.55, 0.835, 0.0])
UP: Final[F64] = np.array([0, 0, 1.0])
OUT: Final[F64] = unit([0.835, -0.55, 0.0])

def at(a: float, h: float, c: float) -> F64:
    return ORIGIN + BACK * a + UP * h + OUT * c

# where the ribbon is folded in, -1..1 across
VAL: Final[tuple[float, float, float, float]] = (-0.64, -0.25, 0.15, 0.57)
EDGES: Final[F64] = np.array([-1.0, *VAL, 1.0])
TOP: Final[tuple[float, float, float, float, float]] = (0.80, 1.0, 0.72, 1.0, 0.84)  # height of the five crests between

def _columns() -> F64:
    steps = np.array([0, 0.10, 0.28, 0.50, 0.72, 0.90, 1.0])
    between = [a + (b - a) * steps for a, b in zip((-1.0, *VAL), (*VAL, 1.0))]
    return np.unique(np.round(np.concatenate([[-1.0, -0.985, 0.985, 1.0], *between]), 4))

X: Final[F64] = _columns()

def pleat(x: F64) -> F64:
    """round crests, sharp valleys: 0 in a valley, 1 on a crest"""
    e = EDGES
    i = np.clip(np.searchsorted(e, x, side="right") - 1, 0, 4)
    s = np.clip((x - e[i]) / (e[i + 1] - e[i]), 0, 1)
    return np.asarray(TOP)[i] * np.sin(np.pi * s) ** 0.72

# ================================================================ cloth
# half width and length of a loop (laid open), of a tail and of the ivory ribbon
LOOP: Final[tuple[float, float]] = (0.0195, 0.122)
TAIL: Final[tuple[float, float]] = (0.0172, 0.086)
IVORY: Final[tuple[float, float]] = (0.0172, 0.120)
BK: Final[Tones] = (
    [(0, "#2A2426"), (0.35, "#231D1F"), (0.70, "#1A1516"), (1.35, "#0F0B0C")],
    "#776C74",
    "#0A0607",
)
BKS: Final[Tones] = (
    [(0, "#161213"), (0.35, "#120E0F"), (0.70, "#0E0A0B"), (1.35, "#080506")],
    "#373136",
    "#050304",
)

def _black(s_all: stitch.Sheet, ws: float, length: float, tail: bool, inner: bool) -> None:
    r = np.random.default_rng(31 + 7 * tail + 3 * inner)

    def j(s: float = 1.0) -> float:
        return s * r.normal()

    v = (-s_all.ys)[:, None]
    u = ((np.arange(s_all.width) + 0.5) * s_all.dx + s_all.x0).astype(stitch.F)[None, :]
    ends = ((0.0, 1.0),) if tail else ((0.0, 1.0), (length, -1.0))  # a loop is held at both ends
    for y0, sg in ends:
        s_all.tone[:] = np.maximum(s_all.tone, 0.80 * np.exp(-np.maximum((v - y0) * sg, 0) / 0.0050))
        for k, x in enumerate(VAL):  # one crease in every valley, no two alike
            item = (0.70, 0.52, 0.80, 0.60)[k] * (length * 0.62 if tail else length * 0.46) * (1 + 0.10 * j())
            s_ = (1, -1, 1, -1)[k] * (1 if not inner else -1)
            ps = [
                (x * ws, -(y0 - sg * 0.001)),
                (x * ws * 1.01 + j(0.0002), -(y0 + sg * item * 0.45)),
                (x * ws * 1.05 + j(0.0007), -(y0 + sg * item)),
            ]
            s_all.fold(
                p=ps,
                w=0.0050,
                side=s_ * (1 if sg > 0 else -1),
                amp=1.0,
                grow=0.80,
                die=0.62,
                crease=0.95,
                lift=1.0,
                start=0.002,
                lost=0.62,
            )
            s_all.fold(
                p=[(p[0] - s_ * 0.0016, p[1]) for p in ps[:2]] + [(ps[2][0] - s_ * 0.0026, -(y0 + sg * item * 0.72))],
                w=0.0034,
                side=-s_ * (1 if sg > 0 else -1),
                amp=0.62,
                grow=0.8,
                die=0.8,
                crease=0.2,
                start=0.002,
            )
        for x, item in ((-0.86, 0.014), (-0.46, 0.020), (-0.05, 0.016), (0.36, 0.022), (0.80, 0.013)):
            s_all.fold(
                p=[
                    (x * ws + j(0.0004), -(y0 - sg * 0.001)),
                    (x * ws + j(0.0005), -(y0 + sg * item * 0.5)),
                    (x * ws + j(0.0008), -(y0 + sg * item * (1 + j(0.15)))),
                ],
                w=0.0022,
                side=1 if r.random() < 0.5 else -1,
                amp=0.66,
                grow=0.7,
                die=0.9,
                crease=0.6,
                start=0.002,
            )
    if not tail:  # the cloth turns over at the far end of the loop: two shallow dents
        for x, y, item, s_ in ((-0.40, 0.46, 0.018, 1), (0.34, 0.55, 0.022, -1)):
            s_all.fold(
                p=[
                    (x * ws, -length * y + item * 0.6),
                    (x * ws + 0.0014 * s_, -length * y),
                    (x * ws + 0.0004 * s_, -length * y - item * 0.6),
                ],
                w=0.0052,
                side=s_,
                amp=0.42,
                grow=1.0,
                die=0.6,
                crease=0.12,
                start=0.30,
            )
    e = EDGES
    if not inner:
        for i in range(5):
            c = (e[i] + e[i + 1]) / 2 * ws
            w = (e[i + 1] - e[i]) * ws * 0.17
            d = np.minimum(v, np.inf if tail else np.abs(length - v))
            s_all.light[:] = np.maximum(
                s_all.light,
                (
                    0.62
                    * TOP[i]
                    * np.exp(-(np.abs((u - c - 0.0006 * stitch.wave(v[:, 0], 0.05, i)[:, None]) / w) ** 1.7))
                    * (1 - ss(length * 0.10, length * (0.52 if tail else 0.36), d))
                    * (0.72 + 0.28 * stitch.wave(v[:, 0], 0.040, i + 9)[:, None])
                ).astype(stitch.F),
            )
        s_all.light[:] = np.clip(s_all.light + 0.020 * np.sin((u * 1.0 + v * 0.35) * stitch.TAU / 0.00110), 0, 1)
        edge = ws - np.abs(u)
        s_all.light[:] = np.maximum(s_all.light, (0.55 * np.exp(-(((edge - 0.00055) / 0.0005) ** 2))).astype(stitch.F))
        s_all.tone[:] = np.maximum(s_all.tone, (0.50 * np.exp(-(((edge - 0.00150) / 0.0005) ** 2))).astype(stitch.F))
        s_all.hc += (0.00045 * np.exp(-(((edge - 0.0006) / 0.0006) ** 2))).astype(stitch.F)  # satin floats, rolled edge
        y1 = -(length - 0.0046) if tail else -length - 0.002
        y2 = -(length - 0.0080) if tail else y1

        x, y = ws - 0.0019, length - 0.0019 if tail else length + 0.01
        s_all.clip([(-x - 0.0004, 0.01), (x + 0.0004, 0.01), (x + 0.0004, -y - 0.0004), (-x - 0.0004, -y - 0.0004)])
        for sd in (-1, 1):
            s_all.sew(
                p=[(sd * (ws - 0.0019), 0.002), (sd * (ws - 0.0019), -length - 0.002)],
                col="#5A5057",
                on=0.0021,
                off=0.0010,
                w=0.00046,
                n=0,
            )
        if tail:
            s_all.sew([(-ws, -(length - 0.0019)), (ws, -(length - 0.0019))], "#5A5057", 0.0021, 0.0010, 0.00046, n=0)
        s_all.clip()
        for sd in (-1, 1):
            s_all.cord([(sd * 0.865 * ws, 0.002), (sd * 0.865 * ws, y1)], 0.00165, stitch.GOLDW, n=0, lean=sd)
            s_all.cord([(sd * 0.725 * ws, 0.002), (sd * 0.725 * ws, y2)], 0.00095, stitch.GOLDW, n=0, lean=-sd)
        if tail:
            s_all.cord([(-0.913 * ws, y1), (0.913 * ws, y1)], 0.00165, stitch.GOLDW, n=0)
            s_all.cord([(-0.753 * ws, y2), (0.753 * ws, y2)], 0.00095, stitch.GOLDW, n=0, lean=-1.0)
    else:  # the wrong side: only the small gold stitches that hold the cords come through
        s_all.tone[:] = np.clip(s_all.tone + 0.18, 0, 1.3)
        s_all.light[:] = np.clip(s_all.light * 0.4 + 0.018 * np.sin(v * stitch.TAU / 0.00125), 0, 1)
        for sd in (-1, 1):
            s_all.sew(
                p=[(sd * 0.865 * ws, 0.002), (sd * 0.865 * ws, -length - 0.002)],
                col="#93703E",
                on=0.0008,
                off=0.0017,
                w=0.00055,
                n=0,
                pull=0.02,
                cross=0.0,
            )
            s_all.sew(
                p=[(sd * 0.725 * ws, 0.002), (sd * 0.725 * ws, -length - 0.002)],
                col="#7E5E33",
                on=0.0007,
                off=0.0016,
                w=0.00045,
                n=0,
                pull=0.02,
                cross=0.0,
            )

def _ivory(ss: stitch.Sheet, w: float, length: float, inner: bool) -> None:
    r = np.random.default_rng(57 + inner)

    def j(s: float = 1.0) -> float:
        return s * r.normal()

    v = (-ss.ys)[:, None]
    u = ((np.arange(ss.width) + 0.5) * ss.dx + ss.x0).astype(stitch.F)[None, :]
    ss.tone[:] = np.maximum(ss.tone, 0.95 * np.exp(-np.maximum(v, 0) / 0.010) + (0.25 if inner else 0.0))
    for k, x in enumerate(VAL):
        item = (0.92, 0.66, 0.98, 0.76)[k] * length * (1 + 0.05 * j())
        s_ = (1, -1, 1, -1)[k] * (-1 if inner else 1)
        ps = [(x * w, 0.001), (x * w + j(0.0004), -item * 0.42), (x * w * 1.03 + j(0.0012), -item)]
        ss.fold(ps, 0.0052, s_, 0.88, grow=0.70, die=0.55, crease=0.80, lift=0.8, start=0.002, lost=0.70)
        ss.fold(
            p=[(p[0] - s_ * 0.0018, p[1] * 0.8) for p in ps],
            w=0.0040,
            side=-s_,
            amp=0.46,
            grow=0.7,
            die=0.8,
            crease=0.15,
            start=0.002,
        )
    for x, item in ((-0.84, 0.034), (-0.46, 0.046), (-0.04, 0.030), (0.36, 0.050), (0.82, 0.036)):
        ss.fold(
            p=[
                (x * w + j(0.0004), 0.001),
                (x * w + j(0.0006), -item * 0.5),
                (x * w + j(0.0010), -item * (1 + j(0.12))),
            ],
            w=0.0026,
            side=1 if r.random() < 0.5 else -1,
            amp=0.60,
            grow=0.7,
            die=0.9,
            crease=0.5,
            start=0.002,
        )
    for x, item, s_ in ((-0.55, 0.030, 1), (0.10, 0.038, -1), (0.62, 0.026, 1)):
        ss.fold(
            p=[
                (x * w, -length - 0.001),
                (x * w + j(0.0008), -length + item * 0.5),
                (x * w + j(0.0014), -length + item),
            ],
            w=0.0048,
            side=s_,
            amp=0.40,
            grow=1.6,
            die=1.0,
            crease=0.35,
            start=0.002,
        )
    if inner:
        return
    edge = np.minimum(w - np.abs(u), length - v)
    ss.light[:] = np.maximum(ss.light, (0.80 * np.exp(-(((edge - 0.0006) / 0.0005) ** 2))).astype(stitch.F))
    ss.tone[:] = np.maximum(ss.tone, (0.34 * np.exp(-(((edge - 0.0016) / 0.0006) ** 2))).astype(stitch.F))
    ss.hc += (0.0005 * np.exp(-(((edge - 0.0006) / 0.0006) ** 2))).astype(stitch.F)
    ss.clip(
        [
            (-0.735 * w - 0.0004, 0.01),
            (0.735 * w + 0.0004, 0.01),
            (0.735 * w + 0.0004, -(length - 0.0066) - 0.0004),
            (-0.735 * w - 0.0004, -(length - 0.0066) - 0.0004),
        ]
    )
    for ps in (
        [(-0.735 * w, 0.002), (-0.735 * w, -length)],
        [(0.735 * w, 0.002), (0.735 * w, -length)],
        [(-w, -(length - 0.0066)), (w, -(length - 0.0066))],
    ):
        ss.sew(ps, "#EFE3DD", 0.0019, 0.0009, 0.00046, n=0, pull=0.06, cross=0.05)
    ss.clip()
    for sd in (-1, 1):
        ss.cord([(sd * 0.86 * w, 0.002), (sd * 0.86 * w, -(length - 0.0040))], 0.00115, stitch.GOLDW, n=0, lean=sd)
    ss.cord([(-0.893 * w, -(length - 0.0040)), (0.893 * w, -(length - 0.0040))], 0.00115, stitch.GOLDW, n=0)

# places on the pictures: loop, tail, wrong side | right side, wrong side
BU: Final[tuple[Spot, Spot, Spot]] = ((0.0, 0.42), (0.42, 0.84), (0.84, 1.0))
IU: Final[tuple[Spot, Spot]] = ((0.0, 0.75), (0.75, 1.0))

class Pictures(NamedTuple):
    lit: str
    shaded: str
    relief: str

def cloth(kind: str) -> Pictures:
    """pictures of the 'black' or the 'ivory' ribbon"""
    h = hashlib.md5((stitch.sources(__file__, stitch.__file__) + kind).encode()).hexdigest()[:10]
    out = Pictures(*(f"{TEX}/bow{kind}_{h}_{n}.png" for n in "lsh"))
    if all(os.path.exists(p) for p in out):
        return out
    os.makedirs(TEX, exist_ok=True)
    hs = 2048
    wd = 2048 if kind == "black" else 1280
    parts: list[tuple[Floats, Floats, Floats, Floats]] = []
    for k, (a, b) in enumerate(BU if kind == "black" else IU):
        w = round((b - a) * wd)
        inner = k == (2 if kind == "black" else 1)
        tail = k == 1
        ws, ls = (TAIL if tail else LOOP) if kind == "black" else IVORY
        s = stitch.Sheet(w, hs, -ws, 2 * ws / w, -(np.arange(hs) + 0.5) / hs * ls, seed=40 + k)
        if kind == "black":
            _black(s, ws, ls, tail, inner)
            a_, b_ = s.paint(*BK, ao=0.75, cast=0.6), s.paint(*BKS, shade=(0.62, 0.50, 0.48), ao=0.5, cast=0.2)
        else:
            _ivory(s, ws, ls, inner)
            a_, b_ = (
                s.paint(stitch.IVORY, "#FFFDFB", "#94746B", ao=0.52, cast=0.40),
                s.paint(stitch.IVORY_S, "#DCC7C2", "#6A4C46", shade=(0.66, 0.54, 0.52), ao=0.5, cast=0.2),
            )
        parts.append((a_, b_, s.height(), 1 - s.me * s.a))
    lit, shaded, relief, metal = (np.concatenate([p[i] for p in parts], 1) for i in range(4))
    stitch.save_rgb(out.lit, lit, metal)
    stitch.save_rgb(out.shaded, shaded)
    stitch.save_h(out.relief, relief)
    return out

def black(name: str = "orn_ribbon", rim: float = 0.6) -> bpy.types.Material:
    """the black ribbon as a material; the bows of the skirt are cut from it too (skirt.ribbon, skirt.loop)"""
    from char.lib import costume_fx, toon

    ls, s, h = cloth("black")
    m = toon.toon(
        name=name,
        base="#2A2426",
        shade="#161213",
        image=ls,
        shade_image=s,
        threshold=0.05,
        rim=rim,
        tones=toon.Tones(contact=0.4),
    )
    return costume_fx.relief(toon.satin(m, 0.85), h, metal=True, base=ls)

def place(y: F64, t: F64, part: str = "tail") -> F64:
    """uv of a ribbon that is cut from this cloth: y -1..1 across, t 0 at the knot .. 1 (free end, or once round a
    loop). 'plain' = the middle of the width, without gold"""
    t = np.clip(t, 0, 1)
    a, b = BU[0 if part == "loop" else 1]
    y, t = (y * 0.64, t * 0.88) if part == "plain" else (y, t)
    return np.stack([a + (b - a) * ((y + 1) / 2 * 0.997 + 0.0015), 1 - t], -1)

def materials() -> tuple[bpy.types.Material, bpy.types.Material]:
    from char.lib import costume_fx, toon

    b = black()
    ls, s, h = cloth("ivory")
    i = toon.toon("orn_ivory", "#F9EEEA", "#CDB4AF", image=ls, shade_image=s, threshold=0.06, rim=0.4, tones=toon.CLOTH)
    _ = costume_fx.relief(i, h, metal=True, base=ls)
    return b, i

# ================================================================ shape
def dense(ps: Sequence[F64] | F64, n: int) -> F64:
    p = np.array(ps)
    t = lengths(p)
    qs: F64 = CubicSpline(t, p, bc_type="natural")(np.linspace(0, float(t[-1]), n * 8))
    d = lengths(qs)
    q = np.linspace(0, float(d[-1]), n)
    return np.stack([np.interp(q, d, qs[:, j]) for j in range(3)], 1)

def band(ps: F64, nn: F64, v: F64, uo: Spot, ui: Spot, th: float = 0.0011) -> tuple[Part, Ints]:
    """closed ribbon from a grid ps (rows, columns X, 3) of its right side; nn: normals of that side; v: place along
    the picture per row; uo, ui: places of the right and of the wrong side. Its four edges are turned over in a round,
    not cut: the points of that roll come last, `rim` tells beside which point of the grid each of them lies.
    -> mesh, rim"""
    n, m = len(ps), len(ps[0])
    out = np.zeros_like(ps)
    out[0] += unit(ps[0] - ps[1])
    out[-1] += unit(ps[-1] - ps[-2])
    out[:, 0] += unit(ps[:, 0] - ps[:, 1])
    out[:, -1] += unit(ps[:, -1] - ps[:, -2])
    g = np.arange(n * m).reshape(n, m)
    rim: Ints = np.r_[g[0, :], g[1:, -1], g[-1, :-1][::-1], g[1:-1, 0][::-1]]
    roll = np.full(n * m, -1)
    roll[rim] = 2 * n * m + np.arange(len(rim))
    ms = (ps - nn * th * 0.5 + unit(out) * th * 0.42).reshape(-1, 3)[rim]
    vs = np.concatenate([ps.reshape(-1, 3), (ps - nn * th).reshape(-1, 3), ms])
    fs: Faces = []
    us: list[Spot] = []

    def a(k: int) -> float:
        return uo[0] + (uo[1] - uo[0]) * ((X[k] + 1) / 2 * 0.997 + 0.0015)

    def b(k: int) -> float:
        return ui[0] + (ui[1] - ui[0]) * ((X[k] + 1) / 2 * 0.99 + 0.005)

    def i_(i: int, k: int, s: int) -> int:
        return s * n * m + i * m + k

    vv = 1 - v
    for i in range(n - 1):
        for k in range(m - 1):
            fs.append((i_(i, k, 0), i_(i, k + 1, 0), i_(i + 1, k + 1, 0), i_(i + 1, k, 0)))
            us += [(a(k), vv[i]), (a(k + 1), vv[i]), (a(k + 1), vv[i + 1]), (a(k), vv[i + 1])]
            fs.append((i_(i, k, 1), i_(i + 1, k, 1), i_(i + 1, k + 1, 1), i_(i, k + 1, 1)))
            us += [(b(k), vv[i]), (b(k), vv[i + 1]), (b(k + 1), vv[i + 1]), (b(k + 1), vv[i])]
        for k, f in ((0, 0), (m - 1, 1)):
            c = (int(roll[i * m + k]), int(roll[(i + 1) * m + k]))
            w = [(a(k), vv[i]), (a(k), vv[i]), (a(k), vv[i + 1]), (a(k), vv[i + 1])]
            for q in (
                (c[0], i_(i, k, 0), i_(i + 1, k, 0), c[1]),
                (i_(i, k, 1), c[0], c[1], i_(i + 1, k, 1)),
            ):
                fs.append(q[::-1] if f else q)
                us += w[::-1] if f else w
    for i, f in ((0, 0), (n - 1, 1)):
        for k in range(m - 1):
            c = (int(roll[i * m + k]), int(roll[i * m + k + 1]))
            w = [(a(k), vv[i]), (a(k), vv[i]), (a(k + 1), vv[i]), (a(k + 1), vv[i])]
            for q in (
                (i_(i, k, 0), c[0], c[1], i_(i, k + 1, 0)),
                (c[0], i_(i, k, 1), i_(i, k + 1, 1), c[1]),
            ):
                fs.append(q[::-1] if f else q)
                us += w[::-1] if f else w
    return flower.outward(vs, fs, np.array(us)), rim

def gnorm(ps: F64) -> F64:
    return unit(np.cross(np.gradient(ps, axis=1), np.gradient(ps, axis=0)))

def loop(
    k: F64,
    d: Spot,
    length: float,
    dep: float,
    c0: float,
    rot: float,
    w0: float = 0.0066,
    w1: float = 0.0198,
    sag: float = 0.10,
    flip: int = 1,
) -> tuple[Part, F64]:
    """one loop: out from the knot k along the direction d (back, up) in front, round, and back behind. rot turns the
    ribbon so that one can look into it"""
    way = unit(BACK * d[0] + UP * d[1])
    e = unit(np.cross(way, OUT) * math.cos(rot) + OUT * math.sin(rot))
    nn = np.cross(e, way)
    nn *= np.sign(nn.dot(OUT))
    q = np.linspace(0, 1, 61)
    # both ends begin inside the knot
    q = 0.005 + 0.990 * (q - 0.055 * np.sin(4 * np.pi * q) / 1.6)
    o = np.sin(np.pi * q) ** 0.78
    # the back of the loop lies flatter, over the hanging ends, which come out from under it
    flat = ss(0.46, 0.74, q) * (1 - ss(0.74, 0.95, q))
    turn = ss(0.30, 0.76, q) * (1 - ss(0.76, 0.97, q))
    c = (
        k
        + way * (length * o)[:, None]
        + nn * (dep * np.sin(2 * np.pi * q) * (0.26 + 0.74 * o) * (1 - 0.58 * flat) + c0 * ss(0.0, 0.45, o))[:, None]
        + UP * (-sag * length * o**1.6)[:, None]
    )
    t = unit(np.gradient(c, axis=0))
    angle = (rot * (1 - 0.30 * turn))[:, None]
    e = unit(np.cross(way, OUT)) * np.cos(angle) + OUT * np.sin(angle)
    nns = unit(np.cross(e, t))
    nns *= np.sign((nns[4:12] @ nn).mean())
    w = w0 + (w1 - w0) * ss(0.0, 0.92, o)
    x = X[None, :] * flip
    h = (
        0.0031 * (1 - o[:, None]) ** 0.85 * (pleat(X)[None] - 0.45)
        + 0.0009 * np.sin(2.6 * x + 4 * q[:, None] + rot * 3) * o[:, None]
        - 0.0016 * x**2 * o[:, None] ** 2
    )
    # the rim of the opening flares a little
    p = (
        c[:, None]
        + e[:, None] * (X[None, :] * w[:, None])[..., None]
        + nns[:, None] * h[..., None]
        + way * (0.0046 * x**2 * o[:, None] ** 3)[..., None]
    )
    g = gnorm(p)
    g *= np.sign((g * nns[:, None]).sum(-1).mean())
    a = lengths(c)
    dk = np.clip(0.85 * (1 - ss(0.02, 0.34, o)), 0, 1)
    part, rim = band(p, g, a / a[-1], BU[0], BU[2])
    dk = np.repeat(dk, len(X))
    return part, np.r_[dk, dk, dk[rim]]

class Strand(NamedTuple):
    """What hangs down from the knot: its mesh, its middle line, the place on that of every vertex, its shade."""

    part: Part
    line: F64
    row: Ints
    dk: F64

def tail(
    qs: Sequence[F64],
    hw: Sequence[Spot],
    uo: Spot,
    ui: Spot,
    amp: float,
    skew: float,
    zig: float,
    seed: float,
    n: int = 30,
) -> Strand:
    """a hanging end: gathered at the knot, opening into soft flutes, cut to a point and hemmed"""
    fine = dense(qs, 400)
    d = np.linalg.norm(np.diff(fine, axis=0), axis=1).sum()
    hem = np.array([4.6, 4.0, 3.6, 3.3, 3.0, 1.5, 0.0]) * 1e-3  # metres from the end: the seam of the hem, the fold
    places: F64 = np.r_[np.linspace(0, 1 - 6.5e-3 / d, n), 1 - hem / d]
    c = np.stack([np.interp(places, np.linspace(0, 1, 400), fine[:, j]) for j in range(3)], 1)
    ts = unit(np.gradient(c, axis=0))
    s = unit(np.cross(ts, OUT))
    nn = np.cross(s, ts)
    nn *= np.sign((nn * OUT).sum(1))[:, None]
    t = places[:, None]
    w = np.interp(t[:, 0], [a for a, _ in hw], [b for _, b in hw])
    x = X[None]
    h = (
        amp * (pleat(X)[None] - 0.45) * (0.55 + 0.45 * ss(0, 0.25, t)) * (1 - 0.45 * t)
        + 0.0011 * np.sin(3.0 * x + 1.0 + seed) * t
        + 0.0009 * np.sin(5.2 * t + seed * 2) * x * t
    )
    e = (1 - t) * d * 1e3
    h = h + 0.00035 * ss(3.6, 3.0, e) - 0.00018 * np.exp(-(((e - 3.6) / 0.35) ** 2))
    p = (
        c[:, None]
        + s[:, None] * (x * w[:, None])[..., None]
        + nn[:, None] * h[..., None]
        + ts[:, None] * ((skew * x + zig * (1 - np.abs(x))) * ss(0.55, 1, t))[..., None]
    )
    g = gnorm(p)
    g *= np.sign((g * nn[:, None]).sum(-1).mean())
    part, rim = band(p, g, t[:, 0], uo, ui)
    r = np.repeat(np.arange(len(c)), len(X))
    r = np.r_[r, r, r[rim]]
    return Strand(part, c, r, (0.85 * (1 - ss(0.0, 0.20, t[:, 0])))[r])

def knot(c: F64, rx: float = 0.0076, ry: float = 0.0094, rn: float = 0.0054, m: int = 40) -> tuple[Part, F64]:
    """the band round the middle: three folds run round it, its ends turn inwards"""
    ax = unit(BACK * 0.80 + UP * 0.42)
    ay = unit(np.cross(OUT, ax))
    x = np.array(
        [
            -0.80,
            -0.97,
            -1.0,
            -0.94,
            -0.80,
            -0.62,
            -0.46,
            -0.40,
            -0.34,
            -0.18,
            -0.04,
            0.10,
            0.19,
            0.24,
            0.29,
            0.44,
            0.62,
            0.80,
            0.94,
            1.0,
            0.97,
            0.80,
        ]
    )
    r = np.array(
        [
            0.30,
            0.62,
            0.80,
            0.92,
            0.985,
            1.02,
            0.985,
            0.93,
            0.985,
            1.03,
            1.045,
            1.03,
            0.985,
            0.925,
            0.985,
            1.025,
            1.02,
            0.985,
            0.92,
            0.80,
            0.62,
            0.30,
        ]
    )
    th = np.arange(m) * 2 * np.pi / m
    n = len(x)
    vs: list[F64] = []
    dk: list[F64] = []
    for i in range(n):
        q = r[i] * (1 - 0.05 * np.cos(2 * th) * (1 - abs(x[i])))
        vs.append(
            c
            + ax * (x[i] * rx + 0.0007 * np.sin(th + 1.0) * (1 - x[i] ** 2))[:, None]
            + ay * (np.cos(th) * ry * q)[:, None]
            + OUT * (np.sin(th) * rn * q)[:, None]
        )
        dk.append(np.full(m, np.clip((0.93 - r[i]) * 2.2, 0, 0.9) if abs(x[i]) > 0.85 or i in (0, n - 1) else 0.0))
    fs: Faces = []
    us: list[Spot] = []

    def u(i: int) -> float:
        return BU[1][0] + (BU[1][1] - BU[1][0]) * (0.5 + 0.5 * 0.60 * x[i])

    def vf(k: int) -> float:
        return 1 - (0.035 + 0.23 * abs(1 - 2 * ((k / m + 0.25) % 1.0)))

    for i in range(n - 1):
        for k in range(m):
            k1 = (k + 1) % m
            fs.append((i * m + k, (i + 1) * m + k, (i + 1) * m + k1, i * m + k1))
            us += [(u(i), vf(k)), (u(i + 1), vf(k)), (u(i + 1), vf(k + 1)), (u(i), vf(k + 1))]
    fs += [tuple(range(m)), tuple((n - 1) * m + k for k in range(m))[::-1]]
    us += [(0.9, 0.5)] * (2 * m)
    return flower.outward(np.concatenate(vs), fs, np.array(us)), np.concatenate(dk)

def rope(
    cs: F64,
    r: float = 0.00105,
    off: float = 0.00118,
    lay: float = 0.0084,
    ply: int = 3,
    q: int = 8,
    wind: float = 0.00085,
) -> Strand:
    """the cord of the tassel: three strands laid round each other, every one wound with gold thread (uv counts the
    windings)"""
    d = lengths(cs)
    n = int(d[-1] / lay * 11)
    s = np.linspace(0, float(d[-1]), n)
    ps = np.stack([np.interp(s, d, cs[:, j]) for j in range(3)], 1)
    f = Fr(ps, OUT)
    a = np.arange(q) * 2 * np.pi / q
    t = s / wind
    f0: Faces = []
    u0: list[Spot] = []
    for j in range(n - 1):
        for i in range(q):
            i1 = (i + 1) % q
            f0.append((j * q + i, j * q + i1, (j + 1) * q + i1, (j + 1) * q + i))
            u0 += [(i / q, t[j]), ((i + 1) / q, t[j]), ((i + 1) / q, t[j + 1]), (i / q, t[j + 1])]
    f0 += [tuple(range(q))[::-1], tuple((n - 1) * q + i for i in range(q))]
    u0 += [(0.5, 0.5)] * (2 * q)
    strands: list[Part] = []
    dk: list[F64] = []
    for k in range(ply):
        ph = s / lay * 2 * np.pi + k * 2 * np.pi / ply
        e = f.normals * np.cos(ph)[:, None] + f.sides * np.sin(ph)[:, None]
        qs = ps + e * off
        ts = unit(np.gradient(qs, axis=0))
        b = unit(np.cross(ts, e))
        ms = np.cross(b, ts)
        w = qs[:, None] + r * (np.cos(a)[None, :, None] * ms[:, None] + np.sin(a)[None, :, None] * b[:, None])
        strand = flower.outward(w.reshape(-1, 3), f0, np.array(u0))
        strands.append(strand)
        dk.append(0.85 * (1 - ss(0.0007, 0.0020, np.linalg.norm(strand[0] - np.repeat(ps, q, 0), axis=1))))
    return Strand(flower.joined(strands), ps, np.tile(np.repeat(np.arange(n), q), ply), np.concatenate(dk))

OLD: Final[tuple[str, str, str, str, str, str, str, str, str]] = (
    "orn_loopL",
    "orn_loopR",
    "orn_knot",
    "orn_blackL",
    "orn_blackR",
    "orn_ivoryL",
    "orn_ivoryR",
    "orn_cord0",
    "orn_cord1",
)

@dataclass(frozen=True, slots=True)
class End:
    """A hanging end of the bow: the chain it follows, its material and ink, for the rest see tail()."""

    name: str
    chain: str
    mat: bpy.types.Material
    line: str
    path: Sequence[F64]
    hw: Sequence[Spot]
    uo: Spot
    ui: Spot
    amp: float
    skew: float
    zig: float
    seed: float

def along(ctx: Ctx, chain: str, cs: F64) -> F64:
    """nearest place 0..1 on a chain for the points of a line, never backwards"""
    ps = ctx.chains[chain].pts
    steps = np.linspace(0, 1, 40, endpoint=False)[:, None]
    qs = np.concatenate([*(ps[i] + (ps[i + 1] - ps[i]) * steps for i in range(len(ps) - 1)), ps[-1:]])
    u = np.linspace(0, 1, len(qs))
    return np.maximum.accumulate(u[((cs[:, None] - qs[None]) ** 2).sum(-1).argmin(1)])

def earhooks(ctx: Ctx) -> None:
    """replace the hooks of the earrings by round rings of the same size at the same place"""
    import bpy

    old = [o for o in ctx.objs if o.name.startswith("orn_ear") and o.name.endswith("_hook")]
    ctx.mesh_w = [q for q in ctx.mesh_w if q.o not in old]
    ctx.objs = [o for o in ctx.objs if o not in old]
    n, m = 36, 10
    a, b = np.arange(n) * 2 * np.pi / n, np.arange(m) * 2 * np.pi / m
    e = np.stack([0 * a, np.cos(a), np.sin(a)], 1)
    # a little thicker below, where the beads hang in it
    r = 0.00075 * (1 - 0.14 * np.sin(a))[:, None, None]
    for o in old:
        me = mesh(o)
        at = np.array([v.co[:] for v in me.vertices])
        c, name, mats = (at.min(0) + at.max(0)) / 2, o.name, [m for m in me.materials if m]
        bpy.data.objects.remove(o)
        ring = (
            c
            + e[:, None] * np.array([0, 0.0030, 0.0034])
            + r * (e[:, None] * np.cos(b)[None, :, None] + np.array([1.0, 0, 0]) * np.sin(b)[None, :, None])
        )
        fs = [
            (i * m + k, (i + 1) % n * m + k, (i + 1) % n * m + (k + 1) % m, i * m + (k + 1) % m)
            for i in range(n)
            for k in range(m)
        ]
        uv = np.array(
            [
                ((k + v) / m, (i + u) / n)
                for i in range(n)
                for k in range(m)
                for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))
            ]
        )
        _ = ctx.mesh(name, ring.reshape(-1, 3), fs, mats, "head", uv, outline=0.0006)

def hairbow(ctx: Ctx) -> None:
    """replace the strips of hair.py by the sewn bow"""
    from char.lib import toon

    import bpy

    old = [o for o in ctx.objs if o.name in OLD]
    if len(old) < len(OLD) or "orn_ribL" not in ctx.chains:
        say("BOW not replaced", len(old))
        return

    def co(o: bpy.types.Object) -> F64:
        return np.array([v.co[:] for v in mesh(o).vertices]).reshape(-1, 5, 3).mean(1)

    cords = [co(o) for o in old if o.name.startswith("orn_cord")]
    axis = (cords[0] + cords[1]) / 2  # where the cord of the strips ran
    ctx.mesh_w = [q for q in ctx.mesh_w if q.o not in old]
    ctx.objs = [o for o in ctx.objs if o not in old]
    for o in old:
        bpy.data.objects.remove(o)
    for m in ("orn_ribbon", "orn_ivory"):
        if replaced := bl.find(bpy.data.materials, m):
            bpy.data.materials.remove(replaced)
    blk, ivo = materials()

    def put(
        name: str,
        q: Part,
        mat: bpy.types.Material,
        w: str | Weights,
        dk: F64,
        ol: float = 0.0013,
        line: str = "#1A1011",
    ) -> None:
        v, f, u = q
        dark(ctx.mesh(name, v, f, mat, w, u, outline=ol, line=line, normals="keep"), dk)

    for end in (
        End(
            name="orn_ivoryL",
            chain="orn_ribL",
            mat=ivo,
            line="#6E4A44",
            path=[
                at(0.0104, -0.0415, 0.0020),
                at(0.0098, -0.078, 0.0040),
                at(0.0128, -0.113, 0.0084),
                at(0.0136, -0.1555, 0.0120),
            ],
            hw=[(0, 0.0042), (0.10, 0.0070), (0.35, 0.0125), (1, 0.0172)],
            uo=IU[0],
            ui=IU[1],
            amp=0.0036,
            skew=-0.006,
            zig=0.010,
            seed=0.6,
        ),
        End(
            name="orn_ivoryR",
            chain="orn_ribR",
            mat=ivo,
            line="#6E4A44",
            path=[
                at(0.0158, -0.0412, 0.0020),
                at(0.0290, -0.077, 0.0050),
                at(0.0382, -0.112, 0.0090),
                at(0.0425, -0.1485, 0.0110),
            ],
            hw=[(0, 0.0042), (0.10, 0.0068), (0.35, 0.0112), (1, 0.0155)],
            uo=IU[0],
            ui=IU[1],
            amp=0.0034,
            skew=0.007,
            zig=0.009,
            seed=2.1,
        ),
        End(
            name="orn_blackL",
            chain="orn_ribL",
            mat=blk,
            line="#1A1011",
            path=[
                at(0.0118, -0.0402, 0.0050),
                at(0.0112, -0.068, 0.0070),
                at(0.0132, -0.092, 0.0103),
                at(0.0146, -0.1180, 0.0150),
            ],
            hw=[(0, 0.0042), (0.10, 0.0068), (0.35, 0.0112), (1, 0.0170)],
            uo=BU[1],
            ui=BU[2],
            amp=0.0032,
            skew=-0.006,
            zig=0.006,
            seed=0.5,
        ),
        End(
            name="orn_blackR",
            chain="orn_ribR",
            mat=blk,
            line="#1A1011",
            path=[
                at(0.0148, -0.0398, 0.0050),
                at(0.0275, -0.064, 0.0080),
                at(0.0382, -0.086, 0.0118),
                at(0.0497, -0.1080, 0.0160),
            ],
            hw=[(0, 0.0042), (0.10, 0.0068), (0.35, 0.0114), (1, 0.0176)],
            uo=BU[1],
            ui=BU[2],
            amp=0.0032,
            skew=0.007,
            zig=0.0055,
            seed=1.8,
        ),
    ):
        s = tail(end.path, end.hw, end.uo, end.ui, end.amp, end.skew, end.zig, end.seed)
        w = ctx.chain_w(end.chain, along(ctx, end.chain, s.line)[s.row])
        put(end.name, s.part, end.mat, w, s.dk, line=end.line)
    c = at(0.0132, -0.0395, 0.0058)
    for nm, q in (
        ("orn_loopL", loop(c - BACK * 0.0028 - UP * 0.0016, (-0.34, -1.0), 0.0440, 0.0096, 0.0088, 0.36, flip=1)),
        ("orn_loopR", loop(c + BACK * 0.0030 + UP * 0.0004, (0.95, -0.36), 0.0500, 0.0100, 0.0088, -0.38, flip=-1)),
    ):
        put(nm, q[0], blk, "head", q[1])
    q, dk = knot(c + OUT * 0.0010)
    put("orn_knot", q, blk, "head", dk, ol=0.0012)
    # it runs on through the two beads
    d = dense(ctx.chains["orn_tas"].pts, 300)
    axis = np.concatenate([axis, d[(d[:, 2] < axis[-1, 2] - 0.0008) & (d[:, 2] > ORIGIN[2] - 0.1385)]])
    cord = rope(axis)
    put(
        name="orn_cord0",
        q=cord.part,
        mat=toon.gold("orn_goldcord", wrap=(0.00085, 0.15, 1)),
        w=ctx.chain_w("orn_tas", along(ctx, "orn_tas", cord.line)[cord.row]),
        dk=cord.dk,
        ol=0.0007,
        line="line",
    )
    earhooks(ctx)
    # turned bodies are round by themselves
    for o in ctx.objs:
        if o.name.startswith(("orn_ear", "orn_bead", "orn_tcap", "orn_threads", "orn_silk", "orn_cord")):
            o["fine"] = 0
    say("BOW", sum(len(mesh(o).polygons) for o in ctx.objs if o.name in OLD), "faces")

if __name__ == "__main__":
    for kind in ("black", "ivory"):
        say(*cloth(kind))
