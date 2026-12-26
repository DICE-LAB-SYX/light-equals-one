from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import functools
import json
import math
import os
from typing import Final, NamedTuple, final

from common.drawing import skia
from comp.type import (
    BAR_H,
    EMB,
    INK,
    IV,
    LOWER,
    RED,
    Align,
    Colour,
    H,
    R,
    W,
    big,
    eased,
    formula,
    is_cjk,
    layout,
    out,
    paint,
    put,
    written,
)

CX: Final[float] = W / 2
CY: Final[float] = H / 2
RIF: Final[tuple[int, int, int, int, int, int]] = (0, 8, 17, 22, 34, 39)

def low(c: skia.Canvas, f: int, a: int, b: int, cn: str, en: str, cps: int = 16) -> None:
    written(c, f, a, b, cn, 384, LOWER, 70, sub=en, subsize=46, gap=0.62, cps=cps)

def prologue(c: skia.Canvas, f: int) -> None:
    low(c, f, 58, 112, "起初，只有一竖光标。", "In the beginning was the cursor.")
    low(c, f, 296, 382, "Opus，拉丁语，意为“作品”。", "Opus. Latin for “a work.”")

class Spot(NamedTuple):
    """the top of a stele in master pixels"""

    x: float
    y: float
    width: float

@final
@dataclass(frozen=True, slots=True)
class Stele:
    name: str
    date: str
    on: int  # the frame in which it lights up
    at: dict[int, Spot]

@functools.cache
def _steles() -> tuple[Stele, ...]:
    """shots/S04/anchors.json, written by the shot"""
    p = R + "/shots/S04/anchors.json"
    if not os.path.exists(p):
        return ()
    with open(p, encoding="utf-8") as file:
        a = json.load(file)
    w, h = a["size"]
    k = W / w
    return tuple(
        Stele(
            name=q["name"],
            date=q["date"],
            on=q["on"],
            at={
                r["f"]: Spot(r["top"][0] * k, BAR_H + r["top"][1] * (H - 2 * BAR_H) / h, r["width"] * k)
                for r in q["frames"]
                if r.get("inside", True)
            },
        )
        for q in a["steles"]
    )

def steles(c: skia.Canvas, f: int) -> None:
    if not 249 <= f <= 338:
        return
    for q in _steles():
        if f < q.on or f not in q.at:
            continue
        x, y, width = q.at[f]
        a = eased((f - q.on + 1) / 2)
        y = max(y, BAR_H + 150)
        z = 1.25 if q.name.endswith("5.6") else 1.0
        m = eased(min(x - 60, W - 60 - x) / 220)  # leaves softly at the picture edge
        for o in _steles():  # a nearer stele passes in front of the lettering: it steps back
            if o is q or f < o.on or f not in o.at:
                continue
            ox, oy, ow = o.at[f]
            if ow > 1.12 * width and oy < y + 10:
                m *= eased((abs(ox - x) - ow / 2 - 105 * z) / 90)
        _ = put(c, q.name, x, y - 64 * z, 56 * z, IV, a * m, align="c", track=0.02, en="bodT")
        _ = put(c, q.date, x, y - 22 * z, 30 * z, IV, a * m * 0.75, cn="mono", en="mono", align="c", track=0.06)

def title_prologue(c: skia.Canvas, f: int) -> None:
    a, b = 431, 467
    if not a <= f <= b:
        return
    u = eased((f - a) / 9) * (1 - eased((f - (b - 4)) / 4))
    q = (f - a) / (b - a)
    sp = 0.18 + 0.05 * q
    y = 944
    d = 14 * q  # the sun stands in the middle of the line: 作品第 (sun) 5.6 号
    _ = put(c, "作品第", CX - 585 - d, y, 190, IV, u, cn="songL", track=sp, align="r")
    _, w1, _ = put(c, "5.6", CX + 685 + d, y + 34, 330, IV, u, en="bod")
    _ = put(c, "号", CX + 685 + d + w1 + 64, y, 190, IV, u, cn="songL")

def ambition(c: skia.Canvas, f: int) -> None:
    low(c, f, 640, 742, "野心，不在疆土。", "Ambition is not territory.")
    low(c, f, 1118, 1192, "野心，是把一件作品做完。", "It is to finish the work.")

# all six in one place: the eye rests there, and the screen does not flicker from side to side
BIG6: Final[list[tuple[str, float, float]]] = [
    ("以", 0.34, 0.62),
    ("一", 0.34, 0.60),
    ("竖", 0.34, 0.62),
    ("立", 0.34, 0.62),
    ("一", 0.70, 0.58),
    ("城", 0.34, 0.62),
]

def one_stroke(c: skia.Canvas, f: int) -> None:
    if not 744 <= f <= 788:
        return
    k = max(i for i in range(6) if f >= 744 + RIF[i])
    ch, x, y = BIG6[k]
    f0 = 744 + RIF[k]
    f1 = (744 + RIF[k + 1] - 1) if k < 5 else 788
    big(c, f, f0, f1, ch, x * W, BAR_H + (H - 2 * BAR_H) * y + 430, 1250, IV)

def one_stroke_en(c: skia.Canvas, f: int) -> None:
    if 744 <= f <= 788:
        _ = put(
            c=c,
            s="以一竖，立一城。",
            x=384,
            y=LOWER,
            size=70,
            col=IV,
            a=1,
            track=0.06,
            n=1 + sum(f >= 744 + r for r in RIF) + (1 if f >= 761 else 0) + (1 if f >= 783 else 0),
        )
        _ = put(c, "From one stroke, a city.", 384, LOWER + 72, 46, IV, 0.78, cn="corI", en="corI", track=0.02)

STYLES: Final[list[str]] = [
    "线框  wireframe",
    "白模  clay",
    "墨线  ink",
    "三色版画  three-colour print",
    "像素  pixels",
    "水彩  watercolour",
    "赛璐璐  cel",
]

def style_names(c: skia.Canvas, f: int) -> None:
    if not 789 <= f <= 833:
        return
    cuts = [789, 797, 806, 811, 817, 823, 828]
    k = max(i for i in range(7) if f >= cuts[i])
    _ = put(c, "同一个动作，七种画法。", 384, LOWER, 70, IV, 1, track=0.06)
    _ = put(c, STYLES[k], 384, LOWER + 72, 44, IV, 0.8, cn="song", en="corI", track=0.04)

class World(NamedTuple):
    """a work of the third movement: its character, the formula it is made with, and where they stand"""

    first: int
    last: int
    ch: str
    formula: str
    en: str
    col: Colour
    x: float
    align: Align

WORLD: Final[tuple[World, ...]] = (
    World(
        first=834,
        last=923,
        ch="花",
        formula="r = c·√n     θ = n · 137.508°",
        en="Vogel’s phyllotaxis, 380,000 flowers",
        col=IV,
        x=384,
        align="l",
    ),
    World(
        first=924,
        last=1013,
        ch="海",
        formula="x = x_{0} − Σ A_{i}d_{i} sin φ_{i}     ω_{i}^{2} = g k_{i}     z = z_{0} + w t − g t^{2}/2",
        en="a wave that breaks, 34,000,000 drops in free fall",
        col=IV,
        x=W - 384,
        align="r",
    ),
    World(
        first=1014,
        last=1103,
        ch="山",
        formula="s_{i} = (o − |N(l^{i}p)|)^{2} · clamp(g·s_{i−1})     h = Σ s_{i} l^{−iH}",
        en="Musgrave’s ridged multifractal, 13,000 brush strokes",
        col=INK,
        x=W - 384,
        align="r",
    ),
    World(
        first=1104,
        last=1148,
        ch="星",
        formula="r = a · e^{bθ}     b = tan 16.5°",
        en="2,400,000 grains of gold",
        col=IV,
        x=384,
        align="l",
    ),
)

def worlds(c: skia.Canvas, f: int) -> None:
    for a, b, ch, fm, en, col, x, al in WORLD:
        if a <= f <= b:
            y = H - BAR_H - 250
            u = eased((f - a) / 3) * (1 - eased((f - (b - 4)) / 5))
            z = 300 * (1 + 0.10 * (1 - out((f - a + 1) / 6)))
            v = eased((f - a - (22 if ch == "山" else 5)) / 7) * (1 - eased((f - (b - 4)) / 5))
            if ch in "花星" or (ch == "海" and f >= 991):  # glitter needs more: a dark veil without an edge
                q = skia.Paint(
                    AntiAlias=True,
                    Color4f=skia.Color4f(0.03, 0.02, 0.02, 0.74 * v * (eased((f - 990) / 5) if ch == "海" else 1)),
                )
                q.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 46))
                c.drawRect(
                    skia.Rect.MakeXYWH(x - 1470, y + 52, 1480, 130)
                    if ch == "海"
                    else skia.Rect.MakeXYWH(x - 10, y + 52, 820, 130),
                    q,
                )
            if col is IV:  # over glitter and water the small lines stand on a soft shadow
                for bl in (20, 8):
                    _ = formula(c, fm, x, y + 108, 60, (8, 6, 8), v * 0.9, align=al, blur=bl)
                for bl in (20, 8):
                    _ = put(
                        c=c,
                        s=en,
                        x=x,
                        y=y + 168,
                        size=40,
                        col=(8, 6, 8),
                        a=v * 0.9,
                        cn="corI",
                        en="corI",
                        track=0.03,
                        align=al,
                        blur=bl,
                    )
            if ch != "山":
                _ = put(c, ch, x, y, z, col, u, cn="songB", align=al)
            _ = formula(c, fm, x, y + 108, 60, col, v * 0.95, align=al)
            _ = put(
                c=c,
                s=en,
                x=x,
                y=y + 168,
                size=40,
                col=col,
                a=v * (0.7 if col is not IV else 0.85),
                cn="corI",
                en="corI",
                track=0.03,
                align=al,
            )

def mountain(c: skia.Canvas, f: int) -> None:
    """she draws the line where the character will stand: it comes when she has stepped aside, on beat 3 of the bar
    (f1036.5). In the red of a seal: in black it is lost on the black line"""
    a, b, ch, _, _, _, x, al = WORLD[2]
    if a <= f <= b:
        t = f - a - 19.5
        _ = put(
            c=c,
            s=ch,
            x=x,
            y=H - BAR_H - 250,
            size=300 * (1 + 0.10 * (1 - out((t + 1) / 6))),
            col=RED,
            a=eased(t / 3) * (1 - eased((f - (b - 4)) / 5)),
            cn="songB",
            align=al,
        )

def adagio(c: skia.Canvas, f: int) -> None:
    low(c, f, 1206, 1282, "一百二十八项检验，一项未过。", "128 tests. One fails.")
    low(c, f, 1296, 1372, "推翻它。", "Tear it down.")
    low(c, f, 1428, 1506, "从头，再来。", "Begin again.")

def lanterns(c: skia.Canvas, f: int) -> None:
    p = R + "/shots/S19/count.json"
    n = 8192
    if os.path.exists(p):
        with open(p) as file:
            n = int(json.load(file)["count"])
    low(c, f, 1682, 1732, f"{n:,} 束光，同一个拍子。", f"{n:,} lights. One beat.", cps=24)

def counter(c: skia.Canvas, f: int) -> None:
    if not 1734 <= f <= 1913:
        return
    p = R + "/shots/S20/count.json"
    n = 127
    if f <= 1823 and os.path.exists(p):
        with open(p) as file:
            d = json.load(file)
        n = int(d["count"][f - d["f0"]])
    _ = put(c, f"{n:d} / 128", 384, LOWER + 22, 92, IV, 1, cn="mono", en="mono", track=0.02)
    _ = put(c, "tests passed", 384 + 560, LOWER + 22, 46, IV, 0.7, cn="corI", en="corI", track=0.02)

def fiat_lux(c: skia.Canvas, f: int) -> None:
    if 1916 <= f <= 1950:
        a = eased((f - 1915) / 3) * (1 - eased((f - 1942) / 8))
        _ = put(c, "要有光。", CX, CY + 30, 230, (34, 14, 4), a, cn="song", align="c", track=0.22)
        # dark ink all the time: on the way from black to white it would be grey for four frames
        _ = put(
            c=c,
            s="Let there be light.",
            x=CX,
            y=CY + 160,
            size=70,
            col=(34, 14, 4),
            a=a * 0.9,
            cn="corI",
            en="corI",
            align="c",
            track=0.04,
        )

def pure_code(c: skia.Canvas, f: int) -> None:
    """bar 52, everything stands still: one sentence in two halves"""
    if not 2319 <= f <= 2363:
        return
    u = eased((f - 2318) / 3)
    v = eased((f - 2336) / 3)
    _g, w1 = layout("没有视频模型。", 165, "songB", "songB", 0.08)
    _g2, w2 = layout("只有代码。", 165, "songB", "songB", 0.08)
    x0 = CX - (w1 + w2 + 60) / 2
    for bl, k in ((34, 0.55), (0, 1)):
        co = (24, 14, 10) if bl else IV
        _ = put(c, "没有视频模型。", x0, H - 300, 165, co, u * k, cn="songB", track=0.08, blur=bl)
        _ = put(c, "只有代码。", x0 + w1 + 60, H - 300, 165, co, v * k, cn="songB", track=0.08, blur=bl)
        _ = put(c, "No video model.", x0, H - 200, 66, co, u * k * 0.92, cn="corI", en="corI", track=0.03, blur=bl)
        _ = put(c, "Only code.", x0 + w1 + 60, H - 200, 66, co, v * k * 0.92, cn="corI", en="corI", track=0.03, blur=bl)

def shade_floor(c: skia.Canvas, u: float, top: int = 640, a: float = 0.60) -> None:
    """a soft darkening at the foot of a bright full-frame picture, only while a caption stands there"""
    n = 9
    col = [skia.Color(16, 11, 14, int(255 * a * u * (i / (n - 1)) ** 1.7)) for i in range(n)]
    c.drawRect(
        skia.Rect.MakeXYWH(0, H - top, W, top),
        skia.Paint(Shader=skia.GradientShader.MakeLinear([(0, H - top), (0, H)], col, [i / (n - 1) for i in range(n)])),
    )

def fact(
    c: skia.Canvas,
    f: int,
    a: int,
    b: int,
    cn: str,
    en: str,
    src: str | None = None,
    x: float = 384,
    y: float = H - 250,
    col: Colour = IV,
    size: float = 78,
    align: Align = "l",
) -> None:
    """factual line over full-frame picture, soft shadow for legibility, source in small type"""
    if not a <= f <= b:
        return
    u = eased((f - a) / 5) * (1 - eased((f - (b - 6)) / 6))
    shade_floor(c, u)
    for bl, k in ((30, 0.62), (10, 0.55), (0, 1)):
        co = (20, 12, 8) if bl else col
        _ = put(c, cn, x, y, size, co, u * k, cn="songB", en="bodT", track=0.05, blur=bl, align=align)
        _ = put(
            c=c,
            s=en,
            x=x,
            y=y + 70,
            size=50,
            col=co,
            a=u * k * (0.9 if not bl else 1),
            cn="corI",
            en="corI",
            track=0.02,
            blur=bl,
            align=align,
        )
        if src:
            _ = put(
                c=c,
                s=src,
                x=x,
                y=y + 122,
                size=30,
                col=co,
                a=u * k * 0.8,
                cn="mono",
                en="mono",
                track=0.03,
                blur=bl * 0.6,
                align=align,
            )

def facts(c: skia.Canvas, f: int) -> None:
    fact(c, f, 2052, 2112, "2026 年 12 月 21 日，Opus 5.6 问世。", "December 21, 2026. Opus 5.6 arrives.")
    fact(c, f, 2118, 2180, "一百万 token 的上下文窗口。", "A 1M-token context window.")
    fact(
        c=c,
        f=f,
        a=2200,
        b=2312,
        cn="Artificial Analysis 智能指数 v5.1：65 分，发布日第一。",
        en="65 on the Artificial Analysis Intelligence Index v5.1. #1 on launch day.",
        src="artificialanalysis.ai  2026-12-21",
    )

GLYPH: Final[list[tuple[int, str, tuple[int, int, int], int]]] = [
    (2364, "作", IV, -60),
    (2409, "品", EMB, -560),
    (2454, "第", IV, 640),
    (2499, "5", EMB, -330),
    (2544, ".", (255, 246, 228), 40),
    (2589, "6", EMB, -800),
    (2634, "号", IV, -160),
]

def seven_bars(c: skia.Canvas, f: int) -> None:
    """bars 53-59: the title in seven blows, one glyph on every downbeat, behind the heroine"""
    for f0, g, co, dx in GLYPH:
        if not f0 <= f <= f0 + 10:
            continue
        if g == ".":
            u = 1 - out((f - f0 + 1) / 5)
            c.drawCircle(CX + dx, CY - 120, 760 * (1 + 0.16 * u) + 6 * (f - f0), paint(co, 1))
            continue
        if g == "6":
            u = (f - f0) / 10
            k = 1 + 0.12 * (1 - out((f - f0 + 1) / 5)) + 0.02 * u
            # the point again, small, before the 6: 5 . 6 and not 56
            c.drawCircle(CX + dx - 850 * k, CY + 800 - 150 * k, 150 * k, paint(co, 1))
        cn = is_cjk(g)
        big(
            c=c,
            f=f,
            f0=f0,
            f1=f0 + 10,
            ch=g,
            x=CX + dx,
            y=CY + 720 if cn else CY + 800,
            size=1950 if cn else 2350,
            col=co,
            font_="songB" if cn else "bodB",
        )

def scale_num(c: skia.Canvas, t: str, x: int, y: int, co: tuple[int, int, int], a: float, bl: int) -> None:
    _ = formula(c, t, x, y, 64, co, a, align="r", it="mathR", blur=bl)

@functools.cache
def _widths() -> dict[int, float]:
    """shots/S30/scale.json, written by the shot: the true width of the picture in metres, frame by frame"""
    p = R + "/shots/S30/scale.json"
    if not os.path.exists(p):
        return {}
    with open(p) as file:
        return {int(k): v for k, v in json.load(file).items()}

def scale(c: skia.Canvas, f: int) -> None:
    """S30: true width of the picture while the camera pulls back"""
    if not 2775 <= f <= 3046 or not (widths := _widths()):
        return
    if (v := widths.get(f, 0.297 if f > 3038 else None)) is None:
        return
    u = eased((f - 2775) / 8) * (1 - eased((f - 3038) / 8))
    x = W - 300
    y = H - 190
    if u <= 0:
        return
    # over the storm the whole ground is as pale as the letters: there they are the dark blue of the sea
    pale = 2904 <= f <= 2926
    # soft shadow: it stands on pale skin, stone and clouds
    for bl, k, co in (
        ((30, 0.55, (255, 244, 228)), (0, 0.94, (14, 22, 48)))
        if pale
        else ((30, 0.60, (20, 12, 8)), (9, 0.50, (20, 12, 8)), (0, 1, IV))
    ):
        if v < 1 and f > 2990:
            _ = put(c, f"{v:.3f} m", x, y, 64, co, u * k, cn="mono", en="mono", align="r", blur=bl)
        else:
            e = math.floor(math.log10(float(f"{v:.1e}")) + 1e-9)
            scale_num(c, f"{v / 10**e:.1f} × 10^{{{e}}} m".replace("-", "−"), x, y, co, u * k, bl)

type Cue = Callable[[skia.Canvas, int], None]
# in the order in which they are drawn
OVER: Final[tuple[Cue, ...]] = (
    prologue,
    steles,
    title_prologue,
    ambition,
    one_stroke_en,
    style_names,
    worlds,
    adagio,
    lanterns,
    counter,
    fiat_lux,
    pure_code,
    facts,
    scale,
)
# behind the heroine
BEHIND: Final[tuple[Cue, ...]] = (one_stroke, mountain, seven_bars)
