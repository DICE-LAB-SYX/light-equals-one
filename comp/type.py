from __future__ import annotations

import functools
import re
from typing import Final, Literal, NamedTuple

from common.drawing import skia
from common.kinds import U8
from common.paths import ROOT

import numpy as np

type Colour = tuple[int, int, int]
type Align = Literal["l", "c", "r"]

R: Final[str] = ROOT
W: Final[int] = 3840
H: Final[int] = 2160
BAR_H: Final[float] = (H - W / 2.39) / 2
LOWER: Final[float] = H - BAR_H * 0.60  # baseline inside the lower black bar
F: Final[dict[str, str]] = {
    k: R + "/comp/fonts/" + v
    for k, v in {
        "song": "Song-500.ttf",
        "songL": "Song-200.ttf",
        "songB": "Song-900.ttf",
        "bod": "Bodoni-400.ttf",
        "bodB": "Bodoni-700.ttf",
        "bodI": "Bodoni-It400.ttf",
        "bodT": "BodoniText-500.ttf",
        "corI": "Corm-It500.ttf",
        "cor": "Corm-600.ttf",
        "mono": "IBMPlexMono-Regular.ttf",
        "monoM": "IBMPlexMono-Medium.ttf",
        "cond": "BarlowCondensed-SemiBold.ttf",
        "math": "StixI.ttf",
        "mathR": "Stix.ttf",
    }.items()
}
IV: Final[Colour] = (250, 244, 234)
CLAY: Final[Colour] = (217, 119, 87)
EMB: Final[Colour] = (224, 90, 36)
GOLD: Final[Colour] = (232, 190, 124)
INK: Final[Colour] = (24, 17, 15)
RED: Final[Colour] = (206, 58, 32)

class Glyph(NamedTuple):
    text: str
    font: skia.Font
    x: float
    advance: float

class Line(NamedTuple):
    """a line as it was set"""

    x: float
    width: float
    glyphs: list[Glyph]

@functools.cache
def tf(n: str) -> skia.Typeface:
    if (face := skia.Typeface.MakeFromFile(F[n])) is None:
        raise FileNotFoundError(F[n])
    return face

def font(n: str, size: float) -> skia.Font:
    f = skia.Font(tf(n), size)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    f.setSubpixel(True)
    f.setHinting(skia.FontHinting.kNone)
    return f

def paint(c: Colour, a: float = 1.0, blur: float = 0, stroke: float = 0) -> skia.Paint:
    p = skia.Paint(AntiAlias=True, Color=skia.Color(*c, int(max(0, min(1, a)) * 255)))
    if blur:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    if stroke:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke)
    return p

def is_cjk(ch: str) -> bool:
    return ord(ch) > 0x2E7F

def _has(n: str, ch: str) -> bool:
    return tf(n).unicharToGlyph(ord(ch)) != 0

def _shift(align: Align, w: float) -> float:
    """how far a line of width w starts to the left of its place"""
    return w if align == "r" else w / 2 if align == "c" else 0

def runs(s: str, cn: str, en: str) -> list[tuple[str, str]]:
    """split into (text,fontname) runs so Latin inside Chinese uses the Latin face"""
    out: list[tuple[str, str]] = []
    for ch in s:
        n = cn if is_cjk(ch) else en
        if not _has(n, ch):
            n = next((q for q in ("math", "mathR", "song") if _has(q, ch)), n)
        if out and out[-1][1] == n:
            out[-1] = (out[-1][0] + ch, n)
        else:
            out.append((ch, n))
    return out

def layout(
    s: str, size: float, cn: str = "song", en: str = "bod", track: float = 0.0, en_scale: float = 1.0
) -> tuple[list[Glyph], float]:
    """-> the glyphs from x=0 on, total width. track in em."""
    x = 0.0
    g: list[Glyph] = []
    for t, n in runs(s, cn, en):
        f = font(n, size * (en_scale if n == en and cn != en else 1))
        for ch in t:
            w = f.measureText(ch)
            g.append(Glyph(ch, f, x, w))
            x += w + track * size
    return g, (x - track * size if g else 0)

def put(
    c: skia.Canvas,
    s: str,
    x: float,
    y: float,
    size: float,
    col: Colour = IV,
    a: float = 1.0,
    cn: str = "song",
    en: str = "bod",
    track: float = 0.0,
    align: Align = "l",
    en_scale: float = 1.0,
    blur: float = 0,
    n: int | None = None,
    stroke: float = 0,
) -> Line:
    """n: only the first n glyphs"""
    g, w = layout(s, size, cn, en, track, en_scale)
    x0 = x - _shift(align, w)
    for q in g[:n]:
        c.drawString(q.text, x0 + q.x, y, q.font, paint(col, a, blur, stroke))
    return Line(x0, w, g)

def formula(
    c: skia.Canvas,
    s: str,
    x: float,
    y: float,
    size: float,
    col: Colour = IV,
    a: float = 1.0,
    align: Align = "l",
    it: str = "math",
    track: float = 0.01,
    blur: float = 0,
) -> float:
    """small maths setter: _{..} subscript, ^{..} superscript; letters italic, digits and operators upright"""
    items: list[tuple[Glyph, float]] = []
    w = 0.0
    for m in re.finditer(r"[_^]\{[^}]*\}|[^_^]", s):
        t = m[0]
        sub = t[0] if t[0] in "_^" and len(t) > 1 else ""
        z = size * (0.62 if sub else 1)
        dy = size * (0.20 if sub == "_" else -0.36 if sub == "^" else 0)
        for ch in t[2:-1] if sub else t:
            n = it if (ch.isalpha() and ord(ch) < 0x2E7F) else "mathR"
            if not _has(n, ch):
                n = next((q for q in ("mathR", "math", "song") if _has(q, ch)), n)
            f = font(n, z)
            adv = f.measureText(ch)
            items.append((Glyph(ch, f, w, adv), dy))
            w += adv + track * size
    x0 = x - _shift(align, w)
    for q, dy in items:
        c.drawString(q.text, x0 + q.x, y + dy, q.font, paint(col, a, blur))
    return w

def eased(u: float) -> float:
    u = max(0, min(1, u))
    return u * u * (3 - 2 * u)

def out(u: float) -> float:
    u = max(0, min(1, u))
    return 1 - (1 - u) ** 4

def blink(f: float, period: int = 22) -> float:
    return 1.0 if (f % period) < period * 0.55 else 0.0

def written(
    c: skia.Canvas,
    f: int,
    f0: int,
    f1: int,
    s: str,
    x: float,
    y: float,
    size: float,
    col: Colour = IV,
    sub: str | None = None,
    subsize: float | None = None,
    cn: str = "song",
    en: str = "bodT",
    track: float = 0.06,
    cps: int = 16,
    align: Align = "l",
    outf: int = 7,
    subfont: str = "corI",
    gap: float = 1.0,
) -> None:
    """The cursor writes a line; the translation fades in below; both leave quickly."""
    if f < f0 or f > f1:
        return
    g, w = layout(s, size, cn, en, track)
    x0 = x - _shift(align, w)
    t = f - f0
    per = 24 / cps
    k = min(len(g), int(t / per))
    a = 1 - eased((f - (f1 - outf)) / outf) if outf else 1.0
    for i, q in enumerate(g[:k]):
        age = t - i * per
        c.drawString(q.text, x0 + q.x, y, q.font, paint(col, a * eased(age / 3), blur=max(0, (3 - age) * 2.0)))
    done = len(g) * per
    cx = x0 + (g[k].x if k < len(g) else w + size * 0.18)
    on = 1.0 if t < done + 4 else blink(t - done, 16) * (1 - eased((t - done - 34) / 4))
    cursor = skia.Rect.MakeXYWH(cx - size * 0.02, y - size * 0.92, max(3, size * 0.05), size * 1.18)
    c.drawRect(cursor, paint(col, a * on))
    if sub:
        z = subsize or size * 0.62
        sa = a * eased((t - done * 0.45) / 8)
        _ = put(
            c=c,
            s=sub,
            x=x0 if align == "l" else x,
            y=y + size * gap + z * 0.42,
            size=z,
            col=col,
            a=sa * 0.78,
            cn=subfont,
            en=subfont,
            track=0.02,
            align=align,
        )

def surface() -> skia.Surface:
    if (sf := skia.Surface.MakeRasterN32Premul(W, H)) is None:
        raise MemoryError(f"no picture of {W} x {H}")
    return sf

def grab(sf: skia.Surface) -> U8:
    buf = np.empty((H, W, 4), np.uint8)
    info = skia.ImageInfo.Make(W, H, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType)
    _ = sf.makeImageSnapshot().readPixels(info, buf, W * 4, 0, 0)
    return buf

def hud(c: skia.Canvas, f: int) -> None:
    """True frame counter in the lower bar while the frame is letterboxed."""
    if f < 24 or f > 1998 or f == 1914:
        return
    b = (f - 24) / 45
    bar = int(b) + 1
    beat = int((b % 1) * 4) + 1
    s = (f + 0.5) / 24  # time of the middle of the frame: frame 134 reads 00:05.60
    a = 1.0 if 133 <= f <= 137 else 0.34  # 00:05.60, her eye opens
    _ = put(
        c=c,
        s=f"{int(s // 60):02d}:{s % 60:05.2f}",
        x=W - 384,
        y=LOWER + 6,
        size=34,
        col=IV,
        a=a,
        cn="mono",
        en="mono",
        align="r",
        track=0.04,
    )
    _ = put(
        c=c,
        s=f"{f:04d} / 3218    {bar:02d}.{beat}",
        x=W - 384,
        y=LOWER + 54,
        size=26,
        col=IV,
        a=a * 0.75,
        cn="mono",
        en="mono",
        align="r",
        track=0.06,
    )

def big(
    c: skia.Canvas,
    f: int,
    f0: int,
    f1: int,
    ch: str,
    x: float,
    y: float,
    size: float,
    col: Colour = IV,
    font_: str = "songB",
    dx: float = 0,
    scale0: float = 1.12,
    a: float = 1.0,
) -> None:
    if not f0 <= f <= f1:
        return
    u = (f - f0) / max(1, f1 - f0)
    z = size * (1 + (scale0 - 1) * (1 - out((f - f0 + 1) / 5)) + 0.02 * u)
    _ = put(c, ch, x + dx * u, y + (z - size) * 0.36, z, col, a, cn=font_, en="bodB", align="c")
