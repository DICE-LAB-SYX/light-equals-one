from __future__ import annotations

from collections.abc import Mapping
import functools
import math
import os
import re
import threading
from types import TracebackType
from typing import Final, Literal, NamedTuple, Protocol, cast, final

from blender.shots import finale
from blender.shots.finale import cl, ss
from common.drawing import skia
from common.kinds import F64
from common.paths import ROOT
from common.untyped import module
from comp import film
from comp.options import Finish
from comp.type import Align, Colour, F, H, W, font, is_cjk, layout, paint, put

from PIL import Image
import cv2
import numpy as np

R: Final[str] = ROOT
INK: Final[Colour] = (22, 15, 13)
VERM: Final[Colour] = (196, 58, 30)
IV: Final[Colour] = (250, 240, 224)

type Point = tuple[float, float]
# one pull of the pen: the contour it fills (None: all of them) and its path
type Pull[P] = tuple[int | None, P]

# ------------------------------------------------------------------ glyphs of the title as single strokes
# what fontTools says about a glyph: ("curveTo", its points), the last point of a "qCurveTo" may be None
type Step = tuple[str, tuple[Point | None, ...]]

class _Pen(Protocol):
    value: list[Step]

class _Glyph(Protocol):
    def draw(self, pen: _Pen) -> None: ...

class _Head(Protocol):
    unitsPerEm: int

class _Font(Protocol):
    def __getitem__(self, tag: Literal["head"]) -> _Head: ...
    def getBestCmap(self) -> dict[int, str] | None: ...
    def getGlyphSet(self) -> Mapping[str, _Glyph]: ...

class _Fonts(Protocol):
    def TTFont(self, file: str) -> _Font: ...

class _Pens(Protocol):
    def DecomposingRecordingPen(self, glyphSet: Mapping[str, _Glyph]) -> _Pen: ...

@functools.cache
def _font_file(path: str) -> _Font:
    return cast(_Fonts, module("fontTools.ttLib")).TTFont(path)

def _contours(fontfile: str, ch: str) -> list[skia.Path]:
    f = _font_file(fontfile)
    if (names := f.getBestCmap()) is None:
        raise ValueError(f"{fontfile} does not know its characters")
    gs = f.getGlyphSet()
    rp = cast(_Pens, module("fontTools.pens.recordingPen")).DecomposingRecordingPen(gs)
    gs[names[ord(ch)]].draw(rp)
    u = f["head"].unitsPerEm
    out: list[skia.Path] = []
    p = skia.Path()
    for o, a in rp.value:
        q = [(at[0] / u, at[1] / u) for at in a if at is not None]
        if o == "moveTo":
            p = skia.Path()
            _ = p.moveTo(*q[0])
        elif o == "lineTo":
            _ = p.lineTo(*q[0])
        elif o == "curveTo":
            _ = p.cubicTo(*q[0], *q[1], *q[2])
        elif o == "qCurveTo":
            for i in range(len(q) - 1):
                e = q[i + 1] if i == len(q) - 2 else ((q[i][0] + q[i + 1][0]) / 2, (q[i][1] + q[i + 1][1]) / 2)
                _ = p.quadTo(*q[i], *e)
        elif o == "closePath":
            _ = p.close()
            out.append(p)
    return out

# stroke order; every stroke = [(contour, pen path in 1/1000 em), ...]
STROKES: Final[dict[str, list[list[Pull[list[Point]]]]]] = {
    "作": [
        [(6, [(345, 832), (290, 690), (200, 540), (110, 415), (38, 328)])],
        [(5, [(226, 575), (226, -75)])],
        [(3, [(548, 832), (490, 670), (410, 520), (300, 384)])],
        [(4, [(461, 626), (962, 626)])],
        [(2, [(600, 640), (600, -75)])],
        [(0, [(590, 418), (934, 418)])],
        [(1, [(590, 204), (940, 204)])],
    ],
    "品": [
        [(0, [(284, 805), (284, 412)])],
        [(0, [(284, 778), (722, 778)]), (1, [(738, 814), (712, 414)])],
        [(2, [(276, 500), (724, 500)])],
        [(3, [(122, 364), (122, -70)])],
        [(3, [(122, 338), (414, 338)]), (4, [(424, 372), (396, -52)])],
        [(5, [(116, 30), (414, 30)])],
        [(6, [(590, 364), (590, -74)])],
        [(6, [(590, 338), (896, 338)]), (7, [(900, 372), (872, -60)])],
        [(8, [(580, 30), (886, 30)])],
    ],
    "第": [
        [(5, [(258, 838), (190, 700), (110, 590), (42, 522)])],
        [(1, [(172, 705), (520, 705)])],
        [(4, [(258, 704), (330, 640), (352, 565)])],
        [(3, [(640, 838), (580, 690), (478, 560)])],
        [(0, [(565, 705), (960, 705)])],
        [(2, [(660, 706), (735, 640), (757, 572)])],
        [(12, [(128, 522), (816, 522)]), (13, [(822, 566), (796, 304)])],
        [(10, [(202, 373), (816, 373)])],
        [
            (6, [(214, 416), (150, 190)]),
            (9, [(166, 221), (868, 221)]),
            (11, [(884, 266), (862, 110), (810, 0), (720, -24), (630, 30)]),
        ],
        [(8, [(500, 538), (500, -72)])],
        [(7, [(512, 236), (400, 130), (230, 30), (42, -56)])],
    ],
    "号": [
        [(5, [(246, 812), (246, 470)])],
        [(5, [(246, 786), (768, 786)]), (4, [(780, 820), (750, 484)])],
        [(6, [(244, 546), (766, 546)])],
        [(3, [(48, 425), (956, 425)])],
        [
            (0, [(334, 408), (240, 200)]),
            (2, [(254, 233), (798, 233)]),
            (1, [(812, 282), (780, 100), (720, -30), (620, -66), (462, 2)]),
        ],
    ],
}

def _d(ox: int, ps: list[Point]) -> list[Point]:
    return [((x - ox) / 0.9, (760 - y) / 0.9) for x, y in ps]

DIG: Final[dict[str, list[list[Point]]]] = {
    "5": [
        _d(80, [(141, 92), (141, 418)]),
        _d(
            ox=80,
            ps=[
                (141, 418),
                (200, 362),
                (300, 340),
                (400, 365),
                (466, 440),
                (478, 550),
                (462, 650),
                (410, 725),
                (340, 764),
                (275, 768),
                (200, 745),
                (130, 690),
                (108, 640),
                (158, 638),
            ],
        ),
        _d(80, [(141, 125), (471, 125), (471, 34)]),
    ],
    ".": [_d(560, [(650, 712), (650, 716)])],
    "6": [
        _d(
            ox=1040,
            ps=[
                (1449, 77),
                (1330, 104),
                (1215, 200),
                (1140, 340),
                (1122, 480),
                (1140, 620),
                (1200, 735),
                (1300, 768),
                (1400, 735),
                (1470, 620),
                (1482, 530),
                (1460, 420),
                (1390, 345),
                (1310, 320),
                (1220, 355),
                (1182, 430),
                (1174, 482),
            ],
        )
    ],
}

def _firm(p: skia.Path, w: float) -> skia.Path:
    """the hairlines of Bodoni a touch stronger, so that they survive the compression"""
    q = skia.Paint(Style=skia.Paint.kStrokeAndFill_Style, StrokeWidth=w, StrokeJoin=skia.Paint.kMiter_Join)
    r = skia.Path()
    return r if q.getFillPath(p, r) and not r.isEmpty() else p

class Written(NamedTuple):
    """a glyph and the way it is written, in em"""

    paths: list[skia.Path]
    strokes: list[list[Pull[F64]]]

_g: dict[str, Written] = {}
# the font file is read lazily: four loader threads must not do that at the same time
_GL: Final[threading.RLock] = threading.RLock()

def glyph(ch: str) -> Written:
    with _GL:
        if ch not in _g:
            if is_cjk(ch):
                paths, strokes = _contours(F["songL"], ch), STROKES[ch]
            else:
                paths = [_firm(q, 0.0030) for q in _contours(F["bod"], ch)]
                strokes: list[list[Pull[list[Point]]]] = [[(None, p)] for p in DIG[ch]]
            _g[ch] = Written(paths, [[(k, np.array(p, float) / 1000) for k, p in s] for s in strokes])
        return _g[ch]

def _len(ps: F64) -> float:
    return float(np.hypot(*np.diff(ps, axis=0).T).sum())

def _part(ps: F64, u: float) -> F64:
    d: F64 = np.r_[0, np.cumsum(np.hypot(*np.diff(ps, axis=0).T))]
    ls = u * float(d[-1])
    k = int(np.searchsorted(d, ls))
    k = max(1, min(k, len(ps) - 1))
    q = (ls - d[k - 1]) / max(d[k] - d[k - 1], 1e-9)
    return np.concatenate([ps[:k], [ps[k - 1] + (ps[k] - ps[k - 1]) * min(1, q)]])

def _smooth(ps: F64) -> F64:
    if len(ps) < 3:
        return ps
    out: list[F64] = []
    for i in range(len(ps) - 1):
        a, b, c, d = ps[max(i - 1, 0)], ps[i], ps[i + 1], ps[min(i + 2, len(ps) - 1)]
        for u in np.linspace(0, 1, 8, endpoint=False):
            out.append(
                0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u**3)
            )
    return np.array([*out, ps[-1]])

def draw_glyph(
    c: skia.Canvas, ch: str, x: float, y: float, size: float, u: float, col: Colour = INK, a: float = 1.0
) -> Point | None:
    """u 0..1: how much of the character is written. -> position of the pen tip (mm) or None"""
    cs, strokes = glyph(ch)
    _ = c.save()
    c.translate(x, y)
    c.scale(size, size)
    tip: Point | None = None
    if u >= 1:
        for q in cs:
            c.drawPath(q, paint(col, a))
    elif u > 0:
        pen = paint(col, a)
        pen.setStyle(skia.Paint.kStroke_Style)
        pen.setStrokeWidth(0.105 if is_cjk(ch) else 0.165 if ch != "." else 0.3)
        pen.setStrokeCap(skia.Paint.kSquare_Cap if is_cjk(ch) else skia.Paint.kRound_Cap)
        pen.setStrokeJoin(skia.Paint.kRound_Join)
        whole = skia.Path()
        for q in cs:
            _ = whole.addPath(q)
        w = [0.30 + sum(_len(p) for _, p in s) for s in strokes]
        t: F64 = np.r_[0, np.cumsum(w)] / sum(w)
        lap = 0.10
        for s, t0, t1 in zip(strokes, t[:-1], t[1:], strict=True):
            v = cl((u - t0) / (t1 - t0 + lap * (t1 - t0)))
            if v <= 0:
                continue
            v = 1 - (1 - v) ** 1.7
            ls = [_len(p) for _, p in s]
            d = v * sum(ls)
            for (k, p), length in zip(s, ls, strict=True):
                if d <= 0:
                    break
                qs = _part(_smooth(p), cl(d / max(length, 1e-6)))
                d -= length
                pa = skia.Path()
                _ = pa.moveTo(float(qs[0][0]), float(qs[0][1]))
                for q in qs[1:]:
                    _ = pa.lineTo(float(q[0]), float(q[1]))
                _ = c.save()
                c.clipPath(whole if k is None else cs[k], skia.ClipOp.kIntersect, True)
                c.drawPath(pa, pen)
                c.restore()
                if v < 1:
                    tip = (x + qs[-1][0] * size, y + qs[-1][1] * size)
    c.restore()
    return tip

# ------------------------------------------------------------------ helpers on the sheet
def text(
    c: skia.Canvas,
    s: str,
    x: float,
    y: float,
    size: float,
    col: Colour = INK,
    a: float = 1.0,
    align: Align = "l",
    track: float = 0.0,
    cn: str = "song",
    en: str = "bodT",
    en_scale: float = 1.0,
    blur: float = 0,
    n: int | None = None,
) -> float:
    """y up, millimetres"""
    k = 1 / 20
    _ = c.save()
    c.translate(x, y)
    c.scale(k, -k)
    r = put(
        c=c,
        s=s,
        x=0,
        y=0,
        size=size / k,
        col=col,
        a=a,
        cn=cn,
        en=en,
        track=track,
        align=align,
        en_scale=en_scale,
        blur=blur / k if blur else 0,
        n=n,
    )
    c.restore()
    return r[1] * k

def width(s: str, size: float, cn: str = "song", en: str = "bodT", track: float = 0.0, en_scale: float = 1.0) -> float:
    return layout(s, size * 20, cn, en, track, en_scale)[1] / 20

@functools.cache
def grain() -> skia.Image:
    """uneven bite of the paper: takes a little ink away again"""
    g = np.random.default_rng(5)
    n = g.normal(0, 1, (1024, 1024)).astype("f4")
    n = cv2.GaussianBlur(n, (0, 0), 1.0) * 1.6 + cv2.GaussianBlur(n, (0, 0), 3.0) * 3.2
    a = np.clip(0.045 + 0.040 * n, 0, 0.16)
    b = np.zeros((1024, 1024, 4), "u1")
    b[..., 3] = (a * 255).astype("u1")
    return skia.Image.fromarray(b, colorType=skia.kRGBA_8888_ColorType)

def thump(f: int) -> F64:
    """the engine shakes the picture on the last hit (film.IMPACT[3084]); the lettering lies on the sheet, so it has
    to move with it: source pixel -> screen pixel"""
    p = Finish()
    film.auto(f, p)
    dx, dy, rt, z = p.dx, p.dy, p.rot, p.zoom
    if abs(dx) + abs(dy) + abs(rt) + abs(z - 1) < 1e-6:
        return np.eye(3)
    a = W / H
    c, s = math.cos(rt), math.sin(rt)
    us = np.array([[1 / W, 0, 0], [0, -1 / H, 1], [0, 0, 1.0]])
    a_all = np.array([[a, 0, a * (dx - 0.5)], [0, 1, dy - 0.5], [0, 0, 1.0]])
    qs = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    bs = np.array([[z / a, 0, 0.5], [0, z, 0.5], [0, 0, 1.0]])
    return np.linalg.inv(us) @ bs @ qs @ a_all @ us

@final
class InkLayer:
    """with InkLayer(c): everything printed inside lies in the sheet's perspective and in its texture; a: how much of
    it is seen, bite: how much the paper takes away again, f: the frame if it shakes with the picture"""

    def __init__(self, c: skia.Canvas, a: float = 1.0, bite: float = 1.0, f: int | None = None) -> None:
        self.c: skia.Canvas = c
        self.a: float = a
        self.bite: float = bite
        sheet = finale.homography(W, H)
        self.matrix: F64 = sheet if f is None else thump(f) @ sheet

    def __enter__(self) -> None:
        _ = self.c.saveLayer(None, skia.Paint(Alphaf=self.a))
        _ = self.c.save()
        m = skia.Matrix()
        _ = m.set9([float(v) for v in self.matrix.ravel()])
        self.c.concat(m)

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.c.restore()
        if self.bite:
            p = skia.Paint(BlendMode=skia.BlendMode.kDstOut, Alphaf=self.bite)
            p.setShader(grain().makeShader(skia.TileMode.kRepeat, skia.TileMode.kRepeat))
            self.c.drawPaint(p)
        self.c.restore()

def glow(c: skia.Canvas, x: float, y: float, r: float, col: Colour = (255, 226, 180), a: float = 1.0) -> None:
    p = skia.Paint(AntiAlias=True)
    p.setShader(
        skia.GradientShader.MakeRadial(
            center=skia.Point(float(x), float(y)),
            radius=float(r),
            colors=[skia.Color(*col, int(255 * a)), skia.Color(*col, int(90 * a)), skia.Color(*col, 0)],
            positions=[0, 0.28, 1],
        )
    )
    c.drawCircle(float(x), float(y), float(r), p)

# ------------------------------------------------------------------ title
def title(c: skia.Canvas, f: int) -> None:
    ls, _ = finale.title_layout()
    tips: list[Point] = []
    for (ch, x, size, y), (_g, t0, t1) in zip(ls, finale.GLYPH_T, strict=True):
        u = cl((f - t0 + 1) / (t1 - t0))
        if u > 0:
            tip = draw_glyph(c, ch, x, y, size, u)
            if tip and u < 1:
                tips.append(tip)
    for x, y in tips:
        glow(c, x, y, 5.2, a=0.85)
        glow(c, x, y, 1.5, (255, 250, 240), 1.0)
    if f >= finale.F32:  # the lock: signature and seal land together on the last hit
        t = f - finale.F32
        s = "Claude Opus 5.6"
        w = width(s, finale.SIG[2], track=0.10)
        x0 = finale.SIG[0] - (w + 4.6 + finale.SEAL[2]) / 2
        _ = text(c, s, x0, finale.SIG[1], finale.SIG[2], track=0.10)
        seal(c, x0 + w + 4.6 + finale.SEAL[2] / 2, finale.SIG[1] + 2.75, finale.SEAL[2], t)

def seal(c: skia.Canvas, x: float, y: float, s: float, t: int) -> None:
    """a square vermilion seal; what is carved into it is the film's one motif, the upright stroke"""
    k = 1 + 0.55 * math.exp(-t / 1.1) if t < 8 else 1.0
    g = np.random.default_rng(3)
    _ = c.save()
    c.translate(x, y)
    c.rotate(-2.2)
    c.scale(k, k)
    n = 56
    ps: list[Point] = []
    for i in range(n):
        u = 4 * i / n
        e = int(u)
        v = (u - e) * 2 - 1
        q = [(v, -1), (1, v), (-v, 1), (-1, -v)][e]
        r = 1 - 0.10 * max(0, abs(v) - 0.72) / 0.28
        ps.append((q[0] * s / 2 * r + g.normal(0, 0.045), q[1] * s / 2 * r + g.normal(0, 0.045)))
    p = skia.Path()
    _ = p.moveTo(*ps[0])
    for q in ps[1:]:
        _ = p.lineTo(*q)
    _ = p.close()
    b = skia.Path()
    h = s * 0.31
    w = s * 0.066
    _ = b.moveTo(-w, -h)
    _ = b.lineTo(w * 1.05, -h * 1.02)
    _ = b.lineTo(w * 0.92, h)
    _ = b.lineTo(-w * 1.08, h * 0.98)
    _ = b.close()
    fr = skia.Path()
    m = s * 0.405
    _ = fr.addRect(skia.Rect.MakeLTRB(-m, -m, m, m))
    _ = c.saveLayer()
    c.drawPath(p, paint(VERM, min(1, 0.35 + t * 0.4)))
    e = paint((0, 0, 0), 1)
    e.setBlendMode(skia.BlendMode.kDstOut)
    c.drawPath(b, e)
    e.setStyle(skia.Paint.kStroke_Style)
    e.setStrokeWidth(0.30)
    c.drawPath(fr, e)
    e = paint((0, 0, 0), 1)
    e.setBlendMode(skia.BlendMode.kDstOut)
    for i in range(150):
        q = g.uniform(-0.5, 0.5, 2) * s
        e.setAlphaf(float(g.uniform(0.15, 0.8)))
        c.drawCircle(float(q[0]), float(q[1]), float(g.gamma(1.4, 0.045)), e)  # missing paste
    c.restore()
    c.restore()

# ------------------------------------------------------------------ the small picture
# final -> ink -> clay -> wireframe -> source
PIC: Final[tuple[float, float, float, float]] = (-137.0, -46.4, -47.4, -8.9)  # left, bottom, right, top (2.39 : 1)
BEATS: Final[list[int]] = [3090, 3101, 3110, 3119, 3128]
STAGE: Final[list[str]] = ["final", "ink", "clay", "wire", "code"]
LABEL: Final[list[str]] = ["成片  final", "墨线  ink", "白模  clay", "线框  wireframe", "源代码  source"]

@functools.cache
def img(n: str) -> skia.Image | None:
    """a stage of the small picture as it was printed; None if it has not been made"""
    places = (f"{R}/shots/S32/pic_{n}.png", f"{R}/shots/_prev/END/work/pic_{n}.png")
    if not (p := next((q for q in places if os.path.exists(q)), None)):
        return None
    a = np.asarray(Image.open(p).convert("RGB")).astype("f4") / 255
    if n in ("ink", "wire"):  # printed on the slip: the white of the drawing is the slip itself
        hi = np.percentile(a.max(2), 92)
        r = np.clip(1 - a.min(2) / hi, 0, 1)
        al = np.clip((r - 0.05) / 0.62, 0, 1)
        co = np.clip((a - (1 - al[..., None]) * hi) / np.maximum(al[..., None], 1e-3), 0, 1)
        a = np.concatenate([co * al[..., None], al[..., None]], 2)
    else:
        a = np.concatenate([a, np.ones((*a.shape[:2], 1), "f4")], 2)
    return skia.Image.fromarray((a * 255 + 0.5).astype("u1").copy(), colorType=skia.kRGBA_8888_ColorType)

@functools.cache
def code_lines() -> list[str]:
    # the script of S07 as it was when the film was made: the page must not change when the script does
    with open(R + "/comp/filmed/S07.txt", encoding="utf-8") as file:
        lines = file.read().splitlines()
    return [q.rstrip().replace("\t", "    ") for q in lines if q.strip() and "sys.path" not in q]

KEYW: Final[set[str]] = {
    "def",
    "for",
    "in",
    "if",
    "else",
    "import",
    "from",
    "return",
    "lambda",
    "class",
    "while",
    "and",
    "or",
    "not",
    "with",
    "as",
    "True",
    "False",
    "None",
}

def draw_code(c: skia.Canvas, f: int, x0: float, y0: float, x1: float, y1: float) -> None:
    ls = code_lines()
    z = 2.05
    lh = 2.72
    ad = font("mono", z * 20).measureText("0") / 20
    n = int((x1 - x0 - 3) / ad)
    t = max(0, f - BEATS[4])
    sc = max(0, t - 9) ** 1.7 * 0.055
    k0 = int(sc)
    fr = sc - k0
    _ = c.save()
    c.clipRect(skia.Rect.MakeLTRB(x0, y0, x1, y1))
    for i in range(int((y1 - y0) / lh) + 3):
        j = k0 + i
        if j >= len(ls):
            break
        y = y1 - 3.0 - (i - fr) * lh
        s = ls[j][:n]
        x = x0 + 1.6
        cell = [0]
        for q in s:
            cell.append(cell[-1] + (2 if ord(q) > 0x2E7F else 1))
        m_ = sum(1 for q in cell[1:] if q <= n)
        s = s[:m_]  # a Chinese character takes two cells
        for m in re.finditer(r"(#.*$)|('[^']*'|\"[^\"]*\")|([A-Za-z_]\w*)|(\d+\.?\d*|\.\d+)|(\s+)|(.)", s):
            w = m.group(0)
            col = (
                (150, 132, 118)
                if m.group(1)
                else (176, 84, 40)
                if m.group(2)
                else (196, 58, 30)
                if m.group(3) and w in KEYW
                else (138, 96, 28)
                if m.group(4)
                else INK
            )
            if not m.group(5):
                _ = text(c, w, x + cell[m.start()] * ad, y, z, col, 0.95, cn="song", en="mono")
    c.restore()

CARD: Final[Colour] = (250, 233, 203)  # lighter slip of paper, already in the light of the lamp

def picture(c: skia.Canvas, f: int) -> None:
    """a slip of paper laid over the staves; the light of the cursor turns the picture back stage by stage"""
    if f < BEATS[0]:
        return
    x0, y0, x1, y1 = PIC
    o = finale.out((f - BEATS[0] + 1) / 7, 4)
    xm = (x0 + x1) / 2
    hw = (x1 - x0) / 2 * o
    k = max(i for i in range(5) if f >= BEATS[i])
    t = f - BEATS[k]
    wipe = 1.0 if k == 0 else ss(-1, 5, t)
    m = 2.6

    def stage(i: int) -> None:
        n = STAGE[i]
        if n == "code":
            draw_code(c, f, x0, y0, x1, y1)
            return
        q = img(n)
        if q is None:
            c.drawRect(skia.Rect.MakeLTRB(x0, y0, x1, y1), paint((40 + 40 * i, 40 + 40 * i, 40 + 40 * i)))
            return
        _ = c.save()
        c.translate(x0, y1)
        c.scale((x1 - x0) / q.width(), -(y1 - y0) / q.height())
        c.drawImage(q, 0, 0, skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear))
        c.restore()

    for bl, dx, dy, al in ((1.6, 1.1, -1.3, 0.34), (0.35, 0.28, -0.32, 0.40)):
        c.drawRect(
            skia.Rect.MakeLTRB(xm - hw - m * o + dx, y0 - m + dy, xm + hw + m * o + dx, y1 + m + dy),
            paint((30, 16, 8), al * o, blur=bl),
        )
    c.drawRect(skia.Rect.MakeLTRB(xm - hw - m * o, y0 - m, xm + hw + m * o, y1 + m), paint(CARD))
    _ = c.save()
    c.clipRect(skia.Rect.MakeLTRB(xm - hw, y0, xm + hw, y1), skia.ClipOp.kIntersect, True)
    xw = x1 - (x1 - x0) * wipe
    if wipe < 1:
        _ = c.save()
        c.clipRect(skia.Rect.MakeLTRB(x0, y0, xw, y1))
        stage(k - 1)
        c.restore()
        _ = c.save()
        c.clipRect(skia.Rect.MakeLTRB(xw, y0, x1, y1))
        stage(k)
        c.restore()
    else:
        stage(k)
    c.restore()
    fr = paint(INK, 0.7)
    fr.setStyle(skia.Paint.kStroke_Style)
    fr.setStrokeWidth(0.14)
    c.drawRect(skia.Rect.MakeLTRB(xm - hw, y0, xm + hw, y1), fr)
    if wipe < 1 or (k == 0 and o < 1):
        for q in (xw,) if wipe < 1 else (xm - hw - m * o, xm + hw + m * o):
            for w, co, al, bl in ((3.0, (255, 214, 160), 0.55, 1.3), (0.60, (255, 250, 240), 1.0, 0)):
                p = paint(co, al, blur=bl)
                p.setStyle(skia.Paint.kStroke_Style)
                p.setStrokeWidth(w)
                c.drawLine(q, y0 - m - 0.6, q, y1 + m + 0.6, p)
    a = ss(0, 4, f - BEATS[0] - 3)
    y = y0 - m - 6.3
    seen = a * (0.35 + 0.65 * ss(0, 4, t))
    _ = text(c, LABEL[k], x0 - m + 0.2, y, 4.3, INK, seen, track=0.04, en="corI", en_scale=1.12)
    _ = text(c, "blender/shots/S07.py", x1 + m, y + 0.1, 3.0, INK, a * 0.75, align="r", cn="mono", en="mono")

# ------------------------------------------------------------------ credits, set like the words under a vocal line
CX0: Final[float] = 46.0
CRED0: Final[int] = 3088
CRED_OUT: Final[int] = 3172  # in ink while the lamp burns, then a while longer as faint light beside the last line
CRED: Final[list[tuple[float, list[tuple[str, float, str]]]]] = [
    (10.2, [("每一帧，皆由代码写成。", 4.15, "song"), ("Every frame, written in code.", 4.45, "corI")]),
    (-7.6, [("Claude Opus 5.6 · Blender 5.3 · Python · Warp · GLSL", 3.72, "bodT")]),
    (-25.6, [("音乐", 4.1, "song"), ("Lunak《Imperial Ambition 帝国野心》", 4.25, "bodT")]),
    (-43.6, [("角色原型", 4.1, "song"), ("ZipZipPipe《大AI和小AI们》", 4.25, "bodT")]),
    (-58.8, [("同人二创，非官方作品", 4.1, "song"), ("Unofficial fan work,", 4.6, "corI")]),
    (-63.5, [("not affiliated with or endorsed by Anthropic.", 4.6, "corI")]),
    (-79.2, [("步态参考", 3.4, "song"), ("100STYLE 动作捕捉数据集（CC BY 4.0）", 3.5, "bodT")]),
]

def credits(c: skia.Canvas, f: int, col: Colour = INK, al: float = 1.0) -> None:
    if f < CRED0 or al <= 0:
        return
    for i, (y, ps) in enumerate(CRED):
        t = f - CRED0 - 1.8 * min(i, 4)
        a = ss(-1, 3, t) * al
        if a <= 0:
            continue
        x = CX0
        for s, z, en in ps:
            w = text(c, s, x, y, z, col, a, track=0.03 if en != "corI" else 0.012, en=en)
            x += w + (2.6 if en == "song" else 2.0)

def last_line(c: skia.Canvas, f: int) -> None:
    """in the dark, written in light by the cursor, in the place of the title: there the next work begins. Complete
    from finale.FULL to finale.GONE-1 (50 frames), then all goes with the last blink"""
    if not finale.LAST0 <= f < finale.GONE:
        return
    n = int((f - finale.LAST0) / (finale.LAST1 - finale.LAST0) * len(finale.LAST_CN) + 1e-6)
    # the words leave first, the cursor stays four frames longer: the last light
    go = 1 - ss(finale.GONE - 10, finale.GONE - 4, f)
    for bl, k in ((2.4, 0.45), (0, 1)):
        _ = text(c, finale.LAST_CN, finale.LAST_X, finale.LAST_Y, finale.LAST_S, IV, k * go, track=0.07, blur=bl, n=n)
    _ = text(
        c=c,
        s=finale.LAST_EN,
        x=finale.LAST_X + 0.5,
        y=finale.EN_Y,
        size=finale.EN_S,
        col=IV,
        a=0.90 * go * ss(finale.LAST0 + 4, finale.FULL, f),
        cn="corI",
        en="corI",
        track=0.035,
    )

def ending(c: skia.Canvas, f: int) -> None:
    if f < finale.F31 + 3:
        return
    dim = 1 - ss(finale.DARK - 1, finale.DARK + 8, f)
    if dim > 0:
        with InkLayer(c, dim, f=f):
            title(c, f)
        if f >= BEATS[0]:
            with InkLayer(c, dim, bite=0, f=f):
                picture(c, f)
    if f >= CRED0:  # the same words all the time: black ink while the lamp burns, a faint glow when it is out
        k = ss(finale.DARK - 1, finale.DARK + 8, f)
        a = (1 - 0.38 * k) * (1 - ss(CRED_OUT, CRED_OUT + 12, f))
        red, green, blue = (round(p + (q - p) * k) for p, q in zip(INK, IV, strict=True))
        if a > 0:
            with InkLayer(c, 1.0, bite=1 - k, f=f):
                credits(c, f, (red, green, blue), a)
    if f > finale.DARK:
        with InkLayer(c, 1.0, bite=0):
            last_line(c, f)
