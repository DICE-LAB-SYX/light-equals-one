from __future__ import annotations

import math
import os
import sys
from typing import Final

from blender.shots.once import once
from common.drawing import skia
from common.kinds import U8
from common.paths import ROOT
from common.say import say

D: Final[str] = ROOT + "/blender/shots/_cache/cathedral"
WHITE: Final[int] = 0xFFFFFFFF
BLACK: Final[int] = 0xFF000000
# Lines of the film's own code, as they stood in kit.py, opus_lib.py, shot.py, cathedral.py and anim.py when it was
# made.
# Row = 15 m x .47 m of stone. The last ones describe the very functions that raise this building.
LINES: Final[list[str]] = [
    "RAYLEN=[(1.0 if i%2==0 else .76)+.10*math.sin(i*2.4)+.05*math.cos(i*5.1) for i in range(SUN_N)]",
    "def bar(n,beat=1.0): return F0+BAR*(n-1)+BEAT*(beat-1)",
    "def expo_out(u): u=max(0,min(1,u)); return 1-2**(-10*u) if u<1 else 1.0",
    "def back_out(u,s=1.4): u=max(0,min(1,u))-1; return 1+(s+1)*u**3+s*u*u",
    "KICKS=lambda b0,b1:[O.bar(b)+11.25*k for b in range(b0,b1+1) for k in range(4)]",
    "R=(w*w/4+h*h)/w; ph=math.acos(max(-1,min(1,(R-w/2)/R)))",
    "y=r0+length*u; ridge=thick*(1+crease)*math.sin(math.pi*(.12+.80*u))",
    "b.rotation_euler=(0,2*math.pi*i/SUN_N*u+(0 if sg>0 else math.pi),0)",
    "def crown(u,v): return H+RISE*prof(np.minimum(abs(u),abs(v)))",
    "def hit(n,beat=1.): return int(math.floor(bar(n,beat)+1e-6))",
]
# rows 12-15: short lines for the four faces of the plinths, drawn in the middle half of the row. The front face carries
# the function that raises the column
FACES: Final[list[str]] = [
    "def rise(t): return spring((t+2.6)/24,.55,.70)",
    "W,BAY,NB,H,RISE=26.0,15.0,13,44.0,17.0",
    "def row(k): return 26.0+BAY*k",
    "FPS=24; BAR=45.0; BEAT=11.25; F0=24.0; FILM_END=3218",
]

def font(name: str, size: float) -> skia.Font:
    p = f"C:/Windows/Fonts/{name}.TTF"
    p = p if os.path.exists(p) else ROOT + "/comp/fonts/BodoniText-500.ttf"  # Copperplate Gothic comes with Office
    if (face := skia.Typeface.MakeFromFile(p)) is None:
        raise FileNotFoundError(p)
    f = skia.Font(face, size)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    f.setSubpixel(True)
    return f

def small_caps(cv: skia.Canvas, s: str, x: float, y: float, size: float, paint: skia.Paint, width: float) -> None:
    """capitals large, lower case as small capitals, in the middle of `width`; fits it by tracking"""
    big, small = font("CENTAUR", size), font("CENTAUR", size * 0.80)
    g = [(c.upper(), big if (c.isupper() or c.isdigit() or not c.isalpha()) else small) for c in s]
    adv = [f.measureText(c) if c != " " else size * 0.26 for c, f in g]
    tr = size * 0.075
    n = len(g)
    tot = sum(adv) + tr * (n - 1)
    tr += (width - tot) / max(1, n - 1) if tot < width and tot > 0.72 * width else 0
    k = min(1, width / tot) if tot > width else 1
    tot = sum(adv) + tr * (n - 1)
    _ = cv.save()
    cv.translate(x + (width - tot * k) / 2, y)
    cv.scale(k, 1)
    u = 0.0
    for (c, f), a in zip(g, adv):
        if c != " ":
            cv.drawString(c, u, 0, f, paint)
        u += a + tr
    cv.restore()

def surface(w: int, h: int, bg: int = BLACK) -> tuple[skia.Surface, skia.Canvas]:
    s = skia.Surface(w, h)
    s.getCanvas().clear(bg)
    return s, s.getCanvas()

def save(s: skia.Surface, name: str) -> None:
    os.makedirs(D, exist_ok=True)
    s.makeImageSnapshot().save(f"{D}/{name}", skia.kPNG)
    say("drew", name, s.width(), s.height())

def brush(c: int = WHITE, stroke: float = 0.0, mode: skia.BlendMode | None = None, fat: float = 0.0) -> skia.Paint:
    p = skia.Paint(Color=c, AntiAlias=True)
    if fat:
        p.setStyle(skia.Paint.kStrokeAndFill_Style)
        p.setStrokeWidth(fat)
    if stroke:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke)
        p.setStrokeCap(skia.Paint.kButt_Cap)
    if mode is not None:
        p.setBlendMode(mode)
    return p

def petal(r0: float, r1: float, w: float, a: float) -> skia.Path:
    """pointed oval petal along angle a from r0 to r1"""
    p = skia.Path()
    m = r0 + (r1 - r0) * 0.58
    _ = p.moveTo(r0, 0)
    _ = p.cubicTo(r0 + (r1 - r0) * 0.18, w * 0.95, m, w * 1.12, r1, 0)
    _ = p.cubicTo(m, -w * 1.12, r0 + (r1 - r0) * 0.18, -w * 0.95, r0, 0)
    _ = p.close()
    ms = skia.Matrix()
    _ = ms.setRotate(math.degrees(a))
    p.transform(ms)
    return p

def sunflower(
    cv: skia.Canvas,
    r_: float,
    c: int = WHITE,
    line: float = 0.012,
    vein: bool = True,
    r0: float = 0.29,
    w: float = 0.056,
    heart: bool = True,
    mode: skia.BlendMode | None = None,
) -> None:
    """the emblem, radius r_, at the origin: 24 slender pointed petals, long and short in turn, one long petal
    upright"""
    for i in range(24):
        r1 = r_ * (1 if i % 2 == 0 else 0.79)
        cv.drawPath(petal(r0 * r_, r1, w * r_, 2 * math.pi * i / 24 + math.pi / 2), brush(c, mode=mode))
    if vein:
        for i in range(0, 24, 2):
            a = 2 * math.pi * i / 24 + math.pi / 2
            cv.drawLine(
                0.40 * r_ * math.cos(a),
                0.40 * r_ * math.sin(a),
                0.80 * r_ * math.cos(a),
                0.80 * r_ * math.sin(a),
                brush(BLACK, line * r_),
            )
    if heart:
        cv.drawCircle(0, 0, 0.235 * r_, brush(BLACK))
        cv.drawCircle(0, 0, 0.215 * r_, brush(c, mode=mode))
        cv.drawCircle(0, 0, 0.150 * r_, brush(BLACK, line * 1.3 * r_))

def inscriptions() -> None:
    s, cv = surface(8192, 4096)
    txt = [LINES[i % len(LINES)] for i in range(12)]
    for i, line in enumerate(txt):
        small_caps(cv, line, 70, i * 256 + 182, 168, brush(fat=4.5), 8052)
    for i, line in enumerate(FACES):
        small_caps(cv, line, 2048 + 110, (12 + i) * 256 + 182, 176, brush(fat=5), 4096 - 220)
    save(s, "insc.png")
    with open(D + "/insc.txt", "w", encoding="utf-8") as f:
        _ = f.write("\n".join(txt + FACES))

def floor(px: int = 4096) -> None:
    """one bay of the nave, 26 x 15 m, drawn as the plan of the star vault above it. gold mask"""
    k = px / 26.0
    h = round(15 * k)
    s, cv = surface(px, h)
    cv.translate(px / 2, h / 2)
    cv.scale(k, -k)
    sunflower(cv, 3.55, line=0.010)
    cv.drawCircle(0, 0, 3.86, brush(WHITE, 0.035))
    cv.drawCircle(0, 0, 4.12, brush(WHITE, 0.11))
    for i in range(72):
        a = 2 * math.pi * (i + 0.5) / 72
        cv.drawLine(3.90 * math.cos(a), 3.90 * math.sin(a), 4.05 * math.cos(a), 4.05 * math.sin(a), brush(WHITE, 0.03))
    for j in range(24):  # the plan of the vault above: twenty-four ribs from the boss
        q = 2 * math.pi * j / 24
        m = max(abs(math.cos(q)), abs(math.sin(q)))
        x, y = 13 * math.cos(q) / m, 7.5 * math.sin(q) / m
        ls = math.hypot(x, y)
        ux, uy = x / ls, y / ls
        if j % 6 == 3:
            for o in (-0.17, 0.17):
                cv.drawLine(ux * 4.18 - uy * o, uy * 4.18 + ux * o, x - uy * o, y + ux * o, brush(WHITE, 0.05))
        else:
            cv.drawLine(ux * 4.18, uy * 4.18, x, y, brush(WHITE, 0.055 if j % 3 == 0 else 0.035))
    for y in (-7.5 + 0.42, 7.5 - 0.42):
        cv.drawLine(-13, y, 13, y, brush(WHITE, 0.045))
    for y in (-7.5 + 0.16, 7.5 - 0.16):
        cv.drawLine(-13, y, 13, y, brush(WHITE, 0.10))
    for sx in (-1, 1):
        for x, w in ((4.86, 0.03), (5.54, 0.03), (10.55, 0.035), (11.45, 0.035)):
            cv.drawLine(sx * x, -7.5, sx * x, 7.5, brush(WHITE, w))
        for i in range(15):
            y = -7.0 + i
            # the upright stroke, one per metre
            cv.drawRect(skia.Rect.MakeXYWH(sx * 5.2 - 0.025, y - 0.19, 0.05, 0.38), brush())
        cv.drawRect(
            skia.Rect.MakeLTRB(min(sx * 10.58, sx * 11.42), -6.95, max(sx * 10.58, sx * 11.42), 6.95), brush(BLACK)
        )
        _ = cv.save()
        cv.translate(sx * 11.0, 0)
        cv.scale(1, -1)
        cv.rotate(-90 * sx)
        small_caps(cv, LINES[1 if sx > 0 else 0], -6.7, 0.17, 0.52, brush(fat=0.016), 13.4)
        cv.restore()
    save(s, "floor.png")

def floor_aisle(px: int = 2048) -> None:
    k = px / 15.0
    s, cv = surface(px, px)
    cv.translate(px / 2, px / 2)
    cv.scale(k, -k)
    sunflower(cv, 1.5, line=0.012)
    cv.drawCircle(0, 0, 1.72, brush(WHITE, 0.05))
    for i in range(8):
        a = math.pi * i / 4
        ls = 7.5 / max(abs(math.cos(a)), abs(math.sin(a)))
        cv.drawLine(1.75 * math.cos(a), 1.75 * math.sin(a), ls * math.cos(a), ls * math.sin(a), brush(WHITE, 0.05))
    for q in (7.5 - 0.16, -7.5 + 0.16):
        cv.drawLine(-7.5, q, 7.5, q, brush(WHITE, 0.09))
        cv.drawLine(q, -7.5, q, 7.5, brush(WHITE, 0.05))
    save(s, "floor_aisle.png")

def banner_art(px: int = 1536) -> None:
    """4.6 x 20 m of cloth. R = gold thread, G = second colour"""
    w, h = 4.6, 20.0
    k = px / w
    hs = int(h * k)
    s, cv = surface(px, hs)
    cv.scale(k, k)
    g, a = 0xFFFF0000, 0xFF00FF00
    add = skia.BlendMode.kPlus
    for x0, wd in ((0.16, 0.11), (0.34, 0.028), (0.44, 0.028)):
        for sx in (0, 1):
            x = x0 if not sx else w - x0 - wd
            cv.drawRect(skia.Rect.MakeXYWH(x, 0, wd, h), brush(g, mode=add))
    _ = cv.save()
    cv.translate(w / 2, 5.6)
    sunflower(cv, 1.55, c=g, line=0.012, r0=0.30, w=0.058, heart=False, mode=add)
    cv.drawCircle(0, 0, 0.36, brush(g, mode=add))
    cv.drawCircle(0, 0, 0.25, brush(BLACK, 0.03))
    cv.drawCircle(0, 0, 1.72, brush(g, 0.028, mode=add))
    cv.drawCircle(0, 0, 1.80, brush(g, 0.012, mode=add))
    cv.restore()
    # the one long stroke, and its small ones
    cv.drawRect(skia.Rect.MakeXYWH(w / 2 - 0.085, 8.6, 0.17, 7.4), brush(a, mode=add))
    cv.drawRect(skia.Rect.MakeXYWH(w / 2 - 0.135, 8.55, 0.012, 7.5), brush(g, mode=add))
    cv.drawRect(skia.Rect.MakeXYWH(w / 2 + 0.123, 8.55, 0.012, 7.5), brush(g, mode=add))
    for i in range(18):
        x = 0.72 + (w - 1.44) * (i + 0.5) / 18
        if abs(x - w / 2) > 0.25:
            ls = 0.5 + 1.5 * (1 - abs(x - w / 2) / (w / 2)) ** 1.3
            cv.drawRect(skia.Rect.MakeXYWH(x - 0.018, 2.55 - ls * 0.8, 0.036, ls * 0.8), brush(g, mode=add))
            cv.drawRect(skia.Rect.MakeXYWH(x - 0.018, 17.4 - ls * 0.5, 0.036, ls), brush(g, mode=add))
    save(s, "banner.png")

def banner_draw(k: float) -> U8:
    """the same design for nave_tex.banner(), k pixels per metre: R gold thread, G second colour, B direction of the
    shape (angle / pi) for the stitches. -> array, top row first"""
    w, h = 4.6, 20.0
    s, cv = surface(round(w * k), int(h * k))
    cv.scale(k, k)
    li = skia.BlendMode.kLighten

    def gray(a: float = 0.5) -> int:
        return 0xFFFF0000 | int((a % 1) * 255)

    second = 0xFF00FF00 | int(0.5 * 255)
    for x0, wd in ((0.16, 0.11), (0.34, 0.028), (0.44, 0.028)):
        for sx in (0, 1):
            x = x0 if not sx else w - x0 - wd
            cv.drawRect(skia.Rect.MakeXYWH(x, 0, wd, h), brush(gray(), mode=li))
    _ = cv.save()
    cv.translate(w / 2, 5.6)
    r_ = 1.55
    for i in range(24):  # laid petals: two halves that shine differently, a slit of cloth between them
        a = 2 * math.pi * i / 24 + math.pi / 2
        r1 = r_ * (1 if i % 2 == 0 else 0.79)
        for sg in (1, -1):
            q = petal(0.30 * r_, r1, 0.058 * r_, a)
            _ = cv.save()
            n = skia.Path()
            _ = n.addPoly(
                [
                    skia.Point(math.cos(a) * u - math.sin(a) * v * sg, math.sin(a) * u + math.cos(a) * v * sg)
                    for u, v in ((0.2, 0.004), (2.0, 0.004), (2.0, 0.5), (0.2, 0.5))
                ],
                True,
            )
            cv.clipPath(n, skia.ClipOp.kIntersect, True)
            cv.drawPath(q, brush(gray(a / math.pi + 0.13 * sg), mode=li))
            cv.restore()
    cv.drawCircle(0, 0, 0.36, brush(gray(), mode=li))
    cv.drawCircle(0, 0, 0.25, brush(BLACK, 0.03))
    for j, (r, n) in enumerate(((0.30, 30), (0.19, 20), (0.12, 13), (0.06, 6))):  # the heart: rows of seeds
        for i in range(n):
            a = 2 * math.pi * (i + 0.5 * (j % 2)) / n
            cv.drawCircle(r * math.cos(a), r * math.sin(a), 0.0125 if j else 0.011, brush(BLACK))
    cv.drawCircle(0, 0, 1.72, brush(gray(), 0.028, mode=li))
    cv.drawCircle(0, 0, 1.80, brush(gray(), 0.012, mode=li))
    cv.restore()
    cv.drawRect(skia.Rect.MakeXYWH(w / 2 - 0.085, 8.6, 0.17, 7.4), brush(second, mode=li))
    cv.drawRect(skia.Rect.MakeXYWH(w / 2 - 0.135, 8.55, 0.014, 7.5), brush(gray(), mode=li))
    cv.drawRect(skia.Rect.MakeXYWH(w / 2 + 0.121, 8.55, 0.014, 7.5), brush(gray(), mode=li))
    for i in range(18):
        x = 0.72 + (w - 1.44) * (i + 0.5) / 18
        if abs(x - w / 2) > 0.25:
            ls = 0.5 + 1.5 * (1 - abs(x - w / 2) / (w / 2)) ** 1.3
            cv.drawRect(skia.Rect.MakeXYWH(x - 0.018, 2.55 - ls * 0.8, 0.036, ls * 0.8), brush(gray(), mode=li))
            cv.drawRect(skia.Rect.MakeXYWH(x - 0.018, 17.4 - ls * 0.5, 0.036, ls), brush(gray(), mode=li))
    return s.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)

def damask_draw(k: float) -> U8:
    """one repeat of the tone in tone pattern, 1.15 x 1.6 m: an ogee net with leaves, a small sun flower in every field.
    white = satin ground"""
    w, h = 1.15, 1.6
    s, cv = surface(round(w * k), round(h * k), WHITE)
    cv.scale(s.width() / w, s.height() / h)

    def motif(x: float, y: float) -> None:
        _ = cv.save()
        cv.translate(x, y)
        sunflower(cv, 0.235, c=BLACK, line=0.02, vein=False, r0=0.34, w=0.070, heart=False)
        cv.drawCircle(0, 0, 0.062, brush(BLACK))
        cv.drawCircle(0, 0, 0.262, brush(BLACK, 0.010))
        for sy in (1, -1):
            for sx in (1, -1):  # the net: S curves that swell in the middle
                p = skia.Path()
                _ = p.moveTo(0, sy * 0.80)
                _ = p.cubicTo(sx * 0.02, sy * 0.62, sx * 0.10, sy * 0.52, sx * 0.30, sy * 0.40)
                _ = p.cubicTo(sx * 0.47, sy * 0.30, sx * 0.56, sy * 0.18, sx * 0.575, 0)
                cv.drawPath(p, brush(BLACK, 0.030))
                cv.drawPath(p, brush(WHITE, 0.008))
                for t, r_, item in ((0.62, 28, 0.17), (0.50, 46, 0.15), (0.36, 64, 0.13)):
                    _ = cv.save()
                    cv.translate(sx * (0.05 + 0.26 * (0.80 - t) / 0.44), sy * t)
                    cv.rotate(-sy * sx * r_ if sx > 0 else 180 - sy * sx * r_)
                    cv.drawPath(petal(0, item, 0.030, 0.0), brush(BLACK))
                    cv.restore()
            cv.drawPath(petal(0.29, 0.52, 0.040, sy * math.pi / 2), brush(BLACK))
            cv.drawPath(petal(0.29, 0.44, 0.026, sy * math.pi / 2 + 0.42), brush(BLACK))
            cv.drawPath(petal(0.29, 0.44, 0.026, sy * math.pi / 2 - 0.42), brush(BLACK))
        cv.restore()

    for x in (0, w):
        for y in (0, h):
            motif(x, y)
    motif(w / 2, h / 2)
    return s.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)

def ensure(force: bool = False) -> str:
    """-> folder with the drawings; makes those that are missing"""
    drawings = {"insc": inscriptions, "floor": floor, "floor_aisle": floor_aisle, "banner": banner_art}
    with once(D + "/tex"):
        for n, draw in drawings.items():
            if force or not os.path.exists(f"{D}/{n}.png"):
                draw()
    return D

if __name__ == "__main__":
    _ = ensure("--force" in sys.argv)
