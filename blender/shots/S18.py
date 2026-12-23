from __future__ import annotations

import itertools
import math
from typing import Final

from blender.lib.kit import arch_pts
from blender.lib.opus_lib import camera, empty
from blender.lib.shot import Shot
from blender.shots import S17, cathedral, peel, window2d
from blender.shots.cathedral import AX, BAY, NB, PX, SPR, H, W
from blender.shots.window import STEP, WIN, WIN_R
from char.lib import dyn, skirt24, toon
from char.lib.anim import Actor
from common import bl
from common.bl import scene_cycles
from common.kinds import F64, Point, xyz
from common.say import say

import bpy
from mathutils import Vector
import numpy as np

S: Final[Shot] = Shot("S18", 1554, 1643, spp=48, bounces=2, mblur=True, shutter=0.16)
VAULT: Final[float] = H + cathedral.RISE
Y: Final[list[float]] = [cathedral.row(k) for k in range(NB)]
Y0: Final[float] = Y[0]
YW: Final[float] = WIN[1]
HER: Final[Point] = (0.0, 153.5, 0.0)
# she kneels beside the axis, so that it starts at the tip of the light (x = S17.HIT.x); she stands up on it
BASE: Final[Point] = (-0.4958, 153.5, 0.0)

def beat_frame(b: int, beat: float = 1.0) -> float:
    return 24 + 45 * (b - 1) + 11.25 * (beat - 1)  # musical time -> frame

UP: Final[float] = beat_frame(36)  # 1599: everything stands up
# the pale lines of the construction
TONE: Final[float] = 1.0
ALPHA: Final[float] = 0.85
ZP: Final[float] = 0.02

def order(y: float) -> float:
    return abs(y - HER[1]) / BAY

def pen_way(u: float) -> float:
    return float(np.interp(u, peel.ease_pen(np.linspace(0, 1, 129)), np.linspace(0, 1, 129)))

def _rib(a: float) -> tuple[float, float]:
    """Return where a rib that leaves the middle of a bay at this angle meets its edge."""
    x, y = math.cos(a), math.sin(a)
    k = max(abs(x), abs(y))
    return x / k, y / k

RIBS: Final[list[tuple[float, float]]] = [_rib(2 * math.pi * j / cathedral.NP) for j in range(cathedral.NP)]
RIBW: Final[list[float]] = [2.0 if j % 6 == 3 else 1.4 if j % 3 == 0 else 0.95 for j in range(cathedral.NP)]
# piers and aisle columns: x, radius of the shaft
SUP: Final[list[tuple[float, float]]] = [(-W / 2, 1.42), (W / 2, 1.42), (-AX, 0.92), (AX, 0.92)]

def plan(ks: peel.Strokes) -> None:
    """Everything that lies flat, in the order a master draws it. Each family starts on a drum hit of bar 35."""
    # 1554  the axis, dash and dot, out of the pen tip in both directions
    for s, item in ((1, YW + 36 - HER[1]), (-1, HER[1] - Y0 + 18)):
        y = 0.0
        while y < item:
            for a, b in ((0, 9), (10.2, 10.9)):
                if y + a < item:
                    _ = ks.line(
                        a=(0, HER[1] + s * (y + a), ZP),
                        b=(0, HER[1] + s * min(y + b, item), ZP),
                        t0=beat_frame(35) - 1 + 12 * pen_way((y + a) / item),
                        t1=beat_frame(35) - 1 + 12 * pen_way(min(y + b, item) / item) + 0.01,
                        w=1.7,
                        press=0,
                        linear=True,
                        tone=TONE,
                        alpha=ALPHA,
                    )
            y += 12
    # 1556  the column lines leave her on both sides, then the outer strokes
    for i, x in enumerate((-W / 2, W / 2, -AX, AX, -PX, PX)):
        for s, e in ((1, YW), (-1, Y0 - 14)):
            _ = ks.line(
                a=(x, HER[1], ZP),
                b=(x, e + s * 8 * (s > 0), ZP),
                t0=beat_frame(35) + 1.2 + 1.5 * (i // 2) + 0.4 * (i % 2),
                t1=beat_frame(35) + 13 + 1.8 * (i // 2),
                w=1.3,
                seg=30,
                tone=TONE,
                alpha=ALPHA,
            )
    # 1565  thirteen rows
    for y in [*Y, YW]:
        o = order(y)
        _ = ks.line(
            a=(-PX - 9, y, ZP),
            b=(PX + 9, y, ZP),
            t0=beat_frame(35, 2) - 2 + 1.0 * o,
            t1=beat_frame(35, 2) + 6 + 1.0 * o,
            w=1.3,
            seg=18,
            tone=TONE,
            alpha=ALPHA,
        )
    # 1570  bases of the piers: square, circle, circle
    for y in Y:
        for j, (x, r) in enumerate(SUP):
            t = beat_frame(35, 2) + 3 + 1.0 * order(y) + 1.0 * (j // 2) + 0.5 * (j % 2)
            a = r * 1.62
            c = ((-a, -a), (a, -a), (a, a), (-a, a))
            for q in range(4):
                _ = ks.line(
                    a=(x + c[q][0], y + c[q][1], ZP),
                    b=(x + c[(q + 1) % 4][0], y + c[(q + 1) % 4][1], ZP),
                    t0=t + q * 0.8,
                    t1=t + q * 0.8 + 1.2,
                    w=2.8,
                    seg=2,
                    over=0.2,
                )
            _ = ks.arc((x, y, ZP), r, 0, 2 * math.pi, t + 3, t + 6.5, 2.3, n=30, tone=-1.0)
            _ = ks.arc((x, y, ZP), r * 1.32, 0, 2 * math.pi, t + 4, t + 7, 1.2, n=30, tone=-1.0)
        for sx in (-1, 1):
            a = 0.95
            t = beat_frame(35, 2) + 7 + 1.0 * order(y)
            for p, q in (((-1, -1), (1, -1)), ((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1))):
                _ = ks.line(
                    a=(sx * PX + p[0] * a, y + p[1] * a, ZP),
                    b=(sx * PX + q[0] * a, y + q[1] * a, ZP),
                    t0=t,
                    t1=t + 1.5,
                    w=2.2,
                    seg=2,
                    over=0.2,
                )
    # 1576  the ribs of every star vault, bay by bay. Stars, circles and the rose are ink from the first moment: no
    # orange disc, no orange rays on white
    for k in range(NB - 1):
        ym = (Y[k] + Y[k + 1]) / 2
        o = order(ym)
        t = beat_frame(35, 3) - 1 + 1.1 * o
        for i, ((u, v), w) in enumerate(zip(RIBS, RIBW)):
            _ = ks.line(
                a=(u * W / 2 * 0.08, ym + v * BAY / 2 * 0.08, ZP),
                b=(u * W / 2, ym + v * BAY / 2, ZP),
                t0=t + 0.13 * i,
                t1=t + 4 + 0.13 * i,
                w=w,
                seg=6,
                tone=-1.0,
            )
        _ = ks.arc((0, ym, ZP), 1.2, 0, 2 * math.pi, t + 2, t + 6, 2.0, n=24, tone=-1.0)
        for sx in (-1, 1):
            for s in (1, -1):
                _ = ks.line(
                    a=(sx * (AX if s > 0 else W / 2), Y[k], ZP),
                    b=(sx * (W / 2 if s > 0 else AX), Y[k + 1], ZP),
                    t0=t + 3,
                    t1=t + 7,
                    w=1.1,
                    seg=6,
                )
    # 1584  the thirteen steps of the sanctuary
    for k in range(STEP.n + 1):
        _ = ks.arc(
            c=(0, YW, ZP),
            r=STEP.r0 + STEP.tread * k,
            a0=math.pi if k % 2 else 2 * math.pi,
            a1=2 * math.pi if k % 2 else math.pi,
            t0=beat_frame(35, 3) + 7 + 0.45 * k,
            t1=beat_frame(35, 3) + 12 + 0.45 * k,
            w=1.5,
            n=60,
            te=1618.0,
            tone=-1.0,
        )
    rose(ks, beat_frame(35, 4) - 1)
    # regulating lines: from the feet of the first bay to the heart of the rose
    for x in (-PX, PX, -W / 2, W / 2):
        _ = ks.line(
            (x, Y0, ZP),
            (0, YW + WIN[2], ZP),
            beat_frame(35, 3) + 8,
            beat_frame(35, 4) + 7,
            1.0,
            seg=40,
            tone=1.0,
            alpha=0.6,
        )

def rose(ks: peel.Strokes, t: float) -> None:
    """a circle divided by twenty-four, folded down beyond the end wall: long and short petals, five rings, eight
    panes in the heart; the leads of the real window"""
    hg = peel.Hinge(at=(0, YW, 0), along=(1, 0, 0), up=beat_frame(36, 2) - 1, took=13.0)
    c = np.array(WIN, float)
    rs = WIN_R
    x, z = np.array((1.0, 0, 0)), np.array((0, 0, 1.0))

    def vertices(qs: F64) -> F64:
        return c + rs * (qs[:, :1] * x + qs[:, 1:] * z)

    for r, w, a, d in ((1.092, 3.0, 0, 1), (1.03, 1.6, 1, -1), (window2d.R0, 2.2, 1.5, 1), (window2d.RH, 1.6, 2, -1)):
        _ = ks.arc(
            c=c,
            r=rs * r,
            a0=math.pi / 2,
            a1=math.pi / 2 + d * 2 * math.pi,
            t0=t + a,
            t1=t + a + 7,
            w=w,
            x=x,
            y=z,
            n=150 if r > 0.5 else 60,
            tone=-1.0,
            hinge=hg,
        )
    for r in (window2d.KIND["L"].tip, window2d.KIND["S"].tip):
        _ = ks.arc(c, rs * r, 0, 2 * math.pi, t + 2, t + 8, 0.9, x, z, n=130, tone=-1.0, alpha=0.38, hinge=hg)
    for way in (z, x):
        _ = ks.line(
            a=xyz(c - way * rs * 1.3),
            b=xyz(c + way * rs * 1.3),
            t0=t - 1,
            t1=t + 4,
            w=1.1,
            seg=12,
            tone=-1.0,
            alpha=0.38,
            hinge=hg,
        )
    for p in range(window2d.N):
        k = window2d.kind(p)
        i = p * window2d.RINGS
        ti = t + 3 + 0.24 * p
        b = 2 * math.pi * (p + 0.5) / window2d.N
        e = np.array([[math.sin(b), math.cos(b)]])
        spoke = vertices(np.concatenate([e * window2d.R0, e * 1.10]))
        _ = ks.add(spoke, ti - 1.5, ti + 2, 0.9, tone=-1.0, alpha=0.38, hinge=hg)
        qs = np.concatenate([window2d.petal_edge(k)[::4], window2d.petal_edge(k)[-1:]])
        for s in (1, -1):
            _ = ks.add(
                vertices(window2d.place(i, qs * [s, 1])), ti, ti + 4, 2.1 if k == "L" else 1.7, tone=-1.0, hinge=hg
            )
        for j in range(4):
            lead = vertices(window2d.place(i, window2d.cross_line(k, j, 9)))
            _ = ks.add(lead, ti + 2 + j * 0.4, ti + 4 + j * 0.4, 1.3, tone=-1.0, hinge=hg)
    for q, (item, closed) in enumerate(window2d.heart_leads()):
        _ = ks.add(
            ps=vertices(np.concatenate([item, item[:1]]) if closed else item),
            t0=t + 7 + 0.4 * q,
            t1=t + 11 + 0.4 * q,
            w=1.9 if closed else 1.4,
            tone=-1.0,
            hinge=hg,
        )

def arch(w: float, h: float, x0: float = 0.0, n: int = 20) -> list[tuple[float, float]]:
    return [(x + x0, z) for x, z in arch_pts(w, h, n)]

def elevations(ks: peel.Strokes) -> None:
    """Every row in elevation: drawn folded flat, away from her, and standing up from the downbeat on, row after row."""
    for k, y in enumerate(Y):
        o = order(y)
        s = 1 if y >= HER[1] else -1
        hg = peel.Hinge(at=(0, y, 0), along=(1, 0, 0), up=UP - 1.2 + 1.35 * o, took=12.0, turn=-s * math.pi / 2)
        t = beat_frame(35, 3) + 3 + 1.0 * o
        for x, r in SUP:
            h_ = H if r > 1 else SPR
            zc = h_ - 6.2 if r > 1 else h_ - 3.0
            for q in range(8):
                a = 2 * math.pi * (q + 0.5) / 8
                _ = ks.line(
                    a=(x + r * math.cos(a), y + r * math.sin(a), 3.2),
                    b=(x + r * 0.82 * math.cos(a), y + r * 0.82 * math.sin(a), zc),
                    t0=t + 0.35 * q,
                    t1=t + 6 + 0.35 * q,
                    w=1.5 if q % 2 else 2.2,
                    seg=8,
                    hinge=hg,
                )
            te = 1628.0 if k >= 7 else 1e6
            u = np.linspace(0, 1, 12)  # profiles of base and capital; near her the real mouldings take over
            for m in (-1, 1):
                _ = ks.add(
                    ps=np.array([(x + m * r * (1 + 0.62 * (1 - v) ** 2.2), y, 1.0 + 2.2 * v) for v in u]),
                    t0=t,
                    t1=t + 3,
                    w=1.8,
                    hinge=hg,
                    te=te,
                )
                _ = ks.add(
                    ps=np.array([(x + m * r * (0.82 + 0.95 * v**2.4), y, zc + (h_ - 1.0 - zc) * v) for v in u]),
                    t0=t + 5,
                    t1=t + 8,
                    w=1.8,
                    hinge=hg,
                    te=te,
                )
            for z in (0.0, 1.0):
                _ = ks.line((x - r * 1.66, y, z), (x + r * 1.66, y, z), t, t + 2, 1.8, seg=2, hinge=hg, te=te)
            for z in (h_ - 1.0, h_):
                _ = ks.line((x - r * 1.8, y, z), (x + r * 1.8, y, z), t + 7, t + 9, 1.8, seg=2, hinge=hg, te=te)
        for sx in (-1, 1):
            for q in (-1, 1):
                x = sx * PX
                _ = ks.line((x + q * 0.95, y, 0), (x + q * 0.4, y, 62.0), t + 1, t + 9, 1.5, seg=10, hinge=hg)
            _ = ks.add(
                ps=np.array([(sx * (W / 2 + 1.42 + x), y, SPR + z) for x, z in arch(AX - W / 2 - 1.42 - 0.92, 7.6)]),
                t0=t + 6,
                t1=t + 11,
                w=1.8,
                hinge=hg,
            )
        _ = ks.add(np.array([(x - W / 2, y, H + z) for x, z in arch(W, cathedral.RISE)]), t + 5, t + 12, 3.0, hinge=hg)
        _ = ks.add(
            ps=np.array([(x - W / 2, y, H - 0.9 + z) for x, z in arch(W - 1.4, cathedral.RISE - 0.5, 0.7)]),
            t0=t + 6,
            t1=t + 13,
            w=1.5,
            hinge=hg,
        )
        if k in (6, 8, 10):  # compass circles of the pointed arch, two centres on the springing line
            q = ((W / 2) ** 2 + cathedral.RISE**2) / W
            top = math.acos((q - W / 2) / q)
            for m in (-1, 1):
                _ = ks.arc(
                    (m * (q - W / 2), y, H),
                    q,
                    *((math.pi + 0.22, math.pi - top - 0.30) if m > 0 else (-0.22, top + 0.30)),
                    beat_frame(35, 4) - 3 + 1.5 * abs(k - 8),
                    beat_frame(35, 4) + 7 + 1.5 * abs(k - 8),
                    1.1,
                    (1, 0, 0),
                    (0, 0, 1),
                    n=40,
                    tone=1.0,
                    alpha=0.7,
                    hinge=hg,
                )

def in_the_air(ks: peel.Strokes) -> None:
    """after the frames stand: arcades, string courses, ribs and ridge are drawn from her outwards"""
    side = arch(BAY - 2.84, 7.6)
    for k in range(NB - 1):
        ym = (Y[k] + Y[k + 1]) / 2
        t = beat_frame(36, 1.5) + 3 + 1.25 * order(ym)
        for sx in (-1, 1):
            _ = ks.add(np.array([(sx * W / 2, Y[k] + 1.42 + x, SPR + z) for x, z in side]), t, t + 6, 2.4)
            _ = ks.add(
                ps=np.array([(sx * AX, Y[k] + 0.92 + x * (BAY - 1.84) / (BAY - 2.84), SPR + z) for x, z in side]),
                t0=t + 1,
                t1=t + 7,
                w=1.5,
            )
            for z, w in ((35.0, 1.5), (35.7, 2.2), (42.6, 1.5), (43.5, 2.2)):
                _ = ks.line((sx * W / 2, Y[k], z), (sx * W / 2, Y[k + 1], z), t + 2, t + 6, w, seg=3)
            for i in range(15):
                yy = ym - 5.85 + 11.7 * i / 14
                a, b = (sx * W / 2, yy, 35.7), (sx * W / 2, yy, 42.2)
                _ = ks.line(a, b, t + 4 + 0.15 * i, t + 6 + 0.15 * i, 1.2, seg=2)
        u_ = np.linspace(0.06, 1, 14)
        for i, ((eu, ev), w) in enumerate(zip(RIBS, RIBW)):
            rib = [(eu * u * W / 2, ym + ev * u * BAY / 2, float(cathedral.crown(eu * u, ev * u))) for u in u_[::-1]]
            _ = ks.add(
                ps=np.array(rib),
                t0=t + 4 + 0.12 * i,
                t1=t + 9 + 0.12 * i,
                w=w,
                tone=-1.0,
            )

def steps(ks: peel.Strokes) -> None:
    """the steps again, now at their real heights"""
    for k in range(STEP.n + 1):
        _ = ks.arc(
            c=(0, YW, STEP.rise * (STEP.n + 1 - k)),
            r=STEP.r0 + STEP.tread * k,
            a0=2 * math.pi,
            a1=math.pi,
            t0=beat_frame(36, 2) + 8 + 0.5 * (STEP.n - k),
            t1=beat_frame(36, 2) + 14 + 0.5 * (STEP.n - k),
            w=1.3,
            n=80,
            alpha=0.8,
        )

def real_lines(k: peel.Strokes, rows: int) -> None:
    """The edges of the real building near her run up the standing frames. The meshes themselves become a film of
    paper that makes the hidden lines faint."""
    c = cathedral.cathedral(built=1.0, rose=False, sun=False, sea=False, floor=False, banners=False, lances=False)
    bl.refresh()
    keep: list[bpy.types.Object] = []
    for o in c.all:
        y = o.matrix_world.translation.y
        if o.type == "MESH" and y > Y[rows] - 4:
            keep.append(o)
        else:
            o.hide_render = o.hide_viewport = True
    e, kind, _ = peel.scene_edges(keep, 30.0, space=0.62)
    z0 = e[:, :, 2]
    far = np.abs(e[:, :, 1].mean(1) - HER[1]) / BAY
    td = UP + 15 + 1.7 * far[:, None] + 0.105 * np.maximum(z0, 0) + np.random.default_rng(4).random((len(e), 1)) * 2.0
    k.many(e, td, np.where(kind > 0.5, 0.85, 1.25), tone=-1.0, al=np.where(kind > 0.5, 0.42, 0.80))
    peel.film(keep, 1622, 1636)
    say("strokes of the real building", len(e))

def measures(ks: peel.Strokes) -> None:
    """True measures. The lettering stands upright for the camera on the west side (x axis of the letters = -Y)."""
    x_all, yv = (0, -1, 0), (1, 0, 0)
    t = beat_frame(35, 3) + 1
    x0 = -PX - 14
    ys = [*Y, YW]
    _ = ks.line((x0, Y0, ZP), (x0, YW, ZP), t, t + 9, 1.2, seg=30)
    _ = ks.line((x0 - 9, Y0, ZP), (x0 - 9, YW, ZP), t + 3, t + 12, 1.2, seg=30)
    for k, y in enumerate(ys):
        _ = ks.line(
            a=(x0 + 5, y, ZP),
            b=(x0 - 2 - (9 if y in (Y0, YW) else 0), y, ZP),
            t0=t + k * 0.45,
            t1=t + k * 0.45 + 2,
            w=1.1,
            seg=2,
        )
        _ = ks.line((x0 - 1.1, y - 1.1, ZP), (x0 + 1.1, y + 1.1, ZP), t + k * 0.45 + 1, t + k * 0.45 + 2, 2.0, seg=2)
        if k < len(ys) - 1:
            ks.text(
                txt=f"{ys[k + 1] - y:.2f}",
                at=(x0 - 4.4, (y + ys[k + 1]) / 2, ZP),
                h=2.7,
                t0=t + 2 + k * 0.6,
                t1=t + 5 + k * 0.6,
                w=1.7,
                x=x_all,
                y=yv,
            )
    ks.text(f"{YW - Y0:.2f}", (x0 - 14.6, (Y0 + YW) / 2, ZP), 4.2, t + 8, t + 12, 2.3, x_all, yv)
    for y in (Y0, YW):
        _ = ks.line((x0 - 9 - 1.1, y - 1.1, ZP), (x0 - 9 + 1.1, y + 1.1, ZP), t + 10, t + 11, 2.0, seg=2)
    yb = Y0 - 13
    xs = [-PX, -AX, -W / 2, W / 2, AX, PX]
    _ = ks.line((-PX, yb, ZP), (PX, yb, ZP), t + 4, t + 9, 1.2, seg=10)
    for a, b in itertools.pairwise(xs):
        ks.text(f"{b - a:.2f}", ((a + b) / 2, yb - 4.6, ZP), 2.7, t + 7, t + 11, 1.7, (1, 0, 0), (0, 1, 0))
    for x in xs:
        _ = ks.line((x - 1.1, yb - 1.1, ZP), (x + 1.1, yb + 1.1, ZP), t + 8, t + 9, 2.0, seg=2)
    x1 = PX + 16
    for txt, y, h, w in (
        (f"PIER {H:.2f}", Y[2], 3.0, 1.7),
        (f"VAULT {VAULT:.2f}", Y[5] - 4, 3.0, 1.7),
        (f"ROSE Ø{2 * WIN_R:.2f} / {window2d.N}", YW + 4, 3.0, 1.7),
        ("OP. 5.6", Y[9] - 3, 5.4, 2.8),
    ):
        ks.text(txt, (x1, y, ZP), h, t + 8, t + 13, w, x_all, yv)

def perform(rig: bpy.types.Object, light: S17.Held) -> Actor:
    """Begins in the last pose of S17, on one knee, the light on the paper: for half a second nothing moves but hair
    and cloth. Rises while the camera flies: the eyes, then the long back, then the front leg pushes and the other
    foot comes up beside it. Lifts the lines with her right arm on the downbeat, then stands still."""
    a = S17.standing(rig, S17.DEEP, light)
    _ = a.echo(1554.0, k=1.25, dir=(-0.15, 0.45, -1.0), tau=5.5, period=12.0)
    g = Vector((S17.HIT.x, -0.50, 0))
    _ = a.ly("root.yaw", 0.0, 1579, 1594, "io")

    def st(sd: str, w: float = 0.0, f: float = 0.0) -> tuple[Vector, float]:
        return a.stand(sd, g, 0.0, w, f)

    _ = a.look(lambda t: Vector((0, -14.0, 1.6)), 1564, 1575)
    _ = a.pose(1566, 1578, hips=(4, 0, 0), torso=(-3, 0, 0), face=(-2, 0, 0), e="sine")
    _ = a.pose(1568, 1583, fwd=0.34 - 0.7 * S17.OFF, e="sine")
    _ = a.pose(1573, 1593, up=0.0, e="sine")
    _ = a.pose(1580, 1595, fwd=0.50, side=g.x, hips=(0, 0, 0), torso=(0, 0, 0), face=(-4, 0, 0), e="sine")
    a.step("R", 1575, 1587, *st("R", 0.0, 0.0), h=0.05)
    a.step("L", 1586, 1594, *st("L", 0.0, 0.0), h=0.03)
    # the hand helps on the knee until the weight is on the front foot
    _ = a.arm("L", a.hang(swing=2, out=7, bend=12), 1573, 1592, "sine")
    _ = a.arm("R", a.hang(swing=4, out=6, bend=16, wrist=4), 1572, 1590, "sine")
    _ = a.pose(1589, 1596, torso=(7, 2, -4), face=(8, 0, -2), up=-0.03, e="soft")
    _ = a.pose(1594, 1603, torso=(-7, -2, 3), face=(-14, 0, 0), up=0.004, e="out")
    _ = a.arm(
        sd="R",
        fn=a.target(
            at=(0.52, 0.52, 0.60),
            elbow=(0.7, -0.4, -0.6),
            fingers=(0.45, 0.45, 0.77),
            palm=(0.1, 0.75, -0.45),
            space="body",
        ),
        start=1592,
        end=1600,
        e="heavy",
    )
    _ = a.arm(
        sd="L",
        fn=a.target(
            at=(0.60, 0.36, -0.05),
            elbow=(0.7, -0.4, -0.7),
            fingers=(0.62, 0.62, 0.30),
            palm=(-0.1, 0.45, 0.85),
            space="body",
        ),
        start=1593,
        end=1603,
        e="heavy",
    )
    _ = a.hand("L", "open", 1590, 1600)
    _ = a.look(lambda t: Vector((0, -40.0, 24.0)), 1590, 1602)
    _ = a.arm(
        sd="R",
        fn=a.target(
            at=(0.74, 0.30, -0.16),
            elbow=(0.7, -0.5, -0.6),
            fingers=(0.82, 0.42, -0.18),
            palm=(0.1, 0.35, -0.9),
            space="body",
        ),
        start=1614,
        end=1640,
    )
    _ = a.arm("L", a.hang(swing=1, out=12, bend=14, wrist=4), 1612, 1638)
    _ = a.pose(1612, 1640, torso=(-2, 0, 0), face=(-6, 0, 0))
    return a

def build(shot: Shot) -> None:
    rig = shot.cast()
    skirt24.trim()
    peel.curve_shape()
    scene_cycles(shot.scene).transparent_max_bounces = 48
    if abs(S17.HIT.x - BASE[0]) >= 0.002:
        raise ValueError("she does not kneel where S17 has left her")
    base = empty("HERE", BASE)
    base.rotation_euler = (0, 0, math.pi)
    rig.parent = base
    bl.refresh()
    m = base.matrix_world.copy()
    for f, item in ((1554, 0.45), (1560, 0.7), (1600, 1.0), (1643, 0.85)):
        _ = toon.set_key((-0.46, -0.60, -0.66), key="#FFFFFF", shade="#F4E6DE", level=1.0, rim=0.0, line=item, frame=f)
    _ = peel.paper_world()
    _ = peel.paper_ground(dark=0.985, ao=0.8, haze=(60.0, 700.0))
    _pen, tip, end = peel.light_pen(rig, name="PEN2", grip="pen")
    light = S17.held(rig, tip, end)
    peel.fine_by(rig, [(1554, True), (1562, False)])
    a = perform(rig, light)
    peel.bake_takes(
        rig=rig,
        takes=[
            (
                a,
                1508,
                1646,
                S17.rising_cloth(
                    c=BASE,
                    wind=dyn.mix(
                        (1554, dyn.calm((0.3, -0.8, 0), k=1.0)),
                        (1596, dyn.calm((0.2, -1, 0), k=1.0)),
                        (1601, dyn.updraft((0.1, -0.5, 0), k=0.75)),
                        (1618, dyn.sea_breeze((0.2, -1, 0.1), k=0.55)),
                        (1643, dyn.calm((0.2, -1, 0), k=1.2)),
                    ),
                ),
            )
        ],
    )
    skirt24.lie([(1541, 0.0), (1551, 1.0), (1569 + S17.LATE, 1.0), (1586 + S17.LATE, 0.0)])  # as in S17
    _ = peel.play_face(
        sid="S18",
        takes=[(a, 1554, 1644)],
        f0=1554,
        f1=1644,
        blink=[(1554, 0.0), (1643, 0.0)],
        mouth=[(1554, "neutral")],
        brow_angle=[(1554, -0.35), (1600, -0.1)],
    )

    def pt(f: float, q: Vector) -> F64:
        return np.array(m @ a.point(f, "hand.R", q))

    _ = peel.LightLine(
        name="GLOW",
        pts=lambda f: [pt(f, tip - light.along * S17.grow(f)), pt(f, end)],
        f0=1553,
        f1=1645,
        r=0.0044,
        px=2.4,
        halo=5.0,
        n=6,
    )
    tr = np.array([pt(f, tip - light.along * S17.grow(f)) for f in (1511 + q * 0.25 for q in range(173))])
    _ = peel.LightLine(
        name="FIRST",
        pts=tr,
        f0=1553,
        f1=1645,
        r=0.0022,
        px=3.4,
        halo=6.0,
        n=160,
        heart=0.25,
        level=lambda f: max(0.0, 1 - max(0, f - 1562) / 16.0),
    )
    k = peel.Strokes()
    plan(k)
    measures(k)
    elevations(k)
    in_the_air(k)
    steps(k)
    _ = k.heads(1626)
    o = k.build("PLAN", cool=7.0, fade=(150.0, 430.0), px_pow=0.90, ref=60.0)
    peel.deform_blur(o, [(UP - 2, UP + 30)])
    r_ = peel.Strokes()
    real_lines(r_, 7)
    o = r_.build("REAL", cool=7.0, fade=(150.0, 430.0), px_pow=0.90, ref=60.0)
    peel.deform_blur(o)
    peel.visible_from(o, UP + 13)
    say("strokes", len(k.sz), "points", sum(len(p) for p in k.lines))
    cam = camera((0, HER[1] + 4, 1), look=(0, HER[1], 1), lens=24)
    cy = (Y0 + YW) / 2 + 9
    peel.cam_flight(
        cam=cam,
        keys=[
            (1554, (BASE[0] - 0.84, HER[1] + 2.62, 0.17), (BASE[0] - 0.02, HER[1] + 0.42, 0.50), 25),
            (1557, (BASE[0] - 0.95, HER[1] + 2.90, 0.24), (BASE[0] - 0.01, HER[1] + 0.42, 0.54), 24),
            (1563, (-3.4, HER[1] + 6.2, 2.4), (0, HER[1] + 0.8, 0.8), 22),
            (1570, (-20, HER[1] + 19, 19), (0, HER[1] + 6, 0), 21),
            (1580, (-78, HER[1] + 16, 68), (-6, HER[1] - 8, 0), 20.5),
            (1590, (-128, cy + 4, 106), (-13, cy - 3, 0), 20),
            (1599, (-139, cy - 7, 112), (-14, cy - 5, 0), 19.8),
            (1608, (-122, cy - 34, 88), (-4, cy - 6, 8), 20),
            (1619, (-74, HER[1] - 58, 42), (0, HER[1] + 8, 19), 20),
            (1631, (-20, HER[1] - 27, 9), (0, HER[1] + 40, 19), 19),
            (1643, (-1.5, HER[1] - 11.6, 1.75), (0, YW, 17.2), 18.2),
        ],
    )

if __name__ == "__main__":
    S.run(build)
