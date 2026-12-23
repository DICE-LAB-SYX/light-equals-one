from __future__ import annotations

import math
from typing import Final, Literal

from blender.shots.crowd_body import Pose, Side, frame_to
from blender.shots.crowd_cloth import Hold, Panel, Piece, Suit, cut, line, rect, sector
from common.kinds import F64, Ints

import numpy as np

PI: Final[float] = math.pi

def neck_ring(a: F64, r: float = 1.0, dz: float = 0.0) -> Hold:
    """points round the base of the neck, a from the back (+y) over the left (+x); follows the chest"""

    def f(o: Pose) -> F64:
        n, rs = o.neck
        k = 0.55 + 0.45 * (o.k - 0.35) / 0.65
        ps = np.stack(
            [0.092 * r * k * np.sin(a), 0.012 + 0.084 * r * k * np.cos(a), -0.030 + 0.026 * np.cos(a) + dz + 0 * a], 1
        )
        return n + ps @ rs.T

    return f

def cloak(
    s: Suit,
    o: Pose,
    length: float = 1.36,
    ang: float = PI,
    r0: float = 0.17,
    cover: float = 2 * PI * 0.945,
    turn: float = -0.10,
    h: float = 0.0165,
    mass: float = 0.52,
    bend: float = 1.0,
    ring: float = 1.0,
    dz: float = 0.0,
    name: str = "cloak",
    layer: int = 2,
    open_: bool = True,
) -> Piece:
    """circle sector with its centre at the neck. ang: how much cloth (PI = half circle), cover: how far round the
    body, turn: the opening sits a little to the right hand"""
    p = sector(r0, r0 + length, ang, h)
    sb = min(1.0, ang / cover)
    cb = math.sqrt(1 - sb * sb)
    if not open_:
        cover = 2 * PI

    def place(q: F64) -> F64:
        r = np.hypot(q[:, 0], q[:, 1])
        th = np.arctan2(q[:, 0], -q[:, 1])
        a = th * cover / ang + turn
        base = neck_ring(a, ring, dz)(o)
        rr = (r - r0) * sb
        dr = np.stack([np.sin(a), np.cos(a)], 1)
        w = 0.004 * np.sin(a * 9 + 1.3) + 0.003 * np.sin(a * 17 + 2.1)
        return base + np.c_[dr * (rr + w * np.clip((r - r0) / 0.3, 0, 1))[:, None], -(r - r0) * cb]

    weld = [(p.tag["left"][::-1], p.tag["right"])] if not open_ else ()
    rec = s.add(name, p, place, weld, mass=mass, bend=bend, layer=layer)
    ids = p.tag["neck"]
    q = p.p[ids]
    a = np.arctan2(q[:, 0], -q[:, 1]) * cover / ang + turn
    s.fasten(rec, ids, neck_ring(a, ring, dz))
    return rec

def mantle(
    s: Suit,
    o: Pose,
    length: float = 0.44,
    ang: float = PI * 1.62,
    h: float = 0.0155,
    name: str = "mantle",
    bend: float = 1.0,
    open_: bool = True,
) -> Piece:
    return cloak(
        s=s,
        o=o,
        length=length,
        ang=ang,
        r0=0.115,
        cover=2 * PI * 0.955,
        turn=-0.12,
        h=h,
        bend=bend,
        ring=1.10,
        dz=0.008,
        name=name,
        layer=3,
        open_=open_,
    )

def yoke(s: Suit, o: Pose, length: float = 0.215, h: float = 0.017) -> Piece:
    return cloak(
        s=s,
        o=o,
        length=length,
        ang=2 * PI * 0.80,
        h=h,
        r0=0.125,
        ring=1.10,
        dz=-0.040,
        open_=False,
        name="yoke",
        mass=0.36,
        bend=0.7,
        layer=1,
    )

def hood(
    ss: Suit,
    o: Pose,
    length: float = 0.485,
    depth: float = 0.312,
    crown: float = 0.15,
    h: float = 0.0135,
    mass: float = 0.50,
    bend: float = 0.75,
    down: float = 0.0,
    big: float = 1.0,
    front: float = 0.014,
    name: str = "hood",
    ring: float = 1.0,
    layer: int = 4,
    gus: float = 0.125,
    low: float = 0.075,
) -> Piece:
    """three pieces: two sides and a strip over the head and down the back (gus wide on top, low at the nape), so that
    the crown is round and never a point.
    Wider and longer than the head: the wool piles up at the nape. down 0..1: pushed back off the head"""
    dp, cr = depth * big, crown * big
    g2 = gus / 2
    t = np.linspace(0, PI / 2, 60)
    ass = length * big - g2 * 0.75
    cor = np.stack([dp - cr + cr * np.sin(t), -cr + cr * np.cos(t)], 1)[::-1]
    back = np.concatenate([line((dp, -ass), (dp, -cr)), cor])
    lb = float(np.linalg.norm(np.diff(back, axis=0), axis=1).sum())
    lt = dp - cr
    nb, nt = round(lb / h), round(lt / h)
    p = cut(
        segs=[
            ("neck", line((0, -ass), (dp, -ass))),
            ("back", back),
            ("top", line((dp - cr, 0), (0, 0))),
            ("face", np.stack([front * np.sin(np.linspace(0, PI, 60)), np.linspace(0, -ass, 60)], 1)),
        ],
        h=h,
        n={"back": nb, "top": nt},
    )
    n = len(p.p)
    q = p.p
    lc = lb + lt
    ts = np.linspace(0, 1, 80)

    def wd(v: F64) -> F64:
        return (low + (gus - low) * np.clip(v / (lb * 0.72), 0, 1) ** 0.8) / 2

    g = cut(
        segs=[
            ("nape", line((-low / 2, 0), (low / 2, 0))),
            ("r1", np.stack([wd(ts * lb), ts * lb], 1)),
            ("r2", np.stack([wd(lb + ts * lt), lb + ts * lt], 1)),
            ("brow", line((g2, lc), (-g2, lc))),
            ("l2", np.stack([-wd(lb + ts * lt), lb + ts * lt], 1)[::-1]),
            ("l1", np.stack([-wd(ts * lb), ts * lb], 1)[::-1]),
        ],
        h=h,
        n={"r1": nb, "r2": nt, "l1": nb, "l2": nt},
    )
    m = len(g.p)
    gs = g.p
    whole = Panel(
        p=np.concatenate([q, np.c_[-q[:, 0] - 0.40, q[:, 1]], gs + np.array([0.9, 0])]),
        tri=np.concatenate([p.tri, p.tri[:, ::-1] + n, g.tri[:, ::-1] + 2 * n]),
        h=h,
    )
    n0, hd = o.neck.at, o.head.at
    cp = np.concatenate([back, line((dp - cr, 0), (0, 0))[1:]])
    ce: F64 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cp, axis=0), axis=1))]

    def place(_p: F64) -> F64:
        b = np.r_[q[:, 0], q[:, 0], np.interp(gs[:, 1], ce, cp[:, 0])]
        a = -np.r_[q[:, 1], q[:, 1], np.interp(gs[:, 1], ce, cp[:, 1])]
        u = np.clip(a / ass, 0, 1)
        v = np.clip(b / dp, 0, 1)
        hw = 0.112 * big**0.5 * (1 - 0.16 * u) * (1 - 0.30 * v**3)
        s = np.r_[np.ones(n), -np.ones(n), np.zeros(m)]
        x = s * hw
        gw = wd(gs[:, 1])
        x[2 * n :] = gs[:, 0] / gw * hw[2 * n :]
        bul = np.r_[np.zeros(2 * n), 1 - (gs[:, 0] / gw) ** 2]
        zt = hd[2] + 0.145 * big
        y = hd[1] - 0.122 * big + v * 0.265 * big
        zz = zt - u * (zt - n0[2] + 0.005)
        y = y + bul * 0.035 * np.clip(u * 2.2, 0, 1)
        zz = zz + bul * 0.018 * np.clip(1 - u * 2.2, 0, 1)
        ps = np.stack([hd[0] * (1 - u) + n0[0] * u + x, y, zz], 1)
        if down > 0:
            c = n0 + np.array([0, 0.075, 0.01])
            al = -down * 1.95 * np.clip((1 - u) / 0.75, 0, 1) ** 0.7
            d = ps - c
            ca, sa = np.cos(al), np.sin(al)
            ps = c + np.stack(
                [
                    d[:, 0] * (1 + 0.25 * down * (1 - u)),
                    d[:, 1] * ca - d[:, 2] * sa + 0.02 * down,
                    d[:, 1] * sa + d[:, 2] * ca,
                ],
                1,
            )
        return ps

    rec = ss.add(
        name=name,
        panel=whole,
        place=place,
        weld=[
            (p.tag["back"], g.tag["r1"] + 2 * n),
            (p.tag["top"], g.tag["r2"] + 2 * n),
            (p.tag["back"] + n, g.tag["l1"][::-1] + 2 * n),
            (p.tag["top"] + n, g.tag["l2"][::-1] + 2 * n),
        ],
        mass=mass,
        bend=bend,
        layer=layer,
    )
    tot = dp + low / 2
    for ids, arc in ((p.tag["neck"], q[p.tag["neck"], 0]), (p.tag["neck"] + n, -q[p.tag["neck"], 0])):
        sg = 1 if arc.sum() >= 0 else -1
        ss.fasten(rec, ids, neck_ring(sg * PI * 0.965 * (1 - np.abs(arc) / tot), ring, 0.0))
    ss.fasten(rec, g.tag["nape"] + 2 * n, neck_ring(-gs[g.tag["nape"], 0] / tot * PI * 0.965 * -1, ring, 0.0))
    rec.face = np.concatenate([p.tag["face"][::-1], g.tag["brow"][::-1] + 2 * n, p.tag["face"] + n])
    return rec

def skirt(
    s: Suit,
    o: Pose,
    length: float = 0.83,
    waist: float = 0.96,
    hem: float = 2.35,
    h: float = 0.0185,
    mass: float = 0.40,
    bend: float = 0.8,
    name: str = "robe",
    z: float = 0.06,
    rx: float = 0.158,
    ry: float = 0.128,
) -> Piece:
    """lower part of the robe: a closed ring sector, gathered at the belt"""
    ang = (hem - waist) / length
    r0 = waist / ang
    p = sector(r0, r0 + length, ang, h)

    def ringf(a: F64) -> Hold:
        def f(o: Pose) -> F64:
            os, r = o.waist
            kk = (0.42 + 0.58 * (o.k - 0.35) / 0.65) * 1.0
            return os + np.stack([rx * kk * np.sin(a), 0.004 + ry * kk * np.cos(a), z - 0.13 + 0 * a], 1) @ r.T

        return f

    def place(q: F64) -> F64:
        r = np.hypot(q[:, 0], q[:, 1])
        a = np.arctan2(q[:, 0], -q[:, 1]) / ang * 2 * PI
        b = ringf(a)(o)
        sb = ang / (2 * PI)
        d = r - r0
        w = 0.004 * np.sin(a * 11 + 0.7) * np.clip(d / 0.2, 0, 1)
        return b + np.c_[np.stack([np.sin(a), np.cos(a)], 1) * (d * sb + w)[:, None], -d * math.sqrt(1 - sb * sb)]

    rec = s.add(name, p, place, [(p.tag["left"][::-1], p.tag["right"])], mass=mass, bend=bend)
    ids = p.tag["neck"]
    q = p.p[ids]
    a = np.arctan2(q[:, 0], -q[:, 1]) / ang * 2 * PI
    s.fasten(rec, ids, ringf(a))
    return rec

def bodice(
    s: Suit,
    o: Pose,
    h: float = 0.018,
    length: float = 0.375,
    top: float = 1.02,
    hem: float = 1.10,
    mass: float = 0.36,
    bend: float = 0.7,
    name: str = "bodice",
    ws: float = 1.0,
    b: float = 1.0,
) -> Piece:
    """upper part of the robe between the belt and the arms, a little too long so that it blouses over the belt"""
    ang = max(0.02, (hem - top) / length)
    r0 = top / ang
    p = sector(r0, r0 + length, ang, h)

    def ringf(a: F64, w: Literal["top", "low"]) -> Hold:
        def f(o: Pose) -> F64:
            k = 0.42 + 0.58 * (o.k - 0.35) / 0.65
            if w == "top":
                os, r = o.chest
                ps = np.stack([0.170 * ws * k * np.sin(a), 0.000 + 0.116 * b**0.5 * k * np.cos(a), 0.075 + 0 * a], 1)
            else:
                os, r = o.waist
                ps = np.stack([0.160 * b * k * np.sin(a), 0.004 + 0.130 * b * k * np.cos(a), -0.068 + 0 * a], 1)
            return os + ps @ r.T

        return f

    def place(q: F64) -> F64:
        r = np.hypot(q[:, 0], q[:, 1])
        a = np.arctan2(q[:, 0], -q[:, 1]) / ang * 2 * PI
        u = ((r - r0) / length)[:, None]
        return (
            ringf(a, "top")(o) * (1 - u)
            + ringf(a, "low")(o) * u
            + np.c_[np.stack([np.sin(a), np.cos(a)], 1) * (0.03 * np.sin(PI * u)), 0 * u]
        )

    rec = s.add(name, p, place, [(p.tag["left"][::-1], p.tag["right"])], mass=mass, bend=bend)

    def hold(ids: Ints, w: Literal["top", "low"]) -> None:
        q = p.p[ids]
        s.fasten(rec, ids, ringf(np.arctan2(q[:, 0], -q[:, 1]) / ang * 2 * PI, w))

    hold(p.tag["neck"], "top")
    hold(p.tag["hem"], "low")
    return rec

def sleeve(
    ss: Suit,
    o: Pose,
    side: Side = "R",
    length: float = 0.57,
    top: float = 0.40,
    cuff: float = 0.52,
    h: float = 0.015,
    mass: float = 0.36,
    bend: float = 0.7,
) -> Piece:
    """a wide tube from the shoulder to the wrist, hangs from the raised forearm"""
    ang = max(0.02, (cuff - top) / length)
    r0 = top / ang
    p = sector(r0, r0 + length, ang, h)

    def ringf(a: F64, t0: float = 0.085) -> Hold:
        def f(o: Pose) -> F64:
            s, e, _w = o.arm(side)
            fs = frame_to(s - e, (0, 1, 0))
            k = 0.45 + 0.55 * (o.k - 0.35) / 0.65
            return (
                s
                + (e - s) / np.linalg.norm(e - s) * t0
                + (np.stack([0.054 * k * np.sin(a), 0.054 * k * np.cos(a), 0 * a], 1)) @ fs.T
            )

        return f

    def place(q: F64) -> F64:
        r = np.hypot(q[:, 0], q[:, 1])
        a = np.arctan2(q[:, 0], -q[:, 1]) / ang * 2 * PI
        t = (r - r0) + 0.085
        s, e, w = o.arm(side)
        la = np.linalg.norm(e - s)
        lb = np.linalg.norm(w - e)
        f = frame_to(s - e, (0, 1, 0))
        g = frame_to(e - w, (0, 1, 0))
        r_ = (top + (cuff - top) * (r - r0) / length) / (2 * PI) * 0.98
        loc = np.stack([r_ * np.sin(a), r_ * np.cos(a), 0 * a], 1)
        c1 = s + (e - s) / la * np.minimum(t, la)[:, None]
        c2 = c1 + (w - e) / lb * np.maximum(t - la, 0)[:, None]
        m = np.clip((t - la + 0.06) / 0.12, 0, 1)[:, None]
        return c2 + loc @ f.T * (1 - m) + loc @ g.T * m

    rec = ss.add("sleeve" + side, p, place, [(p.tag["left"][::-1], p.tag["right"])], mass=mass, bend=bend)
    ids = p.tag["neck"]
    q = p.p[ids]
    a = np.arctan2(q[:, 0], -q[:, 1]) / ang * 2 * PI
    ss.fasten(rec, ids, ringf(a))
    return rec

def scarf(
    s: Suit,
    o: Pose,
    w: float = 0.34,
    turns: float = 2.1,
    length: float = 2.35,
    h: float = 0.0150,
    mass: float = 0.34,
    bend: float = 0.6,
    name: str = "scarf",
    start: float = 2.4,
    layer: int = 5,
    r: float = 0.125,
    z: float = 0.09,
) -> Piece:
    """a long woollen cloth wound round the neck, ends hang down"""
    p = rect(w, length, h)
    n = o.neck.at

    def place(q: F64) -> F64:
        u = q[:, 1] / length
        hang = 0.30
        t = np.clip((u - 0.10) / (1 - hang - 0.10), 0, 1)
        a = start + t * turns * 2 * PI
        rad = r + 0.026 * t * turns + 0.012 * np.sin(3 * a)
        rise = z - 0.02 * t
        x = q[:, 0] / w
        lo = np.clip((0.10 - u) / 0.10, 0, 1) * 0.24 + np.clip((u - (1 - hang)) / hang, 0, 1) * hang * length * 0.92
        out = np.clip((u - (1 - hang)) / hang, 0, 1)
        ps = np.stack([rad * np.sin(a), 0.012 + rad * np.cos(a) * 0.95, rise - x * w * 0.80 - lo], 1)
        k = 1 + 0.30 * (x + 0.5) * (1 - out)
        return n + ps * np.stack([k, k, np.ones_like(k)], 1)

    rec = s.add(name, p, place, mass=mass, bend=bend, layer=layer)
    near = np.abs(p.p[:, 0]) < 0.02
    ids = np.nonzero(near & (p.p[:, 1] > 0.12 * length) & (p.p[:, 1] < 0.62 * length))[0]
    ids = ids[::7]
    qs = place(p.p[ids]) - n

    def hold(o: Pose) -> F64:
        return o.neck.at + (qs * np.array([0.92, 0.92, 0.62])) @ o.neck.turn.T

    s.fasten(rec, ids, hold)
    return rec

def shawl(
    s: Suit,
    o: Pose,
    w: float = 0.62,
    length: float = 1.75,
    side: int = 1,
    h: float = 0.0165,
    mass: float = 0.42,
    bend: float = 0.8,
    name: str = "shawl",
    x0: float = 0.055,
    front: float = 0.46,
) -> Piece:
    """a blanket laid over one shoulder: front end down the chest, the longer end down the back"""
    p = rect(w, length, h)
    n = o.neck.at
    top = n[2] + 0.06
    f0 = length * front

    def place(q: F64) -> F64:
        d = q[:, 1] - f0
        y = np.where(np.abs(d) < 0.10, d * 0.95, np.sign(d) * (0.095 + (np.abs(d) - 0.10) * 0.16))
        z = (
            top
            - np.where(np.abs(d) < 0.10, 0.02 * (d / 0.10) ** 2, 0.02 + (np.abs(d) - 0.10) * 0.985)
            - 0.42 * np.clip(q[:, 0] + w / 2, 0, None) * 0.0
        )
        x = side * (x0 + (q[:, 0] + w / 2) * 0.92)
        return np.stack([n[0] + x, n[1] + 0.012 + y, z - 0.10 * (q[:, 0] + w / 2)], 1)

    rec = s.add(name, p, place, mass=mass, bend=bend, layer=5)
    ids = np.nonzero((np.abs(p.p[:, 1] - f0) < 0.05) & (p.p[:, 0] < -w / 2 + 0.10))[0][::4]
    qs = place(p.p[ids]) - n

    def hold(o: Pose) -> F64:
        return o.neck.at + (qs + np.array([0, 0, -0.030])) @ o.neck.turn.T

    s.fasten(rec, ids, hold)
    return rec

def veil(
    s: Suit,
    o: Pose,
    w: float = 0.60,
    length: float = 1.50,
    h: float = 0.0145,
    mass: float = 0.30,
    bend: float = 0.55,
    name: str = "veil",
    off: float = 0.02,
) -> Piece:
    """a cloth laid over the head: w from the brow to the back, length from the left end over the head to the right end;
    frames the face and falls on the shoulders"""
    p = rect(length, w, h)
    hd = o.head.at

    def place(q: F64) -> F64:
        x = q[:, 0] + off
        v = q[:, 1]
        r = 0.112
        a = np.clip(np.abs(x) / r, 0, PI / 2)
        d = np.maximum(0, np.abs(x) - r * PI / 2)
        xs = np.sign(x) * (r * np.sin(a) + d * 0.10)
        z = hd[2] + 0.030 + r * np.cos(a) - d * 0.995
        ys = hd[1] - 0.112 + np.minimum(v, 0.17) + np.maximum(0, v - 0.17) * 0.45
        z = z - np.maximum(0, v - 0.17) * 0.89 * np.cos(a) - 0.02 * np.clip(1 - v / 0.05, 0, 1) * 0
        return np.stack([hd[0] + xs, ys, z], 1)

    rec = s.add(name, p, place, mass=mass, bend=bend, layer=5)
    q = p.p
    ids = np.nonzero((np.abs(q[:, 0] + off) < 0.10) & (q[:, 1] > 0.004) & (q[:, 1] < 0.10))[0][::5]
    x = q[ids, 0] + off
    y = -0.104 + q[ids, 1] * 0.95
    qs = np.stack(
        [
            x * 0.93,
            y,
            0.020 + np.sqrt(np.maximum(1e-4, 0.104**2 - (x * 0.86) ** 2 - (np.maximum(0, -0.02 - y) * 0.55) ** 2)),
        ],
        1,
    )

    def hold(o: Pose) -> F64:
        return o.head.at + (qs * (0.60 + 0.40 * (o.k - 0.35) / 0.65)) @ o.head.turn.T

    s.fasten(rec, ids, hold)
    return rec
