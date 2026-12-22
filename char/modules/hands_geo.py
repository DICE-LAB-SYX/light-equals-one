from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
import hashlib
import math
import os
from typing import Final, NamedTuple, final

from char.lib.catmull import smooth_path
from common.kinds import F64, Fingers, Ints, Point, Row
from common.paths import ROOT

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

FINGERS: Final[tuple[str, str, str, str, str]] = ("thumb", "index", "middle", "ring", "pinky")
W: Final[F64] = np.array([0.272, -0.006, 0.925])
EL: Final[F64] = np.array([0.196, 0.014, 1.130])  # wrist and elbow (left)

def unit(v: Row) -> F64:
    return np.asarray(v, float) / np.linalg.norm(v)

FDIR: Final[Point] = (0.625, -0.070, -0.777)
# direction of the flat hand and of its palm in the rest pose: wrist raised, fingers dropping
PALM: Final[Point] = (-0.785, 0.150, -0.600)

def _axes() -> F64:
    along = unit(FDIR)
    up = -np.array(PALM)
    up = unit(up - along * up.dot(along))
    return np.stack([along, np.cross(along, up), up], 1)

M: Final[F64] = _axes()  # hand space -> metres in armature space
FA: Final[F64] = unit((EL - W) @ M)  # towards the elbow, in hand space

def world(p: Row) -> F64:
    return W + np.asarray(p, float) @ M.T

# ---------------------------------------------------------------- skeleton of the resting hand
# flexion of the joints in the rest pose (MCP, PIP, DIP) and sideways spread, degrees. The thumb is measured from its
# rest pose
REST_CURL: Final[Fingers] = {
    "thumb": (0, 0, 0, 0),
    "index": (22, 13, 7, 2.5),
    "middle": (29, 16, 9, 0),
    "ring": (33, 18, 10, 2.5),
    "pinky": (33, 18, 10, 6),
}
# knuckles
BASE: Final[dict[str, Point]] = {
    "index": (0.0715, 0.0214, 0.0004),
    "middle": (0.0742, 0.0066, 0.0018),
    "ring": (0.0708, -0.0083, 0.0006),
    "pinky": (0.0642, -0.0216, -0.0020),
}
LEN: Final[dict[str, tuple[float, float, float]]] = {
    "index": (0.0365, 0.0225, 0.0190),
    "middle": (0.0405, 0.0255, 0.0200),
    "ring": (0.0370, 0.0238, 0.0195),
    "pinky": (0.0290, 0.0178, 0.0170),
}
THUMB: Final[list[Point]] = [
    (0.0140, 0.0150, -0.0060),
    (0.0440, 0.0320, -0.0180),
    (0.0730, 0.0410, -0.0275),
    (0.0985, 0.0450, -0.0345),
]
THUMB_BACK: Final[Point] = (-0.10, 0.80, 0.52)

class Joints(NamedTuple):
    """a finger at rest in hand space: its joints, direction and palm-side normal of every phalanx"""

    at: F64
    along: F64
    palm: F64

def joints(f: str) -> Joints:
    if f == "thumb":
        js = np.array(THUMB)
        ds = np.diff(js, axis=0)
        ds /= np.linalg.norm(ds, axis=1, keepdims=True)
        n = -unit(THUMB_BACK)
        return Joints(js, ds, np.array([unit(n - d * n.dot(d)) for d in ds]))
    s = math.radians(REST_CURL[f][3]) * (1 if f == "index" else -1)
    fw = np.array([math.cos(s), math.sin(s), 0])
    pn = np.array([0, 0, -1.0])
    a = np.radians(np.cumsum(REST_CURL[f][:3]))
    ds = np.array([fw * math.cos(x) + pn * math.sin(x) for x in a])
    ns = np.array([pn * math.cos(x) - fw * math.sin(x) for x in a])
    way: list[F64] = [np.array(BASE[f])]
    for d, item in zip(ds, LEN[f], strict=True):
        way.append(way[-1] + d * item)
    return Joints(np.array(way), ds, ns)

SK: Final[dict[str, Joints]] = {f: joints(f) for f in FINGERS}
# ---------------------------------------------------------------- the fingers
# section by section, millimetres: t, half width, half height towards the back and towards the belly. t counts joints:
# 0 knuckle, 1 and 2 the joints, 3 the tip
PROF: Final[dict[str, list[tuple[float, float, float, float]]]] = {
    "finger": [
        (0.0, 7.5, 6.45, 8.4),
        (0.30, 7.1, 6.45, 7.9),
        (0.52, 6.85, 6.35, 7.5),
        (0.76, 6.55, 6.15, 6.8),
        (0.92, 6.5, 6.35, 6.15),
        (1.0, 6.55, 6.6, 5.9),
        (1.10, 6.45, 6.35, 5.9),
        (1.34, 6.0, 5.7, 6.3),
        (1.62, 5.75, 5.45, 6.05),
        (1.88, 5.65, 5.45, 5.35),
        (2.0, 5.7, 5.55, 5.1),
        (2.14, 5.6, 5.2, 5.3),
        (2.42, 5.4, 4.40, 5.95),
        (2.62, 4.85, 3.75, 5.45),
        (2.80, 3.95, 3.02, 4.2),
    ],
    "thumb": [
        (0.0, 9.5, 8.6, 10.0),
        (0.50, 9.3, 7.9, 11.0),
        (0.85, 8.6, 7.6, 9.6),
        (1.0, 8.3, 7.7, 8.7),
        (1.18, 7.8, 7.2, 8.2),
        (1.5, 7.05, 6.5, 7.6),
        (1.85, 6.8, 6.45, 6.6),
        (2.0, 6.95, 6.6, 6.15),
        (2.15, 6.95, 6.2, 6.6),
        (2.45, 6.65, 5.0, 7.3),
        (2.68, 5.8, 4.2, 6.7),
        (2.84, 4.7, 3.4, 5.4),
    ],
}
SIZE: Final[dict[str, float]] = {"thumb": 1.0, "index": 0.985, "middle": 1.0, "ring": 0.935, "pinky": 0.80}
# CAP: how far the rounded end reaches past the last section
CAP: Final[dict[str, float]] = {"thumb": 0.0046, "index": 0.0042, "middle": 0.0043, "ring": 0.0041, "pinky": 0.0036}
LIFT: Final[dict[str, float]] = {
    "thumb": 0.0014,
    "index": 0.0009,
    "middle": 0.0009,
    "ring": 0.0008,
    "pinky": 0.0008,
}  # the tip turns up
# no finger is perfectly straight: middle joint outwards, tip towards the middle finger
BOW: Final[dict[str, tuple[float, float]]] = {
    "thumb": (0, 0),
    "index": (0.0004, -0.0006),
    "middle": (0, -0.0002),
    "ring": (-0.0002, 0.0004),
    "pinky": (-0.0004, 0.0007),
}

def pch(x: F64, xp: Row, fp: Row) -> F64:
    return PchipInterpolator(xp, fp)(x)

class Place(NamedTuple):
    """points as a finger sees them: t joints along it, side (towards the thumb), up (towards the back), past (along,
    only beyond the ends); the nearest place of its centre line is the fraction h after sample i, v leads from there to
    the point"""

    t: F64
    side: F64
    up: F64
    past: F64
    i: Ints
    h: F64
    v: F64

@final
class Tube:
    """a finger: centre line with frames and half axes at every sample"""

    def __init__(self, f: str) -> None:
        js, d, ns = SK[f]
        cap = CAP[f]
        ps: F64 = np.array([js[0], js[1], js[2], js[3] - d[2] * cap])
        first: F64 = ps[0]
        way = [first]
        r = 0.17
        for a, b, c in ((ps[0], ps[1], ps[2]), (ps[1], ps[2], ps[3])):
            way += [
                b + (a - b) * r * 1.6,
                b + (a - b) * r * 0.55 * 0.5,
                b + (c - b) * r * 0.55 * 0.5,
                b + (c - b) * r * 1.6,
            ]
        q = smooth_path(np.array([*way, ps[3]]), 140)
        ls = np.concatenate([np.zeros(1), np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        i1, i2 = (int(np.argmin(((q - ps[k : k + 1]) ** 2).sum(1))) for k in (1, 2))
        tl = float(np.linalg.norm(np.diff(ps[2:], axis=0)) / np.linalg.norm(np.diff(js[2:], axis=0)))
        self.t: F64 = np.interp(ls, [0, ls[i1], ls[i2], ls[-1]], [0, 1, 2, 2 + tl])
        self.line: F64 = ls
        ts: F64 = np.gradient(q, axis=0)
        ts /= np.linalg.norm(ts, axis=1, keepdims=True)
        turns = np.concatenate([ns[:1], ns, ns[2:3]])
        n = np.stack([np.interp(self.t, [0, 0.5, 1.5, 2.5, 3], turns[:, k]) for k in range(3)], 1)
        bs = -(n - ts * (n * ts).sum(1, keepdims=True))
        bs /= np.linalg.norm(bs, axis=1, keepdims=True)
        s_all = np.cross(bs, ts)
        if f != "thumb":
            s_all *= np.sign(s_all[:, 1:2])
        up = pch(self.t, [0, 1, 2, 2.35, 2.6, 3], [0, 0, 0, 0.10, 0.42, 1.0]) * LIFT[f]
        bw = (
            pch(self.t, [0, 1, 2, 3], [0, 1.0, 0.6, 0]) * BOW[f][0]
            + pch(self.t, [0, 1, 2, 3], [0, 0, 0.25, 1.0]) * BOW[f][1]
        )
        q = q + bs * up[:, None] + s_all * bw[:, None]
        ts = np.gradient(q, axis=0)
        ts /= np.linalg.norm(ts, axis=1, keepdims=True)
        bs = bs - ts * (bs * ts).sum(1, keepdims=True)
        bs /= np.linalg.norm(bs, axis=1, keepdims=True)
        s_all = s_all - ts * (s_all * ts).sum(1, keepdims=True) - bs * (s_all * bs).sum(1, keepdims=True)
        s_all /= np.linalg.norm(s_all, axis=1, keepdims=True)
        a_all = np.array(PROF["thumb" if f == "thumb" else "finger"])
        k = SIZE[f] * 1e-3
        self.centers: F64 = q
        self.tangents: F64 = ts
        self.backs: F64 = bs
        self.sides: F64 = s_all
        # half width, half height towards the back and towards the palm
        w, hd, hp = (pch(np.clip(self.t, a_all[0, 0], a_all[-1, 0]), a_all[:, 0], a_all[:, j]) * k for j in (1, 2, 3))
        self.w: F64 = w
        self.hd: F64 = hd
        self.hp: F64 = hp
        self.cap: float = cap
        self.tree: cKDTree = cKDTree(q)
        self.lo: F64 = q.min(0) - 0.030
        self.hi: F64 = q.max(0) + 0.030

    def near(self, xs: F64) -> tuple[Ints, F64]:
        """nearest place on the centre line -> index and fraction"""
        _, i = self.tree.query(xs)
        n = len(self.centers)
        best = np.full(len(xs), 9.0)
        bi = np.zeros(len(xs), int)
        bh = np.zeros(len(xs))
        for o in (-1, 0):
            j = np.clip(i + o, 0, n - 2)
            e: F64 = self.centers[j + 1] - self.centers[j]
            h = np.clip(((xs - self.centers[j]) * e).sum(1) / (e * e).sum(1), 0, 1)
            d = ((xs - self.centers[j] - h[:, None] * e) ** 2).sum(1)
            m = d < best
            best[m] = d[m]
            bi[m] = j[m]
            bh[m] = h[m]
        return bi, bh

    def at(self, arr: F64, i: Ints, h: F64) -> F64:
        return (
            arr[i] * (1 - h) + arr[i + 1] * h if arr.ndim == 1 else arr[i] * (1 - h)[:, None] + arr[i + 1] * h[:, None]
        )

    def coords(self, xs: F64) -> Place:
        i, h = self.near(xs)
        v = xs - self.at(self.centers, i, h)
        return Place(
            t=self.at(self.t, i, h),
            side=(v * self.at(self.sides, i, h)).sum(1),
            up=(v * self.at(self.backs, i, h)).sum(1),
            past=(v * self.at(self.tangents, i, h)).sum(1),
            i=i,
            h=h,
            v=v,
        )

    def dist(self, xs: F64) -> F64:
        _t, x, y, z, i, h, v = self.coords(xs)
        w, hd, hp = self.at(self.w, i, h), self.at(self.hd, i, h), self.at(self.hp, i, h)
        hs = np.where(y > 0, hd, hp)
        p = np.where(y > 0, 2.45, 2.12)
        q = ((np.abs(x) / w) ** p + (np.abs(y) / hs) ** p) ** (1 / p)
        ls = np.where((i == len(self.centers) - 2) & (h >= 1), self.cap, np.where((i == 0) & (h <= 0), w, 1e9))
        q = np.sqrt(q * q + (z / ls) ** 2) + 1e-9
        r = np.sqrt((v * v).sum(1))
        return r * (1 - 1 / np.maximum(q, 1e-3))

TUBE: Final[dict[str, Tube]] = {f: Tube(f) for f in FINGERS}

# ---------------------------------------------------------------- implicit surface
def cone(ps: F64, arr: Row, bs: Row, ra: float, rb: float) -> F64:
    a = np.asarray(arr, float)
    d = np.asarray(bs, float) - a
    h = np.clip((ps - a) @ d / d.dot(d), 0, 1)
    q = ps - a - h[:, None] * d
    return np.sqrt((q * q).sum(1)) - (ra + (rb - ra) * h)

def egg(ps: F64, c: Point, r: Point, ax: Point | None = None) -> F64:
    """ellipsoid; ax: direction of its first axis (the second stays in the plane of the palm)"""
    half = np.asarray(r, float)
    q = ps - np.asarray(c, float)
    if ax is not None:
        u = unit(ax)
        v = np.cross((0, 0, 1.0), u)
        v = unit(v)
        q = np.stack([q @ u, q @ v, q @ np.cross(u, v)], 1)
    q = q / half
    k = np.sqrt((q * q).sum(1)) + 1e-9
    g = np.sqrt(((q / half) ** 2).sum(1)) + 1e-9
    return k * (k - 1) / g

def smin(a: F64, b: F64, k: float) -> F64:
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25

def finger(ps: F64, f: str) -> F64:
    t = TUBE[f]
    d = np.full(len(ps), 0.05)
    m = ((ps > t.lo) & (ps < t.hi)).all(1)
    if m.any():
        d[m] = np.minimum(t.dist(ps[m]), 0.05)
    return d

def palm(ps: F64) -> F64:
    d, *others = (
        cone(ps, w0, np.array(BASE[f]) - np.array([0.0060, 0, 0.0007]), r0, r1)
        for f, w0, r0, r1 in (
            ("index", (0.006, 0.0105, 0.0010), 0.0090, 0.0078),
            ("middle", (0.004, 0.0040, 0.0026), 0.0096, 0.0080),
            ("ring", (0.004, -0.0040, 0.0020), 0.0094, 0.0076),
            ("pinky", (0.006, -0.0105, -0.0004), 0.0088, 0.0066),
        )
    )
    for q in others:
        d = smin(d, q, 0.0100)
    d = smin(d, egg(ps, (0.0465, 0.0010, -0.0050), (0.0300, 0.0215, 0.0085)), 0.008)
    # ball of the thumb
    d = smin(d, egg(ps, (0.0320, 0.0205, -0.0135), (0.0275, 0.0122, 0.0112), (0.82, 0.46, -0.30)), 0.0085)
    # ball of the little finger
    d = smin(d, egg(ps, (0.0290, -0.0178, -0.0075), (0.0275, 0.0098, 0.0092), (1.0, -0.10, 0.0)), 0.0085)
    # muscle between thumb and forefinger
    d = smin(d, egg(ps, (0.0360, 0.0215, -0.0030), (0.0200, 0.0085, 0.0072), (0.86, 0.50, -0.10)), 0.011)
    q = ps * np.array([1, 1, 1.32])
    t = np.array([1, 1, 1.32])
    w = cone(q, FA * 0.064 * t, FA * 0.030 * t, 0.0225, 0.0205)
    w = smin(w, cone(q, FA * 0.030 * t, FA * 0.008 * t, 0.0205, 0.0178), 0.010)
    w = smin(w, cone(q, FA * 0.008 * t, (0.008, 0, 0), 0.0178, 0.0180), 0.010) / 1.12
    d = smin(d, w, 0.0150)
    # webs: a soft saddle between the roots of two fingers
    for f, g, along, up in (
        ("index", "middle", 0.0074, -0.0008),
        ("middle", "ring", 0.0074, -0.0010),
        ("ring", "pinky", 0.0070, -0.0010),
    ):
        a, b = (SK[k].at[0] + SK[k].along[0] * along + np.array([0, 0, up]) for k in (f, g))
        d = smin(d, cone(ps, a, b, 0.0036, 0.0036), 0.0065)
    return d

class Stroke(NamedTuple):
    """one stroke of the sculpting brush: centre line, reach, height along it (one number: the same everywhere), in
    metres. It raises (+) or presses in (-) the skin within that reach; lo, hi: the box beyond which it does nothing"""

    path: F64
    reach: float
    height: F64
    tree: cKDTree
    lo: F64
    hi: F64

def _k(f: str, da: float = 0.0, db: float = 0.0, dc: float = 0.0) -> F64:
    return np.array(BASE[f]) + np.array([da, db, dc])

def strokes() -> list[Stroke]:
    xs: list[Stroke] = []

    def add(pts: F64 | Sequence[Row], r: float, h: float | tuple[float, ...], n: int = 40) -> None:
        """r in mm, h in mm at start / middle / end"""
        p: F64 = np.array(pts, float)
        p = smooth_path(p, n) if len(p) > 1 else p
        reach = r * 1e-3
        xs.append(
            Stroke(
                path=p,
                reach=reach,
                height=np.atleast_1d(np.asarray(h, float)) * 1e-3,
                tree=cKDTree(p),
                lo=p.min(0) - 3.2 * reach,
                hi=p.max(0) + 3.2 * reach,
            )
        )

    # back of the hand: tendons fan out to the knuckles, valleys between the knuckles, the knuckles themselves
    for f, w in (
        ("index", (0.010, 0.0050, 0.0195)),
        ("middle", (0.008, 0.0020, 0.0205)),
        ("ring", (0.008, -0.0015, 0.0200)),
        ("pinky", (0.010, -0.0050, 0.0180)),
    ):
        b = _k(f, -0.0085, 0, 0.0082)
        between = np.array(w) * 0.5 + b * 0.5 + np.array([0, 0, -0.0010])
        add([w, between, b], 3.4, (0.05, 0.40, 0.70 if f == "middle" else 0.90))
    for f, h in (("index", 0.12), ("middle", 0.20), ("ring", 0.16), ("pinky", 0.25)):
        add([_k(f, -0.001, 0, 0.0090)], 5.0, h)
    for f, g in (("index", "middle"), ("middle", "ring"), ("ring", "pinky")):
        m = (_k(f) + _k(g)) / 2
        add(
            pts=[
                m + np.array([0.007, 0, 0.0070]),
                m + np.array([-0.005, 0, 0.0090]),
                m + np.array([-0.022, 0, 0.0110]),
            ],
            r=4.2,
            h=(-0.20, -0.05, 0.10) if f == "index" else (-0.16, 0.25, 0.25) if f == "middle" else (-0.20, -0.10, 0.05),
        )
    add([(-0.0125, -0.0150, 0.0135)], 6.0, 1.3)  # the end of the ulna
    # palm: hollow, pads under the fingers
    add(
        pts=[(0.060, 0.004, -0.0140), (0.047, 0.001, -0.0145), (0.030, -0.003, -0.0165), (0.016, -0.003, -0.0180)],
        r=8.5,
        h=(-1.0, -2.1, -0.9),
    )
    for pts, r, h in (
        (
            [
                (0.0612, 0.0312),
                (0.0572, 0.0225),
                (0.0500, 0.0148),
                (0.0405, 0.0092),
                (0.0300, 0.0060),
                (0.0195, 0.0047),
                (0.0105, 0.0058),
            ],
            1.7,
            (-0.75, -0.80, -0.65, -0.45, -0.15),
        ),
        (
            [(0.0628, 0.0300), (0.0592, 0.0190), (0.0548, 0.0080), (0.0494, -0.0035), (0.0436, -0.0125)],
            1.5,
            (-0.50, -0.50, -0.30, -0.05),
        ),
        (
            [
                (0.0552, -0.0296),
                (0.0572, -0.0225),
                (0.0606, -0.0115),
                (0.0644, -0.0010),
                (0.0692, 0.0072),
                (0.0752, 0.0122),
            ],
            1.6,
            (-0.06, -0.55, -0.50, -0.30, -0.05),
        ),
    ):
        q = np.array([(x, y, -0.0145) for x, y in pts])
        for _ in range(8):
            q[:, 2] += np.clip(palm(q), -0.004, 0.004) * 0.9
        add(q, r, h, 80)
    for p, h in (
        ((0.0725, 0.0140, -0.0130), 1.2),
        ((0.0735, -0.0010, -0.0128), 1.25),
        ((0.0690, -0.0150, -0.0135), 1.2),
    ):
        add([p], 5.2, h)
    return xs

STR: Final[list[Stroke]] = strokes()

def sculpt(ps: F64) -> F64:
    o = np.zeros(len(ps))
    for s in STR:
        m = ((ps > s.lo) & (ps < s.hi)).all(1)
        if not m.any():
            continue
        d, i = s.tree.query(ps[m])
        n = len(s.path)
        a = s.height
        if len(a) > 1:
            a = pch(np.arange(n) / max(1, n - 1), np.linspace(0, 1, len(a)), a)[i]
        x = d / s.reach
        o[m] += a * np.exp(-0.5 * x * x) * (x < 3.2)
    return o

KF: Final[dict[str, float]] = {"thumb": 0.0150, "index": 0.0072, "middle": 0.0072, "ring": 0.0070, "pinky": 0.0066}

def field(ps: F64) -> tuple[F64, F64, dict[str, F64]]:
    """signed distance-like field and per-finger distances"""
    b = palm(ps)
    ds = {f: finger(ps, f) for f in FINGERS}
    o, *others = (smin(b, ds[f], KF[f]) for f in FINGERS)
    for q in others:
        o = smin(o, q, 0.0008)
    return o - sculpt(ps), b, ds

def slope(ps: F64, e: float = 2e-4) -> F64:
    """which way the field rises, and how fast"""
    return np.stack([field(ps + e * np.eye(3)[k])[0] - field(ps - e * np.eye(3)[k])[0] for k in range(3)], 1) / (2 * e)

def nets(fn: Callable[[F64], F64], lo: F64, hi: F64, h: float) -> tuple[F64, Ints]:
    """surface nets: quads, one vertex per cell that the surface crosses. The field is only computed near the surface
    (a coarse grid shows where that is)"""
    ax: list[F64] = [np.arange(float(item), float(u) + h, h) for item, u in zip(lo, hi, strict=True)]
    n = [len(a) for a in ax]
    hs = h * 4
    cx: list[F64] = [np.arange(float(item), float(u) + 2 * hs, hs) for item, u in zip(lo, hi, strict=True)]
    cn = [len(a) for a in cx]
    cg = np.stack(np.meshgrid(*cx, indexing="ij"), -1).reshape(-1, 3)
    cs = np.concatenate([fn(g) for g in np.array_split(cg, max(1, len(cg) // 200000))]).reshape(cn)
    near = np.empty(n, np.float32)
    ix = [(a - float(item)) / hs for a, item in zip(ax, lo, strict=True)]
    for i in range(n[0]):
        g = np.stack(np.meshgrid(ix[0][i : i + 1], ix[1], ix[2], indexing="ij")).reshape(3, -1)
        near[i] = map_coordinates(cs, g, order=1).reshape(n[1:])
    m = np.abs(near) < hs * 1.15
    i_all = np.argwhere(m)
    gs = np.stack([ax[k][i_all[:, k]] for k in range(3)], 1)
    fs = near.astype(float)
    fs[m] = np.concatenate([fn(g) for g in np.array_split(gs, max(1, len(gs) // 200000))])
    s = fs < 0
    c = [k - 1 for k in n]
    acc = np.zeros((*c, 3))
    cnt = np.zeros(c)
    off = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]

    def cut(o: Sequence[int]) -> tuple[slice, slice, slice]:
        return (slice(o[0], n[0] - 1 + o[0]), slice(o[1], n[1] - 1 + o[1]), slice(o[2], n[2] - 1 + o[2]))

    for o in off:
        for d in range(3):
            if o[d]:
                continue
            q = list(o)
            q[d] = 1
            a, b = fs[cut(o)], fs[cut(q)]
            m = (a < 0) != (b < 0)
            t = np.where(m, a / (a - b + 1e-30), 0)
            p = np.stack([np.full(c, float(v)) for v in o], -1)
            p[..., d] += t
            acc += p * m[..., None]
            cnt += m
    i_all = np.argwhere(cnt > 0)
    ids = np.full(c, -1)
    ids[tuple(i_all.T)] = np.arange(len(i_all))
    vs = np.array(lo) + (i_all + acc[tuple(i_all.T)] / cnt[tuple(i_all.T)][:, None]) * h
    qs: list[Ints] = []
    for d, (u, v) in enumerate(((1, 2), (2, 0), (0, 1))):
        m = np.diff(s, axis=d)
        es = np.argwhere(m)
        es = es[(es[:, u] > 0) & (es[:, v] > 0) & (es[:, u] < n[u] - 1) & (es[:, v] < n[v] - 1)]
        ins = s[tuple(es.T)]
        around: list[Ints] = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            e = es.copy()
            e[:, u] += du
            e[:, v] += dv
            around.append(ids[tuple(e.T)])
        quads = np.stack(around, 1)
        qs.append(np.where(ins[:, None], quads, quads[:, ::-1]))
    return vs, np.concatenate(qs)

def edges_of(qs: Ints) -> Ints:
    es = np.concatenate([qs[:, [0, 1]], qs[:, [1, 2]], qs[:, [2, 3]], qs[:, [3, 0]]])
    return np.unique(np.sort(es, 1), axis=0)

def avg(es: Ints, xs: F64, n: int, deg: Ints | None = None) -> F64:
    """mean of the neighbours of every vertex, along the edges es"""
    deg = np.bincount(es.ravel(), minlength=n) if deg is None else deg

    def total(x: F64) -> F64:
        there: F64 = x[es[:, 1]]
        back: F64 = x[es[:, 0]]
        return np.bincount(es[:, 0], there, n) + np.bincount(es[:, 1], back, n)

    count = np.maximum(deg, 1)
    if xs.ndim == 1:
        return total(xs) / count
    return np.stack([total(xs[:, k]) for k in range(xs.shape[1])], 1) / count[:, None]

def relax(vs: F64, qs: Ints, it: int = 6) -> F64:
    """even out the grid, always returning to the surface"""
    e = edges_of(qs)
    n = len(vs)
    deg = np.bincount(e.ravel(), minlength=n)
    v = vs
    for _i in range(it):
        v = v + 0.6 * (avg(e, v, n, deg) - v)
        g = slope(v)
        d = field(v)[0]
        v = v - g * (d / ((g * g).sum(1) + 1e-9))[:, None]
    return v

# ---------------------------------------------------------------- skinning
def ss(a: float | F64, c: float | F64, x: F64) -> F64:
    t = np.clip((x - a) / (c - a), 0, 1)
    return t * t * (3 - 2 * t)

def skin_weights(ps: F64) -> dict[str, F64]:
    """hand-space points -> {bone: weight}. Every joint has a helper bone that turns half way (see bones): the back of
    a bent finger keeps its thickness and shows the corner of the bone, the belly folds.
    The wrist bends between the hand and x_wrist, a bone that points along the forearm but turns with the hand: no
    wrung skin when she turns up her palm."""
    _, b, ds = field(ps)
    d = np.stack([ds[f] for f in FINGERS], 1)
    soft = 0.0011 + 0.0019 * ss(0.086, 0.074, ps[:, 0:1])
    w = np.exp(-(d - d.min(1, keepdims=True)) / soft)
    w /= w.sum(1, keepdims=True)
    out: dict[str, F64] = {}
    fing = np.zeros(len(ps))

    def hinge(s: F64, r: float | F64, back: F64, lo: float = 0.35) -> tuple[F64, F64, F64]:
        """share of the part before, of the helper, of the part behind"""
        p = 1 - ss(-r, r * 0.06, s)
        q = ss(-r * 0.06, r, s)
        h = np.clip(1 - p - q, 0, 1)
        k = lo + (1 - lo) * back
        j = ss(-r * 0.7, r * 0.7, s)
        return p + h * (1 - k) * (1 - j), h * k, q + h * (1 - k) * j

    # between two knuckles the skin spans: it bends over a longer way, no pit when the fingers stretch
    valley = ss(0.0065, 0.0015, np.sort(d, 1)[:, 1])
    for i, f in enumerate(FINGERS):
        js, dd, _n = SK[f]
        s = [(ps - js[k]) @ unit(dd[k] + (dd[k - 1] if k else dd[k])) for k in range(3)]
        back = ss(-0.0030, 0.0035, TUBE[f].coords(ps).up)
        if f == "thumb":
            j0 = ss(-0.004, 0.024, s[0]) * ss(0.004, -0.010, (ds[f] - b))
            h0 = 0 * j0
            p0 = 1 - j0
            q0 = j0
        else:
            p0, h0, q0 = hinge(s[0], 0.0098 + 0.0085 * valley, back)
        p1, h1, q1 = hinge(s[1], 0.0072 if f == "thumb" else 0.0052, back)
        p2, h2, q2 = hinge(s[2], 0.0054 if f == "thumb" else 0.0044, back)
        g = w[:, i]
        out[f"x_{f}1"] = g * h0
        out[f + "1"] = g * q0 * p1
        out[f"x_{f}2"] = g * q0 * h1
        out[f + "2"] = g * q0 * q1 * p2
        out[f"x_{f}3"] = g * q0 * q1 * h2
        out[f + "3"] = g * q0 * q1 * q2
        fing = fing + g * (1 - p0)
    u = np.where(ps[:, 0] > 0, ps[:, 0], -(ps @ FA))
    a1 = ss(-0.026, 0.0005, u)
    a2 = ss(-0.0005, 0.021, u)
    out["hand"] = (1 - fing) * a2
    out["x_wrist"] = (1 - fing) * (1 - a1)
    out["x_half"] = (1 - fing) * np.clip(a1 - a2, 0, 1)
    return out

def spread(wt: dict[str, F64], vs: F64, fs: Ints, ns: F64, it: int = 26, back: int = 90) -> dict[str, F64]:
    """between two fingers the skin is one web: there the weights flow into each other over some millimetres, so that
    it never folds over itself when the fingers go different ways.
    On the back of the hand it spans from knuckle to knuckle like a cloth, a longer way: no crumple and no pit beside
    a finger that stretches while its neighbour bends"""
    e = edges_of(fs)
    n = len(vs)
    deg = np.bincount(e.ravel(), minlength=n)
    k = list(wt)
    xs = np.stack([wt[q] for q in k], 1)
    g = np.sort(np.stack([finger(vs, f) for f in FINGERS], 1), 1)[:, 1]
    m = (ss(0.0085, 0.0020, g) * ss(0.099, 0.088, vs[:, 0]) * ss(0.046, 0.058, vs[:, 0]))[:, None]
    top = (ss(0.0125, 0.0040, g) * ss(0.094, 0.082, vs[:, 0]) * ss(0.044, 0.054, vs[:, 0]) * ss(0.10, 0.55, ns[:, 2]))[
        :, None
    ]
    for i in range(it + back):
        k_ = m if i < it else top
        xs = xs * (1 - k_) + k_ * (0.4 * xs + 0.6 * avg(e, xs, n, deg))
    xs = np.where(xs < 0.004, 0, xs)
    xs /= xs.sum(1, keepdims=True)
    return {q: xs[:, i] for i, q in enumerate(k)}

# root (t), how far it reaches past the finger (m), half angle it covers (degrees)
NAIL: Final[dict[str, tuple[float, float, float]]] = {
    "thumb": (2.33, 0.0012, 56.0),
    "index": (2.35, 0.0012, 54.0),
    "middle": (2.35, 0.0013, 54.0),
    "ring": (2.35, 0.0012, 54.0),
    "pinky": (2.33, 0.0011, 54.0),
}

def _half(v: F64) -> F64:
    """half width of the nail along its length, 1 at the widest: a round root, nearly straight sides, an almond tip"""
    r = np.sqrt(np.clip(1 - np.clip((0.34 - v) / 0.34, 0, 1) ** 2.5, 0, 1))
    return (
        r
        * (1 - 0.34 * np.clip((v - 0.52) / 0.48, 0, 1) ** 1.9)
        * np.sqrt(np.clip(1 - np.clip((v - 0.80) / 0.20, 0, 1) ** 2.6, 0, 1))
    )

def _nail(f: str, u: F64, v: F64, lift: float | F64 = 0.0) -> F64:
    """place on the nail: u -1..1 across, v 0 root .. 1 free edge. It continues the back of the finger as a slightly
    flatter tile"""
    q = TUBE[f]
    t0, past, a_all = NAIL[f]
    whole = float(q.line[-1])
    l0 = float(np.interp(t0, q.t, q.line))
    ls = l0 + (whole + CAP[f] + past - l0) * v
    e = np.clip(ls - whole, 0, None)
    lc = np.minimum(ls, whole)

    def g(arr: F64) -> F64:
        return np.stack([np.interp(lc, q.line, arr[..., k]) for k in range(3)], -1)

    def r(arr: F64) -> F64:
        return np.interp(lc, q.line, arr)

    k = e / (CAP[f] + past)
    w, hd = r(q.w) * (1 + 0.10 * k), r(q.hd) * (1 - 0.24 * k**1.5)
    a = np.radians(a_all) * u * _half(v)
    x = w * 1.03 * np.sin(a)
    y = hd * (0.12 + 0.88 * np.cos(a)) + lift + 0.00012
    return g(q.centers) + g(q.sides) * x[..., None] + g(q.backs) * y[..., None] + g(q.tangents) * e[..., None]

def nail_edge(f: str, n: int = 90) -> F64:
    """the line where skin and nail meet, from one side round the root to the other, on the skin"""
    s = np.linspace(-1, 1, n)
    v = 0.72 * np.abs(s) ** 2.0
    p = _nail(f, np.sign(s) * 1.05, np.maximum(v, 1e-5))
    for _ in range(25):
        g = slope(p)
        d = field(p)[0]
        p = p - g * (d / ((g * g).sum(1) + 1e-9))[:, None] * 0.8
    return p

def nail(f: str, nu: int = 13, nv: int = 23) -> tuple[F64, list[tuple[int, ...]], F64]:
    """closed thin plate -> vertices, faces, uv"""
    u = np.linspace(-1, 1, nu)
    v = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, nv))
    us, qs = np.meshgrid(u, v)
    t1 = _nail(f, us, qs, 0.00016 + 0.00016 * np.sin(np.pi * np.clip(qs, 0, 1)))
    t2 = _nail(f, us * 0.985, qs * 0.996, -0.00030)
    vs = np.concatenate([t1.reshape(-1, 3), t2.reshape(-1, 3)])
    n = nu * nv
    fs: list[tuple[int, ...]] = [
        (j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i)
        for j in range(nv - 1)
        for i in range(nu - 1)
    ]
    fs += [tuple(n + k for k in q[::-1]) for q in fs]
    rim = [
        *range(nu),
        *((j + 1) * nu - 1 for j in range(1, nv)),
        *((nv - 1) * nu + i for i in range(nu - 2, -1, -1)),
        *(j * nu for j in range(nv - 2, 0, -1)),
    ]
    k = len(rim)
    fs += [(rim[i], n + rim[i], n + rim[(i + 1) % k], rim[(i + 1) % k]) for i in range(k)]
    uv = np.stack([us.ravel() * 0.5 + 0.5, qs.ravel()], 1)
    return vs, fs, np.concatenate([uv, uv])

# ---------------------------------------------------------------- frames other files need
class Grip(NamedTuple):
    """how a prop lies in the hand, in hand space: grip point, direction of the prop (its +Z), up (its +Y)"""

    at: Point
    along: Point
    up: Point

GRIP: Final[dict[str, Grip]] = {
    # the handle of blender/lib/baton.py: ball in the heel of the hand, three fingers round the belly, thumb and
    # forefinger on the waist (radius 3 mm; fitted to the skin, nothing floats, nothing cuts in)
    "baton": Grip((0.0899, 0.0216, -0.0183), (0.819, 0.571, 0.046), (0, 0, 1)),
    # an upright line of light in half open fingers (S08, S17)
    "stroke": Grip((0.1032, 0.0342, -0.0297), (0.819, 0.571, 0.046), (0, 0, 1)),
    "pen": Grip((0.0885, 0.0312, -0.0424), (-0.575, 0.101, 0.812), (0, 1, 0)),
    "petal": Grip((0.0560, 0.0020, -0.0200), (0, 0, -1), (1, 0, 0)),
    "pinch": Grip((0.0860, 0.0239, -0.0518), (0.169, -0.119, -0.978), (1, 0, 0)),
}

def _single(qs: Ints) -> bool:
    """every edge of the net has two faces at most"""
    e = np.sort(np.concatenate([qs[:, [0, 1]], qs[:, [1, 2]], qs[:, [2, 3]], qs[:, [3, 0]]]), 1)
    return bool(np.unique(e, axis=0, return_counts=True)[1].max() <= 2)

@cache
def surface(h: float = 0.00097) -> tuple[F64, Ints]:
    """skin of the left hand in hand space; kept in char/tex/hands until this file changes"""
    with open(__file__, "rb") as f:
        key = hashlib.md5(f.read() + repr(h).encode()).hexdigest()[:12]
    p = f"{ROOT}/char/tex/hands/skin_{key}.npz"
    if os.path.exists(p):
        with np.load(p) as d:
            return d["V"], d["F"]
    ps = np.concatenate([SK[f].at for f in FINGERS])
    ps = np.concatenate([ps, [FA * 0.058 + np.array(k) for k in ((0, 0.024, 0.018), (0, -0.024, -0.018))]])
    lo = np.minimum(ps.min(0), [-0.05, -0.034, -0.026]) - 0.011
    hi = np.maximum(ps.max(0), [0, 0.034, 0.018]) + 0.011

    def fn(ps: F64) -> F64:
        return field(ps)[0]

    v, qs = nets(fn, lo, hi, h)
    for k in range(1, 8):  # now and then two sheets of the net share an edge: shift the grid a little and try again
        if _single(qs):
            break
        v, qs = nets(fn, lo - k * 0.13 * h, hi, h)
    v = relax(v, qs)
    vol = np.einsum("ij,ij->i", v[qs[:, 0]], np.cross(v[qs[:, 1]] - v[qs[:, 0]], v[qs[:, 2]] - v[qs[:, 0]])).sum()
    qs = qs if vol < 0 else qs[:, ::-1]  # hand space is left-handed, so negative = outwards in the world
    keep = v @ FA < 0.054
    fs = qs[keep[qs].all(1)]
    u = np.unique(fs)
    mp = np.full(len(v), -1)
    mp[u] = np.arange(len(u))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez_compressed(p, V=v[u], F=mp[fs])
    return v[u], mp[fs]

def soft_normals(vs: F64, fs: Ints, it: int = 9, back: int = 150) -> F64:
    """Vertex normals of a relaxed copy: calm shade shapes instead of every small dent. vs in hand space. The back of
    the hand is smoothed most: a light that grazes it (S14) must not tear the shade into patches at every knuckle"""
    e = edges_of(fs)
    n = len(vs)
    fn = -np.cross(vs[fs[:, 2]] - vs[fs[:, 0]], vs[fs[:, 3]] - vs[fs[:, 1]])
    ns = np.stack([np.bincount(fs.ravel(), np.repeat(fn[:, k], 4), n) for k in range(3)], 1)
    ns /= np.linalg.norm(ns, axis=1, keepdims=True) + 1e-12
    deg = np.bincount(e.ravel(), minlength=n)
    near = ns
    for i in range(back):
        ns = 0.35 * ns + 0.65 * avg(e, ns, n, deg)
        ns /= np.linalg.norm(ns, axis=1, keepdims=True) + 1e-12
        if i == it - 1:
            near = ns.copy()
    w = (0.90 * ss(0.0, 0.45, ns[:, 2]) * ss(0.096, 0.082, vs[:, 0]))[:, None]
    ns = near * (1 - w) + ns * w
    return ns / np.linalg.norm(ns, axis=1, keepdims=True)

def webs_up(vs: F64, ns: F64, k: float = 0.80) -> F64:
    """shade normals of the webs on the back of the hand look up like the knuckles beside them, not down into the gap:
    otherwise the start of a gap turns into a dark spot as soon as two fingers bend differently (S27l)"""
    g = np.sort(np.stack([finger(vs, f) for f in FINGERS], 1), 1)[:, 1]
    w = (
        k
        * ss(0.0085, 0.0035, g)
        * ss(0.0725, 0.0790, vs[:, 0])
        * ss(0.094, 0.084, vs[:, 0])
        * ss(-0.25, 0.25, ns[:, 2])
    )[:, None]
    n = ns * (1 - w) + unit((0.30, 0, 0.95)) * w
    # one touch of light on the knuckle of the ring finger: bent beside a stretched one (S14) it would keep a dark dot
    n = n + np.outer(
        0.075 * np.exp(-(((vs[:, :2] - np.array((0.0660, -0.0072))) / 0.0040) ** 2).sum(1) / 2) * (n[:, 2] > 0),
        (0, 1.0, 0),
    )
    return n / np.linalg.norm(n, axis=1, keepdims=True)
