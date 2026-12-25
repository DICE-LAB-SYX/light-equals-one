from __future__ import annotations

from collections.abc import Callable
from functools import cache
import hashlib
from itertools import pairwise
import os
from typing import Final, NamedTuple, final

from char.lib.catmull import smooth_path
from char.modules import hands_geo as geo
from char.modules.hands_geo import FA, NAIL, SK, TUBE, Tube, field, pch, slope, smin, ss, unit
from common.kinds import F64, Bools, Ints
from common.paths import ROOT

import numpy as np

type Field = Callable[[F64], F64]

# cells of the net: over the back of a finger (and its belly), down one side, across a web; the same round the thumb
NB: Final[int] = 10
NS: Final[int] = 6
NW: Final[int] = 2
TB: Final[int] = 12
TS: Final[int] = 8
NF: Final[int] = 2 * (NB + NS)
NT: Final[int] = 2 * (TB + TS)
ND: Final[int] = 4 * NB + 3 * NW  # over the back of the hand, and as many over the palm
NC: Final[int] = 2 * (ND + NS)
ROWS: Final[int] = 88  # from the cut of the wrist to the webs
# the thumb grows out here: first row, rows, columns beyond the side of the hand on back and palm
HOLE: Final[tuple[int, int, int]] = (52, 12, 1)
FOUR: Final[tuple[str, str, str, str]] = ("index", "middle", "ring", "pinky")
# the corners of a finger that look at the one before it, from the back to the belly
NEAR: Final[Ints] = np.concatenate([np.zeros(1, int), np.arange(NF - 1, 2 * NB + NS - 1, -1)])

def skin(ps: F64) -> F64:
    return field(ps)[0]

def without_thumb(ps: F64) -> F64:
    q = geo.palm(ps)
    for f in FOUR:
        q = smin(q, geo.finger(ps, f), geo.KF[f])
    return q

def shoot(fn: Field, start: F64, way: F64, far: float | F64 = 0.03) -> F64:
    """from start inside the skin along way to its surface, at most `far`"""
    s = np.full(len(start), 0.002)  # the middle line of a finger itself has no distance
    for _ in range(70):
        s = np.clip(s - np.clip(fn(start + way * s[:, None]) * 0.75, -0.003, 0.003), 0, far)
    return start + way * s[:, None]

def normed(v: F64) -> F64:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)

def angles(thumb: bool) -> F64:
    """direction of every column round a finger, degrees from the middle of its back towards the thumb side; it starts
    at the corner of the nail on that side and runs over the back, the far side, the belly, the near side"""
    b, s = (TB, TS) if thumb else (NB, NS)
    e = 54.0 if thumb else 57.0
    k = 126.0 if thumb else 121.0
    seg = [
        np.linspace(e, -e, b + 1),
        np.linspace(-e, -k, s + 1),
        np.linspace(-k, k - 360, b + 1),
        np.linspace(k - 360, e - 360, s + 1),
    ]
    return np.concatenate([q[:-1] for q in seg])

class Frame(NamedTuple):
    """centre of a finger at some places of it, its direction, towards the thumb side and towards its back"""

    centre: F64
    along: F64
    side: F64
    back: F64

def place(tube: Tube, t: float | F64) -> Frame:
    def g(arr: F64) -> F64:
        return np.stack([np.interp(t, tube.t, arr[:, k]) for k in range(3)], -1)

    return Frame(g(tube.centers), normed(g(tube.tangents)), normed(g(tube.sides)), normed(g(tube.backs)))

def stations(tube: Tube, f: str, t0: float, t1: float) -> F64:
    """places of the rings along a finger: closer where it bends and at the root of the nail"""
    ends: F64 = np.interp([t0, 1, 2, NAIL[f][0], t1], tube.t, tube.line)
    first, knuckle, joint, root, last = map(float, ends)
    x = np.linspace(first, last, 4000)

    def bell(m: float, w: float) -> F64:
        return np.exp(-(((x - m) / w) ** 2))

    dens = 1 / 1.60 + 0.42 * bell(knuckle, 0.0040) + 0.42 * bell(joint, 0.0034) + 1.35 * bell(root, 0.0017)
    c = np.concatenate([np.zeros(1), np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(x) * 1e3)])
    whole = float(c[-1])
    return np.interp(np.interp(np.linspace(0, whole, round(whole) + 1), c, x), tube.line, tube.t)

@final
class Net:
    """points and quads while the hand is laid out. pin: 0 the point finds its own place, 1 it does so once the rest
    lies calm, 2 it stands"""

    def __init__(self) -> None:
        self.parts: list[F64] = []
        self.pins: list[Ints] = []
        self.quads: list[Ints] = []
        self.count: int = 0

    def new(self, ps: F64, pin: int | Ints = 0) -> Ints:
        """adds points -> their numbers, in the same order"""
        i = np.arange(self.count, self.count + ps[..., 0].size).reshape(ps.shape[:-1])
        self.parts.append(ps.reshape(-1, 3))
        self.pins.append(np.broadcast_to(np.asarray(pin, int), i.shape).flatten())
        self.count += i.size
        return i

    def sheet(self, ids: Ints, close: bool = False, without: Bools | None = None) -> None:
        """quads between the neighbours of a grid; close: its last column meets the first"""
        g = np.concatenate([ids, ids[:, :1]], 1) if close else ids
        q = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -1)
        self.quads.append(q.reshape(-1, 4) if without is None else q[~without])

    def points(self) -> F64:
        return np.concatenate(self.parts)

    def pinned(self) -> Ints:
        return np.concatenate(self.pins)

def cap(net: Net, tube: Tube, ring: Ints, ps: F64, cells: tuple[int, int], t1: float) -> None:
    """the end of a finger: a small net spanned into the last ring (its numbers and places), blown up to the skin"""
    b, sd = cells
    c, ta, _s, _b = place(tube, t1)
    n = 2 * (b + sd)
    up, low = np.arange(b + 1), np.arange(2 * b + sd, b + sd - 1, -1)
    far = np.arange(b, b + sd + 1)
    near = np.concatenate([np.zeros(1, int), np.arange(n - 1, 2 * b + sd - 1, -1)])
    u = np.linspace(0, 1, b + 1)[None, :, None]
    v = np.linspace(0, 1, sd + 1)[:, None, None]
    p: F64 = ps[ring - ring.min()]
    x: F64 = (
        (1 - v) * p[up][None]
        + v * p[low][None]
        + (1 - u) * p[near][:, None]
        + u * p[far][:, None]
        - (1 - u) * (1 - v) * p[up[0]]
        - u * (1 - v) * p[up[-1]]
        - (1 - u) * v * p[low[0]]
        - u * v * p[low[-1]]
    )
    w = np.sqrt((1 - (2 * u - 1) ** 2) * (1 - (2 * v - 1) ** 2))
    x = x + ta * w * tube.cap * 0.4
    d = normed(x[1:-1, 1:-1].reshape(-1, 3) - c)
    ids: Ints = np.empty((sd + 1, b + 1), int)
    ids[0], ids[-1], ids[:, 0], ids[:, -1] = ring[up], ring[low], ring[near], ring[far]
    ids[1:-1, 1:-1] = net.new(shoot(skin, np.repeat(c[None], len(d), 0), d).reshape(sd - 1, b - 1, 3), 2)
    net.sheet(ids)

def finger(net: Net, f: str, base: Ints, t0: float, free: int) -> None:
    """rings of one finger from its base ring (numbers) to the tip: the first `free` rows find their own place"""
    tube = TUBE[f]
    thumb = f == "thumb"
    root, _past, half = NAIL[f]
    a = np.radians(angles(thumb))
    t1 = float(tube.t[-1]) - 0.02
    t = stations(tube, f, t0, t1)
    # towards the nail the columns gather a little at its two sides, the rows follow its root
    edge = float(np.radians(half))
    g = ss(root - 0.35, root + 0.10, t)[:, None]
    w: F64 = np.arctan2(np.sin(a), np.cos(a))
    d = np.abs(w) - edge
    w = w - np.sign(w) * 0.66 * d * np.exp(-((d / 0.42) ** 2)) * g
    vr = 0.34 * (1 - (1 - np.clip(np.abs(w) / edge, 0, 0.93) ** 2) ** 0.4)
    nl = float(np.interp(3.0, tube.t, tube.line)) - float(np.interp(root, tube.t, tube.line))
    k = ss(root - 0.45, root, t)[:, None] * ss(t1, root + 0.03, t)[:, None]
    ls = np.interp(t, tube.t, tube.line)[:, None] + k * vr * nl * ss(2.2, 1.0, np.abs(w))
    tt = np.interp(ls, tube.line, tube.t)
    at = place(tube, tt)
    ds = at.back * np.cos(w)[..., None] + at.side * np.sin(w)[..., None]
    wide, high, low = (np.interp(tt, tube.t, x) for x in (tube.w, tube.hd, tube.hp))
    far = 1.3 / np.sqrt((np.sin(w) / wide) ** 2 + (np.cos(w) / np.where(np.cos(w) > 0, high, low)) ** 2)
    ps = shoot(skin, at.centre.reshape(-1, 3), ds.reshape(-1, 3), far.ravel()).reshape(at.centre.shape)
    # over the tip the rings close like circles of latitude, the last hole is left to a small net
    up = np.radians([16, 32, 47, 60])[:, None, None]
    end = place(tube, t1)
    e = ds[-1] * np.cos(up) + end.along * np.sin(up)
    ps = np.concatenate([ps, shoot(skin, 0 * e.reshape(-1, 3) + end.centre, e.reshape(-1, 3)).reshape(e.shape)])
    ids = net.new(ps, 2)
    q = np.arange(1, free + 1)[:, None, None] / (free + 1)
    b: F64 = net.points()[base]
    mid = net.new(b[None] * (1 - q) + ps[0][None] * q)
    net.sheet(np.concatenate([base[None], mid, ids]), close=True)
    cap(net, tube, ids[-1], ps[-1], (TB, TS) if thumb else (NB, NS), t1)

def base_ring(f: str, a: F64) -> F64:
    """a finger where it leaves the hand, at the height of the webs"""
    tube = TUBE[f]
    at = place(tube, 0.25)
    w, hd, hp = (float(np.interp(0.25, tube.t, x)) for x in (tube.w, tube.hd, tube.hp))
    c, s = np.cos(a), np.sin(a)
    r = 1 / np.sqrt((s / w) ** 2 + (c / np.where(c > 0, hd, hp)) ** 2)
    return at.centre + (at.back * c[:, None] + at.side * s[:, None]) * r[:, None]

def web(f: str, g: str) -> F64:
    """the skin between two fingers: rays that fan out from the middle of the fold"""
    fan = np.radians(np.linspace(78, -78, NS + 1))[:, None, None]
    fr = np.linspace(0.36, 0.64, NW + 1)[None, :, None]
    p, q = (SK[k].at[0] + SK[k].along[0] * 0.0040 + np.array([0, 0, -0.0010]) for k in (f, g))
    start: F64 = (p * (1 - fr) + q * fr) + 0 * fan
    d = unit(SK[f].along[0] + SK[g].along[0])
    n: F64 = np.cross(d, unit(p - q))
    way: F64 = d * np.cos(fan) + n * np.sin(fan) * np.sign(n[2]) + 0 * fr
    return shoot(skin, start.reshape(-1, 3), way.reshape(-1, 3)).reshape(start.shape)

def border(rings: list[F64], webs: list[F64]) -> F64:
    """the last row of the hand, where fingers and webs begin: over the back, down behind the little finger, over the
    palm, up to the forefinger"""
    back: list[F64] = []
    belly: list[F64] = []
    for i in range(4):
        back.append(rings[i][: NB + 1])
        if i < 3:
            back.append(webs[i][0, 1:-1])
    for i in (3, 2, 1, 0):
        belly.append(rings[i][NB + NS : 2 * NB + NS + 1])
        if i:
            belly.append(webs[i - 1][-1, 1:-1][::-1])
    return np.concatenate([*back, rings[3][NB + 1 : NB + NS], *belly, rings[0][2 * NB + NS + 1 :]])

def hand(top: F64) -> F64:
    """the hand from the wrist to its last row: rays from a flat core. At the wrist the columns stand evenly round the
    arm"""
    axis = smooth_path([FA * 0.0538, FA * 0.026, (0.002, 0, 0), (0.036, 0, -0.001), (0.0800, 0, -0.0005)], 400)
    al = np.linspace(0, 1, 400)
    i = np.arange(ROWS + 1)[:, None] / ROWS
    c = np.arange(NC)
    p: F64 = i + 0 * c
    core = np.interp(p, [0, 0.35, 0.55, 0.8, 1], [0.008, 0.008, 0.0120, 0.0185, 0.0215])
    psi: F64 = np.radians(90 + (c - ND / 2) / NC * 360)
    y: F64 = top[:, 1]
    mid = np.array([place(TUBE[f], 0.25).centre for f in FOUR])[::-1]
    zc = pch(np.clip(y, mid[0, 1], mid[-1, 1]), mid[:, 1], mid[:, 2])  # the row of knuckles is an arch
    z: F64 = top[:, 2] - zc
    yc = np.clip(y, -0.0215, 0.0215)
    n1 = np.stack([y - yc, np.where(np.abs(y) < 0.0215, np.sign(z) * 0.008, z)], 1)
    n1 /= np.linalg.norm(n1, axis=1, keepdims=True)
    k = ss(0.15, 0.95, p)
    n0 = np.stack([np.cos(psi), np.sin(psi)], 1)
    ds = normed(n0 * (1 - k[..., None]) + n1 * k[..., None])
    o: F64 = np.cos(psi) * core * (1 - k) + yc / 0.0215 * core * k
    xs = np.stack([np.interp(p, al, axis[:, q]) for q in range(3)], -1)
    xs[..., 0] += (top[:, 0] - top[:, 0].mean()) * ss(0.45, 1, p)
    start = xs + np.stack([0 * o, o, zc * k], -1)
    tilt = ss(0.42, 0.25, p)[..., None]  # behind the hand the sections stand across the arm
    way = np.stack([0 * ds[..., 0], ds[..., 0], ds[..., 1]], -1)
    fw = -FA
    way = normed(way - tilt * fw * (way @ fw)[..., None])
    ps = shoot(without_thumb, start.reshape(-1, 3), way.reshape(-1, 3)).reshape(xs.shape)
    ps[-1] = top
    return ps

def finger_rings(net: Net, last: Ints, webs: list[F64]) -> list[Ints]:
    """adds the webs -> the base ring of every finger, taken from the last row of the hand and the webs beside it"""
    over = [i * (NB + NW) for i in range(4)]
    under = [ND + NS + (3 - i) * (NB + NW) for i in range(4)]
    rings: list[Ints] = []
    for a, b in zip(over, under, strict=True):
        r: Ints = np.full(NF, -1)
        r[: NB + 1] = last[a : a + NB + 1]
        r[NB + NS : 2 * NB + NS + 1] = last[b : b + NB + 1]
        rings.append(r)
    rings[0][2 * NB + NS + 1 :] = last[ND + NS + ND + 1 :]
    rings[3][NB + 1 : NB + NS] = last[ND + 1 : ND + NS]
    for i, inside in enumerate(webs):
        ids: Ints = np.empty((NS + 1, NW + 1), int)
        ids[0] = last[over[i] + NB : over[i + 1] + 1]
        ids[-1] = last[under[i + 1] + NB : under[i] + 1][::-1]
        ids[1:-1] = net.new(inside[1:-1], 1)
        rings[i][NB + 1 : NB + NS] = ids[1:-1, 0]
        rings[i + 1][NEAR[1:-1]] = ids[1:-1, -1]
        net.sheet(ids)
    return rings

def thumb_ring(rows: Ints) -> Ints:
    """the edge of the hole the thumb grows out of. rows: numbers of the hand, wrist to webs"""
    r0, nr, m = HOLE
    r1 = r0 + nr
    cols = np.arange(-NS - m, m + 1) % NC  # from the palm over the side to the back
    lo, hi = int(cols[0]), int(cols[-1])
    # round the hole, over the back of the hand first
    edge = np.concatenate([rows[r0:r1, hi], rows[r1, cols[::-1][:-1]], rows[r1:r0:-1, lo], rows[r0, cols[:-1]]])
    # column 0 of the thumb is the near corner of its nail, 54 degrees from the middle of its back; the hole starts at
    # 0 degrees and runs towards the back of the hand
    k = np.arange(NT)
    return edge[(6 - k) % NT] if TUBE["thumb"].sides[0, 2] > 0 else edge[(k - 6) % NT]

def template() -> tuple[F64, Ints, Ints]:
    """-> first places of all points, faces, which points stand already"""
    net = Net()
    a = np.radians(angles(thumb=False))
    first = [base_ring(f, a) for f in FOUR]
    webs = [web(f, g) for f, g in pairwise(FOUR)]
    for i, inside in enumerate(webs):
        first[i][NB : NB + NS + 1] = inside[:, 0]
        first[i + 1][NEAR] = inside[:, -1]
    stand: Ints = np.zeros((ROWS + 1, NC), int)
    stand[0] = 2
    stand[-1, NB : ND - NB + 1] = 1
    stand[-1, ND + NS + NB : ND + NS + ND - NB + 1] = 1
    rows = net.new(hand(border(first, webs)), stand)
    r0, nr, m = HOLE
    hole: Bools = np.zeros((ROWS, NC), bool)
    hole[r0 : r0 + nr, np.arange(-NS - m, m) % NC] = True
    net.sheet(rows, close=True, without=hole)
    for f, ring in zip(FOUR, finger_rings(net, rows[-1], webs), strict=True):
        # the little finger starts further back than its web
        finger(net, f, ring, 0.84 if f == "pinky" else 0.54, 9 if f == "pinky" else 6)
    # the hole on the skin itself: behind on the outer side of the thumb, in front in the fold beside the forefinger
    ring = thumb_ring(rows)
    j = (np.arange(NT) - 6) % NT
    t = np.interp(j, [0, TB, TB + TS, 2 * TB + TS, NT], [0.32, 0.98, 0.98, 0.32, 0.32])
    at = place(TUBE["thumb"], t)
    w = np.radians(angles(thumb=True))[:, None]
    ps, pin = net.points(), net.pinned()
    ps[ring] = shoot(skin, at.centre, at.back * np.cos(w) + at.side * np.sin(w), 0.04)
    pin[ring] = 1
    net.parts, net.pins = [ps], [pin]
    finger(net, "thumb", ring, 1.64, 20)
    fs = np.concatenate(net.quads)
    v, pin = net.points(), net.pinned()
    use: Bools = np.zeros(len(v), bool)
    use[fs] = True
    number = np.cumsum(use) - 1
    return v[use], number[fs], pin[use]

def settle(first: F64, fs: Ints, pin: Ints, it: int = 140) -> F64:
    """the free points spread evenly between those that stand, always coming back to the skin"""
    es = geo.edges_of(fs)
    n = len(first)
    deg = np.bincount(es.ravel(), minlength=n)
    vs = first.copy()
    fixed: F64 = vs[pin == 2]
    g = slope(fixed)
    vs[pin == 2] = fixed - g * (skin(fixed) / (g * g).sum(1))[:, None]
    for i in range(it):
        free = pin < (1 if i < it * 0.4 else 2)
        vs = np.where(free[:, None], vs + 0.7 * (geo.avg(es, vs, n, deg) - vs), vs)
        x: F64 = vs[free]
        g = slope(x)
        s = g * (skin(x) / np.maximum((g * g).sum(1), 0.15))[:, None]
        step = np.linalg.norm(s, axis=1, keepdims=True)
        vs[free] = x - s * np.minimum(1, 0.004 / (step + 1e-9))
    return vs

@cache
def surface() -> tuple[F64, Ints]:
    """skin of the left hand in hand space: points and quads. Kept in char/tex/hands until this file or hands_geo.py
    changes"""
    h = hashlib.md5()
    for q in (geo.__file__, __file__):
        with open(q, "rb") as f:
            h.update(f.read())
    p = f"{ROOT}/char/tex/hands/skin_{h.hexdigest()[:12]}.npz"
    if os.path.exists(p):
        with np.load(p) as d:
            return d["V"], d["F"]
    first, fs, pin = template()
    vs = settle(first, fs, pin)
    c: F64 = vs[fs]
    n = np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 1])
    flip = (n * slope(c.mean(1))).sum(1) > 0  # hand space is left-handed: outwards in the world is inwards here
    fs[flip] = fs[flip][:, ::-1]
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez_compressed(p, V=vs, F=fs)
    return vs, fs
