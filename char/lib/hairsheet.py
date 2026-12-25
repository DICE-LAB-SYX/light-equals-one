from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Final, NamedTuple, final

from char.lib import hairlook
from char.lib.hairlock import (
    Bag,
    Build,
    Facing,
    Held,
    Lock,
    Points,
    Profile,
    Section,
    Span,
    Table,
    body_n,
    dense,
    frame,
    off_skirt,
    read,
    resample,
    ss,
    unit,
)
from char.lib.rig import Faces, Weights
from common import bl
from common.kinds import F64, Ints, Point

import bpy
from mathutils.bvhtree import BVHTree
import numpy as np
from scipy.interpolate import PchipInterpolator

# a number or a table made smooth: place along -> value
type Curve = Callable[[float | F64], F64]

# Every lock carries a number (Marks.number). The material takes hair with the same number, within 2e-5, for the same
# lock: it throws no shadow and draws no line on itself and nobody looks into it. So along a branch the number may only
# drift, by less than that on the 26 mm its rays reach; branches side by side drift apart and soon shade each other
DRIFT: Final[tuple[float, float, float, float]] = (7e-4, -7e-4, 2.4e-4, -2.4e-4)  # per metre
TAPER: Final[Table] = ((0, 1), (0.22, 1.03), (0.50, 0.84), (0.74, 0.50), (0.90, 0.20), (1, 0))
THICK: Final[float] = 0.0011  # of the free part of a sheet, metres

@final
@dataclass(frozen=True, slots=True)
class Ridge:
    """a crest that runs along a sheet"""

    x: Profile  # its place across, -1..1
    h: Profile  # height in metres, below 0 for a hollow
    r: Span  # reach to the left and to the right, in units of x

@final
@dataclass(frozen=True, slots=True)
class Branch:
    """What a sheet comes apart into. Its tables go by the share s = 0..1 of its own length. Its line is `path`, or
    else the one the sheet would have taken, bent by x, z, yaw and pitch"""

    path: F64 | None = None  # control points in space that follow the fork
    length: float = 1.0  # as a share of what is left of the sheet below the fork
    # drift sideways and outwards from its place in the sheet, metres, tables that begin with 0
    x: Profile = 0.0
    z: Profile = 0.0
    # turn of its direction sideways (+ towards +x of the sheet) and outwards, degrees, tables that begin with 0; they
    # add up to curls
    yaw: Profile = 0.0
    pitch: Profile = 0.0
    w: Table = TAPER  # half width as a share of the one at the fork, ends in 0
    bow: float = 0.30  # how far its middle stands out as a share of its half width
    twist: Profile = 0.0  # turn round its own line, degrees, begins with 0
    ridges: Sequence[Ridge] = ()  # relief of its own
    facing: Facing | None = None  # None: like the sheet
    hold: float = 0.6  # how strongly it keeps facing outwards
    fork: Fork | None = None  # it forks again

@final
@dataclass(frozen=True, slots=True)
class Fork:
    """where a sheet or a branch comes apart"""

    at: Sequence[float]  # borders between the branches across, -1..1
    to: Sequence[Branch]  # one more than borders
    t: float = 0.0  # where the common part ends, share of the length
    z: float | None = None  # a branch may fork where it comes to this height (metres) instead

@final
@dataclass(frozen=True, slots=True)
class Sheet:
    """a finished sheet: its common part as a lock, and what of its bag belongs to it"""

    lock: Lock
    ridges: Sequence[Ridge]
    base: int  # number of its first point
    faces: tuple[int, int]  # from, up to
    pair: Ints  # per point: the one of the upper side that lies over it (itself on the upper side)

def tab(q: Profile) -> Curve:
    """a number or a table [(t, value), ...] -> a smooth function of t that never overshoots"""
    if isinstance(q, (int, float)):
        value = float(q)
        return lambda t: np.full(np.shape(t), value)
    a = np.array(q, float)
    f = PchipInterpolator(a[:, 0], a[:, 1])
    return lambda t: f(np.clip(t, a[0, 0], a[-1, 0]))

def relief(ridges: Sequence[Ridge], t: F64, x: F64) -> F64:
    """height in metres over the plain sheet at the places t along and x across; its borders stay where they are"""
    t, x = np.broadcast_arrays(t, x)
    y = np.zeros(t.shape)
    for q in ridges:
        d = x - tab(q.x)(t)
        u = np.abs(d) / np.where(d < 0, *q.r)
        k = tab(q.h)(t) * np.where(u < 1, (1 - np.minimum(u, 1) ** 2) ** 2, 0)
        y = y + k * (1 - np.abs(np.clip(x, -1, 1)) ** 8)
    return y

def section(nt: int) -> Section:
    """nt points on the upper side from -1 to 1, a little closer at the borders, then the inner ones of the underside
    on the way back"""
    x = np.sin(np.linspace(-1, 1, nt) * 1.25) / math.sin(1.25)
    y = (1 - np.abs(x) ** 2) ** 0.8
    xb: F64 = x[::-1][1:-1]
    yb = -0.30 * (1 - np.abs(xb) ** 2.2) ** 0.6
    return Section(np.r_[x, xb], np.r_[y, yb], np.r_[x, 2 - xb, 3.0], nt)

def turn(v: F64, axis: F64, a: F64) -> F64:
    """vectors v turned round the unit vectors `axis` by the angles a"""
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    return v * c + np.cross(axis, v) * s + axis * (axis * v).sum(1, keepdims=True) * (1 - c)

@final
class Marks[T](NamedTuple):
    """what the material and the bag want to know about points: one number for each, or one for all of them"""

    share: T  # place on the whole hair, 0 parting .. 1 tip
    number: T  # of the lock, see DRIFT
    left: T  # metres to the tip
    width: T
    turn: T  # of the surface
    melt: T  # how far it dissolves into single hairs
    start: T  # metres from the root
    ink: T
    tone: T
    # place on the strand maps: across on the upper side and on the underside, along
    upper: T
    under: T
    down: T
    # and on the sheet: across 0..1, along
    x: T
    t: T

@final
@dataclass(slots=True)
class _Grow:
    """the points and faces of one sheet while it grows"""

    points: list[F64] = field(default_factory=list)
    marks: list[Marks[F64]] = field(default_factory=list)
    faces: Faces = field(default_factory=list)
    upper: list[bool] = field(default_factory=list)  # per face: does it belong to the upper side?
    weights: Weights = field(default_factory=list)
    pair: list[Ints] = field(default_factory=list)  # see Sheet
    size: int = 0

    def add(self, ps: F64, marks: Marks[float | F64], nt: int = 0) -> Ints:
        """nt: the points are rings with so many columns on their upper side"""
        i = np.arange(self.size, self.size + len(ps))
        if nt:
            c = (i - self.size) % (2 * nt - 2)
            self.pair.append(np.where(c < nt, i, i + 2 * nt - 2 - 2 * c))
        else:
            self.pair.append(i)
        self.points.append(ps)
        self.marks.append(Marks(*(np.broadcast_to(np.asarray(q, float), (len(ps),)) for q in marks)))
        self.size += len(ps)
        return i

    def known(self) -> Marks[F64]:
        """the marks of all points so far"""
        return Marks(*(np.concatenate(q) for q in zip(*self.marks)))

    def face(self, f: Sequence[int], upper: bool) -> None:
        if len(set(f)) == len(f):
            self.faces.append(tuple(int(i) for i in f))
            self.upper.append(upper)

    def band(self, top0: Ints, low0: Ints, top1: Ints, low1: Ints) -> None:
        """the faces between two rings, given as points of the upper and the lower side column by column"""
        for j in range(len(top0) - 1):
            self.face((top0[j], top0[j + 1], top1[j + 1], top1[j]), upper=True)
            self.face((low0[j + 1], low0[j], low1[j], low1[j + 1]), upper=False)
        # the little wall in the crotch of a fork
        if top0[-1] != low0[-1]:
            self.face((top0[-1], low0[-1], top1[-1]), upper=True)
        if top0[0] != low0[0]:
            self.face((low0[0], top0[0], top1[0]), upper=True)

    def close(self, top: Ints, low: Ints, tip: int) -> None:
        for j in range(len(top) - 1):
            self.face((top[j], top[j + 1], tip), upper=True)
            self.face((low[j + 1], low[j], tip), upper=False)

    def skin(self, rows: Held, ring: Ints, points: Ints) -> None:
        """ring: number of the ring of every one of the points"""
        for bone, w in rows:
            q: F64 = w[ring]
            k = q > 1e-4
            if k.any():
                self.weights.append((bone, points[k], q[k]))

    def hand_over(self, bag: Bag, under: float) -> None:
        """the finished sheet goes to its bag in the form that Build.lock() uses"""
        base = bag.size
        marks = self.known()
        ix = np.concatenate([np.array(f) for f in self.faces])
        up = np.repeat(np.array(self.upper), [len(f) for f in self.faces])
        tone: F64 = marks.tone[ix]
        bag.faces += [tuple(i + base for i in f) for f in self.faces]
        bag.strands.append(np.stack([np.where(up, marks.upper[ix], marks.under[ix]), marks.down[ix]], 1))
        bag.place.append(np.stack([np.where(up, marks.x[ix], 2 - marks.x[ix]), marks.t[ix]], 1))
        bag.tone.append(np.where(up, np.clip(tone, 0, 1), np.clip(tone + under, min(under, 0), 1)))
        bag.points[-1] = np.concatenate(self.points)
        bag.ink.append(marks.ink)
        bag.hair.append(np.stack([marks.share, marks.number, marks.left], 1))
        bag.thin.append(1 - ss(0.0012, 0.0075, marks.width))
        bag.turn.append(marks.turn)
        bag.melt.append(marks.melt)
        bag.start.append(marks.start)
        bag.light.append(np.zeros(self.size))
        for bone, i, w in self.weights:
            bag.weights.setdefault(bone, []).append((base + i, w))
        bag.size += self.size

@final
@dataclass(frozen=True, slots=True)
class _Trunk:
    """the piece that comes apart, as its branches want to know it"""

    chain: str
    line: F64
    side: F64
    normal: F64
    share: F64
    length: float
    width: Curve
    tone: Curve
    span: Span
    grain: float  # width of the strand maps, 1/m
    melt: float
    clear: bool  # it keeps off the skirt
    facing: Facing | None
    place: float  # on the chain, where it ends

@final
@dataclass(frozen=True, slots=True)
class _Cut:
    """the last ring of the piece that comes apart, or the part of it that one branch goes on from"""

    top: Ints  # points of the upper and the lower side column by column
    low: Ints
    x: F64  # their places across
    t: float  # share of the length
    side: F64
    normal: F64
    number: float
    held: Held

def _angle(x: F64, y: F64, top: bool) -> F64:
    """slope of the surface across, as the lights of the hair want it"""
    dx = np.gradient(x, axis=1)
    dy = np.gradient(y, axis=1)
    a = np.arctan2(-dy, np.maximum(dx, 1e-9))
    return np.clip(a if top else -a, -1.4, 1.4)

def _rings(c: F64, s: F64, n: F64, top: tuple[F64, F64], low: tuple[F64, F64]) -> F64:
    """points of the rings round the middles c, given as (sideways, outwards) of the upper and the lower side"""

    def put(x: F64, y: F64) -> F64:
        return c[:, None] + s[:, None] * x[..., None] + n[:, None] * y[..., None]

    return np.concatenate([put(*top), put(*low)[:, ::-1][:, 1:-1]], 1)

def _columns(rings: Ints, nt: int) -> tuple[Ints, Ints]:
    """the numbers of the points of the upper and the lower side; at the borders both have the same"""
    return rings[:, :nt], np.concatenate([rings[:, :1], rings[:, nt:][:, ::-1], rings[:, nt - 1 : nt]], 1)

def sheet(
    b: Build,
    bag: str,
    name: str,
    p: Points,
    w: Table,
    fork: Fork,
    ridges: Sequence[Ridge],
    rigid: Span,
    nt: int,
    n: int,
    bow: Table,
    k: Table,
    h: float = 0.045,
    twist: Profile = 0.0,
    tone: Profile = 0.0,
    under: float = 0.5,
    valley: float = 0.0,
    facing: Facing | None = None,
    offm: Table | None = None,
    melt: float = 0.055,
    shape: Callable[[Lock], None] | None = None,
) -> Sheet:
    """One sheet of hair along the control points p (root .. tip, the whole length), held by the chain `name`. Tables go
    by the share of the whole length.

    w       half width in metres. Below the fork it still tells how far the branches spread, so narrow it there and
            they come to lie over each other
    ridges  they run on into the branches
    nt, n   columns on the upper side, rings on the whole length
    h       thickness on the crown as a share of the width
    bow     how far the middle stands out over the borders, metres; k: bend of the section round the body, 1/m
    valley  how much darker the hollows between the ridges are (0..1 of the tone range)
    offm    extra lift along the normal by the way from the root, both in metres
    melt    metres over which the tips dissolve into single hairs
    shape   may move the finished rings of the common part (e.g. wrap) before the branches grow
    """
    bs = b.bag(bag)
    sec = section(nt)
    m = len(sec.x)
    x: F64 = sec.x[:nt]
    grow = _Grow()
    # ---- the middle line of the whole length
    line, t, length = resample(p, n)
    twisted = tab(twist)(t)
    _, side, normal = frame(line, facing(line) if facing else body_n(line), twist=twisted)
    if offm is not None:
        line = line + normal * tab(offm)(t * length)[:, None]
    width = tab(w)
    clear = bag != "front"
    if clear:
        line = off_skirt(line, 0.012 + 0.55 * width(t))
    q = np.r_[t[t < fork.t - 0.004], fork.t]
    c, sd, nn = read(q, t, line), unit(read(q, t, side)), unit(read(q, t, normal))
    nr = len(q)
    # ---- rings of the common part
    ws = width(q)
    hs = np.maximum(ws * tab(h)(q), 0.0)
    free = ss(1.52, 1.40, c[:, 2])  # 0 on the head, where it is as thick as h says, 1 where it hangs free
    raised = relief(ridges, q[:, None], x[None])
    top = (1 - free[:, None]) * sec.y[None, :nt] * hs[:, None] + (free * tab(bow)(q))[:, None] * (1 - x[None] ** 2)
    top = top + raised
    thick = THICK * free[:, None] + 1.3 * hs[:, None] * (1 - free[:, None])
    low = top - thick * (1 - np.abs(x[None]) ** 3) ** 0.6
    kk = tab(k)(q)
    kk = np.where(np.abs(kk) < 1e-4, 1e-4, kk)[:, None]
    ang = x[None] * ws[:, None] * kk

    def bent(y: F64) -> tuple[F64, F64]:
        return np.sin(ang) / kk + y * np.sin(ang), -(1 - np.cos(ang)) / kk + y * np.cos(ang)

    upper, lower = bent(top), bent(low)
    bs.points.append(np.concatenate([_rings(c, sd, nn, upper, lower).reshape(-1, 3), line[-1:]]))
    made = Lock(
        bag=bag,
        index=len(bs.points) - 1,
        sec=sec,
        rings=nr + 1,
        line=np.concatenate([c, line[-1:]]),
        share=np.r_[q, 1.0],
        side=np.concatenate([sd, side[-1:]]),
        width=np.r_[ws, 0.0],
        height=np.r_[hs, 0.0],
        length=length,
    )
    b.named[name] = made
    if shape:
        shape(made)
    ring = bs.points[-1][: nr * m].reshape(nr, m, 3)
    # ---- what the material wants to know
    high = float(line[0, 2]) > 1.668  # it begins on the crown
    span = (0.0, 1.0) if high else (0.26, 1.0)
    q0, v0, number = b.rng.random(), b.rng.random(), b.rng.random()
    widest = float(width(np.linspace(0, fork.t, 60)).max())
    grain = 1000.0 / hairlook.WMM
    wt = 0.55 * widest + 0.45 * ws
    crest = raised.max(1, keepdims=True)
    deep = crest - raised.min(1, keepdims=True)
    hollow = np.where(deep > 2e-4, (crest - raised) / np.maximum(deep, 2e-4), 0) * ss(2e-4, 1.5e-3, deep)
    hollow = hollow * (1 - np.abs(x[None]) ** 6)
    tn = tab(tone)(q)[:, None] + valley * hollow
    ink = np.clip(ss(-0.001, 0.06, q), 0, 1) * np.clip(ws / 0.0045, 0.25, 1) ** 0.5
    col = np.r_[np.arange(nt), np.arange(nt)[::-1][1:-1]]

    def per(v: F64) -> F64:
        return np.repeat(v[:, None], m, 1).ravel()

    slopes = np.concatenate([_angle(*upper, top=True), _angle(*lower, top=False)[:, ::-1][:, 1:-1]], 1)
    left = length * (1 - q)
    _ = grow.add(
        ps=ring.reshape(-1, 3),
        marks=Marks[float | F64](
            share=per(span[0] + (span[1] - span[0]) * q),
            number=number,
            left=per(np.minimum(left, 0.3)),
            width=per(ws),
            turn=slopes.ravel(),
            melt=per(1 - ss(0, melt + 1e-6, left)),
            start=per(np.minimum(q * length, 0.1) if high else np.full(nr, 0.1)),
            ink=per(ink),
            tone=tn[:, col].ravel(),
            upper=(q0 + x[None] * wt[:, None] * grain)[:, col].ravel(),
            under=(q0 + (2 - x[None]) * wt[:, None] * grain)[:, col].ravel(),
            down=per(v0 + q * length * 1000.0 / hairlook.HMM),
            x=np.broadcast_to((x[None] + 1) / 2, (nr, nt))[:, col].ravel(),
            t=per(q),
        ),
        nt=nt,
    )
    # the point that a lock has at its tip closes the root here, out of sight
    root = grow.add(
        ps=ring[0].mean(0, keepdims=True),
        marks=Marks[float | F64](
            share=span[0],
            number=number,
            left=min(length, 0.3),
            width=0.0,
            turn=0.0,
            melt=0.0,
            start=0.0 if high else 0.1,
            ink=0.0,
            tone=float(tn[0].mean()),
            upper=q0,
            under=q0 + 2 * widest * grain,
            down=v0,
            x=0.5,
            t=0.0,
        ),
    )
    tops, lows = _columns(np.arange(nr * m).reshape(nr, m), nt)
    for i in range(nr - 1):
        grow.band(tops[i], lows[i], tops[i + 1], lows[i + 1])
    for j in range(m):
        grow.face((j, int(root[0]), (j + 1) % m), upper=False)
    # ---- skin of the common part, and the place on the chain on the whole length
    hw = np.maximum.accumulate(ss(rigid[0], rigid[1], c[:, 2])[::-1])[::-1]
    places, held = b.held(name, line)
    rows: Held = [("head", hw), *((bone, np.interp(q, t, f) * (1 - hw)) for bone, f in held)]
    grow.skin(rows, np.repeat(np.arange(nr), m), np.arange(nr * m))
    grow.skin([(bone, f[:1]) for bone, f in rows], np.zeros(1, int), root)
    _forks(
        b=b,
        grow=grow,
        c=_Trunk(
            chain=name,
            line=line,
            side=side,
            normal=normal,
            share=t,
            length=length,
            width=width,
            tone=tab(tone),
            span=span,
            grain=grain,
            melt=melt,
            clear=clear,
            facing=facing,
            place=float(np.interp(fork.t, t, places)),
        ),
        fork=fork,
        cut=_Cut(
            top=tops[-1],
            low=lows[-1],
            x=x,
            t=fork.t,
            side=sd[-1],
            normal=nn[-1],
            number=number,
            held=[(bone, np.array([f[-1]])) for bone, f in rows],
        ),
    )
    done = Sheet(
        lock=made,
        ridges=ridges,
        base=bs.size,
        faces=(len(bs.faces), len(bs.faces) + len(grow.faces)),
        pair=np.concatenate(grow.pair),
    )
    grow.hand_over(bs, under)
    return done

def _forks(b: Build, grow: _Grow, c: _Trunk, fork: Fork, cut: _Cut) -> None:
    last = len(cut.top) - 1
    cuts = [0, *(int(np.argmin(np.abs(cut.x - x))) for x in fork.at), last]
    for i in range(1, len(cuts) - 1):  # a branch has three columns at least
        cuts[i] = max(cuts[i], cuts[i - 1] + 2)
    for i in range(len(cuts) - 2, 0, -1):
        cuts[i] = min(cuts[i], cuts[i + 1] - 2)
    assert min(np.diff(cuts)) >= 2, ("too many branches for", last + 1, "columns", cuts)
    assert len(fork.to) == len(cuts) - 1, "one branch more than borders"
    for i, q in enumerate(fork.to):
        part = slice(cuts[i], cuts[i + 1] + 1)
        _branch(b, grow, c, q, replace(cut, top=cut.top[part], low=cut.low[part], x=cut.x[part]), DRIFT[i % 4])

def _towards(cut: _Cut, start: F64, path: F64) -> F64:
    """from the fork one even swing (Hermite) to the first point of the path: no kink where the sheet let it go"""
    t0 = unit(np.cross(cut.side, cut.normal))
    gap: F64 = path[0] - start
    t0 = t0 if t0.dot(gap) > 0 else -t0
    d = float(np.linalg.norm(gap))
    g = np.linspace(0, 1, 7)[:-1, None]
    t1 = unit(path[1] - path[0])
    swing = (
        start * (2 * g**3 - 3 * g**2 + 1)
        + t0 * d * (g**3 - 2 * g**2 + g)
        + path[0] * (3 * g**2 - 2 * g**3)
        + t1 * d * (g**3 - g**2)
    )
    return dense(np.concatenate([swing, path]), 400)

def _drifting(c: _Trunk, q: Branch, cut: _Cut, start: F64) -> F64:
    """the line that the sheet would have taken at the place of the branch, bent as the branch says"""
    g = np.linspace(0, 1, 400)
    p = cut.t + (1 - cut.t) * g * q.length
    on = np.minimum(p, 1)
    over = np.maximum(p - 1, 0)[:, None] * c.length * unit(c.line[-1] - c.line[-3])
    s, n = unit(read(on, c.share, c.side)), unit(read(on, c.share, c.normal))
    middle = float((cut.x[0] + cut.x[-1]) / 2)
    base = (
        read(on, c.share, c.line) + over + s * (middle * c.width(on) + tab(q.x)(g))[:, None] + n * tab(q.z)(g)[:, None]
    )
    base = base + (start - base[0]) * (1 - ss(0, 0.9, g))[:, None]
    d: F64 = np.diff(base, axis=0)
    steps = np.linalg.norm(d, axis=1)
    yaw, pitch = np.radians(tab(q.yaw)(g[1:])), np.radians(tab(q.pitch)(g[1:]))
    ds = turn(turn(unit(d), n[1:], -yaw), s[1:], pitch) if np.any(yaw) or np.any(pitch) else unit(d)
    return np.concatenate([[start], start + np.cumsum(ds * steps[:, None], 0)])

def _branch(b: Build, grow: _Grow, c: _Trunk, q: Branch, cut: _Cut, drift: float) -> None:
    vs = np.concatenate(grow.points)
    top0: F64 = vs[cut.top]
    low0: F64 = vs[cut.low]
    start = (top0.mean(0) + low0.mean(0)) / 2
    # ---- its middle line
    path = _drifting(c, q, cut, start) if q.path is None else _towards(cut, start, q.path)
    n = int(16 + 70 * np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    line, s, length = resample(path[np.r_[0:399:7, 399]], n, 0.20, 2.8)
    wide: F64 = top0[-1] + low0[-1] - top0[0] - low0[0]
    w0 = float(np.linalg.norm(wide / 2)) / 2
    width = tab(q.w)
    if c.clear:
        line = line + (off_skirt(line, 0.010 + 0.55 * w0 * width(s)) - line) * ss(0.0, 0.25, s)[:, None]
    # ---- it faces the way the sheet did, then slowly outwards again
    _, _, kept = frame(line, np.broadcast_to(cut.normal, line.shape), 0.0)
    out = (q.facing or c.facing or body_n)(line)
    f = (q.hold * ss(0.05, 0.6, s))[:, None]
    f = np.where((kept * out).sum(1, keepdims=True) > -0.3, f, 0)
    _, side, normal = frame(line, unit(kept * (1 - f) + out * f), twist=np.radians(tab(q.twist)(s)))
    if side[0].dot(cut.side) < 0:
        side = -side
    # ---- its rings: at the fork a piece of the sheet, further down a slim leaf of its own
    nc = len(cut.top)
    xa, xb = (top0 - start) @ side[0], (low0 - start) @ side[0]
    ya, yb = (top0 - start) @ normal[0], (low0 - start) @ normal[0]
    for j in (0, -1):  # at a border of the fork both sides run together
        xa[j] = xb[j] = (xa[j] + xb[j]) / 2
        ya[j] = yb[j] = (ya[j] + yb[j]) / 2
    r = width(s)
    rr = r[:, None]
    xn = np.sin(np.linspace(-1, 1, nc) * 1.2) / math.sin(1.2)
    leaf = q.bow * w0 * rr * (1 - xn[None] ** 2)
    leaf = leaf + relief(q.ridges, s[:, None], xn[None]) * np.minimum(rr, 1)
    thick = np.minimum(THICK, 0.35 * w0 * r)[:, None] * (1 - np.abs(xn[None]) ** 3) ** 0.6
    mix = ss(0.0, 0.55, s)[:, None]
    spread = xn[None] * w0 * rr * mix
    upper = xa[None] * rr * (1 - mix) + spread, ya[None] * rr * (1 - mix) + leaf * mix
    lower = xb[None] * rr * (1 - mix) + spread, yb[None] * rr * (1 - mix) + (leaf - thick) * mix
    sub = q.fork
    last = n - 2
    if sub:
        end = sub.t if sub.z is None else float(s[int(np.argmax(line[:, 2] < sub.z))])
        last = int(np.argmin(np.abs(s - end)))
    k = np.arange(1, last + 1)
    rings = _rings(
        c=line[k],
        s=side[k],
        n=normal[k],
        top=(upper[0][k], upper[1][k]),
        low=(lower[0][k], lower[1][k]),
    )
    # ---- the material's numbers go on from those of the sheet
    m = 2 * nc - 2
    col = np.r_[np.arange(nc), np.arange(nc)[::-1][1:-1]]
    before = grow.known()
    number = cut.number + drift * length * s
    a0, b0 = c.span
    t = cut.t + (1 - cut.t) * s * min(q.length, 1.0)
    share = a0 + (b0 - a0) * t
    left = length * (1 - s)
    go = ss(0.0, 0.5, s)[:, None]
    u0: F64 = before.upper[cut.top]
    u1: F64 = before.under[cut.low]
    narrow = (0.55 + 0.45 * r)[:, None]
    us = u0.mean() + (u0 - u0.mean())[None] * narrow
    ub = u1.mean() + (u1 - u1.mean())[None] * narrow
    x = before.x[cut.top][None] * (1 - go) + (xn[None] + 1) / 2 * go
    tone = before.tone[cut.top][None] * (1 - go) + (c.tone(t)[:, None]) * go
    ink0: F64 = before.ink[cut.top].copy()
    for j in (0, -1):
        if cut.top[j] != cut.low[j]:
            ink0[j] = 0.15 * ink0.max()  # the ink grows out of the crotch
    ink = ink0[None] * (1 - ss(0, 0.22, s))[:, None] + ss(0, 0.22, s)[:, None]
    ink = ink * (np.clip((1 - s) / 0.16, 0, 1) ** 0.75 * np.clip(w0 * r / 0.0045, 0.25, 1) ** 0.5)[:, None]

    def per(v: F64) -> F64:
        return np.repeat(v[k][:, None], m, 1).ravel()

    def across(v: F64) -> F64:
        return v[k][:, col].ravel()

    slopes = np.concatenate([_angle(*upper, top=True), _angle(*lower, top=False)[:, ::-1][:, 1:-1]], 1)[k]
    down = float(before.down[cut.top].mean()) + s * length * (1000.0 / hairlook.HMM)
    points = grow.add(
        ps=rings.reshape(-1, 3),
        marks=Marks[float | F64](
            share=per(share),
            number=per(number),
            left=per(np.minimum(left, 0.3)),
            width=per(w0 * r),
            turn=slopes.ravel(),
            melt=per(1 - ss(0, c.melt + 1e-6, left)),
            start=0.1,
            ink=across(ink),
            tone=np.clip(across(tone), 0, 1),
            upper=across(us),
            under=across(ub),
            down=per(down),
            x=across(x),
            t=per(t),
        ),
        nt=nc,
    )
    tops, lows = _columns(points.reshape(len(k), m), nc)
    grow.band(cut.top, cut.low, tops[0], lows[0])
    for i in range(len(k) - 1):
        grow.band(tops[i], lows[i], tops[i + 1], lows[i + 1])
    # ---- skin: from the weights at the fork over to its own; hair that belongs to the head at the fork stays with it no
    # longer than that
    g = ss(0.0, 0.22, s)
    places, held = b.held(c.chain, line, c.place)
    rows: Held = [*((bone, f * g) for bone, f in held), *((bone, f[0] * (1 - g)) for bone, f in cut.held)]
    grow.skin(rows, np.repeat(k, m), points)
    if sub:
        # below its own fork the branch is the sheet: same tables, on what is left of its line
        def w_left(p: float | F64) -> F64:
            return w0 * width(p)

        def tone_left(p: float | F64) -> F64:
            return np.interp(np.asarray(p, float), s, np.clip(c.tone(t), 0, 1))

        _forks(
            b=b,
            grow=grow,
            c=replace(
                c,
                line=line,
                side=side,
                normal=normal,
                share=s,
                length=length,
                width=w_left,
                tone=tone_left,
                span=(float(share[0]), float(share[-1])),
                place=float(places[last]),
            ),
            fork=sub,
            cut=_Cut(
                top=tops[-1],
                low=lows[-1],
                x=xn,
                t=float(s[last]),
                side=side[last],
                normal=normal[last],
                number=float(number[last]),
                held=[(bone, np.array([f[last]])) for bone, f in rows],
            ),
        )
        return
    tip = grow.add(
        ps=line[-1:],
        marks=Marks[float | F64](
            share=float(share[-1]),
            number=float(number[-1]),
            left=0.0,
            width=0.0,
            turn=0.0,
            melt=1.0,
            start=0.1,
            ink=0.0,
            tone=float(np.clip(c.tone(1.0), 0, 1)),
            upper=float(u0.mean()),
            under=float(u1.mean()),
            down=float(down[-1]),
            x=0.5,
            t=float(t[-1]),
        ),
    )
    grow.close(tops[-1], lows[-1], int(tip[0]))
    grow.skin([(bone, f[-1:]) for bone, f in rows], np.zeros(1, int), tip)

def uncross(me: bpy.types.Mesh, lo: Point, hi: Point) -> None:
    """the inside of a thin hanging sheet must not come through its outside where it bends, else one sees scraps of it:
    the outside stays as it is, the inside steps back. Only between the corners lo and hi: at the rims of the locks both
    sides belong together"""
    fs = [tuple(p.vertices) for p in me.polygons]
    co = np.empty(len(me.vertices) * 3, np.float32)
    bl.read(me.vertices, "co", co)
    vs = co.reshape(-1, 3).astype(float)
    low = [f for f in fs if (vs[f[0]] > lo).all() and (vs[f[0]] < hi).all()]
    for _ in range(6):
        t = BVHTree.FromPolygons(vs.tolist(), fs)
        d, c = np.zeros_like(vs), np.zeros(len(vs))
        for f in low:
            m: F64 = vs[list(f)]
            n = np.cross(m[2] - m[0], m[-1] - m[1])
            k = float(np.linalg.norm(n))
            o = m.mean(0)
            # faces of the outside, seen from the middle of her body
            if k < 1e-12 or n[0] * o[0] + n[1] * (o[1] - 0.03) < 0.02 * k * np.hypot(o[0], o[1] - 0.03):
                continue
            n = n / k
            _, back, hit, far = t.ray_cast((o + n * 2e-6).tolist(), n.tolist(), 0.0006)
            # the back of a face of the same sheet counts, not the front of a lock that lies on it
            if back is None or hit is None or far is None or np.dot(back[:], n) > -0.7 or set(fs[hit]) & set(f):
                continue
            g = list(fs[hit])
            d[g] -= n * (far + 0.0004)
            c[g] += 1
        if not c.any():
            break
        vs += d / np.maximum(c, 1)[:, None]
    bl.fill(me.vertices, "co", vs.astype(np.float32).ravel())
    me.update()
