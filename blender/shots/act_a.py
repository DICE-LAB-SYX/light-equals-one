from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import hashlib
import itertools
import math
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Final, final, overload

from char.lib import anim
from char.lib.acting import FaceTrack
from common.bl import skeleton
from common.kinds import F64, Bend, Fingers, Point, Vec, xyz
from common.paths import ROOT

from mathutils import Quaternion, Vector
import numpy as np

if TYPE_CHECKING:
    from char.lib.anim import Actor
    from char.lib.dyn import Wind

type Line = Callable[[float], float]

ROT: Final[tuple[str, str, str]] = ("pitch", "roll", "yaw")

@final
@dataclass(slots=True, frozen=True)
class Reach:
    """The hand at frame f. at: place of the wrist (or of `tip`), el: where the elbow points, roll, flex, dev: see
    Actor.wristed, hand: pose of the fingers. What a key leaves out goes on from the key before."""

    f: float
    at: Point | None = None
    el: Point | None = None
    roll: float | None = None
    flex: float | None = None
    dev: float | None = None
    hand: str | Fingers | None = None

@final
@dataclass(slots=True, frozen=True)
class Stance:
    """The trunk at frame f. side, fwd, up: metres; hips, torso, face: (pitch, roll, yaw). What it leaves out is no key
    for that channel."""

    f: float
    side: float | None = None
    fwd: float | None = None
    up: float | None = None
    hips: Point | None = None
    torso: Point | None = None
    face: Point | None = None

def _none(_t: float) -> float:
    return 0.0

@final
@dataclass(slots=True)
class Trim:
    """Degrees that aim() adds to the wrist of an arm that is there already."""

    flex: Line = _none
    dev: Line = _none

@final
@dataclass(slots=True, frozen=True)
class _Pose:
    f: float
    at: Point
    el: Point
    roll: float
    flex: float
    dev: float

@final
@dataclass(slots=True, frozen=True)
class _Joint:
    turn: Quaternion
    head: Vector
    tail: Vector

@final
@dataclass(slots=True, frozen=True)
class _Found:
    """Where the wrist was at frame t for a tool at `goal`: the next search begins there."""

    t: float
    wrist: F64
    goal: F64

def _hermite(ts: F64, vs: F64, limit: bool = True) -> Callable[[float], F64]:
    n = len(ts)
    d = np.diff(vs, axis=0) / np.diff(ts)[:, None]
    ms = np.zeros_like(vs)
    for i in range(1, n - 1):
        h0, h1 = ts[i] - ts[i - 1], ts[i + 1] - ts[i]
        a, b = d[i - 1], d[i]
        m = (a * h1 + b * h0) / (h0 + h1)
        if limit:
            lim = 2.6 * np.minimum(np.abs(a), np.abs(b))
            m = np.where(a * b <= 0, 0.0, np.sign(m) * np.minimum(np.abs(m), lim))
        ms[i] = m

    def f(t: float) -> F64:
        if t <= ts[0]:
            return vs[0].copy()
        if t >= ts[-1]:
            return vs[-1].copy()
        i = min(int(np.searchsorted(ts, t, side="right") - 1), n - 2)
        h = ts[i + 1] - ts[i]
        u = (t - ts[i]) / h
        return (
            vs[i] * (2 * u**3 - 3 * u * u + 1)
            + ms[i] * h * (u**3 - 2 * u * u + u)
            + vs[i + 1] * (3 * u * u - 2 * u**3)
            + ms[i + 1] * h * (u**3 - u * u)
        )

    return f

def _swinging(ts: F64, vs: F64) -> Callable[[float], F64]:
    from scipy.interpolate import CubicSpline

    c = CubicSpline(ts, vs, bc_type="clamped")

    def f(t: float) -> F64:
        x: float = min(max(t, ts[0]), ts[-1])
        return np.asarray(c(x), float)

    return f

def _resting(v: F64) -> Callable[[float], F64]:
    return lambda _t: v.copy()

def _rounded(line: Callable[[float], F64], ts: F64, soft: float, q: int) -> Callable[[float], F64]:
    """the same line seen through a small window: no jump in the acceleration at a key"""
    p = 4 * soft
    x = np.arange(ts[0] - p, ts[-1] + p + 1e-9, 1.0 / q)
    ys = np.array([line(t) for t in x])
    k = np.arange(-int(3 * soft * q), int(3 * soft * q) + 1) / q
    k = np.exp(-0.5 * (k / soft) ** 2)
    k /= k.sum()
    n = len(k) // 2
    zs = np.pad(ys, ((n, n), (0, 0)), "edge")
    smooth: F64 = np.stack([np.asarray(np.convolve(zs[:, j], k, "valid"), float) for j in range(ys.shape[1])], 1)
    return lambda t: np.array([np.interp(t, x, smooth[:, j]) for j in range(ys.shape[1])])

@overload
def curve(keys: Sequence[tuple[float, float]], soft: float = 1.1, free: bool = False, q: int = 8) -> Line: ...
@overload
def curve(
    keys: Sequence[tuple[float, tuple[float, float]]], soft: float = 1.1, free: bool = False, q: int = 8
) -> Callable[[float], tuple[float, float]]: ...
@overload
def curve(
    keys: Sequence[tuple[float, Point]], soft: float = 1.1, free: bool = False, q: int = 8
) -> Callable[[float], Point]: ...
@overload
def curve(
    keys: Sequence[tuple[float, tuple[float, ...]]], soft: float = 1.1, free: bool = False, q: int = 8
) -> Callable[[float], tuple[float, ...]]: ...
def curve(
    keys: Sequence[tuple[float, float | tuple[float, ...]]], soft: float = 1.1, free: bool = False, q: int = 8
) -> Line | Callable[[float], tuple[float, ...]]:
    """keys [(frame,number or tuple)..]. soft: frames over which every key is rounded off (0: exactly through the
    keys); free=True lets the line swing past turning points (for paths in space)"""
    ks = sorted(keys, key=lambda k: k[0])
    ts = np.array([k[0] for k in ks], float)
    vs = np.array([np.atleast_1d(np.asarray(k[1], float)) for k in ks])
    line: Callable[[float], F64]
    if len(ts) == 1:
        line = _resting(vs[0])
    elif free and len(ts) > 2:
        line = _swinging(ts, vs)
    else:
        line = _hermite(ts, vs)
    if soft > 0 and len(ts) > 1:
        line = _rounded(line, ts, soft, q)
    if np.ndim(ks[0][1]) == 0:
        return lambda t: float(line(t)[0])
    return lambda t: tuple(float(v) for v in line(t))

LAG: Final[dict[str, float]] = {"hips": -1.5, "spine": 0.0, "chest": 1.3, "neck": 2.6, "head": 3.6}

def flow(
    actor: Actor,
    keys: Sequence[Stance],
    soft: float = 1.4,
    start: float | None = None,
    until: float | None = None,
    out: float = 20,
    late: float = 0.0,
) -> None:
    """late: frames the head stays behind (minus: it goes first)"""
    ch: dict[str, list[tuple[float, float]]] = {}
    for k in keys:
        for n, x in (("side", k.side), ("fwd", k.fwd), ("up", k.up)):
            if x is not None:
                ch.setdefault("hips." + n, []).append((k.f, x))
        for turn, parts in (
            (k.hips, (("hips", 1.0),)),
            (k.torso, (("spine", 0.42), ("chest", 0.58))),
            (k.face, (("neck", 0.40), ("head", 0.60))),
        ):
            if turn is not None:
                for b, w in parts:
                    for x, v in zip(ROT, turn, strict=True):
                        ch.setdefault(f"{b}.{x}", []).append((k.f, v * w))
    t0 = min(k.f for k in keys) - 200 if start is None else start
    for c, ks in ch.items():
        b = c.split(".")[0]
        lg = LAG[b] + (late if b in ("neck", "head") else 0.0)
        g = curve(ks, soft)
        _ = actor.ly(
            ch=c,
            v=lambda t, g=g, lg=lg: g(t - lg),
            t0=t0 - 1,
            t1=t0,
            e="soft",
            o0=until,
            o1=None if until is None else until + out,
            eo="soft",
            add=True,
        )

def _filled(keys: Sequence[Reach]) -> list[_Pose]:
    """every key with what it takes over from the ones before"""
    at: Point | None = None
    el: Point = (0.45, -0.45, -0.80)
    roll, flex, dev = 0.0, 0.0, 0.0
    poses: list[_Pose] = []
    for k in keys:
        if (at := at if k.at is None else k.at) is None:
            raise ValueError(f"the first key (f{k.f}) says nothing about the place of the hand")
        el = el if k.el is None else k.el
        roll = roll if k.roll is None else k.roll
        flex = flex if k.flex is None else k.flex
        dev = dev if k.dev is None else k.dev
        poses.append(_Pose(k.f, at, el, roll, flex, dev))
    return poses

def arm(
    actor: Actor,
    sd: str,
    keys: Sequence[Reach],
    space: str = "body",
    tip: str | Vector | None = None,
    drag: float = 1.0,
    soft: float = 1.0,
    start: float | None = None,
    end: float | None = None,
    until: float | None = None,
    out: float = 24,
    shrug: float = 0.0,
    free: bool = True,
    lead: float = 1.8,
    breath: float = 1.0,
    cap: tuple[float, float] = (34.0, 20.0),
    fix: Trim | None = None,
) -> Callable[[float], Point]:
    """One unbroken line of the wrist (or of `tip`) through all points. space 'body': arm lengths from the shoulder,
    upright with her; 'world': metres.
    The hand (and what it holds) hangs behind the way of the wrist, in whatever direction the arm points, and swings
    through when the wrist slows down. fix: see aim."""
    trim = fix or Trim()
    ks = _filled(keys)
    ps = curve([(k.f, k.at) for k in ks], soft, free)
    round_ = max(soft, 1.2)
    el = curve([(k.f, k.el) for k in ks], round_)
    roll = curve([(k.f, k.roll) for k in ks], round_)
    flex = curve([(k.f, k.flex) for k in ks], round_)
    dev = curve([(k.f, k.dev) for k in ks], round_)
    m = 1 if sd == "L" else -1
    ls = 1.0 if space != "world" else actor.armlen

    def at(t: float) -> Point:
        p = np.array(ps(t))
        w = anim.wob
        return xyz(
            p + breath * ls * np.array([0.006 * w(t, 61 + m, 47), 0.006 * w(t, 63 + m, 53), 0.009 * w(t, 65 + m, 61)])
            if breath
            else p
        )

    def vel(t: float) -> F64:
        return (np.array(ps(t + 0.75)) - np.array(ps(t - 0.75))) / 1.5 / ls

    def behind(t: float) -> tuple[float, float]:
        """how far the hand is left behind, seen along the palm and along the thumb (arm lengths per frame)"""
        if space == "world":
            return 0.0, 0.0
        v = (vel(t) + 2 * vel(t - 1.5) + vel(t - 3.0)) / 4
        d = np.array(ps(t))
        d /= np.linalg.norm(d) + 1e-9
        e = np.array(el(t + lead))
        u = -(e - d * float(np.dot(e, d)))
        u /= np.linalg.norm(u) + 1e-9
        r = math.radians(roll(t - 1.0))
        p0 = np.cross(u, d)
        p = p0 * math.cos(r) - u * math.sin(r)
        h = u * math.cos(r) + p0 * math.sin(r)
        return -float(v @ p), -float(v @ h)

    def lim(x: float, most: float) -> float:
        return most * math.tanh(x / most)

    def fx(t: float) -> float:
        return flex(t - 2.0) + lim(drag * 260 * behind(t)[0], cap[0]) + trim.flex(t)

    def dv(t: float) -> float:
        return dev(t - 1.8) + lim(drag * 170 * behind(t)[1], cap[1]) + trim.dev(t)

    a = ks[0].f if start is None else start
    b = a if end is None else end
    _ = actor.arm(
        sd=sd,
        fn=actor.wristed(
            at=at,
            elbow=lambda t: el(t + lead),
            roll=lambda t: roll(t - 1.0),
            flex=fx,
            dev=dv,
            space=space,
            tip=tip,
            shrug=shrug,
        ),
        start=a - 1e-3 if b == a else a,
        end=b,
        e="io",
        until=until,
        out=out,
        lag=0.0,
    )
    hands(actor, sd, keys, until=until, out=out)
    return ps

# rest direction of the baton / the pen in the right hand, grip -> tip
STICK: Final[dict[str, Point]] = {"baton": (-0.16770, -0.27068, -0.28898), "pen": (0.04163, 0.03049, -0.16198)}

def stick_dir(actor: Actor, t: float, sd: str = "R", what: str = "baton") -> Vector:
    """world direction of the thing in her hand"""
    d = Vector(STICK[what]).normalized()
    d.x *= 1 if sd == "R" else -1
    _r, c = actor.solve(t)
    return anim.rot(0, 0, c.root[1]) @ (c["hand." + sd][0] @ d)

def aim(
    actor: Actor,
    sd: str,
    fix: Trim,
    frames: Sequence[tuple[float, Point]],
    what: str = "baton",
    ease_in: float = 6.0,
    ease_out: float | None = None,
) -> float:
    """turns the wrist a little (flex, dev) until the stick points where it has to: frames [(frame, world direction)];
    fades in over `ease_in` frames before the first and out over `ease_out` after the last (None: stays). -> largest
    turn needed"""
    ss: list[tuple[float, tuple[float, float]]] = []
    cur = [0.0, 0.0]
    fix.flex = lambda _t: cur[0]
    fix.dev = lambda _t: cur[1]
    for f, goal in frames:
        d = Vector(goal).normalized()
        x = np.array(ss[-1][1] if ss else (0.0, 0.0), float)

        def err(x: F64, f: float = f, d: Vector = d) -> F64:
            cur[:] = x.tolist()
            actor.forget()
            return np.array(stick_dir(actor, f, sd, what) - d)

        for _ in range(14):
            e = err(x)
            if np.linalg.norm(e) < 0.002:
                break
            js = np.stack([(err(x + np.eye(2)[k] * 1.0) - e) for k in (0, 1)], 1)
            s = np.linalg.lstsq(js.T @ js + 1e-7 * np.eye(2), -js.T @ e, rcond=None)[0]
            x = x + np.clip(s, -14, 14)
        ss.append((f, (x[0], x[1])))
    f0, f1 = ss[0][0], ss[-1][0]
    rest = (0.0, 0.0)
    g = curve([(f0 - ease_in, rest), *ss, *([(f1 + ease_out, rest)] if ease_out else [])], 0.4)
    fix.flex = lambda t: g(t)[0]
    fix.dev = lambda t: g(t)[1]
    actor.forget()
    return max(max(abs(a) for a in x) for _, x in ss)

def here(actor: Actor, t: float, sd: str = "R") -> Point:
    """where her wrist is at frame t, as `at` of a key in body space: a new line can begin exactly where the old one
    is"""
    _r, c = actor.solve(t)
    d = (c["hand." + sd][1] - c["upperarm." + sd][1]) / actor.armlen
    return (d.x if sd == "L" else -d.x, -d.y, d.z)

def own(actor: Actor, life: float | None = None) -> None:
    """These performances are written for the whole body: the trunk goes to every contact by itself, so the engine's
    emergency help (Actor.lean: hips that jump after a hand that falls short) stays out;
    and one single step is not a walk: the answers of the body to the hands do not switch off while the root moves
    (Actor.going), which would be a jolt."""
    actor.lean = lambda _t: Vector()
    actor.going = _none
    if life is not None:
        actor.life = life

def tool(
    actor: Actor,
    at: Callable[[float], Vec],
    elbow: anim.Spot,
    roll: anim.Value,
    flex: anim.Value,
    dev: anim.Value,
    tip: str | Vec,
    shrug: float = 0.0,
    on: str | None = None,
) -> anim.ArmPose:
    """like Actor.wristed(space='world', tip=offset), (tip: offset from the wrist or the name of a finger): the wrist
    is found by Newton's method, because with a long tool, or a hand that is much bent, the simple iteration swings
    instead of settling.
    on: a bone (chest, neck, head, hips): `at` is then a point of the rest pose that this bone carries: a hand that
    lies on her own collar, hair or hip stays there exactly, however she moves"""
    last: dict[str, _Found] = {}

    def fn(t: float, sd: str, c: anim.Figure) -> anim.Joints:
        o = actor.tip_offset(sd, tip, t) if isinstance(tip, str) else Vector(xyz(tip))
        r, y = c.root
        q = anim.rot(0, 0, y).inverted()
        w = np.array(
            q @ (Vector(xyz(at(t))) - r) if on is None else c[on][1] + c[on][0] @ (Vector(xyz(at(t))) - actor.h[on]),
        )
        es = c["chest"][0] @ anim.side_vec(sd, elbow(t) if callable(elbow) else elbow)
        loc = actor.wrist(sd, anim.now(roll, t), anim.now(flex, t), anim.now(dev, t))
        qc = c["chest"][0]

        def ends(vs: F64) -> tuple[anim.Joints, F64]:
            k = actor.arm_ik(sd, c, Vector(xyz(vs)), es, None, shrug, False, local=loc)
            qs = qc @ k[0] @ k[1] @ k[2] @ k[3]
            return k, np.array(vs) + np.array(qs @ o)

        ss = np.array(actor.shoulder(sd, c))
        d = w - ss
        before = last.get(sd)
        v = (
            ss
            + d
            / np.linalg.norm(d)
            * min(0.90 * actor.armlen, max(np.linalg.norm(d) - 0.8 * o.length, 0.3 * actor.armlen))
            if before is None or abs(t - before.t) > 3
            else before.wrist + w - before.goal
        )
        for _ in range(9):
            _k, e = ends(v)
            e = e - w
            if np.linalg.norm(e) < 4e-4:
                break
            js = np.stack([(ends(v + np.eye(3)[i] * 1e-3)[1] - w - e) / 1e-3 for i in range(3)], 1)
            s = np.linalg.solve(js.T @ js + 1e-4 * np.eye(3), -js.T @ e)
            n = np.linalg.norm(s)
            v = v + s * min(1.0, 0.12 / max(n, 1e-9))
            h = v - ss
            ls = np.linalg.norm(h)
            v = ss + h * min(1.0, 0.985 * actor.armlen / ls)
        last[sd] = _Found(t, v, w)
        return ends(v)[0]

    return anim.ArmPose(fn, world=True)

def ver(*files: str) -> str:
    """short hash of this module and of the scripts given: belongs in the name of a baked performance (sea.heroine:
    extra; seq.heroine takes the modules a script calls KIT)"""
    h = hashlib.md5()
    for p in (__file__, *files):
        h.update(Path(p.replace(".pyc", ".py")).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:8]

def hands(actor: Actor, sd: str, keys: Sequence[Reach], until: float | None = None, out: float = 14) -> None:
    """finger poses of a list of keys: each one has arrived two frames after its key"""
    p: float | None = None
    for k in keys:
        if k.hand is not None:
            a = k.f - 9 if p is None else max(p, k.f - 9)
            _ = actor.hand(sd, k.hand, a - (400 if p is None else 0), k.f + 2, "io", until=until, out=out)
            p = k.f - 4

def step(
    actor: Actor,
    sd: str,
    xy: tuple[float, float],
    yaw: float,
    fall: float,
    land: float,
    toe: float | None = None,
    wide: float = 0.0,
    fwd: float = 0.0,
    h: float = 0.045,
    settle: float = 5,
) -> None:
    """One step to xy (world) that carries her weight: the body begins to fall at `fall`, the foot is down on `land`,
    the body comes to rest `settle` frames later"""
    r, y0 = actor.root(fall)
    d = land - fall

    def e(t: float) -> float:
        return anim.stroke((t - fall) / (land + settle - fall), 0.94)

    _ = actor.ly("root.x", lambda t: r.x + (xy[0] - r.x) * e(t), fall, fall)
    _ = actor.ly("root.y", lambda t: r.y + (xy[1] - r.y) * e(t), fall, fall)
    if abs(yaw - y0) > 1e-6:
        _ = actor.ly("root.yaw", lambda t: y0 + (yaw - y0) * e(t + 1.5), fall, fall)
    g, fy = actor.stand(sd, Vector((xy[0], xy[1], 0)), yaw, wide, fwd, 5.0 if toe is None else toe)
    actor.step(sd, fall + 0.26 * d, land, g, fy, h=h)

def _reachf(actor: Actor, frame: float, sd: str, plane: Point, n: Point) -> Callable[[str, Bend], float]:
    """-> function(finger, its four angles) = how far its tip stands before the plane at `frame` (metres). The hand
    itself is solved once"""
    _rs, c = actor.solve(frame)
    qs, h = c["hand." + sd]
    r, y = c.root
    q = anim.rot(0, 0, y)
    ns = q.inverted() @ Vector(n).normalized()
    o = (q.inverted() @ (r - Vector(plane)) + h).dot(ns)
    ns = qs.inverted() @ ns
    bs = skeleton(actor.rig).bones
    w = actor.h["hand." + sd]

    def joint(name: str) -> _Joint:
        return _Joint(bs[name].matrix_local.to_quaternion(), bs[name].head_local.copy(), bs[name].tail_local.copy())

    js = {f: [joint(f"{f}{k + 1}.{sd}") for k in range(3)] for f in anim.FINGERS}

    def g(f: str, x: Bend) -> float:
        cu = [a - b for a, b in zip(x, actor.rest_curl[f], strict=True)]
        z = Quaternion()
        p, before, end = Vector(), Vector(), Vector()
        for k, b in enumerate(js[f]):
            p = p + z @ (b.head - before) if k else b.head - w
            before, end = b.head, b.tail
            z = z @ (b.turn @ actor.joint(f, k, cu, sd) @ b.turn.inverted())
        return o + (p + z @ (end - before)).dot(ns)

    return g

def _bend(f: str, b: Bend, x: float) -> Bend:
    return (
        (b[0] + x, b[1] + 0.50 * x, b[2] + 0.25 * x, b[3])
        if f != "thumb"
        else (b[0] + 0.5 * x, b[1] + 0.6 * x, b[2] + 0.6 * x, b[3])
    )

def solve_tips(
    actor: Actor,
    frame: float,
    sd: str,
    base: Fingers,
    plane: Point,
    n: Point,
    fingers: Sequence[str],
    gap: float | Mapping[str, float] = 0.002,
    rng: tuple[float, float] = (-14.0, 46.0),
    reach: Callable[[str, Bend], float] | None = None,
) -> tuple[dict[str, Bend], dict[str, float]]:
    """finger pose at `frame`: each of `fingers` bends (first joint most) from its pose in `base` until its tip lies
    `gap` (metres, or {finger: metres}) before the plane through `plane` with normal n (towards her). -> (pose,
    {finger: metres it stays short})"""
    ds = dict(base)
    left: dict[str, float] = {}
    g = reach or _reachf(actor, frame, sd, plane, n)
    for f in fingers:

        def d(x: float, f: str = f) -> float:
            return g(f, _bend(f, base[f], x)) - (gap if isinstance(gap, (int, float)) else gap[f])

        o: list[float] = np.linspace(rng[0], rng[1], 61).tolist()
        v = {x: d(x) for x in o}
        best = min(o, key=lambda x: (abs(v[x]), abs(x)))
        # of all solutions the one nearest to the pose she already has
        if c := [(min(abs(p), abs(q)), p, q) for p, q in itertools.pairwise(o) if v[p] * v[q] <= 0]:
            _, p, q = min(c)
            best = p - v[p] * (q - p) / (v[q] - v[p] + 1e-12)
        ds[f] = _bend(f, base[f], best)
        left[f] = d(best)
    return ds, left

def settle(
    actor: Actor,
    sd: str,
    f0: float,
    f1: float,
    pose: Callable[[float], Fingers],
    plane: Point,
    n: Point,
    fingers: Sequence[str],
    gap: float = 0.0015,
    q: int = 2,
) -> Callable[[float], Fingers]:
    """the finger poses pose(t) between f0 and f1, held back wherever a tip would go through the plane -> function of
    the frame for Actor.hand"""
    ts = np.arange(f0, f1 + 1e-6, 1.0 / q)
    ls: list[Fingers] = []
    for t in ts:
        d = pose(t)
        g = _reachf(actor, t, sd, plane, n)
        bad = [f for f in fingers if g(f, d[f]) < gap - 1e-4]
        ls.append(solve_tips(actor, t, sd, d, plane, n, bad, gap, reach=g)[0] if bad else d)
    vs = {f: np.array([d[f] for d in ls], float) for f in anim.FINGERS}

    def bend(t: float, v: F64) -> Bend:
        a, b, c, d = (float(np.interp(t, ts, v[:, k])) for k in range(4))
        return a, b, c, d

    return lambda t: {f: bend(t, v) for f, v in vs.items()}

def stream(d: Point = (1, -0.3, 0), k: float = 0.72) -> Wind:
    """wind of S12 and S13, one and the same on both sides of the cut: steady enough that the hair never falls, always
    away from what she looks at"""
    from char.lib import dyn

    return dyn.strong_side(d, k=k, base=5.0, gust=2.6, wave=3.2)

def astern(actor: Actor, k: float = 0.6, up: float = 0.05) -> Callable[[float, F64], F64]:
    """air that always comes from where she looks: in a fast turn it keeps the hair behind her instead of winding it
    round her waist"""
    from char.lib import dyn

    w = dyn.strong_side((0, 1, 0), k=k)

    def f(t: float, xs: F64) -> F64:
        y = math.radians(actor.root(t * 24.0)[1])
        d = np.array([-math.sin(y), math.cos(y), up])
        w.d = d / np.linalg.norm(d)
        return w(t, xs)

    return f

# ---------------------------------------------------------------- S10 and the wall of S11 are one performance:
# the camera goes through the cut without a step (flora_field.lens ends in plan11.cam_a), so she does too
# she turns her back to us while the field rises behind her
TURN: Final[list[tuple[float, int]]] = [
    (790, -12),
    (858, -12),
    (866.5, -5),
    (873, -16),
    (879, -38),
    (890, -74),
    (901, -108),
    (912, -138),
    (922, -161),
    (930, -174),
    (938, -180),
    (960, -180),
]
# the air of both shots: her hair must not notice the cut
FS_WIND: Final[list[tuple[float, str, Point, float]]] = [
    (780, "calm", (0.6, 0.3, 0), 1.0),
    (846, "calm", (0.6, 0.4, 0), 1.2),
    (862, "updraft", (0.5, 0.5, 0), 0.42),
    (884, "updraft", (0.5, 0.5, 0), 0.55),
    (904, "sea_breeze", (-0.9, -0.2, 0), 1.0),
    (918, "sea_breeze", (-0.5, 0.6, 0.05), 1.0),
    (930, "strong_side", (-0.16, 1, 0.10), 0.75),
    (958, "strong_side", (-0.14, 1, 0.18), 1.1),
]
# a hand that keeps something small against the breast
HEART: Final[Fingers] = {
    "thumb": (6, 8, 6, 10),
    "index": (13, 18, 9, 6),
    "middle": (22, 23, 11, 1),
    "ring": (27, 25, 12, 1),
    "pinky": (21, 23, 11, 7),
}

def flowers_and_sea(actor: Actor, c: tuple[float, float], lens: Callable[[float], Vec]) -> None:
    """f834-957 round the point c. She lets one seed fall and watches it; what it wakes lifts her hand and her face
    (eyes open on beat 3, f856); she gathers it at her heart and sows it over the whole sea on the downbeat (f879);
    the sweep carries her round in one slow turn, a foot on every beat; the arms come down with the first gust (f897).
    Then she stands before the wave and gets one hand under it: the sea stands up as far as her palm rises (924, 935,
    946)."""
    own(actor)
    o = Vector((c[0], c[1], 0))
    yaw = curve(TURN, 2.2)
    y0 = TURN[0][1]
    actor.place(c, yaw=y0)
    actor.poise("R", fwd=0.070, toe=24)
    _ = actor.ly("root.yaw", yaw, -1e8, -1e8, "lin")

    def st(sd: str, y: float, w: float, f: float, toe: float) -> tuple[Vector, float]:
        return actor.stand(sd, o, y, w, f, toe)

    for sd, a, b, y, w, f, toe in (
        ("R", 871.5, 879, -58, 0.050, 0.05, 14),
        ("L", 881.5, 890, -88, 0.025, 0.02, 8),
        ("R", 893, 901, -126, 0.045, 0.04, 12),
        ("L", 904, 912, -152, 0.022, 0.02, 6),
        ("R", 915.5, 924, -184, 0.045, 0.03, 12),
        ("L", 927.5, 934, -180, 0.030, 0.045, 6),
    ):
        actor.step(sd, a, b, *st(sd, y, w, f, toe), h=0.035)
    flow(
        actor=actor,
        keys=[
            Stance(f=836, side=0.010, fwd=0.012, up=-0.022, hips=(7, 1, 4), torso=(12, 2, -4), face=(20, 4, -2)),
            Stance(f=847, side=0.010, fwd=0.010, up=-0.022, hips=(7, 1, 4), torso=(12, 2, -4), face=(20, 4, -2)),
            Stance(f=853, side=0.016, up=-0.012, hips=(4, 1, 3), torso=(6, 1, -2), face=(16, 3, 0)),
            Stance(f=858, side=0.022, fwd=0.004, up=0.000, hips=(1, 2, 1), torso=(-1, -3, 2), face=(1, -4, 5)),
            Stance(f=864.5, side=0.026, fwd=-0.006, up=0.004, hips=(0, 3, 5), torso=(-3, -4, 11), face=(0, -6, 1)),
            Stance(f=868, side=0.020, up=-0.012, hips=(2, 2, -3), torso=(2, -2, 10), face=(3, -4, 4)),
            Stance(f=874, side=-0.004, fwd=0.010, up=-0.010, hips=(1, -1, -9), torso=(-2, 3, -6), face=(-2, 2, -8)),
            Stance(f=879.5, side=-0.022, fwd=0.012, up=0.008, hips=(-1, -3, -7), torso=(-8, 5, -9), face=(-5, 4, -14)),
            Stance(f=890, side=0.014, up=-0.006, hips=(0, 2, -6), torso=(-7, 2, -7), face=(-6, 2, -12)),
            Stance(f=896, side=0.004, fwd=0.0, up=0.006, hips=(0, 0, -6), torso=(-8, 0, -5), face=(-5, 0, -10)),
            Stance(f=901, side=-0.018, up=-0.018, hips=(3, -2, -7), torso=(3, -3, -4), face=(4, 0, -14)),
            Stance(f=912, side=0.018, up=-0.010, hips=(1, 2, -8), torso=(-1, 2, -8), face=(-3, 2, -24)),
            Stance(f=921, side=-0.010, up=-0.010, hips=(1, -1, -7), torso=(-2, -1, -8), face=(-8, 1, -18)),
            Stance(f=929, side=-0.024, fwd=0.010, up=-0.034, hips=(4, -3, -4), torso=(7, -6, -10), face=(-10, 2, -2)),
            Stance(f=936, side=-0.010, fwd=0.006, up=-0.018, hips=(2, -1, 2), torso=(1, -1, -4), face=(-14, 1, 2)),
            Stance(f=946.5, side=0.018, fwd=-0.004, up=0.004, hips=(-1, 3, 6), torso=(-9, 4, 5), face=(-17, -2, 3)),
            Stance(f=960, side=0.026, fwd=-0.010, up=0.004, hips=(-2, 3.5, 7), torso=(-12, 5, 7), face=(-20, -3, 3)),
        ],
        soft=1.6,
    )
    rs = [
        Reach(f=820, at=(-0.16, 0.80, -0.50), el=(0.70, -0.40, -0.72), roll=74, flex=18, dev=-4, hand="pinch"),
        Reach(f=833, at=(-0.16, 0.80, -0.50), hand="pinch"),
        Reach(f=840, at=(-0.15, 0.82, -0.47), flex=6, hand="open"),
        Reach(f=848, at=(-0.13, 0.80, -0.52), roll=66, flex=14, hand="elegant"),
        Reach(f=853, at=(-0.14, 0.70, -0.42), roll=30, flex=22, dev=2),
        Reach(f=858, at=(-0.27, 0.57, -0.16), el=(0.74, -0.28, -0.70), roll=-8, flex=20, dev=5, hand=HEART),
        Reach(f=865, at=(-0.43, 0.53, -0.015), el=(0.80, -0.22, -0.66), roll=-18, flex=19, dev=6),
        Reach(f=868.3, at=(-0.41, 0.57, -0.04), roll=-12, flex=20),
        Reach(f=872, at=(0.02, 0.85, 0.13), el=(0.74, -0.26, -0.68), roll=-4, flex=10, hand="open"),
        Reach(f=875.5, at=(0.62, 0.70, 0.23), el=(0.48, -0.44, -0.78), roll=-18, flex=0),
        Reach(f=879.5, at=(0.90, 0.32, 0.18), el=(0.40, -0.50, -0.78), roll=-30, flex=-10, dev=2),
        Reach(f=889, at=(0.93, 0.18, 0.18), roll=-38, flex=-10),
        Reach(f=894.5, at=(0.88, 0.22, 0.24), roll=-10, flex=-6, hand="elegant"),
        Reach(f=900.5, at=(0.62, 0.34, -0.56), el=(0.55, -0.55, -0.62), roll=52, flex=-14),
        Reach(f=912, at=(0.56, 0.10, -0.78), el=(0.45, -0.72, -0.52), roll=34, flex=8),
        Reach(f=922, at=(0.50, 0.02, -0.82), roll=6, flex=12),
        Reach(f=929, at=(0.44, 0.30, -0.80), el=(0.42, -0.72, -0.55), roll=-62, flex=6, hand="open"),
        Reach(f=935.5, at=(0.72, 0.42, -0.44), el=(0.34, -0.62, -0.70), roll=-74, flex=-6),
        Reach(f=946.5, at=(0.90, 0.34, 0.06), el=(0.28, -0.50, -0.82), roll=-78, flex=-14),
        Reach(f=960, at=(0.88, 0.30, 0.22), roll=-80, flex=-16),
    ]
    ls = [
        Reach(f=820, at=(0.32, 0.02, -0.90), el=(0.70, -0.66, -0.25), roll=12, flex=8, hand="court"),
        Reach(f=846, at=(0.32, 0.04, -0.90)),
        Reach(f=857, at=(0.30, 0.16, -0.88), roll=20, flex=10),
        Reach(f=866, at=(0.16, 0.46, -0.68), el=(0.75, -0.50, -0.42), roll=46, flex=16, hand="elegant"),
        Reach(f=870.5, at=(0.12, 0.54, -0.62), roll=40),
        Reach(f=876, at=(0.44, 0.74, -0.34), roll=4, flex=8, hand="open"),
        Reach(f=883.5, at=(0.86, 0.36, -0.16), el=(0.40, -0.52, -0.76), roll=-30, flex=-6),
        Reach(f=892, at=(0.90, 0.16, -0.20), roll=-36, flex=-10),
        Reach(f=897, at=(0.86, 0.18, -0.18), roll=-6),
        Reach(f=904, at=(0.56, 0.26, -0.74), el=(0.55, -0.60, -0.55), roll=40, flex=-8, hand="elegant"),
        Reach(f=915, at=(0.42, 0.02, -0.88), roll=24, flex=8, hand="court"),
        Reach(f=930, at=(0.36, -0.10, -0.90), el=(0.55, -0.75, -0.35), roll=16, flex=8),
        Reach(f=946, at=(0.46, -0.14, -0.84), roll=22, flex=2, hand="elegant"),
        Reach(f=960, at=(0.48, -0.12, -0.83), roll=24, flex=0),
    ]
    _ = arm(actor, "R", rs, soft=1.4)
    _ = arm(actor, "L", ls, soft=1.6)
    seed = o + Vector((0, -c[1] if c[1] else -0.62, 0.05))
    _ = actor.look(lambda t: seed, 700, 720, until=849, out=10, w=0.72)
    _ = actor.look(lambda t: lens(t), 850, 858, until=868, out=10, w=0.95)

    def sky(t: float) -> Vector:
        return Vector((0, 60, 16 + 30 * anim.clamp((t - 918) / 38.0)))

    _ = actor.look(sky, 914, 928, w=0.62)

def play_face(sid: str, track: FaceTrack, f0: int, f1: int, px: int = 2048, through: float = 0.5) -> str:
    """a drawn face from a plain track (char/lib/face.py), painted once however many processes start together, and
    shown on her head"""
    from char.lib import face

    h = hashlib.md5((repr(sorted(track.items())) + f"{px}{f0}{f1}" + face.version()).encode()).hexdigest()[:8]
    d = ROOT + f"/shots/_cache/face_{sid}_{h}"
    ok = Path(d + "/done")
    lock = Path(d + ".lock")
    if not ok.exists():
        try:
            os.makedirs(lock)
            mine = True
        except FileExistsError:
            mine = False
        t = time.time()
        while not mine and not ok.exists() and time.time() - t < 240:
            time.sleep(1.0)
        if not ok.exists():
            _ = face.bake_face(track, f0, f1, d, px=px)
            _ = ok.write_text("ok")
        with contextlib.suppress(OSError):
            lock.rmdir()
    _ = face.apply_face(None, d)
    _ = face.see_through(amount=through)
    return d
