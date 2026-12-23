from __future__ import annotations

from collections.abc import Callable, Sequence
import contextlib
import hashlib
import math
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Final

from char.lib.acting import FaceTrack, Sway
from char.lib.gain import Gain, Gains
from common.bl import find, mesh, scene
from common.kinds import F64, Fingers, Point, Vec, xyz
from common.paths import ROOT

import numpy as np

if TYPE_CHECKING:
    from char.lib.anim import Actor
    from char.lib.dyn import Air

    import bpy
    from mathutils import Vector

type Target = Vec | Callable[[int], Vec]
type Glance = tuple[float, Target] | tuple[float, Target, float]

R: Final[str] = ROOT
# dyn.bake(gain=CALM): the gusts of her strokes take the hair of the back; the locks before her shoulders follow the
# body, so nothing is blown over her face
CALM: Final[Gains] = {"hair_s": Gain(wind=0.55)}

def air(w: Air, ls: Sequence[tuple[float, Point, float, float]]) -> Air:
    """the air of the place and what her strokes do to it. w: a wind of dyn.py. ls: (frame, push in m/s2 (x,y,z),
    frames it takes to swell, frames it takes to die away).
    Lift takes the cloth and the ends of the hair; round the face the air stays quiet, so no lock is thrown over it. A
    push downwards (z<0) holds the hair of the back while she drops with a stroke: else it stays up in the air and
    stands on end"""

    def f(t: float, xs: F64) -> F64:
        a = w(t, xs)
        fr = t * 24.0
        z = xs[:, 2:3] - xs[:, 2].min()
        up = np.clip((z - 0.10) / 0.50, 0.12, 1.0) * np.clip((1.50 - z) / 0.25, 0.10, 1.0)
        for f0, v, r, d in ls:
            u = (fr - f0) / (r if fr < f0 else d)
            if abs(u) < 3:
                q = np.array(v, float) * math.exp(-u * u)
                a = (
                    a
                    + q * np.array([1.0, 1.0, 0.0]) * np.clip((1.62 - z) / 0.30, 0.25, 1.0)
                    + np.array([0, 0, 1.0]) * q[2] * (up if q[2] > 0 else np.clip((z - 0.35) / 0.40, 0.1, 1.0))
                )
        return a

    return f

def proud(w: float = 0.55) -> dict[str, float]:
    """a closed, level mouth, the corners just drawn in, for pictures in which she is seen from afar. By itself it
    reads as no expression: a picture needs a thought of its own beside it. From a low lens the round of the face
    pulls the corners down, there it takes more (.8-.9)"""
    return {"neutral": 1.0 - w, "faint": w}

def line(
    actor: Actor, bone: str, a: Vec, b: Vec, f0: float, f1: float, step: float = 0.5
) -> Callable[[float, float], Vector]:
    """a prop in one hand as a path for the other one: -> way(t,u), the world point at share u of the way from a to b
    (points in rest space, as baton.hold returns them), read off the performance as it stands NOW.
    Call it when the arm that holds the prop is finished and before the other arm is laid on it, else the two would
    chase each other"""
    from mathutils import Vector

    n = round((f1 - f0) / step) + 1
    ts = [f0 + i * step for i in range(n)]
    qs = np.array([[*actor.point(t, bone, a), *actor.point(t, bone, b)] for t in ts])

    def way(t: float, u: float) -> Vector:
        q = np.array([np.interp(t, ts, qs[:, i]) for i in range(6)])
        return Vector(xyz(q[:3] * (1 - u) + q[3:] * u))

    return way

def stroke(
    actor: Actor,
    sd: str,
    where: Callable[[float, float], Vector],
    f0: float,
    f1: float,
    u: Sequence[tuple[float, float]],
    el: Point,
    roll: float,
    flex: float = 0.0,
    dev: float = 0.0,
    hand: str | Fingers | None = None,
    lead: float = 5.0,
    out: float = 6.0,
    off: Point = (0, 0, 0),
    tip: str = "middle",
) -> None:
    """the finger tips of hand sd glide along a line(): u = keys (frame, share of the way); they arrive on f0 and let
    go at f1. The contact is exact: two hands that really do one thing"""
    from mathutils import Vector

    x, y = zip(*u, strict=True)

    def at(t: float) -> Point:
        return xyz(where(t, float(np.interp(t, x, y))) + Vector(off))

    _ = actor.arm(
        sd=sd,
        fn=actor.wristed(at, el, roll, flex, dev, space="world", tip=tip),
        start=f0 - lead,
        end=f0,
        e="soft",
        until=f1,
        out=out,
        lag=0.5,
    )
    if hand:
        _ = actor.hand(sd, hand, f0 - lead, f0 - 1, until=f1 - 1, out=out)

# two fingers, as one strokes a blade
SWORD: Final[Fingers] = {
    "thumb": (10, 14, 34, 2),
    "index": (4, 6, 3, -3),
    "middle": (5, 7, 3, 0),
    "ring": (66, 80, 44, 0),
    "pinky": (70, 78, 42, 0),
}

def pose(
    head: Point,
    f: float,
    go: float | None = None,
    side: float | None = None,
    fwd: float | None = None,
    up: float | None = None,
    hips: Point | None = None,
    torso: Point | None = None,
    late: float = 0.0,
    over: float = 0.05,
    skew: float = 0.88,
) -> Sway:
    """a key for Actor.sway in which head=(pitch, roll, yaw) says how the head stands in the room, whatever hips and
    chest do under it: eyes on the target while the body throws itself about"""
    h, t = hips or (0, 0, 0), torso or (0, 0, 0)
    return Sway(
        f=f,
        go=go,
        side=side,
        fwd=fwd,
        up=up,
        hips=hips,
        torso=torso,
        face=(head[0] - h[0] - t[0], head[1] - h[1] - t[1], head[2] - h[2] - t[2]),
        late=late,
        over=over,
        skew=skew,
    )

def eyes(
    rig: bpy.types.Object, plan: Sequence[Glance], f0: float, f1: float, lim: Point = (0.62, -0.5, 0.45)
) -> dict[str, list[tuple[float, float]]]:
    """where she looks, as keys for face.bake_face. plan: [(frame at which the eyes begin to move, world point or
    function of the frame, frames the leap takes (2: a glance, 4: under a blink))]. The first entry is where they are
    before. Call it when the body is baked and the rig stands where it belongs"""
    from char.lib import face

    sc = scene()
    keep = sc.frame_current
    hid = [
        o
        for o in sc.objects
        if o is not rig and o.type in ("MESH", "CURVE", "CURVES", "POINTCLOUD") and not o.hide_viewport
    ]

    def s(x: float) -> float:
        q = max(0.0, min(1.0, x))
        return q * q * (3 - 2 * q)

    def at(p: Target, f: int) -> F64:
        return np.array(p(f) if callable(p) else p, float)

    xs: list[tuple[float, float]] = []
    ys: list[tuple[float, float]] = []
    for o in hid:
        o.hide_viewport = True
    try:
        for f in range(int(f0), int(f1) + 1):
            p = at(plan[0][1], f)
            for glance in plan[1:]:
                k = s((f - glance[0]) / (glance[2] if len(glance) == 3 else 2.0))
                p = p * (1 - k) + at(glance[1], f) * k
            x, y = face.gaze_to(rig, xyz(p), f)
            xs.append((f, round(max(-lim[0], min(lim[0], x)), 2)))
            ys.append((f, round(max(lim[1], min(lim[2], y)), 2)))
    finally:
        for o in hid:
            o.hide_viewport = False
        sc.frame_set(keep)
    return {"gaze_x": xs, "gaze_y": ys}

def paint(name: str, track: FaceTrack, f0: float, f1: float, px: int = 2048, through: float = 0.5) -> str:
    """paint a face track once for all render processes (the others wait for the finished folder) and let her wear it"""
    from char.lib import face

    import bpy

    a, b = int(f0), int(f1)
    k = hashlib.md5((repr(sorted(track.items())) + repr((a, b, px)) + face.version()).encode()).hexdigest()[:10]
    d = f"{R}/blender/shots/_cache/face_{name}_{k}"
    ok, lock = Path(d + "/done"), Path(d + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    while not ok.exists():
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            with contextlib.suppress(OSError):
                if time.time() - lock.stat().st_mtime > 240:
                    lock.unlink()
            time.sleep(1.0)
            continue
        try:
            _ = face.bake_face(track, a, b, d, px=px)
            _ = ok.write_text("ok")
        finally:
            lock.unlink()
    for o in bpy.data.objects:
        if o.type == "MESH" and any(m and m.node_tree and find(m.node_tree.nodes, "FACE") for m in mesh(o).materials):
            _ = face.apply_face(o, d)
            _ = face.see_through(amount=through)
            break
    return d
