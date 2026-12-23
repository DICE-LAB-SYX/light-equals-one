from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import final

from common.kinds import U8, Fingers, Point

# what the face shows, as keys of its drawing: {parameter of char/lib/face.py: [(frame, value)]}
type FaceValue = float | str | U8 | Sequence[float] | Mapping[str, float] | None
type FaceTrack = Mapping[str, Sequence[tuple[float, FaceValue]]]

@final
@dataclass(slots=True, frozen=True)
class Stroke:
    """One key of Actor.gesture. at: where the wrist arrives at frame f, (out, forward, up) from the shoulder in arm
    lengths. What a key leaves out of elbow, turn and hand goes on from the key before, everything else gets the default
    that Actor.gesture describes."""

    at: Point
    f: float = 0.0
    go: float | None = None
    via: Sequence[Point] = ()
    el: Point | None = None
    roll: float | None = None
    flex: float | None = None
    dev: float | None = None
    hand: str | Fingers | None = None
    snap: float | None = None
    skew: float | None = None
    ant: float | None = None
    pre: float | None = None
    over: float | None = None
    drift: Point | None = None

@final
@dataclass(slots=True, frozen=True)
class Sway:
    """One key of Actor.sway: the body arrives at frame f. side, fwd, up in metres; hips, torso, face = (pitch, roll,
    yaw) in degrees. What it leaves out stays as it was."""

    f: float = 0.0
    go: float | None = None
    side: float | None = None
    fwd: float | None = None
    up: float | None = None
    hips: Point | None = None
    torso: Point | None = None
    face: Point | None = None
    late: float = 0.0
    over: float = 0.05
    skew: float = 0.88
