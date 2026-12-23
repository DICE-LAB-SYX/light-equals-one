from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
from typing import Final, NamedTuple, final

from blender.shots import act_kit
from char.lib import dyn
from char.lib.acting import FaceTrack, FaceValue, Stroke, Sway
from char.lib.anim import Actor
from char.lib.gain import Gain, Gains
from common.kinds import Point

import bpy
from mathutils import Vector

F: Final[list[int]] = [2364 + 45 * k for k in range(7)]
GO: Final[float] = -2.5

@final
class Poster(NamedTuple):
    """One picture: colours of the wall, of light, shade and rim, where the camera stands (turn: degrees, 0 = in front
    of her), the height it looks at, its lens, how far it stands aside, the ink line."""

    wall: str
    key: str
    shade: str
    rim: str
    turn: float
    height: float
    away: float
    look: float
    lens: float
    aside: float
    line: float

POSTERS: Final[list[Poster]] = [
    Poster("#B8360F", "#FFF1E2", "#7A2A1C", "#FFC98F", -24, 0.75, 3.15, 1.22, 42, 0.10, 0.62),
    Poster("#0C0908", "#FFE9D2", "#50526A", "#FF9A55", 28, 1.45, 2.35, 1.36, 50, -0.12, 0.50),
    Poster("#16233F", "#EAF0FF", "#3E4C78", "#FFB777", -62, 1.05, 2.60, 1.26, 45, 0.16, 0.55),
    Poster("#F1E8DA", "#FFFFFF", "#B79C92", "#FFFFFF", 14, 0.32, 3.00, 1.12, 35, 0.00, 0.65),
    Poster("#D9A24A", "#FFF4DC", "#7E4A22", "#FFF0C8", 152, 1.55, 2.55, 1.34, 50, -0.10, 0.55),
    Poster("#120C0A", "#FFE2C4", "#4C4E62", "#FFA15E", -12, 1.52, 1.75, 1.44, 55, 0.06, 0.40),
    Poster("#C2400F", "#FFF3E4", "#7C2C18", "#FFD39C", 36, 0.55, 3.30, 1.18, 40, 0.00, 0.62),
]

def play(actor: Actor, tip: Vector, butt: Vector) -> list[int]:
    """R holds the baton (tip and butt: its two ends in rest space, from baton.hold). at = (out, forward, up)
    from the shoulder in arm lengths; frames count from the cut"""
    p = act_kit.pose
    k_r: list[Stroke] = []
    k_l: list[Stroke] = []
    k_b = [Sway(f=F[0] - 34)]

    def at_cut(k: int, q: Stroke) -> Stroke:
        return replace(q, f=F[k] + q.f, go=None if q.go is None else F[k] + q.go, ant=0 if q.ant is None else q.ant)

    def right(k: int, *ks: Stroke) -> None:
        k_r.extend(replace(at_cut(k, q), hand="baton") for q in ks)

    def left(k: int, *ks: Stroke) -> None:
        # between two posters, unseen, it goes round the outside: straight up it would catch the sash and lift it to
        # her face
        k_l.extend(
            replace(at_cut(k, q), via=[(0.88, 0.12, -0.44), (0.60, 0.62, -0.40)]) if k and q.go == -24 else at_cut(k, q)
            for q in ks
        )

    def trunk(k: int, *ks: Sway) -> None:
        k_b.extend(replace(q, f=F[k] + q.f, go=None if q.go is None else F[k] + q.go) for q in ks)

    # 作  the baton comes down across her while the other hand flies up beside her face: scissors. Then the wrist
    # throws the tip up again
    right(
        0,
        Stroke(f=GO, go=-24, at=(0.20, -0.14, 0.955), el=(0.86, -0.50, -0.16), roll=22, flex=-15, dev=-34),
        Stroke(
            f=3.5,
            go=-1.6,
            at=(-0.34, 0.56, -0.46),
            via=[(0.80, 0.02, 0.50), (0.82, 0.44, -0.02), (0.28, 0.82, -0.30)],
            el=(0.80, -0.18, -0.56),
            roll=52,
            flex=2,
            dev=-34,
            snap=1.25,
            over=0.16,
        ),
        Stroke(
            f=8, go=4.2, at=(-0.38, 0.60, -0.30), el=(0.84, -0.12, -0.50), roll=46, flex=-6, dev=-4, over=0.05, snap=0.7
        ),
        Stroke(f=13, go=8, at=(-0.34, 0.60, -0.26), el=(0.84, -0.12, -0.50), roll=44, flex=-8, dev=2, over=0, snap=0),
    )
    left(
        0,
        Stroke(f=GO, go=-24, at=(0.62, 0.30, -0.50), el=(0.62, -0.60, -0.50), roll=30, flex=-6, hand="court"),
        Stroke(
            f=5,
            go=-0.5,
            at=(0.34, 0.44, 0.34),
            via=[(0.50, 0.58, -0.14)],
            el=(0.62, -0.22, -0.75),
            roll=8,
            flex=-4,
            dev=0,
            hand=act_kit.SWORD,
            over=0.10,
            snap=0.9,
        ),
        Stroke(
            f=11,
            go=6,
            at=(0.30, 0.50, 0.26),
            el=(0.62, -0.22, -0.75),
            roll=16,
            flex=-2,
            hand=act_kit.SWORD,
            over=0.03,
            snap=0.3,
        ),
    )
    trunk(
        0,
        p((-10, 1, 0), f=GO - 0.5, go=-25, side=-0.036, fwd=-0.066, up=0.018, hips=(-5, 3, -14), torso=(-13, 1, -22)),
        p(
            head=(5, -2, -8),
            f=4.5,
            go=-3.0,
            side=0.026,
            fwd=0.090,
            up=-0.064,
            hips=(6, -2, 13),
            torso=(17, 2, 24),
            late=-1.0,
            over=0.09,
        ),
        p((-4, -4, -10), f=10, go=5, side=0.030, fwd=0.070, up=-0.050, hips=(4, -3, 14), torso=(9, 4, 20), late=0.0),
    )
    # 品  she tastes it: the baton rises before her lips, two fingers stroke along it from the grip to the tip, and the
    # eyes, which went with them, come to us
    right(
        1,
        Stroke(f=GO, go=-24, at=(-0.10, 0.46, -0.42), el=(0.80, -0.40, -0.45), roll=40, flex=6, dev=-20),
        Stroke(
            f=2.5,
            go=GO,
            at=(-0.34, 0.44, -0.15),
            el=(0.84, -0.24, -0.48),
            roll=50,
            flex=2,
            dev=-20,
            over=0.07,
            snap=0.8,
        ),
        Stroke(
            f=12, go=3, at=(-0.24, 0.46, -0.08), el=(0.86, -0.26, -0.43), roll=44, flex=-2, dev=-14, over=0, snap=0.1
        ),
    )
    left(
        1,
        Stroke(f=GO, go=-24, at=(-0.20, 0.46, -0.30), el=(0.80, -0.30, -0.52), roll=20, flex=10, hand="cupped"),
        Stroke(
            f=0, go=GO, at=(-0.10, 0.50, 0.02), el=(0.74, -0.40, -0.54), roll=30, flex=4, hand=act_kit.SWORD, over=0
        ),
        Stroke(
            f=12,
            go=8.5,
            at=(0.62, 0.40, 0.44),
            el=(0.56, -0.46, -0.69),
            roll=10,
            flex=-14,
            hand="elegant",
            over=0.05,
            snap=0.7,
        ),
    )
    trunk(
        1,
        p((6, 4, -30), f=GO - 0.5, go=-25, side=-0.030, fwd=-0.020, up=-0.026, hips=(2, 3, -10), torso=(6, -2, -16)),
        p((5, 3, 16), f=3, go=-3, side=0.024, fwd=0.030, up=-0.012, hips=(0, -4, 14), torso=(3, 2, 16), late=1.0),
        p((-7, 5, 18), f=9.5, go=3.5, side=0.040, fwd=0.045, up=-0.010, hips=(0, -5, 18), torso=(-3, 4, 22), late=0.0),
    )
    # 第  a thrust in two strokes: the baton shoots out, the other palm strikes the hand that holds it and drives it on
    right(
        2,
        Stroke(f=GO, go=-24, at=(0.44, -0.26, -0.06), el=(0.62, -0.76, -0.18), roll=62, flex=-4, dev=-22),
        Stroke(
            f=2.8,
            go=-2.3,
            at=(-0.06, 0.80, 0.05),
            via=[(0.26, 0.40, -0.02)],
            el=(0.70, -0.12, -0.70),
            roll=62,
            flex=2,
            dev=-29,
            over=0.05,
            snap=1.2,
        ),
        Stroke(
            f=6.6,
            go=4.6,
            at=(-0.10, 0.93, 0.08),
            el=(0.66, -0.10, -0.74),
            roll=62,
            flex=2,
            dev=-28,
            over=0.10,
            snap=1.2,
        ),
        Stroke(f=13, go=7.5, at=(-0.10, 0.92, 0.10), el=(0.66, -0.10, -0.74), roll=60, flex=0, dev=-26, over=0, snap=0),
    )
    left(
        2,
        Stroke(f=GO, go=-24, at=(-0.10, 0.62, -0.16), el=(0.70, -0.40, -0.59), roll=20, flex=-20, hand="open"),
        Stroke(
            f=2.2,
            go=GO,
            at=(0.40, 0.06, -0.04),
            el=(0.76, -0.62, -0.18),
            roll=30,
            flex=-14,
            hand="open",
            over=0.03,
            snap=0.6,
        ),
        Stroke(
            f=5.6,
            go=2.4,
            at=(-0.42, 0.72, 0.02),
            el=(0.76, -0.20, -0.62),
            roll=66,
            flex=-10,
            hand="open",
            over=0.02,
            snap=1.2,
        ),
        Stroke(
            f=13,
            go=6.5,
            at=(-0.44, 0.78, 0.05),
            el=(0.76, -0.20, -0.62),
            roll=60,
            flex=-8,
            hand="court",
            over=0,
            snap=0,
        ),
    )
    trunk(
        2,
        p((-2, 0, -20), f=GO - 0.5, go=-25, side=-0.010, fwd=-0.075, up=-0.030, hips=(0, 2, -14), torso=(-6, 2, -24)),
        p((0, -2, -20), f=3.2, go=-3, side=0.0, fwd=0.080, up=-0.044, hips=(4, 0, 8), torso=(6, 0, 10), late=-1.0),
        p((-5, -3, -30), f=8, go=4, side=0.004, fwd=0.125, up=-0.056, hips=(5, 0, 4), torso=(9, 2, 4), late=-1.0),
    )
    # 5  from the earth to the sky; the other hand shoots out at us, all five fingers
    right(
        3,
        Stroke(f=GO, go=-24, at=(0.16, 0.40, -0.80), el=(0.80, -0.60, -0.10), roll=30, flex=16, dev=-4),
        Stroke(
            f=4,
            go=GO,
            at=(0.46, 0.02, 0.80),
            via=[(0.62, 0.66, -0.20), (0.74, 0.44, 0.36)],
            el=(0.82, -0.50, -0.28),
            roll=26,
            flex=-6,
            dev=-26,
            over=0.08,
        ),
        Stroke(
            f=12, go=4.5, at=(0.30, -0.08, 0.90), el=(0.86, -0.46, -0.20), roll=20, flex=-14, dev=-38, over=0, snap=0.3
        ),
    )
    left(
        3,
        Stroke(f=GO, go=-24, at=(-0.10, 0.50, -0.30), el=(0.80, -0.30, -0.50), roll=20, flex=20, hand="fist"),
        Stroke(
            f=6,
            go=1.0,
            at=(0.62, 0.66, -0.16),
            via=[(0.24, 0.66, -0.26)],
            el=(0.62, -0.40, -0.67),
            roll=44,
            flex=-10,
            dev=0,
            hand=act_kit.SWORD,
            over=0.08,
            snap=1.1,
        ),
        Stroke(
            f=13,
            go=7,
            at=(0.70, 0.62, -0.06),
            el=(0.66, -0.36, -0.66),
            roll=36,
            flex=-8,
            hand=act_kit.SWORD,
            over=0,
            snap=0.2,
        ),
    )
    trunk(
        3,
        p((20, 0, 2), f=GO - 0.5, go=-25, side=0.022, fwd=0.030, up=-0.100, hips=(10, -3, 2), torso=(15, 2, 2)),
        p(
            head=(-8, -2, 2),
            f=5,
            go=-3.7,
            side=-0.030,
            fwd=-0.010,
            up=0.020,
            hips=(-3, 5, -8),
            torso=(-10, -5, -9),
            late=1.0,
        ),
        p(
            head=(-12, -4, 4),
            f=11,
            go=5.5,
            side=-0.044,
            fwd=0.010,
            up=0.012,
            hips=(-3, 7, -10),
            torso=(-8, -8, -6),
            late=0.0,
        ),
    )
    # .   the arms fly open before the white sun, and go on opening until the cut
    right(
        4,
        Stroke(f=GO, go=-24, at=(-0.22, 0.52, -0.16), el=(0.80, -0.10, -0.58), roll=30, flex=10, dev=0),
        Stroke(
            f=5,
            go=GO,
            at=(0.93, 0.02, 0.30),
            via=[(0.30, 0.74, 0.10), (0.72, 0.50, 0.26)],
            el=(0.30, -0.50, -0.81),
            roll=22,
            flex=-8,
            dev=-22,
            over=0.05,
        ),
        Stroke(
            f=12, go=5.5, at=(0.84, -0.16, 0.48), el=(0.34, -0.56, -0.75), roll=14, flex=-14, dev=-30, over=0, snap=0.3
        ),
    )
    left(
        4,
        Stroke(f=GO, go=-24, at=(-0.06, 0.50, -0.52), el=(0.80, -0.40, -0.45), roll=20, flex=16, hand="elegant"),
        Stroke(
            f=7,
            go=-1.0,
            at=(0.95, 0.02, 0.32),
            via=[(0.44, 0.72, -0.34), (0.84, 0.46, 0.06)],
            el=(0.30, -0.50, -0.81),
            roll=-30,
            flex=-16,
            hand="open",
            over=0.06,
        ),
        Stroke(f=13, go=8, at=(0.90, -0.10, 0.42), el=(0.30, -0.50, -0.81), roll=-40, flex=-22, over=0, snap=0.2),
    )
    trunk(
        4,
        p((14, 0, 0), f=GO - 0.5, go=-25, side=0.0, fwd=-0.02, up=-0.050, hips=(6, 0, 0), torso=(12, 0, 0)),
        p((-16, -3, 0), f=5, go=-3.7, side=0.0, fwd=0.040, up=0.018, hips=(-4, 0, 0), torso=(-14, 0, 0), late=1.5),
        p(
            head=(-24, -7, -4),
            f=12,
            go=5.5,
            side=-0.014,
            fwd=0.050,
            up=0.022,
            hips=(-6, 2, -3),
            torso=(-19, -3, -5),
            late=1.0,
        ),
    )
    # 6  one arm comes across her waist, the other elbow settles on it, and the fingers open under her chin: she
    # weighs what she sees
    right(
        5,
        Stroke(f=GO, go=-24, at=(0.74, 0.36, -0.40), el=(0.40, -0.60, -0.69), roll=48, flex=-10, dev=-10),
        Stroke(
            f=3,
            go=GO,
            at=(-0.40, 0.52, -0.34),
            via=[(0.50, 0.70, -0.30)],
            el=(0.84, -0.20, -0.50),
            roll=36,
            flex=8,
            dev=-10,
            over=0.06,
            snap=1.0,
        ),
        Stroke(f=12, go=4, at=(-0.42, 0.50, -0.29), el=(0.84, -0.20, -0.50), roll=32, flex=10, dev=2, over=0, snap=0.2),
    )
    left(
        5,
        Stroke(f=GO, go=-24, at=(0.20, 0.42, -0.62), el=(0.60, -0.50, -0.60), roll=16, flex=4, hand="court"),
        Stroke(
            f=5.5,
            go=0.0,
            at=(-0.12, 0.54, -0.03),
            via=[(0.12, 0.66, -0.28)],
            el=(0.52, 0.20, -0.83),
            roll=10,
            flex=30,
            dev=4,
            hand="elegant",
            over=0.05,
            snap=0.8,
        ),
        Stroke(
            f=12,
            go=6.5,
            at=(-0.14, 0.53, 0.0),
            el=(0.52, 0.20, -0.83),
            roll=4,
            flex=40,
            dev=8,
            hand="elegant",
            over=0,
            snap=0.2,
        ),
    )
    trunk(
        5,
        p((-2, -3, -6), f=GO - 0.5, go=-25, side=-0.022, fwd=-0.020, up=0.0, hips=(0, 3, -12), torso=(-3, -2, -15)),
        p((5, 2, -4), f=3.5, go=-3.7, side=0.018, fwd=0.020, up=-0.014, hips=(2, -3, 8), torso=(4, 1, 14), late=-1.0),
        p((-6, 5, 2), f=9, go=3.5, side=0.030, fwd=0.030, up=-0.010, hips=(1, -5, 10), torso=(0, 3, 10), late=0.0),
    )
    # 号  all of it: from crossed arms everything bursts open; the baton draws a ring over her head, the other hand
    # throws it to the sky
    right(
        6,
        Stroke(f=GO, go=-24, at=(-0.30, 0.50, -0.20), el=(0.86, -0.20, -0.46), roll=30, flex=12, dev=0),
        Stroke(
            f=3.6,
            go=GO,
            at=(0.66, 0.10, 0.66),
            via=[(0.20, 0.74, 0.10), (0.70, 0.46, 0.40)],
            el=(0.72, -0.55, -0.42),
            roll=26,
            flex=-6,
            dev=-26,
            over=0.10,
        ),
        Stroke(
            f=8.4,
            go=4.6,
            at=(0.34, -0.06, 0.90),
            el=(0.84, -0.48, -0.24),
            roll=20,
            flex=-16,
            dev=-44,
            over=0.05,
            snap=0.7,
        ),
        Stroke(
            f=13, go=8.6, at=(0.44, 0.10, 0.84), el=(0.84, -0.48, -0.24), roll=26, flex=-4, dev=-20, over=0, snap=0.3
        ),
    )
    left(
        6,
        Stroke(f=GO, go=-24, at=(-0.28, 0.48, -0.14), el=(0.86, -0.10, -0.50), roll=20, flex=20, hand="fist"),
        Stroke(
            f=6.0,
            go=-0.8,
            at=(0.90, 0.20, 0.10),
            via=[(0.24, 0.70, -0.10), (0.78, 0.52, 0.02)],
            el=(0.40, -0.56, -0.73),
            roll=-50,
            flex=-20,
            hand="open",
            over=0.10,
            snap=0.9,
        ),
        Stroke(
            f=13,
            go=7.0,
            at=(0.88, 0.10, 0.26),
            el=(0.42, -0.56, -0.71),
            roll=-60,
            flex=-22,
            hand="elegant",
            over=0,
            snap=0.3,
        ),
    )
    trunk(
        6,
        p((16, 2, 26), f=GO - 0.5, go=-25, side=0.030, fwd=0.010, up=-0.080, hips=(6, -3, 18), torso=(13, 2, 22)),
        p(
            head=(-6, -2, 18),
            f=4.5,
            go=-3.7,
            side=-0.026,
            fwd=0.020,
            up=0.018,
            hips=(-3, 4, -10),
            torso=(-10, -4, -12),
            late=1.0,
        ),
        p(
            head=(-13, -5, 24),
            f=11,
            go=5.0,
            side=-0.040,
            fwd=0.020,
            up=0.026,
            hips=(-4, 6, -12),
            torso=(-13, -7, -10),
            late=0.0,
        ),
    )
    _ = actor.gesture("R", k_r, body=0.4)
    _ = actor.gesture("L", k_l, body=0.25, seed=9)
    _ = actor.sway(k_b)
    f = F[1]
    rod = act_kit.line(actor, "hand.R", butt, tip, f - 1.0, f + 12.0)
    act_kit.stroke(
        actor=actor,
        sd="L",
        where=rod,
        f0=f + 0.8,
        f1=f + 8.6,
        u=[(f - 1, 0.30), (f + 0.8, 0.32), (f + 3, 0.46), (f + 6, 0.78), (f + 8.6, 0.99)],
        el=(0.62, -0.40, -0.68),
        roll=34,
        flex=-4,
        dev=0,
        hand=act_kit.SWORD,
        lead=3.2,
        out=3.4,
        off=(0, -0.004, -0.006),
    )
    return F

def wind(k: float = 0.8) -> dyn.Air:
    """the side wind of the posters, and a gust in the direction of every stroke"""
    gs: list[tuple[int, Point]] = [
        (0, (2, 7, 2)),
        (1, (7, 2, 4)),
        (2, (-1, 8, 3)),
        (3, (5, 4, -2)),
        (4, (-3, -3, 1)),
        (5, (7, 2, 1)),
        (6, (4, 3, 3)),
    ]
    return act_kit.air(dyn.strong_side((1, 0.35, 0.05), k=k), [(F[i] + 3, v, 2.5, 5.0) for i, v in gs])

# neither the cravat nor the locks beside it fly up when she rises
GAIN: Final[Gains] = {
    **act_kit.CALM,
    "hair_s": Gain(wind=0.5, damp=1.3, grav=1.3),
    "cravat": Gain(wind=0.25, grav=2.6, damp=2.0),
}

def push(f: int) -> list[tuple[int, float]]:
    """the lens on its way towards her: (frame, share of the distance). Slow and even, and a short jolt forward on the
    frame the stroke lands"""
    return [
        (f + i, 1.0 - 0.0055 * i - (0.022 * math.exp(-(i - 4) / 2.2) if i >= 4 else 0.0) - (0.004 if i >= 4 else 0.0))
        for i in range(11)
    ]

ICE: Final[dict[str, float]] = {"neutral": 0.48, "faint": 0.52}
# shut and level; LOW: the same seen from a low lens, which pulls the corners down
LOW: Final[dict[str, float]] = {"neutral": 0.25, "faint": 0.75}

@final
@dataclass(slots=True, frozen=True)
class Look:
    """before: what she looks at, metres from her, before the cut; eyes: then (frame, point), None = the lens; face: the
    thought itself, keys from the cut."""

    before: Point
    eyes: Sequence[tuple[float, Point | None]]
    face: FaceTrack

FACES: Final[list[Look]] = [
    Look(
        before=(-0.6, -3.0, 3.2),
        eyes=[(0.0, (1.2, -3.0, 1.0)), (5.0, None)],
        face={
            "mouth": [(0, LOW)],
            "brow_angle": [(0, 0.09), (3, 0.09), (7, 0.09)],
            "brow_raise": [(3, 0.10), (8, 0.10)],
            "wide": [(0, 0.16), (3, 0.06), (6, 0.10)],
            "squint": [(0, 0.0), (3, 0.04), (8, 0.04)],
            "blink": [(0, 0.0), (3, 0.16), (6, 0.12), (10, 0.22)],
            "eye_glow": [(0, 0.12), (3, 0.18), (10, 0.18)],
        },
    ),
    Look(
        before=(0.1, -0.6, 1.30),
        eyes=[(1.0, (0.55, -0.75, 1.36)), (6.0, None)],
        face={
            "mouth": [(-1, ICE), (5, ICE), (8.5, {"faint": 0.75, "neutral": 0.25})],
            "mouth_skew": [(5, 0.0), (9, 0.42)],
            "blink": [(-1, 0.56), (4, 0.52), (6.6, 0.24), (10, 0.30)],
            "brow_angle": [(0, 0.09), (7, 0.09)],
            "brow_raise": [(0, 0.16), (6, 0.12)],
            "squint": [(5, 0.0), (8, 0.04)],
            "eye_glow": [(0, 0.08), (8, 0.20)],
        },
    ),
    Look(
        before=(-2.0, -3.0, 1.5),
        eyes=[(0.0, (0, -6.0, 1.45)), (5.0, None)],
        face={
            "mouth": [(0, ICE)],
            "brow_angle": [(0, 0.09), (5, 0.09)],
            "wide": [(0, 0.10), (5, 0.12)],
            "squint": [(0, 0.04), (3, 0.04), (8, 0.04)],
            "blink": [(0, 0.06), (3, 0.18), (6, 0.10), (10, 0.18)],
            "eye_glow": [(0, 0.14), (5, 0.22)],
        },
    ),
    Look(
        before=(-0.6, -1.2, 0.6),
        eyes=[(1.0, (-1.2, -1.0, 3.2)), (5.0, None)],
        face={
            "mouth": [(0, LOW)],
            "brow_angle": [(0, 0.09), (7, 0.09)],
            "brow_raise": [(0, 0.10), (6, 0.16)],
            "blink": [(0, 0.20), (3, 0.02), (6, 0.24), (10, 0.34)],
            "wide": [(1, 0.12), (5, 0.0)],
            "eye_glow": [(0, 0.12), (8, 0.20)],
        },
    ),
    Look(
        before=(0, -3.0, 2.0),
        eyes=[(1.0, (0, -3.0, 3.0))],
        face={
            "mouth": [(0, ICE)],
            "eye_glow": [(0, 0.2)],
        },
    ),
    Look(
        before=(-1.6, -1.6, 1.3),
        eyes=[(1.0, (-1.4, -1.6, 1.25)), (4.4, None)],
        face={
            "mouth": [(0, ICE)],
            "blink": [(-1, 0.10), (2, 0.60), (4.8, 0.34), (10, 0.28)],
            "brow_angle": [(0, 0.09), (7, 0.09)],
            "brow_raise_r": [(4, 0.0), (8, 0.08)],
            "squint": [(4, 0.0), (8, 0.04)],
            "eye_glow": [(0, 0.12), (8, 0.20)],
        },
    ),
    Look(
        before=(0.6, -1.0, 1.0),
        eyes=[(1.0, (1.4, -2.0, 2.4)), (5.0, None)],
        face={
            "mouth": [(0, LOW)],
            "brow_angle": [(0, 0.09), (5, 0.09)],
            "blink": [(-1, 1.0), (1.5, 0.96), (5, 0.10), (10, 0.26)],
            "wide": [(3, 0.0), (5.5, 0.18), (9, 0.0)],
            "eye_glow": [(0, 0.12), (6, 0.24)],
        },
    ),
]

def face(rig: bpy.types.Object, lens: Callable[[int], Point], k: int | None = None) -> str:
    """lens(f): where the camera stands; k: only this poster"""
    j = range(7) if k is None else [k]
    plan: list[act_kit.Glance] = []
    ts: dict[str, list[tuple[float, FaceValue]]] = {}
    for i in j:
        look = FACES[i]
        f = F[i]
        plan.append((f - 6, look.before, 1))
        plan.extend((f + t, lens if p is None else p) for t, p in look.eyes)
        d = dict(look.face)
        for name in (
            "open",
            "mouth_skew",
            "brow_raise",
            "brow_raise_l",
            "brow_raise_r",
            "brow_angle",
            "squint",
            "wide",
            "blink",
            "eye_glow",
        ):
            # brows at ease and a breath raised: drawn together she is angry, not cold
            _ = d.setdefault(name, [(0, 0.12 if name == "brow_raise" else 0.09 if name == "brow_angle" else 0.0)])
        for name, v in d.items():
            ks = ts.setdefault(name, [])
            ks.append((f - 4, v[0][1]))
            ks.extend((f + x, y) for x, y in v if x > -4)
            ks.append((f + 12, v[-1][1]))
    f0, f1 = F[j[0]] - 2, F[j[-1]] + 12
    track: FaceTrack = {**ts, **act_kit.eyes(rig, plan, f0, f1)}
    return act_kit.paint("poster" if k is None else f"poster{k}", track, f0, f1)
