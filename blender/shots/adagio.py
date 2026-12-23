from __future__ import annotations

from collections.abc import Callable
import functools
import math
from typing import TYPE_CHECKING, Final

from blender.shots.window import SEAT, seated
from char.lib import anim

from mathutils import Vector
from scipy.interpolate import PchipInterpolator

if TYPE_CHECKING:
    from char.lib.anim import Actor

type Line = tuple[tuple[float, float], ...]

# her head is down | she looks at the dead pane again (note of bar 28) | she leans forward to get up
SINK: Final[int] = 1226
SEE: Final[int] = 1257
GO: Final[int] = 1262

@functools.cache
def _smooth(ks: Line) -> PchipInterpolator:
    return PchipInterpolator([k[0] for k in ks], [k[1] for k in ks])

def along(k: Line, t: float) -> float:
    """smooth curve through keys (frame, number), without overshoot, still outside"""
    return float(_smooth(k)(max(k[0][0], min(k[-1][0], t))))

# height of the pelvis: not a spring, a decision: never faster than 22 mm a frame
UP: Final[Line] = (
    (1240, -0.768),
    (1249, -0.765),
    (1256, -0.750),
    (1262, -0.704),
    (1268, -0.644),
    (1274, -0.574),
    (1279, -0.503),
    (1284, -0.420),
    (1290, -0.292),
    (1296, -0.172),
    (1302, -0.076),
    (1308, -0.020),
    (1315, 0.0),
)
# and before that forward, over the foot that will carry her
FWD: Final[Line] = (
    (1254, 0.0),
    (1266, 0.07),
    (1276, 0.135),
    (1286, 0.125),
    (1300, 0.03),
    (1310, 0.0),
)

def tuck(actor: Actor, sd: str, t0: float, t1: float, clear: float = 0.012) -> None:
    """A foot goes from its last place to the next while she is low: the ankle takes the straight way and the foot
    turns over under it, toes on the floor. (An ordinary step lets the heel down in between; with the hips this low
    that throws the knee over.)"""
    f0 = actor.foot
    es = anim.ease

    def foot(q: str, t: float) -> anim.Footing:
        if q != sd or not t0 < t < t1:
            return f0(q, t)
        a, ya, qa, _ = f0(sd, t0)
        b, yb, qb, _ = f0(sd, t1)
        u = (t - t0) / (t1 - t0)
        e = es(u, "sine")
        w = es(u, "soft")
        k = actor.held[sd] = max(1 - es((t - t0) / 3.0, "soft"), es((t - t1 + 3.0) / 3.0, "soft"))
        y = ya + (yb - ya) * e
        p = qa + (qb - qa) * w
        m = actor.ankle(a, ya, qa, 1.0).lerp(actor.ankle(b, yb, qb, 1.0), e)
        o = actor.ankle(Vector(), y, p, k)
        return Vector((m.x - o.x, m.y - o.y, a.z + (b.z - a.z) * e + clear * math.sin(math.pi * u))), y, p, True

    actor.foot = foot

def up(t: float) -> float:
    return along(UP, t)

def alone(actor: Actor) -> Actor:
    """from the first frame of S15 to the moment she stands (1315); arms and gaze of S16 are laid over it there"""
    g = Vector((SEAT[0], SEAT[1], 0))

    def st(sd: str, w: float, f: float) -> tuple[Vector, float]:
        return actor.stand(sd, g, 180.0, w, f)

    _ = seated(actor, xy=(SEAT[0], SEAT[1]))
    actor.life = 0.8
    actor.breath = (1.7, 84.0)
    _ = actor.ly("hips.up", lambda t: up(t) - 0.010 * math.exp(-(((t - SINK - 4) / 16.0) ** 2)), 1180, 1181)
    _ = actor.ly("hips.fwd", lambda t: along(FWD, t), 1180, 1181)
    _ = actor.pose(1201, SINK, torso=(19, 1, 4), face=(17, 3, -5), e="sine")
    # the head goes down with a breath let out, comes up with one taken in
    _ = actor.pose(SEE - 17, SEE, torso=(4, 0, 1), face=(-19, 2, -3), e="sine")
    _ = actor.pose(GO - 2, 1279, hips=(17, 2, 4), torso=(21, -2, -3), face=(-8, 0, 1), e="sine")  # forward
    actor.step("L", 1255, 1265, *st("L", 0.02, -0.12), h=0.0, pitch=60)
    actor.step("R", 1263, 1277, *st("R", 0.015, 0.20), h=0.0, touch=0)
    tuck(actor, "L", 1255, 1265)
    # the way they rise at court: up on the toes first, then one foot slides forward beside the other knee, and she
    # goes straight up
    tuck(actor, "R", 1263, 1277)
    _ = actor.pose(1280, 1301, hips=(0, 0, 0), e="sine")
    _ = actor.pose(1286, 1314, torso=(-4, 0, -3), e="land")
    _ = actor.pose(1292, 1320, face=(-4, 0, 0), e="land")  # the legs push, the back unrolls, the head comes up last
    actor.step("L", 1290, 1303, *st("L", 0.0, -0.02), h=0.045)
    actor.step("R", 1300, 1311, *st("R", 0.012, 0.06), h=0.018)
    # the hands: they lie in her lap, on the skirt and not in it, one in the other; then they go onto the knee that
    # comes up under them and stay there while the legs push
    for sd, x, y, z in (("R", 0.035, 0.215, 0.350), ("L", -0.035, 0.250, 0.372)):
        m = 1 if sd == "R" else -1
        _ = actor.arm(
            sd=sd,
            fn=actor.target(
                at=Vector((SEAT[0] + x, SEAT[1] + y, SEAT[2] + z)),
                elbow=(0.80, -0.45, -0.40),
                fingers=(-0.78 * m, 0.60, -0.14),
                palm=(-0.05 * m, -0.12, -0.99),
                space="world",
            ),
            start=1180,
            end=1181,
        )

    def knee(dx: float, dz: float) -> Callable[[float], Vector]:
        return lambda t: Vector(
            (SEAT[0] - 0.075 + dx, SEAT[1] + 0.30, SEAT[2] + 0.560 + dz + 0.45 * max(0.0, up(t) + 0.42))
        )

    actor.flow = 0.45
    _ = actor.arm(
        sd="L",
        fn=actor.target(
            at=knee(0.055, 0.02),
            elbow=(0.85, -0.45, -0.25),
            fingers=(0.10, 0.80, -0.55),
            palm=(0.05, -0.45, -0.88),
            space="world",
        ),
        start=1258,
        end=1272,
        e="sine",
    )
    _ = actor.hand("L", "court", 1256, 1270)
    _ = actor.arm(
        sd="R",
        fn=actor.target(
            at=knee(-0.015, 0.035),
            elbow=(0.85, -0.45, -0.25),
            fingers=(-0.10, 0.80, -0.55),
            palm=(-0.05, -0.45, -0.88),
            space="world",
        ),
        start=1259,
        end=1274,
        e="sine",
    )
    return actor
