from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Final, final

from char.lib.gain import Gain, Gains
from common.kinds import F64

import numpy as np

type Wave = tuple[float, Sequence[tuple[int, float, float]]]  # mean, [(harmonic, amplitude, phase of the maximum)]
type Curve = Callable[[float], float]
type Points = Sequence[tuple[float, float]]

TAU: Final[float] = 2 * math.pi

def wave(spec: Wave, ph: float, scale: float = 1.0, base: float = 1.0) -> float:
    m, h = spec
    return m * base + scale * sum(a * math.cos(TAU * k * (ph - p)) for k, a, p in h)

def _curve(pts: Points) -> Curve:
    from scipy.interpolate import PchipInterpolator

    x, y = zip(*pts, strict=True)
    g: F64 = np.linspace(pts[0][0], pts[-1][0], 401)
    v = np.asarray(PchipInterpolator(x, y)(g), float)
    return lambda u: float(np.interp(u, g, v))

@final
@dataclass(slots=True, frozen=True)
class Unlike:
    """how much one stride may differ from the next (strides of the same person, one after the other): amp = share of
    the
    swing, phase = share of a stride, mean = metres or degrees by which the middle of a channel wanders"""

    amp: float
    phase: float
    mean: dict[str, float]

@final
class Tempo:
    """step: step length for which the amplitudes are written; stance: share of the stride a foot stays down; lead: a
    foot comes down this share of a step ahead of the body (heels: short in front, long behind)
    body, arm, up: channel -> (mean, [(harmonic, amplitude, phase of the maximum)]), metres and degrees, body
    conventions of anim.py; capital letters: orientation in the world, the joints are solved from it (waist: the lower
    spine, which carries the corset; a tempo without it bends evenly between pelvis and chest). arm: the left one, the
    right one runs half a stride later: upper arm from the shoulder, elbow, away from the body, turn, wrist inwards,
    sag = the fingers hang, drop of the shoulder
    roll: the foot on the floor, share of the stride since the heel touched -> pitch in degrees (+ heel up, - toe up).
    It lands on the back edge of the heel, lies flat after two frames; then the heel comes up while the front of the
    sole stays on the floor (Actor._bend), and she leaves over the tip of the toe
    push, off (roll0, tilt0): the same end of the roll and the beginning of the flight for a boot that cannot bend
    (models before the toe bones): with the same length of leg in every phase the heel then needs only half the angle,
    but the whole sole turns with it
    the foot in the air, share of the flight -> way covered, lift: clearance (m), tilt: pitch, bow: to the outside
    (m)"""

    def __init__(
        self,
        name: str,
        step: float,
        stance: float,
        lead: float,
        body: dict[str, Wave],
        arm: dict[str, Wave],
        up: Wave,
        roll: Points,
        way: Points,
        lift: Points,
        tilt: Points,
        bow: Points,
        push: Points,
        off: Points,
    ) -> None:
        self.vary: Unlike = VARY
        self.name: str = name
        self.step: float = step
        self.stance: float = stance
        self.lead: float = lead
        self.body: dict[str, Wave] = body
        self.arm: dict[str, Wave] = arm
        self.up: Wave = up
        self.roll: Curve = _curve(roll)
        self.way: Curve = _curve(way)
        self.lift: Curve = _curve(lift)
        self.tilt: Curve = _curve(tilt)
        self.bow: Curve = _curve(bow)
        self.roll0: Curve = _curve(push)
        self.tilt0: Curve = _curve(off)

VARY: Final[Unlike] = Unlike(
    amp=0.17,
    phase=0.018,
    mean={
        "hips.yaw": 1.6,
        "hips.roll": 0.5,
        "hips.pitch": 0.7,
        "hips.side": 0.0026,
        "hips.fwd": 0.0015,
        "chest.YAW": 2.1,
        "chest.ROLL": 0.9,
        "chest.PITCH": 1.1,
        "head.YAW": 2.6,
        "head.ROLL": 1.4,
        "head.PITCH": 1.5,
        **{
            a + s: v
            for a, v in (
                ("swing", 2.4),
                ("bend", 2.6),
                ("out", 0.9),
                ("twist", 1.5),
                ("wrist", 2.0),
                ("girdle", 0.9),
                ("drop", 0.4),
            )
            for s in "LR"
        },
    },
)
TOP: Final[list[str]] = [k for k in VARY.mean if "." in k]
MARCH: Final[Tempo] = Tempo(
    name="march",
    step=0.66,
    stance=0.59,
    lead=0.445,
    # a step climbs up through her, link by link: the pelvis goes first, the waist after it, the chest answers the
    # other way round and later still, and the head rides on top of it all: it rises and falls 4 cm, sways 4 and nods
    # against it, as heads of people do who hold them high (Proud, Strutting, CrossOver of 100STYLE: 3-5 cm, 6-8 cm,
    # 4-6 degrees). A head that hardly leaves the middle (2.3 and 1.5 cm, 1.7 degrees) is a bust on a trolley
    body={
        "hips.side": (0.0, [(1, 0.0190, 0.335), (3, 0.0014, 0.19)]),
        "hips.fwd": (0.0, [(2, 0.0150, 0.205)]),
        "hips.yaw": (0.0, [(1, 9.0, 0.555), (3, 0.6, 0.08)]),  # the hip comes forward with the leg, not after it
        # the side of the standing leg is high, the free side drops
        "hips.roll": (0.0, [(1, 4.5, 0.658), (3, 0.95, 0.297)]),
        "hips.pitch": (0.6, [(2, 1.9, 0.465), (1, 0.6, 0.20)]),
        "waist.YAW": (0.0, [(1, 3.1, 0.62)]),
        "waist.ROLL": (
            0.0,
            [(1, 4.4, 0.858)],
            # the corset leans away from the standing leg when the belt is level again: so the pelvis can go out while
            # the chest stays over the feet
        ),
        # the shoulders answer the other way round, a frame and a half after the hips
        "chest.YAW": (0.0, [(1, 6.4, 0.125), (3, 0.3, 0.18)]),
        # the line of the shoulders against the line of the hips, a frame later
        "chest.ROLL": (0.0, [(1, 2.7, 0.215), (3, 0.35, 0.13)]),
        "chest.PITCH": (-2.8, [(2, 1.8, 0.485), (1, 0.7, 0.20)]),
        "head.YAW": (0.0, [(1, 1.9, 0.58)]),
        "head.ROLL": (0.0, [(1, 1.5, 0.22)]),
        "head.PITCH": (-4.0, [(2, 1.4, 0.02), (1, 0.7, 0.16)]),
    },  # nods down while she rises: the eyes stay on what they look at
    arm={
        "swing": (-6.0, [(1, 15.5, 0.490), (2, 2.2, 0.46)]),
        "bend": (17.0, [(1, 8.5, 0.535), (2, 2.6, 0.47)]),
        "out": (3.2, [(1, 2.0, 0.30), (2, 0.7, 0.40)]),
        "twist": (6.0, [(1, 4.5, 0.52)]),
        "wrist": (4.0, [(1, 8.0, 0.625), (2, 1.6, 0.55)]),
        "sag": (7.0, [(1, 7.0, 0.52)]),
        "drop": (2.4, [(1, 1.1, 0.45), (2, 0.9, 0.35)]),
        "girdle": (0.0, [(1, 2.2, 0.47), (2, 0.6, 0.30)]),
    },
    up=(
        0.0,
        [(2, 0.0172, 0.327), (4, 0.0027, 0.202)],
        # rise of the pelvis: floats at the top (a third of a stride after the heel), falls, and is caught just after
        # the next heel: the trough is twice as sharp as the crest
    ),
    roll=[
        (0, -16.5),
        (0.018, -14.0),
        (0.040, -8.6),
        (0.064, -3.2),
        (0.086, -0.7),
        (0.108, 0),
        (0.255, 0),
        (0.29, 2.9),
        (0.33, 8.4),
        (0.37, 15.2),
        (0.41, 23.4),
        (0.45, 32.0),
        (0.49, 41.0),
        (0.53, 51.0),
        (0.56, 60.0),
        (0.59, 69.5),
    ],
    push=[
        (0, -16.5),
        (0.018, -14.0),
        (0.040, -8.6),
        (0.064, -3.2),
        (0.086, -0.7),
        (0.108, 0),
        (0.255, 0),
        (0.29, 1.6),
        (0.33, 4.6),
        (0.37, 8.2),
        (0.41, 12.4),
        (0.45, 17.2),
        (0.49, 23.6),
        (0.53, 32.0),
        (0.56, 40.0),
        (0.59, 48.5),
    ],
    way=[
        (0, 0),
        (0.06, 0.014),
        (0.12, 0.041),
        (0.2, 0.101),
        (0.3, 0.205),
        (0.4, 0.334),
        (0.5, 0.482),
        (0.6, 0.637),
        (0.7, 0.780),
        (0.78, 0.875),
        (0.86, 0.947),
        (0.93, 0.986),
        (1, 1),
    ],
    lift=[
        (0, 0),
        (0.06, 0.0074),
        (0.12, 0.0194),
        (0.2, 0.0326),
        (0.3, 0.0400),
        (0.4, 0.0378),
        (0.5, 0.0338),
        (0.6, 0.0383),
        (0.7, 0.0351),
        (0.78, 0.0282),
        (0.86, 0.0188),
        (0.93, 0.0091),
        (1, 0),
    ],
    tilt=[
        (0, 69.5),
        (0.08, 70.0),
        (0.187, 63.0),
        (0.295, 52.0),
        (0.404, 40.2),
        (0.512, 28.2),
        (0.621, 16.0),
        (0.729, 3.6),
        (0.837, -8.2),
        (0.946, -15.4),
        (1, -16.5),
    ],
    off=[
        (0, 48.5),
        (0.06, 52.0),
        (0.13, 53.5),
        (0.22, 51.5),
        (0.32, 45.5),
        (0.42, 36.5),
        (0.52, 25.5),
        (0.62, 13.6),
        (0.72, 2.0),
        (0.81, -7.6),
        (0.90, -14.6),
        (1, -16.5),
    ],
    bow=[
        (0, 0),
        (0.15, 0.006),
        (0.30, 0.022),
        (0.45, 0.040),
        (0.57, 0.044),
        (0.70, 0.034),
        (0.82, 0.016),
        (0.92, 0.004),
        (1, 0),
    ],
)
SLOW: Final[Tempo] = Tempo(
    name="slow",
    step=0.55,
    stance=0.62,
    lead=0.465,
    body={
        "hips.side": (0.0, [(1, 0.0145, 0.365), (3, 0.0015, 0.19)]),
        "hips.fwd": (0.0, [(2, 0.0125, 0.205)]),
        "hips.yaw": (0.0, [(1, 6.8, 0.640)]),
        "hips.roll": (0.0, [(1, 3.4, 0.632), (3, 0.50, 0.02)]),
        "hips.pitch": (0.2, [(2, 1.0, 0.47)]),
        "chest.YAW": (0.0, [(1, 2.3, 0.045)]),
        "chest.ROLL": (0.0, [(1, 1.1, 0.86)]),
        "chest.PITCH": (-3.0, [(2, 0.70, 0.465)]),
        "head.YAW": (0.0, [(1, 0.5, 0.72)]),
        "head.ROLL": (0.0, [(1, 0.45, 0.25)]),
        "head.PITCH": (-4.6, [(2, 0.30, 0.02)]),
    },
    arm={
        "swing": (-6.0, [(1, 8.6, 0.480), (2, 1.0, 0.455)]),
        "bend": (17.0, [(1, 6.0, 0.530), (2, 1.4, 0.47)]),
        "out": (1.6, [(1, 1.2, 0.445)]),
        "twist": (6.0, [(1, 3.0, 0.52)]),
        "wrist": (4.0, [(1, 7.5, 0.625), (2, 1.2, 0.55)]),
        "drop": (2.6, [(1, 0.8, 0.45)]),
    },
    up=(0.0, [(2, 0.0062, 0.335), (4, 0.0010, 0.21)]),
    roll=[
        (0, -8.0),
        (0.018, -6.2),
        (0.040, -2.0),
        (0.062, 0),
        (0.27, 0),
        (0.34, 1.8),
        (0.39, 5.6),
        (0.44, 12.6),
        (0.48, 21.0),
        (0.52, 31.4),
        (0.56, 41.2),
        (0.59, 50.0),
        (0.62, 60.5),
    ],
    push=[
        (0, -8.0),
        (0.018, -6.2),
        (0.040, -2.0),
        (0.062, 0),
        (0.27, 0),
        (0.34, 1.0),
        (0.39, 3.2),
        (0.44, 7.0),
        (0.48, 11.2),
        (0.52, 16.8),
        (0.56, 23.8),
        (0.59, 30.4),
        (0.62, 38.5),
    ],
    way=[
        (0, 0),
        (0.1, 0.010),
        (0.2, 0.052),
        (0.3, 0.142),
        (0.4, 0.272),
        (0.5, 0.424),
        (0.6, 0.584),
        (0.7, 0.738),
        (0.8, 0.872),
        (0.88, 0.952),
        (0.95, 0.992),
        (1, 1),
    ],
    lift=[
        (0, 0),
        (0.1, 0.006),
        (0.2, 0.014),
        (0.3, 0.0220),
        (0.4, 0.0250),
        (0.5, 0.0240),
        (0.6, 0.0215),
        (0.7, 0.0200),
        (0.8, 0.0165),
        (0.88, 0.0110),
        (0.95, 0.0045),
        (1, 0),
    ],
    tilt=[
        (0, 60.5),
        (0.05, 61.0),
        (0.12, 56.0),
        (0.22, 45.0),
        (0.33, 33.0),
        (0.45, 21.5),
        (0.55, 13.0),
        (0.65, 5.8),
        (0.74, -1.2),
        (0.84, -6.4),
        (0.92, -8.0),
        (1, -8.0),
    ],
    off=[
        (0, 38.5),
        (0.07, 43.5),
        (0.15, 44.5),
        (0.25, 40.5),
        (0.35, 33.0),
        (0.45, 24.0),
        (0.55, 14.5),
        (0.65, 5.8),
        (0.74, -1.2),
        (0.84, -6.4),
        (0.92, -8.0),
        (1, -8.0),
    ],
    bow=[
        (0, 0),
        (0.15, 0.006),
        (0.30, 0.022),
        (0.45, 0.040),
        (0.57, 0.044),
        (0.70, 0.034),
        (0.82, 0.016),
        (0.92, 0.004),
        (1, 0),
    ],
)
# gain for dyn.bake: at this pace the skirt may run on when she lands and trail when she strides
CLOTH: Final[Gains] = {"skirt": Gain(damp=0.5, stiff=0.75, visc=0.8)}

def tempo(t: float) -> Tempo:
    """the way of walking that belongs to a step of t frames"""
    return MARCH if t < 16 else SLOW
