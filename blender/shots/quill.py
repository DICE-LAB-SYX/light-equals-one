from __future__ import annotations

from collections.abc import Callable
from typing import Final

from char.lib import anim
from common.kinds import Fingers, Point

import bpy
from mathutils import Vector

type Grip = tuple[Point, Point, Point]  # point, direction, top in hand space

# hand space: x to the finger tips, y to the thumb, z out of the back of the hand
TIP: Final[Point] = (0.0898, 0.0111, -0.0913)
DIR: Final[Point] = (-0.165, 0.223, 0.961)
HAND: Final[Fingers] = {
    "thumb": (6, 8, 15, 7),
    "index": (45, 48, 14, -4),
    "middle": (53, 59, 24, -5),
    "ring": (63, 76, 40, -1),
    "pinky": (66, 72, 38, 0),
}
GRIP: Final[Grip] = (
    (TIP[0] + 0.048 * DIR[0], TIP[1] + 0.048 * DIR[1], TIP[2] + 0.048 * DIR[2]),
    DIR,
    (0, 1, 0),
)

def hold(rig: bpy.types.Object, obj: bpy.types.Object, bone: str = "hand.R") -> Callable[[float], Vector]:
    """the pen's own origin lies 48 mm above its point, z runs to its long end -> function(z): offset from the wrist,
    for write_line"""
    return anim.hold_prop(rig, obj, bone, GRIP)

# the light on the floor, taken between the finger tips (S17): first and middle finger on the outer side, the thumb on
# the side of her body, nothing goes into the floor. PICKED: point, direction of the far end, top
PICK: Final[Fingers] = {
    "thumb": (2, 5, 4, 0),
    "index": (50, 36, 21, -11),
    "middle": (50, 47, 22, -3),
    "ring": (56, 53, 24, 1),
    "pinky": (54, 55, 26, 4),
}
PICKED: Final[Grip] = (
    (0.0911, 0.0344, -0.0474),
    (0.500, -0.563, 0.661),
    (0, 1, 0),
)
