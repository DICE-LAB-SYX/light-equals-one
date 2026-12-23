from __future__ import annotations

import math
from typing import NamedTuple

from blender.lib.shot import ease
from common.kinds import Point


class View(NamedTuple):
    """Where a camera stands, what it looks at, its lens and its roll in degrees."""

    loc: Point
    look: Point
    lens: float
    roll: float

def orbit(phi: float, r: float, z: float) -> Point:
    a = math.radians(phi)
    return math.sin(a) * r, -math.cos(a) * r, z  # 0 = in front of her, + = towards her left (+x)

def arc_phi(f: float) -> float:
    p = (f - 2307) / (2364 - 2307)
    return -43 + 82 * (p + 0.045 * math.sin(2 * math.pi * p))

def arc(f: float) -> View:
    """the camera of the last beat of S25 and of the whole of S26, from the middle of her terrace: 78 degrees round her
    at an even, slow speed; the stroke of light passes behind her when the caption changes"""
    p = (f - 2307) / (2364 - 2307)
    z = 0.80 + 0.55 * ease(p)
    r = 5.45 - 0.55 * ease(p)
    return View(orbit(arc_phi(f), r, z), (0, 0, 1.02 + 0.10 * p), 30, 0.0)
