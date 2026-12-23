from __future__ import annotations

from dataclasses import dataclass
from typing import final

from common.kinds import Point

# how many cells a field, or how many bricks a sky has along x, y and z
type Cells = tuple[int, int, int]
type Four = tuple[float, float, float, float]

@final
@dataclass(slots=True, frozen=True)
class Heads:
    """One generation of a growing cloud. dx: size of a cell (km), seconds: how long it boils, warm: how hot its bubbles
    are (K), knob: size (km) and height of the heads it is seeded with, headroom: air above the box (km), lee: warmth
    left on the side away from the wind (only when it grows out of an older cloud)"""

    dx: float
    seconds: float
    warm: float
    knob: tuple[float, float]
    headroom: float = 0.0
    lee: float = 0.2

@final
@dataclass(slots=True, frozen=True)
class Detail:
    """How a cloud is refined: amp (km) height of the added heads, len (km) size of the largest, wisp 0..1 threads in
    the thin parts, base (km) where the flat bottom fades, thin: density of its soft parts, rain, torn: density of the
    showers under it and of the threads at its outline, sun: direction of the light"""

    amp: float = 0.10
    len: float = 0.30
    wisp: float = 1.0
    base: float = 0.9
    thin: float = 0.55
    rain: float = 0.0
    torn: float = 0.0
    seed: float = 0.0
    sun: Point = (-0.79, -0.42, 0.44)

@final
@dataclass(slots=True, frozen=True)
class Veil:
    """A thin sheet that the high wind draws out of a cloud: az, dist (km) and height of the root; size = length, half
    width, half thickness (km); peak = density at the root (1 = cloud); lift: how much it climbs on its way"""

    az: float
    dist: float
    z: float
    size: Point
    peak: float
    lift: float
    seed: float
