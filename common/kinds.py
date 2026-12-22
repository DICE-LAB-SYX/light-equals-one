from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mathutils import Vector

type F64 = NDArray[np.float64]
type F32 = NDArray[np.float32]
type Floats = NDArray[np.floating]
type Ints = NDArray[np.integer]
type U8 = NDArray[np.uint8]
type Bools = NDArray[np.bool]
type Complexes = NDArray[np.complexfloating]
type Texts = NDArray[np.str_]
type Records = NDArray[np.void]
# a point or a direction, as Blender and numpy both take it
type Row = Sequence[float] | Floats
type Vec = Sequence[float] | Floats | Vector
type Point = tuple[float, float, float]
# how far the three joints of a finger bend and how far it spreads, in degrees; {finger: ...} makes a hand
type Bend = tuple[float, float, float, float]
type Fingers = Mapping[str, Bend]

def xyz(v: Vec) -> Point:
    """The three numbers of a point, however it is kept."""
    return v[0], v[1], v[2]
