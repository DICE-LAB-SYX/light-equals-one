from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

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

def f32(a: ArrayLike) -> F32:
    """What a library hands back without saying its kind, e.g. a picture of cv2; not copied if it is float32 already."""
    return np.asarray(a, np.float32)

def like[K: np.generic](made: ArrayLike, a: NDArray[K]) -> NDArray[K]:
    """A picture made out of `a`: cv2 keeps the kind of the numbers, but does not say so."""
    return np.asarray(made, a.dtype)

def xyz(v: Vec) -> Point:
    """The three numbers of a point, however it is kept."""
    return v[0], v[1], v[2]
