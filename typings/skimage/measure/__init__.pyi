from typing import Literal

import numpy as np
from numpy.typing import NDArray

# corners (V, 3), triangles (F, 3), normals (V, 3), values (V,)
def marching_cubes(
    volume: NDArray[np.number],
    level: float | None = None,
    *,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    gradient_direction: Literal["descent", "ascent"] = "descent",
    step_size: int = 1,
    allow_degenerate: bool = True,
    method: Literal["lewiner", "lorensen"] = "lewiner",
    mask: NDArray[np.bool] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.int32], NDArray[np.float32], NDArray[np.float32]]: ...
