from os import PathLike
from typing import IO, Literal, overload

import numpy as np
from numpy.typing import NDArray

type _Target = str | bytes | int | PathLike[str] | IO[bytes]

# (samples,) for one channel, (samples, channels) for several; and the sampling rate
@overload
def read(
    file: _Target,
    frames: int = -1,
    start: int = 0,
    stop: int | None = None,
    dtype: Literal["float64"] = "float64",
    always_2d: bool = False,
    fill_value: float | None = None,
) -> tuple[NDArray[np.float64], int]: ...
@overload
def read(
    file: _Target,
    frames: int = -1,
    start: int = 0,
    stop: int | None = None,
    *,
    dtype: Literal["float32"],
    always_2d: bool = False,
    fill_value: float | None = None,
) -> tuple[NDArray[np.float32], int]: ...
@overload
def read(
    file: _Target,
    frames: int = -1,
    start: int = 0,
    stop: int | None = None,
    *,
    dtype: Literal["int32"],
    always_2d: bool = False,
    fill_value: float | None = None,
) -> tuple[NDArray[np.int32], int]: ...
@overload
def read(
    file: _Target,
    frames: int = -1,
    start: int = 0,
    stop: int | None = None,
    *,
    dtype: Literal["int16"],
    always_2d: bool = False,
    fill_value: float | None = None,
) -> tuple[NDArray[np.int16], int]: ...
def write(
    file: _Target,
    data: NDArray[np.float64] | NDArray[np.float32] | NDArray[np.int32] | NDArray[np.int16],
    samplerate: int,
    subtype: str | None = None,
    endian: str | None = None,
    format: str | None = None,
    closefd: bool = True,
) -> None: ...
