from os import PathLike
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

# the samples, one channel or (channels, samples), and the sampling rate: that of the file with sr=None
def load(
    path: str | int | PathLike[str] | BinaryIO,
    *,
    sr: float | None = 22050,
    mono: bool = True,
    offset: float = 0.0,
    duration: float | None = None,
    dtype: type[np.float32] = ...,
    res_type: str = "soxr_hq",
) -> tuple[NDArray[np.float32], int | float]: ...

# (1 + n_fft / 2, frames)
def stft(
    y: NDArray[np.float32],
    *,
    n_fft: int = 2048,
    hop_length: int | None = None,
    win_length: int | None = None,
    window: str = "hann",
    center: bool = True,
    pad_mode: str = "constant",
) -> NDArray[np.complex64]: ...
def fft_frequencies(*, sr: float = 22050, n_fft: int = 2048) -> NDArray[np.float64]: ...
