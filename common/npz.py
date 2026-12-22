from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, cast

import numpy as np
from numpy.typing import ArrayLike


class _Savez(Protocol):
    def __call__(self, file: str, **arrays: ArrayLike) -> None: ...

def save(path: str, arrays: Mapping[str, ArrayLike]) -> None:
    """np.savez for names that are only known at run time: its own signature takes each of them for `allow_pickle`."""
    cast(_Savez, np.savez)(path, **arrays)
