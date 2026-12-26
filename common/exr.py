from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

# what one channel can hold: HALF, FLOAT, UINT
type Pixels = NDArray[np.float16 | np.float32 | np.uint32]
type Packing = Literal["ZIP", "ZIPS", "PIZ", "DWAA"]

class _Channel(Protocol):
    pixels: Pixels

class _Part(Protocol):
    channels: dict[str, _Channel]

class _File(Protocol):
    parts: list[_Part]

    def channels(self) -> dict[str, _Channel]: ...
    def write(self, filename: str) -> None: ...

class _Open(Protocol):
    def __call__(self, filename: str, separate_channels: bool = False) -> _File: ...

class _Make(Protocol):
    def __call__(self, header: Mapping[str, object], channels: Mapping[str, Pixels]) -> _File: ...

def separate(path: str) -> dict[str, Pixels]:
    """Every channel by itself, of all parts: Blender 5.3 writes one part per pass."""
    return {n: c.pixels for part in opened(path).parts for n, c in part.channels.items()}

def joined(path: str) -> dict[str, Pixels]:
    """The channels of the first part, with "RGB" and "RGBA" in one array."""
    import OpenEXR

    return {n: c.pixels for n, c in cast(_Open, getattr(OpenEXR, "File"))(path).channels().items()}

def opened(path: str) -> _File:
    """A file to change and to write again, with every channel by itself."""
    import OpenEXR

    return cast(_Open, getattr(OpenEXR, "File"))(path, separate_channels=True)

def write(path: str, channels: Mapping[str, Pixels], packing: Packing = "ZIP") -> None:
    import OpenEXR

    header: dict[str, object] = {
        "compression": getattr(OpenEXR, f"{packing}_COMPRESSION"),
        "type": getattr(OpenEXR, "scanlineimage"),
    }
    cast(_Make, getattr(OpenEXR, "File"))(header, channels).write(path)
