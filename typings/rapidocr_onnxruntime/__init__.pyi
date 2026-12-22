from pathlib import Path
from typing import Literal, overload

import numpy as np
from numpy.typing import NDArray

type Box = list[list[float]]

# a piece of text with its place in the picture: list of three
class Found(list[Box | str | float]):
    @overload
    def __getitem__(self, i: Literal[0], /) -> Box: ...
    @overload
    def __getitem__(self, i: Literal[1], /) -> str: ...
    @overload
    def __getitem__(self, i: Literal[2], /) -> float: ...

# a piece of text alone: list of two
class Word(list[str | float]):
    @overload
    def __getitem__(self, i: Literal[0], /) -> str: ...
    @overload
    def __getitem__(self, i: Literal[1], /) -> float: ...

type _Picture = str | bytes | Path | NDArray[np.uint8]

class RapidOCR:
    # settings: those of its config.yaml
    def __init__(self, config_path: str | None = None, **settings: str | int | float | bool | None) -> None: ...

    # what was read, None if nothing, and the seconds each step took
    @overload
    def __call__(
        self, img_content: _Picture, use_det: Literal[False], use_cls: bool | None = None, use_rec: bool | None = None
    ) -> tuple[list[Word] | None, list[float] | None]: ...
    @overload
    def __call__(
        self,
        img_content: _Picture,
        use_det: Literal[True] | None = None,
        use_cls: bool | None = None,
        use_rec: Literal[True] | None = None,
    ) -> tuple[list[Found] | None, list[float] | None]: ...
