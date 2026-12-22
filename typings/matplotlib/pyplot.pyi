from os import PathLike
from typing import IO, Literal, TypedDict, Unpack, overload

import numpy as np
from matplotlib.colors import Colormap
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from numpy.typing import NDArray

# matplotlib is typed, but its **kwargs are open. This is the part that is used to look at a curve.

type _Numbers = NDArray[np.floating] | NDArray[np.integer] | list[float] | list[int]
type _Colour = str | tuple[float, float, float] | tuple[float, float, float, float]

class _Line(TypedDict, total=False):
    color: _Colour
    c: _Colour
    lw: float
    linewidth: float
    ls: str
    linestyle: str
    ms: float
    markersize: float
    marker: str
    label: str
    alpha: float
    zorder: float

class _Saving(TypedDict, total=False):
    dpi: float | Literal["figure"]
    format: str
    bbox_inches: Literal["tight"]
    pad_inches: float
    facecolor: _Colour
    transparent: bool

class Axes:
    @overload
    def plot(self, x: _Numbers, y: _Numbers, fmt: str = ..., /, **line: Unpack[_Line]) -> list[Line2D]: ...
    @overload
    def plot(self, y: _Numbers, fmt: str = ..., /, **line: Unpack[_Line]) -> list[Line2D]: ...
    def set_xlim(self, left: float | None = None, right: float | None = None) -> tuple[float, float]: ...
    def set_ylim(self, bottom: float | None = None, top: float | None = None) -> tuple[float, float]: ...
    def set_aspect(self, aspect: Literal["auto", "equal"] | float) -> None: ...
    def grid(
        self,
        visible: bool | None = None,
        which: Literal["major", "minor", "both"] = "major",
        axis: Literal["both", "x", "y"] = "both",
        *,
        alpha: float = ...,
        color: _Colour = ...,
        linewidth: float = ...,
    ) -> None: ...
    def legend(self, *, loc: str = ..., fontsize: float | str = ..., ncols: int = ...) -> Legend: ...

class Figure:
    def savefig(self, fname: str | PathLike[str] | IO[bytes], **how: Unpack[_Saving]) -> None: ...
    def tight_layout(self) -> None: ...

class _Maps:
    viridis: Colormap
    magma: Colormap
    inferno: Colormap
    plasma: Colormap
    gray: Colormap

cm: _Maps

@overload
def subplots(
    nrows: Literal[1] = 1, ncols: Literal[1] = 1, *, figsize: tuple[float, float] | None = None
) -> tuple[Figure, Axes]: ...
@overload
def subplots(
    nrows: int = 1, ncols: int = 1, *, squeeze: Literal[False], figsize: tuple[float, float] | None = None
) -> tuple[Figure, NDArray[np.object_]]: ...
def tight_layout() -> None: ...
def savefig(fname: str | PathLike[str] | IO[bytes], **how: Unpack[_Saving]) -> None: ...
def close(fig: Figure | int | str | None = None) -> None: ...
