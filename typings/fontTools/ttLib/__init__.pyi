from collections.abc import Mapping
from os import PathLike
from types import TracebackType
from typing import IO, Literal, Protocol, Self, overload

class _Pen(Protocol):
    def moveTo(self, p0: tuple[float, float]) -> None: ...
    def lineTo(self, p1: tuple[float, float]) -> None: ...
    def curveTo(self, *points: tuple[float, float]) -> None: ...
    def qCurveTo(self, *points: tuple[float, float] | None) -> None: ...
    def closePath(self) -> None: ...
    def endPath(self) -> None: ...

class Glyph:
    name: str
    width: float
    lsb: float
    def draw(self, pen: _Pen) -> None: ...

class GlyphSet(Mapping[str, Glyph]): ...

class DefaultTable:
    tableTag: str

class Head(DefaultTable):
    unitsPerEm: int
    xMin: int
    yMin: int
    xMax: int
    yMax: int

class Hhea(DefaultTable):
    ascent: int
    descent: int
    lineGap: int

class TTFont:
    def __init__(
        self,
        file: str | PathLike[str] | IO[bytes] | None = None,
        *,
        fontNumber: int = -1,
        lazy: bool | None = None,
        recalcBBoxes: bool = True,
        recalcTimestamp: bool = True,
    ) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None
    ) -> None: ...
    def __contains__(self, tag: str) -> bool: ...
    @overload
    def __getitem__(self, tag: Literal["head"]) -> Head: ...
    @overload
    def __getitem__(self, tag: Literal["hhea"]) -> Hhea: ...
    @overload
    def __getitem__(self, tag: str) -> DefaultTable: ...
    def keys(self) -> list[str]: ...
    def close(self) -> None: ...
    def getGlyphOrder(self) -> list[str]: ...
    def getGlyphSet(
        self,
        preferCFF: bool = True,
        location: Mapping[str, float] | None = None,
        normalized: bool = False,
        recalcBounds: bool = True,
    ) -> GlyphSet: ...

    # number of the character -> name of the glyph; None if the font has no table for Unicode
    def getBestCmap(self) -> dict[int, str] | None: ...
