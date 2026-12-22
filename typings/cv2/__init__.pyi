from collections.abc import Sequence
from os import PathLike
from typing import Final, Literal, SupportsFloat, SupportsIndex, overload

import numpy as np
from numpy.typing import NDArray

# OpenCV's own types say "some array" for whatever comes in and goes out. What the film uses is here with the kind of
# number in it: a filter gives back the kind it was given.

type _Int = SupportsIndex
type _Real = SupportsFloat | SupportsIndex
type _Size = tuple[_Int, _Int] | Sequence[int]
type _Colour = _Real | Sequence[float]

INTER_NEAREST: Final = 0
INTER_LINEAR: Final = 1
INTER_CUBIC: Final = 2
INTER_AREA: Final = 3
INTER_LANCZOS4: Final = 4
WARP_INVERSE_MAP: Final = 16

BORDER_CONSTANT: Final = 0
BORDER_REPLICATE: Final = 1
BORDER_REFLECT: Final = 2
BORDER_WRAP: Final = 3
BORDER_REFLECT_101: Final = 4
BORDER_DEFAULT: Final = 4

MORPH_RECT: Final = 0
MORPH_CROSS: Final = 1
MORPH_ELLIPSE: Final = 2
MORPH_ERODE: Final = 0
MORPH_DILATE: Final = 1
MORPH_OPEN: Final = 2
MORPH_CLOSE: Final = 3
MORPH_GRADIENT: Final = 4

DIST_L1: Final = 1
DIST_L2: Final = 2
DIST_C: Final = 3
DIST_LABEL_CCOMP: Final = 0
DIST_LABEL_PIXEL: Final = 1

LINE_4: Final = 4
LINE_8: Final = 8
LINE_AA: Final = 16
FILLED: Final = -1

COLOR_BGR2RGB: Final = 4
COLOR_RGB2BGR: Final = 4
COLOR_RGBA2BGRA: Final = 5
COLOR_BGRA2RGBA: Final = 5
COLOR_RGB2GRAY: Final = 7
COLOR_BGR2GRAY: Final = 6
COLOR_GRAY2RGB: Final = 8
COLOR_GRAY2BGR: Final = 8
COLOR_RGB2LAB: Final = 45
COLOR_LAB2RGB: Final = 57
COLOR_RGB2HSV: Final = 41
COLOR_HSV2RGB: Final = 55

CV_8U: Final = 0
CV_16S: Final = 3
CV_32F: Final = 5
CV_64F: Final = 6

IMWRITE_PNG_COMPRESSION: Final = 16
IMWRITE_JPEG_QUALITY: Final = 1

def setNumThreads(nthreads: _Int) -> None: ...

# ---------------------------------------------------------------- size and place
@overload
def resize[D: np.number](
    src: NDArray[D],
    dsize: _Size,
    dst: NDArray[D] | None = None,
    fx: _Real = 0,
    fy: _Real = 0,
    interpolation: int = ...,
) -> NDArray[D]: ...
@overload
def resize[D: np.number](
    src: NDArray[D], dsize: None, dst: NDArray[D] | None = None, *, fx: _Real, fy: _Real, interpolation: int = ...
) -> NDArray[D]: ...
def remap[D: np.number](
    src: NDArray[D],
    map1: NDArray[np.float32] | NDArray[np.int16],
    map2: NDArray[np.float32] | NDArray[np.uint16] | None,
    interpolation: int,
    dst: NDArray[D] | None = None,
    borderMode: int = ...,
    borderValue: _Colour = 0,
) -> NDArray[D]: ...
def warpAffine[D: np.number](
    src: NDArray[D],
    M: NDArray[np.floating],
    dsize: _Size,
    dst: NDArray[D] | None = None,
    flags: int = ...,
    borderMode: int = ...,
    borderValue: _Colour = 0,
) -> NDArray[D]: ...
def copyMakeBorder[D: np.number](
    src: NDArray[D],
    top: _Int,
    bottom: _Int,
    left: _Int,
    right: _Int,
    borderType: int,
    dst: NDArray[D] | None = None,
    value: _Colour = 0,
) -> NDArray[D]: ...

# ---------------------------------------------------------------- filters
def GaussianBlur[D: np.number](
    src: NDArray[D],
    ksize: _Size,
    sigmaX: _Real,
    dst: NDArray[D] | None = None,
    sigmaY: _Real = 0,
    borderType: int = ...,
) -> NDArray[D]: ...
def blur[D: np.number](
    src: NDArray[D],
    ksize: _Size,
    dst: NDArray[D] | None = None,
    anchor: tuple[int, int] = (-1, -1),
    borderType: int = ...,
) -> NDArray[D]: ...
def medianBlur[D: np.number](src: NDArray[D], ksize: _Int, dst: NDArray[D] | None = None) -> NDArray[D]: ...
def bilateralFilter[D: np.number](
    src: NDArray[D],
    d: _Int,
    sigmaColor: _Real,
    sigmaSpace: _Real,
    dst: NDArray[D] | None = None,
    borderType: int = ...,
) -> NDArray[D]: ...

# ddepth: kind of number of the result, -1 = that of the source, which is the only one these two are used with
def boxFilter[D: np.number](
    src: NDArray[D],
    ddepth: Literal[-1],
    ksize: _Size,
    dst: NDArray[D] | None = None,
    anchor: tuple[int, int] = (-1, -1),
    normalize: bool = True,
    borderType: int = ...,
) -> NDArray[D]: ...
def filter2D[D: np.number](
    src: NDArray[D],
    ddepth: Literal[-1],
    kernel: NDArray[np.floating],
    dst: NDArray[D] | None = None,
    anchor: tuple[int, int] = (-1, -1),
    delta: _Real = 0,
    borderType: int = ...,
) -> NDArray[D]: ...
@overload
def Sobel(
    src: NDArray[np.number],
    ddepth: Literal[5],
    dx: int,
    dy: int,
    dst: NDArray[np.float32] | None = None,
    ksize: int = 3,
    scale: _Real = 1,
    delta: _Real = 0,
    borderType: int = ...,
) -> NDArray[np.float32]: ...
@overload
def Sobel(
    src: NDArray[np.number],
    ddepth: Literal[3],
    dx: int,
    dy: int,
    dst: NDArray[np.int16] | None = None,
    ksize: int = 3,
    scale: _Real = 1,
    delta: _Real = 0,
    borderType: int = ...,
) -> NDArray[np.int16]: ...
def absdiff[D: np.number](src1: NDArray[D], src2: NDArray[D], dst: NDArray[D] | None = None) -> NDArray[D]: ...
def cvtColor[D: np.number](src: NDArray[D], code: int, dst: NDArray[D] | None = None, dstCn: int = 0) -> NDArray[D]: ...

# ---------------------------------------------------------------- shapes
def getStructuringElement(shape: int, ksize: _Size, anchor: tuple[int, int] = (-1, -1)) -> NDArray[np.uint8]: ...
def dilate[D: np.number](
    src: NDArray[D],
    kernel: NDArray[np.uint8] | None,
    dst: NDArray[D] | None = None,
    anchor: tuple[int, int] = (-1, -1),
    iterations: int = 1,
    borderType: int = ...,
    borderValue: _Colour = ...,
) -> NDArray[D]: ...
def erode[D: np.number](
    src: NDArray[D],
    kernel: NDArray[np.uint8] | None,
    dst: NDArray[D] | None = None,
    anchor: tuple[int, int] = (-1, -1),
    iterations: int = 1,
    borderType: int = ...,
    borderValue: _Colour = ...,
) -> NDArray[D]: ...
def morphologyEx[D: np.number](
    src: NDArray[D],
    op: int,
    kernel: NDArray[np.uint8] | None,
    dst: NDArray[D] | None = None,
    anchor: tuple[int, int] = (-1, -1),
    iterations: int = 1,
    borderType: int = ...,
    borderValue: _Colour = ...,
) -> NDArray[D]: ...
def distanceTransform(src: NDArray[np.uint8], distanceType: int, maskSize: int) -> NDArray[np.float32]: ...

# distance to the nearest zero, and which one it is
def distanceTransformWithLabels(
    src: NDArray[np.uint8],
    distanceType: int,
    maskSize: int,
    dst: NDArray[np.float32] | None = None,
    labels: NDArray[np.int32] | None = None,
    labelType: int = ...,
) -> tuple[NDArray[np.float32], NDArray[np.int32]]: ...

# how many, the number of the piece at each pixel, left top width height area of every piece, its centre
def connectedComponentsWithStats(
    image: NDArray[np.uint8],
    labels: NDArray[np.int32] | None = None,
    stats: NDArray[np.int32] | None = None,
    centroids: NDArray[np.float64] | None = None,
    connectivity: int = 8,
) -> tuple[int, NDArray[np.int32], NDArray[np.int32], NDArray[np.float64]]: ...
def connectedComponents(
    image: NDArray[np.uint8], labels: NDArray[np.int32] | None = None, connectivity: int = 8
) -> tuple[int, NDArray[np.int32]]: ...

# smallest and largest value, and where (x, y)
def minMaxLoc(
    src: NDArray[np.number], mask: NDArray[np.uint8] | None = None
) -> tuple[float, float, tuple[int, int], tuple[int, int]]: ...

# ---------------------------------------------------------------- drawing into a picture, which also comes back
def line[D: np.number](
    img: NDArray[D],
    pt1: _Size,
    pt2: _Size,
    color: _Colour,
    thickness: int = 1,
    lineType: int = ...,
    shift: int = 0,
) -> NDArray[D]: ...
def circle[D: np.number](
    img: NDArray[D],
    center: _Size,
    radius: _Int,
    color: _Colour,
    thickness: int = 1,
    lineType: int = ...,
    shift: int = 0,
) -> NDArray[D]: ...
def ellipse[D: np.number](
    img: NDArray[D],
    center: _Size,
    axes: _Size,
    angle: _Real,
    startAngle: _Real,
    endAngle: _Real,
    color: _Colour,
    thickness: int = 1,
    lineType: int = ...,
    shift: int = 0,
) -> NDArray[D]: ...
def polylines[D: np.number](
    img: NDArray[D],
    pts: Sequence[NDArray[np.int32]],
    isClosed: bool,
    color: _Colour,
    thickness: int = 1,
    lineType: int = ...,
    shift: int = 0,
) -> NDArray[D]: ...
def fillPoly[D: np.number](
    img: NDArray[D],
    pts: Sequence[NDArray[np.int32]],
    color: _Colour,
    lineType: int = ...,
    shift: int = 0,
    offset: _Size = ...,
) -> NDArray[D]: ...

# ---------------------------------------------------------------- files
def imwrite(filename: str | PathLike[str], img: NDArray[np.number], params: Sequence[int] = ...) -> bool: ...
def imencode(ext: str, img: NDArray[np.number], params: Sequence[int] = ...) -> tuple[bool, NDArray[np.uint8]]: ...
