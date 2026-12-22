from collections.abc import Mapping
from types import TracebackType
from typing import IO, ClassVar, Final, Self, SupportsIndex, overload

import numpy as np
from numpy.typing import NDArray

# what one channel can hold: HALF, FLOAT, UINT
type Pixels = NDArray[np.float16 | np.float32 | np.uint32]
type Attribute = (
    str
    | int
    | float
    | bytes
    | Compression
    | Storage
    | LineOrder
    | NDArray[np.generic]
    | tuple[int | float | NDArray[np.generic], ...]
    | list[Channel]
    | list[str]
)

class _Enum:
    def __init__(self, value: SupportsIndex) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...
    def __int__(self) -> int: ...
    def __index__(self) -> int: ...

class Compression(_Enum):
    NO_COMPRESSION: ClassVar[Self]
    RLE_COMPRESSION: ClassVar[Self]
    ZIPS_COMPRESSION: ClassVar[Self]
    ZIP_COMPRESSION: ClassVar[Self]
    PIZ_COMPRESSION: ClassVar[Self]
    PXR24_COMPRESSION: ClassVar[Self]
    B44_COMPRESSION: ClassVar[Self]
    B44A_COMPRESSION: ClassVar[Self]
    DWAA_COMPRESSION: ClassVar[Self]
    DWAB_COMPRESSION: ClassVar[Self]
    HTJ2K256_COMPRESSION: ClassVar[Self]
    HTJ2K32_COMPRESSION: ClassVar[Self]

class Storage(_Enum):
    scanlineimage: ClassVar[Self]
    tiledimage: ClassVar[Self]
    deepscanline: ClassVar[Self]
    deeptile: ClassVar[Self]

class LineOrder(_Enum):
    INCREASING_Y: ClassVar[Self]
    DECREASING_Y: ClassVar[Self]
    RANDOM_Y: ClassVar[Self]

class PixelType(_Enum):
    UINT: ClassVar[Self]
    HALF: ClassVar[Self]
    FLOAT: ClassVar[Self]

NO_COMPRESSION: Final[Compression]
RLE_COMPRESSION: Final[Compression]
ZIPS_COMPRESSION: Final[Compression]
ZIP_COMPRESSION: Final[Compression]
PIZ_COMPRESSION: Final[Compression]
PXR24_COMPRESSION: Final[Compression]
B44_COMPRESSION: Final[Compression]
B44A_COMPRESSION: Final[Compression]
DWAA_COMPRESSION: Final[Compression]
DWAB_COMPRESSION: Final[Compression]
HTJ2K256_COMPRESSION: Final[Compression]
HTJ2K32_COMPRESSION: Final[Compression]
scanlineimage: Final[Storage]
tiledimage: Final[Storage]
deepscanline: Final[Storage]
deeptile: Final[Storage]
INCREASING_Y: Final[LineOrder]
DECREASING_Y: Final[LineOrder]
RANDOM_Y: Final[LineOrder]
UINT: Final[PixelType]
HALF: Final[PixelType]
FLOAT: Final[PixelType]

class Channel:
    name: str
    pixels: Pixels
    xSampling: int
    ySampling: int
    pLinear: int
    channel_index: int
    @overload
    def __init__(
        self, name: str, pixels: Pixels, xSampling: SupportsIndex, ySampling: SupportsIndex, pLinear: bool = False
    ) -> None: ...
    @overload
    def __init__(self, name: str, pixels: Pixels) -> None: ...
    @overload
    def __init__(self, pixels: Pixels) -> None: ...
    @overload
    def __init__(self) -> None: ...
    def type(self) -> PixelType: ...

class Part:
    header: dict[str, Attribute]
    channels: dict[str, Channel]
    part_index: int
    @overload
    def __init__(
        self, header: Mapping[str, Attribute], channels: Mapping[str, Pixels | Channel], name: str = ""
    ) -> None: ...
    @overload
    def __init__(self) -> None: ...
    def name(self) -> str: ...
    def width(self) -> int: ...
    def height(self) -> int: ...
    def compression(self) -> Compression: ...
    def type(self) -> Storage: ...

class File:
    filename: str
    parts: list[Part]
    @overload
    def __init__(
        self,
        filename: str,
        separate_channels: bool = False,
        header_only: bool = False,
        num_threads: SupportsIndex = -1,
    ) -> None: ...
    @overload
    def __init__(
        self,
        stream: IO[bytes],
        separate_channels: bool = False,
        header_only: bool = False,
        num_threads: SupportsIndex = -1,
    ) -> None: ...
    @overload
    def __init__(
        self, header: Mapping[str, Attribute], channels: Mapping[str, Pixels | Channel], num_threads: SupportsIndex = -1
    ) -> None: ...
    @overload
    def __init__(self, parts: list[Part], num_threads: SupportsIndex = -1) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None
    ) -> None: ...
    # by name: "RGB" and "RGBA" stand for three and four of them in one array, unless they were read with separate_channels
    def channels(self, part_index: SupportsIndex = 0) -> dict[str, Channel]: ...
    def header(self, part_index: SupportsIndex = 0) -> dict[str, Attribute]: ...
    @overload
    def write(self, filename: str) -> None: ...
    @overload
    def write(self, stream: IO[bytes]) -> None: ...

OPENEXR_VERSION: Final[str]

def isOpenExrFile(filename: str) -> bool: ...
