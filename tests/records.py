from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, final

from common.kinds import F32, F64, U8, Bools, Floats, Ints


# ---------------------------------------------------------------- the file
@final
@dataclass(frozen=True, slots=True)
class Film:
    path: Path
    size: int
    key: str

@final
@dataclass(frozen=True, slots=True)
class Stream:
    """a stream of the container; the names are those of ffprobe"""

    codec_type: str
    codec_name: str | None = None
    profile: str | None = None
    level: int = 0
    pix_fmt: str | None = None
    width: int = 0
    height: int = 0
    sample_aspect_ratio: str = "1:1"
    field_order: str = "unknown"
    color_primaries: str = "untagged"
    color_transfer: str = "untagged"
    color_space: str = "untagged"
    color_range: str = "untagged"
    r_frame_rate: str | None = None
    avg_frame_rate: str | None = None
    start_time: str = "0"
    duration: str = "0"
    sample_rate: str | None = None
    channels: int | None = None

class Tags(NamedTuple):
    """how a player is to read the colours; 1, 1, 1, 0 is BT.709 in studio range"""

    primaries: int | None
    transfer: int | None
    matrix: int | None
    full_range: int | None

class Box(NamedTuple):
    path: str
    offset: int
    size: int
    head: bytes  # its first bytes

@final
@dataclass(frozen=True, slots=True)
class Probe:
    """what the container says about itself"""

    streams: list[Stream]
    format_name: str
    v: Stream
    a: Stream | None
    pts: F64
    size: Ints
    key: Bools
    inside: Tags  # as the bitstream has them
    colr: Tags | None  # as the box of the file has them
    boxes: list[Box]

# ---------------------------------------------------------------- the picture
@final
@dataclass(frozen=True, slots=True)
class Levels:
    """code values of one frame at full size, as histograms of 256 steps"""

    comb: float  # how much neighbour lines differ, in units of the difference of every second line
    y: Ints
    u: Ints
    v: Ints
    # the same inside the picture, without the bars
    py: Ints
    pu: Ints
    pv: Ints
    top: Ints  # brightness of the upper bar
    sky: int  # smooth dark blocks of 8 x 8
    flat: int  # those of them that have lost their grain

@final
@dataclass(frozen=True, slots=True)
class Reading:
    """what was read from the finished frames"""

    lines: dict[int, str]  # number of a line in Letters.lines: text
    clocks: dict[tuple[int, str], str]  # (frame, what should stand there): text
    pages: dict[int, list[str]]  # frame: all its texts
    codes: dict[int, str]  # frame: the line of code that she changes

@final
@dataclass(frozen=True, slots=True)
class Sight:
    """the decoded film; arrays are indexed by film frame"""

    n: int
    w: int
    h: int
    errors: str
    rgb: U8  # 96 x 54
    luma: F32
    hist: F32
    edge: F32
    step: F32
    same: Bools
    rows: U8  # brightness of every row
    cols: U8  # brightness of every column, for every sixth frame
    mid: dict[int, U8]
    change: F32  # against the frame before: in colour, 0..255
    motion: F32  # in luma: the "amount of motion"
    like: F32  # same structure as the frame before, whatever the light does: 1 = yes
    full: dict[int, Levels]
    read: Reading

@final
@dataclass(frozen=True, slots=True)
class Flashes:
    turn: Ints
    red: Bools
    lum: Floats

@final
@dataclass(frozen=True, slots=True)
class Areas:
    screen: Ints
    tiles: dict[tuple[int, int], Ints]

class Landing(NamedTuple):
    frame: int
    levels: float
    calm: float  # how many times the calm around it

class Edge(NamedTuple):
    frame: int
    top: int
    bottom: int

class Patch(NamedTuple):
    """an orange patch: place in picture heights, area as a share of the picture"""

    x: float
    y: float
    area: float

# ---------------------------------------------------------------- words
class Glyphs(NamedTuple):
    """what the canvas was asked for in one go"""

    text: str
    x: float
    y: float
    size: float
    width: float
    alpha: float
    blur: bool
    ok: bool  # every letter has a glyph
    color: int

@final
@dataclass(slots=True)
class Piece:
    """a line of lettering in one frame"""

    text: str
    x0: float
    x1: float
    y: float
    size: float
    alpha: float
    blur: bool
    ok: bool
    layer: str
    color: tuple[int, int, int]

class Place(NamedTuple):
    """where a line stands in one frame"""

    frame: int
    x0: float
    x1: float
    y: float
    size: float
    alpha: float

@final
@dataclass(slots=True)
class Track:
    """a line that is followed from frame to frame"""

    text: str
    layer: str
    color: tuple[int, int, int]
    x: float
    y: float
    ok: bool = True
    at: list[Place] = field(default_factory=list)

@final
@dataclass(slots=True)
class Line:
    """a line of lettering from its first to its last frame"""

    text: str
    layer: str
    ok: bool  # no missing glyph
    color: tuple[int, int, int]
    # frames where it can be read
    first: int
    last: int
    mid: int
    box: tuple[float, float, float, float]
    y: float
    size: float
    alpha: float
    path: list[Place]
    tiny: bool  # too small to be meant for reading
    running: bool = False  # a counter, or a label that changes on the spot

@final
@dataclass(frozen=True, slots=True)
class Replay:
    """the lettering of some frames, as the process that ran its code hands it over"""

    w: int
    h: int
    bar: float
    film: dict[int, list[Piece]]

@final
@dataclass(frozen=True, slots=True)
class Letters:
    w: int
    h: int
    bar: float
    lines: list[Line]
    frames: list[list[Piece]]  # the raw lines of every frame

# ---------------------------------------------------------------- sound
@final
@dataclass(frozen=True, slots=True)
class Loudness:
    integrated: float  # LUFS
    span: float  # LU
    peak: float  # true peak, dBTP
    # the momentary loudness every 100 ms
    t: F64
    momentary: F64

class Lag(NamedTuple):
    seconds: float
    likeness: float

@final
@dataclass(frozen=True, slots=True)
class Sound:
    seconds: float
    loudness: Loudness
    music: Loudness
    music_seconds: float
    lag: dict[str, Lag]
    drift: F64  # time, lag, likeness
    # for every second: gain against the music (its level in dB), and what remains without the music
    gain: F64
    level: F64
    rest: F64
    chan: list[list[float]]  # each channel of the film against each of the music
    side: float
    bands: dict[tuple[int, int], float]  # octaves in Hz: film against music in dB
    # envelopes at 200 per second: everything, and the kick and bass band
    env: F32
    low: F64
    quiet_head: float
    peak: float
    flat: int
    holes: list[tuple[float, int]]  # (second, milliseconds) of digital silence

# ---------------------------------------------------------------- renders
@final
@dataclass(frozen=True, slots=True)
class Header:
    """an EXR file from outside; why: what is wrong with it"""

    why: str
    w: int = 0
    h: int = 0
    channels: list[str] = field(default_factory=list)
    frame: str | None = None
    software: str | None = None
    space: str | None = None
    samples: str | None = None
    parts: int = 1  # composed from so many renders

@final
@dataclass(frozen=True, slots=True)
class Pixels:
    """an EXR file from inside"""

    bad: int  # numbers that are none; -1: it cannot be opened
    top: float = 0.0
    thumb: F32 | None = None
    why: str = ""

type FileKey = tuple[str, int, int]  # path, size, time of the last change

@final
@dataclass(slots=True)
class Memo:
    """the files that are known already"""

    version: str
    heads: dict[FileKey, Header] = field(default_factory=dict)
    pixels: dict[FileKey, Pixels] = field(default_factory=dict)

@final
@dataclass(frozen=True, slots=True)
class Renders:
    head: dict[int, Header]
    pix: dict[int, Pixels]
    missing: list[int]
    total: int

# ---------------------------------------------------------------- scripts
@final
@dataclass(frozen=True, slots=True)
class Script:
    text: str
    tree: ast.Module
    strings: list[str]
    imports: set[str]

# ---------------------------------------------------------------- the four worlds
@final
@dataclass(frozen=True, slots=True)
class Flowers:
    seeds: int
    turn: float
    turn_spread: float
    c_in: float
    c_out: float
    c_spread: float

@final
@dataclass(frozen=True, slots=True)
class Sea:
    dispersion: F64
    waves: list[tuple[float, float]]
    drops: int
    circle_error: float

@final
@dataclass(frozen=True, slots=True)
class Fall:
    """a drop in still air"""

    g: float
    error: float

@final
@dataclass(frozen=True, slots=True)
class Ridge:
    """the settings of the ridged multifractal"""

    h: float
    lac: float
    octv: int
    offset: float
    gain: float

@final
@dataclass(frozen=True, slots=True)
class Mountains:
    folds: int
    fold_error: float
    lacunarity: float
    falloff: float
    ridge: Ridge

@final
@dataclass(frozen=True, slots=True)
class Galaxy:
    pitch: float
    pitch_spread: float
    arm_a: float
    arm_pitch: float

@final
@dataclass(frozen=True, slots=True)
class Glass:
    """the rose window"""

    names: list[str]
    petals: int
    rings: int
    middle: int

@final
@dataclass(frozen=True, slots=True)
class Worlds:
    flowers: Flowers
    sea: Sea | None
    fall: Fall | None
    mountains: Mountains
    galaxy: Galaxy
    glass: Glass | None
    broken: dict[str, str]  # script: why it could not be measured

@final
@dataclass(frozen=True, slots=True)
class Said:
    """what docs/worlds.md says about each of the four"""

    flowers: str
    waves: str
    mountains: str
    galaxy: str

@final
@dataclass(frozen=True, slots=True)
class Formulas:
    doc: Said
    code: Worlds

# ---------------------------------------------------------------- the report
@final
@dataclass(frozen=True, slots=True)
class Pane:
    """a test, and where its name stands in the rose window (blender/shots/window2d.py): 24 petals of 5 panes are panes
    0-119, petal 1 at the top and the others clockwise, ring 1 next to the centre and ring 5 at the tip; the heart,
    petal
    0, has panes 120-127, and the last of them is the upright one in the very middle"""

    index: int
    pane: int
    petal: int
    ring: int
    name: str
    zh: str
    en: str
    # the theme, 16 of 8 tests each
    group: int
    group_zh: str
    group_en: str

@final
@dataclass(frozen=True, slots=True)
class Verdict:
    outcome: str
    seconds: float
    measured: str
    why: str

@final
@dataclass(frozen=True, slots=True)
class Judged:
    pane: Pane
    verdict: Verdict
