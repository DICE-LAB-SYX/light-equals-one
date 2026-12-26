from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
from typing import Final, final

from common.drawing import skia
from common.kinds import U8
from common.say import say
from comp import film, render, type as lettering
from comp.engine import Engine
from comp.looks import params

from PIL import Image
import numpy as np

FRAME: Final[int] = 442

@final
@dataclass(slots=True)
class Options:
    out: str = ""
    src: str = "POSTER"
    w: int = 1600
    prev: bool = False
    clean: bool = False
    narrow: str = ""

@final
@dataclass(frozen=True, slots=True)
class Setting:
    """where the title stands on a picture, in its pixels"""

    x: float
    top: float  # base line of the first characters
    cn: float  # size of the characters
    cn_track: float
    number: float  # the 5.6: its size, how far it stands out to the left, its base line
    out: float
    base: float
    gap: float
    name: tuple[float, float, float]  # Claude Opus 5.6: base line, size, track
    line: tuple[float, float, float]  # the sentence below

WIDE: Final[Setting] = Setting(
    x=250,
    top=1010,
    cn=215,
    cn_track=0.16,
    number=520,
    out=14,
    base=1440,
    gap=40,
    name=(1590, 84, 0.04),
    line=(1700, 58, 0.08),
)
NARROW: Final[Setting] = Setting(
    x=150,
    top=1010,
    cn=190,
    cn_track=0.14,
    number=470,
    out=12,
    base=1410,
    gap=30,
    name=(1545, 78, 0.03),
    line=(1645, 54, 0.06),
)

def _options(args: list[str]) -> Options:
    parser = argparse.ArgumentParser(description="the cover: a render of S06 with the title set on it")
    _ = parser.add_argument("out", help="the picture, 16:9")
    _ = parser.add_argument("--src", metavar="NAME", help="folder in shots/ with the render 0442.exr")
    _ = parser.add_argument("--prev", action="store_true", help="it is a preview, in shots/_prev/NAME/exr")
    _ = parser.add_argument("--w", type=int, help="width of the picture")
    _ = parser.add_argument("--clean", action="store_true", help="without the title")
    _ = parser.add_argument("--43", dest="narrow", metavar="FILE", help="a crop 4:3 as well, with the title set again")
    return parser.parse_args(args, Options())

def _title(c: skia.Canvas, q: Setting) -> None:
    iv = lettering.IV
    _ = lettering.put(c, "作品第", q.x, q.top, q.cn, iv, 1, cn="songL", track=q.cn_track)
    number = lettering.put(c, "5.6", q.x - q.out, q.base, q.number, iv, 1, en="bod")
    _ = lettering.put(c, "号", q.x + number.width + q.gap, q.base, q.cn, iv, 1, cn="songL")
    y, size, track = q.name
    _ = lettering.put(c, "Claude Opus 5.6", q.x + 6, y, size, iv, 0.95, en="bodT", track=track)
    y, size, track = q.line
    _ = lettering.put(c, "每一帧，皆由代码写成。", q.x + 6, y, size, iv, 0.85, cn="song", track=track)

def _lettered(im: U8, title: Setting | None) -> U8:
    h, w = im.shape[:2]
    if (s := skia.Surface.MakeRasterN32Premul(w, h)) is None:
        raise MemoryError(f"no picture of {w} x {h}")
    c = s.getCanvas()
    solid = np.dstack([im, np.full((h, w), 255, np.uint8)]).copy(order="C")
    c.drawImage(skia.Image.fromarray(solid, colorType=skia.kRGBA_8888_ColorType), 0, 0)
    if title:
        _title(c, title)
    return s.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)[..., :3]

def main(q: Options) -> None:
    folder = f"_prev/{q.src}/exr" if q.prev else q.src
    picture = render.load(FRAME, 3840, 2160, path=f"{film.R}/shots/{folder}/{FRAME:04d}.exr")
    p = params("S06", FRAME)
    p.scope, p.expo, p.ca, p.radial, p.con = 1.0, 1.0, 0.6, 0.0, 1.05
    im = Engine(3840, 2160).process(picture.frame, p, seed=7)
    a = _lettered(im, None if q.clean else WIDE)
    Image.fromarray(a).resize((q.w, q.w * 9 // 16), Image.Resampling.LANCZOS).save(q.out, quality=95)
    say(q.out, a.shape, picture.ok)
    if q.narrow:
        Image.fromarray(_lettered(im[:, 760 : 760 + 2880], NARROW)).save(q.narrow, quality=95)

if __name__ == "__main__":
    main(_options(sys.argv[1:]))
