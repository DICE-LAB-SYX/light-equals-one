from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import sys
from typing import final

from common.say import say
from comp.engine import Engine, read_exr
from comp.looks import params
from comp.options import Finish

from PIL import Image, ImageDraw


@final
@dataclass(slots=True)
class Options:
    shot: str = ""
    dir: str = ""
    frames: list[int] = field(default_factory=list)
    raw: bool = False
    sheet: bool = False

def _numbers(text: str) -> list[int]:
    return [int(x) for x in text.split(",")]

def _options(args: list[str]) -> Options:
    parser = argparse.ArgumentParser(description="finish a few rendered frames: DIR/exr/0520.exr -> DIR/0520.png")
    _ = parser.add_argument("shot", help="whose look, S07")
    _ = parser.add_argument("--dir", required=True)
    _ = parser.add_argument("--frames", required=True, type=_numbers, metavar="520,600")
    _ = parser.add_argument("--raw", action="store_true", help="the bare picture")
    _ = parser.add_argument("--sheet", action="store_true", help="all of them on one sheet, DIR/strip.png")
    return parser.parse_args(args, Options())

def _sheet(ims: list[Image.Image], frames: list[int]) -> Image.Image:
    n = len(ims)
    c = min(4, n)
    tw = 640
    th = int(tw * ims[0].size[1] / ims[0].size[0])
    out = Image.new("RGB", (c * (tw + 4), ((n + c - 1) // c) * (th + 4)), (60, 60, 60))
    for i, (im, f) in enumerate(zip(ims, frames, strict=True)):
        t = im.resize((tw, th), Image.Resampling.LANCZOS)
        ImageDraw.Draw(t).text((6, 4), str(f), fill=(255, 220, 120))
        out.paste(t, ((i % c) * (tw + 4), (i // c) * (th + 4)))
    return out

def main(q: Options) -> None:
    ims: list[Image.Image] = []
    e: Engine | None = None
    for f in q.frames:
        frame = read_exr(f"{q.dir}/exr/{f:04d}.exr")
        h, w = frame.rgb.shape[:2]
        if e is None:
            # a scope render gets its bars
            e = Engine(w, h if w / h < 2.0 else int(round(w * 9 / 16 / 2) * 2))
        p = Finish(paint=0, bloom=0, hal=0, ca=0, grain=0, vig=0) if q.raw else params(q.shot, f)
        im = Image.fromarray(e.process(frame, p, seed=f))
        im.save(f"{q.dir}/{f:04d}.png")
        ims.append(im)
    if q.sheet:
        _sheet(ims, q.frames).save(f"{q.dir}/strip.png")
        say("SHEET", f"{q.dir}/strip.png")
    else:
        say("STILLS", ", ".join(f"{q.dir}/{f:04d}.png" for f in q.frames))

if __name__ == "__main__":
    main(_options(sys.argv[1:]))
