from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import functools
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Final, NamedTuple, final

from common import programs
from common.kinds import F32, U8, f32, like
from common.say import say
from common.size import HEIGHT, WIDTH
from comp import film, ghosts, script_text
from comp.engine import Engine, Frame, read_exr
from comp.looks import params
from comp.options import Finish

import cv2
import numpy as np

R: Final[str] = film.R
# raw RGB pictures in, 10 bits and all of the colour out: what tools/deliver.py encodes the film from
TO_BT709: Final[str] = (
    "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv444p10le,"
    "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
)
MASTER: Final[tuple[str, ...]] = (
    *("-c:v", "libx265", "-preset", "ultrafast"),
    *("-x265-params", "lossless=0:crf=8:log-level=error:keyint=24"),
)
H264: Final[tuple[str, ...]] = ("-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "fast", "-crf", "17")

class Loaded(NamedTuple):
    """a film frame before the finishing"""

    f: int
    sid: str
    frame: Frame
    overlay: U8 | None
    ok: bool  # False: there is no render

def _laid_behind(b: U8, k: F32, o: U8 | None) -> U8:
    """the layer b (premultiplied) where k leaves it, under the lettering o"""
    b = (b * k[..., None]).astype("u1")
    if o is None:
        return b
    a = o[..., 3:].astype("f4") / 255
    return np.clip(b * (1 - a) + o, 0, 255).astype("u1")

def _exposed(f: int, frame: Frame) -> Frame:
    """long exposure: neighbours averaged in linear light (fast flights, see film.EXPOSE)"""
    if not (shares := film.expose(f)):
        return frame
    acc = np.zeros_like(frame.rgb)
    am = None if frame.matte is None else np.zeros_like(frame.matte)
    for k, w in shares:
        other = frame if k == 0 else film.layer(f + k, read_exr(film.exr(f + k)))
        acc += w * np.minimum(other.rgb, 8.0)
        if am is not None and other.matte is not None:
            am += w * other.matte
    return Frame(acc, am, frame.z)

def load(f: int, w: int = WIDTH, h: int = HEIGHT, path: str | None = None, prev: bool = False) -> Loaded:
    """film frame f with its layers and its lettering, for a film of w x h; path: another render than the one in
    shots/; prev: take a preview if there is no render"""
    sid = film.shot_at(f)[0]
    p = path or film.exr(f)
    if prev and not os.path.exists(p):
        p = f"{R}/shots/_prev/{sid}/exr/{f:04d}.exr"
    ok = os.path.exists(p) and os.path.getsize(p) > 1000
    if ok:
        frame = read_exr(p)
        if path is None:
            frame = film.steady(f, frame, sid)
        frame = _exposed(f, film.tame(f, film.layer(f, frame, sid)))
    else:
        frame = Frame(np.zeros((804 if f < 2004 else 1080, 1920, 3), "f4"))
    o, b = script_text.overlay(f)
    if b is not None:
        k = np.ones(b.shape[:2], "f4")
        if frame.matte is not None:
            ml = film.solid(f, frame.matte)
            size = (b.shape[1], round(b.shape[1] * ml.shape[0] / ml.shape[1]))
            mm = cv2.resize(np.clip(ml, 0, 1).astype("f4"), size, interpolation=cv2.INTER_LINEAR)
            pad = (b.shape[0] - mm.shape[0]) // 2
            k[pad : pad + mm.shape[0]] = 1 - mm[: b.shape[0]]
        o = _laid_behind(b, k, o)
    if o is not None and o.shape[:2] != (h, w):
        o = like(cv2.resize(o, (w, h), interpolation=cv2.INTER_AREA), o)
    return Loaded(f, sid, frame, o, ok)

def look(f: int, sid: str) -> Finish:
    """everything the finishing does with film frame f"""
    p = params(sid, f)
    film.auto(f, p)
    return p

@functools.cache
def guard() -> F32 | None:
    """the gain of the flash guard for every frame (comp/guard.npz, made by tools/flashfix.py)"""
    p = R + "/comp/guard.npz"
    return np.asarray(np.load(p)["G"], "f4") if os.path.exists(p) else None

def guarded(f: int, g: F32 | None) -> bool:
    """does the flash guard change film frame f?"""
    return g is not None and f < len(g) and float(np.abs(g[f] - 1).max()) >= 0.002

def calm(im: U8, g: F32, o: U8 | None) -> U8:
    """flash guard: slow local gain g, laid under the lettering o"""
    h, w = im.shape[:2]
    gain = f32(cv2.resize(np.asarray(np.power(g, 1 / 2.2), "f4"), (w, h), interpolation=cv2.INTER_CUBIC))
    x: F32 = np.clip(im.astype("f4") * gain[..., None], 0, 255)
    if o is not None:
        x = np.asarray(x * (1 - o[..., 3:].astype("f4") / 255) + o[..., :3], "f4")
    return np.clip(x + 0.5, 0, 255).astype("u1")

def behind(b: U8, m: F32, o: U8 | None) -> U8:
    """lay the layer b (premultiplied, size of the film) behind her (matte m of the render) and under the lettering o"""
    film_h, film_w = b.shape[:2]
    h, w = m.shape
    size = (film_w, round(film_w * h / w))
    mm = cv2.resize(np.clip(m, 0, 1).astype("f4"), size, interpolation=cv2.INTER_LINEAR)
    y = max(0, (film_h - mm.shape[0]) // 2)
    k = np.ones((film_h, film_w), "f4")
    k[y : y + mm.shape[0]] = 1 - mm[:film_h]
    return _laid_behind(b, k, o)

def with_ghosts(engine: Engine, q: Loaded) -> U8 | None:
    """the lettering of a frame; in S09 the ways of drawing that are over stay behind and stand beside her"""
    if q.sid != "S09" or q.frame.matte is None or (b := ghosts.layer(engine, q.f)) is None:
        return q.overlay
    return behind(b, q.frame.matte, q.overlay)

def finish(engine: Engine, q: Loaded, p: Finish, g: F32 | None = None) -> U8:
    """the finished picture; g: guard()"""
    o = with_ghosts(engine, q)
    if g is None or not guarded(q.f, g):
        return engine.process(q.frame, p, o, seed=q.f)
    return calm(engine.process(q.frame, p, seed=q.f), g[q.f], o)

def encoder(w: int, h: int, out: str, codec: tuple[str, ...] = MASTER) -> list[str]:
    """the command that takes raw pictures from its standard input"""
    return [
        *(programs.ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"),
        *("-s", f"{w}x{h}", "-r", "24", "-i", "-", "-vf", TO_BT709, *codec, "-threads", "6", out),
    ]

def join(parts: int) -> None:
    """out/seg/00.mkv, 01.mkv ... one after the other -> out/video_master.mkv"""
    with open(R + "/out/seg/list.txt", "w") as file:
        _ = file.write("".join(f"file '{R}/out/seg/{i:02d}.mkv'\n" for i in range(parts)))
    ask = [programs.ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", R + "/out/seg/list.txt"]
    _ = subprocess.run([*ask, "-c", "copy", R + "/out/video_master.mkv"], check=True)

@final
@dataclass(slots=True)
class Options:
    range: str = ""
    out: str = ""
    all: bool = False
    jobs: int = 4
    size: str = f"{WIDTH}x{HEIGHT}"
    prev: bool = False
    noguard: bool = False
    h264: bool = False

def _segment(a: int, b: int, q: Options) -> None:
    w, h = map(int, q.size.split("x"))
    e = Engine(w, h)
    g = None if q.noguard else guard()
    todo: queue.Queue[Future[Loaded] | None] = queue.Queue(6)
    ex = ThreadPoolExecutor(4)
    enc = subprocess.Popen(encoder(w, h, q.out, H264 if q.h264 else MASTER), stdin=subprocess.PIPE)
    if enc.stdin is None:
        raise BrokenPipeError("ffmpeg takes no pictures")

    def feed() -> None:
        for f in range(a, b + 1):
            todo.put(ex.submit(load, f, w, h, prev=q.prev))
        todo.put(None)

    threading.Thread(target=feed, daemon=True).start()
    t = time.time()
    n = 0
    miss: list[int] = []
    while (x := todo.get()) is not None:
        one = x.result()
        if not one.ok:
            miss.append(one.f)
        _ = enc.stdin.write(finish(e, one, look(one.f, one.sid), g).tobytes())
        n += 1
        if n % 48 == 0:
            say(f"{os.path.basename(q.out)} {one.f} {n / (time.time() - t):.1f} fps")
    enc.stdin.close()
    _ = enc.wait()
    say("SEG", q.out, n, "frames", "missing", len(miss), miss[:5], f"{time.time() - t:.0f}s")

def _all(q: Options) -> None:
    """the whole film in q.jobs processes"""
    os.makedirs(R + "/out/seg", exist_ok=True)
    n = film.END + 1
    cuts = [*(round(n * i / q.jobs / 24) * 24 for i in range(q.jobs)), n]
    ps: list[subprocess.Popen[bytes]] = []
    for i in range(q.jobs):
        ask = [sys.executable, "-m", "comp.render", "--range", f"{cuts[i]}-{cuts[i + 1] - 1}"]
        ask += ["--out", f"{R}/out/seg/{i:02d}.mkv", "--size", q.size]
        ps.append(subprocess.Popen([*ask, "--noguard"] if q.noguard else ask))
    for p in ps:
        _ = p.wait()
    join(q.jobs)
    say("MASTER", R + "/out/video_master.mkv")

def main(args: list[str]) -> None:
    parser = argparse.ArgumentParser(description="finish frames of the film and encode them")
    what = parser.add_mutually_exclusive_group(required=True)
    _ = what.add_argument("--range", metavar="A-B", help="these frames, into the file --out")
    _ = what.add_argument("--all", action="store_true", help="the whole film, into out/video_master.mkv")
    _ = parser.add_argument("--out", metavar="FILE")
    _ = parser.add_argument("--jobs", type=int, help="processes for --all")
    _ = parser.add_argument("--size", metavar="WxH")
    _ = parser.add_argument("--prev", action="store_true", help="take previews where there is no render")
    _ = parser.add_argument("--noguard", action="store_true", help="without the flash guard")
    _ = parser.add_argument("--h264", action="store_true", help="a small file to look at")
    q = parser.parse_args(args, Options())
    if q.all:
        _all(q)
    else:
        a, b = map(int, q.range.split("-"))
        _segment(a, b, q)

if __name__ == "__main__":
    main(sys.argv[1:])
