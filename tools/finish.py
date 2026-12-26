from __future__ import annotations

import argparse
from collections.abc import Callable, Collection
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
import contextlib
import ctypes
from dataclasses import dataclass
import functools
import hashlib
import multiprocessing as mp
from multiprocessing import shared_memory
from multiprocessing.queues import Queue
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Final, NamedTuple, final

from blender.lib import gpuslot
from common import programs
from common.kinds import F32, U8, Ints, like
from common.paths import PYTHON, ROOT
from common.size import FILM, HEIGHT, WIDTH
from comp import film, render
from comp.engine import Engine, Frame
from tools import journal, stale as age

import cv2
import numpy as np

R: Final[str] = ROOT
D: Final[str] = R + "/out/plates"
LOG: Final[str] = R + "/shots/_log"
RAW: Final[str] = LOG + "/raw"  # all plates small, for tools/flashfix.py
N: Final[int] = film.END + 1
SMALL: Final[tuple[int, int]] = (192, 108)
SLOT: Final[int] = 3840 * 2160 * 20 + WIDTH * HEIGHT * 4
SEG: Final[list[tuple[int, int]]] = [
    (0, 551),
    (552, 1103),
    (1104, 1643),
    (1644, 2183),
    (2184, 2678),
    (2679, 3038),
    (3039, 3218),
]

def log(*parts: object) -> None:
    journal.write("finish.log", *parts)

# ---------------------------------------------------------------- which plates are out of date
CODE: Final[tuple[str, ...]] = (
    *("render", "film", "engine", "shaders", "options", "looks", "cues", "styles", "type", "script_text", "ghosts"),
    "finale_text",
)

@functools.cache
def _content(p: str) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()

def stamp(p: str) -> str:
    """a picture: time and size; a small file that is read along (tables, texts): what is in it"""
    try:
        s = os.stat(p)
        return _content(p) if p.endswith((".json", ".py", ".png")) else f"{s.st_mtime_ns}:{s.st_size}"
    except OSError:
        return ""

def code() -> str:
    parts = [f"{R}/comp/{n}.py" for n in CODE]
    parts += [f"{R}/blender/shots/{n}.py" for n in ("finale", "page", "page_draw", "pull")]
    size = b"" if WIDTH == 1920 else str(WIDTH).encode()
    return hashlib.md5(b"".join(Path(p).read_bytes() for p in parts) + size).hexdigest()[:12]

# the end shows a small picture of S07 and the lines of its script
PIC: Final[tuple[str, ...]] = (
    *(f"shots/S32/pic_{n}.png" for n in ("final", "ink", "clay", "wire")),
    "comp/filmed/S07.txt",
)
# what the lettering of a shot reads (comp/cues.py, comp/finale_text.py)
READ: Final[dict[str, tuple[str, ...]]] = {
    "S19": ("shots/S19/count.json",),
    "S20": ("shots/S20/count.json",),
    "S30": ("shots/S30/scale.json",),
    "S31": ("shots/S30/scale.json", *PIC),
    "S32": PIC,
}

def signature(f: int, sid: str, c: str) -> str:
    """everything plate f is made of: time and size of its files, and the finishing code"""
    d = f"{R}/shots/{sid}"
    e = f"{d}/{f:04d}.exr"
    st = f"{d}/st/{f:04d}.exr"
    ls = [e, f"{d}/fx/{f:04d}.exr", f"{d}/fxb/{f:04d}.exr", f"{d}/anchors.json", f"{d}/cam.json"]
    ls += [f"{R}/{x}" for x in READ.get(sid, ())]
    if os.path.exists(st) and os.path.getmtime(st) >= os.path.getmtime(e):
        ls.append(st)  # film.steady() leaves out one that is older than the render
    if sid == "S09":
        ls += [f"{d}/{k - 1:04d}.exr" for k in (797, 806, 811, 817, 823, 828)]  # comp/ghosts.py
    if 769 <= f <= 773:
        ls += [f"{d}/0768.exr", f"{d}/0774.exr"]  # film.solid()
    return hashlib.md5("|".join([c] + [p[len(R) :] + "=" + stamp(p) for p in ls]).encode()).hexdigest()[:16]

def index() -> dict[int, str]:
    """frame -> signature of its plate"""
    try:
        lines = Path(D + "/index.txt").read_text().splitlines()
    except OSError:
        return {}
    return {int(q[0]): q[1] for q in (line.split() for line in lines) if len(q) == 2}

def stale(frames: Collection[int] | None = None, force: bool = False) -> list[int]:
    c = code()
    known = index()
    out: list[int] = []
    for sid, a, b in film.SHOTS:
        for f in range(a, b + 1):
            if not os.path.exists(film.exr(f, sid)):
                continue  # not rendered yet: check() stops the whole run, single plates may go ahead
            if (frames is None or f in frames) and (
                force or known.get(f) != signature(f, sid, c) or not os.path.exists(f"{D}/{f:04d}.npz")
            ):
                out.append(f)
    return out

# ---------------------------------------------------------------- plates: readers -> shared memory -> the card -> files
class Plate(NamedTuple):
    """one frame as it is kept, the finished picture and the lettering apart"""

    x: U8  # the picture without lettering
    o: U8  # the lettering inside box
    y: U8  # the picture with the lettering under the grain, inside box
    box: Ints  # rows and columns with lettering: from, to, from, to
    p: U8  # x and the lettering, small
    q: U8

def _plate(f: int) -> Plate:
    with np.load(f"{D}/{f:04d}.npz") as z:
        return Plate(x=z["x"], o=z["o"], y=z["y"], box=z["box"], p=z["p"], q=z["q"])

class Packed(NamedTuple):
    """an array in a piece of shared memory"""

    at: int
    shape: tuple[int, ...]
    dtype: str

class Handed(NamedTuple):
    """a frame that a reader has put into the slot `name`"""

    f: int
    sid: str
    name: str
    arrays: tuple[Packed | None, Packed | None, Packed | None, Packed | None]  # rgb, matte, depth, overlay
    ok: bool

@functools.cache
def _slot(name: str) -> shared_memory.SharedMemory:
    return shared_memory.SharedMemory(name=name)

def _memory(name: str) -> memoryview:
    if (memory := _slot(name).buf) is None:
        raise BufferError(f"the slot {name} is closed")
    return memory

def _reader() -> None:
    _ = cv2.setNumThreads(2)
    with contextlib.suppress(OSError, AttributeError):  # below the finishers
        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)

def _read(f: int, name: str) -> Handed:
    """frame f, layered as the film shows it, into a slot"""
    q = render.load(f)
    memory = _memory(name)
    at = 0

    def pack(x: F32 | U8 | None) -> Packed | None:
        nonlocal at
        if x is None:
            return None
        there = Packed(at, x.shape, x.dtype.str)
        np.ndarray(x.shape, x.dtype, memory, at)[...] = x
        at += x.nbytes
        return there

    arrays = (pack(q.frame.rgb), pack(q.frame.matte), pack(q.frame.z), pack(q.overlay))
    return Handed(f, q.sid, name, arrays, q.ok)

def _unpack(q: Handed) -> render.Loaded:
    memory = _memory(q.name)

    def floats(t: Packed | None) -> F32 | None:
        return None if t is None else np.ndarray(t.shape, np.dtype(np.float32), memory, t.at)

    rgb, m, z, o = q.arrays
    if (picture := floats(rgb)) is None:
        raise ValueError(f"frame {q.f} came without a picture")
    # the lettering is needed when the slot is free again
    overlay = None if o is None else np.ndarray(o.shape, np.dtype(np.uint8), memory, o.at).copy()
    return render.Loaded(q.f, q.sid, Frame(picture, floats(m), floats(z)), overlay, q.ok)

def _make(e: Engine, q: render.Loaded) -> Plate:
    """picture without letters, letters, picture with letters under the grain"""
    p = render.look(q.f, q.sid)
    o = render.with_ghosts(e, q)  # as comp/render.py finish()
    x = np.array(e.process(q.frame, p, seed=q.f))
    box = np.zeros(4, "i4")
    y = oc = np.zeros((0, 0, 4), "u1")
    small = np.zeros((SMALL[1], SMALL[0], 4), "u1")
    if o is not None:
        small = like(cv2.resize(o, SMALL, interpolation=cv2.INTER_AREA), o)
        w = o.any(-1)
        r, c = np.flatnonzero(w.any(1)), np.flatnonzero(w.any(0))
        if len(r):
            box[:] = (r[0], r[-1] + 1, c[0], c[-1] + 1)
            s = np.s_[box[0] : box[1], box[2] : box[3]]
            y = np.array(e.process(q.frame, p, o, seed=q.f)[s])
            oc = o[s]
    return Plate(x=x, o=oc, y=y, box=box, p=like(cv2.resize(x, SMALL, interpolation=cv2.INTER_AREA), x), q=small)

def _save(f: int, q: Plate) -> None:
    p = f"{D}/{f:04d}"
    np.savez(p + ".part.npz", x=q.x, o=q.o, y=q.y, box=q.box, p=q.p, q=q.q)
    os.replace(p + ".part.npz", p + ".npz")

def _finisher(todo: Queue[Handed | None], done: Queue[int | None], free: Queue[str]) -> None:
    """one process with the card"""
    e = Engine(WIDTH, HEIGHT)
    ex = ThreadPoolExecutor(4)
    js: list[Future[None]] = []

    def save(f: int, q: Plate) -> None:
        _save(f, q)
        done.put(f)

    while (j := todo.get()) is not None:
        plate = _make(e, _unpack(j))
        free.put(j.name)
        for k in js:
            if k.done():
                k.result()
        js = [k for k in js if not k.done()]
        js.append(ex.submit(save, j.f, plate))
        while len([k for k in js if not k.done()]) > 12:
            time.sleep(0.01)
    for k in js:
        k.result()
    done.put(None)

@final
class Stopped(Exception):
    """a finisher broke off: nobody waits for it for ever"""

def plates(fs: list[int], jobs: int = 14, gl: int = 3) -> None:
    """work out the plates of these frames"""
    if not fs:
        return
    own = not gpuslot.held()
    gpuslot.take(need=6000)  # the finishers together are one job on the card: they wait for a place like everybody else
    os.makedirs(D, exist_ok=True)
    t = time.time()
    c = code()
    gl = min(gl, max(1, len(fs) // 12))
    jobs = min(jobs, max(2, len(fs)))
    x = mp.get_context("spawn")
    ss = [shared_memory.SharedMemory(create=True, size=SLOT) for _ in range(jobs + 3 * gl)]
    free: Queue[str] = x.Queue()
    for s in ss:
        free.put(s.name)
    todo: Queue[Handed | None] = x.Queue()
    done: Queue[int | None] = x.Queue()
    gs = [x.Process(target=_finisher, args=(todo, done, free), daemon=True) for _ in range(gl)]
    for g in gs:
        g.start()
    sig = {f: signature(f, film.shot_at(f)[0], c) for f in fs}
    bad: list[str] = []

    def get[T](q: Queue[T]) -> T:
        while True:
            try:
                return q.get(timeout=2)
            except queue.Empty:
                if dead := [g.exitcode for g in gs if g.exitcode not in (None, 0)]:
                    bad.append(f"a finisher ended with {dead}")
                    raise Stopped from None

    def note() -> None:
        n = k = 0
        with open(D + "/index.txt", "a") as file, contextlib.suppress(Stopped):
            while k < gl:
                if (f := get(done)) is None:
                    k += 1
                    continue
                _ = file.write(f"{f} {sig[f]}\n")
                file.flush()
                n += 1
                if n % 250 == 0:
                    log(f"plates {n}/{len(fs)}  {n / (time.time() - t):.1f} a second")

    def back(f: int, name: str, j: Future[Handed]) -> None:
        if error := j.exception():
            bad.append(f"{f} {error!r}"[:200])
            free.put(name)
            return
        todo.put(j.result())
        if not j.result().ok:
            bad.append(str(f))

    w = threading.Thread(target=note)
    w.start()
    with ProcessPoolExecutor(jobs, mp_context=x, initializer=_reader) as ex, contextlib.suppress(Stopped):
        for f in fs:
            name = get(free)
            ex.submit(_read, f, name).add_done_callback(functools.partial(back, f, name))
    for _ in gs:
        todo.put(None)
    w.join()
    for g in gs:
        g.join(5)
    for g in gs:
        if g.is_alive():
            g.terminate()
    for s in ss:
        s.close()
        s.unlink()
    with open(D + "/index.part", "w") as file:
        file.writelines(f"{k} {v}\n" for k, v in sorted(index().items()))
    os.replace(D + "/index.part", D + "/index.txt")
    if own:
        gpuslot.release()
    log(f"plates: {len(fs)} frames in {time.time() - t:.0f} s")
    if bad:
        log("plates: something is wrong with", bad[:8])
        sys.exit(1)

# ---------------------------------------------------------------- the film from the plates
def maker() -> Callable[[int], bytes]:
    """-> function(frame): the finished picture as bytes, plate + guard + lettering, as comp/render.py finish() makes
    it"""
    _ = cv2.setNumThreads(2)
    gains = render.guard()

    def make(f: int) -> bytes:
        z = _plate(f)
        s = np.s_[z.box[0] : z.box[1], z.box[2] : z.box[3]]
        if gains is None or not render.guarded(f, gains):
            x = z.x.copy()
            if z.box[1]:
                x[s] = z.y
            return x.tobytes()
        o: U8 | None = None
        if z.q.any() or z.box[1]:
            o = np.zeros((HEIGHT, WIDTH, 4), "u1")
            o[s] = z.o if z.box[1] else 0
        return render.calm(z.x, gains[f], o).tobytes()

    return make

def piece(a: int, b: int, out: str) -> int:
    """frames a..b with the guard on top -> the same encoder as comp/render.py"""
    make = maker()
    enc = subprocess.Popen(render.encoder(WIDTH, HEIGHT, out), stdin=subprocess.PIPE)
    if enc.stdin is None:
        raise BrokenPipeError("ffmpeg takes no pictures")
    ex = ThreadPoolExecutor(4)
    js: list[Future[bytes]] = []
    nx = a
    t = time.time()
    for _f in range(a, b + 1):
        while nx <= b and len(js) < 10:
            js.append(ex.submit(make, nx))
            nx += 1
        _ = enc.stdin.write(js.pop(0).result())
    enc.stdin.close()
    rc = enc.wait()
    log("SEG", out, b - a + 1, "frames", f"{time.time() - t:.0f}s", "rc", rc)
    return rc

def small() -> None:
    """all pictures and all lettering at 192 x 108, for tools/flashfix.py"""

    def one(f: int) -> tuple[U8, U8]:
        with np.load(f"{D}/{f:04d}.npz") as z:
            return z["p"], z["q"]

    with ThreadPoolExecutor(12) as ex:
        ls = list(ex.map(one, range(N)))
    os.makedirs(RAW, exist_ok=True)
    np.save(RAW + "/P.npy", np.stack([p for p, _ in ls]))
    np.save(RAW + "/O.npy", np.stack([q for _, q in ls]))

def _logged(module: str, args: list[str], name: str) -> int:
    """run a module of the project, its lines go to shots/_log/<name>.log"""
    with open(f"{LOG}/{name}.log", "w") as out:
        env = {**os.environ, "FILM": FILM}
        done = subprocess.run(
            [PYTHON, "-m", module, *args], check=False, cwd=R, stdout=out, stderr=subprocess.STDOUT, env=env
        )
    return done.returncode

def _lines(name: str) -> list[str]:
    return Path(f"{LOG}/{name}.log").read_text(encoding="utf-8", errors="replace").splitlines()

def guard(gentle: bool = False, reset: str = "") -> None:
    small()
    start = R + "/comp/guard.npz"
    _ = shutil.copy(start, R + "/cache/guard_before.npz")
    if gentle:
        g = np.ones_like(np.load(start)["G"])
        g[744:790] = np.load(R + "/comp/guard_start.npz")["G"][744:790]
        # S08: from the gentle solution, so that the boot does not change its colour in one frame
        start = R + "/cache/guard_start.npz"
        np.savez_compressed(start, G=g)
    r = _logged("tools.flashfix", ["--start", start, "--write", *(("--reset", reset) if reset else ())], "flashfix")
    ls = _lines("flashfix")
    log("guard:", *ls[-3:-1])
    if r or "written" not in ls[-1]:
        log("flashfix failed")
        log("\n".join(ls[-12:]))
        sys.exit(1)

def _pieces() -> None:
    """the film in seven processes -> out/video_master.mkv"""
    t = time.time()
    os.makedirs(R + "/out/seg", exist_ok=True)

    def one(i: int) -> int:
        a, b = SEG[i]
        return _logged("tools.finish", ["--piece", str(a), str(b), f"out/seg/{i:02d}.mkv"], f"comp_{i:02d}")

    with ThreadPoolExecutor(len(SEG)) as ex:
        r = list(ex.map(one, range(len(SEG))))
    if any(r):
        log("a piece failed", r)
        sys.exit(1)
    render.join(len(SEG))
    ask = [programs.ffprobe(), "-v", "error", "-count_packets", "-select_streams", "v"]
    ask += ["-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", R + "/out/video_master.mkv"]
    n = subprocess.run(ask, check=False, capture_output=True, text=True).stdout.strip()
    log(f"pieces and master, {n} frames, {time.time() - t:.0f} s")
    if n != str(N):
        log("frames are missing in the master")
        sys.exit(1)

def _tested() -> None:
    t = time.time()
    _ = _logged("tests.run", [], "tests")
    ls = _lines("tests")
    log(*(part for part in ls if "tests passed" in part), f"({time.time() - t:.0f} s)")
    if first := next((i for i, line in enumerate(ls) if line.startswith("✗")), None):
        for line in ls[first:]:
            log(line[:420])

def deliver(tests: bool = True) -> None:
    """the pieces, the encoded film, the tests"""
    _pieces()
    t = time.time()
    r = _logged("tools.deliver", ["--hd"], "deliver")
    log(f"encoded {FILM}, rc {r}, {time.time() - t:.0f} s")
    if r:
        sys.exit(1)
    if tests:
        _tested()

# shots with a particle layer; S25 before 2307: the layer is empty on purpose
WATER: Final[dict[str, range | None]] = {
    "S06": None,
    "S07": None,
    "S11": None,
    "S24": None,
    "S25": range(2307, 2319),
    "S26": None,
    "S27": None,
}

def complete() -> list[tuple[str, int, int]]:
    """shots of which every frame is there, with a particle layer that is not older"""
    ts = os.path.getmtime
    out: list[tuple[str, int, int]] = []
    for sid, a, b in film.SHOTS:
        es = [film.exr(f, sid) for f in range(a, b + 1)]
        if not all(os.path.exists(p) and os.path.getsize(p) > 5000 for p in es):
            continue
        d = f"{R}/shots/{sid}/fx"
        wet = (WATER[sid] or range(a, b + 1)) if sid in WATER else ()
        ls = [f for f in wet if os.path.exists(f"{d}/{f:04d}.exr")]
        if all(ts(f"{d}/{f:04d}.exr") >= ts(film.exr(f, sid)) for f in ls):
            out.append((sid, a, b))
    return out

def steady(shots: Collection[str], jobs: int) -> None:
    if not shots:
        return
    t = time.time()
    r = _logged("comp.steady", [*shots, "--jobs", str(jobs)], "steady")
    log("steady", *shots, f"rc {r}, {time.time() - t:.0f} s")
    if r:
        sys.exit(1)

def check() -> None:
    """no frame missing, no layer or steadied stone older than its frame (tools/stale.py)"""
    bad = age.problems()
    log("check", age.report(bad))
    if bad:
        sys.exit(1)

def _span(text: str) -> set[int]:
    a, b = text.split("-")
    return set(range(int(a), int(b) + 1))

def _numbers(text: str) -> set[int]:
    return {int(x) for x in text.split(",")}

@final
@dataclass(slots=True)
class Options:
    what: str = "all"
    frames: set[int] | None = None
    check: bool = False
    force: bool = False
    gentle: bool = False
    reset: str = ""
    no_tests: bool = False
    jobs: int = 0
    gl: int = 0
    piece: list[str] | None = None

def _options(args: list[str]) -> Options:
    parser = argparse.ArgumentParser(prog="film finish", description="compositing, encoding and tests")
    _ = parser.add_argument(
        "what",
        nargs="?",
        choices=("all", "plates", "film", "ahead"),
        default="all",
        help="plates: only the finished single frames; film: only what comes after them; ahead: plates of the shots "
        + "that are complete, while others still render",
    )
    frames = parser.add_mutually_exclusive_group()
    _ = frames.add_argument("--frames", type=_span, metavar="A-B", help="plates of these frames")
    _ = frames.add_argument("--only", type=_numbers, dest="frames", metavar="F,F", help="plates of these frames")
    _ = parser.add_argument("--check", action="store_true", help="only count the plates that are out of date")
    _ = parser.add_argument("--force", action="store_true", help="also the plates that are not out of date")
    _ = parser.add_argument("--gentle", action="store_true", help="start the flash guard from none, but for S08")
    _ = parser.add_argument("--reset", metavar="A-B,A-B", help="start it from none in these frames")
    _ = parser.add_argument("--no-tests", action="store_true")
    _ = parser.add_argument("--jobs", type=int, help="processes that read")
    _ = parser.add_argument("--gl", type=int, help="processes that finish on the graphics card")
    _ = parser.add_argument("--piece", nargs=3, metavar=("A", "B", "OUT"), help="only encode frames A to B")
    return parser.parse_args(args, Options())

def main(q: Options) -> int:
    programs.make_folders()
    journal.unicode_output()
    os.chdir(R)
    if q.piece:
        return piece(int(q.piece[0]), int(q.piece[1]), q.piece[2])
    t0 = time.time()
    if q.check:
        old = stale(q.frames, q.force)
        log(len(old), "plates out of date", old[:12])
        return 1 if old else 0
    if q.what == "ahead":
        ready = complete()
        log("complete:", *(s for s, _, _ in ready))
        steady([s for s, _, _ in ready if s in age.STONE], q.jobs or 5)
        old = stale({f for _, a, b in ready for f in range(a, b + 1)})
        log(len(old), "plates out of date")
        plates(old, q.jobs or 5, q.gl or 1)
    if q.what == "all":
        steady(age.STONE, 12)
        check()
    if q.what in ("all", "plates"):
        old = stale(q.frames, q.force)
        log(len(old), "plates out of date")
        plates(old, q.jobs or 14, q.gl or 3)
    if q.what in ("all", "film"):
        if old := stale():
            log(len(old), "plates are out of date, first", old[:5], ': run without "film"')
            return 1
        t = time.time()
        guard(q.gentle, q.reset)
        log(f"guard solved, {time.time() - t:.0f} s")
        deliver(not q.no_tests)
    log(f"finished in {(time.time() - t0) / 60:.1f} minutes")
    return 0

if __name__ == "__main__":
    sys.exit(main(_options(sys.argv[1:])))
