from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
import importlib
import importlib.util
import os
import sys
import threading
import time
import traceback
from typing import TYPE_CHECKING, Final, Protocol, cast, final

from blender.lib import gpuslot
from common.paths import ROOT
from common.say import say

if TYPE_CHECKING:
    from importlib.machinery import ModuleSpec
    from types import ModuleType

R: Final[str] = ROOT
SHOTS: Final[str] = os.environ.get("SHOTS_OUT") or R + "/shots"  # SHOTS_OUT: see shot.py

@final
@dataclass(slots=True, frozen=True)
class Layer:
    """what is drawn beside a shot: module in fx/, its command line, folders it fills, frames it has something to say
    about"""

    module: str
    argv: tuple[str, ...]
    folders: tuple[str, ...]
    first: int
    last: int

# only layers that were compared with the script alone; the other shots need their script after the render
TABLE: Final[dict[str, Layer]] = {
    "S06": Layer("s06", ("spray",), ("fx",), 384, 473),
    "S07": Layer("s07", (), ("fx", "fxb"), 474, 743),
    "S11d_split": Layer("s11", ("spray", "D"), ("fx",), 980, 1013),
    "S26": Layer("s25", ("spray",), ("fx",), 2319, 2363),
    "S27g_wall": Layer("engrave", (), ("fx",), 2476, 2487),
    "S27k_calm": Layer("s27", ("spray", "K"), ("fx",), 2488, 2498),
}

class _Script(Protocol):
    def main(self, argv: list[str]) -> None: ...

@final
@dataclass(slots=True)
class _Beside:
    """the second thread of this process, and what the two tell each other"""

    thread: threading.Thread | None = None
    there: dict[int, threading.Event] = field(default_factory=dict)
    broken: list[BaseException] = field(default_factory=list)

_NOW: Final[_Beside] = _Beside()

def stale(script: str, sid: str, frames: Sequence[int], coming: Collection[int] = ()) -> list[int]:
    """frames of this script whose layer is missing or older than the frame; coming: frames that will be rendered now"""
    if (layer := TABLE.get(script)) is None:
        return []

    def made(path: str) -> float:
        return os.path.getmtime(path) if os.path.exists(path) else 0.0

    def old(f: int) -> bool:
        if not (e := made(f"{SHOTS}/{sid}/{f:04d}.exr")):
            return False
        return any(made(f"{SHOTS}/{sid}/{d}/{f:04d}.exr") < e for d in layer.folders)

    q = set(coming)
    return [f for f in frames if layer.first <= f <= layer.last and (f in q or old(f))]

@final
class _Own:
    """warp and cv2 out of .venv, without the rest of it (its numpy is built for another Python)"""

    def __init__(self) -> None:
        self.names: set[str] = {"warp", "cv2"}

    def find_spec(
        self, name: str, path: Sequence[str] | None = None, _target: ModuleType | None = None
    ) -> ModuleSpec | None:
        if path is not None or name not in self.names:
            return None
        self.names.discard(name)  # once: cv2 looks for itself a second time
        d = f"{R}/.venv/Lib/site-packages/{name}"
        return importlib.util.spec_from_file_location(name, d + "/__init__.py", submodule_search_locations=[d])

def _wait(f: int) -> None:
    if e := _NOW.there.get(f):
        _ = e.wait()

def _run(module: str, argv: list[str]) -> None:
    while not (gpuslot.held() or os.environ.get("GPU_FREE")):
        time.sleep(0.05)  # the place on the card is taken right before the first picture
    try:
        t = time.time()
        sys.meta_path.insert(0, _Own())
        from fx import gate

        gate.WATCH.wait = _wait
        m = cast(_Script, cast(object, importlib.import_module(f"fx.{module}")))
        import cv2

        cv2.setNumThreads(4)
        m.main(argv)
        say("LAYER done", module, *argv[:2], f"{time.time() - t:.0f}s")
    except BaseException as e:
        _NOW.broken.append(e)
        traceback.print_exc()
        say("LAYER failed", module, repr(e)[:200])

def start(script: str, sid: str, frames: Sequence[int], todo: Collection[int], out: str | None = None) -> None:
    """frames: all film frames this process is asked for; todo: those that it will render now. out: another folder for
    the layer (tests)"""
    if os.environ.get("LAYERS") == "0" or (layer := TABLE.get(script)) is None:
        return
    fs = [f for f in todo if layer.first <= f <= layer.last] if out else stale(script, sid, frames, todo)
    if not fs:
        return
    if not out and os.environ.get("SHOTS_OUT"):
        os.environ["LAYER_FRAMES"] = f"{SHOTS}/{sid}"
        out = f"{SHOTS}/{sid}" + ("" if layer.folders[1:] else "/" + layer.folders[0])
    _NOW.there.clear()
    for f in fs:
        e = _NOW.there[f] = threading.Event()
        if f not in todo:
            e.set()
    argv = [*layer.argv, "--only", ",".join(map(str, fs)), *(["--out", out] if out else [])]
    if not todo:
        gpuslot.take(need=6000)  # only the layer is missing
    say("LAYER", layer.module, *argv[:1], len(fs), "frames beside the render")
    _NOW.thread = threading.Thread(target=_run, args=(layer.module, argv), daemon=True, name="layer")
    _NOW.thread.start()

def done(f: int) -> None:
    """called by opus_lib.render_frames when frame f is on the disk"""
    if e := _NOW.there.get(f):
        e.set()

def finish() -> None:
    """after the last picture: wait for the last layers; an error in there is an error of this process (the queue
    starts it again: only what is missing is made)"""
    if not _NOW.thread:
        return
    t = time.time()
    _NOW.thread.join()
    _NOW.thread = None
    say(f"LAYER waited {time.time() - t:.1f}s after the last picture")
    if _NOW.broken:
        raise RuntimeError(f"particle layer: {_NOW.broken[0]!r}")
