from __future__ import annotations

import atexit
import contextlib
import os
from pathlib import Path
import subprocess
import time
from typing import TYPE_CHECKING, BinaryIO, Final

from common.paths import ROOT
from common.say import say

if TYPE_CHECKING:
    import bpy

_held: BinaryIO | None = None
D: Final[str] = ROOT + "/shots/_log/gpu"

def held() -> bool:
    """has this process a place on the card?"""
    return _held is not None

def free_mb() -> int:
    try:
        return int(
            subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            ).stdout.split()[0]
        )
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 99999

def take(need: int = 14000) -> None:
    """need: MB that must be free on the card before a new job may start (a cathedral with her takes 9 to 10 GB, the
    rest stays as headroom)"""
    global _held
    if _held or os.environ.get("GPU_FREE"):
        return
    import ctypes
    import msvcrt

    n = int(os.environ.get("GPU_SLOTS", "2"))
    need = int(os.environ.get("GPU_NEED", need))
    # GPU_OWN=1 (tools/render_film.py): looks more often, so it gets the next free place
    own = os.environ.get("GPU_OWN")
    with contextlib.suppress(OSError, AttributeError):
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    os.makedirs(D, exist_ok=True)
    t = time.time()
    said = False
    while True:
        # GPU_OWN starts with the upper places, so that the lowest one is left to tests as long as possible
        for i in reversed(range(n)) if own else range(n):
            f = Path(f"{D}/{i}.lock").open("a+b")
            _ = f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                f.close()
                continue
            if free_mb() >= need:
                _held = f
                _ = atexit.register(release)
                if time.time() - t > 2:
                    say(f"GPU place {i} after {time.time() - t:.0f}s")
                time.sleep(0.5)
                return
            _ = f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            f.close()
            break
        if not said and time.time() - t > 3:
            said = True
            say("GPU: waiting for a free place")
        time.sleep(0.25 if own else 1.5)

def release() -> None:
    global _held
    if not _held:
        return
    import msvcrt

    with contextlib.suppress(OSError, ValueError):
        _ = _held.seek(0)
        msvcrt.locking(_held.fileno(), msvcrt.LK_UNLCK, 1)
        _held.close()
    _held = None

def hook() -> None:
    import bpy

    if any(getattr(h, "__name__", "") == "_gpu_place" for h in bpy.app.handlers.render_init):
        return

    @bpy.app.handlers.persistent
    def _gpu_place(*_a: bpy.types.Scene | None) -> None:
        take()

    bpy.app.handlers.render_init.append(_gpu_place)
