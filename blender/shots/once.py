from __future__ import annotations

from collections.abc import Generator
import contextlib
import msvcrt
import os
from pathlib import Path
import time

from common.say import say


@contextlib.contextmanager
def once(path: str) -> Generator[None]:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = Path(path + ".lock").open("a+b")
    t = time.time()
    while True:
        try:
            _ = f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            break
        except OSError:
            time.sleep(0.5)
    if time.time() - t > 2:
        say(f"[cache] waited {time.time() - t:.0f}s for {os.path.basename(path)}")
    try:
        yield
    finally:
        _ = f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        f.close()
