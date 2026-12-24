from __future__ import annotations

import io
import sys
import time

from common.paths import ROOT
from common.say import say


def unicode_output() -> None:
    """The marks of the tests and the names of the notes are not in the code page of a Chinese console."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")

def write(name: str, *parts: object) -> None:
    """Say one line with the time of day, and keep it in shots/_log."""
    line = f"[{time.strftime('%H:%M:%S')}] " + " ".join(map(str, parts))
    say(line)
    with open(f"{ROOT}/shots/_log/{name}", "a", encoding="utf-8") as file:
        _ = file.write(line + "\n")
