from __future__ import annotations

import os
import sys
from typing import Final, NamedTuple

from common.say import say
from comp import film

# frames that need a water layer; S25 before 2307 has an empty one on purpose, its wave is a plate
WATER: Final[dict[str, range]] = {
    "S06": range(384, 474),
    "S07": range(474, 744),
    "S11": range(924, 1014),
    "S24": range(2083, 2137),
    "S25": range(2307, 2319),
    "S26": range(2319, 2364),
    "S27": range(2465, 2499),
}
STONE: Final[tuple[str, ...]] = ("S07", "S08", "S15", "S16", "S20", "S21", "S22", "S23")

class Problem(NamedTuple):
    shot: str
    what: str
    frame: int

def age(path: str) -> float:
    """time of the last change, 0 for a file that is not there"""
    return os.path.getmtime(path) if os.path.exists(path) else 0.0

def problems() -> list[Problem]:
    """frames that are missing, water that is missing or older than its frame, stone that was steadied before its
    frame was rendered"""
    bad: list[Problem] = []
    for shot, first, last in film.SHOTS:
        for f in range(first, last + 1):
            frame = film.exr(f, shot)
            if not os.path.exists(frame) or os.path.getsize(frame) < 5000:
                bad.append(Problem(shot, "frame", f))
                continue
            folder = os.path.dirname(frame)
            if f in WATER.get(shot, ()) and age(f"{folder}/fx/{f:04d}.exr") < age(frame):
                bad.append(Problem(shot, "water", f))
            steady = f"{folder}/st/{f:04d}.exr"
            if shot in STONE and os.path.exists(steady) and age(steady) < age(frame):
                bad.append(Problem(shot, "steady", f))
    return bad

def report(bad: list[Problem]) -> str:
    return f"{len(bad)} problems, first {[tuple(q) for q in bad[:12]]}" if bad else "ok"

def main() -> int:
    bad = problems()
    say("CHECK", report(bad))
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main())
