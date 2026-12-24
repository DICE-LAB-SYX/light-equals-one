from __future__ import annotations

from typing import Final

# FILM_BIBLE.md, "Clock": 128 BPM at 24 frames per second
FPS: Final[int] = 24
FRAMES: Final[int] = 3219
BPM: Final[int] = 128
BEAT: Final[float] = 11.25
BAR: Final[int] = 45
OFFSET: Final[float] = 0.0625
RIFF: Final[tuple[int, int, int, int, int, int]] = (0, 8, 17, 22, 34, 39)  # beats 1, 1.75, 2.5, 3, 4, 4.5 of a bar

def bar(n: int, beat: float = 1.0) -> float:
    """film frame of a beat; bar 1 beat 1 is frame 24"""
    return 24 + BAR * (n - 1) + BEAT * (beat - 1)
