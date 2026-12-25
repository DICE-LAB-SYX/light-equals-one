from __future__ import annotations

import os
from typing import Final

# width of the picture: 1920, or FILM_W=3840 for 4K (film render --4k)
WIDTH: Final[int] = int(os.environ.get("FILM_W", "1920"))
HEIGHT: Final[int] = WIDTH * 9 // 16
# lengths in pixels are written down for a picture 1920 wide
ZOOM: Final[float] = WIDTH / 1920
PERCENT: Final[int] = round(100 * ZOOM)
NAME: Final[str] = "4k" if WIDTH == 3840 else f"{HEIGHT}p"
FILM: Final[str] = os.environ.get("FILM") or f"out/light-equals-one_{NAME}.mp4"

def odd(n: float) -> int:
    """The odd number next to n: the size of a window that has a middle."""
    return 2 * round((n - 1) / 2) + 1
