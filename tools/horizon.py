from __future__ import annotations

import os
from typing import Final

from common.paths import ROOT
from common.say import say

import OpenEXR
import numpy as np

# S20: three kilometres away, at the horizon, the floor is still paper when the sky above is already night, which leaves
# a bright line one pixel high. Beyond 1.2 km the ground takes the colour of the sky right above it
FRAMES: Final[tuple[int, ...]] = (1791, 1792, 1793)

def _repaired(path: str, new: str) -> tuple[int, int]:
    """write the repaired picture to `new` -> (how many columns were changed, parts of the file)"""
    picture = OpenEXR.File(path, separate_channels=True)
    ch: dict[str, OpenEXR.Channel] = {}
    for part in picture.parts:
        ch.update(part.channels)
    z = next(np.asarray(c.pixels) for n, c in ch.items() if n.endswith(("Depth.Z", "Depth.V")))
    far = (z > 1200) & (z < 1e9)
    n = 0
    s = max(1, z.shape[1] // 1920)
    for name, c in ch.items():
        if "Combined" not in name:
            continue
        b = np.array(c.pixels)
        for i in np.where(far.any(0))[0]:
            r = np.where(far[:, i])[0]
            t = r.min() - 3 * s
            if t > 0:
                b[r.min() - s : r.max() + 3 * s, i] = b[t, i]
                n += 1
        c.pixels = b
    if n:
        picture.write(new)
    return n, len(picture.parts)

def main() -> None:
    for f in FRAMES:
        p = ROOT + f"/shots/S20/{f}.exr"
        n, parts = _repaired(p, p + ".tmp")
        if n:
            os.replace(p + ".tmp", p)
        say(f, "values", n, "parts", parts, os.path.getsize(p))

if __name__ == "__main__":
    main()
