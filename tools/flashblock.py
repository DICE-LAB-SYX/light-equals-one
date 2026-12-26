from __future__ import annotations

from typing import Final

from common.kinds import F32, Bools, Floats, Ints, f32
from common.say import say
from tests import evidence

import cv2
import numpy as np

# sizes of a block in the 32 x 18 picture: across, down
type Size = tuple[int, int]
SIZES: Final[tuple[Size, ...]] = ((6, 3), (4, 4), (3, 6))

def turns(v: Floats, th: float = 0.10) -> Ints:
    """+1 and -1 where a swing of at least th becomes certain, frame by frame"""
    turn = np.zeros(v.shape, "i1")
    ext, d = v[0].copy(), np.zeros(v[0].shape, int)
    for i in range(1, len(v)):
        x = v[i]
        grow = ((d > 0) & (x > ext)) | ((d < 0) & (x < ext))
        ext[grow] = x[grow]
        t = (np.abs(x - ext) >= th) & (np.minimum(x, ext) < 0.80) & ~grow
        s = np.where(x > ext, 1, -1)
        turn[i] = np.where(t, s, 0)
        d = np.where(t, s, d)
        ext[t] = x[t]
    return turn

def lum() -> F32:
    """light of the encoded film, 18 x 32"""
    s = evidence.sight()
    c = evidence.linear(s.rgb.reshape(s.n, 18, 3, 32, 3, 3).mean((2, 4), dtype="f4"))
    return np.asarray(c @ evidence.LUMA, "f4")

def box(v: F32, size: Size) -> F32:
    return np.stack([f32(cv2.blur(f32(q), size, borderType=cv2.BORDER_REFLECT)) for q in v])

def count(t: Bools) -> Ints:
    """how many turns in the second that begins with a frame, for every place"""
    c = np.cumsum(np.concatenate([np.zeros((1, *t.shape[1:]), "i4"), t.astype("i4")]), 0)
    return c[24:] - c[:-24]

def report(v: F32) -> None:
    blocks = {str(size): turns(box(v, size)) != 0 for size in SIZES}
    blocks["screen"] = turns(v.mean((1, 2), keepdims=True)) != 0
    for name, t in blocks.items():
        m = count(t).max((1, 2))
        out: list[tuple[int, int]] = []
        for k in map(int, np.nonzero(m >= 7)[0]):
            if out and k - out[-1][1] <= 3:
                out[-1] = (out[-1][0], k)
            else:
                out.append((k, k))
        places = [(a, b, int(m[a : b + 1].max())) for a, b in out]
        say(name, "most turns in a second", m.max(), "more than three flashes at", places)

if __name__ == "__main__":
    report(lum())
