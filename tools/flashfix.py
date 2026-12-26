from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import sys
from typing import Final, NamedTuple, final

from common.kinds import F32, F64, U8, f32
from common.paths import ROOT
from common.say import say
from tests import evidence
from tools import flashblock
from tools.flashblock import SIZES, Size, box, count

import cv2
import numpy as np

R: Final[str] = ROOT
N: Final[int] = 3219
# the gain in stops: how far down and up
LO: Final[float] = -1.35
HI: Final[float] = 0.80

def _ceiling() -> F64:
    """how far up the gain may go in each frame"""
    cap = np.full(N, 0.40)
    cap[2055:2170] = 0.70
    cap[738:792] = 0.18
    return cap

CAP: Final[F64] = _ceiling()
RAW: Final[str] = R + "/shots/_log/raw"

@final
@dataclass(frozen=True, slots=True)
class Pictures:
    """the finished frames at 192 x 108 without the guard, and the lettering that lies on them (tools/finish.py)"""

    p: U8
    o: U8
    resid: F32 | None  # what the encoder has added, all frames
    first: int  # film frame of p[0]

    def lum(self, d: F64, a: int, b: int) -> F32:
        """light of the pictures a..b-1 under the gain d, 18 x 32"""
        out = np.zeros((b - a, 18, 32), "f4")
        for f in range(a, b):
            x = self.p[f].astype("f4")
            o = self.o[f]
            if np.abs(d[f]).max() > 1e-4:
                gain = f32(cv2.resize(f32(2 ** (d[f] / 2.2)), (192, 108), interpolation=cv2.INTER_CUBIC))
                x = np.clip(x * gain[..., None], 0, 255)
            if o[..., 3].any():
                x = x * (1 - o[..., 3:].astype("f4") / 255) + o[..., :3]
            out[f - a] = evidence.linear(x.reshape(18, 6, 32, 6, 3).mean((1, 3))) @ evidence.LUMA
        if self.resid is not None:
            out += self.resid[a + self.first : b + self.first]
        return out

def _pictures(residual: bool, a: int = 0, b: int = N) -> Pictures:
    p, o = (np.load(f"{RAW}/{n}.npy", mmap_mode="r") for n in "PO")
    if len(p) != N:
        raise ValueError(f"{RAW}/P.npy holds {len(p)} frames instead of {N}")
    return Pictures(p[a:b], o[a:b], np.load(RAW + "/resid.npy", mmap_mode="r") if residual else None, a)

class End(NamedTuple):
    """the end of a swing"""

    frame: int
    value: float

def extremes(s: F32, th: float) -> list[End]:
    """the ends of all swings, counted exactly as flashblock.turns counts them"""
    ex = [End(0, float(s[0]))]
    d = 0
    for i in range(1, len(s)):
        x = float(s[i])
        e = ex[-1].value
        if (d > 0 and x > e) or (d < 0 and x < e):
            ex[-1] = End(i, x)
        elif abs(x - e) >= th and min(x, e) < 0.80:
            d = 1 if x > e else -1
            ex.append(End(i, x))
    return ex

@final
@dataclass(frozen=True, slots=True)
class Job:
    """frames a..b flash too often: find a gain for them"""

    a: int
    b: int
    d: F64  # the gain so far, all frames
    th: float
    residual: bool

class Solved(NamedTuple):
    a: int
    b: int
    steps: int
    worst: int  # turns in a second that are left
    d: F64  # the gain from a-3 to b+3

def _spot(y: int, x: int, size: Size) -> F64:
    """where the gain changes round block y, x"""
    w, h = size
    yy, xx = np.mgrid[0:18, 0:32]
    return 1.2 * np.exp(
        -(
            (yy - y + (0.5 if h % 2 == 0 else 0)) ** 2 / (2 * (h * 0.8) ** 2)
            + (xx - x + (0.5 if w % 2 == 0 else 0)) ** 2 / (2 * (w * 0.8) ** 2)
        )
    )

def solve(job: Job) -> Solved:
    th = job.th
    w0 = max(0, job.a - 300)
    w1 = min(N, job.b + 60)
    pictures = _pictures(job.residual, w0, w1)
    ds = job.d[w0:w1].copy()
    v = pictures.lum(ds, 0, w1 - w0)
    ss = {size: box(v, size) for size in SIZES}
    # how often the same swing has been made smaller already
    hist: dict[tuple[int, int, int], int] = {}
    it = worst = 0
    for it in range(1500):
        ms = {size: count(flashblock.turns(ss[size], th) != 0) for size in SIZES}
        size = max(SIZES, key=lambda size: ms[size].max())
        worst = int(ms[size].max())
        if worst <= 6:
            break
        f, y, x = (int(i) for i in np.unravel_index(ms[size].argmax(), ms[size].shape))
        s = ss[size][:, y, x]
        ex = extremes(s, th)
        js = [
            j
            for j in range(1, len(ex) - 2)
            if f - 3 <= ex[j].frame < f + 26
            and f - 3 <= ex[j + 1].frame < f + 26
            and ex[j + 1].frame - ex[j].frame < 24
        ]
        if not js:
            break
        seen = {j: hist.get((ex[j].frame, y // 2, x // 3), 0) for j in js}
        j = min(js, key=lambda j: abs(ex[j].value - ex[j + 1].value) * (1 + 0.12 * seen[j]))
        (p, u), (q, w) = ex[j], ex[j + 1]
        hist[(p, y // 2, x // 3)] = seen[j] + 1
        gap = abs(u - w) - (th - 0.010)
        lo, hi = min(u, w), max(u, w)
        up = min((0.45 if CAP[p + w0] > 0.3 else 0.2) * gap, 0.35 * lo)
        dl = float(np.log2((lo + up) / max(lo, 1e-3))) if up > 0 else 0.0
        dh = float(np.log2(max(hi - (gap - up), 0.3 * hi) / hi))
        sp = _spot(y, x, size)
        a0, b0 = ex[j - 1].frame + 1, ex[j + 2].frame
        for val, dv, start, end in ((u, dl if u < w else dh, a0, q), (w, dl if w < u else dh, p + 1, b0)):
            # the frames that belong to this end of the swing, the nearer their value the more
            for g in range(start, end):
                r = float(np.clip(1 - abs(s[g] - val) / max(abs(u - w), 0.05), 0, 1))
                if r > 0:
                    ds[g] = np.clip(ds[g] + dv * r * sp, np.minimum(ds[g], LO), np.maximum(ds[g], CAP[g + w0]))
        v[a0:b0] = pictures.lum(ds, a0, b0)
        for size in SIZES:
            ss[size][a0:b0] = box(v[a0:b0], size)
    return Solved(job.a, job.b, it, worst, ds[job.a - 3 - w0 : job.b + 4 - w0])

def clusters(v: F32, th: float) -> list[tuple[int, int]]:
    """runs of frames with more than three flashes in a second"""
    hot = np.zeros(N, bool)
    for size in SIZES:
        for f in np.nonzero(count(flashblock.turns(box(v, size), th) != 0).max((1, 2)) > 6)[0]:
            hot[f : f + 24] = True
    out: list[tuple[int, int]] = []
    for f in map(int, np.nonzero(hot)[0]):
        if out and f - out[-1][1] <= 70:
            out[-1] = (out[-1][0], f)
        else:
            out.append((f, f))
    return out

@final
@dataclass(slots=True)
class Options:
    th: float = 0.092
    start: str = ""
    reset: str = ""
    residual: bool = False
    write: bool = False

def _options(args: list[str]) -> Options:
    parser = argparse.ArgumentParser(description="find the smallest slow gain that leaves no place flashing")
    _ = parser.add_argument("--th", type=float, help="a swing that counts, in light")
    _ = parser.add_argument("--start", metavar="FILE", help="begin with this gain (guard.npz)")
    _ = parser.add_argument("--reset", metavar="A-B,A-B", help="but with none in these frames")
    _ = parser.add_argument("--residual", action="store_true", help="add what the encoder does (raw/resid.npy)")
    _ = parser.add_argument("--write", action="store_true", help="into comp/guard.npz")
    return parser.parse_args(args, Options())

def _begin(q: Options) -> F64:
    d = np.zeros((N, 18, 32))
    if q.start:
        d = np.clip(np.log2(np.maximum(np.load(q.start)["G"].astype("f8"), 0.05)), LO, HI)
    d = np.minimum(d, CAP[:, None, None])
    for span in q.reset.split(","):
        if span:
            a, b = map(int, span.split("-"))
            d[a : b + 1] = 0
    return d

def main(q: Options) -> None:
    pictures = _pictures(q.residual)
    d = _begin(q)
    steps = (0.10, 0.096, 0.104, 0.093) if q.residual else (q.th, 0.10, 0.096, 0.104)
    clean = 0
    for run in range(16):  # the count is not monotone in the threshold: the film has to pass at several
        th = steps[run % 4]
        cl = clusters(pictures.lum(d, 0, N), th)
        say("run", run, "threshold", th, "clusters", cl)
        clean = 0 if cl else clean + 1
        if clean == 4:
            break
        if not cl:
            continue
        with ProcessPoolExecutor(min(len(cl), 12)) as ex:
            for a, b, it, k, piece in ex.map(solve, [Job(a, b, d, th, q.residual) for a, b in cl]):
                say(" ", a, b, "steps", it, "worst", k)
                d[a - 3 : b + 4] = piece
    flashblock.report(pictures.lum(d, 0, N))
    w = np.abs(d).max((1, 2))
    touched = int((w > 0.02).sum())
    say("frames touched", touched, "gain", round(float(2 ** d.min()), 2), round(float(2 ** d.max()), 2))
    gain = (2**d).astype("f2")
    np.savez_compressed(R + "/shots/_log/guard_new.npz", G=gain)
    if q.write:
        np.savez_compressed(R + "/comp/guard.npz", G=gain)
        say("written")

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main(_options(sys.argv[1:]))
