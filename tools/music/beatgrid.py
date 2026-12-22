from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
from typing import Final, NamedTuple, final

from common.kinds import F32, F64
from common.say import say
from tools import journal

import librosa
import numpy as np
from scipy.signal import find_peaks

RATE: Final[int] = 44100
HOP: Final[int] = 128

class Bands(NamedTuple):
    """how much new sound begins at every moment, 0..1"""

    low: F64
    mid: F64
    high: F64

class Grid(NamedTuple):
    score: float
    bpm: float
    phase: float  # time of the first beat

def bands(path: str) -> tuple[Bands, F64]:
    """-> the three bands and the time of every reading"""
    y, _ = librosa.load(path, sr=RATE, mono=True)
    level: F32 = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP))
    f = librosa.fft_frequencies(sr=RATE, n_fft=1024)

    def flux(a: float, b: float) -> F64:
        ls = np.log1p(100 * level[(f >= a) & (f < b)])
        d: F64 = np.maximum(0, np.diff(ls, axis=1, prepend=ls[:, :1])).sum(0)
        return d / (d.max() + 1e-9)

    t = np.arange(int(level.shape[1])) * HOP / RATE
    return Bands(flux(20, 160), flux(160, 2500), flux(2500, 16000)), t

def fitted(full: F64, t: F64) -> Grid:
    """tempo and phase whose beats gather most of the onsets"""
    best = Grid(0.0, 0.0, 0.0)
    for bpm in np.arange(128.0, 130.5, 0.01):
        p = 60 / float(bpm)
        h, _ = np.histogram((t % p) / p, bins=100, range=(0, 1), weights=full)
        k = np.convolve(np.r_[h[-3:], h, h[:3]], np.ones(5), "valid")[1:101]
        if (score := float(k.max() / k.mean())) > best.score:
            best = Grid(score, float(bpm), int(k.argmax()) / 100 * p)
    return best

@final
@dataclass(slots=True)
class Options:
    music: str = ""
    out: str = ""

def _options(args: list[str]) -> Options:
    parser = argparse.ArgumentParser(description="tempo and first beat of the music, and where its accents are")
    _ = parser.add_argument("music")
    _ = parser.add_argument("out", help="audio/grid.npy: beats per minute, time of the first beat")
    return parser.parse_args(args, Options())

def main(q: Options) -> None:
    journal.unicode_output()
    b, t = bands(q.music)
    grid = fitted(b.low + b.mid + b.high, t)
    say(f"best comb score {grid.score:.3f} bpm {grid.bpm:.2f} phase {grid.phase:.4f}")
    p = 60 / grid.bpm
    beats = np.arange(grid.phase, t[-1], p)

    def at(x: F64, c: float, w: float = 0.035) -> float:
        m = (t >= c - w) & (t <= c + w)
        return float(x[m].max()) if m.any() else 0.0

    on_beat = np.array([[at(x, c) for x in b] for c in beats])
    for off in range(4):
        low, mid, high = on_beat[off::4].mean(0)
        say("downbeat offset", off, f"lo {low:.3f} mid {mid:.3f} hi {high:.3f}")
    np.save(q.out, np.array([grid.bpm, grid.phase]))
    # strongest onsets
    o = b.low * 1.2 + b.mid + 0.7 * b.high
    peaks, _ = find_peaks(o, height=np.percentile(o, 99.2), distance=int(0.12 * RATE / HOP))
    say("top accents (time, beat#, strength):")
    for i in sorted(sorted(peaks, key=lambda i: -o[i])[:70]):
        say(f"{t[i]:7.3f}  beat {((t[i] - grid.phase) / p):7.2f}  {o[i]:.2f}")

if __name__ == "__main__":
    main(_options(sys.argv[1:]))
