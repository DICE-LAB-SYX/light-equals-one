from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import sys
from typing import Final, final

from common.kinds import F32, F64, Floats
from common.say import say
from tools import journal

import librosa
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

# film time = audio time + OFF, so that bar 1 beat 1 is frame 24
OFF: Final[float] = 0.0625
FPS: Final[int] = 24
NF: Final[int] = 3219
RATE: Final[int] = 44100

def _load(folder: str, stem: str) -> F32:
    return librosa.load(f"{folder}/stems/{stem}.wav", sr=RATE, mono=True)[0]

def _between(x: Floats, a: float, b: float) -> F64:
    """only the tones from a to b Hz"""
    return sosfiltfilt(butter(4, [a, b], "bandpass", fs=RATE, output="sos"), x)

def envelope(x: Floats, smooth: float = 0.02) -> F64:
    """loudness for every film frame, 1 where it is loudest"""
    n = int(RATE * smooth)
    e = np.sqrt(np.convolve(x**2, np.ones(n) / n, "same"))
    t = (np.arange(NF) / FPS - OFF) * RATE
    i = np.clip(t.astype(int), 0, len(e) - 1)
    w = RATE // FPS
    r = np.array([e[k : k + w].max() if k >= 0 else 0 for k in np.where(t < 0, -1, i)])
    return r / (np.percentile(r, 99.5) + 1e-9)

def onsets(x: Floats, fr: int = 512, pct: float = 97.5, dist: float = 0.10) -> list[tuple[float, float]]:
    """(time in the film, strength) of every note that begins"""
    h = 128
    ss: F32 = np.log1p(80 * np.abs(librosa.stft(np.asarray(x), n_fft=fr * 2, hop_length=h)))
    f: F64 = np.maximum(0, np.diff(ss, axis=1, prepend=ss[:, :1])).sum(0)
    f /= f.max()
    p, _ = find_peaks(f, height=np.percentile(f, pct), distance=int(dist * RATE / h))
    return [(round(float(i * h / RATE + OFF), 3), round(float(f[i]), 3)) for i in p]

def _bar(t: float) -> str:
    """a moment of the film as bar.beat"""
    f = t * FPS
    b = (f - 24) / 45
    return f"{int(b) + 1}.{(b - int(b)) * 4 + 1:.2f}" if b >= 0 else "pre"

@final
@dataclass(slots=True)
class Options:
    folder: str = ""

def _options(args: list[str]) -> Options:
    parser = argparse.ArgumentParser(description="what the music does in every film frame, from its four stems")
    _ = parser.add_argument("folder", help="audio: reads audio/stems/*.wav, writes audio/drive.json")
    return parser.parse_args(args, Options())

def main(q: Options) -> None:
    journal.unicode_output()
    drums, bass, other, vocals = (_load(q.folder, n) for n in ("drums", "bass", "other", "vocals"))
    kick, snare = _between(drums, 35, 110), _between(drums, 180, 3000)
    loud = {
        "kick": envelope(kick),
        "snare": envelope(snare),
        "hat": envelope(_between(drums, 6000, 16000)),
        "bass": envelope(_between(bass, 30, 300)),
        "lead": envelope(other),
        "vox": envelope(vocals),
        "full": envelope(drums + bass + other + vocals),
    }
    notes = {
        "kick": onsets(kick, 1024, 97),
        "snare": onsets(snare, 512, 97.5),
        "lead": onsets(other, 1024, 97.5),
        "vox": onsets(vocals, 1024, 98),
    }
    out = {
        "fps": FPS,
        "offset": OFF,
        "bpm": 128,
        "frames": NF,
        "env": {k: np.round(np.clip(v, 0, 1.2), 3).tolist() for k, v in loud.items()},
        "onsets": notes,
    }
    with open(f"{q.folder}/drive.json", "w") as file:
        json.dump(out, file)
    for k in ("snare", "vox", "lead"):
        say(k, len(notes[k]), " ".join(_bar(t) for t, _ in notes[k])[:1700])
    say("kick n", len(notes["kick"]))
    say("bar ", *loud)
    for n in range(1, 72):
        a = 24 + 45 * (n - 1)
        say(f"{n:3d}", " ".join(f"{np.mean(v[a : a + 45]):.2f}" for v in loud.values()))

if __name__ == "__main__":
    main(_options(sys.argv[1:]))
