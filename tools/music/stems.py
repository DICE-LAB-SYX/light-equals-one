from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Final, final

from common.say import say

import numpy as np
import soundfile

MODEL: Final[str] = "htdemucs_ft"
CUDA: Final[str] = "https://download.pytorch.org/whl/cu128"
STEMS: Final[tuple[str, ...]] = ("drums", "bass", "other", "vocals")

@final
@dataclass(slots=True)
class Options:
    music: str = ""
    out: str = ""
    device: str = "cuda"

def _options(args: list[str]) -> Options:
    parser = argparse.ArgumentParser(description="take the music apart into drums, bass, vocals and the rest")
    _ = parser.add_argument("music", help="a .wav")
    _ = parser.add_argument("out", help="folder for the four .wav, audio/stems")
    _ = parser.add_argument("--device", help="cpu without an NVIDIA card")
    return parser.parse_args(args, Options())

def main(q: Options) -> int:
    if (uvx := shutil.which("uvx")) is None:
        raise SystemExit("uvx was not found: https://docs.astral.sh/uv/")
    os.makedirs(q.out, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        # demucs stays outside of the project: it brings a PyTorch of its own, and forgets to say what it needs besides
        ask = [uvx, "--with", "numpy", "--with", "soundfile", *(("--index", CUDA) if q.device == "cuda" else ())]
        ask += ["demucs", "-n", MODEL, "-d", q.device, "--shifts", "2", "--overlap", "0.25", "--clip-mode", "clamp"]
        if rc := subprocess.run([*ask, "-o", work, "--filename", "{stem}.{ext}", q.music], check=False).returncode:
            return rc
        for stem in STEMS:
            path = f"{q.out}/{stem}.wav"
            _ = shutil.move(f"{work}/{MODEL}/{stem}.wav", path)
            sound, _ = soundfile.read(path, dtype="float32")
            say(stem, float(np.abs(sound).max()))
    return 0

if __name__ == "__main__":
    sys.exit(main(_options(sys.argv[1:])))
