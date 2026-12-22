from __future__ import annotations

import os
import shutil
import subprocess
from typing import Final

from common.paths import ROOT

MUSIC: Final[str] = os.environ.get("BGM") or ROOT + "/audio/bgm.m4a"
BLENDER_PYTHON: Final[str] = "3.13"
USUAL_PLACES: Final[tuple[str, ...]] = tuple(
    f"{drive}:/Program Files/Blender Foundation/Blender 5.3/blender.exe" for drive in "CD"
)
WORK_FOLDERS: Final[tuple[str, ...]] = (
    *("cache/look", "cache/prepared", "cache/s25", "cache/s27"),
    *("out/seg", "shots/_cache", "shots/_log/raw", "blender/shots/_cache"),
)

def blender() -> str:
    """Return blender.exe: the environment variable BLENDER, the PATH, then the usual folders."""
    for path in (os.environ.get("BLENDER"), shutil.which("blender"), *USUAL_PLACES):
        if path and os.path.exists(path):
            return path
    raise SystemExit("Blender 5.3 was not found: set BLENDER to the full path of blender.exe")

def inside_blender(module: str, *args: str) -> list[str]:
    """Return the command line that runs a script of the film inside Blender, module: blender.shots.S07."""
    start = [blender(), "-b", "--factory-startup", "--python-exit-code", "1", "--python", ROOT + "/blender/run.py"]
    return [*start, "--", module, *args]

def _tool(name: str) -> str:
    folder = os.environ.get("FFMPEG")
    path = f"{folder}/{name}.exe" if folder else shutil.which(name)
    if path and os.path.exists(path):
        return path
    raise SystemExit(f"{name} was not found: put it on PATH or set FFMPEG to its folder")

def ffmpeg() -> str:
    return _tool("ffmpeg")

def ffprobe() -> str:
    return _tool("ffprobe")

def free_memory() -> int:
    """Return the free memory of the graphics card in MB, 0 without an NVIDIA card."""
    ask = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    try:
        return int(subprocess.run(ask, check=True, capture_output=True, text=True).stdout.split()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return 0

def make_folders() -> None:
    """Create the folders that every step writes into: a fresh copy of the repository does not have them."""
    for folder in WORK_FOLDERS:
        os.makedirs(f"{ROOT}/{folder}", exist_ok=True)
