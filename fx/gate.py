from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from typing import Final, final

from common.paths import ROOT

R: Final[str] = ROOT
# LAYER_FRAMES=folder: frames of a test instead of the final ones
TRIAL: Final[str] = os.environ.get("LAYER_FRAMES", "")

@final
@dataclass(slots=True)
class Watch:
    """wait(f) returns when frame f stands on the disk; set while a layer is made beside the render that it belongs to
    (blender/lib/layers.py)"""

    wait: Callable[[int], None] | None = None

WATCH: Final[Watch] = Watch()

def frame(sid: str, f: int) -> str:
    """path of the rendered frame f of shot sid; returns when it is complete"""
    p = f"{TRIAL or R + '/shots/' + sid}/{f:04d}.exr"
    if WATCH.wait:
        WATCH.wait(int(f))
    return p

def target(path: str) -> str:
    """asked before a layer is written: one that was made from the frames of a test never lands among the layers of
    the film"""
    if TRIAL and os.path.abspath(path).replace("\\", "/").lower().startswith((R + "/shots/s").lower()):
        raise RuntimeError(f"layer of a test (LAYER_FRAMES={TRIAL}) must not be written to {path}: give --out")
    return path
