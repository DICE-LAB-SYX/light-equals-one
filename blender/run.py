from __future__ import annotations

from pathlib import Path
import runpy
import sys


def main() -> None:
    """Run a script of the project inside Blender: blender -b -P blender/run.py -- blender.shots.S07 [its arguments]."""
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "tools" / "bpylibs")]
    module = sys.argv.pop(sys.argv.index("--") + 1)
    _ = runpy.run_module(module, run_name="__main__", alter_sys=True)

main()
