from __future__ import annotations

from pathlib import Path
from typing import Final

ROOT: Final[str] = Path(__file__).resolve().parents[1].as_posix()
PYTHON: Final[str] = ROOT + "/.venv/Scripts/python.exe"
