from __future__ import annotations

import sys


def say(*parts: object) -> None:
    """Write one line to the standard output at once, so that a log shows how far a long render has come."""
    _ = sys.stdout.write(" ".join(map(str, parts)) + "\n")
    _ = sys.stdout.flush()
