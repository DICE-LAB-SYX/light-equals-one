from __future__ import annotations

from collections.abc import Sequence


def opt[T: (int, float, str)](args: Sequence[str], key: str, default: T) -> T:
    """The word behind `key` on a command line, as the type of the default."""
    return type(default)(args[args.index(key) + 1]) if key in args else default
