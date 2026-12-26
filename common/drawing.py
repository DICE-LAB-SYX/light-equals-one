from __future__ import annotations

from typing import TYPE_CHECKING

# skia-python has no types at all: the checker reads the part of skia that the film uses from skia_types.py, everything
# that runs is skia itself
if TYPE_CHECKING:
    from common import skia_types as skia
else:
    import skia

__all__ = ["skia"]
