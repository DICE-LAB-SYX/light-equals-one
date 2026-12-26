from __future__ import annotations

from typing import TYPE_CHECKING

# Warp's own types do not know its kernels (no v[0], no a[i, j], tid() cannot be unpacked): the checker reads the part
# of Warp that the film uses from warp_types.py, everything that runs is Warp itself
if TYPE_CHECKING:
    from common import warp_types as wp
else:
    import warp as wp

__all__ = ["wp"]
