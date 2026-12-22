from collections.abc import Sequence
from typing import SupportsIndex

import numpy as np
from numpy.typing import NDArray

type _Cell = Sequence[SupportsIndex]

# the cheapest way through a grid of costs
class MCP:
    def __init__(
        self,
        costs: NDArray[np.number],
        offsets: Sequence[_Cell] | None = None,
        fully_connected: bool = True,
        sampling: Sequence[float] | None = None,
    ) -> None: ...

    # what it costs to reach each cell (inf: never), and by which of the offsets it was reached
    def find_costs(
        self,
        starts: Sequence[_Cell],
        ends: Sequence[_Cell] | None = None,
        find_all_ends: bool = True,
        max_coverage: float = 1.0,
        max_cumulative_cost: float | None = None,
        max_cost: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.int16]]: ...
    def traceback(self, end: _Cell) -> list[tuple[int, ...]]: ...

# the same with diagonal steps counted at their real length
class MCP_Geometric(MCP): ...
