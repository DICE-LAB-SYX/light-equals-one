from collections.abc import Callable
from typing import overload

# the compiled function takes and gives what the written one does
@overload
def njit[F: Callable[..., object]](signature_or_function: F, /) -> F: ...
@overload
def njit[F: Callable[..., object]](
    signature_or_function: str | None = None,
    /,
    *,
    cache: bool = False,
    parallel: bool = False,
    fastmath: bool | set[str] = False,
    nogil: bool = False,
    boundscheck: bool | None = None,
    error_model: str = "python",
    inline: str = "never",
) -> Callable[[F], F]: ...

# a range whose steps may run at the same time inside njit(parallel=True)
prange = range

def get_num_threads() -> int: ...
def set_num_threads(n: int) -> None: ...
