from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    import moderngl

type Attributes = Sequence[tuple[moderngl.Buffer | str, ...]]

# what moderngl leaves open in its own types
class _Context(Protocol):
    def vertex_array(
        self, program: moderngl.Program, content: Attributes, index_buffer: moderngl.Buffer | None = None
    ) -> moderngl.VertexArray: ...

def vertex_array(
    c: moderngl.Context, program: moderngl.Program, content: Attributes, index: moderngl.Buffer | None = None
) -> moderngl.VertexArray:
    return cast(_Context, cast(object, c)).vertex_array(program, content, index)

def enter(c: moderngl.Context) -> None:
    """Make this context the current one."""
    _ = cast(AbstractContextManager[object], cast(object, c)).__enter__()

def pixel(t: moderngl.Texture) -> tuple[float, float]:
    """Width and height of one pixel, as part of the texture."""
    return 1 / t.width, 1 / t.height
