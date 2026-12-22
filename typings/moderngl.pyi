from collections import deque
from collections.abc import Buffer as Buf, Iterator, Sequence
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Protocol, Self, overload

# moderngl brings types of its own, but they leave vertex_array() and everything that takes data open.
# program["name"] can be any of four things; to set a uniform, program["name"] = value does without knowing which.

type UniformValue = bool | int | float | Sequence[float] | Sequence[Sequence[float]]

class ConvertibleToShaderSource(Protocol):
    def to_shader_source(self) -> str | bytes: ...

POINTS: int
LINES: int
LINE_LOOP: int
LINE_STRIP: int
TRIANGLES: int
TRIANGLE_STRIP: int
TRIANGLE_FAN: int
LINES_ADJACENCY: int
LINE_STRIP_ADJACENCY: int
TRIANGLES_ADJACENCY: int
TRIANGLE_STRIP_ADJACENCY: int
PATCHES: int
NEAREST: int
LINEAR: int
NEAREST_MIPMAP_NEAREST: int
LINEAR_MIPMAP_NEAREST: int
NEAREST_MIPMAP_LINEAR: int
LINEAR_MIPMAP_LINEAR: int
NOTHING: int
BLEND: int
DEPTH_TEST: int
CULL_FACE: int
RASTERIZER_DISCARD: int
PROGRAM_POINT_SIZE: int
ZERO: int
ONE: int
SRC_COLOR: int
ONE_MINUS_SRC_COLOR: int
SRC_ALPHA: int
ONE_MINUS_SRC_ALPHA: int
DST_ALPHA: int
ONE_MINUS_DST_ALPHA: int
DST_COLOR: int
ONE_MINUS_DST_COLOR: int
FUNC_ADD: int
FUNC_SUBTRACT: int
FUNC_REVERSE_SUBTRACT: int
MIN: int
MAX: int
DEFAULT_BLENDING: int
ADDITIVE_BLENDING: int
PREMULTIPLIED_ALPHA: int
FIRST_VERTEX_CONVENTION: int
LAST_VERTEX_CONVENTION: int
VERTEX_ATTRIB_ARRAY_BARRIER_BIT: int
ELEMENT_ARRAY_BARRIER_BIT: int
UNIFORM_BARRIER_BIT: int
TEXTURE_FETCH_BARRIER_BIT: int
SHADER_IMAGE_ACCESS_BARRIER_BIT: int
COMMAND_BARRIER_BIT: int
PIXEL_BUFFER_BARRIER_BIT: int
TEXTURE_UPDATE_BARRIER_BIT: int
BUFFER_UPDATE_BARRIER_BIT: int
FRAMEBUFFER_BARRIER_BIT: int
TRANSFORM_FEEDBACK_BARRIER_BIT: int
ATOMIC_COUNTER_BARRIER_BIT: int
SHADER_STORAGE_BARRIER_BIT: int
ALL_BARRIER_BITS: int

class Attribute:
    location: int
    array_length: int
    dimension: int
    shape: int
    name: str
    extra: object

class Uniform:
    location: int
    dimension: int
    array_length: int
    name: str
    value: UniformValue
    handle: int
    extra: object

    def read(self) -> bytes: ...
    def write(self, data: Buf) -> None: ...

class UniformBlock:
    binding: int
    value: int
    name: str
    index: int
    size: int
    extra: object

class StorageBlock:
    binding: int
    value: int
    name: str
    index: int
    extra: object

class Varying:
    number: int
    name: str
    extra: object

class Error(Exception): ...
class InvalidObject: ...

class Buffer:
    size: int
    dynamic: bool
    ctx: Context
    extra: object
    glo: int
    label: str | None

    def write(self, data: Buf, offset: int = 0) -> None: ...
    def write_chunks(self, data: Buf, start: int, step: int, count: int) -> None: ...
    def read(self, size: int = -1, offset: int = 0) -> bytes: ...
    def read_into(self, buffer: Buf, size: int = -1, offset: int = 0, write_offset: int = 0) -> None: ...
    def read_chunks(self, chunk_size: int, start: int, step: int, count: int) -> bytes: ...
    def read_chunks_into(
        self, buffer: Buf, chunk_size: int, start: int, step: int, count: int, write_offset: int = 0
    ) -> None: ...
    def clear(self, size: int = -1, offset: int = 0, chunk: Buf | None = None) -> None: ...
    def bind_to_uniform_block(self, binding: int = 0, offset: int = 0, size: int = -1) -> None: ...
    def bind_to_storage_buffer(self, binding: int = 0, offset: int = 0, size: int = -1) -> None: ...
    def orphan(self, size: int = -1) -> None: ...
    def release(self) -> None: ...
    def bind(self, *attribs: str, layout: str | None = None) -> tuple[Buffer, str | None, *tuple[str, ...]]: ...
    def assign(self, index: int) -> tuple[Buffer, int]: ...

class ComputeShader:
    ctx: Context
    extra: object
    glo: int
    label: str | None

    def __getitem__(self, key: str) -> Uniform | UniformBlock | StorageBlock: ...
    def __setitem__(self, key: str, value: UniformValue) -> None: ...
    def __iter__(self) -> Iterator[str]: ...
    def run(self, group_x: int = 1, group_y: int = 1, group_z: int = 1) -> None: ...
    def run_indirect(self, buffer: Buffer, offset: int = 0) -> None: ...
    def get[D](self, key: str, default: D) -> Uniform | UniformBlock | StorageBlock | D: ...
    def release(self) -> None: ...

class ConditionalRender:
    extra: object

    def __enter__(self) -> Self: ...
    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None: ...

class Context:
    NOTHING: int
    BLEND: int
    DEPTH_TEST: int
    CULL_FACE: int
    RASTERIZER_DISCARD: int
    PROGRAM_POINT_SIZE: int
    POINTS: int
    LINES: int
    LINE_LOOP: int
    LINE_STRIP: int
    TRIANGLES: int
    TRIANGLE_STRIP: int
    TRIANGLE_FAN: int
    LINES_ADJACENCY: int
    LINE_STRIP_ADJACENCY: int
    TRIANGLES_ADJACENCY: int
    TRIANGLE_STRIP_ADJACENCY: int
    PATCHES: int
    NEAREST: int
    LINEAR: int
    NEAREST_MIPMAP_NEAREST: int
    LINEAR_MIPMAP_NEAREST: int
    NEAREST_MIPMAP_LINEAR: int
    LINEAR_MIPMAP_LINEAR: int
    ZERO: int
    ONE: int
    SRC_COLOR: int
    ONE_MINUS_SRC_COLOR: int
    SRC_ALPHA: int
    ONE_MINUS_SRC_ALPHA: int
    DST_ALPHA: int
    ONE_MINUS_DST_ALPHA: int
    DST_COLOR: int
    ONE_MINUS_DST_COLOR: int
    DEFAULT_BLENDING: int
    ADDITIVE_BLENDING: int
    PREMULTIPLIED_ALPHA: int
    FUNC_ADD: int
    FUNC_SUBTRACT: int
    FUNC_REVERSE_SUBTRACT: int
    MIN: int
    MAX: int
    FIRST_VERTEX_CONVENTION: int
    LAST_VERTEX_CONVENTION: int
    VERTEX_ATTRIB_ARRAY_BARRIER_BIT: int
    ELEMENT_ARRAY_BARRIER_BIT: int
    UNIFORM_BARRIER_BIT: int
    TEXTURE_FETCH_BARRIER_BIT: int
    SHADER_IMAGE_ACCESS_BARRIER_BIT: int
    COMMAND_BARRIER_BIT: int
    PIXEL_BUFFER_BARRIER_BIT: int
    TEXTURE_UPDATE_BARRIER_BIT: int
    BUFFER_UPDATE_BARRIER_BIT: int
    FRAMEBUFFER_BARRIER_BIT: int
    TRANSFORM_FEEDBACK_BARRIER_BIT: int
    ATOMIC_COUNTER_BARRIER_BIT: int
    SHADER_STORAGE_BARRIER_BIT: int
    ALL_BARRIER_BITS: int
    version_code: int
    gc_mode: str
    objects: deque[object]

    def gc(self) -> int: ...
    line_width: float
    point_size: float
    depth_func: str
    depth_clamp_range: tuple[float, float] | None
    blend_func: tuple[int, int]
    blend_equation: tuple[int, int]
    multisample: bool
    provoking_vertex: int
    polygon_offset: tuple[float, float]
    viewport: tuple[int, int, int, int]
    scissor: tuple[int, int, int, int] | None
    max_samples: int
    max_integer_samples: int
    max_texture_units: int
    max_label_length: int | None
    max_debug_message_length: int | None
    max_debug_group_stack_depth: int | None
    max_anisotropy: float
    default_texture_unit: int
    screen: Framebuffer
    wireframe: bool
    front_face: str
    cull_face: str
    patch_vertices: int
    error: str
    extensions: set[str]
    info: dict[str, str | int | float | tuple[int, ...] | tuple[float, ...]]
    includes: dict[str, str]
    extra: object
    fbo: Framebuffer
    supports_labels: bool
    supports_debug_scopes: bool

    def clear(
        self,
        red: float = 0.0,
        green: float = 0.0,
        blue: float = 0.0,
        alpha: float = 0.0,
        depth: float = 1.0,
        viewport: tuple[int, int] | tuple[int, int, int, int] | None = None,
        color: tuple[float, float, float, float] | None = None,
    ) -> None: ...
    def enable_only(self, flags: int) -> None: ...
    def enable(self, flags: int) -> None: ...
    def disable(self, flags: int) -> None: ...
    def enable_direct(self, enum: int) -> None: ...
    def disable_direct(self, enum: int) -> None: ...
    def finish(self) -> None: ...
    def copy_buffer(
        self, dst: Buffer, src: Buffer, size: int = -1, read_offset: int = 0, write_offset: int = 0
    ) -> None: ...
    def copy_framebuffer(self, dst: Framebuffer | Texture, src: Framebuffer) -> None: ...
    def detect_framebuffer(self, glo: int | None = None) -> Framebuffer: ...
    def memory_barrier(self, barriers: int | None = None, by_region: bool | None = False) -> None: ...
    def buffer(self, data: Buf | None = None, reserve: int = 0, dynamic: bool = False) -> Buffer: ...
    def external_buffer(self, glo: int, size: int) -> Buffer: ...
    def external_texture(
        self, glo: int, size: tuple[int, int], components: int, samples: int, dtype: str
    ) -> Texture: ...
    def texture(
        self,
        size: tuple[int, int],
        components: int,
        data: Buf | None = None,
        samples: int = 0,
        alignment: int = 1,
        dtype: str = "f1",
        internal_format: int | None = None,
    ) -> Texture: ...
    def texture_array(
        self,
        size: tuple[int, int, int],
        components: int,
        data: Buf | None = None,
        alignment: int = 1,
        dtype: str = "f1",
    ) -> TextureArray: ...
    def texture3d(
        self,
        size: tuple[int, int, int],
        components: int,
        data: Buf | None = None,
        alignment: int = 1,
        dtype: str = "f1",
    ) -> Texture3D: ...
    def texture_cube(
        self,
        size: tuple[int, int],
        components: int,
        data: Buf | None = None,
        alignment: int = 1,
        dtype: str = "f1",
        internal_format: int | None = None,
    ) -> TextureCube: ...
    def depth_texture(
        self, size: tuple[int, int], data: Buf | None = None, samples: int = 0, alignment: int = 4
    ) -> Texture: ...
    def depth_texture_cube(self, size: tuple[int, int], data: Buf | None = None, alignment: int = 4) -> TextureCube: ...
    @overload
    def vertex_array(
        self,
        program: Program,
        content: Sequence[tuple[Buffer, str | None, *tuple[str | int, ...]]],
        index_buffer: Buffer | None = None,
        index_element_size: int = 4,
        skip_errors: bool = False,
        mode: int | None = None,
    ) -> VertexArray: ...
    @overload
    def vertex_array(
        self,
        program: Program,
        buffer: Buffer,
        *attributes: str,
        index_buffer: Buffer | None = None,
        index_element_size: int = 4,
        mode: int | None = None,
    ) -> VertexArray: ...
    def simple_vertex_array(
        self,
        program: Program,
        buffer: Buffer,
        *attributes: str,
        index_buffer: Buffer | None = None,
        index_element_size: int = 4,
        mode: int | None = None,
    ) -> VertexArray: ...
    def program(
        self,
        vertex_shader: str | bytes | ConvertibleToShaderSource | None = None,
        fragment_shader: str | bytes | ConvertibleToShaderSource | None = None,
        geometry_shader: str | bytes | ConvertibleToShaderSource | None = None,
        tess_control_shader: str | bytes | ConvertibleToShaderSource | None = None,
        tess_evaluation_shader: str | bytes | ConvertibleToShaderSource | None = None,
        task_shader: str | bytes | ConvertibleToShaderSource | None = None,
        mesh_shader: str | bytes | ConvertibleToShaderSource | None = None,
        varyings: tuple[str, ...] = (),
        fragment_outputs: dict[str, int] | None = None,
        varyings_capture_mode: str = "interleaved",
    ) -> Program: ...
    def query(
        self, samples: bool = False, any_samples: bool = False, time: bool = False, primitives: bool = False
    ) -> Query: ...
    def scope(
        self,
        framebuffer: Framebuffer | None = None,
        enable_only: int | None = None,
        textures: tuple[tuple[Texture, int], ...] = (),
        uniform_buffers: tuple[tuple[Buffer, int], ...] = (),
        storage_buffers: tuple[tuple[Buffer, int], ...] = (),
        samplers: tuple[tuple[Sampler, int], ...] = (),
        enable: int | None = None,
    ) -> Scope: ...
    def simple_framebuffer(
        self, size: tuple[int, int], components: int = 4, samples: int = 0, dtype: str = "f1"
    ) -> Framebuffer: ...
    def framebuffer(
        self,
        color_attachments: Texture | Renderbuffer | Sequence[Texture | Renderbuffer] = (),
        depth_attachment: Texture | Renderbuffer | None = None,
    ) -> Framebuffer: ...
    def empty_framebuffer(
        self, size: tuple[int, int], layers: int | None = 0, samples: int | None = 0
    ) -> Framebuffer: ...
    def renderbuffer(
        self, size: tuple[int, int], components: int = 4, samples: int = 0, dtype: str = "f1"
    ) -> Renderbuffer: ...
    def depth_renderbuffer(self, size: tuple[int, int], samples: int = 0) -> Renderbuffer: ...
    def compute_shader(self, source: str | bytes | ConvertibleToShaderSource) -> ComputeShader: ...
    def sampler(
        self,
        repeat_x: bool = True,
        repeat_y: bool = True,
        repeat_z: bool = True,
        filter: tuple[int, int] | None = None,
        anisotropy: float = 1.0,
        compare_func: str = "?",
        border_color: tuple[float, float, float, float] | None = None,
        min_lod: float = -1000.0,
        max_lod: float = 1000.0,
        texture: Texture | None = None,
    ) -> Sampler: ...
    def clear_samplers(self, start: int = 0, end: int = -1) -> None: ...
    def core_profile_check(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None: ...
    def clear_errors(self) -> None: ...
    def debug_scope(
        self, label: str, group_id: int | None = None, source: str = "application"
    ) -> AbstractContextManager[None]: ...

def create_context(
    require: int | None = None, standalone: bool = False, share: bool = False, **settings: str | int | bool | None
) -> Context: ...
def create_standalone_context(
    require: int | None = None, share: bool = False, **settings: str | int | bool | None
) -> Context: ...
def init_context(loader: object = None) -> None: ...
def get_context() -> Context: ...

class Framebuffer:
    viewport: tuple[int, int, int, int]
    scissor: tuple[int, int, int, int]
    color_mask: tuple[bool, bool, bool, bool]
    depth_mask: bool
    width: int
    height: int
    size: tuple[int, int]
    samples: int
    bits: dict[str, str]
    color_attachments: tuple[Texture | Renderbuffer, ...]
    depth_attachment: Texture | Renderbuffer
    ctx: Context
    extra: object
    glo: int
    label: str | None

    def clear(
        self,
        red: float = 0.0,
        green: float = 0.0,
        blue: float = 0.0,
        alpha: float = 0.0,
        depth: float = 1.0,
        viewport: tuple[int, int] | tuple[int, int, int, int] | None = None,
        color: tuple[float, float, float, float] | None = None,
    ) -> None: ...
    def use(self) -> None: ...
    def read(
        self,
        viewport: tuple[int, int] | tuple[int, int, int, int] | None = None,
        components: int = 3,
        attachment: int = 0,
        alignment: int = 1,
        dtype: str = "f1",
        clamp: bool = False,
    ) -> bytes: ...
    def read_into(
        self,
        buffer: Buf,
        viewport: tuple[int, int] | tuple[int, int, int, int] | None = None,
        components: int = 3,
        attachment: int = 0,
        alignment: int = 1,
        dtype: str = "f1",
        write_offset: int = 0,
    ) -> None: ...
    def release(self) -> None: ...

class Program:
    def __getitem__(self, key: str) -> Uniform | UniformBlock | Attribute | Varying: ...
    def __setitem__(self, key: str, value: UniformValue) -> None: ...
    def __iter__(self) -> Iterator[str]: ...
    is_transform: bool
    geometry_input: int
    geometry_output: int
    geometry_vertices: int
    ctx: Context
    extra: object
    glo: int
    label: str | None

    def get[D](self, key: str, default: D) -> Uniform | UniformBlock | Attribute | Varying | D: ...
    def draw_mesh_tasks(self, first: int, count: int) -> None: ...
    def draw_mesh_tasks_indirect(
        self, buffer: Buffer, offset: int = 0, drawcount: int = 1, stride: int = 0
    ) -> None: ...
    def draw_mesh_tasks_indirect_count(
        self, buffer: Buffer, offset: int, drawcount_offset: int, maxdrawcount: int, stride: int = 0
    ) -> None: ...
    def release(self) -> None: ...

def detect_format(program: Program, attributes: Sequence[str], mode: str = "mgl") -> str: ...

class Query:
    crender: ConditionalRender | None
    samples: int
    primitives: int
    elapsed: int
    ctx: Context
    extra: object

    def __enter__(self) -> Self: ...
    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None: ...

class Renderbuffer:
    width: int
    height: int
    size: tuple[int, int]
    samples: int
    components: int
    depth: bool
    dtype: str
    ctx: Context
    extra: object
    glo: int
    label: str | None

    def release(self) -> None: ...

class Sampler:
    repeat_x: bool
    repeat_y: bool
    repeat_z: bool
    filter: tuple[int, int]
    compare_func: str
    anisotropy: float
    border_color: tuple[float, float, float, float]
    min_lod: float
    max_lod: float
    texture: Texture | None
    ctx: Context
    extra: object
    glo: int
    label: str | None

    def use(self, location: int = 0) -> None: ...
    def clear(self, location: int = 0) -> None: ...
    def release(self) -> None: ...
    def assign(self, index: int) -> tuple[Sampler, int]: ...

class Scope:
    def __enter__(self) -> Self: ...
    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None: ...
    ctx: Context
    extra: object

class Texture3D:
    repeat_x: bool
    repeat_y: bool
    repeat_z: bool
    filter: tuple[int, int]
    swizzle: str
    width: int
    height: int
    depth: int
    size: tuple[int, int, int]
    components: int
    dtype: str
    ctx: Context
    extra: object
    glo: int
    label: str | None

    def read(self, alignment: int = 1) -> bytes: ...
    def read_into(self, buffer: Buf, alignment: int = 1, write_offset: int = 0) -> None: ...
    def write(
        self,
        data: Buf,
        viewport: tuple[int, int, int] | tuple[int, int, int, int, int, int] | None = None,
        alignment: int = 1,
    ) -> None: ...
    def build_mipmaps(self, base: int = 0, max_level: int = 1000) -> None: ...
    def use(self, location: int = 0) -> None: ...
    def bind_to_image(
        self, unit: int, read: bool = True, write: bool = True, level: int = 0, format: int = 0
    ) -> None: ...
    def get_handle(self, resident: bool = True) -> int: ...
    def release(self) -> None: ...

class TextureArray:
    repeat_x: bool
    repeat_y: bool
    filter: tuple[int, int]
    swizzle: str
    anisotropy: float
    width: int
    height: int
    layers: int
    size: tuple[int, int, int]
    components: int
    dtype: str
    ctx: Context
    extra: object
    glo: int
    label: str | None

    def read(self, alignment: int = 1) -> bytes: ...
    def read_into(self, buffer: Buf, alignment: int = 1, write_offset: int = 0) -> None: ...
    def write(
        self,
        data: Buf,
        viewport: tuple[int, int, int] | tuple[int, int, int, int, int, int] | None = None,
        alignment: int = 1,
    ) -> None: ...
    def build_mipmaps(self, base: int = 0, max_level: int = 1000) -> None: ...
    def use(self, location: int = 0) -> None: ...
    def bind_to_image(
        self, unit: int, read: bool = True, write: bool = True, level: int = 0, format: int = 0
    ) -> None: ...
    def get_handle(self, resident: bool = True) -> int: ...
    def release(self) -> None: ...

class TextureCube:
    size: tuple[int, int]
    components: int
    dtype: str
    filter: tuple[int, int]
    swizzle: str
    compare_func: str
    anisotropy: float
    ctx: Context
    depth: bool
    extra: object
    glo: int
    label: str | None

    def read(self, face: int, alignment: int = 1) -> bytes: ...
    def read_into(self, buffer: Buf, face: int, alignment: int = 1, write_offset: int = 0) -> None: ...
    def write(
        self,
        face: int,
        data: Buf,
        viewport: tuple[int, int] | tuple[int, int, int, int] | None = None,
        alignment: int = 1,
    ) -> None: ...
    def build_mipmaps(self, base: int = 0, max_level: int = 1000) -> None: ...
    def use(self, location: int = 0) -> None: ...
    def bind_to_image(
        self, unit: int, read: bool = True, write: bool = True, level: int = 0, format: int = 0
    ) -> None: ...
    def get_handle(self, resident: bool = True) -> int: ...
    def release(self) -> None: ...

class Texture:
    repeat_x: bool
    repeat_y: bool
    filter: tuple[int, int]
    anisotropy: float
    swizzle: str
    compare_func: str
    width: int
    height: int
    size: tuple[int, int]
    components: int
    samples: int
    dtype: str
    depth: bool
    ctx: Context
    extra: object
    glo: int
    label: str | None

    def read(self, level: int = 0, alignment: int = 1) -> bytes: ...
    def read_into(self, buffer: Buf, level: int = 0, alignment: int = 1, write_offset: int = 0) -> None: ...
    def write(
        self,
        data: Buf,
        viewport: tuple[int, int] | tuple[int, int, int, int] | None = None,
        level: int = 0,
        alignment: int = 1,
    ) -> None: ...
    def build_mipmaps(self, base: int = 0, max_level: int = 1000) -> None: ...
    def use(self, location: int = 0) -> None: ...
    def bind_to_image(
        self, unit: int, read: bool = True, write: bool = True, level: int = 0, format: int = 0
    ) -> None: ...
    def get_handle(self, resident: bool = True) -> int: ...
    def release(self) -> None: ...

class VertexArray:
    scope: Scope | None
    mode: int
    program: Program
    index_buffer: Buffer
    index_element_size: int
    vertices: int
    instances: int
    ctx: Context
    extra: object
    glo: int
    label: str | None

    def render(self, mode: int | None = None, vertices: int = -1, first: int = 0, instances: int = -1) -> None: ...
    def render_indirect(self, buffer: Buffer, mode: int | None = None, count: int = -1, first: int = 0) -> None: ...
    def transform(
        self,
        buffer: Buffer | list[Buffer],
        mode: int | None = None,
        vertices: int = -1,
        first: int = 0,
        instances: int = -1,
        buffer_offset: int = 0,
    ) -> None: ...
    def bind(
        self,
        attribute: int,
        cls: str,
        buffer: Buffer,
        fmt: str,
        offset: int = 0,
        stride: int = 0,
        divisor: int = 0,
        normalize: bool = False,
    ) -> None: ...
    def release(self) -> None: ...
