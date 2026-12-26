from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Literal, Protocol, cast

if TYPE_CHECKING:
    from .kinds import Bools, Floats, Ints

    import bpy
    from mathutils import Vector

type Struct = bpy.types.bpy_struct[object]
type Setting = float | str | bool | Sequence[float] | bpy.types.ID | None
type Kind = Literal[
    "FLOAT", "INT", "BOOLEAN", "FLOAT_VECTOR", "FLOAT_COLOR", "BYTE_COLOR", "QUATERNION", "FLOAT2", "INT8"
]
type Domain = Literal["POINT", "EDGE", "FACE", "CORNER", "CURVE", "INSTANCE"]
type ModifierKind = Literal[
    "ARMATURE",
    "BEVEL",
    "BOOLEAN",
    "CORRECTIVE_SMOOTH",
    "DISPLACE",
    "MASK",
    "MESH_CACHE",
    "MIRROR",
    "NODES",
    "REMESH",
    "SCREW",
    "SHRINKWRAP",
    "SIMPLE_DEFORM",
    "SMOOTH",
    "SOLIDIFY",
    "SUBSURF",
    "WAVE",
    "WIREFRAME",
]
type Lamp = bpy.types.AreaLight | bpy.types.SunLight | bpy.types.SpotLight | bpy.types.PointLight

class _Valued(Protocol):
    default_value: Setting

class _Rooted[T](Protocol):
    @property
    def node_tree(self) -> T | None: ...

class Element(Protocol):
    value: float
    vector: Sequence[float]
    color: Sequence[float]

class _Elements(Protocol):
    def foreach_get(self, attr: str, seq: Floats | Ints | Bools) -> None: ...
    def foreach_set(self, attr: str, seq: Floats | Ints | Bools | Sequence[float]) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> Element: ...
    def __iter__(self) -> Iterator[Element]: ...

class _Many(Protocol):
    def foreach_get(self, attr: str, seq: Floats | Ints | Bools) -> None: ...
    def foreach_set(self, attr: str, seq: Floats | Ints | Bools | Sequence[float]) -> None: ...

class Layer(Protocol):
    name: str
    domain: str
    data_type: str
    data: _Elements

class CyclesScene(Protocol):
    device: str
    samples: int
    seed: int
    use_animated_seed: bool
    use_adaptive_sampling: bool
    adaptive_threshold: float
    adaptive_min_samples: int
    use_denoising: bool
    denoiser: str
    denoising_input_passes: str
    denoising_prefilter: str
    denoising_quality: str
    denoising_use_gpu: bool
    max_bounces: int
    diffuse_bounces: int
    glossy_bounces: int
    transmission_bounces: int
    transparent_max_bounces: int
    volume_bounces: int
    sample_clamp_direct: float
    sample_clamp_indirect: float
    caustics_reflective: bool
    caustics_refractive: bool
    film_exposure: float
    pixel_filter_type: str
    filter_width: float
    volume_step_rate: float
    volume_max_steps: int
    volume_biased: bool
    volume_preview_step_rate: float
    use_light_tree: bool
    light_sampling_threshold: float

class CyclesMaterial(Protocol):
    emission_sampling: str
    use_transparent_shadow: bool
    use_bump_map_correction: bool
    volume_sampling: str
    volume_interpolation: str
    homogeneous_volume: bool
    volume_step_rate: float

class CyclesObject(Protocol):
    use_motion_blur: bool
    use_deform_motion: bool
    motion_steps: int
    use_camera_cull: bool
    use_distance_cull: bool
    shadow_terminator_offset: float
    shadow_terminator_geometry_offset: float
    is_shadow_catcher: bool
    is_caustics_caster: bool
    is_caustics_receiver: bool

class CyclesWorld(Protocol):
    sampling_method: str
    sample_map_resolution: int
    max_bounces: int
    is_caustics_light: bool
    volume_sampling: str
    homogeneous_volume: bool
    volume_step_size: float

class _Card(Protocol):
    type: str
    use: bool

class CyclesPreferences(Protocol):
    compute_device_type: str
    devices: Sequence[_Card]

    def get_devices(self) -> None: ...

class Animated(Protocol):
    """What can carry keys: an object, a material, the nodes of a world, a scene."""

    @property
    def animation_data(self) -> bpy.types.AnimData | None: ...

class Stock(Protocol):
    """What another .blend file holds, by name."""

    actions: list[str]
    materials: list[str]
    objects: list[str]
    texts: list[str]

class CyclesCurves(Protocol):
    shape: str
    subdivisions: int

class _Combed(Protocol):
    cycles_curves: CyclesCurves

class _Pixels(Protocol):
    def foreach_set(self, seq: Floats) -> None: ...

class _Rendered[T](Protocol):
    cycles: T

class _Given(Protocol):
    value: Setting

class _Overriding(Protocol):
    def temp_override(
        self, *, window: bpy.types.Window, workspace: bpy.types.WorkSpace, screen: bpy.types.Screen
    ) -> AbstractContextManager[object]: ...

def put(socket: bpy.types.NodeSocket, value: Setting) -> None:
    """Set the value a socket has while nothing is linked to it."""
    cast(_Valued, cast(object, socket)).default_value = value

def value(socket: bpy.types.NodeSocket) -> Setting:
    return cast(_Valued, cast(object, socket)).default_value

def number(socket: bpy.types.NodeSocket) -> float:
    return cast(float, value(socket))

def vector(socket: bpy.types.NodeSocket) -> Sequence[float]:
    return cast(Sequence[float], value(socket))

def fill(items: _Many, attribute: str, values: Floats | Ints | Bools | Sequence[float]) -> None:
    """Write one attribute of all points, corners or faces at once."""
    items.foreach_set(attribute, values)

def read(items: _Many, attribute: str, into: Floats | Ints | Bools) -> None:
    """Read one attribute of all points, corners or faces into a flat array."""
    items.foreach_get(attribute, into)

def setup[T: Struct](node: T, **settings: Setting) -> T:
    """Set properties that only the exact type of a node, a modifier or a texture knows."""
    for name, setting in settings.items():
        setattr(node, name, setting)
    return node

def tree[T](owner: _Rooted[T]) -> T:
    """Return the nodes of a material, a world, a lamp or a group node."""
    if (nodes := owner.node_tree) is None:
        raise ValueError(f"{owner} has no nodes")
    return nodes

def source(socket: bpy.types.NodeSocket) -> bpy.types.NodeSocket | None:
    """Return the output that feeds an input, None while the input has its own value."""
    return socket.links[0].from_socket if socket.links else None

def shown(nodes: bpy.types.NodeTree) -> bpy.types.Node | None:
    """Return the output that a material is rendered from."""
    import bpy

    for node in nodes.nodes:
        if isinstance(node, bpy.types.ShaderNodeOutputMaterial) and node.is_active_output:
            return node
    return None

def fed(socket: bpy.types.NodeSocket) -> bpy.types.NodeSocket:
    """Return the output that feeds an input which is known to be linked."""
    if (out := source(socket)) is None:
        raise ValueError(f"nothing is linked to {socket.name}")
    return out

def node_of(socket: bpy.types.NodeSocket) -> bpy.types.Node:
    if (node := socket.node) is None:
        raise ValueError(f"{socket.name} belongs to no node")
    return node

def geometry_group(name: str) -> bpy.types.GeometryNodeTree:
    """Make an empty group of geometry nodes."""
    import bpy

    if not isinstance(made := bpy.data.node_groups.new(name, "GeometryNodeTree"), bpy.types.GeometryNodeTree):
        raise TypeError(f"{name} is no group of geometry nodes")
    return made

def shader_group(name: str) -> bpy.types.ShaderNodeTree:
    """Make an empty group of shader nodes."""
    import bpy

    if not isinstance(made := bpy.data.node_groups.new(name, "ShaderNodeTree"), bpy.types.ShaderNodeTree):
        raise TypeError(f"{name} is no group of shader nodes")
    return made

def plug(
    group: bpy.types.NodeTree, name: str, kind: str, side: Literal["INPUT", "OUTPUT"] = "INPUT"
) -> bpy.types.NodeTreeInterfaceSocket:
    """Add an input or an output to a group of nodes; `kind` is the name of the class, which the stubs do not know."""
    return group.interface.new_socket(name, in_out=side, socket_type=cast(Literal["DEFAULT"], kind))

def modifier(owner: bpy.types.Object, name: str, kind: ModifierKind) -> bpy.types.Modifier:
    if (added := owner.modifiers.new(name, kind)) is None:
        raise TypeError(f"{owner.name} takes no modifier {kind}")
    return added

def nodes_modifier(owner: bpy.types.Object, group: bpy.types.NodeTree, name: str) -> bpy.types.NodesModifier:
    """Let a group of geometry nodes work on an object."""
    import bpy

    if not isinstance(added := owner.modifiers.new(name, "NODES"), bpy.types.NodesModifier):
        raise TypeError(f"{owner.name} takes no geometry nodes")
    added.node_group = group
    return added

def slot(modifier: bpy.types.NodesModifier, identifier: str) -> Struct:
    """Return an input of the group that a modifier runs, to hang a driver on its `value`."""
    if (given := modifier.properties) is None:
        raise ValueError(f"{modifier.name} runs no group")
    return cast(Struct, getattr(getattr(given, "inputs"), identifier))

def feed(modifier: bpy.types.NodesModifier, identifier: str, value: Setting) -> None:
    """Set an input of the group that a modifier runs."""
    cast(_Given, cast(object, slot(modifier, identifier))).value = value

def find[T](items: bpy.types.bpy_prop_collection[T], name: str) -> T | None:
    """Look a name up in a collection of Blender; the stubs forget what `get` returns."""
    return cast(T | None, items.get(name))

def cross(a: Vector, b: Vector) -> Vector:
    """Return the direction upright to both; the stubs allow for flat vectors, whose product is a number."""
    return cast("Vector", a.cross(b))

def exact[T: Struct](thing: Struct | None, kind: type[T]) -> T:
    """Return a node, a modifier or a texture as the type it really has."""
    if not isinstance(thing, kind):
        raise TypeError(f"{thing} is {type(thing).__name__}, not {kind.__name__}")
    return thing

def _data[T](owner: bpy.types.Object, kind: type[T]) -> T:
    if not isinstance(data := owner.data, kind):
        raise TypeError(f"{owner.name} is made of {type(data).__name__}, not {kind.__name__}")
    return data

def mesh(owner: bpy.types.Object) -> bpy.types.Mesh:
    import bpy

    return _data(owner, bpy.types.Mesh)

def lens(owner: bpy.types.Object) -> bpy.types.Camera:
    """Return the camera inside a camera object."""
    import bpy

    return _data(owner, bpy.types.Camera)

def skeleton(owner: bpy.types.Object) -> bpy.types.Armature:
    import bpy

    return _data(owner, bpy.types.Armature)

def curve(owner: bpy.types.Object) -> bpy.types.Curve:
    import bpy

    return _data(owner, bpy.types.Curve)

def strands(owner: bpy.types.Object) -> bpy.types.Curves:
    """Return the strands of an object made of hair curves."""
    import bpy

    return _data(owner, bpy.types.Curves)

def cloud(owner: bpy.types.Object) -> bpy.types.PointCloud:
    import bpy

    return _data(owner, bpy.types.PointCloud)

def area_lamp(owner: bpy.types.Object) -> bpy.types.AreaLight:
    import bpy

    return _data(owner, bpy.types.AreaLight)

def sun_lamp(owner: bpy.types.Object) -> bpy.types.SunLight:
    import bpy

    return _data(owner, bpy.types.SunLight)

def spot_lamp(owner: bpy.types.Object) -> bpy.types.SpotLight:
    import bpy

    return _data(owner, bpy.types.SpotLight)

def lamp(owner: bpy.types.Object) -> Lamp:
    """Return the light inside a lamp object, for what lamps of every shape know."""
    import bpy

    data = owner.data
    if not isinstance(data, (bpy.types.AreaLight, bpy.types.SunLight, bpy.types.SpotLight, bpy.types.PointLight)):
        raise TypeError(f"{owner.name} is no lamp")
    return data

def paint(image: bpy.types.Image, colours: Floats) -> None:
    """Write all points of a picture, four numbers each, from the lowest row upwards."""
    cast(_Pixels, cast(object, image.pixels)).foreach_set(colours)

def layer(
    data: bpy.types.Mesh | bpy.types.Curves | bpy.types.PointCloud, name: str, kind: Kind, domain: Domain
) -> Layer:
    """Add a named value to every point, corner or face of a mesh, to every strand or to every point of a cloud."""
    return cast(Layer, cast(object, data.attributes.new(name, kind, domain)))

def uv(data: bpy.types.Mesh, name: str) -> _Many:
    """Add a map of texture coordinates; what comes back holds one `uv` for every corner."""
    if (added := data.uv_layers.new(name=name)) is None:
        raise RuntimeError(f"{data.name} takes no more maps")
    return added.data

def uv_of(data: bpy.types.Mesh, name: str) -> _Many:
    return data.uv_layers[name].data

def layer_of(data: bpy.types.Mesh | bpy.types.Curves | bpy.types.PointCloud, name: str) -> Layer:
    return cast(Layer, cast(object, data.attributes[name]))

def driver(owner: Struct, path: str, index: int = -1) -> bpy.types.Driver:
    added = owner.driver_add(path, index)
    if isinstance(added, list) or added.driver is None:
        raise TypeError(f"{path} of {owner} is not a single value")
    return added.driver

def fcurves(owner: Animated) -> list[bpy.types.FCurve]:
    """Return the curves that move something, none when it has no keys."""
    from bpy_extras import anim_utils

    data = owner.animation_data
    if data is None or data.action is None or data.action_slot is None:
        return []
    return list(anim_utils.action_ensure_channelbag_for_slot(data.action, data.action_slot).fcurves)

def noted(owner: bpy.types.ID, name: str) -> float:
    """Return a number that was written on an object under a name."""
    return cast(float, cast(object, owner[name]))

def library(path: str) -> AbstractContextManager[tuple[Stock, Stock]]:
    """Open another .blend file: what it holds, and the lists to fill with the names that shall be brought over."""
    import bpy

    return cast(AbstractContextManager[tuple[Stock, Stock]], cast(object, bpy.data.libraries.load(path, link=False)))

def brought[T: Struct](names: list[str], kind: type[T]) -> list[T]:
    """Return what stands in the place of the names once the library is closed."""
    return [thing for thing in cast(list[object], names) if isinstance(thing, kind)]

def perform(owner: bpy.types.Object, action: bpy.types.Action) -> None:
    """Let an object move by an action that is there already."""
    if (data := owner.animation_data_create()) is None:
        raise RuntimeError(f"{owner.name} takes no keys")
    data.action = action
    data.action_slot = action.slots[0]

def cycles_preferences() -> CyclesPreferences:
    import bpy

    if (preferences := bpy.context.preferences) is None:
        raise RuntimeError("Blender has no preferences")
    return cast(CyclesPreferences, cast(object, preferences.addons["cycles"].preferences))

def standing_in(window: bpy.types.Window, workspace: bpy.types.WorkSpace) -> AbstractContextManager[object]:
    """Let operators work on a workspace as if it were the one in the window."""
    import bpy

    context = cast(_Overriding, cast(object, bpy.context))
    return context.temp_override(window=window, workspace=workspace, screen=workspace.screens[0])

def scene_cycles(scene: bpy.types.Scene) -> CyclesScene:
    return cast(_Rendered[CyclesScene], cast(object, scene)).cycles

def curves_cycles(scene: bpy.types.Scene) -> CyclesCurves:
    """Return how Cycles draws strands."""
    return cast(_Combed, cast(object, scene)).cycles_curves

def material_cycles(material: bpy.types.Material) -> CyclesMaterial:
    return cast(_Rendered[CyclesMaterial], cast(object, material)).cycles

def object_cycles(owner: bpy.types.Object) -> CyclesObject:
    return cast(_Rendered[CyclesObject], cast(object, owner)).cycles

def world_cycles(world: bpy.types.World) -> CyclesWorld:
    return cast(_Rendered[CyclesWorld], cast(object, world)).cycles

def scene() -> bpy.types.Scene:
    """Return the scene of the running process; there is always one."""
    import bpy

    if (now := bpy.context.scene) is None:
        raise RuntimeError("Blender has no scene")
    return now

def world() -> bpy.types.World:
    """Return the world of the scene."""
    if (now := scene().world) is None:
        raise RuntimeError("the scene has no world")
    return now

def eye() -> bpy.types.Object:
    """Return the camera the scene looks through."""
    if (now := scene().camera) is None:
        raise RuntimeError("the scene has no camera")
    return now

def pose(rig: bpy.types.Object) -> bpy.types.Pose:
    if (now := rig.pose) is None:
        raise TypeError(f"{rig.name} has no bones to pose")
    return now

def refresh() -> None:
    """Let Blender work out where everything is after objects have been moved."""
    import bpy

    if (now := bpy.context.view_layer) is None:
        raise RuntimeError("Blender shows no layer")
    now.update()

def picked() -> bpy.types.Object:
    """Return the object the last operator has made."""
    import bpy

    if (now := bpy.context.object) is None:
        raise RuntimeError("no object is active")
    return now
