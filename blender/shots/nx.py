from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple, cast, final

from common import bl
from common.bl import setup

import bpy

type Number = float | V
type Term = Number | Sequence[float]

@final
class V:
    """A value that flows through a tree of nodes: a socket one can calculate with."""

    __slots__ = ("s", "v", "x")

    def __init__(self, x: NX, sock: bpy.types.NodeSocket, vec: bool = False) -> None:
        self.x: NX = x
        self.s: bpy.types.NodeSocket = sock
        self.v: bool = vec

    def _b(self, op: str, b: Term) -> V:
        return self.x.vop(op, self, b) if self.v or (isinstance(b, V) and b.v) else self.x.op(op, self, b)

    def __add__(self, b: Term) -> V:
        return self._b("ADD", b)

    def __sub__(self, b: Term) -> V:
        return self._b("SUBTRACT", b)

    def __mul__(self, b: Term) -> V:
        if isinstance(b, V):
            if self.v != b.v:
                return self.x.scale(self, b) if self.v else self.x.scale(b, self)
        elif self.v and isinstance(b, (int, float)):
            return self.x.scale(self, b)
        return self._b("MULTIPLY", b)

    def __truediv__(self, b: Term) -> V:
        if self.v and (isinstance(b, (int, float)) or (isinstance(b, V) and not b.v)):
            return self.x.scale(self, 1.0 / b)
        return self._b("DIVIDE", b)

    def __radd__(self, b: float) -> V:
        return self + b

    def __rmul__(self, b: float) -> V:
        return self * b

    def __rsub__(self, b: float) -> V:
        return self.x.vop("SUBTRACT", b, self) if self.v else self.x.op("SUBTRACT", b, self)

    def __rtruediv__(self, b: float) -> V:
        return self.x.op("DIVIDE", b, self)

    def __pow__(self, b: Number) -> V:
        return self.x.op("POWER", self, b)

    def __neg__(self) -> V:
        return self * -1.0

    def __mod__(self, b: Number) -> V:
        return self.x.op("FLOORED_MODULO", self, b)

    def __gt__(self, b: Number) -> V:
        return self.x.op("GREATER_THAN", self, b)

    def __lt__(self, b: Number) -> V:
        return self.x.op("LESS_THAN", self, b)

@final
class NX:
    def __init__(self, nt: bpy.types.ShaderNodeTree | bpy.types.GeometryNodeTree) -> None:
        self.nt: bpy.types.ShaderNodeTree | bpy.types.GeometryNodeTree = nt

    def __call__(self, sock: bpy.types.NodeSocket, vec: bool | None = None) -> V:
        return V(self, sock, sock.type in ("VECTOR", "RGBA", "ROTATION") if vec is None else vec)

    def put(self, inp: bpy.types.NodeSocket, val: Term | bpy.types.NodeSocket) -> None:
        if isinstance(val, V):
            _ = self.nt.links.new(val.s, inp)
        elif isinstance(val, bpy.types.NodeSocket):
            _ = self.nt.links.new(val, inp)
        else:
            bl.put(inp, val)

    def node(self, t: str) -> bpy.types.Node:
        return self.nt.nodes.new(t)

    def op(self, o: str, *a: Term, clamp: bool = False) -> V:
        n = self.nt.nodes.new("ShaderNodeMath")
        _ = setup(n, operation=o)
        _ = setup(n, use_clamp=clamp)
        for i, x in enumerate(a):
            self.put(n.inputs[i], x)
        return V(self, n.outputs[0])

    def vop(self, o: str, *a: Term, out: int = 0) -> V:
        n = self.nt.nodes.new("ShaderNodeVectorMath")
        _ = setup(n, operation=o)
        for i, x in enumerate(a):
            single = not x.v if isinstance(x, V) else isinstance(x, (int, float))
            self.put(n.inputs[i], self.vec(x, x, x) if single else x)
        return V(self, n.outputs[out], out == 0)

    def scale(self, v: V, k: Number) -> V:
        n = self.nt.nodes.new("ShaderNodeVectorMath")
        _ = setup(n, operation="SCALE")
        self.put(n.inputs[0], v)
        self.put(n.inputs["Scale"], k)
        return V(self, n.outputs[0], True)

    def len(self, v: V) -> V:
        return self.vop("LENGTH", v, out=1)

    def dot(self, a: V, b: Term) -> V:
        return self.vop("DOT_PRODUCT", a, b, out=1)

    def norm(self, v: V) -> V:
        return self.vop("NORMALIZE", v)

    def cross(self, a: Term, b: Term) -> V:
        return self.vop("CROSS_PRODUCT", a, b)

    def vec(self, x: Term = 0.0, y: Term = 0.0, z: Term = 0.0) -> V:
        n = self.nt.nodes.new("ShaderNodeCombineXYZ")
        for i, q in enumerate((x, y, z)):
            self.put(n.inputs[i], q)
        return V(self, n.outputs[0], True)

    def xyz(self, v: V) -> list[V]:
        n = self.nt.nodes.new("ShaderNodeSeparateXYZ")
        self.put(n.inputs[0], v)
        return [V(self, o) for o in n.outputs]

    def map(
        self,
        x: Number,
        a: Number,
        b: Number,
        c: Number = 0.0,
        d: Number = 1.0,
        kind: str = "LINEAR",
        clamp: bool = True,
    ) -> V:
        n = self.nt.nodes.new("ShaderNodeMapRange")
        _ = setup(n, interpolation_type=kind)
        _ = setup(n, clamp=clamp)
        for k, q in (("Value", x), ("From Min", a), ("From Max", b), ("To Min", c), ("To Max", d)):
            self.put(n.inputs[k], q)
        return V(self, n.outputs[0])

    def smooth(self, a: Number, b: Number, x: Number) -> V:
        return self.map(x, a, b, kind="SMOOTHSTEP")

    def mix(self, a: Term, b: Term, t: Number) -> V:
        vec = any(q.v if isinstance(q, V) else not isinstance(q, (int, float)) for q in (a, b))
        n = self.nt.nodes.new("ShaderNodeMix")
        _ = setup(n, data_type="VECTOR" if vec else "FLOAT")
        i = (4, 5, 1) if vec else (2, 3, 0)
        self.put(n.inputs[0], t)
        self.put(n.inputs[i[0]], a)
        self.put(n.inputs[i[1]], b)
        return V(self, n.outputs[i[2]], vec)

    def col(self, a: Term, b: Term, t: Number, mode: str = "MIX") -> V:
        n = self.nt.nodes.new("ShaderNodeMix")
        _ = setup(n, data_type="RGBA")
        _ = setup(n, blend_type=mode)
        self.put(n.inputs[0], t)
        self.put(n.inputs[6], a)
        self.put(n.inputs[7], b)
        return V(self, n.outputs[2], True)

    def sin(self, a: V) -> V:
        return self.op("SINE", a)

    def cos(self, a: V) -> V:
        return self.op("COSINE", a)

    def exp(self, a: V) -> V:
        return self.op("EXPONENT", a)

    def sqrt(self, a: V) -> V:
        return self.op("SQRT", a)

    def abs(self, a: V) -> V:
        return self.op("ABSOLUTE", a)

    def floor(self, a: V) -> V:
        return self.op("FLOOR", a)

    def fract(self, a: V) -> V:
        return self.op("FRACT", a)

    def atan2(self, a: V, b: V) -> V:
        return self.op("ARCTAN2", a, b)

    def min(self, a: Number, b: Number) -> V:
        return self.op("MINIMUM", a, b)

    def max(self, a: Number, b: Number) -> V:
        return self.op("MAXIMUM", a, b)

    def sat(self, a: V) -> V:
        return self.op("ADD", a, 0.0, clamp=True)

    def noise(
        self,
        v: V,
        scale: float = 1.0,
        detail: float = 2.0,
        rough: float = 0.5,
        w: V | None = None,
        dist: float = 0.0,
        color: bool = False,
    ) -> V:
        n = self.nt.nodes.new("ShaderNodeTexNoise")
        _ = setup(n, noise_dimensions="4D" if w is not None else "3D")
        self.put(n.inputs["Vector"], v)
        if w is not None:
            self.put(n.inputs["W"], w)
        for k, q in (("Scale", scale), ("Detail", detail), ("Roughness", rough), ("Distortion", dist)):
            self.put(n.inputs[k], q)
        return V(self, n.outputs["Color" if color else 0], color)

    def attr(self, name: str, kind: str = "GEOMETRY", out: str = "Factor") -> V:
        n = self.nt.nodes.new("ShaderNodeAttribute")
        _ = setup(n, attribute_type=kind)
        _ = setup(n, attribute_name=name)
        return V(self, n.outputs[out], out in ("Color", "Vector"))

    # geometry nodes only
    def named(self, name: str, t: str = "FLOAT") -> V:
        n = self.nt.nodes.new("GeometryNodeInputNamedAttribute")
        _ = setup(n, data_type=t)
        bl.put(n.inputs["Name"], name)
        o = next(q for q in n.outputs if q.enabled and q.name == "Attribute")
        return V(self, o, t in ("FLOAT_VECTOR", "FLOAT_COLOR"))

    def store(
        self, geo: bpy.types.NodeSocket, name: str, val: V, t: str = "FLOAT", domain: str = "POINT"
    ) -> bpy.types.NodeSocket:
        n = self.nt.nodes.new("GeometryNodeStoreNamedAttribute")
        _ = setup(n, data_type=t)
        _ = setup(n, domain=domain)
        self.put(n.inputs[0], geo)
        bl.put(n.inputs["Name"], name)
        self.put(next(q for q in n.inputs if q.enabled and q.name == "Value"), val)
        return n.outputs[0]

class Growth(NamedTuple):
    """A new group of geometry nodes: what goes in by name, the geometry that comes in, the socket where it leaves."""

    group: bpy.types.GeometryNodeTree
    x: NX
    given: dict[str, V]
    out: bpy.types.NodeSocket
    geo: bpy.types.NodeSocket

def gn(name: str, inputs: Sequence[tuple[str, float]] = ()) -> Growth:
    """new geometry-node group. inputs: (name, default)"""
    g = bl.geometry_group(name)
    _ = bl.plug(g, "Geometry", "NodeSocketGeometry")
    ids: dict[str, str] = {}
    for q, start in inputs:
        so = bl.plug(g, q, "NodeSocketFloat")
        ids[q] = so.identifier
        _ = setup(so, default_value=start)
    _ = bl.plug(g, "Geometry", "NodeSocketGeometry", "OUTPUT")
    x = NX(g)
    gi = g.nodes.new("NodeGroupInput")
    go = g.nodes.new("NodeGroupOutput")
    g["ids"] = ids
    return Growth(g, x, {q: x(gi.outputs[q]) for q, _ in inputs}, go.inputs[0], gi.outputs[0])

def group(name: str, make: Callable[[str], bpy.types.GeometryNodeTree]) -> bpy.types.GeometryNodeTree:
    """Take the group of this name, or make it when it is needed for the first time."""
    if (known := bl.find(bpy.data.node_groups, name)) is None:
        return make(name)
    return bl.exact(known, bpy.types.GeometryNodeTree)

def use(
    ob_: bpy.types.Object, gr_: bpy.types.GeometryNodeTree, **vals: float | bpy.types.Material
) -> bpy.types.NodesModifier:
    """add the group as a modifier and set its inputs by name"""
    m = bl.nodes_modifier(ob_, gr_, gr_.name)
    ids = cast(dict[str, str], gr_["ids"])
    for k, v in vals.items():
        bl.feed(m, ids[k], v)
    return m

def frame(x: NX) -> V:
    return x(x.nt.nodes.new("GeometryNodeInputSceneTime").outputs["Frame"])
